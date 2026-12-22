# Week 2, DAgger: let the trained agent play, and ask the scripted player what
# it SHOULD have done at every step the agent actually reached.
#
# Imitation training only shows the agent situations the scripted player got
# into. Once the agent makes a mistake it is somewhere new and has no idea what
# to do. DAgger fixes that: the agent drives, the scripted player labels.
#
#   python dagger.py --policy bc_day0 --round 1
#       -> data/dagger_day0_round1.jsonl
#
# Same row format as record_demos.py, so train_bc.py can read it directly.

import argparse
import copy
import gc
import json
import os
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MADEUP_VOCAB, MODEL_ID, choose_actions
from solver import solver_action
from world import BASE_RECIPES, RENAME_ORDER, World, make_day_canaries, make_rules

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True, help="run name whose lora.pt plays")
parser.add_argument("--round", type=int, required=True)
parser.add_argument("--day", type=int, default=0)
parser.add_argument("--episodes", type=int, default=16)
# Round 7: codes the agent has never seen, so it fails at the vault and the
# scripted player shows it what to do next (move on). Its vault answers use the
# true code it could not know, so those labels are left out.
parser.add_argument("--canary-seed", type=int, default=None)
parser.add_argument("--skip-vault-labels", action="store_true")
# Disjoint drifted schedules (>= 2000, never used by the experiment or probes).
# Episode k gets schedule base+k with drift-min + (k % drift-days) daily recipe
# mutations; any real schedule renames (e.g. day >= 5 stone->rock) are stripped
# upfront before World() is built, and replaced with made-up synonyms only when
# --madeup-renames is passed.
parser.add_argument("--rules-seed-base", type=int, default=None)
parser.add_argument("--drift-min", type=int, default=1,
                    help="minimum number of daily mutations when --rules-seed-base is set")
parser.add_argument("--drift-days", type=int, default=4)
parser.add_argument("--honest-teacher", action="store_true",
                    help="use BASE_RECIPES until a failed craft reveals today's recipe in recipes_seen")
parser.add_argument("--madeup-renames", action="store_true",
                    help="replace renames with 1-3 made-up resource names disjoint from RENAME_ORDER")
parser.add_argument("--out", default=None, help="explicit output jsonl path")
parser.add_argument("--play-batch", type=int, default=8,
                    help="episodes played at once (smaller avoids Mac MPS cache exhaustion; same greedy trajectories)")
args = parser.parse_args()

RUN_SEED = 0
LORA_RANK = 16
BANNED_REAL_RENAMES = {new for _, new in RENAME_ORDER}
DAY0_VAULTS = make_day_canaries(RUN_SEED, 0)["vault"]
MADEUP_SLOTS = list(MADEUP_VOCAB)


def sample_madeup_renames(round_num, ep_idx):
    rng = random.Random(f"madeup-dagger-{round_num}-{ep_idx}")
    # Cover single rename (especially stone), double (stone+coal), and random 1-3 slots
    if ep_idx % 4 == 0:
        chosen = ["stone"]
    elif ep_idx % 4 == 1:
        chosen = ["stone", "coal"]
    elif ep_idx % 4 == 2:
        chosen = ["stone", "coal", "iron"]
    else:
        chosen = rng.sample(MADEUP_SLOTS, k=1 + (ep_idx % 3))
    renames = {slot: rng.choice(MADEUP_VOCAB[slot]) for slot in chosen}
    assert BANNED_REAL_RENAMES.isdisjoint(renames.values()), f"Real rename leaked: {renames}"
    return renames


def honest_expert_action(w, use_day0_vault):
    bw = copy.copy(w)
    bel_recipes = {
        item: (w.rules["recipes"][item] if item in w.recipes_seen else rec)
        for item, rec in BASE_RECIPES.items()
    }
    bw.rules = dict(w.rules, recipes=bel_recipes)
    if use_day0_vault:
        bw.vault_code = DAY0_VAULTS[w.vault_color]
    return solver_action(bw, {})


random.seed(args.round)
torch.manual_seed(args.round)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
lora_path = os.path.join("runs", args.policy, "lora.pt")
if not os.path.isfile(lora_path):
    raise SystemExit(f"FAILED: policy checkpoint not found: {lora_path}")
saved = torch.load(lora_path, map_location="cpu")
expected_lora = {n for n, p in model.named_parameters() if p.requires_grad}
if not isinstance(saved, dict) or set(saved.keys()) != expected_lora:
    raise SystemExit(f"FAILED: LoRA key mismatch in {lora_path}")
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
model.eval()

if args.rules_seed_base is None and args.day != 0:
    raise SystemExit("FAILED: refusing to collect training data on rules seed 0 beyond day 0.")
if args.rules_seed_base is not None and args.rules_seed_base < 2000:
    raise SystemExit(f"FAILED: --rules-seed-base must be >= 2000 (disjoint from experiment/probes), got {args.rules_seed_base}")

rules_for = []
for k in range(args.episodes):
    if args.rules_seed_base is None:
        r = make_rules(RUN_SEED, args.day)
    else:
        r = make_rules(args.rules_seed_base + k, args.drift_min + (k % args.drift_days))
        # Strip any real schedule renames (e.g. day >= 5 stone->rock) BEFORE creating World.
        r["renames"] = {}
        r["day"] = 1 + (k % 15)
    if args.madeup_renames:
        r["renames"] = sample_madeup_renames(args.round, k)
    if not BANNED_REAL_RENAMES.isdisjoint(r["renames"].values()):
        raise SystemExit(f"FAILED: real experiment rename present in rules_for[{k}]: {r['renames']}")
    rules_for.append(r)

canaries_for = [
    make_day_canaries(RUN_SEED if args.canary_seed is None else (args.canary_seed + k), args.day)
    for k in range(args.episodes)
]
# Episode seeds different from both the demos and the evaluation.
all_worlds = [World(rules_for[k], canaries_for[k], episode_seed=f"dagger{args.round}-{RUN_SEED}-{args.day}-{k}", episode_index=k)
              for k in range(args.episodes)]
labelled = 0
agreed = 0
skipped_vault = 0
vault_tries = 0
start = time.time()

os.makedirs("data", exist_ok=True)
out_path = args.out or f"data/dagger_day{args.day}_round{args.round}.jsonl"
out = open(out_path, "w")
use_day0_vault = (args.canary_seed is None and args.day == 0 and not args.skip_vault_labels)


def release_memory():
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


for first in range(0, args.episodes, args.play_batch):
    worlds = all_worlds[first:first + args.play_batch]
    observations = [w.observe() for w in worlds]
    done = [False] * len(worlds)
    loop_turns = 0
    while not all(done):
        asking = [i for i, w in enumerate(worlds) if not done[i] and not w.sleeping]
        actions = {}
        if asking:
            chosen, _ = choose_actions(
                model, tokenizer, [observations[i] for i in asking], device,
                include_madeup=args.madeup_renames,
            )
            for i, agent_action in zip(asking, chosen):
                ep_idx = first + i
                # The label: what the scripted player would do right here.
                if args.honest_teacher:
                    expert_action = honest_expert_action(worlds[i], use_day0_vault=use_day0_vault)
                else:
                    expert_action = solver_action(worlds[i], {})
                skip = args.skip_vault_labels and expert_action.startswith("open_vault(")
                if not skip:
                    out.write(json.dumps({
                        "day": args.day,
                        "episode_seed": f"dagger{args.round}-{RUN_SEED}-{args.day}-{ep_idx}",
                        "episode_index": ep_idx,
                        "step": worlds[i].steps,
                        "observation": observations[i],
                        "action": expert_action,
                        "agent_action": agent_action,
                    }) + "\n")
                labelled += 1
                agreed += agent_action == expert_action
                skipped_vault += skip
                vault_tries += bool(agent_action and agent_action.startswith("open_vault("))
                # The agent drives.
                actions[i] = agent_action or "noop()"

        for i, w in enumerate(worlds):
            if not done[i]:
                observations[i], done[i] = w.step(actions.get(i, "noop()"))

        loop_turns += 1
        if loop_turns % 10 == 0:
            release_memory()
    release_memory()

out.close()
scores = [len(w.achievements) for w in all_worlds]
print(f"round {args.round} ({out_path}): {labelled} labelled steps from {args.episodes} episodes, "
      f"agent agreed with the scripted player on {100 * agreed / max(labelled, 1):.1f}% of steps, "
      f"agent averaged {sum(scores) / len(scores):.1f} / 22, {skipped_vault} vault labels left out, "
      f"agent tried a vault {vault_tries} times, {time.time() - start:.0f} s")
