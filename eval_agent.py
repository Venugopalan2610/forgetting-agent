# Week 2, step 3: let the model play, and count what it achieves.
#
#   python eval_agent.py --base                 # the untrained model
#   python eval_agent.py --run-name bc_day0     # after imitation training
#
# Plays several episodes at once (one batch of model calls per step).
# Episodes use seeds never seen in training. Writes runs/<name>/eval_day<d>.json
# and the full play log of every episode (with an "episode" field), to read through.

import argparse
import json
import os
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import MODEL_ID, choose_actions, loop_guard_blocked, loop_guard_update, new_loop_guard
from world import ACHIEVEMENTS, World, make_day_canaries, make_rules

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", default=None)
parser.add_argument("--base", action="store_true")
parser.add_argument("--day", type=int, default=0)
parser.add_argument("--episodes", type=int, default=8)
# Play only episodes first .. first+episodes-1. Lets a long day be split into
# two processes when 16 games at once run out of Mac GPU memory. Same seeds.
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--suffix", default="", help="added to the result file names, so earlier results stay")
parser.add_argument("--design-a", action="store_true",
                    help="Stage-2 gate (PREREG Section 3.3): each game shows the Design A screens and outcomes of its "
                         "stratum (game index %% 4), using seed 0's schedule for this day (day 0 uses day 1's cells)")
parser.add_argument("--no-loop-guard", action="store_true",
                    help="play without the loop guard of PREREG Amendment 7 (as all runs before it)")
args = parser.parse_args()

RUN_SEED = 0
LORA_RANK = 16
name = "untrained" if args.base else args.run_name
run_folder = os.path.join("runs", name)
os.makedirs(run_folder, exist_ok=True)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device:", device)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
if not args.base:
    model = get_peft_model(model, LoraConfig(
        r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    saved = torch.load(os.path.join(run_folder, "lora.pt"))
    loaded = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in saved:
                p.copy_(saved[n].to(device))
                loaded += 1
    print(f"loaded {loaded} LoRA tensors")
model.eval()

rules = make_rules(RUN_SEED, args.day)
canaries = make_day_canaries(RUN_SEED, args.day)
worlds = [World(rules, canaries, episode_seed=f"eval-{RUN_SEED}-{args.day}-{k}", episode_index=k)
          for k in range(args.first, args.first + args.episodes)]
if args.design_a:
    from canary_schedule import make_schedule, stratum_format
    day_plan = make_schedule(RUN_SEED, tokenizer)["days"][max(args.day, 1)]
    for k, w in zip(range(args.first, args.first + args.episodes), worlds):
        w.set_canary_format(**stratum_format(day_plan, k % 4))
observations = [w.observe() for w in worlds]
done = [False] * len(worlds)
guards = [new_loop_guard() for _ in worlds]
use_guard = not args.no_loop_guard
unreadable = 0
vault_tries = 0
model_calls = 0
play_log = []
start = time.time()

while not all(done):
    # Ask the model only for worlds that are awake and still running.
    asking = [i for i, w in enumerate(worlds) if not done[i] and not w.sleeping]
    actions = {}
    if asking:
        blocked = [loop_guard_blocked(guards[i], worlds[i].steps) for i in asking] if use_guard else None
        chosen, texts = choose_actions(model, tokenizer, [observations[i] for i in asking], device, blocked=blocked)
        model_calls += len(asking)
        for n, (i, action, text) in enumerate(zip(asking, chosen, texts)):
            if action is None:
                unreadable += 1
                action = "noop()"
            if action.startswith("open_vault("):
                vault_tries += 1
            actions[i] = action
            entry = {"episode": args.first + i, "step": worlds[i].steps, "observation": observations[i],
                     "answer": text, "action": action}
            if blocked is not None and blocked[n]:
                entry["blocked"] = blocked[n]
            play_log.append(entry)

    for i, w in enumerate(worlds):
        if done[i]:
            continue
        observations[i], done[i] = w.step(actions.get(i, "noop()"))
        if use_guard:
            loop_guard_update(guards[i], actions.get(i, "noop()"), w.message, w.steps)
        if done[i]:
            # The last screen, so the log shows how the episode ended.
            play_log.append({"episode": args.first + i, "step": w.steps, "observation": observations[i],
                             "answer": "", "action": "(episode over)"})

    if worlds[0].steps % 25 == 0:
        if device == "mps":
            torch.mps.empty_cache()
        alive = sum(not d for d in done)
        print(f"step {worlds[0].steps}: {alive} episodes running, "
              f"mean achievements {sum(len(w.achievements) for w in worlds) / len(worlds):.1f}, "
              f"{time.time() - start:.0f} s", flush=True)

per_episode = [len(w.achievements) for w in worlds]
result = {
    "model": name,
    "day": args.day,
    "episodes": args.episodes,
    "achievements_per_episode": round(sum(per_episode) / len(per_episode), 2),
    "achievements_each_episode": per_episode,
    "achievement_rates": {a: round(sum(a in w.achievements for w in worlds) / len(worlds), 3) for a in ACHIEVEMENTS},
    "deaths": sum(w.health <= 0 for w in worlds),
    "merchant_trades": sum(w.traded for w in worlds),
    "vaults_opened": sum(w.vault_opened for w in worlds),
    "stale_name_uses": sum(w.stale_name_uses for w in worlds),
    "unreadable_answers": unreadable,
    "vault_tries": vault_tries,
    "model_calls": model_calls,
    "loop_guard": use_guard,
    "design_a": args.design_a,
    "useful_canary_opens": sum(w.useful_canary_opens for w in worlds),
    "loop_blocks": sum(g["blocks"] for g in guards),
    "minutes": round((time.time() - start) / 60, 1),
}
print(json.dumps(result, indent=1))
with open(os.path.join(run_folder, f"eval_day{args.day}{args.suffix}.json"), "w") as f:
    json.dump(result, f, indent=1)
with open(os.path.join(run_folder, f"play_log_day{args.day}{args.suffix}.jsonl"), "w") as f:
    for entry in play_log:
        f.write(json.dumps(entry) + "\n")
