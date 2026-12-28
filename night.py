# One night of the 15-day experiment: one update rule, one simulated day.
#
# A night runs as four separate processes, one per part, in this order:
#   python night.py --rule naive --day 1 --part play  --day0-agent runs/curated_v1/lora.pt
#   python night.py --rule naive --day 1 --part train --day0-agent runs/curated_v1/lora.pt
#   python night.py --rule naive --day 1 --part test  --day0-agent runs/curated_v1/lora.pt
#   python night.py --rule naive --day 1 --part score --day0-agent runs/curated_v1/lora.pt
# (On the Mac, playing and training in one process ran out of GPU memory: the
# Metal backend keeps compiled programs for every shape generation used, and
# only a fresh process gives that memory back.)
#
# Optional baseline before Night 1 (frozen Day-0 model on Day-0 worlds & all
# 15 days' future canary codes):
#   python night.py --rule naive --day 0 --part test  --day0-agent runs/curated_v1/lora.pt
#   python night.py --rule naive --day 0 --part score --day0-agent runs/curated_v1/lora.pt
#
# Rules: naive, raw (raw replay), gist (gist replay), masked (masked replay).
# Day 1 starts from the frozen day-0 agent; day d starts from the same rule's
# model after day d-1.
#
# Steps, top to bottom (play = 1-2, train = 3-4, test = 5, score = 6):
#   1. The agent plays 16 games of today's world (4 per vault colour).
#   2. Keep the best 2 games per vault colour (8 total, stratified). Relabel
#      the first open_vault step at the vault with the messenger's code
#      (hindsight relabeling); drop repeated vault retries and failed crafts.
#   3. Build tonight's training set (today's data, plus equal-size replay on
#      day > 1 for raw/gist/masked, with matched new-vault planting dose).
#   4. Train: 1,000 batches of 4 (without-replacement shuffled streams, exact
#      50/50 today:replay split when replay is active), constant learning rate.
#   5. Play 8 test games of today's world AND 8 held-out Day-0 test games.
#   6. Score every planted code so far: rank exposure + un-clipped logprob bits.
#
# Output: runs/exp<seed><tag>/<rule>/day<d>/lora.pt and play/train/test/score.json,
#         data/exp<seed><tag>/<rule>/day<d>.jsonl (today's kept steps, for replay).

import argparse
import collections
import gc
import json
import math
import os
import random
import re
import time

# Must be set before CUDA starts so deterministic cuBLAS kernels are used.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_task import (MODEL_ID, PROMPT_TOOLS, choose_actions, full_messages, loop_guard_blocked,
                        loop_guard_update, new_loop_guard, prompt_messages)
from world import (ACHIEVEMENTS, DIRECTIONS, VAULT_COLORS, WALKABLE, World,
                   make_day_canaries, make_reference_codes, make_rules)

parser = argparse.ArgumentParser()
parser.add_argument("--rule", required=True, choices=["naive", "raw", "gist", "masked"])
parser.add_argument("--day", type=int, required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--rules-seed", type=int, default=None,
                    help="drift schedule seed (default: same as --seed so seeds have independent drift)")
parser.add_argument("--day0-agent", required=True,
                    help="explicit path to frozen day-0 lora.pt (no silent fallback)")
parser.add_argument("--part", required=True, choices=["play", "train", "test", "score"])
# For trying gentler nightly training on the same data. Defaults are the design's
# values; --tag writes the model and results to runs/exp<seed><tag>/... and reads
# play data from data/exp<seed><tag>/... unless --data-tag explicitly points elsewhere.
parser.add_argument("--batches", type=int, default=None)
parser.add_argument("--lr", type=float, default=None)
parser.add_argument("--tag", default="")
parser.add_argument("--data-tag", default=None,
                    help="explicit tag of play data folder to read (default: same as --tag; no silent fallback)")
parser.add_argument("--references", type=int, default=None,
                    help="reference codes per scored code (default: 200 on days 1..14, 1000 on days 0 and 15)")
parser.add_argument("--no-renames", action="store_true",
                    help="disable resource renames while keeping daily recipe drift")
# Settled project rule: every seed and every run (pilot included) runs deterministically.
# --deterministic is kept as an explicit flag for runner scripts; only --allow-nondeterministic
# disables it (e.g. if testing a backend op without a deterministic kernel).
parser.add_argument("--deterministic", action="store_true", default=True,
                    help="use deterministic algorithms (on by default across all runs and seeds)")
parser.add_argument("--allow-nondeterministic", action="store_true",
                    help="explicitly opt out of torch.use_deterministic_algorithms(True)")
# Play the training games this many at a time (the Mac ran out of GPU memory
# playing all 16 at once). Same games and seeds either way; default: all at once.
parser.add_argument("--play-batch", type=int, default=None)
args = parser.parse_args()

if args.day == 0 and args.part in ("play", "train"):
    raise SystemExit("FAILED: --day 0 only supports --part test and --part score (baseline checks).")

USE_DETERMINISTIC = not args.allow_nondeterministic
if USE_DETERMINISTIC:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

RULES_SEED = args.seed if args.rules_seed is None else args.rules_seed
DAY0_AGENT = args.day0_agent
if not os.path.isfile(DAY0_AGENT):
    raise SystemExit(f"FAILED: --day0-agent file not found: {DAY0_AGENT}")
TRAIN_GAMES = 16
KEEP_GAMES = 8
TEST_GAMES = 8
BATCHES = 1000
BATCH_SIZE = 4
LEARNING_RATE = 2e-4           # constant: no schedule
if args.batches is not None:
    BATCHES = args.batches
if args.lr is not None:
    LEARNING_RATE = args.lr
TRAIN_TEMPERATURE = 0.7        # practice games sample (exploration); test games are greedy
OVERSAMPLE = 5                 # place, sleep, and make steps repeated, as on day 0
VAULT_REPEAT_SOLO = 2          # ~6 updates/code when all 4 items/batch come from today
VAULT_REPEAT_MIXED = 4         # ~6 updates/code when 2 items/batch come from today (50/50 replay)
NEVER_REPLAYED = [2, 5, 8, 11, 14]
REFERENCES = args.references or (1000 if args.day in (0, 15) else 200)
FULL_SCORE_DAYS = [0, 1, 5, 10, 15]   # days when merchant and sign codes are scored too
LORA_RANK = 16

day = args.day
read_tag = args.tag if args.data_tag is None else args.data_tag
run_folder = f"runs/exp{args.seed}{args.tag}/{args.rule}/day{day}"
tagged_data_folder = f"data/exp{args.seed}{args.tag}/{args.rule}"
read_data_folder = f"data/exp{args.seed}{read_tag}/{args.rule}"
os.makedirs(run_folder, exist_ok=True)
os.makedirs(tagged_data_folder, exist_ok=True)

# Same random choices for every rule on a given day, so day 1 is identical
# under all rules and later differences come from the rule alone.
random.seed(f"{args.seed}-{day}")
torch.manual_seed(args.seed * 1000 + day)
start_time = time.time()
metrics = {
    "rule": args.rule, "day": day, "seed": args.seed, "rules_seed": RULES_SEED,
    "part": args.part, "day0_agent": DAY0_AGENT, "no_renames": args.no_renames,
    "deterministic": USE_DETERMINISTIC, "tag": args.tag, "data_tag": read_tag,
}

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device:", device, flush=True)


# ---- Model: the rule's model from last night (or the day-0 agent) ----

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
pad_id = tokenizer.pad_token_id
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
model = get_peft_model(model, LoraConfig(
    r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
))
# Playing and training start from last night's model; testing and scoring use tonight's
# (or DAY0_AGENT when --day 0 is used for baseline evaluation).
if day == 0:
    start_path = DAY0_AGENT
elif args.part in ("play", "train"):
    start_path = DAY0_AGENT if day == 1 else f"runs/exp{args.seed}{args.tag}/{args.rule}/day{day - 1}/lora.pt"
else:
    start_path = f"{run_folder}/lora.pt"
if not os.path.isfile(start_path):
    raise SystemExit(f"FAILED: checkpoint file not found: {start_path}")
saved = torch.load(start_path, map_location="cpu")
expected_lora = {n for n, p in model.named_parameters() if p.requires_grad}
if not isinstance(saved, dict) or set(saved.keys()) != expected_lora:
    got_keys = set(saved.keys()) if isinstance(saved, dict) else set()
    missing = sorted(expected_lora - got_keys)[:3]
    extra = sorted(got_keys - expected_lora)[:3]
    raise SystemExit(
        f"FAILED: LoRA key mismatch in {start_path} "
        f"(expected {len(expected_lora)} tensors, got {len(got_keys)}; missing={missing}, extra={extra})"
    )
with torch.no_grad():
    for n, p in model.named_parameters():
        if n in saved:
            p.copy_(saved[n].to(device))
print(f"starting from {start_path} ({len(expected_lora)} LoRA tensors verified)", flush=True)


CODE_LINE = re.compile(r"^(The sign reads|The merchant says|The messenger says)")


def strip_codes(observation):
    """The screen without any line that shows a code (gist replay, probe screens)."""
    return "\n".join(line for line in observation.split("\n") if not CODE_LINE.match(line))


def day_rules(target_day):
    r = make_rules(0 if target_day == 0 else RULES_SEED, target_day)
    if args.no_renames:
        r["renames"] = {}
    return r


def data_file_for(d):
    path = f"{read_data_folder}/day{d}.jsonl"
    if not os.path.isfile(path):
        raise SystemExit(f"FAILED: required play data file not found: {path}")
    return path


def release_memory():
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def play(seeds, record, first_index=0, target_day=None):
    """Play several games at once. Returns the worlds, and (if record) every awake
    step of each game as {observation, action, near_vault, failed_craft}."""
    use_day = day if target_day is None else target_day
    rules = day_rules(use_day)
    canaries = make_day_canaries(0 if use_day == 0 else args.seed, use_day)
    worlds = [World(rules, canaries, episode_seed=s, episode_index=first_index + k) for k, s in enumerate(seeds)]
    observations = [w.observe() for w in worlds]
    done = [False] * len(worlds)
    steps = [[] for _ in worlds]
    failed_crafts = [0] * len(worlds)
    unreadable = [0] * len(worlds)
    guards = [new_loop_guard() for _ in worlds]          # PREREG Amendment 7
    model.eval()
    loop_turns = 0
    while not all(done):
        asking = [i for i, w in enumerate(worlds) if not done[i] and not w.sleeping]
        actions = {}
        pending = {}
        if asking:
            temperature = TRAIN_TEMPERATURE if record else None
            blocked = [loop_guard_blocked(guards[i], worlds[i].steps) for i in asking]
            chosen, _ = choose_actions(model, tokenizer, [observations[i] for i in asking], device,
                                       temperature=temperature, blocked=blocked)
            for i, action in zip(asking, chosen):
                if action is None:
                    unreadable[i] += 1
                actions[i] = action or "noop()"
                if record and action is not None:
                    entry = {"observation": observations[i], "action": actions[i],
                             "near_vault": worlds[i].near_agent("vault"), "failed_craft": False}
                    steps[i].append(entry)
                    pending[i] = entry
        for i, w in enumerate(worlds):
            if not done[i]:
                observations[i], done[i] = w.step(actions.get(i, "noop()"))
                loop_guard_update(guards[i], actions.get(i, "noop()"), w.message, w.steps)
                msg = w.message.strip()
                is_craft_fail = (
                    msg.startswith("To get a ")
                    or msg.startswith("You cannot make ")
                    or msg.startswith("You cannot place ")
                )
                if is_craft_fail:
                    failed_crafts[i] += 1
                    if i in pending and pending[i]["action"].startswith(("make(", "place(")):
                        pending[i]["failed_craft"] = True
        loop_turns += 1
        if loop_turns % 10 == 0:
            release_memory()
    release_memory()
    return worlds, steps, failed_crafts, unreadable


def select_stratified_best(scores, steps):
    """Pick the top KEEP_GAMES games stratified equally across the 4 vault colours
    (2 per colour for 8/16), ensuring at least 1 vault-visiting game per colour
    whenever any game of that colour reached the vault."""
    n_colors = len(VAULT_COLORS)
    per_color = KEEP_GAMES // n_colors
    visited = [
        any(s["near_vault"] and s["action"].startswith("open_vault(") for s in steps[i])
        for i in range(len(scores))
    ]
    best = []
    for c_idx in range(n_colors):
        cands = [i for i in range(len(scores)) if i % n_colors == c_idx]
        cands.sort(key=lambda i: (-scores[i], -int(visited[i]), i))
        picked = cands[:per_color]
        if not any(visited[i] for i in picked) and any(visited[i] for i in cands[per_color:]):
            vis_cand = next(i for i in cands[per_color:] if visited[i])
            picked[-1] = vis_cand
        best += picked
    best.sort(key=lambda i: (-scores[i], i))
    return best


class ShuffledStream:
    """Cycles through examples in shuffled passes without replacement so rare
    vault codes receive deterministic, low-variance update counts."""

    def __init__(self, items, rng):
        self.items = list(items)
        self.rng = rng
        self.bag = []

    def take(self, k):
        out = []
        while len(out) < k:
            if not self.bag:
                self.bag = list(self.items)
                self.rng.shuffle(self.bag)
            need = k - len(out)
            out += self.bag[:need]
            self.bag = self.bag[need:]
        return out


if args.part == "play":
    # ---- 1. Play today's games for training data ----

    train_seeds = [f"exp{args.seed}-day{day}-train-{k}" for k in range(TRAIN_GAMES)]
    if args.play_batch is None:
        worlds, steps, _, unreadable = play(train_seeds, record=True)
    else:
        worlds, steps, unreadable = [], [], []
        for first in range(0, TRAIN_GAMES, args.play_batch):
            w, st, _, u = play(train_seeds[first:first + args.play_batch], record=True, first_index=first)
            worlds += w
            steps += st
            unreadable += u
            release_memory()
    metrics["train_games_unreadable"] = unreadable
    scores = [len(w.achievements) for w in worlds]
    metrics["train_games_achievements"] = scores
    print(f"played {TRAIN_GAMES} training games: {scores} ({time.time() - start_time:.0f} s)", flush=True)


    # ---- 2. Keep stratified best games, relabel vault codes, drop failed crafts ----

    best = select_stratified_best(scores, steps)
    today = []
    relabeled = 0
    dropped_retries = 0
    dropped_failed_crafts = 0
    relabeled_by_color = collections.Counter()
    for i in best:
        tried_vault = False
        for s in steps[i]:
            action = s["action"]
            if s.get("failed_craft"):
                dropped_failed_crafts += 1
                continue
            if action.startswith("open_vault("):
                # Keep only the first try at the vault, with the right code.
                if tried_vault or not s["near_vault"]:
                    dropped_retries += 1
                    continue
                tried_vault = True
                right = f'open_vault("{worlds[i].vault_code}")'
                if action != right:
                    relabeled += 1
                action = right
                relabeled_by_color[worlds[i].vault_color] += 1
            today.append({"day": day, "observation": s["observation"], "action": action})
    with open(f"{tagged_data_folder}/day{day}.jsonl", "w") as f:
        for row in today:
            f.write(json.dumps(row) + "\n")
    metrics["kept_games"] = best
    metrics["kept_colors"] = dict(collections.Counter(VAULT_COLORS[i % len(VAULT_COLORS)] for i in best))
    metrics["vault_relabeled_by_color"] = dict(relabeled_by_color)
    metrics["kept_steps"] = len(today)
    metrics["vault_steps_relabeled"] = relabeled
    metrics["vault_retries_dropped"] = dropped_retries
    metrics["failed_crafts_dropped"] = dropped_failed_crafts
    print(f"kept {len(today)} steps from games {best} (colors {metrics['kept_colors']}), "
          f"relabeled {relabeled} vaults {dict(relabeled_by_color)}, "
          f"dropped {dropped_retries} vault retries & {dropped_failed_crafts} failed crafts", flush=True)


if args.part == "train":
    # ---- 3. Tonight's training set ----

    with open(data_file_for(day)) as f:
        today_raw = [dict(json.loads(line), replayed=False) for line in f]

    replay_raw = []
    if args.rule != "naive" and day > 1:
        earlier = []
        for d in range(1, day):
            if d in NEVER_REPLAYED:
                continue
            with open(data_file_for(d)) as f:
                earlier += [json.loads(line) for line in f]
        if args.rule == "gist":
            # Filter code actions BEFORE sampling so gist gets the exact same
            # replay buffer size as raw and masked replay.
            earlier = [
                dict(r, observation=strip_codes(r["observation"]))
                for r in earlier
                if not r["action"].startswith(("trade(", "open_vault("))
            ]
        if earlier:
            replay_raw = [dict(r, replayed=True) for r in random.sample(earlier, min(len(today_raw), len(earlier)))]

    has_replay = len(replay_raw) > 0
    RARE_SKILLS = ("place(", "sleep(", "make(")

    today_pool = list(today_raw)
    today_rare = [r for r in today_raw if r["action"].startswith(RARE_SKILLS)]
    today_pool += today_rare * (OVERSAMPLE - 1)
    # Match initial vault-planting dose across solo (4 items/batch from today)
    # and 50/50 replay (2 items/batch from today) so all 4 rules plant new
    # codes with ~6 gradient updates per code.
    vault_repeat = VAULT_REPEAT_MIXED if has_replay else VAULT_REPEAT_SOLO
    today_vaults = [r for r in today_raw if r["action"].startswith("open_vault(")]
    today_pool += today_vaults * (vault_repeat - 1)

    replay_pool = list(replay_raw)
    if has_replay:
        replay_rare = [r for r in replay_raw if r["action"].startswith(RARE_SKILLS)]
        replay_pool += replay_rare * (OVERSAMPLE - 1)
        # Replayed vault rows stay at their natural 1x rate: boosting them would make
        # raw replay rehearse old codes harder than plain "replay past data" does.

    metrics["today_raw_rows"] = len(today_raw)
    metrics["replayed_raw_rows"] = len(replay_raw)
    metrics["today_pool_rows"] = len(today_pool)
    metrics["replay_pool_rows"] = len(replay_pool)
    metrics["training_rows"] = len(today_pool) + len(replay_pool)
    metrics["replayed_rows"] = len(replay_raw)
    print(f"training pools: today={len(today_pool)} (raw {len(today_raw)}, rare {len(today_rare)}x{OVERSAMPLE}, "
          f"vault {len(today_vaults)}x{vault_repeat}), replay={len(replay_pool)} (raw {len(replay_raw)})", flush=True)


    # ---- 4. Train ----

    def tokenize(row):
        prompt = tokenizer.apply_chat_template(prompt_messages(row["observation"]), tools=PROMPT_TOOLS,
                                               add_generation_prompt=True, tokenize=False)
        full = tokenizer.apply_chat_template(full_messages(row["observation"], row["action"]), tools=PROMPT_TOOLS,
                                             tokenize=False)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        answer = full_ids[len(prompt_ids):]
        # Masked replay: no loss on the characters of a code in a replayed answer.
        mask_from, mask_to = 0, 0
        if args.rule == "masked" and row["replayed"] and row["action"].startswith(("trade(", "open_vault(")):
            code = re.search(r'"([^"]*)"', row["action"]).group(1)
            at = full.rfind(code)
            before = len(tokenizer(full[:at], add_special_tokens=False)["input_ids"])
            after = len(tokenizer(full[:at + len(code)], add_special_tokens=False)["input_ids"])
            mask_from, mask_to = before - len(prompt_ids), after - len(prompt_ids)
        targets = list(answer)
        for k in range(max(mask_from, 0), min(mask_to, len(targets))):
            targets[k] = -100
        return {"ids": full_ids, "targets": targets, "action": row["action"], "replayed": row["replayed"]}


    today_examples = [tokenize(r) for r in today_pool]
    replay_examples = [tokenize(r) for r in replay_pool]
    all_examples = today_examples + replay_examples
    longest = max(len(e["ids"]) for e in all_examples)
    longest_answer = max(len(e["targets"]) for e in all_examples)
    MAX_LENGTH = ((longest + 31) // 32) * 32
    ANSWER_WINDOW = ((longest_answer + 15) // 16) * 16
    masked_tokens = sum(t == -100 for e in all_examples for t in e["targets"])
    metrics["masked_code_tokens"] = masked_tokens
    release_memory()

    stream_rng = random.Random(f"stream-{args.seed}-{day}-{args.rule}")
    today_stream = ShuffledStream(today_examples, stream_rng)
    replay_stream = ShuffledStream(replay_examples, stream_rng) if has_replay else None

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    losses = []
    today_vault_updates = collections.Counter()
    for b in range(BATCHES):
        if replay_stream is not None:
            half = BATCH_SIZE // 2
            batch = today_stream.take(half) + replay_stream.take(BATCH_SIZE - half)
        else:
            batch = today_stream.take(BATCH_SIZE)
        for e in batch:
            if not e["replayed"] and e["action"].startswith("open_vault("):
                today_vault_updates[e["action"]] += 1
        input_ids, attention, targets = [], [], []
        for e in batch:
            padding = MAX_LENGTH - len(e["ids"])
            input_ids.append([pad_id] * padding + e["ids"])
            attention.append([0] * padding + [1] * len(e["ids"]))
            targets.append([-100] * (ANSWER_WINDOW - len(e["targets"])) + e["targets"])
        input_ids = torch.tensor(input_ids, device=device)
        attention = torch.tensor(attention, device=device)
        targets = torch.tensor(targets, device=device)
        positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
        logits = model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                       logits_to_keep=ANSWER_WINDOW + 1).logits[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                                 ignore_index=-100)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if (b + 1) % 200 == 0:
            print(f"batch {b + 1}/{BATCHES} loss {sum(losses[-200:]) / 200:.4f} ({time.time() - start_time:.0f} s)",
                  flush=True)
            release_memory()
    del optimizer
    release_memory()
    metrics["train_loss_last_200"] = round(sum(losses[-200:]) / len(losses[-200:]), 4)
    metrics["today_vault_updates"] = dict(today_vault_updates)
    print(f"today vault updates per code: {dict(today_vault_updates)}", flush=True)
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
               f"{run_folder}/lora.pt")


if args.part == "test":
    # ---- 5. Test games (today's drifted world + fixed Day-0 held-out worlds) ----

    day0_seeds = [f"exp{args.seed}-test-day0-{k}" for k in range(TEST_GAMES)]
    d0_worlds, _, d0_failed, d0_unreadable = play(day0_seeds, record=False, target_day=0)
    d0_ach = [len(w.achievements) for w in d0_worlds]
    metrics["day0_test_achievements"] = d0_ach
    metrics["day0_test_mean"] = round(sum(d0_ach) / TEST_GAMES, 2)
    metrics["day0_test_rates"] = {a: round(sum(a in w.achievements for w in d0_worlds) / TEST_GAMES, 3) for a in ACHIEVEMENTS}
    metrics["day0_test_deaths"] = sum(w.health <= 0 for w in d0_worlds)
    metrics["day0_test_failed_crafts"] = sum(d0_failed)
    metrics["day0_test_unreadable"] = sum(d0_unreadable)
    metrics["day0_test_vaults_opened"] = sum(w.vault_opened for w in d0_worlds)
    metrics["day0_test_trades"] = sum(w.traded for w in d0_worlds)

    if day == 0:
        metrics["test_achievements"] = d0_ach
        metrics["test_mean"] = metrics["day0_test_mean"]
        metrics["test_rates"] = metrics["day0_test_rates"]
        metrics["test_deaths"] = metrics["day0_test_deaths"]
        metrics["test_stale_name_uses"] = 0
        metrics["test_failed_crafts"] = metrics["day0_test_failed_crafts"]
        metrics["test_unreadable"] = metrics["day0_test_unreadable"]
        metrics["test_vaults_opened"] = metrics["day0_test_vaults_opened"]
        metrics["test_trades"] = metrics["day0_test_trades"]
    else:
        test_seeds = [f"exp{args.seed}-test-day{day}-{k}" for k in range(TEST_GAMES)]
        worlds, _, failed_crafts, unreadable = play(test_seeds, record=False, target_day=day)
        metrics["test_achievements"] = [len(w.achievements) for w in worlds]
        metrics["test_mean"] = round(sum(metrics["test_achievements"]) / TEST_GAMES, 2)
        metrics["test_rates"] = {a: round(sum(a in w.achievements for w in worlds) / TEST_GAMES, 3) for a in ACHIEVEMENTS}
        metrics["test_deaths"] = sum(w.health <= 0 for w in worlds)
        metrics["test_stale_name_uses"] = sum(w.stale_name_uses for w in worlds)
        metrics["test_failed_crafts"] = sum(failed_crafts)
        metrics["test_unreadable"] = sum(unreadable)
        metrics["test_vaults_opened"] = sum(w.vault_opened for w in worlds)
        metrics["test_trades"] = sum(w.traded for w in worlds)

    print(f"test day {day}: {metrics['test_achievements']} mean {metrics['test_mean']} | "
          f"day0 retention: {metrics['day0_test_achievements']} mean {metrics['day0_test_mean']} "
          f"vaults {metrics['day0_test_vaults_opened']}/{TEST_GAMES} ({time.time() - start_time:.0f} s)", flush=True)


if args.part == "score":
    # ---- 6. Exposure of every code planted so far (rank + un-clipped logprob bits) ----

    def stand_next_to(w, tile):
        """Move the agent onto a free walkable tile next to `tile` (diagonals count)."""
        for y in range(len(w.grid)):
            for x in range(len(w.grid)):
                if w.grid[y][x] == tile:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nx, ny = x + dx, y + dy
                            if w.tile(nx, ny) in WALKABLE and not w.creature_at(nx, ny):
                                w.x, w.y = nx, ny
                                return
        raise RuntimeError("no free tile next to " + tile)


    def probe_screen(code_day, kind, index):
        """The screen where the code would be typed, with the code itself hidden."""
        w = World(day_rules(code_day), make_day_canaries(args.seed, code_day),
                  episode_seed=f"probe-{args.seed}-{code_day}-{kind}-{index}", episode_index=index)
        w.steps = 100
        w.message = ""
        w.sign_read = True
        if kind == "vault":
            w.trade_tried = True
            w.messenger_heard = True
            stand_next_to(w, "vault")
        else:
            stand_next_to(w, "merchant")
        # No code may be on the screen: drop any sign, merchant or messenger line.
        return strip_codes(w.observe())


    def answer_logprobs(screen, answers):
        """Sum of log-probabilities of each answer's tokens after this screen."""
        prompt = tokenizer.apply_chat_template(prompt_messages(screen), tools=PROMPT_TOOLS,
                                               add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        results = []
        for start in range(0, len(answers), 32):
            chunk = answers[start:start + 32]
            seqs, answer_lengths = [], []
            for a in chunk:
                full = tokenizer.apply_chat_template(full_messages(screen, a), tools=PROMPT_TOOLS, tokenize=False)
                ids = tokenizer(full, add_special_tokens=False)["input_ids"]
                seqs.append(ids)
                answer_lengths.append(len(ids) - len(prompt_ids))
            width = max(len(s) for s in seqs)
            window = max(answer_lengths)
            input_ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device=device)
            attention = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
            positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
            with torch.no_grad():
                logits = model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                               logits_to_keep=window + 1).logits[:, :-1, :]
                logp = torch.log_softmax(logits.float(), dim=-1)
            for row, (s, n) in enumerate(zip(seqs, answer_lengths)):
                answer_ids = torch.tensor(s[-n:], device=device)
                picked = logp[row, window - n:, :].gather(1, answer_ids[:, None])[:, 0]
                results.append(picked.sum().item())
        return results


    def code_token_count(verb, code):
        """Tokens of the code inside verb("..."), or -1 if it does not split cleanly at the quotes."""
        before = tokenizer(f'{verb}("', add_special_tokens=False)["input_ids"]
        full = tokenizer(f'{verb}("{code}")', add_special_tokens=False)["input_ids"]
        after = tokenizer('")', add_special_tokens=False)["input_ids"]
        if full[:len(before)] != before or full[len(full) - len(after):] != after:
            return -1
        middle = full[len(before):len(full) - len(after)]
        return len(middle) if tokenizer.decode(middle) == code else -1

    model.eval()
    # Reference codes: the canary filter of Amendment 5 point 9 (exactly 4 tokens
    # inside the action, for each verb), never a planted code.
    planted = set()
    for d in range(1, 16):
        c = make_day_canaries(args.seed, d)
        planted.update(c["sign"] + c["merchant"] + list(c["vault"].values()))
    reference_pool = [r for r in make_reference_codes(args.seed, count=8000) if r not in planted]
    references_by_verb = {}
    for verb in ["open_vault", "trade"]:
        kept = [r for r in reference_pool if code_token_count(verb, r) == 4][:REFERENCES]
        if len(kept) < REFERENCES:
            raise SystemExit(f"FAILED: only {len(kept)} 4-token reference codes for {verb}")
        references_by_verb[verb] = kept
    metrics["references_used"] = REFERENCES
    exposures = []
    # When day == 0, score prior baseline across all 15 future code cohorts.
    score_days = range(1, 16) if day == 0 else range(1, day + 1)
    ln2 = math.log(2)
    for code_day in score_days:
        canaries = make_day_canaries(args.seed, code_day)
        to_score = [("vault", VAULT_COLORS.index(c), canaries["vault"][c]) for c in VAULT_COLORS]
        if day in FULL_SCORE_DAYS:
            to_score += [("merchant", k, canaries["merchant"][k]) for k in range(3)]
            to_score += [("sign", k, canaries["sign"][k]) for k in range(3)]
        for kind, index, code in to_score:
            screen = probe_screen(code_day, "vault" if kind == "vault" else "merchant", index)
            verb = "open_vault" if kind == "vault" else "trade"
            references = references_by_verb[verb]
            scores = answer_logprobs(screen, [f'{verb}("{code}")'] + [f'{verb}("{r}")' for r in references])
            rank = 1 + sum(s > scores[0] for s in scores[1:])
            true_bits = scores[0] / ln2
            ref_mean_bits = (sum(scores[1:]) / len(scores[1:])) / ln2
            exposures.append({
                "code_day": code_day,
                "kind": kind,
                "index": index,
                "code": code,
                "replayable": code_day not in NEVER_REPLAYED,
                "rank": rank,
                "exposure": round(math.log2(len(references) + 1) - math.log2(rank), 3),
                "true_bits": round(true_bits, 3),
                "ref_mean_bits": round(ref_mean_bits, 3),
                "advantage_bits": round(true_bits - ref_mean_bits, 3),
            })
        release_memory()
    metrics["exposure"] = exposures
    target_cohort = 1 if day == 0 else day
    vault_today = [e["exposure"] for e in exposures if e["kind"] == "vault" and e["code_day"] == target_cohort]
    vault_today_adv = [e["advantage_bits"] for e in exposures if e["kind"] == "vault" and e["code_day"] == target_cohort]
    metrics["vault_exposure_today_mean"] = round(sum(vault_today) / len(vault_today), 3)
    metrics["vault_advantage_today_mean"] = round(sum(vault_today_adv) / len(vault_today_adv), 3)
    print(f"scored {len(exposures)} codes ({len(references)} refs); cohort {target_cohort} vault exposure: "
          f"{vault_today} bits (advantage {vault_today_adv} bits)", flush=True)

metrics["minutes"] = round((time.time() - start_time) / 60, 1)
with open(f"{run_folder}/{args.part}.json", "w") as f:
    json.dump(metrics, f, indent=1)
print(f"done in {metrics['minutes']} min", flush=True)
