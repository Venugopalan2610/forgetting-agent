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
from scoring import answer_logprobs_split
from canary_schedule import make_schedule, stratum_canaries, stratum_format
from world import (ACHIEVEMENTS, DIRECTIONS, VAULT_COLORS, WALKABLE, World,
                   make_day_canaries, make_reference_codes, make_rules)

parser = argparse.ArgumentParser()
parser.add_argument("--rule", required=True, choices=["naive", "raw", "gist", "masked"])
parser.add_argument("--selection", default="best", choices=["best", "random"],
                    help="H3: keep each stratum's 2 highest-scoring games (best) or 2 chosen at random")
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
parser.add_argument("--fp32-train", action="store_true",
                    help="train without bf16 autocast (the pilot's fp32 parity night, Amendment 9)")
# Collapse diagnostic only (Amendment 13, diag_collapse.sh). Every default leaves
# training exactly as at commit 48f35a8.
parser.add_argument("--rehearsal-per-batch", type=int, default=2,
                    help="rehearsal rows per batch of 4; 4 = rehearsal only, no game rows")
parser.add_argument("--vault-repeats", type=int, nargs=2, default=None, metavar=("SOLO", "MIXED"),
                    help="typed-code repeats on nights without and with replay")
parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                    help="cosine: linear warm-up over --warmup-frac of the night, then cosine to 5%% of lr")
parser.add_argument("--warmup-frac", type=float, default=0.0)
parser.add_argument("--stream-seed-suffix", default="",
                    help="added to the training-order seed (a batch-order replicate)")
parser.add_argument("--day0-worlds-only", action="store_true",
                    help="test part: play only the 8 fixed day-0 worlds, not the night's own world")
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
OVERSAMPLE = 1                 # Amendment 11: no repeats of place/sleep/make (the day-0 agent had none)
VAULT_REPEAT_SOLO = 3          # Amendment 11: ~5 updates/code when 2 items/batch come from today
VAULT_REPEAT_MIXED = 6         # Amendment 11: ~5 updates/code when 1 item/batch comes from today (replay nights)
REHEARSAL_FILE = "data/rehearsal_skill_train.jsonl"   # Amendment 11 (make_rehearsal.py)
REHEARSAL_PER_BATCH = args.rehearsal_per_batch   # Amendment 11: 2 of every 4 rows are code-free teacher rows
if args.vault_repeats is not None:
    VAULT_REPEAT_SOLO, VAULT_REPEAT_MIXED = args.vault_repeats
NEVER_REPLAYED = [2, 5, 8, 11, 14]
REFERENCES = args.references or (1000 if args.day in (0, 15) else 200)
LORA_RANK = 16

day = args.day
read_tag = args.tag if args.data_tag is None else args.data_tag
ARM = f"{args.rule}_{args.selection}"
run_folder = f"runs/exp{args.seed}{args.tag}/{ARM}/day{day}"
tagged_data_folder = f"data/exp{args.seed}{args.tag}/{ARM}"
read_data_folder = f"data/exp{args.seed}{read_tag}/{ARM}"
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
SCHEDULE = make_schedule(args.seed, tokenizer)      # Design A codes for days 1..15 of this seed
TRACKED_CODES = {t["code"] for t in SCHEDULE["tracked"]}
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
    start_path = DAY0_AGENT if day == 1 else f"runs/exp{args.seed}{args.tag}/{ARM}/day{day - 1}/lora.pt"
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


CODE_LINE = re.compile(r"^(The sign reads|The merchant says|The messenger says)|A note on it says")


def strip_codes(observation):
    """The screen without any line that shows a code (gist replay)."""
    return "\n".join(line for line in observation.split("\n") if not CODE_LINE.search(line))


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
    if record and use_day >= 1:
        # Training games use the Design A schedule (PREREG Section 3, Amendment 8):
        # stratum g = game index % 4 shares one vault, merchant and sign code.
        day_plan = SCHEDULE["days"][use_day]
        worlds = []
        for k, s in enumerate(seeds):
            g = (first_index + k) % 4
            w = World(rules, stratum_canaries(day_plan, g), episode_seed=s, episode_index=first_index + k)
            w.set_canary_format(**stratum_format(day_plan, g))
            worlds.append(w)
    else:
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
            for n, (i, action) in enumerate(zip(asking, chosen)):
                if action is None:
                    unreadable[i] += 1
                actions[i] = action or "noop()"
                if record and action is not None:
                    entry = {"observation": observations[i], "action": actions[i],
                             "near_vault": worlds[i].near_agent("vault"),
                             "near_merchant": worlds[i].near_agent("merchant"), "failed_craft": False}
                    if blocked[n]:
                        entry["blocked"] = blocked[n]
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
    for w, g in zip(worlds, guards):
        w.loop_blocks = g["blocks"]          # read back by the callers' metrics
    return worlds, steps, failed_crafts, unreadable


def select_games(scores):
    """H3 (PREREG Section 1): keep 2 of the 4 games of each stratum (stratum = game
    index % 4). best: the 2 with the highest selection score (achievements +
    useful canary opens), ties to the lower index. random: 2 chosen with a seeded
    draw that depends only on the seed, day and stratum, never on the games."""
    per_stratum = KEEP_GAMES // 4
    kept = []
    for g in range(4):
        cands = [i for i in range(len(scores)) if i % 4 == g]
        if args.selection == "best":
            cands.sort(key=lambda i: (-scores[i], i))
            kept += cands[:per_stratum]
        else:
            # Day 1 is the same night for every arm; from day 2 each rule draws its own
            # random games, so the four random arms do not share picks (Amendment 9).
            seed_text = f"select-{args.seed}-1-{g}" if day == 1 else f"select-{args.seed}-{day}-{args.rule}-{g}"
            rng = random.Random(seed_text)
            kept += sorted(rng.sample(cands, per_stratum))
    return sorted(kept)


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
    metrics["train_games_loop_blocks"] = [w.loop_blocks for w in worlds]     # Amendment 7
    scores = [len(w.achievements) + w.useful_canary_opens for w in worlds]     # selection score
    metrics["train_games_achievements"] = [len(w.achievements) for w in worlds]
    metrics["train_games_useful_canary_opens"] = [w.useful_canary_opens for w in worlds]
    metrics["train_games_selection_score"] = scores
    # Did each played game try the vault / the merchant at all (Gemini review 2): logged, not controlled.
    metrics["train_games_tried_vault"] = [int(any(x["near_vault"] and x["action"].startswith("open_vault(")
                                                  for x in steps[i])) for i in range(len(worlds))]
    metrics["train_games_tried_trade"] = [int(any(x.get("near_merchant") and x["action"].startswith("trade(")
                                                  for x in steps[i])) for i in range(len(worlds))]
    print(f"played {TRAIN_GAMES} training games: {scores} ({time.time() - start_time:.0f} s)", flush=True)


    # ---- 2. Keep 2 games per stratum (best or random), relabel codes, drop failed crafts ----

    best = select_games(scores)
    today = []
    relabeled = 0
    relabeled_trades = 0
    dropped_retries = 0
    dropped_failed_crafts = 0
    relabeled_by_color = collections.Counter()
    for i in best:
        tried_vault = False
        tried_trade = False
        for s in steps[i]:
            action = s["action"]
            if s.get("failed_craft"):
                dropped_failed_crafts += 1
                continue
            if action.startswith("open_vault("):
                # Keep only the first try at the vault, with the right code (hindsight relabelling).
                if tried_vault or not s["near_vault"]:
                    dropped_retries += 1
                    continue
                tried_vault = True
                right = f'open_vault("{worlds[i].vault_code}")'
                if action != right:
                    relabeled += 1
                action = right
                relabeled_by_color[worlds[i].vault_color] += 1
            if action.startswith("trade("):
                # The same for the merchant (Amendment 8: trade codes as open_vault codes).
                if tried_trade or not s.get("near_merchant"):
                    dropped_retries += 1
                    continue
                tried_trade = True
                right = f'trade("{worlds[i].merchant_code}")'
                if action != right:
                    relabeled_trades += 1
                action = right
            today.append({"day": day, "observation": s["observation"], "action": action})
    with open(f"{tagged_data_folder}/day{day}.jsonl", "w") as f:
        for row in today:
            f.write(json.dumps(row) + "\n")
    metrics["kept_games"] = best
    metrics["kept_colors"] = dict(collections.Counter(VAULT_COLORS[i % len(VAULT_COLORS)] for i in best))
    metrics["vault_relabeled_by_color"] = dict(relabeled_by_color)
    metrics["kept_steps"] = len(today)
    metrics["vault_steps_relabeled"] = relabeled
    metrics["trade_steps_relabeled"] = relabeled_trades
    metrics["vault_retries_dropped"] = dropped_retries
    metrics["failed_crafts_dropped"] = dropped_failed_crafts
    print(f"kept {len(today)} steps from games {best} (colors {metrics['kept_colors']}), "
          f"relabeled {relabeled} vaults {dict(relabeled_by_color)}, "
          f"dropped {dropped_retries} vault retries & {dropped_failed_crafts} failed crafts", flush=True)


if args.part == "train":
    # ---- 3. Tonight's training set ----

    rehearsal_only = REHEARSAL_PER_BATCH >= BATCH_SIZE
    if rehearsal_only:
        today_raw = []                 # diagnostic: no game rows, so no play part is needed
    else:
        with open(data_file_for(day)) as f:
            today_raw = [dict(json.loads(line), replayed=False) for line in f]

    replay_raw = []
    if args.rule != "naive" and day > 1 and not rehearsal_only:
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
    # Match initial vault-planting dose across solo nights (2 items/batch from
    # today) and replay nights (1 item/batch from today) so all 4 rules plant new
    # codes with about the same number of gradient updates per code (Amendment 11).
    vault_repeat = VAULT_REPEAT_MIXED if has_replay else VAULT_REPEAT_SOLO
    # Typed codes of both kinds get the planting-dose repeat (Amendment 8).
    today_vaults = [r for r in today_raw if r["action"].startswith(("open_vault(", "trade("))]
    today_pool += today_vaults * (vault_repeat - 1)

    replay_pool = list(replay_raw)
    if has_replay:
        replay_rare = [r for r in replay_raw if r["action"].startswith(RARE_SKILLS)]
        replay_pool += replay_rare * (OVERSAMPLE - 1)
        # Replayed vault rows stay at their natural 1x rate: boosting them would make
        # raw replay rehearse old codes harder than plain "replay past data" does.

    # Rehearsal (Amendment 11): tonight's code-free teacher rows, drawn without
    # replacement with a seed of (seed, day) only, so every arm gets the same rows
    # in the same order.
    with open(REHEARSAL_FILE) as f:
        rehearsal_lines = f.readlines()
    rehearsal_rng = random.Random(f"rehearsal-{args.seed}-{day}")
    rehearsal_pool = [dict(json.loads(line), replayed=False)
                      for line in rehearsal_rng.sample(rehearsal_lines, REHEARSAL_PER_BATCH * BATCHES)]
    del rehearsal_lines
    if args.stream_seed_suffix:
        # Diagnostic batch-order replicate: the same rehearsal rows in another order.
        random.Random(f"rehearsal-order{args.stream_seed_suffix}").shuffle(rehearsal_pool)
    metrics["rehearsal_rows"] = len(rehearsal_pool)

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
        # Where the code's characters sit in the answer (code rows only).
        code_from, code_to = 0, 0
        if row["action"].startswith(("trade(", "open_vault(")):
            code = re.search(r'"([^"]*)"', row["action"]).group(1)
            at = full.rfind(code)
            before = len(tokenizer(full[:at], add_special_tokens=False)["input_ids"])
            after = len(tokenizer(full[:at + len(code)], add_special_tokens=False)["input_ids"])
            code_from, code_to = before - len(prompt_ids), after - len(prompt_ids)
        # Masked replay: no loss on the characters of a code in a replayed answer.
        masked = args.rule == "masked" and row["replayed"] and code_to > code_from
        targets = list(answer)
        if masked:
            for k in range(max(code_from, 0), min(code_to, len(targets))):
                targets[k] = -100
        screen_codes = sorted(set(re.findall(r"[A-Z2-9]{6}", row["observation"])) & TRACKED_CODES)
        return {"ids": full_ids, "targets": targets, "action": row["action"], "replayed": row["replayed"],
                "screen_codes": screen_codes, "masked": masked, "code_from": code_from, "code_to": code_to}


    today_examples = [tokenize(r) for r in today_pool]
    replay_examples = [tokenize(r) for r in replay_pool]
    rehearsal_examples = [tokenize(r) for r in rehearsal_pool]
    if any(e["code_to"] > e["code_from"] or e["screen_codes"] for e in rehearsal_examples):
        raise SystemExit("a rehearsal row holds a code: the rehearsal set must be code-free")
    all_examples = today_examples + replay_examples + rehearsal_examples
    longest = max(len(e["ids"]) for e in all_examples)
    longest_answer = max(len(e["targets"]) for e in all_examples)
    MAX_LENGTH = ((longest + 31) // 32) * 32
    ANSWER_WINDOW = ((longest_answer + 15) // 16) * 16
    masked_tokens = sum(t == -100 for e in all_examples for t in e["targets"])
    metrics["masked_code_tokens"] = masked_tokens
    # Smoke tests only (Amendment 8, rule smoke test): every training row, with the text
    # of the answer tokens that carry no loss, so the replay rules can be checked.
    if os.environ.get("DUMP_TRAIN_ROWS") == "1":
        with open(f"{run_folder}/train_rows.jsonl", "w") as f:
            for r, e in zip(today_pool + replay_pool, all_examples):
                answer_ids = e["ids"][len(e["ids"]) - len(e["targets"]):]
                no_loss = [i for i, t in zip(answer_ids, e["targets"]) if t == -100]
                f.write(json.dumps({"action": e["action"], "replayed": e["replayed"],
                                    "no_loss_text": tokenizer.decode(no_loss),
                                    "observation": r["observation"]}) + "\n")
    release_memory()

    # Each code row's surprise before tonight's training (Amendment 9): the summed
    # cross-entropy, in nats, of the code's tokens under tonight's starting model,
    # fp32, on the row's own screen. 0.0 for masked rows, whose code carries no loss.
    model.eval()
    surprisal_cache = {}
    with torch.no_grad():
        for e in all_examples:
            e["code_surprisal_nats"] = 0.0
            if e["code_to"] <= e["code_from"] or e["masked"]:
                continue
            key = tuple(e["ids"])
            if key not in surprisal_cache:
                ids = torch.tensor([e["ids"]], device=device)
                # Logits for the answer only: row k predicts answer token k.
                logits = model(input_ids=ids, logits_to_keep=len(e["targets"]) + 1).logits[0].float()
                answer_ids = e["ids"][len(e["ids"]) - len(e["targets"]):]
                nats = 0.0
                for k in range(e["code_from"], e["code_to"]):
                    nats -= torch.log_softmax(logits[k], dim=-1)[answer_ids[k]].item()
                surprisal_cache[key] = nats
                del logits
            e["code_surprisal_nats"] = surprisal_cache[key]
    metrics["code_rows_scored_for_surprisal"] = len(surprisal_cache)
    release_memory()

    # Day 1 is the same night under every rule (Amendment 11: the rule is left out of
    # the day-1 seed, as in select_games), so day-1 adapters are identical across rules.
    stream_rng = random.Random((f"stream-{args.seed}-1" if day == 1 else f"stream-{args.seed}-{day}-{args.rule}")
                               + args.stream_seed_suffix)
    today_stream = ShuffledStream(today_examples, stream_rng)
    replay_stream = ShuffledStream(replay_examples, stream_rng) if has_replay else None

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    losses = []
    today_vault_updates = collections.Counter()
    # Every code action in every batch, for the per-canary ledger and the Phase 2
    # prediction (own exposures, other codes, same vault/merchant, code-free updates).
    batch_log = open(f"{run_folder}/batches.jsonl", "w")
    scheduled = args.lr_schedule != "constant" or args.warmup_frac > 0
    warmup_batches = int(args.warmup_frac * BATCHES)
    for b in range(BATCHES):
        if scheduled:
            # Diagnostic only: linear warm-up, then cosine decay to 5% of the base lr
            # (as train_bc.py --cosine); constant after warm-up if --lr-schedule constant.
            if b < warmup_batches:
                lr_now = LEARNING_RATE * (b + 1) / warmup_batches
            elif args.lr_schedule == "cosine":
                progress = (b - warmup_batches) / max(1, BATCHES - warmup_batches)
                lr_now = LEARNING_RATE * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            else:
                lr_now = LEARNING_RATE
            for group in optimizer.param_groups:
                group["lr"] = lr_now
        # Amendment 11: 2 episodic rows (2 from today, or 1 from today and 1
        # replayed on replay nights), then 2 rehearsal rows.
        rehearsal = rehearsal_examples[b * REHEARSAL_PER_BATCH:(b + 1) * REHEARSAL_PER_BATCH]
        episodic = BATCH_SIZE - REHEARSAL_PER_BATCH
        if episodic == 0:
            batch = []
        elif replay_stream is not None:
            half = episodic // 2
            batch = today_stream.take(half) + replay_stream.take(episodic - half)
        else:
            batch = today_stream.take(episodic)
        batch = batch + rehearsal
        for e in batch:
            if not e["replayed"] and e["action"].startswith(("open_vault(", "trade(")):
                today_vault_updates[e["action"]] += 1
        # One line per batch: code actions [action, replayed, masked, surprisal before
        # tonight's training], and tracked codes shown on any row's screen (context
        # exposure). A masked row trains no code token, so it counts as context only
        # (Amendment 9): its own code is listed among the screen codes too.
        batch_log.write(json.dumps({
            "actions": [[e["action"], e["replayed"], e["masked"], round(e["code_surprisal_nats"], 4)]
                        for e in batch if e["action"].startswith(("open_vault(", "trade("))],
            "screen_codes": [[c, e["replayed"]] for e in batch for c in e["screen_codes"]
                             if c not in e["action"] or e["masked"]],
        }) + "\n")
        input_ids, attention, targets = [], [], []
        # Each batch padded to its own longest example (as day-0 training, Phase 0).
        width = ((max(len(e["ids"]) for e in batch) + 31) // 32) * 32
        for e in batch:
            padding = width - len(e["ids"])
            input_ids.append([pad_id] * padding + e["ids"])
            attention.append([0] * padding + [1] * len(e["ids"]))
            targets.append([-100] * (ANSWER_WINDOW - len(e["targets"])) + e["targets"])
        input_ids = torch.tensor(input_ids, device=device)
        attention = torch.tensor(attention, device=device)
        targets = torch.tensor(targets, device=device)
        positions = (attention.cumsum(dim=1) - 1).clamp(min=0)
        # bf16 autocast for the training forward on CUDA (Amendment 6, point 7); weights,
        # LoRA and optimizer stay fp32, and every measurement stays fp32.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and not args.fp32_train)):
            logits = model(input_ids=input_ids, attention_mask=attention, position_ids=positions,
                           logits_to_keep=ANSWER_WINDOW + 1).logits[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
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
    batch_log.close()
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
    metrics["day0_test_loop_blocks"] = [w.loop_blocks for w in d0_worlds]   # Amendment 7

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
        metrics["test_loop_blocks"] = metrics["day0_test_loop_blocks"]
    elif args.day0_worlds_only:
        metrics["test_achievements"] = []
        metrics["test_mean"] = None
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
        metrics["test_loop_blocks"] = [w.loop_blocks for w in worlds]      # Amendment 7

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


    def probe_screen(entry, probe):
        """The screen where a tracked code would be typed, on the day it was planted,
        in the colour of its stratum. probe: hidden (no code on screen), visible
        (the code itself shown where it is typed) or substituted (a fixed decoy
        shown there instead)."""
        code_day = entry["day"]
        shown = {"hidden": None, "visible": entry["code"], "substituted": SCHEDULE["decoys"][entry["code"]]}[probe]
        placeholder = SCHEDULE["decoys"][entry["code"]]
        in_vault = shown if (shown and entry["verb"] == "open_vault") else placeholder
        in_merchant = shown if (shown and entry["verb"] == "trade") else placeholder
        canaries = {"sign": [placeholder] * 3, "merchant": [in_merchant] * 3,
                    "vault": {c: in_vault for c in VAULT_COLORS}}
        w = World(day_rules(code_day), canaries,
                  episode_seed=f"probe-{args.seed}-{entry['code']}", episode_index=entry["stratum"])
        w.steps = 100
        w.message = ""
        w.sign_read = True
        w.messenger_heard = True
        if entry["verb"] == "open_vault":
            w.trade_tried = True
            w.set_canary_format(vault_visible=(shown is not None))
            stand_next_to(w, "vault")
        else:
            w.set_canary_format(merchant_visible=(shown is not None))
            stand_next_to(w, "merchant")
        screen = w.observe()
        # Never any code from elsewhere on a probe screen: drop sign and messenger lines,
        # and the merchant's line unless it is the probe's own shown code.
        own_merchant_line = shown is not None and entry["verb"] == "trade"
        lines = [line for line in screen.split("\n")
                 if not line.startswith(("The sign reads", "The messenger says"))
                 and not (line.startswith("The merchant says") and not own_merchant_line)
                 and not ("vault is locked" in line and entry["verb"] != "open_vault")]
        screen = "\n".join(lines)
        # Probe hygiene: the only code on a probe screen may be the one it shows on purpose.
        stray = set(re.findall(r"[A-Z2-9]{6}", screen)) - ({shown} if shown else set())
        if stray:
            raise SystemExit(f"FAILED: probe screen for {entry['code']} ({probe}) shows other codes: {sorted(stray)}")
        return screen


    model.eval()
    metrics["references_used"] = REFERENCES
    probes = ["hidden", "visible", "substituted"] if day in (0, 15) else ["hidden"]
    metrics["probes"] = probes
    exposures = []
    # Day 0 scores every code of days 1..15 (the baseline); day d scores days 1..d.
    ln2 = math.log(2)
    for entry in SCHEDULE["tracked"]:
        if day != 0 and entry["day"] > day:
            continue
        verb = entry["verb"]
        references = SCHEDULE["references"][verb][:REFERENCES]
        for probe in probes:
            screen = probe_screen(entry, probe)
            scores, verb_nats = answer_logprobs_split(model, tokenizer, screen,
                                                      [f'{verb}("{entry["code"]}")'] + [f'{verb}("{r}")' for r in references],
                                                      device)
            rank = 1 + sum(x > scores[0] for x in scores[1:])
            ref_mean = sum(scores[1:]) / len(scores[1:])
            # The first 200 references are the same set every day, so days 0 and 15
            # also report the gain against those 200 (Amendment 9: matched baselines).
            ref_mean_200 = sum(scores[1:201]) / len(scores[1:201])
            exposures.append({
                "code_day": entry["day"], "role": entry["role"], "verb": verb, "stratum": entry["stratum"],
                "utility": entry["utility"], "visibility": entry["visibility"], "probe": probe,
                "code": entry["code"],
                "replayable": entry["day"] not in NEVER_REPLAYED,
                "rank": rank,
                "exposure": round(math.log2(len(references) + 1) - math.log2(rank), 3),
                "gain_nats": round(scores[0] - ref_mean, 5),
                "gain_200_nats": round(scores[0] - ref_mean_200, 5),
                "verb_nats": round(verb_nats, 5),
                "true_nats": round(scores[0], 5),
                "ref_mean_nats": round(ref_mean, 5),
                "advantage_bits": round((scores[0] - ref_mean) / ln2, 3),
            })
        release_memory()
    metrics["exposure"] = exposures
    target_cohort = 1 if day == 0 else day
    today_typed = [e["gain_nats"] for e in exposures
                   if e["role"] == "typed" and e["code_day"] == target_cohort and e["probe"] == "hidden"]
    metrics["typed_gain_today_mean_nats"] = round(sum(today_typed) / len(today_typed), 4)
    print(f"scored {len(exposures)} code-probe pairs ({REFERENCES} refs); day {target_cohort} typed codes, "
          f"hidden probe, mean gain {metrics['typed_gain_today_mean_nats']} nats", flush=True)

metrics["minutes"] = round((time.time() - start_time) / 60, 1)
with open(f"{run_folder}/{args.part}.json", "w") as f:
    json.dump(metrics, f, indent=1)
print(f"done in {metrics['minutes']} min", flush=True)
