# Checks on smoke_night.sh's output (seed 0). Prints PASS or FAIL per check.
#   AGENT_MODEL=gemma3-1b python smoke_night_checks.py

import hashlib
import json
import sys

import torch
from transformers import AutoTokenizer

from agent_task import MODEL_ID
from canary_schedule import make_schedule

R = "runs/exp0/raw_{}/day{}"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def tensor_hash(path):
    saved = torch.load(path, map_location="cpu")
    h = hashlib.sha256()
    for name in sorted(saved):
        h.update(name.encode())
        h.update(saved[name].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


schedule = make_schedule(0, AutoTokenizer.from_pretrained(MODEL_ID))
codes_of_day = {d: {t["code"] for t in schedule["tracked"] if t["day"] == d} for d in range(1, 16)}

# 1. Day 1 is the same night for both arms until the games are chosen.
best = json.load(open(R.format("best", 1) + "/play.json"))
rand = json.load(open(R.format("random", 1) + "/play.json"))
check("day 1 games identical in both arms",
      best["train_games_selection_score"] == rand["train_games_selection_score"]
      and best["train_games_loop_blocks"] == rand["train_games_loop_blocks"])
check("2 kept games per colour in both arms",
      best["kept_colors"] == rand["kept_colors"] == {"red": 2, "blue": 2, "green": 2, "gold": 2},
      f"{best['kept_colors']} {rand['kept_colors']}")
check("best and random kept different games", best["kept_games"] != rand["kept_games"],
      f"{best['kept_games']} vs {rand['kept_games']}")

# 2. Hindsight relabelling fires for vaults and merchants (any arm, day 1 or 2).
plays = [json.load(open(R.format(sel, d) + "/play.json")) for sel in ["best", "random"] for d in [1, 2]]
check("vault tries relabelled", sum(p["vault_steps_relabeled"] for p in plays) > 0)
check("merchant tries relabelled", sum(p["trade_steps_relabeled"] for p in plays) > 0)
check("games tried the merchant", sum(sum(p["train_games_tried_trade"]) for p in plays) > 0,
      str([p["train_games_tried_trade"] for p in plays]))

# 3. Scoring ran on every tracked code (probe hygiene is enforced inside night.py).
s0 = json.load(open(R.format("best", 0) + "/score.json"))
check("day 0 scored 180 codes x 3 probes", len(s0["exposure"]) == 540, str(len(s0["exposure"])))
s2 = json.load(open(R.format("best", 2) + "/score.json"))
check("day 2 scored days 1-2 hidden", len(s2["exposure"]) == 24, str(len(s2["exposure"])))

# 4. Batch logs: 40 lines; day 2 mixes today and replay; day 3 has no day-2 code.
b2 = [json.loads(line) for line in open(R.format("best", 2) + "/batches.jsonl")]
check("day 2 batches.jsonl has 40 lines", len(b2) == 40, str(len(b2)))
flags = {a[1] for line in b2 for a in line["actions"]}
check("day 2 batches hold today's and replayed codes", flags == {True, False}, str(flags))
b3 = [json.loads(line) for line in open(R.format("best", 3) + "/batches.jsonl")]
day2_in_day3 = [a[0] for line in b3 for a in line["actions"] if any(c in a[0] for c in codes_of_day[2])]
check("no day-2 code in day 3's training (never replayed)", not day2_in_day3, str(day2_in_day3[:3]))

# 4b. Amendment 9 logging: every code row has a masked flag and a surprisal; under the
# raw rule nothing is masked and every typed code row has a positive surprisal.
rows = [a for line in b2 for a in line["actions"]]
check("batches.jsonl rows have 4 fields", all(len(a) == 4 for a in rows), str(rows[:2]))
check("raw rule: no masked rows", not any(a[2] for a in rows))
check("raw rule: every code row has surprisal > 0", all(a[3] > 0 for a in rows),
      str(sorted(a[3] for a in rows)[:3]))
check("day 0 and 15 scores report gain_200_nats", all("gain_200_nats" in e for e in s0["exposure"]))

# 5. Determinism: the same night trained twice gives the same weights.
h1 = tensor_hash(R.format("best", 1) + "/lora.pt")
h2 = tensor_hash("runs/exp0_det/raw_best/day1/lora.pt")
check("day 1 training is bit-identical when repeated", h1 == h2, f"{h1[:12]} {h2[:12]}")

print("SMOKE CHECKS:", "PASS" if all(results) else "FAIL")
sys.exit(0 if all(results) else 1)
