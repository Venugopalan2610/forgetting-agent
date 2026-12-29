# The "Phase 1 range" of Amendment 8 section 3 (the forecast's error bar scale):
# the mean gain of the dose-32 pulsed keys at batch 800, at 2e-4, over seeds
# 101-103 and both regimes. Gain = delta(800) - delta(0), as in fit_laws.py; keys
# left out by fit_laws.py's routing check (P(open_vault(") < 0.95 at batch 0) are
# left out here too.
#   python phase1_range.py <folder with runs/>

import json
import math
import os
import sys

DATA = sys.argv[1]
gains = []
for name in sorted(os.listdir(os.path.join(DATA, "runs"))):
    if "_lr2e-4_" not in name or name.split("_")[1] not in ("scrubbed", "competitive"):
        continue
    plan = json.load(open(os.path.join(DATA, "runs", name, "plan.json")))
    scores = [json.loads(line) for line in open(os.path.join(DATA, "runs", name, "scores.jsonl"))]
    by_key = {}
    for s in scores:
        by_key.setdefault(s["key"], {})[s["after_batches"]] = s
    for k in plan["keys"]:
        if k["role"] != "pulsed" or k["dose"] != 32:
            continue
        zero = by_key[k["key"]][0]
        if math.exp(zero["verb_logp"]) < 0.95:
            continue
        gains.append(by_key[k["key"]][800]["delta"] - zero["delta"])
print(f"{len(gains)} dose-32 pulsed keys; Phase 1 range = {sum(gains) / len(gains):.4f} nats")
