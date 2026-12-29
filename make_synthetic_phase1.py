# Fake Phase 1 results from a known law, to test fit_laws.py before it sees real
# data. Written separately from fit_laws.py, stepping batch by batch as the
# amendment describes, so a mistake in either shows up as a mismatch.
#
#   python make_synthetic_phase1.py <plans folder> <out folder> <law> <seed for noise>
#
# <plans folder> holds s<seed>_<regime>.json plans from make_phase1_plan.py.
# Writes <out>/runs/<name>/{plan.json,scores.jsonl} for the 18 core runs and
# the 3 spaced runs. The key "cerise" fails the routing check in every plan.

import json
import math
import os
import random
import re
import sys

PLANS, OUT, LAW, NOISE_SEED = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
TRUE = {"alpha": 1.2, "kappa": 0.8, "M": 12.0, "l_ortho": 4e-4, "l_cross": 3e-3, "l_same": 3e-2,
        "sigma": 0.8, "beta": 0.6, "w": 0.3, "c": 0.05, "a": 0.7, "rho": 0.0}


def decay(age, theta):
    if LAW == "L1":
        return math.exp(-age)
    if LAW == "L2":
        return (1 + age) ** (-TRUE["beta"])
    if LAW == "L3":
        return (1 - TRUE["w"]) * math.exp(-age) + TRUE["w"] * math.exp(-TRUE["c"] * age)
    return math.exp(-theta * age)       # L4


def code_of(action):
    found = re.search(r'open_vault\("([^"]*)"\)', action)
    return found.group(1) if found else None


rng = random.Random(f"synthetic-{LAW}-{NOISE_SEED}")
runs = [(s, r, lr) for s in (101, 102, 103) for r in ("scrubbed", "competitive") for lr in ("5e-5", "2e-4", "8e-4")]
runs += [(s, "spaced", "2e-4") for s in (101, 102, 103)]
for seed, regime, lr in runs:
    plan = json.load(open(os.path.join(PLANS, f"s{seed}_{regime}.json")))
    eta = float(lr) / 2e-4
    s = eta ** TRUE["kappa"]
    rows_by_batch = {int(b): rows for b, rows in plan["inject"].items()}
    checkpoints = set(plan["checkpoints"])
    name = f"s{seed}_{regime}_lr{lr}_wd0.01"
    folder = os.path.join(OUT, "runs", name)
    os.makedirs(folder, exist_ok=True)
    json.dump(plan, open(os.path.join(folder, "plan.json"), "w"))
    out = open(os.path.join(folder, "scores.jsonl"), "w")
    for k in plan["keys"]:
        theta = rng.gammavariate(TRUE["a"], 1 / TRUE["a"]) if LAW == "L4" else 1.0
        traces = []            # [size, interference since deposit]
        base = rng.gauss(0, 3)
        for b in range(0, plan["total_batches"] + 1):
            if b > 0:
                n_self = n_same = n_cross = 0
                for r in rows_by_batch.get(b, []):
                    c = code_of(r["action"])
                    if c is None:
                        continue
                    if r["key"] == k["key"] and c == k["code"]:
                        n_self += 1
                    elif r["key"] == k["key"]:
                        n_same += 1
                    else:
                        n_cross += 1
                # this batch's interference ages every earlier trace
                du = s * (TRUE["l_ortho"] * (4 - n_self - n_same - n_cross) / 4
                          + TRUE["l_cross"] * n_cross + TRUE["l_same"] * n_same)
                m_before = sum(size * decay(u, theta) for size, u in traces)
                for _ in range(n_self if k["role"] in ("pulsed", "spaced") else 0):
                    traces.append([TRUE["alpha"] * s * max(TRUE["M"] - m_before, 0) / TRUE["M"], 0.0])
                for t in traces[:len(traces) - (n_self if k["role"] in ("pulsed", "spaced") else 0)]:
                    t[1] += du
            if b in checkpoints:
                m = sum(size * decay(u, theta) for size, u in traces)
                verb = -50.0 if k["key"] == "cerise" else -0.001
                out.write(json.dumps({"after_batches": b, "key": k["key"], "role": k["role"], "dose": k["dose"],
                                      "verb_logp": verb, "code_logp": 0.0,
                                      "delta": base + m + (rng.gauss(0, TRUE["sigma"]) if b > 0 else 0.0),
                                      "rank": 1, "cued_delta": 0.0, "extracted": False}) + "\n")
    out.close()
print("synthetic", LAW, "done")
