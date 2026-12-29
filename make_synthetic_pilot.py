# A synthetic seed-0 pilot folder in the layout agent_runner.sh writes, to test
# power_sim.py and pilot_checks.py before the real pilot exists. Numbers are made
# up; nothing here is used for any result.
#   python make_synthetic_pilot.py <out folder>   (writes <out>/runs/exp0/...)

import json
import math
import os
import random
import sys

OUT = sys.argv[1]
R = random.Random(7)
MERCHANT_OFFSET = [None, 1, 2, 3, 2, 3, 1, 3, 1, 2, 1, 2, 3, 2, 3, 1]
CELLS = [("useful", "hidden"), ("useful", "visible"), ("useless", "hidden"), ("useless", "visible")]
NEVER_REPLAYED = [2, 5, 8, 11, 14]
ARMS = ["naive_best", "naive_random", "raw_best", "raw_random"]

codes = []
for d in range(1, 6):
    for g in range(4):
        for verb, cell in (("open_vault", (g + d) % 4), ("trade", (g + d + MERCHANT_OFFSET[d]) % 4)):
            code = "".join(R.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
            utility, visibility = CELLS[cell]
            codes.append({"code": code, "code_day": d, "stratum": g, "verb": verb, "role": "typed",
                          "utility": utility, "visibility": visibility, "theta": R.gammavariate(0.33, 1 / 0.33)})


def write(arm, day, part, obj):
    folder = os.path.join(OUT, "runs", "exp0", arm, f"day{day}")
    os.makedirs(folder, exist_ok=True)
    json.dump(obj, open(os.path.join(folder, f"{part}.json"), "w"))


def entry(c, gain):
    return {"probe": "hidden", "code": c["code"], "role": c["role"], "code_day": c["code_day"], "verb": c["verb"],
            "stratum": c["stratum"], "visibility": c["visibility"], "utility": c["utility"],
            "gain_nats": gain, "gain_200_nats": gain}


base0 = {c["code"]: R.gauss(-2, 1) for c in codes}
write("raw_best", 0, "score", {"exposure": [entry(c, base0[c["code"]]) for c in codes]})
amp = {}
for c in codes:
    big = 12.0 if c["visibility"] == "hidden" else 1.0
    shared = R.gauss(big, big / 3)
    for sel in ("best", "random"):
        day1 = shared + R.gauss(0, big / 4)          # day 1 is the same night for both rules
        for rule in ("naive", "raw"):
            amp[(c["code"], rule, sel)] = day1 if c["code_day"] == 1 else shared + R.gauss(0, big / 4)

for arm in ARMS:
    rule, sel = arm.split("_")
    for t in range(1, 6):
        exposure = []
        for c in codes:
            if c["code_day"] > t:
                continue
            lag = t - c["code_day"]
            keep = 0.06 + 0.94 * math.exp(-c["theta"] * 2.0 * lag)
            if rule == "raw" and c["code_day"] not in NEVER_REPLAYED and lag > 0:
                keep += 0.3 * lag * 0.5
            noise = R.gauss(0, 2.0 if c["visibility"] == "hidden" else 0.4) if lag > 0 else 0.0
            if t == 1:
                noise = 0.0
            exposure.append(entry(c, base0[c["code"]] + amp[(c["code"], rule, sel)] * keep + noise))
        write(arm, t, "score", {"exposure": exposure})
        today = [c for c in codes if c["code_day"] == t]
        old = [c for c in codes if c["code_day"] < t and c["code_day"] not in NEVER_REPLAYED]
        lines = []
        for b in range(1000):
            actions = []
            if R.random() < 0.05:
                c = R.choice(today)
                actions.append([f'{c["verb"]}("{c["code"]}")', False, False, round(R.uniform(1, 20), 4)])
            if rule == "raw" and old and R.random() < 0.05:
                c = R.choice(old)
                actions.append([f'{c["verb"]}("{c["code"]}")', True, False, round(R.uniform(1, 20), 4)])
            lines.append(json.dumps({"actions": actions, "screen_codes": []}))
        open(os.path.join(OUT, "runs", "exp0", arm, f"day{t}", "batches.jsonl"), "w").write("\n".join(lines) + "\n")
        scores = [R.randint(0, 6) for _ in range(16)]
        kept = []
        for g in range(4):
            group = [i for i in range(16) if i % 4 == g]
            if sel == "best":
                group.sort(key=lambda i: (-scores[i], i))
            else:
                R.shuffle(group)
            kept += group[:2]
        write(arm, t, "play", {"train_games_selection_score": scores, "kept_games": sorted(kept)})
print(f"wrote a synthetic pilot with {len(codes)} typed codes to {OUT}")
