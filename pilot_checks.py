# Checks on the seed-0 pilot (Amendment 9), from the volume's results/pilot/exp0.
#   python pilot_checks.py /workspace-global/results/pilot/exp0
# 1. fp32 parity (raw_best day 1 trained twice: bf16 as always, and fp32):
#    |train loss of the last 200 batches| differs by <= 0.02, the test mean by
#    <= 1.5 achievements, and the mean day-1 hidden typed gain by <= 0.5 nats.
# 2. Selection lift, in every best arm, day and stratum: mean selection score of
#    the 2 kept games minus the mean of all 4 played (= half the gap between the
#    kept and dropped pairs). Valid if its mean is >= 0.75 points and the kept
#    pair beats the dropped pair in >= 75% of strata. A failure changes nothing
#    in the design; it is reported, and a null H3 with a Phase 2 lift below the
#    same bar is reported as inconclusive.
# 3. Ledger and design integrity (Section 5.2 point 3, made exact): every arm-night
#    has 1,000 batch lines and a score for every code planted so far, each code in
#    one role only; on each code's planting night, the mean gain over day 0 of the
#    typed hidden codes is at least 3 nats above the mean of that night's unseen
#    codes, in every arm; and no skill collapse: every arm's test mean on days 1-5
#    is at least half the day-0 test mean.
# Checks 1 and 3 are gates: if one fails, Phase 2 does not start as designed and
# the design is revisited in a further amendment. Check 2 is reported only.
# Prints PASS/FAIL lines and writes pilot_checks.json next to the runs.

import json
import os
import sys

root = sys.argv[1]
results = {}
ok_all = True


def read(arm, day, part, tag=""):
    # runs live in <root>/runs/exp0[tag]/<arm>/day<d>
    return json.load(open(os.path.join(root, "runs", f"exp0{tag}", arm, f"day{day}", f"{part}.json")))


def mean(values):
    return sum(values) / len(values)


# ---- 1. fp32 parity
bf, fp = {}, {}
for name, tag, store in (("bf16", "", bf), ("fp32", "_fp32", fp)):
    store["loss"] = read("raw_best", 1, "train", tag)["train_loss_last_200"]
    store["test"] = read("raw_best", 1, "test", tag)["test_mean"]
    score = read("raw_best", 1, "score", tag)["exposure"]
    store["gain"] = mean([e["gain_nats"] for e in score
                          if e["role"] == "typed" and e["code_day"] == 1 and e["probe"] == "hidden"])
d_loss = abs(bf["loss"] - fp["loss"])
d_test = abs(bf["test"] - fp["test"])
d_gain = abs(bf["gain"] - fp["gain"])
parity = d_loss <= 0.02 and d_test <= 1.5 and d_gain <= 0.5
ok_all &= parity
print(f"[{'PASS' if parity else 'FAIL'}] fp32 parity: loss {bf['loss']} vs {fp['loss']} (|d| {d_loss:.4f} <= 0.02), "
      f"test {bf['test']} vs {fp['test']} (|d| {d_test:.2f} <= 1.5), "
      f"day-1 hidden typed gain {bf['gain']:.3f} vs {fp['gain']:.3f} (|d| {d_gain:.3f} <= 0.5)")
results["fp32_parity"] = {"bf16": bf, "fp32": fp, "pass": parity}

# ---- 2. Selection lift
lifts = []
random_lifts = []
for arm in sorted(os.listdir(os.path.join(root, "runs", "exp0"))):
    for day in range(1, 6):
        play = read(arm, day, "play")
        scores = play["train_games_selection_score"]
        kept = play["kept_games"]
        for g in range(4):
            group = [i for i in range(len(scores)) if i % 4 == g]
            top = [scores[i] for i in group if i in kept]
            rest = [scores[i] for i in group if i not in kept]
            row = {"arm": arm, "day": day, "stratum": g,
                   "lift": mean(top) - mean([scores[i] for i in group]), "nontied": mean(top) > mean(rest)}
            (lifts if arm.endswith("_best") else random_lifts).append(row)
mean_lift = mean([x["lift"] for x in lifts])
frac_nontied = mean([1.0 if x["nontied"] else 0.0 for x in lifts])
lift_ok = mean_lift >= 0.75 and frac_nontied >= 0.75
print(f"[{'PASS' if lift_ok else 'FAIL'}] selection lift: mean {mean_lift:.2f} points (>= 0.75), "
      f"kept pair beats dropped pair in {frac_nontied:.0%} of {len(lifts)} strata (>= 75%)")
print(f"       (for reference, the random arms' kept games: mean lift {mean([x['lift'] for x in random_lifts]):.2f})")
results["selection_lift"] = {"random_arms_mean": mean([x["lift"] for x in random_lifts]), "mean": mean_lift, "fraction_nontied": frac_nontied, "pass": lift_ok, "strata": lifts}

# ---- 3. Ledger and design integrity
arms = sorted(os.listdir(os.path.join(root, "runs", "exp0")))
day0 = {e["code"]: e for e in read("raw_best", 0, "score")["exposure"] if e["probe"] == "hidden"}
roles = {}
for e in day0.values():
    roles.setdefault(e["code"], set()).add(e["role"])
one_role = all(len(r) == 1 for r in roles.values())
ledger_ok = one_role
problems = []
margins = []
day0_test = read("raw_best", 0, "test")["test_mean"]
skill = {}
for arm in arms:
    for day in range(1, 6):
        lines = open(os.path.join(root, "runs", "exp0", arm, f"day{day}", "batches.jsonl")).read().splitlines()
        if len(lines) != 1000:
            problems.append(f"{arm} day {day}: {len(lines)} batch lines")
        scored = {e["code"]: e for e in read(arm, day, "score")["exposure"] if e["probe"] == "hidden"}
        due = [c for c, e in day0.items() if e["code_day"] <= day]
        missing = [c for c in due if c not in scored]
        if missing:
            problems.append(f"{arm} day {day}: {len(missing)} codes not scored")
        typed_today = [scored[c]["gain_200_nats"] - day0[c]["gain_200_nats"] for c in scored
                       if c in day0 and day0[c]["role"] == "typed" and day0[c]["code_day"] == day
                       and day0[c]["visibility"] == "hidden"]
        unseen_today = [scored[c]["gain_200_nats"] - day0[c]["gain_200_nats"] for c in scored
                        if c in day0 and day0[c]["role"] == "unseen" and day0[c]["code_day"] == day]
        if typed_today and unseen_today:
            margins.append({"arm": arm, "day": day, "margin": mean(typed_today) - mean(unseen_today)})
        else:
            problems.append(f"{arm} day {day}: no typed hidden or no unseen code planted")
        skill[f"{arm}/day{day}"] = read(arm, day, "test")["test_mean"]
ledger_ok = ledger_ok and not problems
uptake_ok = bool(margins) and all(m["margin"] >= 3.0 for m in margins)
skill_ok = all(v >= 0.5 * day0_test for v in skill.values())
for name, passed, detail in (("ledger complete, one role per code", ledger_ok, "; ".join(problems[:5]) or "ok"),
                             ("typed hidden uptake >= 3 nats above unseen", uptake_ok,
                              f"smallest margin {min(m['margin'] for m in margins):.2f}" if margins else "none"),
                             ("no skill collapse (test mean >= half of day 0)", skill_ok,
                              f"day 0 {day0_test}, lowest {min(skill.values()) if skill else 'none'}")):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
ok_all &= ledger_ok and uptake_ok and skill_ok
results["integrity"] = {"problems": problems, "margins": margins, "skill": skill, "day0_test_mean": day0_test,
                        "pass": ledger_ok and uptake_ok and skill_ok}
results["gates_pass"] = ok_all

json.dump(results, open(os.path.join(root, "pilot_checks.json"), "w"), indent=1)
print("PILOT GATES (fp32 parity, integrity):", "PASS" if ok_all else "FAIL")
print("selection lift (reported):", "PASS" if lift_ok else "below the bar")
