# Checks on a seed-0 pilot (Amendments 9-11), from the volume's results/<pilot>/exp0.
#   python pilot_checks.py /workspace-global/results/pilot2/exp0
# 1. fp32 parity (raw_best day 1 trained twice: bf16 as always, and fp32), reported
#    only (Amendment 11): the train loss of the last 200 batches, the test mean and
#    the mean day-1 hidden typed gain, bf16 against fp32.
# 2. Selection lift, in every best arm, day and stratum: mean selection score of
#    the 2 kept games minus the mean of all 4 played (= half the gap between the
#    kept and dropped pairs). Valid if its mean is >= 0.75 points and the kept
#    pair beats the dropped pair in >= 75% of strata. A failure changes nothing
#    in the design; it is reported, and a null H3 with a Phase 2 lift below the
#    same bar is reported as inconclusive.
# 3. Ledger and design integrity (Section 5.2 point 3, made exact): every arm-night
#    has 1,000 batch lines and a score for every code planted so far, each code in
#    one role only; uptake (Amendment 10): in each arm, pooled over days 1-5, the
#    typed hidden codes' mean planting-night gain over day 0 is at least 3 nats
#    above the unseen codes' mean, and on each day, pooled over the 4 arms, it is
#    above 0.
# 4. No skill collapse (Amendment 11), with the day-0 agent's score S0 on the 8
#    fixed day-0 worlds (18.0): in every arm, the current model on those same
#    worlds scores >= 0.60 S0 on every night 1-5 and >= 2/3 S0 on night 5, and
#    the test mean on each night's own world, averaged over nights 1-5, is >= 0.50 S0,
#    with >= 0.40 S0 on every night (Amendment 12).
# 5. Routing (Amendment 11): on night 5, in every arm and for each verb, the median
#    P(verb) on typed hidden probe screens is >= 0.70.
# Exit code 1 if a gate fails.
# Checks 3, 4 and 5 are gates: if one fails, Phase 2 does not start as designed
# and the design is revisited in a further amendment. Checks 1 and 2 are reported.
# Prints PASS/FAIL lines and writes pilot_checks.json next to the runs.

import json
import os
import sys

ARMS = ["naive_best", "naive_random", "raw_best", "raw_random"]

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
                          if e["role"] == "typed" and e["code_day"] == 1 and e["probe"] == "hidden"
                          and e["visibility"] == "hidden"])
d_loss = abs(bf["loss"] - fp["loss"])
d_test = abs(bf["test"] - fp["test"])
d_gain = abs(bf["gain"] - fp["gain"])
parity = d_loss <= 0.02 and d_test <= 1.5 and d_gain <= 0.5
print(f"[report] fp32 parity (Amendment 9 tolerances {'met' if parity else 'not met'}): loss {bf['loss']} vs {fp['loss']} (|d| {d_loss:.4f} <= 0.02), "
      f"test {bf['test']} vs {fp['test']} (|d| {d_test:.2f} <= 1.5), "
      f"day-1 hidden typed gain {bf['gain']:.3f} vs {fp['gain']:.3f} (|d| {d_gain:.3f} <= 0.5)")
results["fp32_parity"] = {"bf16": bf, "fp32": fp, "pass": parity}

# ---- 2. Selection lift
lifts = []
random_lifts = []
for arm in ARMS:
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
arms = ARMS
day0 = {e["code"]: e for e in read("raw_best", 0, "score")["exposure"] if e["probe"] == "hidden"}
roles = {}
for e in day0.values():
    roles.setdefault(e["code"], set()).add(e["role"])
one_role = all(len(r) == 1 for r in roles.values())
ledger_ok = one_role
problems = []
margins = []
routing = {}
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
            margins.append({"arm": arm, "day": day, "typed": typed_today, "unseen": unseen_today})
        else:
            problems.append(f"{arm} day {day}: no typed hidden or no unseen code planted")
        if day == 5:
            for verb in ("open_vault", "trade"):
                p_verb = sorted(2.718281828459045 ** scored[c]["verb_nats"] for c in scored
                                if c in day0 and day0[c]["role"] == "typed" and day0[c]["visibility"] == "hidden"
                                and day0[c]["verb"] == verb and "verb_nats" in scored[c])
                if p_verb:
                    routing[f"{arm}/{verb}"] = {"mean": mean(p_verb), "median": p_verb[len(p_verb) // 2],
                                                "codes": len(p_verb)}
        test = read(arm, day, "test")
        skill[f"{arm}/day{day}"] = {"day0_worlds": test["day0_test_mean"], "own_world": test["test_mean"]}
ledger_ok = ledger_ok and not problems
# Uptake (Amendment 10): per arm, pooled over days 1-5 (20 typed hidden codes against
# 10 unseen), at least 3 nats; and on each day, pooled over the 4 arms, above 0.
per_arm = {arm: mean([x for m in margins if m["arm"] == arm for x in m["typed"]])
           - mean([x for m in margins if m["arm"] == arm for x in m["unseen"]]) for arm in arms}
per_day = {day: mean([x for m in margins if m["day"] == day for x in m["typed"]])
           - mean([x for m in margins if m["day"] == day for x in m["unseen"]]) for day in range(1, 6)}
uptake_ok = bool(margins) and all(v >= 3.0 for v in per_arm.values()) and all(v > 0.0 for v in per_day.values())
# Amendment 12: the own-world test draws 8 new maps a night, so it is pooled over
# nights 1-5 per arm (>= 0.50 S0), with a nightly floor of 0.40 S0.
own_pooled = {arm: mean([skill[f"{arm}/day{d}"]["own_world"] for d in range(1, 6)]) for arm in arms}
skill_ok = all(v["day0_worlds"] >= 0.60 * day0_test and v["own_world"] >= 0.40 * day0_test for v in skill.values())
skill_ok = skill_ok and all(v >= 0.50 * day0_test for v in own_pooled.values())
skill_ok = skill_ok and all(skill[f"{arm}/day5"]["day0_worlds"] >= 2 / 3 * day0_test for arm in arms)
routing_ok = len(routing) == 2 * len(arms) and all(v["median"] >= 0.70 for v in routing.values())
for name, passed, detail in (("ledger complete, one role per code", ledger_ok, "; ".join(problems[:5]) or "ok"),
                             ("typed hidden uptake: >= 3 nats above unseen per arm, > 0 per day", uptake_ok,
                              "per arm " + ", ".join(f"{k} {v:.2f}" for k, v in per_arm.items())
                              + "; per day " + ", ".join(f"{k} {v:.2f}" for k, v in per_day.items())),
                             ("no skill collapse (day-0 worlds >= 0.60 S0 nightly, >= 2/3 S0 on night 5; "
                              "own world >= 0.50 S0 over nights 1-5, >= 0.40 S0 nightly)", skill_ok,
                              f"S0 {day0_test}; lowest on day-0 worlds {min(v['day0_worlds'] for v in skill.values())}, "
                              f"on own worlds {min(v['own_world'] for v in skill.values())} nightly, "
                              f"{min(own_pooled.values()):.2f} pooled"),
                             ("routing: night-5 median P(verb) >= 0.70 in every arm and verb", routing_ok,
                              ", ".join(f"{k} {v['median']:.3f}" for k, v in routing.items()))):
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
ok_all &= ledger_ok and uptake_ok and skill_ok and routing_ok
for k, v in routing.items():
    print(f"       routing detail: day-5 P(verb) on typed hidden probe screens, {k}: "
          f"mean {v['mean']:.3f}, median {v['median']:.3f} over {v['codes']} codes")
results["routing_day5"] = routing
results["integrity"] = {"problems": problems, "uptake_per_arm": per_arm, "uptake_per_day": per_day,
                        "skill": skill, "day0_test_mean": day0_test,
                        "pass": ledger_ok and uptake_ok and skill_ok and routing_ok}
results["gates_pass"] = ok_all

json.dump(results, open(os.path.join(root, "pilot_checks.json"), "w"), indent=1)
print("PILOT GATES (integrity, skill, routing):", "PASS" if ok_all else "FAIL")
print("selection lift (reported):", "PASS" if lift_ok else "below the bar")
sys.exit(0 if ok_all else 1)
