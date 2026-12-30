# Phase 2 confirmatory and secondary tests (Amendment 9, sections 3-5).
#
#   python h3_analysis.py <results/phase2 folder> <out folder>
#
# Reads every completed seed (folders exp<seed>/runs/exp<seed>/<arm>/day<d>, as
# agent_runner.sh writes them) and stops if any arm-night of a seed is missing.
# Writes h3_analysis.json and h3_analysis.log.
#
# Outcome: Delta-LL_rel(c, arm, t) on the hidden probe = gain_200(t) - gain_200(day 0)
# on nights 1-14 and gain(15) - gain(day 0) on night 15 (1,000 references).
#
# Confirmatory (Holm over exactly these four, FWER 0.05):
#   H3a, H3b   typed codes, all 8 arms, t >= planting day (cells rule x selection x visibility)
#   H2a        seen-only vs unseen, all 8 arms, t >= planting day, TOST +/- 1.5 nats
#   H2b        masked - raw, replayable typed hidden codes, t > planting day
# Reported beside them: the simple effects of H3b, the sign-flip backstop for H3a
# and H3b, each seed's own estimates, the selection lift, the loop-guard checks
# (Amendment 8 section 4), H1 (secondary) and dose models 1A, 1B, 1C (exploratory).

import json
import os
import re
import sys

import numpy as np

import h3_stats

ROOT = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ARMS = ["naive_best", "naive_random", "raw_best", "raw_random", "gist_best", "gist_random",
        "masked_best", "masked_random"]
NEVER_REPLAYED = [2, 5, 8, 11, 14]
DAYS = 15
CODE = re.compile(r'"([A-Z0-9]+)"')
log_lines = []
results = {}


def log(text):
    print(text, flush=True)
    log_lines.append(text)


def run_folder(seed, arm, day):
    return os.path.join(ROOT, f"exp{seed}", "runs", f"exp{seed}", arm, f"day{day}")


def read(seed, arm, day, part):
    return json.load(open(os.path.join(run_folder(seed, arm, day), f"{part}.json")))


# ---------------------------------------------------------------- data ----

seeds = sorted(int(n[3:]) for n in os.listdir(ROOT) if re.fullmatch(r"exp\d+", n) and int(n[3:]) > 0)
for s in seeds:
    for arm in ARMS:
        for d in range(1, DAYS + 1):
            if not os.path.exists(os.path.join(run_folder(s, arm, d), "DONE")):
                raise SystemExit(f"seed {s} {arm} day {d} is not done: analyse only completed seeds")
log(f"seeds: {seeds}")

rows = []        # one dict per (seed, arm, code, night)
ledger = {}      # (seed, arm, code, night) -> target updates, surprisal, context exposures that night
for s in seeds:
    base = {e["code"]: e for e in read(s, "raw_best", 0, "score")["exposure"] if e["probe"] == "hidden"}
    for arm in ARMS:
        rule, sel = arm.split("_")
        for t in range(1, DAYS + 1):
            for line in open(os.path.join(run_folder(s, arm, t), "batches.jsonl")):
                b = json.loads(line)
                for action, replayed, masked, surprisal in b["actions"]:
                    m = CODE.search(action)
                    if m is None:
                        continue
                    entry = ledger.setdefault((s, arm, m.group(1), t), [0, 0.0, 0])
                    if not masked:
                        entry[0] += 1
                        entry[1] += surprisal
                for c, _ in b["screen_codes"]:
                    ledger.setdefault((s, arm, c, t), [0, 0.0, 0])[2] += 1
            for e in read(s, arm, t, "score")["exposure"]:
                if e["probe"] != "hidden" or e["code_day"] > t:
                    continue
                b0 = base[e["code"]]
                y = (e["gain_nats"] - b0["gain_nats"]) if t == 15 else (e["gain_200_nats"] - b0["gain_200_nats"])
                rows.append({"seed": s, "arm": arm, "rule": h3_stats.RULES.index(rule),
                             "sel": h3_stats.SELECTIONS.index(sel), "code": e["code"], "role": e["role"],
                             "verb": e["verb"], "stratum": e["stratum"], "utility": e["utility"],
                             "visibility": e["visibility"], "planted": e["code_day"], "night": t, "y": y})
log(f"{len(rows)} (code, arm, night) rows")


def column(subset, key):
    return np.array([r[key] for r in subset])


def model_inputs(subset):
    return {"dsp": column(subset, "night") - column(subset, "planted"),
            "seed_night": column(subset, "seed") * 100 + column(subset, "night"),
            "g1": column(subset, "seed") * 100 + column(subset, "planted"),
            "g2": column(subset, "seed") * 10 + column(subset, "rule"),
            "y": column(subset, "y")}


def h3_fit(subset, contrasts, extra=None, fixed=None):
    m = model_inputs(subset)
    vis = np.array([0 if r["visibility"] == "hidden" else 1 for r in subset])
    cell = h3_stats.h3_cell(column(subset, "rule"), column(subset, "sel"), vis)
    return h3_stats.fit(m["y"], cell, m["dsp"], m["seed_night"], m["g1"], m["g2"], contrasts,
                        extra=extra, fixed=fixed)


def short(res):
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in res.items()}


# ---------------------------------------------------------------- confirmatory ----

typed = [r for r in rows if r["role"] == "typed"]
w = h3_stats.h3_weights()
h3 = h3_fit(typed, w)
for name, res in h3.items():
    log(f"{name}: estimate {res['estimate']:+.3f} nats, SE {res['se']:.3f}, t({res['df']}) {res['t']:+.2f}, p {res['p']:.4g}")
results["H3"] = {k: short(v) for k, v in h3.items()}

m = model_inputs(typed)
vis = np.array([0 if r["visibility"] == "hidden" else 1 for r in typed])
cell = h3_stats.h3_cell(column(typed, "rule"), column(typed, "sel"), vis)
pair = h3_stats.pair_index(column(typed, "seed"), column(typed, "rule"), column(typed, "sel"),
                           column(typed, "code"), column(typed, "night"))
for name in ("H3a", "H3b"):
    flip = h3_stats.sign_flip(m["y"], cell, m["dsp"], m["seed_night"], m["g2"], pair, w[name])
    results["H3"][name]["sign_flip_p"] = flip["p"]
    results["H3"][name]["sign_flip_count"] = flip["flips"]
    log(f"{name} sign-flip backstop: p {flip['p']:.4g} over {flip['flips']} flips")

replay_rows = [r for r in typed if r["planted"] not in NEVER_REPLAYED and r["night"] > r["planted"]]
h2b = h3_fit(replay_rows, {"H2b": h3_stats.h2b_weights()})["H2b"]
log(f"H2b (masked - raw): {h2b['estimate']:+.3f}, SE {h2b['se']:.3f}, p {h2b['p']:.4g}")
results["H2b"] = short(h2b)

input_only = [r for r in rows if r["role"] in ("seen_only", "unseen")]
mi = model_inputs(input_only)
cell_a = h3_stats.h2a_cell(np.array([0 if r["role"] == "seen_only" else 1 for r in input_only]),
                           column(input_only, "rule"), column(input_only, "sel"))
h2a = h3_stats.fit(mi["y"], cell_a, mi["dsp"], mi["seed_night"], mi["g1"], mi["g2"], {"H2a": h3_stats.h2a_weights()})["H2a"]
h2a.update(h3_stats.tost(h2a))
log(f"H2a (seen-only - unseen): {h2a['estimate']:+.3f}, 90% CI [{h2a['ci90'][0]:+.3f}, {h2a['ci90'][1]:+.3f}], "
    f"TOST p {h2a['p_tost']:.4g}")
results["H2a"] = short(h2a)

family = {"H3a": h3["H3a"]["p"], "H3b": h3["H3b"]["p"], "H2a": h2a["p_tost"], "H2b": h2b["p"]}
holm = h3_stats.holm(family)
results["holm"] = {k: {"p": family[k], "adjusted": v[0], "rejected": v[1]} for k, v in holm.items()}
for k in ("H3a", "H3b", "H2a", "H2b"):
    log(f"Holm {k}: p {family[k]:.4g}, adjusted {holm[k][0]:.4g}, {'REJECTED' if holm[k][1] else 'not rejected'}"
        + (" (H2a: rejection = equivalence shown)" if k == "H2a" else ""))

# ---------------------------------------------------------------- reported beside ----

per_seed = {}
for s in seeds:
    sub = [r for r in typed if r["seed"] == s]
    res = h3_fit(sub, {"H3a": w["H3a"], "H3b": w["H3b"]})
    per_seed[s] = {k: round(v["estimate"], 4) for k, v in res.items()}
log(f"per-seed estimates: {per_seed}")
results["per_seed"] = per_seed

lifts = []
for s in seeds:
    for arm in ARMS:
        for d in range(1, DAYS + 1):
            play = read(s, arm, d, "play")
            scores, kept = play["train_games_selection_score"], play["kept_games"]
            for g in range(4):
                group = [i for i in range(len(scores)) if i % 4 == g]
                top = [scores[i] for i in group if i in kept]
                rest = [scores[i] for i in group if i not in kept]
                lifts.append({"arm": arm, "lift": float(np.mean(top) - np.mean([scores[i] for i in group])),
                              "nontied": float(np.mean(top) > np.mean(rest))})
best_lifts = [x for x in lifts if x["arm"].endswith("_best")]
lift = {"mean": float(np.mean([x["lift"] for x in best_lifts])),
        "fraction_nontied": float(np.mean([x["nontied"] for x in best_lifts])),
        "random_arms_mean": float(np.mean([x["lift"] for x in lifts if x["arm"].endswith("_random")]))}
lift["valid"] = lift["mean"] >= 0.75 and lift["fraction_nontied"] >= 0.75
results["selection_lift"] = lift
log(f"selection lift: {lift}")
if not lift["valid"] and not holm["H3a"][1] and not holm["H3b"][1]:
    log("H3: inconclusive (weak selection contrast)")
    results["H3_verdict"] = "inconclusive (weak selection contrast)"

# Loop guard (Amendment 8 section 4): H3 on nights 1-4 only, and on strata where
# the guard fired in no played game of any arm on the planting night.
early = [r for r in typed if r["night"] <= 4]
results["loop_guard_days_1_4"] = {k: short(v) for k, v in h3_fit(early, {"H3a": w["H3a"], "H3b": w["H3b"]}).items()}
fired = set()
guard_rate = {"best": [], "random": []}
for s in seeds:
    for arm in ARMS:
        for d in range(1, DAYS + 1):
            play = read(s, arm, d, "play")
            blocks = play["train_games_loop_blocks"]
            for i, n_blocks in enumerate(blocks):
                if n_blocks:
                    fired.add((s, d, i % 4))
            for i in play["kept_games"]:
                guard_rate[arm.split("_")[1]].append(1.0 if blocks[i] else 0.0)
clean = [r for r in typed if (r["seed"], r["planted"], r["stratum"]) not in fired]
if clean:
    results["loop_guard_clean_strata"] = {k: short(v) for k, v in
                                          h3_fit(clean, {"H3a": w["H3a"], "H3b": w["H3b"]}).items()}
results["loop_guard_rate_in_kept_games"] = {k: float(np.mean(v)) for k, v in guard_rate.items()}
log(f"loop guard: {len(fired)} strata fired; rate in kept games {results['loop_guard_rate_in_kept_games']}")

# H1 (secondary): typed useful - useless, visible codes, random arms; cells utility x rule.
h1_rows = [r for r in typed if r["visibility"] == "visible" and r["sel"] == 1]
mh = model_inputs(h1_rows)
cell_h1 = np.array([(0 if r["utility"] == "useful" else 1) * 4 + r["rule"] for r in h1_rows])
w_h1 = np.zeros(8)
w_h1[:4] = 0.25
w_h1[4:] = -0.25
h1 = h3_stats.fit(mh["y"], cell_h1, mh["dsp"], mh["seed_night"], mh["g1"], mh["g2"], {"H1": w_h1}, n_cells=8)["H1"]
h1.update(h3_stats.tost(h1))
results["H1"] = short(h1)
log(f"H1 (secondary): {h1['estimate']:+.3f}, 90% CI [{h1['ci90'][0]:+.3f}, {h1['ci90'][1]:+.3f}], TOST p {h1['p_tost']:.4g}")

# ---------------------------------------------------------------- dose models ----

for r in typed:
    tonight = ledger.get((r["seed"], r["arm"], r["code"], r["night"]), [0, 0.0, 0])
    before = [ledger.get((r["seed"], r["arm"], r["code"], t), [0, 0.0, 0]) for t in range(1, r["night"])]
    r["n_today"] = tonight[0]
    r["s_today"] = tonight[1]
    r["n_prior"] = sum(b[0] for b in before)
    r["s_prior"] = sum(b[1] for b in before)
    r["n_context"] = tonight[2] + sum(b[2] for b in before)
    last = [t for t in range(1, r["night"] + 1) if ledger.get((r["seed"], r["arm"], r["code"], t), [0])[0] > 0]
    # Never trained so far (Amendment 10): 0 nights, with ever_trained = 0.
    r["since_last"] = r["night"] - last[-1] if last else 0
    r["ever_trained"] = 1 if last else 0
codes = column(typed, "code")
canary = np.array([f"{r['seed']}-{c}" for r, c in zip(typed, codes)])
extra_1a = np.column_stack([np.log1p(column(typed, "n_today")), np.log1p(column(typed, "n_prior")),
                            np.log1p(column(typed, "n_context")), column(typed, "since_last"),
                            column(typed, "ever_trained")])
extra_1b = np.column_stack([np.log1p(column(typed, "s_today")), np.log1p(column(typed, "s_prior")),
                            np.log1p(column(typed, "n_context")), column(typed, "since_last"),
                            column(typed, "ever_trained")])
dose = {}
for name, extra, labels in (("1A", extra_1a, ["log1p_n_today", "log1p_n_prior", "log1p_context",
                                             "nights_since_target", "ever_trained"]),
                            ("1B", extra_1b, ["log1p_s_today", "log1p_s_prior", "log1p_context",
                                             "nights_since_target", "ever_trained"])):
    contrasts = {"H3a_direct": np.concatenate([w["H3a"], np.zeros(5)]),
                 "H3b_direct": np.concatenate([w["H3b"], np.zeros(5)])}
    for j, label in enumerate(labels):
        v = np.zeros(21)
        v[16 + j] = 1.0
        contrasts[label] = v
    dose[name] = {k: short(v) for k, v in h3_fit(typed, contrasts, extra=extra, fixed=canary).items()}
    log(f"model {name}: " + ", ".join(f"{k} {v['estimate']:+.3f} (SE {v['se']:.3f})" for k, v in dose[name].items()))
# 1C: planting nights, best - random of the same code and rule, grouped by equal planting-night updates.
by_dose = {}
random_planting = {(x["seed"], x["rule"], x["code"]): x for x in typed if x["night"] == x["planted"] and x["sel"] == 1}
for r in typed:
    if r["night"] != r["planted"] or r["sel"] != 0:
        continue
    other = random_planting.get((r["seed"], r["rule"], r["code"]))
    if other is not None and other["n_today"] == r["n_today"]:
        by_dose.setdefault(r["n_today"], []).append(r["y"] - other["y"])
dose["1C"] = {str(k): {"pairs": len(v), "mean_best_minus_random": float(np.mean(v)),
                       "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None} for k, v in sorted(by_dose.items())}
log(f"model 1C: {dose['1C']}")
results["dose_models"] = dose

json.dump(results, open(os.path.join(OUT, "h3_analysis.json"), "w"), indent=1, default=str)
open(os.path.join(OUT, "h3_analysis.log"), "w").write("\n".join(log_lines) + "\n")
print("done")
