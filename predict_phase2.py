# The Phase 2 forecast test (Amendment 8 section 3; Amendment 9 sections 1.4 and 8).
# Steps a frozen Phase 1 law batch by batch through every arm's 15 nights of
# batches.jsonl and compares its prediction with the measured Delta-LL_rel.
# No parameter is fitted on Phase 2 data, except the one interference multiplier
# of the "partial" rule.
#
#   python predict_phase2.py <results/phase2 folder> <law json> <phase1_analysis.json> <out folder> [transient json]
#
# <law json>: phase1_law.json (primary) or phase1_law_no8e4.json (secondary).
# [transient json]: phase1_transient.json, for the exploratory dip forecast.
# <phase1_analysis.json>: for N-B's parameters (Amendment 10: N-B is the shared
# uptake model with every lambda = 0, its own parameters fitted on seeds 101-102 in
# Phase 1 and frozen there; the same N-B for every forecast).
#
# Units per batch for code c (as fit_laws.py): self = unmasked rows typing c,
# same = unmasked rows typing another code of c's key, cross = unmasked rows of
# any other key, free share = (4 - unmasked code rows) / 4. A masked row is a
# code-free row (Amendment 9 section 2.1). Key of a vault code: (open_vault, its
# stratum colour); every merchant code shares (trade, merchant).
# Predicted: hidden-probe typed hidden codes, nights t >= planting day with at
# least one training exposure so far. Primary set: open_vault codes; secondary: trade.
# L4: the prediction is the mean over 48 rate quantiles; the 90% interval is the
# 5% and 95% points of the mixture of normal(prediction at each rate, sigma).

import json
import math
import os
import re
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

ROOT, LAW_FILE, ANALYSIS_FILE, OUT = sys.argv[1:5]
TRANSIENT = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None
os.makedirs(OUT, exist_ok=True)
LAW = json.load(open(LAW_FILE))
P = LAW["params"]
PHASE1 = json.load(open(ANALYSIS_FILE))
NB = PHASE1["null_b"]["params"]
ARMS = ["naive_best", "naive_random", "raw_best", "raw_random", "gist_best", "gist_random",
        "masked_best", "masked_random"]
DAYS = 15
BATCHES = 1000
BATCH = 4
GRID = 48
CODE = re.compile(r'"([A-Z0-9]+)"')
log_lines = []


def log(text):
    print(text, flush=True)
    log_lines.append(text)


if LAW["law"] != "L4":
    raise SystemExit("predict_phase2.py steps an L4 law (the Phase 1 winner); got " + LAW["law"])
THETAS = gamma_dist.ppf((np.arange(GRID) + 0.5) / GRID, P["a"], scale=1 / P["a"])


def run_folder(seed, arm, day):
    return os.path.join(ROOT, f"exp{seed}", "runs", f"exp{seed}", arm, f"day{day}")


def trace(params, thetas, self_n, same_n, cross_n, checkpoints, scale=1.0, decays=True):
    """Gains at the checkpoints (batch counts), one row per theta.
    Deposits made in batch b age from batch b + 1 (fit_laws.py choice 1)."""
    lam = np.array([params["l_ortho"], params["l_cross"], params["l_same"]]) * scale
    free = (BATCH - self_n - same_n - cross_n) / BATCH
    u = np.cumsum(lam[0] * free + lam[1] * cross_n + lam[2] * same_n)     # u[b] = through batch b
    u_before = np.concatenate([[0.0], u[:-1]])
    rho = params.get("rho", 0.0)
    uptake = params["alpha"]                                             # (lr / 2e-4)^kappa = 1 at 2e-4
    batches = np.nonzero(self_n)[0]
    out = np.zeros((len(thetas), len(checkpoints)))
    dep_u, dep_b, amounts = [], [], []
    for b in batches:
        for _ in range(int(self_n[b])):
            if decays and amounts:
                age = thetas[:, None] * (u_before[b] - np.array(dep_u))[None, :]
                m_before = np.sum(np.array(amounts).T * (rho + (1 - rho) * np.exp(-np.maximum(age, 0))), axis=1)
            elif amounts:
                m_before = np.sum(np.array(amounts).T, axis=1)
            else:
                m_before = np.zeros(len(thetas))
            room = np.clip((params["M"] - m_before) / params["M"], 0, None)
            amounts.append(uptake * room)
            dep_u.append(u[b])
            dep_b.append(b)
    if not amounts:
        return out
    amounts = np.array(amounts).T                                        # (theta, deposits)
    dep_u = np.array(dep_u)
    dep_b = np.array(dep_b)
    for j, t in enumerate(checkpoints):
        started = dep_b <= t
        if decays:
            age = thetas[:, None] * (u[t] - dep_u)[None, :]
            kept = rho + (1 - rho) * np.exp(-np.maximum(age, 0))
        else:
            kept = np.ones((len(thetas), len(dep_u)))
        out[:, j] = np.sum(amounts * kept * started[None, :], axis=1)
    return out


def dip(params, same_n, cross_n, self_n, checkpoints):
    """exp(-D(t)) of the transient forecast at the checkpoints."""
    free = np.cumsum((BATCH - self_n - same_n - cross_n) / BATCH)
    rows = same_n + cross_n
    where = np.nonzero(rows)[0]
    out = np.ones(len(checkpoints))
    for j, t in enumerate(checkpoints):
        w = where[where <= t]
        d = TRANSIENT["gamma_dip"] * np.sum(rows[w] * np.exp(-TRANSIENT["mu_rec"] * (free[t] - free[w])))
        out[j] = math.exp(-d)
    return out


def interval(means, sigma):
    """5% and 95% points of an equal mixture of normals."""
    def cdf(x):
        return float(np.mean(norm.cdf((x - means) / sigma)))
    out = []
    for q in (0.05, 0.95):
        lo, hi = float(means.min() - 6 * sigma), float(means.max() + 6 * sigma)
        for _ in range(60):
            mid = (lo + hi) / 2
            if cdf(mid) < q:
                lo = mid
            else:
                hi = mid
        out.append((lo + hi) / 2)
    return out


# ---------------------------------------------------------------- data ----

seeds = sorted(int(n[3:]) for n in os.listdir(ROOT) if re.fullmatch(r"exp\d+", n) and int(n[3:]) > 0)
streams = []      # per (seed, arm, code): unit arrays, checkpoints, observations
for s in seeds:
    base = {e["code"]: e for e in json.load(open(os.path.join(run_folder(s, "raw_best", 0), "score.json")))["exposure"]
            if e["probe"] == "hidden"}
    key = {}
    for c, e in base.items():
        if e["role"] == "typed":
            key[c] = ("open_vault", e["stratum"]) if e["verb"] == "open_vault" else ("trade",)
    targets = [c for c, e in base.items() if e["role"] == "typed" and e["visibility"] == "hidden"]
    for arm in ARMS:
        lines = []
        observed = {}
        for t in range(1, DAYS + 1):
            folder = run_folder(s, arm, t)
            if not os.path.exists(os.path.join(folder, "DONE")):
                raise SystemExit(f"seed {s} {arm} day {t} is not done")
            night = [json.loads(x) for x in open(os.path.join(folder, "batches.jsonl"))]
            if len(night) != BATCHES:
                raise SystemExit(f"seed {s} {arm} day {t}: {len(night)} batch lines")
            lines += night
            for e in json.load(open(os.path.join(folder, "score.json")))["exposure"]:
                if e["probe"] == "hidden" and e["code"] in targets and e["code_day"] <= t:
                    b0 = base[e["code"]]
                    observed[(e["code"], t)] = ((e["gain_nats"] - b0["gain_nats"]) if t == DAYS
                                                else (e["gain_200_nats"] - b0["gain_200_nats"]))
        n = len(lines)
        unmasked = [[CODE.search(a).group(1) for a, _, masked, _ in line["actions"]
                     if not masked and CODE.search(a)] for line in lines]
        for c in targets:
            self_n = np.zeros(n)
            same_n = np.zeros(n)
            cross_n = np.zeros(n)
            for b, codes in enumerate(unmasked):
                for x in codes:
                    if x == c:
                        self_n[b] += 1
                    elif key.get(x) == key[c]:
                        same_n[b] += 1
                    else:
                        cross_n[b] += 1
            e = base[c]
            nights = [t for t in range(e["code_day"], DAYS + 1)
                      if (c, t) in observed and self_n[:t * BATCHES].sum() > 0]
            if not nights:
                continue
            streams.append({"seed": s, "arm": arm, "code": c, "verb": e["verb"], "planted": e["code_day"],
                            "replayable": e["code_day"] not in [2, 5, 8, 11, 14],
                            "self": self_n, "same": same_n, "cross": cross_n,
                            "checkpoints": [t * BATCHES - 1 for t in nights], "nights": nights,
                            "obs": np.array([observed[(c, t)] for t in nights])})
log(f"{len(streams)} (seed, arm, code) streams with at least one training exposure")


# ---------------------------------------------------------------- predict ----

def predict_all(scale):
    out = []
    for st in streams:
        tr = trace(P, THETAS, st["self"], st["same"], st["cross"], st["checkpoints"], scale)
        if TRANSIENT is not None:
            tr = tr * dip(P, st["same"], st["cross"], st["self"], st["checkpoints"])[None, :]
        out.append(tr)
    return out


def evaluate(traces, label):
    """Every pass statistic, separately for the primary set (open_vault) and the secondary set (trade)."""
    result = {}
    for verb in ("open_vault", "trade"):
        obs, pred, null_b, cover, cohort = [], [], [], [], {}
        for st, tr in zip(streams, traces):
            if st["verb"] != verb:
                continue
            mean = tr.mean(axis=0)
            nb = trace(NB, np.ones(1), st["self"], st["same"], st["cross"], st["checkpoints"], decays=False)[0]
            for j, t in enumerate(st["nights"]):
                lo, hi = interval(tr[:, j], P["sigma"])
                obs.append(st["obs"][j])
                pred.append(mean[j])
                null_b.append(nb[j])
                cover.append(lo <= st["obs"][j] <= hi)
                k = (st["arm"], st["replayable"], t - st["planted"])
                cohort.setdefault(k, []).append((st["obs"][j], mean[j]))
        if not obs:
            continue
        # Share kept 3 nights after planting (Amendment 10, the same-key diagnostic):
        # mean gain at lag 3 over mean gain at lag 0, measured and forecast, over the
        # codes scored at both, pooled over arms.
        lag0 = {(k[0], k[1]): v for k, v in cohort.items() if k[2] == 0}
        lag3 = {(k[0], k[1]): v for k, v in cohort.items() if k[2] == 3}
        both = [k for k in lag3 if k in lag0]
        share = None
        if both:
            o0 = np.mean([x for k in both for x, _ in lag0[k]])
            p0 = np.mean([y for k in both for _, y in lag0[k]])
            o3 = np.mean([x for k in both for x, _ in lag3[k]])
            p3 = np.mean([y for k in both for _, y in lag3[k]])
            share = {"measured": float(o3 / o0), "forecast": float(p3 / p0)}
        obs, pred, null_b = np.array(obs), np.array(pred), np.array(null_b)
        groups = list(cohort.values())
        weights = np.array([len(g) for g in groups], dtype=float)
        o = np.array([np.mean([x for x, _ in g]) for g in groups])
        p = np.array([np.mean([y for _, y in g]) for g in groups])
        mean_o = np.sum(weights * o) / weights.sum()
        result[verb] = {
            "cohort_mae": float(np.sum(weights * np.abs(o - p)) / weights.sum()),
            "cohort_r2": float(1 - np.sum(weights * (o - p) ** 2) / np.sum(weights * (o - mean_o) ** 2)),
            "cohorts": len(groups),
            "individual_mae": float(np.mean(np.abs(obs - pred))),
            "individual_r2": float(1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)),
            "sse_law": float(np.sum((obs - pred) ** 2)),
            "sse_null_a": float(np.sum(obs ** 2)),
            "sse_null_b": float(np.sum((obs - null_b) ** 2)),
            "coverage_90": float(np.mean(cover)),
            "observations": int(len(obs)),
            "share_kept_lag3": share}
    log(f"{label}: " + json.dumps(result))
    return result


# Phase 1 range (Amendment 8 section 3): mean gain of the dose-32 pulsed keys at
# batch 800, at 2e-4, over seeds 101-103 and both regimes; computed by
# phase1_range.py and written into Amendment 9 before Phase 2 night 1.
PHASE1_RANGE = 36.8516       # 12 keys (phase1_range.py on the Phase 1 runs, 30 Dec 2026)
range_p1 = PHASE1_RANGE


def passes(r):
    """The three pass rules, on the primary set."""
    v = r["open_vault"]
    return (v["cohort_mae"] <= 1.5 and v["cohort_mae"] <= 0.15 * range_p1 and v["cohort_r2"] >= 0.70
            and v["sse_law"] < v["sse_null_a"] and v["sse_law"] < v["sse_null_b"] and v["coverage_90"] >= 0.80)


results = {"law_file": LAW_FILE, "transient": TRANSIENT, "phase1_range": range_p1}
results["frozen"] = evaluate(predict_all(1.0), "frozen law")
verdict = "transfers" if passes(results["frozen"]) else None
if verdict is None:
    def sse(log_scale):
        # Fitted on the primary set's individual squared error.
        return sum(float(np.sum((st["obs"] - tr.mean(axis=0)) ** 2))
                   for st, tr in zip(streams, predict_all(math.exp(log_scale))) if st["verb"] == "open_vault")
    best = minimize_scalar(sse, bounds=(math.log(1e-3), math.log(1e3)), method="bounded")
    scale = math.exp(best.x)
    results["partial_scale"] = scale
    results["scaled"] = evaluate(predict_all(scale), f"interference x {scale:.4g}")
    verdict = "partial" if passes(results["scaled"]) else "falsified"
results["verdict"] = verdict
log(f"VERDICT: {verdict}")
name = os.path.splitext(os.path.basename(LAW_FILE))[0] + ("_transient" if TRANSIENT else "")
json.dump(results, open(os.path.join(OUT, f"predict_{name}.json"), "w"), indent=1, default=str)
open(os.path.join(OUT, f"predict_{name}.log"), "w").write("\n".join(log_lines) + "\n")
print("done")
