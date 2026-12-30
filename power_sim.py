# Power simulation for H3a and H3b, and the seed rule (Amendment 9; data-generating
# process from Gemini reviews 6 and 7). Reads the seed-0 pilot and the frozen
# Phase 1 law; writes power_sim.json.
#
#   python power_sim.py <pilot folder results/pilot/exp0> <phase1_law.json> <out folder> [draws]
#
# 1. From the pilot (naive and raw, best and random, days 1-5), on hidden-probe
#    gains of typed codes (y = gain_200_nats(night) - gain_200_nats(day 0)):
#    - planting-night (lag 0) best/random pairs, centred so best - random has mean
#      0 within each (rule, visibility); kept as stratum units (the vault code and
#      merchant code of one stratum, one rule, one day);
#    - residual noise around the frozen law's mean retention curve, for codes
#      planted on days 1-3 (lags 1-4);
#    - planting-morning arm drift (psi) and scoring-night arm drift (nu), both
#      AR(1) with persistence floored at 0.5 and capped at 0.9.
# 2. 2,000 simulated full Phase 2 panels (8 arms, 15 days) per seed count 3, 4, 5:
#    per-key rates theta ~ Gamma(a, scale 1/a), the law's floor rho, one night's
#    mean interference per rule from the pilot's batches.jsonl, raw replay as
#    diluted re-deposits, and a +1.5-nat selection effect on hidden codes only
#    (0 on visible), injected at planting and scaled so the post-planting mean
#    effect is exactly 1.5 (H3a = 0.75, H3b = 1.5).
# 3. Each panel is analysed with h3_stats.fit (two-way CR1, t with 4S - 1 df). A
#    panel counts as powered if both H3a and H3b have p < 0.0125.
# N_target = the smallest of 3, 4, 5 seeds with power >= 0.80 (5 if none).
# First, four red-flag checks (null type-I error, unbiasedness, SE honesty,
# pilot variance fidelity); if any fails the file says so and the exit code is 1.
#
# Choices the reviews leave open, fixed here before any pilot number exists:
#  a. A lag-0 value is a resampled pilot value, which already holds that night's
#     noise, so the residual noise (epsilon) and the night drift (nu) are added
#     only at lags >= 1. The day shock u (common to all 8 arms) is added on every
#     night; the analysis model absorbs it.
#  b. The idiosyncratic noise variance is half the within-night variance of the
#     paired residual differences (best - random, same code, same night), not the
#     variance of single residuals: a single residual around the mean curve also
#     holds the key's own rate, which both arms share and which the simulation
#     already draws as theta (review 5: the noise must be the paired noise).
#     The residual SD is reported beside it.
#  c. Interference for gist and masked: the raw arms' batches with every replayed
#     code row counted as code-free (gist replays no code row; masked trains none).
#  d. One night's interference for a code: sum over the night's 1,000 batches of
#     l_ortho * (code-free share) + l_cross * (code rows of other keys) +
#     l_same * (other codes of its key), as in fit_laws.py; averaged over hidden
#     typed codes planted before the night, nights 2-5, both selections.
#  e. Day-1 units come from the naive arms (day 1 is the same night for every
#     rule); units for days 2-15 come from pilot days 2-5, both rules, with their
#     morning mean (delta) removed. A simulated stratum draws a unit with the same
#     (vault visibility, merchant visibility). So that the null holds exactly in
#     what is drawn, best - random is centred to mean 0 within each pool, pattern
#     and verb (a test run on synthetic data showed a small bias without this).
#  f. AR(1) persistence is pooled over rules and visibilities: the lag-1
#     regression of demeaned series through the origin. Separate series are drawn
#     for hidden and visible codes.
#  g. SE honesty and unbiasedness are checked on the effect draws at 3 seeds;
#     the null draws' SE ratio is reported beside them. Variance fidelity uses the
#     null draws at 3 seeds, days 1-5, nights 1-5, naive and raw, against the
#     pilot's observed best - random differences at lags 0-4.

import json
import math
import os
import re
import sys
import time

import numpy as np
from scipy.stats import gamma as gamma_dist
from scipy.stats import t as t_dist

import h3_stats

PILOT = sys.argv[1]
LAW = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
DRAWS = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20261230)

NEVER_REPLAYED = [2, 5, 8, 11, 14]
MERCHANT_OFFSET = [None, 1, 2, 3, 2, 3, 1, 3, 1, 2, 1, 2, 3, 2, 3, 1]   # canary_schedule.py
DAYS = 15
PILOT_DAYS = 5
EFFECT = 1.5
ALPHA = 0.05 / 4
RULE_NAMES = ["naive", "raw", "gist", "masked"]
BATCH_SIZE = 4

P = LAW["params"]
RHO = P.get("rho", 0.0)
SHAPE = P["a"]
LAMBDAS = (P["l_ortho"], P["l_cross"], P["l_same"])
THETA_GRID = gamma_dist.ppf((np.arange(400) + 0.5) / 400, SHAPE, scale=1 / SHAPE)
log_lines = []


def log(text):
    print(text, flush=True)
    log_lines.append(text)


def visibility_of(d, g, verb):
    cell = (g + d) % 4 if verb == 0 else (g + d + MERCHANT_OFFSET[d]) % 4
    return cell % 2          # CELLS order: useful-hidden, useful-visible, useless-hidden, useless-visible


def replayable_before(t):
    return sum(1 for d in range(1, t) if d not in NEVER_REPLAYED)


REPLAYABLE_BEFORE = np.array([max(replayable_before(t), 1) for t in range(2 * DAYS + 2)])


# ---------------------------------------------------------------- pilot ----

def read_json(arm, day, part):
    return json.load(open(os.path.join(PILOT, "runs", "exp0", arm, f"day{day}", f"{part}.json")))


day0 = {}
info = {}
for e in read_json("raw_best", 0, "score")["exposure"]:
    if e["probe"] == "hidden":
        day0[e["code"]] = e["gain_200_nats"]
        info[e["code"]] = e
typed = [c for c, e in info.items() if e["role"] == "typed" and e["code_day"] <= PILOT_DAYS]
log(f"pilot: {len(typed)} typed codes planted on days 1-{PILOT_DAYS}")

y_pilot = {}     # (rule, sel, code, night) -> gain over day 0
for r in range(2):
    for sel in range(2):
        arm = f"{RULE_NAMES[r]}_{h3_stats.SELECTIONS[sel]}"
        for t in range(1, PILOT_DAYS + 1):
            for e in read_json(arm, t, "score")["exposure"]:
                if e["probe"] == "hidden" and e["role"] == "typed" and e["code_day"] <= t:
                    y_pilot[(r, sel, e["code"], t)] = e["gain_200_nats"] - day0[e["code"]]


def verb_index(code):
    return 0 if info[code]["verb"] == "open_vault" else 1


def vis_index(code):
    return 0 if info[code]["visibility"] == "hidden" else 1


# Interference per night (choice d).
CODE = re.compile(r'"([A-Z0-9]+)"')


def key_of(code):
    e = info.get(code)
    if e is None:
        return ("untracked", code)
    return ("open_vault", e["stratum"]) if e["verb"] == "open_vault" else ("trade",)


def night_interference(arm, t, replay_free):
    rows = [json.loads(line) for line in open(os.path.join(PILOT, "runs", "exp0", arm, f"day{t}", "batches.jsonl"))]
    targets = [c for c in typed if info[c]["code_day"] < t and info[c]["visibility"] == "hidden"]
    totals = []
    for c in targets:
        k = key_of(c)
        u = 0.0
        for row in rows:
            n_code = n_same = n_cross = 0
            for action, replayed, masked, _ in row["actions"]:
                if masked or (replay_free and replayed):
                    continue
                m = CODE.search(action)
                if m is None:
                    continue
                n_code += 1
                if m.group(1) == c:
                    continue
                if key_of(m.group(1)) == k:
                    n_same += 1
                else:
                    n_cross += 1
            u += LAMBDAS[0] * (BATCH_SIZE - n_code) / BATCH_SIZE + LAMBDAS[1] * n_cross + LAMBDAS[2] * n_same
        totals.append(u)
    return totals


U1 = {}
for r, source, replay_free in ((0, "naive", False), (1, "raw", False), (2, "raw", True), (3, "raw", True)):
    values = []
    for sel in ("best", "random"):
        for t in range(2, PILOT_DAYS + 1):
            values += night_interference(f"{source}_{sel}", t, replay_free)
    U1[r] = float(np.mean(values))
log("one night's mean interference U1: " + ", ".join(f"{RULE_NAMES[r]} {U1[r]:.3f}" for r in range(4)))

# Size of a raw replay re-deposit (Amendment 12, Gemini review 10): on a replay
# night t, a replayed code gets far fewer updates than on its planting night (1
# replay row per batch, spread over every replayable earlier day). Measured from
# the pilot's raw arms: K = mean over (code, night t > its planting day) of
# n(t) * (replay updates of the code on night t) / (its planting-night updates),
# with n(t) = replayable days before t. A re-deposit on night t is then K / n(t)
# of the planting deposit.
ratios = []
for sel in ("best", "random"):
    arm = f"raw_{sel}"
    counts = {}
    for t in range(1, PILOT_DAYS + 1):
        for line in open(os.path.join(PILOT, "runs", "exp0", arm, f"day{t}", "batches.jsonl")):
            for action, replayed, masked, _ in json.loads(line)["actions"]:
                m = CODE.search(action)
                if m is None or masked:
                    continue
                key = (m.group(1), t, bool(replayed))
                counts[key] = counts.get(key, 0) + 1
    for c in typed:
        d = info[c]["code_day"]
        planted = counts.get((c, d, False), 0)
        if d in NEVER_REPLAYED or planted == 0:
            continue
        for t in range(d + 1, PILOT_DAYS + 1):
            ratios.append(replayable_before(t) * counts.get((c, t, True), 0) / planted)
REPLAY_K = float(np.mean(ratios)) if ratios else 0.0
log(f"raw replay re-deposit: K = {REPLAY_K:.4f} of the planting deposit x 1/n(t), from {len(ratios)} (code, night) pairs")


def base(theta, u, lag):
    return RHO + (1 - RHO) * np.exp(-theta * u * lag)


def omega(theta, rule, d, lag):
    """Retention of a planting deposit after `lag` nights (raw: plus diluted re-deposits)."""
    w = base(theta, U1[rule], lag)
    if rule == 1 and d not in NEVER_REPLAYED:
        for j in range(1, lag + 1):
            w = w + REPLAY_K * base(theta, U1[rule], lag - j) / replayable_before(d + j)
    return w


def mean_omega(rule, d, lag):
    return float(np.mean(omega(THETA_GRID, rule, d, lag)))


omega_bar_hidden = float(np.mean([mean_omega(r, d, t - d) for r in range(4) for d in range(1, DAYS + 1)
                                  for t in range(d, DAYS + 1)]))
log(f"mean post-planting retention over the panel (hidden): {omega_bar_hidden:.4f}")

# Lag-0 pairs, centred within (rule, visibility).
lag0 = {}
for c in typed:
    d = info[c]["code_day"]
    for r in range(2):
        lag0[(r, c)] = [y_pilot[(r, 0, c, d)], y_pilot[(r, 1, c, d)]]
centre = {}
for r in range(2):
    for v in range(2):
        pairs = [lag0[(r, c)] for c in typed if vis_index(c) == v]
        shift = (np.mean([p[0] for p in pairs]) - np.mean([p[1] for p in pairs])) / 2
        centre[(r, v)] = float(shift)
        for c in typed:
            if vis_index(c) == v:
                lag0[(r, c)] = [lag0[(r, c)][0] - shift, lag0[(r, c)][1] + shift]
log("lag-0 centring shifts (best - random)/2: " + ", ".join(f"{RULE_NAMES[r]}/{['hidden', 'visible'][v]} {s:+.3f}"
                                                             for (r, v), s in centre.items()))

# Morning means of the centred lag-0 differences (review 7, psi).
morning = {}
within = {0: [], 1: []}
for r in range(2):
    for v in range(2):
        for d in range(1, PILOT_DAYS + 1):
            diffs = [lag0[(r, c)][0] - lag0[(r, c)][1] for c in typed if info[c]["code_day"] == d and vis_index(c) == v]
            morning[(r, v, d)] = float(np.mean(diffs))
            if d >= 2:
                within[v].append(float(np.sum((np.array(diffs) - np.mean(diffs)) ** 2) / (len(diffs) - 1)))


def ar1(series_list):
    """Pooled lag-1 coefficient of demeaned series, through the origin."""
    num = den = 0.0
    for s in series_list:
        x = np.array(s) - np.mean(s)
        num += float(np.sum(x[1:] * x[:-1]))
        den += float(np.sum(x[:-1] ** 2))
    return num / den if den > 0 else 0.0


sigma2_within = {v: float(np.mean(within[v])) for v in range(2)}
sigma2_plant = {}
for v in range(2):
    means = [morning[(r, v, d)] for r in range(2) for d in range(2, PILOT_DAYS + 1)]
    sigma2_plant[v] = max(float(np.var(means, ddof=1)) - sigma2_within[v] / 4, 0.10 * sigma2_within[v])
phi_plant_raw = ar1([[morning[(r, v, d)] for d in range(2, PILOT_DAYS + 1)] for r in range(2) for v in range(2)])
phi_plant = float(np.clip(max(phi_plant_raw, 0.5), 0.5, 0.9))
log(f"planting-morning drift: var hidden {sigma2_plant[0]:.4f} visible {sigma2_plant[1]:.4f}, "
    f"phi {phi_plant_raw:+.3f} -> {phi_plant:.2f}")

# Units to resample (choice e).
units_day1 = []
units_later = []
for r in range(2):
    for d in range(1, PILOT_DAYS + 1):
        for g in range(4):
            codes = {verb_index(c): c for c in typed if info[c]["code_day"] == d and info[c]["stratum"] == g}
            if sorted(codes) != [0, 1]:
                raise SystemExit(f"pilot: stratum {g} of day {d} does not have one vault and one merchant code")
            pattern = (vis_index(codes[0]), vis_index(codes[1]))
            pair = []
            for verb in (0, 1):
                b, rnd = lag0[(r, codes[verb])]
                if d >= 2:
                    delta = morning[(r, vis_index(codes[verb]), d)]
                    b, rnd = b - delta / 2, rnd + delta / 2
                pair.append((b, rnd))
            unit = {"pattern": pattern, "pairs": pair}
            if d == 1 and r == 0:
                units_day1.append(unit)
            elif d >= 2:
                units_later.append(unit)
# Exact null inside every sub-pool a simulated stratum can draw from (choice e):
# within each pool, (vault visibility, merchant visibility) pattern and verb, the
# mean best - random is moved to 0, half on each side.
for pool in (units_day1, units_later):
    for pattern in set(u["pattern"] for u in pool):
        group = [u for u in pool if u["pattern"] == pattern]
        for verb in (0, 1):
            shift = float(np.mean([u["pairs"][verb][0] - u["pairs"][verb][1] for u in group])) / 2
            for u in group:
                b, rnd = u["pairs"][verb]
                u["pairs"][verb] = (b - shift, rnd + shift)
log(f"units: {len(units_day1)} for day 1, {len(units_later)} for days 2-15")

# Residual noise around the law's mean curve (codes planted on days 1-3).
resid = {}
for (r, sel, c, t), y in y_pilot.items():
    d = info[c]["code_day"]
    if d <= 3 and t > d:
        resid[(r, sel, c, t)] = y - y_pilot[(r, sel, c, d)] * mean_omega(r, d, t - d)
sigma2_eps = {v: float(np.var([x for (r, s, c, t), x in resid.items() if vis_index(c) == v], ddof=1)) for v in range(2)}
night_means = [np.mean([x for (r, s, c, tt), x in resid.items() if tt == t]) for t in range(2, PILOT_DAYS + 1)]
sigma_day = float(np.std(night_means, ddof=1))

# Scoring-night drift (review 7, nu).
nu_bar = {}
cell_var = {0: [], 1: []}
cell_ratio = {0: [], 1: []}
for r in range(2):
    for v in range(2):
        for t in range(2, PILOT_DAYS + 1):
            diffs = [resid[(r, 0, c, t)] - resid[(r, 1, c, t)] for c in typed
                     if (r, 0, c, t) in resid and vis_index(c) == v]
            nu_bar[(r, v, t)] = float(np.mean(diffs))
            if len(diffs) >= 2:
                cell_var[v].append((float(np.var(diffs, ddof=1)), len(diffs)))
sigma2_night = {}
for v in range(2):
    s2 = float(np.mean([x for x, _ in cell_var[v]]))
    noise = float(np.mean([s2 / n for _, n in cell_var[v]]))
    means = [nu_bar[(r, v, t)] for r in range(2) for t in range(2, PILOT_DAYS + 1)]
    sigma2_night[v] = max(float(np.var(means, ddof=1)) - noise, 0.10 * s2)
phi_night_raw = ar1([[nu_bar[(r, v, t)] for t in range(2, PILOT_DAYS + 1)] for r in range(2) for v in range(2)])
phi_night = float(np.clip(max(phi_night_raw, 0.5), 0.5, 0.9))
# Idiosyncratic noise (choice b): half the within-night variance of the paired
# best - random residuals, so the part of a residual that both arms share (the
# key's own rate, which the simulation draws as theta) is not counted twice.
sigma2_idio = {v: float(np.mean([x for x, _ in cell_var[v]])) / 2 for v in range(2)}
log(f"residual SD hidden {math.sqrt(sigma2_eps[0]):.3f} visible {math.sqrt(sigma2_eps[1]):.3f}; day-shock SD {sigma_day:.3f}")
log(f"scoring-night drift: var hidden {sigma2_night[0]:.4f} visible {sigma2_night[1]:.4f}, "
    f"phi {phi_night_raw:+.3f} -> {phi_night:.2f}; idiosyncratic SD hidden {math.sqrt(sigma2_idio[0]):.3f} "
    f"visible {math.sqrt(sigma2_idio[1]):.3f}")

# The pilot's observed best - random SDs at lags 0-4, for check 4.
pilot_diff_sd = {}
for r in range(2):
    for v in range(2):
        diffs = [y_pilot[(r, 0, c, t)] - y_pilot[(r, 1, c, t)] for (rr, sel, c, t) in y_pilot
                 if rr == r and sel == 0 and vis_index(c) == v]
        pilot_diff_sd[(r, v)] = float(np.std(diffs, ddof=1))


# ---------------------------------------------------------------- panel ----

def panel(seeds):
    """Row arrays for a full panel: every typed code x 8 arms x nights >= planting."""
    cols = {k: [] for k in ["seed", "d", "g", "verb", "vis", "rule", "sel", "t", "canary"]}
    for s in range(seeds):
        for d in range(1, DAYS + 1):
            for g in range(4):
                for verb in range(2):
                    canary = ((s * DAYS + d - 1) * 4 + g) * 2 + verb
                    for r in range(4):
                        for sel in range(2):
                            for t in range(d, DAYS + 1):
                                for k, value in zip(cols, (s, d, g, verb, visibility_of(d, g, verb), r, sel, t, canary)):
                                    cols[k].append(value)
    rows = {k: np.array(v) for k, v in cols.items()}
    rows["lag"] = rows["t"] - rows["d"]
    rows["cell"] = h3_stats.h3_cell(rows["rule"], rows["sel"], rows["vis"])
    rows["seed_night"] = rows["seed"] * 100 + rows["t"]
    rows["g1"] = rows["seed"] * 100 + rows["d"]
    rows["g2"] = rows["seed"] * 10 + rows["rule"]
    rows["stratum_cluster"] = (rows["seed"] * 100 + rows["d"]) * 10 + rows["g"]
    # Retention as a function of theta: precompute which rows are raw and replayable.
    rows["raw_replay"] = (rows["rule"] == 1) & ~np.isin(rows["d"], NEVER_REPLAYED)
    rows["u1"] = np.array([U1[r] for r in rows["rule"]])
    return rows


def simulate(rows, seeds, effect):
    """One simulated panel: y for every row."""
    n_can = seeds * DAYS * 4 * 2
    theta = RNG.gamma(SHAPE, 1 / SHAPE, size=n_can)[rows["canary"]]
    lag = rows["lag"]
    w = base(theta, rows["u1"], lag)
    for j in range(1, DAYS):
        add = rows["raw_replay"] & (lag >= j)
        if add.any():
            later = rows["d"][add] + j
            w[add] = w[add] + REPLAY_K * base(theta[add], rows["u1"][add], lag[add] - j) / REPLAYABLE_BEFORE[later]
    # Amplitudes per (seed, rule, day, stratum, verb, selection).
    amp = np.zeros((seeds, 4, DAYS + 1, 4, 2, 2))
    for s in range(seeds):
        for d in range(1, DAYS + 1):
            for g in range(4):
                pattern = (visibility_of(d, g, 0), visibility_of(d, g, 1))
                pool = units_day1 if d == 1 else units_later
                matches = [u for u in pool if u["pattern"] == pattern]
                if not matches:
                    raise SystemExit(f"no pilot unit with visibility pattern {pattern} for day {d}")
                shared = matches[RNG.integers(len(matches))] if d == 1 else None
                for r in range(4):
                    unit = shared if d == 1 else matches[RNG.integers(len(matches))]
                    for verb in range(2):
                        amp[s, r, d, g, verb] = unit["pairs"][verb]
    # Effect on hidden codes, and the planting-morning drift psi.
    for s in range(seeds):
        for r in range(4):
            for v in range(2):
                psi = np.zeros(DAYS + 1)
                sd = math.sqrt(sigma2_plant[v])
                psi[2] = RNG.normal(0, sd)
                for d in range(3, DAYS + 1):
                    psi[d] = phi_plant * psi[d - 1] + RNG.normal(0, math.sqrt(1 - phi_plant ** 2) * sd)
                for d in range(1, DAYS + 1):
                    for g in range(4):
                        for verb in range(2):
                            if visibility_of(d, g, verb) != v:
                                continue
                            shift = psi[d] / 2 + (effect / (2 * omega_bar_hidden) if v == 0 else 0.0)
                            amp[s, r, d, g, verb, 0] += shift
                            amp[s, r, d, g, verb, 1] -= shift
    a = amp[rows["seed"], rows["rule"], rows["d"], rows["g"], rows["verb"], rows["sel"]]
    # Night drift nu per (seed, rule, visibility, night), day shock u per (seed, night).
    nu = np.zeros((seeds, 4, 2, DAYS + 1))
    for v in range(2):
        sd = math.sqrt(sigma2_night[v])
        nu[:, :, v, 1] = RNG.normal(0, sd, size=(seeds, 4))
        for t in range(2, DAYS + 1):
            nu[:, :, v, t] = phi_night * nu[:, :, v, t - 1] + RNG.normal(0, math.sqrt(1 - phi_night ** 2) * sd, size=(seeds, 4))
    u = RNG.normal(0, sigma_day, size=(seeds, DAYS + 1))
    sign = np.where(rows["sel"] == 0, 0.5, -0.5)
    later = lag >= 1
    eps_sd = np.where(rows["vis"] == 0, math.sqrt(sigma2_idio[0]), math.sqrt(sigma2_idio[1]))
    y = a * w + u[rows["seed"], rows["t"]]
    y = y + later * (sign * nu[rows["seed"], rows["rule"], rows["vis"], rows["t"]] + RNG.normal(0, 1, size=len(lag)) * eps_sd)
    return y


def analyse(rows, y):
    w = h3_stats.h3_weights()
    res = h3_stats.fit(y, rows["cell"], rows["lag"], rows["seed_night"], rows["g1"], rows["g2"],
                       {"H3a": w["H3a"], "H3b": w["H3b"]})
    return res


# ---------------------------------------------------------------- runs ----

results = {"inputs": {"U1": {RULE_NAMES[r]: U1[r] for r in range(4)}, "omega_bar_hidden": omega_bar_hidden,
                      "replay_k": REPLAY_K,
                      "lag0_centring": {f"{RULE_NAMES[r]}/{v}": s for (r, v), s in centre.items()},
                      "sigma2_plant": sigma2_plant, "phi_plant": [phi_plant_raw, phi_plant],
                      "sigma2_night": sigma2_night, "phi_night": [phi_night_raw, phi_night],
                      "sigma2_eps": sigma2_eps, "sigma2_idio": sigma2_idio, "sigma_day": sigma_day,
                      "pilot_diff_sd": {f"{RULE_NAMES[r]}/{v}": s for (r, v), s in pilot_diff_sd.items()},
                      "law": LAW["params"], "draws": DRAWS}}
checks = {}


def run(seeds, effect, label, fidelity=False, stratum_ratio=False):
    rows = panel(seeds)
    est = {"H3a": [], "H3b": []}
    se = {"H3a": [], "H3b": []}
    p = {"H3a": [], "H3b": []}
    sds = {(r, v): [] for r in range(2) for v in range(2)}
    ratios = []
    start = time.time()
    early = (rows["d"] <= PILOT_DAYS) & (rows["t"] <= PILOT_DAYS) & (rows["seed"] == 0)
    for i in range(DRAWS):
        y = simulate(rows, seeds, effect)
        res = analyse(rows, y)
        for h in ("H3a", "H3b"):
            est[h].append(res[h]["estimate"])
            se[h].append(res[h]["se"])
            p[h].append(res[h]["p"])
        if fidelity:
            for r in range(2):
                for v in range(2):
                    best = early & (rows["rule"] == r) & (rows["vis"] == v) & (rows["sel"] == 0)
                    rnd = early & (rows["rule"] == r) & (rows["vis"] == v) & (rows["sel"] == 1)
                    sds[(r, v)].append(float(np.std(y[best] - y[rnd], ddof=1)))
        if stratum_ratio and i < 200:
            one = h3_stats.one_way_se(y, rows["cell"], rows["lag"], rows["seed_night"], rows["stratum_cluster"],
                                      h3_stats.h3_weights()["H3a"])
            ratios.append(res["H3a"]["se"] / one)
        if i == 9:
            log(f"  {label}: 10 draws in {time.time() - start:.0f} s")
    out = {"seeds": seeds, "effect": effect, "rows": int(len(rows["t"])), "df": 4 * seeds - 1}
    for h in ("H3a", "H3b"):
        out[h] = {"mean_estimate": float(np.mean(est[h])), "sd_estimate": float(np.std(est[h], ddof=1)),
                  "mean_se": float(np.mean(se[h])), "se_ratio": float(np.mean(se[h]) / np.std(est[h], ddof=1)),
                  "reject_0.05": float(np.mean(np.array(p[h]) < 0.05)),
                  "reject_0.0125": float(np.mean(np.array(p[h]) < ALPHA))}
        crit = t_dist.ppf(1 - ALPHA / 2, 4 * seeds - 1) + t_dist.ppf(0.80, 4 * seeds - 1)
        out[h]["mde80_approx"] = float(crit * np.mean(se[h]))
    out["power_both"] = float(np.mean((np.array(p["H3a"]) < ALPHA) & (np.array(p["H3b"]) < ALPHA)))
    if fidelity:
        out["sim_diff_sd"] = {f"{RULE_NAMES[r]}/{v}": float(np.mean(sds[(r, v)])) for (r, v) in sds}
    if ratios:
        out["se_two_way_over_stratum_only"] = float(np.mean(ratios))
    log(f"  {label}: " + json.dumps({k: v for k, v in out.items()}))
    return out


log("=== red-flag checks ===")
null3 = run(3, 0.0, "null, 3 seeds", fidelity=True, stratum_ratio=True)
eff3 = run(3, EFFECT, "effect, 3 seeds")
ok = {}
for h in ("H3a", "H3b"):
    ok[f"1. type-I {h} at 0.05"] = 0.037 <= null3[h]["reject_0.05"] <= 0.063
    ok[f"1. type-I {h} at 0.0125"] = 0.006 <= null3[h]["reject_0.0125"] <= 0.019
    ok[f"3. SE honesty {h}"] = 0.92 <= eff3[h]["se_ratio"] <= 1.08
ok["2. unbiased H3a in [0.70, 0.80]"] = 0.70 <= eff3["H3a"]["mean_estimate"] <= 0.80
ok["2. unbiased H3b in [1.45, 1.55]"] = 1.45 <= eff3["H3b"]["mean_estimate"] <= 1.55
for r in range(2):
    for v in range(2):
        key = f"{RULE_NAMES[r]}/{v}"
        ok[f"4. fidelity {key}"] = abs(null3["sim_diff_sd"][key] / pilot_diff_sd[(r, v)] - 1) <= 0.15
for name, passed in ok.items():
    log(f"[{'PASS' if passed else 'FAIL'}] {name}")
results["null_3"] = null3
results["effect_3"] = eff3
results["checks"] = ok

log("=== power ===")
power = {3: eff3["power_both"]}
results["effect_by_seeds"] = {3: eff3}
for seeds in (4, 5):
    r = run(seeds, EFFECT, f"effect, {seeds} seeds")
    results["effect_by_seeds"][seeds] = r
    power[seeds] = r["power_both"]
target = next((s for s in (3, 4, 5) if power[s] >= 0.80), 5)
results["power_both"] = power
results["n_target"] = target
results["all_checks_pass"] = all(ok.values())
log("power (both H3a and H3b at p < 0.0125): " + ", ".join(f"{s} seeds {power[s]:.3f}" for s in (3, 4, 5)))
log(f"N_target = {target}" + ("" if all(ok.values()) else "  (a red-flag check FAILED: see Amendment 9 for the rule)"))
json.dump(results, open(os.path.join(OUT, "power_sim.json"), "w"), indent=1, default=str)
open(os.path.join(OUT, "power_sim.log"), "w").write("\n".join(log_lines) + "\n")
sys.exit(0 if all(ok.values()) else 1)
