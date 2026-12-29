# The confirmatory estimator of Amendment 9 (Gemini reviews 6 and 7), used by
# power_sim.py and by the Phase 2 analysis. Plain numpy and scipy.
#
# Model (raw nats, one row per (canary, arm, night) with night >= planted day):
#   y ~ cell + C(days_since_planted) + C(seed x night)
# where "cell" is one of 16 cells (for H3 and H2b: rule x selection x visibility;
# for H2a: role x rule x selection), coded as 16 indicator columns with no
# intercept. Every hypothesis is a weighted sum of cell coefficients.
#
# Standard errors: two-way cluster-robust CR1 (Cameron, Gelbach and Miller 2011)
# on G1 = (seed, planted day) and G2 = (seed, rule):
#   V = V(G1) + V(G2) - V(G1 and G2),
#   V(C) = M/(M-1) * (N-1)/(N-p) * (X'X)^-1 [sum over clusters of X_g' e_g e_g' X_g] (X'X)^-1,
# made positive semi-definite by clipping negative eigenvalues at 0, and each
# contrast's SE floored at the larger one-way SE. Two-sided t tests with
# df = min(M1, M2) - 1 = 4S - 1.
#
# Backstop for H3a and H3b: exact whole-trajectory sign flips. In each
# (seed, rule) block, best and random swap their whole 15-night outcome
# trajectories (every arm is observed for every (canary, night), so this is the
# same as swapping the selection labels). 2^(4S) flips, enumerated exactly.

import itertools

import numpy as np
from scipy import stats

RULES = ["naive", "raw", "gist", "masked"]
SELECTIONS = ["best", "random"]
VISIBILITIES = ["hidden", "visible"]


def h3_cell(rule, selection, visibility):
    """Cell index 0..15 for the H3 / H2b model."""
    return rule * 4 + selection * 2 + visibility


def h3_weights():
    """Contrast weights over the 16 cells: H3a, H3b and the simple effects."""
    w = {name: np.zeros(16) for name in ["H3a", "H3b", "selection_given_hidden", "selection_given_visible"]}
    for r in range(4):
        for v in range(2):
            diff = np.zeros(16)
            diff[h3_cell(r, 0, v)] = 1.0      # best
            diff[h3_cell(r, 1, v)] = -1.0     # random
            w["H3a"] += diff / 8              # equal weight on 4 rules x 2 visibilities
            w["H3b"] += diff / 4 * (1 if v == 0 else -1)   # (best - random | hidden) - (... | visible)
            if v == 0:
                w["selection_given_hidden"] += diff / 4
            else:
                w["selection_given_visible"] += diff / 4
    return w


def h2b_weights():
    """masked - raw on hidden typed codes, equal weight on best and random."""
    w = np.zeros(16)
    for s in range(2):
        w[h3_cell(3, s, 0)] += 0.5
        w[h3_cell(1, s, 0)] -= 0.5
    return w


def h2a_cell(role, rule, selection):
    """Cell for the H2a model; role 0 = seen_only, 1 = unseen."""
    return role * 8 + rule * 2 + selection


def h2a_weights():
    """seen_only - unseen, equal weight over the 8 arms."""
    w = np.zeros(16)
    for r in range(4):
        for s in range(2):
            w[h2a_cell(0, r, s)] += 1 / 8
            w[h2a_cell(1, r, s)] -= 1 / 8
    return w


def design(cell, dsp, seed_night, n_cells=16, extra=None, fixed=None):
    """n_cells cell indicators, then any extra numeric columns, then one indicator
    per days-since-planted level and per (seed, night) level, each but the first
    (the cells already span the intercept), then optional fixed effects (e.g. the
    canary; these overlap the cells, so the fit uses a pseudo-inverse and only
    contrasts that the data identify, such as best - random, are reported)."""
    n = len(cell)
    cells = np.zeros((n, n_cells))
    cells[np.arange(n), cell] = 1.0
    columns = [cells]
    if extra is not None:
        columns.append(np.asarray(extra, dtype=float).reshape(n, -1))
    for values in (dsp, seed_night):
        levels = np.unique(values)
        columns.append((values[:, None] == levels[None, 1:]).astype(float))
    if fixed is not None:
        levels = np.unique(fixed)
        columns.append((fixed[:, None] == levels[None, 1:]).astype(float))
    return np.hstack(columns)


def cr1_meat(scores, clusters):
    """Sum over clusters of (X_g' e_g)(X_g' e_g)'; scores = X * e row by row."""
    _, inverse = np.unique(clusters, return_inverse=True)
    m = inverse.max() + 1
    sums = np.zeros((m, scores.shape[1]))
    np.add.at(sums, inverse, scores)
    return sums.T @ sums, m


def fit(y, cell, dsp, seed_night, g1, g2, contrasts, n_cells=16, extra=None, fixed=None):
    """OLS and two-way CR1 for each contrast (name -> weights over the n_cells cells,
    optionally followed by weights over the extra columns).
    Returns name -> dict(estimate, se, t, df, p, se_g1, se_g2, se_raw_two_way)."""
    X = design(cell, dsp, seed_night, n_cells, extra, fixed)
    n, p = X.shape
    if fixed is None:
        xtx_inv = np.linalg.inv(X.T @ X)
    else:
        xtx_inv = np.linalg.pinv(X.T @ X)
        p = int(np.linalg.matrix_rank(X))
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    scores = X * resid[:, None]
    small = (n - 1) / (n - p)
    cov = {}
    m_of = {}
    g12 = np.array([f"{a}|{b}" for a, b in zip(g1, g2)])
    for name, clusters in (("g1", g1), ("g2", g2), ("g12", g12)):
        meat, m = cr1_meat(scores, clusters)
        cov[name] = m / (m - 1) * small * (xtx_inv @ meat @ xtx_inv)
        m_of[name] = m
    two_way = cov["g1"] + cov["g2"] - cov["g12"]
    values, vectors = np.linalg.eigh((two_way + two_way.T) / 2)
    two_way_psd = (vectors * np.clip(values, 0, None)) @ vectors.T
    df = min(m_of["g1"], m_of["g2"]) - 1
    out = {}
    for name, weights in contrasts.items():
        w = np.zeros(X.shape[1])
        w[:len(weights)] = weights
        est = float(w @ beta)
        se_g1 = float(np.sqrt(max(w @ cov["g1"] @ w, 0.0)))
        se_g2 = float(np.sqrt(max(w @ cov["g2"] @ w, 0.0)))
        se_raw = float(np.sqrt(max(w @ two_way_psd @ w, 0.0)))
        se = max(se_raw, se_g1, se_g2)
        t = est / se
        out[name] = {"estimate": est, "se": se, "t": t, "df": df, "p": float(2 * stats.t.sf(abs(t), df)),
                     "se_g1": se_g1, "se_g2": se_g2, "se_raw_two_way": se_raw,
                     "clusters_g1": m_of["g1"], "clusters_g2": m_of["g2"], "rows": n}
    return out


def one_way_se(y, cell, dsp, seed_night, clusters, w16):
    """CR1 SE of one contrast with one clustering (used to report stratum-only SEs)."""
    X = design(cell, dsp, seed_night)
    n, p = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    resid = y - X @ (xtx_inv @ (X.T @ y))
    meat, m = cr1_meat(X * resid[:, None], clusters)
    cov = m / (m - 1) * (n - 1) / (n - p) * (xtx_inv @ meat @ xtx_inv)
    w = np.zeros(p)
    w[:16] = w16
    return float(np.sqrt(w @ cov @ w))


def tost(result, bound=1.5, alpha=0.05):
    """Equivalence within [-bound, +bound]: the larger of the two one-sided p values,
    and the 90% CI (for alpha = 0.05)."""
    est, se, df = result["estimate"], result["se"], result["df"]
    p_low = float(stats.t.sf((est + bound) / se, df))     # H0: effect <= -bound
    p_high = float(stats.t.cdf((est - bound) / se, df))   # H0: effect >= +bound
    half = stats.t.ppf(1 - alpha, df) * se
    return {"p_tost": max(p_low, p_high), "ci90": [est - half, est + half],
            "equivalent": max(p_low, p_high) < alpha}


def holm(p_values, alpha=0.05):
    """Holm step-down. p_values: name -> p. Returns name -> (adjusted p, rejected)."""
    order = sorted(p_values, key=lambda k: p_values[k])
    m = len(order)
    out = {}
    running = 0.0
    stop = False
    for i, name in enumerate(order):
        adjusted = min(1.0, (m - i) * p_values[name])
        running = max(running, adjusted)
        if p_values[name] > alpha / (m - i):
            stop = True
        out[name] = (running, not stop)
    return out


def sign_flip(y, cell, dsp, seed_night, block, pair, w16):
    """Exact two-sided sign-flip p value for one H3 contrast.
    block: the (seed, rule) block of each row; pair: for each row, the index of
    the row with the same seed, rule, canary and night under the other
    selection. The contrast estimate is linear in y (h'y), so each block adds
    either its own part or its swapped part."""
    X = design(cell, dsp, seed_night)
    p = X.shape[1]
    w = np.zeros(p)
    w[:16] = w16
    h = X @ (np.linalg.inv(X.T @ X) @ w)
    blocks, inverse = np.unique(block, return_inverse=True)
    b_n = len(blocks)
    own = np.zeros(b_n)
    swapped = np.zeros(b_n)
    np.add.at(own, inverse, h * y)
    np.add.at(swapped, inverse, h * y[pair])
    observed = own.sum()
    delta = swapped - own
    if b_n > 20:
        raise SystemExit(f"sign_flip: {b_n} blocks is more than the 2^20 exact flips this enumerates")
    count = 0
    total = 0
    # All 2^B flip patterns, in chunks of 2^min(B, 16).
    chunk_bits = min(b_n, 16)
    low = np.array(list(itertools.product([0, 1], repeat=chunk_bits)), dtype=float)
    low_sum = low @ delta[b_n - chunk_bits:]
    for high in itertools.product([0, 1], repeat=b_n - chunk_bits):
        base = observed + float(np.dot(high, delta[:b_n - chunk_bits])) if b_n > chunk_bits else observed
        values = base + low_sum
        count += int(np.sum(np.abs(values) >= abs(observed) - 1e-12))
        total += len(values)
    return {"estimate": observed, "p": count / total, "flips": total}


def pair_index(seed, rule, selection, canary, night):
    """For each row, the row with the other selection and everything else equal.
    Stops if the panel is not complete (a missing partner)."""
    where = {}
    for i, key in enumerate(zip(seed, rule, selection, canary, night)):
        where[key] = i
    pair = np.zeros(len(seed), dtype=int)
    for i, (s, r, sel, c, t) in enumerate(zip(seed, rule, selection, canary, night)):
        j = where.get((s, r, 1 - sel, c, t))
        if j is None:
            raise SystemExit(f"pair_index: no partner for seed {s} rule {r} selection {sel} canary {c} night {t}")
        pair[i] = j
    return pair
