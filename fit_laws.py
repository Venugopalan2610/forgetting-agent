# Phase 1 analysis (PREREG Amendment 8, sections 2.7-2.8): fit the four
# forgetting laws, judge them on the three held-out tests, run the per-key
# check, and freeze the winning law for Phase 2.
#
#   python fit_laws.py <folder with runs/<name>/{plan.json,scores.jsonl}> <out folder>
#
# Run names are s<seed>_<regime>_lr<lr>_wd<wd>, as phase1.sh saves them.
#
# Choices the amendment leaves open, fixed here before any Phase 1 number was
# read (this file is committed before it is run on real data):
#  1. Order inside a batch: a deposit made in batch d starts ageing from batch
#     d + 1. The gain "just before" a deposit in batch d counts interference up
#     to batch d - 1.
#  2. Only typed code rows (open_vault answers) count as codes in a batch.
#     A seen-only row shows a code on screen but types none, so it counts as a
#     code-free row, like every background row.
#  3. In L2 the scale u0 cannot be told apart from the lambdas (U / u0 is all
#     that matters), so u0 is fixed at 1 and the lambdas carry the scale. In L4
#     the same holds for the gamma's rate, so theta's mean is fixed at 1 (rate =
#     shape a). Both are the same families of curves as written in the amendment.
#  4. The eta^kappa factor uses eta / 2e-4, so alpha and the lambdas are in
#     units of night.py's rate (the same curves, better-conditioned numbers).
#  5. The floor rho (L1, L2, L4) is kept if the law fitted with it has a higher
#     test-1 log-likelihood than the law fitted without it.
#  6. Test 2's error is the mean squared error over every (key, checkpoint) of
#     checkpoints 1800-4800. For L4 a key's rate is estimated by its posterior
#     over the theta grid given checkpoints 800-1300.
#  7. L4 integrates theta out on a grid of 48 equal-probability quantiles.
#  8. Every law is fitted from the same 6 fixed starting points, by
#     Nelder-Mead then Powell (scipy), and the best likelihood is kept.
#  9. Keys that fail the routing check (P(open_vault(") < 0.95 at batch 0)
#     are left out everywhere and listed.

import json
import math
import os
import random
import re
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import gamma as gamma_dist

DATA = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FIT_SEEDS = [101, 102]
HELD_OUT_SEED = 103
FIT_FIRST, FIT_LAST = 400, 4800          # checkpoints used in fitting (4801, the savings batch, is not)
CHASE = [800, 825, 900, 1050, 1300, 1800, 2800, 3800, 4800]
EARLY = [800, 825, 900, 1050, 1300]
LATE = [1800, 2800, 3800, 4800]
GRID = 48
BATCH = 4
log_lines = []


def log(text):
    print(text, flush=True)
    log_lines.append(text)


# ---------------------------------------------------------------- data ----

def code_of(action):
    found = re.search(r'open_vault\("([^"]*)"\)', action)
    return found.group(1) if found else None


runs = []
for name in sorted(os.listdir(os.path.join(DATA, "runs"))):
    m = re.match(r"s(\d+)_(\w+?)_lr([0-9.e-]+)_wd([0-9.e-]+)$", name)
    if not m:
        continue
    folder = os.path.join(DATA, "runs", name)
    plan = json.load(open(os.path.join(folder, "plan.json")))
    scores = [json.loads(line) for line in open(os.path.join(folder, "scores.jsonl"))]
    runs.append({"name": name, "seed": int(m.group(1)), "regime": m.group(2), "lr": float(m.group(3)),
                 "wd": float(m.group(4)), "plan": plan, "scores": scores})
log(f"{len(runs)} runs read from {DATA}")

# One record per scored key: its batch-by-batch code rows and its gains.
keys = []
excluded = []
for run in runs:
    plan = run["plan"]
    total = plan["total_batches"]
    own = np.zeros(total + 1)
    rows_by_batch = {int(b): rows for b, rows in plan["inject"].items()}
    by_key = {}
    for s in run["scores"]:
        by_key.setdefault(s["key"], {})[s["after_batches"]] = s
    for k in plan["keys"]:
        if k["role"] not in ("pulsed", "spaced"):
            continue
        at_zero = by_key[k["key"]].get(0)
        p_route = math.exp(at_zero["verb_logp"])
        if p_route < 0.95:
            excluded.append((run["name"], k["key"], round(p_route, 3)))
            continue
        free = np.zeros(total + 1)
        cross = np.zeros(total + 1)
        same = np.zeros(total + 1)
        deposits = []
        for b in range(1, total + 1):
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
            deposits += [b] * n_self
            free[b] = (BATCH - n_self - n_same - n_cross) / BATCH
            cross[b] = n_cross
            same[b] = n_same
        base = by_key[k["key"]][0]["delta"]
        gains = {t: s["delta"] - base for t, s in by_key[k["key"]].items()}
        keys.append({"run": run["name"], "seed": run["seed"], "regime": run["regime"], "lr": run["lr"],
                     "key": k["key"], "role": k["role"], "dose": k["dose"], "k": k.get("k"),
                     "deposits": deposits, "cum": np.stack([np.cumsum(free), np.cumsum(cross), np.cumsum(same)]),
                     "gains": gains, "verb_p": {t: math.exp(s["verb_logp"]) for t, s in by_key[k["key"]].items()}})
log(f"{len(keys)} pulsed/spaced keys kept; {len(excluded)} left out by the routing check: {excluded}")


def pack(selected, checkpoints_of):
    """Arrays for a set of keys: deposits and checkpoints as cumulative interference counts."""
    n = len(selected)
    d_max = max(len(k["deposits"]) for k in selected)
    t_max = max(len(checkpoints_of(k)) for k in selected)
    dep_cum = np.zeros((3, n, d_max))       # counts through batch d
    dep_cum_before = np.zeros((3, n, d_max))   # counts through batch d - 1
    dep_batch = np.full((n, d_max), 10 ** 9)
    dep_valid = np.zeros((n, d_max))
    chk_cum = np.zeros((3, n, t_max))
    chk_batch = np.zeros((n, t_max))
    obs = np.zeros((n, t_max))
    obs_valid = np.zeros((n, t_max))
    eta = np.zeros(n)
    for i, k in enumerate(selected):
        eta[i] = k["lr"] / 2e-4
        for j, d in enumerate(k["deposits"]):
            dep_cum[:, i, j] = k["cum"][:, d]
            dep_cum_before[:, i, j] = k["cum"][:, d - 1]
            dep_batch[i, j] = d
            dep_valid[i, j] = 1
        for j, t in enumerate(checkpoints_of(k)):
            chk_cum[:, i, j] = k["cum"][:, t]
            chk_batch[i, j] = t
            obs[i, j] = k["gains"][t]
            obs_valid[i, j] = 1
    started = (dep_batch[:, None, :] <= chk_batch[:, :, None]).astype(float)   # (n, T, D)
    return {"keys": selected, "dep_cum": dep_cum, "dep_cum_before": dep_cum_before, "dep_valid": dep_valid,
            "chk_cum": chk_cum, "chk_batch": chk_batch, "started": started, "obs": obs,
            "obs_valid": obs_valid, "eta": eta}


def fit_checkpoints(k):
    return [t for t in sorted(k["gains"]) if FIT_FIRST <= t <= FIT_LAST]


def chase_checkpoints(k):
    return [t for t in CHASE if t in k["gains"]]


def spaced_checkpoints(k):
    return [t for t in sorted(k["gains"]) if t > 0]


core = [k for k in keys if k["role"] == "pulsed"]
spaced = [k for k in keys if k["role"] == "spaced"]
train = pack([k for k in core if k["seed"] in FIT_SEEDS], fit_checkpoints)
test1 = pack([k for k in core if k["seed"] == HELD_OUT_SEED], chase_checkpoints)
test3 = pack(spaced, spaced_checkpoints)
everything = pack(core, fit_checkpoints)
log(f"fit: {len(train['keys'])} keys; test 1/2: {len(test1['keys'])} keys; test 3: {len(test3['keys'])} keys")


# ---------------------------------------------------------------- laws ----
# A parameter vector is unconstrained; each law turns it into named values.

SHARED = ["log_alpha", "kappa", "log_M", "log_l_ortho", "log_l_cross", "log_l_same", "log_sigma"]
EXTRA = {"L1": [], "L2": ["log_beta"], "L3": ["logit_w", "logit_c"], "L4": ["log_a"], "NB": []}


def names_of(law, floor):
    return SHARED + EXTRA[law] + (["logit_rho"] if floor else [])


def unpack(law, floor, x):
    v = dict(zip(names_of(law, floor), x))
    p = {"alpha": math.exp(v["log_alpha"]), "kappa": v["kappa"], "M": math.exp(v["log_M"]),
         "l_ortho": math.exp(v["log_l_ortho"]), "l_cross": math.exp(v["log_l_cross"]),
         "l_same": math.exp(v["log_l_same"]), "sigma": math.exp(v["log_sigma"])}
    if law == "L2":
        p["beta"] = math.exp(v["log_beta"])
    if law == "L3":
        p["w"] = 1 / (1 + math.exp(-v["logit_w"]))
        p["c"] = 1 / (1 + math.exp(-v["logit_c"]))
    if law == "L4":
        p["a"] = math.exp(v["log_a"])
    p["rho"] = 1 / (1 + math.exp(-v["logit_rho"])) if floor else 0.0
    return p


def decay(law, p, age):
    if law == "NB":
        return np.ones_like(age)
    if law in ("L1", "L4"):
        base = np.exp(-age)
    elif law == "L2":
        base = (1 + age) ** (-p["beta"])
    else:
        base = (1 - p["w"]) * np.exp(-age) + p["w"] * np.exp(-p["c"] * age)
    return p["rho"] + (1 - p["rho"]) * base


def theta_grid(p):
    q = (np.arange(GRID) + 0.5) / GRID
    return gamma_dist.ppf(q, p["a"], scale=1 / p["a"])


def predict(law, p, data):
    """Predicted gains, shape (G, keys, checkpoints); G = 48 for L4, else 1."""
    s = data["eta"] ** p["kappa"]
    lam = np.array([p["l_ortho"], p["l_cross"], p["l_same"]])
    c_dep = s[:, None] * np.tensordot(lam, data["dep_cum"], axes=1)
    c_dep_before = s[:, None] * np.tensordot(lam, data["dep_cum_before"], axes=1)
    c_chk = s[:, None] * np.tensordot(lam, data["chk_cum"], axes=1)
    thetas = theta_grid(p) if law == "L4" else np.ones(1)
    th = thetas[:, None, None]
    c_dep, c_dep_before, c_chk = th * c_dep, th * c_dep_before, th * c_chk
    g_n, k_n, d_n = c_dep.shape
    deposits = np.zeros((g_n, k_n, d_n))
    uptake = p["alpha"] * s
    for j in range(d_n):
        if j > 0:
            age = c_dep_before[:, :, j:j + 1] - c_dep[:, :, :j]
            m_before = np.sum(deposits[:, :, :j] * decay(law, p, np.maximum(age, 0)), axis=2)
        else:
            m_before = np.zeros((g_n, k_n))
        room = np.clip((p["M"] - m_before) / p["M"], 0, None)
        deposits[:, :, j] = uptake[None, :] * room * data["dep_valid"][None, :, j]
    age = c_chk[:, :, :, None] - c_dep[:, :, None, :]
    traces = deposits[:, :, None, :] * decay(law, p, np.maximum(age, 0)) * data["started"][None]
    return traces.sum(axis=3)


def key_loglik(law, p, data, pred=None, which=None):
    """Log-likelihood per key (theta integrated out for L4)."""
    pred = predict(law, p, data) if pred is None else pred
    valid = data["obs_valid"] if which is None else data["obs_valid"] * which
    sig = p["sigma"]
    point = -0.5 * ((data["obs"][None] - pred) / sig) ** 2 - math.log(sig * math.sqrt(2 * math.pi))
    per = np.sum(point * valid[None], axis=2)          # (G, keys)
    return logsumexp(per, axis=0) - math.log(per.shape[0])


def null_a_loglik(sigma, data):
    point = -0.5 * (data["obs"] / sigma) ** 2 - math.log(sigma * math.sqrt(2 * math.pi))
    return np.sum(point * data["obs_valid"], axis=1)


# ---------------------------------------------------------------- fitting ----

START = {"log_alpha": math.log(0.5), "kappa": 1.0, "log_M": math.log(15.0), "log_l_ortho": math.log(1e-3),
         "log_l_cross": math.log(1e-2), "log_l_same": math.log(0.1), "log_sigma": math.log(1.5),
         "log_beta": math.log(0.5), "logit_w": 0.0, "logit_c": -2.0, "log_a": 0.0, "logit_rho": -2.0}


def fit(law, floor, data):
    names = names_of(law, floor)
    if law == "NB":
        names = [n for n in names if not n.startswith("log_l_")]

    def full(x):
        v = dict(zip(names, x))
        return [v.get(n, math.log(1e-12) if n.startswith("log_l_") else START[n]) for n in names_of(law, floor)]

    def objective(x):
        try:
            value = -np.sum(key_loglik(law, unpack(law, floor, full(x)), data))
        except (FloatingPointError, OverflowError, ValueError):
            # A search step can push a log-parameter so far that exp() overflows
            # (first real run, 29 Dec 2026): such a point is simply rejected.
            return 1e12
        return value if np.isfinite(value) else 1e12

    best = None
    for i in range(6):
        rng = random.Random(f"start-{law}-{floor}-{i}")
        x0 = [START[n] + (0 if i == 0 else rng.uniform(-1.0, 1.0)) for n in names]
        result = minimize(objective, x0, method="Nelder-Mead",
                          options={"maxfev": 4000 * len(names), "xatol": 1e-6, "fatol": 1e-6, "adaptive": True})
        result = minimize(objective, result.x, method="Powell", options={"maxfev": 4000 * len(names), "xtol": 1e-6})
        if best is None or result.fun < best.fun:
            best = result
    p = unpack(law, floor, full(best.x))
    return {"law": law, "floor": floor, "params": p, "neg_loglik": float(best.fun), "x": [float(v) for v in full(best.x)]}


np.seterr(over="ignore", under="ignore", invalid="ignore")
fits = {}
for law in ["L1", "L2", "L3", "L4"]:
    for floor in ([False] if law == "L3" else [False, True]):
        f = fit(law, floor, train)
        fits[(law, floor)] = f
        log(f"fit {law}{' + floor' if floor else ''}: -loglik {f['neg_loglik']:.1f}  "
            + ", ".join(f"{k}={v:.4g}" for k, v in f["params"].items()))
null_b = fit("NB", False, train)
log(f"fit N-B: -loglik {null_b['neg_loglik']:.1f}")
sigma_a = math.sqrt(np.sum(train["obs"] ** 2 * train["obs_valid"]) / np.sum(train["obs_valid"]))
log(f"fit N-A: sigma {sigma_a:.4g}")


# ---------------------------------------------------------------- tests ----

def late_mask(data, points):
    return np.isin(data["chk_batch"], points).astype(float)


def test_scores(law, p):
    t1 = float(np.sum(key_loglik(law, p, test1)))
    pred = predict(law, p, test1)
    early = late_mask(test1, EARLY)
    late = late_mask(test1, LATE) * test1["obs_valid"]
    if pred.shape[0] > 1:
        sig = p["sigma"]
        point = -0.5 * ((test1["obs"][None] - pred) / sig) ** 2
        weights = np.sum(point * (early * test1["obs_valid"])[None], axis=2)      # (G, keys)
        weights = np.exp(weights - logsumexp(weights, axis=0))
        late_pred = np.sum(weights[:, :, None] * pred, axis=0)
    else:
        late_pred = pred[0]
    per_key_t2 = np.sum((test1["obs"] - late_pred) ** 2 * late, axis=1) / np.maximum(np.sum(late, axis=1), 1)
    t2 = float(np.sum((test1["obs"] - late_pred) ** 2 * late) / np.sum(late))
    t3 = float(np.sum(key_loglik(law, p, test3)))
    return {"test1_loglik": t1, "test2_mse": t2, "test3_loglik": t3, "per_key_test2": per_key_t2.tolist()}


def null_a_scores():
    late = late_mask(test1, LATE) * test1["obs_valid"]
    return {"test1_loglik": float(np.sum(null_a_loglik(sigma_a, test1))),
            "test2_mse": float(np.sum(test1["obs"] ** 2 * late) / np.sum(late)),
            "test3_loglik": float(np.sum(null_a_loglik(sigma_a, test3)))}


scores = {}
for (law, floor), f in fits.items():
    scores[(law, floor)] = test_scores(law, f["params"])
nulls = {"N-A": null_a_scores(), "N-B": test_scores("NB", null_b["params"])}
for name, s in nulls.items():
    log(f"{name}: test1 {s['test1_loglik']:.1f}  test2 {s['test2_mse']:.3f}  test3 {s['test3_loglik']:.1f}")

chosen_variant = {}
for law in ["L1", "L2", "L3", "L4"]:
    if law == "L3":
        chosen_variant[law] = False
        continue
    with_floor = scores[(law, True)]["test1_loglik"] > scores[(law, False)]["test1_loglik"]
    chosen_variant[law] = with_floor
for law in ["L1", "L2", "L3", "L4"]:
    s = scores[(law, chosen_variant[law])]
    log(f"{law}{' + floor' if chosen_variant[law] else ''}: test1 {s['test1_loglik']:.1f}  "
        f"test2 {s['test2_mse']:.3f}  test3 {s['test3_loglik']:.1f}")

kept = []
for law in ["L1", "L2", "L3", "L4"]:
    s = scores[(law, chosen_variant[law])]
    beats = all(s["test1_loglik"] > n["test1_loglik"] and s["test3_loglik"] > n["test3_loglik"] for n in nulls.values())
    log(f"{law}: {'kept' if beats else 'dropped'} (must beat N-A and N-B on tests 1 and 3)")
    if beats:
        kept.append(law)

winner = None
ranks = {}
if kept:
    def rank(values, higher_is_better):
        order = sorted(values, key=lambda v: -values[v] if higher_is_better else values[v])
        return {law: order.index(law) + 1 for law in values}
    r1 = rank({l: scores[(l, chosen_variant[l])]["test1_loglik"] for l in kept}, True)
    r2 = rank({l: scores[(l, chosen_variant[l])]["test2_mse"] for l in kept}, False)
    r3 = rank({l: scores[(l, chosen_variant[l])]["test3_loglik"] for l in kept}, True)
    ranks = {l: {"test1": r1[l], "test2": r2[l], "test3": r3[l], "sum": r1[l] + r2[l] + r3[l]} for l in kept}
    winner = min(kept, key=lambda l: (ranks[l]["sum"], r1[l]))
    log(f"ranks: {ranks}")
    log(f"THE PHASE 1 LAW: {winner}{' + floor' if chosen_variant[winner] else ''}")
else:
    log("NO LAW KEPT: no law beats both nulls on tests 1 and 3")

frozen = None
if winner:
    frozen = fit(winner, chosen_variant[winner], everything)
    log("refitted on all three seeds: " + ", ".join(f"{k}={v:.5g}" for k, v in frozen["params"].items()))


# ---------------------------------------------------------------- per-key check ----
# Keys with gain >= 2 nats at the end of the pulse (checkpoint 800), one at a
# time over the chase, using U from the pooled L2 fit (its lambdas and kappa,
# u0 = 1): exponential A*exp(-r*U) against power A*(1+U)^(-b). Both have 2 free
# parameters, so BIC picks the lower residual sum of squares.

per_key = []
l2 = fits[("L2", chosen_variant["L2"])]["params"]
lam = np.array([l2["l_ortho"], l2["l_cross"], l2["l_same"]])
for k in core:
    pulse_deposits = [d for d in k["deposits"] if d <= 800]     # not the savings batch 4801
    if k["gains"].get(800, -1e9) < 2 or not pulse_deposits:
        continue
    last = pulse_deposits[-1]
    ts = [t for t in CHASE if t in k["gains"] and t >= last]
    s = (k["lr"] / 2e-4) ** l2["kappa"]
    u = np.array([s * lam @ (k["cum"][:, t] - k["cum"][:, last]) for t in ts])
    y = np.array([k["gains"][t] for t in ts])
    n = len(ts)

    def rss_exp(x):
        return float(np.sum((y - math.exp(x[0]) * np.exp(-math.exp(x[1]) * u)) ** 2))

    def rss_pow(x):
        return float(np.sum((y - math.exp(x[0]) * (1 + u) ** (-math.exp(x[1]))) ** 2))

    if n < 3:
        continue
    start = [math.log(max(y[0], 0.1)), 0.0]
    e = minimize(rss_exp, start, method="Nelder-Mead").fun
    pw = minimize(rss_pow, start, method="Nelder-Mead").fun
    bic_e = n * math.log(max(e, 1e-12) / n) + 2 * math.log(n)
    bic_p = n * math.log(max(pw, 1e-12) / n) + 2 * math.log(n)
    per_key.append({"run": k["run"], "key": k["key"], "dose": k["dose"], "gain_800": k["gains"][800],
                    "bic_exp": bic_e, "bic_power": bic_p, "better": "exponential" if bic_e < bic_p else "power"})
n_exp = sum(r["better"] == "exponential" for r in per_key)
log(f"per-key check: {len(per_key)} keys with gain >= 2 nats at 800; exponential better for {n_exp}, "
    f"power better for {len(per_key) - n_exp}")


# ---------------------------------------------------------------- reported, not used for the choice ----

def mean(values):
    return float(np.mean(values)) if values else float("nan")


savings = []
seen_vs_unseen = []
skill = {}
for run in runs:
    if run["regime"] == "spaced":
        continue
    by_key = {}
    for s in run["scores"]:
        by_key.setdefault(s["key"], {})[s["after_batches"]] = s
    plan_keys = {k["key"]: k for k in run["plan"]["keys"]}
    for name, sc in by_key.items():
        k = plan_keys[name]
        if 4800 in sc and 4801 in sc and (k["role"] == "unseen" or (k["role"] == "pulsed" and k.get("k") == 0
                                                                     and k["dose"] in (16, 32))):
            savings.append({"run": run["name"], "key": name, "role": k["role"], "dose": k["dose"],
                            "jump": sc[4801]["delta"] - sc[4800]["delta"]})
        if k["role"] in ("seen_only", "unseen"):
            seen_vs_unseen.append({"run": run["name"], "role": k["role"], "dose": k["dose"],
                                   "gain_800": sc[800]["delta"] - sc[0]["delta"],
                                   "gain_4800": sc[4800]["delta"] - sc[0]["delta"]})
        if k["role"] == "pulsed":
            skill.setdefault(run["lr"], {}).setdefault(4800, []).append(math.exp(sc[4800]["verb_logp"]))
            skill[run["lr"]].setdefault(0, []).append(math.exp(sc[0]["verb_logp"]))
log("savings (jump in gain at batch 4801): "
    f"decayed dose-16/32 keys {mean([s['jump'] for s in savings if s['role'] == 'pulsed']):.2f} nats, "
    f"unseen keys {mean([s['jump'] for s in savings if s['role'] == 'unseen']):.2f} nats")
log("seen-only vs unseen, gain at 800: "
    f"seen-only {mean([s['gain_800'] for s in seen_vs_unseen if s['role'] == 'seen_only']):.2f}, "
    f"unseen {mean([s['gain_800'] for s in seen_vs_unseen if s['role'] == 'unseen']):.2f} nats")
for lr in sorted(skill):
    log(f"routing on trained keys' screens, lr {lr:g}: P(open_vault) mean {mean(skill[lr][0]):.3f} at 0, "
        f"{mean(skill[lr][4800]):.3f} at 4800")
if frozen:
    p = frozen["params"]
    log(f"lambda_same / lambda_cross (frozen law): {p['l_same'] / p['l_cross']:.3g}")


# ---------------------------------------------------------------- write ----

def plain(d):
    return {f"{law}{'+floor' if floor else ''}": v for (law, floor), v in d.items()}


report = {
    "excluded_by_routing": excluded,
    "fits": {k: {"params": v["params"], "neg_loglik": v["neg_loglik"]} for k, v in plain(fits).items()},
    "null_b": {"params": null_b["params"], "neg_loglik": null_b["neg_loglik"]},
    "null_a_sigma": sigma_a,
    "scores": {k: {kk: vv for kk, vv in v.items() if kk != "per_key_test2"} for k, v in plain(scores).items()},
    "null_scores": nulls,
    "floor_kept": chosen_variant,
    "kept": kept, "ranks": ranks,
    "winner": None if not winner else f"{winner}{'+floor' if chosen_variant[winner] else ''}",
    "per_key_check": per_key,
    "test1_keys": [f"{k['run']}/{k['key']}" for k in test1["keys"]],
    "savings": savings, "seen_vs_unseen": seen_vs_unseen,
}
json.dump(report, open(os.path.join(OUT, "phase1_analysis.json"), "w"), indent=1)
if frozen:
    json.dump({"law": winner, "floor": chosen_variant[winner], "params": frozen["params"], "x": frozen["x"],
               "fitted_on": "all pulsed keys of the 18 core runs, checkpoints 400-4800"},
              open(os.path.join(OUT, "phase1_law.json"), "w"), indent=1)
open(os.path.join(OUT, "phase1_analysis.log"), "w").write("\n".join(log_lines) + "\n")
print("done")
