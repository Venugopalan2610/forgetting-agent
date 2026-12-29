# The two secondary Phase 2 forecasts of Amendment 9 (Gemini review 5), fitted on
# Phase 1 data only and committed before Phase 2 night 1:
#  (i)  L4 + floor refitted on the pulsed keys of the core runs at 5e-5 and 2e-4
#       only (no 8e-4), checkpoints 400-4800, all three seeds -> phase1_law_no8e4.json
#  (ii) a transient dip on top of (i), exploratory:
#         m_eff(t) = m(t) * exp(-D(t)),
#         D(t) = sum over batches d <= t of gamma * s * (k_cross,d + k_same,d)
#                * exp(-mu * s * (N_free(t) - N_free(d))),
#       with (i)'s parameters fixed and only gamma >= 0 and mu > 0 fitted, on the
#       same keys and checkpoints -> phase1_transient.json
# s = (lr / 2e-4)^kappa, N_free = cumulative code-free share of batches, as in fit_laws.py.
#
#   python fit_secondary.py <folder with runs/> <out folder>
#
# The data, the laws, the likelihood and the fitter are fit_laws.py's own: this
# script runs fit_laws.py's source up to its fitting loop (the same file, at the
# commit that froze the primary law), so nothing is re-implemented.

import json
import math
import os

import numpy as np
from scipy.optimize import minimize

source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_laws.py")).read()
stop = source.index("np.seterr(over=")
namespace = {"__name__": "fit_laws_part", "__file__": "fit_laws.py"}
exec(compile(source[:stop], "fit_laws.py", "exec"), namespace)
np.seterr(over="ignore", under="ignore", invalid="ignore")
log = namespace["log"]
OUT = namespace["OUT"]

# ---- (i) L4 + floor without 8e-4
keep = [k for k in namespace["core"] if k["lr"] in (5e-5, 2e-4)]
data = namespace["pack"](keep, namespace["fit_checkpoints"])
log(f"(i) {len(keep)} pulsed keys at 5e-5 and 2e-4 (of {len(namespace['core'])})")
law = namespace["fit"]("L4", True, data)
log("(i) L4 + floor, no 8e-4: -loglik {:.1f}  ".format(law["neg_loglik"])
    + ", ".join(f"{k}={v:.5g}" for k, v in law["params"].items()))
json.dump({"law": "L4", "floor": True, "params": law["params"], "x": law["x"],
           "fitted_on": "pulsed keys of the core runs at 5e-5 and 2e-4, all three seeds, checkpoints 400-4800"},
          open(os.path.join(OUT, "phase1_law_no8e4.json"), "w"), indent=1)

# ---- (ii) transient dip
p = law["params"]
base_pred = namespace["predict"]("L4", p, data)          # (grid, keys, checkpoints)
s = data["eta"] ** p["kappa"]
n_keys, n_chk = data["obs"].shape
events = []                                              # per key: (batch, competing rows, N_free at batch)
for k in keep:
    free, cross, same = k["cum"]
    rows = np.diff(cross + same, prepend=0.0)
    where = np.nonzero(rows > 0)[0]
    events.append((where, rows[where], free[where]))
e_max = max(len(w) for w, _, _ in events)
ev_rows = np.zeros((n_keys, e_max))
ev_free = np.zeros((n_keys, e_max))
ev_batch = np.full((n_keys, e_max), 10 ** 9)
for i, (w, r, f) in enumerate(events):
    ev_rows[i, :len(w)] = r
    ev_free[i, :len(w)] = f
    ev_batch[i, :len(w)] = w
chk_free = data["chk_cum"][0]                            # (keys, checkpoints)
before = (ev_batch[:, None, :] <= data["chk_batch"][:, :, None]).astype(float)   # (keys, T, E)
gap = np.maximum(chk_free[:, :, None] - ev_free[:, None, :], 0)


def dip(log_gamma, log_mu):
    g, m = math.exp(log_gamma), math.exp(log_mu)
    terms = ev_rows[:, None, :] * np.exp(-m * s[:, None, None] * gap) * before
    return g * s[:, None] * terms.sum(axis=2)


def objective(x):
    try:
        pred = base_pred * np.exp(-dip(x[0], x[1]))[None]
        value = -np.sum(namespace["key_loglik"]("L4", p, data, pred=pred))
    except (FloatingPointError, OverflowError, ValueError):
        return 1e12
    return value if np.isfinite(value) else 1e12


best = None
for x0 in ([math.log(0.01), math.log(0.01)], [math.log(0.1), math.log(0.1)], [math.log(1.0), math.log(0.001)],
           [math.log(0.001), math.log(1.0)]):
    r = minimize(objective, x0, method="Nelder-Mead", options={"maxfev": 4000, "xatol": 1e-6, "fatol": 1e-6})
    r = minimize(objective, r.x, method="Powell", options={"maxfev": 4000, "xtol": 1e-6})
    if best is None or r.fun < best.fun:
        best = r
no_dip = -np.sum(namespace["key_loglik"]("L4", p, data, pred=base_pred))
out = {"gamma_dip": math.exp(best.x[0]), "mu_rec": math.exp(best.x[1]), "neg_loglik": float(best.fun),
       "neg_loglik_without_dip": float(no_dip), "base_law": "phase1_law_no8e4.json",
       "fitted_on": "the same keys and checkpoints as (i); (i)'s parameters fixed"}
log(f"(ii) transient dip: gamma {out['gamma_dip']:.4g}, mu {out['mu_rec']:.4g}; "
    f"-loglik {out['neg_loglik']:.1f} (without the dip {no_dip:.1f})")
json.dump(out, open(os.path.join(OUT, "phase1_transient.json"), "w"), indent=1)
open(os.path.join(OUT, "fit_secondary.log"), "w").write("\n".join(namespace["log_lines"]) + "\n")
print("done")
