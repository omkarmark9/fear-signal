"""Adversarial review: is M03-X7dd25-K1's DEV result an artifact of the monthly re-entry calendar's phase (re-entry at
the 2025-04-08 close) or of the 25% threshold? Re-runs only the X7 overlay on the frozen M03 targets (no refit):
re-entry calendar shifted by s sessions, weekly re-entry, and dd 0.20/0.30. DEV only.
Usage: python -I adv_x7phase.py CODE DATA PAIRS FEAR OUT_JSON"""
import sys, json, time
code, data, pairs, fear, outp = sys.argv[1:6]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
import ml_x7 as X
c = U.setup(data, pairs, fear)
T, D = X.load_targets(c, "M03")
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
base = U.run_policy(c, T, D, 0.1)
k = 252 / 21
def summ(x, lab):
    s = E.path_summary(x, st, c.blp, c.regime)
    ex = E.path_summary(x, base, c.blp, c.regime)
    return {"label": lab, "excess_vs_stock": round(s["excess_annual"], 4), "t": round(s["excess_t"], 3),
            "calm": round(s["excess_annual_calm"], 4), "volatile": round(s["excess_annual_volatile"], 4),
            "x7_minus_base": round(ex["excess_annual"], 4), "x7_minus_base_t": round(ex["excess_t"], 3),
            "share_out": round(float((x["state"] == "out").mean()), 4)}
res = [summ(base, "base")]
def shifted(s):
    m = np.zeros(c.n, bool)
    idx = np.flatnonzero(c.monthly) + s
    idx = idx[(idx >= c.i_open) & (idx < c.n)]
    m[idx] = True
    return m
t0 = time.time()
for lab, dd, re in [("monthly s=0 (as run)", 0.25, c.monthly)] + [(f"monthly s={s:+d}", 0.25, shifted(s)) for s in (-10, -5, -3, -1, 1, 3, 5, 10)] + \
        [("weekly re-entry", 0.25, c.weekly), ("dd20 monthly", 0.20, c.monthly), ("dd30 monthly", 0.30, c.monthly)]:
    x = U.run_policy(c, T, D, 0.1, breaker_dd=dd, breaker_cad="K1", reentry=re)
    r = summ(x, lab); r["secs"] = round(time.time() - t0, 1); res.append(r)
    print(r, flush=True)
    json.dump(res, open(outp, "w"), indent=1)
