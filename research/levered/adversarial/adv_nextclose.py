"""Adversarial review: next-close execution for M03 and M03-X7dd25-K1 (every decision and re-entry executed one close
later at the previous close's target; PREREG section 12 sensitivity, NOT RUN by the team). DEV only.
Usage: python -I adv_nextclose.py CODE DATA PAIRS FEAR OUT_JSON"""
import sys, json
code, data, pairs, fear, outp = sys.argv[1:6]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
import ml_x7 as X
c = U.setup(data, pairs, fear)
T, D = X.load_targets(c, "M03")
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
T1 = np.full_like(T, np.nan); T1[1:] = T[:-1]
D1 = np.zeros_like(D); D1[1:] = D[:-1]
M1 = np.zeros_like(c.monthly); M1[1:] = c.monthly[:-1]
out = {}
for lab, (TT, DD, RR) in {"as_run": (T, D, c.monthly), "next_close": (T1, D1, M1)}.items():
    b = U.run_policy(c, TT, DD, 0.1)
    x = U.run_policy(c, TT, DD, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=RR)
    for nm, d in (("base", b), ("x7dd25K1", x)):
        s = E.path_summary(d, st, c.blp, c.regime)
        out[f"{lab}_{nm}"] = {"excess": round(s["excess_annual"], 4), "t": round(s["excess_t"], 3),
                              "calm": round(s["excess_annual_calm"], 4), "volatile": round(s["excess_annual_volatile"], 4)}
    ex = E.path_summary(x, b, c.blp, c.regime)
    out[f"{lab}_x7_minus_base"] = round(ex["excess_annual"], 4)
    for u in ("MU",):
        ps = E.path_summary(x[x["ticker"] == u], st[st["ticker"] == u], c.blp)
        out[f"{lab}_MU_x7"] = [round(ps["excess_annual"], 4), round(ps["excess_t"], 2)]
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out, indent=1))
