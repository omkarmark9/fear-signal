"""C2 random-exit placebo spread on HOLDOUT for T10-mix-X2_a10b10-K1 (stock legs only; no HOLDOUT trade has a fund
leg): 200 permutations of the hold vector per seed, mid-rank percentile of G_own, seeds 20261215 and 1..20.
Usage: same args as t10_ho.py (OUT_JSON last)"""
import sys, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho.py")).read().split("res = {}")[0]
exec(compile(src, "t10_ho_head", "exec"))
import numpy as np, pandas as pd
T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho_trades_K1.csv"))
hv = T.h_S.to_numpy().astype(int); wS = T.wS.to_numpy(); tk = T.ticker.to_numpy(); ii = T.i.to_numpy()
G0 = np.log1p(T.R).sum() / hv.sum()
Cm = np.array([[BAR[tk[j]][min(ii[j] + h, WEND), 3] / BAR[tk[j]][ii[j], 3] for h in range(0, 11)] for j in range(len(T))])
res = {}
for sd in [20261215] + list(range(1, 21)):
    rng = np.random.default_rng(sd); dr = []
    for _ in range(200):
        pi = rng.permutation(len(T))
        rr = wS * (Cm[np.arange(len(T)), hv[pi]] * (1 - k) / (1 + k) - 1)
        dr.append(np.log1p(rr).sum() / hv.sum())
    dr = np.array(dr)
    res[sd] = float((np.sum(dr < G0) + 0.5 * np.sum(dr == G0)) / 200)
v = np.array([res[s] for s in range(1, 21)])
out = {"G_own": float(G0), "pct_seed_20261215": res[20261215], "pct_20_seeds_min": float(v.min()), "pct_20_seeds_median": float(np.median(v)),
       "pct_20_seeds_max": float(v.max()), "share_ge_0_90": float(np.mean(v >= 0.9))}
json.dump(out, open(sys.argv[5], "w"), indent=1); print(json.dumps(out, indent=1))
