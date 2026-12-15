"""Adversarial review: PBO (CSCV, S=16) within the M03 family (base + 6 X7 combinations) and within M03 + the 9
re-entry-phase variants, on the same daily cross-name excess vs hold-stock series as select_finalists.py. DEV only.
Usage: python -I adv_pbo.py CODE DATA PAIRS FEAR RESDEV OUT_JSON"""
import sys, json
code, data, pairs, fear, resdev, outp = sys.argv[1:7]
sys.path.insert(0, code)
import numpy as np, pandas as pd
import engine as E
import ml_common as U
import ml_x7 as X
c = U.setup(data, pairs, fear)
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
sessM = np.concatenate([np.arange(s, e + 1) for s, e in c.blp.loc[c.blp["full"], ["s", "e"]].to_numpy()])
bS = st[st["i"].isin(sessM)][["i", "ticker", "lr"]]
def dex(d):
    d = d[d["i"].isin(sessM)][["i", "ticker", "lr"]]
    m = d.merge(bS, on=["i", "ticker"], suffixes=("", "_b"))
    return (m["lr"] - m["lr_b"]).groupby(m["i"]).mean().reindex(sessM).to_numpy()
cols = ["M03"] + [f"M03-X7dd{d}-{k}" for d in (15, 25) for k in ("K1", "K2", "K3")]
mats = [dex(pd.read_parquet(f"{resdev}/M03/daily_returns.parquet"))] + \
       [dex(pd.read_parquet(f"{resdev}/exits_ml/x7/{cid}/daily_returns.parquet")) for cid in cols[1:]]
M = np.nan_to_num(np.column_stack(mats))
out = {"M03_family_7cols": E.pbo_cscv(M, S=16), "cols": cols,
       "is_full_sample_best": cols[int(np.argmax(M.mean(0) / M.std(0)))]}
T, D = X.load_targets(c, "M03")
def shifted(s):
    m = np.zeros(c.n, bool); idx = np.flatnonzero(c.monthly) + s; idx = idx[(idx >= c.i_open) & (idx < c.n)]; m[idx] = True; return m
extra = []
for s in (-10, -5, -3, -1, 1, 3, 5, 10):
    extra.append(dex(U.run_policy(c, T, D, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=shifted(s))))
M2 = np.nan_to_num(np.column_stack(mats + extra))
out["M03_family_plus_8_phase_shifts_15cols"] = E.pbo_cscv(M2, S=16)
for kk in list(out):
    if isinstance(out[kk], dict):
        out[kk].pop("logits", None)
json.dump(out, open(outp, "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
