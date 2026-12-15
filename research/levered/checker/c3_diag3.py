"""Diagnostic: per-row comparison of my seed-20261215 C3 draws with the team's (T10 K1), in the team's row order.
Usage: same args as t10_ho.py"""
import sys, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho.py")).read().split("res = {}")[0]
exec(compile(src, "t10_ho_head", "exec"))
import numpy as np, pandas as pd
tt = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "trades.parquet")).sort_values("row").reset_index(drop=True)
c3t = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "c3_trades.parquet"))
tr = list(zip(tt.ticker, tt.i.astype(int)))
rows = c3_draw(tr, 20261215)
c3 = run_trades([(n, p) for _, n, p in rows], "K1"); c3["trade_row"] = [x[0] for x in rows]
first_bad = None; nmatch = 0
for r in range(len(tt)):
    a = np.sort(c3.loc[c3.trade_row == r, "R"].to_numpy()); b = np.sort(c3t.loc[c3t.trade_row == r, "R"].to_numpy())
    ok = len(a) == len(b) and np.allclose(a, b, atol=1e-12)
    nmatch += ok
    if not ok and first_bad is None:
        first_bad = r
print("rows matching exactly:", nmatch, "of", len(tt), "first mismatch row", first_bad, tt.loc[first_bad, ["ticker", "i"]].tolist() if first_bad is not None else None)
# pool sizes for the first mismatching row
if first_bad is not None:
    n, i = tr[first_bad]; print("pool size", len(pool.get((n, q_of(i)), [])), "quarter", q_of(i))
    print("team R:", np.round(np.sort(c3t.loc[c3t.trade_row == first_bad, "R"].to_numpy()), 5))
    print("mine R:", np.round(np.sort(c3.loc[c3.trade_row == first_bad, "R"].to_numpy()), 5))
mlog_m = np.log1p(c3.R).groupby(c3.trade_row).mean(); mlog_t = np.log1p(c3t.R).groupby(c3t.trade_row).mean()
lg = np.log1p(tt.R.to_numpy())
for nm, ml in (("mine", mlog_m), ("team_c3_file", mlog_t)):
    x = lg - ml.reindex(range(len(tt))).to_numpy()
    s = pd.Series(x).groupby(tt.episode.to_numpy()).mean()
    print(nm, "main mean", s.mean(), "t", s.mean() / s.std(ddof=1) * np.sqrt(len(s)))
print("C3 G_own from team c3 file", np.log1p(c3t.R).sum() / c3t.h.sum(), "mine", np.log1p(c3.R).sum() / c3.h.sum())
fl = c3[c3.wF > 0]
act = sum(1 for n, p in zip(fl.ticker, fl.i) if fund_ok(prim.get(n), p))
print("C3 entries with a fund leg:", len(fl), "of", len(c3), "; actual-fund legs:", act, "; synthetic:", len(fl) - act, "; e range", float(c3.e.min()), float(c3.e.max()))
# sizing contrast: C3 entries are sized at their own session (PREREG 7.5); how much of 'signal adds' is size?
print("mean e: trades", float(tt.e.mean()), "C3 entries", float(c3.e.mean()), "; C3 mean e per trade row (median)", float(c3.groupby("trade_row").e.mean().median()))
# same-size variant: each C3 entry's stock-leg X2 K1 return scaled by its trade's own e (all trades have e <= 1)
c3["e_trade"] = tt.e.to_numpy()[c3.trade_row.to_numpy()]
c3["R_same"] = c3.e_trade * c3.R_S
ml_same = np.log1p(c3.R_same).groupby(c3.trade_row).mean()
x = lg - ml_same.reindex(range(len(tt))).to_numpy()
s = pd.Series(x).groupby(tt.episode.to_numpy()).mean()
from scipy import stats as _st
tt_ = s.mean() / s.std(ddof=1) * np.sqrt(len(s))
print("same-size C3 (trade's own e, stock leg): main mean", float(s.mean()), "t", float(tt_), "p", float(_st.t.sf(tt_, len(s) - 1)),
      "C3 G_own", float(np.log1p(c3.R_same).sum() / c3.h_S.sum()))
