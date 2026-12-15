"""Diagnostic for one trade's C3 pool (NOW 991). Usage: same args as t10_ho.py"""
import sys, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho.py")).read().split("res = {}")[0]
exec(compile(src, "t10_ho_head", "exec"))
import numpy as np, pandas as pd
tt = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "trades.parquet")).sort_values("row").reset_index(drop=True)
c3t = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "c3_trades.parquet"))
for tk, ii in (("NOW", 991), ("RKLB", 928)):
    row = int(tt[(tt.ticker == tk) & (tt.i == ii)].row.iat[0])
    q = q_of(ii)
    allq = [i for i in range(HO0, WEND + 1) if q_of(i) == q]
    d = dvm[tk].to_numpy(); Cn = BAR[tk][:, 3]
    outs = run_trades([(tk, p) for p in allq if p < WEND], "K1")
    outs["dv20"] = [d[p] for p in outs.i]; outs["earn"] = [is_earn(tk, p) for p in outs.i]
    team = c3t.loc[c3t.trade_row == row, ["R", "h"]]
    outs["in_team"] = [bool(np.any(np.abs(team.R.to_numpy() - r) < 1e-9)) for r in outs.R]
    print(tk, ii, cal[ii].date(), q, "row", row)
    print(outs[["i", "e", "R", "h", "dv20", "earn", "in_team"]].assign(date=[cal[p].date() for p in outs.i]).to_string())
    mine = outs.R.to_numpy()
    print("team values not matched:", [round(v, 5) for v in team.R if not np.any(np.abs(mine - v) < 1e-9)])
