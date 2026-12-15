"""Diagnostic: are the team's C3 draws for T10 K1 drawn from the same eligible-session pools as mine?
Usage: python -I c3_diag.py DATA_DIR PAIRS EARNINGS TEAM_T10_DIR OUT_JSON (same args as t10_ho.py)"""
import sys, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho.py")).read().split("res = {}")[0]
exec(compile(src, "t10_ho_head", "exec"))
import numpy as np, pandas as pd
tt = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "trades.parquet")).sort_values("row").reset_index(drop=True)
c3t = pd.read_parquet(os.path.join(team_dir, "exits", "T10-mix-X2_a10b10-K1", "c3_trades.parquet"))
res = {"rows_checked": 0, "team_values_not_in_my_pool_outcomes": 0, "team_values_total": 0, "pool_size_diff_rows": []}
for row in range(len(tt)):
    n, i = tt.ticker.iat[row], int(tt.i.iat[row])
    cand = pool.get((n, q_of(i)), [])
    outs = run_trades([(n, p) for p in cand], "K1")
    mine = np.round(outs.R.to_numpy(), 10)
    team = np.round(c3t.loc[c3t.trade_row == row, "R"].to_numpy(), 10)
    miss = int(sum(1 for v in team if not np.any(np.abs(mine - v) < 1e-9)))
    res["rows_checked"] += 1; res["team_values_total"] += len(team); res["team_values_not_in_my_pool_outcomes"] += miss
    if miss:
        res["pool_size_diff_rows"].append([n, i, len(cand), miss])
json.dump(res, open(out_json, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:3000])
