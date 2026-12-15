"""Independent checker: HOLDOUT block metrics of T10-mix-X2_a10b10-K1 from my own trades (t10_ho_trades_K1.csv /
_X0.csv): block sums of log(1+R) over full HOLDOUT blocks (21 sessions from 2025-07-01, index 875), by exit session and
by entry session; annualized Sharpe of expm1(block sums) with the Lo (2002) SE; max drawdown of the block-sum path;
trades per year; paired K1 - X0 log difference per episode. Also per-name M03-X7 synthetic-share definitions.
Usage: python -I t10_blocks.py CHECKER_DIR TEAM_TRADES_PARQUET M03X7_DAILY OUT_JSON"""
import sys, os, json, math
import numpy as np, pandas as pd
cdir, team_tr, m03x7, out_json = sys.argv[1:5]
HO0, NB = 875, 16
K1 = pd.read_csv(os.path.join(cdir, "t10_ho_trades_K1.csv")); X0 = pd.read_csv(os.path.join(cdir, "t10_ho_trades_X0.csv"))
out = {}
K1["exit_i"] = K1.i + K1.h_S
tt = pd.read_parquet(team_tr)
for key, col in (("by_exit", "exit_i"), ("by_entry", "i")):
    b = (K1[col] - HO0) // 21
    bs = np.log1p(K1.R).groupby(b).sum().reindex(range(NB)).fillna(0.0).to_numpy()
    r = np.expm1(bs); sr = r.mean() / r.std(ddof=1)
    lv = np.cumsum(bs); pk = np.maximum.accumulate(np.r_[0.0, lv])[1:]
    out[key] = dict(sharpe_annual=float(sr * math.sqrt(12)), lo_se=float(math.sqrt((1 + sr * sr / 2) / NB) * math.sqrt(12)),
                    max_dd=float(np.min(np.exp(lv - pk) - 1)), trades_in_full_blocks=int((b < NB).sum()))
    m = tt.merge(K1[["ticker", "i"]].assign(bb=b.to_numpy()), on=["ticker", "i"])
    out[key]["agrees_with_team_block_col"] = int((m.block.to_numpy() == m.bb.to_numpy()).sum())
out["trades"] = len(K1)
out["trades_per_year_over_16_full_blocks"] = len(K1) / (NB * 21 / 252)
out["trades_per_year_over_356_sessions"] = len(K1) / (356 / 252)
m = K1.merge(X0[["ticker", "i", "R"]].rename(columns={"R": "R0"}), on=["ticker", "i"])
x = np.log1p(m.R) - np.log1p(m.R0)
s = x.groupby(m.ep).mean()
out["vs_X0_paired_mean_log_per_episode"] = float(s.mean()); out["vs_X0_paired_t"] = float(s.mean() / s.std(ddof=1) * math.sqrt(len(s)))
out["vs_X0_paired_mean_log_per_trade"] = float(x.mean())
d = pd.read_parquet(m03x7)
for u in ("MU", "NVDA", "TSM"):
    g = d[(d.ticker == u) & (d.i // 21 >= 26) & (d.i // 21 <= 40)]
    out[f"{u}_fund_synth_share_all_sessions"] = float(g.fund_synth.mean())
    out[f"{u}_fund_synth_share_of_fund_held_sessions"] = float(g.loc[g.e_held > 1, "fund_synth"].mean()) if (g.e_held > 1).any() else None
    out[f"{u}_share_sessions_fund_held"] = float((g.e_held > 1).mean())
    out[f"{u}_turnover_per_year_full_blocks"] = float(g.turnover.sum() / (len(g) / 252))
json.dump(out, open(out_json, "w"), indent=1); print(json.dumps(out, indent=1))
