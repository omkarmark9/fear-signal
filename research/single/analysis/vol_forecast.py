"""Panel regression forecast of realized vol in sessions 18-60 from vol in sessions 2-17 and its last 5 sessions
(log-log, primary + secondary IPOs), applied to ANT's state (state only). python -I vol_forecast.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np, pandas as pd, statsmodels.api as sm
import common as C
px = C.load_prices(); cal = C.sessions(px)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv"); ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
lr = np.log(px.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)).diff()
vix = C.vix_series(px).reindex(cal)
rows = []
for r in ipos[ipos.tier.isin(("primary", "secondary"))].itertuples():
    tk = r.ticker
    if tk not in lr.columns or tk == "ANT": continue
    s = lr[tk].dropna().index; s = s[s >= r.first_trade_date]
    if len(s) < 60: continue
    def rv(a, b):
        x = lr[tk].reindex(s[a - 1:b]).dropna(); return float(np.sqrt((x ** 2).mean() * 252))
    rows.append({"tk": tk, "rv_2_17": rv(2, 17), "rv_13_17": rv(13, 17), "rv_8_17": rv(8, 17), "rv_18_60": rv(18, 60),
                 "vix17": float(vix.loc[s[16]]), "vix_18_60": float(vix.reindex(s[17:60]).mean())})
D = pd.DataFrame(rows)
y = np.log(D.rv_18_60)
X = sm.add_constant(np.column_stack([np.log(D.rv_2_17), np.log(D.rv_13_17), np.log(D.vix17)]))
f = sm.OLS(y, X).fit()
ant = {"rv_2_17": 1.013, "rv_13_17": 0.384, "vix17": 24.0}
x0 = np.array([1.0, np.log(ant["rv_2_17"]), np.log(ant["rv_13_17"]), np.log(ant["vix17"])])
pr = f.get_prediction(x0[None, :]).summary_frame(alpha=0.2)
out = {"n": int(len(D)), "params": f.params.tolist(), "t": f.tvalues.tolist(), "r2": float(f.rsquared),
       "resid_sd_log": float(np.sqrt(f.scale)),
       "ant_pred_rv_18_60": float(np.exp(pr["mean"].iloc[0] + f.scale / 2)),
       "ant_pred_median": float(np.exp(pr["mean"].iloc[0])),
       "ant_pred_80pct_obs": [float(np.exp(pr["obs_ci_lower"].iloc[0])), float(np.exp(pr["obs_ci_upper"].iloc[0]))],
       "ant_state_used": ant}
C.save("vol_forecast", out)
print(out)
