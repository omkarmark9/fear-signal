"""P10 companion: does the overnight-minus-intraday gap shrink with IPO size? (cross-section of names,
primary + secondary tiers, sessions 2-60). python -I p10_size.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np, pandas as pd, statsmodels.api as sm
import common as C
px = C.load_prices(); cal = C.sessions(px)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv"); ipos = ipos[ipos.ticker != "ANT"].copy()
ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
W = {f: px.pivot(index="date", columns="ticker", values=f).reindex(cal) for f in ("adj_close", "close", "open")}
rows = []
for r in ipos[ipos.tier.isin(("primary", "secondary"))].itertuples():
    tk = r.ticker
    if tk not in W["close"].columns: continue
    s = W["adj_close"][tk].dropna().index; s = s[s >= r.first_trade_date][1:60]
    s = s[(s >= C.SPAN0) & (s <= C.SPAN1)]
    if len(s) < 20: continue
    f = W["adj_close"][tk] / W["close"][tk]
    ovn = np.log(W["open"][tk] * f / W["adj_close"][tk].shift(1)).reindex(s)
    intr = np.log(W["close"][tk] / W["open"][tk]).reindex(s)
    rows.append({"tk": tk, "tier": r.tier, "proceeds": float(r.gross_proceeds_base_usd), "diff": float((ovn - intr).mean()),
                 "ovn": float(ovn.mean()), "intr": float(intr.mean()), "n": int(len(s))})
D = pd.DataFrame(rows).dropna()
D["lp"] = np.log(D.proceeds / 1e9)
out = {}
for y in ("diff", "ovn"):
    f = sm.OLS(D[y], sm.add_constant(D["lp"])).fit(cov_type="HC1")
    out[y] = {"n": int(len(D)), "a": float(f.params.iloc[0]), "b_per_log_bn": float(f.params.iloc[1]), "t_b": float(f.tvalues.iloc[1]),
              "fit_at_ANT_93.5bn": float(f.params.iloc[0] + f.params.iloc[1] * np.log(93.54)),
              "max_proceeds_bn": float(D.proceeds.max() / 1e9)}
big = D[D.proceeds >= D.proceeds.quantile(0.75)]
out["top_quartile_size"] = {"n": int(len(big)), "min_bn": float(big.proceeds.min() / 1e9), "mean_diff": float(big["diff"].mean()),
                            "frac_pos": float((big["diff"] > 0).mean()), "mean_ovn": float(big["ovn"].mean()),
                            "names": big.sort_values("proceeds", ascending=False).tk.tolist()[:12]}
C.save("P10_size", out)
print(out)
print(D.sort_values("proceeds", ascending=False).head(10)[["tk", "proceeds", "diff", "ovn", "intr"]].round(5).to_string())
