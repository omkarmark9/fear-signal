"""IPO volatility decay (companion for the P-model): realized close-to-close vol in later age buckets relative to
sessions 2-17 (ANT's history so far), primary + secondary tiers. Also the overnight share of variance.
python -I vol_decay.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np, pandas as pd
import common as C
px = C.load_prices(); cal = C.sessions(px)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv"); ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
W = {f: px.pivot(index="date", columns="ticker", values=f).reindex(cal) for f in ("adj_close", "close", "open")}
lr = np.log(W["adj_close"]).diff()
f = W["adj_close"] / W["close"]
ovn = np.log(W["open"] * f / W["adj_close"].shift(1))
vix = C.vix_series(px).reindex(cal)
B = [(2, 17), (18, 40), (41, 60), (61, 80), (81, 120)]
rows = []
for r in ipos[ipos.tier.isin(("primary", "secondary"))].itertuples():
    tk = r.ticker
    if tk not in lr.columns or tk == "ANT": continue
    s = lr[tk].dropna().index; s = s[s >= r.first_trade_date]
    rec = {"tk": tk, "tier": r.tier}
    for lo, hi in B:
        ss = s[lo - 1:hi]
        x = lr[tk].reindex(ss).dropna()
        if len(x) >= (hi - lo + 1) * 0.8:
            rec[f"rv_{lo}_{hi}"] = float(np.sqrt((x ** 2).mean() * 252))
            o = ovn[tk].reindex(ss).dropna()
            rec[f"ovshare_{lo}_{hi}"] = float((o ** 2).sum() / (x ** 2).sum())
            rec[f"vix_{lo}_{hi}"] = float(vix.reindex(ss).mean())
    rows.append(rec)
D = pd.DataFrame(rows)
out = {"n": int(len(D))}
base = D["rv_2_17"]
for lo, hi in B[1:]:
    c = f"rv_{lo}_{hi}"
    ratio = (D[c] / base).dropna()
    lratio = np.log(ratio)
    out[c] = {"n": int(len(ratio)), "median_ratio": float(ratio.median()), "geo_mean_ratio": float(np.exp(lratio.mean())),
              "q25": float(ratio.quantile(0.25)), "q75": float(ratio.quantile(0.75)), "median_level": float(D[c].median())}
out["rv_2_17_median"] = float(base.median())
out["overnight_var_share_median"] = {f"{lo}-{hi}": float(D[f"ovshare_{lo}_{hi}"].median()) for lo, hi in B if f"ovshare_{lo}_{hi}" in D}
# ANT itself (state only, not for rule choice)
a = px[px.ticker == "ANT"] if "ANT" in px.ticker.unique() else None
C.save("vol_decay", out)
print(out)
