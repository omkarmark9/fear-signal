"""Independent checker, items (1) drag identity and (2) hold-stock / hold-fund benchmarks on DEV.
Own code; does not import the team's engine. Usage:
python -I drag_bench.py PANEL PAIRS OUT_JSON
"""
import sys, json
import numpy as np, pandas as pd

panel_path, pairs_path, out_path = sys.argv[1:4]
P = pd.read_parquet(panel_path)
P["date"] = pd.to_datetime(P["date"])
ndup = int(P.duplicated(["date", "ticker"]).sum())
P = P.drop_duplicates(["date", "ticker"], keep="last")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
adj = P.pivot(index="date", columns="ticker", values="adj_close").sort_index()
cal = adj.index
pairs = pd.read_csv(pairs_path)
out = {"duplicates_dropped": ndup, "dev_sessions": int(len(cal))}


def fund_start(row):
    s = pd.Timestamp(row["first_trade_date"])
    if isinstance(row.get("prior_leverage"), (int, float)) and np.isfinite(row.get("prior_leverage", np.nan)):
        lc = str(row["leverage_change_date"]).split(" ")[0]
        s = max(s, pd.Timestamp(lc))
    return s


def daily(stock, fund, start):
    S = adj[stock]; F = adj[fund]
    rs = S / S.shift(1) - 1.0
    rf = F / F.shift(1) - 1.0
    prev_date = pd.Series(cal, index=cal).shift(1)
    ok = rs.notna() & rf.notna() & (prev_date >= start)
    bad = ok & ((rf - 2 * rs).abs() > 0.25)
    return rs, rf, ok, bad


# (1) drag identity per fund (all long +2x funds with DEV data) and named pairs
rows = []
for _, r in pairs[(pairs.direction == "long") & (pairs.leverage == 2.0)].iterrows():
    f, u = r["ticker"], r["underlying"]
    if f not in adj.columns or u not in adj.columns:
        continue
    st = fund_start(r)
    rs, rf, ok, bad = daily(u, f, st)
    g = ok & ~bad
    n = int(g.sum())
    if n < 20:
        continue
    ls = np.log1p(rs[g]); lf = np.log1p(rf[g])
    d = lf - 2 * ls; x = ls ** 2
    X = np.column_stack([np.ones(n), x.values])
    b, *_ = np.linalg.lstsq(X, d.values, rcond=None)
    # same-day slope of fund simple return on stock simple return
    Xs = np.column_stack([np.ones(n), rs[g].values])
    bs, *_ = np.linalg.lstsq(Xs, rf[g].values, rcond=None)
    resid = rf[g].values - Xs @ bs
    actual = lf.mean() * 252
    pred_nc = (2 * ls.mean() - x.mean()) * 252
    rows.append(dict(fund=f, underlying=u, sessions=n, bad_bars=int(bad.sum()),
                     first=str(g[g].index[0].date()), last=str(g[g].index[-1].date()),
                     actual=actual, pred_no_cost=pred_nc, pred_syn_cost=pred_nc - 0.118,
                     implied_carry=pred_nc - actual,
                     ts_slope_drag_on_r2=b[1], ts_intercept_annual=b[0] * 252,
                     sameday_slope=bs[1], resid_sd_bp=resid.std(ddof=1) * 1e4))
I = pd.DataFrame(rows)
I.to_csv(out_path.replace(".json", "_identity.csv"), index=False)
# cross-sectional regression as in PREREG section 8
xs = np.column_stack([np.ones(len(I)), I.pred_syn_cost.values])
bx, *_ = np.linalg.lstsq(xs, I.actual.values, rcond=None)
yhat = xs @ bx
r2 = 1 - ((I.actual - yhat) ** 2).sum() / ((I.actual - I.actual.mean()) ** 2).sum()
out["cross_section"] = dict(n_funds=int(len(I)), slope=float(bx[1]), intercept=float(bx[0]), r2=float(r2),
                            median_implied_carry=float(I.implied_carry.median()),
                            median_sameday_slope=float(I.sameday_slope.median()),
                            median_resid_sd_bp=float(I.resid_sd_bp.median()))
named = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX", "ALAB": "LABX", "CRDO": "CRDU", "CBRS": "CBRX", "ANT": "ANUU"}
out["named_identity"] = {}
for u, f in named.items():
    sel = I[I.fund == f]
    if len(sel):
        out["named_identity"][f] = sel.iloc[0].to_dict()
    else:
        out["named_identity"][f] = "no DEV fund data" + ("" if u in adj.columns else "; no DEV stock data")
# pooled named-pair 21-session block regression: sum d on sum r^2
blk = []
for u, f in [("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX")]:
    r = pairs[pairs.ticker == f].iloc[0]
    rs, rf, ok, bad = daily(u, f, fund_start(r))
    g = ok & ~bad
    ls = np.log1p(rs[g]); lf = np.log1p(rf[g])
    d = (lf - 2 * ls).values; x = (ls ** 2).values
    for k in range(0, len(d) - 20, 21):
        blk.append((f, d[k:k + 21].sum(), x[k:k + 21].sum()))
B = pd.DataFrame(blk, columns=["fund", "d", "x"])
Xb = np.column_stack([np.ones(len(B)), B.x.values])
bb, *_ = np.linalg.lstsq(Xb, B.d.values, rcond=None)
out["named_block21_pooled"] = dict(blocks=int(len(B)), slope_on_rv=float(bb[1]),
                                   intercept_per_block=float(bb[0]), intercept_annual=float(bb[0] * 252 / 21))

# (2) hold-stock vs hold-fund on the T pool window (2023-04-05 .. 2025-06-30)
bench = {}
t0 = pd.Timestamp("2023-04-05")
for u, f in [("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX"), ("CRDO", "CRDU"), ("ALAB", "LABX")]:
    if u not in adj.columns:
        bench[u] = "no stock data"; continue
    S = adj[u]
    rs = S / S.shift(1) - 1.0
    win = (cal >= t0)  # run opens at the close before the first block (PREREG 2), so 2023-04-05 is earned
    rs_w = rs[win]
    valid = rs_w.notna()
    n = int(valid.sum())
    ls = np.log1p(rs_w[valid])
    stock_ann = ls.sum() * 252 / n
    if f in adj.columns:
        r = pairs[pairs.ticker == f].iloc[0]
        _, rf, ok, bad = daily(u, f, fund_start(r))
        use_act = (ok & ~bad)[win][valid]
        rf_w = rf[win][valid]
    else:
        use_act = pd.Series(False, index=rs_w[valid].index)
        rf_w = pd.Series(np.nan, index=rs_w[valid].index)
    syn = 2 * rs_w[valid] - 0.118 / 252
    rfund = np.where(use_act, rf_w, syn)
    fund_ann = np.log1p(np.maximum(rfund, -1 + 1e-12)).sum() * 252 / n
    bench[u] = dict(fund=f, sessions=n, first=str(rs_w[valid].index[0].date()), last=str(rs_w[valid].index[-1].date()),
                    hold_stock_ann=float(stock_ann), hold_fund_ann=float(fund_ann),
                    share_fund_synthetic=float(1 - use_act.mean()),
                    hold_stock_ann_net_rt=float(stock_ann + (np.log(1 - .0005) + np.log(1 / (1 + .0005))) * 252 / n),
                    hold_fund_ann_net_rt=float(fund_ann + (np.log(1 - .001) + np.log(1 / (1 + .001))) * 252 / n))
out["bench_T_pool"] = bench
json.dump(out, open(out_path, "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:6000])
