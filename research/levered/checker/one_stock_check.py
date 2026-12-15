"""Independent checker, part 2 item (4): the one-stock pick (PREREG 13) on DEV, end to end from the finalist's per-name
daily series (results/dev/exits_ml/x7/M03-X7dd25-K1/daily_returns.parquet; the model itself is not re-run) and my own
hold-stock / hold-fund benchmarks from raw adjusted closes. DEV blocks: 21 sessions anchored at 2022-01-03; M pool
full blocks 26..40; runs open at the close before block 26 (entry cost folded into the first session) and sell at the
last DEV close (exit cost in the partial block 41). Kelly: f_full = argmax mean log(1 + f r) on [0, 1] over block
simple returns r = expm1(S); shrink 1 - 1/t^2 (t of the block excess); half Kelly; 25% name cap; dollars per
$10,000 = 10000 (exp(12 mean log(1 + f r)) - 1).
Usage: python -I one_stock_check.py DATA_DIR PAIRS RESULTS_DIR OUT_JSON"""
import sys, os, json, math
import numpy as np, pandas as pd
from scipy import optimize

data_dir, pairs_path, R, out_json = sys.argv[1:5]
fr = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "adj_close"]) for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(fr); P["date"] = pd.to_datetime(P.date); P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "SPY", "date"].unique()))
A = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
pairs = pd.read_csv(pairs_path).set_index("ticker")
prevd = np.r_[np.datetime64("NaT", "ns"), cal[:-1].values.astype("datetime64[ns]")]
X = pd.read_parquet(os.path.join(R, "dev", "exits_ml", "x7", "M03-X7dd25-K1", "daily_returns.parquet"))
BASE = pd.read_parquet(os.path.join(R, "dev", "M03", "daily_returns.parquet"))
last = len(cal) - 1
out = {"dev_sessions": len(cal)}


def kelly(r):
    r = np.asarray(r, float)
    if r.mean() <= 0:
        return 0.0
    hi = 1.0 if r.min() >= 0 else min(1.0, 0.999999 / -r.min())
    z = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * r)), bounds=(0, hi), method="bounded", options={"xatol": 1e-10})
    return float(z.x)


def mdd(lr):
    lv = np.cumsum(lr); peak = np.maximum.accumulate(np.r_[0.0, lv])[1:]
    return float(np.min(np.exp(lv - peak) - 1))


for u, f in (("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX")):
    i0 = 26 * 21 - 1
    idx = np.arange(i0 + 1, last + 1)
    c = A[u].to_numpy(); rs = np.r_[np.nan, c[1:] / c[:-1] - 1]
    ls = np.log1p(np.nan_to_num(rs[idx])); ls[0] += math.log(1 / 1.0005); ls[-1] += math.log(1 - 0.0005)
    cf = A[f].to_numpy(); rf = np.r_[np.nan, cf[1:] / cf[:-1] - 1]
    row = pairs.loc[f]
    eff = pd.Timestamp(row.first_trade_date)
    lc = pd.to_datetime(pd.Series([str(row.leverage_change_date)]).str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce").iat[0]
    if pd.notna(row.prior_leverage) and pd.notna(lc):
        eff = max(eff, lc)
    ok = np.isfinite(rf) & ~np.isnat(prevd) & (prevd >= np.datetime64(eff, "ns")) & ~(np.isfinite(rs) & (np.abs(rf - 2 * np.nan_to_num(rs)) > 0.25))
    rfu = np.where(ok, rf, np.maximum(2 * np.nan_to_num(rs) - 0.118 / 252, -1))
    lf = np.log1p(rfu[idx]); lf[0] += math.log(1 / 1.001); lf[-1] += math.log(1 - 0.001)
    bench = pd.DataFrame({"i": idx, "ls": ls, "lf": lf, "act": ok[idx]})
    st = X[X.ticker == u][["i", "lr", "run", "turnover"]]
    bs = BASE[BASE.ticker == u][["i", "lr"]].rename(columns={"lr": "lb"})
    m = bench.merge(st, on="i", how="left").merge(bs, on="i", how="left")
    m["blk"] = m.i // 21
    fullb = m[(m.blk >= 26) & (m.blk <= 40)]
    g = fullb.groupby("blk").agg(S=("lr", "sum"), B=("ls", "sum"), F=("lf", "sum"), SB=("lb", "sum"), n=("i", "size"))
    D = (g.S - g.B).to_numpy(); n = len(D)
    t = float(D.mean() / D.std(ddof=1) * math.sqrt(n))
    r = np.expm1(g.S.to_numpy()); srp = r.mean() / r.std(ddof=1)
    lam = 1 - 1 / t ** 2 if t > 1 else 0.0
    ff = kelly(r); fh = 0.5 * lam * ff; fc = min(fh, 0.25)
    gf = float(np.mean(np.log1p(fc * r)) * 12)
    out[u] = dict(fund=f, blocks=int(n), missing_strategy_sessions=int(fullb.lr.isna().sum()),
                  annual_log_growth=float(g.S.mean() * 12), hold_stock_annual=float(g.B.mean() * 12),
                  excess_vs_stock_annual=float(D.mean() * 12), excess_t=t, ir=float(D.mean() / D.std(ddof=1) * math.sqrt(12)),
                  excess_vs_fund_annual=float((g.S - g.F).mean() * 12), base_M03_excess_annual=float((g.SB - g.B).mean() * 12),
                  sharpe_annual=float(srp * math.sqrt(12)), sharpe_lo_se=float(math.sqrt((1 + srp * srp / 2) / n) * math.sqrt(12)),
                  max_dd_worst_run=min(mdd(gg.lr.to_numpy()) for _, gg in X[X.ticker == u].groupby("run")),
                  share_fund_sessions_synthetic_full_blocks=float(1 - fullb.act.mean()),
                  turnover_per_year_from_file=float(X[X.ticker == u].turnover.sum() / (len(X[X.ticker == u]) / 252)),
                  kelly_full=ff, shrink=lam, half_kelly_shrunk=fh, after_cap=fc, per_10000_alloc=round(10000 * fc),
                  per_10000_dev_growth_usd=round(10000 * (math.exp(gf) - 1)), aum_usd=float(pairs.loc[f, "aum_usd"]))
cands = [u for u in ("MU", "NVDA", "TSM") if out[u]["aum_usd"] >= 5e7 and out[u]["blocks"] >= 12]
out["candidates"] = cands
out["pick_by_dev_ir"] = max(cands, key=lambda u: (out[u]["ir"], out[u]["aum_usd"]))
json.dump(out, open(out_json, "w"), indent=1)
print(json.dumps(out, indent=1))
