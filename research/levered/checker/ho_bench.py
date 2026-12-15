"""Independent checker, part 2 item (1): HOLDOUT hold-stock / hold-fund benchmarks (pool and named pairs), own code.
Does not import the team's engine. Rules from PREREG sections 1-3 and 9: sessions = SPY dates; HOLDOUT 2025-07-01..
2026-11-27 in 21-session blocks anchored at its first session (partial block in totals only); point-in-time
membership per block (>= 252 valid closes since 2022-01-03 through the session before the block, median raw-close x
volume over the 20 sessions before the block >= $50M); runs of consecutive member blocks open at the close before the
first block (entry cost folded into the first session) and sell at the run's last close; stock 5 bp, fund 10 bp per
side; fund = actual adjusted close-to-close return where valid (close t-1 on/after the stated-leverage start, both
closes exist, not past a closed fund's last date, |R_F - 2r| <= 0.25), else synthetic 2r - 0.118/252 (floored -100%).
Annual = mean over full blocks of the cross-name mean block log growth x 12; t over full blocks.
Usage: python -I ho_bench.py DATA_DIR PAIRS OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd

data_dir, pairs_path, out_json = sys.argv[1:4]
fr = []
for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet"):
    fr.append(pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "close", "adj_close", "volume"]))
P = pd.concat(fr); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2026-11-27")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "SPY", "date"].unique()))
A = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
DV = (P.pivot(index="date", columns="ticker", values="close") * P.pivot(index="date", columns="ticker", values="volume")).reindex(cal)
pairs = pd.read_csv(pairs_path)
pairs["underlying"] = pairs["underlying"].astype(str).str.replace(".", "-", regex=False)
pairs["ftd"] = pd.to_datetime(pairs.first_trade_date, errors="coerce")
lc = pd.to_datetime(pairs.leverage_change_date.astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce")
eff = pairs.ftd.copy()
chg = pairs.prior_leverage.notna() & lc.notna()
eff[chg & eff.notna()] = np.maximum(eff[chg & eff.notna()], lc[chg & eff.notna()])
eff[chg & pairs.ftd.isna()] = lc[chg & pairs.ftd.isna()]
pairs["eff"] = eff
pairs["last"] = pd.to_datetime(pairs.closure_last_trade_date, errors="coerce")
L2 = pairs[(pairs.direction == "long") & (pairs.leverage == 2.0)]
has = lambda t: t in A.columns and A[t].notna().any()
names = sorted(u for u in set(L2.underlying) if has(u))
NAMED = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX", "ALAB": "LABX", "CRDO": "CRDU", "CBRS": "CBRX", "ANT": "ANUU"}
prim = {}
for u, g in L2.groupby("underlying"):
    c = g[g.ticker.map(has)].copy()
    if NAMED.get(u) in set(c.ticker):
        prim[u] = NAMED[u]; continue
    if c.empty:
        prim[u] = None; continue
    c["_s"] = c.eff.fillna(c.ticker.map(lambda t: A[t].first_valid_index()))
    prim[u] = c.sort_values(["_s", "aum_usd"], ascending=[True, False], na_position="last").ticker.iloc[0]
ho = np.flatnonzero((cal >= "2025-07-01") & (cal <= "2026-11-27"))
a, b = int(ho[0]), int(ho[-1])
blocks = [(k, s, min(s + 20, b)) for k, s in enumerate(range(a, b + 1, 21))]
full = {k: (e - s + 1) == 21 for k, s, e in blocks}
cnt = A[names].notna().cumsum()
mem = {}
for k, s, e in blocks:
    med = DV[names].iloc[s - 20:s].median()
    h = cnt.iloc[s - 1]
    mem[k] = {t for t in names if h[t] >= 252 and np.isfinite(med[t]) and med[t] >= 5e7}
prev_date = np.r_[np.datetime64("NaT"), cal[:-1].values]
k_s, k_f = 0.0005, 0.001


def fund_ret(u):
    rs = (A[u] / A[u].shift(1) - 1).to_numpy()
    syn = np.maximum(2 * np.nan_to_num(rs) - 0.118 / 252, -1.0)
    f = prim.get(u)
    if f is None or not has(f):
        return syn, np.zeros(len(cal), bool)
    c = A[f].to_numpy(); rf = np.r_[np.nan, c[1:] / c[:-1] - 1]
    row = pairs[pairs.ticker == f].iloc[0]
    ok = np.isfinite(rf)
    if pd.notna(row.eff):
        ok &= ~np.isnat(prev_date) & (prev_date >= np.datetime64(row.eff))
    if pd.notna(row["last"]):
        ok &= cal.values <= np.datetime64(row["last"])
    ok &= ~(np.isfinite(rs) & (np.abs(rf - 2 * np.nan_to_num(rs)) > 0.25))
    return np.where(ok, rf, syn), ok


rows = []
for u in names:
    ks = sorted(k for k in mem if u in mem[k])
    if not ks:
        continue
    runs = []; cur = [ks[0]]
    for k in ks[1:] + [None]:
        if k is not None and k == cur[-1] + 1:
            cur.append(k); continue
        runs.append((blocks[cur[0]][1] - 1, blocks[cur[-1]][2]))
        if k is not None:
            cur = [k]
    rs = (A[u] / A[u].shift(1) - 1).to_numpy()
    rf, act = fund_ret(u)
    for r_i, (i0, i1) in enumerate(runs):
        idx = np.arange(i0 + 1, i1 + 1)
        ls = np.log1p(np.nan_to_num(rs[idx])); lf = np.log1p(np.maximum(rf[idx], -1 + 1e-12))
        ls[0] += np.log(1 / (1 + k_s)); ls[-1] += np.log(1 - k_s)
        lf[0] += np.log(1 / (1 + k_f)); lf[-1] += np.log(1 - k_f)
        for j, i in enumerate(idx):
            rows.append((u, r_i, i, ls[j], lf[j], bool(act[i])))
D = pd.DataFrame(rows, columns=["ticker", "run", "i", "ls", "lf", "act"])
bk = np.full(len(cal), -1)
for k, s, e in blocks:
    bk[s:e + 1] = k
D["block"] = bk[D.i.to_numpy()]
D = D[D.block >= 0]
D["full"] = D.block.map(full)
G = D.groupby(["block", "ticker"]).agg(S=("ls", "sum"), F=("lf", "sum")).reset_index()
G["D"] = G.F - G.S


def summ(g, d):
    x = g.groupby("block").agg(S=("S", "mean"), F=("F", "mean"), D=("D", "mean"), n=("ticker", "nunique"))
    x = x[x.index.map(full)]
    Dv = x.D.to_numpy(); n = len(Dv)
    dd = d[d.full]
    return dict(blocks=int(n), hold_stock_annual=float(x.S.mean() * 12), hold_fund_annual=float(x.F.mean() * 12),
                fund_minus_stock_annual=float(x.D.mean() * 12),
                fund_minus_stock_t=float(Dv.mean() / (Dv.std(ddof=1) / np.sqrt(n))) if n > 1 else None,
                share_fund_sessions_synthetic=float(1 - dd.act.mean()), mean_names_per_block=float(x.n.mean()))


out = {"holdout_sessions": int(b - a + 1), "blocks_total": len(blocks), "full_blocks": int(sum(full.values())),
       "universe_names": len(names), "names_with_runs": int(D.ticker.nunique()), "pool": summ(G, D), "named": {}}
for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS", "ANT"):
    if u not in set(D.ticker):
        out["named"][u] = "no HOLDOUT member run" + ("" if u in names else " (no own price data)"); continue
    r = summ(G[G.ticker == u], D[D.ticker == u]); r["fund"] = prim.get(u)
    r["member_blocks"] = sorted(int(k) for k in mem if u in mem[k])
    out["named"][u] = r
json.dump(out, open(out_json, "w"), indent=1)
print(json.dumps(out, indent=1))
