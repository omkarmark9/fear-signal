"""Extra checks: SEs of the per-pair drag regressions; M-pool named-pair hold-stock vs ml_paths_summary.
Usage: python -I extra_check.py DATA_DIR PAIRS RESULTS_DIR"""
import sys, os
import numpy as np, pandas as pd
data_dir, pairs_path, R = sys.argv[1:4]
fr = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "adj_close"]) for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(fr); P["date"] = pd.to_datetime(P.date); P = P.drop_duplicates(["date", "ticker"])
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
A = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
pairs = pd.read_csv(pairs_path).set_index("ticker")
for u, f in [("MU", "MUU"), ("NVDA", "NVDL"), ("TSM", "TSMX")]:
    r = pairs.loc[f]; st = pd.Timestamp(r.first_trade_date)
    if pd.notna(r.prior_leverage): st = max(st, pd.Timestamp(str(r.leverage_change_date).split(" ")[0]))
    rs = A[u] / A[u].shift(1) - 1; rf = A[f] / A[f].shift(1) - 1
    prev = pd.Series(cal, index=cal).shift(1)
    g = rs.notna() & rf.notna() & (prev >= st) & ((rf - 2 * rs).abs() <= 0.25)
    ls = np.log1p(rs[g]); d = np.log1p(rf[g]) - 2 * ls; x = ls ** 2
    X = np.column_stack([np.ones(len(x)), x]); b, res, *_ = np.linalg.lstsq(X, d, rcond=None)
    e = d - X @ b; s2 = e @ e / (len(e) - 2); cov = s2 * np.linalg.inv(X.T @ X)
    # HAC-free; also White SE
    W = np.linalg.inv(X.T @ X) @ (X.T * e.values ** 2) @ X @ np.linalg.inv(X.T @ X)
    print(f, "n", len(e), "slope", round(b[1], 3), "se", round(np.sqrt(cov[1, 1]), 3), "white se", round(np.sqrt(W[1, 1]), 3),
          "intercept/yr", round(b[0] * 252, 4), "se/yr", round(np.sqrt(cov[0, 0]) * 252, 4))
m = pd.read_csv(os.path.join(R, "dev", "ml_paths_summary.csv")).iloc[0]
t0 = pd.Timestamp("2024-03-07")
for u in ("MU", "NVDA", "TSM", "CRDO", "ALAB"):
    if u not in A.columns: print(u, "no data"); continue
    ls = np.log(A[u] / A[u].shift(1))[cal >= t0].dropna()
    print(u, "M-pool hold stock/yr", round(ls.sum() * 252 / len(ls), 4), "n", len(ls), "first", ls.index[0].date(), "team", round(m[u + "_hold_stock"], 4))
