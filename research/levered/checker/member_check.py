"""Hold-stock over member blocks only (M pool blocks >= 26, full blocks only) for CRDO and ALAB.
Usage: python -I member_check.py DATA_DIR RESULTS_DIR"""
import sys, os
import numpy as np, pandas as pd
data_dir, R = sys.argv[1:3]
fr = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "adj_close"]) for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(fr); P["date"] = pd.to_datetime(P.date); P = P.drop_duplicates(["date", "ticker"])
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
A = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
L = np.log(A / A.shift(1))
B = pd.read_csv(os.path.join(R, "universe_dev_blocks.csv"))
m = pd.read_csv(os.path.join(R, "dev", "ml_paths_summary.csv")).iloc[0]
for u in ("MU", "NVDA", "TSM", "CRDO", "ALAB"):
    bl = B[(B.ticker == u) & (B.member) & (B.block >= 26) & (B.block <= 41)].block.tolist()
    tot = 0.0; n = 0
    for b in bl:
        seg = L[u].iloc[21 * b: 21 * b + 21]
        tot += seg.sum(); n += len(seg)
    # cost: one round trip per run (consecutive member blocks)
    runs = sum(1 for i, b in enumerate(bl) if i == 0 or bl[i - 1] != b - 1)
    net = tot + runs * (np.log(1 - .0005) - np.log(1 + .0005))
    print(u, "member blocks", len(bl), "runs", runs, "hold stock/yr gross", round(tot * 252 / max(n, 1), 4), "net", round(net * 252 / max(n, 1), 4), "team", round(m[u + "_hold_stock"], 4))
