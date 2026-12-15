"""Diagnose the 3 X7 exits that differ: print V/peak at open, low, close under own logic. Usage: python -I x7_diag.py DATA_DIR DAILY"""
import sys, os
import numpy as np, pandas as pd
data_dir, dpath = sys.argv[1:3]
fr = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "open", "low", "close", "adj_close"]) for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(fr); P["date"] = pd.to_datetime(P.date); P = P.drop_duplicates(["date", "ticker"]); P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
fac = P.adj_close / P.close; P["open"] *= fac; P["low"] *= fac
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
O = P.pivot(index="date", columns="ticker", values="open").reindex(cal); Lo = P.pivot(index="date", columns="ticker", values="low").reindex(cal); C = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
x = pd.read_parquet(dpath)
for tk, d in [("AVAV", "2025-02-24"), ("COHR", "2024-04-18"), ("OSCR", "2024-12-12")]:
    g = x[x.ticker == tk].sort_values("i").reset_index(drop=True)
    k = int(g.index[g.date == pd.Timestamp(d)][0]); run = g.run.iat[k]; g = g[g.run == run].reset_index(drop=True); k = int(g.index[g.date == pd.Timestamp(d)][0])
    V = np.exp(g.lr.cumsum()).to_numpy()
    # last re-entry index
    s = k - 1
    while s > 0 and g.state.iat[s - 1] == "in":
        s -= 1
    peak = V[s:k].max(); Vp = V[k - 1]; e = g.e_held.iat[k - 1]; i = int(g.i.iat[k]); Sp = C[tk].iat[i - 1]
    print(tk, d, "run", run, "reentry idx", s, "peak", round(peak, 4), "V_prev/peak", round(Vp / peak, 4), "e_prev", e,
          "open/peak", round(Vp * (1 + e * (O[tk].iat[i] / Sp - 1)) / peak, 4), "low/peak", round(Vp * (1 + e * (Lo[tk].iat[i] / Sp - 1)) / peak, 4),
          "close/peak", round(Vp * (1 + e * (C[tk].iat[i] / Sp - 1)) / peak, 4), "peak incl entry-day pre-trade?", round(V[max(s - 1, 0)] / peak, 4))
