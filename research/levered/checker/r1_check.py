"""Independent checker item (4): rebuild R1 DEV events from PREREG 7.1 with own code; compare with the team's list.
Usage: python -I r1_check.py DATA_DIR PAIRS EARNINGS TEAM_EVENTS_CSV OUT_CSV
Rules: universe = underlyings of +2x long funds in letf_pairs.csv with own prices; session-0 close-to-close return
<= -10% (adjusted closes); mean raw close x volume over sessions -20..-1 >= $1B (all 20 present); QQQ session-0
return > -2%; no earnings report on session 0 or -1; signal dates 2022-02-01..2025-06-30. Inputs use data through
session 0 only (look-ahead check: every quantity is a function of rows dated <= signal date)."""
import sys, os
import numpy as np, pandas as pd

data_dir, pairs_path, earn_path, team_path, out_path = sys.argv[1:6]
frames = []
for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet"):
    x = pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "close", "adj_close", "volume"])
    x["src"] = f
    frames.append(x)
P = pd.concat(frames)
P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2021-06-01") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
adj = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
raw = P.pivot(index="date", columns="ticker", values="close").reindex(cal)
vol = P.pivot(index="date", columns="ticker", values="volume").reindex(cal)
pairs = pd.read_csv(pairs_path)
names = sorted(set(pairs.loc[(pairs.direction == "long") & (pairs.leverage == 2.0), "underlying"]) & set(adj.columns))
names = [n for n in names if adj.loc["2022-01-03":, n].notna().any()]
E = pd.read_parquet(earn_path, columns=["symbol", "report_date"])
E["report_date"] = pd.to_datetime(E["report_date"])
qqq = adj["QQQ"] / adj["QQQ"].shift(1) - 1
dv = raw * vol
dvm = dv.shift(1).rolling(20, min_periods=20).mean()  # sessions -20..-1
ret = adj / adj.shift(1) - 1
rows = []
for n in names:
    ed = E.loc[E.symbol == n, "report_date"]
    # map each report date to the first session on or after it
    pos = np.searchsorted(cal.values, ed.values)
    earn_i = set(int(p) for p in pos if p < len(cal))
    r = ret[n]
    for i in np.where((r <= -0.10).values)[0]:
        d = cal[i]
        if d < pd.Timestamp("2022-02-01"):
            continue
        rec = dict(ticker=n, signal_date=d.date(), i=int(i), r0=float(r.iat[i]), dv20=float(dvm[n].iat[i]),
                   qqq0=float(qqq.iat[i]), earn=(i in earn_i) or (i - 1 in earn_i))
        rec["ok"] = (rec["dv20"] >= 1e9) and (rec["qqq0"] > -0.02) and not rec["earn"]
        rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(out_path, index=False)
ev = D[D.ok]
print("universe names", len(names), "drops<=-10%", len(D), "fail_dv", int((D.dv20 < 1e9).sum()) + int(D.dv20.isna().sum()),
      "events", len(ev), "names", ev.ticker.nunique())
T = pd.read_csv(team_path, parse_dates=["signal_date"])
T["key"] = T.ticker + "|" + T.signal_date.dt.strftime("%Y-%m-%d")
ev = ev.assign(key=ev.ticker + "|" + pd.to_datetime(ev.signal_date).dt.strftime("%Y-%m-%d"))
only_chk = sorted(set(ev.key) - set(T.key)); only_team = sorted(set(T.key) - set(ev.key))
print("team events", len(T), "only checker", only_chk, "only team", only_team)
m = ev.merge(T, on="key", suffixes=("_c", "_t"))
for c in ["r0", "dv20", "qqq0"]:
    print(c, "max abs diff", float((m[c + "_c"] - m[c + "_t"]).abs().max()))
# look-ahead check on the team's events: recompute each input with every row after the signal date removed
bad = 0
for _, t in T.iterrows():
    n = t.ticker; d = t.signal_date
    a = adj.loc[:d, n].dropna(); rw = raw.loc[:d, n]; vv = vol.loc[:d, n]
    r0 = a.iat[-1] / a.iat[-2] - 1
    dv20 = (rw * vv).iloc[-21:-1].mean()
    if abs(r0 - t.r0) > 1e-9 or abs(dv20 - t.dv20) / t.dv20 > 1e-9:
        bad += 1
print("team events whose r0/dv20 differ when recomputed from rows <= signal date:", bad)
print("team events by year", T.signal_date.dt.year.value_counts().sort_index().to_dict())
