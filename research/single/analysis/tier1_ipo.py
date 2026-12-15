"""Tier-1 tests that need only the IPO panel and the AI universe: P7, P10, P11, P5 (and P6 where dated).

python -I tier1_ipo.py
"""
from __future__ import annotations

import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from fearsignal import universe  # noqa: E402

px = C.load_prices()
cal = C.sessions(px)
cal = cal[(cal >= pd.Timestamp("2021-10-01"))]
vix = C.vix_series(px)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[ipos["ticker"] != "ANT"].copy()
ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])

wide_adj = px.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
wide_close = px.pivot(index="date", columns="ticker", values="close").reindex(cal)
wide_open = px.pivot(index="date", columns="ticker", values="open").reindex(cal)
qqq_r = wide_adj["QQQ"].pct_change()

# ------------------------------------------------------------------ P7 fear trigger
v = px[px.ticker == "^VIX"].set_index("date")["close"].reindex(cal)
v3 = px[px.ticker == "^VIX3M"].set_index("date")["close"].reindex(cal)
trig = ((v >= 30) | ((v / v3) >= 1.10)).fillna(False)
span = cal[(cal >= C.SPAN0) & (cal <= C.SPAN1)]
pos = {d: i for i, d in enumerate(cal)}
starts = []
for d in span:
    i = pos[d]
    if trig.iloc[i] and not trig.iloc[max(0, i - 10):i].any():
        starts.append(d)
names = [t for t in universe.tickers() if t in wide_adj.columns]
A = wide_adj.loc[span, names]
fwd10 = A.shift(-10) / A - 1.0                      # 10-session raw return from each close
uncond = fwd10.mean()                               # each name's mean 10-session return over the span
p7_rows = []
for d in starts:
    r = fwd10.loc[d]
    ok = r.notna()
    if ok.sum() == 0:
        continue
    p7_rows.append({"date": d, "value": float((r[ok] - uncond[ok]).mean()), "n_names": int(ok.sum()),
                    "vix": float(v.loc[d]), "ratio": float(v.loc[d] / v3.loc[d])})
P7 = pd.DataFrame(p7_rows)
res7 = C.episode_test(P7.set_index(P7.index)["value"], pd.Series(P7.index * 100, index=P7.index),
                      P7["date"], +1, k=0, entry_vix=P7["vix"], label="P7 fear trigger, 10-session excess")
res7["clusters"] = [{"d": str(r.date.date()), "v": r.value, "n": r.n_names, "vix": r.vix, "ratio": r.ratio}
                    for r in P7.itertuples()]
res7["n_names_universe"] = len(names)
C.save("P7", res7)

# ------------------------------------------------------------------ helpers for IPO session counts
def ipo_sessions(tk: str, first: pd.Timestamp) -> pd.DatetimeIndex:
    s = wide_adj[tk].dropna().index
    return s[s >= first]


def p10_series(tiers: tuple[str, ...]) -> pd.Series:
    rows = []
    for r in ipos[ipos["tier"].isin(tiers)].itertuples():
        tk = r.ticker
        if tk not in wide_adj.columns:
            continue
        ss = ipo_sessions(tk, r.first_trade_date)
        ss = ss[1:60]                                       # sessions 2..60
        if len(ss) == 0:
            continue
        f = (wide_adj[tk] / wide_close[tk])
        o_adj = wide_open[tk] * f
        prev_adj = wide_adj[tk].shift(1)
        ovn = np.log(o_adj / prev_adj)
        intr = np.log(wide_close[tk] / wide_open[tk])
        val = (ovn - intr).reindex(ss)
        val = val[(val.index >= C.SPAN0) & (val.index <= C.SPAN1)]
        rows.append(val.rename(tk))
    M = pd.concat(rows, axis=1)
    return M.mean(axis=1, skipna=True)[M.notna().sum(axis=1) >= 1], M


s10, M10 = p10_series(("primary",))
res10 = {"label": "P10 IPO overnight minus intraday, sessions 2-60 (primary)", **C.nw_mean_test(s10, 10),
         "n_names": int(M10.shape[1])}
res10["p_one"] = C.one_sided_p(res10["t_nw"], None, +1, dist="norm")
s10r, M10r = p10_series(("primary", "secondary"))
res10["robust_primary_secondary"] = {**C.nw_mean_test(s10r, 10), "n_names": int(M10r.shape[1])}
# calm / volatile split at the prior close
vv = vix.reindex(cal).shift(1)
res10["calm"] = C.nw_mean_test(s10[vv.reindex(s10.index) < 20], 10)
res10["volatile"] = C.nw_mean_test(s10[vv.reindex(s10.index) >= 20], 10)
C.save("P10", res10)

# ------------------------------------------------------------------ P11 long-run
rows, bh = [], {}
for r in ipos[ipos["tier"] == "primary"].itertuples():
    tk = r.ticker
    if tk not in wide_adj.columns:
        continue
    ss = ipo_sessions(tk, r.first_trade_date)
    if len(ss) < 21:
        continue
    held = ss[20:120]                                      # returns of sessions 21..120 (close 20 -> close 120)
    rr = wide_adj[tk].pct_change().reindex(held)
    rows.append(rr.rename(tk))
    if len(ss) >= 120:
        p_in, p_out = wide_adj[tk].loc[ss[19]], wide_adj[tk].loc[ss[119]]
        q_in, q_out = wide_adj["QQQ"].loc[ss[19]], wide_adj["QQQ"].loc[ss[119]]
        bh[tk] = float(p_out / p_in - q_out / q_in)
M11 = pd.concat(rows, axis=1)
M11 = M11[(M11.index >= C.SPAN0) & (M11.index <= C.SPAN1)]
port = M11.mean(axis=1, skipna=True)[M11.notna().sum(axis=1) >= 1]
res11 = {"label": "P11 IPO hold sessions 20-120, calendar-time alpha vs QQQ (primary)",
         **C.nw_alpha(port, qqq_r.reindex(port.index), 10), "n_names": int(M11.shape[1])}
res11["p_one"] = C.one_sided_p(res11["t_alpha"], None, -1, dist="norm")
b = pd.Series(bh)
res11["bhar_20_120"] = {"n": int(len(b)), "mean": float(b.mean()), "median": float(b.median()),
                        "frac_neg": float((b < 0).mean())}
res11["calm"] = C.nw_alpha(port[vv.reindex(port.index) < 20], qqq_r.reindex(port.index)[vv.reindex(port.index) < 20], 10)
res11["volatile"] = C.nw_alpha(port[vv.reindex(port.index) >= 20], qqq_r.reindex(port.index)[vv.reindex(port.index) >= 20], 10)
C.save("P11", res11)

for k, rr in (("P7", res7), ("P10", res10), ("P11", res11)):
    print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in rr.items()
              if x in ("n_events", "n_episodes", "mean", "median", "t", "p_one", "n_days", "t_nw", "alpha",
                       "t_alpha", "ann_alpha", "n_names", "frac_against")})
    for reg in ("calm", "volatile"):
        if reg in rr:
            print("   ", reg, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in rr[reg].items()})
print("P7 clusters:", [(c["d"], round(c["v"], 4)) for c in res7["clusters"]])
print("P11 BHAR:", res11["bhar_20_120"])
