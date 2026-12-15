"""Tier-1 big-move tests (Amendment 2, item 2): P8 (no earnings on day -1/0: signed CAR[+1,+5], predicted
reversal) and P9 (earnings reaction on day -1/0: signed CAR[+2,+20], predicted drift).

python -I tier1_moves.py
Needs STUDY/data/earnings_nasdaq_2021_2027.parquet (the Nasdaq calendar scan) and the repo's Robinhood
earnings files as the fallback for symbols the scan never lists.
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
sys.path.insert(0, "/home/user/fear-signal/src")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import events as ev  # noqa: E402
from fearsignal import universe  # noqa: E402

px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
cal = C.sessions(px)
pos = pd.Series(np.arange(len(cal)), index=cal)
vix = C.vix_series(px).reindex(cal)

# ------------------------------------------------------------------ names (Amendment 2 item 2)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[ipos["tier"].isin(["primary", "secondary"]) & (ipos["ticker"] != "ANT")]
letf = pd.read_csv(C.ST / "panel" / "letf_pairs.csv")
letf_und = set(letf.loc[letf["leverage"].abs() == 2, "underlying"].dropna().astype(str))
idx = set()
for f in ("spx_changes.csv", "ndx_changes.csv"):
    t = pd.read_csv(C.ST / "panel" / f)
    idx |= set(t["ticker"].dropna().astype(str))
names = set(ipos["ticker"]) | letf_und | set(universe.tickers()) | idx
names = {n.replace(".", "-") for n in names} - {"ANT"}
have = set(px["ticker"])
missing = sorted(names - have)
names = sorted(names & have)
print(f"names {len(names)} with prices; {len(missing)} without prices")

# ------------------------------------------------------------------ day-0 moves
p = px[px["ticker"].isin(names)][["ticker", "date", "adj_close", "close"]].copy()
p = p[p["date"].isin(cal)]
p["k"] = pos.reindex(p["date"]).to_numpy()
p = p.sort_values(["ticker", "date"])
p["prev_k"] = p.groupby("ticker")["k"].shift(1)
p["prev_px"] = p.groupby("ticker")["adj_close"].shift(1)
p["r"] = np.where(p["prev_k"] == p["k"] - 1, p["adj_close"] / p["prev_px"] - 1.0, np.nan)
first_bar = p.groupby("ticker")["k"].min()
mv = p[(p["r"].abs() >= 0.10) & (p["date"] >= C.SPAN0) & (p["date"] <= C.SPAN1)].copy()
# IPO sessions 1-5 excluded (Amendment 1 item 6): IPO-table names by their first trade date
ftd = {r.ticker.replace(".", "-"): pd.Timestamp(r.first_trade_date) for r in ipos.itertuples()}
ipo_k0 = {t: int(cal.searchsorted(d)) for t, d in ftd.items()}
mv["ipo_session"] = [k - ipo_k0[t] + 1 if t in ipo_k0 else np.nan for t, k in zip(mv["ticker"], mv["k"])]
mv = mv[~(mv["ipo_session"] <= 5)]
# companion flag: any name whose first bar falls inside the span (a new listing) in its first 5 sessions
mv["new_listing_early"] = [(first_bar[t] > pos[C.SPAN0]) and (k - first_bar[t] + 1 <= 5) for t, k in zip(mv["ticker"], mv["k"])]
print("moves of 10%+ in span:", len(mv))

# ------------------------------------------------------------------ earnings reaction sessions
def nxt(d):
    i = cal.searchsorted(pd.Timestamp(d).normalize())
    return i if i < len(cal) else None


def react_k(d, after):
    i = nxt(d)
    if i is None:
        return None
    if after and cal[i] == pd.Timestamp(d).normalize():
        return i + 1 if i + 1 < len(cal) else None
    return i


_rb, _estats = C.earnings_reaction_sessions(px, cal)   # Amendment 5 timing rule
print("earnings rule", _estats)
_pos = {d: i for i, d in enumerate(cal)}
react = {s_: {_pos[d] for d in v if d in _pos} for s_, v in _rb.items()}
fallback_used = set()
covered = set(react)
mv["earn_m1_0"] = [bool(react.get(t, set()) & {k - 1, k}) for t, k in zip(mv["ticker"], mv["k"])]
mv["earn_cov"] = mv["ticker"].isin(covered)
print("earnings coverage: names with any report", len(covered & set(names)), "of", len(names),
      "| fallback names", len(fallback_used & set(names)))

# ------------------------------------------------------------------ panel and CARs
mv["event_type"] = np.where(mv["earn_m1_0"], "move_earn", "move_noearn")
evt = mv.rename(columns={"date": "event_date"})[["ticker", "event_type", "event_date"]].reset_index(drop=True)
print("events", evt["event_type"].value_counts().to_dict())
panel = ev.build_panel(px, evt, benchmark="QQQ", model="market", days=(-30, 25), est_window="all",
                       shrink="nk", shrink_k=60.0, episode_rule="day0")
meta = panel.meta.copy()
key = mv.set_index(["ticker", "event_type", "date"])
sgn = pd.Series({i: np.sign(key.loc[(m.ticker, m.event_type, m.event_date), "r"]) for i, m in meta.iterrows()})
early = pd.Series({i: bool(key.loc[(m.ticker, m.event_type, m.event_date), "new_listing_early"]) for i, m in meta.iterrows()})
cov = pd.Series({i: bool(key.loc[(m.ticker, m.event_type, m.event_date), "earn_cov"]) for i, m in meta.iterrows()})


def vix_at(ids, off):
    return pd.Series({i: (float(vix.iloc[int(meta.loc[i, "i0"]) + off]) if 0 <= int(meta.loc[i, "i0"]) + off < len(vix)
                          else np.nan) for i in ids})


out = {}
for name, typ, a, b, sign, off in (("P8", "move_noearn", 1, 5, -1, 0), ("P9", "move_earn", 2, 20, +1, 1)):
    ids = meta.index[meta["event_type"] == typ]
    v = ev.car(panel, a, b, ids=ids) * sgn.reindex(ids)
    out[name] = C.episode_test(v, meta.loc[ids, "i0"], meta.loc[ids, "day0"], sign, k=5, entry_vix=vix_at(ids, off),
                               label=f"{name} {typ} signed CAR[{a},{b}]")
    for side, s in (("up", 1.0), ("down", -1.0)):
        sid = ids[(sgn.reindex(ids) == s).to_numpy()]
        out[f"{name}_companion_{side}"] = C.episode_test(v.reindex(sid), meta.loc[sid, "i0"], meta.loc[sid, "day0"], sign,
                                                         k=5, label=f"{name} {side}-moves only")
    sid = ids[(~early.reindex(ids)).to_numpy()]
    out[f"{name}_companion_no_new_listing"] = C.episode_test(v.reindex(sid), meta.loc[sid, "i0"], meta.loc[sid, "day0"],
                                                             sign, k=5, label=f"{name} excl. any new listing's first 5")
    if name == "P8":
        sid = ids[(cov.reindex(ids)).to_numpy()]
        out["P8_companion_covered_only"] = C.episode_test(v.reindex(sid), meta.loc[sid, "i0"], meta.loc[sid, "day0"],
                                                          sign, k=5, label="P8 names with earnings coverage only")
    w = v.clip(v.quantile(0.01), v.quantile(0.99))
    out[f"{name}_companion_winsor1"] = C.episode_test(w, meta.loc[ids, "i0"], meta.loc[ids, "day0"], sign, k=5,
                                                      label=f"{name} winsorized 1/99")
SMP = C.ST / "results" / "tier1" / "samples"
SMP.mkdir(parents=True, exist_ok=True)
for typ in ("move_noearn", "move_earn"):
    ids = meta.index[meta["event_type"] == typ]
    m = meta.loc[ids, ["ticker", "event_type", "event_date", "i0", "day0"]].copy()
    m["session_date"] = [cal[int(i)] for i in m["i0"]]
    m["sign"] = sgn.reindex(ids).to_numpy()
    m.to_csv(SMP / f"{typ}.csv")
for k, v in out.items():
    C.save(k, v)
    keys = ("n_events", "n_episodes", "mean", "median", "t", "p_one", "p_wcb_one", "frac_against")
    print(k, {x: (round(v[x], 4) if isinstance(v.get(x), float) else v.get(x)) for x in keys if x in v})
    for reg in ("calm", "volatile"):
        if reg in v:
            print("   ", reg, v[reg])
print("names without prices (first 40):", missing[:40])
