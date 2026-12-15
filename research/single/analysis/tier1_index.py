"""Tier-1 index tests: P2 (Nasdaq-100 add CAR[a,0]), P3 (S&P 500 add CAR[a,0]), P4 (pooled adds CAR[+1,+10]);
companion: deletions mirrored. Amendment 3 rules. python -I tier1_index.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import events as ev  # noqa: E402

NO_DEMAND = {"spin_off", "share_class_reclassification", "parent_of_spin_off_or_other"}
extra = [str(p) for p in (C.ST / "data" / "panel_spx.parquet", C.ST / "data" / "panel_ndx_letf.parquet") if p.exists()]
px = C.load_prices(extra)
cal = C.sessions(px)
vix = C.vix_series(px).reindex(cal)
tabs = []
for f, ix in ((C.ST / "panel" / "spx_changes.csv", "SPX"), (C.ST / "panel" / "ndx_changes.csv", "NDX")):
    if f.exists():
        t = pd.read_csv(f)
        t["index"] = ix
        tabs.append(t)
T = pd.concat(tabs, ignore_index=True)
T["ticker"] = T["ticker"].astype(str).str.replace(".", "-", regex=False)
T["eff_date"] = pd.to_datetime(T["eff_date"], errors="coerce")
T["ann_date"] = pd.to_datetime(T["ann_date"], errors="coerce")


def last_session_before(d):
    i = cal.searchsorted(pd.Timestamp(d).normalize()) - 1
    return cal[i] if i >= 0 else pd.NaT


def ann_session(d, tm, ix):
    d = pd.Timestamp(d).normalize()
    i = cal.searchsorted(d)
    if i >= len(cal):
        return pd.NaT
    s = cal[i]
    late = False
    try:
        hh, mm = str(tm).split(":")[:2]
        late = int(hh) * 60 + int(mm) >= 16 * 60
    except Exception:
        late = ix == "NDX"  # Amendment 4 item 2: an untimed Nasdaq-100 release counts as after the close
    if s == d and late:
        return cal[i + 1] if i + 1 < len(cal) else pd.NaT
    return s


rows = []
for r in T.itertuples():
    if pd.isna(r.eff_date) or pd.isna(r.ann_date):
        continue
    if r.action == "add" and (str(getattr(r, "reason_category", "")) in NO_DEMAND
                              or str(getattr(r, "type", "")) == "spin_off_add"):  # Amendment 4 item 1
        continue
    d0 = last_session_before(r.eff_date)
    da = ann_session(r.ann_date, getattr(r, "ann_time_et", ""), r.index)
    if pd.isna(d0) or pd.isna(da) or da > d0:
        continue
    if d0 < pd.Timestamp("2022-01-03") or d0 > C.SPAN1:
        continue
    rows.append({"ticker": r.ticker, "event_type": f"{r.index.lower()}_{r.action}", "event_date": d0, "day_a": da,
                 "kind": getattr(r, "type", "")})
evt = pd.DataFrame(rows)
evt = evt[evt["ticker"].isin(set(px["ticker"]))].reset_index(drop=True)
print("events with prices", evt.event_type.value_counts().to_dict(), "of", len(rows))
panel = ev.build_panel(px, evt[["ticker", "event_type", "event_date"]], benchmark="QQQ", model="market",
                       days=(-30, 25), est_window="all", shrink="nk", shrink_k=60.0, episode_rule="day0")
meta = panel.meta.copy()
key = evt.set_index(["ticker", "event_type", "event_date"])["day_a"]
AR = ev.ar_matrix(panel, (-30, 25))


def car_a0(i):
    m = meta.loc[i]
    da = key.get((m["ticker"], m["event_type"], m["event_date"]))
    if da is None or pd.isna(da):
        return np.nan, np.nan
    a = int(cal.get_loc(da)) - int(m["i0"])
    if a < -30:
        return np.nan, a
    x = AR.loc[i, a:0]
    return (float(x.sum()) if x.notna().all() else np.nan), a


def entry_vix(i, a):
    j = int(meta.loc[i, "i0"]) + a - 1
    return float(vix.iloc[j]) if 0 <= j < len(vix) else np.nan


out = {}
for name, typ, sign in (("P2", "ndx_add", +1), ("P3", "spx_add", +1)):
    ids = meta.index[meta["event_type"] == typ]
    v, ev_v, aa = {}, {}, {}
    for i in ids:
        c, a = car_a0(i)
        v[i] = c
        aa[i] = a
        ev_v[i] = entry_vix(i, a) if np.isfinite(a) else np.nan
    v = pd.Series(v, dtype=float)
    res = C.episode_test(v, meta.loc[ids, "i0"], meta.loc[ids, "day0"], sign, k=5, entry_vix=pd.Series(ev_v),
                         label=f"{name} {typ} CAR[a,0]")
    res["a_sessions_median"] = float(np.nanmedian(list(aa.values()))) if aa else None
    out[name] = res
add_ids = meta.index[meta["event_type"].isin(["ndx_add", "spx_add"])]
v4 = ev.car(panel, 1, 10, ids=add_ids)
ev4 = pd.Series({i: entry_vix(i, 1) for i in add_ids})
out["P4"] = C.episode_test(v4, meta.loc[add_ids, "i0"], meta.loc[add_ids, "day0"], -1, k=5, entry_vix=ev4,
                           label="P4 pooled adds CAR[+1,+10]")
for nm, typ in (("del_spx_a0", "spx_delete"), ("del_ndx_a0", "ndx_delete")):
    ids = meta.index[meta["event_type"] == typ]
    if len(ids):
        v = pd.Series({i: car_a0(i)[0] for i in ids}, dtype=float)
        out[nm] = C.episode_test(v, meta.loc[ids, "i0"], meta.loc[ids, "day0"], -1, k=5, label=f"companion {typ} CAR[a,0]")
        v2 = ev.car(panel, 1, 10, ids=ids)
        out[nm.replace("a0", "post")] = C.episode_test(v2, meta.loc[ids, "i0"], meta.loc[ids, "day0"], +1, k=5,
                                                        label=f"companion {typ} CAR[+1,+10]")
SMP = C.ST / "results" / "tier1" / "samples"
SMP.mkdir(parents=True, exist_ok=True)
for typ in ("ndx_add", "spx_add", "ndx_delete", "spx_delete"):
    ids = meta.index[meta["event_type"] == typ]
    m = meta.loc[ids, ["ticker", "event_type", "event_date", "i0", "day0"]].copy()
    m["session_date"] = [cal[int(i)] for i in m["i0"]]
    m["day_a"] = [key.get((r.ticker, r.event_type, r.event_date)) for r in m.itertuples()]
    m.to_csv(SMP / f"{typ}.csv")
for k, v in out.items():
    C.save(k, v)
    keys = ("n_events", "n_episodes", "mean", "median", "t", "p_one", "p_wcb_one", "frac_against", "a_sessions_median")
    print(k, {x: (round(v[x], 4) if isinstance(v.get(x), float) else v.get(x)) for x in keys if x in v})
    for reg in ("calm", "volatile"):
        if reg in v:
            print("   ", reg, v[reg])
