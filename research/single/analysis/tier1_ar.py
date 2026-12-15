"""Tier-1 abnormal-return tests on the IPO panel: P1 (lock-up), P5 (initiation), P6 (first earnings).

python -I tier1_ar.py
Needs STUDY/data/earnings_nasdaq_2021_2027.parquet (reaction days for the P1 exclusion and P6 dates).
"""
from __future__ import annotations

import re
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import events as ev  # noqa: E402

VERIFIED = {"exact", "computed"}
ROBUST_EXTRA = {"computed_closing_assumed", "computed_from_inferred_prospectus_date", "inferred", "approx"}

px = C.load_prices()
cal = C.sessions(px)
vix = C.vix_series(px).reindex(cal)
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[ipos["ticker"] != "ANT"].copy()
ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
lk = pd.read_csv(C.ST / "panel" / "lockups.csv")
lk = lk[lk["ticker"] != "ANT"].copy()
lk["release_date"] = pd.to_datetime(lk["release_date"], errors="coerce")


def next_session(d):
    i = cal.searchsorted(pd.Timestamp(d).normalize())
    return cal[i] if i < len(cal) else pd.NaT


# ------------------------------------------------------------------ earnings reaction sessions
react_by, _estats = C.earnings_reaction_sessions(px, cal)   # Amendment 5 timing rule
_vol = px.set_index(["ticker", "date"])["volume"]
_vol = _vol[~_vol.index.duplicated()]
print("earnings rule", _estats)

# ------------------------------------------------------------------ events
rows = []
for r in ipos.itertuples():
    rows.append((r.ticker, "listing", r.first_trade_date, np.nan, r.tier))
    if r.tier == "primary" and isinstance(r.quiet_end_first_business_day, str):
        rows.append((r.ticker, "initiation", pd.Timestamp(r.quiet_end_first_business_day), np.nan, r.tier))
    # first earnings reaction: filing time stamp if present, else the first scan report after the first trade
    fe = pd.NaT
    if isinstance(r.first_earnings_release, str) and r.first_earnings_release.strip():
        txt = r.first_earnings_release
        m = re.search(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{1,2}:\d{2}))?", txt)
        ts = pd.Timestamp(m.group(1) + (" " + m.group(2) if m.group(2) else ""))
        s = next_session(ts.normalize())
        if m.group(2):
            if ts.hour >= 16 and s == ts.normalize():
                s = cal[cal.get_loc(s) + 1]
        elif s == ts.normalize() and cal.get_loc(s) + 1 < len(cal):
            # date without a time: Amendment 5, rule 3 (the higher-volume session of the date and the next)
            n1 = cal[cal.get_loc(s) + 1]
            v0 = _vol.get((r.ticker, s), np.nan); v1 = _vol.get((r.ticker, n1), np.nan)
            if np.isfinite(v0) and np.isfinite(v1) and v1 > v0:
                s = n1
        fe = s
    else:
        cand = [x for x in react_by.get(r.ticker, []) if x > r.first_trade_date + pd.Timedelta(days=20)]
        fe = cand[0] if cand else pd.NaT
    if r.tier == "primary" and pd.notna(fe):
        rows.append((r.ticker, "first_earnings", fe, np.nan, r.tier))
L0 = lk[lk["event_class"] == "lockup_release"].copy()
ipo_sh = ipos.set_index("ticker")
for r in L0.itertuples():
    if pd.isna(r.release_date):
        continue
    if r.date_status in VERIFIED or r.date_status in ROBUST_EXTRA:
        rows.append((r.ticker, "lockup" if r.date_status in VERIFIED else "lockup_assumed", r.release_date,
                     r.Index, r.tier))
evt = pd.DataFrame(rows, columns=["ticker", "event_type", "event_date", "lk_row", "tier"])
evt = evt[(evt["event_date"] >= pd.Timestamp("2022-01-03")) & (evt["event_date"] <= C.SPAN1)]
evt = evt[evt["ticker"].isin(px["ticker"].unique())].reset_index(drop=True)
# several lock-up rows of one name on one date (e.g. two holder groups) are one event; the dose sums their shares
_nd = len(evt)
evt = evt.drop_duplicates(["ticker", "event_type", "event_date"]).reset_index(drop=True)
print("same-day duplicate events merged:", _nd - len(evt))

panel = ev.build_panel(px, evt[["ticker", "event_type", "event_date"]],
                       benchmark="QQQ", model="market", days=(-30, 25), est_window="all", shrink="nk",
                       shrink_k=60.0, episode_rule="day0")
meta = panel.meta.copy()
print("placed", meta["event_type"].value_counts().to_dict(), "dropped", len(panel.dropped))


def entry_vix(ids, a):
    out = {}
    for i in ids:
        j = int(meta.loc[i, "i0"]) + a - 1
        out[i] = float(vix.iloc[j]) if 0 <= j < len(vix) else np.nan
    return pd.Series(out)


def run(name, typ, a, b, sign, ids=None, extra=None):
    ids = meta.index[meta["event_type"] == typ] if ids is None else ids
    v = ev.car(panel, a, b, ids=ids)
    res = C.episode_test(v, meta.loc[ids, "i0"], meta.loc[ids, "day0"], sign, k=5,
                         entry_vix=entry_vix(ids, a), label=f"{name} {typ} CAR[{a},{b}]")
    if extra:
        res.update(extra)
    return res, v


out = {}
# ---- P1: verified, primary tier, no earnings reaction inside [-5, +1]
lk_ids = meta.index[(meta["event_type"] == "lockup")]
tier_of = evt.set_index(["ticker", "event_type", "event_date"])["tier"]
prim, earn_in = [], []
for i in lk_ids:
    m = meta.loc[i]
    tk, i0 = m["ticker"], int(m["i0"])
    if tier_of.get((tk, "lockup", m["event_date"]), None) != "primary":
        continue
    win = set(cal[max(0, i0 - 5): i0 + 2])
    (earn_in if any(x in win for x in react_by.get(tk, [])) else prim).append(i)
out["P1"], v1 = run("P1", "lockup", -5, 1, -1, ids=pd.Index(prim))
out["P1_companion_earnings_in_window"], _ = run("P1c", "lockup", -5, 1, -1, ids=pd.Index(earn_in))
out["P1_companion_post_2_10"], _ = run("P1p", "lockup", 2, 10, -1, ids=pd.Index(prim))
# robustness: primary + secondary, verified + assumed dates, no earnings in window
rob = []
for i in meta.index[meta["event_type"].isin(["lockup", "lockup_assumed"])]:
    m = meta.loc[i]
    win = set(cal[max(0, int(m["i0"]) - 5): int(m["i0"]) + 2])
    if not any(x in win for x in react_by.get(m["ticker"], [])):
        rob.append(i)
out["P1_robust_all_tiers_dates"], _ = run("P1r", "lockup", -5, 1, -1, ids=pd.Index(rob))
# dose: shares released / tradable before (IPO shares incl. option + earlier releases)
dose = {}
for i in prim:
    m = meta.loc[i]
    rr = lk.loc[int(evt.loc[(evt.ticker == m["ticker"]) & (evt.event_date == m["event_date"]) &
                            (evt.event_type == "lockup"), "lk_row"].iloc[0])]
    _same = lk[(lk.ticker == m["ticker"]) & (lk.event_class == "lockup_release") & (lk.release_date == m["event_date"])]
    _sh = float(_same["shares_released"].fillna(0).sum())
    if not np.isfinite(_sh) or _sh <= 0:
        continue
    ip = ipo_sh.loc[m["ticker"]]
    base = float(ip["shares_offered_base"] or 0) + float(ip["shoe_shares"] or 0)
    prev = lk[(lk.ticker == m["ticker"]) & (lk.event_class == "lockup_release") & (lk.release_date < m["event_date"])]
    base += float(prev["shares_released"].fillna(0).sum())
    if base > 0:
        dose[i] = _sh / base
dz = pd.Series(dose)
if len(dz) >= 5:
    import statsmodels.api as sm
    yy = v1.reindex(dz.index)
    _ok = yy.notna() & np.isfinite(dz)
    yy, dz = yy[_ok], dz[_ok]
    # PREREG section 2: episode-clustered standard errors (Amendment 1 item 5 episodes)
    _epi = C.nonchain_episodes(meta.loc[dz.index, "i0"].to_numpy(), 5)
    for gname, g in (("identity", dz), ("sqrt", np.sqrt(dz))):
        X = sm.add_constant(g.to_numpy(float))
        f = sm.OLS(yy.to_numpy(float), X).fit(cov_type="cluster", cov_kwds={"groups": _epi})
        out.setdefault("P1_dose", {})[gname] = {"n": int(f.nobs), "a": float(f.params[0]), "b": float(f.params[1]),
                                               "t_b": float(f.tvalues[1]), "dose_min": float(dz.min()),
                                               "dose_max": float(dz.max()), "dose_median": float(dz.median()),
                                               "n_episodes": int(len(set(_epi))), "se": "episode-clustered"}
# ---- P5 initiation CAR[-5, 0]; companion [+1, +10]
out["P5"], _ = run("P5", "initiation", -5, 0, +1)
out["P5_companion_post_1_10"], _ = run("P5p", "initiation", 1, 10, +1)
# ---- P6 first earnings CAR[-5, -1]; companion |AR0| / median |AR|
out["P6"], _ = run("P6", "first_earnings", -5, -1, +1)
ids6 = meta.index[meta["event_type"] == "first_earnings"]
ar0 = ev.car(panel, 0, 0, ids=ids6).abs()
out["P6_companion_abs_ar0"] = {"n": int(ar0.notna().sum()), "median_abs_ar0": float(ar0.median()),
                               "mean_abs_ar0": float(ar0.mean())}
# event-time profile: mean AR and AR variance by day relative to the pre-window [-30,-11] (forecast input, not a test)
_AR = ev.ar_matrix(panel, (-30, 25))
def _profile(ids, name):
    A = _AR.loc[list(ids)]
    epi = C.nonchain_episodes(meta.loc[list(ids), "i0"].to_numpy(), 5)
    pre = A.loc[:, -30:-11]
    base_var = float(np.nanmean(pre.to_numpy() ** 2))
    prof = {}
    for d in range(-10, 11):
        x = pd.DataFrame({"v": A[d].to_numpy(), "ep": epi}).dropna()
        em = x.groupby("ep")["v"].mean()
        prof[d] = {"mean": float(em.mean()), "se": float(em.std(ddof=1) / np.sqrt(len(em))) if len(em) > 1 else None,
                   "var_ratio": float(np.mean(x["v"].to_numpy() ** 2) / base_var), "n": int(len(x))}
    C.save(f"{name}_var_profile", {"base_daily_sd": float(np.sqrt(base_var)), "days": prof})
_profile(prim, "P1")
_profile(meta.index[meta["event_type"] == "first_earnings"], "P6")
_profile(meta.index[meta["event_type"] == "initiation"], "P5")
SMP = C.ST / "results" / "tier1" / "samples"
SMP.mkdir(parents=True, exist_ok=True)
def _dump(name, ids):
    m = meta.loc[list(ids), ["ticker", "event_type", "event_date", "i0", "day0"]].copy()
    m["session_date"] = [cal[int(i)] for i in m["i0"]]
    m.to_csv(SMP / f"{name}.csv")
_dump("P1", prim); _dump("P1_robust", rob); _dump("P1_earn_in", earn_in)
_dump("P5", meta.index[meta["event_type"] == "initiation"]); _dump("P6", meta.index[meta["event_type"] == "first_earnings"])
pd.Series(dose).rename("dose").to_csv(SMP / "P1_dose.csv")
for k, v in out.items():
    C.save(k, v)
for k, v in out.items():
    keys = ("n_events", "n_episodes", "mean", "median", "t", "p_one", "p_wcb_one", "p_sign_one", "frac_against")
    print(k, {x: (round(v[x], 4) if isinstance(v.get(x), float) else v.get(x)) for x in keys if x in v})
    for reg in ("calm", "volatile"):
        if reg in v:
            print("   ", reg, v[reg])
    if k == "P1_dose":
        print("   ", v)
