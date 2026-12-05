"""Reported only: in-sample caveat numbers for the daily messages (audit of 2026-12-05: F19, F6, C3).

What it reads: ONLY v3's committed in-sample outputs, outputs/v3/market_fear_v3_insample.csv and
outputs/v3/stock_fear_v3_insample.csv.gz (v3's estimation window, sessions 2023-07-07 .. 2026-11-23).
It refuses (exit 2) if either file has a row dated after 2026-11-23, and it uses only sessions with values.
It imports the band thresholds (src/fearsignal/config.py) and the NYSE calendar (src/fearsignal/trading)
from the locked package, read-only.

What it writes: outputs/reports/caveats.json (sorted keys, indent 1, trailing newline; the same bytes on
every run). With --check it writes nothing and exits 1 when the committed file differs.

It computes no statistic of any declared read and no trigger. Every number describes the in-sample window
only: no prospective session enters, nothing is fitted or selected, and no number here may change a model, a
layer, a threshold or a sample. Each number is stored with its n, its window and its definition, and beside
the audit's figure where the audit gave one. The numbers are fixed: nothing here is updated with live
sessions (the never-aggregate rule, audit F2+F7 item E).

Usage:
  python research/reports/caveat_numbers.py            write outputs/reports/caveats.json
  python research/reports/caveat_numbers.py --check    compare with the committed file; write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fearsignal import scoring
from fearsignal.config import BANDS
from fearsignal.trading import calendar

ROOT = Path(__file__).resolve().parents[2]
MARKET = ROOT / "outputs" / "v3" / "market_fear_v3_insample.csv"
STOCK = ROOT / "outputs" / "v3" / "stock_fear_v3_insample.csv.gz"
OUT = ROOT / "outputs" / "reports" / "caveats.json"
LAST = pd.Timestamp("2026-11-23")     # v3's last in-sample session: no row after it is read
ACUTE = 2.0                           # P(acute or worse) = share of next-session M_pct >= 2.0 (CITED below)
EPISODE_GAP = 5                       # audit F20 item 3: days with M_pct >= 2 at most 5 sessions apart = one episode
HIGH_CLOSES = (2.3, 2.5)
TOP_K = 5
STANDOUT_Q = 0.10
SHOCK_NAMES = (5, 10, 20)
DP = 6                                # decimals kept for every float written
GROUPS = ("calm", "uneasy", "stressed", "acute or worse")
WORSE = ("acute fear", "panic")       # grouped as "acute or worse"
AUDIT = "audit estimate (2026-12-05)"

# Definitions this script relies on, read in the code (tests/test_reports.py checks each line still says so).
CITED = {
    "acute_threshold_guard": ("research/live/guard.py", 397,
                              '"p_next_acute_or_worse": float((nxt >= 2.0).mean())'),
    "acute_threshold_forecast": ("src/fearsignal/forecast.py", 101,
                                 '"p_next_acute_or_worse": float((nxt >= 2.0).mean())'),
    "bands": ("src/fearsignal/config.py", 47, "BANDS = ("),
    "band_function": ("src/fearsignal/scoring.py", 103, "def band(z: np.ndarray) -> np.ndarray:"),
    "q_next_definition": ("src/fearsignal/model.py", 142, "# P(x_{t+1} >= 3 | x_<=t), forecast made at t"),
    "tail_threshold": ("src/fearsignal/model.py", 18, "TAIL_THRESHOLD = 3.0"),
    "tail_event": ("src/fearsignal/model.py", 130,
                   "y = ((obs.kind == EXACT) & (obs.x >= threshold)) | (obs.kind == CENSORED)"),
    "x_definition": ("src/fearsignal/features.py", 7, "d_t     = max(ln(C^adj_{t-1} / L^adj_t), 0) / sigma_t"),
    "x_clip": ("src/fearsignal/features.py", 104, "x = np.where(ok, np.minimum(d, X_CLIP), np.nan)"),
    "x_clip_value": ("src/fearsignal/config.py", 43, "X_CLIP = 10.0"),
    "pairing_history": ("src/fearsignal/forecast.py", 70,
                        "pred = q.shift(1).where(x.notna()).sum(axis=1, min_count=1)"),
    "pairing_read": ("src/fearsignal/validate.py", 121, "sig.q_next[:-1]])  # aligned to the scored day"),
    "pairing_comment": ("src/fearsignal/evaluate.py", 146, "# q_next[t] forecasts day t+1; store it on the day it is scored"),
    "rounding_market": ("src/fearsignal/cli.py", 175, "mk.round(4).to_csv("),
    "rounding_stock": ("src/fearsignal/cli.py", 177, "st.assign(**st[num].round(4)).to_csv("),
}


class Refused(Exception):
    """An input this script may not read, or one whose layout breaks the stated alignment."""


def cite(*keys: str) -> str:
    return "; ".join(f"{CITED[k][0]}:{CITED[k][1]}" for k in keys)


def _f(v) -> float:
    return round(float(v), DP)


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def window(dates: pd.DatetimeIndex) -> dict:
    """The sessions a pooled number covers: origin days and the next sessions they forecast."""
    return {"origin_days": f"{dates[0].date()}..{dates[-2].date()}",
            "next_sessions": f"{dates[1].date()}..{dates[-1].date()}", "n_origin_days": int(len(dates) - 1)}


# --------------------------------------------------------------------------- inputs

def load(market_path: Path = MARKET, stock_path: Path = STOCK):
    """The two in-sample tables, refusing any row dated after LAST."""
    mk = pd.read_csv(market_path)
    st = pd.read_csv(stock_path, usecols=["date", "ticker", "x", "q_next"])
    mk["date"] = pd.to_datetime(mk["date"])
    st["date"] = pd.to_datetime(st["date"])
    for name, path, d in (("market", market_path, mk["date"]), ("stock", stock_path, st["date"])):
        late = d[d > LAST]
        if len(late):
            raise Refused(f"{_rel(path)} has {len(late)} row(s) dated after {LAST.date()} (the first: "
                          f"{late.min().date()}); this script reads v3's in-sample window only")
    inputs = {_rel(p): {"sha256": _sha(p), "rows": int(len(df)), "first_date": str(df["date"].min().date()),
                        "last_date": str(df["date"].max().date())}
              for p, df in ((market_path, mk), (stock_path, st))}
    m = mk.loc[mk["M_pct"].notna(), ["date", "M_pct", "band"]].sort_values("date").reset_index(drop=True)
    if m["date"].duplicated().any():
        raise Refused("the market file repeats a date")
    if st.duplicated(["date", "ticker"]).any():
        raise Refused("the stock file repeats a (date, ticker) row")
    st = st[np.isfinite(st["x"]) | np.isfinite(st["q_next"])]
    dates = pd.DatetimeIndex(m["date"])
    if not pd.DatetimeIndex(sorted(st["date"].unique())).equals(dates):
        raise Refused("the stock file's sessions differ from the market file's sessions with an M_pct")
    days = pd.bdate_range(dates[0], dates[-1])
    if not days[calendar.scheduled(days)].equals(dates):
        raise Refused("the sessions with values are not every NYSE session of the window, so the next row "
                      "would not always be the next session")
    if not (scoring.band(m["M_pct"].to_numpy(float)) == m["band"].to_numpy(object)).all():
        raise Refused("the market file's band column differs from config.BANDS applied to M_pct")
    return m, st, inputs


# --------------------------------------------------------------------------- the market file

def episodes(v: np.ndarray, level: float = ACUTE, gap: int = EPISODE_GAP) -> np.ndarray:
    """Episode number per session (-1 outside any): days with v >= level at most ``gap`` sessions apart
    share one episode. With level = 2 this is audit F20 item 3's rule, on the window's own sessions."""
    ep = np.full(len(v), -1)
    cur, last = -1, None
    for i in np.flatnonzero(v >= level):
        if last is None or i - last > gap:
            cur += 1
        ep[i] = cur
        last = i
    return ep


def _band_text() -> dict:
    out = {}
    for lo, hi, name in BANDS:
        out[name] = (f"M_pct < {hi}" if lo == -np.inf else f"M_pct >= {lo}" if hi == np.inf
                     else f"{lo} <= M_pct < {hi}")
    lo_worse = min(lo for lo, _, name in BANDS if name in WORSE)
    if lo_worse != ACUTE:
        raise Refused(f"the acute-fear band starts at {lo_worse}, not at the threshold {ACUTE}")
    out["acute or worse"] = f"M_pct >= {ACUTE} ({' and '.join(WORSE)})"
    return out


def market_numbers(m: pd.DataFrame) -> tuple[dict, dict]:
    v = m["M_pct"].to_numpy(float)
    dates = pd.DatetimeIndex(m["date"])
    ds = lambda i: str(dates[i].date())
    n = len(v)
    band = m["band"].to_numpy(object)
    grp = np.where(np.isin(band, WORSE), "acute or worse", band)
    ep = episodes(v)
    neps = int(ep.max() + 1)
    first = [int(np.flatnonzero(ep == e).min()) for e in range(neps)]
    last = [int(np.flatnonzero(ep == e).max()) for e in range(neps)]
    inspan = np.full(n, -1)
    for e in range(neps):
        inspan[first[e]:last[e] + 1] = e
    o = np.arange(n - 1)                       # origin days: every session with a next session in the window
    hit = v[1:] >= ACUTE                       # the next session's M_pct >= 2.0
    distinct = lambda a: int(len(set(int(e) for e in a if e >= 0)))
    W = window(dates)

    rows = {}
    for g in GROUPS:
        s = o[grp[:-1] == g]
        h = s[hit[s]]
        row = {"band": _band_text()[g], "n_origin_days": int(len(s)), "k_next_acute_or_worse": int(len(h)),
               "p_next_acute_or_worse": _f(len(h) / len(s)) if len(s) else None,
               "origin_days_in_an_episode_span": int((inspan[s] >= 0).sum()),
               "episodes_among_origin_days": distinct(inspan[s]),
               "episodes_among_next_sessions_hit": distinct(ep[h + 1])}
        if g == "acute or worse":
            row["members"] = {b: {"n_origin_days": int((band[s] == b).sum()),
                                  "k_next_acute_or_worse": int((band[h] == b).sum())} for b in WORSE}
        rows[g] = row

    high = {}
    for thr in HIGH_CLOSES:
        s = o[v[o] >= thr]
        h = s[hit[s]]
        high[f"closes_ge_{thr}"] = {
            "definition": f"origin days with M_pct >= {thr}; k = next sessions with M_pct >= {ACUTE}",
            "window": W, "n_origin_days": int(len(s)), "k_next_acute_or_worse": int(len(h)),
            "share": _f(len(h) / len(s)) if len(s) else None,
            "episodes_among_origin_days": distinct(ep[s]), "episodes_among_next_sessions_hit": distinct(ep[h + 1]),
            "last_session_left_out": bool(v[-1] >= thr),
            "days": [{"date": ds(i), "m_pct": _f(v[i]), "next_session": ds(i + 1), "next_m_pct": _f(v[i + 1]),
                      "next_acute_or_worse": bool(hit[i]), "episode": int(ep[i]) + 1} for i in s]}

    worse = o[grp[:-1] == "acute or worse"]
    ep1 = episodes(v, level=1.0)
    five = worse[worse + 5 <= n - 1]
    joined = [{"episodes": [e + 1, e + 2], "last_day_of_first": ds(last[e]), "first_day_of_second": ds(first[e + 1]),
               "sessions_apart": int(first[e + 1] - last[e]),
               "sessions_between_below_1": [ds(i) for i in range(last[e] + 1, first[e + 1]) if v[i] < 1.0]}
              for e in range(neps - 1) if ep1[last[e]] == ep1[first[e + 1]]]
    variants = {
        "episodes_as_runs_of_m_pct_ge_1": {
            "rule": "days with M_pct >= 1 at most 5 sessions apart form one episode (not F20's rule; shown only "
                    "to explain the audit's episode counts)",
            "acute_or_worse_origin_days": distinct(ep1[worse]),
            **{f"closes_ge_{thr}": distinct(ep1[o[v[o] >= thr]]) for thr in HIGH_CLOSES},
            "f20_episodes_it_joins": joined},
        "acute_or_worse_origins_with_five_later_sessions": {
            "definition": "acute-or-worse origin days followed by at least five sessions in the window; episodes "
                          "by F20's rule",
            "n_origin_days": int(len(five)), "last_origin_day": ds(int(five[-1])) if len(five) else None,
            "episodes": distinct(ep[five])}}

    out = {
        "episode_rule": {
            "rule": f"days with M_pct >= {ACUTE} at most {EPISODE_GAP} sessions apart form one episode (audit F20 "
                    "item 3), on the window's sessions; a day below 2.0 is in an episode's span when it falls on or "
                    "between the episode's first and last day",
            "n_episodes": neps, "sessions": f"{dates[0].date()}..{dates[-1].date()}",
            "episodes": [{"episode": e + 1, "first": ds(first[e]), "last": ds(last[e]),
                          "days_m_pct_ge_2": int((ep == e).sum())} for e in range(neps)]},
        "band_transition": {
            "definition": f"P(acute or worse next session) = share of origin days whose next session has M_pct >= "
                          f"{ACUTE} (the event research/live/guard.py publishes as p_next_acute_or_worse), by the "
                          "origin day's band (the market file's band column); unsmoothed counts",
            "threshold_source": cite("acute_threshold_guard", "acute_threshold_forecast"),
            "bands_from_code": {**_band_text(), "source": cite("bands", "band_function")},
            "window": W,
            "rows": rows,
            "episodes_note": "episodes_among_origin_days counts the episodes whose span holds at least one of the "
                             "band's origin days: under F20's rule only days with M_pct >= 2 are members, so calm "
                             "and uneasy origin days are in none; episodes_among_next_sessions_hit counts the "
                             "episodes the k next sessions belong to"},
        "after_high_closes": high,
    }
    return out, variants


# --------------------------------------------------------------------------- the stock file

def _auc(q: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties."""
    pos = y == 1
    P, N = int(pos.sum()), int((~pos).sum())
    r = rankdata(q)
    return float((r[pos].sum() - P * (P + 1) / 2) / (P * N))


def stock_numbers(st: pd.DataFrame, m: pd.DataFrame) -> tuple[dict, dict]:
    dates = pd.DatetimeIndex(m["date"])
    q = st.pivot(index="date", columns="ticker", values="q_next").reindex(dates)
    x = st.pivot(index="date", columns="ticker", values="x").reindex(index=dates, columns=q.columns)
    Q, X = q.to_numpy(float), x.to_numpy(float)          # columns: tickers in sorted order
    Y = np.where(np.isfinite(X), (X >= 3.0).astype(float), np.nan)
    qo, yf = Q[:-1], Y[1:]                               # q_next on origin t, x >= 3 on the next session
    ok = np.isfinite(qo) & np.isfinite(yf)
    edge = ok & (X[1:] == 3.0)                           # stored as exactly 3.0000: unrounded x in [2.99995, 3.00005)
    at3 = [{"origin": str(dates[i].date()), "forecast_session": str(dates[i + 1].date()), "ticker": str(q.columns[j])}
           for i, j in zip(*np.nonzero(edge))]
    T = len(dates)
    W = window(dates)
    all_rate = float(yf[ok].mean())

    picks = np.zeros_like(ok)
    left = 0
    for t in range(T - 1):
        have = np.flatnonzero(np.isfinite(Q[t]))
        top = have[np.argsort(-Q[t, have], kind="stable")[:TOP_K]]   # ties: ticker order
        left += int((~np.isfinite(Y[t + 1, top])).sum())
        picks[t, top] = True
    pk = picks & ok
    top5 = {"definition": f"each origin day's {TOP_K} names with the highest q_next (ties by ticker), scored on the "
                          "forecast session; pooled over origin days",
            "window": W, "n_name_days": int(pk.sum()), "picks_without_an_outcome": left,
            "hits": int(yf[pk].sum()), "mean_q_next": _f(qo[pk].mean()), "realized_rate": _f(yf[pk].mean()),
            "realized_over_stated": _f(yf[pk].sum() / qo[pk].sum()),
            "all_pairs_rate": _f(all_rate), "realized_rate_over_all_pairs_rate": _f(yf[pk].mean() / all_rate)}

    day_mean = np.nanmean(Q, axis=1)
    med = float(np.median(day_mean))
    quiet = day_mean[:-1] < med
    sel = ok & quiet[:, None] & (qo >= STANDOUT_Q)
    standouts = {"definition": f"q_next >= {STANDOUT_Q:.2f} on origin days whose day-mean q_next (over the day's names) "
                               "is below its median over the window's sessions; realized over stated on the forecast "
                               "session",
                 "window": W, "median_day_mean_q_next": _f(med), "sessions_in_median": int(T),
                 "quiet_origin_days": int(quiet.sum()), "origin_days_with_a_standout": int(sel.any(axis=1).sum()),
                 "n_stock_days": int(sel.sum()), "hits": int(yf[sel].sum()), "mean_q_next": _f(qo[sel].mean()),
                 "realized_rate": _f(yf[sel].mean()), "realized_over_stated": _f(yf[sel].sum() / qo[sel].sum())}

    count = np.nansum(Y, axis=1)                         # names at x >= 3 on each session
    real = np.where(ok, yf, 0.0).sum(axis=1)             # realized count on the forecast session (paired names)
    sq = np.where(ok, qo, 0.0).sum(axis=1)               # sum of their q_next
    shock = {"definition": "sessions right after a shock day: origin days with at least K names at x >= 3; on each "
                           "one's forecast session, realized count over sum(q_next) of the names with both, pooled "
                           "(ratio of sums). Strata are defined at the origin only (audit conflict C3); no stratum "
                           "uses the forecast session's own outcome",
             "window": W,
             "all_sessions": {"n_sessions": int(T - 1), "realized": int(real.sum()), "sum_q_next": _f(sq.sum()),
                              "realized_over_sum_q": _f(real.sum() / sq.sum())}}
    for K in SHOCK_NAMES:
        s = np.flatnonzero(count[:-1] >= K)
        shock[f"after_ge_{K}_names"] = {"n_sessions": int(len(s)), "realized": int(real[s].sum()),
                                        "sum_q_next": _f(sq[s].sum()),
                                        "realized_over_sum_q": _f(real[s].sum() / sq[s].sum())}

    aucs, w_pair, w_event = [], [], []
    for t in range(T - 1):
        yy, qq = yf[t, ok[t]], qo[t, ok[t]]
        P = int(yy.sum())
        N = len(yy) - P
        if P and N:
            aucs.append(_auc(qq, yy))
            w_pair.append(P * N)
            w_event.append(P)
    aucs = np.asarray(aucs)
    auc = {"definition": "per forecast session, the AUC of q_next for x >= 3 among names with both (ties count "
                         "one half); averaged over sessions with at least one hit and one non-hit, each session "
                         "weighted equally",
           "window": W, "n_days": int(len(aucs)), "mean_auc": _f(aucs.mean())}

    band_o = m["band"].to_numpy(object)[:-1]
    calm = ok & (band_o == "calm")[:, None] & (qo >= STANDOUT_Q)
    variants = {
        "standouts_on_calm_band_origin_days": {
            "definition": f"q_next >= {STANDOUT_Q:.2f} on origin days in the calm band (M_pct < 1), realized over stated "
                          "(not this file's quiet-day definition; shown only beside the audit's wording)",
            "n_stock_days": int(calm.sum()), "origin_days": int(calm.any(axis=1).sum()), "hits": int(yf[calm].sum()),
            "realized_over_stated": _f(yf[calm].sum() / qo[calm].sum())},
        "within_day_auc_weighted": {
            "definition": "the same daily AUCs weighted by hit x non-hit pairs, or by hits (not the requested "
                          "equal-weight mean; shown only beside the audit's 'about 0.6')",
            "pair_weighted": _f(np.average(aucs, weights=w_pair)),
            "hit_weighted": _f(np.average(aucs, weights=w_event))}}

    out = {"alignment": {
        "statement": "a row's q_next (date d, the origin) is v3's probability that the ticker's low on the next "
                     "session in the file (the next NYSE session: every session of the window is a row) is at least "
                     "3 own-sigmas below d's close. It is paired with x on that next session for the same ticker; a "
                     "pair needs q_next on d and x on the next session. The last session (2026-11-23) is an origin "
                     "with no forecast session in the window",
        "q_next_source": cite("q_next_definition", "pairing_comment"),
        "pairing_source": cite("pairing_history", "pairing_read"),
        "event": "x >= 3, where x = min(d, 10) and d = max(ln(previous adjusted close / adjusted low), 0) / sigma "
                 "(sigma: 1.4826 x the median |log return| of the previous 126 sessions). The read takes its event "
                 "(an exact x >= 3, or a censored d >= 10 stored as x = 10) on the unrounded x. The files store x "
                 "rounded to 4 decimals, so the two events are the same except where a stored x is exactly 3.0000: "
                 "its unrounded x lies in [2.99995, 3.00005), and the read does not count it when it is below 3 "
                 "(x_at_threshold lists the paired stock-days stored so)",
        "x_at_threshold": {
            "definition": "paired stock-days whose stored x on the forecast session is exactly 3.0000. Each is a hit "
                          "here but may not be one in the read, so a hit count here may exceed the read's by up to "
                          "n_pairs, and the rates and daily AUCs built on those hits may differ in the same way",
            "n_pairs": int(edge.sum()), "pairs": at3},
        "event_source": cite("tail_threshold", "tail_event", "x_definition", "x_clip", "x_clip_value"),
        "rounding": "the files store q_next, x and M_pct rounded to 4 decimals",
        "rounding_source": cite("rounding_market", "rounding_stock"),
        "n_pairs": int(ok.sum()), "n_origin_days": int(T - 1), "tickers": int(Q.shape[1])},
        "top5": top5, "quiet_day_standouts": standouts, "after_shock_days": shock, "within_day_auc": auc}
    return out, variants


# --------------------------------------------------------------------------- the audit's figures

def comparison(mkt: dict, stk: dict, var: dict) -> list[dict]:
    rows = mkt["band_transition"]["rows"]
    hc = mkt["after_high_closes"]
    sh = stk["after_shock_days"]
    vm, vs = var["market"], var["stock"]
    b = lambda g: f"{rows[g]['p_next_acute_or_worse']} ({rows[g]['k_next_acute_or_worse']} of {rows[g]['n_origin_days']})"
    agree = lambda ok: "agrees" if ok else "disagrees"
    out = []

    def add(item, audit, here, verdict, why=None):
        key = "cause" if verdict == "disagrees" else "note"
        out.append({"item": item, "audit": f"{audit} [{AUDIT}]", "here": here, "verdict": verdict,
                    **({key: why} if why else {})})

    for g, txt, p, n in (("calm", "calm 0.004 on 715 days", 0.004, 715), ("uneasy", "uneasy 0.04 on 78", 0.04, 78),
                         ("stressed", "stressed 0.17 on 36", 0.17, 36),
                         ("acute or worse", "acute or panic 0.40 on 20 days", 0.40, 20)):
        r = rows[g]
        same = r["n_origin_days"] == n and round(r["p_next_acute_or_worse"], len(str(p).split(".")[1])) == p
        add(f"F19 band table: {g}", txt, b(g), agree(same))
    e_here = rows["acute or worse"]["episodes_among_origin_days"]
    alt = vm["episodes_as_runs_of_m_pct_ge_1"]
    five = vm["acute_or_worse_origins_with_five_later_sessions"]
    split = "; ".join(f"{j['last_day_of_first']} and {j['first_day_of_second']} are {j['sessions_apart']} sessions "
                      f"apart, with M_pct below 1 only on {', '.join(j['sessions_between_below_1']) or 'no session'} "
                      f"between them" for j in alt["f20_episodes_it_joins"])
    add("F19 band table: episodes behind acute or worse", "6 episodes",
        f"{e_here} episodes (F20 rule)", agree(e_here == 6),
        None if e_here == 6 else
        f"F20 item 3's rule (days with M_pct >= 2 at most 5 sessions apart) keeps apart alerts that runs of "
        f"M_pct >= 1 join ({split}). Either of two departures from F20's rule gives the audit's figure here: "
        f"episodes as runs of M_pct >= 1 at most 5 sessions apart ({alt['acute_or_worse_origin_days']}), or only "
        f"the {five['n_origin_days']} origin days with five later sessions in the window (through "
        f"{five['last_origin_day']}; {five['episodes']} episodes by F20's rule)")
    for thr, (k, n) in ((2.3, (4, 10)), (2.5, (3, 6))):
        h = hc[f"closes_ge_{thr}"]
        add(f"F19 after closes >= {thr}", f"the next session stayed >= 2 {k} times in {n}",
            f"{h['k_next_acute_or_worse']} of {h['n_origin_days']}",
            agree((h["k_next_acute_or_worse"], h["n_origin_days"]) == (k, n)))
    h = hc["closes_ge_2.3"]
    add("F19 after closes >= 2.3: episodes", "4 episodes",
        f"the {h['n_origin_days']} closes fall in {h['episodes_among_origin_days']} episodes (F20 rule); the "
        f"{h['k_next_acute_or_worse']} sessions that stayed >= 2 fall in {h['episodes_among_next_sessions_hit']}",
        agree(h["episodes_among_origin_days"] == 4),
        None if h["episodes_among_origin_days"] == 4 else
        f"F20's rule keeps apart alerts that runs of M_pct >= 1 join ({split}); with runs of M_pct >= 1 the "
        f"{h['n_origin_days']} closes fall in {alt['closes_ge_2.3']} episodes")
    for K, txt, val in ((10, "1.27x on n=83 after >= 10-name shock days", (1.27, 83)), (5, "1.13x at >= 5", (1.13, None)),
                        (20, "1.50x at >= 20", (1.50, None))):
        s = sh[f"after_ge_{K}_names"]
        same = round(s["realized_over_sum_q"], 2) == val[0] and (val[1] is None or s["n_sessions"] == val[1])
        add(f"C3 sessions after >= {K}-name shock days", txt,
            f"{round(s['realized_over_sum_q'], 4)}x on n={s['n_sessions']}", agree(same))
    t5 = stk["top5"]
    add("F6 top 5 names: realized over stated", "about 0.7x their q in sample",
        f"{round(t5['realized_over_stated'], 4)}x ({t5['n_name_days']} name-days, {t5['window']['n_origin_days']} origin days)",
        agree(round(t5["realized_over_stated"], 1) == 0.7))
    rr = t5["realized_rate_over_all_pairs_rate"]
    add("F6 top 5 names: hit rate over the average rate", "top 5 hit about twice the average rate",
        f"{round(rr, 2)}x ({t5['realized_rate']} against {t5['all_pairs_rate']})",
        "agrees" if round(rr, 1) == 2.0 else "disagrees",
        None if round(rr, 1) == 2.0 else f"{round(rr, 2)}x rounds to {round(rr, 1)}, not 2: 'about twice' overstates it")
    so = stk["quiet_day_standouts"]
    vc = vs["standouts_on_calm_band_origin_days"]
    add("F6 quiet-day standouts: realized over stated", "about half",
        f"{round(so['realized_over_stated'], 4)} ({so['n_stock_days']} stock-days on {so['origin_days_with_a_standout']} "
        f"of {so['quiet_origin_days']} quiet origin days; {so['hits']} hits)",
        agree(round(so["realized_over_stated"], 1) == 0.5),
        f"definitions differ but agree: quiet here = day-mean q_next below its window median; the audit's evidence "
        f"used q >= 0.10 at a calm origin, which gives {round(vc['realized_over_stated'], 4)} here")
    a = stk["within_day_auc"]
    w = vs["within_day_auc_weighted"]
    add("F6 within-day AUC", "about 0.6", f"{round(a['mean_auc'], 4)} (equal-weight mean over {a['n_days']} days)",
        "agrees at the audit's precision" if round(a["mean_auc"], 1) == 0.6 else "disagrees",
        f"{round(a['mean_auc'], 2)} at two decimals; weighting each day by its hit x non-hit pairs gives "
        f"{round(w['pair_weighted'], 4)}, by its hits {round(w['hit_weighted'], 4)}")
    return out


# --------------------------------------------------------------------------- the file

def build(market_path: Path = MARKET, stock_path: Path = STOCK) -> dict:
    m, st, inputs = load(market_path, stock_path)
    mkt, vm = market_numbers(m)
    stk, vs = stock_numbers(st, m)
    var = {"market": vm, "stock": vs}
    dates = pd.DatetimeIndex(m["date"])
    return {
        "what": "Reported-only caveat numbers for the daily messages, from v3's in-sample files (audit of "
                "2026-12-05: F19's band table, F20 item 3's episode rule, C3's origin-defined shock strata, F6's "
                "at-risk numbers). Not a test, a trigger or a read statistic; fixed, never updated with live "
                "sessions.",
        "generated_by": "research/reports/caveat_numbers.py",
        "inputs": inputs,
        "window": {"first_session": str(dates[0].date()), "last_session": str(dates[-1].date()),
                   "sessions_with_values": int(len(dates)), "origin_days": int(len(dates) - 1),
                   "calendar": "every NYSE session of the window is a row (fearsignal.trading.calendar.scheduled), "
                               "so the next row is the next session",
                   "refuses_rows_after": str(LAST.date())},
        "market": mkt,
        "at_risk": stk,
        "variants_for_comparison": var,
        "comparison_with_audit": comparison(mkt, stk, var),
    }


def render(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed file; write nothing")
    ap.add_argument("--market", default=str(MARKET), help=argparse.SUPPRESS)
    ap.add_argument("--stock", default=str(STOCK), help=argparse.SUPPRESS)
    ap.add_argument("--out", default=str(OUT), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    try:
        text = render(build(Path(a.market), Path(a.stock)))
    except Refused as e:
        print(f"caveat_numbers refuses: {e}", file=sys.stderr)
        return 2
    out = Path(a.out)
    if a.check:
        same = out.exists() and out.read_text() == text
        print(f"{_rel(out)} {'matches' if same else 'differs from'} what the inputs give")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {_rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
