"""Guards around model 1's live path (docs/LIVE.md, "Guards").

src/fearsignal is not changed: the prospective lock pins its tree (config/trading_prospective.json).
This module calls the package's own loader, the frozen v3 filter and the forecast functions, and
adds these guards, declared on 2026-12-01 before any session they can change was seen (the
session rules and the timing and provenance rules were tightened the same day, after the
verification review, before the first forecast written by this module):

1. Gap mask. x is the drawdown to the low from the stock's last VALID close (features.py). When a
   vendor misses a stock's bars, the next bar's x spans several sessions, and the frozen filter reads
   it as one session's drawdown. SNDK's 2026-11-27 bar spanned five sessions. In v3's estimation
   window P(x >= 3) is 3.4% for a one-session x, 7.8% for two sessions and 17% for five.
   - A stock-day after 2026-11-23 whose previous valid bar is not the previous live session is set
     to MISSING (x, its kind, d and r) before the frozen filter runs. Live sessions are the NYSE's
     scheduled sessions minus the closures declared in config/live_closures.json (livecal.py).
   - In v3's estimation window no eligible stock-day spans more than one session (0 of 109,216),
     so the in-sample state is unchanged; gap_mask reports any in-sample gap it finds.
   - The stock's close on that day stays valid, so the next session's x is a one-session drawdown.
   - sigma's 126-return window keeps the multi-session return. It is one of 126 values inside a
     median.
2. Sessions. After 2026-11-23, rows on a date that is no live session (a vendor placeholder on a
   holiday or a weekend, or any row on a declared closure) are dropped before anything is computed,
   and listed. The forecast, the score and the check refuse a panel:
   - in which a live session inside it has no bar for any name, or usable bars for fewer than 90%
     of the names listed around it;
   - in which a live session after 2026-11-23 looks like a closure filled with placeholder bars
     (half or more of the names with a bar closed exactly at their previous close);
   - in which a declared closure has traded bars: the declaration is wrong, and is withdrawn in
     config/live_closures.json. Traded means more than 10% of the names listed closed away from their
     previous close or, when the date is the latest of a Robinhood panel's own bars (gap-fill bars
     dropped), any name did: Robinhood publishes a session name by name, so a save can hold its latest
     date for a few names. Once a later session is published the date is complete (rh_served_through
     assumes the same) and the 10% rule applies, so one stray bar cannot block a real closure for good;
   - in which v3's estimation window holds a date that is no session, or a stock-day whose previous
     valid bar is not the previous session (0 of 109,216 when declared): the in-sample state never
     changes silently.
   The fix is to refetch the bars (a Robinhood session still being published: call again later) or,
   when the exchange's own record shows it was closed, to declare the closure.
3. Range guards. forecast.count_forecast (model mean within +-25%) and forecast.market_forecast
   (M_pct within +-0.30) have no minimum sample. Beyond the history's extremes they raise, and near
   them they publish degenerate ranges (11-27's market forecast used 12 days and published
   P(calm within 5) = 0). Where a window holds fewer than K = 40 usable days:
   - count: the 40 days nearest by |log model mean|, their counts scaled by the ratio of model means
     and capped at the number of stocks forecast;
   - market: the 40 days nearest by |M_pct - m|, their paths re-centred on today's M_pct
     (m + M[i+h] - M[i]) and kept inside M_pct's attainable range [m_map z0, Z_CLIP] = [-3.24, 6].
   Where a window holds at least 40 days the published numbers are the frozen functions' own.
   Each forecast section is computed on its own, so one failure no longer loses the whole file.
4. Timing and source. A forecast is written before its target session opens (09:30 New York) and
   records made_at_utc, the time it was written. A late one needs --late-reason and says so, and
   none is written once the target has closed. A Robinhood-source forecast needs Robinhood's own
   saved bars through its close for every name that had a real Robinhood bar on the session before
   it (use --source yahoo otherwise). A name without one (halted or delisted since) is not waited for,
   and is listed; it has no forecast either way (its x on the close is masked, guard 1).
5. Scoring. A score uses the forecast's own data source and the masked state, counts only stocks
   that have a forecast and a one-session x on the target, and is written once. A session where
   more than 5% of the forecast's stocks lack a one-session x is unscoreable (no flag either way),
   but only once the bars of the second live session after the target are final: until then the
   score waits (nothing written), so that refetched bars can still count.
   - The target's bars must be final (its close plus 30 minutes). For Robinhood, its saved bars must
     be final through the target for every forecast name; the score waits for them, and once the
     bars of the second session after the target are final, the Yahoo source (with the archive's
     restored bars) counts instead (livecal.bars_source). The score records which bars it used.
   - A score of a target that has a layers file (docs/LAYERS.md) is written only from committed,
     declared code (livecal.write_problems); every score records its code version.
   - A score refuses, and writes nothing, on a broken panel (guard 2) up to its target.
   - A forecast whose target became a declared closure gets a void first score, once the next
     session's bars are final in the source that counts (Robinhood's, for every forecast name) and
     show the date did not trade.
   - A forecast with an errored count or market section, or with no stock that has a one-session x
     on the target, is unscoreable.
   - Bar revisions. A forecast records its origin's close and low per name (origin_bars). Its score
     compares them with the same bars in the scoring state and lists any that changed
     (guard.origin_bar_revisions): Robinhood's newest bar may not be the official settled close (its
     guide says so), and Yahoo's newest bar is provisional, so a later save may revise it. The origin
     of the forecast for D+1 is D, so the score of D+1 shows whether the bars that scored D moved; a
     change that would alter D's flag is written as a revision of D's score, with the reason, and in
     outputs/live/CORRECTIONS.md. A score made on the Yahoo fallback does not compare a Robinhood
     forecast's origin bars (two vendors' bars differ without any revision) and says so.
   - From 2026-12-02 a score refuses a forecast not written by guard.py forecast (one without
     made_at_utc and guards), and every target is written YYYY-MM-DD.
   A rerun needs a logged reason and is written as a revision; the first score stands.

Usage:
  python research/live/guard.py forecast --target D [--source robinhood|yahoo] [--late-reason TEXT]
  python research/live/guard.py score --target D [--reason TEXT]
  python research/live/guard.py score --pending        every guarded-path target not yet scored
  python research/live/guard.py check [--source robinhood|yahoo]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import livecal  # noqa: E402
from fearsignal import data, features, forecast, frozen, pipeline, scoring, validate  # noqa: E402
from fearsignal.config import V3_ESTIMATION_END, Z_CLIP  # noqa: E402
from fearsignal.trading import calendar  # noqa: E402

OUT = pipeline.OUT / "live"
K_MIN = 40                    # minimum usable days behind a published range
UNSCOREABLE_SHARE = 0.05      # more than this share of the forecast's stocks without a one-session x
MIN_COVERAGE = 0.90           # a live session with usable bars for fewer of the names listed is broken
LISTED_LOOKBACK = 5           # a name counts as listed on a session if it has a bar on it or on the 5 before
TRADED_SHARE = 0.10           # a declared closure on which more of the names listed moved has traded bars
PLACEHOLDER_SHARE = 0.50      # a live session on which this share of the names with a bar did not move
UNCHANGED = 1e-6              # |close / previous close - 1| at or below this: the close did not move
FIRST_GUARDED_TARGET = "2026-12-01"   # the first target scored by this module (score --pending)
ALARM = (9, 20)               # docs/LIVE.md, corrected 2026-12-01 (forecast.ALARM is a historical field)
M_FLOOR = float(json.loads(frozen.FROZEN_V3_PATH.read_text())["m_map"]["z0"])   # M_pct's attainable range
M_CAP = float(Z_CLIP)
RULE = ("a stock-day counts only if the stock has a forecast and a one-session x on the target (gap mask); "
        "more than 5% of the forecast's stocks left out = unscoreable")


# --------------------------------------------------------------------------- 1-2. sessions and the gap mask

def gap_mask(panel: data.Panel, closed=(), after=V3_ESTIMATION_END) -> tuple[np.ndarray, dict]:
    """Stock-days whose previous valid bar is not the previous live session (T x N bool).

    Only stock-days after ``after`` are masked. ``closed``: declared closures, which are not sessions.
    Spans are counted over live sessions only, so a bar on a date that is no session (which the live
    path drops before this runs) neither counts as a session nor reaches the filter: its stock-days
    are masked too."""
    dates = pd.DatetimeIndex(panel.dates)
    tickers = list(panel.tickers)
    valid = np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low)
    after = pd.Timestamp(after)
    cl = pd.DatetimeIndex(pd.to_datetime(list(closed)))
    days = pd.bdate_range(dates[0], dates[-1])
    sched = days[calendar.scheduled(days)].difference(cl)
    stray = dates.difference(sched)                       # panel dates that are not live sessions
    live_stray = stray[stray > after]
    sess = sched.union(stray[stray <= after])             # v3's window has none; treated as before
    pos = sess.get_indexer(dates)                         # -1 on a live stray date (never used below)
    on_stray = np.asarray(dates.isin(live_stray), bool)
    mask = np.zeros(valid.shape, bool)
    mask[on_stray] = valid[on_stray]
    masked, in_sample = [], []
    for j, tk in enumerate(tickers):
        rows = np.flatnonzero(valid[:, j] & ~on_stray)
        if len(rows) < 2:
            continue
        span = pos[rows[1:]] - pos[rows[:-1]]
        for r, k, p in zip(rows[1:][span > 1], span[span > 1], rows[:-1][span > 1]):
            rec = {"ticker": tk, "date": str(dates[r].date()), "sessions_spanned": int(k),
                   "previous_valid_bar": str(dates[p].date())}
            if dates[r] > after:
                mask[r, j] = True
                masked.append(rec)
            else:
                in_sample.append(rec)
    live = sched[sched > after]
    no_rows = live.difference(dates)
    no_rows = no_rows[no_rows < dates[-1]]                # sessions inside the panel with no bar at all
    thin, flat = [], []
    unchanged = _unchanged(panel)
    for d in live.intersection(dates):
        i = dates.get_loc(d)
        have = int(valid[i].sum())
        listed = int(valid[max(0, i - LISTED_LOOKBACK):i + 1].any(axis=0).sum())
        if have == 0:                                      # a row with no usable bar is no bar at all
            no_rows = no_rows.append(pd.DatetimeIndex([d])).sort_values()
            continue
        if listed and have < MIN_COVERAGE * listed:
            thin.append({"date": str(d.date()), "names_with_bar": have, "names_listed": listed})
        same = int((unchanged[i] & valid[i]).sum())
        if same >= PLACEHOLDER_SHARE * have:
            flat.append({"date": str(d.date()), "names_unchanged": same, "names_with_bar": have})
    last = dates[-1]
    latest_missing = [tickers[j] for j in range(len(tickers)) if not valid[-1, j]]
    return mask, {"masked": masked, "in_sample_gaps": in_sample,
                  "sessions_without_any_bar": [str(d.date()) for d in no_rows],
                  "thin_sessions": thin, "placeholder_sessions": flat,
                  "unscheduled_panel_dates": [str(d.date()) for d in live_stray],
                  "in_sample_non_session_dates": [str(d.date()) for d in stray[stray <= after]],
                  "closures": [str(d.date()) for d in cl],
                  "latest_session": str(last.date()), "no_bar_on_latest_session": latest_missing,
                  "rule": "a stock-day after 2026-11-23 whose previous valid bar is not the previous NYSE "
                          "session is MISSING for the frozen filter (x, kind, d, r); sessions are the scheduled "
                          "NYSE sessions minus declared closures"}


def _unchanged(panel: data.Panel) -> np.ndarray:
    """T x N: the stock's (raw) close equals its previous valid close (a placeholder bar repeats it)."""
    c = np.where(np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low), panel.close, np.nan)
    prev = pd.DataFrame(c).ffill().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.isfinite(c) & np.isfinite(prev) & (np.abs(c / prev - 1) <= UNCHANGED)


def drop_non_sessions(panel: data.Panel, closed=(), after=V3_ESTIMATION_END) -> tuple[data.Panel, list[dict]]:
    """The panel without its rows after ``after`` on dates that are no live session, and the list of
    the rows dropped (date, names with a usable bar, whether the date is a declared closure, and how
    many of the names listed before it closed away from their previous close)."""
    dates = pd.DatetimeIndex(panel.dates)
    cl = pd.DatetimeIndex(pd.to_datetime(list(closed)))
    live = calendar.scheduled(dates) & ~np.asarray(dates.isin(cl), bool)
    bad = np.asarray(dates > pd.Timestamp(after), bool) & ~live
    if not bad.any():
        return panel, []
    valid = np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low)
    moved = valid & ~_unchanged(panel)
    tk = np.asarray(panel.tickers)
    dropped = [{"date": str(dates[i].date()), "names_with_bar": int(valid[i].sum()), "names": tk[valid[i]].tolist(),
                "declared_closure": bool(dates[i] in cl), "names_moved": int(moved[i].sum()),
                "names_listed": int(valid[max(0, i - LISTED_LOOKBACK):i].any(axis=0).sum())}
               for i in np.flatnonzero(bad)]
    keep = ~bad
    return data.Panel(dates[keep], list(panel.tickers), panel.adj_close[keep], panel.close[keep],
                      panel.low[keep]), dropped


def traded(r: dict) -> bool:
    """A row dropped on a declared closure shows trading: more than TRADED_SHARE of the names listed
    closed away from their previous close or, when the row is the latest date of Robinhood's own bars
    (gap-fill bars are dropped on reading), any name did. Robinhood publishes a session name by name,
    so a save can hold its latest date for only a few names; once a later session is published, the
    date is complete and the share rule judges it."""
    return (r["names_moved"] > TRADED_SHARE * max(r["names_listed"], 1)
            or bool(r.get("robinhood_latest") and r["names_moved"] > 0))


def broken(info: dict, through=None) -> list[str]:
    """What makes a panel unusable up to ``through`` (all of it when None)."""
    t = pd.Timestamp(through) if through is not None else None
    ok = lambda d: t is None or pd.Timestamp(d) <= t
    out = []
    nb = [d for d in info["sessions_without_any_bar"] if ok(d)]
    if nb:
        out.append(f"live sessions with no bar for any name: {nb} (refetch; declare the closure in "
                   f"config/live_closures.json only if the exchange's own record shows it was closed)")
    th = [r for r in info.get("thin_sessions", []) if ok(r["date"])]
    if th:
        out.append(f"live sessions with usable bars for fewer than {MIN_COVERAGE:.0%} of the names listed: "
                   f"{[(r['date'], r['names_with_bar'], r['names_listed']) for r in th]} (refetch: Robinhood "
                   f"publishes a session name by name for hours after its close, so on its latest session call "
                   f"again later; declare a closure only if the exchange's own record shows it was closed)")
    us = [d for d in info["unscheduled_panel_dates"] if ok(d)]
    if us:
        out.append(f"panel dates that are no live session: {us}")
    ph = [r for r in info.get("placeholder_sessions", []) if ok(r["date"])]
    if ph:
        out.append(f"live sessions where {PLACEHOLDER_SHARE:.0%} or more of the names with a bar closed exactly at "
                   f"their previous close (placeholder bars?): "
                   f"{[(r['date'], r['names_unchanged'], r['names_with_bar']) for r in ph]} (declare the closure "
                   f"if the exchange was closed; refetch otherwise)")
    tr = [r for r in info.get("dropped_rows_on_non_sessions", [])
          if r.get("declared_closure") and ok(r["date"]) and traded(r)]
    if tr:
        out.append(f"declared closures with traded bars: {[(r['date'], r['names_moved'], r['names_listed']) for r in tr]} "
                   f"(names that closed away from their previous close, of those listed; on Robinhood's latest "
                   f"own date, any such name). Check the exchange's "
                   f"record; a declaration made in error is withdrawn under 'retractions' in config/live_closures.json")
    if info.get("in_sample_gaps"):
        out.append(f"stock-days in v3's estimation window whose previous valid bar is not the previous session: "
                   f"{info['in_sample_gaps'][:5]} ({len(info['in_sample_gaps'])}); the in-sample state would change")
    if info.get("in_sample_non_session_dates"):
        out.append(f"dates in v3's estimation window that are no session: {info['in_sample_non_session_dates']}; "
                   f"the in-sample state would change")
    return out


def masked(feat: features.Features, mask: np.ndarray) -> features.Features:
    """A copy of ``feat`` with the masked stock-days set to MISSING."""
    obs = feat.obs
    x, kind, d, r = obs.x.copy(), obs.kind.copy(), feat.d.copy(), feat.r.copy()
    x[mask] = np.nan
    kind[mask] = features.MISSING
    d[mask] = np.nan
    r[mask] = np.nan
    o = features.Obs(x, kind, obs.dates, list(obs.tickers))
    o.regime = features.shock_regime(o)
    return features.Features(o, feat.sigma, r, d)


@dataclass
class State:
    mk: pd.DataFrame
    st: pd.DataFrame
    sig: object
    feat: features.Features
    report: dict
    guard: dict
    spec: dict = field(repr=False, default_factory=dict)
    panel: object = field(repr=False, default=None)


REVISED = 1e-6                # |new / old - 1| above this: a bar was revised


def bars_on(panel, d) -> dict:
    """{ticker: [close, low]} of the usable bars on ``d`` (the panel's own basis)."""
    if panel is None or pd.Timestamp(d) not in panel.dates:
        return {}
    i = pd.DatetimeIndex(panel.dates).get_loc(pd.Timestamp(d))
    ok = np.isfinite(panel.adj_close[i]) & np.isfinite(panel.adj_low[i])
    return {tk: [float(panel.close[i, j]), float(panel.low[i, j])] for j, tk in enumerate(panel.tickers) if ok[j]}


def bar_revisions(old: dict, new: dict) -> list[dict]:
    """The names whose close or low differs between two bars_on records (or that one of them lacks)."""
    out = []
    for tk in sorted(set(old) | set(new)):
        a, b = old.get(tk), new.get(tk)
        if a is None or b is None or any(abs(y / x - 1) > REVISED for x, y in zip(a, b) if x):
            out.append({"ticker": tk, "before": a, "now": b})
    return out


def live_state(source: str, closed=None) -> State:
    """pipeline._live_state with the session guard and the gap mask applied between the features and
    the frozen filter. ``closed`` defaults to the declared closures (config/live_closures.json)."""
    from fearsignal.config import PREREGISTERED_SHA256 as PRE
    if frozen.committed_spec_hash(frozen.FROZEN_V3_PATH) != PRE["frozen_v3.json"]:
        raise data.HoldoutLocked("v3 spec is not the committed, pre-registered one")
    spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    closed = livecal.closures() if closed is None else pd.DatetimeIndex(pd.to_datetime(list(closed)))
    panel, report = data.live_panel(source, closed=[str(d.date()) for d in closed] or None)
    if list(panel.tickers) != list(spec3["universe"]):
        raise ValueError("live universe differs from the frozen v3 universe")
    panel, dropped = drop_non_sessions(panel, closed)
    own_end = report.get("last_robinhood_session")
    for r in dropped:                     # Robinhood's latest own date: it may still be publishing it
        r["robinhood_latest"] = bool(own_end) and source == "robinhood" and r["date"] == own_end
    mask, info = gap_mask(panel, closed)
    info["dropped_rows_on_non_sessions"] = dropped
    info["closures_file"] = livecal.closures_info()
    feat = masked(features.compute(panel), mask)
    ap = pipeline.apply(spec3, feat)
    mk, st = pipeline.signal_frames(ap.sig, ap.M_band, ap.Z_band, feat.obs, spec3["state_names"], ap.Mpct_band)
    return State(mk, st, ap.sig, feat, report, info, spec3, panel)


# --------------------------------------------------------------------------- 3. range guards

def analog_counts(model_mean: float, counts: pd.DataFrame, n_names: int) -> tuple[np.ndarray, dict]:
    """The realized counts behind a count range: the frozen +-25% window when it holds at least
    K_MIN days, else the K_MIN nearest days by |log model mean|, scaled and capped."""
    lo, hi = model_mean * (1 - forecast.WINDOW), model_mean * (1 + forecast.WINDOW)
    win = (counts.pred >= lo) & (counts.pred <= hi)
    n_win = int(win.sum())
    if n_win >= K_MIN:
        return counts.real[win].to_numpy(float), {"fallback": False, "window_days": n_win}
    dist = np.abs(np.log(counts.pred.to_numpy() / model_mean))
    near = np.argsort(dist, kind="stable")[:K_MIN]
    nb = counts.iloc[near]
    real = np.minimum(nb.real.to_numpy() * model_mean / nb.pred.to_numpy(), n_names)
    return real, {"fallback": True, "window_days": n_win, "farthest_mean_ratio": float(np.exp(dist[near].max())),
                  "nearest_model_means": [round(float(nb.pred.min()), 2), round(float(nb.pred.max()), 2)]}


def count_forecast(model_mean: float, counts: pd.DataFrame, n_names: int) -> dict:
    real, info = analog_counts(model_mean, counts, n_names)
    if not info["fallback"]:
        out = forecast.count_forecast(model_mean, counts)
        out["guard"] = info
        return out
    half = counts.loc[counts.index.intersection(forecast.HALF_DAYS)]
    info = {**info, "fallback": f"{K_MIN} nearest days by |log model mean|, counts scaled by the ratio of "
                                f"model means, capped at {n_names}"}
    return {"model_mean": model_mean, "similar_days": int(len(real)),
            "realized_on_similar_days": {**forecast._q(real), "mean": float(real.mean()),
                                         "p_zero": float((real == 0).mean()),
                                         "p_at_least_double": float((real >= 2 * model_mean).mean())},
            "half_days_history": {str(d.date()): {"model_mean": round(float(r.pred), 2), "realized": int(r.real)}
                                  for d, r in half.iterrows()},
            "guard": info}


def market_forecast(m_pct: float, mpct: pd.Series) -> dict:
    v = mpct.to_numpy()
    idx = np.flatnonzero((v >= m_pct - forecast.M_WINDOW) & (v <= m_pct + forecast.M_WINDOW))
    n_win = int((idx + 5 < len(v)).sum())
    if n_win >= K_MIN:
        out = forecast.market_forecast(m_pct, mpct)
        out["guard"] = {"fallback": False, "window_days": n_win}
        return out
    cand = np.arange(len(v) - 5)
    dist = np.abs(v[cand] - m_pct)
    near = cand[np.argsort(dist, kind="stable")[:K_MIN]]
    clip = lambda a: np.clip(a, M_FLOOR, M_CAP)          # M_pct cannot leave [m_map z0, Z_CLIP]
    nxt = clip(m_pct + (v[near + 1] - v[near]))
    calm5 = np.array([(clip(m_pct + v[i + 1:i + 6] - v[i]) < 1.0).any() for i in near])
    bands = pd.Series(scoring.band(nxt)).value_counts(normalize=True)
    return {"m_pct_today": m_pct, "similar_days": int(len(near)),
            "next_m_pct": forecast._q(nxt),
            "next_band_probabilities": {k: float(p) for k, p in bands.items()},
            "p_next_acute_or_worse": float((nxt >= 2.0).mean()),
            "p_calm_within_5_sessions": float(calm5.mean()),
            "guard": {"fallback": f"{K_MIN} nearest days by |M_pct - m|, paths re-centred on today's M_pct and "
                                  f"kept inside [{M_FLOOR}, {M_CAP}]",
                      "window_days": n_win, "farthest_distance": float(np.abs(v[near] - m_pct).max())}}


def _section(fn):
    try:
        return fn()
    except Exception as e:                                # recorded, so the other sections still publish
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- 4. the forecast

def make(s: State, target: str) -> dict:
    asof = s.st["date"].max()
    tgt = pd.Timestamp(target)
    nxt = livecal.next_session(asof)
    if nxt != tgt:
        raise ValueError(f"the latest close is {asof.date()}, whose next live session is {nxt.date()}, "
                         f"not {tgt.date()}")
    t = s.st[s.st["date"] == asof]
    hist: dict = {}

    def history():
        if not hist:
            hist["counts"], hist["mpct"] = forecast.history()
        return hist["counts"], hist["mpct"]

    m_pct = float(s.mk.loc[asof, "M_pct"])
    R = validate.basket_returns(s.feat)
    g = s.guard
    return {
        "made_from_close_of": str(asof.date()), "target_session": target,
        "target_is_half_day": tgt in forecast.HALF_DAYS,
        "model": "v3 frozen (config/frozen_v3.json), not refit; guarded live path (research/live/guard.py)",
        "data": s.report,
        "count_ge_3sigma": _section(lambda: count_forecast(float(t["q_next"].sum()), history()[0], len(t))),
        "market": _section(lambda: market_forecast(m_pct, history()[1])),
        "stocks_q_next": {r.ticker: round(float(r.q_next), 4)
                          for r in t.sort_values("q_next", ascending=False).itertuples()},
        "origin_bars": bars_on(s.panel, asof),
        "volatility_5_sessions": _section(lambda: forecast.vol_forecast(s.sig, R)),
        "flag_rule": {"level": forecast.FLAG_LEVEL, "alarm": {"flags": ALARM[0], "within_sessions": ALARM[1]}},
        "guards": {"gap_mask": {"masked": g["masked"], "in_sample_gaps": g["in_sample_gaps"],
                                "sessions_without_any_bar": g["sessions_without_any_bar"],
                                "thin_sessions": g.get("thin_sessions", []),
                                "unscheduled_panel_dates": g["unscheduled_panel_dates"],
                                "dropped_rows_on_non_sessions": g.get("dropped_rows_on_non_sessions", []),
                                "no_forecast_for": sorted(set(s.spec["universe"]) - set(t["ticker"]))},
                   "closures": g.get("closures_file", livecal.closures_info()),
                   "min_days_behind_a_range": K_MIN},
    }


def rh_short(s: State, served: dict, asof) -> tuple[list[str], list[str]]:
    """The names whose saved Robinhood bars are not final through ``asof``, split in two: those a
    forecast waits for (a real Robinhood bar on the session before ``asof``: not published yet) and
    those it does not (none there: halted or delisted since; they have no forecast either way, since
    their x on ``asof`` is masked)."""
    asof = pd.Timestamp(asof)
    late = [n for n in s.spec["universe"] if n not in served or served[n] < asof]
    dates, tk = pd.DatetimeIndex(s.panel.dates), list(s.panel.tickers)
    i = dates.get_loc(asof) if asof in dates else len(dates)
    if i < 1:
        return sorted(late), []
    had = np.isfinite(s.panel.adj_close[i - 1]) & np.isfinite(s.panel.adj_low[i - 1])
    return sorted(n for n in late if had[tk.index(n)]), sorted(n for n in late if not had[tk.index(n)])


def write_forecast(target: str, source: str = "robinhood", late_reason: str | None = None) -> Path:
    target = livecal.canon(target)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"forecast_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a forecast is written once, before its session")
    if late_reason is not None and not late_reason.strip():
        raise SystemExit("--late-reason needs a reason")
    opens, closes = livecal.open_utc(target), livecal.close_utc(target)

    def timing(now):
        if now >= closes:
            raise SystemExit(f"{target} closed at {livecal.iso(closes)}; no forecast is written once its outcome "
                             f"is known")
        if now >= opens and not late_reason:
            raise SystemExit(f"{target} opened at {livecal.iso(opens)}; a forecast is written before its target "
                             f"session opens (a late one needs --late-reason, and says so)")
    timing(livecal.now_utc())
    if pd.Timestamp(target) in livecal.closures():
        raise SystemExit(f"{target} is a declared closure (config/live_closures.json); it is no session")
    s = live_state(source)
    bad = broken(s.guard)
    if bad:
        raise SystemExit("the panel is broken: " + "; ".join(bad) + ". Fix the data first")
    asof = s.st["date"].max()
    gone = []
    if source == "robinhood":
        short, gone = rh_short(s, livecal.rh_served_through(), asof)
        last_rh = pd.Timestamp(s.report.get("last_robinhood_session") or "1900-01-01")
        if short or last_rh < asof:
            raise SystemExit(f"Robinhood's saved bars are not final through the forecast's close {asof.date()} "
                             f"(its own bars end {last_rh.date()}; {len(short)} name(s) without a real bar yet, e.g. "
                             f"{short[:5]}): Robinhood publishes name by name for hours after the close, so call "
                             f"again later and save it with rh_bars.py, or use --source yahoo (a name halted all "
                             f"day is never published: if it stays short near the open, use --source yahoo)")
    fc = make(s, target)
    if gone:
        fc["robinhood_names_not_waited_for"] = {
            "names": gone, "why": "no real Robinhood bar on the session before the close (halted or delisted)"}
    done = livecal.now_utc()
    timing(done)                                          # the state took time: the write time counts
    fc["made_at_utc"] = livecal.iso(done)
    if done >= opens:
        fc["late"] = {"reason": late_reason.strip(), "target_open_utc": livecal.iso(opens)}
    path.write_text(json.dumps(fc, indent=2, default=float) + "\n")
    return path


# --------------------------------------------------------------------------- 5. scoring

def _not_scored(fc: dict, source: str, why: str, **extra) -> dict:
    """A first score that carries no flag: void (closure) or unscoreable (a permanent defect of the
    forecast, or no forecast stock with a one-session x on the target)."""
    return {"target_session": fc["target_session"], "realized_count_ge_3sigma": None, "count_range_90": None,
            "realized_m_pct": None, "m_pct_range_90": None, "stocks_hit": [], "brier_model": None,
            "brier_climatology": None, "flagged": None, "scoreable": False, "why_not_scored": why,
            "source": source, **extra}


def _errored(fc: dict) -> dict:
    out = {}
    for k in ("count_ge_3sigma", "market"):
        sec = fc.get(k)
        if not isinstance(sec, dict):
            out[k] = "missing"
        elif "error" in sec:
            out[k] = sec["error"]
    return out


def score(target: str, state: State | None = None, fc: dict | None = None, now=None) -> dict:
    """Score a stored forecast on its own source and the masked state (nothing is written here).
    Raises SystemExit, writing nothing, while the score has to wait."""
    fc = fc if fc is not None else json.loads((OUT / f"forecast_{livecal.canon(target)}.json").read_text())
    tgt = pd.Timestamp(fc["target_session"])
    source = fc["data"]["source"]
    if str(tgt.date()) >= livecal.GUARDED_FROM and not ("made_at_utc" in fc and "guards" in fc):
        raise SystemExit(f"the forecast for {tgt.date()} was not written by guard.py forecast (no made_at_utc or "
                         f"guards); from {livecal.GUARDED_FROM} only those are scored")
    clock = livecal.now_utc() if now is None else livecal.utc(now)
    when = livecal.iso(clock)
    closures = livecal.closures_info()
    extra = {"late": fc["late"]} if fc.get("late") else {}
    if tgt in livecal.closures():
        # void, but only once the bars confirm it: a wrong declaration must not delete a traded session
        nxt = livecal.next_session(tgt)
        if not livecal.final(nxt, clock):
            raise SystemExit(f"waits: {tgt.date()} is a declared closure; its void score is written once the bars "
                             f"of the next session ({nxt.date()}) are final and show it did not trade. Nothing written")
        if state is not None:
            use, bars = state.report.get("source", source), {"bars": "given state"}
        else:                                 # Robinhood's bars count once final for every forecast name
            use, bars = livecal.bars_source(source, nxt, sorted(fc["stocks_q_next"]), clock)
        s = state if state is not None else live_state(use)
        own_end = pd.Timestamp(s.report.get("last_robinhood_session") or "1900-01-01")
        if s.st["date"].max() < nxt or (use == "robinhood" and own_end < nxt):
            raise SystemExit(f"waits: the {use} panel does not reach {nxt.date()} yet (refresh, or save a later "
                             f"Robinhood call); nothing written")
        row = next((r for r in s.guard.get("dropped_rows_on_non_sessions", []) if r["date"] == str(tgt.date())), None)
        if row and traded(row):
            raise SystemExit(f"not scored, nothing written: {tgt.date()} is declared closed but {row['names_moved']} of "
                             f"{row['names_listed']} names traded on it in the {use} source. Check the exchange's "
                             f"record; a declaration made in error is withdrawn under 'retractions'")
        res = _not_scored(fc, source, "the target is a declared closure (config/live_closures.json)", void=True, **extra)
        res["target_bars"] = bars
        res["guard"] = {"origin": fc["made_from_close_of"], "rule": RULE, "closures": closures,
                        "closure_checked": {"through": str(nxt.date()), "source": use, "rows_on_the_date": row}}
        res["scored_at_utc"] = when
        res["code"] = livecal.code_info()
        return res
    if not livecal.final(tgt, clock):
        raise SystemExit(f"waits: {tgt.date()}'s bars are final from "
                         f"{livecal.iso(livecal.close_utc(tgt) + calendar.SETTLE)}; nothing written")
    names = sorted(fc["stocks_q_next"])
    if state is not None:
        use, bars = state.report.get("source", source), {"bars": "given state"}
    else:
        use, bars = livecal.bars_source(source, tgt, names, clock)
    s = state if state is not None else live_state(use)
    bad = broken(s.guard, through=tgt)
    if bad:
        raise SystemExit(f"not scored, nothing written: the {use} panel is broken up to {tgt.date()}: "
                         + "; ".join(bad))
    if use == "robinhood" and pd.Timestamp(s.report.get("last_robinhood_session") or "1900-01-01") < tgt:
        raise SystemExit(f"waits: Robinhood's own bars end {s.report.get('last_robinhood_session')}, before "
                         f"{tgt.date()}; save a later call with rh_bars.py. Nothing written")
    if tgt not in s.mk.index:
        raise SystemExit(f"waits: no data for {tgt.date()} yet in the {use} source (run `fearsignal refresh` after "
                         f"its bars are final); nothing written")
    t = s.st[s.st["date"] == tgt]
    keep = set(names) & set(t["ticker"])
    lacking = sorted(set(names) - keep)
    origin = pd.Timestamp(fc["made_from_close_of"])
    if livecal.next_session(origin) != tgt:                # a closure between them was retracted since
        res = _not_scored(fc, source, f"its origin {origin.date()} is no longer the live session before {tgt.date()} "
                                      f"(a declared closure between them was retracted): not a one-session forecast",
                          **extra)
        res["guard"] = {"origin": str(origin.date()), "rule": RULE, "closures": closures}
        res.update({"target_bars": bars, "data": s.report, "scored_at_utc": when, "code": livecal.code_info()})
        return res
    gd = {"origin": fc["made_from_close_of"], "stocks_forecast": len(names), "stocks_scored": len(keep),
          "left_out": lacking, "masked_on_target": [m for m in s.guard["masked"] if m["date"] == str(tgt.date())],
          "rule": RULE, "closures": closures}
    if fc.get("origin_bars") is not None and s.panel is not None:
        if use == source:
            gd["origin_bar_revisions"] = bar_revisions(fc["origin_bars"], bars_on(s.panel, fc["made_from_close_of"]))
        else:                                 # two vendors' bars differ without any revision
            gd["origin_bars_not_compared"] = f"scored on {use}'s bars; the forecast's origin bars are {source}'s"
    errs = _errored(fc)
    over = len(lacking) > UNSCOREABLE_SHARE * len(names)
    deadline = livecal.sessions_after(tgt, livecal.FALLBACK_SESSIONS)[-1]
    if over and not errs and not livecal.final(deadline, clock):
        raise SystemExit(f"waits: {len(lacking)} of {len(names)} forecast stocks lack a one-session x on {tgt.date()} "
                         f"(more than {UNSCOREABLE_SHARE:.0%}), e.g. {lacking[:5]}; refetch their bars. It is written "
                         f"as unscoreable once {deadline.date()}'s bars are final. Nothing written")
    if errs or not keep:
        why = (f"the forecast's section(s) errored: {errs}" if errs
               else f"no forecast stock has a one-session x on the target (still so when {deadline.date()}'s bars "
                    f"were final)")
        res = _not_scored(fc, source, why, **extra)
    else:
        fc2 = {**fc, "stocks_q_next": {k: v for k, v in fc["stocks_q_next"].items() if k in keep}}
        res = forecast.score(fc2, s.mk, s.st[s.st["ticker"].isin(keep)])
        res["source"] = source
        res["scoreable"] = not over
        if over:
            res["flagged"] = None
            res["why_not_scored"] = (f"{len(lacking)} of {len(names)} forecast stocks lacked a one-session x on the "
                                     f"target, still when {deadline.date()}'s bars were final")
        res.update(extra)
    res["guard"] = gd
    res["target_bars"] = bars
    res["data"] = s.report
    res["scored_at_utc"] = when
    res["code"] = livecal.code_info()
    return res


BOARD_HEAD = ("\n## Guarded scores (research/live/guard.py; from 2026-12-01)\n\n"
              "| session | count (90% range) | M_pct (90% range) | Brier model / clim | flagged | source |\n"
              "|---|---|---|---|---|---|\n")


def board_row(res: dict) -> str:
    """A score's scoreboard row. A late forecast and bars other than the source's are marked on every row,
    with or without numbers."""
    src = res.get("source", "")
    bars = (res.get("target_bars") or {}).get("bars")
    if bars and bars not in (src, "given state"):
        src = f"{src}; bars: {bars}"
    late = " (late forecast)" if res.get("late") else ""
    if res.get("realized_count_ge_3sigma") is None:               # void or unscoreable without numbers
        fl = "void (declared closure)" if res.get("void") else "unscoreable"
        return f"| {res['target_session']} | - | - | - | {fl}{late} | {src} |\n"
    fl = ("unscoreable" if not res.get("scoreable", True) else ("yes" if res["flagged"] else "no")) + late
    lo, hi = res["count_range_90"]
    a, b = res["m_pct_range_90"]
    return (f"| {res['target_session']} | {res['realized_count_ge_3sigma']} ({lo:.1f}-{hi:.1f}) | "
            f"{res['realized_m_pct']:.2f} ({a:.2f}-{b:.2f}) | {res['brier_model']:.4f} / "
            f"{res['brier_climatology']:.4f} | {fl} | {src} |\n")


def append_board(res: dict) -> None:
    board = OUT / "SCOREBOARD.md"
    text = board.read_text() if board.exists() else "# Live forecast scoreboard\n"
    if "## Guarded scores" not in text:
        text = text.rstrip("\n") + "\n" + BOARD_HEAD
    board.write_text(text + board_row(res))


def write_score(target: str, reason: str | None = None) -> Path:
    target = livecal.canon(target)
    first = OUT / f"score_{target}_guarded.json"
    if first.exists() and not (reason and reason.strip()):
        raise SystemExit(f"{first} exists; the first score stands. A rerun needs --reason and is written as a revision")
    if (OUT / f"layers_{target}.json").exists():          # this score feeds F2's declared test
        bad = livecal.write_problems()
        if bad:
            raise SystemExit(f"{target} has a layers file, so its score is written only from declared code: "
                             + "; ".join(bad))
    res = score(target)
    if not first.exists():
        path = first
        append_board(res)                  # the first score of a session is its scoreboard row
    else:
        k = 2
        while (OUT / f"score_{target}_guarded_r{k}.json").exists():
            k += 1
        path = OUT / f"score_{target}_guarded_r{k}.json"
        res["revision"] = {"number": k, "reason": reason, "first_score": first.name}
    path.write_text(json.dumps(res, indent=2, default=float) + "\n")
    return path


def write_pending() -> dict:
    """Score every target from FIRST_GUARDED_TARGET on whose forecast has no first guarded score yet.
    Returns {target: path written, or why it waits}."""
    out = {}
    for f in sorted(OUT.glob("forecast_*.json")):
        d = f.stem.split("_", 1)[1]
        if d < FIRST_GUARDED_TARGET or (OUT / f"score_{d}_guarded.json").exists():
            continue
        try:
            out[d] = str(write_score(d))
        except SystemExit as e:
            out[d] = f"waits or refused: {e}"
    return out


def check(source: str) -> dict:
    """The bar check: what would make the panel unusable, the rows dropped, the masked stock-days, and
    for Robinhood how far its saved bars are final."""
    s = live_state(source)
    g = s.guard
    out = {"source": source, "latest_session": g["latest_session"], "broken": broken(g),
           "masked": g["masked"], "no_bar_on_latest_session": g["no_bar_on_latest_session"],
           "sessions_without_any_bar": g["sessions_without_any_bar"], "thin_sessions": g.get("thin_sessions", []),
           "placeholder_sessions": g.get("placeholder_sessions", []),
           "unscheduled_panel_dates": g["unscheduled_panel_dates"],
           "in_sample_non_session_dates": g.get("in_sample_non_session_dates", []),
           "dropped_rows_on_non_sessions": g.get("dropped_rows_on_non_sessions", []),
           "closures": g.get("closures_file"), "in_sample_gaps": g["in_sample_gaps"], "report": s.report}
    if source == "robinhood":
        sv = livecal.rh_served_through()
        short, gone = rh_short(s, sv, g["latest_session"])
        out["robinhood_final_through"] = {"min": str(min(sv.values()).date()) if sv else None,
                                          "robinhoods_own_bars_end": s.report.get("last_robinhood_session"),
                                          "names_short_of_latest_session": short,
                                          "names_not_waited_for": gone,
                                          "not_waited_for_means": "no real Robinhood bar on the session before the "
                                                                  "latest one (halted or delisted)"}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--target", required=True)
    f.add_argument("--source", default="robinhood", choices=["robinhood", "yahoo"])
    f.add_argument("--late-reason", default=None)
    sc = sub.add_parser("score")
    g1 = sc.add_mutually_exclusive_group(required=True)
    g1.add_argument("--target")
    g1.add_argument("--pending", action="store_true")
    sc.add_argument("--reason", default=None)
    ck = sub.add_parser("check")
    ck.add_argument("--source", default="robinhood", choices=["robinhood", "yahoo"])
    a = ap.parse_args()
    if a.cmd == "forecast":
        print("wrote", write_forecast(a.target, a.source, a.late_reason))
    elif a.cmd == "score" and a.pending:
        print(json.dumps(write_pending(), indent=1))
    elif a.cmd == "score":
        p = write_score(a.target, a.reason)
        r = json.loads(p.read_text())
        print("wrote", p, {k: r.get(k) for k in ("realized_count_ge_3sigma", "count_range_90", "realized_m_pct",
                                                  "m_pct_range_90", "brier_model", "brier_climatology",
                                                  "scoreable", "flagged", "why_not_scored", "target_bars")})
    else:
        res = check(a.source)
        print(json.dumps(res, indent=1, default=str))
        if res["broken"]:
            sys.exit("the panel is broken: " + "; ".join(res["broken"]))
        if res["dropped_rows_on_non_sessions"]:
            print("note: rows on dates that are no live session were dropped (listed above)", file=sys.stderr)
    sys.exit(0)
