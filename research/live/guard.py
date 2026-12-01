"""Guards around model 1's live path (docs/LIVE.md, "Guards").

src/fearsignal is not changed: the prospective lock pins its tree (config/trading_prospective.json).
This module calls the package's own loader, the frozen v3 filter and the forecast functions, and
adds three guards, each declared on 2026-12-01 before any session it can change was seen:

1. Gap mask. x is the drawdown to the low from the stock's last VALID close (features.py). When a
   vendor misses a stock's bars, the next bar's x spans several sessions, and the frozen filter reads
   it as one session's drawdown. SNDK's 2026-11-27 bar spanned five sessions. In v3's estimation
   window P(x >= 3) is 3.4% for a one-session x, 7.8% for two sessions and 17% for five.
   - A stock-day after 2026-11-23 whose previous valid bar is not the previous NYSE session is set
     to MISSING (x, its kind, d and r) before the frozen filter runs.
   - In v3's estimation window no eligible stock-day spans more than one session (0 of 109,216),
     so the in-sample state is unchanged; gap_mask reports any in-sample gap it finds.
   - The stock's close on that day stays valid, so the next session's x is a one-session drawdown.
   - sigma's 126-return window keeps the multi-session return. It is one of 126 values inside a
     median.
2. Range guards. forecast.count_forecast (model mean within +-25%) and forecast.market_forecast
   (M_pct within +-0.30) have no minimum sample. Beyond the history's extremes they raise, and near
   them they publish degenerate ranges (11-27's market forecast used 12 days and published
   P(calm within 5) = 0). Where a window holds fewer than K = 40 usable days:
   - count: the 40 days nearest by |log model mean|, their counts scaled by the ratio of model means
     and capped at the number of stocks forecast;
   - market: the 40 days nearest by |M_pct - m|, their paths re-centred on today's M_pct
     (m + M[i+h] - M[i]).
   Where a window holds at least 40 days the published numbers are the frozen functions' own.
   Each forecast section is computed on its own, so one failure no longer loses the whole file.
3. Scoring. A score uses the forecast's own data source and the masked state, counts only stocks
   that have a forecast and a one-session x on the target, and is written once. A session where
   more than 5% of the forecast's stocks lack a one-session x is unscoreable (no flag either way).
   A rerun needs a logged reason and is written as a revision; the first score stands.

Usage:
  python research/live/guard.py forecast --target D [--source robinhood|yahoo]
  python research/live/guard.py score --target D [--reason TEXT]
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

from fearsignal import data, features, forecast, frozen, pipeline, scoring, validate
from fearsignal.config import V3_ESTIMATION_END
from fearsignal.trading import calendar

OUT = pipeline.OUT / "live"
K_MIN = 40                    # minimum usable days behind a published range
UNSCOREABLE_SHARE = 0.05      # more than this share of the forecast's stocks without a one-session x
ALARM = (9, 20)               # docs/LIVE.md, corrected 2026-12-01 (forecast.ALARM is a historical field)


# --------------------------------------------------------------------------- 1. gap mask

def gap_mask(panel: data.Panel, closed=(), after=V3_ESTIMATION_END) -> tuple[np.ndarray, dict]:
    """Stock-days whose previous valid bar is not the previous NYSE session (T x N bool).

    Only stock-days after ``after`` are masked. ``closed``: declared closures, which are not sessions.
    """
    dates = pd.DatetimeIndex(panel.dates)
    tickers = list(panel.tickers)
    valid = np.isfinite(panel.adj_close) & np.isfinite(panel.adj_low)
    sched = pd.bdate_range(dates[0], dates[-1])
    sched = sched[calendar.scheduled(sched)].difference(pd.DatetimeIndex(pd.to_datetime(list(closed))))
    stray = dates.difference(sched)                       # panel dates that are not scheduled sessions
    sess = sched.union(dates)
    pos = sess.get_indexer(dates)
    mask = np.zeros(valid.shape, bool)
    masked, in_sample = [], []
    for j, tk in enumerate(tickers):
        rows = np.flatnonzero(valid[:, j])
        if len(rows) < 2:
            continue
        span = pos[rows[1:]] - pos[rows[:-1]]
        for r, k in zip(rows[1:][span > 1], span[span > 1]):
            rec = {"ticker": tk, "date": str(dates[r].date()), "sessions_spanned": int(k),
                   "previous_valid_bar": str(dates[rows[np.searchsorted(rows, r) - 1]].date())}
            if dates[r] > pd.Timestamp(after):
                mask[r, j] = True
                masked.append(rec)
            else:
                in_sample.append(rec)
    live = sched[sched > pd.Timestamp(after)]
    no_rows = live.difference(dates)
    no_rows = no_rows[no_rows < dates[-1]]                # sessions inside the panel with no bar at all
    last = dates[-1]
    latest_missing = [tickers[j] for j in range(len(tickers)) if not valid[-1, j]]
    return mask, {"masked": masked, "in_sample_gaps": in_sample,
                  "sessions_without_any_bar": [str(d.date()) for d in no_rows],
                  "unscheduled_panel_dates": [str(d.date()) for d in stray if d > pd.Timestamp(after)],
                  "latest_session": str(last.date()), "no_bar_on_latest_session": latest_missing,
                  "rule": "a stock-day after 2026-11-23 whose previous valid bar is not the previous NYSE "
                          "session is MISSING for the frozen filter (x, kind, d, r)"}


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


def live_state(source: str, closed=None) -> State:
    """pipeline._live_state with the gap mask applied between the features and the frozen filter."""
    from fearsignal.config import PREREGISTERED_SHA256 as PRE
    if frozen.committed_spec_hash(frozen.FROZEN_V3_PATH) != PRE["frozen_v3.json"]:
        raise data.HoldoutLocked("v3 spec is not the committed, pre-registered one")
    spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
    panel, report = data.live_panel(source, closed=closed)
    if list(panel.tickers) != list(spec3["universe"]):
        raise ValueError("live universe differs from the frozen v3 universe")
    mask, info = gap_mask(panel, closed or ())
    feat = masked(features.compute(panel), mask)
    ap = pipeline.apply(spec3, feat)
    mk, st = pipeline.signal_frames(ap.sig, ap.M_band, ap.Z_band, feat.obs, spec3["state_names"], ap.Mpct_band)
    return State(mk, st, ap.sig, feat, report, info, spec3)


# --------------------------------------------------------------------------- 2. range guards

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
    nxt = m_pct + (v[near + 1] - v[near])
    calm5 = np.array([(m_pct + v[i + 1:i + 6] - v[i] < 1.0).any() for i in near])
    bands = pd.Series(scoring.band(nxt)).value_counts(normalize=True)
    return {"m_pct_today": m_pct, "similar_days": int(len(near)),
            "next_m_pct": forecast._q(nxt),
            "next_band_probabilities": {k: float(p) for k, p in bands.items()},
            "p_next_acute_or_worse": float((nxt >= 2.0).mean()),
            "p_calm_within_5_sessions": float(calm5.mean()),
            "guard": {"fallback": f"{K_MIN} nearest days by |M_pct - m|, paths re-centred on today's M_pct",
                      "window_days": n_win, "farthest_distance": float(np.abs(v[near] - m_pct).max())}}


def _section(fn):
    try:
        return fn()
    except Exception as e:                                # recorded, so the other sections still publish
        return {"error": f"{type(e).__name__}: {e}"}


def make(s: State, target: str) -> dict:
    asof = s.st["date"].max()
    tgt = pd.Timestamp(target)
    nxt = calendar.offset(calendar.sessions(pd.DatetimeIndex([asof]), n_future=5), asof, 1)
    if nxt != tgt:
        raise ValueError(f"the latest close is {asof.date()}, whose next session is {nxt.date()}, not {tgt.date()}")
    t = s.st[s.st["date"] == asof]
    counts, mpct = forecast.history()
    m_pct = float(s.mk.loc[asof, "M_pct"])
    R = validate.basket_returns(s.feat)
    g = s.guard
    return {
        "made_from_close_of": str(asof.date()), "target_session": target,
        "target_is_half_day": tgt in forecast.HALF_DAYS,
        "model": "v3 frozen (config/frozen_v3.json), not refit; guarded live path (research/live/guard.py)",
        "data": s.report,
        "count_ge_3sigma": _section(lambda: count_forecast(float(t["q_next"].sum()), counts, len(t))),
        "market": _section(lambda: market_forecast(m_pct, mpct)),
        "stocks_q_next": {r.ticker: round(float(r.q_next), 4)
                          for r in t.sort_values("q_next", ascending=False).itertuples()},
        "volatility_5_sessions": _section(lambda: forecast.vol_forecast(s.sig, R)),
        "flag_rule": {"level": forecast.FLAG_LEVEL, "alarm": {"flags": ALARM[0], "within_sessions": ALARM[1]}},
        "guards": {"gap_mask": {"masked": g["masked"], "in_sample_gaps": g["in_sample_gaps"],
                                "sessions_without_any_bar": g["sessions_without_any_bar"],
                                "unscheduled_panel_dates": g["unscheduled_panel_dates"],
                                "no_forecast_for": sorted(set(s.spec["universe"]) - set(t["ticker"]))},
                   "min_days_behind_a_range": K_MIN},
    }


def write_forecast(target: str, source: str = "robinhood") -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"forecast_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; a forecast is written once, before its session")
    s = live_state(source)
    if s.guard["sessions_without_any_bar"] or s.guard["unscheduled_panel_dates"]:
        raise SystemExit(f"the panel is broken: {s.guard['sessions_without_any_bar']} have no bar at all and "
                         f"{s.guard['unscheduled_panel_dates']} are not scheduled sessions; fix the data first")
    fc = make(s, target)
    path.write_text(json.dumps(fc, indent=2, default=float) + "\n")
    return path


# --------------------------------------------------------------------------- 3. scoring

def score(target: str, state: State | None = None, fc: dict | None = None) -> dict:
    """Score a stored forecast on its own source and the masked state (nothing is written here)."""
    fc = fc if fc is not None else json.loads((OUT / f"forecast_{target}.json").read_text())
    source = fc["data"]["source"]
    s = state if state is not None else live_state(source)
    tgt = pd.Timestamp(fc["target_session"])
    if tgt not in s.mk.index:
        raise ValueError(f"no data for {tgt.date()} yet in the {source} source")
    t = s.st[s.st["date"] == tgt]
    names = set(fc["stocks_q_next"])
    keep = names & set(t["ticker"])
    lacking = sorted(names - keep)
    fc2 = {**fc, "stocks_q_next": {k: v for k, v in fc["stocks_q_next"].items() if k in keep}}
    res = forecast.score(fc2, s.mk, s.st[s.st["ticker"].isin(keep)])
    res["source"] = source
    res["scoreable"] = len(lacking) <= UNSCOREABLE_SHARE * len(names)
    if not res["scoreable"]:
        res["flagged"] = None
    res["guard"] = {"origin": fc["made_from_close_of"], "stocks_forecast": len(names), "stocks_scored": len(keep),
                    "left_out": lacking,
                    "masked_on_target": [m for m in s.guard["masked"] if m["date"] == str(tgt.date())],
                    "rule": "a stock-day counts only if the stock has a forecast and a one-session x on the "
                            "target (gap mask); more than 5% of the forecast's stocks left out = unscoreable"}
    return res


BOARD_HEAD = ("\n## Guarded scores (research/live/guard.py; from 2026-12-01)\n\n"
              "| session | count (90% range) | M_pct (90% range) | Brier model / clim | flagged | source |\n"
              "|---|---|---|---|---|---|\n")


def board_row(res: dict) -> str:
    fl = "unscoreable" if not res.get("scoreable", True) else ("yes" if res["flagged"] else "no")
    lo, hi = res["count_range_90"]
    a, b = res["m_pct_range_90"]
    return (f"| {res['target_session']} | {res['realized_count_ge_3sigma']} ({lo:.1f}-{hi:.1f}) | "
            f"{res['realized_m_pct']:.2f} ({a:.2f}-{b:.2f}) | {res['brier_model']:.4f} / "
            f"{res['brier_climatology']:.4f} | {fl} | {res.get('source', '')} |\n")


def append_board(res: dict) -> None:
    board = OUT / "SCOREBOARD.md"
    text = board.read_text() if board.exists() else "# Live forecast scoreboard\n"
    if "## Guarded scores" not in text:
        text = text.rstrip("\n") + "\n" + BOARD_HEAD
    board.write_text(text + board_row(res))


def write_score(target: str, reason: str | None = None) -> Path:
    first = OUT / f"score_{target}_guarded.json"
    res = score(target)
    if not first.exists():
        path = first
        append_board(res)                  # the first score of a session is its scoreboard row
    else:
        if not reason:
            raise SystemExit(f"{first} exists; the first score stands. A rerun needs --reason and is written as a revision")
        k = 2
        while (OUT / f"score_{target}_guarded_r{k}.json").exists():
            k += 1
        path = OUT / f"score_{target}_guarded_r{k}.json"
        res["revision"] = {"number": k, "reason": reason, "first_score": first.name}
    path.write_text(json.dumps(res, indent=2, default=float) + "\n")
    return path


def check(source: str) -> dict:
    """The bar check: stocks whose latest bar follows a missing session, and the masked stock-days."""
    s = live_state(source)
    g = s.guard
    return {"source": source, "latest_session": g["latest_session"], "masked": g["masked"],
            "no_bar_on_latest_session": g["no_bar_on_latest_session"],
            "sessions_without_any_bar": g["sessions_without_any_bar"],
            "unscheduled_panel_dates": g["unscheduled_panel_dates"], "in_sample_gaps": g["in_sample_gaps"],
            "report": s.report}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--target", required=True)
    f.add_argument("--source", default="robinhood", choices=["robinhood", "yahoo"])
    sc = sub.add_parser("score")
    sc.add_argument("--target", required=True)
    sc.add_argument("--reason", default=None)
    ck = sub.add_parser("check")
    ck.add_argument("--source", default="robinhood", choices=["robinhood", "yahoo"])
    a = ap.parse_args()
    if a.cmd == "forecast":
        print("wrote", write_forecast(a.target, a.source))
    elif a.cmd == "score":
        p = write_score(a.target, a.reason)
        r = json.loads(p.read_text())
        print("wrote", p, {k: r.get(k) for k in ("realized_count_ge_3sigma", "count_range_90", "realized_m_pct",
                                                  "m_pct_range_90", "brier_model", "brier_climatology",
                                                  "scoreable", "flagged")})
    else:
        res = check(a.source)
        print(json.dumps(res, indent=1, default=str))
        if res["sessions_without_any_bar"] or res["unscheduled_panel_dates"]:
            sys.exit("the panel is broken (see sessions_without_any_bar / unscheduled_panel_dates); fix the data")
    sys.exit(0)
