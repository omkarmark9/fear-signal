"""Outcomes of the ask-2 pressure rows (section "pressure" of outputs/edge/runs/<run>.csv), for scoreedge.

A row's window is the sessions after its origin through its exit_day (t0+1 .. t0+h, or through the date
of a "by <date>" row). A row resolves when the whole window is published, or earlier when the event has
already happened (y = 1 is final as soon as it is observed). Data for the session in progress is never used.

  key / event                        official series and rule
  ust2y_par  touch_ge_X[_by_D]       Treasury daily par curve, 2-year: max over the window >= X
  ust2y_par  c4_on                   C4 at some close of the window: 2y(t) - 2y(t-63 par days) >= 0.50
  ust30y_tyx close_gt_X              ^TYX close (Cboe 30-year yield index, Yahoo history) > X
  ust30y_tyx shock_rule              ^TYX close >= 5.00 and above the max of the prior 20 closes
  ust30y_par touch_ge_X_by_D         Treasury par 30-year: max over the window >= X
  vix_vix3m  close_ge_C              Cboe official closes VIX / VIX3M >= C (Yahoo closes fill days Cboe has
                                     not posted yet; flag)
  hy_oas     gt_X                    FRED BAMLH0A0HYM2 > X on a window date
  credit     ev5_hy_oas_with_bb_bbb  that, with BAMLH0A1HYBB and BAMLC0A4CBBB both above their values
                                     21 observations earlier
  credit     ev1_*, ev2_*, ev4_*,    the event log outputs/edge/pressure_events.csv (date, event, source, note)
             oracle_one_junk_by_D    once outputs/edge/pressure_checks.csv records a check through the window's
                                     end (y = 0 needs that check; a logged event inside the window is y = 1)
  credit     second_break            any of ev1, ev2, ev4 logged in the window, or ev5's rule
  spy        close_le_L              SPY close <= L
  spy        touch_le_K_by_D         SPY session low <= K (Polymarket settles on 1-minute regular-hours lows:
                                     the daily low can include no extended hours on Yahoo, so it is the same
                                     up to print noise; flag daily_low)
  c9         fires                   at one close: SPY close <= L (L from the run's spy row with the same h),
                                     the replica market gauge < 20 and C4 off (flag resolved_by_replica)
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import pressdata as pdx

ROOT = Path(__file__).resolve().parents[2]
EVENTS = ROOT / "outputs" / "edge" / "pressure_events.csv"
CHECKS = ROOT / "outputs" / "edge" / "pressure_checks.csv"
NY = "America/New_York"


def complete_through(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The last session whose close has happened (16:30 New York rule, as live.run_origin's am run)."""
    from .live import run_origin
    now = now if now is not None else pd.Timestamp.now(tz=NY).tz_localize(None)
    return run_origin("am", now)


class Series:
    """Lazily loaded official series, cut at the last completed session."""

    def __init__(self, cutoff: pd.Timestamp):
        self.cut = cutoff
        self._c = {}

    def _get(self, k, f):
        if k not in self._c:
            s = f()
            self._c[k] = s[s.index <= self.cut]
        return self._c[k]

    def par(self, tenor):
        return self._get(f"par{tenor}", lambda: pdx.par_series(tenor, start="2005-01-01").dropna())

    def yahoo(self, col, t):
        return self._get(f"y{col}{t}", lambda: pdx.ywide(pdx.yahoo(), col)[t].dropna())

    def fred(self, s):
        return self._get(f"f{s}", lambda: pdx.fred(s))

    def vix_ratio(self):
        def f():
            v, v3 = pdx.cboe("VIX"), pdx.cboe("VIX3M")
            filled = []
            for s_, t in ((v, "^VIX"), (v3, "^VIX3M")):
                ys = pdx.ywide(pdx.yahoo(), "close")[t].dropna()
                for d in ys.index[ys.index > s_.index[-1]]:
                    s_.loc[d] = float(ys.loc[d])
                    filled.append(d)
            r = (v / v3).dropna()
            r.attrs["yahoo_filled"] = sorted(set(filled))
            return r
        return self._get("vixr", f)

    def gauge(self):
        def f():
            from .pressure import gauge_replica, spx_panel
            return gauge_replica(pdx.yahoo(), spx_panel())["FG"].dropna()
        return self._get("gauge", f)


def _window(s: pd.Series, origin: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, bool]:
    """Values of s in (origin, end] and whether the window is complete (the series reaches end)."""
    w = s[(s.index > origin) & (s.index <= end)]
    return w, bool(len(s) and s.index.max() >= end)


def _decide(hit: pd.Series, complete: bool):
    if len(hit) and bool(hit.any()):
        return 1, f"{hit[hit].index[0]:%Y-%m-%d}"
    if complete:
        return 0, ""
    return None, ""


def _num(event: str, prefix: str) -> float:
    m = re.match(prefix + r"([0-9.]+)", event)
    return float(m.group(1)) if m else math.nan


def c4_series(y2: pd.Series) -> pd.Series:
    return (y2 - y2.shift(63)) >= 0.50 - 1e-9


def log_events() -> pd.DataFrame:
    if not EVENTS.exists():
        return pd.DataFrame(columns=["date", "event", "source", "note"])
    e = pd.read_csv(EVENTS)
    e["date"] = pd.to_datetime(e["date"])
    return e


def checked_through() -> pd.Timestamp | None:
    if not CHECKS.exists():
        return None
    c = pd.read_csv(CHECKS)
    return pd.to_datetime(c["checked_through"]).max() if len(c) else None


def resolve_row(r: pd.Series, S: Series, run_rows: pd.DataFrame):
    """(y, first_hit_date, flags) or None while unresolved."""
    origin = pd.Timestamp(r["origin"])
    end = pd.Timestamp(r["exit_day"]) if isinstance(r["exit_day"], str) and r["exit_day"] else None
    if end is None:
        return None
    key, ev = r["key"], r["event"]
    fl = []
    if key in ("ust2y_par", "ust30y_par"):
        s = S.par("2 Yr" if key == "ust2y_par" else "30 Yr")
        w, ok = _window(s, origin, end)
        if ev == "c4_on":
            c4 = c4_series(s)
            y, d = _decide(c4[(c4.index > origin) & (c4.index <= end)], ok)
        else:
            X = _num(ev, "touch_ge_")
            y, d = _decide(w >= X - 1e-9, ok)
    elif key == "ust30y_tyx":
        s = S.yahoo("close", "^TYX")
        w, ok = _window(s, origin, end)
        if ev == "shock_rule":
            prior = s.shift(1).rolling(20).max()
            y, d = _decide((w >= 5.00) & (w > prior.reindex(w.index)), ok)
        else:
            y, d = _decide(w > _num(ev, "close_gt_"), ok)
    elif key == "vix_vix3m":
        s = S.vix_ratio()
        w, ok = _window(s, origin, end)
        if any(d_ in s.attrs.get("yahoo_filled", []) for d_ in w.index):
            fl.append("yahoo_fill")
        y, d = _decide(w >= _num(ev, "close_ge_") - 1e-12, ok)
    elif key == "hy_oas" or (key == "credit" and ev in ("ev5_hy_oas_with_bb_bbb", "second_break")):
        hy = S.fred("BAMLH0A0HYM2")
        w, ok = _window(hy, origin, end)
        line = _num(ev, "gt_") if key == "hy_oas" else 4.61
        if key == "hy_oas":
            y, d = _decide(w > line, ok)
        else:
            bb, bbb = S.fred("BAMLH0A1HYBB"), S.fred("BAMLC0A4CBBB")
            J = pd.DataFrame({"hy": hy, "bb": bb, "bbb": bbb}).dropna()
            cond = (J["hy"] > line) & (J["bb"] > J["bb"].shift(21)) & (J["bbb"] > J["bbb"].shift(21))
            cond = cond[(cond.index > origin) & (cond.index <= end)]
            y5, d5 = _decide(cond, ok)
            if ev == "ev5_hy_oas_with_bb_bbb":
                y, d = y5, d5
            else:
                yj, dj = _judgmental(("ev1_", "ev2_", "ev4_"), origin, end)
                if y5 == 1 or yj == 1:
                    y, d = 1, min(x for x in (d5, dj) if x)
                elif y5 == 0 and yj == 0:
                    y, d = 0, ""
                else:
                    y, d = None, ""
                fl.append("event_log")
    elif key == "credit":
        pre = "oracle_one_junk" if ev.startswith("oracle_one_junk") else ev.split("_")[0] + "_"
        y, d = _judgmental((pre,), origin, end)
        fl.append("event_log")
    elif key == "spy" and ev.startswith("close_le_"):
        s = S.yahoo("close", "SPY")
        w, ok = _window(s, origin, end)
        y, d = _decide(w <= _num(ev, "close_le_") + 1e-9, ok)
    elif key == "spy" and ev.startswith("touch_le_"):
        s = S.yahoo("low", "SPY")
        w, ok = _window(s, origin, end)
        y, d = _decide(w <= _num(ev, "touch_le_") + 1e-9, ok)
        fl.append("daily_low")
    elif key == "c9" and ev == "fires":
        sp = run_rows[(run_rows["key"] == "spy") & run_rows["event"].str.startswith("close_le_")
                      & (run_rows["horizon_sessions"] == r["horizon_sessions"])]
        if sp.empty:
            return None
        L = _num(sp["event"].iloc[0], "close_le_")
        s = S.yahoo("close", "SPY")
        w, ok = _window(s, origin, end)
        G = S.gauge()
        c4 = c4_series(S.par("2 Yr"))
        g = G.reindex(w.index)
        c4w = c4.reindex(w.index).fillna(False)
        ok = ok and bool(g.notna().all())
        y, d = _decide((w <= L + 1e-9) & (g < 20.0) & (~c4w), ok)
        fl.append("resolved_by_replica")
    else:
        return None
    if y is None:
        return None
    return int(y), d, ";".join(fl)


def _judgmental(prefixes: tuple, origin: pd.Timestamp, end: pd.Timestamp):
    e = log_events()
    m = e[e["event"].astype(str).str.startswith(prefixes) & (e["date"] > origin) & (e["date"] <= end)]
    if len(m):
        return 1, f"{m['date'].min():%Y-%m-%d}"
    ct = checked_through()
    if ct is not None and ct >= end:
        return 0, ""
    return None, ""


def score_pressure(t: pd.DataFrame, S: Series) -> list:
    """Scored rows for the pressure section of one run file (binary log score and Brier per column)."""
    from .scoreedge import bin_scores
    p = t[t["section"] == "pressure"]
    out = []
    for _, r in p.iterrows():
        res = resolve_row(r, S, p)
        if res is None:
            continue
        y, d, fl = res
        rec = {"run": r["run"], "origin": pd.Timestamp(r["origin"]), "key": r["key"], "section": "pressure",
               "event": r["event"], "h": r["horizon_sessions"], "y": y, "first_hit": d, "exit_day": r["exit_day"],
               "flags_resolution": fl, "market_method": r.get("market_method", "")}
        for col in ("model", "market", "other"):
            v = float(r[col]) if col in r and pd.notna(r[col]) else math.nan
            rec[col] = v
            rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(v, y)
        out.append(rec)
    return out
