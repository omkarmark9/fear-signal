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
  credit     ev1_*, ev2_*, ev4_*,    the event log outputs/edge/pressure_events.csv (date, event, source, note,
             oracle_one_junk_by_D    published_ny) once outputs/edge/pressure_checks.csv records a check through the
                                     window's end (y = 0 needs that check; a logged event inside the window is y = 1)
  credit     second_break            any of ev1, ev2, ev4 logged in the window, or ev5's rule
Amendment A10:
  - (scorer fix, every logged run) the judgmental credit rows (ev1, ev2, ev4, second_break) were logged with a blank
    exit_day; their window is the h sessions after the origin (PRESSURE.md section 1), so the end is the h-th NYSE
    session after t0 (flag exit_day_derived). second_break still waits until the HY OAS series reaches that end.
  - (prospective: rows written by pressure-1.2 or later and logged from A10_FROM_NY on) an event-log row is void
    (never scored) when a qualifying event was published at or before the row's asof_ny: an event dated in (origin,
    end], or, for a row priced on a "by <date>" contract (oracle_one_junk_by_D), any event dated on or before end.
    Publication time: published_ny when the log has it, else 00:00 New York time on the event date (A6's
    convention). Rows logged earlier, or written by an earlier engine (a merge after a run cannot reach back), keep
    the rule they were logged under.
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
EVENT_COLS = ["date", "event", "source", "note", "published_ny"]
# Amendment A10's prospective rules apply to rows logged from this New York time on: the first run after A10's merge is
# Monday 2026-12-14's 06:35 run, and no run is logged between the last run under the earlier rules (2026-12-11_pm,
# written 14:53-15:23) and that run. Rows logged earlier keep the rules they were logged under.
A10_FROM_NY = pd.Timestamp("2026-12-14 00:00")
# ... and to rows written by this engine or a later one (the row's model_version 'pressure-<major>.<minor>|...'), so a
# merge that lands after a run cannot apply them to the rows the earlier code wrote (A10 fixer, V1's M1 concern)
A10_ENGINE = (1, 2)


def pressure_engine(model_version) -> tuple | None:
    """(major, minor) of a pressure row's engine from its model_version ('pressure-1.2|...'), else None."""
    m = re.match(r"pressure-(\d+)\.(\d+)", str(model_version or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def a10_rules_apply(r) -> bool:
    """Amendment A10's prospective event-log rule applies to the row: logged at or after A10_FROM_NY (New York) by
    engine pressure-1.2 or later. Rows logged earlier, or by an earlier engine, keep the rule they were logged under."""
    asof = ny_time(r.get("asof_ny"))
    v = pressure_engine(r.get("model_version"))
    return bool(pd.notna(asof) and asof >= A10_FROM_NY and v is not None and v >= A10_ENGINE)


def complete_through(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The last session whose close has happened (16:30 New York rule, as live.run_origin's am run)."""
    from .live import run_origin
    now = now if now is not None else pd.Timestamp.now(tz=NY).tz_localize(None)
    return run_origin("am", now)


class Series:
    """Lazily loaded official series, cut at the last completed session. Amendment A11 (scorer fix, every logged
    run): a cached file's row counts as a session's close only when the file was fetched after that session's close
    (pressdata.counts_through: the Cboe VIX and VIX3M files and the S&P 500 panel of the gauge, which a pm run
    refreshes at 14:53 and a scorer run before the cache ages out would otherwise read; the Yahoo history has had the
    same guard since A9, and the Treasury and FRED files publish official values only)."""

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
            # A11 (scorer fix): a Cboe row fetched before its session's close is not that session's close
            v, v3 = pdx.capture_cut(pdx.cboe("VIX")), pdx.capture_cut(pdx.cboe("VIX3M"))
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
            spx = spx_panel()
            ct = spx.attrs.get("counts_through")        # A11 (scorer fix): the panel's sessions closed when fetched
            G = gauge_replica(pdx.yahoo(), spx)["FG"].dropna()
            return G[G.index <= pd.Timestamp(ct)] if ct is not None else G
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
        return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "date" else object) for c in EVENT_COLS})
    e = pd.read_csv(EVENTS, dtype={"published_ny": str})
    e["date"] = pd.to_datetime(e["date"])
    if "published_ny" not in e:
        e["published_ny"] = None
    return e


def ny_time(x) -> pd.Timestamp:
    """A logged New York time (naive, or with an offset, converted to New York), else NaT."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)) or str(x).strip() in ("", "nan", "NaT", "<NA>", "None"):
        return pd.NaT
    try:
        t = pd.Timestamp(str(x).strip())
    except (ValueError, TypeError):
        return pd.NaT
    return t.tz_convert(NY).tz_localize(None) if t.tzinfo is not None else t


def published_at(e: pd.DataFrame) -> pd.Series:
    """When each logged event became public (naive New York time): published_ny when recorded, else 00:00 New York
    time on the event date (A6's convention; an unparseable published_ny falls back the same way)."""
    pub = pd.Series([ny_time(x) for x in e.get("published_ny", pd.Series(index=e.index, dtype=object))],
                    index=e.index, dtype="datetime64[ns]")
    return pub.fillna(e["date"].dt.normalize())


def checked_through() -> pd.Timestamp | None:
    if not CHECKS.exists():
        return None
    c = pd.read_csv(CHECKS)
    return pd.to_datetime(c["checked_through"]).max() if len(c) else None


def window_end(r: pd.Series) -> tuple[pd.Timestamp | None, bool]:
    """(the row's window end, whether it was derived). The logged exit_day; for a judgmental credit row logged with a
    blank exit_day (ev1, ev2, ev4, second_break before A10), the h-th NYSE session after the origin (A10)."""
    x = r.get("exit_day")
    if isinstance(x, str) and x:
        return pd.Timestamp(x), False
    if isinstance(x, pd.Timestamp) and pd.notna(x):
        return x, False
    h = pd.to_numeric(pd.Series([r.get("horizon_sessions")]), errors="coerce").iloc[0]
    if r.get("key") != "credit" or not np.isfinite(h) or h < 1:
        return None, False
    from . import livedata
    return pd.Timestamp(livedata.sessions_after(pd.Timestamp(r["origin"]), int(h))[int(h) - 1]), True


def resolve_row(r: pd.Series, S: Series, run_rows: pd.DataFrame):
    """(y, first_hit_date, flags) or None while unresolved (or void: see resolve_status)."""
    st, val = resolve_status(r, S, run_rows)
    return val if st == "resolved" else None


def resolve_status(r: pd.Series, S: Series, run_rows: pd.DataFrame) -> tuple[str, object]:
    """("resolved", (y, first_hit_date, flags)), ("void", cause) or ("pending", None)."""
    origin = pd.Timestamp(r["origin"])
    end, derived = window_end(r)
    if end is None:
        return "pending", None
    key, ev = r["key"], r["event"]
    fl = ["exit_day_derived"] if derived else []
    # Amendment A10 (prospective): when the row was logged, for the void rule of the event-log rows (_judgmental);
    # None for a row the rule does not reach (logged before A10_FROM_NY, or by an engine before pressure-1.2)
    asof = ny_time(r.get("asof_ny")) if a10_rules_apply(r) else None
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
                yj, dj = _judgmental(("ev1_", "ev2_", "ev4_"), origin, end, asof)
                if yj == "void":
                    return "void", "event_public_before_logged"
                if y5 == 1 or yj == 1:
                    y, d = 1, min(x for x in (d5, dj) if x)
                elif y5 == 0 and yj == 0:
                    y, d = 0, ""
                else:
                    y, d = None, ""
                fl.append("event_log")
    elif key == "credit":
        pre = "oracle_one_junk" if ev.startswith("oracle_one_junk") else ev.split("_")[0] + "_"
        y, d = _judgmental((pre,), origin, end, asof, since_contract=ev.startswith("oracle_one_junk"))
        if y == "void":
            return "void", "event_public_before_logged"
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
            return "pending", None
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
        return "pending", None
    if y is None:
        return "pending", None
    return "resolved", (int(y), d, ";".join(fl))


def _judgmental(prefixes: tuple, origin: pd.Timestamp, end: pd.Timestamp, asof: pd.Timestamp | None = None,
                since_contract: bool = False):
    """(y, first event date), (None, "") while unresolved, or ("void", "") (Amendment A10, rows logged from
    A10_FROM_NY on by pressure-1.2 or later; resolve_status passes asof only for those): a qualifying event was public
    when the row was logged. An am run is logged the morning after
    its origin, so an event of that evening, night or weekend lies inside the row's window but was known when the
    row was written. A row priced on a "by <date>" contract (since_contract) is also void after a qualifying event
    dated on or before its origin: the contract had settled although the row's window (t0+1 ..) excludes it."""
    e = log_events()
    fam = e["event"].astype(str).str.startswith(prefixes)
    if asof is not None and pd.notna(asof) and asof >= A10_FROM_NY:
        q = fam & (e["date"] <= end) & ((e["date"] > origin) | bool(since_contract))
        if bool((published_at(e[q]) <= asof).any()):
            return "void", ""
    m = e[fam & (e["date"] > origin) & (e["date"] <= end)]
    if len(m):
        return 1, f"{m['date'].min():%Y-%m-%d}"
    ct = checked_through()
    if ct is not None and ct >= end:
        return 0, ""
    return None, ""


def score_pressure(t: pd.DataFrame, S: Series, void: list | None = None) -> list:
    """Scored rows for the pressure section of one run file (binary log score and Brier per column). `void` (a list),
    when given, collects the rows A10's event-log rule voids."""
    from .scoreedge import bin_scores
    p = t[t["section"] == "pressure"]
    out = []
    for _, r in p.iterrows():
        st, res = resolve_status(r, S, p)
        if st == "void":
            if void is not None:
                end, _ = window_end(r)
                void.append({"run": r["run"], "origin": pd.Timestamp(r["origin"]), "key": r["key"], "section": "pressure",
                             "event": r["event"], "h": r["horizon_sessions"], "market_method": r.get("market_method", ""),
                             "exit_day": end, "cause": res})
            continue
        if st != "resolved":
            continue
        y, d, fl = res
        end, derived = window_end(r)
        # A11 (D-T0(a)): the session date that resolved the row: its first hit (y = 1), else its window's end
        rec = {"run": r["run"], "origin": pd.Timestamp(r["origin"]), "key": r["key"], "section": "pressure",
               "event": r["event"], "h": r["horizon_sessions"], "y": y, "first_hit": d,
               "exit_day": f"{end:%Y-%m-%d}" if derived else r["exit_day"],
               "resolved_on": d if (y == 1 and d) else f"{end:%Y-%m-%d}",
               "flags_resolution": fl, "market_method": r.get("market_method", "")}
        for col in ("model", "market", "other"):
            v = float(r[col]) if col in r and pd.notna(r[col]) else math.nan
            rec[col] = v
            rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(v, y)
        out.append(rec)
    return out
