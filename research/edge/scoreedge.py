"""Forward scoring of the edge run files and the promotion tracker (research/edge/PREREG_P.md section 10).

Every run file (outputs/edge/runs/<origin>_<run>.csv) is a forecast logged before its outcome. This module
resolves outcomes from official daily bars once they are known and scores each forecast with proper scoring
rules, for the model (P), the market (Q), the owner's convention (B0) and the K1 challenger:

  exit   the owner's rule from S0 = the official close of the origin session: target (a session high at
         or above 1.20 x S0; a gap-up fills at the open), stop (a close at or below 0.85 x S0), else time exit
         at the recorded exit session. Categorical log score over {target, stop, time} (probabilities
         floored at 1e-4 and renormalised) and the three-outcome Brier score. From engine edge-live-1.4 on, the
         wide file's B1S challenger (b1s_target, b1s_stop, b1s_time; A10) is scored the same way as 'b1s',
         paired against the model; it is reported only and never enters section 10 or any sizing.
  drop   x3_next_session: the low of the session the row names (its exit_day, the next session) at least
         3 sigma_MAD below the origin close (binary; A10: the bar dated exit_day, not the first bar after the
         origin); front_close_le_level: the close at the front pre-event expiry at or below the recorded level.
  pressure  the ask-2 rows (research/edge/pressres.py): binary log score and Brier per column against the
         official series; the judgmental credit rows resolve from the event log once a check covers the window.
The SMH call rows are not scored here (their outcome needs the option's own quotes along the path). When
research/edge/callres.py exists, its resolve_call_rows(rows, archive_dir, asof=today) is called and its result is
reported apart (summary 'call_rows_informational'): never in the promotion tracker.

Reported beside the scores, never changing them (A10):
  - 'Q approximate (section 9)' on the x3_next_session block, for every run;
  - react_inside_window (M3): an exit row whose window (origin, exit_day] contains the reaction session of a
    report confirmed in a later earnings snapshot (data/raw/earnings_pit); summary 'react_inside_window', a column
    in rows.csv, and per episode n_react_inside with d_without_react_inside;
  - pressure_market_clean (R5/PS-2): the pressure scores again on the rows whose logged market passes A10's quote
    rule (pressure.pressure_market_clean on the book recorded in each row), with the informational tracker.

Void rule (Amendment A10, scorer fix): a bar-resolved row (exit, x3_next_session, front_close_le_level) that
has not resolved, and has no official bar on its resolving day (or none on its origin), once 5 completed
sessions of the bar files follow that day, is void: never scored, listed in summary 'void'. The decision reads
only which bars exist, never prices. A row that resolved earlier (a target or stop hit) stays resolved.

Outputs: outputs/edge/scores/rows.csv (one row per resolved name-event; from A11 every row carries resolved_on, the
New York session date of the official bar that resolved it: exits the bar resolve_exit stopped on, x3 its bar, the
front row its expiry close, a pressure row its first hit (y = 1) or its window's end (y = 0)), outputs/edge/scores/summary.json
(mean paired differences model - market with a moving-block bootstrap over origin dates, calibration in
the large, the VIX source, void rows and the promotion tracker).

Promotion (section 10, fixed): selloff episodes = sessions whose VIX close is >= 1.25 x its prior 50-session
mean, > 5 sessions apart, from the first logged run on; for each, the 3:15pm run of the episode's first day
(else the next session's 6:12am run); d_e = mean over names of (exit log score P - exit log score Q). P may
size trades only when >= 12 episodes are resolved, mean d_e > 0 with t >= 2, and t >= 2 without the most
influential episode. Until then every Kelly column is informational.
Implementation (Amendment A10, scorer fixes; the rule is unchanged):
  - VIX closes: Cboe's official history, FRED VIXCLS only for dates Cboe lacks, NYSE sessions only, nothing after
    the last completed session (vix_closes; summary 'vix_source' says how fresh the series is).
  - Source run: '<e>_pm' when that run was logged, else '<e>_am' (the next session's morning run, whose file is
    named for its origin e), chosen from the logged run names, never from which rows have resolved; no other run
    is ever substituted.
  - An episode is resolved when every eligible forecast of its source run (exits: names with a model and a market
    probability for target, stop and time; pressure: rows with both) is resolved or void; d_e is the mean over its
    resolved names. Until then it is listed under 'pending' (counts only: a d over the names resolved so far would
    be selected by their outcomes). Episodes whose source run has no eligible forecast are listed under
    'no_forecast'.

Early stop (Amendment A11, research/edge/earlystop.py): summary 'earlystop' gives, per section (exit, drop), the
state (waiting / read_due / read / retired / lapsed), the read dates, the counts (units complete, pending and
all-void, void rows, the minimum; this block shows no statistic before a read is made) and every read made (2027-06-10 and
2027-12-10; ordinary days only; Newey-West t against c(n, L), with the model-minus-market offset of its units). A taken read, made or not, is recorded in
outputs/edge/scores/earlystop_state.json and stands as recorded; a section it retires leaves section 10 (promotion
'excluded_A11') and the next runs write its model column blank (flag retired_A11).

  python -m research.edge.scoreedge [--bars FILE]
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, earlystop, evalp, evalrun

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
SCORES = ROOT / "outputs" / "edge" / "scores"
UP, DN = 1.20, 0.85
RUN_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}_(am|pm)\.csv$")   # the combined run files only (no dev tags)
FLOOR = 1e-4
MIN_EPISODES, T_MIN = 12, 2.0
EXIT_EVENTS = ("target", "stop", "time")
VOID_AFTER = 5            # completed sessions after a row's resolving day with no official bar: void (A10)
# A10 (R7): section 9 flags the x3 market as approximate (options price the expiry distribution, not one session's
# low); the summary block says so for every run, those logged before A10 included. Scores are unchanged.
BLOCK_LABELS = {"drop:x3_next_session": "Q approximate (section 9)"}
SELLOFF_RATIO, BASE_SESSIONS, EPISODE_GAP = 1.25, 50, 5


def latest_bars(path: str | None = None, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Official daily bars for scoring (Amendment A9): the record's newest bar file by information time
    (data.record_bar_files: daily_<D>_am, written the next morning, outranks daily_<D>_pm; tagged development files
    are never read), a pm file's origin row (the session so far) dropped, and nothing after the last completed
    session (pressres.complete_through, the 16:30 New York rule). An unresolved forecast waits for official bars."""
    if path:
        d = data.load_daily(Path(path))
    else:
        files = data.record_bar_files(ROOT / "data" / "raw" / "edge" / "yahoo_live")
        if not files:
            d = data.load_daily(None)
        else:
            f, origin, run = files[-1]
            d = data.complete_sessions(data.load_daily(f), origin, run)
    if cutoff is None:
        from . import pressres
        cutoff = pressres.complete_through()
    return d[d["date"] <= pd.Timestamp(cutoff).normalize()].reset_index(drop=True)


def resolve_exit_on(bars: pd.DataFrame, origin: pd.Timestamp, exit_day: pd.Timestamp):
    """(outcome 0/1/2, sessions held, return, resolved_on) or None while unresolved; resolved_on is the date of the
    official bar that resolved the row (A11 D-T0(a)). bars: one name, indexed by date."""
    if origin not in bars.index:
        return None
    s0 = float(bars.loc[origin, "close"])
    after = bars[(bars.index > origin) & (bars.index <= exit_day)]
    for k, (d, r) in enumerate(after.iterrows(), start=1):
        if r["open"] >= UP * s0:
            return 0, k, r["open"] / s0 - 1, pd.Timestamp(d).normalize()
        if r["high"] >= UP * s0:
            return 0, k, UP - 1, pd.Timestamp(d).normalize()
        if r["close"] <= DN * s0:
            return 1, k, r["close"] / s0 - 1, pd.Timestamp(d).normalize()
    if len(after) and after.index[-1] == exit_day:
        return 2, len(after), float(after["close"].iloc[-1]) / s0 - 1, pd.Timestamp(after.index[-1]).normalize()
    return None


def resolve_exit(bars: pd.DataFrame, origin: pd.Timestamp, exit_day: pd.Timestamp):
    """(outcome 0/1/2, sessions held, return) or None while unresolved. bars: one name, indexed by date."""
    res = resolve_exit_on(bars, origin, exit_day)
    return None if res is None else res[:3]


def day_str(d) -> str:
    """resolved_on as written in rows.csv: the New York session date, YYYY-MM-DD (A11 D-T0(a))."""
    return f"{pd.Timestamp(d):%Y-%m-%d}"


def cat_scores(p: np.ndarray, y: int) -> tuple[float, float]:
    p = np.asarray(p, float)
    if not np.all(np.isfinite(p)):
        return np.nan, np.nan
    q = np.clip(p, FLOOR, 1.0)
    q = q / q.sum()
    return float(math.log(q[y])), float(np.sum((p / p.sum() - np.eye(3)[y]) ** 2))


def bin_scores(p: float, y: int) -> tuple[float, float]:
    if not np.isfinite(p):
        return np.nan, np.nan
    q = min(max(p, FLOOR), 1 - FLOOR)
    return float(math.log(q) if y else math.log(1 - q)), float((p - y) ** 2)


def _day(x) -> pd.Timestamp | None:
    """A logged date cell as a Timestamp, or None when blank."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    t = pd.to_datetime(x, errors="coerce")
    return None if pd.isna(t) else pd.Timestamp(t).normalize()


def panel_sessions(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """The completed sessions the bar files hold: dates on which any name has an official bar, NYSE sessions only
    (an index ticker's stray bar on an exchange holiday is not a session)."""
    if bars is None or not len(bars):
        return pd.DatetimeIndex([])
    from . import livedata
    d = pd.DatetimeIndex(sorted(pd.to_datetime(bars["date"]).dt.normalize().unique()))
    return d[np.asarray(livedata._livecal().is_session(d), bool)]


def void_cause(b: pd.DataFrame | None, origin: pd.Timestamp, day: pd.Timestamp, sess: pd.DatetimeIndex) -> str | None:
    """Amendment A10's void rule for a row that has not resolved: it is void once VOID_AFTER completed sessions of the
    bar files follow its resolving day `day` and the name has no official bar on that day. A row whose name has no
    official bar on its origin (or no bars at all) can never resolve: it is void once VOID_AFTER completed sessions
    follow the origin, so its episode does not wait for the exit day (A10 fixer, V1's R3 concern). Only which bars
    exist is read, never their prices. None while the row can still resolve."""
    def n_after(d) -> int:
        return int(len(sess) - sess.searchsorted(d, side="right"))
    if b is None or not len(b):
        return "no_bars" if n_after(origin) >= VOID_AFTER else None
    if origin not in b.index:
        return "no_origin_bar" if n_after(origin) >= VOID_AFTER else None
    if day is None or pd.isna(day):
        return None
    if n_after(day) < VOID_AFTER:
        return None
    if day not in b.index:
        return "no_bar_on_exit_day"
    return None


def score_run(fn: Path, bars: pd.DataFrame, today: pd.Timestamp, void: list | None = None) -> list:
    """Resolved and scored rows of one run file's exit and drop sections. `void` (a list), when given, collects the
    rows that the void rule retires (A10)."""
    t = pd.read_csv(fn)
    if t.empty:
        return []
    wide_fn = fn.with_name(fn.name.replace(".csv", ".wide.csv"))
    wide = pd.read_csv(wide_fn).set_index("name") if wide_fn.exists() else pd.DataFrame()
    run, origin = t["run"].iloc[0], pd.Timestamp(t["origin"].iloc[0])
    out = []
    by = {n: g.set_index("date").sort_index() for n, g in bars.groupby("ticker")}
    sess = panel_sessions(bars) if void is not None else pd.DatetimeIndex([])
    b1s_cols = ["b1s_target", "b1s_stop", "b1s_time"]
    has_b1s = set(b1s_cols) <= set(wide.columns)

    def retire(name, section, event, day, cause):
        void.append({"run": run, "origin": origin, "key": name, "section": section, "event": event,
                     "exit_day": day, "cause": cause})

    for name, g in t[t["section"] == "exit"].groupby("key"):
        ev = g.set_index("event")
        if not set(EXIT_EVENTS) <= set(ev.index):
            continue
        ex = pd.Timestamp(ev.loc["target", "exit_day"])
        b = by.get(name)
        res = resolve_exit_on(b, origin, ex) if b is not None else None
        if res is None:
            if void is not None:
                cause = void_cause(b, origin, _day(ev.loc["target", "exit_day"]), sess)
                if cause:
                    retire(name, "exit", "exit3", ex, cause)
            continue
        y, days, ret, on = res
        rec = {"run": run, "origin": origin, "key": name, "section": "exit", "event": "exit3", "y": y,
               "days": days, "ret": ret, "exit_day": ex, "resolved_on": day_str(on)}
        for col in ("model", "market", "owner", "other"):
            ls, br = cat_scores(ev.loc[list(EXIT_EVENTS), col].to_numpy(float), y)
            rec[f"ls_{col}"], rec[f"br_{col}"] = ls, br
        # A10: the B1S challenger (wide file, engine edge-live-1.4 on): reported beside the model, never promoted
        if has_b1s and name in wide.index:
            rec["ls_b1s"], rec["br_b1s"] = cat_scores(wide.loc[name, b1s_cols].to_numpy(float), y)
        out.append(rec)
    for name, g in t[t["section"] == "drop"].groupby("key"):
        b = by.get(name)
        ev = g.set_index("event")
        s0 = float(b.loc[origin, "close"]) if b is not None and origin in b.index else None
        if "x3_next_session" in ev.index and name in wide.index:
            sm = float(wide.loc[name, "sig_mad"]) if "sig_mad" in wide.columns else np.nan
            # Amendment A10: the row resolves on the session it names (exit_day); a row logged without one (before
            # A9) on the first bar after the origin, as before
            x3_day = _day(ev.loc["x3_next_session"].get("exit_day"))
            bar = bar_day = None
            if s0 is not None:
                if x3_day is not None:
                    bar, bar_day = (b.loc[x3_day], x3_day) if x3_day in b.index else (None, None)
                else:
                    nxt = b[b.index > origin]
                    bar, bar_day = (nxt.iloc[0], nxt.index[0]) if len(nxt) else (None, None)
            if bar is not None and np.isfinite(sm):
                y = int(float(bar["low"]) <= s0 * math.exp(-3.0 * sm))
                rec = {"run": run, "origin": origin, "key": name, "section": "drop", "event": "x3_next_session", "y": y,
                       "resolved_on": day_str(bar_day)}
                for col in ("model", "market", "other"):
                    rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(float(ev.loc["x3_next_session", col]), y)
                out.append(rec)
            elif void is not None and np.isfinite(sm):
                cause = void_cause(b, origin, x3_day, sess)
                if cause:
                    retire(name, "drop", "x3_next_session", x3_day, cause)
        if "front_close_le_level" in ev.index and name in wide.index:
            fe = pd.Timestamp(wide.loc[name, "front_expiry"]) if pd.notna(wide.loc[name].get("front_expiry")) else None
            lvl_rel = float(wide.loc[name, "front_level"]) / float(wide.loc[name, "S0"]) if "front_level" in wide else np.nan
            if fe is not None and np.isfinite(lvl_rel):
                if s0 is not None and fe in b.index:
                    y = int(float(b.loc[fe, "close"]) <= s0 * lvl_rel)
                    rec = {"run": run, "origin": origin, "key": name, "section": "drop", "event": "front_close_le_level", "y": y,
                           "resolved_on": day_str(fe)}
                    for col in ("model", "market", "other"):
                        rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(float(ev.loc["front_close_le_level", col]), y)
                    out.append(rec)
                elif void is not None:
                    cause = void_cause(b, origin, fe.normalize(), sess)
                    if cause:
                        retire(name, "drop", "front_close_le_level", fe, cause)
    return out


def paired(df: pd.DataFrame, a: str, b: str) -> dict:
    d = df.dropna(subset=[a, b])
    if d.empty:
        return {"n": 0}
    per = (d[a] - d[b]).groupby(d["origin"]).mean().sort_index()
    se = evalrun.block_bootstrap_se(per.to_numpy(), block=13) if len(per) >= 3 else np.nan
    return {"n": int(len(d)), "n_origins": int(len(per)), "mean": float(per.mean()), "se": se,
            "t": float(per.mean() / se) if se and np.isfinite(se) and se > 0 else np.nan}


# ------------------------------------------------------------------ section 10: VIX series and episodes

def vix_closes(cutoff: pd.Timestamp | None = None, refresh: bool = True) -> tuple[pd.Series, dict]:
    """Section 10's VIX closes (Amendment A10, scorer fix): Cboe's official history (pressdata.cboe, the file the
    pressure part reads, refreshed when older than 3 hours) is primary; FRED VIXCLS through pressdata.fred (refreshed
    when older than 12 hours; the same Cboe closes, posted about a day later) fills only dates Cboe's file lacks, and
    Cboe wins on shared dates. NYSE sessions only (the rule counts sessions; both files carry non-session dates such
    as 2026-11-26), nothing after the last completed session (pressres.complete_through). Either source may fail
    without stopping the tracker. Before A10 the scorer read data/raw/edge/fred/VIXCLS.csv, which no job refreshed
    (it ended 2026-12-09), so the 2026-12-10 selloff day was invisible to it.

    Amendment A11 (scorer fix): a Cboe row dated after the session that had closed when the file was fetched
    (pressdata.counts_through; a pm run refreshes the file at 14:53) is dropped and listed under capture_cut.

    Returns (closes, record): the record gives each source's last date or error, the dates FRED filled, the last
    date used, the cutoff, and stale = the last date used is before the cutoff. refresh=False reads the cached files
    as they are (a research read of a past window; the tracker always refreshes)."""
    from . import livedata, pressdata as pdx, pressres
    cut = pd.Timestamp(cutoff if cutoff is not None else pressres.complete_through()).normalize()
    info = {"primary": "cboe_VIX (pressdata.cboe)", "fill": "fred_VIXCLS (pressdata.fred)", "cutoff": str(cut.date())}
    age = {} if refresh else {"max_age_h": math.inf}
    if not refresh:
        info["refresh"] = False
    parts = {}
    for k, f in (("cboe_VIX", lambda: pdx.cboe("VIX", **age)), ("fred_VIXCLS", lambda: pdx.fred("VIXCLS", **age))):
        try:
            raw = f()
            ct = getattr(raw, "attrs", {}).get("counts_through")
            s = pd.to_numeric(raw, errors="coerce").dropna()
            s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if ct is not None and (s.index > pd.Timestamp(ct)).any():
                # A11 (scorer fix): a row fetched before its session's close is not a close (FRED may fill it later)
                info.setdefault("capture_cut", {})[k] = {"counts_through": f"{pd.Timestamp(ct):%Y-%m-%d}",
                                                         "dropped": [f"{d:%Y-%m-%d}" for d in s.index[s.index > ct]]}
                s = s[s.index <= pd.Timestamp(ct)]
            if s.empty:
                raise ValueError("empty series")
            parts[k] = s.astype(float)
            info[k] = {"last": str(s.index.max().date())}
        except Exception as ex:          # one source down: the other still serves
            info[k] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
    v = parts.get("cboe_VIX", pd.Series(dtype=float))
    if "fred_VIXCLS" in parts:
        f = parts["fred_VIXCLS"]
        v = pd.concat([v, f[~f.index.isin(v.index)]]).sort_index()
    if len(v):
        keep = np.asarray(livedata._livecal().is_session(v.index), bool)
        info["non_session_dates_dropped"] = int((~keep).sum())
        v = v[keep]
        v = v[v.index <= cut]
    if "fred_VIXCLS" in parts and "cboe_VIX" in parts:
        filled = v.index[~v.index.isin(parts["cboe_VIX"].index)]
        info["fred_filled"] = {"n": int(len(filled)), "last": [str(d.date()) for d in filled[-5:]]}
    used = v.index.max() if len(v) else None
    info.update(used_through=str(used.date()) if used is not None else None, n_sessions=int(len(v)),
                stale=bool(used is None or used < cut))
    return v.rename("VIX"), info


def selloff_days(v: pd.Series) -> tuple[list, list]:
    """(selloff days, episode first days) of section 10's proxy on a session-indexed close series: a selloff day's
    close is >= 1.25 x the mean of the prior 50 closes; a selloff day starts an episode when the previous selloff
    day is more than 5 sessions earlier."""
    v = v.dropna()
    base = v.rolling(BASE_SESSIONS).mean().shift(1)
    days = list(v.index[(v >= SELLOFF_RATIO * base).to_numpy()])
    pos = {d: i for i, d in enumerate(v.index)}
    eps, last = [], None
    for d in days:
        if last is None or pos[d] - pos[last] > EPISODE_GAP:
            eps.append(d)
        last = d
    return days, eps


def row_id(section: str, key, event=None, h=None, market_method=None) -> str:
    """A forecast's identity inside one run: the name for an exit; (key, event, horizon, market) for a pressure row
    (the same event can be quoted on two venues, e.g. Polymarket and Kalshi)."""
    if section == "exit":
        return str(key)
    hh = pd.to_numeric(pd.Series([h]), errors="coerce").iloc[0]
    mm = "" if market_method is None or (isinstance(market_method, float) and not np.isfinite(market_method)) \
        else str(market_method)
    return f"{key}|{event}|h{int(hh) if np.isfinite(hh) else ''}|{mm}"


def eligible_keys(files: list) -> dict:
    """{(run, section): set of row ids} of the forecasts the promotion tracker needs from each run, read from the
    logged files only, so an episode's denominator never depends on outcomes (Amendment A10): exit names with a
    numeric model and market probability for all of target, stop and time (A4: a name whose market is withheld is
    outside the P - Q score); pressure rows with a numeric model and market."""
    out = {}
    for fn in files:
        t = pd.read_csv(fn, low_memory=False)
        if t.empty or "section" not in t:
            continue
        run = str(t["run"].iloc[0])
        ok = pd.to_numeric(t["model"], errors="coerce").notna() & pd.to_numeric(t["market"], errors="coerce").notna()
        sec = t["section"].astype(str)
        ex = t.assign(ok=ok)[(sec == "exit") & t["event"].isin(EXIT_EVENTS)]
        g = ex.groupby("key")["ok"].agg(["sum", "size"])
        out[(run, "exit")] = {row_id("exit", k) for k in g.index[((g["sum"] == 3) & (g["size"] == 3)).to_numpy()]}
        p = t[(sec == "pressure") & ok]
        out[(run, "pressure")] = {row_id("pressure", r["key"], r["event"], r.get("horizon_sessions"), r.get("market_method"))
                                  for _, r in p.iterrows()}
    return out


def eligible_counts(files: list) -> dict:
    """{(run, section): number of eligible forecasts} (see eligible_keys)."""
    return {k: len(v) for k, v in eligible_keys(files).items()}


def _ids(df: pd.DataFrame, section: str) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype=str)
    if section == "exit":
        return df["key"].astype(str)
    return pd.Series([row_id(section, r["key"], r["event"], r.get("h"), r.get("market_method")) for _, r in df.iterrows()],
                     index=df.index, dtype=str)


def void_ids(void_rows: list) -> dict:
    """{(run, section): set of row ids} of void rows (scoreedge's bar rule; pressres's event-log rule)."""
    out = {}
    for v in void_rows:
        sec = v["section"]
        if sec not in ("exit", "pressure"):
            continue
        rid = row_id(sec, v["key"], v.get("event"), v.get("h"), v.get("market_method"))
        out.setdefault((str(v["run"]), sec), set()).add(rid)
    return out


def promotion(rows: pd.DataFrame, vix: pd.Series, first_origin: pd.Timestamp, section: str = "exit", *,
              runs: set, eligible: dict, void: dict | None = None, marks: dict | None = None) -> dict:
    """The standing promotion rule on one section's rows (exit: the sizing decision; pressure: the market-
    comparable ask-2 rows, informational).

    runs: the logged run names ('<origin>_<am|pm>', from the run files); eligible: eligible_keys(files); void:
    void_ids(...). Amendment A10 (implementation of section 10; the rule is unchanged): an episode's source is
    '<e>_pm' if that run was logged, else '<e>_am' (the next session's morning run is named for its origin e; the
    code used to look up '<next session>_am', the run made two sessions after the episode); no other run is
    substituted. The episode counts once every eligible forecast of that run is resolved or void, with d_e over its
    resolved names; until then it is 'pending' with counts only.
    marks (A10, presentation; M3): {(run, section): row ids} whose confirmed report falls inside the scored window
    (react_inside_marks). When given, every resolved episode also shows n_react_inside and d_without_react_inside
    (d_e over its other resolved names; None when no name is left), and a pending one its n_react_inside when any;
    d_e itself, and the rule, are unchanged."""
    _, firsts = selloff_days(vix)
    eps = [d for d in firsts if d >= first_origin]
    need = {"section", "run", "key", "ls_model", "ls_market"}
    if rows is None or rows.empty or not need <= set(rows.columns):
        ex = pd.DataFrame(columns=sorted(need))
    else:
        ex = rows[(rows["section"] == section)].dropna(subset=["ls_model", "ls_market"])
    void = void or {}
    res, pending, nof = [], [], []
    for e in eps:
        day = f"{e:%Y-%m-%d}"
        if f"{day}_pm" in runs:
            run, src = f"{day}_pm", "pm"
        elif f"{day}_am" in runs:
            run, src = f"{day}_am", "next_morning_am"
        else:
            nof.append({"episode": day, "reason": "no run logged", "looked_for": [f"{day}_pm", f"{day}_am"]})
            continue
        E = eligible.get((run, section), set())
        if not E:
            nof.append({"episode": day, "source": src, "run": run, "reason": "no eligible forecast in the run"})
            continue
        got = ex[ex["run"].astype(str) == run]
        gid = _ids(got, section)
        got = got[gid.isin(E).to_numpy()]
        gid = gid[gid.isin(E)]
        first = ~gid.duplicated().to_numpy()          # one scored row per forecast; gid kept aligned with got
        got, gid = got[first], gid[first]
        R = set(gid)
        V = (void.get((run, section), set()) & E) - R
        rec = {"episode": day, "source": src, "run": run, "n_eligible": len(E), "n_resolved": len(R), "n_void": len(V)}
        if V:
            rec["void"] = sorted(V)
        M = (marks.get((run, section), set()) & E) if marks is not None else set()
        if R | V >= E:
            if not R:
                nof.append(dict(rec, reason="every eligible forecast is void"))
                continue
            rec.update(n_names=len(R), d=float((got["ls_model"] - got["ls_market"]).mean()))
            if marks is not None:
                keep = ~gid.isin(M).to_numpy()
                rec["n_react_inside"] = int(len(R & M))
                rec["d_without_react_inside"] = (float((got["ls_model"] - got["ls_market"])[keep].mean())
                                                 if keep.any() else None)
            res.append(rec)
        else:
            if M:
                rec["n_react_inside"] = len(M)
            pending.append(rec)
    x = np.array([r["d"] for r in res])
    out = {"episodes": res, "pending": pending, "no_forecast": nof, "n_resolved": int(len(x)),
           "rule": f">= {MIN_EPISODES} episodes, mean > 0, t >= {T_MIN}, "
           "and t >= 2 without the most influential episode"}
    if len(x) >= 2:
        t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
        i = int(np.argmax(np.abs(x - x.mean())))
        xr = np.delete(x, i)
        tr = xr.mean() / (xr.std(ddof=1) / math.sqrt(len(xr))) if len(xr) >= 2 else np.nan
        out.update(mean=float(x.mean()), t=float(t), t_without_most_influential=float(tr))
        out["promoted"] = bool(len(x) >= MIN_EPISODES and x.mean() > 0 and t >= T_MIN and tr >= T_MIN)
    else:
        out["promoted"] = False
    if marks is not None:                       # A10 (M3): beside the rule, never part of it
        xw = np.array([r["d_without_react_inside"] for r in res if r.get("d_without_react_inside") is not None])
        sens = {"n_episodes": int(len(xw)), "n_names_marked": int(sum(r.get("n_react_inside", 0) for r in res))}
        if len(xw) >= 2 and xw.std(ddof=1) > 0:
            sens.update(mean=float(xw.mean()), t=float(xw.mean() / (xw.std(ddof=1) / math.sqrt(len(xw)))))
        out["without_react_inside"] = sens
    return out


# ------------------------------------------------------------------ A10 presentation: reports inside exit windows (M3)

EARNINGS_PIT = ROOT / "data" / "raw" / "earnings_pit"


def confirmed_reports(pit_dir: Path | None = None) -> pd.DataFrame:
    """Report dates as the calendar recorded them when published (Amendment A10, M3; never inferred from prices):
    Robinhood's earnings snapshots (data/raw/earnings_pit; each lists the universe's reports in a 14-day window), the
    rows it marks verified or reports with an actual EPS. A date that a later snapshot of the same name no longer lists
    although its window covers that date was moved: it is dropped. Columns: ticker, report_date, timing, recorded_utc
    (the snapshot that last listed it), file."""
    cols = ["ticker", "report_date", "timing", "recorded_utc", "file"]
    snaps, rows = [], []
    for fn in sorted(Path(pit_dir or EARNINGS_PIT).glob("2*.json")):
        try:
            x = json.load(open(fn))
            inp = x.get("input") or {}
            w0 = pd.Timestamp(inp["start_date"]).normalize()
            w1 = w0 + pd.Timedelta(days=int(inp["days"]))
        except Exception:
            continue
        stamp = str(x.get("fetched_utc") or "")
        listed = set()
        for r in ((x.get("payload") or {}).get("data") or {}).get("results") or []:
            rep = r.get("report") or {}
            if not rep.get("date") or not r.get("symbol"):
                continue
            d = pd.Timestamp(rep["date"]).normalize()
            listed.add((r["symbol"], d))
            actual = (r.get("eps") or {}).get("actual")
            if rep.get("verified") is True or actual not in (None, ""):
                rows.append({"ticker": r["symbol"], "report_date": d, "timing": rep.get("timing"),
                             "recorded_utc": stamp, "file": fn.name})
        snaps.append((stamp, w0, w1, set(inp.get("symbols") or []), listed))
    keep = [r for r in rows
            if not any(st > r["recorded_utc"] and w0 <= r["report_date"] < w1 and r["ticker"] in syms
                       and (r["ticker"], r["report_date"]) not in listed for st, w0, w1, syms, listed in snaps)]
    if not keep:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(keep).sort_values("recorded_utc")
    return df.drop_duplicates(["ticker", "report_date"], keep="last")[cols].reset_index(drop=True)


def reaction_candidates(report_date: pd.Timestamp, timing, sessions: pd.DatetimeIndex) -> list:
    """The session(s) that can carry a report's price reaction (data.reaction_session): 'am' the report day, 'pm' the
    next session; an unknown timing both."""
    tms = [timing] if timing in ("am", "pm") else ["am", "pm"]
    out = {data.reaction_session(pd.Timestamp(report_date), tm, sessions) for tm in tms}
    return sorted(c for c in out if c is not None)


def react_inside_marks(files: list, reports: pd.DataFrame | None = None,
                       sessions: pd.DatetimeIndex | None = None) -> tuple[dict, list]:
    """A10 (M3, presentation): the exit forecasts whose window (origin, exit_day] contains the price reaction of a
    report that the confirmed calendar records (confirmed_reports). A2 ends an estimated report's hold before the
    estimate; when the actual report comes earlier, the scored window holds the reaction that section 1's time exit
    excludes and that P and Q both priced as absent. The rows keep their scores (A2 defines the hold); the summary
    shows each episode's d_e with and without them. Returns ({(run, 'exit'): names}, rows)."""
    rep = confirmed_reports() if reports is None else reports
    marks, out = {}, []
    if rep is None or rep.empty:
        return marks, out
    rep = rep.assign(report_date=pd.to_datetime(rep["report_date"]).dt.normalize())
    if sessions is None:
        lc = _livecal()
        sessions = pd.DatetimeIndex(lc.sessions_between(rep["report_date"].min() - pd.Timedelta(days=10),
                                                        rep["report_date"].max() + pd.Timedelta(days=10)))
    sessions = pd.DatetimeIndex(sessions).normalize()
    by = {k: g for k, g in rep.groupby("ticker")}
    for fn in files:
        t = pd.read_csv(fn, low_memory=False, dtype={"exit_day": str, "key": str})
        if t.empty or "section" not in t:
            continue
        run, origin = str(t["run"].iloc[0]), pd.Timestamp(t["origin"].iloc[0]).normalize()
        ex = t[(t["section"].astype(str) == "exit") & (t["event"].astype(str) == "target")]
        for name, day in zip(ex["key"], ex["exit_day"]):
            g, end = by.get(name), _day(day)
            if g is None or end is None:
                continue
            for r in g.itertuples():
                inside = [c for c in reaction_candidates(r.report_date, r.timing, sessions) if origin < c <= end]
                if inside:
                    marks.setdefault((run, "exit"), set()).add(row_id("exit", name))
                    out.append({"run": run, "key": name, "origin": f"{origin:%Y-%m-%d}", "exit_day": f"{end:%Y-%m-%d}",
                                "report_date": f"{r.report_date:%Y-%m-%d}", "timing": r.timing,
                                "reaction_session": f"{inside[0]:%Y-%m-%d}", "recorded_utc": r.recorded_utc})
                    break
    return marks, out


def _livecal():
    from . import livedata
    return livedata._livecal()


# ------------------------------------------------------------------ A10 presentation: pressure market quality (R5, PS-2)

RATE_LADDERS = ("ust2y_par", "ust30y_par", "ust30y_tyx")


def pressure_clean_sets(files: list) -> tuple[dict, dict]:
    """Amendment A10 (R5, PS-2), informational: A10 extends A6's quote rule to ask 2 for rows logged from A10 on; rows
    logged before keep the rule they were logged with and are scored as logged. Beside them, this re-applies the A10
    rule to each logged row (pressure.pressure_market_clean: the book in the row's detail two-sided and at most 0.10
    wide, no interpolated value, one venue per event; Polymarket liquidity is unknown for rows logged before A10) and
    returns ({(run, 'pressure'): row ids kept}, {run: counts}). The counts are pre-outcome facts of the logged files."""
    from . import pressure
    ids, counts = {}, {}
    for fn in files:
        t = pd.read_csv(fn, low_memory=False, dtype={"detail": str, "flags": str, "market_method": str, "key": str})
        if t.empty or "section" not in t:
            continue
        p = t[t["section"].astype(str) == "pressure"]
        if p.empty:
            continue
        run = str(p["run"].iloc[0])
        c = pressure.pressure_market_clean(p)
        has = pd.to_numeric(c["market"], errors="coerce").notna()
        both = has & pd.to_numeric(c["model"], errors="coerce").notna()
        fl = c["clean_flags"].fillna("").astype(str)
        blank = fl.str.extract(r"pm_blank:([^;]+)")[0].fillna("")
        reasons = {}
        for b in blank[has & ~c["clean_keep"]]:
            for w in (b.split("+") if b else []):
                reasons[w] = reasons.get(w, 0) + 1
        gap_all = (pd.to_numeric(c["model"], errors="coerce") - pd.to_numeric(c["market"], errors="coerce"))[both]
        keep = both & c["clean_keep"]
        counts[run] = {"n_with_market": int(has.sum()), "n_clean": int(keep.sum()),
                       "n_blank_by_reason": dict(sorted(reasons.items())),
                       "n_duplicate_venue_dropped": int(fl.str.contains("duplicate_venue:kept=").sum()),
                       "n_unchecked_no_book": int(fl.str.contains("clean_unchecked").sum()),
                       "n_liquidity_unknown": int(fl.str.contains("liquidity_unknown").sum()),
                       "n_rate_ladder_rows": int((has & c["key"].astype(str).isin(RATE_LADDERS)).sum()),
                       "mean_gap_all": float(gap_all.mean()) if len(gap_all) else None,
                       "mean_gap_clean": float(c.loc[keep, "gap_clean"].mean()) if keep.any() else None}
        ids[(run, "pressure")] = {row_id("pressure", r["key"], r["event"], r.get("horizon_sessions"), r.get("market_method"))
                                  for _, r in c[keep].iterrows()}
    return ids, counts


def pressure_clean_summary(df: pd.DataFrame, clean: dict, counts: dict) -> dict:
    """The pressure model-minus-market comparison on the resolved rows, all rows as logged and the clean set
    (pressure_clean_sets), side by side; informational."""
    out = {"rule": "A10 quote rule re-applied to the logged book (two-sided, spread <= 0.10, no interpolated value, "
                   "one venue per event); liquidity unknown before A10; logged rows are scored as logged",
           "runs": counts}
    if df is None or df.empty or "section" not in df:
        return out
    p = df[df["section"] == "pressure"].dropna(subset=["ls_model", "ls_market"])
    if p.empty:
        return out
    gid = _ids(p, "pressure")
    ok = pd.Series([i in clean.get((str(r), "pressure"), set()) for i, r in zip(gid, p["run"])], index=p.index)
    for lab, q in (("all", p), ("clean", p[ok.to_numpy()])):
        out[lab] = {"model_minus_market_logscore": paired(q, "ls_model", "ls_market"),
                    "model_minus_market_brier_neg": paired(q.assign(nb_model=-q["br_model"], nb_market=-q["br_market"]),
                                                           "nb_model", "nb_market")}
    return out


# ------------------------------------------------------------------ SMH call rows (hook)

CALL_ARCHIVE = ROOT / "data" / "raw" / "edge" / "chains"
CALL_TEXT_COLS = ("run", "origin", "key", "event", "exit_day", "detail", "model_version", "other_name", "flags")


def call_rows_informational(files: list, asof: pd.Timestamp | None = None) -> dict | None:
    """Amendment A10 hook for the SMH call rows: when research/edge/callres.py exists, its
    resolve_call_rows(rows, archive_dir[, asof]) gets the logged call rows of every run file, and its result is reported
    here, apart from every tracker (never in section 10). asof (the scorer's last completed session, whose evening
    archive exists by the morning run) is passed when the module takes it, so a resolution is reproducible as of the
    scorer's date. Without the module: None, and nothing changes. A failure inside the module is reported, not
    raised, so the record's scoring still lands."""
    name = f"{__package__}.callres"
    if name in sys.modules:
        if sys.modules[name] is None:
            return None
    else:
        try:
            if importlib.util.find_spec(name) is None:
                return None
        except (ImportError, ValueError):
            return None
    try:
        callres = importlib.import_module(name)
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    out = {"module": f"{__package__}.callres", "scored_for_promotion": False}
    try:
        frames = []
        for fn in files:
            # text columns as text (callres parses the contract from detail and the engine from model_version)
            t = pd.read_csv(fn, low_memory=False, dtype={c: str for c in CALL_TEXT_COLS})
            if len(t) and "section" in t:
                frames.append(t[t["section"].astype(str) == "call"])
        rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        # the module's own archive directory (callres.ARCHIVE; ARCHIVE_DIR if a module names it so), else the default
        archive = Path(getattr(callres, "ARCHIVE_DIR", None) or getattr(callres, "ARCHIVE", None) or CALL_ARCHIVE)
        out.update(n_call_rows=int(len(rows)), archive_dir=str(archive))
        kw = {}
        if asof is not None:
            try:
                if "asof" in inspect.signature(callres.resolve_call_rows).parameters:
                    kw["asof"] = pd.Timestamp(asof).normalize()
                    out["asof"] = f"{kw['asof']:%Y-%m-%d}"
            except (TypeError, ValueError):
                pass
        got = callres.resolve_call_rows(rows, archive, **kw)
        if isinstance(got, (list, tuple)):
            got = pd.DataFrame(list(got))
        if isinstance(got, pd.DataFrame):
            # callres returns every logged forecast with its status (target, time, pending, void, void_pre_A10):
            # only target and time are resolved
            if "status" in got:
                st = got["status"].astype(str)
                out["n_forecasts"] = int(len(got))
                out["by_status"] = {k: int(v) for k, v in sorted(st.value_counts().items())}
                out["n_resolved_rows"] = int(st.isin(["target", "time"]).sum())
            else:
                out["n_resolved_rows"] = int(len(got))
            if len(got):
                got.to_csv(SCORES / "rows_call_informational.csv", index=False, float_format="%.6g")
                out["rows_file"] = "rows_call_informational.csv"
        else:
            out["result"] = got
    except Exception as ex:
        out["error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
    return out


# ------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", default=None)
    a = ap.parse_args(argv)
    bars = latest_bars(a.bars)
    today = bars["date"].max()
    files = sorted(f for f in RUNS.glob("2*_*.csv") if RUN_FILE.match(f.name))
    runs = {f.name[:-4] for f in files}           # '<origin>_<am|pm>' of every logged run file
    rows, voids = [], []
    from . import pressres
    S = pressres.Series(pressres.complete_through())
    for fn in files:
        rows.extend(score_run(fn, bars, today, void=voids))
        t = pd.read_csv(fn)
        if "section" in t and (t["section"] == "pressure").any():
            rows.extend(pressres.score_pressure(t, S, void=voids))
    SCORES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    summ = {"as_of": str(today.date()), "n_run_files": len(files), "n_resolved": int(len(df))}
    # A10 (M3, presentation): exit windows that hold a confirmed report's reaction; marked, never re-scored
    try:
        marks, mrows = react_inside_marks(files)
        summ["react_inside_window"] = {
            "rule": "an exit forecast whose window (origin, exit_day] holds the reaction session of a report the "
                    "confirmed calendar records (Robinhood snapshots, verified or reported; never prices); scored as "
                    "logged, shown with and without in the promotion tracker",
            "n": len(mrows), "rows": mrows}
    except Exception as ex:                      # presentation only: never blocks the record's scoring
        marks, summ["react_inside_window"] = {}, {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    if len(df) and "section" in df:
        mk = {(r, k) for (r, sec), ks in marks.items() if sec == "exit" for k in ks}
        df["react_inside_window"] = [((str(r), str(k)) in mk) if s_ == "exit" else np.nan
                                     for r, k, s_ in zip(df["run"], df["key"], df["section"])]
    if len(df):
        df.to_csv(SCORES / "rows.csv", index=False, float_format="%.6g")
        df["group"] = np.where(df["section"] == "pressure",
                               df["key"].astype(str) + ":" + df["event"].astype(str).str.replace(r"_by_\d{4}-\d{2}-\d{2}$", "_by_date", regex=True)
                               + ":h" + df.get("h", pd.Series(index=df.index, dtype=float)).map(
                                   lambda v: f"{int(v)}" if pd.notna(v) else ""), df["event"])
        cols = ("model", "market", "owner", "other", "b1s")
        for (sec, evn), g in df.groupby(["section", "group"]):
            k = f"{sec}:{evn}"
            binary = sec in ("drop", "pressure")
            summ[k] = {"n": int(len(g)), "event_rate" if binary else "outcome_freq":
                       (float(g["y"].mean()) if binary else {o: float((g["y"] == i).mean()) for i, o in enumerate(EXIT_EVENTS)}),
                       "logscore": {c: float(g[f"ls_{c}"].mean()) for c in cols if f"ls_{c}" in g and g[f"ls_{c}"].notna().any()},
                       "brier": {c: float(g[f"br_{c}"].mean()) for c in cols if f"br_{c}" in g and g[f"br_{c}"].notna().any()},
                       "model_minus_market_logscore": paired(g, "ls_model", "ls_market"),
                       "model_minus_market_brier_neg": paired(g.assign(nb_model=-g["br_model"], nb_market=-g["br_market"]),
                                                              "nb_model", "nb_market")}
            if "ls_b1s" in g and g["ls_b1s"].notna().any():            # A10 challenger: reported only
                summ[k]["b1s_minus_model_logscore"] = paired(g, "ls_b1s", "ls_model")
                summ[k]["b1s_minus_model_brier_neg"] = paired(g.assign(nb_b1s=-g["br_b1s"], nb_model=-g["br_model"]),
                                                              "nb_b1s", "nb_model")
            if k in BLOCK_LABELS:                                        # A10 (R7): section 9's wording, a label only
                summ[k]["label"] = BLOCK_LABELS[k]
    warnings = []
    if files:
        # section 10's tracker runs from the first logged run on, whether or not anything has resolved yet: an
        # episode is listed (pending) as soon as its first day is known
        first = pd.Timestamp(min(f.name[:10] for f in files))
        vix, summ["vix_source"] = vix_closes()
        if summ["vix_source"]["stale"]:
            warnings.append("vix_source_stale")
        # A11: the early stop of the exit and drop odds on ordinary days (earlystop.py; it can only retire)
        try:
            summ["earlystop"] = earlystop.scorer_block(files, df, bars, vix, scores_dir=SCORES)
        except Exception as ex:                  # the recorded reads stay in earlystop_state.json
            summ["earlystop"] = earlystop.block_on_error(ex, SCORES)
            warnings.append("earlystop_error")
        if summ["earlystop"].get(earlystop.STATE_UNREADABLE):          # A11 fixes (D-V3): named, never fatal
            warnings.append(earlystop.STATE_UNREADABLE)
        elig = eligible_keys(files)
        summ["eligible_forecasts"] = {f"{r}:{s}": len(k) for (r, s), k in sorted(elig.items())}
        vids = void_ids(voids)
        summ["promotion"] = earlystop.unless_retired(summ["earlystop"], "exit", lambda: promotion(
            df, vix, first, runs=runs, eligible=elig, void=vids, marks=marks))        # A11: a retired section leaves section 10
        summ["promotion_pressure_informational"] = promotion(df, vix, first, "pressure", runs=runs, eligible=elig,
                                                             void=vids)
        # A10 (R5, PS-2): the pressure comparison and tracker re-run on the rows that pass the A10 quote rule
        try:
            clean, counts = pressure_clean_sets(files)
            pc = pressure_clean_summary(df, clean, counts)
            celig = {k: (v & clean.get(k, set())) if k[1] == "pressure" else v for k, v in elig.items()}
            pc["promotion_informational"] = promotion(df, vix, first, "pressure", runs=runs, eligible=celig, void=vids)
            summ["pressure_market_clean"] = pc
        except Exception as ex:
            summ["pressure_market_clean"] = {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    else:
        summ["promotion"] = {"n_resolved": 0, "promoted": False}
    summ["void"] = {"rule": f"bar-resolved rows: no official bar on the resolving day once {VOID_AFTER} completed "
                            f"sessions follow it, or none on the origin once {VOID_AFTER} follow the origin; pressure "
                            "event-log rows: an event published before the row was logged (rows logged from A10 on "
                            "by pressure-1.2 or later)",
                    "n": len(voids), "rows": voids}
    summ["warnings"] = warnings
    cr = call_rows_informational(files, asof=today)
    if cr is not None:
        summ["call_rows_informational"] = cr
    # asks 3 and 4 (events, supply): scorex.py, outcomes from closes and outputs/edge/outcomes.csv (A6, A8)
    from . import scorex
    R2, C2, s2 = scorex.score_all(files, bars)
    scorex.write(R2, C2, s2, summ["as_of"])
    summ["events_supply"] = s2
    json.dump(summ, open(SCORES / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("promotion", "void")}, indent=1, default=str)[:3000])
    print("promotion:", json.dumps({k: v for k, v in summ["promotion"].items() if k != "episodes"}, default=str)[:2000])


if __name__ == "__main__":
    main()
