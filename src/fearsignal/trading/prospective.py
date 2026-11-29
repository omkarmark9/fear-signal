"""Model 2's prospective test (research/trading/PROSPECTIVE.md), and its live monitors.

**Sample.** Exactly the first N_SESSIONS sessions the NYSE held after 2026-11-27, read
once at the end.
- The sessions come from the exchange calendar, not from the vendor's dates.
- An unscheduled closure (a day of mourning, a storm) is declared at the read with a
  logged reason. It is accepted only if neither dataset, as the vendor serves it now, has
  a bar that day, and the sample then runs one session longer.
- Both datasets, the trading price cache and model 1's panel, must hold exactly those
  sessions. Each session needs usable bars for at least 90% of (the universe less the
  names declared to have left the market before it: --exited TICKER=DATE, with a logged
  reason, each checked against the data), and never fewer than 75% of the universe.
- A sample session that neither pull serves for any name, and both caches fill from the
  archive, refuses until it is declared closed (--closed) or held (--held): it may be a
  session the vendor dropped for every name, or a closure it once served a placeholder for.
  The read cannot tell which: the declaration, from the exchange's record, decides, and what
  the archive holds that day is recorded beside it.

**Claims.** Holm over {P2-1, P2-2} at family-wise 0.10, each threshold capped at 0.05, so
each claim needs p < 0.05.
- **P2-1, ND1:** the declared gate series.
  - This is the calendar-time short-info excess: beta x the AI basket minus the name,
    net of 10 bps a side, over 20 sessions from the next open.
  - The statistic is its stationary-bootstrap t, one-sided.
  - It is claimed only if the per-event mean is also positive.
- **P2-2, the risk yardstick:** the daily mean QLIKE differential at h = 20 between frozen
  v3's sigma-tilde and EWMA(0.94).
  - Each is scaled by the PIT dev level factor in outputs/trading/sizing_calibration.json.
  - The statistic is its stationary-bootstrap t (block 20), one-sided.

**Reported only.**
- The five v2 StepM survivors, each with a strict replication rule: a one-sided episode p
  below 0.01, from the CR1 t against t(G-1), and a placebo percentile of at least 0.95.
  - They read a separate earnings calendar, pinned at read time.
  - Without coverage the read refuses before its marker, unless a logged --without-calendar
    REASON is given; they are then reported as not computable.
- SR1 and the declared RF1, by the criteria the 2026 read applied.

**Locks.** `read()` refuses unless all of these match `config/trading_prospective.json`
(committed after the code):
- the src/fearsignal tree;
- every committed input it reads;
- the hash-locked raw inputs (config/trading_inputs.json);
- the frozen v3 spec;
- Python (major.minor) and numpy, pandas, scipy and pyarrow, unless a reason is logged.
  yfinance and a digest of every installed package are recorded only.

It also refuses unless:
- src, research/trading, config and tests have no uncommitted change and no untracked file,
  ignored or not, except bytecode caches, the editable install's metadata and .DS_Store;
- every file of src/fearsignal on disk equals HEAD's byte for byte;
- both live caches end on the same session, and the live state can be built;
- the firings log parses, and every firing in it belongs to a known count;
- the earnings calendar covers the sample (or --without-calendar REASON is given);
- the marker parses (a torn line refuses; the start record is read back once written);
- it runs on a POSIX system (Linux or macOS).
These checks guard against drift and git's hiding mechanisms, not against deliberate
tampering.

A second read needs a logged reason when any trace of an earlier read exists:
- the run log;
- a git-ignored marker that survives checkouts;
- a commit on any ref.

Every live input the read loads is hashed before and after loading and copied byte for
byte into data/raw/prospective_reads/ before any outcome is computed. A declared closure
gets no archived bar. When the read completes, a copy of its result goes beside the input
copies, and a completion record (its file, SHA-256, last countable signal and decision) is
appended to the marker. trading-live applies the result from these, so a checkout, or a
`git clean` without -x or -X, that removes outputs/ cannot silently undo the read. (`git
clean -x` or `-X` deletes data/raw itself: never run it in this checkout.)

**Monitors.** `trading-live` runs them daily; the read recomputes them, without logging,
for ND's starting tier. They can lower ND's tier but never raise it. Each firing trading-live
adds is appended to a git-ignored log (which survives checkouts) and stands from then on: the
log is the monitors' state, and today's recomputation only adds firings it does not already
cover. (A run on a cache older than a logged firing of its count logs nothing; the read logs
nothing and records its own firings in its result.)
- **Sequential guard:** after every 25 closed events, ND is suspended if the running mean
  is below the dev mean minus 2 s.e.
- **Demotion (rolling 40-trade):** after each closed event from the 40th on, ND drops one
  tier if the mean of the last 40 is below -1 s.e. A further demotion needs 40 more events.
  A second demotion means Tier 0.
- Both use the per-trade s.e. of the mean (sd / sqrt(n)).
- A logged firing is matched to today's events by the event it fired on, so a vendor
  revision that shifts the event count cannot turn one demotion into two.
- The read counts every firing logged by the sample's end, and every firing on an in-sample
  event whenever it was logged.
- Firings logged after the sample's end and before the read on post-sample events (the
  interim) do not enter the read; after it they stand on top of its tier, except a
  demotion within 40 events of one the read counted.
- trading-live reads, checks, recomputes and appends the log under one lock.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from .. import frozen, universe
from ..config import HoldoutLocked
from ..frozen import ROOT
from . import backtest, calendar, families as F, gates, protocol, registry, sizing

LAST_KNOWN = pd.Timestamp("2026-11-27")
N_SESSIONS = 400
H_RISK = 20
ALPHA_EACH = 0.05
REPLICATION_P = 0.01             # Bonferroni over the five v2 survivors
REPLICATION_PLACEBO = 0.95
GUARD_EVERY = 25
DEMOTE_WINDOW = 40
REF_NAMES = len(universe.tickers())   # 134: a sample session needs bars for >= 90% of the universe
MIN_NAME_SHARE = 0.90
EXIT_FLOOR = 0.75                # declared exits lower a session's floor, never below 75% of the universe
EARNINGS_LOOKBACK_MONTHS = 3     # calendar coverage needed before the first sample session
CAL_MIN_ROWS = 5                 # report rows a required calendar month must hold
OUT = protocol.OUT / "prospective"
RUNLOG = OUT / "RUNLOG.md"
MARKER = protocol.RAW / "prospective_read_marker.jsonl"          # git-ignored: survives checkouts
READ_LOCK = protocol.RAW / "prospective_read.lock"
READ_INPUTS = protocol.RAW / "prospective_reads"                 # byte copies of each read's live inputs
RESULT_COPY = "read_result.json"                                  # ... and of its result, beside them
EARNINGS_SAMPLE = protocol.RAW / "earnings_calendar_prospective.json"
MONITOR_LOG = protocol.RAW / "nd_monitor_firings.jsonl"          # git-ignored: survives checkouts; firings stand
DECL = ROOT / "config" / "trading_prospective.json"
LOCKED_FILES = ("outputs/trading/sizing_calibration.json", "config/trading_selected.json",
                "outputs/trading/holdout/holdout_results.json", "outputs/trading/v2/selection.json",
                "outputs/trading/v2/trials.jsonl", "outputs/trading/v2/trial_series.parquet",
                "config/trading_inputs.json", "config/frozen_v3.json")
ENV_PACKAGES = ("numpy", "pandas", "scipy", "pyarrow")   # must match the declaration, or a logged reason
ENV_RECORDED = ("yfinance",)                              # recorded only: the refreshes need it, the read does not
TRADE_COLS = ["signal_date", "ticker", "weight", "entry", "exit", "ret", "basket_ret", "beta", "excess_net"]


def _sha(path) -> str | None:
    from pathlib import Path
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def variant(name: str) -> registry.Variant:
    return {v.name: v for fam in F.HOLM_FAMILIES for v in fam.variants}[name]


def nd1_variant() -> registry.Variant:
    return variant("ND1")


def _trades(res) -> pd.DataFrame:
    """A run's trades, typed even when there are none (the engine returns a frame with no columns)."""
    t = res.trades
    return t if len(t) else pd.DataFrame(columns=TRADE_COLS)


# ----------------------------------------------------------------------------- the sample

def exchange_sessions(after: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    """The first n NYSE sessions after ``after``, from the exchange calendar."""
    from ..forecast import HALF_DAYS_COVER_THROUGH
    days = pd.bdate_range(after + pd.Timedelta(days=1), periods=2 * n + 30)
    s = days[~days.isin(calendar.NYSE_HOLIDAYS)][:n]
    cover = min(HALF_DAYS_COVER_THROUGH, calendar.NYSE_HOLIDAYS.max() + pd.offsets.YearEnd(0))
    if s[-1] > cover:
        raise ValueError(f"the NYSE tables cover sessions through {cover.date()}; extend them")
    return s


def _closures(closed) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(set(pd.to_datetime(list(closed))))) if closed is not None and len(closed) \
        else pd.DatetimeIndex([])


def sample_sessions(closed=()) -> pd.DatetimeIndex:
    """The first N_SESSIONS sessions the NYSE held after LAST_KNOWN.

    ``closed`` lists scheduled sessions on which the exchange did not open (unscheduled
    closures). Each must be a scheduled session of the sample, and the sample then runs one
    session further."""
    closed = _closures(closed)
    table = exchange_sessions(LAST_KNOWN, N_SESSIONS + len(closed))
    bad = closed.difference(table)
    if len(bad):
        raise HoldoutLocked(f"declared closures {[str(d.date()) for d in bad]} are not scheduled sessions "
                            f"of the sample")
    out = table.difference(closed)
    late = closed[closed > out[-1]]
    if len(late):
        raise HoldoutLocked(f"declared closures {[str(d.date()) for d in late]} fall after the sample's last "
                            f"session ({out[-1].date()}), so they are not part of it")
    return out


def name_floor(sess: pd.DatetimeIndex, exits=None) -> pd.Series:
    """Per session, the names it needs: MIN_NAME_SHARE of (the universe less the declared exits
    before it: a name that left the market has no bar to give), never below EXIT_FLOOR of the
    universe."""
    ex = list((exits or {}).values())
    return pd.Series([max(EXIT_FLOOR * REF_NAMES, MIN_NAME_SHARE * (REF_NAMES - sum(d < s for d in ex)))
                      for s in sess], index=sess, dtype=float)


def window(dates: pd.DatetimeIndex, counts=None, closed=(), exits=None):
    """(first, last, sessions) of the sample. Refuses until every sample session is in the data.

    ``counts``: names with a usable bar, by date, as one Series or a dict of labelled Series.
    The first decides whether a date has any bar at all; each must reach name_floor (90% of
    the universe, less declared exits) on every sample session. The data's dates inside the
    sample must be exactly the exchange's sessions. A declared closure must have no bar."""
    closed = _closures(closed)
    sess = sample_sessions(closed)
    cnt = {} if counts is None else (counts if isinstance(counts, dict) else {"names with a close": counts})
    present = dates
    if cnt:
        first = next(iter(cnt.values())).reindex(dates).fillna(0).to_numpy(float)
        present = dates[first > 0]
    if not len(present) or present.max() < sess[-1]:
        n_have = int((present > LAST_KNOWN).sum())
        raise HoldoutLocked(f"the prospective sample is the first {N_SESSIONS} sessions after "
                            f"{LAST_KNOWN.date()} (through {sess[-1].date()}); only {n_have} exist")
    have = present[(present > LAST_KNOWN) & (present <= sess[-1])]
    opened = closed.intersection(present)
    if len(opened):
        raise HoldoutLocked(f"declared closures have bars, so the exchange was open: {[str(d.date()) for d in opened]}")
    extra, missing = have.difference(sess), sess.difference(have)
    if len(extra) or len(missing):
        hint = ("; a scheduled session the exchange did not hold is declared at the read "
                "(--closed DATE --calendar-reason TEXT)") if len(missing) else ""
        raise HoldoutLocked(f"price dates disagree with the NYSE calendar: extra {[str(d.date()) for d in extra]}, "
                            f"missing {[str(d.date()) for d in missing]}{hint}")
    floor = name_floor(sess, exits)
    for label, c in cnt.items():
        cc = c.reindex(sess).fillna(0)
        thin = cc[cc < floor]
        if len(thin):
            need = (f"at least {floor.iloc[0]:.1f} of {REF_NAMES} needed" if not exits else
                    f"at least {MIN_NAME_SHARE:.0%} of (the {REF_NAMES} names less the declared exits), and never "
                    f"fewer than {EXIT_FLOOR * REF_NAMES:.1f}")
            raise HoldoutLocked(f"sessions with too few names ({label}; {need}): {[str(d.date()) for d in thin.index]}")
    return sess[0], sess[-1], sess


def parse_exits(exited) -> dict:
    """Declared exits, TICKER=YYYY-MM-DD each: a name that left the market (an acquisition, a
    delisting, a symbol change) and its last session."""
    out = {}
    for x in exited or ():
        t, _, d = str(x).partition("=")
        t = t.strip()
        if t not in universe.tickers():
            raise HoldoutLocked(f"declared exit {x!r}: {t!r} is not a universe ticker")
        if t in out:
            raise HoldoutLocked(f"{t} is declared to exit twice")
        try:
            out[t] = _day(d.strip(), f"declared exit {x!r}: the date")
        except ValueError as exc:
            raise HoldoutLocked(str(exc)) from None
    return out


def price_bars(prices) -> pd.DataFrame:
    """The price cache's usable bars: open, close and adjusted close (adj_open is masked unless
    all three are finite and > 0)."""
    return prices.adj_close.notna() & prices.adj_open.notna()


def check_exits(exits: dict, price_bars: pd.DataFrame, panel_bars: pd.DataFrame, end: pd.Timestamp) -> None:
    """Accept a declared exit only if its date is the name's last usable bar: the later of its last
    bars in the price cache and in model 1's panel (each with the archive's bars), with no bar
    after it in either, on or after 2026-11-27 and inside the sample."""
    bad = []
    for t, d in exits.items():
        lasts = [b[t][b[t]].index.max() if t in b.columns and b[t].any() else None for b in (price_bars, panel_bars)]
        last = max([x for x in lasts if x is not None], default=None)
        if last is None or last != d or d < LAST_KNOWN or d > end:
            bad.append(f"{t}={d.date()} (last usable bars: price cache "
                       f"{lasts[0].date() if lasts[0] is not None else None}, model-1 panel "
                       f"{lasts[1].date() if lasts[1] is not None else None})")
    if bad:
        raise HoldoutLocked(f"declared exits must be each name's last usable bar, from 2026-11-27 to the sample's "
                            f"end ({end.date()}), with no bar after it: {bad}")


def coverage_report(sess: pd.DatetimeIndex, frames: dict, exits=None) -> dict:
    """Per dataset: names per sample session, every universe name's share of sample sessions
    with a usable bar (a declared exit's, of the sessions through its last one), and the names
    below 90% (``frames``: boolean dates x tickers, True where the bar is usable). A name
    missing from a dataset altogether has share 0."""
    out = {}
    for label, ok in frames.items():
        x = ok.reindex(index=sess, columns=universe.tickers(), fill_value=False).fillna(False).astype(bool)
        per_day, share = x.sum(axis=1), x.mean(axis=0)
        for t, d in (exits or {}).items():
            upto = x.index <= d
            share[t] = float(x.loc[upto, t].mean()) if upto.any() else 1.0
        low = share[share < MIN_NAME_SHARE]
        out[label] = {"names_per_session": {"min": int(per_day.min()), "median": float(per_day.median())},
                      "share_of_sessions_by_name": {str(t): round(float(v), 4) for t, v in share.items()},
                      "names_below_90pct_of_sessions": {str(t): round(float(v), 3) for t, v in low.items()}}
    return out


def episode_stats(trades: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """Per-event mean net excess, with CR1 s.e. by 5-session signal episode."""
    from . import explore as X
    e = trades["excess_net"].to_numpy(float) if len(trades) else np.zeros(0)
    if len(e) < 3:
        return {"n_events": int(len(e)), "mean": float(e.mean()) if len(e) else None, "se": None, "t": None}
    cl = X._episodes(trades["signal_date"], dates)
    if len(np.unique(cl)) < 2:                        # CR1 needs two clusters
        return {"n_events": int(len(e)), "mean": float(e.mean()), "se": None, "t": None, "episodes": 1}
    r = gates.ols_cluster(e, np.ones((len(e), 1)), cl)
    return {"n_events": int(len(e)), "mean": float(e.mean()), "se": float(r["se"][0]), "t": float(r["t"][0]),
            "episodes": int(r["clusters"])}


def trade_stats(e) -> dict:
    """Mean and the per-trade s.e. of the mean (sd / sqrt(n)), as the monitors use them."""
    e = np.asarray(e, float)
    n = len(e)
    if n < 3:
        return {"n_events": int(n), "mean": float(e.mean()) if n else None, "se": None}
    return {"n_events": int(n), "mean": float(e.mean()), "se": float(e.std(ddof=1) / np.sqrt(n))}


# ----------------------------------------------------------------------------- statistics

def p21(rf, prices, start, end) -> dict:
    res, x = backtest.run_window(nd1_variant(), rf, prices, start, end)
    st = gates.variant_stats(x, start, end)
    ev = episode_stats(_trades(res), prices.dates)
    p = float(stats.norm.sf(st["t"]))
    return {"gate_series": {k: st[k] for k in ("n_days", "mean_daily", "se_daily", "t", "days_invested")},
            "p_one_sided": p, "per_event": ev,
            "claimed": bool(p < ALPHA_EACH and (ev["mean"] or 0.0) > 0)}


def p22(rf, A, s, kappa: dict, kappa_ewma: dict, start, end) -> dict:
    q = sizing.qlike_oos(rf, [], kappa, kappa_ewma, start, end, hs=(H_RISK,), A_live=A, s_live=s)[H_RISK]
    p = float(stats.norm.cdf(q["t"]))
    return {**q, "p_one_sided": p, "claimed": bool(p < ALPHA_EACH),
            "switch_to_ewma": bool(q["diff_mean"] > q["diff_se"])}


def ir_post_all(rf_live, prices_live, start, end) -> dict:
    """IR_post for ND1 from dev, 2026 and prospective events (sizing declaration, section 2).

    Dev and 2026 events come from the hash-locked backtest inputs, prospective events from the
    live state. N_eff counts ISO weeks with at least one entry, as declared."""
    v = nd1_variant()
    cols = ["signal_date", "entry", "ticker", "excess_net"]
    rf0, p0 = backtest.load_inputs()
    parts = []
    for a, b in (gates.DEV, gates.HOLDOUT):
        res, _ = backtest.run_window(v, rf0, p0, a, b)
        parts.append(_trades(res)[cols])
    res, _ = backtest.run_window(v, rf_live, prices_live, start, end)
    parts.append(_trades(res)[cols])
    ev = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if ev.duplicated(["signal_date", "ticker"]).any():
        raise RuntimeError("an ND1 event appears in two windows")
    return {**sizing.ir_post(ev["excess_net"].to_numpy(float), ev["entry"]),
            "n_events": {"dev": int(len(parts[0])), "2026": int(len(parts[1])), "prospective": int(len(parts[2]))}}


def decide(r1: dict, r2: dict, tier_start: int, ir_post: float | None, pending_review: bool) -> dict:
    """The declared consequences (research/trading/PROSPECTIVE.md, "Consequences").

    ``tier_start`` is ND's tier at the end of the sample: its declared tier after the live
    monitors, recomputed on the sample's closed events and on the logged firings of the
    pre-read count (after 2026-11-27) that were logged by the sample's end or are on an
    in-sample event, whenever logged (nd_monitor's read rule). Interim firings (logged after
    the sample's end on post-sample events) are not in it; trading-live applies them on top of
    the read's tier (interim_firings). Nor, on a re-read, are an earlier read's post-read
    firings, or the firings an earlier read computed itself without logging.
    ``pending_review``: on those firings and the sample's events, the monitors suspended ND or
    demoted it twice, which puts it at Tier 0 pending a review on dev data only (declaration,
    DEMOTION and section 7). A claim then waits for that review."""
    means_pos = (r1["per_event"]["mean"] or 0.0) > 0 and r1["gate_series"]["mean_daily"] > 0
    after_review = None
    if ir_post is not None and ir_post <= 0:
        nd, why = 0, "IR_post <= 0"
    elif r1["claimed"] and pending_review:
        nd, after_review = 0, 2
        why = ("P2-1 claimed; Tier 2 waits for the declared review on dev data only "
               "(the live monitors suspended ND or demoted it twice)")
    elif r1["claimed"]:
        nd, why = 2, "P2-1 claimed"
    elif not means_pos:
        nd, why = 0, "a P2-1 mean is <= 0"
    else:
        nd, why = int(tier_start), "P2-1 not claimed; tier after the live monitors"
    return {"ND_tier_after": int(nd), "ND_tier_after_review": after_review, "why": why,
            "risk_yardstick": "ewma" if r2["switch_to_ewma"] else "regime",
            "risk_skill_confirmed": bool(r2["claimed"])}


# ----------------------------------------------------------------------------- reported only

def calendar_covers(path, start: pd.Timestamp, end: pd.Timestamp, exits=None) -> tuple[bool, str]:
    """Whether the read-time earnings calendar covers the sample, by its metadata and its data.

    - Its monthly windows cover every month from EARNINGS_LOOKBACK_MONTHS before ``start``
      through ``end``'s month.
    - Each of those months that is complete by ``end`` holds at least CAL_MIN_ROWS report
      rows (2023-11..2026-11: 10 or more). The month ``end`` falls in is not complete, and no
      countable event uses it.
    - In each calendar quarter whose months are all required and complete, at least
      MIN_NAME_SHARE of (the universe less the declared exits before the quarter's end) reports,
      and never fewer than EXIT_FLOOR of the universe (every name has reported in every quarter since
      2025Q2).
    - It was fetched after ``end``, so the sample's reports are in it.

    It never raises: anything it cannot read is "not covered", with the reason."""
    from pathlib import Path
    path = Path(path)
    try:
        if not path.exists():
            return False, f"{path.name} does not exist"
        doc = json.loads(path.read_text())
        wins = set(pd.to_datetime(list(doc.get("windows", []))).to_period("M"))
        need = pd.period_range((start - pd.DateOffset(months=EARNINGS_LOOKBACK_MONTHS)).to_period("M"),
                               end.to_period("M"), freq="M")
        gap = [str(m) for m in need if m not in wins]
        if gap:
            return False, f"months missing: {gap[:6]}{'...' if len(gap) > 6 else ''}"
        # the report date as written (YYYY-MM-DD); a time or zone after it does not move the day
        dates = pd.to_datetime([str(r["report"]["date"])[:10] for r in doc.get("rows", [])], format="%Y-%m-%d")
        syms = [str(r["symbol"]) for r in doc.get("rows", [])]
        rows = pd.DataFrame({"symbol": syms, "date": dates})
        complete = [m for m in need if m.end_time.normalize() <= end]
        by_month = rows.groupby(rows["date"].dt.to_period("M")).size()
        thin = [str(m) for m in complete if int(by_month.get(m, 0)) < CAL_MIN_ROWS]
        if thin:
            return False, f"months with fewer than {CAL_MIN_ROWS} report rows: {thin[:6]}{'...' if len(thin) > 6 else ''}"
        cset = set(complete)
        quarters = sorted({m.asfreq("Q") for m in complete
                           if all(q in cset for q in pd.period_range(m.asfreq("Q").asfreq("M", "s"),
                                                                    m.asfreq("Q").asfreq("M", "e"), freq="M"))})
        names = rows.groupby(rows["date"].dt.to_period("Q"))["symbol"].nunique()
        ex = list((exits or {}).values())

        def need(q):
            gone = sum(d < q.end_time.normalize() for d in ex)
            return max(EXIT_FLOOR * REF_NAMES, MIN_NAME_SHARE * (REF_NAMES - gone))
        short = [str(q) for q in quarters if int(names.get(q, 0)) < need(q)]
        if short:
            return False, f"quarters where fewer than {MIN_NAME_SHARE:.0%} of the universe reports: {short}"
        fetched = pd.to_datetime(doc["fetched_utc"], utc=True)
        if pd.isna(fetched):
            return False, "fetched_utc is missing"
        if fetched.tz_convert(None).normalize() <= end:
            return False, f"fetched {fetched.date()}, not after the sample's end {end.date()}"
        return True, "covered"
    except Exception as exc:                       # a malformed calendar is not computable, never fatal
        return False, f"{path.name} is unreadable ({type(exc).__name__}: {exc})"


def survivors(rf, prices, start, end, A, s, cal_path=None, exits=None) -> dict:
    """The five v2 StepM survivors, each with its pre-registered replication rule. Reported only."""
    from . import diagnostics as D, explore as X
    cal_path = cal_path or EARNINGS_SAMPLE
    sel = json.loads((X.REG / "selection.json").read_text())
    try:
        ok, why = calendar_covers(cal_path, start, end, exits)
    except Exception as exc:                       # calendar_covers does not raise; this is a second net
        ok, why = False, f"unreadable ({type(exc).__name__}: {exc})"
    if not ok:
        return {"calendar": why, **{cid: {"not_computable": f"the earnings calendar does not cover the sample ({why})"}
                                    for cid in sel["stepm_rejected"]}}
    out = {"calendar": why, "calendar_sha256": _sha(cal_path)}
    try:
        recs, _ = X.load_registry()
        ctx = X.Ctx(rf=rf, prices=prices, earnings_path=cal_path, A_live=A, s_live=s)
    except Exception as exc:
        return {**out, **{cid: {"not_computable": f"{type(exc).__name__}: {exc}"} for cid in sel["stepm_rejected"]}}
    for cid in sel["stepm_rejected"]:
        try:
            r = recs[recs.id == cid].iloc[0]
            tr = X.Trial(r["family"], r["kind"], r["params"], int(r["round"]))
            d = D.event_diagnostics(tr, ctx, start, end, n_placebo=200, seed=2)
            sig, H, side, delay = D._signals(tr, ctx)
            res, _ = D._run(sig, ctx, H, side, delay, start, end)
            ev = episode_stats(_trades(res), prices.dates)
            G = ev.get("episodes")
            p = float(stats.t.sf(ev["t"], G - 1)) if ev.get("t") is not None and G and G > 1 else None
            pl = (d.get("placebo") or {}).get("percentile")
            d["per_event_episode"] = {**ev, "p_one_sided": p, "reference": "t(G-1), G = episodes"}
            d["replicates"] = bool(p is not None and p < REPLICATION_P and pl is not None and pl >= REPLICATION_PLACEBO)
            out[cid] = d
        except Exception as exc:                      # reported only; never fatal
            out[cid] = {"not_computable": f"{type(exc).__name__}: {exc}"}
    return out


def v1_off_families(rf, prices, start, end) -> dict:
    """SR1 by its gate statistic, and the declared RF variant by the criteria the 2026 read applied."""
    out = {}
    try:
        res, x = backtest.run_window(variant("SR1"), rf, prices, start, end)
        out["SR1"] = {"gate_series": {k: v for k, v in gates.variant_stats(x, start, end).items()
                                      if k in ("n_days", "mean_daily", "se_daily", "t")},
                      "per_event": episode_stats(_trades(res), prices.dates)}
    except Exception as exc:
        out["SR1"] = {"not_computable": f"{type(exc).__name__}: {exc}"}
    try:
        rs = json.loads(protocol.SELECTED.read_text())["families"]["RF"]
        c = backtest.rf_criteria(rs["chosen"], rf, prices, start, end)
        out["RF"] = {"declared": rs["chosen"], "adopted_on_dev": bool(rs["adopted"]), **c,
                     "criteria_met": bool(c["A1"] and c["A2"])}
    except Exception as exc:
        out["RF"] = {"not_computable": f"{type(exc).__name__}: {exc}"}
    return out


# ----------------------------------------------------------------------------- locks and the read

def _version(name: str) -> str | None:
    import importlib.metadata as md
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def environment() -> dict:
    """The interpreter and packages. ``python`` (major.minor) and ``packages`` are checked at the
    read; the rest is recorded. The freeze digest counts each (name, version) once."""
    import importlib.metadata as md
    import sys
    frz = sorted({f"{(d.metadata.get('Name') or '?').lower()}=={d.version}" for d in md.distributions()})
    return {"python": f"{sys.version_info[0]}.{sys.version_info[1]}", "python_full": sys.version.split()[0],
            "packages": {n: _version(n) for n in ENV_PACKAGES},
            "recorded": {n: _version(n) for n in ENV_RECORDED},
            "freeze_sha256": hashlib.sha256("\n".join(frz).encode()).hexdigest()}


def _git(*args: str, binary: bool = False):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=not binary)
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace") if binary else r.stderr
        raise HoldoutLocked(f"git {' '.join(args)} failed: {err.strip()[:300]}")
    return r.stdout


def declaration_record(code_commit: str) -> dict:
    """The content of config/trading_prospective.json (written once, right after the code commit).

    Refuses unless the working tree is clean, HEAD has ``code_commit``'s src tree, and every
    locked input on disk is the committed one, so a checkout of the declaration commit
    reproduces every hash it records."""
    code = protocol.code_state()                     # refuses dirty src, research/trading, config, tests
    tree_on_disk_is_head()
    tree = _git("rev-parse", f"{code_commit}:src/fearsignal").strip()
    if code["src_tree"] != tree:
        raise HoldoutLocked(f"HEAD's src/fearsignal tree {code['src_tree'][:12]} is not {code_commit[:12]}'s {tree[:12]}")
    sha = {}
    for f in LOCKED_FILES:
        if _git("status", "--porcelain", "--", f).strip():
            raise HoldoutLocked(f"{f} has uncommitted changes")
        at = hashlib.sha256(_git("show", f"{code_commit}:{f}", binary=True)).hexdigest()
        if _sha(f) != at:
            raise HoldoutLocked(f"{f} on disk differs from its content at {code_commit[:12]}")
        sha[f] = at
    sess = sample_sessions()
    return {"code_commit": code_commit, "src_tree": tree,
            "committed_inputs_sha256": sha,
            "raw_inputs_sha256": json.loads((ROOT / "config" / "trading_inputs.json").read_text())["sha256"],
            "environment": environment(),
            "sample": {"after": str(LAST_KNOWN.date()), "n_sessions": N_SESSIONS,
                       "first": str(sess[0].date()), "last": str(sess[-1].date()),
                       "note": "the last session moves one session later for each declared closure"}}


def tree_on_disk_is_head() -> None:
    """Refuse unless every file of HEAD's src/fearsignal is on disk byte for byte, and no
    untracked file is under src (ignored or not; protocol.untracked).
    - git status alone misses files flagged skip-worktree or assume-unchanged.
    - The bytes are hashed with no filters (--no-filters), so no clean filter or end-of-line
      setting can make other bytes look like HEAD's."""
    paths, want = [], []
    for line in _git("ls-tree", "-r", "HEAD", "--", "src/fearsignal").splitlines():
        meta, path = line.split("\t", 1)
        paths.append(path)
        want.append(meta.split()[2])
    r = subprocess.run(["git", "hash-object", "--no-filters", "--stdin-paths"], cwd=ROOT,
                       input="\n".join(paths) + "\n", capture_output=True, text=True)
    if r.returncode != 0:
        raise HoldoutLocked(f"git hash-object failed: {r.stderr.strip()[:300]}")
    bad = [p for p, a, b in zip(paths, want, r.stdout.split()) if a != b]
    extra = protocol.untracked(("src",), git=_git)
    if bad or extra or len(r.stdout.split()) != len(paths):
        raise HoldoutLocked(f"src/fearsignal on disk is not HEAD's: changed {bad[:5]}, untracked {extra[:5]}")


def prior_reads() -> list[str]:
    """Every trace of an earlier read: the run log, the git-ignored marker, and commits on any ref.

    Refuses if git cannot answer, so a failed query never reads as 'no earlier read'."""
    found = [_rel(f) for f in (RUNLOG, MARKER) if f.exists()]
    log = _git("log", "--all", "--format=%H", "--", "outputs/trading/prospective/").split()
    if log:
        found.append(f"commits touching outputs/trading/prospective/: {log[:3]}")
    return found


def preflight(decl: dict, code: dict, rerun_reason: str | None, env_reason: str | None) -> dict:
    """Every refusal of the read that needs no data."""
    if code["src_tree"] != decl["src_tree"]:
        raise HoldoutLocked(f"src/fearsignal tree {code['src_tree'][:12]} is not the declared {decl['src_tree'][:12]}; "
                            f"check out the declaration commit in place (not a worktree: data/raw is git-ignored)")
    bad = {f: (h, _sha(f)) for f, h in decl["committed_inputs_sha256"].items() if _sha(f) != h}
    if bad:
        raise HoldoutLocked(f"committed inputs differ from the declaration: {sorted(bad)}")
    prior = prior_reads()
    if prior and not rerun_reason:
        raise HoldoutLocked(f"an earlier prospective read exists ({prior}); a second read needs a logged reason")
    env = environment()
    want = decl["environment"]
    checked = {"python": (env["python"], want.get("python")),
               **{n: (env["packages"].get(n), want["packages"].get(n)) for n in ENV_PACKAGES}}
    diff = {k: {"now": a, "declared": b} for k, (a, b) in checked.items() if a != b}
    if diff and not env_reason:
        raise HoldoutLocked(f"environment differs from the declaration {diff}; install the declared versions, "
                            f"or pass a logged reason (--env-reason)")
    env["differs_from_declaration"] = {
        "checked": diff,
        "recorded": {n: {"now": env["recorded"].get(n), "declared": want.get("recorded", {}).get(n)}
                     for n in ENV_RECORDED if env["recorded"].get(n) != want.get("recorded", {}).get(n)},
        "freeze": env["freeze_sha256"] != want.get("freeze_sha256")}
    return {"prior_reads": prior, "environment": env}


@contextlib.contextmanager
def _exclusive(path):
    """One read at a time: an exclusive lock held from the once-only check to the end.
    The read runs on a POSIX system (Linux or macOS), which has fcntl."""
    try:
        import fcntl
    except ImportError:
        raise HoldoutLocked("the read needs a POSIX system (Linux or macOS): fcntl is not available") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HoldoutLocked("another prospective read is running") from None
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def live_inputs() -> dict:
    """The git-ignored files a read loads, by name, the archive included."""
    from .. import archive
    from .market_data import LIVE_PATH
    files = {"live.parquet": protocol.RAW / "live.parquet", "trade_ohlcv_live.parquet": LIVE_PATH,
             "earnings_calendar_prospective.json": EARNINGS_SAMPLE, "nd_monitor_firings.jsonl": MONITOR_LOG}
    for kind in archive.KINDS:
        d = archive.ARCHIVE / kind
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    files[f"archive/{kind}/{f.name}"] = f
    return files


def live_inputs_sha256() -> dict:
    return {k: _sha(f) for k, f in live_inputs().items()}


def _copy_inputs(dest, want: dict) -> dict:
    """Byte copies of the read's live inputs, each checked against the hash taken at load."""
    dest.mkdir(parents=True, exist_ok=False)
    files = live_inputs()
    if set(files) != set(want):
        raise HoldoutLocked("the set of live inputs changed while the read loaded them")
    for k, f in files.items():
        if want[k] is None:
            if f.exists():
                raise HoldoutLocked(f"{k} appeared while the read loaded its inputs; run the read when no "
                                    f"refresh is running")
            continue
        out = dest / k
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out)
        if _sha(out) != want[k]:
            raise HoldoutLocked(f"{k} changed while the read loaded it; run the read when no refresh is running")
    return {k: dest / k for k, h in want.items() if h is not None}


def _rel(p) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def archive_bars_on(dates) -> dict:
    """Per date: the names each archive holds a usable bar for, and how many of the archived trade
    bars traded (volume > 0 and high > low). Recorded for every declared closure and held
    session, never judged: the declaration, from the exchange's record, decides."""
    from .. import archive
    out = {}
    if not len(dates):
        return out
    want = set(pd.DatetimeIndex(dates))
    held = {k: archive._load(k) for k in archive.KINDS}
    for d in sorted(want):
        rec = {}
        for kind, old in held.items():
            names = [t for t, df in old.items() if d in archive._bars(df, kind).index]
            rec[kind] = len(names)
            if kind == "trade":
                traded = 0
                for t in names:
                    row = old[t][pd.to_datetime(old[t]["date"]) == d].iloc[-1]
                    traded += int(float(row.get("volume", 0) or 0) > 0 and float(row["high"]) > float(row["low"]))
                rec["trade_bars_that_traded"] = traded
        out[str(d.date())] = rec
    return out


def read(rerun_reason: str | None = None, env_reason: str | None = None, closed=(),
         calendar_reason: str | None = None, without_calendar: str | None = None, held=(),
         exited=(), exit_reason: str | None = None) -> dict:
    """The single prospective read (research/trading/PROSPECTIVE.md).

    ``closed``: scheduled sessions the exchange did not hold. ``held``: sample sessions the
    exchange did hold although both caches serve them only from the archive. Both need
    ``calendar_reason``. ``exited``: names that left the market, TICKER=YYYY-MM-DD (their last
    session), with ``exit_reason``."""
    from . import live
    closed = _closures(closed)
    held = _closures(held)
    if (len(closed) or len(held)) and not calendar_reason:
        raise HoldoutLocked("a declared closure or held session needs a logged reason (--calendar-reason)")
    if len(closed.intersection(held)):
        raise HoldoutLocked(f"declared both closed and held: {[str(d.date()) for d in closed.intersection(held)]}")
    exits = parse_exits(exited)
    if exits and not exit_reason:
        raise HoldoutLocked("declared exits need a logged reason (--exit-reason)")
    decl_sha = frozen.committed_spec_hash(DECL)
    decl = json.loads(DECL.read_text())
    code = protocol.code_state()
    tree_on_disk_is_head()
    with _exclusive(READ_LOCK):
        pre = preflight(decl, code, rerun_reason, env_reason)
        raw = protocol.check_inputs()                     # the hash-locked backtest inputs (IR_post)
        h0 = live_inputs_sha256()                         # before anything live is read
        try:                                              # no archived bar is served on a declared closure
            mk, st, rf, prices, report, feat = live.state(full=True, closed=closed)
        except (RuntimeError, ValueError) as exc:         # the caches end on different sessions, a data error
            raise HoldoutLocked(f"the live state cannot be built ({exc})") from None
        if live_inputs_sha256() != h0:
            raise HoldoutLocked("the live inputs changed while the read loaded them; run it when no refresh is running")
        panel_bars = pd.DataFrame(np.isfinite(feat.r), index=feat.obs.dates, columns=feat.obs.tickers)
        check_exits(exits, price_bars(prices), panel_bars, sample_sessions(closed)[-1])
        start, end, sess = window(prices.dates, {"price cache, closes": prices.adj_close.notna().sum(axis=1),
                                                 "price cache, opens": prices.adj_open.notna().sum(axis=1)},
                                  closed, exits)
        window(feat.obs.dates, {"model-1 panel, names with a usable bar": panel_bars.sum(axis=1)}, closed, exits)
        elig = pd.DataFrame(feat.obs.eligible, index=feat.obs.dates, columns=feat.obs.tickers)
        # a sample session neither pull serves, filled from the archive in both caches: a session the vendor
        # dropped for every name, or an unscheduled closure on which it once served a placeholder
        only = report.get("archive_only_sessions") or {}
        both = pd.DatetimeIndex(sorted(set(only.get("live", [])) & set(only.get("trade", [])))).intersection(sess)
        on_declared = archive_bars_on(closed.union(held).union(both))      # what the archive holds there, recorded
        if len(held.difference(both)):
            raise HoldoutLocked(f"--held dates must be sample sessions that both caches serve only from the archive: "
                                f"{[str(d.date()) for d in held.difference(both)]}")
        if len(both.difference(held)):
            undeclared = [str(d.date()) for d in both.difference(held)]
            raise HoldoutLocked(f"sample sessions {undeclared} have no bar in either pull and come only from the "
                                f"archive (archive: {{date: names held, trade bars that traded}} = "
                                f"{ {d: on_declared[d] for d in undeclared} }). Declare each from the exchange's record: "
                                f"--closed DATE if the exchange was closed (an unscheduled closure), or --held DATE if "
                                f"it was open (a session the vendor dropped for every name), with --calendar-reason TEXT")
        last_sig = gates.last_signal_date(prices.dates, nd1_variant().H, 1, end)
        data_through = prices.dates[-1]
        when = datetime.now(timezone.utc)
        dest = READ_INPUTS / f"{when:%Y%m%dT%H%M%SZ}"
        copies = _copy_inputs(dest, h0)
        # the firings the read uses are the ones in its byte copy; a corrupt log refuses here, before the marker
        logged = _persisted(copies.get("nd_monitor_firings.jsonl", dest / "nd_monitor_firings.jsonl"))
        check_counts(logged, {LAST_KNOWN} | {pd.Timestamp(c) for c in counts_of_reads()})
        # the replications' calendar is checked before the marker too: a fixable gap must not spend the read
        cal_copy = copies.get("earnings_calendar_prospective.json", dest / "earnings_calendar_prospective.json")
        cal_ok, cal_why = calendar_covers(cal_copy, start, end, exits)
        if not cal_ok and not without_calendar:
            raise HoldoutLocked(f"the earnings calendar does not cover the sample ({cal_why}); fetch it again by the "
                                f"declared method, or pass a logged --without-calendar REASON to read with the five "
                                f"replications not computable")
        stamp = {"event": "read started", "when_utc": when.isoformat(timespec="seconds"), "head": code["head"],
                 "sample": [str(start.date()), str(end.date())],
                 "last_countable_signal": str(last_sig.date()), "data_through": str(data_through.date()),
                 "rerun_reason": rerun_reason,
                 "env_reason": env_reason, "closed": [str(d.date()) for d in closed],
                 "held": [str(d.date()) for d in held], "calendar_reason": calendar_reason,
                 "archive_on_declared_dates": on_declared,
                 "exits": {t: str(d.date()) for t, d in sorted(exits.items())}, "exit_reason": exit_reason,
                 "without_calendar": without_calendar if not cal_ok else None,
                 "live_inputs_sha256": h0}
        OUT.mkdir(parents=True, exist_ok=True)
        _append_record(MARKER, json.dumps(stamp))        # logged before any outcome is computed ...
        completed_reads()                                 # ... and read back: a torn record refuses here
        with open(RUNLOG, "a") as fh:
            if fh.tell() == 0:
                fh.write("# Prospective read log (model 2)\n\n| when (UTC) | event | sample | head / result | "
                         "rerun reason | env reason | closures |\n|---|---|---|---|---|---|---|\n")
            cal_txt = "; ".join(x for x in (
                ("closed " + ", ".join(stamp["closed"])) if len(closed) else "",
                ("held " + ", ".join(stamp["held"])) if len(held) else "") if x)
            ex_txt = ("exits " + ", ".join(f"{t} {d}" for t, d in stamp["exits"].items()) + ": " + exit_reason) \
                if exits else ""
            fh.write(f"| {stamp['when_utc']} | read started | {start.date()}..{end.date()} | head {code['head'][:12]} "
                     f"| {rerun_reason or 'first read'} | {env_reason or ''} | "
                     f"{'; '.join(x for x in ((cal_txt + ': ' + calendar_reason) if cal_txt else '', ex_txt) if x)} |\n")
        spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())["stock_model"]
        cal = json.loads((protocol.OUT / "sizing_calibration.json").read_text())
        r1 = p21(rf, prices, start, end)
        r2 = p22(rf, spec3["A"], spec3["s"], cal["kappa"], cal["kappa_ewma"], start, end)
        irp = ir_post_all(rf, prices, start, end)
        status = live.family_status(apply_prospective=False)
        mon = nd_monitor(rf, prices, int(status["ND"]["tier"]), as_of=end, persist=False, logged=logged,
                         insample_through=last_sig)
        res = {"declaration_sha256": decl_sha, "window": [str(start.date()), str(end.date())],
               "last_countable_signal": str(last_sig.date()), "data_through": str(data_through.date()),
               "sessions": [str(d.date()) for d in sess],
               "closed": stamp["closed"], "held": stamp["held"], "calendar_reason": calendar_reason,
               "exits": stamp["exits"], "exit_reason": exit_reason,
               "P2_1_ND1": r1, "P2_2_risk": r2, "ND_IR_post": irp,
               "monitor_at_end": mon,
               "decision": decide(r1, r2, mon["tier_effective"], irp["IR_post"], mon["pending_review"]),
               "reported": {"v2_survivors": survivors(rf, prices, start, end, spec3["A"], spec3["s"], cal_copy, exits),
                            "v1_off": v1_off_families(rf, prices, start, end)},
               "coverage": coverage_report(sess, {"price cache, closes": prices.adj_close.notna(),
                                                  "price cache, opens": prices.adj_open.notna(),
                                                  "model-1 panel, usable bars": panel_bars,
                                                  "model-1 panel, eligible": elig}, exits),
               "code": code, "environment": pre["environment"], "raw_inputs_sha256": raw,
               "live_inputs_sha256": h0, "live_inputs_copy": {k: _rel(v) for k, v in copies.items()},
               "data": {k: v for k, v in report.items() if k != "history_bars_filled"}, "stamp": stamp}
        name = f"read_{when:%Y%m%dT%H%M%SZ}.json"
        protocol.write_json(OUT / name, res)              # every read is kept; read.json is the latest
        protocol.write_json(OUT / "read.json", res)
        sha = _sha(OUT / name)
        # a git-ignored copy and a completion record, which no checkout and no `git clean` without -x or -X removes
        shutil.copyfile(OUT / name, dest / RESULT_COPY)
        if _sha(dest / RESULT_COPY) != sha:
            raise HoldoutLocked("the read's result copy does not match its output file")
        _append_record(MARKER, json.dumps({"event": "read completed", "when_utc": stamp["when_utc"], "file": name,
                                           "sha256": sha, "copy": _rel(dest / RESULT_COPY),
                                           "window": res["window"], "last_countable_signal": res["last_countable_signal"],
                                           "data_through": res["data_through"], "decision": res["decision"]}))
        with open(RUNLOG, "a") as fh:
            fh.write(f"| {datetime.now(timezone.utc).isoformat(timespec='seconds')} | read completed | "
                     f"{end.date()} | {name} | sha256 {sha[:16]} | |\n")
    return res


# ----------------------------------------------------------------------------- live monitors

def closed_nd1_events(rf, prices, as_of: pd.Timestamp | None = None, after: pd.Timestamp = LAST_KNOWN) -> pd.DataFrame:
    """ND1 events signalled after ``after`` whose 20-session window has closed by ``as_of``."""
    v = nd1_variant()
    dates = prices.dates
    as_of = pd.Timestamp(as_of) if as_of is not None else dates[-1]
    empty = pd.DataFrame(columns=["signal_date", "ticker", "excess_net"])
    later = dates[dates > pd.Timestamp(after)]
    if len(later) <= v.H + 1:
        return empty
    last = gates.last_signal_date(dates, v.H, 1, as_of)
    if last < later[0]:
        return empty
    res = registry.run(v, rf, prices, start=later[0], end=last, cost_bps=10.0, delay=1)
    if not len(res.trades):
        return empty
    return res.trades.sort_values(["signal_date", "ticker"]).reset_index(drop=True)


def monitor(trades: pd.DataFrame, dates: pd.DatetimeIndex, dev_mean: float, tier: int,
            standing: dict | None = None) -> dict:
    """The declared sequential guard and the rolling 40-trade demotion on closed events,
    each with the per-trade s.e. of the mean.

    ``standing`` holds the firings that stand already (logged ones): {"guard": bool,
    "demotions": [positions among today's events], "extra": count}. They are counted as
    they are and never re-spaced. Each demotion position blocks a new demotion within
    DEMOTE_WINDOW events on either side, so the recomputation adds only firings the log does
    not already cover. "extra" counts standing demotions with no position here (carried over
    from another count). The returned ``suspended_at`` and ``demotions_at`` are the NEW
    firings only."""
    standing = standing or {"guard": False, "demotions": [], "extra": 0}
    e = trades["excess_net"].to_numpy(float) if len(trades) else np.zeros(0)
    n = len(e)
    out = {"closed_events": int(n), "tier_declared": int(tier), "suspended_at": None, "demotions_at": [],
           "se": "per-trade s.e. of the mean"}
    if not standing["guard"]:
        for k in range(GUARD_EVERY, n + 1, GUARD_EVERY):
            s = trade_stats(e[:k])
            if s["se"] is not None and s["mean"] < dev_mean - 2.0 * s["se"]:
                out["suspended_at"] = int(k)
                break
    anchors = [int(a) for a in standing["demotions"]]
    for k in range(DEMOTE_WINDOW, n + 1):
        if any(abs(k - a) < DEMOTE_WINDOW for a in anchors):
            continue                                   # a further demotion needs 40 more events
        s = trade_stats(e[k - DEMOTE_WINDOW:k])
        if s["se"] is not None and s["mean"] < -s["se"]:
            out["demotions_at"].append(int(k))
            anchors.append(int(k))
    suspended = bool(standing["guard"] or out["suspended_at"] is not None)
    demotions = len(standing["demotions"]) + int(standing.get("extra", 0)) + len(out["demotions_at"])
    out.update(suspended=suspended, demotions=int(demotions),
               tier_effective=effective_tier(tier, suspended, demotions))
    out["running"] = {**trade_stats(e), "episode": episode_stats(trades, dates)} if n else {"n_events": 0}
    return out


def effective_tier(tier: int, suspended: bool, demotions: int) -> int:
    if suspended or demotions >= 2:
        return 0
    return max(0, int(tier) - int(demotions))


def _day(x, what: str) -> pd.Timestamp:
    import re
    if not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", x):
        raise ValueError(f"{what} must be a date written YYYY-MM-DD")
    return pd.Timestamp(x)


def _check_firing(f) -> None:
    if not isinstance(f, dict):
        raise ValueError("not an object")
    if f.get("rule") not in ("guard", "demotion"):
        raise ValueError("unknown rule")
    k = f.get("at_event")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("at_event must be a positive integer")
    ev = f.get("event")
    if ev is not None:
        if not isinstance(ev, dict) or not isinstance(ev.get("ticker"), str):
            raise ValueError("event must be null or {signal_date, ticker}")
        _day(ev.get("signal_date"), "event.signal_date")
    _day(f.get("after"), "after")
    _day(f.get("as_of"), "as_of")


def _persisted(path=None) -> list[dict]:
    """Every logged firing. Refuses on any line it cannot use: a firing that stands must never
    be silently dropped, and a bad line must stop the read before its marker, not after."""
    p = path or MONITOR_LOG
    if not p.exists():
        return []
    out = []
    for i, x in enumerate(p.read_text().splitlines(), 1):
        if not x.strip():
            continue
        try:
            f = json.loads(x)
            _check_firing(f)
        except Exception as exc:
            copy = "" if p == MONITOR_LOG else f" (the read's byte copy: repair {_rel(MONITOR_LOG)} and read again)"
            raise HoldoutLocked(f"{_rel(p)} line {i} is not a valid firing ({type(exc).__name__}: {exc}){copy}. "
                                f"If it is an incomplete last line (a failed append), delete only that line: that "
                                f"firing was never logged, and trading-live recomputes it. Otherwise restore that "
                                f"one line from a backup. Never replace the log with an older copy: every logged "
                                f"firing stands") from None
        out.append(f)
    return out


def _count(f: dict) -> pd.Timestamp:
    """The count a firing belongs to: the date after which its events were signalled."""
    return pd.Timestamp(f["after"])


def check_counts(logged: list[dict], valid: set) -> None:
    """Refuse a firing that belongs to no known count, which would otherwise be ignored."""
    bad = sorted({f["after"] for f in logged if _count(f) not in valid})
    if bad:
        raise HoldoutLocked(f"the firings log has firings of no known count (after = {bad}). A count is "
                            f"{LAST_KNOWN.date()} or a completed read's last countable signal, recorded in "
                            f"{_rel(MARKER)}. If a read's completion record is missing, rebuild it in the marker "
                            f"from that read's read_<time>.json or its copy (research/trading/PROSPECTIVE.md, How "
                            f"to run it). Never restore data/raw, the marker or the log from an older backup: "
                            f"these firings stand")


def completed_reads() -> list[dict]:
    """The completion records of every read made (the git-ignored marker), oldest first.

    Refuses on a marker line it cannot parse: a lost record would let live run as before the read."""
    if not MARKER.exists():
        return []
    out = []
    text = MARKER.read_text()
    lines = text.splitlines()
    for i, x in enumerate(lines, 1):
        if not x.strip():
            continue
        try:
            rec = json.loads(x)
            if not isinstance(rec, dict):
                raise ValueError("not an object")
        except Exception as exc:
            torn = " (the last line, cut short: a write that failed)" if i == len(lines) and not text.endswith("\n") else ""
            raise HoldoutLocked(f"{_rel(MARKER)} line {i} is unreadable ({type(exc).__name__}: {exc}){torn}. Repair "
                                f"that line by hand (research/trading/PROSPECTIVE.md, How to run it): rebuild a "
                                f"'read completed' record, with \"event\": \"read completed\", from its "
                                f"read_<time>.json or its copy data/raw/prospective_reads/<time>/read_result.json, or "
                                f"replace a 'read started' record with a valid one. Keep every other line, and never "
                                f"restore data/raw, the marker or the log from an older backup") from None
        if rec.get("event") == "read completed":
            out.append(rec)
    return out


def counts_of_reads() -> list[str]:
    """The post-read counts of every read made: each completed read's last countable signal, from the
    marker's completion records and from the read files in outputs/."""
    out = {r["last_countable_signal"] for r in completed_reads() if r.get("last_countable_signal")}
    for f in sorted(OUT.glob("read_*.json")):
        try:
            out.add(json.loads(f.read_text())["last_countable_signal"])
        except Exception:
            continue
    return sorted(out)


def latest_result() -> tuple[dict | None, str | None]:
    """The latest completed read's result and a note on where it came from.

    - With no completion record: outputs/trading/prospective/read.json if it exists.
    - Otherwise the latest record decides: read.json if it is that read's file byte for byte,
      else the read's git-ignored copy in data/raw/prospective_reads/. If neither matches the
      record, it refuses: live must never fall back silently to the tiers before the read."""
    path = OUT / "read.json"
    recs = completed_reads()
    if not recs:
        return (json.loads(path.read_text()), None) if path.exists() else (None, None)
    rec = recs[-1]
    if path.exists() and _sha(path) == rec.get("sha256"):
        return json.loads(path.read_text()), None
    copy = ROOT / str(rec.get("copy", ""))
    if rec.get("copy") and copy.is_file() and _sha(copy) == rec.get("sha256"):
        return json.loads(copy.read_text()), (f"{_rel(path)} is missing or is not the latest read; "
                                              f"used its copy {rec['copy']}")
    raise HoldoutLocked(f"a completed prospective read is recorded ({rec.get('file')}, sha256 "
                        f"{str(rec.get('sha256'))[:16]}), but neither {_rel(path)} nor its copy matches it; "
                        f"restore outputs/trading/prospective/ from the commit that holds it")


def interim_firings(logged: list[dict], pr: dict, post=None) -> list[dict]:
    """Firings that stand on top of the read's tier: logged in the pre-read count after the
    sample's end and before the read (on data through the read's last session at most), on
    events the read did not judge.

    - A firing on an in-sample event is the read's: the read counts every logged firing on an
      in-sample event, whenever it was logged, and its recomputation saw the event.
    - A demotion within DEMOTE_WINDOW events of one the read counted is the same demotion.
      Both are placed in the read's sequence: the read's closed events, then ``post`` (today's
      events signalled after the sample's last countable signal), a firing by the event it fired
      on. Its logged at_event counts another run's sequence, so it is used only for a line that
      records no event."""
    import bisect
    end = pd.Timestamp(pr["window"][1])
    last = pd.Timestamp(pr["monitors_count_signals_after"])
    through = pd.Timestamp(pr["data_through"]) if pr.get("data_through") else None
    n_read = int(pr.get("read_closed_events", 0))
    counted = [int(x) for x in pr.get("read_demotions_at", [])]
    keys = sorted(_event_index(post).keys()) if post is not None and len(post) else []
    out = []
    for f in logged:
        if _count(f) != LAST_KNOWN or pd.Timestamp(f["as_of"]) <= end:
            continue
        if through is not None and pd.Timestamp(f["as_of"]) > through:
            continue                                   # computed on data the read never had
        ev = f.get("event")
        in_sample = pd.Timestamp(ev["signal_date"]) <= last if ev else int(f["at_event"]) <= n_read
        if in_sample:
            continue
        if f["rule"] == "demotion":
            if ev and post is not None:                # its place among today's post-sample events
                pos = n_read + bisect.bisect_left(keys, (ev["signal_date"], ev["ticker"])) + 1
            else:
                pos = int(f["at_event"])
            if any(abs(pos - p) < DEMOTE_WINDOW for p in counted):
                continue
        out.append(f)
    return out


def _event_index(trades: pd.DataFrame) -> dict:
    if not len(trades):
        return {}
    return {(str(pd.Timestamp(d).date()), str(t)): i + 1 for i, (d, t) in
            enumerate(zip(trades["signal_date"], trades["ticker"]))}


def _event_id(trades: pd.DataFrame, k: int) -> dict | None:
    """The k-th closed event (1-based), the one a firing at event k fired on."""
    if not 1 <= k <= len(trades):
        return None
    r = trades.iloc[k - 1]
    return {"signal_date": str(pd.Timestamp(r["signal_date"]).date()), "ticker": str(r["ticker"])}


def _position(f: dict, index: dict, same_count: bool = True) -> int | None:
    """A logged firing's position among today's events: found by its event; else, within its
    own count, its logged index; else (a firing carried from another count) none."""
    ev = f.get("event") or {}
    k = index.get((ev.get("signal_date"), ev.get("ticker")))
    if k is not None:
        return int(k)
    return int(f["at_event"]) if same_count else None


def _key(f: dict) -> tuple:
    ev = f.get("event") or {}
    return (f["rule"], f["after"], ev.get("signal_date"), ev.get("ticker")) if ev else (f["rule"], f["after"], f["at_event"])


def _unique(fs: list[dict]) -> list[dict]:
    """Each firing once: a line repeated (a concurrent run, a log concatenated twice) is one firing."""
    seen, out = set(), []
    for f in fs:
        k = _key(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def standing_state(trades: pd.DataFrame, logged: list[dict], carried: list[dict] | None = None) -> dict:
    """The firings that stand, as monitor() takes them. ``logged``: this count's logged firings;
    ``carried``: firings that stand from another count (see nd_monitor). Repeated lines count once."""
    index = _event_index(trades)
    logged = _unique(logged)
    carried = _unique(carried or [])
    pos = [_position(f, index) for f in logged if f["rule"] == "demotion"]
    cpos = [_position(f, index, same_count=False) for f in carried if f["rule"] == "demotion"]
    return {"guard": any(f["rule"] == "guard" for f in logged + carried),
            "demotions": sorted(pos + [p for p in cpos if p is not None]),
            "extra": sum(p is None for p in cpos)}


def nd_monitor(rf, prices, tier: int, as_of=None, persist: bool = True, after: pd.Timestamp = LAST_KNOWN,
               logged: list[dict] | None = None, carried: list[dict] | None = None, trades=None,
               locked: bool = False, insample_through=None) -> dict:
    """The monitors on the closed events signalled after ``after``, with the log as their state.

    - Every firing logged for this count (``after``) stands as it is. The recomputation on
      today's events adds only firings the log does not already cover, and those are appended
      to the log (``persist``), unless the log already holds a firing of this count from a
      newer cache (this run's data are older; it logs nothing).
    - The read and live use this one rule. The read passes ``as_of`` = the sample's end and
      ``insample_through`` = its last countable signal: it counts the firings logged by the
      sample's end, and every firing on an in-sample event whenever it was logged.
    - After the read, live counts afresh from the sample's last countable signal.
      ``carried`` then holds the interim firings (logged after the sample's end and before
      the read, on post-sample events) and earlier reads' post-read firings. They stand on
      top of the read's tier: they are counted, but never re-logged.
    - ``trades``: the closed events, if the caller computed them. ``locked``: the caller holds
      the log lock and read ``logged`` under it (live does, from the read to the append)."""
    sel = json.loads(protocol.SELECTED.read_text())
    dev_mean = float(sel["families"]["ND"]["chosen_stats"]["mean_event_excess"])
    after = pd.Timestamp(after)
    stamp_as_of = pd.Timestamp(as_of) if as_of is not None else prices.dates[-1]
    tr = trades if trades is not None else closed_nd1_events(rf, prices, as_of, after)
    if not persist or locked:
        return _nd_monitor(tr, prices, tier, dev_mean, after, stamp_as_of, persist,
                           _persisted() if logged is None else logged, carried, insample_through)
    with _log_lock():                                  # the caller's list is stale: read the log under the lock
        return _nd_monitor(tr, prices, tier, dev_mean, after, stamp_as_of, persist, _persisted(), carried,
                           insample_through)


@contextlib.contextmanager
def _log_lock():
    """Serialise the firings log's read-compute-append across trading-live runs: live_monitors
    holds it from reading the log to the append. Not re-entrant (a second flock in the same
    process blocks), so callers that hold it pass locked=True. Like the read, it needs a POSIX
    system (Linux or macOS)."""
    try:
        import fcntl
    except ImportError:
        raise HoldoutLocked("the live monitors need a POSIX system (Linux or macOS): fcntl is not available") from None
    MONITOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(MONITOR_LOG.with_name(MONITOR_LOG.name + ".lock"), "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _append_record(path, text: str) -> None:
    """Append lines on an O_APPEND descriptor, starting on a fresh line: every byte is written
    (a short write is retried, a failed one raises), then fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        lead = b""
        if os.fstat(fd).st_size:
            with open(path, "rb") as fh:
                fh.seek(-1, os.SEEK_END)
                lead = b"" if fh.read(1) == b"\n" else b"\n"
        data = memoryview(lead + (text if text.endswith("\n") else text + "\n").encode())
        while len(data):
            n = os.write(fd, data)
            if n <= 0:
                raise OSError(f"could not write to {path}")
            data = data[n:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _append(lines: list[str]) -> None:
    """Firings, appended to the log in one checked write."""
    _append_record(MONITOR_LOG, "".join(x + "\n" for x in lines))


def _in_sample(f: dict, through, n_events: int) -> bool:
    ev = f.get("event")
    return pd.Timestamp(ev["signal_date"]) <= pd.Timestamp(through) if ev else int(f["at_event"]) <= n_events


def _nd_monitor(tr, prices, tier, dev_mean, after, stamp_as_of, persist, allf, carried, insample_through=None):
    own = [f for f in allf if _count(f) == after]
    if persist:                                        # live: every logged firing of this count stands
        mine, newer = own, sorted({f["as_of"] for f in own if pd.Timestamp(f["as_of"]) > stamp_as_of})
    else:                                              # the read: logged by the sample's end, or in-sample
        mine = [f for f in own if pd.Timestamp(f["as_of"]) <= stamp_as_of
                or (insample_through is not None and _in_sample(f, insample_through, len(tr)))]
        newer = []
    st = standing_state(tr, mine, carried)
    m = monitor(tr, prices.dates, dev_mean, tier, standing=st)
    new = []
    if m["suspended_at"] is not None:
        new.append({"rule": "guard", "at_event": int(m["suspended_at"]), "event": _event_id(tr, m["suspended_at"])})
    for k in m["demotions_at"]:
        new.append({"rule": "demotion", "at_event": int(k), "event": _event_id(tr, k)})
    if persist and new and not newer:
        _append([json.dumps({**f, "after": str(after.date()), "as_of": str(stamp_as_of.date()),
                             "logged_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}) for f in new])
    out = {**m, "dev_mean_event_excess": dev_mean, "counts_signals_after": str(after.date()),
           "as_of": str(stamp_as_of.date()), "logged_firings": mine, "carried_firings": carried or [],
           "new_firings": new, "demotions_counted": st["demotions"] + m["demotions_at"],
           "pending_review": bool(m["suspended"] or m["demotions"] >= 2)}
    if persist and new and newer:
        out["not_logged"] = f"the log holds firings of this count from a newer cache (as_of {newer}); this run's data are older"
    return out


def apply_monitor(status: dict, mon: dict) -> dict:
    """Lower ND's live tier to the monitors' effective tier. It is never raised."""
    nd = dict(status["ND"])
    nd["monitor"] = mon
    if mon["tier_effective"] < nd.get("tier", 0):
        nd["why"] = nd.get("why", "") + f"; lowered to Tier {mon['tier_effective']} by the live monitor"
        nd["tier"] = mon["tier_effective"]
    return {**status, "ND": nd}
