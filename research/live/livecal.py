"""Sessions, declared closures, open times and Robinhood coverage for model 1's live path.

trading/calendar.py (in the locked tree) knows the NYSE's published schedule. An unscheduled
full-day closure (a national day of mourning, a weather or systems closure) is not in it. Such a
day is declared in config/live_closures.json, and every live command reads that file by default:
guard.py (forecast, score, check), layers.py, earnings_pit.py and extra_scores.py. A declared
closure is a correction of fact, not an amendment:
- it is not a session: no row of any source counts on it, the next session's drawdown is measured
  from the session before it, and no forecast targets it;
- a forecast written for it before it was declared is void (neither scored nor missing);
- the layers' samples (docs/LAYERS.md) skip it and run one session longer.

The file is append-only. Each entry gives the date, the exchange's reason, the source of the
record and the time it was declared. A date must be a scheduled weekday in trading/calendar.py.

Times: a session opens at 09:30 New York, also on an early-close day; it closes at 16:00 (13:00 on
an early-close day). Robinhood's daily bar for a session is available from 00:00 UTC of the next
calendar day (docs/LAYERS.md, daily routine).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from fearsignal.forecast import HALF_DAYS, HALF_DAYS_COVER_THROUGH
from fearsignal.trading import calendar

ROOT = Path(__file__).resolve().parents[2]
CLOSURES = ROOT / "config" / "live_closures.json"
RH_DIR = ROOT / "data" / "raw" / "robinhood"
NY = "America/New_York"
FALLBACK_SESSIONS = 2         # Robinhood's bars may be waited for this many sessions, then Yahoo's count
LOCKED_CODE = ("research/live/layers.py", "research/live/earnings_pit.py", "research/live/guard.py",
               "research/live/livecal.py")
_ENTRY_KEYS = {"date", "reason", "source", "declared_utc"}


def now_utc() -> pd.Timestamp:
    """The wall clock (tests replace this function)."""
    return pd.Timestamp.now(tz="UTC")


def utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def iso(t) -> str:
    return utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- closures and sessions

def closure_entries() -> list[dict]:
    if not CLOSURES.exists():
        return []
    doc = json.loads(CLOSURES.read_text())
    ents = doc.get("closures", [])
    seen = set()
    for e in ents:
        if set(e) != _ENTRY_KEYS:
            raise ValueError(f"{CLOSURES.name}: an entry needs exactly {sorted(_ENTRY_KEYS)}: {e}")
        d = pd.Timestamp(e["date"])
        if d in seen:
            raise ValueError(f"{CLOSURES.name}: {d.date()} is declared twice")
        if not calendar.scheduled([d])[0]:
            raise ValueError(f"{CLOSURES.name}: {d.date()} is not a scheduled session in trading/calendar.py")
        if not str(e["reason"]).strip() or not str(e["source"]).strip():
            raise ValueError(f"{CLOSURES.name}: {d.date()} needs a reason and a source")
        utc(e["declared_utc"])
        seen.add(d)
    return ents


def closures() -> pd.DatetimeIndex:
    """The declared unscheduled closures."""
    return pd.DatetimeIndex(sorted(pd.Timestamp(e["date"]) for e in closure_entries()))


def rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def closures_info() -> dict:
    return {"file": rel(CLOSURES), "dates": [str(d.date()) for d in closures()],
            "sha256": sha256(CLOSURES) if CLOSURES.exists() else None}


def is_session(dates) -> np.ndarray:
    """True where a date is a scheduled NYSE session that is not a declared closure."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    return calendar.scheduled(d) & ~np.asarray(d.isin(closures()), bool)


def _covered(last: pd.Timestamp) -> None:
    end = min(HALF_DAYS_COVER_THROUGH, calendar.NYSE_HOLIDAYS.max() + pd.offsets.YearEnd(0))
    if last > end:
        raise ValueError("the NYSE holiday / early-close tables do not cover these sessions; extend them")


def sessions_after(day, n: int) -> pd.DatetimeIndex:
    """The ``n`` live sessions after ``day`` (``day`` itself need not be a session)."""
    day = pd.Timestamp(day).normalize()
    out = pd.DatetimeIndex([])
    start, span = day + pd.Timedelta(days=1), 2 * n + 10
    while len(out) < n:
        cand = pd.bdate_range(start, periods=span)
        out = out.append(cand[is_session(cand)])
        start = cand[-1] + pd.Timedelta(days=1)
    out = out[:n]
    if n:
        _covered(out[-1])
    return out


def next_session(day) -> pd.Timestamp:
    return sessions_after(day, 1)[0]


def sessions_from(first, n: int) -> pd.DatetimeIndex:
    """The ``n`` live sessions from ``first`` on (``first`` included when it is a session)."""
    return sessions_after(pd.Timestamp(first) - pd.Timedelta(days=1), n)


def sessions_between(a, b) -> pd.DatetimeIndex:
    """Live sessions in [a, b]."""
    days = pd.bdate_range(pd.Timestamp(a).normalize(), pd.Timestamp(b).normalize())
    return days[is_session(days)]


def is_half_day(d) -> bool:
    return pd.Timestamp(d).normalize() in HALF_DAYS


def open_utc(d) -> pd.Timestamp:
    """09:30 New York on ``d``, in UTC (early-close days open at 09:30 too)."""
    return pd.Timestamp(f"{pd.Timestamp(d).date()} 09:30").tz_localize(NY).tz_convert("UTC")


def final(d, now=None) -> bool:
    """True once ``d``'s bars are final (its close plus the settle time has passed)."""
    return bool(calendar.final([pd.Timestamp(d)], now_utc() if now is None else now)[0])


# --------------------------------------------------------------------------- Robinhood coverage

def rh_served_through(paths=None) -> dict[str, pd.Timestamp]:
    """Per ticker, the last date through which Robinhood's saved daily bars are final.

    A file saved by rh_bars.py records its call's input and fetch time. Its bars are final through
    min(end_time - 1 day, the fetch's UTC date - 1 day) for every symbol it requested, whether or not
    a symbol has a bar on each session (a halted name has none). A file without that record counts
    only through each symbol's latest non-interpolated bar in it."""
    out: dict[str, pd.Timestamp] = {}
    for path in sorted(RH_DIR.glob("*.json")) if paths is None else paths:
        doc = json.loads(Path(path).read_text())
        inp, fetched = doc.get("input") or {}, doc.get("fetched_utc")
        cap = None
        if inp.get("end_time") and fetched:
            end = pd.Timestamp(str(inp["end_time"])[:10]) - pd.Timedelta(days=1)
            cap = min(end, pd.Timestamp(utc(fetched).date()) - pd.Timedelta(days=1))
        for res in doc["data"]["results"]:
            tk = res.get("symbol")
            if cap is not None:
                served = cap
            else:
                ds = [pd.Timestamp(b["begins_at"][:10]) for b in res.get("bars", []) if not b.get("interpolated")]
                if not ds:
                    continue
                served = max(ds)
            if tk not in out or served > out[tk]:
                out[tk] = served
    return out


def bars_source(source: str, last, names, now=None) -> tuple[str, dict]:
    """Which source's bars count for an outcome that needs sessions through ``last``.

    Yahoo: Yahoo. Robinhood: Robinhood once its saved bars are final through ``last`` for every name
    in ``names``. Until then the outcome waits (SystemExit), except that once the bars of the
    FALLBACK_SESSIONS-th session after ``last`` are final, the Yahoo source (with the archive's
    restored bars) is used and the reason is recorded. Robinhood's windows all start on 2026-11-13,
    so any later save covers every earlier session."""
    last = pd.Timestamp(last)
    if source != "robinhood":
        return source, {"bars": source}
    served = rh_served_through()
    short = sorted(n for n in names if n not in served or served[n] < last)
    if not short:
        return "robinhood", {"bars": "robinhood", "robinhood_final_through": str(min(served[n] for n in names).date())
                             if names else None}
    deadline = sessions_after(last, FALLBACK_SESSIONS)[-1]
    if final(deadline, now):
        return "yahoo", {"bars": "yahoo (archive-restored)",
                         "fallback": f"Robinhood's bars were not final through {last.date()} for {len(short)} "
                                     f"name(s) by the close of {deadline.date()}",
                         "names_not_served": short}
    raise SystemExit(f"Robinhood's saved bars are not final through {last.date()} for {len(short)} name(s), e.g. "
                     f"{short[:5]}; save them with research/live/rh_bars.py first (Yahoo's bars count instead "
                     f"once {deadline.date()}'s bars are final)")


# --------------------------------------------------------------------------- code version

def code_info() -> dict:
    """SHA-256 of the code that defines the layers' tests, git HEAD, and whether research/live or
    config has uncommitted changes to tracked files."""
    shas = {f: sha256(ROOT / f) for f in LOCKED_CODE}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--",
                                     "research/live", "config"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    return {"sha256": shas, "git_head": head, "dirty": dirty}
