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
record and the time it was declared. A date must be a scheduled weekday in trading/calendar.py. A
declaration made in error (the exchange's record shows the day open) is withdrawn by an entry in
``retractions`` with the same keys; the date is then a session again. guard.py refuses a panel in
which a declared closure has traded bars (more than 10% of the names listed closed away from their
previous close, or any name on Robinhood's latest own date, which it may still be publishing), so a
wrong date cannot silently delete a session once some source holds the date's bars.

Times: a session opens at 09:30 New York, also on an early-close day; it closes at 16:00 (13:00 on
an early-close day). Robinhood publishes a session's daily bars name by name, for hours after the
close (on 2026-12-01 a call at 02:30 UTC still had gap-fill bars for most names of 11-30, and all
were real by 10:05 UTC). Its bars are saved after 00:00 UTC of the next calendar day (docs/LAYERS.md,
daily routine), and a saved call serves each name only through its own latest real bar
(rh_served_through).

The layers lock (config/layers_lock.json, docs/LAYERS.md "What counts") is read here, so that every
writer of a file that feeds the layers' declared tests (layers.py, and guard.py's score of a target
that has a layers file) refuses from code that is not a committed, declared version.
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
LAYERS_LOCK = ROOT / "config" / "layers_lock.json"
LAYER_SPECS = ("config/layer_earnings_f2.json", "config/layer_halfday_h.json", "config/layer_vol_v1.json")
NY = "America/New_York"
FALLBACK_SESSIONS = 2         # Robinhood's bars may be waited for this many sessions, then Yahoo's count
LOCKED_CODE = ("research/live/layers.py", "research/live/earnings_pit.py", "research/live/guard.py",
               "research/live/livecal.py", "research/live/fit_layers.py")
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

def _entries(doc: dict, key: str) -> list[dict]:
    ents = doc.get(key, [])
    seen = set()
    for e in ents:
        if set(e) != _ENTRY_KEYS:
            raise ValueError(f"{CLOSURES.name}: an entry needs exactly {sorted(_ENTRY_KEYS)}: {e}")
        d = pd.Timestamp(e["date"])
        if d in seen:
            raise ValueError(f"{CLOSURES.name}: {d.date()} is in {key} twice")
        if not calendar.scheduled([d])[0]:
            raise ValueError(f"{CLOSURES.name}: {d.date()} is not a scheduled session in trading/calendar.py")
        if not str(e["reason"]).strip() or not str(e["source"]).strip():
            raise ValueError(f"{CLOSURES.name}: {d.date()} needs a reason and a source")
        utc(e["declared_utc"])
        seen.add(d)
    return ents


def closure_entries() -> list[dict]:
    """The declared closures that stand (declared and not retracted)."""
    if not CLOSURES.exists():
        return []
    doc = json.loads(CLOSURES.read_text())
    ents, gone = _entries(doc, "closures"), _entries(doc, "retractions")
    declared = {pd.Timestamp(e["date"]) for e in ents}
    for e in gone:
        if pd.Timestamp(e["date"]) not in declared:
            raise ValueError(f"{CLOSURES.name}: {e['date']} is retracted but was never declared")
    out = {pd.Timestamp(e["date"]) for e in gone}
    return [e for e in ents if pd.Timestamp(e["date"]) not in out]


def closures() -> pd.DatetimeIndex:
    """The declared unscheduled closures (less any retracted)."""
    return pd.DatetimeIndex(sorted(pd.Timestamp(e["date"]) for e in closure_entries()))


def rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def closures_info() -> dict:
    retracted = ([e["date"] for e in json.loads(CLOSURES.read_text()).get("retractions", [])]
                 if CLOSURES.exists() else [])
    return {"file": rel(CLOSURES), "dates": [str(d.date()) for d in closures()], "retracted": retracted,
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


GUARDED_FROM = "2026-12-02"    # from this target on, every forecast is written by guard.py forecast


def canon(target) -> str:
    """``target`` as YYYY-MM-DD; refuses any other spelling (file names and F2's flags key on it)."""
    s = str(pd.Timestamp(target).date())
    if str(target) != s:
        raise SystemExit(f"a target is written YYYY-MM-DD ({s}), not {target!r}")
    return s


def close_utc(d) -> pd.Timestamp:
    """The NYSE close on ``d`` in UTC (16:00 New York, 13:00 on an early-close day)."""
    return calendar.close_utc([pd.Timestamp(d)])[0]


def final(d, now=None) -> bool:
    """True once ``d``'s bars are final (its close plus the settle time has passed)."""
    return bool(calendar.final([pd.Timestamp(d)], now_utc() if now is None else now)[0])


# --------------------------------------------------------------------------- Robinhood coverage

def _session_before(d: pd.Timestamp) -> pd.Timestamp:
    return sessions_between(d - pd.Timedelta(days=14), d - pd.Timedelta(days=1))[-1]


def rh_served_through(paths=None) -> dict[str, pd.Timestamp]:
    """Per ticker, the last date through which Robinhood's saved daily bars are final.

    Robinhood publishes a session's bars name by name; until a name's bar is published the call
    returns a gap-fill ('interpolated') bar or none. A file saved by rh_bars.py records its call's
    input and fetch time, and serves each symbol it requested through the later of
    - the symbol's own latest real (non-interpolated) bar, and
    - the live session before the latest real bar any symbol in the call holds (once a later session
      is published, every earlier one is complete; a name without a bar there did not trade, e.g. a
      halt),
    capped by end_time - 1 day and the fetch's UTC date - 1 day. A file without that record counts
    only through each symbol's own latest real bar."""
    out: dict[str, pd.Timestamp] = {}
    for path in sorted(RH_DIR.glob("*.json")) if paths is None else paths:
        doc = json.loads(Path(path).read_text())
        inp, fetched = doc.get("input") or {}, doc.get("fetched_utc")
        own = {}
        for res in doc["data"]["results"]:
            ds = [pd.Timestamp(b["begins_at"][:10]) for b in res.get("bars", []) if not b.get("interpolated")]
            own[res.get("symbol")] = max(ds) if ds else None
        held = [d for d in own.values() if d is not None]
        recorded = bool(inp.get("end_time") and fetched)
        if recorded and not held:
            continue                                      # a recorded call with no real bar at all serves nothing
        if recorded:
            end = pd.Timestamp(str(inp["end_time"])[:10]) - pd.Timedelta(days=1)
            cap = min(end, pd.Timestamp(utc(fetched).date()) - pd.Timedelta(days=1))
            floor = _session_before(max(held))
        for tk, last in own.items():
            if recorded:
                served = min(max(d for d in (last, floor) if d is not None), cap)
            elif last is not None:
                served = last
            else:
                continue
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

def _git(*args: str) -> str | None:
    """git's output, or None when git fails (an unknown answer is never read as a clean one)."""
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


DIRTY_SCOPE = ("research/live", "config", "src/fearsignal")   # uncommitted or untracked files here: dirty


def code_info() -> dict:
    """SHA-256 of the code that defines the layers' tests, git HEAD, and whether research/live, config
    or src/fearsignal has uncommitted changes or untracked files that git does not ignore (None when
    git cannot tell)."""
    shas = {f: sha256(ROOT / f) for f in LOCKED_CODE}
    head = _git("rev-parse", "HEAD")
    st = _git("status", "--porcelain", "--", *DIRTY_SCOPE)
    return {"sha256": shas, "git_head": head.strip() if head is not None else None,
            "dirty": None if st is None or head is None else bool(st.strip())}


# --------------------------------------------------------------------------- the layers lock

def spec_sha() -> dict[str, str]:
    """SHA-256 of the three layer specs."""
    return {f: sha256(ROOT / f) for f in LAYER_SPECS}


def lock_doc() -> dict | None:
    return json.loads(LAYERS_LOCK.read_text()) if LAYERS_LOCK.exists() else None


def _key(code_sha: dict) -> str:
    return json.dumps(code_sha, sort_keys=True)


def lock_history() -> tuple[dict[str, pd.Timestamp], list[str]]:
    """From git: for each declared code version, the author time of the first commit of
    config/layers_lock.json that holds it (kept by rebase, amend and cherry-pick, unlike the commit
    time); and the problems: a shallow history, the file untracked or with uncommitted changes, or a
    committed revision that does not extend the one before it (append-only)."""
    r = rel(LAYERS_LOCK)
    problems: list[str] = []
    shallow = _git("rev-parse", "--is-shallow-repository")
    tracked = _git("ls-files", "--", r)
    status = _git("status", "--porcelain", "--", r)
    log = _git("log", "--reverse", "--format=%H %aI", "--", r)
    if shallow is None or tracked is None or status is None or log is None:
        return {}, ["git cannot tell whether config/layers_lock.json is committed"]
    if shallow.strip() == "true":
        return {}, ["the git history is shallow, so the lock's commits cannot be read (git fetch --unshallow)"]
    if not tracked.strip():
        problems.append("config/layers_lock.json is not committed")
    elif status.strip():
        problems.append("config/layers_lock.json has uncommitted changes")
    first: dict[str, pd.Timestamp] = {}
    prev, prev_specs = None, None
    for line in log.split("\n"):
        if not line.strip():
            continue
        sha, when = line.split(" ", 1)
        text = _git("show", f"{sha}:{r}")
        if text is None:                                   # the file was deleted in this commit
            problems.append(f"config/layers_lock.json was deleted in commit {sha[:10]}")
            continue
        try:
            doc = json.loads(text)
            vs = doc["versions"]
        except (ValueError, KeyError, TypeError):
            problems.append(f"config/layers_lock.json is malformed in commit {sha[:10]}")
            continue
        if prev is not None and (vs[:len(prev)] != prev or doc.get("specs_sha256") != prev_specs):
            problems.append(f"commit {sha[:10]} rewrote earlier entries of config/layers_lock.json")
        for v in vs:
            first.setdefault(_key(v["code_sha256"]), utc(when))
        prev, prev_specs = vs, doc.get("specs_sha256")
    return first, problems


def lock_view() -> dict | None:
    """config/layers_lock.json as the declared tests use it. Each version's ``effective_utc`` is the
    later of its declared_utc and the author time of the first commit that holds it (None if no
    commit does); ``problems`` lists what makes the lock unusable (lock_history)."""
    doc = lock_doc()
    if doc is None:
        return None
    first, problems = lock_history()
    for v in doc["versions"]:
        c = first.get(_key(v["code_sha256"]))
        v["effective_utc"] = None if c is None else iso(max(utc(v["declared_utc"]), c))
    doc["problems"] = problems
    return doc


def declared(code: dict | None, when, lockd: dict) -> str | None:
    """None if ``code`` (a file's recorded code_info) is a version that took effect before ``when``,
    from committed code; else why not."""
    if not code or not code.get("sha256") or when is None:
        return "no code version recorded"
    if code.get("dirty") is not False:
        return ("written with uncommitted changes or untracked files in research/live, config or src/fearsignal"
                if code.get("dirty")
                else "written where git could not tell whether the code was committed")
    t = utc(when)
    for v in lockd["versions"]:
        if v["code_sha256"] == code["sha256"] and v.get("effective_utc") and utc(v["effective_utc"]) <= t:
            return None
    return "its code version was not declared in config/layers_lock.json before the file was written"


def write_problems(now=None) -> list[str]:
    """Why a file that feeds the layers' declared tests may not be written now (empty: it may): the
    lock missing, uncommitted or rewritten, the specs not the declared ones, uncommitted changes in
    research/live or config, or running code that is not a declared version."""
    lockd = lock_view()
    if lockd is None:
        return ["config/layers_lock.json is missing: declare the code (layers.py lock --reason TEXT) and "
                "commit the lock first"]
    out = list(lockd["problems"])
    if lockd.get("specs_sha256") != spec_sha():
        out.append("the layer specs are not the declared ones")
    code, t = code_info(), utc(now_utc() if now is None else now)
    if code["dirty"] is not False:
        out.append("research/live, config or src/fearsignal has uncommitted changes or untracked files (commit or "
                   "revert them, then rerun; declare a new version only if a pinned file changed)"
                   if code["dirty"] else "git cannot tell whether the code is committed")
    else:
        mine = [v for v in lockd["versions"] if v["code_sha256"] == code["sha256"]]
        if not mine:
            out.append("the running code is not a declared version (commit it, run layers.py lock --reason TEXT, "
                       "commit and push the lock, rerun)")
        elif lockd["problems"]:
            pass                              # the lock's history cannot be read; the problems above say why
        elif not any(v.get("effective_utc") and utc(v["effective_utc"]) <= t for v in mine):
            eff = [v.get("effective_utc") for v in mine]
            out.append(f"the running code is declared but takes effect only at {eff} (its lock commit): wait, then "
                       f"rerun" if any(eff) else "the running code's declaration is not committed (commit the lock)")
    return out
