"""Windows and the holdout lock of the fy leveraged-fund program (research only: nothing here places, routes,
reviews or approves an order).

Windows (fixed for the program; they replace the earlier option-era fy windows)
  DEV      1986-01-02 .. 2018-12-31   free to read, fit and select
  HOLDOUT  2019-01-02 .. 2026-11-27   read once, later, only after the finalists are frozen
  LIVE     sessions after 2026-11-27  live-forward only: never used to fit or select

Lock semantics (they mirror research/levered/code/engine.py::check_window)
  - A read whose last date is on or before DEV_END is free (window 'DEV', or 'PRE' before DEV_START).
  - A read whose last date is after DEV_END and on or before HO_END raises HoldoutLocked unless
    research/fy/results/FINALISTS.json exists and lists at least one finalist under the key "finalists". Every such
    read appends one JSON line to research/fy/results/holdout_reads.log carrying the FINALISTS.json sha256. The
    New Year gap (2019-01-01) between DEV_END and HO_START is locked too.
  - A read past HO_END raises, like the levered engine. The one exception is an explicit live-forward read
    (live_forward=True), which also needs FINALISTS.json and is logged with window "LIVE"; it exists so that frozen
    finalists can be tracked forward, never to fit or select.

Every loader of research/fy/code/letf_data.py (load_bars, load_synth, load_rates, load_vix, universe) calls
check_window on the last date it returns. The backtest engine (letf_engine.py) adds a second, non-logging check:
it refuses to run on dates past DEV_END while the lock is closed (window_allowed).

Note: the repository's .gitignore ignores *.log, so holdout_reads.log is not committed unless it is force-added.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FY = os.path.dirname(HERE)                                   # research/fy
REPO = os.path.dirname(os.path.dirname(FY))                  # repository root
RESULTS = os.path.join(FY, "results")
FINALISTS_PATH = os.path.join(RESULTS, "FINALISTS.json")
HOLDOUT_LOG = os.path.join(RESULTS, "holdout_reads.log")

DEV_START, DEV_END = pd.Timestamp("1986-01-02"), pd.Timestamp("2018-12-31")
HO_START, HO_END = pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27")
LIVE_START = HO_END + pd.Timedelta(days=1)                   # live-forward only from here on

WINDOWS = {"DEV": (DEV_START, DEV_END), "HOLDOUT": (HO_START, HO_END)}


class HoldoutLocked(RuntimeError):
    """A read reaches past DEV_END without the finalists file, or past HO_END without an explicit live-forward read."""


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def window_of(date) -> str:
    """'PRE' before DEV_START, 'DEV', 'HOLDOUT' (any date after DEV_END through HO_END, so the New Year gap is locked
    too) or 'LIVE' (after HO_END)."""
    d = pd.Timestamp(date).normalize()
    if d < DEV_START:
        return "PRE"
    if d <= DEV_END:
        return "DEV"
    if d <= HO_END:
        return "HOLDOUT"
    return "LIVE"


def window_bounds(name: str) -> tuple:
    """(start, end) of 'DEV' or 'HOLDOUT'."""
    return WINDOWS[name.upper()]


def _finalists(finalists_path: str) -> tuple:
    if not finalists_path or not os.path.exists(finalists_path):
        raise HoldoutLocked("HOLDOUT is read once, only after the finalists are frozen in "
                            "research/fy/results/FINALISTS.json")
    with open(finalists_path) as fh:
        try:
            fin = json.load(fh)
        except json.JSONDecodeError as ex:
            raise HoldoutLocked(f"the finalists file is not valid JSON: {ex}") from None
    ids = fin.get("finalists") if isinstance(fin, dict) else None
    if not ids:
        raise HoldoutLocked("the finalists file lists no finalist (key 'finalists')")
    names = [f if isinstance(f, str) else (f.get("id") if isinstance(f, dict) else str(f)) for f in ids]
    return sha256_file(finalists_path), names


def _caller() -> str:
    """file:function of the first frame outside this module (for the audit log)."""
    for fr in inspect.stack()[2:]:
        if os.path.abspath(fr.filename) != os.path.abspath(__file__):
            return f"{os.path.basename(fr.filename)}:{fr.function}"
    return "?"


def check_window(end, *, purpose: str = "", start=None, finalists_path: str | None = None,
                 log_path: str | None = None, live_forward: bool = False) -> dict:
    """Guard for every data read; `end` is the last date the read returns.

    end <= DEV_END: free, returns {'window': 'DEV' or 'PRE', ...}.
    DEV_END < end <= HO_END: needs the finalists file; the read is appended to the holdout log.
    end > HO_END: raises unless live_forward=True (then the finalists file is needed and the read is logged).
    finalists_path / log_path default to research/fy/results/FINALISTS.json and holdout_reads.log (tests pass
    temporary paths)."""
    end = pd.Timestamp(end).normalize()
    finalists_path = FINALISTS_PATH if finalists_path is None else finalists_path
    log_path = HOLDOUT_LOG if log_path is None else log_path
    if end > HO_END and not live_forward:
        raise HoldoutLocked(f"sessions after {HO_END.date()} are live-forward only and are never used to fit or "
                            f"select (asked for {end.date()}); pass live_forward=True only to track frozen finalists")
    if end <= DEV_END:
        return {"window": window_of(end), "end": str(end.date())}
    sha, names = _finalists(finalists_path)
    rec = {"window": "LIVE" if end > HO_END else "HOLDOUT",
           "start": None if start is None else str(pd.Timestamp(start).date()), "end": str(end.date()),
           "purpose": purpose, "finalists_sha256": sha, "finalists": names, "caller": _caller(),
           "utc": pd.Timestamp.now(tz="UTC").isoformat()}
    d = os.path.dirname(log_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(log_path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def holdout_unlocked(finalists_path: str | None = None) -> bool:
    """True when the finalists file exists and lists at least one finalist (no read is logged)."""
    try:
        _finalists(FINALISTS_PATH if finalists_path is None else finalists_path)
        return True
    except HoldoutLocked:
        return False


def window_allowed(end, *, live_forward: bool = False, finalists_path: str | None = None) -> str:
    """Non-logging check for code that works on data already loaded (the backtest engine): returns the window of
    `end` and raises HoldoutLocked where check_window would refuse the read. It never writes the holdout log, so a
    holdout read is counted once, by the loader."""
    w = window_of(end)
    if w == "LIVE" and not live_forward:
        raise HoldoutLocked(f"{pd.Timestamp(end).date()} is after {HO_END.date()}: live-forward only")
    if w in ("HOLDOUT", "LIVE") and not holdout_unlocked(finalists_path):
        raise HoldoutLocked(f"{pd.Timestamp(end).date()} is past DEV_END and the finalists are not frozen")
    return w
