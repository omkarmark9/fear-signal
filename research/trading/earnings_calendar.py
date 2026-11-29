"""The declared method for the read-time earnings calendar (research/trading/PROSPECTIVE.md, R-v2).

v2 built data/raw/earnings_calendar.json the same way, for 2023-11..2026-11.

1. **Fetch.** Only an agent with the Robinhood connector can fetch. For every month from
   2026-08 through 2028-07, it calls ``get_earnings_calendar`` with:
   - ``symbols``: the 134 universe tickers (src/fearsignal/universe.py), in one or more
     batches;
   - ``start_date``: the month's first day;
   - ``days``: the month's length.

   Each call's input, the UTC time its result came back, and its full result are saved as
   one JSON file, {"input": {...}, "fetched_utc": "YYYY-MM-DDTHH:MM:SSZ", "payload": {...}},
   in data/raw/earnings_prospective_windows/. The time is the agent's record of the call (a
   file's modification time is not: a restore or a copy resets it).
2. **Merge** with ``merge()`` below:
   - only calls for the declared monthly windows count, and a call whose result has no data
     is a failed call;
   - a declared-window call without a valid ``fetched_utc``, or two successful calls of one
     window that requested a common symbol at the same time, stop the merge: nothing is
     written;
   - every month must be covered by successful calls whose symbol sets together hold all
     134 tickers, otherwise nothing is written;
   - within a month, each symbol's rows come only from the newest successful call (by
     ``fetched_utc``) that requested it, so an older or trial fetch is superseded entirely (a
     report date that moved is not kept twice);
   - rows are taken in month order, keeping the first of each (symbol, report date), and
     conflicting duplicates are listed;
   - ``fetched_utc`` is the EARLIEST of the calls actually used, so "fetched after the
     sample's end" (prospective.calendar_covers) holds for every window;
   - the output is data/raw/earnings_calendar_prospective.json, with
     {fetched_utc, source, windows, calls_used, rows}; calls_used lists each file used, its
     fetched_utc and its SHA-256.
3. **The read** checks the file's data as well as its windows
   (prospective.calendar_covers) and records its SHA-256.

    .venv/bin/python research/trading/earnings_calendar.py merge
"""

from __future__ import annotations

import calendar as cal
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "earnings_prospective_windows"
OUT = ROOT / "data" / "raw" / "earnings_calendar_prospective.json"
FIRST, LAST = (2026, 8), (2028, 7)


def expected_windows(first=FIRST, last=LAST) -> list[tuple[str, int]]:
    out, (y, m) = [], first
    while (y, m) <= last:
        out.append((f"{y}-{m:02d}-01", cal.monthrange(y, m)[1]))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def merge(raw_dir: Path = RAW_DIR, out: Path = OUT, symbols: list[str] | None = None, write: bool = True) -> dict:
    sys.path.insert(0, str(ROOT / "src"))
    from fearsignal import universe
    symbols = symbols or universe.tickers()
    exp = expected_windows()
    calls, failed, untimed = [], [], []
    for f in sorted(Path(raw_dir).glob("*.json")):
        raw_bytes = f.read_bytes()
        doc = json.loads(raw_bytes)
        inp, pay = doc.get("input") or {}, doc.get("payload") or {}
        if (inp.get("start_date"), inp.get("days")) not in exp:
            continue                                   # not one of the declared windows
        t = doc.get("fetched_utc")
        if not (isinstance(t, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", t)):
            untimed.append(f.name)
            continue
        if not isinstance(pay.get("data"), dict):
            failed.append(f.name)                      # an error, or a result with no data
            continue
        calls.append({"start": inp.get("start_date"), "days": inp.get("days"), "symbols": inp.get("symbols") or [],
                      "results": pay["data"].get("results") or [], "file": f.name, "fetched": t,
                      "sha256": hashlib.sha256(raw_bytes).hexdigest()})
    ties = sorted({(a["file"], b["file"]) for a in calls for b in calls
                   if a["file"] < b["file"] and (a["start"], a["days"]) == (b["start"], b["days"])
                   and a["fetched"] == b["fetched"] and set(a["symbols"]) & set(b["symbols"])})
    if untimed or ties:
        return {"calls": len(calls), "failed_calls": failed, "untimed_calls": untimed, "tied_calls": ties,
                "written": False}
    calls.sort(key=lambda c: c["fetched"], reverse=True)   # within a window, the newest fetch first
    missing = []
    for st, days in exp:
        covered = set()
        for c in calls:
            if c["start"] == st and c["days"] == days:
                covered |= set(c["symbols"])
        if not set(symbols) <= covered:
            missing.append((st, sorted(set(symbols) - covered)[:10]))
    # per window and symbol, only the newest successful call that requested the symbol counts:
    # an older or trial fetch is superseded, its rows included
    rows, seen, conflicts, used = [], {}, [], []
    for st, days in exp:
        lo = dt.date.fromisoformat(st)
        hi = lo + dt.timedelta(days=days - 1)
        owner = {}
        for c in (c for c in calls if c["start"] == st and c["days"] == days):     # newest first
            for sym in c["symbols"]:
                owner.setdefault(sym, c["file"])
        for c in (c for c in calls if c["start"] == st and c["days"] == days):
            mine = {sym for sym, f in owner.items() if f == c["file"]}
            if not mine:
                continue
            used.append(c)
            for r in c["results"]:
                if not lo <= dt.date.fromisoformat(r["report"]["date"]) <= hi or r["symbol"] not in mine:
                    continue
                key = (r["symbol"], r["report"]["date"])
                if key in seen:
                    if r != seen[key]:
                        conflicts.append({"key": key, "kept": seen[key], "dropped": r})
                    continue
                seen[key] = r
                rows.append(r)
    report = {"calls": len(calls), "failed_calls": failed, "windows_expected": len(exp), "missing": missing,
              "rows": len(rows), "conflicting_duplicates": conflicts}
    if missing:
        report["written"] = False
        return report
    if write:
        doc = {"fetched_utc": min(c["fetched"] for c in used),
               "source": "robinhood get_earnings_calendar, monthly windows",
               "windows": [st for st, _ in exp],
               "calls_used": [{"file": c["file"], "fetched_utc": c["fetched"], "sha256": c["sha256"]} for c in used],
               "rows": rows}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.replace(out)
    report["written"] = bool(write)
    return report


if __name__ == "__main__":
    print(json.dumps(merge(write=len(sys.argv) > 1 and sys.argv[1] == "merge"), indent=1, default=str))
