"""Point-in-time earnings calendar for the live layers (docs/LAYERS.md).

The stored calendar (data/raw/earnings_calendar.json) was fetched on 2026-11-28, after the fact,
and config/trading_v2_inputs.json pins it, so the live layers never use it for flags. They use
snapshots instead:
- After each close, and before that close's forecast is written, the agent calls the Robinhood
  connector's ``get_earnings_calendar`` with the 134 universe names, start_date = the session
  just closed, and days = 14.
- ``collect`` reads the call's input and result straight from the session transcript, so nothing
  is retyped. Each call becomes one file in data/raw/earnings_pit/ (git-ignored, like all vendor
  data) with a line in MANIFEST.jsonl that records its SHA-256. A snapshot is never overwritten,
  and a forecast is never rescored with a later one.
- A forecast uses the newest snapshot fetched on its origin session's date (New York) or later,
  and before the forecast is written, whose window covers the origin through the fifth session
  after it. Its layers file records the snapshot's name, time and SHA-256. Without such a
  snapshot the earnings layers are not computed for that forecast (never E = 0).

Usage: python research/live/earnings_pit.py collect TRANSCRIPT.jsonl [...]
       python research/live/earnings_pit.py list
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from fearsignal import universe
from fearsignal.trading import calendar

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "raw" / "earnings_pit"
MANIFEST = DIR / "MANIFEST.jsonl"
STORED = ROOT / "data" / "raw" / "earnings_calendar.json"
TOOL = "mcp__Robinhood__get_earnings_calendar"
SAVED = re.compile(r"Output has been saved to (\S+?\.txt)")
AHEAD = 5                                     # sessions after the origin a snapshot must cover


def _results(content) -> tuple[dict | None, str | None]:
    """The connector's JSON payload from a tool_result's content, or (None, reason)."""
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    else:
        text = str(content or "")
        m = SAVED.search(text)
        if m:                     # too large to show inline: the harness saved it verbatim
            path = Path(m.group(1))
            if not path.exists():
                return None, f"saved result {path} is missing"
            doc = json.loads(path.read_text())
            if isinstance(doc, dict):          # the payload itself
                text = json.dumps(doc)
            else:                              # a list of content parts
                text = "".join(p.get("text", "") for p in doc if isinstance(p, dict))
    try:
        pay = json.loads(text)
    except json.JSONDecodeError:
        return None, "result is not JSON"
    if not isinstance(pay, dict) or not isinstance((pay.get("data") or {}).get("results"), list):
        return None, "result has no data.results"
    return pay, None


def _calls(path: Path) -> list[dict]:
    uses, out = {}, []
    with open(path) as fh:
        for line in fh:
            if TOOL not in line and "tool_result" not in line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = (rec.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use" and b.get("name") == TOOL:
                    uses[b["id"]] = b.get("input") or {}
                elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                    pay, why = (None, "error") if b.get("is_error") else _results(b.get("content"))
                    out.append({"id": b["tool_use_id"], "input": uses[b["tool_use_id"]],
                                "fetched_utc": rec.get("timestamp"), "payload": pay, "failed": why})
    return out


def manifest() -> list[dict]:
    if not MANIFEST.exists():
        return []
    return [json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]


def collect(transcripts: list[Path]) -> list[dict]:
    """Save every successful universe-wide calendar call not saved yet. Returns the new entries."""
    DIR.mkdir(parents=True, exist_ok=True)
    have = {m["tool_use_id"] for m in manifest()}
    names = set(universe.tickers())
    new = []
    for c in sorted((c for p in transcripts for c in _calls(Path(p))), key=lambda c: c["fetched_utc"] or ""):
        if c["id"] in have or c["payload"] is None:
            continue
        if set(c["input"].get("symbols") or []) != names:
            continue                                   # only universe-wide snapshots count
        t = pd.Timestamp(c["fetched_utc"]).tz_convert("UTC")
        name = f"{t.strftime('%Y%m%dT%H%M%SZ')}_{c['id'][-8:]}.json"
        doc = {"input": c["input"], "fetched_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "tool_use_id": c["id"],
               "payload": c["payload"]}
        raw = (json.dumps(doc, indent=1) + "\n").encode()
        path = DIR / name
        if path.exists():
            raise SystemExit(f"{path} exists; snapshots are never overwritten")
        path.write_bytes(raw)
        ent = {"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "fetched_utc": doc["fetched_utc"],
               "tool_use_id": c["id"], "start_date": c["input"].get("start_date"), "days": c["input"].get("days"),
               "rows": len(c["payload"]["data"]["results"])}
        with open(MANIFEST, "a") as fh:
            fh.write(json.dumps(ent) + "\n")
        have.add(c["id"])
        new.append(ent)
    return new


def _window(ent: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(ent["start_date"])
    d = int(ent["days"])
    return (s, s + pd.Timedelta(days=d - 1)) if d > 0 else (s + pd.Timedelta(days=d + 1), s)


def sessions_after(origin: pd.Timestamp, k: int) -> pd.DatetimeIndex:
    return calendar.sessions(pd.DatetimeIndex([pd.Timestamp(origin)]), n_future=k)[1:]


def snapshot_for(origin, written_utc) -> dict | None:
    """The newest snapshot usable for a forecast from ``origin``'s close written at ``written_utc``."""
    origin = pd.Timestamp(origin)
    start = pd.Timestamp(origin.date()).tz_localize("America/New_York").tz_convert("UTC")
    stop = pd.Timestamp(written_utc)
    stop = stop.tz_localize("UTC") if stop.tzinfo is None else stop.tz_convert("UTC")
    need_to = sessions_after(origin, AHEAD)[-1]
    best = None
    for ent in manifest():
        t = pd.Timestamp(ent["fetched_utc"])
        lo, hi = _window(ent)
        if not (start <= t <= stop and lo <= origin and hi >= need_to):
            continue
        if best is None or t > pd.Timestamp(best["fetched_utc"]):
            best = ent
    if best is None:
        return None
    raw = (DIR / best["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != best["sha256"]:
        raise SystemExit(f"{best['file']} does not match its manifest SHA-256")
    return {**best, "rows_data": json.loads(raw)["payload"]["data"]["results"]}


def habitual_timing() -> dict[str, str]:
    """Each name's usual report timing in the stored calendar (fills a missing am/pm label)."""
    rows = json.loads(STORED.read_text())["rows"]
    c: dict[str, Counter] = {}
    for r in rows:
        tm = r["report"].get("timing")
        if tm in ("am", "pm"):
            c.setdefault(r["symbol"], Counter())[tm] += 1
    out = {}
    for s, cnt in c.items():
        (a, na), *rest = cnt.most_common()
        if not rest or na > rest[0][1]:
            out[s] = a
    return out


def reaction_session(d: pd.Timestamp, timing: str | None, sess: pd.DatetimeIndex) -> pd.Timestamp | None:
    """trading/explore.py's rule on a session list: the first session on or after the report date,
    or the next one for a 'pm' report made on a session."""
    i = int(np.searchsorted(sess, d))
    if i >= len(sess):
        return None
    if timing == "pm" and sess[i] == d:
        i += 1
    return sess[i] if i < len(sess) else None


def flags(rows: list[dict], origin, horizon: int = AHEAD) -> dict:
    """Earnings flags for the sessions after ``origin``, from one snapshot's rows.

    Returns {"sessions": [...], "verified": {ticker: [reaction sessions]},
             "uncertain": {ticker: [...]}, "timing_filled": {ticker: timing}}.
    A verified row flags its reaction session. An unverified row makes its name uncertain on the
    sessions within one of its reaction session (the date is tentative)."""
    origin = pd.Timestamp(origin)
    ahead = sessions_after(origin, horizon + 2)
    sess = pd.DatetimeIndex([origin]).append(ahead)
    habit = habitual_timing()
    names = set(universe.tickers())
    ver: dict[str, set] = {}
    unc: dict[str, set] = {}
    filled = {}
    for r in rows:
        tk = r.get("symbol")
        if tk not in names:
            continue
        d = pd.Timestamp(r["report"]["date"])
        tm = r["report"].get("timing")
        if tm not in ("am", "pm"):
            tm = habit.get(tk)
            filled[tk] = tm or "unknown (report date)"
        rs = reaction_session(d, tm, sess)
        if rs is None or rs <= origin:
            continue
        if r["report"].get("verified"):
            ver.setdefault(tk, set()).add(rs)
        else:
            k = sess.get_loc(rs)
            unc.setdefault(tk, set()).update(sess[max(k - 1, 1):k + 2])
    keep = ahead[:horizon]
    fmt = lambda m: {k: sorted(str(x.date()) for x in v if x in keep) for k, v in m.items()
                     if any(x in keep for x in v)}
    return {"sessions": [str(x.date()) for x in keep], "verified": fmt(ver), "uncertain": fmt(unc),
            "timing_filled": filled}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "collect":
        print(json.dumps(collect([Path(a) for a in sys.argv[2:]]), indent=1))
    elif len(sys.argv) >= 2 and sys.argv[1] == "list":
        print(json.dumps(manifest(), indent=1))
    else:
        raise SystemExit(__doc__)
