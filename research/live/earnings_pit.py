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
- Only calls of the declared shape are saved: exactly the keys symbols (all 134 names), start_date
  (a date string) and days (a non-zero integer). A universe-wide call of any other shape (end_date,
  a filter, a missing start_date or days), or one that failed, is skipped with a message on stderr.
- A forecast uses the newest snapshot fetched on its origin session's date (New York) or later,
  before its layers file is written AND before its target session opens (09:30 New York), whose
  window covers the origin through the fifth session after it. Its layers file records the
  snapshot's name, time and SHA-256, and lists any newer snapshot it could not use, with the reason.
  Without such a snapshot the earnings layers are not computed for that forecast (never E = 0). A
  malformed manifest line or entry is skipped and reported, never fatal.
- ``collect`` warns when a saved call's window cannot cover its start date's next five sessions.
- Sessions are live sessions: NYSE's schedule minus the closures declared in
  config/live_closures.json (livecal.py).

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import livecal  # noqa: E402
from fearsignal import universe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "raw" / "earnings_pit"
MANIFEST = DIR / "MANIFEST.jsonl"
STORED = ROOT / "data" / "raw" / "earnings_calendar.json"
TOOL = "mcp__Robinhood__get_earnings_calendar"
SAVED = re.compile(r"Output has been saved to (\S+?\.txt)")
AHEAD = 5                                     # sessions after the origin a snapshot must cover
SHAPE = {"symbols", "start_date", "days"}     # the declared call (docs/LAYERS.md, daily routine)


def _results(content) -> tuple[dict | None, str | None]:
    """The connector's JSON payload from a tool_result's content, or (None, reason).

    The content is a string or a list of text parts. When the result was too large to show, the
    text is a notice naming the file the harness saved it to; that file holds the payload itself
    (a dict) or a list of text parts."""
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    else:
        text = str(content or "")
    try:
        pay = json.loads(text)
    except json.JSONDecodeError:
        m = SAVED.search(text)
        if not m:
            return None, "result is not JSON"
        path = Path(m.group(1))
        if not path.exists():
            return None, f"saved result {path} is missing"
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError:
            return None, f"saved result {path} is not JSON"
        if isinstance(doc, list):              # a list of content parts
            try:
                doc = json.loads("".join(p.get("text", "") for p in doc if isinstance(p, dict)))
            except json.JSONDecodeError:
                return None, f"saved result {path} holds parts that are not JSON"
        pay = doc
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
    """The manifest's entries; a line that is not a JSON object is skipped and reported on stderr."""
    if not MANIFEST.exists():
        return []
    out, bad = [], []
    for k, x in enumerate(MANIFEST.read_text().splitlines(), 1):
        if not x.strip():
            continue
        try:
            e = json.loads(x)
        except ValueError:
            e = None
        if isinstance(e, dict):
            out.append(e)
        else:
            bad.append(k)
    if bad:
        print(f"skipped manifest lines that are not JSON objects: {bad}", file=sys.stderr)
    return out


def shape_ok(inp: dict) -> str | None:
    """None if a call has the declared shape, else why not."""
    extra = set(inp) - SHAPE
    if extra:
        return f"keys {sorted(extra)} are not part of the declared call"
    if not isinstance(inp.get("start_date"), str):
        return "no start_date"
    d = inp.get("days")
    if isinstance(d, bool) or not isinstance(d, int) or d == 0:
        return "days is not a non-zero integer"
    try:
        pd.Timestamp(inp["start_date"])
    except (ValueError, TypeError):
        return "start_date is not a date"
    return None


def collect(transcripts: list[Path]) -> list[dict]:
    """Save every successful universe-wide calendar call of the declared shape not saved yet.
    Returns the new entries; a universe-wide call that failed or has another shape is reported on
    stderr and skipped."""
    DIR.mkdir(parents=True, exist_ok=True)
    have = {m.get("tool_use_id") for m in manifest()}
    names = set(universe.tickers())
    new = []
    for c in sorted((c for p in transcripts for c in _calls(Path(p))), key=lambda c: c["fetched_utc"] or ""):
        if c["id"] in have or set(c["input"].get("symbols") or []) != names:
            continue                                   # saved already, or not universe-wide
        if c["payload"] is None:
            print(f"skipped universe-wide call {c['id']}: it failed ({c['failed']})", file=sys.stderr)
            continue
        why = shape_ok(c["input"])
        if why:
            print(f"skipped universe-wide call {c['id']}: {why}", file=sys.stderr)
            continue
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
        lo, hi = _window(ent)
        need = sessions_after(lo, AHEAD)[-1]
        if hi < need:
            print(f"warning: {name} covers {lo.date()}..{hi.date()}, which does not reach the fifth session after "
                  f"its start ({need.date()}); it cannot serve a forecast from that start (the declared call is "
                  f"start_date = the session just closed, days = 14)", file=sys.stderr)
    return new


def _window(ent: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    s = pd.Timestamp(ent["start_date"])
    d = ent["days"]
    if isinstance(d, bool) or not isinstance(d, int) or d == 0 or pd.isna(s):
        raise ValueError(f"malformed window: start_date {ent.get('start_date')!r}, days {d!r}")
    return (s, s + pd.Timedelta(days=d - 1)) if d > 0 else (s + pd.Timedelta(days=d + 1), s)


def sessions_after(origin: pd.Timestamp, k: int) -> pd.DatetimeIndex:
    return livecal.sessions_after(origin, k)


def snapshot_for(origin, written_utc, target=None, report: dict | None = None) -> dict | None:
    """The newest snapshot usable for a forecast from ``origin``'s close written at ``written_utc``
    for ``target``: fetched on the origin's New York date or later, at or before ``written_utc``, and
    before the target session opens (when ``target`` is given). Malformed entries are skipped.
    ``report`` (a dict) receives "rejected": each snapshot fetched on the origin's date or later that
    is newer than the one chosen but could not be used, with the reason (also printed on stderr)."""
    origin = pd.Timestamp(origin)
    start = pd.Timestamp(origin.date()).tz_localize("America/New_York").tz_convert("UTC")
    stop = livecal.utc(written_utc)
    opens = livecal.open_utc(target) if target is not None else None
    need_to = sessions_after(origin, AHEAD)[-1]
    best, skipped, rejected = None, [], []
    for ent in manifest():
        try:
            t = livecal.utc(ent["fetched_utc"])
            lo, hi = _window(ent)
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            skipped.append(f"{ent.get('file') if isinstance(ent, dict) else ent}: {e}")
            continue
        if t < start:
            continue
        why = ("fetched after the layers file was written" if t > stop
               else "fetched at or after the target's open" if opens is not None and t >= opens
               else f"its window {lo.date()}..{hi.date()} does not cover {origin.date()}..{need_to.date()}"
               if not (lo <= origin and hi >= need_to) else None)
        if why:
            rejected.append({"file": ent.get("file"), "fetched_utc": ent.get("fetched_utc"), "why": why})
            continue
        if best is None or t > livecal.utc(best["fetched_utc"]):
            best = ent
    if skipped:
        print(f"skipped malformed manifest entries: {skipped}", file=sys.stderr)
    newer = [r for r in rejected if best is None or livecal.utc(r["fetched_utc"]) > livecal.utc(best["fetched_utc"])]
    if newer:
        print(f"snapshots not used: {newer}", file=sys.stderr)
    if report is not None:
        report["rejected"] = newer
    if best is None:
        return None
    raw = (DIR / best["file"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != best["sha256"]:
        raise SystemExit(f"{best['file']} does not match its manifest SHA-256")
    doc = json.loads(raw)
    if (doc.get("fetched_utc") != best["fetched_utc"] or doc["input"].get("start_date") != best["start_date"]
            or doc["input"].get("days") != best["days"]):
        raise SystemExit(f"{best['file']}: the manifest entry does not match the file's own input and fetch time")
    return {**best, "rows_data": doc["payload"]["data"]["results"]}


def stored_sha256() -> str | None:
    """SHA-256 of the stored calendar habitual_timing reads (recorded in every layers file)."""
    return hashlib.sha256(STORED.read_bytes()).hexdigest() if STORED.exists() else None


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
             "uncertain": {ticker: [...]}, "timing_filled": {ticker: timing}, "rows_skipped": [...]}.
    - A verified row flags its reaction session (when it is after the origin).
    - An unverified row makes its name uncertain on the sessions within one session of its reaction
      session, including a tentative reaction on the origin itself (then the next session is
      uncertain). As in trading/explore.py, an unverified row is dropped when the same symbol, fiscal
      year and quarter has a verified row (the tentative date is stale).
    - A row without a report date is skipped and listed."""
    origin = pd.Timestamp(origin)
    ahead = sessions_after(origin, horizon + 2)
    past = livecal.sessions_between(origin - pd.Timedelta(days=20), origin - pd.Timedelta(days=1))
    sess = past.append(pd.DatetimeIndex([origin])).append(ahead)
    habit = habitual_timing()
    names = set(universe.tickers())
    rep = lambda r: r.get("report") if isinstance(r.get("report"), dict) else {}
    key = lambda r: (r.get("symbol"), r.get("year"), r.get("quarter"))
    verified_q = {key(r) for r in rows if rep(r).get("verified")}
    ver: dict[str, set] = {}
    unc: dict[str, set] = {}
    filled, skipped = {}, []
    for r in rows:
        tk = r.get("symbol")
        if tk not in names:
            continue
        rp = rep(r)
        if not rp.get("date"):
            skipped.append(tk)
            continue
        if not rp.get("verified") and key(r) in verified_q:
            continue                                   # a stale tentative date of a verified quarter
        d = pd.Timestamp(rp["date"])
        tm = rp.get("timing")
        if tm not in ("am", "pm"):
            tm = habit.get(tk)
            filled[tk] = tm or "unknown (report date)"
        rs = reaction_session(d, tm, sess)
        if rs is None:
            continue
        if rp.get("verified"):
            if rs > origin:
                ver.setdefault(tk, set()).add(rs)
        elif rs >= origin:
            k = sess.get_loc(rs)
            unc.setdefault(tk, set()).update(x for x in sess[max(k - 1, 0):k + 2] if x > origin)
    keep = ahead[:horizon]
    fmt = lambda m: {k: sorted(str(x.date()) for x in v if x in keep) for k, v in m.items()
                     if any(x in keep for x in v)}
    return {"sessions": [str(x.date()) for x in keep], "verified": fmt(ver), "uncertain": fmt(unc),
            "timing_filled": filled, "rows_skipped": skipped}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "collect":
        print(json.dumps(collect([Path(a) for a in sys.argv[2:]]), indent=1))
    elif len(sys.argv) >= 2 and sys.argv[1] == "list":
        print(json.dumps(manifest(), indent=1))
    else:
        raise SystemExit(__doc__)
