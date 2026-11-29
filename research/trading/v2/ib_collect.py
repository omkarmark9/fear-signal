"""Extract IB's raw insider records from the session transcripts (research/trading/v2/PLAN_insider.md).

The records were fetched with QuiverQuant's ``get_insider_trading`` tool, one call per name
with the declared arguments. This script reads the tool results straight from the JSONL
transcripts of the sessions that made the calls, so no record is ever retyped. It then:
- checks every name of the universe was fetched with exactly the declared arguments,
  page by page (a page of 500 needs the next page);
- requires retried calls for the same page to agree;
- writes data/raw/insider_purchases.jsonl (one vendor record per line, as returned) and a
  manifest of the calls;
- writes config/trading_ib_inputs.json, which locks the file's SHA-256, the per-name record
  counts and the request.

Usage: python research/trading/v2/ib_collect.py TRANSCRIPT.jsonl [TRANSCRIPT.jsonl ...]
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from fearsignal import universe
from fearsignal.trading import protocol

TOOL = "mcp__Quiver__get_insider_trading"
REQUEST = {"transaction_code": "P", "date_from": "2023-11-01", "date_to": "2026-11-27", "limit": 500,
           "sort_by": "transaction_date", "sort_order": "asc"}
PAGE = 500
SAVED = re.compile(r"Output has been saved to (\S+?\.txt)")
RAW = protocol.RAW / "insider_purchases.jsonl"
MANIFEST = protocol.RAW / "insider_purchases_manifest.json"
LOCK = protocol.ROOT / "config" / "trading_ib_inputs.json"


def _calls(path: Path) -> list[dict]:
    """Every call of TOOL in one transcript: its input, its result parts, whether it failed, its time."""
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
                    uses[b["id"]] = {"input": b.get("input") or {}, "asked_utc": rec.get("timestamp")}
                elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                    u = uses[b["tool_use_id"]]
                    c = b.get("content")
                    saved = None
                    if isinstance(c, list):
                        parts = [p.get("text", "") for p in c if isinstance(p, dict)]
                    else:
                        parts = [str(c or "")]
                        m = SAVED.search(parts[0])
                        if m:                    # too large to show inline: the harness saved it, verbatim
                            saved = Path(m.group(1))
                            if not saved.exists():
                                raise SystemExit(f"{u['input'].get('ticker')}: the saved result {saved} is missing")
                            doc = json.loads(saved.read_text())
                            parts = [p.get("text", "") for p in doc if isinstance(p, dict)]
                    out.append({"id": b["tool_use_id"], "input": u["input"], "asked_utc": u["asked_utc"],
                                "answered_utc": rec.get("timestamp"), "is_error": bool(b.get("is_error")),
                                "parts": parts, "transcript": str(path),
                                "saved_file": str(saved) if saved else None,
                                "saved_sha256": hashlib.sha256(saved.read_bytes()).hexdigest() if saved else None})
    return out


def _records(parts: list[str]) -> tuple[list[dict], list[str]]:
    """The vendor records of one result (one JSON object per part), and any non-record text."""
    recs, notes = [], []
    for t in parts:
        s = t.strip()
        if not s:
            continue
        dec, i = json.JSONDecoder(), 0
        objs = []
        try:
            while i < len(s):
                o, j = dec.raw_decode(s, i)
                objs.append(o)
                i = j
                while i < len(s) and s[i].isspace():
                    i += 1
        except json.JSONDecodeError:
            notes.append(s[:300])
            continue
        for o in objs:
            if isinstance(o, dict) and "ticker" in o:
                recs.append(o)
            elif isinstance(o, dict) and isinstance(o.get("results"), list):     # the vendor's wrapper
                if "count" in o and int(o["count"]) != len(o["results"]):
                    raise SystemExit(f"a result says count {o['count']} but holds {len(o['results'])} records")
                recs.extend(o["results"])
                if o.get("message"):
                    notes.append(str(o["message"])[:300])
            elif isinstance(o, list):
                recs.extend(o)
            else:
                notes.append(json.dumps(o)[:300])
    bad = [r for r in recs if not (isinstance(r, dict) and "ticker" in r)]
    if bad:
        raise SystemExit(f"a result holds something other than records: {str(bad[0])[:200]}")
    return recs, notes


def collect(transcripts: list[Path]) -> dict:
    calls = [c for p in transcripts for c in _calls(p)]
    names = universe.tickers()
    pages: dict[tuple[str, int], list[dict]] = {}
    bad = []
    for c in calls:
        inp = dict(c["input"])
        tk, off = inp.pop("ticker", None), int(inp.pop("offset", 0) or 0)
        if inp != REQUEST:
            bad.append({"id": c["id"], "ticker": tk, "input": c["input"]})
            continue
        if c["is_error"]:
            continue
        recs, notes = _records(c["parts"])
        pages.setdefault((tk, off), []).append({"id": c["id"], "records": recs, "notes": notes,
                                                "asked_utc": c["asked_utc"], "answered_utc": c["answered_utc"],
                                                "transcript": c["transcript"], "saved_file": c["saved_file"],
                                                "saved_sha256": c["saved_sha256"]})
    if bad:
        raise SystemExit(f"calls with other arguments than declared (not used; fetch again): {bad[:5]}")
    rows, manifest, missing = [], {}, []
    for tk in names:
        off, got, used = 0, [], []
        while True:
            tries = pages.get((tk, off))
            if not tries:
                missing.append((tk, off))
                break
            first = json.dumps(tries[0]["records"], sort_keys=True)
            if any(json.dumps(t["records"], sort_keys=True) != first for t in tries[1:]):
                raise SystemExit(f"{tk} offset {off}: retried calls returned different records")
            recs = tries[0]["records"]
            for r in recs:
                if str(r.get("ticker", "")).upper() != tk:
                    raise SystemExit(f"{tk} offset {off}: a record for {r.get('ticker')}")
            got.extend(recs)
            used.append({"offset": off, "records": len(recs), "calls": [t["id"] for t in tries],
                         "answered_utc": tries[0]["answered_utc"], "notes": tries[0]["notes"][:3],
                         "saved_files": [{"path": t["saved_file"], "sha256": t["saved_sha256"]}
                                         for t in tries if t["saved_file"]]})
            if len(recs) < PAGE:
                break
            off += PAGE
        manifest[tk] = {"records": len(got), "pages": used}
        rows.extend(got)
    if missing:
        raise SystemExit(f"names or pages never fetched successfully: {missing[:10]} ({len(missing)} in all)")
    RAW.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    RAW.write_text(text)
    answered = sorted(p["answered_utc"] for m in manifest.values() for p in m["pages"] if p["answered_utc"])
    meta = {"tool": TOOL, "request": REQUEST, "names": len(names),
            "fetched_utc": {"first": answered[0] if answered else None, "last": answered[-1] if answered else None},
            "transcripts": {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in transcripts},
            "by_name": manifest}
    protocol.write_json(MANIFEST, meta)
    lock = {"insider_purchases.jsonl": {"sha256": hashlib.sha256(text.encode()).hexdigest(), "records": len(rows),
                                        "by_name": {k: v["records"] for k, v in manifest.items()}},
            "request": {"tool": TOOL, **REQUEST, "per": "name", "page": PAGE},
            "fetched_utc": meta["fetched_utc"],
            "note": "raw vendor records, git-ignored; extracted from the tool results, never retyped"}
    protocol.write_json(LOCK, lock)
    return lock


if __name__ == "__main__":
    out = collect([Path(a) for a in sys.argv[1:]])
    print(json.dumps({"records": out["insider_purchases.jsonl"]["records"],
                      "sha256": out["insider_purchases.jsonl"]["sha256"],
                      "names_with_records": sum(1 for v in out["insider_purchases.jsonl"]["by_name"].values() if v),
                      "fetched_utc": out["fetched_utc"]}, indent=1))
