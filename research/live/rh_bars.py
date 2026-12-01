"""Save the Robinhood connector's daily bars from the session transcript (no retyping).

`fearsignal live --source robinhood` and the guarded live path (research/live/guard.py) read
data/raw/robinhood/*.json (data.robinhood_long). Only the agent can call the connector. Each call
of ``get_equity_historicals`` with interval "day" and adjustment_type "all" is written verbatim as
{"data": ..., "guide": ..., "input": ..., "fetched_utc": ...} to
data/raw/robinhood/bars_batch<k>_<start>_<end>.json, where k is the batch (the universe's first
75 names, then the other 59) and <end> is the day before end_time (the last bar it can hold).
Only the two standard batches from the fixed start 2026-11-13 count: data.robinhood_long lets the
last file by name win, so every window must share the start for the newest to sort last. A file
is never overwritten. Interpolated (gap-fill) bars are kept in the file and dropped by
data.robinhood_long.

Usage: python research/live/rh_bars.py TRANSCRIPT.jsonl [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from earnings_pit import _results  # noqa: E402  (same result parsing: list content or a saved file)
from fearsignal import universe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "data" / "raw" / "robinhood"
TOOL = "mcp__Robinhood__get_equity_historicals"
START = "2026-11-13"      # every live window starts here, so a later window always sorts last by name
_U = universe.tickers()
BATCHES = [_U[:75], _U[75:]]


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
                elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses and not b.get("is_error"):
                    pay, why = _results(b.get("content"))
                    if pay is not None:
                        out.append({"id": b["tool_use_id"], "input": uses[b["tool_use_id"]],
                                    "fetched_utc": rec.get("timestamp"), "payload": pay})
    return out


def save(transcripts: list[Path]) -> dict:
    """Write each window's newest successful call to a new file. An existing file is never
    overwritten: if the newest call differs from it, that is reported and the file is kept."""
    DIR.mkdir(parents=True, exist_ok=True)
    order = {t: i for i, t in enumerate(universe.tickers())}
    newest: dict[str, dict] = {}
    for c in sorted((c for p in transcripts for c in _calls(Path(p))), key=lambda c: c["fetched_utc"] or ""):
        inp = c["input"]
        if inp.get("interval") != "day" or inp.get("adjustment_type") != "all" or not inp.get("end_time"):
            continue
        syms = inp.get("symbols") or []
        if syms not in BATCHES or inp["start_time"][:10] != START:
            continue                      # only the two standard batches from the fixed start
        got = {r.get("symbol") for r in c["payload"]["data"]["results"]}
        if got != set(syms):
            raise SystemExit(f"call {c['id']}: results for {sorted(got ^ set(syms))[:5]} differ from the request")
        k = 1 + min(order[s] for s in syms) // 75
        start = pd.Timestamp(inp["start_time"][:10])
        end = pd.Timestamp(inp["end_time"][:10]) - pd.Timedelta(days=1)
        newest[f"bars_batch{k}_{start:%Y%m%d}_{end:%Y%m%d}.json"] = c
    out = {"written": [], "kept_existing_identical": [], "kept_existing_different": []}
    for name, c in sorted(newest.items()):
        doc = {"data": c["payload"]["data"], "guide": c["payload"].get("guide"), "input": c["input"],
               "fetched_utc": c["fetched_utc"], "tool_use_id": c["id"]}
        path = DIR / name
        if path.exists():
            same = json.loads(path.read_text()).get("data") == doc["data"]
            out["kept_existing_identical" if same else "kept_existing_different"].append(name)
            continue
        path.write_text(json.dumps(doc) + "\n")
        out["written"].append(name)
    return out


if __name__ == "__main__":
    print(json.dumps(save([Path(a) for a in sys.argv[1:]]), indent=1))
