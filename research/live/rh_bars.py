"""Save the Robinhood connector's daily bars from the session transcript (no retyping).

`fearsignal live --source robinhood` and the guarded live path (research/live/guard.py) read
data/raw/robinhood/*.json (data.robinhood_long). Only the agent can call the connector. Each call
of ``get_equity_historicals`` with interval "day" and adjustment_type "all" is written verbatim as
{"data": ..., "guide": ..., "input": ..., "fetched_utc": ...} to
data/raw/robinhood/bars_batch<k>_<start>_<end>.json, where k is the batch (the universe's first
75 names, then the other 59) and <end> is the day before end_time (the last bar it can hold).
Only the two standard batches from the fixed start 2026-11-13 count: data.robinhood_long lets the
last file by name win, so every window must share the start for the newest to sort last. The
symbols must be the universe's first 75 names, or its other 59, in the universe's order
(universe.tickers()[:75], [75:]). Any other call of the tool, and any call that failed or whose
result cannot be read, is listed under "skipped" with the reason. A file is never overwritten: when a
window's newest call is newer than the window's latest file and either differs from it or covers a
later date (its fetch date is later; livecal.rh_served_through), it is written as
bars_batch<k>_<start>_<end>_r<fetch time>.json, which sorts after the earlier file and before the next
window's. Robinhood publishes a session name by name for hours after the close, so the routine calls
again until every name has a real bar. Interpolated (gap-fill) bars are kept in the file and dropped
by data.robinhood_long.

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
                elif b.get("type") == "tool_result" and b.get("tool_use_id") in uses:
                    pay, why = (None, "the call failed") if b.get("is_error") else _results(b.get("content"))
                    out.append({"id": b["tool_use_id"], "input": uses[b["tool_use_id"]],
                                "fetched_utc": rec.get("timestamp"), "payload": pay, "failed": why})
    return out


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _why_not(inp: dict) -> str | None:
    if inp.get("interval") != "day" or inp.get("adjustment_type") != "all":
        return "not interval 'day' with adjustment_type 'all'"
    if not inp.get("end_time"):
        return "no end_time"
    if str(inp.get("start_time") or "")[:10] != START:
        return f"start_time is not {START}"
    if (inp.get("symbols") or []) not in BATCHES:
        return "symbols are not universe.tickers()[:75] or [75:] in the universe's order"
    return None


def _latest_real(data: dict | None) -> str:
    """The latest date of a real (non-interpolated) bar in a call's data ('' if none)."""
    return max((b["begins_at"][:10] for r in (data or {}).get("results", []) for b in r.get("bars", [])
                if not b.get("interpolated")), default="")


def save(transcripts: list[Path]) -> dict:
    """Write each window's newest successful call. An existing file is never overwritten: a newest
    call that differs from the window's latest file is written under a later-sorting name."""
    DIR.mkdir(parents=True, exist_ok=True)
    order = {t: i for i, t in enumerate(universe.tickers())}
    newest: dict[str, dict] = {}
    skipped = []
    for c in sorted((c for p in transcripts for c in _calls(Path(p))), key=lambda c: c["fetched_utc"] or ""):
        inp = c["input"]
        why = c.get("failed") if c["payload"] is None else _why_not(inp)
        if why:
            skipped.append({"id": c["id"], "fetched_utc": c["fetched_utc"], "why": why})
            continue
        syms = inp["symbols"]
        got = {r.get("symbol") for r in c["payload"]["data"]["results"]}
        if got != set(syms):
            raise SystemExit(f"call {c['id']}: results for {sorted(got ^ set(syms))[:5]} differ from the request")
        k = 1 + min(order[s] for s in syms) // 75
        start = pd.Timestamp(inp["start_time"][:10])
        end = pd.Timestamp(inp["end_time"][:10]) - pd.Timedelta(days=1)
        newest[f"bars_batch{k}_{start:%Y%m%d}_{end:%Y%m%d}"] = c
    out = {"written": [], "written_as_later_call": [], "kept_existing_identical": [], "skipped": skipped}
    for base, c in sorted(newest.items()):
        doc = {"data": c["payload"]["data"], "guide": c["payload"].get("guide"), "input": c["input"],
               "fetched_utc": c["fetched_utc"], "tool_use_id": c["id"]}
        have = sorted([*DIR.glob(f"{base}.json"), *DIR.glob(f"{base}_r*.json")], key=lambda q: q.name)
        if have:
            last = json.loads(have[-1].read_text())
            t_old = last.get("fetched_utc")
            if last.get("tool_use_id") == c["id"]:
                out["kept_existing_identical"].append(have[-1].name)     # this very call is saved already
                continue
            if t_old and _utc(c["fetched_utc"]) <= _utc(t_old):
                skipped.append({"id": c["id"], "fetched_utc": c["fetched_utc"],
                                "why": f"not newer than {have[-1].name} (fetched {t_old})"})
                continue
            if not t_old and _latest_real(doc["data"]) <= _latest_real(last.get("data")):
                skipped.append({"id": c["id"], "fetched_utc": c["fetched_utc"],
                                "why": f"{have[-1].name} records no fetch time, and this call holds no later real bar"})
                continue
            later_date = t_old is None or _utc(c["fetched_utc"]).date() > _utc(t_old).date()
            if last.get("data") == doc["data"] and not later_date:
                out["kept_existing_identical"].append(have[-1].name)
                continue
        if not have:
            path = DIR / f"{base}.json"
        else:
            path = DIR / f"{base}_r{_utc(c['fetched_utc']):%Y%m%dT%H%M%SZ}.json"
            if path.exists():
                raise SystemExit(f"{path.name} exists with other data; nothing is overwritten")
        path.write_text(json.dumps(doc) + "\n")
        out["written" if not have else "written_as_later_call"].append(path.name)
    return out


if __name__ == "__main__":
    print(json.dumps(save([Path(a) for a in sys.argv[1:]]), indent=1))
