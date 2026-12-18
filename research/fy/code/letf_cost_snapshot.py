"""D1 cost snapshots for PREREG_LETF (section 4.7): quoted half-spreads of every fund of the cost table.

PREREG_LETF.md section 4.7 (frozen 2026-12-18): during regular hours of one full session, three snapshots (about
10:30, 12:30 and 14:30 ET) of bid and ask from read-only quotes for every fund of the 4.7 table. Half-spread =
(ask - bid) / (2 x mid). A group's measured value = the median over all its funds and the snapshots + the group's
slippage allowance (1 bp for G1 and G2, 3 bp for G3 and G4); a missing, zero or crossed quote is dropped and recorded
as dropped. The group's primary cost becomes the larger of the registered and the measured value.

The quotes come from get_equity_quotes calls made by the session (read-only; no order tool), normally one call per
snapshot with `symbols` = SYMBOLS. `capture` takes every such call made at or after --since whose symbols are all in
SYMBOLS, uses the newest successful quote for each fund, saves the raw results under data/raw/letf/cost_snapshots/
(never committed) and appends one row per fund to research/fy/results/letf_cost_snapshots.csv; a fund no call
returned is recorded as dropped (missing). `summarize` prints the group medians and the resulting primary costs.

    /home/user/.venv-edge/bin/python -I research/fy/code/letf_cost_snapshot.py symbols
    /home/user/.venv-edge/bin/python -I research/fy/code/letf_cost_snapshot.py capture --snapshot S1 --since <utc>
    /home/user/.venv-edge/bin/python -I research/fy/code/letf_cost_snapshot.py summarize --date 2026-12-18

Standard library only. No performance of any rule, fund or index is computed here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CSV_PATH = REPO / "research/fy/results/letf_cost_snapshots.csv"
RAW_DIR = REPO / "data/raw/letf/cost_snapshots"
PROJECTS = Path.home() / ".claude/projects"
TOOL = "mcp__Robinhood__get_equity_quotes"

# The 4.7 table, every fund (G3: the nine Select Sector SPDRs of SPRAY-SEC; G4: the sector leveraged funds).
GROUPS = {
    "G1": ["SPY", "IVV", "DIA", "IWM", "MDY", "QQQ"],
    "G2": ["UPRO", "SPXL", "SSO", "UDOW", "URTY", "UMDD", "TQQQ"],
    "G3": ["XLK", "XLF", "XLV", "XLI", "XLU", "XLY", "XLE", "XLB", "XLP"],
    "G4": ["TECL", "FAS", "CURE", "DUSL", "UTSL", "WANT", "ERX", "DIG", "UYM", "UGE"],
}
SYMBOLS = [s for g in ("G1", "G2", "G3", "G4") for s in GROUPS[g]]
GROUP_OF = {s: g for g, ss in GROUPS.items() for s in ss}
REGISTERED = {"G1": 0.0002, "G2": 0.0005, "G3": 0.0005, "G4": 0.0020}
SLIPPAGE = {"G1": 0.0001, "G2": 0.0001, "G3": 0.0003, "G4": 0.0003}
COLUMNS = ["date_et", "snapshot", "result_utc", "ticker", "group", "bid", "ask", "mid", "half_spread",
           "bid_time", "ask_time", "dropped", "drop_reason", "tool_use_id", "raw_sha256"]
ENVELOPE = re.compile(r"(?:Output has been saved to|Full output saved to:)\s*(\S+?\.txt)")


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(x.get("text", "") for x in content if isinstance(x, dict) and x.get("type") == "text")
    return ""


def _safe_saved_file(path: str) -> Path:
    """Only a file inside a tool-results folder of a project transcript folder may be opened."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"refused (symlink): {path}")
    real = p.resolve(strict=True)
    root = PROJECTS.resolve()
    if root not in real.parents or "tool-results" not in real.parts or real.suffix != ".txt":
        raise ValueError(f"refused (outside the project tool-results folders): {path}")
    return real


def decode_result(text: str) -> dict:
    """The tool's JSON, inline or behind either saved-output envelope."""
    t = text.strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    m = ENVELOPE.search(t)
    if not m:
        raise ValueError("result is neither JSON nor a saved-output envelope")
    return json.loads(_safe_saved_file(m.group(1)).read_text(encoding="utf-8"))


def find_calls(transcripts: list[Path], since_utc: str) -> list[dict]:
    """Every successful get_equity_quotes call at or after since_utc whose symbols are all in SYMBOLS, oldest first."""
    uses, results = {}, {}
    for tp in transcripts:
        with open(tp, encoding="utf-8") as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                msg = j.get("message") or {}
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for it in content:
                    if not isinstance(it, dict):
                        continue
                    if it.get("type") == "tool_use" and it.get("name") == TOOL:
                        syms = list((it.get("input") or {}).get("symbols") or [])
                        if syms and set(syms) <= set(SYMBOLS):
                            uses[it["id"]] = {"tool_use_id": it["id"], "use_utc": j.get("timestamp", ""),
                                              "symbols": syms, "transcript": str(tp)}
                    elif it.get("type") == "tool_result" and it.get("tool_use_id"):
                        results[it["tool_use_id"]] = {"result_utc": j.get("timestamp", ""),
                                                      "text": _text_of(it.get("content")),
                                                      "is_error": bool(it.get("is_error"))}
    calls = [dict(u, **results[k]) for k, u in uses.items()
             if k in results and u["use_utc"] >= since_utc and not results[k]["is_error"]]
    if not calls:
        raise SystemExit(f"no successful {TOOL} call on the snapshot funds at or after {since_utc}")
    return sorted(calls, key=lambda c: c["use_utc"])


def rows_from(calls: list[dict], snapshot: str, date_et: str) -> list[dict]:
    """One row per fund from the newest call that returned it; `calls` carry their decoded `doc` and `sha`."""
    newest = {}
    for c in calls:  # oldest first, so a later call overwrites
        for r in (c["doc"].get("data") or {}).get("results") or []:
            if isinstance(r, dict) and r.get("symbol") in GROUP_OF:
                newest[r["symbol"]] = (r.get("quote") or {}, c)
    out = []
    for s in SYMBOLS:
        q, c = newest.get(s, (None, None))
        row = {"date_et": date_et, "snapshot": snapshot, "result_utc": c["result_utc"] if c else "", "ticker": s,
               "group": GROUP_OF[s], "bid": "", "ask": "", "mid": "", "half_spread": "", "bid_time": "",
               "ask_time": "", "dropped": 0, "drop_reason": "", "tool_use_id": c["tool_use_id"] if c else "",
               "raw_sha256": c["sha"] if c else ""}
        if q is None:
            row.update(dropped=1, drop_reason="missing")
            out.append(row)
            continue
        row["bid_time"], row["ask_time"] = q.get("venue_bid_time") or "", q.get("venue_ask_time") or ""
        try:
            bid, ask = float(q.get("bid_price")), float(q.get("ask_price"))
        except (TypeError, ValueError):
            row.update(dropped=1, drop_reason="missing")
            out.append(row)
            continue
        row["bid"], row["ask"] = f"{bid:.6f}", f"{ask:.6f}"
        if bid <= 0 or ask <= 0:
            row.update(dropped=1, drop_reason="zero")
        elif bid >= ask:
            row.update(dropped=1, drop_reason="crossed")
        else:
            mid = (bid + ask) / 2
            row["mid"], row["half_spread"] = f"{mid:.6f}", f"{(ask - bid) / (2 * mid):.8f}"
        out.append(row)
    return out


def read_rows(date_et: str | None = None) -> list[dict]:
    if not CSV_PATH.exists():
        return []
    with open(CSV_PATH, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if date_et is None or r["date_et"] == date_et]


def capture(snapshot: str, since_utc: str, transcript: str | None) -> dict:
    from zoneinfo import ZoneInfo
    if transcript:
        tps = [Path(transcript)]
    else:
        proj = PROJECTS / re.sub(r"[^A-Za-z0-9-]", "-", str(REPO))
        tps = sorted(proj.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)[-1:]
    calls = find_calls(tps, since_utc)
    for c in calls:
        c["doc"] = decode_result(c["text"])
        c["sha"] = hashlib.sha256(json.dumps(c["doc"], sort_keys=True).encode()).hexdigest()
    last = datetime.fromisoformat(calls[-1]["result_utc"].replace("Z", "+00:00"))
    date_et = last.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    if any(r["snapshot"] == snapshot for r in read_rows(date_et)):
        raise SystemExit(f"snapshot {snapshot} of {date_et} is already recorded; rows are never rewritten")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rawp = RAW_DIR / f"{date_et}_{snapshot}.json"
    rawp.write_text(json.dumps({"snapshot": snapshot, "date_et": date_et, "tool": TOOL, "funds": SYMBOLS,
                                "calls": [{k: c[k] for k in ("tool_use_id", "use_utc", "result_utc", "symbols",
                                                             "sha", "doc")} | {"transcript": Path(c["transcript"]).name}
                                          for c in calls]}, indent=1), encoding="utf-8")
    rows = rows_from(calls, snapshot, date_et)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)
    dropped = [f"{r['ticker']}:{r['drop_reason']}" for r in rows if int(r["dropped"])]
    return {"snapshot": snapshot, "date_et": date_et, "calls": [c["tool_use_id"] for c in calls],
            "result_utc": calls[-1]["result_utc"], "rows": len(rows), "dropped": dropped,
            "raw": str(rawp.relative_to(REPO)) if rawp.is_relative_to(REPO) else str(rawp)}


def summarize(date_et: str) -> dict:
    rows = [r for r in read_rows(date_et) if not int(r["dropped"])]
    snaps = sorted({r["snapshot"] for r in read_rows(date_et)})
    out = {"date_et": date_et, "snapshots": snaps, "groups": {}}
    for g in ("G1", "G2", "G3", "G4"):
        hs = [float(r["half_spread"]) for r in rows if r["group"] == g]
        med = statistics.median(hs) if hs else None
        measured = None if med is None else med + SLIPPAGE[g]
        primary = REGISTERED[g] if measured is None else max(REGISTERED[g], measured)
        out["groups"][g] = {"n_quotes": len(hs), "median_half_spread": med, "slippage": SLIPPAGE[g],
                            "measured": measured, "registered": REGISTERED[g], "primary": primary,
                            "raised": measured is not None and measured > REGISTERED[g],
                            "twice_primary": 2 * primary}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("symbols")
    c = sub.add_parser("capture")
    c.add_argument("--snapshot", required=True, choices=["S1", "S2", "S3"])
    c.add_argument("--since", required=True, help="UTC ISO time; the call must be at or after it")
    c.add_argument("--transcript")
    s = sub.add_parser("summarize")
    s.add_argument("--date", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "symbols":
        print(json.dumps({"tool": TOOL, "symbols": SYMBOLS}))
    elif a.cmd == "capture":
        print(json.dumps(capture(a.snapshot, a.since, a.transcript)))
    else:
        print(json.dumps(summarize(a.date), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
