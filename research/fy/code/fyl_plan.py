"""The Robinhood calls of a run (section 13.2): the plan that `start` writes and prints, and the agent copies.

am      H1..  get_equity_historicals  funds, then proxies and stocks, <= 75 a call; day, regular, adjustment all,
                                      start S, end T (bars through T-1)
        S1..  get_equity_historicals  the same symbols and window, adjustment split: the price basis (LIVE_LETF.md
                                      21 A1, P8; "all" applies distributions additively, so the two together give
                                      each distribution as the step of split - all)
        IX    get_index_historicals   VIX; day; start T - 100 days; end T
        E1-E3 get_earnings_calendar   the snapshot's single-stock underlyings; start T, T+31, T+62; 31 days each
pm      Q1..  get_equity_quotes       funds, then proxies, <= 75 a call (20 after a rejected call)
        IQ    get_index_quotes        VIX, SPX, NDX (instrument ids)
weekly  FU1.. get_equity_fundamentals candidate funds, <= 100 a call (optional: a lost call keeps the table's assets,
                                      with a warning; LIVE_LETF.md 21 A1)
        IDX   get_indexes             VIX, SPX, NDX (id check; optional)

S = the earlier of 25 sessions before T and one session before the entry of the oldest unresolved logged row, never
more than 100 sessions before T. Research only: the plan names read tools only.
"""
from __future__ import annotations

import pandas as pd

import fyl_common as C
import fyl_rh as RH


def _chunks(xs: list, n: int) -> list[list]:
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def _unique(xs) -> list:
    return list(dict.fromkeys(x for x in xs if isinstance(x, str) and x))


def hist_start(T: str, oldest_unresolved: str | None) -> str:
    rh = C.cfg()["rh"]
    s_min = C.sessions_before(T, rh["hist_sessions_min"])[0]
    s_max = C.sessions_before(T, rh["hist_sessions_max"])[0]
    s = s_min
    if oldest_unresolved:
        before = C.session_before(oldest_unresolved)
        if before < s:
            s = before
    return max(s, s_max)


def call(k: str, tool: str, inp: dict, purpose: str, required: bool = True) -> dict:
    return {"k": k, "tool": RH.full_name(tool), "input": inp, "purpose": purpose, "required": required}


def am_calls(T: str, funds: list[str], proxies: list[str], singles: list[str],
             oldest_unresolved: str | None = None) -> list[dict]:
    rh = C.cfg()["rh"]
    syms = _unique(list(funds) + [p for p in proxies if p not in set(funds)])
    S = hist_start(T, oldest_unresolved)
    out = []
    chunks = _chunks(syms, rh["batch"]["historicals"])
    for i, ch in enumerate(chunks, 1):
        out.append(call(f"H{i}", "get_equity_historicals",
                        {"symbols": ch, "interval": "day", "bounds": "regular", "adjustment_type": "all",
                         "start_time": S, "end_time": T}, "fund and proxy day bars: state, splice, resolution"))
    for i, ch in enumerate(chunks, 1):                  # A1 (P8): the price basis, same symbols and window
        out.append(call(f"S{i}", "get_equity_historicals",
                        {"symbols": ch, "interval": "day", "bounds": "regular",
                         "adjustment_type": rh["price_basis"]["split_adjustment"], "start_time": S, "end_time": T},
                        "the same bars split-adjusted only: the price basis and each distribution (split - all)"))
    start_ix = C.ds(pd.Timestamp(T) - pd.Timedelta(days=rh["index_hist_days"]))
    out.append(call("IX", "get_index_historicals",
                    {"instrument_ids": [rh["index_ids"]["VIX"]], "interval": "day", "start_time": start_ix,
                     "end_time": T}, "VIX day bars: check of the official closes"))
    singles = _unique(singles)
    if singles:
        for j, off in enumerate(rh["earnings_offsets_days"], 1):
            out.append(call(f"E{j}", "get_earnings_calendar",
                            {"symbols": singles, "start_date": C.ds(pd.Timestamp(T) + pd.Timedelta(days=off)),
                             "days": rh["earnings_days"]}, "earnings calendar snapshot (next reaction session)"))
    return out


def pm_calls(T: str, funds: list[str], proxies: list[str]) -> list[dict]:
    rh = C.cfg()["rh"]
    syms = _unique(list(funds) + [p for p in proxies if p not in set(funds)])
    out = []
    for i, ch in enumerate(_chunks(syms, rh["batch"]["quotes"]), 1):
        out.append(call(f"Q{i}", "get_equity_quotes", {"symbols": ch}, "provisional prices (px_ref, u_ret_today)"))
    ids = rh["index_ids"]
    out.append(call("IQ", "get_index_quotes", {"instrument_ids": [ids["VIX"], ids["SPX"], ids["NDX"]]},
                    "intraday VIX (selloff state), SPX and NDX"))
    return out


def weekly_calls(candidates: list[str]) -> list[dict]:
    rh = C.cfg()["rh"]
    out = []
    for i, ch in enumerate(_chunks(_unique(candidates), rh["batch"]["fundamentals"]), 1):
        out.append(call(f"FU{i}", "get_equity_fundamentals", {"symbols": ch}, "fund assets for the capacity rule",
                        required=False))
    out.append(call("IDX", "get_indexes", {"symbols": "VIX,SPX,NDX"}, "index id check", required=False))
    return out


def write_plan(ctx: C.Ctx, run_id: str, kind: str, T: str, calls: list[dict], extra: dict | None = None) -> dict:
    plan = {"run_id": run_id, "kind": kind, "T": T, "created_utc": C.iso(ctx.now()), "spec": C.cfg()["spec"],
            "calls": calls}
    plan.update(extra or {})
    C.atomic_write_json(ctx.run_dir(run_id) / "plan.json", plan)
    return plan


def printable(calls: list[dict]) -> list[dict]:
    """What `start` prints: k, the tool's full name, the exact input."""
    return [{"k": c["k"], "tool": c["tool"], "input": c["input"]} for c in calls]
