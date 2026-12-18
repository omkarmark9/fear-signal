"""Part B, 19.2 "resolve": outcomes of logged rows from fund bars (LIVE_LETF section 10, fyl_resolve.py).

Gap TP, touch, close stop, same-session tie (ambiguous), time exit, the earnings cut via the logged hold_eff, split and
distribution in the window, unsettled bars wait, Yahoo after two final sessions, void cases, bar_conflict; the store
holds no price or return column and is git-ignored; refusals on or before 2026-11-27 and of rows not due."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_resolve as RS
import fyl_world as W

T = "2026-12-01"
S = C.sessions_from(T, 12)                       # T, then sessions 1..11
LATE = C.at_ny("2026-12-28", "07:40")            # everything above is final with plenty of sessions after it


def ctx_at(tmp_path, now=LATE):
    return W.bare_ctx(tmp_path, now)


def ybars(ctx, tk, rows):
    """rows: [(date, open, high, low, close[, dividend, split])]; Yahoo's stored bars."""
    recs = []
    for r in rows:
        d, o, h, l, c = r[:5]
        div = r[5] if len(r) > 5 else 0.0
        sp = r[6] if len(r) > 6 else 1.0
        recs.append({"date": pd.Timestamp(d), "open": o, "high": h, "low": l, "close": c, "adj_close": c,
                     "volume": 1e6, "dividend": div, "split": sp})
    ctx.bars.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_parquet(ctx.bars / f"{tk}.parquet", index=False)


def rhsave(ctx, day, tk_rows, start=T, name="H1_get_equity_historicals.json", adjustment="all", both=True):
    """An am run's historicals save; with ``both`` also its "split" twin (LIVE_LETF.md 21 A1, P8: the run fetches
    both bases; without a distribution they hold the same prices)."""
    res = []
    for tk, rows in tk_rows.items():
        res.append({"symbol": tk, "bars": [{"begins_at": f"{d}T00:00:00Z", "open_price": f"{o}", "high_price": f"{h}",
                                            "low_price": f"{l}", "close_price": f"{c}", "session": "reg"}
                                           for d, o, h, l, c in rows]})
    p = ctx.rh_dir / day / f"{day}_am" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    for q, adj in ((p, adjustment), (p.with_name("S" + name[1:]), "split")):
        if q != p and not (both and adjustment == "all"):
            continue
        q.write_text(json.dumps({"tool": "get_equity_historicals", "input": {"adjustment_type": adj,
                                                                             "start_time": start},
                                 "data": {"data": {"results": res}, "guide": "g"}}))
    return p


def row(fid="r1", tk="AAA", tp=0.2, stop=0.15, hold=5, entry=T, group="broad", key="SPX", react=""):
    return {"forecast_id": fid, "ticker": tk, "entry_session": entry, "hold_eff": hold, "tp": tp, "stop": stop,
            "group": group, "underlying_key": key, "earn_react": react}


def flat(n=12, px=100.0, start=0):
    return [(S[i], px, px * 1.01, px * 0.99, px) for i in range(start, n)]


def resolve(ctx, rows, now=LATE):
    out = RS.resolve(ctx, pd.DataFrame(rows), now=now, run_id="test")
    return {o["forecast_id"]: o for o in out}


# --------------------------------------------------------------------------- the categories

def test_gap_tp_touch_close_stop_tie_and_time(tmp_path):
    ctx = ctx_at(tmp_path)
    b = flat()
    gap = list(b)
    gap[1] = (S[1], 125.0, 126.0, 119.0, 121.0)                       # opens above 120: TP at the open
    touch = list(b)
    touch[2] = (S[2], 101.0, 121.0, 100.0, 110.0)                     # high reaches 120
    stop = list(b)
    stop[3] = (S[3], 99.0, 100.0, 83.0, 84.0)                         # closes at or below 85
    tie = list(b)
    tie[1] = (S[1], 100.0, 121.0, 83.0, 84.0)                         # both in one session: STOP, ambiguous
    rhsave(ctx, S[11], {"GAP": gap, "TCH": touch, "STP": stop, "TIE": tie, "TIM": b})
    out = resolve(ctx, [row("g", "GAP"), row("t", "TCH"), row("s", "STP"), row("x", "TIE"), row("m", "TIM")])
    assert (out["g"]["category"], out["g"]["exit_k"], out["g"]["flags"]) == ("TP", 1, "tp_gap")
    assert (out["t"]["category"], out["t"]["exit_k"], out["t"]["flags"]) == ("TP", 2, "")
    assert (out["s"]["category"], out["s"]["exit_k"]) == ("STOP", 3)
    assert (out["x"]["category"], out["x"]["exit_k"], out["x"]["flags"]) == ("STOP", 1, "ambiguous")
    assert (out["m"]["category"], out["m"]["exit_k"], out["m"]["exit_session"]) == ("TIME", 5, S[5])
    assert all(o["src"] == "rh" for o in out.values())


def test_earnings_cut_uses_the_logged_hold_eff(tmp_path):
    ctx = ctx_at(tmp_path)
    b = flat()
    b[5] = (S[5], 100.0, 130.0, 99.0, 100.0)                           # a TP after the cut does not count
    rhsave(ctx, S[11], {"AAA": b})
    out = resolve(ctx, [row("c", hold=3), row("f", hold=5)])
    assert (out["c"]["category"], out["c"]["exit_k"]) == ("TIME", 3)
    assert (out["f"]["category"], out["f"]["exit_k"]) == ("TP", 5)


def test_distribution_in_window_uses_total_return(tmp_path):
    ctx = ctx_at(tmp_path)
    y = [(d, 100.0, 101.0, 99.0, 100.0) for d in S]
    y[2] = (S[2], 80.0, 81.0, 79.0, 80.0, 20.0)                        # a 20.00 distribution: TR unchanged
    y[3:] = [(d, 80.0, 80.8, 79.2, 80.0) for d in S[3:]]
    ybars(ctx, "DIV", y)
    out = resolve(ctx, [row("d", "DIV")])
    assert out["d"]["category"] == "TIME" and "distribution_in_window" in out["d"]["flags"]
    assert out["d"]["src"] == "yahoo"


def test_split_in_window_and_split_without_ratio(tmp_path):
    ctx = ctx_at(tmp_path)
    y = [(d, 40.0, 40.4, 39.6, 40.0) for d in S]                      # split-adjusted as of the download
    y[2] = (S[2], 40.0, 40.4, 39.6, 40.0, 0.0, 0.1)
    ybars(ctx, "SPL", y)
    y2 = list(y)
    y2[2] = (S[2], 40.0, 40.4, 39.6, 40.0, 0.0, 0.0)                  # marked, but no ratio
    ybars(ctx, "SPN", y2)
    out = resolve(ctx, [row("a", "SPL"), row("b", "SPN")])
    assert out["a"]["category"] == "TIME" and "split_in_window" in out["a"]["flags"]
    assert (out["b"]["category"], out["b"]["void_reason"]) == ("VOID", "split_without_ratio")


def test_unsettled_robinhood_bar_waits_then_yahoo_counts(tmp_path):
    # the call's last bar (session 2) is not settled: the row waits
    now1 = C.at_ny(S[3], "07:40")
    ctx = ctx_at(tmp_path, now1)
    rhsave(ctx, S[3], {"AAA": flat(3)})
    assert resolve(ctx, [row(hold=2)], now=now1) == {}
    # Yahoo has session 2, but only one final session follows it: still waiting
    ybars(ctx, "AAA", flat(3))
    assert resolve(ctx, [row(hold=2)], now=now1) == {}
    now2 = C.at_ny(S[5], "07:40")                                      # sessions 3 and 4 final after session 2
    out = resolve(ctx, [row(hold=2)], now=now2)
    assert out["r1"]["category"] == "TIME" and out["r1"]["src"] == "rh+yahoo"


def test_void_cases(tmp_path):
    ctx = ctx_at(tmp_path)
    rhsave(ctx, S[11], {"AAA": flat()})
    gap = [b for i, b in enumerate(flat()) if i != 2]                   # session 2 never comes
    ybars(ctx, "HOL", gap)
    out = resolve(ctx, [row("b", hold=0), row("e", "NOB"), row("h", "HOL")])
    assert (out["b"]["category"], out["b"]["void_reason"]) == ("VOID", "blocked")
    assert (out["e"]["category"], out["e"]["void_reason"]) == ("VOID", "no_entry_close")
    assert (out["h"]["category"], out["h"]["void_reason"]) == ("VOID", "no_bar")
    early = C.at_ny(S[4], "07:40")                                      # too soon to void
    assert resolve(ctx, [row("e2", "NOB")], now=early) == {}


def test_bar_conflict_flags_and_robinhood_wins(tmp_path):
    ctx = ctx_at(tmp_path)
    b = flat()
    b[2] = (S[2], 100.0, 121.0, 99.0, 101.0)                          # Robinhood: the high reaches 120
    rhsave(ctx, S[11], {"AAA": b})
    ybars(ctx, "AAA", flat())                                           # Yahoo: it does not
    out = resolve(ctx, [row()])
    assert out["r1"]["category"] == "TP" and out["r1"]["exit_k"] == 2 and "bar_conflict" in out["r1"]["flags"]


def test_earn_moved_flag(tmp_path):
    ctx = ctx_at(tmp_path)
    rhsave(ctx, S[11], {"NVL": flat()})
    p = ctx.rh_dir / S[11] / f"{S[11]}_am" / "E1_get_earnings_calendar.json"
    p.write_text(json.dumps({"tool": "get_earnings_calendar", "input": {}, "data": {"data": {"results": [
        {"symbol": "NVDA", "report": {"date": S[3], "timing": "am"}}]}, "guide": "g"}}))
    out = resolve(ctx, [row("n", "NVL", group="single", key="NVDA", hold=5, react="")])
    assert out["n"]["category"] == "TIME" and "earn_moved" in out["n"]["flags"]


# --------------------------------------------------------------------------- refusals, the log and the store

def test_refusals(tmp_path):
    ctx = ctx_at(tmp_path)
    with pytest.raises(RS.Refused, match="on or before 2026-11-27"):
        RS.resolve(ctx, pd.DataFrame([row(entry="2026-11-27")]), now=LATE)
    with pytest.raises(RS.Refused, match="not due"):
        RS.resolve(ctx, pd.DataFrame([row(entry="2026-12-24")]), now=C.at_ny("2026-12-24", "12:00"))
    assert not ctx.resolution_log.exists()


def test_reads_are_logged_and_only_after_the_holdout(tmp_path):
    ctx = ctx_at(tmp_path)
    old = [(d, 1.0, 1.0, 1.0, 1.0) for d in C.sessions_between("2026-11-20", "2026-11-30")]
    rhsave(ctx, S[11], {"AAA": old + flat()}, start="2026-11-20")
    ybars(ctx, "AAA", old + flat())
    resolve(ctx, [row()])
    lines = C.read_jsonl(ctx.resolution_log)
    assert len(lines) == 2 and all(x["reader"] == "fyl_resolve" and x["purpose"] == "resolve" for x in lines)
    for x in lines:
        for f in x["files"]:
            assert f[1] > "2026-11-27" and f[1] >= T
    assert RS.Bars(ctx, RS.Log(ctx, "x"), pd.DataFrame([row()])).rh["AAA"]["date"].min() == T


def test_store_holds_categories_only_and_is_ignored(tmp_path):
    ctx = ctx_at(tmp_path)
    rhsave(ctx, S[11], {"AAA": flat()})
    out = RS.resolve(ctx, pd.DataFrame([row("a"), row("b", hold=3)]), now=LATE, run_id="x")
    assert RS.append_outcomes(ctx, out) == 2
    assert RS.append_outcomes(ctx, out) == 0                            # closed: never rewritten
    st = RS.load_store(ctx)
    assert list(st.columns) == RS.STORE_COLUMNS
    banned = ("price", "close", "open", "high", "low", "ret", "level", "pnl", "px")
    assert not any(b in c for c in st.columns for b in banned)
    rel = RS.store_path(ctx).relative_to(ctx.repo).as_posix()
    assert rel == "data/raw/letf/live/outcomes/outcomes.parquet"
    repo = Path(__file__).resolve().parents[4]
    p = subprocess.run(["git", "-C", str(repo), "check-ignore", rel], capture_output=True, text=True)
    assert p.stdout.strip() == rel
