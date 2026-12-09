"""Unit tests for research/options/kill.py (synthetic data only; no vendor prices).

Run: .venv/bin/python -m pytest -q research/options/test_kill.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kill  # noqa: E402


def test_candidates_nearest_first_and_both_sides():
    c = kill.strike_candidates(211.88)
    assert c[:4] == [212.0, 212.5, 210.0, 215.0]
    assert 220.0 in c and 200.0 in c and 225.0 in c
    d = [abs(k - 211.88) for k in c]
    assert d == sorted(d)
    # ties: lower strike first (210 and 215 are both 2.5 away)
    assert kill.strike_candidates(212.5)[:4] == [212.5, 212.0, 210.0, 215.0]


def _ins(name, exp, k, kind, iid):
    return {"id": iid, "chain_symbol": name, "expiration_date": exp, "strike_price": kill.kstr(k), "type": kind}


def _icall(name, exp, k, instruments, kind=None):
    inp = {"chain_symbol": name, "expiration_dates": exp, "strike_price": kill.kstr(k), "state": "expired"}
    if kind:
        inp["type"] = kind
    return {"tool": "get_option_instruments", "input": inp, "result": {"data": {"instruments": instruments}},
            "tool_use_id": f"i-{name}-{k}-{kind}"}


def _hcall(ids, start, end, bars):
    res = [{"instrument_id": i, "bars": [{"begins_at": f"{d}T00:00:00Z", "close_price": str(px),
                                           **({"interpolated": True} if interp else {})}
                                          for d, px, interp in bars.get(i, [])]} for i in ids]
    return {"tool": "get_option_historicals",
            "input": {"instrument_ids": ids, "start_time": start, "end_time": end, "interval": "day"},
            "result": {"data": {"results": res}}, "tool_use_id": f"h-{ids[0]}"}


TASK = {"name": "XYZ", "expiry": "2024-02-16", "signal_date": "2024-01-18", "trade_date": "2024-01-19",
        "spot_signal": 101.2, "candidates": ["101.0000", "100.0000", "102.5000", "105.0000"]}


def test_choose_skips_unlisted_and_placeholders():
    calls = [
        _icall("XYZ", "2024-02-16", 101.0, []),                                     # never listed
        _icall("XYZ", "2024-02-16", 100.0, [_ins("XYZ", "2024-02-16", 100.0, "call", "c100"),
                                            _ins("XYZ", "2024-02-16", 100.0, "put", "p100")]),
        _hcall(["c100", "p100"], "2024-01-18", "2024-01-20",
               {"c100": [("2024-01-18", 0.01, True), ("2024-01-19", 4.1, False)],   # listed later
                "p100": [("2024-01-18", 3.0, False), ("2024-01-19", 2.9, False)]}),
        _icall("XYZ", "2024-02-16", 102.5, [_ins("XYZ", "2024-02-16", 102.5, "call", "c102"),
                                            _ins("XYZ", "2024-02-16", 102.5, "put", "p102")]),
        _hcall(["c102", "p102"], "2024-01-18", "2024-01-20",
               {"c102": [("2024-01-18", 3.2, False), ("2024-01-19", 3.4, False)],
                "p102": [("2024-01-18", 4.0, False), ("2024-01-19", 3.9, False)]}),
    ]
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "ok" and r["strike"] == "102.5000"
    assert (r["call_signal"], r["put_signal"], r["call_trade"], r["put_trade"]) == (3.2, 4.0, 3.4, 3.9)
    assert [t["strike"] for t in r["tried"]] == ["101.0000", "100.0000"]


def test_choose_unchecked_when_a_nearer_candidate_was_not_looked_up():
    calls = [_icall("XYZ", "2024-02-16", 100.0, [_ins("XYZ", "2024-02-16", 100.0, "call", "c"),
                                                 _ins("XYZ", "2024-02-16", 100.0, "put", "p")])]
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "unchecked" and r["next_candidate"] == "101.0000"


def test_choose_needs_both_types_and_bars_on_both_days():
    calls = [_icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ", "2024-02-16", 101.0, "call", "c")], kind="call")]
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "unchecked"                       # the put type was never looked up
    calls.append(_icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ", "2024-02-16", 101.0, "put", "p")], kind="put"))
    # bars requested with end = trade date: the trade day is not covered and no bar came back
    calls.append(_hcall(["c", "p"], "2024-01-18", "2024-01-19",
                        {"c": [("2024-01-18", 2.0, False)], "p": [("2024-01-18", 2.0, False)]}))
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "unchecked" and r["need_bars"] == ["c", "p"]
    calls.append(_hcall(["c", "p"], "2024-01-19", "2024-01-20",
                        {"c": [("2024-01-19", 2.1, False)], "p": [("2024-01-19", 1.9, False)]}))
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "ok" and r["strike"] == "101.0000"


def test_missing_bar_in_a_covered_range_is_not_real():
    calls = [_icall("XYZ", "2024-02-16", k, [_ins("XYZ", "2024-02-16", k, "call", f"c{k}"),
                                             _ins("XYZ", "2024-02-16", k, "put", f"p{k}")])
             for k in (101.0, 100.0, 102.5, 105.0)]
    calls.append(_hcall([f"c{k}" for k in (101.0, 100.0, 102.5, 105.0)] + [f"p{k}" for k in (101.0, 100.0, 102.5, 105.0)],
                        "2024-01-18", "2024-01-20", {}))
    r = kill.choose(kill.Raw(calls), TASK)
    assert r["status"] == "not_listed_at_signal" and len(r["tried"]) == 4


def test_other_symbols_and_wrong_strikes_are_ignored():
    calls = [_icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ1", "2024-02-16", 101.0, "call", "a"),
                                                 _ins("XYZ", "2024-02-16", 101.5, "put", "b")])]
    raw = kill.Raw(calls)
    assert raw.leg_ids("XYZ", "2024-02-16", 101.0) == (None, None)


def test_transcript_calls_and_extract(tmp_path):
    lines = [
        {"message": {"content": [{"type": "tool_use", "id": "t1", "name": "mcp__Robinhood__get_option_instruments",
                                  "input": {"chain_symbol": "XYZ"}}]}},
        {"timestamp": "2026-12-09T16:00:00.000Z",
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
                                  "content": [{"type": "text", "text": json.dumps({"data": {"instruments": []}})}]}]}},
        {"message": {"content": [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {}}]}},
        {"message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}]}},
        {"message": {"content": [{"type": "tool_use", "id": "t3", "name": "mcp__Robinhood__get_option_historicals",
                                  "input": {"instrument_ids": ["a"]}}]}},
        {"message": {"content": [{"type": "tool_result", "tool_use_id": "t3", "content": "not json"}]}},
    ]
    p = tmp_path / "agent.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    calls = kill.transcript_calls(p)
    assert [c["tool"] for c in calls] == ["get_option_instruments", "get_option_historicals"]
    assert "unparsed" in calls[1]["result"]
    assert calls[0]["ts"] == "2026-12-09T16:00:00.000Z" and calls[1]["ts"] is None   # the result's event time
    dest = tmp_path / "calls.jsonl"
    assert kill.extract([p], dest) == 2
    assert kill.extract([p], dest) == 0                     # idempotent: tool_use ids already there
    assert kill.Raw(kill._jsonl(dest)).errors == 1


def test_net_return():
    assert kill.net_return(110, 100, 3, 3, 0.0) == pytest.approx((10 - 6) / 6)
    f = 0.02
    prem = 6 * 1.02
    assert kill.net_return(110, 100, 3, 3, f) == pytest.approx((10 - f * 3 - prem) / prem)
    assert kill.net_return(100.01, 100, 3, 3, f) == pytest.approx(-1.0)   # haircut exceeds intrinsic: abandon


IN_WIN = "2026-12-09T16:05:00.123Z"      # 11:05 ET, inside the snapshot window
EXP = kill.COST_EXPIRY


def _acall(name, k, instruments):
    """An active-state strike lookup at the snapshot expiry."""
    return {"tool": "get_option_instruments", "ts": IN_WIN, "tool_use_id": f"a-{name}-{k}",
            "input": {"chain_symbol": name, "expiration_dates": EXP, "strike_price": kill.kstr(k), "state": "active"},
            "result": {"data": {"instruments": instruments}}}


def _qcall(rows, ts=IN_WIN, nested=True, tid="q"):
    """A get_option_quotes call in Robinhood's observed form: data.results[{quote: {...}, close: {...}}]."""
    res = [{"quote": {"instrument_id": i, "bid_price": b, "ask_price": a}, "close": {"instrument_id": i}}
           if nested else {"instrument_id": i, "bid_price": b, "ask_price": a} for i, b, a in rows]
    return {"tool": "get_option_quotes", "ts": ts, "tool_use_id": tid,
            "input": {"instrument_ids": [r[0] for r in rows]}, "result": {"data": {"results": res}}}


def _legs(name, k):
    return [_ins(name, EXP, k, "call", f"{name}c{k}"), _ins(name, EXP, k, "put", f"{name}p{k}")]


SNAP = [{"name": "TSLA", "expiry": EXP, "candidates": ["430.0000", "432.5000", "425.0000"]},
        {"name": "STX", "expiry": EXP, "candidates": ["301.0000", "300.0000"]}]


def test_quote_rows_nested_and_flat():
    assert kill.quote_rows(_qcall([("a", "1", "2")])["result"]) == [{"instrument_id": "a", "bid_price": "1", "ask_price": "2"}]
    assert kill.quote_rows(_qcall([("a", "1", "2")], nested=False)["result"])[0]["bid_price"] == "1"
    assert kill.quote_rows({"unparsed": "x"}) == []


def test_in_window():
    assert kill.in_window("2026-12-09T15:30:00Z") and kill.in_window("2026-12-09T20:30:00Z")
    assert kill.in_window(IN_WIN)
    assert not kill.in_window("2026-12-09T15:29:59.999Z") and not kill.in_window("2026-12-09T20:30:00.001Z")
    assert not kill.in_window("2026-12-10T16:00:00Z") and not kill.in_window(None)
    assert not kill.in_window("2026-12-09T16:00:00")          # no zone: refused


def test_snapshot_strike_rule_window_and_duplicates():
    calls = [
        _acall("TSLA", 430.0, []),                                         # nearest candidate not listed
        _acall("TSLA", 432.5, _legs("TSLA", 432.5)),
        _acall("STX", 301.0, _legs("STX", 301.0)),
        _qcall([("TSLAc432.5", "9.90", "10.10")], ts="2026-12-09T15:00:00Z", tid="early"),   # before the window
        _qcall([("TSLAc432.5", "9.80", "10.20"), ("TSLAp432.5", "9.95", "10.05")], tid="q1"),
        _qcall([("TSLAc432.5", "1.00", "9.00")], tid="dup"),             # a repeat: the first in-window quote counts
        _qcall([("STXc301.0", "1.00", "1.20"), ("STXp301.0", "0", "1.20")], tid="q2"),     # no bid on the put
    ]
    s = kill.snapshot(calls, SNAP)
    assert s["TSLA"]["status"] == "ok" and s["TSLA"]["strike"] == "432.5000"
    assert s["TSLA"]["half_spread"] == pytest.approx((0.4 / 20 + 0.1 / 20) / 2)
    assert s["STX"]["status"] == "no_quote" and s["STX"]["strike"] == "301.0000"
    # a missing lookup stops the walk: TSLA's 430 never looked up -> unchecked
    s2 = kill.snapshot(calls[1:], SNAP)
    assert s2["TSLA"] == {"status": "unchecked", "next_candidate": "430.0000"}
    # without the window every quote counts in transcript order: the early quote is then the first
    s3 = kill.snapshot(calls, SNAP, window=None)
    assert s3["TSLA"]["half_spread"] == pytest.approx((0.2 / 20 + 0.1 / 20) / 2)
    # expired-state lookups do not count for the snapshot
    exp_only = [dict(c, input={**c["input"], "state": "expired"}) if c["tool"] == "get_option_instruments" else c
                for c in calls]
    assert kill.snapshot(exp_only, SNAP)["TSLA"]["status"] == "unchecked"
    # every candidate looked up and none listed
    assert kill.snapshot([_acall("STX", 301.0, []), _acall("STX", 300.0, [])], SNAP[1:])["STX"] == {"status": "not_listed"}


def test_cost_fractions_floor_and_fallback():
    snap = {"TSLA": {"status": "ok", "half_spread": 0.001}, "STX": {"status": "ok", "half_spread": 0.09},
            "AAPL": {"status": "no_quote"}, "META": {"status": "not_listed"}}
    m = kill.cost_fractions(snap)
    assert m["TSLA"] == kill.COST_FLOOR                       # floored
    assert m["STX"] == pytest.approx(0.09)
    assert m["AAPL"] == m["META"] == m["CSCO"] == pytest.approx(0.09)   # missing -> widest seen
    assert set(m) == set(kill.NAMES)
    # no usable quote at all: nothing to take the widest of, so the read refuses (no silent 2.5%)
    with pytest.raises(RuntimeError):
        kill.cost_fractions({})
    with pytest.raises(RuntimeError):
        kill.cost_fractions({"TSLA": {"status": "no_quote"}, "STX": {"status": "not_listed"}})


# ---------------------------------------------------------------- review fixes (KT1 code review, 12-09)

def _saved_notice(path):
    return f"Error: result exceeds maximum allowed tokens. Output has been saved to {path}"


def test_parse_result_follows_saved_output(tmp_path):
    payload = {"data": {"results": [{"quote": {"instrument_id": "a", "bid_price": "1", "ask_price": "2"}}]}}
    plain = tmp_path / "plain.txt"
    plain.write_text(json.dumps(payload))
    parts = tmp_path / "parts.txt"
    parts.write_text(json.dumps([{"type": "text", "text": json.dumps(payload)}]))
    for p in (plain, parts):
        r = kill.parse_result(_saved_notice(p))
        assert r["data"] == payload["data"] and r["saved_file"] == str(p) and len(r["saved_sha256"]) == 64
        assert kill.quote_rows(r)[0]["instrument_id"] == "a"
    with pytest.raises(FileNotFoundError):
        kill.parse_result(_saved_notice(tmp_path / "gone.txt"))
    junk = tmp_path / "junk.txt"
    junk.write_text("not json")
    assert "unparsed" in kill.parse_result(_saved_notice(junk))
    assert kill.parse_result("plain words") == {"unparsed": "plain words"}


def test_transcript_calls_reads_a_saved_result(tmp_path):
    payload = {"data": {"instruments": [_ins("XYZ", "2024-02-16", 101.0, "call", "c")]}}
    saved = tmp_path / "toolu_big.txt"
    saved.write_text(json.dumps(payload))
    lines = [
        {"message": {"content": [{"type": "tool_use", "id": "t1", "name": "mcp__Robinhood__get_option_instruments",
                                  "input": {"chain_symbol": "XYZ"}}]}},
        {"timestamp": "2026-12-09T16:00:00Z",
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": _saved_notice(saved)}]}},
    ]
    p = tmp_path / "agent.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (c,) = kill.transcript_calls(p)
    assert c["result"]["data"] == payload["data"] and c["result"]["saved_file"] == str(saved)


def test_raw_ignores_bodies_without_data_and_unreturned_ids():
    throttle = {"tool": "get_option_instruments", "tool_use_id": "x",
                "input": {"chain_symbol": "XYZ", "expiration_dates": "2024-02-16", "strike_price": "101.0000",
                          "state": "expired"},
                "result": {"detail": "Request was throttled."}}
    raw = kill.Raw([throttle])
    assert raw.errors == 1 and raw.leg_ids("XYZ", "2024-02-16", 101.0) is None   # still unchecked
    r = kill.choose(raw, TASK)
    assert r["status"] == "unchecked" and r["next_candidate"] == "101.0000"
    # a bars call answered with a throttle body covers nothing
    legs = _icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ", "2024-02-16", 101.0, "call", "c"),
                                                _ins("XYZ", "2024-02-16", 101.0, "put", "p")])
    bad_bars = dict(_hcall(["c", "p"], "2024-01-18", "2024-01-20", {}), result={"detail": "Request was throttled."})
    r = kill.choose(kill.Raw([legs, bad_bars]), TASK)
    assert r["status"] == "unchecked" and r["need_bars"] == ["c", "p"]
    # a bars result that leaves out one requested id covers only the ids it returned
    partial = _hcall(["c"], "2024-01-18", "2024-01-20",
                     {"c": [("2024-01-18", 2.0, False), ("2024-01-19", 2.1, False)]})
    partial["input"]["instrument_ids"] = ["c", "p"]
    raw = kill.Raw([legs, partial])
    assert raw.real("c", "2024-01-18") is True and raw.real("p", "2024-01-18") is None
    assert kill.choose(raw, TASK)["status"] == "unchecked"
    h = kill.collection_health([legs, partial, throttle, dict(throttle, is_error=True, tool_use_id="y")])
    assert h == {"calls": 4, "unanswered": 2, "is_error": 1, "unparsed": 0, "results_saved_to_file": 0}


def test_snapshot_first_quote_is_by_time_not_file_order():
    late = _qcall([("TSLAc432.5", "1.00", "9.00"), ("TSLAp432.5", "1.00", "9.00")],
                  ts="2026-12-09T19:00:00Z", tid="late")
    early = _qcall([("TSLAc432.5", "9.90", "10.10"), ("TSLAp432.5", "9.90", "10.10")],
                   ts="2026-12-09T16:00:00Z", tid="early")
    calls = [_acall("TSLA", 430.0, []), _acall("TSLA", 432.5, _legs("TSLA", 432.5)), late, early]
    s = kill.snapshot(calls, SNAP[:1])
    assert s["TSLA"]["half_spread"] == pytest.approx(0.2 / 20)


def test_snapshot_health_counts_failures():
    bad = dict(_qcall([("a", "1", "2")], tid="bad"), result={"unparsed": "x"})
    err = dict(_qcall([("a", "1", "2")], tid="err"), is_error=True)
    early = _qcall([("a", "1", "2")], ts="2026-12-09T15:00:00Z", tid="early")
    look = dict(_acall("TSLA", 430.0, []), result={"detail": "throttled"})
    h = kill.snapshot_health([_qcall([("a", "1", "2")]), bad, err, early, look])
    assert h == {"quote_calls": 4, "quote_calls_in_window": 3, "quote_calls_in_window_failed": 2,
                 "results_saved_to_file": 0, "lookups_failed": 1}


def _close_panel():
    days = pd.bdate_range("2024-01-02", "2024-03-29")
    close = pd.DataFrame({"XYZ": np.linspace(100, 110, len(days))}, index=days)
    r = np.log(close).diff()
    earn = pd.DataFrame(False, index=days, columns=["XYZ"])
    return close, r, earn


def _rec(expiry="2024-02-16", signal="2024-01-18", trade="2024-01-19", close=None):
    s = float(close.loc[signal, "XYZ"])
    return {"status": "ok", "name": "XYZ", "expiry": expiry, "signal_date": signal, "trade_date": trade,
            "spot_signal": s, "strike": kill.kstr(round(s)), "call_signal": 3.0, "put_signal": 3.0,
            "call_trade": 3.1, "put_trade": 2.9}


def test_pairs_drop_reasons_and_secondary_only_returns():
    close, r, earn = _close_panel()
    stilde = lambda h: pd.DataFrame({"XYZ": 0.02 * np.sqrt(h)}, index=close.index)
    cost = {"XYZ": 0.01}
    rec = _rec(close=close)
    df, excl = kill.pairs([rec], close, r, stilde, 1.0, earn, cost)
    assert len(df) == 1 and excl == {} and np.isfinite(df.loc[0, "net"]) and np.isfinite(df.loc[0, "rv_tot"])
    # no expiry close: dropped and counted, never a silent NaN
    c2 = close.copy()
    c2.loc["2024-02-16", "XYZ"] = np.nan
    df, excl = kill.pairs([rec], c2, r, stilde, 1.0, earn, cost)
    assert len(df) == 0 and excl == {"no_stock_close": 1}
    # no forecast: dropped as no_forecast
    nan_st = lambda h: pd.DataFrame({"XYZ": np.nan}, index=close.index)
    assert kill.pairs([rec], close, r, nan_st, 1.0, earn, cost)[1] == {"no_forecast": 1}
    # a missing daily return only blanks RV_tot (secondary); the pair stays in the sample
    r2 = r.copy()
    r2.loc["2024-02-01", "XYZ"] = np.nan
    df, excl = kill.pairs([rec], close, r2, stilde, 1.0, earn, cost)
    assert len(df) == 1 and excl == {} and np.isnan(df.loc[0, "rv_tot"]) and np.isfinite(df.loc[0, "net"])
    # a record that is not ok is counted under its status
    assert kill.pairs([{**rec, "status": "not_listed_at_signal"}], close, r, stilde, 1.0, earn, cost)[1] == \
        {"not_listed_at_signal": 1}


def test_primary_counts_only_months_with_a_rank_correlation():
    df = _panel(4, beta=0.5, months=kill.MIN_MONTHS)
    flat = df["month"] == "m00"
    df.loc[flat, "net"] = 0.0                                    # a month with a constant outcome: rho undefined
    out = kill.primary(df)
    assert out["months_with_enough_pairs"] == kill.MIN_MONTHS and out["months"] == kill.MIN_MONTHS - 1
    assert out["inconclusive"] and not out["pass"]


def test_within_month_hilo_counts_only_the_months_used():
    df = pd.DataFrame({"month": ["a"] * 4 + ["b"] * 3, "hi": [True, False, True, False, True, True, True],
                       "net": [1.0, 0.0, 1.0, 0.0, 5.0, 5.0, 5.0]})
    out = kill.within_month_hilo(df)
    assert out["n_hi"] == 2 and out["n_lo"] == 2 and out["months"] == 1


def test_boot_mean_resolves_b_at_call_time(monkeypatch):
    monkeypatch.setattr(kill, "B", 7)
    assert kill._boot_idx(3).shape == (7, 3)


def test_analyse_without_pairs_or_months_is_inconclusive():
    out = kill.analyse(pd.DataFrame())
    assert out["primary"]["inconclusive"] and not out["primary"]["pass"]
    # too few months for any monthly secondary: the secondaries cannot block the decision
    rows = [{"name": f"N{i}", "month": "2024-03", "period": "dev", "x": 0.1 * i, "x_same_day": 0.1 * i,
             "net": 0.05 * i, "net_zero": 0.05 * i, "net_2x": 0.05 * i, "net_hvol": 0.05 * i, "rv_tot": 0.1,
             "iv_tot": 0.1, "st_tot": 0.1, "iv": 0.3, "f": 0.01, "parity_resid": 0.0,
             "earnings_in_life": False} for i in range(3)]
    out = kill.analyse(pd.DataFrame(rows))
    assert out["primary"]["inconclusive"] and "describe_all" in out


def test_describe_reports_the_declared_fields():
    df = pd.DataFrame({"name": ["A", "B", "C"], "month": ["m"] * 3, "earnings_in_life": [False] * 3,
                       "iv": [0.3] * 3, "rv_tot": [0.1] * 3, "iv_tot": [0.1] * 3, "x": [0.0] * 3,
                       "net": [-1.0, -0.9, 0.5], "f": [0.01] * 3, "parity_resid": [-0.02, -0.01, 0.03]})
    d = kill.describe(df)
    assert d["share_losing_more_than_90pct"] == pytest.approx(1 / 3)      # -0.9 exactly is not "more than"
    assert d["median_parity_resid"] == pytest.approx(-0.01) and d["median_abs_parity_resid"] == pytest.approx(0.02)


def test_check_lock_requires_exactly_the_five_files(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for p in kill.LOCK_FILES:
        (raw / p.name).write_text(p.name)
    monkeypatch.setattr(kill, "RAW", raw)
    lock = tmp_path / "inputs_lock.json"
    monkeypatch.setattr(kill, "LOCK", lock)
    monkeypatch.setattr(kill, "ROOT", tmp_path)
    full = {p.name: kill.sha256(raw / p.name) for p in kill.LOCK_FILES}
    lock.write_text(json.dumps({"sha256": {k: v for k, v in full.items() if k != kill.QUOTES.name}}))
    with pytest.raises(RuntimeError, match="exactly"):
        kill.check_lock()
    lock.write_text(json.dumps({"sha256": full}))
    with pytest.raises(RuntimeError, match="declared"):          # the dummy task list is not the declared one
        kill.check_lock()
    monkeypatch.setattr(kill, "TASKS_SHA256", full[kill.TASKS.name])
    monkeypatch.setattr(kill, "ACTIONS_SHA256", full[kill.ACTIONS.name])
    assert kill.check_lock() == full
    (raw / kill.CALLS.name).write_text("changed")
    with pytest.raises(RuntimeError, match="differ"):
        kill.check_lock()


def test_declared_hashes_match_the_committed_configs():
    root = kill.ROOT
    v2 = json.loads((root / "config" / "trading_v2_inputs.json").read_text())["sha256"]
    assert v2["earnings_calendar.json"] == kill.CALENDAR_SHA256
    pro = json.loads((root / "config" / "trading_prospective.json").read_text())["committed_inputs_sha256"]
    assert pro["outputs/trading/sizing_calibration.json"] == kill.KAPPA_FILE_SHA256
    text = (root / "research" / "options" / "KILL_TEST.md").read_text()
    assert kill.TASKS_SHA256 in text and kill.ACTIONS_SHA256 in text and "0.9516" in text


def test_reads_are_counted_and_reruns_keep_the_first_result(tmp_path, monkeypatch):
    monkeypatch.setattr(kill, "OUT", tmp_path)
    monkeypatch.setattr(kill, "RUNLOG", tmp_path / "KILL_RUNLOG.md")
    monkeypatch.setattr(kill, "RESULT", tmp_path / "kill_result.json")
    assert kill.prior_reads() == 0 and kill.output_paths()[0].name == "kill_result.json"
    kill._runlog("read started | first read | abc")             # a read that crashed after its start
    assert kill.prior_reads() == 1
    with pytest.raises(RuntimeError, match="already been read"):
        kill.main()
    (tmp_path / "kill_result.json").write_text("{}")
    assert kill.output_paths() == (tmp_path / "kill_result_r1.json", tmp_path / "kill_pairs_r1.csv")
    (tmp_path / "kill_result_r1.json").write_text("{}")
    assert kill.output_paths()[0].name == "kill_result_r2.json"


def test_snapshot_tasks_follow_the_candidate_rule():
    t = kill.build_snapshot_tasks({n: 211.88 for n in kill.NAMES})
    assert [x["name"] for x in t] == list(kill.NAMES)
    assert t[0]["candidates"][:4] == ["212.0000", "212.5000", "210.0000", "215.0000"]
    assert t[0]["expiry"] == EXP and t[0]["close_date"] == kill.SNAP_CLOSE_DATE


def _panel(seed, beta, months=34, n=20):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(months):
        common = rng.normal(0, 0.5)
        x = rng.normal(0, 0.2, n)
        net = common + beta * (x / 0.2) * 0.3 + rng.standard_t(3, n) * 0.6
        for i in range(n):
            rows.append({"month": f"m{m:02d}", "name": f"N{i}", "x": x[i], "net": net[i]})
    return pd.DataFrame(rows)


def test_primary_detects_a_signal_and_ignores_the_regime(monkeypatch):
    monkeypatch.setattr(kill, "B", 2000)
    hit = kill.primary(_panel(1, beta=0.5))
    assert hit["P1"] and hit["P1_rank_correlation"]["estimate"] > 0.1
    # a pure regime effect (all straddles pay in some months) is not a signal
    df = _panel(2, beta=0.0)
    df["net"] += np.where(df["month"] < "m17", 1.0, -0.5)
    assert abs(kill.primary(df)["P1_rank_correlation"]["estimate"]) < 0.1


def test_primary_false_positive_rate_is_near_alpha(monkeypatch):
    monkeypatch.setattr(kill, "B", 999)
    ps = [kill.primary(_panel(100 + s, beta=0.0))["P1_rank_correlation"]["p_one_sided"] for s in range(60)]
    assert 0.0 <= np.mean(np.array(ps) < 0.05) <= 0.15


def test_primary_inconclusive_with_too_few_months():
    out = kill.primary(_panel(3, beta=0.5, months=kill.MIN_MONTHS - 1))
    assert out["inconclusive"] and not out["pass"]


def test_monthly_terciles():
    df = pd.DataFrame({"month": ["a"] * 9, "x": range(9), "net": [0, 0, 0, 1, 1, 1, 5, 5, 5]})
    m = kill.monthly(df)
    assert m.loc[0, "k"] == 3 and m.loc[0, "top"] == 5 and m.loc[0, "bottom"] == 0 and m.loc[0, "rho"] > 0.9


def test_boot_mean_null_centred_p():
    out = kill.boot_mean(np.full(30, 0.2) + np.random.default_rng(0).normal(0, 0.01, 30), B_=999)
    assert out["p_one_sided"] < 0.01
    out = kill.boot_mean(np.random.default_rng(1).normal(0, 1, 30), B_=999)
    assert 0.0 < out["p_one_sided"] <= 1.0


# ---------------------------------------------------------------- amendment 1 (P1b, stale trade-day prints)

def _named_panel(seed, beta=0.0, months=34, n=30, per=20, sx=0.5, sy=0.2):
    """Months of `per` names drawn from n, with persistent name effects in x (share sx of its variance)
    and in net (share sy), independent of each other, so the null holds unless beta > 0. Some nets are
    exactly -1 (ties)."""
    rng = np.random.default_rng(seed)
    u, v = rng.normal(size=n), rng.normal(size=n)
    rows = []
    for m in range(months):
        names = rng.choice(n, per, replace=False)
        common = rng.normal(0, 0.5)
        x = np.sqrt(sx) * u[names] + np.sqrt(1 - sx) * rng.normal(size=per)
        net = common + np.sqrt(sy) * v[names] + np.sqrt(1 - sy) * rng.standard_t(4, per) / np.sqrt(2) + beta * x
        net = np.where(rng.random(per) < 0.1, -1.0, net)
        rows += [{"month": f"m{m:02d}", "name": f"N{i}", "x": x[j], "net": net[j]} for j, i in enumerate(names)]
    return pd.DataFrame(rows)


def test_p1b_estimate_is_p1s_weighted_mean_with_ties():
    d = _named_panel(1)
    m = kill.monthly(d)
    p1 = kill.boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy(), B_=9)["estimate"]
    out = kill.p1b_two_way(d)
    assert out["estimate"] == pytest.approx(p1, abs=1e-12)
    assert out["months"] == len(m) and out["names"] == d["name"].nunique() and out["dof"] == min(len(m), 30) - 1
    assert out["v_two_way"] == pytest.approx(out["v_month"] + out["v_name"] - out["v_pair"])
    assert out["se"] ** 2 == pytest.approx(max(out["v_two_way"], out["v_month"], out["v_name"]))


def test_p1b_holds_its_size_under_name_effects_where_the_month_bootstrap_does_not(monkeypatch):
    monkeypatch.setattr(kill, "B", 499)
    R = 200
    boot = two = 0
    for s in range(R):
        d = _named_panel(1000 + s)
        m = kill.monthly(d)
        b = kill.boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy())
        t = kill.p1b_two_way(d)
        boot += b["estimate"] > 0 and b["p_one_sided"] < 0.05
        two += t["estimate"] > 0 and t["p_one_sided"] < 0.05
    assert two / R <= 0.09                 # near the nominal 5% (binomial s.d. about 1.5 points)
    assert boot / R > two / R              # the month-only bootstrap passes false effects more often


def test_p1b_detects_a_real_effect_and_needs_months_with_a_defined_rho():
    assert kill.p1b_two_way(_named_panel(7, beta=0.25, sx=0.3, sy=0.1))["p_one_sided"] < 0.05
    d = _named_panel(8, months=3)
    d.loc[d["month"] == "m00", "net"] = 0.0          # rho undefined: the month is dropped, as in P1
    assert kill.p1b_two_way(d)["months"] == 2
    assert kill.p1b_two_way(d.iloc[:0]) == {"months": 0}


def test_primary_pass_needs_p1b(monkeypatch):
    monkeypatch.setattr(kill, "B", 999)
    out = kill.primary(_named_panel(9, beta=0.3, sx=0.3, sy=0.1).assign(net=lambda f: f["net"] + 1.0))
    assert out["P1"] and out["P1b"] and out["pass"] == (out["P1"] and out["P1b"] and out["P2"] and out["P3"])
    monkeypatch.setattr(kill, "p1b_two_way", lambda df: {"estimate": 0.1, "p_one_sided": 0.2})
    out = kill.primary(_named_panel(9, beta=0.3, sx=0.3, sy=0.1).assign(net=lambda f: f["net"] + 1.0))
    assert out["P1"] and not out["P1b"] and not out["pass"]


def _bar(day, o, h, l, c, **kw):
    return {"begins_at": f"{day}T00:00:00Z", "open_price": str(o), "high_price": str(h), "low_price": str(l),
            "close_price": str(c), **kw}


def test_carry_flags_only_carried_forward_bars():
    raw = kill.Raw([])
    s, t = "2024-01-18", "2024-01-19"
    raw.bars = {
        "same_close": {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.3, 3.5, 3.1, 3.2)},   # a new session, same close
        "whole": {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.0, 3.4, 2.9, 3.2)},        # the whole bar repeated
        "flat": {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.2, 3.2, 3.2, 3.2)},         # one price, yesterday's close
        "flat_new": {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.6, 3.6, 3.6, 3.6)},     # one trade at a new price
        "traded": {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.0, 3.4, 2.9, 3.2, volume=5)},
    }
    assert raw.carry("same_close", s, t) == {"same_close": True, "repeat": False}
    assert raw.carry("whole", s, t) == {"same_close": True, "repeat": True}
    assert raw.carry("flat", s, t) == {"same_close": True, "repeat": True}
    assert raw.carry("flat_new", s, t) == {"same_close": False, "repeat": False}
    assert raw.carry("traded", s, t) == {"same_close": False, "repeat": False}
    rec = {"call_carry": raw.carry("whole", s, t), "put_carry": raw.carry("flat_new", s, t)}
    assert kill.stale_trade_day(rec) and kill.equal_close(rec)
    rec = {"call_carry": raw.carry("same_close", s, t), "put_carry": raw.carry("flat_new", s, t)}
    assert not kill.stale_trade_day(rec) and kill.equal_close(rec)
    assert not kill.stale_trade_day({}) and not kill.equal_close({})


def test_pairs_exclude_carried_forward_bars_and_flag_equal_closes():
    close, r, earn = _close_panel()
    stilde = lambda h: pd.DataFrame({"XYZ": 0.02 * np.sqrt(h)}, index=close.index)
    base = _rec(close=close)
    rec = {**base, "put_carry": {"same_close": True, "repeat": True}}
    df, excl = kill.pairs([rec], close, r, stilde, 1.0, earn, {"XYZ": 0.01})
    assert len(df) == 0 and excl == {"stale_trade_day": 1}
    rec = {**base, "put_carry": {"same_close": True, "repeat": False}}
    df, excl = kill.pairs([rec], close, r, stilde, 1.0, earn, {"XYZ": 0.01})
    assert len(df) == 1 and excl == {} and bool(df.loc[0, "equal_close"])
    calls = [_icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ", "2024-02-16", 101.0, "call", "c"),
                                                 _ins("XYZ", "2024-02-16", 101.0, "put", "p")]),
             _hcall(["c", "p"], "2024-01-18", "2024-01-20",
                    {"c": [("2024-01-18", 2.0, False), ("2024-01-19", 2.1, False)],
                     "p": [("2024-01-18", 2.0, False), ("2024-01-19", 2.0, False)]})]
    r_ = kill.choose(kill.Raw(calls), TASK)
    # the test helper's bars carry only a close: equal closes, no open/high/low to compare
    assert r_["status"] == "ok" and r_["call_carry"] == {"same_close": False, "repeat": False}
    assert r_["put_carry"] == {"same_close": True, "repeat": False}
