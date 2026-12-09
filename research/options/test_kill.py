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
    assert out["labels"]["name_driven"] is None and out["labels"]["equal_close_sensitive"] is None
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


# ---------------------------------------------------------------- amendment 1 (reported only: S10-S12, labels)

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


def test_two_way_t_estimate_is_p1s_weighted_mean_with_ties():
    d = _named_panel(1)
    m = kill.monthly(d)
    p1 = kill.boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy(), B_=9)["estimate"]
    out = kill.two_way_t(d)
    assert out["estimate"] == pytest.approx(p1, abs=1e-12) and kill.p1_estimate(d) == pytest.approx(p1, abs=1e-12)
    assert out["months"] == len(m) and out["names"] == d["name"].nunique() and out["dof"] == min(len(m), 30) - 1
    assert out["v_two_way"] == pytest.approx(out["v_month"] + out["v_name"] - out["v_pair"])
    assert out["se"] ** 2 == pytest.approx(max(out["v_two_way"], out["v_month"], out["v_name"]))
    assert out["se_ratio_to_month_only"] == pytest.approx(out["se"] / np.sqrt(out["v_month"]))
    assert out["se_ratio_to_month_only"] >= 1.0          # the floored s.e. is never below the month-only one


def test_two_way_t_variance_matches_an_independent_sandwich():
    """S11's variance recomputed without kill's helpers: scipy ranks, cluster sums by label, G/(G - 1)."""
    from scipy import stats
    d = _named_panel(4, months=8, n=10, per=7)
    rows = []
    for m, g in d.groupby("month"):
        n = len(g)
        rx, ry = stats.rankdata(g["x"].to_numpy()), stats.rankdata(g["net"].to_numpy())
        zx, zy = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
        rows += [(m, nm, (n - 1) / n, a, b) for nm, a, b in zip(g["name"], zx, zy)]
    t = pd.DataFrame(rows, columns=["month", "name", "w", "zx", "zy"])
    X, y, w = t["zx"].to_numpy(), t["zy"].to_numpy(), t["w"].to_numpy()
    H = float(np.sum(w * X * X))
    beta = float(np.sum(w * X * y)) / H
    u = w * X * (y - beta * X)

    def V(labels):
        codes, uniq = pd.factorize(labels)
        S = np.bincount(codes, weights=u, minlength=len(uniq))
        return len(uniq) / (len(uniq) - 1) * float(np.sum(S ** 2)) / H ** 2

    vm, vn, vp = V(t["month"].to_numpy()), V(t["name"].to_numpy()), V((t["month"] + "|" + t["name"]).to_numpy())
    v = max(vm + vn - vp, vm, vn)
    dof = min(t["month"].nunique(), t["name"].nunique()) - 1
    out = kill.two_way_t(d)
    assert out["estimate"] == pytest.approx(beta, abs=1e-12)
    for k, want in (("v_month", vm), ("v_name", vn), ("v_pair", vp)):
        assert out[k] == pytest.approx(want, rel=1e-10)
    assert out["se"] == pytest.approx(np.sqrt(v), rel=1e-10) and out["dof"] == dof
    assert out["p_one_sided"] == pytest.approx(stats.t.sf(beta / np.sqrt(v), dof), rel=1e-8)
    assert out["se_ratio_unfloored"] == pytest.approx(np.sqrt((vm + vn - vp) / vm), rel=1e-10)


def test_reported_checks_hold_their_size_under_name_effects(monkeypatch):
    """Why S11 and S6 are reported: with lasting name effects in both x and net, P1's month bootstrap
    passes a null effect too often, while the two-way t and the within-name S6 stay near 5%."""
    monkeypatch.setattr(kill, "B", 499)
    R = 200
    boot = two = s6 = 0
    for s in range(R):
        d = _named_panel(1000 + s)
        m = kill.monthly(d)
        b = kill.boot_mean(m["rho"].to_numpy(), (m["n"] - 1).to_numpy())
        t = kill.two_way_t(d)
        mn = kill.monthly(kill.demean_by_name(d))
        w = kill.boot_mean(mn["rho"].to_numpy(), (mn["n"] - 1).to_numpy())
        boot += b["estimate"] > 0 and b["p_one_sided"] < 0.05
        two += t["estimate"] > 0 and t["p_one_sided"] < 0.05
        s6 += w["estimate"] > 0 and w["p_one_sided"] < 0.05
    assert two / R <= 0.09 and s6 / R <= 0.10      # near the nominal 5% (binomial s.d. about 1.5 points)
    assert boot / R > two / R                      # the month-only bootstrap passes false effects more often


def test_two_way_t_detects_a_real_effect_and_needs_months_with_a_defined_rho():
    assert kill.two_way_t(_named_panel(7, beta=0.25, sx=0.3, sy=0.1))["p_one_sided"] < 0.05
    d = _named_panel(8, months=3)
    d.loc[d["month"] == "m00", "net"] = 0.0          # rho undefined: the month is dropped, as in P1
    assert kill.two_way_t(d)["months"] == 2
    assert kill.two_way_t(d.iloc[:0]) == {"months": 0}


def test_primary_pass_is_p1_p2_p3_only(monkeypatch):
    """Amendment 1 changes no decision: the reported checks cannot turn a pass into a fail."""
    monkeypatch.setattr(kill, "B", 999)
    df = _named_panel(9, beta=0.3, sx=0.3, sy=0.1).assign(net=lambda f: f["net"] + 1.0)
    out = kill.primary(df)
    assert out["P1"] and out["P2"] and out["P3"] and out["pass"]
    assert not any(k.startswith("P1b") for k in out)
    monkeypatch.setattr(kill, "two_way_t", lambda *a, **k: {"estimate": 0.1, "p_one_sided": 0.9})
    monkeypatch.setattr(kill, "name_bootstrap", lambda *a, **k: {"estimate": 0.1, "p_one_sided": 0.9})
    assert kill.primary(df)["pass"]


def test_ranks_with_copies_match_the_expanded_sample():
    rng = np.random.default_rng(3)
    for trial in range(40):
        n = int(rng.integers(3, 12))
        x = rng.normal(size=n)
        y = np.where(rng.random(n) < 0.3, -1.0, rng.normal(size=n))     # ties between different pairs
        x[0] = x[1] if trial % 2 else x[0]                                 # and sometimes in x
        c = rng.integers(0, 3, size=(5, n)).astype(float)
        got = kill._weighted_corr(kill._ranks_with_copies(x, c), kill._ranks_with_copies(y, c), c)
        for b in range(5):
            k = c[b].astype(int)
            want = kill._spearman(np.repeat(x, k), np.repeat(y, k)) if k.sum() > 1 else float("nan")
            assert (np.isnan(got[b]) and np.isnan(want)) or got[b] == pytest.approx(want, abs=1e-12)


def test_name_bootstrap_matches_p1_and_reports_ranges():
    d = _named_panel(11, beta=0.25, sx=0.3, sy=0.1)
    out = kill.name_bootstrap(d, B_=999)
    assert out["estimate"] == pytest.approx(kill.p1_estimate(d), abs=1e-12)
    assert out["p_one_sided"] < 0.05 and out["names"] == d["name"].nunique()
    assert out["replicates_without_a_countable_month"] == 0
    lm, ln = out["leave_one_month_out"], out["leave_one_name_out"]
    assert lm["min"] <= out["estimate"] <= lm["max"]               # a weighted mean lies inside its leave-one-out range
    assert np.isfinite(ln["min"]) and ln["min_without"] in set(d["name"])
    # one replicate drawn by hand: the same draw as the code's, expanded and scored with P1's own functions
    G = d["name"].nunique()
    names = sorted(d["name"].unique())
    idx = kill._boot_idx(G, 3, 0)[1]
    big = pd.concat([d[d["name"] == names[i]] for i in idx])
    by_hand = kill.p1_estimate(big)
    counts = np.bincount(idx, minlength=G)
    pos = {nm: i for i, nm in enumerate(names)}
    num = den = 0.0
    for _, g in d.groupby("month"):
        c = counts[g["name"].map(pos).to_numpy()][None, :].astype(float)
        r = kill._weighted_corr(kill._ranks_with_copies(g["x"].to_numpy(float), c),
                                kill._ranks_with_copies(g["net"].to_numpy(float), c), c)[0]
        N = c.sum()
        if N >= kill.MIN_PAIRS and np.isfinite(r):
            num, den = num + (N - 1) * r, den + (N - 1)
    assert num / den == pytest.approx(by_hand, abs=1e-12)
    assert kill.name_bootstrap(d.iloc[:0], B_=9)["names"] == 0


def test_name_bootstrap_p_counts_only_replicates_with_a_countable_month():
    """Small months: some replicates have no month with 6 pairs. p uses the others only, and every
    replicate matches a brute-force expansion scored with P1's own functions."""
    rng = np.random.default_rng(5)
    rows = [{"month": f"m{m}", "name": f"N{i}", "x": rng.normal(), "net": rng.normal()}
            for m in range(3) for i in rng.choice(10, 6, replace=False)]
    d = pd.DataFrame(rows)
    B_ = 300
    out = kill.name_bootstrap(d, B_=B_)
    names = sorted(d["name"].unique())
    dstar = np.array([kill.p1_estimate(pd.concat([d[d["name"] == names[i]] for i in row]))
                      for row in kill._boot_idx(len(names), B_, 0)])
    fin = np.isfinite(dstar)
    d0 = kill.p1_estimate(d)
    assert out["replicates_without_a_countable_month"] == int((~fin).sum()) > 0
    assert out["p_one_sided"] == pytest.approx((1 + np.sum(dstar[fin] - d0 >= d0)) / (1 + fin.sum()))
    assert out["se"] == pytest.approx(np.std(dstar[fin], ddof=1))


def test_labels_never_decide_and_need_their_inputs():
    no = kill.labels({"pass": False}, {})
    assert no["name_driven"] is None and no["equal_close_sensitive"] is None and no["equal_close_reduced_sample"] is None
    sec = {"S6_within_name_rank_correlation": {"estimate": 0.05}, "S11_two_way_cluster_t": {"p_one_sided": 0.01},
           "S12_name_bootstrap": {"p_one_sided": 0.02},
           "S10_equal_close_pairs": {"equal_close_one_leg": 2, "equal_close_both_legs": 0,
                                     "without_equal_close_pairs": {"pass": True}}}
    out = kill.labels({"pass": True}, sec)
    assert out["name_driven"] is False and out["equal_close_sensitive"] is False
    assert out["equal_close_reduced_sample"] == "pass"
    for k, v in (("S6_within_name_rank_correlation", {"estimate": -0.01}), ("S11_two_way_cluster_t", {"p_one_sided": 0.2}),
                 ("S12_name_bootstrap", {"p_one_sided": 0.05})):
        assert kill.labels({"pass": True}, {**sec, k: v})["name_driven"] is True
    assert kill.labels({"pass": True}, {**sec, "S12_name_bootstrap": {"error": "x"}})["name_driven"] is None
    # a trigger that fires is enough, even when another input is missing or failed
    s12_failed = {**sec, "S12_name_bootstrap": {"error": "x"}}
    assert kill.labels({"pass": True}, {**s12_failed, "S6_within_name_rank_correlation": {"estimate": -0.02}})["name_driven"] is True
    assert kill.labels({"pass": True}, {**s12_failed, "S11_two_way_cluster_t": {"p_one_sided": 0.30}})["name_driven"] is True
    assert kill.labels({"pass": True}, {**sec, "S11_two_way_cluster_t": {"p_one_sided": float("nan")},
                                        "S6_within_name_rank_correlation": {"estimate": -0.02}})["name_driven"] is True
    assert kill.labels({"pass": True}, {**sec, "S11_two_way_cluster_t": {"p_one_sided": float("nan")}})["name_driven"] is None
    s10 = {**sec["S10_equal_close_pairs"], "without_equal_close_pairs": {"pass": False}}
    assert kill.labels({"pass": True}, {**sec, "S10_equal_close_pairs": s10})["equal_close_sensitive"] is True
    # an inconclusive reduced sample (fewer than 20 countable months) does not survive either, and says so
    s10i = {**s10, "without_equal_close_pairs": {"pass": False, "inconclusive": True}}
    lab = kill.labels({"pass": True}, {**sec, "S10_equal_close_pairs": s10i})
    assert lab["equal_close_sensitive"] is True and lab["equal_close_reduced_sample"] == "inconclusive"
    s10 = {**s10, "equal_close_one_leg": 0}                      # nothing flagged: nothing to be sensitive to
    assert kill.labels({"pass": True}, {**sec, "S10_equal_close_pairs": s10})["equal_close_sensitive"] is False
    assert kill.labels({"pass": True}, {**sec, "S10_equal_close_pairs": {"error": "x"}})["equal_close_sensitive"] is None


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
    no_vol = {"volume_reported": False}
    assert raw.carry("same_close", s, t) == {"same_close": True, "repeat": False, **no_vol}
    assert raw.carry("whole", s, t) == {"same_close": True, "repeat": True, **no_vol}
    assert raw.carry("flat", s, t) == {"same_close": True, "repeat": True, **no_vol}
    assert raw.carry("flat_new", s, t) == {"same_close": False, "repeat": False, **no_vol}
    assert raw.carry("traded", s, t) == {"same_close": False, "repeat": False, "volume_reported": True}
    rec = {"call_carry": raw.carry("whole", s, t), "put_carry": raw.carry("flat_new", s, t)}
    assert kill.carry_flags(rec) == {"equal_close_legs": 1, "carried_forward": True, "volume_reported_legs": 0}
    rec = {"call_carry": raw.carry("same_close", s, t), "put_carry": raw.carry("whole", s, t)}
    assert kill.carry_flags(rec) == {"equal_close_legs": 2, "carried_forward": True, "volume_reported_legs": 0}
    rec = {"call_carry": raw.carry("same_close", s, t), "put_carry": raw.carry("traded", s, t)}
    assert kill.carry_flags(rec) == {"equal_close_legs": 1, "carried_forward": False, "volume_reported_legs": 1}
    assert kill.carry_flags({}) == {"equal_close_legs": 0, "carried_forward": False, "volume_reported_legs": 0}
    # an unreadable volume is reported as present but never counts as a trade, and never raises
    for bad in ("", "n/a", [1]):
        raw.bars["odd"] = {s: _bar(s, 3.0, 3.4, 2.9, 3.2), t: _bar(t, 3.0, 3.4, 2.9, 3.2, volume=bad)}
        assert raw.carry("odd", s, t) == {"same_close": True, "repeat": True, "volume_reported": True}


def test_pairs_keep_carried_forward_bars_and_flag_them():
    """Amendment 1 drops nothing: a carried-forward or equal-close pair stays in the primary sample."""
    close, r, earn = _close_panel()
    stilde = lambda h: pd.DataFrame({"XYZ": 0.02 * np.sqrt(h)}, index=close.index)
    base = _rec(close=close)
    rec = {**base, "put_carry": {"same_close": True, "repeat": True, "volume_reported": False}}
    df, excl = kill.pairs([rec], close, r, stilde, 1.0, earn, {"XYZ": 0.01})
    assert len(df) == 1 and excl == {} and bool(df.loc[0, "carried_forward"]) and df.loc[0, "equal_close_legs"] == 1
    df, excl = kill.pairs([base], close, r, stilde, 1.0, earn, {"XYZ": 0.01})
    assert len(df) == 1 and excl == {} and not df.loc[0, "carried_forward"] and df.loc[0, "equal_close_legs"] == 0
    calls = [_icall("XYZ", "2024-02-16", 101.0, [_ins("XYZ", "2024-02-16", 101.0, "call", "c"),
                                                 _ins("XYZ", "2024-02-16", 101.0, "put", "p")]),
             _hcall(["c", "p"], "2024-01-18", "2024-01-20",
                    {"c": [("2024-01-18", 2.0, False), ("2024-01-19", 2.1, False)],
                     "p": [("2024-01-18", 2.0, False), ("2024-01-19", 2.0, False)]})]
    r_ = kill.choose(kill.Raw(calls), TASK)
    # the test helper's bars carry only a close: equal closes, no open/high/low to compare
    assert r_["status"] == "ok" and r_["call_carry"] == {"same_close": False, "repeat": False, "volume_reported": False}
    assert r_["put_carry"] == {"same_close": True, "repeat": False, "volume_reported": False}


def _full_panel(seed, beta=0.25):
    """A synthetic pairs table with every column analyse() reads."""
    d = _named_panel(seed, beta=beta, sx=0.3, sy=0.1).assign(net=lambda f: f["net"] + 1.0)
    rng = np.random.default_rng(seed)
    n = len(d)
    return d.assign(
        x_same_day=d["x"] + rng.normal(0, 0.05, n), net_zero=d["net"] + 0.02, net_2x=d["net"] - 0.02,
        net_hvol=d["net"] - 0.03, rv_tot=np.exp(rng.normal(-2.5, 0.3, n)), iv_tot=np.exp(rng.normal(-2.5, 0.2, n)),
        st_tot=0.08, iv=0.4, f=0.01, parity_resid=0.0, earnings_in_life=rng.random(n) < 0.25,
        period=np.where(d["month"] < "m23", "dev", "2026"),
        equal_close_legs=np.where(rng.random(n) < 0.02, 1, 0), carried_forward=False, volume_reported_legs=0)


def test_analyse_reports_the_amendment_checks_without_changing_the_decision(monkeypatch):
    monkeypatch.setattr(kill, "B", 499)
    df = _full_panel(21)
    out = kill.analyse(df)
    sec = out["secondary"]
    assert "error" not in sec
    for k in ("S10_equal_close_pairs", "S11_two_way_cluster_t", "S12_name_bootstrap"):
        assert k in sec and "error" not in sec[k], (k, sec.get(k))
    s10 = sec["S10_equal_close_pairs"]
    ne = df[~df["earnings_in_life"]]
    assert s10["pairs"] == len(ne) and s10["equal_close_one_leg"] == int((ne["equal_close_legs"] == 1).sum())
    assert s10["without_equal_close_pairs"]["pairs"] == int(kill.monthly(ne[ne["equal_close_legs"] == 0])["n"].sum())
    assert sec["S11_two_way_cluster_t"]["estimate"] == pytest.approx(out["primary"]["P1_rank_correlation"]["estimate"])
    assert sec["S12_name_bootstrap"]["estimate"] == pytest.approx(out["primary"]["P1_rank_correlation"]["estimate"])
    assert set(out["labels"]) == {"name_driven", "equal_close_sensitive", "equal_close_reduced_sample", "note"}
    # a failing reported check is recorded in its own place and changes nothing else
    def boom(*a, **k):
        raise ValueError("boom")
    monkeypatch.setattr(kill, "name_bootstrap", boom)
    out2 = kill.analyse(df)
    assert out2["secondary"]["S12_name_bootstrap"] == {"error": "ValueError: boom"}
    assert "error" not in out2["secondary"]["S11_two_way_cluster_t"]
    assert out2["primary"]["pass"] == out["primary"]["pass"]
    if out2["primary"]["pass"]:
        assert out2["labels"]["name_driven"] is None


def test_amendment_checks_survive_a_failing_older_secondary(monkeypatch):
    monkeypatch.setattr(kill, "B", 199)
    df = _full_panel(22)
    def boom(*a, **k):
        raise IndexError("older secondary")
    monkeypatch.setattr(kill, "secondary", boom)
    out = kill.analyse(df)
    sec = out["secondary"]
    assert sec["error"] == "IndexError: older secondary"
    for k in ("S10_equal_close_pairs", "S11_two_way_cluster_t", "S12_name_bootstrap"):
        assert k in sec and "error" not in sec[k]
    assert "pass" in out["primary"] and "name_driven" in out["labels"]


def test_result_with_the_amendment_checks_writes_as_strict_json(tmp_path, monkeypatch):
    """The result is written after 'read started': every new field must serialise like the old ones."""
    monkeypatch.setattr(kill, "B", 199)
    res = kill.analyse(_full_panel(23))
    path = tmp_path / "r.json"
    kill.protocol.write_json(path, res)
    def no_constants(c):
        raise ValueError(f"non-standard JSON constant {c}")
    back = json.loads(path.read_text(), parse_constant=no_constants)
    assert {"S10_equal_close_pairs", "S11_two_way_cluster_t", "S12_name_bootstrap"} <= set(back["secondary"])
    assert set(back["labels"]) == {"name_driven", "equal_close_sensitive", "equal_close_reduced_sample", "note"}
