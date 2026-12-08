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
        {"message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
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


def test_cost_fractions_floor_and_fallback():
    q = [{"tool": "get_option_quotes", "result": {"data": {"results": [
        {"instrument_id": "c1", "bid_price": "9.90", "ask_price": "10.10"},
        {"instrument_id": "p1", "bid_price": "9.95", "ask_price": "10.05"},
        {"instrument_id": "c2", "bid_price": "1.00", "ask_price": "1.20"},
        {"instrument_id": "p2", "bid_price": "1.00", "ask_price": "1.20"}]}}}]
    m = kill.cost_fractions(q, {"c1": "TSLA", "p1": "TSLA", "c2": "STX", "p2": "STX"})
    assert m["TSLA"] == pytest.approx(max(kill.COST_FLOOR, (0.01 + 0.005) / 2))
    assert m["STX"] == pytest.approx(0.2 / 2.2)
    assert m["AAPL"] == pytest.approx(0.2 / 2.2)             # missing -> widest seen
    assert set(m) == set(kill.NAMES)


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
