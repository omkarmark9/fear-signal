"""Tests for research.single.tickets (synthetic config; nothing is sent anywhere).

Run: python -B research/single/tests/test_tickets.py
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _synth as S  # noqa: E402

S.setup_paths()

from research.single import tickets as TK  # noqa: E402

ASOF = dt.datetime(2026, 12, 14, 22, 0, tzinfo=dt.timezone.utc)
SYNTH_CAPITAL = 100_000.0  # a synthetic test value, not anyone's account
TMP = tempfile.mkdtemp(prefix="tickets_test_", dir=S.RUNS)


def cfg(**over) -> str:
    c = {"capital": SYNTH_CAPITAL,
         "caps": {"max_fraction": 0.20, "max_fraction_by_vehicle": {"call": 0.03, "put": 0.03, "letf": 0.10}},
         "allowed_symbols": ["ANT", "ANUU", "ANDD"]}
    for k, v in over.items():
        if k == "caps":
            c["caps"].update(v)
        else:
            c[k] = v
    path = os.path.join(TMP, f"cfg_{abs(hash(json.dumps(c, sort_keys=True)))}.json")
    with open(path, "w") as f:
        json.dump(c, f)
    return path


def buy(**over) -> dict:
    d = {"symbol": "ANT", "vehicle": "stock", "side": "buy_to_open", "fraction": 0.10,
         "limit": {"rule": "marketable", "ref_price": 123.40, "buffer_bps": 10},
         "rationale": "synthetic test", "rule_id": "R-TEST-1", "model_version": "m0", "forecast_id": "F-0"}
    d.update(over)
    return d


def refused(decision, path=None, contains=None):
    try:
        TK.make_ticket(decision, path or cfg(), asof=ASOF)
    except TK.TicketRefused as exc:
        if contains:
            assert contains in str(exc), (contains, str(exc))
        return str(exc)
    raise AssertionError(f"not refused: {decision}")


# ---------------------------------------------------------------- rounding and sizing
def test_rounding_and_quantity():
    t = TK.make_ticket(buy(), cfg(), asof=ASOF)
    d = t.data
    # 123.40 x (1 + 10 bps) = 123.5234 -> rounded DOWN to 123.52; floor(10,000 / 123.52) = 80
    assert d["limit_price"] == 123.52 and d["quantity"] == 80 and d["unit"] == "shares"
    assert abs(d["est_notional_usd"] - 80 * 123.52) < 1e-9 and d["fraction_used"] == 0.10
    assert "BUY TO OPEN 80 shares of ANT (stock)" in t.text and "NOT SENT" in t.text
    # a sell limit rounds UP: 123.40 x (1 - 10 bps) = 123.2766 -> 123.28
    s = TK.make_ticket(buy(side="sell_to_close", position_qty=80, fraction=None), cfg(), asof=ASOF).data
    assert s["limit_price"] == 123.28 and s["quantity"] == 80 and s["fraction_used"] is None
    # mid rule: 10.00 / 10.10 at half the spread -> exactly 10.05 (no float residue)
    m = TK.make_ticket(buy(limit={"rule": "mid", "bid": 10.00, "ask": 10.10, "frac": 0.5}), cfg(), asof=ASOF).data
    assert m["limit_price"] == 10.05 and m["quantity"] == 995  # floor(10,000 / 10.05)
    # exact division is not lost to floating point: 10,000 / 12.5 = 800
    e = TK.make_ticket(buy(limit={"rule": "fixed", "price": 12.5}), cfg(), asof=ASOF).data
    assert e["quantity"] == 800
    assert TK.round_to_tick(12.47, "0.05", "down") == 12.45 and TK.round_to_tick(12.41, "0.05", "up") == 12.45
    assert TK.round_to_tick(0.12345, "0.0001", "nearest") == 0.1235
    assert str(TK.tick_size(0.5, "stock")) == "0.0001" and str(TK.tick_size(2.99, "call")) == "0.01"


def test_option_ticket():
    opt = {"expiry": "2027-01-15", "strike": 350, "right": "call"}
    d = TK.make_ticket(buy(vehicle="call", fraction=0.05, option=opt,
                           limit={"rule": "mid", "bid": 12.30, "ask": 12.62, "frac": 0.5}), cfg(), asof=ASOF).data
    # mid 12.46 -> tick 0.05 above $3 -> rounded down to 12.45; fraction 0.05 capped to 0.03 for calls;
    # floor(3,000 / (12.45 x 100)) = 2 contracts
    assert d["limit_price"] == 12.45 and d["quantity"] == 2 and d["unit"] == "contracts" and d["multiplier"] == 100
    assert d["fraction_used"] == 0.03 and any("max_fraction_by_vehicle[call]" in c for c in d["caps_applied"])
    assert d["option"]["occ_symbol"] == "ANT   270115C00350000"
    cheap = TK.make_ticket(buy(vehicle="put", fraction=0.03, option={**opt, "right": "put", "strike": 300},
                               limit={"rule": "fixed", "price": 2.379}), cfg(), asof=ASOF).data
    assert cheap["limit_price"] == 2.37 and cheap["quantity"] == 12  # floor(3,000 / 237)
    assert TK.occ_symbol("ANT", dt.date(2027, 1, 15), "put", 352.5) == "ANT   270115P00352500"


def test_caps():
    p = cfg(caps={"max_order_usd": 5_000})
    d = TK.make_ticket(buy(), p, asof=ASOF).data
    assert d["quantity"] == 40 and any("max_order_usd" in c for c in d["caps_applied"])  # floor(5,000 / 123.52)
    p = cfg(caps={"max_adv_fraction": 0.001})
    d = TK.make_ticket(buy(adv_usd=3_000_000), p, asof=ASOF).data
    assert d["quantity"] == 24  # 0.1% of $3M ADV = $3,000 -> floor(3,000 / 123.52)
    w = TK.make_ticket(buy(), p, asof=ASOF).data
    assert w["quantity"] == 80 and any("adv_usd not supplied" in x for x in w["warnings"])
    p = cfg(caps={"max_fund_assets_fraction": 0.0002})
    d = TK.make_ticket(buy(symbol="ANUU", vehicle="letf", fraction=0.2, fund_assets_usd=40e6,
                           limit={"rule": "fixed", "price": 25.0}), p, asof=ASOF).data
    # fraction 0.2 -> 0.10 (letf cap) = $10,000; fund-assets cap 0.02% of $40M = $8,000 -> 320 shares
    assert d["fraction_used"] == 0.10 and d["quantity"] == 320
    p = cfg(caps={"max_contracts": 1})
    d = TK.make_ticket(buy(vehicle="call", fraction=0.03, option={"expiry": "2027-01-15", "strike": 350},
                           limit={"rule": "fixed", "price": 5.0}), p, asof=ASOF).data
    assert d["quantity"] == 1


# ---------------------------------------------------------------- refusals
def test_refusals():
    refused(buy(side="sell_short"), contains="no short sales")
    refused(buy(side="sell_to_open"), contains="no short sales")
    refused(buy(side="sell"), contains="no short sales")
    refused(buy(side="buy_to_cover"))
    refused(buy(side="SELL SHORT"))
    refused(buy(side="sell_to_close"), contains="short sale")                       # no position given
    refused(buy(side="sell_to_close", position_qty=0), contains="short sale")
    refused(buy(side="sell_to_close", position_qty=10, quantity=11), contains="short sale")
    refused(buy(side="sell_to_close", position_qty=10, quantity=2.5))
    refused(buy(vehicle="covered_call"), contains="sell-to-open")
    refused(buy(vehicle="csp"), contains="sell-to-open")
    refused(buy(vehicle="short_stock"))
    for v in ("vertical_spread", "call_spread", "iron_condor", "straddle", "calendar", "collar"):
        refused(buy(vehicle=v), contains="spreads")
    refused(buy(legs=[{"right": "call"}, {"right": "call"}]), contains="multi-leg")
    refused(buy(vehicle="future"))
    refused(buy(fraction=0.0001), contains="rounds to 0")
    refused(buy(fraction=-0.1))
    refused(buy(symbol="ZZZZ"), contains="allowed_symbols")
    opt = {"expiry": "2027-01-15", "strike": 350, "right": "put"}
    refused(buy(vehicle="call", option=opt), contains="does not match")
    refused(buy(vehicle="call", option={**opt, "right": "call", "expiry": "2026-12-11"}), contains="past")
    refused(buy(vehicle="call", option={**opt, "right": "call", "expiry": "2027-01-16"}), contains="weekend")
    refused(buy(vehicle="call"), contains="option")
    refused(buy(target={"price": 120.0}), contains="above the entry")
    refused(buy(stop={"price": 130.0}), contains="between 0 and the entry")
    refused(buy(limit={"rule": "mid", "bid": 10.2, "ask": 10.1}))
    refused(buy(limit={"rule": "vwap"}))
    for bad in ({"capital": -5, "caps": {"max_fraction": 0.2}}, {"capital": 100.0}, {"capital": 100.0,
                "caps": {"max_fraction": 1.5}}):
        path = os.path.join(TMP, "bad.json")
        with open(path, "w") as f:
            json.dump(bad, f)
        try:
            TK.make_ticket(buy(), path, asof=ASOF)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad config accepted: {bad}")
    try:
        TK.make_ticket(buy(), os.path.join(TMP, "missing.json"), asof=ASOF)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing config accepted")


# ---------------------------------------------------------------- outputs
def test_exit_plan_outputs_and_privacy():
    t = TK.make_ticket(buy(target={"return": 0.10}, stop={"return": 0.08}, horizon_sessions=10), cfg(), asof=ASOF)
    d = t.data
    assert d["exits"]["target"]["price"] == 135.87  # 123.52 x 1.10 = 135.872 -> nearest 0.01
    assert d["exits"]["target"]["order"].startswith("GTC LIMIT SELL") and d["exits"]["target"]["quantity"] == 80
    assert d["exits"]["stop"]["level"] == 113.64 and "close-based" in d["exits"]["stop"]["type"]
    assert d["exits"]["time"]["sessions"] == 10
    assert any("cancel the resting GTC target" in w for w in d["warnings"])
    assert d["broker_api_called"] is False and d["status"].startswith("DRAFT")
    back = json.loads(t.json)
    assert back["quantity"] == 80 and back["ticket_id"] == d["ticket_id"]
    # the capital and the held position size are not copied into a ticket
    assert "capital" not in back and str(int(SYNTH_CAPITAL)) not in t.json and "100,000" not in t.text
    s = TK.make_ticket(buy(side="sell_to_close", position_qty=777, quantity=50, fraction=None), cfg(), asof=ASOF)
    assert "777" not in s.json and "777" not in s.text and "position_qty" not in s.data
    # deterministic id; files land only in the given folder
    assert TK.make_ticket(buy(), cfg(), asof=ASOF).data["ticket_id"] == TK.make_ticket(buy(), cfg(), asof=ASOF
                                                                                      ).data["ticket_id"]
    txt, js = t.write(os.path.join(TMP, "out"))
    assert os.path.dirname(txt) == os.path.join(TMP, "out") and open(txt).read() == t.text
    assert json.load(open(js))["ticket_id"] == d["ticket_id"]


def test_no_broker_code():
    """tickets.py (and the other two modules) import nothing that can reach a broker or network."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    allowed = {"__future__", "datetime", "hashlib", "json", "math", "os", "dataclasses", "decimal", "sys",
               "warnings", "typing", "numpy", "pandas", "scipy", "statsmodels", "statsmodels.api", "fearsignal",
               "fearsignal.trading"}
    banned_words = ("robinhood", "requests", "urllib", "socket", "http", "place_", "submit", "broker_api(")
    for name in ("tickets.py", "events.py", "backtest.py"):
        src = open(os.path.join(here, name)).read()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] if node.level == 0 else []
            else:
                continue
            for m in mods:
                assert m.split(".")[0] in {a.split(".")[0] for a in allowed}, (name, m)
        code = "\n".join(line for line in src.splitlines() if not line.strip().startswith("#"))
        stripped = ast.unparse(ast.parse(code))  # drops comments; docstrings stay as constants
        doc_free = "\n".join(
            ast.unparse(n) for n in ast.parse(stripped).body
            if not (isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant)))
        for w in banned_words:
            assert w not in doc_free.lower(), (name, w)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                assert not node.name.lower().startswith(("place", "send", "submit", "route")), (name, node.name)


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    fails = 0
    t_all = time.time()
    try:
        for f in TESTS:
            t0 = time.time()
            try:
                f()
                print(f"PASS {f.__name__} ({time.time() - t0:.2f}s)")
            except Exception:
                fails += 1
                print(f"FAIL {f.__name__} ({time.time() - t0:.2f}s)")
                traceback.print_exc()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(TESTS) - fails}/{len(TESTS)} passed in {time.time() - t_all:.1f}s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
