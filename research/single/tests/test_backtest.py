"""Tests for research.single.backtest on hand-built OHLC rows with known fills.

Run: python -B research/single/tests/test_backtest.py
"""

from __future__ import annotations

import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _synth as S  # noqa: E402

S.setup_paths()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from research.single import backtest as BT  # noqa: E402
from research.single import events as E  # noqa: E402

ZERO = BT.Costs(stock=0.0, fund=0.0, option=0.0, option_min=0.0)
START = "2024-03-04"  # a Monday


def frame(ticker: str, rows, start: str = START, volume: float = 1e6) -> pd.DataFrame:
    """Long rows from (open, high, low, close) tuples; a bare number is a flat bar."""
    rows = [(r, r, r, r) if np.isscalar(r) else r for r in rows]
    d = pd.bdate_range(start, periods=len(rows))
    c = [float(r[3]) for r in rows]
    return pd.DataFrame({"date": d, "ticker": ticker, "open": [float(r[0]) for r in rows],
                         "high": [float(r[1]) for r in rows], "low": [float(r[2]) for r in rows], "close": c,
                         "adj_close": c, "volume": volume})


def run1(rows, rules, costs=ZERO, veh=None, **kw):
    px = kw.pop("px", None)
    if px is None:
        px = frame("XYZ", rows)
    sig = pd.DataFrame({"ticker": ["XYZ"], "date": [px["date"].iloc[0]]})
    res = BT.run_backtest(px, sig, veh or BT.Vehicle("stock"), rules, costs, **kw)
    assert len(res.trades) == 1, res.skipped
    return res, res.trades.iloc[0]


def _check_daily(res):
    for tid, row in res.trades.iterrows():
        d = res.daily[res.daily["trade_id"] == tid]
        assert len(d) == row["holding_days"]
        assert abs(np.prod(1 + d["ret"].to_numpy()) - 1 - row["ret"]) < 1e-12, tid


# ---------------------------------------------------------------- fills
def test_gap_through_target_fills_at_open():
    rules = BT.ExitRules(horizon=5, target=0.10, stop=0.05)
    res, t = run1([100, (112, 115, 111, 113), 113], rules)
    assert t["exit_reason"] == "target_gap" and t["exit_price"] == 112.0 and abs(t["ret"] - 0.12) < 1e-12
    assert t["holding_days"] == 1 and t["mae"] == 0.0 and abs(t["mfe"] - 0.12) < 1e-12
    assert t["exit_date"] == pd.Timestamp(START) + pd.Timedelta(days=1)
    _check_daily(res)


def test_intraday_touch_fills_at_target():
    rules = BT.ExitRules(horizon=5, target=0.10, stop=0.05)
    res, t = run1([100, (101, 110.5, 99, 104), 104], rules)
    assert t["exit_reason"] == "target" and abs(t["exit_price"] - 110.0) < 1e-9 and abs(t["ret"] - 0.10) < 1e-9
    assert abs(t["mae"] - (-0.01)) < 1e-12
    # a high exactly at the target touches it
    _, t2 = run1([100, (101, 110.0, 99, 104), 104], rules)
    assert t2["exit_reason"] == "target"
    # same session: high reaches the target and the close is below the stop -> the resting limit filled first
    _, t3 = run1([100, (101, 111, 90, 91), 91], rules)
    assert t3["exit_reason"] == "target" and abs(t3["ret"] - 0.10) < 1e-9


def test_close_below_stop_exits_at_that_close():
    costs = BT.Costs(stock=0.001)
    rules = BT.ExitRules(horizon=5, target=0.10, stop=0.05)
    # session 1: low 94 is below the stop (95.095) but the close 96 is not -> hold (close-based stop)
    # session 2: close 90 <= stop -> exit at that close less the half-spread (the gap is realized)
    res, t = run1([100, (98, 99, 94, 96), (96, 96.5, 89, 90), 95], rules, costs=costs)
    entry = 100 * 1.001
    assert abs(t["entry_price"] - entry) < 1e-12
    assert t["exit_reason"] == "stop" and t["holding_days"] == 2
    assert abs(t["exit_price"] - 90 * 0.999) < 1e-12
    assert abs(t["ret"] - (90 * 0.999 / entry - 1)) < 1e-12
    assert abs(t["mae"] - (89 / entry - 1)) < 1e-12
    _check_daily(res)


def test_time_trail_and_end_of_data():
    res, t = run1([100, 101, 102, 101, 103, 104, 105], BT.ExitRules(horizon=5))
    assert t["exit_reason"] == "time" and t["holding_days"] == 5 and abs(t["ret"] - 0.04) < 1e-12
    path = [100, 105, 112, 120, 115, 107, 100, 99]
    _, t = run1(path, BT.ExitRules(horizon=10, trail=0.10))
    assert t["exit_reason"] == "trail" and t["exit_price"] == 107.0 and t["holding_days"] == 5
    _, t = run1(path, BT.ExitRules(horizon=6, trail=0.10, trail_activate=0.25))  # never armed
    assert t["exit_reason"] == "time" and t["exit_price"] == 100.0
    _, t = run1([100, 101, 99], BT.ExitRules(horizon=10))
    assert t["exit_reason"] == "end_of_data" and bool(t["open_at_end"]) and t["holding_days"] == 2


def test_skips_and_validation():
    px = frame("XYZ", [100, 101, 102, 103, 104, 105, 106, 107])
    d = px["date"]
    sat = d.iloc[4] + pd.Timedelta(days=1)  # 2024-03-09, a Saturday
    sig = pd.DataFrame({"ticker": ["XYZ", "XYZ", "XYZ", "QQQQ", "XYZ"],
                        "date": [d.iloc[0], d.iloc[2], sat, d.iloc[1], d.iloc[7]]})
    res = BT.run_backtest(px, sig, BT.Vehicle("stock"), BT.ExitRules(horizon=3), ZERO)
    reasons = dict(zip(res.skipped["date"].dt.strftime("%m-%d") + res.skipped["ticker"], res.skipped["reason"]))
    assert len(res.trades) == 1 and len(res.skipped) == 4, res.skipped
    assert reasons["03-06XYZ"] == "position already open"
    assert reasons["03-09XYZ"].startswith("signal date is not a session")
    assert reasons["03-05QQQQ"] == "no prices for ticker"
    assert reasons["03-13XYZ"] == "no session after the signal"
    over = BT.run_backtest(px, sig.iloc[:2], BT.Vehicle("stock"), BT.ExitRules(horizon=3), ZERO, allow_overlap=True)
    assert len(over.trades) == 2
    for bad in ("short", "spread", "short_stock", "vertical"):
        try:
            BT.Vehicle(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"vehicle {bad!r} was accepted")
    for kw in ({"stop": 1.5}, {"target": -0.1}, {"horizon": 0}, {"trail": 0.0}):
        try:
            BT.ExitRules(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"rules {kw} accepted")
    try:
        BT.run_backtest(px, sig.iloc[:1], BT.Vehicle("call"), BT.ExitRules())
    except ValueError:
        pass
    else:
        raise AssertionError("an option vehicle without iv or quotes was accepted")
    # per-signal overrides of the exit rules
    sig2 = pd.DataFrame({"ticker": ["XYZ"], "date": [d.iloc[0]], "horizon": [2], "event_type": ["lockup"]})
    r2 = BT.run_backtest(px, sig2, BT.Vehicle("stock"), BT.ExitRules(horizon=5), ZERO)
    assert r2.trades["holding_days"].iloc[0] == 2 and r2.trades["event_type"].iloc[0] == "lockup"


# ---------------------------------------------------------------- funds
U_ROWS = [100, (102, 105, 99, 104), (103, 104, 95, 96)]


def test_synthetic_fund_ohlc_hand_values():
    u = BT.ohlc(frame("XYZ", U_ROWS), "XYZ")
    f2 = BT.synthetic_fund_ohlc(u, 2.0, 0.0, 0.0, base=100.0)
    want2 = np.array([[100, 100, 100, 100],
                      [104, 110, 98, 108],
                      [108 * (1 + 2 * (103 / 104 - 1)), 108.0, 108 * (1 + 2 * (95 / 104 - 1)),
                       108 * (1 + 2 * (96 / 104 - 1))]])
    assert np.allclose(f2[["open", "high", "low", "close"]].to_numpy(), want2, rtol=1e-12), f2
    fm = BT.synthetic_fund_ohlc(u, -2.0, 0.0, 0.0, base=100.0)
    # L < 0: the fund's high comes from the underlying's low and vice versa
    assert np.allclose(fm.iloc[1][["open", "high", "low", "close"]].to_numpy(float), [96, 102, 90, 92])
    # with costs: open / high / low carry the same daily cost-and-financing term as the close
    fc = BT.synthetic_fund_ohlc(u, 2.0, 0.05, 0.04, base=100.0)
    C = fc["close"].to_numpy()
    r = u["close"].pct_change().to_numpy()
    for t in (1, 2):
        c_t = C[t] / C[t - 1] - (1 + 2 * r[t])
        assert c_t < 0  # expense and financing cost money for a 2x long fund
        for col in ("open", "high", "low"):
            x = u[col].iloc[t] / u["close"].iloc[t - 1] - 1
            assert abs(fc[col].iloc[t] - C[t - 1] * (1 + 2 * x + c_t)) < 1e-9
    assert (fc["high"] >= fc[["open", "close"]].max(axis=1) - 1e-12).all()
    assert (fc["low"] <= fc[["open", "close"]].min(axis=1) + 1e-12).all()
    # letf_nav with zero cost is the daily-reset product, whichever implementation is loaded
    rr = np.array([0.01, -0.02, 0.03, 0.0, -0.05])
    nav = BT._fund_growth(rr, 2.0, 0.0, 0.0)
    assert np.allclose(nav, np.cumprod(1 + 2 * rr), rtol=1e-12), (BT.LETF_NAV_SOURCE, nav)
    nav_c = BT._fund_growth(rr, 2.0, 0.0252, 0.0)
    assert np.all(nav_c < np.cumprod(1 + 2 * rr))


def test_fund_trades_use_the_funds_own_ohlc():
    rules = BT.ExitRules(horizon=5, target=0.10)
    # inverse fund: the underlying's LOW (94) drives the fund's HIGH (112) through the 110 target
    _, t = run1([100, (99, 99.5, 94, 97), 97], rules, veh=BT.Vehicle("letf", leverage=-2.0, annual_cost=0.0))
    assert t["vehicle_source"] == "synthetic" and t["exit_reason"] == "target" and abs(t["ret"] - 0.10) < 1e-9
    # 2x long: open 104 < 110, high 110 touches -> fill at 110
    _, t = run1(U_ROWS, rules, veh=BT.Vehicle("letf", leverage=2.0, annual_cost=0.0))
    assert t["exit_reason"] == "target" and abs(t["exit_price"] - 110.0) < 1e-9
    # an actual fund series is used when supplied (its own high 108 never reaches 110)
    px = pd.concat([frame("XYZ", U_ROWS), frame("XYZU", [50, (51, 54, 49.5, 52), (51.5, 52, 47.5, 48)])])
    veh = BT.Vehicle("letf", leverage=2.0, annual_cost=0.0, fund_map={"XYZ": "XYZU"})
    res, t = run1(None, rules, veh=veh, px=px)
    assert t["vehicle_symbol"] == "XYZU" and t["vehicle_source"] == "actual"
    assert t["exit_reason"] == "end_of_data" and t["exit_price"] == 48.0 and t["entry_price"] == 50.0
    syn = BT.Vehicle("letf", leverage=2.0, annual_cost=0.0, fund_map={"XYZ": "XYZU"}, fund_source="synthetic")
    _, t2 = run1(None, rules, veh=syn, px=px)
    assert t2["vehicle_source"] == "synthetic" and t2["exit_reason"] == "target"
    # fund half-spread is charged on entry and on market exits
    _, t3 = run1([100, 101, 102], BT.ExitRules(horizon=2), costs=BT.Costs(fund=0.002),
                 veh=BT.Vehicle("letf", leverage=2.0, annual_cost=0.0))
    f_close = 100 * (1 + 2 * 0.01) * (1 + 2 * (102 / 101 - 1))
    assert abs(t3["ret"] - (f_close * 0.998 / (100 * 1.002) - 1)) < 1e-12


# ---------------------------------------------------------------- options
def test_option_prices_and_target_on_option_ohlc():
    from fearsignal.trading import options as repo_options  # read-only cross-check
    for kind in ("call", "put"):
        for S_, K_, T_, v_ in ((100, 100, 33 / 365, 0.5), (250, 270, 0.4, 0.9), (50, 40, 0.02, 1.2)):
            a = BT.bs_price(S_, K_, T_, v_, kind, 0.04)
            b = repo_options.price(S_, K_, T_, v_, kind, 0.04)
            assert abs(a - b) < 1e-10, (kind, a, b)
    assert BT.expiry_for(pd.Timestamp(START), 30) == pd.Timestamp("2024-04-05")  # Friday on/after Apr 3
    assert abs(BT.implied_vol(BT.bs_price(100, 105, 0.2, 0.65, "put"), 100, 105, 0.2, "put") - 0.65) < 1e-7
    K_d = BT.strike_for_delta(100, 0.1, 0.6, "call", 0.30)
    assert abs(BT.bs_delta(100, K_d, 0.1, 0.6, "call") - 0.30) < 1e-8
    rules = BT.ExitRules(horizon=5, target=0.5)
    costs = BT.Costs(option=0.02, option_min=0.05)
    veh = BT.Vehicle("call", moneyness=1.0, dte=30, strike_step=1.0)
    res, t = run1([100, (101, 108, 100.5, 102), 102], rules, costs=costs, veh=veh, iv=0.5)
    exp = pd.Timestamp("2024-04-05")
    T0 = (exp - pd.Timestamp(START)).days / 365
    mid0 = BT.bs_price(100, 100, T0, 0.5, "call")
    entry = mid0 + max(0.02 * mid0, 0.05)
    assert t["strike"] == 100.0 and t["expiry"] == exp and abs(t["entry_price"] - entry) < 1e-12
    T1 = (exp - pd.Timestamp(START) - pd.Timedelta(days=1)).days / 365
    assert BT.bs_price(101, 100, T1, 0.5, "call") < entry * 1.5 < BT.bs_price(108, 100, T1, 0.5, "call")
    assert t["exit_reason"] == "target" and abs(t["ret"] - 0.5) < 1e-9 and abs(t["iv_entry"] - 0.5) < 1e-6
    # a put's high comes from the underlying's low
    vp = BT.Vehicle("put", moneyness=1.0, dte=30, strike_step=1.0)
    _, tp = run1([100, (99, 99.5, 93, 98), 98], rules, costs=costs, veh=vp, iv=0.5)
    assert tp["exit_reason"] == "target" and abs(tp["ret"] - 0.5) < 1e-9
    # time exit sells at the mid less the half-spread
    _, tt = run1([100, 100.5, 101], BT.ExitRules(horizon=2), costs=costs, veh=veh, iv=0.5)
    T2 = (exp - pd.Timestamp(START) - pd.Timedelta(days=2)).days / 365
    mid2 = BT.bs_price(101, 100, T2, 0.5, "call")
    assert tt["exit_reason"] == "time" and abs(tt["exit_price"] - (mid2 - max(0.02 * mid2, 0.05))) < 1e-12
    # data that end before the expiry date: the trade is open at the end, not expired
    _, te = run1([100, 100.5], BT.ExitRules(horizon=5), costs=costs, veh=veh, iv=0.5)
    assert te["exit_reason"] == "end_of_data" and bool(te["open_at_end"]) and te["exit_price"] > 1.0
    _check_daily(res)


def test_covered_call_and_csp_at_expiry():
    costs = BT.Costs(stock=0.001, option=0.02, option_min=0.05)
    up = [100, 101, 103, 104, 106, 107]          # Mon..Fri, expiry Friday 2024-03-08
    T0 = 4 / 365
    # covered call: called away at K = 102 at expiry
    cc = BT.Vehicle("covered_call", moneyness=1.02, dte=4, strike_step=1.0)
    res, t = run1(up, BT.ExitRules(horizon=10), costs=costs, veh=cc, iv=0.4)
    c0 = BT.bs_price(100, 102, T0, 0.4, "call")
    capital = 100 * 1.001 - (c0 - max(0.02 * c0, 0.05))
    assert t["exit_reason"] == "expiry" and t["holding_days"] == 4 and t["exit_price"] == 102.0
    assert abs(t["entry_price"] - capital) < 1e-12 and abs(t["ret"] - (102 / capital - 1)) < 1e-12
    _check_daily(res)
    # cash-secured put, expires worthless: keep the premium, return on the strike's cash
    csp = BT.Vehicle("csp", moneyness=0.98, dte=4, strike_step=1.0)
    _, t = run1(up, BT.ExitRules(horizon=10), costs=costs, veh=csp, iv=0.4)
    p0 = BT.bs_price(100, 98, T0, 0.4, "put")
    prem = p0 - max(0.02 * p0, 0.05)
    assert t["exit_reason"] == "expiry" and abs(t["ret"] - prem / 98) < 1e-12
    # cash-secured put, assigned at 98 with the stock at 95: shares sold at the bid
    down = [100, 99, 97, 96, 95, 94]
    _, t = run1(down, BT.ExitRules(horizon=10), costs=costs, veh=csp, iv=0.4)
    assert abs(t["exit_price"] - (98 + prem - (98 - 95) - 0.001 * 95)) < 1e-12
    assert abs(t["ret"] - ((prem - 3 - 0.001 * 95) / 98)) < 1e-12
    # close-based stop on the marked value of the two-leg position
    _, t = run1([100, 90, 80, 85], BT.ExitRules(horizon=10, stop=0.05), costs=costs, veh=csp, iv=0.4)
    assert t["exit_reason"] == "stop" and t["holding_days"] == 1 and t["ret"] < -0.05


def test_quote_table_path():
    px = frame("XYZ", [100, 101, 102, 103, 104])
    d = px["date"]
    exp1, exp2 = pd.Timestamp("2024-03-15"), pd.Timestamp("2024-03-22")
    rows = []
    for j, dt in enumerate(d):
        for exp in (exp1, exp2):
            for K in (95.0, 100.0, 105.0):
                if exp == exp2 and K == 100.0 and j == 2:
                    continue  # one missing quote on the held contract
                mid = max(100 + j - K, 0) + 3.0 + (exp == exp2) - 0.2 * j
                rows.append({"date": dt, "ticker": "XYZ", "expiry": exp, "strike": K, "kind": "C",
                             "bid": mid - 0.1, "ask": mid + 0.1, "volume": 500})
    q = pd.DataFrame(rows)
    veh = BT.Vehicle("call", moneyness=1.0, dte=10)  # first expiry on/after Mar 14 -> Mar 15
    res, t = run1(None, BT.ExitRules(horizon=3), veh=veh, px=px, quotes=q)
    assert t["expiry"] == exp1 and t["strike"] == 100.0 and t["vehicle_source"] == "quotes"
    ask0 = 3.0 + 0.1
    bid3 = 3.0 + 3 - 0.6 - 0.1
    assert abs(t["entry_price"] - ask0) < 1e-12 and abs(t["exit_price"] - bid3) < 1e-12
    assert abs(t["ret"] - (bid3 / ask0 - 1)) < 1e-12 and t["quote_gaps"] == 0
    assert abs(t["adv_usd"] - 500 * 3.0 * 100) < 1e-9
    veh2 = BT.Vehicle("call", moneyness=1.0, dte=12)  # -> the Mar 22 expiry, with the gap on day 2
    _, t2 = run1(None, BT.ExitRules(horizon=3), veh=veh2, px=px, quotes=q)
    assert t2["expiry"] == exp2 and t2["quote_gaps"] == 1 and t2["exit_reason"] == "time"
    _check_daily(res)


# ---------------------------------------------------------------- summary
def test_summary_statistics():
    C = np.full(40, 100.0)
    C[3], C[5], C[8], C[20], C[35] = 102.0, 110.0, 99.0, 90.0, 105.0
    px = frame("XYZ", list(C), start="2024-12-02")
    d = px["date"]
    sig = pd.DataFrame({"ticker": "XYZ", "date": d.iloc[[0, 3, 15, 30]].to_numpy()})
    vix = np.where(np.arange(40) <= 10, 15.0, 25.0)
    mk = pd.concat([frame("^VIX", list(vix), start="2024-12-02", volume=0.0),
                    frame("^VIX3M", list(vix * 1.1), start="2024-12-02", volume=0.0),
                    frame("SPY", [500.0] * 40, start="2024-12-02"), frame("SMH", [250.0] * 40, start="2024-12-02")])
    res = BT.run_backtest(px, sig, BT.Vehicle("stock"), BT.ExitRules(horizon=5), ZERO, market=mk,
                          allow_overlap=True, strategy="s1")
    T = res.trades
    want = np.array([0.10, 99 / 102 - 1, -0.10, 0.05])
    assert np.allclose(T["ret"].to_numpy(), want, rtol=1e-12)
    assert T["regime"].tolist() == ["calm", "calm", "volatile", "volatile"]
    assert T["period"].tolist() == ["discovery", "discovery", "discovery", "holdout"]
    sm = res.summary(size_usd=10_000.0, k=5)
    a = sm[(sm["split"] == "all")].iloc[0]
    ep = np.array([(want[0] + want[1]) / 2, want[2], want[3]])  # trades 1 and 2 overlap -> one episode
    assert a["n_trades"] == 4 and a["n_episodes"] == 3
    assert abs(a["mean"] - want.mean()) < 1e-12 and abs(a["median"] - np.median(want)) < 1e-12
    assert a["pct_losers"] == 0.5 and abs(a["worst"] + 0.10) < 1e-12 and abs(a["total_usd"] - 10_000 * want.sum()) < 1e-9
    assert abs(a["ep_mean"] - ep.mean()) < 1e-12
    se = ep.std(ddof=1) / math.sqrt(3)
    assert abs(a["ep_t"] - ep.mean() / se) < 1e-9
    assert abs(a["kelly_point"] - ep.mean() / ep.var(ddof=1)) < 1e-9
    assert abs(a["kelly_se_point"] - se / ep.var(ddof=1)) < 1e-9
    adv = [np.mean(C[max(0, e - 19): e + 1] * 1e6) for e in (0, 3, 15, 30)]  # 20-session $ volume
    assert np.allclose(T["adv_usd"].to_numpy(), adv, rtol=1e-12)
    assert abs(a["cap_adv_median"] - np.median(10_000 / np.array(adv))) < 1e-15
    assert abs(a["cap_adv_max"] - max(10_000 / np.array(adv))) < 1e-15
    assert abs(a["sharpe_trade"] - want.mean() / want.std(ddof=1)) < 1e-12
    # held sessions 1-8, 16-20 and 31-35 of the 35-session span (flat prices still count as invested)
    assert a["n_days"] == 35 and abs(a["pct_days_invested"] - 18 / 35) < 1e-12
    calm = sm[(sm["split"] == "regime") & (sm["value"] == "calm")].iloc[0]
    vol = sm[(sm["split"] == "regime") & (sm["value"] == "volatile")].iloc[0]
    assert calm["n_trades"] == 2 and calm["n_episodes"] == 1 and vol["n_trades"] == 2 and vol["n_episodes"] == 2
    hold = sm[(sm["split"] == "period") & (sm["value"] == "holdout")].iloc[0]
    assert hold["n_trades"] == 1 and abs(hold["mean"] - 0.05) < 1e-12
    # the daily strategy series: equal-weight across open trades, cash (0) otherwise
    s = BT.strategy_daily(res.daily, res.calendar)
    assert len(s) == 35 and (s.iloc[10:14] == 0).all()
    letf = res.summary(size_usd=10_000.0, fund_assets=40e6)
    assert abs(letf["cap_fund_assets"].iloc[0] - 10_000 / 40e6) < 1e-15
    # Lo (2002) standard errors and growth at fractional Kelly
    sr = want.mean() / want.std(ddof=1)
    assert abs(a["sharpe_trade_se"] - math.sqrt((1 + sr * sr / 2) / 4)) < 1e-12
    sd_ = s.to_numpy()
    srd = sd_.mean() / sd_.std(ddof=1)
    assert abs(a["sharpe_ann"] - math.sqrt(252) * srd) < 1e-12
    assert abs(a["sharpe_ann_se"] - math.sqrt(252) * math.sqrt((1 + srd * srd / 2) / 35)) < 1e-12
    f = a["kelly_empirical"]
    assert abs(a["kelly_growth_at_half"] - np.mean(np.log1p(0.5 * f * ep))) < 1e-12
    assert abs(a["kelly_growth_at_quarter"] - np.mean(np.log1p(0.25 * f * ep))) < 1e-12
    # episode rules: trades 1 and 2 (entries 3 sessions apart) overlap in holding time
    assert res.summary(k=2)["n_episodes"].iloc[0] == 3
    assert res.summary(k=2, episode_rule="day0")["n_episodes"].iloc[0] == 4
    # calm minus volatile, episode level, Welch t (= scipy's unequal-variance t-test)
    dd = BT.split_difference(T, k=2, episode_rule="day0").iloc[0]
    ca, vo = want[:2], want[2:]
    ref = stats.ttest_ind(ca, vo, equal_var=False)
    assert dd["n_episodes_a"] == 2 and dd["n_episodes_b"] == 2
    assert abs(dd["diff"] - (ca.mean() - vo.mean())) < 1e-12
    assert abs(dd["t"] - ref.statistic) < 1e-10 and abs(dd["p"] - ref.pvalue) < 1e-10
    one = BT.split_difference(T, k=5).iloc[0]  # calm trades merge into one episode -> no t
    assert one["n_episodes_a"] == 1 and np.isnan(one["t"])
    for bad in ("calendar",):
        try:
            BT.summarize(T, episode_rule=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("summarize accepted a bad episode_rule")


def test_kelly():
    x = np.array([0.2, -0.15] * 5)
    k = BT.kelly(x)
    assert abs(k["empirical"] - 0.025 / 0.03) < 1e-4, k  # interior optimum f = 0.8333
    assert abs(k["point"] - x.mean() / x.var(ddof=1)) < 1e-12
    assert k["bayes"] < k["point"] and k["lcb"] < k["point"]
    assert BT.kelly(np.array([0.1, -0.05] * 4))["empirical"] <= 1.0 + 1e-12  # no margin: f <= 1
    assert BT.kelly(np.array([-0.1, 0.05, -0.02]))["empirical"] == 0.0


def test_end_to_end_panel_runtime():
    cal = S.calendar("2022-01-03", "2026-12-11")
    mk, mr = S.market(cal)
    px, _ = S.stocks(cal, mr["QQQ"], {"AAA": 1.5, "BBB": 2.0}, idio_sd=0.025, seed=3)
    rng = np.random.default_rng(0)
    sig = pd.DataFrame({"ticker": rng.choice(["AAA", "BBB"], 60), "date": cal[np.sort(rng.choice(
        np.arange(30, len(cal) - 30), 60, replace=False))]})
    t0 = time.time()
    out = []
    for veh in (BT.Vehicle("stock"), BT.Vehicle("letf", leverage=2.0), BT.Vehicle("letf", leverage=-2.0),
                BT.Vehicle("call", dte=45), BT.Vehicle("put", dte=45), BT.Vehicle("covered_call", moneyness=1.05),
                BT.Vehicle("csp", moneyness=0.95)):
        r = BT.run_backtest(px, sig, veh, BT.ExitRules(horizon=10, target=0.25, stop=0.15), iv=0.7, market=mk,
                            strategy=veh.kind + str(veh.leverage))
        _check_daily(r)
        out.append(r.summary(size_usd=10_000.0))
    sm = pd.concat(out)
    assert (time.time() - t0) < 30
    assert set(sm["value"]) >= {"all", "discovery", "holdout"} and sm["n_trades"].min() >= 1


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    fails = 0
    t_all = time.time()
    for f in TESTS:
        t0 = time.time()
        try:
            f()
            print(f"PASS {f.__name__} ({time.time() - t0:.2f}s)")
        except Exception:
            fails += 1
            print(f"FAIL {f.__name__} ({time.time() - t0:.2f}s)")
            traceback.print_exc()
    print(f"{len(TESTS) - fails}/{len(TESTS)} passed in {time.time() - t_all:.1f}s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
