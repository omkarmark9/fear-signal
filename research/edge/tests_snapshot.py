"""Tests for the evening close snapshot (snapshot.py) and its use by the am run. No network.

Amendment A10: the logged SMH call contracts (logged_call_contracts, add_call_targets, plan_targets, needed_expiries),
their closing quotes and daily OHLC in the snapshot (take: _call_quotes.json, _call_ohlc.parquet), and spy_ok in the
completion record (spy_status).

  python -m research.edge.tests_snapshot
"""
from __future__ import annotations

import functools
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import edgerun, live, snapshot


class FakeTicker:
    """yfinance-like Ticker: options list and option_chain(expiry) with a few quotes (bids on or off)."""

    def __init__(self, nm, exps, bids=True, empty_first=0):
        self.nm, self._exps, self.bids, self.calls_n, self.empty_left = nm, exps, bids, 0, empty_first

    @property
    def options(self):
        if self.empty_left > 0:              # Yahoo's answer without a valid crumb
            self.empty_left -= 1
            return ()
        return tuple(self._exps)

    def option_chain(self, e):
        self.calls_n += 1
        b = 1.0 if self.bids else 0.0
        df = pd.DataFrame({"strike": [90.0, 100.0, 110.0], "bid": [b, b, b], "ask": [1.2, 1.2, 1.2],
                           "lastPrice": [1.1, 1.1, 1.1]})
        return SimpleNamespace(calls=df.copy(), puts=df.copy(),
                               underlying={"regularMarketPrice": 100.0, "regularMarketTime": 1796936400})


def _with_tmp_chain_dir(fn):
    @functools.wraps(fn)
    def wrapped():
        old = live.CHAIN_DIR
        tmp = Path(tempfile.mkdtemp())
        live.CHAIN_DIR = tmp
        try:
            return fn(tmp)
        finally:
            live.CHAIN_DIR = old
            shutil.rmtree(tmp, ignore_errors=True)
    return wrapped


def test_needed_expiries():
    t0 = pd.Timestamp("2026-12-10")
    fut = pd.bdate_range("2026-12-11", periods=140)
    exps = [pd.Timestamp(x) for x in ("2026-12-11", "2026-12-18", "2027-01-15", "2027-02-19", "2027-03-19")]
    rows = {"AAA": {"H": 20, "exit_day": fut[19], "react": pd.Timestamp("2027-01-11")}}
    evr = {"AAA": [pd.Timestamp("2027-01-11")], "TGTX": [pd.Timestamp("2027-01-13")]}
    need = snapshot.needed_expiries("AAA", exps, rows, evr, fut)
    assert pd.Timestamp("2027-01-15") in need, need               # first expiry on/after the reaction (events)
    assert pd.Timestamp("2026-12-18") in need, need               # a pre-event expiry (live's Q plan)
    need_t = snapshot.needed_expiries("TGTX", exps, rows, evr, fut)
    assert need_t == [pd.Timestamp("2027-01-15")], need_t         # event-only name: just its post-event expiry
    assert t0 < need[0]
    print("test_needed_expiries ok:", [f"{e:%m-%d}" for e in need])


@_with_tmp_chain_dir
def test_take_and_usable(tmp):
    t0 = pd.Timestamp("2026-12-10")
    exps = [pd.Timestamp(x) for x in ("2026-12-18", "2027-01-15")]
    fut = pd.bdate_range("2026-12-11", periods=140)
    orig = snapshot.plan_targets
    snapshot.plan_targets = lambda t0_, now_: (
        {"AAA": {"H": 20, "exit_day": fut[19], "react": None}, "BBB": {"H": 20, "exit_day": fut[19], "react": None}},
        {"TGTX": [pd.Timestamp("2027-01-13")]}, {"n_events": 1})
    tick = {"AAA": FakeTicker("AAA", exps, empty_first=1), "BBB": FakeTicker("BBB", exps, bids=False),
            "TGTX": FakeTicker("TGTX", exps)}
    try:
        live_ny = live.ny_now
        evening = pd.Timestamp("2026-12-10 18:25")
        rec = snapshot.take(t0, evening, fetch=lambda nm: tick[nm], spacing=0.0)
    finally:
        snapshot.plan_targets = orig
    d = snapshot.snapshot_dir(t0)
    assert (d / "_complete.json").exists()
    assert rec["n_names"] == 3 and rec["no_bids"] == ["BBB"] and not rec["errors"], rec
    assert rec["retries"] >= 1, rec                        # AAA's empty expiry list was retried, not accepted
    meta = json.load(open(d / "AAA_meta.json"))
    assert meta["expiries"] == ["2026-12-18", "2027-01-15"] and meta["source"].startswith("close_snapshot")
    assert (d / "TGTX_20270115_C.parquet").exists() and not (d / "TGTX_20261218_C.parquet").exists()
    # usable: 2 of 3 names with bids = 0.667 < 0.8 -> not usable; then a good snapshot is usable
    ok, why = snapshot.usable(t0)
    assert not ok and "of names with bids" in why, why
    c = json.load(open(d / "_complete.json"))
    c.update(ok_share=1.0)
    json.dump(c, open(d / "_complete.json", "w"))
    ok, why = snapshot.usable(t0)
    assert ok, why
    # a snapshot started before the options close, or on another day, is refused
    c.update(started_ny="2026-12-10 15:30:00")
    json.dump(c, open(d / "_complete.json", "w"))
    assert not snapshot.usable(t0)[0]
    c.update(started_ny="2026-12-11 01:00:00")
    json.dump(c, open(d / "_complete.json", "w"))
    assert not snapshot.usable(t0)[0]
    assert live.ny_now is live_ny
    print("test_take_and_usable ok:", {k: rec[k] for k in ("n_names", "n_ok", "no_bids", "retries")})


def test_market_coverage():
    df = pd.DataFrame({"section": ["exit", "exit", "exit", "events.move", "events.move", "supply_gpu"],
                       "event": ["target", "target", "stop", "straddle_move", "R_q05", "p_x"],
                       "market": [0.4, None, 0.3, 0.1, None, None]})
    cov = edgerun.market_coverage(df)
    assert cov == {"exits_target": "1/2", "events_straddle": "1/1", "supply_rows_with_market": "0/1"}, cov
    print("test_market_coverage ok:", cov)


def test_crumb_guard():
    from . import chains
    assert chains.install_yahoo_crumb_guard()
    from yfinance.data import YfData
    assert getattr(YfData, "_edge_crumb_guard", False)
    p = chains.Pacer(spacing=0.0, max_tries=3, base_sleep=0.01)
    t = FakeTicker("AAA", [pd.Timestamp("2026-12-18")], empty_first=2)
    ex = chains.yahoo_expiries(t, p)
    assert ex == [pd.Timestamp("2026-12-18")] and p.retries == 2, (ex, p.retries)
    t2 = FakeTicker("BBB", [pd.Timestamp("2026-12-18")], empty_first=5)
    try:
        chains.yahoo_expiries(t2, chains.Pacer(spacing=0.0, max_tries=3, base_sleep=0.01))
        raise AssertionError("an always-empty expiry list must raise")
    except RuntimeError as ex2:
        assert "empty expiry list" in str(ex2)
    print("test_crumb_guard ok")


# Amendment A10 ------------------------------------------------------------------------------------------------------
def _detail(K, exp, sb, contract=None):
    return (f"expiry {exp}; strike {K:g}; entry(ask) 45.25; bid 43.20; limit 54.30 (1.2x); sell-by {sb} (62 sessions); "
            f"IV(K) 0.5046" + (f"; contract {contract}" if contract else ""))


def _call_runs(tmp: Path) -> Path:
    """A synthetic outputs/edge/runs: two record run files with call rows, a tagged run and a companion file."""
    runs = tmp / "runs"
    runs.mkdir()

    def row(run, key, sb, exp, K, ev="target", section="call", contract=None):
        return {"run": run, "section": section, "key": key, "event": ev, "exit_day": sb,
                "detail": _detail(K, exp, sb, contract), "model": 0.5}
    a = [row("2026-12-10_am", "SMH_C_20270319_415_3m_t20", "2027-03-12", "2027-03-19", 415),
         row("2026-12-10_am", "SMH_C_20270319_415_3m_t20", "2027-03-12", "2027-03-19", 415, ev="time"),
         row("2026-12-10_am", "SMH_C_20270219_415_2m_t2x", "2027-02-11", "2027-02-19", 415),
         row("2026-12-10_am", "SMH_C_20261218_400_2m_t2x", "2026-12-10", "2026-12-18", 400),   # sell-by passed
         row("2026-12-10_am", "NVDA", "2027-01-20", "", 0, section="exit")]
    b = [row("2026-12-11_pm", "SMH_C_20270319_415_3m_t20", "2027-03-12", "2027-03-19", 415,
             contract="SMH270319C00415000"),
         row("2026-12-11_pm", "SMH_C_20270319_420_3m_t20", "2027-03-12", "2027-03-19", 420,
             contract="SMH270319C00420000")]
    pd.DataFrame(a).to_csv(runs / "2026-12-10_am.csv", index=False)
    pd.DataFrame(b).to_csv(runs / "2026-12-11_pm.csv", index=False)
    pd.DataFrame([row("2026-12-11_am_dev", "SMH_C_20270416_430_3m_t20", "2027-04-09", "2027-04-16", 430)]).to_csv(
        runs / "2026-12-11_am_dev.csv", index=False)
    pd.DataFrame([row("2026-12-11_pm", "SMH_C_20270416_440_3m_t20", "2027-04-09", "2027-04-16", 440)]).to_csv(
        runs / "2026-12-11_pm.exits.csv", index=False)
    return runs


def test_logged_call_contracts():
    tmp = Path(tempfile.mkdtemp())
    try:
        runs = _call_runs(tmp)
        t0 = pd.Timestamp("2026-12-11")
        cc = snapshot.logged_call_contracts(t0, runs)
        assert [c["contract"] for c in cc] == ["SMH270219C00415000", "SMH270319C00415000", "SMH270319C00420000"], cc
        c3 = cc[1]
        assert c3["runs"] == ["2026-12-10_am", "2026-12-11_pm"] and c3["keys"] == ["SMH_C_20270319_415_3m_t20"], c3
        assert c3["sell_by"] == pd.Timestamp("2027-03-12") and c3["expiry"] == pd.Timestamp("2027-03-19"), c3
        assert c3["strike"] == 415.0 and c3["root"] == "SMH"
        # on the sell-by itself the contract is still archived; the day after it is not
        on = [c["contract"] for c in snapshot.logged_call_contracts(pd.Timestamp("2027-02-11"), runs)]
        after = [c["contract"] for c in snapshot.logged_call_contracts(pd.Timestamp("2027-02-12"), runs)]
        assert "SMH270219C00415000" in on and "SMH270219C00415000" not in after, (on, after)
        # add_call_targets: SMH's row gets the expiries; a root without a live row gets a call-only row
        fut = pd.bdate_range("2026-12-14", periods=140)
        rows = {"SMH": {"H": 63, "exit_day": fut[62], "react": None}}
        info = {}
        snapshot.add_call_targets(rows, info, t0, runs)
        assert rows["SMH"]["call_expiries"] == [pd.Timestamp("2027-02-19"), pd.Timestamp("2027-03-19")], rows
        assert [c["contract"] for c in info["call_contracts"]] == [c["contract"] for c in cc]
        assert info["call_contracts"][1] == {"contract": "SMH270319C00415000", "name": "SMH", "expiry": "2027-03-19",
                                             "strike": 415.0, "sell_by": "2027-03-12",
                                             "keys": ["SMH_C_20270319_415_3m_t20"]}, info
        rows2 = {}
        snapshot.add_call_targets(rows2, {}, t0, runs)
        assert rows2["SMH"]["call_only"] and rows2["SMH"]["call_expiries"], rows2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"contracts": len(cc)}


def test_needed_expiries_calls():
    fut = pd.bdate_range("2026-12-14", periods=140)
    exps = [pd.Timestamp(x) for x in ("2026-12-18", "2027-01-15", "2027-02-19", "2027-03-19", "2027-06-18")]
    far, unlisted = pd.Timestamp("2027-06-18"), pd.Timestamp("2027-09-17")
    rows = {"SMH": {"H": 63, "exit_day": fut[62], "react": None}}
    base = snapshot.needed_expiries("SMH", exps, rows, {}, fut)
    assert far not in base, base                                     # not in SMH's own plan
    rows["SMH"]["call_expiries"] = [far, unlisted]
    need = snapshot.needed_expiries("SMH", exps, rows, {}, fut)
    assert need == sorted(set(base) | {far}), need                    # listed call expiry added; unlisted not
    only = {"SMH": {"H": 0, "exit_day": None, "react": None, "call_only": True, "call_expiries": [far]}}
    assert snapshot.needed_expiries("SMH", exps, only, {}, fut) == [far]
    return {"need": [f"{e:%m-%d}" for e in need]}


def test_plan_targets_calls():
    """plan_targets wires the logged contracts in (calendar and events stubbed: nothing is fetched)."""
    from . import events as evm
    tmp = Path(tempfile.mkdtemp())
    saved = (live.calendar_live, evm.session_frame, evm.build_events, live.RUNS)
    try:
        live.RUNS = _call_runs(tmp)
        live.calendar_live = lambda names, t0: (None, pd.DataFrame(columns=["name", "report_date", "timing", "source",
                                                                             "flags"]), {})
        evm.session_frame = lambda t0, run, now: {"t_b": t0, "origin_convention": "origin_is_base_session"}
        evm.build_events = lambda sf, names, nxt: []
        rows, _, info = snapshot.plan_targets(pd.Timestamp("2026-12-11"), pd.Timestamp("2026-12-11 18:25"))
    finally:
        live.calendar_live, evm.session_frame, evm.build_events, live.RUNS = saved
        shutil.rmtree(tmp, ignore_errors=True)
    assert rows["SMH"]["call_expiries"] == [pd.Timestamp("2027-02-19"), pd.Timestamp("2027-03-19")], rows["SMH"]
    assert not rows["SMH"].get("call_only") and rows["SMH"]["H"] >= 1
    assert len(info["call_contracts"]) == 3 and "SPY" in rows
    return {"SMH_call_expiries": [f"{e:%Y-%m-%d}" for e in rows["SMH"]["call_expiries"]]}


class FakeChainTicker(FakeTicker):
    """FakeTicker whose chains carry Yahoo's contractSymbol, as yfinance's do."""

    def option_chain(self, e):
        ch = super().option_chain(e)
        sym = [f"{self.nm}{pd.Timestamp(e):%y%m%d}C{int(k * 1000):08d}" for k in ch.calls["strike"]]
        ch.calls["contractSymbol"] = sym
        ch.calls["volume"], ch.calls["openInterest"] = 7.0, 120.0
        ch.calls["lastTradeDate"] = pd.Timestamp("2026-12-10 20:59", tz="UTC")
        return ch


class FakeContract:
    """yfinance-like Ticker of one option contract: history() as yfinance returns it (tz-aware daily index)."""

    def __init__(self, mode="ok"):
        self.mode, self.kw = mode, None

    def history(self, **kw):
        self.kw = kw
        if self.mode == "error":
            raise ValueError("no price data found")
        if self.mode == "empty":
            return pd.DataFrame()
        idx = pd.DatetimeIndex(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"], tz="America/New_York")
        return pd.DataFrame({"Open": [1.0, 1.1, 1.2, 1.3], "High": [1.2, 1.3, 1.5, 1.6], "Low": [0.9, 1.0, 1.1, 1.2],
                             "Close": [1.1, 1.2, 1.4, 1.5], "Volume": [10, 0, 25, 30], "Dividends": 0.0,
                             "Stock Splits": 0.0}, index=idx)


@_with_tmp_chain_dir
def test_take_calls_and_spy(tmp):
    t0 = pd.Timestamp("2026-12-10")
    exps = [pd.Timestamp(x) for x in ("2026-12-18", "2027-01-15")]
    fut = pd.bdate_range("2026-12-11", periods=140)
    calls = [{"contract": "SMH270115C00100000", "name": "SMH", "expiry": "2027-01-15", "strike": 100.0,
              "sell_by": "2027-01-08", "keys": ["SMH_C_20270115_100_2m_t2x"]},
             {"contract": "SMH270115C00110000", "name": "SMH", "expiry": "2027-01-15", "strike": 110.0,
              "sell_by": "2027-01-08", "keys": ["SMH_C_20270115_110_2m_t2x"]},
             {"contract": "SMH270115C00105000", "name": "SMH", "expiry": "2027-01-15", "strike": 105.0,
              "sell_by": "2027-01-08", "keys": ["SMH_C_20270115_105_2m_t2x"]}]

    def plan(spy=True, call_rows=True):
        rows = {"SMH": {"H": 20, "exit_day": fut[19], "react": None,
                        "call_expiries": [pd.Timestamp("2027-01-15")] if call_rows else []}}
        if spy:
            rows["SPY"] = {"H": 21, "exit_day": fut[20], "react": None}
        return lambda t0_, now_: (rows, {}, {"n_events": 0, "call_contracts": calls if call_rows else []})

    con = {"SMH270115C00100000": FakeContract("ok"), "SMH270115C00110000": FakeContract("error"),
           "SMH270115C00105000": FakeContract("empty")}

    def run(spy_ticker, spy=True, call_rows=True):
        tick = {"SMH": FakeChainTicker("SMH", exps), "SPY": spy_ticker}
        orig = snapshot.plan_targets
        snapshot.plan_targets = plan(spy, call_rows)
        try:
            return snapshot.take(t0, pd.Timestamp("2026-12-10 18:25"), spacing=0.0,
                                 fetch=lambda nm: con[nm] if nm in con else tick[nm])
        finally:
            snapshot.plan_targets = orig

    rec = run(FakeTicker("SPY", exps))
    d = snapshot.snapshot_dir(t0)
    assert rec["spy_ok"] is True and rec["spy_reason"].startswith("ok: "), rec
    assert snapshot.spy_status(t0) == (True, rec["spy_reason"])
    q = json.load(open(d / snapshot.CALL_QUOTES))
    assert q["t0"] == "2026-12-10" and q["started_ny"] == "2026-12-10 18:25:00", q
    c = q["contracts"]["SMH270115C00100000"]
    assert c["status"] == "ok" and c["bid"] == 1.0 and c["ask"] == 1.2 and c["last"] == 1.1, c
    assert abs(c["mark"] - 1.1) < 1e-12 and c["volume"] == 7.0 and c["open_interest"] == 120.0, c
    assert c["sell_by"] == "2027-01-08" and c["ohlc_rows"] == 3 and c["underlying_price"] == 100.0, c
    assert q["contracts"]["SMH270115C00110000"]["ohlc_rows"] == 0
    assert q["contracts"]["SMH270115C00105000"]["ohlc_rows"] == 0
    o = pd.read_parquet(d / snapshot.CALL_OHLC)
    assert list(o["contract"].unique()) == ["SMH270115C00100000"], o
    assert [f"{x:%Y-%m-%d}" for x in o["date"]] == ["2026-12-08", "2026-12-09", "2026-12-10"], o   # not after t0
    assert o["high"].tolist() == [1.2, 1.3, 1.5] and o["volume"].tolist() == [10, 0, 25] and "fetched_ny" in o, o
    kw = con["SMH270115C00100000"].kw
    assert kw["interval"] == "1d" and kw["end"] == "2026-12-11" and not kw["auto_adjust"], kw
    comp = json.load(open(d / "_complete.json"))
    assert comp["call_contracts"]["SMH270115C00100000"]["status"] == "ok"
    assert "SMH270115C00110000" in comp["call_errors"] and "SMH270115C00105000" not in comp["call_errors"], comp
    # SPY alone failing: the snapshot still passes on its share of names, and spy_ok says why
    bad = FakeTicker("SPY", exps)
    bad.option_chain = lambda e: (_ for _ in ()).throw(KeyError("chain unavailable"))
    rec2 = run(bad)
    assert rec2["spy_ok"] is False and rec2["spy_reason"].startswith("error: KeyError"), rec2
    assert snapshot.spy_status(t0)[0] is False
    rec3 = run(FakeTicker("SPY", exps, bids=False))
    assert rec3["spy_ok"] is False and rec3["spy_reason"].startswith("no_bids"), rec3
    rec4 = run(FakeTicker("SPY", exps), spy=False)
    assert rec4["spy_ok"] is False and rec4["spy_reason"] == "not_planned", rec4
    # no logged contracts: no call archive
    (d / snapshot.CALL_QUOTES).unlink()
    (d / snapshot.CALL_OHLC).unlink()
    rec5 = run(FakeTicker("SPY", exps), call_rows=False)
    assert not (d / snapshot.CALL_QUOTES).exists() and rec5["call_contracts"] == {} and rec5["spy_ok"], rec5
    # a completion record from before A10 has no spy_ok; a missing one is not ok either
    comp = json.load(open(d / "_complete.json"))
    comp.pop("spy_ok")
    json.dump(comp, open(d / "_complete.json", "w"))
    ok, why = snapshot.spy_status(t0)
    assert not ok and "before Amendment A10" in why, why
    (d / "_complete.json").unlink()
    assert snapshot.spy_status(t0)[0] is False
    return {"spy": [rec["spy_reason"], rec2["spy_reason"], rec3["spy_reason"], rec4["spy_reason"]],
            "ohlc_rows": int(len(o))}


def test_parse_call_row():
    det = ("expiry 2027-03-19; strike 415; entry(ask) 45.25; bid 43.20; limit 54.30 (1.2x); sell-by 2027-03-12 (62 "
           "sessions); IV(K) 0.5046; B1 vol 0.6376; contract SMH270319C00415000; event A10: traded high >= limit")
    c = snapshot.parse_call_row("SMH_C_20270319_415_3m_t20", det, "2027-03-12")
    assert c["contract"] == "SMH270319C00415000" and c["limit"] == 54.30 and c["entry"] == 45.25, c
    assert c["sell_by"] == pd.Timestamp("2027-03-12") and c["expiry"] == pd.Timestamp("2027-03-19"), c
    old = snapshot.parse_call_row("SMH_C_20270219_412.5_2m_t2x", "expiry 2027-02-19; limit 78.30 (2x); "
                                  "sell-by 2027-02-11 (42 sessions)", float("nan"))
    assert old["contract"] == "SMH270219C00412500" and old["sell_by"] == pd.Timestamp("2027-02-11"), old
    assert np.isnan(old["entry"]) and snapshot.parse_call_row("NVDA", det, "2027-01-20") is None
    return {"contract": c["contract"]}


TESTS = (test_needed_expiries, test_take_and_usable, test_market_coverage, test_crumb_guard,
         test_logged_call_contracts, test_needed_expiries_calls, test_plan_targets_calls, test_take_calls_and_spy,
         test_parse_call_row)

if __name__ == "__main__":
    for t in TESTS:
        out = t()
        if out is not None:
            print(f"{t.__name__}: {out}")
    print("all snapshot tests passed")
