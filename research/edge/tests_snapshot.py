"""Tests for the evening close snapshot (snapshot.py) and its use by the am run. No network.

  python -m research.edge.tests_snapshot
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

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


if __name__ == "__main__":
    test_needed_expiries()
    test_take_and_usable()
    test_market_coverage()
    test_crumb_guard()
    print("all snapshot tests passed")
