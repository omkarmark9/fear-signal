"""Tests for Amendment A11's scorer changes (research/edge/PREREG_P.md, A11 points D-T0(a) and D-SCORER), on synthetic
data only; no network (pressdata._get raises, yfinance is replaced by a stub).

  python -m research.edge.tests_a11_scorer

D-SCORER (a RETRO correctness fix of the scorer): a session's bar counts as its close only if it was fetched after that
session's close. The record's bar files (exits, drops, events) already obey it (a pm file's origin row is dropped, an am
file is written the next morning; test_record_bars_never_pre_close, which holds before and after A11); the cached Cboe
VIX/VIX3M files and the S&P 500 panel of the gauge did not: a pm run refreshes them at 14:53, and a scorer run after
16:30 the same day, before the cache ages out (3 and 6 hours), read the session so far as its close. From A11 the
loaders attach the file's capture time and the scorer cuts each at pressdata.counts_through (the 16:30 rule at the
file's mtime); the S&P 500 panel, which a refresh merges into rather than replaces, drops the rows dated after the
replaced file's counts_through before merging, so no pre-close row survives a later write (a ticker whose download
failed; test_spx_refresh_drops_pre_close_rows). D-T0(a): resolved_on on the pressure and events/supply rows (the exit
and drop rows: tests_earlystop).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

from . import pressdata as pdx

NY = "America/New_York"
D = pd.Timestamp("2026-12-11")          # a Friday session
D1 = pd.Timestamp("2026-12-10")


def _set_mtime(fn: Path, ny: str) -> None:
    t = pd.Timestamp(ny, tz=NY).timestamp()
    os.utime(fn, (t, t))


def _no_get(*a, **k):
    raise OSError("network blocked (test)")


def _yf_stub():
    m = types.ModuleType("yfinance")
    m.download = lambda *a, **k: pd.DataFrame()
    return m


def _cboe_csv(fn: Path, dates, level: float) -> None:
    pd.DataFrame({"DATE": [f"{d:%m/%d/%Y}" for d in dates], "OPEN": level, "HIGH": level, "LOW": level,
                  "CLOSE": [level + i * 0.01 for i in range(len(dates))]}).to_csv(fn, index=False)


def _yahoo_long(dates) -> pd.DataFrame:
    rows = []
    for t, lv in (("^VIX", 20.0), ("^VIX3M", 21.0), ("SPY", 600.0)):
        for d in dates:
            rows.append({"date": d, "ticker": t, "open": lv, "high": lv, "low": lv, "close": lv, "adj_close": lv,
                         "volume": 1.0})
    return pd.DataFrame(rows)


class _Patch:
    """Point pressdata and pressure at a temporary cache and stub every fetch; restore on exit."""

    def __enter__(self):
        from . import pressure
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "pressure").mkdir()
        (self.tmp / "fred").mkdir()
        self.old = (pdx.PDIR, pdx.FRED_DIR, pdx._get, pdx.yahoo, pressure.PDIR, pressure.gauge_replica,
                    sys.modules.get("yfinance"))
        pdx.PDIR, pdx.FRED_DIR, pdx._get = self.tmp / "pressure", self.tmp / "fred", _no_get
        pressure.PDIR = self.tmp / "pressure"
        sys.modules["yfinance"] = _yf_stub()
        return self

    def __exit__(self, *exc):
        from . import pressure
        (pdx.PDIR, pdx.FRED_DIR, pdx._get, pdx.yahoo, pressure.PDIR, pressure.gauge_replica, yf) = self.old
        if yf is not None:
            sys.modules["yfinance"] = yf
        else:
            sys.modules.pop("yfinance", None)
        shutil.rmtree(self.tmp, ignore_errors=True)
        return False


def test_counts_through_rule():
    """counts_through = the last session closed (16:30 New York) when the file was written."""
    with tempfile.TemporaryDirectory() as d:
        fn = Path(d) / "x.csv"
        fn.write_text("x\n")
        for ny, want in (("2026-12-11 14:53", D1), ("2026-12-11 16:29", D1), ("2026-12-11 16:45", D),
                         ("2026-12-12 10:00", D), ("2026-12-14 06:35", D)):
            _set_mtime(fn, ny)
            assert pdx.counts_through(fn) == want, (ny, pdx.counts_through(fn))
            assert pdx.captured_ny(fn) == pd.Timestamp(ny)
        assert pdx.counts_through(Path(d) / "missing.csv") is None and pdx.capture_attrs(Path(d) / "missing") == {}
    s = pd.Series([1.0, 2.0], index=[D1, D])
    assert pdx.capture_cut(s) is s                                   # no attr (a stub): unchanged
    s.attrs["counts_through"] = D1
    assert list(pdx.capture_cut(s).index) == [D1]
    return {"ok": True}


def test_cboe_capture_cut_vix_ratio():
    """A Cboe file fetched at 14:53 on D holds a row for D (the session so far): the scorer's VIX/VIX3M ratio leaves
    it out (the row stays pending); fetched at 16:45 the row counts. Fails before A11 (D was read as a close)."""
    from . import pressres
    out = {}
    with _Patch() as p:
        dates = pd.bdate_range("2026-11-02", D)
        _cboe_csv(p.tmp / "pressure" / "cboe_VIX.csv", dates, 20.0)
        _cboe_csv(p.tmp / "pressure" / "cboe_VIX3M.csv", dates, 21.0)
        pdx.yahoo = lambda *a, **k: _yahoo_long(pd.bdate_range("2026-11-02", D1))   # Yahoo has no D close either
        for ny, last in (("2026-12-11 14:53", D1), ("2026-12-11 16:45", D)):
            for n in ("VIX", "VIX3M"):
                _set_mtime(p.tmp / "pressure" / f"cboe_{n}.csv", ny)
            r = pressres.Series(D).vix_ratio()
            assert r.index.max() == last, (ny, r.index.max())
            out[ny] = str(r.index.max().date())
        # the loader's values are unchanged: the run builders read the file as before
        v = pdx.cboe("VIX")
        assert v.index.max() == D and v.attrs["counts_through"] == D and len(v) == len(dates)
    return out


def test_vix_closes_capture_cut():
    """Section 10's and the early stop's VIX closes (scoreedge.vix_closes): the Cboe row of D fetched at 14:53 on D is
    dropped (listed under capture_cut) and FRED, which posts official closes only, fills nothing for D. Fails before
    A11 (D's value so far counted as its close, e.g. for a selloff day)."""
    from . import scoreedge
    with _Patch() as p:
        dates = pd.bdate_range("2026-06-01", D)
        _cboe_csv(p.tmp / "pressure" / "cboe_VIX.csv", dates, 20.0)
        pd.DataFrame({"observation_date": [f"{d:%Y-%m-%d}" for d in dates[:-1]], "VIXCLS": 20.0}).to_csv(
            p.tmp / "fred" / "VIXCLS.csv", index=False)
        _set_mtime(p.tmp / "pressure" / "cboe_VIX.csv", "2026-12-11 14:53")
        v, info = scoreedge.vix_closes(cutoff=D, refresh=False)
        assert v.index.max() == D1 and info["stale"] and info["capture_cut"]["cboe_VIX"]["dropped"] == ["2026-12-11"]
        _set_mtime(p.tmp / "pressure" / "cboe_VIX.csv", "2026-12-11 17:05")
        v2, info2 = scoreedge.vix_closes(cutoff=D, refresh=False)
        assert v2.index.max() == D and not info2["stale"] and "capture_cut" not in info2
    return {"used_through_1453": str(v.index.max().date()), "used_through_1705": str(v2.index.max().date())}


def test_spx_capture_cut_gauge():
    """The gauge's S&P 500 panel refreshed at 14:53 on D: the scorer's gauge (c9 `fires`) has no value for D until a
    panel fetched after D's close; values for earlier dates are unchanged. Fails before A11."""
    from . import pressres, pressure
    with _Patch() as p:
        dates = pd.bdate_range("2026-11-02", D)
        pd.DataFrame([{"date": d, "ticker": t, "close": 100.0, "adj_close": 100.0} for d in dates
                      for t in ("AAA", "BBB")]).to_parquet(p.tmp / "pressure" / "spx_panel.parquet", index=False)
        pdx.yahoo = lambda *a, **k: _yahoo_long(dates)
        G = pd.DataFrame({"FG": np.linspace(30, 10, len(dates))}, index=dates)
        pressure.gauge_replica = lambda y, spx: G
        _set_mtime(p.tmp / "pressure" / "spx_panel.parquet", "2026-12-11 14:53")
        g = pressres.Series(D).gauge()
        assert g.index.max() == D1 and g.equals(G["FG"].loc[:D1])
        _set_mtime(p.tmp / "pressure" / "spx_panel.parquet", "2026-12-11 16:40")
        g2 = pressres.Series(D).gauge()
        assert g2.index.max() == D and g2.equals(G["FG"])
    return {"ok": True}


def test_spx_refresh_drops_pre_close_rows():
    """The panel's capture time is the file's, so a pre-close row must not survive a later write: a refresh after D's
    close in which one ticker's download fails (BBB: all NaN, as yfinance reports a failed symbol) used to keep BBB's
    14:53 value for D in a file whose counts_through is D, i.e. as D's close. From A11 the refresh drops the rows
    dated after the replaced file's counts_through before merging: BBB has no D row (missing, not stale), AAA has
    its post-close value, earlier rows are unchanged. Fails before A11's spx_panel guard."""
    from . import pressure
    with _Patch() as p:
        fn = p.tmp / "pressure" / "spx_panel.parquet"
        dates = pd.bdate_range("2026-11-02", D)
        rows = [{"date": d, "ticker": t, "close": (50.0 if d == D else 100.0), "adj_close": (50.0 if d == D else 100.0)}
                for d in dates for t in ("AAA", "BBB")]                    # D's 50.0: the 14:53 value so far
        pd.DataFrame(rows).to_parquet(fn, index=False)
        _set_mtime(fn, "2026-12-11 14:53")                                # written by D's pm run: counts_through D1
        idx = pd.DatetimeIndex(pd.bdate_range("2026-11-27", D), name="Date")
        cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["Close", "Adj Close"]])
        got = pd.DataFrame(np.nan, index=idx, columns=cols)
        got[("AAA", "Close")] = got[("AAA", "Adj Close")] = 100.0
        got.loc[D, [("AAA", "Close"), ("AAA", "Adj Close")]] = 101.0     # AAA's official close; BBB failed (NaN)
        sys.modules["yfinance"].download = lambda *a, **k: got
        pressure.spx_panel(max_age_h=0.0)                                   # a refresh after the close
        _set_mtime(fn, "2026-12-11 17:00")                                # the refresh's write: counts_through D
        panel = pressure.spx_panel(max_age_h=1e9)                           # read back, no refresh
        assert panel.attrs["counts_through"] == D
        cut = panel[panel["date"] <= pd.Timestamp(panel.attrs["counts_through"])]
        on_d = cut[cut["date"] == D].set_index("ticker")["close"]
        assert on_d.to_dict() == {"AAA": 101.0}, on_d.to_dict()            # no 14:53 value stands as D's close
        early = cut[cut["date"] < D]
        assert len(early) == 2 * (len(dates) - 1) and (early["close"] == 100.0).all()
    return {"rows_on_D": on_d.to_dict()}


def test_record_bars_never_pre_close():
    """Determination for the exits, drops and events (D-SCORER): the record's bar files never give a session's bar
    before its close. A pm file's origin row (the 14:53 bar) is dropped even when the scorer's cutoff is that session;
    the next morning's am file supplies it. Holds before and after A11 (no change was needed)."""
    from . import scoreedge
    tmp = Path(tempfile.mkdtemp())
    old = scoreedge.ROOT
    try:
        yl = tmp / "data" / "raw" / "edge" / "yahoo_live"
        yl.mkdir(parents=True)

        def bars(last):
            return pd.DataFrame([{"date": d, "ticker": "A", "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0,
                                  "adj_close": 10.0, "volume": 1.0} for d in pd.bdate_range("2026-12-01", last)])
        bars(D1).to_parquet(yl / "daily_20261210_am.parquet", index=False)
        bars(D).to_parquet(yl / "daily_20261211_pm.parquet", index=False)        # D's row: the session so far
        scoreedge.ROOT = tmp
        b = scoreedge.latest_bars(cutoff=D)
        assert b["date"].max() == D1
        bars(D).to_parquet(yl / "daily_20261211_am.parquet", index=False)        # written the next morning
        assert scoreedge.latest_bars(cutoff=D)["date"].max() == D
    finally:
        scoreedge.ROOT = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": True}


class _S:
    """A stub of pressres.Series (official series by accessor)."""

    def __init__(self, spy, par2):
        self.spy, self.par2 = spy, par2

    def yahoo(self, col, t):
        return self.spy

    def par(self, tenor):
        return self.par2


def test_pressure_rows_resolved_on():
    """D-T0(a): every resolved pressure row carries resolved_on: its first hit (y = 1), else its window's end (y = 0).
    Fails before A11 (no column)."""
    from . import pressres
    idx = pd.bdate_range("2026-12-01", "2026-12-16")
    spy = pd.Series(700.0, index=idx)
    spy.loc[pd.Timestamp("2026-12-14")] = 640.0
    S = _S(spy, pd.Series(3.5, index=idx))
    base = {"run": "2026-12-10_am", "origin": "2026-12-10", "section": "pressure", "horizon_sessions": 3,
            "exit_day": "2026-12-15", "model": 0.2, "market": 0.1, "other": np.nan, "asof_ny": "2026-12-11 06:40",
            "market_method": "x"}
    t = pd.DataFrame([dict(base, key="spy", event="close_le_650"), dict(base, key="ust2y_par", event="touch_ge_3.90")])
    got = {(r["key"], r["y"]): r["resolved_on"] for r in pressres.score_pressure(t, S)}
    assert got == {("spy", 1): "2026-12-14", ("ust2y_par", 0): "2026-12-15"}, got
    return got


def test_scorex_rows_resolved_on():
    """D-T0(a): an events.move row resolves on its exit_day close; a row resolved from the outcome log on the New York
    date of its publication (an aware time is converted to New York first). Fails before A11 (no column)."""
    from . import scorex
    with tempfile.TemporaryDirectory() as d:
        fn = Path(d) / "2026-12-16_pm.csv"
        note = "R = official close on exit_day 2026-12-18 / official close on 2026-12-17 (split-adjusted)"
        rows = [{"run": "2026-12-16_pm", "section": "events.move", "key": "MU:2026-12-17", "event": "R_q50",
                 "model": 0.0, "market": 0.01, "unit": "ret", "asof_ny": "2026-12-16 14:55", "exit_day": "2026-12-18",
                 "flags": "", "note": note},
                {"run": "2026-12-16_pm", "section": "supply_kr", "key": "kr_semis_2026-12", "event": "p_gt_100",
                 "model": 0.6, "market": np.nan, "unit": "prob", "asof_ny": "2026-12-11 06:40", "exit_day": "",
                 "flags": "", "note": ""},
                {"run": "2026-12-16_pm", "section": "supply_kr", "key": "kr_semis_2026-11", "event": "p_gt_100",
                 "model": 0.6, "market": np.nan, "unit": "prob", "asof_ny": "2026-11-20 06:40", "exit_day": "",
                 "flags": "", "note": ""}]
        pd.DataFrame(rows).to_csv(fn, index=False)
        by = {"MU": pd.DataFrame({"close": [100.0, 110.0]}, index=pd.DatetimeIndex(["2026-12-17", "2026-12-18"]))}
        qty = {("kr_semis_2026-12", "value"): (120.0, pd.Timestamp("2026-12-15 08:30")),
               ("kr_semis_2026-11", "value"): (90.0, pd.Timestamp("2026-12-01 22:00"))}
        recs, _ = scorex.score_file(fn, by, qty, {})
        got = {r["key"]: r["resolved_on"] for r in recs}
    assert got == {"MU:2026-12-17": "2026-12-18", "kr_semis_2026-12": "2026-12-15", "kr_semis_2026-11": "2026-12-01"}, got
    assert scorex.ny_date(pd.Timestamp("2026-12-02 03:00", tz="UTC")) == "2026-12-01" and scorex.ny_date(pd.NaT) == ""
    return got


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in tests:
        r = f()
        print("ok", f.__name__, r if r is not None else "")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
