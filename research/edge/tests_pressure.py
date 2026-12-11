"""Checks for the ask-2 pressure engine (run: python -m research.edge.tests_pressure). Synthetic inputs only.

1. Random-walk FHS: the standardized pool has unit variance; h-step cumulative variance is h sigma^2.
2. Barrier helpers: first_hit / p_within; logit interpolation reproduces its end points.
3. The one-factor copula: rho = 0 gives the independence union; rho > 0 gives a smaller union; one event
   gives its own probability.
4. VIX ratio paths: with no GARCH dynamics the AR(1) mean is c / (1 - phi).
5. The Brownian-bridge touch probability equals a fine-grid simulation of the bridge minimum.
6. The kernel analog returns the conditional frequency on a synthetic series where it is known.
7. pressres: C4, the shock rule, touch/close/ratio/OAS/ev5/SPY/C9 resolutions and the judgmental event log
   on synthetic series; y = 1 resolves early, y = 0 only when the window is complete.
8. pressval: logistic recalibration of calibrated forecasts has slope ~1 and intercept ~0; the moving-block
   bootstrap error of an iid mean is ~ sd / sqrt(n); the percentile rank is 100 x share of the window <= value.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import pressres, pressure, pressval


def test_rw():
    rng = np.random.default_rng(1)
    d = pd.Series(rng.standard_normal(3000) * 5.0, index=pd.bdate_range("2014-01-01", periods=3000))
    pool = pressure.rw_pool(d, "2015-01-01", "2030-01-01")
    P = pressure.rw_paths(2.0, pool, 21, 200_000, rng)
    v1, v21 = P[:, 0].var(), P[:, 20].var()
    assert abs(pool.std() - 1) < 1e-9
    assert abs(v1 / 4.0 - 1) < 0.02 and abs(v21 / (21 * 4.0) - 1) < 0.02, (v1, v21)
    return {"pool_sd": round(float(pool.std()), 6), "var1/4": round(v1 / 4, 3), "var21/84": round(v21 / 84, 3)}


def test_helpers():
    m = np.array([[0, 0, 1], [1, 0, 0], [0, 0, 0]], bool)
    fh = pressure.first_hit(m)
    assert list(fh) == [2, 0, 3]
    assert pressure.p_within(fh, 1) == 1 / 3 and pressure.p_within(fh, 3) == 2 / 3
    a = pressure.logit_interp(0.2, 0.05, 5.00, 5.10, 5.00)
    b = pressure.logit_interp(0.2, 0.05, 5.00, 5.10, 5.10)
    c = pressure.logit_interp(0.2, 0.05, 5.00, 5.10, 5.05)
    assert abs(a - 0.2) < 1e-9 and abs(b - 0.05) < 1e-9 and 0.05 < c < 0.2
    return {"first_hit": fh.tolist(), "mid": round(c, 4)}


def test_copula():
    ps = [0.01, 0.05, 0.2, 0.08]
    ind = 1 - np.prod([1 - p for p in ps])
    u0 = pressure.union_copula(ps, rho=0.0, n=1_000_000)
    u3 = pressure.union_copula(ps, rho=0.3, n=1_000_000)
    one = pressure.union_copula([0.07], rho=0.3, n=1_000_000)
    assert abs(u0 - ind) < 0.002 and u3 < ind - 0.005 and abs(one - 0.07) < 0.002, (u0, u3, ind, one)
    return {"independence": round(ind, 4), "rho0": round(u0, 4), "rho0.3": round(u3, 4)}


def test_vix_paths():
    m = {"c": -0.1, "phi": 0.9, "omega": 0.01, "alpha": 0.0, "beta": 0.0,
         "pool": np.random.default_rng(2).standard_normal(5000)}
    P = pressure.vix_paths(m, 0.0, 0.01, 200, 20_000, np.random.default_rng(3))
    x = np.log(P[:, -1]) * 10
    assert abs(x.mean() - (-1.0)) < 0.01, x.mean()
    return {"mean_x_T": round(float(x.mean()), 4), "theory": -1.0}


def test_bridge():
    rng = np.random.default_rng(4)
    o, c, K, var = 100.0, 99.0, 98.5, 0.015 ** 2
    p_cf = float(pressure.bridge_touch_down(np.array([o]), np.array([c]), K, var)[0])
    n, steps = 100_000, 2000
    dt = 1.0 / steps
    W = np.cumsum(rng.standard_normal((n, steps)) * math.sqrt(var * dt), axis=1)
    t = np.arange(1, steps + 1) * dt
    B = math.log(o) + W - t * (W[:, -1:] - (math.log(c) - math.log(o)))
    p_mc = float((B.min(1) <= math.log(K)).mean())
    # a discretely monitored minimum misses crossings between grid points: compare with the continuous
    # formula at the Broadie-Glasserman shifted barrier K exp(-0.5826 sigma sqrt(dt))
    p_bg = float(pressure.bridge_touch_down(np.array([o]), np.array([c]), K * math.exp(-0.5826 * math.sqrt(var * dt)), var)[0])
    assert abs(p_bg - p_mc) < 0.006 and p_cf >= p_mc, (p_cf, p_bg, p_mc)
    return {"closed_form": round(p_cf, 4), "shifted_for_grid": round(p_bg, 4), "simulated_grid": round(p_mc, 4)}


def test_kernel():
    # alternating states: x = ln 1.05 is always followed by a close at ln 1.12; x = ln 0.90 never is
    idx = pd.bdate_range("2010-01-01", periods=600)
    v = np.where(np.arange(600) % 2 == 0, math.log(1.05), math.log(1.12))
    v[300:] = math.log(0.90)
    x = pd.Series(v, index=idx)
    k_hi = pressure.vix_kernel(x, math.log(1.05), (1, 5), 1.10)
    k_lo = pressure.vix_kernel(x, math.log(0.90), (1, 5), 1.10)
    assert k_hi[1] > 0.99 and k_lo[5] < 0.01, (k_hi, k_lo)
    return {"after_1.05": k_hi, "after_0.90": k_lo}


class _FakeS:
    def __init__(self, d):
        self.d = d

    def par(self, tenor):
        return self.d["y2"] if tenor == "2 Yr" else self.d["y30"]

    def yahoo(self, col, t):
        return self.d[(col, t)]

    def fred(self, s):
        return self.d[s]

    def vix_ratio(self):
        return self.d["vixr"]

    def gauge(self):
        return self.d["gauge"]


def test_resolution():
    D = pd.bdate_range("2026-06-01", periods=140)
    o = D[100]
    y2 = pd.Series(4.0, index=D)
    y2.iloc[105] = 4.52                         # +0.52 vs D[42]: C4 on at D[105]
    y30 = pd.Series(4.8, index=D)
    tyx = pd.Series(4.9, index=D)
    tyx.iloc[103] = 5.02                        # >= 5.00 and above the prior 20 closes: shock rule
    vixr = pd.Series(0.95, index=D)
    vixr.iloc[110] = 1.11
    hy = pd.Series(3.6, index=D)
    hy.iloc[120] = 4.7
    bb = pd.Series(2.0, index=D)
    bb.iloc[120] = 2.5
    bbb = pd.Series(1.0, index=D)
    bbb.iloc[120] = 1.2
    spy_c = pd.Series(710.0, index=D)
    spy_c.iloc[102] = 700.0
    spy_l = spy_c - 3.0
    gauge = pd.Series(30.0, index=D)
    gauge.iloc[102] = 12.0
    S = _FakeS({"y2": y2, "y30": y30, ("close", "^TYX"): tyx, "vixr": vixr, "BAMLH0A0HYM2": hy,
                "BAMLH0A1HYBB": bb, "BAMLC0A4CBBB": bbb, ("close", "SPY"): spy_c, ("low", "SPY"): spy_l,
                "gauge": gauge})

    def row(key, event, h, end_i):
        return pd.Series({"origin": f"{o:%Y-%m-%d}", "exit_day": f"{D[end_i]:%Y-%m-%d}", "key": key, "event": event,
                          "horizon_sessions": h})
    run_rows = pd.DataFrame([{"key": "spy", "event": "close_le_701.18", "horizon_sessions": 5},
                             {"key": "spy", "event": "close_le_701.18", "horizon_sessions": 1}])
    got = {}
    cases = [("ust2y_par", "c4_on", 5, 105, 1), ("ust2y_par", "c4_on", 1, 101, 0),
             ("ust2y_par", "touch_ge_4.50", 5, 105, 1), ("ust2y_par", "touch_ge_4.60", 21, 121, 0),
             ("ust30y_tyx", "shock_rule", 5, 105, 1), ("ust30y_tyx", "close_gt_5.481", 5, 105, 0),
             ("vix_vix3m", "close_ge_1.10", 21, 121, 1), ("vix_vix3m", "close_ge_1.10", 5, 105, 0),
             ("hy_oas", "gt_4.61", 21, 121, 1), ("credit", "ev5_hy_oas_with_bb_bbb", 21, 121, 1),
             ("spy", "close_le_701.18", 5, 105, 1), ("spy", "touch_le_705", 1, 101, 0),
             ("c9", "fires", 5, 105, 1), ("c9", "fires", 1, 101, 0)]
    for key, ev, h, ei, want in cases:
        r = pressres.resolve_row(row(key, ev, h, ei), S, run_rows)
        assert r is not None and r[0] == want, (key, ev, h, r, want)
        got[f"{key}:{ev}:h{h}"] = r[0]
    # an unfinished window with no hit is unresolved; a hit inside it resolves early
    late = row("hy_oas", "gt_4.61", 21, 139)
    S.d["BAMLH0A0HYM2"] = hy.iloc[:115]
    assert pressres.resolve_row(late, S, run_rows) is None
    S.d["BAMLH0A0HYM2"] = hy.iloc[:125]
    assert pressres.resolve_row(late, S, run_rows)[0] == 1
    # judgmental rows: no check -> unresolved; check through the end -> 0; a logged event -> 1
    with tempfile.TemporaryDirectory() as td:
        ev_f, ck_f = Path(td) / "ev.csv", Path(td) / "ck.csv"
        old = pressres.EVENTS, pressres.CHECKS
        pressres.EVENTS, pressres.CHECKS = ev_f, ck_f
        try:
            r1 = row("credit", "ev4_new_gate", 5, 105)
            assert pressres.resolve_row(r1, S, run_rows) is None
            pd.DataFrame([{"checked_on": "x", "checked_through": f"{D[106]:%Y-%m-%d}", "by": "t", "note": ""}]).to_csv(ck_f, index=False)
            assert pressres.resolve_row(r1, S, run_rows)[0] == 0
            pd.DataFrame([{"date": f"{D[103]:%Y-%m-%d}", "event": "ev4_new_gate", "source": "s", "note": ""}]).to_csv(ev_f, index=False)
            assert pressres.resolve_row(r1, S, run_rows)[0] == 1
            assert pressres.resolve_row(row("credit", "second_break", 5, 105), S, run_rows)[0] == 1
        finally:
            pressres.EVENTS, pressres.CHECKS = old
    return got


def test_pressval_helpers():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.02, 0.6, 40_000)
    y = (rng.random(40_000) < p).astype(float)
    rc = pressval.recal(p, y)
    assert abs(rc["slope"] - 1) < 0.06 and abs(rc["intercept"]) < 0.08, rc
    x = rng.standard_normal(4000)
    b = pressval.mbb(x, 10, B=3000)
    assert abs(b["se"] / (1 / math.sqrt(4000)) - 1) < 0.15, b
    s = pd.Series(np.arange(1, 801, dtype=float))
    r = pressure._prank(s, 756)
    assert abs(r.iloc[-1] - 100.0) < 1e-9
    return {"recal": {k: round(v, 3) for k, v in rc.items()}, "mbb_se_ratio": round(b["se"] * math.sqrt(4000), 3),
            "prank_last": float(r.iloc[-1])}


def test_yahoo_cache_partial_rows():
    """A9: the gauge cache is rewritten only when something was downloaded, and rows cached while their session was
    in progress are dropped (and re-downloaded) once that session has closed, so a 2:53pm bar never stands as a
    close; a failed refresh leaves the session missing rather than partial."""
    import shutil
    import sys
    import tempfile
    import types
    from pathlib import Path
    from . import pressdata as pdx
    tmp = Path(tempfile.mkdtemp())
    state = {"ct": pd.Timestamp("2026-12-10"), "rows": None, "calls": 0}

    def download(tickers, start=None, **kw):
        state["calls"] += 1
        if state["rows"] is None:
            return pd.DataFrame()
        frames = {}
        for t in (tickers if isinstance(tickers, list) else [tickers]):
            idx = pd.DatetimeIndex(state["rows"].index, name="Date")
            frames[t] = pd.DataFrame({"Open": state["rows"].values, "High": state["rows"].values,
                                      "Low": state["rows"].values, "Close": state["rows"].values,
                                      "Adj Close": state["rows"].values, "Volume": 1.0}, index=idx)
        return pd.concat(frames, axis=1)
    fake = types.SimpleNamespace(download=download)
    old = sys.modules.get("yfinance"), pdx.PDIR, pdx._complete_through
    try:
        sys.modules["yfinance"] = fake
        pdx.PDIR = tmp
        pdx._complete_through = lambda: state["ct"]
        tk = ["SPY"]
        # pm run of 12-11 at 14:53 (last complete session 12-10): history through 12-11's bar so far (100)
        state["rows"] = pd.Series([1.0, 2.0, 100.0], index=pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11"]))
        d = pdx.yahoo(tk, start="2026-12-01")
        assert float(d.loc[d["date"] == pd.Timestamp("2026-12-11"), "close"].iloc[0]) == 100.0
        side = json.load(open(tmp / "yahoo_long.complete.json"))
        assert side["complete_through"] == "2026-12-10", side
        # next morning (12-11 has closed), Yahoo down: the cached 12-11 row was partial, so it is dropped, the cache
        # file is not rewritten, and the next call retries
        state["ct"], state["rows"] = pd.Timestamp("2026-12-11"), None
        m0 = (tmp / "yahoo_long.parquet").stat().st_mtime_ns
        d = pdx.yahoo(tk, start="2026-12-01")
        assert d["date"].max() == pd.Timestamp("2026-12-10"), d
        assert (tmp / "yahoo_long.parquet").stat().st_mtime_ns == m0
        # Yahoo back: 12-11's official close (101) replaces the partial bar
        state["rows"] = pd.Series([2.0, 101.0], index=pd.to_datetime(["2026-12-10", "2026-12-11"]))
        d = pdx.yahoo(tk, start="2026-12-01")
        assert float(d.loc[d["date"] == pd.Timestamp("2026-12-11"), "close"].iloc[0]) == 101.0
        assert json.load(open(tmp / "yahoo_long.complete.json"))["complete_through"] == "2026-12-11"
        n = state["calls"]
        pdx.yahoo(tk, start="2026-12-01")                    # fresh and nothing closed since: no download
        assert state["calls"] == n
    finally:
        if old[0] is not None:
            sys.modules["yfinance"] = old[0]
        else:
            sys.modules.pop("yfinance", None)
        pdx.PDIR, pdx._complete_through = old[1], old[2]
        shutil.rmtree(tmp, ignore_errors=True)
    return {"ok": True}


def test_spy_dividend():
    """A9 (round 3): SPY's Q paths against dividend-consistent forwards around the ex-date, for every placement of
    the front and last expiries, and no P or Q drop once the ex-date is on or before t0. E[close_t] must equal
    (S_cum - amount x 1[ex on or before day t]) x exp(c t) (to the dividend's own carry, a few cents)."""
    from types import SimpleNamespace as NS
    from . import live
    div = {"ex": pd.Timestamp("2026-12-18"), "amount": 1.85}
    S_cum, c, H = 700.0, 0.036 / 252, 21

    def expiry(day, n, rate=False):
        D = math.exp(-c * n)
        day = pd.Timestamp(day)
        held = (not rate) and div["ex"] <= day
        F = (S_cum / D) if rate else (S_cum - div["amount"] * held) / D
        return (n, NS(expiry=pd.Timestamp(day), F=F, D=D, flags=["forward_from_rate"] if rate else []))
    cases = []
    for t0, f_day, l_day, f_rate, l_rate in (("2026-12-15", "2026-12-17", "2027-01-15", False, False),   # front < ex <= last
                                            ("2026-12-15", "2026-12-18", "2027-01-15", False, False),   # ex == front
                                            ("2026-12-16", "2026-12-21", "2027-01-15", False, False),   # ex < front
                                            ("2026-12-15", "2026-12-17", "2027-01-15", False, True),    # rate last
                                            ("2026-12-15", "2026-12-18", "2027-01-15", True, False),    # rate front
                                            ("2026-12-15", "2026-12-16", "2026-12-17", False, False)):  # ex beyond last
        t0 = pd.Timestamp(t0)
        fut = pressure.sessions_after(t0, H + 30)
        nf, nl = int((fut <= pd.Timestamp(f_day)).sum()), int((fut <= pd.Timestamp(l_day)).sum())
        pre = [expiry(f_day, nf, f_rate), expiry(l_day, nl, l_rate)]
        mu_q, src = live.q_carry(pre[0], pre[-1])
        S_impl = pre[0][1].F * pre[0][1].D
        dv = pressure.spy_div_plan(t0, fut, H, pre, src, mu_q, S_impl, div)
        worst = 0.0
        for t in (1, 2, 3, 5, H):
            mean = dv["S_q"] * math.exp(dv["g"] * t) * ((1 - dv["d_frac"]) if t - 1 >= dv["k_ex"] else 1.0)
            fwd = (S_cum - div["amount"] * (fut[t - 1] >= div["ex"])) * math.exp(c * t)
            worst = max(worst, abs(mean - fwd))
        assert worst < 0.02, (t0, f_day, l_day, f_rate, l_rate, dv, worst)
        cases.append(round(worst, 4))
    # on or after the ex-date S0 is ex-dividend: nothing is dropped, nothing added back
    for t0 in ("2026-12-18", "2026-12-21"):
        t0 = pd.Timestamp(t0)
        fut = pressure.sessions_after(t0, H + 30)
        assert pressure.div_k_ex(t0, fut, H, div) == H
        pre = [expiry("2026-12-23", 3), expiry("2027-01-22", 22)]
        mu_q, src = live.q_carry(pre[0], pre[-1])
        dv = pressure.spy_div_plan(t0, fut, H, pre, src, mu_q, pre[0][1].F * pre[0][1].D, div)
        assert dv["k_ex"] == H and dv["d_frac"] == 0.0 and not dv["add_back"] and dv["S_q"] == pre[0][1].F * pre[0][1].D
    assert pressure.div_k_ex(pd.Timestamp("2026-12-15"), pressure.sessions_after(pd.Timestamp("2026-12-15"), 60), H, div) == 2
    return {"max_abs_error_per_case": cases}


if __name__ == "__main__":
    for t in (test_rw, test_helpers, test_copula, test_vix_paths, test_bridge, test_kernel, test_resolution,
              test_pressval_helpers, test_yahoo_cache_partial_rows, test_spy_dividend):
        print(f"{t.__name__}: {t()}")
