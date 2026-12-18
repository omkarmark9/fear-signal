"""Tests of research/fy/code/letf_data.py on toy data only (no file under data/raw is read).

Run:  cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests
"""
import json

import numpy as np
import pandas as pd
import pytest

import guard
import letf_data as LD

DAY = 1.0 / 360.0


# ----------------------------------------------------------------------------- accrual

def test_accrual_forward_books_the_weekend_on_friday():
    dates = pd.DatetimeIndex(["2001-01-04", "2001-01-05", "2001-01-08", "2001-01-09"])   # Thu Fri Mon Tue
    d = LD.accrual(dates, timing="fwd")
    assert np.allclose(d, [1 * DAY, 3 * DAY, 1 * DAY, 1 * DAY])                     # last row: next weekday (Wed)
    d2 = LD.accrual(dates, timing="fwd", next_date="2001-01-11")                      # Wed a holiday: Tue carries 2
    assert d2[-1] == pytest.approx(2 * DAY)


def test_accrual_backward_books_the_weekend_on_monday():
    dates = pd.DatetimeIndex(["2001-01-04", "2001-01-05", "2001-01-08", "2001-01-09"])
    d = LD.accrual(dates, timing="bwd")
    assert np.isnan(d[0])
    assert np.allclose(d[1:], [1 * DAY, 3 * DAY, 1 * DAY])


def test_accrual_basis_365_and_bad_timing():
    dates = pd.DatetimeIndex(["2001-01-05", "2001-01-08"])
    assert LD.accrual(dates, basis=365.0, timing="bwd")[1] == pytest.approx(3 / 365)
    with pytest.raises(ValueError):
        LD.accrual(dates, timing="sideways")


def test_forward_and_backward_accrual_total_the_same_days():
    dates = pd.bdate_range("2001-01-02", periods=30)
    f = LD.accrual(dates, timing="fwd")
    b = LD.accrual(dates, timing="bwd")
    # inside the span the two conventions accrue the same calendar days, shifted by one session
    assert np.allclose(f[:-1], b[1:])
    assert f[:-1].sum() == pytest.approx((dates[-1] - dates[0]).days / 360.0)


def test_rate_for_accrual():
    rf = np.array([0.01, 0.02, 0.03])
    assert np.allclose(LD.rate_for_accrual(rf, "fwd"), rf)
    b = LD.rate_for_accrual(rf, "bwd")
    assert np.isnan(b[0]) and np.allclose(b[1:], rf[:-1])


# ----------------------------------------------------------------------------- the daily-reset identity

def _toy(n=40, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2003-03-03", periods=n)
    r_u = rng.normal(0.0, 0.01, n)
    rf = 0.02 + 0.01 * rng.random(n)
    return dates, r_u, rf


@pytest.mark.parametrize("L", [2.0, 3.0, -1.0, -2.0, -3.0])
def test_synthetic_identity_close(L):
    dates, r_u, rf = _toy()
    c = 0.0125
    p = LD.synth_path(dates, r_u, L, c, rf, timing="fwd")
    d = LD.accrual(dates, timing="fwd")
    expect = L * r_u - ((L - 1.0) * rf + c) * d            # rf(t) with the forward accrual d(t)
    assert p["close"].iloc[0] == 100.0 and np.isnan(p["ret"].iloc[0])
    assert np.allclose(p["ret"].to_numpy()[1:], expect[1:])
    ratio = p["close"].to_numpy()[1:] / p["close"].to_numpy()[:-1]
    assert np.allclose(ratio, 1.0 + expect[1:])
    assert np.allclose(p["k"].to_numpy()[1:], (((L - 1.0) * rf + c) * d)[1:])


def test_synthetic_identity_backward_timing_uses_previous_rate():
    dates, r_u, rf = _toy()
    L, c = 3.0, 0.01
    p = LD.synth_path(dates, r_u, L, c, rf, timing="bwd")
    d = LD.accrual(dates, timing="bwd")
    expect = L * r_u[1:] - ((L - 1.0) * rf[:-1] + c) * d[1:]
    assert np.allclose(p["ret"].to_numpy()[1:], expect)


def test_inverse_fund_earns_one_plus_abs_L_times_the_rate():
    # a flat underlying: the inverse fund earns (1 + |L|) rf less its cost on every accrual day
    dates = pd.bdate_range("2005-01-03", periods=10)
    rf = np.full(10, 0.036)
    for L in (-1.0, -2.0, -3.0):
        p = LD.synth_path(dates, np.zeros(10), L, 0.009, rf)
        d = LD.accrual(dates)
        assert np.allclose(p["ret"].to_numpy()[1:], ((1.0 + abs(L)) * 0.036 - 0.009) * d[1:])
    # the long 1x fund pays nothing for financing: only its cost
    p1 = LD.synth_path(dates, np.zeros(10), 1.0, 0.009, rf)
    assert np.allclose(p1["ret"].to_numpy()[1:], -0.009 * LD.accrual(dates)[1:])


def test_given_accrual_overrides_dates():
    dates, r_u, rf = _toy(5)
    d = np.full(5, 2 * DAY)
    p = LD.synth_path(dates, r_u, 2.0, 0.0, rf, d=d)
    assert np.allclose(p["d"], d)
    assert np.allclose(p["ret"].to_numpy()[1:], 2.0 * r_u[1:] - rf[1:] * d[1:])


def test_missing_underlying_return_carries_the_level():
    dates, r_u, rf = _toy(6)
    r_u[3] = np.nan
    p = LD.synth_path(dates, r_u, 3.0, 0.01, rf)
    assert p["close"].iloc[3] == p["close"].iloc[2]
    assert np.isfinite(p["close"].iloc[4]) and p["close"].iloc[4] != p["close"].iloc[3]


# ----------------------------------------------------------------------------- zero floor

def test_zero_floor_long():
    dates = pd.bdate_range("2008-10-01", periods=6)
    r_u = np.array([np.nan, 0.01, -0.40, 0.50, 0.20, 0.10])    # 1 + 3 (-0.40) < 0 on day 2
    p = LD.synth_path(dates, r_u, 3.0, 0.0, np.zeros(6))
    assert p["close"].iloc[1] > 0
    assert (p["close"].iloc[2:] == 0.0).all()
    assert p["ret"].iloc[2] == -1.0 and p["ret"].iloc[3:].isna().all()
    assert not p["wiped"].iloc[1] and p["wiped"].iloc[2:].all()
    assert (p["low"].iloc[2:] == 0.0).all() and (p["high"].iloc[3:] == 0.0).all()


def test_zero_floor_exact_boundary_and_inverse():
    dates = pd.bdate_range("2008-10-01", periods=4)
    p = LD.synth_path(dates, np.array([np.nan, -1.0 / 3.0, 0.1, 0.1]), 3.0, 0.0, np.zeros(4))
    assert p["close"].iloc[1] == 0.0 and p["wiped"].iloc[1]                  # 1 + L r_u = 0 exactly
    q = LD.synth_path(dates, np.array([np.nan, 0.02, 0.55, -0.5]), -2.0, 0.0, np.zeros(4))
    assert q["close"].iloc[1] > 0 and (q["close"].iloc[2:] == 0.0).all()     # +55% kills a -2x fund


def test_synth_close_returns_flags():
    ret, wiped = LD.synth_close_returns([0.1, -0.5, -0.2], [0.0, 0.0, 0.0], [DAY, DAY, DAY], 2.0, 0.0)
    assert np.allclose(ret, [0.2, -1.0, -0.4])
    assert list(wiped) == [False, True, False]


# ----------------------------------------------------------------------------- open, high, low

def _levels():
    close_u = np.array([100.0, 102.0, 99.0, 101.0])
    open_u = np.array([99.5, 100.5, 101.0, 98.0])
    high_u = np.array([100.5, 103.0, 101.5, 101.5])
    low_u = np.array([99.0, 100.0, 98.5, 97.0])
    return close_u, open_u, high_u, low_u


def test_ratios_from_levels():
    c, o, h, lo = _levels()
    r_u, xo, xh, xl = LD.ratios_from_levels(c, o, h, lo)
    assert np.isnan(r_u[0]) and np.isnan(xo[0])
    assert np.allclose(r_u[1:], c[1:] / c[:-1] - 1)
    assert np.allclose(xo[1:], o[1:] / c[:-1] - 1)
    assert np.allclose(xh[1:], h[1:] / c[:-1] - 1) and np.allclose(xl[1:], lo[1:] / c[:-1] - 1)


@pytest.mark.parametrize("L", [2.0, 3.0])
def test_ohlc_mapping_long(L):
    c, o, h, lo = _levels()
    dates = pd.bdate_range("2010-05-03", periods=4)
    r_u, xo, xh, xl = LD.ratios_from_levels(c, o, h, lo)
    p = LD.synth_path(dates, r_u, L, 0.0, np.zeros(4), xo, xh, xl)
    pc_f = p["close"].to_numpy()[:-1]
    assert np.allclose(p["open"].to_numpy()[1:], pc_f * (1 + L * (o[1:] / c[:-1] - 1)))
    assert np.allclose(p["high"].to_numpy()[1:], pc_f * (1 + L * (h[1:] / c[:-1] - 1)))
    assert np.allclose(p["low"].to_numpy()[1:], pc_f * (1 + L * (lo[1:] / c[:-1] - 1)))
    assert np.allclose(p["close"].to_numpy()[1:], pc_f * (1 + L * (c[1:] / c[:-1] - 1)))


@pytest.mark.parametrize("L", [-1.0, -2.0, -3.0])
def test_ohlc_mapping_inverse_swaps_high_and_low(L):
    c, o, h, lo = _levels()
    dates = pd.bdate_range("2010-05-03", periods=4)
    r_u, xo, xh, xl = LD.ratios_from_levels(c, o, h, lo)
    p = LD.synth_path(dates, r_u, L, 0.0, np.zeros(4), xo, xh, xl)
    pc_f = p["close"].to_numpy()[:-1]
    assert np.allclose(p["open"].to_numpy()[1:], pc_f * (1 + L * (o[1:] / c[:-1] - 1)))
    assert np.allclose(p["high"].to_numpy()[1:], pc_f * (1 + L * (lo[1:] / c[:-1] - 1)))   # the low gives the high
    assert np.allclose(p["low"].to_numpy()[1:], pc_f * (1 + L * (h[1:] / c[:-1] - 1)))
    assert (p["high"].iloc[1:] >= p[["open", "close"]].iloc[1:].max(axis=1) - 1e-12).all()
    assert (p["low"].iloc[1:] <= p[["open", "close"]].iloc[1:].min(axis=1) + 1e-12).all()


def test_ohlc_includes_the_days_carry():
    c, o, h, lo = _levels()
    dates = pd.bdate_range("2010-05-03", periods=4)
    r_u, xo, xh, xl = LD.ratios_from_levels(c, o, h, lo)
    rf = np.full(4, 0.05)
    p = LD.synth_path(dates, r_u, 3.0, 0.01, rf, xo, xh, xl)
    k = p["k"].to_numpy()
    pc_f = p["close"].to_numpy()[:-1]
    assert np.allclose(p["open"].to_numpy()[1:], pc_f * (1 + 3.0 * xo[1:] - k[1:]))
    assert np.allclose(p["close"].to_numpy()[1:], pc_f * (1 + 3.0 * r_u[1:] - k[1:]))


def test_intraday_breach_without_a_wipe():
    dates = pd.bdate_range("2010-05-03", periods=2)
    r_u, xo, xh, xl = LD.ratios_from_levels([100.0, 95.0], [100.0, 99.0], [100.0, 99.5], [100.0, 60.0])
    p = LD.synth_path(dates, r_u, 3.0, 0.0, np.zeros(2), xo, xh, xl)
    assert p["breach_intraday"].iloc[1] and not p["wiped"].iloc[1]
    assert p["low"].iloc[1] == 0.0 and p["close"].iloc[1] == pytest.approx(85.0)


# ----------------------------------------------------------------------------- cost fit, repairs, split ratios

def test_fit_cost_recovers_the_annual_cost():
    d = np.tile([DAY, DAY, DAY, DAY, 3 * DAY], 20)
    resid0 = -0.0275 * d
    assert LD.fit_cost(resid0, d) == pytest.approx(0.0275)
    assert np.isnan(LD.fit_cost(resid0[:5], d[:5]))                  # too few days


def test_fit_cost_se_iid_and_reverting_noise():
    rng = np.random.default_rng(7)
    n = 4000
    d = np.full(n, DAY)
    e = rng.normal(0.0, 0.004, n)
    iid = 0.004 / np.sqrt(n) / DAY
    assert LD.fit_cost_se(e, d, lags=0) == pytest.approx(iid, rel=0.05)
    assert LD.fit_cost_se(e, d) == pytest.approx(iid, rel=0.15)       # no autocorrelation: kernel changes little
    p = rng.normal(0.0, 0.004, n + 1)                                 # closing-price noise: e_t - e_(t-1)
    rev = p[1:] - p[:-1]
    # the reversal cancels in the mean; Bartlett(5) keeps sqrt((2 - 2*5/6) / 2) = 0.41 of the iid SE (conservative)
    assert LD.fit_cost_se(rev, d) < 0.5 * LD.fit_cost_se(rev, d, lags=0)
    assert np.isnan(LD.fit_cost_se(e[:10], d[:10]))


def _cost_rows(est, se, family="sector", sign=1, absL=3.0, under=None):
    n = len(est)
    return pd.DataFrame({"est_dev": np.asarray(est, float), "se_dev": np.asarray(se, float),
                         "est_full": np.nan, "se_full": np.nan, "est": np.asarray(est, float),
                         "se": np.asarray(se, float), "family": family, "sign": sign, "absL": absL,
                         "underlying": under or [f"U{i}" for i in range(n)], "lab": [f"F{i}" for i in range(n)]})


def test_pick_cost_median_and_random_effects_mean():
    x = _cost_rows([0.01, 0.03], [0.001, 0.02])
    assert LD._pick_cost(x, k_min=1)["c"] == pytest.approx(0.02)                     # median
    precise = LD._pick_cost(x, k_min=1, tau=0.0025)                                   # small tau: precise fit wins
    assert 0.0100 < precise["c"] < 0.0105 and precise["se"] < 0.0011
    even = LD._pick_cost(x, k_min=1, tau=0.5)                                         # large tau: about equal weights
    assert even["c"] == pytest.approx(0.02, abs=0.0005)
    assert LD._pick_cost(x, k_min=3) is None


def test_cost_dispersion_recovers_tau_and_falls_back():
    rng = np.random.default_rng(11)
    cells = []
    for sg, aL in ((1, 2.0), (1, 3.0), (-1, 3.0)):
        true = rng.normal(0.02, 0.01, 40)
        se = np.full(40, 0.005)
        cells.append(_cost_rows(true + rng.normal(0.0, se), se, sign=sg, absL=aL))
    cells.append(_cost_rows([0.05, 0.06], [0.01, 0.01], family="gold"))            # a cell of two: no center
    base = pd.concat(cells, ignore_index=True)
    taus = LD.cost_dispersion(base, nu=np.inf)                                   # normal data: the normal ML
    assert taus["_nu"] == np.inf
    assert 0.007 < taus["sector"] < 0.014
    assert 0.006 < taus[("sector", 1, 3.0)] < 0.016
    assert "gold" not in taus and LD._tau_for(taus, "gold", 1, 3.0) == (taus["_pooled"], "pooled")
    assert LD._tau_for(taus, "sector", -1, 2.0) == (taus["sector"], "family sector")
    t3 = LD.cost_dispersion(base)                                                # default: the t prior's scale
    assert t3["_nu"] == LD.SHRINK_T_DF
    assert 0.004 < t3["sector"] < taus["sector"]           # a t3 scale sits below the SD of normal draws (sd = 1.7 s)


def test_shrink_t_posterior_mean():
    own, se, prior, tau = 0.03, 0.004, 0.02, 0.005
    w = tau ** 2 / (tau ** 2 + se ** 2)
    assert LD.shrink_t(own, se, prior, tau, nu=np.inf) == pytest.approx(prior + w * (own - prior), abs=2e-5)
    assert LD.shrink_t(0.05, 0.05, 0.02, 0.0025) == pytest.approx(0.02, abs=0.001)          # noisy: the prior
    assert LD.shrink_t(0.05, 0.0005, 0.02, 0.0025) == pytest.approx(0.05, abs=0.001)        # precise: its own
    far_t, far_n = LD.shrink_t(0.06, 0.006, 0.02, 0.005), LD.shrink_t(0.06, 0.006, 0.02, 0.005, nu=np.inf)
    assert far_t > far_n + 0.01                            # heavy tails keep more of a precise fit far from its cell
    assert 0.01 < LD.shrink_t(0.01, 0.004, 0.02, 0.005) < 0.02                              # below the prior: up
    assert LD.shrink_t(0.03, np.nan, 0.02, 0.005) == 0.03 and LD.shrink_t(0.03, 0.004, 0.02, 0.0) == 0.02


def _bars(dates, close):
    n = len(close)
    close = np.asarray(close, float)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "open": close, "high": close, "low": close,
                         "close": close, "adj_close": close.copy(), "volume": np.full(n, 1000.0),
                         "dividend": np.zeros(n), "split": np.ones(n)})


def test_apply_repairs(monkeypatch):
    dates = pd.bdate_range("2012-01-02", periods=4)
    monkeypatch.setattr(LD, "BAR_REPAIRS", {
        "BADP": [(str(dates[2].date()), "bad_print", 1.0, "toy")],
        "DIST": [(str(dates[2].date()), "missed_distribution", 0.8, "toy")],
        "SHFT": [(str(dates[2].date()), "level_shift", 0.1, "toy")]})
    b = LD.apply_repairs("BADP", _bars(dates, [10, 11, 99, 12]))
    assert b["close"].isna().tolist() == [False, False, True, False]
    b = LD.apply_repairs("DIST", _bars(dates, [10, 10, 8, 8]))
    assert np.allclose(b["adj_close"], [8, 8, 8, 8])
    assert b["dividend"].iloc[2] == pytest.approx(2.0)
    b = LD.apply_repairs("SHFT", _bars(dates, [100, 100, 10, 10]))
    assert np.allclose(b["close"], [10, 10, 10, 10]) and np.allclose(b["volume"].iloc[:2], 10000.0)
    assert b["split"].iloc[2] == pytest.approx(10.0)


def test_nearest_ratio():
    assert LD.nearest_ratio(0.1) == pytest.approx(0.1)
    assert LD.nearest_ratio(0.0995) == pytest.approx(0.1)
    assert LD.nearest_ratio(4.02) == pytest.approx(4.0)
    assert LD.nearest_ratio(0.37) is None


def test_synth_name():
    assert LD.synth_name("NDX", 3) == "NDX_L+3"
    assert LD.synth_name("SPX", -2.0) == "SPX_L-2"
    assert LD.synth_name("NVDA", 1.5) == "NVDA_L+1.5"


# ----------------------------------------------------------------------------- loaders and the window guard

@pytest.fixture
def toy_store(tmp_path, monkeypatch):
    """A private data directory: bars of TOY, a synthetic SPX_L+3 file, rates, vix and a universe table."""
    bars, synth = tmp_path / "bars", tmp_path / "synth"
    bars.mkdir()
    synth.mkdir()
    dates = pd.bdate_range("2018-12-17", "2019-01-15")
    rng = np.random.default_rng(7)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(dates)))
    _bars(dates, close).to_parquet(bars / "TOY.parquet", index=False)
    r_u = np.r_[np.nan, close[1:] / close[:-1] - 1]
    rf = np.full(len(dates), 0.02)
    p = LD.synth_path(dates, r_u, 3.0, 0.01, rf, d=LD.accrual(dates))
    for c in ("xo", "xh", "xl"):
        p[c] = np.nan
    p["r_u_src"] = "toy"
    p["cost"] = 0.01
    p.to_parquet(synth / "SPX_L+3.parquet", index=False)
    pd.DataFrame({"date": dates, "rf": rf, "source": "toy"}).to_parquet(tmp_path / "rates.parquet", index=False)
    pd.DataFrame({"date": dates, "vix": 20.0, "vix3m": 21.0, "vxn": 24.0}).to_parquet(tmp_path / "vix.parquet",
                                                                                      index=False)
    uni = pd.DataFrame({
        "fund_id": ["OLD", "NEW", "GONE", "LATE", "UNK"], "ticker": ["OLD", "NEW", "GONE", "LATE", "UNK"],
        "inception_date": ["2006-06-21", "2021-02-01", "2009-03-01", "2010-02-11", ""],
        "first_yahoo_date": ["2006-06-21", "2021-02-02", "", "2010-02-11", ""],
        "closed_date": ["", "", "2015-10", "2020-03-27", "2020-04"],
        "status": ["trading", "trading", "closed", "closed", "closed"],
        "current_aum_usd": ["1e9", "1e7", "", "", ""], "adv_usd_60d": ["1e8", "1e6", "", "", ""],
        "last_yahoo_date": ["2026-12-16", "2026-12-16", "", "", ""],
        "source_read_date": ["2026-12-18"] * 5})
    uni.to_csv(tmp_path / "letf_universe.csv", index=False)
    monkeypatch.setattr(LD, "BARS", bars)
    monkeypatch.setattr(LD, "SYNTH", synth)
    monkeypatch.setattr(LD, "RATES_PARQUET", tmp_path / "rates.parquet")
    monkeypatch.setattr(LD, "VIX_PARQUET", tmp_path / "vix.parquet")
    monkeypatch.setattr(LD, "UNIVERSE_CSV", tmp_path / "letf_universe.csv")
    monkeypatch.setattr(LD, "BAR_REPAIRS", {})
    return {"dates": dates, "close": close, "synth": p, "tmp": tmp_path}


def _log_lines():
    try:
        with open(guard.HOLDOUT_LOG) as fh:
            return fh.read().splitlines()
    except FileNotFoundError:
        return []


def test_loaders_are_free_through_dev_end(toy_store):
    b = LD.load_bars("TOY", end="2018-12-31")
    assert b["date"].iloc[-1] == pd.Timestamp("2018-12-31")
    assert LD.load_rates(end="2018-12-31")["date"].iloc[-1] <= LD.DEV_END
    assert LD.load_vix(start="2018-12-20", end="2018-12-28")["date"].iloc[0] == pd.Timestamp("2018-12-20")
    assert _log_lines() == []


@pytest.mark.parametrize("call", [
    lambda: LD.load_bars("TOY"),
    lambda: LD.load_bars("TOY", end="2019-01-04"),
    lambda: LD.load_synth("SPX", 3, start="2018-12-20"),
    lambda: LD.load_rates(),
    lambda: LD.load_vix(end="2019-01-02"),
    lambda: LD.universe(asof="2019-06-28"),
    lambda: LD.universe(current=True)])
def test_loaders_refuse_the_holdout_without_finalists(toy_store, call):
    with pytest.raises(guard.HoldoutLocked):
        call()
    assert _log_lines() == []


def test_loader_after_holdout_end_needs_live_forward(toy_store, monkeypatch):
    dates = pd.bdate_range("2026-11-20", "2026-12-04")
    _bars(dates, np.linspace(10, 11, len(dates))).to_parquet(LD.BARS / "LIVE.parquet", index=False)
    with open(guard.FINALISTS_PATH, "w") as fh:
        json.dump({"finalists": ["toy-finalist"]}, fh)
    with pytest.raises(guard.HoldoutLocked):
        LD.load_bars("LIVE")                                   # live sessions: never without live_forward
    b = LD.load_bars("LIVE", live_forward=True)
    assert b["date"].iloc[-1] == dates[-1]
    rec = [json.loads(x) for x in _log_lines()]
    assert len(rec) == 1 and rec[0]["window"] == "LIVE" and rec[0]["finalists"] == ["toy-finalist"]


def test_holdout_read_with_finalists_is_logged_once(toy_store):
    with open(guard.FINALISTS_PATH, "w") as fh:
        json.dump({"finalists": ["toy-finalist"]}, fh)
    b = LD.load_bars("TOY", start="2019-01-02")
    assert b["date"].iloc[0] == pd.Timestamp("2019-01-02")
    rec = [json.loads(x) for x in _log_lines()]
    assert len(rec) == 1 and rec[0]["window"] == "HOLDOUT" and rec[0]["start"] == "2019-01-02"
    assert "load_bars(TOY)" in rec[0]["purpose"]


def test_empty_selection_is_still_checked(toy_store):
    assert len(LD.load_bars("TOY", start="2018-01-01", end="2018-01-31")) == 0
    with pytest.raises(guard.HoldoutLocked):
        LD.load_bars("TOY", start="2030-01-01")


def test_load_synth_relaunches_at_100_and_reprices_cost(toy_store):
    s = LD.load_synth("SPX", 3, start="2018-12-19", end="2018-12-31")
    stored = toy_store["synth"].set_index("date")
    assert s["close"].iloc[0] == 100.0 and np.isnan(s["ret"].iloc[0])
    st = stored.loc[s["date"]]
    assert np.allclose(s["close"].to_numpy() / 100.0, st["close"].to_numpy() / st["close"].iloc[0])
    assert np.allclose(s["d"], st["d"]) and (s["cost"] == 0.01).all()
    s2 = LD.load_synth("SPX", 3, start="2018-12-19", end="2018-12-31", cost=0.05)
    assert np.allclose((s["ret"] - s2["ret"]).to_numpy()[1:], 0.04 * s["d"].to_numpy()[1:])
    with pytest.raises(FileNotFoundError):
        LD.load_synth("SPX", 7, end="2018-12-31")


def test_universe_is_point_in_time(toy_store):
    u = LD.universe().set_index("fund_id")
    assert set(u.index) == {"OLD", "GONE", "LATE", "UNK"}             # NEW launched after DEV_END
    assert u.loc["LATE", "status"] == "trading" and u.loc["LATE", "closed_date"] == ""   # closed after asof
    assert u.loc["GONE", "status"] == "closed" and u.loc["GONE", "closed_date"] == "2015-10"
    assert u.loc["UNK", "status"] == "inception_unknown"
    assert not {"current_aum_usd", "adv_usd_60d", "last_yahoo_date"} & set(u.columns)
    early = LD.universe(asof="2009-12-31").set_index("fund_id")
    assert set(early.index) == {"OLD", "GONE", "UNK"}
    assert early.loc["GONE", "closed_date"] == "" and early.loc["GONE", "status"] == "trading"


# ----------------------------------------------------------------------------- classification of large errors

def _fund_al(n=10):
    close = np.linspace(10.0, 11.0, n)
    return pd.DataFrame({"split": np.ones(n), "dividend": np.zeros(n), "open": close, "high": close * 1.01,
                         "low": close * 0.99, "close": close, "volume": np.full(n, 1e5)})


def test_classify_error_labels():
    n = 10
    d = np.full(n, DAY)
    lev = np.full(n, 3.0)
    lr = np.full(n, 0.002)
    err = np.zeros(n)
    f = _fund_al(n)
    f.loc[6, "split"] = 0.25
    assert LD.classify_error(6, err, f, d, lr, lev) == "split"
    f = _fund_al(n)
    f.loc[6, "dividend"] = 0.3
    assert LD.classify_error(6, err, f, d, lr, lev) == "distribution"
    assert LD.classify_error(2, err, _fund_al(n), d, lr, lev) == "first_days"
    lev2 = lev.copy()
    lev2[6:] = 2.0
    assert LD.classify_error(6, err, _fund_al(n), d, lr, lev2) == "leverage_change"
    f = _fund_al(n)
    f.loc[6, ["high", "low", "close"]] = f.loc[5, "close"]                   # one print at the previous close
    lr2 = lr.copy()
    lr2[6] = 0.03
    assert LD.classify_error(6, err, f, d, lr2, lev) == "stale_close"
    e = err.copy()
    e[6], e[7] = 0.30, 1.0 / 1.30 - 1.0                                      # +30% undone the next day
    assert LD.classify_error(6, e, _fund_al(n), d, lr, lev) == "bad_print"
    e[6], e[7] = 0.02, 1.0 / 1.02 - 1.0
    assert LD.classify_error(6, e, _fund_al(n), d, lr, lev) == "reverses_next_day"
    e[6], e[7] = 0.02, 0.0
    lr3 = lr.copy()
    lr3[6] = 0.08
    assert LD.classify_error(6, e, _fund_al(n), d, lr3, lev) == "large_underlying_move"
    assert LD.classify_error(6, e, _fund_al(n), d, lr, lev) == "unexplained"
    dates = pd.bdate_range("2026-11-16", periods=n)                            # row 9 = Fri 2026-11-27
    sp = LD.special_sessions(dates)
    assert sp.get(pd.Timestamp("2026-11-27")) == "half_day"
    assert LD.classify_error(9, e, _fund_al(n), d, lr, lev, dates, sp) == "half_day_session"


# ----------------------------------------------------------------------------- review 2026-12-18 (fixes)

def _x(**cols):
    n = len(next(iter(cols.values())))
    idx = pd.bdate_range("2010-05-03", periods=n)
    base = {k: np.full(n, np.nan) for k in ("xo", "xh", "xl", "xc")}
    base.update({k: np.asarray(v, float) for k, v in cols.items()})
    return pd.DataFrame(base, index=idx)


def test_clean_intraday_takes_the_index_extreme_when_the_etf_is_far_beyond_it():
    # 2010-05-06-like: the ETF printed -52% while its own price index fell 10%
    xe = _x(xo=[0.00, -0.01], xc=[0.01, -0.03], xh=[0.02, 0.00], xl=[-0.01, -0.52])
    xi = _x(xo=[0.00, -0.01], xc=[0.01, -0.03], xh=[0.02, 0.00], xl=[-0.012, -0.104])
    out, n = LD.clean_intraday(xe, xi, None)
    assert out["xl"].tolist() == pytest.approx([-0.01, -0.104])           # day 1 within tolerance: kept
    assert n["from_index_low"] == 1 and n["from_index_high"] == 0 and n["nan_low"] == 0
    assert out["xo"].equals(xe["xo"])                                       # opens are never changed


def test_clean_intraday_keeps_a_large_move_the_index_confirms():
    xe = _x(xo=[-0.02], xc=[-0.03], xh=[-0.01], xl=[-0.15])
    xi = _x(xo=[-0.02], xc=[-0.03], xh=[-0.01], xl=[-0.14])                # index fell 14%: real
    out, n = LD.clean_intraday(xe, xi, None)
    assert out["xl"].iloc[0] == pytest.approx(-0.15) and sum(v for k, v in n.items() if k != "dates") == 0


def test_clean_intraday_spike_without_index_uses_the_market_excursion():
    # an ETF-only key: low 55% below the open-close range, high +55% (SPHB 2011-10-24-like bad print)
    xe = _x(xo=[-0.02, 0.005], xc=[-0.03, 0.01], xh=[-0.01, 0.55], xl=[-0.58, 0.0])
    xm = _x(xo=[-0.01, 0.002], xc=[-0.03, 0.01], xh=[0.0, 0.013], xl=[-0.08, -0.001])
    out, n = LD.clean_intraday(xe, None, xm)
    assert out["xl"].iloc[0] == pytest.approx(-0.03 - 0.05)                # own range low - market's 5% excursion
    assert out["xh"].iloc[1] == pytest.approx(0.01 + 0.003)                 # own range high + market's 0.3%
    assert n["stand_in_low"] == 1 and n["stand_in_high"] == 1
    assert out["xh"].iloc[0] == pytest.approx(-0.01) and out["xl"].iloc[1] == pytest.approx(0.0)   # untouched


def test_clean_intraday_keeps_a_sector_reversal_under_the_spike_threshold():
    # an ETF-only key with a real 12% intraday reversal (REIT 2008-12-16-like): kept, as the funds confirmed
    xe = _x(xo=[-0.01], xc=[0.02], xh=[0.03], xl=[-0.13])
    xm = _x(xo=[-0.005], xc=[0.01], xh=[0.012], xl=[-0.02])
    out, n = LD.clean_intraday(xe, None, xm)
    assert LD.SPIKE_ETF >= 0.15
    assert out["xl"].iloc[0] == pytest.approx(-0.13) and n["stand_in_low"] == 0 and n["nan_low"] == 0


def test_clean_intraday_stock_spike_becomes_unknown_and_small_moves_stay():
    xe = _x(xo=[0.0, 0.0], xc=[0.01, 0.01], xh=[0.02, 1.71], xl=[-0.30, -0.01])
    out, n = LD.clean_intraday(xe, None, None, spike=LD.SPIKE_STOCK)
    assert out["xl"].iloc[0] == pytest.approx(-0.30)                        # 30% below the range: under 40%, kept
    assert np.isnan(out["xh"].iloc[1]) and n["nan_high"] == 1


def test_synthetic_has_no_spurious_intraday_ruin_after_cleaning():
    dates = pd.bdate_range("2010-05-03", periods=5)
    r_u = np.array([np.nan, 0.01, -0.03, 0.01, 0.0])
    xe = _x(xo=[0, 0.0, -0.01, 0, 0], xc=[0, 0.01, -0.03, 0.01, 0.0], xh=[0, 0.012, 0.0, 0.012, 0.004],
            xl=[0, -0.002, -0.52, 0.0, -0.004])
    xi = _x(xo=[0, 0.0, -0.01, 0, 0], xc=[0, 0.01, -0.03, 0.01, 0.0], xh=[0, 0.012, 0.0, 0.012, 0.004],
            xl=[0, -0.002, -0.104, 0.0, -0.004])
    raw = LD.synth_path(dates, r_u, 3.0, 0.01, np.full(5, 0.01), xe["xo"], xe["xh"], xe["xl"])
    assert raw["breach_intraday"].iloc[2]                                   # -52% x 3: a ruin that never happened
    cl, _ = LD.clean_intraday(xe, xi, None)
    fixed = LD.synth_path(dates, r_u, 3.0, 0.01, np.full(5, 0.01), cl["xo"], cl["xh"], cl["xl"])
    assert not fixed["breach_intraday"].any()
    assert fixed["low"].iloc[2] == pytest.approx(fixed["close"].iloc[1] * (1 - 3 * 0.104 - fixed["k"].iloc[2]))


def test_repair_tr_index_uses_only_earlier_sessions():
    dates = pd.bdate_range("2015-01-02", periods=400)
    rng = np.random.default_rng(3)
    rp = rng.normal(0, 0.01, len(dates))
    rp[0] = 0.0
    div = np.full(len(dates), 0.0001)
    price = 100 * np.cumprod(1 + rp)
    tr = 100 * np.cumprod(1 + rp + div)
    k = 300
    tr_bad = tr.copy()
    tr_bad[k] = tr[k] * 1.30                                    # a bad TR print (+30%), undone the next day
    bt = pd.DataFrame({"date": dates, "close": tr_bad})
    bp = pd.DataFrame({"date": dates, "close": price})
    out, n = LD._repair_tr_index(bt, "close", bp, "^TOYTR", "^TOY")
    assert n == 2                                              # the bad day and the day after
    assert out["r"].iloc[k] == pytest.approx(rp[k] + 0.0001, abs=1e-9)   # price return + the trailing fill
    later = tr_bad.copy()
    later[k + 2:] = later[k + 2:] * np.cumprod(np.full(len(dates) - k - 2, 1.002))   # change only later sessions
    out2, _ = LD._repair_tr_index(pd.DataFrame({"date": dates, "close": later}), "close", bp, "^TOYTR", "^TOY")
    assert out2["r"].iloc[k] == pytest.approx(out["r"].iloc[k], abs=1e-15)


@pytest.fixture
def toy_track(tmp_path, monkeypatch):
    """A toy key TOYU (1x ETF TOYETF) and a 2x fund TOYF with cost 1%/yr through HO_END and 300%/yr after it, plus a
    +3% / -3% pair of fund errors on a DEV date and on a HOLDOUT date."""
    bars = tmp_path / "bars"
    bars.mkdir()
    dates = pd.bdate_range("2018-11-01", "2019-01-31").append(pd.bdate_range("2026-09-01", "2026-12-17"))
    monkeypatch.setattr(LD, "BARS", bars)
    monkeypatch.setattr(LD, "_MASTER", {})
    monkeypatch.setattr(LD, "BAR_REPAIRS", {})
    monkeypatch.setattr(LD, "RATES_PARQUET", tmp_path / "rates.parquet")
    monkeypatch.setitem(LD.UNDERLYINGS, "TOYU", dict(name="toy", price=None, tr="TOYETF", etf="TOYETF"))
    rng = np.random.default_rng(11)
    r_u = rng.normal(0, 0.01, len(dates))
    r_u[0] = 0.0
    u = 100 * np.cumprod(1 + r_u)
    _bars(dates, u).to_parquet(bars / "TOYETF.parquet", index=False)
    _bars(dates, u).to_parquet(bars / "^GSPC.parquet", index=False)
    pd.DataFrame({"date": dates, "rf": 0.02, "source": "toy"}).to_parquet(tmp_path / "rates.parquet", index=False)
    d = LD.accrual_master(dates)
    c = np.where(dates <= LD.HO_END, 0.01, 3.0)
    rf = np.full(len(dates), 0.02)
    r_f = 2 * r_u - (rf + c) * d
    i_dev, i_ho = dates.get_loc(pd.Timestamp("2018-12-03")), dates.get_loc(pd.Timestamp("2026-10-01"))
    for i in (i_dev, i_ho):
        r_f[i] += 0.03
        r_f[i + 1] -= 0.03
    r_f[0] = 0.0
    _bars(dates, 50 * np.cumprod(1 + r_f)).to_parquet(bars / "TOYF.parquet", index=False)
    return {"dates": dates}


def test_track_fund_fits_leave_out_live_sessions_and_hide_moves_after_dev(toy_track):
    row, errs = LD.track_fund("TOYF", "TOYU", 2.0, "a_broad", rates=pd.read_parquet(LD.RATES_PARQUET))
    assert row["status"] == "ok"
    assert row["c_fit"] == pytest.approx(0.01, abs=0.02)                  # 300%/yr after HO_END left out
    e = pd.DataFrame(errs).set_index("date")
    assert {"2018-12-03", "2018-12-04", "2026-10-01", "2026-10-02"} <= set(e.index)
    assert np.isfinite(e.loc["2018-12-03", "abs_L_r_u"])
    assert e.loc[[x for x in e.index if x > "2018-12-31"], "abs_L_r_u"].isna().all()


def test_fund_cost_rows_use_fits_after_a_benchmark_change(monkeypatch, tmp_path):
    monkeypatch.setattr(LD, "NAV_TRACK_CSV", tmp_path / "none.csv")
    base = dict(status="ok", group="b_sector", r2=0.99, c_fit=0.05, c_fit_se=0.01, c_fit_dev=0.06, c_fit_dev_se=0.01,
                n_days=4000, n_dev_days=2500, rms_daily_after_switch=0.002,
                c_fit_after_switch=0.027, c_fit_after_switch_se=0.01, n_days_after_switch=3000,
                c_fit_dev_after_switch=0.026, c_fit_dev_after_switch_se=0.012, n_dev_days_after_switch=1600)
    rows = [dict(base, ticker="TECS", underlying="TECH", leverage=-3.0),
            dict(base, ticker="DRV", underlying="REIT", leverage=-3.0, c_fit_dev_after_switch=np.nan,
                 c_fit_dev_after_switch_se=np.nan, n_dev_days_after_switch=0, n_days_after_switch=1192),
            dict(base, ticker="ZZZ", underlying="TECH", leverage=-3.0)]
    out = LD.fund_cost_rows(pd.DataFrame(rows)).set_index("ticker")
    assert out.loc["TECS", "est"] == pytest.approx(0.026) and out.loc["TECS", "lab"] == "TECS(after switch)"
    assert np.isnan(out.loc["DRV", "est_dev"]) and out.loc["DRV", "est"] == pytest.approx(0.027)
    assert out.loc["ZZZ", "est"] == pytest.approx(0.06)                     # no change: its DEV fit


def test_universe_point_in_time_leverage_and_benchmark(tmp_path, monkeypatch):
    uni = pd.DataFrame({
        "fund_id": ["ERX", "DRN", "TECL", "SSO"], "ticker": ["ERX", "DRN", "TECL", "SSO"],
        "leverage": ["2.0", "3.0", "3.0", "2.0"],
        "underlying": ["S&P Energy Select Sector", "S&P Real Estate Select Sector", "S&P Technology Select Sector",
                       "S&P 500"],
        "inception_date": ["2008-11-06", "2009-07-16", "2008-12-17", "2006-06-21"],
        "first_yahoo_date": ["2008-11-06", "2009-07-16", "2008-12-17", "2006-06-21"],
        "closed_date": [""] * 4, "status": ["trading"] * 4, "current_aum_usd": [""] * 4, "adv_usd_60d": [""] * 4,
        "last_yahoo_date": [""] * 4, "source_read_date": ["2026-12-18"] * 4})
    uni.to_csv(tmp_path / "u.csv", index=False)
    monkeypatch.setattr(LD, "UNIVERSE_CSV", tmp_path / "u.csv")
    monkeypatch.setattr(LD, "SS_TABLE", tmp_path / "no_table.csv")
    u = LD.universe().set_index("ticker")                                    # asof DEV_END
    assert float(u.loc["ERX", "leverage"]) == 3.0 and float(u.loc["ERX", "leverage_now"]) == 2.0
    assert float(u.loc["SSO", "leverage"]) == 2.0
    assert u.loc["DRN", "underlying"].startswith("MSCI US IMI Real Estate 25/50")
    assert u.loc["TECL", "underlying"] == "S&P Technology Select Sector"     # changed in 2012, before asof
    early = LD.universe(asof="2010-06-30").set_index("ticker")
    assert early.loc["TECL", "underlying"].startswith("Russell 1000 Technology")


def test_review_constants_match_the_guard():
    assert LD.HO_END == guard.HO_END and LD.DEV_END == guard.DEV_END
