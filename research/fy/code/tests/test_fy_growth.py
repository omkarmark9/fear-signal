"""growth.py: weights and caps, whole lots, cycle accounting, statistics, Kelly, and the re-exports."""
import math
import sys

import numpy as np
import pandas as pd
import pytest

import growth as G


def test_reexports_are_the_levered_engine_functions():
    le = sys.modules["fy_levered_engine"]
    for name in ("holm", "benjamini_hochberg", "deflated_sharpe", "pbo_cscv", "label", "newey_west_t", "sharpe_lo"):
        assert getattr(G, name) is getattr(le, name)
    p = [0.01, 0.04, 0.03, 0.2]
    assert np.allclose(G.holm(p), [0.04, 0.09, 0.09, 0.2])
    assert np.allclose(G.benjamini_hochberg(p), [0.04, 0.16 / 3, 0.16 / 3, 0.2])
    assert G.label(0.1, 1e-6, 15, 16) == "tested" and G.label(-0.1, 1e-6, 15, 16) == "failed"
    x = np.random.default_rng(4).normal(0.15, 1, 500)
    assert 0.0 <= G.deflated_sharpe(x, 0.0) <= 1.0
    assert G.pbo_cscv(np.random.default_rng(6).normal(0, 1, (160, 6)), S=4)["n_splits"] == 6


def test_cap_weights():
    assert np.allclose(G.cap_weights(["A"], 0.30), [0.25])
    assert np.allclose(G.cap_weights(["A", "A"], 0.20), [0.125, 0.125])            # name cap 25%
    assert np.allclose(G.cap_weights(list("ABCDE"), 0.25), [0.2] * 5)               # total cap 100%
    w = G.cap_weights(["A", "A", "B", "C", "D", "E"], 0.25)
    assert w.sum() == pytest.approx(1.0) and w[0] + w[1] == pytest.approx(w[2])
    assert G.cap_weights([], 0.1).size == 0
    assert np.allclose(G.cap_weights(["A"], -0.1), [0.0])


def trades_and_cycles():
    cyc = pd.DataFrame({"cycle": [1, 2, 3], "start": pd.to_datetime(["2024-01-19", "2024-02-16", "2024-03-15"]),
                        "end": pd.to_datetime(["2024-02-16", "2024-03-15", "2024-04-19"]),
                        "rf": [0.004, 0.004, 0.005]})
    tr = pd.DataFrame({"cycle": [1, 1, 3, 3], "symbol": ["A", "B", "A", "C"], "ret": [0.10, -0.05, 0.20, np.nan],
                       "status": ["ok", "ok", "ok", "skipped"], "capital": [3000.0, 2000.0, 2000.0, 1000.0],
                       "whole_units": [True, True, False, True]})
    return tr, cyc


def test_evaluate_cycles_accounting_and_cash_cycles():
    tr, cyc = trades_and_cycles()
    out = G.evaluate_cycles(tr, 0.25, cycles=cyc)
    tab, s = out["cycles"], out["summary"]
    R = [0.25 * 0.10 + 0.25 * -0.05 + 0.5 * 0.004, 0.004, 0.25 * 0.20 + 0.75 * 0.005]
    assert np.allclose(tab["R"], R)
    assert list(tab["n_positions"]) == [2, 0, 1]
    assert tab["wealth"].iloc[-1] == pytest.approx(np.prod(1 + np.array(R)))
    assert s["n_cycles"] == 3 and s["n_cycles_with_positions"] == 2
    assert s["mean_log_per_cycle"] == pytest.approx(np.mean(np.log1p(R)))
    years = (pd.Timestamp("2024-04-19") - pd.Timestamp("2024-01-19")).days / 365.25
    assert s["log_growth_per_year"] == pytest.approx(np.sum(np.log1p(R)) / years)
    assert s["terminal_per_10k"] == pytest.approx(10000 * np.prod(1 + np.array(R)))
    assert s["by_year"] == {2024: pytest.approx(np.sum(np.log1p(R)))}
    assert s["mean_excess_log_per_cycle"] == pytest.approx(np.mean(np.log1p(R) - np.log1p([0.004, 0.004, 0.005])))
    g = np.log1p(R)
    assert s["t_log"] == pytest.approx(g.mean() / g.std(ddof=1) * math.sqrt(3))
    # without a cycles table the all-cash cycle is invisible
    tr2 = tr.assign(entry_date=pd.to_datetime(["2024-01-19"] * 2 + ["2024-03-15"] * 2),
                    end_date=pd.to_datetime(["2024-02-16"] * 2 + ["2024-04-19"] * 2), rf=0.0)
    assert G.evaluate_cycles(tr2, 0.25)["summary"]["n_cycles"] == 2


def test_whole_lots_with_a_dollar_book():
    tr, cyc = trades_and_cycles()
    tr["divisible"] = ~tr["whole_units"]
    out = G.evaluate_cycles(tr, 0.25, cycles=cyc, book=10_000.0, divisible_col="divisible")
    tab = out["cycles"]
    # cycle 1: A's unit (3000) exceeds 0.25 x 10000 -> 0 units; B's unit (2000) -> 1 unit = 20%
    assert tab["gross"].iloc[0] == pytest.approx(0.20)
    assert tab["R"].iloc[0] == pytest.approx(0.20 * -0.05 + 0.80 * 0.004)
    # cycle 3: A is divisible: exactly 25% of the then-current book
    assert tab["gross"].iloc[2] == pytest.approx(0.25)
    # without a divisible column every position is divisible (fund shares are bought in dollars here)
    tab2 = G.evaluate_cycles(tr, 0.25, cycles=cyc, book=10_000.0)["cycles"]
    assert tab2["gross"].iloc[0] == pytest.approx(0.50)


def test_overlapping_cycles_raise_and_drawdown():
    _, cyc = trades_and_cycles()
    bad = cyc.copy()
    bad.loc[1, "start"] = pd.Timestamp("2024-02-01")
    with pytest.raises(ValueError):
        G.cycle_table(pd.DataFrame(), bad)
    assert G.max_drawdown_log(np.log([1.1, 0.8, 1.05])) == pytest.approx(0.88 / 1.1 - 1.0)


def test_kelly_two_point_rf_caps_and_half():
    R = np.r_[np.full(600, 0.5), np.full(400, -0.5)]
    assert G.kelly_fraction(R) == pytest.approx(0.6 / 0.5 - 0.4 / 0.5, abs=1e-9)          # 0.4
    assert G.kelly_fraction(R + 0.01, 0.01) == pytest.approx(0.4 * 1.01, abs=1e-9)        # cash at 1% a cycle
    small = np.r_[np.full(550, 0.02), np.full(450, -0.02)]
    assert G.kelly_fraction(small) == 1.0                                                 # no leverage
    assert G.kelly_fraction(-small - 0.001) == 0.0
    assert G.kelly_fraction(np.r_[0.5, -1.0], f_max=1.0) < 1.0                            # never ruin
    k = G.kelly(R)
    assert k["f_half"] == pytest.approx(0.2, abs=1e-9)
    assert k["g_kelly"] > k["g_half"] > 0
    assert k["f_approx"] == pytest.approx(0.1 / R.var(ddof=1), rel=1e-9)


def test_kelly_bayesian_shrinkage():
    rng = np.random.default_rng(3)
    R = rng.normal(0.02, 0.10, 60)
    k_flat = G.kelly(R, prior_sd=1e6)
    assert k_flat["f_bayes"] == pytest.approx(k_flat["f_kelly"], abs=0.05)
    k_tight = G.kelly(R, prior_mean=0.0, prior_sd=1e-6)
    assert k_tight["f_bayes"] < 0.01
    k_mid = G.kelly(R, prior_mean=0.0, prior_sd=0.01)
    assert 0.0 <= k_mid["f_bayes"] < k_flat["f_bayes"]
    assert k_mid["posterior_mean"] < R.mean()


def test_kelly_policy_matches_single_bet_kelly():
    n = 100
    R = np.r_[np.full(52, 0.5), np.full(48, -0.5)]
    cyc = pd.DataFrame({"cycle": np.arange(n), "start": pd.date_range("2019-03-01", periods=n, freq="28D"),
                        "end": pd.date_range("2019-03-29", periods=n, freq="28D"), "rf": 0.0})
    tr = pd.DataFrame({"cycle": np.arange(n), "symbol": "A", "ret": R})
    kp = G.kelly_policy(tr, cycles=cyc, f_max=0.25)
    assert kp["f_star"] == pytest.approx(G.kelly_fraction(R), abs=1e-4)                  # 0.08
    assert kp["f_star"] == pytest.approx(0.08, abs=1e-4)
    big = np.r_[np.full(60, 0.5), np.full(40, -0.5)]
    assert G.kelly_policy(tr.assign(ret=big), cycles=cyc, f_max=0.25)["f_star"] == pytest.approx(0.25)


def test_sharpe_hac_reduces_to_lo_iid():
    x = np.random.default_rng(2).normal(0.1, 1.0, 20000)
    h = G.sharpe_se_hac(x, 12, lags=0)
    lo = G.sharpe_lo(x, 12)
    assert h["sr"] == pytest.approx(lo["sr"], rel=1e-3)
    assert h["se"] == pytest.approx(lo["se"], rel=0.03)
    ar = np.zeros(20000)
    e = np.random.default_rng(5).normal(0, 1, 20000)
    for i in range(1, 20000):
        ar[i] = 0.6 * ar[i - 1] + e[i]
    assert G.sharpe_se_hac(ar + 0.1, 12, lags=30)["se"] > 1.5 * G.sharpe_se_hac(ar + 0.1, 12, lags=0)["se"]
    assert G.nw_lags_auto(100) == 4 and G.nw_lags_auto(10) == 2


def test_make_cycles_uses_the_tbill_curve():
    rates = pd.Series(0.05, index=pd.bdate_range("2024-01-01", "2024-12-31"))       # published every session
    stale = pd.Series([0.05, 0.05], index=pd.to_datetime(["2024-01-01", "2024-12-31"]))
    assert G.make_cycles(["2024-01-19"], ["2024-02-16"], stale)["rf"].iloc[0] == 0.0  # > 10 days old: no accrual
    cyc = G.make_cycles(["2024-01-19", "2024-02-16"], ["2024-02-16", "2024-03-15"], rates, ids=["jan", "feb"])
    assert list(cyc["cycle"]) == ["jan", "feb"]
    # ACT/360, compounded session by session: 20 sessions, 16 one-day and 4 three-day (weekend) accruals
    expect = (1 + 0.05 / 360) ** 16 * (1 + 0.05 * 3 / 360) ** 4 - 1.0
    assert cyc["rf"].iloc[0] == pytest.approx(expect, rel=1e-12)
    # the rate of the previous session accrues: a rate change on the start date is not used on the first day
    r2 = pd.Series([0.0, 0.10], index=pd.to_datetime(["2024-01-01", "2024-01-19"]))
    c2 = G.make_cycles(["2024-01-18"], ["2024-01-22"], r2)
    assert c2["rf"].iloc[0] == pytest.approx(0.10 * 3 / 360, rel=1e-12)     # Thu->Fri at 0, Fri->Mon at 10%
    with pytest.raises(ValueError):
        G.make_cycles(["2024-01-20"], ["2024-01-22"], 0.0)                      # a Saturday is not a session
    with pytest.raises(ValueError):
        G.make_cycles(["2024-01-19", "2024-02-01"], ["2024-02-16", "2024-03-15"], 0.0)   # overlap


def test_accrual_rates_and_cash_index():
    d = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    assert np.allclose(G.accrual_fraction(d), [0.0, 1 / 360, 3 / 360, 1 / 360])
    # forward timing (the data set's): the days to the next session, booked at t (Friday carries the weekend)
    assert np.allclose(G.accrual_fraction(d, timing="fwd"), [1 / 360, 3 / 360, 1 / 360, 1 / 360])
    assert np.allclose(G.accrual_fraction(d, timing="fwd", next_date="2024-01-12")[-1], 3 / 360)
    assert G.accrual_fraction(d, timing="fwd").sum() == pytest.approx(G.accrual_fraction(d).sum() + 1 / 360)
    with pytest.raises(ValueError):
        G.accrual_fraction(d, timing="mid")
    with pytest.raises(ValueError):
        G.accrual_fraction(d[::-1])
    rates = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-08"]), "rf": [0.04, 0.05]})
    assert np.allclose(G.rate_on_sessions(rates, d), [0.04, 0.04, 0.05, 0.05])
    assert np.isnan(G.rate_on_sessions(rates, pd.to_datetime(["2023-12-29"]))[0])       # before the first value
    assert np.isnan(G.rate_on_sessions(rates, pd.to_datetime(["2024-02-01"]), max_stale_days=10)[0])   # stale
    with pytest.raises(ValueError):
        G.rate_on_sessions(pd.DataFrame({"date": d, "rate": 4.5}), d)                    # percent, not decimal
    assert np.isnan(G.rate_on_sessions(pd.Series([np.nan], index=d[:1]), d)).all()
    g = G.cash_index(d, rates)
    assert g[0] == 1.0
    assert np.allclose(np.diff(g) / g[:-1], [0.04 / 360, 0.04 * 3 / 360, 0.05 / 360])
