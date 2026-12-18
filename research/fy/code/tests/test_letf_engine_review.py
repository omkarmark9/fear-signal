"""Tests written by the adversarial review of letf_engine.py (2026-12-18), for the confirmed findings F1..F11 in
research/fy/docs/ENGINE_LETF.md, section 'Review (2026-12-18)'. Each failed before its fix (on letf-engine-1.0; the
second F8 test on the first 1.1 draft), except test_review_f3_hold_controls_keep_their_own_schedule, a guard that
the F3 fix must not break. Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest

import guard
import letf_engine as E
from fy_helpers import bars_market, bdays, make_bars


def one_trade(days, n):
    t = np.zeros(n)
    t[list(days)] = 1.0
    return t


def _gbm(n, seed, mu=0.08, sigma=0.20, rate=0.03, funds=None):
    rng = np.random.default_rng(seed)
    lc = E.gbm_log_close(n, mu, sigma, rng)
    bars = E.bars_from_log_close(lc, rng, sigma_d=sigma / math.sqrt(252), gap_share=0.2)
    return E.synthetic_market({"U": bars}, funds or {"F3": ("U", 3.0, 0.0095, 10.0)}, rate=rate)


def _dip(tp=0.05, max_hold=20, reentry="level", stage=None):
    return E.Policy("dip", {"fund": "F3", "under": "U", "threshold": 0.03, "lookback": 10},
                    E.ExitSpec(tp=tp, stop=0.15, max_hold=max_hold, signal_exit=False, reentry=reentry), stage=stage)


# ---------------------------------------------------------------------------------------------------------------------
# F1: random entries in a fund that dies inside the window
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f1_random_entries_never_buy_a_dead_fund():
    n = 60
    c = np.linspace(100.0, 120.0, n)
    c[30:] = 0.0                                                    # the fund is worth zero from session 30
    m = bars_market(E, {"F": c}, cost_bps={"F": 10.0})
    assert int(np.argmax(m.dead[:, 0])) == 30 and m.last_known[0] == n - 1
    res = E.run(m, E.Sleeve("s", "F", one_trade([2, 10, 20], n), E.ExitSpec(max_hold=3, signal_exit=False)))
    assert len(res.trades) == 3
    rnd = E.control_random_entries(m, res, n_draws=50, seed=1)
    assert not np.isnan(rnd["lr"]).any()                            # was: NaN for 44 of 50 draws
    looped = E.control_random_entries(m, res, n_draws=50, seed=1, vectorized=False)   # was: ValueError
    assert np.array_equal(np.isneginf(looped["lr"]), np.isneginf(rnd["lr"]))
    fin = np.isfinite(rnd["lr"])
    np.testing.assert_allclose(looped["lr"][fin], rnd["lr"][fin], rtol=0, atol=1e-12)
    # a draw whose last trade is still open at the death is ruined there (as the strategy would be), zero after
    caught = np.isneginf(rnd["lr"]).any(axis=1)
    assert caught.any() and (~caught).any()
    for d in np.flatnonzero(caught):
        k = int(np.argmax(np.isneginf(rnd["lr"][d])))
        assert k == 29 and np.all(rnd["lr"][d, k + 1:] == 0.0)    # lr[29] is session 30
    assert np.all(np.isneginf(rnd["growth"][caught])) and np.all(np.isfinite(rnd["growth"][~caught]))


def test_review_f1_time_exit_control_stops_at_a_fund_death():
    n = 40
    c = np.linspace(100.0, 110.0, n)
    c[20:] = 0.0
    m = bars_market(E, {"F": c}, cost_bps={"F": 10.0})
    res = E.run(m, E.Sleeve("s", "F", 0.5 * one_trade([5, 15], n), E.ExitSpec(max_hold=8, signal_exit=False)))
    c2 = E.control_time_exit(m, res, T=10)
    assert c2.trades["exit_i"].max() <= 20                          # never held past the death session


# ---------------------------------------------------------------------------------------------------------------------
# F11: dust cash after an all-in purchase hid a ruin
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bps", [1.0, 3.0, 10.0, 17.0])
def test_review_f11_all_in_book_with_costs_is_ruined_when_its_fund_dies(bps):
    n = 20
    c = np.linspace(100.0, 120.0, n)
    c[10:] = 0.0
    m = bars_market(E, {"F": c}, cost_bps={"F": bps})
    r = E.run(m, E.Sleeve("s", "F", one_trade([2], n), E.ExitSpec(max_hold=30, signal_exit=False)))
    # was (1 bp): ruined_at -1, book 1.7e-17, lr -38.7 on the day, summary 'ruined' False
    assert r.ruined_at == 10 and r.book[-1] == 0.0
    assert np.isneginf(r.lr[9]) and np.all(r.lr[10:] == 0.0)
    assert E.summary(r)["ruined"]
    w = r.trades["alloc"].to_numpy(float)
    v = E.drift_book_lr(m, "F", [[2]], [[10]], [w], 0, n - 1, float(m.cost[0]))[0]
    assert np.isneginf(v[9]) and np.all(v[10:] == 0.0)
    np.testing.assert_allclose(v[:9], r.lr[:9], rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------------------------------------------------
# F2: the time-exit control held the market less than the strategy
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f2_time_exit_control_matches_the_strategy_time_in_market():
    m = _gbm(3000, seed=1)
    pol = _dip()
    res = E.run(m, pol, E.Book(exec_lag=1))
    s_tim = E.summary(res)["time_in_market"]
    legacy = E.control_time_exit(m, res, T=None)                    # T = the rounded mean hold (letf-engine-1.0)
    assert E.summary(legacy)["time_in_market"] < s_tim - 0.05       # 0.348 against 0.420: an exposure confound
    c = E.control_time_exit(m, res)                                 # default now: T matched
    info = c.params["time_exit"]
    assert info["match"] and info["overlap"] == "skip"
    T = info["T"][pol.sleeves(m)[0].name]
    assert T > legacy.params["time_exit"]["T"][pol.sleeves(m)[0].name]
    assert abs(E.summary(c)["time_in_market"] - s_tim) < 0.02
    assert abs(info["held_control"] / info["held_strategy"] - 1.0) < 0.05
    assert set(c.trades["entry_i"]) <= set(res.trades["entry_i"])
    assert np.all((c.trades["exit_i"] - c.trades["entry_i"] == T) | (c.trades["exit_i"] == res.i1))
    # a staged policy: one T per sleeve
    st = E.run(m, _dip(stage=(2, 3)), E.Book(exec_lag=1))
    cs = E.control_time_exit(m, st)
    assert len(cs.params["time_exit"]["T"]) == 2
    assert abs(E.summary(cs)["avg_weight"] - E.summary(st)["avg_weight"]) < 0.03


def test_review_f2_evaluate_uses_the_matched_time_exit_and_reports_it():
    m = _gbm(2000, seed=2)
    pol = _dip()
    met = E.evaluate_trial(m, pol, E.Book(exec_lag=1), family="dip", variant="review", window="SYNTH",
                           timestamp="2026-12-18T06:00:00Z", controls=("time_exit",), B=100)
    te = met["controls"]["time_exit"]
    assert te["time_exit_T"] == met["control_results"]["time_exit"].params["time_exit"]["T"]
    assert abs(te["time_in_market"] - te["strategy_time_in_market"]) < 0.03
    assert te["strategy_time_in_market"] == pytest.approx(met["strategy"]["time_in_market"])


# ---------------------------------------------------------------------------------------------------------------------
# F3: the replay controls ignored the strategy's schedule (trims under a cap)
# ---------------------------------------------------------------------------------------------------------------------

def _capped_scheduled(n=2000):
    m = _gbm(n, seed=2, mu=0.25, sigma=0.25, rate=0.02)            # a strong drift: capped positions drift above the cap
    e = np.arange(10, n - 80, 100)
    x = e + 60
    strat = [E.scheduled_sleeve("s", "F3", e, x, 0.25, m.n)]
    bk = E.Book(fund_cap=0.25, schedule="weekly")
    return m, strat, bk, E.run(m, strat, bk)


def test_review_f3_controls_trade_under_the_strategy_schedule():
    m, strat, bk, res = _capped_scheduled()
    assert res.w[:, 0].max() < 0.30                                 # weekly trims keep the weight near the cap
    cb = res.caps()
    assert (cb.schedule, cb.band, cb.fund_cap) == ("weekly", bk.band, 0.25)
    same = E.control_time_exit(m, res, T=60)                        # the strategy's own entries and holds
    np.testing.assert_allclose(same.lr, res.lr, rtol=0, atol=1e-12)    # was: 1.2e-2 apart (no trims)
    rnd = E.control_random_entries(m, res, n_draws=4, seed=3)
    assert rnd["vectorized"] is False                               # trims can bind: run() per draw
    rng = np.random.default_rng(3)
    f = m.fund_index("F3")
    lo, hi = max(res.i0, int(m.first_valid[f])), min(res.i1, int(m.last_known[f]))
    tr = res.trades
    Ed, Xd, Wd = E.random_entry_schedules(rng, (tr["exit_i"] - tr["entry_i"]).to_numpy(int),
                                          tr["alloc"].to_numpy(float), lo, hi, 4)
    for d in range(4):
        r = E.run(m, [E.scheduled_sleeve("x", "F3", Ed[d], Xd[d], Wd[d], m.n)], bk)
        np.testing.assert_allclose(r.lr, rnd["lr"][d], rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        E.control_random_entries(m, res, n_draws=2, vectorized=True)


def test_review_f3_vectorized_random_entries_kept_where_trims_cannot_bind():
    m = _gbm(1500, seed=4)
    res = E.run(m, _dip(), E.Book(exec_lag=1, schedule="weekly"))  # no finite cap below one fund: no trim binds
    a = E.control_random_entries(m, res, n_draws=6, seed=7)
    b = E.control_random_entries(m, res, n_draws=6, seed=7, vectorized=False)
    assert a["vectorized"] is True and b["vectorized"] is False
    np.testing.assert_allclose(a["lr"], b["lr"], rtol=0, atol=1e-12)


def test_review_f3_hold_controls_keep_their_own_schedule():
    m, strat, bk, res = _capped_scheduled(1200)
    hf = E.control_hold_fund(m, res)                                # buy and hold: no schedule
    assert hf.cfg.schedule == "none"
    cm = E.control_constant_mix(m, res)                             # its own daily schedule
    assert cm.cfg.schedule == "daily"


# ---------------------------------------------------------------------------------------------------------------------
# F4: calendar targets at the end of the data
# ---------------------------------------------------------------------------------------------------------------------

def _calendar_market(dates):
    return E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=1.0, bars=make_bars(dates, np.full(len(dates), 10.0)))},
                    synthetic=True)


def test_review_f4_turn_of_month_target_at_the_last_session():
    dates = E.projected_sessions("2026-10-01", "2026-11-27")      # HO_END: Friday after Thanksgiving
    assert pd.Timestamp("2026-11-26") not in dates and dates[-1] == pd.Timestamp("2026-11-27")
    m = _calendar_market(dates)
    t = pd.Series(E.tgt_calendar(m, "F", before=1, after=3), index=dates)
    # the last session of November 2026 is Monday 11-30: hold it, so buy at the close of 11-27
    assert t[pd.Timestamp("2026-11-27")] == 1.0                     # was 0 (the last target was always 0)
    assert t[pd.Timestamp("2026-11-25")] == 0.0                     # was 1 (11-27 taken for the month's last session)
    nxt = E.projected_sessions("2026-11-28", "2026-12-31")
    assert nxt[0] == pd.Timestamp("2026-11-30") and pd.Timestamp("2026-12-25") not in nxt


def test_review_f4_calendar_targets_do_not_depend_on_where_the_data_ends():
    full = E.projected_sessions("2026-01-02", "2027-06-30")
    for kind, kw in (("turn_of_month", {"before": 2, "after": 3}), ("months", {"months": [1, 12]}),
                     ("weekdays", {"weekdays": [0]})):
        ref = E.tgt_calendar(_calendar_market(full), "F", kind=kind, **kw)
        for cut in range(150, len(full) - 1, 7):
            got = E.tgt_calendar(_calendar_market(full[:cut + 1]), "F", kind=kind, **kw)
            np.testing.assert_array_equal(got, ref[:cut + 1], err_msg=f"{kind} cut {full[cut].date()}")
        for a in range(0, 120, 11):                                 # the start too (projected sessions before it)
            got = E.tgt_calendar(_calendar_market(full[a:]), "F", kind=kind, **kw)
            np.testing.assert_array_equal(got, ref[a:], err_msg=f"{kind} start {full[a].date()}")


def test_review_f4_projected_sessions_known_holidays():
    s = E.projected_sessions("2027-01-01", "2027-12-31")
    for d in ("2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
              "2027-09-06", "2027-11-25", "2027-12-24"):
        assert pd.Timestamp(d) not in s, d                          # NYSE 2027 holidays (observed)
    assert len(s) == 251
    s22 = E.projected_sessions("2022-01-01", "2022-12-31")
    assert pd.Timestamp("2022-06-20") not in s22 and pd.Timestamp("2022-12-26") not in s22 and len(s22) == 251
    assert pd.Timestamp("2021-12-31") in E.projected_sessions("2021-12-01", "2021-12-31")   # New Year on a Saturday


# ---------------------------------------------------------------------------------------------------------------------
# F5: regime cut points from the full sample
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f5_tercile_cuts_need_dates_and_stop_at_dev_end():
    dates = pd.bdate_range("2017-01-02", "2020-12-31")
    x = np.where(dates <= guard.DEV_END, 10.0 + (np.arange(len(dates)) % 3), 90.0)
    with pytest.raises(ValueError):
        E.tercile_cuts(x)                                           # was: the full sample, HOLDOUT included
    lo, hi = E.tercile_cuts(x, dates=dates)                         # end defaults to DEV_END
    assert 10.0 <= lo <= hi <= 12.0
    lo2, hi2 = E.tercile_cuts(x, dates=dates, end="2020-12-31")    # explicit: allowed
    assert hi2 == 90.0
    assert E.tercile_cuts(x, full_sample=True)[1] == 90.0


# ---------------------------------------------------------------------------------------------------------------------
# F6: Market.from_letf could not make a live-forward read
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f6_from_letf_passes_live_forward_to_the_loaders():
    dates = bdays("2027-01-04", 10)
    seen = []

    class Fake:
        ACCRUAL_TIMING = "fwd"

        @staticmethod
        def load_bars(sym, start=None, end=None, live_forward=False):
            seen.append(("bars", live_forward))
            return make_bars(dates, np.linspace(100, 110, 10))

        @staticmethod
        def load_synth(underlying, L, start=None, end=None, cost=None, live_forward=False):
            seen.append(("synth", live_forward))
            return make_bars(dates, np.linspace(50, 60, 10)).drop(columns=["adj_close"]).assign(ret=0.0, rf=0.02)

        @staticmethod
        def load_rates(start=None, end=None, live_forward=False):
            seen.append(("rates", live_forward))
            return pd.DataFrame({"date": dates, "rf": 0.02})

        @staticmethod
        def load_vix(start=None, end=None, live_forward=False):
            seen.append(("vix", live_forward))
            return pd.DataFrame({"date": dates, "vix": 20.0})

    E.Market.from_letf({"SPX": "^GSPC"}, {"S3": {"kind": "synth", "underlying": "SPX", "L": 3.0}}, end="2027-01-15",
                       loader=Fake, live_forward=True)
    assert seen and all(lf is True for _, lf in seen)
    seen.clear()
    E.Market.from_letf({"SPX": "^GSPC"}, {"S3": {"kind": "synth", "underlying": "SPX", "L": 3.0}}, end="2027-01-15",
                       loader=Fake)
    assert seen and all(lf is False for _, lf in seen)
    with pytest.raises(ValueError):                                 # real data never flagged synthetic (no guard)
        E.Market.from_letf({"SPX": "^GSPC"}, {"S3": {"kind": "synth", "underlying": "SPX", "L": 3.0}},
                           end="2027-01-15", loader=Fake, synthetic=True)


# ---------------------------------------------------------------------------------------------------------------------
# F8: the spec hash did not tell lambdas apart (K undercounted)
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f8_spec_hash_tells_callables_apart():
    a = E.Policy("signal", {"fund": "F3", "fn": lambda mm: mm.series["VIX"] > 30})
    b = E.Policy("signal", {"fund": "F3", "fn": lambda mm: mm.series["VIX"] > 40})
    assert E.spec_hash(a.spec()) != E.spec_hash(b.spec())         # was equal ('<lambda>' for both)
    a2 = E.Policy("signal", {"fund": "F3", "fn": lambda mm: mm.series["VIX"] > 30})
    assert E.spec_hash(a.spec()) == E.spec_hash(a2.spec())         # the same rule written twice: one trial

    def make(th, n=5):
        return lambda mm: mm.series["VIX"] > th + n

    c1, c2, c3 = (E.Policy("signal", {"fund": "F3", "fn": make(t)}) for t in (30, 40, 30))
    assert E.spec_hash(c1.spec()) != E.spec_hash(c2.spec())       # closures with other values
    assert E.spec_hash(c1.spec()) == E.spec_hash(c3.spec())

    def g(mm, th=30.0):
        return mm.series["VIX"] > th

    def g2(mm, th=35.0):
        return mm.series["VIX"] > th

    g2.__qualname__ = g.__qualname__
    assert E.spec_hash(E.Policy("signal", {"fund": "F3", "fn": g}).spec()) != \
        E.spec_hash(E.Policy("signal", {"fund": "F3", "fn": g2}).spec())    # defaults count
    E.spec_hash(E.Policy("signal", {"fund": "F3", "fn": np.sign}).spec())    # builtins and ufuncs still hash


def test_review_f8_spec_hash_is_the_same_in_every_python_process():
    """String hashing is salted per process (PYTHONHASHSEED), so a set of strings in the params, or a set literal
    in a rule's code (a frozenset constant), printed in hash order gave another spec hash in every process."""
    import os
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(f"""
        import sys
        sys.dont_write_bytecode = True
        sys.path.insert(0, {E.__file__.rsplit('/', 1)[0]!r})
        import letf_engine as E
        p = E.Policy("signal", {{"fund": "F3", "funds": {{"SSO", "QLD", "TQQQ", "UPRO", "SOXL"}},
                                "fn": lambda mm: mm.series["VIX"] if mm.name in {{"SSO", "QLD", "TQQQ"}} else 0}})
        print(E.spec_hash(p.spec()))
    """)
    outs = set()
    for seed in ("1", "2", "3"):
        r = subprocess.run([sys.executable, "-I", "-c", code], env=dict(os.environ, PYTHONHASHSEED=seed),
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        outs.add(r.stdout.strip())
    assert len(outs) == 1, outs


# ---------------------------------------------------------------------------------------------------------------------
# F9: the registry kept only the annualized Sharpe ratio
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f9_headline_has_the_per_session_sharpe_for_the_dsr():
    m = _gbm(1500, seed=5)
    met = E.evaluate_trial(m, _dip(), E.Book(exec_lag=1), family="dip", variant="f9", window="SYNTH",
                           timestamp="2026-12-18T06:00:00Z", controls=("hold_fund",), B=100)
    h = met["record"]["metrics"]
    assert h["sharpe_daily"] == pytest.approx(h["sharpe"] / math.sqrt(252))
    assert h["sessions"] == len(met["result"].lr)


# ---------------------------------------------------------------------------------------------------------------------
# F10: a time exit on a session without a bar skipped the resting orders of the next session
# ---------------------------------------------------------------------------------------------------------------------

def test_review_f10_time_exit_on_a_missing_bar_keeps_the_resting_orders():
    dates = bdays("2004-06-01", 6)
    b = make_bars(dates, [10.0, 10.0, 10.0, 10.0, 11.5, 11.8], open_=[10.0, 10.0, 10.0, 10.0, 12.0, 11.5])
    b = b.drop(index=3)                                             # no bar on session 3, the time-exit session
    m = E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=2.0, bars=b, cost_bps=0.0)}, synthetic=True)
    r = E.run(m, E.Sleeve("s", "F", one_trade([1], 6), E.ExitSpec(tp=0.10, max_hold=2, signal_exit=False)))
    t = r.trades.iloc[0]
    # the take-profit limit still rests at the open of session 4: it gaps through, filled at 12.0 (was 'time' at 11.5)
    assert (t["entry_i"], t["exit_i"], t["reason"], t["when"]) == (1, 4, "tp_gap", "open") and t["exit_px"] == 12.0
    # a fund that dies on the next session: lost there ('ruin' at session 4; was 'time' at session 5)
    b2 = make_bars(dates, [10.0, 10.0, 10.0, 10.0, 0.0, 0.0], open_=[10.0, 10.0, 10.0, 10.0, 9.0, 0.0]).drop(index=3)
    m2 = E.Market(dates, 0.0, funds={"F": E.FundSpec(lev=2.0, bars=b2, cost_bps=0.0)}, synthetic=True)
    t2 = E.run(m2, E.Sleeve("s", "F", 0.5 * one_trade([1], 6), E.ExitSpec(max_hold=2, signal_exit=False))).trades
    assert (t2["exit_i"].iat[0], t2["reason"].iat[0], t2["exit_px"].iat[0]) == (4, "ruin", 0.0)
    # without a resting order the time exit is at the next close, as before
    t3 = E.run(m, E.Sleeve("s", "F", one_trade([1], 6), E.ExitSpec(max_hold=2, signal_exit=False))).trades.iloc[0]
    assert (t3["exit_i"], t3["reason"], t3["exit_px"]) == (4, "time", 11.5)
