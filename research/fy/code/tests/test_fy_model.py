"""LIVE_LETF 19.1 T1, T5-T12, T14: mapping, close stop, Wald, exact mean, carry, coherence, earnings, calendar,
floor and ruin, reproducibility. Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest

import fy_model as M
import fy_model_helpers as HP
import letf_data
import letf_engine
import theory_letf as TL

N_BIG = 200_000


# ----------------------------------------------------------------------------------------------------- T1 mapping

def _random_bars(n, seed, big=False):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.02, n)
    if big:
        r[n // 2] = -0.45 if seed % 2 else 0.55
    C = 100 * np.exp(np.cumsum(np.r_[0.0, r[1:]]))
    pc = np.r_[C[0], C[:-1]]
    O = pc * np.exp(rng.normal(0, 0.006, n))
    H = np.maximum(O, C) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    Lo = np.minimum(O, C) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    rf = rng.uniform(0.0, 0.06, n)
    days = pd.bdate_range("2010-01-04", periods=n + 1)
    d = (days[1:] - days[:-1]).days.to_numpy(float) / 360
    return O, H, Lo, C, rf, d, days[:n]


@pytest.mark.parametrize("L", [2, 3, -2, -3])
@pytest.mark.parametrize("big", [False, True])
def test_t1_mapping_equals_engine_and_synth(L, big):
    c = 0.0095 + 0.004 * abs(L)
    O, H, Lo, C, rf, d, dates = _random_bars(300, seed=abs(L) * 10 + int(big) + (L < 0), big=big)
    ref = letf_engine.fund_path(O, H, Lo, C, rf, d, L, expense=c, base=1.0, rate_lag=0)
    pc = C[:-1]
    mine = M.fund_ohlc(L, c, rf[1:], d[1:], O[1:] / pc - 1, C[1:] / pc - 1, H[1:] / pc - 1, Lo[1:] / pc - 1)
    for k in ("open", "high", "low", "close"):
        np.testing.assert_allclose(mine[k], ref[k][1:], rtol=0, atol=1e-12)
    sp = letf_data.synth_path(dates, np.r_[np.nan, C[1:] / pc - 1], L, c, rf, xo=np.r_[np.nan, O[1:] / pc - 1],
                              xh=np.r_[np.nan, H[1:] / pc - 1], xl=np.r_[np.nan, Lo[1:] / pc - 1], base=1.0, d=d)
    breach = sp["breach_intraday"].to_numpy()[1:]
    if not breach.any():                         # synth_path flags an intraday breach; the engine kills the fund
        for k in ("open", "high", "low", "close"):
            np.testing.assert_allclose(mine[k], sp[k].to_numpy()[1:], rtol=0, atol=1e-12)
    # the simulator's mapping (closes and opens; no intraday ruin draw) equals fund_ohlc where the low does not breach
    P = {"G": np.log(O[1:] / pc)[None, :30], "X": np.log(C[1:] / pc)[None, :30], "eG": (O[1:] / pc - 1)[None, :30],
         "eX": (C[1:] / pc - 1)[None, :30], "s2h": np.full((1, 30), 1e-12), "s2l": np.full((1, 30), 1e-12),
         "U": np.ones((1, 30)), "V": np.ones((1, 30)), "d": d[1:31]}
    fp = M.FundPaths(P, L, c, float(rf[5]))
    m2 = M.fund_ohlc(L, c, np.full(30, rf[5]), d[1:31], O[1:31] / pc[:30] - 1, C[1:31] / pc[:30] - 1,
                     np.maximum(O[1:31], C[1:31]) / pc[:30] - 1, np.minimum(O[1:31], C[1:31]) / pc[:30] - 1)
    np.testing.assert_allclose(fp.F[0], m2["close"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fp.FO[0], m2["open"], rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------------------- T5 close stop

@pytest.mark.parametrize("sigma,stop,H", [(0.02, 0.15, 30), (0.03, 0.25, 30), (0.015, 0.15, 10)])
def test_t5_close_stop_bgk(sigma, stop, H):
    P = HP.comparator_paths(sigma, 0.0, 0.0, N_BIG, seed=55 + H)
    o = M.exit_outcomes(M.FundPaths(P, 1, 0.0, 0.0), None, stop, [H], 0.0)[H]
    p_mc = float(np.mean(o["cat"] == 1))
    a = -math.log1p(-stop)
    p_bgk = HP.one_barrier_min_p(a + TL.BGK * sigma, -0.5 * sigma ** 2, sigma, H)
    assert abs(p_mc - p_bgk) <= 0.01, (p_mc, p_bgk)
    assert np.all(o["R"][o["cat"] == 1] <= -stop + 1e-12)       # every stop fill is a close at or below the stop


# ------------------------------------------------------------------------------------------------------- T6 Wald

def test_t6_wald_every_exit():
    sigma, phi = 0.02, 0.3
    d = 1 / 360
    rf = math.expm1(0.5 * sigma ** 2) / d                          # log(1 + rf d) = sigma^2 / 2: zero log drift
    P = HP.comparator_paths(sigma, phi, rf, N_BIG, seed=66, d=d)
    fp = M.FundPaths(P, 1, 0.0, rf)
    assert np.allclose(fp.kk, 0.0)
    grid = M.exit_grid()
    grid = grid[grid["earn_cut"] == "pre"]
    cache = {}
    for (tp, st), g in grid.groupby(["tp", "stop"], dropna=False, sort=False):
        tpv = None if pd.isna(tp) else float(tp)
        stv = None if pd.isna(st) else float(st)
        oc = M.exit_outcomes(fp, tpv, stv, list(g["max_hold"]), 0.0, cache)
        for H, o in oc.items():
            x = np.log1p(o["R"])
            se = float(np.std(x)) / math.sqrt(len(x))
            assert abs(float(np.mean(x))) <= 4 * se + 1e-6, (tpv, stv, H, np.mean(x), se)


# ------------------------------------------------------------------------------------------------- T7 exact mean

def test_t7_exact_mean_and_k_tables():
    P = M.make_test_params(3)
    d = np.full(31, 1 / 360)
    d[4] = 3 / 360                                                 # a Friday
    half = np.zeros(31, bool)
    half[5] = True
    rf = 0.045
    for key, group, rk in (("SPX", "broad", float("nan")), ("NVDA", "single", 3.0), ("NEWCO", "single", 7.0)):
        um = M.umodel(P, key, group)
        paths = M.simulate_model(um, 0.0004, 0.0003, "am", float("nan"), False, rk, d, half, rf, 100_000,
                                 np.random.default_rng(9))
        g = np.exp(paths["X"])
        m = g.mean(axis=0)
        se = g.std(axis=0) / math.sqrt(g.shape[0])
        target = 1 + rf * d[1:31]
        assert np.all(np.abs(m - target) <= 4.5 * se), (key, np.max(np.abs(m - target) / se))
    pc = HP.comparator_paths(0.02, 0.3, rf, 100_000, 4, d=d, half=half)
    g = np.exp(pc["X"])
    assert np.all(np.abs(g.mean(axis=0) - (1 + rf * d[1:31])) <= 4.5 * g.std(axis=0) / math.sqrt(100_000))
    # K tables: interpolation against the exact log-MGF on the range of daily volatilities (declared: <= 1e-9 up to
    # s = 0.05; the error grows with s on fat-tailed pools, reported in fy_calib_v1.json)
    um = M.umodel(P, "NVDA", "single")
    rng = np.random.default_rng(1)
    s = np.exp(rng.uniform(math.log(1e-4), math.log(0.05), 4000))
    for kt in (um.ktab, um.ktab_half, um.earn["ktab"]):
        assert np.max(np.abs(kt(s) - kt.exact(s))) <= 1e-9
    s2 = np.exp(rng.uniform(math.log(0.05), math.log(0.3), 2000))
    assert np.max(np.abs(um.ktab(s2) - um.ktab.exact(s2))) <= 1e-6
    gk = M.KTable([(1.0, HP.gaussian_pool(50_000, 0.3, 2).sum(axis=1))])
    assert np.max(np.abs(gk(s) - gk.exact(s))) <= 1e-12


# ------------------------------------------------------------------------------------------------------- T8 carry

D2_TABLE = [  # L, sigma, c, be_mu, drag_hold, drag_vol, drag_carry, hurdle, tp_u_move@10, stop_u_move@10
    (3, 0.18, 0.014, 0.053, 0.0225, 0.0116, 0.0110, 0.0091, 0.065, -0.050),
    (3, 0.38, 0.020, 0.223, 0.0632, 0.0516, 0.0117, 0.0226, 0.070, -0.046),
    (2, 0.60, 0.0875, 0.404, 0.0577, 0.0429, 0.0149, 0.0312, 0.106, -0.069),
    (-3, 0.18, 0.016, -0.054, 0.0063, 0.0231, -0.0168, -0.0037, -0.060, 0.055),
]


@pytest.mark.parametrize("row", D2_TABLE)
def test_t8_carry_against_d2_table(row):
    L, sig, c, be, dh, dv, dc, hu, tpm, stm = row
    rf = 0.04
    d = np.array(([1, 1, 1, 1, 3] * 6)[:30], float) / 360       # 30 sessions = 6 weeks = 42 days; 10 sessions = 14
    out = M.carry_columns(L, c, rf, d, 30, sig, sig, 0.20, 0.15, 10.0, 10.0)
    assert out["be_mu_m"] == pytest.approx(be, abs=6e-4)
    assert out["drag_hold"] == pytest.approx(dh, abs=6e-5)
    assert out["drag_vol_hold"] == pytest.approx(dv, abs=6e-5)
    assert out["drag_carry_hold"] == pytest.approx(dc, abs=6e-5)
    assert out["hurdle_u_hold"] == pytest.approx(hu, abs=6e-5)
    assert out["tp_u_move"] == pytest.approx(tpm, abs=6e-4)
    assert out["stop_u_move"] == pytest.approx(stm, abs=6e-4)


def test_t8_breakeven_csv():
    t = pd.read_csv(M.RESULTS / "theory_letf_s2_breakeven.csv")
    for r in t.itertuples():
        b2 = M.carry_columns(2, 0.014, 0.04, np.full(30, 1 / 360), 30, r.sigma, r.sigma, None, None, np.nan, np.nan)
        b3 = M.carry_columns(3, 0.019, 0.04, np.full(30, 1 / 360), 30, r.sigma, r.sigma, None, None, np.nan, np.nan)
        assert b2["be_mu_m"] == pytest.approx(r.prem_2x_vs_cash, abs=1e-9)
        assert b3["be_mu_m"] == pytest.approx(r.prem_3x_vs_cash, abs=1e-9)


# --------------------------------------------------------------------------------------------------- T9 coherence

def test_t9_coherence():
    P = M.make_test_params(1)
    um = M.umodel(P, "NVDA", "single")
    paths = M.simulate_model(um, 0.0009, 0.0008, "am", float("nan"), False, 4.0, np.full(31, 1 / 360),
                             np.zeros(31, bool), 0.04, 20_000, np.random.default_rng(2))
    for L in (2, -2, 3, -3):
        fp = M.FundPaths(paths, L, 0.01, 0.04)
        t05, t10, t20, t30, t50 = (fp.touch(1 + x) for x in (0.05, 0.10, 0.20, 0.30, 0.50))
        for hi, lo in ((t10, t05), (t20, t10), (t30, t20), (t50, t30)):
            assert not np.any(hi & ~lo)
        p_prev = None
        for st in (0.10, 0.15, 0.20, 0.25, 0.30):
            p = float(np.mean(M.exit_outcomes(fp, None, st, [30], 10.0)[30]["cat"] == 1))
            if p_prev is not None:
                assert p <= p_prev
            p_prev = p


# ---------------------------------------------------------------------------------------------------- T10 earnings

SESS = [str(x.date()) for x in pd.bdate_range("2026-01-05", periods=60)]


def test_t10_reaction_sessions_and_next_reaction():
    s = SESS
    assert M.reaction_sessions(s[3], "am", s) == [s[3]]
    assert M.reaction_sessions(s[3], "pm", s) == [s[4]]
    assert M.reaction_sessions(s[3], "", s) == [s[3], s[4]]
    assert M.reaction_sessions(s[3], "unknown", s) == [s[3], s[4]]
    assert M.reaction_sessions("2026-01-10", "pm", s) == ["2026-01-12"]       # a Saturday report
    e = s[10]
    assert M.next_reaction(e, [(e, "pm")], s) == (1.0, False)
    k, today = M.next_reaction(e, [(e, "am")], s)
    assert math.isnan(k) and today
    assert M.next_reaction(e, [(e, "")], s) == (1.0, True)
    k, today = M.next_reaction(e, [(s[9], "pm")], s)
    assert math.isnan(k) and today
    assert M.next_reaction(e, [(s[15], "am"), (s[20], "pm")], s) == (5.0, False)
    k, today = M.next_reaction(e, [(s[50], "am")], s)                          # 40 sessions out: none within 31
    assert math.isnan(k) and not today


def test_t10_hold_eff_and_earn_block():
    P = M.make_test_params(0)
    cal = HP.calendar_frame("2026-12-18")
    U = pd.DataFrame([HP.ustate_row("NVDA", "single", h=0.0009, q=0.0008, sigma_c_d=0.03, react_k=1.0,
                                    partial=0.01, n_paths=2000),
                      HP.ustate_row("INTC", "single", h=0.0006, q=0.0006, sigma_c_d=0.025, react_k=8.0,
                                    partial=0.0, n_paths=2000)])
    F = HP.funds_frame([("NVDL", "NVDA", 2, 0.0875, 10.0), ("INTX", "INTC", 2, 0.08, 10.0)])
    fc = M.forecast(P, U, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    M.check_forecast_frame(fc, F, M.exit_grid())
    nv = fc[fc["ticker"] == "NVDL"]
    pre = nv[nv["earn_cut"] == "pre"]
    assert (pre["hold_eff"] == 0).all() and pre["model_flags"].str.contains("earn_block").all()
    assert pre["p_tp_m"].isna().all() and pre["sigma_m"].isna().all()
    thru = nv[nv["earn_cut"] == "thru"].iloc[0]
    assert thru["hold_eff"] == 30 and np.isfinite(thru["p_tp_m"]) and "earn_block" not in thru["model_flags"]
    ix = fc[fc["ticker"] == "INTX"].set_index("exit_id")
    assert ix.loc["tp20_s15_h30", "hold_eff"] == 7 and ix.loc["tp20_s15_h5", "hold_eff"] == 5
    assert ix.loc["tp20_s15_h30_thru", "hold_eff"] == 30


def test_t10_variance_neutral_and_jump_scale():
    P = M.make_test_params(0)
    um = M.umodel(P, "NVDA", "single")
    h0, q0, part = 0.0009, 0.0007, 0.012
    d = np.full(31, 1 / 360)
    hh, qq = M.pm_update(um, h0, q0, part, 0.04 / 360, False)
    paths = M.simulate_model(um, h0, q0, "pm", part, False, 1.0, d, np.zeros(31, bool), 0.04, 100_000,
                             np.random.default_rng(5))
    e = um.earn
    sE = e["k"] * math.sqrt(qq) ** e["alphaE"]
    assert np.allclose(paths["v"][:, 0], sE * sE, rtol=0, atol=1e-15)       # the jump scale k s^alphaE
    z = (paths["X"][:, 0] - (math.log1p(0.04 / 360) - e["ktab"](np.array([sE]))[0])) / sE
    assert abs(z.mean()) < 4 / math.sqrt(len(z)) * z.std() and abs(z.var() - 1) < 0.03
    # variance-neutral reaction session: the next session's h is the neutral update of (hh, qq), for every path
    q1 = (1 - um.phi) * qq + um.phi * hh
    h1 = (1 - um.rho) * q1 + um.rho * hh
    assert np.allclose(paths["v"][:, 1], h1, rtol=1e-12, atol=0)
    # a reaction on e itself: the am's session e is neutral, so session 1's h is deterministic
    pa = M.simulate_model(um, h0, q0, "am", float("nan"), True, float("nan"), d, np.zeros(31, bool), 0.04, 1000,
                          np.random.default_rng(1))
    q1 = (1 - um.phi) * q0 + um.phi * h0
    assert np.allclose(pa["v"][:, 0], (1 - um.rho) * q1 + um.rho * h0, rtol=1e-12)
    # and the pm's update is neutral too when e is a reaction session
    assert M.pm_update(um, h0, q0, 0.3, 0.0, True) == pytest.approx(((1 - um.rho) * q1 + um.rho * h0, q1))


# ---------------------------------------------------------------------------------------------------- T11 calendar

def test_t11_forward_accrual_closures_and_half_days():
    cal = HP.livecal_calendar("2026-12-22")       # Dec 24 half day, Dec 25 closed, Dec 31 / Jan 1 closed
    sess = list(cal["session"])
    assert "2026-12-25" not in sess and "2027-01-01" not in sess
    k24 = sess.index("2026-12-24")
    assert cal["d"][k24] == pytest.approx(4 / 360) and bool(cal["half_day"][k24])
    fri = [i for i, s in enumerate(sess) if pd.Timestamp(s).day_of_week == 4 and i + 1 < 31 and
           (pd.Timestamp(sess[i + 1]) - pd.Timestamp(s)).days == 3]
    assert fri and all(cal["d"][i] == pytest.approx(3 / 360) for i in fri)
    # a near-zero-volatility comparator: the hold row's R is the carry compounded over the calendar's d
    P = M.make_test_params(0)
    U = pd.DataFrame([HP.ustate_row("SPX", "broad", sigma_c_d=1e-9, ss62=0.0, n_paths=500, rf=0.05)])
    F = HP.funds_frame([("UPRO", "SPX", 3, 0.0095, 10.0), ("SPXU", "SPX", -3, 0.0095, 10.0)])
    fc = M.forecast(P, U, F, cal, run_kind="am", entry_session="2026-12-22", workers=1)
    d = cal["d"].to_numpy()[1:]
    cf = (1 - 0.001) / (1 + 0.001)
    for t, L in (("UPRO", 3), ("SPXU", -3)):
        for H in (5, 10, 30):
            row = fc[(fc["ticker"] == t) & (fc["exit_id"] == f"tpnone_snone_h{H}")].iloc[0]
            want = np.prod(1 + (0.05 - 0.0095) * d[:H]) * cf - 1
            assert row["e_ret_c"] == pytest.approx(want, abs=1e-9)
            assert row["drag_carry_hold"] == pytest.approx(((L - 1) * 0.05 + 0.0095) * d[:H].sum(), abs=1e-15)
    # half-day scaling of the session part (comparator): Var(I) x 3.5/6.5
    half = np.zeros(31, bool)
    half[2] = True
    pc = HP.comparator_paths(0.02, 0.3, 0.0, 200_000, 8, half=half)
    I = pc["X"] - pc["G"]
    ratio = I[:, 1].var() / I[:, 0].var()
    assert ratio == pytest.approx(3.5 / 6.5, abs=0.01)
    assert pc["s2h"][0, 1] == pytest.approx(0.02 ** 2 * 0.7 * 3.5 / 6.5)


# ---------------------------------------------------------------------------------------------- T12 floor and ruin

@pytest.mark.parametrize("L,move", [(3, -0.40), (-2, 0.50)])
def test_t12_floor_and_ruin(L, move):
    x = math.log1p(move)
    G = np.array([[0.0, 0.0, 0.0]])
    X = np.array([[0.01 * np.sign(L), x, 0.02]])
    P = {"G": G, "X": X, "eG": np.expm1(G), "eX": np.expm1(X), "s2h": np.full((1, 3), 0.25),
         "s2l": np.full((1, 3), 0.25), "U": np.zeros((1, 3)), "V": np.ones((1, 3)), "d": np.full(3, 1 / 360)}
    fp = M.FundPaths(P, L, 0.01, 0.0)          # rf = 0: an inverse fund's interest would leave a sliver at -1/L
    assert fp.ruin[0, 1] and fp.F[0, 1] == 0 and fp.F[0, 2] == 0
    for tp, st in ((0.20, None), (0.20, 0.15), (None, None)):
        o = M.exit_outcomes(fp, tp, st, [3], 10.0)[3]
        k, R = int(o["k"][0]), float(o["R"][0])
        if tp is not None:                       # U = 0 with a huge bridge: the limit is touched on session 1
            assert k == 1 and o["cat"][0] == 0
            continue
        assert k == 2 and R == -1.0 and bool(o["ruin"][0])
        assert o["cat"][0] == (1 if st is not None else 2)
    # ruin before a touch in the same session: the touch is flagged ambiguous, the exit is at 0
    P2 = dict(P)
    P2["U"] = np.ones((1, 3))
    P2["U"][0, 1] = 0.0                          # the limit would be touched on the ruin session
    fp2 = M.FundPaths(P2, L, 0.01, 0.0)
    o = M.exit_outcomes(fp2, 0.20, 0.15, [3], 10.0)[3]
    assert int(o["k"][0]) == 2 and float(o["R"][0]) == -1.0 and bool(o["amb"][0]) and o["cat"][0] == 1
    # deterministic bars: the fund is wiped and stays at zero
    b = M.fund_ohlc(L, 0.01, 0.0, np.full(3, 1 / 360), np.zeros(3), np.expm1(X[0]), np.maximum(np.expm1(X[0]), 0),
                    np.minimum(np.expm1(X[0]), 0))
    assert b["close"][1] == 0 and b["close"][2] == 0 and b["low"][1] == 0


# ------------------------------------------------------------------------------------------- T14 reproducibility

def _small_universe():
    P = M.make_test_params(2)
    U = pd.DataFrame([HP.ustate_row("SPX", "broad", h=0.0001, q=0.00012, sigma_c_d=0.011, partial=0.003, n_paths=1500),
                      HP.ustate_row("SOX", "sector", h=0.0004, q=0.0005, sigma_c_d=0.021, partial=-0.01, n_paths=1500),
                      HP.ustate_row("NVDA", "single", h=0.0009, q=0.0008, sigma_c_d=0.03, partial=0.02,
                                    react_k=9.0, n_paths=1500),
                      HP.ustate_row("ZZZ", "single", h=0.001, q=0.001, sigma_c_d=0.03, partial=0.0, n_paths=1500,
                                    earn_status="none_found")])
    F = HP.funds_frame([("UPRO", "SPX", 3, 0.0095, 10.0), ("SOXL", "SOX", 3, 0.0095, 10.0),
                        ("SPXU", "SPX", -3, 0.0095, 10.0), ("NVDL", "NVDA", 2, 0.0875, 10.0),
                        ("NVD", "NVDA", -2, 0.0099, 10.0), ("ZZZU", "ZZZ", 2, 0.0099, 10.0)])
    return P, U, F, HP.calendar_frame("2026-12-18")


def test_t14_reproducibility_workers_and_chunks():
    P, U, F, cal = _small_universe()
    a = M.forecast(P, U, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    b = M.forecast(P, U, F, cal, run_kind="pm", entry_session="2026-12-18", workers=4)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    c = M.forecast(P, U, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    pd.testing.assert_frame_equal(a, c, check_exact=True)
    part = F[F["underlying_key"] == "NVDA"].reset_index(drop=True)
    d = M.forecast(P, U, part, cal, run_kind="pm", entry_session="2026-12-18", workers=2)
    pd.testing.assert_frame_equal(a[a["underlying_key"] == "NVDA"].reset_index(drop=True), d, check_exact=True)
    z = a[a["ticker"] == "ZZZU"]
    assert z["model_flags"].str.contains("earn_unknown").all() and z["model_flags"].str.contains("params_peers").all()


def test_t14_streams_independent():
    P, U, F, cal = _small_universe()
    a = M.forecast(P, U, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    U2 = U.copy()
    U2["sigma_c_d"] = U2["sigma_c_d"] * 1.5
    U2["ss62"] = U2["ss62"] * 2.0
    b = M.forecast(P, U2, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    pd.testing.assert_frame_equal(a[list(M.M_COLUMNS)], b[list(M.M_COLUMNS)], check_exact=True)
    assert not a["p_tp_c"].equals(b["p_tp_c"])
    U3 = U.copy()
    U3["h"] = U3["h"] * 1.7
    c = M.forecast(P, U3, F, cal, run_kind="pm", entry_session="2026-12-18", workers=1)
    cmp_cols = [x for x in M.CMP_COLUMNS]
    pd.testing.assert_frame_equal(a[cmp_cols], c[cmp_cols], check_exact=True)
    assert not a["p_tp_m"].equals(c["p_tp_m"])
