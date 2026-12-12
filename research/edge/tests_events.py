"""Checks for the event model (run: python -m research.edge.tests_events). Synthetic inputs only; no market data
(the guide-model checks use the sourced guide histories in events.py).

1. A flat (lognormal) smile, cleaned by chains.build_expiry and fitted by SVI, gives back the lognormal quantiles
   of R = S_T/S0 - 1 (S0 = parity spot) and E|R| = ATM straddle / (D S0) within tolerance.
2. A skewed smile generated from known SVI parameters: the fitted smile's risk-neutral quantiles match those of the
   true parameters, and the closed-form CDF matches a finite-difference digital of the PUT on the true smile.
3. Near Lee's bound: data that want a wing slope above the cap are fitted at <= LEE_CAP; a smile whose true slope
   is ~2 (mass escaping to S = 0, butterfly arbitrage) is not published (invalid density), and no published quantile
   ever lies outside the quoted strikes; a steep but arbitrage-free smile is still fitted and published correctly.
4. Empirical-Bayes shrinkage of the event-move scale: the DerSimonian-Laird tau^2 is recovered on simulated names,
   the own-data weight rises with n toward 1, and identical names get little own weight.
5. Beta-binomial: posterior mean formula, Laplace's rule at alpha = beta = 1, EB recovery of the prior mean.
6. Predictive pieces: the Student-t predictive covers at its nominal rate; the two-part own-guide model gives
   P(beat) = (k+1)/(n+2) and a continuous, monotone CDF; the variance-preserving KDE keeps the sample variance.
7. Window draws: the non-event compensator and the GJR path.
8. Guide models in real time: the chosen inflation reaches the target coverage, and inflation widens every piece.
9. Prediction-market prices (spread / one-sided / depth gate) and the fetch cache (age and base-session rules).
10. Base session and stale bars: session_frame's two --origin conventions, the pm origin-file rule, stale names.
11. build_events: window bounds, estimated dates, untimed reports, TGTX's prelim.
12. Rows: horizon_sessions always equals the sessions to exit_day; the move rows' gates (stale bars, invalid
    density, quantiles outside the quotes, long windows, TGTX's readout); the owner-rule rows (Dec-18 buy rule n/a
    without a whisper, product with one; kill test; TGTX trigger n/a); ORCL's wide Polymarket book blanked. Every row
    meant to be scored has a resolution clause; no_score rows say why; probabilities lie in [0.02, 0.98].
13. Market gate (E3-1): chains blanked overnight (FIX-like), one-sided (TSEM-like) or with a far straddle strike
    publish no market number / no straddle; returns are measured from the base close (exact change of basis); the
    cached allparts1 FIX/TSEM/MTSI chains are checked when present.
14. Row rules (E3-3, E3-4): the [0.02, 0.98] clip with the raw value kept (a Kalshi strike 5% below consensus);
    no_score on estimated dates, unfixed thresholds, the duplicate MU EPS row and the TGTX timing row.
15. Cache owner, archive first, chain budget and the plain-UA Yahoo session (E3-2, E3-7, E3-5; no network).
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import chains, events


def _chain(F, D, T, svol_fn, strikes, rel_half=0.01):
    """Synthetic Yahoo-style call and put tables priced with Black-76 at total vol svol_fn(k)."""
    K = np.asarray(strikes, float)
    s = svol_fn(np.log(K / F))
    out = []
    for is_call in (True, False):
        p = chains.b76_price(F, K, D, s, is_call)
        half = np.maximum(0.005, rel_half * p)
        df = pd.DataFrame({"strike": K, "bid": np.round(p - half, 4), "ask": np.round(p + half, 4), "lastPrice": p,
                           "volume": 10, "openInterest": 100, "lastTradeDate": pd.Timestamp("2026-12-10")})
        out.append(df[df["bid"] > 0].reset_index(drop=True))
    return out


def test_lognormal_smile():
    asof = pd.Timestamp("2026-12-10 16:00")
    expiry = pd.Timestamp("2027-01-08")
    r, F0, sig = 0.04, 100.0, 0.55
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    calls, puts = _chain(F0, D, T, lambda k: np.full_like(k, sig * math.sqrt(T)), np.arange(40, 220.1, 2.5))
    e = chains.build_expiry("TEST", expiry, asof, F0 * D, r, calls, puts)
    mk = events.market_side(e, calls, puts)
    s = sig * math.sqrt(T)
    exact = {q: math.exp(s * stats.norm.ppf(q) - 0.5 * s * s) * F0 / mk["S0"] - 1 for q in events.QS}
    err = max(abs(mk["q"][q] - exact[q]) for q in events.QS)
    S0 = mk["S0"]
    eabs = float(chains.b76_price(F0, S0, D, s, True) + chains.b76_price(F0, S0, D, s, False)) / (D * S0)
    out = {"max_q_err": round(err, 5), "E_absR": round(mk["E_absR"], 5), "E_absR_exact": round(eabs, 5),
           "F_err": round(e.F / F0 - 1, 6), "flags": mk["flags"]}
    assert err < 0.004, out
    assert abs(mk["E_absR"] - eabs) < 0.002, out
    assert "smile_poor" not in mk["flags"], out
    cdf_err = max(abs(mk["cdf_R"](exact[q]) - q) for q in events.QS)
    assert cdf_err < 0.01, (cdf_err, out)
    return out


def test_skewed_svi_smile():
    asof = pd.Timestamp("2026-12-10 16:00")
    expiry = pd.Timestamp("2026-12-24")
    r, F0 = 0.04, 50.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    true = np.array([0.004, 0.08, -0.6, 0.02, 0.08])     # a, b, rho, m, sigma (total variance units)
    calls, puts = _chain(F0, D, T, lambda k: np.sqrt(events.svi_raw(k, true)[0]), np.arange(20, 90.1, 1.0))
    e = chains.build_expiry("TEST", expiry, asof, F0 * D, r, calls, puts)
    mk = events.market_side(e, calls, puts)
    rn_true = events.rn_from_svi(e.F, e.D, true, math.sqrt(events.svi_raw(np.array([0.0]), true)[0][0]))
    pub = [q for q in events.QS if mk["q"][q] is not None]          # quantiles inside the quoted strikes
    assert {0.25, 0.5, 0.75} <= set(pub), mk["q"]
    err = max(abs(mk["q"][q] - rn_true["q"][q]) for q in pub)
    # closed-form digital vs finite difference of the put on the true smile
    K = 47.0
    h = 1e-3

    def put(x):
        return float(chains.b76_price(F0, x, D, math.sqrt(events.svi_raw(np.array([math.log(x / F0)]), true)[0][0]), False))
    fd = (put(K + h) - put(K - h)) / (2 * h * D)
    cf = rn_true["cdf_R"](K / (F0 * D) - 1)
    out = {"max_q_err_vs_true": round(err, 5), "digital_fd": round(fd, 5), "digital_closed_form": round(cf, 5),
           "svi_fit": [round(x, 4) for x in mk["svi"]["params"]], "flags": mk["flags"]}
    assert err < 0.005, out
    assert abs(fd - cf) < 0.003, out
    if mk["q"][0.05] is not None and mk["q"][0.95] is not None:
        assert mk["q"][0.05] < -abs(mk["q"][0.95]) * 0.8, out      # negative skew survives the fit
    assert mk["valid"], out
    return out


def _published_inside_quotes(mk):
    sv = mk["svi"]
    for q, v in mk["q"].items():
        if v is not None:
            assert sv["R_lo"] - 1e-9 <= v <= sv["R_hi"] + 1e-9, (q, v, sv["R_lo"], sv["R_hi"])
        else:
            assert q in mk["q_out"], (q, mk["q_out"])


def test_near_lee_bound():
    # (a) the cap: total variance that wants a wing slope of ~3 (beyond Lee's 2) on a narrow strike range
    k = np.linspace(-0.35, 0.30, 30)
    p_hi = np.array([0.02, 1.6, -0.9, 0.0, 0.08])
    w = events.svi_raw(k, p_hi)[0]
    p, info = events.svi_fit(k, w, np.full_like(w, 0.002))
    assert info["wing_slope_max"] <= events.LEE_CAP + 0.01, info
    # (b) a short-dated smile at the bound (true slope 1.98, g < 0 inside the quotes: the old fits' failure, mass at
    # S -> 0): the density gate blanks it, nothing outside the quotes is published
    asof, expiry, r, F0 = pd.Timestamp("2026-12-10 16:00"), pd.Timestamp("2027-01-15"), 0.04, 100.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    bad = np.array([0.002, 1.2, -0.65, 0.0, 0.05])
    calls, puts = _chain(F0, D, T, lambda x: np.sqrt(events.svi_raw(x, bad)[0]), np.arange(30, 200.1, 2.5))
    e = chains.build_expiry("TEST", expiry, asof, F0 * D, r, calls, puts)
    mk = events.market_side(e, calls, puts)
    rn_bad = events.rn_from_svi(e.F, e.D, bad, math.sqrt(e.atm_w))
    out = {"cap_fit_slope": round(info["wing_slope_max"], 4), "bad_true_tail_left": round(rn_bad["tail_left"], 3),
           "bad_fit_slope": round(mk["svi"]["wing_slope_max"], 3), "bad_neg_in": round(mk["svi"]["neg_in"], 4),
           "bad_valid": mk["valid"], "bad_flags": mk["flags"]}
    assert rn_bad["tail_left"] > 0.05, out                         # the true smile puts > 5% below the grid
    assert mk["svi"]["wing_slope_max"] <= events.LEE_CAP + 0.01, out
    assert not mk["valid"] and "rn_neg_density" in mk["flags"], out
    _published_inside_quotes(mk)
    # (c) a steep but arbitrage-free long-dated smile (slope 1.62, g >= 0 on the quotes) is still published, and its
    # quantiles inside the quotes match the true ones
    expiry2 = pd.Timestamp("2027-12-17")
    T2 = (expiry2 + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D2 = math.exp(-r * T2)
    good = np.array([0.4, 0.9, -0.8, 0.1, 0.3])
    kq = np.linspace(-0.8, 0.6, 201)
    assert events.svi_g(kq, good).min() >= 0
    calls, puts = _chain(F0, D2, T2, lambda x: np.sqrt(events.svi_raw(x, good)[0]), np.arange(45, 182.6, 2.5))
    e2 = chains.build_expiry("TEST", expiry2, asof, F0 * D2, r, calls, puts)
    mk2 = events.market_side(e2, calls, puts)
    rn_good = events.rn_from_svi(e2.F, e2.D, good, math.sqrt(e2.atm_w), krange=(float(e2.quotes["k"].min()),
                                                                                 float(e2.quotes["k"].max())))
    pub = [q for q in events.QS if mk2["q"][q] is not None and rn_good["q"][q] is not None]
    err = max(abs(mk2["q"][q] - rn_good["q"][q]) for q in pub)
    out.update(good_valid=mk2["valid"], good_fit_slope=round(mk2["svi"]["wing_slope_max"], 3),
               good_published=pub, good_max_q_err=round(err, 4))
    assert mk2["valid"] and 0.5 in pub and len(pub) >= 2, out
    assert abs(mk2["svi"]["wing_slope_max"] - 1.62) < 0.05, out    # the cap does not bend a slope below it
    assert err < 0.01, out
    _published_inside_quotes(mk2)
    return out


def test_shrinkage():
    rng = np.random.default_rng(3)
    tau2, df = 0.30, 8
    zs, true_L = {}, {}
    for i in range(160):
        n = int(rng.choice([4, 8, 16, 32]))
        L = rng.normal(0, math.sqrt(tau2))
        scale = math.sqrt(math.exp(L) * (df - 2) / df)
        zs[f"N{i}"] = scale * rng.standard_t(df, n)
        true_L[f"N{i}"] = L
    eb = events.eb_weights(zs)
    ws = {n: np.mean([eb["per"][k]["w"] for k in zs if eb["per"][k]["n"] == n]) for n in (4, 8, 16, 32)}
    out = {"tau2_hat": round(eb["tau2"], 3), "kappa_hat": round(eb["kappa"], 2), "k0": round(eb["k0"], 1),
           "w_by_n": {k: round(v, 3) for k, v in ws.items()}}
    assert 0.15 < eb["tau2"] < 0.50, out
    assert ws[4] < ws[8] < ws[16] < ws[32], out
    k0 = eb["k0"]
    assert abs(1e6 / (1e6 + k0) - 1) < 1e-3
    # shrinkage lowers the error of the name's log scale on average
    err_raw, err_eb = [], []
    Lbar = np.mean([math.log(np.mean(z * z)) for z in zs.values()])
    for k, z in zs.items():
        L = math.log(np.mean(z * z))
        w = eb["per"][k]["w"]
        err_raw.append((L - true_L[k]) ** 2)
        err_eb.append((w * L + (1 - w) * Lbar - true_L[k]) ** 2)
    out["mse_raw"], out["mse_eb"] = round(float(np.mean(err_raw)), 4), round(float(np.mean(err_eb)), 4)
    assert out["mse_eb"] < out["mse_raw"], out
    # identical names: the DL between-name variance should be near zero. It is biased upward for small n (the delta-
    # method variance (kappa-1)/n understates Var log mean z^2, and the name-normalized kurtosis is biased low), one
    # reason the in-sample DL weight is too large and the live weight uses the walk-forward k0 instead.
    same = {f"S{i}": rng.standard_normal(10) for i in range(150)}
    eb0 = events.eb_weights(same)
    w0 = np.mean([v["w"] for v in eb0["per"].values()])
    out["tau2_identical_names"] = round(float(eb0["tau2"]), 3)
    out["w_dl_identical_names"] = round(float(w0), 3)
    assert eb0["tau2"] < 0.10, out
    # live weights w = n/(n + k0)
    assert events.live_weight(0) == 0.0 and events.live_weight(1) == 0.0
    assert abs(events.live_weight(20, 60) - 0.25) < 1e-12 and abs(events.live_weight(60, 60) - 0.5) < 1e-12
    ws_live = [events.live_weight(n) for n in (2, 5, 10, 20, 40, 80)]
    assert all(a < b for a, b in zip(ws_live, ws_live[1:])) and ws_live[-1] < 1
    out["w_live_by_n"] = {n: round(events.live_weight(n), 3) for n in (5, 10, 20, 40)}
    return out


def test_beta_binomial():
    assert abs(events.bb_posterior(7, 10, 1, 1) - 8 / 12) < 1e-12
    assert abs(events.bb_posterior(0, 0, 3, 1) - 0.75) < 1e-12
    rng = np.random.default_rng(11)
    p = rng.beta(8, 2, 400)
    n = rng.integers(8, 24, 400)
    k = rng.binomial(n, p)
    a, b = events.bb_fit(k, n)
    out = {"alpha": round(a, 2), "beta": round(b, 2), "mean": round(a / (a + b), 4), "strength": round(a + b, 1)}
    assert abs(a / (a + b) - 0.8) < 0.03, out
    assert 3 < a + b < 40, out
    # posterior mean = weighted mix of the name's frequency and the prior mean, weight n/(n + a + b)
    w = 20 / (20 + a + b)
    assert abs(events.bb_posterior(15, 20, a, b) - (w * 15 / 20 + (1 - w) * a / (a + b))) < 1e-12
    return out


def test_predictives():
    rng = np.random.default_rng(5)
    hits = 0
    for _ in range(3000):
        x = rng.normal(0.1, 0.13, 10)
        t = events.t_predictive(x)
        y = rng.normal(0.1, 0.13)
        hits += t.ppf(0.05) <= y <= t.ppf(0.95)
    cov = hits / 3000
    tp = events.TwoPart(np.array([0.014, 0.03, 0.07, 0.10, 0.03, 0.02, 0.001, 0.02, 0.06, 0.06, 0.09, 0.28, 0.24, 0.08]),
                        -0.024)
    grid = np.linspace(-0.05, 0.5, 2001)
    c = tp.cdf(grid)
    kde = events.KDE(rng.standard_t(6, 200))
    smp = kde.sample(rng, 200000)
    out = {"t_cov90": round(cov, 4), "two_part_p": round(tp.p, 4), "cdf_at_0": round(float(tp.cdf(0.0)[0]), 4),
           "kde_var_ratio": round(float(smp.var() / (kde.centres.var() + kde.bw ** 2)), 4)}
    assert abs(cov - 0.90) < 0.02, out
    assert abs(tp.p - 15 / 16) < 1e-12, out
    assert np.all(np.diff(c) >= -1e-12) and c[0] == 0.0 and c[-1] > 0.999, out
    assert abs(float(tp.cdf(-1e-9)[0]) - float(tp.cdf(0.0)[0])) < 1e-6, out
    assert abs(out["kde_var_ratio"] - 1) < 0.02, out
    return out


def test_window():
    """Non-event compensator: E exp(x_non - comp) = 1; 'comp' keeps the event-day draw unshifted; the GJR path
    starts at sd63 and reverts toward sd252."""
    rng = np.random.default_rng(9)
    e = rng.standard_t(5, 50000) * math.sqrt(3 / 5) * 1.05
    e = np.clip(e - e.mean(), -15, 15)
    sig = events.nonevent_scale_path(0.045, 0.030, 0.985, 40)
    pool = events.KDE(rng.standard_t(4, 3000) * 0.7)
    zp = events.ZPred(None, pool, 0.0)
    x_ev, x_non, comp = events.window_draws(rng, zp, 0.05, sig, e, 400000)
    m_non = float(np.mean(np.exp(x_non - comp)))
    x = events.window_logret("comp", x_ev, x_non, comp, 41, 0.09)
    xn = events.window_logret("norm", x_ev, x_non, comp, 41, 0.09)
    out = {"E_exp_noncomp": round(m_non, 4), "sig0": round(float(sig[0]), 4), "sig_last": round(float(sig[-1]), 4),
           "mean_G_norm": round(float(np.mean(np.exp(xn))), 4), "target": round(math.exp(0.09 * 41 / 252), 4),
           "median_shift_norm_minus_comp": round(float(np.median(xn) - np.median(x)), 4)}
    assert abs(m_non - 1) < 0.004, out
    assert abs(sig[0] - 0.045) < 1e-12 and 0.030 < sig[-1] < 0.045, out
    assert abs(out["mean_G_norm"] - out["target"]) < 1e-9 + 1e-6, out
    assert np.allclose(x - (x_non - comp) - 0.09 * 40 / 252, x_ev), out
    return out


def test_guide_inflation():
    gi = events.guide_inflation()
    out = {m: {"infl": v["infl"], "n": v["n_realtime"], "cov90": [v["cov90_unwidened"], v["cov90_widened"]]}
           for m, v in gi.items()}
    for m, v in gi.items():
        assert v["infl"] >= 1.0, out
        assert v["cov90_widened"] >= events.GUIDE_COV_TARGET or v["infl"] == events.GUIDE_INFL_GRID[-1], out
        assert v["cov90_widened"] >= v["cov90_unwidened"], out
        # the pick is the smallest grid value that reaches the target
        below = [c for c in events.GUIDE_INFL_GRID if c < v["infl"]]
        assert all(v["grid"][str(c)]["cov90"] < events.GUIDE_COV_TARGET for c in below), out
    x = np.array([0.05, 0.1, -0.02, 0.2, 0.07])
    t1, t2 = events.t_predictive(x), events.t_predictive(x, 1.5)
    assert abs((t2.ppf(0.95) - t2.ppf(0.05)) / (t1.ppf(0.95) - t1.ppf(0.05)) - 1.5) < 1e-9
    tp1, tp2 = events.TwoPart(x, -0.02), events.TwoPart(x, -0.02, 1.5)
    assert tp1.p == tp2.p and float(tp2.cdf(0.25)[0]) < float(tp1.cdf(0.25)[0])
    reg1 = events.ols_predictive(np.arange(6.0), np.array([0.1, 0.0, -0.1, -0.15, -0.3, -0.35]))
    reg2 = events.ols_predictive(np.arange(6.0), np.array([0.1, 0.0, -0.1, -0.15, -0.3, -0.35]), 2.0)
    assert abs(reg2["t_at"](2.5).std() / reg1["t_at"](2.5).std() - 2.0) < 1e-9
    return out


def test_market_prices_and_cache():
    assert abs(events.usable_mid(0.85, 0.88)[0] - 0.865) < 1e-12
    m, fl, _ = events.usable_mid(0.32, 0.74, 0.11, 138)
    assert m is None and fl[0].startswith("market_wide_spread"), fl
    m, fl, _ = events.usable_mid(0.0, 0.03, 0.02)
    assert m is None and fl == ["market_one_sided"], fl
    m, fl, _ = events.usable_mid(0.50, 0.55, 0.52, 100.0)
    assert m is None and fl == ["market_thin"], fl
    assert events.usable_mid(None, 0.5)[0] is None
    assert abs(events.usable_mid("0.4", "0.45", liquidity="900")[0] - 0.425) < 1e-12
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "c"
        tb = pd.Timestamp("2026-12-10")
        c = events.Cache(base, False, t_b=tb)
        assert c.get("a.json", lambda: {"v": 1})["data"] == {"v": 1}
        assert events.Cache(base, False, t_b=tb).get("a.json", lambda: {"v": 2})["data"] == {"v": 1}   # fresh: reused
        j = json.load(open(base / "a.json"))
        j["fetched_utc"] = f"{pd.Timestamp.now(tz='UTC') - pd.Timedelta(hours=events.CACHE_MAX_AGE_H + 1):%Y-%m-%dT%H:%M:%SZ}"
        json.dump(j, open(base / "a.json", "w"))
        c2 = events.Cache(base, False, t_b=tb)
        assert c2.get("a.json", lambda: {"v": 3})["data"] == {"v": 3} and c2.expired == ["a.json"]   # too old
        c3 = events.Cache(base, False, t_b=pd.Timestamp("2026-12-11"))                            # other base session
        assert c3.refresh and c3.base_session_changed
        assert c3.get("a.json", lambda: {"v": 4})["data"] == {"v": 4}
        assert c3.fresh(f"{events.ny_now():%Y-%m-%d %H:%M:%S}", events.NY)
        assert not c3.fresh(f"{events.ny_now() - pd.Timedelta(hours=9):%Y-%m-%d %H:%M:%S}", events.NY)
    return {"ok": True}


def test_session_frame_and_stale():
    night = pd.Timestamp("2026-12-11 00:10")
    a = events.session_frame(pd.Timestamp("2026-12-11"), "am", now=night)
    b = events.session_frame(pd.Timestamp("2026-12-10"), "am", now=night)
    c = events.session_frame(pd.Timestamp("2026-12-11"), "am", now=pd.Timestamp("2026-12-11 17:00"))
    d = events.session_frame(pd.Timestamp("2026-12-11"), "pm", now=pd.Timestamp("2026-12-11 14:50"))
    out = {k: (f"{v['t_b']:%Y-%m-%d}", v["origin_convention"]) for k, v in zip("abcd", (a, b, c, d))}
    assert out["a"] == ("2026-12-10", "origin_is_run_day"), out
    assert out["b"] == ("2026-12-10", "origin_is_base_session"), out
    assert out["c"] == ("2026-12-11", "origin_is_base_session"), out
    assert out["d"] == ("2026-12-11", "pm_origin_is_today"), out
    assert a["fut"][0] == pd.Timestamp("2026-12-11") and a["win_end"] == a["fut"][events.WINDOW]
    try:
        events.session_frame(pd.Timestamp("2026-12-12"), "am", now=night)
        raise AssertionError("a Saturday origin must stop")
    except SystemExit:
        pass
    try:                                     # pm without live.py's intraday-filled origin file stops
        events.load_bars(pd.Timestamp("2030-01-02"), "pm")
        raise AssertionError("pm without the origin file must stop")
    except SystemExit:
        pass
    lv = {"A": pd.Timestamp("2026-12-10"), "B": pd.Timestamp("2026-12-09"), "C": None}
    st = events.stale_names(lv, ["A", "B", "C", "D"], pd.Timestamp("2026-12-10"))
    assert st == {"B": "2026-12-09", "C": "none", "D": "none"}, st
    assert events.last_close_counts(lv, ["A", "B", "C"]) == {"2026-12-09": 1, "2026-12-10": 1, "none": 1}
    out["stale"] = st
    return out


def _sf():
    return events.session_frame(pd.Timestamp("2026-12-11"), "am", now=pd.Timestamp("2026-12-11 00:10"))


def test_build_events():
    sf = _sf()
    cal = pd.DataFrame([
        {"name": "AAA", "report_date": pd.Timestamp("2026-12-17"), "timing": "pm", "source": "t", "flags": ""},
        {"name": "BBB", "report_date": pd.Timestamp("2026-12-09"), "timing": "am", "source": "t", "flags": ""},
        {"name": "CCC", "report_date": pd.Timestamp("2027-06-01"), "timing": "am", "source": "t", "flags": ""},
        {"name": "DDD", "report_date": pd.Timestamp("2027-01-20"), "timing": None, "source": "t",
         "flags": "date_estimated"},
        {"name": "TGTX", "report_date": pd.Timestamp("2027-02-25"), "timing": "am", "source": "t", "flags": ""},
        {"name": "EEE", "report_date": pd.NaT, "timing": "am", "source": "t", "flags": ""}])
    ev = events.build_events(sf, ["AAA", "BBB", "CCC", "DDD", "TGTX", "EEE"], cal)
    keys = [e["key"] for e in ev]
    assert keys == ["AAA:2026-12-17", "TGTX:2027-01-12", "DDD:2027-01-20"], keys
    a, t, d = ev
    assert a["react"] == pd.Timestamp("2026-12-18") and a["kind"] == "earnings"
    assert t["kind"] == "prelim" and t["react"] == pd.Timestamp("2027-01-13")
    assert d["react"] == pd.Timestamp("2027-01-28"), d                # likely date +7d, untimed -> after the close
    assert "w_uses_likely_date+7d" in d["flags"] and "timing_unknown" in d["flags"], d
    return {"keys": keys, "DDD_react": f"{d['react']:%Y-%m-%d}"}


def test_released_reports_and_spot_gate():
    """A9: a report dated an am run's base session is already out (not an open event), a pm run's after-close report
    on its own day is still ahead; TGTX's prelim follows the same rule; the market side is withheld when the parity
    spot is more than 3% from the base close."""
    cal = pd.DataFrame([
        {"name": "ORCL", "report_date": pd.Timestamp("2026-12-14"), "timing": "pm", "source": "t", "flags": ""},
        {"name": "UNT", "report_date": pd.Timestamp("2026-12-14"), "timing": None, "source": "t", "flags": ""},
        {"name": "AMR", "report_date": pd.Timestamp("2026-12-14"), "timing": "am", "source": "t", "flags": ""},
        {"name": "NXT", "report_date": pd.Timestamp("2026-12-15"), "timing": "am", "source": "t", "flags": ""}])
    am = events.session_frame(pd.Timestamp("2026-12-14"), "am", now=pd.Timestamp("2026-12-15 06:35"))
    assert am["origin_convention"] == "origin_is_base_session" and am["t_b"] == pd.Timestamp("2026-12-14")
    assert events.first_open_day(am) == pd.Timestamp("2026-12-15")
    k_am = [e["key"] for e in events.build_events(am, list(cal["name"]), cal) if e["name"] != "TGTX"]
    assert k_am == [], k_am     # NXT: pre-market on the first open day, logged by the 12-14 pm run (A9 round 2)
    c2 = pd.DataFrame([
        {"name": "NXP", "report_date": pd.Timestamp("2026-12-15"), "timing": "pm", "source": "t", "flags": ""},
        {"name": "NXU", "report_date": pd.Timestamp("2026-12-15"), "timing": None, "source": "t", "flags": ""}])
    assert [e["key"] for e in events.build_events(am, list(c2["name"]), c2) if e["name"] != "TGTX"] == [
        "NXP:2026-12-15", "NXU:2026-12-15"]
    # an estimated date floored onto the Saturday after a Friday t_b stays in the Monday am run
    fri = events.session_frame(pd.Timestamp("2026-12-18"), "am", now=pd.Timestamp("2026-12-21 06:35"))
    c3 = pd.DataFrame([
        {"name": "EST", "report_date": pd.Timestamp("2026-12-19"), "timing": None, "source": "t",
         "flags": "date_estimated"},
        {"name": "SAT", "report_date": pd.Timestamp("2026-12-19"), "timing": None, "source": "t", "flags": ""}])
    ev3 = [e for e in events.build_events(fri, list(c3["name"]), c3) if e["name"] != "TGTX"]
    assert [e["key"] for e in ev3] == ["EST:2026-12-19"] and "w_uses_likely_date+7d" in ev3[0]["flags"], ev3
    rd = events.session_frame(pd.Timestamp("2026-12-15"), "am", now=pd.Timestamp("2026-12-14 23:00"))
    assert rd["origin_convention"] == "origin_is_run_day" and rd["t_b"] == pd.Timestamp("2026-12-14")
    assert [e["key"] for e in events.build_events(rd, list(cal["name"]), cal) if e["name"] != "TGTX"] == ["NXT:2026-12-15"]
    pm = events.session_frame(pd.Timestamp("2026-12-14"), "pm", now=pd.Timestamp("2026-12-14 14:53"))
    ev_pm = [e for e in events.build_events(pm, list(cal["name"]), cal) if e["name"] != "TGTX"]
    k_pm = [e["key"] for e in ev_pm]
    assert k_pm == ["ORCL:2026-12-14", "UNT:2026-12-14", "NXT:2026-12-15"], k_pm   # AMR reacted on 12-14 itself
    assert ev_pm[0]["react"] == pd.Timestamp("2026-12-15")
    # TGTX's prelim (2027-01-12 after the close): in the am run of t_b 2027-01-11, not in the am run of t_b 01-12
    empty = cal.iloc[:0]
    a1 = events.session_frame(pd.Timestamp("2027-01-11"), "am", now=pd.Timestamp("2027-01-12 06:35"))
    a2 = events.session_frame(pd.Timestamp("2027-01-12"), "am", now=pd.Timestamp("2027-01-13 06:35"))
    p2 = events.session_frame(pd.Timestamp("2027-01-12"), "pm", now=pd.Timestamp("2027-01-12 14:53"))
    assert [e["key"] for e in events.build_events(a1, [], empty)] == ["TGTX:2027-01-12"]
    assert [e["key"] for e in events.build_events(a2, [], empty)] == []
    assert [e["key"] for e in events.build_events(p2, [], empty)] == ["TGTX:2027-01-12"]
    # the spot gate: a chain whose parity spot is 5% below the base close (stale quotes) publishes nothing
    asof, expiry, r, F0 = pd.Timestamp("2026-12-10 16:00"), pd.Timestamp("2027-02-19"), 0.04, 100.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    K = np.arange(50, 160.1, 2.5)
    c, p = _chain(F0, D, T, lambda k: np.full_like(k, 0.5 * math.sqrt(T)), K)
    e = chains.build_expiry("STAL", expiry, asof, F0 * D, r, c, p)
    ok = events.market_side(e, c, p, close=F0 * D * 1.02)
    assert ok["valid"] and np.isfinite(ok["straddle"]), ok["flags"]
    bad = events.market_side(e, c, p, close=F0 * D * 1.05)
    assert not bad["valid"] and bad["E_absR"] is None and not np.isfinite(bad["straddle"]), bad["flags"]
    assert any(f.startswith("spot_mismatch:-0.04") for f in bad["flags"]), bad["flags"]
    return {"am": k_am, "pm": k_pm, "spot_flags": [f for f in bad["flags"] if f.startswith("spot")]}


def _row_ctx():
    sf = _sf()
    rng = np.random.default_rng(1)
    ctx = {"origin": sf["origin"], "t_b": sf["t_b"], "fut": sf["fut"], "win_end": sf["win_end"],
           "asof": "2026-12-11 00:10", "stats": {"move_events": 0}}
    # EPS history: ORCL-like 20 reports with 16 beats and one +51% one-off; MU 20 reports with 17 beats
    rows = []
    s_orcl = [0.09, -0.04, 0.12, -0.04, 0.03, 0.02, 0.06, 0.03, 0.02, 0.02, 0.07, 0.05, -0.01, -0.01, 0.04, 0.09, 0.51,
              0.15, 0.12, 0.15]
    s_mu = [0.02, 0.09, 0.06, 0.12, -0.6, -1.2, 0.09, 0.09, -0.04, 2.0, 0.22, 0.04, 0.02, 0.1, 0.19, 0.09, 0.25, 0.42,
            0.24, 0.06]
    dts = pd.date_range("2021-12-01", periods=20, freq="91D")
    for nm, ss in (("ORCL", s_orcl), ("MU", s_mu)):
        for d_, s_ in zip(dts, ss):
            rows.append({"ticker": nm, "report_date": d_, "est": 1.0, "act": 1.0 + s_, "beat": int(s_ > 0), "s": s_})
    ctx["eps"] = pd.DataFrame(rows)
    ctx["bb"] = (3.46, 0.72)
    ctx["s_pool_kde"] = events.KDE(np.clip(rng.standard_t(3, 3000) * 0.08 + 0.04, -2, 2))
    ctx["poly"] = {"ORCL": {"line": 1.93, "end": "2026-12-15T00:00:00Z", "bid": 0.32, "ask": 0.74, "last": 0.11,
                            "event_id": "e1", "liquidity": 138.0},
                   "MU": {"line": 39.37, "end": "2026-12-18T00:00:00Z", "bid": 0.85, "ask": 0.88, "last": 0.9,
                          "event_id": "e2", "liquidity": 5000.0}}
    ctx["cons"] = {"ORCL": {"eps": {"0q": {"avg": 1.889}}, "rev": {"0q": {"avg": 21.33e9}}}, "MU": {}}
    ctx["rh_est"] = {"ORCL": 1.82, "MU": 38.2}
    ctx["whisper"] = {}
    ctx["rev_prior"] = (7.7, 2.3)
    ctx["kalshi"] = {"ORCL": {"markets": [
        {"ticker": "K1", "strike": 21.34e9, "bid": 0.34, "ask": 0.35, "last": 0.35, "expected": "2026-12-15T00:00:00Z"},
        {"ticker": "K2", "strike": 22.0e9, "bid": 0.0, "ask": 0.03, "last": 0.02, "expected": "2026-12-15T00:00:00Z"}]}}
    ctx["guide_infl"] = events.guide_inflation()
    return ctx


def _check_horizons(ctx, rows):
    """horizon_sessions = sessions to exit_day; published probabilities inside P_CLIP; every row meant to be scored
    (a model value and no no_score flag) has an exit_day and a resolution clause; no_score rows say why."""
    for r in rows:
        if r["exit_day"]:
            assert r["horizon_sessions"] == events.sessions_to(ctx, r["exit_day"]), r
        p = r["model"]
        fl = r["flags"].split(";")
        if r["unit"] == "prob" and p is not None:
            assert events.P_CLIP[0] <= p <= events.P_CLIP[1], r
        if events.NO_SCORE in fl:
            assert any(f.startswith("no_score_reason=") for f in fl) and "NOT SCORED" in r["note"], r
        else:
            assert p is not None and r["exit_day"] and "resolves: " in r["note"], r


def test_rows():
    ctx = _row_ctx()
    ev_o = {"name": "ORCL", "key": "ORCL:2026-12-14", "flags": "", "report": pd.Timestamp("2026-12-14"),
            "react": pd.Timestamp("2026-12-15"), "kind": "earnings"}
    ev_m = {"name": "MU", "key": "MU:2026-12-17", "flags": "", "report": pd.Timestamp("2026-12-17"),
            "react": pd.Timestamp("2026-12-18"), "kind": "earnings"}
    ev_t = {"name": "TGTX", "key": "TGTX:2027-01-12", "flags": "date_estimated", "report": pd.Timestamp("2027-01-12"),
            "react": pd.Timestamp("2027-01-13"), "kind": "prelim"}
    out_rows = []
    events.beat_rows(ctx, ev_o, out_rows)
    events.beat_rows(ctx, ev_m, out_rows)
    mu = events.mu_rows(ctx, ev_m, out_rows)
    tg = events.tgtx_rows(ctx, ev_t, out_rows)
    events.regulatory_rows(ctx, out_rows)
    _check_horizons(ctx, out_rows)
    R = {(r["key"], r["event"]): r for r in out_rows}
    o = R[("ORCL:2026-12-14", "eps_gt_1.93")]
    assert o["market"] is None and "market_wide_spread:0.42" in o["flags"], o
    assert "consensus_rh" in o["flags"] and "consensus_provider_gap:+0.038" in o["flags"], o
    assert "clipped at Tukey" in o["note"], o
    k1, k2 = R[("ORCL:2026-12-14", "rev_gt_21.34B")], R[("ORCL:2026-12-14", "rev_gt_22.00B")]
    assert k1["market"] == 0.345 and "low_confidence" in k1["flags"], k1
    assert k2["market"] is None and "market_one_sided" in k2["flags"], k2
    assert R[("ORCL:2026-12-14", "eps_beat_consensus")]["horizon_sessions"] == 2      # Dec 11, Dec 14
    m = {e: R[("MU:2026-12-17", e)] for e in ("dec18_buy_rule", "fq2_no_kill", "fq2_rev_guide_mid_gt_61.5B",
                                              "fq2_gm_guide_mid_ge_86.25", "fq1_eps_gt_39.37", "fq1_eps_gt_rh_est_38.2")}
    assert m["dec18_buy_rule"]["model"] is None and "whisper_unavailable" in m["dec18_buy_rule"]["flags"]
    assert "owner_kill_test" in m["fq2_no_kill"]["flags"] and "NOT the Dec-18 buy rule" in m["fq2_no_kill"]["note"]
    assert "owner_buy_rule_leg" in m["fq2_rev_guide_mid_gt_61.5B"]["flags"]
    assert "owner_buy_rule_leg" not in m["fq2_gm_guide_mid_ge_86.25"]["flags"]
    assert m["fq1_eps_gt_39.37"]["market"] == 0.865
    assert "secondary_cross_check" in m["fq1_eps_gt_rh_est_38.2"]["flags"]
    assert m["fq2_no_kill"]["model"] <= min(m["fq2_rev_guide_mid_gt_61.5B"]["model"], m["fq2_gm_guide_mid_ge_86.25"]["model"])
    assert m["dec18_buy_rule"]["horizon_sessions"] == 5                                # Dec 11..17
    t = {e: R[("TGTX:2027-01-12", e)] for e in ("jan_trigger", "q4_us_briumvi_gt_265M", "topline_by_prelim")}
    assert t["jan_trigger"]["model"] is None and "readout_leg_na" in t["jan_trigger"]["flags"]
    assert "ties = No" in t["q4_us_briumvi_gt_265M"]["note"]
    assert abs(t["topline_by_prelim"]["model"] - 28 / 106) < 1e-9
    fda = R[("TGTX:fda", "fda_action_dated_in_window")]
    assert "2027-07-10" in fda["note"] and fda["model"] is None
    # with a published whisper the buy rule is the product of its legs, flagged
    ctx["whisper"] = {"MU": {"status": "ok", "whisper": 39.0, "url": "u"}}
    rows2 = []
    events.beat_rows(ctx, ev_m, rows2)
    mu2 = events.mu_rows(ctx, ev_m, rows2)
    b2 = {r["event"]: r for r in rows2}["dec18_buy_rule"]
    assert "assumes_independence" in b2["flags"] and abs(b2["model"] - mu2["p_rev"] * ev_m["p_whisper"]) < 1e-12
    return {"mu": {k: round(mu[k], 4) for k in ("p_rev", "p_gm", "p_both", "p_c1", "p_g1")},
            "orcl_eps_gt_1.93": round(o["model"], 4), "tgtx_p": round(tg["p"], 4), "dec18_with_whisper": round(b2["model"], 4)}


def test_move_rows_gates():
    """move_rows on a synthetic name: a valid smile publishes what lies inside the quotes; an invalid density
    publishes no market quantile or E|R| (the straddle stays); stale bars blank the model; long windows and TGTX's
    readout are flagged."""
    ctx = _row_ctx()
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2025-01-01", "2026-12-10")
    names = ["AAA", "TGTX"]
    sd = pd.DataFrame(0.03, index=days, columns=names)
    ctx.update(std={"sd": sd, "sdl": sd * 0.9}, zown={"AAA": rng.standard_t(4, 30)}, beta=0.28, phi=0.98,
               live_w={"AAA": {"n": 30, "w": 30 / 90, "ess": 90.0, "w_dl": 0.5}}, e_per={},
               e_pool=np.clip(rng.standard_t(5, 4000) * math.sqrt(3 / 5), -8, 8), r_f=0.04,
               close={"AAA": 100.0, "TGTX": 100.0}, stale={}, eb={"tau2": 0.2, "kappa": 3.0}, n_pool=4000)
    zpool = events.KDE(rng.standard_t(4, 3000) * 0.8)
    ctx.update(zpool=zpool, zpool_grid=zpool.cdf(events.ZPred.GRID))
    asof, expiry, r, F0 = pd.Timestamp("2026-12-10 16:00"), pd.Timestamp("2026-12-24"), 0.04, 100.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    true = np.array([0.004, 0.08, -0.6, 0.02, 0.08])
    calls, puts = _chain(F0, D, T, lambda k: np.sqrt(events.svi_raw(k, true)[0]), np.arange(75, 125.1, 2.5))
    e = chains.build_expiry("AAA", expiry, asof, F0 * D, r, calls, puts)
    mk = events.market_side(e, calls, puts)
    chain = {"expiry": expiry, "source": "test", "underlying": {}, "fetched": "2026-12-10 16:00:00"}

    def ev_(nm, react, exp, mkt):
        return {"name": nm, "key": f"{nm}:{react:%Y-%m-%d}", "flags": "", "report": react, "react": react, "timing": "am",
                "source": "t", "chain": dict(chain, expiry=exp), "mkt": mkt}
    rows = []
    events.move_rows(ctx, ev_("AAA", pd.Timestamp("2026-12-17"), expiry, mk), rows)
    bad = dict(mk, valid=False, flags=mk["flags"] + ["rn_neg_density"])
    bad["svi"] = dict(mk["svi"], neg_in=0.02)
    events.move_rows(ctx, ev_("AAA", pd.Timestamp("2026-12-16"), expiry, bad), rows)
    ctx["stale"] = {"AAA": "2026-12-09"}
    events.move_rows(ctx, ev_("AAA", pd.Timestamp("2026-12-15"), expiry, mk), rows)
    ctx["stale"] = {}
    events.move_rows(ctx, ev_("AAA", pd.Timestamp("2027-02-25"), pd.Timestamp("2027-05-21"), None), rows)
    events.move_rows(ctx, ev_("TGTX", pd.Timestamp("2027-01-13"), pd.Timestamp("2027-01-15"), None), rows)
    sm = dict(mk, valid=False, flags=mk["flags"] + ["spot_mismatch:+0.050"])
    events.move_rows(ctx, ev_("AAA", pd.Timestamp("2026-12-14"), expiry, sm), rows)
    _check_horizons(ctx, rows)
    R = {(x["key"], x["event"]): x for x in rows}
    assert "market blank: parity spot more than 3% from the base close (spot_mismatch)" in R[("AAA:2026-12-14", "R_q50")]["note"]
    ok = [R[("AAA:2026-12-17", f"R_q{int(q * 100):02d}")] for q in events.QS]
    for q, x in zip(events.QS, ok):
        assert (x["market"] is None) == (mk["q"][q] is None), x
        assert x["model"] is not None and x["exit_day"] == "2026-12-24"
    assert R[("AAA:2026-12-17", "E_absR")]["market"] is not None
    assert R[("AAA:2026-12-17", "E_abs_event_day")]["exit_day"] == "2026-12-17"
    assert all(R[("AAA:2026-12-16", f"R_q{int(q * 100):02d}")]["market"] is None for q in events.QS)
    assert R[("AAA:2026-12-16", "E_absR")]["market"] is None
    assert R[("AAA:2026-12-16", "straddle_move")]["market"] is not None              # the straddle is a quote, kept
    assert "negative RN mass" in R[("AAA:2026-12-16", "R_q50")]["note"]
    st = R[("AAA:2026-12-15", "R_q50")]
    assert st["model"] is None and "stale_bars:2026-12-09" in st["flags"] and st["market"] is not None, st
    lw = R[("AAA:2027-02-25", "R_q50")]
    assert "beyond_validated_horizon:nW=" in lw["flags"] and lw["horizon_sessions"] > events.VALIDATED_NW_MAX, lw
    tg = R[("TGTX:2027-01-13", "R_q50")]
    assert "readout_not_modelled" in tg["flags"] and "topline NOT in the model" in tg["note"], tg
    # A10 (EV-1): four never-scored decomposition rows per move event (none when the model is blank on stale bars)
    ns = lambda x: dict(f.split("=", 1) for f in x["flags"].split(";") if f.startswith("no_score_reason=")).get(  # noqa: E731
        "no_score_reason", "")
    dec = ("E_absR_nonevent_part", "event_share_of_logvar", "nonevent_vol_ann", "event_sd_log")
    for evn in dec:
        x = R[("AAA:2026-12-17", evn)]
        assert ns(x) == "decomposition" and x["model"] is not None and x["market"] is None, x
        assert ("AAA:2026-12-15", evn) not in R
    # ... and their market cells: the wide file's pre-event IV, skipped for a name whose exits market is withheld
    # under the pre-registered gate (q_suppressed), so its cells are blank with method 'none'
    wide = pd.DataFrame([{"name": "AAA", "flags": "date_estimated;q_suppressed:iv_rmse", "iv_h": 0.55, "iv_last": 0.5,
                          "iv_front": 0.6, "b0_sigma": 0.5, "b0_post_event": False},
                         {"name": "BBB", "flags": "date_estimated", "iv_h": np.nan, "iv_last": 0.5, "iv_front": 0.6,
                          "b0_sigma": 0.4, "b0_post_event": False},
                         {"name": "CCC", "flags": np.nan, "iv_h": np.nan, "iv_last": np.nan, "iv_front": np.nan,
                          "b0_sigma": 0.4, "b0_post_event": True}])
    iv = events.pre_event_iv(wide)
    assert iv == {"BBB": (0.5, "iv_last")}, iv
    iv_ok = events.pre_event_iv(wide.assign(flags="date_estimated"))
    assert iv_ok == {"AAA": (0.55, "iv_h"), "BBB": (0.5, "iv_last")}, iv_ok
    dec_mk = {}
    for lab, ivp in (("suppressed", iv), ("not_suppressed", iv_ok)):
        rows_d = []
        events.move_rows(dict(ctx, iv_pre=ivp), ev_("AAA", pd.Timestamp("2026-12-17"), expiry, mk), rows_d)
        D_ = {x["event"]: x for x in rows_d}
        dec_mk[lab] = {e_: (D_[e_]["market"], D_[e_]["market_method"]) for e_ in ("nonevent_vol_ann", "event_sd_log")}
    assert dec_mk["suppressed"] == {"nonevent_vol_ann": (None, "none"), "event_sd_log": (None, "none")}, dec_mk
    assert dec_mk["not_suppressed"]["nonevent_vol_ann"] == (0.55, "exits_wide:iv_h"), dec_mk
    st_ = R[("AAA:2026-12-17", "straddle_move")]["market"]
    v_ = (st_ * math.sqrt(math.pi / 2)) ** 2 - 0.55 ** 2 * (R[("AAA:2026-12-17", "R_q50")]["horizon_sessions"] - 1) / 252
    assert (dec_mk["not_suppressed"]["event_sd_log"][0] is None) == (v_ <= 0), (dec_mk, v_)
    return {"n_rows": len(rows), "long_window_nW": lw["horizon_sessions"], "valid_published": [
        q for q in events.QS if mk["q"][q] is not None], "decomposition_market": dec_mk}


def _gutted_chain(F, D, T, sig, strikes, keep):
    """A synthetic chain as Yahoo serves it overnight: every listed strike, but bid/ask zeroed except where keep(K,
    is_call) is True (a few stale far-OTM quotes)."""
    calls, puts = _chain(F, D, T, lambda k: np.full_like(k, sig * math.sqrt(T)), strikes)
    out = []
    for df, is_call in ((calls, True), (puts, False)):
        df = df.copy()
        z = ~np.array([keep(k, is_call) for k in df["strike"]])
        df.loc[z, ["bid", "ask"]] = 0.0
        out.append(df)
    return out


def test_market_gate_gutted():
    """E3-1: chains blanked overnight or one-sided publish no market number; the straddle needs a near strike;
    returns are measured from the base close (an exact change of basis)."""
    asof, expiry, r, F0 = pd.Timestamp("2026-12-11 00:55"), pd.Timestamp("2027-02-19"), 0.04, 1080.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    K = np.arange(500, 2450.1, 20.0)
    out = {}
    # (a) FIX-like: 7 stale calls at 1.5-2.25 x spot, everything else blanked
    far = set(np.round(np.linspace(1640, 2400, 7) / 20) * 20)
    c, p = _gutted_chain(F0, D, T, 0.55, K, lambda k, ic: ic and k in far)
    e = chains.build_expiry("FIXX", expiry, asof, F0 * D, r, c, p)
    if e is not None:
        mk = events.market_side(e, c, p, close=F0 * D)
        assert not mk["valid"] and mk["E_absR"] is None and not np.isfinite(mk["straddle"]), mk["flags"]
        assert any(f.startswith("chain_quotes_zeroed") for f in mk["flags"]) and "atm_outside_quotes" in mk["flags"], mk["flags"]
        assert any(f.startswith("chain_not_two_sided") for f in mk["flags"]), mk["flags"]
        out["fix_like"] = mk["flags"]
    else:
        out["fix_like"] = "build_expiry_none"
    # (b) TSEM-like: puts only below spot (bids kept on puts, calls blanked): live share ~0.5, one-sided
    c, p = _gutted_chain(F0, D, T, 0.55, K, lambda k, ic: (not ic) and k < F0)
    e = chains.build_expiry("TSEX", expiry, asof, F0 * D, r, c, p)
    mk = events.market_side(e, c, p, close=F0 * D)
    assert not mk["valid"] and mk["E_absR"] is None and not np.isfinite(mk["straddle"]), mk["flags"]
    assert any(f.startswith("chain_not_two_sided:puts") for f in mk["flags"]), mk["flags"]
    assert all(v is None or True for v in mk["q"].values())
    out["tsem_like"] = mk["flags"]
    # (c) straddle strike far: a live two-sided OTM smile whose only strikes with both sides quoted are 1000 and 1160
    # (parity forward from them), so the nearest straddle is 6.8% from S0 although strikes are listed every 20
    c, p = _gutted_chain(F0, D, T, 0.55, K, lambda k, ic: (ic and k >= F0) or ((not ic) and k < F0) or k in (1000.0, 1160.0))
    e = chains.build_expiry("MTSX", expiry, asof, F0 * D, r, c, p)
    mk = events.market_side(e, c, p, close=F0 * D)
    assert mk["valid"] and mk["E_absR"] is not None, mk["flags"]
    assert not np.isfinite(mk["straddle"]) and any(f.startswith("straddle_strike_far:-0.06") for f in mk["flags"]), mk["flags"]
    out["mtsi_like_far"] = [f for f in mk["flags"] if f.startswith("straddle")]
    # (d) a normal live chain: valid, E|R| and the straddle published
    c, p = _chain(F0, D, T, lambda k: np.full_like(k, 0.55 * math.sqrt(T)), K)
    e = chains.build_expiry("OKAY", expiry, asof, F0 * D, r, c, p)
    mk0 = events.market_side(e, c, p)
    assert mk0["valid"] and mk0["E_absR"] is not None and np.isfinite(mk0["straddle"]), mk0["flags"]
    # (e) change of basis: a close 2% above the parity spot shifts every price quantile exactly
    cb = mk0["S0"] * 1.02
    mk1 = events.market_side(e, c, p, close=cb)
    for q in events.QS:
        if mk0["q"][q] is not None:
            assert abs((1 + mk1["q"][q]) * cb - (1 + mk0["q"][q]) * mk0["S0"]) < 1e-6 * cb, q
    assert mk1["base"] == cb and abs(mk1["E_absR"] - mk0["E_absR"]) < 0.01
    out["basis_q50"] = (round(mk0["q"][0.5], 4), round(mk1["q"][0.5], 4))
    # (f) the cached overnight chains of the allparts1 run, when present (data/raw is not in git)
    d = events.EV_DIR / "2026-12-10_am" / "chains"
    real = {}
    for nm, tag in (("FIX", "20270219"), ("TSEM", "20270416"), ("MTSI", "20270219")):
        cf, pf, mf = d / f"{nm}_{tag}_C.parquet", d / f"{nm}_{tag}_P.parquet", d / f"{nm}_meta.json"
        if not (cf.exists() and pf.exists() and mf.exists()):
            continue
        meta = json.load(open(mf))
        if not str(meta.get("fetched", "")).startswith("2026-12-11 00:5"):
            continue                               # only the blanked 00:55 ET fetch is the regression case
        c, p = pd.read_parquet(cf), pd.read_parquet(pf)
        u = meta.get("underlying") or {}
        spot = float(u.get("regularMarketPrice") or u.get("regularMarketPreviousClose"))
        e = chains.build_expiry(nm, pd.Timestamp(tag), events.quote_time(u, meta["fetched"]), spot, 0.037, c, p)
        if e is None:
            real[nm] = "build_expiry_none"
            continue
        mk = events.market_side(e, c, p, close=spot)
        assert not mk["valid"] and mk["E_absR"] is None and not np.isfinite(mk["straddle"]), (nm, mk["flags"])
        real[nm] = [f for f in mk["flags"] if f.startswith(("chain_", "atm_", "straddle_"))]
    out["cached_allparts1"] = real or "not present"
    return out


def test_row_rules():
    """Decisions 3 and 4 in the rows: probabilities of undecided events inside [0.02, 0.98] with the raw value kept;
    no_score on parameters, diagnostics, estimated dates, unfixed thresholds and the duplicate MU EPS row; every
    scored row names how it resolves (checked for all rows by _check_horizons)."""
    ctx = _row_ctx()
    r_hi = events.row(ctx, "events.beat", "X:2026-12-14", "p", 0.9818, 0.9, exit_day=pd.Timestamp("2026-12-14"),
                      resolves="test")
    assert r_hi["model"] == 0.98 and "p_clipped_raw=0.9818" in r_hi["flags"] and abs(r_hi["gap"] - 0.08) < 1e-12, r_hi
    r_lo = events.row(ctx, "events.beat", "X:2026-12-14", "p", 1e-4, None, exit_day=pd.Timestamp("2026-12-14"),
                      resolves="test")
    assert r_lo["model"] == 0.02 and "p_clipped_raw=0.0001" in r_lo["flags"], r_lo
    r_na = events.row(ctx, "events.beat", "X:2026-12-14", "p", None, 0.4, exit_day=pd.Timestamp("2026-12-14"))
    assert "no_score_reason=no_model_value" in r_na["flags"] and r_na["market"] == 0.4, r_na
    # a Kalshi strike 5% below consensus: the normal-surprise model gives ~0.999, published 0.98
    ctx["kalshi"]["ORCL"]["markets"].append({"ticker": "K0", "strike": 21.33e9 * 0.95, "bid": 0.95, "ask": 0.97,
                                             "last": 0.96, "expected": "2026-12-15T00:00:00Z"})
    ev_o = {"name": "ORCL", "key": "ORCL:2026-12-14", "flags": "", "report": pd.Timestamp("2026-12-14"),
            "react": pd.Timestamp("2026-12-15"), "kind": "earnings"}
    ev_e = {"name": "ORCL", "key": "ORCL:2027-03-10", "flags": "date_estimated;timing_unknown",
            "report": pd.Timestamp("2027-02-10"), "react": pd.Timestamp("2027-02-11"), "kind": "earnings"}
    ev_m = {"name": "MU", "key": "MU:2026-12-17", "flags": "", "report": pd.Timestamp("2026-12-17"),
            "react": pd.Timestamp("2026-12-18"), "kind": "earnings"}
    ev_t = {"name": "TGTX", "key": "TGTX:2027-01-12", "flags": "date_estimated", "report": pd.Timestamp("2027-01-12"),
            "react": pd.Timestamp("2027-01-13"), "kind": "prelim"}
    rows = []
    events.beat_rows(ctx, ev_o, rows)
    events.beat_rows(ctx, ev_e, rows)
    events.beat_rows(ctx, ev_m, rows)
    events.mu_rows(ctx, ev_m, rows)
    events.tgtx_rows(ctx, ev_t, rows)
    events.regulatory_rows(ctx, rows)
    _check_horizons(ctx, rows)
    R = {(x["key"], x["event"]): x for x in rows}
    k0 = R[("ORCL:2026-12-14", "rev_gt_20.26B")]
    assert k0["model"] == 0.98 and any(f.startswith("p_clipped_raw=0.99") for f in k0["flags"].split(";")), k0
    ns = lambda x: dict(f.split("=", 1) for f in x["flags"].split(";") if f.startswith("no_score_reason=")).get(  # noqa: E731
        "no_score_reason", "")
    # A10 (EV-6): the Kalshi revenue ladder keeps A6's treatment (scored, low_confidence) and says that the normal is
    # not conditioned on the guide range, where consensus sits in that range and the model's median
    p_rev = (3 + 7.7) / (5 + 7.7 + 2.3)                       # REV_HIST ORCL 3/5 under this context's Beta(7.7, 2.3)
    med = 21.33e9 * (1 + 0.015 * float(events.ndtri(p_rev)))
    for ev_ in ("rev_gt_20.26B", "rev_gt_21.34B", "rev_gt_22.00B"):
        k_ = R[("ORCL:2026-12-14", ev_)]
        fk = k_["flags"].split(";")
        assert ns(k_) == "" and "low_confidence" in fk and "not_guide_conditioned" in fk, k_
        assert "consensus_unverified" not in fk, k_          # this context's consensus is not a fallback
        assert "sits at 0.71 of the company's guide range $20.875-21.518B" in k_["note"], k_["note"]
        assert f"model median ${med / 1e9:.3f}B" in k_["note"], (med, k_["note"])
        assert "not conditioned on the guide range" in k_["note"], k_["note"]
    assert ns(R[("ORCL:2026-12-14", "eps_beat_consensus")]) == "" and "equal = No" in R[("ORCL:2026-12-14", "eps_beat_consensus")]["note"]
    assert ns(R[("ORCL:2026-12-14", "rev_beat_consensus")]) == "", R[("ORCL:2026-12-14", "rev_beat_consensus")]
    assert "$21.330B" in R[("ORCL:2026-12-14", "rev_beat_consensus")]["note"]
    assert ns(R[("ORCL:2027-03-10", "eps_beat_consensus")]) == "report_date_not_confirmed"
    assert "report_date_not_confirmed" in ns(R[("ORCL:2027-03-10", "rev_gt_21.34B")]) if ("ORCL:2027-03-10", "rev_gt_21.34B") in R else True
    assert ns(R[("MU:2026-12-17", "fq1_eps_gt_rh_est_38.2")]) == "secondary_duplicate"
    assert ns(R[("MU:2026-12-17", "fq2_rev_guide_mid_gt_61.5B")]) == "" and "$61.5B or less = No" in R[("MU:2026-12-17", "fq2_rev_guide_mid_gt_61.5B")]["note"]
    assert ns(R[("TGTX:2027-01-12", "q4_us_briumvi_gt_265M")]) == "report_date_not_confirmed"
    assert "undated_assumption" in ns(R[("TGTX:2027-01-12", "topline_by_prelim")])
    assert ns(R[("TGTX:subq_ph3_topline", "topline_by_window_end")]) == ""
    ctx2 = _row_ctx()
    ctx2["cons"] = {"ORCL": {"eps": {"0q": {"avg": 1.889}}}}
    rows2 = []
    events.beat_rows(ctx2, ev_o, rows2)
    rb = {x["event"]: x for x in rows2}["rev_beat_consensus"]
    assert ns(rb) == "threshold_not_fixed", rb
    n_ns = sum(events.NO_SCORE in x["flags"].split(";") for x in rows)
    return {"clipped": [f for f in k0["flags"].split(";") if f.startswith("p_clipped")], "rows": len(rows),
            "no_score_rows": n_ns}


def test_cache_owner_archive_budget_session():
    """E3-2, E3-5, E3-7: the fetch cache belongs to one output file; the --chains archive wins over the run cache;
    past the chain budget (or after Yahoo refused) nothing is fetched; every yfinance call gets the plain-UA
    session."""
    import requests
    import yfinance
    out = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tb = pd.Timestamp("2026-12-10")
        c1 = events.Cache(td / "ev" / "2026-12-10_am", False, t_b=tb, owner="/runs/2026-12-10_am.events.csv")
        assert c1.refresh and c1.owner_changed                          # a directory without owner.txt is refetched
        c1.get("polymarket.json", lambda: {"v": "record"})
        c2 = events.Cache(td / "ev" / "2026-12-10_am", False, t_b=tb, owner="/runs/2026-12-10_am.events.csv")
        assert not c2.refresh and c2.get("polymarket.json", lambda: {"v": "x"})["data"] == {"v": "record"}
        c3 = events.Cache(td / "ev" / "2026-12-10_am", False, t_b=tb, owner="/dev/2026-12-10_am.events.csv")
        assert c3.refresh and c3.get("polymarket.json", lambda: {"v": "dev"})["data"] == {"v": "dev"}
        assert events.run_id_of(Path("/x/2026-12-10_am_allparts1.events.csv")) == "2026-12-10_am_allparts1"
        assert events.run_id_of(Path("/x/events_final.csv")) == "events_final"
        # archive first: a fresh run-cache chain (a dev fetch) must not override the declared archive
        arch = td / "chains" / "2026-12-10_close"
        arch.mkdir(parents=True)
        cdir = td / "ev" / "run" / "chains"
        cdir.mkdir(parents=True)
        tab = lambda v: pd.DataFrame({"strike": [100.0], "bid": [v], "ask": [v + 0.1]})  # noqa: E731
        for d_, v, src in ((arch, 1.0, "archive"), (cdir, 2.0, "yahoo")):
            tab(v).to_parquet(d_ / "AAA_20261218_C.parquet")
            tab(v).to_parquet(d_ / "AAA_20261218_P.parquet")
            json.dump({"expiries": ["2026-12-18"], "underlying": {}, "fetched": f"{events.ny_now():%Y-%m-%d %H:%M:%S}",
                       "source": src}, open(d_ / "AAA_meta.json", "w"))
        cache = events.Cache(td / "ev" / "run", False, t_b=tb, owner="o")
        cache.refresh = False
        old = events.live.CHAIN_DIR
        events.live.CHAIN_DIR = td / "chains"
        try:
            ctx = {"chain_cache": cdir, "cache": cache, "refresh": False, "chains_run": "2026-12-10_close",
                   "chain_deadline": None, "yahoo_stopped": None, "fetch": {"yahoo_chain_calls": 0}}
            ch = events.chain_for("AAA", pd.Timestamp("2026-12-17"), ctx)
            assert ch["source"] == "archive:2026-12-10_close" and float(ch["calls"]["bid"].iloc[0]) == 1.0, ch
            ctx["chains_run"] = None
            assert events.chain_for("AAA", pd.Timestamp("2026-12-17"), ctx)["source"] == "yahoo"     # the run cache
            ctx["chain_deadline"] = time.time() - 1
            assert events.chain_for("BBB", pd.Timestamp("2026-12-17"), ctx) == {"error": "chain_skipped_budget"}
            ctx["chain_deadline"], ctx["yahoo_stopped"] = None, "3_failures_in_a_row(YFRateLimitError)"
            assert events.chain_for("BBB", pd.Timestamp("2026-12-17"), ctx)["error"].startswith("yahoo_stopped:")
            # the plain-UA session reaches yfinance (a fake Ticker records it; no network)
            seen = []

            class FakeTicker:
                def __init__(self, nm, session=None):
                    seen.append(session)
                    self.options = ("2026-12-18",)
                    self.revenue_estimate = pd.DataFrame({"avg": [1.0]}, index=["0q"])
                    self.earnings_estimate = pd.DataFrame({"avg": [1.0]}, index=["0q"])

                def option_chain(self, e):
                    t = tab(3.0)
                    return type("CH", (), {"calls": t, "puts": t, "underlying": {"regularMarketPrice": 100.0}})()
            orig = yfinance.Ticker
            yfinance.Ticker = FakeTicker
            try:
                assert events.YAHOO_PLAIN_UA is False and events.yahoo_session() is None   # yfinance's own session
                events.YAHOO_PLAIN_UA = True
                try:
                    s = events.yahoo_session()
                finally:
                    events.YAHOO_PLAIN_UA = False
                assert isinstance(s, requests.Session) and s.headers["User-Agent"] == events.UA["User-Agent"]
                assert "Mozilla" not in s.headers["User-Agent"]
                ctx.update(yahoo_stopped=None, ysess=s, pacer=chains.Pacer(spacing=0.0, max_tries=1))
                ch = events.chain_for("CCC", pd.Timestamp("2026-12-17"), ctx)
                assert ch["source"] == "yahoo" and seen[-1] is s
                cons = events.fetch_consensus(["CCC"], chains.Pacer(spacing=0.0, max_tries=1), s)
                assert "rev" in cons["CCC"] and all(x is s for x in seen), seen
            finally:
                yfinance.Ticker = orig
        finally:
            events.live.CHAIN_DIR = old
    # the pm chain budget: 15:08 ET for a pm run made on its origin day, at least 60 s; nothing otherwise
    t0, day = 1000.0, pd.Timestamp("2026-12-11")
    dl, _ = events.chain_deadline("pm", day, day + pd.Timedelta(hours=14, minutes=56), None, t0)
    assert abs(dl - (t0 + 12 * 60)) < 1e-6, dl
    dl, _ = events.chain_deadline("pm", day, day + pd.Timedelta(hours=15, minutes=30), None, t0)
    assert abs(dl - (t0 + 60)) < 1e-6, dl
    assert events.chain_deadline("pm", day, day + pd.Timedelta(hours=20), None, t0)[0] is None
    assert events.chain_deadline("am", day, day + pd.Timedelta(hours=6, minutes=35), None, t0)[0] is None
    assert events.chain_deadline("am", day, day, 90.0, t0)[0] == t0 + 90.0
    out["ok"] = True
    return out


if __name__ == "__main__":
    for t in (test_lognormal_smile, test_skewed_svi_smile, test_near_lee_bound, test_shrinkage, test_beta_binomial,
              test_predictives, test_window, test_guide_inflation, test_market_prices_and_cache,
              test_session_frame_and_stale, test_build_events, test_released_reports_and_spot_gate, test_rows,
              test_move_rows_gates,
              test_market_gate_gutted, test_row_rules, test_cache_owner_archive_budget_session):
        print(f"{t.__name__}: {t()}")
