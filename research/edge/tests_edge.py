"""Checks for the edge engine (run: python -m research.edge.tests_edge). Synthetic inputs only; no market data.

1. simlive (per-name parameters) equals simbatch (per-path parameters) on identical random draws, for all
   three variance recursions, with scalar barriers; and per-name barriers equal to the scalars give the same.
2. Black-76 implied vol round trip and the parity forward on a synthetic chain.
3. WMC reprices its instruments within tolerance and leaves an already-consistent prior nearly uniform.
4. The owner's B0 replica reproduces his Dec 10 TSM numbers (18.4% / 22.5%) within Monte Carlo error.
5. The smile digital (Q of a close below a level at expiry) equals the lognormal value on a flat smile.
6. B1 (pb1): the vectorised engine matches qmodel.gbm_exit's odds within Monte Carlo error, its closed-form
   next-session drop probability matches simulation, and the exit return obeys optional stopping.
7. Risk-neutral FHS with a leverage function (qfhs): for any (a, b) the simulated price is a martingale after
   carry (E[S_t] = exp(mu t)) and a stopped exit has E[R] = carry x E[days] within Monte Carlo error; a < 0
   creates negative skew.
8. The estimated next report date (A2): last year's same quarter + 364 days - 7 days, after the origin.
9. Amendment A4: the split drift correction makes the open a martingale given the previous close and the close
   a martingale given the open, keeps bars consistent, and leaves close-to-close martingales intact; the
   control-variate mean is unbiased with a smaller error; the Q gate's reasons.
10. Amendment A10 (scoring and record integrity): section 10's source run ('<e>_pm', else '<e>_am'), pending and
   void episodes and eligible counts; the void rule and x3 rows resolving on their exit_day; B1S scored beside the
   model; the VIX closes (Cboe primary, FRED fill, sessions only, cutoff, stale); main() end to end; the SMH call-row
   hook; the run manifest's regime label and warnings; the OLS beta of an exact fit; the A4 restatement helpers.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import chains, pb1, qmodel, simbatch, simlive, wmc


def _pools(rng, J=3, M=400):
    own = []
    for j in range(J):
        z = rng.standard_t(5, size=(M, 4)) * np.array([0.3, 0.5, 0.5, 0.8])
        z[:, 1] = np.abs(z[:, 1])
        z[:, 2] = -np.abs(z[:, 2])
        z[:, 3] = np.clip(z[:, 3], z[:, 2], z[:, 1])
        own.append(z)
    xs = np.concatenate(own)
    return simbatch.BatchPools.build(own, xs, 0.3)


def _own_xs(rng, J=3, M=400):
    own = []
    for j in range(J):
        z = rng.standard_t(5, size=(M, 4)) * np.array([0.3, 0.5, 0.5, 0.8])
        z[:, 1] = np.abs(z[:, 1])
        z[:, 2] = -np.abs(z[:, 2])
        z[:, 3] = np.clip(z[:, 3], z[:, 2], z[:, 1])
        own.append(z)
    return own, np.concatenate(own)


def test_engines_equal():
    rng0 = np.random.default_rng(1)
    bp = _pools(rng0)
    J, npj = 3, 500
    jj = np.repeat(np.arange(J), npj)
    w = np.array([2e-5, 3e-5, 1.5e-5])
    s2 = np.array([4e-4, 9e-4, 2.5e-4])
    q0 = s2 * 1.1
    ratio = np.array([1.1, 0.9, 1.0])
    mu = np.array([3e-4, 4e-4, 2e-4])
    H = np.array([10, 25, 40])
    kap = np.tile(np.linspace(1.3, 1.1, 50), (J, 1))
    cps = np.array([[5, 20], [10, 30], [15, 45]])
    for kind, prm in (("gjr", (0.03, 0.05, 0.9, 0.0, 0.0)), ("garchx", (0.08, 0.04, 0.85, 0.0, 0.0)),
                      ("cgarchx", (0.07, 0.04, 0.8, 0.995, 0.02))):
        P = SimpleNamespace(a=prm[0], g=prm[1], b=prm[2], rho=prm[3], phi=prm[4])
        a = simlive.simulate(bp, jj, kind, P, w, s2, q0, ratio, mu, H, np.random.default_rng(7),
                             kappa=kap, checkpoints=cps)
        b = simbatch.simulate_batch(bp, jj, kind, P.a, P.g, P.b, w[jj], s2[jj], mu[jj], H[jj],
                                    np.random.default_rng(7), kappa=kap[jj], checkpoints=cps[jj], rho=P.rho,
                                    phi=P.phi, q_0=q0[jj], ratio=ratio[jj], return_low1=True)
        assert np.array_equal(a["etype"], b[0]) and np.array_equal(a["eday"], b[1]), kind
        assert np.allclose(a["ret"], b[2]) and np.allclose(a["cp"], b[3]) and np.allclose(a["low1"], b[4]), kind
        cap = np.array([3e-4, 2e-3, 1e-3])
        a2 = simlive.simulate(bp, jj, kind, P, w, s2, q0, ratio, mu, H, np.random.default_rng(9),
                              kappa=kap, checkpoints=cps, s2_cap=cap)
        b2 = simbatch.simulate_batch(bp, jj, kind, P.a, P.g, P.b, w[jj], s2[jj], mu[jj], H[jj],
                                     np.random.default_rng(9), kappa=kap[jj], checkpoints=cps[jj], rho=P.rho,
                                     phi=P.phi, q_0=q0[jj], ratio=ratio[jj], s2_cap=cap[jj])
        assert np.array_equal(a2["etype"], b2[0]) and np.allclose(a2["ret"], b2[2]), kind
        c = simlive.simulate(bp, jj, kind, P, w, s2, q0, ratio, mu, H, np.random.default_rng(7),
                             up=np.full(J, 1.20), dn=np.full(J, 0.85), kappa=kap, checkpoints=cps, keep_path=50)
        assert np.array_equal(a["etype"], c["etype"]) and np.allclose(a["ret"], c["ret"]), kind
        assert np.allclose(c["path"]["close"][np.arange(len(jj)), cps[jj][:, 0] - 1], a["cp"][:, 0]), kind
    return "engines equal (gjr, garchx, cgarchx; scalar and per-name barriers; variance cap; path closes match checkpoints)"


def test_horizon():
    from . import evalp
    sessions = pd.bdate_range("2026-03-02", periods=80)
    t0 = sessions[10]
    def H(date, timing):
        cal = pd.DataFrame({"ticker": ["X"], "report_date": [pd.Timestamp(date)], "timing": [timing]})
        return evalp.horizon_for(t0, "X", cal, sessions)
    assert H(t0, "pm") == 0 and H(t0, None) == 0, "after-close or untimed report on the origin day"
    assert H(t0, "am") == evalp.HMAX, "before-open report on the origin day is already in the close"
    assert H(sessions[13], "pm") == 3 and H(sessions[13], "am") == 2 and H(sessions[13], None) == 2
    assert H(sessions[11], "am") == 0 and H(sessions[11], "pm") == 1
    return "horizons: origin-day pm/untimed -> 0, am -> next report; E+3 pm 3, am 2, untimed 2; E+1 am 0, pm 1"


def test_chain_roundtrip():
    F, D, T = 101.3, math.exp(-0.04 * 0.2), 0.2
    K = np.arange(70, 135, 2.5)
    sig = 0.5 + 0.4 * (np.log(K / F)) ** 2 - 0.1 * np.log(K / F)
    s = sig * math.sqrt(T)
    call = chains.b76_price(F, K, D, s, True)
    put = chains.b76_price(F, K, D, s, False)
    back = chains.implied_total_vol(call, F, K, D, np.ones_like(K, bool))
    assert np.nanmax(np.abs(back - s)) < 1e-9
    half = 0.02 + 0.01 * call
    cdf = pd.DataFrame({"strike": K, "bid": call - half, "ask": call + half, "lastPrice": call, "volume": 1,
                        "openInterest": 1, "lastTradeDate": None})
    pdf = pd.DataFrame({"strike": K, "bid": put - half, "ask": put + half, "lastPrice": put, "volume": 1,
                        "openInterest": 1, "lastTradeDate": None})
    Fh, n = chains.forward_from_parity(chains.clean_side(cdf, True), chains.clean_side(pdf, False), D, F * D)
    assert abs(Fh - F) < 1e-9 and n > 3
    return f"IV round trip max err {np.nanmax(np.abs(back - s)):.1e}; parity forward exact ({n} strikes)"


def test_wmc():
    rng = np.random.default_rng(3)
    x = np.exp(0.3 * rng.standard_normal(20000) - 0.045)
    G = np.stack([x] + [np.maximum(x - k, 0) for k in (0.8, 1.0, 1.2)], axis=1)
    c = G.mean(axis=0) * np.array([1.0, 1.02, 1.03, 1.05])
    res = wmc.calibrate(G, c, np.full(4, 1e-4))
    assert res.max_abs_err_in_eps < 1.5, res.max_abs_err_in_eps
    res0 = wmc.calibrate(G, G.mean(axis=0), np.full(4, 1e-4))
    assert res0.ess > 0.999
    return f"WMC: max err {res.max_abs_err_in_eps:.2f} eps, ESS {res.ess:.3f}; consistent prior ESS {res0.ess:.4f}"


def test_b0_owner():
    pt, ps, _, ev, _, _ = qmodel.b0_owner(0.488, 22, n_paths=200000, seed=5)
    assert abs(pt - 0.184) < 0.006 and abs(ps - 0.225) < 0.006, (pt, ps)
    return f"B0 TSM replica: target {pt:.3f} (owner 0.184), stop {ps:.3f} (owner 0.225), EV {ev:+.4f}"


def test_smile_digital():
    from .live import smile_cdf
    F, D, T, sig = 100.0, 0.99, 0.25, 0.45
    K = np.arange(50, 160, 1.0)
    s = np.full_like(K, sig * math.sqrt(T))
    q = pd.DataFrame({"K": K, "k": np.log(K / F), "s": s})
    e = SimpleNamespace(F=F, D=D, T=T, quotes=q)
    lv = 80.0
    exact = ndtr((math.log(lv / F) + 0.5 * sig ** 2 * T) / (sig * math.sqrt(T)))
    got = smile_cdf(e, lv)
    assert abs(got - exact) < 2e-4, (got, exact)
    return f"smile digital {got:.5f} vs lognormal {exact:.5f}"


def test_b1():
    rng = np.random.default_rng(5)
    sd, mu, H = np.array([0.025, 0.04]), np.array([0.0004, 0.0002]), np.array([30, 12])
    res = pb1.simulate(sd, mu, H, rng, 60000)
    ref, _ = qmodel.gbm_exit(sd, mu, H, np.random.default_rng(6), n_paths=60000)
    out = {}
    for i in range(2):
        sl = slice(i * 60000, (i + 1) * 60000)
        p = [(res["etype"][sl] == k).mean() for k in range(3)]
        out[f"odds_maxdiff_{i}"] = float(np.max(np.abs(np.array(p) - ref[i])))
        assert out[f"odds_maxdiff_{i}"] < 0.01, out
        # optional stopping: E[(1+R) exp(-ln(gross) days)] = 1
        m = (1 + res["ret"][sl]) * np.exp(-mu[i] * res["eday"][sl])
        out[f"mart_{i}"] = float(m.mean() - 1)
        assert abs(out[f"mart_{i}"]) < 4 * m.std() / math.sqrt(len(m)) + 1e-4, out
    # closed-form one-session drop vs simulation of the bridge minimum
    s_, m_, a_ = 0.03, 0.0003, 0.06
    x = (m_ - 0.5 * s_ ** 2) + s_ * rng.standard_normal(400000)
    u = rng.random(400000)
    xmin = 0.5 * (x - np.sqrt(x * x - 2 * s_ * s_ * np.log(u)))
    sim = float((xmin <= -a_).mean())
    cf = pb1.p_x3(s_, m_, a_)
    out["x3_sim_cf"] = (round(sim, 5), round(cf, 5))
    assert abs(sim - cf) < 0.002, out
    return out


def test_qfhs():
    """Leverage-function engine: prices stay martingales after carry at every checkpoint, for any (a, b);
    a stopped exit's discounted price has mean 1 (a target fill at the barrier can deviate slightly)."""
    rng = np.random.default_rng(7)
    own, xs = _own_xs(rng)
    bp = simbatch.BatchPools.build(own, xs, 0.3)
    prm = SimpleNamespace(a=0.04, g=0.03, b=0.92, rho=0.0, phi=0.0)
    J = 3
    w, s2, q = np.full(J, 1e-5), np.full(J, 4e-4), np.full(J, 4e-4)
    ratio, mu = np.ones(J), np.array([0.0002, 0.0, 0.0004])
    out = {}
    for ab in ([0.0, 0.0], [-4.0, 2.0], [1.0, 10.0]):
        n = 40000
        jj = np.repeat(np.arange(J), n)
        lv = (np.full(J, ab[0]), np.full(J, ab[1]))
        sim = simlive.simulate(bp, jj, "gjr", prm, w, s2, q, ratio, mu, np.full(J, 40, int), np.random.default_rng(8),
                               up=1.2, dn=0.85, checkpoints=np.tile([5, 20, 40], (J, 1)), lv=lv)
        for i in range(J):
            sl = slice(i * n, (i + 1) * n)
            cp = sim["cp"][sl]
            for c, t in enumerate((5, 20, 40)):
                z = (cp[:, c].mean() - math.exp(mu[i] * t)) / (cp[:, c].std() / math.sqrt(n))
                assert abs(z) < 4.5, (ab, i, t, z)
            m = (1 + sim["ret"][sl]) * np.exp(-mu[i] * sim["eday"][sl])
            out[f"stopped_mart_{ab[0]:+.0f}{ab[1]:+.0f}_{i}"] = round(float(m.mean() - 1), 5)
        # the leverage function must create skew: more mass below than above for a < 0
        if ab[0] < 0:
            lo = (sim["cp"][:n, 2] < 0.8).mean()
            hi = (sim["cp"][:n, 2] > 1.25).mean()
            out[f"skew_lo_hi_{ab[0]:+.0f}"] = (round(float(lo), 4), round(float(hi), 4))
            assert lo > hi, out
    return out


def test_estimate_report():
    from .live import estimate_next_report
    hist = pd.DataFrame({"ticker": ["A"] * 4, "report_date": pd.to_datetime(["2025-01-30", "2025-04-30", "2025-07-31", "2025-10-30"])})
    t0 = pd.Timestamp("2025-12-10")
    e = estimate_next_report("A", t0, hist)
    assert e == pd.Timestamp("2025-01-30") + pd.Timedelta(days=364 - 7), e
    hist2 = pd.concat([hist, pd.DataFrame({"ticker": ["A"], "report_date": [pd.Timestamp("2026-01-29")]})])
    e2 = estimate_next_report("A", pd.Timestamp("2026-02-05"), hist2)       # just reported: next is Apr
    assert e2 == pd.Timestamp("2025-04-30") + pd.Timedelta(days=364 - 7), e2
    return {"est": str(e.date()), "est_after_report": str(e2.date())}


def test_resolve_exit():
    """scoreedge.resolve_exit equals evalp.realized's rule on synthetic bars (gap-up fill, intraday target,
    stop on a close, time exit, unresolved before the exit day)."""
    from .scoreedge import resolve_exit
    d = pd.bdate_range("2026-01-05", periods=8)
    base = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}, index=d)
    a = base.copy(); a.loc[d[3], ["open", "high", "close"]] = [121.0, 125.0, 122.0]          # gap-up fill at the open
    b = base.copy(); b.loc[d[2], "high"] = 120.5                                            # intraday target
    c = base.copy(); c.loc[d[4], ["low", "close"]] = [80.0, 84.0]                           # stop on a close
    out = {"gap": resolve_exit(a, d[0], d[7]), "intraday": resolve_exit(b, d[0], d[7]), "stop": resolve_exit(c, d[0], d[7]),
           "time": resolve_exit(base, d[0], d[7]), "pending": resolve_exit(base, d[0], d[7] + pd.Timedelta(days=3))}
    assert out["gap"][0] == 0 and out["gap"][1] == 3 and abs(out["gap"][2] - 0.21) < 1e-12, out
    assert out["intraday"][:2] == (0, 2) and abs(out["intraday"][2] - 0.2) < 1e-12, out
    assert out["stop"][:2] == (1, 4) and abs(out["stop"][2] + 0.16) < 1e-12, out
    assert out["time"][:2] == (2, 7) and out["pending"] is None, out
    return {k: (v if v is None else (int(v[0]), int(v[1]), round(float(v[2]), 4))) for k, v in out.items()}


def test_split():
    """Amendment A4 (risk-neutral engine): per-segment drift correction on a pool whose intraday segment has
    a strong mean (which the combined correction would leave as an intraday drift)."""
    rng = np.random.default_rng(11)
    own, xs = _own_xs(rng)
    own = [o.copy() for o in own]
    for o in own:                                   # shift the close-from-open up by 0.4 sd, keep bars valid
        o[:, 3] = o[:, 3] + 0.4
        o[:, 1] = np.maximum(o[:, 1], o[:, 3])
    xs = np.concatenate(own)
    bp = simlive.add_segment_cgf(simbatch.BatchPools.build(own, xs, 0.3))
    prm = SimpleNamespace(a=0.04, g=0.03, b=0.92, rho=0.0, phi=0.0)
    J, n = 3, 60000
    w, s2, q = np.full(J, 1e-5), np.full(J, 9e-4), np.full(J, 9e-4)
    ratio, mu = np.ones(J), np.array([0.0002, 0.0, 0.0004])
    jj = np.repeat(np.arange(J), n)
    out = {}
    for split in (False, True):
        sim = simlive.simulate(bp, jj, "gjr", prm, w, s2, q, ratio, mu, np.full(J, 20, int), np.random.default_rng(3),
                               up=50.0, dn=0.0, checkpoints=np.tile([1, 10, 20], (J, 1)), keep_path=1,
                               lv=(np.full(J, -2.0), np.full(J, 1.0)), split=split)
        pth = sim["path"]
        o, h, c = pth["open"][:, 0], pth["high"][:, 0], pth["close"][:, 0]
        intr = c / o
        z_intra = (intr.mean() - 1.0) / (intr.std() / math.sqrt(len(intr)))
        out[f"intraday_mean_z_split={split}"] = round(float(z_intra), 2)
        for i in range(J):
            sl = slice(i * n, (i + 1) * n)
            for k, t in enumerate((1, 10, 20)):
                x = sim["cp"][sl, k]
                z = (x.mean() - math.exp(mu[i] * t)) / (x.std() / math.sqrt(n))
                assert abs(z) < 4.5, (split, i, t, z)
        if split:
            assert abs(z_intra) < 4.5, out
            gap = o * np.exp(-mu[jj])
            zg = (gap.mean() - 1.0) / (gap.std() / math.sqrt(len(gap)))
            out["open_mean_z_split=True"] = round(float(zg), 2)
            assert abs(zg) < 4.5, out
            assert np.all(h >= np.maximum(o, c) - 1e-12), "high below open or close"
            lo1 = sim["low1"]
            assert np.all(lo1 <= np.minimum(o, c) + 1e-12), "low above open or close"
        else:
            assert z_intra > 10, out                # the combined correction leaves the intraday drift
    return out


def test_cv_and_gate():
    """cv_mean is unbiased for E[f] when E[y] = 0 and cuts its Monte Carlo error; q_gate's reasons."""
    from .live import cv_mean, q_gate
    rng = np.random.default_rng(5)
    s = 0.25
    true = float(ndtr((-math.log(1.1) - 0.5 * s * s) / s))      # P(X > 1.1), X lognormal with mean 1
    raw, cv = [], []
    for _ in range(300):
        x = np.exp(s * rng.standard_normal(4000) - 0.5 * s * s)
        f = (x > 1.1).astype(float)
        raw.append(f.mean())
        cv.append(cv_mean(f, x - 1.0))
    raw, cv = np.array(raw), np.array(cv)
    out = {"true": round(true, 5), "raw_mean": round(float(raw.mean()), 5), "cv_mean": round(float(cv.mean()), 5),
           "raw_sd": round(float(raw.std()), 5), "cv_sd": round(float(cv.std()), 5)}
    assert abs(cv.mean() - true) < 4 * cv.std() / math.sqrt(len(cv)), out
    assert cv.std() < 0.8 * raw.std(), out
    ok = {"z_rms": 1.0, "n_quotes": 40, "iv_rmse": 0.04, "kappa_err": 0.02}
    assert q_gate(ok, 100.5, 100.0) == []
    assert q_gate(dict(ok, z_rms=3.5), 100.0, 100.0) == ["smile_fit"]
    assert q_gate(ok, 104.0, 100.0) == ["spot"]
    assert q_gate(dict(ok, n_quotes=5), 100.0, 100.0) == ["few_quotes"]
    assert q_gate(dict(ok, iv_rmse=0.2), 100.0, 100.0) == ["iv_rmse"]
    assert q_gate(dict(ok, z_rms=float("nan")), None, 100.0) == ["smile_fit", "spot"]
    # A9: a later chosen expiry's parity spot (ZS's 01-08 at +13.6%) and the straddle-match error
    assert q_gate(ok, 100.0, 100.0, [101.0, 102.9]) == []
    assert q_gate(ok, 100.0, 100.0, [101.0, 113.6]) == ["forward"]
    assert q_gate(ok, 100.0, 100.0, [float("nan")]) == ["forward"]
    assert q_gate(dict(ok, kappa_err=0.34), 100.0, 100.0) == ["straddle_fit"]
    assert q_gate({k: v for k, v in ok.items() if k != "kappa_err"}, 100.0, 100.0) == ["straddle_fit"]
    return out


def _bars(dates, close=1.0):
    d = pd.to_datetime(dates)
    return pd.DataFrame({"date": d, "ticker": "AAA", "open": close, "high": close, "low": close, "close": close,
                         "adj_close": close, "volume": 1.0})


def test_bar_files():
    """A9: record bar files ranked by information time (daily_<D>_am after daily_<D>_pm), tagged files never read;
    a pm file's origin row dropped; the refresh base cut before the origin; the scorer's bars complete only."""
    import shutil
    import tempfile
    from . import data, live, scoreedge
    root = Path(tempfile.mkdtemp())
    yd = root / "data" / "raw" / "edge" / "yahoo_live"
    yd.mkdir(parents=True)
    old = live.LIVE_YAHOO, scoreedge.ROOT
    try:
        _bars(["2026-12-07", "2026-12-08", "2026-12-09"]).to_parquet(yd / "daily_20261209_am.parquet")
        _bars(["2026-12-08", "2026-12-09", "2026-12-10"], 2.0).to_parquet(yd / "daily_20261210_pm.parquet")
        _bars(["2026-12-08", "2026-12-09", "2026-12-10"], 3.0).to_parquet(yd / "daily_20261210_am.parquet")
        _bars(["2026-12-09", "2026-12-10", "2026-12-11"], 4.0).to_parquet(yd / "daily_20261211_pm.parquet")
        _bars(["2026-12-10", "2026-12-11", "2026-12-14"], 9.0).to_parquet(yd / "daily_20261214_am_dev.parquet")
        names = [f.name for f, _, _ in data.record_bar_files(yd)]
        assert names == ["daily_20261209_am.parquet", "daily_20261210_pm.parquet", "daily_20261210_am.parquet",
                         "daily_20261211_pm.parquet"], names
        assert sorted(f.name for f in yd.glob("daily_*.parquet"))[-1] == "daily_20261214_am_dev.parquet"  # the old sort
        f, o, r = data.record_bar_files(yd)[-1]
        assert data.complete_sessions(pd.read_parquet(f), o, r)["date"].max() == pd.Timestamp("2026-12-10")
        live.LIVE_YAHOO = yd
        # am run of 12-11 (base: the 12-11 pm file): its 12-11 row is never used; the pm run of 12-11 (base: the
        # 12-10 am file once it exists) keeps 12-10's official bar
        b, base = live.bar_base(pd.Timestamp("2026-12-11"), Path("/nonexistent"))
        assert base.name == "daily_20261211_pm.parquet" and b["date"].max() == pd.Timestamp("2026-12-10"), b
        (yd / "daily_20261211_pm.parquet").unlink()
        b, base = live.bar_base(pd.Timestamp("2026-12-11"), Path("/nonexistent"))
        assert base.name == "daily_20261210_am.parquet" and b["date"].max() == pd.Timestamp("2026-12-10")
        assert float(b.loc[b["date"] == pd.Timestamp("2026-12-10"), "close"].iloc[0]) == 3.0
        assert live.bar_file_name("daily", pd.Timestamp("2026-12-11"), "am", "x") == "daily_20261211_am_x.parquet"
        assert live.bar_file_name("spy_bars", pd.Timestamp("2026-12-11"), "pm") == "spy_bars_20261211_pm.parquet"
        # the scorer: the newest record file wins by information time; a pm origin row and anything after the
        # last completed session are dropped
        _bars(["2026-12-10", "2026-12-11"], 5.0).to_parquet(yd / "daily_20261211_pm.parquet")
        scoreedge.ROOT = root
        sb = scoreedge.latest_bars(cutoff=pd.Timestamp("2026-12-11"))
        assert sb["date"].max() == pd.Timestamp("2026-12-10") and float(sb["close"].iloc[-1]) == 5.0, sb
        _bars(["2026-12-10", "2026-12-11"], 6.0).to_parquet(yd / "daily_20261211_am.parquet")
        sb = scoreedge.latest_bars(cutoff=pd.Timestamp("2026-12-11"))
        assert sb["date"].max() == pd.Timestamp("2026-12-11") and float(sb["close"].iloc[-1]) == 6.0, sb
        sb = scoreedge.latest_bars(cutoff=pd.Timestamp("2026-12-10"))
        assert sb["date"].max() == pd.Timestamp("2026-12-10")
    finally:
        live.LIVE_YAHOO, scoreedge.ROOT = old
        shutil.rmtree(root, ignore_errors=True)
    return {"order": names}


def test_write_run_drop_rows():
    """A9: drop rows name the session they resolve on and their threshold; the smile-only 'other' number is withheld
    with Q; the owner column's post-event expiry is flagged in the tidy file; the wide file's hash is recorded."""
    import shutil
    import tempfile
    from . import live
    tmp = Path(tempfile.mkdtemp())
    old = live.RUNS
    try:
        live.RUNS = tmp
        base = {"H": 5, "S0": 100.0, "exit_day": pd.Timestamp("2026-12-18"), "p_target": 0.3, "q_target": 0.25,
                "b0_target": 0.2, "p_x3": 0.02, "q_x3": 0.015, "m1_f2_x3": 0.01, "sig_mad": 0.02,
                "p_front_le": 0.05, "q_front_le": 0.04, "q_front_le_smile": 0.045,
                "front_level": 100.0 * (1 - 3 * 0.02 * math.sqrt(5)), "front_expiry": pd.Timestamp("2026-12-18"),
                "n_front": 5, "next_session": pd.Timestamp("2026-12-11")}
        wide = pd.DataFrame([dict(base, name="AAA", flags="date_estimated", b0_post_event=True),
                             dict(base, name="BBB", flags="q_suppressed:forward", b0_post_event=True,
                                  q_front_le_smile=0.6)])
        fn = live.write_run("2026-12-10_am_t", pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11 06:40"), None,
                            wide, [], {"fit": {"fit_end": "2026-11-27", "kind": "gjr"}})
        t = pd.read_csv(fn)
        a = t[(t["key"] == "AAA") & (t["section"] == "drop")].set_index("event")
        assert a.loc["x3_next_session", "exit_day"] == "2026-12-11", a
        assert a.loc["x3_next_session", "detail"].startswith("resolves: low(2026-12-11) <= close(2026-12-10) x 0.941765"), a
        assert a.loc["front_close_le_level", "exit_day"] == "2026-12-18"
        assert "close(2026-12-18) <= close(2026-12-10) x 0.865836" in a.loc["front_close_le_level", "detail"], a
        assert a.loc["front_close_le_level", "other"] == 0.045
        b = t[(t["key"] == "BBB") & (t["section"] == "drop")].set_index("event")
        assert np.isnan(b.loc["front_close_le_level", "other"]) and np.isnan(b.loc["front_close_le_level", "market"])
        assert b.loc["x3_next_session", "other"] == 0.01           # model 1's number is not from the chain
        assert t[t["key"] == "AAA"]["flags"].str.contains("b0_post_event").all()
        assert not t[t["key"] == "BBB"]["flags"].str.contains("b0_post_event").any()
        man = json.load(open(tmp / "2026-12-10_am_t.manifest.json"))
        assert man["wide_csv_sha256"] == hashlib.sha256((tmp / "2026-12-10_am_t.wide.csv").read_bytes()).hexdigest()
    finally:
        live.RUNS = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"x3_exit_day": "2026-12-11"}


def test_q_carry():
    """A9 (round 2): Q's carry. Parity forwards at both ends: log(F_last / (F_front D_front)) / n_last, so a quote
    offset common to both cancels; a rate forward at either end: the rate carry -log(D_last) / n_last, so the other
    expiry's parity offset does not become drift (the pre-fix formula gave -log(D_last) - log(offset))."""
    from types import SimpleNamespace as NS
    from . import live
    S0, r, off = 100.0, 0.04, 1.02
    D1, D2 = math.exp(-r * 7 / 365), math.exp(-r * 42 / 365)
    front = (5, NS(F=S0 * off / D1, D=D1, flags=[]))
    last_par = (30, NS(F=S0 * off / D2 * 0.995, D=D2, flags=[]))          # a 0.5% dividend inside the window
    last_rate = (30, NS(F=S0 / D2, D=D2, flags=["forward_from_rate"]))
    m, src = live.q_carry(front, last_par)
    assert src == "parity" and abs(m * 30 - (-math.log(D2) + math.log(0.995))) < 1e-12, m
    m, src = live.q_carry(front, last_rate)
    assert src == "rate" and abs(m * 30 + math.log(D2)) < 1e-12, m
    old = math.log(last_rate[1].F / (front[1].F * front[1].D))
    assert abs(old - (-math.log(D2) - math.log(off))) < 1e-12
    front_rate = (5, NS(F=S0 / D1, D=D1, flags=["forward_from_rate"]))
    m, src = live.q_carry(front_rate, last_par)
    assert src == "rate" and abs(m * 30 + math.log(D2)) < 1e-12
    m, src = live.q_carry(front, front)
    assert src == "parity" and abs(m * 5 + math.log(D1)) < 1e-12
    return {"ok": True}


def test_fill_origin_close():
    """A9 (round 2): a downloaded name with no origin row (refresh_daily drops Yahoo's NaN-close rows) is filled from
    5-minute bars, as is a NaN-close row; a name the 5-minute data lacks, or a failed 5-minute call, leaves no
    origin bar."""
    from . import live, livedata
    t0 = pd.Timestamp("2026-12-10")
    d = pd.concat([_bars(["2026-12-08", "2026-12-09"]),
                   _bars(["2026-12-08", "2026-12-09"]).assign(ticker="BBB"),
                   _bars(["2026-12-09", "2026-12-10"]).assign(ticker="CCC", close=[1.0, np.nan])], ignore_index=True)
    old = livedata.intraday_bar
    asked = []

    def fake(tk):
        asked.append(list(tk))
        return pd.DataFrame([{"ticker": t, "date": t0, "open": 1.1, "high": 1.3, "low": 1.0, "close": 1.2}
                             for t in tk if t != "BBB"])

    def boom(tk):
        raise RuntimeError("network")
    try:
        livedata.intraday_bar = fake
        out, filled = live.fill_origin_close(d.copy(), t0, ["AAA", "BBB", "CCC"])
        assert sorted(filled) == ["AAA", "CCC"] and sorted(asked[0]) == ["AAA", "BBB", "CCC"], (filled, asked)
        for t in ("AAA", "CCC"):
            assert float(out.loc[(out.ticker == t) & (out.date == t0), "close"].iloc[0]) == 1.2
        assert not ((out.ticker == "BBB") & (out.date == t0)).any()
        assert out.groupby("ticker")["date"].apply(lambda s: s.is_monotonic_increasing).all()
        _, filled2 = live.fill_origin_close(d.copy(), t0)        # no tickers given: only the NaN-close row
        assert filled2 == ["CCC"], filled2
        livedata.intraday_bar = boom
        out3, filled3 = live.fill_origin_close(d.copy(), t0, ["AAA"])
        assert filled3 == [] and not ((out3.ticker == "AAA") & (out3.date == t0)).any()
    finally:
        livedata.intraday_bar = old
    return {"filled": sorted(filled)}


def test_refresh_bars_origin():
    """A9 (round 2): missing_origin_bar lists only names this run downloaded (the base's leftover tickers are not
    failures); a pm file's origin row never stands as the close; the file is written atomically; TGTX is downloaded
    with the names."""
    import shutil
    import tempfile
    from . import live, livedata
    assert "TGTX" in live.EXTRA_BARS
    root = Path(tempfile.mkdtemp())
    old = live.LIVE_YAHOO, livedata.refresh_daily, livedata.intraday_bar
    t0 = pd.Timestamp("2026-12-10")
    try:
        live.LIVE_YAHOO = root
        base = pd.concat([_bars(["2026-12-08", "2026-12-09", "2026-12-10"]).assign(ticker=t, stock_splits=0.0)
                          for t in ("AAA", "BBB", "HYG")], ignore_index=True)
        base.to_parquet(root / "daily_20261210_pm.parquet")

        def fake_refresh(tickers, days=12, base_df=None):
            assert base_df["date"].max() == pd.Timestamp("2026-12-09"), base_df
            new = _bars(["2026-12-10"], 2.0).assign(stock_splits=0.0)          # AAA only: BBB's download failed
            return pd.concat([base_df, new], ignore_index=True), {"new_rows": 1}
        livedata.refresh_daily = fake_refresh
        livedata.intraday_bar = lambda tk: pd.DataFrame()
        fn, info = live.refresh_bars(["AAA", "BBB"], "am", t0, "t")
        assert info["missing_origin_bar"] == ["BBB"], info
        assert fn.name == "daily_20261210_am_t.parquet" and not list(root.glob("*.tmp"))
        d = pd.read_parquet(fn)
        assert float(d.loc[(d.ticker == "AAA") & (d.date == t0), "close"].iloc[0]) == 2.0
        assert not ((d.ticker == "BBB") & (d.date == t0)).any()
    finally:
        live.LIVE_YAHOO, livedata.refresh_daily, livedata.intraday_bar = old
        shutil.rmtree(root, ignore_errors=True)
    return {"missing": info["missing_origin_bar"]}


# ------------------------------------------------------------------ Amendment A10: scoring and record integrity

def _sessions(first: str, last: str) -> pd.DatetimeIndex:
    from . import livedata
    s = pd.DatetimeIndex(livedata.sessions_after(pd.Timestamp(first) - pd.Timedelta(days=1), 400))
    return s[s <= pd.Timestamp(last)]


def _vix(last: str, spikes=(("2026-12-10", 30.0), ("2026-12-11", 27.0)), first: str = "2026-06-01") -> pd.Series:
    """Session-indexed VIX closes: 20 with small noise, selloff closes on the given days (30 >= 1.25 x ~20)."""
    idx = _sessions(first, last)
    v = pd.Series(20 + np.random.default_rng(1).normal(0, 0.3, len(idx)), index=idx)
    for d, x in spikes:
        if pd.Timestamp(d) in v.index:
            v[pd.Timestamp(d)] = x
    return v


def _scored(run: str, names: list, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"run": run, "origin": pd.Timestamp(run[:10]), "key": names, "section": "exit", "event": "exit3",
                         "ls_model": rng.normal(-1.0, 0.2, len(names)), "ls_market": rng.normal(-1.1, 0.2, len(names))})


def test_promotion_source_run():
    """A10 (R1/EX3/PS-1): the episode's source is '<e>_pm' when logged, else '<e>_am' (the next session's morning run is
    named for its origin e; the old code read '<next session>_am', the run two sessions later); no other run is ever
    substituted; a d_e counts only when every eligible forecast of the source run is resolved or void (R3/EX4)."""
    from .scoreedge import promotion
    e0 = pd.Timestamp("2026-12-10")
    a, b = _scored("2026-12-10_am", ["A", "B", "C"], 1), _scored("2026-12-11_am", ["A", "B", "C"], 2)
    el = {("2026-12-10_am", "exit"): {"A", "B", "C"}, ("2026-12-11_am", "exit"): {"A", "B", "C"}}
    want = float((a["ls_model"] - a["ls_market"]).mean())
    # only the 12-10 am run is logged; then the Monday run 2026-12-11_am is logged too: d_e comes from 2026-12-10_am
    for rows, runs in ((a, {"2026-12-10_am"}), (pd.concat([a, b], ignore_index=True), {"2026-12-10_am", "2026-12-11_am"})):
        out = promotion(rows, _vix("2026-12-11"), e0, runs=runs, eligible=el)
        ep = out["episodes"]
        assert len(ep) == 1 and ep[0]["run"] == "2026-12-10_am" and ep[0]["source"] == "next_morning_am", out
        assert ep[0]["n_names"] == 3 and abs(ep[0]["d"] - want) < 1e-12 and out["n_resolved"] == 1, out
    # the VIX series ends on the episode day (FRED posts a day late; the morning run exists): still found
    out = promotion(a, _vix("2026-12-10"), e0, runs={"2026-12-10_am"}, eligible=el)
    assert out["n_resolved"] == 1 and out["episodes"][0]["run"] == "2026-12-10_am", out
    # the pm run of the episode day was logged: it is the source even though only the am run has resolved rows
    el_pm = {**el, ("2026-12-10_pm", "exit"): {"A", "B"}}
    out = promotion(a, _vix("2026-12-11"), e0, runs={"2026-12-10_pm", "2026-12-10_am"}, eligible=el_pm)
    assert out["n_resolved"] == 0 and not out["episodes"], out
    assert out["pending"] == [{"episode": "2026-12-10", "source": "pm", "run": "2026-12-10_pm", "n_eligible": 2,
                               "n_resolved": 0, "n_void": 0}], out
    # partly resolved (1 of 4 eligible names): pending with counts only, no provisional d, not counted
    p1 = _scored("2026-12-10_pm", ["A"], 3)
    out = promotion(p1, _vix("2026-12-11"), e0, runs={"2026-12-10_pm"},
                    eligible={("2026-12-10_pm", "exit"): {"A", "B", "C", "D"}})
    assert out["n_resolved"] == 0 and len(out["pending"]) == 1 and "mean" not in out and not out["promoted"], out
    pe = out["pending"][0]
    assert (pe["n_resolved"], pe["n_eligible"]) == (1, 4) and "d" not in pe, pe
    # a resolved row of a name outside the eligible set (no market) never enters d_e
    extra = pd.concat([a, _scored("2026-12-10_am", ["Z"], 9).assign(ls_model=50.0)], ignore_index=True)
    out = promotion(extra, _vix("2026-12-11"), e0, runs={"2026-12-10_am"}, eligible=el)
    assert abs(out["episodes"][0]["d"] - want) < 1e-12 and out["episodes"][0]["n_names"] == 3, out
    return {"d_e": round(want, 6), "pending": pe}


def test_promotion_void_and_no_forecast():
    """A10: void forecasts complete an episode (d_e over the resolved names; void names listed); an episode whose
    eligible forecasts are all void, whose run has no eligible forecast, or with no logged run is 'no_forecast'."""
    from .scoreedge import promotion
    v = _vix("2026-12-11", spikes=(("2026-11-16", 30.0), ("2026-12-10", 31.0)))
    a = _scored("2026-12-10_am", ["A", "B"], 1)
    el = {("2026-12-10_am", "exit"): {"A", "B", "C"}, ("2026-11-16_pm", "exit"): set()}
    out = promotion(a, v, pd.Timestamp("2026-11-02"), runs={"2026-12-10_am", "2026-11-16_pm"}, eligible=el,
                    void={("2026-12-10_am", "exit"): {"C"}})
    ep = out["episodes"]
    assert len(ep) == 1 and ep[0]["n_names"] == 2 and ep[0]["n_void"] == 1 and ep[0]["void"] == ["C"], out
    assert abs(ep[0]["d"] - float((a["ls_model"] - a["ls_market"]).mean())) < 1e-12
    assert out["no_forecast"] == [{"episode": "2026-11-16", "source": "pm", "run": "2026-11-16_pm",
                                   "reason": "no eligible forecast in the run"}], out
    out = promotion(a.iloc[:0], v, pd.Timestamp("2026-11-02"), runs={"2026-12-10_am"}, eligible=el,
                    void={("2026-12-10_am", "exit"): {"A", "B", "C"}})
    nf = {x["episode"]: x for x in out["no_forecast"]}
    assert nf["2026-11-16"]["reason"] == "no run logged" and nf["2026-11-16"]["looked_for"] == ["2026-11-16_pm", "2026-11-16_am"]
    assert nf["2026-12-10"]["reason"] == "every eligible forecast is void" and out["n_resolved"] == 0, out
    # an empty rows frame (nothing resolved anywhere) lists the episode as pending
    out = promotion(pd.DataFrame(), v, pd.Timestamp("2026-12-01"), runs={"2026-12-10_am"}, eligible=el)
    assert out["pending"][0]["n_resolved"] == 0 and out["pending"][0]["n_eligible"] == 3, out
    return {"no_forecast": sorted(nf)}


def _run_csv(path: Path, run: str, rows: list) -> Path:
    t = pd.DataFrame(rows)
    t.insert(0, "run", run)
    t.insert(1, "origin", run[:10])
    t.to_csv(path, index=False)
    return path


def _exit_rows(name, exit_day, p=(0.3, 0.3, 0.4), q=(0.25, 0.35, 0.40), asof="2026-12-11 06:36"):
    return [{"asof_ny": asof, "section": "exit", "key": name, "event": ev, "horizon_sessions": 1, "S0": 100.0,
             "exit_day": exit_day, "model": pp, "market": qq, "owner": np.nan, "other": np.nan,
             "market_method": "rnfhs" if np.isfinite(qq) else "none"}
            for ev, pp, qq in zip(("target", "stop", "time"), p, q)]


def test_eligible_counts():
    """A10: eligible forecasts are read from the logged file only: exit names with a numeric model and market for all
    of target, stop and time; pressure rows with both (the same event on two venues counts twice)."""
    import tempfile
    from .scoreedge import eligible_counts, eligible_keys
    with tempfile.TemporaryDirectory() as td:
        rows = (_exit_rows("A", "2026-12-11") + _exit_rows("B", "2026-12-11", q=(0.2, np.nan, 0.5))
                + _exit_rows("C", "2026-12-11")[:2])
        pr = {"asof_ny": "2026-12-11 06:36", "section": "pressure", "key": "ust2y_par", "event": "touch_ge_4.90",
              "horizon_sessions": 14, "exit_day": "2026-12-31", "model": 0.1, "market": 0.2}
        rows += [dict(pr, market_method="polymarket_1"), dict(pr, market_method="kalshi_X"),
                 dict(pr, event="touch_ge_5.00", market=np.nan, market_method="none")]
        fn = _run_csv(Path(td) / "2026-12-10_am.csv", "2026-12-10_am", rows)
        c, k = eligible_counts([fn]), eligible_keys([fn])
    assert c == {("2026-12-10_am", "exit"): 1, ("2026-12-10_am", "pressure"): 2}, c
    assert k[("2026-12-10_am", "exit")] == {"A"}
    assert k[("2026-12-10_am", "pressure")] == {"ust2y_par|touch_ge_4.90|h14|polymarket_1",
                                                 "ust2y_par|touch_ge_4.90|h14|kalshi_X"}
    return c


def _bar_frame(rows):
    b = pd.DataFrame(rows, columns=["date", "ticker", "open", "high", "low", "close"])
    b["date"] = pd.to_datetime(b["date"])
    b["adj_close"], b["volume"] = b["close"], 1e6
    return b


def test_void_rule_and_x3_exit_day():
    """A10: the void rule (an unresolved bar-resolved row with no official bar on its resolving day, or on its origin,
    or none at all, once 5 completed sessions follow that day; read from which bars exist only), and x3 rows resolving
    from the bar dated their exit_day (M2), never from a later bar; a row resolved early stays resolved."""
    import tempfile
    from .scoreedge import score_run
    days = ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    flat = lambda t, skip=(): [(d, t, 100, 101, 99, 100) for d in days if d not in skip]
    bars = _bar_frame(flat("A") + flat("B", skip=("2026-12-11",)) + flat("D", skip=("2026-12-10",))
                      + flat("E", skip=("2026-12-17",))
                      + [(d, "F", 100, 125 if d == "2026-12-11" else 101, 99, 100) for d in days if d != "2026-12-14"])
    with tempfile.TemporaryDirectory() as td:
        rows = (_exit_rows("A", "2026-12-11") + _exit_rows("B", "2026-12-11") + _exit_rows("C", "2026-12-11")
                + _exit_rows("D", "2026-12-11") + _exit_rows("E", "2026-12-17") + _exit_rows("F", "2026-12-14"))
        for nm in ("A", "B"):
            rows += [{"asof_ny": "2026-12-11 06:36", "section": "drop", "key": nm, "event": "x3_next_session",
                      "horizon_sessions": 1, "exit_day": "2026-12-11", "model": 0.02, "market": 0.01, "other": np.nan},
                     {"asof_ny": "2026-12-11 06:36", "section": "drop", "key": nm, "event": "front_close_le_level",
                      "horizon_sessions": 6, "exit_day": "2026-12-18" if nm == "A" else "2026-12-11", "model": 0.05,
                      "market": 0.04, "other": np.nan}]
        fn = _run_csv(Path(td) / "2026-12-10_am.csv", "2026-12-10_am", rows)
        pd.DataFrame([{"name": "A", "sig_mad": 0.02, "S0": 100.0, "front_expiry": "2026-12-18", "front_level": 90.0},
                      {"name": "B", "sig_mad": 0.02, "S0": 100.0, "front_expiry": "2026-12-11", "front_level": 90.0}]
                     ).to_csv(Path(td) / "2026-12-10_am.wide.csv", index=False)
        void = []
        out = score_run(fn, bars, bars["date"].max(), void=void)
        got = {(r["key"], r["event"]): r["y"] for r in out}
        vd = {(v["key"], v["event"]): v["cause"] for v in void}
        assert got == {("A", "exit3"): 2, ("F", "exit3"): 0, ("A", "x3_next_session"): 0,
                       ("A", "front_close_le_level"): 0}, got
        assert vd == {("B", "exit3"): "no_bar_on_exit_day", ("C", "exit3"): "no_bars", ("D", "exit3"): "no_origin_bar",
                      ("B", "x3_next_session"): "no_bar_on_exit_day",
                      ("B", "front_close_le_level"): "no_bar_on_exit_day"}, vd
        # fewer than 5 completed sessions after the resolving day: not void yet (it can still resolve); a name with no
        # origin bar (or no bars) can never resolve and is void 5 completed sessions after the origin (A10 fixer)
        void2 = []
        short = bars[bars["date"] <= "2026-12-17"]
        score_run(fn, short, short["date"].max(), void=void2)
        assert {(v["key"], v["cause"]) for v in void2} == {("C", "no_bars"), ("D", "no_origin_bar")}, void2
        void3 = []
        shorter = bars[bars["date"] <= "2026-12-16"]
        score_run(fn, shorter, shorter["date"].max(), void=void3)
        assert void3 == [], void3
        # without a void list the scorer behaves as before for the resolved rows
        assert {(r["key"], r["event"]) for r in score_run(fn, bars, bars["date"].max())} == set(got)
        # M2: the x3 row names 12-11; with 12-11's bar missing the 12-14 bar (a 3-sigma drop) must not resolve it
        x3 = [{"asof_ny": "2026-12-11 06:36", "section": "drop", "key": "ZZ", "event": "x3_next_session",
               "horizon_sessions": 1, "exit_day": "2026-12-11", "model": 0.05, "market": 0.02, "other": np.nan}]
        f2 = _run_csv(Path(td) / "2026-12-10_pm.csv", "2026-12-10_pm", x3)
        pd.DataFrame([{"name": "ZZ", "sig_mad": 0.03, "S0": 100.0, "front_expiry": np.nan, "front_level": np.nan}]
                     ).to_csv(Path(td) / "2026-12-10_pm.wide.csv", index=False)
        miss = _bar_frame([("2026-12-10", "ZZ", 100, 101, 99, 100), ("2026-12-14", "ZZ", 95, 96, 80, 90)])
        have = _bar_frame([("2026-12-10", "ZZ", 100, 101, 99, 100), ("2026-12-11", "ZZ", 100, 101, 99.5, 100),
                           ("2026-12-14", "ZZ", 95, 96, 80, 90)])
        assert [r["y"] for r in score_run(f2, miss, None)] == []
        assert [r["y"] for r in score_run(f2, have, None)] == [0]
        # a row logged before A9 (no exit_day) still resolves on the first bar after its origin
        _run_csv(f2, "2026-12-10_pm", [dict(x3[0], exit_day=np.nan)])
        assert [r["y"] for r in score_run(f2, miss, None)] == [1]
    return {"resolved": len(got), "void": sorted(f"{k[0]}:{k[1]}:{c}" for k, c in vd.items())}


def test_void_without_origin_bar_counts_from_origin():
    """A10 fixer (V1's R3 concern): a row whose name has no official bar on its origin, or no bars at all, can never
    resolve; it is void once 5 completed sessions follow the origin, not 5 after an exit day months away (its episode
    would stay pending until then). A row with an origin bar still waits for 5 sessions after its exit day."""
    import tempfile
    from .scoreedge import score_run
    days = ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"]
    flat = lambda t, skip=(): [(d, t, 100, 101, 99, 100) for d in days if d not in skip]
    bars = _bar_frame(flat("A") + flat("D", skip=("2026-12-10",)))
    with tempfile.TemporaryDirectory() as td:
        rows = _exit_rows("A", "2027-03-05") + _exit_rows("C", "2027-03-05") + _exit_rows("D", "2027-03-05")
        fn = _run_csv(Path(td) / "2026-12-10_am.csv", "2026-12-10_am", rows)
        void = []
        assert score_run(fn, bars, bars["date"].max(), void=void) == []
        vd = {v["key"]: v["cause"] for v in void}
        assert vd == {"C": "no_bars", "D": "no_origin_bar"}, vd           # A (origin bar present) still pending
        # 4 completed sessions after the origin: not yet
        void2 = []
        score_run(fn, bars[bars["date"] <= "2026-12-16"], None, void=void2)
        assert void2 == [], void2
    return vd


def test_promotion_duplicate_rows_with_marks():
    """A10 fixer (V1's R3 nit): a forecast scored twice in one run counts once, and the react-inside marks stay
    aligned with the de-duplicated rows (before, the mark mask kept the duplicate and no longer matched the rows)."""
    from .scoreedge import promotion
    e0 = pd.Timestamp("2026-12-01")
    a = _scored("2026-12-10_am", ["A", "B", "C"], 1)
    dup = pd.concat([a, a.iloc[[0]].assign(ls_model=99.0)], ignore_index=True)
    el = {("2026-12-10_am", "exit"): {"A", "B", "C"}}
    out = promotion(dup, _vix("2026-12-11"), e0, runs={"2026-12-10_am"}, eligible=el,
                    marks={("2026-12-10_am", "exit"): {"B"}})
    ep = out["episodes"][0]
    d = (a["ls_model"] - a["ls_market"]).to_numpy()
    assert ep["n_names"] == 3 and abs(ep["d"] - d.mean()) < 1e-12, ep
    assert ep["n_react_inside"] == 1 and abs(ep["d_without_react_inside"] - d[[0, 2]].mean()) < 1e-12, ep
    return {"d": round(ep["d"], 6), "d_without": round(ep["d_without_react_inside"], 6)}


def test_b1s_scored_beside_model():
    """A10 (B1S, reported only): the wide file's b1s_target/b1s_stop/b1s_time are scored like the model ('b1s'); a
    run without them scores exactly as before (no b1s fields)."""
    import tempfile
    from .scoreedge import cat_scores, score_run
    bars = _bar_frame([("2026-12-10", "A", 100, 101, 99, 100), ("2026-12-11", "A", 101, 121, 100, 118)])
    with tempfile.TemporaryDirectory() as td:
        fn = _run_csv(Path(td) / "2026-12-10_am.csv", "2026-12-10_am", _exit_rows("A", "2026-12-11"))
        base = score_run(fn, bars, None)
        pd.DataFrame([{"name": "A", "sig_mad": 0.02, "S0": 100.0, "b1s_target": 0.2, "b1s_stop": 0.1,
                       "b1s_time": 0.7}]).to_csv(Path(td) / "2026-12-10_am.wide.csv", index=False)
        with_b1s = score_run(fn, bars, None)
    assert "ls_b1s" not in base[0] and with_b1s[0]["y"] == 0
    ls, br = cat_scores(np.array([0.2, 0.1, 0.7]), 0)
    assert with_b1s[0]["ls_b1s"] == ls and with_b1s[0]["br_b1s"] == br
    assert str(sorted((k, v) for k, v in with_b1s[0].items() if not k.endswith("_b1s"))) == str(sorted(base[0].items()))
    return {"ls_b1s": round(ls, 6)}


def _stub_vix_sources(cboe=None, fred=None, calls=None):
    """Replace pressdata.cboe and pressdata.fred (no network); a value that is an exception is raised."""
    from . import pressdata as pdx
    old = pdx.cboe, pdx.fred

    def make(x, nm):
        def f(name, max_age_h=None, **kw):
            if calls is not None:
                calls.append((nm, name, max_age_h))
            if isinstance(x, Exception):
                raise x
            return x.copy()
        return f
    pdx.cboe, pdx.fred = make(cboe, "cboe"), make(fred, "fred")
    return old


def test_vix_closes():
    """A10 (R2/MISSED-1): Cboe's closes are primary, FRED VIXCLS fills only dates Cboe lacks (Cboe wins on shared
    dates), NYSE sessions only, cut at the last completed session; either source may fail; stale when the closes end
    before the cutoff; refresh=False reads the caches as they are."""
    from . import pressdata as pdx
    from .scoreedge import vix_closes
    sess = _sessions("2026-09-01", "2026-12-11")
    hole, thanks, cut = pd.Timestamp("2026-11-18"), pd.Timestamp("2026-11-26"), pd.Timestamp("2026-12-10")
    cb = pd.Series(20.0, index=sess).drop(hole)
    cb[thanks] = 99.0                                        # a non-session date in the file (Thanksgiving)
    cb = cb.sort_index()
    fr = pd.Series(21.0, index=sess[sess <= "2026-12-09"])
    calls = []
    old = _stub_vix_sources(cb, fr, calls)
    try:
        v, info = vix_closes(cutoff=cut)
        assert thanks not in v.index and v.index.max() == cut and float(v[hole]) == 21.0
        assert float(v.drop(hole).max()) == 20.0 and float(v.drop(hole).min()) == 20.0        # Cboe wins where both
        assert info["cboe_VIX"] == {"last": "2026-12-11"} and info["fred_VIXCLS"] == {"last": "2026-12-09"}
        assert info["fred_filled"] == {"n": 1, "last": ["2026-11-18"]} and info["non_session_dates_dropped"] == 1
        assert info["used_through"] == "2026-12-10" and info["cutoff"] == "2026-12-10" and info["stale"] is False
        assert [c[2] for c in calls] == [None, None]
        # Cboe down: FRED alone (through 12-09) leaves the tracker a session short, which the record says
        _stub_vix_sources(RuntimeError("cboe down"), fr)
        v2, i2 = vix_closes(cutoff=cut)
        assert i2["cboe_VIX"]["error"].startswith("RuntimeError") and v2.index.max() == pd.Timestamp("2026-12-09")
        assert i2["stale"] is True and i2["used_through"] == "2026-12-09"
        # FRED down: Cboe alone serves
        _stub_vix_sources(cb, ValueError("fred down"))
        v3, i3 = vix_closes(cutoff=cut)
        assert i3["fred_VIXCLS"]["error"].startswith("ValueError") and i3["stale"] is False and hole not in v3.index
        # both down: an empty series, stale, and no exception
        _stub_vix_sources(RuntimeError("x"), RuntimeError("y"))
        v4, i4 = vix_closes(cutoff=cut)
        assert v4.empty and i4["used_through"] is None and i4["stale"] is True
        # refresh=False: the cached files are read whatever their age
        calls.clear()
        _stub_vix_sources(cb, fr, calls)
        vix_closes(cutoff=cut, refresh=False)
        assert [c[2] for c in calls] == [math.inf, math.inf] and calls[0][:2] == ("cboe", "VIX")
    finally:
        pdx.cboe, pdx.fred = old
    return {"used_through": info["used_through"], "fred_filled": info["fred_filled"]}


def test_scoreedge_main_end_to_end():
    """A10: main() on a synthetic 2026-12-10_am run (A target, B stop, C time on 12-11) with the VIX sources stubbed:
    the 12-10 episode is scored from 2026-12-10_am; before the outcome it is pending with its counts; the summary
    carries vix_source, eligible counts, void, warnings and b1s beside the model (never in the tracker)."""
    import shutil
    import tempfile
    from . import pressdata as pdx, pressres, scoreedge, scorex
    tmp = Path(tempfile.mkdtemp())
    runs, scores = tmp / "runs", tmp / "scores"
    runs.mkdir()
    rows = []
    for nm in ("A", "B", "C"):
        rows += _exit_rows(nm, "2026-12-11")
    _run_csv(runs / "2026-12-10_am.csv", "2026-12-10_am", rows)
    pd.DataFrame([{"name": nm, "sig_mad": 0.02, "S0": 100.0, "b1s_target": 0.2, "b1s_stop": 0.2, "b1s_time": 0.6}
                  for nm in ("A", "B", "C")]).to_csv(runs / "2026-12-10_am.wide.csv", index=False)
    bars = _bar_frame([("2026-12-10", "A", 100, 101, 99, 100), ("2026-12-11", "A", 101, 121, 100, 118),
                       ("2026-12-10", "B", 100, 101, 99, 100), ("2026-12-11", "B", 99, 99, 83, 84),
                       ("2026-12-10", "C", 100, 101, 99, 100), ("2026-12-11", "C", 100, 102, 99, 101)])
    b_all, b_pre = tmp / "bars.parquet", tmp / "bars_pre.parquet"
    bars.to_parquet(b_all, index=False)
    bars[bars["date"] <= "2026-12-10"].to_parquet(b_pre, index=False)
    cboe_v = _vix("2026-12-11")
    cboe_v[pd.Timestamp("2026-11-26")] = 40.0                     # a stray non-session close: never counted
    fred_v = _vix("2026-12-09")
    old = (pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES)
    try:
        _stub_vix_sources(cboe_v.sort_index(), fred_v)
        pressres.complete_through = lambda now=None: pd.Timestamp("2026-12-11")
        scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES = scores, runs, scores
        scoreedge.main(["--bars", str(b_all)])
        s = json.load(open(scores / "summary.json"))
        p = s["promotion"]
        assert s["n_resolved"] == 3 and p["n_resolved"] == 1 and not p["pending"], p
        ep = p["episodes"][0]
        assert (ep["episode"], ep["source"], ep["run"], ep["n_eligible"], ep["n_resolved"], ep["n_names"]) == \
            ("2026-12-10", "next_morning_am", "2026-12-10_am", 3, 3, 3), ep
        want = np.mean([scoreedge.cat_scores(np.array([0.3, 0.3, 0.4]), y)[0]
                        - scoreedge.cat_scores(np.array([0.25, 0.35, 0.40]), y)[0] for y in (0, 1, 2)])
        assert abs(ep["d"] - want) < 1e-12, (ep, want)
        vs = s["vix_source"]
        assert vs["cboe_VIX"]["last"] == "2026-12-11" and vs["fred_VIXCLS"]["last"] == "2026-12-09"
        assert vs["used_through"] == "2026-12-11" and vs["stale"] is False and s["warnings"] == []
        assert s["eligible_forecasts"] == {"2026-12-10_am:exit": 3, "2026-12-10_am:pressure": 0}
        assert "b1s" in s["exit:exit3"]["logscore"] and s["exit:exit3"]["b1s_minus_model_logscore"]["n"] == 3
        assert s["void"]["n"] == 0
        # before the outcome: nothing resolved, the episode listed as pending with its counts and no d
        scoreedge.main(["--bars", str(b_pre)])
        s = json.load(open(scores / "summary.json"))
        assert s["n_resolved"] == 0 and s["promotion"]["episodes"] == []
        assert s["promotion"]["pending"] == [{"episode": "2026-12-10", "source": "next_morning_am", "run": "2026-12-10_am",
                                              "n_eligible": 3, "n_resolved": 0, "n_void": 0}], s["promotion"]
        # Cboe down and FRED a day late: the tracker cannot see 12-10 and says so
        _stub_vix_sources(RuntimeError("cboe down"), fred_v)
        scoreedge.main(["--bars", str(b_all)])
        s = json.load(open(scores / "summary.json"))
        assert s["vix_source"]["stale"] is True and s["warnings"] == ["vix_source_stale"]
        assert s["promotion"]["episodes"] == [] and s["promotion"]["pending"] == []
    finally:
        pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"episode": ep["episode"], "run": ep["run"], "d": round(ep["d"], 6)}


def test_callres_hook():
    """A10: research/edge/callres.py's resolve_call_rows(rows, archive_dir), when the module exists, gets the logged
    call rows and its result is reported apart (never scored for promotion); without the module nothing changes; a
    failure inside it is reported, not raised."""
    import sys
    import tempfile
    import types
    from . import scoreedge
    name = "research.edge.callres"
    saved = sys.modules.get(name, "absent")
    old_scores = scoreedge.SCORES
    seen = {}
    try:
        with tempfile.TemporaryDirectory() as td:
            fn = _run_csv(Path(td) / "2026-12-10_am.csv", "2026-12-10_am",
                          _exit_rows("A", "2026-12-11") + [{"section": "call", "key": "SMH", "event": "call_x",
                                                            "model": 0.1, "market": 0.2}])
            sys.modules[name] = None                      # behaves as an absent module
            assert scoreedge.call_rows_informational([fn]) is None
            m = types.ModuleType(name)

            def resolve_call_rows(rows, archive_dir):
                seen.update(n=len(rows), archive=Path(archive_dir).name)
                return pd.DataFrame([{"key": "SMH", "event": "call_x", "y": 1}])
            m.resolve_call_rows = resolve_call_rows
            sys.modules[name] = m
            scoreedge.SCORES = Path(td)
            out = scoreedge.call_rows_informational([fn])
            assert out["scored_for_promotion"] is False and out["n_call_rows"] == 1 and out["n_resolved_rows"] == 1
            assert seen == {"n": 1, "archive": "chains"} and (Path(td) / "rows_call_informational.csv").exists()

            def broken(rows, archive_dir):
                raise KeyError("no quotes")
            m.resolve_call_rows = broken
            assert scoreedge.call_rows_informational([fn])["error"].startswith("KeyError")
    finally:
        scoreedge.SCORES = old_scores
        if saved == "absent":
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved
    return {"call_rows_seen": seen["n"]}


def test_regime_label():
    """A10: edgerun.regime_label is section 10's proxy on the scorer's series: ratio to the prior-50 mean, selloff at
    >= 1.25, first day when the previous selloff day is > 5 sessions earlier; a pm origin (close not known yet) gets
    the close that would make it a selloff day; never raises."""
    from . import edgerun, scoreedge
    v = _vix("2026-12-10", spikes=(("2026-11-16", 30.0), ("2026-11-17", 27.0), ("2026-12-10", 31.0)))
    info = {"stale": False, "used_through": "2026-12-10"}
    days, firsts = scoreedge.selloff_days(v)
    out = {}
    for d in ("2026-11-16", "2026-11-17", "2026-12-09", "2026-12-10"):
        t0 = pd.Timestamp(d)
        r = edgerun.regime_label(t0, v, info)
        base = float(v[v.index < t0].iloc[-50:].mean())
        assert r["status"] == "ok" and abs(r["ratio"] - float(v[t0]) / base) < 1e-12, r
        assert (r["label"] == "selloff") == (t0 in days) and r["episode_first_day"] == (t0 in firsts), r
        out[d] = (r["label"], r["episode_first_day"])
    assert out == {"2026-11-16": ("selloff", True), "2026-11-17": ("selloff", False), "2026-12-09": ("ordinary", False),
                   "2026-12-10": ("selloff", True)}, out
    r = edgerun.regime_label(pd.Timestamp("2026-12-10"), v, info)
    assert r["previous_selloff_day"] == "2026-11-17" and r["sessions_since_previous_selloff"] == 16 and r["vix_source"] == info
    pm = edgerun.regime_label(pd.Timestamp("2026-12-11"), v, info)
    assert pm["status"] == "origin_vix_missing" and pm["last_vix_date"] == "2026-12-10"
    assert abs(pm["selloff_if_close_at_or_above"] - 1.25 * float(v.iloc[-50:].mean())) < 1e-12
    assert pm["episode_first_day_if_selloff"] is False and pm["sessions_since_previous_selloff"] == 1
    stale = edgerun.regime_label(pd.Timestamp("2026-12-11"), v[v.index <= "2026-12-08"], info)
    assert stale["status"] == "origin_vix_missing" and "selloff_if_close_at_or_above" not in stale
    old = scoreedge.vix_closes
    try:
        def boom(*a, **k):
            raise RuntimeError("no series")
        scoreedge.vix_closes = boom
        assert edgerun.regime_label(pd.Timestamp("2026-12-10"))["status"] == "error:RuntimeError"
    finally:
        scoreedge.vix_closes = old
    return {"2026-12-10_ratio": round(r["ratio"], 4), "pm_threshold": round(pm["selloff_if_close_at_or_above"], 3)}


def test_run_warnings():
    """A10: run.json warnings: spy_q_error when the pressure part's SPY market branch did not price (its manifest, else
    its rows), vix_source_stale from the regime label's series record, part_not_included:<part>."""
    from . import edgerun
    m_q = {"spy": {"flags": ["close_from_intraday", "spy_q_error:RuntimeError:not_in_replay"]}, "flags": []}
    m_s = {"flags": ["gauge_error:x", "spy_error:KeyError:no origin bar"]}
    rows = pd.DataFrame({"key": ["spy", "c9", "credit"], "flags": ["q_error:empty expiry list", np.nan, np.nan]})
    clean = pd.DataFrame({"key": ["spy"], "flags": ["wide_book:0.70/0.94"]})
    assert edgerun.spy_q_failure(m_q, None) == "spy_q_error:RuntimeError:not_in_replay"
    assert edgerun.spy_q_failure(m_s, None) == "spy_error:KeyError:no origin bar"
    assert edgerun.spy_q_failure(None, rows) == "rows:q_error:empty expiry list"
    assert edgerun.spy_q_failure({"spy": {"flags": []}, "flags": []}, clean) == ""
    man = {"parts": {"live": {"included": True, "rc": 0}, "pressure": {"included": True, "rc": 0},
                     "supply": {"included": False, "rc": 1}},
           "regime": {"vix_source": {"stale": True, "used_through": "2026-12-09", "cutoff": "2026-12-10"}}}
    codes, detail = edgerun.run_warnings(man, ("live", "pressure", "supply"), m_q, None)
    assert codes == ["part_not_included:supply", "spy_q_error", "vix_source_stale"], codes
    assert detail["vix_source_stale"] == "VIX closes used through 2026-12-09, last completed session 2026-12-10"
    man["regime"]["vix_source"]["stale"] = False
    man["parts"]["pressure"] = {"included": False, "rc": "terminated_at_deadline"}
    codes, _ = edgerun.run_warnings(man, ("live", "pressure", "supply"), m_q, rows)
    assert codes == ["part_not_included:pressure", "part_not_included:supply"], codes
    return {"codes": codes}


def test_run_manifest_regime_and_warnings():
    """A10: edgerun.run() writes regime and warnings into <run>.run.json (parts stubbed, no subprocess, no network) and
    leaves the run file as the parts wrote it."""
    import shutil
    import tempfile
    from . import edgerun, live, scoreedge, snapshot
    tmp = Path(tempfile.mkdtemp())
    old = (edgerun.ROOT, edgerun.RUNS, edgerun.LOGS, edgerun._start, live.run_origin, snapshot.usable, scoreedge.vix_closes)
    t0 = pd.Timestamp("2026-12-10")

    class Done:
        def poll(self):
            return 0
    try:
        edgerun.ROOT, edgerun.RUNS, edgerun.LOGS = tmp, tmp / "runs", tmp / "logs"
        edgerun.RUNS.mkdir()
        edgerun.LOGS.mkdir()

        def fake_start(part, args, run_id):
            assert part == "pressure"
            pd.DataFrame([{"section": "pressure", "key": "spy", "event": "close_le_701.18", "horizon_sessions": 1,
                           "model": 0.1, "market": np.nan, "flags": "q_error:not_in_replay"}]
                         ).to_csv(edgerun.RUNS / f"{run_id}.pressure.csv", index=False)
            json.dump({"spy": {"flags": ["spy_q_error:RuntimeError:not_in_replay"]}, "flags": []},
                      open(edgerun.RUNS / f"{run_id}.pressure.manifest.json", "w"))
            lf = edgerun.LOGS / f"{run_id}_{part}.log"
            lf.write_text("")
            return Done(), lf
        edgerun._start = fake_start
        live.run_origin = lambda run, now: t0
        snapshot.usable = lambda d: (False, "test")
        scoreedge.vix_closes = lambda cutoff=None, refresh=True: (_vix("2026-12-10"),
                                                                 {"stale": True, "used_through": "2026-12-09",
                                                                  "cutoff": "2026-12-10"})
        out = edgerun.run("am", tag="t", parts=("pressure",))
        man = json.load(open(edgerun.RUNS / "2026-12-10_am_t.run.json"))
        assert man["regime"]["status"] == "ok" and man["regime"]["label"] == "selloff" and man["regime"]["episode_first_day"]
        assert man["warnings"] == ["spy_q_error", "vix_source_stale"], man["warnings"]
        assert man["warnings_detail"]["spy_q_error"] == "spy_q_error:RuntimeError:not_in_replay"
        t = pd.read_csv(out)
        assert list(t.columns[:len(edgerun.COLS)]) == edgerun.COLS and len(t) == 1
    finally:
        (edgerun.ROOT, edgerun.RUNS, edgerun.LOGS, edgerun._start, live.run_origin, snapshot.usable,
         scoreedge.vix_closes) = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"warnings": man["warnings"], "regime": man["regime"]["label"]}


def test_betas_exact_fit():
    """A10 (EX5): an exact fit (SPY on itself, zero residual) gets the OLS beta instead of inf/inf = NaN; any beta with a
    positive, finite sampling variance is the same number as before (the shrinkage formula, bit for bit)."""
    from . import evalp
    T = 64
    dates = pd.bdate_range("2023-01-02", periods=T)
    k = np.random.default_rng(3).integers(-40, 41, T)
    spy = k / 1024.0                                           # dyadic returns: the regression of SPY on itself is exact
    aaa = 1.3 * spy + np.random.default_rng(4).normal(0, 0.01, T)
    p = SimpleNamespace(dates=dates, names=["SPY", "AAA"], r=np.column_stack([spy, aaa]), earn=np.zeros((T, 2), bool))
    b = evalp.betas(p, pd.Series(spy, index=dates), dates[0], dates[-1])

    def old_formula(y):
        x = spy
        vx = np.var(x)
        bh = np.cov(x, y, bias=True)[0, 1] / vx
        se2 = np.var(y - y.mean() - bh * (x - x.mean())) / (vx * T)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float((bh / se2 + 1.0 / evalp.BETA_PRIOR_SD ** 2) / (1 / se2 + 1 / evalp.BETA_PRIOR_SD ** 2)), se2
    old_spy, se2_spy = old_formula(spy)
    old_aaa, se2_aaa = old_formula(aaa)
    assert se2_spy == 0.0 and math.isnan(old_spy)              # the defect, as A4 ran it
    assert b["SPY"] == 1.0 and b["AAA"] == old_aaa and se2_aaa > 0, b
    return {"SPY": b["SPY"], "AAA": round(b["AAA"], 6)}


def test_a4_restatement_helpers():
    """A10: the restatement's episode statistic (n, mean, t, the same without the most influential episode) and
    MISSED-2's split (SPY on VIX3M vs the 30-day-index rows; episode days vs the other dates)."""
    from . import evalp
    eps = [{"date": f"2024-0{i + 1}-01", "d": x} for i, x in enumerate((0.1, 0.2, 0.15, -0.9))]
    s = evalp._ep_stats(eps)
    x = np.array([0.1, 0.2, 0.15, -0.9])
    assert s["n"] == 4 and abs(s["mean"] - x.mean()) < 1e-12 and s["most_influential"] == "2024-04-01"
    assert abs(s["t"] - x.mean() / (x.std(ddof=1) / 2)) < 1e-12 and abs(s["mean_without_most_influential"] - 0.15) < 1e-12
    xr = x[:3]
    assert abs(s["t_without_most_influential"] - xr.mean() / (xr.std(ddof=1) / math.sqrt(3))) < 1e-12
    d = pd.DataFrame({"date": pd.to_datetime(["2024-01-02"] * 2 + ["2024-01-03"] * 2), "name": ["SPY", "AAPL"] * 2,
                      "outcome": [2, 2, 0, 2]})
    for m, pr in (("b1", (0.1, 0.1, 0.8)), ("iv", (0.2, 0.2, 0.6))):
        for c, x in zip(("target", "stop", "time"), pr):
            d[f"{m}_{c}"] = x
    sp = evalp._a4_split(d, [pd.Timestamp("2024-01-02")], "b1")
    e = sp["episode_first_days"]
    assert e["n_days"] == 1 and e["n_rows"] == 2 and e["outcomes"] == {"target": 0, "stop": 0, "time": 2}
    assert abs(e["by_index"]["SPY (B0_IV on VIX3M)"]["mean"] - (math.log(0.8) - math.log(0.6))) < 1e-12
    assert abs(sp["other_dates"]["by_index"]["SPY (B0_IV on VIX3M)"]["mean"] - math.log(0.5)) < 1e-12
    assert abs(sp["other_dates"]["by_index"]["30-day index rows"]["mean"] - (math.log(0.8) - math.log(0.6))) < 1e-12
    return {"t": round(s["t"], 4)}


if __name__ == "__main__":
    for t in (test_engines_equal, test_horizon, test_chain_roundtrip, test_wmc, test_b0_owner, test_smile_digital,
              test_b1, test_qfhs, test_estimate_report, test_resolve_exit, test_split, test_cv_and_gate,
              test_bar_files, test_write_run_drop_rows, test_q_carry, test_fill_origin_close, test_refresh_bars_origin,
              test_promotion_source_run, test_promotion_void_and_no_forecast, test_eligible_counts,
              test_void_rule_and_x3_exit_day, test_void_without_origin_bar_counts_from_origin,
              test_promotion_duplicate_rows_with_marks, test_b1s_scored_beside_model, test_vix_closes,
              test_scoreedge_main_end_to_end,
              test_callres_hook, test_regime_label, test_run_warnings, test_run_manifest_regime_and_warnings,
              test_betas_exact_fit, test_a4_restatement_helpers):
        print(f"{t.__name__}: {t()}")
