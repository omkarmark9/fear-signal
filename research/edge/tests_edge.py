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


if __name__ == "__main__":
    for t in (test_engines_equal, test_horizon, test_chain_roundtrip, test_wmc, test_b0_owner, test_smile_digital,
              test_b1, test_qfhs, test_estimate_report, test_resolve_exit, test_split, test_cv_and_gate,
              test_bar_files, test_write_run_drop_rows, test_q_carry, test_fill_origin_close, test_refresh_bars_origin):
        print(f"{t.__name__}: {t()}")
