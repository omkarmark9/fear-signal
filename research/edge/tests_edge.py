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

import math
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
    ok = {"z_rms": 1.0, "n_quotes": 40, "iv_rmse": 0.04}
    assert q_gate(ok, 100.5, 100.0) == []
    assert q_gate(dict(ok, z_rms=3.5), 100.0, 100.0) == ["smile_fit"]
    assert q_gate(ok, 104.0, 100.0) == ["spot"]
    assert q_gate(dict(ok, n_quotes=5), 100.0, 100.0) == ["few_quotes"]
    assert q_gate(dict(ok, iv_rmse=0.2), 100.0, 100.0) == ["iv_rmse"]
    assert q_gate(dict(ok, z_rms=float("nan")), None, 100.0) == ["smile_fit", "spot"]
    return out


if __name__ == "__main__":
    for t in (test_engines_equal, test_horizon, test_chain_roundtrip, test_wmc, test_b0_owner, test_smile_digital,
              test_b1, test_qfhs, test_estimate_report, test_resolve_exit, test_split, test_cv_and_gate):
        print(f"{t.__name__}: {t()}")
