"""LIVE_LETF 17 and 19.1 T21: the calibration study's gate arithmetic (G1 recalibration slopes and coverage, G2
block bootstrap, G4 identity), its origins, the DEV preview, G0's test runner, the freeze refusals, and the G3 timing
(slow). Synthetic data only."""
import json
import math
import time

import numpy as np
import pandas as pd
import pytest

import fy_calib as CAL
import fy_model as M
import fy_scoring as SC


def _logit(p):
    return np.log(p / (1 - p))


def test_logistic_recal_slopes():
    rng = np.random.default_rng(1)
    n = 40_000
    p = 1 / (1 + np.exp(-rng.normal(-1.0, 1.2, n)))
    y = rng.random(n) < p
    r = CAL.logistic_recal(p, y)
    assert abs(r["b"] - 1) <= 3 * r["se_b"] and abs(r["a"]) < 0.05
    assert r["n"] == n and r["events"] == int(y.sum())
    # over-confident forecasts (logit doubled) -> slope about 1/2
    q = 1 / (1 + np.exp(-2 * _logit(p)))
    r2 = CAL.logistic_recal(q, y)
    assert abs(r2["b"] - 0.5) <= 3 * r2["se_b"]
    # rows outside [1e-4, 1 - 1e-4] are left out; too few rows or one class -> no slope
    r3 = CAL.logistic_recal(np.r_[p[:1000], [1e-6] * 10], np.r_[y[:1000], [True] * 10])
    assert r3["n"] == 1000
    assert CAL.logistic_recal(p[:40], y[:40])["b"] is None
    assert CAL.logistic_recal(p[:500], np.zeros(500, bool))["b"] is None
    # complete separation in a small sample: no slope, no exception
    sep = CAL.logistic_recal(np.linspace(0.01, 0.99, 100), np.linspace(0.01, 0.99, 100) > 0.5)
    assert sep["b"] is None and "note" in sep


def test_coverage():
    R = np.array([0.0, 0.1, -0.2, 0.3, np.nan])
    lo = np.array([-0.1, 0.1, -0.1, -0.1, -0.1])
    hi = np.array([0.1, 0.2, 0.1, 0.2, 0.1])
    c = CAL.coverage(R, lo, hi)
    assert c["n"] == 4 and c["coverage"] == pytest.approx(0.5)
    assert c["below"] == pytest.approx(0.25) and c["above"] == pytest.approx(0.25)
    assert CAL.coverage(np.array([np.nan]), lo[:1], hi[:1])["coverage"] is None


def _rows(n, rng, eng_scale=1.0):
    """Synthetic resolved rows of the three gate exits and hold rows: outcomes drawn from the forecasts."""
    out = []
    for H in (5, 10, 30):
        p_tp = 1 / (1 + np.exp(-rng.normal(-1.5, 1.0, n)))
        p_st = (1 - p_tp) / (1 + np.exp(-rng.normal(-1.0, 0.8, n)))
        u = rng.random(n)
        cat = np.where(u < p_tp, 0, np.where(u < p_tp + p_st, 1, 2))
        out.append(pd.DataFrame({"max_hold": H, "hold_eff": H, "tp": 0.2, "stop": 0.15, "cat": cat,
                                 "p_tp_m": p_tp, "p_stop_m": p_st, "p_tp_c": p_tp, "p_stop_c": p_st,
                                 "R_hold": np.nan, "r_q05_m": np.nan, "r_q25_m": np.nan, "r_q75_m": np.nan,
                                 "r_q95_m": np.nan, "r_q05_c": np.nan, "r_q25_c": np.nan, "r_q75_c": np.nan,
                                 "r_q95_c": np.nan}))
        R = rng.normal(0, 0.1, n)
        q = {f"r_q{int(100 * a):02d}_{e}": np.full(n, 0.1 * eng_scale * float(pd.Series([a]).map(
            lambda x: {0.05: -1.6448536, 0.25: -0.6744898, 0.75: 0.6744898, 0.95: 1.6448536}[x]).iloc[0]))
             for a in (0.05, 0.25, 0.75, 0.95) for e in ("m", "c")}
        out.append(pd.DataFrame({"max_hold": H, "hold_eff": H, "tp": np.nan, "stop": np.nan, "cat": 2,
                                 "p_tp_m": 0.0, "p_stop_m": 0.0, "p_tp_c": 0.0, "p_stop_c": 0.0, "R_hold": R, **q}))
    return pd.concat(out, ignore_index=True)


def test_g1_and_its_verdict():
    rng = np.random.default_rng(2)
    G = CAL.g1(_rows(20_000, rng), "m")
    assert set(G) == {"5", "10", "30", "pooled"}
    ok, fails = CAL.g1_verdict(G)
    assert ok, fails
    for v in G.values():
        assert abs(v["cov50"]["coverage"] - 0.5) < 0.02 and abs(v["cov90"]["coverage"] - 0.9) < 0.02
    # quantiles too narrow by half: coverage fails
    G2 = CAL.g1(_rows(20_000, np.random.default_rng(2), eng_scale=0.5), "m")
    ok2, fails2 = CAL.g1_verdict(G2)
    assert not ok2 and any("coverage" in f for f in fails2)
    # a missing slope fails
    G["5"]["tp"]["b"] = None
    assert not CAL.g1_verdict(G)[0]


def test_mbb_se_and_g2():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, 600)
    se = CAL.mbb_se(x)
    assert se == CAL.mbb_se(x)                                   # the fixed seed
    assert 0.8 < se / (1 / math.sqrt(600)) < 1.25                # iid: about sd / sqrt(n)
    # positively autocorrelated values: the block bootstrap widens the error
    e = rng.normal(0, 1, 600)
    ar = np.empty(600)
    ar[0] = e[0]
    for t in range(1, 600):
        ar[t] = 0.8 * ar[t - 1] + e[t]
    assert CAL.mbb_se(ar) > 1.8 * np.std(ar, ddof=1) / math.sqrt(600)
    summ = pd.DataFrame({"origin": [f"2007-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(300)],
                         "d_origin": np.r_[rng.normal(-0.02, 0.05, 299), np.nan]})
    g = CAL.g2(summ)
    assert g["n_origins"] == 299 and g["n_origins_without_informative_rows"] == 1
    assert g["ratio"] == pytest.approx(g["mean_d"] / g["se_mbb"])
    assert g["pass"] == (g["ratio"] > -2.0)
    bad = CAL.g2(summ.assign(d_origin=summ["d_origin"] - 0.05))
    assert not bad["pass"] and bad["ratio"] < -2.0


def test_identical():
    a = pd.DataFrame({"x": [1.0, np.nan, 0.0], "s": ["a", "b", "c"], "i": [1, 2, 3]})
    assert CAL._identical(a, a.copy())
    assert not CAL._identical(a, a.assign(x=[1.0, np.nan, -0.0]))   # the sign of zero counts
    assert not CAL._identical(a, a.assign(x=[1.0 + 1e-15, np.nan, 0.0]))
    assert not CAL._identical(a, a.assign(s=["a", "b", "d"]))
    assert not CAL._identical(a, a[["s", "x", "i"]])


def test_origins_every_fifth_plus_episode_starts():
    sessions = pd.bdate_range("2005-01-03", "2018-12-31")
    rng = np.random.default_rng(4)
    v = 15 * np.exp(rng.normal(0, 0.02, len(sessions)).cumsum() * 0.3)
    for i in rng.choice(np.arange(600, len(sessions) - 50), 12, replace=False):
        v[i:i + 3] *= 1.7
    vix = pd.Series(v, index=sessions)
    allo, eps, last = CAL.origins(sessions, vix, 5)
    i0 = int(sessions.searchsorted(pd.Timestamp("2007-01-03")))
    assert last == len(sessions) - 1 - 30
    base = [sessions[i] for i in range(i0, last + 1, 5)]
    assert set(base) <= set(allo) and set(eps) <= set(allo) and allo == sorted(allo)
    assert set(allo) == set(base) | set(eps)
    assert min(allo) >= pd.Timestamp("2007-01-03") and max(allo) <= sessions[last]
    _d, all_eps = SC.selloff_days(vix)
    assert set(eps) == {e for e in all_eps if sessions[i0] <= e <= sessions[last]}


def test_dev_preview():
    sessions = pd.bdate_range("2007-01-01", periods=1000)
    eps = [sessions[i] for i in (10, 20, 100, 400, 410, 800)]
    summ = pd.DataFrame({"origin": [str(s.date()) for s in sessions], "d_origin": np.linspace(-0.1, 0.1, 1000)})
    p = CAL.dev_preview(summ, sessions, eps)
    assert p["n_clusters"] == 4 and p["cluster_first_days"] == [str(sessions[i].date()) for i in (10, 100, 400, 800)]
    assert p["d_c"] == pytest.approx([float(np.linspace(-0.1, 0.1, 1000)[i]) for i in (10, 100, 400, 800)])
    assert p["stat"]["n"] == 4 and p["decision_at_n"] == "not_a_look"


def test_g0_runs_and_parses_pytest(tmp_path):
    ok = tmp_path / "test_ok_g0.py"
    ok.write_text("def test_a():\n    assert True\n\ndef test_b():\n    assert 1 + 1 == 2\n")
    r = CAL.g0([str(ok)])
    assert r["pass"] and r["passed"] == 2 and r["failed"] == 0
    bad = tmp_path / "test_bad_g0.py"
    bad.write_text("def test_a():\n    assert True\n\ndef test_b():\n    assert False\n")
    r2 = CAL.g0([str(bad)])
    assert not r2["pass"] and r2["passed"] == 1 and r2["failed"] == 1


def test_g0_counts_survive_a_quiet_ini(tmp_path):
    """The repo's pyproject adds -q, so g0's own -q makes -qq, which drops pytest's final count line; the counts
    must come from the junit report, not from the console."""
    d = tmp_path / "quiet"
    d.mkdir()
    (d / "pytest.ini").write_text("[pytest]\naddopts = -q\n")
    (d / "test_quiet_g0.py").write_text("import pytest\n\ndef test_a():\n    assert True\n\ndef test_b():\n"
                                        "    assert 1 + 1 == 2\n\n@pytest.mark.skip(reason='x')\ndef test_c():\n"
                                        "    pass\n")
    r = CAL.g0([str(d / "test_quiet_g0.py")])
    assert r["pass"] and r["passed"] == 2 and r["skipped"] == 1 and r["failed"] == 0 and r["errors"] == 0
    (d / "test_quiet_bad_g0.py").write_text("def test_a():\n    assert False\n\ndef test_b():\n    raise KeyError\n")
    r2 = CAL.g0([str(d / "test_quiet_bad_g0.py")])
    assert not r2["pass"] and r2["passed"] == 0 and r2["failed"] == 2
    r3 = CAL.g0([str(d / "test_missing_g0.py")])           # no files at all is not a pass
    assert not r3["pass"] and r3["passed"] == 0


def test_freeze_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(CAL, "OUT_JSON", tmp_path / "fy_calib_v1.json")
    for nm in ("PARAMS_JSON", "PARAMS_NPZ", "PARAMS_SHA"):
        monkeypatch.setattr(M, nm, tmp_path / f"frozen_{nm}")
    with pytest.raises(RuntimeError, match="missing"):
        CAL.freeze(log=lambda *_: None)
    CAL.OUT_JSON.write_text(json.dumps({"gates": {"G0": {"pass": True}, "G1": {"pass": False}, "G2": {"pass": True}}}))
    with pytest.raises(RuntimeError, match="G1"):
        CAL.freeze(log=lambda *_: None)
    CAL.OUT_JSON.write_text(json.dumps({"gates": {"G0": {"pass": True}, "G1": {"pass": True}, "G2": {"pass": True}}}))
    M.PARAMS_SHA.write_text("x")
    with pytest.raises(RuntimeError, match="exists"):
        CAL.freeze(log=lambda *_: None)


def test_g3_universe_shape():
    U, F, C = CAL.g3_universe(M.make_test_params(0), n_paths=1000)
    assert len(U) == 70 and (U["model_group"] == "single").sum() == 59 and len(F) == 123
    assert F["underlying_key"].isin(U["underlying_key"]).all() and not F["ticker"].duplicated().any()
    assert len(C) == 31 and list(C["k"]) == list(range(31))
    assert set(U["underlying_key"]) >= {"SPX", "SOX", "NVDA", "INTC"}


# slow: about one minute (G3 timing at N = 20,000)
def test_t21_g3_timing():
    """Gate G3: N = 20,000 paths, 4 workers, both engines, the full grid, 123 funds on 70 underlyings (59 single)
    within 360 seconds (synthetic parameters; the gate itself runs on the fitted ones)."""
    P = M.make_test_params(0)
    U, F, C = CAL.g3_universe(P)
    assert (U["n_paths"] == 20_000).all()
    t0 = time.time()
    fc = M.forecast(P, U, F, C, run_kind="pm", entry_session=C["session"].iloc[0], workers=4)
    sec = time.time() - t0
    M.check_forecast_frame(fc, F, M.exit_grid())
    assert sec <= CAL.G3_LIMIT, sec
