"""research/trading/p22_companions.py: the frozen dev levels, the four lines, and the check that the
declared line is P2-2's own statistic (PROSPECTIVE.md, Amendment 1)."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("p22_companions", "research/trading/p22_companions.py")

from fearsignal.trading import gates, prospective as P, protocol, sizing  # noqa: E402

FROZEN = {"kappa_b": 1.3167502638666009, "k2_sigma_tilde": 0.9457469051728349,
          "k2_ewma": 1.3792915318292978, "k2_null": 2.033763048825432, "stock_days": 61154}
HAVE_DEV = all((ROOT / p).exists() for p in ("data/raw/dev.parquet", "data/raw/holdout.parquet",
                                             "outputs/v3/stock_fear_v3_insample.csv.gz"))
HAVE_INPUTS = (protocol.OUT / "holdout" / "holdout_results.json").exists() and \
    (protocol.RAW / "trade_ohlcv.parquet").exists()
A = [[0.96, 0.02, 0.02], [0.03, 0.92, 0.05], [0.20, 0.35, 0.45]]
S = [0.96, 1.56, 3.76]
KAPPA, KAPPA_EWMA = {"20": 0.95}, {"20": 1.01}
LV = {"kappa_b": 1.25, "k2_sigma_tilde": 0.92, "k2_ewma": 1.35, "k2_null": 1.95}


def _rf(T=200, N=6, seed=3):
    """A small synthetic state: regime-dependent volatility, a robust lagged scale, state probabilities."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-02", periods=T)
    cols = [f"S{j}" for j in range(N)]
    vol = 0.01 + 0.02 * rng.random(N)
    stress = 1.0 + 0.9 * (np.sin(np.arange(T) / 13.0) > 0.4)[:, None]
    r = pd.DataFrame(rng.standard_t(5, (T, N)) * vol * stress / np.sqrt(5 / 3), index=idx, columns=cols)
    el = pd.DataFrame(True, index=idx, columns=cols)
    el.iloc[:3] = False
    el.iloc[90:95, 2] = False
    sigma = (1.4826 * r.abs().rolling(40, min_periods=10).median()).shift(1).where(el)
    p = rng.dirichlet([3.0, 1.0, 0.3], (T, N))
    frame = lambda k: pd.DataFrame(p[:, :, k], index=idx, columns=cols)
    return SimpleNamespace(r=r, eligible=el, sigma=sigma, P_calm=frame(0), P_stressed=frame(1), P_panic=frame(2))


def _window(rf):
    return rf.r.index[30], rf.r.index[-1]


def test_committed_levels_are_frozen_and_written_by_this_script():
    lv = json.loads(C.LEVELS.read_text())
    for k, v in FROZEN.items():
        assert repr(lv[k]) == repr(v), k                          # byte-identical, k2_null added
    assert lv["h"] == 20 and lv["dev"] == ["2024-01-02", "2025-12-31"]
    assert lv["fit_script_sha256"] == hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()


@pytest.mark.skipif(not HAVE_DEV, reason="needs the dev and 2026 bars and v3's in-sample state")
def test_fit_levels_reproduces_the_committed_levels_on_dev():
    assert C.fit_levels() == json.loads(C.LEVELS.read_text())


def test_level_formulas_on_synthetic_stock_days(monkeypatch):
    """kappa_b is the ratio of sums of the null; each k^2 = mean(RV / F) minimises mean QLIKE(k^2 F, RV)."""
    rf = _rf()
    a, b = _window(rf)
    monkeypatch.setattr(C, "insample_state", lambda: (rf, A, S))
    monkeypatch.setattr(gates, "DEV", (a, b))
    lv = C.fit_levels()
    # the stock-days, independently: origin t in [a, b] whose 20 returns after t end by b
    r = rf.r.to_numpy()
    T = len(r)
    end_i = int(np.flatnonzero(rf.r.index <= b)[-1])
    rv = np.full(r.shape, np.nan)
    for t in range(T - 20):
        rv[t] = (r[t + 1:t + 21] ** 2).sum(axis=0)
    rows = (rf.r.index >= a) & (np.arange(T) + 20 <= end_i)
    f_st, f_ew, f_null, y = (x.reindex(rf.r.index) for x in C._panel(rf, A, S, a, b))
    m = y.notna().to_numpy()
    assert m.sum() == lv["stock_days"] and not m[~rows].any()
    null = (rf.sigma.to_numpy() * np.sqrt(20))
    assert np.allclose(y.to_numpy()[m], rv[m])
    assert lv["kappa_b"] == pytest.approx(np.sqrt(rv[m].sum() / (null[m] ** 2).sum()), rel=1e-12)
    assert lv["k2_null"] == pytest.approx(np.mean(rv[m] / null[m] ** 2), rel=1e-12)
    for key, f in (("k2_null", f_null), ("k2_sigma_tilde", f_st), ("k2_ewma", f_ew)):
        loss = lambda k2: float(np.nanmean(sizing.qlike(k2 * f.to_numpy() ** 2, y.to_numpy())))
        k2 = lv[key]
        assert loss(k2) < loss(k2 * 1.01) and loss(k2) < loss(k2 * 0.99), key


def test_declared_line_is_prospective_p22():
    rf = _rf()
    a, b = _window(rf)
    c = C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=LV)
    p = P.p22(rf, A, S, KAPPA, KAPPA_EWMA, a, b)
    d = c["declared_P2_2"]
    assert d["n_days"] == p["n_days"] > 100
    assert abs(d["mean"] - p["diff_mean"]) <= 1e-12 and abs(d["se_sb20"] - p["diff_se"]) <= 1e-12
    assert abs(d["t_sb20"] - p["t"]) <= 1e-12
    assert c["declared_is_P2_2"]["P2_2"]["t"] == p["t"] and c["declared_is_P2_2"]["tolerance"] == 1e-12
    assert set(C.LINES) <= set(c) and c["window"] == [str(a.date()), str(b.date())]


def test_the_check_fires_when_the_declared_line_is_not_p22(monkeypatch):
    rf = _rf()
    a, b = _window(rf)
    real = C._panel
    monkeypatch.setattr(C, "_panel", lambda *k, **kw: (lambda f: (*f[:3], f[3] * (1 + 1e-6)))(real(*k, **kw)))
    with pytest.raises(C.DeclaredLineMismatch, match="not P2-2's statistic"):
        C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=LV)
    monkeypatch.setattr(C, "_panel", real)
    p22 = P.p22
    monkeypatch.setattr(P, "p22", lambda *k, **kw: {**p22(*k, **kw), "n_days": 1})
    with pytest.raises(C.DeclaredLineMismatch, match="n_days"):
        C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=LV)
    monkeypatch.setattr(P, "p22", lambda *k, **kw: (lambda q: {**q, "t": q["t"] + 1e-9})(p22(*k, **kw)))
    with pytest.raises(C.DeclaredLineMismatch):
        C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=LV)


def test_fair_level_layer_line_is_sigma_tilde_at_k2_against_the_null_at_k2_null():
    rf = _rf()
    a, b = _window(rf)
    c = C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=LV)
    f_st, f_ew, f_null, y = C._panel(rf, A, S, a, b)
    q = lambda f2: sizing.qlike(f2, y)
    want = (q(LV["k2_sigma_tilde"] * f_st ** 2) - q(LV["k2_null"] * f_null ** 2)).mean(axis=1).dropna()
    assert c["fair_level_layer_line"]["mean"] == pytest.approx(want.mean(), rel=1e-12)
    assert c["fair_level_layer_line"]["n_days"] == len(want)
    moved = C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels={**LV, "k2_null": LV["k2_null"] * 1.2})
    assert moved["fair_level_layer_line"]["mean"] != c["fair_level_layer_line"]["mean"]
    for k in ("declared_P2_2", "layer_line", "fair_level_line"):
        assert moved[k] == c[k]
    kb = C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels={**LV, "kappa_b": LV["kappa_b"] * 1.2})
    assert kb["fair_level_layer_line"] == c["fair_level_layer_line"] and kb["layer_line"] != c["layer_line"]


def test_the_regime_layer_is_credited_only_when_both_layer_lines_are_negative():
    """Levels chosen so that each case has the signs it names; the flag is written out, not recomputed."""
    rf = _rf()
    a, b = _window(rf)
    sign = lambda x: (x["layer_line"]["mean"] < 0, x["fair_level_layer_line"]["mean"] < 0)
    cases = {"both negative": ({**LV, "k2_null": LV["k2_null"] * 3}, (True, True), True),
             "fair-level layer line positive": (LV, (True, False), False),
             "layer line positive": ({**LV, "kappa_b": LV["kappa_b"] * 1.2, "k2_null": LV["k2_null"] * 3},
                                     (False, True), False),
             "both positive": ({**LV, "kappa_b": LV["kappa_b"] * 1.2}, (False, False), False)}
    for name, (lv, signs, credited) in cases.items():
        x = C.companions(rf, A, S, KAPPA, KAPPA_EWMA, a, b, levels=lv)
        assert sign(x) == signs, name
        assert x["regime_layer_credited"] is credited, name


def test_run_refuses_a_window_that_reaches_the_sample():
    assert C.LAST_BEFORE_SAMPLE == P.LAST_KNOWN
    with pytest.raises(SystemExit, match="read_sensitivity"):
        C.run("pit", "2026-01-02", "2026-11-30")


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_companions_on_the_backtests_pit_state_2026():
    """The numbers Amendment 1 quotes for the backtest's point-in-time (quarterly refit) state
    probabilities with frozen v3's A and s (gates.HOLDOUT through 2026-11-27, 208 days). The read does
    not use this state (next test)."""
    c = C.run("pit", *gates.HOLDOUT)
    d = c["declared_P2_2"]
    assert d["n_days"] == 208 and d["mean"] == pytest.approx(-0.059722, abs=5e-6)
    assert d["t_sb20"] == pytest.approx(-1.3496, abs=5e-4) and d["t_ewc8"] == pytest.approx(-0.960, abs=5e-3)
    assert c["layer_line"]["mean"] == pytest.approx(-0.0180, abs=5e-5)
    assert c["fair_level_line"]["mean"] == pytest.approx(-0.0154, abs=5e-5)
    assert c["fair_level_layer_line"]["mean"] == pytest.approx(-0.0099, abs=5e-5)
    assert c["declared_is_P2_2"]["abs_gap"]["diff_mean"] <= 1e-12
    assert c["regime_layer_credited"] is True


@pytest.mark.skipif(not (HAVE_INPUTS and HAVE_DEV and protocol.FROZEN_LIVE.exists()), reason="needs the locked inputs")
def test_companions_on_the_reads_kind_of_state_before_the_sample():
    """The numbers Amendment 1 quotes for the read's kind of state (model 1 as frozen, live.state's
    construction) on the hash-locked snapshot through 2026-11-27; through 11-23 they are the in-sample
    figures to four decimals."""
    rf, a3, s3 = C.live_state()
    kappa, kappa_ewma = C.committed_kappas()
    c = C.companions(rf, a3, s3, kappa, kappa_ewma, *gates.HOLDOUT)
    want = {"declared_P2_2": (-0.062278, -1.3814, -0.9942), "layer_line": (-0.020572, -1.7347, -1.5270),
            "fair_level_line": (-0.017180, -0.9792, -0.6204), "fair_level_layer_line": (-0.011673, -2.2700, -1.8026)}
    for k, (mean, t_sb, t_ewc) in want.items():
        x = c[k]
        assert x["n_days"] == 208, k
        assert x["mean"] == pytest.approx(mean, abs=5e-7) and x["t_sb20"] == pytest.approx(t_sb, abs=5e-5), k
        assert x["t_ewc8"] == pytest.approx(t_ewc, abs=5e-5), k
    assert c["declared_is_P2_2"]["abs_gap"]["diff_mean"] <= 1e-12
    assert c["regime_layer_credited"] is True
    assert c["layer_line"]["mean"] / c["declared_P2_2"]["mean"] == pytest.approx(0.330, abs=5e-4)
    live = C.companions(rf, a3, s3, kappa, kappa_ewma, "2026-01-02", "2026-11-23")
    ins = C.run("insample", "2026-01-02", "2026-11-23")
    for k in C.LINES:
        assert live[k]["n_days"] == ins[k]["n_days"] == 205, k
        for f in ("mean", "t_sb20", "t_ewc8"):
            assert abs(live[k][f] - ins[k][f]) < 5e-5, (k, f)             # the largest gap is 3.6e-5
