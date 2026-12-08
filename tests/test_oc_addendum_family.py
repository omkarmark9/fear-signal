"""A3's OC addendum (audit F20 (1), (2), (4), (5); completeness gap 1).

research/v3/operating-characteristics/addendum_2026-12/oc_family.py and timing_g1.py:
- both refuse (exit 2) when a row dated after 2026-11-23 reaches them;
- oc_family quotes the registered rules from the '## Hypotheses' section only: a table appended
  under the Addenda (A3's, say) changes no rule, cite or recorded hash; duplicates are refused;
- the P-H2b, P-H4 (size) and P-H5 (coupling) simulations run on a tiny synthetic panel, are
  deterministic, and their per-sample statistics equal the registered code's; P-H4's t depends
  only on the dependence of M's residual beyond the HAR regressors; the Monte Carlo s.e. rules;
- timing_g1's definitions, AUC, Brier skill, intervals with endpoint s.e., arm (b), the trigger,
  the reading and the alignment check.
Synthetic fixtures under tmp_path only; no data file is read. One test reads the committed
docs/PREREGISTRATION_v3.md (a document, not data) and appends to a copy under tmp_path.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sst

from fearsignal import data, evaluate, features, stats, validate

ROOT = Path(__file__).resolve().parents[1]
ADD = ROOT / "research/v3/operating-characteristics/addendum_2026-12"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"a3_{name}", ADD / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def oc():
    return _load("oc_family")


@pytest.fixture(scope="module")
def tg():
    return _load("timing_g1")


def _bars(dates, tickers=("NVDA", "AMD"), ohlcv=False):
    rows = []
    for d in dates:
        for t in tickers:
            r = {"date": pd.Timestamp(d), "ticker": t, "adj_close": 10.0, "close": 10.0, "low": 9.9}
            if ohlcv:
                r.update({"open": 10.0, "high": 10.1, "volume": 1e6})
            rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def panel():
    """A tiny synthetic panel: 330 sessions, 6 names, fat-tailed returns with volatility clustering."""
    rng = np.random.default_rng(11)
    T, N = 330, 6
    dates = pd.bdate_range("2025-01-02", periods=T)
    h = np.zeros(T)
    for t in range(1, T):
        h[t] = 0.97 * h[t - 1] + 0.15 * rng.standard_normal()
    vol = 0.02 * np.exp(h)[:, None]
    r = vol * (0.6 * rng.standard_t(5, (T, 1)) + 0.8 * rng.standard_t(5, (T, N))) / np.sqrt(5 / 3)
    close = 50 * np.exp(np.cumsum(r, axis=0))
    low = close * np.exp(-np.abs(rng.normal(0, 1, (T, N))) * vol)
    low = np.minimum(low, np.vstack([close[:1], close[:-1]]) * np.exp(-np.abs(r) * (r < 0)))
    p = data.Panel(dates, [f"S{j}" for j in range(N)], close.copy(), close.copy(), low)
    feat = features.compute(p)
    R = validate.basket_returns(feat)
    M = np.full(T, np.nan)
    m = 0.0
    for t in range(1, T):
        m = 0.9 * m + 0.3 * (abs(R[t]) / 0.02 - 0.8) + 0.3 * rng.standard_normal()
        M[t] = m
    first = int(np.argmax(feat.obs.eligible.any(axis=1)))
    M[:first] = np.nan                       # M starts with the eligible stocks, as in the real panel
    return {"panel": p, "feat": feat, "R": R, "M": M}


# ----------------------------------------------------------------------------- refusals

@pytest.mark.parametrize("late_in", ["dev", "holdout"])
def test_oc_family_refuses_a_parquet_row_after_the_cutoff(oc, tmp_path, late_in):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    ok, late = _bars(["2026-11-20", "2026-11-23"]), _bars(["2026-11-23", "2026-11-24"])
    (late if late_in == "dev" else ok).to_parquet(raw / "dev.parquet")
    (late if late_in == "holdout" else ok).to_parquet(raw / "holdout.parquet")
    with pytest.raises(SystemExit) as e:
        oc.estimation_panel(tmp_path)
    assert e.value.code == 2


def test_oc_family_refuses_a_csv_row_after_the_cutoff_and_keeps_the_cutoff_day(oc, tmp_path):
    f = tmp_path / "market.csv"
    pd.DataFrame({"date": ["2026-11-20", "2026-11-23"], "M": [0.1, 0.2]}).to_csv(f, index=False)
    assert len(oc.read_rows(f, "market")) == 2               # 2026-11-23 itself is pre-sample
    pd.DataFrame({"date": ["2026-11-23", "2026-11-24"], "M": [0.1, 0.2]}).to_csv(f, index=False)
    with pytest.raises(SystemExit) as e:
        oc.read_rows(f, "market")
    assert e.value.code == 2
    g = tmp_path / "stock.csv.gz"
    pd.DataFrame({"date": ["2026-12-01"], "ticker": ["NVDA"], "x": [0.0], "q_next": [0.03]}).to_csv(g, index=False)
    with pytest.raises(SystemExit) as e:
        oc.read_rows(g, "stock")
    assert e.value.code == 2


def test_timing_g1_refuses_rows_after_the_cutoff(tg, tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    _bars(["2026-11-20", "2026-11-23", "2026-11-24"], ohlcv=True).to_parquet(raw / "trade_ohlcv.parquet")
    dates = pd.DatetimeIndex(["2026-11-20", "2026-11-23"])
    with pytest.raises(SystemExit) as e:
        tg.trade_frames(tmp_path, dates, ["NVDA", "AMD"])
    assert e.value.code == 2
    _bars(["2026-11-23", "2026-11-25"]).to_parquet(raw / "dev.parquet")
    _bars(["2026-11-23"]).to_parquet(raw / "holdout.parquet")
    with pytest.raises(SystemExit) as e:
        tg.estimation_panel(tmp_path)
    assert e.value.code == 2


def test_timing_committed_q_lags_one_session_and_refuses_a_late_row(tg, tmp_path):
    out = tmp_path / "outputs" / "v3"
    out.mkdir(parents=True)
    dates = pd.DatetimeIndex(["2026-11-19", "2026-11-20", "2026-11-23"])
    df = pd.DataFrame({"date": np.repeat(dates.strftime("%Y-%m-%d"), 2), "ticker": ["NVDA", "AMD"] * 3,
                       "q_next": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]})
    df.to_csv(out / "stock_fear_v3_insample.csv.gz", index=False)
    q = tg.committed_q(tmp_path, dates, ["AMD", "NVDA"])
    assert np.isnan(q[0]).all()                              # row t holds the forecast written after t-1
    np.testing.assert_allclose(q[1:], [[0.02, 0.01], [0.04, 0.03]])
    late = pd.concat([df, pd.DataFrame({"date": ["2026-11-24"], "ticker": ["NVDA"], "q_next": [0.07]})])
    late.to_csv(out / "stock_fear_v3_insample.csv.gz", index=False)
    with pytest.raises(SystemExit) as e:
        tg.committed_q(tmp_path, dates, ["AMD", "NVDA"])
    assert e.value.code == 2


# ----------------------------------------------------------------------------- registered rules

HYPOTHESES = r"""## Hypotheses

Intervals use mean block 20.

| id | claim | statistic | pass / claim rule |
|---|---|---|---|
| P-H1 | M measures fear | Spearman rho | pass if the lower bound > 0.30 |
| P-H1b | v3 vs v2-frozen and vs v1 | paired bootstrap rho differences | "better" claimed only if the lower bound > 0 |
| P-H2b | q beats an \|x\| EWMA | Brier skill | claimed if > 0 |
| P-H4 | M adds to HAR | recursive HAR vs HAR+M, Clark-West t | "adds" claimed if one-sided p < 0.05 |
| P-H5 | M predicts basket returns | 20-day slope; Hodrick 1B | claimed only if p < 0.05 and the sign matches dev |
| P-F5 | F5 forecasts stocks better | log-score gain, NW(10) s.e. | claimed if the one-sided p < 0.05 |

Multiplicity: P-H4 and P-F5 are the two claim-type tests.
"""

A3_FOUR_COLUMNS = """### A3 (2026-12): operating characteristics of the claim family

| id | claim | statistic | pass / claim rule |
|---|---|---|---|
| P-H2b | simulated false-claim rate 0.53 | pooled BSS | reported only |
| P-H4 | simulated size 0.07 | Clark-West t | reported only |
| P-F5 | nominal | NW(10) | reported only |
"""

A3_THREE_COLUMNS = """| test | false-claim rate | note |
|---|---|---|
| P-H4 | 0.069 | not a new rule |
| P-H5 | 0.012 | not a new rule |
"""


def _prereg(path: Path, hypotheses: str = HYPOTHESES, addenda: str = "") -> Path:
    text = ("# Pre-registration v3\n\n## Sample\n\nN = 400 sessions.\n\n" + hypotheses
            + "\n## Operating characteristics\n\nStated before the read.\n\n## Addenda (2026-12-01)\n\nA1.\n\n"
            + addenda)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_registered_rules_come_from_the_hypotheses_section_only(oc, tmp_path):
    base = _prereg(tmp_path / "a" / "p.md")
    rules = oc.registered_rules(base)
    assert set(rules) == set(oc.FAMILY)
    lines = base.read_text().splitlines()
    for hid, rec in rules.items():
        n = next(i for i, line in enumerate(lines) if line.startswith(f"| {hid} |")) + 1
        assert rec["cite"] == f"{oc.REL['prereg']}:{n}"
        assert lines[n - 1].endswith(f"| {rec['claim_rule']} |")
    assert rules["P-H2b"]["statistic"] == "Brier skill" and rules["P-H2b"]["claim_rule"] == "claimed if > 0"
    assert rules["P-H4"]["claim_rule"] == '"adds" claimed if one-sided p < 0.05'
    # an A3-style table under the Addenda, with the registered header or another one: nothing changes
    for i, add in enumerate((A3_FOUR_COLUMNS, A3_THREE_COLUMNS, A3_FOUR_COLUMNS + "\n" + A3_THREE_COLUMNS)):
        p = _prereg(tmp_path / f"b{i}" / "p.md", addenda=add)
        assert oc.registered_rules(p) == rules
        assert oc.hypotheses_record(p) == oc.hypotheses_record(base)


def test_hypotheses_record_hashes_the_section_only(oc, tmp_path):
    p = _prereg(tmp_path / "p.md")
    rec = oc.hypotheses_record(p)
    lines = p.read_text().splitlines()
    s = lines.index("## Hypotheses")
    e = lines.index("## Operating characteristics")
    assert rec["section_lines"] == [s + 1, e]
    assert rec["sha256_of_hypotheses_section"] == hashlib.sha256(("\n".join(lines[s:e]) + "\n").encode()).hexdigest()
    edited = _prereg(tmp_path / "q.md", hypotheses=HYPOTHESES.replace("claimed if > 0", "claimed if >= 0"))
    assert oc.hypotheses_record(edited)["sha256_of_hypotheses_section"] != rec["sha256_of_hypotheses_section"]


@pytest.mark.parametrize("bad", ["duplicate_id", "second_heading", "header", "cells"])
def test_registered_rules_refuse_an_ambiguous_section(oc, tmp_path, bad):
    hyp, add = HYPOTHESES, ""
    if bad == "duplicate_id":
        hyp = hyp.replace("| P-F5 |", "| P-H4 | M adds | Clark-West t | p < 0.10 |\n| P-F5 |")
    elif bad == "second_heading":
        add = "## Hypotheses\n\n" + A3_FOUR_COLUMNS
    elif bad == "header":
        hyp = hyp.replace("| id | claim | statistic | pass / claim rule |", "| id | claim | statistic |")
    elif bad == "cells":
        hyp = hyp.replace("| claimed if > 0 |", "| claimed if > 0 | extra |")
    with pytest.raises(SystemExit) as e:
        oc.registered_rules(_prereg(tmp_path / "p.md", hypotheses=hyp, addenda=add))
    assert e.value.code == 2


def test_committed_prereg_rules_survive_an_appended_a3_table(oc, tmp_path):
    src = ROOT / oc.REL["prereg"]
    rules = oc.registered_rules(src)
    assert set(rules) == set(oc.FAMILY)
    cp = tmp_path / "PREREGISTRATION_v3.md"
    cp.write_text(src.read_text() + "\n" + A3_FOUR_COLUMNS + "\n" + A3_THREE_COLUMNS)
    assert oc.registered_rules(cp) == rules
    assert oc.hypotheses_record(cp) == oc.hypotheses_record(src)


# ----------------------------------------------------------------------------- Monte Carlo helpers

def test_rnd_floats_rounds_floats_only(oc):
    v = {"n_pairs": np.int64(849), "phi": 0.123456789, "ok": np.bool_(True), "kind": "two_ar1", "none": None,
         "lags": [1, 2, 5], "nested": {"x": np.float64(1.23456789), "n": 3}}
    r = oc.rnd_floats(v, 4)
    assert r == {"n_pairs": 849, "phi": 0.1235, "ok": True, "kind": "two_ar1", "none": None, "lags": [1, 2, 5],
                 "nested": {"x": 1.2346, "n": 3}}
    assert type(r["n_pairs"]) is int and type(r["ok"]) is bool and type(r["nested"]["n"]) is int
    assert json.dumps(r["n_pairs"]) == "849"


def test_mc_se_rules_match_their_large_sample_values(oc):
    x = np.random.default_rng(24).standard_normal(20000)
    assert oc.mean_mc_se(x) == pytest.approx(x.std(ddof=1) / np.sqrt(len(x)))
    assert oc.sd_mc_se(x) == pytest.approx(x.std(ddof=1) / np.sqrt(2 * len(x)), rel=0.05)    # normal: s / sqrt(2n)
    assert oc.quantile_mc_se(x, 0.5) == pytest.approx(np.sqrt(np.pi / 2 / len(x)), rel=0.2)  # median
    assert oc.mc_se(0.2, 400) == pytest.approx(0.02)


def test_ratio_of_rates_and_its_paired_delta_method_se(oc):
    rng = np.random.default_rng(17)
    i0 = rng.uniform(0, 1, 5000) < 0.5
    lr, se = oc.ratio_of_rates(i0, i0)
    assert lr == 1.0 and se == pytest.approx(0.0, abs=1e-9)
    assert oc.ratio_of_rates(i0, np.zeros(5000, bool)) == (None, None)
    lrs, ses = [], []
    for _ in range(400):
        u = rng.uniform(0, 1, 2000)
        lr, se = oc.ratio_of_rates(u < 0.65, u < 0.5)        # nested, as two edges' claims on the same draws
        lrs.append(lr)
        ses.append(se)
    assert np.mean(lrs) == pytest.approx(1.3, rel=0.01)
    assert np.std(lrs, ddof=1) == pytest.approx(np.mean(ses), rel=0.15)
    unpaired = 1.3 * np.sqrt((0.35 / 0.65 + 0.5 / 0.5) / 2000)
    assert np.mean(ses) < 0.7 * unpaired                    # the pairing matters


def test_family_wise_line_and_its_se(oc):
    fw, se = oc.family_wise({"a": (0.1, 0.01), "b": (0.2, 0.02), "c": (0.05, 0.0)})
    assert fw == pytest.approx(1 - 0.9 * 0.8 * 0.95)
    assert se == pytest.approx(np.sqrt((0.8 * 0.95 * 0.01) ** 2 + (0.9 * 0.95 * 0.02) ** 2))
    m, s = oc.mean_and_se([0.1, 0.2], [0.01, 0.02])
    assert m == pytest.approx(0.15) and s == pytest.approx(np.sqrt(0.01 ** 2 + 0.02 ** 2) / 2)


# ----------------------------------------------------------------------------- P-H2b

def test_ph2b_daily_sums_give_the_registered_statistic(oc, panel):
    feat = panel["feat"]
    rng = np.random.default_rng(5)
    base = {"ewma_abs": evaluate.ewma_tail_forecast(feat.obs, 0.2, power=1),
            "ewma_sq": evaluate.ewma_tail_forecast(feat.obs, 0.2, power=2)}
    # an informative synthetic q_next (the EWMA's next-day forecast with noise), so the
    # calibration fit inside validate.tail_forecast is well posed
    nxt = np.vstack([base["ewma_abs"][1:], np.full((1, feat.obs.x.shape[1]), np.nan)])
    qn = np.clip(nxt * np.exp(0.3 * rng.standard_normal(nxt.shape)), 1e-4, 0.6)
    _, sq, se, n = oc.ph2b_daily(feat, qn, 0.2)
    sig = type("Sig", (), {"q_next": qn})()
    mask = feat.obs.eligible.any(axis=1)
    tf = validate.tail_forecast(sig, feat, mask, 0.0338, base)
    assert n.sum() == tf["n"]
    assert np.isclose(1 - sq.sum() / se.sum(), tf["bss_vs_ewma_abs"], rtol=0, atol=1e-12)


def test_ph2b_simulation_is_deterministic_and_bounded(oc):
    rng = np.random.default_rng(2)
    se = rng.gamma(4.0, 1.0, 150)
    sq = se * (1 + 0.05 * rng.standard_normal(150))
    pool_bss = 1 - sq.sum() / se.sum()
    kap = {"no_edge": 1 / (1 - pool_bss), "big_gain": 0.5 / (1 - pool_bss), "big_loss": 1.5 / (1 - pool_bss)}
    a = oc.ph2b_sim(sq, se, kap, 30, 200, 60, 5.0, 5.0, np.random.default_rng(9))
    b = oc.ph2b_sim(sq, se, kap, 30, 200, 60, 5.0, 5.0, np.random.default_rng(9))
    assert a == b
    assert 0 < a["no_edge"]["P_claim"] < 1
    assert a["no_edge"]["P_lower_bound_gt_0"] <= a["no_edge"]["P_claim"]
    assert a["big_gain"]["P_claim"] == 1.0 and a["big_gain"]["P_lower_bound_gt_0"] == 1.0
    assert a["big_loss"]["P_claim"] == 0.0
    assert a["big_loss"]["likelihood_ratio_of_a_claim"] is None          # a zero rate has no ratio
    for k in ("mean_bss_mc_se", "median_bss_mc_se", "sd_bss_mc_se"):
        assert a["no_edge"][k] > 0


def test_ph2b_audit_construction_and_likelihood_ratio_from_the_same_draws(oc):
    rng = np.random.default_rng(3)
    se = rng.gamma(4.0, 1.0, 150)
    sq = se * (1 + 0.08 * rng.standard_normal(150))
    edge = 0.004
    kap = {"no_edge": 1.0, "edge": 1.0 - edge}
    edges = {"no_edge": 0.0, "edge": edge}
    a = oc.ph2b_sim(sq, se, kap, 40, 100, 60, 5.0, 5.0, np.random.default_rng(9), additive_edges=edges)
    assert a == oc.ph2b_sim(sq, se, kap, 40, 100, 60, 5.0, 5.0, np.random.default_rng(9), additive_edges=edges)
    g = np.random.default_rng(9)                            # replay the outer draws
    raw = []
    for _ in range(40):
        ix = oc.sb_paths(150, 60, 5.0, g, 1)[0]
        oc.sb_paths(60, 60, 5.0, g, 100)                    # the inner resamples use the stream too
        raw.append(1 - sq[ix].sum() / se[ix].sum())
    raw = np.array(raw)
    assert a["no_edge"]["mean_bss"] == pytest.approx(raw.mean(), abs=1e-12)    # multiplier 1: the raw draws
    for k, e in edges.items():
        rc = a["recentred_on_draw_mean"][k]
        assert rc["edge"] == e and rc["P_claim"] == np.mean(raw - raw.mean() + e > 0)
        assert 0.0 <= rc["P_claim"] <= 1.0
    lr, se_lr = oc.ratio_of_rates(1 - (1 - edge) * (1 - raw) > 0, raw > 0)
    assert a["edge"]["likelihood_ratio_of_a_claim"] == lr
    assert a["edge"]["likelihood_ratio_of_a_claim_mc_se"] == se_lr


def test_sb_paths_follow_the_stationary_bootstrap(oc):
    ix = oc.sb_paths(50, 2000, 20.0, np.random.default_rng(0), 3)
    assert ix.shape == (3, 2000) and ix.min() >= 0 and ix.max() < 50
    cont = (ix[:, 1:] == (ix[:, :-1] + 1) % 50).mean()
    assert 0.93 < cont < 0.97                 # a block continues with probability 1 - 1/20 (+ 1/50 by chance)


# ----------------------------------------------------------------------------- P-H4

def test_ph4_replicate_matches_validate_har_recursive(oc, panel):
    proj = oc.m_projection(panel["R"], panel["M"])
    sv = oc.fit_sv_moments(panel["R"][np.isfinite(panel["R"])])
    rng = np.random.default_rng(4)
    burn, n_train0, n_sess = 60, 90, 50
    T = burn + n_train0 + 4 + n_sess
    r = oc.sim_returns("sv_t", sv, 1, T, rng)[0]
    eta = oc.ar1_paths(proj["eta_phi"], proj["eta_sd_innov"], 1, T, rng)[0]
    o = oc.h4_replicate(r, eta, np.asarray(proj["beta"]), burn, n_train0, n_sess)
    y, X0 = oc.har_xy(r)
    yv, X0v = validate.har_design(r)
    np.testing.assert_allclose(y, yv, rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(X0, X0v, rtol=1e-9, equal_nan=True)
    M = X0 @ np.asarray(proj["beta"]) + eta
    M[:burn] = np.nan
    mask = np.zeros(T, bool)
    mask[burn + n_train0 + 4:] = True
    ref = validate.har_recursive(type("Sig", (), {"M": M})(), r, mask)
    assert ref["n"] == len(o["y"]) == n_sess - 5
    assert np.isclose(o["t_bartlett4"], ref["clark_west_t"], rtol=1e-7)


def test_ph4_t_depends_only_on_the_residual_dependence(oc, panel):
    """Under the null only M's residual beyond the HAR regressors enters the test: the projection
    lies in the regressors' span (beta = 0 gives the same t) and the residual's scale drops out
    of the t. oc_family.py's audit comparison cites this test."""
    proj = oc.m_projection(panel["R"], panel["M"])
    sv = oc.fit_sv_moments(panel["R"][np.isfinite(panel["R"])])
    rng = np.random.default_rng(21)
    burn, n_train0, n_sess = 60, 90, 80
    T = burn + n_train0 + 4 + n_sess
    r = oc.sim_returns("sv_t", sv, 1, T, rng)[0]
    eta = oc.resid_paths(proj["two_component"], 1, T, rng)[0]
    beta = np.asarray(proj["beta"])
    base = oc.h4_replicate(r, eta, beta, burn, n_train0, n_sess)
    for b, e in ((np.zeros_like(beta), eta), (beta, 3.7 * eta), (beta, 0.25 * eta), (-2 * beta, eta)):
        o = oc.h4_replicate(r, e, b, burn, n_train0, n_sess)
        assert o["t_bartlett4"] == pytest.approx(base["t_bartlett4"], rel=1e-6)
        assert o["t_rect4"] == pytest.approx(base["t_rect4"], rel=1e-6)


def test_two_ar1_fit_recovers_a_simulated_two_component_series(oc):
    var = 2.0
    rm = {"kind": "two_ar1", "w_slow": 0.7, "phi_slow": 0.95, "phi_fast": 0.5,
          "sd_innov_slow": np.sqrt(0.7 * var * (1 - 0.95 ** 2)), "sd_innov_fast": np.sqrt(0.3 * var * (1 - 0.5 ** 2))}
    x = oc.resid_paths(rm, 1, 400_000, np.random.default_rng(22))[0]
    assert np.var(x) == pytest.approx(var, rel=0.05)
    fit = oc.two_ar1_fit(x)
    assert fit["kind"] == "two_ar1" and fit["phi_slow"] >= fit["phi_fast"] and fit["lags"] == oc.ACF_LAGS
    assert fit["w_slow"] == pytest.approx(0.7, abs=0.05)
    assert fit["phi_slow"] == pytest.approx(0.95, abs=0.01)
    assert fit["phi_fast"] == pytest.approx(0.5, abs=0.08)
    v = (fit["sd_innov_slow"] ** 2 / (1 - fit["phi_slow"] ** 2)
         + fit["sd_innov_fast"] ** 2 / (1 - fit["phi_fast"] ** 2))
    assert v == pytest.approx(np.mean((x - x.mean()) ** 2), rel=1e-9)      # the total variance is the series'
    np.testing.assert_allclose(oc.implied_acf(fit, oc.ACF_SHOW), oc.sample_acf(x, oc.ACF_SHOW), atol=0.03)


def test_resid_acf_check_is_deterministic(oc):
    eta = oc.ar1_paths(0.8, 1.0, 1, 500, np.random.default_rng(23))[0]
    models = {"ar1": oc.ar1_model(0.8, 0.6), "two": oc.two_ar1_fit(eta)}
    a = oc.resid_acf_check(eta, models, 50, np.random.default_rng(1))
    assert a == oc.resid_acf_check(eta, models, 50, np.random.default_rng(1))
    assert a["lags"] == list(oc.ACF_SHOW) and a["series_length"] == 500 and a["series_per_model"] == 50
    assert a["models"]["ar1"]["implied"] == pytest.approx([0.8 ** k for k in oc.ACF_SHOW])
    np.testing.assert_allclose(a["in_sample"], oc.sample_acf(eta, oc.ACF_SHOW))
    assert all(s > 0 for s in a["models"]["two"]["sample_acf_at_in_sample_length_mc_se"])


def test_rect4_line_is_the_repo_dm_kernel_with_its_fallback(oc):
    def dm_t_without_hln(f):
        n, h = len(f), 5
        return stats.diebold_mariano(f, h)["t"] / np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)

    rng = np.random.default_rng(1)
    f = rng.standard_normal(300) + 0.2
    t, fb = oc.cw_rect(f, 4)
    assert not fb and np.isclose(t, dm_t_without_hln(f), rtol=1e-12)
    # a differential whose rectangular long-run variance is not positive: Bartlett(4) fallback
    for seed in range(200):
        e = np.random.default_rng(seed).standard_normal(201)
        g = e[1:] - e[:-1]
        u = g - g.mean()
        if u @ u + 2 * sum(u[k:] @ u[:-k] for k in range(1, 5)) <= 0:
            break
    else:
        pytest.fail("no seed gave a non-positive rectangular variance")
    t, fb = oc.cw_rect(g, 4)
    assert fb
    assert np.isclose(t, g.mean() / stats.newey_west_se_mean(g, 4), rtol=1e-12)
    assert np.isclose(t, dm_t_without_hln(g), rtol=1e-12)


@pytest.mark.parametrize("model", ["sv_t", "garch_t"])
def test_ph4_size_simulation_runs_and_is_deterministic(oc, panel, model):
    proj = oc.m_projection(panel["R"], panel["M"])
    p = (oc.fit_sv_moments(panel["R"][np.isfinite(panel["R"])]) if model == "sv_t" else
         {"omega": 1.3e-5, "alpha": 0.08, "beta": 0.895, "nu": 9.9})
    kw = dict(n_rep=12, n_train0=80, n_sess=40, burn=60, batch=5)
    a = oc.h4_simulate(model, p, proj, rng=np.random.default_rng(7), **kw)
    b = oc.h4_simulate(model, p, proj, rng=np.random.default_rng(7), **kw)
    assert a == b
    assert a["reps"] == 12
    for k in ("size_registered_bartlett4", "size_rect4_robustness_line", "rect4_fallback_share",
              "share_t_bartlett4_below_0"):
        assert 0.0 <= a[k] <= 1.0
    assert a["sd_t_if_analytic_from_simulated_ac_1_4"] == pytest.approx(
        1 / np.sqrt(a["analytic_bartlett4_share_from_simulated_ac_1_4"]))
    assert np.isfinite(a["median_t_bartlett4"]) and a["mean_differential_in_sd_units_mc_se"] > 0
    for k in ("mean_t_bartlett4_mc_se", "sd_t_bartlett4_mc_se", "mean_t_rect4_mc_se",
              "analytic_bartlett4_size_from_simulated_ac_1_4_mc_se"):
        assert a[k] >= 0
    c = oc.h4_simulate(model, p, proj, rng=np.random.default_rng(8), **kw)
    assert c != a


def test_h4_simulate_default_residual_is_the_ols_ar1(oc, panel):
    proj = oc.m_projection(panel["R"], panel["M"])
    sv = oc.fit_sv_moments(panel["R"][np.isfinite(panel["R"])])
    kw = dict(n_rep=6, n_train0=80, n_sess=40, burn=60, batch=3)
    a = oc.h4_simulate("sv_t", sv, proj, rng=np.random.default_rng(5), **kw)
    b = oc.h4_simulate("sv_t", sv, proj, rng=np.random.default_rng(5),
                       resid=oc.ar1_model(proj["eta_phi"], proj["eta_sd_innov"]), **kw)
    assert a == b and a["residual_model"] == "ar1"
    c = oc.h4_simulate("sv_t", sv, proj, rng=np.random.default_rng(5), resid=proj["two_component"], **kw)
    assert c["residual_model"] == "two_ar1" and c != a


# ----------------------------------------------------------------------------- P-H5

def test_ph5_replicate_matches_validate_forward_returns(oc, panel):
    p = oc.h5_calibrate(panel["M"], np.log1p(panel["R"]))
    assert -1 < p["coupling"] < 1 and np.isclose(p["pairs"][:, 1].mean(), 0, atol=1e-12)
    Mv, lr = oc.h5_paths("gauss", p, 1, 140, np.random.default_rng(3), p["phi"], p["sd_innov"])
    n, h = 80, 10
    t, pv, slope = oc.h5_replicate(Mv[0], lr[0], n, h)
    mask = np.zeros(140, bool)
    mask[140 - n:] = True
    sig = type("Sig", (), {"M": Mv[0], "M_pct": Mv[0]})()
    ref = validate.forward_returns(sig, np.expm1(lr[0]), mask, h)
    assert ref["n"] == n - h
    assert np.isclose(slope, ref["slope_per_M"], rtol=1e-9)
    assert np.isclose(t, ref["hodrick_1b_t"], rtol=1e-9) and np.isclose(pv, ref["hodrick_1b_p"], rtol=1e-9)


def test_ph5_calibration_keeps_counts_as_integers(oc, panel):
    p = oc.h5_calibrate(panel["M"], np.log1p(panel["R"]))
    cal = {k: oc.rnd_floats(v, 6) for k, v in p.items() if k != "pairs"}      # as run_ph5 writes it
    assert type(cal["n_pairs"]) is int
    assert f'"n_pairs": {cal["n_pairs"]},' in json.dumps(cal, sort_keys=True)


@pytest.mark.parametrize("model,phi", [("gauss", None), ("resid_bootstrap", None), ("uncoupled", None),
                                       ("gauss", 0.98)])
def test_ph5_coupling_simulation_runs_and_is_deterministic(oc, panel, model, phi):
    p = oc.h5_calibrate(panel["M"], np.log1p(panel["R"]))
    kw = dict(n=60, h=5, burn=40, phi=phi, dev_slope=-0.00484, batch=7)
    a = oc.h5_simulate(model, p, 20, np.random.default_rng(3), **kw)
    b = oc.h5_simulate(model, p, 20, np.random.default_rng(3), **kw)
    assert a == b
    assert a["P_claim_registered_negative_reference"] == a["P_significant_and_slope_le_0"]
    assert np.isclose(a["P_significant_and_slope_le_0"] + a["P_significant_and_slope_gt_0"],
                      a["P_significant_either_sign"])
    assert type(a["n_significant"]) is int and a["mean_1b_t_mc_se"] > 0 and a["sd_1b_t_mc_se"] > 0


def test_ph5_claim_follows_report_py_with_a_negative_dev_slope(oc, panel):
    p = oc.h5_calibrate(panel["M"], np.log1p(panel["R"]))
    kw = dict(n=60, h=5, burn=40, batch=10)
    neg = oc.h5_simulate("gauss", p, 40, np.random.default_rng(4), dev_slope=-0.00484, **kw)
    pos = oc.h5_simulate("gauss", p, 40, np.random.default_rng(4), dev_slope=+0.00137, **kw)
    assert neg["P_claim_registered_negative_reference"] == neg["P_significant_and_slope_le_0"]
    assert pos["P_claim_registered_negative_reference"] == pos["P_significant_and_slope_gt_0"]


# ----------------------------------------------------------------------------- timing_g1 (a)

def test_timing_definitions_on_three_rows(tg):
    C = np.array([100.0, 100.0, 100.0])
    O = np.array([101.0, 90.0, 97.0])      # gapped up; opened at the low; opened 3% down
    L = np.array([94.0, 90.0, 94.0])
    sig = np.array([0.02, 0.02, 0.01])
    m = tg.measures(C, O, L, sig)
    assert np.all(np.log(C / L) / sig >= 3)  # all three are x >= 3 stock-days
    np.testing.assert_allclose(m["gap_sigma"], [np.log(1.01) / 0.02, np.log(0.90) / 0.02, np.log(0.97) / 0.01])
    assert m["open_already_3sigma_down"].tolist() == [False, True, True]
    assert m["open_already_1p5sigma_down"].tolist() == [False, True, True]
    np.testing.assert_allclose(m["overnight_share"], [0.0, 1.0, np.log(100 / 97) / np.log(100 / 94)])
    np.testing.assert_allclose(m["open_to_low_sigma"], [np.log(101 / 94) / 0.02, 0.0, np.log(97 / 94) / 0.01])
    assert tg.group_stats(np.arange(3), m)["share_opened_at_or_above_prev_close"] == pytest.approx(1 / 3)


def test_timing_composition_groups_and_bootstrap_weights(tg):
    lab = tg.composition(np.array([0, 1, 2, 3, 9, 10, 25]))
    assert lab.tolist() == ["", "1to2", "1to2", "3to9", "3to9", "ge10", "ge10"]
    m = tg.measures(np.array([100.0, 100, 100]), np.array([99.0, 95, 100]), np.array([94.0, 93, 95]),
                    np.array([0.01, 0.01, 0.01]))
    w = np.array([2, 0, 3])
    dup = {k: np.repeat(v, w) for k, v in m.items()}
    a = tg.group_stats(np.arange(3), m, w)
    b = tg.group_stats(np.repeat(np.arange(3), w), dup)
    assert a == pytest.approx(b)


def _synthetic_window(rng, D=40, start="2026-01-02"):
    dates = pd.bdate_range(start, periods=D)
    n_hit = rng.choice([0, 1, 2, 4, 12], size=D, p=[0.4, 0.25, 0.15, 0.1, 0.1])
    day = np.repeat(np.arange(D), n_hit)
    C = np.full(len(day), 100.0)
    L = 100 * np.exp(-rng.uniform(0.03, 0.08, len(day)))
    O = np.maximum(100 * np.exp(-rng.uniform(-0.01, 0.06, len(day))), L)
    return dates, n_hit, day, (C, O, L, np.full(len(day), 0.01))


def test_timing_window_table_is_deterministic(tg):
    dates, n_hit, day, args = _synthetic_window(np.random.default_rng(6))
    v = tg.measures(*args)
    a = tg.window_table(dates, day, v, n_hit, dates[0], dates[-1], np.random.default_rng(1))
    b = tg.window_table(dates, day, v, n_hit, dates[0], dates[-1], np.random.default_rng(1))
    assert a == b
    assert a["x_ge_3_stock_days_all_events"] == len(day)
    assert a["groups"]["all"]["n_stock_days"] == len(day)
    g = a["groups"]
    assert sum(g[k]["n_stock_days"] for k in ("days_ge_10_names_hit", "days_1_2_names_hit",
                                              "days_3_9_names_hit") if g[k]) == len(day)
    assert a["sessions_ge_10_names_hit"] == int((n_hit >= 10).sum())
    assert a["x_ge_3_stock_days_on_days_1_2_names_hit"] == int(n_hit[(n_hit >= 1) & (n_hit <= 2)].sum())
    rec = g["all"]
    assert len(rec["share_open_already_3sigma_down_ci95"]) == len(rec["share_open_already_3sigma_down_ci95_mc_se"]) == 2


# ----------------------------------------------------------------------------- timing_g1 (b), trigger, reading

def test_timing_auc_matches_pairs_scipy_and_duplicated_samples(tg):
    rng = np.random.default_rng(12)
    n = 300
    score = np.round(rng.uniform(0, 1, n), 2)                # many ties
    pos = (rng.uniform(0, 1, n) < 0.2 + 0.5 * score).astype(float)
    s1, s0 = score[pos == 1], score[pos == 0]
    pairs = ((s1[:, None] > s0[None, :]) + 0.5 * (s1[:, None] == s0[None, :])).mean()
    assert tg.auc(score, pos) == pytest.approx(pairs, abs=1e-12)
    assert tg.auc(score, pos) == pytest.approx(sst.mannwhitneyu(s1, s0).statistic / (len(s1) * len(s0)), abs=1e-12)
    w = rng.integers(0, 4, n)
    assert tg.auc(score, pos, w) == pytest.approx(tg.auc(np.repeat(score, w), np.repeat(pos, w)), abs=1e-12)
    assert np.isnan(tg.auc(score, np.zeros(n)))


def test_timing_bss_and_its_weights(tg):
    rng = np.random.default_rng(13)
    q = rng.uniform(0, 0.2, 200)
    e = (rng.uniform(0, 1, 200) < q).astype(float)
    c = 0.0338
    assert tg.bss(q, e, c) == pytest.approx(1 - ((q - e) ** 2).sum() / ((c - e) ** 2).sum())
    w = rng.integers(0, 3, 200)
    assert tg.bss(q, e, c, w) == pytest.approx(tg.bss(np.repeat(q, w), np.repeat(e, w), c))


def test_timing_interval_endpoints_carry_their_mc_se(tg):
    d = np.random.default_rng(14).standard_normal(2000)
    iv = tg.interval(np.append(d, np.nan))
    assert iv["resamples"] == 2000
    assert iv["lo"] == pytest.approx(np.quantile(d, 0.025)) and iv["hi"] == pytest.approx(np.quantile(d, 0.975))
    h = np.sqrt(0.025 * 0.975 / 2000)
    assert iv["mc_se_lo"] == pytest.approx((np.quantile(d, 0.025 + h) - np.quantile(d, 0.025 - h)) / 2)
    assert iv["mc_se_hi"] == pytest.approx((np.quantile(d, 0.975 + h) - np.quantile(d, 0.975 - h)) / 2)
    theory = np.sqrt(0.025 * 0.975 / 2000) / sst.norm.pdf(1.96)          # normal tail quantile s.e.
    assert 0.5 * theory < iv["mc_se_lo"] < 2 * theory and 0.5 * theory < iv["mc_se_hi"] < 2 * theory
    rec = {}
    tg.put_interval(rec, "x", iv, 3)
    assert rec == {"x_ci95": [round(iv["lo"], 3), round(iv["hi"], 3)],
                   "x_ci95_mc_se": [round(iv["mc_se_lo"], 4), round(iv["mc_se_hi"], 4)]}
    assert tg.interval([np.nan]) == {"lo": None, "hi": None, "mc_se_lo": None, "mc_se_hi": None, "resamples": 0}


def _arm_b_data(rng, D):
    n = 50 * D
    day = np.repeat(np.arange(D), 50)
    q = rng.uniform(0.005, 0.15, n)
    ew = np.clip(q + rng.normal(0, 0.03, n), 0.001, 0.5)
    e0 = rng.uniform(0, 1, n) < q
    e1 = e0 & (rng.uniform(0, 1, n) < 0.6)
    e2 = rng.uniform(0, 1, n) < 0.5 * q
    return day, q, ew, dict(zip(("x_ge_3_registered_reference", "x_ge_3_and_open_not_already_3sigma_down",
                                 "open_to_low_ge_3sigma"), (e0, e1, e2)))


def test_timing_arm_b_window_point_values_and_determinism(tg):
    D = 60
    dates = pd.bdate_range("2024-01-02", periods=D)
    day, q, ew, events = _arm_b_data(np.random.default_rng(15), D)
    assert tuple(events) == tg.EVENTS
    a = tg.arm_b_window(dates, day, q, ew, events, 0.0338, dates[0], dates[-1], np.random.default_rng(3))
    assert a == tg.arm_b_window(dates, day, q, ew, events, 0.0338, dates[0], dates[-1], np.random.default_rng(3))
    assert a["sessions"] == D and a["stock_days"] == len(day)
    for name, e in events.items():
        rec = a["events"][name]
        assert rec["n_events"] == int(e.sum())
        assert rec["bss_vs_climatology"] == round(tg.bss(q, e, 0.0338), 5)
        assert rec["auc_q"] == round(tg.auc(q, e), 4) and rec["auc_ewma_abs"] == round(tg.auc(ew, e), 4)
        lo, hi = rec["bss_vs_climatology_ci95"]
        assert lo < rec["bss_vs_climatology"] < hi and rec["bss_interval_covers_0"] == (lo <= 0 <= hi)
        for k in ("bss_vs_climatology", "auc_q", "auc_ewma_abs", "auc_q_minus_ewma_abs"):
            assert len(rec[k + "_ci95"]) == 2 and len(rec[k + "_ci95_mc_se"]) == 2
    # a sub-window keeps only its own days
    sub = tg.arm_b_window(dates, day, q, ew, events, 0.0338, dates[10], dates[29], np.random.default_rng(3))
    m = (day >= 10) & (day <= 29)
    assert sub["sessions"] == 20 and sub["stock_days"] == int(m.sum())
    assert sub["events"][tg.EVENTS[2]]["bss_vs_climatology"] == round(tg.bss(q[m], events[tg.EVENTS[2]][m], 0.0338), 5)


def _trigger_inputs(tg, s3, s15, ci3, ci15, e1_ci, e2_ci):
    grp = {"share_open_already_3sigma_down": s3, "share_open_already_3sigma_down_ci95": ci3,
           "share_open_already_1p5sigma_down": s15, "share_open_already_1p5sigma_down_ci95": ci15}
    shares = {tg.PRIMARY: {"groups": {"all": grp, "days_ge_10_names_hit": None}}}

    def ev(ci):
        return {"bss_vs_climatology": (ci[0] + ci[1]) / 2, "bss_vs_climatology_ci95": ci,
                "bss_interval_covers_0": ci[0] <= 0 <= ci[1]}

    arm_b = {tg.PRIMARY: {"events": {tg.EVENTS[0]: ev([0.002, 0.03]), tg.EVENTS[1]: ev(e1_ci),
                                     tg.EVENTS[2]: ev(e2_ci)}}}
    return shares, arm_b


@pytest.mark.parametrize("s15,e2_ci,arm_a,arm_b", [(0.40, [0.004, 0.03], False, False),
                                                   (0.50, [0.004, 0.03], True, False),
                                                   (0.40, [-0.001, 0.03], False, True),
                                                   (0.62, [-0.010, 0.01], True, True)])
def test_timing_trigger_reads_each_arm(tg, s15, e2_ci, arm_a, arm_b):
    shares, ab = _trigger_inputs(tg, 0.2, s15, [0.15, 0.25], [s15 - 0.08, s15 + 0.08], [0.003, 0.03], e2_ci)
    t = tg.trigger(shares, ab)
    assert t["arm_a"]["fires"] is arm_a and t["arm_b"]["fires"] is arm_b and t["fired"] is (arm_a or arm_b)
    assert len(t["arm_a"]["cells"]) == 2                      # a group with no stock-days is skipped
    assert t["arm_a"]["largest_share"]["share"] == max(0.2, s15)
    assert (t["arm_a"]["cells_whose_interval_covers_one_half"] == ["all, g <= -1.5"]) is (abs(s15 - 0.5) <= 0.08)
    assert t["primary_window"] == tg.PRIMARY


def test_timing_trigger_reading_and_consequences_on_synthetic_windows(tg):
    rng = np.random.default_rng(16)
    dates, n_hit, day, args = _synthetic_window(rng, D=60, start="2024-01-02")
    v = tg.measures(*args)
    shares = {lab: tg.window_table(dates, day, v, n_hit, dates[0], dates[-1], np.random.default_rng(k))
              for k, lab in enumerate(("in_sample", tg.PRIMARY))}
    bday, q, ew, events = _arm_b_data(rng, 60)
    arm_b = {tg.PRIMARY: tg.arm_b_window(dates, bday, q, ew, events, 0.0338, dates[0], dates[-1],
                                         np.random.default_rng(3))}
    trig = tg.trigger(shares, arm_b)
    assert trig["fired"] == (trig["arm_a"]["fires"] or trig["arm_b"]["fires"])
    rd = tg.reading(shares, arm_b, trig, 0.0338)
    text = " ".join(rd.values())
    assert ("Trigger fired." if trig["fired"] else "Trigger did not fire.") in rd["trigger"]
    assert "well below" not in text and "not what an order at the open would have saved" in rd["what_it_is_not"]
    assert "mostly overnight" in rd["audit_text_compared"]
    cons = tg.consequences(shares, trig)
    assert cons["applies"] == trig["fired"] and len(cons["asked_by_the_audit_when_fired"]) == 3
    assert ("A3 should state that the trigger fired" in cons["left_to_A3"]) == trig["fired"]
    off = dict(trig, fired=False)
    assert tg.consequences(shares, off)["left_to_A3"].startswith("The trigger did not fire")


def test_timing_alignment_check_refuses_a_mismatch(tg):
    rng = np.random.default_rng(18)
    y = (rng.uniform(0, 1, (30, 4)) < 0.1).astype(float)
    q = rng.uniform(0.01, 0.1, (30, 4))
    q[0] = np.nan
    qa = qs = np.full((30, 4), 0.05)
    ok = np.isfinite(q)
    b = tg.bss(q[ok], y[ok], 0.0338)
    got, rec = tg.alignment_check(q, y, qa, qs, 0.0338, {"tail_forecast": {"n": int(ok.sum()),
                                                                             "bss_vs_climatology": b + 5e-5}})
    assert (got == ok).all() and rec["n_stock_days"] == int(ok.sum())
    for bad in ({"n": int(ok.sum()) - 1, "bss_vs_climatology": b}, {"n": int(ok.sum()), "bss_vs_climatology": b + 2e-4}):
        with pytest.raises(SystemExit) as e:
            tg.alignment_check(q, y, qa, qs, 0.0338, {"tail_forecast": bad})
        assert e.value.code == 2
