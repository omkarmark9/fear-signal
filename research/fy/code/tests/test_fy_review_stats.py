"""Review (statistics) of LIVE_LETF: regression tests for the confirmed findings S1 and S2 (LIVE_LETF.md, section
"Review (statistics)"). Synthetic data only; nothing here reads data/raw.

S1  fy_calib's G1 slope and coverage standard errors treated ~10^5-10^6 study rows as independent; rows of one
    origin share one market path and adjacent origins share up to 25 of their 30 sessions. The study now also reports
    a cluster-robust (CR1 sandwich) standard error over blocks of 13 consecutive origin dates (G2's block).
S2  fyl_state built the live filter's rf_t d_t with d_t = days since the previous session (backward), while the fit
    (letf_data.accrual_master, "fwd") and section 6.1 use d_t = days from t to the next session (forward).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import fy_calib as CAL
import fyl_state as S


# --------------------------------------------------------------------------------------------- S1: G1 errors

def _clustered_logit(rng, G=60, m=300):
    """G clusters of m rows: the forecast's logit moves with the cluster and a shock common to the cluster's rows
    moves the outcomes, so rows of one cluster are dependent (as rows of one origin date are in the study)."""
    xg = rng.normal(-1.0, 1.0, G)
    x = np.repeat(xg, m) + rng.normal(0.0, 0.3, G * m)
    u = np.repeat(rng.normal(0.0, 0.7, G), m)
    y = rng.random(G * m) < 1.0 / (1.0 + np.exp(-(x + u)))
    return 1.0 / (1.0 + np.exp(-x)), y, np.repeat(np.arange(G), m)


def test_logistic_recal_cluster_robust_se_matches_the_spread_of_the_slope():
    rng = np.random.default_rng(20261218)
    b, se_iid, se_cl = [], [], []
    for _ in range(40):
        p, y, cl = _clustered_logit(rng)
        r = CAL.logistic_recal(p, y, clusters=cl)
        b.append(r["b"])
        se_iid.append(r["se_b"])
        se_cl.append(r["se_b_cluster"])
        assert r["n_clusters"] == 60
    sd = float(np.std(b, ddof=1))
    assert float(np.median(se_iid)) < 0.5 * sd                     # the iid error is far too small here
    assert 0.6 * sd < float(np.median(se_cl)) < 1.5 * sd            # the clustered one matches the spread


def test_logistic_recal_without_clusters_is_unchanged():
    rng = np.random.default_rng(3)
    p, y, _cl = _clustered_logit(rng, G=20, m=200)
    r = CAL.logistic_recal(p, y)
    assert r["b"] is not None and r["se_b"] > 0
    assert r.get("se_b_cluster") is None


def _rows_with_origins(rng, n_orig=120, m=150):
    """Resolved rows of one gate exit and hold rows at n_orig origin dates; a shock common to an origin's rows."""
    out = []
    days = pd.bdate_range("2007-01-03", periods=n_orig * 5)[::5]
    for i, o in enumerate(days):
        o = str(o.date())
        zg = rng.normal(-1.5, 1.0)                      # the forecasts move with the origin's state
        for H in (5, 10, 30):
            z = zg + rng.normal(0.0, 0.4, m)
            p_tp = 1 / (1 + np.exp(-z))
            p_st = (1 - p_tp) * 0.3
            shock = rng.normal(0.0, 0.8)
            q = 1 / (1 + np.exp(-(z + shock)))
            u = rng.random(m)
            cat = np.where(u < q, 0, np.where(u < q + (1 - q) * 0.3, 1, 2))
            out.append(pd.DataFrame({"origin": o, "max_hold": H, "hold_eff": H, "tp": 0.2, "stop": 0.15, "cat": cat,
                                     "p_tp_m": p_tp, "p_stop_m": p_st, "R_hold": np.nan, "r_q05_m": np.nan,
                                     "r_q25_m": np.nan, "r_q75_m": np.nan, "r_q95_m": np.nan}))
            R = rng.normal(0.0, 0.1, m) + rng.normal(0.0, 0.05)
            out.append(pd.DataFrame({"origin": o, "max_hold": H, "hold_eff": H, "tp": np.nan, "stop": np.nan,
                                     "cat": 2, "p_tp_m": 0.0, "p_stop_m": 0.0, "R_hold": R,
                                     "r_q05_m": -0.1645, "r_q25_m": -0.0674, "r_q75_m": 0.0674, "r_q95_m": 0.1645}))
    return pd.concat(out, ignore_index=True)


def test_g1_reports_errors_clustered_by_blocks_of_origin_dates():
    rows = _rows_with_origins(np.random.default_rng(11))
    G = CAL.g1(rows, "m")
    n_blocks = math.ceil(120 / CAL.BLOCK)
    for H, v in G.items():
        for kind in ("tp", "stop"):
            assert v[kind]["n_clusters"] == n_blocks, (H, kind)
            assert v[kind]["se_b_cluster"] is not None and v[kind]["se_b_cluster"] > 0
        assert v["tp"]["se_b_cluster"] > 2 * v["tp"]["se_b"], H      # a common shock per origin
        for c in ("cov50", "cov90"):
            assert v[c]["n_clusters"] == n_blocks
            assert v[c]["se_cluster"] > 0
    # the verdict itself is unchanged: point estimates against the bounds, as section 17.2 writes it
    ok, fails = CAL.g1_verdict(G)
    assert isinstance(ok, bool) and isinstance(fails, list)


# --------------------------------------------------------------------------------------------- S2: accrual

def test_state_accrual_is_forward_like_the_fit():
    # Thursday 2026-12-10 .. Thursday 2026-12-17; the session after the last is Friday 2026-12-18
    dates = pd.DatetimeIndex(["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"])
    d = S.state_accrual(dates, "2026-12-18")
    assert np.allclose(d * 360.0, [1, 3, 1, 1, 1, 1])               # the Friday carries the weekend (6.1)
    # a state ending on a Friday before a Monday holiday-free week: the last session carries 3 days
    d2 = S.state_accrual(pd.DatetimeIndex(["2026-12-17", "2026-12-18"]), "2026-12-21")
    assert np.allclose(d2 * 360.0, [1, 3])
    # Christmas: Thursday 2026-12-24 (half day) to Monday 2026-12-28
    d3 = S.state_accrual(pd.DatetimeIndex(["2026-12-23", "2026-12-24"]), "2026-12-28")
    assert np.allclose(d3 * 360.0, [1, 4])


def test_state_accrual_matches_letf_data_forward_accrual():
    import letf_data as LD                                            # the fit's convention (pure function)
    dates = pd.bdate_range("2026-06-01", "2026-12-17")
    nxt = "2026-12-18"
    assert np.allclose(S.state_accrual(dates, nxt), LD.accrual(dates, timing="fwd", next_date=nxt))


class _SpyModel:
    """Passes every call to the run's model and records the rfd each filter_state call receives."""

    def __init__(self, base):
        self._base = base
        self.rfd = []

    def __getattr__(self, name):
        return getattr(self._base, name)

    def filter_state(self, params, key, group, R, rfd, reaction):
        self.rfd.append((str(key), np.asarray(rfd, dtype=float).copy()))
        return self._base.filter_state(params, key, group, R, rfd, reaction)


def test_am_state_feeds_the_filter_forward_accrual(tmp_path, monkeypatch):
    """A full synthetic am run (fyl_world): every rfd that am_state hands to filter_state is the run's rf times the
    forward accrual of the state's dates, the last one running to the entry session T."""
    import fyl_common as C
    import fyl_world as W
    T = "2026-12-18"
    w, mk = W.prepare(tmp_path / "w", T)
    acc = []
    real = S.state_accrual

    def spy_acc(dates, next_session):
        out = real(dates, next_session)
        acc.append((pd.DatetimeIndex(dates), str(next_session), out.copy()))
        return out

    monkeypatch.setattr(S, "state_accrual", spy_acc)
    spy = {}

    def mk_spy(now):
        c = mk(now)
        if "m" not in spy:
            spy["m"] = _SpyModel(c.get_model())
        c.model = spy["m"]
        return c

    out = W.am(w, mk_spy, T)
    assert out["finish"]["exit"] == C.DONE, out["finish"]
    calls = spy["m"].rfd
    assert calls and len(acc) >= len(calls)
    snap = (w.root / "data/raw/letf/live/runs/2026-12-18_am/state_snapshot.json")
    import json
    rf = {k: float(v["U"]["rf"]) for k, v in json.loads(snap.read_text())["underlyings"].items()}
    by_len = {}
    for dates, nxt, d in acc:
        assert nxt == T and dates[-1] == pd.Timestamp("2026-12-17")
        assert np.allclose(d * 360.0, np.r_[np.diff(dates.values).astype("timedelta64[D]").astype(float), 1.0])
        by_len.setdefault(len(d), d)
    for key, rfd in calls:
        d = by_len[len(rfd)]
        assert np.allclose(rfd, rf[key] * d, rtol=0, atol=1e-15), key
        fri = [i for i, t in enumerate(acc[0][0][:-1]) if t.day_of_week == 4]
        if len(rfd) == len(acc[0][2]) and fri and rf[key] > 0:
            assert np.isclose(rfd[fri[-1]] / rfd[-1], 3.0)          # a Friday carries 3 days, as in the fit
