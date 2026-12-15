"""Tests for research.single.events on synthetic data with known answers.

Run: python -B research/single/tests/test_events.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _synth as S  # noqa: E402

S.setup_paths()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research.single import events as E  # noqa: E402

CAL = S.calendar()
MK, MR = S.market(CAL, seed=0)
RQ = MR["QQQ"]
PROFILE = {0: 0.02, 1: 0.005, 2: 0.005, 3: 0.005, 4: 0.005}  # CAR[0,4] = 4%


def _events(rows):
    """rows: (ticker, event_type, session index[, dict of extra columns])."""
    out = []
    for r in rows:
        extra = r[3] if len(r) > 3 else {}
        out.append({"ticker": r[0], "event_type": r[1], "event_date": CAL[r[2]], **extra})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 1. ARs
def test_planted_ar_exact():
    betas = {"AAA": 0.8, "BBB": 1.2, "CCC": 1.5, "DDD": 2.0}
    i0s = [300, 500, 700, 900]
    planted = [(t, i, PROFILE) for t in betas for i in i0s]
    px, rets = S.stocks(CAL, RQ, betas, idio_sd=0.0, planted=planted, seed=1)
    ev = _events([(t, "lockup", i) for t in betas for i in i0s])
    P = E.build_panel(px, ev, market=MK)
    ar = P.ar
    assert ar.shape == (16, 61) and list(ar.columns) == list(range(-20, 41))
    assert (P.meta["beta_source"] == "own").all()
    for eid, row in P.meta.iterrows():
        assert abs(row["beta"] - betas[row["ticker"]]) < 1e-9, (eid, row["beta"])
    want = np.zeros(61)
    for rel, v in PROFILE.items():
        want[rel + 20] = v
    assert np.allclose(ar.to_numpy(), want[None, :], atol=1e-12)
    assert np.allclose(E.car(P, 0, 4), 0.04, atol=1e-12)
    assert np.allclose(E.car(P, -20, -1), 0.0, atol=1e-12)
    # clean days: the earlier event's [-10, +10] zone is cut from the next event's window
    second = P.meta[P.meta["i0"] == 500]
    assert (second["n_clean"] == 230 - 21).all(), second["n_clean"].tolist()
    # raw and beta = 1 versions
    raw = E.build_panel(px, ev, market=MK, model="raw").ar
    b1 = E.build_panel(px, ev, market=MK, model="beta1").ar
    eid = "CCC|lockup|" + CAL[700].strftime("%Y-%m-%d")
    for rel in (-5, 0, 3, 40):
        assert abs(raw.at[eid, rel] - rets["CCC"][700 + rel]) < 1e-12
        assert abs(b1.at[eid, rel] - (rets["CCC"][700 + rel] - RQ[700 + rel])) < 1e-12
    # benchmark choice: against SPY the beta differs and the planted AR is no longer exact
    Ps = E.build_panel(px, ev, market=MK, benchmark="SPY")
    assert Ps.benchmark == "SPY" and not np.allclose(Ps.meta["beta"], P.meta["beta"])


def test_bhar_formula():
    betas = {"AAA": 1.3}
    px, rets = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=2, planted=[("AAA", 600, PROFILE)])
    ev = _events([("AAA", "lockup", 600)])
    for model in E.MODELS:
        P = E.build_panel(px, ev, market=MK, model=model)
        b = float(P.meta["beta"].iloc[0])
        a_, z = 1, 60
        gi = np.prod(1 + rets["AAA"][600 + a_: 600 + z + 1])
        gm = np.prod(1 + b * RQ[600 + a_: 600 + z + 1])
        got = float(E.bhar(P, a_, z).iloc[0])
        assert abs(got - (gi - gm)) < 1e-10, (model, got, gi - gm)
    assert float(E.build_panel(px, ev, market=MK, model="raw").meta["beta"].iloc[0]) == 0.0


def test_prior_beta_for_short_history():
    betas = {"AAA": 0.9, "BBB": 1.4, "CCC": 1.9, "NEW": 1.6, "MID": 1.6}
    first = {"NEW": 880, "MID": 850}  # listings that start late
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=3, first=first)
    ev = _events([("AAA", "x", 500), ("BBB", "x", 600), ("CCC", "x", 700), ("NEW", "x", 900), ("MID", "x", 900)])
    P = E.build_panel(px, ev, market=MK)
    m = P.meta.set_index("ticker")
    own = m.loc[["AAA", "BBB", "CCC"]]
    assert (own["beta_source"] == "own").all()
    assert P.prior["source"] == "panel" and abs(P.prior["mu"] - own["beta_ols"].mean()) < 1e-12
    # NEW: listed 20 sessions before day 0 -> no clean day in [-250, -21] -> the prior mean
    assert m.at["NEW", "beta_source"] == "prior" and m.at["NEW", "n_clean"] == 0
    assert abs(m.at["NEW", "beta"] - P.prior["mu"]) < 1e-12 and np.isnan(m.at["NEW", "sigma"])
    # MID: listed 50 sessions before -> 10 <= n_clean < 40 -> precision-weighted update
    assert m.at["MID", "beta_source"] == "shrunk" and 10 <= m.at["MID", "n_clean"] < 40
    lo, hi = sorted([P.prior["mu"], m.at["MID", "beta_ols"]])
    assert lo - 1e-12 <= m.at["MID", "beta"] <= hi + 1e-12
    assert m.at["MID", "var_beta"] < P.prior["tau"] ** 2
    # a user prior overrides the panel prior
    P2 = E.build_panel(px, ev, market=MK, beta_prior=(1.7, 0.3))
    assert abs(P2.meta.set_index("ticker").at["NEW", "beta"] - 1.7) < 1e-12 and P2.prior["source"] == "user"
    # events that cannot be placed are reported, not silently dropped
    bad = pd.concat([ev, pd.DataFrame([{"ticker": "ZZZ", "event_type": "x", "event_date": CAL[100]},
                                       {"ticker": "AAA", "event_type": "x", "event_date": "2030-01-02"}])])
    P3 = E.build_panel(px, bad, market=MK)
    assert len(P3.meta) == 5 and len(P3.dropped) == 2
    # a weekend event date moves to Monday and is flagged
    sat = CAL[500] + pd.Timedelta(days=(5 - CAL[500].weekday()) % 7)
    P4 = E.build_panel(px, pd.DataFrame([{"ticker": "AAA", "event_type": "x", "event_date": sat}]), market=MK)
    assert P4.meta["day0"].iloc[0].weekday() == 0 and bool(P4.meta["day0_shifted"].iloc[0])


def test_preregistered_nk_beta():
    """est_window='all', shrink='nk': w b_OLS + (1 - w) panel median, w = n / (n + 60)."""
    betas = {"AAA": 0.9, "BBB": 1.4, "CCC": 1.9, "NEW": 1.6}
    px, rets = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=5, first={"NEW": 880})
    ev = _events([("AAA", "x", 500), ("AAA", "x", 520), ("BBB", "x", 600), ("CCC", "x", 700), ("NEW", "x", 900)])
    P = E.build_panel(px, ev, market=MK, est_window="all", shrink="nk")
    n = len(CAL)
    zones = {"AAA": [500, 520], "BBB": [600], "CCC": [700], "NEW": [900]}
    ols, se2, ncl = {}, {}, {}
    for t, i0s in zones.items():
        keep = np.zeros(n, bool)
        keep[{"NEW": 880}.get(t, 0) + 1:] = True  # the first return needs a prior close
        for i in i0s:
            keep[i - 10: i + 11] = False
        y, x = np.asarray(rets[t], float), np.asarray(RQ, float)
        keep &= np.isfinite(y) & np.isfinite(x)
        y, x = y[keep], x[keep]
        b, a = np.polyfit(x, y, 1)
        e = y - a - b * x
        ols[t], ncl[t] = b, len(y)
        se2[t] = (e @ e) / (len(y) - 2) / ((x - x.mean()) @ (x - x.mean()))
    assert ncl["AAA"] == (n - 1) - 41 and ncl["CCC"] == (n - 1) - 21  # post-event sessions are used
    med = float(np.median(list(ols.values())))
    bb = np.array(list(ols.values()))
    tau2 = max(bb.var(ddof=1) - np.mean(list(se2.values())), 0.01)
    assert P.prior["source"] == "panel_median" and abs(P.prior["mu"] - med) < 1e-12 and P.prior["n_events"] == 4
    for eid, row in P.meta.iterrows():
        t = row["ticker"]
        w = ncl[t] / (ncl[t] + 60.0)
        assert row["beta_source"] == "nk" and row["n_clean"] == ncl[t]
        assert abs(row["beta"] - (w * ols[t] + (1 - w) * med)) < 1e-10, (eid, row["beta"])
        assert abs(row["var_beta"] - (w * w * se2[t] + (1 - w) ** 2 * tau2)) < 1e-12
    a1, a2 = P.meta[P.meta["ticker"] == "AAA"]["beta"]
    assert a1 == a2  # one sample per name
    for bad in ({"shrink": "ols"}, {"est_window": "pre"}, {"shrink_k": 0}):
        try:
            E.build_panel(px, ev, market=MK, **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"build_panel accepted {bad}")


# ---------------------------------------------------------------- 2-4. inference on noisy data
def _noisy_panel(seed=4, n_events=30, effect=True):
    tick = [f"S{j}" for j in range(6)]
    betas = {t: 0.8 + 0.25 * j for j, t in enumerate(tick)}
    i0s = [280 + 31 * j for j in range(n_events)]  # one event every ~6 weeks, 2023-2026
    rows, planted = [], []
    for j, i in enumerate(i0s):
        t = tick[j % 6]
        rows.append((t, "lockup", i, {"dose": float(j % 10)}))
        if effect:
            planted.append((t, i, PROFILE))
        rows.append((tick[(j + 3) % 6], "null", i + 12, {"dose": float(j % 10)}))
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.015, seed=seed, planted=planted)
    return E.build_panel(px, _events(rows), market=MK)


def test_inference_recovers_planted_effect():
    P = _noisy_panel()
    r = E.event_test(P, (0, 4), event_type="lockup", B=9999, seed=1)
    assert r["n_events"] == 30 and r["n_episodes"] == 30, (r["n_events"], r["n_episodes"])
    assert abs(r["mean"] - 0.04) < 4 * r["se"], (r["mean"], r["se"])
    assert r["p_t"] < 1e-3 and r["p_bmp_kp"] < 1e-3 and r["p_wcb"] < 0.01 and r["p_sign"] < 0.01, r
    assert r["bmp_n"] == 30 and abs(r["kp_factor"] - 1.0) < 1e-9  # disjoint windows: no KP adjustment
    n = E.event_test(P, (0, 4), event_type="null", B=9999, seed=1)
    assert abs(n["t"]) < 4 and abs(n["t_bmp_kp"]) < 4 and n["p_wcb"] > 1e-3, n
    # event level gives the same answer when every episode is one event
    ev_ = E.event_test(P, (0, 4), event_type="lockup", level="event", B=999)
    assert abs(ev_["mean"] - r["mean"]) < 1e-12
    bt = E.event_test_by_type(P, (0, 4), B=999)
    assert list(bt.index) == ["lockup", "null"] and bt.at["lockup", "p_t"] < 1e-3
    # one-sided alternatives
    g = E.event_test(P, (0, 4), event_type="lockup", alternative="greater", B=999)
    l_ = E.event_test(P, (0, 4), event_type="lockup", alternative="less", B=999)
    assert g["p_t"] < 1e-3 and l_["p_t"] > 0.99
    # BHAR measure runs; BMP fields are NaN for it by design
    bh = E.event_test(P, (0, 20), event_type="lockup", measure="bhar", B=999)
    assert bh["n_events"] == 30 and np.isnan(bh["t_bmp"]) and bh["mean"] > 0


def test_episode_merging():
    betas = {t: 1.0 for t in "ABCDEFG"}
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=5)
    i = 600
    ev = _events([("A", "idx", i), ("B", "idx", i), ("C", "idx", i + 3), ("D", "idx", i + 9),
                  ("E", "idx", i + 30), ("F", "other", i), ("G", "idx", i + 31)])
    P = E.build_panel(px, ev, market=MK)
    c0 = E.episode_counts(P, (0, 0), k=5)
    # (0,0): {A,B,C} (same day; C starts 3 sessions after B), {D} (6 after C), {E,G} (G starts 1 after E)
    assert c0.loc["idx"].tolist() == [6, 3] and c0.loc["other"].tolist() == [1, 1], c0
    c10 = E.episode_counts(P, (0, 10), k=5)
    # (0,10): D's window overlaps C's -> {A,B,C,D}; E starts 21 after D's start, after D's window ends
    assert c10.loc["idx"].tolist() == [6, 2], c10
    # the pre-registered rule merges on day 0 only, whatever the window
    Pd = E.build_panel(px, ev, market=MK, episode_rule="day0")
    assert Pd.episode_rule == "day0" and E.episode_counts(Pd, (0, 10), k=5).loc["idx"].tolist() == [6, 3]
    assert E.merge_episodes(P, (0, 10), 5, rule="day0").equals(E.merge_episodes(P, (0, 0), 5))
    assert E.event_test(Pd, (0, 10), event_type="idx", B=999)["n_episodes"] == 3
    assert E.subset_panel(Pd, event_type="idx").episode_rule == "day0"
    try:
        E.build_panel(px, ev, market=MK, episode_rule="calendar")
    except ValueError:
        pass
    else:
        raise AssertionError("bad episode_rule accepted")
    eps = E.merge_episodes(P, (0, 0), 5)
    m = P.meta.assign(ep=eps)
    assert m.loc[m["ticker"].isin(["A", "B", "C"]), "ep"].nunique() == 1
    assert m.loc[m["ticker"] == "F", "ep"].iloc[0].startswith("other#")
    r = E.event_test(P, (0, 0), event_type="idx", B=999)
    assert r["n_events"] == 6 and r["n_episodes"] == 3 and r["n_units"] == 3
    tab = E.episode_frame(P, E.car(P, 0, 0), eps)
    first = tab.loc[tab["n_events"] == 3]
    want = E.car(P, 0, 0)[m["ticker"].isin(["A", "B", "C"]).to_numpy()].mean()
    assert len(first) == 1 and abs(first["value"].iloc[0] - want) < 1e-15
    # single linkage chains: starts 0, 4, 8, 12 (each within 5 of the previous) form one group
    assert E.merge_intervals([0, 4, 8, 12], [0, 4, 8, 12], k=5).tolist() == [0, 0, 0, 0]
    assert E.merge_intervals([0, 6, 12], [0, 6, 12], k=5).tolist() == [0, 1, 2]
    # unsorted input: (0,7) and (6,10) overlap; (12,20) starts after 10 and 6 sessions after 6
    assert E.merge_intervals([12, 0, 6], [20, 7, 10], k=0).tolist() == [1, 0, 0]
    assert E.merge_intervals([12, 0, 6], [20, 7, 10], k=6).tolist() == [0, 0, 0]


def test_wild_cluster_bootstrap():
    # exact enumeration on a hand example: y = (1, 2, 3), three clusters, t = 2 / sqrt(1/3);
    # of the 8 sign vectors only all-plus and all-minus reach |t| (the others give
    # |t*| = 0, 0.459, 1.109) -> p = 2/8
    w = E.wild_cluster_bootstrap_mean([1.0, 2.0, 3.0], ["a", "b", "c"], B=9999)
    assert w["enumerated"] and w["B"] == 8 and abs(w["p"] - 0.25) < 1e-12, w
    assert abs(w["t"] - 2 / np.sqrt(1 / 3)) < 1e-12
    assert E.wild_cluster_bootstrap_mean([1.0, 1.0, 1.0], ["a", "b", "c"])["t"] == 0.0  # zero CR1 variance
    rng = np.random.default_rng(7)
    G, N, reps = 20, 40, 400
    cl = np.repeat(np.arange(G), N // G)
    rej0 = rej1 = 0
    for rep in range(reps):
        u = rng.normal(0, 1, N) + 0.7 * rng.normal(0, 1, G)[cl]  # within-cluster correlation
        rej0 += E.wild_cluster_bootstrap_mean(u, cl, B=399, seed=rep)["p"] <= 0.05
        rej1 += E.wild_cluster_bootstrap_mean(u + 0.9, cl, B=399, seed=rep)["p"] <= 0.05
    size, power = rej0 / reps, rej1 / reps
    assert 0.015 <= size <= 0.09, size
    assert power >= 0.9, power
    assert E.wild_cluster_bootstrap_mean([1.0, 2.0], ["a", "a"])["G"] == 1  # one cluster: no test
    webb = E.wild_cluster_bootstrap_mean(rng.normal(1, 1, 30), np.arange(30) % 15, weights="webb", B=999)
    assert webb["p"] < 0.05


def test_kp_adjustment():
    tick = [f"K{j:02d}" for j in range(20)]
    betas = {t: 1.0 for t in tick}
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.01, common_sd=0.01, seed=8)  # residual corr ~ 0.5
    same = E.build_panel(px, _events([(t, "z", 700) for t in tick]), market=MK)
    r = E.event_test(same, (0, 4), event_type="z", level="event", B=999)
    assert 0.35 <= r["kp_rbar"] <= 0.65, r["kp_rbar"]
    want = np.sqrt((1 - r["kp_rbar"]) / (1 + 19 * r["kp_rbar"]))
    assert abs(r["kp_factor"] - want) < 1e-12 and r["kp_factor"] < 0.35
    assert abs(r["t_bmp_kp"] - r["t_bmp"] * r["kp_factor"]) < 1e-12
    assert E.event_test(same, (0, 4), event_type="z", B=999)["n_episodes"] == 1
    apart = E.build_panel(px, _events([(t, "z", 300 + 40 * j) for j, t in enumerate(tick)]), market=MK)
    ra = E.event_test(apart, (0, 4), event_type="z", level="event", B=999)
    assert ra["kp_rbar"] == 0.0 and ra["kp_pairs_overlapping"] == 0 and ra["kp_factor"] == 1.0
    # direct check of the overlap weighting: two units, half-overlapping windows, identical residuals
    s = pd.Series(np.random.default_rng(0).normal(size=60), index=pd.bdate_range("2024-01-01", periods=60))
    k = E.kp_rbar([s, s], np.array([0, 5]), np.array([9, 14]), min_obs=20)
    assert abs(k["rbar"] - 0.5) < 1e-12  # rho 1 x overlap 5 / sqrt(10 x 10)


def test_calendar_time_alpha():
    tick = [f"C{j}" for j in range(6)]
    betas = {t: 0.9 + 0.2 * j for j, t in enumerate(tick)}
    daily_ar = {rel: 0.004 for rel in range(1, 41)}
    i0s = [300 + 70 * j for j in range(12)]
    planted = [(tick[j % 6], i, daily_ar) for j, i in enumerate(i0s)]
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=9, planted=planted)
    P = E.build_panel(px, _events([(tick[j % 6], "long", i) for j, i in enumerate(i0s)]), market=MK)
    r = E.calendar_time_alpha(P, (1, 40), event_type="long")
    assert r["n_days"] == 12 * 40, r["n_days"]
    assert abs(r["alpha"] - 0.004) < 0.0015 and r["t_alpha"] > 5, r
    assert abs(r["mean_ar"] - 0.004) < 0.0015 and r["t_mean_ar"] > 5
    assert abs(r["beta"] - np.mean(list(betas.values()))) < 0.3
    s = E.calendar_ar_series(P, (1, 40), event_type="long")
    assert (s["n_active"] == 1).all() and len(s) == 480


def test_dose_response():
    gates, _ = E.repo_modules()
    tick = [f"D{j}" for j in range(5)]
    betas = {t: 1.0 for t in tick}
    rng = np.random.default_rng(10)
    dose = rng.uniform(0, 9, 60)
    i0s = [270 + 16 * j for j in range(60)]
    planted = [(tick[j % 5], i, {0: 0.01 + 0.02 * np.sqrt(dose[j])}) for j, i in enumerate(i0s)]
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.01, seed=11, planted=planted)
    ev = _events([(tick[j % 5], "dose", i, {"size": float(dose[j])}) for j, i in enumerate(i0s)])
    P = E.build_panel(px, ev, market=MK)
    dr = E.dose_response(P, "size", (0, 0), event_type="dose", new_dose=4.0, level=0.90)
    s = dr.loc["sqrt"]
    assert abs(s["b"] - 0.02) < 4 * s["se_b"] and abs(s["a"] - 0.01) < 4 * s["se_a"], s
    assert s["p_b"] < 1e-6 and dr.loc["sqrt", "r2"] > dr.loc["identity", "r2"]
    assert s["pi_lo"] < 0.05 < s["pi_hi"] and s["pi_emp_lo"] < 0.05 < s["pi_emp_hi"]
    # the CR1 covariance matches the repo's gates.ols_cluster
    v = E.car(P, 0, 0)
    eps = E.merge_episodes(P, (0, 0), 5)
    X = np.column_stack([np.ones(len(v)), E.TRANSFORMS["sqrt"](P.meta["size"].to_numpy())])
    mine = E._ols_cr1(v.to_numpy(), X, eps.to_numpy())
    theirs = gates.ols_cluster(v.to_numpy(), X, pd.factorize(eps)[0])
    assert np.allclose(mine["se"], theirs["se"], rtol=1e-12) and np.allclose(mine["b"], theirs["b"])
    assert np.allclose(E.TRANSFORMS["log1p"](np.array([-3.0, 0.0, 3.0])), [-np.log(4), 0, np.log(4)])


def test_eb_shrink():
    m = pd.Series([0.05, 0.01, -0.02, 0.03, 0.00], index=list("abcde"))
    se = pd.Series([0.01, 0.02, 0.03, 0.01, 0.05], index=list("abcde"))
    out = E.eb_shrink(m, se)
    # independent DerSimonian-Laird computation
    w = 1 / se.to_numpy() ** 2
    mu_fe = (w * m.to_numpy()).sum() / w.sum()
    Q = (w * (m.to_numpy() - mu_fe) ** 2).sum()
    tau2 = max(0.0, (Q - 4) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se.to_numpy() ** 2 + tau2)
    mu = (ws * m.to_numpy()).sum() / ws.sum()
    B = se.to_numpy() ** 2 / (se.to_numpy() ** 2 + tau2)
    assert abs(out.attrs["tau2"] - tau2) < 1e-15 and abs(out.attrs["mu"] - mu) < 1e-15
    assert np.allclose(out["shrunk_mean"], mu + (1 - B) * (m.to_numpy() - mu))
    lo = np.minimum(m.to_numpy(), mu) - 1e-15
    hi = np.maximum(m.to_numpy(), mu) + 1e-15
    assert ((out["shrunk_mean"] >= lo) & (out["shrunk_mean"] <= hi)).all()
    assert out.loc["e", "weight_on_raw"] < out.loc["a", "weight_on_raw"]  # bigger se, more shrinkage
    assert (out["post_sd"] <= out["se"] + 1e-15).all()
    z = E.eb_shrink(m, se, target="zero")
    assert z.attrs["mu"] == 0.0 and (np.abs(z["shrunk_mean"]) <= np.abs(m) + 1e-15).all()
    two = E.eb_shrink(m.iloc[:2], se.iloc[:2])
    assert not two.attrs["shrunk"] and np.allclose(two["shrunk_mean"], m.iloc[:2])
    P = _noisy_panel(seed=12)
    tm = E.eb_type_means(P, (0, 4))
    assert set(tm.index) == {"lockup", "null"} and (tm["n_episodes"] == 30).all()


def test_multiple_testing():
    p = {"h1": 0.001, "h2": 0.01, "h3": 0.02, "h4": 0.04, "h5": 0.5}
    a = E.adjust_pvalues(p, alpha=0.05)
    assert a["holm_pass"].tolist() == [True, True, False, False, False]
    assert np.allclose(a["holm_adj"], [0.005, 0.04, 0.06, 0.08, 0.5])
    assert np.allclose(a["bh_q"], [0.005, 0.025, 0.02 * 5 / 3, 0.05, 0.5])
    assert a["bh_pass"].tolist() == [True, True, True, True, False]
    assert np.allclose(a["holm_threshold"], [0.01, 0.0125, 0.05 / 3, 0.025, 0.05])
    rng = np.random.default_rng(13)
    M = np.column_stack([rng.normal(0.4, 1, 300) for _ in range(3)] + [rng.normal(0, 1, 300) for _ in range(3)])
    sm = E.stepm_matrix(M, list("abcdef"), alpha=0.10, B=1000)
    assert sm["stepm_reject"].tolist() == [True, True, True, False, False, False], sm
    M2 = M.copy()
    M2[:, 3] -= 0.4
    s2 = E.stepm_matrix(M2, list("abcdef"), alpha=0.10, B=1000, two_sided=True)
    assert s2.loc["d", "direction"] == -1 and s2.loc["a", "direction"] == 1 and not s2.loc["e", "stepm_reject"]
    P = _noisy_panel(seed=14)
    hyps = [{"name": "lockup_0_4", "event_type": "lockup", "window": (0, 4)},
            {"name": "lockup_5_20", "event_type": "lockup", "window": (5, 20)},
            {"name": "null_0_4", "event_type": "null", "window": (0, 4)}]
    rh = E.run_hypotheses(P, hyps, alpha=0.10, B=999, stepm_B=500)
    assert bool(rh.loc["lockup_0_4", "holm_pass"]) and bool(rh.loc["lockup_0_4", "stepm_reject"])
    assert not bool(rh.loc["null_0_4", "stepm_reject"])
    se_ = E.stepm_episodes(P, [(0, 4), (0, 1), (5, 20)], event_type="lockup", B=500)
    assert bool(se_.loc["lockup[0,4]", "stepm_reject"]) and se_.attrs["n_episodes"] == 30


def test_regime_tags():
    cal = pd.bdate_range("2024-01-01", periods=60)
    vix = np.full(60, 16.0)
    vix[55:59] = [19.99, 20.0, 29.99, 30.0]
    v3 = vix * 1.1
    v3[57], v3[58] = 29.99, 29.0
    spy = np.full(60, 100.0)
    spy[51:56] = [99.5, 99.0, 98.5, 98.0, 97.0]
    spy[56:] = 97.0
    smh = np.full(60, 100.0)
    smh[51:56] = [98.0, 96.0, 95.0, 94.5, 94.0]
    smh[56:] = 94.0
    rows = []
    for t, x in (("^VIX", vix), ("^VIX3M", v3), ("SPY", spy), ("SMH", smh)):
        rows.append(pd.DataFrame({"date": cal, "ticker": t, "open": x, "high": x, "low": x, "close": x}))
    tags = E.regime_tags(pd.concat(rows, ignore_index=True))
    d = tags.iloc
    assert [d[i]["vix_band"] for i in (54, 55, 56, 57, 58)] == ["calm", "calm", "elevated", "elevated", "high"]
    assert [d[i]["regime"] for i in (55, 56)] == ["calm", "volatile"]
    assert pd.isna(d[49]["selloff_day"]) and not bool(d[50]["selloff_day"])  # needs 50 prior closes
    assert [bool(d[i]["selloff_day"]) for i in (55, 56, 57, 58)] == [False, False, True, True]
    assert [bool(d[i]["inverted"]) for i in (56, 57, 58)] == [False, True, True]
    assert bool(d[55]["broad_selloff"]) and not bool(d[54]["broad_selloff"])
    assert bool(d[53]["sector_selloff"]) and not bool(d[54]["sector_selloff"]) and not bool(d[55]["sector_selloff"])
    assert pd.isna(d[3]["broad_selloff"])  # fewer than 5 prior sessions
    assert cal[59].weekday() == 4  # a Friday
    sat = cal[59] + pd.Timedelta(days=1)
    at = E.tags_at(tags, [sat, cal[58], cal[-1] + pd.Timedelta(days=10), "2023-06-01"])
    assert at.iloc[0]["tag_date"] == cal[59] and at.iloc[0]["vix"] == 16.0 and at.iloc[0]["vix_band"] == "calm"
    assert at.iloc[1]["vix_band"] == "high" and at.iloc[1]["tag_date"] == cal[58]
    assert pd.isna(at.iloc[2]["vix_band"]) and pd.isna(at.iloc[3]["vix"])
    no_smh = E.regime_tags(pd.concat(rows[:3], ignore_index=True))
    assert no_smh["sector_selloff"].isna().all() and no_smh["broad_selloff"].notna().iloc[10:].all()
    full = E.regime_tags(MK)
    assert set(full["vix_band"].dropna().unique()) <= {"calm", "elevated", "high"} and len(full) == len(CAL)


def test_subset_panel_period_split():
    betas = {"AAA": 0.9, "BBB": 1.4}
    i0s = [300, 600, 900, 1100]  # CAL[300], CAL[600] are in 2023 / 2024; CAL[900], CAL[1100] in 2025 / 2026
    px, _ = S.stocks(CAL, RQ, betas, idio_sd=0.0, planted=[(t, i, PROFILE) for t in betas for i in i0s], seed=4)
    P = E.build_panel(px, _events([(t, "lockup" if i < 1000 else "index_add", i) for t in betas for i in i0s]),
                      market=MK)
    disc = E.subset_panel(P, period="discovery")
    hold = E.subset_panel(P, period="holdout")
    assert (disc.meta["day0"] <= E.DISCOVERY_END).all() and (hold.meta["day0"] >= E.HOLDOUT_START).all()
    assert len(disc.meta) + len(hold.meta) == len(P.meta) == 8
    assert set(disc.resid) == set(disc.meta.index) and set(hold.resid) == set(hold.meta.index)
    # betas are those of the full panel, so the split CARs equal the full-panel CARs
    full = E.car(P, 0, 4)
    assert np.allclose(E.car(hold, 0, 4), full.loc[hold.meta.index], atol=1e-12)
    assert np.allclose(E.car(disc, 0, 4), 0.04, atol=1e-12)
    only = E.subset_panel(P, event_type="index_add", period="holdout")
    assert set(only.meta["event_type"]) == {"index_add"} and len(only.meta) == 2
    both = E.subset_panel(P, ids=list(P.meta.index[:5]), event_type="lockup", period="holdout")
    assert list(both.meta.index) == [i for i in P.meta.index[:5]
                                     if P.meta.at[i, "event_type"] == "lockup"
                                     and P.meta.at[i, "day0"] >= E.HOLDOUT_START]
    assert len(E.subset_panel(P, period="holdout").meta) == 4 and len(both.meta) >= 1
    r = E.event_test(hold, (0, 4), level="event", B=999)
    assert r["n_events"] == len(hold.meta) and abs(r["mean"] - 0.04) < 1e-12
    for bad in ({"period": "dev"}, {"ids": ["nope"]}):
        try:
            E.subset_panel(P, **bad)
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError(f"subset_panel accepted {bad}")


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    fails = 0
    t_all = time.time()
    for f in TESTS:
        t0 = time.time()
        try:
            f()
            print(f"PASS {f.__name__} ({time.time() - t0:.2f}s)")
        except Exception:
            fails += 1
            print(f"FAIL {f.__name__} ({time.time() - t0:.2f}s)")
            traceback.print_exc()
    print(f"{len(TESTS) - fails}/{len(TESTS)} passed in {time.time() - t_all:.1f}s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
