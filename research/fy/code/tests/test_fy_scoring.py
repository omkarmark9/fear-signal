"""LIVE_LETF 19.1 T18-T20: the scores, the outcome of a position (= letf_engine), episodes, clusters and the
promotion test. Synthetic data only."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import fy_scoring as SC
import letf_engine as LE

ROOT = Path(__file__).resolve().parents[4]


# --------------------------------------------------------------------------------------------- T18 row scores

def test_t18_floor_renorm():
    P = np.array([[0.0, 0.3, 0.7], [0.5, 0.5, 0.0], [0.2, np.nan, 0.8], [1.0, 0.0, 0.0]])
    Q = SC.floor_renorm(P)
    assert Q[0] == pytest.approx(np.array([1e-4, 0.3, 0.7]) / 1.0001, abs=1e-15)
    assert Q[1] == pytest.approx(np.array([0.5, 0.5, 1e-4]) / 1.0001, abs=1e-15)
    assert np.isnan(Q[2]).all()                                   # a missing active probability voids the row
    assert Q[3] == pytest.approx(np.array([1.0, 1e-4, 1e-4]) / 1.0002, abs=1e-15)
    ok = np.isfinite(Q).all(axis=1)
    assert np.allclose(Q[ok].sum(axis=1), 1.0, atol=1e-15)
    # inactive categories (no take-profit: TP impossible) stay exactly 0 and do not take the floor
    act = np.array([[False, True, True], [False, True, True], [True, True, True], [True, False, True]])
    Q2 = SC.floor_renorm(np.array([[0.0, 0.0, 1.0], [0.0, 0.25, 0.75], [0.1, 0.2, 0.7], [0.3, 0.0, 0.7]]), act)
    assert Q2[0] == pytest.approx([0.0, 1e-4 / 1.0001, 1.0 / 1.0001], abs=1e-15)
    assert Q2[1] == pytest.approx([0.0, 0.25, 0.75], abs=1e-15)
    assert Q2[3, 1] == 0.0 and Q2[3].sum() == pytest.approx(1.0, abs=1e-15)
    assert Q2[2] == pytest.approx([0.1, 0.2, 0.7], abs=1e-15)
    with pytest.raises(ValueError):
        SC.floor_renorm(np.ones((2, 2)))


def test_t18_informative():
    Pm = np.array([[0.99, 0.005, 0.005], [0.98, 0.01, 0.01], [0.5, 0.25, 0.25], [0.97, 0.02, 0.01],
                   [np.nan, 0.5, 0.5]])
    Pc = np.array([[0.98, 0.01, 0.01], [0.98, 0.01, 0.01], [0.99, 0.0, 0.01], [0.99, 0.0, 0.01], [0.3, 0.3, 0.4]])
    got = SC.informative(Pm, Pc)
    # means 0.985 (no), 0.98 (yes: at most 0.98), 0.745 (yes), 0.98 (yes), NaN (no)
    assert got.tolist() == [False, True, True, True, False]
    assert SC.informative(Pm, Pc, thresh=0.97).tolist() == [False, False, True, False, False]


def test_t18_row_scores_by_hand():
    Pm = np.array([[0.6, 0.1, 0.3], [0.2, 0.5, 0.3]])
    Pc = np.array([[0.4, 0.2, 0.4], [0.3, 0.3, 0.4]])
    y = np.array([0, 2])
    r = SC.row_scores(Pm, Pc, y)
    assert list(r.columns) == ["ls_m", "ls_c", "d", "brier_m", "brier_c"]
    assert r["ls_m"].tolist() == pytest.approx([math.log(0.6), math.log(0.3)])
    assert r["ls_c"].tolist() == pytest.approx([math.log(0.4), math.log(0.4)])
    assert r["d"].tolist() == pytest.approx([math.log(0.6 / 0.4), math.log(0.3 / 0.4)])
    assert r["brier_m"].tolist() == pytest.approx([0.4 ** 2 + 0.1 ** 2 + 0.3 ** 2, 0.2 ** 2 + 0.5 ** 2 + 0.7 ** 2])
    assert r["brier_c"].tolist() == pytest.approx([0.6 ** 2 + 0.2 ** 2 + 0.4 ** 2, 0.3 ** 2 + 0.3 ** 2 + 0.6 ** 2])
    with pytest.raises(ValueError):
        SC.row_scores(Pm, Pc, np.array([0, 3]))
    with pytest.raises(ValueError):
        SC.row_scores(Pm, Pc, np.array([0]))


def test_t18_run_score_equal_weight_per_pair():
    rows = pd.DataFrame({
        "pair_id": ["A", "A", "A", "B", "B", "C"],
        "informative": [True, True, True, True, False, False],
        "ls_m": [-0.1, -0.1, -0.1, -2.0, -9.0, -9.0],
        "ls_c": [-1.1, -1.1, -1.1, -1.0, -0.1, -0.1],
        "brier_m": [0.1, 0.1, 0.1, 0.9, 2.0, 2.0],
        "brier_c": [0.3, 0.3, 0.3, 0.5, 0.0, 0.0],
    })
    rows["d"] = rows["ls_m"] - rows["ls_c"]
    s = SC.run_score(rows)
    # pair A: d = +1 on 3 rows; pair B: d = -1 on its one informative row; C has none. Per pair: (1 + -1) / 2 = 0
    assert s["d_run"] == pytest.approx(0.0, abs=1e-15)
    assert s["model_mean"] == pytest.approx((-0.1 + -2.0) / 2)
    assert s["comp_mean"] == pytest.approx((-1.1 + -1.0) / 2)
    assert s["brier_d_run"] == pytest.approx(((0.1 - 0.3) + (0.9 - 0.5)) / 2)
    assert s["brier_model_mean"] == pytest.approx((0.1 + 0.9) / 2)
    assert s["brier_comp_mean"] == pytest.approx((0.3 + 0.5) / 2)
    assert s["n_informative"] == 4 and s["n_pairs"] == 2
    # a mean over rows would have been (3 - 1) / 4 = 0.5: the pair weighting matters
    none = SC.run_score(rows.assign(informative=False))
    assert math.isnan(none["d_run"]) and none["n_informative"] == 0 and none["n_pairs"] == 0
    with pytest.raises(ValueError):
        SC.run_score(rows.drop(columns=["brier_c"]))


# ----------------------------------------------------------------------------------- T18 episodes and clusters

def _scoreedge_selloff_days():
    """research/edge/scoreedge.selloff_days and its constants, taken from the file's source (the edge package's
    imports are not needed for this one function)."""
    src = (ROOT / "research" / "edge" / "scoreedge.py").read_text()
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [e.id for t in node.targets for e in (t.elts if isinstance(t, ast.Tuple) else [t])
                     if isinstance(e, ast.Name)]
            if "SELLOFF_RATIO" in names or "BASE_SESSIONS" in names or "EPISODE_GAP" in names:
                keep.append(node)
        if isinstance(node, ast.FunctionDef) and node.name == "selloff_days":
            keep.append(node)
    assert len(keep) >= 2, "scoreedge.selloff_days or its constants not found"
    ns = {"pd": pd, "np": np}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "scoreedge.py", "exec"), ns)
    return ns["selloff_days"], (ns["SELLOFF_RATIO"], ns["BASE_SESSIONS"], ns["EPISODE_GAP"])


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_t18_selloff_days_equals_scoreedge(seed):
    ref, consts = _scoreedge_selloff_days()
    assert consts == (SC.SELLOFF_RATIO, SC.SELLOFF_BASE, SC.SELLOFF_GAP)
    rng = np.random.default_rng(seed)
    n = 1500
    idx = pd.bdate_range("2001-01-02", periods=n)
    x = np.log(16.0) + np.cumsum(rng.normal(0, 0.05, n)) * 0.3
    jumps = rng.random(n) < 0.02
    x = x + np.where(jumps, rng.uniform(0.2, 0.7, n), 0.0)
    v = pd.Series(np.exp(x), index=idx)
    v.iloc[rng.choice(n, 20, replace=False)] = np.nan                # missing closes are dropped by both
    days, eps = SC.selloff_days(v)
    d2, e2 = ref(v)
    assert days == d2 and eps == e2
    assert len(eps) > 3                                               # the case is not empty


def test_t18_clusters_window_30():
    sessions = pd.bdate_range("2010-01-04", periods=200)
    pos = [0, 10, 30, 31, 70, 100, 131]
    out = SC.clusters([sessions[i] for i in pos[::-1]], sessions)    # order of the input does not matter
    assert list(out.columns) == ["cluster_id", "first_day", "episode_starts"]
    d = lambda i: str(sessions[i].date())                          # noqa: E731
    assert out["cluster_id"].tolist() == [1, 2, 3, 4]
    assert out["first_day"].tolist() == [d(0), d(31), d(70), d(131)]
    assert out["episode_starts"].tolist() == [";".join([d(0), d(10), d(30)]), d(31), ";".join([d(70), d(100)]),
                                              d(131)]
    with pytest.raises(ValueError):
        SC.clusters([pd.Timestamp("2010-01-02")], sessions)            # a Saturday is not a session
    assert len(SC.clusters([], sessions)) == 0


# ------------------------------------------------------------------------------------------ T18 promotion test

def test_t18_promotion_stat_and_t_loo():
    d = np.array([1.0, 2.0, 3.0, 10.0])
    s = SC.promotion_stat(d)
    m, sd = 4.0, float(np.std(d, ddof=1))
    assert s["n"] == 4 and s["mean"] == pytest.approx(m) and s["sd"] == pytest.approx(sd)
    assert s["t"] == pytest.approx(m / (sd / 2.0))
    assert s["i_star"] == 3                                          # |10 - 4| is the largest deviation
    assert s["t_loo"] == pytest.approx(2.0 / (1.0 / math.sqrt(3.0)))  # [1, 2, 3]: mean 2, sd 1
    with pytest.raises(ValueError):
        SC.promotion_stat(np.array([1.0, np.nan]))


def _stat(n, mean, t, t_loo):
    return {"n": n, "mean": mean, "sd": 1.0, "t": t, "i_star": 0, "t_loo": t_loo}


def test_t18_look_decision_at_11_12_48_49():
    assert SC.look_decision(_stat(11, 1.0, 9.0, 9.0)) == "not_a_look"     # no decision between looks
    assert SC.look_decision(_stat(12, 1.0, 3.0, 2.6)) == "promote"
    assert SC.look_decision(_stat(12, 1.0, 3.0, 2.4)) == "continue"         # t_loo must pass too
    assert SC.look_decision(_stat(12, 1.0, 2.49, 3.0)) == "continue"
    assert SC.look_decision(_stat(12, -1.0, -2.5, -2.0)) == "harm_stop"
    assert SC.look_decision(_stat(12, -1.0, -2.4, -2.0)) == "continue"
    assert SC.look_decision(_stat(48, 1.0, 2.6, 2.6)) == "promote"
    assert SC.look_decision(_stat(48, 0.1, 1.0, 1.0)) == "ended"
    assert SC.look_decision(_stat(48, -1.0, -3.0, -3.0)) == "harm_stop"
    assert SC.look_decision(_stat(49, 1.0, 9.0, 9.0)) == "ended"
    for n in (12, 18, 24, 36):
        assert SC.look_decision(_stat(n, 0.1, 1.0, 1.0)) == "continue"
    for n in (13, 17, 25, 47):
        assert SC.look_decision(_stat(n, 1.0, 9.0, 9.0)) == "not_a_look"


# slow: about half a minute (100,000 simulated clocks)
def test_t20_false_promotion_rate():
    p = SC.false_promotion_sim(100_000)
    assert abs(p - 0.027) <= 0.005, p


# ------------------------------------------------------------------------------------ T19 resolve_path = engine

def _engine_exit(O, H, Lw, C, tp, stop, hold):
    """letf_engine on one fund: the market's bar repair (Market._finalize) and _find_exit for a position bought at
    the close of index 0, stop on the close, no signal exit."""
    ns = SimpleNamespace(O=O.reshape(-1, 1).copy(), H=H.reshape(-1, 1).copy(), L=Lw.reshape(-1, 1).copy(),
                         C=C.reshape(-1, 1).copy(), n=len(C), fund_names=["X"])
    LE.Market._finalize(ns)
    Cr = ns.C[:, 0]
    last = int(np.flatnonzero(np.isfinite(Cr))[-1])
    sp = LE.ExitSpec(tp=tp, stop=stop, stop_fill="close", max_hold=hold, signal_exit=False)
    out = LE._find_exit(ns.O[:, 0], ns.H[:, 0], ns.L[:, 0], Cr, ns.valid[:, 0], np.zeros(len(Cr), bool), 0, last, sp)
    t, why, amb = out[0], out[3], out[4]
    cat = {"tp_gap": "TP", "tp": "TP", "stop": "STOP", "time": "TIME"}.get(why)
    if why == "ruin":
        cat = "STOP" if stop is not None else "TIME"
    return {"category": cat, "exit_k": int(t), "ambiguous": bool(amb), "tp_gap": why == "tp_gap",
            "ruin": why == "ruin", "why": why}, last


def _random_bars(rng, n, E, tp, stop):
    """Bars of sessions 0..n (0 = entry) with gaps, exact ties at the levels, missing values, inconsistent highs
    and ruin."""
    tpl = E * (1 + tp) if tp is not None else None
    stl = E * (1 - stop) if stop is not None else None
    O, H, Lw, C = (np.full(n + 1, np.nan) for _ in range(4))
    C[0] = O[0] = H[0] = Lw[0] = E
    prev = E
    for t in range(1, n + 1):
        g = rng.normal(0, 0.03) + (rng.random() < 0.15) * rng.normal(0, 0.12)
        o = prev * math.exp(g)
        c = o * math.exp(rng.normal(0, 0.05))
        h = max(o, c) * math.exp(abs(rng.normal(0, 0.03)))
        lo = min(o, c) * math.exp(-abs(rng.normal(0, 0.03)))
        u = rng.random()
        if tpl is not None and u < 0.06:
            o = tpl                                                   # an exact tie at the open
            h = max(h, o)
        elif tpl is not None and u < 0.12:
            h = tpl                                                   # the high exactly at the limit
            c = min(c, h)
            o = min(o, h)
        elif stl is not None and u < 0.18:
            c = stl                                                   # the close exactly at the stop
            lo = min(lo, c)
        elif u < 0.22 and tpl is not None and stl is not None:
            h, c = tpl * 1.01, stl * 0.99                             # touched and stopped the same session
            lo = min(lo, c)
            o = min(max(o, c), h)
        r = rng.random()
        if r < 0.04:
            o = h = lo = c = np.nan                                   # no bar
        elif r < 0.08:
            o = np.nan                                                # a missing open
        elif r < 0.11:
            h = np.nan                                                # a missing high
        elif r < 0.13:
            h = min(o, c) * 0.99                                      # an inconsistent high (repaired)
        elif r < 0.15:
            c, lo = (0.0 if rng.random() < 0.5 else -1.0), 0.0         # ruin
        O[t], H[t], Lw[t], C[t] = o, h, lo, c
        if np.isfinite(c):
            prev = c if c > 0 else prev
    C[n] = C[n] if np.isfinite(C[n]) else prev                        # the last session has a close
    return O, H, Lw, C


@pytest.mark.parametrize("tp,stop", [(0.10, 0.15), (0.20, None), (None, 0.15), (0.05, 0.25), (None, None),
                                     (0.30, 0.15)])
def test_t19_resolve_path_equals_engine(tp, stop):
    rng = np.random.default_rng(int(1000 * (tp or 0) + 100 * (stop or 0)) + 7)
    seen = set()
    n_cmp = 0
    for rep in range(600):
        n = int(rng.integers(3, 35))
        hold = int(rng.integers(1, n + 1))
        E = float(rng.uniform(5, 200))
        O, H, Lw, C = _random_bars(rng, n, E, tp, stop)
        eng, last = _engine_exit(O, H, Lw, C, tp, stop, hold)
        if hold > last:                                               # the engine would close at its last bar ('end')
            continue
        got = SC.resolve_path(O[1:], H[1:], Lw[1:], C[1:], E, tp, stop, hold)
        assert eng["why"] in ("tp_gap", "tp", "stop", "time", "ruin"), eng
        for k in ("category", "exit_k", "ambiguous", "tp_gap", "ruin"):
            assert got[k] == eng[k], (rep, k, got, eng)
        # NaN levels mean none
        got2 = SC.resolve_path(O[1:], H[1:], Lw[1:], C[1:], E, float("nan") if tp is None else tp,
                               float("nan") if stop is None else stop, hold)
        assert got2 == got
        seen.add(eng["why"] + ("_amb" if eng["ambiguous"] else ""))
        n_cmp += 1
    assert n_cmp > 400
    want = {"time"} | ({"tp", "tp_gap"} if tp is not None else set()) | ({"stop"} if stop is not None else set())
    want |= {"ruin"}
    assert want <= seen, seen


def test_t19_tie_gap_ruin_and_pending_cases():
    E = 100.0
    nan = float("nan")
    # an open exactly at the limit: TP at the open (gap), even though the close is below the stop
    r = SC.resolve_path([110.0], [111.0], [80.0], [80.0], E, 0.10, 0.15, 5)
    assert r == {"category": "TP", "exit_k": 1, "ambiguous": False, "tp_gap": True, "ruin": False}
    # the high touches the limit and the close is at the stop: STOP, ambiguous
    r = SC.resolve_path([100.0], [110.0], [85.0], [85.0], E, 0.10, 0.15, 5)
    assert r == {"category": "STOP", "exit_k": 1, "ambiguous": True, "tp_gap": False, "ruin": False}
    # the low below the stop but the close above it: no stop (close-only); the limit touched later
    r = SC.resolve_path([100.0, 101.0], [101.0, 110.0], [70.0, 100.0], [99.0, 105.0], E, 0.10, 0.15, 5)
    assert r["category"] == "TP" and r["exit_k"] == 2 and not r["tp_gap"]
    # ruin with a stop: STOP; without: TIME; the ruin flag either way; a high at the limit flags ambiguity
    r = SC.resolve_path([100.0], [112.0], [0.0], [0.0], E, 0.10, 0.15, 5)
    assert r == {"category": "STOP", "exit_k": 1, "ambiguous": True, "tp_gap": False, "ruin": True}
    r = SC.resolve_path([100.0], [101.0], [0.0], [0.0], E, 0.10, None, 5)
    assert r == {"category": "TIME", "exit_k": 1, "ambiguous": False, "tp_gap": False, "ruin": True}
    # the forced exit falls on a session without a close: held to the next close
    r = SC.resolve_path([100.0, nan, 101.0], [101.0, nan, 102.0], [99.0, nan, 100.0], [100.0, nan, 101.0], E,
                        0.10, 0.15, 2)
    assert r["category"] == "TIME" and r["exit_k"] == 3
    # bars end before hold_eff without an exit: PENDING
    r = SC.resolve_path([100.0, 101.0], [101.0, 102.0], [99.0, 100.0], [100.0, 101.0], E, 0.10, 0.15, 5)
    assert r == {"category": "PENDING", "exit_k": None, "ambiguous": False, "tp_gap": False, "ruin": False}
    # a missing open with a close above the limit: the engine's repair makes it a gap at the open
    r = SC.resolve_path([nan], [nan], [nan], [111.0], E, 0.10, 0.15, 5)
    assert r["category"] == "TP" and r["tp_gap"]
    with pytest.raises(ValueError):
        SC.resolve_path([1.0], [1.0], [1.0], [1.0], 0.0, 0.1, 0.1, 1)
    with pytest.raises(ValueError):
        SC.resolve_path([1.0], [1.0], [1.0], [1.0], 1.0, 0.1, 0.1, 0)
