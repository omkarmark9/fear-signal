"""Tests for research/edge/ornn_drift_prospective.py on synthetic data only (no files, no network).
Run: python -m research.edge.tests_ornn_drift_prospective"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.edge import ornn_drift_prospective as P


def test_flag_round_trip_and_other_flags():
    rng = np.random.default_rng(0)
    d = {v: rng.lognormal(np.log(3.0) + i * 0.01, 0.05, 5000) for i, v in enumerate(P.VARIANTS)}
    fl = P.drift_q_flag(d)
    q = P.parse_drift_q("q=0.1;" + fl + ";undercovered_cov90=0.79;pm_rule=mid")
    assert set(q) == set(P.VARIANTS)
    for v in P.VARIANTS:
        assert np.allclose(q[v], np.round(np.quantile(d[v], P.QS), 4))
    assert P.parse_drift_q("q=0.1;pm_rule=mid") is None


def test_eligibility_window():
    assert P.eligible("2026-12-11", "2027-01")          # 21 days before January starts
    assert not P.eligible("2026-12-10", "2027-01")
    assert P.eligible("2027-01-31", "2027-01") and not P.eligible("2027-02-01", "2027-01")


def _sim(truth: str, months, gpus=("H100", "H200", "B200", "B300"), seed=1, bias=0.06, sd=0.04):
    """Synthetic runs: each variant's predictive is lognormal; DF is centred `bias` above DL, D0 halfway. The outcome
    comes from the `truth` variant's distribution."""
    rng = np.random.default_rng(seed)
    rows, outc = [], {}
    centre = {"DL": 0.0, "D0": bias / 2, "DF": bias}
    for m in months:
        p = pd.Period(m, freq="M")
        for g in gpus:
            base = np.log(3.0) + rng.normal(0, 0.2)
            y = float(np.exp(base + centre[truth] + rng.normal(0, sd)))
            outc[(g, m)] = y
            for k in range(3):
                o = p.start_time - pd.Timedelta(days=14) + pd.Timedelta(days=10 * k)
                d = {v: np.exp(base + centre[v] + rng.normal(0, sd, 4000)) for v in P.VARIANTS}
                rows.append(dict(gpu=g, month=m, origin=o, flags="x=1;" + P.drift_q_flag(d)))
    return pd.DataFrame(rows), outc


def test_rule_switches_only_on_evidence():
    months = [str(p) for p in pd.period_range("2027-01", periods=8, freq="M")]
    rows, outc = _sim("DL", months)
    gm = P.score_gpu_months(rows, outc)
    assert len(gm) == 32 and (gm["n_runs"] == 3).all()
    r = P.decide(gm, "2026-12-14", "first")
    assert r["verdict"] == "switch_DL", r
    rows, outc = _sim("DF", months, seed=2)
    r = P.decide(P.score_gpu_months(rows, outc), "2026-12-14", "first")
    assert r["verdict"] == "keep_DF", r
    # months starting before the A11 commit do not count; too few months -> insufficient
    r = P.decide(P.score_gpu_months(*_sim("DL", months[:5])), "2026-12-14", "first")
    assert r["verdict"] == "insufficient" and r["n_months"] == 5
    r = P.decide(gm, "2027-03-15", "first")
    assert r["verdict"] == "insufficient" and r["n_months"] == 5
    r = P.decide(gm, "2026-12-14", "final")
    assert r["verdict"] == "insufficient" and r["need"] == 12


def test_runs_outside_window_or_unresolved_are_ignored():
    months = ["2027-01"]
    rows, outc = _sim("DL", months)
    late = rows.iloc[:1].assign(origin=pd.Timestamp("2027-02-03"))
    gm = P.score_gpu_months(pd.concat([rows, late]), outc)
    assert (gm["n_runs"] == 3).all()
    gm2 = P.score_gpu_months(rows, {})
    assert len(gm2) == 0


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as ex:
            bad += 1
            print(f"FAIL {t.__name__}: {ex!r}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
