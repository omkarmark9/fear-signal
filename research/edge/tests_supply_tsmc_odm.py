"""Tests for research/edge/supply_tsmc_odm.py on synthetic data only (no files, no network).
Run: python -m research.edge.tests_supply_tsmc_odm"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.edge import supply_tsmc_odm as T


def _odm_err(seed=0, start="2016-01", n=132, sig=None):  # through 2026-12
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, periods=n, freq="M")
    sig = sig if sig is not None else rng.normal(0, 0.05, n)
    return {f"odm{c}": {str(m): float(sig[i] + rng.normal(0, 0.02)) for i, m in enumerate(months)} for c in range(6)}, \
        dict(zip([str(m) for m in months], sig))


def test_signal_months_and_minimum():
    odm, _ = _odm_err()
    z, n = T.odm_m12_signal(odm, "2020Q4")
    assert n == 12
    assert np.isclose(z, np.mean([odm[c][m] for c in odm for m in ("2020-10", "2020-11")]))
    assert T.quarter_months("2026Q4") == ("2026-10", "2026-11")
    sparse = {c: {k: v for k, v in d.items() if not (c in ("odm0", "odm1", "odm2") and k in ("2020-10", "2020-11"))}
              for c, d in odm.items()}
    z, n = T.odm_m12_signal(sparse, "2020Q4")                     # 6 of 12 left: below the minimum of 8
    assert n == 6 and np.isnan(z)


def test_fit_shift_cutoff_and_minimum_pairs():
    rng = np.random.default_rng(1)
    rel = pd.date_range("2017-10-15", periods=30, freq="QS-OCT") + pd.Timedelta(days=14)
    x = rng.normal(0, 1, 30)
    e = 0.5 * x + rng.normal(0, 0.01, 30)
    pairs = pd.DataFrame(dict(rel=rel, x=x, e=e))
    f = T.fit_shift(pairs, 2.0, rel[-1])
    assert f["ok"] and abs(f["b"] - 0.5) < 0.02 and np.isclose(f["shift"], f["b"] * (2.0 - x.mean()))
    f = T.fit_shift(pairs, 2.0, rel[10])                          # 11 pairs released by the cut-off: no shift
    assert not f["ok"] and f["shift"] == 0.0 and f["n"] == 11
    f = T.fit_shift(pairs, float("nan"), rel[-1])
    assert not f["ok"] and f["shift"] == 0.0
    # a later outlier past the cut-off does not move the fit
    p2 = pairs.copy()
    p2.loc[29, "e"] = 50.0
    assert np.isclose(T.fit_shift(p2, 1.0, rel[28])["b"], T.fit_shift(pairs, 1.0, rel[28])["b"])


def test_challenger_recovers_a_planted_link_and_is_zero_without_one():
    odm, sig = _odm_err(seed=3)
    qs = pd.period_range("2016Q1", "2026Q3", freq="Q")
    rng = np.random.default_rng(4)
    rows = []
    for q in qs:
        m1, m2 = T.quarter_months(q)
        z = np.mean([sig[m1], sig[m2]])
        rows.append(dict(quarter=str(q), rel=(q + 1).start_time + pd.Timedelta(days=15),
                         eG=0.8 * z + rng.normal(0, 0.005)))
    te = pd.DataFrame(rows)
    ch = T.tsmc_odm_challenger(te, odm, "2026Q4", pd.Timestamp("2026-11-27"))
    assert ch["ok"] and 0.6 < ch["b"] < 1.0 and ch["n_pairs"] == len(te)
    assert ch["flag"].startswith("odm_shift=") and "n_odm=12" in ch["flag"]
    te0 = te.assign(eG=rng.normal(0, 0.05, len(te)))
    ch0 = T.tsmc_odm_challenger(te0, odm, "2026Q4", pd.Timestamp("2026-11-27"))
    assert abs(ch0["b"]) < 0.6
    ch1 = T.tsmc_odm_challenger(te.iloc[:5], odm, "2026Q4", pd.Timestamp("2026-11-27"))
    assert not ch1["ok"] and ch1["shift"] == 0.0 and ch1["flag"].startswith("odm_shift=unavailable")
    assert T.challenger_prob_flag(0.98491) == "odm_shift_p=0.9849"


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
