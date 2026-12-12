"""TSMC month-3 (December) challenger column P-ODM (T1b, RULE.md section 7). This is a challenger column only. It never
sets the model value or the probabilities.

P-ODM shifts the month-3 predictive distribution of rule G by b (z_q - mean z). z_q is the mean of the six Taiwan
server ODMs' rule-C log errors (supply.odm_errors 'e') for months 1 and 2 of the quarter; both months are published
by the 10th of month 3, before the origin on the 11th. b is the OLS slope of TSMC's eG errors on z over past quarters
released on or before the cut-off (FIT_END in production), and at least 12 pairs are needed.

Selection evidence through 2025 (21 checks; results/tsmc_point_selection.json): the pinball-0.5 gain was +0.0011, with
t 0.86 over 21 quarters, and 2021 was negative. That is a challenger, not an adoption. 4Q26 today: z = +0.021,
b = 0.229 (n 37), shift = +0.0051 log; no logged probability moves by 0.005 or more.
Pure functions, with no I/O and no network. Production calls are in `tsmc_odm_challenger`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ODM_MIN = 8          # of the 12 ODM-month errors (6 companies x months 1-2)
MIN_PAIRS = 12       # past quarters with both eG and z


def quarter_months(quarter) -> tuple[str, str]:
    q = pd.Period(str(quarter), freq="Q")
    m1 = q.asfreq("M", "s")
    return str(m1), str(m1 + 1)


def odm_m12_signal(odm_err: dict, quarter, min_n: int = ODM_MIN) -> tuple[float, int]:
    """(z, n): the mean of the ODMs' rule-C log errors for months 1-2 of `quarter`.
    odm_err = {company: {'YYYY-MM': error}}. z is NaN when fewer than min_n errors exist."""
    ms = quarter_months(quarter)
    vals = [v.get(m) for v in odm_err.values() for m in ms]
    vals = [float(x) for x in vals if x is not None and np.isfinite(x)]
    return (float(np.mean(vals)) if len(vals) >= min_n else float("nan")), len(vals)


def fit_shift(pairs: pd.DataFrame, x_q: float, cutoff, min_pairs: int = MIN_PAIRS) -> dict:
    """OLS of e on x over pairs (columns rel, x, e) with rel <= cutoff and both values finite. Returns b, n, xbar,
    shift = b (x_q - xbar); shift = 0 and b = NaN when there are fewer than min_pairs pairs or x_q is missing."""
    d = pairs[(pd.to_datetime(pairs["rel"]) <= pd.Timestamp(cutoff)) & np.isfinite(pairs["x"]) & np.isfinite(pairs["e"])]
    n = int(len(d))
    if n < min_pairs or not np.isfinite(x_q):
        return dict(b=float("nan"), n=n, xbar=float("nan"), shift=0.0, ok=False)
    xv, yv = d["x"].to_numpy(float), d["e"].to_numpy(float)
    sxx = float(np.sum((xv - xv.mean()) ** 2))
    if sxx <= 0:
        return dict(b=float("nan"), n=n, xbar=float(xv.mean()), shift=0.0, ok=False)
    b = float(np.sum((xv - xv.mean()) * (yv - yv.mean())) / sxx)
    return dict(b=b, n=n, xbar=float(xv.mean()), shift=float(b * (x_q - xv.mean())), ok=True)


def odm_errors_by_name(panel_pit: pd.DataFrame, odm_codes: dict, odm_errors_fn, ym_fn) -> dict:
    """{company: {'YYYY-MM': e}} from a point-in-time MOPS panel (columns code, month, rev_bn) with production's
    supply.odm_errors and supply.ym."""
    out = {}
    for code, nm in odm_codes.items():
        g = panel_pit[panel_pit["code"] == code]
        x = g.set_index(g["month"].map(ym_fn))["rev_bn"]
        ea = odm_errors_fn(x)
        out[nm] = dict(zip(ea["month"].astype(str), ea["e"].astype(float)))
    return out


def tsmc_odm_challenger(tsmc_err: pd.DataFrame, odm_err: dict, quarter, cutoff) -> dict:
    """The challenger shift for `quarter`. tsmc_err holds the eG errors (columns quarter, rel, eG) of past quarters,
    as supply.tsmc_errors returns them. Returns z, n_odm, b, n_pairs, shift and the row flag."""
    z_q, n_q = odm_m12_signal(odm_err, quarter)
    xs = [odm_m12_signal(odm_err, q)[0] for q in tsmc_err["quarter"]]
    pairs = pd.DataFrame(dict(rel=tsmc_err["rel"].to_numpy(), x=xs, e=tsmc_err["eG"].to_numpy(float)))
    f = fit_shift(pairs, z_q, cutoff)
    flag = (f"odm_shift={f['shift']:+.4f}(b={f['b']:.3f},n={f['n']},z={z_q:+.4f},n_odm={n_q})" if f["ok"]
            else f"odm_shift=unavailable(n={f['n']},n_odm={n_q})")
    return dict(z=z_q, n_odm=n_q, b=f["b"], n_pairs=f["n"], shift=f["shift"], ok=f["ok"], flag=flag)


def challenger_prob_flag(p_raw: float) -> str:
    """Flag carrying the challenger's (unclipped) probability on a TSMC month-3 probability row."""
    return f"odm_shift_p={p_raw:.4f}"
