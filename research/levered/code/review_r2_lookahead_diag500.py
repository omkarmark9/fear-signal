"""Independent reviewer (round 2): diagnose test B of code/review_r2_lookahead.py (var_hat at sessions <= t* changed
when the stock inputs after t* were perturbed; mu_hat did not). DEV data only: the same pseudo-HOLDOUT patches as
review_r2_lookahead.py (pseudo DEV_END 2024-06-28, pseudo HO_START 2024-07-01, pseudo HO_END = the real DEV_END
2025-06-30), asserted on every load; the read record goes to RUN_DIR, never to results/holdout.

  L  the vol label (frozen ml_common.fwd_mean_rv: a pandas rolling mean over the REVERSED series, shifted) on rows whose
     21-session label window ends at or before t* - 5 (the rows the refit at t* may train on), original vs perturbed
     after t*; and the same for an exact causal sum (sum of rv[i+1..i+21] in a fixed order).
  F  forecasts (500 trees, n_jobs 4 as the read, 4 refits; plus the same inputs twice for the n_jobs noise floor) with the frozen label (as the runner) and with the exact label (patched in
     this process only): var_hat at sessions <= t*, original vs perturbed: rows that differ, max abs and max rel diff,
     by refit.
Usage (from W): python -I -B code/review_r2_lookahead_diag.py DATA_DIR PAIRS_CSV FEAR_ROOT RUN_DIR"""
import copy
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import engine as E
import ml_common as U
import ml_holdout_m03_r1 as H

data, pairs, fear, rdir = sys.argv[1:5]
os.makedirs(rdir, exist_ok=True)
REAL_DEV_END, REAL_HO_END = E.DEV_END, E.HO_END
assert REAL_DEV_END == pd.Timestamp("2025-06-30")
seen = []
_lp, _lv = E.load_panel, E.load_vix


def lp(*a, **k):
    end = pd.Timestamp(k.get("end", a[1] if len(a) > 1 else E.DEV_END))
    seen.append(("load_panel", str(end.date())))
    assert end <= REAL_DEV_END, end
    return _lp(*a, **k)


def lv(*a, **k):
    cut = pd.Timestamp(a[2] if len(a) > 2 else k.get("cutoff", E.DEV_END))
    seen.append(("load_vix", str(cut.date())))
    assert cut <= REAL_DEV_END, cut
    v, info = _lv(*a, **k)
    assert len(v) == 0 or v.index.max() <= REAL_DEV_END
    return v, info


E.load_panel, E.load_vix = lp, lv
E.DEV_END, E.HO_START, E.HO_END = pd.Timestamp("2024-06-28"), pd.Timestamp("2024-07-01"), REAL_DEV_END
H.READ_LOG = os.path.join(rdir, "pseudo_reads.log")
c = H.setup_window(data, pairs, fear, "HOLDOUT", purpose="M03 HOLDOUT: reviewer pseudo-HOLDOUT label diagnosis (DEV data only)")
assert c.cal[-1] <= REAL_DEV_END
K = 4
tstar = int(c.refits[2])
res = {"tstar": {"index": tstar, "date": str(c.cal[tstar].date())}}


def perturbed(cc, t0):
    c2 = copy.copy(cc)
    rng = np.random.default_rng(7)
    f = np.exp(rng.normal(0, 0.05, size=cc.C[t0:].shape))
    c2.C, c2.O, c2.H, c2.L = (x.copy() for x in (cc.C, cc.O, cc.H, cc.L))
    c2.C[t0:] *= f
    c2.O[t0:] *= f
    c2.H[t0:] *= f * 1.01
    c2.L[t0:] *= f * 0.99
    c2.rv = np.column_stack([E.rv_daily(c2.O[:, j], c2.H[:, j], c2.L[:, j], c2.C[:, j]) for j in range(len(cc.names))])
    with np.errstate(divide="ignore", invalid="ignore"):
        c2.r = np.full_like(c2.C, np.nan)
        c2.r[1:] = np.log(c2.C[1:] / c2.C[:-1])
    c2.mkt = copy.deepcopy(cc.mkt)
    for t in c2.mkt:
        c2.mkt[t]["C"][t0:] *= np.exp(rng.normal(0, 0.03, size=len(c2.mkt[t]["C"]) - t0))
    c2.vix = cc.vix.copy()
    c2.vix[t0:] = c2.vix[t0:] * np.exp(rng.normal(0, 0.2, size=len(c2.vix) - t0)) + 1.0
    if hasattr(c2, "_bench"):
        del c2._bench
    return c2


FROZEN_FWD = U.fwd_mean_rv


def exact_fwd_mean_rv(cc, h=21):
    rv = np.asarray(cc.rv, float)
    n = rv.shape[0]
    out = np.full_like(rv, np.nan)
    acc = np.zeros((n - h, rv.shape[1]))
    for k in range(1, h + 1):
        acc = acc + rv[k:n - h + k]
    out[:n - h] = acc / h
    return out


c2 = perturbed(c, tstar + 1)
rows = np.arange(c.n) <= tstar - 26          # label window i+1..i+21 ends at or before t* - 5
assert np.array_equal(c.rv[:tstar + 1], c2.rv[:tstar + 1], equal_nan=True)


def label_cmp(fn):
    a, b = fn(c, 21)[rows], fn(c2, 21)[rows]
    fin = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[fin] - b[fin])
    rel = d / np.abs(a[fin])
    return {"cells_finite": int(fin.sum()), "nan_positions_equal": bool(np.array_equal(np.isnan(a), np.isnan(b))),
            "cells_differ": int((d > 0).sum()), "max_abs_diff": float(d.max()) if d.size else 0.0,
            "max_rel_diff": float(rel.max()) if rel.size else 0.0, "median_label": float(np.median(a[fin]))}


res["L_frozen_fwd_mean_rv"] = label_cmp(FROZEN_FWD)
res["L_exact_sum"] = label_cmp(exact_fwd_mean_rv)
fz, ex = FROZEN_FWD(c, 21), exact_fwd_mean_rv(c, 21)
fin = np.isfinite(fz) & np.isfinite(ex)
res["L_frozen_vs_exact_same_data"] = {"max_rel_diff": float(np.max(np.abs(fz[fin] - ex[fin]) / np.abs(ex[fin]))),
                                      "nan_positions_equal": bool(np.array_equal(np.isnan(fz), np.isnan(ex)))}
print(json.dumps(res), flush=True)


def forecasts(cc):
    fr = H.run_forests(cc, n_trees=500, n_jobs=4, max_refits=K, ckpt_dir=None, resume_dir=None)
    return fr["frames"]["forecasts"][["date", "ticker", "mu_hat", "var_hat"]].copy()


def fcmp(a, b, name):
    m = a.merge(b, on=["date", "ticker"], suffixes=("_0", "_1"), how="outer", indicator=True)
    le = m[m["date"] <= c.cal[tstar]].copy()
    out = {"rows_le": int(len(le)), "rows_only_one_side_le": int((le["_merge"] != "both").sum())}
    edges = [c.cal[r] for r in c.refits[:K]] + [pd.Timestamp.max]
    for col in ("mu_hat", "var_hat"):
        x, y = le[f"{col}_0"].to_numpy(float), le[f"{col}_1"].to_numpy(float)
        d = np.abs(x - y)
        rel = d / np.abs(x)
        out[col] = {"rows_differ": int((d > 0).sum()), "max_abs_diff": float(np.nanmax(d)), "max_rel_diff": float(np.nanmax(rel)),
                    "rows_rel_diff_gt_1e-12": int((rel > 1e-12).sum()), "rows_rel_diff_gt_1e-6": int((rel > 1e-6).sum())}
        by = {}
        for k in range(min(K, 3)):
            sel = ((le["date"] >= edges[k]) & (le["date"] < edges[k + 1])).to_numpy()
            if sel.any():
                by[str(edges[k].date())] = {"rows": int(sel.sum()), "rows_differ": int((d[sel] > 0).sum()),
                                            "max_rel_diff": float(np.nanmax(rel[sel]))}
        out[col]["by_refit"] = by
    print(name, json.dumps(out), flush=True)
    return out


res["F_frozen_label_500_trees_n_jobs_4"] = fcmp(forecasts(c), forecasts(c2), "F_frozen_label_500")
res["F_same_inputs_twice_500_trees_n_jobs_4"] = fcmp(forecasts(c), forecasts(c), "F_same_inputs_twice_500")
res["calls_seen"] = seen
res["max_date_requested"] = max(d for _, d in seen)
E.load_panel, E.load_vix = _lp, _lv
E.DEV_END, E.HO_START, E.HO_END = REAL_DEV_END, pd.Timestamp("2025-07-01"), REAL_HO_END
with open(os.path.join(rdir, "label_diag_500.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
