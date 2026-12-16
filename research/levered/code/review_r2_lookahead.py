"""Independent reviewer (round 2): look-ahead tests of the HOLDOUT branch of code/ml_holdout_m03_r1.py on a
pseudo-HOLDOUT window that lies entirely inside DEV. Engine constants are patched in this process only: pseudo DEV_END
2024-06-28, pseudo HO_START 2024-07-01, pseudo HO_END = the real DEV_END 2025-06-30; no date past the real DEV_END is
ever requested (asserted on every load_panel / load_vix call). The read record goes to a test log in RUN_DIR, never
to results/holdout/holdout_reads.log. Nothing is written to results/holdout.

Tests (5 trees, n_jobs 1 for bitwise determinism, first 4 pseudo-HOLDOUT refits):
  A  setup: blocks anchored at the pseudo-HOLDOUT start, refits = close before each block, runs equal to an
     independent holdout_benchmarks.py-style computation, VIX through the pseudo HO_END only.
  B  every input after refit close t* (stock O/H/L/C, rv, QQQ/SMH closes, VIX) perturbed: the forecasts (mu, var) and
     targets at every session <= t* must be bit-identical; later ones must change (sanity).
  C  VIX perturbed from t* on (including the VIX close of t* itself): forecasts <= t* bit-identical (one-session lag).
  D  sanity: VIX perturbed at t* - 1 only: the forecast at t* changes (VIX is an input).
Usage (from W): python -I -B code/review_r2_lookahead.py DATA_DIR PAIRS_CSV FEAR_ROOT RUN_DIR"""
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
res = {}
c = H.setup_window(data, pairs, fear, "HOLDOUT", purpose="M03 HOLDOUT: reviewer pseudo-HOLDOUT look-ahead test (DEV data only)")
assert c.cal[-1] <= REAL_DEV_END

# ---------------- A: setup
bl = E.blocks(c.panel.cal, "HOLDOUT")
mem = E.block_universe(c.panel, E.universe_names(c.pairs, c.panel), bl)
runs_ref = E.member_runs(mem, bl, first_block=int(bl["block"].min()))
res["A"] = {"first_block_start": str(c.cal[int(c.blp["s"].iloc[0])].date()), "first_block": c.first_block,
            "full_blocks": int(c.blp["full"].sum()), "refit_dates": [str(c.cal[r].date()) for r in c.refits],
            "refits_are_close_before_each_block": c.refits == [int(s) - 1 for s in c.blp["s"]],
            "i_open_is_last_pseudo_dev_close": str(c.cal[c.i_open].date()),
            "runs_equal_holdout_benchmarks_style": runs_ref == c.runs, "n_runs": len(c.runs),
            "monthly_equals_refits": bool(np.array_equal(np.flatnonzero(c.monthly), np.array(c.refits))),
            "vix_record": c.vix_record, "vinfo": c.vinfo, "calls_seen": seen[:], "read_log_lines": sum(1 for _ in open(H.READ_LOG))}

K = 4
tstar = c.refits[2]
res["tstar"] = {"index": int(tstar), "date": str(c.cal[tstar].date())}


def forecasts(cc):
    fr = H.run_forests(cc, n_trees=5, n_jobs=1, max_refits=K, ckpt_dir=None, resume_dir=None)
    f = fr["frames"]["forecasts"][["date", "ticker", "mu_hat", "var_hat"]].copy()
    t = fr["frames"]["targets"][["date", "ticker", "target", "m_hat", "v_hat"]].copy()
    return f.merge(t, on=["date", "ticker"], how="outer")


def perturbed(cc, what, t0):
    c2 = copy.copy(cc)
    rng = np.random.default_rng(7)
    if "stock" in what:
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
    if "vix" in what:
        c2.vix = cc.vix.copy()
        c2.vix[t0:] = c2.vix[t0:] * np.exp(rng.normal(0, 0.2, size=len(c2.vix) - t0)) + 1.0
    if "vix_one" in what:
        c2.vix = cc.vix.copy()
        c2.vix[t0] = c2.vix[t0] * 1.5 + 3.0
    if hasattr(c2, "_bench"):
        del c2._bench
    return c2


def compare(a, b, cut, name):
    m = a.merge(b, on=["date", "ticker"], suffixes=("_0", "_1"), how="outer", indicator=True)
    le = m[m["date"] <= c.cal[cut]]
    gt = m[m["date"] > c.cal[cut]]
    out = {"rows_le": int(len(le)), "rows_only_one_side_le": int((le["_merge"] != "both").sum())}
    for col in ("mu_hat", "var_hat", "target", "m_hat", "v_hat"):
        x, y = le[f"{col}_0"].to_numpy(float), le[f"{col}_1"].to_numpy(float)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        out[f"{col}_le_tstar_bit_identical"] = bool(same.all())
        xg, yg = gt[f"{col}_0"].to_numpy(float), gt[f"{col}_1"].to_numpy(float)
        out[f"{col}_after_tstar_changed_share"] = float(np.mean(~((xg == yg) | (np.isnan(xg) & np.isnan(yg))))) if len(gt) else None
    out["last_date_compared"] = str(le["date"].max().date()) if len(le) else None
    print(name, json.dumps(out), flush=True)
    return out


f0 = forecasts(c)
res["B_all_inputs_after_tstar"] = compare(f0, forecasts(perturbed(c, ("stock", "vix"), tstar + 1)), tstar, "B")
res["C_vix_from_tstar_incl"] = compare(f0, forecasts(perturbed(c, ("vix",), tstar)), tstar, "C")
fD = forecasts(perturbed(c, ("vix_one",), tstar - 1))
m = f0.merge(fD, on=["date", "ticker"], suffixes=("_0", "_1"))
at = m[m["date"] == c.cal[tstar]]
res["D_vix_at_tstar_minus_1_changes_forecast_at_tstar"] = {
    "rows_at_tstar": int(len(at)), "mu_changed_share": float(np.mean(at["mu_hat_0"].to_numpy() != at["mu_hat_1"].to_numpy())),
    "var_changed_share": float(np.mean(at["var_hat_0"].to_numpy() != at["var_hat_1"].to_numpy()))}
res["calls_seen_all"] = seen
res["max_date_requested"] = max(d for _, d in seen)
res["pseudo_read_log"] = [json.loads(x) for x in open(H.READ_LOG)]
E.load_panel, E.load_vix = _lp, _lv
E.DEV_END, E.HO_START, E.HO_END = REAL_DEV_END, pd.Timestamp("2025-07-01"), REAL_HO_END
with open(os.path.join(rdir, "lookahead.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
