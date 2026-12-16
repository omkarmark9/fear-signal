"""Skeptic review, round 1, of code/ml_holdout_m03.py (one-time HOLDOUT runner of M03-X7dd25-K1). DEV ONLY.

Tripwires are installed on import: engine.load_panel / build_panel / check_window / load_vix raise if asked for a date
past the REAL engine.DEV_END, and every panel load is made with finalists_path=None, log_path=None (nothing can be
logged to results/holdout/holdout_reads.log). Outputs: results/skeptic_m03_r1/<step>.json.

Usage (from W):
  OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B code/skeptic_m03_r1.py DATA PAIRS FEAR <step> [--dir D]
Steps:
  context    ml_common.setup vs ml_holdout_m03.setup_window(DEV), own comparator
  lookahead  DEV branch: every O/H/L/C/raw close/volume (incl. QQQ, SMH) and VIX after a cut session X perturbed; the
             runner's forest stage (run_forests, 20 trees, 3 refits) and the base / X7-K1 / next-close paths re-run;
             all forecasts, targets and path rows at sessions <= X must be unchanged, and rows after X must change
  pseudo     the same through setup_window(..., "HOLDOUT") on a pseudo-HOLDOUT window inside DEV (engine window constants
             shifted in this process only); also checks the HOLDOUT-branch calendar, runs, refits, expanding training
  compare --dir D   a full DEV runner run (500 trees, 16 refits) in D vs the DEV records
  stats --dir D     statistics recomputed from D's daily files with numpy/scipy only vs D/m03_holdout.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from scipy import stats as SS

import engine as E
import ml_common as U
import ml_x7 as X
import ml_holdout_m03 as H

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "skeptic_m03_r1")
REAL = {"DEV_END": E.DEV_END, "HO_START": E.HO_START, "HO_END": E.HO_END}
assert REAL["DEV_END"] == pd.Timestamp("2025-06-30")
READ_LOG = os.path.join(ROOT, "results", "holdout", "holdout_reads.log")
RES = []

# ----------------------------------------------------------------------------------------------- tripwires (DEV only)
_ORIG = {k: getattr(E, k) for k in ("load_panel", "build_panel", "check_window", "load_vix")}
SEEN = []


def _ts(x):
    return pd.Timestamp(x).normalize()


def _guard_load_panel(data_dir, end=None, finalists_path=None, log_path=None, purpose="", files=E.PRICE_FILES):
    end = REAL["DEV_END"] if end is None else end
    SEEN.append(("load_panel", str(_ts(end).date())))
    if _ts(end) > REAL["DEV_END"]:
        raise RuntimeError(f"TRIPWIRE load_panel end {end} > real DEV_END")
    saved = {k: getattr(E, k) for k in REAL}
    try:                                   # real window constants inside the frozen loader (a pseudo window may be set)
        for k, v in REAL.items():
            setattr(E, k, v)
        P = _ORIG["load_panel"](data_dir, end=end, finalists_path=None, log_path=None, purpose=purpose, files=files)
    finally:
        for k, v in saved.items():
            setattr(E, k, v)
    if PERTURB.get("cut") is not None:
        P = perturb_panel(P)
    return P


def _guard_build_panel(raw, cal=None, start=E.DATA_START, end=None, finalists_path=None, log_path=None, purpose=""):
    end = REAL["DEV_END"] if end is None else end
    if _ts(end) > REAL["DEV_END"]:
        raise RuntimeError(f"TRIPWIRE build_panel end {end} > real DEV_END")
    return _ORIG["build_panel"](raw, cal=cal, start=start, end=end, finalists_path=None, log_path=None, purpose=purpose)


def _guard_check_window(end, finalists_path=None, log_path=None, purpose=""):
    if _ts(end) > REAL["DEV_END"]:
        raise RuntimeError(f"TRIPWIRE check_window end {end} > real DEV_END")
    return _ORIG["check_window"](end, None, None, purpose)


def _guard_load_vix(fear_root, core_path, cutoff=None, cache_csv=None):
    cutoff = REAL["DEV_END"] if cutoff is None else cutoff
    SEEN.append(("load_vix", str(_ts(cutoff).date())))
    if _ts(cutoff) > REAL["DEV_END"]:
        raise RuntimeError(f"TRIPWIRE load_vix cutoff {cutoff} > real DEV_END")
    v, info = _ORIG["load_vix"](fear_root, core_path, cutoff, None)
    if PERTURB.get("cut") is not None:
        v = v.copy()
        m = v.index > PERTURB["cut"]
        rng = np.random.default_rng(PERTURB["seed"] + 7)
        v[m] = v[m].to_numpy() * np.exp(rng.normal(0.0, 0.3, int(m.sum())))
        info = dict(info, perturbed_after=str(PERTURB["cut"].date()), perturbed_n=int(m.sum()))
    return v, info


E.load_panel, E.build_panel, E.check_window, E.load_vix = (_guard_load_panel, _guard_build_panel, _guard_check_window,
                                                           _guard_load_vix)
PERTURB = {"cut": None, "seed": 1}


def perturb_panel(P):
    """Multiply every O/H/L/C/raw close/volume after the cut date by an independent random factor (all tickers)."""
    after = np.asarray(P.cal > PERTURB["cut"], bool)
    rng = np.random.default_rng(PERTURB["seed"])
    for nm in ("O", "H", "L", "C", "CR", "V"):
        df = getattr(P, nm)
        a = df.to_numpy(float).copy()
        a[after] = a[after] * np.exp(rng.normal(0.0, 0.08, size=a[after].shape))
        setattr(P, nm, pd.DataFrame(a, index=df.index, columns=df.columns))
    P._cache.clear()
    return P


def rec(name, ok, detail):
    RES.append({"check": name, "pass": bool(ok), "detail": detail})
    s = detail if isinstance(detail, str) else json.dumps(H._clean(detail))
    print(("PASS " if ok else "FAIL ") + name + ": " + s[:1500], flush=True)


def save(step, extra=None):
    os.makedirs(OUT, exist_ok=True)
    out = {"step": step, "utc": pd.Timestamp.now(tz="UTC").isoformat(), "all_pass": all(r["pass"] for r in RES),
           "results": RES, "load_calls": SEEN}
    if extra:
        out.update(extra)
    H.write_json(os.path.join(OUT, f"{step}.json"), out)
    print(f"{step}: {sum(r['pass'] for r in RES)}/{len(RES)} pass", flush=True)


def eq(a, b):
    if isinstance(a, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Series):
        try:
            pd.testing.assert_series_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Index):
        return isinstance(b, pd.Index) and a.equals(b) and a.dtype == b.dtype
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and \
            np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if hasattr(a, "__dataclass_fields__"):
        return all(eq(getattr(a, f), getattr(b, f)) for f in a.__dataclass_fields__ if f != "_cache")
    return a == b


# ------------------------------------------------------------------------------------------------ context
def step_context(a):
    c1 = U.setup(a.data_dir, a.pairs, a.fear_root)
    c2 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "DEV")
    k1 = set(vars(c1))
    diff = sorted(k for k in k1 if not eq(getattr(c1, k), getattr(c2, k)))
    rec("context: every ml_common.setup attribute equal in setup_window(DEV)", not diff and k1 <= set(vars(c2)),
        f"{len(k1)} attributes; different {diff}; extra in runner {sorted(set(vars(c2)) - k1)}; n {c2.n}, names "
        f"{len(c2.names)}, runs {len(c2.runs)}, refits {len(c2.refits)}, i_open {c2.i_open} ({c2.cal[c2.i_open].date()})")
    save("context")


# ------------------------------------------------------------------------------------------------ look-ahead
def _wide_from_targets(c, tg):
    n, k = c.C.shape
    T = np.full((n, k), np.nan)
    D = np.zeros(n, bool)
    jm = {t: j for j, t in enumerate(c.names)}
    ii = c.cal.get_indexer(tg["date"])
    assert (ii >= 0).all()
    jj = tg["ticker"].map(jm).to_numpy()
    T[ii, jj] = tg["target"].to_numpy(float)
    D[np.unique(ii[tg["decision"].to_numpy(bool)])] = True
    return T, D


def _run_all(c, n_refits):
    fr = H.run_forests(c, 20, 4, n_refits)
    tg, fc = fr["frames"]["targets"], fr["frames"]["forecasts"]
    T, D = _wide_from_targets(c, tg)
    paths = {"base": U.run_policy(c, T, D, 0.1),
             "x7k1": U.run_policy(c, T, D, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=c.monthly),
             "nextclose_x7": H.next_close_path(c, T, D, x7=True)}
    return {"targets": tg, "forecasts": fc, "meta": fr["meta"], "paths": paths, "runs": dict(c.runs),
            "refits": list(c.refits), "cal": c.cal}


def _compare_upto(A, B, cut_i, cut_date, label):
    out, ok = {}, True
    for kind, keys, cols in (("forecasts", ["date", "ticker"], ["mu_hat", "var_hat"]),
                             ("targets", ["date", "ticker"], ["target", "m_hat", "v_hat"])):
        a, b = A[kind], B[kind]
        com = sorted(set(a["ticker"]) & set(b["ticker"]))     # targets list every session of a name with a run;
        tick_diff = sorted(set(a["ticker"]) ^ set(b["ticker"]))  # later membership (after the cut) may differ
        a, b = a[a["ticker"].isin(com)], b[b["ticker"].isin(com)]
        a0, b0 = a[a["date"] <= cut_date], b[b["date"] <= cut_date]
        m = a0.merge(b0, on=keys, how="outer", suffixes=("", "_p"), indicator=True)
        both = m["_merge"] == "both"
        d = {cc: float(np.nanmax(np.abs(m.loc[both, cc] - m.loc[both, cc + "_p"]))) if both.any() else None for cc in cols}
        same_keys = bool(both.all())
        dec_ok = True
        if kind == "targets":
            dec_ok = bool((m.loc[both, "decision"] == m.loc[both, "decision_p"]).all())
        a1, b1 = a[a["date"] > cut_date], b[b["date"] > cut_date]
        m1 = a1.merge(b1, on=keys, suffixes=("", "_p"))
        after = {cc: float(np.nanmax(np.abs(m1[cc] - m1[cc + "_p"]))) if len(m1) else None for cc in cols}
        # no rows at or before the cut (a cut before the opening close) is vacuous for this frame, not a failure
        good = same_keys and dec_ok and all((v is None and not both.any()) or (v is not None and v <= 1e-12)
                                            for v in d.values())
        ok &= good
        out[kind] = {"tickers_compared": len(com), "tickers_in_one_frame_only": tick_diff,
                     "rows_upto_cut": int(both.sum()), "unmatched_upto_cut": int((~both).sum()),
                     "max_abs_diff_upto_cut": d, "decision_flags_equal": dec_ok,
                     "max_abs_diff_after_cut (should be > 0)": after, "pass": good}
    for nm in A["paths"]:
        a, b = A["paths"][nm], B["paths"][nm]
        a0 = a[a["i"] <= cut_i].sort_values(["ticker", "run", "i"]).reset_index(drop=True)
        b0 = b[b["i"] <= cut_i].sort_values(["ticker", "run", "i"]).reset_index(drop=True)
        same_rows = len(a0) == len(b0) and (a0[["ticker", "run", "i"]].to_numpy() == b0[["ticker", "run", "i"]].to_numpy()).all()
        if same_rows:
            dl = float(np.max(np.abs(a0["lr"].to_numpy() - b0["lr"].to_numpy()))) if len(a0) else 0.0
            de = float(np.max(np.abs(a0["e_held"].to_numpy() - b0["e_held"].to_numpy()))) if len(a0) else 0.0
            st = bool((a0["state"].to_numpy() == b0["state"].to_numpy()).all())
        else:
            dl = de = None
            st = False
        a1 = a[a["i"] > cut_i].merge(b[b["i"] > cut_i], on=["ticker", "run", "i"], suffixes=("", "_p"))
        aft = float(np.max(np.abs(a1["lr"] - a1["lr_p"]))) if len(a1) else None
        good = bool(same_rows and dl is not None and dl <= 1e-12 and de <= 1e-12 and st)
        ok &= good
        out[f"path_{nm}"] = {"rows_upto_cut": int(len(a0)), "same_rows": bool(same_rows), "max_abs_lr_diff": dl,
                             "max_abs_e_held_diff": de, "states_equal": st, "max_abs_lr_diff_after_cut": aft, "pass": good}
    # refit-level training check: a refit at close r whose training labels end <= r - 5 <= cut must be identical
    # (leaf, validation MSE to the bit, row counts); the first refit with r - 5 > cut is reported (it should change)
    # (float noise: sklearn's threaded tree average (n_jobs 4) and ml_common.fwd_mean_rv's reversed rolling mean move
    # values by ~1e-16 relative between two runs; "unchanged" = same leaf / row counts and MSEs within 1e-9 relative,
    # "changed" = a different leaf or an MSE moved by more than 1e-6 relative)
    refit_rows, refit_ok, first_after = [], True, {}
    rel = lambda a_, b_: abs(a_ - b_) / max(abs(a_), 1e-300)
    for tgt in ("ret", "vol"):
        ia = {x["refit_close"]: x for x in A["meta"][f"refits_{tgt}"]}
        ib = {x["refit_close"]: x for x in B["meta"][f"refits_{tgt}"]}
        for r in sorted(ia):
            x, y = ia[r], ib.get(r)
            struct = y is not None and all(x[q] == y[q] for q in ("leaf", "n_fit", "n_val", "span"))
            r_mse = None if y is None else rel(x["val_mse"], y["val_mse"])
            r_zero = None if y is None else rel(x["val_mse_zero"], y["val_mse_zero"])
            same = struct and r_mse <= 1e-9 and r_zero <= 1e-9
            changed = y is None or not struct or r_mse > 1e-6 or r_zero > 1e-6
            must = r - 5 <= cut_i
            refit_rows.append({"tgt": tgt, "refit": str(A["cal"][r].date()), "train_labels_end_le_cut": must,
                               "unchanged": same, "changed": changed, "struct_equal": struct,
                               "rel_diff_val_mse": r_mse, "rel_diff_val_mse_zero": r_zero,
                               "bit_identical": y is not None and all(x[q] == y[q] for q in (
                                   "leaf", "val_mse", "val_mse_zero", "n_fit", "n_val", "span"))})
            if must and not same:
                refit_ok = False
            if not must and tgt not in first_after:
                first_after[tgt] = {"refit": str(A["cal"][r].date()), "changed": changed}
    ok &= refit_ok
    out["refits"] = {"pass": refit_ok, "rows": refit_rows, "first_refit_with_perturbed_labels": first_after}
    # the perturbation must have had an effect after the cut (otherwise the test proves nothing)
    eff = (out["forecasts"]["max_abs_diff_after_cut (should be > 0)"]["mu_hat"] or 0) > 1e-6
    rec(f"{label}: forecasts, targets, refits trained on labels ending <= cut, and base / X7-K1 / next-close path rows "
        f"at sessions <= cut unchanged when every price, volume and VIX after the cut is perturbed", ok and eff,
        dict(out, perturbation_effective=eff))
    return ok and eff, first_after


def _lookahead(a, window, cuts, n_refits, label):
    PERTURB["cut"] = None
    if window == "DEV":
        c0 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "DEV")
    else:
        c0 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "HOLDOUT", purpose=PURPOSE)
    base = _run_all(c0, n_refits)
    res = {"refits": [str(c0.cal[r].date()) for r in c0.refits[:n_refits + 1]]}
    for cut_i_rel in cuts:
        cut_i = int(c0.refits[cut_i_rel[0]] + cut_i_rel[1])
        cut_date = c0.cal[cut_i]
        PERTURB.update(cut=cut_date, seed=11 + cut_i)
        try:
            if window == "DEV":
                c1 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "DEV")
            else:
                c1 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "HOLDOUT", purpose=PURPOSE)
        finally:
            PERTURB["cut"] = None
        pert = _run_all(c1, n_refits)
        ok, first_after = _compare_upto(base, pert, cut_i, cut_date,
                                        f"{label} cut {cut_date.date()} (refit {cut_i_rel[0] + 1} + {cut_i_rel[1]})")
        res[str(cut_date.date())] = {"pass": ok, "first_refit_with_perturbed_labels": first_after}
        if cut_i_rel[1] == -6:   # power check: refit k's last training label ends at r_k - 5, which is now perturbed
            want = str(c0.cal[c0.refits[cut_i_rel[0]]].date())
            pw = all(v["refit"] == want and v["changed"] for v in first_after.values()) and len(first_after) == 2
            rec(f"{label} power: with the cut at refit {cut_i_rel[0] + 1} - 6 the refit at {want} (whose last label "
                f"ends at its close - 5) changes for both forests, so the purge + embargo boundary is exactly 5", pw,
                first_after)
    return c0, base, res


PURPOSE = "M03 HOLDOUT: skeptic pseudo-HOLDOUT test on DEV data only (tripwired; never logged)"
PSEUDO = {"DEV_END": pd.Timestamp("2024-06-28"), "HO_START": pd.Timestamp("2024-07-01"),
          "HO_END": pd.Timestamp("2025-06-30")}


def step_lookahead(a):
    t0 = time.time()
    c0, base, res = _lookahead(a, "DEV", [(2, 0), (2, 9), (1, -1), (1, -5), (1, -6)], 3, "DEV branch")
    # diagnostic: are the frozen labels exact functions of data through i + 21? (fwd_logret: a ratio; fwd_mean_rv: a
    # rolling mean over the REVERSED series, so its float rounding can depend on later values)
    cut = int(c0.refits[2])
    rng = np.random.default_rng(5)
    c1 = U.Ctx()
    c1.C = c0.C.copy()
    c1.rv = c0.rv.copy()
    c1.C[cut + 1:] *= np.exp(rng.normal(0, 0.08, c1.C[cut + 1:].shape))
    c1.rv[cut + 1:] *= np.exp(rng.normal(0, 0.3, c1.rv[cut + 1:].shape))
    rows = slice(0, cut - 21 + 1)          # labels ending at or before the cut
    lr0, lr1 = U.fwd_logret(c0, 21)[rows], U.fwd_logret(c1, 21)[rows]
    v0, v1 = np.sqrt(U.fwd_mean_rv(c0, 21))[rows], np.sqrt(U.fwd_mean_rv(c1, 21))[rows]
    fin = np.isfinite(v0) & np.isfinite(v1)
    dv = np.abs(v0[fin] - v1[fin])
    relv = dv / np.abs(v0[fin])
    ok_r = bool(np.array_equal(lr0, lr1, equal_nan=True))
    rec("labels ending <= cut: next-21 log return bit-identical when later prices move; next-21 volatility label equal "
        "up to float rounding (reversed rolling mean)", ok_r and float(relv.max()) <= 1e-12,
        {"cut": str(c0.cal[cut].date()), "logret_bit_identical": ok_r, "vol_labels": int(fin.sum()),
         "vol_labels_not_bit_identical": int((dv > 0).sum()), "vol_max_abs_diff": float(dv.max()),
         "vol_max_rel_diff": float(relv.max())})
    save("lookahead", {"seconds": round(time.time() - t0, 1), "detail": res})


def step_pseudo(a):
    t0 = time.time()
    log_sha0 = E.sha256_file(READ_LOG)
    saved_log = H.READ_LOG
    H.READ_LOG = os.path.join(OUT, "pseudo_never_written.log")
    try:
        for k, v in PSEUDO.items():
            setattr(E, k, v)
        c0, base, res = _lookahead(a, "HOLDOUT", [(2, 0), (2, 9), (1, -1), (0, -5), (0, -6)], 3,
                                   "pseudo-HOLDOUT branch")
        # HOLDOUT-branch calendar / runs / refits, recomputed here as code/holdout_benchmarks.py does
        bl = E.blocks(c0.cal, "HOLDOUT")
        mem = E.block_universe(c0.panel, c0.names, bl)
        runs = E.member_runs(mem, bl, first_block=int(bl["block"].min()))
        a0 = int(np.flatnonzero(c0.cal >= E.HO_START)[0])
        ok = eq(runs, c0.runs) and c0.refits == [int(s) - 1 for s in bl["s"]] and c0.i_open == a0 - 1 and \
            c0.first_block == 0 and int(bl["s"].iloc[0]) == a0 and bool(c0.monthly[c0.refits].all()) and \
            int(c0.monthly.sum()) == len(c0.refits) and eq(c0.blp.reset_index(drop=True), bl.reset_index(drop=True))
        rec("pseudo-HOLDOUT: runs == member_runs(block_universe(blocks(cal,'HOLDOUT')), first block), refits = close "
            "before each block, opening close = last pseudo-DEV session, monthly flags = refits", ok,
            {"runs": len(runs), "refits": len(c0.refits), "first_refit": str(c0.cal[c0.refits[0]].date()),
             "first_session": str(c0.cal[a0].date()), "blocks": len(bl), "full": int(bl["full"].sum())})
        rr, rv = base["meta"]["refits_ret"], base["meta"]["refits_vol"]
        spans = [x["span"] for x in rr]
        first_row = [x["refit_close"] - 26 - x["span"] + 1 for x in rr]
        rec("pseudo-HOLDOUT: training window expanding from a fixed start (span + 21 per refit, last label <= refit - 5)",
            all(b_ - a_ == 21 for a_, b_ in zip(spans, spans[1:])) and len(set(first_row)) == 1 and
            [x["refit_close"] for x in rr] == c0.refits[:3] and [x["refit_close"] for x in rv] == c0.refits[:3],
            {"spans": spans, "implied_first_training_session": [str(c0.cal[i].date()) for i in set(first_row)],
             "n_fit": [x["n_fit"] for x in rr], "refits": [x["refit_date"] for x in rr]})
    finally:
        for k, v in REAL.items():
            setattr(E, k, v)
        H.READ_LOG = saved_log
    rec("real read log unchanged; no pseudo log written", E.sha256_file(READ_LOG) == log_sha0 and
        not os.path.exists(os.path.join(OUT, "pseudo_never_written.log")), E.sha256_file(READ_LOG))
    save("pseudo", {"seconds": round(time.time() - t0, 1), "detail": res})


# ------------------------------------------------------------------------------------------------ compare (full DEV run)
def _close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


def step_compare(a):
    d = a.dir
    vref = os.path.join(ROOT, "results", "variants", "M03")
    with open(os.path.join(d, "M03", "meta.json")) as fh:
        mm = json.load(fh)
    with open(os.path.join(vref, "meta.json")) as fh:
        rm = json.load(fh)
    rec("run under test: DEV, 500 trees, all refits, n_jobs 4", mm["window"] == "DEV" and mm["trees"] == 500 and
        mm["max_refits"] is None and len(mm["refits_ret"]) == 16 == len(rm["refits_ret"]),
        {k: mm.get(k) for k in ("window", "trees", "n_jobs", "max_refits")} | {"refits": len(mm["refits_ret"])})
    rows, bad = [], []
    for tgt in ("ret", "vol"):
        for i, (x, y) in enumerate(zip(mm[f"refits_{tgt}"], rm[f"refits_{tgt}"])):
            same = all(x[q] == y[q] for q in ("refit_close", "leaf", "n_fit", "n_val", "n_pred", "span"))
            dv = abs(x["val_mse"] - y["val_mse"])
            rows.append([tgt, i + 1, x["refit_date"], x["leaf"], y["leaf"], dv, x["secs"], y["secs"]])
            if not same or dv > 1e-12:
                bad.append([tgt, i + 1])
    rec("all 32 refits: refit close, chosen min_samples_leaf, n_fit, n_val, n_pred, span equal; val MSE within 1e-12",
        not bad, {"different": bad, "rows[tgt, k, date, leaf_mine, leaf_file, |dmse|, secs_mine, secs_file]": rows})
    for kind, cols in (("forecasts", ["mu_hat", "var_hat"]), ("targets", ["target", "m_hat", "v_hat"])):
        A = pd.read_parquet(os.path.join(d, "M03", f"{kind}.parquet"))
        B = pd.read_parquet(os.path.join(vref, f"{kind}.parquet"))
        m = A.merge(B, on=["date", "ticker"], how="outer", suffixes=("", "_f"), indicator=True)
        both = m["_merge"] == "both"
        dd = {cc: float(np.nanmax(np.abs(m.loc[both, cc] - m.loc[both, cc + "_f"]))) for cc in cols}
        extra = {}
        if kind == "targets":
            extra["decision_equal"] = bool((m.loc[both, "decision"] == m.loc[both, "decision_f"]).all())
            extra["window_labels"] = sorted(A["window"].unique())
        first = m[both & (m["date"] < pd.Timestamp("2024-04-05"))]
        d1 = {cc: float(np.nanmax(np.abs(first[cc] - first[cc + "_f"]))) for cc in cols}
        rec(f"{kind}: every (date, ticker) of results/variants/M03 reproduced, max |diff| <= 1e-12 (first refit "
            f"alone too)", bool(both.all()) and max(dd.values()) <= 1e-12 and extra.get("decision_equal", True),
            {"rows_both": int(both.sum()), "only_mine": int((m["_merge"] == "left_only").sum()),
             "only_file": int((m["_merge"] == "right_only").sum()), "max_abs_diff": dd,
             "first_refit_rows": int(len(first)), "first_refit_max_abs_diff": d1, **extra})
    # daily files vs records (tolerance: forest float order can move lr by ~1e-15)
    X7D = os.path.join(ROOT, "results", "dev", "exits_ml", "x7")
    for mine, ref in (("M03/daily_returns.parquet", os.path.join(ROOT, "results", "dev", "M03", "daily_returns.parquet")),
                      ("M03-X7dd25-K1/daily_returns.parquet", os.path.join(X7D, "M03-X7dd25-K1", "daily_returns.parquet")),
                      ("M03-X7dd25-K1/sens/X7dd25-K2.parquet", os.path.join(X7D, "M03-X7dd25-K2", "daily_returns.parquet")),
                      ("M03-X7dd25-K1/sens/X7dd25-K3.parquet", os.path.join(X7D, "M03-X7dd25-K3", "daily_returns.parquet"))):
        A = pd.read_parquet(os.path.join(d, mine)).sort_values(["ticker", "run", "i"]).reset_index(drop=True)
        B = pd.read_parquet(ref).sort_values(["ticker", "run", "i"]).reset_index(drop=True)
        same = len(A) == len(B) and (A[["ticker", "run", "i"]].to_numpy() == B[["ticker", "run", "i"]].to_numpy()).all()
        dmax = {cc: float(np.max(np.abs(A[cc].to_numpy(float) - B[cc].to_numpy(float)))) for cc in
                ("lr", "cost", "turnover", "e_held")} if same else None
        st = same and bool((A["state"] == B["state"]).all() and (A["fund_synth"] == B["fund_synth"]).all())
        rec(f"daily {mine} == {os.path.relpath(ref, ROOT)} (rows, states; lr/cost/turnover/e_held within 1e-12)",
            bool(same and st and max(dmax.values()) <= 1e-12), {"rows": [len(A), len(B)], "max_abs_diff": dmax})
    save("compare")


# ------------------------------------------------------------------------------------------------ stats (own code)
def _blocks_from_cal(d):
    with open(os.path.join(d, "M03-X7dd25-K1", "calendar.json")) as fh:
        cal = json.load(fh)
    blp = pd.DataFrame(cal["blp"])
    return cal, blp


def _block_D(strat, bench, blp, tickers=None):
    """Per full block: cross-name mean of per-name (strategy - benchmark) block sums over names present in both."""
    full = blp[blp["full"]]
    out = []
    for _, r in full.iterrows():
        s, e = int(r["s"]), int(r["e"])
        a = strat[(strat["i"] >= s) & (strat["i"] <= e)]
        b = bench[(bench["i"] >= s) & (bench["i"] <= e)]
        if tickers is not None:
            a, b = a[a["ticker"].isin(tickers)], b[b["ticker"].isin(tickers)]
        sa, sb = a.groupby("ticker")["lr"].sum(), b.groupby("ticker")["lr"].sum()
        com = sa.index.intersection(sb.index)
        if len(com):
            out.append((int(r["block"]), float((sa[com] - sb[com]).mean()), len(com)))
    return out


def _tstats(D):
    D = np.asarray(D, float)
    n = len(D)
    t = D.mean() / D.std(ddof=1) * math.sqrt(n)
    return {"n": n, "mean": float(D.mean()), "annual": float(D.mean() * 12), "t": float(t), "df": n - 1,
            "p": float(SS.t.sf(t, n - 1))}


def _holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def _bh(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty_like(p)
    run = 1.0
    for rank, i in zip(range(m, 0, -1), o):
        run = min(run, p[i] * m / rank)
        adj[i] = run
    return adj


def _label(est, holm_p, df, n, pbo_ok, contaminated):
    if not (np.isfinite(est) and est > 0):
        return "failed"
    bar = float(SS.t.sf(2.0, df))
    return "tested" if (n >= 12 and holm_p <= bar and pbo_ok and not contaminated) else "promising"


def step_stats(a):
    d = a.dir
    with open(os.path.join(d, "m03_holdout.json")) as fh:
        R = json.load(fh)
    cal, blp = _blocks_from_cal(d)
    rd = lambda rel: pd.read_parquet(os.path.join(d, rel))
    st, base, x7 = rd("M03-X7dd25-K1/bench/hold_stock.parquet"), rd("M03/daily_returns.parquet"), \
        rd("M03-X7dd25-K1/daily_returns.parquet")
    m_main = _tstats([x[1] for x in _block_D(x7, st, blp)])
    m_exit = _tstats([x[1] for x in _block_D(x7, base, blp)])
    m_base = _tstats([x[1] for x in _block_D(base, st, blp)])
    f, ex, b = R["finalist_M03-X7dd25-K1"], R["exit_X7_minus_base"], R["base_M03"]
    ok = _close(m_main["annual"], f["excess_annual"]) and _close(m_main["t"], f["excess_t"]) and \
        _close(m_main["p"], f["excess_p_one_sided"]) and m_main["df"] == f["df"] and \
        _close(m_exit["annual"], ex["annual"]) and _close(m_exit["t"], ex["t"]) and _close(m_exit["p"], ex["p_one_sided"]) \
        and m_exit["df"] == ex["df"] and _close(m_base["annual"], b["excess_annual"]) and _close(m_base["t"], b["excess_t"])
    rec("main (X7 vs hold stock), exit (X7 - base) and base: block t over full blocks, df = full blocks - 1, one-sided "
        "p, recomputed with numpy/scipy from the daily files", ok,
        {"mine": {"main": m_main, "exit": m_exit, "base": m_base},
         "runner": {"main": [f["excess_annual"], f["excess_t"], f["df"], f["excess_p_one_sided"]],
                    "exit": [ex["annual"], ex["t"], ex["df"], ex["p_one_sided"]], "base": [b["excess_annual"], b["excess_t"]]}})
    with open(os.path.join(ROOT, "results", "holdout", "holdout_results.json")) as fh:
        hr = json.load(fh)
    hyp = {h["id"]: h for h in hr["hypotheses"]}
    t10m, t10e = hyp["T10-mix-X2_a10b10-K1:main"], hyp["T10-mix-X2_a10b10-K1:exit"]
    with open(os.path.join(ROOT, "docs", "FINALISTS.json")) as fh:
        fin = json.load(fh)
    pbo = [x for x in fin["path_finalists"] if x["id"] == "M03-X7dd25-K1"][0]["pool_pbo"]
    p = np.array([m_main["p"], m_exit["p"], t10m["p"], t10e["p"]])
    holm, bh, bon = _holm(p), _bh(p), np.minimum(1, 4 * p)
    t10dev = hr["T10_dev"]
    g_own = hr["T10_holdout"]["T10-mix-X2_a10b10-K1"]["G_own_session"]
    labs = [_label(m_main["mean"], holm[0], m_main["df"], m_main["n"], pbo <= 0.5, False),
            _label(m_exit["mean"], holm[1], m_exit["df"], m_exit["n"], pbo <= 0.5, False),
            _label(t10m["estimate"], holm[2], t10m["df"], t10m["episodes"], g_own > 0 and t10dev["pool_pbo"] <= 0.5, True),
            _label(t10e["estimate"], holm[3], t10e["df"], t10e["episodes"], g_own > 0 and t10dev["pool_pbo"] <= 0.5, True)]
    fam = R["holm"]["family"]
    rows = []
    good = len(fam) == 4
    for k, h in enumerate(fam):
        r_ = {"id": h["id"], "p": [p[k], h["p_used"]], "holm": [holm[k], h["holm_4"]], "bh": [bh[k], h["bh_4"]],
              "bonf": [bon[k], h["bonferroni_4"]], "292p": [min(1, 292 * p[k]), h["allK_292xp_amendment1"]],
              "label": [labs[k], h["label"]]}
        rows.append(r_)
        good &= all(_close(*r_[q]) for q in ("p", "holm", "bh", "bonf", "292p")) and labs[k] == h["label"]
    rec("Holm(4) / BH / Bonferroni / 292 x p / labels recomputed (T10 p from holdout_results.json, PBO "
        f"{pbo:.3f}, T10 contaminated)", good, rows)
    # one stock: MU (pick), NVDA, TSM
    one = R["one_stock"]
    rows, good = {}, True
    for u in ("MU", "NVDA", "TSM"):
        Du = [x[1] for x in _block_D(x7, st, blp, [u])]
        tt = _tstats(Du)
        pr = one["per_name"][u]
        rows[u] = {"mine": [tt["annual"], tt["t"], tt["n"]], "runner": [pr["excess_vs_stock_annual"], pr["excess_t"], pr["blocks"]]}
        good &= _close(tt["annual"], pr["excess_vs_stock_annual"]) and _close(tt["t"], pr["excess_t"]) and tt["n"] == pr["blocks"]
    mu = rows["MU"]["mine"][0]
    good &= one["pick"] == "MU" and one["confirmation"]["confirmed"] == (mu > 0)
    rec("one stock: MU (pick) confirmation = per-name excess vs hold-stock > 0; NVDA, TSM beside; recomputed", good,
        rows | {"confirmed_runner": one["confirmation"]["confirmed"]})
    save("stats")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("pairs")
    ap.add_argument("fear_root")
    ap.add_argument("step", choices=["context", "lookahead", "pseudo", "compare", "stats"])
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    if a.dir:
        a.dir = os.path.abspath(a.dir)
    {"context": step_context, "lookahead": step_lookahead, "pseudo": step_pseudo, "compare": step_compare,
     "stats": step_stats}[a.step](a)
    assert E.DEV_END == REAL["DEV_END"] and E.HO_END == REAL["HO_END"]


if __name__ == "__main__":
    main()
