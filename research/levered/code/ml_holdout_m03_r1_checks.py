"""DEV-only checks of code/ml_holdout_m03_r1.py, the round-1 fix (finding R1-F1: forest checkpoint and resume) of the
one-time HOLDOUT runner of M03-X7dd25-K1. Nothing here loads a date past engine.DEV_END; the HOLDOUT-branch tests run
on the builder's pseudo-HOLDOUT window inside DEV with a test read log, as in code/ml_holdout_m03_checks.py.

The builder's checks (code/ml_holdout_m03_checks.py, imported unchanged) are re-run with their runner module replaced
by the fixed runner and their folders redirected to results/rehearsal_m03_r1 (checks in results/rehearsal_m03_r1/checks).

Usage (from W):  OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B code/ml_holdout_m03_r1_checks.py \
                     DATA_DIR PAIRS_CSV FEAR_ROOT <step> [--dir DIR] [--tag TAG]
Builder steps, same code, fixed runner: snapshot, context, forest, downstream, rehearsal, timing, isolation,
  holdout_branch, pseudo_holdout
Adapted: refusals (the builder's cases with this runner's file name, plus the --forests-from refusals)
New:
  verify_finding  R1-F1 as reviewed, on DEV (5 trees, 1 refit): the reviewed runner leaves nothing on disk when a
                  run_m03 step after the forests raises; the fixed runner leaves both walk-forwards and every refit
  checkpoint_content  the rehearsal's checkpoint holds exactly the predictions behind its forecasts file
  equal_r0        the fixed runner's 20-tree rehearsal vs the reviewed runner's (results/rehearsal_m03): every file and
                  statistic equal within 1e-12
  resume_dev      DEV, 20 trees: (a) a run_m03 step after the forests raises; --forests-from fits no forest and every
                  output equals the rehearsal; (b) the report-only steps raise: the run finishes, the errors are
                  recorded; (c) a failure inside the vol walk-forward after 3 refits; the resume reads back the ret
                  walk-forward and the 3 vol refits, fits the other 13; outputs equal the rehearsal
  kill_dev        DEV, 20 trees: SIGKILL of a separate runner process during the vol walk-forward; resume; equal
  corrupt_dev     DEV, 20 trees: a checkpoint copy with damaged or mismatched parts: those are rejected (with the reason)
                  and refitted as frozen, the rest read back; outputs equal the rehearsal
  resume_forest   the 500-tree, 2-refit forest check read back with --forests-from: no forest fitted, frames equal
  pseudo_resume   the HOLDOUT branch on the pseudo-HOLDOUT window: a failure after the forests, the refusal of a plain
                  second read and of --forests-from without --rerun-reason or from a DEV checkpoint, the logged resume
                  (no forest fitted) equal to an uninterrupted run; a failure inside the vol walk-forward and a resume
                  that fits only the missing refits
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import engine as E
import ml_common as U
import ml_holdout_m03_r1 as H
import ml_holdout_m03_checks as CK      # the builder's checks, unchanged; rebound below

CK.H = H
CK.RDIR = H.REHEARSAL_DIR
CK.CDIR = os.path.join(CK.RDIR, "checks")
CK.PROTECTED = CK.PROTECTED + ["code/ml_holdout_m03.py", "code/ml_holdout_m03_checks.py"]
CK.PROTECTED_TREES = CK.PROTECTED_TREES + ["results/rehearsal_m03"]
ROOT, RDIR = H.ROOT, H.REHEARSAL_DIR
R0 = os.path.join(ROOT, "results", "rehearsal_m03")          # the reviewed runner's rehearsal (sha256 891b0f39...)
TOL = 1e-12
rec, save = CK.rec, CK.save

FILES = ["M03/targets.parquet", "M03/forecasts.parquet", "M03/daily_returns.parquet",
         "M03-X7dd25-K1/daily_returns.parquet", "M03-X7dd25-K1/cells.parquet",
         "M03-X7dd25-K1/sens/X7dd25-K2.parquet", "M03-X7dd25-K1/sens/X7dd25-K3.parquet",
         "M03-X7dd25-K1/sens/nextclose_X7dd25-K1.parquet", "M03-X7dd25-K1/sens/nextclose_M03.parquet",
         "M03-X7dd25-K1/sens/syncost_X7dd25-K1.parquet", "M03-X7dd25-K1/sens/syncost_M03.parquet",
         "M03-X7dd25-K1/bench/hold_stock.parquet", "M03-X7dd25-K1/bench/hold_fund.parquet",
         "M03-X7dd25-K1/bench/cash.parquet"]
SECTIONS = ["window", "mode", "label", "finalist", "base", "calendar", "benchmarks", "benchmark_consistency", "base_M03",
            "finalist_M03-X7dd25-K1", "exit_X7_minus_base", "holm", "labels", "sensitivities", "one_stock"]


# ------------------------------------------------------------------------------------------------ helpers

class Patch:
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value = obj, name, value

    def __enter__(self):
        self.old = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.value)
        return self

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.old)
        return False


class FitCounter:
    """Counts every random forest fitted in this process (sklearn BaseForest.fit), independently of the runner."""

    def __enter__(self):
        import sklearn.ensemble._forest as SF
        self.SF, self.orig, self.n = SF, SF.BaseForest.fit, 0

        def fit(est, *a, **kw):
            self.n += 1
            return self.orig(est, *a, **kw)
        SF.BaseForest.fit = fit
        return self

    def __exit__(self, *exc):
        self.SF.BaseForest.fit = self.orig
        return False


def run_main(argv):
    try:
        H.main(argv)
        return 0, "returned"
    except SystemExit as ex:
        return ex.code, str(ex)
    except Exception as ex:   # noqa: BLE001  (a test expects some runs to raise)
        return "exception", f"{type(ex).__name__}: {ex}"


def boom(what):
    def f(*a, **kw):
        raise RuntimeError(f"injected failure in {what} (test)")
    return f


def fail_in_vol_after(n_ok):
    """ml_common.walk_forward that lets the vol walk-forward fit n_ok refits, then raises (a crash mid-forest)."""
    orig_wf = U.walk_forward

    def wf(c, df, fcols, h, fit_predict, name, **kw):
        if not name.endswith("-vol"):
            return orig_wf(c, df, fcols, h, fit_predict, name, **kw)
        cnt = {"k": 0}

        def fp(*arrays):
            if cnt["k"] >= n_ok:
                raise RuntimeError(f"injected failure in {name} at refit {cnt['k'] + 1} (test)")
            cnt["k"] += 1
            return fit_predict(*arrays)
        return orig_wf(c, df, fcols, h, fp, name, **kw)
    return wf


def jload(p):
    with open(p) as fh:
        return json.load(fh)


def cmp_json(a, b, path="", out=None, skip_keys=(), tol=TOL):
    """Recursive comparison: numbers within tol (NaN == NaN), everything else exact; skip_keys at any depth."""
    out = out if out is not None else {"max_abs": 0.0, "numbers": 0, "bit_identical": 0, "diff": []}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in skip_keys:
                continue
            p = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                out["diff"].append(f"{p}: only on one side")
            else:
                cmp_json(a[k], b[k], p, out, skip_keys, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["diff"].append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                cmp_json(x, y, f"{path}[{i}]", out, skip_keys, tol)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            out["diff"].append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        out["numbers"] += 1
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb) or math.isinf(fa) or math.isinf(fb):
            ok = (math.isnan(fa) and math.isnan(fb)) or fa == fb
            out["bit_identical"] += int(ok)
        else:
            d = abs(fa - fb)
            out["max_abs"] = max(out["max_abs"], d)
            out["bit_identical"] += int(fa == fb)
            ok = d <= tol
        if not ok:
            out["diff"].append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out["diff"].append(f"{path}: {str(a)[:100]!r} vs {str(b)[:100]!r}")
    return out


def cmp_frames(A, B, tol=TOL):
    if list(A.columns) != list(B.columns) or len(A) != len(B):
        return {"ok": False, "why": f"columns {list(A.columns)} vs {list(B.columns)}, rows {len(A)} vs {len(B)}"}
    A, B = A.reset_index(drop=True), B.reset_index(drop=True)
    mx, n_num, n_eq, bad = 0.0, 0, 0, []
    for col in A.columns:
        x, y = A[col], B[col]
        if str(x.dtype) != str(y.dtype):
            bad.append(f"{col}: dtype {x.dtype} vs {y.dtype}")
            continue
        if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            nan_ok = bool(np.array_equal(np.isnan(xa), np.isnan(ya)))
            fin = np.isfinite(xa) & np.isfinite(ya)
            d = np.abs(xa[fin] - ya[fin])
            m = float(d.max()) if d.size else 0.0
            inf_ok = bool(np.array_equal(xa[np.isinf(xa)], ya[np.isinf(ya)]))
            n_num += len(xa)
            n_eq += int(((xa == ya) | (np.isnan(xa) & np.isnan(ya))).sum())
            mx = max(mx, m)
            if not nan_ok or not inf_ok or m > tol:
                bad.append(f"{col}: max |diff| {m:.3e}, NaN positions equal {nan_ok}")
        elif not x.equals(y):
            bad.append(f"{col}: values differ")
    return {"ok": not bad, "rows": len(A), "max_abs": mx, "bit_identical_share": (n_eq / n_num) if n_num else 1.0,
            "bad": bad}


def compare_runs(da, db, skip_sections=(), skip_meta=(), tol=TOL) -> tuple:
    """Every output file and every statistic of run folder da vs db (timing, run records and read records aside)."""
    det, ok = {"files": {}}, True
    for f in FILES:
        pa, pb = os.path.join(da, f), os.path.join(db, f)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            det["files"][f] = "missing"
            ok = False
            continue
        r = cmp_frames(pd.read_parquet(pa), pd.read_parquet(pb), tol)
        det["files"][f] = {k: r.get(k) for k in ("ok", "rows", "max_abs", "bit_identical_share", "bad", "why")}
        ok &= r["ok"]
    ra, rb = jload(os.path.join(da, "m03_holdout.json")), jload(os.path.join(db, "m03_holdout.json"))
    sec = cmp_json({k: ra.get(k) for k in SECTIONS if k not in skip_sections},
                   {k: rb.get(k) for k in SECTIONS if k not in skip_sections}, tol=tol)
    fa = {k: v for k, v in (ra.get("forests") or {}).items() if k not in ("rf", "deviation")}
    fb = {k: v for k, v in (rb.get("forests") or {}).items() if k not in ("rf", "deviation")}
    if "forests.oos_r2_return_forecast" in skip_sections:
        fa.pop("oos_r2_return_forecast", None)
        fb.pop("oos_r2_return_forecast", None)
    fo = cmp_json(fa, fb, "forests", skip_keys=("secs", "targets_sha256", "forecasts_sha256"), tol=tol)
    ma, mb = jload(os.path.join(da, "M03", "meta.json")), jload(os.path.join(db, "M03", "meta.json"))
    keys = [k for k in ("pool", "refits_ret", "refits_vol", "kill", "targets_rows", "forecasts_rows", "window", "trees",
                        "n_jobs", "max_refits") if k not in skip_meta]
    me = cmp_json({k: ma.get(k) for k in keys}, {k: mb.get(k) for k in keys}, "meta", skip_keys=("secs",), tol=tol)
    ca = jload(os.path.join(da, "M03-X7dd25-K1", "calendar.json"))
    cb = jload(os.path.join(db, "M03-X7dd25-K1", "calendar.json"))
    ce = cmp_json({k: v for k, v in ca.items() if k not in ("read", "panel_info")},
                  {k: v for k, v in cb.items() if k not in ("read", "panel_info")}, "calendar.json", tol=tol)
    for name, r in (("statistics", sec), ("forests", fo), ("meta", me), ("calendar_json", ce)):
        det[name] = {"numbers": r["numbers"], "bit_identical": r["bit_identical"], "max_abs": r["max_abs"],
                     "diff": r["diff"][:8]}
        ok &= not r["diff"]
    det["targets_forecasts_file_sha256_equal"] = [ma.get("targets_sha256") == mb.get("targets_sha256"),
                                                  ma.get("forecasts_sha256") == mb.get("forecasts_sha256")]
    return bool(ok), det


def short(det):
    """A compact view of compare_runs' details for the PASS/FAIL line."""
    return {"files_ok": sum(1 for v in det["files"].values() if isinstance(v, dict) and v["ok"]),
            "files": len(det["files"]),
            "max_abs_file": max((v["max_abs"] for v in det["files"].values() if isinstance(v, dict)), default=None),
            "min_bit_identical_share": min((v["bit_identical_share"] for v in det["files"].values()
                                            if isinstance(v, dict)), default=None),
            **{k: {q: det[k][q] for q in ("numbers", "bit_identical", "max_abs", "diff")}
               for k in ("statistics", "forests", "meta", "calendar_json")},
            "targets_forecasts_file_sha256_equal": det["targets_forecasts_file_sha256_equal"]}


def dev_args(a, out, *extra, trees="20"):
    return [a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--trees", trees, "--out", out, *extra]


def fresh(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    return path


# ------------------------------------------------------------------------------------------------ R1-F1 as reviewed

def step_verify_finding(a):
    """The reviewed runner, DEV, 5 trees, 1 refit, with a step after the forests made to raise: nothing on disk. Then the
    fixed runner under the same failure (r2_kill, now report only) and under a failure of a step that is not report
    only (forecasts_frame): the forests are on disk in both cases."""
    import importlib
    H0 = importlib.import_module("ml_holdout_m03")         # the reviewed file, sha256 891b0f39...
    sha0 = E.sha256_file(H0.THIS_FILE)
    base = fresh(os.path.join(RDIR, "verify_finding"))
    o0, o1, o2 = (os.path.join(base, x) for x in ("reviewed_r2_kill", "fixed_r2_kill", "fixed_forecasts_frame"))

    def files(d):
        return sorted(os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else []

    err0 = None
    with Patch(U, "r2_kill", boom("r2_kill")):
        try:
            H0.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--trees", "5", "--max-refits", "1", "--out", o0])
        except Exception as ex:   # noqa: BLE001
            err0 = f"{type(ex).__name__}: {ex}"
    f0 = files(o0)
    rec("R1-F1 reproduced on the reviewed runner (sha256 %s): a failure in r2_kill after both forests leaves no forest "
        "prediction on disk" % sha0[:12], sha0.startswith("891b0f39") and err0 is not None and not any(
            f.endswith(".parquet") or f.endswith(".npy") for f in f0), {"exception": err0, "files_left": f0})
    with Patch(U, "r2_kill", boom("r2_kill")):
        code1, msg1 = run_main(dev_args(a, o1, "--max-refits", "1", trees="5"))
    m1 = jload(os.path.join(o1, "M03", "meta.json")) if os.path.exists(os.path.join(o1, "M03", "meta.json")) else {}
    c1 = jload(os.path.join(o1, "m03_computed.json")) if os.path.exists(os.path.join(o1, "m03_computed.json")) else {}
    st1 = H.checkpoint_status(os.path.join(o1, H.CKPT))
    rec("fixed runner: the same r2_kill failure is recorded (report only) and the run goes on to write the variant",
        code1 == 0 and "error" in (m1.get("kill") or {}) and [e["id"] for e in c1.get("errors", [])] ==
        ["run_m03 r2_kill (report only)"] and all(v["walk_forward_complete"] for v in st1.values()) and len(st1) == 2,
        {"exit": code1, "msg": msg1[:200], "kill": m1.get("kill"), "errors": [e["id"] for e in c1.get("errors", [])],
         "checkpoint": st1})
    with Patch(U, "forecasts_frame", boom("forecasts_frame")):
        code2, msg2 = run_main(dev_args(a, o2, "--max-refits", "1", trees="5"))
    st2 = H.checkpoint_status(os.path.join(o2, H.CKPT))
    f2 = files(o2)
    rec("fixed runner: a failure in a step that is not report only (forecasts_frame) stops the run with both "
        "walk-forwards and every refit on disk", code2 == "exception" and "forecasts_frame" in msg2 and len(st2) == 2
        and all(v["walk_forward_complete"] and v["refits_saved"] == 1 for v in st2.values())
        and not os.path.exists(os.path.join(o2, "M03")), {"exit": code2, "msg": msg2[:200], "checkpoint": st2,
                                                          "files_left": f2})
    save("verify_finding", {"reviewed_runner_sha256": sha0})


# ------------------------------------------------------------------------------------------------ checkpoint content

def step_checkpoint_content(a):
    """The rehearsal's checkpoint (results/rehearsal_m03_r1/M03_forest_checkpoint) holds exactly the predictions behind
    its forecasts file: the frozen ml_common.wide and forecasts_frame applied to the saved walk-forwards (mu = ret
    prediction, var = 21 x vol prediction^2, as run_m03 does) give the forecasts file bit for bit; the refit files
    concatenate to the walk-forward file; each record's sha256 matches its file; the saved per-refit info equals meta."""
    d = a.dir or RDIR
    ck = os.path.join(d, H.CKPT)
    c = H.setup_window(a.data_dir, a.pairs, a.fear_root, "DEV")
    fc = pd.read_parquet(os.path.join(d, "M03", "forecasts.parquet"))
    meta = jload(os.path.join(d, "M03", "meta.json"))
    out, ok_all, wfs = {}, True, {}
    for name, tgt in (("M03-ret", "ret"), ("M03-vol", "vol")):
        m = jload(os.path.join(ck, name, "walk_forward.json"))
        wf = pd.read_parquet(os.path.join(ck, name, "walk_forward.parquet"))
        wfs[tgt] = wf
        sha_ok = E.sha256_file(os.path.join(ck, name, "walk_forward.parquet")) == m["parquet_sha256"]
        refs = sorted(f for f in os.listdir(os.path.join(ck, name)) if f.startswith("refit_") and f.endswith(".json"))
        preds, rsha = [], True
        for f in refs:
            rj = jload(os.path.join(ck, name, f))
            p = os.path.join(ck, name, rj["pred_file"])
            rsha &= E.sha256_file(p) == rj["pred_sha256"]
            preds.append(np.load(p, allow_pickle=False))
        same_refits = bool(np.array_equal(np.concatenate(preds), wf["pred"].to_numpy()))
        infos_ok = cmp_json(m["infos"], meta[f"refits_{tgt}"], skip_keys=("secs",), tol=0.0)["diff"] == []
        ok = sha_ok and rsha and same_refits and infos_ok and len(refs) == len(m["infos"]) == 16
        ok_all &= ok
        out[name] = {"rows": len(wf), "refit_files": len(refs), "parquet_sha_ok": sha_ok, "refit_sha_ok": bool(rsha),
                     "refits_concatenate_to_walk_forward": same_refits, "infos_equal_meta_refits_except_secs": infos_ok,
                     "spec": {k: m["spec"].get(k) for k in ("window", "trees", "max_refits", "read_end", "runner",
                                                            "sklearn")}}
    mu, sig = U.wide(c, wfs["ret"], "pred"), U.wide(c, wfs["vol"], "pred")
    want = U.forecasts_frame(c, "M03", mu, sig ** 2 * 21, 21)
    cols = [x for x in want.columns if x in fc.columns]
    r = cmp_frames(want[cols].reset_index(drop=True), fc[cols].reset_index(drop=True), 0.0)
    out["forecasts_file_from_checkpoint"] = {k: r.get(k) for k in ("ok", "rows", "max_abs", "bit_identical_share", "bad",
                                                                  "why")} | {"columns": cols}
    rec("checkpoint holds exactly the predictions behind the forecasts file (frozen wide + forecasts_frame on the saved "
        "walk-forwards = the file, bit for bit); 16 refit files each; every sha256 matches its record; per-refit info "
        "= meta", ok_all and r["ok"] and r["bit_identical_share"] == 1.0, out)
    save("checkpoint_content")


# ------------------------------------------------------------------------------------------------ fixed vs reviewed

def step_equal_r0(a):
    d = a.dir or RDIR
    ok, det = compare_runs(d, R0)
    c0, c1 = jload(os.path.join(R0, "m03_computed.json")), jload(os.path.join(d, "m03_computed.json"))
    rec("fixed runner's 20-tree DEV rehearsal == the reviewed runner's (results/rehearsal_m03): every file and statistic "
        "within 1e-12", ok, short(det) | {"runner_sha256": [c1["run"]["runner_sha256"], c0["run"]["runner_sha256"]]})
    save("equal_r0", {"details": det})


# ------------------------------------------------------------------------------------------------ resume on DEV

def step_resume_dev(a):
    ref = a.dir or RDIR
    base = os.path.join(RDIR, "resume_test")
    os.makedirs(base, exist_ok=True)
    # (a) a run_m03 step after the forests raises; then the resume
    oa = fresh(os.path.join(base, "a_after_forests"))
    with Patch(U, "forecasts_frame", boom("forecasts_frame")):
        code, msg = run_main(dev_args(a, oa))
    st = H.checkpoint_status(os.path.join(oa, H.CKPT))
    rec("(a) a failure in run_m03 after the forests stops the run with both walk-forwards on disk (16 refits each), "
        "nothing else written", code == "exception" and len(st) == 2 and all(
            v["walk_forward_complete"] and v["refits_saved"] == 16 for v in st.values())
        and not os.path.exists(os.path.join(oa, "M03")) and not os.path.exists(os.path.join(oa, "m03_computed.json")),
        {"exit": code, "msg": msg[:200], "checkpoint": st})
    with FitCounter() as fc:
        code, msg = run_main(dev_args(a, oa, "--forests-from", os.path.join(oa, H.CKPT)))
    comp = jload(os.path.join(oa, "m03_computed.json"))
    rf = jload(os.path.join(oa, "M03", "meta.json"))["rf"]
    wfs = rf["checkpoint"]["walk_forwards"]
    ok, det = compare_runs(oa, ref)
    rec("(a) resume with --forests-from: no forest fitted, both walk-forwards read back whole, no error, every output "
        "equal to the uninterrupted rehearsal within 1e-12", code == 0 and fc.n == 0 and rf["constructed"] == 0 and
        rf["constructed_in_the_checkpointed_run_read_back"] == 96 and all(w["whole_walk_forward_read_back"] for w in
                                                                          wfs.values()) and not comp["errors"] and ok,
        {"exit": code, "forests_fitted_in_process": fc.n, "rf_constructed": rf["constructed"],
         "forests_behind_read_back": rf["constructed_in_the_checkpointed_run_read_back"],
         "sources": {k: w["source"] for k, w in wfs.items()}, "compare": short(det)})
    # (b) the report-only steps raise
    ob = fresh(os.path.join(base, "b_report_only"))
    calls = {"n": 0}
    real_sum = H.summarize_no_t05

    def sum_fail_first(*args, **kw):          # the first call is run_m03's own summary; stage 2's calls succeed
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected failure in the summary (test)")
        return real_sum(*args, **kw)

    with Patch(U, "r2_kill", boom("r2_kill")), Patch(H, "summarize_no_t05", sum_fail_first):
        code, msg = run_main(dev_args(a, ob))
    comp = jload(os.path.join(ob, "m03_computed.json"))
    r = jload(os.path.join(ob, "m03_holdout.json"))
    meta = jload(os.path.join(ob, "M03", "meta.json"))
    ok, det = compare_runs(ob, ref, skip_sections=("forests.oos_r2_return_forecast",), skip_meta=("kill",))
    rec("(b) r2_kill and the summary raising inside run_m03: recorded as report-only errors, every output written and "
        "equal to the rehearsal (the R^2 report aside), exit 1", code == 1 and sorted(e["id"] for e in comp["errors"])
        == ["run_m03 r2_kill (report only)", "run_m03 summary (summarize_no_t05) (report only)"] and
        "error" in meta["kill"] and ok and r["forests"]["oos_r2_return_forecast"]["oos_r2_vs_zero"] is None,
        {"exit": code, "stage1_errors": [e["id"] for e in comp["errors"]],
         "stage2_error_sections": [e["section"] for e in r["errors"]], "kill": meta["kill"], "compare": short(det)})
    # (c) a failure inside the vol walk-forward after 3 refits; then the resume
    oc = fresh(os.path.join(base, "c_in_vol_forest"))
    with Patch(U, "walk_forward", fail_in_vol_after(3)):
        code, msg = run_main(dev_args(a, oc))
    st = H.checkpoint_status(os.path.join(oc, H.CKPT))
    rec("(c) a failure in the vol walk-forward at refit 4: the ret walk-forward and 3 vol refits are on disk",
        code == "exception" and st.get("M03-ret", {}).get("walk_forward_complete") is True and
        st.get("M03-ret", {}).get("refits_saved") == 16 and st.get("M03-vol") == {"walk_forward_complete": False,
                                                                                  "refits_saved": 3},
        {"exit": code, "msg": msg[:200], "checkpoint": st})
    with FitCounter() as fc:
        code, msg = run_main(dev_args(a, oc, "--forests-from", os.path.join(oc, H.CKPT)))
    rf = jload(os.path.join(oc, "M03", "meta.json"))["rf"]
    wfs = rf["checkpoint"]["walk_forwards"]
    comp = jload(os.path.join(oc, "m03_computed.json"))
    ok, det = compare_runs(oc, ref)
    v = wfs.get("M03-vol", {})
    rec("(c) resume: ret read back whole, vol refits 1-3 read back and 4-16 fitted (39 forests), every output equal "
        "to the rehearsal within 1e-12", code == 0 and fc.n == 39 and rf["constructed"] == 39 and
        wfs["M03-ret"]["whole_walk_forward_read_back"] and v.get("refits_read_back") == [1, 2, 3] and
        v.get("refits_fitted") == list(range(4, 17)) and not comp["errors"] and ok,
        {"exit": code, "forests_fitted_in_process": fc.n, "vol": {k: v.get(k) for k in (
            "source", "refits_read_back", "refits_fitted", "rejected")}, "compare": short(det)})
    save("resume_dev")


def step_kill_dev(a):
    """A separate runner process (DEV, 20 trees) is killed with SIGKILL once the vol walk-forward has saved 3 refits;
    the resume reads back what was saved and fits the rest; every output equals the rehearsal."""
    ref = a.dir or RDIR
    ok_dir = fresh(os.path.join(RDIR, "kill_test"))
    os.makedirs(ok_dir)
    logp = os.path.join(ROOT, "logs", "M03_r1_check_kill_child.log")
    cmd = ["nice", "-n", "19", sys.executable, "-I", "-B", H.THIS_FILE, a.data_dir, a.pairs, a.fear_root, "--window",
           "DEV", "--trees", "20", "--out", ok_dir]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = time.time()
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=ROOT)
        marker = os.path.join(ok_dir, H.CKPT, "M03-vol", "refit_02.json")
        while not os.path.exists(marker) and p.poll() is None and time.time() - t0 < 600:
            time.sleep(0.05)
        alive = p.poll() is None
        os.kill(p.pid, signal.SIGKILL)
        rc = p.wait()
    t_kill = round(time.time() - t0, 1)
    st = H.checkpoint_status(os.path.join(ok_dir, H.CKPT))
    tmp_left = sorted(os.path.relpath(os.path.join(r, f), ok_dir) for r, _, fs in os.walk(ok_dir) for f in fs
                      if ".tmp" in f)
    nvol = st.get("M03-vol", {}).get("refits_saved", 0)
    rec("SIGKILL during the vol walk-forward: the ret walk-forward and at least 3 vol refits survive on disk",
        alive and rc == -signal.SIGKILL and st.get("M03-ret", {}).get("walk_forward_complete") is True and
        st.get("M03-vol", {}).get("walk_forward_complete") is False and nvol >= 3,
        {"killed_after_s": t_kill, "returncode": rc, "checkpoint": st, "temporary_files_left": tmp_left,
         "child_log": os.path.relpath(logp, ROOT)})
    with FitCounter() as fc:
        code, msg = run_main(dev_args(a, ok_dir, "--forests-from", os.path.join(ok_dir, H.CKPT)))
    rf = jload(os.path.join(ok_dir, "M03", "meta.json"))["rf"]
    v = rf["checkpoint"]["walk_forwards"]["M03-vol"]
    ok, det = compare_runs(ok_dir, ref)
    rec("resume after SIGKILL: only the missing vol refits are fitted, every output equal to the rehearsal within 1e-12",
        code == 0 and fc.n == 3 * (16 - nvol) and v["refits_read_back"] == list(range(1, nvol + 1)) and ok,
        {"exit": code, "forests_fitted": fc.n, "expected": 3 * (16 - nvol), "vol_source": v["source"],
         "rejected": v["rejected"], "compare": short(det)})
    save("kill_dev")


def step_corrupt_dev(a):
    """Parts that do not verify are not used: a copy of the rehearsal's checkpoint with (ret) a byte flipped in the
    walk-forward parquet and in refit 6's prediction file, (vol) the walk-forward commit record removed (as after a crash
    before it), refit 11's recorded input sha256 changed and refit 13's recorded trees changed. The resume must reject
    exactly those parts with their reasons, read back the rest, fit refits 6 (ret), 11 and 13 (vol) as frozen (9 forests)
    and give outputs equal to the rehearsal within 1e-12."""
    ref = a.dir or RDIR
    base = fresh(os.path.join(RDIR, "corrupt_test"))
    ck = os.path.join(base, "ck_copy")
    shutil.copytree(os.path.join(ref, H.CKPT), ck)

    def flip(p, at=-9):
        with open(p, "r+b") as fh:
            fh.seek(at, os.SEEK_END)
            b = fh.read(1)
            fh.seek(at, os.SEEK_END)
            fh.write(bytes([b[0] ^ 0x01]))

    def edit_json(p, fn):
        m = jload(p)
        fn(m)
        with open(p, "w") as fh:
            json.dump(m, fh)

    flip(os.path.join(ck, "M03-ret", "walk_forward.parquet"), -200)
    flip(os.path.join(ck, "M03-ret", "refit_05.npy"))
    os.remove(os.path.join(ck, "M03-vol", "walk_forward.json"))
    edit_json(os.path.join(ck, "M03-vol", "refit_10.json"), lambda m: m.update(input_sha256="0" * 64))
    edit_json(os.path.join(ck, "M03-vol", "refit_12.json"), lambda m: m["spec"].update(trees=500))
    out = os.path.join(base, "run")
    with FitCounter() as fc:
        code, msg = run_main(dev_args(a, out, "--forests-from", ck))
    rf = jload(os.path.join(out, "M03", "meta.json"))["rf"]
    wr, wv = rf["checkpoint"]["walk_forwards"]["M03-ret"], rf["checkpoint"]["walk_forwards"]["M03-vol"]
    ok, det = compare_runs(out, ref)
    why_r = [(x["part"], x["why"]) for x in wr["rejected"]]
    why_v = [(x["part"], x["why"]) for x in wv["rejected"]]
    want_r = [("walk-forward", ["parquet sha256 differs from its record"]),
              ("refit 6", ["prediction file sha256 differs from its record"])]
    want_v = [("refit 11", ["inputs differ (sha256 of the training, validation and prediction arrays)"]),
              ("refit 13", ["trees: checkpoint 500, this run 20"])]
    rec("parts that do not verify are rejected with their reasons and refitted as frozen (ret refit 6, vol refits 11 "
        "and 13: 9 forests); everything else read back; outputs equal to the rehearsal within 1e-12",
        code == 0 and fc.n == 9 and why_r == want_r and why_v == want_v and wr["refits_fitted"] == [6] and
        wv["refits_fitted"] == [11, 13] and len(wr["refits_read_back"]) == 15 and len(wv["refits_read_back"]) == 14 and ok,
        {"exit": code, "forests_fitted": fc.n, "ret": {"rejected": why_r, "fitted": wr["refits_fitted"]},
         "vol": {"rejected": why_v, "fitted": wv["refits_fitted"]}, "compare": short(det)})
    save("corrupt_dev")


def step_resume_forest(a):
    """The 500-tree, 2-refit DEV forest check (--dir) read back with --forests-from into a new folder."""
    src = a.dir or os.path.join(RDIR, "forest_check")
    out = fresh(os.path.join(RDIR, "forest_check_resumed"))
    with FitCounter() as fc:
        code, msg = run_main(dev_args(a, out, "--max-refits", "2", "--forests-from", os.path.join(src, H.CKPT),
                                      trees="500"))
    res = {}
    ok = code == 0 and fc.n == 0
    for f in ("targets.parquet", "forecasts.parquet"):
        r = cmp_frames(pd.read_parquet(os.path.join(out, "M03", f)), pd.read_parquet(os.path.join(src, "M03", f)), 0.0)
        res[f] = {k: r.get(k) for k in ("ok", "rows", "max_abs", "bit_identical_share", "bad")}
        ok &= r["ok"] and r["bit_identical_share"] == 1.0
    ma, mb = jload(os.path.join(out, "M03", "meta.json")), jload(os.path.join(src, "M03", "meta.json"))
    me = cmp_json({k: ma[k] for k in ("refits_ret", "refits_vol", "kill")},
                  {k: mb[k] for k in ("refits_ret", "refits_vol", "kill")}, skip_keys=("secs",), tol=0.0)
    ok &= not me["diff"] and ma["rf"]["constructed"] == 0 and ma["rf"]["constructed_in_the_checkpointed_run_read_back"] == 12
    rec("500-tree forest check (2 refits) read back: no forest fitted, targets and forecasts bit-identical, per-refit "
        "info and R^2 record equal", ok, {"exit": code, "forests_fitted": fc.n, "files": res, "meta_diff": me["diff"][:5],
                                          "rf_read_back": ma["rf"]["constructed_in_the_checkpointed_run_read_back"]})
    save("resume_forest")


# ------------------------------------------------------------------------------------------------ refusals (adapted)

def step_refusals(a):
    """The builder's refusal cases (engine price calls replaced by a tripwire) with this runner's file name, plus the
    --forests-from refusals on HOLDOUT and on DEV."""
    calls = []
    saved = {k: getattr(E, k) for k in ("load_panel", "build_panel", "read_price_files", "check_window")}

    def trip(name):
        def f(*args, **kw):
            calls.append({"fn": name, "args": [str(x) for x in args], "kw": {k: str(v) for k, v in kw.items()}})
            raise CK.Tripwire(name)
        return f

    base_dir = os.path.join(RDIR, "refusal_tests")
    os.makedirs(base_dir, exist_ok=True)
    common = [a.data_dir, a.pairs, a.fear_root, "--window", "HOLDOUT"]
    sha = E.sha256_file(H.THIS_FILE)
    dev_ck = os.path.join(RDIR, H.CKPT)

    def fake_holdout_ck(o):
        d = os.path.join(o, "ck", "M03-ret")
        os.makedirs(d)
        with open(os.path.join(d, "walk_forward.json"), "w") as fh:
            json.dump({"kind": "walk_forward", "spec": {"window": "HOLDOUT"}}, fh)

    def case(name, argv, expect, prepare=None):
        out = fresh(os.path.join(base_dir, "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)))
        os.makedirs(out)
        if prepare:
            prepare(out)
        argv = [x.replace("<OUT>", out) for x in argv]
        n0 = len(calls)
        try:
            H.main(argv + (["--out", out] if "--out" not in argv else []))
            msg = "returned without refusal"
        except SystemExit as ex:
            msg = f"SystemExit: {ex}"
        except CK.Tripwire as ex:
            msg = f"TRIPWIRE {ex}"
        rec(f"refusal: {name}", expect in msg, f"{msg[:400]}; engine price calls reached: {calls[n0:]}")
        return out

    for k in saved:
        setattr(E, k, trip(k))
    try:
        case("trees 20", common + ["--trees", "20"], "HOLDOUT uses the frozen 500 trees")
        case("max-refits", common + ["--max-refits", "2"], "--max-refits is a DEV test option")
        case("targets-from without rerun reason", common + ["--targets-from", CK.VAR_M03], "only the declared emergency re-run")
        case("targets-from a DEV variant even with a reason", common + ["--targets-from", CK.VAR_M03, "--rerun-reason", "t"],
             "only the declared emergency re-run")
        case("wrong expected sha256", common + ["--expect-sha256", "0" * 64], f"REFUSED: {H.RUNNER_REL} sha256")
        case("earlier outputs present", common, "an M03 HOLDOUT read already exists",
             prepare=lambda o: open(os.path.join(o, "m03_holdout.json"), "w").write("{}"))
        case("earlier lock present", common, "an M03 HOLDOUT read already exists",
             prepare=lambda o: open(os.path.join(o, H.LOCK), "w").write("{}"))
        case("earlier forest checkpoint present", common, "an M03 HOLDOUT read already exists",
             prepare=lambda o: os.makedirs(os.path.join(o, H.CKPT)))
        case("forests-from without rerun reason", common + ["--forests-from", dev_ck],
             "--forests-from on HOLDOUT is only the declared re-run")
        case("forests-from a DEV checkpoint even with a reason", common + ["--forests-from", dev_ck, "--rerun-reason", "t"],
             "--forests-from on HOLDOUT is only the declared re-run")
        case("forests-from an empty folder with a reason", common + ["--forests-from", "<OUT>/none", "--rerun-reason", "t"],
             "found 0 saved part(s)")
        case("forests-from with targets-from", common + ["--forests-from", dev_ck, "--targets-from", CK.VAR_M03,
                                                         "--rerun-reason", "t"], "exclude each other")
        case("DEV: forests-from under results/holdout", [a.data_dir, a.pairs, a.fear_root, "--window", "DEV",
                                                         "--forests-from", os.path.join(H.HO_DIR, H.CKPT)],
             "a DEV run never reads results/holdout")
        case("DEV: forests-from a checkpoint that says HOLDOUT", [a.data_dir, a.pairs, a.fear_root, "--window", "DEV",
                                                                 "--forests-from", "<OUT>/ck"],
             "reads back only DEV checkpoints", prepare=fake_holdout_ck)
        try:
            H.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--out", H.HO_DIR])
            msg = "returned"
        except SystemExit as ex:
            msg = str(ex)
        rec("refusal: DEV run into results/holdout", "REFUSED" in msg, msg)
        out = case("clean preflight reaches the guarded load only", common + ["--expect-sha256", sha], "TRIPWIRE load_panel")
        last = calls[-1] if calls else {}
        kw = last.get("kw", {})
        ok = last.get("fn") == "load_panel" and kw.get("end") == str(E.HO_END) and \
            kw.get("finalists_path") == H.FINALISTS and kw.get("log_path") == H.READ_LOG and \
            kw.get("purpose", "").startswith(H.READ_PREFIX) and H.RUNNER_REL in kw.get("purpose", "") and \
            os.path.exists(os.path.join(out, H.LOCK))
        rec("the real read would call engine.load_panel(end=HO_END, FINALISTS.json, holdout_reads.log, 'M03 HOLDOUT: ... "
            "code/ml_holdout_m03_r1.py ...') after creating the lock", ok, kw)
    finally:
        for k, v in saved.items():
            setattr(E, k, v)
    save("refusals", {"engine_price_calls": calls})


# ------------------------------------------------------------------------------------------------ pseudo-HOLDOUT resume

def step_pseudo_resume(a):
    """The HOLDOUT branch on the builder's pseudo-HOLDOUT window (2024-07-01..2025-06-30 inside DEV; engine window
    constants shifted in this process only; every price, calendar and VIX call guarded against a date past the real
    DEV_END; read logs in the test folder; 20 trees): A uninterrupted; B a failure after the forests, the refusals, the
    logged resume; F --forests-from a DEV checkpoint; G a failure in the vol walk-forward and its resume. The test folder
    is deleted at the end (HOLDOUT labels on DEV numbers); this record keeps what was verified."""
    real = {"DEV_END": E.DEV_END, "HO_START": E.HO_START, "HO_END": E.HO_END}
    assert real["DEV_END"] == pd.Timestamp("2025-06-30") and CK.PSEUDO["HO_END"] == real["DEV_END"]
    tmp = fresh(os.path.join(RDIR, "pseudo_resume_test_tmp"))
    os.makedirs(tmp)
    real_log_sha, real_log_lines = E.sha256_file(H.READ_LOG), sum(1 for _ in open(H.READ_LOG))
    sha = E.sha256_file(H.THIS_FILE)
    seen = []
    orig = {"load_panel": E.load_panel, "check_window": E.check_window, "load_vix": E.load_vix,
            "session_calendar": E.session_calendar}

    def guard(name, when):
        def f(*args, **kw):
            d = when(args, kw)
            seen.append({"fn": name, "date": str(pd.Timestamp(d).date())})
            if pd.Timestamp(d) > real["DEV_END"]:
                raise RuntimeError(f"{name} asked for {d} > the real DEV_END: stopped")
            return orig[name](*args, **kw)
        return f

    patched = {
        "load_panel": guard("load_panel", lambda a_, k: k.get("end", a_[1] if len(a_) > 1 else real["DEV_END"])),
        "check_window": guard("check_window", lambda a_, k: a_[0] if a_ else k["end"]),
        "load_vix": guard("load_vix", lambda a_, k: k.get("cutoff", a_[2] if len(a_) > 2 else real["DEV_END"])),
        "session_calendar": guard("session_calendar", lambda a_, k: k.get("end", a_[2] if len(a_) > 2 else E.HO_END)),
    }
    saved_h = {"READ_LOG": H.READ_LOG, "TREES": H.TREES}
    common = [a.data_dir, a.pairs, a.fear_root, "--window", "HOLDOUT", "--trees", "20", "--expect-sha256", sha]
    A, B, F, G = (os.path.join(tmp, x) for x in ("A_uninterrupted", "B_after_forests", "F_dev_checkpoint", "G_in_vol"))
    logs = {k: os.path.join(tmp, f"reads_{k}.log") for k in "ABFG"}
    r = {}

    def lines(k):
        if not os.path.exists(logs[k]):
            return []
        with open(logs[k]) as fh:
            return [json.loads(x) for x in fh if x.strip()]

    try:
        for k, v in CK.PSEUDO.items():
            setattr(E, k, v)
        for k, v in patched.items():
            setattr(E, k, v)
        H.TREES = 20
        H.READ_LOG = logs["A"]
        with FitCounter() as fc:
            r["A"] = run_main(common + ["--out", A]) + (fc.n,)
        H.READ_LOG = logs["B"]
        with Patch(U, "forecasts_frame", boom("forecasts_frame")), FitCounter() as fc:
            r["B1"] = run_main(common + ["--out", B]) + (fc.n,)
        r["B1_status"] = H.checkpoint_status(os.path.join(B, H.CKPT))
        n0 = len(seen)
        r["B2"] = run_main(common + ["--out", B]) + (len(seen) - n0,)
        n0 = len(seen)
        r["B3"] = run_main(common + ["--out", B, "--forests-from", os.path.join(B, H.CKPT)]) + (len(seen) - n0,)
        with FitCounter() as fc:
            r["B4"] = run_main(common + ["--out", B, "--forests-from", os.path.join(B, H.CKPT), "--rerun-reason",
                                         "pseudo-HOLDOUT test: resume after a failure after the forests"]) + (fc.n,)
        H.READ_LOG = logs["F"]
        n0 = len(seen)
        r["F"] = run_main(common + ["--out", F, "--forests-from", os.path.join(RDIR, H.CKPT), "--rerun-reason",
                                    "pseudo-HOLDOUT test: a DEV checkpoint must be refused"]) + (len(seen) - n0,)
        H.READ_LOG = logs["G"]
        with Patch(U, "walk_forward", fail_in_vol_after(3)), FitCounter() as fc:
            r["G1"] = run_main(common + ["--out", G]) + (fc.n,)
        r["G1_status"] = H.checkpoint_status(os.path.join(G, H.CKPT))
        with FitCounter() as fc:
            r["G2"] = run_main(common + ["--out", G, "--forests-from", os.path.join(G, H.CKPT), "--rerun-reason",
                                         "pseudo-HOLDOUT test: resume after a failure in the vol forest"]) + (fc.n,)
    finally:
        for k, v in real.items():
            setattr(E, k, v)
        for k, v in orig.items():
            setattr(E, k, v)
        H.READ_LOG, H.TREES = saved_h["READ_LOG"], saved_h["TREES"]
    max_seen = max(pd.Timestamp(s["date"]) for s in seen) if seen else None
    rec("pseudo-HOLDOUT: no price, calendar, guard or VIX call asked for a date past the real DEV_END; engine constants "
        "restored", bool(seen) and max_seen <= real["DEV_END"] and E.DEV_END == real["DEV_END"] and
        E.HO_END == real["HO_END"], f"{len(seen)} guarded calls; latest {max_seen.date() if max_seen is not None else None}")
    la, lb, lf, lg = lines("A"), lines("B"), lines("F"), lines("G")
    ca = jload(os.path.join(A, "m03_computed.json"))
    nref = len(jload(os.path.join(A, "M03-X7dd25-K1", "calendar.json"))["refits"])
    rec("A (uninterrupted, HOLDOUT branch): exit 0, one read record, %d refits x 3 leaves x 2 forests fitted" % nref,
        r["A"][0] == 0 and len(la) == 1 and r["A"][2] == 6 * nref and not ca["errors"],
        {"exit": r["A"][:2], "forests": r["A"][2], "read_records": len(la)})
    rec("B1: a failure after the forests stops the run; one read record; both walk-forwards on disk; no M03 outputs",
        r["B1"][0] == "exception" and len(lb) >= 1 and all(v["walk_forward_complete"] for v in r["B1_status"].values())
        and len(r["B1_status"]) == 2, {"exit": r["B1"][:2], "checkpoint": r["B1_status"]})
    rec("B2: a plain second read is refused before any price call (the checkpoint and lock count as an earlier read)",
        r["B2"][0] not in (0, None, "exception") and "an M03 HOLDOUT read already exists" in r["B2"][1] and
        "M03_forest_checkpoint" in r["B2"][1] and r["B2"][2] == 0, {"msg": r["B2"][1][:400], "guarded_calls": r["B2"][2]})
    rec("B3: --forests-from without --rerun-reason is refused before any price call",
        r["B3"][0] not in (0, None, "exception") and "--forests-from on HOLDOUT is only the declared re-run" in r["B3"][1]
        and r["B3"][2] == 0, {"msg": r["B3"][1][:400], "guarded_calls": r["B3"][2]})
    rb = lb[1] if len(lb) > 1 else {}
    lock_b = open(os.path.join(B, H.LOCK)).read().splitlines()
    okB, detB = compare_runs(B, A)
    rec("B4: the declared resume is logged as a RE-RUN that reads the forests back; no forest fitted; every output "
        "equal to the uninterrupted run A within 1e-12", r["B4"][0] == 0 and r["B4"][2] == 0 and len(lb) == 2 and
        "RE-RUN" in rb.get("purpose", "") and "forests read back from" in rb.get("purpose", "") and len(lock_b) == 2
        and okB, {"exit": r["B4"][:2], "forests": r["B4"][2], "rerun_purpose": rb.get("purpose"),
                  "lock_lines": len(lock_b), "compare": short(detB)})
    rec("F: --forests-from a DEV checkpoint (with a reason) is refused before any price call, nothing logged",
        r["F"][0] not in (0, None, "exception") and "--forests-from on HOLDOUT is only the declared re-run" in r["F"][1]
        and "window 'DEV'" in r["F"][1] and r["F"][2] == 0 and not lf,
        {"msg": r["F"][1][:400], "guarded_calls": r["F"][2], "read_records": len(lf)})
    g = r["G1_status"]
    rec("G1: a failure in the vol walk-forward at refit 4: ret walk-forward and 3 vol refits on disk",
        r["G1"][0] == "exception" and g.get("M03-ret", {}).get("walk_forward_complete") is True and
        g.get("M03-vol") == {"walk_forward_complete": False, "refits_saved": 3}, {"exit": r["G1"][:2], "checkpoint": g})
    okG, detG = compare_runs(G, A)
    gm = jload(os.path.join(G, "M03", "meta.json"))["rf"]["checkpoint"]["walk_forwards"]
    rg = lg[1] if len(lg) > 1 else {}
    rec("G2: the logged resume fits only the %d missing vol refits; every output equal to A within 1e-12" % (nref - 3),
        r["G2"][0] == 0 and r["G2"][2] == 3 * (nref - 3) and gm["M03-vol"]["refits_read_back"] == [1, 2, 3] and
        gm["M03-ret"]["whole_walk_forward_read_back"] and len(lg) == 2 and "RE-RUN" in rg.get("purpose", "") and okG,
        {"exit": r["G2"][:2], "forests": r["G2"][2], "vol_source": gm["M03-vol"]["source"], "compare": short(detG)})
    after_sha, after_lines = E.sha256_file(H.READ_LOG), sum(1 for _ in open(H.READ_LOG))
    rec("the real HOLDOUT read log is unchanged", after_sha == real_log_sha and after_lines == real_log_lines,
        f"{after_sha} ({after_lines} lines)")
    test_logs = {k: lines(k) for k in "ABFG"}
    shutil.rmtree(tmp)
    rec("pseudo-HOLDOUT test folder and its test read logs deleted", not os.path.exists(tmp), tmp)
    save("pseudo_resume", {"pseudo_window": {k: str(v.date()) for k, v in CK.PSEUDO.items()},
                           "read_records_TEST_LOGS_ONLY": test_logs, "compare_B_vs_A": detB, "compare_G_vs_A": detG})


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("pairs")
    ap.add_argument("fear_root")
    ap.add_argument("step", choices=["snapshot", "context", "forest", "downstream", "rehearsal", "timing", "isolation",
                                     "holdout_branch", "pseudo_holdout", "refusals", "verify_finding",
                                     "checkpoint_content", "equal_r0", "resume_dev", "kill_dev", "resume_forest",
                                     "pseudo_resume", "corrupt_dev"])
    ap.add_argument("--dir", default=None)
    ap.add_argument("--tag", default="before")
    a = ap.parse_args()
    if a.dir:
        a.dir = os.path.abspath(a.dir)
    if a.step == "snapshot":
        CK.snapshot(a.tag)
        return
    fn = {"context": CK.step_context, "forest": CK.step_forest, "downstream": CK.step_downstream,
          "rehearsal": CK.step_rehearsal, "timing": CK.step_timing, "isolation": CK.step_isolation,
          "holdout_branch": CK.step_holdout_branch, "pseudo_holdout": CK.step_pseudo_holdout,
          "refusals": step_refusals, "verify_finding": step_verify_finding, "checkpoint_content": step_checkpoint_content,
          "equal_r0": step_equal_r0, "resume_dev": step_resume_dev, "kill_dev": step_kill_dev,
          "resume_forest": step_resume_forest, "pseudo_resume": step_pseudo_resume,
          "corrupt_dev": step_corrupt_dev}[a.step]
    fn(a)


if __name__ == "__main__":
    main()
