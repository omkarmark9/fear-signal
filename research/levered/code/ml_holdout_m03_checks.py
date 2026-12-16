"""DEV-only checks of code/ml_holdout_m03.py (the one-time HOLDOUT runner of M03-X7dd25-K1). Nothing here loads a
date past engine.DEV_END: every context is built by ml_common.setup or ml_holdout_m03.setup_window(..., "DEV").

Usage (from W):  OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B code/ml_holdout_m03_checks.py \
                     DATA_DIR PAIRS_CSV FEAR_ROOT <step> [--dir DIR]
  snapshot   sha256 of every protected file (frozen code, DEV outputs, results/holdout); writes checks/snapshot_<tag>.json
  context    2a: setup_window(..., "DEV") == ml_common.setup, attribute by attribute; and the two copied functions
             (summarize_no_t05, run_policy_syn) == the frozen ones on DEV
  forest     2b: the --max-refits 2 forest run in --dir vs results/variants/M03 (forecasts, targets, per-refit info)
  downstream 2c: the --targets-from run in --dir vs the DEV numbers and daily files on record; next-close and
             actual-fund definitions of the adversary scripts reproduced beside the runner's
  rehearsal  2d: the end-to-end --trees 20 rehearsal in --dir: every file, section and label; statistics re-derived
             from the daily files
  timing     2e: minutes for the real read from logs/M03_500.log, the n_jobs-4 speed of the forest check and the
             HOLDOUT fit sizes (first refit exact from DEV data; later refits extrapolated)
  refusals   HOLDOUT refusals with every engine price call replaced by a tripwire
  isolation  an injected sensitivity failure is recorded and the rest is computed; --stats-only reproduces stage 2
  holdout_branch  stage 2's HOLDOUT branch on a throw-away copy of the rehearsal's stage-1 files
  pseudo_holdout  the runner's HOLDOUT branch end to end on a pseudo-HOLDOUT window inside DEV (engine window
             constants shifted in this process only; nothing past the real DEV_END is asked for; test read log)
Each step writes results/rehearsal_m03/checks/<step>.json and prints PASS/FAIL lines.
"""
from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import math
import os
import re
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
import ml_x7 as X
import ml_holdout_m03 as H

ROOT = H.ROOT
RDIR = H.REHEARSAL_DIR
CDIR = os.path.join(RDIR, "checks")
VAR_M03 = os.path.join(ROOT, "results", "variants", "M03")
DEV_M03 = os.path.join(ROOT, "results", "dev", "M03")
X7DIR = os.path.join(ROOT, "results", "dev", "exits_ml", "x7")
TOL = 1e-12
RESULTS = []


def rec(name, ok, detail):
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + ": " + (detail if isinstance(detail, str) else json.dumps(H._clean(detail))),
          flush=True)


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    a, b = float(a), float(b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return abs(a - b) <= tol


def save(step, extra=None):
    os.makedirs(CDIR, exist_ok=True)
    out = {"step": step, "utc": pd.Timestamp.now(tz="UTC").isoformat(), "results": RESULTS,
           "all_pass": all(r["pass"] for r in RESULTS)}
    if extra:
        out.update(extra)
    H.write_json(os.path.join(CDIR, f"{step}.json"), out)
    print(f"{step}: {sum(r['pass'] for r in RESULTS)}/{len(RESULTS)} pass -> {os.path.join(CDIR, step + '.json')}",
          flush=True)


# ------------------------------------------------------------------------------------------------ snapshot

PROTECTED = ["code/engine.py", "code/config.json", "code/ml_common.py", "code/ml_more.py", "code/ml_x7.py",
             "code/ml_paths.py", "docs/PREREG.md", "docs/FINALISTS.json", "docs/FROZEN.txt"]
PROTECTED_TREES = ["results/dev/M03", "results/variants/M03", "results/dev/exits_ml/x7", "results/holdout"]


def snapshot(tag):
    files = list(PROTECTED)
    for t in PROTECTED_TREES:
        for p in sorted(glob.glob(os.path.join(ROOT, t, "**", "*"), recursive=True)):
            if os.path.isfile(p):
                files.append(os.path.relpath(p, ROOT))
    snap = {f: E.sha256_file(os.path.join(ROOT, f)) for f in files}
    with open(H.READ_LOG) as fh:
        nlog = sum(1 for _ in fh)
    out = {"tag": tag, "utc": pd.Timestamp.now(tz="UTC").isoformat(), "n_files": len(snap), "files": snap,
           "read_log_sha256": E.sha256_file(H.READ_LOG), "read_log_lines": nlog}
    os.makedirs(CDIR, exist_ok=True)
    H.write_json(os.path.join(CDIR, f"snapshot_{tag}.json"), out)
    print(f"snapshot {tag}: {len(snap)} files; read log {out['read_log_sha256']} ({nlog} lines)")
    before = os.path.join(CDIR, "snapshot_before.json")
    if tag != "before" and os.path.exists(before):
        with open(before) as fh:
            b = json.load(fh)
        changed = sorted(f for f in set(b["files"]) | set(snap) if b["files"].get(f) != snap.get(f))
        rec("protected files unchanged since snapshot_before", not changed,
            f"{len(snap)} files compared; changed/added/removed: {changed}")
        rec("HOLDOUT read log unchanged", b["read_log_sha256"] == out["read_log_sha256"] and b["read_log_lines"] == nlog,
            f"sha256 {out['read_log_sha256']}, {nlog} lines (before: {b['read_log_sha256']}, {b['read_log_lines']})")
        save(f"snapshot_compare_{tag}")


# ------------------------------------------------------------------------------------------------ 2a

def _eq(a, b):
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
        return a.equals(b) and a.dtype == b.dtype
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=(a.dtype.kind == "f"))
    if isinstance(a, dict):
        return set(a) == set(b) and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def step_context(a):
    t0 = time.time()
    c1 = U.setup(a.data_dir, a.pairs, a.fear_root)
    c2 = H.setup_window(a.data_dir, a.pairs, a.fear_root, "DEV")
    rec("both contexts built on DEV only", c1.cal[-1] <= E.DEV_END and c2.cal[-1] <= E.DEV_END
        and c2.panel.info["guard"] == {"window": "DEV", "end": str(E.DEV_END.date())},
        f"last session {c1.cal[-1].date()} / {c2.cal[-1].date()}; guard {c2.panel.info['guard']}")
    attrs = sorted(vars(c1))
    extra = sorted(set(vars(c2)) - set(vars(c1)))
    rec("setup_window(DEV) has every attribute of ml_common.setup", set(attrs) <= set(vars(c2)),
        f"{len(attrs)} attributes; extra in setup_window: {extra}")
    detail, bad = {}, []
    for k in attrs:
        v1, v2 = getattr(c1, k), getattr(c2, k)
        if k == "panel":
            ok = all(_eq(getattr(v1, f), getattr(v2, f)) for f in ("cal", "O", "H", "L", "C", "CR", "V", "splits")) \
                and v1.info == v2.info
        else:
            ok = _eq(v1, v2)
        detail[k] = ok
        if not ok:
            bad.append(k)
    for k in ("names", "cal", "bl", "blp", "mem", "runs", "refits", "i_open", "last", "weekly", "monthly", "daily",
              "C", "O", "H", "L", "Vol", "r", "rv", "mkt", "vix", "regime", "fmap", "pairs", "panel", "vinfo"):
        rec(f"2a {k} identical", detail.get(k, False), f"{k}: " + ("equal (exact, NaN-aware)" if detail.get(k) else "DIFFERENT"))
    rec("2a every attribute identical", not bad, f"{len(attrs)} attributes compared; different: {bad}; "
        f"n {c2.n}, names {len(c2.names)}, runs {len(c2.runs)}, refits {len(c2.refits)} "
        f"({c2.cal[c2.refits[0]].date()}..{c2.cal[c2.refits[-1]].date()}), full blocks {int(c2.blp['full'].sum())}, "
        f"VIX {c2.vinfo.get('source')}")
    # the two copied functions equal the frozen ones on DEV (frozen DEV targets)
    T, D = X.load_targets(c1, "M03")
    cov = {t: r for t, r in c1.runs.items() if np.isfinite(T[:, c1.names.index(t)]).any()}
    rec("coverage step keeps every DEV run (as ml_x7 on DEV)", len(cov) == len(c1.runs), f"{len(cov)} of {len(c1.runs)}")
    b_u = U.run_policy(c1, T, D, 0.1)
    b_s = H.run_policy_syn(c1, T, D, 0.1, E.SYN_COST)
    x_u = U.run_policy(c1, T, D, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=c1.monthly)
    x_s = H.run_policy_syn(c1, T, D, 0.1, E.SYN_COST, breaker_dd=0.25, breaker_cad="K1", reentry=c1.monthly)
    rec("run_policy_syn(SYN_COST) == ml_common.run_policy (base and X7dd25-K1)", _eq(b_u, b_s) and _eq(x_u, x_s),
        f"rows {len(b_u)} / {len(x_u)}; exact frame equality")
    s_u = U.summarize(c1, "M03", b_u)            # DEV: computes T05 (allowed on DEV)
    s_n = H.summarize_no_t05(c2, "M03", b_u)
    t05 = {"excess_vs_T05_annual", "excess_vs_T05_t", "T05_annual_log_growth"}
    diff = sorted(k for k in set(s_u) | set(s_n) if k not in t05 and not _eq(s_u.get(k), s_n.get(k)))
    rec("summarize_no_t05 == ml_common.summarize minus its 3 T05 keys", not diff and set(s_u) - set(s_n) == t05,
        f"keys {len(s_u)} vs {len(s_n)}; missing in copy: {sorted(set(s_u) - set(s_n))}; different: {diff}")
    try:
        U.summarize(c2, "M03", b_u)
        guard = False
    except KeyError as ex:
        guard = "T05" in str(ex)
    rec("frozen summarize on a runner context fails instead of computing T05", guard, "KeyError 'T05' raised" if guard else "no error")
    save("context", {"seconds": round(time.time() - t0, 1)})


# ------------------------------------------------------------------------------------------------ 2b

def step_forest(a):
    d = a.dir
    mine_f = pd.read_parquet(os.path.join(d, "M03", "forecasts.parquet"))
    mine_t = pd.read_parquet(os.path.join(d, "M03", "targets.parquet"))
    ref_f = pd.read_parquet(os.path.join(VAR_M03, "forecasts.parquet"))
    ref_t = pd.read_parquet(os.path.join(VAR_M03, "targets.parquet"))
    with open(os.path.join(d, "M03", "meta.json")) as fh:
        mm = json.load(fh)
    with open(os.path.join(VAR_M03, "meta.json")) as fh:
        rm = json.load(fh)
    k = int(mm.get("max_refits") or 0)
    rec("forest check ran the frozen 500 trees, 2 refits, DEV", mm.get("trees") == 500 and k == 2 and mm.get("window") == "DEV",
        f"trees {mm.get('trees')}, max_refits {k}, n_jobs {mm.get('n_jobs')}, window {mm.get('window')}, "
        f"rf {mm.get('rf', {}).get('args_passed_by_run_m03_except_min_samples_leaf')}")
    hi = pd.Timestamp(mine_f["date"].max())
    lo = pd.Timestamp(mine_f["date"].min())
    r_f = ref_f[(ref_f["date"] >= lo) & (ref_f["date"] <= hi)]
    m = mine_f.merge(r_f, on=["date", "ticker"], how="outer", suffixes=("", "_ref"), indicator=True)
    both = m["_merge"] == "both"
    rec("forecast rows: same (date, ticker) keys over the 2 refits", bool(both.all()),
        f"{int(both.sum())} rows in both, {int((m['_merge'] == 'left_only').sum())} only mine, "
        f"{int((m['_merge'] == 'right_only').sum())} only on file; dates {lo.date()}..{hi.date()} "
        f"({mine_f['date'].nunique()} sessions)")
    dmu = float(np.nanmax(np.abs(m.loc[both, "mu_hat"] - m.loc[both, "mu_hat_ref"])))
    dvar = float(np.nanmax(np.abs(m.loc[both, "var_hat"] - m.loc[both, "var_hat_ref"])))
    nexact = int((m.loc[both, "mu_hat"] == m.loc[both, "mu_hat_ref"]).sum())
    rec("return forest predictions reproduce (max |diff| < 1e-9)", dmu < 1e-9,
        f"max |mu_hat diff| {dmu:.3e} over {int(both.sum())} rows ({nexact} bit-identical); "
        f"max |mu_hat| {float(np.abs(m.loc[both, 'mu_hat_ref']).max()):.4f}")
    rec("volatility forest predictions reproduce (max |diff| < 1e-9)", dvar < 1e-9,
        f"max |var_hat diff| {dvar:.3e}; bit-identical rows "
        f"{int((m.loc[both, 'var_hat'] == m.loc[both, 'var_hat_ref']).sum())}")
    r_t = ref_t[(ref_t["date"] >= lo) & (ref_t["date"] <= hi)]
    mt = mine_t.merge(r_t, on=["date", "ticker"], how="outer", suffixes=("", "_ref"), indicator=True)
    bt = mt["_merge"] == "both"
    dt = {c: float(np.nanmax(np.abs(mt.loc[bt, c] - mt.loc[bt, c + "_ref"]))) for c in ("target", "m_hat", "v_hat")}
    dec = bool((mt.loc[bt, "decision"] == mt.loc[bt, "decision_ref"]).all())
    rec("targets (Kelly exposures) reproduce over the 2 refits", bool(bt.all()) and max(dt.values()) < 1e-9 and dec,
        f"{int(bt.sum())} rows in both, {int((~bt).sum())} unmatched; max |diff| {dt}; decision flags equal {dec}; "
        f"windows {sorted(mine_t['window'].unique())}")
    rows = []
    ok = True
    for tgt in ("ret", "vol"):
        for i in range(k):
            a1, b1 = mm[f"refits_{tgt}"][i], rm[f"refits_{tgt}"][i]
            same = all(a1[q] == b1[q] for q in ("refit_close", "leaf", "n_fit", "n_val", "n_pred", "span")) \
                and abs(a1["val_mse"] - b1["val_mse"]) < 1e-12 and abs(a1["val_mse_zero"] - b1["val_mse_zero"]) < 1e-15
            ok &= same
            rows.append({"forest": tgt, "refit": i + 1, "date": a1["refit_date"], "leaf": [a1["leaf"], b1["leaf"]],
                         "val_mse": [a1["val_mse"], b1["val_mse"]], "n_fit": [a1["n_fit"], b1["n_fit"]],
                         "n_val": [a1["n_val"], b1["n_val"]], "secs_mine_njobs%d" % mm.get("n_jobs", 0): a1["secs"],
                         "secs_on_file_njobs2": b1["secs"]})
    rec("per-refit info reproduces (leaf, val MSE, n_fit, n_val, n_pred, span)", ok, rows)
    sp = [r["secs_on_file_njobs2"] / r["secs_mine_njobs%d" % mm.get("n_jobs", 0)] for r in rows]
    save("forest", {"refit_rows": rows, "speed_ratio_on_file_over_mine": sp,
                    "max_abs_diff": {"mu_hat": dmu, "var_hat": dvar, **dt}})


# ------------------------------------------------------------------------------------------------ 2c

def step_downstream(a):
    d = a.dir
    with open(os.path.join(d, "m03_holdout.json")) as fh:
        r = json.load(fh)
    rec("runner statistics written without section errors", not r["errors"], f"errors {[e['section'] for e in r['errors']]}")
    rec("everything labelled REHEARSAL", r["window"] == "DEV" and "REHEARSAL" in r["label"] and "REHEARSAL" in r["mode"],
        f"mode {r['mode']!r}; label {r['label']!r}")
    with open(os.path.join(DEV_M03, "summary.json")) as fh:
        dev = json.load(fh)
    sm = dev["summary"]
    b = r["base_M03"]
    t05 = {"excess_vs_T05_annual", "excess_vs_T05_t", "T05_annual_log_growth"}
    keys = [k for k in sm if k not in t05]
    bad = [k for k in keys if not _eq_json(sm[k], b.get(k))]
    rec("2c M03 base: every key of results/dev/M03/summary.json reproduced (minus T05)", not bad,
        f"{len(keys)} keys; different {bad}; excess {b['excess_annual']:.6f} vs {sm['excess_annual']:.6f} on file, "
        f"block t {b['excess_t']:.4f} vs {sm['excess_t']:.4f}")
    x7 = pd.read_csv(os.path.join(X7DIR, "summary_x7.csv")).set_index("id")
    f = r["finalist_M03-X7dd25-K1"]
    row = x7.loc["M03-X7dd25-K1"]
    pairs = {"excess_vs_stock_annual": (f["excess_annual"], row["excess_vs_stock_annual"]),
             "excess_vs_stock_t": (f["excess_t"], row["excess_vs_stock_t"]), "ir_vs_stock": (f["ir"], row["ir_vs_stock"]),
             "calm": (f["excess_annual_calm"], row["calm_excess_vs_stock"]),
             "volatile": (f["excess_annual_volatile"], row["volatile_excess_vs_stock"]),
             "max_drawdown_median_run": (f["max_drawdown_median_run"], row["max_drawdown_median_run"]),
             "max_drawdown_worst_run": (f["max_drawdown_worst_run"], row["max_drawdown_worst_run"]),
             "turnover_per_year": (f["turnover_per_year"], row["turnover_per_year"]),
             "cost_drag_per_year": (f["cost_drag_per_year"], row["cost_drag_per_year"]),
             "x7_minus_base_annual": (r["exit_X7_minus_base"]["annual"], row["x7_minus_base_annual"]),
             "x7_minus_base_t": (r["exit_X7_minus_base"]["t"], row["x7_minus_base_t"]),
             "base_excess_vs_stock_annual": (b["excess_annual"], row["base_excess_vs_stock_annual"]),
             "annual_log_growth": (f["annual_log_growth"], row["annual_log_growth"])}
    bad = {k: v for k, v in pairs.items() if not close(v[0], v[1], 1e-12)}
    rec("2c M03-X7dd25-K1 reproduces summary_x7.csv", not bad,
        {k: [round(v[0], 6), round(float(v[1]), 6)] for k, v in pairs.items()} | {"different": list(bad)})
    with open(H.FINALISTS) as fh:
        fin = json.load(fh)
    pf = fin["path_finalists"][0]
    bs = f["block_series"]["D"]
    pairs = {"excess": (f["excess_annual"], pf["excess"]), "t": (f["excess_t"], pf["t"]), "ir": (f["ir"], pf["ir"]),
             "calm": (f["excess_annual_calm"], pf["calm"]), "vol": (f["excess_annual_volatile"], pf["vol"]),
             "sr_block (per-block Sharpe of the excess D)": (f["sr_block_excess"], pf["sr_block"]),
             "dev_p_one_sided": (f["excess_p_one_sided"], pf["dev_p_one_sided"]), "blocks": (f["blocks"], pf["blocks"])}
    bad = {k: v for k, v in pairs.items() if not close(v[0], v[1], 1e-12)}
    dmax = float(np.max(np.abs(np.array(bs) - np.array(pf["dev_block_D"])))) if len(bs) == len(pf["dev_block_D"]) else None
    rec("2c calendar as planned (open 2024-03-06, first session 2024-03-07, 15 full blocks)",
        r["calendar"]["calendar_check"]["match"], r["calendar"]["calendar_check"])
    rec("2c finalist reproduces docs/FINALISTS.json (excess, t, IR, calm/vol, Sharpe, p, 15 block D)",
        not bad and dmax is not None and dmax < 1e-12, {k: [v[0], v[1]] for k, v in pairs.items()} | {"max_abs_block_D_diff": dmax})
    for cad in ("K2", "K3"):
        s = r["sensitivities"][f"cadence_{cad}"]
        rw = x7.loc[f"M03-X7dd25-{cad}"]
        pr = {"excess": (s["main"]["excess_annual"], rw["excess_vs_stock_annual"]), "t": (s["main"]["excess_t"], rw["excess_vs_stock_t"]),
              "x7_minus_base": (s["exit"]["annual"], rw["x7_minus_base_annual"]), "x7_minus_base_t": (s["exit"]["t"], rw["x7_minus_base_t"]),
              "share_sessions_out": (s["main"]["share_sessions_out"], rw["share_sessions_out"])}
        bad = {k: v for k, v in pr.items() if not close(v[0], v[1], 1e-12)}
        rec(f"2c cadence {cad} reproduces summary_x7.csv", not bad, {k: [round(v[0], 6), round(float(v[1]), 6)] for k, v in pr.items()})
    # daily files bit for bit
    for mine, ref in (("M03/daily_returns.parquet", os.path.join(DEV_M03, "daily_returns.parquet")),
                      ("M03-X7dd25-K1/daily_returns.parquet", os.path.join(X7DIR, "M03-X7dd25-K1", "daily_returns.parquet")),
                      ("M03-X7dd25-K1/sens/X7dd25-K2.parquet", os.path.join(X7DIR, "M03-X7dd25-K2", "daily_returns.parquet")),
                      ("M03-X7dd25-K1/sens/X7dd25-K3.parquet", os.path.join(X7DIR, "M03-X7dd25-K3", "daily_returns.parquet"))):
        A, B = pd.read_parquet(os.path.join(d, mine)), pd.read_parquet(ref)
        ok = _eq(A.reset_index(drop=True), B.reset_index(drop=True))
        if not ok and set(A.columns) == set(B.columns) and len(A) == len(B):
            A2 = A.sort_values(["ticker", "run", "i"]).reset_index(drop=True)
            B2 = B.sort_values(["ticker", "run", "i"]).reset_index(drop=True)[list(A.columns)]
            ok = _eq(A2, B2)
        rec(f"2c daily file {mine} == {os.path.relpath(ref, ROOT)}", ok, f"{len(A)} rows vs {len(B)}")
    # one stock (PREREG 13) vs FINALISTS.json
    o = r["one_stock"]
    for u in H.NAMED:
        p, cd = o["per_name"][u], fin["one_stock"]["candidates"][u]
        dmax = float(np.max(np.abs(np.array(p["block_series"]["D"]) - np.array(cd["block_D"]))))
        ok = close(p["excess_vs_stock_annual"], cd["excess_annual"]) and close(p["excess_t"], cd["t"]) and \
            close(p["ir"], cd["ir"]) and p["blocks"] == cd["blocks"] and dmax < 1e-12
        rec(f"2c one-stock {u} reproduces FINALISTS.json", ok,
            f"excess {p['excess_vs_stock_annual']:.6f} vs {cd['excess_annual']:.6f}, t {p['excess_t']:.4f} vs {cd['t']:.4f}, "
            f"blocks {p['blocks']}, max block diff {dmax:.1e}; synthetic share of fund-held sessions "
            f"{p['share_fund_held_sessions_synthetic']}")
    rec("2c one-stock pick and confirmation fields", o["pick"] == fin["one_stock"]["pick"] == "MU" and
        o["confirmation"]["confirmed"] is True, o["confirmation"])
    # R^2 report-only vs the DEV kill record
    q = r["forests"]["oos_r2_return_forecast"]
    kd = dev["kill"]
    rec("2c pooled OOS R^2 of the return forecast reproduces the DEV kill record",
        close(q["oos_r2_vs_zero"], kd["oos_r2_vs_zero"]) and q["n"] == kd["n"] and _eq_json(q["boot90"], kd["boot90"]),
        f"{q['oos_r2_vs_zero']} vs {kd['oos_r2_vs_zero']} (n {q['n']} vs {kd['n']}; 90% {q['boot90']} vs {kd['boot90']})")
    bc = r["benchmark_consistency"]
    rec("2c benchmarks on the same runs reproduce results/benchmarks_dev.json (M pool)", bc["all_match"], bc["items"])
    rec("2c Holm family of 4 ran (REHEARSAL: DEV M03 p beside T10 HOLDOUT p)", len(r["holm"]["family"]) == 4,
        [{k: h[k] for k in ("id", "p_used", "holm_4", "bh_4", "bonferroni_4", "allK_292xp_amendment1", "label")}
         for h in r["holm"]["family"]])
    # next close: the adversary's definition (adversarial/adv_nextclose.py) reproduced from the same frozen targets
    c = U.setup(a.data_dir, a.pairs, a.fear_root)
    T, D = X.load_targets(c, "M03")
    st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
    T1 = np.full_like(T, np.nan); T1[1:] = T[:-1]
    D1 = np.zeros_like(D); D1[1:] = D[:-1]
    M1 = np.zeros_like(c.monthly); M1[1:] = c.monthly[:-1]
    bA = U.run_policy(c, T1, D1, 0.1)
    xA = U.run_policy(c, T1, D1, 0.1, breaker_dd=0.25, breaker_cad="K1", reentry=M1)
    sA = {nm: E.path_summary(dd, st, c.blp, c.regime) for nm, dd in (("base", bA), ("x7", xA))}
    exA = E.path_summary(xA, bA, c.blp, c.regime)["excess_annual"]
    with open(os.path.join(ROOT, "adversarial", "adv_nextclose.json")) as fh:
        adv = json.load(fh)
    got = {"next_close_base": [round(sA["base"]["excess_annual"], 4), round(sA["base"]["excess_t"], 3)],
           "next_close_x7dd25K1": [round(sA["x7"]["excess_annual"], 4), round(sA["x7"]["excess_t"], 3)],
           "next_close_x7_minus_base": round(exA, 4)}
    want = {"next_close_base": [adv["next_close_base"]["excess"], adv["next_close_base"]["t"]],
            "next_close_x7dd25K1": [adv["next_close_x7dd25K1"]["excess"], adv["next_close_x7dd25K1"]["t"]],
            "next_close_x7_minus_base": adv["next_close_x7_minus_base"]}
    nc = r["sensitivities"]["next_close"]
    rec("2c next close, adversary's definition (shift only) reproduces adversarial/adv_nextclose.json", got == want,
        {"reproduced": got, "on_file": want,
         "runner_definition_beside_it (opening also one close later)": {
             "x7": [nc["main"]["excess_annual"], nc["main"]["excess_t"]], "base": [nc["base_main"]["excess_annual"],
                                                                              nc["base_main"]["excess_t"]],
             "x7_minus_base": nc["exit"]["annual"]}})
    # next close, runner's definition: structural checks on its paths
    ncx = pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "sens", "nextclose_X7dd25-K1.parquet"))
    asr = pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "daily_returns.parquet"))
    k1 = set(zip(ncx["ticker"], ncx["run"], ncx["i"]))
    k2 = set(zip(asr["ticker"], asr["run"], asr["i"]))
    first = asr.groupby(["ticker", "run"])["i"].min().reset_index()
    fr = ncx.merge(first, on=["ticker", "run", "i"])
    rec("2c next-close paths cover the same (name, run, session) rows; each run's first session is in cash",
        k1 == k2 and bool((fr["lr"] == 0).all()) and bool((fr["cost"] == 0).all()) and len(fr) == len(first),
        f"{len(ncx)} rows vs {len(asr)}; first-session rows {len(fr)} with lr 0 and cost 0")
    # actual-fund availability: the adversary's definition (adv_m03b.py) through the runner's cell_stats
    S = _ctx_from(d)
    avail = set()
    for t in c.runs:
        f_ = c.fmap.get(t)
        vm = E.fund_valid_mask(c.panel, c.pairs, f_) if f_ else np.zeros(c.n, bool)
        for _, rr in c.blp[c.blp["full"]].iterrows():
            if vm[int(rr["s"])]:
                avail.add((int(rr["block"]), t))
    x7d = pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "daily_returns.parquet"))
    based = pd.read_parquet(os.path.join(d, "M03", "daily_returns.parquet"))
    cs = H.cell_stats(S, x7d, S._bench["stock"], avail)
    cb = H.cell_stats(S, based, S._bench["stock"], avail)
    with open(os.path.join(ROOT, "adversarial", "adv_m03b.json")) as fh:
        am = json.load(fh)
    ok = close(cs["excess_annual"], am["x7_actual_fund_available"]["excess_annual"]) and \
        close(cs["t"], am["x7_actual_fund_available"]["t"]) and close(cb["excess_annual"], am["base_actual_fund_available"]["excess_annual"]) \
        and len(avail) == am["n_name_blocks_avail"]
    pit, act = r["sensitivities"]["point_in_time_fund_universe"], r["sensitivities"]["actual_fund_only"]
    rec("2c actual-fund availability, adversary's definition, reproduces adversarial/adv_m03b.json via cell_stats", ok,
        {"x7": [cs["excess_annual"], cs["t"]], "on_file": [am["x7_actual_fund_available"]["excess_annual"],
                                                          am["x7_actual_fund_available"]["t"]],
         "base": [cb["excess_annual"], am["base_actual_fund_available"]["excess_annual"]],
         "cells": [len(avail), am["n_name_blocks_avail"]],
         "runner_actual_only (every session of the block actual)": [act["main"]["excess_annual"], act["main"]["t"],
                                                                    act["cells_kept_of_run_name_blocks"]],
         "runner_point_in_time": [pit["main"]["excess_annual"], pit["main"]["t"], pit["cells_kept_of_run_name_blocks"]]})
    allc = r["sensitivities"]["self_check_all_cells_equals_path_summary"]["excess_annual"]
    rec("2c cell_stats on all cells == path_summary", close(allc[0], allc[1]), allc)
    save("downstream")


def _eq_json(a, b, tol=1e-12):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_eq_json(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq_json(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return close(a, b, tol)
    if a is None and isinstance(b, float) and math.isnan(b):
        return True
    if b is None and isinstance(a, float) and math.isnan(a):
        return True
    return a == b


def _ctx_from(d):
    with open(os.path.join(d, "M03-X7dd25-K1", "calendar.json")) as fh:
        cal = json.load(fh)
    blp = pd.DataFrame(cal["blp"])
    blp["start"] = pd.to_datetime(blp["start"])
    blp["end"] = pd.to_datetime(blp["end"])
    S = U.Ctx()
    S.blp = blp
    S.regime = pd.Series({int(k): v for k, v in cal["regime"].items()})
    S._bench = {"stock": pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "bench", "hold_stock.parquet")),
                "fund": pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "bench", "hold_fund.parquet"))}
    return S


# ------------------------------------------------------------------------------------------------ 2d

def step_rehearsal(a):
    d = a.dir
    need = ["M03/targets.parquet", "M03/forecasts.parquet", "M03/meta.json", "M03/daily_returns.parquet",
            "M03-X7dd25-K1/daily_returns.parquet", "M03-X7dd25-K1/calendar.json", "M03-X7dd25-K1/cells.parquet",
            "M03-X7dd25-K1/sens/X7dd25-K2.parquet", "M03-X7dd25-K1/sens/X7dd25-K3.parquet",
            "M03-X7dd25-K1/sens/nextclose_X7dd25-K1.parquet", "M03-X7dd25-K1/sens/nextclose_M03.parquet",
            "M03-X7dd25-K1/sens/syncost_X7dd25-K1.parquet", "M03-X7dd25-K1/sens/syncost_M03.parquet",
            "M03-X7dd25-K1/bench/hold_stock.parquet", "M03-X7dd25-K1/bench/hold_fund.parquet",
            "M03-X7dd25-K1/bench/cash.parquet", "m03_computed.json", "m03_holdout.json", "m03_holdout_summary.txt",
            "m03_holm_family.csv"]
    miss = [p for p in need if not os.path.exists(os.path.join(d, p))]
    rec("2d every output file written", not miss, f"{len(need) - len(miss)}/{len(need)} present; missing {miss}")
    with open(os.path.join(d, "m03_holdout.json")) as fh:
        r = json.load(fh)
    with open(os.path.join(d, "m03_computed.json")) as fh:
        comp = json.load(fh)
    with open(os.path.join(d, "M03", "meta.json")) as fh:
        meta = json.load(fh)
    rec("2d no section error; REHEARSAL labels", not r["errors"] and "REHEARSAL" in r["label"] and
        "REHEARSAL" in comp["mode"] and r["window"] == "DEV", f"errors {r['errors']}; label {r['label']!r}; mode {comp['mode']!r}")
    rec("2d rehearsal ran the forests (20 trees, 16 + 16 refits, n_jobs 4, leaf chosen in {50, 200, 1000})",
        meta["trees"] == 20 and len(meta["refits_ret"]) == 16 and len(meta["refits_vol"]) == 16 and
        all(x["leaf"] in (50, 200, 1000) for x in meta["refits_ret"] + meta["refits_vol"]),
        f"trees {meta['trees']}, refits {len(meta['refits_ret'])}+{len(meta['refits_vol'])}, n_jobs {meta['n_jobs']}, "
        f"forest seconds {meta['rf'].get('seconds')}, leaves ret {[x['leaf'] for x in meta['refits_ret']]}, "
        f"vol {[x['leaf'] for x in meta['refits_vol']]}; RF args {meta['rf'].get('args_passed_by_run_m03_except_min_samples_leaf')}")
    ids = [x["id"] for x in comp["computed"]]
    allowed = {"M03 forests", "M03", "M03-X7dd25-K1", "M03-X7dd25-K2", "M03-X7dd25-K3", "M03-X7dd25-KM",
               "M03-X7dd25-K1 next close", "M03 next close", "M03-X7dd25-K1 synthetic cost 12.2%/-8.1%",
               "M03 synthetic cost 12.2%/-8.1%", "M03-X7dd25-K1 point-in-time fund universe",
               "M03-X7dd25-K1 actual-fund-only", "benchmarks"}
    rec("2d machine-readable list of what was computed = the allowed set (no dd15, no placebo, no T05)",
        set(ids) == allowed and not any("dd15" in i or "placebo" in i.lower() for i in ids), ids)
    sv = r["sensitivities"]
    rec("2d sensitivity sections present (K2, K3, KM 'not defined', next close, syn cost, PIT, actual-only)",
        all(k in sv for k in ("cadence_K2", "cadence_K3", "next_close", "synthetic_cost_12.2_-8.1",
                              "point_in_time_fund_universe", "actual_fund_only")) and "not defined" in sv["cadence_KM"],
        {k: (v["main"].get("excess_annual") if isinstance(v, dict) and "main" in v else v) for k, v in sv.items()})
    fam = r["holm"]["family"]
    rec("2d Holm family of 4 with BH, Bonferroni, HLZ, 292 x p and labels", len(fam) == 4 and all(
        all(k in h for k in ("holm_4", "bh_4", "bonferroni_4", "hlz_t_ge_3", "allK_292xp_amendment1", "label", "bar_p_t2"))
        for h in fam), [{k: h[k] for k in ("id", "p_used", "holm_4", "label")} for h in fam])
    t10 = H.read_t10_hypotheses()
    rec("2d T10 entries use holdout_results.json p-values", close(fam[2]["p_used"], t10["main"]["p"]) and
        close(fam[3]["p_used"], t10["exit"]["p"]), [fam[2]["p_used"], fam[3]["p_used"]])
    # re-derive the main statistics from the daily files alone
    S = _ctx_from(d)
    x7d = pd.read_parquet(os.path.join(d, "M03-X7dd25-K1", "daily_returns.parquet"))
    based = pd.read_parquet(os.path.join(d, "M03", "daily_returns.parquet"))
    s1 = E.path_summary(x7d, S._bench["stock"], S.blp, S.regime)
    s2 = E.path_summary(based, S._bench["stock"], S.blp, S.regime)
    s3 = E.path_summary(x7d, based, S.blp, S.regime)
    f, b, ex = r["finalist_M03-X7dd25-K1"], r["base_M03"], r["exit_X7_minus_base"]
    ok = close(s1["excess_annual"], f["excess_annual"]) and close(s1["excess_t"], f["excess_t"]) and \
        close(s2["excess_annual"], b["excess_annual"]) and close(s3["excess_annual"], ex["annual"]) and close(s3["excess_t"], ex["t"])
    rec("2d main and exit statistics re-derived from the daily parquet files", ok,
        {"finalist": [s1["excess_annual"], s1["excess_t"]], "base": [s2["excess_annual"], s2["excess_t"]],
         "x7_minus_base": [s3["excess_annual"], s3["excess_t"]]})
    with open(os.path.join(d, "m03_holdout_summary.txt")) as fh:
        txt = fh.read()
    rec("2d text summary written and labelled REHEARSAL", txt.startswith("REHEARSAL"), txt[:400])
    save("rehearsal")


# ------------------------------------------------------------------------------------------------ 2e

def step_timing(a):
    pat = re.compile(r"^(\d\d):(\d\d):(\d\d) M03-(ret|vol) refit (\d+)/(\d+) (\{.*\})$")
    rows = []
    with open(os.path.join(ROOT, "logs", "M03_500.log")) as fh:
        for line in fh:
            m = pat.match(line.strip())
            if m:
                info = ast.literal_eval(m.group(7))          # the dict U.log printed for each refit
                rows.append({"forest": m.group(4), "k": int(m.group(5)), "n_fit": info["n_fit"], "n_val": info["n_val"],
                             "n_pred": info["n_pred"], "secs": info["secs"]})
    df = pd.DataFrame(rows)
    fit = {}
    for tgt, g in df.groupby("forest"):
        bb, aa = np.polyfit(np.log(g["n_fit"]), np.log(g["secs"]), 1)
        fit[tgt] = {"a": float(math.exp(aa)), "b": float(bb), "refits": len(g), "secs_total": float(g["secs"].sum()),
                    "n_fit_range": [int(g["n_fit"].min()), int(g["n_fit"].max())]}
    # n_jobs 4 vs n_jobs 2: the forest check (same 2 first refits, same machine)
    sp = None
    p = os.path.join(CDIR, "forest.json")
    if os.path.exists(p):
        with open(p) as fh:
            sp = json.load(fh).get("speed_ratio_on_file_over_mine")
    speed = float(np.mean(sp)) if sp else 1.0
    # HOLDOUT fit sizes: the first refit (close 2025-06-30) exactly from DEV data; later refits add 21 sessions each
    c = U.setup(a.data_dir, a.pairs, a.fear_root)
    import ml_more as ML  # noqa: F401  (feature code is not re-run here: count rows with finite features and label)
    with np.errstate(divide="ignore", invalid="ignore"):
        pk = np.log(c.H / c.L) ** 2 / (4 * math.log(2))
    feats = {f"ret{d}": ML.lagret(c.C, d) for d in (5, 21, 63, 126, 252)}
    for dd in (5, 21, 63):
        feats[f"pvol{dd}"] = np.sqrt(pd.DataFrame(pk).rolling(dd, min_periods=dd).mean().to_numpy(float))
    sma200 = pd.DataFrame(c.C).rolling(200, min_periods=200).mean().to_numpy(float)
    hi252 = pd.DataFrame(c.C).rolling(252, min_periods=252).max().to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["dist_sma200"] = np.log(c.C / sma200)
        feats["dd252"] = c.C / hi252 - 1.0
    ok = np.ones(c.C.shape, bool)
    for v in feats.values():
        ok &= np.isfinite(v)
    y = U.fwd_logret(c, 21)
    lab = ok & np.isfinite(y)
    per_sess = ok.sum(1)
    r0 = c.n - 1                                     # 2025-06-30: the first HOLDOUT refit close (last DEV close)
    I = np.arange(c.n)
    tr = (I + 21 <= r0 - 5)
    sess = np.flatnonzero(tr & lab.any(1))
    v0 = sess[-126]
    n_fit0 = int(lab[(I + 21 <= v0 - 5)].sum())
    n_val0 = int(lab[tr & (I >= v0)].sum())
    last_year = per_sess[-252:]
    slope = float(np.polyfit(np.arange(252), last_year, 1)[0])
    rows_now = float(per_sess[-21:].mean())
    sizes = []
    for k in range(17):
        sizes.append(n_fit0 + sum(21 * (rows_now + slope * 21 * (j + 0.5)) for j in range(k)))
    est = {}
    for tgt in ("ret", "vol"):
        sec2 = [fit[tgt]["a"] * n ** fit[tgt]["b"] for n in sizes]
        est[tgt] = {"secs_njobs2": float(sum(sec2)), "secs_njobs4": float(sum(sec2) / speed)}
    other = 240.0                                   # setup, long frames, paths, sensitivities, statistics (rehearsal)
    pr = os.path.join(RDIR, "m03_computed.json")
    if os.path.exists(pr):
        with open(pr) as fh:
            cr = json.load(fh)
        with open(os.path.join(RDIR, "M03", "meta.json")) as fh:
            rm = json.load(fh)
        other = float(cr["run"].get("stage1_seconds", other)) - float(rm["rf"].get("seconds", 0.0)) + 60.0
    total4 = est["ret"]["secs_njobs4"] + est["vol"]["secs_njobs4"] + other
    total2 = est["ret"]["secs_njobs2"] + est["vol"]["secs_njobs2"] + other
    rec("2e time estimate computed", True,
        {"log_fit_secs_eq_a_nfit_pow_b": fit, "n_jobs4_speedup_from_forest_check": speed,
         "holdout_first_refit_exact_from_DEV": {"n_fit": n_fit0, "n_val": n_val0},
         "rows_per_session_last_21_DEV": rows_now, "rows_per_session_slope_per_session": slope,
         "holdout_n_fit_by_refit": [int(s) for s in sizes], "minutes_njobs4": round(total4 / 60, 1),
         "minutes_njobs2": round(total2 / 60, 1), "non_forest_minutes": round(other / 60, 1)})
    save("timing", {"est_minutes_njobs4": round(total4 / 60, 1), "est_minutes_njobs2": round(total2 / 60, 1)})


# ------------------------------------------------------------------------------------------------ refusals and isolation

class Tripwire(Exception):
    pass


def step_refusals(a):
    """HOLDOUT refusals, exercised with every price-loading function of the engine replaced by a tripwire: if a refusal
    failed, the run would hit the tripwire instead of reading HOLDOUT. The last case passes the preflight on purpose
    and records what the real read would call (end, finalists file, log, purpose), without reading."""
    import shutil
    calls = []
    saved = {k: getattr(E, k) for k in ("load_panel", "build_panel", "read_price_files", "check_window")}

    def trip(name):
        def f(*args, **kw):
            calls.append({"fn": name, "args": [str(x) for x in args], "kw": {k: str(v) for k, v in kw.items()}})
            raise Tripwire(name)
        return f

    for k in saved:
        setattr(E, k, trip(k))
    base_dir = os.path.join(RDIR, "refusal_tests")
    os.makedirs(base_dir, exist_ok=True)
    common = [a.data_dir, a.pairs, a.fear_root, "--window", "HOLDOUT"]
    sha = E.sha256_file(H.THIS_FILE)

    def case(name, extra, expect, out_name=None, prepare=None):
        out = os.path.join(base_dir, out_name or name)
        if os.path.exists(out):           # rmtree: a glob would miss the dot-named lock file of an earlier test
            shutil.rmtree(out)
        os.makedirs(out, exist_ok=True)
        if prepare:
            prepare(out)
        n0 = len(calls)
        msg = None
        try:
            H.main(common + ["--out", out] + extra)
            msg = "returned without refusal"
        except SystemExit as ex:
            msg = f"SystemExit: {ex}"
        except Tripwire as ex:
            msg = f"TRIPWIRE {ex}"
        ok = expect in msg
        rec(f"refusal: {name}", ok, f"{msg[:300]}; engine price calls reached: {calls[n0:]}")
        return out

    try:
        case("trees 20", ["--trees", "20"], "HOLDOUT uses the frozen 500 trees")
        case("max-refits", ["--max-refits", "2"], "--max-refits is a DEV test option")
        case("targets-from without rerun reason", ["--targets-from", VAR_M03], "only the declared emergency re-run")
        case("targets-from a DEV variant even with a reason", ["--targets-from", VAR_M03, "--rerun-reason", "test"],
             "only the declared emergency re-run")
        case("wrong expected sha256", ["--expect-sha256", "0" * 64], "REFUSED: code/ml_holdout_m03.py sha256")
        case("earlier outputs present", [], "an M03 HOLDOUT read already exists",
             prepare=lambda o: open(os.path.join(o, "m03_holdout.json"), "w").write("{}"))
        case("earlier lock present", [], "an M03 HOLDOUT read already exists",
             prepare=lambda o: open(os.path.join(o, H.LOCK), "w").write("{}"))
        try:
            H.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--out", H.HO_DIR])
            msg = "returned"
        except SystemExit as ex:
            msg = str(ex)
        rec("refusal: DEV run into results/holdout", "REFUSED" in msg, msg)
        out = case("clean preflight reaches the guarded load only", ["--expect-sha256", sha], "TRIPWIRE load_panel")
        last = calls[-1] if calls else {}
        kw = last.get("kw", {})
        ok = last.get("fn") == "load_panel" and kw.get("end") == str(E.HO_END) and \
            kw.get("finalists_path") == H.FINALISTS and kw.get("log_path") == H.READ_LOG and \
            kw.get("purpose", "").startswith(H.READ_PREFIX) and os.path.exists(os.path.join(out, H.LOCK))
        rec("the real read would call engine.load_panel(end=HO_END, FINALISTS.json, holdout_reads.log, 'M03 HOLDOUT: ...') "
            "after creating the lock", ok, kw)
    finally:
        for k, v in saved.items():
            setattr(E, k, v)
    save("refusals", {"engine_price_calls": calls})


def step_isolation(a):
    """A failure injected into one sensitivity (next close) on a DEV run from the frozen targets: the run finishes,
    records the error, writes every other section; then --stats-only recomputes stage 2 from the files alone."""
    out = os.path.join(RDIR, "isolation_test")
    saved = H.next_close_path

    def boom(*args, **kw):
        raise RuntimeError("injected failure (isolation test)")

    H.next_close_path = boom
    code = None
    try:
        H.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--targets-from", VAR_M03, "--out", out])
        code = 0
    except SystemExit as ex:
        code = ex.code
    finally:
        H.next_close_path = saved
    with open(os.path.join(out, "m03_computed.json")) as fh:
        comp = json.load(fh)
    with open(os.path.join(out, "m03_holdout.json")) as fh:
        r = json.load(fh)
    ids = [x["id"] for x in comp["computed"]]
    errs = [e["section"] for e in r["errors"]]
    ok = code == 1 and [e["id"] for e in comp["errors"]] == ["M03-X7dd25-K1 next close", "M03 next close"] and \
        "M03-X7dd25-K1 next close" not in ids and "error" in r["sensitivities"]["next_close"] and \
        "error" not in r["sensitivities"]["cadence_K2"] and close(r["finalist_M03-X7dd25-K1"]["excess_annual"], 0.15554714532568414) \
        and "family" in r["holm"]
    rec("isolation: an injected next-close failure is recorded and everything else is computed", ok,
        {"exit_code": code, "stage1_errors": comp["errors"] and [e["id"] for e in comp["errors"]], "stage2_error_sections": errs,
         "computed": ids, "finalist_excess": r["finalist_M03-X7dd25-K1"]["excess_annual"]})
    # engine.write_variant refusing the frames: they are kept unvalidated in <out>/M03_unvalidated, then the run stops
    import shutil
    out2 = os.path.join(RDIR, "isolation_test_write_variant")
    if os.path.exists(out2):
        shutil.rmtree(out2)
    saved_wv = E.write_variant

    def refuse(*args, **kw):
        raise ValueError("injected refusal (isolation test)")

    E.write_variant = refuse
    err = None
    try:
        H.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--targets-from", VAR_M03, "--out", out2])
    except ValueError as ex:
        err = str(ex)
    except SystemExit as ex:
        err = f"SystemExit {ex.code}"
    finally:
        E.write_variant = saved_wv
    bad = os.path.join(out2, "M03_unvalidated")
    ok2 = err == "injected refusal (isolation test)" and os.path.exists(os.path.join(bad, "meta.json"))
    if ok2:
        kept = pd.read_parquet(os.path.join(bad, "targets.parquet"))
        frozen = pd.read_parquet(os.path.join(VAR_M03, "targets.parquet"))
        with open(os.path.join(bad, "meta.json")) as fh:
            bm = json.load(fh)
        ok2 = len(kept) == len(frozen) and np.array_equal(kept["target"].to_numpy(float), frozen["target"].to_numpy(float),
                                                          equal_nan=True) and \
            os.path.exists(os.path.join(bad, "forecasts.parquet")) and "injected" in bm.get("write_variant_error", "") and \
            not os.path.exists(os.path.join(out2, "M03-X7dd25-K1"))
    rec("isolation: a write_variant refusal keeps the frames unvalidated in M03_unvalidated and stops the run", ok2,
        {"raised": err, "kept": sorted(os.listdir(bad)) if os.path.isdir(bad) else None})
    shutil.rmtree(out2)
    # stats-only on the full rehearsal folder: same statistics from the files, no prices
    with open(os.path.join(RDIR, "m03_holdout.json")) as fh:
        before = json.load(fh)
    code = None
    try:
        H.main([a.data_dir, a.pairs, a.fear_root, "--window", "DEV", "--stats-only"])
        code = 0
    except SystemExit as ex:
        code = ex.code
    with open(os.path.join(RDIR, "m03_holdout.json")) as fh:
        after = json.load(fh)
    diff = sorted(k for k in set(before) | set(after) if k != "run" and before.get(k) != after.get(k))
    rec("--stats-only reproduces the rehearsal statistics from the files (all keys but 'run')", code == 0 and not diff,
        f"exit {code}; keys different: {diff}")
    save("isolation")


def step_holdout_branch(a):
    """The HOLDOUT-only branches of stage 2 (consistency with results/holdout/benchmarks_holdout.json, HOLDOUT labels
    and notes), exercised on a throw-away copy of the DEV rehearsal's stage-1 files whose calendar.json says HOLDOUT.
    No price is loaded; the copy is deleted afterwards (its numbers are DEV numbers)."""
    import shutil
    tmp = os.path.join(RDIR, "holdout_branch_test_tmp")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    for d_ in ("M03", "M03-X7dd25-K1"):
        shutil.copytree(os.path.join(RDIR, d_), os.path.join(tmp, d_))
    shutil.copy(os.path.join(RDIR, "m03_computed.json"), tmp)
    cp = os.path.join(tmp, "M03-X7dd25-K1", "calendar.json")
    with open(cp) as fh:
        cal = json.load(fh)
    cal["window"], cal["mode"] = "HOLDOUT", "HOLDOUT (one read)"
    with open(cp, "w") as fh:
        json.dump(cal, fh)
    n_err = H.stage2(tmp, {"test": "holdout branch of stage 2 on DEV files"})
    with open(os.path.join(tmp, "m03_holdout.json")) as fh:
        r = json.load(fh)
    with open(os.path.join(tmp, "m03_holdout_summary.txt")) as fh:
        txt = fh.read()
    bc = r["benchmark_consistency"]
    ok = n_err == 0 and bc.get("reference", "").startswith("results/holdout/benchmarks_holdout.json") and \
        set(bc["items"]) == {"full_blocks", "names_with_runs", "hold_stock_annual", "hold_fund_annual",
                             "fund_minus_stock_t", "share_fund_sessions_synthetic"} and r["label"].startswith("HOLDOUT") \
        and not txt.startswith("REHEARSAL") and "declared family of 4" in r["holm"]["note"]
    rec("HOLDOUT branch of stage 2 runs without error (consistency vs benchmarks_holdout.json, labels, notes)", ok,
        {"errors": n_err, "consistency_items": {k: [v["this_run"], v["on_file"]] for k, v in bc["items"].items()},
         "note": "numbers are DEV numbers in a deleted copy: only the code path is tested", "label": r["label"]})
    shutil.rmtree(tmp)
    rec("throw-away copy deleted", not os.path.exists(tmp), tmp)
    save("holdout_branch")


PSEUDO = {"DEV_END": pd.Timestamp("2024-06-28"), "HO_START": pd.Timestamp("2024-07-01"),
          "HO_END": pd.Timestamp("2025-06-30")}


def step_pseudo_holdout(a):
    """The runner's HOLDOUT code path end to end on DEV data only (a dry run of the real command's branch: preflight,
    lock, setup_window(..., 'HOLDOUT'), forests, stage 1 with holdout_ok, stage 2's HOLDOUT branch, the refusal of a
    second read, the emergency --targets-from re-run). Inside THIS process only, the engine's window constants are
    shifted so that a pseudo-HOLDOUT window 2024-07-01..2025-06-30 lies inside the real DEV window (pseudo DEV_END
    2024-06-28, pseudo HO_END = the real DEV_END); every price, calendar and VIX call is wrapped and must not ask for a
    date past the real DEV_END; the read log is redirected to a file in the test folder; the frozen-500-trees rule is
    relaxed to 20 trees. engine.py, the real read log and results/holdout are not touched. The test folder is deleted
    at the end (its files would carry the HOLDOUT label on DEV numbers); this record keeps what was verified."""
    import shutil
    real = {"DEV_END": E.DEV_END, "HO_START": E.HO_START, "HO_END": E.HO_END}
    assert real["DEV_END"] == pd.Timestamp("2025-06-30") and PSEUDO["HO_END"] == real["DEV_END"]
    tmp = os.path.join(RDIR, "pseudo_holdout_test_tmp")
    tlog = os.path.join(RDIR, "pseudo_holdout_test_reads.log")
    for p_ in (tmp,):
        if os.path.exists(p_):
            shutil.rmtree(p_)
    if os.path.exists(tlog):
        os.remove(tlog)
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
    common = [a.data_dir, a.pairs, a.fear_root, "--window", "HOLDOUT", "--trees", "20", "--out", tmp,
              "--expect-sha256", sha]

    def call(argv):
        try:
            H.main(argv)
            return 0, "returned"
        except SystemExit as ex:
            return ex.code, str(ex)

    def jl(rel):
        with open(os.path.join(tmp, rel)) as fh:
            return json.load(fh)

    try:
        for k, v in PSEUDO.items():
            setattr(E, k, v)
        for k, v in patched.items():
            setattr(E, k, v)
        H.READ_LOG, H.TREES = tlog, 20
        t0 = time.time()
        code1, msg1 = call(common)
        secs1 = round(time.time() - t0, 1)
        n_seen1 = len(seen)
        # the first run's own files, read before the later calls rewrite them
        comp, cal, vm, r1 = jl("m03_computed.json"), jl("M03-X7dd25-K1/calendar.json"), jl("M03/meta.json"), \
            jl("m03_holdout.json")
        tg = pd.read_parquet(os.path.join(tmp, "M03", "targets.parquet"))
        code2, msg2 = call(common)                                   # a second read must be refused
        n_seen2 = len(seen)
        t0 = time.time()
        code3, msg3 = call(common + ["--targets-from", os.path.join(tmp, "M03"),
                                     "--rerun-reason", "pseudo-HOLDOUT test of the emergency re-run"])
        secs3 = round(time.time() - t0, 1)
        r3 = jl("m03_holdout.json")
        tg3 = pd.read_parquet(os.path.join(tmp, "M03", "targets.parquet"))
    finally:
        for k, v in real.items():
            setattr(E, k, v)
        for k, v in orig.items():
            setattr(E, k, v)
        H.READ_LOG, H.TREES = saved_h["READ_LOG"], saved_h["TREES"]
    max_seen = max(pd.Timestamp(s["date"]) for s in seen) if seen else None
    rec("pseudo-HOLDOUT: no price, calendar, guard or VIX call asked for a date past the real DEV_END",
        bool(seen) and max_seen <= real["DEV_END"] and E.DEV_END == real["DEV_END"] and E.HO_END == real["HO_END"],
        f"{len(seen)} guarded calls; latest date asked {max_seen.date() if max_seen is not None else None}; "
        f"engine constants restored: DEV_END {E.DEV_END.date()}, HO_END {E.HO_END.date()}")
    rec("pseudo-HOLDOUT run 1 (20 trees) finished without error", code1 == 0, f"exit {code1} ({msg1[:200]}); {secs1}s")
    with open(tlog) as fh:
        lines = [json.loads(x) for x in fh if x.strip()]
    l0 = lines[0] if lines else {}
    rec("the HOLDOUT-branch load wrote one read record (to the test log) with the right end, finalists and purpose",
        len(lines) >= 1 and l0.get("window") == "HOLDOUT" and l0.get("end") == str(PSEUDO["HO_END"].date()) and
        "M03-X7dd25-K1" in (l0.get("finalists") or []) and str(l0.get("purpose", "")).startswith(H.READ_PREFIX) and
        sha[:16] in l0.get("purpose", "") and l0.get("finalists_sha256") == H.PINNED["docs/FINALISTS.json"],
        {k: l0.get(k) for k in ("window", "end", "finalists", "finalists_sha256", "purpose")})
    ids = [x["id"] for x in comp["computed"]]
    want_ids = ["M03 forests", "benchmarks", "M03", "M03-X7dd25-K1", "M03-X7dd25-K2", "M03-X7dd25-K3",
                "M03-X7dd25-K1 next close", "M03 next close", "M03-X7dd25-K1 synthetic cost 12.2%/-8.1%",
                "M03 synthetic cost 12.2%/-8.1%", "M03-X7dd25-K1 point-in-time fund universe",
                "M03-X7dd25-K1 actual-fund-only", "M03-X7dd25-KM"]
    rec("pseudo-HOLDOUT computed exactly the declared HOLDOUT list", ids == want_ids and not comp["errors"],
        {"computed": ids, "errors": comp["errors"], "not_computed": comp.get("not_computed")})
    blp = pd.DataFrame(cal["blp"])
    cal_dates = pd.DatetimeIndex(pd.to_datetime(cal["refit_dates"]))
    nfull = int(blp["full"].sum())
    ok_cal = cal["window"] == "HOLDOUT" and cal["first_block"] == 0 and cal["open_close"] == "2024-06-28" and \
        blp["start"].iloc[0] == "2024-07-01" and cal["cal_last"] == "2025-06-30" and \
        cal["refits"] == [int(s) - 1 for s in blp["s"]] and len(cal["refits"]) == len(blp) and \
        str(cal_dates[0].date()) == "2024-06-28" and cal["read"] == {k: l0.get(k) for k in cal["read"]} and \
        cal["calendar_check"]["match"] is False and (cal.get("vix_record") or {}).get("used_through") == "2025-06-30" \
        and (cal.get("vix_record") or {}).get("stale") is False and len(cal.get("vix_date_used_at_block_open", {})) == len(blp)
    rec("pseudo-HOLDOUT calendar: blocks from the window's first session, refits at the close before each block, "
        "the plan's calendar check recorded (mismatch expected here, not fatal)", ok_cal,
        {"first_block": cal["first_block"], "open_close": cal["open_close"], "first_session": blp["start"].iloc[0],
         "full_blocks": nfull, "blocks": len(blp), "refits": len(cal["refits"]), "refit_dates": cal["refit_dates"][:3],
         "names_with_runs": cal["names_with_runs_used"], "calendar_check": cal["calendar_check"],
         "vix_record": cal.get("vix_record"), "vix_blocks_forward_filled": cal.get("vix_blocks_forward_filled")})
    lab = tg.groupby("window")["date"].agg(["min", "max", "nunique"])
    ok_lab = set(tg["window"]) == {"DEV", "HOLDOUT"} and \
        (tg.loc[tg["window"] == "DEV", "date"].unique() == pd.Timestamp("2024-06-28")).all() and \
        vm.get("holdout_rows") is True and vm.get("window") == "HOLDOUT"
    rec("targets written through engine.write_variant with holdout_ok (labels by date: only the opening decision "
        "close is labelled DEV)", ok_lab, {w: [str(r["min"].date()), str(r["max"].date()), int(r["nunique"])]
                                           for w, r in lab.iterrows()})
    rr, rv = vm["refits_ret"], vm["refits_vol"]
    nf = [x["n_fit"] for x in rr]
    ok_f = len(rr) == len(rv) == len(cal["refits"]) and all(b > a_ for a_, b in zip(nf, nf[1:])) and \
        [x["refit_date"] for x in rr] == cal["refit_dates"] and vm["rf"]["n_jobs_used"] == 4 and vm["trees"] == 20
    rec("forests refit at every pseudo-HOLDOUT refit close on an expanding window (n_fit grows)", ok_f,
        {"refits": len(rr), "n_fit": nf, "leaf_ret": [x["leaf"] for x in rr], "leaf_vol": [x["leaf"] for x in rv],
         "forest_seconds": vm["rf"]["seconds"]})
    f1 = r1["finalist_M03-X7dd25-K1"]
    ok_s = r1["window"] == "HOLDOUT" and r1["label"].startswith("HOLDOUT") and not r1["errors"] and \
        f1["df"] == nfull - 1 and len(r1["holm"]["family"]) == 4 and "declared family of 4" in r1["holm"]["note"] and \
        r1["benchmark_consistency"]["reference"].startswith("results/holdout/benchmarks_holdout.json") and \
        set(r1.get("labels") or {}) == {h["id"] for h in r1["holm"]["family"]} and \
        all(not (isinstance(v, dict) and "error" in v) for v in r1["sensitivities"].values()) and \
        len(r1["sensitivities"]) == 8
    rec("stage 2 HOLDOUT branch: labels, df = full blocks - 1, Holm family of 4, every sensitivity, no error", ok_s,
        {"df": f1["df"], "finalist_excess_PSEUDO": f1["excess_annual"], "t_PSEUDO": f1["excess_t"],
         "labels_PSEUDO": r1.get("labels"), "consistency_all_match_expected_False": r1["benchmark_consistency"]["all_match"],
         "errors": r1["errors"]})
    rec("a second HOLDOUT read is refused before any price call", code2 not in (0, None) and
        "an M03 HOLDOUT read already exists" in msg2 and n_seen2 == n_seen1 and len(lines) >= 1,
        f"{msg2[:300]}; guarded calls added: {n_seen2 - n_seen1}")
    keys = ("benchmarks", "base_M03", "finalist_M03-X7dd25-K1", "exit_X7_minus_base", "holm", "sensitivities",
            "one_stock", "labels")
    diff = [k for k in keys if r1.get(k) != r3.get(k)]
    try:
        pd.testing.assert_frame_equal(tg, tg3, check_exact=True)
        same_tg = True
    except AssertionError:
        same_tg = False
    l1 = lines[1] if len(lines) > 1 else {}
    lock = open(os.path.join(tmp, H.LOCK)).read().splitlines()
    rec("emergency re-run (--targets-from the read's own targets, --rerun-reason): logged as a RE-RUN, no refit, "
        "same targets and statistics", code3 == 0 and not diff and same_tg and len(lines) == 2 and
        "RE-RUN" in l1.get("purpose", "") and "no refit" in l1.get("purpose", "") and len(lock) == 2,
        {"exit": code3, "msg": msg3[:200], "seconds": secs3, "sections_different": diff, "targets_identical": same_tg,
         "read_records": len(lines), "lock_lines": len(lock), "rerun_purpose": l1.get("purpose")})
    after_sha, after_lines = E.sha256_file(H.READ_LOG), sum(1 for _ in open(H.READ_LOG))
    rec("the real HOLDOUT read log is unchanged", after_sha == real_log_sha and after_lines == real_log_lines,
        f"{after_sha} ({after_lines} lines)")
    pseudo_lines = lines
    shutil.rmtree(tmp)
    os.remove(tlog)
    rec("pseudo-HOLDOUT test folder and test log deleted (they carry HOLDOUT labels on DEV numbers)",
        not os.path.exists(tmp) and not os.path.exists(tlog), [tmp, tlog])
    save("pseudo_holdout", {"pseudo_window": {k: str(v.date()) for k, v in PSEUDO.items()},
                            "pseudo_read_records_TEST_LOG_ONLY": pseudo_lines, "guarded_calls": seen})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("pairs")
    ap.add_argument("fear_root")
    ap.add_argument("step", choices=["snapshot", "context", "forest", "downstream", "rehearsal", "timing", "refusals",
                                     "isolation", "holdout_branch", "pseudo_holdout"])
    ap.add_argument("--dir", default=None)
    ap.add_argument("--tag", default="before")
    a = ap.parse_args()
    if a.dir:
        a.dir = os.path.abspath(a.dir)
    if a.step == "snapshot":
        snapshot(a.tag)
    else:
        {"context": step_context, "forest": step_forest, "downstream": step_downstream, "rehearsal": step_rehearsal,
         "timing": step_timing, "refusals": step_refusals, "isolation": step_isolation,
         "holdout_branch": step_holdout_branch, "pseudo_holdout": step_pseudo_holdout}[a.step](a)


if __name__ == "__main__":
    main()
