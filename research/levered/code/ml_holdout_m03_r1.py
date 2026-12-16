"""One-time HOLDOUT read of the path finalist M03-X7dd25-K1 (levered-fund round), with a DEV rehearsal mode.

Round-1 fix of code/ml_holdout_m03.py (review finding R1-F1; that file is left unchanged and is superseded by this
one): the forest predictions are checkpointed to disk as they are computed, and an interrupted read can be resumed
without refitting what was saved (--forests-from). Everything else is the reviewed runner.

Research only: nothing here places, routes or approves an order; money is stated per $10,000 only.

Usage (from the working area W, data paths as arguments):
  OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B code/ml_holdout_m03_r1.py DATA_DIR PAIRS_CSV \
      FEAR_ROOT --window {DEV|HOLDOUT} [--trees 500] [--n-jobs 4] [--out DIR] [--max-refits K]
      [--targets-from VARIANT_DIR | --forests-from CHECKPOINT_DIR] [--stats-only] [--rerun-reason TEXT]
      [--expect-sha256 HEX]
  --window HOLDOUT   the single read (500 trees only). Every refusal is checked before the panel is loaded
                     (preflight_holdout: frozen and data hashes, finalist, T10 p-values, no earlier M03 read in the
                     log, no earlier outputs, checkpoint or lock file); the lock file <out>/.m03_holdout_read.lock is
                     created before the read
  --window DEV       rehearsal into results/rehearsal_m03_r1 (any --trees); everything written is labelled REHEARSAL
  --max-refits K     tests only (DEV): the forest walk-forwards stop after K refits, then the run stops
  --targets-from D   DEV tests: skip the forests and use D/targets.parquet, D/forecasts.parquet, D/meta.json.
                     HOLDOUT: only the declared emergency re-run (with --rerun-reason) from the variant folder this
                     runner wrote at its own read, so a stage-1 failure after the forests needs no refit
  --forests-from D   resume after an interruption: the forest walk-forwards (or single refits) saved in the checkpoint
                     folder D (<out>/M03_forest_checkpoint of an earlier run) are read back instead of refitted, and the
                     frozen run_m03 continues from them unchanged; a walk-forward or refit that D does not hold, or whose
                     inputs differ (sha256 of the exact training, validation and prediction arrays), is fitted as
                     frozen. HOLDOUT: only as the declared re-run (with --rerun-reason) from a checkpoint of this
                     runner's own HOLDOUT read (500 trees, all refits, read end engine.HO_END); the re-run is logged.
                     DEV: refused for a folder under results/holdout or a checkpoint that says HOLDOUT.
  --stats-only       recompute the statistics (stage 2) from the files stage 1 wrote under --out; loads no prices
  --expect-sha256    refuse unless this file's sha256 is the given one (the rehearsed code)

Forest checkpoint (fix R1-F1). Inside the U.walk_forward redirect, <out>/M03_forest_checkpoint/<name>/ receives
  refit_KK.npy + refit_KK.json   each refit's prediction and info as soon as fit_predict returns (KK = the refit's
                                 position in the walk-forward), with the sha256 of the arrays it was fitted on;
  walk_forward.parquet + .json   the whole walk-forward result (i, j, pred, refit) and res.attrs['infos'] as soon as
                                 walk_forward returns, BEFORE run_m03 continues (name = M03-ret, M03-vol).
  Every file is written to a temporary name, fsync'ed, renamed and the folder fsync'ed; the .json is written last and
  is the commit record (a file without its .json is ignored); each write is read back and compared before it counts.
  A failure to write a checkpoint is recorded and never stops the run. The report-only steps of run_m03's tail
  (ml_common.r2_kill and the summary, summarize_no_t05) return {'error': ...} instead of raising (recorded as errors);
  a failure in any other step after the forests stops the run with the forests on disk, and the log says how to resume.

What is frozen and how it is reused (no frozen file is modified):
  M03 = ml_more.run_m03, called UNCHANGED: two RandomForestRegressor walk-forwards on the pooled panel (next-21-session
  log return; next-21-session volatility), 500 trees, max_features 1/3, min_samples_leaf in {50, 200, 1000} chosen on
  the last 126 sessions of each training window, random_state engine.SEED, expanding window from 2022-01-03, monthly
  refits at the close before each 21-session block, purge + embargo 5 sessions (engine.train_mask via
  ml_common.walk_forward), m_hat = 12 mu21 + v/2, v = 252 sigma21^2, Kelly frontier phi 0.5 K2 0.118, monthly
  decisions, band 0.10 (ml_common.run_policy).
  X7dd25-K1 = the call of ml_x7.main: ml_common.run_policy(c, T, D, 0.10, breaker_dd=0.25, breaker_cad="K1",
  reentry=c.monthly) on the targets read back from targets.parquet (ml_x7.load_targets), after ml_x7's coverage step.
  Window: setup_window(..., "HOLDOUT") loads the panel through engine.HO_END with docs/FINALISTS.json and
  results/holdout/holdout_reads.log (that call logs the read), blocks = engine.blocks(cal, "HOLDOUT"), first block =
  the first HOLDOUT block, membership = engine.block_universe / member_runs as in code/holdout_benchmarks.py, refits =
  engine.refit_schedule over those blocks, VIX with cutoff engine.HO_END. Training stays expanding from 2022-01-03
  with data through each refit close (PREREG section 6). setup_window(..., "DEV") rebuilds ml_common.setup exactly.

Redirects inside this process only (run_forests):
  * sklearn.ensemble.RandomForestRegressor -> a factory that forwards run_m03's arguments unchanged except n_jobs
    (--n-jobs, default 4). random_state is fixed, so every tree is identical; only the float summation order of the
    tree average can change.
  * ml_common.summarize -> summarize_no_t05 (identical minus its T05 comparator: T05 is another variant, the DEV
    kill-rule comparator, and is not computed on HOLDOUT); report only: an exception returns {'error': ...}.
  * ml_common.r2_kill -> itself, report only: an exception returns {'error': ...} (PREREG 6 kill rules are DEV-only).
  * ml_common.targets_frame -> the same frame with window labels by date (engine convention) instead of "DEV".
  * ml_common.write_outputs -> captured in memory; this runner writes every file under --out (never results/dev or
    results/variants).
  * ml_common.walk_forward -> the frozen walk_forward with the forest checkpoint around it (above); limited to the
    first --max-refits refits (tests only; refused on HOLDOUT). fit_predict (run_m03's own closure) is called with
    the same arrays and its result is returned unchanged; read back from a checkpoint, the saved result is returned.

HOLDOUT computes ONLY (also written to <out>/m03_computed.json): the M03 base path (carried for comparison), the
finalist M03-X7dd25-K1, its PREREG section 12 sensitivities (next-close execution; synthetic cost 12.2% / -8.1%; K2
and K3 cadences; KM is not defined for X7 in the engine; point-in-time fund universe; actual-fund-only), the M03 base
under the next-close and synthetic-cost assumptions (only as the comparator of the finalist's exit statistic under the
same assumption), and hold stock / hold +2x fund / cash on the same runs. Not computed: dd15, the X7 placebo, T05,
any other variant or combination.

Stage 1 (needs the panel) writes all paths, benchmarks, cells and the block calendar; stage 2 (no panel) computes
every statistic from those files, so a statistics bug after the read can be fixed with --stats-only without loading
prices again.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np
import pandas as pd

import engine as E
import ml_common as U
import ml_more as ML
import ml_x7 as X

ROOT = os.path.dirname(HERE)
FINALISTS = os.path.join(ROOT, "docs", "FINALISTS.json")
CONFIG = os.path.join(HERE, "config.json")
HO_DIR = os.path.join(ROOT, "results", "holdout")
READ_LOG = os.path.join(HO_DIR, "holdout_reads.log")
HO_RESULTS = os.path.join(HO_DIR, "holdout_results.json")
HO_BENCH = os.path.join(HO_DIR, "benchmarks_holdout.json")
DEV_BENCH = os.path.join(ROOT, "results", "benchmarks_dev.json")
REHEARSAL_DIR = os.path.join(ROOT, "results", "rehearsal_m03_r1")
DEFAULT_OUT = {"HOLDOUT": HO_DIR, "DEV": REHEARSAL_DIR}
THIS_FILE = os.path.abspath(__file__)
RUNNER_REL = os.path.relpath(THIS_FILE, ROOT).replace(os.sep, "/")          # code/ml_holdout_m03_r1.py
RUNNERS_OK = ("code/ml_holdout_m03.py", RUNNER_REL)   # variant folders either runner wrote at a HOLDOUT read
CKPT = "M03_forest_checkpoint"                        # <out>/M03_forest_checkpoint/<walk-forward name>/

FINALIST, BASE = "M03-X7dd25-K1", "M03"
T10_ID = "T10-mix-X2_a10b10-K1"
DD = float(E.EXIT_DEFAULTS["X7"]["settings"]["dd25"])     # 0.25
BAND = float(X.BAND["M03"])                               # 0.10 (ml_x7 / PREREG 4)
TREES = 500
K_PLAN, K_AMENDED = 285, 292                              # PREREG 10; Amendment 1
NAMED = ("MU", "NVDA", "TSM")
READ_PREFIX = "M03 HOLDOUT:"
PREREG_FROZEN_BYTES = 51358
PINNED = {  # frozen pieces: docs/FROZEN.txt, docs/FINALISTS.json (task), and the ML modules as they were at the build
    "docs/PREREG.md": "b6666477a62304d73983b44073fed91a0ae1d50786688818259edb77e69322d2",   # first 51,358 bytes
    "code/config.json": "137e7a7f95348afcdacb69d75346ba27e4a5fc06715ece35544ee7f605f667f5",
    "code/engine.py": "ab3a3ade9f42355bb1aa85dd1b8c20aa9dbf7668a91fa2a4d7ab1ca9d1a52571",
    "docs/FINALISTS.json": "263ecff6c2a93e7db1a375f4ad25e636e0c1ac426fd48164232f9c3c8d739c94",
    "code/ml_common.py": "46545a04029ad06b39a8473e4befb070a8a296c1adaa3c7d24dfc111cb3876da",
    "code/ml_more.py": "5603e15dc3f15aa101afe4ee1c4669d3bb8316060a687627bb84a817409027ba",
    "code/ml_x7.py": "a6da4cadc2295af7e5219005d8d8aeb8a123b27e57366767017ceae4007275d0",
    "code/ml_paths.py": "ceaad1fc0cbaf0b2071205bd6bfb1e40038be4f2a0347355ede251f161f10610",
}
KM_NOTE = ("not defined: engine.Breaker (the X7 circuit breaker) has cadences K1, K2 and K3 only; PREREG 7.3 note 1 "
           "defines KM for X1, X4 and X5")

log = U.log


# =====================================================================================================
# helpers
# =====================================================================================================

def _clean(o):
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, Timestamps to ISO dates."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return x if math.isfinite(x) else None
    if isinstance(o, pd.Timestamp):
        return str(o.date()) if o == o.normalize() else o.isoformat()
    return o


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, indent=1, allow_nan=False)
    os.replace(tmp, path)


def save_parquet(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)


def verify_frozen() -> dict:
    out = {}
    for rel, want in PINNED.items():
        p = os.path.join(ROOT, rel)
        if rel == "docs/PREREG.md":
            with open(p, "rb") as fh:
                got = hashlib.sha256(fh.read(PREREG_FROZEN_BYTES)).hexdigest()
        else:
            got = E.sha256_file(p)
        out[rel] = {"sha256": got, "ok": got == want}
    return out


def verify_data(data_dir, pairs_path) -> dict:
    with open(CONFIG) as fh:
        want = json.load(fh)["data"]["files_sha256"]
    out = {f: E.sha256_file(os.path.join(data_dir, f)) == want[f] for f in E.PRICE_FILES}
    out["letf_pairs.csv"] = E.sha256_file(pairs_path) == want["letf_pairs.csv"]
    return out


def read_t10_hypotheses() -> dict:
    """T10's two HOLDOUT hypotheses as on file (results/holdout/holdout_results.json, after fix H-1)."""
    with open(HO_RESULTS) as fh:
        hr = json.load(fh)
    hyp = {h["id"]: h for h in hr["hypotheses"]}
    out = {}
    for kind in ("main", "exit"):
        h = hyp[f"{T10_ID}:{kind}"]
        p = float(h["p"])
        if not math.isfinite(p):
            raise ValueError(f"T10 {kind} p is not finite in holdout_results.json")
        out[kind] = {"p": p, "t": float(h["t"]), "df": int(h["df"]), "estimate": float(h["estimate"]),
                     "episodes": int(h["episodes"])}
    out["G_own_session"] = float(hr["T10_holdout"][T10_ID]["G_own_session"])
    out["pool_pbo"] = float(hr["T10_dev"]["pool_pbo"])
    out["r1_contaminated"] = bool(hr["T10_dev"].get("r1_contaminated", True))
    out["source"] = "results/holdout/holdout_results.json (hypotheses; T10_holdout; T10_dev)"
    return out


# =====================================================================================================
# 1. Window-parameterized context
# =====================================================================================================

def setup_window(data_dir: str, pairs_path: str, fear_root: str | None, window: str, purpose: str | None = None):
    """ml_common.setup for either window. DEV: the same calls in the same order as ml_common.setup (no finalists file,
    so engine.check_window refuses any date past DEV_END). HOLDOUT: the panel through engine.HO_END with the finalists
    file and the read log (this call logs the read), engine.blocks(cal, 'HOLDOUT'), first block = the first HOLDOUT
    block, membership and runs as in code/holdout_benchmarks.py, refits over those blocks, VIX through HO_END."""
    if window not in ("DEV", "HOLDOUT"):
        raise ValueError(window)
    c = U.Ctx()
    c.window = window
    c.data_dir = data_dir
    if window == "DEV":
        end = E.DEV_END
        c.panel = E.load_panel(data_dir, end=end, purpose="ML family DEV build")
    else:
        end = E.HO_END
        if not purpose or not purpose.startswith(READ_PREFIX):
            raise ValueError("a HOLDOUT read needs its purpose string")
        c.panel = E.load_panel(data_dir, end=end, finalists_path=FINALISTS, log_path=READ_LOG, purpose=purpose)
    c.pairs = E.load_pairs(pairs_path)
    c.names = E.universe_names(c.pairs, c.panel)
    c.fmap = E.primary_funds(c.pairs, c.panel)
    c.cal = c.panel.cal
    c.n = len(c.cal)
    assert c.cal[-1] <= end
    c.bl = E.blocks(c.cal, window)
    c.mem = E.block_universe(c.panel, c.names, c.bl)
    vix, vinfo = E.load_vix(fear_root, os.path.join(data_dir, "core.parquet"), end, None)
    c.vix = E.vix_on(vix, c.cal)
    c.vinfo = {k: v for k, v in vinfo.items() if k != "record"}
    c.vix_record = vinfo.get("record")     # runner-only extras (not in ml_common.setup): the series' coverage
    c.vix_dates = pd.DatetimeIndex(vix.index)   # (used_through, stale) and the VIX date behind each session
    c.regime = E.block_regime(c.bl, c.vix)
    fb = U.FIRST_BLOCK_M if window == "DEV" else int(c.bl["block"].min())
    c.first_block = fb
    c.runs = E.member_runs(c.mem, c.bl, first_block=fb)
    c.blp = c.bl[c.bl["block"] >= fb].copy()
    c.refits = E.refit_schedule(c.bl, fb)
    c.i_open = c.refits[0]
    c.last = c.n - 1
    w = np.zeros(c.n, bool)
    w[c.i_open::5] = True
    c.weekly = w
    m = np.zeros(c.n, bool)
    m[c.refits] = True
    c.monthly = m
    d = np.zeros(c.n, bool)
    d[c.i_open:] = True
    c.daily = d
    P = c.panel
    c.C = P.C[c.names].to_numpy(float)
    c.O = P.O[c.names].to_numpy(float)
    c.H = P.H[c.names].to_numpy(float)
    c.L = P.L[c.names].to_numpy(float)
    f = (P.C[c.names] / P.CR[c.names]).to_numpy(float)
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    c.Vol = P.V[c.names].to_numpy(float) / f
    with np.errstate(divide="ignore", invalid="ignore"):
        c.r = np.full_like(c.C, np.nan)
        c.r[1:] = np.log(c.C[1:] / c.C[:-1])
    c.rv = np.column_stack([E.rv_daily(c.O[:, j], c.H[:, j], c.L[:, j], c.C[:, j]) for j in range(len(c.names))])
    c.mkt = {}
    for t in ("QQQ", "SMH"):
        if P.has(t):
            cc = P.C[t].to_numpy(float)
            c.mkt[t] = {"C": cc, "rv": E.rv_daily(P.O[t].to_numpy(float), P.H[t].to_numpy(float),
                                                  P.L[t].to_numpy(float), cc)}
    # the plan's calendar (PREREG 6: 16 full HOLDOUT blocks from 2025-07-01). Recorded, never fatal: after a HOLDOUT
    # read an exception would waste the read, and the engine's calendar is the frozen definition either way.
    want = {"HOLDOUT": {"open_close": "2025-06-30", "first_session": "2025-07-01", "full_blocks": 16},
            "DEV": {"open_close": "2024-03-06", "first_session": "2024-03-07", "full_blocks": 15}}[window]
    got = {"open_close": str(c.cal[c.i_open].date()), "first_session": str(c.cal[int(c.blp["s"].iloc[0])].date()),
           "full_blocks": int(c.blp["full"].sum()), "partial_block_sessions": int((c.blp["e"] - c.blp["s"] + 1)[~c.blp["full"]].sum()),
           "refits": len(c.refits), "last_session": str(c.cal[-1].date())}
    c.cal_check = {"plan": want, "engine": got, "match": all(got[k] == v for k, v in want.items())}
    if not c.cal_check["match"]:
        log(f"WARNING: calendar differs from the plan: {c.cal_check}")
    return c


# =====================================================================================================
# 2. Frozen code under redirects
# =====================================================================================================

def _bench(c):
    """Hold-stock and hold-fund paths on c.runs (engine.constant_paths), cached like ml_common.benchmarks but WITHOUT
    T05. An accidental call of the frozen ml_common.summarize on this context fails (KeyError 'T05') rather than
    computing T05."""
    if not hasattr(c, "_bench"):
        c._bench = {"stock": E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0),
                    "fund": E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 2.0)}
    return c._bench


def summarize_no_t05(c, vid, daily):
    """ml_common.summarize line for line minus its T05 lines (excess_vs_T05_annual, excess_vs_T05_t,
    T05_annual_log_growth): T05 is another variant (the DEV kill-rule comparator) and is not computed on HOLDOUT.
    The checks script asserts equality with ml_common.summarize on DEV for every other key."""
    b = _bench(c)
    s = E.path_summary(daily, b["stock"], c.blp, c.regime, bench_fund=b["fund"])
    s.pop("_blocks", None)
    s["names"] = int(daily["ticker"].nunique())
    s["mean_exposure"] = float(daily["e_held"].mean())
    s["share_sessions_fund_held"] = float((daily["e_held"] > 1 + 1e-9).mean())
    s["share_sessions_cash_only"] = float((daily["e_held"] < 1e-9).mean())
    named = {}
    for u in ("MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS"):
        d1 = daily[daily["ticker"] == u]
        if d1.empty:
            named[u] = "not in the M pool"
            continue
        s1 = b["stock"][b["stock"]["ticker"] == u]
        yrs = len(d1) / E.TRADING_DAYS
        named[u] = {"sessions": int(len(d1)), "log_growth_per_year": float(d1["lr"].sum() / yrs),
                    "hold_stock_per_year": float(s1["lr"].sum() / yrs), "mean_exposure": float(d1["e_held"].mean()),
                    "share_fund_sessions_synthetic": float(d1.loc[d1["e_held"] > 1, "fund_synth"].mean())
                    if (d1["e_held"] > 1).any() else None}
    s["named"] = named
    return s


def run_policy_syn(c, target_w, decision, band, syn_cost, breaker_dd=None, breaker_cad="K2", reentry=None):
    """ml_common.run_policy line for line plus the synthetic-fund cost argument of engine.run_paths (PREREG 3
    sensitivity 12.2% / -8.1%). The checks script asserts that with syn_cost = engine.SYN_COST it equals
    ml_common.run_policy exactly on DEV."""
    tg = {t: target_w[:, j] for j, t in enumerate(c.names) if t in c.runs}
    dc = {t: decision.copy() for t in tg}
    re = None if reentry is None else {t: reentry for t in tg}
    return E.run_paths(c.panel, c.pairs, tg, dc, c.runs, band=band, mode="frontier", fund_map=c.fmap,
                       syn_cost=syn_cost, breaker_dd=breaker_dd, breaker_cadence=breaker_cad, reentry=re)


# -----------------------------------------------------------------------------------------------------
# 2a. Forest checkpoint (fix R1-F1): durable writes, input digests, save and read back
# -----------------------------------------------------------------------------------------------------

def _rel(p):
    if not p:
        return p
    r = os.path.relpath(os.path.abspath(p), ROOT)
    return p if r.startswith("..") else r.replace(os.sep, "/")


def _np_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def _same(a, b) -> bool:
    """Equality of JSON-like values as written and as read back: numbers by value, NaN equal to NaN."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same(x, y) for x, y in zip(a, b)))
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    num = (int, float, np.integer, np.floating)
    if isinstance(a, num) and isinstance(b, num):
        return bool((math.isnan(float(a)) and math.isnan(float(b))) or a == b)
    return bool(a == b)


def _fsync_path(p):
    fd = os.open(p, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _ensure_dir(d):
    """Create a folder; fsync the parent of every folder created, so the new entries survive a crash."""
    if os.path.isdir(d):
        return
    missing, p = [], d
    while not os.path.isdir(p):
        missing.append(p)
        p = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    for q in missing:
        _fsync_path(os.path.dirname(q))


def _commit(tmp, path):
    """fsync the temporary file, rename it to its name, fsync the folder."""
    _fsync_path(tmp)
    os.replace(tmp, path)
    _fsync_path(os.path.dirname(path))


def _tmp(path):
    return f"{path}.tmp{os.getpid()}"


def _write_json_durable(path, obj):
    _ensure_dir(os.path.dirname(path))
    t = _tmp(path)
    with open(t, "w") as fh:
        json.dump(obj, fh, indent=1, default=_np_default)
    _commit(t, path)
    with open(path) as fh:
        back = json.load(fh)
    if not _same(obj, back):
        raise IOError(f"{path}: the record read back differs from what was written")


def _write_npy_durable(path, a) -> str:
    _ensure_dir(os.path.dirname(path))
    t = _tmp(path)
    with open(t, "wb") as fh:
        np.save(fh, a, allow_pickle=False)
    _commit(t, path)
    back = np.load(path, allow_pickle=False)
    if back.dtype != a.dtype or back.shape != a.shape or not np.array_equal(back, a, equal_nan=a.dtype.kind == "f"):
        raise IOError(f"{path}: the array read back differs from what was written")
    return E.sha256_file(path)


def _write_parquet_durable(path, df) -> str:
    _ensure_dir(os.path.dirname(path))
    t = _tmp(path)
    df.to_parquet(t, index=False)
    _commit(t, path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), df, check_exact=True)
    return E.sha256_file(path)


def _digest_arrays(*arrays) -> str:
    """sha256 of the exact arrays one refit is fitted, validated and predicted on (dtype, shape and bytes of each)."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _digest_frame(df, cols) -> str:
    """sha256 of a walk-forward's input frame (row count; name, dtype and bytes of each column)."""
    h = hashlib.sha256()
    h.update(f"rows {len(df)};".encode())
    for col in cols:
        a = np.ascontiguousarray(df[col].to_numpy())
        h.update(f"{col}:{a.dtype.str};".encode())
        h.update(a.tobytes())
    return h.hexdigest()


SPEC_KEYS = ("window", "trees", "max_refits", "sklearn", "read_end", "runner", "runner_sha256")


def checkpoint_parts(d: str | None) -> dict:
    """The commit records (.json) under a checkpoint folder, by walk-forward name: the file, the spec fields that say
    which run wrote it and, for a walk-forward record, whether it is complete. A file without its .json is no part."""
    out = {}
    if not d or not os.path.isdir(d):
        return out
    for name in sorted(os.listdir(d)):
        sub = os.path.join(d, name)
        if not os.path.isdir(sub):
            continue
        for fn in sorted(os.listdir(sub)):
            if not (fn == "walk_forward.json" or (fn.startswith("refit_") and fn.endswith(".json"))):
                continue
            try:
                with open(os.path.join(sub, fn)) as fh:
                    m = json.load(fh)
                sp = m.get("spec") or {}
                out.setdefault(name, []).append({"file": fn, "complete": m.get("complete"),
                                                 "spec": {k: sp.get(k) for k in SPEC_KEYS}})
            except (OSError, ValueError) as ex:
                out.setdefault(name, []).append({"file": fn, "error": f"{type(ex).__name__}: {ex}"})
    return out


def checkpoint_status(d: str | None) -> dict:
    """Per walk-forward name: is its whole result saved, and how many single refits are saved."""
    return {n: {"walk_forward_complete": any(x["file"] == "walk_forward.json" and x.get("complete") is True for x in xs),
                "refits_saved": int(sum(x["file"].startswith("refit_") and "error" not in x for x in xs))}
            for n, xs in checkpoint_parts(d).items()}


class ForestCheckpoint:
    """Saves each refit and each walk-forward of run_m03's forests as soon as it exists (under `out_dir`), and on a
    resume reads back from `resume_dir` the parts whose inputs are the same (sha256 of the input frame for a whole
    walk-forward; of the exact training, validation and prediction arrays for a single refit). Never raises into
    run_m03: a failure to save is recorded and the run continues; a saved part that does not verify is not used (the
    refit is fitted as frozen) and the reason is recorded."""

    def __init__(self, out_dir, resume_dir, base_spec: dict, calls: list):
        self.dir = out_dir
        self.resume = resume_dir
        self.base = dict(base_spec)
        self.calls = calls                 # the RF factory's record of the forests constructed in this process
        self.loaded_calls = []             # the forests behind every part read back (as recorded when saved)
        self.record = {"dir": _rel(out_dir), "resume_from": _rel(resume_dir), "walk_forwards": {}, "save_errors": []}

    def _p(self, root, name, fn):
        return os.path.join(root, name, fn)

    def _save_error(self, what, ex):
        self.record["save_errors"].append({"what": what, "error": f"{type(ex).__name__}: {ex}"})
        log(f"WARNING: forest checkpoint not written ({what}): {type(ex).__name__}: {ex}; the run continues")

    def _mismatch(self, saved: dict, now: dict, keys) -> list:
        return [f"{k}: checkpoint {saved.get(k)!r}, this run {now.get(k)!r}" for k in keys
                if not _same(saved.get(k), now.get(k))]

    def summary(self) -> dict:
        return dict(self.record, forests_constructed_this_run=len(self.calls),
                    forests_behind_parts_read_back=len(self.loaded_calls))

    # ---- one refit
    def save_refit(self, name, k, digest, pred, info, rf_calls, secs) -> bool:
        if not self.dir or digest is None:
            return False
        try:
            if not isinstance(pred, np.ndarray):
                raise TypeError(f"a prediction of type {type(pred).__name__} is not checkpointed")
            p_npy = self._p(self.dir, name, f"refit_{k:02d}.npy")
            sha = _write_npy_durable(p_npy, pred)
            _write_json_durable(self._p(self.dir, name, f"refit_{k:02d}.json"), {
                "kind": "refit", "name": name, "k": int(k), "input_sha256": digest, "pred_file": os.path.basename(p_npy),
                "pred_sha256": sha, "pred_dtype": pred.dtype.str, "n_pred": int(pred.shape[0]), "info": dict(info),
                "rf_calls": rf_calls, "secs": round(float(secs), 2), "spec": self.base,
                "written_utc": pd.Timestamp.now(tz="UTC").isoformat()})
            return True
        except Exception as ex:
            self._save_error(f"{name} refit {k + 1}", ex)
            return False

    def load_refit(self, name, k, digest, rec):
        if not self.resume or digest is None:
            return None
        pj = self._p(self.resume, name, f"refit_{k:02d}.json")
        if not os.path.exists(pj):
            return None
        try:
            with open(pj) as fh:
                m = json.load(fh)
            why = self._mismatch(m.get("spec") or {}, self.base, ("window", "trees", "sklearn", "read_end"))
            if m.get("kind") != "refit" or m.get("name") != name or m.get("k") != k:
                why.append("not this refit's record (kind, name or position)")
            if m.get("input_sha256") != digest:
                why.append("inputs differ (sha256 of the training, validation and prediction arrays)")
            pn = self._p(self.resume, name, str(m.get("pred_file")))
            if not why and E.sha256_file(pn) != m.get("pred_sha256"):
                why.append("prediction file sha256 differs from its record")
            pred = None if why else np.load(pn, allow_pickle=False)
            if pred is not None and (pred.dtype.str != m.get("pred_dtype") or pred.ndim != 1
                                     or pred.shape[0] != m.get("n_pred")):
                why.append("prediction dtype or length differs from its record")
            if why:
                rec["rejected"].append({"part": f"refit {k + 1}", "why": why})
                return None
            return pred, dict(m["info"]), list(m.get("rf_calls") or [])
        except Exception as ex:
            rec["rejected"].append({"part": f"refit {k + 1}", "why": [f"{type(ex).__name__}: {ex}"]})
            return None

    # ---- one whole walk-forward
    def save_walk_forward(self, name, res, spec, rf_calls, secs) -> bool:
        if not self.dir or spec.get("input_sha256") is None:
            return False
        try:
            frame = pd.DataFrame({k: res[k].to_numpy() for k in res.columns})
            sha = _write_parquet_durable(self._p(self.dir, name, "walk_forward.parquet"), frame)
            _write_json_durable(self._p(self.dir, name, "walk_forward.json"), {
                "kind": "walk_forward", "name": name, "complete": True, "spec": spec, "rows": int(len(frame)),
                "columns": [str(x) for x in frame.columns], "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
                "parquet_sha256": sha, "infos": list(res.attrs.get("infos", [])), "rf_calls": rf_calls,
                "secs": round(float(secs), 1), "written_utc": pd.Timestamp.now(tz="UTC").isoformat()})
            return True
        except Exception as ex:
            self._save_error(f"{name} walk-forward", ex)
            return False

    def load_walk_forward(self, name, spec, df, rec):
        if not self.resume or spec.get("input_sha256") is None:
            return None
        pj = self._p(self.resume, name, "walk_forward.json")
        if not os.path.exists(pj):
            return None
        try:
            with open(pj) as fh:
                m = json.load(fh)
            why = self._mismatch(m.get("spec") or {}, spec, ("window", "trees", "sklearn", "read_end", "max_refits", "h",
                                                             "kw", "refits", "last", "fcols", "input_sha256"))
            if m.get("kind") != "walk_forward" or m.get("name") != name or m.get("complete") is not True:
                why.append("not a complete record of this walk-forward")
            pp = self._p(self.resume, name, "walk_forward.parquet")
            if not why and E.sha256_file(pp) != m.get("parquet_sha256"):
                why.append("parquet sha256 differs from its record")
            if not why:
                res = pd.read_parquet(pp)
                infos = list(m.get("infos") or [])
                # the rows the frozen walk_forward returns: per refit fitted, the frame's rows with r <= i < next refit
                I, J = df["i"].to_numpy(), df["j"].to_numpy()
                refits, last = list(spec["refits"]), int(spec["last"])
                ei, ej, er = [], [], []
                for inf in infos:
                    r = int(inf["refit_close"])
                    kk = refits.index(r)
                    nxt = refits[kk + 1] if kk + 1 < len(refits) else last + 1
                    pr = (I >= r) & (I < nxt)
                    ei.append(I[pr])
                    ej.append(J[pr])
                    er.append(np.full(int(pr.sum()), r))
                ok = (bool(infos) and len(res) == m.get("rows") and [str(x) for x in res.columns] == m.get("columns")
                      and {"i", "j", "pred", "refit"} <= set(res.columns))
                ok = ok and (np.array_equal(res["i"].to_numpy(), np.concatenate(ei))
                             and np.array_equal(res["j"].to_numpy(), np.concatenate(ej))
                             and np.array_equal(res["refit"].to_numpy(), np.concatenate(er))
                             and bool(np.isfinite(res["pred"].to_numpy(float)).all()))
                if not ok:
                    why.append("rows differ from the frame's prediction rows at the recorded refits, or a prediction "
                               "is not finite")
            if why:
                rec["rejected"].append({"part": "walk-forward", "why": why})
                return None
            res.attrs["infos"] = infos
            return res, m
        except Exception as ex:
            rec["rejected"].append({"part": "walk-forward", "why": [f"{type(ex).__name__}: {ex}"]})
            return None

    # ---- the redirect body: read back, or fit (each refit saved as it is fitted), then save the whole result
    def walk_forward(self, wf, c_, df, fcols, h, fit_predict, name, **kw):
        t0 = time.time()
        spec = dict(self.base, name=name, h=int(h), kw={str(k): v for k, v in kw.items()},
                    refits=[int(x) for x in c_.refits], last=int(c_.last), fcols=[str(x) for x in fcols])
        try:
            spec["input_sha256"] = _digest_frame(df, ["i", "j"] + list(fcols) + (["y"] if "y" in df.columns else []))
        except Exception as ex:
            spec["input_sha256"] = None
            self._save_error(f"{name} input digest", ex)
        rec = {"source": "fitted", "refits": len(spec["refits"]), "whole_walk_forward_read_back": False,
               "refits_read_back": [], "refits_fitted": [], "rejected": []}
        self.record["walk_forwards"][name] = rec
        got = self.load_walk_forward(name, spec, df, rec)
        if got is not None:
            res, m = got
            calls = list(m.get("rf_calls") or [])
            self.loaded_calls += calls
            rec.update({"source": "checkpoint: whole walk-forward read back (no refit)",
                        "whole_walk_forward_read_back": True, "refits_read_back": list(range(1, len(m["infos"]) + 1)),
                        "rows": int(len(res)), "forests_in_checkpoint": len(calls), "secs_at_checkpoint": m.get("secs"),
                        "written_utc_at_checkpoint": m.get("written_utc")})
            log(f"{name}: walk-forward read back from {_rel(self.resume)}: {len(m['infos'])} refits, {len(res)} rows "
                "(no refit)")
            if self.dir and os.path.realpath(self.dir) != os.path.realpath(self.resume):
                rec["saved"] = self.save_walk_forward(name, res, spec, calls, m.get("secs") or 0.0)
            rec["seconds"] = round(time.time() - t0, 1)
            return res
        state = {"k": 0, "calls": {}}

        def fp(Xf, yf, Xv, yv, Xp):
            k = state["k"]
            state["k"] += 1
            try:
                dig = _digest_arrays(Xf, yf, Xv, yv, Xp)
            except Exception as ex:
                dig = None
                self._save_error(f"{name} refit {k + 1} input digest", ex)
            back = self.load_refit(name, k, dig, rec)
            if back is not None:
                pred, info, calls = back
                state["calls"][k] = calls
                self.loaded_calls += calls
                rec["refits_read_back"].append(k + 1)
                log(f"{name} refit {k + 1}: read back from {_rel(self.resume)} (no refit)")
                return pred, info
            n0, t1 = len(self.calls), time.time()
            pred, info = fit_predict(Xf, yf, Xv, yv, Xp)
            state["calls"][k] = [dict(x) for x in self.calls[n0:]]
            rec["refits_fitted"].append(k + 1)
            self.save_refit(name, k, dig, pred, info, state["calls"][k], time.time() - t1)
            return pred, info

        res = wf(c_, df, fcols, h, fp, name, **kw)
        calls = [x for kk in sorted(state["calls"]) for x in state["calls"][kk]]
        rec["source"] = ("fitted" if not rec["refits_read_back"] else
                         "checkpoint: every refit read back (no refit)" if not rec["refits_fitted"] else
                         "mixed: refits read back from the checkpoint + refits fitted")
        rec["rows"] = int(len(res))
        rec["saved"] = self.save_walk_forward(name, res, spec, calls, time.time() - t0)
        rec["seconds"] = round(time.time() - t0, 1)
        return res


def run_forests(c, n_trees: int, n_jobs: int, max_refits: int | None = None, ckpt_dir: str | None = None,
                resume_dir: str | None = None, runner_sha: str | None = None) -> dict:
    """ml_more.run_m03(c, n_trees) unchanged, under the redirects listed in the module docstring, with the forest
    checkpoint around ml_common.walk_forward (written to ckpt_dir; read back from resume_dir). Returns the base path it
    computed (daily), the frames it built (targets, forecasts), its meta (per-refit info of both forests and the pooled
    out-of-sample R^2 of the return forecast vs zero), a record of every forest constructed or read back, the
    checkpoint record and the errors of the report-only steps."""
    import sklearn
    import sklearn.ensemble as SKE
    RF = SKE.RandomForestRegressor
    calls, cap, tail_errors = [], {}, []
    orig = {k: getattr(U, k) for k in ("summarize", "write_outputs", "targets_frame", "walk_forward", "r2_kill")}
    guard = c.panel.info.get("guard") or {}
    ck = ForestCheckpoint(ckpt_dir, resume_dir, {
        "window": c.window, "trees": int(n_trees), "max_refits": None if max_refits is None else int(max_refits),
        "sklearn": sklearn.__version__, "read_end": guard.get("end"), "runner": RUNNER_REL, "runner_sha256": runner_sha,
        "n_jobs_used": int(n_jobs)}, calls)

    def rf_factory(*a, **kw):
        calls.append(dict(kw))
        kw = dict(kw)
        kw["n_jobs"] = int(n_jobs)
        return RF(*a, **kw)

    def targets_frame_by_date(*a, **kw):
        df = orig["targets_frame"](*a, **kw)
        df["window"] = np.where(pd.to_datetime(df["date"]) <= E.DEV_END, "DEV", "HOLDOUT")
        return df

    def capture_outputs(c_, vid, daily, summary, frames, meta, extra=None):
        cap.update({"vid": vid, "daily": daily, "summary": summary, "frames": frames, "meta": meta, "extra": extra})
        return f"{vid}: captured by {RUNNER_REL}"

    def report_only(fn, step):
        def f(*a, **kw):
            try:
                return fn(*a, **kw)
            except Exception as ex:
                tail_errors.append({"step": step, "error": f"{type(ex).__name__}: {ex}",
                                    "traceback": traceback.format_exc()[-2000:]})
                log(f"ERROR in {step} inside run_m03 (report only: recorded, the run continues): {type(ex).__name__}: {ex}")
                return {"error": f"{type(ex).__name__}: {ex}"}
        return f

    def walk_forward_ckpt(c_, df, fcols, h, fit_predict, name, **kw):
        saved = (c_.refits, c_.last)
        try:
            if max_refits is not None:
                k = int(max_refits)
                c_.refits = list(saved[0][:k])
                c_.last = int(saved[0][k]) - 1 if k < len(saved[0]) else saved[1]
            return ck.walk_forward(orig["walk_forward"], c_, df, fcols, h, fit_predict, name, **kw)
        finally:
            c_.refits, c_.last = saved

    SKE.RandomForestRegressor = rf_factory
    U.summarize = report_only(summarize_no_t05, "summary (summarize_no_t05)")
    U.r2_kill = report_only(orig["r2_kill"], "r2_kill")
    U.write_outputs = capture_outputs
    U.targets_frame, U.walk_forward = targets_frame_by_date, walk_forward_ckpt
    t0 = time.time()
    try:
        ML.run_m03(c, n_trees=n_trees)
    finally:
        SKE.RandomForestRegressor = RF
        for k, v in orig.items():
            setattr(U, k, v)
    if cap.get("vid") != BASE:
        raise RuntimeError("run_m03 did not reach write_outputs")
    allc = calls + ck.loaded_calls
    keys = sorted({k for kw in allc for k in kw})
    distinct = {json.dumps({k: kw.get(k) for k in keys if k != "min_samples_leaf"}, sort_keys=True, default=str)
                for kw in allc}
    rf = {"constructed": len(calls), "constructed_in_the_checkpointed_run_read_back": len(ck.loaded_calls),
          "args_passed_by_run_m03_except_min_samples_leaf": [json.loads(s) for s in sorted(distinct)],
          "min_samples_leaf_tried": sorted({kw.get("min_samples_leaf") for kw in allc} - {None}),
          "n_jobs_used": int(n_jobs), "n_jobs_note": "run_m03 passes n_jobs 2; the redirect builds every forest with "
          "n_jobs_used (all other arguments as passed)", "sklearn": sklearn.__version__,
          "seconds": round(time.time() - t0, 1), "checkpoint": ck.summary()}
    return {"daily": cap["daily"], "frames": cap["frames"], "meta": cap["meta"], "rf": rf, "checkpoint": ck.summary(),
            "tail_errors": tail_errors}


def load_targets_from(c, variants_root: str, vid: str = BASE):
    """ml_x7.load_targets (frozen) reading <variants_root>/<vid>/targets.parquet instead of results/variants."""
    saved = U.VAR_OUT
    U.VAR_OUT = variants_root
    try:
        return X.load_targets(c, vid)
    finally:
        U.VAR_OUT = saved


def load_frozen_variant(c, src: str):
    """--targets-from: a variant folder's own frames, meta and its return forecast (wide). Tests on DEV (the frozen DEV
    variant results/variants/M03); on HOLDOUT only as the declared emergency re-run from the targets this runner wrote
    at its read (no refit), see preflight_holdout."""
    fr = {"targets": pd.read_parquet(os.path.join(src, "targets.parquet")),
          "forecasts": pd.read_parquet(os.path.join(src, "forecasts.parquet"))}
    with open(os.path.join(src, "meta.json")) as fh:
        meta = json.load(fh)
    fc = fr["forecasts"]
    mu = np.full(c.C.shape, np.nan)
    jm = {t: j for j, t in enumerate(c.names)}
    mu[c.cal.get_indexer(fc["date"]), fc["ticker"].map(jm).to_numpy()] = fc["mu_hat"].to_numpy(float)
    keep = {k: meta[k] for k in ("pool", "refits_ret", "refits_vol", "kill", "deviation") if k in meta}
    keep["source_variant"] = {"dir": src, "targets_sha256": meta.get("targets_sha256"),
                              "forecasts_sha256": meta.get("forecasts_sha256"), "engine_sha256": meta.get("engine_sha256"),
                              **{k: meta.get(k) for k in ("window", "trees", "n_jobs", "max_refits", "rf", "runner",
                                                          "runner_sha256", "read", "written_utc") if k in meta}}
    return fr, keep, mu


# =====================================================================================================
# 3. Paths and cells (stage 1)
# =====================================================================================================

def add_cash_rows(c, daily, T):
    """Next-close paths start one close later; session i0 + 1 of each run is a zero-return cash row (the sleeve has not
    bought yet). e_held of that row = the exposure bought at its close (the opening target), as in run_paths."""
    jm = {t: j for j, t in enumerate(c.names)}
    have = set(daily["ticker"].unique())
    rows = []
    for t, rl in c.runs.items():
        if t not in have:
            continue
        for k, (i0, i1) in enumerate(rl):
            e0 = T[i0, jm[t]]
            if np.isfinite(e0):
                w = E.holdings(float(e0), "frontier")
                eh = float(w[0] + 2 * w[1] - 2 * w[2])
            else:
                eh = 0.0
            rows.append({"i": i0 + 1, "date": c.cal[i0 + 1], "ticker": t, "run": k, "lr": 0.0, "cost": 0.0,
                         "turnover": 0.0, "e_held": eh, "fund_synth": False, "state": "in"})
    add = pd.DataFrame(rows)[list(daily.columns)].astype(daily.dtypes.to_dict())
    out = pd.concat([daily, add], ignore_index=True)
    return out.sort_values(["ticker", "run", "i"], kind="mergesort").reset_index(drop=True)


def next_close_path(c, T, D, x7: bool):
    """PREREG 3/12 sensitivity 'execution at the next close': every trade of the as-run policy is made one close later
    at the target decided at the earlier close. Targets, decision flags and the X7 re-entry calendar are shifted by one
    session and each run's opening trade moves from close i0 to close i0 + 1 (session i0 + 1 in cash, added back as a
    zero-return row). The X7 stop stays a resting order (K1); a run's final sale stays at its last close (forced)."""
    T1 = np.full_like(T, np.nan)
    T1[1:] = T[:-1]
    D1 = np.zeros_like(D)
    D1[1:] = D[:-1]
    M1 = np.zeros_like(c.monthly)
    M1[1:] = c.monthly[:-1]
    c1 = copy.copy(c)
    c1.runs = {t: [(i0 + 1, i1) for (i0, i1) in rl] for t, rl in c.runs.items()}
    if x7:
        d = U.run_policy(c1, T1, D1, BAND, breaker_dd=DD, breaker_cad="K1", reentry=M1)
    else:
        d = U.run_policy(c1, T1, D1, BAND)
    return add_cash_rows(c, d, T)


def fund_cells(c) -> pd.DataFrame:
    """Per (full block, run name): pit_fund = a +2x long fund on the name (letf_pairs.csv) had its stated 2x leverage
    start (engine eff_start) on or before the decision close before the block and was not closed before the block's
    first session (PREREG 2 'only names whose first +2x fund already traded at the block start'); actual_only = the
    primary fund's actual return is used (valid, not a bad bar: engine.fund_returns) on every session of the block."""
    f2 = E.fund_list(c.pairs, 2.0)
    first = f2[f2["eff_start"].notna()].sort_values("eff_start").groupby("underlying").first()
    act = {}
    for t in c.runs:
        _, use, _ = E.fund_returns(c.panel, c.pairs, t, c.fmap.get(t), 2.0, E.SYN_COST[2.0])
        act[t] = use
    rows = []
    for _, r in c.blp[c.blp["full"]].iterrows():
        s, e = int(r["s"]), int(r["e"])
        dec, d0 = c.cal[s - 1], c.cal[s]
        live = f2[f2["eff_start"].notna() & (f2["eff_start"] <= dec) & (f2["last_date"].isna() | (f2["last_date"] >= d0))]
        has = set(live["underlying"])
        for t in sorted(c.runs):
            na = int(act[t][s:e + 1].sum())
            rows.append({"block": int(r["block"]), "ticker": t, "pit_fund": t in has,
                         "first_fund": first["ticker"].get(t), "first_fund_eff_start":
                         str(first["eff_start"].get(t).date()) if t in first.index else None,
                         "primary_fund": c.fmap.get(t), "n_actual_sessions": na, "block_sessions": e - s + 1,
                         "actual_only": na == e - s + 1})
    return pd.DataFrame(rows)


COMPUTED = {   # id -> (what, files); the machine-readable list holds the ids whose files were written
    "M03": ("base path, as run (carried for comparison, outside Holm)", ["M03/daily_returns.parquet"]),
    FINALIST: ("the finalist: X7 breaker dd 0.25, cadence K1 (resting stop), re-entry at the next monthly decision",
               [f"{FINALIST}/daily_returns.parquet"]),
    "M03-X7dd25-K2": ("PREREG 12 cadence sensitivity of the finalist (K2: close-only checks)",
                      [f"{FINALIST}/sens/X7dd25-K2.parquet"]),
    "M03-X7dd25-K3": ("PREREG 12 cadence sensitivity of the finalist (K3: open and close checks)",
                      [f"{FINALIST}/sens/X7dd25-K3.parquet"]),
    f"{FINALIST} next close": ("PREREG 3/12 sensitivity: every trade one close later",
                               [f"{FINALIST}/sens/nextclose_X7dd25-K1.parquet"]),
    "M03 next close": ("comparator of the finalist's exit statistic under next-close execution (nothing selected)",
                       [f"{FINALIST}/sens/nextclose_M03.parquet"]),
    f"{FINALIST} synthetic cost 12.2%/-8.1%": ("PREREG 3/12 sensitivity (engine.SYN_COST_SENS)",
                                               [f"{FINALIST}/sens/syncost_X7dd25-K1.parquet"]),
    "M03 synthetic cost 12.2%/-8.1%": ("comparator of the finalist's exit statistic under the same cost (nothing selected)",
                                       [f"{FINALIST}/sens/syncost_M03.parquet"]),
    f"{FINALIST} point-in-time fund universe": ("statistics on (block, name) cells with pit_fund (cell filter of the "
                                                "as-run finalist, base and hold-stock paths; no new simulation)",
                                                [f"{FINALIST}/cells.parquet"]),
    f"{FINALIST} actual-fund-only": ("statistics on (block, name) cells with actual_only (cell filter of the as-run "
                                     "finalist, base and hold-stock paths; no new simulation)", [f"{FINALIST}/cells.parquet"]),
    "benchmarks": ("hold stock, hold +2x fund (primary fund, synthetic where no actual return), cash, on the same runs",
                   [f"{FINALIST}/bench/hold_stock.parquet", f"{FINALIST}/bench/hold_fund.parquet",
                    f"{FINALIST}/bench/cash.parquet"]),
}


def stage1(c, args, out: str, run: dict) -> dict:
    """Forests (or targets read back), then every path, each written as soon as it exists. The base, the finalist and
    the benchmarks are required; a failure in any other path is recorded and the rest continues."""
    fdir = os.path.join(out, FINALIST)
    rec = {"computed": [], "files": {}, "errors": []}
    t0 = time.time()
    read_back = None
    if args.targets_from:
        frames, meta, mu21 = load_frozen_variant(c, args.targets_from)
        try:                                              # report only (PREREG 6 kill rules are DEV-only)
            meta["kill_recomputed_here"] = U.r2_kill(c, mu21, 21)
        except Exception as ex:
            meta["kill_recomputed_here"] = {"error": f"{type(ex).__name__}: {ex}"}
            rec["errors"].append({"id": "r2_kill (report only)", "error": f"{type(ex).__name__}: {ex}",
                                  "traceback": traceback.format_exc()[-2000:]})
            log(f"ERROR in r2_kill (report only: recorded, the run continues): {type(ex).__name__}: {ex}")
        daily_mem = None
        rf = meta["source_variant"].get("rf") or {"skipped": f"--targets-from {args.targets_from}"}
        rf = dict(rf, targets_from=args.targets_from)
    else:
        ckdir = os.path.join(out, CKPT)
        log(f"forests: {args.trees} trees, n_jobs {args.n_jobs}, {len(c.refits)} refits"
            + (f" (limited to {args.max_refits})" if args.max_refits else "") + f"; checkpoint {ckdir}"
            + (f"; reading back from {args.forests_from}" if args.forests_from else ""))
        try:
            fr = run_forests(c, args.trees, args.n_jobs, args.max_refits, ckpt_dir=ckdir, resume_dir=args.forests_from,
                             runner_sha=run["runner_sha256"])
        except BaseException as ex:      # the forests saved so far stay on disk; say how to continue from them
            st = checkpoint_status(ckdir)
            log(f"ERROR: the forest stage stopped ({type(ex).__name__}: {ex}). Saved in {ckdir}: {json.dumps(st)}. To "
                f"continue without refitting what is saved, run the same command with --forests-from {ckdir}"
                + (" and --rerun-reason '<the owner's reason>' (logged as a re-run of the read)"
                   if c.window == "HOLDOUT" else ""))
            raise
        frames, meta, daily_mem, rf = fr["frames"], dict(fr["meta"]), fr["daily"], fr["rf"]
        rec["forest_checkpoint"] = fr["checkpoint"]
        for e in fr["tail_errors"]:
            rec["errors"].append({"id": f"run_m03 {e['step']} (report only)", "error": e["error"],
                                  "traceback": e["traceback"]})
        wfs = fr["checkpoint"]["walk_forwards"]
        n_back = sum(len(w["refits_read_back"]) for w in wfs.values())
        n_all = sum(len(w["refits_read_back"]) + len(w["refits_fitted"]) for w in wfs.values())
        read_back = f"{n_back} of {n_all} refits read back from {_rel(args.forests_from)}" if n_back else None
        meta["deviation"] = (f"n_estimators {args.trees}; " + ("" if args.trees == TREES else "NOT the frozen 500 (rehearsal or test); ")
                             + f"n_jobs {args.n_jobs} via a constructor redirect (random_state fixed: same trees; "
                             "only the float order of the tree average can differ)"
                             + (f"; forest checkpoint: {read_back} (no refit; same inputs by sha256)" if read_back else ""))
        log(f"forests done in {rf['seconds']}s" + (f"; {read_back}" if read_back else ""))
    meta.update({"window": c.window, "mode": run["mode"], "trees": args.trees, "n_jobs": args.n_jobs,
                 "max_refits": args.max_refits, "rf": rf, "runner": RUNNER_REL,
                 "runner_sha256": run["runner_sha256"], "read": c.panel.info.get("guard")})
    try:
        vrec = E.write_variant(out, BASE, frames, meta, c.cal, CONFIG, holdout_ok=(c.window == "HOLDOUT"))
    except Exception as ex:   # keep the forests' work for diagnosis (frames as built, NOT validated), then stop
        bad = os.path.join(out, BASE + "_unvalidated")
        try:
            for k, df in frames.items():
                save_parquet(df, os.path.join(bad, f"{k}.parquet"))
            with open(os.path.join(bad, "meta.json"), "w") as fh:
                json.dump(_clean(dict(meta, write_variant_error=f"{type(ex).__name__}: {ex}")), fh, indent=1, default=str)
            log(f"ERROR: engine.write_variant refused the frames ({type(ex).__name__}: {ex}); saved unvalidated in {bad}")
        except Exception as ex2:
            log(f"ERROR: engine.write_variant refused the frames ({ex}); saving them unvalidated also failed ({ex2})")
        raise
    rec["files"]["M03_variant"] = {k: vrec.get(k) for k in ("targets_rows", "targets_sha256", "forecasts_rows",
                                                             "forecasts_sha256")}
    rec["computed"].append({"id": "M03 forests", "what": f"return and volatility forests, {args.trees} trees, "
                            f"{len(meta.get('refits_ret', []))} + {len(meta.get('refits_vol', []))} refits"
                            + (" (targets read back, no refit)" if args.targets_from else "")
                            + (f" ({read_back}, no refit of those)" if read_back else ""),
                            "files": ["M03/targets.parquet", "M03/forecasts.parquet", "M03/meta.json"]})
    if args.max_refits is not None:
        rec["stopped"] = f"--max-refits {args.max_refits}: stopped after the forests (tests only)"
        return rec

    # targets read back from the file, as ml_x7.main does; then ml_x7's coverage step
    T, D = load_targets_from(c, out, BASE)
    runs_all = dict(c.runs)
    b_all = _bench(c)                                    # hold stock / hold fund on every member run
    st_all, fu_all = b_all["stock"], b_all["fund"]
    cov = {t: r for t, r in runs_all.items() if np.isfinite(T[:, c.names.index(t)]).any()}
    dropped = sorted(set(runs_all) - set(cov))
    if dropped:
        c.runs = cov
        del c._bench
    log(f"runs: {len(runs_all)} member names, {len(c.runs)} with a finite target (dropped {dropped})")

    def put(rel, df):
        p = os.path.join(out, rel)
        save_parquet(df, p)
        rec["files"][rel] = {"rows": int(len(df)), "sha256": E.sha256_file(p)}
        return df

    def done(cid):
        what, files = COMPUTED[cid]
        rec["computed"].append({"id": cid, "what": what, "files": files})

    # required: benchmarks, base, finalist (an exception here stops the run)
    st, fu = _bench(c)["stock"], _bench(c)["fund"]
    put(f"{FINALIST}/bench/hold_stock.parquet", st)
    put(f"{FINALIST}/bench/hold_fund.parquet", fu)
    put(f"{FINALIST}/bench/cash.parquet", E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 0.0))
    done("benchmarks")
    base = put("M03/daily_returns.parquet", U.run_policy(c, T, D, BAND))
    done("M03")
    base_match = None
    if daily_mem is not None:
        dm = daily_mem[daily_mem["ticker"].isin(list(c.runs))].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(dm, base.reset_index(drop=True), check_exact=True)
            base_match = True
        except AssertionError as ex:
            base_match = f"DIFFERENT: {str(ex)[:300]}"
    put(f"{FINALIST}/daily_returns.parquet",
        U.run_policy(c, T, D, BAND, breaker_dd=DD, breaker_cad="K1", reentry=c.monthly))
    done(FINALIST)
    log(f"base and finalist paths written ({time.time() - t0:.0f}s since stage 1 start)")

    # sensitivities: each on its own; a failure is recorded, the others still run
    jobs = [
        ("M03-X7dd25-K2", lambda: U.run_policy(c, T, D, BAND, breaker_dd=DD, breaker_cad="K2", reentry=c.monthly)),
        ("M03-X7dd25-K3", lambda: U.run_policy(c, T, D, BAND, breaker_dd=DD, breaker_cad="K3", reentry=c.monthly)),
        (f"{FINALIST} next close", lambda: next_close_path(c, T, D, x7=True)),
        ("M03 next close", lambda: next_close_path(c, T, D, x7=False)),
        (f"{FINALIST} synthetic cost 12.2%/-8.1%",
         lambda: run_policy_syn(c, T, D, BAND, E.SYN_COST_SENS, breaker_dd=DD, breaker_cad="K1", reentry=c.monthly)),
        ("M03 synthetic cost 12.2%/-8.1%", lambda: run_policy_syn(c, T, D, BAND, E.SYN_COST_SENS)),
    ]
    for cid, fn in jobs:
        try:
            put(COMPUTED[cid][1][0], fn())
            done(cid)
        except Exception as ex:
            rec["errors"].append({"id": cid, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]})
            log(f"ERROR in {cid}: {type(ex).__name__}: {ex}")
    try:
        put(f"{FINALIST}/cells.parquet", fund_cells(c))
        done(f"{FINALIST} point-in-time fund universe")
        done(f"{FINALIST} actual-fund-only")
    except Exception as ex:
        rec["errors"].append({"id": "cells", "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-2000:]})
        log(f"ERROR in cells: {type(ex).__name__}: {ex}")
    rec["computed"].append({"id": "M03-X7dd25-KM", "what": KM_NOTE, "files": []})
    log(f"paths done ({time.time() - t0:.0f}s since stage 1 start); errors {len(rec['errors'])}")

    bench_all = E.path_summary(fu_all, st_all, c.blp)
    bench_all.pop("_blocks")
    blp = c.blp.copy()
    vix_used = {}
    for _, r in blp.iterrows():             # the VIX date behind the regime of each block (close before the block)
        vd = getattr(c, "vix_dates", None)
        pos = int(vd.searchsorted(c.cal[int(r["s"]) - 1], side="right")) - 1 if vd is not None and len(vd) else -1
        vix_used[int(r["block"])] = str(vd[pos].date()) if pos >= 0 else None
    calendar = {
        "window": c.window, "mode": run["mode"], "first_block": c.first_block, "n_sessions_panel": c.n,
        "cal_first": str(c.cal[0].date()), "cal_last": str(c.cal[-1].date()), "calendar_check": c.cal_check,
        "i_open": c.i_open, "open_close": str(c.cal[c.i_open].date()), "refits": c.refits,
        "refit_dates": [str(c.cal[r].date()) for r in c.refits],
        "blp": [{"block": int(r["block"]), "s": int(r["s"]), "e": int(r["e"]), "start": str(r["start"].date()),
                 "end": str(r["end"].date()), "full": bool(r["full"])} for _, r in blp.iterrows()],
        "regime": {int(b): str(v) for b, v in c.regime.items() if b in set(blp["block"])},
        "vix_at_block_open": {int(r["block"]): float(c.vix[int(r["s"]) - 1]) for _, r in blp.iterrows()},
        "vix_date_used_at_block_open": vix_used,
        "vix_blocks_forward_filled": sorted(b for b, d in vix_used.items()
                                            if d != str(c.cal[int(blp.set_index("block").loc[b, "s"]) - 1].date())),
        "vix_record": getattr(c, "vix_record", None),
        "vix_source": c.vinfo, "read": c.panel.info.get("guard"), "panel_info": c.panel.info,
        "universe_names_with_price": len(c.names), "member_names_with_runs": len(runs_all),
        "names_with_runs_used": len(c.runs), "dropped_no_finite_target": dropped,
        "runs": {t: [[int(a), int(b)] for a, b in rl] for t, rl in c.runs.items()},
        "fmap_used": {t: c.fmap.get(t) for t in sorted(c.runs)},
        "base_from_run_m03_equals_base_from_targets_file": base_match,
        "benchmark_all_member_runs": {k: bench_all.get(k) for k in (
            "blocks", "annual_log_growth", "bench_annual_log_growth", "excess_annual", "excess_t",
            "share_sessions_fund_synthetic", "mean_names_per_block")},
    }
    write_json(os.path.join(fdir, "calendar.json"), calendar)
    return rec


# =====================================================================================================
# 4. Statistics (stage 2: from the files only)
# =====================================================================================================

KB = E.TRADING_DAYS / E.BLOCK


def _full_rows(S, daily):
    fb = S.blp[S.blp["full"]]
    ii = daily["i"].to_numpy()
    inb = np.zeros(len(daily), bool)
    for s, e in fb[["s", "e"]].to_numpy():
        inb |= (ii >= s) & (ii <= e)
    return daily[inb]


def fund_held_share(S, daily) -> dict:
    """Fix H-3 definition (code/holdout_report.py): rows of full blocks with e_held > 1 are fund-held sessions."""
    d = _full_rows(S, daily)
    held = d["e_held"].to_numpy(float) > 1.0
    return {"share_sessions_fund_held_full_blocks": float(held.mean()) if len(d) else None,
            "share_fund_held_sessions_synthetic": float(d["fund_synth"].to_numpy(bool)[held].mean()) if held.any() else None,
            "fund_held_sessions_full_blocks": int(held.sum())}


def _regime_split(S, blocks, D):
    reg = pd.Series(blocks).map(S.regime).to_numpy()
    D = np.asarray(D, float)
    out = {}
    for lab in ("calm", "volatile"):
        sel = reg == lab
        out[f"blocks_{lab}"] = int(sel.sum())
        out[f"{lab}_annual"] = float(D[sel].mean() * KB) if sel.any() else None
    return out


def path_stats(S, daily, vid) -> dict:
    """PREREG 9 suite for one path vs hold stock (and vs hold fund): summarize_no_t05 + the block series, the
    one-sided p of the block t (df = full blocks - 1) and the fund-held synthetic share."""
    s = summarize_no_t05(S, vid, daily)
    ps = E.path_summary(daily, S._bench["stock"], S.blp, S.regime)
    b = ps["_blocks"]
    df = int(s["blocks"]) - 1
    s["df"] = df
    s["excess_p_one_sided"] = E.one_sided_p(s["excess_t"], df)
    s["mean_block_excess"] = float(np.mean(b["D"]))
    s["sr_block_excess"] = float(np.mean(b["D"]) / np.std(b["D"], ddof=1)) if len(b["D"]) > 1 else None
    s["hlz_t_ge_3"] = bool(np.isfinite(s["excess_t"]) and s["excess_t"] >= 3.0)
    s["block_series"] = {"block": [int(x) for x in b["block"]], "D": b["D"], "S": b["S"], "B": b["B"],
                         "n_names": [int(x) for x in b["n_names"]],
                         "regime": [str(S.regime.get(int(x))) for x in b["block"]]}
    s.update(fund_held_share(S, daily))
    return s


def diff_stats(S, a, b) -> dict:
    """Block statistics of path a minus path b (engine.path_summary(a, b)): the exit H0 'X7 version - base'."""
    ps = E.path_summary(a, b, S.blp, S.regime)
    bl = ps.pop("_blocks")
    df = int(ps["blocks"]) - 1
    return {"blocks": ps["blocks"], "df": df, "annual": ps["excess_annual"], "mean_block": float(np.mean(bl["D"])),
            "t": ps["excess_t"], "p_one_sided": E.one_sided_p(ps["excess_t"], df), "ir": ps["ir"],
            "nw_t": ps["excess_nw_t"], "calm_annual": ps.get("excess_annual_calm"),
            "volatile_annual": ps.get("excess_annual_volatile"), "blocks_calm": ps.get("blocks_calm"),
            "blocks_volatile": ps.get("blocks_volatile"), "hlz_t_ge_3": bool(np.isfinite(ps["excess_t"]) and ps["excess_t"] >= 3),
            "block_series": {"block": [int(x) for x in bl["block"]], "D": bl["D"]}}


def main_stats(S, daily) -> dict:
    """Main statistic of a sensitivity path vs hold stock (same suite as engine.path_summary)."""
    ps = E.path_summary(daily, S._bench["stock"], S.blp, S.regime)
    bl = ps.pop("_blocks")
    df = int(ps["blocks"]) - 1
    keep = ("blocks", "annual_log_growth", "bench_annual_log_growth", "excess_annual", "excess_t", "ir", "excess_nw_t",
            "excess_annual_calm", "excess_annual_volatile", "blocks_calm", "blocks_volatile", "max_drawdown_median_run",
            "max_drawdown_worst_run", "max_drawdown_pooled", "turnover_per_year", "cost_drag_per_year",
            "share_sessions_fund_synthetic")
    out = {k: ps.get(k) for k in keep}
    out.update({"df": df, "excess_p_one_sided": E.one_sided_p(ps["excess_t"], df), "mean_block_excess": float(np.mean(bl["D"])),
                "share_sessions_out": float((daily["state"] == "out").mean()) if "state" in daily else None,
                "block_series": {"block": [int(x) for x in bl["block"]], "D": bl["D"]}})
    out.update(fund_held_share(S, daily))
    return out


def cell_stats(S, strat, bench, cells: set) -> dict:
    """engine.excess_blocks restricted to (block, ticker) cells: per-name block sums, inner merge, cross-name mean per
    full block; t over the blocks that keep at least one cell."""
    a = E.block_table(strat, S.blp).rename(columns={"lr": "S"})
    b = E.block_table(bench, S.blp).rename(columns={"lr": "B"})
    m = a.merge(b, on=["block", "ticker"], how="inner")
    full = set(int(x) for x in S.blp.loc[S.blp["full"], "block"])
    keep = np.array([(int(bb) in full) and ((int(bb), t) in cells) for bb, t in zip(m["block"], m["ticker"])], bool)
    m = m[keep].copy()
    m["D"] = m["S"] - m["B"]
    g = m.groupby("block").agg(D=("D", "mean"), S=("S", "mean"), B=("B", "mean"), n_names=("ticker", "nunique")).reset_index()
    n = len(g)
    t = E.t_stat(g["D"]) if n > 1 else float("nan")
    out = {"blocks": n, "df": n - 1, "cells": int(len(m)), "mean_names_per_block": float(g["n_names"].mean()) if n else None,
           "annual_log_growth": float(g["S"].mean() * KB) if n else None, "bench_annual": float(g["B"].mean() * KB) if n else None,
           "excess_annual": float(g["D"].mean() * KB) if n else None, "t": t, "p_one_sided": E.one_sided_p(t, n - 1),
           "ir": float(g["D"].mean() / g["D"].std(ddof=1) * math.sqrt(KB)) if n > 1 else None,
           "block_series": {"block": [int(x) for x in g["block"]], "D": g["D"].tolist(), "n_names": [int(x) for x in g["n_names"]]}}
    out.update(_regime_split(S, g["block"].tolist(), g["D"].to_numpy()))
    return out


def holm_family(m_main: dict, m_exit: dict, t10: dict, pool_pbo: float) -> tuple:
    """PREREG 10 family of 4 (Holm, one-sided), with Bonferroni, Benjamini-Hochberg, Harvey-Liu-Zhu t >= 3 and K x p
    beside it; labels by engine.label with the plan's inputs."""
    hyp = [
        {"id": f"{FINALIST}:main", "H0": "mean block excess log growth vs hold-stock <= 0", "p": m_main["p"],
         "t": m_main["t"], "df": m_main["df"], "estimate": m_main["estimate"], "episodes": m_main["blocks"],
         "source": "this run"},
        {"id": f"{FINALIST}:exit", "H0": "mean block (X7 version - base M03) <= 0", "p": m_exit["p"],
         "t": m_exit["t"], "df": m_exit["df"], "estimate": m_exit["estimate"], "episodes": m_exit["blocks"],
         "source": "this run"},
        {"id": f"{T10_ID}:main", **{k: t10["main"][k] for k in ("p", "t", "df", "estimate", "episodes")},
         "H0": "mean per-episode (trade - its 20 C3 entries) <= 0", "source": t10["source"]},
        {"id": f"{T10_ID}:exit", **{k: t10["exit"][k] for k in ("p", "t", "df", "estimate", "episodes")},
         "H0": "mean per-episode (trade - its C1) <= 0", "source": t10["source"]},
    ]
    p = np.array([h["p"] if (h["p"] is not None and np.isfinite(h["p"])) else 1.0 for h in hyp], float)
    holm4, bh4, bon4 = E.holm(p), E.benjamini_hochberg(p), E.bonferroni(p)
    for k, h in enumerate(hyp):
        bar = E.one_sided_p(2.0, h["df"])
        h.update({"p_used": float(p[k]), "holm_4": float(holm4[k]), "bh_4": float(bh4[k]),
                  "bonferroni_4": float(bon4[k]), "allK_292xp_amendment1": float(min(1.0, K_AMENDED * p[k])),
                  "allK_285xp_plan_info": float(min(1.0, K_PLAN * p[k])),
                  "hlz_t_ge_3": bool(h["t"] is not None and np.isfinite(h["t"]) and h["t"] >= 3.0),
                  "bar_p_t2": bar, "holm_clears_bar": bool(holm4[k] <= bar)})
        if h["id"].startswith(FINALIST):
            h["label"] = E.label(h["estimate"], h["holm_4"], h["df"], h["episodes"], extra_ok=(pool_pbo <= 0.5),
                                 contaminated=False)
            h["label_inputs"] = {"min_full_blocks": 12, "full_blocks": h["episodes"], "pool_pbo": pool_pbo,
                                 "pool_pbo_ok": pool_pbo <= 0.5, "r1_contaminated": False}
        else:
            ok = t10["G_own_session"] > 0 and t10["pool_pbo"] <= 0.5
            h["label"] = E.label(h["estimate"], h["holm_4"], h["df"], h["episodes"], extra_ok=ok, contaminated=True)
            h["label_inputs"] = {"G_own_session": t10["G_own_session"], "pool_pbo": t10["pool_pbo"],
                                 "r1_contaminated": True, "note": "same inputs as code/holdout_report.py"}
    order = np.argsort(p)
    needed = [{"rank": r + 1, "id": hyp[i]["id"], "raw_p_needed": E.one_sided_p(2.0, hyp[i]["df"]) / (len(p) - r)}
              for r, i in enumerate(order)]
    return hyp, needed


def one_stock(S, x7, base, fin) -> dict:
    one = fin["one_stock"]
    st, fu = S._bench["stock"], S._bench["fund"]
    per = {}
    for u in NAMED:
        du = x7[x7["ticker"] == u]
        if du.empty:
            per[u] = "no member run in this window"
            continue
        su, fuu, bu = st[st["ticker"] == u], fu[fu["ticker"] == u], base[base["ticker"] == u]
        s = E.path_summary(du, su, S.blp, S.regime, bench_fund=fuu)
        b = s.pop("_blocks")
        sb = E.path_summary(bu, su, S.blp)
        sb.pop("_blocks")
        df = int(s["blocks"]) - 1
        dev = one["candidates"].get(u, {})
        per[u] = {"fund": dev.get("fund"), "blocks": s["blocks"], "annual_log_growth": s["annual_log_growth"],
                  "hold_stock_annual": s["bench_annual_log_growth"], "excess_vs_stock_annual": s["excess_annual"],
                  "excess_t": s["excess_t"], "excess_p_one_sided_info": E.one_sided_p(s["excess_t"], df),
                  "ir": s["ir"], "excess_vs_fund_annual": s.get("excess_vs_fund_annual"),
                  "sharpe_blocks": s["sharpe_blocks"], "max_drawdown_worst_run": s["max_drawdown_worst_run"],
                  "turnover_per_year": s["turnover_per_year"],
                  "share_all_sessions_fund_synthetic": s.get("share_sessions_fund_synthetic"),
                  **fund_held_share(S, du),
                  "calm_annual": s.get("excess_annual_calm"), "volatile_annual": s.get("excess_annual_volatile"),
                  "base_M03_excess_vs_stock_annual": sb["excess_annual"], "base_M03_excess_t": sb["excess_t"],
                  "block_series": {"block": [int(x) for x in b["block"]], "D": b["D"], "S": b["S"], "B": b["B"]},
                  "per_10000_end_value_over_member_full_blocks": {
                      "finalist": round(10000.0 * math.exp(float(np.sum(b["S"]))), 0),
                      "hold_stock": round(10000.0 * math.exp(float(np.sum(b["B"]))), 0)},
                  "dev_from_FINALISTS": {k: dev.get(k) for k in ("blocks", "excess_annual", "t", "ir")}}
    pk = one.get("pick")
    conf = per.get(pk)
    return {"rule": "PREREG 13: the DEV pick's per-name excess vs hold-stock > 0, with its t over the full blocks "
                    "(one name: a confirmation, not a test)", "pick": pk, "under": one.get("under"),
            "confirmation": ({"pick": pk, "excess_vs_stock_annual": conf["excess_vs_stock_annual"], "t": conf["excess_t"],
                              "blocks": conf["blocks"], "confirmed": bool(conf["excess_vs_stock_annual"] is not None
                                                                         and conf["excess_vs_stock_annual"] > 0)}
                             if isinstance(conf, dict) else {"pick": pk, "confirmed": None, "why": str(conf)}),
            "per_name": per, "selection_bias": "best of 3 names under the best finalist on DEV (winner's curse)"}


def stage2(out: str, run: dict) -> int:
    fdir = os.path.join(out, FINALIST)
    with open(os.path.join(fdir, "calendar.json")) as fh:
        cal = json.load(fh)
    window, mode = cal["window"], cal["mode"]
    rehearsal = window != "HOLDOUT"
    blp = pd.DataFrame(cal["blp"])
    blp["start"] = pd.to_datetime(blp["start"])
    blp["end"] = pd.to_datetime(blp["end"])
    S = U.Ctx()
    S.blp = blp
    S.regime = pd.Series({int(k): v for k, v in cal["regime"].items()})
    rd = lambda rel: pd.read_parquet(os.path.join(out, rel))
    st, fu, ca = rd(f"{FINALIST}/bench/hold_stock.parquet"), rd(f"{FINALIST}/bench/hold_fund.parquet"), \
        rd(f"{FINALIST}/bench/cash.parquet")
    S._bench = {"stock": st, "fund": fu}
    base, x7 = rd("M03/daily_returns.parquet"), rd(f"{FINALIST}/daily_returns.parquet")
    with open(os.path.join(out, BASE, "meta.json")) as fh:
        vmeta = json.load(fh)
    with open(FINALISTS) as fh:
        fin = json.load(fh)
    pf = [f for f in fin["path_finalists"] if f["id"] == FINALIST][0]
    pool_pbo = float(pf["pool_pbo"])
    res = {"mode": mode, "window": window,
           "label": ("REHEARSAL on DEV: exercises the code; these are NOT HOLDOUT results" if rehearsal
                     else "HOLDOUT 2025-07-01..2026-11-27, one read of the pre-declared finalist"),
           "finalist": FINALIST, "base": BASE, "read": cal.get("read"), "run": run,
           "calendar": {k: cal.get(k) for k in ("first_block", "cal_first", "cal_last", "open_close", "refit_dates",
                                                 "calendar_check", "regime", "vix_at_block_open", "vix_source",
                                                 "vix_record", "vix_date_used_at_block_open", "vix_blocks_forward_filled",
                                                 "universe_names_with_price", "member_names_with_runs",
                                                 "names_with_runs_used", "dropped_no_finite_target",
                                                 "base_from_run_m03_equals_base_from_targets_file")},
           "errors": []}
    comp_path = os.path.join(out, "m03_computed.json")
    if os.path.exists(comp_path):
        with open(comp_path) as fh:
            comp = json.load(fh)
        for e in comp.get("errors") or []:
            res["errors"].append({"section": f"stage1.{e.get('id')}", "error": e.get("error"),
                                  "traceback": e.get("traceback")})
    res["calendar"]["full_blocks"] = int(blp["full"].sum())
    res["calendar"]["partial_block_sessions"] = int((blp["e"] - blp["s"] + 1)[~blp["full"]].sum())
    fullb = blp.loc[blp["full"], "block"].tolist()
    res["calendar"]["calm_full_blocks"] = int(sum(S.regime.get(b) == "calm" for b in fullb))
    res["calendar"]["volatile_full_blocks"] = int(sum(S.regime.get(b) == "volatile" for b in fullb))

    def section(name, fn):
        try:
            res[name] = fn()
        except Exception as ex:  # keep going: every other section is still written
            res[name] = {"error": f"{type(ex).__name__}: {ex}"}
            res["errors"].append({"section": name, "error": f"{type(ex).__name__}: {ex}",
                                  "traceback": traceback.format_exc()[-2000:]})
            log(f"ERROR in {name}: {type(ex).__name__}: {ex}")

    def bench():
        fs = E.path_summary(fu, st, S.blp, S.regime)
        fs.pop("_blocks")
        cs = E.path_summary(ca, st, S.blp)
        cs.pop("_blocks")
        return {"names": int(st["ticker"].nunique()), "hold_stock_annual": fs["bench_annual_log_growth"],
                "hold_fund_annual": fs["annual_log_growth"], "fund_minus_stock_annual": fs["excess_annual"],
                "fund_minus_stock_t": fs["excess_t"], "fund_minus_stock_calm": fs.get("excess_annual_calm"),
                "fund_minus_stock_volatile": fs.get("excess_annual_volatile"),
                "hold_fund_share_sessions_synthetic": fs.get("share_sessions_fund_synthetic"),
                "cash_annual": cs["annual_log_growth"], "cash_max_abs_daily_lr": float(ca["lr"].abs().max()),
                "blocks": fs["blocks"]}

    def consistency():
        ba = cal["benchmark_all_member_runs"]
        if window == "HOLDOUT":
            with open(HO_BENCH) as fh:
                ref = json.load(fh)
            pairs = {"full_blocks": (int(blp["full"].sum()), ref["full_blocks"]),
                     "names_with_runs": (cal["member_names_with_runs"], ref["names_with_runs"]),
                     "hold_stock_annual": (ba["bench_annual_log_growth"], ref["pool_hold_stock_annual"]),
                     "hold_fund_annual": (ba["annual_log_growth"], ref["pool_hold_fund_annual"]),
                     "fund_minus_stock_t": (ba["excess_t"], ref["pool_fund_minus_stock_t"]),
                     "share_fund_sessions_synthetic": (ba["share_sessions_fund_synthetic"], ref["share_fund_sessions_synthetic"])}
            src = "results/holdout/benchmarks_holdout.json (code/holdout_benchmarks.py, read 2026-12-15 22:30 UTC)"
        else:
            with open(DEV_BENCH) as fh:
                ref = json.load(fh)["pools"]["M"]
            f = ref["hold_fund_minus_hold_stock"]
            pairs = {"full_blocks": (int(blp["full"].sum()), f["blocks"]),
                     "names_with_runs": (cal["member_names_with_runs"], ref["names"]),
                     "hold_stock_annual": (ba["bench_annual_log_growth"], f["bench_annual_log_growth"]),
                     "hold_fund_annual": (ba["annual_log_growth"], f["annual_log_growth"]),
                     "fund_minus_stock_t": (ba["excess_t"], f["excess_t"]),
                     "share_fund_sessions_synthetic": (ba["share_sessions_fund_synthetic"], f["share_sessions_fund_synthetic"])}
            src = "results/benchmarks_dev.json pools.M (engine.py benchmarks)"
        rows = {k: {"this_run": a, "on_file": b, "match": bool(a == b or (isinstance(a, float) and abs(a - b) < 1e-12))}
                for k, (a, b) in pairs.items()}
        return {"reference": src, "all_match": all(r["match"] for r in rows.values()), "items": rows}

    section("benchmarks", bench)
    section("benchmark_consistency", consistency)
    section("base_M03", lambda: path_stats(S, base, BASE))
    section("finalist_" + FINALIST, lambda: path_stats(S, x7, FINALIST))
    section("exit_X7_minus_base", lambda: diff_stats(S, x7, base))

    def forests():
        rk = vmeta.get("kill_recomputed_here") or vmeta.get("kill") or {}
        r2 = {k: rk.get(k) for k in ("oos_r2_vs_zero", "boot90", "n", "corr_forecast_label")}
        r2["note"] = ("report only (PREREG 6 kill rules are DEV-only): pooled R^2 of the 21-session return forecast vs "
                      "the zero forecast, ml_common.r2_kill's definition: every name with a forecast, sessions from the "
                      "pool's opening close whose label ends inside the window; 90% interval by a circular 21-session "
                      "block bootstrap")
        keep = ("refit_date", "refit_close", "leaf", "val_mse", "val_mse_zero", "n_fit", "n_val", "n_pred", "span", "secs")
        return {"oos_r2_return_forecast": r2,
                "refits_ret": [{k: r.get(k) for k in keep} for r in vmeta.get("refits_ret", [])],
                "refits_vol": [{k: r.get(k) for k in keep} for r in vmeta.get("refits_vol", [])],
                "rf": vmeta.get("rf"), "trees": vmeta.get("trees"), "n_jobs": vmeta.get("n_jobs"),
                "deviation": vmeta.get("deviation"), "targets_sha256": vmeta.get("targets_sha256"),
                "forecasts_sha256": vmeta.get("forecasts_sha256")}

    section("forests", forests)

    def holm():
        fkey = "finalist_" + FINALIST
        f, ex = res[fkey], res["exit_X7_minus_base"]
        m_main = {"p": f["excess_p_one_sided"], "t": f["excess_t"], "df": f["df"], "estimate": f["mean_block_excess"],
                  "blocks": f["blocks"]}
        m_exit = {"p": ex["p_one_sided"], "t": ex["t"], "df": ex["df"], "estimate": ex["mean_block"], "blocks": ex["blocks"]}
        hyp, needed = holm_family(m_main, m_exit, read_t10_hypotheses(), pool_pbo)
        return {"family": hyp, "raw_p_needed_by_rank": needed, "pool_pbo_M_paths": pool_pbo,
                "note": ("REHEARSAL: the M03 entries are DEV numbers (df 14) beside T10's HOLDOUT p-values; "
                         "meaningless as a test, run only to exercise the code") if rehearsal else
                        "declared family of 4 (FINALISTS.json hypotheses); one-sided; labels by engine.label"}

    section("holm", holm)
    if isinstance(res.get("holm"), dict) and "family" in res["holm"]:
        res["labels"] = {h["id"]: h["label"] for h in res["holm"]["family"]}

    def sensitivities():
        """Each sensitivity on its own: a missing file (stage-1 error) or an exception is recorded in its entry."""
        sv = {}

        def one(key, fn):
            try:
                sv[key] = fn()
            except Exception as ex:
                sv[key] = {"error": f"{type(ex).__name__}: {ex}"}
                res["errors"].append({"section": f"sensitivities.{key}", "error": f"{type(ex).__name__}: {ex}",
                                      "traceback": traceback.format_exc()[-2000:]})
                log(f"ERROR in sensitivities.{key}: {type(ex).__name__}: {ex}")

        def cadence(cad):
            p = rd(f"{FINALIST}/sens/X7dd25-{cad}.parquet")
            return {"id": f"M03-X7dd25-{cad}", "main": main_stats(S, p), "exit": diff_stats(S, p, base)}

        def next_close():
            ncx, ncb = rd(f"{FINALIST}/sens/nextclose_X7dd25-K1.parquet"), rd(f"{FINALIST}/sens/nextclose_M03.parquet")
            return {"main": main_stats(S, ncx), "exit": diff_stats(S, ncx, ncb), "base_main": main_stats(S, ncb),
                    "definition": next_close_path.__doc__.strip()}

        def syn_cost():
            syx, syb = rd(f"{FINALIST}/sens/syncost_X7dd25-K1.parquet"), rd(f"{FINALIST}/sens/syncost_M03.parquet")
            return {"main": main_stats(S, syx), "exit": diff_stats(S, syx, syb), "base_main": main_stats(S, syb),
                    "syn_cost": E.SYN_COST_SENS}

        def cell_filter(col):
            cells = rd(f"{FINALIST}/cells.parquet")
            allc = set(zip(cells["block"].astype(int), cells["ticker"]))
            cs = set(zip(cells.loc[cells[col], "block"].astype(int), cells.loc[cells[col], "ticker"]))
            return {"main": cell_stats(S, x7, st, cs), "exit": cell_stats(S, x7, base, cs),
                    "base_main": cell_stats(S, base, st, cs), "cells_kept_of_run_name_blocks": [len(cs), len(allc)],
                    "definition": fund_cells.__doc__.strip()}

        def self_check():
            cells = rd(f"{FINALIST}/cells.parquet")
            allc = set(zip(cells["block"].astype(int), cells["ticker"]))
            return {"excess_annual": [cell_stats(S, x7, st, allc)["excess_annual"],
                                      res["finalist_" + FINALIST]["excess_annual"]]}

        one("cadence_K2", lambda: cadence("K2"))
        one("cadence_K3", lambda: cadence("K3"))
        sv["cadence_KM"] = KM_NOTE
        one("next_close", next_close)
        one("synthetic_cost_12.2_-8.1", syn_cost)
        one("point_in_time_fund_universe", lambda: cell_filter("pit_fund"))
        one("actual_fund_only", lambda: cell_filter("actual_only"))
        one("self_check_all_cells_equals_path_summary", self_check)
        return sv

    section("sensitivities", sensitivities)
    section("one_stock", lambda: one_stock(S, x7, base, fin))
    if os.path.exists(os.path.join(out, "m03_computed.json")):
        with open(os.path.join(out, "m03_computed.json")) as fh:
            res["computed"] = json.load(fh)
    res["deviations"] = DEVIATIONS
    write_json(os.path.join(out, "m03_holdout.json"), res)
    try:
        if isinstance(res.get("holm"), dict) and "family" in res["holm"]:
            pd.DataFrame([{k: v for k, v in h.items() if k != "label_inputs"} for h in res["holm"]["family"]]).to_csv(
                os.path.join(out, "m03_holm_family.csv"), index=False)
    except Exception as ex:
        res["errors"].append({"section": "m03_holm_family.csv", "error": f"{type(ex).__name__}: {ex}"})
    txt = summary_text(res)
    with open(os.path.join(out, "m03_holdout_summary.txt"), "w") as fh:
        fh.write(txt)
    print(txt, flush=True)
    return len(res["errors"])


def _f(x, nd=4, pct=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x * 100:+.1f}%" if pct else f"{x:.{nd}f}"


def summary_text(r) -> str:
    """Short text summary. Every line is built on its own: a missing or failed section gives an 'unavailable' line,
    never an exception (the JSON is the record; this text only summarizes it)."""
    L = []

    def line(fn, what):
        try:
            x = fn()
            if x:
                L.append(x)
        except Exception as ex:
            L.append(f"{what}: unavailable ({type(ex).__name__}: {ex})")

    if r.get("window") != "HOLDOUT":
        L.append("REHEARSAL (DEV only) - not a HOLDOUT result; numbers exercise the code.")
    line(lambda: f"{FINALIST} {r['label']}. Read: {json.dumps(r.get('read'))}", "header")
    cal = r.get("calendar", {})
    line(lambda: f"Blocks: {cal['full_blocks']} full ({cal['calm_full_blocks']} calm / {cal['volatile_full_blocks']} "
                 f"volatile) + {cal['partial_block_sessions']}-session partial; names with runs "
                 f"{cal['names_with_runs_used']}; opening close {cal['open_close']}; calendar as planned: "
                 f"{(cal.get('calendar_check') or {}).get('match')}.", "calendar")
    line(lambda: f"VIX (regime: close < 20 at the close before each block): {(cal.get('vix_source') or {}).get('source')}; "
                 f"used through {(cal.get('vix_record') or {}).get('used_through')} (stale: "
                 f"{(cal.get('vix_record') or {}).get('stale')}); blocks whose VIX was carried forward from an earlier "
                 f"date: {cal.get('vix_blocks_forward_filled')}.", "VIX")
    b = r.get("benchmarks", {})
    line(lambda: f"Benchmarks (log growth / yr): hold stock {_f(b['hold_stock_annual'], pct=True)}, hold +2x fund "
                 f"{_f(b['hold_fund_annual'], pct=True)} (fund-stock t {_f(b['fund_minus_stock_t'], 2)}), cash "
                 f"{_f(b['cash_annual'], pct=True)}; consistency with the file on record: "
                 f"{r.get('benchmark_consistency', {}).get('all_match')}", "benchmarks")
    for key, nm in (("finalist_" + FINALIST, FINALIST), ("base_M03", "M03 base")):
        s = r.get(key, {})
        line(lambda s=s, nm=nm: (
            f"{nm}: log growth {_f(s['annual_log_growth'], pct=True)} / yr vs hold stock "
            f"{_f(s['bench_annual_log_growth'], pct=True)}: excess {_f(s['excess_annual'], pct=True)} (block t "
            f"{_f(s['excess_t'], 2)}, df {s['df']}, one-sided p {_f(s['excess_p_one_sided'], 3)}, NW t "
            f"{_f(s['excess_nw_t'], 2)}, IR {_f(s['ir'], 2)}); calm {_f(s.get('excess_annual_calm'), pct=True)} / "
            f"volatile {_f(s.get('excess_annual_volatile'), pct=True)}; vs hold fund "
            f"{_f(s.get('excess_vs_fund_annual'), pct=True)}; Sharpe {_f(s['sharpe_blocks'].get('sr'), 2)} (Lo SE "
            f"{_f(s['sharpe_blocks'].get('se'), 2)}); max DD median/worst run {_f(s['max_drawdown_median_run'], 3)}/"
            f"{_f(s['max_drawdown_worst_run'], 3)}; turnover {_f(s['turnover_per_year'], 2)}/yr, cost drag "
            f"{_f(s['cost_drag_per_year'], 4)}/yr; synthetic fund sessions {_f(s.get('share_sessions_fund_synthetic'), 3)} "
            f"of all, {_f(s.get('share_fund_held_sessions_synthetic'), 3)} of fund-held"), nm)
    ex = r.get("exit_X7_minus_base", {})
    line(lambda: f"Exit (X7 - base): {_f(ex['annual'], pct=True)} / yr, t {_f(ex['t'], 2)}, one-sided p "
                 f"{_f(ex['p_one_sided'], 3)}", "exit")
    h = r.get("holm", {})
    line(lambda: "Holm family of 4: " + "; ".join(
        f"{x['id']} p {_f(x['p_used'], 4)} Holm {_f(x['holm_4'], 4)} BH {_f(x['bh_4'], 4)} "
        f"292xp {_f(x['allK_292xp_amendment1'], 3)} -> {x['label']}" for x in h["family"]), "Holm family")
    sv = r.get("sensitivities", {})
    parts = []
    for k in ("cadence_K2", "cadence_K3", "next_close", "synthetic_cost_12.2_-8.1", "point_in_time_fund_universe",
              "actual_fund_only"):
        try:
            m, e = sv[k]["main"], sv[k]["exit"]
            if k in ("point_in_time_fund_universe", "actual_fund_only"):
                parts.append(f"{k}: {_f(m['excess_annual'], pct=True)} (t {_f(m['t'], 2)}, {m['blocks']} blocks, "
                             f"{_f(m['mean_names_per_block'], 1)} names/block), exit {_f(e['excess_annual'], pct=True)}")
            else:
                parts.append(f"{k}: {_f(m['excess_annual'], pct=True)} (t {_f(m['excess_t'], 2)}), exit "
                             f"{_f(e['annual'], pct=True)}")
        except Exception as exn:
            parts.append(f"{k}: unavailable ({(sv.get(k) or {}).get('error') if isinstance(sv.get(k), dict) else exn})")
    parts.append("cadence_KM: not defined for X7")
    L.append("Sensitivities: " + "; ".join(parts))
    o = r.get("one_stock", {})

    def one():
        bits = []
        for u in NAMED:
            p = o["per_name"].get(u)
            if isinstance(p, dict):
                bits.append(f"{u} {_f(p['excess_vs_stock_annual'], pct=True)} (t {_f(p['excess_t'], 2)}, {p['blocks']} "
                            f"blocks; synthetic {_f(p['share_fund_held_sessions_synthetic'], 3)} of fund-held sessions)")
            else:
                bits.append(f"{u}: {p}")
        return f"One stock (pick {o['pick']}, confirmed: {o['confirmation'].get('confirmed')}): " + "; ".join(bits)

    line(one, "One stock")
    fo = r.get("forests", {})
    line(lambda: f"Return forecast pooled OOS R^2 vs zero (report only): "
                 f"{_f(fo['oos_r2_return_forecast'].get('oos_r2_vs_zero'), 5)} (90% {fo['oos_r2_return_forecast'].get('boot90')}, "
                 f"n {fo['oos_r2_return_forecast'].get('n')}); refits {len(fo['refits_ret'])} + {len(fo['refits_vol'])}",
         "R^2")
    line(lambda: "Forests: " + "; ".join(f"{n} {w.get('source')}" for n, w in (
        (fo.get("rf") or {}).get("checkpoint") or {}).get("walk_forwards", {}).items())
         + f" (checkpoint {((fo.get('rf') or {}).get('checkpoint') or {}).get('dir')})"
         if ((fo.get("rf") or {}).get("checkpoint") or {}).get("walk_forwards") else "", "forest checkpoint")
    if r.get("errors"):
        L.append(f"ERRORS in {len(r['errors'])} section(s): " + ", ".join(str(e.get("section")) for e in r["errors"]))
    return "\n".join(L) + "\n"


DEVIATIONS = [
    "Forests built with n_jobs 4 (constructor redirect; DEV used 2, config.json says 1): random_state is fixed, so the "
    "trees are identical; only the float summation order of the tree average can differ (check 2b: max |diff| on DEV).",
    "Next-close execution: every trade one close later at the earlier close's target, including each run's opening "
    "trade (close i0 -> i0 + 1, session i0 + 1 in cash). adversarial/adv_nextclose.py (DEV) shifted targets and "
    "decisions but left the opening at close i0 with the previous close's target (and, at the pool's first block, "
    "applied the band to the opening trade); both are reported on DEV by the checks script, only this one on HOLDOUT.",
    "The M03 base is also run under next-close and synthetic-cost assumptions, only as the comparator of the "
    "finalist's exit statistic (X7 - base) under the same assumption; nothing is selected from it.",
    "Point-in-time fund universe and actual-fund-only are (block, name) cell filters of the as-run finalist, base and "
    "hold-stock paths (no new simulation); definitions in fund_cells.",
    "KM is not defined for X7 (engine.Breaker has K1/K2/K3; PREREG 7.3 note 1 defines KM for X1, X4, X5).",
    "T05 (the DEV kill-rule comparator inside ml_common.summarize) is not computed: summarize_no_t05.",
    "Fund-held synthetic share uses the fix H-3 definition (rows of full blocks with e_held > 1).",
    "HOLDOUT runs open at the close of 2025-06-30 (engine.member_runs: the close before the first block), so the "
    "targets file has one decision date labelled DEV (engine labels windows by date).",
    "ml_x7's coverage step is applied (names with no finite target leave the runs and the benchmarks).",
    "Forest checkpoint (fix R1-F1; operational, no number changes): each refit's prediction and each walk-forward "
    "result are written durably to <out>/M03_forest_checkpoint as soon as they exist; a resume (--forests-from; on "
    "HOLDOUT only a declared, logged re-run) reads back the parts whose inputs have the same sha256 instead of refitting "
    "them (random_state is fixed, so a refit gives the same trees). The report-only steps inside run_m03 (r2_kill, the "
    "summary) record an exception instead of stopping the run.",
]


# =====================================================================================================
# 5. Main
# =====================================================================================================

LOCK = ".m03_holdout_read.lock"


def preflight_holdout(args, out: str, runner_sha: str) -> dict:
    """Everything that can stop the run is checked BEFORE the panel is loaded through HO_END (the logged read)."""
    problems = []
    fz = verify_frozen()
    problems += [f"hash mismatch: {k}" for k, v in fz.items() if not v["ok"]]
    dz = verify_data(args.data_dir, args.pairs)
    problems += [f"data hash mismatch: {k}" for k, v in dz.items() if not v]
    with open(FINALISTS) as fh:
        fin = json.load(fh)
    pf = [f for f in fin.get("path_finalists", []) if f.get("id") == FINALIST]
    if FINALIST not in (fin.get("finalists") or []) or not pf:
        problems.append(f"{FINALIST} is not a finalist in docs/FINALISTS.json")
    elif (pf[0].get("pool"), pf[0].get("base"), pf[0].get("cadence"), pf[0].get("kind")) != ("M", "M03", "K1", "X7"):
        problems.append("FINALISTS.json describes the finalist differently")
    if args.trees != TREES:
        problems.append(f"HOLDOUT uses the frozen {TREES} trees (asked {args.trees})")
    if args.max_refits is not None:
        problems.append("--max-refits is a DEV test option")
    if args.targets_from:   # emergency re-run only: the HOLDOUT targets this runner wrote at its read, no refit
        sm = {}
        try:
            with open(os.path.join(args.targets_from, "meta.json")) as fh:
                sm = json.load(fh)
        except (OSError, ValueError) as ex:
            problems.append(f"--targets-from: {ex}")
        if not args.rerun_reason or sm.get("window") != "HOLDOUT" or sm.get("trees") != TREES or \
                sm.get("max_refits") is not None or sm.get("runner") not in RUNNERS_OK:
            problems.append("--targets-from on HOLDOUT is only the declared emergency re-run: it needs --rerun-reason and "
                            "a variant folder written by this runner's own HOLDOUT read (500 trees, all refits)")
    if args.forests_from:   # resume after an interrupted read: only the forests saved at this runner's own HOLDOUT read
        import sklearn
        want = {"window": "HOLDOUT", "trees": TREES, "max_refits": None, "sklearn": sklearn.__version__,
                "read_end": str(E.HO_END.date())}
        def unusable(x):        # '' if the part was written by a HOLDOUT read of this runner as frozen, else why not
            if x.get("error"):
                return x["error"]
            sp = x["spec"]
            why = [f"{k} {sp.get(k)!r}" for k, v in want.items() if not _same(sp.get(k), v)]
            if sp.get("runner") not in RUNNERS_OK:
                why.append(f"runner {sp.get('runner')!r}")
            return ", ".join(why)

        flat = [(n, x) for n, xs in checkpoint_parts(args.forests_from).items() for x in xs]
        bad = [f"{n}/{x['file']}: {unusable(x)}" for n, x in flat if unusable(x)]
        if args.targets_from:
            problems.append("--forests-from and --targets-from exclude each other")
        if not args.rerun_reason or not flat or bad:
            problems.append("--forests-from on HOLDOUT is only the declared re-run after an interrupted read: it needs "
                            "--rerun-reason and a checkpoint written by this runner's own HOLDOUT read (500 trees, all "
                            f"refits, read end {E.HO_END.date()}); found {len(flat)} saved part(s)"
                            + (f"; not usable: {bad[:4]}" if bad else ""))
    if not os.path.isdir(os.path.join(args.fear_root, "research", "edge")):
        problems.append(f"FEAR_ROOT {args.fear_root} has no research/edge (VIX source); refusing rather than falling back")
    try:
        read_t10_hypotheses()
    except Exception as ex:
        problems.append(f"T10 HOLDOUT p-values unreadable: {ex}")
    import sklearn  # noqa: F401  (fail before the read, not after it)
    import scipy  # noqa: F401
    existing = [p for p in ("m03_holdout.json", "m03_computed.json", BASE, FINALIST, CKPT, LOCK)
                if os.path.exists(os.path.join(out, p))]
    prior = []
    if os.path.exists(READ_LOG):
        with open(READ_LOG) as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if str(rec.get("purpose", "")).startswith(READ_PREFIX):
                    prior.append(rec.get("utc"))
    if (existing or prior) and not args.rerun_reason:
        problems.append(f"an M03 HOLDOUT read already exists (outputs {existing}, read-log entries {prior}); "
                        "HOLDOUT is read once. To re-run anyway pass --rerun-reason with the owner's reason")
    st = os.statvfs(out if os.path.isdir(out) else os.path.dirname(out))
    if st.f_bavail * st.f_frsize < 2e9:
        problems.append("less than 2 GB free disk")
    if problems:
        raise SystemExit("REFUSED before reading HOLDOUT: " + "; ".join(problems))
    host = host_load()
    if host["other_python_processes"]:
        log(f"WARNING: other Python processes are running {host['other_python_processes']} (load {host['loadavg']}); "
            "the read should run alone (a concurrent process changes its duration, not its numbers)")
    return {"frozen_hashes": fz, "data_hashes_ok": dz, "prior_m03_reads": prior, "existing_outputs": existing,
            "runner_sha256": runner_sha, "forests_from": _rel(args.forests_from),
            "forests_from_status": checkpoint_status(args.forests_from) if args.forests_from else None, "host": host}


def host_load() -> dict:
    """Load average and the other running Python processes (pid, script name), recorded before the read."""
    me, anc, p = os.getpid(), set(), os.getpid()
    for _ in range(64):                     # this process's ancestors are not "other" processes
        try:
            with open(f"/proc/{p}/stat") as fh:
                p = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if p <= 1:
            break
        anc.add(p)
    procs = []
    try:
        pids = [d for d in os.listdir("/proc") if d.isdigit() and int(d) != me and int(d) not in anc]
    except OSError:
        pids = []
    for d in pids:
        try:
            with open(f"/proc/{d}/cmdline", "rb") as fh:
                argv = [x.decode(errors="replace") for x in fh.read().split(b"\0") if x]
        except OSError:
            continue
        if argv and "python" in os.path.basename(argv[0]):
            procs.append({"pid": int(d), "script": next((os.path.basename(x) for x in argv[1:] if x.endswith(".py")), None)})
    try:
        la = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        la = None
    return {"loadavg": la, "cpus": os.cpu_count(), "other_python_processes": procs}


def main(argv=None):
    ap = argparse.ArgumentParser(description="One-time HOLDOUT read of M03-X7dd25-K1 (and its DEV rehearsal)")
    ap.add_argument("data_dir")
    ap.add_argument("pairs")
    ap.add_argument("fear_root")
    ap.add_argument("--window", required=True, choices=["DEV", "HOLDOUT"])
    ap.add_argument("--trees", type=int, default=TREES)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-refits", type=int, default=None)
    ap.add_argument("--targets-from", default=None)
    ap.add_argument("--forests-from", default=None,
                    help="resume: read the forests back from this checkpoint folder instead of refitting them")
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--rerun-reason", default=None)
    ap.add_argument("--expect-sha256", default=None, help="refuse unless this file's sha256 equals it (the rehearsed code)")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out or DEFAULT_OUT[a.window])
    if a.targets_from:
        a.targets_from = os.path.abspath(a.targets_from)
    if a.forests_from:
        a.forests_from = os.path.abspath(a.forests_from)
    if a.window == "DEV" and os.path.realpath(out) == os.path.realpath(HO_DIR):
        raise SystemExit("REFUSED: a DEV run never writes into results/holdout")
    if a.forests_from and a.targets_from:
        raise SystemExit("REFUSED: --forests-from and --targets-from exclude each other")
    if a.forests_from and a.window == "DEV":    # a DEV process never reads HOLDOUT outputs
        rp, ho = os.path.realpath(a.forests_from), os.path.realpath(HO_DIR)
        if rp == ho or rp.startswith(ho + os.sep):
            raise SystemExit("REFUSED: a DEV run never reads results/holdout (--forests-from)")
        not_dev = [f"{n}/{x['file']}" for n, xs in checkpoint_parts(a.forests_from).items() for x in xs
                   if (x.get("spec") or {}).get("window") != "DEV"]
        if not_dev:
            raise SystemExit(f"REFUSED: --forests-from holds parts not written by a DEV run ({not_dev[:4]}); a DEV run "
                             "reads back only DEV checkpoints")
    runner_sha = E.sha256_file(THIS_FILE)
    if a.expect_sha256 and a.expect_sha256 != runner_sha:
        raise SystemExit(f"REFUSED: {RUNNER_REL} sha256 {runner_sha} != --expect-sha256 {a.expect_sha256}")
    mode = "HOLDOUT (one read)" if a.window == "HOLDOUT" else "REHEARSAL (DEV only)"
    run = {"runner": RUNNER_REL, "runner_sha256": runner_sha, "mode": mode, "argv": sys.argv[1:],
           "out": out, "started_utc": pd.Timestamp.now(tz="UTC").isoformat(),
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "forests_from": _rel(a.forests_from)}
    if a.stats_only:   # no prices loaded: statistics from the files stage 1 wrote
        log(f"stats only from {out}")
        n_err = stage2(out, run)
        raise SystemExit(1 if n_err else 0)
    if a.window == "HOLDOUT":
        os.makedirs(out, exist_ok=True)
        run["preflight"] = preflight_holdout(a, out, runner_sha)
        purpose = (f"{READ_PREFIX} one read for the finalist {FINALIST} as frozen (M03 forests {a.trees} trees refit "
                   f"monthly with data through each refit close; X7dd25 K1, monthly re-entry) with its base M03, the "
                   f"PREREG 12 sensitivities and the benchmarks; runner {RUNNER_REL} sha256 {runner_sha[:16]}")
        if a.targets_from:
            purpose += f"; targets read back from {os.path.relpath(a.targets_from, ROOT)} (no refit)"
        if a.forests_from:
            purpose += (f"; forests read back from {os.path.relpath(a.forests_from, ROOT)} (checkpoint of the earlier "
                        "read; no refit of the saved parts, any part it does not hold is fitted as frozen)")
        if a.rerun_reason:
            purpose += f"; RE-RUN: {a.rerun_reason}"
        flags = os.O_CREAT | os.O_WRONLY | (os.O_APPEND if a.rerun_reason else os.O_EXCL)
        fd = os.open(os.path.join(out, LOCK), flags, 0o644)      # one process at a time, and a record that it started
        os.write(fd, (json.dumps({"utc": run["started_utc"], "pid": os.getpid(), "purpose": purpose}) + "\n").encode())
        os.close(fd)
    else:
        fz = verify_frozen()
        if not all(v["ok"] for v in fz.values()):
            raise SystemExit(f"REFUSED: frozen files changed: {[k for k, v in fz.items() if not v['ok']]}")
        run["preflight"] = {"frozen_hashes": fz}
        purpose = None
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    c = setup_window(a.data_dir, a.pairs, a.fear_root, a.window, purpose)
    run["read"] = c.panel.info.get("guard")
    log(f"{a.window}: {c.n} sessions {c.cal[0].date()}..{c.cal[-1].date()}, {len(c.names)} names, {len(c.runs)} with "
        f"runs, {int(c.blp['full'].sum())} full blocks, {len(c.refits)} refits; VIX {c.vinfo.get('source')}; "
        f"calendar as planned: {c.cal_check['match']}")
    rec = stage1(c, a, out, run)
    run["stage1_seconds"] = round(time.time() - t0, 1)
    write_json(os.path.join(out, "m03_computed.json"),
               {"mode": mode, "window": a.window, "run": run, **rec,
                "not_computed": ["M03-X7dd15 (any cadence)", "the X7 spell placebo", "T05 (DEV kill-rule comparator)",
                                 "any other M variant or its X7 versions", "T-family paths, events, DSR, PBO"]})
    if a.max_refits is not None:
        log(f"stopped after {a.max_refits} refits (tests only); files in {out}")
        return
    n_err = stage2(out, run)
    log(f"done in {time.time() - t0:.0f}s; errors {n_err}; outputs in {out}")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
