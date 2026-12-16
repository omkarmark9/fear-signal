"""ADVERSARIAL, POST-HOC diagnostics on HOLDOUT (2025-07-01..2026-11-27) of the M03-X7dd25-K1 read of 2026-12-16.

NOT a read of record, NOT a test, nothing here is selected or tuned, and no result may become a rule. Every number
these scripts write is a post-hoc diagnosis of the one HOLDOUT read (results/holdout/), labelled as such.

Common context. Reuses the frozen engine and the runner's own setup (code/ml_holdout_m03_r1.py setup_window and
load_targets_from) by import only; no existing file is modified. The panel load inside setup_window is redirected in
this process so that it does NOT append to results/holdout/holdout_reads.log (a HOLDOUT output this pass must not
modify): engine.load_panel is wrapped to force log_path=None. The sha256 of the read log is checked before and after
(assert_read_log_unchanged). The diagnostics' own record of the read is written in adversarial/adv_ho_reads.jsonl.

The targets (and hence every counterfactual's inputs) are read back from results/holdout/M03/targets.parquet, the
file the runner wrote at its read; no forest is refitted. Paths are re-simulated with engine.run_paths through
ml_common.run_policy (the same call the runner makes), and reproduce the runner's daily files exactly
(check_reproduction).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
ADV = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(ADV)
CODE = os.path.join(W, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import numpy as np
import pandas as pd
from scipy import stats

import engine as E
import ml_common as U
import ml_holdout_m03_r1 as R

DATA = os.path.join(os.path.dirname(W), "ant", "data")
PAIRS = os.path.join(os.path.dirname(W), "ant", "panel", "letf_pairs.csv")
FEAR = "/home/user/fear-signal"
HO = os.path.join(W, "results", "holdout")
READ_LOG = os.path.join(HO, "holdout_reads.log")
OWN_LOG = os.path.join(ADV, "adv_ho_reads.jsonl")
FIN = "M03-X7dd25-K1"
BAND, DD = 0.10, 0.25
KB = E.TRADING_DAYS / E.BLOCK
LABEL = "POST-HOC DIAGNOSTIC on HOLDOUT (adversary); not a test, not a rule, nothing selected"

_orig_load_panel = E.load_panel


def _load_panel_no_log(data_dir, end=E.DEV_END, finalists_path=None, log_path=None, purpose="", files=E.PRICE_FILES):
    return _orig_load_panel(data_dir, end=end, finalists_path=finalists_path, log_path=None, purpose=purpose,
                            files=files)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


READ_LOG_SHA0 = sha256(READ_LOG)


def assert_read_log_unchanged():
    now = sha256(READ_LOG)
    assert now == READ_LOG_SHA0, "results/holdout/holdout_reads.log changed during this run"
    return now


def jdump(obj, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date())
        return o
    with open(path, "w") as fh:
        json.dump(clean(obj), fh, indent=1)


def setup(script: str):
    """HOLDOUT context exactly as the runner built it (setup_window + coverage step), without logging to the read
    log. Returns (c, T, D, bench) with bench = {'stock', 'fund'} paths on the covered runs."""
    t0 = time.time()
    E.load_panel = _load_panel_no_log
    try:
        c = R.setup_window(DATA, PAIRS, FEAR, "HOLDOUT",
                           f"M03 HOLDOUT: ADVERSARIAL post-hoc diagnostics ({script}); not a read of record; "
                           f"not logged to results/holdout/holdout_reads.log")
    finally:
        E.load_panel = _orig_load_panel
    assert_read_log_unchanged()
    with open(OWN_LOG, "a") as fh:
        fh.write(json.dumps({"script": script, "what": LABEL, "panel_end": str(c.cal[-1].date()),
                             "utc": pd.Timestamp.now(tz="UTC").isoformat(),
                             "official_read_log_sha256_unchanged": READ_LOG_SHA0}) + "\n")
    T, D = R.load_targets_from(c, HO, "M03")
    cov = {t: r for t, r in c.runs.items() if np.isfinite(T[:, c.names.index(t)]).any()}
    c.runs = cov
    st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
    fu = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 2.0)
    c.setup_secs = round(time.time() - t0, 1)
    return c, T, D, {"stock": st, "fund": fu}


def sim(c, T, D, x7=False, reentry=None, dd=DD, cad="K1", band=BAND):
    if x7:
        return U.run_policy(c, T, D, band, breaker_dd=dd, breaker_cad=cad,
                            reentry=c.monthly if reentry is None else reentry)
    return U.run_policy(c, T, D, band)


def summ(c, daily, bench, label="", extra=True):
    """engine.path_summary vs hold stock (the plan's statistic) plus the one-sided p and the block series."""
    s = E.path_summary(daily, bench, c.blp, c.regime)
    b = s.pop("_blocks")
    df = int(s["blocks"]) - 1
    out = {"label": label, "excess_annual": s["excess_annual"], "t": s["excess_t"],
           "p_one_sided": E.one_sided_p(s["excess_t"], df) if np.isfinite(s["excess_t"]) else None,
           "annual_log_growth": s["annual_log_growth"], "calm": s.get("excess_annual_calm"),
           "volatile": s.get("excess_annual_volatile")}
    if extra:
        out.update({"mean_exposure": float(daily["e_held"].mean()),
                    "share_out": float((daily["state"] == "out").mean()) if "state" in daily else None,
                    "share_fund_held": float((daily["e_held"] > 1 + 1e-9).mean()),
                    "turnover_per_year": s["turnover_per_year"], "cost_drag_per_year": s["cost_drag_per_year"],
                    "max_dd_median_run": s["max_drawdown_median_run"], "block_D": [float(x) for x in b["D"]]})
    return out


def check_reproduction(c, T, D, bench):
    """Re-simulate base and finalist and compare with the runner's files (exact)."""
    res = {}
    base = sim(c, T, D)
    fin = sim(c, T, D, x7=True)
    for name, df, path in (("M03", base, os.path.join(HO, "M03", "daily_returns.parquet")),
                           (FIN, fin, os.path.join(HO, FIN, "daily_returns.parquet")),
                           ("hold_stock", bench["stock"], os.path.join(HO, FIN, "bench", "hold_stock.parquet")),
                           ("hold_fund", bench["fund"], os.path.join(HO, FIN, "bench", "hold_fund.parquet"))):
        ref = pd.read_parquet(path)
        a = df.reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(a[list(ref.columns)].reset_index(drop=True), ref.reset_index(drop=True),
                                          check_exact=True, check_dtype=False)
            res[name] = "identical"
        except AssertionError as ex:
            m = a.merge(ref, on=["i", "ticker", "run"], suffixes=("", "_r"))
            res[name] = {"different": str(ex)[:200], "max_abs_lr_diff": float(np.max(np.abs(m["lr"] - m["lr_r"])))}
    return res, base, fin


def name_block_table(c, strat, bench):
    """Per (full block, ticker): S, B, D = S - B (engine.block_table)."""
    a = E.block_table(strat, c.blp).rename(columns={"lr": "S"})
    b = E.block_table(bench, c.blp).rename(columns={"lr": "B"})
    m = a.merge(b, on=["block", "ticker"], how="inner")
    full = set(int(x) for x in c.blp.loc[c.blp["full"], "block"])
    m = m[m["block"].isin(full)].copy()
    m["D"] = m["S"] - m["B"]
    return m


def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * math.sqrt(len(x)))


def p1(t, df):
    return float(stats.t.sf(t, df)) if np.isfinite(t) else None
