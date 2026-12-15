"""Synthetic long-format price panels with known answers, shared by the tests.

Nothing here is real data. Returns are built first, then prices, so every
planted abnormal return is known exactly.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CODE = REPO_ROOT
RUNS = tempfile.mkdtemp(prefix="single_tests_")


def setup_paths() -> None:
    """Our package first, then the read-only repo; no bytecode next to repo sources."""
    sys.dont_write_bytecode = True
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    for p in (os.path.join(REPO_ROOT, "src"), REPO_ROOT):
        if p not in sys.path:
            sys.path.append(p)


def calendar(start: str = "2022-01-03", end: str = "2026-12-11") -> pd.DatetimeIndex:
    return pd.bdate_range(start, end)


def long_from_returns(cal: pd.DatetimeIndex, ticker: str, r: np.ndarray, *, start_px: float = 100.0,
                      seed: int = 0, volume: float = 1e6, first: int = 0) -> pd.DataFrame:
    """Long rows (date, ticker, OHLC, adj_close, volume) from simple returns.

    r[first] is ignored (first session has no prior close); sessions before
    ``first`` are absent (a listing that starts later)."""
    rng = np.random.default_rng(seed)
    rr = np.asarray(r, float).copy()
    rr[: first + 1] = 0.0
    close = start_px * np.cumprod(1.0 + rr)
    prev = np.r_[close[0], close[:-1]]
    op = prev * (1.0 + rng.normal(0, 0.002, len(cal)))
    hi = np.maximum(op, close) * (1.0 + np.abs(rng.normal(0, 0.004, len(cal))))
    lo = np.minimum(op, close) * (1.0 - np.abs(rng.normal(0, 0.004, len(cal))))
    df = pd.DataFrame({"date": cal, "ticker": ticker, "open": op, "high": hi, "low": lo, "close": close,
                       "adj_close": close, "volume": volume})
    return df.iloc[first:].reset_index(drop=True)


def market(cal: pd.DatetimeIndex, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """QQQ, SPY, SMH, ^VIX, ^VIX3M. Returns (long frame, dict of return arrays)."""
    rng = np.random.default_rng(seed)
    n = len(cal)
    rq = rng.normal(0.0004, 0.013, n)
    rs = 0.75 * rq + rng.normal(0.0001, 0.004, n)
    rsmh = 1.3 * rq + rng.normal(0.0, 0.008, n)
    lv = np.empty(n)
    lv[0] = np.log(18.0)
    for t in range(1, n):
        lv[t] = lv[t - 1] + 0.05 * (np.log(18.0) - lv[t - 1]) - 2.5 * rq[t] + rng.normal(0, 0.04)
    vix = np.exp(lv)
    vix3m = vix * 1.08 + rng.normal(0, 0.2, n)
    parts = [long_from_returns(cal, "QQQ", rq, start_px=400, seed=seed + 1),
             long_from_returns(cal, "SPY", rs, start_px=450, seed=seed + 2),
             long_from_returns(cal, "SMH", rsmh, start_px=250, seed=seed + 3)]
    for tk, lvl in (("^VIX", vix), ("^VIX3M", vix3m)):
        parts.append(pd.DataFrame({"date": cal, "ticker": tk, "open": lvl, "high": lvl, "low": lvl, "close": lvl,
                                   "adj_close": lvl, "volume": 0.0}))
    return pd.concat(parts, ignore_index=True), {"QQQ": rq, "SPY": rs, "SMH": rsmh}


def stocks(cal: pd.DatetimeIndex, rm: np.ndarray, betas: dict, *, idio_sd: float = 0.01, seed: int = 0,
           planted: list | None = None, first: dict | None = None, common_sd: float = 0.0) -> tuple[pd.DataFrame, dict]:
    """Stocks with r_i = beta_i r_m + common + e_i, plus planted ARs.

    planted: list of (ticker, i0, {rel_day: ar}). common: a shared factor with
    sd ``common_sd`` (cross-correlated residuals). Returns (long frame,
    dict ticker -> return array)."""
    rng = np.random.default_rng(seed)
    n = len(cal)
    common = rng.normal(0, common_sd, n) if common_sd > 0 else np.zeros(n)
    rets = {}
    for t, b in betas.items():
        rets[t] = b * rm + common + rng.normal(0, idio_sd, n)
    for t, i0, prof in planted or []:
        for rel, ar in prof.items():
            if 0 <= i0 + rel < n:
                rets[t][i0 + rel] += ar
    first = first or {}
    frames = [long_from_returns(cal, t, r, start_px=50 + 10 * j, seed=seed + 10 + j, first=first.get(t, 0))
              for j, (t, r) in enumerate(rets.items())]
    return pd.concat(frames, ignore_index=True), rets
