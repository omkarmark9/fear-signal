"""fy_fit: the DEV fits of the forecast model `fy-fc-1.0` (LIVE_LETF 6.11 and 6.12; part A).

Every price, rate and VIX value is read through letf_data's guarded loaders (load_underlying, load_bars, load_rates,
load_vix) with an end date on or before 2018-12-31; the earnings dates come from fy_earnings_dev.csv (DEV dates only).
Research only: nothing here places, changes, reviews or cancels an order.

Two fits use this code: the calibration fit through 2006-12-29 (fy_calib_params.json/.npz) and, after the gates of
section 17 pass, the final fit through 2018-12-31 (fy_forecast_params_v1.*, written by fy_calib.py freeze).

Steps (6.11):
1. Gaussian QML per model group, pooled over its names with enough DEV history, each with its own (h, q) path; the
   likelihood runs over each name's normal sessions after its first 250 (warm-up from q = h = the mean square of its
   first 60 normal returns); sandwich standard errors clustered by name. Pass 1 uses pi = 1/2 and Gaussian K; its
   pool and pi feed pass 2, whose parameters and pools are frozen.
2. Pools (6.4), the earnings layer (6.5).
3. Bridge constants (kappa0, kappa1) per group by the Bernoulli likelihood of exceedances (highs and lows; split only
   when they differ by more than two standard errors).
4. phi_g = v_g / (v_g + v_c) of the group pool.
5. A group with fewer than 5,000 likelihood name-days takes broad's dynamics.
6. DEV-slice hashes of every input file; 7. one trial line per fit (letf_engine.register_trial).

Declared choices (also written into the parameter file under meta.rules):
- the warm-up (first 250 sessions of a name's fit window) is left out of the pools, the bridge fit and the earnings
  fit as well as the likelihood;
- the 20% open rule is applied as: a name-year whose sessions with a valid close lack a valid open more than 20% of
  the time (an open equal to the previous close is no valid open in letf_data.intraday_ratios) leaves the pools;
- index opens: for keys priced on ^NDX, ^SOX, ^GSPC, ^RUT, ^MID, sessions through 1999, 2004, 2005, 2006, 2011 keep an
  open only where the 1x ETF has a valid one;
- split sessions: the ex-date and the session after it are no pool elements (splits of the bar files read);
- earnings: reports with unknown timing make both candidates variance-neutral but enter neither the earnings
  likelihood nor the earnings pool; the earnings fit and pool use names with enough history; two passes (Gaussian
  K, then the pass-1 earnings pool's K);
- pi frozen = the pass-1 pool's pi (the value the frozen dynamics were fitted with); the frozen pool's own pi is
  recorded as pi_pool;
- stand-in keys whose total-return proxy is another key's (NDXMEGA, DJSEMI, BIGOIL, ENERGYMS) enter the pooled fits
  once, through the primary key, and share its pool.

CLI (/home/user/.venv-edge/bin/python -I -B research/fy/code/fy_fit.py ...):
  fit --through <date> --out <prefix> [--sha <path>]   writes <prefix>.json, <prefix>.npz and the .sha256
  check-slices [--params <json>]                         recomputes the DEV-slice hashes of the parameter file's inputs
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fy_model as M  # noqa: E402
import letf_data as LD  # noqa: E402

sys.dont_write_bytecode = True

ROOT = HERE.parents[2]
RESULTS = HERE.parent / "results"
COSTS_CSV = RESULTS / "letf_costs.csv"
UNIVERSE_CSV = RESULTS / "letf_universe.csv"
TRACKING_CSV = RESULTS / "letf_tracking.csv"
EARN_CSV = RESULTS / "fy_earnings_dev.csv"
EARN_JSON = RESULTS / "fy_earnings_dev.json"
CALIB_PREFIX = RESULTS / "fy_calib_params"

DEV_START = "1986-01-02"
DEV_END = "2018-12-31"
CALIB_THROUGH = "2006-12-29"
FIT_START = {"broad": DEV_START, "sector": DEV_START, "single": "2002-01-02"}
EARN_START = "2002-01-02"
WARMUP = 250
FIRST_N = 60
ENOUGH = 1000                   # valid closes in the fit window (6.6)
OWN_MIN = 1000                  # valid pair days for an own pool (6.4)
W_OWN = 0.7
POOL_CAP = 20000
MIN_NAME_DAYS = 5000            # fewer likelihood name-days: broad's dynamics (6.11 step 5)
RHO_MAX = 0.995
PHI_BOUNDS = (0.002, 0.05)
BOUNDS = ((0.0, 0.5), (0.0, 0.6), (0.0, RHO_MAX), PHI_BOUNDS)
STARTS = ((0.03, 0.08, 0.88, 0.010), (0.08, 0.04, 0.82, 0.020))
OPEN_EQ_SHARE = 0.20
OPEN_EQ_TOL = 1e-4              # an open within 1 bp of the previous close counts as equal to it (20% rule)
INDEX_OPEN_INVALID_THROUGH = {"^NDX": 1999, "^SOX": 2004, "^GSPC": 2005, "^RUT": 2006, "^MID": 2011}
BRIDGE_J = np.arange(1, 9, dtype=float)
BRIDGE_STEP = 0.25
DATASET_GROUPS = tuple(M.DATASET_GROUP_TO_MODEL)
TIMINGS_KNOWN = ("am", "pm")
RULES = [
    "warm-up (first 250 sessions of a name's fit window) out of the likelihood, the pools, the bridge and the earnings fit",
    "20% open rule: a name-year whose valid-close sessions lack a valid open or open within 1 bp of the previous "
    "close more than 20% of the time leaves the pools",
    "index opens: an index's own opens are never pool opens, in every year (the spec's list through 1999 ^NDX, 2004 "
    "^SOX, 2005 ^GSPC, 2006 ^RUT, 2011 ^MID extended to ^DJI, ^DJT, ^XAU, ^NBI after a DEV check of stale opens); "
    "the 1x ETF's opens are used where it has one",
    "split ex-date and the session after it are no pool elements",
    "unknown-timing reports: both candidates variance-neutral, out of the earnings likelihood and pool",
    "earnings fit and pool: names with enough history; two passes (Gaussian K, then the pass-1 earnings pool's K)",
    "pi frozen = the pass-1 pool's pi used in the pass-2 fit; the frozen pool's pi recorded as pi_pool",
    "stand-in keys sharing another key's total-return proxy enter the pooled fits once and share its pool",
    "bridge fit: sessions with a valid open, high and low; standard errors clustered by session",
    "groups with fewer than 5,000 likelihood name-days take broad's dynamics (alpha, gamma, beta, phi, pi)",
    "d_t = calendar days to the next master-calendar session / 360 (letf_data.accrual_master); rf_t = letf_data.rf_on",
]


class FitError(RuntimeError):
    """The fit cannot be made from the inputs (missing data, an empty group, a date past DEV)."""


# ------------------------------------------------------------------------------------------------- hashing helpers

def _fmt(x) -> str:
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return ""
    return format(round(v, 10) + 0.0, ".10f")


def canonical_csv_sha(df: pd.DataFrame, cols: list[str], date_col: str = "date") -> str:
    """sha256 of a canonical CSV: header, then one line per row (date ISO, values rounded to 1e-10)."""
    h = hashlib.sha256()
    h.update((",".join(cols) + "\n").encode("ascii"))
    d = df.sort_values(date_col) if date_col in df.columns else df
    rows = []
    for rec in d[cols].itertuples(index=False):
        parts = []
        for c, v in zip(cols, rec):
            if c == date_col:
                parts.append(str(pd.Timestamp(v).date()))
            elif isinstance(v, str):
                parts.append(v)
            else:
                parts.append(_fmt(v))
        rows.append(",".join(parts))
    h.update(("\n".join(rows) + "\n").encode("utf-8"))
    return h.hexdigest()


def bars_slice_sha(sym: str) -> dict:
    """The DEV-slice hash of one bar file (6.11 step 6): (date, open, high, low, close, dividend, split) rows on or
    before 2018-12-31 through the guarded loader, values rounded to 1e-10; and the file's own sha256."""
    p = LD.bar_path(sym)
    b = LD.load_bars(sym, end=DEV_END)
    cols = ["date", "open", "high", "low", "close", "dividend", "split"]
    return {"kind": "bars", "symbol": sym, "path": _rel(p), "sha256": M.sha256_file(p),
            "dev_slice_sha256": canonical_csv_sha(b, cols), "dev_rows": int(len(b)),
            "first": str(pd.Timestamp(b["date"].iloc[0]).date()) if len(b) else None,
            "last": str(pd.Timestamp(b["date"].iloc[-1]).date()) if len(b) else None}


def rates_slice_sha() -> dict:
    r = LD.load_rates(end=DEV_END)
    return {"kind": "rates", "symbol": None, "path": _rel(LD.RATES_PARQUET), "sha256": M.sha256_file(LD.RATES_PARQUET),
            "dev_slice_sha256": canonical_csv_sha(r, ["date", "rf"]), "dev_rows": int(len(r))}


def vix_slice_sha() -> dict:
    v = LD.load_vix(end=DEV_END)
    cols = [c for c in ("date", "vix", "vix3m", "vxn") if c in v.columns]
    return {"kind": "vix", "symbol": None, "path": _rel(LD.VIX_PARQUET), "sha256": M.sha256_file(LD.VIX_PARQUET),
            "dev_slice_sha256": canonical_csv_sha(v, cols), "dev_rows": int(len(v))}


def earnings_slice_sha(path: Path) -> dict:
    e = pd.read_csv(path, dtype=str).fillna("")
    e = e[e["report_date"] <= DEV_END].sort_values(["symbol", "report_date"])
    h = hashlib.sha256()
    for rec in e[["symbol", "report_date", "stamp_et", "timing"]].itertuples(index=False):
        h.update((",".join(rec) + "\n").encode("utf-8"))
    return {"kind": "earnings", "symbol": None, "path": _rel(path), "sha256": M.sha256_file(path),
            "dev_slice_sha256": h.hexdigest(), "dev_rows": int(len(e))}


def plain_file(path: Path, kind: str) -> dict:
    return {"kind": kind, "symbol": None, "path": _rel(path), "sha256": M.sha256_file(path) if path.exists() else None,
            "dev_slice_sha256": None}


def _rel(p) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------------------------------- data

@dataclass
class UData:
    """One underlying's DEV series in its fit window."""
    key: str
    group: str
    dates: np.ndarray            # datetime64[ns]
    R: np.ndarray                # log total return (NaN: no valid close)
    G: np.ndarray                # log gap (NaN: no valid open)
    LH: np.ndarray               # log high relative to the previous close
    LL: np.ndarray               # log low relative to the previous close
    rfd: np.ndarray              # rf_t d_t
    react: np.ndarray            # reaction-session candidates (variance-neutral)
    react_known: np.ndarray      # reaction sessions of am/pm reports (earnings likelihood and pool)
    masked: np.ndarray           # masked name-year (out of the likelihood, pools, earnings fit)
    open_ok: np.ndarray          # a valid open by the pool rules (any session kind)
    n_valid_close: int
    src: str
    symbols: list
    dup_of: str | None = None
    notes: dict = field(default_factory=dict)

    @property
    def pool_ok(self) -> np.ndarray:
        """A valid pair element: valid open and close, normal session, not masked, after the warm-up."""
        ok = self.open_ok & np.isfinite(self.R) & ~self.react & ~self.masked
        ok[:WARMUP] = False
        return ok

    @property
    def enough(self) -> bool:
        return self.n_valid_close >= ENOUGH


def _input_symbols(key: str) -> list[str]:
    spec = LD.UNDERLYINGS.get(key)
    if spec is None:
        return [key]
    out = []
    for s in (spec.get("tr"), spec.get("price"), spec.get("pre"), spec.get("etf")):
        if s and s not in out:
            out.append(s)
    if spec.get("etf") and LD.MARKET_SYM not in out:
        out.append(LD.MARKET_SYM)
    return out


def _split_dates(syms: list[str], through: str) -> set:
    out = set()
    for s in syms:
        if str(s).startswith("^"):
            continue
        try:
            b = LD.load_bars(s, end=through)
        except FileNotFoundError:
            continue
        sp = pd.to_numeric(b["split"], errors="coerce").to_numpy(dtype=float)
        hit = np.isfinite(sp) & (sp != 0.0) & (sp != 1.0)
        out |= set(pd.DatetimeIndex(b["date"][hit]).normalize())
    return out


def _etf_open_dates(esym: str, through: str) -> set:
    try:
        b = LD.load_bars(esym, end=through)
    except FileNotFoundError:
        return set()
    x = LD.intraday_ratios(b.dropna(subset=["close"]).reset_index(drop=True), adjusted=True, is_index=False)
    return set(pd.DatetimeIndex(x["date"][np.isfinite(x["xo"].to_numpy(dtype=float))]).normalize())


def _duplicates(keys: list[str]) -> dict:
    """Stand-in keys whose total-return proxy is another (non-stand-in) key's: key -> primary key."""
    prim = {}
    for k in keys:
        sp = LD.UNDERLYINGS.get(k)
        if sp and not sp.get("proxy_quality"):
            prim.setdefault(sp.get("tr"), k)
    out = {}
    for k in keys:
        sp = LD.UNDERLYINGS.get(k)
        if sp and sp.get("proxy_quality") and sp.get("tr") in prim and prim[sp.get("tr")] != k:
            out[k] = prim[sp.get("tr")]
    return out


def load_reports(path: Path = None) -> dict:
    path = EARN_CSV if path is None else path
    e = pd.read_csv(path, dtype=str).fillna("")
    out: dict = {}
    for rec in e.itertuples(index=False):
        if rec.report_date <= DEV_END:
            out.setdefault(rec.symbol, []).append((rec.report_date, rec.timing))
    return out


def load_masks(path: Path = None) -> tuple[dict, set]:
    path = EARN_JSON if path is None else path
    j = json.loads(Path(path).read_text())
    return {k: set(int(y) for y in v) for k, v in j.get("masked_name_years", {}).items()}, set(j.get("names", []))


def load_series(key: str, group: str, through: str, rates: pd.DataFrame, reports: dict, masks: dict,
                earn_names: set, start: str | None = None) -> UData:
    """One underlying's arrays in its fit window [start (default FIT_START[group]), through] (guarded loaders)."""
    start = FIT_START[group] if start is None else start
    fr = LD.load_underlying(key, start=start, end=through)
    if len(fr) == 0:
        raise FitError(f"{key}: no DEV rows in {start}..{through}")
    dates = pd.DatetimeIndex(fr["date"]).normalize()
    r_u = fr["r_u"].to_numpy(dtype=float)
    R = np.where(np.isfinite(r_u) & (r_u > -1.0), np.log1p(np.where(r_u > -1.0, r_u, 0.0)), np.nan)

    def lg(col):
        x = fr[col].to_numpy(dtype=float)
        return np.where(np.isfinite(x) & (x > -1.0), np.log1p(np.where(x > -1.0, x, 0.0)), np.nan)

    G, LH, LL = lg("xo"), lg("xh"), lg("xl")
    rf = LD.rf_on(dates, rates)
    d = LD.accrual_master(dates)
    rfd = np.nan_to_num(rf * d, nan=0.0)
    n = len(dates)
    syms = _input_symbols(key)
    # valid opens
    open_ok = np.isfinite(G) & np.isfinite(R)
    years = dates.year.to_numpy()
    spec = LD.UNDERLYINGS.get(key)
    notes = {}
    if spec is not None and (spec.get("price") or spec.get("pre")):
        # an index's own opens are never pool opens: only the 1x ETF's (the spec's list of stale index-open years,
        # extended to every year and index; evidence: ^DJT 1993-2004 gaps carry 0.2-3% of the daily variance, ^DJI
        # 1993-1999 has 44% of its gaps under 1 bp)
        etf_ok = _etf_open_dates(spec.get("etf"), through) if spec.get("etf") else set()
        has_etf = np.array([t in etf_ok for t in dates], dtype=bool)
        notes["index_open_invalid"] = int((~has_etf & open_ok).sum())
        open_ok &= has_etf
    fin = np.isfinite(R)
    eq_years = []
    same = ~open_ok | (np.abs(np.nan_to_num(G, nan=0.0)) < OPEN_EQ_TOL)
    for y in np.unique(years):
        sel = (years == y) & fin
        if sel.sum() == 0:
            continue
        share = float((sel & same).sum()) / float(sel.sum())
        if share > OPEN_EQ_SHARE:
            eq_years.append(int(y))
            open_ok &= ~(years == y)
    notes["open_rule_years_dropped"] = eq_years
    spl = _split_dates(syms, through)
    split_adj = np.zeros(n, dtype=bool)
    if spl:
        isx = np.array([t in spl for t in dates], dtype=bool)
        split_adj |= isx
        split_adj[1:] |= isx[:-1]
    open_ok &= ~split_adj
    notes["split_sessions"] = int(split_adj.sum())
    # earnings (single stocks)
    react = np.zeros(n, dtype=bool)
    react_known = np.zeros(n, dtype=bool)
    unknown = np.zeros(n, dtype=bool)
    masked = np.zeros(n, dtype=bool)
    if group == "single":
        iso = [str(t.date()) for t in dates]
        pos = {s: i for i, s in enumerate(iso)}
        for rd, tm in reports.get(key, []):
            cands = M.reaction_sessions(rd, tm, iso)
            for c in cands:
                i = pos[c]
                react[i] = True
                if (tm or "").strip().lower() in TIMINGS_KNOWN:
                    react_known[i] = True
                else:
                    unknown[i] = True
        react_known &= ~unknown
        my = masks.get(key)
        if key not in earn_names:
            masked[:] = years >= int(EARN_START[:4])                  # no earnings history: every year masked
            notes["masked_all"] = True
        elif my:
            masked |= np.isin(years, sorted(my))
        notes["n_reaction_candidates"] = int(react.sum())
        notes["n_reaction_known"] = int(react_known.sum())
        notes["masked_years"] = sorted(int(y) for y in (my or set()))
    src = ";".join(sorted(set(fr["src"].astype(str))))
    return UData(key=key, group=group, dates=dates.to_numpy(), R=R, G=G, LH=LH, LL=LL, rfd=rfd, react=react,
                 react_known=react_known, masked=masked, open_ok=open_ok, n_valid_close=int(fin.sum()), src=src,
                 symbols=syms, notes=notes)


def fit_keys(costs_csv: Path = None) -> dict:
    """{underlying key: model group} of every pair of letf_costs.csv in the three model groups (any L)."""
    c = pd.read_csv(COSTS_CSV if costs_csv is None else costs_csv)
    c = c[c["group"].isin(DATASET_GROUPS)]
    out = {}
    for rec in c.itertuples(index=False):
        out.setdefault(str(rec.underlying), M.DATASET_GROUP_TO_MODEL[rec.group])
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------------ QML

def dyn(theta, pi: float, kfun) -> SimpleNamespace:
    a, g, b, ph = (float(x) for x in theta)
    return SimpleNamespace(alpha=a, gamma=g, beta=b, phi=ph, pi=float(pi), rho=a + g * float(pi) + b, ktab=kfun)


@dataclass
class Stack:
    keys: list
    R: np.ndarray
    rfd: np.ndarray
    react: np.ndarray
    llm: np.ndarray
    h0: np.ndarray
    lens: np.ndarray


def stack(rows: list[UData]) -> Stack:
    """Left-aligned (name, session) arrays; padding is NaN (variance-neutral, outside the likelihood)."""
    Mn, n = len(rows), max(len(u.R) for u in rows)
    R = np.full((Mn, n), np.nan)
    rfd = np.zeros((Mn, n))
    react = np.zeros((Mn, n), dtype=bool)
    llm = np.zeros((Mn, n), dtype=bool)
    h0 = np.empty(Mn)
    lens = np.empty(Mn, dtype=np.int64)
    for i, u in enumerate(rows):
        k = len(u.R)
        R[i, :k], rfd[i, :k], react[i, :k] = u.R, u.rfd, u.react
        llm[i, :k] = ~u.masked
        llm[i, :WARMUP] = False
        normal = np.isfinite(u.R) & ~u.react
        z = u.R[normal][:FIRST_N]
        if len(z) < FIRST_N:
            raise FitError(f"{u.key}: fewer than {FIRST_N} normal returns for the start value")
        h0[i] = float(np.mean(z * z))
        lens[i] = k
    return Stack(keys=[u.key for u in rows], R=R, rfd=rfd, react=react, llm=llm, h0=h0, lens=lens)


def row_loglik(theta, S: Stack, pi: float, kfun) -> tuple[np.ndarray, np.ndarray]:
    um = dyn(theta, pi, kfun)
    _h, _q, ll, cnt = M.filter_core(um, S.R, S.rfd, S.react, S.h0, S.h0, kfun=kfun, loglik=True, llmask=S.llm)
    return ll, cnt


def qml(S: Stack, pi: float, kfun, starts=STARTS) -> dict:
    """Gaussian QML of (alpha, gamma, beta, phi) pooled over the stacked names (SLSQP, rho <= 0.995)."""
    from scipy.optimize import minimize
    nobs = int(row_loglik(STARTS[0], S, pi, kfun)[1].sum())
    if nobs == 0:
        raise FitError("no likelihood observations")

    def f(th):
        if min(th) < 0 or th[0] + th[1] * pi + th[2] >= 1.0:
            return 1e6
        ll, _ = row_loglik(th, S, pi, kfun)
        v = -float(ll.sum()) / nobs
        return v if math.isfinite(v) else 1e6

    cons = [{"type": "ineq", "fun": lambda th: RHO_MAX - (th[0] + th[1] * pi + th[2])}]
    best = None
    for x0 in starts:
        r = minimize(f, np.array(x0, dtype=float), method="SLSQP", bounds=BOUNDS, constraints=cons,
                     options={"ftol": 1e-12, "maxiter": 400, "eps": 1e-6})
        th = np.clip(r.x, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
        val = f(th)
        if best is None or val < best["obj"]:
            best = {"theta": th, "obj": val, "success": bool(r.success), "message": str(r.message), "nit": int(r.nit),
                    "x0": list(x0)}
    best["nobs"] = nobs
    best["loglik"] = -best["obj"] * nobs
    return best


def _steps(theta) -> np.ndarray:
    return np.array([1e-4, 1e-4, 1e-4, 2e-5])


def qml_se(theta, S: Stack, pi: float, kfun) -> dict:
    """Sandwich standard errors clustered by name: A^-1 B A^-1 with A the numerical Hessian of the total
    log-likelihood and B the outer product of the per-name scores; parameters at a bound (or with rho at its cap)
    are held fixed and get no standard error."""
    th = np.asarray(theta, dtype=float)
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    hs = _steps(th)
    rho_cap = th[0] + th[1] * pi + th[2] >= RHO_MAX - 1e-6
    free = [j for j in range(4) if th[j] - hs[j] >= lo[j] and th[j] + hs[j] <= hi[j]]
    if rho_cap:
        free = [j for j in free if j == 3]
    names = ["alpha", "gamma", "beta", "phi"]
    out = {nm: None for nm in names}
    if not free:
        return {"se": out, "free": [], "note": "every parameter at a bound"}
    ev = {}

    def ll_at(dvec):
        key = tuple(np.round(dvec, 15))
        if key not in ev:
            ev[key] = row_loglik(th + dvec, S, pi, kfun)[0]
        return ev[key]

    p = len(free)
    z = np.zeros(4)
    base = ll_at(z)
    sc = np.zeros((len(base), p))
    Hm = np.zeros((p, p))
    for a_, j in enumerate(free):
        e = np.zeros(4)
        e[j] = hs[j]
        lp, lm = ll_at(e), ll_at(-e)
        sc[:, a_] = (lp - lm) / (2 * hs[j])
        Hm[a_, a_] = (lp.sum() - 2 * base.sum() + lm.sum()) / hs[j] ** 2
    for a_ in range(p):
        for b_ in range(a_ + 1, p):
            j, k = free[a_], free[b_]
            e1, e2 = np.zeros(4), np.zeros(4)
            e1[j], e2[k] = hs[j], hs[k]
            v = (ll_at(e1 + e2).sum() - ll_at(e1 - e2).sum() - ll_at(-e1 + e2).sum() + ll_at(-e1 - e2).sum())
            Hm[a_, b_] = Hm[b_, a_] = v / (4 * hs[j] * hs[k])
    A = -Hm
    B = sc.T @ sc
    try:
        Ai = np.linalg.inv(A)
        V = Ai @ B @ Ai
        se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    for a_, j in enumerate(free):
        out[names[j]] = float(se[a_]) if math.isfinite(se[a_]) else None
    return {"se": out, "free": [names[j] for j in free], "n_clusters": int(len(base)),
            "note": "rho at its cap: only phi free" if rho_cap else ""}


def run_paths(S: Stack, theta, pi: float, kfun) -> tuple[np.ndarray, np.ndarray]:
    um = dyn(theta, pi, kfun)
    out = M.filter_core(um, S.R, S.rfd, S.react, S.h0, S.h0, kfun=kfun, path=True)
    return out[2], out[3]


# ------------------------------------------------------------------------------------------------------ pools

def raw_elements(u: UData, H: np.ndarray, kfun, which: str = "normal") -> tuple[np.ndarray, np.ndarray]:
    """(zg, zc) before centring: (G, I - m) / sigma on the name's pool sessions (which = 'normal') or on its known
    reaction sessions with a valid open (which = 'earn', sigma = the earnings scale given in H)."""
    k = len(u.R)
    h = H[:k]
    sig = np.sqrt(h)
    m = np.log1p(u.rfd) - kfun(sig)
    if which == "normal":
        ok = u.pool_ok
    else:
        ok = u.react_known & u.open_ok & np.isfinite(u.R) & ~u.masked
        ok[:WARMUP] = False
    zg = u.G[ok] / sig[ok]
    zc = (u.R[ok] - u.G[ok] - m[ok]) / sig[ok]
    return zg, zc


def make_pool(zg: np.ndarray, zc: np.ndarray, pool_id: str) -> tuple[np.ndarray, dict]:
    """Centre, scale (6.4), subsample to 20,000; returns (pool, constants) where constants hold the centring and the
    scale factor (applied to fit sessions in the bridge fit) and the full-pool size."""
    zg = np.asarray(zg, dtype=float)
    zc = np.asarray(zc, dtype=float)
    mg, mc = float(np.mean(zg)), float(np.mean(zc))
    f = 1.0 / math.sqrt(float(np.mean(((zg - mg) + (zc - mc)) ** 2)))
    a, _vg, _vc = M.standardize_pool(zg, zc)
    sub = M.subsample_pool(a, pool_id, POOL_CAP)
    return sub, {"mean_g": mg, "mean_c": mc, "scale": f, "n_full": int(len(a)), "n": int(len(sub))}


# --------------------------------------------------------------------------------------------- earnings layer

def earnings_obs(rows: list[UData], Qs: list[np.ndarray]) -> dict:
    """Known-timing reaction sessions after the warm-up, outside masked name-years, with a valid close."""
    out = {"s": [], "R": [], "G": [], "lrf": [], "name": [], "open_ok": []}
    for i, (u, Q) in enumerate(zip(rows, Qs)):
        ok = u.react_known & np.isfinite(u.R) & ~u.masked
        ok[:WARMUP] = False
        if not ok.any():
            continue
        out["s"].append(np.sqrt(Q[:len(u.R)][ok]))
        out["R"].append(u.R[ok])
        out["G"].append(u.G[ok])
        out["lrf"].append(np.log1p(u.rfd[ok]))
        out["name"].append(np.full(int(ok.sum()), i))
        out["open_ok"].append(u.open_ok[ok])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def earn_fit(E: dict, kfun) -> dict:
    """Gaussian QML of (k, alphaE): minimize sum log sigma^2 + eps^2 / sigma^2, sigma = k s^alphaE (6.5)."""
    from scipy.optimize import minimize
    s, R, lrf = E["s"], E["R"], E["lrf"]
    if len(s) < 20:
        raise FitError("fewer than 20 earnings reactions")

    def contrib(x):
        k, aE = math.exp(x[0]), x[1]
        sig = k * np.power(s, aE)
        eps = R - (lrf - kfun(sig))
        return np.log(sig * sig) + eps * eps / (sig * sig)

    def f(x):
        v = float(np.mean(contrib(x)))
        return v if math.isfinite(v) else 1e6

    k0 = math.sqrt(float(np.mean(R * R)) / float(np.mean(s * s)))
    best = None
    for x0 in ((math.log(k0), 1.0), (math.log(k0) + 1.0, 0.7)):
        r = minimize(f, np.array(x0), method="L-BFGS-B", bounds=[(math.log(0.01), math.log(200.0)), (0.2, 2.0)])
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    # sandwich clustered by name
    h = np.array([1e-5, 1e-5])
    g = np.zeros((len(s), 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h[j]
        g[:, j] = -0.5 * (contrib(x + e) - contrib(x - e)) / (2 * h[j])
    names = E["name"].astype(int)
    B = np.zeros((2, 2))
    for nm in np.unique(names):
        sj = g[names == nm].sum(axis=0)
        B += np.outer(sj, sj)
    Hm = np.zeros((2, 2))
    tot = lambda xx: -0.5 * float(np.sum(contrib(xx)))  # noqa: E731
    for j in range(2):
        for k in range(2):
            ej, ek = np.zeros(2), np.zeros(2)
            ej[j], ek[k] = 1e-4, 1e-4
            Hm[j, k] = (tot(x + ej + ek) - tot(x + ej - ek) - tot(x - ej + ek) + tot(x - ej - ek)) / (4e-8)
    try:
        Ai = np.linalg.inv(-Hm)
        V = Ai @ B @ Ai
        se = np.sqrt(np.clip(np.diag(V), 0, None))
    except np.linalg.LinAlgError:
        se = np.array([np.nan, np.nan])
    k = math.exp(x[0])
    return {"k": k, "alphaE": float(x[1]), "se": {"k": float(k * se[0]) if math.isfinite(se[0]) else None,
                                                   "alphaE": float(se[1]) if math.isfinite(se[1]) else None,
                                                   "log_k": float(se[0]) if math.isfinite(se[0]) else None},
            "n_reactions": int(len(s)), "n_names": int(len(np.unique(names))), "obj": float(best.fun),
            "success": bool(best.success)}


def earn_pool(E: dict, k: float, aE: float, kfun) -> tuple[np.ndarray, np.ndarray]:
    ok = E["open_ok"].astype(bool) & np.isfinite(E["G"])
    s, R, G, lrf = E["s"][ok], E["R"][ok], E["G"][ok], E["lrf"][ok]
    sig = k * np.power(s, aE)
    m = lrf - kfun(sig)
    return G / sig, (R - G - m) / sig


# ------------------------------------------------------------------------------------------------- bridge fit

def bridge_data(rows: list[UData], Hs: list[np.ndarray], kfun, consts: dict, v_c: float) -> dict:
    out = {k: [] for k in ("g", "x", "lh", "ll", "sig", "u2")}
    for u, H in zip(rows, Hs):
        ok = u.pool_ok & np.isfinite(u.LH) & np.isfinite(u.LL)
        if not ok.any():
            continue
        sig = np.sqrt(H[:len(u.R)][ok])
        g, x = u.G[ok], u.R[ok]
        m = np.log1p(u.rfd[ok]) - kfun(sig)
        zc = consts["scale"] * ((x - g - m) / sig - consts["mean_c"])
        out["g"].append(g)
        out["x"].append(x)
        out["lh"].append(u.LH[ok])
        out["ll"].append(u.LL[ok])
        out["sig"].append(sig)
        out["u2"].append(zc * zc / v_c)
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def _bridge_terms(D: dict, v_c: float, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(A, y): the bridge exponent numerator A (p = exp(-A / kappa)) and the exceedance indicator, (n, 8)."""
    g, x, sig = D["g"][:, None], D["x"][:, None], D["sig"][:, None]
    unit = BRIDGE_STEP * sig * math.sqrt(v_c)
    s2 = sig * sig * v_c
    if side == "high":
        b = np.maximum(g, x) + BRIDGE_J[None, :] * unit
        A = 2.0 * (b - g) * (b - x) / s2
        y = D["lh"][:, None] >= b
    else:
        b = np.minimum(g, x) - BRIDGE_J[None, :] * unit
        A = 2.0 * (g - b) * (x - b) / s2
        y = D["ll"][:, None] <= b
    return A, y.astype(float)


def _bridge_ll(par, terms, u2):
    k0, k1 = par
    tot, grad = 0.0, np.zeros(2)
    sess = np.zeros((len(u2), 2))
    for A, y in terms:
        kap = (k0 + k1 * u2)[:, None]
        r = A / kap
        p = np.exp(-r)
        l1p = np.log(-np.expm1(-np.maximum(r, 1e-300)))
        tot += float(np.sum(y * (-r) + (1 - y) * l1p))
        dk = (A / (kap * kap)) * (y - (1 - y) * p / np.maximum(1 - p, 1e-300))
        dks = dk.sum(axis=1)
        sess[:, 0] += dks
        sess[:, 1] += dks * u2
    grad = sess.sum(axis=0)
    return tot, grad, sess


def bridge_fit(D: dict, v_c: float, sides=("high", "low")) -> dict:
    from scipy.optimize import minimize
    u2 = D["u2"]
    if len(u2) == 0:
        raise FitError("no sessions with a valid open, high and low for the bridge fit")
    terms = [_bridge_terms(D, v_c, s) for s in sides]
    nobs = len(u2) * len(BRIDGE_J) * len(sides)

    def f(p):
        v, g, _ = _bridge_ll(p, terms, u2)
        return -v / nobs, -g / nobs

    r = minimize(f, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B", bounds=[(1e-3, 100.0), (0.0, 100.0)])
    par = r.x
    # sandwich clustered by session
    _, _, sess = _bridge_ll(par, terms, u2)
    B = sess.T @ sess
    Hm = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = 1e-5 * max(1.0, abs(par[j]))
        lo_ok = par[j] - e[j] >= (1e-3 if j == 0 else 0.0)
        gp = _bridge_ll(par + e, terms, u2)[1]
        gm = _bridge_ll(par - e, terms, u2)[1] if lo_ok else _bridge_ll(par, terms, u2)[1]
        Hm[:, j] = (gp - gm) / (2 * e[j] if lo_ok else e[j])
    Hm = 0.5 * (Hm + Hm.T)
    try:
        Ai = np.linalg.inv(-Hm)
        V = Ai @ B @ Ai
        se = np.sqrt(np.clip(np.diag(V), 0, None))
    except np.linalg.LinAlgError:
        se = np.array([np.nan, np.nan])
    obs = {}
    for s, (A, y) in zip(sides, terms):
        kap = (par[0] + par[1] * u2)[:, None]
        obs[s] = {"rate_obs": [float(v) for v in y.mean(axis=0)],
                  "rate_fit": [float(v) for v in np.exp(-A / kap).mean(axis=0)],
                  "rate_textbook": [float(v) for v in np.exp(-A).mean(axis=0)]}
    return {"kappa0": float(par[0]), "kappa1": float(par[1]), "se0": float(se[0]), "se1": float(se[1]),
            "n_sessions": int(len(u2)), "loglik": -float(r.fun) * nobs, "success": bool(r.success), "check": obs}


def bridge_constants(D: dict, v_c: float) -> dict:
    """Highs and lows share (kappa0, kappa1) unless their separate fits differ by more than two standard errors of
    the difference in either constant (then split)."""
    joint = bridge_fit(D, v_c, ("high", "low"))
    hi = bridge_fit(D, v_c, ("high",))
    lo = bridge_fit(D, v_c, ("low",))
    z0 = abs(hi["kappa0"] - lo["kappa0"]) / max(math.hypot(hi["se0"], lo["se0"]), 1e-300)
    z1 = abs(hi["kappa1"] - lo["kappa1"]) / max(math.hypot(hi["se1"], lo["se1"]), 1e-300)
    split = bool(z0 > 2.0 or z1 > 2.0)
    if split:
        k = {"kappa0": hi["kappa0"], "kappa1": hi["kappa1"], "kappa0_lo": lo["kappa0"], "kappa1_lo": lo["kappa1"]}
    else:
        k = {"kappa0": joint["kappa0"], "kappa1": joint["kappa1"], "kappa0_lo": joint["kappa0"],
             "kappa1_lo": joint["kappa1"]}
    k.update({"kappa_split": split, "kappa_z": [float(z0), float(z1)],
              "kappa_fits": {"joint": joint, "high": hi, "low": lo}})
    return k


# ------------------------------------------------------------------------------------------------------ costs

def costs_section(costs_csv: Path = None, universe_csv: Path = None) -> dict:
    """Per pair (`<underlying>_L<signed L>` of the three model groups): c (the table's cost), cost_basis and c_dev =
    expense ratio + the median (c_fit_dev - expense ratio) of the c_fit_dev pairs with the same signed L (O2)."""
    c = pd.read_csv(COSTS_CSV if costs_csv is None else costs_csv)
    u = pd.read_csv(UNIVERSE_CSV if universe_csv is None else universe_csv)
    c = c[c["group"].isin(DATASET_GROUPS)].copy()
    er_t = {str(t): float(v) for t, v in zip(u["ticker"], u["expense_ratio"]) if pd.notna(v)}

    def er_of(rec) -> float | None:
        fs = [f for f in str(rec.funds if pd.notna(rec.funds) else "").split(";") if f]
        v = [er_t[f] for f in fs if f in er_t]
        if not v:
            sub = u[(u["underlying_key"].astype(str) == str(rec.underlying)) & (u["leverage"] == rec.L)]
            v = [float(x) for x in sub["expense_ratio"] if pd.notna(x)]
        return float(np.median(v)) if v else None

    c["er"] = [er_of(r) for r in c.itertuples(index=False)]
    dev = c[(c["own_basis"] == "c_fit_dev") & c["er"].notna() & c["c_own"].notna()]
    med = {float(L): float(np.median(g["c_own"] - g["er"])) for L, g in dev.groupby("L")}
    med_all = float(np.median(dev["c_own"] - dev["er"])) if len(dev) else None
    out = {}
    for r in c.itertuples(index=False):
        L = float(r.L)
        m = med.get(L, med_all)
        er = None if (r.er is None or not math.isfinite(float(r.er))) else float(r.er)
        out[str(r.file)] = {"underlying": str(r.underlying), "L": L, "c": float(r.cost),
                            "cost_basis": (str(r.own_basis) if pd.notna(r.own_basis) else "prior"),
                            "expense_ratio": er,
                            "c_dev": (None if (er is None or m is None) else float(er + m)),
                            "c_dev_rule": ("ER + median(c_fit_dev - ER) of the c_fit_dev pairs with L = "
                                           f"{L:+g}" if L in med else "ER + median over all c_fit_dev pairs")}
    return {"pairs": out, "median_c_fit_dev_minus_er": {f"{k:+g}": v for k, v in sorted(med.items())},
            "n_c_fit_dev_pairs": int(len(dev))}


# ------------------------------------------------------------------------------------------------------- fit

def _group_fit(rows: list[UData], pass_pi: float, kfun, log) -> dict:
    S = stack(rows)
    r = qml(S, pass_pi, kfun)
    log(f"    qml: theta={np.round(r['theta'], 5).tolist()} loglik={r['loglik']:.1f} nobs={r['nobs']} "
        f"ok={r['success']} nit={r['nit']}")
    return {"S": S, "fit": r}


def fit(through: str = DEV_END, log=print, keys: dict | None = None) -> dict:
    """The DEV fit through `through` (<= 2018-12-31). Returns {"doc", "pools", "trial"} (nothing written)."""
    through = str(pd.Timestamp(through).date())
    if pd.Timestamp(through) > pd.Timestamp(DEV_END):
        raise FitError(f"the fit window must end on or before {DEV_END}")
    t0 = _dt.datetime.now(_dt.timezone.utc)
    keys = fit_keys() if keys is None else dict(keys)
    rates = LD.load_rates(end=through)
    reports = load_reports()
    masks, earn_names = load_masks()
    dups = _duplicates(list(keys))
    data: dict = {}
    status: dict = {}
    for key, grp in keys.items():
        try:
            data[key] = load_series(key, grp, through, rates, reports, masks, earn_names)
            status[key] = "fit"
        except FileNotFoundError:
            status[key] = "no_bars"
        except FitError as exc:
            status[key] = f"no_dev_rows ({exc})"
    log(f"  loaded {len(data)} of {len(keys)} underlyings through {through}")
    for k, p in dups.items():
        if k in data:
            data[k].dup_of = p
    pools: dict = {}
    groups: dict = {}
    gstate: dict = {}
    order = ("broad", "sector", "single")
    for grp in order:
        rows = [u for u in data.values() if u.group == grp and u.enough and u.dup_of is None]
        log(f"  group {grp}: {len(rows)} names with enough history")
        if not rows:
            raise FitError(f"group {grp}: no name with enough DEV history")
        S0 = stack(rows)
        n_days = int(row_loglik(STARTS[0], S0, 0.5, M.gauss_k)[1].sum())
        borrowed = grp != "broad" and n_days < MIN_NAME_DAYS
        if borrowed:                                   # broad's dynamics (alpha, gamma, beta, phi, pi) and K
            b = gstate["broad"]
            th1, th2, pi1, k1 = b["theta1"], b["theta2"], b["pi1"], b["k1"]
            p1 = {"theta": th1, "loglik": None, "nobs": n_days, "success": True}
            p2 = {"theta": th2, "loglik": None, "nobs": n_days, "success": True}
            se = {"se": {}, "note": "broad's dynamics (fewer than 5,000 likelihood name-days)"}
            S = S0
        else:
            log("   pass 1 (pi = 1/2, Gaussian K)")
            p1 = _group_fit(rows, 0.5, M.gauss_k, log)["fit"]
            th1 = p1["theta"]
            H1, _ = run_paths(S0, th1, 0.5, M.gauss_k)
            zg, zc = _collect(rows, H1, M.gauss_k)
            pool1, c1 = make_pool(zg, zc, f"grp:{grp}")
            pi1 = M.pool_pi(pool1)
            k1 = _ktab(pool1)
            log(f"   pass 2 (pi = {pi1:.4f}, pass-1 pool K)")
            g2 = _group_fit(rows, pi1, k1, log)
            p2 = g2["fit"]
            th2 = p2["theta"]
            S = g2["S"]
            se = qml_se(th2, S, pi1, k1)
        H2, Q2 = run_paths(S, th2, pi1, k1)
        zg, zc = _collect(rows, H2, k1)
        gpool, gconst = make_pool(zg, zc, f"grp:{grp}")
        pools[f"grp:{grp}"] = gpool
        k2 = _ktab(gpool)
        vg, vc = float(np.mean(gpool[:, 0] ** 2)), float(np.mean(gpool[:, 1] ** 2))
        log(f"   pool grp:{grp}: {gconst['n_full']} elements (kept {gconst['n']}), v_g={vg:.4f} v_c={vc:.4f}")
        # own pools
        own = {}
        for i, u in enumerate(rows):
            zg_i, zc_i = raw_elements(u, H2[i], k1)
            if len(zg_i) >= OWN_MIN:
                pid = f"own:{u.key}"
                op, oc = make_pool(zg_i, zc_i, pid)
                pools[pid] = op
                own[u.key] = {"pool": pid, "n_full": oc["n_full"], "n": oc["n"]}
        # bridge
        D = bridge_data(rows, [H2[i] for i in range(len(rows))], k2, gconst, vc)
        kap = bridge_constants(D, vc)
        log(f"   bridge: kappa0={kap['kappa0']:.4f} kappa1={kap['kappa1']:.4f} split={kap['kappa_split']} "
            f"(lo {kap['kappa0_lo']:.4f}, {kap['kappa1_lo']:.4f}); {kap['kappa_fits']['joint']['n_sessions']} sessions")
        a, gm, b, ph = (float(x) for x in th2)
        groups[grp] = {
            "alpha": a, "gamma": gm, "beta": b, "phi": ph, "pi": float(pi1), "pi_pool": float(M.pool_pi(gpool)),
            "rho": a + gm * float(pi1) + b,
            "kappa0": kap["kappa0"], "kappa1": kap["kappa1"], "kappa0_lo": kap["kappa0_lo"],
            "kappa1_lo": kap["kappa1_lo"], "kappa_split": kap["kappa_split"], "kappa_z": kap["kappa_z"],
            "kappa_fits": kap["kappa_fits"],
            "v_g": vg, "v_c": vc, "phi_g": vg / (vg + vc), "n_names": len(rows), "names": [u.key for u in rows],
            "n_name_days": int(p2["nobs"]), "loglik": p2["loglik"], "se": se.get("se", {}), "se_note": se.get("note", ""),
            "pool": f"grp:{grp}", "pool_n_full": gconst["n_full"], "pool_n": gconst["n"],
            "pool_constants": {k: gconst[k] for k in ("mean_g", "mean_c", "scale")},
            "dynamics_from": "broad" if borrowed else grp,
            "pass1": {"alpha": float(th1[0]), "gamma": float(th1[1]), "beta": float(th1[2]), "phi": float(th1[3]),
                      "loglik": p1.get("loglik"), "pi_out": float(pi1)},
            "qml": {"success": bool(p2.get("success")), "message": p2.get("message", ""), "nit": p2.get("nit"),
                    "x0": p2.get("x0")},
            "fit_window": [FIT_START[grp], through],
        }
        gstate[grp] = {"theta1": th1, "pi1": pi1, "k1": k1, "theta2": th2, "rows": rows, "H2": H2, "Q2": Q2,
                       "own": own}
    # earnings (single group)
    st = gstate["single"]
    E = earnings_obs(st["rows"], [st["Q2"][i] for i in range(len(st["rows"]))])
    e1 = earn_fit(E, M.gauss_k)
    zg, zc = earn_pool(E, e1["k"], e1["alphaE"], M.gauss_k)
    ep1, _ = make_pool(zg, zc, "earn:single")
    ke1 = _ktab(ep1)
    e2 = earn_fit(E, ke1)
    zg, zc = earn_pool(E, e2["k"], e2["alphaE"], ke1)
    epool, econst = make_pool(zg, zc, "earn:single")
    pools["earn:single"] = epool
    log(f"  earnings: k={e2['k']:.4f} alphaE={e2['alphaE']:.4f} n={e2['n_reactions']} pool={econst['n_full']}")
    rep_counts = {"am": 0, "pm": 0, "unknown": 0}
    for key, u in data.items():
        if u.group != "single":
            continue
        for rd, tm in reports.get(key, []):
            if FIT_START["single"] <= rd <= through:
                t = (tm or "").strip().lower()
                rep_counts[t if t in ("am", "pm") else "unknown"] += 1
    masked_years = sum(len([y for y in v if int(EARN_START[:4]) <= y <= int(through[:4])]) for k, v in masks.items()
                       if keys.get(k) == "single")
    earnings = {"k": e2["k"], "alphaE": e2["alphaE"], "se": e2["se"], "n_reactions": e2["n_reactions"],
                "n_names": e2["n_names"], "v_c_E": float(np.mean(epool[:, 1] ** 2)),
                "v_g_E": float(np.mean(epool[:, 0] ** 2)), "pool": "earn:single", "pool_n_full": econst["n_full"],
                "pool_n": econst["n"], "timing_counts": rep_counts, "masked_name_years": int(masked_years),
                "pass1": {"k": e1["k"], "alphaE": e1["alphaE"]}, "fit_window": [EARN_START, through],
                "bridge": "group kappa with v_c_E (6.5)"}
    # underlyings
    und = {}
    for key, grp in keys.items():
        u = data.get(key)
        if u is None:
            und[key] = {"model_group": grp, "dev_sessions": 0, "enough_history": False, "w_own": 0.0,
                        "own_pool": None, "status": status[key], "duplicate_of": dups.get(key)}
            continue
        prim = u.dup_of or key
        own = gstate[grp]["own"].get(prim)
        pu = data.get(prim, u)
        und[key] = {"model_group": grp, "dev_sessions": int(u.n_valid_close), "enough_history": bool(pu.enough),
                    "w_own": W_OWN if (own and pu.enough) else 0.0,
                    "own_pool": own["pool"] if (own and pu.enough) else None,
                    "own_pool_n_full": own["n_full"] if own else 0,
                    "first_dev": str(pd.Timestamp(u.dates[0]).date()), "last_dev": str(pd.Timestamp(u.dates[-1]).date()),
                    "status": status[key], "duplicate_of": u.dup_of, "src": u.src, "notes": u.notes}
    # inputs and hashes
    syms = sorted({s for u in data.values() for s in u.symbols})
    inputs = []
    for s in syms:
        try:
            inputs.append(bars_slice_sha(s))
        except FileNotFoundError:
            continue
    inputs.append(rates_slice_sha())
    inputs.append(vix_slice_sha())
    inputs.append(earnings_slice_sha(EARN_CSV))
    inputs.append(plain_file(EARN_JSON, "earnings_json"))
    inputs.append(plain_file(COSTS_CSV, "costs"))
    inputs.append(plain_file(UNIVERSE_CSV, "universe"))
    meta = {"spec": M.SPEC_VERSION, "model": M.MODEL_VERSION, "comparator": M.CMP_VERSION, "synthetic": False,
            "through": through, "fit_windows": {g: [FIT_START[g], through] for g in order},
            "earnings_window": [EARN_START, through],
            "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "code_git_sha": _git_sha(), "code_sha256": {p.name: M.sha256_file(p) for p in
                                                        (HERE / "fy_model.py", HERE / "fy_fit.py")},
            "input_files": inputs, "data_manifest_sha256": M.sha256_file(LD.MANIFEST) if LD.MANIFEST.exists() else None,
            "letf_costs_sha256": M.sha256_file(COSTS_CSV), "letf_universe_sha256": M.sha256_file(UNIVERSE_CSV),
            "rules": RULES, "n_underlyings": len(keys), "n_loaded": len(data),
            "fit_seconds": None}
    doc = {"meta": meta, "groups": groups, "earnings": earnings, "underlyings": und, "costs": costs_section(),
           "timing": {}, "calibration": {}}
    doc.update(M.default_doc_sections())
    meta["fit_seconds"] = round((_dt.datetime.now(_dt.timezone.utc) - t0).total_seconds(), 1)
    doc = json.loads(json.dumps(clean(doc), allow_nan=False))
    trial = trial_record(doc, through)
    return {"doc": doc, "pools": pools, "trial": trial}


def _collect(rows: list[UData], H: np.ndarray, kfun) -> tuple[np.ndarray, np.ndarray]:
    zg, zc = [], []
    for i, u in enumerate(rows):
        a, b = raw_elements(u, H[i], kfun)
        zg.append(a)
        zc.append(b)
    zg, zc = np.concatenate(zg), np.concatenate(zc)
    if len(zg) == 0:
        raise FitError("no pool elements")
    return zg, zc


def _ktab(pool: np.ndarray) -> M.KTable:
    return M.KTable([(1.0, pool[:, 0] + pool[:, 1])])


def clean(o):
    """JSON-ready copy: numpy scalars and arrays to Python, non-finite floats to None, tuples to lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (set, frozenset)):
        return sorted(clean(v) for v in o)
    return o


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def _git_sha() -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def trial_record(doc: dict, through: str) -> dict:
    import letf_engine as LE
    settings = {"model": M.MODEL_VERSION, "spec": M.SPEC_VERSION, "through": through, "rules": RULES,
                "warmup": WARMUP, "enough": ENOUGH, "own_min": OWN_MIN, "w_own": W_OWN, "pool_cap": POOL_CAP}
    g = doc["groups"]
    return {"timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "spec_hash": LE.spec_hash(settings), "family": "fy-fc-1.0-fit",
            "variant": f"fit_through_{through}", "window": {"start": DEV_START, "end": through},
            "metrics": {grp: {"alpha": g[grp]["alpha"], "gamma": g[grp]["gamma"], "beta": g[grp]["beta"],
                              "phi": g[grp]["phi"], "loglik": g[grp]["loglik"], "n_name_days": g[grp]["n_name_days"],
                              "kappa0": g[grp]["kappa0"], "kappa1": g[grp]["kappa1"]} for grp in g}
            | {"earnings": {"k": doc["earnings"]["k"], "alphaE": doc["earnings"]["alphaE"],
                            "n": doc["earnings"]["n_reactions"]}},
            "notes": "DEV fit of the leveraged-fund forecast model (LIVE_LETF 6.11); no trading rule evaluated"}


def write(res: dict, prefix, sha_path=None, register: bool = True) -> M.Params:
    prefix = Path(prefix)
    sp = Path(sha_path) if sha_path else prefix.with_suffix(".sha256")
    return write_paths(res, prefix.with_suffix(".json"), prefix.with_suffix(".npz"), sp, register)


def write_paths(res: dict, jp, npz, sp, register: bool = True) -> M.Params:
    """Write the parameter JSON, its pools and its .sha256 (fy_model.write_params) and register the trial line."""
    jp, npz, sp = Path(jp), Path(npz), Path(sp)
    p = M.write_params(res["doc"], res["pools"], jp, npz, sp)
    if register:
        import letf_engine as LE
        rec = dict(res["trial"])
        rec["metrics"] = dict(rec["metrics"])
        rec["metrics"]["param_sha256"] = p.sha256
        rec["metrics"]["files"] = [_rel(jp), _rel(npz)]
        LE.register_trial(rec)
    return p


# --------------------------------------------------------------------------------------------- check-slices

def check_slices(params_json=None) -> dict:
    """Recompute the DEV-slice hash of every input file recorded in a parameter file (guarded loaders, DEV only)."""
    pj = Path(params_json) if params_json else M.PARAMS_JSON
    doc = json.loads(Path(pj).read_text())
    changed, checked = [], 0
    for rec in doc["meta"].get("input_files", []):
        if not rec.get("dev_slice_sha256"):
            continue
        kind = rec["kind"]
        try:
            if kind == "bars":
                now = bars_slice_sha(rec["symbol"])
            elif kind == "rates":
                now = rates_slice_sha()
            elif kind == "vix":
                now = vix_slice_sha()
            elif kind == "earnings":
                now = earnings_slice_sha(ROOT / rec["path"])
            else:
                continue
        except FileNotFoundError as exc:
            changed.append({"path": rec["path"], "change": f"missing: {exc}"})
            continue
        checked += 1
        if now["dev_slice_sha256"] != rec["dev_slice_sha256"]:
            changed.append({"path": rec["path"], "change": "dev_slice", "was": rec["dev_slice_sha256"][:16],
                            "now": now["dev_slice_sha256"][:16]})
    return {"status": "ok" if not changed else "changed", "params": _rel(pj), "n_checked": checked,
            "changed": changed}


# ------------------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fy_fit.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--through", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--sha", default=None)
    f.add_argument("--no-trial", action="store_true")
    c = sub.add_parser("check-slices")
    c.add_argument("--params", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        res = fit(a.through, log=lambda m: print(m, file=sys.stderr, flush=True))
        p = write(res, a.out, a.sha, register=not a.no_trial)
        print(json.dumps({"status": "ok", "through": a.through, "sha256": p.sha256, "model_version": p.model_version,
                          "json": str(Path(a.out).with_suffix(".json"))}))
        return 0
    r = check_slices(a.params)
    print(json.dumps(r))
    return 0 if r["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
