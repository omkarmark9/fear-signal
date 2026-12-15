"""Event studies on daily single-stock panels (research only; no orders).

Inputs (long format, one row per ticker and session)
----------------------------------------------------
prices  date, ticker, open, high, low, close, adj_close, volume (daily, 2022+).
market  the same columns for SPY, QQQ, SMH, ^VIX, ^VIX3M (may also sit inside
        ``prices``).
events  ticker, event_type, event_date, plus optional numeric dose columns.
        Day 0 is the first session whose close reflects the event's forced
        flow or information (an index addition effective before Monday's
        open: the prior Friday; a lock-up release at 06:00 ET Tuesday:
        Tuesday). A date that is not a session moves to the next session (at
        most ``max_shift_days`` calendar days later) and is flagged
        ``day0_shifted``.

Returns are simple close-to-close returns of ``adj_close`` on the session
calendar of the benchmark. A session missing for a stock gives NaN returns for
that session and the next one; nothing is forward-filled.

Methods
-------
1. Abnormal returns AR = r_i - beta_i r_m (``build_panel``, ``ar_matrix``).
   Default (``shrink='bayes'``, the brief's rule):
   beta_i: OLS slope (with intercept) on the pre-event window ``est_window``
   (default sessions [-250, -21]) when it has >= ``min_clean`` (40) clean
   days; clean = both returns present and the session outside [-10, +10]
   around ANY event of that ticker. Otherwise a shrunk panel prior: prior mean
   and variance from the events that do have their own beta (mean of the OLS
   betas; variance = cross-sectional variance minus the mean sampling
   variance, floored), or a user prior; with >= ``min_update`` clean days the
   prior is updated by the event's own OLS slope (precision-weighted), else
   the prior mean is used. The intercept is NOT subtracted (alpha estimated
   from a short pre-event window is noise and, for recent IPOs, mostly
   drift). Pre-registered alternative (``est_window='all', shrink='nk'``):
   OLS on all of the name's clean sessions, shrunk to the panel median with
   weight n / (n + 60). ``model='raw'`` gives AR = r_i (beta 0);
   ``model='beta1'`` gives AR = r_i - r_m (beta 1). Benchmark: QQQ
   (default), SPY or SMH.
2. CAR[a, b] = sum of ARs (``car``); BHAR[a, b] = prod(1 + r_i) -
   prod(1 + beta r_m) (``bhar``), for longer windows.
3. Independent episodes (``merge_episodes``): same-type events whose
   [day0 + a, day0 + b] windows overlap in sessions, or whose starts are
   within ``k`` sessions (default 5) of the previous event's start (single
   linkage), form one equal-weighted episode. ``build_panel(...,
   episode_rule='day0')`` merges on day 0 alone (the pre-registered rule);
   the KP factor then covers any remaining window overlap between episodes.
4. Episode-level inference (``event_test``): cross-sectional t; the
   Boehmer-Musumeci-Poulsen (1991) standardized test with the Kolari-Pynnonen
   (2010) adjustment; a wild cluster bootstrap p-value (Rademacher, null
   imposed, clusters = calendar months, exact enumeration when 2^G <= B);
   an exact sign test. ``calendar_time_alpha``: calendar-time portfolio alpha
   with a Newey-West t for long windows.
   Standardization: SCAR = CAR / sd(CAR), sd^2 = sigma^2 L + (sum r_m)^2
   Var(beta) (prediction error of the slope; no intercept term because the
   intercept is not subtracted). An episode is standardized as a portfolio
   (Jaffe-Mandelker): sigma from the equal-weighted mean of its members'
   estimation-window residuals, aligned by date. KP adjustment:
   t_BMP sqrt((1 - r) / (1 + (N - 1) r)), where r is the mean over all pairs
   of rho_ij |W_i & W_j| / sqrt(L_i L_j): rho_ij is the correlation of the
   two units' estimation-period residuals (on >= 20 common dates) and the
   overlap factor is the share of the two event windows that coincide. With
   every event on one date this is KP's r_bar; for disjoint windows (as
   same-type episodes are by construction) it is 0, i.e. no adjustment.
   Discovery / holdout reads: ``subset_panel(panel, period='discovery' |
   'holdout')`` keeps the full panel's betas, sigmas and residuals.
5. Dose response (``dose_response``): CAR ~ a + b g(dose), g in identity,
   sqrt, log1p (signed: g(-d) = -g(d)), CR1 standard errors clustered by
   episode, t with G - 1 degrees of freedom, and a prediction interval for a
   new event. Empirical-Bayes shrinkage of per-type means (``eb_shrink``,
   DerSimonian-Laird tau^2).
6. Multiple testing (``adjust_pvalues``, ``stepm_matrix``, ``stepm_episodes``,
   ``stepm_calendar``, ``run_hypotheses``): Holm (the repo's
   ``gates.holm``), Benjamini-Hochberg, Romano-Wolf StepM (the repo's
   ``multitest.stepm``; stationary bootstrap, block 1 = iid for episodes).
7. Regime tags (``regime_tags``, ``tags_at``): VIX band (calm < 20,
   elevated 20-30, high >= 30), VIX/VIX3M >= 1 flag, selloff day (VIX close
   >= 1.25 x mean of the prior 50 closes), broad selloff (SPY 5-session
   return <= -3%), sector-only selloff (SMH 5-session <= -5% while SPY
   5-session > -2%).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "MODELS", "TRANSFORMS", "DISCOVERY_END", "HOLDOUT_START", "EventPanel", "repo_modules",
    "to_wide", "simple_returns", "build_panel", "abnormal_returns", "ar_matrix", "session_dates",
    "car", "bhar", "scar", "merge_episodes", "merge_intervals", "episode_frame", "episode_counts",
    "event_test", "event_test_by_type", "wild_cluster_bootstrap_mean", "bmp_kp", "kp_rbar",
    "calendar_time_alpha", "calendar_ar_series", "dose_response", "eb_shrink", "type_means",
    "eb_type_means", "holm_adjusted", "bh_qvalues", "adjust_pvalues", "stepm_matrix",
    "stepm_episodes", "stepm_calendar", "run_hypotheses", "regime_tags", "tags_at", "period_of",
    "subset_panel", "EPISODE_RULES",
]

MODELS = ("market", "raw", "beta1")
EPISODE_RULES = ("window", "day0")
REPO_SRC = os.environ.get("FEARSIGNAL_SRC", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
DISCOVERY_END = pd.Timestamp("2024-12-31")
HOLDOUT_START = pd.Timestamp("2025-01-01")
TRADING_DAYS = 252
_KEYS = ("ticker", "event_type", "event_date")


def _sqrt_signed(d):
    d = np.asarray(d, float)
    return np.sign(d) * np.sqrt(np.abs(d))


def _log1p_signed(d):
    d = np.asarray(d, float)
    return np.sign(d) * np.log1p(np.abs(d))


TRANSFORMS = {"identity": lambda d: np.asarray(d, float), "sqrt": _sqrt_signed, "log1p": _log1p_signed}


# ------------------------------------------------------------------ helpers
def repo_modules():
    """The repo's multiple-testing modules ``(gates, multitest)``, imported read-only.

    Bytecode writing is switched off during the import so nothing is written
    next to the repo's sources."""
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        try:
            from fearsignal.trading import gates, multitest
        except ImportError:
            if REPO_SRC not in sys.path:
                sys.path.append(REPO_SRC)
            from fearsignal.trading import gates, multitest
    finally:
        sys.dont_write_bytecode = prev
    return gates, multitest


def _need(df: pd.DataFrame, cols: Iterable[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")


def _dates(x):
    """Naive, normalized timestamps from strings, datetimes or tz-aware values."""
    d = pd.to_datetime(x)
    if isinstance(d, pd.Series):
        if d.dt.tz is not None:
            d = d.dt.tz_localize(None)
        return d.dt.normalize()
    if isinstance(d, pd.DatetimeIndex):
        if d.tz is not None:
            d = d.tz_localize(None)
        return d.normalize()
    if d.tzinfo is not None:  # scalar Timestamp
        d = d.tz_localize(None)
    return d.normalize()


def _window(w, name: str) -> tuple[int, int]:
    a, b = int(w[0]), int(w[1])
    if b < a:
        raise ValueError(f"{name}: end {b} < start {a}")
    return a, b


def _p_from_t(t: float, df: float, alternative: str) -> float:
    if not np.isfinite(t) or df <= 0:
        return float("nan")
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t), df))
    if alternative == "greater":
        return float(stats.t.sf(t, df))
    if alternative == "less":
        return float(stats.t.cdf(t, df))
    raise ValueError(f"alternative must be two-sided, greater or less, not {alternative!r}")


def period_of(dates) -> np.ndarray:
    """'discovery' for dates <= 2024-12-31, 'holdout' from 2025-01-01."""
    d = pd.DatetimeIndex(_dates(pd.Series(dates)))
    return np.where(d <= DISCOVERY_END, "discovery", "holdout")


# ------------------------------------------------------------------ data
def to_wide(prices: pd.DataFrame, field: str = "adj_close", tickers: Iterable[str] | None = None) -> pd.DataFrame:
    """Long -> wide (sessions x tickers) for one price field.

    ``adj_close`` falls back to ``close`` when the column is absent. Duplicate
    (date, ticker) rows with different values raise."""
    _need(prices, ("date", "ticker"), "prices")
    f = field
    if f not in prices.columns:
        if f == "adj_close" and "close" in prices.columns:
            f = "close"
        else:
            raise ValueError(f"prices has no column {field!r}")
    df = pd.DataFrame({"date": _dates(prices["date"]).to_numpy(),
                       "ticker": prices["ticker"].astype(str).to_numpy(),
                       "v": pd.to_numeric(prices[f], errors="coerce").to_numpy(float)})
    if tickers is not None:
        df = df[df["ticker"].isin([str(t) for t in tickers])]
    df = df.drop_duplicates()
    dup = df.duplicated(["date", "ticker"])
    if dup.any():
        ex = df.loc[dup, ["date", "ticker"]].head(3).to_dict("records")
        raise ValueError(f"{int(dup.sum())} conflicting duplicate (date, ticker) rows, e.g. {ex}")
    w = df.pivot(index="date", columns="ticker", values="v").sort_index()
    w.columns.name = None
    w.index.name = "date"
    return w.astype(float)


def simple_returns(wide: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close simple returns; non-positive prices count as missing."""
    w = wide.where(wide > 0)
    return w / w.shift(1) - 1.0


# ------------------------------------------------------------------ panel
@dataclass
class EventPanel:
    """Everything an event study needs, on one session calendar.

    meta      one row per event (index ``event_id``): ticker, event_type,
              event_date, day0, i0 (session index of day 0), day0_shifted,
              n_clean, beta, var_beta, beta_source, beta_ols, sigma, col, and
              any dose columns.
    calendar  sessions of the benchmark.
    returns   calendar x ticker simple returns.
    market    benchmark simple returns on the calendar.
    resid     event_id -> estimation-window residuals (Series by date).
    dropped   events not placed, with the reason.
    prior     beta prior used: {'mu', 'tau', 'source', 'n_events', 'shrink'}.
    episode_rule  'window' (windows overlap or starts within k sessions) or
              'day0' (day 0s within k sessions; windows ignored).
    """

    meta: pd.DataFrame
    calendar: pd.DatetimeIndex
    returns: pd.DataFrame
    market: pd.Series
    model: str
    benchmark: str
    days: tuple[int, int]
    resid: dict = field(default_factory=dict)
    dropped: pd.DataFrame = field(default_factory=pd.DataFrame)
    prior: dict = field(default_factory=dict)
    dose_columns: tuple = ()
    min_sigma_obs: int = 10
    episode_rule: str = "window"

    @property
    def ar(self) -> pd.DataFrame:
        """Event x relative-day abnormal returns for ``days``."""
        return ar_matrix(self)

    @property
    def n(self) -> int:
        return len(self.calendar)


def _ols(y: np.ndarray, x: np.ndarray):
    n = len(y)
    if n < 3:
        return None
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    if sxx <= 0:
        return None
    b = float(((x - xm) * (y - ym)).sum() / sxx)
    a = float(ym - b * xm)
    e = y - a - b * x
    s2 = float((e ** 2).sum() / (n - 2))
    return {"a": a, "b": b, "s2": s2, "sxx": sxx, "se2": s2 / sxx, "e": e}


def build_panel(prices: pd.DataFrame, events: pd.DataFrame, *, market: pd.DataFrame | None = None,
                benchmark: str = "QQQ", model: str = "market", days: tuple[int, int] = (-20, 40),
                est_window: tuple[int, int] | str = (-250, -21), min_clean: int = 40,
                exclude: tuple[int, int] = (-10, 10), beta_prior: tuple[float, float] | None = None,
                min_update: int = 10, min_sigma_obs: int = 10, prior_min_events: int = 3,
                tau2_floor: float = 0.01, default_prior: tuple[float, float] = (1.0, 0.5),
                max_shift_days: int = 5, shrink: str = "bayes", shrink_k: float = 60.0,
                episode_rule: str = "window") -> EventPanel:
    """Place events on the benchmark's sessions and estimate each event's beta.

    est_window: sessions relative to day 0 (default [-250, -21]), or 'all' =
    every session of the name outside [exclude] of any of its events
    (post-event sessions included: fine for an ex-post study, look-ahead for
    a live signal).
    shrink='bayes' (default, the brief's rule): own OLS beta with >=
    ``min_clean`` clean days, else the panel prior (precision-weighted with
    the own slope when >= ``min_update`` days). shrink='nk' (the study's
    pre-registered rule): beta = w b_OLS + (1 - w) median, w = n / (n +
    shrink_k), n = clean days, median = panel median of the OLS betas (one
    per ticker when est_window='all'); Var(beta) = w^2 se^2 + (1 - w)^2 tau^2.
    beta_prior: (mean, sd) to use instead of the panel prior (e.g. for a new
    listing whose analogs are known). default_prior is used when fewer than
    ``prior_min_events`` events have their own beta.
    episode_rule: how every later function merges same-type events into
    episodes: 'window' (the brief: test windows overlap, or starts within k
    sessions) or 'day0' (the pre-registration: day 0s within k sessions).
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if shrink not in ("bayes", "nk"):
        raise ValueError("shrink must be 'bayes' or 'nk'")
    if episode_rule not in EPISODE_RULES:
        raise ValueError(f"episode_rule must be one of {EPISODE_RULES}")
    if not shrink_k > 0:
        raise ValueError("shrink_k must be > 0")
    days = _window(days, "days")
    est_all = isinstance(est_window, str)
    if est_all:
        if est_window != "all":
            raise ValueError("est_window must be a (start, end) pair or 'all'")
    else:
        est_window = _window(est_window, "est_window")
        if est_window[1] >= 0:
            raise ValueError("est_window must end before day 0")
    exclude = _window(exclude, "exclude")
    allp = prices if market is None else pd.concat([prices, market], ignore_index=True)
    _need(allp, ("date", "ticker", "close"), "prices")
    _need(events, _KEYS, "events")
    ev = events.copy()
    ev["ticker"] = ev["ticker"].astype(str)
    ev["event_type"] = ev["event_type"].astype(str)
    ev["event_date"] = _dates(ev["event_date"])
    if ev["event_date"].isna().any():
        raise ValueError("events has unparseable event_date values")
    dose_cols = tuple(c for c in ev.columns if c not in _KEYS and pd.api.types.is_numeric_dtype(ev[c]))

    W = to_wide(allp, "adj_close", set(ev["ticker"]) | {benchmark})
    if benchmark not in W.columns:
        raise ValueError(f"benchmark {benchmark!r} is not in prices/market")
    cal = pd.DatetimeIndex(W.index[W[benchmark].notna()])
    W = W.reindex(cal)
    R = simple_returns(W)
    rm = R[benchmark]
    n = len(cal)

    # ---- place events on the calendar
    i0 = cal.searchsorted(pd.DatetimeIndex(ev["event_date"]), side="left")
    reason = np.full(len(ev), "", dtype=object)
    in_cal = i0 < n
    gap = np.full(len(ev), np.inf)
    gap[in_cal] = (cal[i0[in_cal]] - pd.DatetimeIndex(ev["event_date"][in_cal])).days
    reason[~in_cal] = "after the last session"
    reason[in_cal & (gap > max_shift_days)] = "no session within max_shift_days"
    has_px = ev["ticker"].isin(W.columns).to_numpy() & (ev["ticker"] != benchmark).to_numpy()
    reason[(reason == "") & ~has_px] = "no prices for ticker (or ticker is the benchmark)"
    keep = reason == ""
    dropped = ev.loc[~keep, list(_KEYS)].assign(reason=reason[~keep]).reset_index(drop=True)
    pl = ev.loc[keep].copy()
    pl["i0"] = i0[keep].astype(int)
    pl["day0"] = cal[pl["i0"].to_numpy()]
    pl["day0_shifted"] = (pl["day0"] != pl["event_date"]).to_numpy()
    pl = pl.sort_values(["day0", "ticker", "event_type"], kind="stable")
    base = (pl["ticker"] + "|" + pl["event_type"] + "|" + pl["day0"].dt.strftime("%Y-%m-%d")).to_numpy()
    seen: dict = {}
    ids = []
    for b0 in base:
        seen[b0] = seen.get(b0, 0) + 1
        ids.append(b0 if seen[b0] == 1 else f"{b0}#{seen[b0]}")
    pl.index = pd.Index(ids, name="event_id")
    col_of = {t: j for j, t in enumerate(R.columns)}
    pl["col"] = pl["ticker"].map(col_of).astype(int)

    # ---- sessions within [exclude] of any event of the same ticker
    excl: dict = {}
    for t, g in pl.groupby("ticker"):
        m = np.zeros(n, bool)
        for i in g["i0"].to_numpy():
            m[max(0, i + exclude[0]): min(n - 1, i + exclude[1]) + 1] = True
        excl[t] = m

    Rn = R.to_numpy(float)
    rmn = rm.to_numpy(float)
    est: dict = {}
    for eid, row in zip(pl.index, pl.itertuples()):
        if est_all:
            lo, hi = 1, n - 1
        else:
            lo = max(row.i0 + est_window[0], 1)
            hi = min(row.i0 + est_window[1], n - 1)
        if hi >= lo:
            sl = slice(lo, hi + 1)
            y, x = Rn[sl, row.col], rmn[sl]
            ok = np.isfinite(y) & np.isfinite(x) & ~excl[row.ticker][sl]
            est[eid] = (y[ok], x[ok], cal[sl][ok])
        else:
            est[eid] = (np.empty(0), np.empty(0), cal[:0])

    ols = {eid: _ols(v[0], v[1]) for eid, v in est.items()}
    if shrink == "bayes":
        own = [eid for eid in pl.index if len(est[eid][0]) >= min_clean and ols[eid] is not None]
    else:
        own = [eid for eid in pl.index if len(est[eid][0]) >= min_update and ols[eid] is not None]
        if est_all:  # one estimate per ticker: its events share the sample
            first: dict = {}
            for eid in own:
                first.setdefault(pl.at[eid, "ticker"], eid)
            own = list(first.values())
    if beta_prior is not None:
        mu, tau = float(beta_prior[0]), float(beta_prior[1])
        prior = {"mu": mu, "tau": tau, "source": "user", "n_events": 0}
    elif len(own) >= prior_min_events:
        bb = np.array([ols[e]["b"] for e in own])
        se2 = np.array([ols[e]["se2"] for e in own])
        tau2 = max(float(bb.var(ddof=1) - se2.mean()), tau2_floor)
        centre = float(np.median(bb)) if shrink == "nk" else float(bb.mean())
        prior = {"mu": centre, "tau": math.sqrt(tau2), "source": "panel_median" if shrink == "nk" else "panel",
                 "n_events": len(own)}
    else:
        prior = {"mu": float(default_prior[0]), "tau": float(default_prior[1]), "source": "default",
                 "n_events": len(own)}
    prior["shrink"] = shrink
    if shrink == "nk":
        prior["k"] = float(shrink_k)
    mu, tau2 = prior["mu"], prior["tau"] ** 2

    beta, vbeta, src, sig, bols = [], [], [], [], []
    resid: dict = {}
    for eid in pl.index:
        y, x, dts = est[eid]
        o = ols[eid]
        nc = len(y)
        bols.append(o["b"] if o else np.nan)
        e = None
        if model == "raw":
            b, vb, s = 0.0, 0.0, "raw"
            if nc >= 2:
                e = y - y.mean()
        elif model == "beta1":
            b, vb, s = 1.0, 0.0, "beta1"
            if nc >= 2:
                e = (y - x) - (y - x).mean()
        elif shrink == "nk" and o is not None:
            w = nc / (nc + shrink_k)
            b = w * o["b"] + (1.0 - w) * mu
            vb, s = w * w * o["se2"] + (1.0 - w) ** 2 * tau2, "nk"
            z = y - b * x
            e = z - z.mean()
        elif shrink == "bayes" and nc >= min_clean and o is not None:
            b, vb, s = o["b"], o["se2"], "own"
            e = o["e"]
        elif shrink == "bayes" and nc >= min_update and o is not None:
            prec = 1.0 / tau2 + 1.0 / o["se2"]
            b = (mu / tau2 + o["b"] / o["se2"]) / prec
            vb, s = 1.0 / prec, "shrunk"
            z = y - b * x
            e = z - z.mean()
        else:
            b, vb, s = mu, tau2, "prior"
            if nc >= 2:
                z = y - b * x
                e = z - z.mean()
        beta.append(b)
        vbeta.append(vb)
        src.append(s)
        if e is not None and nc >= min_sigma_obs:
            dof = nc - 2 if s == "own" else nc - 1
            sig.append(float(np.sqrt((e ** 2).sum() / max(dof, 1))))
            resid[eid] = pd.Series(e, index=dts)
        else:
            sig.append(np.nan)
    pl["n_clean"] = [len(est[e][0]) for e in pl.index]
    pl["beta"] = beta
    pl["var_beta"] = vbeta
    pl["beta_source"] = src
    pl["beta_ols"] = bols
    pl["sigma"] = sig
    cols = ["ticker", "event_type", "event_date", "day0", "i0", "day0_shifted", "n_clean", "beta",
            "var_beta", "beta_source", "beta_ols", "sigma", "col", *dose_cols]
    return EventPanel(meta=pl[cols], calendar=cal, returns=R, market=rm, model=model,
                      benchmark=benchmark, days=days, resid=resid, dropped=dropped, prior=prior,
                      dose_columns=dose_cols, min_sigma_obs=min_sigma_obs, episode_rule=episode_rule)


def abnormal_returns(prices: pd.DataFrame, events: pd.DataFrame, **kw) -> pd.DataFrame:
    """Event x relative-day AR matrix (``build_panel(...).ar``); see ``build_panel``."""
    return build_panel(prices, events, **kw).ar


def _ids(panel: EventPanel, event_type=None, ids=None) -> pd.Index:
    m = panel.meta
    if ids is not None:
        return pd.Index(ids)
    if event_type is None:
        return m.index
    types = [event_type] if isinstance(event_type, str) else list(event_type)
    return m.index[m["event_type"].isin(types).to_numpy()]


def subset_panel(panel: EventPanel, ids=None, *, event_type=None, period: str | None = None) -> EventPanel:
    """The same panel restricted to some events, with every beta, sigma and
    residual unchanged (they were estimated on the full panel, so a discovery /
    holdout split does not re-estimate the beta prior). period: 'discovery'
    (day 0 <= 2024-12-31) or 'holdout' (day 0 >= 2025-01-01)."""
    if period is not None and period not in ("discovery", "holdout"):
        raise ValueError("period must be 'discovery' or 'holdout'")
    keep = panel.meta.index if ids is None else pd.Index(ids)
    missing = keep.difference(panel.meta.index)
    if len(missing):
        raise KeyError(f"unknown event ids: {list(missing)[:5]}")
    m = panel.meta.loc[keep]
    mask = np.ones(len(m), bool)
    if event_type is not None:
        types = [event_type] if isinstance(event_type, str) else list(event_type)
        mask &= m["event_type"].isin(types).to_numpy()
    if period is not None:
        mask &= period_of(m["day0"]) == period
    meta = m[mask].copy()
    return EventPanel(meta=meta, calendar=panel.calendar, returns=panel.returns, market=panel.market,
                      model=panel.model, benchmark=panel.benchmark, days=panel.days,
                      resid={k: v for k, v in panel.resid.items() if k in meta.index},
                      dropped=panel.dropped, prior=dict(panel.prior), dose_columns=panel.dose_columns,
                      min_sigma_obs=panel.min_sigma_obs, episode_rule=panel.episode_rule)


def _gather(panel: EventPanel, a: int, b: int, ids=None):
    """(rel, idx, ok, ri, rm, beta) for relative days a..b; arrays are (E, L)."""
    m = panel.meta if ids is None else panel.meta.loc[ids]
    rel = np.arange(a, b + 1)
    idx = m["i0"].to_numpy()[:, None] + rel[None, :]
    ok = (idx >= 0) & (idx < panel.n)
    idc = np.clip(idx, 0, panel.n - 1)
    Rn = panel.returns.to_numpy(float)
    ri = Rn[idc, m["col"].to_numpy()[:, None]]
    rm = panel.market.to_numpy(float)[idc]
    ri = np.where(ok, ri, np.nan)
    rm = np.where(ok, rm, np.nan)
    return rel, idx, ok, ri, rm, m["beta"].to_numpy(float)


def ar_matrix(panel: EventPanel, days: tuple[int, int] | None = None, *, kind: str = "ar",
              ids=None) -> pd.DataFrame:
    """Event x relative-day matrix of ``kind``: 'ar', 'ri' (stock) or 'rm' (benchmark)."""
    a, b = _window(days or panel.days, "days")
    rel, _, _, ri, rm, beta = _gather(panel, a, b, ids)
    v = {"ar": ri - beta[:, None] * rm, "ri": ri, "rm": rm}[kind]
    idx = panel.meta.index if ids is None else pd.Index(ids, name="event_id")
    return pd.DataFrame(v, index=idx, columns=pd.Index(rel, name="rel_day"))


def session_dates(panel: EventPanel, days: tuple[int, int] | None = None) -> pd.DataFrame:
    """Session date of each (event, relative day); NaT outside the calendar."""
    a, b = _window(days or panel.days, "days")
    rel, idx, ok, *_ = _gather(panel, a, b)
    d = panel.calendar.to_numpy()[np.clip(idx, 0, panel.n - 1)]
    d = np.where(ok, d, np.datetime64("NaT"))
    return pd.DataFrame(d, index=panel.meta.index, columns=pd.Index(rel, name="rel_day"))


def car(panel: EventPanel, a: int, b: int, *, min_coverage: float = 1.0, ids=None) -> pd.Series:
    """CAR[a, b] per event; NaN when fewer than min_coverage x (b - a + 1) ARs exist."""
    a, b = _window((a, b), "window")
    _, _, _, ri, rm, beta = _gather(panel, a, b, ids)
    ar = ri - beta[:, None] * rm
    fin = np.isfinite(ar)
    v = np.where(fin, ar, 0.0).sum(axis=1)
    need = math.ceil(min_coverage * (b - a + 1) - 1e-9)
    v = np.where(fin.sum(axis=1) >= max(need, 1), v, np.nan)
    idx = panel.meta.index if ids is None else pd.Index(ids, name="event_id")
    return pd.Series(v, index=idx, name=f"CAR[{a},{b}]")


def bhar(panel: EventPanel, a: int, b: int, *, min_coverage: float = 1.0, ids=None) -> pd.Series:
    """BHAR[a, b] = prod(1 + r_i) - prod(1 + beta r_m) (beta 0 for raw, 1 for beta1)."""
    a, b = _window((a, b), "window")
    _, _, _, ri, rm, beta = _gather(panel, a, b, ids)
    fin = np.isfinite(ri) & np.isfinite(rm)
    gi = np.where(fin, 1.0 + ri, 1.0).prod(axis=1)
    gm = np.where(fin, 1.0 + beta[:, None] * rm, 1.0).prod(axis=1)
    need = math.ceil(min_coverage * (b - a + 1) - 1e-9)
    v = np.where(fin.sum(axis=1) >= max(need, 1), gi - gm, np.nan)
    idx = panel.meta.index if ids is None else pd.Index(ids, name="event_id")
    return pd.Series(v, index=idx, name=f"BHAR[{a},{b}]")


def _car_var_parts(panel: EventPanel, a: int, b: int, ids):
    """Per event: number of valid AR days and (sum r_m)^2 Var(beta)."""
    _, _, _, ri, rm, beta = _gather(panel, a, b, ids)
    fin = np.isfinite(ri - beta[:, None] * rm)
    L = fin.sum(axis=1)
    srm = np.where(fin, rm, 0.0).sum(axis=1)
    vb = panel.meta.loc[ids, "var_beta"].to_numpy(float)
    return L, srm ** 2 * vb


def scar(panel: EventPanel, a: int, b: int, *, min_coverage: float = 1.0, ids=None) -> pd.Series:
    """Standardized CAR: CAR / sqrt(sigma^2 L + (sum r_m)^2 Var(beta)); NaN without sigma."""
    ids = panel.meta.index if ids is None else pd.Index(ids)
    c = car(panel, a, b, min_coverage=min_coverage, ids=ids)
    L, bterm = _car_var_parts(panel, a, b, ids)
    s = panel.meta.loc[ids, "sigma"].to_numpy(float)
    sd = np.sqrt(s ** 2 * L + bterm)
    return pd.Series(c.to_numpy() / sd, index=ids, name=f"SCAR[{a},{b}]")


# ------------------------------------------------------------------ episodes
def merge_intervals(start: np.ndarray, end: np.ndarray, k: int = 5) -> np.ndarray:
    """Single-linkage merge of [start, end] session intervals.

    Sorted by start, an interval joins the current group when it overlaps the
    group's span (start <= running max end) or starts within k sessions of the
    previous interval's start. Returns a group number per input (input order)."""
    start = np.asarray(start, int)
    end = np.asarray(end, int)
    order = np.lexsort((end, start))
    grp = np.empty(len(start), int)
    g, cur_end, last = -1, None, None
    for i in order:
        s, e = start[i], end[i]
        if g < 0 or not (s <= cur_end or s - last <= k):
            g += 1
            cur_end = e
        else:
            cur_end = max(cur_end, e)
        last = s
        grp[i] = g
    return grp


def merge_episodes(panel: EventPanel, window: tuple[int, int] = (0, 0), k: int = 5, *,
                   event_ids=None, rule: str | None = None) -> pd.Series:
    """Episode id per event: same-type events merged by ``merge_intervals`` on
    [day0 + a, day0 + b] (rule 'window'), or on day 0 alone (rule 'day0').
    rule=None uses ``panel.episode_rule``. Ids look like 'lockup#003'
    (numbered by time)."""
    rule = panel.episode_rule if rule is None else rule
    if rule not in EPISODE_RULES:
        raise ValueError(f"rule must be one of {EPISODE_RULES}")
    a, b = (0, 0) if rule == "day0" else _window(window, "window")
    m = panel.meta if event_ids is None else panel.meta.loc[event_ids]
    out = pd.Series(index=m.index, dtype=object, name="episode_id")
    for typ, g in m.groupby("event_type", sort=True):
        i0 = g["i0"].to_numpy()
        grp = merge_intervals(i0 + a, i0 + b, k)
        out.loc[g.index] = [f"{typ}#{x + 1:03d}" for x in grp]
    return out


def episode_frame(panel: EventPanel, values: pd.Series, episodes: pd.Series) -> pd.DataFrame:
    """One row per episode: equal-weighted mean of the members' values."""
    df = pd.DataFrame({"value": values, "episode_id": episodes.reindex(values.index)})
    df = df.join(panel.meta[["event_type", "day0", "ticker", "i0"]])
    df = df[df["value"].notna() & df["episode_id"].notna()]
    g = df.groupby("episode_id", sort=True)
    out = pd.DataFrame({"event_type": g["event_type"].first(), "n_events": g.size(),
                        "first_day0": g["day0"].min(), "last_day0": g["day0"].max(),
                        "first_i0": g["i0"].min(), "last_i0": g["i0"].max(),
                        "tickers": g["ticker"].agg(lambda s: ",".join(sorted(set(s)))),
                        "value": g["value"].mean()})
    out.index.name = "episode_id"
    return out


def _values(panel, window, measure, min_coverage, ids):
    a, b = _window(window, "window")
    if measure == "car":
        return car(panel, a, b, min_coverage=min_coverage, ids=ids)
    if measure == "bhar":
        return bhar(panel, a, b, min_coverage=min_coverage, ids=ids)
    raise ValueError("measure must be 'car' or 'bhar'")


def episode_counts(panel: EventPanel, window: tuple[int, int], k: int = 5, *, measure: str = "car",
                   min_coverage: float = 1.0) -> pd.DataFrame:
    """N_events (with a valid measure) and N_episodes per event type."""
    v = _values(panel, window, measure, min_coverage, panel.meta.index).dropna()
    eps = merge_episodes(panel, window, k, event_ids=v.index)
    t = panel.meta.loc[v.index, "event_type"]
    out = pd.DataFrame({"n_events": t.value_counts(),
                        "n_episodes": eps.groupby(t).nunique()}).fillna(0).astype(int)
    out.index.name = "event_type"
    return out.sort_index()


# ------------------------------------------------------------------ inference
def wild_cluster_bootstrap_mean(y, clusters, *, B: int = 9999, seed: int = 0, weights: str = "rademacher",
                                alternative: str = "two-sided") -> dict:
    """Wild cluster bootstrap test of H0: E[y] = 0 (WCR: null imposed).

    Statistic: t = mean / CR1 standard error with G clusters. Draw y*_i =
    w_g(i) y_i (restricted residuals are y itself), recompute t*. Weights are
    Rademacher (all 2^G sign vectors when 2^G <= B) or Webb's six-point."""
    y = np.asarray(y, float)
    codes = pd.factorize(pd.Series(clusters).astype(str))[0]
    if len(y) != len(codes):
        raise ValueError("y and clusters differ in length")
    G = int(codes.max()) + 1 if len(codes) else 0
    out = {"G": G, "B": 0, "enumerated": False, "t": float("nan"), "p": float("nan"), "weights": weights}
    if G < 2:
        return out
    N = len(y)
    ng = np.bincount(codes, minlength=G).astype(float)
    Sg = np.bincount(codes, weights=y, minlength=G)

    def tstat(S):
        ybar = S.sum(axis=-1) / N
        E = S - ng * ybar[..., None]
        V = G / (G - 1) * (E ** 2).sum(axis=-1) / N ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(V > 0, ybar / np.sqrt(V), 0.0)

    t0 = float(tstat(Sg[None, :])[0])
    rng = np.random.default_rng(seed)
    if weights == "rademacher":
        if 2 ** G <= B:
            Wt = 1.0 - 2.0 * ((np.arange(2 ** G)[:, None] >> np.arange(G)[None, :]) & 1)
            out["enumerated"] = True
        else:
            Wt = rng.choice(np.array([-1.0, 1.0]), size=(B, G))
    elif weights == "webb":
        vals = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
        Wt = rng.choice(vals, size=(B, G))
    else:
        raise ValueError("weights must be 'rademacher' or 'webb'")
    ts = tstat(Wt * Sg[None, :])
    tol = 1e-12 * max(1.0, abs(t0))
    if alternative == "two-sided":
        p = float(np.mean(np.abs(ts) >= abs(t0) - tol))
    elif alternative == "greater":
        p = float(np.mean(ts >= t0 - tol))
    elif alternative == "less":
        p = float(np.mean(ts <= t0 + tol))
    else:
        raise ValueError(alternative)
    if not out["enumerated"]:  # review R-M2: Monte Carlo p = (1 + hits) / (B + 1), never exactly 0
        p = (p * len(Wt) + 1.0) / (len(Wt) + 1.0)
    out.update(B=int(len(Wt)), t=t0, p=p)
    return out


def kp_rbar(resid: Sequence, start: np.ndarray, end: np.ndarray, *, min_obs: int = 20) -> dict:
    """Mean pairwise correlation of standardized CARs implied by residual
    correlation and event-window overlap (see module docstring, item 4).

    resid: one Series (by date) or None per unit; start/end: session indices of
    each unit's event window."""
    N = len(resid)
    if N < 2:
        return {"rbar": 0.0, "pairs_overlapping": 0, "pairs_used": 0}
    s = np.asarray(start, int)[:, None]
    e = np.asarray(end, int)[:, None]
    L = (e - s + 1).astype(float)
    ov = np.clip(np.minimum(e, e.T) - np.maximum(s, s.T) + 1, 0, None) / np.sqrt(L * L.T)
    iu = np.triu_indices(N, 1)
    sel = ov[iu] > 0
    pairs = list(zip(iu[0][sel], iu[1][sel]))
    if not pairs:
        return {"rbar": 0.0, "pairs_overlapping": 0, "pairs_used": 0}
    need = sorted({i for p in pairs for i in p if resid[i] is not None})
    frame = pd.DataFrame({i: resid[i] for i in need})
    C = frame.corr(min_periods=min_obs) if len(need) else pd.DataFrame()
    tot, used = 0.0, 0
    for i, j in pairs:
        if i in C.columns and j in C.columns:
            r = C.at[i, j]
            if np.isfinite(r):
                tot += float(r) * ov[i, j]
                used += 1
    return {"rbar": tot / (N * (N - 1) / 2), "pairs_overlapping": len(pairs), "pairs_used": used}


def bmp_kp(scar_values, rbar: float = 0.0, alternative: str = "two-sided") -> dict:
    """BMP t on standardized CARs, and its Kolari-Pynnonen adjustment."""
    z = np.asarray(scar_values, float)
    z = z[np.isfinite(z)]
    n = len(z)
    out = {"n": n, "mean_scar": float("nan"), "t_bmp": float("nan"), "kp_factor": float("nan"),
           "t_kp": float("nan"), "p_kp": float("nan"), "rbar": float(rbar)}
    if n < 3:
        return out
    sd = z.std(ddof=1)
    if sd <= 0:
        return out
    t_bmp = z.mean() / (sd / math.sqrt(n))
    r = min(max(rbar, -1.0 / (n - 1) + 1e-9), 1.0 - 1e-9)
    fac = math.sqrt((1 - r) / (1 + (n - 1) * r))
    out.update(mean_scar=float(z.mean()), t_bmp=float(t_bmp), kp_factor=fac, t_kp=float(t_bmp * fac),
               p_kp=_p_from_t(t_bmp * fac, n - 1, alternative))
    return out


def _unit_scar_and_resid(panel: EventPanel, members: dict, cars: pd.Series, a: int, b: int):
    """Standardized value, residual series and window per unit (event or episode).

    A unit with several members is a portfolio: its residual series is the
    date-aligned mean of the members' residuals (needs ``min_sigma_obs``
    dates); CAR variance = sigma_p^2 mean(L_j) + mean_j[(sum r_m)^2 Var(beta)] / m."""
    units = list(members)
    sc, res, st, en = [], [], [], []
    for u in units:
        ids = members[u]
        L, bterm = _car_var_parts(panel, a, b, ids)
        rs = [panel.resid[i] for i in ids if i in panel.resid]
        if len(ids) == 1:
            r = rs[0] if rs else None
            s = panel.meta.at[ids[0], "sigma"]
        elif rs:
            r = pd.concat(rs, axis=1).mean(axis=1)
            s = float(r.std(ddof=1)) if r.count() >= panel.min_sigma_obs else np.nan
        else:
            r, s = None, np.nan
        var = s ** 2 * L.mean() + bterm.sum() / len(ids) ** 2
        c = float(np.mean(cars.loc[ids]))
        sc.append(c / math.sqrt(var) if np.isfinite(var) and var > 0 else np.nan)
        res.append(r)
        i0 = panel.meta.loc[ids, "i0"].to_numpy()
        st.append(int(i0.min() + a))
        en.append(int(i0.max() + b))
    return np.array(sc, float), res, np.array(st), np.array(en)


def event_test(panel: EventPanel, window: tuple[int, int] = (0, 5), *, event_type=None, measure: str = "car",
               level: str = "episode", k: int = 5, alternative: str = "two-sided", B: int = 9999, seed: int = 0,
               weights: str = "rademacher", min_coverage: float = 1.0, kp_min_obs: int = 20,
               p0: float = 0.5) -> dict:
    """Tests of mean CAR (or BHAR) over ``window`` = 0 for one event type (or all).

    level='episode' (default) treats merged episodes as the units; 'event'
    uses every event (the KP adjustment then carries the clustering). The BMP
    / KP statistics are computed for CARs only."""
    a, b = _window(window, "window")
    if level not in ("episode", "event"):
        raise ValueError("level must be 'episode' or 'event'")
    ids = _ids(panel, event_type)
    vals = _values(panel, (a, b), measure, min_coverage, ids).dropna()
    eps = merge_episodes(panel, (a, b), k, event_ids=vals.index)
    out = {"event_type": event_type if event_type is None or isinstance(event_type, str) else ",".join(event_type),
           "window": f"[{a},{b}]", "measure": measure, "level": level, "alternative": alternative,
           "n_events": int(len(vals)), "n_episodes": int(eps.nunique()), "n_dropped_missing": int(len(ids) - len(vals))}
    if level == "episode":
        tab = episode_frame(panel, vals, eps)
        y = tab["value"].to_numpy(float)
        months = tab["first_day0"].dt.to_period("M").astype(str).to_numpy()
        members = {u: list(g.index) for u, g in vals.groupby(eps)}
        members = {u: members[u] for u in tab.index}
    else:
        y = vals.to_numpy(float)
        months = panel.meta.loc[vals.index, "day0"].dt.to_period("M").astype(str).to_numpy()
        members = {i: [i] for i in vals.index}
    N = len(y)
    out["n_units"] = N
    nan = float("nan")
    if N == 0:
        return {**out, "mean": nan, "median": nan, "sd": nan, "se": nan, "t": nan, "p_t": nan}
    sd = float(y.std(ddof=1)) if N > 1 else nan
    se = sd / math.sqrt(N) if N > 1 else nan
    t = float(y.mean() / se) if N > 1 and se > 0 else nan
    out.update(mean=float(y.mean()), median=float(np.median(y)), sd=sd, se=se, t=t,
               p_t=_p_from_t(t, N - 1, alternative))
    npos, nneg = int((y > 0).sum()), int((y < 0).sum())
    alt = {"two-sided": "two-sided", "greater": "greater", "less": "less"}[alternative]
    out.update(n_pos=npos, n_neg=nneg, frac_pos=npos / max(npos + nneg, 1),
               p_sign=float(stats.binomtest(npos, npos + nneg, p0, alternative=alt).pvalue) if npos + nneg else nan)
    if measure == "car":
        sc, res, st, en = _unit_scar_and_resid(panel, members, vals, a, b)
        kp = kp_rbar(res, st, en, min_obs=kp_min_obs)
        bk = bmp_kp(sc, kp["rbar"], alternative)
        out.update({"bmp_n": bk["n"], "mean_scar": bk["mean_scar"], "t_bmp": bk["t_bmp"], "kp_rbar": kp["rbar"],
                    "kp_pairs_overlapping": kp["pairs_overlapping"], "kp_factor": bk["kp_factor"],
                    "t_bmp_kp": bk["t_kp"], "p_bmp_kp": bk["p_kp"]})
    else:
        out.update({"bmp_n": 0, "mean_scar": nan, "t_bmp": nan, "kp_rbar": nan, "kp_pairs_overlapping": 0,
                    "kp_factor": nan, "t_bmp_kp": nan, "p_bmp_kp": nan})
    w = wild_cluster_bootstrap_mean(y, months, B=B, seed=seed, weights=weights, alternative=alternative)
    out.update(t_cluster=w["t"], wcb_G=w["G"], wcb_B=w["B"], wcb_enumerated=w["enumerated"], p_wcb=w["p"])
    return out


def event_test_by_type(panel: EventPanel, window: tuple[int, int], **kw) -> pd.DataFrame:
    """``event_test`` for every event type; one row per type."""
    rows = [event_test(panel, window, event_type=t, **kw) for t in sorted(panel.meta["event_type"].unique())]
    return pd.DataFrame(rows).set_index("event_type")


def _active_long(panel: EventPanel, window, event_type=None, k: int = 5) -> pd.DataFrame:
    """Long table of (session index, event, episode, r_i, AR) over each event's window."""
    a, b = _window(window, "window")
    ids = _ids(panel, event_type)
    rel, idx, ok, ri, rm, beta = _gather(panel, a, b, ids)
    eps = merge_episodes(panel, (a, b), k, event_ids=ids).to_numpy()
    E, L = idx.shape
    df = pd.DataFrame({"sess": idx.ravel(), "event_id": np.repeat(np.asarray(ids, dtype=object), L),
                       "episode_id": np.repeat(eps, L), "ri": ri.ravel(),
                       "ar": (ri - beta[:, None] * rm).ravel()})
    return df[ok.ravel() & np.isfinite(df["ri"].to_numpy())]


def calendar_ar_series(panel: EventPanel, window: tuple[int, int], *, event_type=None, k: int = 5,
                       weighting: str = "episode") -> pd.DataFrame:
    """Calendar-time daily portfolio of events active in their window.

    Columns: r_p (mean raw return), ar_p (mean AR), n_active; index = session
    date (only sessions with at least one active event). weighting='episode'
    averages within each episode first, then across episodes."""
    df = _active_long(panel, window, event_type, k)
    if df.empty:
        return pd.DataFrame(columns=["r_p", "ar_p", "n_active"], index=pd.DatetimeIndex([], name="date"))
    if weighting == "episode":
        g1 = df.groupby(["sess", "episode_id"])[["ri", "ar"]].mean().reset_index()
        g = g1.groupby("sess")
        n_act = g["episode_id"].nunique()
    elif weighting == "event":
        g = df.groupby("sess")
        n_act = g["event_id"].nunique()
    else:
        raise ValueError("weighting must be 'episode' or 'event'")
    out = pd.DataFrame({"r_p": g["ri"].mean(), "ar_p": g["ar"].mean(), "n_active": n_act})
    out.index = pd.DatetimeIndex(panel.calendar[out.index.to_numpy()], name="date")
    return out


def calendar_time_alpha(panel: EventPanel, window: tuple[int, int] = (1, 60), *, event_type=None, k: int = 5,
                        weighting: str = "episode", rf: pd.Series | None = None, nw_lags: int | None = None,
                        min_active: int = 1) -> dict:
    """Calendar-time portfolio alpha: (R_p - rf) = alpha + beta (R_m - rf) + e,
    Newey-West (HAC) t; also the mean daily portfolio AR with its HAC t.

    rf: optional daily risk-free rate (decimal per session) by date; 0 if absent."""
    import statsmodels.api as sm

    p = calendar_ar_series(panel, window, event_type=event_type, k=k, weighting=weighting)
    p = p[p["n_active"] >= min_active]
    rmk = panel.market.reindex(p.index)
    rfv = (pd.Series(rf).reindex(p.index).fillna(0.0) if rf is not None else pd.Series(0.0, index=p.index))
    ok = np.isfinite(p["r_p"].to_numpy(float)) & np.isfinite(rmk.to_numpy(float))
    p, rmk, rfv = p[ok], rmk[ok], rfv[ok]
    T = len(p)
    nan = float("nan")
    out = {"window": f"[{window[0]},{window[1]}]", "n_days": T, "weighting": weighting,
           "mean_active": float(p["n_active"].mean()) if T else nan}
    if T < 10:
        return {**out, "alpha": nan, "t_alpha": nan, "p_alpha": nan, "beta": nan, "ann_alpha": nan,
                "mean_ar": nan, "t_mean_ar": nan, "nw_lags": None}
    L = int(nw_lags) if nw_lags is not None else int(math.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    y = (p["r_p"] - rfv).to_numpy(float)
    X = sm.add_constant((rmk - rfv).to_numpy(float))
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True})
    fa = sm.OLS(p["ar_p"].to_numpy(float), np.ones((T, 1))).fit(
        cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": True})
    return {**out, "alpha": float(fit.params[0]), "t_alpha": float(fit.tvalues[0]), "p_alpha": float(fit.pvalues[0]),
            "beta": float(fit.params[1]), "ann_alpha": float(fit.params[0] * TRADING_DAYS),
            "mean_ar": float(fa.params[0]), "t_mean_ar": float(fa.tvalues[0]), "nw_lags": L}


# ------------------------------------------------------------------ dose response
def _ols_cr1(y: np.ndarray, X: np.ndarray, groups) -> dict:
    """OLS with CR1 cluster-robust covariance (same formula as gates.ols_cluster),
    returning the full covariance matrix."""
    n, kx = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    gi = pd.factorize(pd.Series(groups).astype(str))[0]
    G = int(gi.max()) + 1
    S = np.zeros((G, kx))
    np.add.at(S, gi, X * e[:, None])
    V = XtX_inv @ (S.T @ S) @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - kx)) if G > 1 else np.full((kx, kx), np.nan)
    return {"b": b, "V": V, "se": np.sqrt(np.diag(V)), "e": e, "G": G, "n": n}


def dose_response(panel: EventPanel, dose: str, window: tuple[int, int] = (0, 5), *, event_type=None,
                  measure: str = "car", k: int = 5, transforms: Sequence[str] = ("identity", "sqrt", "log1p"),
                  new_dose: float | None = None, level: float = 0.90, min_coverage: float = 1.0) -> pd.DataFrame:
    """CAR ~ a + b g(dose) at the event level, SEs clustered by episode.

    The prediction interval for a new event with dose ``new_dose`` is
    yhat +/- t_{G-1} sqrt(x0' V x0 + s^2) (s^2 = residual variance); an
    empirical interval from residual quantiles (scaled by sqrt(1 + 1/n)) is
    also reported."""
    if dose not in panel.meta.columns:
        raise ValueError(f"no dose column {dose!r} in the panel")
    a, b = _window(window, "window")
    ids = _ids(panel, event_type)
    v = _values(panel, (a, b), measure, min_coverage, ids)
    d = panel.meta.loc[ids, dose].astype(float)
    ok = v.notna() & d.notna()
    v, d = v[ok], d[ok]
    eps = merge_episodes(panel, (a, b), k, event_ids=v.index)
    rows = []
    y = v.to_numpy(float)
    q_lo, q_hi = (1 - level) / 2, (1 + level) / 2
    for g in transforms:
        if g not in TRANSFORMS:
            raise ValueError(f"unknown transform {g!r}")
        x = TRANSFORMS[g](d.to_numpy(float))
        row = {"transform": g, "n_events": len(y), "n_clusters": int(eps.nunique())}
        if len(y) < 4 or np.ptp(x) == 0 or eps.nunique() < 3:
            rows.append(row)
            continue
        X = np.column_stack([np.ones_like(x), x])
        r = _ols_cr1(y, X, eps.to_numpy())
        G = r["G"]
        e = r["e"]
        s2 = float(e @ e / (len(y) - 2))
        sst = float(((y - y.mean()) ** 2).sum())
        tb = r["b"][1] / r["se"][1] if r["se"][1] > 0 else np.nan
        row.update(a=float(r["b"][0]), b=float(r["b"][1]), se_a=float(r["se"][0]), se_b=float(r["se"][1]),
                   t_b=float(tb), p_b=_p_from_t(tb, G - 1, "two-sided"),
                   r2=1 - float(e @ e) / sst if sst > 0 else np.nan, resid_sd=math.sqrt(s2))
        if new_dose is not None:
            x0 = np.array([1.0, float(TRANSFORMS[g](np.array([new_dose]))[0])])
            yhat = float(x0 @ r["b"])
            sp = math.sqrt(float(x0 @ r["V"] @ x0) + s2)
            q = stats.t.ppf(0.5 + level / 2, G - 1)
            infl = math.sqrt(1 + 1 / len(y))
            row.update(new_dose=float(new_dose), yhat=yhat, pi_lo=yhat - q * sp, pi_hi=yhat + q * sp,
                       pi_emp_lo=yhat + infl * float(np.quantile(e, q_lo)),
                       pi_emp_hi=yhat + infl * float(np.quantile(e, q_hi)), level=level)
        rows.append(row)
    return pd.DataFrame(rows).set_index("transform")


def eb_shrink(means, ses, *, target: str = "grand", names=None) -> pd.DataFrame:
    """Empirical-Bayes (normal-normal) shrinkage of J estimates toward a common mean.

    m_j ~ N(mu, tau^2 + s_j^2). tau^2 by DerSimonian-Laird (target='grand') or
    by moments around 0 (target='zero'); mu by precision weights. Shrunk mean
    mu + (1 - B_j)(m_j - mu), B_j = s_j^2 / (s_j^2 + tau^2); posterior sd
    includes the uncertainty of mu. With J < 3 nothing is shrunk."""
    m = np.asarray(means, float)
    s2 = np.asarray(ses, float) ** 2
    idx = names if names is not None else (means.index if isinstance(means, pd.Series) else range(len(m)))
    J = len(m)
    if J < 3 or not np.all(np.isfinite(m)) or not np.all(s2 > 0):
        df = pd.DataFrame({"raw_mean": m, "se": np.sqrt(s2), "weight_on_raw": 1.0, "shrunk_mean": m,
                           "post_sd": np.sqrt(s2)}, index=idx)
        df.attrs.update(mu=float("nan"), tau2=float("nan"), shrunk=False)
        return df
    w = 1 / s2
    if target == "grand":
        mu_fe = (w * m).sum() / w.sum()
        Q = (w * (m - mu_fe) ** 2).sum()
        c = w.sum() - (w ** 2).sum() / w.sum()
        tau2 = max(0.0, (Q - (J - 1)) / c)
        ws = 1 / (s2 + tau2)
        mu = (ws * m).sum() / ws.sum()
        var_mu = 1 / ws.sum()
    elif target == "zero":
        tau2 = max(0.0, float(np.mean(m ** 2 - s2)))
        mu, var_mu = 0.0, 0.0
    else:
        raise ValueError("target must be 'grand' or 'zero'")
    Bj = s2 / (s2 + tau2) if tau2 > 0 else np.ones(J)
    shr = mu + (1 - Bj) * (m - mu)
    post = np.sqrt(s2 * (1 - Bj) + Bj ** 2 * var_mu)
    df = pd.DataFrame({"raw_mean": m, "se": np.sqrt(s2), "weight_on_raw": 1 - Bj, "shrunk_mean": shr,
                       "post_sd": post}, index=idx)
    df.attrs.update(mu=float(mu), tau2=float(tau2), shrunk=True)
    return df


def type_means(panel: EventPanel, window: tuple[int, int], *, measure: str = "car", k: int = 5,
               min_coverage: float = 1.0) -> pd.DataFrame:
    """Episode-level mean and standard error of the measure for each event type."""
    rows = {}
    for t in sorted(panel.meta["event_type"].unique()):
        ids = _ids(panel, t)
        v = _values(panel, window, measure, min_coverage, ids).dropna()
        if v.empty:
            continue
        eps = merge_episodes(panel, window, k, event_ids=v.index)
        y = episode_frame(panel, v, eps)["value"].to_numpy(float)
        n = len(y)
        rows[t] = {"n_events": len(v), "n_episodes": n, "mean": float(y.mean()),
                   "se": float(y.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "event_type"
    return df


def eb_type_means(panel: EventPanel, window: tuple[int, int], *, target: str = "grand", **kw) -> pd.DataFrame:
    """``type_means`` followed by ``eb_shrink`` (types with an SE only)."""
    tm = type_means(panel, window, **kw)
    tm = tm[tm["se"].notna() & (tm["se"] > 0)]
    sh = eb_shrink(tm["mean"], tm["se"], target=target)
    out = tm.join(sh.drop(columns=["raw_mean", "se"]))
    out.attrs.update(sh.attrs)
    return out


# ------------------------------------------------------------------ multiple testing
def holm_adjusted(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def bh_qvalues(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum(1.0, np.minimum.accumulate(q[::-1])[::-1])
    out = np.empty(m)
    out[o] = q
    return out


def adjust_pvalues(pvals, alpha: float = 0.10, cap: float | None = None) -> pd.DataFrame:
    """Holm (the repo's ``gates.holm``; thresholds min(cap, alpha / (m - i + 1)))
    and Benjamini-Hochberg at level alpha for a dict/Series of p-values."""
    gates, _ = repo_modules()
    p = pd.Series(pvals, dtype=float)
    if p.isna().any():
        raise ValueError(f"missing p-values: {list(p.index[p.isna()])}")
    h = gates.holm({str(k): float(v) for k, v in p.items()}, fwer=alpha, cap=alpha if cap is None else cap)
    out = pd.DataFrame({"p": p.to_numpy()}, index=p.index.astype(str))
    out["holm_rank"] = [h[k]["rank"] for k in out.index]
    out["holm_threshold"] = [h[k]["threshold"] for k in out.index]
    out["holm_pass"] = [h[k]["pass"] for k in out.index]
    out["holm_adj"] = holm_adjusted(out["p"])
    out["bh_q"] = bh_qvalues(out["p"])
    out["bh_pass"] = out["bh_q"] <= alpha
    return out


def stepm_matrix(M, names=None, *, alpha: float = 0.10, block: float = 1.0, B: int = 2000, seed: int = 0,
                 two_sided: bool = False) -> pd.DataFrame:
    """Romano-Wolf StepM (the repo's ``multitest.stepm``) on the columns of M.

    Columns are hypotheses whose mean is tested > 0 (orient each column so its
    declared direction is positive). two_sided=True tests the mean != 0 by
    stacking [M, -M]; a rejected hypothesis's mirror stays in the active set,
    which is slightly conservative. block=1 is the iid bootstrap (independent
    episodes); use the session block length for daily series."""
    _, multitest = repo_modules()
    if isinstance(M, pd.DataFrame):
        names = list(M.columns) if names is None else names
        M = M.to_numpy(float)
    M = np.asarray(M, float)
    if M.ndim != 2 or not np.all(np.isfinite(M)):
        raise ValueError("M must be a finite 2-D array (drop rows with missing values first)")
    K = M.shape[1]
    names = [f"h{j}" for j in range(K)] if names is None else [str(x) for x in names]
    if two_sided:
        r = multitest.stepm(np.hstack([M, -M]), alpha=alpha, block=block, B=B, seed=seed)
        rej = r["rejected"][:K] | r["rejected"][K:]
        direction = np.where(r["rejected"][:K], 1, np.where(r["rejected"][K:], -1, 0))
        t = r["t"][:K]
    else:
        r = multitest.stepm(M, alpha=alpha, block=block, B=B, seed=seed)
        rej, t = r["rejected"], r["t"]
        direction = np.where(rej, 1, 0)
    out = pd.DataFrame({"mean": M.mean(axis=0), "stepm_t": t, "stepm_reject": rej, "direction": direction},
                       index=names)
    out.attrs.update(critical_t_first=r["critical_t_first"], steps=r["steps"], alpha=alpha, B=B, block=block,
                     n=M.shape[0])
    return out


def stepm_episodes(panel: EventPanel, windows: Sequence[tuple[int, int]], *, event_type: str, signs=None,
                   measure: str = "car", k: int = 5, alpha: float = 0.10, B: int = 2000, seed: int = 0,
                   two_sided: bool = False, min_coverage: float = 1.0) -> pd.DataFrame:
    """StepM across windows of ONE event type, episodes as iid rows.

    Episodes are merged on the union span of all windows so every hypothesis
    shares the same rows; episodes missing any window are dropped."""
    lo = min(w[0] for w in windows)
    hi = max(w[1] for w in windows)
    ids = _ids(panel, event_type)
    cols = {}
    for w in windows:
        cols[f"{event_type}[{w[0]},{w[1]}]"] = _values(panel, w, measure, min_coverage, ids)
    V = pd.DataFrame(cols).dropna()
    eps = merge_episodes(panel, (lo, hi), k, event_ids=V.index)
    E = V.groupby(eps).mean()
    sg = np.ones(len(windows)) if signs is None else np.asarray(signs, float)
    out = stepm_matrix(E.to_numpy(float) * sg[None, :], list(E.columns), alpha=alpha, block=1.0, B=B,
                       seed=seed, two_sided=two_sided)
    out["sign"] = sg
    out.attrs["n_episodes"] = len(E)
    return out


def stepm_calendar(panel: EventPanel, hypotheses: Sequence[dict], *, alpha: float = 0.10, block: float = 10.0,
                   B: int = 2000, seed: int = 0, k: int = 5, weighting: str = "episode") -> pd.DataFrame:
    """StepM across hypotheses of different event types on calendar-time series.

    Each hypothesis {name, event_type, window, sign} becomes the daily
    series sign x (mean AR of its active episodes), 0 on sessions with none,
    on the common span of all hypotheses; StepM uses the stationary bootstrap
    with mean block ``block`` sessions. StepM is one-sided (H1: mean > 0 of
    the signed series), so sign defaults from the hypothesis's 'alternative':
    -1 for 'less', +1 otherwise (a two-sided hypothesis is tested in the +
    direction unless sign says otherwise); a sign of 0 or one that
    contradicts the alternative is refused (review R-M2: before, a 'less'
    hypothesis without a sign was tested for a positive effect)."""
    cols = {}
    for h in hypotheses:
        alt = h.get("alternative", "two-sided")
        sign = float(h["sign"]) if h.get("sign") is not None else (-1.0 if alt == "less" else 1.0)
        if sign == 0 or (alt == "less" and sign > 0) or (alt == "greater" and sign < 0):
            raise ValueError(f"hypothesis {h['name']!r}: sign {sign:g} contradicts alternative {alt!r}")
        s = calendar_ar_series(panel, h["window"], event_type=h.get("event_type"), k=k, weighting=weighting)
        cols[h["name"]] = sign * s["ar_p"]
    D = pd.DataFrame(cols)
    if D.empty:
        raise ValueError("no active sessions for any hypothesis")
    span = panel.calendar[(panel.calendar >= D.index.min()) & (panel.calendar <= D.index.max())]
    D = D.reindex(span).fillna(0.0)
    out = stepm_matrix(D, alpha=alpha, block=block, B=B, seed=seed)
    out.attrs["n_sessions"] = len(D)
    return out


def run_hypotheses(panel: EventPanel, hypotheses: Sequence[dict], *, p_key: str = "p_wcb", alpha: float = 0.10,
                   k: int = 5, level: str = "episode", B: int = 9999, seed: int = 0, stepm: bool = True,
                   stepm_B: int = 2000, stepm_block: float = 10.0) -> pd.DataFrame:
    """Run ``event_test`` per hypothesis, then Holm, BH (on ``p_key``) and StepM.

    hypothesis: {'name', 'event_type', 'window', 'measure'='car',
    'alternative'='two-sided', 'sign' (declared direction, for StepM; by
    default -1 for alternative 'less', else +1; see stepm_calendar)}."""
    rows = []
    for h in hypotheses:
        r = event_test(panel, h["window"], event_type=h.get("event_type"), measure=h.get("measure", "car"),
                       level=level, k=k, alternative=h.get("alternative", "two-sided"), B=B, seed=seed)
        rows.append({"name": h["name"], **r})
    df = pd.DataFrame(rows).set_index("name")
    adj = adjust_pvalues(df[p_key], alpha=alpha)
    df = df.join(adj.drop(columns="p"))
    if stepm:
        sm_ = stepm_calendar(panel, hypotheses, alpha=alpha, block=stepm_block, B=stepm_B, seed=seed, k=k)
        df = df.join(sm_[["stepm_t", "stepm_reject"]])
    df.attrs["p_key"] = p_key
    return df


# ------------------------------------------------------------------ regimes
def _nbool(cond: np.ndarray, valid: np.ndarray) -> pd.arrays.BooleanArray:
    return pd.arrays.BooleanArray(np.asarray(cond, bool) & valid, ~np.asarray(valid, bool))


def regime_tags(market: pd.DataFrame, *, vix: str = "^VIX", vix3m: str = "^VIX3M", spy: str = "SPY",
                smh: str = "SMH", calm_below: float = 20.0, high_at: float = 30.0, selloff_mult: float = 1.25,
                selloff_lookback: int = 50, horizon: int = 5, broad_drop: float = -0.03,
                sector_drop: float = -0.05, sector_spy_floor: float = -0.02) -> pd.DataFrame:
    """Regime tags per session (union of the market series' sessions).

    vix_band: calm (< 20), elevated (20-30), high (>= 30); inverted: VIX/VIX3M
    >= 1; selloff_day: VIX close >= 1.25 x mean of the prior 50 VIX closes;
    broad_selloff: SPY 5-session return <= -3%; sector_selloff: SMH 5-session
    <= -5% while SPY 5-session > -2%; regime: 'calm' when the band is calm,
    else 'volatile'. VIX levels use close; SPY/SMH use adj_close. Each
    series' lags use its own sessions. Missing inputs give <NA>."""
    close = to_wide(market, "close")
    adj = to_wide(market, "adj_close")
    idx = close.index

    def own(w: pd.DataFrame, t: str) -> pd.Series:
        return w[t].dropna() if t in w.columns else pd.Series(dtype=float)

    v = own(close, vix)
    v3 = own(close, vix3m)
    prior = v.shift(1).rolling(selloff_lookback, min_periods=selloff_lookback).mean()
    s5 = own(adj, spy)
    s5 = s5 / s5.shift(horizon) - 1.0
    m5 = own(adj, smh)
    m5 = m5 / m5.shift(horizon) - 1.0
    V = v.reindex(idx).to_numpy(float)
    V3 = v3.reindex(idx).to_numpy(float)
    P = prior.reindex(idx).to_numpy(float)
    S5 = s5.reindex(idx).to_numpy(float)
    M5 = m5.reindex(idx).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = V / V3
    fin = np.isfinite
    band = pd.Series(np.where(V < calm_below, "calm", np.where(V < high_at, "elevated", "high")), index=idx,
                     dtype=object)
    band[~fin(V)] = None
    out = pd.DataFrame(index=idx)
    out["vix"] = V
    out["vix3m"] = V3
    out["vix_band"] = band
    out["vix_ratio"] = ratio
    out["inverted"] = _nbool(ratio >= 1.0, fin(ratio))
    out["vix_prior_mean"] = P
    out["selloff_day"] = _nbool(V >= selloff_mult * P, fin(V) & fin(P))
    out["spy_ret5"] = S5
    out["smh_ret5"] = M5
    out["broad_selloff"] = _nbool(S5 <= broad_drop, fin(S5))
    out["sector_selloff"] = _nbool((M5 <= sector_drop) & (S5 > sector_spy_floor), fin(M5) & fin(S5))
    reg = pd.Series(np.where(band == "calm", "calm", "volatile"), index=idx, dtype=object)
    reg[~fin(V)] = None
    out["regime"] = reg
    out.index.name = "date"
    return out


def tags_at(tags: pd.DataFrame, dates, *, max_gap_days: int = 7) -> pd.DataFrame:
    """As-of lookup of ``regime_tags`` rows for any dates (the last session on or
    before each date, within ``max_gap_days`` calendar days; else missing)."""
    d = pd.DatetimeIndex(_dates(pd.Series(list(dates))))
    ti = pd.DatetimeIndex(tags.index)
    pos = ti.searchsorted(d, side="right") - 1
    ok = pos >= 0
    gap = np.full(len(d), np.inf)
    gap[ok] = (d[ok] - ti[pos[ok]]).days
    ok &= gap <= max_gap_days
    out = tags.iloc[np.where(ok, pos, 0)].copy()
    out.index = d
    out.index.name = "date"
    if (~ok).any():
        out.iloc[np.flatnonzero(~ok)] = pd.NA
    out["tag_date"] = np.where(ok, ti[np.where(ok, pos, 0)], np.datetime64("NaT"))
    return out
