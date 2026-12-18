"""The price basis of Robinhood day bars (LIVE_LETF.md 21 A1, P8; supersedes the "all" basis of 10.3, 13.2, 13.5).

Robinhood's get_equity_historicals takes adjustment_type "none" (raw), "split" (raw prices adjusted for splits only)
or "all" (split plus distributions, applied ADDITIVELY: every price before an ex-date is shifted down by that
distribution; TECL before its 2026-12-10 distribution reads Yahoo's close minus 19.56). Returns on the "all" basis
are not total returns. The am therefore fetches both bases for the same symbols and window, and:

- D_k, the distribution with ex-date k, is the step at k of (split close - all close): diff_t = sum of D_k over
  k > t, the same on open, high, low and close; it never grows forward in time. A symbol whose two bases do not fit
  that shape, or that lacks either basis, has no Robinhood total-return basis: it is never used on the "all" basis.
- Total returns (the state, 13.5): r_t = (P_t + D_t) / P_{t-1} - 1 on the split closes P, as Yahoo's
  (close + dividend) / previous close - 1: the two sources compare like with like.
- Barriers (resolution, 10.3): the fund's NAV total return, the event of the forecasts (6.7: F_t = F_{t-1} (1 + L r_t
  - k_t), distributions not modeled; decision 12). A price X of session s (open, high, low or close) has the level
  level_{s-1}(close) x (X + D_s) / P_{s-1}, D_s = 0 off ex-dates: on an ex-date the distribution is added back to all
  four prices, and from its close on it is reinvested. Relative to the entry e: (X + D_s) / P_e x the product of
  (P_k + D_k) / P_k over the ex-dates e < k < s. An ex-date on the entry session is not applied (its close is already
  ex), one on the exit session is. (A1 first used f_k = 1 - D_k / P_{k-1}, which reads a NAV move m on an ex-date as
  m / (1 - D_k / P_{k-1}); the review of A1 found it, P8-1.)

Research only: arithmetic on saved results; nothing here calls a tool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fyl_common as C

PB = C.cfg()["rh"]["price_basis"]
PRICES = ("open", "high", "low", "close")


def _frame(b: pd.DataFrame) -> pd.DataFrame:
    x = b.copy()
    x["date"] = pd.to_datetime(x["date"])
    return x.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _diffs(split: pd.DataFrame, allb: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    s, a = _frame(split), _frame(allb)
    if len(s) != len(a) or not (s["date"].to_numpy() == a["date"].to_numpy()).all():
        return None, "the two bases hold different dates"
    d = pd.DataFrame({"date": s["date"]})
    for col in PRICES:
        d[col] = s[col].to_numpy(float) - a[col].to_numpy(float)
    d["P"] = s["close"].to_numpy(float)
    return d, None


def dist_steps(split: pd.DataFrame, allb: pd.DataFrame, tol: float | None = None
               ) -> tuple[pd.Series | None, str | None]:
    """(D_k by ex-date, None) from one symbol's bars on the two bases fetched together, or (None, reason)."""
    tol = float(PB["dist_tol"] if tol is None else tol)
    d, why = _diffs(split, allb)
    if d is None:
        return None, why
    if not len(d):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), None
    c = d["close"].to_numpy(float)
    for col in ("open", "high", "low"):
        if np.abs(d[col].to_numpy(float) - c).max() > tol:
            return None, f"the shift differs between {col} and close"
    if (c < -tol).any():
        return None, "an all price above its split price"
    step = c[:-1] - c[1:]                       # D at the later date of each pair
    if (step < -tol).any():
        return None, "the shift grows forward in time"
    idx = np.nonzero(step > tol)[0] + 1
    return pd.Series(step[idx - 1], index=pd.DatetimeIndex(d["date"].iloc[idx]), dtype=float), None


def pending_after(split: pd.DataFrame, allb: pd.DataFrame) -> float:
    """The shift left on the last bar: distributions with an ex-date after the bars (e.g. on T)."""
    d, _ = _diffs(split, allb)
    return float(d["close"].iloc[-1]) if d is not None and len(d) else 0.0


def with_dist(split: pd.DataFrame, D: pd.Series | None) -> pd.DataFrame:
    """The split bars with a `dist` column (D on its ex-date, else 0)."""
    x = _frame(split)
    x["dist"] = 0.0
    if D is not None and len(D):
        m = x["date"].isin(D.index)
        x.loc[m, "dist"] = D.reindex(x.loc[m, "date"]).to_numpy(float)
    return x


def combine(split_bars: dict, all_bars: dict, tol: float | None = None
            ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """symbol -> split bars with `dist` for every symbol both bases hold consistently; symbol -> reason for the rest
    ("no split bars", "no all bars", or the inconsistency). Never the "all" bars alone."""
    out, why = {}, {}
    for sym in sorted(set(split_bars) | set(all_bars)):
        s, a = split_bars.get(sym), all_bars.get(sym)
        if s is None or not len(s):
            why[sym] = "no split bars"
            continue
        if a is None or not len(a):
            why[sym] = "no all bars"
            continue
        D, w = dist_steps(s, a, tol)
        if D is None:
            why[sym] = w
            continue
        out[sym] = with_dist(s, D)
    return out, why


def tr_returns(b: pd.DataFrame) -> pd.Series:
    """Total returns (P_t + D_t) / P_{t-1} - 1 of bars with a `dist` column (plain close ratios without one)."""
    c = b["close"].to_numpy(float)
    dv = b["dist"].to_numpy(float) if "dist" in b else np.zeros(len(c))
    return pd.Series((c[1:] + dv[1:]) / c[:-1] - 1.0, index=pd.DatetimeIndex(b["date"].iloc[1:]))


def tr_affine(close, dist) -> tuple[np.ndarray, np.ndarray]:
    """The NAV total-return level of every price of bars with closes P and distributions D (10.3 as amended, P8-1):
    returns (a, d) such that a price X of bar i has the level a_i x (X + d_i), on the scale where the first bar's
    close is 1. I_t = the product of (P_k + D_k) / P_{k-1} over 0 < k <= t (I_0 = 1) is the level of close t;
    a_i = I_{i-1} / P_{i-1} for i > 0 and a_0 = 1 / P_0; d = D with d_0 = 0 (the first bar's own distribution is not
    applied: its close is the base). Levels relative to an entry bar e are a_i (X + d_i) / (a_e (P_e + d_e))."""
    c = np.asarray(close, float)
    d = np.asarray(dist, float).copy()
    n = len(c)
    a = np.empty(n)
    if not n:
        return a, d
    d[0] = 0.0
    I = np.cumprod(np.r_[1.0, (c[1:] + d[1:]) / c[:-1]])
    a[0] = 1.0 / c[0]
    a[1:] = I[:-1] / c[:-1]
    return a, d
