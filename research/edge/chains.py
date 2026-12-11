"""Option chains: fetch (Yahoo, paced), clean, forward from put-call parity, Black-76 implied vols, ATM variance.

Conventions
- Single-stock and ETF options are American. We use OTM options only (calls K >= F, puts K < F), whose
  early-exercise premium is small, and treat their mid prices as European (standard practice for implied
  distributions; the bias for 1-3 month OTM options at today's rates is far below the bid-ask spread).
- Discount factor D = exp(-r T) from the 3-month Treasury bill (FRED DTB3, latest value on or before the run).
- Forward F from put-call parity on near-the-money strikes with both quotes: F_K = K + (C_K - P_K) / D,
  weighted median with weights 1 / (spread_C + spread_P). Dividends and borrow are absorbed into F.
- T in years = calendar days to expiry / 365 (expiry at the 16:00 ET close). Total implied variance
  w = sigma^2 T is clock-free, so the path engine can match it on any session clock.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

SQ2PI = math.sqrt(2 * math.pi)


# ---------------------------------------------------------------- Black-76

def b76_price(F, K, D, s, is_call):
    """Black-76 price with total vol s = sigma*sqrt(T) (vectorised)."""
    F, K, D, s = (np.asarray(x, float) for x in (F, K, D, s))
    s = np.maximum(s, 1e-12)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    call = D * (F * ndtr(d1) - K * ndtr(d2))
    put = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def b76_vega_total(F, K, D, s):
    """d price / d s (s = total vol)."""
    F, K, D, s = (np.asarray(x, float) for x in (F, K, D, s))
    s = np.maximum(s, 1e-12)
    d1 = np.log(F / K) / s + 0.5 * s
    return D * F * np.exp(-0.5 * d1 ** 2) / SQ2PI


def implied_total_vol(price, F, K, D, is_call, lo=1e-4, hi=6.0, iters=80):
    """Total implied vol s (sigma*sqrt(T)) by vectorised bisection on the Black-76 price.
    Returns NaN where the price is outside the no-arbitrage bounds (intrinsic, upper bound)."""
    price, F, K, D = (np.asarray(x, float) for x in (price, F, K, D))
    is_call = np.asarray(is_call, bool)
    intrinsic = np.where(is_call, D * np.maximum(F - K, 0), D * np.maximum(K - F, 0))
    upper = np.where(is_call, D * F, D * K)
    ok = np.isfinite(price) & (price > intrinsic + 1e-12) & (price < upper - 1e-12)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        pm = b76_price(F, K, D, m, is_call)
        big = pm > price
        b = np.where(big, m, b)
        a = np.where(big, a, m)
    s = 0.5 * (a + b)
    return np.where(ok, s, np.nan)


# ---------------------------------------------------------------- one expiry

@dataclass
class Expiry:
    ticker: str
    expiry: pd.Timestamp
    T: float                 # years (calendar days / 365)
    D: float                 # discount factor
    F: float                 # forward from parity
    F_n: int                 # strikes used for the forward
    spot: float
    quotes: pd.DataFrame     # cleaned OTM quotes: K, is_call, bid, ask, mid, half, s (total iv), k=ln(K/F)
    atm_w: float             # ATM total implied variance at K = F
    atm_w_se: float          # rough standard error of atm_w (from the local fit)
    flags: list = field(default_factory=list)


def clean_side(df: pd.DataFrame, is_call: bool) -> pd.DataFrame:
    """Keep two-sided quotes with bid > 0, ask > bid, and a spread no wider than the mid."""
    x = df.copy()
    x = x[["strike", "bid", "ask", "lastPrice", "volume", "openInterest", "lastTradeDate"]].copy()
    x = x.rename(columns={"strike": "K"})
    x["is_call"] = is_call
    for c in ("K", "bid", "ask", "lastPrice", "volume", "openInterest"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[(x["bid"] > 0) & (x["ask"] > x["bid"]) & np.isfinite(x["K"])]
    x["mid"] = 0.5 * (x["bid"] + x["ask"])
    x["half"] = 0.5 * (x["ask"] - x["bid"])
    x = x[x["half"] <= x["mid"]]          # spread <= 2 x mid: drop one-tick junk quotes on the far wings
    return x.reset_index(drop=True)


def forward_from_parity(calls: pd.DataFrame, puts: pd.DataFrame, D: float, spot: float, band: float = 0.10):
    m = calls.merge(puts, on="K", suffixes=("_c", "_p"))
    m = m[(m["K"] >= spot * (1 - band)) & (m["K"] <= spot * (1 + band))]
    if len(m) < 2:
        return np.nan, 0
    fk = m["K"] + (m["mid_c"] - m["mid_p"]) / D
    wt = 1.0 / (m["half_c"] + m["half_p"]).clip(lower=1e-4)
    o = np.argsort(fk.to_numpy())
    cw = np.cumsum(wt.to_numpy()[o])
    F = float(fk.to_numpy()[o][np.searchsorted(cw, cw[-1] / 2)])
    return F, int(len(m))


def build_expiry(ticker: str, expiry: pd.Timestamp, asof: pd.Timestamp, spot: float, r: float,
                 calls_raw: pd.DataFrame, puts_raw: pd.DataFrame) -> Expiry | None:
    """Clean one expiry and compute F, OTM implied vols and the ATM total variance. asof is the quote time
    (tz-naive New York time); the expiry is taken at 16:00 New York time on the expiry date."""
    exp_t = pd.Timestamp(expiry).normalize() + pd.Timedelta(hours=16)
    T = max((exp_t - asof).total_seconds() / (365.0 * 86400.0), 1.0 / 365.0 / 24.0)
    D = math.exp(-r * T)
    calls = clean_side(calls_raw, True)
    puts = clean_side(puts_raw, False)
    flags = []
    F, nF = forward_from_parity(calls, puts, D, spot)
    if not np.isfinite(F):
        F, nF = spot / D, 0
        flags.append("forward_from_rate")
    elif abs(F * D / spot - 1) > 0.03:
        flags.append(f"forward_off_{F * D / spot - 1:+.3f}")
    q = pd.concat([calls[calls["K"] >= F], puts[puts["K"] < F]], ignore_index=True).sort_values("K")
    if len(q) < 4:
        return None
    q["s"] = implied_total_vol(q["mid"].to_numpy(), F, q["K"].to_numpy(), D, q["is_call"].to_numpy())
    q["k"] = np.log(q["K"] / F)
    q = q[np.isfinite(q["s"])].reset_index(drop=True)
    if len(q) < 4:
        return None
    atm_w, se = atm_total_variance(q)
    if not np.isfinite(atm_w):
        return None
    return Expiry(ticker, pd.Timestamp(expiry), T, D, F, nF, spot, q, atm_w, se, flags)


def atm_total_variance(q: pd.DataFrame, band_sd: float = 0.6):
    """ATM total implied variance: weighted quadratic fit of w = s^2 on k within |k| <= band_sd * s_atm
    (iterated once), weights = vega / half-spread. Returns (w(0), standard error)."""
    s0 = float(np.interp(0.0, q["k"], q["s"]))
    for _ in range(2):
        sel = q[np.abs(q["k"]) <= max(band_sd * s0, 0.02)]
        if len(sel) < 3:
            sel = q.iloc[np.argsort(np.abs(q["k"].to_numpy()))[:3]]
        k = sel["k"].to_numpy()
        w = sel["s"].to_numpy() ** 2
        vega = b76_vega_total(1.0, np.exp(k), 1.0, sel["s"].to_numpy())
        wt = vega / np.maximum(sel["half"].to_numpy() / sel["K"].to_numpy(), 1e-5)
        X = np.vstack([np.ones_like(k), k, k ** 2]).T if len(sel) >= 4 else np.vstack([np.ones_like(k), k]).T
        W = np.sqrt(wt)[:, None]
        beta, *_ = np.linalg.lstsq(X * W, w * W[:, 0], rcond=None)
        resid = w - X @ beta
        dof = max(len(k) - X.shape[1], 1)
        cov = np.linalg.pinv((X * W).T @ (X * W)) * (np.sum(wt * resid ** 2) / dof)
        w0 = float(beta[0])
        s0 = math.sqrt(max(w0, 1e-8))
    return (w0 if w0 > 0 else np.nan), float(math.sqrt(max(cov[0, 0], 0.0)))


# ---------------------------------------------------------------- fetch (Yahoo, paced)

class Pacer:
    """Minimum spacing between Yahoo calls, with exponential backoff on rate-limit errors."""

    def __init__(self, spacing: float = 1.2, max_tries: int = 6, base_sleep: float = 8.0):
        self.spacing, self.max_tries, self.base_sleep = spacing, max_tries, base_sleep
        self.last = 0.0
        self.calls = 0
        self.retries = 0

    def call(self, fn, *a, **kw):
        for k in range(self.max_tries):
            wait = self.spacing - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            self.calls += 1
            try:
                return fn(*a, **kw)
            except Exception as e:  # yfinance raises YFRateLimitError / HTTPError / JSON errors
                msg = f"{type(e).__name__}: {e}"
                transient = any(s in msg for s in ("Rate", "429", "Too Many", "timed out", "Timeout",
                                                   "Connection", "Expecting value", "502", "503", "504"))
                if not transient or k == self.max_tries - 1:
                    raise
                self.retries += 1
                time.sleep(self.base_sleep * (2 ** k))
        raise RuntimeError("unreachable")


def install_yahoo_crumb_guard() -> bool:
    """yfinance 1.8 stores the body of a rate-limited (HTTP 429) crumb response as the crumb before raising, then
    reuses it for every later request in the process: after one 429 every options request comes back empty
    (seen 2026-12-11 00:52 ET: all 135 expiry lists empty). Wrap its crumb step so a failed or junk crumb is dropped
    and fetched again on the next request. Idempotent; a no-op if yfinance's internals differ."""
    try:
        from yfinance import data as _yd
        cls = _yd.YfData
        if getattr(cls, "_edge_crumb_guard", False):
            return True
        orig = cls._get_cookie_and_crumb
    except Exception:
        return False

    def guarded(self, *a, **kw):
        try:
            crumb, strategy = orig(self, *a, **kw)
        except Exception:
            self._crumb = None
            raise
        if crumb is not None and ("Too Many" in str(crumb) or "<html" in str(crumb).lower()):
            self._crumb = None
            crumb = None
        return crumb, strategy
    cls._get_cookie_and_crumb = guarded
    cls._edge_crumb_guard = True
    return True


def yahoo_expiries(t, pacer: Pacer) -> list:
    """The Ticker's listed expiries. An empty list is Yahoo's answer without a valid crumb (every name in the
    universe lists options), so it is retried through the pacer's backoff like a rate-limit error."""
    install_yahoo_crumb_guard()

    def f():
        o = list(t.options)
        if not o:
            raise RuntimeError("Rate-limited: empty expiry list")
        return o
    return [pd.Timestamp(e) for e in pacer.call(f)]


def fetch_chain(ticker: str, pick_expiries, pacer: Pacer):
    """Fetch the expiry list, then the chains for the expiries chosen by pick_expiries(list[Timestamp]).
    Returns (spot_info, {expiry: (calls, puts)}, fetched_at_utc)."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    exps = yahoo_expiries(t, pacer)
    chosen = pick_expiries(exps)
    out = {}
    for e in chosen:
        ch = pacer.call(t.option_chain, e.strftime("%Y-%m-%d"))
        out[e] = (ch.calls, ch.puts)
    info = {}
    try:
        u = ch.underlying if out else {}
        info = {k: u.get(k) for k in ("regularMarketPrice", "regularMarketTime", "bid", "ask",
                                       "preMarketPrice", "postMarketPrice", "regularMarketPreviousClose")}
    except Exception:
        pass
    return info, out, pd.Timestamp.now(tz="UTC")


# every process that fetches Yahoo chains through this module (live, events) gets the crumb guard
install_yahoo_crumb_guard()
