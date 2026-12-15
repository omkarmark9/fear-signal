"""Single-name backtester with realistic daily fills (research only; no orders).

Vehicles (a long-only, options-level-2 account: no short stock, no spreads, no
margin): 'stock'; 'letf' (an actual fund series when supplied, else a
synthetic fund from ``letf_nav``); 'call' / 'put' (long, Black-Scholes from an
IV series or a quote table); 'covered_call' (long stock + short call);
'csp' (short put secured by cash equal to the strike). An inverse view is
expressed by BUYING the inverse fund or a put, never by shorting.

Fills
-----
* Entry at the close of the signal day, paying half the spread (stock / fund:
  close x (1 + half-spread); option: mid + half the quoted spread = the ask;
  covered call: stock at the ask, call sold at the bid; CSP: put sold at the
  bid with the strike held in cash).
* A GTC limit sell at the target fills at the target when the session's HIGH
  >= target, or at the OPEN when the open gaps above the target (no spread:
  it is a resting limit order).
* The stop is close-based: it triggers when the CLOSE <= stop and exits at
  that close less the half-spread, so a gap through the stop is realized.
* Optional trailing rule, close-based: exit when the close <= (highest close
  since entry) x (1 - trail), once armed (highest close >= entry x (1 +
  trail_activate)).
* Time exit at the close of session H (less the half-spread); options exit at
  the last session on or before expiry at intrinsic less the half-spread.
* Within a session: target (intraday) first, then stop, trail, expiry, time.
* Everything is evaluated on the held vehicle's own OHLC. A synthetic fund's
  OHLC is built from the underlying, afresh from each entry close (so nothing
  before the entry, such as an earlier wipeout day, can affect the trade):
  close from ``letf_nav`` on close-to-close
  returns; open / high / low = prior fund close x (1 + L x (underlying open /
  high / low over its prior close - 1) + the day's cost-and-financing term),
  high and low swapped when L < 0. A BS option's open / high / low are its
  prices at the underlying's open / high / low with that day's IV (put: high
  from the underlying low). Covered calls and CSPs are evaluated at the close
  only (target / stop / trail on the marked position value), because a
  two-leg position has no single resting order.

Outputs: per-trade records (entry / exit date and price, return, exit reason,
holding sessions, MAE / MFE, regime at entry, period) and a per-strategy
summary (``summarize``) with N trades, N episodes, mean, median, % losers,
worst, episode-level t, Sharpe, total $ at a stated size, Kelly fraction with
its estimation error, capacity, split by regime at entry and by period
(discovery <= 2024-12-31, holdout from 2025-01-01).
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from . import events as ev

try:  # the shared leverage-math module (written by another agent)
    from .levmath import letf_nav as _ext_letf_nav
    LETF_NAV_SOURCE = "levmath.letf_nav"
except ImportError:
    _ext_letf_nav = None
    LETF_NAV_SOURCE = "backtest._letf_nav_private (levmath.py not importable)"
except Exception as exc:  # a broken levmath must not stop research runs, but must be visible
    _ext_letf_nav = None
    LETF_NAV_SOURCE = f"backtest._letf_nav_private (levmath import failed: {exc!r})"
    warnings.warn(LETF_NAV_SOURCE)

__all__ = ["VEHICLES", "Costs", "ExitRules", "Vehicle", "BacktestResult", "letf_nav", "LETF_NAV_SOURCE",
           "ohlc", "synthetic_fund_ohlc", "bs_price", "bs_delta", "implied_vol", "strike_for_delta",
           "expiry_for", "strike_step_for", "run_backtest", "simulate_exit", "summarize", "kelly",
           "strategy_daily", "split_difference"]

VEHICLES = ("stock", "letf", "call", "put", "covered_call", "csp")
YEAR_DAYS = 365.0
TRADING_DAYS = 252
_EPS = 1e-12
_TOL = 1e-9  # relative tolerance for touching a level (110.00 touches entry 100 x 1.1)


# ------------------------------------------------------------------ fund NAV
def _letf_nav_private(r: np.ndarray, L: float, annual_cost: float, cash_rate: float = 0.0) -> np.ndarray:
    """Private stand-in for levmath.letf_nav (same signature and convention),
    used only when levmath cannot be imported.

    Daily-reset fund: gross_t = max(1 + L r_t + (1 - L) cash_rate / 252 -
    annual_cost / 252, 0) (L = 2 pays financing on the borrowed leg; L = -2
    earns it on collateral plus short proceeds). NAV relative to 1 after each
    session, same shape as r; time runs along the last axis ([days] or
    [paths, days])."""
    r = np.asarray(r, float)
    g = 1.0 + L * r + (1.0 - L) * cash_rate / TRADING_DAYS - annual_cost / TRADING_DAYS
    return np.cumprod(np.maximum(g, 0.0), axis=-1)


def letf_nav(r: np.ndarray, L: float, annual_cost: float, cash_rate: float = 0.0) -> np.ndarray:
    """levmath.letf_nav when available, else the private stand-in."""
    if _ext_letf_nav is not None:
        return _ext_letf_nav(r, L, annual_cost, cash_rate)
    return _letf_nav_private(r, L, annual_cost, cash_rate)


def _fund_growth(r: np.ndarray, L: float, annual_cost: float, cash_rate: float) -> np.ndarray:
    """NAV after each of the len(r) sessions (relative to 1 before the first)."""
    nav = np.asarray(letf_nav(np.asarray(r, float), L, annual_cost, cash_rate), float).ravel()
    if len(nav) == len(r) + 1:
        nav = nav[1:] / nav[0]
    elif len(nav) != len(r):
        raise ValueError(f"letf_nav returned {len(nav)} values for {len(r)} returns")
    return nav


# ------------------------------------------------------------------ specs
@dataclass(frozen=True)
class Costs:
    """Per-side half-spreads (inputs). stock / fund: fraction of price. Option:
    max(option x mid, option_min dollars per share) when no quote table is
    supplied (a quote table's own bid / ask are used otherwise)."""

    stock: float = 0.0005
    fund: float = 0.0015
    option: float = 0.02
    option_min: float = 0.05

    def __post_init__(self):
        for k, v in dataclasses.asdict(self).items():
            if not (v >= 0 and np.isfinite(v)):
                raise ValueError(f"Costs.{k} must be a finite number >= 0")


@dataclass(frozen=True)
class ExitRules:
    """horizon: sessions held at most. target / stop / trail: fractions of the
    vehicle's entry price (target 0.10 = sell at +10%; stop 0.08 = exit when the
    close <= entry x 0.92). trail_activate: the gain at which the trail arms."""

    horizon: int = 10
    target: float | None = None
    stop: float | None = None
    trail: float | None = None
    trail_activate: float = 0.0

    def __post_init__(self):
        if int(self.horizon) != self.horizon or self.horizon < 1:
            raise ValueError("horizon must be an integer >= 1")
        if self.target is not None and not self.target > 0:
            raise ValueError("target must be > 0")
        if self.stop is not None and not 0 < self.stop < 1:
            raise ValueError("stop must be in (0, 1)")
        if self.trail is not None and not 0 < self.trail < 1:
            raise ValueError("trail must be in (0, 1)")


@dataclass(frozen=True)
class Vehicle:
    """What is held. letf: leverage, annual_cost (expense ratio plus swap
    spread), cash_rate (annual financing rate inside the NAV), fund_map
    (underlying -> actual fund ticker), fund_source 'auto' | 'actual' |
    'synthetic'. Options: moneyness (strike = spot x moneyness) or delta,
    dte (calendar days; expiry = the first Friday on or after), strike_step,
    rate, div_yield. collateral_rate: annual interest on a CSP's cash."""

    kind: str = "stock"
    leverage: float = 2.0
    annual_cost: float = 0.0105
    cash_rate: float = 0.0
    fund_map: dict | None = None
    fund_source: str = "auto"
    moneyness: float = 1.0
    delta: float | None = None
    dte: int = 30
    strike_step: float | None = None
    rate: float = 0.04
    div_yield: float = 0.0
    collateral_rate: float = 0.0

    def __post_init__(self):
        if self.kind not in VEHICLES:
            raise ValueError(f"vehicle {self.kind!r} is not allowed; allowed: {VEHICLES} "
                             "(no short stock, no spreads)")
        if self.fund_source not in ("auto", "actual", "synthetic"):
            raise ValueError("fund_source must be auto, actual or synthetic")
        if self.kind == "letf" and self.leverage == 0:
            raise ValueError("leverage must be non-zero")
        if self.kind in ("call", "put", "covered_call", "csp"):
            if self.dte < 1:
                raise ValueError("dte must be >= 1")
            if self.delta is None and not self.moneyness > 0:
                raise ValueError("moneyness must be > 0")
            # review R-M2: an unsigned put delta (0.3) made the quote path pick the put with delta
            # nearest +0.3, i.e. the deepest OTM strike, and the BS path fail inside brentq
            lo_, hi_ = (0.0, 1.0) if self.kind in ("call", "covered_call") else (-1.0, 0.0)
            if self.delta is not None and not lo_ < self.delta < hi_:
                raise ValueError(f"delta for a {self.kind} must be in ({lo_:g}, {hi_:g}): signed, puts negative")


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    daily: pd.DataFrame
    skipped: pd.DataFrame
    calendar: pd.DatetimeIndex
    config: dict = field(default_factory=dict)

    def summary(self, **kw) -> pd.DataFrame:
        kw.setdefault("calendar", self.calendar)
        return summarize(self.trades, self.daily, **kw)


# ------------------------------------------------------------------ prices
def ohlc(prices: pd.DataFrame, ticker: str, *, adjusted: bool = True) -> pd.DataFrame:
    """One ticker's sessions: open, high, low, close (adjusted by adj_close /
    close when ``adjusted``), raw_close, volume. Inconsistent bars (high below
    open/close, low above) are widened to contain open and close; the count is
    in ``.attrs['repaired_bars']``."""
    ev._need(prices, ("date", "ticker", "open", "high", "low", "close"), "prices")
    p = prices[prices["ticker"].astype(str) == str(ticker)]
    if p.empty:
        raise KeyError(f"no prices for {ticker!r}")
    d = pd.DataFrame({"open": pd.to_numeric(p["open"], errors="coerce").to_numpy(float),
                      "high": pd.to_numeric(p["high"], errors="coerce").to_numpy(float),
                      "low": pd.to_numeric(p["low"], errors="coerce").to_numpy(float),
                      "close": pd.to_numeric(p["close"], errors="coerce").to_numpy(float),
                      "volume": pd.to_numeric(p["volume"], errors="coerce").to_numpy(float)
                      if "volume" in p.columns else np.nan},
                     index=pd.DatetimeIndex(ev._dates(p["date"]), name="date"))
    d["raw_close"] = d["close"]
    if adjusted and "adj_close" in p.columns:
        f = pd.to_numeric(p["adj_close"], errors="coerce").to_numpy(float) / d["close"].to_numpy(float)
        f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
        for c in ("open", "high", "low", "close"):
            d[c] = d[c].to_numpy(float) * f
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[np.isfinite(d["close"].to_numpy(float)) & (d["close"].to_numpy(float) > 0)]
    o = d["open"].fillna(d["close"]).to_numpy(float)
    c = d["close"].to_numpy(float)
    h = d["high"].fillna(d["close"]).to_numpy(float)
    lo = d["low"].fillna(d["close"]).to_numpy(float)
    hi2 = np.maximum.reduce([h, o, c])
    lo2 = np.minimum.reduce([lo, o, c])
    rep = int(((hi2 != h) | (lo2 != lo)).sum())
    d["open"], d["high"], d["low"] = o, hi2, lo2
    d.attrs["repaired_bars"] = rep
    return d


def synthetic_fund_ohlc(u: pd.DataFrame, L: float, annual_cost: float, cash_rate: float = 0.0,
                        base: float = 100.0) -> pd.DataFrame:
    """OHLC of a daily-reset L x fund built from the underlying's OHLC ``u``.

    close_t = base x NAV_t (letf_nav on close-to-close returns). With
    c_t = close_t / close_{t-1} - (1 + L r_t) (expense and financing for the
    day): open_t = close_{t-1} (1 + L (O_t / C_{t-1} - 1) + c_t), and the same
    for high / low; for L < 0 the fund's high comes from the underlying's low.
    Carrying c_t into open / high / low keeps every bar consistent (low <=
    open, close <= high); levmath.letf_intraday omits it, a difference of the
    day's cost term only (about 1-2 bps a session at 1-4% a year)."""
    C = u["close"].to_numpy(float)
    O, H, Lo = (u[c].to_numpy(float) for c in ("open", "high", "low"))
    n = len(C)
    if n == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=u.index)
    r = C[1:] / C[:-1] - 1.0
    bad = ~np.isfinite(r)
    r = np.where(bad, 0.0, r)
    close_f = base * np.r_[1.0, _fund_growth(r, L, annual_cost, cash_rate)]
    pf = close_f[:-1]
    c = close_f[1:] / np.maximum(pf, _EPS) - (1.0 + L * r)
    pc = C[:-1]
    fo = pf * (1.0 + L * (O[1:] / pc - 1.0) + c)
    fh = pf * (1.0 + L * (H[1:] / pc - 1.0) + c)
    fl = pf * (1.0 + L * (Lo[1:] / pc - 1.0) + c)
    if L < 0:
        fh, fl = fl, fh
    floor = 1e-9 * base
    out = pd.DataFrame({"open": np.r_[base, np.maximum(fo, floor)], "high": np.r_[base, np.maximum(fh, floor)],
                        "low": np.r_[base, np.maximum(fl, floor)], "close": np.maximum(close_f, floor),
                        "volume": np.nan}, index=u.index)
    out["raw_close"] = out["close"]
    out.attrs["zero_return_fills"] = int(bad.sum())
    return out


# ------------------------------------------------------------------ options
def bs_price(S, K, T, vol, kind: str, r: float = 0.04, q: float = 0.0):
    """Black-Scholes-Merton price (vectorized; T in years; intrinsic when T or vol <= 0)."""
    S, K, T, vol = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, vol)))
    if kind not in ("call", "put"):
        raise ValueError("kind must be call or put")
    out = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
    out = np.array(out, float)
    live = (T > 0) & (vol > 0) & (S > 0) & (K > 0)
    if live.any():
        s, k, t, v = S[live], K[live], T[live], vol[live]
        sq = v * np.sqrt(t)
        d1 = (np.log(s / k) + (r - q + 0.5 * v * v) * t) / sq
        d2 = d1 - sq
        if kind == "call":
            px = s * np.exp(-q * t) * special.ndtr(d1) - k * np.exp(-r * t) * special.ndtr(d2)
        else:
            px = k * np.exp(-r * t) * special.ndtr(-d2) - s * np.exp(-q * t) * special.ndtr(-d1)
        out[live] = np.maximum(px, 0.0)
    return out if out.ndim else float(out)


def bs_delta(S, K, T, vol, kind: str, r: float = 0.04, q: float = 0.0) -> float:
    if T <= 0 or vol <= 0:
        itm = S > K if kind == "call" else S < K
        return (1.0 if kind == "call" else -1.0) * float(itm)
    d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    return math.exp(-q * T) * (special.ndtr(d1) if kind == "call" else special.ndtr(d1) - 1.0)


def implied_vol(px: float, S: float, K: float, T: float, kind: str, r: float = 0.04, q: float = 0.0) -> float:
    """Implied volatility by Brent's method; NaN outside the no-arbitrage bounds."""
    if not (T > 0 and px > 0 and S > 0 and K > 0):
        return float("nan")
    lo, hi = bs_price(S, K, T, 1e-4, kind, r, q), bs_price(S, K, T, 6.0, kind, r, q)
    if not lo < px < hi:
        return float("nan")
    return float(optimize.brentq(lambda v: bs_price(S, K, T, v, kind, r, q) - px, 1e-4, 6.0, xtol=1e-8))


def strike_for_delta(S: float, T: float, vol: float, kind: str, target: float, r: float = 0.04,
                     q: float = 0.0) -> float:
    """Strike with the given delta (calls: target in (0, 1); puts: in (-1, 0))."""
    f = lambda K: bs_delta(S, K, T, vol, kind, r, q) - target  # noqa: E731
    return float(optimize.brentq(f, S * 0.05, S * 20.0, xtol=1e-8 * S))


def expiry_for(date, dte: int) -> pd.Timestamp:
    """The first Friday on or after date + dte calendar days."""
    d = pd.Timestamp(date).normalize() + pd.Timedelta(days=int(dte))
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7)


def strike_step_for(S: float) -> float:
    return 0.5 if S < 25 else 1.0 if S < 100 else 2.5 if S < 250 else 5.0 if S < 1000 else 10.0


def _iv_series(iv, ticker: str, index: pd.DatetimeIndex) -> pd.Series:
    """Decimal IV for one ticker on ``index`` (forward-filled at most 5 sessions).

    KeyError: no IV for this ticker (the signal is skipped). ValueError:
    malformed input (raised)."""
    if iv is None:
        raise ValueError("option vehicles need an IV series (iv=) or a quote table (quotes=)")
    if np.isscalar(iv):
        s = pd.Series(float(iv), index=index)
    elif isinstance(iv, pd.Series):
        s = iv.astype(float)
    elif isinstance(iv, pd.DataFrame) and {"date", "ticker", "iv"} <= set(iv.columns):
        x = iv[iv["ticker"].astype(str) == ticker]
        if x.empty:
            raise KeyError(ticker)
        s = pd.Series(pd.to_numeric(x["iv"], errors="coerce").to_numpy(float), index=ev._dates(x["date"]))
    elif isinstance(iv, pd.DataFrame):
        if ticker not in iv.columns:
            raise KeyError(ticker)
        s = iv[ticker].astype(float)
    else:
        raise ValueError("iv must be a scalar, a Series, a wide frame by ticker or a long frame date/ticker/iv")
    s.index = pd.DatetimeIndex(ev._dates(pd.Series(s.index)))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if (s.dropna() > 5).any():
        raise ValueError("IV must be a decimal (0.85 = 85%), found values > 5")
    full = s.reindex(s.index.union(index)).ffill(limit=5)
    return full.reindex(index)


# ------------------------------------------------------------------ exit engine
def simulate_exit(O, H, Lo, C, hs, e: int, entry_px: float, rules: ExitRules, *, expiry_i: int | None = None,
                  expiry_px=None) -> dict | None:
    """Walk sessions e+1.. of ONE long vehicle until it exits.

    O, H, Lo, C: the vehicle's own prices; hs: absolute half-spread per
    session for market exits at the close; expiry_i / expiry_px(i): the option
    expiry session and its exit price. Returns None when no session follows
    the entry. See the module docstring for the fill rules."""
    n = len(C)
    if e + 1 >= n:
        return None
    tgt = entry_px * (1 + rules.target) if rules.target is not None else math.inf
    stp = entry_px * (1 - rules.stop) if rules.stop is not None else -math.inf
    tgt_touch, stp_touch = tgt * (1 - _TOL), stp * (1 + _TOL)
    peak, armed = entry_px, rules.trail is not None and rules.trail_activate <= 0
    mae = mfe = 0.0
    end = e + rules.horizon if expiry_i is None else min(e + rules.horizon, expiry_i)
    last = min(end, n - 1)
    for t in range(e + 1, last + 1):
        if O[t] > tgt:
            mfe = max(mfe, O[t] / entry_px - 1)
            return {"exit_i": t, "exit_px": float(O[t]), "reason": "target_gap", "mae": mae, "mfe": mfe, "open": False}
        if H[t] >= tgt_touch:
            mae = min(mae, Lo[t] / entry_px - 1)
            mfe = max(mfe, tgt / entry_px - 1)
            return {"exit_i": t, "exit_px": float(tgt), "reason": "target", "mae": mae, "mfe": mfe, "open": False}
        mae = min(mae, Lo[t] / entry_px - 1)
        mfe = max(mfe, H[t] / entry_px - 1)
        px_close = max(C[t] - hs[t], 0.0)
        if C[t] <= stp_touch:
            return {"exit_i": t, "exit_px": px_close, "reason": "stop", "mae": mae, "mfe": mfe, "open": False}
        if rules.trail is not None:
            if armed and C[t] <= peak * (1 - rules.trail) * (1 + _TOL):
                return {"exit_i": t, "exit_px": px_close, "reason": "trail", "mae": mae, "mfe": mfe, "open": False}
            peak = max(peak, C[t])
            if not armed and peak >= entry_px * (1 + rules.trail_activate) * (1 - _TOL):
                armed = True
        if expiry_i is not None and t == expiry_i:
            return {"exit_i": t, "exit_px": float(expiry_px(t)), "reason": "expiry", "mae": mae, "mfe": mfe,
                    "open": False}
        if t == e + rules.horizon:
            return {"exit_i": t, "exit_px": px_close, "reason": "time", "mae": mae, "mfe": mfe, "open": False}
    t = last
    return {"exit_i": t, "exit_px": max(C[t] - hs[t], 0.0), "reason": "end_of_data", "mae": mae, "mfe": mfe,
            "open": True}


def _simulate_value(V, Vlo, Vhi, proceeds, e: int, capital: float, rules: ExitRules, expiry_i: int,
                    expiry_proceeds) -> dict | None:
    """Close-evaluated exits on a two-leg position's marked value V (per share)."""
    n = len(V)
    if e + 1 >= n:
        return None
    tgt = capital * (1 + rules.target) if rules.target is not None else math.inf
    stp = capital * (1 - rules.stop) if rules.stop is not None else -math.inf
    peak, armed = capital, rules.trail is not None and rules.trail_activate <= 0
    mae = mfe = 0.0
    last = min(e + rules.horizon, expiry_i, n - 1)
    for t in range(e + 1, last + 1):
        mae = min(mae, Vlo[t] / capital - 1)
        mfe = max(mfe, Vhi[t] / capital - 1)
        if t == expiry_i:
            return {"exit_i": t, "exit_px": float(expiry_proceeds(t)), "reason": "expiry", "mae": mae, "mfe": mfe,
                    "open": False}
        if V[t] >= tgt * (1 - _TOL):
            return {"exit_i": t, "exit_px": float(proceeds[t]), "reason": "target", "mae": mae, "mfe": mfe,
                    "open": False}
        if V[t] <= stp * (1 + _TOL):
            return {"exit_i": t, "exit_px": float(proceeds[t]), "reason": "stop", "mae": mae, "mfe": mfe,
                    "open": False}
        if rules.trail is not None:
            if armed and V[t] <= peak * (1 - rules.trail) * (1 + _TOL):
                return {"exit_i": t, "exit_px": float(proceeds[t]), "reason": "trail", "mae": mae, "mfe": mfe,
                        "open": False}
            peak = max(peak, V[t])
            if not armed and peak >= capital * (1 + rules.trail_activate) * (1 - _TOL):
                armed = True
        if t == e + rules.horizon:
            return {"exit_i": t, "exit_px": float(proceeds[t]), "reason": "time", "mae": mae, "mfe": mfe,
                    "open": False}
    t = last
    return {"exit_i": t, "exit_px": float(proceeds[t]), "reason": "end_of_data", "mae": mae, "mfe": mfe,
            "open": True}


# ------------------------------------------------------------------ option paths
def _expiry_index(dates: pd.DatetimeIndex, expiry: pd.Timestamp) -> int | None:
    """Index of the last session on or before expiry; None when the data end
    before the expiry date (the end of the data is not the expiry)."""
    if len(dates) == 0 or dates[-1] < expiry:
        return None
    return int(dates.searchsorted(expiry, side="right")) - 1


def _bs_option_path(u: pd.DataFrame, e: int, last: int, K: float, expiry: pd.Timestamp, kind: str,
                    ivs: pd.Series, veh: Vehicle) -> dict:
    """BS prices of a fixed contract at the underlying's O/H/L/C for sessions e..last."""
    sl = slice(e, last + 1)
    dates = u.index[sl]
    T = np.maximum((expiry - dates).days.to_numpy(float), 0.0) / YEAR_DAYS
    v = ivs.iloc[sl].to_numpy(float)
    p = {c: bs_price(u[c].to_numpy(float)[sl], K, T, v, kind, veh.rate, veh.div_yield)
         for c in ("open", "high", "low", "close")}
    if kind == "put":
        p["high"], p["low"] = p["low"], p["high"]
    return p


def _quote_contract(quotes: pd.DataFrame, ticker: str, date: pd.Timestamp, kind: str, S: float, veh: Vehicle,
                    rate: float):
    q = quotes[(quotes["ticker"] == ticker) & (quotes["kind"] == kind) & (quotes["date"] == date)]
    q = q[np.isfinite(q["bid"].to_numpy(float)) & np.isfinite(q["ask"].to_numpy(float)) & (q["ask"] > 0)]
    if q.empty:
        return None
    want = date + pd.Timedelta(days=int(veh.dte))
    exps = np.sort(q["expiry"].unique())
    later = exps[exps >= np.datetime64(want)]
    expiry = pd.Timestamp(later[0] if len(later) else exps[-1])
    q = q[q["expiry"] == expiry]
    if veh.delta is not None:
        T = max((expiry - date).days, 0) / YEAR_DAYS
        mids = (q["bid"].to_numpy(float) + q["ask"].to_numpy(float)) / 2
        dl = []
        for K, m in zip(q["strike"].to_numpy(float), mids):
            vol = implied_vol(m, S, K, T, kind, rate, veh.div_yield)
            dl.append(bs_delta(S, K, T, vol, kind, rate, veh.div_yield) if np.isfinite(vol) else np.nan)
        dl = np.abs(np.asarray(dl) - veh.delta)
        if not np.isfinite(dl).any():
            return None
        K = float(q["strike"].to_numpy(float)[int(np.nanargmin(dl))])
    else:
        ks = q["strike"].to_numpy(float)
        K = float(ks[int(np.argmin(np.abs(ks - S * veh.moneyness)))])
    return K, expiry


def _quote_option_path(quotes: pd.DataFrame, u: pd.DataFrame, ticker: str, e: int, last: int, K: float,
                       expiry: pd.Timestamp, kind: str, veh: Vehicle, costs: Costs) -> dict:
    """Quoted mid / half-spread per session; O/H/L from the table when present,
    else from BS at the underlying's O/H/L with that session's implied vol;
    missing quotes use the last implied vol and the cost model (counted)."""
    q = quotes[(quotes["ticker"] == ticker) & (quotes["kind"] == kind) & (quotes["expiry"] == expiry)
               & (np.abs(quotes["strike"] - K) < 1e-9)]
    q = q.drop_duplicates("date", keep="last").set_index("date")
    dates = u.index[e:last + 1]
    out = {c: np.empty(len(dates)) for c in ("open", "high", "low", "close", "hs", "volume")}
    last_iv, gaps = float("nan"), 0
    for j, d in enumerate(dates):
        t = e + j
        S = {c: float(u[c].iloc[t]) for c in ("open", "high", "low", "close")}
        T = max((expiry - d).days, 0) / YEAR_DAYS
        row = q.loc[d] if d in q.index else None
        if row is not None and np.isfinite(row["bid"]) and np.isfinite(row["ask"]) and row["ask"] > 0:
            mid, hs = (row["bid"] + row["ask"]) / 2, (row["ask"] - row["bid"]) / 2
            iv = implied_vol(mid, S["close"], K, T, kind, veh.rate, veh.div_yield)
            last_iv = iv if np.isfinite(iv) else last_iv
            vol_ = float(row["volume"]) if "volume" in q.columns and np.isfinite(row["volume"]) else np.nan
        else:
            gaps += 1
            mid = float(bs_price(S["close"], K, T, last_iv, kind, veh.rate, veh.div_yield)) if np.isfinite(last_iv) \
                else float(max(S["close"] - K, 0) if kind == "call" else max(K - S["close"], 0))
            hs, iv, row, vol_ = max(costs.option * mid, costs.option_min), last_iv, None, np.nan
        out["close"][j], out["hs"][j], out["volume"][j] = mid, hs, vol_
        have = row is not None and all(c in q.columns for c in ("open", "high", "low")) and \
            all(np.isfinite(row[c]) for c in ("open", "high", "low"))
        if have:
            o, h, lo = float(row["open"]), float(row["high"]), float(row["low"])
        else:
            v = iv if np.isfinite(iv) else last_iv
            o, h, lo = (float(bs_price(S[c], K, T, v, kind, veh.rate, veh.div_yield)) if np.isfinite(v)
                        else mid for c in ("open", "high", "low"))
            if kind == "put":
                h, lo = lo, h
        out["open"][j], out["high"][j], out["low"][j] = o, max(h, o, mid), min(lo, o, mid)
    out["gaps"] = gaps
    return out


# ------------------------------------------------------------------ the run
class _Skip(Exception):
    """A signal that cannot be traded; the message is the reason."""


def _normalise_signals(signals: pd.DataFrame) -> pd.DataFrame:
    s = signals.copy()
    if "date" not in s.columns and "signal_date" in s.columns:
        s = s.rename(columns={"signal_date": "date"})
    ev._need(s, ("ticker", "date"), "signals")
    s["ticker"] = s["ticker"].astype(str)
    s["date"] = ev._dates(s["date"])
    return s.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def _rules_for(row: dict, base: ExitRules) -> ExitRules:
    over = {}
    for k in ("horizon", "target", "stop", "trail", "trail_activate"):
        v = row.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)) and v is not pd.NA:
            over[k] = int(v) if k == "horizon" else float(v)
    return dataclasses.replace(base, **over) if over else base


def _adv(volume: np.ndarray, price: np.ndarray, e: int, window: int) -> float:
    """Mean dollar volume over the ``window`` sessions ending at e."""
    lo = max(0, e - window + 1)
    x = volume[lo:e + 1] * price[lo:e + 1]
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def _option_adv(quotes, tk: str, kind: str, expiry, K: float, d, window: int) -> float:
    if quotes is None or "volume" not in quotes.columns:
        return float("nan")
    q = quotes[(quotes["ticker"] == tk) & (quotes["kind"] == kind) & (quotes["expiry"] == expiry)
               & (np.abs(quotes["strike"] - K) < 1e-9) & (quotes["date"] <= d)].sort_values("date").tail(window)
    x = (q["volume"] * (q["bid"] + q["ask"]) / 2 * 100).to_numpy(float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def _leg_stock_fund(ctx: dict, tk: str, d, u: pd.DataFrame, eu: int, r_: ExitRules):
    veh, costs = ctx["vehicle"], ctx["costs"]
    src, sym, V, hs_frac = "actual", tk, u, costs.stock
    if veh.kind == "letf":
        hs_frac = costs.fund
        ft = (veh.fund_map or {}).get(tk)
        F = None
        if veh.fund_source != "synthetic" and ft is not None and ft in ctx["known"]:
            F = ctx["under"](ft)
            if d not in F.index:
                F = None
        if veh.fund_source == "actual" and F is None:
            raise _Skip("no actual fund series on the signal date")
        if F is not None:
            V, sym = F, ft
        else:
            V, src, sym = (ctx["synthetic"](tk, eu, eu + r_.horizon + 1), "synthetic",
                           f"{tk} {veh.leverage:+g}x synthetic")
    e = int(V.index.get_loc(d))
    O, H, Lo, C = (V[c].to_numpy(float) for c in ("open", "high", "low", "close"))
    hs = hs_frac * C
    entry_px = float(C[e] + hs[e])
    res = simulate_exit(O, H, Lo, C, hs, e, entry_px, r_)
    if res is None:
        raise _Skip("no session after the signal")
    info = {"vehicle_symbol": sym, "vehicle_source": src, "entry_price": entry_px,
            "adv_usd": _adv(V["volume"].to_numpy(float), V["raw_close"].to_numpy(float), e, ctx["adv_window"])}
    return info, res, C, V.index, e


def _leg_option(ctx: dict, tk: str, d, u: pd.DataFrame, eu: int, r_: ExitRules):
    veh, costs, quotes = ctx["vehicle"], ctx["costs"], ctx["quotes"]
    kind = veh.kind
    okind = "call" if kind in ("call", "covered_call") else "put"
    S0 = float(u["close"].iloc[eu])
    e = eu
    if quotes is not None:
        ch = _quote_contract(quotes, tk, d, okind, S0, veh, veh.rate)
        if ch is None:
            raise _Skip("no quotes on the signal date")
        (K, expiry), src, ivs = ch, "quotes", None
    else:
        ivs = ctx["iv_for"](tk, u.index)
        vol0 = float(ivs.iloc[e])
        if not (np.isfinite(vol0) and vol0 > 0):
            raise _Skip("no IV on the signal date")
        expiry = expiry_for(d, veh.dte)
        T0 = (expiry - d).days / YEAR_DAYS
        if veh.delta is not None:
            K = strike_for_delta(S0, T0, vol0, okind, veh.delta, veh.rate, veh.div_yield)
        else:
            K = S0 * veh.moneyness
        step = veh.strike_step or strike_step_for(S0)
        K, src = max(round(K / step) * step, step), "bs"
    xi = _expiry_index(u.index, expiry)
    last = min(e + r_.horizon, len(u) - 1) if xi is None else min(e + r_.horizon, xi, len(u) - 1)
    if last <= e:
        raise _Skip("option expires on or before the signal session" if xi is not None and xi <= e
                    else "no session after the signal")
    if src == "quotes":
        p = _quote_option_path(quotes, u, tk, e, last, K, expiry, okind, veh, costs)
        hs, gaps = p["hs"], p["gaps"]
    else:
        p = _bs_option_path(u, e, last, K, expiry, okind, ivs, veh)
        hs, gaps = np.maximum(costs.option * p["close"], costs.option_min), 0
    Su = {c: u[c].to_numpy(float)[e:last + 1] for c in ("open", "high", "low", "close")}
    exp_local = xi - e if xi is not None and xi <= last else None
    tag = f"{tk} {expiry:%Y-%m-%d} {K:g}{'C' if okind == 'call' else 'P'}"
    if kind in ("call", "put"):
        sgn = 1.0 if okind == "call" else -1.0
        entry_px = float(p["close"][0] + hs[0])
        res = simulate_exit(p["open"], p["high"], p["low"], p["close"], hs, 0, entry_px, r_, expiry_i=exp_local,
                            expiry_px=lambda t: max(max(sgn * (Su["close"][t] - K), 0.0) - hs[t], 0.0))
        path, sym = p["close"], tag
        adv = _option_adv(quotes, tk, okind, expiry, K, d, ctx["adv_window"])
    else:
        hs_s = costs.stock * Su["close"]
        if kind == "covered_call":
            capital = float(Su["close"][0] + hs_s[0] - (p["close"][0] - hs[0]))
            V = Su["close"] - p["close"]
            Vlo, Vhi = Su["low"] - p["low"], Su["high"] - p["high"]
            proceeds = (Su["close"] - hs_s) - (p["close"] + hs)

            def exp_proc(t):
                s = Su["close"][t]
                return K if s >= K else s - hs_s[t]
            sym = f"{tk} + short {tag}"
            adv = _adv(u["volume"].to_numpy(float), u["raw_close"].to_numpy(float), e, ctx["adv_window"])
        else:  # cash-secured put: capital is the cash securing the strike
            prem = float(p["close"][0] - hs[0])
            capital = float(K)
            V = K + prem - p["close"]
            Vlo, Vhi = K + prem - p["high"], K + prem - p["low"]
            proceeds = K + prem - (p["close"] + hs)

            def exp_proc(t):
                s = Su["close"][t]
                return prem + s - hs_s[t] if s < K else K + prem
            sym = f"short {tag} (cash-secured)"
            adv = _option_adv(quotes, tk, okind, expiry, K, d, ctx["adv_window"])
        if not capital > 0:
            raise _Skip("non-positive capital at entry")
        entry_px = capital
        res = _simulate_value(V, Vlo, Vhi, proceeds, 0, capital, r_,
                              exp_local if exp_local is not None else 10 ** 9, exp_proc)
        if res is not None and kind == "csp" and veh.collateral_rate:
            held = (u.index[e + res["exit_i"]] - d).days
            res["exit_px"] += K * veh.collateral_rate * held / YEAR_DAYS
        path = V
    if res is None:
        raise _Skip("no session after the signal")
    iv_entry = implied_vol(float(p["close"][0]), S0, K, (expiry - d).days / YEAR_DAYS, okind, veh.rate,
                           veh.div_yield)
    info = {"vehicle_symbol": sym, "vehicle_source": src, "entry_price": entry_px, "adv_usd": adv,
            "strike": float(K), "expiry": expiry, "iv_entry": iv_entry, "option_entry_mid": float(p["close"][0]),
            "quote_gaps": int(gaps)}
    return info, res, path, u.index[e:last + 1], 0


def run_backtest(prices: pd.DataFrame, signals: pd.DataFrame, vehicle: Vehicle | None = None,
                 rules: ExitRules | None = None, costs: Costs | None = None, *, strategy: str = "strategy",
                 iv=None, quotes: pd.DataFrame | None = None, funds: pd.DataFrame | None = None,
                 market: pd.DataFrame | None = None, allow_overlap: bool = False, adv_window: int = 20,
                 synthetic_base: float = 100.0) -> BacktestResult:
    """Backtest one strategy (one vehicle and one rule set) over signals.

    signals: ticker, date (the signal session; entry at its close), optional
    per-signal overrides horizon / target / stop / trail / trail_activate, and
    any other columns, which are carried into the trade records.
    funds: long-format fund series (or include them in ``prices``); map
    underlyings to funds with Vehicle.fund_map. quotes: option quotes (date,
    ticker, expiry, strike, kind, bid, ask; optional open / high / low /
    volume); iv: decimal IV (scalar, Series, wide frame by ticker, or long
    frame date / ticker / iv) for BS pricing. market: SPY / QQQ / SMH / ^VIX /
    ^VIX3M for regime tags at entry. allow_overlap=False skips a signal while
    the same underlying is held (signal date <= the open trade's exit date).
    synthetic_base: the close of a synthetic fund at the entry session (each
    synthetic trade starts a fresh fund there, so its entry / exit prices are
    on that scale, not a level of the real fund)."""
    vehicle = vehicle or Vehicle()
    rules = rules or ExitRules()
    costs = costs or Costs()
    if vehicle.kind in ("call", "put", "covered_call", "csp") and iv is None and quotes is None:
        raise ValueError("option vehicles need iv= (BS pricing) or quotes= (a quote table)")
    sig = _normalise_signals(signals)
    allp = prices if funds is None else pd.concat([prices, funds], ignore_index=True)
    allp = allp.assign(ticker=allp["ticker"].astype(str))
    master = pd.DatetimeIndex(sorted(set(ev._dates(allp["date"]))))
    tags = ev.regime_tags(market) if market is not None else None
    if quotes is not None:
        quotes = quotes.copy()
        ev._need(quotes, ("date", "ticker", "expiry", "strike", "kind", "bid", "ask"), "quotes")
        quotes["date"] = ev._dates(quotes["date"])
        quotes["expiry"] = ev._dates(quotes["expiry"])
        quotes["ticker"] = quotes["ticker"].astype(str)
        quotes["kind"] = quotes["kind"].astype(str).str.lower().map(
            {"c": "call", "call": "call", "p": "put", "put": "put"})
        for c in ("strike", "bid", "ask", "open", "high", "low", "volume"):
            if c in quotes.columns:
                quotes[c] = pd.to_numeric(quotes[c], errors="coerce")
    known = set(allp["ticker"].unique())
    ucache: dict = {}
    icache: dict = {}

    def under(t):
        if t not in ucache:
            ucache[t] = ohlc(allp, t)
        return ucache[t]

    def synthetic(t, start=0, stop=None):
        # A fresh fund from the entry session on (review R-M2): built from the first session of the
        # history, one wipeout day (L r <= -1) or a decay to the price floor years earlier left the
        # NAV at its floor and every later trade on that name at a return of 0.
        return synthetic_fund_ohlc(under(t).iloc[start:stop], vehicle.leverage, vehicle.annual_cost,
                                   vehicle.cash_rate, synthetic_base)

    def iv_for(t, index):
        if t not in icache:
            try:
                icache[t] = _iv_series(iv, t, index)
            except KeyError as exc:
                raise _Skip(f"no IV for {t}") from exc
        return icache[t]

    ctx = {"vehicle": vehicle, "costs": costs, "quotes": quotes, "known": known, "under": under,
           "synthetic": synthetic, "iv_for": iv_for, "adv_window": adv_window}
    leg = _leg_stock_fund if vehicle.kind in ("stock", "letf") else _leg_option
    trades, daily, skipped, tids = [], [], [], []
    open_until: dict = {}
    extra = [c for c in sig.columns if c not in ("ticker", "date", "horizon", "target", "stop", "trail",
                                                 "trail_activate")]
    for row in sig.to_dict("records"):
        tk, d = row["ticker"], row["date"]
        try:
            if tk not in known:
                raise _Skip("no prices for ticker")
            if not allow_overlap and tk in open_until and d <= open_until[tk]:
                raise _Skip("position already open")
            r_ = _rules_for(row, rules)
            u = under(tk)
            if d not in u.index:
                raise _Skip("signal date is not a session of the underlying")
            eu = int(u.index.get_loc(d))
            info, res, path, pdates, e = leg(ctx, tk, d, u, eu, r_)
        except _Skip as s:
            skipped.append({"ticker": tk, "date": d, "reason": str(s)})
            continue
        xi_ = res["exit_i"]
        exit_date = pdates[xi_]
        ret = res["exit_px"] / info["entry_price"] - 1.0
        rec = {"strategy": strategy, "ticker": tk, "vehicle": vehicle.kind, "signal_date": d, "entry_date": d,
               **info, "exit_date": exit_date, "exit_price": float(res["exit_px"]), "ret": float(ret),
               "log_ret": math.log1p(ret) if ret > -1 else -math.inf, "exit_reason": res["reason"],
               "holding_days": int(xi_ - e), "mae": float(res["mae"]), "mfe": float(res["mfe"]),
               "open_at_end": bool(res["open"]), "underlying_entry": float(u["close"].iloc[eu]),
               "underlying_exit": float(u["close"].get(exit_date, np.nan))}
        for c in extra:
            if c not in rec:
                rec[c] = row.get(c)
        tid = f"{strategy}:{len(trades):05d}"
        trades.append(rec)
        tids.append(tid)
        prev = info["entry_price"]
        for t in range(e + 1, xi_ + 1):
            val = float(res["exit_px"]) if t == xi_ else float(path[t])
            daily.append({"trade_id": tid, "date": pdates[t], "ret": val / prev - 1.0 if prev > 0 else 0.0})
            prev = val
        open_until[tk] = exit_date
    T = pd.DataFrame(trades, index=pd.Index(tids, name="trade_id"))
    D = pd.DataFrame(daily, columns=["trade_id", "date", "ret"])
    D["strategy"] = strategy
    if not T.empty:
        T["period"] = ev.period_of(T["entry_date"])
        T["entry_sess"] = master.searchsorted(pd.DatetimeIndex(T["entry_date"]))
        T["exit_sess"] = master.searchsorted(pd.DatetimeIndex(T["exit_date"]))
        if tags is not None:
            at = ev.tags_at(tags, T["entry_date"])
            for c in ("regime", "vix_band", "vix", "inverted", "selloff_day", "broad_selloff", "sector_selloff"):
                T[c] = at[c].to_numpy()
        else:
            T["regime"] = None
    cfg = {"strategy": strategy, "vehicle": dataclasses.asdict(vehicle), "rules": dataclasses.asdict(rules),
           "costs": dataclasses.asdict(costs), "letf_nav": LETF_NAV_SOURCE, "allow_overlap": allow_overlap}
    return BacktestResult(trades=T, daily=D, skipped=pd.DataFrame(skipped, columns=["ticker", "date", "reason"]),
                          calendar=master, config=cfg)


# ------------------------------------------------------------------ summary
def strategy_daily(daily: pd.DataFrame, calendar: pd.DatetimeIndex | None = None, trade_ids=None, *,
                   with_counts: bool = False):
    """Equal-weight mean daily return of the open trades; 0 (cash) on sessions
    between the first and the last trade day with nothing open. with_counts
    returns a frame with ``ret`` and ``n_open`` instead of the Series."""
    D = daily if trade_ids is None else daily[daily["trade_id"].isin(list(trade_ids))]
    if D.empty:
        return pd.DataFrame(columns=["ret", "n_open"]) if with_counts else pd.Series(dtype=float)
    g = D.groupby("date")
    f = pd.DataFrame({"ret": g["ret"].mean(), "n_open": g["trade_id"].nunique()}).sort_index()
    if calendar is not None:
        span = calendar[(calendar >= f.index.min()) & (calendar <= f.index.max())]
        f = f.reindex(span).fillna({"ret": 0.0, "n_open": 0})
        f["n_open"] = f["n_open"].astype(int)
    return f if with_counts else f["ret"]


def kelly(x) -> dict:
    """Kelly fractions from per-episode returns, with estimation error.

    point = mu / s^2; se_point = se(mu) / s^2 (mean uncertainty only);
    bayes = mu / (s^2 + se^2) (predictive variance); lcb = (mu - se) / s^2;
    empirical = argmax mean log(1 + f x) over f in [0, min(1, 0.999 / max
    loss)] (no margin: f <= 1); growth_at_empirical / _half / _quarter = mean
    log(1 + f x) at that fraction, half of it and a quarter of it. Negative
    values mean 'do not take the trade' in a long-only account."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    nan = float("nan")
    if n < 2:
        return {"n": n, "mu": nan, "sd": nan, "se": nan, "point": nan, "se_point": nan, "bayes": nan, "lcb": nan,
                "empirical": nan, "growth_at_empirical": nan, "growth_at_half": nan, "growth_at_quarter": nan}
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    var, se = sd * sd, sd / math.sqrt(n)
    if var <= 0:
        f0 = 1.0 if mu > 0 else 0.0
        return {"n": n, "mu": mu, "sd": sd, "se": se, "point": nan, "se_point": nan, "bayes": nan, "lcb": nan,
                "empirical": f0, **{k_: float(np.mean(np.log1p(f0 * m * x))) for k_, m in
                                    (("growth_at_empirical", 1.0), ("growth_at_half", 0.5),
                                     ("growth_at_quarter", 0.25))}}
    hi = min(1.0, 0.999 / -x.min()) if x.min() < 0 else 1.0
    if mu <= 0:
        f_emp = 0.0
    else:
        r = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * x)), bounds=(0.0, hi), method="bounded",
                                     options={"xatol": 1e-6})
        f_emp = float(r.x)
    return {"n": n, "mu": mu, "sd": sd, "se": se, "point": mu / var, "se_point": se / var,
            "bayes": mu / (var + se * se), "lcb": (mu - se) / var, "empirical": f_emp,
            "growth_at_empirical": float(np.mean(np.log1p(f_emp * x))),
            "growth_at_half": float(np.mean(np.log1p(0.5 * f_emp * x))),
            "growth_at_quarter": float(np.mean(np.log1p(0.25 * f_emp * x)))}


def _episode_returns(T: pd.DataFrame, k: int, episode_rule: str) -> np.ndarray:
    """Equal-weighted episode means of trade returns (see ``summarize``)."""
    x = T["ret"].to_numpy(float)
    if len(x) == 0:
        return x
    es = T["entry_sess"].to_numpy()
    grp = ev.merge_intervals(es, es if episode_rule == "day0" else T["exit_sess"].to_numpy(), k)
    return pd.Series(x).groupby(grp).mean().to_numpy(float)


def _lo_se(sr: float, n: int) -> float:
    """Lo (2002) iid standard error of a Sharpe ratio: sqrt((1 + SR^2 / 2) / n)."""
    return float(math.sqrt((1.0 + sr * sr / 2.0) / n)) if n > 1 and np.isfinite(sr) else float("nan")


def _stats(T: pd.DataFrame, daily: pd.DataFrame | None, calendar, size_usd: float, k: int,
           fund_assets: float | None, n_trials, sr_trials, episode_rule: str = "window") -> dict:
    x = T["ret"].to_numpy(float)
    n = len(x)
    out = {"n_trades": n, "n_open": int(T["open_at_end"].sum()) if "open_at_end" in T else 0}
    nan = float("nan")
    if n == 0:
        return out
    ep = _episode_returns(T, k, episode_rule)
    ne = len(ep)
    ep_sd = float(ep.std(ddof=1)) if ne > 1 else nan
    ep_se = ep_sd / math.sqrt(ne) if ne > 1 else nan
    ep_t = float(ep.mean() / ep_se) if ne > 1 and ep_se > 0 else nan
    sd = float(x.std(ddof=1)) if n > 1 else nan
    out.update(n_episodes=ne, mean=float(x.mean()), median=float(np.median(x)), sd=sd,
               pct_losers=float((x < 0).mean()), worst=float(x.min()), best=float(x.max()),
               mean_log=float(np.mean(np.log1p(np.maximum(x, -1 + 1e-12)))),
               ep_mean=float(ep.mean()), ep_se=ep_se, ep_t=ep_t,
               ep_p=float(2 * stats.t.sf(abs(ep_t), ne - 1)) if np.isfinite(ep_t) else nan,
               sharpe_trade=float(x.mean() / sd) if n > 1 and sd > 0 else nan,
               sharpe_trade_se=_lo_se(float(x.mean() / sd), n) if n > 1 and sd > 0 else nan,
               mean_hold=float(T["holding_days"].mean()), worst_mae=float(T["mae"].min()),
               total_usd=float(size_usd * x.sum()), size_usd=float(size_usd))
    for r in ("target", "target_gap", "stop", "trail", "time", "expiry", "end_of_data"):
        out[f"pct_{r}"] = float((T["exit_reason"] == r).mean())
    if daily is not None and len(daily):
        f = strategy_daily(daily, calendar, T.index, with_counts=True)
        s = f["ret"]
        sds = float(s.std(ddof=1)) if len(s) > 1 else nan
        sr_d = float(s.mean() / sds) if len(s) > 1 and sds > 0 else nan
        out.update(n_days=len(s), pct_days_invested=float((f["n_open"] > 0).mean()) if len(s) else nan,
                   sharpe_ann=math.sqrt(TRADING_DAYS) * sr_d,
                   sharpe_ann_se=math.sqrt(TRADING_DAYS) * _lo_se(sr_d, len(s)))
        if n_trials is not None and sr_trials is not None and len(s) > 2:
            _, multitest = ev.repo_modules()
            dsr = multitest.deflated_sharpe(s.to_numpy(float), np.asarray(sr_trials, float), float(n_trials))
            out.update(dsr=dsr["dsr"], psr_vs_0=dsr["psr_vs_0"])
    kl = kelly(ep)
    out.update({f"kelly_{k_}": v for k_, v in kl.items() if k_ not in ("n", "mu", "sd", "se")})
    adv = T["adv_usd"].to_numpy(float) if "adv_usd" in T else np.full(n, nan)
    cap = size_usd / adv
    cap = cap[np.isfinite(cap)]
    out.update(cap_adv_median=float(np.median(cap)) if len(cap) else nan,
               cap_adv_max=float(cap.max()) if len(cap) else nan,
               cap_fund_assets=float(size_usd / fund_assets) if fund_assets else nan)
    return out


def split_difference(trades: pd.DataFrame, col: str = "regime", a: str = "calm", b: str = "volatile", *,
                     k: int = 5, episode_rule: str = "window") -> pd.DataFrame:
    """Per strategy: episode-level mean return when ``col == a`` minus when
    ``col == b`` (episodes formed within each subset, as in ``summarize``),
    with a Welch t-statistic, its Welch-Satterthwaite degrees of freedom and a
    two-sided p-value. Default: calm minus volatile entries."""
    if episode_rule not in ev.EPISODE_RULES:
        raise ValueError(f"episode_rule must be one of {ev.EPISODE_RULES}")
    rows = []
    if trades is None or trades.empty or col not in trades.columns:
        return pd.DataFrame(rows)
    nan = float("nan")
    for strat, T in trades.groupby("strategy", sort=True):
        lab = T[col].astype(object)
        r = {"strategy": strat, "split": col, "a": a, "b": b}
        for tag, v in (("a", a), ("b", b)):
            ep = _episode_returns(T[(lab == v).to_numpy()], k, episode_rule)
            r[f"n_episodes_{tag}"] = len(ep)
            r[f"mean_{tag}"] = float(ep.mean()) if len(ep) else nan
            r[f"var_{tag}"] = float(ep.var(ddof=1)) if len(ep) > 1 else nan
        na, nb = r["n_episodes_a"], r["n_episodes_b"]
        r["diff"] = r["mean_a"] - r["mean_b"]
        if na > 1 and nb > 1:
            va, vb = r["var_a"] / na, r["var_b"] / nb
            se = math.sqrt(va + vb)
            r["se"] = se
            r["t"] = r["diff"] / se if se > 0 else nan
            den = (va * va / (na - 1) + vb * vb / (nb - 1))
            r["df"] = (va + vb) ** 2 / den if den > 0 else nan
            r["p"] = float(2 * stats.t.sf(abs(r["t"]), r["df"])) if np.isfinite(r["t"]) and np.isfinite(r["df"]) \
                else nan
        else:
            r.update(se=nan, t=nan, df=nan, p=nan)
        r["same_sign"] = bool(np.sign(r["mean_a"]) == np.sign(r["mean_b"])) if na and nb else False
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame, daily: pd.DataFrame | None = None, *, size_usd: float = 10_000.0, k: int = 5,
              calendar: pd.DatetimeIndex | None = None, fund_assets: float | None = None,
              splits=("regime", "period"), n_trials: float | None = None, sr_trials=None,
              episode_rule: str = "window") -> pd.DataFrame:
    """Per-strategy statistics, overall and split by regime at entry and period.

    size_usd: the stated position size per trade for 'total $' and capacity
    (a research input, not an account size). Episodes (equal weight):
    episode_rule 'window' merges trades whose holding intervals overlap or
    whose entries are within k sessions; 'day0' merges entries within k
    sessions only (the pre-registered rule).
    n_trials / sr_trials: optional deflated Sharpe ratio (repo
    multitest.deflated_sharpe) of the daily strategy series. sr_trials must be
    the trials' DAILY (per-session) Sharpe ratios, i.e. sharpe_ann / sqrt(252),
    not the annualized column; annualized values inflate the null maximum
    sqrt(252)-fold and push the DSR to 0."""
    if episode_rule not in ev.EPISODE_RULES:
        raise ValueError(f"episode_rule must be one of {ev.EPISODE_RULES}")
    rows = []
    if trades is None or trades.empty:
        return pd.DataFrame(rows)
    for strat, T in trades.groupby("strategy", sort=True):
        Dd = daily[daily["strategy"] == strat] if daily is not None and "strategy" in daily else daily
        rows.append({"strategy": strat, "split": "all", "value": "all",
                     **_stats(T, Dd, calendar, size_usd, k, fund_assets, n_trials, sr_trials, episode_rule)})
        for col in splits:
            if col not in T.columns:
                continue
            for val, Tv in T.groupby(T[col].astype(object).where(T[col].notna(), "unknown"), sort=True):
                rows.append({"strategy": strat, "split": col, "value": str(val),
                             **_stats(Tv, Dd, calendar, size_usd, k, fund_assets, None, None, episode_rule)})
    return pd.DataFrame(rows)
