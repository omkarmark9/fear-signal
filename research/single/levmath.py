"""Leverage, barrier, option and sizing math for one stock, its daily-reset leveraged funds and its options.

Research only: nothing here places, routes or previews an order. Functions take numpy arrays and are
vectorized over paths (leading axes) and sessions (last axis) unless stated otherwise.

Sections
  1. Daily-reset fund NAV, intraday fund values, implied cost and effective leverage from returns.
  2. Exact log-NAV decomposition (power claim + short realized variance + higher orders + carry), its
     continuous-time limit, and the variance-drag table.
  3. GBM closed forms of a vehicle's return over T; growth-optimal leverage, with estimation error.
  4. Barriers: closed forms (infinite and finite horizon), the daily-close stop correction, and exit
     statistics of any vehicle on simulated daily OHLC paths under the traded rule.
  5. Options: Black-Scholes, greeks, robust implied vol; SVI smiles, risk-neutral densities with arbitrage
     checks, first passage under Q (local volatility from the smile); P-measure value paths of level-2
     positions (stock, fund, long call/put, covered call, cash-secured put).
  6. Kelly sizing on samples (optionally over parameter draws), Gaussian approximation, caps.

Conventions (whole module)
- r_t is the underlying's simple close-to-close return of session t, x_t = ln(1 + r_t) its log return.
- Rates are annual. A session is 1/252 year unless a year-fraction array is passed (calendar accrual, e.g.
  3/365 on a Monday). mu is the arithmetic drift (E[S_T/S_0] = exp(mu T)); sigma the volatility.
- Daily-reset fund with leverage L (2 = long 2x, -2 = inverse 2x), NAV at each close:
      N_t = N_{t-1} (1 + L r_t + (1 - L) rc_t - c_t),     rc_t = cash_rate tau_t,  c_t = annual_cost tau_t.
  The fund holds total-return swaps of notional L N_{t-1} and its collateral N_{t-1} in cash. A long swap pays
  financing (cash + spread) on L N; a short swap receives cash minus the spread and the stock-borrow fee; the
  collateral earns cash. Net per session: L r + (1 - L) rc - |L| spread - expense, so
      annual_cost = expense ratio + |L| swap spread (+ |L| borrow fee if L < 0)      [letf_annual_cost].
  NAV is floored at zero (a session loss of 100% terminates the fund). Within a session the swap notional is
  fixed from the last reset, so the fund is worth N_{t-1} (1 + L (S / S_{t-1} - 1)) at an intraday price S.
  The fund's market price can deviate from NAV (premium or discount, spread): model that as trading cost.
- Exit rule as traded: a GTC limit sell at the target, monitored on the session HIGH of the vehicle (filled
  at the target, or at the OPEN if the open gaps above it); a stop monitored on the session CLOSE (exits at
  that close, so a gap through the stop is realized); otherwise a time exit at the last close. A target
  reached in a session wins over a stop at that session's close.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import integrate, optimize
from scipy.special import ndtr, ndtri

TRADING_DAYS = 252.0
SQRT2PI = math.sqrt(2.0 * math.pi)
BGK_BETA = 0.5825971579390106          # -zeta(1/2) / sqrt(2 pi): Broadie-Glasserman-Kou continuity correction

__all__ = [
    "TRADING_DAYS", "letf_annual_cost", "letf_gross", "letf_nav", "letf_from_closes", "letf_intraday",
    "letf_underlying_level", "CostFit", "implied_cost", "log_nav_decomposition", "log_nav_continuous",
    "variance_drag", "expected_daily_drag", "drag_table", "fund_gbm", "gbm_return_stats", "daily_reset_stats",
    "growth_rate", "growth_optimal_leverage", "growth_optimal_exposure", "growth_optimal_exposure_h",
    "p_up_first", "exit_time_mean", "p_exit_by", "barrier_probs_gbm", "Vehicle", "StockVehicle",
    "FundVehicle", "OptionVehicle", "ExitResult", "run_exits", "exit_stats", "compare_exits", "EXIT_RULES",
    "bs_price", "bs_greeks", "black_undiscounted", "implied_vol", "SVI", "fit_svi", "RND", "rnd_from_smile",
    "rnd_svi", "q_prob_above", "q_touch_gbm", "q_touch_2digital", "local_var_svi", "simulate_q_lv",
    "Leg", "check_level2", "position_values", "position_stats", "max_drawdown", "KellyResult", "kelly",
    "kelly_gaussian", "uncertainty_draws",
]


# =====================================================================================================
# 1. Daily-reset fund NAV
# =====================================================================================================

def letf_annual_cost(L: float, expense_ratio: float, swap_spread: float = 0.0, borrow_fee: float = 0.0) -> float:
    """All-in annual cost of a daily-reset fund as a fraction of NAV: expense ratio + |L| x swap spread, plus
    |L| x stock-borrow fee for an inverse fund (the short swap's dealer passes the borrow cost on)."""
    L = float(L)
    c = float(expense_ratio) + abs(L) * float(swap_spread)
    if L < 0:
        c += abs(L) * float(borrow_fee)
    return c


def _tau(year_frac, r: np.ndarray):
    if year_frac is None:
        return 1.0 / TRADING_DAYS
    yf = np.asarray(year_frac, float)
    if yf.ndim and yf.shape[-1] != r.shape[-1]:
        raise ValueError("year_frac must have one entry per session (last axis of r)")
    return yf


def letf_gross(r, L: float, annual_cost: float, cash_rate: float = 0.0, *, year_frac=None) -> np.ndarray:
    """Per-session gross NAV relative 1 + L r + (1 - L) rc - c (before the zero floor)."""
    r = np.asarray(r, float)
    tau = _tau(year_frac, r)
    return 1.0 + L * r + ((1.0 - L) * cash_rate - annual_cost) * tau


def letf_nav(r: np.ndarray, L: float, annual_cost: float, cash_rate: float = 0.0, *, year_frac=None) -> np.ndarray:
    """Exact daily-reset NAV path relative to N_0 = 1, same shape as r ([days] or [paths, days]):
    N_t = N_{t-1} max(1 + L r_t + (1 - L) rc_t - c_t, 0) with rc_t = cash_rate tau_t, c_t = annual_cost tau_t,
    tau_t = 1/252 (or year_frac[t]). annual_cost is all-in (letf_annual_cost)."""
    g = np.maximum(letf_gross(r, L, annual_cost, cash_rate, year_frac=year_frac), 0.0)
    return np.cumprod(g, axis=-1)


def letf_from_closes(close, L: float, annual_cost: float, cash_rate: float = 0.0, *, s0=None, year_frac=None):
    """NAV path (relative to 1 at entry) from underlying closes [..., H]; s0 is the entry close (default:
    the first close, which then has return 0)."""
    close = np.asarray(close, float)
    first = close[..., :1] if s0 is None else np.broadcast_to(np.asarray(s0, float), close.shape[:-1] + (1,))
    prev = np.concatenate([first, close[..., :-1]], axis=-1)
    return letf_nav(close / prev - 1.0, L, annual_cost, cash_rate, year_frac=year_frac)


def letf_intraday(nav_prev, s_prev, s, L: float):
    """Fund value at an intraday underlying price s, given the last reset (nav_prev at underlying s_prev)."""
    return np.asarray(nav_prev, float) * np.maximum(1.0 + L * (np.asarray(s, float) / s_prev - 1.0), 0.0)


def letf_underlying_level(nav_prev, s_prev, nav_level, L: float):
    """Underlying price at which the fund is worth nav_level within the session that started from (nav_prev,
    s_prev): s_prev (1 + (nav_level / nav_prev - 1) / L). A fixed fund target maps to a different underlying
    move every session, through the NAV path: that is the exact mapping of fund exits to the stock."""
    return np.asarray(s_prev, float) * (1.0 + (np.asarray(nav_level, float) / nav_prev - 1.0) / L)


@dataclass
class CostFit:
    """Regression of fund on underlying excess returns (see implied_cost)."""
    L_eff: float            # sum of the same-session and lag (and lead) slopes
    L_eff_se: float
    annual_cost: float      # -intercept x sessions a year
    annual_cost_se: float
    coef: dict              # term -> estimate ('const', 'lag0', 'lag1', ..., 'lead1', ...)
    se: dict
    r2: float
    resid_sd: float         # per session (tracking noise)
    n: int
    hac_lags: int


def _ols_hac(y: np.ndarray, X: np.ndarray, hac_lags: int):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, hac_lags + 1):
        w = 1.0 - l / (hac_lags + 1.0)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv * n / max(n - k, 1)
    return beta, V, e


def implied_cost(fund_ret, under_ret, *, cash_rate: float = 0.0, lags: int = 1, leads: int = 0,
                 fix_L: float | None = None, hac_lags: int | None = None,
                 days_per_year: float = TRADING_DAYS, year_frac=None) -> CostFit:
    """Back out the effective leverage and all-in annual cost of a daily-reset fund from its returns.

    Model (exact under the NAV recursion): R^f_t - rc_t = -c_t + L (r_t - rc_t). Stale or asynchronous closes
    (the fund's last trade before the underlying's close, premium/discount noise) spread the response over
    adjacent sessions, so the regression adds Dimson terms:
        R^f_t - rc_t = a + sum_{j=-leads..lags} b_j (r_{t-j} - rc_{t-j}) + e_t,
    L_eff = sum_j b_j, annual cost = -a x days_per_year. Standard errors are Newey-West (Bartlett, default
    lag floor(4 (n/100)^(2/9))). With fix_L, the slope is fixed and only the intercept is estimated (the most
    precise cost estimate when the fund returns are NAV returns, which carry no staleness).
    Inputs: aligned arrays, or pandas Series (aligned on their index). Market-price returns of a small fund
    have tracking noise of tens of bp a session: a year of data then pins the cost only to a few % a year."""
    if isinstance(fund_ret, pd.Series) and isinstance(under_ret, pd.Series):
        df = pd.concat([fund_ret.rename("f"), under_ret.rename("u")], axis=1, join="inner")
        f, u = df["f"].to_numpy(float), df["u"].to_numpy(float)
    else:
        f, u = np.asarray(fund_ret, float), np.asarray(under_ret, float)
    if f.shape != u.shape or f.ndim != 1:
        raise ValueError("fund_ret and under_ret must be 1-D and aligned")
    n0 = len(f)
    tau = np.full(n0, 1.0 / days_per_year) if year_frac is None else np.asarray(year_frac, float)
    rc = cash_rate * tau
    y = f - rc
    x = u - rc
    if fix_L is not None:
        yy = y - fix_L * x
        ok = np.isfinite(yy)
        yy = yy[ok]
        n = len(yy)
        hl = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))) if hac_lags is None else int(hac_lags)
        beta, V, e = _ols_hac(yy, np.ones((n, 1)), hl)
        a, a_se = float(beta[0]), float(math.sqrt(V[0, 0]))
        scale = 1.0 / float(np.mean(tau[ok]))
        return CostFit(float(fix_L), 0.0, -a * scale, a_se * scale, {"const": a}, {"const": a_se},
                       float("nan"), float(np.std(e, ddof=1)), n, hl)
    cols, names = [np.ones(n0)], ["const"]
    for j in range(-leads, lags + 1):
        sh = np.full(n0, np.nan)
        if j >= 0:
            sh[j:] = x[:n0 - j] if j else x
        else:
            sh[:j] = x[-j:]
        cols.append(sh)
        names.append(f"lag{j}" if j >= 0 else f"lead{-j}")
    X = np.column_stack(cols)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, yy = X[ok], y[ok]
    n = len(yy)
    hl = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))) if hac_lags is None else int(hac_lags)
    beta, V, e = _ols_hac(yy, X, hl)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    ones = np.r_[0.0, np.ones(len(beta) - 1)]
    L_eff = float(ones @ beta)
    L_se = float(math.sqrt(max(ones @ V @ ones, 0.0)))
    scale = 1.0 / float(np.mean(tau[ok]))
    r2 = 1.0 - float(np.sum(e ** 2) / np.sum((yy - yy.mean()) ** 2))
    return CostFit(L_eff, L_se, -float(beta[0]) * scale, float(se[0]) * scale, dict(zip(names, map(float, beta))),
                   dict(zip(names, map(float, se))), r2, float(np.std(e, ddof=len(beta))), n, hl)


# =====================================================================================================
# 2. Exact decomposition of the fund's log return
# =====================================================================================================

def log_nav_decomposition(r, L: float, annual_cost: float = 0.0, cash_rate: float = 0.0, *, year_frac=None,
                          basis: str = "log", cumulative: bool = False) -> dict:
    """Exact split of ln(N_T / N_0) for the daily-reset fund:

        ln(N_T/N_0) = power + drag2 + drag3 + rest + carry,  exactly, where
        power = L ln(S_T / S_0) = L sum x_t                        (the power claim (S_T/S_0)^L: direction)
        drag2 = -L(L-1)/2 sum q_t^2                                 (short realized variance)
        drag3 = c3 sum q_t^3                                        (third order)
        rest  = sum [ln(1 + L r_t) - L x_t] - drag2 - drag3        (order >= 4, computed exactly)
        carry = sum [ln(1 + L r_t + (1-L) rc_t - c_t) - ln(1 + L r_t)]   (cash carry and costs, exact)
    basis 'log': q = x = ln(1 + r), c3 = L(L-1)(2L-1)/6 (the expansion of ln(1 + L(e^x - 1)) - L x);
    basis 'simple': q = r, c3 = (L^3 - L)/3 (the expansion of ln(1 + L r) - L ln(1 + r)).
    So N_T/N_0 = (S_T/S_0)^L exp(-L(L-1)/2 RV) exp(drag3 + rest + carry) with RV = sum q^2. Totals over the last
    axis, or running sums with cumulative=True. Requires 1 + L r_t > 0 (a fund that is not wiped out)."""
    r = np.asarray(r, float)
    x = np.log1p(r)
    lev = np.log1p(L * r)
    tot = np.log(letf_gross(r, L, annual_cost, cash_rate, year_frac=year_frac))
    if basis == "log":
        q, c3 = x, L * (L - 1.0) * (2.0 * L - 1.0) / 6.0
    elif basis == "simple":
        q, c3 = r, (L ** 3 - L) / 3.0
    else:
        raise ValueError("basis must be 'log' or 'simple'")
    c2 = -0.5 * L * (L - 1.0)
    power = L * x
    drag2 = c2 * q * q
    drag3 = c3 * q ** 3
    rest = (lev - power) - drag2 - drag3
    carry = tot - lev
    agg = (lambda a: np.cumsum(a, axis=-1)) if cumulative else (lambda a: np.sum(a, axis=-1))
    return {"log_nav": agg(tot), "power": agg(power), "drag2": agg(drag2), "drag3": agg(drag3),
            "rest": agg(rest), "carry": agg(carry), "realized_var": agg(q * q), "c2": c2, "c3": c3}


def log_nav_continuous(log_s_ratio, integrated_var, L: float, annual_cost: float = 0.0, cash_rate: float = 0.0,
                       T: float = 0.0):
    """Continuous-time limit: ln(N_T/N_0) = L ln(S_T/S_0) - L(L-1)/2 int sigma^2 dt + ((1-L) r - c) T.
    A daily-reset L fund is the power claim (S_T/S_0)^L times exp(-L(L-1)/2 x realized variance): direction
    plus a SHORT realized-variance position with no premium received. A long option is direction plus LONG
    realized variance (gamma) paid for at implied variance (theta)."""
    return (L * np.asarray(log_s_ratio, float) - 0.5 * L * (L - 1.0) * np.asarray(integrated_var, float)
            + ((1.0 - L) * cash_rate - annual_cost) * T)


def variance_drag(L: float, sigma, sessions, days: float = TRADING_DAYS):
    """Second-order (continuous-time) log drag -L(L-1)/2 sigma^2 h/days of the fund against the power claim."""
    return -0.5 * L * (L - 1.0) * np.asarray(sigma, float) ** 2 * np.asarray(sessions, float) / days


def _daily_log_moments(fn, m: float, s: float, lo: float, hi: float):
    """E[fn(x)] and E[fn(x)^2] for x ~ N(m, s^2) restricted to (lo, hi) (quad), plus the mass outside."""
    dens = lambda x: math.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQRT2PI)
    a, b = max(lo, m - 14 * s), min(hi, m + 14 * s)
    e1 = integrate.quad(lambda x: fn(x) * dens(x), a, b, limit=400, epsabs=1e-14, epsrel=1e-11)[0]
    e2 = integrate.quad(lambda x: fn(x) ** 2 * dens(x), a, b, limit=400, epsabs=1e-14, epsrel=1e-11)[0]
    out = 0.0
    if np.isfinite(lo):
        out += float(ndtr((lo - m) / s))
    if np.isfinite(hi):
        out += float(ndtr(-(hi - m) / s))
    return e1, e2, out


def _lev_log_domain(L: float):
    """Interval of log returns x on which 1 + L (e^x - 1) > 0."""
    if L > 1:
        return math.log(1.0 - 1.0 / L), math.inf
    if L < 0:
        return -math.inf, math.log(1.0 - 1.0 / L)
    return -math.inf, math.inf


def expected_daily_drag(L: float, sigma: float, days: float = TRADING_DAYS, mu: float = 0.0):
    """Exact expected per-session drag E[ln(1 + L(e^x - 1)) - L x] for a lognormal session return with
    E[e^x] = exp(mu/days), sd(x) = sigma/sqrt(days) (all orders), and the per-session probability that the
    fund is wiped out (1 + L r <= 0; that mass is excluded from the expectation)."""
    s = sigma / math.sqrt(days)
    m = mu / days - 0.5 * s * s
    lo, hi = _lev_log_domain(L)
    f = lambda x: math.log1p(L * math.expm1(x)) - L * x
    e1, _, p_out = _daily_log_moments(f, m, s, lo, hi)
    return e1, p_out


def drag_table(Ls=(2.0, -2.0), sigmas=(0.4, 0.6, 0.8, 1.0, 1.2), horizons=(1, 5, 10, 21, 30), *,
               days: float = TRADING_DAYS) -> pd.DataFrame:
    """Variance drag of a daily-reset fund against the power claim (S_T/S_0)^L, by annual vol and horizon.
    drag_log: -L(L-1)/2 sigma^2 h/days (continuous, second order); drag_pct = exp(drag_log) - 1, which is also
    the fund's return over h sessions when the stock ends flat with realized variance sigma^2 h/days;
    drag_log_exact: h x the exact expected per-session drag under lognormal sessions (all orders);
    p_wipe_day: per-session probability that 1 + L r <= 0 under that lognormal (fund terminated)."""
    rows = []
    for L in Ls:
        for sg in sigmas:
            ed, pw = expected_daily_drag(L, sg, days)
            for h in horizons:
                dl = float(variance_drag(L, sg, h, days))
                rows.append({"L": L, "sigma": sg, "sessions": h, "rv": sg * sg * h / days, "drag_log": dl,
                             "drag_pct": math.expm1(dl), "drag_log_exact": ed * h,
                             "drag_pct_exact": math.expm1(ed * h), "p_wipe_day": pw})
    return pd.DataFrame(rows)


# =====================================================================================================
# 3. GBM closed forms and growth-optimal leverage
# =====================================================================================================

def fund_gbm(mu: float, sigma: float, L: float = 1.0, annual_cost: float = 0.0, cash_rate: float = 0.0):
    """Continuous-time law of a daily-reset L fund on a GBM(mu, sigma) stock: dN/N = mu_N dt + L sigma dW with
    mu_N = L mu + (1 - L) r - c, i.e. a GBM with vol |L| sigma. Returns (mu_N, sigma_N)."""
    return L * mu + (1.0 - L) * cash_rate - annual_cost, abs(L) * sigma


def gbm_return_stats(mu: float, sigma: float, T: float, L: float = 1.0, annual_cost: float = 0.0,
                     cash_rate: float = 0.0, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    """Closed forms for R = N_T/N_0 - 1 of the vehicle (L = 1, cost 0: the stock) over T years:
    ln(N_T/N_0) ~ Normal(m, v), m = (mu_N - sigma_N^2/2) T, v = sigma_N^2 T;
    mean = exp(mu_N T) - 1, median = exp(m) - 1, quantile_q = exp(m + sqrt(v) z_q) - 1,
    P(loss) = Phi(-m / sqrt(v)), sd = exp(mu_N T) sqrt(exp(v) - 1)."""
    mu_N, s_N = fund_gbm(mu, sigma, L, annual_cost, cash_rate)
    m = (mu_N - 0.5 * s_N * s_N) * T
    v = s_N * s_N * T
    sd = math.sqrt(v)
    out = {"mean": math.expm1(mu_N * T), "median": math.expm1(m), "e_log": m, "sd_log": sd,
           "sd": math.exp(mu_N * T) * math.sqrt(math.expm1(v)), "p_loss": float(ndtr(-m / sd)) if sd > 0 else float(m < 0),
           "mu_N": mu_N, "sigma_N": s_N}
    for q in qs:
        out[f"q{int(round(q * 100)):02d}"] = math.expm1(m + sd * float(ndtri(q)))
    return out


def daily_reset_stats(mu: float, sigma: float, n_sessions: int, L: float = 1.0, annual_cost: float = 0.0,
                      cash_rate: float = 0.0, days: float = TRADING_DAYS, qs=(0.05, 0.5, 0.95)) -> dict:
    """Discrete daily reset with iid lognormal sessions (E[1 + r] = exp(mu/days), sd(ln(1+r)) = sigma/sqrt(days)).
    Exact: mean = (1 + L m1 + (1-L) rc - c)^n - 1 with m1 = exp(mu/days) - 1, and the per-session mean/variance of
    ln(gross) by quadrature; median, quantiles and P(loss) from the normal approximation of the sum (CLT)."""
    s = sigma / math.sqrt(days)
    m = mu / days - 0.5 * s * s
    rc, c = cash_rate / days, annual_cost / days
    g1 = 1.0 + L * math.expm1(mu / days) + (1.0 - L) * rc - c
    lo, hi = _lev_log_domain(L)
    fn = lambda x: math.log(max(1.0 + L * math.expm1(x) + (1.0 - L) * rc - c, 1e-300))
    e1, e2, p_out = _daily_log_moments(fn, m, s, lo, hi)
    var1 = max(e2 - e1 * e1, 0.0)
    M, V = n_sessions * e1, n_sessions * var1
    out = {"mean": g1 ** n_sessions - 1.0, "e_log": M, "sd_log": math.sqrt(V),
           "p_loss": float(ndtr(-M / math.sqrt(V))) if V > 0 else float(M < 0), "p_wipe_day": p_out,
           "median": math.expm1(M)}
    for q in qs:
        out[f"q{int(round(q * 100)):02d}"] = math.expm1(M + math.sqrt(V) * float(ndtri(q)))
    return out


def growth_rate(L, mu: float, sigma: float, cash_rate: float = 0.0, expense: float = 0.0,
                spread_long: float = 0.0, spread_short: float = 0.0):
    """Continuous log-growth rate of a constant-leverage (daily-reset) position: g(L) = r + L (mu - r)
    - L^2 sigma^2 / 2 - expense - |L| spread (spread_long for L > 0, spread_short incl. borrow for L < 0)."""
    L = np.asarray(L, float)
    spr = np.where(L > 0, spread_long, spread_short) * np.abs(L)
    return cash_rate + L * (mu - cash_rate) - 0.5 * L * L * sigma * sigma - expense - spr


def growth_optimal_leverage(mu: float, sigma: float, cash_rate: float = 0.0, spread_long: float = 0.0,
                            spread_short: float = 0.0) -> float:
    """argmax_L g(L): L* = (mu - r)/sigma^2 without costs; with per-unit-leverage spreads the long side gives
    (mu - r - s_long)/sigma^2, the inverse side (mu - r + s_short)/sigma^2, else 0 (cash).
    Continuous rebalancing at a fixed L: E[ln N_T] is linear in mu, so drift uncertainty does not change L*
    (see growth_optimal_exposure for a position held without rebalancing)."""
    cands = [0.0]
    lp = (mu - cash_rate - spread_long) / sigma ** 2
    ln_ = (mu - cash_rate + spread_short) / sigma ** 2
    if lp > 0:
        cands.append(lp)
    if ln_ < 0:
        cands.append(ln_)
    g = [float(growth_rate(c, mu, sigma, cash_rate, 0.0, spread_long, spread_short)) for c in cands]
    return float(cands[int(np.argmax(g))])


def growth_optimal_exposure(m: float, sigma: float, s_m: float = 0.0, T: float = 1.0, cash_rate: float = 0.0) -> float:
    """Growth-optimal exposure (fraction of wealth x leverage) for a position held T years WITHOUT rebalancing,
    when the annual drift is estimated with error: mu ~ N(m, s_m^2) (E[S_T/S_0 | mu] = exp(mu T)).
    Horizon-consistent units: over T the predictive log return X_T has mean (m - sigma^2/2) T and variance
        V_T = sigma^2 T + s_m^2 T^2       (parameter error adds s_m^2 T^2, i.e. s_m^2 T per year),
    and the predictive expected gross return is exp(m T + s_m^2 T^2 / 2). The second-order rule in log space,
    ln(1 + f(e^X - 1)) ~ f X + f (1 - f) X^2 / 2, gives
        f* = m_h / (var_h + s_h^2),   m_h = (m - r) T + s_m^2 T^2 / 2 = ln E[e^{X_T}] - r T,
                                      var_h = sigma^2 T,  s_h^2 = s_m^2 T^2,
        i.e. f* = (m - r + s_m^2 T / 2) / (sigma^2 + s_m^2 T).
    Without estimation error this is Merton's (m - r)/sigma^2 at any T. The s_m^2 T / 2 in the numerator is the
    convexity that parameter uncertainty adds to the expected (arithmetic) return; dropping it, as in the
    common form (m - r)/(sigma^2 + s_m^2 T), under-bets when s_m^2 T is comparable to sigma^2 (tested).
    If m is already the predictive expected return rate (ln E[G_T]/T, e.g. an analog-panel average), pass it
    to growth_optimal_exposure_h directly. With continuous rebalancing at a fixed exposure the drift error
    does not matter (growth_optimal_leverage)."""
    return growth_optimal_exposure_h((m - cash_rate) * T + 0.5 * s_m * s_m * T * T, sigma * sigma * T, s_m * T)


def growth_optimal_exposure_h(m_h: float, var_h: float, s_h: float = 0.0) -> float:
    """The rule with everything in horizon units: L* = m_h / (var_h + s_h^2), with m_h the predictive expected
    excess return over the horizon (log of the expected gross excess return, ~ the simple excess return),
    var_h the log-return variance given the parameters and s_h the s.e. of the horizon mean."""
    return m_h / (var_h + s_h ** 2)


# =====================================================================================================
# 4. Barrier probabilities
# =====================================================================================================

def _log_expm1(z):
    """log(exp(z) - 1) for z > 0, stable for large z."""
    z = np.asarray(z, float)
    return np.where(z > 30.0, z + np.log1p(-np.exp(-np.minimum(z, 700.0))), np.log(np.expm1(np.minimum(z, 30.0))))


def p_up_first(a, b, nu, s):
    """P(X hits +a before -b) for X_t = nu t + s W_t, X_0 = 0, a, b > 0 (any consistent time unit):
    (1 - exp(-theta b)) / (1 - exp(-theta (a + b))), theta = 2 nu / s^2; b / (a + b) when nu = 0."""
    a, b, nu, s = (np.asarray(v, float) for v in (a, b, nu, s))
    th = 2.0 * nu / (s * s)
    zb, zw = th * b, th * (a + b)
    small = np.abs(zw) < 1e-9
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        pos = np.expm1(-zb) / np.expm1(-np.where(small, 1.0, zw))
        # theta < 0: (e^{|th| b} - 1)/(e^{|th| (a+b)} - 1) via logs
        neg = np.exp(_log_expm1(np.abs(zb)) - _log_expm1(np.abs(np.where(small, 1.0, zw))))
    out = np.where(th > 0, pos, neg)
    out = np.where(small, b / (a + b), out)
    return out if out.ndim else float(out)


def exit_time_mean(a, b, nu, s):
    """E[first exit time from (-b, a)]: (a P_up - b (1 - P_up)) / nu, or a b / s^2 when nu = 0."""
    a, b, nu, s = (np.asarray(v, float) for v in (a, b, nu, s))
    p = np.asarray(p_up_first(a, b, nu, s), float)
    small = np.abs(2.0 * nu * (a + b) / (s * s)) < 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a * p - b * (1.0 - p)) / nu
    out = np.where(small, a * b / (s * s), t)
    return out if out.ndim else float(out)


def _exit_tail(a: float, b: float, nu: float, s: float, T: float, max_terms: int) -> float:
    """(s^2 pi / w^2) e^{nu a / s^2} sum_n n (-1)^{n+1} sin(n pi b / w) e^{-lam_n T} / lam_n, lam_n = nu^2/(2 s^2)
    + n^2 pi^2 s^2 / (2 w^2): the probability of an exit at +a AFTER T (eigenfunction expansion of the killed
    drifted Brownian motion; the flux through +a integrated from T to infinity)."""
    w = a + b
    c0 = nu * nu / (2.0 * s * s)
    c1 = 0.5 * (math.pi * s / w) ** 2
    lead = max(nu * a / (s * s) - c0 * T, 0.0)
    N = int(min(max(math.ceil(math.sqrt((60.0 + lead) / max(c1 * T, 1e-300))), 64), max_terms))
    n = np.arange(1, N + 1, dtype=float)
    lam = c0 + c1 * n * n
    sgn = np.where(n % 2 == 1, 1.0, -1.0) * np.sin(n * math.pi * b / w)
    logmag = nu * a / (s * s) - lam * T + np.log(n) - np.log(lam)
    return float((s * s * math.pi / (w * w)) * np.sum(sgn * np.exp(logmag)))


def _p_up_images(a: float, b: float, nu: float, s: float, T: float) -> float:
    """P(hit +a before -b, by T) by the method of images: the exit flux at +a is
    sum_k exp(-2 k w nu / s^2) g_{a + 2 k w}(t), with g_z the single-barrier first-passage density (inverse
    Gaussian; a negative level z contributes minus the density of level |z| under drift -nu). Integrated in
    closed form term by term, each term in log space (log_ndtr), so it is stable for any drift. Converges in a
    few terms when s sqrt(T) <= a + b (the eigenfunction series is used otherwise)."""
    from scipy.special import log_ndtr
    w = a + b
    s2 = s * s
    sT = s * math.sqrt(T)
    K = int(math.ceil(8.0 * sT / w)) + 3
    tot = 0.0
    for k in range(-K, K + 1):
        z = a + 2.0 * k * w
        pref = -2.0 * k * w * nu / s2
        if z > 0:
            t1 = pref + log_ndtr((-z + nu * T) / sT)
            t2 = pref + 2.0 * nu * z / s2 + log_ndtr((-z - nu * T) / sT)
            tot += math.exp(t1) + math.exp(t2)
        else:
            y = -z
            t1 = pref + log_ndtr((-y - nu * T) / sT)
            t2 = pref - 2.0 * nu * y / s2 + log_ndtr((-y + nu * T) / sT)
            tot -= math.exp(t1) + math.exp(t2)
    return tot


def p_exit_by(a: float, b: float, nu: float, s: float, T: float, max_terms: int = 400000, method: str = "auto"):
    """Finite horizon: (P[hit +a first, by T], P[hit -b first, by T]) for X_t = nu t + s W_t, X_0 = 0, continuous
    monitoring of both barriers. Two exact series: the method of images (small s sqrt(T) relative to a + b;
    stable for any drift) and the eigenfunction expansion P_up(inf) - tail(T) (large T). method: 'auto',
    'images' or 'eigen'. The lower barrier follows by symmetry (a <-> b, nu -> -nu)."""
    if T <= 0:
        return 0.0, 0.0
    use_img = method == "images" or (method == "auto" and s * math.sqrt(T) <= (a + b))
    if use_img:
        up = _p_up_images(a, b, nu, s, T)
        dn = _p_up_images(b, a, -nu, s, T)
    else:
        pu = float(p_up_first(a, b, nu, s))
        up = pu - _exit_tail(a, b, nu, s, T, max_terms)
        dn = (1.0 - pu) - _exit_tail(b, a, -nu, s, T, max_terms)
    return float(min(max(up, 0.0), 1.0)), float(min(max(dn, 0.0), 1.0))


def barrier_probs_gbm(mu: float, sigma: float, sessions: float, target: float, stop: float, *, L: float = 1.0,
                      annual_cost: float = 0.0, cash_rate: float = 0.0, stop_monitor: str = "close",
                      days: float = TRADING_DAYS) -> dict:
    """Semi-closed-form exit odds of a vehicle (stock L = 1, or a daily-reset fund) on a GBM stock in continuous
    time: the vehicle's log value is a drifted Brownian motion (fund_gbm), the target (return target > 0) is
    monitored continuously (the session high, gaps included), the stop (return stop < 0) on session closes,
    approximated by the Broadie-Glasserman-Kou shift of the barrier by 0.5826 s sqrt(1 session)
    (stop_monitor='continuous' disables the shift). Returns p_target, p_stop, p_time, e_days_inf.
    For a fund the continuous law ignores the daily reset: at 90% vol over 21 sessions the -2x odds are off by
    up to 0.0125 vs an exact daily-reset recursion (the BGK shift itself by at most 0.003; review M1), so
    use exit_stats on simulated paths for funds."""
    mu_N, s_N = fund_gbm(mu, sigma, L, annual_cost, cash_rate)
    nu = mu_N - 0.5 * s_N * s_N
    a = math.log1p(target)
    b = -math.log1p(stop)
    if stop_monitor == "close":
        b += BGK_BETA * s_N * math.sqrt(1.0 / days)
    pu, pd_ = p_exit_by(a, b, nu, s_N, sessions / days)
    return {"p_target": pu, "p_stop": pd_, "p_time": max(1.0 - pu - pd_, 0.0),
            "e_days_inf": float(exit_time_mean(a, b, nu, s_N)) * days}


# =====================================================================================================
# 4b. Exits on simulated daily OHLC paths (the traded rule)
# =====================================================================================================

def _ohlc(paths, s0=None):
    if isinstance(paths, dict):
        get = paths.get
    else:
        get = lambda k, d=None: getattr(paths, k, d)
    o, h, l, c = (np.asarray(get(k), float) for k in ("open", "high", "low", "close"))
    if o.ndim == 1:
        o, h, l, c = (v[None, :] for v in (o, h, l, c))
    if s0 is None:
        s0 = get("s0", None)
    return o, h, l, c, (1.0 if s0 is None else float(s0))


class Vehicle:
    """Base class: values(o, h, l, c, s0) -> (v0, v_open, v_best, v_close), each [n, H'] (H' <= H sessions):
    the entry value, the value at each session's open, the session's best value for a sell limit, and the
    close value. leverage is used by the 'scaled' exit rule; cost_in / cost_out are proportional trading costs
    (half spread + fees) paid on entry and on market exits (stop, time, and fills at a gapped open)."""
    name = "vehicle"
    leverage = 1.0
    cost_in = 0.0
    cost_out = 0.0

    def values(self, o, h, l, c, s0):
        raise NotImplementedError


@dataclass
class StockVehicle(Vehicle):
    cost_in: float = 0.0
    cost_out: float = 0.0
    name: str = "stock"
    leverage: float = 1.0

    def values(self, o, h, l, c, s0):
        return s0, o, np.maximum(h, np.maximum(o, c)), c


@dataclass
class FundVehicle(Vehicle):
    """Daily-reset fund on the simulated underlying: NAV recursion at the closes; intraday values from the
    last reset; the session's best value is at the underlying's HIGH for L > 0 and at its LOW for L < 0."""
    L: float = 2.0
    annual_cost: float = 0.0
    cash_rate: float = 0.0
    cost_in: float = 0.0
    cost_out: float = 0.0
    name: str = "fund"

    @property
    def leverage(self):
        return self.L

    def values(self, o, h, l, c, s0):
        n, H = c.shape
        prev = np.concatenate([np.full((n, 1), s0), c[:, :-1]], axis=1)
        nav = letf_nav(c / prev - 1.0, self.L, self.annual_cost, self.cash_rate)
        nav_prev = np.concatenate([np.ones((n, 1)), nav[:, :-1]], axis=1)
        v_open = letf_intraday(nav_prev, prev, o, self.L)
        v_best = letf_intraday(nav_prev, prev, h if self.L > 0 else l, self.L)
        return 1.0, v_open, np.maximum(v_best, np.maximum(v_open, nav)), nav


@dataclass
class OptionVehicle(Vehicle):
    """Long call or put, Black-Scholes marks at a constant implied vol (sticky strike; or iv_fn(S/s0, tau) ->
    vol). The option expires at the close of session `expiry`; the open is marked with the previous close's
    time to expiry, the session's best (the underlying's high for a call, low for a put) at mid-session, the
    close with the remaining time (intrinsic at expiry). strike is relative to s0 when relative_strike."""
    kind: str = "call"
    strike: float = 1.0
    expiry: int = 21
    iv: float = 0.8
    rate: float = 0.0
    div: float = 0.0
    premium: float | None = None
    relative_strike: bool = True
    iv_fn: Callable | None = None
    cost_in: float = 0.0
    cost_out: float = 0.0
    days: float = TRADING_DAYS
    name: str = "option"
    leverage: float = 1.0

    def _vol(self, S, s0, tau):
        return self.iv if self.iv_fn is None else self.iv_fn(S / s0, tau)

    def values(self, o, h, l, c, s0):
        K = self.strike * s0 if self.relative_strike else self.strike
        H = min(c.shape[1], int(self.expiry))
        t = np.arange(1, H + 1, dtype=float)[None, :]
        is_call = _is_call(self.kind)
        tc = (self.expiry - t) / self.days
        to = (self.expiry - t + 1.0) / self.days
        tm = (self.expiry - t + 0.5) / self.days
        oo, cc = o[:, :H], c[:, :H]
        bb = (h if is_call else l)[:, :H]
        v_open = bs_price(oo, K, to, self.rate, self.div, self._vol(oo, s0, to), self.kind)
        v_best = bs_price(bb, K, tm, self.rate, self.div, self._vol(bb, s0, tm), self.kind)
        v_close = bs_price(cc, K, tc, self.rate, self.div, self._vol(cc, s0, tc), self.kind)
        T0 = self.expiry / self.days
        v0 = (float(bs_price(s0, K, T0, self.rate, self.div, self._vol(np.float64(s0), s0, T0), self.kind))
              if self.premium is None else float(self.premium))
        return v0, v_open, np.maximum(v_best, np.maximum(v_open, v_close)), v_close


@dataclass
class ExitResult:
    exit_type: np.ndarray        # 0 target, 1 stop, 2 time
    exit_day: np.ndarray         # 1-based session of the exit
    ret: np.ndarray              # simple return on the entry cost, net of costs
    target: float | None
    stop: float | None
    horizon: int

    def stats(self, qs=(0.05, 0.5, 0.95)) -> dict:
        r = self.ret
        n = len(r)
        lg = np.log1p(np.maximum(r, -1.0)) if np.all(r > -1.0) else None
        out = {"n": n, "target": self.target, "stop": self.stop, "horizon": self.horizon,
               "p_target": float(np.mean(self.exit_type == 0)), "p_stop": float(np.mean(self.exit_type == 1)),
               "p_time": float(np.mean(self.exit_type == 2)), "e_ret": float(r.mean()),
               "e_ret_se": float(r.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
               "e_log": float(lg.mean()) if lg is not None else -math.inf,
               "e_days": float(self.exit_day.mean()), "p_loss": float(np.mean(r < 0)),
               "p_total_loss": float(np.mean(r <= -1.0 + 1e-12))}
        for q in qs:
            out[f"q{int(round(q * 100)):02d}"] = float(np.quantile(r, q))
        out["median"] = float(np.median(r))
        st = self.exit_type == 1
        out["e_ret_given_stop"] = float(r[st].mean()) if st.any() else float("nan")
        return out


def run_exits(v0, v_open, v_best, v_close, target: float | None, stop: float | None, horizon: int | None = None,
              cost_in: float = 0.0, cost_out: float = 0.0) -> ExitResult:
    """The traded rule on vehicle values [n, H]. Entry cost P = v0 (1 + cost_in). Target (return > 0): a GTC
    sell at P (1 + target); in session t it fills at the open's value (less cost_out, but not below the limit)
    if the open is at or above the limit, else at the limit if the session's best value reaches it. Stop
    (return < 0): the first close at or below P (1 + stop) exits at that close (less cost_out). Otherwise the
    close of session `horizon` (less cost_out). Target first within a session."""
    n, Hmax = v_close.shape
    H = Hmax if horizon is None else min(int(horizon), Hmax)
    P = float(v0) * (1.0 + cost_in)
    tgt = P * (1.0 + target) if target is not None else np.inf
    stp = P * (1.0 + stop) if stop is not None else -np.inf
    alive = np.ones(n, bool)
    etype = np.full(n, 2, np.int8)
    eday = np.full(n, H, np.int16)
    proceeds = np.zeros(n)
    for t in range(H):
        vo = v_open[:, t]
        go = alive & (vo >= tgt)
        gb = alive & ~go & (v_best[:, t] >= tgt)
        proceeds[go] = np.maximum(vo[go] * (1.0 - cost_out), tgt)
        proceeds[gb] = tgt
        hit = go | gb
        etype[hit] = 0
        eday[hit] = t + 1
        alive &= ~hit
        vc = v_close[:, t]
        st = alive & (vc <= stp)
        proceeds[st] = vc[st] * (1.0 - cost_out)
        etype[st] = 1
        eday[st] = t + 1
        alive &= ~st
        if not alive.any():
            break
    proceeds[alive] = v_close[alive, H - 1] * (1.0 - cost_out)
    return ExitResult(etype, eday, proceeds / P - 1.0, target, stop, H)


def exit_stats(paths, vehicle: Vehicle, target: float | None = 0.20, stop: float | None = -0.15,
               horizon: int | None = None, s0: float | None = None, return_result: bool = False):
    """Exit statistics of `vehicle` on simulated daily OHLC paths of the underlying (a paths.Paths object, or a
    dict with open/high/low/close [n, H] and optionally s0; entry at s0, the previous close).
    Returns p_target, p_stop, p_time, e_ret (and s.e.), e_log, median, q05, q95, e_days, p_loss ... ;
    with return_result also the ExitResult (per-path exit type, day and return)."""
    o, h, l, c, s0 = _ohlc(paths, s0)
    v0, vo, vb, vc = vehicle.values(o, h, l, c, s0)
    res = run_exits(v0, vo, vb, vc, target, stop, horizon, vehicle.cost_in, vehicle.cost_out)
    st = res.stats()
    st["vehicle"] = vehicle.name
    return (st, res) if return_result else st


EXIT_RULES = {
    "fixed": lambda v: (0.20, -0.15),                                            # the same exits on any vehicle
    "scaled": lambda v: (0.20 * abs(v.leverage), -min(0.25 * abs(v.leverage), 0.99)),   # +20% L / -25% L on the vehicle
}


def compare_exits(paths, vehicles: dict, rules: dict | None = None, horizon: int | None = None,
                  s0: float | None = None) -> pd.DataFrame:
    """Exit statistics for every (vehicle, rule): rules map a name to a function vehicle -> (target, stop)
    (default EXIT_RULES: 'fixed' +20%/-15% on whichever vehicle is held; 'scaled' +20% |L| / -25% |L| measured
    on the vehicle, mapped to the underlying path exactly through the NAV recursion)."""
    rules = EXIT_RULES if rules is None else rules
    o, h, l, c, s0 = _ohlc(paths, s0)
    rows = []
    for vname, veh in vehicles.items():
        v0, vo, vb, vc = veh.values(o, h, l, c, s0)
        for rname, rule in rules.items():
            tg, sp = rule(veh)
            st = run_exits(v0, vo, vb, vc, tg, sp, horizon, veh.cost_in, veh.cost_out).stats()
            rows.append({"vehicle": vname, "rule": rname, **st})
    return pd.DataFrame(rows)


# =====================================================================================================
# 5. Options
# =====================================================================================================

def _is_call(kind):
    if isinstance(kind, str):
        k = kind.lower()
        if k not in ("call", "put", "c", "p"):
            raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
        return k.startswith("c")
    return np.asarray(kind, bool)


def black_undiscounted(F, K, s, is_call):
    """Undiscounted Black price with total vol s = sigma sqrt(T) (vectorized; intrinsic at s = 0)."""
    F, K, s = np.broadcast_arrays(np.asarray(F, float), np.asarray(K, float), np.asarray(s, float))
    is_call = np.broadcast_to(np.asarray(is_call, bool), F.shape)
    pos = s > 0
    ss = np.where(pos, s, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / ss + 0.5 * ss
    d2 = d1 - ss
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    v = np.where(is_call, call, put)
    intr = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    v = np.where(pos, np.maximum(v, intr * 0.0), intr)
    return v


def bs_price(S, K, T, r=0.0, q=0.0, sigma=0.2, kind="call"):
    """Black-Scholes price (continuous dividend/borrow yield q), T in years; intrinsic value at T <= 0."""
    S, K, T, r, q, sigma = (np.asarray(v, float) for v in (S, K, T, r, q, sigma))
    Tp = np.maximum(T, 0.0)
    F = S * np.exp((r - q) * Tp)
    D = np.exp(-r * Tp)
    out = D * black_undiscounted(F, K, sigma * np.sqrt(Tp), _is_call(kind))
    return out if out.ndim else float(out)


def bs_greeks(S, K, T, r=0.0, q=0.0, sigma=0.2, kind="call") -> dict:
    """Delta, gamma, vega (per 1.00 of vol), theta (per year), rho (per 1.00 of rate)."""
    S, K, T, r, q, sigma = np.broadcast_arrays(*(np.asarray(v, float) for v in (S, K, T, r, q, sigma)))
    ic = _is_call(kind)
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf = np.exp(-0.5 * d1 * d1) / SQRT2PI
    delta = np.where(ic, eq * ndtr(d1), eq * (ndtr(d1) - 1.0))
    gamma = eq * pdf / (S * sq)
    vega = S * eq * pdf * np.sqrt(T)
    th_common = -S * eq * pdf * sigma / (2.0 * np.sqrt(T))
    theta = np.where(ic, th_common - r * K * er * ndtr(d2) + q * S * eq * ndtr(d1),
                     th_common + r * K * er * ndtr(-d2) - q * S * eq * ndtr(-d1))
    rho = np.where(ic, K * T * er * ndtr(d2), -K * T * er * ndtr(-d2))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(price, S, K, T, r=0.0, q=0.0, kind="call", *, max_vol: float = 20.0, iters: int = 80):
    """Robust Black-Scholes implied volatility (vectorized). The price is converted to the out-of-the-money
    option by put-call parity (no cancellation for deep in-the-money quotes), then the total vol s = sigma
    sqrt(T) is bracketed in [0, max_vol sqrt(T)] and found by bisection (iters halvings) followed by guarded
    Newton steps. Returns NaN outside the no-arbitrage bounds (below intrinsic, above the forward/strike
    bound) and 0 at intrinsic."""
    price, S, K, T, r, q = np.broadcast_arrays(*(np.asarray(v, float) for v in (price, S, K, T, r, q)))
    ic = np.broadcast_to(_is_call(kind), price.shape)
    F = S * np.exp((r - q) * T)
    D = np.exp(-r * T)
    u = price / D
    otm_call = K >= F                         # use the call when K >= F, the put otherwise
    parity = np.where(ic, -(F - K), (F - K))  # OTM price = u + parity when converting
    conv = ic != otm_call
    v = np.where(conv, u + parity, u)
    intr_viol = v < -1e-14 * np.maximum(F, K)
    upper = np.where(otm_call, F, K)
    ok = np.isfinite(v) & (T > 0) & ~intr_viol & (v < upper * (1 - 1e-15))
    v = np.maximum(v, 0.0)
    lo = np.zeros(price.shape)
    hi = np.full(price.shape, max_vol) * np.sqrt(np.maximum(T, 0.0))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pm = black_undiscounted(F, K, mid, otm_call)
        big = pm > v
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    s = 0.5 * (lo + hi)
    for _ in range(3):
        sp = np.maximum(s, 1e-300)
        d1 = np.log(F / K) / sp + 0.5 * sp
        vega = F * np.exp(-0.5 * d1 * d1) / SQRT2PI
        diff = black_undiscounted(F, K, s, otm_call) - v
        good = vega > 1e-300 * np.maximum(F, 1.0)
        step = np.where(good, diff / np.where(good, vega, 1.0), 0.0)
        cand = s - step
        inb = (cand >= lo - 1e-15) & (cand <= hi + 1e-15) & np.isfinite(cand)
        s = np.where(inb, cand, s)
    sig = np.where(ok, s / np.sqrt(np.where(T > 0, T, 1.0)), np.nan)
    sig = np.where(ok & (v <= 0.0), 0.0, sig)
    return sig if sig.ndim else float(sig)


# ------------------------------------------------------------------ SVI smiles and risk-neutral densities

@dataclass
class SVI:
    """Raw SVI total implied variance w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sig^2)), k = ln(K/F)."""
    a: float
    b: float
    rho: float
    m: float
    sig: float
    T: float = float("nan")

    def w(self, k):
        x = np.asarray(k, float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sig * self.sig))

    def dw(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sig * self.sig))

    def d2w(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * self.sig * self.sig / (x * x + self.sig * self.sig) ** 1.5

    def iv(self, k):
        return np.sqrt(np.maximum(self.w(k), 0.0) / self.T)

    def g(self, k):
        """Durrleman's function: the smile is free of butterfly arbitrage iff g >= 0 (and d+ -> -inf)."""
        w, w1, w2 = self.w(k), self.dw(k), self.d2w(k)
        k = np.asarray(k, float)
        return (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2

    def density(self, k):
        """Risk-neutral density of ln(S_T / F) implied by the smile: g(k) / sqrt(2 pi w) exp(-d_-^2 / 2),
        d_- = -k / sqrt(w) - sqrt(w) / 2 (Gatheral and Jacquier 2014)."""
        k = np.asarray(k, float)
        w = self.w(k)
        sw = np.sqrt(w)
        dm = -k / sw - 0.5 * sw
        return self.g(k) / (SQRT2PI * sw) * np.exp(-0.5 * dm * dm)

    def checks(self, k_grid=None) -> dict:
        k = np.linspace(-3.0, 3.0, 1201) if k_grid is None else np.asarray(k_grid, float)
        g = self.g(k)
        wmin = self.a + self.b * self.sig * math.sqrt(max(1.0 - self.rho ** 2, 0.0))
        # wing slopes of w are b (1 +- rho): Lee's moment formula needs <= 2, Rogers-Tehranchi |w'| <= 4
        return {"min_g": float(np.min(g)), "butterfly_ok": bool(np.min(g) >= -1e-10), "w_min": wmin,
                "w_min_ok": wmin >= 0.0, "lee_ok": self.b * (1.0 + abs(self.rho)) <= 2.0,
                "slope_ok": self.b * (1.0 + abs(self.rho)) <= 4.0}


def fit_svi(k, w, weights=None, T: float = float("nan")) -> tuple:
    """Fit raw SVI to market total implied variances w(k) (k = ln(K/F)) by weighted least squares.
    Starts: a grid over (rho, m, sig) with (a, b) solved linearly (the quasi-explicit idea), then a bounded
    Levenberg-Marquardt refinement with a penalty keeping min w >= 0. Returns (SVI, info dict)."""
    k = np.asarray(k, float)
    w = np.asarray(w, float)
    wt = np.ones_like(k) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(wt)
    best = []
    for rho in (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6):
        for m in np.quantile(k, [0.2, 0.5, 0.8]):
            for sg in (0.02, 0.1, 0.3, 0.8):
                x = k - m
                z = rho * x + np.sqrt(x * x + sg * sg)
                A = np.column_stack([np.ones_like(k), z]) * sw[:, None]
                coef, *_ = np.linalg.lstsq(A, w * sw, rcond=None)
                a, b = coef
                if b <= 0:
                    continue
                res = float(np.sum(wt * (a + b * z - w) ** 2))
                best.append((res, (a, b, rho, m, sg)))
    best.sort(key=lambda t: t[0])
    kmin, kmax = float(k.min()), float(k.max())
    lo = np.array([-10.0 * w.max(), 1e-8, -0.999, kmin - 2.0, 1e-4])
    hi = np.array([10.0 * w.max(), 10.0, 0.999, kmax + 2.0, 10.0])

    def resid(p):
        a, b, rho, m, sg = p
        x = k - m
        r = sw * (a + b * (rho * x + np.sqrt(x * x + sg * sg)) - w)
        wmin = a + b * sg * math.sqrt(max(1.0 - rho * rho, 0.0))
        return np.r_[r, 1e3 * min(wmin, 0.0)]

    out = None
    for _, p0 in best[:6]:
        p0 = np.clip(np.array(p0), lo + 1e-12, hi - 1e-12)
        try:
            sol = optimize.least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", xtol=1e-14, ftol=1e-14,
                                         gtol=1e-14, max_nfev=4000)
        except ValueError:
            continue
        if out is None or sol.cost < out.cost:
            out = sol
    a, b, rho, m, sg = out.x
    svi = SVI(float(a), float(b), float(rho), float(m), float(sg), T)
    fitted = svi.w(k)
    info = {"rmse_w": float(np.sqrt(np.average((fitted - w) ** 2, weights=wt))), "cost": float(out.cost),
            **svi.checks(np.linspace(kmin - 1.0, kmax + 1.0, 801))}
    return svi, info


@dataclass
class RND:
    """Risk-neutral density of S_T on a strike grid (undiscounted, forward measure)."""
    K: np.ndarray
    pdf: np.ndarray
    cdf: np.ndarray
    F: float
    T: float
    mass: float
    mean: float
    flags: list = field(default_factory=list)

    def prob_above(self, x):
        return 1.0 - np.interp(x, self.K, self.cdf, left=0.0, right=1.0)

    def quantile(self, p):
        return np.interp(p, self.cdf, self.K)

    def expect(self, payoff):
        return float(integrate.trapezoid(payoff(self.K) * self.pdf, self.K))


def _tails(F: float, T: float, iv_of_k: Callable, K0: float, Kn: float):
    """Probability and partial expectation of S_T beyond a strike grid [K0, Kn], from the smile's own prices:
    P(S < K0) = 1 + dC/dK(K0), P(S > Kn) = -dC/dK(Kn); E[S; S < K0] = K0 P(S < K0) - Put(K0),
    E[S; S > Kn] = C(Kn) + Kn P(S > Kn) (undiscounted)."""
    p_lo = 1.0 - float(q_prob_above(F, K0, T, iv_of_k))
    p_hi = float(q_prob_above(F, Kn, T, iv_of_k))
    s0 = float(np.asarray(iv_of_k(math.log(K0 / F)), float)) * math.sqrt(T)
    sn = float(np.asarray(iv_of_k(math.log(Kn / F)), float)) * math.sqrt(T)
    put0 = float(black_undiscounted(F, K0, s0, False))
    calln = float(black_undiscounted(F, Kn, sn, True))
    return p_lo, p_hi, K0 * p_lo - put0, calln + Kn * p_hi


def rnd_from_smile(F: float, T: float, iv_of_k: Callable, *, n: int = 6001, width_sd: float = 10.0,
                   tol: float = 1e-6) -> RND:
    """Breeden-Litzenberger: undiscounted calls C(K) = Black(F, K, iv(ln K/F) sqrt(T)) on a uniform strike grid,
    density = C''(K). Arbitrage checks (flags): C decreasing with slope in [-1, 0] (vertical spreads),
    C convex (butterflies: density >= 0), total mass ~ 1 and mean ~ F, both counting the mass beyond the grid
    from the smile's own digital prices (a failure means the wings themselves are inconsistent)."""
    s_atm = float(iv_of_k(0.0)) * math.sqrt(T)
    K = np.linspace(F * math.exp(-width_sd * s_atm), F * math.exp(width_sd * s_atm), n)
    k = np.log(K / F)
    s = np.asarray(iv_of_k(k), float) * math.sqrt(T)
    C = black_undiscounted(F, K, s, True)
    dK = K[1] - K[0]
    C1 = np.gradient(C, dK)
    pdf = np.zeros_like(C)
    pdf[1:-1] = (C[2:] - 2.0 * C[1:-1] + C[:-2]) / (dK * dK)
    flags = []
    if np.any(C1 > tol) or np.any(C1 < -1.0 - tol):
        flags.append("vertical_spread_arbitrage")
    if np.any(pdf < -tol * max(1.0, float(np.max(pdf)))):
        flags.append("butterfly_arbitrage")
    p_lo, p_hi, e_lo, e_hi = _tails(F, T, iv_of_k, float(K[0]), float(K[-1]))
    cdf = p_lo + np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * dK)])
    mass = p_lo + float(integrate.trapezoid(pdf, K)) + p_hi
    mean = e_lo + float(integrate.trapezoid(K * pdf, K)) + e_hi
    if abs(mass - 1.0) > 1e-3:
        flags.append(f"mass_{mass:.4f}")
    if abs(mean / F - 1.0) > 1e-3:
        flags.append(f"mean_off_{mean / F - 1.0:+.4f}")
    return RND(K, pdf, np.clip(cdf, 0.0, 1.0), F, T, mass, mean, flags)


def rnd_svi(svi: SVI, F: float, *, n: int = 6001, width_sd: float = 10.0) -> RND:
    """Density of S_T from the SVI smile's closed form (Durrleman's g), on a log-moneyness grid mapped to strikes;
    mass and mean include the probability beyond the grid from the smile's prices (as rnd_from_smile)."""
    s_atm = math.sqrt(max(float(svi.w(0.0)), 1e-12))
    k = np.linspace(-width_sd * s_atm, width_sd * s_atm, n)
    pk = np.asarray(svi.density(k), float)
    K = F * np.exp(k)
    pdf = pk / K
    flags = [] if np.all(pk >= -1e-12) else ["butterfly_arbitrage"]
    p_lo, p_hi, e_lo, e_hi = _tails(F, svi.T, svi.iv, float(K[0]), float(K[-1]))
    cdf = p_lo + np.concatenate([[0.0], np.cumsum(0.5 * (pk[1:] + pk[:-1]) * np.diff(k))])
    mass = p_lo + float(integrate.trapezoid(pk, k)) + p_hi
    mean = e_lo + float(integrate.trapezoid(K * pk, k)) + e_hi
    if abs(mass - 1.0) > 1e-3:
        flags.append(f"mass_{mass:.4f}")
    if abs(mean / F - 1.0) > 1e-3:
        flags.append(f"mean_off_{mean / F - 1.0:+.4f}")
    return RND(K, pdf, np.clip(cdf, 0.0, 1.0), F, svi.T, mass, mean, flags)


def q_prob_above(F: float, K, T: float, iv_of_k: Callable, h: float = 1e-4):
    """Risk-neutral P(S_T > K) = -dC/dK (undiscounted) from the smile (includes the skew term
    -vega x d sigma / dK): central difference in log strike."""
    K = np.asarray(K, float)
    ku, kd = np.log(K / F) + h, np.log(K / F) - h
    Ku, Kd = F * np.exp(ku), F * np.exp(kd)
    Cu = black_undiscounted(F, Ku, np.asarray(iv_of_k(ku), float) * math.sqrt(T), True)
    Cd = black_undiscounted(F, Kd, np.asarray(iv_of_k(kd), float) * math.sqrt(T), True)
    return -(Cu - Cd) / (Ku - Kd)


def q_touch_gbm(S0: float, B: float, T: float, r: float = 0.0, q: float = 0.0, sigma: float = 0.5) -> float:
    """P_Q(the price touches B by T) under Black-Scholes at one vol, continuous monitoring (reflection)."""
    nu = r - q - 0.5 * sigma * sigma
    sT = sigma * math.sqrt(T)
    h = math.log(B / S0)
    if h == 0:
        return 1.0
    if h > 0:
        return float(ndtr((-h + nu * T) / sT) + math.exp(2 * nu * h / sigma ** 2) * ndtr((-h - nu * T) / sT))
    h = -h
    return float(ndtr((-h - nu * T) / sT) + math.exp(-2 * nu * h / sigma ** 2) * ndtr((-h + nu * T) / sT))


def q_touch_2digital(F: float, B: float, T: float, iv_of_k: Callable) -> float:
    """The 'two times the digital' touch rule from the smile: P_touch ~ 2 P_Q(S_T beyond B). Exact for driftless
    Brownian log prices with no skew; with a smile it is an approximation (simulate_q_lv gives the
    model-consistent number)."""
    p = float(q_prob_above(F, B, T, iv_of_k))
    return min(2.0 * (p if B >= F else 1.0 - p), 1.0)


def local_var_svi(svi: SVI, k, t):
    """Dupire local variance at log-moneyness k = ln(S_t / F_{0,t}) and time t (years) for the total-variance
    surface w(k, t) = (t / T) w_T(k) built from one SVI expiry (the smile's shape held, its variance spread
    evenly in time). Gatheral's form: sigma_loc^2 = d_t w / [1 - k w_k / w + (-1/4 - 1/w + k^2/w^2) w_k^2 / 4
    + w_kk / 2]; the denominator is floored at 1e-3 (flagged by simulate_q_lv when it binds)."""
    k = np.asarray(k, float)
    s = np.maximum(np.asarray(t, float) / svi.T, 1e-8)
    wT, w1T, w2T = svi.w(k), svi.dw(k), svi.d2w(k)
    w, w1, w2 = s * wT, s * w1T, s * w2T
    den = 1.0 - k * w1 / w + 0.25 * (-0.25 - 1.0 / w + k * k / (w * w)) * w1 * w1 + 0.5 * w2
    return wT / svi.T / np.maximum(den, 1e-3), den


def simulate_q_lv(S0: float, svi: SVI, n_sessions: int, n_paths: int, *, rate: float = 0.0, div: float = 0.0,
                  substeps: int = 8, days: float = TRADING_DAYS, seed=None, vol_cap: float = 10.0) -> dict:
    """Risk-neutral daily OHLC paths from the smile (local volatility, local_var_svi), for first-passage odds
    under Q with the traded monitoring rule (feed the result to exit_stats). Log-Euler steps of
    x = ln(S / F_{0,t}) (a martingale for S/F), `substeps` per session; the session high and low are the
    Brownian-bridge extremes within each step (exact for the step's frozen local vol). No overnight gap: each
    session opens at the previous close. Local vol capped at vol_cap x the ATM vol."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / (days * substeps)
    atm = math.sqrt(max(float(svi.w(0.0)) / svi.T, 1e-12))
    vmax = (vol_cap * atm) ** 2
    x = np.zeros(n_paths)
    O, Hh, Ll, C = (np.empty((n_paths, n_sessions)) for _ in range(4))
    floor_hits = 0
    for d in range(n_sessions):
        F_end = S0 * math.exp((rate - div) * (d + 1) / days)
        F_start = S0 * math.exp((rate - div) * d / days)
        O[:, d] = F_start * np.exp(x)
        hi = x.copy()
        lo = x.copy()
        for j in range(substeps):
            t = (d * substeps + j + 0.5) * dt
            v, den = local_var_svi(svi, x, t)
            floor_hits += int(np.sum(den < 1e-3))
            v = np.minimum(v, vmax)
            vdt = v * dt
            x1 = x - 0.5 * vdt + np.sqrt(vdt) * rng.standard_normal(n_paths)
            dx = x1 - x
            e1 = rng.standard_exponential(n_paths)
            e2 = rng.standard_exponential(n_paths)
            hi = np.maximum(hi, 0.5 * (x + x1 + np.sqrt(dx * dx + 2.0 * vdt * e1)))
            lo = np.minimum(lo, 0.5 * (x + x1 - np.sqrt(dx * dx + 2.0 * vdt * e2)))
            x = x1
        Hh[:, d] = F_end * np.exp(hi)
        Ll[:, d] = F_end * np.exp(lo)
        C[:, d] = F_end * np.exp(x)
    Hh = np.maximum(Hh, np.maximum(O, C))
    Ll = np.minimum(Ll, np.minimum(O, C))
    return {"open": O, "high": Hh, "low": Ll, "close": C, "s0": S0, "denominator_floor_hits": floor_hits}


# ------------------------------------------------------------------ positions (level 2) on P-measure paths

@dataclass
class Leg:
    """One leg of a level-2 position. kind: 'stock', 'fund', 'call', 'put', 'cash'. qty: shares (stock, fund),
    contracts (options; negative = short, allowed only as a covered call or a cash-secured put), dollars
    (cash). price: entry price per share or per option share (premium); NaN = the model mark at entry.
    Options: strike (absolute), expiry (sessions; expires at that session's close), iv (marks), mult.
    Funds: L, annual_cost, cash_rate (NAV recursion on the underlying's closes)."""
    kind: str
    qty: float
    strike: float = float("nan")
    expiry: int = 0
    price: float = float("nan")
    iv: float = float("nan")
    mult: float = 100.0
    L: float = 2.0
    annual_cost: float = 0.0
    cash_rate: float = 0.0


def check_level2(legs: Sequence[Leg]) -> list:
    """Violations of options level 2 (long stock/ETF, long calls and puts, covered calls, cash-secured puts;
    no short stock, no naked short options, no spreads, no margin). Empty list = allowed."""
    out = []
    shares = sum(l.qty for l in legs if l.kind == "stock" and l.qty > 0)
    cash = sum(l.qty for l in legs if l.kind == "cash")
    for l in legs:
        if l.kind not in ("stock", "fund", "call", "put", "cash"):
            out.append(f"unknown leg kind {l.kind!r}")
        if l.kind in ("stock", "fund") and l.qty < 0:
            out.append("short stock or fund (not allowed)")
        if l.kind == "cash" and l.qty < 0:
            out.append("negative cash (margin borrowing not allowed)")
    short_calls = sum(-l.qty * l.mult for l in legs if l.kind == "call" and l.qty < 0)
    if short_calls > shares + 1e-9:
        out.append(f"naked call: {short_calls:g} optioned shares vs {shares:g} held")
    need = sum(-l.qty * l.mult * l.strike for l in legs if l.kind == "put" and l.qty < 0)
    if need > cash + 1e-6:
        out.append(f"put not cash-secured: needs {need:.2f}, cash {cash:.2f}")
    for kind in ("call", "put"):
        longs = [l for l in legs if l.kind == kind and l.qty > 0]
        shorts = [l for l in legs if l.kind == kind and l.qty < 0]
        if longs and shorts:
            out.append(f"{kind} spread (long and short {kind}s together; not allowed at level 2)")
    return out


def max_drawdown(values: np.ndarray) -> np.ndarray:
    """Largest peak-to-trough decline of each row of positive values, as a fraction of the running peak."""
    v = np.asarray(values, float)
    peak = np.maximum.accumulate(v, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, 1.0 - v / peak, 0.0)
    return dd.max(axis=-1)


def position_values(legs: Sequence[Leg], s0: float, close: np.ndarray, *, rate: float = 0.0, div: float = 0.0,
                    days: float = TRADING_DAYS, iv_fn: Callable | None = None, check: bool = True):
    """Account value of a level-2 position on every simulated path, at entry (column 0) and at each session
    close [n, H + 1], and the capital it commits. Capital = stock and fund cost + long premiums - short-call
    premiums + strike x multiplier for each cash-secured put (+ explicit cash legs beyond that collateral).
    Options are marked by Black-Scholes at the leg's iv (or iv_fn(leg, S / s0, tau)); at expiry long options
    settle at intrinsic value in cash, an in-the-money short call is assigned (shares delivered at the strike),
    an in-the-money short put is assigned (shares bought at the strike). Cash earns `rate`."""
    if check:
        bad = check_level2(legs)
        if bad:
            raise ValueError("position not allowed at options level 2: " + "; ".join(bad))
    close = np.asarray(close, float)
    if close.ndim == 1:
        close = close[None, :]
    n, H = close.shape
    S = np.concatenate([np.full((n, 1), float(s0)), close], axis=1)
    shares = np.zeros(n)
    flows = 0.0          # trade cash flows at entry (purchases negative, premiums received positive)
    capital = 0.0
    fund_vals = []
    opts = []
    put_collateral = sum(-l.qty * l.mult * l.strike for l in legs if l.kind == "put" and l.qty < 0)
    explicit_cash = sum(l.qty for l in legs if l.kind == "cash")
    for l in legs:
        if l.kind == "stock":
            px = float(s0) if not np.isfinite(l.price) else l.price
            shares += l.qty
            capital += l.qty * px
            flows -= l.qty * px
        elif l.kind == "fund":
            nav = np.concatenate([np.ones((n, 1)), letf_from_closes(close, l.L, l.annual_cost, l.cash_rate, s0=s0)],
                                 axis=1)
            px = 1.0 if not np.isfinite(l.price) else l.price
            fund_vals.append(l.qty * px * nav)
            capital += l.qty * px
            flows -= l.qty * px
        elif l.kind in ("call", "put"):
            vol0 = l.iv if iv_fn is None else iv_fn(l, 1.0, l.expiry / days)
            mark0 = float(bs_price(s0, l.strike, l.expiry / days, rate, div, vol0, l.kind))
            px = mark0 if not np.isfinite(l.price) else l.price
            if l.qty > 0 or l.kind == "call":
                # long premium is capital; a covered call's premium lowers the net debit
                capital += l.qty * l.mult * px
            # a cash-secured put's premium is received on top of the collateral (capital = strike x mult)
            flows -= l.qty * l.mult * px
            opts.append(l)
        elif l.kind == "cash":
            pass
    capital += max(explicit_cash, put_collateral)
    cash = np.full(n, capital + flows)       # the capital is deposited, then the trades settle
    V = np.zeros((n, H + 1))
    growth = math.exp(rate / days)

    def opt_marks(t, St):
        tot = np.zeros(n)
        for l in opts:
            if t < l.expiry:
                tau = (l.expiry - t) / days
                vol = l.iv if iv_fn is None else iv_fn(l, St / s0, tau)
                tot += l.qty * l.mult * bs_price(St, l.strike, tau, rate, div, vol, l.kind)
        return tot

    V[:, 0] = shares * S[:, 0] + cash + opt_marks(0, S[:, 0]) + sum(fv[:, 0] for fv in fund_vals)
    for t in range(1, H + 1):
        cash = cash * growth
        St = S[:, t]
        for l in opts:
            if t == l.expiry:
                intr = np.maximum(St - l.strike, 0.0) if l.kind == "call" else np.maximum(l.strike - St, 0.0)
                if l.qty > 0:
                    cash = cash + l.qty * l.mult * intr
                else:
                    q = -l.qty * l.mult
                    itm = intr > 0
                    if l.kind == "call":
                        shares = shares - q * itm
                        cash = cash + q * l.strike * itm
                    else:
                        shares = shares + q * itm
                        cash = cash - q * l.strike * itm
        V[:, t] = shares * St + cash + opt_marks(t, St) + sum(fv[:, t] for fv in fund_vals)
    return V, float(capital)


def position_stats(V: np.ndarray, capital: float, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict:
    """P-measure payoff distribution of a position from its value paths: expected P&L in dollars, quantiles,
    P(loss), expected log growth of the committed capital, and the max drawdown distribution (fraction of the
    running peak of the position's value)."""
    V = np.asarray(V, float)
    pnl = V[:, -1] - capital
    ratio = V[:, -1] / capital
    mdd = max_drawdown(V)
    out = {"capital": capital, "e_pnl": float(pnl.mean()), "e_pnl_se": float(pnl.std(ddof=1) / math.sqrt(len(pnl))),
           "e_ret": float(pnl.mean() / capital), "p_loss": float(np.mean(pnl < 0)),
           "e_log_growth": float(np.mean(np.log(np.maximum(ratio, 1e-300)))) if np.all(ratio > 0) else -math.inf,
           "mdd_mean": float(mdd.mean()), "mdd_median": float(np.median(mdd)), "mdd_q95": float(np.quantile(mdd, 0.95)),
           "p_mdd_gt_20": float(np.mean(mdd > 0.20))}
    for q in qs:
        out[f"pnl_q{int(round(q * 100)):02d}"] = float(np.quantile(pnl, q))
    return out


# =====================================================================================================
# 6. Kelly sizing
# =====================================================================================================

@dataclass
class KellyResult:
    f: float                 # recommended fraction: fraction x f_star, then caps
    f_star: float            # full-Kelly argmax of E[ln W] on [0, f_hi]
    f_star_se: float         # sampling s.e. of f_star (delta method)
    growth: float            # E[ln W] per bet at f
    growth_se: float
    growth_star: float       # E[ln W] at f_star
    f_gauss: float           # Gaussian approximation m / (s2 + v_m)
    m: float                 # mean excess return per bet
    s2: float                # variance per bet given the parameters (within draws)
    v_m: float               # variance of the mean across parameter draws (or as given)
    n: int
    binding: str             # 'none', 'no_edge', 'domain', 'f_max', 'name_cap', 'premium_cap'
    f_draws: np.ndarray | None = None


def kelly_gaussian(m: float, s2: float, v_m: float = 0.0) -> float:
    """Second-order Kelly fraction m / (s2 + v_m): v_m adds the uncertainty of the mean (same horizon units)."""
    return m / (s2 + v_m)


def uncertainty_draws(R: np.ndarray, v_m: float, n_draws: int, seed=None, moment_match: bool = True) -> np.ndarray:
    """Parameter-uncertainty draws by mean shifts: row j = R + delta_j, delta_j ~ N(0, v_m) ([n_draws, len(R)]).
    moment_match: the shifts are standardized to mean 0 and variance v_m exactly, so the pooled sample keeps
    the mean of R and adds exactly v_m to its variance (removes the noise of a finite number of draws)."""
    rng = np.random.default_rng(seed)
    R = np.asarray(R, float)
    d = rng.standard_normal(n_draws)
    if moment_match and n_draws > 1:
        d = (d - d.mean()) / d.std()
    return R[None, :] + math.sqrt(v_m) * d[:, None]


def _argmax_growth(x: np.ndarray, w: np.ndarray, base: float, f_hi: float):
    """argmax over [0, f_hi] of sum w ln(base + f x) (concave): bisection on the derivative."""
    d = lambda f: float(np.sum(w * x / (base + f * x)))
    if d(0.0) <= 0:
        return 0.0, "no_edge"
    if d(f_hi) >= 0:
        return f_hi, "edge_of_domain"
    lo, hi = 0.0, f_hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if d(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-13:
            break
    return 0.5 * (lo + hi), "none"


def kelly(R, *, weights=None, cash: float = 0.0, fraction: float = 1.0, f_max: float = 1.0,
          name_cap: float | None = None, premium_cap: float | None = None, premium: bool = False,
          v_m: float | None = None) -> KellyResult:
    """f* = argmax_f E[ln(1 + cash + f (R - cash))] over a sample of per-bet returns R (R >= -1), long only,
    f in [0, f_max] (f_max = 1: no margin). R may be 2-D [n_draws, n]: each row simulated under one parameter
    draw; f* then maximizes the predictive (pooled) expectation, and the per-draw optima are reported.
    fraction: fractional Kelly multiple; name_cap: max fraction in one name; premium_cap: max fraction spent
    on option premium (applies when premium=True, R being the option's return on premium).
    Also returns the growth E[ln W] at f with its s.e. (sd(ln W)/sqrt(n_eff)), the delta-method s.e. of f*,
    and the Gaussian approximation m/(s2 + v_m) (v_m: variance of the per-draw means, or as given).
    For 2-D R both s.e. are clustered: rows that are shifts of one sample (uncertainty_draws) use the columns
    as the independent units (with moment_match=False the shifts' own Monte Carlo error is left out); other
    rows use two-way clustering (columns + rows - iid), which includes the error of the finite set of draws.
    v_m given with 1-D R changes only f_gauss: f_star stays the plug-in optimum (use uncertainty_draws)."""
    R = np.asarray(R, float)
    base = 1.0 + cash
    draws, shifts = None, False
    if R.ndim == 2:
        nd, ns = R.shape
        row_m = R.mean(axis=1) - cash
        s2 = float(R.var(axis=1, ddof=1).mean())
        vm = float(row_m.var(ddof=1)) if nd > 1 else 0.0
        x = (R - cash).ravel()
        w = np.full(x.size, 1.0 / x.size)
        draws = R
        dR = R - R[0]
        shifts = bool(np.all(np.abs(dR - dR[:, :1]) <= 1e-9 * (1.0 + float(np.abs(R).max()))))
    else:
        x = R - cash
        w = np.full(x.size, 1.0 / x.size) if weights is None else np.asarray(weights, float) / np.sum(weights)
        s2 = float(np.sum(w * (x - np.sum(w * x)) ** 2))
        vm = 0.0
    if v_m is not None:
        vm = float(v_m)
    m = float(np.sum(w * x))
    xmin = float(x.min())
    f_dom = (base / -xmin) * (1.0 - 1e-9) if xmin < 0 else np.inf
    f_hi = min(f_max, f_dom)
    f_star, why = _argmax_growth(x, w, base, f_hi)
    if why == "edge_of_domain":
        why = "domain" if f_dom <= f_max else "f_max"
    W = base + f_star * x
    psi = x / W
    dpsi = -(x * x) / (W * W)
    n_eff = 1.0 / float(np.sum(w * w))

    def _var_mean(v):
        # review M1 fix: 2-D R is clustered, not iid (pooling n_draws x n values as iid understated f_star_se
        # and growth_se by sqrt(n_draws) or more). Rows that are shifts of one base sample (uncertainty_draws)
        # share it: the columns are the independent units. Other rows (simulated per draw, independent or
        # with common random numbers) also carry the Monte Carlo error of the finite set of draws: two-way
        # clustered variance, columns + rows - iid.
        if draws is not None:
            V = v.reshape(draws.shape)
            var_c = float(np.var(V.mean(axis=0)) / V.shape[1])
            if shifts:
                return var_c
            var_r = float(np.var(V.mean(axis=1)) / V.shape[0])
            return max(var_c + var_r - float(np.var(V) / V.size), var_c, var_r)
        return float(np.sum(w * (v - np.sum(w * v)) ** 2) / n_eff)

    f_se = float(math.sqrt(_var_mean(psi)) / abs(np.sum(w * dpsi))) if f_star > 0 else 0.0
    g_star = float(np.sum(w * np.log(W)))
    f = fraction * f_star
    binding = why
    if f > f_max:
        f, binding = f_max, "f_max"
    if premium and premium_cap is not None and f > premium_cap:
        f, binding = premium_cap, "premium_cap"
    if name_cap is not None and f > name_cap:
        f, binding = name_cap, "name_cap"
    lw = np.log(base + f * x)
    g = float(np.sum(w * lw))
    g_se = float(math.sqrt(_var_mean(lw)))
    f_draws = None
    if draws is not None:
        f_draws = np.array([_argmax_growth(row - cash, np.full(row.size, 1.0 / row.size), base,
                                           min(f_max, (base / -(row - cash).min()) * (1 - 1e-9)
                                               if (row - cash).min() < 0 else f_max))[0] for row in draws])
    return KellyResult(float(f), float(f_star), f_se, g, g_se, g_star, kelly_gaussian(m, s2, vm), m, s2, vm,
                       int(x.size), binding, f_draws)
