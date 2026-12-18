"""theory_letf.py: math and game-theory checks for leveraged-fund F+y policies (research only: nothing here places,
routes, reviews or approves an order; no option data and no option pricing are used anywhere in this module).

Each section of research/fy/docs/THEORY_LETF.md has a numerical check here, with a fixed seed and a stated tolerance,
written to research/fy/results/theory_letf_<name>.csv or .json:

  s1  identity   the daily-reset identity: exact product vs the second- and third-order approximations, path
                 dependence, the fund-beats-L-times-the-index boundary, the zero floor, DEV counts of large days
  s2  growth     g_L, break-even conditions, Merton/Kelly leverage, the sigma x premium x rate grid, the discrete-time
                 check, DEV realized volatility and T-bill rates by decade, the DEV tracking check of actual funds
  s3  spray      basket identity (daily-rebalanced basket of daily-reset funds = L x the rebalanced basket), the excess
                 growth rate under weekly / monthly / no rebalancing, DEV correlations, fractional Kelly under
                 estimation error, the drawdown law, growth above 2x Kelly
  s4  exits      Wald's identity for the fund, take-profit and stop exits vs time-matched exits on GBM, AR(1) reversal,
                 OU-level reversion, AR(1) momentum, GARCH(1,1), Merton-jump and regime-switching paths for L = 1, 2, 3;
                 OU formulas (Bertram cycle time, exit odds, exit time); fund take-profit -> underlying move; two-barrier
                 odds before T with the Broadie-Glasserman-Kou correction
  s5  timing     trend, volatility and Kelly filters vs buy-and-hold and vs a time-matched random control on synthetic
                 paths; DEV realized volatility above vs below the 200-day average and by VIX tercile; years needed
  s6  meanrev    reversal arithmetic under AR(1) returns (synthetic only)
  s7  flows      closing rebalancing flow L(L-1) x R x AUM against dollar volume (current descriptive inputs only)
  s8  power      expected maximum Sharpe (DSR), PBO under the null, SPA size, Lo and Newey-West standard errors,
                 power tables for episodic and always-on rules, DEV episode counts
  s9  regimes    DEV cut points: VIX terciles (1990-2018), realized-volatility terciles, trend state, rate regimes

Pre-registration hygiene (strict). REAL data enters only through `load_dev` / `load_fred_dev`, which refuse any row
after 2018-12-31, and only descriptive inputs are computed from it: realized volatility, T-bill rates, correlations,
VIX levels, frequencies of large daily moves, and the tracking error of actual funds against the synthetic identity
(slope, intercept-implied carry, RMS error, counts of large errors). No return, growth, Sharpe, drawdown or terminal
wealth of any rule, buy-and-hold included, is computed on real data. Section 7 reads current fund assets and current
dollar volume (descriptive inputs, not performance). Synthetic paths: anything.

Run (edge venv, isolated; heavy sections at nice 19, one process):
  PY="/home/user/.venv-edge/bin/python -I"
  $PY research/fy/code/theory_letf.py download          # DEV-only Yahoo download (end 2018-12-31), batched, paused
  $PY research/fy/code/theory_letf.py all [--quick]     # every section; or any of s1 ... s9
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import integrate, optimize, signal, special, stats

HERE = os.path.dirname(os.path.abspath(__file__))
FY = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(FY))
RESULTS = os.path.join(FY, "results")
DEV_DIR = os.path.join(REPO, "data", "raw", "theory_letf", "yahoo_dev")   # git-ignored; DEV-dated rows only
CUR_DIR = os.path.join(REPO, "data", "raw", "theory_letf", "current")     # git-ignored; s7 descriptive inputs
FRED_DIR = os.path.join(REPO, "data", "raw", "edge", "fred")             # read only (written by research/edge)
OPTHIST = os.path.join(REPO, "data", "raw", "opthist", "prices")         # read only (written by research/fy prices)

SEED = 20261218
TD = 252                                   # sessions per year
DT = 1.0 / TD
BGK = 0.5825971579390106                   # -zeta(1/2) / sqrt(2 pi): Broadie-Glasserman-Kou barrier shift
EULER = 0.5772156649015329
DEV_START, DEV_END = pd.Timestamp("1986-01-02"), pd.Timestamp("2018-12-31")
VIX_DEV_START = pd.Timestamp("1990-01-02")
HO_START, HO_END = pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27")
UA = "research-script/1.0"

# cost assumptions of the synthetic funds (annual, decimal); s2 reports the DEV tracking check that informs them
COST = {"spread": 0.005, "er_lev": 0.0090, "er_1x": 0.0009}
# the synthetic market of sections 4-5: arithmetic drift (dividends included), volatility, T-bill rate
MKT = {"mu": 0.08, "sigma": 0.18, "r": 0.03}

# =====================================================================================================================
# 0. Shared arithmetic of daily-reset funds
# =====================================================================================================================


def borrow_units(L: float) -> float:
    """Notional on which a daily-reset fund pays the financing spread s: L - 1 for a bull fund (the borrowed part),
    |L| for an inverse fund (the short swap notional), 0 for 0 <= L <= 1."""
    if L > 1:
        return L - 1.0
    if L < 0:
        return -float(L)
    return 0.0


def default_er(L: float) -> float:
    return 0.0 if L == 0 else (COST["er_1x"] if L == 1 else COST["er_lev"])


def fund_returns(R, L: float, rf_d=0.0, spread: float = 0.0, er: float = 0.0, dt: float = DT, floor: bool = True):
    """Daily simple returns of a daily-reset fund: F = rf + L (R - rf) - (b(L) s + ER) dt, floored at -1 (net assets
    cannot go below zero, and a fund at zero stays there). R is the index's daily TOTAL return, rf the T-bill return
    for the day, s the financing spread, ER the expense ratio (both annual). For L > 1 this is Avellaneda & Zhang's
    eq. (1), R^L = L R - ((L - 1) r + f) dt, with the spread added."""
    R = np.asarray(R, float)
    F = rf_d + L * (R - rf_d) - (borrow_units(L) * spread + er) * dt
    return np.maximum(F, -1.0) if floor else F


def log_growth_exact(R, L: float, rf_d=0.0, spread: float = 0.0, er: float = 0.0, dt: float = DT, axis: int = -1):
    """log(V_T / V_0) of the exact discrete product prod(1 + F_t); -inf once the fund has hit zero."""
    F = fund_returns(R, L, rf_d, spread, er, dt)
    with np.errstate(divide="ignore"):
        return np.log1p(F).sum(axis=axis)


def log_growth_approx(R, L: float, rf_d=0.0, spread: float = 0.0, er: float = 0.0, dt: float = DT, order: int = 2,
                      axis: int = -1):
    """The identity: log(V_T/V_0) = L log(S_T/S_0) - (L^2 - L)/2 sum R^2 [+ (L^3 - L)/3 sum R^3 - L a sum R]
    [- (L^4 - L)/4 sum R^4 + L^2 sum a R^2 - sum a^2 / 2] + sum a, with a_t = (1 - L) rf_t - (b(L) s + ER) dt
    (order 2, 3 or 4 in the daily return, counting a as order 2 since it is O(dt); from the Taylor series of
    log(1 + L R + a) - L log(1 + R). The order-4 R^4 term carries the main bias at high volatility because
    E[R^4] = 3 sigma^4 dt^2 > 0)."""
    R = np.asarray(R, float)
    a = np.broadcast_to((1.0 - L) * np.asarray(rf_d, float) - (borrow_units(L) * spread + er) * dt, R.shape)
    out = L * np.log1p(R).sum(axis=axis) - 0.5 * (L * L - L) * (R * R).sum(axis=axis) + a.sum(axis=axis)
    if order >= 3:
        out = out + (L ** 3 - L) / 3.0 * (R ** 3).sum(axis=axis) - L * (a * R).sum(axis=axis)
    if order >= 4:
        out = out - (L ** 4 - L) / 4.0 * (R ** 4).sum(axis=axis) + L * L * (a * R * R).sum(axis=axis) \
            - 0.5 * (a * a).sum(axis=axis)
    return out


def log_growth_continuous(logS: np.ndarray, L: float, sigma: float, T: float, r: float = 0.0, spread: float = 0.0,
                          er: float = 0.0):
    """Avellaneda-Zhang eq. (10) with constant volatility: L log(S_T/S_0) - (L^2 - L)/2 sigma^2 T
    + ((1 - L) r - b(L) s - ER) T."""
    return L * logS - 0.5 * (L * L - L) * sigma ** 2 * T + ((1.0 - L) * r - borrow_units(L) * spread - er) * T


def growth_rate(L: float, mu: float, sigma: float, r: float, spread: float = COST["spread"], er=None) -> float:
    """Continuous-time growth of log NAV per year: g_L = r + L (mu - r) - L^2 sigma^2 / 2 - b(L) s - ER, with mu the
    arithmetic drift of the index's total return. L = 0 is cash."""
    er = default_er(L) if er is None else er
    if L == 0:
        return r
    return r + L * (mu - r) - 0.5 * L * L * sigma ** 2 - borrow_units(L) * spread - er


def kelly_leverage(mu: float, sigma: float, r: float, spread: float = 0.0) -> float:
    """argmax over L >= 0 of r + L (mu - r) - L^2 sigma^2/2 - max(L - 1, 0) s (expense ratio ignored): (mu - r)/sigma^2
    when that is <= 1, (mu - r - s)/sigma^2 when that is >= 1, else 1 (the kink where borrowing starts)."""
    x = (mu - r) / sigma ** 2
    if x <= 1.0:
        return max(x, 0.0)
    y = (mu - r - spread) / sigma ** 2
    return max(y, 1.0)


def breakeven_vs_1x(L: float, sigma: float, spread: float = COST["spread"], er_L: float = COST["er_lev"],
                    er_1: float = COST["er_1x"]) -> float:
    """Smallest premium mu - r at which g_L >= g_1 (L > 1): (L + 1) sigma^2/2 + s + (ER_L - ER_1)/(L - 1)."""
    return 0.5 * (L + 1) * sigma ** 2 + spread + (er_L - er_1) / (L - 1)


def breakeven_vs_cash(L: float, sigma: float, spread: float = COST["spread"], er=None) -> float:
    """Smallest premium mu - r at which g_L >= r (L > 0): L sigma^2/2 + (b(L) s + ER)/L."""
    er = default_er(L) if er is None else er
    return 0.5 * L * sigma ** 2 + (borrow_units(L) * spread + er) / L


def zero_growth_vol(L: float, premium: float, spread: float = COST["spread"], er=None) -> float:
    """Volatility above which a fund with leverage L grows slower than cash: sigma^2 < 2 (L prem - b s - ER) / L^2."""
    er = default_er(L) if er is None else er
    num = 2.0 * (L * premium - borrow_units(L) * spread - er) / (L * L)
    return math.sqrt(num) if num > 0 else 0.0


def fund_cost(L: float, spread: float = COST["spread"]) -> float:
    """Annual cost of one unit of wealth in the L-fund beyond T-bill financing: b(L) s + ER (cash: 0)."""
    return 0.0 if L == 0 else borrow_units(L) * spread + default_er(L)


def cheapest_mix(e: float, Ls=(0, 1, 2, 3), spread: float = COST["spread"]) -> dict:
    """Cheapest long-only mix of cash and L-funds (weights summing to 1, no margin) that holds exposure e: the lower
    convex hull of cost against leverage, found over all two-fund mixes L_i <= e <= L_j. Rebalanced daily the mix has
    the daily exposure e of a daily-reset fund; rebalanced monthly it drifts a little between rebalances."""
    best = None
    for i, a in enumerate(Ls):
        for b in Ls[i:]:
            if not (a <= e <= b):
                continue
            wb = 0.0 if b == a else (e - a) / (b - a)
            c = (1 - wb) * fund_cost(a, spread) + wb * fund_cost(b, spread)
            if best is None or c < best["cost"] - 1e-15:
                best = {"cost": c, "lo": a, "hi": b, "w_hi": wb}
    return best


def fund_mix_table(sigmas=(0.10, 0.1326, 0.15, 0.1808, 0.20, 0.25, 0.2806, 0.30, 0.40), premiums=(0.03, 0.05, 0.07),
                   r: float = MKT["r"]) -> pd.DataFrame:
    """Growth-optimal exposure in [0, 3] held through the cheapest fund mix (no margin), against holding one fund at
    weight 1, at ASSUMED premiums (formula; sigma 0.1326 / 0.1808 / 0.2806 are the DEV S&P 500 volatilities above the
    200-day average, overall and below it). growth(e) = r + e p - e^2 sigma^2 / 2 - cost(e)."""
    rows = []
    for sg in sigmas:
        for p in premiums:
            g = lambda e: r + e * p - 0.5 * e * e * sg * sg - cheapest_mix(e)["cost"]      # noqa: E731
            grid = np.linspace(0.0, 3.0, 3001)
            gv = np.array([g(e) for e in grid])
            k = int(np.argmax(gv))
            mix = cheapest_mix(float(grid[k]))
            row = {"sigma": sg, "premium": p, "r": r, "best_exposure": float(grid[k]), "best_growth": float(gv[k]),
                   "mix_lo_L": mix["lo"], "mix_hi_L": mix["hi"], "mix_w_hi": mix["w_hi"]}
            for L in (1, 2, 3):
                row[f"growth_{L}x_at_weight_1"] = growth_rate(L, r + p, sg, r)
            row["gain_vs_best_single_fund"] = row["best_growth"] - max(row[f"growth_{L}x_at_weight_1"] for L in (1, 2, 3))
            rows.append(row)
    return pd.DataFrame(rows)


def fund_mix_mc(sigma: float = 0.1808, premium: float = 0.05, r: float = MKT["r"], e: float = 2.0, years: int = 20,
                n_paths: int = 2000, seed: int = SEED + 21, ks=(1, 5, 21, 63, None)) -> pd.DataFrame:
    """Daily-GBM Monte Carlo of exposure e held two ways: the single daily-reset fund L = e at weight 1, and the
    cheapest two-fund mix (cheapest_mix: 1x and 3x for e = 2) rebalanced back to its weights every k sessions (None =
    never). Rebalanced daily, the mix's daily return is exactly the e-fund's plus w (ER_lev - ER_1x) dt (same exposure,
    same financing, lower expense ratio per unit of exposure). Rows: growth per year (mean log wealth / years) with its
    Monte Carlo SE, the continuous formula r + e p - e^2 sigma^2 / 2 - cost(e), and the paired difference against the
    single fund on the same paths."""
    rng = np.random.default_rng(seed)
    n = int(years * TD)
    rf_d = math.expm1(r * DT)
    R = np.expm1((r + premium - 0.5 * sigma ** 2) * DT + sigma * math.sqrt(DT) * rng.standard_normal((n_paths, n)))
    mix = cheapest_mix(e)
    lo, hi, w = mix["lo"], mix["hi"], mix["w_hi"]

    def fr(L):
        return np.full_like(R, rf_d) if L == 0 else fund_returns(R, L, rf_d, COST["spread"], default_er(L))
    single = np.log1p(fr(e)).sum(axis=1) / years
    Rf = np.stack([fr(lo), fr(hi)], axis=2)
    del R
    rows = [{"holding": f"{e:g}x fund at weight 1", "rebalance_every": np.nan, "growth": float(single.mean()),
             "se": float(single.std(ddof=1) / math.sqrt(n_paths)),
             "formula": growth_rate(e, r + premium, sigma, r), "diff_vs_single": 0.0, "se_diff": 0.0}]
    for k in ks:
        g = basket_log_growth(Rf, [1.0 - w, w], k) / years
        d = g - single
        rows.append({"holding": f"{1 - w:.2f} x {lo:g}x + {w:.2f} x {hi:g}x", "rebalance_every": np.nan if k is None
                     else k, "growth": float(g.mean()), "se": float(g.std(ddof=1) / math.sqrt(n_paths)),
                     "formula": r + e * premium - 0.5 * e * e * sigma ** 2 - mix["cost"] if k == 1 else np.nan,
                     "diff_vs_single": float(d.mean()), "se_diff": float(d.std(ddof=1) / math.sqrt(n_paths))})
    out = pd.DataFrame(rows)
    out["sigma"], out["premium"], out["r"], out["exposure"] = sigma, premium, r, e
    out["cost_gap_formula"] = fund_cost(e) - mix["cost"]
    return out


def gh_expect(fn, m: float, s: float, n: int = 40) -> float:
    """E[fn(X)] for X ~ N(m, s^2) by Gauss-Hermite quadrature (40 nodes reach about 8.1 SD; more nodes would sample
    the tail where a floored fund is at zero, which makes the exact expected log minus infinity: see s1 wipe-out)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return float(np.sum(w * fn(m + s * x)) / math.sqrt(2.0 * math.pi))


def discrete_growth(L: float, mu: float, sigma: float, r: float, spread: float = COST["spread"], er=None) -> float:
    """Exact growth per year of the daily-reset fund under daily GBM: 252 E[log(1 + F)] with log(1 + R) ~
    N((mu - sigma^2/2) dt, sigma^2 dt) and a T-bill return of exp(r dt) - 1 a day."""
    er = default_er(L) if er is None else er
    rf_d = math.expm1(r * DT)
    m, s = (mu - 0.5 * sigma ** 2) * DT, sigma * math.sqrt(DT)

    def fn(x):
        F = rf_d + L * (np.expm1(x) - rf_d) - (borrow_units(L) * spread + er) * DT
        return np.log1p(np.maximum(F, -1 + 1e-12))
    return TD * gh_expect(fn, m, s)


def p_up_inf(a: float, b: float, nu: float, s: float) -> float:
    """P(X reaches +a before -b), X_t = nu t + s W_t, X_0 = 0 (scale function): (1 - e^{2 nu b/s^2}) /
    (e^{-2 nu a/s^2} - e^{2 nu b/s^2}); b/(a + b) when nu = 0."""
    if not (a > 0 and b > 0 and s > 0):
        raise ValueError("need a > 0, b > 0, s > 0")
    c = 2.0 * nu / s ** 2
    if abs(c * (a + b)) < 1e-12:
        return b / (a + b)
    c = max(min(c, 600.0 / (a + b)), -600.0 / (a + b))
    return math.expm1(-c * b) / math.expm1(-c * (a + b))


def two_barrier(a: float, b: float, nu: float, s: float, T: float = math.inf, n_terms: int = 2000) -> dict:
    """First passage of X_t = nu t + s W_t from 0 to the band (-b, a) by time T: P(up first), P(down first),
    P(neither), E[min(tau, T)]. Infinite horizon by the scale function and Wald's identity; finite horizon by
    subtracting the tails of the eigenfunction series of the process killed at both levels (Cox and Miller 1965). The
    same algebra as research/levered/code/engine.py fp_two_barrier, re-derived and re-implemented here."""
    if not (a > 0 and b > 0 and s > 0):
        raise ValueError("need a > 0, b > 0, s > 0")
    Lw, y0, s2 = a + b, b, s * s
    c = nu / s2
    c = max(min(c, 300.0 / Lw), -300.0 / Lw)
    if abs(2 * c * Lw) < 1e-10:
        pu, et = y0 / Lw, y0 * (Lw - y0) / s2
    else:
        pu = math.expm1(-2 * c * y0) / math.expm1(-2 * c * Lw)
        et = (Lw * pu - y0) / nu
    if not math.isfinite(T):
        return {"p_up": pu, "p_dn": 1 - pu, "p_none": 0.0, "e_tau": et}
    if T <= 0:
        return {"p_up": 0.0, "p_dn": 0.0, "p_none": 1.0, "e_tau": 0.0}
    nn = np.arange(1, n_terms + 1, dtype=float)
    kn = nn * math.pi / Lw
    kap = s2 * kn * kn / 2.0 + nu * nu / (2.0 * s2)
    sn = np.sin(kn * y0)
    dec = np.exp(-kap * T) / kap
    sgn = np.where(nn % 2 == 1, 1.0, -1.0)
    tail_up = (s2 / Lw) * math.exp(c * (Lw - y0)) * float(np.sum(kn * sgn * sn * dec))
    tail_dn = (s2 / Lw) * math.exp(-c * y0) * float(np.sum(kn * sn * dec))
    A = math.exp(-c * y0) * (2.0 / Lw) * sn * kn * (1.0 + sgn * math.exp(c * Lw)) / (c * c + kn * kn)
    tail_s = float(np.sum(A * dec))
    p1 = min(max(pu - tail_up, 0.0), 1.0)
    p2 = min(max((1 - pu) - tail_dn, 0.0), 1.0)
    return {"p_up": p1, "p_dn": p2, "p_none": max(0.0, 1 - p1 - p2), "e_tau": max(0.0, et - tail_s)}


def fp_min_cdf(d: float, nu: float, s: float, T: float) -> float:
    """P(min_{t <= T} X_t <= -d) for X = nu t + s W, d > 0 (inverse-Gaussian first passage)."""
    if T <= 0:
        return 0.0
    st = s * math.sqrt(T)
    return float(stats.norm.cdf((-d - nu * T) / st) + math.exp(min(-2 * nu * d / s ** 2, 700.0))
                 * stats.norm.cdf((-d + nu * T) / st))

# =====================================================================================================================
# DEV-only real data
# =====================================================================================================================


YAHOO = {
    "index": ["^GSPC", "^SP500TR", "^NDX", "^XNDX", "^IXIC", "^DJI", "^RUT", "^SOX", "^VIX", "^VXN", "^VIX3M",
              "^IRX", "^TNX"],
    "etf": ["SPY", "QQQ", "DIA", "IWM", "SMH", "SOXX", "IYW", "VGT", "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI",
            "XLB", "XLU"],
    "letf": ["SSO", "SDS", "UPRO", "SPXU", "SPXL", "SPXS", "QLD", "QID", "TQQQ", "SQQQ", "DDM", "DXD", "UDOW",
             "SDOW", "UWM", "TWM", "TNA", "TZA", "URTY", "SOXL", "SOXS", "USD", "TECL", "TECS", "ROM"],
    "ai": ["NVDA", "AMD", "INTC", "AVGO", "QCOM", "MRVL", "TSM", "MU", "WDC", "STX", "AMKR", "ASML", "AMAT", "LRCX",
           "KLAC", "TER", "MPWR", "SNPS", "CDNS", "ANET", "CSCO", "CIEN", "GLW", "APH", "NTAP", "MSFT", "GOOGL",
           "AMZN", "META", "AAPL", "ORCL", "IBM", "TSLA", "NOW", "CRM", "ADBE", "INTU", "EQIX", "DLR", "ETN"],
}
INDEX_SET = ["^GSPC", "^NDX", "^IXIC", "^DJI", "^RUT", "^SOX"]
SEMI_AI = ["NVDA", "AMD", "INTC", "AVGO", "QCOM", "MRVL", "TSM", "MU", "AMAT", "LRCX", "KLAC", "TER", "MPWR", "ASML"]
PLATFORM_AI = ["MSFT", "GOOGL", "AMZN", "META", "AAPL", "ORCL", "IBM", "CRM", "ADBE", "INTU", "NOW"]


def _fname(sym: str) -> str:
    return ("IDX_" + sym[1:] if sym.startswith("^") else sym).replace(".", "_") + ".parquet"


class DevOnlyError(RuntimeError):
    """A real-data row dated after DEV_END reached a computation."""


def dev_only(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Truncate to dates <= 2018-12-31 and assert it (the single gate every real-data loader passes through)."""
    d = pd.to_datetime(df[col])
    out = df.loc[d <= DEV_END].copy()
    if len(out) and pd.to_datetime(out[col]).max() > DEV_END:
        raise DevOnlyError("row after DEV_END")
    return out


def _in_yahoo_window(now=None) -> bool:
    now = pd.Timestamp.now(tz="America/New_York") if now is None else now
    hm = now.hour * 60 + now.minute
    return any(a <= hm <= b for a, b in ((360, 440), (885, 945), (1000, 1070), (1100, 1135)))


def download_dev(groups=("index", "etf", "letf", "ai"), batch: int = 12, pause: float = 8.0,
                 out_dir: str = DEV_DIR, start: str = "1985-01-01") -> dict:
    """Yahoo daily bars through 2018-12-31 only (yfinance's end is exclusive), saved per symbol. Refuses to run inside
    the production Yahoo windows (New York 06:00-07:20, 14:45-15:45, 16:40-17:50, 18:20-18:55)."""
    import yfinance as yf
    if _in_yahoo_window():
        raise SystemExit("production Yahoo window: not downloading")
    os.makedirs(out_dir, exist_ok=True)
    syms = [s for g in groups for s in YAHOO[g]]
    todo = [s for s in syms if not os.path.exists(os.path.join(out_dir, _fname(s)))]
    saved, missing = [], []
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        raw = yf.download(chunk, start=start, end="2019-01-01", auto_adjust=False, actions=False,
                          group_by="ticker", threads=False, progress=False, timeout=30)
        for s in chunk:
            try:
                sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                missing.append(s)
                continue
            sub = sub.dropna(how="all")
            if sub.empty or sub["Close"].notna().sum() == 0:
                missing.append(s)
                continue
            df = sub.reset_index().rename(columns={"Date": "date", "Open": "open", "High": "high", "Low": "low",
                                                   "Close": "close", "Adj Close": "adj_close", "Volume": "volume"})
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
            df = dev_only(df[["date", "open", "high", "low", "close", "adj_close", "volume"]])
            df.to_parquet(os.path.join(out_dir, _fname(s)), index=False)
            saved.append(s)
        print(f"  batch {i // batch + 1}: saved {len(saved)}, missing {missing}", flush=True)
        time.sleep(pause)
    man = {"generated_utc": pd.Timestamp.now(tz="UTC").isoformat(), "end_inclusive": str(DEV_END.date()),
           "saved_this_run": saved, "missing": missing,
           "files": sorted(f for f in os.listdir(out_dir) if f.endswith(".parquet"))}
    with open(os.path.join(out_dir, "_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    return man


def load_dev(sym: str, field: str = "adj_close", start=None) -> pd.Series:
    """One DEV-dated Yahoo series; index = date. Raises DevOnlyError if the file holds any row after 2018-12-31.
    Index levels (^...) use `close` (Yahoo's adj_close equals close for an index)."""
    df = pd.read_parquet(os.path.join(DEV_DIR, _fname(sym)))
    if pd.to_datetime(df["date"]).max() > DEV_END:
        raise DevOnlyError(f"{sym}: file holds rows after DEV_END")
    df = dev_only(df)
    s = df.set_index(pd.to_datetime(df["date"]))[field].astype(float).dropna()
    if field != "volume":
        s = s[s > 0]
    if start is not None:
        s = s[s.index >= pd.Timestamp(start)]
    return s


def load_fred_dev(series: str) -> pd.Series:
    """A cached FRED series (research/edge's download, read only), truncated to DEV dates."""
    df = pd.read_csv(os.path.join(FRED_DIR, f"{series}.csv"))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = dev_only(df.dropna())
    return df.set_index("date")["value"]


def tbill_cc_dev() -> pd.Series:
    """DTB3 (3-month T-bill, bank-discount, percent) as a continuously compounded annual rate, DEV dates only:
    r_cc = -ln(1 - d 91/360) 365/91."""
    d = load_fred_dev("DTB3") / 100.0
    return -np.log(1.0 - d * 91.0 / 360.0) * 365.0 / 91.0


def daily_returns(s: pd.Series, start=DEV_START) -> pd.Series:
    r = s.pct_change().dropna()
    return r[r.index >= pd.Timestamp(start)]


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return str(o)


def write_json(name: str, obj, out_dir: str = RESULTS) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"theory_letf_{name}.json")
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=_json_default)
    return p


def write_csv(name: str, df: pd.DataFrame, out_dir: str = RESULTS) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"theory_letf_{name}.csv")
    df.to_csv(p, index=False, float_format="%.10g")
    return p


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "pass": bool(ok), "detail": detail}

# =====================================================================================================================
# Synthetic index models (sections 3-6)
# =====================================================================================================================


MODELS = ("gbm", "ar_neg", "ou_level", "ar_pos", "garch", "merton", "regime")
MODEL_PARAMS = {
    "ar_neg": {"phi": -0.08},
    "ar_pos": {"phi": 0.08},
    "ou_level": {"half_life": 10.0, "share": 0.30},
    "garch": {"alpha": 0.09, "beta": 0.89},
    "merton": {"lam": 2.0, "muJ": -0.05, "dJ": 0.05},
    "regime": {"mu": (0.14, -0.10), "sigma": (0.12, 0.30), "p01": 1.0 / 250.0, "p10": 1.0 / 60.0},
}


def simulate_index(model: str, rng, n_paths: int, n_days: int, mu: float = MKT["mu"], sigma: float = MKT["sigma"],
                   burn: int = 300, params: dict | None = None) -> tuple:
    """Daily simple returns R (n_paths x n_days) of a synthetic index with arithmetic drift about mu (dividends
    included) and daily variance about sigma^2 dt, plus an info dict (conditional variance for GARCH, the state for
    the regime model, the jump count for Merton).

      gbm       log returns N((mu - sigma^2/2) dt, sigma^2 dt), iid
      ar_neg    AR(1) log returns, phi = -0.08 (day-to-day reversal), same daily variance
      ar_pos    AR(1) log returns, phi = +0.08 (day-to-day momentum)
      ou_level  log price = random walk + OU deviation (half-life 10 sessions, 30% of the daily variance): multi-day
                mean reversion
      garch     GARCH(1,1), alpha 0.09, beta 0.89, unconditional variance sigma^2 dt; log r = mu dt - h/2 + sqrt(h) z
                (so E[simple return | h] = mu dt: the premium does not rise with volatility)
      merton    diffusion + Poisson jumps (2 a year, log size N(-0.05, 0.05^2)); total variance sigma^2; mean mu
      regime    two-state Markov switching: calm (14%, 12%) and turbulent (-10%, 30%); daily switch probabilities 1/250
                (calm -> turbulent) and 1/60 (turbulent -> calm); its unconditional moments differ slightly from
                (mu, sigma): about 9.4% and 17%
    """
    p = dict(MODEL_PARAMS.get(model, {}))
    p.update(params or {})
    sd = sigma * math.sqrt(DT)
    m = (mu - 0.5 * sigma ** 2) * DT
    info = {}
    if model == "gbm":
        x = m + sd * rng.standard_normal((n_paths, n_days))
    elif model in ("ar_neg", "ar_pos"):
        phi = p["phi"]
        e = sd * math.sqrt(1 - phi ** 2) * rng.standard_normal((n_paths, n_days + burn))
        dev = signal.lfilter([1.0], [1.0, -phi], e, axis=1)[:, burn:]
        x = m + dev
        info["phi"] = phi
    elif model == "ou_level":
        phi = 0.5 ** (1.0 / p["half_life"])
        var_dx = p["share"] * sd ** 2                       # variance of the daily change of the OU deviation
        v_x = var_dx / (2.0 * (1.0 - phi))                  # stationary variance of the deviation
        s_eta = math.sqrt(v_x * (1 - phi ** 2))
        eta = s_eta * rng.standard_normal((n_paths, n_days + burn + 1))
        X = signal.lfilter([1.0], [1.0, -phi], eta, axis=1)[:, burn:]
        w = math.sqrt((1 - p["share"]) * sd ** 2) * rng.standard_normal((n_paths, n_days))
        x = m + w + np.diff(X, axis=1)
        info.update(phi=phi, v_x=v_x)
    elif model == "garch":
        a, b = p["alpha"], p["beta"]
        hbar = sd ** 2
        om = hbar * (1 - a - b)
        h = np.full(n_paths, hbar)
        eps = np.zeros(n_paths)
        x = np.empty((n_paths, n_days))
        H = np.empty((n_paths, n_days))
        for t in range(n_days + burn):
            h = om + a * eps ** 2 + b * h if t > 0 else h
            eps = np.sqrt(h) * rng.standard_normal(n_paths)
            if t >= burn:
                x[:, t - burn] = mu * DT - 0.5 * h + eps
                H[:, t - burn] = h
        info["h"] = H
    elif model == "merton":
        lam, muJ, dJ = p["lam"], p["muJ"], p["dJ"]
        sD2 = sigma ** 2 - lam * (muJ ** 2 + dJ ** 2)
        if sD2 <= 0:
            raise ValueError("jumps carry more than the total variance")
        kappa = math.exp(muJ + 0.5 * dJ ** 2) - 1.0
        nj = rng.poisson(lam * DT, (n_paths, n_days))
        J = nj * muJ + np.sqrt(nj) * dJ * rng.standard_normal((n_paths, n_days))
        x = (mu - 0.5 * sD2 - lam * kappa) * DT + math.sqrt(sD2 * DT) * rng.standard_normal((n_paths, n_days)) + J
        info.update(nj=nj, sigma_d=math.sqrt(sD2))
    elif model == "regime":
        mus, sigs = np.array(p["mu"]), np.array(p["sigma"])
        p01, p10 = p["p01"], p["p10"]
        pi1 = p01 / (p01 + p10)
        st = (rng.random(n_paths) < pi1).astype(np.int8)
        S = np.empty((n_paths, n_days), np.int8)
        u = rng.random((n_paths, n_days))
        for t in range(n_days):
            sw = u[:, t] < np.where(st == 0, p01, p10)
            st = np.where(sw, 1 - st, st).astype(np.int8)
            S[:, t] = st
        x = (mus[S] - 0.5 * sigs[S] ** 2) * DT + sigs[S] * math.sqrt(DT) * rng.standard_normal((n_paths, n_days))
        info["state"] = S
    else:
        raise ValueError(model)
    return np.expm1(x), info


def ewma_var(R: np.ndarray, lam: float = 0.94, v0: float | None = None) -> np.ndarray:
    """EWMA of squared daily returns along axis 1 (RiskMetrics): v_t = lam v_{t-1} + (1 - lam) R_t^2."""
    v0 = float(np.mean(R[:, :20] ** 2)) if v0 is None else v0
    zi = np.full((R.shape[0], 1), lam * v0)
    out, _ = signal.lfilter([1.0 - lam], [1.0, -lam], R * R, axis=1, zi=zi)
    return out


def sma_last(P: np.ndarray, n: int) -> np.ndarray:
    """Trailing n-session simple moving average along axis 1 (NaN for the first n - 1 sessions)."""
    c = np.cumsum(P, axis=1)
    out = np.full_like(P, np.nan)
    out[:, n - 1:] = (c[:, n - 1:] - np.concatenate([np.zeros((P.shape[0], 1)), c[:, :-n]], axis=1)) / n
    return out

# =====================================================================================================================
# Section 1: the daily-reset identity
# =====================================================================================================================


def path_demo(Ls=(2, 3, -1, -2, -3), r: float = 0.0) -> pd.DataFrame:
    """Deterministic paths: a steady trend, a steady fall, a chop that returns the index to its start every two days
    (+10%, -9.09%), and one 1987-like day (-20.47%). Fund vs L x the index's cumulative return, costs zero."""
    paths = {"trend_up_10x1pct": np.full(10, 0.01), "trend_down_10x1pct": np.full(10, -0.01),
             "chop_flat_5x(+10%,-9.09%)": np.tile([0.10, -1.0 / 11.0], 5),
             "chop_up_5x(+10%,-8%)": np.tile([0.10, -0.08], 5), "one_day_-20.47pct": np.array([-0.2047])}
    rows = []
    for name, R in paths.items():
        X = float(np.prod(1 + R) - 1)
        for L in Ls:
            V = float(np.prod(np.maximum(1 + L * R, 0.0)) - 1)
            rows.append({"path": name, "L": L, "index_return": X, "fund_return": V, "L_x_index": L * X,
                         "fund_minus_L_x_index": V - L * X, "sum_R2": float(np.sum(R * R)),
                         "drag_term_(L2-L)/2*sumR2": 0.5 * (L * L - L) * float(np.sum(R * R))})
    return pd.DataFrame(rows)


def rv_boundary(X, L: float, carry_log: float = 0.0):
    """Realized variance sum R^2 at which a daily-reset fund ties L times the index's cumulative return X
    (second-order identity): RV* = 2 [L log(1 + X) + C - log(1 + L X)] / (L^2 - L), C the summed log carry. The fund
    beats L x the index when RV < RV*; when 1 + L X <= 0 the fund (always >= 0) beats it at any RV (RV* = inf)."""
    X = np.asarray(X, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lx = np.where(1 + L * X > 0, np.log(np.maximum(1 + L * X, 1e-300)), -np.inf)
        out = 2.0 * (L * np.log1p(X) + carry_log - lx) / (L * L - L)
    return np.where(1 + L * X > 0, out, np.inf)


def p_daily_wipeout(L: float, sigma: float, mu: float = 0.08, dist: str = "normal", df: float = 3.0) -> float:
    """P(one day's index return R makes 1 + L R <= 0): R <= -1/L (bull) or R >= 1/|L| (inverse), with
    log(1 + R) ~ (mu - sigma^2/2) dt + sigma sqrt(dt) Z, Z normal or Student-t(df) scaled to unit variance."""
    m, s = (mu - 0.5 * sigma ** 2) * DT, sigma * math.sqrt(DT)
    if L > 1:
        z = (math.log(1 - 1.0 / L) - m) / s
        side = "lo"
    elif L < 0:
        z = (math.log(1 + 1.0 / abs(L)) - m) / s
        side = "hi"
    else:
        return 0.0
    if dist == "normal":
        return float(stats.norm.cdf(z) if side == "lo" else stats.norm.sf(z))
    k = math.sqrt(df / (df - 2.0))                           # Student-t scaled to unit variance
    return float(stats.t.cdf(z * k, df) if side == "lo" else stats.t.sf(z * k, df))


def s1_identity_mc(n_paths: int = 20_000, n_days: int = 252, sigmas=(0.15, 0.25, 0.40, 0.60), mu: float = 0.08,
                   Ls=(2, 3, -1, -2, -3), r: float = 0.03, spread: float = COST["spread"], er: float = COST["er_lev"],
                   seed: int = SEED + 10) -> pd.DataFrame:
    """GBM paths over one year: error of the order-2 and order-3 identities (realized sum R^2, sum R^3) and of the
    continuous formula (sigma^2 T) against the exact product; agreement of the 'fund beats L x the index'
    classification from the identity with the exact outcome; P(fund beats L x the index)."""
    rng = np.random.default_rng(seed)
    rf_d = math.expm1(r * DT)
    rows = []
    for sg in sigmas:
        R = np.expm1((mu - 0.5 * sg ** 2) * DT + sg * math.sqrt(DT) * rng.standard_normal((n_paths, n_days)))
        logS = np.log1p(R).sum(1)
        X = np.expm1(logS)
        for L in Ls:
            ex = log_growth_exact(R, L, rf_d, spread, er)
            a2 = log_growth_approx(R, L, rf_d, spread, er, order=2)
            a3 = log_growth_approx(R, L, rf_d, spread, er, order=3)
            a4 = log_growth_approx(R, L, rf_d, spread, er, order=4)
            ct = log_growth_continuous(logS, L, sg, n_days * DT, math.log1p(rf_d) * TD, spread, er)
            beat = np.expm1(ex) > L * X
            lx = np.where(1 + L * X > 0, np.log(np.maximum(1 + L * X, 1e-300)), -np.inf)
            beat2, beat3 = a2 > lx, a3 > lx
            rows.append({"sigma": sg, "L": L, "n_paths": n_paths, "T_days": n_days,
                         "mean_abs_err_order2": float(np.mean(np.abs(ex - a2))),
                         "p99_abs_err_order2": float(np.quantile(np.abs(ex - a2), 0.99)),
                         "mean_abs_err_order3": float(np.mean(np.abs(ex - a3))),
                         "p99_abs_err_order3": float(np.quantile(np.abs(ex - a3), 0.99)),
                         "mean_err_order3": float(np.mean(ex - a3)),
                         "mean_abs_err_order4": float(np.mean(np.abs(ex - a4))),
                         "p99_abs_err_order4": float(np.quantile(np.abs(ex - a4), 0.99)),
                         "mean_abs_err_continuous": float(np.mean(np.abs(ex - ct))),
                         "agree_beats_order2": float(np.mean(beat == beat2)),
                         "agree_beats_order3": float(np.mean(beat == beat3)),
                         "p_fund_beats_L_x_index": float(np.mean(beat)),
                         "p_fund_beats_static_L_financed_at_r": float(np.mean(
                             np.expm1(ex) > L * X - (L - 1) * ((1 + rf_d) ** n_days - 1))),
                         "mean_fund_minus_L_logS": float(np.mean(ex - L * logS)),
                         "pred_fund_minus_L_logS": -0.5 * (L * L - L) * sg ** 2 * n_days * DT
                         + n_days * ((1 - L) * rf_d - (borrow_units(L) * spread + er) * DT)})
    return pd.DataFrame(rows)


def beat_region_table(Ls=(2, 3), sigmas=(0.10, 0.15, 0.20, 0.30, 0.45, 0.60), Xs=(-0.30, -0.10, 0.0, 0.10, 0.30, 1.0),
                      T: float = 1.0) -> pd.DataFrame:
    """The realized volatility (annualized over T) below which an L fund beats L x the index's return X, costs zero:
    sqrt(RV*(X)/T); rows also say whether a path with realized volatility sigma beats."""
    rows = []
    for L in Ls:
        for X in Xs:
            rv = float(rv_boundary(np.array([X]), L)[0])
            vol_star = math.sqrt(rv / T) if np.isfinite(rv) and rv > 0 else (math.inf if not np.isfinite(rv) else 0.0)
            row = {"L": L, "index_return_X": X, "T_years": T, "rv_star": rv, "vol_star_annual": vol_star}
            for sg in sigmas:
                row[f"beats_at_vol_{sg:.2f}"] = bool(sg < vol_star)
            rows.append(row)
    return pd.DataFrame(rows)


def dev_large_moves(syms=None, thresholds=(-0.5, -1 / 3, -0.25, -0.20, -0.15, -0.10, -0.07, -0.05)) -> pd.DataFrame:
    """DEV counts of large daily moves (frequency of large moves: a descriptive input). Indices use close-to-close
    price returns; single stocks use adjusted closes. Also the largest up-days (an inverse fund's wipe-out side)."""
    syms = INDEX_SET + YAHOO["ai"] if syms is None else syms
    rows = []
    for s in syms:
        try:
            px = load_dev(s, "close" if s.startswith("^") else "adj_close")
        except FileNotFoundError:
            continue
        r = daily_returns(px)
        if len(r) < 250:
            continue
        row = {"symbol": s, "kind": "index" if s.startswith("^") else "stock", "first": r.index[0].date(),
               "last": r.index[-1].date(), "n_days": int(len(r)), "worst_day": float(r.min()),
               "worst_date": r.idxmin().date(), "best_day": float(r.max()), "best_date": r.idxmax().date(),
               "daily_sd_annualized": float(np.log1p(r).std() * math.sqrt(TD))}
        for th in thresholds:
            row[f"n_le_{th:+.3f}"] = int((r <= th).sum())
        for th in (0.20, 1 / 3, 0.5):
            row[f"n_ge_{th:+.3f}"] = int((r >= th).sum())
        row["dates_le_-1/3"] = ";".join(str(d.date()) for d in r.index[r <= -1 / 3])
        rows.append(row)
    return pd.DataFrame(rows)


def s1(quick: bool = False, out: str = RESULTS) -> dict:
    checks = []
    demo = path_demo()
    write_csv("s1_path_demo", demo, out)
    flat3 = demo[(demo.path == "chop_flat_5x(+10%,-9.09%)") & (demo.L == 3)].iloc[0]
    up3 = demo[(demo.path == "trend_up_10x1pct") & (demo.L == 3)].iloc[0]
    checks.append(_check("s1_chop_loses_trend_beats", flat3.fund_return < -0.2 and up3.fund_minus_L_x_index > 0,
                         f"3x on a flat chop {flat3.fund_return:.4f}; 3x on +1%x10 beats 3x index by "
                         f"{up3.fund_minus_L_x_index:.4f}"))
    mc = s1_identity_mc(n_paths=4000 if quick else 20_000)
    write_csv("s1_identity_mc", mc, out)
    lo = mc[mc.sigma <= 0.25]
    ok = bool((mc.mean_abs_err_order4 <= mc.mean_abs_err_order2 + 1e-12).all()
              and (lo.mean_abs_err_order2 < 0.004).all() and (lo.mean_abs_err_order4 < 0.0005).all()
              and (mc.mean_abs_err_order4 < 0.01).all()
              and (mc[mc.sigma <= 0.40].agree_beats_order3 > 0.99).all())
    checks.append(_check("s1_identity_orders", ok,
                         f"sigma<=25%: max mean|err| order2 {lo.mean_abs_err_order2.max():.5f} (tol 0.004), order4 "
                         f"{lo.mean_abs_err_order4.max():.6f} (tol 0.0005); all cells order4 "
                         f"{mc.mean_abs_err_order4.max():.5f} (tol 0.01) and <= order2; min agreement of the beats-rule "
                         f"(order 3, sigma<=40%) {mc[mc.sigma <= 0.40].agree_beats_order3.min():.4f} (tol 0.99)"))
    z = (mc.mean_fund_minus_L_logS - mc.pred_fund_minus_L_logS).abs().max()
    checks.append(_check("s1_mean_drag", z < 0.02 * 3, f"max |mean(fund - L logS) - prediction| {z:.4f} (tol 0.06; the "
                         "prediction ignores higher-order terms that grow with sigma)"))
    reg = beat_region_table()
    write_csv("s1_beat_region", reg, out)
    wipe = []
    for L in (2, 3, -1, -2, -3):
        for sg in (0.15, 0.25, 0.40, 0.60):
            for dist in ("normal", "t3"):
                p = p_daily_wipeout(L, sg, dist="normal" if dist == "normal" else "t", df=3.0)
                wipe.append({"L": L, "sigma": sg, "dist": dist, "p_daily": p,
                             "expected_years_to_first": (1.0 / (p * TD)) if p > 0 else math.inf})
    write_csv("s1_wipeout_model", pd.DataFrame(wipe), out)
    res = {"checks": checks}
    try:
        lm = dev_large_moves()
        write_csv("s1_dev_large_moves", lm, out)
        idx = lm[lm.kind == "index"]
        res["dev_index_worst"] = idx[["symbol", "first", "worst_day", "worst_date", "n_le_-0.333", "n_le_-0.500",
                                      "n_le_-0.100", "n_le_-0.050"]].to_dict("records")
        st = lm[lm.kind == "stock"]
        res["dev_stocks"] = {"names": int(len(st)), "names_with_day_le_-1/3": int((st["n_le_-0.333"] > 0).sum()),
                             "names_with_day_le_-1/2": int((st["n_le_-0.500"] > 0).sum()),
                             "days_le_-1/3": int(st["n_le_-0.333"].sum()), "days_le_-1/2": int(st["n_le_-0.500"].sum()),
                             "stock_days": int(st.n_days.sum())}
        checks.append(_check("s1_dev_rows_dev_only", bool((pd.to_datetime(lm["last"]) <= DEV_END).all()),
                             "every DEV series ends on or before 2018-12-31"))
    except FileNotFoundError as e:
        res["dev_note"] = f"DEV files missing: {e}"
    write_json("s1_summary", res, out)
    return res

# =====================================================================================================================
# Section 2: growth of each vehicle
# =====================================================================================================================


def growth_grid(sigmas=np.round(np.arange(0.10, 0.6001, 0.05), 2), premiums=np.round(np.arange(0.0, 0.1501, 0.025), 3),
                rates=(0.0, 0.01, 0.02, 0.03, 0.04, 0.05), Ls=(0, 1, 2, 3), spread: float = COST["spread"]) -> pd.DataFrame:
    rows = []
    for sg in sigmas:
        for pr in premiums:
            for r in rates:
                g = {L: growth_rate(L, r + pr, sg, r, spread) for L in Ls}
                best = max(g, key=g.get)
                rows.append({"sigma": sg, "premium": pr, "r": r, **{f"g_{L}x": g[L] for L in Ls},
                             "best_L": best, "L_star_continuous": kelly_leverage(r + pr, sg, r, spread),
                             "g_2x_minus_1x": g[2] - g[1], "g_3x_minus_2x": g[3] - g[2],
                             "breakeven_prem_2x_vs_1x": breakeven_vs_1x(2, sg, spread),
                             "breakeven_prem_3x_vs_1x": breakeven_vs_1x(3, sg, spread),
                             "breakeven_prem_3x_vs_cash": breakeven_vs_cash(3, sg, spread)})
    return pd.DataFrame(rows)


def rate_cost_table(rates=(0.0025, 0.01, 0.02, 0.03, 0.04, 0.045, 0.05), spreads=(0.0025, 0.005, 0.01),
                    er: float = COST["er_lev"]) -> pd.DataFrame:
    """Annual carry of a bull fund relative to L x the index's total return: (L - 1)(r + s) + ER; and the extra cost
    of rate r against a zero-rate world, (L - 1) r (zero if the premium mu - r is unchanged; see the brief)."""
    rows = []
    for r in rates:
        for s in spreads:
            row = {"r": r, "spread": s, "er": er}
            for L in (2, 3):
                row[f"carry_{L}x"] = (L - 1) * (r + s) + er
                row[f"rate_part_{L}x"] = (L - 1) * r
            rows.append(row)
    return pd.DataFrame(rows)


def s2_discrete_check(cells=((0.08, 0.18, 0.03), (0.10, 0.25, 0.045), (0.12, 0.40, 0.045), (0.08, 0.60, 0.02)),
                      Ls=(1, 2, 3, -1, -2), n_paths: int = 4000, years: int = 10, seed: int = SEED + 20) -> pd.DataFrame:
    """Continuous g_L vs the exact discrete daily growth (Gauss-Hermite) vs a daily Monte Carlo (z of MC vs exact)."""
    rng = np.random.default_rng(seed)
    rows = []
    n_days = years * TD
    for mu, sg, r in cells:
        R = np.expm1((mu - 0.5 * sg ** 2) * DT + sg * math.sqrt(DT) * rng.standard_normal((n_paths, n_days)))
        rf_d = math.expm1(r * DT)
        for L in Ls:
            g_c = growth_rate(L, mu, sg, r)
            g_d = discrete_growth(L, mu, sg, r)
            lg = log_growth_exact(R, L, rf_d, COST["spread"], default_er(L)) / years
            se = float(lg.std(ddof=1) / math.sqrt(n_paths))
            rows.append({"mu": mu, "sigma": sg, "r": r, "L": L, "g_continuous": g_c, "g_discrete_exact": g_d,
                         "disc_minus_cont": g_d - g_c, "g_mc": float(lg.mean()), "se_mc": se,
                         "z_mc_vs_discrete": (float(lg.mean()) - g_d) / se})
    return pd.DataFrame(rows)


DECADES = (("1986-1989", "1986-01-02", "1989-12-31"), ("1990-1999", "1990-01-01", "1999-12-31"),
           ("2000-2009", "2000-01-01", "2009-12-31"), ("2010-2018", "2010-01-01", "2018-12-31"),
           ("DEV 1986-2018", "1986-01-02", "2018-12-31"))


def dev_vol_rates(premiums=(0.03, 0.05, 0.07)) -> tuple:
    """DEV realized volatility (annualized SD of daily log returns) by decade per index, the median single-stock
    volatility of the AI names with data, the mean T-bill rate by decade, and the growth-optimal L at ASSUMED
    premiums (not realized returns) given that decade's realized volatility."""
    tb = tbill_cc_dev()
    vols = []
    series = {s: np.log1p(daily_returns(load_dev(s, "close"))) for s in INDEX_SET}
    for s in ("XLK", "SMH", "QQQ", "SPY"):
        series[s] = np.log1p(daily_returns(load_dev(s, "adj_close")))
    ai = {s: np.log1p(daily_returns(load_dev(s, "adj_close"))) for s in YAHOO["ai"]
          if os.path.exists(os.path.join(DEV_DIR, _fname(s)))}
    for name, a, b in DECADES:
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        rbar = float(tb[(tb.index >= a) & (tb.index <= b)].mean())
        for s, x in series.items():
            xx = x[(x.index >= a) & (x.index <= b)]
            if len(xx) < 200:
                continue
            sg = float(xx.std() * math.sqrt(TD))
            top5 = xx.abs().nlargest(5).index
            row = {"period": name, "series": s, "n_days": int(len(xx)), "realized_vol": sg,
                   "realized_vol_ex_top5_abs_days": float(xx[~xx.index.isin(top5)].std() * math.sqrt(TD)),
                   "tbill_mean": rbar}
            for L in (1, 2, 3):                             # premium mu - r below which the L-fund trails cash
                row[f"breakeven_vs_cash_{L}x"] = breakeven_vs_cash(L, sg)
            for pr in premiums:
                g = {L: growth_rate(L, rbar + pr, sg, rbar) for L in (0, 1, 2, 3)}
                row[f"best_L_prem{pr:.2f}"] = max(g, key=g.get)
                row[f"L_star_prem{pr:.2f}"] = kelly_leverage(rbar + pr, sg, rbar, COST["spread"])
                row[f"g3_minus_g1_prem{pr:.2f}"] = g[3] - g[1]
            vols.append(row)
        av = [float(x[(x.index >= a) & (x.index <= b)].std() * math.sqrt(TD)) for x in ai.values()
              if ((x.index >= a) & (x.index <= b)).sum() >= 200]
        if av:
            vols.append({"period": name, "series": f"AI names median ({len(av)})", "n_days": None,
                         "realized_vol": float(np.median(av)), "tbill_mean": rbar,
                         **{f"breakeven_vs_cash_{L}x": breakeven_vs_cash(L, float(np.median(av))) for L in (1, 2, 3)}})
    return pd.DataFrame(vols), tb


# fund, leverage, price index, total-return proxy (None = none on disk), expense ratio assumed for the implied spread
LETF_PAIRS = [("SSO", 2, "^GSPC", "^SP500TR"), ("SDS", -2, "^GSPC", "^SP500TR"), ("UPRO", 3, "^GSPC", "^SP500TR"),
              ("SPXU", -3, "^GSPC", "^SP500TR"), ("SPXL", 3, "^GSPC", "^SP500TR"), ("SPXS", -3, "^GSPC", "^SP500TR"),
              ("QLD", 2, "^NDX", "QQQ"), ("QID", -2, "^NDX", "QQQ"), ("TQQQ", 3, "^NDX", "QQQ"),
              ("SQQQ", -3, "^NDX", "QQQ"), ("DDM", 2, "^DJI", "DIA"), ("DXD", -2, "^DJI", "DIA"),
              ("UDOW", 3, "^DJI", "DIA"), ("SDOW", -3, "^DJI", "DIA"), ("UWM", 2, "^RUT", "IWM"),
              ("TWM", -2, "^RUT", "IWM"), ("TNA", 3, "^RUT", "IWM"), ("TZA", -3, "^RUT", "IWM"),
              ("URTY", 3, "^RUT", "IWM"), ("SOXL", 3, "^SOX", "SOXX"), ("SOXS", -3, "^SOX", "SOXX"),
              ("USD", 2, "^SOX", "SOXX"), ("TECL", 3, "XLK", "XLK"), ("TECS", -3, "XLK", "XLK"), ("ROM", 2, "IYW", "IYW")]
ER_ASSUMED = 0.0095


def dev_tracking(pairs=LETF_PAIRS, skip: int = 20) -> pd.DataFrame:
    """DEV tracking check of actual funds (market closes, Yahoo adjusted) against the synthetic identity with zero
    spread and zero expense ratio: d_t = F_t - [L R_t + (1 - L) rf_t], rf_t = previous DTB3 (cc) x calendar days / 365.
    Reports OLS slope and R^2 of F on R, RMS(d), counts of |d| > 0.5%, 1%, 2%, the annual carry implied by the mean
    residual (-252 mean d), against the price index and against a total-return proxy (^SP500TR, or the 1x ETF's
    adjusted close, which is net of that ETF's own expense ratio), and the spread implied under ER = 0.95%."""
    tb = tbill_cc_dev()
    rows = []
    for fund, L, idx, tr in pairs:
        try:
            f = load_dev(fund, "adj_close")
            p = load_dev(idx, "close" if idx.startswith("^") else "adj_close")
            q = load_dev(tr, "close" if tr.startswith("^") else "adj_close") if tr else None
        except FileNotFoundError:
            continue
        df = pd.concat({"f": f, "p": p}, axis=1, join="inner")
        if q is not None:
            df = df.join(q.rename("q"), how="inner")
        df = df.iloc[skip:]
        if len(df) < 250:
            continue
        rt = df.pct_change().dropna()
        days = pd.Series(rt.index, index=rt.index).diff().dt.days.fillna(1).values
        rr = tb.reindex(pd.DatetimeIndex(rt.index) - pd.Timedelta(days=1), method="ffill").values
        rf = np.nan_to_num(rr) * days / 365.0
        F, R = rt["f"].values, rt["p"].values
        d = F - (L * R + (1 - L) * rf)
        X = np.c_[np.ones_like(R), R]
        beta, *_ = np.linalg.lstsq(X, F, rcond=None)
        resid = F - X @ beta
        r2 = 1 - resid.var() / F.var()
        row = {"fund": fund, "L": L, "index": idx, "tr_proxy": tr, "first": rt.index[0].date(),
               "last": rt.index[-1].date(), "n_days": int(len(rt)), "slope_on_index": float(beta[1]),
               "slope_over_L": float(beta[1] / L), "r2": float(r2), "rms_daily_err_price": float(np.sqrt(np.mean(d ** 2))),
               "n_abs_err_gt_0.5pct": int((np.abs(d) > 0.005).sum()), "n_abs_err_gt_1pct": int((np.abs(d) > 0.01).sum()),
               "n_abs_err_gt_2pct": int((np.abs(d) > 0.02).sum()),
               "carry_vs_price_index_annual": float(-np.mean(d) * TD),
               "mean_tbill": float(np.mean(rr))}
        if q is not None:
            Q = rt["q"].values
            dq = F - (L * Q + (1 - L) * rf)
            row.update(rms_daily_err_tr=float(np.sqrt(np.mean(dq ** 2))), carry_vs_tr_annual=float(-np.mean(dq) * TD),
                       carry_tr_se=float(np.std(dq, ddof=1) * TD / math.sqrt(len(dq))),
                       implied_spread_er095=float((-np.mean(dq) * TD - ER_ASSUMED) / borrow_units(L)))
        rows.append(row)
    return pd.DataFrame(rows)


def s2(quick: bool = False, out: str = RESULTS) -> dict:
    checks = []
    grid = growth_grid()
    write_csv("s2_grid", grid, out)
    # identities of the grid: best L agrees with the continuous optimum within the kink; 3x never best above 2x Kelly
    bad = grid[(grid.best_L == 3) & (grid.L_star_continuous < 1.5)]
    checks.append(_check("s2_grid_best_vs_Lstar", len(bad) == 0, f"cells where 3x is best but L* < 1.5: {len(bad)}"))
    rc = rate_cost_table()
    write_csv("s2_rate_cost", rc, out)
    dc = s2_discrete_check(n_paths=1000 if quick else 4000)
    write_csv("s2_discrete_check", dc, out)
    checks.append(_check("s2_mc_vs_discrete", bool((dc.z_mc_vs_discrete.abs() < 4).all()),
                         f"max |z| MC vs exact discrete growth {dc.z_mc_vs_discrete.abs().max():.2f} (tol 4)"))
    checks.append(_check("s2_discrete_vs_continuous", bool((dc[dc.sigma <= 0.25].disc_minus_cont.abs() < 0.002).all()),
                         f"max |discrete - continuous| at sigma<=25%: "
                         f"{dc[dc.sigma <= 0.25].disc_minus_cont.abs().max():.5f}/yr (tol 0.002)"))
    # break-even summary by sigma
    be = pd.DataFrame([{"sigma": sg, "prem_2x_vs_1x": breakeven_vs_1x(2, sg), "prem_3x_vs_1x": breakeven_vs_1x(3, sg),
                        "prem_3x_vs_2x": 0.5 * 5 * sg ** 2 + COST["spread"],
                        "prem_2x_vs_cash": breakeven_vs_cash(2, sg), "prem_3x_vs_cash": breakeven_vs_cash(3, sg),
                        "zero_growth_vol_2x_prem5": zero_growth_vol(2, 0.05), "zero_growth_vol_3x_prem5":
                        zero_growth_vol(3, 0.05)} for sg in (0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)])
    write_csv("s2_breakeven", be, out)
    fm = fund_mix_table()
    write_csv("s2_fund_mix", fm, out)
    checks.append(_check("s2_fund_mix_dominates", bool((fm.gain_vs_best_single_fund >= -1e-9).all()),
                         f"best exposure through the cheapest fund mix >= every single fund at weight 1 in all "
                         f"{len(fm)} cells (min gain {fm.gain_vs_best_single_fund.min():.2e}; tol -1e-9)"))
    mm = fund_mix_mc(n_paths=500 if quick else 2000)
    write_csv("s2_fund_mix_mc", mm, out)
    day = mm[mm.rebalance_every == 1].iloc[0]
    mon = mm[mm.rebalance_every == 21].iloc[0]
    z_day = (day.growth - day.formula) / day.se
    rel_gap = abs(day.diff_vs_single / day.cost_gap_formula - 1.0)
    checks.append(_check("s2_fund_mix_mc", abs(z_day) < 4 and rel_gap < 0.05 and mon.diff_vs_single > 3 * mon.se_diff,
                         f"exposure 2 at sigma 18.08%, premium 5%: daily-rebalanced 1x+3x mix vs formula z = {z_day:.2f} "
                         f"(tol 4); mix minus 2x fund (paired) {day.diff_vs_single:.5f}/yr vs cost gap "
                         f"{day.cost_gap_formula:.5f} (relative gap {rel_gap:.3f}, tol 0.05); monthly-rebalanced mix "
                         f"minus 2x fund {mon.diff_vs_single:.5f} (SE {mon.se_diff:.5f}; tol > 3 SE)"))
    res = {"checks": checks, "cost_assumptions": COST}
    try:
        vr, tb = dev_vol_rates()
        write_csv("s2_dev_vol_by_decade", vr, out)
        tr = dev_tracking()
        write_csv("s2_dev_tracking", tr, out)
        res["dev_tracking_median"] = {
            "slope_over_L": float(tr.slope_over_L.median()), "r2": float(tr.r2.median()),
            "rms_daily_err_tr": float(tr.rms_daily_err_tr.median()),
            "carry_vs_tr_bull": float(tr[tr.L > 0].carry_vs_tr_annual.median()),
            "carry_vs_tr_bear": float(tr[tr.L < 0].carry_vs_tr_annual.median()),
            "implied_spread_bull": float(tr[tr.L > 0].implied_spread_er095.median()),
            "implied_spread_bear": float(tr[tr.L < 0].implied_spread_er095.median())}
        checks.append(_check("s2_tracking_slope", bool((tr[tr.r2 > 0.95].slope_over_L.between(0.9, 1.1)).all()),
                             "every fund with R^2 > 0.95 has slope/L in [0.9, 1.1]"))
    except FileNotFoundError as e:
        res["dev_note"] = f"DEV files missing: {e}"
    write_json("s2_summary", res, out)
    return res

# =====================================================================================================================
# Section 3: spray (baskets), fractional Kelly, drawdowns
# =====================================================================================================================


def correlated_returns(rng, n_paths: int, n_days: int, mus, sigmas, corr) -> np.ndarray:
    """Simple daily returns (n_paths, n_days, N) of N correlated GBMs."""
    mus, sigmas = np.asarray(mus, float), np.asarray(sigmas, float)
    Lc = np.linalg.cholesky(np.asarray(corr, float))
    z = rng.standard_normal((n_paths, n_days, len(mus))) @ Lc.T
    return np.expm1((mus - 0.5 * sigmas ** 2) * DT + sigmas * math.sqrt(DT) * z)


def basket_log_growth(Rf: np.ndarray, w, k: int | None) -> np.ndarray:
    """log wealth of a basket of funds (simple returns Rf: n_paths x n_days x N) rebalanced to weights w every k
    sessions (k = 1 daily; None = never)."""
    w = np.asarray(w, float)
    n_days = Rf.shape[1]
    k = n_days if k is None else k
    tot = np.zeros(Rf.shape[0])
    for a in range(0, n_days, k):
        gross = np.prod(1.0 + Rf[:, a:a + k, :], axis=1)
        tot += np.log(gross @ w)
    return tot


def excess_growth(w, cov) -> float:
    """Fernholz's excess growth rate gamma* = (sum w_i sigma_i^2 - w' Sigma w) / 2."""
    w, cov = np.asarray(w, float), np.asarray(cov, float)
    return 0.5 * (float(w @ np.diag(cov)) - float(w @ cov @ w))


def s3_basket_mc(n_paths: int = 2000, years: int = 10, L: float = 3.0, seed: int = SEED + 30,
                 mus=(0.08, 0.10, 0.12, 0.09), sigmas=(0.16, 0.22, 0.35, 0.25), rho: float = 0.7,
                 r: float = 0.03) -> tuple:
    """(a) exact identity: daily-rebalanced basket of L-funds == L-fund on the daily-rebalanced basket (same costs);
    (b) growth of the basket of funds rebalanced every 1, 5, 21, 63, 252 sessions or never, against the formula
    r + L(mu_p - r) - L^2 sigma_p^2/2 - costs (daily) and the weighted mean of single-fund growth rates; the gap is
    L^2 gamma*."""
    rng = np.random.default_rng(seed)
    N = len(mus)
    corr = np.full((N, N), rho) + (1 - rho) * np.eye(N)
    n_days = years * TD
    R = correlated_returns(rng, n_paths, n_days, mus, sigmas, corr)
    rf_d = math.expm1(r * DT)
    w = np.full(N, 1.0 / N)
    F = fund_returns(R, L, rf_d, COST["spread"], COST["er_lev"])
    Rb = R @ w
    Fb = fund_returns(Rb, L, rf_d, COST["spread"], COST["er_lev"])
    ident_gap = float(np.max(np.abs(F @ w - Fb)))
    cov = np.outer(sigmas, sigmas) * corr
    mu_p = float(w @ np.asarray(mus))
    sp2 = float(w @ cov @ w)
    g_formula = r + L * (mu_p - r) - 0.5 * L * L * sp2 - borrow_units(L) * COST["spread"] - COST["er_lev"]
    g_single = [growth_rate(L, m, s, r) for m, s in zip(mus, sigmas)]
    g_wavg = float(w @ np.asarray(g_single))
    gam = excess_growth(w, cov)
    single = np.stack([log_growth_exact(R[:, :, i], L, rf_d, COST["spread"], COST["er_lev"]) / years
                       for i in range(N)], axis=1)                    # per path, per fund (held alone)
    wavg_path = single @ w
    ind = [float(v) for v in single.mean(0)]
    rows = []
    daily = None
    for k in (1, 5, 21, 63, 252, None):
        lg = basket_log_growth(F, w, k) / years
        daily = lg if k == 1 else daily
        gap = lg - wavg_path                                          # paired: basket - weighted single funds
        dd = lg - daily
        rows.append({"rebalance_every": "never" if k is None else k, "L": L, "growth_mc": float(lg.mean()),
                     "se_mc": float(lg.std(ddof=1) / math.sqrt(n_paths)), "formula_daily": g_formula,
                     "weighted_single_fund_growth": g_wavg, "weighted_single_fund_growth_mc": float(wavg_path.mean()),
                     "L2_gamma_star": L * L * gam, "basket_minus_singles_mc": float(gap.mean()),
                     "se_basket_minus_singles": float(gap.std(ddof=1) / math.sqrt(n_paths)),
                     "captured_share": float(gap.mean() / (L * L * gam)),
                     "minus_daily_mc": float(dd.mean()),
                     "se_minus_daily": float(dd.std(ddof=1) / math.sqrt(n_paths)) if k != 1 else 0.0})
    meta = {"identity_max_abs_gap": ident_gap, "mu_p": mu_p, "sigma_p": math.sqrt(sp2), "gamma_star": gam,
            "single_fund_growth_formula": g_single, "single_fund_growth_mc": ind, "rho": rho, "sigmas": sigmas,
            "mus": mus, "n_paths": n_paths, "years": years}
    return pd.DataFrame(rows), meta


DEV_GROUPS = {
    "broad_indices": (["^GSPC", "^NDX", "^DJI", "^RUT"], "1992-01-02"),
    "tech_semis": (["^NDX", "^SOX", "XLK"], "1998-12-23"),
    "sectors_9": (["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"], "1998-12-23"),
    "ai_semis_14": (SEMI_AI, "2010-01-04"),
    "ai_platforms_11": (PLATFORM_AI, "2012-07-02"),
    "ai_all_with_2013_data": (None, "2013-01-02"),
}


def dev_correlations(groups=DEV_GROUPS) -> tuple:
    """DEV correlation structure of equal-weight baskets: average volatility, average pairwise correlation, basket
    volatility, gamma* and the L^2 gamma* diversification term for L = 1, 2, 3 (volatilities and correlations only)."""
    rows, mats = [], []
    for g, (members, start) in groups.items():
        if members is None:
            members = [s for s in YAHOO["ai"] if os.path.exists(os.path.join(DEV_DIR, _fname(s)))
                       and load_dev(s).index[0] <= pd.Timestamp(start)]
        ser = {}
        for s in members:
            try:
                ser[s] = np.log1p(daily_returns(load_dev(s, "close" if s.startswith("^") else "adj_close"), start))
            except FileNotFoundError:
                pass
        df = pd.DataFrame(ser).dropna()
        cov = df.cov().values * TD
        C = df.corr().values
        N = len(df.columns)
        w = np.full(N, 1.0 / N)
        sig = np.sqrt(np.diag(cov))
        iu = np.triu_indices(N, 1)
        gam = excess_growth(w, cov)
        row = {"group": g, "members": ",".join(df.columns), "N": N, "first": df.index[0].date(),
               "last": df.index[-1].date(), "n_days": int(len(df)), "mean_vol": float(sig.mean()),
               "mean_pairwise_corr": float(C[iu].mean()), "min_pairwise_corr": float(C[iu].min()),
               "max_pairwise_corr": float(C[iu].max()), "basket_vol": float(math.sqrt(w @ cov @ w)),
               "gamma_star": gam}
        for L in (1, 2, 3):
            row[f"L{L}_gamma_star"] = L * L * gam
            row[f"L{L}_mean_single_quadratic_drag"] = 0.5 * L * L * float(w @ np.diag(cov))
            row[f"L{L}_basket_quadratic_drag"] = 0.5 * L * L * float(w @ cov @ w)
        rows.append(row)
        for i, j in zip(*iu):
            mats.append({"group": g, "a": df.columns[i], "b": df.columns[j], "corr": float(C[i, j])})
    return pd.DataFrame(rows), pd.DataFrame(mats)


def frac_kelly_check(mu: float = 0.06, sigma: float = 0.18, n_years=(5, 10, 20, 33, 100), cs=(0.25, 0.5, 0.75, 1.0),
                     n_draws: int = 400_000, seed: int = SEED + 31) -> pd.DataFrame:
    """Expected excess growth of betting c x the ESTIMATED Kelly exposure c mu_hat / sigma^2, mu_hat ~ N(mu, se^2):
    E[g] = (c mu^2 - c^2 (mu^2 + se^2) / 2) / sigma^2; the best c is t^2 / (1 + t^2), t = mu / se. MC check."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in n_years:
        se = sigma / math.sqrt(n)
        t = mu / se
        mh = mu + se * rng.standard_normal(n_draws)
        for c in list(cs) + [t * t / (1 + t * t)]:
            e = c * mh / sigma ** 2
            g = e * mu - 0.5 * e * e * sigma ** 2
            f = (c * mu ** 2 - 0.5 * c * c * (mu ** 2 + se ** 2)) / sigma ** 2
            sem = float(g.std(ddof=1) / math.sqrt(n_draws))
            rows.append({"years_of_data": n, "se_mu": se, "t": t, "c": c, "is_optimal_c": c == t * t / (1 + t * t),
                         "E_g_formula": f, "E_g_mc": float(g.mean()), "se": sem, "z": (float(g.mean()) - f) / sem,
                         "g_true_kelly": 0.5 * mu ** 2 / sigma ** 2})
    return pd.DataFrame(rows)


def drawdown_check(mu_ex: float = 0.06, sigma: float = 0.18, fs=(0.25, 0.5, 1.0, 1.5, 2.0, 2.5), alphas=(0.5, 0.7, 0.8),
                   years: int = 50, n_paths: int = 4000, seed: int = SEED + 32) -> tuple:
    """Fraction f of Kelly (exposure f mu_ex / sigma^2, rebalanced daily, excess over cash): P(wealth ever falls to
    alpha x a given level) = alpha^(2/f - 1) (infinite horizon, continuous); finite-horizon first passage with the BGK
    shift for daily monitoring; MC of daily paths; maximum-drawdown distribution at 10 and 30 years; growth vs
    g(f) = f (2 - f) mu_ex^2 / (2 sigma^2)."""
    rng = np.random.default_rng(seed)
    n_days = years * TD
    rows, mdd_rows = [], []
    for f in fs:
        k = f * mu_ex / sigma ** 2
        nu = k * mu_ex - 0.5 * k * k * sigma ** 2
        s = k * sigma
        logw = np.zeros(n_paths)
        run_min = np.zeros(n_paths)
        run_max = np.zeros(n_paths)
        mdd = np.zeros(n_paths)
        mdd_at = {}
        for t in range(1, n_days + 1):
            R = np.expm1((mu_ex - 0.5 * sigma ** 2) * DT + sigma * math.sqrt(DT) * rng.standard_normal(n_paths))
            logw += np.log1p(k * R)                         # cash return 0: everything is in excess of cash
            np.minimum(run_min, logw, out=run_min)
            np.maximum(run_max, logw, out=run_max)
            np.maximum(mdd, run_max - logw, out=mdd)
            if t in (10 * TD, 30 * TD):
                mdd_at[t // TD] = 1 - np.exp(-mdd)
        g_mc = float(logw.mean() / years)
        g_f = f * (2 - f) * mu_ex ** 2 / (2 * sigma ** 2)
        for al in alphas:
            d = -math.log(al)
            rows.append({"f_kelly": f, "exposure": k, "alpha": al, "p_ever_formula": al ** (2.0 / f - 1.0) if f < 2
                         else 1.0, f"p_by_{years}y_formula_continuous": fp_min_cdf(d, nu, s, years),
                         f"p_by_{years}y_formula_bgk": fp_min_cdf(d + BGK * s * math.sqrt(DT), nu, s, years),
                         f"p_by_{years}y_mc": float(np.mean(run_min <= -d)),
                         "se_mc": float(math.sqrt(max(np.mean(run_min <= -d) * (1 - np.mean(run_min <= -d)), 1e-12)
                                                  / n_paths)),
                         "growth_formula": g_f, "growth_discrete_exact": TD * gh_expect(
                             lambda x: np.log1p(k * np.expm1(x)), (mu_ex - 0.5 * sigma ** 2) * DT, sigma * math.sqrt(DT)),
                         "growth_mc": g_mc, "growth_se": float(logw.std(ddof=1) / years / math.sqrt(n_paths))})
        for yrs, dd in mdd_at.items():
            mdd_rows.append({"f_kelly": f, "years": yrs, "median_mdd": float(np.median(dd)),
                             "p_mdd_ge_30": float(np.mean(dd >= 0.3)), "p_mdd_ge_50": float(np.mean(dd >= 0.5)),
                             "p_mdd_ge_70": float(np.mean(dd >= 0.7))})
    return pd.DataFrame(rows), pd.DataFrame(mdd_rows)


def staging_check(sigma: float = 0.1808, premium: float = 0.05, es=(1.0, 2.0, 3.0), n_ramp: int = 63,
                  n_paths: int = 200_000, seed: int = SEED + 33) -> pd.DataFrame:
    """Staged entry ("spray over time"): exposure rises linearly to e over n_ramp sessions (x_j = e j / n_ramp) against
    exposure e from the first session; excess over cash (r = 0), no costs, daily GBM, the same paths for both.
    Average excess growth over the window: ramp e p (n+1)/(2n) - e^2 sigma^2 (n+1)(2n+1)/(12 n^2), which tends to
    e p / 2 - e^2 sigma^2 / 6; immediate e p - e^2 sigma^2 / 2. The ramp grows faster only if e > 1.5 p / sigma^2
    (1.5 x the cost-free Kelly exposure). MC against the exact daily expectation (Gauss-Hermite)."""
    rng = np.random.default_rng(seed)
    m, s = (premium - 0.5 * sigma ** 2) * DT, sigma * math.sqrt(DT)
    R = np.expm1(m + s * rng.standard_normal((n_paths, n_ramp)))
    n = n_ramp
    xr = np.arange(1, n + 1) / n
    yrs = n * DT
    rows = []
    for e in es:
        lr = np.log1p(R * (e * xr)).sum(1) / yrs
        li = np.log1p(R * e).sum(1) / yrs
        d = lr - li
        ex_r = sum(gh_expect(lambda y, x=x: np.log1p(x * np.expm1(y)), m, s) for x in e * xr) / yrs
        ex_i = gh_expect(lambda y: np.log1p(e * np.expm1(y)), m, s) / DT
        rows.append({"exposure": e, "sigma": sigma, "premium": premium, "n_ramp": n,
                     "threshold_exposure": 1.5 * premium / sigma ** 2,
                     "ramp_formula_continuous": e * premium / 2 - e * e * sigma ** 2 / 6,
                     "ramp_formula_daily": e * premium * (n + 1) / (2 * n)
                     - e * e * sigma ** 2 * (n + 1) * (2 * n + 1) / (12 * n * n),
                     "ramp_exact": ex_r, "ramp_mc": float(lr.mean()),
                     "ramp_se": float(lr.std(ddof=1) / math.sqrt(n_paths)),
                     "immediate_formula": e * premium - e * e * sigma ** 2 / 2, "immediate_exact": ex_i,
                     "immediate_mc": float(li.mean()), "immediate_se": float(li.std(ddof=1) / math.sqrt(n_paths)),
                     "ramp_minus_immediate_exact": ex_r - ex_i, "ramp_minus_immediate_mc": float(d.mean()),
                     "se_diff": float(d.std(ddof=1) / math.sqrt(n_paths))})
    return pd.DataFrame(rows)


def s3(quick: bool = False, out: str = RESULTS) -> dict:
    checks = []
    bk, meta = s3_basket_mc(n_paths=500 if quick else 2000)
    write_csv("s3_basket_mc", bk, out)
    checks.append(_check("s3_basket_identity", meta["identity_max_abs_gap"] < 1e-12,
                         f"max |basket of L-funds - L-fund of basket| per day {meta['identity_max_abs_gap']:.2e} "
                         "(tol 1e-12)"))
    d1 = bk[bk.rebalance_every.astype(str) == "1"].iloc[0]
    z = (d1.growth_mc - d1.formula_daily) / d1.se_mc
    checks.append(_check("s3_daily_basket_formula", abs(z) < 4, f"daily-rebalanced basket MC vs formula z = {z:.2f} "
                         "(tol 4; discretization bias included)"))
    zg = (d1.basket_minus_singles_mc - d1.L2_gamma_star) / d1.se_basket_minus_singles
    rel = abs(d1.basket_minus_singles_mc / d1.L2_gamma_star - 1)
    checks.append(_check("s3_daily_basket_gain_is_L2_gamma", abs(zg) < 4 or rel < 0.02,
                         f"daily basket minus the weighted single funds (paired) {d1.basket_minus_singles_mc:.4f}/yr vs "
                         f"L^2 gamma* {d1.L2_gamma_star:.4f}/yr: z = {zg:.2f}, relative gap {rel:.4f} (tol |z| < 4 or "
                         "relative gap < 0.02; the paired SE is tiny and the continuous-time formula omits the "
                         "higher-order daily terms)"))
    res = {"checks": checks, "basket_meta": meta}
    fk = frac_kelly_check(n_draws=100_000 if quick else 400_000)
    write_csv("s3_frac_kelly", fk, out)
    checks.append(_check("s3_frac_kelly_formula", bool((fk.z.abs() < 4).all()),
                         f"max |z| of E[g] MC vs formula {fk.z.abs().max():.2f} (tol 4)"))
    dd, mdd = drawdown_check(n_paths=1000 if quick else 4000, years=20 if quick else 50)
    write_csv("s3_drawdown", dd, out)
    write_csv("s3_max_drawdown", mdd, out)
    col_mc = [c for c in dd.columns if c.endswith("_mc") and c.startswith("p_by_")][0]
    col_bgk = [c for c in dd.columns if c.endswith("_bgk")][0]
    zz = ((dd[col_mc] - dd[col_bgk]) / dd.se_mc.clip(lower=1e-3)).abs()
    checks.append(_check("s3_drawdown_first_passage", bool((zz[dd.f_kelly <= 1.5] < 4).all()),
                         f"max |z| daily MC vs BGK-shifted first passage (f <= 1.5) {zz[dd.f_kelly <= 1.5].max():.2f} "
                         "(tol 4)"))
    gz = ((dd.growth_mc - dd.growth_discrete_exact) / dd.growth_se).abs()
    checks.append(_check("s3_growth_vs_fraction", bool((gz < 4).all()) and bool(
        (dd[dd.f_kelly > 2].growth_discrete_exact < 0).all()), f"max |z| growth MC vs exact {gz.max():.2f}; growth at "
        f"f = 2.5: {dd[dd.f_kelly == 2.5].growth_discrete_exact.iloc[0]:.4f}/yr (< 0)"))
    stg = staging_check(n_paths=50_000 if quick else 200_000)
    write_csv("s3_staging", stg, out)
    zr = ((stg.ramp_mc - stg.ramp_exact) / stg.ramp_se).abs()
    zi = ((stg.immediate_mc - stg.immediate_exact) / stg.immediate_se).abs()
    zd = stg.ramp_minus_immediate_mc / stg.se_diff
    sign_ok = bool((np.sign(stg.ramp_minus_immediate_exact) == np.sign(stg.exposure - stg.threshold_exposure)).all()
                   and (np.sign(zd) == np.sign(stg.exposure - stg.threshold_exposure)).all() and (zd.abs() > 3).all())
    checks.append(_check("s3_staging_threshold", bool((zr < 4).all() and (zi < 4).all()) and sign_ok,
                         f"ramp and immediate MC vs exact max |z| {max(zr.max(), zi.max()):.2f} (tol 4); ramp minus "
                         "immediate has the sign of e - 1.5 p/sigma^2 (threshold "
                         f"{stg.threshold_exposure.iloc[0]:.2f}) at every e, exact and MC (paired z "
                         + ", ".join(f"{v:+.1f}" for v in zd) + "; tol |z| > 3)"))
    try:
        cg, cm = dev_correlations()
        write_csv("s3_dev_corr_groups", cg, out)
        write_csv("s3_dev_corr_pairs", cm, out)
        res["dev_groups"] = cg[["group", "N", "mean_vol", "mean_pairwise_corr", "basket_vol", "gamma_star",
                                "L2_gamma_star", "L3_gamma_star"]].to_dict("records")
    except FileNotFoundError as e:
        res["dev_note"] = f"DEV files missing: {e}"
    write_json("s3_summary", res, out)
    return res

# =====================================================================================================================
# Section 4: exits under optional stopping
# =====================================================================================================================


def cycle_exit_tau(V: np.ndarray, tp: float | None = None, sl: float | None = None) -> np.ndarray:
    """First close (1-based) at which the cumulative fund value V (cycles x H) reaches 1 + tp or 1 - sl; H if never."""
    H = V.shape[1]
    hit = np.zeros(V.shape, bool)
    if tp is not None:
        hit |= V >= 1.0 + tp
    if sl is not None:
        hit |= V <= 1.0 - sl
    any_ = hit.any(axis=1)
    return np.where(any_, hit.argmax(axis=1) + 1, H)


def s4_exit_compare(n_paths: int = 4000, years: int = 20, H: int = 63, Ls=(1, 2, 3), models=MODELS,
                    tps=(0.05, 0.10, 0.20), sls=(0.10, 0.20), mu: float = MKT["mu"], sigma: float = MKT["sigma"],
                    r: float = MKT["r"], seed: int = SEED + 40) -> pd.DataFrame:
    """Cycles of H sessions: buy the L-fund at a cycle's first close, exit at the first close where the fund is up
    tp (take-profit), down sl (stop) or at the cycle end, hold T-bills for the rest of the cycle. The time-matched
    control exits the same cycles after a holding time drawn by permuting the rule's holding times across all cycles
    (same distribution, independent of the path). Growth per year = summed log wealth / years, mean over paths, with
    the Monte Carlo SE across paths; diff = rule - control on the same paths (paired). A path on which the fund hit the
    zero floor while held has log wealth minus infinity: such paths are counted (n_paths_wiped, for the rule and the
    control) and left out of the means, so growth is 'given no wipe-out' and the paired diff uses pairs where neither
    policy was wiped out."""
    rows = []
    n_cyc = max(1, round(years * TD / H))
    n_days = n_cyc * H
    yrs = n_days / TD
    rf_d = math.expm1(r * DT)
    lrf = math.log1p(rf_d)
    for mi, model in enumerate(models):
        R, info = simulate_index(model, np.random.default_rng(seed + 100 * mi), n_paths, n_days, mu, sigma)
        for L in Ls:
            F = fund_returns(R, L, rf_d, COST["spread"], default_er(L))
            V = np.cumprod(1.0 + F.reshape(n_paths * n_cyc, H), axis=1)
            with np.errstate(divide="ignore"):
                lV = np.log(V)
            idx = np.arange(n_paths * n_cyc)
            hold = lV[:, -1].reshape(n_paths, n_cyc).sum(1) / yrs
            fh = np.isfinite(hold)                          # a path whose fund hit the zero floor has log wealth -inf
            lf = np.log1p(F)
            g_d = float(lf[np.isfinite(lf)].mean())
            rows.append({"model": model, "L": L, "rule": "hold", "level": None, "growth": float(hold[fh].mean()),
                         "se": float(hold[fh].std(ddof=1) / math.sqrt(fh.sum())), "time_in_market": 1.0,
                         "control_growth": None, "diff_vs_control": None, "se_diff": None, "z_diff": None,
                         "p_hit": None, "n_cycles": n_paths * n_cyc, "H": H, "years": yrs, "g_daily": g_d,
                         "n_paths_wiped": int((~fh).sum()), "n_paths_wiped_control": None,
                         "zero_floor_days": int((F <= -1.0).sum())})
            prng = np.random.default_rng(seed + 100 * mi + 7 * L)
            specs = [("tp", x, None) for x in tps] + [("sl", None, y) for y in sls] + [("tp_sl", 0.10, 0.10)]
            for kind, tp, sl in specs:
                tau = cycle_exit_tau(V, tp, sl)
                val = lV[idx, tau - 1] + (H - tau) * lrf
                tau_m = prng.permutation(tau)
                val_m = lV[idx, tau_m - 1] + (H - tau_m) * lrf
                g = val.reshape(n_paths, n_cyc).sum(1) / yrs
                gm = val_m.reshape(n_paths, n_cyc).sum(1) / yrs
                ok = np.isfinite(g) & np.isfinite(gm)               # pairs where neither policy was wiped out
                fg, fm, both = np.isfinite(g), np.isfinite(gm), ok & fh
                dlt = (g - gm)[ok]
                sed = float(dlt.std(ddof=1) / math.sqrt(ok.sum()))
                hit = tau < H
                exit_ret = np.expm1(lV[idx, tau - 1])
                row = {"model": model, "L": L, "rule": kind, "level": f"tp{tp}" if kind == "tp" else (
                       f"sl{sl}" if kind == "sl" else f"tp{tp}/sl{sl}"), "growth": float(g[fg].mean()),
                       "se": float(g[fg].std(ddof=1) / math.sqrt(fg.sum())), "time_in_market": float(tau.mean() / H),
                       "control_growth": float(gm[fm].mean()), "diff_vs_control": float(dlt.mean()), "se_diff": sed,
                       "z_diff": float(dlt.mean() / sed) if sed > 0 else 0.0,
                       "diff_vs_hold": float((g - hold)[both].mean()), "p_hit": float(hit.mean()),
                       "n_cycles": n_paths * n_cyc, "H": H, "years": yrs, "g_daily": g_d,
                       "n_paths_wiped": int((~fg).sum()), "n_paths_wiped_control": int((~fm).sum()),
                       "zero_floor_days": int((F <= -1.0).sum())}
                if sl is not None:
                    stop = (tau < H) & (exit_ret < 0)
                    if stop.any():
                        row.update(stop_exit_mean=float(exit_ret[stop].mean()),
                                   stop_exit_p05=float(np.quantile(exit_ret[stop], 0.05)),
                                   stop_exit_min=float(exit_ret[stop].min()),
                                   stop_overshoot_mean=float((exit_ret[stop] + sl).mean()))
                rows.append(row)
        del R, info
    return pd.DataFrame(rows)


def s4_wald(n_paths: int = 200_000, n_days: int = 63, Ls=(1, 2, 3), mu: float = MKT["mu"], sigma: float = 0.25,
            r: float = MKT["r"], seed: int = SEED + 41) -> pd.DataFrame:
    """Wald's identity for the discrete fund under iid daily GBM: for any bounded stopping time tau <= T,
    E[log V_T] = g_d E[tau] + log(1 + rf) E[T - tau], g_d = E[log(1 + F)] (exact by Gauss-Hermite). z of the mean of
    D = sum_{t <= tau} log(1 + F_t) - g_d tau (E[D] = 0)."""
    rng = np.random.default_rng(seed)
    rf_d = math.expm1(r * DT)
    m, s = (mu - 0.5 * sigma ** 2) * DT, sigma * math.sqrt(DT)
    rows = []
    R = np.expm1(m + s * rng.standard_normal((n_paths, n_days)))
    for L in Ls:
        er = default_er(L)
        g_d = gh_expect(lambda x: np.log1p(rf_d + L * (np.expm1(x) - rf_d) - (borrow_units(L) * COST["spread"] + er)
                                           * DT), m, s)
        F = fund_returns(R, L, rf_d, COST["spread"], er)
        lV = np.cumsum(np.log1p(F), axis=1)
        V = np.exp(lV)
        run_max = np.maximum.accumulate(np.maximum(V, 1.0), axis=1)
        rules = {"time": np.full(n_paths, n_days), "tp10": cycle_exit_tau(V, 0.10), "sl10": cycle_exit_tau(V, None, 0.10),
                 "tp10_sl10": cycle_exit_tau(V, 0.10, 0.10), "tp5": cycle_exit_tau(V, 0.05)}
        tr = V <= 0.9 * run_max
        rules["trail10"] = np.where(tr.any(1), tr.argmax(1) + 1, n_days)
        for name, tau in rules.items():
            lt = lV[np.arange(n_paths), tau - 1]
            D = lt - g_d * tau
            se = float(D.std(ddof=1) / math.sqrt(n_paths))
            logV = lt + math.log1p(rf_d) * (n_days - tau)
            pred = g_d * tau.mean() + math.log1p(rf_d) * (n_days - tau.mean())
            rows.append({"L": L, "rule": name, "E_tau": float(tau.mean()), "E_logV": float(logV.mean()),
                         "pred_wald": pred, "mean_D": float(D.mean()), "se_D": se,
                         "z": float(D.mean() / se) if se > 0 else 0.0, "g_daily": g_d})
    return pd.DataFrame(rows)


def underlying_move_for_fund_target(x: float, L: float, sigma: float, tau_years: float, r: float = 0.04,
                                    spread: float = COST["spread"], er=None, rv=None) -> float:
    """Index move needed for the fund to be up x after tau years: from log V = L log S - (L^2 - L)/2 RV
    - ((L - 1) r + b(L) s + ER) tau, log S = [log(1 + x) + (L^2 - L)/2 RV + ((L - 1) r + b s + ER) tau] / L,
    with RV = sigma^2 tau unless the realized variance is given."""
    er = default_er(L) if er is None else er
    rv = sigma ** 2 * tau_years if rv is None else rv
    c = (L - 1) * r + borrow_units(L) * spread + er
    return math.expm1((math.log1p(x) + 0.5 * (L * L - L) * rv + c * tau_years) / L)


def s4_tp_map(Ls=(2, 3, -2, -3), xs=(0.05, 0.10, 0.20, 0.50), sigmas=(0.15, 0.25, 0.40, 0.60),
              taus=(21, 63, 252), r: float = 0.04) -> pd.DataFrame:
    rows = []
    for L in Ls:
        for x in xs:
            for sg in sigmas:
                for td in taus:
                    u = underlying_move_for_fund_target(x, L, sg, td * DT, r)
                    rows.append({"L": L, "fund_target": x, "sigma": sg, "tau_days": td, "r": r,
                                 "index_move_needed": u, "naive_x_over_L": x / L, "extra_vs_naive": u - x / L})
    return pd.DataFrame(rows)


def s4_tp_map_mc(L: float = 3.0, x: float = 0.10, sigma: float = 0.25, mu: float = 0.08, r: float = 0.04,
                 n_paths: int = 20_000, n_days: int = 252, seed: int = SEED + 42) -> dict:
    """At close-monitored take-profit hits of the L-fund, the actual index move vs the mapping with the realized
    variance to the hit (should agree to the third-order term) and with sigma^2 tau."""
    rng = np.random.default_rng(seed)
    rf_d = math.expm1(r * DT)
    R = np.expm1((mu - 0.5 * sigma ** 2) * DT + sigma * math.sqrt(DT) * rng.standard_normal((n_paths, n_days)))
    F = fund_returns(R, L, rf_d, COST["spread"], COST["er_lev"])
    V = np.cumprod(1 + F, axis=1)
    tau = cycle_exit_tau(V, x)
    hit = tau < n_days
    i = np.where(hit)[0]
    t = tau[i]
    S = np.cumprod(1 + R, axis=1)[i, t - 1]
    rv = np.array([np.sum(R[a, :b] ** 2) for a, b in zip(i, t)])
    vx = V[i, t - 1] - 1
    pred_rv = np.array([underlying_move_for_fund_target(v, L, sigma, b * DT, math.log1p(rf_d) * TD, rv=q)
                        for v, b, q in zip(vx, t, rv)])
    pred_s = np.array([underlying_move_for_fund_target(v, L, sigma, b * DT, math.log1p(rf_d) * TD)
                       for v, b in zip(vx, t)])
    return {"L": L, "x": x, "sigma": sigma, "n_hits": int(hit.sum()), "p_hit": float(hit.mean()),
            "median_tau_days": float(np.median(t)), "mean_actual_index_move": float(np.mean(S - 1)),
            "naive_x_over_L": x / L, "mean_abs_err_realized_rv": float(np.mean(np.abs(S - 1 - pred_rv))),
            "mean_abs_err_sigma2_tau": float(np.mean(np.abs(S - 1 - pred_s))),
            "mean_fund_at_exit": float(np.mean(vx))}


def s4_barrier(Ls=(1, 2, 3), sigmas=(0.18, 0.30), mu: float = 0.08, r: float = 0.04, bands=((0.10, 0.10), (0.20, 0.10),
               (0.10, 0.20)), Ts=(63, 252), n_paths: int = 40_000, seed: int = SEED + 43) -> pd.DataFrame:
    """Fund at +x before -y before T: continuous closed form, the BGK-shifted closed form (daily closes) and a daily
    Monte Carlo. The fund's log NAV under GBM is a Brownian motion with drift g_L and volatility |L| sigma."""
    rng = np.random.default_rng(seed)
    rows = []
    rf_d = math.expm1(r * DT)
    for sg in sigmas:
        Tm = max(Ts)
        R = np.expm1((mu - 0.5 * sg ** 2) * DT + sg * math.sqrt(DT) * rng.standard_normal((n_paths, Tm)))
        for L in Ls:
            F = fund_returns(R, L, rf_d, COST["spread"], default_er(L))
            lV = np.cumsum(np.log1p(F), axis=1)
            nu = discrete_growth(L, mu, sg, math.log1p(rf_d) * TD) * DT        # per-session drift of log NAV
            s = abs(L) * sg * math.sqrt(DT)
            for x, y in bands:
                a, b = math.log1p(x), -math.log1p(-y)
                up, dn = lV >= a, lV <= -b
                for T in Ts:
                    u, d = up[:, :T], dn[:, :T]
                    fu = np.where(u.any(1), u.argmax(1), T + 1)
                    fd = np.where(d.any(1), d.argmax(1), T + 1)
                    p_mc = float(np.mean(fu < fd))
                    se = math.sqrt(max(p_mc * (1 - p_mc), 1e-12) / n_paths)
                    cf = two_barrier(a, b, nu, s, T)
                    bg = two_barrier(a + BGK * s, b + BGK * s, nu, s, T)
                    inf = two_barrier(a, b, nu, s)
                    rows.append({"sigma": sg, "L": L, "tp": x, "sl": y, "T_days": T, "p_up_mc_daily": p_mc, "se": se,
                                 "p_up_continuous": cf["p_up"], "p_up_bgk": bg["p_up"], "p_up_infinite": inf["p_up"],
                                 "p_none_bgk": bg["p_none"], "z_mc_vs_bgk": (p_mc - bg["p_up"]) / se,
                                 "z_mc_vs_continuous": (p_mc - cf["p_up"]) / se, "drift_per_day": nu,
                                 "vol_per_day": s, "driftless_b_over_ab": b / (a + b)})
    return pd.DataFrame(rows)

# ---- OU formulas (Bertram 2010; exit odds and exit times by the scale function) ---------------------------------


def ou_cycle_time(a: float, m: float, theta: float, sigma: float) -> float:
    """Expected duration of one trade cycle of an OU spread dX = -theta X dt + sigma dW (enter at a < 0, exit at m,
    wait for a again): pi/theta [erfi(m sqrt(theta)/sigma) - erfi(a sqrt(theta)/sigma)]. Derived here as the sum of
    the passage times a -> m and -m -> -a (ou_passage_time; check s4_ou_cycle_identity); Bertram (2010) poses the
    cycle as a first-passage problem (only its abstract was read)."""
    k = math.sqrt(theta) / sigma
    return math.pi / theta * (special.erfi(m * k) - special.erfi(a * k))


def ou_passage_time(a: float, b: float, theta: float, sigma: float) -> float:
    """E[first passage from a up to b > a] for dX = -theta X dt + sigma dW: (sqrt(pi)/theta) int_{a'}^{b'} e^{u^2}
    (1 + erf u) du, primes = x sqrt(theta)/sigma."""
    k = math.sqrt(theta) / sigma
    val = integrate.quad(lambda u: math.exp(u * u) * (1 + math.erf(u)), a * k, b * k, limit=200)[0]
    return math.sqrt(math.pi) / theta * val


def ou_exit(x0: float, lo: float, hi: float, theta: float, sigma: float, mean: float = 0.0, n: int = 4001) -> dict:
    """Two-sided exit of an OU dX = theta (mean - X) dt + sigma dW from (lo, hi): P(hi first) = S(x0)/S(hi) with scale
    density s(y) = exp(theta (y - mean)^2 / sigma^2), and E[exit time] = v(hi) p(x0) - v(x0), v(x) = int_lo^x s(y)
    M(y) dy, M(y) = int_lo^y 2 / (sigma^2 s(z)) dz (solves (sigma^2/2) u'' + theta (mean - x) u' = -1)."""
    y = np.linspace(lo, hi, n)
    z = theta * (y - mean) ** 2 / sigma ** 2
    zs = z - z.max()                                           # scale s up to a constant (cancels in P and in E)
    sc = np.exp(zs)
    S = integrate.cumulative_trapezoid(sc, y, initial=0.0)
    Mi = integrate.cumulative_trapezoid(2.0 / (sigma ** 2 * sc), y, initial=0.0)
    v = integrate.cumulative_trapezoid(sc * Mi, y, initial=0.0)
    p = S / S[-1]
    u = v[-1] * p - v
    return {"p_hi": float(np.interp(x0, y, p)), "e_tau": float(np.interp(x0, y, u))}


def ou_mc(x0: float, lo: float, hi: float, theta: float, sigma: float, mean: float = 0.0, dt: float = 0.01,
          n_paths: int = 40_000, t_max: float = 5000.0, seed: int = SEED + 44, bridge: bool = True) -> dict:
    """Exact-transition OU simulation on a grid dt. With bridge=True, a crossing between two grid points is detected
    with the Brownian-bridge probability exp(-2 (b - x_t)(b - x_{t+dt}) / (sigma^2 dt)) for each level b (exact for
    Brownian motion, first order for the OU), so the simulation estimates the CONTINUOUSLY monitored exit that the
    formulas describe. (A barrier shift is the other route: a discretely monitored level b behaves like a continuous
    level moved AWAY from the start by BGK x sigma sqrt(dt), so comparing a grid simulation with a continuous formula
    would need the simulated levels moved TOWARD the start.) Paths still alive at t_max are reported as unresolved."""
    rng = np.random.default_rng(seed)
    e = math.exp(-theta * dt)
    sd = sigma * math.sqrt((1 - e * e) / (2 * theta))
    v_b = sigma * sigma * dt
    x = np.full(n_paths, x0, float)
    t_exit = np.full(n_paths, np.nan)
    side = np.zeros(n_paths, np.int8)
    alive = np.ones(n_paths, bool)
    t = 0.0
    while alive.any() and t < t_max:
        t += dt
        ia = np.where(alive)[0]
        xo = x[ia]
        xn = mean + (xo - mean) * e + sd * rng.standard_normal(len(ia))
        x[ia] = xn
        up, dn = xn >= hi, xn <= lo
        if bridge:
            rest = ~(up | dn)
            pu = np.exp(-2.0 * np.maximum(hi - xo, 0.0) * np.maximum(hi - xn, 0.0) / v_b)
            pd_ = np.exp(-2.0 * np.maximum(xo - lo, 0.0) * np.maximum(xn - lo, 0.0) / v_b)
            u = rng.random(len(ia))
            up = up | (rest & (u < pu))
            dn = dn | (rest & (u >= pu) & (u < pu + pd_))
        done = up | dn
        side[ia[up]], side[ia[dn & ~up]] = 1, -1
        t_exit[ia[done]] = t
        alive[ia[done]] = False
    p = float(np.mean(side == 1))
    return {"p_hi_mc": p, "se_p": math.sqrt(max(p * (1 - p), 1e-12) / n_paths),
            "e_tau_mc": float(np.nanmean(t_exit)), "se_tau": float(np.nanstd(t_exit) / math.sqrt(n_paths)),
            "unresolved": float(np.mean(alive))}


def ou_cycle_mc(a: float, m: float, theta: float, sigma: float, dt: float = 0.01, n_paths: int = 20_000,
                seed: int = SEED + 45) -> dict:
    """Bertram's cycle by simulation: start at a, time to reach m, then time to return to a (bridge-corrected)."""
    up = ou_mc(a, a - 50 * sigma / math.sqrt(theta), m, theta, sigma, dt=dt, n_paths=n_paths, seed=seed)
    dn = ou_mc(m, a, m + 50 * sigma / math.sqrt(theta), theta, sigma, dt=dt, n_paths=n_paths, seed=seed + 1)
    tot = up["e_tau_mc"] + dn["e_tau_mc"]
    se = math.sqrt(up["se_tau"] ** 2 + dn["se_tau"] ** 2)
    return {"cycle_mc": tot, "se": se, "unresolved": max(up["unresolved"], dn["unresolved"])}


def bertram_optimal(theta: float, sigma: float, cost: float) -> dict:
    """Symmetric bands (a = -m) that maximize the expected return per unit time (m - a - c) / E[T] of the OU trading
    cycle (Bertram 2010's objective), by direct numerical maximization."""
    f = lambda m: -((2 * m - cost) / ou_cycle_time(-m, m, theta, sigma))          # noqa: E731
    sd = sigma / math.sqrt(2 * theta)
    res = optimize.minimize_scalar(f, bounds=(cost / 2 + 1e-9, 4 * sd), method="bounded")
    return {"m_star": float(res.x), "m_star_over_sd": float(res.x / sd), "rate": float(-res.fun),
            "cycle_time": ou_cycle_time(-res.x, res.x, theta, sigma), "stationary_sd": sd}


def ou_tp_sl_grid(theta: float = 0.05, sigma: float = 0.01, entry: float = -0.02, tps=(0.0, 0.005, 0.01, 0.02),
                  sls=(0.02, 0.04, 0.08), T_max: float = 252.0, n_paths: int = 20_000, seed: int = SEED + 46) -> pd.DataFrame:
    """A dip-buy on an OU price deviation (units: log price; time in sessions): enter at `entry` below the mean, exit
    at the mean + tp, at entry - sl, or at T_max. Per-trade mean, SD, Sharpe per trade and per session held (the
    Lipton-Lopez de Prado objective is the Sharpe of such a TP/SL pair; here it is computed by simulation)."""
    rng = np.random.default_rng(seed)
    e = math.exp(-theta)
    sd = sigma * math.sqrt((1 - e * e) / (2 * theta))
    rows = []
    for sl in sls:
        for tp in tps:
            x = np.full(n_paths, entry)
            pnl = np.full(n_paths, np.nan)
            tau = np.full(n_paths, T_max)
            alive = np.ones(n_paths, bool)
            for t in range(1, int(T_max) + 1):
                ia = np.where(alive)[0]
                if len(ia) == 0:
                    break
                x[ia] = x[ia] * e + sd * rng.standard_normal(len(ia))
                done = (x[ia] >= tp) | (x[ia] <= entry - sl) | (t == int(T_max))
                pnl[ia[done]] = x[ia[done]] - entry
                tau[ia[done]] = t
                alive[ia[done]] = False
            mu_t, sd_t = float(np.mean(pnl)), float(np.std(pnl))
            rows.append({"theta": theta, "sigma": sigma, "entry": entry, "tp_above_mean": tp, "sl_below_entry": sl,
                         "mean_pnl": mu_t, "sd_pnl": sd_t, "sharpe_per_trade": mu_t / sd_t if sd_t > 0 else np.nan,
                         "mean_sessions": float(tau.mean()), "pnl_per_session": mu_t / float(tau.mean()),
                         "p_tp": float(np.mean(pnl >= tp - entry - 1e-12)), "p_sl": float(np.mean(pnl <= -sl + 1e-12))})
    return pd.DataFrame(rows)


def s4(quick: bool = False, out: str = RESULTS) -> dict:
    checks = []
    w = s4_wald(n_paths=40_000 if quick else 200_000)
    write_csv("s4_wald", w, out)
    checks.append(_check("s4_wald_identity", bool((w.z.abs() < 4).all()),
                         f"max |z| of E[D] = 0 over {len(w)} rule x L cells: {w.z.abs().max():.2f} (tol 4)"))
    ex = s4_exit_compare(n_paths=600 if quick else 4000, years=10 if quick else 20)
    write_csv("s4_exits", ex, out)
    iid = ex[(ex.model.isin(["gbm", "merton"])) & (ex.rule != "hold")]
    checks.append(_check("s4_iid_tp_equals_time_matched", bool((iid.z_diff.abs() < 4).all()),
                         f"GBM and Merton (iid increments): max |z| of rule - time-matched {iid.z_diff.abs().max():.2f} "
                         "(tol 4: Wald)"))
    mr = ex[(ex.model.isin(["ou_level", "ar_neg"])) & (ex.rule == "tp")]
    mo = ex[(ex.model == "ar_pos") & (ex.rule == "tp")]
    checks.append(_check("s4_tp_sign_by_model", bool((mr.diff_vs_control > 0).mean() >= 0.75 and (mo.diff_vs_control < 0)
                                                     .mean() >= 0.75),
                         f"take-profit minus time-matched > 0 in {(mr.diff_vs_control > 0).mean():.2f} of reversal cells, "
                         f"< 0 in {(mo.diff_vs_control < 0).mean():.2f} of momentum cells (tol 0.75 each)"))
    tm = s4_tp_map()
    write_csv("s4_tp_map", tm, out)
    tmc = s4_tp_map_mc(n_paths=5000 if quick else 20_000)
    checks.append(_check("s4_tp_map_mc", tmc["mean_abs_err_realized_rv"] < 0.002,
                         f"index move at a 3x +10% hit vs mapping with realized variance: mean |err| "
                         f"{tmc['mean_abs_err_realized_rv']:.5f} (tol 0.002); with sigma^2 tau "
                         f"{tmc['mean_abs_err_sigma2_tau']:.4f}"))
    br = s4_barrier(n_paths=10_000 if quick else 40_000)
    write_csv("s4_barrier", br, out)
    checks.append(_check("s4_barrier_bgk", bool((br.z_mc_vs_bgk.abs() < 4).all() or (
        (br.p_up_mc_daily - br.p_up_bgk).abs() < 0.006).all()),
        f"daily MC vs BGK-shifted closed form: max |z| {br.z_mc_vs_bgk.abs().max():.2f}, max |diff| "
        f"{(br.p_up_mc_daily - br.p_up_bgk).abs().max():.4f}; vs unshifted max |diff| "
        f"{(br.p_up_mc_daily - br.p_up_continuous).abs().max():.4f}"))
    # OU checks
    ou_rows = []
    th, sg = 0.05, 0.01                                        # per session; half-life ln2/0.05 = 13.9 sessions
    for a, m in ((-0.02, 0.0), (-0.015, 0.015), (-0.03, 0.01)):
        cyc = ou_cycle_time(a, m, th, sg)
        mc = ou_cycle_mc(a, m, th, sg, dt=0.02 if quick else 0.01, n_paths=4000 if quick else 20_000)
        ou_rows.append({"check": "bertram_cycle", "a": a, "m": m, "theta": th, "sigma": sg, "formula": cyc,
                        "mc": mc["cycle_mc"], "se": mc["se"], "z": (mc["cycle_mc"] - cyc) / mc["se"],
                        "one_way_up_formula": ou_passage_time(a, m, th, sg),
                        "sum_of_passages_formula": ou_passage_time(a, m, th, sg) + ou_passage_time(-m, -a, th, sg),
                        "unresolved": mc["unresolved"]})
    for x0, lo, hi in ((-0.02, -0.04, 0.0), (-0.02, -0.06, 0.01), (0.0, -0.02, 0.02)):
        f = ou_exit(x0, lo, hi, th, sg)
        mc = ou_mc(x0, lo, hi, th, sg, dt=0.02 if quick else 0.01, n_paths=8000 if quick else 40_000)
        ou_rows.append({"check": "exit_prob", "a": lo, "m": hi, "x0": x0, "theta": th, "sigma": sg, "formula": f["p_hi"],
                        "mc": mc["p_hi_mc"], "se": mc["se_p"], "z": (mc["p_hi_mc"] - f["p_hi"]) / mc["se_p"]})
        ou_rows.append({"check": "exit_time", "a": lo, "m": hi, "x0": x0, "theta": th, "sigma": sg,
                        "formula": f["e_tau"], "mc": mc["e_tau_mc"], "se": mc["se_tau"],
                        "z": (mc["e_tau_mc"] - f["e_tau"]) / mc["se_tau"]})
    ou = pd.DataFrame(ou_rows)
    write_csv("s4_ou_checks", ou, out)
    tol = 4.0
    cyc_ok = bool(((ou.check != "bertram_cycle") | ((ou.formula - ou.sum_of_passages_formula).abs()
                                                    < 1e-6 * ou.formula.abs())).all())
    checks.append(_check("s4_ou_cycle_identity", cyc_ok, "Bertram cycle time = passage a->m + passage -m->-a "
                         "(OU symmetry; tol 1e-6 relative)"))
    checks.append(_check("s4_ou_formulas", bool((ou.z.abs() < tol).all() or ((ou.mc - ou.formula).abs()
                                                                            / ou.formula.abs() < 0.02).all()),
                         f"OU cycle time, exit odds and exit time: max |z| {ou.z.abs().max():.2f} (tol {tol}), max "
                         f"relative error {((ou.mc - ou.formula).abs() / ou.formula.abs()).max():.4f}"))
    bo = [dict(bertram_optimal(th, sg, c), cost=c) for c in (0.0005, 0.001, 0.002, 0.005)]
    write_csv("s4_bertram_optimal", pd.DataFrame(bo), out)
    grid = ou_tp_sl_grid(n_paths=4000 if quick else 20_000)
    write_csv("s4_ou_tp_sl_grid", grid, out)
    res = {"checks": checks, "tp_map_mc": tmc,
           "exits_tp_minus_control": {f"{k[0]}|{k[1]}": v for k, v in ex[ex.rule != "hold"].groupby(
               ["model", "rule"]).diff_vs_control.mean().round(5).to_dict().items()}}
    write_json("s4_summary", res, out)
    return res

# =====================================================================================================================
# Section 5: timing F (synthetic) and DEV volatility by state
# =====================================================================================================================


TIMING_RULES = ("sma200", "growth_filter", "voltarget", "half_kelly", "sma200_and_growth", "oracle")


def timing_weights(rule: str, P: np.ndarray, v: np.ndarray, L: float, info: dict, model: str, prem: float = 0.05,
                   r: float = MKT["r"], sigma_ref: float = MKT["sigma"]) -> np.ndarray:
    """Weight in the L-fund for session t+1, from a signal computed at close t (rest in T-bills): column t of the
    signal uses data through close t only, and the result is shifted one session. v: EWMA daily variance."""
    sig = np.sqrt(np.maximum(v, 1e-12) * TD)
    if rule == "sma200":
        s = sma_last(P, 200)
        w = (P > s).astype(float)
    elif rule == "growth_filter":
        w = (sig < zero_growth_vol(L, prem)).astype(float)
    elif rule == "voltarget":
        w = np.minimum(1.0, sigma_ref / sig)
    elif rule == "half_kelly":
        w = np.clip(0.5 * prem / sig ** 2 / L, 0.0, 1.0)
    elif rule == "sma200_and_growth":
        s = sma_last(P, 200)
        w = ((P > s) & (sig < zero_growth_vol(L, prem))).astype(float)
    elif rule == "oracle":
        w = np.zeros_like(P)
        if model == "garch":
            # in GARCH(1,1) the variance of session t+1, h[:, t+1], is a function of data through close t
            w[:, :-1] = (np.sqrt(info["h"][:, 1:] * TD) < zero_growth_vol(L, prem)).astype(float)
        elif model == "regime":
            w = (info["state"] == 0).astype(float)          # the state of session t, known at close t
        else:
            w = np.ones_like(P)
    else:
        raise ValueError(rule)
    out = np.zeros_like(w)
    out[:, 1:] = np.nan_to_num(w[:, :-1])                   # decided at close t, held over session t + 1
    return out


def policy_log_returns(F: np.ndarray, w: np.ndarray, rf_d: float, cost_side: float) -> np.ndarray:
    """Daily log returns of w in the fund and 1 - w in T-bills, rebalanced at each close, with a proportional cost on
    |w_t - w_{t-1}| (fraction of wealth traded)."""
    dw = np.abs(np.diff(w, axis=1, prepend=w[:, :1]))
    return np.log1p(w * F + (1 - w) * rf_d) + np.log1p(-cost_side * dw)


def s5_timing(n_paths: int = 2000, years: int = 20, burn: int = 252, Ls=(1, 2, 3),
              models=("gbm", "garch", "regime", "merton", "ar_pos", "ou_level"), rules=TIMING_RULES,
              mu: float = MKT["mu"], sigma: float = MKT["sigma"], r: float = MKT["r"], prem: float = 0.05,
              seed: int = SEED + 50) -> pd.DataFrame:
    """Synthetic timing rules on L-funds against buy-and-hold and against a time-matched random control (the weight
    path of a different, independent path: the same time in the market and spell structure, unrelated to the returns
    it is applied to). Costs: 5 bp per side on fund trades (1 bp for L = 1). Reports growth/yr with SE, time in market,
    round trips/yr, tracking error vs buy-and-hold, excess vs buy-and-hold, years to t = 2 at that TE and excess, and
    the paired difference vs the control. Paths on which a policy's fund holding hit the zero floor (log wealth -inf)
    are counted and left out of the means (pairs: both sides finite)."""
    rows = []
    n_days = burn + years * TD
    rf_d = math.expm1(r * DT)
    for mi, model in enumerate(models):
        R, info = simulate_index(model, np.random.default_rng(seed + 100 * mi), n_paths, n_days, mu, sigma)
        P = np.cumprod(1 + R, axis=1)
        v = ewma_var(R, 0.94, (sigma ** 2) * DT)
        for L in Ls:
            cs = 0.0001 if L == 1 else 0.0005
            F = fund_returns(R, L, rf_d, COST["spread"], default_er(L))
            with np.errstate(divide="ignore"):
                bh = np.log1p(F)[:, burn:]
            g_bh = bh.sum(1) / years
            fb = np.isfinite(g_bh)                          # buy-and-hold paths that never hit the zero floor
            rows.append({"model": model, "L": L, "rule": "hold", "growth": float(g_bh[fb].mean()),
                         "se": float(g_bh[fb].std(ddof=1) / math.sqrt(fb.sum())), "time_in_market": 1.0,
                         "n_paths_wiped": int((~fb).sum())})
            for rule in rules:
                if rule == "oracle" and model not in ("garch", "regime"):
                    continue
                w = timing_weights(rule, P, v, L, info, model, prem, r, sigma)
                with np.errstate(divide="ignore", invalid="ignore"):
                    lr = policy_log_returns(F, w, rf_d, cs)[:, burn:]
                    wc = np.roll(w, 1, axis=0)                 # time-matched control: another path's weights
                    lc = policy_log_returns(F, wc, rf_d, cs)[:, burn:]
                g = lr.sum(1) / years
                gc = lc.sum(1) / years
                fg, fc = np.isfinite(g), np.isfinite(gc)
                okb, okc = fg & fb, fg & fc                    # pairs with no wipe-out on either side
                with np.errstate(invalid="ignore"):
                    dif = (lr - bh)[okb]
                te = float(np.mean(dif.std(axis=1, ddof=1)) * math.sqrt(TD))
                exc = (g - g_bh)[okb]
                d2 = (g - gc)[okc]
                ex_m = float(exc.mean())
                rows.append({"model": model, "L": L, "rule": rule, "growth": float(g[fg].mean()),
                             "se": float(g[fg].std(ddof=1) / math.sqrt(fg.sum())),
                             "time_in_market": float(w[:, burn:].mean()),
                             "round_trips_per_year": float(np.abs(np.diff(w[:, burn:], axis=1)).sum(1).mean() / 2 / years),
                             "te_vs_hold": te, "excess_vs_hold": ex_m,
                             "se_excess": float(exc.std(ddof=1) / math.sqrt(okb.sum())),
                             "years_to_t2": (2 * te / ex_m) ** 2 if ex_m > 0 else math.inf,
                             "control_growth": float(gc[fc].mean()), "diff_vs_control": float(d2.mean()),
                             "se_diff_control": float(d2.std(ddof=1) / math.sqrt(okc.sum())),
                             "n_paths_wiped": int((~fg).sum()), "n_paths_wiped_control": int((~fc).sum())})
        del R, P, v, info
    return pd.DataFrame(rows)


def years_needed(te: float, excess: float, z: float = 2.0) -> float:
    """Years for the mean excess to reach t = z when the annual tracking error is te: N = (z te / excess)^2."""
    return (z * te / excess) ** 2 if excess > 0 else math.inf


def s5_power_table(tes=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40), excesses=(0.01, 0.02, 0.03, 0.05, 0.08, 0.10)) -> pd.DataFrame:
    rows = []
    for te in tes:
        for ex in excesses:
            rows.append({"te": te, "excess": ex, "years_t2": years_needed(te, ex, 2.0),
                         "years_80pct_power_one_sided_2.5pct": years_needed(te, ex, 1.959964 + 0.841621),
                         "t_on_DEV_33y": ex * math.sqrt(33) / te, "t_on_HOLDOUT_7.9y": ex * math.sqrt(7.9) / te})
    return pd.DataFrame(rows)


def dev_vol_by_state(syms=("^GSPC", "^NDX", "^RUT", "^SOX", "^DJI")) -> pd.DataFrame:
    """DEV realized volatility of the next session by state at the previous close: above vs below the 200-session
    average (warm-up from 1985 where the series starts earlier), and by DEV VIX tercile (1990-2018). Also the
    frequency of -3% and -5% sessions by state. Volatility and frequencies only."""
    vix = load_fred_dev("VIXCLS")
    v = vix[vix.index >= VIX_DEV_START]
    q1, q2 = np.quantile(v.values, [1 / 3, 2 / 3])
    rows = []
    for s in syms:
        px = load_dev(s, "close")
        r = px.pct_change()
        sm = px.rolling(200).mean()
        above = (px > sm).where(sm.notna()).shift(1)
        lr = np.log1p(r)
        df = pd.DataFrame({"lr": lr, "r": r, "above": above, "vix": vix.reindex(px.index).ffill().shift(1)}).dropna(
            subset=["lr", "above"])
        df = df[df.index >= DEV_START]
        for state, g in (("above_200d", df[df.above == True]), ("below_200d", df[df.above == False])):   # noqa: E712
            rows.append({"series": s, "state": state, "share_of_days": len(g) / len(df), "n_days": len(g),
                         "realized_vol": float(g.lr.std() * math.sqrt(TD)),
                         "freq_le_-3pct": float((g.r <= -0.03).mean()), "freq_le_-5pct": float((g.r <= -0.05).mean()),
                         **{f"quad_drag_{L}x": 0.5 * (L * L - L) * float(g.lr.var() * TD) for L in (2, 3)}})
        dv = df[(df.index >= VIX_DEV_START) & df.vix.notna()]
        for name, g in (("vix_low", dv[dv.vix <= q1]), ("vix_mid", dv[(dv.vix > q1) & (dv.vix <= q2)]),
                        ("vix_high", dv[dv.vix > q2])):
            rows.append({"series": s, "state": name, "share_of_days": len(g) / len(dv), "n_days": len(g),
                         "realized_vol": float(g.lr.std() * math.sqrt(TD)),
                         "freq_le_-3pct": float((g.r <= -0.03).mean()), "freq_le_-5pct": float((g.r <= -0.05).mean()),
                         **{f"quad_drag_{L}x": 0.5 * (L * L - L) * float(g.lr.var() * TD) for L in (2, 3)},
                         "vix_cut_low": q1, "vix_cut_high": q2})
    return pd.DataFrame(rows)


def state_breakeven(vs: pd.DataFrame, premiums=(0.03, 0.05, 0.07), Ls=(1, 2, 3), r: float = MKT["r"]) -> pd.DataFrame:
    """Per state of a partition (trend: above / below the 200-session average; VIX terciles) with share pi_s and
    next-session realized volatility sigma_s (descriptive DEV inputs from dev_vol_by_state):
      m*_s(L) = L sigma_s^2 / 2 + (b(L) s + ER) / L, the premium mu - r below which holding the L-fund in that state
              grows slower than cash (section 2's break-even vs cash with the state's volatility);
    and, under an ASSUMED premium p that is the same in every state (not measured: a pre-registered test must measure
    the premium by state), the growth-optimal L in {0, 1, 2, 3} per state and the gain per year of switching L by
    state over a fixed L: sum_s pi_s [g(L*_s; sigma_s) - g(L; sigma_s)] >= 0. Turnover and lag costs are not in it."""
    rows = []
    part = {"trend": ("above_200d", "below_200d"), "vix": ("vix_low", "vix_mid", "vix_high")}
    for s in vs.series.unique():
        for pname, states in part.items():
            g = vs[(vs.series == s) & (vs.state.isin(states))].set_index("state")
            if len(g) != len(states):
                continue
            pi = (g.share_of_days / g.share_of_days.sum()).to_dict()
            sg = g.realized_vol.to_dict()
            for st in states:
                row = {"series": s, "partition": pname, "state": st, "share": pi[st], "sigma": sg[st]}
                for L in Ls:
                    row[f"breakeven_prem_{L}x"] = breakeven_vs_cash(L, sg[st])
                for p in premiums:
                    gs = {L: growth_rate(L, r + p, sg[st], r) for L in (0,) + tuple(Ls)}
                    row[f"best_L_prem{p:.2f}"] = max(gs, key=gs.get)
                rows.append(row)
            for p in premiums:
                best = {st: max(growth_rate(L, r + p, sg[st], r) for L in (0,) + tuple(Ls)) for st in states}
                summ = {"series": s, "partition": pname, "state": f"switching_gain_prem{p:.2f}", "share": 1.0}
                for L in Ls:
                    summ[f"gain_vs_fixed_{L}x"] = float(sum(pi[st] * (best[st] - growth_rate(L, r + p, sg[st], r))
                                                            for st in states))
                rows.append(summ)
    return pd.DataFrame(rows)


def s5(quick: bool = False, out: str = RESULTS) -> dict:
    checks = []
    tm = s5_timing(n_paths=300 if quick else 2000, years=10 if quick else 20)
    write_csv("s5_timing", tm, out)
    g = tm[(tm.model == "gbm") & (tm.rule != "hold")]
    zc = (g.diff_vs_control / g.se_diff_control.where(g.se_diff_control > 0)).abs().fillna(0.0)
    checks.append(_check("s5_gbm_no_timing_value", bool((zc < 4).all()),
                         f"GBM: max |z| of rule - time-matched control {zc.max():.2f} (tol 4; any non-anticipating rule "
                         "earns time-in-market x the fund's growth)"))
    rg = tm[(tm.model == "regime") & (tm.rule == "oracle")]
    checks.append(_check("s5_regime_oracle_positive", bool((rg.diff_vs_control > 0).all()),
                         "regime model: knowing the state beats the time-matched control at every L"))
    pt = s5_power_table()
    write_csv("s5_power", pt, out)
    res = {"checks": checks}
    try:
        vs = dev_vol_by_state()
        write_csv("s5_dev_vol_by_state", vs, out)
        res["dev_vol_by_state"] = vs[["series", "state", "share_of_days", "realized_vol"]].round(4).to_dict("records")
        sb = state_breakeven(vs)
        write_csv("s5_state_breakeven", sb, out)
        st_rows = sb[~sb.state.str.startswith("switching_gain")]
        gap = max(abs(growth_rate(L, MKT["r"] + float(rw[f"breakeven_prem_{L}x"]), float(rw.sigma), MKT["r"]) - MKT["r"])
                  for _, rw in st_rows.iterrows() for L in (1, 2, 3))
        gains = sb[sb.state.str.startswith("switching_gain")][[f"gain_vs_fixed_{L}x" for L in (1, 2, 3)]]
        checks.append(_check("s5_state_breakeven_identity", gap < 1e-12 and bool((gains.values >= -1e-15).all()),
                             f"g_L at the state break-even premium equals cash to {gap:.1e} (tol 1e-12); switching "
                             "gains >= 0 in every partition (state-wise optimum dominates any fixed L)"))
        gspc = sb[(sb.series == "^GSPC") & (sb.partition == "trend")]
        res["state_breakeven_gspc_trend"] = gspc.round(4).to_dict("records")
    except FileNotFoundError as e:
        res["dev_note"] = f"DEV files missing: {e}"
    write_json("s5_summary", res, out)
    return res

# =====================================================================================================================
# Section 6: short-horizon reversal arithmetic (synthetic)
# =====================================================================================================================


def ar1_conditional_sum(d: float, phi: float, k: int, m: float = 0.0) -> float:
    """E[sum_{j=1..k} x_{t+j} | x_t = d] for AR(1) log returns with mean m: k m + phi (1 - phi^k)/(1 - phi) (d - m)."""
    return k * m + phi * (1 - phi ** k) / (1 - phi) * (d - m)


def s6(quick: bool = False, out: str = RESULTS, seed: int = SEED + 60) -> dict:
    rng = np.random.default_rng(seed)
    sd = MKT["sigma"] * math.sqrt(DT)
    m = (MKT["mu"] - 0.5 * MKT["sigma"] ** 2) * DT
    rows = []
    n = 200_000 if quick else 1_000_000
    for phi in (-0.15, -0.08, -0.03, 0.03, 0.08):
        e = sd * math.sqrt(1 - phi ** 2) * rng.standard_normal((n // 1000, 1000 + 300))
        x = m + signal.lfilter([1.0], [1.0, -phi], e, axis=1)[:, 300:]
        for d in (-0.02, -0.03):
            sel = np.abs(x[:, :-5] - d) < 0.002
            nxt = np.stack([x[:, j:j - 5 if j < 5 else None] for j in range(1, 6)], axis=0)
            for k in (1, 5):
                s = nxt[:k].sum(0)[sel]
                f = ar1_conditional_sum(d, phi, k, m)
                rows.append({"phi": phi, "drop": d, "k": k, "formula": f,
                             "formula_at_mean_drop": ar1_conditional_sum(float(x[:, :-5][sel].mean()), phi, k, m),
                             "mc": float(s.mean()), "se": float(s.std(ddof=1) / math.sqrt(sel.sum())),
                             "n": int(sel.sum()), "lev3_expected_log_k": 3 * f - 0.5 * 6 * sd * sd * k
                             - k * (2 * (math.expm1(MKT["r"] * DT)) + (2 * COST["spread"] + COST["er_lev"]) * DT)})
    df = pd.DataFrame(rows)
    df["z"] = (df.mc - df.formula_at_mean_drop) / df.se
    write_csv("s6_ar1_reversal", df, out)
    res = {"checks": [_check("s6_ar1_formula", bool((df.z.abs() < 4).all()),
                             f"max |z| conditional k-day sum MC vs formula {df.z.abs().max():.2f} (tol 4)")]}
    write_json("s6_summary", res, out)
    return res

# =====================================================================================================================
# Section 7: closing rebalancing flows (current descriptive inputs only)
# =====================================================================================================================


FLOW_FUNDS = {"TQQQ": (3, "NDX"), "SQQQ": (-3, "NDX"), "QLD": (2, "NDX"), "QID": (-2, "NDX"),
              "UPRO": (3, "SPX"), "SPXL": (3, "SPX"), "SSO": (2, "SPX"), "SPXU": (-3, "SPX"), "SPXS": (-3, "SPX"),
              "SDS": (-2, "SPX"), "SH": (-1, "SPX"), "PSQ": (-1, "NDX"), "SOXL": (3, "SOX"), "SOXS": (-3, "SOX"),
              "USD": (2, "SOX"), "TECL": (3, "TECH"), "UDOW": (3, "DJI"), "TNA": (3, "RUT"), "TZA": (-3, "RUT")}


def rebalance_flow(L: float, R: float, aum: float) -> float:
    """Shares bought (+) or sold (-) at the close, in dollars, by a daily-reset fund with net assets aum (at the prior
    close) after an index return R: L (L - 1) R aum (Cheng and Madhavan 2009; Tuzun 2013 eq. for S_{t+1} - S'_t)."""
    return L * (L - 1) * R * aum


def rebalance_flow_check(n: int = 1000, seed: int = SEED + 70) -> float:
    """Exact check: exposure wanted after the move (L x new NAV) minus exposure carried (L x old NAV x (1 + R))."""
    rng = np.random.default_rng(seed)
    err = 0.0
    for _ in range(n):
        L = float(rng.choice([-3, -2, -1, 2, 3]))
        R = float(rng.normal(0, 0.02))
        A = float(rng.uniform(1e8, 3e10))
        nav1 = A * (1 + L * R)
        need = L * nav1 - L * A * (1 + R)
        err = max(err, abs(need - rebalance_flow(L, R, A)) / A)
    return err


def fetch_current_flow_inputs(out_dir: str = CUR_DIR, pause: float = 3.0) -> dict:
    """Current fund net assets from Yahoo's quote summary (descriptive inputs, read once; not a performance number)."""
    import yfinance as yf
    if _in_yahoo_window():
        raise SystemExit("production Yahoo window: not fetching")
    os.makedirs(out_dir, exist_ok=True)
    rows = {}
    for t in FLOW_FUNDS:
        try:
            info = yf.Ticker(t).info
            rows[t] = {"totalAssets": info.get("totalAssets"), "netAssets": info.get("netAssets"),
                       "averageVolume": info.get("averageVolume"), "previousClose": info.get("previousClose")}
        except Exception as e:                                # noqa: BLE001
            rows[t] = {"error": repr(e)[:200]}
        time.sleep(pause)
    obj = {"fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(), "source": "Yahoo Finance quoteSummary via yfinance",
           "funds": rows}
    with open(os.path.join(out_dir, "flow_inputs.json"), "w") as fh:
        json.dump(obj, fh, indent=1)
    return obj


def constituent_dollar_volume(symbols, end: str = "2026-12-17", n_sessions: int = 20) -> dict:
    """Mean daily dollar volume (as-traded close x volume) over the last n sessions to `end` of the given symbols
    from the fy price files on disk (descriptive input; a volume, not a return)."""
    tot, got, miss = [], [], []
    for s in symbols:
        p = os.path.join(OPTHIST, s.replace("-", ".") + ".parquet")
        if not os.path.exists(p):
            miss.append(s)
            continue
        df = pd.read_parquet(p, columns=["date", "close", "volume", "as_traded_mult"])
        df = df[pd.to_datetime(df["date"]) <= pd.Timestamp(end)].tail(n_sessions)
        if df.empty:
            miss.append(s)
            continue
        dv = (df["close"] * df["as_traded_mult"]) * (df["volume"] / df["as_traded_mult"])
        tot.append(float(dv.mean()))
        got.append(s)
    return {"dollar_volume_per_day": float(np.sum(tot)), "n_found": len(got), "n_missing": len(miss),
            "missing": miss, "window_end": end, "n_sessions": n_sessions}


def s7(quick: bool = False, out: str = RESULTS) -> dict:
    checks = [_check("s7_flow_formula_exact", rebalance_flow_check() < 1e-9,
                     "L(L-1) R A equals the exposure gap L NAV_1 - L A (1 + R) to 1e-9 of assets")]
    res = {"checks": checks}
    p = os.path.join(CUR_DIR, "flow_inputs.json")
    lists = os.path.join(CUR_DIR, "constituents.json")
    if os.path.exists(p):
        inp = json.load(open(p))
        cons = json.load(open(lists)) if os.path.exists(lists) else {}
        dv = {k: constituent_dollar_volume(v) for k, v in cons.items()}
        rows = []
        for t, (L, idx) in FLOW_FUNDS.items():
            f = inp["funds"].get(t, {})
            aum = f.get("totalAssets") or f.get("netAssets")
            if not aum:
                continue
            rows.append({"fund": t, "L": L, "index": idx, "aum": float(aum), "L(L-1)": L * (L - 1),
                         "flow_per_1pct_move": rebalance_flow(L, 0.01, float(aum))})
        df = pd.DataFrame(rows)
        agg = df.groupby("index").agg(aum=("aum", "sum"), flow_per_1pct=("flow_per_1pct_move", "sum")).reset_index()
        agg["constituent_dollar_volume"] = agg["index"].map(lambda i: dv.get(i, {}).get("dollar_volume_per_day"))
        agg["flow_share_of_daily_dollar_volume_per_1pct"] = agg.flow_per_1pct / agg.constituent_dollar_volume
        write_csv("s7_flows_by_fund", df, out)
        write_csv("s7_flows_by_index", agg, out)
        res.update(n_funds=int(len(df)), total_aum=float(df.aum.sum()),
                   total_flow_per_1pct=float(df.flow_per_1pct_move.sum()),
                   flow_per_1pct_over_aum=float(df.flow_per_1pct_move.sum() / df.aum.sum()))
        spx_dv = dv.get("SPX", {}).get("dollar_volume_per_day")
        if spx_dv:
            # all indices moving 1% together (Tuzun's convention), against the S&P 500 members' dollar volume, which
            # holds most NDX and all SOX-proxy names (a market-wide denominator; non-members are left out)
            res["total_flow_per_1pct_share_of_spx_member_dollar_volume"] = float(df.flow_per_1pct_move.sum() / spx_dv)
        res.update(fetched_utc=inp.get("fetched_utc"), by_index=agg.to_dict("records"),
                   dollar_volume_meta={k: {kk: vv for kk, vv in v.items() if kk != "missing"} for k, v in dv.items()})
    else:
        res["note"] = "no current inputs on disk; run `theory_letf.py fetch_flows` outside the Yahoo windows"
    write_json("s7_summary", res, out)
    return res

# =====================================================================================================================
# Section 8: testing and power
# =====================================================================================================================


def expected_max_sr(sr_sd: float, K: int) -> float:
    """E[max of K iid N(0, sr_sd^2)] ~ sr_sd ((1 - g) z(1 - 1/K) + g z(1 - 1/(K e))) (Bailey & Lopez de Prado 2014)."""
    if K <= 1:
        return 0.0
    return sr_sd * ((1 - EULER) * stats.norm.ppf(1 - 1.0 / K) + EULER * stats.norm.ppf(1 - 1.0 / (K * math.e)))


def lo_sharpe_se(sr: float, n: int) -> float:
    """Lo (2002) iid standard error of an estimated per-period Sharpe ratio: sqrt((1 + sr^2/2) / n)."""
    return math.sqrt((1 + 0.5 * sr * sr) / n)


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 1.0
    for i in range(m - 1, -1, -1):
        j = o[i]
        run = min(run, p[j] * m / (i + 1))
        adj[j] = run
    return adj


def nw_se_mean(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    s = float(x @ x) / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * float(x[k:] @ x[:-k]) / n
    return math.sqrt(max(s, 0.0) / n)


def s8(quick: bool = False, out: str = RESULTS, seed: int = SEED + 80) -> dict:
    rng = np.random.default_rng(seed)
    checks = []
    # (1) expected maximum Sharpe of K null trials
    n_obs = 2520
    rows = []
    for K in (10, 100, 1000):
        reps = 500 if quick else 5000
        # exact sampling of iid-normal sample means and variances: mean ~ N(0, 1/n), var ~ chi2(n-1)/(n-1)
        mean = rng.standard_normal((reps, K)) / math.sqrt(n_obs)
        sdv = np.sqrt(rng.chisquare(n_obs - 1, (reps, K)) / (n_obs - 1))
        mx = (mean / sdv).max(axis=1)
        f = expected_max_sr(1 / math.sqrt(n_obs), K)
        rows.append({"K": K, "n_obs": n_obs, "formula_daily": f, "mc_mean_daily": float(mx.mean()),
                     "rel_err": float(mx.mean() / f - 1), "formula_annual": f * math.sqrt(TD)})
    em = pd.DataFrame(rows)
    write_csv("s8_expected_max_sharpe", em, out)
    checks.append(_check("s8_expected_max_sr", bool((em.rel_err.abs() < 0.05).all()),
                         f"max relative error of the E[max SR] approximation {em.rel_err.abs().max():.3f} (tol 0.05)"))
    # (2) Lo (2002) SE and Newey-West under AR(1)
    n = 1000
    srs, nwr = [], []
    for _ in range(300 if quick else 2000):
        x = 0.05 + rng.standard_normal(n)
        srs.append(x.mean() / x.std(ddof=1))
    lo_ok = abs(np.std(srs) / lo_sharpe_se(0.05, n) - 1)
    for _ in range(200 if quick else 1000):
        e = rng.standard_normal(n + 50)
        y = signal.lfilter([1.0], [1.0, -0.3], e)[50:]
        nwr.append((y.mean(), nw_se_mean(y, 10)))
    nwr = np.array(nwr)
    true_sd = float(nwr[:, 0].std())
    nw_ratio = float(nwr[:, 1].mean() / true_sd)
    iid_ratio = float(1.0 / math.sqrt(n * (1 - 0.3 ** 2)) / true_sd)      # sd(y)/sqrt(n) for AR(1), phi = 0.3
    checks.append(_check("s8_lo_and_nw", lo_ok < 0.08 and 0.85 < nw_ratio < 1.1,
                         f"Lo SE ratio MC/formula - 1 = {lo_ok:.3f} (tol 0.08); Newey-West(10) SE / true SD under AR(1) "
                         f"phi 0.3 = {nw_ratio:.3f} (tol 0.85-1.10); the iid SE would be {iid_ratio:.3f} of the truth"))
    # (3) PBO under the null and with one real edge (multitest.pbo_cscv, read only)
    sys.path.insert(0, os.path.join(REPO, "src"))
    from fearsignal.trading import multitest as MT                       # noqa: E402
    from fearsignal import spa as SPA                                    # noqa: E402
    pb = []
    for i in range(3 if quick else 10):
        M = rng.standard_normal((1600, 20)) * 0.01
        pb.append(MT.pbo_cscv(M, S=10)["pbo"])
    M = rng.standard_normal((1600, 20)) * 0.01
    M[:, 0] += 0.004
    pbo_edge = MT.pbo_cscv(M, S=10)["pbo"]
    checks.append(_check("s8_pbo", 0.3 < float(np.mean(pb)) < 0.7 and pbo_edge < 0.1,
                         f"PBO on pure noise (mean of {len(pb)}) {np.mean(pb):.3f} (tol 0.3-0.7); with one trial carrying a "
                         f"daily Sharpe of 0.4: {pbo_edge:.3f} (tol < 0.1)"))
    # (4) SPA size under the null (White's RC = p_u, Hansen's consistent p_c), plain and calibrated (read-only
    #     use of src/fearsignal/spa.py; its docstring reports that the plain SPA_c is oversized on crash-dominated
    #     project data and provides spa_calibrated)
    rej_c, rej_u, rej_cal = [], [], []
    n_plain = 60 if quick else 400
    for i in range(n_plain):
        d = rng.standard_normal((500, 10))
        o = SPA.spa(d, block=5.0, B=500, seed=i)
        rej_c.append(o["p_c"] < 0.10)
        rej_u.append(o["p_u"] < 0.10)
    for i in range(10 if quick else 100):
        d = rng.standard_normal((500, 10))
        rej_cal.append(SPA.spa_calibrated(d, block=5.0, B=99, R=99, seed=10_000 + i)["p_c_calibrated"] < 0.10)
    se_sz = math.sqrt(0.1 * 0.9 / n_plain)
    checks.append(_check("s8_spa_size", abs(float(np.mean(rej_c)) - 0.10) < 3 * se_sz + 0.02,
                         f"plain SPA_c rejection rate at nominal 10% under a null of 10 iid zero-mean rules (n 500, "
                         f"block 5, B 500): {np.mean(rej_c):.3f} over {n_plain} reps (tol 0.10 +- {3 * se_sz + 0.02:.3f}); "
                         f"White RC {np.mean(rej_u):.3f}; calibrated SPA_c (B = R = 99) {np.mean(rej_cal):.3f} over "
                         f"{len(rej_cal)} reps"))
    # (5) power tables
    pw = []
    for sr_e in (0.05, 0.10, 0.20, 0.30, 0.50, 1.00):
        pw.append({"per_episode_sharpe": sr_e, "episodes_t2": (2 / sr_e) ** 2,
                   "episodes_80pct_power_one_sided_2.5pct": ((1.959964 + 0.841621) / sr_e) ** 2,
                   "episodes_80pct_power_one_sided_5pct": ((1.644854 + 0.841621) / sr_e) ** 2})
    pwd = pd.DataFrame(pw)
    write_csv("s8_power_episodes", pwd, out)
    sim = []
    for sr_e in (0.2, 0.3):
        N = int(math.ceil(((1.644854 + 0.841621) / sr_e) ** 2))
        x = sr_e + rng.standard_normal((4000, N))
        t = x.mean(1) / (x.std(1, ddof=1) / math.sqrt(N))
        sim.append({"sr_e": sr_e, "N": N, "power_mc": float(np.mean(t > stats.t.ppf(0.95, N - 1)))})
    checks.append(_check("s8_power_formula", all(0.75 < s["power_mc"] < 0.85 for s in sim),
                         "simulated power at the formula's N: " + ", ".join(f"SR {s['sr_e']}: {s['power_mc']:.3f}"
                                                                           for s in sim) + " (tol 0.75-0.85)"))
    mde = []
    for te in (0.05, 0.10, 0.20, 0.30, 0.40):
        for name, yrs in (("DEV 1986-2018", 33.0), ("DEV VIX 1990-2018", 29.0), ("DEV VIX3M 2008-2018", 11.0),
                          ("HOLDOUT 2019-2026", 7.9), ("DEV+HOLDOUT", 40.9)):
            mde.append({"te": te, "window": name, "years": yrs,
                        "min_excess_t2": 2 * te / math.sqrt(yrs),
                        "min_excess_80pct_power_5pct_one_sided": (1.644854 + 0.841621) * te / math.sqrt(yrs)})
    write_csv("s8_min_detectable_excess", pd.DataFrame(mde), out)
    write_csv("s8_literature_power", literature_power(), out)
    ex = np.array([0.001, 0.008, 0.012, 0.04, 0.2, 0.03])
    res = {"checks": checks, "expected_max_sharpe": em.to_dict("records"), "power_sim": sim,
           "holm_example": {"p": ex.tolist(), "holm": holm(ex).tolist(), "bh": benjamini_hochberg(ex).tolist()}}
    try:
        res["dev_episodes"] = dev_episode_counts()
        vs = dev_vol_by_state()
        rp = registered_rule_power(vs)
        write_csv("s8_rule_power", rp, out)
        mcs = [rule_power_mc(vs, "^GSPC", rule, e0, n_days=400_000 if quick else 4_000_000, seed=SEED + 81 + i)
               for i, (rule, e0) in enumerate((("VIX 3 / 2 / 1 by tercile", 2.0), ("trend 2 above / 1 below", 2.0)))]
        res["rule_power_mc"] = mcs
        ok = all(abs(m["excess_mc"] - m["excess_formula"]) < 4 * m["se_excess_mc"] + 0.003
                 and abs(m["te_mc"] / m["te_formula"] - 1) < 0.02 for m in mcs)
        checks.append(_check("s8_rule_power_mc", ok, "; ".join(
            f"{m['rule']} vs fixed {m['e0']:g} (S&P 500 DEV states): excess MC {m['excess_mc']:+.4f} (SE "
            f"{m['se_excess_mc']:.4f}) vs formula {m['excess_formula']:+.4f}, TE MC {m['te_mc']:.4f} vs {m['te_formula']:.4f}"
            for m in mcs) + " (tol: 4 SE + 0.003; TE within 2%)"))
        ni, reg = registration_numbers(rp, out)
        write_csv("s8_noninferiority", ni, out)
        write_json("s8_registration", reg, out)
    except FileNotFoundError as e:
        res["dev_note"] = f"DEV files missing: {e}"
    write_json("s8_summary", res, out)
    return res


WINDOW_YEARS = {"DEV": 33.0, "HOLDOUT": 7.9, "DEV+HOLDOUT": 40.9}


def literature_power(sigma_d_annual: float = 0.1808, decay_keep: float = 0.42) -> pd.DataFrame:
    """Power arithmetic for effect sizes PUBLISHED in the literature (THEORY_LETF.md sections 5-8 give the sources):
    the years or episodes each would need for t = 2 and the t it would reach on our windows. Formula evaluations
    only, no data. decay_keep = 0.42 keeps 42% of an effect after publication (McLean-Pontiff: returns 58% lower
    after publication). sigma_d_annual: the S&P 500's DEV volatility, used to turn a mean into a Sharpe ratio."""
    rows = []
    # Harvey et al. (2018): regression intercept 0.64 bp a day, t 3.05 over 1927-2017 (91 years)
    t91, yrs91 = 3.05, 91.0
    rows.append({"effect": "volatility scaling, US equities (Harvey et al. 2018)", "unit": "years",
                 "annual_effect": 0.64e-4 * TD, "n_for_t2": yrs91 * (2 / t91) ** 2,
                 **{f"t_{k}": t91 * math.sqrt(v / yrs91) for k, v in WINDOW_YEARS.items()}})
    # 200-day rule on a 2x fund: tracking error about 22% (section 5 simulation), excess ASSUMED
    for ex in (0.03, 0.05, 0.07):
        rows.append({"effect": f"200-day rule on a 2x fund, TE 22%, assumed excess {ex:.0%}", "unit": "years",
                     "annual_effect": ex, "n_for_t2": years_needed(0.22, ex),
                     **{f"t_{k}": ex * math.sqrt(v) / 0.22 for k, v in WINDOW_YEARS.items()}})
    # turn of the month (McConnell-Xu 2008): 0.15% a day over a 4-day window, about 0 on other days
    m_ep = 4 * 0.0015
    sr_e = m_ep / (sigma_d_annual / math.sqrt(TD) * 2.0)
    months = {"DEV after the paper's sample (2006-2018)": 156, "DEV (1986-2018)": 396, "HOLDOUT (2019-01..2026-11)": 95}
    for keep, lab in ((1.0, "full size"), (decay_keep, f"{decay_keep:.0%} of size")):
        rows.append({"effect": f"turn of the month at 1x, {lab}", "unit": "monthly episodes",
                     "annual_effect": 12 * m_ep * keep, "per_episode_sharpe": keep * sr_e,
                     "n_for_t2": (2 / (keep * sr_e)) ** 2,
                     **{f"t_{k}": keep * sr_e * math.sqrt(v) for k, v in months.items()}})
    # pre-FOMC drift (Lucca-Moench 2015, staff report 512): 49 bp per meeting on the 2pm-to-2pm window, annualized
    # Sharpe 1.14, which their footnote 12 computes as sqrt(8) times the per-meeting Sharpe (8 meetings a year)
    sr_m = 1.14 / math.sqrt(8)
    rows.append({"effect": "pre-FOMC drift at 1x, as published (1994-2011)", "unit": "meetings",
                 "annual_effect": 8 * 0.0049, "per_episode_sharpe": sr_m, "n_for_t2": (2 / sr_m) ** 2,
                 "t_DEV after the paper's sample (2012-2018, 56 meetings)": sr_m * math.sqrt(56),
                 "t_HOLDOUT (about 63 meetings)": sr_m * math.sqrt(63)})
    # the close-to-close version (what daily closes can measure; it includes the announcement afternoon): about
    # 33 bp per meeting, annualized Sharpe 0.84 (same report, text on Table 2)
    sr_cc = 0.84 / math.sqrt(8)
    rows.append({"effect": "pre-FOMC drift at 1x, close-to-close as published (1994-2011)", "unit": "meetings",
                 "annual_effect": 8 * 0.0033, "per_episode_sharpe": sr_cc, "n_for_t2": (2 / sr_cc) ** 2,
                 "t_DEV after the paper's sample (2012-2018, 56 meetings)": sr_cc * math.sqrt(56),
                 "t_HOLDOUT (about 63 meetings)": sr_cc * math.sqrt(63)})
    # calendar rebalancing pressure (Harvey, Mazzoleni and Melone 2025): equity returns 17 bp lower over the next day
    # when stocks are overweight. Per-episode Sharpe = 0.0017 / the daily SD; DEV has 396 month-ends and HOLDOUT 95,
    # of which an ASSUMED half qualify (stocks ahead of bonds month to date); the rule avoids that next day
    sr_reb = 0.0017 / (sigma_d_annual / math.sqrt(TD))
    for keep, lab in ((1.0, "full size"), (decay_keep, f"{decay_keep:.0%} of size")):
        rows.append({"effect": f"month-end rebalancing pressure at 1x, {lab} (half of month-ends assumed to qualify)",
                     "unit": "qualifying month-ends", "annual_effect": 6 * 0.0017 * keep,
                     "per_episode_sharpe": keep * sr_reb, "n_for_t2": (2 / (keep * sr_reb)) ** 2,
                     "t_DEV (1986-2018)": keep * sr_reb * math.sqrt(396 * 0.5),
                     "t_HOLDOUT (2019-01..2026-11)": keep * sr_reb * math.sqrt(95 * 0.5)})
    # episodic rules on DEV: the smallest per-episode Sharpe a t of 2 can detect with n independent episodes
    for lab, n in (("S&P 500 down 3% or more (DEV)", 37), ("VIX above 30 (DEV)", 24), ("VIX up 30% in a day (DEV)", 25),
                   ("S&P 500 down 5% or more (DEV)", 9), ("minimum episode count [LEARNED]", 12)):
        rows.append({"effect": f"episodic rule: {lab}", "unit": "episodes", "n_episodes": n,
                     "min_detectable_per_episode_sharpe": 2 / math.sqrt(n)})
    return pd.DataFrame(rows)


REGISTERED_MAPS = {"trend 2 above / 1 below": {"above_200d": 2.0, "below_200d": 1.0},
                   "trend 2 above / 0 below": {"above_200d": 2.0, "below_200d": 0.0},
                   "trend 1 above / 0 below": {"above_200d": 1.0, "below_200d": 0.0},
                   "VIX 3 / 2 / 1 by tercile": {"vix_low": 3.0, "vix_mid": 2.0, "vix_high": 1.0},
                   "VIX 2 / 2 / 1 (top tercile only)": {"vix_low": 2.0, "vix_mid": 2.0, "vix_high": 1.0}}


def state_growth(e: float, prem: float, sigma: float, r: float = MKT["r"]) -> float:
    """Growth of exposure e held as the cheapest daily-rebalanced fund mix (section 2.9): r + e p - e^2 sigma^2/2 -
    cost(e). A daily-rebalanced mix is a daily-reset fund with leverage e and the mix's weighted cost."""
    if e == 0:
        return r
    return r + e * prem - 0.5 * e * e * sigma ** 2 - cheapest_mix(e)["cost"]


def registered_rule_power(vs: pd.DataFrame, prem: float = 0.05, maps=None, fixed=(1.0, 2.0),
                          r: float = MKT["r"]) -> pd.DataFrame:
    """Formula evaluation for the state-dependent exposure rules proposed for registration (THEORY_LETF.md,
    'Implications'). Exposure e_s in state s is held as the cheapest fund mix; it is compared with a fixed exposure e0
    (1, 2, and the rule's own time-average exposure, which isolates timing from the level of leverage). The premium p is
    ASSUMED and the same in every state (the test must measure it); the state shares pi_s and next-session
    volatilities sigma_s are the DEV descriptive inputs of dev_vol_by_state:
        excess = sum_s pi_s [g(e_s; sigma_s) - g(e0; sigma_s)]
        TE     = sqrt(sum_s pi_s (e_s - e0)^2 sigma_s^2)      (the exposure difference times the index return)
        years  = (2 TE / excess)^2,   t(Y) = excess sqrt(Y) / TE,
    with Y_DEV the years of DEV data in the partition. Rows 'kelly' give the Kelly exposure (p - s)/sigma_s^2 by state
    (kelly_leverage) and its half. Lag, turnover and a state-dependent premium are not in it."""
    maps = REGISTERED_MAPS if maps is None else maps
    rows = []
    for ser in vs.series.unique():
        for rule, emap in maps.items():
            g = vs[(vs.series == ser) & (vs.state.isin(list(emap)))].set_index("state")
            if len(g) != len(emap):
                continue
            pi = (g.share_of_days / g.share_of_days.sum()).to_dict()
            sg = g.realized_vol.to_dict()
            y_dev = float(g.n_days.sum()) / TD
            e_avg = float(sum(pi[st] * emap[st] for st in emap))
            for e0 in tuple(fixed) + (e_avg,):
                ex = float(sum(pi[st] * (state_growth(emap[st], prem, sg[st], r) - state_growth(e0, prem, sg[st], r))
                               for st in emap))
                te = math.sqrt(sum(pi[st] * (emap[st] - e0) ** 2 * sg[st] ** 2 for st in emap))
                rows.append({"series": ser, "rule": rule, "vs_fixed_exposure": e0,
                             "benchmark": "time-average exposure" if e0 == e_avg else f"fixed {e0:g}",
                             "assumed_premium": prem, "excess": ex, "te": te,
                             "years_t2": (2 * te / ex) ** 2 if ex > 0 and te > 0 else np.inf, "dev_years": y_dev,
                             "t_DEV": ex * math.sqrt(y_dev) / te if te > 0 else np.nan,
                             "t_HOLDOUT": ex * math.sqrt(7.9) / te if te > 0 else np.nan,
                             "t_DEV+HOLDOUT": ex * math.sqrt(y_dev + 7.9) / te if te > 0 else np.nan})
        for st, row in vs[vs.series == ser].set_index("state").iterrows():
            sig = float(row.realized_vol)
            k = kelly_leverage(r + prem, sig, r, COST["spread"])
            # the standard error with which DEV could estimate the premium IN that state: sigma_s / sqrt(years in state)
            rows.append({"series": ser, "rule": "kelly", "benchmark": st, "assumed_premium": prem, "kelly_exposure": k,
                         "half_kelly_exposure": 0.5 * k, "state_sigma": sig, "state_years": float(row.n_days) / TD,
                         "premium_se_in_state": sig / math.sqrt(float(row.n_days) / TD)})
    return pd.DataFrame(rows)


def rule_power_mc(vs: pd.DataFrame, series: str = "^GSPC", rule: str = "VIX 3 / 2 / 1 by tercile", e0: float = 2.0,
                  prem: float = 0.05, r: float = MKT["r"], n_days: int = 4_000_000, seed: int = SEED + 81) -> dict:
    """Monte Carlo check of registered_rule_power on synthetic days: i.i.d. states with the DEV shares, normal daily
    index returns with the state's volatility and mean (r + p)/252, and the rule's mix and the fixed mix held as
    daily-reset funds (cost(e)/252 a day). Paired: both use the same index returns."""
    emap = REGISTERED_MAPS[rule]
    states = list(emap)
    g = vs[(vs.series == series) & (vs.state.isin(states))].set_index("state")
    pi = (g.share_of_days / g.share_of_days.sum()).reindex(states).to_numpy(float)
    sig = g.realized_vol.reindex(states).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(states), size=n_days, p=pi)
    R = (r + prem) / TD + sig[idx] / math.sqrt(TD) * rng.standard_normal(n_days)
    rf = r / TD
    e_s = np.array([emap[s] for s in states], float)
    c_s = np.array([cheapest_mix(e)["cost"] for e in e_s], float) / TD
    F_rule = rf + e_s[idx] * (R - rf) - c_s[idx]
    F_fix = rf + e0 * (R - rf) - cheapest_mix(e0)["cost"] / TD
    d = np.log1p(F_rule) - np.log1p(F_fix)
    f = registered_rule_power(vs[vs.series == series], prem=prem, maps={rule: emap}, fixed=(e0,), r=r)
    f = f[(f.rule == rule) & (f.benchmark == f"fixed {e0:g}")].iloc[0]
    return {"rule": rule, "e0": e0, "n_days": n_days, "excess_mc": float(d.mean() * TD),
            "se_excess_mc": float(d.std(ddof=1) * TD / math.sqrt(n_days)), "excess_formula": float(f.excess),
            "te_mc": float((F_rule - F_fix).std(ddof=1) * math.sqrt(TD)), "te_formula": float(f.te)}


def noninferiority_power(excess: float, te: float, years: float, margin: float, alpha: float = 0.05) -> dict:
    """One-sided non-inferiority test of a rule against its benchmark. The annual excess is estimated with standard
    error SE = TE / sqrt(years); the rule passes when the lower one-sided (1 - alpha) bound, estimate - z SE, is above
    -margin, i.e. when the estimate exceeds z SE - margin. With estimate ~ N(true, SE^2):
        P(pass | true) = 1 - Phi((z SE - margin - true) / SE),
    which equals alpha at true = -margin (the error the test controls)."""
    se = te / math.sqrt(years)
    z = float(stats.norm.ppf(1 - alpha))
    thr = z * se - margin

    def p_pass(true: float) -> float:
        return float(1 - stats.norm.cdf((thr - true) / se))

    return {"se": se, "alpha": alpha, "pass_if_estimate_above": thr, "p_pass_if_assumed_excess_true": p_pass(excess),
            "p_pass_if_true_zero": p_pass(0.0), "p_pass_if_true_minus_margin": p_pass(-margin)}


def calendar_net_arithmetic(sigma: float = 0.1808, decay_keep: float = 0.42, costs=None, r: float = MKT["r"],
                            prem: float = 0.05) -> list:
    """Expected net gain of the two calendar rules per episode and per year, from their PUBLISHED sizes (formula only):
    - turn of the month (McConnell-Xu: an average daily market return of 0.15% over the 4-session window; a RAW
      return, T-bills included): raise exposure from 1 to e in the window, held as the cheapest mix. A fund's added
      exposure earns R - rf, so the gain is (e - 1) x 4 x (0.15% x keep - r/252): the published raw gain
      (e - 1) x 0.6% x keep minus the T-bill financing (e - 1) x 4 r/252 of the added exposure. Minus the extra
      variance drag (e^2 - 1) sigma^2 / 2 x 4/252, the extra fund cost (cost(e) - cost(1)) x 4/252, and two switches
      that each move (e - 1)/2 of capital between the 1x and the 3x fund. 12 windows a year.
    - month-end rebalancing pressure (Harvey-Mazzoleni-Melone: equity returns 17 bp LOWER the next day when stocks are
      overweight, i.e. 17 bp below the normal next-day return): drop exposure from 1 to 0 (1x fund to T-bills) for that
      session. The switch gives up the normal next-day premium prem/252, so the gain is 0.17% x keep - prem/252;
      minus a round trip in the 1x fund (no drag or fund-cost term: exposure falls). 6 qualifying month-ends a year (an
      assumption).
    `gain_raw` is the published size times keep; `financing` and `premium_forgone` are the terms above; `gain` is
    what the rule earns over the 1x fund before drag, fund cost and switching. (Verification of 2026-12-18: the first
    version used gain_raw as the gain, which omitted both terms.)"""
    costs = TURNOVER_COSTS if costs is None else costs
    dt4 = 4 / TD
    rows = []
    for keep, lab in ((1.0, "published size"), (decay_keep, f"{decay_keep:.0%} of size")):
        for cname, c1, cl in costs:
            for e in (2.0, 3.0):
                gain_raw = (e - 1) * 4 * 0.0015 * keep
                financing = (e - 1) * 4 * r / TD
                gain = gain_raw - financing
                drag = (e * e - 1) * sigma ** 2 / 2 * dt4
                fcost = (cheapest_mix(e)["cost"] - cheapest_mix(1.0)["cost"]) * dt4
                switch = 2 * (e - 1) / 2 * (c1 + cl)
                net = gain - drag - fcost - switch
                rows.append({"rule": f"turn of the month, exposure 1 -> {e:g} in the window", "size": lab,
                             "cost_case": cname, "gain_raw": gain_raw, "financing": financing, "premium_forgone": 0.0,
                             "gain": gain, "drag": drag, "fund_cost": fcost, "switching": switch,
                             "net_per_episode": net, "episodes_per_year": 12, "net_per_year": 12 * net})
            gain_raw = 0.0017 * keep
            forgone = prem / TD
            gain = gain_raw - forgone
            switch = 2 * c1
            rows.append({"rule": "month-end rebalancing, exposure 1 -> 0 for the next session", "size": lab,
                         "cost_case": cname, "gain_raw": gain_raw, "financing": 0.0, "premium_forgone": forgone,
                         "gain": gain, "drag": 0.0, "fund_cost": 0.0, "switching": switch,
                         "net_per_episode": gain - switch, "episodes_per_year": 6, "net_per_year": 6 * (gain - switch)})
    return rows


def registration_numbers(rp: pd.DataFrame, out: str = RESULTS, prem: float = 0.05, margins=(0.01, 0.02, 0.03),
                         single_stock_carry: float = 0.128) -> tuple:
    """Numbers quoted in the 'Implications for the pre-registration' of THEORY_LETF.md. Formula evaluations at an
    ASSUMED premium with DEV descriptive inputs only; no returns of any rule are computed.
    (1) Non-inferiority power of each exposure map against fixed exposure 1 (rows of registered_rule_power).
    (2) Shrunk Kelly exposure per index: L* = kelly_leverage at premium p and the index's DEV volatility, the
        shrinkage c* = t^2 / (1 + t^2) of (3.4) with t = p sqrt(years) / sigma, and c* L* (a heuristic cap: (3.4) is
        the optimal shrinkage of a premium ESTIMATED from `years` of data, applied here as if the 5% prior were such
        an estimate; it also ignores the spread).
    (3) The arithmetic drift a stock (or a basket) needs for a 2x fund on it to out-grow holding it, with the 2x
        single-stock funds' measured carry C [LEARNED 1.9]: g_2 - g_1 = mu - C - 1.5 sigma^2 >= 0, so mu >= C + 1.5 sigma^2.
    (4) The turn-of-the-month t on the clean months (DEV after the paper's sample plus HOLDOUT, 156 + 95 months)."""
    ni = []
    for _, row in rp[(rp.rule != "kelly") & (rp.benchmark == "fixed 1")].iterrows():
        for wname, yrs in (("DEV", float(row.dev_years)), ("DEV+HOLDOUT", float(row.dev_years) + 7.9)):
            for M in margins:
                ni.append({"series": row.series, "rule": row.rule, "benchmark": "fixed 1",
                           "assumed_premium": row.assumed_premium, "assumed_excess": row.excess, "te": row.te,
                           "window": wname, "years": yrs, "margin": M,
                           **noninferiority_power(float(row.excess), float(row.te), yrs, M)})
    reg = {"assumed_premium": prem, "noninferiority_rows": len(ni)}
    vd = pd.read_csv(os.path.join(out, "theory_letf_s2_dev_vol_by_decade.csv"))
    dev = vd[vd.period == "DEV 1986-2018"].set_index("series")
    kel = {}
    for ser in ("^GSPC", "^DJI", "^RUT", "^NDX", "^SOX"):
        sig = float(dev.loc[ser, "realized_vol"])
        yrs = float(dev.loc[ser, "n_days"]) / TD
        ls = kelly_leverage(MKT["r"] + prem, sig, MKT["r"], COST["spread"])
        t = prem * math.sqrt(yrs) / sig
        c = t * t / (1 + t * t)
        kel[ser] = {"sigma": sig, "years": yrs, "kelly": ls, "t_of_premium": t, "c_star": c, "shrunk_exposure": c * ls}
    reg["shrunk_kelly"] = kel
    ai = dev[dev.index.str.startswith("AI names median")]
    cg = pd.read_csv(os.path.join(out, "theory_letf_s3_dev_corr_groups.csv")).set_index("group")
    sig_cases = {"median AI stock (DEV)": float(ai.realized_vol.iloc[0]),
                 "39-name AI basket (2013-2018)": float(cg.loc["ai_all_with_2013_data", "basket_vol"]),
                 "S&P 500 (DEV)": float(dev.loc["^GSPC", "realized_vol"])}
    reg["two_x_single_stock_breakeven_mu"] = {k: {"sigma": s, "carry": single_stock_carry,
                                                  "mu_needed": single_stock_carry + 1.5 * s * s}
                                              for k, s in sig_cases.items()}
    lp = literature_power()
    tom = lp[lp.effect.str.startswith("turn of the month")]
    reg["turn_of_month_clean_t"] = {r_.effect: {"per_episode_sharpe": float(r_.per_episode_sharpe),
                                                "months": 156 + 95,
                                                "t": float(r_.per_episode_sharpe) * math.sqrt(156 + 95)}
                                    for _, r_ in tom.iterrows()}
    sig_spx = float(dev.loc["^GSPC", "realized_vol"])
    reg["calendar_net"] = calendar_net_arithmetic(sigma=sig_spx, prem=prem)
    # what the calendar rules earn over the 1x fund per episode (before drag, fund cost and switching), and its
    # per-episode Sharpe ratio: the registered turn-of-month test compares the window with the days outside it at
    # the same exposure, where the T-bill rate cancels; the rule's excess over the 1x fund does not cancel it.
    sd_d = sig_spx / math.sqrt(TD)
    rv1 = {}
    for keep, lab in ((1.0, "published size"), (0.42, "42% of size")):
        m_tom = 4 * (0.0015 * keep - MKT["r"] / TD)
        m_reb = 0.0017 * keep - prem / TD
        rv1[lab] = {"turn_of_month_excess_over_tbills_per_window": m_tom,
                    "turn_of_month_sharpe_per_window": m_tom / (2 * sd_d),
                    "turn_of_month_t_clean_months": m_tom / (2 * sd_d) * math.sqrt(156 + 95),
                    "month_end_gain_net_of_premium": m_reb, "month_end_sharpe": m_reb / sd_d,
                    "month_end_t_dev_198": m_reb / sd_d * math.sqrt(198)}
    reg["calendar_rule_vs_1x_before_costs"] = rv1
    # the hurdle of the episodic dip rule (exposure 1 -> 2 for 5 sessions entered in the top VIX tercile): extra
    # variance drag, extra fund cost and two switches, against the 5-session SD of the index in that state. The hurdle
    # is on the index's return OVER T-BILLS (the added exposure earns R - rf); on the raw index return add 5 r/252.
    kh = rp[(rp.rule == "kelly") & (rp.series == "^GSPC") & (rp.benchmark == "vix_high")]
    if len(kh):
        sh = float(kh.state_sigma.iloc[0])
        d5 = 5 / TD
        hur = {}
        for cname, c1, cl in TURNOVER_COSTS:
            drag = (4 - 1) * sh ** 2 / 2 * d5
            fc = (cheapest_mix(2.0)["cost"] - cheapest_mix(1.0)["cost"]) * d5
            sw = 2 * 0.5 * (c1 + cl)
            fin = 5 * MKT["r"] / TD
            hur[cname] = {"sigma_state": sh, "drag": drag, "fund_cost": fc, "switching": sw, "hurdle": drag + fc + sw,
                          "sd_5_sessions": sh * math.sqrt(d5), "hurdle_over_sd": (drag + fc + sw) / (sh * math.sqrt(d5)),
                          "financing_5_sessions": fin, "hurdle_raw_index_return": drag + fc + sw + fin,
                          "hurdle_raw_over_sd": (drag + fc + sw + fin) / (sh * math.sqrt(d5))}
        reg["dip_rule_hurdle"] = hur
    return pd.DataFrame(ni), reg


def _episodes(dates: pd.DatetimeIndex, gap: int = 20, cal: pd.DatetimeIndex | None = None) -> int:
    """Number of episodes: events more than `gap` sessions after the previous event start a new episode."""
    if len(dates) == 0:
        return 0
    pos = cal.get_indexer(dates) if cal is not None else np.arange(len(dates))
    return int(1 + np.sum(np.diff(pos) > gap))


def dev_episode_counts() -> dict:
    """DEV counts of event days and independent episodes (events within 20 sessions of the previous one join its
    episode): S&P 500 drops of 3% and 5%, VIX closes above 30 and 40, VIX jumps of 30% in a day. Frequencies only."""
    px = load_dev("^GSPC", "close")
    r = daily_returns(px)
    cal = r.index
    vix = load_fred_dev("VIXCLS")
    vix = vix[vix.index >= VIX_DEV_START]
    vcal = vix.index
    out = {}
    for th in (-0.03, -0.05):
        d = r.index[r <= th]
        out[f"spx_le_{th}"] = {"days": int(len(d)), "episodes_20s": _episodes(d, 20, cal)}
    for th in (30, 40):
        d = vix.index[vix > th]
        out[f"vix_gt_{th}"] = {"days": int(len(d)), "episodes_20s": _episodes(d, 20, vcal)}
    jump = vix.pct_change()
    d = jump.index[jump >= 0.30]
    out["vix_jump_ge_30pct"] = {"days": int(len(d)), "episodes_20s": _episodes(d, 20, vcal)}
    return out

# =====================================================================================================================
# Section 9: regime cut points on DEV
# =====================================================================================================================


# Trading-cost cases for switching exposure between a 1x and a 3x index fund, per side: the repo's assumptions
# ([LEARNED 3.6]: 5 bp for a stock-like 1x fund, 10 bp for a leveraged fund) and an ASSUMED low-cost case for the most
# liquid index funds (1 bp and 2 bp; not measured here).
TURNOVER_COSTS = (("repo assumption (5 bp / 10 bp a side)", 0.0005, 0.0010),
                  ("assumed low cost (1 bp / 2 bp a side)", 0.0001, 0.0002))


def exposure_turnover(states, emap: dict, days_per_year: int = TD) -> dict:
    """Per-year turnover of a state-dependent exposure rule from a daily state series: the number of state changes,
    the number of exposure changes, and the summed |change in exposure|. Held as a 1x + 3x mix (section 2.9), a change
    of exposure by d moves a weight d / 2 between the two funds, so the yearly trading cost is
    (summed |change| / 2) x (cost of selling one fund and buying the other)."""
    s = np.asarray(states)
    e = np.array([emap[x] for x in s], float)
    yrs = len(s) / days_per_year
    return {"state_changes_per_year": float(np.sum(s[1:] != s[:-1]) / yrs),
            "exposure_changes_per_year": float(np.sum(e[1:] != e[:-1]) / yrs),
            "abs_exposure_change_per_year": float(np.sum(np.abs(np.diff(e))) / yrs),
            "mean_spell_sessions": float(len(s) / (1 + np.sum(e[1:] != e[:-1])))}


def s9(quick: bool = False, out: str = RESULTS) -> dict:
    res = {"checks": []}
    vix = load_fred_dev("VIXCLS")
    vix = vix[vix.index >= VIX_DEV_START]
    yv = load_dev("^VIX", "close")
    yv = yv[yv.index >= VIX_DEV_START]
    both = pd.concat({"fred": vix, "yahoo": yv}, axis=1, join="inner")
    res["checks"].append(_check("s9_vix_sources_agree", float((both.fred - both.yahoo).abs().median()) < 0.05,
                                f"median |FRED VIXCLS - Yahoo ^VIX| {float((both.fred - both.yahoo).abs().median()):.4f}"))
    q = np.quantile(vix.values, [1 / 3, 2 / 3])
    res["vix_terciles_1990_2018"] = {"cut_low": float(q[0]), "cut_high": float(q[1]), "n_days": int(len(vix)),
                                     "first": vix.index[0], "last": vix.index[-1],
                                     "share_gt_20": float((vix > 20).mean()), "share_gt_30": float((vix > 30).mean()),
                                     "median": float(vix.median())}
    # how often the tercile state changes (an input to the trading-cost arithmetic, not a performance number)
    st_v = np.digitize(vix.values, q)                                    # 0 low, 1 mid, 2 high
    res["vix_tercile_turnover_1990_2018"] = {
        "map_3_2_1": exposure_turnover(st_v, {0: 3.0, 1: 2.0, 2: 1.0}),
        "map_2_2_1": exposure_turnover(st_v, {0: 2.0, 1: 2.0, 2: 1.0})}
    # a slower version of the top-tercile rule (hysteresis): enter 'high' when the VIX closes above the high tercile
    # cut, leave it when it closes below the DEV median. Its turnover, its DEV state shares and the S&P 500's
    # next-session volatility in each state (descriptive inputs), and (8.3) at the assumed 5% premium.
    med = float(vix.median())
    hi = np.zeros(len(vix), int)
    cur = 0
    for i, v in enumerate(vix.values):
        if cur == 0 and v > q[1]:
            cur = 1
        elif cur == 1 and v < med:
            cur = 0
        hi[i] = cur
    hys = pd.Series(hi, index=vix.index)
    spx = load_dev("^GSPC", "close")
    nxt = np.log(spx).diff().shift(-1)                                   # session t + 1, decided at the close of t
    j = pd.concat({"state": hys, "next": nxt}, axis=1, join="inner").dropna()
    j = j[j.index <= DEV_END]
    vs_h = pd.DataFrame([{"series": "^GSPC", "state": nm, "share_of_days": float((j.state == k).mean()),
                          "n_days": int((j.state == k).sum()),
                          "realized_vol": float(j.next[j.state == k].std(ddof=1) * math.sqrt(TD))}
                         for k, nm in ((0, "calm"), (1, "high"))])
    rp_h = registered_rule_power(vs_h, maps={"VIX 2 / 1 with hysteresis (enter above 20.74, leave below the median)":
                                             {"calm": 2.0, "high": 1.0}}, fixed=(1.0, 2.0))
    kel_h = {}
    for _, kr in vs_h.iterrows():                                        # Kelly and (3.4) shrinkage in each state
        kk = kelly_leverage(MKT["r"] + 0.05, float(kr.realized_vol), MKT["r"], COST["spread"])
        tt = 0.05 * math.sqrt(kr.n_days / TD) / float(kr.realized_vol)
        kel_h[kr.state] = {"kelly": kk, "t_of_premium": tt, "c_star": tt * tt / (1 + tt * tt),
                           "shrunk_kelly": kk * tt * tt / (1 + tt * tt)}
    res["vix_tercile_turnover_1990_2018"]["map_2_1_hysteresis"] = {
        **exposure_turnover(hi, {0: 2.0, 1: 1.0}), "exit_level": med, "entry_level": float(q[1]),
        "state_inputs": vs_h.to_dict("records"), "state_kelly_at_5pct": kel_h,
        "power_at_assumed_5pct_premium": rp_h[rp_h.rule != "kelly"].to_dict("records")}
    vxn = load_fred_dev("VXNCLS")
    res["vxn_terciles_2001_2018"] = {"cut_low": float(np.quantile(vxn, 1 / 3)), "cut_high": float(np.quantile(vxn, 2 / 3)),
                                     "first": vxn.index[0], "n_days": int(len(vxn))}
    v3 = load_fred_dev("VXVCLS")
    ts = (vix / v3).dropna()
    res["vix_over_vix3m_2007_2018"] = {"share_gt_1": float((ts > 1).mean()), "q50": float(ts.median()),
                                       "q90": float(ts.quantile(0.9)), "first": ts.index[0], "n_days": int(len(ts))}
    rv_rows = []
    for s in ("^GSPC", "^NDX", "^SOX", "^RUT"):
        px = load_dev(s, "close")
        lr = np.log1p(px.pct_change())
        rv = (lr.rolling(21).std() * math.sqrt(TD)).dropna()
        rv = rv[rv.index >= DEV_START]
        a, b = np.quantile(rv.values, [1 / 3, 2 / 3])
        sm = px.rolling(200).mean()
        st = (px > sm)[sm.notna()]
        st = st[st.index >= DEV_START]
        rv_rows.append({"series": s, "rv21_cut_low": float(a), "rv21_cut_high": float(b), "rv21_median": float(np.median(rv)),
                        "first": rv.index[0].date(), "share_above_200d": float(st.mean()),
                        "n_trend_switches_per_year": float(st.astype(int).diff().abs().sum() / (len(st) / TD))})
    write_csv("s9_rv_trend_cuts", pd.DataFrame(rv_rows), out)
    res["rv_trend"] = rv_rows
    # trading cost of the S&P 500 exposure maps of section 8.6 (cost model: TURNOVER_COSTS), and the non-inferiority
    # power of their excess NET of that cost (formula values at the assumed 5% premium; no returns computed)
    try:
        rp = pd.read_csv(os.path.join(out, "theory_letf_s8_rule_power.csv"))
        rp = rp[(rp.series == "^GSPC") & (rp.benchmark == "fixed 1")].set_index("rule")
        spx_sw = next(r_["n_trend_switches_per_year"] for r_ in rv_rows if r_["series"] == "^GSPC")
        hy = rp_h[rp_h.benchmark == "fixed 1"].iloc[0]
        tv = res["vix_tercile_turnover_1990_2018"]
        cases = [("trend 2 above / 1 below", spx_sw, float(rp.loc["trend 2 above / 1 below", "excess"]),
                  float(rp.loc["trend 2 above / 1 below", "te"]), float(rp.loc["trend 2 above / 1 below", "dev_years"])),
                 ("VIX 3 / 2 / 1 by tercile", tv["map_3_2_1"]["abs_exposure_change_per_year"],
                  float(rp.loc["VIX 3 / 2 / 1 by tercile", "excess"]), float(rp.loc["VIX 3 / 2 / 1 by tercile", "te"]),
                  float(rp.loc["VIX 3 / 2 / 1 by tercile", "dev_years"])),
                 ("VIX 2 / 2 / 1 (top tercile only)", tv["map_2_2_1"]["abs_exposure_change_per_year"],
                  float(rp.loc["VIX 2 / 2 / 1 (top tercile only)", "excess"]),
                  float(rp.loc["VIX 2 / 2 / 1 (top tercile only)", "te"]),
                  float(rp.loc["VIX 2 / 2 / 1 (top tercile only)", "dev_years"])),
                 (str(hy.rule), tv["map_2_1_hysteresis"]["abs_exposure_change_per_year"], float(hy.excess), float(hy.te),
                  float(hy.dev_years))]
        rows = []
        for rule, dabs, ex, te, ydev in cases:
            for cname, c1, cl in TURNOVER_COSTS:
                per_unit = 0.5 * (c1 + cl)            # a unit change of exposure moves half the capital between the funds
                cost = dabs * per_unit
                rows.append({"rule": rule, "cost_case": cname, "cost_per_side_1x": c1, "cost_per_side_3x": cl,
                             "abs_exposure_change_per_year": dabs, "cost_per_year": cost, "gross_excess_vs_1x": ex,
                             "net_excess_vs_1x": ex - cost, "te": te, "years_dev_plus_holdout": ydev + 7.9,
                             **{f"ni_m2_{k}": v for k, v in
                                noninferiority_power(ex - cost, te, ydev + 7.9, 0.02).items()}})
        write_csv("s9_turnover_cost", pd.DataFrame(rows), out)
    except FileNotFoundError as e:
        res["turnover_cost_note"] = f"section 8 output missing: {e}"
    tb = tbill_cc_dev()
    tb = tb[tb.index >= DEV_START]
    res["tbill_1986_2018"] = {"tercile_low": float(np.quantile(tb, 1 / 3)), "tercile_high": float(np.quantile(tb, 2 / 3)),
                              "share_lt_1pct": float((tb < 0.01).mean()), "share_1_3pct": float(((tb >= 0.01) & (tb < 0.03))
                                                                                                 .mean()),
                              "share_ge_3pct": float((tb >= 0.03).mean()), "mean": float(tb.mean())}
    write_json("s9_regimes", res, out)
    return res

# =====================================================================================================================
# CLI
# =====================================================================================================================


SECTIONS = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6, "s7": s7, "s8": s8, "s9": s9}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="theory checks for leveraged-fund F+y policies (synthetic + DEV-only)")
    ap.add_argument("what", nargs="+", help="download | fetch_flows | all | s1 ... s9")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args(argv)
    if "download" in a.what:
        print(json.dumps(download_dev(), indent=1)[:3000])
        return
    if "fetch_flows" in a.what:
        print(json.dumps(fetch_current_flow_inputs(), indent=1)[:3000])
        return
    todo = list(SECTIONS) if "all" in a.what else [w for w in a.what if w in SECTIONS]
    summ = {}
    sp = os.path.join(a.out, "theory_letf_checks.json")
    if os.path.exists(sp):
        try:
            summ = json.load(open(sp))
        except json.JSONDecodeError:
            summ = {}
    for name in todo:
        t0 = time.time()
        res = SECTIONS[name](quick=a.quick, out=a.out)
        dt_s = time.time() - t0
        summ[name] = {"seconds": round(dt_s, 1), "quick": a.quick, "checks": res.get("checks", [])}
        for c in res.get("checks", []):
            print(f"[{name}] {'PASS' if c['pass'] else 'FAIL'} {c['name']}: {c['detail']}", flush=True)
        print(f"[{name}] done in {dt_s:.0f}s", flush=True)
        write_json("checks", summ, a.out)


if __name__ == "__main__":
    main()
