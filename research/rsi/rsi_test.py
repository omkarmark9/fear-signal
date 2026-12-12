"""RSI oversold test on the AI universe: library and CLI.

Implements research/rsi/prereg/RULE.md (sha256 c06f07bb..., hashed before any computation), sections 1-7:

1. Data: Yahoo daily bars from one parquet file. Fully adjusted OHLC = open/high/low/close x (adj_close / close)
   per row; rows with a missing or non-positive price are dropped; sessions are the file's dates per name.
2. Indicators known at the close of t: Wilder RSI(n), EMA(span) seeded at the first close, swing pivots of
   half-width k (a pivot at t is confirmed, and usable, from session t + k).
3. Regime from three checks: structure (k = 5 pivots), the 200 EMA and its 20-session slope, the Cardwell RSI
   range over 40 sessions.
4. Signals: O30 (primary), O30all, O30 on RSI7 / RSI21, O20, P40; breadth and the market-wide flag.
5. Outcomes from the close of t: W10, R10, X10, X10_SMH, X10_beta, MAE10, D10 and the owner's +20% / -15% exit
   link over 60 sessions.
6. Inference: calendar-month cluster bootstrap (B = 5,000, seed 20261211), signal mean and baseline both
   recomputed in every resample from month-level sums and counts; Holm over the four primary tests; ISO-week
   clusters as a check. Secondary items S1-S8 and the 2022-2025 / 2026 split.
7. The reversal-confirmation trade (S5) and its 20 matched random entries per trade.

Usage (from the repository root, no network)::

    PYTHONPATH=src:. python -m research.rsi.rsi_test --data <parquet> --out research/rsi/results

Where the rule is silent the most literal reading is taken; each such choice is listed in AMBIGUITIES and
written into the results file. Nothing here downloads data, sizes or places a trade.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# --------------------------------------------------------------------------------------------------------------
# Constants fixed by RULE.md
# --------------------------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
RULE_PATH = HERE / "prereg" / "RULE.md"
SPEC_SHA256 = "c06f07bb7d9f954a8b18fdf011968a0744bc8a776c030485cc65d94931fdfa2f"

REFS = ("SMH", "SPY", "QQQ")            # section 1: side table only (SMH also feeds X10_SMH and X10_beta)
PRICE_COLS = ("open", "high", "low", "close", "adj_close")
MIN_PRIOR = 250                         # section 1: >= 250 prior sessions
HORIZON = 10                            # section 5: outcomes at t + 10 sessions
EMA_FAST, EMA_SLOW, EMA_SLOPE_LAG = 50, 200, 20
K_REGIME, K_TRADE = 5, 3                # section 2: pivot half-widths
RSI_RANGE_WIN, RSI_RANGE_LO, RSI_RANGE_HI = 40, 40.0, 60.0   # section 3: sessions t-39..t
REFRACTORY = 10                         # section 4
BREADTH_CUT = 0.15                      # section 4: market-wide if the share is >= 15%
D10_CUT = -0.10                         # section 5
BETA_WIN = 252                          # section 5: daily returns over sessions t-251..t
EXIT_H, EXIT_UP, EXIT_DN = 60, 1.20, 0.85   # section 5: the owner's exit link
B_BOOT, SEED = 5000, 20261211           # section 6
FWER = 0.05                             # section 6: Holm at 5% family-wise
ENTRY_WINDOW, MAX_HOLD, COST, N_MATCH = 60, 250, 0.001, 20   # section 7
YEARS = (2022, 2023, 2024, 2025, 2026)  # S6

CHECK_LABEL = {1: "up", 0: "neutral", -1: "down"}
REGIME_LABEL = {1: "up", 0: "sideways", -1: "down"}
EXIT_LABEL = {1: "target", -1: "stop", 0: "time"}

# Interpretation choices where RULE.md is silent or loose (most literal reading taken). Written to the results.
AMBIGUITIES = [
    "Eligibility: 'every indicator below is defined at t' is read to include the beta of section 5 (daily "
    "returns over sessions t-251..t need 252 prior sessions). With >= 250 prior sessions alone the first eligible "
    "day of a full-history name would be 2021-12-30; with beta it is 2022-01-03, the date RULE.md states, and the "
    "per-year list (2022-2026) then covers every eligible day. Effect: 2 sessions per name (size of the other "
    "reading: exploratory_scope_checks.eligibility_without_beta_window).",
    "Data end: every universe name and SMH/SPY/QQQ has a missing close and adj_close on 2026-12-10, so that row is "
    "dropped by the missing-price rule; the last session is 2026-12-09 and the last eligible day is 2026-11-24 "
    "(RULE.md says 'about 2026-11-25').",
    "Names: fearsignal.universe.tickers() gives the 134 names; the module's trade_start overrides (OKLO, TLN, SERV, "
    "GEV, SNDK pre-listing rows) are not applied because RULE.md says sessions are the file's dates per name "
    "(size of the other reading: exploratory_scope_checks).",
    "A missing or non-positive price means any of open, high, low, close, adj_close.",
    "RSI: when avg_loss = 0 the RSI is 100 as the rule states, including the 0/0 case of a completely flat seed.",
    "Pivots need k bars on each side inside the name's history (no pivot in the first or last k sessions).",
    "Structure S, E and R are undefined (and the day ineligible) until two confirmed swing highs and two confirmed "
    "swing lows exist, EMA200 has a value 20 sessions back, and all 40 RSI14 values of t-39..t exist.",
    "Refractory: a crossing is an O30 (or O20, RSI7/RSI21 O30, P40) only if no accepted signal of the same kind "
    "occurred in sessions t-10..t-1; suppressed crossings do not extend the block. Signals are computed over the "
    "name's whole history (so a crossing in the last 10 sessions before eligibility can block one after) and the "
    "tests use the signals that fall on eligible days.",
    "Breadth denominator: the eligible universe names on day t. Every name trades through 2026-12-09, so the "
    "'t + 10 sessions exist' part of eligibility is the same for all names on a date and breadth is known at t "
    "(checked in the tests).",
    "Bootstrap clusters: the calendar months (or ISO weeks for the check) that contain at least one observation "
    "of either group of the comparison; for H1 that is every month with eligible days, for H2 every month with an "
    "O30 signal. Draws in which a group is empty would be dropped (counted as n_draws_invalid; none occurred "
    "unless stated). Each comparison uses a fresh numpy default_rng(20261211); SE_boot uses ddof = 1; "
    "the 95% interval uses numpy's linear-interpolation percentiles; p is 2 x min(P(d* <= 0), P(d* >= 0)) "
    "over the valid draws, uncapped.",
    "Top-5-month share (S6): d is split into exact month contributions c_m = (S_a,m - N_a,m mu)/N_a - "
    "(S_b,m - N_b,m mu)/N_b with mu the comparison group's mean (sum over months = d); the top 5 months are the "
    "five largest c_m in the direction of d and the share is their sum divided by d.",
    "Leave-one-year-out: d recomputed without each calendar year of t; signs reported against the full-sample "
    "sign.",
    "S3 'variants of section 4' = the four listed secondary variants (O30all, O30 on RSI7, O30 on RSI21, O20), "
    "each against all eligible name-days; P40 is S2.",
    "S7 compares target/stop/time shares; differences in shares carry a month-bootstrap interval (descriptive).",
    "S8: SMH, SPY, QQQ use the same indicators, regime and eligibility (with their own sessions); breadth and "
    "X10 are universe quantities and are only shown for context.",
    "S5 search: m starts at the low of the signal session s (running minimum 'since s' includes s). Only sessions "
    "after s can reset it (strictly lower low). The first confirmed higher low after the current a1 fixes t2, H1 "
    "and L2 until a reset; a later higher low does not replace it (the literal reading: RULE.md restarts the "
    "search only on a new low). The other reading (latest higher low) is not equivalent: a later higher low "
    "raises H1, which can block the close that cleared the first H1, and moves L2. The independent verification "
    "found 37 of the 1180 signals change entry session under it (14 lose the entry, 23 enter later, none earlier) "
    "and 232 more keep the entry session with a different L2; S5 diff_r is then -0.1332 (95% interval -0.2705 to "
    "-0.0123, p 0.0328), the same conclusion.",
    "S5 window: entry allowed at sessions s+1..s+60. Signals whose 60-session window is cut by the data end "
    "without an entry are counted separately as censored (no trade).",
    "S5 exits: the stop is active from the session after entry. Within a session the stop is checked before the "
    "target (both touched: the whole position stops). After the target, swing lows confirmed at the close of the "
    "target session or later are 'newly confirmed'; the new stop applies from the next session. Stop and trail "
    "exits fill at min(open, stop); the target at max(open, target).",
    "S5 costs: 10 bps on every fill (entry x 1.001, exits x 0.999). A position still open at the data end is "
    "marked at the last close without an exit cost (a mark is not a fill) and flagged; the 250-session time exit "
    "is a fill at that close. R-multiple = net P&L per unit / (entry - L2); % return = net proceeds / "
    "(entry x 1.001) - 1.",
    "S5 matched entries: drawn without replacement from the eligible universe name-days whose date is in the "
    "calendar quarter of the trade's entry date, one numpy default_rng(20261211) consumed in signal order "
    "(date, ticker); they enter at that day's close with stop = entry x (1 - d), target at entry + 2R, the same "
    "trailing, 250-session hold, costs and data-end mark. The paired difference (trade minus its matched mean) "
    "is clustered on the calendar month of the signal day s.",
    "Adjusted prices: the file's adj_close is back-adjusted as of the fetch, as RULE.md prescribes; the "
    "truncation tests check that the code uses no later bar, not the vendor's adjustment.",
]


# --------------------------------------------------------------------------------------------------------------
# Section 1: data
# --------------------------------------------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bars(path: str | Path, names) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read the parquet file and return ({ticker: DataFrame[date, o, h, l, c]}, info).

    Prices are fully adjusted per row (x adj_close / close). A row is dropped when any of open, high, low, close
    or adj_close is missing or non-positive. Each frame is sorted by date; its row number is the session index.
    """
    names = list(dict.fromkeys(names))
    raw = pd.read_parquet(path, columns=["date", "ticker", *PRICE_COLS])
    raw = raw[raw["ticker"].isin(names)]
    vals = raw[list(PRICE_COLS)].to_numpy(dtype=float)
    ok = np.isfinite(vals).all(axis=1) & (vals > 0).all(axis=1)
    dropped = raw.loc[~ok, ["ticker", "date"]]
    raw = raw.loc[ok]
    f = raw["adj_close"].to_numpy(float) / raw["close"].to_numpy(float)
    bars = pd.DataFrame({
        "ticker": raw["ticker"].astype(str).to_numpy(),
        "date": pd.to_datetime(raw["date"]).dt.normalize().to_numpy(),
        "o": raw["open"].to_numpy(float) * f,
        "h": raw["high"].to_numpy(float) * f,
        "l": raw["low"].to_numpy(float) * f,
        "c": raw["close"].to_numpy(float) * f,
    })
    out: dict[str, pd.DataFrame] = {}
    for tk, g in bars.groupby("ticker", sort=True):
        g = g.sort_values("date", kind="mergesort").reset_index(drop=True)
        if not g["date"].is_unique:
            raise ValueError(f"duplicate dates for {tk}")
        out[str(tk)] = g[["date", "o", "h", "l", "c"]]
    missing = sorted(set(names) - set(out))
    info = {
        "rows_kept": int(ok.sum()),
        "rows_dropped": int((~ok).sum()),
        "dropped_by_date": {str(pd.Timestamp(d).date()): int(n)
                            for d, n in dropped["date"].value_counts().sort_index().items()},
        "names_missing": missing,
    }
    return out, info


# --------------------------------------------------------------------------------------------------------------
# Section 2: indicators (each value at index t uses bars 0..t only, except pivot flags, see swing_*)
# --------------------------------------------------------------------------------------------------------------
def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def wilder_rsi(close, n: int) -> np.ndarray:
    """Wilder RSI(n). Index t >= n holds RSI_t; earlier indices are NaN.

    d_t = c_t - c_{t-1}; the first average gain/loss is the simple mean of the first n gains/losses (changes 1..n,
    so the first value is at index n); then avg_t = (avg_{t-1} (n - 1) + x_t) / n. RSI = 100 - 100 / (1 + RS),
    100 when avg_loss = 0.
    """
    c = np.asarray(close, dtype=float)
    out = np.full(c.shape[0], np.nan)
    if c.shape[0] < n + 1:
        return out
    d = np.diff(c)
    gains = np.where(d > 0, d, 0.0)
    losses = np.where(d < 0, -d, 0.0)
    ag = float(np.sum(gains[:n]) / n)
    al = float(np.sum(losses[:n]) / n)
    out[n] = _rsi_value(ag, al)
    g, lo = gains.tolist(), losses.tolist()
    for i in range(n, len(g)):          # change i moves close i -> i + 1
        ag = (ag * (n - 1) + g[i]) / n
        al = (al * (n - 1) + lo[i]) / n
        out[i + 1] = _rsi_value(ag, al)
    return out


def ema(x, span: int) -> np.ndarray:
    """EMA with alpha = 2 / (span + 1), seeded at the first value (the recursion of pandas ewm(adjust=False))."""
    v = np.asarray(x, dtype=float)
    out = np.empty(v.shape[0])
    if v.shape[0] == 0:
        return out
    a = 2.0 / (span + 1.0)
    b = 1.0 - a
    xs = v.tolist()
    prev = xs[0]
    out[0] = prev
    for i in range(1, len(xs)):
        prev = b * prev + a * xs[i]
        out[i] = prev
    return out


def swing_highs(high, k: int) -> np.ndarray:
    """Boolean pivot flags: high_t > max(high_{t-k..t-1}) and high_t >= max(high_{t+1..t+k}).

    The flag at t needs bars t+1..t+k, so it may only be USED from session t + k (see confirmed_last_two).
    No pivot in the first or last k sessions (the windows must be complete)."""
    h = np.asarray(high, dtype=float)
    n = h.shape[0]
    out = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return out
    w = sliding_window_view(h, 2 * k + 1)      # row j covers t-k..t+k for t = j + k
    centre = w[:, k]
    out[k:n - k] = (centre > w[:, :k].max(axis=1)) & (centre >= w[:, k + 1:].max(axis=1))
    return out


def swing_lows(low, k: int) -> np.ndarray:
    """Boolean pivot flags: low_t < min(low_{t-k..t-1}) and low_t <= min(low_{t+1..t+k}); usable from t + k."""
    v = np.asarray(low, dtype=float)
    n = v.shape[0]
    out = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return out
    w = sliding_window_view(v, 2 * k + 1)
    centre = w[:, k]
    out[k:n - k] = (centre < w[:, :k].min(axis=1)) & (centre <= w[:, k + 1:].min(axis=1))
    return out


def confirmed_pivots(flags: np.ndarray, k: int, t: int) -> np.ndarray:
    """Indices p of pivots confirmed by the close of t (p + k <= t)."""
    p = np.flatnonzero(flags)
    return p[p + k <= t]


def confirmed_last_two(flags: np.ndarray, values: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """For every t, the values at the last two pivots confirmed by t (older, newer); NaN if fewer than two."""
    p = np.flatnonzero(flags)
    n = values.shape[0]
    cnt = np.searchsorted(p + k, np.arange(n), side="right")    # pivots with p + k <= t
    older = np.full(n, np.nan)
    newer = np.full(n, np.nan)
    ok = cnt >= 2
    newer[ok] = values[p[cnt[ok] - 1]]
    older[ok] = values[p[cnt[ok] - 2]]
    return older, newer


def lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(x.shape[0], np.nan)
    if k < x.shape[0]:
        out[k:] = x[:x.shape[0] - k]
    return out


# --------------------------------------------------------------------------------------------------------------
# Section 3: regime (+1 up, -1 down, 0 neutral / sideways, NaN undefined)
# --------------------------------------------------------------------------------------------------------------
def structure_check(high, low, k: int = K_REGIME) -> np.ndarray:
    """S: up if the last two confirmed swing highs and lows both rise, down if both fall, else neutral."""
    h = np.asarray(high, dtype=float)
    lo = np.asarray(low, dtype=float)
    ha, hb = confirmed_last_two(swing_highs(h, k), h, k)
    la, lb = confirmed_last_two(swing_lows(lo, k), lo, k)
    up = (hb > ha) & (lb > la)
    down = (hb < ha) & (lb < la)
    out = np.where(up, 1.0, np.where(down, -1.0, 0.0))
    out[np.isnan(ha) | np.isnan(la)] = np.nan
    return out


def ema_check(close, ema200, lag_n: int = EMA_SLOPE_LAG) -> np.ndarray:
    """E: up if c > EMA200 and EMA200 rose over 20 sessions; down if both the other way; else neutral."""
    c = np.asarray(close, dtype=float)
    e = np.asarray(ema200, dtype=float)
    prev = lag(e, lag_n)
    up = (c > e) & (e > prev)
    down = (c < e) & (e < prev)
    out = np.where(up, 1.0, np.where(down, -1.0, 0.0))
    out[np.isnan(prev) | np.isnan(e)] = np.nan
    return out


def rsi_range_check(rsi, win: int = RSI_RANGE_WIN, lo: float = RSI_RANGE_LO, hi: float = RSI_RANGE_HI) -> np.ndarray:
    """R: over RSI14 of t-39..t, up if min >= 40, down if max <= 60; both or neither: neutral."""
    r = np.asarray(rsi, dtype=float)
    n = r.shape[0]
    out = np.full(n, np.nan)
    if n < win:
        return out
    w = sliding_window_view(r, win)              # row j covers j..j+win-1, ending at t = j + win - 1
    mn = w.min(axis=1)                           # NaN if any value in the window is NaN
    mx = w.max(axis=1)
    upf = mn >= lo
    dnf = mx <= hi
    val = np.where(upf & ~dnf, 1.0, np.where(dnf & ~upf, -1.0, 0.0))
    val[np.isnan(mn) | np.isnan(mx)] = np.nan
    out[win - 1:] = val
    return out


def regime(s, e, r) -> np.ndarray:
    """Up if at least two checks are up, down if at least two are down, otherwise sideways."""
    s, e, r = (np.asarray(a, dtype=float) for a in (s, e, r))
    n_up = (s == 1).astype(int) + (e == 1).astype(int) + (r == 1).astype(int)
    n_dn = (s == -1).astype(int) + (e == -1).astype(int) + (r == -1).astype(int)
    out = np.where(n_up >= 2, 1.0, np.where(n_dn >= 2, -1.0, 0.0))
    out[np.isnan(s) | np.isnan(e) | np.isnan(r)] = np.nan
    return out


# --------------------------------------------------------------------------------------------------------------
# Section 4: signals
# --------------------------------------------------------------------------------------------------------------
def cross_below(x, level: float) -> np.ndarray:
    """x_t < level and x_{t-1} >= level (False where either is undefined)."""
    v = np.asarray(x, dtype=float)
    out = np.zeros(v.shape[0], dtype=bool)
    if v.shape[0] > 1:
        out[1:] = (v[1:] < level) & (v[:-1] >= level)
    return out


def refractory(candidates, gap: int = REFRACTORY) -> np.ndarray:
    """Keep a candidate at t only if no KEPT signal occurred in sessions t-gap..t-1."""
    cand = np.asarray(candidates, dtype=bool)
    out = np.zeros(cand.shape[0], dtype=bool)
    last = -10 ** 9
    for t in np.flatnonzero(cand):
        if t - last > gap:
            out[t] = True
            last = t
    return out


# --------------------------------------------------------------------------------------------------------------
# Section 5: outcomes (index forward by the name's own sessions)
# --------------------------------------------------------------------------------------------------------------
def fwd_return(c, h: int = HORIZON) -> np.ndarray:
    """c_{t+h} / c_t - 1 by session index; NaN when t + h is beyond the name's last session."""
    v = np.asarray(c, dtype=float)
    out = np.full(v.shape[0], np.nan)
    if v.shape[0] > h:
        out[:-h] = v[h:] / v[:-h] - 1.0
    return out


def fwd_up(c, h: int = HORIZON) -> np.ndarray:
    """W: 1 if c_{t+h} > c_t else 0; NaN when t + h does not exist."""
    v = np.asarray(c, dtype=float)
    out = np.full(v.shape[0], np.nan)
    if v.shape[0] > h:
        out[:-h] = (v[h:] > v[:-h]).astype(float)
    return out


def mae(low, c, h: int = HORIZON) -> np.ndarray:
    """min(low_{t+1..t+h}) / c_t - 1; NaN when t + h does not exist."""
    lo = np.asarray(low, dtype=float)
    v = np.asarray(c, dtype=float)
    n = v.shape[0]
    out = np.full(n, np.nan)
    if n > h:
        w = sliding_window_view(lo[1:], h)       # row t covers t+1..t+h
        out[:n - h] = w[:n - h].min(axis=1) / v[:n - h] - 1.0
    return out


def exit_link(high, c, horizon: int = EXIT_H, up: float = EXIT_UP, dn: float = EXIT_DN) -> np.ndarray:
    """Owner's rule over sessions t+1..t+60: +1 target (first high >= 1.2 c_t strictly before the first close
    <= 0.85 c_t), -1 stop (stop first, or both in the same session), 0 time; NaN without 60 future sessions."""
    hi = np.asarray(high, dtype=float)
    v = np.asarray(c, dtype=float)
    n = v.shape[0]
    out = np.full(n, np.nan)
    if n <= horizon:
        return out
    m = n - horizon
    wh = sliding_window_view(hi[1:], horizon)[:m]
    wc = sliding_window_view(v[1:], horizon)[:m]
    hit_t = wh >= up * v[:m, None]
    hit_s = wc <= dn * v[:m, None]
    big = horizon + 1
    t_first = np.where(hit_t.any(axis=1), hit_t.argmax(axis=1), big)
    s_first = np.where(hit_s.any(axis=1), hit_s.argmax(axis=1), big)
    res = np.where((t_first < big) & (t_first < s_first), 1.0, np.where(s_first < big, -1.0, 0.0))
    out[:m] = res
    return out


def rolling_beta(c, x_close, win: int = BETA_WIN) -> np.ndarray:
    """OLS slope (with intercept) of the name's daily returns on x's over the `win` returns of sessions
    t-win+1..t. Defined from t = win (a return at session i needs close i - 1)."""
    y = np.asarray(c, dtype=float)
    x = np.asarray(x_close, dtype=float)
    n = y.shape[0]
    out = np.full(n, np.nan)
    if n < win + 1:
        return out
    ry = y[1:] / y[:-1] - 1.0                    # ry[i - 1] is the return of session i
    rx = x[1:] / x[:-1] - 1.0
    Y = sliding_window_view(ry, win)             # row j covers sessions j+1..j+win, ending at t = j + win
    X = sliding_window_view(rx, win)
    xm = X - X.mean(axis=1, keepdims=True)
    ym = Y - Y.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[win:] = (xm * ym).sum(axis=1) / (xm * xm).sum(axis=1)
    return out


# --------------------------------------------------------------------------------------------------------------
# Per-name frame and the universe panel
# --------------------------------------------------------------------------------------------------------------
def name_frame(bars: pd.DataFrame, smh_close: pd.Series | None) -> pd.DataFrame:
    """Every section 2-5 quantity for one name, one row per session (row number = session index).

    smh_close: SMH adjusted close indexed by date (for X10_SMH and beta), or None.
    Columns 'known' (>= 250 prior sessions and every indicator defined, knowable at t) and 'elig' (known and
    t + 10 sessions exist) implement the eligibility of section 1.
    """
    o = bars["o"].to_numpy(float)
    h = bars["h"].to_numpy(float)
    lo = bars["l"].to_numpy(float)
    c = bars["c"].to_numpy(float)
    n = c.shape[0]
    idx = np.arange(n)

    rsi14 = wilder_rsi(c, 14)
    rsi7 = wilder_rsi(c, 7)
    rsi21 = wilder_rsi(c, 21)
    rsi14_prev = lag(rsi14, 1)
    ema50 = ema(c, EMA_FAST)
    ema200 = ema(c, EMA_SLOW)
    ema200_lag = lag(ema200, EMA_SLOPE_LAG)
    chk_s = structure_check(h, lo, K_REGIME)
    chk_e = ema_check(c, ema200, EMA_SLOPE_LAG)
    chk_r = rsi_range_check(rsi14)
    reg = regime(chk_s, chk_e, chk_r)

    if smh_close is not None:
        smh_c = smh_close.reindex(pd.DatetimeIndex(bars["date"])).to_numpy(float)
        beta = rolling_beta(c, smh_c)
    else:
        smh_c = np.full(n, np.nan)
        beta = np.full(n, np.nan)

    need = [rsi14, rsi14_prev, rsi7, rsi21, ema50, ema200, ema200_lag, chk_s, chk_e, chk_r, reg]
    if smh_close is not None:
        need.append(beta)
    defined = np.isfinite(np.vstack(need)).all(axis=0)
    known = (idx >= MIN_PRIOR) & defined
    complete = idx + HORIZON <= n - 1
    elig = known & complete

    R10 = fwd_return(c, HORIZON)
    R10_smh = fwd_return(smh_c, HORIZON)
    mae10 = mae(lo, c, HORIZON)
    frame = pd.DataFrame({
        "date": bars["date"].to_numpy(),
        "i": idx,
        "o": o, "h": h, "l": lo, "c": c,
        "rsi14": rsi14, "rsi14_prev": rsi14_prev, "rsi7": rsi7, "rsi21": rsi21,
        "ema50": ema50, "ema200": ema200, "ema200_lag20": ema200_lag,
        "chk_s": chk_s, "chk_e": chk_e, "chk_r": chk_r, "regime": reg,
        "sh5": swing_highs(h, K_REGIME), "sl5": swing_lows(lo, K_REGIME),
        "sh3": swing_highs(h, K_TRADE), "sl3": swing_lows(lo, K_TRADE),
        "known": known, "elig": elig,
        "o30": refractory(cross_below(rsi14, 30.0)),
        "lt30": rsi14 < 30.0,
        "o30_rsi7": refractory(cross_below(rsi7, 30.0)),
        "o30_rsi21": refractory(cross_below(rsi21, 30.0)),
        "o20": refractory(cross_below(rsi14, 20.0)),
        "p40": refractory(cross_below(rsi14, 40.0) & (reg == 1)),
        "W10": fwd_up(c, HORIZON),
        "R10": R10,
        "MAE10": mae10,
        "D10": np.where(np.isfinite(mae10), (mae10 <= D10_CUT).astype(float), np.nan),
        "exit_link": exit_link(h, c),
        "smh_c": smh_c,
        "R10_SMH": R10_smh,
        "beta": beta,
        "X10_SMH": R10 - R10_smh,
        "X10_beta": R10 - beta * R10_smh,
    })
    return frame


def cross_section(panel: pd.DataFrame, mask_col: str = "elig") -> pd.DataFrame:
    """Add breadth (share of masked names with RSI14 < 30 on the date), the market-wide flag, the equal-weight
    eligible-universe mean R10 per date and X10 = R10 minus that mean (eligible rows only)."""
    m = panel[mask_col].to_numpy(bool)
    low = m & (panel["rsi14"].to_numpy(float) < 30.0)
    key = panel["date"]
    cnt = pd.Series(m.astype(float)).groupby(key.to_numpy()).sum()
    lows = pd.Series(low.astype(float)).groupby(key.to_numpy()).sum()
    share = (lows / cnt).where(cnt > 0)
    panel["breadth"] = key.map(share).to_numpy(float)
    panel["n_breadth"] = key.map(cnt).to_numpy(float)
    panel["market_wide"] = panel["breadth"].to_numpy(float) >= BREADTH_CUT
    el = panel["elig"].to_numpy(bool)
    base = panel.loc[el].groupby("date")["R10"].mean()
    panel["base_R10"] = key.map(base).to_numpy(float)
    panel["X10"] = np.where(el, panel["R10"].to_numpy(float) - panel["base_R10"].to_numpy(float), np.nan)
    return panel


def build(bars: dict[str, pd.DataFrame], universe: list[str], refs=REFS, breadth_mask: str = "elig"):
    """Per-name frames for the universe and the references, plus the long universe panel."""
    smh = bars["SMH"].set_index("date")["c"] if "SMH" in bars else None
    frames = {tk: name_frame(bars[tk], smh) for tk in universe if tk in bars}
    ref_frames = {tk: name_frame(bars[tk], smh) for tk in refs if tk in bars}
    panel = pd.concat([f.assign(ticker=tk) for tk, f in frames.items()], ignore_index=True)
    panel = cross_section(panel, breadth_mask)
    return frames, ref_frames, panel


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Integer cluster labels: year, month (YYYYMM), ISO week (ISO year x 100 + week), quarter (YYYYQ)."""
    d = pd.to_datetime(df["date"])
    iso = d.dt.isocalendar()
    df["year"] = d.dt.year.astype(int).to_numpy()
    df["month"] = (d.dt.year * 100 + d.dt.month).astype(int).to_numpy()
    df["week"] = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
    df["quarter"] = (d.dt.year * 10 + d.dt.quarter).astype(int).to_numpy()
    return df


# --------------------------------------------------------------------------------------------------------------
# Section 7: the reversal-confirmation trade
# --------------------------------------------------------------------------------------------------------------
def find_entry(h, lo, c, ema50, sl3, s: int, window: int = ENTRY_WINDOW, k: int = K_TRADE,
               until: int | None = None) -> dict:
    """Search for the reversal entry after an O30 signal at session s, using bars through each session only.

    m is the running minimum low since s (starting with the low of s) and a1 its session. The first confirmed
    (k = 3) swing low t2 > a1 with low_t2 > m is the higher low; it fixes L2 = low_t2 and H1 = max(high_{a1+1..
    t2-1}). From session t2 + 3 on, the first close with close > H1 and close > EMA50 is the entry. A low below m
    before the entry resets m and a1 and restarts the search. Sessions s+1..s+window are searched (or through
    `until`, for the truncation tests).

    Returns a dict with 'entered', 'e' (entry session or -1), the state (m, a1, t2, H1, L2), 'resets', 'last'
    (last session processed) and 'status' ('entered', 'no_entry_60', or 'censored' when the window runs past the
    data or `until`).
    """
    n = len(c)
    last = min(s + window, n - 1)
    if until is not None:
        last = min(last, until)
    m = lo[s]
    a1 = s
    t2 = -1
    H1 = math.nan
    L2 = math.nan
    resets = 0
    for j in range(s + 1, last + 1):
        if lo[j] < m:                                  # new low before entry: reset and restart
            m, a1, t2, H1, L2 = lo[j], j, -1, math.nan, math.nan
            resets += 1
            continue
        if t2 < 0:
            p = j - k                                  # the pivot that becomes confirmed at the close of j
            if p > a1 and sl3[p] and lo[p] > m:
                t2 = p
                L2 = lo[p]
                H1 = max(h[a1 + 1:p])
        if t2 >= 0 and j >= t2 + k and c[j] > H1 and c[j] > ema50[j]:
            return {"entered": True, "e": j, "m": m, "a1": a1, "t2": t2, "H1": H1, "L2": L2, "resets": resets,
                    "last": j, "status": "entered"}
    status = "no_entry_60" if (s + window <= n - 1 and (until is None or until >= s + window)) else "censored"
    return {"entered": False, "e": -1, "m": m, "a1": a1, "t2": t2, "H1": H1, "L2": L2, "resets": resets,
            "last": last, "status": status}


def simulate_trade(o, h, lo, c, sl3, e: int, stop0: float, target: float, max_hold: int = MAX_HOLD,
                   cost: float = COST, k: int = K_TRADE, until: int | None = None) -> dict:
    """Run the position entered at the close of session e (price c[e]).

    Stop at stop0 from session e + 1: a session with low < stop exits at min(open, stop). Half the position
    exits at max(open, target) in the first session with high >= target. Stop first when both are touched in a
    session (the whole remaining position stops). After the target, each swing low (k = 3) confirmed at the close
    of the target session or later and above the current stop becomes the stop from the next session. Maximum
    hold 250 sessions (time exit at that close, a fill); a position open at the data end (or `until`) is marked
    at the last close without an exit cost and flagged. Costs: `cost` on every fill.
    """
    n = len(c)
    entry = c[e]
    data_last = n - 1 if until is None else min(n - 1, until)
    last = min(e + max_hold, data_last)
    stop = stop0
    tgt_done = False
    fills = []
    trail = []
    for j in range(e + 1, last + 1):
        if lo[j] < stop:
            px = min(o[j], stop)
            fills.append({"i": j, "px": px, "w": 0.5 if tgt_done else 1.0,
                          "kind": "trail_stop" if tgt_done else "stop", "level": stop, "gapped": o[j] < stop,
                          "cost": True})
            break
        if not tgt_done and h[j] >= target:
            fills.append({"i": j, "px": max(o[j], target), "w": 0.5, "kind": "target", "level": target,
                          "gapped": o[j] > target, "cost": True})
            tgt_done = True
        if tgt_done:
            p = j - k
            if p >= 0 and sl3[p] and lo[p] > stop:
                stop = lo[p]
                trail.append((j, p, stop))
    else:
        w = 0.5 if tgt_done else 1.0
        if e + max_hold <= data_last:
            fills.append({"i": last, "px": c[last], "w": w, "kind": "time", "level": math.nan, "gapped": False,
                          "cost": True})
        else:
            fills.append({"i": last, "px": c[last], "w": w, "kind": "data_end", "level": math.nan,
                          "gapped": False, "cost": False})
    entry_eff = entry * (1.0 + cost)
    proceeds = sum(f["w"] * f["px"] * ((1.0 - cost) if f["cost"] else 1.0) for f in fills)
    risk = entry - stop0
    return {
        "e": e, "entry": entry, "stop0": stop0, "target": target, "risk": risk,
        "fills": fills, "trail": trail, "final_stop": stop,
        "r_mult": (proceeds - entry_eff) / risk,
        "pct": proceeds / entry_eff - 1.0,
        "hold": fills[-1]["i"] - e,
        "exit_i": fills[-1]["i"],
        "gapped_stop": any(f["kind"] in ("stop", "trail_stop") and f["gapped"] for f in fills),
        "open_at_end": fills[-1]["kind"] == "data_end",
        "target_hit": tgt_done,
    }


def _arrays(frame: pd.DataFrame) -> dict:
    return {
        "o": frame["o"].to_numpy(float).tolist(), "h": frame["h"].to_numpy(float).tolist(),
        "l": frame["l"].to_numpy(float).tolist(), "c": frame["c"].to_numpy(float).tolist(),
        "ema50": frame["ema50"].to_numpy(float).tolist(), "sl3": frame["sl3"].to_numpy(bool).tolist(),
        "date": pd.to_datetime(frame["date"]).to_numpy(),
    }


def run_trades(frames: dict[str, pd.DataFrame], signals: pd.DataFrame, pool: pd.DataFrame,
               seed: int = SEED, n_match: int = N_MATCH) -> pd.DataFrame:
    """One reversal trade per O30 signal plus its matched random entries (section 7). Returns one row per signal."""
    arr = {tk: _arrays(f) for tk, f in frames.items()}
    sig = signals.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    rows = []
    for r in sig.itertuples(index=False):
        A = arr[r.ticker]
        s = int(r.i)
        ent = find_entry(A["h"], A["l"], A["c"], A["ema50"], A["sl3"], s)
        row = {"ticker": r.ticker, "signal_date": pd.Timestamp(r.date), "signal_i": s, "month": int(r.month),
               "regime": REGIME_LABEL.get(int(r.regime)), "entered": ent["entered"], "status": ent["status"],
               "resets": ent["resets"], "bottom_m": ent["m"],
               "a1_date": pd.Timestamp(A["date"][ent["a1"]]),
               "t2_date": pd.Timestamp(A["date"][ent["t2"]]) if ent["t2"] >= 0 else pd.NaT,
               "H1": ent["H1"], "L2": ent["L2"]}
        if ent["entered"]:
            e = ent["e"]
            entry = A["c"][e]
            risk = entry - ent["L2"]
            tr = simulate_trade(A["o"], A["h"], A["l"], A["c"], A["sl3"], e, ent["L2"], entry + 2.0 * risk)
            f1 = tr["fills"][0]
            f2 = tr["fills"][1] if len(tr["fills"]) > 1 else None
            row.update({
                "entry_date": pd.Timestamp(A["date"][e]), "entry_i": e, "entry_price": entry,
                "stop_L2": ent["L2"], "R_price": risk, "stop_pct": risk / entry, "target_price": entry + 2.0 * risk,
                "exit1_date": pd.Timestamp(A["date"][f1["i"]]), "exit1_price": f1["px"], "exit1_kind": f1["kind"],
                "exit1_weight": f1["w"], "exit1_gapped": f1["gapped"],
                "exit2_date": pd.Timestamp(A["date"][f2["i"]]) if f2 else pd.NaT,
                "exit2_price": f2["px"] if f2 else math.nan, "exit2_kind": f2["kind"] if f2 else "",
                "exit2_weight": f2["w"] if f2 else math.nan, "exit2_gapped": f2["gapped"] if f2 else False,
                "final_stop": tr["final_stop"], "n_trail_updates": len(tr["trail"]),
                "r_multiple": tr["r_mult"], "pct_return": tr["pct"], "holding_sessions": tr["hold"],
                "win": tr["r_mult"] > 0, "gapped_stop": tr["gapped_stop"], "target_hit": tr["target_hit"],
                "dist_from_bottom": entry / ent["m"] - 1.0, "open_at_data_end": tr["open_at_end"],
            })
        rows.append(row)
    trades = pd.DataFrame(rows)

    # Matched random entries: same calendar quarter (of the entry date), same stop distance in % of entry.
    pool = pool.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    pq = pool["quarter"].to_numpy()
    p_tk = pool["ticker"].to_numpy()
    p_i = pool["i"].to_numpy()
    by_q = {q: np.flatnonzero(pq == q) for q in np.unique(pq)}
    rng = np.random.default_rng(seed)
    mr, mp, mo, mq = [], [], [], []
    for row in trades.itertuples(index=False):
        if not row.entered:
            mr.append(math.nan); mp.append(math.nan); mo.append(math.nan); mq.append(math.nan)
            continue
        ed = pd.Timestamp(row.entry_date)
        q = ed.year * 10 + (ed.month - 1) // 3 + 1
        cand = by_q.get(q)
        if cand is None or cand.shape[0] < n_match:      # no eligible pool in that quarter (does not occur here)
            mr.append(math.nan); mp.append(math.nan); mo.append(math.nan); mq.append(q)
            continue
        pick = cand[rng.choice(cand.shape[0], size=n_match, replace=False)]
        dpct = row.stop_pct
        rs, ps, opens = [], [], 0
        for j in pick:
            B = arr[p_tk[j]]
            t = int(p_i[j])
            entry = B["c"][t]
            stop0 = entry * (1.0 - dpct)
            res = simulate_trade(B["o"], B["h"], B["l"], B["c"], B["sl3"], t, stop0, entry + 2.0 * (entry - stop0))
            rs.append(res["r_mult"])
            ps.append(res["pct"])
            opens += int(res["open_at_end"])
        mr.append(float(np.mean(rs))); mp.append(float(np.mean(ps))); mo.append(opens / n_match); mq.append(q)
    trades["matched_mean_r"] = mr
    trades["matched_mean_pct"] = mp
    trades["matched_open_at_end_share"] = mo
    trades["entry_quarter"] = mq
    return trades


# --------------------------------------------------------------------------------------------------------------
# Section 6: inference
# --------------------------------------------------------------------------------------------------------------
def cluster_bootstrap(ya, ga, yb, gb, n_boot: int = B_BOOT, seed: int = SEED, return_draws: bool = False) -> dict:
    """d = mean(ya) - mean(yb) with a cluster bootstrap.

    The clusters are the labels present in either group. Each draw resamples clusters with replacement and
    recomputes BOTH means from the cluster sums and counts. Returns d, the group means and sizes, the 95%
    percentile interval, p = 2 min(P(d* <= 0), P(d* >= 0)), SE_boot (ddof 1) and t = d / SE_boot.
    """
    ya = np.asarray(ya, dtype=float)
    yb = np.asarray(yb, dtype=float)
    ga = np.asarray(ga, dtype=np.int64)
    gb = np.asarray(gb, dtype=np.int64)
    res = {"n_a": int(ya.shape[0]), "n_b": int(yb.shape[0])}
    if ya.shape[0] == 0 or yb.shape[0] == 0:
        res.update({"d": None, "mean_a": None if ya.shape[0] == 0 else float(ya.mean()),
                    "mean_b": None if yb.shape[0] == 0 else float(yb.mean()), "ci95": [None, None],
                    "p": None, "t": None, "se_boot": None, "n_clusters": 0, "n_draws_invalid": None})
        return res
    labels = np.union1d(ga, gb)
    M = labels.shape[0]
    ia = np.searchsorted(labels, ga)
    ib = np.searchsorted(labels, gb)
    SA = np.bincount(ia, weights=ya, minlength=M)
    NA = np.bincount(ia, minlength=M).astype(float)
    SB = np.bincount(ib, weights=yb, minlength=M)
    NB = np.bincount(ib, minlength=M).astype(float)
    mean_a = float(ya.mean())
    mean_b = float(yb.mean())
    d = mean_a - mean_b
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, M, size=(n_boot, M))
    sa, na, sb, nb = SA[draw].sum(axis=1), NA[draw].sum(axis=1), SB[draw].sum(axis=1), NB[draw].sum(axis=1)
    ok = (na > 0) & (nb > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dstar = sa / na - sb / nb
    ds = dstar[ok]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p_le = float(np.mean(ds <= 0.0))
    p_ge = float(np.mean(ds >= 0.0))
    se = float(np.std(ds, ddof=1))
    res.update({
        "d": d, "mean_a": mean_a, "mean_b": mean_b, "ci95": [float(lo), float(hi)],
        "p": 2.0 * min(p_le, p_ge), "t": d / se if se > 0 else None, "se_boot": se,
        "p_le0": p_le, "p_ge0": p_ge, "n_clusters": int(M), "n_draws_invalid": int((~ok).sum()),
    })
    if return_draws:
        res["draws"] = draw
        res["dstar"] = dstar
        res["labels"] = labels
    return res


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise), in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = p.shape[0]
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def month_contributions(ya, ga, yb, gb) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact split of d = mean(ya) - mean(yb) into cluster contributions (they sum to d)."""
    ya, yb = np.asarray(ya, float), np.asarray(yb, float)
    ga, gb = np.asarray(ga, np.int64), np.asarray(gb, np.int64)
    labels = np.union1d(ga, gb)
    M = labels.shape[0]
    ia, ib = np.searchsorted(labels, ga), np.searchsorted(labels, gb)
    SA = np.bincount(ia, weights=ya, minlength=M)
    NA = np.bincount(ia, minlength=M).astype(float)
    SB = np.bincount(ib, weights=yb, minlength=M)
    NB = np.bincount(ib, minlength=M).astype(float)
    mu = float(yb.mean())
    contrib = (SA - NA * mu) / ya.shape[0] - (SB - NB * mu) / yb.shape[0]
    return labels, contrib, float(ya.mean() - yb.mean())


def top_month_share(ya, ga, yb, gb, top: int = 5) -> dict:
    labels, contrib, d = month_contributions(ya, ga, yb, gb)
    if d == 0.0:
        return {"share": None, "d": d}
    order = np.argsort(-np.sign(d) * contrib, kind="mergesort")[:top]
    return {
        "share": float(contrib[order].sum() / d),
        "d": d,
        "sum_of_contributions": float(contrib.sum()),
        "top_months": [int(labels[i]) for i in order],
        "top_contributions": [float(contrib[i]) for i in order],
    }


# --------------------------------------------------------------------------------------------------------------
# The study
# --------------------------------------------------------------------------------------------------------------
def _finite(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[np.isfinite(df[col].to_numpy(float))]


def compare(a: pd.DataFrame, b: pd.DataFrame, col: str, label_a: str, label_b: str, n_boot: int = B_BOOT,
            seed: int = SEED, weeks: bool = True, pooled_counts: bool = False) -> dict:
    """mean(col | a) - mean(col | b), month-clustered, with the ISO-week check.

    n_signals / n_signal_days / n_signal_months describe group a, or both groups when pooled_counts (H2-type
    comparisons, where both groups are signals)."""
    a = _finite(a, col)
    b = _finite(b, col)
    res = cluster_bootstrap(a[col], a["month"], b[col], b["month"], n_boot, seed)
    sig = pd.concat([a, b]) if pooled_counts else a
    res = {"label_a": label_a, "label_b": label_b, "outcome": col, **res,
           "n_signals": int(len(sig)), "n_signal_days": int(sig["date"].nunique()),
           "n_signal_months": int(sig["month"].nunique()),
           "n_days_a": int(a["date"].nunique()), "n_months_a": int(a["month"].nunique()),
           "n_days_b": int(b["date"].nunique()), "n_months_b": int(b["month"].nunique())}
    if weeks and res["d"] is not None:
        wk = cluster_bootstrap(a[col], a["week"], b[col], b["week"], n_boot, seed)
        res["iso_week_check"] = {k: wk[k] for k in ("ci95", "p", "t", "se_boot", "n_clusters", "n_draws_invalid")}
    return res


def _sub(df: pd.DataFrame, years=None, exclude_year=None) -> pd.DataFrame:
    if years is not None:
        df = df[df["year"].isin(list(years))]
    if exclude_year is not None:
        df = df[df["year"] != exclude_year]
    return df


def primary_groups(E: pd.DataFrame) -> dict:
    """The four primary comparisons as (group a, group b, outcome, labels, pooled_counts)."""
    o30 = E[E["o30"]]
    down = o30[o30["regime"] == -1]
    notdown = o30[o30["regime"] != -1]
    return {
        "H1a": (o30, E, "W10", "O30 signals", "all eligible name-days", False),
        "H1b": (o30, E, "X10", "O30 signals", "all eligible name-days", False),
        "H2a": (down, notdown, "W10", "O30 in a down regime", "O30 not in a down regime", True),
        "H2b": (down, notdown, "X10", "O30 in a down regime", "O30 not in a down regime", True),
    }


def run_study(data_path: str | Path, out_dir: str | Path, n_boot: int = B_BOOT, seed: int = SEED,
              universe: list[str] | None = None, log=print) -> dict:
    t0 = time.time()
    spec_hash = sha256_file(RULE_PATH)
    if spec_hash != SPEC_SHA256:
        raise SystemExit(f"RULE.md hash mismatch: {spec_hash}")
    if universe is None:
        from fearsignal.universe import tickers
        universe = tickers()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bars, load_info = load_bars(data_path, list(universe) + list(REFS))
    log(f"loaded {len(bars)} names ({load_info['rows_dropped']} rows dropped)")
    frames, ref_frames, panel = build(bars, universe)
    panel = add_calendar(panel)
    E = panel[panel["elig"]].copy()
    # breadth must be knowable at t: the forward-completeness part of eligibility is uniform across names
    kn = panel[panel["known"]]
    uniform = bool((kn.groupby("date")["elig"].nunique() == 1).all())
    log(f"panel {len(panel)} rows, eligible {len(E)}; elig uniform within dates: {uniform}")

    results: dict = {"meta": {
        "spec": "research/rsi/prereg/RULE.md", "spec_sha256": spec_hash,
        "data_file": str(Path(data_path).name), "data_sha256": sha256_file(data_path),
        "code_sha256": sha256_file(__file__),
        "n_universe": len(universe), "n_universe_loaded": len(frames), "refs": list(REFS),
        "load": load_info, "B": n_boot, "seed": seed,
        "first_session": str(pd.Timestamp(panel["date"].min()).date()),
        "last_session": str(pd.Timestamp(panel["date"].max()).date()),
        "first_eligible_day": str(pd.Timestamp(E["date"].min()).date()),
        "last_eligible_day": str(pd.Timestamp(E["date"].max()).date()),
        "n_eligible_name_days": int(len(E)), "n_eligible_names": int(E["ticker"].nunique()),
        "n_eligible_dates": int(E["date"].nunique()), "n_eligible_months": int(E["month"].nunique()),
        "eligibility_forward_part_uniform_within_dates": uniform,
        "eligible_name_days_by_year": {int(k): int(v) for k, v in E.groupby("year").size().items()},
        "first_eligible_day_by_name": {tk: str(pd.Timestamp(g["date"].min()).date())
                                       for tk, g in E.groupby("ticker")},
    }, "ambiguities": AMBIGUITIES}

    # ---------------- baselines and regime counts
    def means(df):
        return {"n": int(len(df)), "W10": float(df["W10"].mean()), "X10": float(df["X10"].mean()),
                "R10": float(df["R10"].mean())}
    results["baselines"] = {
        "all_eligible": means(E),
        "by_year": {int(y): means(g) for y, g in E.groupby("year")},
        "by_regime": {REGIME_LABEL[int(r)]: means(g) for r, g in E.groupby("regime")},
    }
    o30 = E[E["o30"]]
    results["regime_counts"] = {
        "eligible_name_days": {REGIME_LABEL[int(r)]: int(n) for r, n in E.groupby("regime").size().items()},
        "eligible_name_days_by_year": {int(y): {REGIME_LABEL[int(r)]: int(n) for r, n in g.groupby("regime").size().items()}
                                       for y, g in E.groupby("year")},
        "o30_signals": {REGIME_LABEL[int(r)]: int(n) for r, n in o30.groupby("regime").size().items()},
        "checks_on_eligible_days": {c: {CHECK_LABEL[int(v)]: int(n) for v, n in E.groupby(c).size().items()}
                                    for c in ("chk_s", "chk_e", "chk_r")},
    }

    # ---------------- primary tests
    groups = primary_groups(E)
    prim = {}
    for name, (a, b, col, la, lb, pooled) in groups.items():
        prim[name] = compare(a, b, col, la, lb, n_boot, seed, pooled_counts=pooled)
        log(f"{name}: d={prim[name]['d']:.6f} ci={prim[name]['ci95']} p={prim[name]['p']}")
    ph = holm([prim[k]["p"] for k in ("H1a", "H1b", "H2a", "H2b")])
    for k, v in zip(("H1a", "H1b", "H2a", "H2b"), ph):
        prim[k]["p_holm"] = float(v)
        prim[k]["reject_holm_5pct"] = bool(v <= FWER)
    for k in ("H2a", "H2b"):   # per-group counts of the H2 comparisons
        a, b, *_ = groups[k]
        prim[k]["n_signals_down"] = int(len(_finite(a, prim[k]["outcome"])))
        prim[k]["n_signals_not_down"] = int(len(_finite(b, prim[k]["outcome"])))
    results["primary"] = prim

    # ---------------- S1
    up = E[E["regime"] == 1]
    s1 = {
        "share_up_regime_days_rsi14_lt30": float((up["rsi14"] < 30).mean()),
        "n_up_regime_days": int(len(up)), "n_up_regime_days_rsi14_lt30": int((up["rsi14"] < 30).sum()),
        "video_claim": "< 0.5%",
        "share_rsi14_lt30_by_regime": {REGIME_LABEL[int(r)]: float((g["rsi14"] < 30).mean())
                                       for r, g in E.groupby("regime")},
        "o30_by_regime": {REGIME_LABEL[int(r)]: int(n) for r, n in o30.groupby("regime").size().items()},
        "o30_share_by_regime": {REGIME_LABEL[int(r)]: float(n / len(o30)) for r, n in o30.groupby("regime").size().items()},
        "o30_rate_per_regime_day": {REGIME_LABEL[int(r)]: float(g["o30"].mean()) for r, g in E.groupby("regime")},
        "n_o30": int(len(o30)),
    }
    results["S1"] = s1

    # ---------------- S2: P40 versus all up-regime eligible days
    p40 = E[E["p40"]]
    results["S2"] = {col: compare(p40, up, col, "P40 signals", "all up-regime eligible name-days", n_boot, seed)
                     for col in ("W10", "X10")}

    # ---------------- S3: the secondary variants versus all eligible days
    variants = {"O30all": E[E["lt30"]], "O30_RSI7": E[E["o30_rsi7"]], "O30_RSI21": E[E["o30_rsi21"]],
                "O20": E[E["o20"]]}
    results["S3"] = {v: {col: compare(g, E, col, v, "all eligible name-days", n_boot, seed) for col in ("W10", "X10")}
                     for v, g in variants.items()}

    # ---------------- S4: market-wide versus isolated O30
    mw = o30[o30["market_wide"]]
    iso = o30[~o30["market_wide"]]
    results["S4"] = {col: compare(mw, iso, col, "O30 market-wide (breadth >= 15%)", "O30 isolated", n_boot, seed,
                                  pooled_counts=True) for col in ("X10", "W10")}
    results["S4"]["n_market_wide"] = int(len(mw))
    results["S4"]["n_isolated"] = int(len(iso))
    results["S4"]["breadth_on_o30_days"] = {"mean": float(o30["breadth"].mean()),
                                            "median": float(o30["breadth"].median())}

    # ---------------- S5: reversal-confirmation trades and matched entries
    log("S5: trades and matched entries ...")
    trades = run_trades(frames, o30, E, seed=seed)
    results["S5"] = summarize_trades(trades, n_boot, seed)
    log(f"S5: {results['S5']['n_trades']} trades of {results['S5']['n_signals']} signals")

    # ---------------- S6: per year, top-5 months, leave-one-year-out
    s6 = {"per_year": {}, "top5_month_share": {}, "leave_one_year_out": {}}
    for name, (a, b, col, la, lb, pooled) in groups.items():
        s6["per_year"][name] = {int(y): compare(_sub(a, [y]), _sub(b, [y]), col, la, lb, n_boot, seed,
                                                pooled_counts=pooled) for y in YEARS}
        af, bf = _finite(a, col), _finite(b, col)
        s6["top5_month_share"][name] = top_month_share(af[col], af["month"], bf[col], bf["month"])
        full_d = prim[name]["d"]
        loyo = {}
        for y in YEARS:
            aa, bb = _finite(_sub(a, exclude_year=y), col), _finite(_sub(b, exclude_year=y), col)
            dd = float(aa[col].mean() - bb[col].mean())   # both groups are non-empty without any one year
            loyo[int(y)] = {"d": dd, "sign": int(np.sign(dd)), "same_sign_as_full": bool(np.sign(dd) == np.sign(full_d)),
                            "n_a": int(len(aa)), "n_b": int(len(bb))}
        s6["leave_one_year_out"][name] = loyo
    results["S6"] = s6

    # ---------------- S7: exit link by regime
    results["S7"] = exit_link_table(E, o30, n_boot, seed)

    # ---------------- S8: references
    s8, s8_rows = reference_table(ref_frames, panel, n_boot, seed)
    results["S8"] = s8

    # ---------------- out-of-sample split
    split = {}
    for period, yrs in (("2022-2025", (2022, 2023, 2024, 2025)), ("2026", (2026,))):
        split[period] = {name: compare(_sub(a, yrs), _sub(b, yrs), col, la, lb, n_boot, seed, pooled_counts=pooled)
                         for name, (a, b, col, la, lb, pooled) in groups.items()}
    split["same_direction"] = {
        name: (None if split["2022-2025"][name]["d"] is None or split["2026"][name]["d"] is None
               else bool(np.sign(split["2022-2025"][name]["d"]) == np.sign(split["2026"][name]["d"])))
        for name in groups}
    results["oos_split"] = split

    # ---------------- exploratory (not in RULE.md): size of two data-scope ambiguities, point estimates only
    results["exploratory_scope_checks"] = exploratory_scope_checks(bars, panel, universe)

    # ---------------- files
    sig_csv = signals_table(o30)
    p1 = write_csv(sig_csv, out_dir / "signals_o30.csv")
    p2 = write_csv(trades_table(trades), out_dir / "trades_s5.csv")
    p3 = write_csv(pd.DataFrame(s8_rows), out_dir / "s8_reference_signals.csv")
    results["meta"]["files"] = [p1.name, p2.name, p3.name]
    results["meta"]["runtime_s"] = time.time() - t0
    with open(out_dir / "rsi_results.json", "w") as fh:
        json.dump(_jsonable(results), fh, indent=1, allow_nan=False)
        fh.write("\n")
    log(f"done in {results['meta']['runtime_s']:.1f}s")
    return results


def _point_estimates(E: pd.DataFrame) -> dict:
    o30 = E[E["o30"]]
    dn = o30[o30["regime"] == -1]
    nd = o30[o30["regime"] != -1]
    return {"H1a_d": float(o30["W10"].mean() - E["W10"].mean()), "H1b_d": float(o30["X10"].mean() - E["X10"].mean()),
            "H2a_d": float(dn["W10"].mean() - nd["W10"].mean()), "H2b_d": float(dn["X10"].mean() - nd["X10"].mean()),
            "n_eligible_name_days": int(len(E)), "n_o30": int(len(o30))}


def exploratory_scope_checks(bars: dict, panel: pd.DataFrame, universe: list[str]) -> dict:
    """EXPLORATORY, not part of RULE.md: the primary point estimates under the other reading of two data-scope
    ambiguities (see AMBIGUITIES), to show their size. No inference is attached."""
    out = {"label": "EXPLORATORY (not in RULE.md): primary point estimates under alternative readings of two "
                    "data-scope ambiguities; no inference, nothing selected on."}
    need = ["rsi14", "rsi14_prev", "rsi7", "rsi21", "ema50", "ema200", "ema200_lag20", "chk_s", "chk_e", "chk_r",
            "regime"]
    alt = panel[[c for c in panel.columns if c not in ("breadth", "n_breadth", "market_wide", "base_R10", "X10")]].copy()
    last = alt.groupby("ticker")["i"].transform("max")
    alt["elig"] = ((alt["i"] >= MIN_PRIOR) & np.isfinite(alt[need].to_numpy(float)).all(axis=1)
                   & (alt["i"] + HORIZON <= last))
    alt = cross_section(alt, "elig")
    out["eligibility_without_beta_window"] = _point_estimates(alt[alt["elig"]])
    try:
        from fearsignal.universe import members
        ts = {m.ticker: pd.Timestamp(m.trade_start) for m in members() if m.trade_start and m.ticker in universe}
    except ImportError:
        ts = {}
    pre = np.zeros(len(panel), dtype=bool)
    for tk, d in ts.items():
        pre |= (panel["ticker"] == tk).to_numpy() & (pd.to_datetime(panel["date"]) < d).to_numpy()
    el = panel["elig"].to_numpy(bool)
    out["pre_trade_start_eligible_rows"] = {str(k): int(v) for k, v in panel[el & pre].groupby("ticker").size().items()}
    out["pre_trade_start_o30_signals"] = int((el & pre & panel["o30"].to_numpy(bool)).sum())
    bars_ts = {tk: (b[b["date"] >= ts[tk]].reset_index(drop=True) if tk in ts else b) for tk, b in bars.items()}
    _, _, p_ts = build(bars_ts, universe)
    out["trade_start_applied_to_bars"] = _point_estimates(p_ts[p_ts["elig"]])
    return out


def summarize_trades(trades: pd.DataFrame, n_boot: int = B_BOOT, seed: int = SEED) -> dict:
    tr = trades[trades["entered"].astype(bool)].copy()
    for col in ("win", "gapped_stop", "target_hit", "open_at_data_end"):
        if col in tr:
            tr[col] = tr[col].astype(bool)
    out = {
        "n_signals": int(len(trades)), "n_trades": int(len(tr)),
        "n_no_entry_60": int((trades["status"] == "no_entry_60").sum()),
        "n_censored_no_entry": int((trades["status"] == "censored").sum()),
        "entry_rate": float(len(tr) / len(trades)) if len(trades) else None,
    }
    if len(tr) == 0:
        return out
    out.update({
        "win_rate": float(tr["win"].mean()), "mean_r": float(tr["r_multiple"].mean()),
        "median_r": float(tr["r_multiple"].median()), "mean_pct_return": float(tr["pct_return"].mean()),
        "median_pct_return": float(tr["pct_return"].median()),
        "mean_holding_sessions": float(tr["holding_sessions"].mean()),
        "share_target_hit": float(tr["target_hit"].mean()), "share_gapped_stop": float(tr["gapped_stop"].mean()),
        "mean_dist_from_bottom": float(tr["dist_from_bottom"].mean()),
        "median_dist_from_bottom": float(tr["dist_from_bottom"].median()),
        "mean_stop_pct": float(tr["stop_pct"].mean()), "median_stop_pct": float(tr["stop_pct"].median()),
        "n_open_at_data_end": int(tr["open_at_data_end"].sum()),
        "matched_mean_r": float(tr["matched_mean_r"].mean()),
        "matched_mean_pct_return": float(tr["matched_mean_pct"].mean()),
        "matched_open_at_end_share": float(tr["matched_open_at_end_share"].mean()),
        "n_matched_per_trade": N_MATCH,
    })
    a = tr.assign(date=tr["signal_date"])
    out["diff_r"] = {k: v for k, v in cluster_bootstrap(a["r_multiple"], a["month"], a["matched_mean_r"],
                                                         a["month"], n_boot, seed).items()}
    out["diff_pct_return"] = {k: v for k, v in cluster_bootstrap(a["pct_return"], a["month"], a["matched_mean_pct"],
                                                                 a["month"], n_boot, seed).items()}
    out["diff_r"]["n_signal_months"] = int(a["month"].nunique())
    out["diff_pct_return"]["n_signal_months"] = int(a["month"].nunique())
    exits = tr["exit1_kind"].where(tr["exit2_kind"] == "", tr["exit1_kind"] + "+" + tr["exit2_kind"])
    out["exit_combinations"] = {str(k): int(v) for k, v in exits.value_counts().sort_index().items()}
    tab = {}
    for key, g in tr.groupby(tr["signal_date"].dt.year):
        tab[int(key)] = {"n_trades": int(len(g)), "win_rate": float(g["win"].mean()),
                         "mean_r": float(g["r_multiple"].mean()), "mean_pct_return": float(g["pct_return"].mean()),
                         "matched_mean_r": float(g["matched_mean_r"].mean()),
                         "matched_mean_pct_return": float(g["matched_mean_pct"].mean())}
    out["trade_table_by_signal_year"] = tab
    tab = {}
    for key, g in tr.groupby("regime"):
        tab[str(key)] = {"n_trades": int(len(g)), "win_rate": float(g["win"].mean()),
                         "mean_r": float(g["r_multiple"].mean()), "mean_pct_return": float(g["pct_return"].mean()),
                         "matched_mean_r": float(g["matched_mean_r"].mean()),
                         "matched_mean_pct_return": float(g["matched_mean_pct"].mean())}
    out["trade_table_by_signal_regime"] = tab
    return out


def exit_link_table(E: pd.DataFrame, o30: pd.DataFrame, n_boot: int = B_BOOT, seed: int = SEED) -> dict:
    out = {}
    for name, sel in (("up", 1), ("sideways", 0), ("down", -1), ("all", None)):
        a = o30 if sel is None else o30[o30["regime"] == sel]
        b = E if sel is None else E[E["regime"] == sel]
        a = _finite(a, "exit_link")
        b = _finite(b, "exit_link")
        row = {"n_o30": int(len(a)), "n_all_days": int(len(b))}
        for code, lab in EXIT_LABEL.items():
            row[f"o30_share_{lab}"] = float((a["exit_link"] == code).mean()) if len(a) else None
            row[f"all_share_{lab}"] = float((b["exit_link"] == code).mean()) if len(b) else None
            aa = a.assign(ind=(a["exit_link"] == code).astype(float))
            bb = b.assign(ind=(b["exit_link"] == code).astype(float))
            cb = cluster_bootstrap(aa["ind"], aa["month"], bb["ind"], bb["month"], n_boot, seed)
            row[f"diff_{lab}"] = {k: cb[k] for k in ("d", "ci95", "p", "t", "n_clusters", "n_draws_invalid")}
        out[name] = row
    return out


def reference_table(ref_frames: dict[str, pd.DataFrame], panel: pd.DataFrame, n_boot: int = B_BOOT,
                    seed: int = SEED) -> tuple[dict, list]:
    breadth = panel.drop_duplicates("date").set_index("date")["breadth"]
    out, rows = {}, []
    for tk, f in ref_frames.items():
        f = add_calendar(f.copy())
        e = f[f["elig"]]
        s = e[e["o30"]]
        for r in s.itertuples(index=False):
            rows.append({"ticker": tk, "date": str(pd.Timestamp(r.date).date()), "rsi14": r.rsi14,
                         "regime": REGIME_LABEL.get(int(r.regime)), "W10": r.W10, "R10": r.R10, "MAE10": r.MAE10,
                         "D10": r.D10, "exit_link": EXIT_LABEL.get(int(r.exit_link)) if np.isfinite(r.exit_link) else "",
                         "universe_breadth": float(breadth.get(pd.Timestamp(r.date), np.nan))})
        row = {"n_signals": int(len(s)), "n_eligible_days": int(len(e)),
               "signal_dates": [str(pd.Timestamp(d).date()) for d in s["date"]],
               "mean_W10_signals": float(s["W10"].mean()) if len(s) else None,
               "mean_R10_signals": float(s["R10"].mean()) if len(s) else None,
               "mean_W10_all_days": float(e["W10"].mean()), "mean_R10_all_days": float(e["R10"].mean())}
        if len(s):
            for col in ("W10", "R10"):
                cb = cluster_bootstrap(s[col], s["month"], e[col], e["month"], n_boot, seed)
                row[f"d_{col}"] = {k: cb[k] for k in ("d", "ci95", "p", "t", "n_clusters", "n_draws_invalid")}
        out[tk] = row
    return out, rows


def signals_table(o30: pd.DataFrame) -> pd.DataFrame:
    df = o30.sort_values(["date", "ticker"], kind="mergesort")
    lab = lambda m: (lambda v: m.get(int(v), "") if np.isfinite(v) else "")
    return pd.DataFrame({
        "ticker": df["ticker"].to_numpy(),
        "date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy(),
        "rsi14": df["rsi14"].to_numpy(),
        "check_S": df["chk_s"].map(lab(CHECK_LABEL)).to_numpy(),
        "check_E": df["chk_e"].map(lab(CHECK_LABEL)).to_numpy(),
        "check_R": df["chk_r"].map(lab(CHECK_LABEL)).to_numpy(),
        "regime": df["regime"].map(lab(REGIME_LABEL)).to_numpy(),
        "breadth": df["breadth"].to_numpy(),
        "market_wide": df["market_wide"].to_numpy(),
        "W10": df["W10"].to_numpy(), "R10": df["R10"].to_numpy(), "X10": df["X10"].to_numpy(),
        "X10_SMH": df["X10_SMH"].to_numpy(), "X10_beta": df["X10_beta"].to_numpy(), "beta": df["beta"].to_numpy(),
        "MAE10": df["MAE10"].to_numpy(), "D10": df["D10"].to_numpy(),
        "exit_link": df["exit_link"].map(lab(EXIT_LABEL)).to_numpy(),
    })


def trades_table(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per O30 signal. exit1/exit2 are the fills in time order with their weights (a single fill of weight
    1 when the whole position left at once); exitN_gapped is True for a stop fill at an open below the stop or a
    target fill at an open above the target. status: entered, no_entry_60 (no entry within 60 sessions) or
    censored (the 60-session window runs past the data end without an entry)."""
    df = trades.copy()
    for c in df.columns:
        if c.endswith("_date"):
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d").fillna("")
    for c in ("signal_i", "month", "resets", "entry_i", "n_trail_updates", "holding_sessions", "entry_quarter"):
        if c in df:
            df[c] = df[c].astype("Int64")
    return df


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write a CSV; gzip it when it is over 3 MB."""
    df.to_csv(path, index=False)
    if path.stat().st_size > 3 * 1024 * 1024:
        gz = path.with_suffix(path.suffix + ".gz")
        with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
            dst.write(src.read())
        path.unlink()
        return gz
    return path


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="the Yahoo daily parquet file (a copy)")
    ap.add_argument("--out", default="research/rsi/results")
    ap.add_argument("--boot", type=int, default=B_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    run_study(args.data, args.out, args.boot, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
