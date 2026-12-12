"""Ask 2: odds that each pressure point breaks within 1, 5 and 21 sessions, real-world (model) beside the
market's odds where a market exists. Design, validation and limits: research/edge/PRESSURE.md.

Pressure points and models (all fits end 2026-11-27, PREREG_P section 3; nothing is fitted on later data):
  * 2-year Treasury (official par curve, the series Polymarket and Kalshi settle on): fixed line 5.06% (the
    owner's ask) and the C4 rule (2-year up >= 50bp over 63 sessions; its line moves daily).
  * 30-year: ^TYX close above 5.481% (the framework's line, on Cboe's index) and the owner's rolling rule
    (close >= 5.00% and above the prior 20-session closing high); par-curve rows for the Kalshi/Polymarket ladders.
  * VIX / VIX3M >= 1.10 on a daily close (Cboe official closes).
  * ICE BofA US High Yield OAS above 4.61% (the 2025-04-07 peak) with BB and BBB spreads wider than 21
    sessions earlier.
  * C9: SPY close at or below 0.90 x its 252-session closing high (701.18 now) with the market fear gauge
    below 20 and C4 off.
  * A second credit-break event: events 1, 2 and 4 are judgmental hazards (stated assumptions and sources),
    event 5 is the HY OAS model; combined with a one-factor Gaussian copula.

Models (each chosen by a rolling-origin log-score test on data through 2026-11-27, PRESSURE.md section 3):
  * yields and HY OAS: filtered historical simulation of a constant-volatility random walk at the trailing
    63-session RMS of daily changes (beat GJR-GARCH and other windows for 2y and 30y yields, 2016-2026);
  * VIX/VIX3M: AR(1)-GARCH(1,1) on 10 ln(VIX/VIX3M) with bootstrapped standardized residuals (beat a
    kernel-conditional frequency and climatology, 2012-2026);
  * SPY: K1 (GJR-GARCH filtered historical simulation of daily bars, fitted through 2026-11-27) for the
    real-world odds, B1 as challenger (pressval: for SPY closes a fraction of a sigma below the origin
    close, the GARCH family beat B1's lognormal, which overstates small dips and understates large ones;
    the exits keep B1, which won there), and the risk-neutral FHS calibrated to SPY's own option quotes
    (research/edge/qfhs.py) for the market's odds;
  * VIX/VIX3M challenger ("other"): kernel-conditional frequency of past origins with a similar ratio;
  * the gauge factor of C9: share of historical fear states (replica gauge within 5 points of today's) in
    which, after SPY fell to the same relative distance, the gauge read below 20 at such a close.
  * SPY December-low ladder (Polymarket): B1 with Brownian-bridge lows is the model; K1 with its own simulated
    session lows is the challenger in `other` (A10); SPY's options (the Q engine's session lows) are in the flag
    q_options_touch when the Q gate is clean.

Market column (Amendment A10, from the first run after it): a prediction-market value is the midpoint only when
both sides are quoted, the spread is at most 0.10 and (Polymarket) liquidity is at least $500 -- A6's rule for
asks 3 and 4 -- otherwise blank with pm_blank:<reasons> and the quote in the flags; never a last trade or an
interpolated value; an event quoted on both venues keeps one row (the qualifying book with the tighter spread, then
the higher liquidity, then Kalshi) with the other venue's mid in its flags. pressure_market_clean() re-applies the
rule to rows logged before A10 as a labelled sensitivity; those rows are scored under the rule they were logged with.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import pressdata as pdx
from . import presstail

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
PDIR = pdx.PDIR
NY = "America/New_York"
ENGINE = "pressure-1.3"      # A11: R2 challenger in `other` of the 2y touch rows, selloff_state flags; no model or
# market value changes (S2 is not logged: A11, D-T4)
# (A10, pressure-1.2: market quote rule, one venue per event, K1-lows challenger, credit exit_day)
FIT_END = pd.Timestamp("2026-11-27")
HS = (1, 5, 21)
N_PATHS = 200_000
SEED = 20261212

LINES = {"ust2y": 5.06, "c4_bp": 0.50, "c4_lag": 63, "ust30y_tyx": 5.481, "shock30_floor": 5.00, "shock30_win": 20,
         "vix_ratio": 1.10, "hy_oas": 4.61, "c9_frac": 0.90, "c9_win": 252, "gauge": 20.0}


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).tz_localize(None)


# =================================================================== random-walk FHS (yields, OAS)

def rms_trailing(d: np.ndarray, n: int = 63) -> np.ndarray:
    """RMS of the n changes ending at each index (NaN before n)."""
    s = pd.Series(d * d).rolling(n).mean().to_numpy()
    return np.sqrt(s)


def rms_ratio_text(d) -> str:
    """'rms63/rms252 <ratio> (<rms63>/<rms252>)' from the last 63 and 252 daily changes, in the series' units
    (A10, PS-3: the model's sigma is the 63-session RMS; the ratio shows how far it sits from the longer window,
    which lost to it through 2025)."""
    x = np.asarray(d, float)
    x = x[np.isfinite(x)]
    if len(x) < 252:
        return "rms63/rms252 n/a"
    r63, r252 = float(np.sqrt(np.mean(x[-63:] ** 2))), float(np.sqrt(np.mean(x[-252:] ** 2)))
    return f"rms63/rms252 {r63 / r252:.3f} ({r63:.2f}/{r252:.2f})"


def rw_pool(d: pd.Series, start, end, n: int = 63) -> np.ndarray:
    """Standardized changes d_t / rms_n(t-1) over [start, end], rescaled to unit variance."""
    r = rms_trailing(d.to_numpy(), n)
    z = d.to_numpy()[1:] / r[:-1]
    idx = d.index[1:]
    z = z[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end)) & np.isfinite(z)]
    return z / z.std()


def rw_paths(sigma: float, pool: np.ndarray, h: int, n: int, rng) -> np.ndarray:
    """[n, h] cumulative changes (same units as sigma)."""
    return np.cumsum(sigma * pool[rng.integers(0, len(pool), (n, h))], axis=1)


# =================================================================== VIX / VIX3M

def vix_fit(x: pd.Series) -> dict:
    """AR(1)-GARCH(1,1) on 10 x (fitted through FIT_END), with the standardized residual pool."""
    from arch import arch_model
    xs = (x[x.index <= FIT_END] * 10).dropna()
    r = arch_model(xs, mean="AR", lags=1, vol="GARCH", p=1, o=0, q=1, dist="normal").fit(disp="off")
    pr = r.params
    phi = float(pr.iloc[1])
    res = r.resid.dropna()
    z = (res / r.conditional_volatility.loc[res.index]).to_numpy()
    return {"c": float(pr["Const"]), "phi": phi, "omega": float(pr["omega"]), "alpha": float(pr["alpha[1]"]),
            "beta": float(pr["beta[1]"]), "pool": z / z.std(), "n_fit": int(len(xs)), "fit_start": f"{xs.index[0]:%Y-%m-%d}"}


def vix_state(m: dict, x: pd.Series) -> tuple[float, float]:
    """Filter the variance through the last observation of x (unscaled); returns (x_T*10, s2_{T+1})."""
    xs = (x * 10).to_numpy()
    s2 = float(np.var(np.diff(xs[:500])))
    for t in range(1, len(xs)):
        e = xs[t] - m["c"] - m["phi"] * xs[t - 1]
        s2 = m["omega"] + m["alpha"] * e * e + m["beta"] * s2
    return float(xs[-1]), s2


def vix_paths(m: dict, x0: float, s2: float, h: int, n: int, rng) -> np.ndarray:
    """[n, h] simulated ratios VIX/VIX3M."""
    xx = np.full(n, x0)
    ss = np.full(n, s2)
    out = np.empty((n, h))
    for t in range(h):
        e = np.sqrt(ss) * m["pool"][rng.integers(0, len(m["pool"]), n)]
        xx = m["c"] + m["phi"] * xx + e
        ss = m["omega"] + m["alpha"] * e * e + m["beta"] * ss
        out[:, t] = np.exp(xx / 10.0)
    return out


def vix_kernel(x: pd.Series, x0: float, hs, line: float, bw: float = 0.02) -> dict:
    """Kernel-conditional frequency (the challenger): Gaussian-weighted share of past origins (ln ratio within
    about bw of x0) whose next h closes reached the line; only origins whose 21-session window ends by
    FIT_END."""
    xv = x[x.index <= FIT_END].to_numpy()
    n = len(xv) - 21
    w = np.exp(-0.5 * ((xv[:n] - x0) / bw) ** 2)
    out = {}
    for h in hs:
        ev = np.array([xv[i + 1:i + 1 + h].max() >= math.log(line) for i in range(n)], float)
        out[h] = float(np.sum(w * ev) / np.sum(w)) if w.sum() > 1e-9 else np.nan
    return out


# =================================================================== helpers

def first_hit(mask: np.ndarray) -> np.ndarray:
    """[n, h] boolean -> first index hit (h if none)."""
    h = mask.shape[1]
    any_ = mask.any(1)
    return np.where(any_, mask.argmax(1), h)


def p_within(hit_idx: np.ndarray, h: int) -> float:
    return float((hit_idx < h).mean())


def sessions_after(day: pd.Timestamp, n: int) -> pd.DatetimeIndex:
    from . import livedata
    return livedata.sessions_after(pd.Timestamp(day).normalize(), n)


def sessions_to(day: pd.Timestamp, end: pd.Timestamp) -> int:
    s = sessions_after(day, 80)
    return int((s <= pd.Timestamp(end)).sum())


def logit_interp(p_lo: float, p_hi: float, k_lo: float, k_hi: float, k: float) -> float:
    """Interpolate a touch-probability ladder between strikes on the logit scale."""
    if not (np.isfinite(p_lo) and np.isfinite(p_hi)):
        return np.nan
    a = np.log(np.clip(p_lo, 1e-4, 1 - 1e-4) / (1 - np.clip(p_lo, 1e-4, 1 - 1e-4)))
    b = np.log(np.clip(p_hi, 1e-4, 1 - 1e-4) / (1 - np.clip(p_hi, 1e-4, 1 - 1e-4)))
    w = (k - k_lo) / (k_hi - k_lo)
    return float(1 / (1 + np.exp(-(a + w * (b - a)))))


# =================================================================== the fear-gauge replica (C9 factor)

def spx_panel(max_age_h: float = 6.0) -> pd.DataFrame:
    """S&P 500 constituents' daily closes (the breadth legs of the replica gauge): cached history plus the
    last 15 days when stale. attrs: captured_ny and counts_through of the file (A11: the scorer's gauge reads no date
    after counts_through, since a pm run's refresh holds the session so far).

    A11 (scorer fix): a refresh first drops the rows dated after the counts_through of the file it replaces (rows the
    previous fetch took before their session's close) and then merges what it downloaded, so a ticker whose download
    fails loses such a row (missing, never a pre-close value standing as a close). Every row dated on or before the
    new file's counts_through is then a close. With every ticker downloaded the panel is the same as before."""
    import io
    import requests
    import yfinance as yf
    fn = PDIR / "spx_panel.parquet"
    d = pd.read_parquet(fn) if fn.exists() else None
    if d is None:
        raise FileNotFoundError("spx_panel.parquet missing: run `python -m research.edge.pressure --init-spx`")
    if pdx._stale(fn, max_age_h):
        ct_old = pdx.counts_through(fn)       # A11 (scorer fix): the last session closed when the file was written
        syms = sorted(d["ticker"].unique())
        s0 = (pd.Timestamp.now(tz=NY).normalize() - pd.Timedelta(days=15)).tz_localize(None)
        frames = []
        for k in range(0, len(syms), 120):
            chunk = syms[k:k + 120]
            got = yf.download(chunk, start=s0.strftime("%Y-%m-%d"), auto_adjust=False, group_by="ticker",
                              progress=False, threads=True)
            lv0 = got.columns.get_level_values(0) if isinstance(got.columns, pd.MultiIndex) else []
            for s in chunk:
                if s in lv0:
                    x = got[s][["Close", "Adj Close"]].dropna().reset_index()
                    x.columns = ["date", "close", "adj_close"]
                    x["ticker"] = s
                    frames.append(x)
        if frames:
            new = pd.concat(frames, ignore_index=True)
            new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
            ko = d.set_index(["ticker", "date"]).index
            kn = new.set_index(["ticker", "date"]).index
            keep = ~ko.isin(kn)
            if ct_old is not None:            # A11 (scorer fix): no pre-close row survives a later write
                keep &= (pd.to_datetime(d["date"]).dt.normalize() <= pd.Timestamp(ct_old)).to_numpy()
            d = pd.concat([d[keep], new], ignore_index=True)
            d.to_parquet(fn, index=False)
    d["date"] = pd.to_datetime(d["date"])
    d.attrs.update(pdx.capture_attrs(fn))     # A11 (scorer fix): when the panel was fetched; values unchanged
    return d


def init_spx() -> None:
    import io
    import requests
    import yfinance as yf
    r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=pdx.UA, timeout=30)
    t = pd.read_html(io.StringIO(r.text))[0]
    syms = sorted({s.replace(".", "-") for s in t.Symbol})
    t.to_csv(PDIR / "spx_constituents.csv", index=False)
    frames = []
    for k in range(0, len(syms), 100):
        chunk = syms[k:k + 100]
        got = yf.download(chunk, start="2010-01-01", auto_adjust=False, group_by="ticker", progress=False, threads=True)
        for s in chunk:
            if s in got.columns.get_level_values(0):
                x = got[s][["Close", "Adj Close"]].dropna().reset_index()
                x.columns = ["date", "close", "adj_close"]
                x["ticker"] = s
                frames.append(x)
        time.sleep(2)
    pd.concat(frames, ignore_index=True).to_parquet(PDIR / "spx_panel.parquet", index=False)


def _prank(s: pd.Series, n: int = 756) -> pd.Series:
    s = s.dropna()
    v = s.to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(n - 1, len(v)):
        w = v[i - n + 1:i + 1]
        out[i] = 100.0 * (w <= v[i]).mean()
    return pd.Series(out, s.index)


def gauge_replica(y: pd.DataFrame, spx: pd.DataFrame) -> pd.DataFrame:
    """The owner's market gauge (CLAUDE.md: mean of six 756-session percentile ranks), rebuilt from public
    data: momentum (SPY adj. close vs its 125-day mean), volatility (VIX vs its 50-day mean, inverted), safe
    haven (SPY minus IEF 20-day return, closes), junk (HYG/SHY 63-day change, adj.), strength (S&P 500 new
    126-session closing highs minus lows, 5-day mean) and breadth (advances minus declines, 19-day mean).
    Matches the owner's readings 6.5 (12-10, exact), 15.6 (12-09: 15.5), 33.5 (12-03: 34.8); 21.0 on 12-08
    vs 16.3 here. The universe (~700 tickers) and the strength lookback are not documented: assumptions."""
    A = pdx.ywide(y, "adj_close")
    C = pdx.ywide(y, "close")
    spy, ief, hyg, shy = (A[k].dropna() for k in ("SPY", "IEF", "HYG", "SHY"))
    vix = C["^VIX"].dropna()
    comp = pd.DataFrame({
        "momentum": _prank(spy / spy.rolling(125).mean() - 1),
        "volatility": _prank(-(vix / vix.rolling(50).mean() - 1)),
        "safehaven": _prank(C["SPY"].pct_change(20) - C["IEF"].pct_change(20)),
        "junk": _prank((hyg / shy).pct_change(63)),
    })
    P = spx.pivot(index="date", columns="ticker", values="close").sort_index()
    r = P.pct_change()
    ad = ((r > 0).sum(1) - (r < 0).sum(1)).rolling(19).mean()
    hi = P.shift(1).rolling(126, min_periods=100).max()
    lo = P.shift(1).rolling(126, min_periods=100).min()
    st = ((P > hi).sum(1) - (P < lo).sum(1)).rolling(5).mean()
    comp["strength"] = _prank(st.iloc[150:])
    comp["breadth"] = _prank(ad.iloc[30:])
    comp["FG"] = comp[["momentum", "volatility", "safehaven", "junk", "strength", "breadth"]].mean(1, skipna=False)
    return comp


def c9_gauge_factor(G: pd.Series, spy: pd.Series, g0: float, dist: float, h: int, band: float = 5.0) -> dict:
    """Share of historical origins (through FIT_END, replica gauge within +-band of g0) at which, once SPY
    closed at or below (1 - dist) x the origin close within h sessions, the gauge was below 20 at such a
    close. Episode-level Beta(0.5, 0.5) posterior mean; episodes = origins more than 5 sessions apart."""
    idx = G.dropna().index.intersection(spy.index)
    g = G.reindex(idx).to_numpy()
    s = spy.reindex(idx).to_numpy()
    D = idx
    rec = []
    for i in range(len(g) - h):
        if D[i] > FIT_END or abs(g[i] - g0) > band:
            continue
        w = np.arange(i + 1, i + 1 + h)
        below = s[w] <= s[i] * (1 - max(dist, 0.0))
        if below.any():
            rec.append((i, bool((below & (G.reindex(idx).to_numpy()[w] < LINES["gauge"])).any())))
    if not rec:
        return {"factor": np.nan, "n": 0, "episodes": 0}
    e = pd.DataFrame(rec, columns=["i", "ok"])
    e["ep"] = (e["i"].diff().fillna(99) > 5).cumsum()
    ep = e.groupby("ep")["ok"].mean()
    k, n = float(ep.sum()), int(len(ep))
    return {"factor": (k + 0.5) / (n + 1.0), "raw": float(e["ok"].mean()), "n": int(len(e)), "episodes": n,
            "episode_misses": int((ep < 1).sum())}


# =================================================================== credit events (judgmental)

# Hazards for the next 1 / 5 / 21 sessions. Each is a stated judgment, not a fitted model; the inputs and
# sources are in PRESSURE.md section 5 and research/edge/knowledge notes (facts_macro.md section 6).
CREDIT_JUDGMENT = {
    "ev1_coreweave_loan": {
        "label": "CoreWeave Meta-linked loan pulled or priced above 8%",
        "p": {1: 0.002, 5: 0.006, 21: 0.015},
        "why": "launched, reported oversubscribed (>$10bn orders) at about SOFR+300 (~7%), below the 8% line; "
               "a pull after allocation is rare; terms unconfirmed by a primary source"},
    "ev2_oracle_two_junk": {
        "label": "Oracle junk at a second agency (two of Moody's, S&P, Fitch at BB+/Ba1 or lower)",
        "p": {1: 0.001, 5: 0.004, 21: 0.010},
        "why": "no agency rates Oracle junk now (Baa2 negative / BBB- stable / BBB stable, SEC FWP 2026-11-02); "
               "two junk ratings need S&P one notch plus Moody's or Fitch two notches; Polymarket prices one "
               "junk rating (Moody's or S&P) by 12-31 at about 0.05; earnings 12-14 is the catalyst"},
    "ev4_new_gate": {
        "label": "a new (first-time) private-credit / BDC withdrawal gate",
        "p": {1: 0.015, 5: 0.07, 21: 0.25},
        "why": "first-time caps in 2026: about 4 in Q1 and 2 in Q2, none since; Q4 tender results at Apollo, Ares, "
               "BlackRock/HPS and Blue Owl are due in December (Reuters 12-05), but most of those funds have "
               "capped before (repeat caps do not count, per the framework's Dec 6 and Dec 10 checks)"},
}
ORACLE_ONE_JUNK = {"p_dec31": 0.03, "why": "S&P is one notch above junk (BBB- stable); a cut at or after the 12-14 "
                   "earnings is possible but S&P moved to stable in July; Moody's needs two notches"}
COPULA_RHO = 0.3


def union_copula(ps: list, rho: float = COPULA_RHO, n: int = 400_000, seed: int = 7) -> float:
    """P(at least one) under a one-factor Gaussian copula with pairwise latent correlation rho."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(n)
    hit = np.zeros(n, bool)
    for p in ps:
        if p <= 0:
            continue
        e = math.sqrt(rho) * m + math.sqrt(1 - rho) * rng.standard_normal(n)
        hit |= e > norm.ppf(1 - p)
    return float(hit.mean())


# =================================================================== markets

MARKETS = {  # December 2026 events (fetched each run; rows go blank once an event closes)
    "pm_2y_high": ("poly", 1116514),
    "pm_30y_high": ("poly", 956929),
    "pm_spy_dec": ("poly", 1456698),
    "pm_orcl_junk": ("poly", 1219847),
    "ks_30y_high": ("kalshi", "KX30YRDIRHM-26DEC31H"),
    "ks_2y_high": ("kalshi", "KX2YRDIRHM-26DEC31H"),
}
MARKET_END = pd.Timestamp("2026-12-31")


def _num_in(s: str) -> float:
    m = re.findall(r"[-+]?\d[\d,]*\.?\d*", str(s))
    return float(m[0].replace(",", "")) if m else np.nan


LADDER_COLS = ["K", "p", "bid", "ask", "liq", "flag", "label"]


def liq_flag(venue: str, liq) -> str:
    """The book's liquidity (US$, rounded) for the record: pm_liq=<x> (Polymarket) or kalshi_liq=<x>; '' if unknown."""
    v = pdx._f(liq)
    return f"{'kalshi' if venue == 'kalshi' else 'pm'}_liq={v:.0f}" if np.isfinite(v) else ""


def poly_ladder(mk: list, kind: str) -> pd.DataFrame:
    """Active strikes of a Polymarket ladder: kind 'up' (hit >= K) or 'down' (dip to <= K). p is the market value
    under A6's quote rule as A10 extends it to the pressure rows (pdx.market_mid with the $500 liquidity gate):
    blank, with the reason and the quote in 'flag', unless the book is two-sided, at most 0.10 wide and liquid."""
    rows = []
    for m in mk if isinstance(mk, list) else []:
        g = str(m.get("group") or "")
        if m.get("closed"):
            continue
        down = ("↓" in g) or g.lower().startswith("below")
        if (kind == "down") != down:
            continue
        liq = pdx._f(m.get("liquidity"))
        p, fl = pdx.market_mid(m.get("bid", np.nan), m.get("ask", np.nan), m.get("last", np.nan),
                               liquidity=liq, min_liq=pdx.PM_MIN_LIQ)
        rows.append({"K": _num_in(g), "p": p, "bid": m.get("bid"), "ask": m.get("ask"), "liq": liq,
                     "flag": ";".join(x for x in (fl, liq_flag("polymarket", liq)) if x), "label": g})
    return pd.DataFrame(rows).sort_values("K") if rows else pd.DataFrame(columns=LADDER_COLS)


def kalshi_ladder(mk: list) -> pd.DataFrame:
    """Active 'X% or above' strikes: YES if the settlement value > floor_strike (two-decimal yields). p follows the
    same quote rule without the liquidity gate (A6 gates Polymarket books only); the liquidity, when the API gives
    it, is kept as kalshi_liq= for the one-venue-per-event rule."""
    rows = []
    for m in mk if isinstance(mk, list) else []:
        if m.get("status") not in ("active", "open"):
            continue
        if m.get("strike_type") != "greater" or not np.isfinite(m.get("floor_strike", np.nan)):
            continue
        liq = pdx._f(m.get("liquidity"))
        p, fl = pdx.market_mid(m.get("yes_bid", np.nan), m.get("yes_ask", np.nan), m.get("last", np.nan))
        rows.append({"K": round(m["floor_strike"] + 0.01, 2), "p": p, "bid": m.get("yes_bid"), "ask": m.get("yes_ask"),
                     "liq": liq, "flag": ";".join(x for x in (fl, liq_flag("kalshi", liq)) if x),
                     "label": m.get("subtitle") or m.get("title")})
    return pd.DataFrame(rows).sort_values("K") if rows else pd.DataFrame(columns=LADDER_COLS)


# ------------------------------------------------- A10: one market per event, and the rule re-applied to logged rows

_BOOK_RE = re.compile(r"yes bid/ask ([^/;\s]+)/([^;\s]+)")


def _txt(x) -> str:
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else str(x)


def market_venue(method) -> str:
    """'kalshi' or 'polymarket' for a prediction-market row's market_method; '' for any other method (options)."""
    m = _txt(method)
    return "kalshi" if m.startswith("kalshi") else ("polymarket" if m.startswith("polymarket") else "")


def row_book(row) -> tuple[float, float, float]:
    """(bid, ask, liquidity) of a prediction-market row, read from its detail ('yes bid/ask <bid>/<ask>') and flags
    (pm_liq= or kalshi_liq=); NaN where the row does not hold them."""
    m = _BOOK_RE.search(_txt(row.get("detail")))
    b, a = (pdx._f(m.group(1)), pdx._f(m.group(2))) if m else (np.nan, np.nan)
    lq = np.nan
    for f in _txt(row.get("flags")).split(";"):
        if f.startswith(("pm_liq=", "kalshi_liq=")):
            lq = pdx._f(f.split("=", 1)[1])
    return b, a, lq


def _two_sided(b: float, a: float) -> bool:
    return np.isfinite(b) and np.isfinite(a) and 0 < b <= a < 1


def venue_rank(row, market_col: str = "market") -> tuple:
    """Sort key of the one-venue-per-event rule: a book that qualifies (its market value is not blank) first, then the
    tighter spread, then the higher liquidity (unknown counts as lowest), then Kalshi."""
    b, a, lq = row_book(row)
    v = pdx._f(row.get(market_col))
    spread = round(a - b, 9) if _two_sided(b, a) else np.inf
    return (0 if np.isfinite(v) else 1, spread, -lq if np.isfinite(lq) else np.inf,
            0 if market_venue(row.get("market_method")) == "kalshi" else 1)


def other_venue_flag(row, market_col: str = "market") -> str:
    """other_venue=<method>:mid=<x>:book=<bid>/<ask>[:blank] for a venue whose row gives way to the kept one."""
    b, a, _ = row_book(row)
    mid = f"{0.5 * (b + a):.4g}" if _two_sided(b, a) else "none"
    blank = "" if np.isfinite(pdx._f(row.get(market_col))) else ":blank"
    return f"other_venue={_txt(row.get('market_method'))}:mid={mid}:book={b:g}/{a:g}{blank}"


def venue_groups(rows: list, keys=("key", "event", "horizon_sessions")) -> list:
    """Index lists of prediction-market rows that state the same event (same keys) on more than one venue."""
    g = {}
    for i, r in enumerate(rows):
        if market_venue(r.get("market_method")):
            g.setdefault(tuple(r.get(k) for k in keys), []).append(i)
    return [ix for ix in g.values() if len({market_venue(rows[i].get("market_method")) for i in ix}) > 1]


def dedup_venues(rows: list) -> list:
    """A10, one market per event: of the rows that state the same (key, event, horizon) on Polymarket and Kalshi, keep
    the one ranked first by venue_rank and drop the others (the model value is the same number from the same paths);
    the kept row records each dropped venue's mid and book in its flags (other_venue=...)."""
    rows = list(rows)
    drop = set()
    for ix in venue_groups(rows):
        order = sorted(ix, key=lambda i: venue_rank(rows[i]))
        keep, gone = order[0], order[1:]
        notes = [other_venue_flag(rows[i]) for i in gone]
        rows[keep] = dict(rows[keep], flags=_join(_txt(rows[keep].get("flags")), *notes))
        drop.update(gone)
    return [r for i, r in enumerate(rows) if i not in drop]


def _join(*parts) -> str:
    return ";".join(x for x in parts if x)


def pressure_market_clean(rows) -> pd.DataFrame:
    """A10 sensitivity for logged pressure rows (informational: no logged file is rewritten, and rows keep being scored
    under the rule they were logged with). Re-applies the A10 market rule to each row that has a market value:
      * prediction-market rows (market_method polymarket_* / kalshi_*): the book in the row's detail must be two-sided
        (bid > 0, ask < 1) and at most 0.10 wide (pdx.market_mid); Polymarket rows below $500 of liquidity are blank;
        a row logged without its liquidity (every row before A10) keeps its value with the note liquidity_unknown;
        a row whose detail holds no book (the Oracle row before A10) cannot be checked: clean_unchecked:book_not_in_row;
      * an interpolated value (polymarket_logit_interp) is blank: interpolated;
      * option-implied values (rnfhs and the C9 product) are not prediction-market quotes and are kept;
      * then one venue per event (dedup_venues' order, per run): the other venues' rows leave the clean set.
    Returns a copy with market_clean, gap_clean, clean_keep (row in the clean comparison) and clean_flags."""
    df = (rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))).copy().reset_index(drop=True)
    mc, cf = [], []
    for r in df.to_dict("records"):
        v = pdx._f(r.get("market"))
        meth = _txt(r.get("market_method"))
        ven = market_venue(meth)
        if not np.isfinite(v):
            mc.append(np.nan)
            cf.append("")
        elif "interp" in meth:
            mc.append(np.nan)
            cf.append(f"pm_blank:interpolated;pm_interp={v:.4g}")
        elif ven:
            b, a, lq = row_book(r)
            if not _BOOK_RE.search(_txt(r.get("detail"))):
                mc.append(np.nan)
                cf.append("clean_unchecked:book_not_in_row")
                continue
            gate = ven == "polymarket" and np.isfinite(lq)
            p, fl = pdx.market_mid(b, a, liquidity=lq if gate else None, min_liq=pdx.PM_MIN_LIQ if gate else None)
            note = "liquidity_unknown" if ven == "polymarket" and not np.isfinite(lq) else ""
            mc.append(p)
            cf.append(";".join(x for x in (fl, note) if x))
        else:
            mc.append(v)
            cf.append("")
    df["market_clean"] = mc
    df["clean_flags"] = cf
    df["clean_keep"] = np.isfinite(df["market_clean"].astype(float))
    recs = df.to_dict("records")
    keys = ("run", "key", "event", "horizon_sessions") if "run" in df else ("key", "event", "horizon_sessions")
    for ix in venue_groups(recs, keys):
        order = sorted(ix, key=lambda i: venue_rank(recs[i], "market_clean"))
        keep, gone = order[0], order[1:]
        kept_as = f"duplicate_venue:kept={_txt(recs[keep].get('market_method'))}"
        for i in gone:
            df.loc[i, "clean_keep"] = False
            df.loc[i, "clean_flags"] = _join(df.loc[i, "clean_flags"], kept_as)
        notes = [other_venue_flag(recs[i], "market_clean") for i in gone]
        df.loc[keep, "clean_flags"] = _join(df.loc[keep, "clean_flags"], *notes)
    df["gap_clean"] = df["model"].astype(float) - df["market_clean"].astype(float)
    return df


# =================================================================== SPY (C9): P from B1/K1, Q from SPY options

SPY_DIV = {"ex": pd.Timestamp("2026-12-18"), "amount": 1.85,
           "why": "expected ex-date 12-18 and ~$1.79-1.98 (secondary sources, not yet declared); the C9 line is on "
                  "the unadjusted close, so the ex-date drop counts"}


def div_k_ex(t0: pd.Timestamp, fut: pd.DatetimeIndex, H: int, div: dict = SPY_DIV) -> int:
    """Index of the first simulated close on or after the ex-date (closes [k_ex:] are ex-dividend); H when the
    dividend is not ahead: beyond the window, or already in S0 (t0 on or after the ex-date) (Amendment A9)."""
    if t0 >= div["ex"]:
        return H
    return int((fut[:H] < div["ex"]).sum())


def spy_div_plan(t0: pd.Timestamp, fut: pd.DatetimeIndex, H: int, pre: list, carry_src: str, mu_q: float,
                 S_impl: float, div: dict = SPY_DIV) -> dict:
    """How SPY's Q paths carry the discrete dividend (Amendment A9). An expiry's parity forward holds the dividend
    when the ex-date is on or before it (a rate forward never does). Q starts at the cum-dividend spot: S_impl, or
    S_impl + amount when the front forward already holds the dividend (S_impl = F0 D0 is then the ex-dividend
    level). A parity carry from a front without the dividend to a last expiry with it holds the drop, so the drift
    adds it back (the ex-date drop supplies it); with the dividend in both forwards or in neither, or a rate carry,
    the carry holds none. The drop applies to closes [k_ex:] (div_k_ex)."""
    ahead = t0 < div["ex"]
    k_ex = div_k_ex(t0, fut, H, div)

    def holds(e) -> bool:
        return ahead and div["ex"] <= e.expiry and "forward_from_rate" not in e.flags
    f_div, l_div = holds(pre[0][1]), holds(pre[-1][1])
    S_q = S_impl + div["amount"] if f_div else S_impl
    add_back = carry_src == "parity" and l_div and not f_div
    g = mu_q - (math.log(1 - div["amount"] / S_q) / pre[-1][0] if add_back else 0.0)
    d_frac = div["amount"] / S_q if k_ex < H else 0.0
    return {"ahead": ahead, "k_ex": k_ex, "S_q": S_q, "g": g, "d_frac": d_frac, "front_holds": f_div,
            "last_holds": l_div, "add_back": add_back}


def spy_bars(t0: pd.Timestamp, run: str, tag: str = "") -> tuple[Path, list]:
    """SPY daily bars through the origin (the pm run's origin bar is the session so far). The base is live.py's
    newest record bar file cut to complete sessions before the origin (live.bar_base), so SPY's origin bar always
    comes from this download: if it fails the panel ends before the origin and the SPY block says so, instead of
    a pm file's 2:53pm bar standing as S0 (Amendment A9). Tagged runs write spy_bars_<t0>_<run>_<tag>."""
    from . import data, live, livedata
    bdf, _ = live.bar_base(t0, data.latest_daily_file())
    d, _ = livedata.refresh_daily(["SPY"], days=12, base_df=bdf[bdf["ticker"] == "SPY"])
    d = d[(d["ticker"] == "SPY") & (d["date"] <= t0)].sort_values("date")
    d, filled = live.fill_origin_close(d, t0, ["SPY"])
    fn = PDIR / live.bar_file_name("spy_bars", t0, run, tag)
    live.write_parquet_atomic(d, fn)
    if run == "pm" and live.partial_bar_check(fn, ["SPY"], t0).get("from_5m"):
        filled = sorted(set(filled) | {"SPY"})
    return fn, filled


def spy_block(t0: pd.Timestamp, run: str, run_id: str, fut: pd.DatetimeIndex, n_paths: int, H: int = 21,
              replay: str | None = None, tag: str = "") -> dict:
    from . import chains, evalp, live, livedata, pb1, prodfit, qfhs, simlive
    from .simbatch import BatchPools
    fit, meta, fit_sha = prodfit.load(None)
    vp = fit.params
    r_f = livedata.tbill_rate(t0)
    dfile, filled = spy_bars(t0, run, tag)
    empty = pd.DataFrame(columns=["ticker", "report_date", "timing", "source"])
    p, s2T, qT = live.build_state(fit, dfile, ["SPY"], empty, t0)
    if p.dates[-1] != t0:
        raise RuntimeError(f"SPY panel ends {p.dates[-1]:%Y-%m-%d}, origin {t0:%Y-%m-%d}")
    i0 = len(p.dates) - 1
    S0 = float(p.close[i0, 0])
    sd = float(evalp.trailing_vol(p, i0, 0))
    beta = float(fit.beta["SPY"])
    mu_p = math.log1p(r_f + beta * evalp.LAMBDA) / 252.0
    seed_day = int(t0.strftime("%Y%m%d"))
    run_code = 1 if run == "am" else 2
    out = {"S0": S0, "sd_b1": sd, "beta": beta, "mu_p": mu_p, "fit": meta, "fit_sha": fit_sha,
           "flags": ["close_from_intraday"] if "SPY" in filled else [],
           "chains_source": f"archive:{replay}" if replay else "yahoo_live"}
    # B1 (production P)
    sb = pb1.simulate(np.array([sd]), np.array([mu_p]), np.array([H]),
                      np.random.default_rng([SEED, seed_day, run_code, 31]), n_paths, up=1e9, dn=1e-9, keep_path=H)
    out["B1"] = {"close": S0 * sb["path"]["close"], "open": S0 * sb["path"]["open"], "sd": sd}
    # K1 challenger
    w = np.array([evalp.intercept(vp, "SPY")])
    s2 = np.array([s2T[0]])
    q = np.array([qT[0] if qT is not None else s2T[0]])
    ratio = np.array([vp.rv_ratio["SPY"]])
    cap = np.array([evalp.S2_CAP * vp.target["SPY"]])
    bp = BatchPools.build([fit.pools["SPY"]], fit.xs, 0.3)
    sk = simlive.simulate(bp, np.zeros(n_paths, int), vp.kind, vp, w, s2, q, ratio, np.array([mu_p]), np.array([H]),
                          np.random.default_rng([SEED, seed_day, run_code, 32]), up=1e9, dn=1e-9, keep_path=H,
                          s2_cap=cap)
    # A10 (PS-4): K1's own simulated session lows (no new draws) for the December-low ladder's challenger column
    out["K1"] = {"close": S0 * sk["path"]["close"], "low": S0 * sk["path"]["low"]}
    # Q from SPY's options
    try:
        pacer = chains.Pacer(spacing=1.0)

        def plan_fn(nm, exps):
            return live.plan_expiries(exps, fut, H, fut[H - 1], None, ())
        if replay:
            ch = live.replay_plans(["SPY"], plan_fn, replay, t0, {"SPY": S0})
        else:
            ch = live.fetch_plans(["SPY"], plan_fn, pacer, run_id)
        rec = ch["SPY"]
        if rec.get("error"):
            raise RuntimeError(rec["error"])
        tq = live.quote_time(rec)
        spot = float((rec.get("underlying") or {}).get("regularMarketPrice") or S0)
        built = {}
        for e, (calls, puts) in rec["raw"].items():
            ex = chains.build_expiry("SPY", e, tq, spot, r_f, calls, puts)
            if ex is not None:
                built[e] = ex
        pre = [(n, built[e]) for n, e in rec["plan"]["pre"] if e in built]
        if not pre:
            raise RuntimeError("no_pre_event_expiry")
        S_impl = pre[0][1].F * pre[0][1].D
        mu_q, carry_src = live.q_carry(pre[0], pre[-1])     # the exits' carry rule (A9)
        st = {"w": w, "s2": s2, "q": q, "ratio": ratio, "cap": cap, "mu_q": np.array([mu_q])}
        bpq = simlive.add_segment_cgf(BatchPools.build([fit.pools["SPY"]], fit.xs, 0.3))
        kint, lv, qstats, _ = qfhs.calibrate_joint(bpq, vp.kind, vp, st, [pre], np.array([S_impl]), live.N_CAL,
                                                   [live.SEED, seed_day, run_code, 21, live.name_seed("SPY")],
                                                   iters=live.LM_ITERS)
        kap = live.kappa_matrix(kint[0], [n for n, _ in pre], H)[None, :]
        # discrete dividend: simulate without it from the cum-dividend spot and drop the closes on the ex-date
        dv = spy_div_plan(t0, fut, H, pre, carry_src, mu_q, S_impl)
        g, k_ex, d_frac, S_q = dv["g"], dv["k_ex"], dv["d_frac"], dv["S_q"]
        sq = simlive.simulate(bpq, np.zeros(n_paths, int), vp.kind, vp, st["w"], st["s2"], st["q"], st["ratio"],
                              np.array([g]), np.array([H]), np.random.default_rng([SEED, seed_day, run_code, 33]),
                              up=1e9, dn=1e-9, kappa=kap, keep_path=H, s2_cap=st["cap"], lv=(lv[:, 0], lv[:, 1]),
                              split=True)
        cq = S_q * sq["path"]["close"]
        lq = S_q * sq["path"]["low"]          # A10 (SB-1): the same Q paths' session lows (no new draws, no new fit)
        div_q = 1.0
        if k_ex < H:
            cq[:, k_ex:] *= (1 - d_frac)
            lq[:, k_ex:] *= (1 - d_frac)
            div_q = 1 - d_frac
        gate = live.q_gate(qstats[0], S_impl, S0)
        out["Q"] = {"close": cq, "low": lq, "S_impl": S_impl, "S_q": S_q, "mu_q": mu_q, "carry_src": carry_src,
                    "div": {k: v for k, v in dv.items() if k != "g"}, "gate": gate, "stats": {k: v for k, v in qstats[0].items()
                    if k != "fit_table"}, "kappa": [float(x) for x in kint[0]], "lv": [float(x) for x in lv[0]],
                    "expiries": [f"{e.expiry:%Y-%m-%d}" for _, e in pre], "quote_time": f"{tq:%Y-%m-%d %H:%M}",
                    "cv": cq[:, -1] / S_q * math.exp(-g * H) / div_q - 1.0,
                    "lv_at_bound": bool(np.any(np.isclose(lv[0], qfhs.LV_BOUNDS[0])) or np.any(np.isclose(lv[0], qfhs.LV_BOUNDS[1])))}
    except Exception as ex:
        out["flags"].append(f"spy_q_error:{type(ex).__name__}:{str(ex)[:100]}")
    p_dividend(out, t0, fut, H, S0)
    return out


def p_dividend(out: dict, t0: pd.Timestamp, fut: pd.DatetimeIndex, H: int, S0: float) -> dict:
    """SPY's dividend on the P paths (in place): they are total-return and the C9 line is on the unadjusted close, so
    the closes from the ex-date on drop by the amount (B1's opens too, and from A10 K1's session lows: the ex-date
    session opens ex-dividend); nothing drops once the ex-date is on or before t0 (S0 is then ex-dividend)."""
    k_ex = div_k_ex(t0, fut, H)
    if k_ex < H:
        f = 1.0 - SPY_DIV["amount"] / S0
        for m in ("B1", "K1"):
            out[m]["close"][:, k_ex:] *= f
        out["B1"]["open"][:, k_ex:] *= f
        if "low" in out["K1"]:
            out["K1"]["low"][:, k_ex:] *= f
        out["div_applied"] = {"session_index": k_ex, "amount": SPY_DIV["amount"]}
    return out


def spy_ladder_rows(base: dict, sp: dict, lad: pd.DataFrame, fut: pd.DatetimeIndex, end_mkt: pd.Timestamp,
                    S0: float) -> list:
    """Rows of Polymarket's SPY December-low ladder (regular-hours 1-min lows through end_mkt): the model is B1 with
    Brownian-bridge lows; `other` is K1 with its own simulated session lows (K1_lows_challenger, A10 PS-4); when the
    Q gate is clean, flag q_options_touch=<p> gives SPY's options' odds of the same touch from the Q engine's session
    lows (A10 SB-1; never a reflection proxy). Rungs below 0.75 S0 are skipped."""
    rows = []
    nd = int((fut <= end_mkt).sum())
    o = sp["B1"]["open"][:, :nd]
    c = sp["B1"]["close"][:, :nd]
    var = sp["B1"]["sd"] ** 2
    q_ok = "Q" in sp and not sp["Q"].get("gate") and "low" in sp["Q"]
    for r in lad.itertuples():
        if not np.isfinite(r.K) or r.K < 0.75 * S0:
            continue
        pt = bridge_touch_down(o, c, r.K, var)
        p_touch = float(1 - np.prod(1 - pt, axis=1).mean())
        p_k1 = float((sp["K1"]["low"][:, :nd] <= r.K).any(1).mean())
        qf_ = [f"q_options_touch={float((sp['Q']['low'][:, :nd] <= r.K).any(1).mean()):.3f}"] if q_ok else []
        rows.append(_row(base, "spy", f"touch_le_{r.K:.0f}_by_{end_mkt:%Y-%m-%d}", nd, p_touch, market=r.p,
                         other=p_k1, other_name="K1_lows_challenger",
                         engine="B1_bridge", method="polymarket_1456698", S0=S0, end=end_mkt,
                         flags=";".join(x for x in (r.flag, "spy_close_from_intraday" if "close_from_intraday"
                                        in sp["flags"] else "", *qf_) if isinstance(x, str) and x),
                         detail=f"regular-hours low; yes bid/ask {r.bid}/{r.ask}"))
    return rows


def bridge_touch_down(o: np.ndarray, c: np.ndarray, K: float, var: float) -> np.ndarray:
    """P(intraday low <= K) per path and session for a Brownian bridge in log price from open to close."""
    lo, lc = np.log(o / K), np.log(c / K)
    p = np.exp(-2.0 * np.maximum(lo, 0) * np.maximum(lc, 0) / max(var, 1e-12))
    return np.where((lo <= 0) | (lc <= 0), 1.0, p)


def cv_prob(f: np.ndarray, y: np.ndarray | None) -> float:
    from .live import cv_mean
    return float(np.clip(cv_mean(f.astype(float), y), 0.0, 1.0))


# =================================================================== assembly

def _row(base: dict, key: str, event: str, h, model, market=np.nan, other=np.nan, other_name="", engine="",
         method="none", flags="", detail="", S0=np.nan, end=None, unit="prob", owner=np.nan) -> dict:
    model = float(model) if model is not None and np.isfinite(model) else np.nan
    market = float(market) if market is not None and np.isfinite(market) else np.nan
    return dict(base, section="pressure", key=key, event=event, horizon_sessions=h, S0=S0,
                exit_day=f"{end:%Y-%m-%d}" if isinstance(end, pd.Timestamp) else (end or ""),
                model=model, market=market, gap=model - market if np.isfinite(market) else np.nan,
                owner=owner, other=other, other_name=other_name, unit=unit, model_engine=engine,
                market_method=method, flags=flags, detail=detail)


def r2_inputs(y2: pd.Series, sig2: float, lag2: int, man: dict) -> dict | None:
    """A11 (T4 R2): inputs of the rw63 standardized-path bootstrap for the 2y touch rows: every session from 1990-04
    whose 22-session path ends on or before FIT_END (FRED DGS2 spliced with the Treasury par CSV), scaled by the
    run's own 63-session RMS sig2 from its own anchor y2[-1] and lag. None (and a manifest flag) on failure."""
    try:
        d2l = (pdx.par_series("2 Yr", start="1990-01-01").dropna().diff() * 100).dropna()
        return {"pool": presstail.rate_path_pool(d2l[d2l.index <= FIT_END], FIT_END), "y0": float(y2.iloc[-1]),
                "sigma_bp": float(sig2), "lag": int(lag2)}
    except Exception as ex:
        man["flags"].append(f"r2_error:{type(ex).__name__}:{str(ex)[:80]}")
        return None


def selloff_inputs(vix_hist: pd.Series, vix_t0, t0: pd.Timestamp, man: dict) -> dict | None:
    """A11 (T4): the VIX selloff state at t0 for the selloff_state flags of the spy and c9 rows (a pm run counts its
    live VIX; the official closes Yahoo-filled as the VIX/VIX3M part reads them), on NYSE sessions only, as section
    10's series (scoreedge.vix_closes) is: the Cboe file's non-session dates (e.g. 2026-11-26) never enter the prior-50
    mean (A11 fixes after verification, V-CODE-3). S2's SPY path pool is not built: S2 is not logged (A11, D-T4).
    None (and a manifest flag) on failure."""
    try:
        from . import livedata
        if vix_hist is None or len(vix_hist) == 0:
            raise ValueError("no VIX history")
        v = pd.Series(vix_hist, dtype=float).dropna()
        v.index = pd.DatetimeIndex(v.index).normalize()
        v = v[np.asarray(livedata._livecal().is_session(v.index), bool)]
        st = presstail.selloff_state(v, v.index.union(pd.DatetimeIndex([t0])), t0, vix_t0)
        man["selloff_state"] = st
        return {"state": st}
    except Exception as ex:
        man["flags"].append(f"selloff_state_error:{type(ex).__name__}:{str(ex)[:80]}")
        return None


def tail_challengers(rows: list, rates: dict | None, spy: dict | None, man: dict) -> list:
    """A11 (T4): presstail.apply_challengers on copies of the row dicts; the copies replace the rows only when it
    succeeds, so a failure leaves every row as A10 wrote it and a manifest flag (a challenger never blocks the run)."""
    new = [dict(r) for r in rows]
    try:
        man["tail_challengers"] = presstail.apply_challengers(new, rates, spy)
    except Exception as ex:
        man["flags"].append(f"tail_challengers_error:{type(ex).__name__}:{str(ex)[:80]}")
        return rows
    return new


def anchor_window(anchor: pd.Timestamp, t0: pd.Timestamp, H: int) -> tuple[pd.DatetimeIndex, int]:
    """Sessions simulated from an anchor (last observed value) and the index of the first session of the
    forecast window (the session after the run's origin t0)."""
    fut = sessions_after(anchor, H + 10)
    lag = int((fut <= t0).sum())          # sessions between the anchor and the origin (not yet published)
    return fut[:lag + H], lag


def compute(t0: pd.Timestamp, run: str, run_id: str, now: pd.Timestamp, n_paths: int = N_PATHS,
            replay: str | None = None, skip_spy: bool = False, tag: str = "") -> tuple[pd.DataFrame, dict]:
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([SEED, int(t0.strftime("%Y%m%d")), 1 if run == "am" else 2])
    man = {"engine": ENGINE, "fit_end": f"{FIT_END:%Y-%m-%d}", "lines": LINES, "flags": [], "inputs": {}}
    base = {"run": run_id, "origin": f"{t0:%Y-%m-%d}", "asof_ny": f"{now:%Y-%m-%d %H:%M}",
            "model_version": f"{ENGINE}|rates,oas=rw63fhs|vixratio=ar1garch_fhs(other=kernel)|spy:P=K1(other=B1),Q=rnfhs|"
                             f"spy_ladder:P=B1_bridge(other=K1_lows)|ust2y_touch_ge:other=rw63_pathboot(R2)|credit=judgment+copula|"
                             f"market=A6(mid,spread<=0.10,"
                             f"pm_liq>=500,no_last,no_interp,one_venue)"}
    rows = []
    Hm = max(HS)
    end_mkt = MARKET_END
    mk = pdx.snapshot_markets(MARKETS, run_id) if t0 < end_mkt else {}
    man["markets_ok"] = {k: not (isinstance(v, dict) and "error" in v) for k, v in mk.items()}

    # ---------------- 2-year (official par)
    y2 = pdx.par_series("2 Yr", start="2005-01-01").dropna()
    y2 = y2[y2.index <= t0]
    a2 = y2.index[-1]
    d2 = (y2.diff() * 100).dropna()
    pool2 = rw_pool(d2, "2016-01-01", FIT_END)
    sig2 = float(np.sqrt(np.mean(d2.to_numpy()[-63:] ** 2)))
    rr2 = rms_ratio_text(d2)          # A10 (PS-3): the 63-session RMS against the 252-session RMS, in every 2y row
    n_mk = sessions_to(a2, end_mkt) if t0 < end_mkt else 0
    win2, lag2 = anchor_window(a2, t0, max(Hm, n_mk))
    P2 = y2.iloc[-1] + rw_paths(sig2, pool2, len(win2), n_paths, rng) / 100.0
    man["inputs"]["ust2y"] = {"anchor": f"{a2:%Y-%m-%d}", "value": float(y2.iloc[-1]), "sigma_bp": sig2, "lag": lag2}
    fl2 = "" if lag2 == 0 else f"anchor_lag:{lag2}"
    hist = y2.to_numpy()
    for h in HS:
        sl = slice(0, lag2 + h)
        hit = (P2[:, sl] >= LINES["ust2y"] - 1e-9)
        # C4: y_t - y_{t-63} >= 0.50 at any close t in the window (bases from history where t-63 <= anchor)
        L = lag2 + h
        bases = np.array([hist[len(hist) - 1 - 63 + k] if k <= 63 else np.nan for k in range(1, L + 1)])
        sim_b = np.where(np.isfinite(bases)[None, :], bases[None, :], np.nan)
        need = ~np.isfinite(bases)
        if need.any():
            j = np.flatnonzero(need)
            sim_b[:, j] = P2[:, j - 63]
        c4 = (P2[:, :L] - sim_b >= LINES["c4_bp"] - 1e-9)
        end = win2[L - 1]
        rows.append(_row(base, "ust2y_par", f"touch_ge_{LINES['ust2y']:.2f}", h, hit[:, lag2:].any(1).mean(), engine="rw63fhs",
                         S0=float(y2.iloc[-1]), end=end, flags=fl2,
                         detail=f"official par 2y {y2.iloc[-1]:.2f} on {a2:%Y-%m-%d}; sigma {sig2:.2f}bp/session; {rr2}"))
        rows.append(_row(base, "ust2y_par", "c4_on", h, c4[:, lag2:].any(1).mean(), engine="rw63fhs", S0=float(y2.iloc[-1]),
                         end=end, flags=fl2, detail="C4 = 2y up >= 50bp over 63 sessions; next lines " +
                         ",".join(f"{b + 0.5:.2f}" for b in bases[lag2:lag2 + 5] if np.isfinite(b)) + f"; {rr2}"))
        man["inputs"].setdefault("c4_on_paths", {})[h] = c4[:, lag2:].any(1)
    if n_mk:
        lad = poly_ladder(mk.get("pm_2y_high", []), "up")
        kl = kalshi_ladder(mk.get("ks_2y_high", []))
        Lm = n_mk
        mx = P2[:, :Lm].max(1)
        for r in lad.itertuples():
            rows.append(_row(base, "ust2y_par", f"touch_ge_{r.K:.2f}_by_{end_mkt:%Y-%m-%d}", Lm - lag2, (mx >= r.K - 1e-9).mean(),
                             market=r.p, engine="rw63fhs", method="polymarket_1116514", S0=float(y2.iloc[-1]), end=end_mkt,
                             flags=";".join(x for x in (fl2, r.flag) if x), detail=f"yes bid/ask {r.bid}/{r.ask}; {rr2}"))
        for r in kl.itertuples():
            rows.append(_row(base, "ust2y_par", f"touch_ge_{r.K:.2f}_by_{end_mkt:%Y-%m-%d}", Lm - lag2, (mx >= r.K - 1e-9).mean(),
                             market=r.p, engine="rw63fhs", method="kalshi_KX2YRDIRHM", S0=float(y2.iloc[-1]), end=end_mkt,
                             flags=";".join(x for x in (fl2, r.flag) if x), detail=f"yes bid/ask {r.bid}/{r.ask}; {rr2}"))
        # LINES["ust2y"] between two rungs: A10 interpolates only rungs that have a market value, and the result is
        # not a quote, so the market cell stays blank and the value is kept in the flags (pm_interp=...)
        lq = lad[np.isfinite(lad.p.astype(float))] if len(lad) else lad
        if len(lq) >= 2:
            lo = lq[lq.K <= LINES["ust2y"]].tail(1)
            hi = lq[lq.K >= LINES["ust2y"]].head(1)
            if len(lo) and len(hi) and float(hi.K.iloc[0]) > float(lo.K.iloc[0]):
                pm = logit_interp(float(lo.p.iloc[0]), float(hi.p.iloc[0]), float(lo.K.iloc[0]), float(hi.K.iloc[0]), LINES["ust2y"])
                rows.append(_row(base, "ust2y_par", f"touch_ge_{LINES['ust2y']:.2f}_by_{end_mkt:%Y-%m-%d}", Lm - lag2,
                                 (mx >= LINES["ust2y"] - 1e-9).mean(), market=np.nan, engine="rw63fhs",
                                 method="polymarket_logit_interp", S0=float(y2.iloc[-1]), end=end_mkt,
                                 flags=";".join(x for x in (fl2, "pm_blank:interpolated", f"pm_interp={pm:.4g}") if x),
                                 detail=f"interpolated between {float(lo.K.iloc[0]):.2f} and {float(hi.K.iloc[0]):.2f}; {rr2}"))
    tail_rates = r2_inputs(y2, sig2, lag2, man)       # A11 (T4): R2 challenger pool through FIT_END

    # ---------------- 30-year (^TYX line and rolling rule; par rows for the markets)
    y = pdx.yahoo()
    tyx = pdx.ywide(y, "close")["^TYX"].dropna()
    tyx = tyx[tyx.index <= t0]
    if run == "pm":
        try:
            from . import livedata
            ib = livedata.intraday_bar(["^TYX"])
            if len(ib) and pd.Timestamp(ib["date"].iloc[0]) == t0:
                tyx.loc[t0] = float(ib["close"].iloc[0])
                man["flags"].append("tyx_intraday_anchor")
        except Exception:
            pass
    at = tyx.index[-1]
    dt = (tyx.diff() * 100).dropna()
    poolt = rw_pool(dt, "2016-01-01", FIT_END)
    sigt = float(np.sqrt(np.mean(dt.to_numpy()[-63:] ** 2)))
    rrt = rms_ratio_text(dt)
    wint, lagt = anchor_window(at, t0, Hm)
    PT = tyx.iloc[-1] + rw_paths(sigt, poolt, len(wint), n_paths, rng) / 100.0
    th = tyx.to_numpy()
    flt = "" if lagt == 0 else f"anchor_lag:{lagt}"
    for h in HS:
        L = lagt + h
        hit = (PT[:, lagt:L] > LINES["ust30y_tyx"]).any(1)
        allp = np.concatenate([np.repeat(th[-LINES["shock30_win"]:][None, :], n_paths, 0), PT[:, :L]], axis=1)
        W = LINES["shock30_win"]
        prior_hi = np.stack([allp[:, k:k + W].max(1) for k in range(L)], axis=1)
        shock = (PT[:, :L] >= LINES["shock30_floor"]) & (PT[:, :L] > prior_hi)
        rows.append(_row(base, "ust30y_tyx", f"close_gt_{LINES['ust30y_tyx']:.3f}", h, hit.mean(), engine="rw63fhs",
                         S0=float(tyx.iloc[-1]), end=wint[L - 1], flags=flt,
                         detail=f"^TYX {tyx.iloc[-1]:.3f} on {at:%Y-%m-%d}; sigma {sigt:.2f}bp/session; {rrt}"))
        rows.append(_row(base, "ust30y_tyx", "shock_rule", h, shock[:, lagt:].any(1).mean(), engine="rw63fhs",
                         S0=float(tyx.iloc[-1]), end=wint[L - 1], flags=flt,
                         detail=f"close >= 5.00 and above the prior 20-session closing high (now {th[-W:].max():.3f}); {rrt}"))
    if n_mk:
        y30 = pdx.par_series("30 Yr", start="2005-01-01").dropna()
        y30 = y30[y30.index <= t0]
        a30 = y30.index[-1]
        d30 = (y30.diff() * 100).dropna()
        sig30 = float(np.sqrt(np.mean(d30.to_numpy()[-63:] ** 2)))
        rr30 = rms_ratio_text(d30)
        n30 = sessions_to(a30, end_mkt)
        P30 = y30.iloc[-1] + rw_paths(sig30, rw_pool(d30, "2016-01-01", FIT_END), n30, n_paths, rng) / 100.0
        mx30 = P30.max(1)
        lag30 = int((sessions_after(a30, 5) <= t0).sum())
        for src, lad in (("kalshi_KX30YRDIRHM", kalshi_ladder(mk.get("ks_30y_high", []))),
                         ("polymarket_956929", poly_ladder(mk.get("pm_30y_high", []), "up"))):
            for r in lad.itertuples():
                if r.K > y30.iloc[-1] + 0.60:
                    continue
                rows.append(_row(base, "ust30y_par", f"touch_ge_{r.K:.2f}_by_{end_mkt:%Y-%m-%d}", n30 - lag30,
                                 (mx30 >= r.K - 1e-9).mean(), market=r.p, engine="rw63fhs", method=src,
                                 S0=float(y30.iloc[-1]), end=end_mkt, flags=";".join(x for x in (f"anchor_lag:{lag30}" if lag30 else "", r.flag) if x),
                                 detail=f"official par 30y {y30.iloc[-1]:.2f} on {a30:%Y-%m-%d}; yes bid/ask {r.bid}/{r.ask}; {rr30}"))

    # ---------------- VIX / VIX3M
    v, v3 = pdx.cboe("VIX"), pdx.cboe("VIX3M")
    C = pdx.ywide(y, "close")
    for s_, yk in ((v, "^VIX"), (v3, "^VIX3M")):
        ys = C[yk].dropna()
        miss = ys.index[(ys.index > s_.index[-1]) & (ys.index <= t0)]
        for dday in miss:
            s_.loc[dday] = float(ys.loc[dday])
    x = np.log(v / v3).dropna()
    x = x[x.index <= t0]
    vix_hist, vix_t0 = v[v.index <= t0].copy(), None     # A11 (T4): the selloff state's VIX (official, Yahoo-filled)
    if run == "pm":
        try:
            from . import livedata
            ib = livedata.intraday_bar(["^VIX", "^VIX3M"]).set_index("ticker")
            if {"^VIX", "^VIX3M"} <= set(ib.index) and pd.Timestamp(ib.loc["^VIX", "date"]) == t0:
                x.loc[t0] = math.log(ib.loc["^VIX", "close"] / ib.loc["^VIX3M", "close"])
                vix_t0 = float(ib.loc["^VIX", "close"])
                man["flags"].append("vix_intraday_anchor")
        except Exception:
            pass
    vm = vix_fit(x)
    x0, s2v = vix_state(vm, x)
    av = x.index[-1]
    winv, lagv = anchor_window(av, t0, Hm)
    PV = vix_paths(vm, x0, s2v, len(winv), n_paths, rng)
    man["inputs"]["vix_ratio"] = {"anchor": f"{av:%Y-%m-%d}", "ratio": float(math.exp(x.iloc[-1])),
                                  "model": {k: v_ for k, v_ in vm.items() if k != "pool"}}
    kern = vix_kernel(x, float(x.iloc[-1]), HS, LINES["vix_ratio"])
    for h in HS:
        L = lagv + h
        rows.append(_row(base, "vix_vix3m", f"close_ge_{LINES['vix_ratio']:.2f}", h,
                         (PV[:, lagv:L] >= LINES["vix_ratio"]).any(1).mean(), other=kern[h], other_name="kernel_analog",
                         engine="ar1garch_fhs",
                         S0=float(math.exp(x.iloc[-1])), end=winv[L - 1], flags="" if lagv == 0 else f"anchor_lag:{lagv}",
                         detail=f"VIX/VIX3M {math.exp(x.iloc[-1]):.4f} on {av:%Y-%m-%d}; no traded market for this ratio"))

    # ---------------- HY OAS (> 4.61 with BB and BBB wider than 21 sessions earlier)
    hy, bb, bbb = pdx.fred("BAMLH0A0HYM2"), pdx.fred("BAMLH0A1HYBB"), pdx.fred("BAMLC0A4CBBB")
    hy = hy[hy.index <= t0]
    ah = hy.index[-1]
    dh = np.log(hy).diff().dropna()
    poolh = rw_pool(dh, "2024-01-01", FIT_END)
    sigh = float(np.sqrt(np.mean(dh.to_numpy()[-63:] ** 2)))
    winh, lagh = anchor_window(ah, t0, Hm)
    # nowcast of the unpublished sessions from HYG and IEF returns (fit through FIT_END)
    A = pdx.ywide(y, "adj_close")
    rx = pd.DataFrame({"dl": dh, "hyg": np.log(A["HYG"]).diff(), "ief": np.log(A["IEF"]).diff()}).dropna()
    fitx = rx[rx.index <= FIT_END]
    X = np.c_[fitx["hyg"], fitx["ief"]]
    bcoef, *_ = np.linalg.lstsq(X, fitx["dl"].to_numpy(), rcond=None)
    sd_e = float(np.std(fitx["dl"].to_numpy() - X @ bcoef))
    inc = sigh * poolh[rng.integers(0, len(poolh), (n_paths, len(winh)))]
    nowcast_days = []
    for i_d, dday in enumerate(winh[:lagh]):
        if dday in A.index and dday != A.index[0] and np.isfinite(A.loc[dday, ["HYG", "IEF"]].to_numpy(float)).all():
            prv = A.index[A.index.get_loc(dday) - 1]
            r_ = np.array([math.log(A.loc[dday, "HYG"] / A.loc[prv, "HYG"]), math.log(A.loc[dday, "IEF"] / A.loc[prv, "IEF"])])
            inc[:, i_d] = float(r_ @ bcoef) + sd_e * rng.standard_normal(n_paths)
            nowcast_days.append(f"{dday:%Y-%m-%d}")
    PH = hy.iloc[-1] * np.exp(np.cumsum(inc, axis=1))
    # BB and BBB widening given HY above the line (episode share, 2023-12 to FIT_END)
    J = pd.DataFrame({"hy": hy, "bb": bb, "bbb": bbb}).dropna()
    J = J[J.index <= FIT_END]
    big = J[(np.log(J["hy"] / J["hy"].shift(21)) >= 0.15)]
    wid = ((J["bb"] - J["bb"].shift(21)) > 0) & ((J["bbb"] - J["bbb"].shift(21)) > 0)
    f_bb = float(((wid.reindex(big.index).sum()) + 0.5) / (len(big) + 1.0)) if len(big) else np.nan
    man["inputs"]["hy_oas"] = {"anchor": f"{ah:%Y-%m-%d}", "value": float(hy.iloc[-1]), "sigma_log": sigh,
                               "nowcast_days": nowcast_days, "nowcast_beta": bcoef.tolist(), "nowcast_sd": sd_e,
                               "bb_bbb_factor": f_bb, "bb_bbb_n": int(len(big))}
    p_ev5 = {}
    for h in HS:
        L = lagh + h
        p = float((PH[:, lagh:L] > LINES["hy_oas"]).any(1).mean())
        p_ev5[h] = p * (f_bb if np.isfinite(f_bb) else 1.0)
        rows.append(_row(base, "hy_oas", f"gt_{LINES['hy_oas']:.2f}", h, p, engine="rw63fhs_log", S0=float(hy.iloc[-1]),
                         end=winh[L - 1], flags=";".join(x for x in ("short_history_2023-12", f"anchor_lag:{lagh}" if lagh else "") if x),
                         detail=f"ICE BofA HY OAS {hy.iloc[-1]:.2f} on {ah:%Y-%m-%d}; nowcast {','.join(nowcast_days) or 'none'}"))
        rows.append(_row(base, "credit", "ev5_hy_oas_with_bb_bbb", h, p_ev5[h], engine="rw63fhs_log x bb_bbb_share",
                         S0=float(hy.iloc[-1]), end=winh[L - 1], flags="short_history_2023-12",
                         detail=f"BB and BBB both wider than 21 sessions earlier on {f_bb:.2f} of days with HY up >= 16% over 21 sessions"))

    # ---------------- credit events (judgmental) and the second break
    # A10 (R4): these rows carry their window end (the h-th session after t0, PRESSURE.md section 1) like every other
    # row; it was blank, so the scorer could not resolve them
    win_c = sessions_after(t0, max(HS))
    for k_, cfg in CREDIT_JUDGMENT.items():
        for h in HS:
            rows.append(_row(base, "credit", k_, h, cfg["p"][h], engine="judgment", flags="judgmental",
                             detail=f"{cfg['label']}: {cfg['why']}", end=win_c[h - 1]))
    for h in HS:
        ps = [CREDIT_JUDGMENT[k]["p"][h] for k in CREDIT_JUDGMENT] + [p_ev5[h]]
        ind = 1 - np.prod([1 - p for p in ps])
        rows.append(_row(base, "credit", "second_break", h, union_copula(ps), other=ind, other_name="independence_upper_bound",
                         engine=f"copula(rho={COPULA_RHO})", flags="judgmental_inputs", end=win_c[h - 1],
                         detail="1 of 5 events counted (Nscale/Anthropic pause, 12-09); needs one of events 1, 2, 4, 5 "
                                "(a second instance of event 3 is not counted as a second event)"))
    if n_mk:
        lad = mk.get("pm_orcl_junk", [])
        pm_or = np.nan
        fl = "pm_blank:no_quote"
        book = ""
        for m in lad if isinstance(lad, list) else []:
            if "December" in str(m.get("group")) and not m.get("closed"):
                pm_or, fl = pdx.market_mid(m.get("bid", np.nan), m.get("ask", np.nan), m.get("last", np.nan),
                                           liquidity=m.get("liquidity"), min_liq=pdx.PM_MIN_LIQ)
                fl = ";".join(x for x in (fl, liq_flag("polymarket", m.get("liquidity"))) if x)
                book = f"; yes bid/ask {m.get('bid')}/{m.get('ask')}"    # A10: the book stays in the row
        rows.append(_row(base, "credit", f"oracle_one_junk_by_{end_mkt:%Y-%m-%d}", n_mk, ORACLE_ONE_JUNK["p_dec31"],
                         market=pm_or, engine="judgment", method="polymarket_1219847", flags=";".join(x for x in ("judgmental", fl) if x),
                         detail=ORACLE_ONE_JUNK["why"] + book, end=end_mkt))

    # ---------------- C9 (SPY) and the SPY touch ladder
    sp = None
    if not skip_spy:
        fut = sessions_after(t0, Hm + 30)
        try:
            sp = spy_block(t0, run, run_id, fut, min(n_paths, 100_000), Hm, replay, tag)
        except Exception as ex:
            # a SPY failure (e.g. no origin bar) drops only the SPY and C9 rows (Amendment A9)
            man["flags"].append(f"spy_error:{type(ex).__name__}:{str(ex)[:100]}")
            man["spy"] = {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    if sp is not None:
        man["spy"] = {k: v_ for k, v_ in sp.items() if k not in ("B1", "K1", "Q")}
        if "Q" in sp:
            man["spy"]["Q"] = {k: v_ for k, v_ in sp["Q"].items() if k not in ("close", "low", "cv")}
        S0 = sp["S0"]
        spy_c = pdx.ywide(y, "close")["SPY"].dropna()
        spy_c = spy_c[spy_c.index < t0]
        hist252 = pd.concat([spy_c, pd.Series({t0: S0})]).iloc[-LINES["c9_win"]:]
        Lc9 = round(LINES["c9_frac"] * float(hist252.max()), 2)
        dist = 1 - Lc9 / S0
        # gauge factor from the replica (history through FIT_END)
        try:
            G = gauge_replica(y, spx_panel())
            g_now = float(G["FG"].dropna().iloc[-1])
            gdate = G["FG"].dropna().index[-1]
        except Exception as ex:
            G, g_now, gdate = None, np.nan, None
            man["flags"].append(f"gauge_error:{type(ex).__name__}:{str(ex)[:80]}")
        c4p = man["inputs"].get("c4_on_paths", {})
        for h in HS:
            hitP = (sp["B1"]["close"][:, :h] <= Lc9).any(1)
            hitK = (sp["K1"]["close"][:, :h] <= Lc9).any(1)
            qok = "Q" in sp and not sp["Q"]["gate"]
            pQ = cv_prob((sp["Q"]["close"][:, :h] <= Lc9).any(1), sp["Q"]["cv"]) if "Q" in sp else np.nan
            if not qok:
                pQ_show = np.nan
            else:
                pQ_show = pQ
            qerr = next((f.split(":", 2)[-1] for f in sp["flags"] if f.startswith("spy_q_error:")), "unknown")
            qfl = "" if qok else ("q_suppressed:" + ",".join(sp["Q"]["gate"]) if "Q" in sp
                                  else "q_error:" + qerr.replace(";", ",")[:60])
            if "Q" in sp and sp["Q"].get("lv_at_bound"):
                qfl = ";".join(x for x in (qfl, "q_lv_at_bound") if x)
            if "close_from_intraday" in sp["flags"]:
                qfl = ";".join(x for x in (qfl, "spy_close_from_intraday") if x)
            rows.append(_row(base, "spy", f"close_le_{Lc9:.2f}", h, hitK.mean(), market=pQ_show, other=hitP.mean(),
                             other_name="B1_challenger", engine="K1", method="rnfhs" if np.isfinite(pQ_show) else "none",
                             S0=S0, end=fut[h - 1], flags=qfl,
                             detail=f"C9 line = 0.90 x {hist252.max():.2f}; distance {dist:+.4f}; " + (
                                 (f"SPY ex-dividend {SPY_DIV['ex']:%m-%d} applied to P" + (" and Q" if "Q" in sp else " (no Q paths)"))
                                 if "div_applied" in sp else "no SPY ex-dividend date inside the window")))
            gf = c9_gauge_factor(G["FG"], spy_c, g_now, dist, h) if G is not None and np.isfinite(g_now) else {"factor": np.nan}
            p_c4 = float(c4p[h].mean()) if h in c4p else 0.0
            fac = (gf["factor"] if np.isfinite(gf.get("factor", np.nan)) else 1.0) * (1 - p_c4)
            rows.append(_row(base, "c9", "fires", h, hitK.mean() * fac,
                             market=pQ_show * fac if np.isfinite(pQ_show) else np.nan, other=hitP.mean() * fac,
                             other_name="B1_challenger", engine="K1 x gauge_factor x (1-P(C4))",
                             method="rnfhs_spy x model_factors" if np.isfinite(pQ_show) else "none", S0=S0, end=fut[h - 1],
                             flags=";".join(x for x in (qfl, "c4_independent_of_spy", "" if G is not None else "no_gauge") if x),
                             detail=(f"gauge replica {g_now:.1f} ({gdate:%Y-%m-%d}); P(gauge<20 at a close <= line | close <= line) "
                                     f"{gf.get('factor', np.nan):.3f} from {gf.get('episodes', 0)} episodes ({gf.get('episode_misses', 0)} misses); "
                                     f"P(C4 on within h) {p_c4:.3f}") if G is not None else "gauge unavailable: factor 1"))
        # Polymarket SPY touch ladder (regular-hours 1-min lows, through 12-31): B1 with bridge lows; K1's own lows
        # in `other`; SPY's options in the flags (A10)
        if n_mk and isinstance(mk.get("pm_spy_dec"), list):
            rows += spy_ladder_rows(base, sp, poly_ladder(mk["pm_spy_dec"], "down"), fut, end_mkt, S0)
    rows = dedup_venues(rows)     # A10: one market per event (an event quoted on both venues keeps one row)
    # A11 (T4): R2 and the selloff_state flags on the rows as written; no model, market or A10 `other` value changes
    tail_spy = selloff_inputs(vix_hist, vix_t0, t0, man) if sp is not None else None
    rows = tail_challengers(rows, tail_rates, tail_spy, man)
    df = pd.DataFrame(rows)
    for k in ("c4_on_paths",):
        man["inputs"].pop(k, None)
    return df, man


def write(df: pd.DataFrame, man: dict, run_id: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    fn = RUNS / f"{run_id}.pressure.csv"
    df.to_csv(fn, index=False, float_format="%.6g")
    man = dict(man, n_rows=int(len(df)), csv_sha256=hashlib.sha256(fn.read_bytes()).hexdigest())
    json.dump(man, open(RUNS / f"{run_id}.pressure.manifest.json", "w"), indent=1, default=str)
    return fn


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["am", "pm"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--paths", type=int, default=N_PATHS)
    ap.add_argument("--replay", default=None)
    ap.add_argument("--skip-spy", action="store_true")
    ap.add_argument("--init-spx", action="store_true")
    a = ap.parse_args(argv)
    if a.init_spx:
        init_spx()
        return
    from .live import run_origin
    now = ny_now()
    t0 = run_origin(a.run, now)
    run_id = f"{t0:%Y-%m-%d}_{a.run}" + (f"_{a.tag}" if a.tag else "")
    t = time.time()
    df, man = compute(t0, a.run, run_id, now, a.paths, a.replay, a.skip_spy, a.tag)
    man["seconds"] = round(time.time() - t, 1)
    fn = write(df, man, run_id)
    print(f"wrote {fn} ({len(df)} rows, {man['seconds']}s)")
    return fn


if __name__ == "__main__":
    main()
