"""Ask 3: outcome ranges for scheduled events inside a hold (earnings reports, company updates, regulatory dates).

For every earnings report or dated company event of the AI universe (livedata.universe()) plus TGTX inside
[origin, origin + 45 NYSE sessions] this module writes, as tidy rows next to the market's numbers:

1. Move distribution over W = [close of the base session, close of the first listed option expiry on/after the
   reaction session]: model (P) quantiles q05..q95 of the simple return, E|R| and the event-day E|r|, from the
   name's standardized historical earnings reactions shrunk toward the universe pool (empirical Bayes) plus a
   bootstrap of the name's standardized non-event returns, next to the risk-neutral (Q) quantiles and E|R| from an
   SVI fit of that expiry's smile (published only inside the quoted strikes and only for a valid density), and
   the ATM straddle mid / spot.
2. P(EPS beats consensus) and P(revenue beats consensus): beta-binomial base rates (posterior means), next to
   Kalshi / Polymarket prices where a contract has a usable two-sided quote; P(beat the whisper) where a whisper
   number exists.
3. The owner's thresholds: Micron's FQ2-27 revenue and gross-margin guide (Dec 17 2026; the Dec-18 buy rule and the
   kill test are separate rows) and TG Therapeutics' Q4-2026 U.S. BRIUMVI net revenue vs $265M (January preliminary
   announcement; the January trigger also needs a positive subcutaneous phase-3 readout), from explicit predictive
   distributions built on the companies' own guide histories, widened to their real-time (expanding-window)
   coverage.
4. Dated FDA / regulatory items for TGTX (none dated in the window as of 2026-12-11; the undated subQ topline is
   given a timing probability under a stated assumption).

Method, formulas, sources and validation: research/edge/EVENTS.md. Every fitted parameter uses data on or before
data.FIT_END (2026-11-27); current consensus, prices and chains are live conditioning inputs only.

CLI:  python -m research.edge.events --origin YYYY-MM-DD --run am|pm --out PATH [--chains RUN_ID] [--refresh] [--budget-s N]
      python -m research.edge.events --validate        (writes research/edge/results/events_validation.json)
--origin follows edgerun: the run's origin t0 (am: the last session whose close has happened; pm: today). For an am
run the session it runs on is also accepted while that session's close has not happened yet (e.g. --origin
2026-12-11 --run am the night before): the base session is then the session before it. The bars must reach the
base session (live.py's origin file, else the newest daily file); names whose last close is older are flagged
stale_bars and their move rows carry no model; a pm run without live.py's intraday-filled origin file, or a run
with more than 20% of the event names stale, stops.
Rows: every row meant to be scored names its resolution ('resolves: ...' in the note) and has exit_day = its resolution
date; rows that are not forecasts to score carry no_score (no_score_reason=...); probabilities of undecided events are
published in [0.02, 0.98] (p_clipped_raw=...). Market numbers come only from a live, two-sided chain, and returns are
measured from the base close. Yahoo is called with a plain research user agent (never a browser one).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import optimize, stats
from scipy.special import betaln, ndtr, ndtri

from . import chains, data, live, livedata

ROOT = data.ROOT
RAW = ROOT / "data" / "raw" / "edge"
EV_DIR = RAW / "events"
RESULTS = Path(__file__).resolve().parent / "results"
NY = livedata.NY
ENGINE = "edge-events-1.6"
MODEL_VERSION = ("events-1.6|move=mix(k0=60,z=r/sdi252^g1(sdi63/sdi252)^g2,idio=SPY+SMH)+boot(gjr,comp)|"
                 "other=C1(z=r/sd252^g1(sd63/sd252)^g2)|Q=SVI(lee1.9,bfly-pen,in-quotes,live-2sided,close-basis)|"
                 "beat=BB-EB(rh-centred)|mu=t(lnG/C)+gm-reg+2part,realtime-widened|tgtx=2part")
WINDOW = 45                     # sessions after the origin that define "inside a hold"
FIT_END = data.FIT_END          # 2026-11-27: last date of every estimation sample
SD_WIN, SD_MIN = 63, 40         # short-run window / minimum observations of the ex-event daily sd
SD_LONG, SD_LONG_MIN = 252, 150 # long-run window / minimum observations
GJR_FILE = Path(__file__).resolve().parent / "results" / "prod_gjr.json"
N_SIM = 20000
ERP = 0.05                      # equity premium used for the model's mean (annual)
SEED = 20261211
QS = (0.05, 0.25, 0.50, 0.75, 0.95)
K0_GRID = (5, 20, 60, 200, 1000)  # prior strengths (events) tried for the own/pool mixture weight w = n/(n + k0)
K0_LIVE = 60                    # selected by the walk-forward log score on 2024-25, confirmed on 2026 (EVENTS.md)
MOVE_MODEL = f"k{K0_LIVE}"
WINDOW_VARIANTS = ("norm", "comp", "unit")
WIN_H = (5, 20, 45)              # window check: origins this many sessions before the reaction
N_VAL = 2000                    # simulations per window in the check
VAL_RF = 0.045                  # T-bill rate used for the drift in the window check (2024-26 average, approx.)
WINDOW_VARIANT = "comp"         # how the window combines event day and non-event days (selected in validate())
NEAR = 25                       # sessions: fetch consensus / prediction markets for reports this close
WHISPER_NEAR = 5                # sessions: try Earnings Whispers this close to the report
YAHOO_SPACING = 0.5             # at most ~2 Yahoo calls per second
LEE_CAP = 1.9                   # cap on the SVI wing slopes b(1 +- rho) (Lee's bound is 2; at 2 mass escapes to S=0)
BFLY_PEN = 30.0                 # weight of the butterfly penalty max(0, -g(k)) in the SVI fit
RN_NEG_MAX = 0.005              # max negative risk-neutral mass inside the quoted strikes for a usable density
MKT_MAX_SPREAD = 0.10           # a prediction-market mid is used only when ask - bid <= this
POLY_MIN_LIQ = 500.0            # and, where Polymarket reports it, liquidity >= this ($)
VALIDATED_NW_MAX = 49           # longest window of the validation's window check (h <= 45 + days to the Friday)
STALE_ABORT_SHARE = 0.20        # stop the run when more than this share of the event names have stale bars
CACHE_MAX_AGE_H = 8.0           # a cached fetch older than this, or made for another base session, is fetched again
GUIDE_INFL_GRID = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)   # scale inflations tried for the guide models
GUIDE_COV_TARGET = 0.85         # smallest inflation whose real-time 90% coverage reaches this is used
TOPLINE_WINDOW = ("2026-12-15", "2027-03-31")   # uniform-timing assumption for TGTX's subQ phase-3 topline
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
GAMMA = "https://gamma-api.polymarket.com"
UA = {"User-Agent": "research-script contact@example.org", "Accept": "application/json"}  # honest, non-browser
YAHOO_PLAIN_UA = False          # False: yfinance's default session, as live.py, chains.py and snapshot.py use
                                # (see yahoo_session); True: a plain requests session with the research UA
YAHOO_STOP_AFTER = 3            # consecutive failed Yahoo chain fetches after which the run stops calling Yahoo
PM_CHAIN_CUTOFF = (15, 8)       # a pm run made before 15:50 stops fetching chains from Yahoo at 15:08 ET (or 60 s in)
P_CLIP = (0.02, 0.98)           # model probabilities of undecided events are published inside this range
NO_SCORE = "no_score"           # rows carrying this flag are not forecasts to score (reason in no_score_reason=...)
DATE_UNFIXED = ("date_estimated", "date_unconfirmed")   # report-date flags: exit_day is not a fixed resolution date
OTHER_NAME = "C1"               # A11: the move rows' challenger in `other` (A10's production reaction scale C1)
MIN_SIDE_QUOTES = 2             # a usable smile has at least this many OTM puts and calls within one ATM sd of F
MIN_BID_SHARE = 0.5             # share of near-money (|K/S - 1| <= 25%) OTM strikes with a bid; below: quotes blanked
SPOT_MAX_OFF = 0.03             # parity spot vs base close beyond which the market side is withheld (A9; live.Q_GATE)
STRADDLE_MAX_GAP = 0.025        # the straddle strike must be within max(2.5%, half the local strike spacing) of S0
NO_SCORE_WHY = {
    "no_model_value": "no model value (n/a, listing or stale bars)",
    "model_parameter": "a model parameter, not a forecast of an observable",
    "diagnostic": "a model diagnostic with no market counterpart; its reaction session is not fixed in advance",
    "report_date_not_confirmed": "the report date is estimated or unconfirmed, so exit_day is not the resolution date",
    "threshold_not_fixed": "no consensus value was fetched at this run, so the threshold is not fixed",
    "secondary_duplicate": "a second model of the same event as eps_beat_consensus (the primary row)",
    "undated_assumption": "the readout is undated: a timing assumption on an estimated prelim date, no named source",
    "decomposition": "a split of the window forecast into its event-day and non-event parts (A10), for reading only",
}
COLS =["origin", "asof_ny", "section", "key", "event", "horizon_sessions", "exit_day", "model", "market", "gap",
        "other", "other_name",
        "unit", "model_engine", "market_method", "model_version", "flags", "maps_to", "note"]

# ------------------------------------------------------------------ sourced inputs (facts_events.md, 2026-12-11)

# Micron: non-GAAP outlook midpoint and actual for 14 completed quarters (8-K Exhibit 99.1 press releases, SEC EDGAR
# CIK 723125; facts_events.md 1.6). (quarter, rev guide mid $B, rev half-range, rev actual, GM guide %, GM actual %,
# EPS guide mid, EPS half-range, EPS actual).
MU_HIST = [
    ("FQ3-23", 3.70, 0.20, 3.752, -21.0, -16.1, -1.58, 0.07, -1.43),
    ("FQ4-23", 3.90, 0.20, 4.010, -10.5, -9.1, -1.19, 0.07, -1.07),
    ("FQ1-24", 4.40, 0.20, 4.726, -4.0, 0.8, -1.07, 0.07, -0.95),
    ("FQ2-24", 5.30, 0.20, 5.824, 13.0, 20.0, -0.28, 0.07, 0.42),
    ("FQ3-24", 6.60, 0.20, 6.811, 26.5, 28.1, 0.45, 0.07, 0.62),
    ("FQ4-24", 7.60, 0.20, 7.750, 34.5, 36.5, 1.08, 0.08, 1.18),
    ("FQ1-25", 8.70, 0.20, 8.709, 39.5, 39.5, 1.74, 0.08, 1.79),
    ("FQ2-25", 7.90, 0.20, 8.053, 38.5, 37.9, 1.43, 0.10, 1.56),
    ("FQ3-25", 8.80, 0.20, 9.301, 36.5, 39.0, 1.57, 0.10, 1.91),
    ("FQ4-25", 10.7, 0.30, 11.315, 42.0, 45.7, 2.50, 0.15, 3.03),
    ("FQ1-26", 12.50, 0.30, 13.643, 51.5, 56.8, 3.75, 0.15, 4.78),
    ("FQ2-26", 18.70, 0.40, 23.860, 68.0, 74.9, 8.42, 0.20, 12.20),
    ("FQ3-26", 33.5, 0.75, 41.456, 81.0, 84.9, 19.15, 0.40, 25.11),
    ("FQ4-26", 50.0, 1.00, 54.229, 86.0, 87.0, 31.00, 1.00, 33.42),
]
# FQ1-27 outlook (8-K ex99.1 filed 2026-09-30): revenue $61.5B +/- $1.5B, non-GAAP GM ~86.25%, non-GAAP EPS
# $38.15 +/- $1.00 (GAAP $37.84).
MU_FQ1 = {"rev_mid": 61.5, "rev_half": 1.5, "gm_mid": 86.25, "eps_mid": 38.15, "eps_half": 1.00,
          "report": "2026-12-17", "timing": "pm",
          "src": "Micron FQ4-26 8-K ex99.1 2026-09-30 (sec.gov/Archives/edgar/data/723125/000072312526000018)"}
# Next-quarter revenue guide midpoint vs the consensus just before it (facts_events.md 1.6 / 1.4).
MU_GUIDE_VS_CONS = [
    ("2024-03-20", 6.60, 6.03, "LSEG via Reuters", ""),
    ("2024-06-26", 7.60, 7.60, "consensus not captured; Bloomberg 'fails to meet lofty expectations' -> set in line",
     "approx"),
    ("2024-12-18", 7.90, 8.985, "LSEG $8.98-8.99B (SiliconANGLE, Investing.com)", ""),
    ("2025-03-20", 8.80, 8.50, "LSEG via CNBC", ""),
    ("2025-06-25", 10.7, 9.88, "LSEG via Reuters", ""),
    ("2025-09-23", 12.50, 11.94, "LSEG via Reuters", ""),
    ("2025-12-17", 18.70, 14.20, "LSEG via Reuters", ""),
    ("2026-03-18", 33.5, 24.3, "LSEG via regardsofwallstreet tracker (Invezz $23.7B)", ""),
    ("2026-06-24", 50.0, 43.58, "LSEG via Bloomberg / Reuters", ""),
    ("2026-09-30", 61.5, 57.02, "LSEG via regardsofwallstreet tracker (InvestorsHub $56.77B)", ""),
]
MU_C1_FALLBACK = (61.92, "Yahoo FQ1-27 revenue consensus 2026-12-08 via regardsofwallstreet tracker")
MU_C2_FALLBACK = (67.27, "Yahoo FQ2-27 revenue consensus 2026-12-09 via regardsofwallstreet tracker")
MU_KILL_REV, MU_KILL_GM = 61.5, 86.25
# Consensus used only when Yahoo's earningsTrend cannot be fetched (facts_events.md 1.4, 3.2).
CONS_FALLBACK = {
    "MU": {"rev": {"0q": {"avg": 61.92e9}, "+1q": {"avg": 67.27e9}}, "eps": {"0q": {"avg": 38.26}},
           "src": "Yahoo 2026-12-08/09 via regardsofwallstreet tracker"},
    "ORCL": {"rev": {"0q": {"avg": 21.33e9}}, "eps": {"0q": {"avg": 1.89}},
             "src": "MarketBeat via defenseworld.net 2026-12-07 (UNVERIFIED)"},
}

# TG Therapeutics (facts_events.md 2.1, 2.2, 2.4; 8-K ex99.1 press releases, SEC EDGAR CIK 1001316).
TGTX = {"nine_month": 655.1, "fy_guide": (915.0, 920.0), "threshold": 265.0,
        "prelim_date": "2027-01-12", "prelim_timing": "pm",
        "src": "TGTX Q3-26 8-K ex99.1 2026-11-09 (FY26 BRIUMVI U.S. ~$915-920M; 9M $655.1M)"}
# Actual vs the company's own target midpoint: (period, actual $M, target mid $M, source/flag).
TGTX_BEATS = [
    ("Q4-24", 103.6, 96.1, "Nov-24 FY guide $300-305M -> implied Q4 $93.6-98.6M; Jan-25 prelim/10-K $103.6M", ""),
    ("Q4-25", 182.7, 173.6, "Nov-25 FY guide ~$585M -> implied Q4 ~$173.6M; 2026-02-26 PR $182.7M", ""),
    ("Q1-26", 194.8, 187.5, "Q1-26 target ~$185-190M (Jan-26, wording UNVERIFIED); 2026-05-06 PR $194.8M", "unverified"),
    ("Q2-26", 227.7, 220.0, "Q2-26 target ~$220M (2026-05-06 PR); 2026-08-03 PR $227.7M", ""),
]
# TGTX report / prelim reaction history (facts_events.md 2.2, 2.4, 2.5): (report date, timing).
TGTX_EVENTS = [("2023-11-01", "am"), ("2024-01-10", "am"), ("2024-02-28", "am"), ("2024-05-01", "am"),
               ("2024-08-06", "am"), ("2024-11-04", "am"), ("2025-01-13", "pm"), ("2025-03-03", "am"),
               ("2025-05-05", "am"), ("2025-08-04", "am"), ("2025-11-03", "am"), ("2026-01-13", "pm"),
               ("2026-02-26", "am"), ("2026-05-06", "am"), ("2026-08-03", "am"), ("2026-11-09", "am")]
# Revenue-beat histories found (facts_events.md 3.2 + web sources, 2026-12-11): (beats, reports, sources).
REV_HIST = {"ORCL": (3, 5, "FQ1-26 (2025-09-09) $14.93B MISS by ~$117M (Seeking Alpha summary of the release, "
                           "seekingalpha.com/pr/20227035); FQ2-26 (2025-12-10) $16.06B MISS vs LSEG $16.21B (Reuters "
                           "via finance.yahoo.com and rte.ie 2025-12-11; Oracle release investor.oracle.com); FQ3-26 "
                           "(2026-03-10) $17.2B and FQ4-26 (2026-06-10) $19.2B beats per web summaries, consensus "
                           "source not found (UNVERIFIED); FQ1-27 $19.35B vs $19.13B est. (Barchart/Yahoo summary, "
                           "facts 3.2)")}
# FactSet Earnings Insight 2026-11-06 (facts_events.md 4.1): S&P 500 revenue-beat rate 1-yr avg 77%, EPS 82%.
FACTSET_REV_1Y, FACTSET_EPS_1Y = 0.77, 0.82
REV_PRIOR_N = 10.0
REV_SURPRISE_SD = 0.03          # assumed revenue-surprise sd (relative) for strike ladders when nothing better is known
REV_SD_NAME = {                 # name-specific scale: the company's own revenue-guide half-range relative to its midpoint
    "ORCL": (0.015, "Oracle FQ2-27 guide +30% to +34% y/y on $16.058B (Sept-10-2026 release via valueaddvc.com "
                    "2026-12-07; facts_events.md 3.2): half-range 2pp of growth = 1.5% of the $21.20B midpoint"),
}
# The company's own revenue guide for the quarter a Kalshi revenue ladder resolves on (A10, EV-6). Shown in the
# ladder rows' note only: the base-rate normal does not use it. (report date, prior-year quarter revenue, guided y/y
# growth low, high, source)
REV_GUIDE = {
    "ORCL": ("2026-12-14", 16.058e9, 0.30, 0.34, "Oracle FQ2-27 guide +30% to +34% y/y on $16.058B (Sept-10-2026 "
             "release via valueaddvc.com 2026-12-07; facts_events.md 3.2)"),
}
OTHER_EVENTS = [  # dated company / industry items from facts_events.md 3.4 (listed, not modelled)
    ("TSM", "2027-01-08", "TSMC December-2026 monthly revenue (6-K); last year's pattern -> Jan 8-11, UNVERIFIED",
     "date_estimated;not_modelled"),
]
TRACKED_ONLY = [
    "Samsung Electronics Q4-26 preliminary guidance ~2027-01-07/08 (inferred from 2026-01-08; not a universe name)",
    "CES 2027 2027-01-06..09 (NVIDIA keynote not confirmed)",
    "45th J.P. Morgan Healthcare Conference 2027-01-11..14 (TGTX prelim; dates from third-party listings)",
]


# ------------------------------------------------------------------ small helpers

def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).tz_localize(None)


def log(msg: str) -> None:
    print(f"[events {ny_now():%H:%M:%S}] {msg}", flush=True)


def silverman(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return 0.5
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
    s = min(sd, iqr) if iqr > 0 else sd
    return float(0.9 * max(s, 1e-6) * n ** -0.2)


class KDE:
    """Variance-preserving Gaussian kernel estimate (Jones 1991 smoothed bootstrap): draws mu + (x_j - mu + h e)/c
    with c = sqrt(1 + h^2/sd^2), i.e. a normal mixture with centres mu + (x_j - mu)/c and sd h/c."""

    def __init__(self, x):
        x = np.asarray(x, float)
        self.n = len(x)
        mu, sd = x.mean(), (x.std(ddof=1) if len(x) > 1 else 1.0)
        h = silverman(x)
        c = math.sqrt(1.0 + h * h / max(sd * sd, 1e-12))
        self.centres = mu + (x - mu) / c
        self.bw = h / c

    def pdf(self, z):
        z = np.atleast_1d(np.asarray(z, float))
        u = (z[:, None] - self.centres[None, :]) / self.bw
        return np.exp(-0.5 * u * u).sum(axis=1) / (self.n * self.bw * math.sqrt(2 * math.pi))

    def cdf(self, z):
        z = np.atleast_1d(np.asarray(z, float))
        return ndtr((z[:, None] - self.centres[None, :]) / self.bw).mean(axis=1)

    def sample(self, rng, n):
        return self.centres[rng.integers(0, self.n, n)] + self.bw * rng.standard_normal(n)


class ZPred:
    """Predictive distribution of a standardized reaction z: own-name KDE with weight w, universe pool with 1 - w."""

    GRID = np.linspace(-16, 16, 3201)

    def __init__(self, own, pool: KDE, w: float, pool_cdf_grid=None):
        self.w = float(w) if own is not None and len(own) >= 2 else 0.0
        self.own = KDE(own) if self.w > 0 else None
        self.pool = pool
        self._pool_grid = pool_cdf_grid

    def pdf(self, z):
        p = (1 - self.w) * self.pool.pdf(z)
        return p + self.w * self.own.pdf(z) if self.own is not None else p

    def cdf(self, z):
        p = (1 - self.w) * self.pool.cdf(z)
        return p + self.w * self.own.cdf(z) if self.own is not None else p

    def ppf(self, qs):
        pg = self._pool_grid if self._pool_grid is not None else self.pool.cdf(self.GRID)
        F = (1 - self.w) * pg + (self.w * self.own.cdf(self.GRID) if self.own is not None else 0.0)
        F = np.maximum.accumulate(F) + np.arange(len(F)) * 1e-12
        return np.interp(qs, F, self.GRID)

    def sample(self, rng, n):
        out = self.pool.sample(rng, n)
        if self.own is not None:
            pick = rng.random(n) < self.w
            out[pick] = self.own.sample(rng, int(pick.sum()))
        return out


class ZScaled:
    """Model M2: the universe's pooled reaction shape eps (each past z divided by its name's shrunk scale) times the
    name's empirical-Bayes scale sqrt(m_i): z = sqrt(m_i) eps."""

    GRID = ZPred.GRID

    def __init__(self, shape: KDE, scale: float, shape_grid_cdf=None):
        self.shape, self.scale = shape, float(scale)
        self._g = shape_grid_cdf if shape_grid_cdf is not None else shape.cdf(self.GRID)

    def pdf(self, z):
        return self.shape.pdf(np.asarray(z, float) / self.scale) / self.scale

    def cdf(self, z):
        return self.shape.cdf(np.asarray(z, float) / self.scale)

    def ppf(self, qs):
        F = np.maximum.accumulate(self._g) + np.arange(len(self._g)) * 1e-12
        return self.scale * np.interp(qs, F, self.GRID)

    def sample(self, rng, n):
        return self.scale * self.shape.sample(rng, n)


def name_scale(eb: dict, zs: dict, name: str) -> float:
    """EB second moment m_i of a name's standardized reaction (names outside the fitted set use the same prior)."""
    if name in eb["per"]:
        return eb["per"][name]["m"]
    z = zs.get(name)
    n = 0 if z is None else len(z)
    if n < 2 or not np.isfinite(eb["k0"]):
        return math.exp(eb["Lbar"])
    w = n / (n + eb["k0"])
    return math.exp(w * math.log(np.mean(np.asarray(z) ** 2)) + (1 - w) * eb["Lbar"])


def shape_pool(zs: dict, eb: dict, demean: bool = True) -> np.ndarray:
    """Pooled shape draws eps = z / sqrt(m_hat) over universe names (m_hat = each name's EB scale), optionally
    demeaned (the reaction model then carries no location: the drift enters through the window mean)."""
    eps = []
    for n, z in zs.items():
        if n in eb["per"]:
            eps.append(np.asarray(z) / math.sqrt(eb["per"][n]["m"]))
    x = np.concatenate(eps)
    return x - x.mean() if demean else x


# ------------------------------------------------------------------ empirical Bayes and base-rate models

def eb_weights(zs: dict, min_kurt_n: int = 8) -> dict:
    """Random-effects shrinkage of each name's event-move scale toward the universe.

    Per name i with n_i >= 2 reactions: L_i = log mean(z^2) has sampling variance v_i = (kappa - 1)/n_i (delta
    method; kappa = kurtosis of the name-normalized z, pooled). The between-name variance tau^2 of the true L_i is
    the DerSimonian-Laird estimate. The posterior weight on the name's own data is w_i = tau^2/(tau^2 + v_i)
    = n_i/(n_i + k0) with k0 = (kappa - 1)/tau^2 the prior's worth in events; ESS_i = n_i + k0."""
    names = [n for n, z in zs.items() if len(z) >= 2]
    zn = [z / math.sqrt(np.mean(z * z)) for n, z in zs.items() if len(z) >= min_kurt_n]
    zn = np.concatenate(zn) if zn else np.concatenate([zs[n] for n in names])
    kappa = float(max(np.mean(zn ** 4) / np.mean(zn ** 2) ** 2, 1.5))
    L = np.array([math.log(np.mean(zs[n] ** 2)) for n in names])
    nn = np.array([len(zs[n]) for n in names], float)
    v = (kappa - 1.0) / nn
    wi = 1.0 / v
    Lbar = np.sum(wi * L) / wi.sum()
    Q = float(np.sum(wi * (L - Lbar) ** 2))
    denom = wi.sum() - np.sum(wi ** 2) / wi.sum()
    tau2 = max(0.0, (Q - (len(L) - 1)) / denom) if len(L) > 1 else 0.0
    k0 = (kappa - 1.0) / tau2 if tau2 > 0 else float("inf")
    out = {}
    for n, z in zs.items():
        ni = len(z)
        w = ni / (ni + k0) if (ni >= 2 and np.isfinite(k0)) else 0.0
        Li = math.log(np.mean(np.asarray(z) ** 2)) if ni >= 1 else float(Lbar)
        out[n] = {"n": ni, "w": w, "ess": ni + (k0 if np.isfinite(k0) else 0.0),
                  "m": math.exp(w * Li + (1 - w) * float(Lbar))}
    return {"kappa": kappa, "tau2": tau2, "k0": k0, "Q": Q, "names": len(L), "Lbar": float(Lbar), "per": out}


def live_weight(n: int, k0: float = K0_LIVE) -> float:
    """Weight on a name's own reactions in the live mixture: w = n/(n + k0) (k0 chosen by the walk-forward log score;
    names with fewer than 2 reactions use the pool only)."""
    return float(n / (n + k0)) if n >= 2 else 0.0


def bb_fit(k: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Beta-binomial empirical Bayes: (alpha, beta) maximizing the marginal likelihood of the counts."""
    k, n = np.asarray(k, float), np.asarray(n, float)

    def nll(t):
        a, b = math.exp(t[0]), math.exp(t[1])
        return -float(np.sum(betaln(k + a, n - k + b) - betaln(a, b)))
    m = (k.sum() + 0.5) / (n.sum() + 1.0)
    best = None
    for s in (2.0, 10.0, 50.0):
        r = optimize.minimize(nll, [math.log(m * s), math.log((1 - m) * s)], method="Nelder-Mead",
                              options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    return float(math.exp(best.x[0])), float(math.exp(best.x[1]))


def bb_posterior(k: float, n: float, a: float, b: float) -> float:
    return (a + k) / (a + b + n)


def t_predictive(x, infl: float = 1.0) -> stats.rv_continuous:
    """Posterior predictive of a new draw under a normal model with the Jeffreys prior: Student t, df n-1,
    location mean, scale sd*sqrt(1 + 1/n), times the real-time scale inflation infl (guide_inflation)."""
    x = np.asarray(x, float)
    n = len(x)
    return stats.t(df=n - 1, loc=x.mean(), scale=infl * x.std(ddof=1) * math.sqrt(1 + 1 / n))


class TwoPart:
    """Own-guide outcome model on b = actual/guide - 1: P(b >= 0) = (k + 1)/(n + 2) (Beta(1,1) posterior mean);
    given a beat, log(1 + b) from a Gaussian kernel estimate reflected at 0; given a miss, b uniform on
    [miss_lo, 0) (inside the guide's lower half-range: no miss has been observed to calibrate it). infl > 1 widens
    the beat-size part around its mean (centres ybar + infl (y - ybar), bandwidth infl h)."""

    def __init__(self, b, miss_lo: float, infl: float = 1.0):
        b = np.asarray(b, float)
        self.n, self.k = len(b), int((b >= 0).sum())
        self.p = (self.k + 1) / (self.n + 2)
        self.y = np.log1p(b[b >= 0])
        self.h = silverman(self.y) if len(self.y) > 1 else 0.02
        if infl != 1.0 and len(self.y) > 1:
            m = self.y.mean()
            self.y, self.h = m + infl * (self.y - m), infl * self.h
        self.lo = miss_lo

    def cdf(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        out = np.where(x < self.lo, 0.0, (1 - self.p) * np.clip((x - self.lo) / -self.lo, 0, 1))
        pos = x >= 0
        if pos.any():
            yy = np.log1p(x[pos])
            f = (ndtr((yy[:, None] - self.y[None, :]) / self.h)
                 - ndtr((-yy[:, None] - self.y[None, :]) / self.h)).mean(axis=1)
            out[pos] = (1 - self.p) + self.p * f
        return out

    def sample(self, rng, n):
        beat = rng.random(n) < self.p
        y = np.abs(self.y[rng.integers(0, len(self.y), n)] + self.h * rng.standard_normal(n))
        return np.where(beat, np.expm1(y), self.lo * rng.random(n))


class LogKDEBeat:
    """EPS beats in units of the guide's half-range h = (actual - mid)/half: P(h >= 0) = (k+1)/(n+2); given a beat,
    log(h) from a Gaussian kernel estimate."""

    def __init__(self, h):
        h = np.asarray(h, float)
        self.n, self.k = len(h), int((h >= 0).sum())
        self.p = (self.k + 1) / (self.n + 2)
        self.y = np.log(np.maximum(h[h >= 0], 0.01))
        self.h = silverman(self.y)

    def sf(self, x):
        """P(h > x)."""
        if x < 0:
            return float(self.p + (1 - self.p) * 0.5)       # a miss smaller than x: half the miss mass (assumption)
        f = ndtr((math.log(max(x, 0.01)) - self.y) / self.h).mean()
        return float(self.p * (1 - f))


def ols_predictive(x, y, infl: float = 1.0):
    """Bayesian linear regression y = a + b x + e with the reference prior; returns a sampler of the predictive
    (Student t, dof n - 2, scale s sqrt(1 + x'(X'X)^-1 x)), its closed form, and both widened by infl."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    res = y - X @ beta
    dof = len(y) - 2
    s2 = float(res @ res / dof)
    Lc = np.linalg.cholesky(XtX_inv)

    def sample(rng, xnew):
        xnew = np.asarray(xnew, float)
        n = len(xnew)
        sig2 = infl ** 2 * dof * s2 / rng.chisquare(dof, n)
        bb = beta[None, :] + (rng.standard_normal((n, 2)) @ Lc.T) * np.sqrt(sig2)[:, None]
        return bb[:, 0] + bb[:, 1] * xnew + np.sqrt(sig2) * rng.standard_normal(n)

    def t_at(x0: float) -> stats.rv_continuous:
        v = np.array([1.0, float(x0)])
        return stats.t(df=dof, loc=float(v @ beta), scale=infl * math.sqrt(s2 * (1 + v @ XtX_inv @ v)))
    return {"beta": beta.tolist(), "s": math.sqrt(s2), "dof": dof, "infl": infl, "sample": sample, "t_at": t_at}


# ------------------------------------------------------------------ real-time (expanding-window) guide checks

def _mu_guide_data() -> dict:
    """The three MU guide histories: ln(guide mid / prior consensus); actual/guide - 1 with each quarter's own
    half-range; d ln(1 - GM guide) on the sequential log growth of the revenue guide."""
    H = pd.DataFrame(MU_HIST, columns=["q", "g", "half", "a", "gmg", "gma", "eg", "eh", "ea"])
    lr = np.array([math.log(g / c) for _, g, c, _, _ in MU_GUIDE_VS_CONS])
    b = (H["a"] / H["g"] - 1).to_numpy()
    lo = (-H["half"] / H["g"]).to_numpy()
    gg = np.array(list(H["g"]) + [MU_FQ1["rev_mid"]])
    gm = np.array(list(H["gmg"]) + [MU_FQ1["gm_mid"]]) / 100.0
    return {"H": H, "lr": lr, "lr_dates": [x[0] for x in MU_GUIDE_VS_CONS], "b": b, "b_lo": lo,
            "gs": np.diff(np.log(gg)), "dl": np.diff(np.log(1 - gm))}


def realtime_pits(model: str, infl: float = 1.0) -> list:
    """PITs of each guide model in real time: the predictive for observation i is fitted on observations < i only
    (at least 3 for 'lr' and 'rev2p', 4 for the two-parameter 'gm' regression)."""
    d = _mu_guide_data()
    out = []
    if model == "lr":
        x = d["lr"]
        for i in range(3, len(x)):
            out.append(float(t_predictive(x[:i], infl).cdf(x[i])))
    elif model == "rev2p":
        b, lo = d["b"], d["b_lo"]
        for i in range(3, len(b)):
            out.append(float(TwoPart(b[:i], lo[i], infl).cdf(b[i])[0]))
    elif model == "gm":
        gs, dl = d["gs"], d["dl"]
        for i in range(4, len(gs)):
            out.append(float(ols_predictive(gs[:i], dl[:i], infl)["t_at"](gs[i]).cdf(dl[i])))
    else:
        raise ValueError(model)
    return out


def guide_inflation() -> dict:
    """Per guide model, the smallest scale inflation on GUIDE_INFL_GRID whose real-time 90% coverage reaches
    GUIDE_COV_TARGET (the leave-one-out checks are in-sample: they predict early guides from later ones). The
    choice uses the same real-time errors it is judged on, so the widened coverage is a calibration, not a test."""
    out = {}
    for m in ("lr", "rev2p", "gm"):
        tab, pick = {}, None
        for c in GUIDE_INFL_GRID:
            u = np.array(realtime_pits(m, c))
            cov = float(np.mean((u >= 0.05) & (u <= 0.95)))
            tab[str(c)] = {"cov90": round(cov, 3), "cov50": round(float(np.mean((u >= 0.25) & (u <= 0.75))), 3)}
            if pick is None and cov >= GUIDE_COV_TARGET:
                pick = c
        pick = GUIDE_INFL_GRID[-1] if pick is None else pick
        u1 = realtime_pits(m, 1.0)
        out[m] = {"infl": pick, "n_realtime": len(u1), "pits_unwidened": [round(x, 3) for x in u1],
                  "cov90_unwidened": round(float(np.mean([(0.05 <= x <= 0.95) for x in u1])), 3),
                  "pits_widened": [round(x, 3) for x in realtime_pits(m, pick)], "grid": tab}
        out[m]["cov90_widened"] = round(float(np.mean([(0.05 <= x <= 0.95) for x in out[m]["pits_widened"]])), 3)
    return out


# ------------------------------------------------------------------ SVI smile -> risk-neutral distribution

def svi_raw(k, p):
    a, b, rho, m, sig = p
    d = np.asarray(k, float) - m
    s = np.sqrt(d * d + sig * sig)
    return a + b * (rho * d + s), b * (rho + d / s), b * sig * sig / s ** 3


def svi_g(k, p):
    """Gatheral's butterfly function g(k); g >= 0 everywhere means no butterfly arbitrage."""
    w, w1, w2 = svi_raw(k, p)
    w = np.maximum(w, 1e-12)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2


def svi_fit(k, w, sw, kpen=None) -> tuple[np.ndarray, dict]:
    """Weighted least squares of raw SVI total variance on (k, w) with sd sw; bounds |rho| < 1, sig > 0 and a HARD cap
    on the wing slopes, b (1 + |rho|) <= LEE_CAP (1.9; at Lee's bound 2 the left wing puts mass at S = 0 and g(k) < 0
    far out): the optimizer works on s = b (1 + |rho|) in [0, LEE_CAP] and b = s / (1 + |rho|). A penalty keeps the
    minimum variance a + b sig sqrt(1 - rho^2) >= 0. Butterfly arbitrage (Gatheral's g(k) < 0 on the grid kpen,
    default the quoted range: the only range whose numbers are published) is penalized with weight BFLY_PEN
    (Gatheral-Jacquier 2014 sec. 5; methods B1/B6) in two stages: the multi-start fit without that penalty is kept
    when it has no butterfly arbitrage on kpen (then it is also the penalized optimum found); otherwise the penalized
    problem is solved from that fit and from the standard starts."""
    k, w, sw = (np.asarray(x, float) for x in (k, w, sw))
    kmin, kmax, wmax = k.min(), k.max(), w.max()
    kpen = np.linspace(kmin, kmax, 61) if kpen is None else np.asarray(kpen, float)

    def to_p(x):
        a, sl, rho, m, sig = x
        return np.array([a, sl / (1 + abs(rho)), rho, m, sig])

    def res(x, pen):
        p = to_p(x)
        a, b, rho, m, sig = p
        r = (svi_raw(k, p)[0] - w) / sw
        minw = a + b * sig * math.sqrt(max(1 - rho * rho, 0.0))
        out = np.concatenate([r, [max(0.0, -minw) / sw.min()]])
        return np.concatenate([out, pen * np.maximum(0.0, -svi_g(kpen, p))]) if pen else out
    lb = np.array([-wmax, 0.0, -0.999, kmin - 1.0, 1e-4])
    ub = np.array([2 * wmax + 1e-6, LEE_CAP, 0.999, kmax + 1.0, 5.0])
    km = float(k[np.argmin(w)])
    slope = max((w.max() - w.min()) / max(kmax - kmin, 1e-3), 0.02)
    starts = [np.clip([max(w.min() * 0.5, 1e-5), min(slope, 1.5) * (1 + abs(rho0)), rho0, km, sig0], lb + 1e-9, ub - 1e-9)
              for rho0 in (-0.5, 0.0, 0.4) for sig0 in (0.05, 0.3)]

    def multistart(pen, x0s):
        best = None
        for x0 in x0s:
            try:
                r = optimize.least_squares(lambda x: res(x, pen), x0, bounds=(lb, ub), method="trf", max_nfev=3000)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        return best
    best = multistart(0.0, starts)
    stage = 1
    if float(svi_g(kpen, to_p(best.x)).min()) < 0:
        best = multistart(BFLY_PEN, [np.clip(best.x, lb + 1e-9, ub - 1e-9)] + starts)
        stage = 2
    p = to_p(best.x)
    wf = svi_raw(k, p)[0]
    r = (wf - w) / sw
    kk = np.linspace(kmin, kmax, 401)
    g = svi_g(kk, p)
    return p, {"z_rms": float(math.sqrt(np.mean(r * r))), "n": int(len(k)),
               "rmse_s": float(math.sqrt(np.mean((np.sqrt(np.maximum(wf, 0)) - np.sqrt(w)) ** 2))),
               "g_min": float(g.min()), "wing_slope_max": float(p[1] * (1 + abs(p[2]))), "bfly_stage": stage,
               "params": [float(x) for x in p]}


def _digital_cdf(kk: np.ndarray, p) -> np.ndarray:
    """Closed-form Q(S_T <= K) on log-moneyness kk from the SVI smile p (no rearrangement)."""
    w, w1, _ = svi_raw(kk, p)
    w = np.maximum(w, 1e-10)
    s = np.sqrt(w)
    d2 = -kk / s - s / 2
    return ndtr(-d2) + np.exp(-0.5 * d2 * d2) / math.sqrt(2 * math.pi) * w1 / (2 * s)


def rn_from_svi(F: float, D: float, p, s_atm: float, qs=QS, krange=None, base: float | None = None) -> dict:
    """Risk-neutral CDF of S_T from the fitted smile (digital = d Put/dK / D):
    Q(S_T <= K) = N(-d2) + phi(d2) w'(k)/(2 sqrt w), d2 = -k/sqrt(w) - sqrt(w)/2, k = ln(K/F).
    Quantiles of R = S_T/B - 1 and E|R| = E_Q|S_T/B - 1| = (C + P)(K = B)/(D B), measured from the base price B:
    the base session's close when given (the basis of the model and of the realized outcome), else S0 = F D (parity
    spot). A price quantile K_q is the same either way; R_q = K_q / B - 1 is an exact change of basis.
    With krange = (kmin, kmax), the quoted strikes: quantiles come from the CDF on that range only (no number
    from the extrapolated wings, methods B6) and a quantile outside [Q(kmin), Q(kmax)] is None; the negative mass
    of the density inside the range is reported (neg_in) and the CDF is rearranged only inside it; atm_in_quotes
    says whether K = B lies inside the quoted strikes (else E|R| is an extrapolated number). The full grid
    (+-10 ATM sds) is kept for diagnostics: rn_tail_mass when the extrapolated wings leave > 0.5% beyond it."""
    span = max(10 * s_atm, 0.5)
    kk = np.linspace(-span, span, 6001)
    Fraw = _digital_cdf(kk, p)
    flags = []
    if float(np.min(np.diff(Fraw))) < -1e-4:
        flags.append("rn_cdf_rearranged")
    Fk = np.clip(np.maximum.accumulate(Fraw), 0, 1)
    if Fraw[0] > 0.005 or Fraw[-1] < 0.995:
        flags.append("rn_tail_mass")
    S0 = F * D
    B = S0 if base is None or not np.isfinite(base) or base <= 0 else float(base)
    kb = math.log(B / F)
    sb = float(np.sqrt(max(svi_raw(np.array([kb]), p)[0][0], 1e-10)))
    straddle = float(chains.b76_price(F, B, D, sb, True) + chains.b76_price(F, B, D, sb, False))
    out = {"E_absR": straddle / (D * B), "S0": S0, "base": B, "k_base": kb, "flags": flags, "tail_left": float(Fraw[0]),
           "tail_right": float(1 - Fraw[-1]), "neg_full": float(np.sum(np.maximum(-np.diff(Fraw), 0))),
           "cdf_R": lambda r: float(np.interp(math.log((1 + r) * B / F), kk, Fk))}
    if krange is None:
        Fu = Fk + np.arange(len(Fk)) * 1e-13
        out["q"] = {q: float(F * math.exp(x) / B - 1) for q, x in zip(qs, np.interp(qs, Fu, kk))}
        out["neg_in"], out["q_out"], out["atm_in_quotes"] = out["neg_full"], [], True
        return out
    ki = np.linspace(krange[0], krange[1], 2001)
    Fi = _digital_cdf(ki, p)
    out["neg_in"] = float(np.sum(np.maximum(-np.diff(Fi), 0)))
    Fm = np.clip(np.maximum.accumulate(Fi), 0, 1)
    Fu = Fm + np.arange(len(Fm)) * 1e-13
    out["F_lo"], out["F_hi"] = float(Fm[0]), float(Fm[-1])
    out["R_lo"], out["R_hi"] = float(F * math.exp(krange[0]) / B - 1), float(F * math.exp(krange[1]) / B - 1)
    out["atm_in_quotes"] = bool(krange[0] <= kb <= krange[1])
    out["q"], out["q_out"] = {}, []
    for q in qs:
        if q < Fm[0] or q > Fm[-1]:
            out["q"][q] = None
            out["q_out"].append(q)
        else:
            out["q"][q] = float(F * math.exp(np.interp(q, Fu, ki)) / B - 1)
    return out


def near_money_bid_share(calls_raw: pd.DataFrame, puts_raw: pd.DataFrame, spot: float, band: float = 0.25) -> float:
    """Share of the listed OTM strikes within |K/spot - 1| <= band (calls K >= spot, puts K < spot) that carry a bid
    > 0. About 1 for a live chain; near 0 when Yahoo has blanked the quotes (overnight, seen 2026-12-11 00:55 ET)."""
    n = k = 0
    for df, is_call in ((calls_raw, True), (puts_raw, False)):
        if df is None or not len(df):
            continue
        K = pd.to_numeric(df["strike"], errors="coerce").to_numpy()
        b = pd.to_numeric(df["bid"], errors="coerce").fillna(0).to_numpy()
        sel = np.isfinite(K) & (np.abs(K / spot - 1) <= band) & ((K >= spot) if is_call else (K < spot))
        n += int(sel.sum())
        k += int((sel & (b > 0)).sum())
    return k / n if n else 0.0


def market_side(e: chains.Expiry, calls_raw: pd.DataFrame, puts_raw: pd.DataFrame, close: float | None = None) -> dict:
    """SVI fit to the cleaned OTM smile, RN quantiles / E|R|, and the owner's straddle (mid at the listed strike
    nearest the parity spot, both sides quoted) / spot. Returns are measured from `close` (the base session's
    close: the model's and the outcome's basis) when given, else from the parity spot S0.
    The RN numbers are usable ('valid') only when
      - the chain is live: at least MIN_BID_SHARE of the near-money OTM strikes carry a bid (else
        chain_quotes_zeroed: Yahoo blanks bids and asks overnight and leaves a few stale far-OTM quotes);
      - the smile is two-sided around the money: a parity forward (not forward_from_rate) and at least
        MIN_SIDE_QUOTES OTM puts in [-h, 0) and calls in [0, h] of k = ln(K/F), h = max(ATM sd, 2.5 strike steps)
        (else chain_not_two_sided);
      - it passes the central-fit gate (else smile_poor) and its density inside the quoted strikes has at most
        RN_NEG_MAX negative mass (else rn_neg_density).
    A quantile outside the quoted strikes is never published, nor E|R| when K = base lies outside them
    (atm_outside_quotes). The straddle is published only from a live, two-sided chain and when its strike is within
    max(STRADDLE_MAX_GAP, half the local strike spacing) of S0 (else straddle_strike_far:<gap>). Neither the RN
    numbers nor the straddle are used when the parity spot S0 is more than SPOT_MAX_OFF from `close`
    (spot_mismatch: stale quotes; Amendment A9)."""
    q = e.quotes
    s = q["s"].to_numpy()
    vega = chains.b76_vega_total(e.F, q["K"].to_numpy(), e.D, s)
    ss = np.sqrt((q["half"].to_numpy() / np.maximum(vega, 1e-8)) ** 2 + (0.005 * s) ** 2)
    sw = np.maximum(2 * s * ss, 1e-6)
    s_atm = math.sqrt(max(e.atm_w, 1e-8))
    kq = q["k"].to_numpy()
    p, info = svi_fit(kq, s * s, sw)                # butterfly penalty on the quoted range (the published range)
    flags = list(e.flags)
    cen = np.abs(kq) <= 2.5 * s_atm                  # the region that sets the 5-95% quantiles
    wf = svi_raw(kq, p)[0]
    n_cen = int(cen.sum())
    iv_rmse = (float(math.sqrt(np.mean((np.sqrt(np.maximum(wf[cen], 0)) - s[cen]) ** 2))) / math.sqrt(e.T)
               if n_cen else np.nan)
    z_cen = float(math.sqrt(np.mean(((wf[cen] - s[cen] ** 2) / sw[cen]) ** 2))) if n_cen else np.nan
    info.update(n_central=n_cen, z_rms_central=z_cen)
    if n_cen < 5 or not np.isfinite(iv_rmse) or iv_rmse > 0.10 or z_cen > 3.0:
        flags.append("smile_poor")
    if info["g_min"] < -1e-3:
        flags.append("svi_butterfly")
    # live, two-sided chain around the money
    S0 = e.F * e.D
    bid_share = near_money_bid_share(calls_raw, puts_raw, e.spot if np.isfinite(e.spot) and e.spot > 0 else S0)
    zeroed = bid_share < MIN_BID_SHARE
    if zeroed:
        flags.append(f"chain_quotes_zeroed:{bid_share:.2f}")
    ks = np.sort(kq)
    step = float(np.median(np.diff(ks))) if len(ks) > 1 else 0.0
    h = max(s_atm, 2.5 * step)
    n_put = int(np.sum((kq >= -h) & (kq < 0) & ~q["is_call"].to_numpy(bool)))
    n_call = int(np.sum((kq >= 0) & (kq <= h) & q["is_call"].to_numpy(bool)))
    two_sided = "forward_from_rate" not in e.flags and n_put >= MIN_SIDE_QUOTES and n_call >= MIN_SIDE_QUOTES
    if not two_sided:
        flags.append(f"chain_not_two_sided:puts{n_put}_calls{n_call}" + ("_fwd_rate" if "forward_from_rate" in e.flags else ""))
    info.update(bid_share_near_money=bid_share, n_put_near=n_put, n_call_near=n_call)
    base = float(close) if close is not None and np.isfinite(close) and close > 0 else S0
    rn = rn_from_svi(e.F, e.D, p, s_atm, krange=(float(kq.min()), float(kq.max())), base=base)
    flags += rn["flags"]
    if rn["neg_in"] > RN_NEG_MAX:
        flags.append("rn_neg_density")
    if rn["q_out"]:
        flags.append("q_outside_quotes:" + ",".join(f"{int(x * 100):02d}" for x in rn["q_out"]))
    if not rn["atm_in_quotes"]:
        flags.append("atm_outside_quotes")
    info.update(neg_in=rn["neg_in"], neg_full=rn["neg_full"], tail_left=rn["tail_left"], tail_right=rn["tail_right"],
                F_lo=rn["F_lo"], F_hi=rn["F_hi"], R_lo=rn["R_lo"], R_hi=rn["R_hi"])
    c = chains.clean_side(calls_raw, True)
    pu = chains.clean_side(puts_raw, False)
    both = sorted(set(c["K"]) & set(pu["K"]))
    straddle, K_st = np.nan, np.nan
    if both:
        K_st = min(both, key=lambda x: abs(x - S0))
        straddle = float(c.loc[c["K"] == K_st, "mid"].iloc[0] + pu.loc[pu["K"] == K_st, "mid"].iloc[0]) / S0
        listed = np.unique(pd.concat([pd.to_numeric(calls_raw["strike"], errors="coerce"),
                                      pd.to_numeric(puts_raw["strike"], errors="coerce")]).dropna().to_numpy())
        lo, hi = listed[listed <= S0], listed[listed >= S0]
        half_step = 0.5 * (hi.min() - lo.max()) if len(lo) and len(hi) else 0.0
        gap = K_st / S0 - 1
        if abs(gap) > max(STRADDLE_MAX_GAP, half_step / S0) + 1e-12:
            flags.append(f"straddle_strike_far:{gap:+.3f}")
            straddle = np.nan
    if np.isfinite(straddle) and (zeroed or not two_sided):
        straddle = np.nan                          # a quote from a blanked or one-sided chain is not a straddle price
    # a parity spot more than SPOT_MAX_OFF from the base close means stale quotes (or a move the chain has not
    # seen): neither the RN numbers nor the straddle are published, as the exits withhold Q (Amendment A9)
    spot_off = close is not None and np.isfinite(close) and close > 0 and abs(S0 / close - 1) > SPOT_MAX_OFF
    if spot_off:
        flags.append(f"spot_mismatch:{S0 / close - 1:+.3f}")
        straddle = np.nan
    valid = ("smile_poor" not in flags and "rn_neg_density" not in flags and two_sided and not zeroed and not spot_off)
    e_abs = rn["E_absR"] if (valid and rn["atm_in_quotes"]) else None
    return {"q": rn["q"], "E_absR": e_abs, "S0": S0, "base": base, "straddle": straddle, "K_straddle": K_st,
            "svi": info, "iv_rmse": iv_rmse, "flags": flags, "T": e.T, "F": e.F, "D": e.D, "atm_vol": s_atm / math.sqrt(e.T),
            "cdf_R": rn["cdf_R"], "valid": valid, "q_out": rn["q_out"], "atm_in_quotes": rn["atm_in_quotes"],
            "two_sided": two_sided, "zeroed": zeroed}


# ------------------------------------------------------------------ calendar, bars, reactions

def session_frame(origin: pd.Timestamp, run: str, now: pd.Timestamp | None = None) -> dict:
    """Base session t_b and the window. pm: t_b = origin (today). am: edgerun passes live.py's t0, the last session
    whose close has happened, and then t_b = origin; an origin whose close has not happened yet (the run day itself,
    e.g. --origin 2026-12-11 --run am the night before) means t_b = the session before it."""
    origin = pd.Timestamp(origin).normalize()
    near = livedata.sessions_after(origin - pd.Timedelta(days=12), 12)
    prev = near[near < origin]
    if origin not in near:
        raise SystemExit(f"origin {origin.date()} is not an NYSE session")
    if run == "am":
        last_closed = live.run_origin("am", now if now is not None else ny_now())
        t_b, conv = (origin, "origin_is_base_session") if origin <= last_closed else (prev[-1], "origin_is_run_day")
    else:
        t_b, conv = origin, "pm_origin_is_today"
    fut = livedata.sessions_after(t_b, 200)
    # the hold window ends 45 sessions after the first session of the hold (am: the session after t_b; pm: t_b)
    win_end = fut[WINDOW] if run == "am" else fut[WINDOW - 1]
    return {"origin": origin, "t_b": pd.Timestamp(t_b), "fut": fut, "win_end": pd.Timestamp(win_end),
            "origin_convention": conv}


def load_bars(t_b: pd.Timestamp, run: str, tag: str = "") -> tuple[pd.DataFrame, Path, dict]:
    """Closes (dates x tickers) through the base session from live.py's origin file daily_<t_b>_<run>.parquet
    (daily_<t_b>_<run>_<tag>.parquet in a tagged development run: Amendment A9), else (am only) the newest daily
    file; info records which, and each ticker's last valid close."""
    fn = live.LIVE_YAHOO / live.bar_file_name("daily", t_b, run, tag)
    origin_file = fn.exists()
    if not origin_file:
        if run == "pm":
            raise SystemExit(f"pm run: live.py's origin file {fn.name} (intraday-filled {t_b:%Y-%m-%d} close) is "
                             "missing; without the origin-day close the move model would start from an older close. "
                             "Not run.")
        fn = data.latest_daily_file()
    d = data.apply_listing_start(data.load_daily(fn))
    d = d[d["date"] <= t_b]
    cl = d.pivot(index="date", columns="ticker", values="close").sort_index()
    last = {c: (cl[c].last_valid_index()) for c in cl.columns}
    return cl, fn, {"file": fn, "origin_file": origin_file, "last_valid": last}


def stale_names(last_valid: dict, names, t_b: pd.Timestamp) -> dict:
    """Names whose last valid close is before the base session (or missing): {name: 'YYYY-MM-DD' or 'none'}."""
    out = {}
    for nm in names:
        d = last_valid.get(nm)
        if d is None or pd.isna(d):
            out[nm] = "none"
        elif pd.Timestamp(d) < t_b:
            out[nm] = f"{pd.Timestamp(d):%Y-%m-%d}"
    return out


def last_close_counts(last_valid: dict, names) -> dict:
    """How many names have their last valid close on each date (the effective base of the bars), for the manifest."""
    out = {}
    for nm in names:
        d = last_valid.get(nm)
        k = "none" if d is None or pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def history_events(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Known past reports with their reaction session: Robinhood calendar 2021-12..2026-11, the point-in-time
    Robinhood snapshots, and TGTX's own list (press releases / 8-Ks)."""
    cal = data.earnings_calendar_all()[["ticker", "report_date", "timing"]].assign(source="robinhood")
    rh = live.robinhood_snapshots()
    parts = [cal]
    if len(rh):
        parts.append(rh[["ticker", "report_date", "timing"]].assign(source="robinhood_pit"))
    parts.append(pd.DataFrame([{"ticker": "TGTX", "report_date": pd.Timestamp(d), "timing": t, "source": "tgtx_pr"}
                               for d, t in TGTX_EVENTS]))
    ev = pd.concat(parts, ignore_index=True)
    ev["report_date"] = pd.to_datetime(ev["report_date"])
    ev = ev.drop_duplicates(["ticker", "report_date"]).reset_index(drop=True)
    react = []
    for r in ev.itertuples():
        tm = r.timing if r.timing in ("am", "pm") else "pm"
        react.append(data.reaction_session(r.report_date, tm, sessions))
    ev["react"] = react
    ev["untimed"] = ~ev["timing"].isin(["am", "pm"])
    return ev.dropna(subset=["react"]).reset_index(drop=True)


def standardize(cl: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """Per past reaction: the log return r and two trailing ex-event daily sds ending the session before it,
    sd63 (63 sessions, >= 40 obs) and sd252 (252 sessions, >= 150 obs). The reaction scale is the geometric blend
    s = sd252^(1-beta) sd63^beta (beta from fit_beta); z = r/s. Non-event days: e = r/sd63 (one-step standardized)."""
    r = np.log(cl).diff()
    mask = pd.DataFrame(False, index=r.index, columns=r.columns)
    for x in ev.itertuples():
        if x.ticker in mask.columns and x.react in mask.index:
            mask.at[x.react, x.ticker] = True
            if x.untimed:
                i = mask.index.get_loc(x.react)
                if i > 0:
                    mask.iat[i - 1, mask.columns.get_loc(x.ticker)] = True
    r_ex = r.mask(mask)
    sd = r_ex.rolling(SD_WIN, min_periods=SD_MIN).std()
    sdl = r_ex.rolling(SD_LONG, min_periods=SD_LONG_MIN).std()
    sd_prev, sdl_prev = sd.shift(1), sdl.shift(1)
    rows = []
    for x in ev.itertuples():
        if x.ticker not in r.columns or x.react not in r.index or x.untimed:
            continue
        rv, s1, sL = r.at[x.react, x.ticker], sd_prev.at[x.react, x.ticker], sdl_prev.at[x.react, x.ticker]
        if np.isfinite(rv) and np.isfinite(s1) and s1 > 0:
            rows.append({"ticker": x.ticker, "report_date": x.report_date, "react": x.react, "timing": x.timing,
                         "r": float(rv), "sd": float(s1), "sdl": float(sL) if np.isfinite(sL) and sL > 0 else float(s1)})
    z = pd.DataFrame(rows)
    e = (r_ex / sd_prev)
    return {"r": r, "sd": sd, "sdl": sdl, "z": z, "e": e, "untimed": int(ev["untimed"].sum()),
            "r_ex": r_ex}                                     # A11: the ex-event returns (C3b's idiosyncratic sds)


def fit_beta(z: pd.DataFrame, min_n: int = 4) -> float:
    """Within-name elasticity of the reaction size on short- vs long-run vol: OLS of log|r| - log sd252 on
    log(sd63/sd252) after demeaning both by name (names with >= min_n reactions); clipped to [0, 1]."""
    x = z.copy()
    x = x[x.groupby("ticker")["r"].transform("size") >= min_n]
    y = np.log(np.abs(x["r"]) + 1e-4) - np.log(x["sdl"])
    v = np.log(x["sd"] / x["sdl"])
    yd = y - y.groupby(x["ticker"]).transform("mean")
    vd = v - v.groupby(x["ticker"]).transform("mean")
    b = float((vd * yd).sum() / max((vd * vd).sum(), 1e-12))
    return float(np.clip(b, 0.0, 1.0))


def apply_beta(z: pd.DataFrame, beta: float) -> pd.DataFrame:
    z = z.copy()
    z["s"] = np.exp((1 - beta) * np.log(z["sdl"]) + beta * np.log(z["sd"]))
    z["z"] = z["r"] / z["s"]
    return z


def fit_scale_c1(z: pd.DataFrame) -> tuple[float, float]:
    """Amendment A10 (C1): pooled elasticities of the reaction size on the long-run daily sd and on the short- vs
    long-run ratio: OLS of log|r| on (1, log sd252, log(sd63/sd252)) over the given reactions, each clipped to
    [0, 1]. The 1.4 scale (P0) fixed the first elasticity at 1; on universe reactions 2022-01..2025-12 the pooled
    OLS coefficient on log sd252 is 0.615 (n 2,013; simple slope 0.599; within names 0.08), and P0 over-forecast
    E|r| for high-vol names (2024-25 walk-forward: high-scale tercile 1.36x realized). C1 was chosen on 2024-2025
    by a rule written before it was scored (A10; research/edge/results/rule_c1_written_first.md, evaluation in
    evalscale_c1.py and results/events_scale_c1.txt)."""
    X = np.column_stack([np.ones(len(z)), np.log(z["sdl"]), np.log(z["sd"] / z["sdl"])])
    b = np.linalg.lstsq(X, np.log(np.abs(z["r"]) + 1e-4), rcond=None)[0]
    return float(np.clip(b[1], 0.0, 1.0)), float(np.clip(b[2], 0.0, 1.0))


def apply_scale_c1(z: pd.DataFrame, g1: float, g2: float) -> pd.DataFrame:
    z = z.copy()
    z["s"] = np.exp(g1 * np.log(z["sdl"]) + g2 * np.log(z["sd"] / z["sdl"]))
    z["z"] = z["r"] / z["s"]
    return z


def idio_sds(r_ex: pd.DataFrame, f1: pd.Series, f2: pd.Series, win_l: int = SD_LONG, min_l: int = SD_LONG_MIN,
             win_s: int = SD_WIN, min_s: int = SD_MIN) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Amendment A11 (C3b, track T2): two-factor idiosyncratic daily sds through session t. Betas b_t: OLS with
    intercept of the name's ex-event log return on (f1, f2) = (SPY, SMH) over the trailing win_l sessions (joint valid
    days >= min_l); sd252_idio^2 = var_r - c'V^-1 c; sd63_idio^2 = var over the trailing win_s sessions (>= min_s) of
    r - b_t'f with the same 252-session betas. ddof 1. NaN where unavailable. A day on which a factor has no return
    (e.g. its last bar is before the base session) is left out of every window (track T2's code, verbatim)."""
    sd_i = pd.DataFrame(np.nan, index=r_ex.index, columns=r_ex.columns)
    sdl_i = sd_i.copy()
    F1, F2 = f1.reindex(r_ex.index).to_numpy(float), f2.reindex(r_ex.index).to_numpy(float)

    def rsum(a, w):
        return pd.Series(a).rolling(w, min_periods=1).sum().to_numpy()

    for c in r_ex.columns:
        y = r_ex[c].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(F1) & np.isfinite(F2)
        if ok.sum() < min_s:
            continue
        Y, A, B = np.where(ok, y, 0.0), np.where(ok, F1, 0.0), np.where(ok, F2, 0.0)
        o = ok.astype(float)
        mom = {}
        for w in (win_l, win_s):
            n = rsum(o, w)
            sums = {k: rsum(v, w) for k, v in (("Y", Y), ("A", A), ("B", B), ("YY", Y * Y), ("AA", A * A),
                                                  ("BB", B * B), ("YA", Y * A), ("YB", Y * B), ("AB", A * B))}
            with np.errstate(invalid="ignore", divide="ignore"):
                d1 = np.maximum(n - 1, 1)
                cv = {k: (sums[k] - sums[k[0]] * sums[k[1]] / n) / d1 for k in ("YY", "AA", "BB", "YA", "YB", "AB")}
            mom[w] = (n, cv)
        n, cv = mom[win_l]
        det = cv["AA"] * cv["BB"] - cv["AB"] ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            b1 = (cv["BB"] * cv["YA"] - cv["AB"] * cv["YB"]) / det
            b2 = (cv["AA"] * cv["YB"] - cv["AB"] * cv["YA"]) / det
            res_l = cv["YY"] - (b1 * cv["YA"] + b2 * cv["YB"])
            n6, c6 = mom[win_s]
            res_s = (c6["YY"] - 2 * (b1 * c6["YA"] + b2 * c6["YB"])
                     + b1 * b1 * c6["AA"] + b2 * b2 * c6["BB"] + 2 * b1 * b2 * c6["AB"])
        okl = (n >= min_l) & np.isfinite(b1) & np.isfinite(b2) & (det > 0)
        oks = okl & (n6 >= min_s)
        sdl_i[c] = np.where(okl, np.sqrt(np.maximum(res_l, 1e-12)), np.nan)
        sd_i[c] = np.where(oks, np.sqrt(np.maximum(res_s, 1e-12)), np.nan)
    return sd_i, sdl_i


IDIO_FACTORS = ("SPY", "SMH")


def idio_frames(st: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """C3b's idiosyncratic sds of every name (idio_sds on standardize's ex-event returns against SPY and SMH's daily
    log returns); all NaN (every name falls back to its total sds) when a factor is not in the bars."""
    r = st.get("r")
    if r is None:                                   # no return panel (a reactions-only input): every name falls back
        return pd.DataFrame(), pd.DataFrame()
    if not all(f in r.columns for f in IDIO_FACTORS):
        nan = pd.DataFrame(np.nan, index=r.index, columns=r.columns)
        return nan, nan.copy()
    return idio_sds(st.get("r_ex", r), r[IDIO_FACTORS[0]], r[IDIO_FACTORS[1]])


def idio_stale_of(last_valid: dict, t_b: pd.Timestamp) -> str | None:
    """'SPY:YYYY-MM-DD' (comma-joined) for each factor whose last valid close is before the base session t_b (or
    'none'), else None. Such a factor has no base-session return, so idio_sds leaves the base session out of every
    window (the idio sds are computed without it) and the move rows carry flag idio_stale (A11)."""
    out = []
    for f in IDIO_FACTORS:
        d = last_valid.get(f)
        if d is None or pd.isna(d):
            out.append(f"{f}:none")
        elif pd.Timestamp(d) < pd.Timestamp(t_b):
            out.append(f"{f}:{pd.Timestamp(d):%Y-%m-%d}")
    return ",".join(out) or None


def idio_ok(sd_i, sdl_i) -> bool:
    """Both idiosyncratic sds usable (finite and positive)."""
    return all(v is not None and np.isfinite(v) and v > 0 for v in (sd_i, sdl_i))


def add_idio(z: pd.DataFrame, sd_i: pd.DataFrame, sdl_i: pd.DataFrame) -> pd.DataFrame:
    """Columns sd_i, sdl_i on the session before each reaction (as standardize's sds); where either is missing or
    non-positive, the reaction's total sd/sdl with flag column idio_fallback (never a mix of the two)."""
    z = z.copy()
    a, b = sd_i.shift(1), sdl_i.shift(1)
    z["sd_i"] = [a.at[d, t] if t in a.columns and d in a.index else np.nan for d, t in zip(z["react"], z["ticker"])]
    z["sdl_i"] = [b.at[d, t] if t in b.columns and d in b.index else np.nan for d, t in zip(z["react"], z["ticker"])]
    bad = ~(np.isfinite(z["sd_i"]) & (z["sd_i"] > 0) & np.isfinite(z["sdl_i"]) & (z["sdl_i"] > 0))
    z["idio_fallback"] = bad
    z.loc[bad, "sd_i"], z.loc[bad, "sdl_i"] = z.loc[bad, "sd"], z.loc[bad, "sdl"]
    return z


def fit_scale_c3b(z: pd.DataFrame) -> tuple[float, float]:
    """Amendment A11 (C3b): C1's pooled OLS of log(|r| + 1e-4) on (1, log sd252_i, log(sd63_i/sd252_i)) on the
    idiosyncratic sds (add_idio), each coefficient clipped to [0, 1]."""
    X = np.column_stack([np.ones(len(z)), np.log(z["sdl_i"]), np.log(z["sd_i"] / z["sdl_i"])])
    b = np.linalg.lstsq(X, np.log(np.abs(z["r"]) + 1e-4), rcond=None)[0]
    return float(np.clip(b[1], 0.0, 1.0)), float(np.clip(b[2], 0.0, 1.0))


def apply_scale_c3b(z: pd.DataFrame, g1: float, g2: float) -> pd.DataFrame:
    z = z.copy()
    z["s"] = np.exp(g1 * np.log(z["sdl_i"]) + g2 * np.log(z["sd_i"] / z["sdl_i"]))
    z["z"] = z["r"] / z["s"]
    return z


def scale_now(sd_now: float, sdl_now: float, sc: dict, sd_i_now: float | None = None,
              sdl_i_now: float | None = None) -> float:
    """The reaction scale at the base session: C3b {kind c3b, g1, g2} (production, A11) on the idiosyncratic sds
    (sd_i_now, sdl_i_now; the total sds with the same g1, g2 when either is missing or non-positive, never a mix),
    C1 {kind c1, g1, g2} (A10; the challenger from A11) or P0 {kind p0, beta} (engine 1.4)."""
    k = sc.get("kind")
    if k == "c3b":
        a, b = (sd_i_now, sdl_i_now) if idio_ok(sd_i_now, sdl_i_now) else (sd_now, sdl_now)
        return math.exp(sc["g1"] * math.log(b) + sc["g2"] * math.log(a / b))
    if k == "c1":
        return math.exp(sc["g1"] * math.log(sdl_now) + sc["g2"] * math.log(sd_now / sdl_now))
    return math.exp((1 - sc["beta"]) * math.log(sdl_now) + sc["beta"] * math.log(sd_now))


def scale_text(sc: dict, beta: float, ch: dict | None = None) -> str:
    """The reaction scale in use, for the shrink_w note: C3b's (g1, g2) and the C1 challenger's (A11), C1's (g1, g2)
    and P0's beta (A10), each named."""
    if sc.get("kind") == "c3b":
        t = (f"reaction scale C3b (production, A11): s = sdi252^g1 (sdi63/sdi252)^g2 on idiosyncratic sds (two-factor "
             f"SPY+SMH residuals) with g1={sc['g1']:.3f}, g2={sc['g2']:.3f}")
        if ch is not None:
            t += (f"; challenger C1 (in `other`): s = sd252^g1 (sd63/sd252)^g2 with g1={ch['g1']:.3f}, "
                  f"g2={ch['g2']:.3f}")
        return t
    if sc.get("kind") == "c1":
        return (f"reaction scale C1 (production): s = sd252^g1 (sd63/sd252)^g2 with g1={sc['g1']:.3f}, "
                f"g2={sc['g2']:.3f}; challenger P0 (in `other`): s = sd252^(1-beta) sd63^beta with beta={beta:.3f}")
    return f"reaction scale P0: s = sd252^(1-beta) sd63^beta with vol elasticity beta={sc.get('beta', beta):.3f}"


def gjr_persistence() -> float:
    """a + g/2 + b of the production GJR fit (research/edge/results/prod_gjr.json, fit 2022-01-03..2026-11-27)."""
    try:
        p = json.load(open(GJR_FILE))["params"]
        return float(min(p["a"] + 0.5 * p["g"] + p["b"], 0.999))
    except Exception:
        return 0.985


def e_pools(e: pd.DataFrame, end: pd.Timestamp, names=None) -> tuple[dict, np.ndarray]:
    """Demeaned standardized non-event returns per name (2022+, through end) and the pool over `names` (the AI
    universe + TGTX; index ETFs and ^VIX are excluded)."""
    x = e[(e.index >= data.FIT_START) & (e.index <= end)]
    keep = set(names) if names is not None else set(livedata.universe()) | {"TGTX"}
    per = {}
    for c in x.columns:
        if c not in keep:
            continue
        v = x[c].to_numpy()
        v = v[np.isfinite(v)]
        if len(v):
            v = np.clip(v, -15, 15)
            per[c] = v - v.mean()
    pool = np.concatenate([v for v in per.values()]) if per else np.zeros(1)
    return per, pool


def nonevent_scale_path(sd_now: float, sdl_now: float, phi: float, n: int) -> np.ndarray:
    """Daily sd j = 0..n-1 sessions ahead: variance reverts from sd63^2 toward sd252^2 at the GJR persistence phi."""
    if n <= 0:
        return np.zeros(0)
    return np.sqrt(sdl_now ** 2 + phi ** np.arange(n) * (sd_now ** 2 - sdl_now ** 2))


def e_moments(e) -> tuple:
    e = np.asarray(e, float)
    return float(np.mean(e ** 2)), float(np.mean(e ** 3)), float(np.mean(e ** 4))


def cumulant_comp(mom: tuple, sig: np.ndarray, scale: float = 1.0) -> float:
    """sum_j K(sig_j), K(s) = log E exp(s e/scale) = k2 s^2/2 + k3 s^3/6 + k4 s^4/24 + O(s^5) for demeaned e."""
    m2, m3, m4 = mom[0] / scale ** 2, mom[1] / scale ** 3, mom[2] / scale ** 4
    k4 = m4 - 3 * m2 ** 2
    return float(np.sum(m2 * sig ** 2 / 2 + m3 * sig ** 3 / 6 + k4 * sig ** 4 / 24))


def window_draws(rng, zp, s_ev: float, sig: np.ndarray, e_arr: np.ndarray, n_sim: int, unit_e: bool = False,
                 mom: tuple | None = None):
    """Simulated parts of the window log return.
    x_ev  = s_ev * z, z from the reaction predictive (empirical location kept: it is what the walk-forward scores);
    x_non = sum_j sig_j e_j, e_j i.i.d. bootstrap draws of demeaned standardized non-event returns
            (rescaled to unit variance when unit_e);
    comp  = sum_j K(sig_j), K(s) = log E exp(s e) by its 4th-order cumulant expansion, so that
            E exp(x_non - comp) = 1 (the non-event days then carry exactly the drift that is added to them)."""
    e = np.asarray(e_arr, float)
    mom = mom or e_moments(e)
    sd_e = math.sqrt(mom[0]) if unit_e else 1.0
    x_ev = s_ev * zp.sample(rng, n_sim)
    x_non = np.zeros(n_sim)
    for j0 in range(0, len(sig), 10):            # chunks keep memory small
        m = min(10, len(sig) - j0)
        x_non += (e[rng.integers(0, len(e), (n_sim, m))] * sig[j0:j0 + m][None, :]).sum(axis=1)
    return x_ev, x_non / sd_e, cumulant_comp(mom, sig, sd_e)


def window_logret(variant: str, x_ev, x_non, comp, n_w: int, drift_ann: float) -> np.ndarray:
    """Combine the parts into the window log return.
    'norm': x_ev + x_non rescaled so that E[S_T/S_0] = exp(drift * nW/252) (the first version; it shifts the
            validated event-day location by -log E exp(x), i.e. pulls the median down when the right tail is fat);
    'comp'/'unit': x_ev + (x_non - comp) + drift * (nW - 1)/252 (non-event days carry the drift; the event day keeps
            its empirical predictive)."""
    if variant == "norm":
        x = x_ev + x_non
        return x + drift_ann * n_w / 252.0 - math.log(float(np.mean(np.exp(x))))
    return x_ev + x_non - comp + drift_ann * max(n_w - 1, 0) / 252.0


ZEDGE = 15.9          # |z| beyond which the mixture density is evaluated exactly (ZPred.GRID spans -16..16)


def mixture_grid(zp: ZPred, pool_pdf_grid: np.ndarray | None = None, pool_cdf_grid: np.ndarray | None = None):
    """The reaction mixture's density and CDF on ZPred.GRID (pool grids may be passed in to save time). A11 (EV-M2
    fix, track T2's code)."""
    G = ZPred.GRID
    ppdf = zp.pool.pdf(G) if pool_pdf_grid is None else pool_pdf_grid
    pcdf = zp.pool.cdf(G) if pool_cdf_grid is None else pool_cdf_grid
    dens = (1 - zp.w) * ppdf + (zp.w * zp.own.pdf(G) if zp.own is not None else 0.0)
    cdf = (1 - zp.w) * pcdf + (zp.w * zp.own.cdf(G) if zp.own is not None else 0.0)
    return dens, cdf


def window_logdensity_rb(x: float, zp: ZPred, s_ev: float, y: np.ndarray, d: float, dens_grid: np.ndarray,
                         cdf_grid: np.ndarray, floor: float = 1e-300) -> tuple[float, float]:
    """A11 (EV-M2 fix, validation code only; track T2): the window log return X = s_ev Z + Y + d with Z ~ the
    reaction mixture zp and Y = x_non - comp (window_draws' non-event draws). Exact conditional on Y (Rao-Blackwell):
    p(x) = mean_k f((x - d - y_k)/s_ev)/s_ev and PIT = mean_k F((x - d - y_k)/s_ev), f and F linear-interpolated on
    ZPred.GRID and f evaluated exactly beyond |z| > ZEDGE. Returns (log p(x), PIT). Pass the same y to every
    procedure (common random numbers). It replaces the Silverman KDE of the simulated window sums, whose bandwidth
    and Monte Carlo noise dominated the window log score in a few extreme windows."""
    G = ZPred.GRID
    zk = (x - d - np.asarray(y, float)) / s_ev
    f = np.interp(zk, G, dens_grid)
    far = np.abs(zk) > ZEDGE
    if far.any():
        f[far] = zp.pdf(zk[far])
    p = float(f.mean()) / s_ev
    pit = float(np.interp(zk, G, cdf_grid, left=0.0, right=1.0).mean())
    return math.log(max(p, floor)), pit


def window_rb_parts(variant: str, x_ev, x_non, comp, n_w: int, drift_ann: float) -> tuple[np.ndarray, float]:
    """(y, d) of window_logret's variant for window_logdensity_rb, so that window_logret = x_ev + y + d:
    'comp'/'unit' y = x_non - comp, d = drift (nW - 1)/252; 'norm' y = x_non, d = drift nW/252 - log mean exp(x_ev +
    x_non) (its own constant, from the same draws). For 'unit' pass x_non/sd_e and comp(sd_e) as window_logret."""
    if variant == "norm":
        return np.asarray(x_non, float), drift_ann * n_w / 252.0 - math.log(float(np.mean(np.exp(x_ev + x_non))))
    return np.asarray(x_non, float) - comp, drift_ann * max(n_w - 1, 0) / 252.0


# ------------------------------------------------------------------ live fetches (cached)

class Cache:
    """This run's fetch cache, one directory per output file (keyed by the run id, e.g. 2026-12-10_am or
    2026-12-10_am_allparts1). An item is reused only while it is younger than CACHE_MAX_AGE_H, the directory was made
    for the same base session, and it was written for the same output file (owner.txt; a directory without one, or
    written for another output path, is refetched), so a development or tagged run never feeds the record."""

    def __init__(self, base: Path, refresh: bool, t_b: pd.Timestamp | None = None, max_age_h: float = CACHE_MAX_AGE_H,
                 owner: str | None = None):
        self.base, self.refresh, self.max_age_h = base, refresh, max_age_h
        base.mkdir(parents=True, exist_ok=True)
        self.reused, self.expired, self.base_session_changed, self.owner_changed = [], [], False, False
        kf = base / "base_session.txt"
        if t_b is not None:
            old = kf.read_text().strip() if kf.exists() else None
            if old is not None and old != f"{t_b:%Y-%m-%d}":
                self.refresh, self.base_session_changed = True, True
            kf.write_text(f"{t_b:%Y-%m-%d}\n")
        if owner is not None:
            of = base / "owner.txt"
            old = of.read_text().strip() if of.exists() else None
            if old != owner:
                self.refresh, self.owner_changed = True, True
            of.write_text(owner + "\n")

    def fresh(self, ts, tz: str = "UTC") -> bool:
        """Is a fetch stamped ts (UTC, or naive New York time with tz=NY) younger than max_age_h?"""
        try:
            t = pd.Timestamp(ts)
            t = t.tz_localize(tz) if t.tzinfo is None else t
        except Exception:
            return False
        return (pd.Timestamp.now(tz="UTC") - t).total_seconds() <= self.max_age_h * 3600

    def get(self, name: str, fn):
        p = self.base / name
        if p.exists() and not self.refresh:
            j = json.load(open(p))
            if self.fresh(j.get("fetched_utc")):
                self.reused.append(name)
                return j
            self.expired.append(name)
        val = fn()
        json.dump({"fetched_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%SZ}", "data": val}, open(p, "w"),
                  default=str)
        return json.load(open(p))


def http_json(sess, url, params=None, tries=4, base_sleep=8.0, spacing=0.0):
    for k in range(tries):
        if spacing:
            time.sleep(spacing)
        try:
            r = sess.get(url, params=params, timeout=30, headers=UA)
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(base_sleep * (2 ** k))


def fetch_kalshi(names: list) -> dict:
    """Open Kalshi revenue ladders KX<T>REV ('If <co> reports total revenue above $X in <quarter>')."""
    out = {}
    s = requests.Session()
    for nm in names:
        try:
            j = http_json(s, f"{KALSHI}/markets", {"series_ticker": f"KX{nm}REV", "status": "open", "limit": 200},
                          spacing=3.0, base_sleep=5.0, tries=3)
        except Exception as ex:
            out[nm] = {"error": f"{type(ex).__name__}: {str(ex)[:120]}"}
            continue
        mk = []
        for m in j.get("markets") or []:
            if m.get("strike_type") != "greater" or m.get("floor_strike") is None:
                continue
            f = lambda k: float(m[k]) if m.get(k) not in (None, "") else None   # noqa: E731
            mk.append({"ticker": m.get("ticker"), "event": m.get("event_ticker"), "strike": float(m["floor_strike"]),
                       "bid": f("yes_bid_dollars"), "ask": f("yes_ask_dollars"), "last": f("last_price_dollars"),
                       "expected": m.get("expected_expiration_time"), "rules": (m.get("rules_primary") or "")[:200]})
        out[nm] = {"markets": sorted(mk, key=lambda x: x["strike"])}
    return out


def fetch_polymarket() -> dict:
    """Polymarket 'Will <co> (<T>) beat quarterly earnings?' events: line = Street non-GAAP EPS at creation."""
    s = requests.Session()
    out = {}
    for q in ("beat quarterly earnings", "beat Q4 2026 quarterly earnings"):
        try:
            j = http_json(s, f"{GAMMA}/public-search", {"q": q, "limit_per_type": 50, "events_status": "active"},
                          spacing=0.5)
        except Exception as ex:
            out.setdefault("_errors", []).append(f"{q}: {type(ex).__name__}")
            continue
        for ev in j.get("events") or []:
            t = ev.get("title") or ""
            m_ = re.search(r"\(([A-Z.]{1,6})\)", t)
            if not m_ or "beat" not in t.lower() or ev.get("closed"):
                continue
            for m in ev.get("markets") or []:
                desc = m.get("description") or ""
                ln = re.search(r"non-GAAP EPS for the relevant quarter is \$(-?[0-9.]+)", desc)
                out[m_.group(1)] = {"event_id": str(ev.get("id")), "market_id": str(m.get("id")), "title": t,
                                    "line": float(ln.group(1)) if ln else None, "bid": m.get("bestBid"),
                                    "ask": m.get("bestAsk"), "last": m.get("lastTradePrice"),
                                    "liquidity": m.get("liquidityNum", m.get("liquidity")),
                                    "end": m.get("endDate") or ev.get("endDate")}
    return out


def yahoo_session():
    """The session this module's yfinance calls use. None (the default, YAHOO_PLAIN_UA off) means yfinance's own
    session, the one live.py, chains.py and snapshot.py have always used; yfinance 1.8 builds it with curl_cffi's
    Chrome impersonation (a browser UA and TLS fingerprint), which is the library's behaviour, not this module's.
    With YAHOO_PLAIN_UA on, a plain requests.Session with the research UA is used instead; Yahoo answered HTTP 429
    to it on the crumb and options endpoints in every probe on 2026-12-11 01:20-01:31 ET, so that setting leaves the
    module without consensus or chains (its fetches then fail fast, see run()). The module's own direct HTTP
    requests (Kalshi, Polymarket, the whisper page) always send the research UA."""
    if not YAHOO_PLAIN_UA:
        return None
    s = requests.Session()
    s.headers.update({"User-Agent": UA["User-Agent"]})
    return s


def yf_ticker(nm: str, sess):
    import yfinance as yf
    return yf.Ticker(nm, session=sess) if sess is not None else yf.Ticker(nm)


def fetch_consensus(names: list, pacer: chains.Pacer, sess=None) -> dict:
    """Yahoo quoteSummary earningsTrend: revenue and EPS consensus for the current (0q) and next (+1q) quarter.
    An empty table (Yahoo's crumb errors) counts as a rate limit and is retried; after two names fail in a row the
    rest are skipped (the run must stay unattended and short)."""
    out, fails = {}, 0
    for nm in names:
        if fails >= 2:
            out[nm] = {"error": "skipped after two consecutive failures"}
            continue
        rec = {}
        try:
            for lab, attr in (("rev", "revenue_estimate"), ("eps", "earnings_estimate")):
                def f(attr=attr):
                    df = getattr(yf_ticker(nm, sess), attr)
                    if df is None or len(df) == 0:
                        raise RuntimeError("Rate-limited: empty estimate table")
                    return df
                df = pacer.call(f)
                rec[lab] = {str(i): {c: (None if pd.isna(v) else float(v)) for c, v in rw.items()
                                     if isinstance(v, (int, float, np.number)) or pd.isna(v)}
                            for i, rw in df.iterrows()}
            fails = 0
        except Exception as ex:
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:120]}"
            fails += 1
        out[nm] = rec
    return out


def fetch_whisper(name: str, report: pd.Timestamp) -> dict:
    """Earnings Whispers EPS page; a whisper is accepted only if the page is for the upcoming report (its date is
    on the page and no actual EPS is shown yet)."""
    url = f"https://www.earningswhispers.com/epsdetails/{name}"
    try:
        r = requests.get(url, headers={"User-Agent": UA["User-Agent"]}, timeout=30)
        html = r.text
    except Exception as ex:
        return {"status": f"error {type(ex).__name__}", "url": url}
    w = re.search(r'data-whisper="(-?[0-9.]+)"', html)
    has_actual = re.search(r'class="eps-surp"[^>]*data-eps=', html) is not None
    dstr = f"{report:%B} {report.day}, {report.year}"
    if w and not has_actual and dstr in html:
        return {"status": "ok", "whisper": float(w.group(1)), "url": url}
    return {"status": "stale_or_missing", "url": url, "page_has_date": dstr in html, "has_actual": has_actual}


def _yahoo_expiries(yt, pacer) -> list:
    def f():
        o = list(yt.options)
        if not o:                       # Yahoo returns an empty list when the crumb is rate-limited
            raise RuntimeError("Rate-limited: empty expiry list")
        return o
    return [pd.Timestamp(x) for x in pacer.call(f)]


def chain_for(nm: str, react: pd.Timestamp, ctx: dict) -> dict:
    """The first listed expiry on/after the reaction session: the --chains archive when given and it holds that
    expiry (the run's declared market input: the evening close snapshot or live.py's chains; nothing overrides it),
    else this run's own cache, else Yahoo (expiry list + one chain call, paced) unless the chain budget has run out
    (chain_skipped_budget) or Yahoo has refused YAHOO_STOP_AFTER fetches in a row (yahoo_stopped)."""
    cdir: Path = ctx["chain_cache"]
    arch = live.CHAIN_DIR / ctx["chains_run"] if ctx.get("chains_run") else None
    if arch is not None and (arch / f"{nm}_meta.json").exists():
        ameta = json.load(open(arch / f"{nm}_meta.json"))
        cand = [x for x in sorted(pd.Timestamp(v) for v in ameta.get("expiries") or []) if x >= react]
        if cand and (arch / f"{nm}_{cand[0]:%Y%m%d}_C.parquet").exists() and (arch / f"{nm}_{cand[0]:%Y%m%d}_P.parquet").exists():
            tag = f"{cand[0]:%Y%m%d}"
            return {"expiry": cand[0], "calls": pd.read_parquet(arch / f"{nm}_{tag}_C.parquet"),
                    "puts": pd.read_parquet(arch / f"{nm}_{tag}_P.parquet"), "underlying": ameta.get("underlying", {}),
                    "fetched": ameta["fetched"], "source": f"archive:{ctx['chains_run']}"}
    meta_fn = cdir / f"{nm}_meta.json"
    meta = json.load(open(meta_fn)) if meta_fn.exists() else None
    if meta is not None and not ctx["refresh"] and not ctx["cache"].fresh(meta.get("fetched"), NY):
        ctx["cache"].expired.append(f"chains/{nm}")
        meta = None
    if meta is not None and not ctx["refresh"]:
        cand = [x for x in sorted(pd.Timestamp(v) for v in meta["expiries"]) if x >= react]
        if cand:
            tag = f"{cand[0]:%Y%m%d}"
            c_fn, p_fn = cdir / f"{nm}_{tag}_C.parquet", cdir / f"{nm}_{tag}_P.parquet"
            if c_fn.exists() and p_fn.exists():
                return {"expiry": cand[0], "calls": pd.read_parquet(c_fn), "puts": pd.read_parquet(p_fn),
                        "underlying": meta.get("underlying", {}), "fetched": meta["fetched"], "source": meta.get("source", "cache")}
    if ctx.get("chain_deadline") is not None and time.time() >= ctx["chain_deadline"]:
        return {"error": "chain_skipped_budget"}
    if ctx.get("yahoo_stopped"):
        return {"error": f"yahoo_stopped:{ctx['yahoo_stopped']}"}
    yt = yf_ticker(nm, ctx.get("ysess"))
    exps = _yahoo_expiries(yt, ctx["pacer"])
    ctx["fetch"]["yahoo_expiry_calls"] = ctx["fetch"].get("yahoo_expiry_calls", 0) + 1
    cand = [x for x in sorted(exps) if x >= react]
    if not cand:
        return {"error": "no_expiry_after_event"}
    e = cand[0]
    ch = ctx["pacer"].call(yt.option_chain, e.strftime("%Y-%m-%d"))
    ctx["fetch"]["yahoo_chain_calls"] += 1
    under = {k: (ch.underlying or {}).get(k) for k in
             ("regularMarketPrice", "regularMarketTime", "bid", "ask", "regularMarketPreviousClose")}
    fetched = f"{ny_now():%Y-%m-%d %H:%M:%S}"
    tag = f"{e:%Y%m%d}"
    ch.calls.to_parquet(cdir / f"{nm}_{tag}_C.parquet", index=False)
    ch.puts.to_parquet(cdir / f"{nm}_{tag}_P.parquet", index=False)
    json.dump({"expiries": [f"{x:%Y-%m-%d}" for x in exps], "underlying": under, "fetched": fetched, "source": "yahoo"},
              open(meta_fn, "w"), default=str)
    return {"expiry": e, "calls": ch.calls, "puts": ch.puts, "underlying": under, "fetched": fetched, "source": "yahoo"}


def quote_time(under: dict, fetched: str) -> pd.Timestamp:
    ts = (under or {}).get("regularMarketTime")
    if ts:
        try:
            return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(NY).tz_localize(None)
        except Exception:
            pass
    return pd.Timestamp(fetched)


# ------------------------------------------------------------------ EPS / revenue beat histories

def eps_history() -> pd.DataFrame:
    """Robinhood EPS estimate vs actual per report, 2021-12..2026-11 (both stored files)."""
    rows = []
    j = json.load(open(data.RAW / "earnings_calendar.json"))
    for r in j["rows"]:
        e, rep = r.get("eps") or {}, r.get("report") or {}
        rows.append((r["symbol"], rep.get("date"), e.get("estimate"), e.get("actual")))
    j = json.load(open(data.RAW / "edge" / "earnings_rh_2021-12_2023-10.json"))
    for r in j["rows"]:
        rows.append((r["symbol"], r.get("date"), r.get("eps_est"), r.get("eps_act")))
    d = pd.DataFrame(rows, columns=["ticker", "report_date", "est", "act"])
    d["report_date"] = pd.to_datetime(d["report_date"])
    d["est"] = pd.to_numeric(d["est"], errors="coerce")
    d["act"] = pd.to_numeric(d["act"], errors="coerce")
    d = d.dropna().drop_duplicates(["ticker", "report_date"])
    d["beat"] = (d["act"] > d["est"]).astype(int)
    d["s"] = ((d["act"] - d["est"]) / np.maximum(d["est"].abs(), 0.05)).clip(-2, 2)
    return d.sort_values(["ticker", "report_date"]).reset_index(drop=True)


# ------------------------------------------------------------------ rows

def sessions_to(ctx, day) -> int:
    """NYSE sessions after the base session through `day` (the one rule behind every row's horizon_sessions)."""
    return int(ctx["fut"].searchsorted(pd.Timestamp(day).normalize(), side="right"))


def date_unfixed(flags) -> bool:
    """True when the event's report date is estimated or unconfirmed (exit_day is then not a fixed resolution date)."""
    fl = flags.split(";") if isinstance(flags, str) else list(flags)
    return any(f in DATE_UNFIXED for f in fl)


def row(ctx, section, key, event, model, market=None, unit="prob", engine="", method="none", flags="", note="",
        exit_day=None, maps_to="", resolves="", no_score=(), other=None, other_name=""):
    """One tidy row; horizon_sessions is always derived from exit_day (sessions after the base session through
    it), so the two columns cannot disagree. Every forecast row states how it resolves (named public source,
    tie / rounding rule) in its note ('resolves: ...'). A probability of an undecided event is published inside
    P_CLIP (the raw value kept in the flag p_clipped_raw=...). A row that is not a forecast to score (no model value,
    a model parameter or diagnostic, an estimated resolution date, an unfixed threshold, a duplicate) carries the
    flag no_score and no_score_reason=<reasons> (NO_SCORE_WHY), and its note says why."""
    def num(v):
        return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)
    m, k = num(model), num(market)
    fl = [f for f in (flags.split(";") if isinstance(flags, str) else flags) if f]
    if unit == "prob" and m is not None and not P_CLIP[0] <= m <= P_CLIP[1]:
        fl.append(f"p_clipped_raw={m:.6g}")
        m = float(min(max(m, P_CLIP[0]), P_CLIP[1]))
    ns = [no_score] if isinstance(no_score, str) else list(no_score)
    ns = [x for x in ns if x]
    if m is None:
        ns.insert(0, "no_model_value")
    ns = list(dict.fromkeys(ns))
    if resolves:
        note = (note + "; " if note else "") + "resolves: " + resolves
    if ns:
        fl += [NO_SCORE, "no_score_reason=" + ",".join(ns)]
        note = (note + "; " if note else "") + "NOT SCORED: " + "; ".join(NO_SCORE_WHY.get(x, x) for x in ns)
    fl = ";".join(dict.fromkeys(fl))
    hz = sessions_to(ctx, exit_day) if exit_day is not None else None
    return {"origin": f"{ctx['origin']:%Y-%m-%d}", "asof_ny": ctx["asof"], "section": section, "key": key,
            "event": event, "horizon_sessions": hz, "exit_day": f"{pd.Timestamp(exit_day):%Y-%m-%d}" if exit_day is not None else "",
            "model": m, "market": k, "gap": (m - k) if (m is not None and k is not None) else None,
            "other": num(other), "other_name": other_name if num(other) is not None else "", "unit": unit,
            "model_engine": engine, "market_method": method, "model_version": MODEL_VERSION, "flags": fl,
            "maps_to": maps_to, "note": note}


def usable_mid(bid, ask, last=None, liquidity=None) -> tuple[float | None, list, str]:
    """Prediction-market price used as the market column: the bid/ask mid only when both sides are quoted, the
    spread is at most MKT_MAX_SPREAD and (where reported) liquidity is at least POLY_MIN_LIQ; otherwise None with a
    flag. The last trade is never used as a price (it can be days old); it is kept in the note."""
    def f(x):
        try:
            return None if x in (None, "") else float(x)
        except (TypeError, ValueError):
            return None
    b, a, lq = f(bid), f(ask), f(liquidity)
    txt = f"bid {bid} ask {ask} last {last}" + (f" liquidity ${lq:,.0f}" if lq is not None else "")
    if b is None or a is None or a <= 0 or a < b or b <= 0:
        return None, ["market_one_sided"], txt
    if a - b > MKT_MAX_SPREAD + 1e-9:
        return None, [f"market_wide_spread:{a - b:.2f}"], txt
    if lq is not None and lq < POLY_MIN_LIQ:
        return None, ["market_thin"], txt
    return 0.5 * (a + b), [], txt


# ------------------------------------------------------------------ the models applied to one event

def topline_prob(day: pd.Timestamp, start: pd.Timestamp | None = None) -> float:
    """P(TGTX's subQ phase-3 topline falls in (start, day]) under a uniform date on TOPLINE_WINDOW (stated
    assumption: the company guides 'year-end 2026 / first quarter 2027'; no dated announcement)."""
    lo, hi = (pd.Timestamp(x) for x in TOPLINE_WINDOW)
    a = lo if start is None else max(lo, pd.Timestamp(start))
    return float(np.clip((pd.Timestamp(day) - a).days / (hi - lo).days, 0, 1))


def move_rows(ctx, ev: dict, out: list):
    """Model vs market move distribution over W for one event."""
    nm, key = ev["name"], ev["key"]
    st = ctx["std"]
    fl = [f for f in ev["flags"].split(";") if f]
    stale = ctx.get("stale", {}).get(nm)
    if stale is not None:
        fl.append(f"stale_bars:{stale}")
    sc = ctx.get("scale") or {"kind": "p0", "beta": ctx["beta"]}
    if sc.get("kind") == "c3b" and ctx.get("idio_stale"):
        fl.append(f"idio_stale:{ctx['idio_stale']}")       # A11: a factor's last bar is before the base session
    sd_now = float(st["sd"][nm].iloc[-1]) if nm in st["sd"].columns else np.nan
    sdl_now = float(st["sdl"][nm].iloc[-1]) if nm in st["sdl"].columns else np.nan
    if not np.isfinite(sdl_now) or sdl_now <= 0:
        sdl_now = sd_now
    if not np.isfinite(sd_now):
        out.append(row(ctx, "events.move", key, "R_q50", None, flags=fl + ["no_vol_history"], maps_to=nm,
                       exit_day=ev["react"]))
        return
    ch = ev.get("chain") or {}
    expiry = ch.get("expiry")
    if expiry is None:     # no chain: W ends at the reaction session
        expiry = ev["react"]
        fl.append(f"no_chain:{ch.get('error', 'fetch_failed')}")
    nW = sessions_to(ctx, expiry)                     # sessions after t_b through expiry
    if nW > VALIDATED_NW_MAX:
        fl.append(f"beyond_validated_horizon:nW={nW}")
    if nm == "TGTX":
        p_in = topline_prob(pd.Timestamp(expiry), ctx["t_b"])
        fl.append("readout_not_modelled")
    eb = ctx["live_w"].get(nm, {"n": 0, "w": 0.0, "ess": float(K0_LIVE), "w_dl": None})
    own = ctx["zown"].get(nm)
    zp = ZPred(own, ctx["zpool"], eb["w"], ctx["zpool_grid"])
    rng = np.random.default_rng(SEED + sum(map(ord, key)))
    beta, phi = ctx["beta"], ctx["phi"]
    sd_i_now, sdl_i_now = (ctx.get("idio_now") or {}).get(nm, (np.nan, np.nan))
    idio_fb = sc.get("kind") == "c3b" and not idio_ok(sd_i_now, sdl_i_now)
    # reaction scale now (A11: C3b in production; the total sds with the same g1, g2 when an idio sd is unusable)
    s_ev = scale_now(sd_now, sdl_now, sc, sd_i_now=sd_i_now, sdl_i_now=sdl_i_now)
    e_name = ctx["e_per"].get(nm)
    e_src = "own"
    if e_name is None or len(e_name) < 250:
        e_name, e_src = ctx["e_pool"], "pool"
    # non-event daily sd j sessions ahead: GJR-style reversion from sd63 toward sd252 with the production persistence
    sig_j = nonevent_scale_path(sd_now, sdl_now, phi, max(nW - 1, 0))
    x_ev, x_non, comp = window_draws(rng, zp, s_ev, sig_j, e_name, N_SIM, unit_e=(WINDOW_VARIANT == "unit"))
    x = window_logret(WINDOW_VARIANT, x_ev, x_non, comp, nW, ctx["r_f"] + ERP)
    R = np.expm1(x)
    qm = {q: float(np.quantile(R, q)) for q in QS}
    absR = float(np.abs(R).mean())
    abs_ev = float(np.abs(np.expm1(x_ev)).mean())
    # A11 challenger: A10's production scale C1 with its own mixture, the same seed and non-event machinery, in
    # `other` (so `other` is what A10's code would have published as the model)
    q0, absR0, chal = {q: None for q in QS}, None, ctx.get("c1")
    if chal is not None:
        zp0 = ZPred(chal["zown"].get(nm), chal["zpool"], chal["live_w"].get(nm, {"w": 0.0})["w"], chal["zpool_grid"])
        rng0 = np.random.default_rng(SEED + sum(map(ord, key)))
        xe0, xn0, c0_ = window_draws(rng0, zp0, scale_now(sd_now, sdl_now, chal["scale"]), sig_j, e_name, N_SIM,
                                     unit_e=(WINDOW_VARIANT == "unit"))
        R0 = np.expm1(window_logret(WINDOW_VARIANT, xe0, xn0, c0_, nW, ctx["r_f"] + ERP))
        q0, absR0 = {q: float(np.quantile(R0, q)) for q in QS}, float(np.abs(R0).mean())
    if stale is not None:              # the model would start from an older close than the declared base session
        qm, absR, abs_ev = {q: None for q in QS}, None, None
        q0, absR0 = {q: None for q in QS}, None
    mk = ev.get("mkt")
    mflags = list(fl) + [f"e_{e_src}"]
    if mk is not None:
        mflags += mk["flags"]
        c0 = ctx["close"].get(nm, np.nan)
        if (np.isfinite(c0) and c0 > 0 and abs(mk["S0"] / c0 - 1) > SPOT_MAX_OFF
                and not any(f.startswith("spot_mismatch") for f in mflags)):
            mflags.append(f"spot_mismatch:{mk['S0'] / c0 - 1:+.3f}")
    else:
        mflags.append(f"market_unavailable:{ch.get('error') or 'no_chain'}")
    use_q = mk is not None and mk["valid"]
    meth = f"rn_smile:{pd.Timestamp(expiry):%Y-%m-%d}"
    note = (f"report {ev['report']:%Y-%m-%d} {ev['timing'] or 'untimed'} ({ev['source']}); reaction "
            f"{ev['react']:%Y-%m-%d}; W = close {ctx['t_b']:%Y-%m-%d} .. close {pd.Timestamp(expiry):%Y-%m-%d} "
            f"({nW} sessions); sd63 {sd_now:.4f} sd252 {sdl_now:.4f} event scale {s_ev:.4f}; n_own {eb['n']} "
            f"w {eb['w']:.2f}")
    if sc.get("kind") == "c3b":
        note += (f"; reaction scale C3b (idiosyncratic to SPY+SMH) g1 {sc['g1']:.3f} g2 {sc['g2']:.3f}; "
                 + (f"idio sd63/sd252 {sd_i_now:.4f}/{sdl_i_now:.4f}" if not idio_fb else
                    "idio_fallback: an idiosyncratic sd is missing or non-positive, the total sds are used"))
    if stale is not None:
        note += f"; model blank: last close {stale} is before the base session {ctx['t_b']:%Y-%m-%d}"
    if nm == "TGTX":
        note += (f"; subQ phase-3 topline NOT in the model: P(it lands inside W) = {p_in:.2f} under the uniform-"
                 f"timing assumption ({TOPLINE_WINDOW[0]}..{TOPLINE_WINDOW[1]}); the market prices that jump")
    if mk is not None:
        sv = mk["svi"]
        note += (f"; Q: SVI n={sv['n']} iv_rmse={mk['iv_rmse']:.3f} atm_vol={mk['atm_vol']:.2f} S0={mk['S0']:.2f} "
                 f"base {mk['base']:.2f} (market returns measured from the base close, like the model's) "
                 f"quotes {ch.get('source')} {quote_time(ch.get('underlying'), ch.get('fetched')):%m-%d %H:%M}; "
                 f"quoted R {sv['R_lo']:+.3f}..{sv['R_hi']:+.3f} (Q below/above {sv['F_lo']:.3f}/{1 - sv['F_hi']:.3f}); "
                 f"near-money bid share {sv['bid_share_near_money']:.2f}, OTM puts/calls within 1 ATM sd "
                 f"{sv['n_put_near']}/{sv['n_call_near']}")
        if not mk["valid"]:
            why = [w for w, ok in (("quotes blanked (chain_quotes_zeroed)", mk["zeroed"]),
                                   ("smile not two-sided around the money", not mk["two_sided"]),
                                   ("smile_poor", "smile_poor" in mk["flags"]),
                                   (f"negative RN mass {sv['neg_in']:.3f} inside the quotes", "rn_neg_density" in mk["flags"]),
                                   ("parity spot more than 3% from the base close (spot_mismatch)",
                                    any(str(f).startswith("spot_mismatch") for f in mk["flags"])))
                   if ok]
            note += "; market blank: " + ", ".join(why)
        elif not mk["atm_in_quotes"]:
            note += "; market E|R| blank: K = base lies outside the quoted strikes (an extrapolated number)"
    else:
        note += f"; market blank: no usable chain ({ch.get('error') or 'no_chain'})"
    res_R = (f"R = official close on exit_day {pd.Timestamp(expiry):%Y-%m-%d} / official close on {ctx['t_b']:%Y-%m-%d} "
             "- 1 (primary-exchange closes as in the run bars; split-adjusted, dividends excluded); no rounding")
    common = dict(exit_day=expiry, maps_to=nm, engine="ebmix_boot")
    for q in QS:
        mq = mk["q"][q] if use_q else None
        qnote = note
        if use_q and mq is None:
            qnote += (f"; market q{int(q * 100):02d} not published: it lies outside the quoted strikes "
                      "(an extrapolated number, methods B6)")
        out.append(row(ctx, "events.move", key, f"R_q{int(q * 100):02d}", qm[q], mq, unit="return",
                       method=meth if mq is not None else "none", flags=mflags, note=qnote,
                       resolves=res_R + f"; quantile row: pinball loss at level {q:.2f} (and PIT)",
                       other=q0[q], other_name=OTHER_NAME, **common))
    e_mk = mk["E_absR"] if (use_q and mk["E_absR"] is not None) else None
    out.append(row(ctx, "events.move", key, "E_absR", absR, e_mk, unit="return",
                   method=meth if e_mk is not None else "none", flags=mflags,
                   note="mean |R| over W; market = E_Q|R| = straddle at K = base close priced off the fitted smile",
                   resolves="|R| with " + res_R + "; point forecast of |R| (squared error)",
                   other=absR0, other_name=OTHER_NAME, **common))
    st_ok = mk is not None and np.isfinite(mk["straddle"])
    out.append(row(ctx, "events.move", key, "straddle_move", absR, mk["straddle"] if st_ok else None, unit="return",
                   method=f"straddle:{pd.Timestamp(expiry):%Y-%m-%d}" if st_ok else "none",
                   flags=mflags + ["same_model_as:E_absR"],
                   note=(f"model E|R| over W vs (call+put mid at K={mk['K_straddle']:g})/S0, the same window"
                         if st_ok else "no straddle"),
                   resolves="|R| with " + res_R + "; point forecast of |R| (squared error)",
                   other=absR0, other_name=OTHER_NAME, **common))
    out.append(row(ctx, "events.move", key, "E_abs_event_day", abs_ev, None, unit="return", flags=fl,
                   note=("model mean |reaction-session return|; no market counterpart yet (the straddle also prices "
                         "the window's non-event sessions; compare it with E_absR / straddle_move, not with this)"),
                   exit_day=ev["react"], maps_to=nm, engine="ebmix", no_score="diagnostic"))
    # A10 decomposition (never scored): which part of W carries the move, next to the market's term structure. The
    # market's non-event vol is the exits' pre-event ATM IV (the run's wide file: iv_h, else iv_last, iv_front, else
    # b0_sigma when its expiry is before the event), and its
    # event sd is sqrt((straddle sqrt(pi/2))^2 - iv^2 (nW - 1)/252), a normal approximation (blank when negative).
    if stale is None:
        n_non = max(nW - 1, 0)
        x_n = x_non - comp + (ctx["r_f"] + ERP) * n_non / 252.0
        v_ev, v_non = float(np.var(x_ev)), float(np.var(x_non))
        iv_pre, iv_src = (ctx.get("iv_pre") or {}).get(nm, (None, ""))
        st_mk = mk["straddle"] if (mk is not None and np.isfinite(mk["straddle"])) else None
        mk_ev = None
        if iv_pre is not None and st_mk is not None:
            v = (st_mk * math.sqrt(math.pi / 2)) ** 2 - iv_pre ** 2 * n_non / 252.0
            mk_ev = math.sqrt(v) if v > 0 else None
        dnote = (f"W = {nW} sessions: 1 reaction session + {n_non} non-event sessions; market non-event vol = the "
                 f"exits' pre-event ATM IV (wide file {iv_src or 'none'}), not the event expiry")
        out.append(row(ctx, "events.move", key, "E_absR_nonevent_part", float(np.abs(np.expm1(x_n)).mean()), None,
                       unit="return", flags=fl, note="model mean |R| of the non-event sessions of W alone; " + dnote,
                       exit_day=expiry, maps_to=nm, engine="boot_gjr", no_score="decomposition"))
        out.append(row(ctx, "events.move", key, "event_share_of_logvar", v_ev / max(v_ev + v_non, 1e-12), None,
                       unit="fraction", flags=fl, note="share of the model's window log-variance from the reaction session; "
                       + dnote, exit_day=expiry, maps_to=nm, engine="ebmix_boot", no_score="decomposition"))
        out.append(row(ctx, "events.move", key, "nonevent_vol_ann", math.sqrt(v_non / max(n_non, 1) * 252), iv_pre,
                       unit="level", method=f"exits_wide:{iv_src}" if iv_pre is not None else "none", flags=fl,
                       note="annualized vol of the model's non-event sessions vs the market's pre-event ATM IV; " + dnote,
                       exit_day=expiry, maps_to=nm, engine="boot_gjr", no_score="decomposition"))
        out.append(row(ctx, "events.move", key, "event_sd_log", math.sqrt(v_ev), mk_ev, unit="return",
                       method="straddle_minus_pre_event_iv" if mk_ev is not None else "none", flags=fl,
                       note=("sd of the reaction-session log return: model vs the term-structure split of the market, "
                             "sqrt((straddle sqrt(pi/2))^2 - iv^2 (nW - 1)/252), a normal approximation that also "
                             "ignores the term-structure shape between the IV's expiry and the event expiry (blank "
                             "when negative); " + dnote),
                       exit_day=expiry, maps_to=nm, engine="ebmix", no_score="decomposition"))
    out.append(row(ctx, "events.move", key, "shrink_w", eb["w"], None, unit="level", flags=fl,
                   note=(f"weight on own reactions w = n/(n+{K0_LIVE}) (n={eb['n']}; k0 chosen by walk-forward log "
                         f"score); in-sample DL weight {eb.get('w_dl') if eb.get('w_dl') is None else round(eb['w_dl'], 3)} "
                         f"(tau2={ctx['eb']['tau2']:.3f}, kappa={ctx['eb']['kappa']:.2f}); "
                         f"{scale_text(sc, ctx['beta'], (ctx.get('c1') or {}).get('scale'))}"),
                   exit_day=ev["react"], maps_to=nm, engine="eb_dl", no_score="model_parameter"))
    out.append(row(ctx, "events.move", key, "ess", eb["ess"], None, unit="level", flags=fl,
                   note=f"effective sample size = n_own + k0 (k0={K0_LIVE} pooled-prior events; pool {ctx['n_pool']} reactions)",
                   exit_day=ev["react"], maps_to=nm, engine="eb_dl", no_score="model_parameter"))
    ev["model_R"] = R
    ctx["stats"]["move_events"] += 1


def tukey_clip(s) -> tuple[np.ndarray, int]:
    """A name's own EPS surprises clipped at Tukey's fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR): a one-off item (ORCL
    FQ2-26: +51% on the Ampere gain) must not set the tail of the next report's surprise. Returns (clipped, n clipped)."""
    s = np.asarray(s, float)
    if len(s) < 4:
        return s, 0
    q1, q3 = np.percentile(s, [25, 75])
    c = np.clip(s, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    return c, int(np.sum(c != s))


def apply_cons_fallback(cons: dict, fallbacks: dict | None = None) -> dict:
    """Fill each name's missing revenue / EPS consensus from CONS_FALLBACK (sourced, dated values; in place) and
    record the source (fallback) and, from A10, which fields came from it (fallback_keys), so a ladder row can say
    when its revenue consensus is an UNVERIFIED fallback (ladder_context)."""
    for nm, fb in (CONS_FALLBACK if fallbacks is None else fallbacks).items():
        rec = cons.setdefault(nm, {})
        if not rec.get("rev") or not rec.get("eps"):
            filled = [k for k in fb if k != "src" and not rec.get(k)]
            rec.update({k: fb[k] for k in filled}, fallback=fb["src"], fallback_keys=filled)
    return cons


def ladder_context(nm: str, report: pd.Timestamp, cons: dict, c_rev: float, mu_s: float) -> tuple[list, str]:
    """A10 (EV-6): flags and note text for a Kalshi revenue-ladder row. The rows keep A6's treatment (scored,
    low_confidence); they say that the base-rate normal is centred on consensus x (1 + mu) and is not conditioned
    on the company's guide range (flag not_guide_conditioned), where consensus sits in that range and the model's
    median, and flag consensus_unverified when the revenue consensus is a fallback source marked UNVERIFIED."""
    fl = ["not_guide_conditioned"]
    fb_keys = cons.get("fallback_keys", ["rev"] if cons.get("fallback") else [])
    if cons.get("fallback") and "rev" in fb_keys and "UNVERIFIED" in str(cons["fallback"]).upper():
        fl.append("consensus_unverified")
    med = c_rev * (1 + mu_s)
    txt = f"model median ${med / 1e9:.3f}B (consensus x (1 + mu), mu = {mu_s:+.4f})"
    g = REV_GUIDE.get(nm)
    if g is not None and abs((pd.Timestamp(g[0]) - pd.Timestamp(report)).days) <= 10:
        lo, hi = g[1] * (1 + g[2]), g[1] * (1 + g[3])
        txt = (f"consensus ${c_rev / 1e9:.3f}B sits at {(c_rev - lo) / (hi - lo):.2f} of the company's guide range "
               f"${lo / 1e9:.3f}-{hi / 1e9:.3f}B (midpoint ${(lo + hi) / 2e9:.3f}B; {g[4]}); " + txt)
    else:
        txt = "the company's guide range for this quarter is not in the inputs; " + txt
    return fl, txt + "; not conditioned on the guide range: do not read the gap to the market as edge"


def beat_rows(ctx, ev: dict, out: list):
    nm, key = ev["name"], ev["key"]
    fl = [f for f in ev["flags"].split(";") if f]
    eh = ctx["eps"]
    a, b = ctx["bb"]
    h = eh[(eh["ticker"] == nm) & (eh["report_date"] <= FIT_END)]
    k, n = int(h["beat"].sum()), len(h)
    p_eps = bb_posterior(k, n, a, b)
    ev["p_eps"] = p_eps
    exit_day = ev["report"]
    pm = ctx["poly"].get(nm)
    cons = ctx["cons"].get(nm) or {}
    c_rh = ctx["rh_est"].get(nm)
    c_y = (((cons.get("eps") or {}).get("0q") or {}).get("avg"))
    note = f"RH EPS history {k}/{n} beats (2021-12..2026-11); BB EB a={a:.2f} b={b:.2f}"
    if cons.get("fallback"):
        fl = fl + ["consensus_fallback"]
        note += f"; consensus fallback: {cons['fallback']}"
    if c_rh is not None:
        note += f"; RH est {c_rh:g}"
    if c_y is not None:
        note += f"; Yahoo 0q EPS avg {c_y:g}"
    ns_date = "report_date_not_confirmed" if date_unfixed(fl) else ""
    out.append(row(ctx, "events.beat", key, "eps_beat_consensus", p_eps, None, engine="bb_eb", flags=fl,
                   note=note + " (the primary EPS row)",
                   resolves=("Robinhood's earnings record for this report (robinhood.com stock page, the source of the "
                             "beat history): non-GAAP eps.actual > eps.estimate as shown after the report (the "
                             "consensus at the report, not this run's); equal = No"),
                   no_score=ns_date, exit_day=exit_day, maps_to=nm))
    # line contracts and the whisper: relative-surprise mixture (own weight n/(n+a+b)) vs the universe, centred on
    # the provider the surprise history is measured against (Robinhood); Yahoo only when RH has no estimate
    s_own, n_clip = tukey_clip(h["s"].to_numpy())
    w_own = n / (n + a + b)

    def p_gt(line, c):
        sL = (line - c) / max(abs(c), 0.05)
        sf_pool = float(1 - ctx["s_pool_kde"].cdf(sL)[0])
        sf_own = float(1 - KDE(s_own).cdf(sL)[0]) if n >= 4 else sf_pool
        sf0_pool = float(1 - ctx["s_pool_kde"].cdf(0.0)[0])
        sf0_own = float(1 - KDE(s_own).cdf(0.0)[0]) if n >= 4 else sf0_pool
        mix, mix0 = w_own * sf_own + (1 - w_own) * sf_pool, w_own * sf0_own + (1 - w_own) * sf0_pool
        # rescale so that P(S > 0) equals the beta-binomial posterior (continuous and monotone in the line)
        if sL >= 0:
            return float(np.clip(mix * p_eps / max(mix0, 1e-6), 0, 1))
        return float(np.clip(1 - (1 - mix) * (1 - p_eps) / max(1 - mix0, 1e-6), 0, 1))
    c_line = c_rh if c_rh is not None else c_y
    cfl = ["consensus_rh" if c_rh is not None else "consensus_yahoo_fallback"]
    if c_rh is not None and c_y is not None and abs(c_y / c_rh - 1) > 0.02:
        cfl.append(f"consensus_provider_gap:{c_y / c_rh - 1:+.3f}")
    clip_txt = f"; {n_clip} own surprise(s) clipped at Tukey's fences" if n_clip else ""
    if pm and pm.get("line") is not None and nm != "MU":
        end = pd.Timestamp(pm["end"]).tz_localize(None) if pm.get("end") else None
        if end is not None and abs((end.normalize() - ev["report"]).days) <= 10 and c_line is not None:
            mid, mfl, mtxt = usable_mid(pm.get("bid"), pm.get("ask"), pm.get("last"), pm.get("liquidity"))
            out.append(row(ctx, "events.beat", key, f"eps_gt_{pm['line']:g}", p_gt(pm["line"], c_line), mid,
                           engine="bb_eb_surprise_mix", method=f"polymarket:{pm['event_id']}/Yes" if mid is not None else "none",
                           flags=fl + cfl + mfl,
                           note=(f"Polymarket non-GAAP EPS > ${pm['line']:g}; {mtxt}"
                                 + ("" if mid is not None else " (no usable price: market column blank)")
                                 + f"; centre {c_line:g} ({'RH' if c_rh is not None else 'Yahoo'}){clip_txt}"),
                           resolves=(f"per the rules of Polymarket market {pm.get('market_id')} (event {pm['event_id']}): "
                                     f"non-GAAP EPS for the quarter above ${pm['line']:g} = Yes, as the contract defines "
                                     "(source, rounding and ties as stated in its rules)"),
                           no_score=ns_date, exit_day=exit_day, maps_to=nm))
    wh = ctx["whisper"].get(nm)
    if wh and wh.get("status") == "ok" and c_line is not None:
        ev["p_whisper"] = p_gt(wh["whisper"], c_line)
        out.append(row(ctx, "events.beat", key, "eps_beat_whisper", ev["p_whisper"], None,
                       engine="bb_eb_surprise_mix", flags=fl + cfl,
                       note=f"Earnings Whispers whisper {wh['whisper']:g} vs centre {c_line:g} ({wh['url']}){clip_txt}",
                       resolves=(f"Robinhood's non-GAAP eps.actual for this report > {wh['whisper']:g}, the Earnings "
                                 "Whispers whisper fixed at this run; equal = No"),
                       no_score=ns_date, exit_day=exit_day, maps_to=nm))
    else:
        ev["p_whisper"] = None
        why = (wh or {}).get("status", f"not fetched (> {WHISPER_NEAR} sessions)")
        out.append(row(ctx, "events.beat", key, "eps_beat_whisper", None, None, engine="none",
                       flags=fl + ["whisper_unavailable"], note=f"n/a: Earnings Whispers: {why}",
                       exit_day=exit_day, maps_to=nm))
    # revenue
    if nm == "MU":
        return            # MU's revenue rows come from its own-guide model (mu_rows)
    kr, nr, src = REV_HIST.get(nm, (0, 0, ""))
    a0, b0 = ctx["rev_prior"]
    p_rev = bb_posterior(kr, nr, a0, b0)
    c_rev = (((cons.get("rev") or {}).get("0q") or {}).get("avg"))
    c_rev_src = (f"the fallback consensus ({cons['fallback']})" if cons.get("fallback")
                 else "the Yahoo 0q revenue average at this run")
    rnote = f"prior Beta({a0:.1f},{b0:.1f}) mean {a0 / (a0 + b0):.3f}" + (f"; name {kr}/{nr} ({src})" if nr else "")
    if c_rev:
        rnote += f"; revenue consensus ${c_rev / 1e9:.3f}B: {c_rev_src}"
    rfl = fl + (["base_rate_only"] if not nr else ["name_history_unverified"]) + (["low_confidence"] if nr < 8 else [])
    rnote += ("; low confidence: a base rate on fewer than 8 own reports that ignores where consensus sits in the "
              "company's guide range" if nr < 8 else "")
    out.append(row(ctx, "events.beat", key, "rev_beat_consensus", p_rev, None, engine="bb_prior", flags=rfl,
                   note=rnote + ("; the base rate is for beating the consensus at the report, applied to the threshold "
                                 "fixed at this run" if c_rev else ""),
                   resolves=(f"total revenue as printed in the company's earnings release (8-K Ex. 99.1, SEC EDGAR) > "
                             f"${c_rev / 1e9:.3f}B ({c_rev_src}), fixed; compared in $ "
                             "millions as printed; equal = No" if c_rev else ""),
                   no_score=[ns_date] + ([] if c_rev else ["threshold_not_fixed"]), exit_day=exit_day, maps_to=nm))
    kl = (ctx["kalshi"].get(nm) or {}).get("markets") or []
    if kl and c_rev:
        sig, sig_src = REV_SD_NAME.get(nm, (REV_SURPRISE_SD, "default assumption"))
        mu_s = sig * float(ndtri(min(max(p_rev, 1e-4), 1 - 1e-4)))
        sig_tag = f"{sig * 100:g}pct"
        lfl, lnote = ladder_context(nm, ev["report"], cons, c_rev, mu_s)
        for m in kl:
            exp_t = pd.Timestamp(m["expected"]).tz_localize(None) if m.get("expected") else None
            if exp_t is None or abs((exp_t.normalize() - ev["report"]).days) > 10:
                continue
            sx = m["strike"] / c_rev - 1
            pmod = float(ndtr((mu_s - sx) / sig))
            mid, mfl, mtxt = usable_mid(m["bid"], m["ask"], m["last"])
            out.append(row(ctx, "events.beat", key, f"rev_gt_{m['strike'] / 1e9:.2f}B", pmod, mid,
                           engine=f"bb_prior_normal{sig_tag}", method=f"kalshi:{m['ticker']}" if mid is not None else "none",
                           flags=rfl + [f"assumed_surprise_sd_{sig_tag}"] + lfl + mfl,
                           note=(f"Kalshi {mtxt}; strike/consensus-1 = {sx:+.4f}; "
                                 f"S = actual/consensus-1 ~ N(mu, {sig:.3f}) with P(S>0) = P(rev beat) = {p_rev:.3f} "
                                 f"(sd: {sig_src}); {lnote}"),
                           resolves=(f"per the rules of Kalshi market {m['ticker']}: total revenue above "
                                     f"${m['strike'] / 1e9:.2f}B = Yes, as the contract defines (source and ties as "
                                     "stated in its rules)"),
                           no_score=ns_date, exit_day=exit_day, maps_to=nm))


def mu_rows(ctx, ev: dict, out: list) -> dict:
    """Micron FQ1-27 report: FQ1 revenue vs consensus / guide, FQ1 EPS line, the owner's Dec-18 buy rule (FQ2
    revenue guide > $61.5B AND EPS beats the whisper) and the kill test (FQ2 revenue guide <= $61.5B
    OR non-GAAP GM guide < 86.25%). The three guide predictives are widened by their real-time inflation."""
    key, nm = ev["key"], "MU"
    rng = np.random.default_rng(SEED + 17)
    gi = ctx["guide_infl"]
    c_lr, c_2p, c_gm = gi["lr"]["infl"], gi["rev2p"]["infl"], gi["gm"]["infl"]
    cons = ctx["cons"].get("MU") or {}
    rev = cons.get("rev") or {}
    c1 = (rev.get("0q") or {}).get("avg")
    c2 = (rev.get("+1q") or {}).get("avg")
    yahoo_ok = not cons.get("fallback")
    c1, c1_src = (c1 / 1e9, f"Yahoo 0q revenue avg at origin ({(rev.get('0q') or {}).get('numberOfAnalysts')} ests)") \
        if (c1 and yahoo_ok) else MU_C1_FALLBACK
    c2, c2_src = (c2 / 1e9, f"Yahoo +1q revenue avg at origin ({(rev.get('+1q') or {}).get('numberOfAnalysts')} ests)") \
        if (c2 and yahoo_ok) else MU_C2_FALLBACK
    fl = [f for f in ev["flags"].split(";") if f]
    rep = pd.Timestamp(MU_FQ1["report"])
    base = dict(exit_day=rep, maps_to=nm, no_score="report_date_not_confirmed" if date_unfixed(fl) else "")
    src_rel = "Micron's FQ1-27 earnings release (8-K Ex. 99.1, SEC EDGAR CIK 723125)"
    res_rev = (lambda x: f"FQ1-27 total revenue as printed in {src_rel} > ${x:.3f}B, compared in $ millions as printed; "
                         "equal = No")
    res_out = (f"the FQ2-27 'Business Outlook' table of {src_rel}: the midpoint as printed (a range 'X +/- Y' resolves "
               "on X)")
    H = pd.DataFrame(MU_HIST, columns=["q", "g", "half", "a", "gmg", "gma", "eg", "eh", "ea"])
    rt = (lambda m: f"real-time 90% coverage {gi[m]['cov90_unwidened']:.2f} unwidened (n={gi[m]['n_realtime']}) -> "
                    f"{gi[m]['cov90_widened']:.2f} at scale x{gi[m]['infl']:g}")
    # FQ1 revenue: two-part own-guide model
    tp = TwoPart(H["a"] / H["g"] - 1, -MU_FQ1["rev_half"] / MU_FQ1["rev_mid"], infl=c_2p)
    x1 = c1 / MU_FQ1["rev_mid"] - 1
    p_c1 = float(1 - tp.cdf(x1)[0])
    p_g1 = float(1 - tp.cdf(0.0)[0])
    A = MU_FQ1["rev_mid"] * (1 + tp.sample(rng, 200000))
    src1 = f"14 quarters actual/guide-mid (MU 8-K ex99.1, beats {tp.k}/{tp.n}); {rt('rev2p')}; {MU_FQ1['src']}"
    out.append(row(ctx, "events.mu", key, "fq1_rev_gt_consensus", p_c1, None, engine="mu_guide_2part", flags=fl,
                   note=f"FQ1-27 revenue > ${c1:.3f}B ({c1_src}, fixed at this run); {src1}", resolves=res_rev(c1),
                   **base))
    out.append(row(ctx, "events.mu", key, "fq1_rev_gt_guide_mid_61.5B", p_g1, None, engine="mu_guide_2part",
                   flags=fl, note=(f"FQ1-27 revenue > $61.5B (own guide midpoint); P(beat) = (k+1)/(n+2), which the "
                                   f"scale widening does not change; {src1}"), resolves=res_rev(61.5), **base))
    for q in QS:
        out.append(row(ctx, "events.mu", key, f"fq1_rev_q{int(q * 100):02d}", float(np.quantile(A, q)), None,
                       unit="usd_bn", engine="mu_guide_2part", flags=fl, note="FQ1-27 revenue predictive ($B)",
                       resolves=f"FQ1-27 total revenue ($B) as printed in {src_rel}; quantile row: pinball loss", **base))
    kl = (ctx["kalshi"].get("MU") or {}).get("markets") or []
    for m in kl:
        exp_t = pd.Timestamp(m["expected"]).tz_localize(None) if m.get("expected") else None
        if exp_t is None or abs((exp_t.normalize() - rep).days) > 10:
            continue
        mid, mfl, mtxt = usable_mid(m["bid"], m["ask"], m["last"])
        out.append(row(ctx, "events.mu", key, f"fq1_rev_gt_{m['strike'] / 1e9:.2f}B",
                       float(1 - tp.cdf(m["strike"] / 1e9 / MU_FQ1["rev_mid"] - 1)[0]), mid, engine="mu_guide_2part",
                       method=f"kalshi:{m['ticker']}" if mid is not None else "none", flags=fl + mfl,
                       note=f"Kalshi {mtxt}",
                       resolves=(f"per the rules of Kalshi market {m['ticker']}: total revenue above "
                                 f"${m['strike'] / 1e9:.2f}B = Yes, as the contract defines (source and ties as stated "
                                 "in its rules)"), **base))
    # FQ1 EPS vs the Polymarket line (non-GAAP; beats in units of the guide half-range)
    eb = LogKDEBeat((H["ea"] - H["eg"]) / H["eh"])
    pm = ctx["poly"].get("MU")
    eps_line = None
    if pm and pm.get("line") is not None:
        hL = (pm["line"] - MU_FQ1["eps_mid"]) / MU_FQ1["eps_half"]
        mid, mfl, mtxt = usable_mid(pm.get("bid"), pm.get("ask"), pm.get("last"), pm.get("liquidity"))
        eps_line = {"line": pm["line"], "p": eb.sf(hL), "mid": mid, "market_flags": mfl}
        out.append(row(ctx, "events.mu", key, f"fq1_eps_gt_{pm['line']:g}", eb.sf(hL), mid, engine="mu_eps_halfrange",
                       method=f"polymarket:{pm['event_id']}/Yes" if mid is not None else "none", flags=fl + mfl,
                       note=(f"non-GAAP EPS > ${pm['line']:g} = guide mid +{hL:.2f} half-ranges; EPS >= mid {eb.k}/{eb.n}; "
                             f"Polymarket {mtxt}"),
                       resolves=(f"per the rules of Polymarket market {pm.get('market_id')} (event {pm['event_id']}): "
                                 f"non-GAAP EPS above ${pm['line']:g} = Yes, as the contract defines (source, rounding "
                                 "and ties as stated in its rules)"), **base))
    c_eps = ctx["rh_est"].get("MU")
    if c_eps is not None:
        hC = (c_eps - MU_FQ1["eps_mid"]) / MU_FQ1["eps_half"]
        p_eps, p_x = ev.get("p_eps"), eb.sf(hC)
        out.append(row(ctx, "events.mu", key, f"fq1_eps_gt_rh_est_{c_eps:g}", p_x, None, engine="mu_eps_halfrange",
                       flags=fl + ["secondary_cross_check"],
                       note=(f"non-GAAP EPS > RH estimate {c_eps:g}: resolves like eps_beat_consensus, the PRIMARY row "
                             f"({p_eps:.3f}: MU's RH beat record shrunk to the universe rate); this guide-history cross-check "
                             f"({eb.k}/{eb.n} reports at or above the guide midpoint; the estimate sits {hC:+.2f} half-ranges "
                             f"from it) is {'higher' if p_x > p_eps else 'lower'} by {abs(p_x - p_eps):.3f}; the gap is "
                             "disagreement between two models of the same event, not extra information"
                             if p_eps is not None else
                             f"non-GAAP EPS > RH estimate {c_eps:g} (guide-history model; cross-check of eps_beat_consensus)"),
                       **dict(base, no_score=[base["no_score"], "secondary_duplicate"])))
    # FQ2 guide: log(guide mid / consensus) ~ t predictive from MU's 10 documented guides, widened in real time
    lr = np.array([math.log(g / c) for _, g, c, _, _ in MU_GUIDE_VS_CONS])
    tpd = t_predictive(lr, c_lr)
    xs = tpd.rvs(size=200000, random_state=rng)
    G2 = c2 * np.exp(xs)
    p_rev = float(np.mean(G2 > MU_KILL_REV))
    # GM guide: d log(1 - GM) on sequential guide growth g (14 transitions FQ4-23..FQ1-27)
    gg = np.array([h[1] for h in MU_HIST] + [MU_FQ1["rev_mid"]])
    gm = np.array([h[4] for h in MU_HIST] + [MU_FQ1["gm_mid"]]) / 100.0
    g_seq = np.diff(np.log(gg))
    d_l = np.diff(np.log(1 - gm))
    reg = ols_predictive(g_seq, d_l, c_gm)
    gnew = np.log(G2 / MU_FQ1["rev_mid"])
    d_new = reg["sample"](rng, gnew)
    GM2 = 100 * (1 - (1 - MU_FQ1["gm_mid"] / 100) * np.exp(d_new))
    GM2r = np.round(GM2 * 4) / 4                       # Micron guides GM in 0.25-0.5 pp steps
    p_gm = float(np.mean(GM2r >= MU_KILL_GM))
    p_both = float(np.mean((G2 > MU_KILL_REV) & (GM2r >= MU_KILL_GM)))
    srcg = (f"ln(guide/consensus) t9: mean {lr.mean():+.4f} sd {lr.std(ddof=1):.4f} (n={len(lr)}, 1 approx); "
            f"{rt('lr')}; FQ2 consensus ${c2:.2f}B ({c2_src})")
    srcm = (f"d ln(1-GM) = {reg['beta'][0]:+.3f} {reg['beta'][1]:+.3f} g + e (s={reg['s']:.3f}, n={len(g_seq)}); "
            f"{rt('gm')}; guide rounded to 0.25pp; mgmt 'FQ1 GM = FY27 floor' not in model")
    out.append(row(ctx, "events.mu", key, "fq2_rev_guide_mid_gt_61.5B", p_rev, None, engine="mu_guide_t",
                   flags=fl + ["owner_threshold", "owner_buy_rule_leg", "owner_kill_test_leg"],
                   note=("FQ2-27 revenue guide midpoint > $61.5B: leg 1 of the Dec-18 buy rule (with EPS > whisper) and "
                         f"the revenue leg of the kill test (fails if <= $61.5B); {srcg}"),
                   resolves=f"FQ2-27 revenue outlook from {res_out}: > $61.5B = Yes; $61.5B or less = No", **base))
    for q in QS:
        out.append(row(ctx, "events.mu", key, f"fq2_rev_guide_q{int(q * 100):02d}", float(np.quantile(G2, q)), None,
                       unit="usd_bn", engine="mu_guide_t", flags=fl, note="FQ2-27 revenue guide midpoint predictive ($B)",
                       resolves=f"FQ2-27 revenue outlook ($B) from {res_out}; quantile row: pinball loss", **base))
    out.append(row(ctx, "events.mu", key, "fq2_gm_guide_mid_ge_86.25", p_gm, None, engine="mu_gm_reg",
                   flags=fl + ["owner_threshold", "owner_kill_test_leg"],
                   note=("non-GAAP GM guide >= 86.25%: the GM leg of the kill test only (fails if < 86.25%); "
                         f"not part of the Dec-18 buy rule; {srcm}"),
                   resolves=(f"FQ2-27 non-GAAP gross-margin outlook from {res_out}: >= 86.25% = Yes (86.25% itself = "
                             "Yes); < 86.25% = No"), **base))
    for q in QS:
        out.append(row(ctx, "events.mu", key, f"fq2_gm_guide_q{int(q * 100):02d}", float(np.quantile(GM2, q)), None,
                       unit="pct", engine="mu_gm_reg", flags=fl, note="FQ2-27 non-GAAP GM guide predictive (%)",
                       resolves=f"FQ2-27 non-GAAP gross-margin outlook (%) from {res_out}; quantile row: pinball loss",
                       **base))
    out.append(row(ctx, "events.mu", key, "fq2_no_kill", p_both, None, engine="mu_guide_t+gm_reg",
                   flags=fl + ["owner_threshold", "owner_kill_test"],
                   note=("MU kill test passes: FQ2 revenue guide mid > $61.5B AND non-GAAP GM guide "
                         ">= 86.25% (joint from one simulation); NOT the Dec-18 buy rule (see dec18_buy_rule)"),
                   resolves=(f"both from {res_out}: FQ2-27 revenue midpoint > $61.5B AND non-GAAP gross-margin midpoint "
                             ">= 86.25% = Yes; otherwise No"), **base))
    # the owner's Dec-18 buy rule: revenue leg AND EPS > whisper; the whisper leg is n/a until a whisper is published
    p_wh = ev.get("p_whisper")
    if p_wh is None:
        out.append(row(ctx, "events.mu", key, "dec18_buy_rule", None, None, engine="none",
                       flags=fl + ["owner_buy_rule", "whisper_unavailable"],
                       note=(f"n/a: Dec-18 buy rule = FQ2 revenue guide mid > $61.5B (model {p_rev:.3f}) AND non-GAAP EPS "
                             "beats the Earnings Whispers whisper; no whisper is published yet, so the joint is not "
                             f"estimated (it is at most {p_rev:.3f}, the revenue leg)"), **base))
        p_buy = None
    else:
        p_buy = p_rev * p_wh
        out.append(row(ctx, "events.mu", key, "dec18_buy_rule", p_buy, None, engine="mu_guide_t*bb_eb_surprise_mix",
                       flags=fl + ["owner_buy_rule", "assumes_independence"],
                       note=(f"Dec-18 buy rule: P(revenue guide > $61.5B) {p_rev:.3f} x P(EPS > whisper) {p_wh:.3f} "
                             f"assuming independence; Frechet bounds [{max(0.0, p_rev + p_wh - 1):.3f}, "
                             f"{min(p_rev, p_wh):.3f}]"),
                       resolves=(f"FQ2-27 revenue outlook midpoint > $61.5B (from {res_out}) AND Robinhood's non-GAAP "
                                 "eps.actual for FQ1-27 > the Earnings Whispers whisper fixed at this run (equal = No)"),
                       **base))
    return {"c1": c1, "c2": c2, "p_c1": p_c1, "p_g1": p_g1, "p_rev": p_rev, "p_gm": p_gm, "p_both": p_both,
            "p_dec18_buy": p_buy, "p_whisper": p_wh,
            "guide_inflation": {m: gi[m]["infl"] for m in gi},
            "lr_mean": float(lr.mean()), "lr_sd": float(lr.std(ddof=1)),
            "reg": {k: v for k, v in reg.items() if k not in ("sample", "t_at")},
            "G2_q": {q: float(np.quantile(G2, q)) for q in QS}, "GM2_q": {q: float(np.quantile(GM2, q)) for q in QS},
            "A1_q": {q: float(np.quantile(A, q)) for q in QS}, "eps_line": eps_line}


def tgtx_rows(ctx, ev: dict, out: list) -> dict:
    """TGTX January prelim: Q4-2026 U.S. BRIUMVI vs $265M (prelim as printed: whole $M, '~$265M' = No) and the
    owner's January trigger (that AND a positive subcutaneous phase-3 readout; the readout leg is n/a)."""
    key, nm = ev["key"], "TGTX"
    rng = np.random.default_rng(SEED + 29)
    b = np.array([a / t - 1 for _, a, t, _, _ in TGTX_BEATS])
    tp = TwoPart(b, -0.03)
    mid = sum(TGTX["fy_guide"]) / 2 - TGTX["nine_month"]
    thr_print = TGTX["threshold"] + 0.5        # the prelim prints whole $M: Yes needs a print of $266M or more
    p = float(1 - tp.cdf(thr_print / mid - 1)[0])
    p_raw = float(1 - tp.cdf(TGTX["threshold"] / mid - 1)[0])
    A = mid * (1 + tp.sample(rng, 200000))
    fl = [f for f in ev["flags"].split(";") if f]
    base = dict(exit_day=ev["report"], maps_to=nm, no_score="report_date_not_confirmed" if date_unfixed(fl) else "")
    src = (f"implied Q4 = FY guide ${TGTX['fy_guide'][0]:.0f}-{TGTX['fy_guide'][1]:.0f}M - 9M ${TGTX['nine_month']}M "
           f"(mid ${mid:.1f}M); actual vs own target mid {', '.join(f'{x:+.1%}' for x in b)} (Q4-24, Q4-25, Q1-26*, Q2-26)")
    rule = ("Q4-2026 U.S. BRIUMVI net product revenue as printed in the first release (January prelim PR/8-K, "
            "else the Q4 PR ~2027-02-25): Yes only if the printed figure is above $265.0M; '~$265M', 'approximately "
            "$265M' or $265.0M resolves No (ties = No); a printed range resolves on its lower end; the 10-K figure is "
            "for audit only")
    out.append(row(ctx, "events.tgtx", key, "q4_us_briumvi_gt_265M", p, None, engine="tgtx_2part",
                   flags=fl + ["owner_threshold", "owner_buy_rule_leg", "small_sample_n4"],
                   note=(f"model P(value >= $265.5M) = {p:.3f} (the prelim rounds to whole $M; P(> $265.0M) = "
                         f"{p_raw:.3f}); {src}; {TGTX['src']}"), resolves=rule, **base))
    for q in QS:
        out.append(row(ctx, "events.tgtx", key, f"q4_us_briumvi_q{int(q * 100):02d}", float(np.quantile(A, q)), None,
                       unit="usd_m", engine="tgtx_2part", flags=fl,
                       note="predictive $M; Chartmill total-revenue consensus $294.5M (UNVERIFIED) implies U.S. ~$260-268M",
                       resolves=("Q4-2026 U.S. BRIUMVI net product revenue ($M) as first printed (January prelim PR/8-K, "
                                 "else the Q4 PR); a printed range resolves on its midpoint; quantile row: pinball loss"),
                       **base))
    p_t = topline_prob(ev["report"])
    out.append(row(ctx, "events.tgtx", key, "topline_by_prelim", p_t, None, engine="uniform_timing",
                   flags=fl + ["undated", "assumption_uniform_timing"],
                   note=(f"P(subcutaneous BRIUMVI phase-3 topline announced by the prelim {ev['report']:%Y-%m-%d}) under a "
                         f"uniform date on {TOPLINE_WINDOW[0]}..{TOPLINE_WINDOW[1]} (company: 'year-end 2026 / first "
                         "quarter 2027')"), **dict(base, no_score=[base["no_score"], "undated_assumption"])))
    out.append(row(ctx, "events.tgtx", key, "jan_trigger", None, None, engine="none",
                   flags=fl + ["owner_buy_rule", "readout_leg_na"],
                   note=("n/a: the January trigger (framework.md) = Q4 U.S. BRIUMVI > $265M AND a positive subcutaneous "
                         "phase-3 readout (PK non-inferiority, q8w/q12w vs IV) by the January release; no sourced base "
                         "rate exists for a positive readout, so the joint is not estimated; it is at most "
                         f"min(P(Q4 > $265M) {p:.3f}, P(topline by the prelim) {p_t:.2f}) = {min(p, p_t):.3f} under the "
                         "uniform-timing assumption"), **base))
    return {"mid": mid, "p": p, "p_gt_265.0": p_raw, "p_topline_by_prelim": p_t,
            "q": {q: float(np.quantile(A, q)) for q in QS}, "beats": b.tolist()}


def regulatory_rows(ctx, out: list):
    """TGTX regulatory / pipeline dates (facts_events.md 2.3, framework.md, the 2026-11-24 sBLA acceptance): none dated
    in the window."""
    end = ctx["win_end"]
    p = topline_prob(end)
    out.append(row(ctx, "events.reg", "TGTX:subq_ph3_topline", "topline_by_window_end", p, None,
                   engine="uniform_timing", flags=["undated", "assumption_uniform_timing"],
                   note=(f"P(TG announces subcutaneous BRIUMVI Ph3 topline by {end:%Y-%m-%d}) under a uniform date on "
                         f"{TOPLINE_WINDOW[0]}..{TOPLINE_WINDOW[1]} (company: 'year-end 2026 / first quarter 2027', "
                         "Q3-26 PR 2026-11-09)"),
                   resolves=(f"a TG Therapeutics press release or 8-K (ir.tgtherapeutics.com, SEC EDGAR CIK 1001316) dated "
                             f"on or before {end:%Y-%m-%d} (New York time) announcing topline results of the subcutaneous "
                             "BRIUMVI phase-3 trial = Yes; none by then = No"), exit_day=end, maps_to="TGTX"))
    out.append(row(ctx, "events.reg", "TGTX:fda", "fda_action_dated_in_window", None, None, engine="none",
                   flags=["no_dated_fda_action"],
                   note=(f"no FDA action is dated inside the window (ends {end:%Y-%m-%d}): the single-infusion (ENHANCE) "
                         "sBLA was accepted with a PDUFA goal date of 2027-07-10 (TG press release 2026-11-24, via "
                         "finviz.com/news/426688 and neurologylive.com; also in the owner's notes, framework.md), outside "
                         "the window; facts_events.md's 'no PDUFA date disclosed' predates that release (it cites the "
                         "Q3-26 PR of 2026-11-09)"),
                   exit_day=end, maps_to="TGTX"))


# ------------------------------------------------------------------ fit objects (frozen at FIT_END)

def fit_move(st: dict, ev_names: list) -> dict:
    """The move model's fit objects, frozen at FIT_END. Amendment A11: the production reaction scale is C3b (C1's
    pooled OLS on idiosyncratic sds; track T2) and A10's production C1, with its own mixture, is the challenger
    logged in `other` (mv['c1']); P0 is no longer computed."""
    zf0 = st["z"][st["z"]["react"] <= FIT_END]
    uni = set(livedata.universe())
    beta = fit_beta(zf0[zf0["ticker"].isin(uni)])
    g1, g2 = fit_scale_c1(zf0[zf0["ticker"].isin(uni)])        # A10's C1: the challenger from A11
    sd_i, sdl_i = idio_frames(st)                               # A11: C3b, idiosyncratic to SPY + SMH
    zfi = add_idio(zf0, sd_i, sdl_i)
    h1, h2 = fit_scale_c3b(zfi[zfi["ticker"].isin(uni)])

    def mixture(zf):
        zs = {t: g["z"].to_numpy() for t, g in zf.groupby("ticker")}
        pool_z = zf[zf["ticker"].isin(uni)]["z"].to_numpy()
        pool = KDE(pool_z)
        return zs, pool, pool.cdf(ZPred.GRID), len(pool_z)
    zs, pool, grid, n_pool = mixture(apply_scale_c3b(zfi, h1, h2))
    eb = eb_weights({t: v for t, v in zs.items() if t in uni})
    # live weights: predictive empirical Bayes, w = n/(n + K0_LIVE) (the DL weight is kept for reference)
    live_w = {t: {"n": len(v), "w": live_weight(len(v)), "ess": len(v) + K0_LIVE,
                  "w_dl": eb["per"].get(t, {}).get("w")} for t, v in zs.items()}
    zs1, pool1, grid1, _ = mixture(apply_scale_c1(zf0, g1, g2))   # A11: A10's production scale C1, the challenger
    c1 = {"zown": zs1, "zpool": pool1, "zpool_grid": grid1, "scale": {"kind": "c1", "g1": g1, "g2": g2},
          "live_w": {t: {"n": len(v), "w": live_weight(len(v))} for t, v in zs1.items()}}
    last = {t: (float(sd_i[t].iloc[-1]), float(sdl_i[t].iloc[-1])) for t in sd_i.columns} if len(sd_i) else {}
    fb = zfi[zfi["ticker"].isin(uni)]["idio_fallback"]
    return {"zown": zs, "zpool": pool, "zpool_grid": grid, "eb": eb, "n_pool": n_pool,
            "n_events": len(zf0), "beta": beta, "live_w": live_w, "scale": {"kind": "c3b", "g1": h1, "g2": h2},
            "c1": c1, "idio_now": last,
            "idio": {"fit_reactions": int(len(fb)), "fit_idio_fallback": int(fb.sum()),
                     "factors": list(IDIO_FACTORS)}}


def pre_event_iv(wide: pd.DataFrame) -> dict:
    """A10 decomposition rows: each name's pre-event ATM IV from the exits' wide file of the same run: iv_h, else
    iv_last, else iv_front, else b0_sigma when b0's expiry is before the event -> {name: (iv, column)}. A name whose
    exits market is withheld under the pre-registered gate (wide flag q_suppressed, A9) is skipped (EV-1 fix), so
    its decomposition market cells stay blank with method 'none'."""
    out = {}
    for _, r_ in wide.iterrows():
        if "q_suppressed" in str(r_.get("flags", "")):
            continue                               # A9: the exits' market for this name is withheld; so is its IV here
        for c_ in ("iv_h", "iv_last", "iv_front", "b0_sigma"):
            if c_ == "b0_sigma" and str(r_.get("b0_post_event")).strip().lower() not in ("false", "0", "0.0"):
                continue                           # b0's expiry prices the event: not a pre-event vol
            v_ = pd.to_numeric(r_.get(c_), errors="coerce")
            if np.isfinite(v_) and v_ > 0:
                out[r_["name"]] = (float(v_), c_)
                break
    return out


def first_open_day(sf: dict) -> pd.Timestamp:
    """The first report date that can still be ahead of the run (Amendment A9). An am run is made after the base
    session t_b has closed, so a report dated t_b is out by then (after the close, or before the open with its
    reaction on t_b itself): the window starts the session after t_b. A pm run is made during t_b, before an
    after-close report dated t_b (timing am reacts on t_b and drops out by the reaction rule)."""
    if sf["origin_convention"] == "pm_origin_is_today":
        return sf["t_b"]          # (build_events also drops a report dated t_b with timing am)
    return sf["fut"][0]


def build_events(sf: dict, names: list, cal_next: pd.DataFrame) -> list:
    """Events inside [first open day, origin + 45 sessions]: live.py's next report per name (+ TGTX's January
    prelim). A report already out when the run is made is not an open event (first_open_day, Amendment A9); an am
    run made after t_b's close also leaves out a pre-market report on the first open day (often out before 06:35;
    the previous pm run logged it), and keeps an estimated date floored onto a day with no session before the
    first open day."""
    out = []
    fut = sf["fut"]
    lo = first_open_day(sf)
    for r in cal_next.itertuples():
        if pd.isna(r.report_date) or r.name == "TGTX":
            continue
        rd = pd.Timestamp(r.report_date)
        flags = [f for f in (r.flags or "").split(";") if f]
        # an estimated date floored onto a day with no session between t_b and the first open day is still ahead
        floored = "date_estimated" in flags and sf["t_b"] < rd < lo
        if (rd < lo and not floored) or rd > sf["win_end"]:
            continue
        if rd == sf["t_b"] and r.timing == "am":   # pm run: released before today's open, reacted today (A9)
            continue
        if sf["origin_convention"] == "origin_is_base_session" and rd == lo and r.timing == "am":
            continue    # am run: a pre-market release on the first open day is often out before 06:35; the
            #             previous session's pm run logged it before the release (A9)
        tm = r.timing if r.timing in ("am", "pm") else None
        likely = rd + pd.Timedelta(days=7) if "date_estimated" in flags else rd
        react = live.reaction_session_of({"report_date": likely, "timing": tm or "pm"}, fut)
        if react is None:
            continue
        if likely != rd:
            flags.append("w_uses_likely_date+7d")
        if tm is None:
            flags.append("timing_unknown")
        out.append({"name": r.name, "key": f"{r.name}:{rd:%Y-%m-%d}", "report": rd, "timing": tm, "source": r.source,
                    "flags": ";".join(flags), "react": pd.Timestamp(react), "kind": "earnings"})
    pd_ = pd.Timestamp(TGTX["prelim_date"])
    react = live.reaction_session_of({"report_date": pd_, "timing": TGTX["prelim_timing"]}, fut)
    if max(sf["origin"], lo) <= pd_ <= sf["win_end"] and react is not None:
        out.append({"name": "TGTX", "key": f"TGTX:{pd_:%Y-%m-%d}", "report": pd_, "timing": TGTX["prelim_timing"],
                    "source": "tgtx_jpm_pattern", "react": pd.Timestamp(react), "kind": "prelim",
                    "flags": "date_estimated;jpm_week_pattern"})
    return sorted(out, key=lambda e: (e["report"], e["name"]))


# ------------------------------------------------------------------ main run

def run_id_of(out_path: Path) -> str:
    """The run id an output file belongs to (its name without .events.csv / .csv): the fetch-cache key."""
    nm = Path(out_path).name
    for suf in (".events.csv", ".csv"):
        if nm.endswith(suf):
            return nm[: -len(suf)]
    return nm


def chain_deadline(run_kind: str, t_b: pd.Timestamp, now: pd.Timestamp, budget_s: float | None,
                   t_start: float) -> tuple[float | None, str]:
    """(time.time() after which no chain is fetched from Yahoo, why). --budget-s wins; else a pm run made on its
    origin day between 14:00 and 15:50 ET stops at PM_CHAIN_CUTOFF (15:08), or 60 s after it starts if later, so
    the combined pm file is not held past ~15:10 by Yahoo throttling (archived / cached chains are still used)."""
    if budget_s is not None:
        return t_start + float(budget_s), f"budget_s={budget_s:g}"
    if run_kind == "pm" and now.normalize() == t_b and \
            now.normalize() + pd.Timedelta(hours=14) <= now < now.normalize() + pd.Timedelta(hours=15, minutes=50):
        cut = now.normalize() + pd.Timedelta(hours=PM_CHAIN_CUTOFF[0], minutes=PM_CHAIN_CUTOFF[1])
        wait = max((cut - now).total_seconds(), 60.0)
        return t_start + wait, f"pm_cutoff {PM_CHAIN_CUTOFF[0]:02d}:{PM_CHAIN_CUTOFF[1]:02d} ET (min 60 s)"
    return None, "none"


def run(origin: pd.Timestamp, run_kind: str, out_path: Path, chains_run: str | None, refresh: bool,
        budget_s: float | None = None, tag: str = "") -> dict:
    t_start = time.time()
    timings = {}
    sf = session_frame(origin, run_kind)
    names = livedata.universe() + ["TGTX"]
    now = ny_now()
    ctx = {"origin": sf["origin"], "t_b": sf["t_b"], "fut": sf["fut"], "win_end": sf["win_end"],
           "asof": f"{now:%Y-%m-%d %H:%M}", "chains_run": chains_run, "fetch": {"yahoo_chain_calls": 0},
           "stats": {"move_events": 0}, "ysess": yahoo_session(), "yahoo_fail_streak": 0, "yahoo_stopped": None}
    ctx["chain_deadline"], deadline_why = chain_deadline(run_kind, sf["t_b"], now, budget_s, t_start)
    # one fetch cache per output file: a tagged or development run never feeds the record (owner.txt)
    cache = Cache(EV_DIR / run_id_of(out_path), refresh, t_b=sf["t_b"], owner=str(Path(out_path).resolve()))
    ctx["cache"], ctx["refresh"] = cache, cache.refresh
    ctx["chain_cache"] = cache.base / "chains"
    ctx["chain_cache"].mkdir(parents=True, exist_ok=True)
    log(f"origin {sf['origin']:%Y-%m-%d} run {run_kind}: base session {sf['t_b']:%Y-%m-%d} ({sf['origin_convention']}), "
        f"window end {sf['win_end']:%Y-%m-%d}")
    # calendar (live.py's logic, base session = live.py's t0)
    t0 = time.time()
    past, nxt, cinfo = live.calendar_live(names, sf["t_b"])
    timings["calendar_s"] = round(time.time() - t0, 1)
    events = build_events(sf, names, nxt)
    log(f"{len(events)} events in the window ({timings['calendar_s']} s calendar)")
    # bars, reactions, fit
    t0 = time.time()
    cl, bars_fn, bars_info = load_bars(sf["t_b"], run_kind, tag)
    ev_names = sorted({e["name"] for e in events})
    stale = stale_names(bars_info["last_valid"], ev_names, sf["t_b"])
    if ev_names and len(stale) / len(ev_names) > STALE_ABORT_SHARE:
        raise SystemExit(f"{len(stale)} of {len(ev_names)} event names have no {sf['t_b']:%Y-%m-%d} close in "
                         f"{bars_fn.name} (e.g. {dict(list(stale.items())[:5])}): the bars are stale. Not run.")
    if stale:
        log(f"stale bars for {len(stale)} event names (move rows blank): {stale}")
    ctx["stale"] = stale
    hist = history_events(pd.DatetimeIndex(cl.index))
    st = standardize(cl, hist)
    mv = fit_move(st, [e["name"] for e in events])
    e_per, e_pool = e_pools(st["e"], FIT_END, names)
    ctx.update(std=st, zown=mv["zown"], zpool=mv["zpool"], zpool_grid=mv["zpool_grid"], eb=mv["eb"], live_w=mv["live_w"],
               e_per=e_per, e_pool=e_pool, beta=mv["beta"], phi=gjr_persistence(), n_pool=mv["n_pool"],
               scale=mv["scale"], c1=mv["c1"], idio_now=mv["idio_now"],
               idio_stale=idio_stale_of(bars_info["last_valid"], sf["t_b"]),
               close=(cl.loc[sf["t_b"]].to_dict() if sf["t_b"] in cl.index else {}),   # base-session closes only
               close_any=cl.ffill().iloc[-1].to_dict())                                # spot reference for stale names
    ctx["guide_infl"] = guide_inflation()
    # A10 decomposition rows: the exits' pre-event ATM IV per name from this run's wide file (live.py runs first)
    ctx["iv_pre"] = {}
    wide = Path(str(out_path).replace(".events.csv", ".wide.csv"))
    if wide.exists() and wide != Path(out_path):
        try:
            ctx["iv_pre"] = pre_event_iv(pd.read_csv(wide))
        except Exception as ex:                    # a diagnostic only: never stops the run
            log(f"wide file not read for the decomposition rows: {ex!r}")
    ctx["r_f"] = livedata.tbill_rate(sf["t_b"])
    eh = eps_history()
    ehf = eh[eh["report_date"] <= FIT_END]
    g = ehf.groupby("ticker")["beat"].agg(["sum", "count"])
    ctx["bb"] = bb_fit(g["sum"].to_numpy(), g["count"].to_numpy())
    ctx["eps"] = eh
    ctx["s_pool_kde"] = KDE(ehf["s"].to_numpy())
    m_eps = float(ehf["beat"].mean())
    m_rev = m_eps * FACTSET_REV_1Y / FACTSET_EPS_1Y
    ctx["rev_prior"] = (m_rev * REV_PRIOR_N, (1 - m_rev) * REV_PRIOR_N)
    rh = live.robinhood_snapshots()
    ctx["rh_est"] = {}
    if len(rh):
        latest = sorted((data.RAW / "earnings_pit").glob("2*.json"))[-1]
        for r in ((json.load(open(latest)).get("payload") or {}).get("data") or {}).get("results") or []:
            est = (r.get("eps") or {}).get("estimate")
            if est not in (None, ""):
                ctx["rh_est"][r.get("symbol")] = float(est)
    timings["fit_s"] = round(time.time() - t0, 1)
    # live inputs for near events
    near = [e for e in events if sf["fut"].searchsorted(e["react"], side="right") <= NEAR]
    near_names = sorted({e["name"] for e in near if e["name"] != "TGTX"})
    t0 = time.time()
    pacer = chains.Pacer(spacing=YAHOO_SPACING, max_tries=3, base_sleep=5.0)   # a refused fetch costs ~15 s, not 90
    ctx["pacer"] = pacer
    poly = cache.get("polymarket.json", fetch_polymarket)
    ctx["poly"] = {k: v for k, v in poly["data"].items() if not k.startswith("_")}
    pm_names = sorted((set(ctx["poly"]) & {e["name"] for e in events}) | set(near_names))
    cpacer = chains.Pacer(spacing=YAHOO_SPACING, max_tries=3, base_sleep=4.0)
    cons = cache.get("consensus.json", lambda: fetch_consensus(pm_names, cpacer, ctx["ysess"]))
    ctx["cons"] = {k: dict(v) for k, v in cons["data"].items()}
    apply_cons_fallback(ctx["cons"])
    kal = cache.get("kalshi.json", lambda: fetch_kalshi(near_names))
    ctx["kalshi"] = kal["data"]
    wh_names = [e for e in events if sf["fut"].searchsorted(e["react"], side="right") <= WHISPER_NEAR + 1
                and e["name"] != "TGTX"]
    whd = cache.get("whisper.json", lambda: {e["name"]: fetch_whisper(e["name"], e["report"]) for e in wh_names})
    ctx["whisper"] = whd["data"]
    timings["markets_consensus_s"] = round(time.time() - t0, 1)
    # chains and the market side
    t0 = time.time()
    for i, ev in enumerate(events):
        try:
            ch = chain_for(ev["name"], ev["react"], ctx)
            if ch.get("source") == "yahoo" or ch.get("error") == "no_expiry_after_event":
                ctx["yahoo_fail_streak"] = 0
        except Exception as ex:               # only the Yahoo step raises: stop calling Yahoo after a run of refusals
            ch = {"error": f"yahoo:{type(ex).__name__}: {str(ex)[:80]}"}
            ctx["yahoo_fail_streak"] += 1
            if ctx["yahoo_fail_streak"] >= YAHOO_STOP_AFTER and not ctx["yahoo_stopped"]:
                ctx["yahoo_stopped"] = f"{YAHOO_STOP_AFTER}_failures_in_a_row({type(ex).__name__})"
                log(f"  Yahoo refused {YAHOO_STOP_AFTER} chain fetches in a row ({str(ex)[:80]}); no more Yahoo calls")
        ev["chain"] = ch
        ev["mkt"] = None
        if ch.get("expiry") is not None:
            try:
                close_b = float(ctx["close"].get(ev["name"], np.nan))
                spot = close_b
                if not (np.isfinite(spot) and spot > 0):     # stale bars: the chain's own underlying price, else the last close
                    spot = float((ch.get("underlying") or {}).get("regularMarketPrice") or ctx["close_any"].get(ev["name"], np.nan))
                qt = quote_time(ch["underlying"], ch["fetched"])
                e_ = chains.build_expiry(ev["name"], ch["expiry"], qt, spot, ctx["r_f"], ch["calls"], ch["puts"])
                if e_ is not None:
                    ev["mkt"] = market_side(e_, ch["calls"], ch["puts"], close=close_b)
                else:
                    ch["error"] = (f"build_expiry_none:near_money_bid_share="
                                   f"{near_money_bid_share(ch['calls'], ch['puts'], spot):.2f}")
            except Exception as ex:
                ch["error"] = f"smile:{type(ex).__name__}: {str(ex)[:80]}"
        if (i + 1) % 25 == 0:
            log(f"  chains {i + 1}/{len(events)} (Yahoo calls {pacer.calls}, retries {pacer.retries})")
    timings["chains_s"] = round(time.time() - t0, 1)
    # rows
    t0 = time.time()
    rows = []
    for ev in events:
        rows.append(row(ctx, "events.list", ev["key"], "scheduled", None, None, unit="level", engine="calendar",
                        flags=ev["flags"], exit_day=ev["report"], maps_to=ev["name"],
                        note=(f"{ev['kind']} {ev['report']:%Y-%m-%d} {ev['timing'] or 'untimed'} source {ev['source']}; "
                              f"reaction {ev['react']:%Y-%m-%d}")))
    for nm, d, txt, fl in OTHER_EVENTS:
        dd = pd.Timestamp(d)
        if max(sf["origin"], first_open_day(sf)) <= dd <= sf["win_end"]:
            rows.append(row(ctx, "events.list", f"{nm}:{d}", "scheduled", None, None, unit="level", engine="calendar",
                            flags=fl, exit_day=dd, maps_to=nm, note=txt))
    mu_out = tg_out = None
    for ev in events:
        move_rows(ctx, ev, rows)
        if ev["kind"] == "earnings":
            beat_rows(ctx, ev, rows)
        if ev["name"] == "MU" and ev["report"] == pd.Timestamp(MU_FQ1["report"]):
            mu_out = mu_rows(ctx, ev, rows)
        if ev["name"] == "TGTX" and ev["kind"] == "prelim":
            tg_out = tgtx_rows(ctx, ev, rows)
    regulatory_rows(ctx, rows)
    timings["rows_s"] = round(time.time() - t0, 1)
    df = pd.DataFrame(rows, columns=COLS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.6g")
    timings["total_s"] = round(time.time() - t_start, 1)
    man = {
        "run": out_path.stem, "origin": f"{sf['origin']:%Y-%m-%d}", "run_kind": run_kind,
        "base_session": f"{sf['t_b']:%Y-%m-%d}", "origin_convention": sf["origin_convention"],
        "window_end": f"{sf['win_end']:%Y-%m-%d}", "asof_ny": ctx["asof"],
        "engine": ENGINE, "model_version": MODEL_VERSION, "fit_end": f"{FIT_END:%Y-%m-%d}", "code": live.code_state(),
        "inputs": {"bars": str(bars_fn.relative_to(ROOT)), "bars_is_origin_file": bars_info["origin_file"],
                   "bars_last_close_by_date": last_close_counts(bars_info["last_valid"], ev_names),
                   "stale_event_names": stale,
                   "calendar": cinfo, "cache_dir": str(cache.base.relative_to(ROOT)),
                   "cache": {"max_age_h": cache.max_age_h, "reused": cache.reused, "expired_refetched": cache.expired,
                             "owner": str(Path(out_path).resolve()), "owner_changed": cache.owner_changed,
                             "base_session_changed": cache.base_session_changed, "refresh": cache.refresh},
                   "chains_archive": chains_run, "r_f_DTB3": ctx["r_f"],
                   "rh_eps_estimates_latest_snapshot": ctx["rh_est"],
                   "fetched": {k: v["fetched_utc"] for k, v in (("polymarket", poly), ("consensus", cons),
                                                                 ("kalshi", kal), ("whisper", whd))}},
        "samples": {"reaction_events_fit": mv["n_events"], "pool_events": mv["n_pool"], "beta_vol_elasticity": mv["beta"],
                    "reaction_scale_c3b": {**mv["scale"], **mv["idio"], "idio_stale": ctx["idio_stale"],
                                           "event_names_idio_fallback": sorted(
                                               nm for nm in ev_names if not idio_ok(*mv["idio_now"].get(nm, (None, None))))},
                    "reaction_scale_c1_challenger": mv["c1"]["scale"],
                    "gjr_persistence": ctx["phi"],
                    "untimed_reports_dropped": st["untimed"], "eb": {k: v for k, v in mv["eb"].items() if k != "per"},
                    "weights_per_event_name": {e["name"]: mv["live_w"].get(e["name"]) for e in events},
                    "k0_live": K0_LIVE,
                    "eps_history_reports_fit": int(len(ehf)), "eps_bb_alpha_beta": ctx["bb"],
                    "eps_beat_rate_universe": m_eps, "rev_prior": ctx["rev_prior"],
                    "guide_inflation": {m: {k: v[k] for k in ("infl", "n_realtime", "cov90_unwidened", "cov90_widened")}
                                        for m, v in ctx["guide_infl"].items()},
                    "nonevent_pool_days": int(len(e_pool))},
        "events": [{"key": e["key"], "kind": e["kind"], "report": f"{e['report']:%Y-%m-%d}", "timing": e["timing"],
                    "source": e["source"], "flags": e["flags"], "reaction": f"{e['react']:%Y-%m-%d}",
                    "expiry": (f"{e['chain']['expiry']:%Y-%m-%d}" if e.get("chain", {}).get("expiry") is not None else None),
                    "chain_source": e.get("chain", {}).get("source"), "chain_error": e.get("chain", {}).get("error"),
                    "smile": ({"n": e["mkt"]["svi"]["n"], "iv_rmse": round(e["mkt"]["iv_rmse"], 4),
                               "z_rms": round(e["mkt"]["svi"]["z_rms"], 3), "g_min": round(e["mkt"]["svi"]["g_min"], 4),
                               "wing_slope_max": round(e["mkt"]["svi"]["wing_slope_max"], 3),
                               "neg_mass_in_quotes": round(e["mkt"]["svi"]["neg_in"], 4),
                               "Q_below_lowest_strike": round(e["mkt"]["svi"]["F_lo"], 4),
                               "Q_above_highest_strike": round(1 - e["mkt"]["svi"]["F_hi"], 4),
                               "valid": e["mkt"]["valid"], "flags": e["mkt"]["flags"]} if e.get("mkt") else None)}
                   for e in events],
        "other_events": [{"key": f"{a}:{b}", "note": c, "flags": d} for a, b, c, d in OTHER_EVENTS],
        "tracked_not_modelled": TRACKED_ONLY,
        "mu": mu_out, "tgtx": tg_out,
        "sources": {
            "mu": [MU_FQ1["src"], "MU 8-K ex99.1 FQ3-23..FQ4-26 (SEC EDGAR CIK 723125)",
                   "guide vs consensus: " + "; ".join(f"{a}: {d}" for a, _, _, d, _ in MU_GUIDE_VS_CONS)],
            "tgtx": [TGTX["src"]] + [x[3] for x in TGTX_BEATS],
            "base_rates": "FactSet Earnings Insight 2026-11-06 (revenue beat 1-yr avg 77%, EPS 82%)",
            "markets": {"kalshi": KALSHI, "polymarket": GAMMA, "whisper": "earningswhispers.com/epsdetails/<T>",
                        "consensus": "Yahoo quoteSummary earningsTrend via yfinance", "chains": "Yahoo via yfinance"},
            "knowledge": "scratchpad knowledge/facts_events.md (2026-12-11)"},
        "fetch": {"yahoo_calls": pacer.calls, "yahoo_retries": pacer.retries, **ctx["fetch"],
                  "yahoo_session": "requests, UA " + UA["User-Agent"] if ctx["ysess"] is not None else "yfinance default",
                  "yahoo_stopped": ctx["yahoo_stopped"],
                  "chain_deadline": deadline_why,
                  "chains_skipped_budget": sum(1 for e in events if (e.get("chain") or {}).get("error") == "chain_skipped_budget")},
        "timings": timings, "rows": int(len(df)),
    }
    json.dump(man, open(str(out_path) + ".manifest.json", "w"), indent=1, default=str)
    log(f"wrote {out_path} ({len(df)} rows) in {timings['total_s']} s")
    return man


# ------------------------------------------------------------------ validation

def validate() -> dict:
    """Walk-forward check of the reaction model (monthly refits on events strictly before the month); real-time
    (expanding-window) checks of the MU guide models and the inflation the live rows use; leave-one-out checks of
    the MU and TGTX guide models, labelled in-sample (they predict early guides from later ones)."""
    t0 = time.time()
    d = data.apply_listing_start(data.load_daily(data.latest_daily_file()))
    d = d[d["date"] <= FIT_END]
    cl = d.pivot(index="date", columns="ticker", values="close").sort_index()
    hist = history_events(pd.DatetimeIndex(cl.index))
    st = standardize(cl, hist)
    z = st["z"].sort_values("react").reset_index(drop=True)
    uni = set(livedata.universe())
    test0 = z[(z["react"] >= "2024-01-01") & (z["react"] <= FIT_END)]
    names_all = list(uni) + ["TGTX"]
    sess = cl.index[cl.notna().sum(axis=1) > 0.5 * cl.shape[1]]
    sess_pos = {d_: i for i, d_ in enumerate(sess)}
    phi = gjr_persistence()
    drift = VAL_RF + ERP
    wrng = np.random.default_rng(SEED)
    wrecs = []
    betas = {}
    months = pd.period_range("2024-01", f"{FIT_END:%Y-%m}", freq="M")
    recs = []
    for mth in months:
        start = mth.start_time
        fit0 = z[z["react"] < start]
        tst0 = test0[(test0["react"] >= start) & (test0["react"] <= mth.end_time)]
        if not len(tst0):
            continue
        beta = fit_beta(fit0[fit0["ticker"].isin(uni)])
        betas[str(mth)] = round(beta, 3)
        fit, tst = apply_beta(fit0, beta), apply_beta(tst0, beta)
        zs = {t: g["z"].to_numpy() for t, g in fit.groupby("ticker")}
        eb = eb_weights({t: v for t, v in zs.items() if t in uni})
        pool = KDE(fit[fit["ticker"].isin(uni)]["z"].to_numpy())
        pg = pool.cdf(ZPred.GRID)
        ppg = pool.pdf(ZPred.GRID)                      # A11 (EV-M2): the mixture density grid of the window check
        shp = {}
        for lab, dm in (("m2", True), ("m2raw", False)):
            k_ = KDE(shape_pool({t: v for t, v in zs.items() if t in uni}, eb, demean=dm))
            shp[lab] = (k_, k_.cdf(ZPred.GRID))
        mabs_pool = float(fit["r"].abs().mean())
        e_per_f, e_pool_f = e_pools(st["e"], start - pd.Timedelta(days=100), names_all)
        mom_pool = e_moments(e_pool_f)
        for x in tst.itertuples():
            own = zs.get(x.ticker)
            n = 0 if own is None else len(own)
            sc = math.sqrt(name_scale(eb, zs, x.ticker))
            w = eb["per"].get(x.ticker, {}).get("w", n / (n + eb["k0"]) if (n >= 2 and np.isfinite(eb["k0"])) else 0.0)
            rec = {"ticker": x.ticker, "react": x.react, "r": x.r, "z": x.z, "sd": x.sd, "sdl": x.sdl, "s": x.s,
                   "n_own": n, "w": w, "scale": sc}
            models = {f"k{K}": ZPred(own, pool, live_weight(n, K), pg) for K in K0_GRID}
            models.update({"m1": ZPred(own, pool, w, pg), "pool": ZPred(None, pool, 0.0, pg),
                      "own": ZPred(own, pool, 1.0 if n >= 2 else 0.0, pg),
                      "m2": ZScaled(shp["m2"][0], sc, shp["m2"][1]), "m2raw": ZScaled(shp["m2raw"][0], sc, shp["m2raw"][1])})
            for lab, zp in models.items():
                rec[f"{lab}_ls"] = float(math.log(max(zp.pdf(x.z)[0], 1e-300)) - math.log(x.s))
                rec[f"{lab}_pit"] = float(zp.cdf(x.z)[0])
                qz = zp.ppf(np.array([0.05, 0.25, 0.75, 0.95]))
                rec[f"{lab}_in90"] = bool(qz[0] <= x.z <= qz[3])
                rec[f"{lab}_in50"] = bool(qz[1] <= x.z <= qz[2])
            past = fit[fit["ticker"] == x.ticker]["r"].abs()
            mabs = float(past.mean()) if len(past) >= 2 else mabs_pool
            sb = mabs * math.sqrt(math.pi / 2)
            rec["base_ls"] = float(stats.norm.logpdf(x.r, 0, sb))
            rec["base_pit"] = float(stats.norm.cdf(x.r, 0, sb))
            rec["base_in90"] = bool(abs(x.r) <= 1.645 * sb)
            rec["base_in50"] = bool(abs(x.r) <= 0.6745 * sb)
            recs.append(rec)
            # window check: origin h sessions before the reaction, end = last session on/before the Friday of the
            # reaction week (weekly-expiry proxy); same machinery as move_rows, inputs as of the origin only
            zp_live = models[MOVE_MODEL]
            dens_g, cdf_g = mixture_grid(zp_live, ppg, pg)  # A11 (EV-M2)
            for h in WIN_H:
                i_r = sess_pos.get(x.react)
                if i_r is None or i_r - h < 0:
                    continue
                i_o = i_r - h
                fri = x.react + pd.Timedelta(days=(4 - x.react.weekday()) % 7)
                i_e = max(int(sess.searchsorted(fri, side="right")) - 1, i_r)
                o, end = sess[i_o], sess[i_e]
                if end > FIT_END:
                    continue
                c0, c1 = cl.at[o, x.ticker], cl.at[end, x.ticker]
                sd_o, sdl_o = st["sd"].at[o, x.ticker], st["sdl"].at[o, x.ticker]
                if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(sd_o) and sd_o > 0):
                    continue
                if not (np.isfinite(sdl_o) and sdl_o > 0):
                    sdl_o = sd_o
                xr = math.log(c1 / c0)
                nW = i_e - i_o
                s_ev = math.exp((1 - beta) * math.log(sdl_o) + beta * math.log(sd_o))
                ea = e_per_f.get(x.ticker)
                if ea is None or len(ea) < 250:
                    ea, mom = e_pool_f, mom_pool
                else:
                    mom = e_moments(ea)
                sig = nonevent_scale_path(sd_o, sdl_o, phi, nW - 1)
                x_ev, x_non, comp = window_draws(wrng, zp_live, s_ev, sig, ea, N_VAL, mom=mom)
                sd_e = math.sqrt(mom[0])
                parts = {"norm": (x_non, comp), "comp": (x_non, comp),
                         "unit": (x_non / sd_e, cumulant_comp(mom, sig, sd_e))}
                sims = {k: window_logret(k, x_ev, xn_, c_, nW, drift) for k, (xn_, c_) in parts.items()}
                wr = {"ticker": x.ticker, "react": x.react, "h": h, "nW": nW, "xr": xr, "sd_e": sd_e}
                for lab, xs in sims.items():
                    # A11 (EV-M2 fix): log score and PIT exact conditional on the non-event draws (the same draws
                    # for every variant: common random numbers), not a Silverman KDE of the simulated sums
                    y_, d_ = window_rb_parts(lab, x_ev, *parts[lab], nW, drift)
                    ls_, pit_ = window_logdensity_rb(xr, zp_live, s_ev, y_, d_, dens_g, cdf_g)
                    qv = np.quantile(xs, [0.05, 0.25, 0.5, 0.75, 0.95])
                    wr[f"{lab}_ls"] = ls_
                    wr[f"{lab}_pit"] = pit_
                    wr[f"{lab}_in90"] = bool(qv[0] <= xr <= qv[4])
                    wr[f"{lab}_in50"] = bool(qv[1] <= xr <= qv[3])
                    wr[f"{lab}_med"] = float(qv[2])
                sb_w = math.sqrt((nW - 1) * sd_o ** 2 + (math.pi / 2) * mabs ** 2)
                wr["base_ls"] = float(stats.norm.logpdf(xr, 0, sb_w))
                wr["base_pit"] = float(stats.norm.cdf(xr, 0, sb_w))
                wr["base_in90"] = bool(abs(xr) <= 1.645 * sb_w)
                wr["base_in50"] = bool(abs(xr) <= 0.6745 * sb_w)
                wr["base_med"] = 0.0
                wrecs.append(wr)
    R = pd.DataFrame(recs)

    def clustered(diff: pd.Series, by: pd.Series) -> dict:
        n, m = len(diff), float(diff.mean())
        G = (diff - m).groupby(by).sum()
        se = math.sqrt(float((G ** 2).sum())) / n
        return {"mean": float(m), "se_clustered_by_date": float(se), "t": float(m / se) if se > 0 else None}
    out = {"n_events": int(len(R)), "names": int(R["ticker"].nunique()),
           "period": ["2024-01-01", f"{FIT_END:%Y-%m-%d}"], "refit": "monthly, events strictly before the month",
           "untimed_reports_dropped": st["untimed"]}
    labs = ["m1", "m2", "m2raw", "pool", "own", "base"] + [f"k{K}" for K in K0_GRID]
    sel = R[R["react"] < "2026-01-01"]
    conf = R[R["react"] >= "2026-01-01"]
    cand = ["m1", "m2", "m2raw", "pool"] + [f"k{K}" for K in K0_GRID]
    pick = max(cand, key=lambda k: sel[f"{k}_ls"].mean())
    out["selection"] = {"rule": ("highest mean log score on 2024-2025 reactions among m1 (DL weight), m2, m2raw, pool "
                                 "and the mixture with prior strength k0 in K0_GRID (w = n/(n + k0)); 2026 = confirmation"),
                        "selected": pick, "selected_live": MOVE_MODEL,
                        "ls_2024_25": {k: round(float(sel[f"{k}_ls"].mean()), 4) for k in labs},
                        "ls_2026": {k: round(float(conf[f"{k}_ls"].mean()), 4) for k in labs},
                        "n_2024_25": int(len(sel)), "n_2026": int(len(conf))}
    out["models"] = {}
    for k in labs:
        h = np.histogram(R[f"{k}_pit"], bins=10, range=(0, 1))[0].tolist()
        out["models"][k] = {"mean_log_score": float(R[f"{k}_ls"].mean()), "cov90": float(R[f"{k}_in90"].mean()),
                            "cov50": float(R[f"{k}_in50"].mean()), "pit_hist_10": h,
                            "pit_chi2_p_naive": float(stats.chisquare(h).pvalue),
                            "cov90_2026": float(conf[f"{k}_in90"].mean()), "cov50_2026": float(conf[f"{k}_in50"].mean())}
    out["log_score_diff"] = {f"{a}_minus_{b}": clustered(R[f"{a}_ls"] - R[f"{b}_ls"], R["react"])
                             for a, b in (("m2", "base"), ("m2", "pool"), ("m2", "m1"), ("m1", "base"), ("m1", "pool"),
                                          ("m2raw", "m2"), (MOVE_MODEL, "base"))}
    out["log_score_diff_2026"] = {f"{a}_minus_{b}": clustered(conf[f"{a}_ls"] - conf[f"{b}_ls"], conf["react"])
                                  for a, b in ((MOVE_MODEL, "base"), (MOVE_MODEL, "pool"), (MOVE_MODEL, "m1"))}
    by = {}
    for yr, g in R.groupby(R["react"].dt.year):
        by[int(yr)] = {"n": int(len(g)), **{f"{k}_ls": round(float(g[f"{k}_ls"].mean()), 4) for k in labs},
                       f"{MOVE_MODEL}_cov90": float(g[f"{MOVE_MODEL}_in90"].mean()),
                       f"{MOVE_MODEL}_cov50": float(g[f"{MOVE_MODEL}_in50"].mean())}
    out["by_year"] = by
    M = MOVE_MODEL
    tg = R[R["ticker"] == "TGTX"]
    out["tgtx_events"] = {"n": int(len(tg)), "cov90": float(tg[f"{M}_in90"].mean()) if len(tg) else None,
                          "ls_minus_base": float((tg[f"{M}_ls"] - tg["base_ls"]).mean()) if len(tg) else None,
                          "pit": [round(x, 3) for x in tg[f"{M}_pit"]]}
    mu_ = R[R["ticker"] == "MU"]
    out["mu_events"] = {"n": int(len(mu_)), "pit": [round(x, 3) for x in mu_[f"{M}_pit"]],
                        "in90": int(mu_[f"{M}_in90"].sum())}
    out["mean_shrink_weight_dl_m1"] = float(R["w"].mean())          # DerSimonian-Laird weight (model m1, reference)
    out["mean_shrink_weight_k60"] = float(np.mean([live_weight(int(n_), K0_LIVE) for n_ in R["n_own"]]))  # production
    out["beta_by_month"] = betas
    R["regime"] = pd.qcut(np.log(R["sd"] / R["sdl"]), 3, labels=["calm", "mid", "stressed"])
    out["by_vol_regime_sd63_over_sd252"] = {
        str(k): {"n": int(len(g)), **{f"{m}_cov90": float(g[f"{m}_in90"].mean()) for m in ("m1", M, "base")},
                 f"{M}_minus_base_ls": float((g[f"{M}_ls"] - g["base_ls"]).mean())}
        for k, g in R.groupby("regime", observed=True)}
    # window check (full model over W: event day + non-event days)
    W = pd.DataFrame(wrecs)
    wl = list(WINDOW_VARIANTS) + ["base"]
    wsel, wconf = W[W["react"] < "2026-01-01"], W[W["react"] >= "2026-01-01"]
    wpick = max(WINDOW_VARIANTS, key=lambda k: wsel[f"{k}_ls"].mean())
    W["cl"] = W["react"].astype(str) + "_" + W["h"].astype(str)

    def wsum(g, k):
        return {"n": int(len(g)), "mean_log_score": round(float(g[f"{k}_ls"].mean()), 4),
                "cov90": round(float(g[f"{k}_in90"].mean()), 3), "cov50": round(float(g[f"{k}_in50"].mean()), 3),
                "mean_pit": round(float(g[f"{k}_pit"].mean()), 3),
                "median_bias_realized_minus_model_median": round(float((g["xr"] - g[f"{k}_med"]).median()), 4)}
    out["window_check"] = {
        "design": ("for every test reaction 2024-01..2026-11 and h in WIN_H, origin = h sessions before the reaction, "
                   "window end = last session on/before the Friday of the reaction week (weekly-expiry proxy); "
                   "predictive of the window log return from inputs as of the origin (sd63/sd252 at the origin, "
                   "reaction predictive k60 fitted on reactions before the month, non-event pools ending 100 days "
                   "before the month, GJR persistence of the production fit); N_VAL draws; log score and PIT "
                   "exact conditional on the non-event draws (window_logdensity_rb, A11 EV-M2 fix; coverage and "
                   "median from the draws' quantiles); baseline normal with variance (nW-1) sd63^2 + (pi/2) "
                   "mean|r_event|^2"),
        "variants_described": {"norm": "first version: mean of S_T/S_0 forced to exp(drift nW/252)",
                               "comp": "event day empirical, non-event days compensated (E exp = 1) plus drift",
                               "unit": "as comp with the non-event pool rescaled to unit variance"},
        "selection": {"rule": "highest mean window log score on 2024-2025 windows; 2026 = confirmation",
                      "selected": wpick, "selected_live": WINDOW_VARIANT,
                      "ls_2024_25": {k: round(float(wsel[f"{k}_ls"].mean()), 4) for k in wl},
                      "ls_2026": {k: round(float(wconf[f"{k}_ls"].mean()), 4) for k in wl},
                      "n_2024_25": int(len(wsel)), "n_2026": int(len(wconf))},
        "variants": {k: {**wsum(W, k), "pit_hist_10": np.histogram(W[f"{k}_pit"], bins=10, range=(0, 1))[0].tolist(),
                         "by_h": {int(h): wsum(g, k) for h, g in W.groupby("h")},
                         "by_year": {int(yr): wsum(g, k) for yr, g in W.groupby(W["react"].dt.year)},
                         "y2026": wsum(wconf, k)} for k in wl},
        "nW_max": int(W["nW"].max()), "nW_q50": float(W["nW"].median()),
        "ls_diff_clustered_by_reaction_date_and_h": {
            f"{a}_minus_{b}": clustered(W[f"{a}_ls"] - W[f"{b}_ls"], W["cl"])
            for a, b in (("comp", "norm"), ("unit", "comp"), (WINDOW_VARIANT, "base"))},
        "mean_sd_e": round(float(W["sd_e"].mean()), 3),
        "note": ("windows of different h for one event overlap (same reaction day), so the h groups are not "
                 "independent; the clustered SE groups by (reaction date, h)")}
    out["design_order"] = (
        "Selection rules use 2024-2025 only, but this function prints 2024-25 and 2026 in one pass, and the variants "
        "were added while its output was being read: the window variant 'norm' was the first version, 'comp' and "
        "'unit' were added after it; the reaction-model candidates (m1, m2, m2raw, pool, own, k0 grid) were all "
        "scored together. So 2026 is a second look at a period that was visible during design, not a clean "
        "holdout; the forward record (live rows scored after the fact) is the clean test.")
    out["calibration_by_year"] = {
        "reaction_day": {yr: {"n": v["n"], "cov90": round(v[f"{MOVE_MODEL}_cov90"], 3),
                              "cov50": round(v[f"{MOVE_MODEL}_cov50"], 3)} for yr, v in by.items()},
        "window": {yr: {"n": v["n"], "cov90": v["cov90"], "cov50": v["cov50"]}
                   for yr, v in out["window_check"]["variants"][WINDOW_VARIANT]["by_year"].items()},
        "note": (f"the pooled coverage ({MOVE_MODEL} reaction day, {WINDOW_VARIANT} window) averages years that "
                 "differ; a binomial sd for a 50% band on n events is sqrt(0.25/n), before clustering by date")}
    # MU guide models: real-time (expanding window) coverage and the inflation the live rows use
    out["mu_guide_realtime"] = {
        "design": ("predictive for guide i fitted on guides before i only (>= 3 observations; 4 for the regression); "
                   "the live rows use the smallest scale inflation on GUIDE_INFL_GRID whose real-time 90% coverage "
                   f"reaches {GUIDE_COV_TARGET}; chosen on the same errors, so the widened coverage is a calibration, "
                   "not a test"),
        **guide_inflation()}
    # MU guide model, leave-one-out (IN-SAMPLE: predicts early guides from later ones, incl. the 2025-26 quarters)
    lr = np.array([math.log(g / c) for _, g, c, _, _ in MU_GUIDE_VS_CONS])
    loo = []
    for i in range(len(lr)):
        tpd = t_predictive(np.delete(lr, i))
        loo.append({"date": MU_GUIDE_VS_CONS[i][0], "x": float(lr[i]), "pit": float(tpd.cdf(lr[i])),
                    "in90": bool(tpd.ppf(0.05) <= lr[i] <= tpd.ppf(0.95)),
                    "in50": bool(tpd.ppf(0.25) <= lr[i] <= tpd.ppf(0.75))})
    H = pd.DataFrame(MU_HIST, columns=["q", "g", "half", "a", "gmg", "gma", "eg", "eh", "ea"])
    b = (H["a"] / H["g"] - 1).to_numpy()
    loo_b = []
    for i in range(len(b)):
        tp = TwoPart(np.delete(b, i), -0.024)
        u = float(tp.cdf(b[i])[0])
        loo_b.append({"q": H["q"][i], "b": float(b[i]), "pit": u, "in90": bool(0.05 <= u <= 0.95),
                      "in50": bool(0.25 <= u <= 0.75)})
    gg = np.array(list(H["g"]) + [MU_FQ1["rev_mid"]])
    gm = np.array(list(H["gmg"]) + [MU_FQ1["gm_mid"]]) / 100
    gs, dl = np.diff(np.log(gg)), np.diff(np.log(1 - gm))
    rng = np.random.default_rng(7)
    loo_gm = []
    for i in range(len(gs)):
        reg = ols_predictive(np.delete(gs, i), np.delete(dl, i))
        dr = reg["sample"](rng, np.full(20000, gs[i]))
        u = float(np.mean(dr <= dl[i]))
        loo_gm.append({"i": i, "g": float(gs[i]), "d": float(dl[i]), "pit": u, "in90": bool(0.05 <= u <= 0.95),
                       "in50": bool(0.25 <= u <= 0.75), "sign_ok": bool((np.mean(dr <= 0) >= 0.5) == (dl[i] <= 0))})
    full = ols_predictive(gs, dl)
    out["mu"] = {
        "loo_note": ("leave-one-out is in-sample: each guide is predicted from all others, later ones included; the "
                     "real-time coverage is in mu_guide_realtime"),
        "guide_vs_consensus_loo": {"n": len(loo), "cov90": float(np.mean([x["in90"] for x in loo])),
                                   "cov50": float(np.mean([x["in50"] for x in loo])), "rows": loo},
        "fq_beat_vs_guide_loo": {"n": len(loo_b), "cov90": float(np.mean([x["in90"] for x in loo_b])),
                                 "cov50": float(np.mean([x["in50"] for x in loo_b])), "rows": loo_b},
        "gm_regression": {"beta": full["beta"], "s": full["s"], "dof": full["dof"],
                          "loo_cov90": float(np.mean([x["in90"] for x in loo_gm])),
                          "loo_cov50": float(np.mean([x["in50"] for x in loo_gm])),
                          "loo_sign_hit": float(np.mean([x["sign_ok"] for x in loo_gm])), "rows": loo_gm}}
    tb = np.array([a / t - 1 for _, a, t, _, _ in TGTX_BEATS])
    loo_t = []
    for i in range(len(tb)):
        tp = TwoPart(np.delete(tb, i), -0.03)
        u = float(tp.cdf(tb[i])[0])
        loo_t.append({"period": TGTX_BEATS[i][0], "b": float(tb[i]), "pit": u, "in90": bool(0.05 <= u <= 0.95)})
    out["tgtx"] = {"beat_vs_target_loo": {"n": len(loo_t), "cov90": float(np.mean([x["in90"] for x in loo_t])),
                                          "rows": loo_t},
                   "note": ("n = 4, leave-one-out (in-sample): coverage is uninformative; the threshold probability "
                            "rests on the Laplace rule")}
    out["live_comparison"] = ("No historical option chains are stored, so the model-vs-market (P vs Q) comparison "
                              "of move distributions starts with the first live run (2026-12-11). Base rates "
                              "(facts_events.md 4.3): implied > realized in ~55-67% of earnings events (IVolatility "
                              "59.5% of 9,651 S&P 500 events; FlashAlpha 67% of 70), mean roughly fair (fat tails); "
                              "Gao, Xing & Zhang (2018) find pre-announcement ATM straddles earn +3.34%.")
    out["runtime_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS / "events_validation.json", "w"), indent=1, default=str)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--origin")
    ap.add_argument("--run", choices=["am", "pm"], default="am")
    ap.add_argument("--out")
    ap.add_argument("--chains", default=None, help="archived chain run id under data/raw/edge/chains/")
    ap.add_argument("--refresh", action="store_true", help="ignore this run's fetch cache")
    ap.add_argument("--tag", default="", help="development: read live.py's tagged bar file daily_<t_b>_<run>_<tag>")
    ap.add_argument("--budget-s", type=float, default=None,
                    help="stop fetching chains from Yahoo this many seconds after the start (default: pm runs stop at 15:08 ET)")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args(argv)
    if a.validate:
        v = validate()
        print(json.dumps({k: v[k] for k in ("n_events", "selection", "log_score_diff", "log_score_diff_2026",
                                            "by_vol_regime_sd63_over_sd252", "window_check", "runtime_s")},
                         indent=1, default=str))
        print(json.dumps({k: {m: v["models"][k][m] for m in ("mean_log_score", "cov90", "cov50", "pit_hist_10")}
                          for k in v["models"]}, default=str))
        return
    if not (a.origin and a.out):
        ap.error("--origin and --out are required (or --validate)")
    run(pd.Timestamp(a.origin), a.run, Path(a.out), a.chains, a.refresh, a.budget_s, a.tag)


if __name__ == "__main__":
    main()
