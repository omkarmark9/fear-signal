"""Edge live run, asks 1 and 5 (research/edge/PREREG_P.md sections 1, 9, 10, 11; Amendment A2).

For every universe name plus SMH: the owner's exit (GTC target +20%, stop on a close at or below -15%, time
exit at the close before the next earnings reaction, 63-session cap), side by side:

  P    production real-world model for the exit (A2): B1, lognormal closes at the trailing 63-session
       volatility with the CAPM drift, Brownian-bridge highs, no overnight gap (research/edge/pb1.py);
  K1   the selected FHS-GJR model (research/edge/pmodel.py, prodfit.py): the exit challenger (informational)
       and the engine of the drop list (A2 rule, results/x3_engine.json);
  Q    option-implied: K1's engine made risk-neutral, volatility scaled per pre-event expiry interval to
       the ATM straddles and the bar distribution tilted to fit the whole OTM smile (research/edge/qfhs.py);
       prices are martingales after carry, so stopped-position expectations are consistent;
  B0   the owner's current convention: GBM at r = 4.5% with sigma = the ATM implied vol of the listed expiry
       nearest the exit (qmodel.b0_owner, validated against his Dec 10 numbers).

Plus the drop list (K1 vs Q of model 1's x >= 3 event at the next session, and the exact front-expiry
companion), the gap list (P(exit return <= -20% | stopped)) and Kelly columns (informational until the
promotion test passes, section 10). The SMH call rows come from research/edge/smhcall.py.

Amendment A10 (prospective, from engine edge-live-1.4; nothing here changes P, Q, B0, K1 or a Kelly column):
  - gap attribution (presentation): B1's engine re-run on P's own random numbers at the horizon-matched implied
    vol iv_h with P's drift (pivh_*) and with the risk-free drift (pivhrf_*); gap_x = gapvol_x + gapdrift_x +
    gaprest_x for x in target, stop, e_ret. gaprest is the engine difference between B1 and Q's filtered
    historical simulation at equal ATM vol (bar shape and GARCH dynamics, the smile tilt, Q's carry), not a P error;
  - vol state: sigma_T252_ann, vol_state = trailing-63 / trailing-252 vol, vol_ratio_b1_iv = sigma_B1 / iv_h;
  - the B1S challenger ('shrinkage toward the 252-day vol', b1s_*): B1's engine on P's draws at the daily variance
    (1 - k_H) t63^2 + k_H t252^2 (B1S_K). Logged only: it never replaces P, sizes nothing and is not in section
    10's test;
  - flags: 'approximate' on every x3_next_session row (section 9); 'pre_event_quotes_unusable' when pre-event
    expiries Q may use are listed but none could be built ('no_pre_event_expiry' only when the listing has none:
    pre_event_flag); and 'report_date_estimated' on exit rows whose hold ends at a report date that is not
    confirmed (report_date_estimated). The wide file also carries hold_to_report (the hold ends at the next
    report, not at the 63-session cap) and n_pre_planned (the pre-event expiries the listing allowed);
  - the SMH call rows are resolved on an observable event (smhcall.EVENT_A10: the contract's traded high reaching the
    limit; callres.py), of which P, Q and B0 price a stricter proxy, the contract's mark reaching it (smhcall.py).
The A10 columns are written after the pre-A10 ones, whose order and values are unchanged.

  python -m research.edge.live --run am|pm [--names NVDA,MU] [--paths 20000] [--tag test] [--replay RUN_ID]

Outputs (one forecast file per run; the CSV is the record):
  outputs/edge/runs/<origin>_<run>.csv           tidy: one row per name-event (model, market, owner, other)
  outputs/edge/runs/<origin>_<run>.wide.csv      the same numbers, one row per name (a view)
  outputs/edge/runs/<origin>_<run>.manifest.json versions, hashes, data times, flags, timings
Raw inputs (git-ignored): data/raw/edge/yahoo_live/, data/raw/edge/chains/<run id>/, earnings snapshots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zlib
import math
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import chains, data, evalp, livedata, pb1, pmodel, prodfit, qfhs, qmodel, simlive

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
RAW = ROOT / "data" / "raw" / "edge"
LIVE_YAHOO = RAW / "yahoo_live"
CHAIN_DIR = RAW / "chains"
NY = "America/New_York"
ENGINE = "edge-live-1.4"            # Amendment A10: gap attribution, vol state, B1S challenger, flags
UP, DN, HMAX = evalp.UP, evalp.DN, evalp.HMAX
N_PATHS = 20000
N_CAL = 6000
MIN_FRONT = 2            # sessions to the nearest usable expiry (Amendment A2)
MAX_PRE = 3              # pre-event expiries per name for Q
BATCH = 12               # names per simulation batch (one process each)
LM_ITERS = 8             # Levenberg-Marquardt iterations of the Q calibration
WORKERS = 4
OWNER_R = 0.045
SEED = 20261211
X3 = 3.0
# Amendment A4: the market (Q) column is withheld when its inputs are unusable
Q_GATE = {"z_rms": 3.0, "spot_mismatch": 0.03, "min_quotes": 6, "iv_rmse": 0.15, "kappa_err": 0.10}
# downloaded with the names; TGTX only for the events part and its scoring (it is not in the fit, so it is never
# forecast as an exit; Amendment A9)
EXTRA_BARS = ["SMH", "SPY", "QQQ", "TGTX"]
# Amendment A10: the B1S challenger, 'shrinkage toward the 252-day vol' (not a post-spike correction: on section 6's
# 2024-25 selection rows it gained about as much when t63/t252 < 1.25). Its weight k_H on the trailing-252 variance
# by hold length H: QLIKE fits of the next-H-session realized variance on the 134 names + SMH, forward windows ending
# by 2025-12-31, frozen (the walk-forward rule's fit through 2025; at H = 63 k rose from 0.31 to 0.49 when 2025 was
# added; this k itself has never been scored). Linear in H between the anchors, flat outside; since the variance is
# affine in k, this equals interpolating the anchors' variances linearly in H. B1's post-spike over-forecast of
# variance is itself not stable across years (per-date mean RV/t63^2 after spikes at h = 63: 0.674 in 2023, 1.051 in
# 2024, 0.560 in 2025; PREREG_P.md A10 (d)).
B1S_K = ((5, 0.34), (21, 0.40), (63, 0.49))
T252_MIN_OBS = 100           # returns needed for the trailing-252 vol (the fits' convention)
# report dates the calendar has confirmed: listed by Robinhood (its own date, possibly with Nasdaq's timing). Nasdaq-only
# dates (date_unconfirmed) and A2's estimates (date_estimated) are not confirmed (Amendment A10)
CONFIRMED_REPORT_SOURCES = ("robinhood", "robinhood+nasdaq_timing")
# columns Amendment A10 adds to the wide file; written after the pre-A10 columns, whose order is unchanged
A10_WIDE = (["sigma_T252_ann", "vol_state", "sd_b1s", "sigma_B1S_ann", "vol_ratio_b1_iv", "hold_to_report",
             "n_pre_planned"]
            + [f"{p}_{c}" for p in ("pivh", "pivhrf", "b1s") for c in ("target", "stop", "time", "e_ret")]
            + [f"{g}_{c}" for c in ("target", "stop", "e_ret") for g in ("gapvol", "gapdrift", "gaprest")])


def trailing_vol_n(p, i0: int, j: int, n: int, min_obs: int) -> float:
    """evalp.trailing_vol with a minimum count: std (ddof 1) of the prior n close-to-close log returns through the
    origin, own-earnings days excluded; NaN with fewer than min_obs returns."""
    r = p.r[max(0, i0 - n + 1): i0 + 1, j]
    e = p.earn[max(0, i0 - n + 1): i0 + 1, j]
    r = r[np.isfinite(r) & ~e]
    return float(np.std(r, ddof=1)) if len(r) >= min_obs else np.nan


def b1s_k(H: float) -> float:
    """B1S's weight on the trailing-252 variance for a hold of H sessions (B1S_K, linear in H, flat outside)."""
    return float(np.interp(H, [h for h, _ in B1S_K], [k for _, k in B1S_K]))


def b1s_sd(t63: float, t252: float, H: int) -> float:
    """Amendment A10 challenger B1S's daily vol: sqrt((1 - k_H) t63^2 + k_H t252^2); NaN without both inputs."""
    if not (np.isfinite(t63) and np.isfinite(t252)) or t63 <= 0 or t252 <= 0 or not H or H < 1:
        return np.nan
    k = b1s_k(H)
    return math.sqrt((1.0 - k) * t63 ** 2 + k * t252 ** 2)


def a10_vol_fields(p, i0: int, j: int, sd: float, H: int) -> dict:
    """Amendment A10 per-name vol fields: the trailing-252 vol, the vol state t63/t252 (>= 1.25 after a vol spike)
    and the B1S challenger's daily and annual vol for this name's hold of H sessions. sd is B1's trailing-63 vol."""
    t252 = trailing_vol_n(p, i0, j, 252, T252_MIN_OBS)
    sds = b1s_sd(sd, t252, H)
    ok = np.isfinite(sd) and np.isfinite(t252) and t252 > 0
    return {"sigma_T252_ann": float(t252 * math.sqrt(252)) if np.isfinite(t252) else np.nan,
            "vol_state": float(sd / t252) if ok else np.nan,
            "sd_b1s": sds, "sigma_B1S_ann": float(sds * math.sqrt(252)) if np.isfinite(sds) else np.nan}


def a10_last(df: pd.DataFrame) -> pd.DataFrame:
    """The wide file with Amendment A10's columns after the pre-A10 ones (whose order is unchanged)."""
    new = [c for c in A10_WIDE if c in df.columns]
    return df[[c for c in df.columns if c not in new] + new]


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).tz_localize(None)


def log(msg: str) -> None:
    print(f"[{ny_now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------ sessions

def run_origin(run: str, now: pd.Timestamp) -> pd.Timestamp:
    """am: the last session whose close has happened (today after 16:30 NY, else the session before);
    pm: today (must be a session)."""
    lc = livedata._livecal()
    today = now.normalize()
    is_today = bool(lc.is_session(pd.DatetimeIndex([today]))[0])
    if run == "pm":
        if not is_today:
            raise SystemExit(f"{today:%Y-%m-%d} is not a session: no pm run")
        return today
    if is_today and now >= today + pd.Timedelta(hours=16, minutes=30):
        return today
    past = lc.sessions_between(today - pd.Timedelta(days=12), today - pd.Timedelta(days=1))
    return past[-1]


# ------------------------------------------------------------------ bars

def bar_base(before: pd.Timestamp, fallback: Path) -> tuple[pd.DataFrame, Path]:
    """The refresh base: the record's newest bar file by information time (data.record_bar_files), cut to
    complete sessions before `before`, else `fallback` cut the same way. The origin's own bar therefore always
    comes from the run's fresh download, and a failed download shows as a missing origin bar instead of letting
    a pm file's 2:53pm bar stand as the close (Amendment A9)."""
    files = data.record_bar_files(LIVE_YAHOO)
    if files:
        base, b_origin, b_run = files[-1]
    else:
        base, b_origin, b_run = fallback, None, "am"
    d = pd.read_parquet(base)
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    if b_origin is not None:
        d = data.complete_sessions(d, b_origin, b_run)
    return d[d["date"] < pd.Timestamp(before).normalize()].reset_index(drop=True), base


def write_parquet_atomic(d: pd.DataFrame, fn: Path) -> None:
    """Write under a temporary name the record pattern does not match, then rename: a reader running beside the
    writer (pressure reads live's bar file) sees the old file or the new one, never a half-written one (A9)."""
    tmp = fn.with_name(fn.name + ".tmp")
    d.to_parquet(tmp, index=False)
    os.replace(tmp, fn)


def bar_file_name(prefix: str, t0: pd.Timestamp, run: str, tag: str = "") -> str:
    """<prefix>_<origin>_<run>.parquet for the record; tagged development runs add _<tag> so that they never
    replace, or become, the record's bar files (Amendment A9)."""
    return f"{prefix}_{t0:%Y%m%d}_{run}" + (f"_{tag}" if tag else "") + ".parquet"


def refresh_bars(tickers: list, run: str, t0: pd.Timestamp, tag: str = "") -> tuple[Path, dict]:
    """Yahoo daily bars: the newest record file (else the pre-registration file), cut to complete sessions before
    the origin, plus the last 12 days, split re-downloads, rows after the origin dropped. Saved as
    yahoo_live/daily_<origin>_<run>[_<tag>].parquet."""
    import yfinance as yf
    LIVE_YAHOO.mkdir(parents=True, exist_ok=True)
    bdf, base = bar_base(t0, prodfit.PREREG_FILE)
    d, info = livedata.refresh_daily(tickers, days=12, base_df=bdf)
    info["base"] = base.name
    info["base_cut_before"] = f"{t0:%Y-%m-%d}"
    recent = d[d["date"] >= t0 - pd.Timedelta(days=14)]
    split = sorted(recent.loc[pd.to_numeric(recent.get("stock_splits"), errors="coerce").fillna(0) > 0, "ticker"].unique())
    info["split_redownload"] = split
    for t in split:
        x = yf.download(t, start="2021-01-01", auto_adjust=False, actions=True, progress=False)
        if isinstance(x.columns, pd.MultiIndex):
            x.columns = x.columns.get_level_values(0)
        x.columns = [c.lower().replace(" ", "_") for c in x.columns]
        x = x.reset_index().rename(columns={"Date": "date"})
        x["date"] = pd.to_datetime(x["date"]).dt.tz_localize(None).dt.normalize()
        x["ticker"] = t
        d = pd.concat([d[d["ticker"] != t], x[[c for c in d.columns if c in x.columns]]], ignore_index=True)
    d = d[d["date"] <= t0].sort_values(["ticker", "date"]).reset_index(drop=True)
    d, info["close_from_intraday"] = fill_origin_close(d, t0, tickers)
    d = d[d["close"].notna() | (d["date"] < t0)]
    fn = LIVE_YAHOO / bar_file_name("daily", t0, run, tag)
    write_parquet_atomic(d, fn)
    # over the names this run downloaded (the base also holds tickers no run downloads any more)
    last = d[d["ticker"].isin(tickers)].dropna(subset=["close"]).groupby("ticker")["date"].max()
    last = last.reindex(sorted(set(tickers)))
    info["missing_origin_bar"] = sorted(last[~(last >= t0)].index.tolist())
    info["file"] = fn.name
    info["sha256"] = hashlib.sha256(fn.read_bytes()).hexdigest()
    return fn, info


def fill_origin_close(d: pd.DataFrame, t0: pd.Timestamp, tickers: list | None = None) -> tuple[pd.DataFrame, list]:
    """Yahoo's daily file sometimes has no close for the latest session for hours after the close, and
    refresh_daily drops such rows. Fill the bar from the session's 5-minute bars: a t0 row with a missing close
    (and any missing open/high/low), and, given `tickers` (the names this run downloaded), a downloaded name with
    no t0 row at all, since the refresh base is cut before t0 and nothing else supplies one (Amendment A9). The
    filled names are flagged (close_from_intraday); a name the 5-minute data cannot fill stays without an origin
    bar."""
    bad = d[(d["date"] == t0) & d["close"].isna()]["ticker"].tolist()
    absent = []
    if tickers is not None:
        have = set(d.loc[d["date"] == t0, "ticker"])
        absent = [t for t in dict.fromkeys(tickers) if t not in have]
    if not bad and not absent:
        return d, []
    try:
        ib = livedata.intraday_bar(bad + absent)
    except Exception:
        ib = pd.DataFrame()
    ib = ib[ib["date"] == t0].set_index("ticker") if len(ib) else ib
    filled = []
    for t in bad:
        if len(ib) == 0 or t not in ib.index:
            continue
        m = (d["ticker"] == t) & (d["date"] == t0)
        for c in ("open", "high", "low"):
            if d.loc[m, c].isna().any():
                d.loc[m, c] = ib.loc[t, c]
        d.loc[m, "close"] = ib.loc[t, "close"]
        d.loc[m, "high"] = np.maximum(d.loc[m, "high"], ib.loc[t, "close"])
        d.loc[m, "low"] = np.minimum(d.loc[m, "low"], ib.loc[t, "close"])
        filled.append(t)
    add = [{"ticker": t, "date": t0, **{c: float(ib.loc[t, c]) for c in ("open", "high", "low", "close")}}
           for t in absent if len(ib) and t in ib.index]
    if add:
        d = pd.concat([d, pd.DataFrame(add)], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
        filled += [a["ticker"] for a in add]
    return d, filled


def partial_bar_check(fn: Path, tickers: list, t0: pd.Timestamp) -> dict:
    """pm run: Yahoo's daily download carries today's bar so far; fill names without it from 5-minute bars."""
    d = pd.read_parquet(fn)
    have = set(d.loc[d["date"] == t0, "ticker"])
    need = [t for t in tickers if t not in have]
    info = {"from_daily": len(have & set(tickers)), "from_5m": 0}
    if need:
        ib = livedata.intraday_bar(need)
        ib = ib[ib["date"] == t0]
        if len(ib):
            rows = ib[["ticker", "date", "open", "high", "low", "close"]].copy()
            d = pd.concat([d, rows], ignore_index=True).sort_values(["ticker", "date"])
            write_parquet_atomic(d, fn)
            info["from_5m"] = int(len(rows))
    return info


# ------------------------------------------------------------------ earnings

def robinhood_snapshots() -> pd.DataFrame:
    """Every point-in-time Robinhood earnings snapshot saved by model 1's routine (data/raw/earnings_pit)."""
    rows = []
    for fn in sorted((ROOT / "data" / "raw" / "earnings_pit").glob("2*.json")):
        try:
            x = json.load(open(fn))
        except Exception:
            continue
        inp = x.get("input", {})
        res = ((x.get("payload") or {}).get("data") or {}).get("results") or []
        for r in res:
            rep = r.get("report") or {}
            if not rep.get("date"):
                continue
            rows.append({"ticker": r.get("symbol"), "report_date": pd.Timestamp(rep["date"]),
                         "timing": rep.get("timing"), "verified": rep.get("verified"),
                         "actual": (r.get("eps") or {}).get("actual"), "fetched_utc": x.get("fetched_utc"),
                         "window_start": inp.get("start_date"), "window_days": inp.get("days"), "file": fn.name})
    return pd.DataFrame(rows)


NASDAQ_FALLBACK_MADE_DAYS = 7    # Amendment A12: a cached scan made on a NY date from today - 7 days through today
NASDAQ_FALLBACK_FROM_DAYS = 10   # ... whose window starts on a date from this window's start - 10 days through it


def nasdaq_calendar(names: list, t0: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    """Nasdaq's public calendar from 25 days before the origin to 120 days after; one scan per NY day.

    Amendment A12: if the scan fails after its retries (livedata.nasdaq_day raises RuntimeError), the newest readable,
    non-empty cached scan made on a New York date from today - NASDAQ_FALLBACK_MADE_DAYS days through today, whose
    window starts on a date from this window's start - NASDAQ_FALLBACK_FROM_DAYS days through this window's start, is
    used instead (nasdaq_fallback); its file name is returned with the prefix "fallback:", which lands in the live
    manifest (earnings.nasdaq_file), the events manifest (inputs.calendar.nasdaq_file) and the snapshot's completion
    record (plan.calendar.nasdaq_file). With no such scan the failure is raised as before."""
    d = RAW / "earnings_next"
    d.mkdir(parents=True, exist_ok=True)
    today = ny_now().normalize()
    tag = f"from{t0 - pd.Timedelta(days=25):%Y%m%d}"
    for fn in sorted(d.glob(f"nasdaq_*_{tag}.csv"), reverse=True):
        ts = pd.Timestamp(fn.name.split("_")[1], tz="UTC").tz_convert(NY).tz_localize(None)
        if ts.normalize() == today:
            return pd.read_csv(fn, parse_dates=["report_date"]), fn.name
    start = t0 - pd.Timedelta(days=25)
    try:
        df = livedata.scan_earnings(names, start, days=145, spacing=0.35)
    except RuntimeError as ex:
        fb = nasdaq_fallback(d, start, today)
        if fb is None:
            raise
        df, fn = fb
        print(f"[A12] Nasdaq calendar scan failed ({ex}); using the cached scan {fn.name}", file=sys.stderr)
        return df, f"fallback:{fn.name}"
    fn = livedata.save_earnings_snapshot(df, start)
    return df, fn.name


def nasdaq_fallback(d: Path, start: pd.Timestamp, today: pd.Timestamp):
    """A12: (rows, path) of the newest readable, non-empty cached Nasdaq scan made on a NY date from
    today - NASDAQ_FALLBACK_MADE_DAYS days through today whose window starts on a date from
    start - NASDAQ_FALLBACK_FROM_DAYS days through start, with its rows before start dropped; None if there is none.
    Such a scan misses report dates scheduled, moved or cancelled after it was made (a moved or cancelled date stays
    in), and at most the last NASDAQ_FALLBACK_FROM_DAYS days of the 145-day window (about 120 days ahead)."""
    lo_made = today - pd.Timedelta(days=NASDAQ_FALLBACK_MADE_DAYS)
    lo_from = start - pd.Timedelta(days=NASDAQ_FALLBACK_FROM_DAYS)
    cands = []
    for fn in d.glob("nasdaq_*_from*.csv"):
        parts = fn.stem.split("_")
        if len(parts) != 3 or not parts[2].startswith("from"):
            continue
        try:
            made = pd.Timestamp(parts[1], tz="UTC").tz_convert(NY).tz_localize(None)
            frm = pd.Timestamp(parts[2][4:])
        except (ValueError, TypeError):
            continue
        if lo_made <= made.normalize() <= today and lo_from <= frm <= start:
            cands.append((made, fn))
    for made, fn in sorted(cands, key=lambda c: c[0], reverse=True):
        try:
            df = pd.read_csv(fn, parse_dates=["report_date"])
        except Exception:                       # unreadable or empty file: try the next newest
            continue
        if df.empty or "report_date" not in df or not pd.api.types.is_datetime64_any_dtype(df["report_date"]):
            continue
        return df[df["report_date"] >= start].reset_index(drop=True), fn
    return None


def calendar_live(names: list, t0: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(recent report rows for the variance filter, next-report table per name, info)."""
    nd, nfile = nasdaq_calendar(names, t0)
    rh = robinhood_snapshots()
    hist = [data.earnings_calendar_all()[["ticker", "report_date"]]]
    if len(rh):
        hist.append(rh[rh["report_date"] <= t0][["ticker", "report_date"]])
    if len(nd):
        hist.append(nd[nd["report_date"] <= t0][["ticker", "report_date"]])
    hist = pd.concat(hist, ignore_index=True)
    info = {"nasdaq_file": nfile, "robinhood_files": int(rh["file"].nunique()) if len(rh) else 0}
    # past reports (variance filter): Robinhood rows with an actual, Nasdaq rows up to the origin
    past = []
    if len(rh):
        x = rh[rh["report_date"] <= t0].sort_values("fetched_utc").drop_duplicates(["ticker", "report_date"], keep="last")
        past.append(x[["ticker", "report_date", "timing"]].assign(source="robinhood"))
    if len(nd):
        past.append(nd[nd["report_date"] <= t0][["ticker", "report_date", "timing"]].assign(source="nasdaq"))
    past = pd.concat(past, ignore_index=True).drop_duplicates(["ticker", "report_date"]) if past else pd.DataFrame()
    # next report: the latest Robinhood window first (verified dates), Nasdaq beyond it
    rows = []
    latest = rh[rh["fetched_utc"] == rh["fetched_utc"].max()] if len(rh) else rh
    w0 = pd.Timestamp(latest["window_start"].iloc[0]) if len(latest) else None
    w1 = w0 + pd.Timedelta(days=int(latest["window_days"].iloc[0])) if len(latest) else None
    info["robinhood_window"] = [str(w0.date()), str(w1.date())] if w0 is not None else None
    for nm in names:
        cand = []
        if len(latest):
            r = latest[(latest["ticker"] == nm) & ((latest["report_date"] > t0) |
                                                    ((latest["report_date"] == t0) & (latest["timing"] != "am")))]
            for x in r.itertuples():
                cand.append((x.report_date, x.timing if isinstance(x.timing, str) else None, "robinhood", bool(x.verified)))
        if len(nd):
            r = nd[(nd["ticker"] == nm) & ((nd["report_date"] > t0) |
                                            ((nd["report_date"] == t0) & (nd["timing"] != "am")))]
            for x in r.itertuples():
                cand.append((x.report_date, x.timing if isinstance(x.timing, str) else None, "nasdaq", False))
        flags = []
        if not cand:
            est = estimate_next_report(nm, t0, hist)
            if est is None:
                rows.append({"name": nm, "report_date": pd.NaT, "timing": None, "source": "none", "flags": ""})
            else:
                rows.append({"name": nm, "report_date": est, "timing": None, "source": "estimated",
                             "flags": "date_estimated"})
            continue
        cand.sort(key=lambda c: c[0])
        first = cand[0]
        rh_c = [c for c in cand if c[2] == "robinhood"]
        nd_c = [c for c in cand if c[2] == "nasdaq"]
        if w0 is not None and nd_c and nd_c[0][0] < w1:
            if not rh_c:
                flags.append(f"nasdaq_only_in_rh_window:{nd_c[0][0]:%Y-%m-%d}")
            elif rh_c[0][0] != nd_c[0][0]:
                flags.append(f"date_conflict:rh={rh_c[0][0]:%Y-%m-%d},nasdaq={nd_c[0][0]:%Y-%m-%d}")
        if rh_c and nd_c and rh_c[0][0] == nd_c[0][0] and rh_c[0][1] is None and nd_c[0][1]:
            first = (first[0], nd_c[0][1], "robinhood+nasdaq_timing", first[3])
        if first[2] == "nasdaq":
            flags.append("date_unconfirmed")
        rows.append({"name": nm, "report_date": first[0], "timing": first[1], "source": first[2], "flags": ";".join(flags)})
    return past, pd.DataFrame(rows), info


def estimate_next_report(nm: str, t0: pd.Timestamp, hist: pd.DataFrame) -> pd.Timestamp | None:
    """Amendment A2: no listed date -> the same fiscal quarter's report a year earlier + 364 days, moved
    7 days earlier (the hold ends before the likely date). None when the name has no history."""
    d = sorted(set(pd.to_datetime(hist.loc[hist["ticker"] == nm, "report_date"])))
    if not d:
        return None
    past = [x for x in d if x <= t0]
    floor = max(t0, past[-1] + pd.Timedelta(days=60)) if past else t0
    c = [x + pd.Timedelta(days=364) for x in d if x + pd.Timedelta(days=364) > floor]
    if not c:
        return None
    return max(min(c) - pd.Timedelta(days=7), t0 + pd.Timedelta(days=1))


def reaction_days(feat: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Own-earnings reaction sessions: the stored calendar (data.earnings_reaction_days) plus recent rows."""
    base = data.earnings_reaction_days(feat)
    sessions = pd.DatetimeIndex(sorted(feat["date"].unique()))
    out = []
    for r in recent.itertuples():
        tms = [r.timing] if r.timing in ("am", "pm") else ["am", "pm"]
        for tm in tms:
            s = data.reaction_session(pd.Timestamp(r.report_date), tm, sessions)
            if s is not None:
                out.append((r.ticker, s, f"live-{r.source}"))
    add = pd.DataFrame(out, columns=["ticker", "date", "source"])
    return pd.concat([base, add], ignore_index=True).drop_duplicates(["ticker", "date"])


# ------------------------------------------------------------------ P state

def build_state(fit, dfile: Path, names: list, recent: pd.DataFrame, t0: pd.Timestamp):
    """Panel through the origin bar and the production model's filtered state for the next session."""
    d = data.apply_listing_start(data.load_daily(dfile))
    d = d[d["date"] <= t0]
    f = data.bar_features(d)
    fu = f[f.ticker.isin(names)]
    p = pmodel.build_panel(fu, reaction_days(fu, recent), names)
    vp = fit.params
    tg = np.array([vp.target[n] for n in names])
    ra = np.array([vp.rv_ratio[n] for n in names])
    s2, q = pmodel.filter_variance(p, vp.kind, vp.a, vp.g, vp.b, tg, ra, None, vp.rho, vp.phi, return_q=True)
    return p, s2[len(p.dates)], q[len(p.dates)]


# ------------------------------------------------------------------ horizons and expiries

def horizon(t0: pd.Timestamp, rep: dict, fut: pd.DatetimeIndex) -> tuple[int, pd.Timestamp]:
    """Sessions from t0+1 through the time-exit session (PREREG section 1, Amendment A1) and that session."""
    sessions = pd.DatetimeIndex([t0]).append(fut)
    if rep is None or pd.isna(rep.get("report_date")):
        return HMAX, fut[HMAX - 1]
    cal = pd.DataFrame({"ticker": ["X"], "report_date": [pd.Timestamp(rep["report_date"])], "timing": [rep.get("timing")]})
    H = evalp.horizon_for(t0, "X", cal, sessions)
    return H, (fut[H - 1] if H >= 1 else t0)


def reaction_session_of(rep: dict, fut: pd.DatetimeIndex) -> pd.Timestamp | None:
    if rep is None or pd.isna(rep.get("report_date")):
        return None
    E = pd.Timestamp(rep["report_date"])
    i = fut.searchsorted(E)
    if i >= len(fut):
        return None
    if rep.get("timing") == "pm" and fut[i] == E:
        return fut[i + 1] if i + 1 < len(fut) else None
    return fut[i]


def is_monthly(e: pd.Timestamp) -> bool:
    if e.weekday() == 4 and 15 <= e.day <= 21:
        return True
    nxt = e + pd.Timedelta(days=1)
    return e.weekday() == 3 and nxt.weekday() == 4 and 15 <= nxt.day <= 21 and not livedata._livecal().is_session(pd.DatetimeIndex([nxt]))[0]


def plan_expiries(exps: list, fut: pd.DatetimeIndex, H: int, exit_day: pd.Timestamp, react: pd.Timestamp | None,
                  extra_n: tuple = ()) -> dict:
    """Pre-event expiries for Q (front, mid, last; at most MAX_PRE), the expiry nearest the exit for B0, and any
    monthly expiries nearest the session counts in extra_n (SMH call rows)."""
    def n_of(e):
        return int(fut.searchsorted(e, side="right"))
    listed = sorted(e for e in exps if n_of(e) >= 1)
    pre = []
    for e in listed:
        n = n_of(e)
        if n < MIN_FRONT:
            continue
        if react is not None and e >= react:
            continue
        if H < HMAX and e > exit_day:
            continue
        if H == HMAX and n > 100:
            continue
        pre.append((n, e))
    chosen = []
    if pre:
        front = pre[0]
        if H < HMAX:
            last = pre[-1]
        else:
            ge = [x for x in pre if x[0] >= H]
            last = ge[0] if ge else pre[-1]
        chosen = [front] if front == last else [front, last]
        if MAX_PRE >= 3:
            inner = [x for x in pre if front[0] < x[0] < last[0]]
            if inner:
                mid = min(inner, key=lambda x: abs(x[0] - 0.5 * (front[0] + last[0])))
                chosen = [front, mid, last]
    b0 = min(listed, key=lambda e: (abs((e - exit_day).days), e)) if listed else None
    extra = {}
    for k in extra_n:
        m = [e for e in listed if is_monthly(e)]
        if m:
            extra[k] = min(m, key=lambda e: (abs(n_of(e) - k), e))
    return {"pre": chosen, "b0": b0, "extra": extra, "n_of": {e: n_of(e) for e in listed}}


# ------------------------------------------------------------------ chains

def fetch_plans(names: list, plans_fn, pacer: chains.Pacer, run_id: str) -> dict:
    """For each name: Yahoo expiry list, the planned expiries' chains (raw, archived) and the quote time."""
    import yfinance as yf
    out = {}
    cdir = CHAIN_DIR / run_id
    cdir.mkdir(parents=True, exist_ok=True)
    for i, nm in enumerate(names):
        rec = {"error": None}
        try:
            t = yf.Ticker(nm)
            exps = chains.yahoo_expiries(t, pacer)
            plan = plans_fn(nm, exps)
            need = sorted({e for _, e in plan["pre"]} | ({plan["b0"]} if plan["b0"] is not None else set())
                          | set(plan["extra"].values()))
            raw, under = {}, {}
            for e in need:
                ch = pacer.call(t.option_chain, e.strftime("%Y-%m-%d"))
                raw[e] = (ch.calls, ch.puts)
                under = ch.underlying or under
                ch.calls.assign(side="C").to_parquet(cdir / f"{nm}_{e:%Y%m%d}_C.parquet", index=False)
                ch.puts.assign(side="P").to_parquet(cdir / f"{nm}_{e:%Y%m%d}_P.parquet", index=False)
            rec.update(plan=plan, raw=raw, underlying={k: under.get(k) for k in
                       ("regularMarketPrice", "regularMarketTime", "bid", "ask", "regularMarketPreviousClose")},
                       fetched=ny_now())
            json.dump({"expiries": [f"{e:%Y-%m-%d}" for e in exps], "underlying": rec["underlying"],
                       "fetched": f"{rec['fetched']:%Y-%m-%d %H:%M:%S}"}, open(cdir / f"{nm}_meta.json", "w"), default=str)
        except Exception as ex:   # one name's failure must not stop the run
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
        out[nm] = rec
        if (i + 1) % 20 == 0:
            log(f"  chains {i + 1}/{len(names)} (calls {pacer.calls}, retries {pacer.retries})")
    return out


def replay_plans(names: list, plans_fn, run_dir: str, t0: pd.Timestamp, S0: dict) -> dict:
    """The same inputs from archived chains (data/raw/edge/chains/<run>/): the am record run's evening close
    snapshot (snapshot.py, Amendment A7), or an earlier run's chains in development."""
    cdir = CHAIN_DIR / run_dir
    out = {}
    for nm in names:
        files = sorted(cdir.glob(f"{nm}_2*_C.parquet"))
        if not files:
            out[nm] = {"error": "not_in_replay"}
            continue
        mfn = cdir / f"{nm}_meta.json"
        meta = json.load(open(mfn)) if mfn.exists() else {}
        exps = [pd.Timestamp(x) for x in meta.get("expiries", [])] or \
            [pd.Timestamp(f.name.split("_")[1]) for f in files]
        plan = plans_fn(nm, exps)
        raw = {}
        for e in sorted({e for _, e in plan["pre"]} | ({plan["b0"]} if plan["b0"] is not None else set())
                        | set(plan["extra"].values())):
            c, p_ = cdir / f"{nm}_{e:%Y%m%d}_C.parquet", cdir / f"{nm}_{e:%Y%m%d}_P.parquet"
            if c.exists() and p_.exists():
                raw[e] = (pd.read_parquet(c), pd.read_parquet(p_))
        plan["pre_planned"] = list(plan["pre"])      # A10: what the listing allowed, before the archive filter
        plan["pre"] = [(n, e) for n, e in plan["pre"] if e in raw]
        und = meta.get("underlying") or {"regularMarketPrice": S0[nm]}
        out[nm] = {"error": None, "plan": plan, "raw": raw, "underlying": und,
                   "fetched": pd.Timestamp(meta["fetched"]) if meta.get("fetched") else t0 + pd.Timedelta(hours=16)}
    return out


def quote_time(rec: dict) -> pd.Timestamp:
    """New York time of the quotes: the underlying's regular-market time when present, else the fetch time."""
    ts = (rec.get("underlying") or {}).get("regularMarketTime")
    if ts:
        try:
            return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(NY).tz_localize(None)
        except Exception:
            pass
    return rec["fetched"]


def smile_sigma(e: chains.Expiry, K) -> np.ndarray:
    """Implied vol at strikes K: total vol linear in log-moneyness between quotes, flat outside."""
    q = e.quotes.sort_values("k")
    k = np.log(np.asarray(K, float) / e.F)
    s = np.interp(k, q["k"].to_numpy(), q["s"].to_numpy())
    return s / math.sqrt(e.T)


def smile_cdf(e, K: float) -> float:
    """Q(S_T <= K) from the smile: d Put / dK / D by central difference on the interpolated smile."""
    q = e.quotes.sort_values("k")
    h = 1e-3 * e.F

    def put(x):
        s = np.interp(math.log(x / e.F), q["k"].to_numpy(), q["s"].to_numpy())
        return float(chains.b76_price(e.F, x, e.D, s, False))
    if K - h <= 0:
        return 0.0
    return float(np.clip((put(K + h) - put(K - h)) / (2 * h * e.D), 0.0, 1.0))


def b0_sigma(e: chains.Expiry, calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> tuple[float, float]:
    """The owner's sigma: the mean of the call and put implied vols at the listed strike nearest spot
    (Black-76 from mids with this expiry's parity forward; the broker's own IV field is not used)."""
    c = chains.clean_side(calls, True)
    p = chains.clean_side(puts, False)
    strikes = sorted(set(c["K"]) | set(p["K"]))
    if not strikes:
        return np.nan, np.nan
    K = min(strikes, key=lambda x: abs(x - spot))
    vols = []
    for df, is_call in ((c, True), (p, False)):
        r = df[df["K"] == K]
        if len(r):
            s = chains.implied_total_vol(r["mid"].to_numpy(), e.F, K, e.D, np.array([is_call]))[0]
            if np.isfinite(s):
                vols.append(s / math.sqrt(e.T))
    return (float(np.mean(vols)) if vols else np.nan), float(K)


# ------------------------------------------------------------------ simulation helpers

def kappa_matrix(kint: np.ndarray, ns: list, Hk: int) -> np.ndarray:
    out = np.empty(Hk)
    prev = 0
    for k, n in enumerate(ns):
        out[prev:n] = kint[k]
        prev = n
    out[prev:] = kint[len(ns) - 1]
    return out


def calibrate_kappas(bp, kind, prm, st: dict, qn: list, n_paths: int, seed, iters: int = 4, k0: list | None = None):
    """Fixed point per name: interval kappas so the simulated ATM straddle at each pre-event expiry matches
    the market's (qmodel.calibrate_kappas, on the per-name engine). qn[i] = list of (n, Expiry); k0: warm
    start (per name arrays)."""
    J = len(qn)
    kint = [np.ones(len(x)) for x in qn] if k0 is None else [np.array(k, float).copy() for k in k0]
    K = max(len(x) for x in qn)
    Hk = max(x[-1][0] for x in qn)
    cps = np.array([[n for n, _ in x] + [x[-1][0]] * (K - len(x)) for x in qn])
    tgt = [np.array([qmodel.straddle_norm_from_w(e.atm_w) for _, e in x]) for x in qn]
    jj = np.repeat(np.arange(J), n_paths)
    Vint, flags = None, [[] for _ in range(J)]
    for it in range(iters + 1):
        kap = np.array([kappa_matrix(kint[i], [n for n, _ in qn[i]], Hk) for i in range(J)])
        sim = simlive.simulate(simlive.add_segment_cgf(bp), jj, kind, prm, st["w"], st["s2"], st["q"], st["ratio"],
                               st["mu_q"], np.ones(J, int), np.random.default_rng([*np.atleast_1d(seed).tolist(), 7, it]),
                               kappa=kap, checkpoints=cps, s2_cap=st["cap"], split=True)
        cp = sim["cp"].reshape(J, n_paths, K)
        if it == 0:
            Vint = []
            for i in range(J):
                m = len(qn[i])
                lv = np.log(cp[i, :, :m]).var(axis=0)
                Vint.append(np.maximum(np.diff(np.r_[0.0, lv]) / kint[i] ** 2, 1e-8))   # per-interval variance at kappa = 1
        if it == iters:
            break
        for i in range(J):
            m = len(qn[i])
            x = cp[i, :, :m]
            eng = np.abs(x / x.mean(axis=0) - 1.0).mean(axis=0)
            v = np.cumsum(kint[i] ** 2 * Vint[i])
            vstar = (tgt[i] / (eng / np.sqrt(v))) ** 2
            inc = np.diff(np.r_[0.0, vstar])
            if np.any(inc <= 0):
                if "calendar_inversion" not in flags[i]:
                    flags[i].append("calendar_inversion")
                inc = np.maximum(inc, 0.05 * Vint[i])
            kint[i] = np.sqrt(inc / Vint[i])
    # achieved straddle error of the final kappas (relative)
    err = []
    for i in range(J):
        m = len(qn[i])
        x = cp[i, :, :m]
        eng = np.abs(x / x.mean(axis=0) - 1.0).mean(axis=0)
        err.append(float(np.max(np.abs(eng / tgt[i] - 1.0))))
    return kint, flags, err


def model1_f2(t0: pd.Timestamp, run: str, fut: pd.DatetimeIndex) -> dict | None:
    """Model 1's per-name probability of x >= 3 for the session after the origin (its F2 layer), when its
    file for that session exists (the 6:12am run; context only, not a candidate: A2)."""
    fn = ROOT / "outputs" / "live" / f"layers_{fut[0]:%Y-%m-%d}.json"
    if not fn.exists():
        return None
    try:
        st = json.load(open(fn))["F2"]["stocks"]
    except Exception:
        return None
    out = {}
    for k, v in st.items():
        x = v.get("q_F2", v.get("q_v3")) if isinstance(v, dict) else v
        if isinstance(x, (int, float)):
            out[k] = float(x)
    return out


def kelly_half(ret: np.ndarray, w: np.ndarray | None = None, cash: np.ndarray | float = 0.0) -> float:
    return 0.5 * qmodel.kelly_fraction(ret - cash, w, 0.0, 1.0)


def wsum(w, x):
    return float(np.sum(w * x)) if w is not None else float(np.mean(x))


# ------------------------------------------------------------------ main pipeline

def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["am", "pm"], required=True)
    ap.add_argument("--names", default=None)
    ap.add_argument("--paths", type=int, default=N_PATHS)
    ap.add_argument("--kind", default=None, help="production fit kind (default: the newest prod_*.pkl)")
    ap.add_argument("--tag", default="", help="suffix for test runs (not the record)")
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--no-call", action="store_true")
    ap.add_argument("--replay", default=None, help="reuse archived chains: the am record run reads the evening "
                    "close snapshot <t0>_close (snapshot.py); otherwise development only")
    a = ap.parse_args(argv)
    T_START = time.time()
    timings = {}
    now = ny_now()
    t0 = run_origin(a.run, now)
    run_id = f"{t0:%Y-%m-%d}_{a.run}" + (f"_{a.tag}" if a.tag else "")
    log(f"run {run_id}: origin {t0:%Y-%m-%d}, now {now:%Y-%m-%d %H:%M} NY")
    fit, meta, fit_sha = prodfit.load(a.kind)
    vp = fit.params
    universe = prodfit.universe()
    names = [n for n in (a.names.split(",") if a.names else universe + ["SMH"]) if n in vp.target]
    r_f = livedata.tbill_rate(t0)
    fut = livedata.sessions_after(t0, 140)
    flags_run = []
    if meta.get("provisional"):
        flags_run.append("provisional_fit")

    # 1. bars
    t = time.time()
    dfile, binfo = refresh_bars(sorted(set(names) | set(EXTRA_BARS)), a.run, t0, a.tag)
    if a.run == "pm":
        binfo["partial"] = partial_bar_check(dfile, names, t0)
    timings["bars"] = round(time.time() - t, 1)
    log(f"bars: {binfo['file']} (missing origin bar: {binfo['missing_origin_bar']}; "
        f"filled from 5-minute bars: {binfo['close_from_intraday']})")

    # 2. earnings
    t = time.time()
    recent, nxt, einfo = calendar_live(universe, t0)
    nxt = nxt.set_index("name")
    timings["earnings"] = round(time.time() - t, 1)

    # 3. P state
    t = time.time()
    p, s2T, qT = build_state(fit, dfile, list(vp.target.keys()), recent, t0)
    timings["state"] = round(time.time() - t, 1)
    if p.dates[-1] != t0:
        raise SystemExit(f"panel ends {p.dates[-1]:%Y-%m-%d}, origin {t0:%Y-%m-%d}")
    i0 = len(p.dates) - 1
    col = {n: j for j, n in enumerate(p.names)}

    rows = {}
    for nm in names:
        j = col[nm]
        rep = None if nm not in nxt.index else nxt.loc[nm].to_dict()
        H, exit_day = horizon(t0, rep, fut)
        fl = []
        if rep and rep.get("flags"):
            fl.append(rep["flags"])
        S0 = float(p.close[i0, j])
        if not np.isfinite(S0) or not np.isfinite(s2T[j]):
            fl.append("no_origin_bar")
        rows[nm] = {"name": nm, "kind": "etf" if nm in prodfit.ETFS else "stock", "S0": S0, "H": H,
                    "exit_day": exit_day, "report_date": rep.get("report_date") if rep else pd.NaT,
                    "report_timing": rep.get("timing") if rep else None, "report_source": rep.get("source") if rep else "none",
                    "react": reaction_session_of(rep, fut), "j": j, "flags": fl,
                    "sigma_P_ann": float(np.sqrt(252 * s2T[j])) if np.isfinite(s2T[j]) else np.nan,
                    "sigma_LR_ann": float(np.sqrt(252 * vp.target[nm])), "beta": float(fit.beta[nm]),
                    "sig_mad": evalp.sigma_mad(p, i0, j), "_r_f": r_f}
        sd = evalp.trailing_vol(p, i0, j)
        rows[nm]["sd_b1"] = sd
        rows[nm]["sigma_B1_ann"] = float(sd * math.sqrt(252)) if np.isfinite(sd) else np.nan
        rows[nm].update(a10_vol_fields(p, i0, j, sd, H))
        # A10: the hold ends at the session before the next report's reaction (H set by the report, not the cap)
        react = rows[nm]["react"]
        rows[nm]["hold_to_report"] = bool(H >= 1 and react is not None and H < len(fut) and fut[H] == react)
        if H < 1:
            rows[nm]["flags"].append("report_before_next_close: no trade window")
    live_names = [n for n in names if rows[n]["H"] >= 1 and "no_origin_bar" not in rows[n]["flags"]]
    log(f"{len(live_names)} names with a trade window (of {len(names)})")

    # 4. chains
    t = time.time()
    pacer = chains.Pacer(spacing=a.spacing)

    def plan_fn(nm, exps):
        r = rows[nm]
        return plan_expiries(exps, fut, r["H"], r["exit_day"], r["react"], (63, 42) if nm == "SMH" else ())
    if a.replay:
        ch = replay_plans(live_names, plan_fn, a.replay, t0, {n: rows[n]["S0"] for n in live_names})
    else:
        ch = fetch_plans(live_names, plan_fn, pacer, run_id)
    timings["chains"] = round(time.time() - t, 1)
    log(f"chains done: {pacer.calls} calls, {pacer.retries} retries, {timings['chains']}s")

    # 5. Q inputs per name
    qin = {}
    for nm in live_names:
        r, rec = rows[nm], ch[nm]
        if rec.get("error"):
            r["flags"].append(f"chain_error:{rec['error']}")
            continue
        tq = quote_time(rec)
        spot = float((rec.get("underlying") or {}).get("regularMarketPrice") or r["S0"])
        built = {}
        for e, (calls, puts) in rec["raw"].items():
            ex = chains.build_expiry(nm, e, tq, spot, r_f, calls, puts)
            if ex is not None:
                built[e] = ex
        r["quote_time"] = tq
        r["spot_quote"] = spot
        pre = [(n, built[e]) for n, e in rec["plan"]["pre"] if e in built]
        b0e = rec["plan"]["b0"]
        if b0e in built:
            sig, Kb = b0_sigma(built[b0e], *rec["raw"][b0e], spot)
            r.update(b0_sigma=sig, b0_strike=Kb, b0_expiry=b0e,
                     b0_post_event=bool(r["react"] is not None and b0e >= r["react"]))
        r["n_pre_planned"] = len(rec["plan"].get("pre_planned", rec["plan"]["pre"]))
        if not pre:
            r["flags"].append(pre_event_flag(rec["plan"]))
            continue
        S_impl = pre[0][1].F * pre[0][1].D
        if abs(S_impl / r["S0"] - 1) > 0.0075:
            r["flags"].append(f"spot_mismatch:{S_impl / r['S0'] - 1:+.4f}")
        n_last, e_last = pre[-1]
        mu_q, carry_src = q_carry(pre[0], pre[-1])
        qin[nm] = {"pre": pre, "S_impl": S_impl, "mu_q": mu_q, "built": built, "extra": rec["plan"]["extra"],
                   "n_of": rec["plan"]["n_of"]}
        r.update(S_impl=S_impl, q_carry_src=carry_src, n_front=pre[0][0], front_expiry=pre[0][1].expiry, n_last=n_last,
                 last_expiry=e_last.expiry, iv_front=math.sqrt(pre[0][1].atm_w / pre[0][1].T),
                 iv_last=math.sqrt(e_last.atm_w / e_last.T),
                 iv_h=math.sqrt(max(qmodel.interp_total_var(pre, r["H"]), 1e-8) * 252 / r["H"]) if r["H"] else np.nan,
                 q_extrapolated=max(0, r["H"] - n_last))
        for _, e in pre:
            if e.flags:
                r["flags"].extend(f"{e.expiry:%m%d}:{f}" for f in e.flags)

    # 6. simulate P and Q in batches
    t = time.time()
    res = {}
    batches = [live_names[b:b + BATCH] for b in range(0, len(live_names), BATCH)]
    _WORK.update(fit=fit, rows=rows, qin=qin, s2T=s2T, qT=qT, r_f=r_f, paths=a.paths, t0=t0, run=a.run)
    if WORKERS > 1 and len(batches) > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(WORKERS, len(batches))) as pool:
            for k, out_b in enumerate(pool.imap_unordered(_batch_worker, batches)):
                res.update(out_b)
                log(f"  simulated batch {k + 1}/{len(batches)}")
    else:
        for k, batch in enumerate(batches):
            res.update(_batch_worker(batch))
            log(f"  simulated batch {k + 1}/{len(batches)}")
    timings["simulate"] = round(time.time() - t, 1)

    qfit = [res[n]["Q"]["stats"]["fit_table"].assign(name=n) for n in res if "Q" in res[n]]
    if qfit:
        (RAW / "qfit").mkdir(parents=True, exist_ok=True)
        pd.concat(qfit, ignore_index=True).to_parquet(RAW / "qfit" / f"{run_id}.parquet", index=False)

    # 7. B0
    t = time.time()
    for nm in live_names:
        r = rows[nm]
        if np.isfinite(r.get("b0_sigma", np.nan)):
            pt, ps, ptm, ev, evs, R = qmodel.b0_owner(r["b0_sigma"], r["H"], r=OWNER_R, n_paths=20000, seed=11)
            r.update(b0_target=pt, b0_stop=ps, b0_time=ptm, b0_e_ret=ev, b0_e_ret_stop=evs,
                     b0_kelly_half=kelly_half(R))
    timings["b0"] = round(time.time() - t, 1)

    # 8. SMH call rows
    call_rows = []
    if not a.no_call and "SMH" in qin and "SMH" in res:
        from . import smhcall
        t = time.time()
        try:
            call_rows = smhcall.rows(fit, rows["SMH"], qin["SMH"], ch["SMH"], s2T[col["SMH"]], qT[col["SMH"]],
                                     r_f, fut, t0, a.paths, a.run)
        except Exception as ex:
            flags_run.append(f"smh_call_error:{type(ex).__name__}:{str(ex)[:120]}")
        timings["smh_call"] = round(time.time() - t, 1)

    # 9. assemble and write
    wide = assemble(rows, res, names, qin, model1_f2(t0, a.run, fut))
    wide["next_session"] = fut[0]                   # the drop rows' x3_next_session resolves on it (A9)
    wide = a10_last(wide)
    out = write_run(run_id, t0, now, a, wide, call_rows, {
        "engine": ENGINE, "fit": meta, "fit_sha256": fit_sha, "fit_params": vp.to_json() | {"target": None, "rv_ratio": None},
        "r_f": r_f, "bars": binfo, "earnings": einfo, "flags": flags_run, "timings": timings,
        "paths": a.paths, "n_cal": N_CAL, "seconds": round(time.time() - T_START, 1),
        "chains_source": f"archive:{a.replay}" if a.replay else "yahoo_live"})
    log(f"wrote {out}")
    return out


_WORK = {}


def _batch_worker(batch: list) -> dict:
    w = _WORK
    return simulate_batch(w["fit"], batch, w["rows"], w["qin"], w["s2T"], w["qT"], w["r_f"], w["paths"], w["t0"], w["run"])


B1_VARIANTS = ("P_ivh", "P_ivh_rf", "B1S")


def b1_variants(batch: list, rows: dict, sd: np.ndarray, ib: np.ndarray, mu_p: np.ndarray, H: np.ndarray,
                nf: np.ndarray, r_f: float, seed: list, n_paths: int) -> dict:
    """Amendment A10. B1's engine (pb1.simulate) re-run on P's own random numbers: a fresh generator from P's seed
    over the same names ib, horizons H and checkpoints nf, so every name sees exactly P's draws (the draws do not
    depend on sigma or mu) and P's own generator is never touched. Variants:
      P_ivh     at the horizon-matched implied vol iv_h, with P's drift mu_p  } presentation only: the gap
      P_ivh_rf  at iv_h, with the risk-free drift log(1 + r_f) / 252        } attribution columns
      B1S       at the B1S challenger's vol (sd_b1s), with P's drift          a logged challenger: never P,
                                                                             never sized, not in section 10
    At iv_h = B1's vol, P_ivh equals P path by path. A name without the variant's input runs at B1's vol (only to
    keep the batch's draws aligned) and its result is dropped. Returns {name: {variant: {etype, eday, ret}}}."""
    out = {batch[i]: {} for i in ib}
    sdb = np.asarray(sd, float)[ib]
    ivd = np.array([rows[batch[i]].get("iv_h", np.nan) for i in ib], float) / math.sqrt(252)
    sds = np.array([rows[batch[i]].get("sd_b1s", np.nan) for i in ib], float)
    mu_rf = np.full(len(ib), math.log1p(r_f) / 252.0)
    for tag, v, mu in (("P_ivh", ivd, mu_p[ib]), ("P_ivh_rf", ivd, mu_rf), ("B1S", sds, mu_p[ib])):
        ok = np.isfinite(v) & (v > 0)
        if not ok.any():
            continue
        sim = pb1.simulate(np.where(ok, v, sdb), mu, H[ib], np.random.default_rng(seed), n_paths,
                           checkpoints=nf[ib][:, None])
        for k, i in enumerate(ib):
            if ok[k]:
                sl = slice(k * n_paths, (k + 1) * n_paths)
                out[batch[i]][tag] = {"etype": sim["etype"][sl], "eday": sim["eday"][sl], "ret": sim["ret"][sl]}
    return out


def simulate_batch(fit, batch: list, rows: dict, qin: dict, s2T, qT, r_f: float, n_paths: int, t0, run: str) -> dict:
    """Per batch of names: production P (B1), the K1 challenger (also the drop engine), and Q (risk-neutral
    FHS: kappa per pre-event interval plus a fitted tilt of the bar distribution). Amendment A2."""
    vp = fit.params
    from .simbatch import BatchPools
    J = len(batch)
    js = [rows[n]["j"] for n in batch]
    w = np.array([evalp.intercept(vp, n) for n in batch])
    s2 = np.array([s2T[j] for j in js])
    q = np.array([qT[j] if qT is not None else s2T[j] for j in js])
    ratio = np.array([vp.rv_ratio[n] for n in batch])
    cap = np.array([evalp.S2_CAP * vp.target[n] for n in batch])
    mu_p = np.array([math.log1p(r_f + fit.beta[n] * evalp.LAMBDA) / 252.0 for n in batch])
    H = np.array([rows[n]["H"] for n in batch])
    nf = np.array([qin[n]["pre"][0][0] if n in qin else 1 for n in batch])
    seed_day = int(t0.strftime("%Y%m%d"))
    run_code = 1 if run == "am" else 2
    out = {n: {} for n in batch}
    # production P: B1
    sd = np.array([rows[n].get("sd_b1", np.nan) for n in batch])
    ib = np.flatnonzero(np.isfinite(sd) & (sd > 0))
    if len(ib):
        simb = pb1.simulate(sd[ib], mu_p[ib], H[ib], np.random.default_rng([SEED, seed_day, run_code, 4]), n_paths,
                            checkpoints=nf[ib][:, None])
        for k, i in enumerate(ib):
            sl = slice(k * n_paths, (k + 1) * n_paths)
            out[batch[i]]["P"] = {"etype": simb["etype"][sl], "eday": simb["eday"][sl], "ret": simb["ret"][sl],
                                  "cpf": simb["cp"][sl, 0]}
        # A10: B1 at iv_h (P's drift, risk-free drift) and the B1S challenger, each on P's draws (P's own seed in a
        # fresh generator; P's numbers above are already final)
        for n, d in b1_variants(batch, rows, sd, ib, mu_p, H, nf, r_f, [SEED, seed_day, run_code, 4], n_paths).items():
            out[n].update(d)
    # K1: challenger for the exit, engine of the drop list
    bp = BatchPools.build([fit.pools[n] for n in batch], fit.xs, 0.3)
    jj = np.repeat(np.arange(J), n_paths)
    sim = simlive.simulate(bp, jj, vp.kind, vp, w, s2, q, ratio, mu_p, H, np.random.default_rng([SEED, seed_day, run_code, 1]),
                           checkpoints=nf[:, None], s2_cap=cap)
    for i, n in enumerate(batch):
        sl = slice(i * n_paths, (i + 1) * n_paths)
        out[n]["K1"] = {"etype": sim["etype"][sl], "eday": sim["eday"][sl], "ret": sim["ret"][sl],
                        "low1": sim["low1"][sl], "cpf": sim["cp"][sl, 0]}
    # Q
    qb = [n for n in batch if n in qin]
    if qb:
        ii = [batch.index(n) for n in qb]
        st = {"w": w[ii], "s2": s2[ii], "q": q[ii], "ratio": ratio[ii], "cap": cap[ii],
              "mu_q": np.array([qin[n]["mu_q"] for n in qb])}
        bpq = simlive.add_segment_cgf(BatchPools.build([fit.pools[n] for n in qb], fit.xs, 0.3))
        qn = [qin[n]["pre"] for n in qb]
        Si = np.array([qin[n]["S_impl"] for n in qb])
        Jq = len(qb)
        kint, lv, qstats, kint0 = [], np.zeros((Jq, 2)), [], []
        for i, n in enumerate(qb):                      # A4: each name calibrated with its own random numbers
            sti = {k: v[i:i + 1] for k, v in st.items()}
            k_, l_, s_, k0_ = qfhs.calibrate_joint(simlive.pool_subset(bpq, i), vp.kind, vp, sti, [qn[i]], Si[i:i + 1],
                                                   N_CAL, [SEED, seed_day, run_code, 2, name_seed(n)], iters=LM_ITERS)
            kint.append(k_[0])
            lv[i] = l_[0]
            qstats.append(s_[0])
            kint0.append(k0_[0])
        Kq = max(len(x) for x in qn)
        Hk = max(max(x[-1][0] for x in qn), int(H[ii].max()))
        cps = np.array([[m for m, _ in x] + [x[-1][0]] * (Kq - len(x)) for x in qn])
        kap = np.array([kappa_matrix(kint[i], [m for m, _ in qn[i]], Hk) for i in range(Jq)])
        kap0 = np.array([kappa_matrix(kint0[i], [m for m, _ in qn[i]], Hk) for i in range(Jq)])
        jq = np.repeat(np.arange(Jq), n_paths)
        # Amendment A9: Q's paths start at S0, the price P, B0 and the scorer start from. The calibrated smile is
        # kept in moneyness (sticky moneyness): the option-implied spot S_impl only gates and is reported, so a
        # parity offset (quote noise in the close snapshot: spot_quote = S0 at 16:00) is not a jump at t = 0 and
        # E_Q[R] is the carry over the days held (section 11, A2).
        simq = simlive.simulate(bpq, jq, vp.kind, vp, st["w"], st["s2"], st["q"], st["ratio"], st["mu_q"], H[ii],
                                np.random.default_rng([SEED, seed_day, run_code, 3]), up=np.full(Jq, UP),
                                dn=np.full(Jq, DN), kappa=kap, checkpoints=cps, s2_cap=st["cap"],
                                lv=(lv[:, 0], lv[:, 1]), split=True)
        jk = np.repeat(np.arange(Jq), N_CAL)
        simk = simlive.simulate(bpq, jk, vp.kind, vp, st["w"], st["s2"], st["q"], st["ratio"], st["mu_q"], H[ii],
                                np.random.default_rng([SEED, seed_day, run_code, 5]), up=np.full(Jq, UP),
                                dn=np.full(Jq, DN), kappa=kap0, s2_cap=st["cap"], split=True)
        for i, n in enumerate(qb):
            sl = slice(i * n_paths, (i + 1) * n_paths)
            slk = slice(i * N_CAL, (i + 1) * N_CAL)
            ep = 1.0 + simq["ret"][sl]                              # exit price / S0
            mart = ep * np.exp(-st["mu_q"][i] * simq["eday"][sl])
            out[n]["Q"] = {"etype": simq["etype"][sl], "eday": simq["eday"][sl], "ret": ep - 1.0,
                           "cv": mart - 1.0,
                           "low1": simq["low1"][sl], "cpf": simq["cp"][sl, 0],
                           "mart_err": float(mart.mean() - 1.0), "mart_se": float(mart.std() / math.sqrt(len(mart))),
                           "lv": [float(x) for x in lv[i]], "kappa": [round(float(k), 4) for k in kint[i]],
                           "kappa0": [round(float(k), 4) for k in kint0[i]], "stats": qstats[i],
                           "k_etype": simk["etype"][slk], "carry_d": float(st["mu_q"][i])}
    return out


def name_seed(name: str) -> int:
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def q_carry(front: tuple, last: tuple) -> tuple[float, str]:
    """Q's carry per session from the chosen expiries (n, Expiry) (Amendment A9). With parity forwards at both the
    front and the last expiry it is log(F_last / (F_front D_front)) / n_last: both forwards are in the option
    market's own frame, so a quote offset common to them cancels. A rate forward (chains: F = spot / D, flag
    forward_from_rate) is in the quote's frame instead; mixing it with the other expiry's parity spot would turn
    that parity offset into drift (AI 2026-12-10: a +2.1% offset gave -14%/yr). Then the carry is the rate's,
    -log(D_last) / n_last, which needs no spot."""
    (n0, e0), (n1, e1) = front, last
    if "forward_from_rate" in e0.flags or "forward_from_rate" in e1.flags:
        return -math.log(e1.D) / n1, "rate"
    return math.log(e1.F / (e0.F * e0.D)) / n1, "parity"


def q_gate(stt: dict, s_impl, s0: float, fwd_spots=()) -> list:
    """Amendment A4: reasons to withhold the market (Q) column for a name: a poor smile fit, an option-implied
    spot more than 3% from the quote, fewer than 6 usable quotes, or an implied-vol RMSE above 15 points.
    Amendment A9 adds: any later chosen pre-event expiry whose parity spot F x D is more than 3% from S0 (its
    forward sets Q's carry and its quotes enter the fit; stale quotes, e.g. ZS's Jan-8 expiry 13.6% off on
    2026-12-10), and an ATM-straddle match error above 10% after the kappa fixed point (a calendar inversion
    the engine cannot fit)."""
    def bad(x):
        return x is None or not np.isfinite(x)
    why = []
    if bad(stt.get("z_rms")) or stt["z_rms"] > Q_GATE["z_rms"]:
        why.append("smile_fit")
    if bad(s_impl) or abs(s_impl / s0 - 1) > Q_GATE["spot_mismatch"]:
        why.append("spot")
    if any(bad(x) or abs(x / s0 - 1) > Q_GATE["spot_mismatch"] for x in fwd_spots):
        why.append("forward")
    if bad(stt.get("kappa_err")) or stt["kappa_err"] > Q_GATE["kappa_err"]:
        why.append("straddle_fit")
    if bad(stt.get("n_quotes")) or stt["n_quotes"] < Q_GATE["min_quotes"]:
        why.append("few_quotes")
    if bad(stt.get("iv_rmse")) or stt["iv_rmse"] > Q_GATE["iv_rmse"]:
        why.append("iv_rmse")
    return why


def cv_mean(f: np.ndarray, y: np.ndarray | None) -> float:
    """Mean of f with the control variate y (known mean 0): mean(f) - beta mean(y), beta = cov(f, y)/var(y).
    Used on the risk-neutral side with y = discounted stopped value - 1, whose mean is exactly 0 for a
    martingale (Amendment A4); it removes most of the Monte Carlo error that is correlated with y."""
    f = np.asarray(f, float)
    if y is None:
        return float(f.mean())
    vy = float(y.var())
    if not np.isfinite(vy) or vy <= 0:
        return float(f.mean())
    beta = float(((f - f.mean()) * (y - y.mean())).mean()) / vy
    return float(f.mean() - beta * y.mean())


def _exit_stats(prefix: str, X: dict, cash) -> dict:
    et, ret, ed = X["etype"], X["ret"], X["eday"]
    y = X.get("cv")
    st = et == 1
    pr = np.clip([cv_mean(et == 0, y), cv_mean(st, y), cv_mean(et == 2, y)], 0.0, 1.0)
    pr = pr / pr.sum()
    d = {f"{prefix}_target": float(pr[0]), f"{prefix}_stop": float(pr[1]),
         f"{prefix}_time": float(pr[2]), f"{prefix}_e_ret": cv_mean(ret, y),
         f"{prefix}_e_ret_stop": float(ret[st].mean()) if st.any() else np.nan,
         f"{prefix}_le20_given_stop": float((ret[st] <= -0.20).mean()) if st.any() else np.nan,
         f"{prefix}_le25": float(np.clip(cv_mean(ret <= -0.25, y), 0, 1)), f"{prefix}_e_days": cv_mean(ed, y),
         f"{prefix}_ret_q05": float(np.quantile(ret, 0.05)), f"{prefix}_ret_q50": float(np.quantile(ret, 0.5)),
         f"{prefix}_ret_q95": float(np.quantile(ret, 0.95))}
    if cash is not None:
        d[f"{prefix}_kelly_half"] = kelly_half(ret)
        d[f"{prefix}_kelly_half_excess"] = kelly_half(ret, None, cash(ed))
    return d


def assemble(rows: dict, res: dict, names: list, qin: dict, m1: dict | None = None) -> pd.DataFrame:
    """One row per name: P (B1), K1, Q (risk-neutral FHS), B0; drop columns (K1 vs Q); diagnostics."""
    recs = []
    for nm in names:
        r = rows[nm]
        rec = {k: v for k, v in r.items() if k not in ("j", "flags") and not k.startswith("_")}
        fl = list(r["flags"])
        R = res.get(nm, {})
        cash = (lambda ed, r=r: r_cash(r, ed))
        if "P" in R:
            rec.update(_exit_stats("p", R["P"], cash))
        elif nm in res:
            fl.append("no_b1_vol")
        for tag, pre in (("P_ivh", "pivh"), ("P_ivh_rf", "pivhrf"), ("B1S", "b1s")):      # Amendment A10
            if tag in R:
                st_ = _exit_stats(pre, R[tag], None)
                rec.update({f"{pre}_{c}": st_[f"{pre}_{c}"] for c in ("target", "stop", "time", "e_ret")})
        if "K1" in R:
            K1 = R["K1"]
            rec.update(_exit_stats("k1", K1, None))
            sm = r["sig_mad"]
            if np.isfinite(sm):
                thr = math.exp(-X3 * sm)
                rec["p_x3"] = float((K1["low1"] <= thr).mean())
                rec["x3_low_level"] = r["S0"] * thr
        if m1 is not None and nm in m1:
            rec["m1_f2_x3"] = m1[nm]
        Q = R.get("Q")
        if Q is not None:
            rec.update(_exit_stats("q", Q, cash))
            ket = Q["k_etype"]
            stt = Q["stats"]
            rec.update(qk_target=float((ket == 0).mean()), qk_stop=float((ket == 1).mean()),
                       q_mart_err=Q["mart_err"], q_mart_se=Q["mart_se"], q_carry_ann=Q["carry_d"] * 252,
                       q_lv_a=Q["lv"][0], q_lv_b=Q["lv"][1], q_kappa=";".join(map(str, Q["kappa"])),
                       q_kappa0=";".join(map(str, Q["kappa0"])), q_iv_rmse=stt["iv_rmse"],
                       q_iv_rmse_kappa_only=stt["iv_rmse_kappa_only"], q_n_quotes=stt["n_quotes"],
                       q_z_rms=stt["z_rms"], q_within_half_spread=stt["within_half_spread"],
                       q_kappa_err=stt["kappa_err"])
            fl.extend(stt["flags"])
            if abs(Q["mart_err"]) > max(3 * Q["mart_se"], 0.002):
                fl.append("q_martingale_check")
            if np.isfinite(stt["z_rms"]) and stt["z_rms"] > 3.0:
                fl.append("q_smile_fit_poor")
            why = q_gate(stt, r.get("S_impl"), r["S0"], [e.F * e.D for _, e in qin[nm]["pre"][1:]])
            if why:
                fl.append("q_suppressed:" + "+".join(why))
            if np.isfinite(r["sig_mad"]):
                rec["q_x3"] = float(np.clip(cv_mean(Q["low1"] <= math.exp(-X3 * r["sig_mad"]), Q.get("cv")), 0, 1))
                nfr = r.get("n_front")
                if nfr and "K1" in R:
                    lvl = 1.0 - X3 * r["sig_mad"] * math.sqrt(nfr)
                    if lvl > 0:
                        rec["front_level"] = r["S0"] * lvl
                        rec["p_front_le"] = float((R["K1"]["cpf"] <= lvl).mean())
                        rec["q_front_le"] = float(np.clip(cv_mean(Q["cpf"] <= lvl, Q.get("cv")), 0, 1))
                        # the smile-only number at the same moneyness (A9: level x the implied spot, not x S0)
                        rec["q_front_le_smile"] = smile_cdf(qin[nm]["pre"][0][1], qin[nm]["S_impl"] * lvl)
        rec["flags"] = ";".join(x for x in fl if x)
        recs.append(rec)
    df = pd.DataFrame(recs)
    for c in ("target", "stop", "e_ret"):
        if f"p_{c}" in df and f"q_{c}" in df:
            df[f"gap_{c}"] = df[f"p_{c}"] - df[f"q_{c}"]
    a10_gap_attribution(df)
    if "p_x3" in df and "q_x3" in df:
        df["drop_gap"] = df["p_x3"] - df["q_x3"]
        df["drop_logratio"] = np.log(np.clip(df["p_x3"], 1e-5, 1) / np.clip(df["q_x3"], 1e-5, 1))
    return df


def a10_gap_attribution(df: pd.DataFrame) -> None:
    """Amendment A10, presentation only (in place): gap_x = P - Q split on P's draws into
      gapvol_x   = P - B1(iv_h)                         B1's trailing-63 vol vs the implied vol to the horizon
      gapdrift_x = B1(iv_h) - B1(iv_h, risk-free drift)  P's CAPM drift (a prior, not an estimate)
      gaprest_x  = B1(iv_h, risk-free drift) - Q         the engine difference between B1 (lognormal closes,
                   Brownian-bridge highs, no gaps) and Q's filtered historical simulation at equal ATM vol: bar
                   shape and GARCH dynamics, the smile tilt, Q's carry vs the T-bill rate. Which engine is right is
                   untested; a P-above-Q gap here is not evidence of an error in P
    for x in target, stop, e_ret; the three add up to gap_x (to rounding). Also vol_ratio_b1_iv = sigma_B1 / iv_h."""
    for c in ("target", "stop", "e_ret"):
        if all(f"{x}_{c}" in df for x in ("p", "pivh", "pivhrf", "q")):
            df[f"gapvol_{c}"] = df[f"p_{c}"] - df[f"pivh_{c}"]
            df[f"gapdrift_{c}"] = df[f"pivh_{c}"] - df[f"pivhrf_{c}"]
            df[f"gaprest_{c}"] = df[f"pivhrf_{c}"] - df[f"q_{c}"]
    if "sigma_B1_ann" in df and "iv_h" in df:
        df["vol_ratio_b1_iv"] = pd.to_numeric(df["sigma_B1_ann"], errors="coerce") / pd.to_numeric(df["iv_h"], errors="coerce")


def r_cash(r: dict, days: np.ndarray) -> np.ndarray:
    """Per-path cash return over the days held (T-bill rate; the Kelly 'excess' columns)."""
    return r.get("_r_f", 0.0) * days / 252.0


EXIT_EVENTS = [  # (event, model=B1, market=Q, owner=B0, other=K1 challenger, unit)
    ("target", "p_target", "q_target", "b0_target", "k1_target", "prob"),
    ("stop", "p_stop", "q_stop", "b0_stop", "k1_stop", "prob"),
    ("time", "p_time", "q_time", "b0_time", "k1_time", "prob"),
    ("e_ret", "p_e_ret", "q_e_ret", "b0_e_ret", "k1_e_ret", "return"),
    ("e_ret_given_stop", "p_e_ret_stop", "q_e_ret_stop", "b0_e_ret_stop", "k1_e_ret_stop", "return"),
    ("le20_given_stop", "p_le20_given_stop", "q_le20_given_stop", None, "k1_le20_given_stop", "prob"),
    ("ret_le25", "p_le25", "q_le25", None, "k1_le25", "prob"),
    ("e_days", "p_e_days", "q_e_days", None, "k1_e_days", "sessions"),
    ("kelly_half", "p_kelly_half", "q_kelly_half", "b0_kelly_half", None, "fraction"),
    ("kelly_half_excess", "p_kelly_half_excess", "q_kelly_half_excess", None, None, "fraction")]
DROP_EVENTS = [  # (event, model=K1, market=Q, other, other_name, unit)
    ("x3_next_session", "p_x3", "q_x3", "m1_f2_x3", "model1_F2", "prob"),
    ("front_close_le_level", "p_front_le", "q_front_le", "q_front_le_smile", "smile_cdf", "prob")]


def _num(v):
    return v if isinstance(v, (float, int, np.floating, np.integer)) and np.isfinite(v) else np.nan


def drop_resolution(evn: str, r: dict, t0: pd.Timestamp) -> tuple[str, str]:
    """(exit_day, detail) of a drop row: the session it resolves on and its threshold, relative to the origin's
    official close as the scorer applies it (Amendment A9; the rows used to carry the exit rule's exit day)."""
    sm = r.get("sig_mad")
    s0 = r.get("S0")
    if evn == "x3_next_session":
        nxt = r.get("next_session")
        if not isinstance(nxt, pd.Timestamp) or not (isinstance(sm, (float, np.floating)) and np.isfinite(sm)):
            return "", ""
        thr = math.exp(-X3 * sm)
        return (f"{nxt:%Y-%m-%d}", f"resolves: low({nxt:%Y-%m-%d}) <= close({t0:%Y-%m-%d}) x {thr:.6f} "
                f"(3 sigma_MAD, sigma_MAD {sm:.6f}); at S0 {s0:.4f}: {s0 * thr:.4f}")
    fe, lvl = r.get("front_expiry"), r.get("front_level")
    if not isinstance(fe, pd.Timestamp) or not (isinstance(lvl, (float, np.floating)) and np.isfinite(lvl)):
        return "", ""
    rel = lvl / s0
    return (f"{fe:%Y-%m-%d}", f"resolves: close({fe:%Y-%m-%d}) <= close({t0:%Y-%m-%d}) x {rel:.6f} "
            f"(front expiry, {int(r.get('n_front') or 0)} sessions; 3 sigma_MAD x sqrt(n)); at S0 {s0:.4f}: {lvl:.4f}")


def pre_event_flag(plan: dict) -> str:
    """Amendment A10: the flag of a name left without a pre-event expiry for Q. 'no_pre_event_expiry' only when the
    listing has none that Q may use (plan_expiries: at least MIN_FRONT sessions out, before the reaction and the
    exit); when some were planned but none could be built (fewer than 4 usable OTM quotes, or, in a replay, not in
    the archive) it is 'pre_event_quotes_unusable'. plan['pre_planned'] is the plan before replay_plans' archive
    filter."""
    return "pre_event_quotes_unusable" if plan.get("pre_planned", plan["pre"]) else "no_pre_event_expiry"


def report_date_estimated(r: dict) -> bool:
    """Amendment A10: the name's hold ends at the session before a next report whose date is not confirmed (A2's
    estimate or a Nasdaq-only date): the actual report can fall inside the window (an estimate landed before its
    hold end in about 4% of 2023-25 cases), so the exit rows say so. A hold capped at 63 sessions is not flagged."""
    src, h = r.get("report_source"), r.get("hold_to_report")
    has_date = isinstance(r.get("report_date"), pd.Timestamp) and not pd.isna(r.get("report_date"))
    return bool(isinstance(h, (bool, np.bool_)) and bool(h) and has_date and isinstance(src, str) and src
                and src not in CONFIRMED_REPORT_SOURCES and src != "none")


def write_run(run_id: str, t0, now, a, wide: pd.DataFrame, call_rows: list, manifest: dict) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    fe = manifest["fit"]["fit_end"]
    model_version = (f"{ENGINE}|exit:P=B1(trail63,capm)|drop:P=K1({manifest['fit']['kind']},fit{fe})"
                     f"|Q=rnfhs({manifest['fit']['kind']},kappa+lev,split,cv,gate)") + \
        ("|provisional" if manifest["fit"].get("provisional") else "")
    base = {"run": run_id, "origin": f"{t0:%Y-%m-%d}", "asof_ny": f"{now:%Y-%m-%d %H:%M}", "model_version": model_version}
    tidy = []
    for r in wide.to_dict("records"):
        qok = "q_suppressed" not in str(r.get("flags", ""))
        fl = str(r.get("flags", "") or "")
        if r.get("b0_post_event") in (True,) and qok:    # the owner column's expiry is after the reaction (A9)
            fl = ";".join(x for x in (fl, "b0_post_event") if x)
        common = dict(base, key=r["name"], horizon_sessions=r.get("H"), S0=r.get("S0"), flags=fl,
                      exit_day=f"{r['exit_day']:%Y-%m-%d}" if isinstance(r.get("exit_day"), pd.Timestamp) else "")
        fl_exit = ";".join(x for x in (fl, "report_date_estimated" if report_date_estimated(r) else "") if x)
        for evn, pc, qc, bc, kc, unit in EXIT_EVENTS:
            pv, qv = _num(r.get(pc, np.nan)), _num(r.get(qc, np.nan)) if qok else np.nan
            if not np.isfinite(pv) and not np.isfinite(qv):
                continue
            tidy.append(dict(common, flags=fl_exit, section="exit", event=evn, model=pv, market=qv, gap=pv - qv,
                             owner=_num(r.get(bc, np.nan)) if (bc and qok) else np.nan,
                             other=_num(r.get(kc, np.nan)) if kc else np.nan, other_name="K1_challenger" if kc else "",
                             unit=unit, model_engine="B1", market_method="rnfhs" if np.isfinite(qv) else "none"))
        for evn, pc, qc, oc, on, unit in DROP_EVENTS:
            pv, qv = _num(r.get(pc, np.nan)), _num(r.get(qc, np.nan)) if qok else np.nan
            if not np.isfinite(pv):
                continue
            # the smile-only 'other' number comes from the same chain as Q: withheld with it (A9)
            ov = _num(r.get(oc, np.nan)) if (qok or oc != "q_front_le_smile") else np.nan
            ex_d, det = drop_resolution(evn, r, t0)
            # A10, PREREG section 9: the market side of x3_next_session is approximate by construction (options price
            # the expiry distribution, not one session's low); the flag marks the event, on every x3 row
            fl_d = ";".join(x for x in (fl, "approximate") if x) if evn == "x3_next_session" else fl
            tidy.append(dict(common, flags=fl_d, section="drop", event=evn, model=pv, market=qv, gap=pv - qv, owner=np.nan,
                             other=ov, other_name=on, unit=unit, model_engine="K1",
                             market_method="rnfhs" if np.isfinite(qv) else "none", exit_day=ex_d, detail=det,
                             horizon_sessions=1 if evn == "x3_next_session" else r.get("n_front")))
    for c in call_rows:
        tidy.append(dict(base, **c))
    tdf = pd.DataFrame(tidy)
    # A11 (early stop): a section the scorer retired before this run started is written with `model` and `gap`
    # blank and the flag retired_A11 (earlystop_state.json); with nothing retired the rows are unchanged. An
    # unreadable state file never stops the run (A11 fixes after verification, D-V3): the manifest names the error
    # (earlystop_state_unreadable) and retired_for_run falls back (summary.json; else open before 2027-06-10 and
    # fail closed, flag retired_A11:state_unreadable, on or after it)
    from . import earlystop
    es_info = {}
    retired_secs = earlystop.retired_for_run(now, info=es_info)
    if retired_secs:
        tdf = earlystop.apply_retirement(tdf, retired_secs, flag=earlystop.UNREADABLE_FLAG if es_info.get(
            "fail_closed") else earlystop.RETIRED_FLAG)
        manifest = dict(manifest, earlystop_retired_sections=retired_secs)
    if es_info.get("error"):
        manifest = dict(manifest, **{earlystop.STATE_UNREADABLE: es_info},
                        flags=list(manifest.get("flags") or []) + [earlystop.STATE_UNREADABLE])
    fn = RUNS / f"{run_id}.csv"
    tdf.to_csv(fn, index=False, float_format="%.6g")
    wfn = RUNS / f"{run_id}.wide.csv"
    wide.to_csv(wfn, index=False, float_format="%.6g")
    manifest = dict(manifest, run=run_id, origin=f"{t0:%Y-%m-%d}", asof_ny=f"{now:%Y-%m-%d %H:%M:%S}",
                    model_version=model_version, n_rows=int(len(tdf)), n_names=int(wide["name"].nunique()),
                    code=code_state(), csv_sha256=hashlib.sha256(fn.read_bytes()).hexdigest(),
                    wide_csv_sha256=hashlib.sha256(wfn.read_bytes()).hexdigest())
    json.dump(manifest, open(RUNS / f"{run_id}.manifest.json", "w"), indent=1, default=str)
    return fn


def code_state() -> dict:
    here = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(here.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "research/edge"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip() != ""
    except Exception:
        head, dirty = "", True
    return {"git_head": head, "edge_dirty": dirty, "edge_py_sha256": h.hexdigest()}


if __name__ == "__main__":
    main()
