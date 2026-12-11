"""Live inputs for the edge runs: sessions, Yahoo daily bars (incremental), the next earnings report per name
(Nasdaq's public calendar, cross-checked with Robinhood snapshots when present), Treasury bill rate.

All vendor data is written under data/raw/edge/ (git-ignored); every file records its fetch time.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import data

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "edge"
NY = "America/New_York"
EXTRA = ["SMH", "SPY", "QQQ", "SOXX", "IWM", "HYG", "JNK", "LQD", "TLT", "IEF", "SHY", "TGTX",
         "^VIX", "^VIX3M", "^VIX9D", "^VVIX", "^MOVE", "^TNX", "^TYX", "^FVX", "^IRX", "^VXN", "^SKEW"]
UA = {"User-Agent": "Mozilla/5.0 (research-script)", "Accept": "application/json"}


def _livecal():
    for p in (ROOT / "src", ROOT / "research" / "live"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import livecal
    return livecal


def sessions_after(day, n: int) -> pd.DatetimeIndex:
    return _livecal().sessions_after(pd.Timestamp(day).normalize(), n)


def session_on_or_before(day, known: pd.DatetimeIndex) -> pd.Timestamp:
    k = known[known <= pd.Timestamp(day).normalize()]
    return k[-1]


def universe() -> list:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from fearsignal import universe as u
    return list(u.tickers())


# ----------------------------------------------------------------- daily bars

def refresh_daily(tickers: list, days: int = 12, base: Path | None = None,
                  base_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Base Yahoo file (or base_df, a base already cut to complete sessions) + the last `days` calendar days
    re-downloaded (one batched call). Rows for the newest date with a missing close are dropped (Yahoo's evening
    defect) and reported."""
    import yfinance as yf
    if base_df is not None:
        d = base_df.copy()
    else:
        base = base or data.latest_daily_file()
        d = pd.read_parquet(base)
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    start = (pd.Timestamp.now(tz=NY).normalize() - pd.Timedelta(days=days)).tz_localize(None)
    got = yf.download(tickers, start=start.strftime("%Y-%m-%d"), auto_adjust=False, actions=True,
                      group_by="ticker", progress=False, threads=True)
    rows = []
    for t in tickers:
        if t not in got.columns.get_level_values(0):
            continue
        x = got[t].copy()
        x.columns = [c.lower().replace(" ", "_") for c in x.columns]
        x = x.reset_index().rename(columns={"Date": "date"})
        x["date"] = pd.to_datetime(x["date"]).dt.tz_localize(None).dt.normalize()
        x["ticker"] = t
        rows.append(x)
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    info = {"fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(), "new_rows": int(len(new))}
    if len(new):
        nan_close = new[new["close"].isna()]
        info["dropped_nan_close"] = sorted({f"{r.ticker}@{r.date:%Y-%m-%d}" for r in nan_close.itertuples()})[:50]
        new = new.dropna(subset=["close"])
        keep = [c for c in d.columns if c in new.columns]
        d = pd.concat([d[~d.set_index(["ticker", "date"]).index.isin(new.set_index(["ticker", "date"]).index)], new[keep]],
                      ignore_index=True)
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    return d, info


def intraday_bar(tickers: list) -> pd.DataFrame:
    """Today's partial daily bar (open, high, low, last) from Yahoo's 1-day/1-minute history (15-min delay)."""
    import yfinance as yf
    got = yf.download(tickers, period="1d", interval="5m", auto_adjust=False, group_by="ticker", progress=False,
                      threads=True, prepost=False)
    out = []
    for t in tickers:
        if t not in got.columns.get_level_values(0):
            continue
        x = got[t].dropna(subset=["Close"])
        if x.empty:
            continue
        out.append({"ticker": t, "date": x.index[-1].tz_convert(NY).tz_localize(None).normalize(),
                    "open": float(x["Open"].iloc[0]), "high": float(x["High"].max()), "low": float(x["Low"].min()),
                    "close": float(x["Close"].iloc[-1]), "asof": x.index[-1].tz_convert(NY).tz_localize(None)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------- earnings (Nasdaq public calendar)

def nasdaq_day(day: pd.Timestamp, session: requests.Session, tries: int = 4) -> list:
    url = f"https://api.nasdaq.com/api/calendar/earnings?date={day:%Y-%m-%d}"
    for k in range(tries):
        try:
            r = session.get(url, headers=UA, timeout=20)
            if r.status_code == 200:
                j = r.json()
                return ((j.get("data") or {}).get("rows")) or []
        except Exception:
            pass
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"nasdaq calendar failed for {day:%Y-%m-%d}")


def scan_earnings(names: list, start: pd.Timestamp, days: int = 120, spacing: float = 0.4) -> pd.DataFrame:
    """One call per weekday from start to start + days. Returns ticker, report_date, timing (am/pm/None),
    eps_forecast, n_ests, fiscal_quarter."""
    s = requests.Session()
    want = set(names)
    out = []
    for day in pd.bdate_range(start, start + pd.Timedelta(days=days)):
        for r in nasdaq_day(day, s):
            if r.get("symbol") in want:
                t = r.get("time") or ""
                timing = "am" if "pre-market" in t else ("pm" if "after-hours" in t else None)
                out.append({"ticker": r["symbol"], "report_date": day.normalize(), "timing": timing,
                            "eps_forecast": r.get("epsForecast"), "n_ests": r.get("noOfEsts"),
                            "fiscal_quarter": r.get("fiscalQuarterEnding"), "source": "nasdaq"})
        time.sleep(spacing)
    return pd.DataFrame(out)


def save_earnings_snapshot(df: pd.DataFrame, start: pd.Timestamp) -> Path:
    d = RAW / "earnings_next"
    d.mkdir(parents=True, exist_ok=True)
    fn = d / f"nasdaq_{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%SZ}_from{start:%Y%m%d}.csv"
    df.to_csv(fn, index=False)
    return fn


def latest_earnings_snapshot(max_age_hours: float = 30) -> tuple[pd.DataFrame, Path] | tuple[None, None]:
    d = RAW / "earnings_next"
    files = sorted(d.glob("nasdaq_*.csv"))
    if not files:
        return None, None
    fn = files[-1]
    ts = pd.Timestamp(fn.name.split("_")[1], tz="UTC")
    if (pd.Timestamp.now(tz="UTC") - ts).total_seconds() > max_age_hours * 3600:
        return None, None
    df = pd.read_csv(fn, parse_dates=["report_date"])
    return df, fn


def next_report(cal: pd.DataFrame, name: str, after: pd.Timestamp):
    """First report strictly after the origin session date (the origin's own after-close report counts for
    the pm run only if after > origin; callers pass the origin date)."""
    x = cal[(cal["ticker"] == name) & (cal["report_date"] > after)].sort_values("report_date")
    if x.empty:
        return None
    r = x.iloc[0]
    return {"date": pd.Timestamp(r["report_date"]), "timing": r["timing"] if isinstance(r["timing"], str) else None}


# ----------------------------------------------------------------- rates

def tbill_rate(asof: pd.Timestamp) -> float:
    """DTB3 (percent -> decimal), latest on or before asof; refreshed from FRED when older than 3 days."""
    s = data.fred("DTB3")
    if (asof.normalize() - s.index[-1]).days > 3:
        try:
            x = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3")
            x.to_csv(RAW / "fred" / "DTB3.csv", index=False)
            s = data.fred("DTB3")
        except Exception:
            pass
    return float(s[s.index <= asof.normalize()].iloc[-1]) / 100.0
