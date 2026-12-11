"""Daily OHLC panel for the edge build (Yahoo, split-adjusted), with bar features and own-earnings flags.

Fit window rule: nothing after FIT_END is used to fit or select (docs: never fit or select on sessions
after 2026-11-27).
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
YAHOO_DIR = RAW / "edge" / "yahoo"
FIT_START = pd.Timestamp("2022-01-03")
FIT_END = pd.Timestamp("2026-11-27")


def latest_daily_file() -> Path:
    files = sorted(glob.glob(str(YAHOO_DIR / "daily_*.parquet")))
    if not files:
        raise FileNotFoundError(f"no Yahoo daily file in {YAHOO_DIR}")
    return Path(files[-1])


def record_bar_files(directory: Path, prefix: str = "daily") -> list:
    """The record's bar files <prefix>_<YYYYMMDD>_<am|pm>.parquet (a tagged development file never matches),
    ordered by when their information was complete: <prefix>_<D>_pm, written at D's 3:15pm run, whose D row is
    the session so far, sorts before <prefix>_<D>_am, written the next morning with D's official bar (a plain name
    sort put the pm file last). Returns [(path, origin, run)], oldest first (Amendment A9)."""
    pat = re.compile(rf"^{re.escape(prefix)}_(\d{{8}})_(am|pm)\.parquet$")
    found = []
    for f in Path(directory).glob(f"{prefix}_*.parquet"):
        m = pat.match(f.name)
        if m:
            found.append((pd.Timestamp(m.group(1)), m.group(2) == "am", f))
    found.sort(key=lambda x: (x[0], x[1]))
    return [(f, d, "am" if am else "pm") for d, am, f in found]


def complete_sessions(d: pd.DataFrame, origin: pd.Timestamp, run: str) -> pd.DataFrame:
    """Only complete sessions: a pm file's origin row is the session so far (Yahoo's bar at about 2:53pm plus the
    5-minute fill) and is dropped; an am file's rows are all complete (Amendment A9)."""
    if run != "pm":
        return d
    dt = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    return d[(dt < pd.Timestamp(origin).normalize()).to_numpy()]


def load_daily(path: Path | None = None) -> pd.DataFrame:
    """Long panel: date, ticker, open, high, low, close, adj_close, volume (rows with any OHLC NaN dropped)."""
    d = pd.read_parquet(path or latest_daily_file())
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    d = d.dropna(subset=["open", "high", "low", "close"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    d = d.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
    # Repair rare inconsistent bars (high below open/close or low above them) by clamping.
    hi = d[["open", "close", "high"]].max(axis=1)
    lo = d[["open", "close", "low"]].min(axis=1)
    d["bar_repaired"] = (hi != d["high"]) | (lo != d["low"])
    d["high"], d["low"] = hi, lo
    return d.reset_index(drop=True)


def bar_features(d: pd.DataFrame) -> pd.DataFrame:
    """Per-row log features: gap g, intraday up u, down dn, close-from-open c, close-to-close r, RS variance."""
    d = d.copy()
    prev_close = d.groupby("ticker")["close"].shift()
    d["g"] = np.log(d["open"] / prev_close)
    d["u"] = np.log(d["high"] / d["open"])
    d["dn"] = np.log(d["low"] / d["open"])
    d["c"] = np.log(d["close"] / d["open"])
    d["r"] = d["g"] + d["c"]
    # Rogers-Satchell intraday variance (drift-robust): u(u - c) + dn(dn - c)
    d["rs"] = d["u"] * (d["u"] - d["c"]) + d["dn"] * (d["dn"] - d["c"])
    d["rv"] = d["g"] ** 2 + d["rs"]
    return d


def earnings_calendar_repo() -> pd.DataFrame:
    """Robinhood earnings rows stored in the repo (2023-11 .. 2026-11): symbol, report date, timing am/pm."""
    j = json.load(open(RAW / "earnings_calendar.json"))
    rows = [{"ticker": r["symbol"], "report_date": r["report"]["date"], "timing": r["report"].get("timing")}
            for r in j["rows"] if r.get("report", {}).get("date")]
    e = pd.DataFrame(rows)
    e["report_date"] = pd.to_datetime(e["report_date"])
    return e.drop_duplicates(["ticker", "report_date"]).sort_values(["ticker", "report_date"]).reset_index(drop=True)


def reaction_session(report_date: pd.Timestamp, timing: str | None, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The first session whose prices reflect the report: the report day for 'am', the next session for 'pm'.
    Unknown timing is treated as 'pm' for the reaction day (and the caller should also flag the report day)."""
    i = sessions.searchsorted(report_date)
    if i >= len(sessions):
        return None
    if timing == "am" and sessions[i] == report_date:
        return sessions[i]
    j = i + 1 if sessions[i] == report_date else i
    return sessions[j] if j < len(sessions) else None


def reaction_days_known(cal: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Reaction sessions for the repo calendar rows (Robinhood, 2023-11+)."""
    out = []
    for r in cal.itertuples():
        s = reaction_session(r.report_date, r.timing, sessions)
        if s is not None:
            out.append((r.ticker, s, "robinhood"))
    return pd.DataFrame(out, columns=["ticker", "date", "source"])


def reaction_days_heuristic(feat: pd.DataFrame, cal: pd.DataFrame, before: pd.Timestamp,
                            window_days: int = 16, min_vr: float = 2.0) -> pd.DataFrame:
    """Estimate pre-calendar reaction days: project each name's earliest known report dates back in steps
    of ~91 days, and in each +-window pick the session with the largest volume ratio (volume over its
    trailing 50-day median), if that ratio is >= min_vr. Flagged as source='heuristic'."""
    out = []
    for tk, x in feat.groupby("ticker"):
        x = x.sort_values("date").set_index("date")
        vol = x["volume"].astype(float)
        vr = vol / vol.shift(1).rolling(50, min_periods=20).median()
        known = cal[cal["ticker"] == tk]["report_date"].sort_values()
        if known.empty:
            continue
        anchors = list(known.iloc[:4])
        first_date = x.index.min()
        for a in anchors:
            k = 1
            while True:
                exp = a - pd.Timedelta(days=91 * k)
                if exp < first_date - pd.Timedelta(days=window_days):
                    break
                if exp < before:
                    w = vr[(vr.index >= exp - pd.Timedelta(days=window_days)) & (vr.index <= exp + pd.Timedelta(days=window_days))]
                    w = w.dropna()
                    if len(w) and w.max() >= min_vr:
                        out.append((tk, w.idxmax(), "heuristic"))
                k += 1
    h = pd.DataFrame(out, columns=["ticker", "date", "source"]).drop_duplicates(["ticker", "date"])
    return h[h["date"] < before].reset_index(drop=True)


def earnings_calendar_early() -> pd.DataFrame:
    """Robinhood earnings rows for 2021-12 .. 2023-10 (extracted from the collection agent's transcript)."""
    j = json.load(open(RAW / "edge" / "earnings_rh_2021-12_2023-10.json"))
    e = pd.DataFrame([{"ticker": r["symbol"], "report_date": r["date"], "timing": r.get("timing"),
                       "verified": r.get("verified")} for r in j["rows"] if r.get("date")])
    e["report_date"] = pd.to_datetime(e["report_date"])
    return e.drop_duplicates(["ticker", "report_date"]).reset_index(drop=True)


def earnings_calendar_all() -> pd.DataFrame:
    """2021-12 .. 2026-11 report dates (Robinhood), one row per (ticker, report date)."""
    a = earnings_calendar_early()
    b = earnings_calendar_repo()
    b["verified"] = True
    e = pd.concat([a, b], ignore_index=True)
    return e.drop_duplicates(["ticker", "report_date"]).sort_values(["ticker", "report_date"]).reset_index(drop=True)


def earnings_reaction_days(feat: pd.DataFrame) -> pd.DataFrame:
    """Reaction sessions for every known report (2021-12 .. 2026-11). Unknown timing marks both the report
    day and the next session (the exclusion is conservative)."""
    cal = earnings_calendar_all()
    sessions = pd.DatetimeIndex(sorted(feat["date"].unique()))
    out = []
    for r in cal.itertuples():
        timings = [r.timing] if r.timing in ("am", "pm") else ["am", "pm"]
        for tm in timings:
            s_ = reaction_session(r.report_date, tm, sessions)
            if s_ is not None:
                out.append((r.ticker, s_, "robinhood" if r.timing in ("am", "pm") else "robinhood-untimed"))
    return pd.DataFrame(out, columns=["ticker", "date", "source"]).drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)


# De-SPAC listings: the shell's pre-merger prices are not the operating company's (public merger dates).
LISTING_START = {"OKLO": "2024-05-10", "SYM": "2022-06-08", "SMR": "2022-05-03", "AUR": "2021-11-04", "BBAI": "2021-12-02"}


def apply_listing_start(d: pd.DataFrame) -> pd.DataFrame:
    keep = np.ones(len(d), dtype=bool)
    for tk, start in LISTING_START.items():
        keep &= ~((d["ticker"] == tk) & (d["date"] < pd.Timestamp(start)))
    return d[keep].reset_index(drop=True)


def fred(series: str) -> pd.Series:
    """A FRED series saved by the fetch step (data/raw/edge/fred/<ID>.csv), as floats indexed by date."""
    x = pd.read_csv(RAW / "edge" / "fred" / f"{series}.csv")
    x.columns = ["date", "value"]
    x["date"] = pd.to_datetime(x["date"])
    x["value"] = pd.to_numeric(x["value"], errors="coerce")
    return x.dropna().set_index("date")["value"]


def panel_ohlc(p) -> tuple:
    """Opens, highs, closes aligned with a pmodel.Panel (reconstructed from close, gap and intraday high)."""
    prev = np.vstack([np.full((1, p.close.shape[1]), np.nan), p.close[:-1]])
    opens = prev * np.exp(p.g)
    highs = opens * np.exp(p.u)
    return opens, highs, p.close
