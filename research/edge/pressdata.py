"""Inputs for the pressure-point odds (ask 2): official closes and prediction-market quotes.

Sources (all public, no key):
  - US Treasury daily par yield curve CSV (official 2-year and 30-year closes; same evening).
  - FRED fredgraph CSV: DGS2/DGS30 (same Treasury series, one day later), ICE BofA option-adjusted spreads
    BAMLH0A0HYM2 (HY), BAMLH0A1HYBB (BB), BAMLC0A4CBBB (BBB) (FRED keeps only the last 3 years of the ICE series).
  - Cboe index history CSVs: VIX and VIX3M official closes.
  - Yahoo (yfinance): ^TYX (the framework's 30-year line is on ^TYX), SPY, ^VIX, IEF, HYG, SHY (the market gauge's inputs).
  - Kalshi and Polymarket public APIs: the yes bid/ask of the markets that match a pressure point.

Everything is cached under data/raw/edge/pressure/ (git-ignored) with its fetch time.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "edge"
PDIR = RAW / "pressure"
FRED_DIR = RAW / "fred"
UA = {"User-Agent": "research-script contact@example.org", "Accept": "*/*"}
NY = "America/New_York"

TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{n}_History.csv"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}"
YAHOO_TICKERS = ["^TYX", "SPY", "^VIX", "^VIX3M", "IEF", "HYG", "SHY"]


def _get(url: str, tries: int = 4, timeout: int = 30) -> requests.Response:
    last = None
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as ex:  # network hiccup
            last = f"{type(ex).__name__}: {ex}"
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"fetch failed {url}: {last}")


def _stale(fn: Path, hours: float) -> bool:
    return (not fn.exists()) or (time.time() - fn.stat().st_mtime) > hours * 3600


def captured_ny(fn: Path) -> pd.Timestamp | None:
    """The New York wall time a cached file was last written (its mtime), or None when it does not exist."""
    p = Path(fn)
    if not p.exists():
        return None
    return pd.Timestamp(p.stat().st_mtime, unit="s", tz="UTC").tz_convert(NY).tz_localize(None)


def counts_through(fn: Path) -> pd.Timestamp | None:
    """The last session whose bar a cached file can hold as that session's close (Amendment A11, scorer fix): the last
    session whose close had happened when the file was written (the 16:30 New York rule of pressres.complete_through,
    at the file's mtime). A row dated after it was fetched before that session's close (a pm run's 14:53 refresh holds
    the session so far) and is never a close. None when the file does not exist."""
    t = captured_ny(fn)
    if t is None:
        return None
    from .live import run_origin
    return run_origin("am", t)


def capture_attrs(fn: Path) -> dict:
    """attrs a loader attaches to what it read from a cached file: captured_ny and counts_through (A11, scorer fix).
    Values are unchanged; the scorer cuts at counts_through (capture_cut)."""
    t = captured_ny(fn)
    return {} if t is None else {"captured_ny": t, "counts_through": counts_through(fn)}


def capture_cut(s):
    """A loaded series or frame (date index) without the dates after its counts_through attr (A11, scorer fix: a
    session's bar counts as its close only when it was fetched after that close); unchanged when the attr is absent
    (a stub, or a source that publishes official values only)."""
    ct = getattr(s, "attrs", {}).get("counts_through")
    if ct is None:
        return s
    out = s[s.index <= pd.Timestamp(ct)].copy()
    out.attrs = dict(s.attrs)
    return out


# ----------------------------------------------------------------- Treasury par curve

def treasury_par(years=(2022, 2023, 2024, 2025, 2026), max_age_h: float = 3.0) -> pd.DataFrame:
    """Daily par yields (percent), columns '2 Yr', '30 Yr', ... indexed by date. Past years are cached for good;
    the current year is re-fetched when older than max_age_h."""
    PDIR.mkdir(parents=True, exist_ok=True)
    cur = pd.Timestamp.now(tz=NY).year
    out = []
    for y in years:
        fn = PDIR / f"treasury_par_{y}.csv"
        if (y < cur and not fn.exists()) or (y >= cur and _stale(fn, max_age_h)):
            try:
                fn.write_bytes(_get(TREASURY_URL.format(y=y)).content)
            except Exception:
                if not fn.exists():
                    raise
        x = pd.read_csv(fn)
        x["Date"] = pd.to_datetime(x["Date"], format="%m/%d/%Y")
        out.append(x.set_index("Date"))
    d = pd.concat(out).sort_index()
    return d[~d.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce")


def par_series(tenor: str = "2 Yr", start: str = "1990-01-01") -> pd.Series:
    """FRED history (DGS2 / DGS30) spliced with the Treasury CSV (same series; the CSV is a day fresher)."""
    fid = {"2 Yr": "DGS2", "30 Yr": "DGS30", "10 Yr": "DGS10"}[tenor]
    f = fred(fid)
    t = treasury_par()[tenor].dropna()
    s = pd.concat([f[f.index < t.index[0]], t]).sort_index()
    return s[s.index >= pd.Timestamp(start)].rename(tenor)


# ----------------------------------------------------------------- FRED

def fred(series: str, max_age_h: float = 12.0) -> pd.Series:
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    fn = FRED_DIR / f"{series}.csv"
    if _stale(fn, max_age_h):
        try:
            r = _get(FRED_URL.format(s=series))
            x = pd.read_csv(io.BytesIO(r.content))
            if len(x) > 10:
                fn.write_bytes(r.content)
        except Exception:
            if not fn.exists():
                raise
    x = pd.read_csv(fn)
    x.columns = ["date", "value"]
    x["date"] = pd.to_datetime(x["date"])
    x["value"] = pd.to_numeric(x["value"], errors="coerce")
    return x.dropna().set_index("date")["value"].rename(series)


# ----------------------------------------------------------------- Cboe

def cboe(name: str, max_age_h: float = 3.0) -> pd.Series:
    """Official daily close of a Cboe index (VIX, VIX3M, ...). attrs: captured_ny and counts_through of the cached
    file (A11): the scorer reads no row dated after counts_through (a refresh before a session's close could hold
    that session's value so far)."""
    PDIR.mkdir(parents=True, exist_ok=True)
    fn = PDIR / f"cboe_{name}.csv"
    if _stale(fn, max_age_h):
        try:
            fn.write_bytes(_get(CBOE_URL.format(n=name)).content)
        except Exception:
            if not fn.exists():
                raise
    x = pd.read_csv(fn)
    x.columns = [c.strip().upper() for c in x.columns]
    x["DATE"] = pd.to_datetime(x["DATE"], format="%m/%d/%Y")
    col = "CLOSE" if "CLOSE" in x.columns else x.columns[-1]
    out = x.set_index("DATE")[col].astype(float).rename(name)
    out.attrs.update(capture_attrs(fn))     # A11 (scorer fix): when the file was fetched; values unchanged
    return out


# ----------------------------------------------------------------- Yahoo

def _complete_through() -> pd.Timestamp:
    from .live import run_origin            # the 16:30 New York rule (pressres.complete_through)
    return run_origin("am", pd.Timestamp.now(tz=NY).tz_localize(None))


def yahoo(tickers=YAHOO_TICKERS, start: str = "2004-01-01", max_age_h: float = 3.0) -> pd.DataFrame:
    """Long daily history (unadjusted close and adjusted close) for the gauge inputs and ^TYX. One cached file;
    when stale, the last 15 days are re-downloaded and merged.

    Amendment A9: the cache is rewritten only when something was downloaded (a failed refresh used to reset the
    3-hour freshness clock), and a sidecar records the last complete session when it was written. Rows after that
    session were the session in progress (a pm run's bars so far): once a newer session has closed they are dropped
    and the last 15 days are re-downloaded whatever the file's age, so a partial bar never stands as a close."""
    import yfinance as yf
    PDIR.mkdir(parents=True, exist_ok=True)
    fn = PDIR / "yahoo_long.parquet"
    side = PDIR / "yahoo_long.complete.json"
    if fn.exists():
        d = pd.read_parquet(fn)
    else:
        d = pd.DataFrame()
    ct_now = _complete_through()
    try:
        ct_cache = pd.Timestamp(json.load(open(side))["complete_through"])
    except Exception:
        ct_cache = None
    closed_since = ct_cache is None or ct_cache < ct_now
    if len(d) and ct_cache is not None and closed_since:
        d = d[pd.to_datetime(d["date"]) <= ct_cache]

    def save(frame):
        frame.to_parquet(fn, index=False)
        json.dump({"complete_through": f"{ct_now:%Y-%m-%d}",
                   "written_ny": f"{pd.Timestamp.now(tz=NY):%Y-%m-%d %H:%M:%S}"}, open(side, "w"))
    need = [t for t in tickers if d.empty or t not in set(d["ticker"])]
    if need:
        got = yf.download(need, start=start, auto_adjust=False, group_by="ticker", progress=False, threads=True)
        add = _flatten(got, need)
        if len(add):
            d = pd.concat([d, add], ignore_index=True)
            save(d)
    if _stale(fn, max_age_h) or closed_since:
        s0 = (pd.Timestamp.now(tz=NY).normalize() - pd.Timedelta(days=15)).tz_localize(None)
        got = yf.download(list(tickers), start=s0.strftime("%Y-%m-%d"), auto_adjust=False, group_by="ticker",
                          progress=False, threads=True)
        new = _flatten(got, list(tickers))
        if len(new):
            k_old = d.set_index(["ticker", "date"]).index
            k_new = new.set_index(["ticker", "date"]).index
            d = pd.concat([d[~k_old.isin(k_new)], new], ignore_index=True)
            save(d)
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def _flatten(got: pd.DataFrame, tickers: list) -> pd.DataFrame:
    rows = []
    lv0 = got.columns.get_level_values(0) if isinstance(got.columns, pd.MultiIndex) else []
    for t in tickers:
        if t not in lv0:
            continue
        x = got[t].copy()
        x.columns = [c.lower().replace(" ", "_") for c in x.columns]
        x = x.reset_index().rename(columns={"Date": "date"})
        x["date"] = pd.to_datetime(x["date"]).dt.tz_localize(None).dt.normalize()
        x["ticker"] = t
        rows.append(x.dropna(subset=["close"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def ywide(d: pd.DataFrame, col: str = "close") -> pd.DataFrame:
    return d.pivot(index="date", columns="ticker", values=col).sort_index()


# ----------------------------------------------------------------- prediction markets

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
POLY = "https://gamma-api.polymarket.com"


def kalshi_event(event_ticker: str) -> list:
    """[{ticker, title, subtitle, floor_strike, yes_bid, yes_ask, last, oi, liquidity, close_time}] for an event's
    markets (liquidity in US$: the API's liquidity_dollars, else its liquidity in cents / 100; A10)."""
    r = _get(f"{KALSHI}/events/{event_ticker}?with_nested_markets=true")
    ev = r.json().get("event") or {}
    mk = ev.get("markets") or r.json().get("markets") or []
    out = []
    for m in mk:
        def f(k):
            v = m.get(k)
            try:
                return float(v)
            except (TypeError, ValueError):
                return np.nan
        out.append({"ticker": m.get("ticker"), "title": m.get("title"), "subtitle": m.get("yes_sub_title") or m.get("subtitle"),
                    "floor_strike": f("floor_strike"), "cap_strike": f("cap_strike"), "strike_type": m.get("strike_type"),
                    "yes_bid": f("yes_bid_dollars"), "yes_ask": f("yes_ask_dollars"), "last": f("last_price_dollars"),
                    "oi": f("open_interest_fp"), "liquidity": _liq(f("liquidity_dollars"), f("liquidity") / 100.0),
                    "status": m.get("status"), "close_time": m.get("close_time"), "result": m.get("result")})
    return out


def _liq(*vals) -> float:
    """The first finite, non-negative liquidity value (US$), else NaN."""
    for v in vals:
        if v is not None and np.isfinite(v) and v >= 0:
            return float(v)
    return np.nan


def poly_event(event_id: int) -> list:
    """[{question, group, bid, ask, last, yes, end, closed, volume, liquidity}] for a Polymarket event's markets
    (liquidity: the API's book liquidity in US$, liquidityNum else liquidity, as supply.py's pm_liq; A10)."""
    j = _get(f"{POLY}/events/{event_id}").json()
    out = []
    for m in j.get("markets") or []:
        def f(k):
            try:
                return float(m.get(k))
            except (TypeError, ValueError):
                return np.nan
        try:
            px = json.loads(m.get("outcomePrices") or "[]")
            yes = float(px[0]) if px else np.nan
        except Exception:
            yes = np.nan
        out.append({"question": m.get("question"), "group": m.get("groupItemTitle"), "bid": f("bestBid"), "ask": f("bestAsk"),
                    "last": f("lastTradePrice"), "yes": yes, "end": m.get("endDate"), "closed": bool(m.get("closed")),
                    "active": bool(m.get("active")), "volume": f("volumeNum"),
                    "liquidity": _liq(f("liquidityNum"), f("liquidity")), "updated": m.get("updatedAt")})
    return out


PM_MAX_SPREAD = 0.10    # A6's quote rule (asks 3 and 4), extended to the pressure market column by A10
PM_MIN_LIQ = 500.0      # Polymarket book liquidity (US$) below which there is no market value (A6)


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def market_mid(bid: float, ask: float, last: float = np.nan, max_spread: float = PM_MAX_SPREAD,
               liquidity: float | None = None, min_liq: float | None = None) -> tuple[float, str]:
    """Market value of a yes book under A6's quote rule, which A10 extends to the pressure rows: the midpoint only
    when both sides are quoted (0 < bid <= ask < 1) and the spread is at most max_spread (0.10), and, when min_liq
    is given (Polymarket), the book's liquidity is known and at least min_liq US$. Otherwise the value is blank
    (NaN) and the flag says why -- pm_blank:<reasons> (no_quote, one_sided, crossed, wide_book, low_liquidity,
    liquidity_unknown, joined by '+') with the quote kept as pm_quote=<bid>/<ask> (and pm_last=<x> for the record).
    The last trade is never the market value. Returns (prob, flags) with flags ';'-separated ('' when valid)."""
    b, a, la = _f(bid), _f(ask), _f(last)
    why = []
    if not (np.isfinite(b) and b > 0) and not (np.isfinite(a) and a < 1):
        why.append("no_quote")
    elif not (np.isfinite(b) and b > 0) or not (np.isfinite(a) and a < 1):
        why.append("one_sided")
    elif a < b:
        why.append("crossed")
    elif round(a - b, 9) > max_spread:
        why.append("wide_book")
    if min_liq is not None:
        lq = _f(liquidity)
        if not np.isfinite(lq):
            why.append("liquidity_unknown")
        elif lq < min_liq:
            why.append("low_liquidity")
    if not why:
        return 0.5 * (b + a), ""
    fl = ["pm_blank:" + "+".join(why)]
    if np.isfinite(b) or np.isfinite(a):
        fl.append(f"pm_quote={b:g}/{a:g}")
    if np.isfinite(la):
        fl.append(f"pm_last={la:g}")
    return np.nan, ";".join(fl)


def snapshot_markets(spec: dict, run_id: str) -> dict:
    """Fetch every configured market and archive the raw answer. spec: {key: ("kalshi", event_ticker) or
    ("poly", event_id)}. Returns {key: list-of-markets or {"error": ...}}."""
    PDIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, (venue, ident) in spec.items():
        try:
            out[k] = kalshi_event(ident) if venue == "kalshi" else poly_event(int(ident))
        except Exception as ex:
            out[k] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
        time.sleep(1.2)
    (PDIR / "markets").mkdir(exist_ok=True)
    (PDIR / "markets" / f"{run_id}.json").write_text(json.dumps({"fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                                                                "spec": spec, "data": out}, default=str, indent=1))
    return out
