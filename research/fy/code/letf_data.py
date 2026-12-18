"""Leveraged-ETF data set of the fy program: universe, daily bars, synthetic daily-reset series, tracking checks.

Research only: nothing here places, routes, reviews or approves an order.

Run with the edge venv in isolated mode (it reads downloaded files):

    PY="/home/user/.venv-edge/bin/python -I"
    $PY research/fy/code/letf_data.py download        # Yahoo bars -> data/raw/letf/bars/<SYMBOL>.parquet
    $PY research/fy/code/letf_data.py rates           # data/raw/letf/rates.parquet, vix.parquet
    $PY research/fy/code/letf_data.py leverage        # dates of leverage changes -> letf_leverage_changes.csv
    $PY research/fy/code/letf_data.py splits          # split / bar QA -> letf_splits*.csv, letf_bar_issues.csv
    $PY research/fy/code/letf_data.py track           # synthetic vs actual -> letf_tracking*.csv/json
    $PY research/fy/code/letf_data.py costs           # default annual cost per pair -> letf_costs.csv
    $PY research/fy/code/letf_data.py synth           # data/raw/letf/synth/<UNDERLYING>_L<sign><L>.parquet
    $PY research/fy/code/letf_data.py universe        # research/fy/results/letf_universe.csv (cached web pages)
    $PY research/fy/code/letf_data.py aum             # ProShares NAV / shares / assets history -> data/raw/letf/aum
    $PY research/fy/code/letf_data.py manifest        # data/raw/letf/manifest.json
    $PY research/fy/code/letf_data.py all             # every step but download, in the order above

Loader API (every loader calls guard.check_window on the last date it returns, before returning):

    load_bars(sym, start=None, end=None)
    load_synth(underlying, L, start=None, end=None, cost=None)
    load_rates(start=None, end=None)
    load_vix(start=None, end=None)
    universe()

Conventions
  bars      date, open, high, low, close, adj_close, volume, dividend, split. Yahoo with auto_adjust=False:
            open/high/low/close are split-adjusted (as of the download) but not dividend-adjusted; adj_close is
            split- and dividend-adjusted; dividend is the cash amount on its ex-date (split-adjusted); split is the
            ratio on its ex-date (2.0 for 2-for-1, 0.1 for 1-for-10) and 1.0 on every other day. load_bars applies
            the documented corrections in BAR_REPAIRS (bad prints, missed distributions, a mis-recorded split).
  rates     rf = FRED DTB3 (3-month T-bill, secondary market, discount basis, decimal per year as published),
            with Yahoo ^IRX / 100 filling days after the last FRED value.
  accrual   ACT/360, booked forward (ACCRUAL_TIMING = "fwd"): session t's return carries the financing and fees
            for the calendar days from t to the next session, d(t) = days / 360, at the rate rf(t) of session t.
            A Friday carries 3/360, the session before a holiday carries the holiday. This is how the actual funds
            book it (their NAV moves for the weekend on Friday): see accrual_timing_test() and the
            "accrual_timing_test" entry of letf_tracking_summary.json. Over any span the total equals the
            backward convention (d = days since the previous session, rate of t-1) except at the two ends.
  synthetic r_fund(t) = L * r_u(t) - ((L - 1) * rf(t) + c) * d(t). The same formula holds for L < 0: an inverse
            fund holds its NAV in cash (earns rf) and is short |L| x NAV of index swaps whose financing leg it
            receives, so it earns (1 + |L|) rf = -(L - 1) rf before costs; c is the expense ratio plus |L| times
            the swap spread. r_u is a TOTAL-RETURN return by default (TR index or 1x ETF adj_close where one
            exists; before that the price index plus a constant daily dividend fill), because the funds' swaps
            are on total return: the fitted c is then positive and stable for long and inverse funds alike.
            Zero floor: if 1 + L * r_u(t) <= 0 (or 1 + r_fund(t) <= 0) the fund is worth 0 from that day on.
            OHLC: open(t) = close_f(t-1) * (1 + L * (open_u(t) / close_u(t-1) - 1) - k(t)), k(t) the day's carry;
            high and low the same with high_u and low_u for L > 0, swapped (low_u gives the high) for L < 0.
            The underlying's high/low ratios are first cleaned of 1x-ETF dislocations and bad prints
            (clean_intraday, SPIKE_ETF): they follow the index path, not a fund's own worst print.

Hygiene: this module computes tracking statistics (RMS daily error, slope, R^2, the carry implied by the
intercept) and data checks only. It prints no return, growth or drawdown of any rule or of buy-and-hold.
Only the five loaders above check the window. The build and QA helpers (_bars_raw, underlying_frame, rf_on,
master_sessions, track_fund, track_nav, build_synth_one, ...) read every date without the guard: they exist to
build the files and the tracking statistics, and a study must not call them (review 2026-12-18).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                       # research/fy/code
ROOT = HERE.parents[2]                                       # repository root
if str(HERE) not in sys.path:                                # -I drops the script dir; guard lives next to us
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:                        # read-only import of the universe
    sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw" / "letf"
BARS = RAW / "bars"
SYNTH = RAW / "synth"
WEB = RAW / "web"
LOGS = RAW / "logs"
MANIFEST = RAW / "manifest.json"
RESULTS = ROOT / "research" / "fy" / "results"
UNIVERSE_CSV = RESULTS / "letf_universe.csv"
DOWNLOAD_JSON = RESULTS / "letf_download.json"
FRED_DIR = ROOT / "data" / "raw" / "edge" / "fred"
VXN_FULL = ROOT / "data" / "raw" / "vxn_full.csv"
OPTHIST_PRICES = ROOT / "data" / "raw" / "opthist" / "prices"

NY = "America/New_York"
UA = "research-script/1.0"
BAR_COLS = ["date", "open", "high", "low", "close", "adj_close", "volume", "dividend", "split"]
PX = ["open", "high", "low", "close"]
DAY_BASIS = 360.0
# production jobs in this container use Yahoo in these New York windows: no downloads inside them
YAHOO_BLACKOUT = (("06:00", "07:20"), ("14:45", "15:45"), ("16:40", "17:50"), ("18:20", "18:55"))
MIN_ROWS = 5                                                 # fewer rows = a quote snapshot, not a history
NO_ROWS = "Yahoo returned no priced rows (yfinance: possibly delisted / no timezone found / no price data)"


# ----------------------------------------------------------------------------- small utilities

def log(msg: str) -> None:
    line = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line, flush=True)
    try:
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOGS / "letf_data.log", "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=1, default=str) + "\n").encode())


def _atomic_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{os.getpid()}-{path.name}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def in_yahoo_blackout(now: pd.Timestamp | None = None) -> bool:
    now = now or pd.Timestamp.now(tz=NY)
    hm = now.strftime("%H:%M")
    return any(a <= hm < b for a, b in YAHOO_BLACKOUT)


def bar_path(sym: str) -> Path:
    return BARS / f"{sym}.parquet"


def last_complete_session(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Latest calendar date whose regular session has closed (17:00 New York cut-off; weekends roll back)."""
    now = now or pd.Timestamp.now(tz=NY)
    d = now.normalize().tz_localize(None)
    if now.hour < 17:
        d -= pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d


# ----------------------------------------------------------------------------- Yahoo bars

def frame_from_yahoo(sub: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Yahoo per-ticker frame (Open..Stock Splits) -> BAR_COLS. Actions on rows without a price are folded into
    the next priced row so the split chain and dividends are not lost (same rule as prices.py)."""
    notes: list[str] = []
    x = sub.copy()
    x.columns = [str(c) for c in x.columns]
    ren = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close",
           "Volume": "volume", "Dividends": "dividend", "Stock Splits": "split"}
    x = x.rename(columns=ren)
    for c in ren.values():
        if c not in x:
            x[c] = np.nan
    x.index = pd.DatetimeIndex(x.index)
    if x.index.tz is not None:
        x.index = x.index.tz_localize(None)
    x.index = x.index.normalize()
    x = x[~x.index.duplicated(keep="last")].sort_index()
    x["dividend"] = pd.to_numeric(x["dividend"], errors="coerce").fillna(0.0)
    sp = pd.to_numeric(x["split"], errors="coerce").fillna(0.0)
    x["split"] = sp.where(sp > 0, 1.0)
    priced = x["close"].notna().to_numpy()
    if not priced.any():
        return pd.DataFrame(columns=BAR_COLS), ["no priced rows"]
    split_v, div_v = x["split"].to_numpy(dtype=float, copy=True), x["dividend"].to_numpy(dtype=float, copy=True)
    carry_s, carry_d, keep = 1.0, 0.0, []
    for i, ok in enumerate(priced):
        if not ok:
            if split_v[i] != 1.0 or div_v[i] != 0.0:
                notes.append(f"action on unpriced row {x.index[i]:%Y-%m-%d} folded forward "
                             f"(split {split_v[i]}, dividend {div_v[i]})")
            carry_s *= split_v[i]
            carry_d += div_v[i]
            continue
        split_v[i] *= carry_s
        div_v[i] += carry_d
        carry_s, carry_d = 1.0, 0.0
        keep.append(i)
    if carry_s != 1.0 or carry_d != 0.0:
        notes.append(f"action after the last priced row dropped (split {carry_s}, dividend {carry_d})")
    x["split"], x["dividend"] = split_v, div_v
    x = x.iloc[keep].copy().reset_index(names="date")
    for c in BAR_COLS[1:]:
        x[c] = pd.to_numeric(x[c], errors="coerce").astype("float64")
    x["date"] = pd.to_datetime(x["date"]).astype("datetime64[ns]")
    return x[BAR_COLS], notes


def _yf_errors() -> dict:
    try:
        from yfinance import shared
        return dict(getattr(shared, "_ERRORS", {}) or {})
    except Exception:
        return {}


def _download_batch(syms: list[str], end_excl: str) -> tuple[dict, dict]:
    """Full history (period='max'); rows after end_excl are dropped by the caller."""
    import yfinance as yf
    raw = yf.download(syms, period="max", auto_adjust=False, actions=True, group_by="ticker",
                      threads=True, progress=False, timeout=30)
    errs = _yf_errors()
    got: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return got, errs
    multi = isinstance(raw.columns, pd.MultiIndex)
    lvl0 = set(raw.columns.get_level_values(0)) if multi else set()
    for t in syms:
        if multi and t in lvl0:
            sub = raw[t]
        elif not multi and len(syms) == 1:
            sub = raw
        else:
            continue
        sub = sub.dropna(how="all")
        if not sub.empty and "Close" in sub and sub["Close"].notna().any():
            got[t] = sub
    return got, errs


def _read_download_record() -> dict:
    if DOWNLOAD_JSON.exists():
        try:
            return json.loads(DOWNLOAD_JSON.read_text())
        except json.JSONDecodeError:
            pass
    return {"saved": {}, "missing": {}, "notes": {}}


def download(symbols: list[str], refresh: bool = False, batch: int = 40, pause: float = 4.0,
             single_retry: bool = True, end: str | None = None) -> dict:
    """Resumable Yahoo download of full daily histories (auto_adjust=False, actions=True).

    Saves data/raw/letf/bars/<SYMBOL>.parquet per symbol (skips existing files unless refresh), batches of `batch`,
    then failures in batches of 8, then one by one. Refuses to start a batch inside a production Yahoo window.
    Every failure is recorded with its reason in research/fy/results/letf_download.json."""
    end_incl = pd.Timestamp(end) if end else last_complete_session()
    end_excl = (end_incl + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rec = _read_download_record()
    todo = [s for s in dict.fromkeys(symbols) if refresh or not bar_path(s).exists()]
    log(f"download: {len(symbols)} symbols, {len(todo)} to fetch, through {end_incl:%Y-%m-%d}")
    fetched = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    def save(sym: str, sub: pd.DataFrame) -> bool:
        df, notes = frame_from_yahoo(sub)
        df = df[df["date"] <= end_incl]
        if len(df) < MIN_ROWS:
            return False
        _atomic_parquet(bar_path(sym), df)
        rec["saved"][sym] = {"fetched_utc": fetched, "rows": int(len(df)), "first": f"{df['date'].min():%Y-%m-%d}",
                             "last": f"{df['date'].max():%Y-%m-%d}"}
        if notes:
            rec["notes"][sym] = notes
        rec["missing"].pop(sym, None)
        return True

    pending = list(todo)
    sizes = [batch, 8] + ([1] if single_retry else [])
    for attempt, size in enumerate(sizes):
        if not pending:
            break
        nxt: list[str] = []
        for i in range(0, len(pending), size):
            if in_yahoo_blackout():
                _atomic_json(DOWNLOAD_JSON, rec)
                raise SystemExit("inside a production Yahoo window (New York time): stopped; rerun later to resume")
            chunk = pending[i:i + size]
            for k in range(4):
                try:
                    got, errs = _download_batch(chunk, end_excl)
                    break
                except Exception as e:                       # rate limit or transient network trouble
                    wait = 30 * (2 ** k)
                    log(f"  batch error {type(e).__name__}: {str(e)[:200]}; sleeping {wait}s")
                    time.sleep(wait)
            else:
                got, errs = {}, {s: "batch failed 4 times" for s in chunk}
            limited = any("Rate" in str(v) or "Too Many" in str(v) for v in errs.values())
            for s in chunk:
                if s in got and save(s, got[s]):
                    continue
                nxt.append(s)
                rec["missing"][s] = str(errs.get(s, errs.get(s.upper(), NO_ROWS)))[:300]
            log(f"  attempt {attempt + 1} batch {i // size + 1}/{(len(pending) + size - 1) // size}: "
                f"{sum(1 for s in chunk if s in got)}/{len(chunk)} returned")
            _atomic_json(DOWNLOAD_JSON, rec)
            time.sleep(pause * (8 if limited else 1))
        pending = nxt
    rec["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    _atomic_json(DOWNLOAD_JSON, rec)
    log(f"download done: {len(todo) - len(pending)} saved, {len(pending)} missing")
    return {"saved": [s for s in todo if s not in pending], "missing": {s: rec["missing"].get(s) for s in pending}}


# ----------------------------------------------------------------------------- web pages (universe facts)

SA_ETF = "https://stockanalysis.com/etf/{t}/"
SA_PROVIDER = "https://stockanalysis.com/etf/provider/{p}/"
SA_PROVIDERS = ("proshares", "direxion", "rex-microsectors", "rex-shares", "tradr", "graniteshares", "defiance",
                "tuttle-capital-management", "etracs", "axs-investments", "tidal", "roundhill", "kraneshares",
                "strategy-shares")


def fetch_cached(url: str, path: Path, refresh: bool = False, pause: float = 2.0, tries: int = 3) -> tuple[int, str]:
    """GET url with the generic research user agent; cache the body at path (status in path + '.status').
    Returns (status, text). Pages are untrusted data: they are parsed with fixed patterns, never executed."""
    import requests
    st_path = path.with_name(path.name + ".status")
    if path.exists() and st_path.exists() and not refresh:
        return int(st_path.read_text().split()[0]), path.read_text(encoding="utf-8", errors="replace")
    status, text = 0, ""
    for k in range(tries):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=40)
            status, text = r.status_code, r.text
            if status == 429:
                time.sleep(20 * (k + 1))
                continue
            break
        except Exception as e:                               # network trouble: retry
            status, text = -1, f"{type(e).__name__}: {e}"
            time.sleep(5 * (k + 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    st_path.write_text(f"{status} {dt.datetime.now(dt.timezone.utc):%Y-%m-%d} {url}\n")
    time.sleep(pause)
    return status, text


def read_date_of(path: Path) -> str:
    """The UTC date a cached page was fetched (from its .status sidecar)."""
    st = path.with_name(path.name + ".status")
    try:
        return st.read_text().split()[1]
    except (OSError, IndexError):
        try:                                                 # pages saved without a sidecar: the file's date
            return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%d")
        except OSError:
            return ""


def parse_sa_provider(html: str) -> list[dict]:
    """Rows of a stockanalysis provider page: symbol, name, assets, expense ratio (performance columns ignored)."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    t = soup.find("table", id="main-table")
    if t is None:
        return []
    heads = [th.get("id") for th in t.find("thead").find_all("th")]
    out = []
    for tr in t.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        d = {heads[i]: tds[i].get_text(strip=True) for i in range(min(len(tds), len(heads)))}
        out.append({"symbol": d.get("s"), "name": d.get("n"), "assets": d.get("aum"),
                    "expense_ratio": d.get("expenseRatio")})
    return out


def parse_money(s) -> float | None:
    """'$28.41B' / '29.38B' / '614.05M' -> float."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    m = re.match(r"\$?([\d.,]+)\s*([KMBT]?)", str(s).strip())
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    return v * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)]


def parse_pct(s) -> float | None:
    m = re.match(r"([\d.]+)%", str(s or "").strip())
    return float(m.group(1)) if m else None


def parse_sa_fund(html: str) -> dict:
    """Facts from a stockanalysis ETF page, by fixed labels only (never price or return fields)."""
    from bs4 import BeautifulSoup
    r: dict = {}
    m = re.search(r'quote:\{(.*?)\},state:"(\w+)",archived:(\w+)', html, re.S)
    if m:
        r["sa_state"], r["sa_archived"] = m.group(2), m.group(3)
        t = re.search(r'td:"([\d-]+)"', m.group(1))
        r["sa_quote_date"] = t.group(1) if t else None
    for key, pat in (("inception", r'inception:"([\d-]*)"'), ("provider", r'provider:"([^"]*)"')):
        mm = re.search(pat, html)
        r[key] = mm.group(1) if mm else None
    tx = BeautifulSoup(html, "lxml").get_text("\n", strip=True)
    for key, pat in (("expense_ratio", r"Expense Ratio\n([\d.]+%)"), ("assets", r"Assets\n(\$[\d.,]+[KMBT]?)"),
                     ("index_tracked", r"Index Tracked\n([^\n]+)\n"), ("exchange", r"Stock Exchange\n([A-Za-z ]+)\n"),
                     ("category", r"Category\n([^\n]+)\n"), ("shares_out", r"Shares Out\n([\d.,]+[KMBT]?)\n")):
        mm = re.search(pat, tx)
        r[key] = mm.group(1) if mm else None
    nm = re.search(r"for the [\w.]+ ETF \((.+?)\) with an overview", html)
    r["fund_name_page"] = nm.group(1) if nm else None
    site = re.search(r'href="(https?://[^"]+)"[^>]*title="Official ETF Website"', html)
    r["issuer_url"] = site.group(1) if site else None
    lv = re.search(r"provides (-?\d(?:\.\d+)?)x (?:leveraged|inverse|daily)", tx)
    r["sa_leverage_text"] = lv.group(1) if lv else None
    return r


# ----------------------------------------------------------------------------- underlyings and curated fund map

# key -> name of the index (as the funds name it), Yahoo price-index symbol (None if Yahoo has no history),
# total-return proxy (an official TR index or a 1x ETF's adj_close), OHLC proxy ETF, and notes.
# The synthetic basis is total return (underlying_frame, basis 'tr'): a TR index, the price index plus the ETF's
# trailing distribution yield (tr_mode 'price+yield'), or the 1x ETF's adj_close; spliced to the price index plus a
# constant dividend fill before the proxy starts.
UNDERLYINGS: dict[str, dict] = {
    # (a) broad indices
    "SPX": dict(name="S&P 500", price="^GSPC", tr="^SP500TR", etf="SPY"),
    "NDX": dict(name="Nasdaq-100", price="^NDX", tr="QQQ", etf="QQQ"),
    "DJI": dict(name="Dow Jones Industrial Average", price="^DJI", tr="DIA", etf="DIA"),
    "RUT": dict(name="Russell 2000", price="^RUT", tr="^RUTTR", etf="IWM"),
    "MID": dict(name="S&P MidCap 400", price="^MID", tr="MDY", etf="MDY"),
    "SML": dict(name="S&P SmallCap 600", price=None, tr="IJR", etf="IJR"),
    "SPXEW": dict(name="S&P 500 Equal Weight", price=None, tr="RSP", etf="RSP"),
    "NDXEW": dict(name="Nasdaq-100 Equal Weighted", price=None, tr="QQEW", etf="QQEW"),
    "SPXHB": dict(name="S&P 500 High Beta", price=None, tr="SPHB", etf="SPHB"),
    "NDXMEGA": dict(name="Nasdaq-100 Mega / Top 30 (no Yahoo proxy; QQQ used as a stand-in)", price=None, tr="QQQ",
                    etf="QQQ", proxy_quality="stand-in"),
    # (b) sectors and industries
    "SOX": dict(name="PHLX Semiconductor (SOX); NYSE (ICE) Semiconductor Index for SOXL/SOXS today", price="^SOX",
                tr="SOXX", etf="SOXX"),
    "DJSEMI": dict(name="Dow Jones U.S. Semiconductors Index (USD, SSG); ^SOX used as the price proxy", price="^SOX",
                   tr="SOXX", etf="SOXX", proxy_quality="stand-in"),
    "TECH": dict(name="Technology Select Sector Index", price=None, tr="XLK", etf="XLK"),
    "FIN": dict(name="Financial Select Sector Index", price=None, tr="XLF", etf="XLF"),
    "ENERGY": dict(name="Energy Select Sector Index", price=None, tr="XLE", etf="XLE"),
    "HEALTH": dict(name="Health Care Select Sector Index", price=None, tr="XLV", etf="XLV"),
    "UTIL": dict(name="Utilities Select Sector Index", price=None, tr="XLU", etf="XLU"),
    "INDU": dict(name="Industrials Select Sector Index", price=None, tr="XLI", etf="XLI"),
    "DISC": dict(name="Consumer Discretionary Select Sector Index", price=None, tr="XLY", etf="XLY"),
    "STAPLES": dict(name="Consumer Staples Select Sector Index", price=None, tr="XLP", etf="XLP"),
    "MATERIALS": dict(name="Materials Select Sector Index", price=None, tr="XLB", etf="XLB"),
    "COMM": dict(name="Communication Services Select Sector Index", price=None, tr="XLC", etf="XLC"),
    "REIT": dict(name="Real Estate Select Sector Index / Dow Jones U.S. Real Estate (IYR used: longer history)",
                 price=None, tr="IYR", etf="IYR"),
    "NBI": dict(name="Nasdaq Biotechnology Index", price="^NBI", tr="IBB", etf="IBB"),
    "XBI": dict(name="S&P Biotechnology Select Industry Index", price=None, tr="XBI", etf="XBI"),
    "PHARMA": dict(name="S&P Pharmaceuticals Select Industry Index", price=None, tr="XPH", etf="XPH"),
    "REGBANK": dict(name="S&P Regional Banks Select Industry Index", price=None, tr="KRE", etf="KRE"),
    "BIGBANK": dict(name="Solactive MicroSectors U.S. Big Banks (KBWB used as a stand-in)", price=None, tr="KBWB",
                    etf="KBWB", proxy_quality="stand-in"),
    "HOME": dict(name="Dow Jones U.S. Select Home Construction Index", price=None, tr="ITB", etf="ITB"),
    "RETAIL": dict(name="S&P Retail Select Industry Index", price=None, tr="XRT", etf="XRT"),
    "TRANS": dict(name="Dow Jones Transportation Average", price="^DJT", tr="IYT", etf="IYT"),
    "AERO": dict(name="Dow Jones U.S. Select Aerospace & Defense Index", price=None, tr="ITA", etf="ITA"),
    "INTERNET": dict(name="Dow Jones Internet Composite Index", price=None, tr="FDN", etf="FDN"),
    "OGEP": dict(name="S&P Oil & Gas Exploration & Production Select Industry Index", price=None, tr="XOP", etf="XOP"),
    "BIGOIL": dict(name="Solactive MicroSectors U.S. Big Oil (XLE used as a stand-in)", price=None, tr="XLE",
                   etf="XLE", proxy_quality="stand-in"),
    "GDM": dict(name="NYSE Arca Gold Miners Index", price=None, tr="GDX", etf="GDX"),
    "GDXJ": dict(name="MVIS Global Junior Gold Miners Index", price=None, tr="GDXJ", etf="GDXJ"),
    "SILMIN": dict(name="Silver miners (SIL used as a stand-in)", price=None, tr="SIL", etf="SIL",
                   proxy_quality="stand-in"),
    "URANIUM": dict(name="Uranium industry (URA used as a stand-in)", price=None, tr="URA", etf="URA",
                    proxy_quality="stand-in"),
    "ROBO": dict(name="Indxx Global Robotics & AI Thematic (BOTZ)", price=None, tr="BOTZ", etf="BOTZ"),
    "CLOUD": dict(name="ISE CTA Cloud Computing Index", price=None, tr="SKYY", etf="SKYY"),
    "FANG": dict(name="NYSE FANG+ Index (FNGS, the 1x ETN, as proxy)", price=None, tr="FNGS", etf="FNGS"),
    "MAG7": dict(name="Magnificent Seven basket (MAGS as proxy)", price=None, tr="MAGS", etf="MAGS"),
    "CYBER": dict(name="Cyber security (HACK as a stand-in)", price=None, tr="HACK", etf="HACK",
                  proxy_quality="stand-in"),
    "NATGASEQ": dict(name="Natural gas related equities (FCG as a stand-in)", price=None, tr="FCG", etf="FCG",
                     proxy_quality="stand-in"),
    "AGRI": dict(name="Agribusiness (MOO as a stand-in)", price=None, tr="MOO", etf="MOO", proxy_quality="stand-in"),
    "ARKK": dict(name="ARK Innovation ETF (ARKK)", price=None, tr="ARKK", etf="ARKK"),
    "TRAVEL": dict(name="Travel (JETS as a stand-in)", price=None, tr="JETS", etf="JETS", proxy_quality="stand-in"),
    "SMH": dict(name="VanEck Semiconductor ETF (SMH)", price=None, tr="SMH", etf="SMH"),
    # (d) diversifiers
    "TSY20": dict(name="ICE U.S. Treasury 20+ Year Index", price=None, tr="TLT", etf="TLT"),
    "TSY710": dict(name="ICE U.S. Treasury 7-10 Year Index", price=None, tr="IEF", etf="IEF"),
    "GOLD": dict(name="Gold (Bloomberg Gold Subindex for UGL/GLL; GLD as the spot proxy)", price=None, tr="GLD",
                 etf="GLD"),
}

# Curated map of the index, sector and diversifier funds: ticker -> (issuer, group, underlying key or None, leverage).
# Leverage is the CURRENT daily target; LEV_HISTORY records earlier targets. Group codes:
#   a_broad (S&P 500, Nasdaq-100, Dow, Russell 2000, MidCap 400), a_broad_other (other broad or style indices),
#   b_sector (sectors, industries, themes), d_treasury, d_gold.
FUND_MAP: dict[str, tuple] = {
    # ProShares, broad
    "SSO": ("ProShares", "a_broad", "SPX", 2), "SDS": ("ProShares", "a_broad", "SPX", -2),
    "UPRO": ("ProShares", "a_broad", "SPX", 3), "SPXU": ("ProShares", "a_broad", "SPX", -3),
    "QLD": ("ProShares", "a_broad", "NDX", 2), "QID": ("ProShares", "a_broad", "NDX", -2),
    "TQQQ": ("ProShares", "a_broad", "NDX", 3), "SQQQ": ("ProShares", "a_broad", "NDX", -3),
    "DDM": ("ProShares", "a_broad", "DJI", 2), "DXD": ("ProShares", "a_broad", "DJI", -2),
    "UDOW": ("ProShares", "a_broad", "DJI", 3), "SDOW": ("ProShares", "a_broad", "DJI", -3),
    "UWM": ("ProShares", "a_broad", "RUT", 2), "TWM": ("ProShares", "a_broad", "RUT", -2),
    "URTY": ("ProShares", "a_broad", "RUT", 3), "SRTY": ("ProShares", "a_broad", "RUT", -3),
    "MVV": ("ProShares", "a_broad", "MID", 2), "MZZ": ("ProShares", "a_broad", "MID", -2),
    "UMDD": ("ProShares", "a_broad", "MID", 3), "SMDD": ("ProShares", "a_broad", "MID", -3),
    "SAA": ("ProShares", "a_broad_other", "SML", 2), "SDD": ("ProShares", "a_broad_other", "SML", -2),
    "URSP": ("ProShares", "a_broad_other", "SPXEW", 2), "EQQQ": ("ProShares", "a_broad_other", "NDXEW", 2),
    "QQUP": ("ProShares", "a_broad_other", "NDXMEGA", 2), "QQDN": ("ProShares", "a_broad_other", "NDXMEGA", -2),
    "QQXL": ("ProShares", "a_broad_other", "NDXMEGA", 2),
    # Direxion, broad
    "SPXL": ("Direxion", "a_broad", "SPX", 3), "SPXS": ("Direxion", "a_broad", "SPX", -3),
    "SPUU": ("Direxion", "a_broad", "SPX", 2), "TNA": ("Direxion", "a_broad", "RUT", 3),
    "TZA": ("Direxion", "a_broad", "RUT", -3), "MIDU": ("Direxion", "a_broad", "MID", 3),
    "HIBL": ("Direxion", "a_broad_other", "SPXHB", 3), "HIBS": ("Direxion", "a_broad_other", "SPXHB", -3),
    # Tradr calendar-reset funds (not daily reset: no synthetic validation)
    "SPYQ": ("Tradr", "a_broad", None, 2), "QQQP": ("Tradr", "a_broad_other", None, 2),
    "MQQQ": ("Tradr", "a_broad_other", None, 2),
    # ETRACS monthly-reset ETNs
    "SMHB": ("UBS ETRACS", "a_broad_other", None, 2), "HDLB": ("UBS ETRACS", "a_broad_other", None, 2),
    # ProShares, sectors
    "USD": ("ProShares", "b_sector", "DJSEMI", 2), "SSG": ("ProShares", "b_sector", "DJSEMI", -2),
    "ROM": ("ProShares", "b_sector", "TECH", 2), "REW": ("ProShares", "b_sector", "TECH", -2),
    "UYG": ("ProShares", "b_sector", "FIN", 2), "SKF": ("ProShares", "b_sector", "FIN", -2),
    "RXL": ("ProShares", "b_sector", "HEALTH", 2), "RXD": ("ProShares", "b_sector", "HEALTH", -2),
    "DIG": ("ProShares", "b_sector", "ENERGY", 2), "DUG": ("ProShares", "b_sector", "ENERGY", -2),
    "URE": ("ProShares", "b_sector", "REIT", 2), "SRS": ("ProShares", "b_sector", "REIT", -2),
    "UYM": ("ProShares", "b_sector", "MATERIALS", 2), "SMN": ("ProShares", "b_sector", "MATERIALS", -2),
    "UXI": ("ProShares", "b_sector", "INDU", 2), "SIJ": ("ProShares", "b_sector", "INDU", -2),
    "UPW": ("ProShares", "b_sector", "UTIL", 2), "SDP": ("ProShares", "b_sector", "UTIL", -2),
    "UGE": ("ProShares", "b_sector", "STAPLES", 2), "SZK": ("ProShares", "b_sector", "STAPLES", -2),
    "UCC": ("ProShares", "b_sector", "DISC", 2), "SCC": ("ProShares", "b_sector", "DISC", -2),
    "LTL": ("ProShares", "b_sector", "COMM", 2), "BIB": ("ProShares", "b_sector", "NBI", 2),
    "BIS": ("ProShares", "b_sector", "NBI", -2), "SKYU": ("ProShares", "b_sector", "CLOUD", 2),
    # Direxion, sectors and industries
    "SOXL": ("Direxion", "b_sector", "SOX", 3), "SOXS": ("Direxion", "b_sector", "SOX", -3),
    "TECL": ("Direxion", "b_sector", "TECH", 3), "TECS": ("Direxion", "b_sector", "TECH", -3),
    "FAS": ("Direxion", "b_sector", "FIN", 3), "FAZ": ("Direxion", "b_sector", "FIN", -3),
    "ERX": ("Direxion", "b_sector", "ENERGY", 2), "ERY": ("Direxion", "b_sector", "ENERGY", -2),
    "CURE": ("Direxion", "b_sector", "HEALTH", 3), "DRN": ("Direxion", "b_sector", "REIT", 3),
    "DRV": ("Direxion", "b_sector", "REIT", -3), "UTSL": ("Direxion", "b_sector", "UTIL", 3),
    "DUSL": ("Direxion", "b_sector", "INDU", 3), "WANT": ("Direxion", "b_sector", "DISC", 3),
    "LABU": ("Direxion", "b_sector", "XBI", 3), "LABD": ("Direxion", "b_sector", "XBI", -3),
    "NAIL": ("Direxion", "b_sector", "HOME", 3), "DPST": ("Direxion", "b_sector", "REGBANK", 3),
    "RETL": ("Direxion", "b_sector", "RETAIL", 3), "TPOR": ("Direxion", "b_sector", "TRANS", 3),
    "DFEN": ("Direxion", "b_sector", "AERO", 3), "PILL": ("Direxion", "b_sector", "PHARMA", 3),
    "WEBL": ("Direxion", "b_sector", "INTERNET", 3), "WEBS": ("Direxion", "b_sector", "INTERNET", -3),
    "GUSH": ("Direxion", "b_sector", "OGEP", 2), "DRIP": ("Direxion", "b_sector", "OGEP", -2),
    "NUGT": ("Direxion", "b_sector", "GDM", 2), "DUST": ("Direxion", "b_sector", "GDM", -2),
    "JNUG": ("Direxion", "b_sector", "GDXJ", 2), "JDST": ("Direxion", "b_sector", "GDXJ", -2),
    "URAA": ("Direxion", "b_sector", "URANIUM", 2), "UBOT": ("Direxion", "b_sector", "ROBO", 2),
    "AIBU": ("Direxion", "b_sector", None, 2), "AIBD": ("Direxion", "b_sector", None, -2),
    "QQQU": ("Direxion", "b_sector", "MAG7", 2), "FNGG": ("Direxion", "b_sector", "FANG", 2),
    "TSXU": ("Direxion", "b_sector", None, 2), "TSXD": ("Direxion", "b_sector", None, -2),
    "TTXU": ("Direxion", "b_sector", None, 2), "TTXD": ("Direxion", "b_sector", None, -2),
    "TBXU": ("Direxion", "b_sector", None, 2), "TEXU": ("Direxion", "b_sector", None, 2),
    # MicroSectors ETNs (BMO; REX is the marketing partner)
    "FNGU": ("MicroSectors (BMO)", "b_sector", "FANG", 3), "FNGD": ("MicroSectors (BMO)", "b_sector", "FANG", -3),
    "FNGO": ("MicroSectors (BMO)", "b_sector", "FANG", 2), "BULZ": ("MicroSectors (BMO)", "b_sector", None, 3),
    "BERZ": ("MicroSectors (BMO)", "b_sector", None, -3), "SMHU": ("MicroSectors (BMO)", "b_sector", "SMH", 3),
    "SMHD": ("MicroSectors (BMO)", "b_sector", "SMH", -3), "AIQU": ("MicroSectors (BMO)", "b_sector", None, 3),
    "AIQD": ("MicroSectors (BMO)", "b_sector", None, -3), "BNKU": ("MicroSectors (BMO)", "b_sector", "BIGBANK", 3),
    "BNKD": ("MicroSectors (BMO)", "b_sector", "BIGBANK", -3), "NRGU": ("MicroSectors (BMO)", "b_sector", "BIGOIL", 3),
    "NRGD": ("MicroSectors (BMO)", "b_sector", "BIGOIL", -3), "OILU": ("MicroSectors (BMO)", "b_sector", "OGEP", 3),
    "OILD": ("MicroSectors (BMO)", "b_sector", "OGEP", -3), "GDXU": ("MicroSectors (BMO)", "b_sector", "GDM", 3),
    "GDXD": ("MicroSectors (BMO)", "b_sector", "GDM", -3), "FLYU": ("MicroSectors (BMO)", "b_sector", "TRAVEL", 3),
    "FLYD": ("MicroSectors (BMO)", "b_sector", "TRAVEL", -3), "XLCD": ("MicroSectors (BMO)", "b_sector", "COMM", -3),
    "XLPD": ("MicroSectors (BMO)", "b_sector", "STAPLES", -3), "WTIU": ("MicroSectors (BMO)", "b_sector", None, 3),
    "WTID": ("MicroSectors (BMO)", "b_sector", None, -3),
    # other issuers, sectors and themes
    "MAGX": ("Roundhill", "b_sector", "MAG7", 2), "TARK": ("Tradr (AXS)", "b_sector", "ARKK", 2),
    "QUAT": ("Tradr", "b_sector", None, 2), "MEMT": ("Tradr", "b_sector", None, 2), "SPAT": ("Tradr", "b_sector", None, 2),
    "QPUX": ("Defiance", "b_sector", None, 2), "SPCL": ("Defiance", "b_sector", None, 2),
    # (d) diversifiers
    "UBT": ("ProShares", "d_treasury", "TSY20", 2), "TBT": ("ProShares", "d_treasury", "TSY20", -2),
    "TTT": ("ProShares", "d_treasury", "TSY20", -3), "TMF": ("Direxion", "d_treasury", "TSY20", 3),
    "TMV": ("Direxion", "d_treasury", "TSY20", -3), "UST": ("ProShares", "d_treasury", "TSY710", 2),
    "PST": ("ProShares", "d_treasury", "TSY710", -2), "TYD": ("Direxion", "d_treasury", "TSY710", 3),
    "TYO": ("Direxion", "d_treasury", "TSY710", -3),
    "UGL": ("ProShares", "d_gold", "GOLD", 2), "GLL": ("ProShares", "d_gold", "GOLD", -2),
    "UGLD": ("Direxion", "d_gold", "GOLD", 2), "GLLD": ("MicroSectors (BMO)", "d_gold", "GOLD", 3),
    "DULL": ("MicroSectors (BMO)", "d_gold", "GOLD", -3),
}

# Earlier leverage targets: ticker -> list of (last date of the old target, old leverage, source note).
# Direxion cut these funds from 3x to 2x in spring 2020 (Wikipedia "Direxion" lists them as "Became 2X in May 2020");
# the last session at 3x was located in the data by locate_leverage_change (letf_leverage_changes.csv): the slope of
# the fund's daily return on the index return is close to 3 before and close to 2 after the located date.
_LEV2020 = {"ERX": ("2020-03-31", 3), "ERY": ("2020-03-31", -3), "NUGT": ("2020-03-17", 3), "DUST": ("2020-03-17", -3),
            "JNUG": ("2020-03-16", 3), "JDST": ("2020-03-17", -3), "GUSH": ("2020-03-06", 3), "DRIP": ("2020-03-09", -3)}
LEV_HISTORY: dict[str, list] = {t: [(d, lv, "3x until the located date (data: letf_leverage_changes.csv; Wikipedia: "
                                            "Direxion, 'Became 2X in May 2020')")] for t, (d, lv) in _LEV2020.items()}
# Single-stock funds: first session at the current leverage, located in the data (the ANT table gives the issuer's
# 'on or about' dates: 2024-01-22 for GraniteShares, about 2024-04-02 for Direxion, 2024-07-15 unverified for TSLQ).
LEV_CHANGE_FOUND: dict[str, str] = {
    "AAPU": "2024-04-02", "AMZU": "2024-04-01", "GGLL": "2024-04-02", "MSFU": "2024-03-27", "NVDU": "2024-04-02",
    "TSLL": "2024-04-02", "AAPB": "2024-01-22", "BABX": "2024-01-23", "FBL": "2024-01-22", "NVDL": "2024-01-22",
    "NVD": "2024-01-24", "TSLR": "2024-01-19", "TSDD": "2024-01-22", "TSLQ": "2024-07-16"}

# Funds that closed, with the closing facts and the page each was read from. (ticker, issuer, group, underlying
# key, leverage, fund name, last trading day or month, source url, note)
PS_PRESS = "https://www.proshares.com/press-releases/"
WIKI_DXN = "https://en.wikipedia.org/wiki/Direxion"
CLOSED_ABD: list[tuple] = [
    ("UCOM", "ProShares", "b_sector", "COMM", 3, "UltraPro Communication Services Select Sector", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("SCOM", "ProShares", "b_sector", "COMM", -3, "UltraPro Short Communication Services Select Sector", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("UBIO", "ProShares", "b_sector", "NBI", 3, "UltraPro Nasdaq Biotechnology", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("ZBIO", "ProShares", "b_sector", "NBI", -3, "UltraPro Short Nasdaq Biotechnology", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("FINU", "ProShares", "b_sector", "FIN", 3, "UltraPro Financial Select Sector", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("FINZ", "ProShares", "b_sector", "FIN", -3, "UltraPro Short Financial Select Sector", "2020-03-27",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup", "halted before the open 2020-03-30 (release 2020-03-15)"),
    ("XCOM", "ProShares", "b_sector", "COMM", 2, "Ultra Communication Services Select Sector", "2020-10-01",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup---updated-101320",
     "halted before the open 2020-10-02 (release 2020-09-15)"),
    ("YCOM", "ProShares", "b_sector", "COMM", -2, "UltraShort Communication Services Select Sector", "2020-10-01",
     PS_PRESS + "proshares-announces-changes-to-etf-lineup---updated-101320",
     "halted before the open 2020-10-02 (release 2020-09-15)"),
    ("MDLL", "Direxion", "a_broad", "MID", 2, "Direxion Daily Mid Cap Bull 2X", "2015-10", WIKI_DXN, "month only"),
    ("MIDZ", "Direxion", "a_broad", "MID", -3, "Direxion Daily Mid Cap Bear 3X", "2020-04", WIKI_DXN, "month only"),
    ("WDRW", "Direxion", "b_sector", "REGBANK", -3, "Direxion Daily Regional Banks Bear 3X", "2020-04", WIKI_DXN,
     "month only"),
    ("GASL", "Direxion", "b_sector", "NATGASEQ", 3, "Direxion Daily Natural Gas Related Bull 3X", "2020-04", WIKI_DXN,
     "month only"),
    ("GASX", "Direxion", "b_sector", "NATGASEQ", -3, "Direxion Daily Natural Gas Related Bear 3X", "2020-04", WIKI_DXN,
     "month only"),
    ("COWL", "Direxion", "b_sector", "AGRI", 3, "Direxion Daily Agribusiness Bull 3X", "2012-09", WIKI_DXN, "month only"),
    ("COWS", "Direxion", "b_sector", "AGRI", -3, "Direxion Daily Agribusiness Bear 3X", "2012-09", WIKI_DXN, "month only"),
    ("MATL", "Direxion", "b_sector", "MATERIALS", 3, "Direxion Daily Basic Materials Bull 3X", "2015-10", WIKI_DXN,
     "month only"),
    ("MATS", "Direxion", "b_sector", "MATERIALS", -3, "Direxion Daily Basic Materials Bear 3X", "2012-09", WIKI_DXN,
     "month only"),
    ("HAKK", "Direxion", "b_sector", "CYBER", 2, "Direxion Daily Cyber Security & IT Bull 2X", "2017-09", WIKI_DXN,
     "month only"),
    ("HAKD", "Direxion", "b_sector", "CYBER", -2, "Direxion Daily Cyber Security & IT Bear 2X", "2017-04", WIKI_DXN,
     "month only"),
    ("SICK", "Direxion", "b_sector", "HEALTH", -3, "Direxion Daily Healthcare Bear 3X", "2017-09", WIKI_DXN, "month only"),
    ("CLAW", "Direxion", "b_sector", "HOME", -3, "Direxion Daily Homebuilders & Supplies Bear 3X", "2017-09", WIKI_DXN,
     "month only"),
    ("PILS", "Direxion", "b_sector", "PHARMA", -2, "Direxion Daily Pharmaceutical & Medical Bear 2X", "2017-04",
     WIKI_DXN, "month only; the bull 2X fund (PILL) closed the same month and the ticker PILL was reused for the 3X fund"),
    ("RETS", "Direxion", "b_sector", "RETAIL", -3, "Direxion Daily Retail Bear 3X", "2012-09", WIKI_DXN, "month only"),
    ("SHNY", "Direxion", "b_sector", "SILMIN", 2, "Direxion Daily Silver Miners Index Bull 2X", "2018-09", WIKI_DXN,
     "month only; ticker SHNY later reused by a MicroSectors gold ETN"),
    ("DULL", "Direxion", "b_sector", "SILMIN", -2, "Direxion Daily Silver Miners Index Bear 2X", "2017-09", WIKI_DXN,
     "month only; ticker DULL later reused by the MicroSectors Gold -3X ETN"),
    ("BARS", "Direxion", "d_gold", "GOLD", -3, "Direxion Daily Gold Bear 3X", "2014-12", WIKI_DXN, "month only"),
    ("SYTL", "Direxion", "d_treasury", "TSY710", 2, "Direxion Daily 7-10 Year Treasury Bull 2X", "2015-10", WIKI_DXN,
     "month only"),
]
# Closures announced, fund still trading on the read date
CLOSING_ABD = {
    "SDD": ("2027-01-05", PS_PRESS + "proshares-announces-changes-to-etf-lineup-2026-dec",
            "liquidation announced 2026-12-09; trading halted before the open 2027-01-06"),
    "SKYU": ("2027-01-05", PS_PRESS + "proshares-announces-changes-to-etf-lineup-2026-dec",
             "liquidation announced 2026-12-09; trading halted before the open 2027-01-06"),
}
# ProShares moved 23 sector ETFs from Dow Jones U.S. indices to S&P Select indices after the close of 2023-03-17
PS_SECTOR_SWITCH = ("2023-03-17", PS_PRESS + "proshares-and-profunds-announce-benchmark-changes-for-53-geared-sector-funds")
PS_SECTOR_SWITCHED = ("UYM", "SMN", "UGE", "SZK", "UCC", "SCC", "UYG", "SKF", "RXL", "RXD", "UXI", "SIJ", "DIG", "DUG",
                      "URE", "SRS", "LTL", "ROM", "REW", "UPW", "SDP")
# Every benchmark change found (review 2026-12-18): ticker -> (last session on the old index (approx.: the issuer
# says "on or about"), the old index, source). Cost fits use the sessions after the change only; universe(asof)
# shows the old index before it. Direxion: SEC 497 supplements of Direxion Shares ETF Trust (CIK 1424958), read
# 2026-12-18 on www.sec.gov: TECL/TECS moved from the Russell 1000 Technology Index to the Technology Select Sector
# Index on or about 2012-06-29 (accession 0000894189-12-002411, filed 2012-04-30); DRN/DRV moved from the MSCI US
# IMI Real Estate 25/50 Index (the MSCI US REIT Index at launch, 2009 filings) to the Real Estate Select Sector
# Index on or about 2022-02-28 (accession 0001193125-21-370635, filed 2021-12-30). Tracking RMS against XLK:
# TECL 0.73% a day before the change vs 0.21% after; DRN/DRV against XLRE after the change 0.20-0.24%.
_SEC_DXN = "https://www.sec.gov/Archives/edgar/data/1424958/"
BENCH_SWITCH: dict[str, tuple] = {
    **{t: (PS_SECTOR_SWITCH[0], "a Dow Jones U.S. sector index", PS_SECTOR_SWITCH[1]) for t in PS_SECTOR_SWITCHED},
    "TECL": ("2012-06-28", "Russell 1000 Technology Index", _SEC_DXN + "000089418912002411/drxnshrs-etftrst_497e.htm"),
    "TECS": ("2012-06-28", "Russell 1000 Technology Index", _SEC_DXN + "000089418912002411/drxnshrs-etftrst_497e.htm"),
    "DRN": ("2022-02-25", "MSCI US IMI Real Estate 25/50 Index (MSCI US REIT Index at launch)",
            _SEC_DXN + "000119312521370635/d279410d497.htm"),
    "DRV": ("2022-02-25", "MSCI US IMI Real Estate 25/50 Index (MSCI US REIT Index at launch)",
            _SEC_DXN + "000119312521370635/d279410d497.htm"),
}

# a few later facts found on the issuer / ETF-database pages (2026-12-18)
UNDERLYINGS["TRANS"] = dict(name="S&P Transportation Select Industry FMC Capped Index (TPOR today); IYT as proxy",
                            price=None, tr="IYT", etf="IYT")
UNDERLYINGS["SOX"].update(tr_from="2021-10-01", fill_from="2011-01-03",
                          note="SOXL/SOXS followed ^SOX (PHLX) through 2021-08 and SOXX's index from 2021-10 (monthly "
                               "tracking RMS, letf_tracking); SOXX tracked another semiconductor index until 2010")
UNDERLYINGS["DJSEMI"].update(tr_from="2021-10-01", fill_from="2011-01-03")
# price index + the 1x ETF's trailing distribution yield: tracks the funds' NAVs 3-8x closer than the ETF's adj_close
# (whose closing price is noisy against the index close): research/fy/results/letf_tracking_nav.csv
for _k in ("NDX", "DJI", "MID"):
    UNDERLYINGS[_k]["tr_mode"] = "price+yield"
UNDERLYINGS["TRANS"]["pre"] = "^DJT"                         # Dow Jones Transportation Average before IYT (2004)
UNDERLYINGS["GDM"].update(pre="^XAU", proxy_quality="stand-in before GDX (2006): ^XAU, PHLX Gold/Silver Sector")
UNDERLYINGS["ENERGYMS"] = dict(name="Solactive MicroSectors Energy Index (XLE used as a stand-in)", price=None,
                               tr="XLE", etf="XLE", proxy_quality="stand-in")
FUND_MAP["WTIU"] = ("MicroSectors (BMO)", "b_sector", "ENERGYMS", 3)
FUND_MAP["WTID"] = ("MicroSectors (BMO)", "b_sector", "ENERGYMS", -3)

# T-REX and ProShares name some underlyings by company name
NAME_TICKER = {"NVIDIA": "NVDA", "TESLA": "TSLA", "APPLE": "AAPL", "ALPHABET": "GOOGL", "MICROSOFT": "MSFT",
               "AMAZON": "AMZN", "META": "META", "BROADCOM": "AVGO", "PALANTIR": "PLTR", "NETFLIX": "NFLX"}
_SS_PATTERNS = (
    (r"Direxion Dail?l?y (\w+) (Bull|Bear) (\d(?:\.\d+)?)X", lambda m: (m.group(1), (1 if m.group(2) == "Bull" else -1)
                                                                     * float(m.group(3)))),
    (r"GraniteShares (\d(?:\.\d+)?)x (Long|Short) (\w+) Daily", lambda m: (m.group(3), (1 if m.group(2) == "Long" else -1)
                                                                           * float(m.group(1)))),
    (r"Tradr (\d(?:\.\d+)?)X (Long|Short) (\w+) Daily", lambda m: (m.group(3), (1 if m.group(2) == "Long" else -1)
                                                                   * float(m.group(1)))),
    (r"Defiance Daily Target (\d(?:\.\d+)?)[xX] (Long|Short) (\w+) ETF",
     lambda m: (m.group(3), (1 if m.group(2) == "Long" else -1) * float(m.group(1)))),
    (r"T-R[Ee][Xx] (\d(?:\.\d+)?)X (Long|Inverse) (.+?) Daily Target",
     lambda m: (NAME_TICKER.get(m.group(3).upper(), m.group(3)), (1 if m.group(2) == "Long" else -1) * float(m.group(1)))),
    (r"ProShares Ultra(Short)? (NVDA|PLTR|TSLA|COIN|CRCL)\b", lambda m: (m.group(2), -2.0 if m.group(1) else 2.0)),
    (r"Leverage Shares (\d(?:\.\d+)?)[xX] (Long|Short) (\w+) Daily",
     lambda m: (m.group(3), (1 if m.group(2) == "Long" else -1) * float(m.group(1)))),
)


def parse_single_stock_name(name: str):
    """(underlying ticker, signed leverage) from a single-stock fund name, or None."""
    for pat, f in _SS_PATTERNS:
        m = re.search(pat, str(name))
        if m:
            return f(m)
    return None


# ----------------------------------------------------------------------------- rates and volatility indices

RATES_PARQUET = RAW / "rates.parquet"
VIX_PARQUET = RAW / "vix.parquet"


def _fred_csv(path: Path, col: str) -> pd.Series:
    df = pd.read_csv(path)
    s = pd.to_numeric(df[col], errors="coerce")
    s.index = pd.to_datetime(df["observation_date"])
    return s.dropna()


def build_rates() -> pd.DataFrame:
    """rf per session: FRED DTB3 (percent, discount basis) / 100 from data/raw/edge/fred/DTB3.csv, then Yahoo ^IRX / 100
    for dates after the last FRED value. Writes data/raw/letf/rates.parquet (date, rf, source)."""
    dtb3 = _fred_csv(FRED_DIR / "DTB3.csv", "DTB3") / 100.0
    out = pd.DataFrame({"date": dtb3.index, "rf": dtb3.to_numpy(), "source": "FRED:DTB3"})
    irx_p = bar_path("^IRX")
    if irx_p.exists():
        irx = pd.read_parquet(irx_p)
        irx = irx[irx["date"] > dtb3.index.max()].dropna(subset=["close"])
        out = pd.concat([out, pd.DataFrame({"date": irx["date"], "rf": irx["close"] / 100.0, "source": "yahoo:^IRX"})])
    out = out.sort_values("date").reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    _atomic_parquet(RATES_PARQUET, out)
    return out


def build_vix() -> pd.DataFrame:
    """Daily closes of ^VIX, ^VIX3M and ^VXN from Yahoo, with FRED VIXCLS / VXVCLS / VXNCLS filling dates Yahoo lacks.
    Writes data/raw/letf/vix.parquet (date, vix, vix3m, vxn, and a source column per series)."""
    cols = {}
    for name, ysym, fred in (("vix", "^VIX", "VIXCLS"), ("vix3m", "^VIX3M", "VXVCLS"), ("vxn", "^VXN", "VXNCLS")):
        y = pd.Series(dtype=float)
        if bar_path(ysym).exists():
            b = pd.read_parquet(bar_path(ysym)).dropna(subset=["close"])
            y = pd.Series(b["close"].to_numpy(), index=pd.DatetimeIndex(b["date"]))
        f = _fred_csv(FRED_DIR / f"{fred}.csv", fred) if (FRED_DIR / f"{fred}.csv").exists() else pd.Series(dtype=float)
        both = pd.concat([y.rename("y"), f.rename("f")], axis=1)
        cols[name] = both["y"].combine_first(both["f"])
        cols[name + "_src"] = np.where(both["y"].notna(), f"yahoo:{ysym}", np.where(both["f"].notna(), f"FRED:{fred}", ""))
        cols[name + "_src"] = pd.Series(cols[name + "_src"], index=both.index)
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    _atomic_parquet(VIX_PARQUET, df)
    return df


def rf_on(dates, rates: pd.DataFrame | None = None) -> np.ndarray:
    """rf in force on each date (last published value on or before it)."""
    rates = rates if rates is not None else pd.read_parquet(RATES_PARQUET)
    s = pd.Series(rates["rf"].to_numpy(), index=pd.DatetimeIndex(rates["date"])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(pd.DatetimeIndex(dates), method="ffill").to_numpy(dtype=float)


# ----------------------------------------------------------------------------- synthetic daily-reset fund

# Accrual timing. 'fwd' books the interest and fees for the calendar days from session t to the next session in the
# NAV of t (so Friday carries the weekend), the fund-accounting convention; 'bwd' charges the days since the previous
# session on t. Tracking of 18 S&P 500 / Nasdaq-100 / Dow / Russell 2000 funds favours 'fwd' (lower squared error on
# 15 of 18; a free rate coefficient near L - 1, see LETF_DATA.md). Both are ACT/360.
ACCRUAL_TIMING = "fwd"
_MASTER: dict = {}


def master_sessions() -> pd.DatetimeIndex:
    """NYSE sessions = the dates of Yahoo ^GSPC (identical to SPY's since 1993-01-29; no weekend rows)."""
    if "m" not in _MASTER:
        p = bar_path("^GSPC")
        _MASTER["m"] = pd.DatetimeIndex(pd.read_parquet(p, columns=["date"])["date"]) if p.exists() \
            else pd.DatetimeIndex([])
    return _MASTER["m"]


def next_session(t) -> pd.Timestamp:
    """The session after t on the master calendar (next weekday when t is beyond it)."""
    m, t = master_sessions(), pd.Timestamp(t)
    i = m.searchsorted(t, side="right")
    return m[i] if i < len(m) else t + pd.offsets.BDay(1)


def accrual(dates, basis: float = DAY_BASIS, timing: str = ACCRUAL_TIMING, next_date=None) -> np.ndarray:
    """Accrual fraction d(t) per session (ACT/basis).

    timing 'fwd': calendar days from session t to the next session / basis (the last row uses next_date, default
    the next weekday); 'bwd': calendar days since the previous session / basis (d[0] = NaN)."""
    dd = pd.DatetimeIndex(dates)
    out = np.full(len(dd), np.nan)
    if len(dd) == 0:
        return out
    gaps = (dd[1:] - dd[:-1]).days.to_numpy(dtype=float) / basis
    if timing == "bwd":
        out[1:] = gaps
    elif timing == "fwd":
        out[:-1] = gaps
        nxt = pd.Timestamp(next_date) if next_date is not None else dd[-1] + pd.offsets.BDay(1)
        out[-1] = (nxt - dd[-1]).days / basis
    else:
        raise ValueError(f"timing must be 'fwd' or 'bwd', not {timing!r}")
    return out


def accrual_master(dates, timing: str = ACCRUAL_TIMING, basis: float = DAY_BASIS) -> np.ndarray:
    """accrual() measured on the master NYSE calendar, so a gap in a fund's own rows does not distort it."""
    dd = pd.DatetimeIndex(dates)
    m = master_sessions()
    if len(m) == 0:
        return accrual(dd, basis, timing)
    if timing == "fwd":
        i = m.searchsorted(dd, side="right")
        nxt = pd.DatetimeIndex([m[j] if j < len(m) else t + pd.offsets.BDay(1) for j, t in zip(i, dd)])
        return (nxt - dd).days.to_numpy(dtype=float) / basis
    i = m.searchsorted(dd, side="left") - 1
    prv = pd.DatetimeIndex([m[j] if j >= 0 else pd.NaT for j in i])
    out = (dd - prv).days.to_numpy(dtype=float) / basis
    out[i < 0] = np.nan
    return out


def rate_for_accrual(rf, timing: str = ACCRUAL_TIMING) -> np.ndarray:
    """The rate that accrues with d(t): rf(t) for 'fwd' (booked at t for the days ahead), rf(t-1) for 'bwd'."""
    rf = np.asarray(rf, dtype=float)
    if timing == "fwd":
        return rf.copy()
    out = np.full(len(rf), np.nan)
    out[1:] = rf[:-1]
    return out


def synth_close_returns(r_u, rf_acc, d, L: float, cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Daily synthetic fund return and the 'wiped' flag (the zero floor itself is applied by synth_path).

    r(t) = L r_u(t) - ((L - 1) rf_acc(t) + c) d(t); wiped(t) when 1 + L r_u(t) <= 0 or 1 + r(t) <= 0."""
    r_u, rf_acc, d = (np.asarray(x, dtype=float) for x in (r_u, rf_acc, d))
    k = ((L - 1.0) * rf_acc + cost) * d
    ret = L * r_u - k
    wiped = ((1.0 + L * r_u) <= 0) | ((1.0 + ret) <= 0)
    return ret, wiped


def ratios_from_levels(close_u, open_u=None, high_u=None, low_u=None):
    """(r_u, xo, xh, xl) from underlying price levels: r_u = C/C_prev - 1, x = P/C_prev - 1 (NaN where missing)."""
    c = np.asarray(close_u, dtype=float)
    pc = np.r_[np.nan, c[:-1]]
    r_u = c / pc - 1.0

    def x(a):
        return np.full(len(c), np.nan) if a is None else np.asarray(a, dtype=float) / pc - 1.0
    return r_u, x(open_u), x(high_u), x(low_u)


def synth_path(dates, r_u, L: float, cost: float, rf, xo=None, xh=None, xl=None, base: float = 100.0,
               basis: float = DAY_BASIS, timing: str = ACCRUAL_TIMING, next_date=None, d=None) -> pd.DataFrame:
    """Synthetic daily-reset fund on the given sessions, starting at `base` on the first date.

    r_u: the underlying's close-to-close return per session (row 0 ignored). rf: T-bill rate per session (decimal
    per year). xo/xh/xl: the underlying's open/high/low relative to its previous close, minus 1 (NaN = unknown).
    Carry k(t) = ((L - 1) rf_acc(t) + c) d(t) with rf_acc and d from rate_for_accrual / accrual (timing); `d` may be
    given directly (e.g. the stored accrual of a slice, whose last row needs the next session).
    Fund: close(t) = close(t-1) (1 + L r_u(t) - k(t)); open/high/low(t) = close(t-1) (1 + L x(t) - k(t)) floored at 0,
    with the underlying's low giving the fund's high when L < 0; high/low widened to bracket open and close.
    Zero floor: from the first day with 1 + L r_u <= 0 (or 1 + r <= 0) the fund is worth 0 for good.
    A missing r_u (NaN) carries the level unchanged. Returns date, open, high, low, close, ret, r_u, rf, d, k,
    wiped, breach_intraday (the adverse intraday extreme crossed -1/L while the close did not)."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    r_u = np.asarray(r_u, dtype=float).copy()
    if n:
        r_u[0] = np.nan
    rf = np.asarray(rf, dtype=float)
    d = accrual(dates, basis, timing, next_date) if d is None else np.asarray(d, dtype=float)
    rf_acc = rate_for_accrual(rf, timing)
    ret, wiped = synth_close_returns(r_u, rf_acc, d, L, cost)
    k = ((L - 1.0) * rf_acc + cost) * d
    nan = np.full(n, np.nan)
    xo = nan if xo is None else np.asarray(xo, dtype=float)
    xh = nan if xh is None else np.asarray(xh, dtype=float)
    xl = nan if xl is None else np.asarray(xl, dtype=float)
    if L < 0:                                   # an inverse fund's high comes from the underlying's low
        xh, xl = xl, xh
    close = np.full(n, np.nan)
    o, h, lo = (np.full(n, np.nan) for _ in range(3))
    breach = np.zeros(n, dtype=bool)
    dead = np.zeros(n, dtype=bool)
    if n:
        close[0] = base
    alive = True
    for t in range(1, n):
        if not alive:
            close[t] = o[t] = h[t] = lo[t] = 0.0
            dead[t] = True
            continue
        if not np.isfinite(ret[t]):                         # a missing underlying return: carry the level
            close[t] = close[t - 1]
            continue
        pc = close[t - 1]
        if wiped[t]:
            alive = False
            close[t] = 0.0
            dead[t] = True
            o[t] = pc * max(0.0, 1.0 + L * xo[t] - k[t]) if np.isfinite(xo[t]) else np.nan
            h[t] = pc * max(0.0, 1.0 + L * xh[t] - k[t]) if np.isfinite(xh[t]) else np.nan
            lo[t] = 0.0
            continue
        close[t] = pc * (1.0 + ret[t])
        for arr, x in ((o, xo), (h, xh), (lo, xl)):
            arr[t] = pc * max(0.0, 1.0 + L * x[t] - k[t]) if np.isfinite(x[t]) else np.nan
        if np.isfinite(xl[t]) and 1.0 + L * xl[t] <= 0:     # adverse intraday extreme crossed -1/L
            breach[t] = True
        if np.isfinite(h[t]):
            h[t] = max(h[t], close[t], o[t] if np.isfinite(o[t]) else -np.inf)
        if np.isfinite(lo[t]):
            lo[t] = min(lo[t], close[t], o[t] if np.isfinite(o[t]) else np.inf)
    out_ret = ret.copy()
    if dead.any():
        t_wipe = int(np.argmax(dead))
        out_ret[t_wipe] = -1.0                               # the day of the wipe loses everything
        out_ret[t_wipe + 1:] = np.nan                        # nothing left to return afterwards
    return pd.DataFrame({"date": dates.astype("datetime64[ns]"), "open": o, "high": h, "low": lo, "close": close,
                         "ret": out_ret, "r_u": r_u, "rf": rf, "d": d, "k": k, "wiped": dead,
                         "breach_intraday": breach})


# ----------------------------------------------------------------------------- underlying series for synthetics

SS_TABLE = WEB / "ant" / "letf_pairs_20261214.csv"           # single-stock fund table (ANT study, 2026-12-14)
DEV_END = pd.Timestamp("2018-12-31")
HO_END = pd.Timestamp("2026-11-27")      # = guard.HO_END: sessions after it are LIVE, never used to fit (review 12-18)

# Intraday dislocations of the 1x proxies (review 2026-12-18). On 2010-05-06 (flash crash), 2015-08-24 (open) and a
# few bad prints (SPHB 2011-10-24 high +58%), ETF highs/lows sit far outside what the index (and the funds) did:
# SOXX low -52% vs ^SOX -10% made the synthetic SOX_L+3 low -100% (an intraday "ruin" flag) while SOXL itself fell
# 38%. clean_intraday() therefore (1) takes the price index's own high/low when an ETF's is beyond it by more than
# INDEX_TOL (where the key has a price index with a usable bar that day), and (2) elsewhere treats a high/low beyond
# the open-close range by more than SPIKE_ETF (SPIKE_STOCK for a stock) of the previous close as a dislocation:
# an ETF's is replaced by its own open-close range widened by the S&P 500's (^GSPC) excursion that day, a stock's
# is set to NaN (unknown). Opens are kept (the funds' own opens were dislocated too).
# Thresholds checked against the actual funds' highs/lows (tracking errors only, 2006-2026 bars): SPIKE_ETF 0.10
# also removed real sector reversals the funds confirmed (REIT 2008-11-21 and 2008-12-16; energy, gold miners and
# biotech in 2020-03/04; retail 2021-01-28), so it is 0.15. INDEX_TOL 0.02 helps on balance in every divergence
# band; its misses are opening gaps where the index's own high/low lag (2008-10-24, 2020-03-18/19, 2020-11-09).
# The funds' OWN market prices also dislocated on 2015-08-24 (several fell further than L x their 1x ETF's low):
# the cleaned synthetic is the index path, not a fund's worst print; stop-fill stress must be added separately.
INDEX_TOL = 0.02
SPIKE_ETF = 0.15
SPIKE_STOCK = 0.40
MARKET_SYM = "^GSPC"


# Documented repairs of Yahoo bars, found by split_qa (letf_bar_issues.csv) and applied by _bars_raw / load_bars
# unless repair=False: ticker -> [(date, kind, factor, note)]. 'level_shift': prices before `date` are multiplied by
# `factor` (a standard split ratio; volume divided by it) so the series has no jump the underlying does not explain;
# 'bad_print': the day's prices are set to NaN (a one-day level the next day undoes, with a quiet underlying);
# 'missed_distribution': adj_close before `date` is multiplied by `factor` and the implied cash amount is put in the
# dividend column (a level drop on a date with no index move and no dividend in Yahoo's actions).
_MD = ("level drop with no index move and no dividend in Yahoo's actions: most likely a year-end distribution missing from Yahoo; adj_close before the date scaled and the implied dividend recorded")
BAR_REPAIRS: dict[str, list[tuple]] = {
    "DFEN": [("2024-06-03", "bad_print", 1.0, "close 64% below the days around it, undone the next day, while the "
                                          "index moved under 1.3% on both days")],
    "SMUP": [("2026-01-26", "level_shift", 0.1, "Yahoo records a 1:10 split (0.1) but its closes fall 91% that day; "
                                            "scaling the earlier prices by 0.1 leaves the move 2 x SMR explains")],
    "SSG": [("2008-12-23", "missed_distribution", 0.6554, _MD)],
    "SDP": [("2008-12-23", "missed_distribution", 0.6219, _MD)],
    "SIJ": [("2008-12-23", "missed_distribution", 0.5634, _MD)],
    "SMN": [("2008-12-23", "missed_distribution", 0.6154, _MD)],
    "FBL": [("2023-12-27", "missed_distribution", 0.6574, _MD)],
}


def apply_repairs(sym: str, b: pd.DataFrame) -> pd.DataFrame:
    for date, kind, factor, _note in BAR_REPAIRS.get(sym, []):
        d = pd.Timestamp(date)
        px = ["open", "high", "low", "close", "adj_close"]
        if kind == "bad_print":
            b.loc[b["date"] == d, px + ["volume"]] = np.nan
        elif kind == "missed_distribution":
            pre = b["date"] < d
            i = np.flatnonzero((b["date"] == d).to_numpy())
            if len(i) and i[0] > 0:
                b.loc[pre, "adj_close"] = b.loc[pre, "adj_close"] * factor
                b.loc[b.index[i[0]], "dividend"] = float(b["close"].iloc[i[0] - 1]) * (1.0 - factor)
        elif kind == "level_shift":
            pre = b["date"] < d
            b.loc[pre, px] = b.loc[pre, px] * factor
            b.loc[pre, "dividend"] = b.loc[pre, "dividend"] * factor
            b.loc[pre, "volume"] = b.loc[pre, "volume"] / factor
            b.loc[b["date"] == d, "split"] = 1.0 / factor
    return b


def _bars_raw(sym: str, repair: bool = True) -> pd.DataFrame | None:
    """Bar file for tracking/QA code in this module, with BAR_REPAIRS applied unless repair=False (no window check:
    tracking statistics only). Rows without a positive close are dropped."""
    p = bar_path(sym)
    if not p.exists():
        return None
    b = pd.read_parquet(p)
    if repair and sym in BAR_REPAIRS:
        b = apply_repairs(sym, b.copy())
    b = b.dropna(subset=["close"])
    b = b[b["close"] > 0].sort_values("date").reset_index(drop=True)
    return b


def intraday_ratios(b: pd.DataFrame, adjusted: bool, is_index: bool) -> pd.DataFrame:
    """open/high/low relative to the previous close (x = P / C_prev - 1), NaN where the bar has no usable intraday
    data: open equal to the previous close to 1e-9 (index 'opens' that are the prior close), high == low on an
    index, non-positive values, or a high/low that does not bracket open and close."""
    f = (b["adj_close"] / b["close"]).to_numpy(dtype=float) if adjusted else np.ones(len(b))
    f = np.where(np.isfinite(f) & (f > 0), f, np.nan)
    c = b["close"].to_numpy(dtype=float) * f
    o, h, lo = (b[k].to_numpy(dtype=float) * f for k in ("open", "high", "low"))
    pc = np.r_[np.nan, c[:-1]]
    ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(lo) & (o > 0) & (h > 0) & (lo > 0)
    ok &= (h >= np.fmax(o, c) * (1 - 1e-6)) & (lo <= np.fmin(o, c) * (1 + 1e-6))
    open_ok = ok & ~(np.abs(o / pc - 1) < 1e-9)
    if is_index:
        ok &= ~(np.abs(h - lo) < 1e-12)
        open_ok &= ok
    return pd.DataFrame({"date": b["date"].to_numpy(), "xo": np.where(open_ok, o / pc - 1, np.nan),
                         "xh": np.where(ok, h / pc - 1, np.nan), "xl": np.where(ok, lo / pc - 1, np.nan),
                         "xc": np.where(np.isfinite(c) & (c > 0), c / pc - 1, np.nan)})


def clean_intraday(xe: pd.DataFrame, xi: pd.DataFrame | None = None, xm: pd.DataFrame | None = None,
                   spike: float = SPIKE_ETF, tol: float = INDEX_TOL) -> tuple[pd.DataFrame, dict]:
    """Remove intraday dislocations from a proxy's high/low ratios (see SPIKE_ETF). All frames are intraday_ratios
    output indexed by the same dates: xe the 1x ETF or stock, xi the key's own price index (None: none), xm the
    market (^GSPC) for the stand-in excursion (None: a dislocated value becomes NaN). Uses only same-day bars.
    Returns (xe with cleaned xh/xl, counts: from_index_high/low, stand_in_high/low, nan_high/low)."""
    out = xe.copy()
    xh, xl = out["xh"].to_numpy(dtype=float).copy(), out["xl"].to_numpy(dtype=float).copy()
    lo_br = np.fmin(out["xo"].to_numpy(dtype=float), out["xc"].to_numpy(dtype=float))
    hi_br = np.fmax(out["xo"].to_numpy(dtype=float), out["xc"].to_numpy(dtype=float))
    n = len(out)
    have_i = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    idx_l = idx_h = np.zeros(n, dtype=bool)
    if xi is not None:
        il, ih = xi["xl"].to_numpy(dtype=float), xi["xh"].to_numpy(dtype=float)
        have_i = np.isfinite(il), np.isfinite(ih)
        idx_l = have_i[0] & np.isfinite(xl) & (xl < il - tol)
        idx_h = have_i[1] & np.isfinite(xh) & (xh > ih + tol)
        xl[idx_l], xh[idx_h] = il[idx_l], ih[idx_h]
    sp_l = ~have_i[0] & np.isfinite(xl) & np.isfinite(lo_br) & (lo_br - xl > spike)
    sp_h = ~have_i[1] & np.isfinite(xh) & np.isfinite(hi_br) & (xh - hi_br > spike)
    sub_l = sub_h = np.zeros(n, dtype=bool)
    if xm is not None:
        m_lo = np.fmin(xm["xo"].to_numpy(dtype=float), xm["xc"].to_numpy(dtype=float)) - xm["xl"].to_numpy(dtype=float)
        m_hi = xm["xh"].to_numpy(dtype=float) - np.fmax(xm["xo"].to_numpy(dtype=float), xm["xc"].to_numpy(dtype=float))
        sub_l, sub_h = sp_l & np.isfinite(m_lo), sp_h & np.isfinite(m_hi)
        xl[sub_l] = lo_br[sub_l] - np.maximum(m_lo[sub_l], 0.0)
        xh[sub_h] = hi_br[sub_h] + np.maximum(m_hi[sub_h], 0.0)
    xl[sp_l & ~sub_l] = np.nan
    xh[sp_h & ~sub_h] = np.nan
    out["xh"], out["xl"] = xh, xl
    return out, {"from_index_high": int(idx_h.sum()), "from_index_low": int(idx_l.sum()),
                 "stand_in_high": int(sub_h.sum()), "stand_in_low": int(sub_l.sum()),
                 "nan_high": int((sp_h & ~sub_h).sum()), "nan_low": int((sp_l & ~sub_l).sum()),
                 "dates": sorted({str(pd.Timestamp(t).date()) for t in out.index[idx_l | idx_h | sp_l | sp_h]})}


SPLICE_SESSIONS = 756                                         # overlap sessions used to measure the dividend fill


def _ret(b: pd.DataFrame, col: str) -> pd.DataFrame:
    return pd.DataFrame({"date": b["date"].to_numpy(), "r": b[col].pct_change(fill_method=None).to_numpy()})


def _repair_tr_index(bt: pd.DataFrame, tcol: str, bp: pd.DataFrame | None, tsym: str, psym: str):
    """TR-index returns on the union of its own and its price index's dates (from the TR start). A day whose TR
    return differs from the price return by more than 1% (a bad print: e.g. ^RUTTR -26% / +35% on 2015-10-20/21),
    or is missing, takes the price return plus the local dividend fill: the mean TR - price difference over the
    TRAILING 253 sessions before the day (causal; the review of 2026-12-18 replaced a centred window and a
    whole-sample fallback that used later data), the expanding mean before 20 such sessions exist, else 0."""
    lv = pd.Series(bt[tcol].to_numpy(dtype=float), index=pd.DatetimeIndex(bt["date"]))
    if bp is None:
        r = lv.pct_change(fill_method=None)
        return pd.DataFrame({"date": r.index, "r": r.to_numpy(), "src": f"{tsym}:{tcol}"}), 0
    pl = pd.Series(bp["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(bp["date"]))
    cal = lv.index.union(pl.index[pl.index >= lv.index[0]])
    rt = lv.reindex(cal).pct_change(fill_method=None)
    rp = pl.pct_change(fill_method=None).reindex(cal)
    diff = rt - rp
    bad = ((diff.abs() > 0.01) | (rt.isna() & rp.notna())).to_numpy(copy=True)
    bad[0] = False
    good = diff.where(~bad)
    prior = good.shift(1)                                     # only sessions before the day
    local = prior.rolling(253, min_periods=20).mean().fillna(prior.expanding(min_periods=1).mean()).fillna(0.0)
    out = rt.to_numpy(copy=True)
    out[bad] = (rp + local).to_numpy()[bad]
    src = np.where(bad, f"{psym}:close+fill(repair)", f"{tsym}:{tcol}")
    return pd.DataFrame({"date": cal, "r": out, "src": src}), int(bad.sum())


def _dividend_fill(spec: dict, bt: pd.DataFrame, r_tr: pd.DataFrame, bp: pd.DataFrame) -> tuple[float | None, str]:
    """Daily dividend fill added to the price-index return before the TR proxy starts, measured on DEV dates from
    spec['fill_from'] (default: the proxy's first date) over at most 756 sessions:
    a TR index: the mean daily (TR - price) return difference (days differing by over 2% left out);
    an ETF: its distributions / previous close, summed and divided by the number of sessions (free of the closing-
    time noise between an ETF and its index, which would swamp a 3-year mean)."""
    start = pd.Timestamp(spec.get("fill_from") or bt["date"].iloc[0])
    if str(spec["tr"]).startswith("^"):
        rp = _ret(bp, "close").rename(columns={"r": "r_p"})
        both = r_tr.rename(columns={"r": "r_t"}).merge(rp, on="date").dropna(subset=["r_t", "r_p"])
        both = both[(both["date"] >= start) & (both["date"] <= DEV_END) & ((both["r_t"] - both["r_p"]).abs() < 0.02)]
        both = both.iloc[:SPLICE_SESSIONS]
        if len(both) < 250:
            return None, ""
        return float((both["r_t"] - both["r_p"]).mean()), \
            f"mean daily {spec['tr']} - {spec.get('price') or spec.get('pre')} difference over {len(both)} sessions " \
            f"from {both['date'].iloc[0]:%Y-%m-%d}"
    yld = (bt["dividend"] / bt["close"].shift(1))
    keep = (bt["date"] >= start) & (bt["date"] <= DEV_END)
    yld = yld[keep].iloc[:SPLICE_SESSIONS]
    if len(yld) < 250:
        return None, ""
    first = bt.loc[keep, "date"].iloc[0]
    return float(yld.fillna(0).sum() / len(yld)), \
        f"{spec['tr']} distributions / previous close over {len(yld)} sessions from {first:%Y-%m-%d}"


YIELD_WINDOW = 252


def _price_plus_yield(spec: dict, bt: pd.DataFrame, bp: pd.DataFrame) -> tuple[pd.DataFrame, str, float | None, str]:
    """TR return = the price index's return + the 1x ETF's distribution yield (distributions / previous close)
    averaged over the trailing YIELD_WINDOW sessions (causal; from the ETF's 120th session), on every session; before
    that the constant fill of _dividend_fill. Free of the ETF's closing-price noise against the index close."""
    psym, tsym = spec.get("price"), spec.get("tr")
    rp = _ret(bp, "close")
    dy = pd.Series((bt["dividend"] / bt["close"].shift(1)).fillna(0.0).to_numpy(), index=pd.DatetimeIndex(bt["date"]))
    trail = dy.rolling(YIELD_WINDOW, min_periods=120).mean().dropna()
    idx = pd.DatetimeIndex(rp["date"])
    y = trail.reindex(idx, method="ffill").to_numpy(copy=True) if len(trail) else np.full(len(idx), np.nan)
    if len(trail):
        y[idx < trail.index[0]] = np.nan
    fill, note = _dividend_fill(spec, bt, _ret(bt, "adj_close"), bp)
    use_fill = ~np.isfinite(y)
    r = rp.copy()
    r["r"] = r["r"].to_numpy() + np.where(use_fill, 0.0 if fill is None else fill, y)
    r["src"] = np.where(use_fill, f"{psym}:close+fill", f"{psym}:close+{tsym} yield")
    first = f"{trail.index[0]:%Y-%m-%d}" if len(trail) else "never"
    src = (f"{psym}:close + trailing {YIELD_WINDOW}-session {tsym} distribution yield from {first}; before: constant "
           f"fill {0.0 if fill is None else fill * 252:.4f}/yr ({note or 'not measurable: 0'})")
    return r, src, fill, note


def underlying_frame(key: str, basis: str | None = None, ohlc: str = "auto") -> tuple[pd.DataFrame, dict]:
    """Daily underlying series for an UNDERLYINGS key or a stock ticker.

    basis 'price': the price index close (no index: the 1x ETF's close, which drops on ex-dividend dates; a stock:
          its close). 'tr' (default): total return -- the TR proxy (a TR index, else the 1x ETF's or the stock's
          adj_close) from max(its first return, spec['tr_from']) and, before that, the price index (or the
          pre-history index spec['pre']) return plus a constant daily dividend fill (see _dividend_fill).
          'tr_only': the TR proxy alone, no splice. A TR index is repaired on bad or missing days (_repair_tr_index).
    ohlc 'auto': intraday ratios of the 1x ETF (dividend-adjusted unless basis is 'price') where it trades, else
          the index's own bars masked as in intraday_ratios; 'index' or 'etf' restrict the source.
    Returns (frame: date, r_u, xo, xh, xl, src; info dict)."""
    basis = basis or "tr"
    if basis not in ("price", "tr", "tr_only"):
        raise ValueError(f"basis must be 'price', 'tr' or 'tr_only', not {basis!r}")
    spec = UNDERLYINGS.get(key)
    if spec is None:                                          # a stock (or any ticker with bars)
        b = _bars_raw(key)
        if b is None:
            raise FileNotFoundError(f"no bars for {key}")
        col = "close" if basis == "price" else "adj_close"
        x = intraday_ratios(b, adjusted=(basis != "price"), is_index=False).set_index("date")
        x, n_x = clean_intraday(x, None, None, spike=SPIKE_STOCK)
        fr = pd.DataFrame({"date": b["date"].to_numpy(), "r_u": b[col].pct_change(fill_method=None).to_numpy(),
                           "xo": x["xo"].to_numpy(), "xh": x["xh"].to_numpy(), "xl": x["xl"].to_numpy(),
                           "src": f"{key}:{col}"})
        return fr, {"key": key, "basis": basis, "close_src": f"{key}:{col}", "ohlc_src": key, "fill_annual": None,
                    "fill_note": "", "n_repaired": 0, "first": str(b["date"].iloc[0].date()), "intraday_fix": n_x}
    psym, tsym, esym = spec.get("price"), spec.get("tr"), spec.get("etf")
    presym = spec.get("pre") or psym
    tcol = "close" if str(tsym).startswith("^") else "adj_close"
    fill, fill_note, n_rep = None, "", 0
    if basis == "price":
        main = psym or esym
        b = _bars_raw(main)
        if b is None:
            raise FileNotFoundError(f"no bars for {main}")
        r = _ret(b, "close")
        r["src"] = f"{main}:close"
        close_src = f"{main}:close"
    else:
        bt = _bars_raw(tsym)
        if bt is None:
            raise FileNotFoundError(f"no bars for {tsym}")
        bpx = _bars_raw(psym) if (spec.get("tr_mode") == "price+yield" and basis == "tr" and psym) else None
        if bpx is not None:                                  # price index + the ETF's trailing distribution yield
            r, close_src, fill, fill_note = _price_plus_yield(spec, bt, bpx)
        elif str(tsym).startswith("^") and psym:             # a TR index: repair its bad or missing days
            r, n_rep = _repair_tr_index(bt, tcol, _bars_raw(psym), tsym, psym)
        else:
            r = _ret(bt, tcol)
            r["src"] = f"{tsym}:{tcol}"
        if bpx is None:
            close_src = f"{tsym}:{tcol}" + (f" ({n_rep} days repaired from {psym} + local dividend fill)"
                                            if n_rep else "")
            bp = _bars_raw(presym) if (presym and basis == "tr") else None
            cut = r["date"].iloc[1]                          # first date with a TR return
            if spec.get("tr_from"):
                cut = max(cut, pd.Timestamp(spec["tr_from"]))
            if bp is not None and bp["date"].iloc[0] < cut:
                fill, fill_note = _dividend_fill(spec, bt, r[["date", "r"]], bp)
                if fill is not None:
                    rp = _ret(bp, "close")
                    pre = rp[rp["date"] < cut].copy()
                    pre["r"] = pre["r"] + fill
                    pre["src"] = f"{presym}:close+fill"
                    r = pd.concat([pre, r[r["date"] >= cut]], ignore_index=True)
                    close_src += (f" from {cut:%Y-%m-%d}; before: {presym}:close + dividend fill "
                                  f"{fill * 252:.4f}/yr ({fill_note})")
    fr = r.rename(columns={"r": "r_u"})
    xs, used = [], []
    idx = pd.DatetimeIndex(fr["date"])
    x_idx = None                                              # the key's own price index (cross-check of ETF H/L)
    if ohlc in ("auto", "index") and presym:
        ib = _bars_raw(presym)
        if ib is not None:
            x_idx = intraday_ratios(ib, adjusted=False, is_index=True).set_index("date").reindex(idx)
    n_x = {}
    etf = _bars_raw(esym) if esym and ohlc in ("auto", "etf") else None
    if etf is not None:
        xe = intraday_ratios(etf, adjusted=(basis != "price"), is_index=False).set_index("date").reindex(idx)
        own = x_idx if (x_idx is not None and presym == psym) else None   # not a pre-history stand-in index
        mk = _bars_raw(MARKET_SYM)
        xm = intraday_ratios(mk, adjusted=False, is_index=True).set_index("date").reindex(idx) \
            if mk is not None else None
        xe, n_x = clean_intraday(xe, own, xm, spike=SPIKE_ETF)
        xs.append(xe)
        used.append(esym)
    if x_idx is not None:
        xs.append(x_idx)
        used.append(presym)
    x = pd.DataFrame(index=idx, columns=["xo", "xh", "xl"], dtype=float)
    for xi in xs:                                             # first source wins where it has a value
        x = x.combine_first(xi.reindex(x.index))[["xo", "xh", "xl"]]
    fr = fr.join(x, on="date")[["date", "r_u", "xo", "xh", "xl", "src"]]
    return fr, {"key": key, "basis": basis, "close_src": close_src, "ohlc_src": ",".join(used),
                "fill_annual": None if fill is None else fill * 252, "fill_note": fill_note, "n_repaired": n_rep,
                "first": str(fr["date"].iloc[0].date()), "intraday_fix": n_x}


def single_stock_table() -> pd.DataFrame:
    """The single-stock fund table (ANT study snapshot, 2026-12-14) restricted to the AI universe + SMH, |L| >= 2."""
    from fearsignal.universe import tickers
    U = set(tickers()) | {"SMH"}
    p = pd.read_csv(SS_TABLE)
    return p[p["underlying"].isin(U) & (p["leverage"].abs() >= 2)].reset_index(drop=True)


def leverage_on(ticker: str, dates, current: float, ss_row: pd.Series | None = None) -> np.ndarray:
    """Leverage in force on each date: LEV_HISTORY for index/sector funds; for single-stock funds prior_leverage
    before the first session at the new leverage (LEV_CHANGE_FOUND, else the table's leverage_change_date)."""
    dd = pd.DatetimeIndex(dates)
    lev = np.full(len(dd), float(current))
    for last_old, old, _src in LEV_HISTORY.get(ticker, []):
        lev[dd <= pd.Timestamp(last_old)] = float(old)
    if ss_row is not None and pd.notna(ss_row.get("prior_leverage")) and pd.notna(ss_row.get("leverage_change_date")):
        m = re.match(r"(\d{4}-\d{2}-\d{2})", str(ss_row["leverage_change_date"]))
        first_new = LEV_CHANGE_FOUND.get(ticker) or (m.group(1) if m else None)
        if first_new:
            lev[dd < pd.Timestamp(first_new)] = float(ss_row["prior_leverage"])
    return lev


# ----------------------------------------------------------------------------- tracking statistics (no performance)

TRACK_CSV = RESULTS / "letf_tracking.csv"
TRACK_ERRORS_CSV = RESULTS / "letf_tracking_errors.csv"
TRACK_JSON = RESULTS / "letf_tracking_summary.json"
BIG_ERR = 0.01                                               # |error| above this is listed and classified
FIT_TRIM = 0.05                                              # days with |error| above this are left out of fits


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """slope, intercept, R^2 of y on x with an intercept."""
    if len(y) < 3:
        return np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    ss = np.sum((y - y.mean()) ** 2)
    return float(beta[1]), float(beta[0]), float(1 - np.sum(res ** 2) / ss) if ss > 0 else np.nan


def fit_cost(resid0: np.ndarray, d: np.ndarray, min_n: int = 20) -> float:
    """Annual carry c from the least-squares daily intercept: with resid0 = r_actual - r_synth(c = 0) and the model
    resid0(t) = -c d(t) + e(t) fitted as a constant per day, c = -mean(resid0) / mean(d)."""
    m = np.isfinite(resid0) & np.isfinite(d)
    if m.sum() < min_n:
        return np.nan
    return float(-np.mean(resid0[m]) / np.mean(d[m]))


NW_LAGS = 5


def fit_cost_se(resid0: np.ndarray, d: np.ndarray, min_n: int = 20, lags: int = NW_LAGS) -> float:
    """Standard error of fit_cost: Newey-West (Bartlett, `lags` sessions) long-run SD of the daily residuals over
    sqrt(n), divided by mean(d). The kernel absorbs the next-day reversal of closing-price noise, which an iid
    formula would count as information-free noise of the mean."""
    resid0, d = np.asarray(resid0, float), np.asarray(d, float)
    m = np.isfinite(resid0) & np.isfinite(d)
    n = int(m.sum())
    if n < min_n:
        return np.nan
    x = resid0[m] - resid0[m].mean()
    lrv = float(x @ x) / n
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * float(x[k:] @ x[:-k]) / n
    return float(np.sqrt(max(lrv, 0.0) / n) / np.mean(d[m]))


def special_sessions(dates) -> dict:
    """Calendar labels for error classification: 'half_day' (the day after Thanksgiving, Dec 24 and Jul 3 when they
    are sessions: NYSE early closes in most years) and 'rebalance' (third Friday of Mar/Jun/Sep/Dec: index
    rebalancing and expiries; last Friday of June: the Russell reconstitution in most years)."""
    out = {}
    for d in pd.DatetimeIndex(dates):
        if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29:
            out[d] = "half_day"
        elif (d.month, d.day) in ((12, 24), (7, 3)):
            out[d] = "half_day"
        elif d.weekday() == 4 and d.month in (3, 6, 9, 12) and 15 <= d.day <= 21:
            out[d] = "rebalance"
        elif d.weekday() == 4 and d.month == 6 and d.day >= 24:
            out[d] = "rebalance"
    return out


def classify_error(i: int, err: np.ndarray, fund: pd.DataFrame, d: np.ndarray, lr: np.ndarray, lev: np.ndarray,
                   dates=None, special: dict | None = None) -> str:
    """Label of a large tracking-error day (row i of the aligned frame), first match wins:
    split (a split within one session), distribution (ex-date), first_days (first 5 rows), leverage_change,
    stale_close (the fund's bar is a single print, an unchanged close or zero volume while |L r_u| > 0.5%: a thin
    fund whose last trade is not the NAV), bad_print (|error| > 20% undone the next day), reverses_next_day (undone within 35% the next day: a stale or
    off-NAV closing price), rebalance_day / half_day_session (this or the previous session; see special_sessions),
    after_holiday_gap (4+ calendar days since the previous session), large_underlying_move (|L r_u| > 5%),
    unexplained. Reversal is measured on log errors: log(1 + e_t) + log(1 + e_t+1) near 0."""
    sp = fund["split"].to_numpy()
    dv = fund["dividend"].to_numpy()
    n = len(err)
    if any(sp[j] != 1.0 for j in range(max(0, i - 1), min(n, i + 2))):
        return "split"
    if dv[i] != 0:
        return "distribution"
    if i < 5:
        return "first_days"
    if lev[i] != lev[i - 1]:
        return "leverage_change"
    if {"high", "low", "close", "volume"} <= set(fund.columns):
        hi, lo, cl, vo = (fund[c].to_numpy(dtype=float) for c in ("high", "low", "close", "volume"))
        one_print = np.isfinite(hi[i]) and hi[i] == lo[i] == cl[i]
        unchanged = i > 0 and np.isfinite(cl[i]) and cl[i] == cl[i - 1]
        if (one_print or unchanged or (np.isfinite(vo[i]) and vo[i] == 0)) and abs(lr[i]) > 0.005:
            return "stale_close"
    rev = False
    if i + 1 < n and np.isfinite(err[i + 1]) and err[i] > -1 and err[i + 1] > -1:
        a, b = np.log1p(err[i]), np.log1p(err[i + 1])
        rev = a * b < 0 and abs(a + b) < 0.35 * abs(a)
    if rev and abs(err[i]) > 0.20:
        return "bad_print"
    if dates is not None and special:
        lab = special.get(dates[i]) or (special.get(dates[i - 1]) if i > 0 else None)
        if lab:
            return "rebalance_day" if lab == "rebalance" else "half_day_session"
    if rev:
        return "reverses_next_day"
    if i > 0 and np.isfinite(d[i - 1]) and d[i - 1] * DAY_BASIS >= 4:
        return "after_holiday_gap"
    if abs(lr[i]) > 0.05:
        return "large_underlying_move"
    return "unexplained"


def track_fund(ticker: str, key: str, L_now: float, group: str, ss_row: pd.Series | None = None,
               basis: str | None = None, rates: pd.DataFrame | None = None, cost: float | None = None,
               timing: str = ACCRUAL_TIMING) -> tuple[dict, list]:
    """Tracking statistics of one actual fund against its synthetic, on their common sessions.

    r_actual = the fund's adj_close return (distributions reinvested), kept only where the fund's previous row is
    also the underlying's previous session. Error e(t) = r_actual(t) - r_synth(t) with the fund's own fitted cost
    (or `cost`). Statistics only: n, RMS, slope/intercept/R^2, fitted carry, large-error days, open/high/low RMS.
    No cumulative return, growth or terminal value is computed."""
    fund = _bars_raw(ticker)
    if fund is None or len(fund) < 30:
        return {"ticker": ticker, "underlying": key, "group": group, "leverage": L_now, "status": "no Yahoo bars"}, []
    try:
        und, info = underlying_frame(key, basis=basis)
    except FileNotFoundError as e:
        return {"ticker": ticker, "underlying": key, "group": group, "leverage": L_now,
                "status": f"no underlying bars ({e})"}, []
    m = fund.merge(und, on="date", how="inner").sort_values("date").reset_index(drop=True)
    if len(m) < 30:
        return {"ticker": ticker, "underlying": key, "group": group, "leverage": L_now,
                "status": "overlap under 30 sessions"}, []
    dates = pd.DatetimeIndex(m["date"])
    fdates = pd.DatetimeIndex(fund["date"])
    udates = pd.DatetimeIndex(und["date"])
    pos, upos = fdates.get_indexer(dates), udates.get_indexer(dates)
    same_prev = (pos > 0) & (upos > 0) & (fdates[np.maximum(pos - 1, 0)] == udates[np.maximum(upos - 1, 0)])
    fadj = fund.set_index("date")["adj_close"]
    r_act = fadj.pct_change(fill_method=None).reindex(dates).to_numpy(copy=True)
    r_act[~same_prev] = np.nan
    d = accrual_master(dates, timing)
    rates = rates if rates is not None else pd.read_parquet(RATES_PARQUET)
    if timing == "fwd":
        rf_acc = rf_on(dates, rates)
    else:
        msess = master_sessions()
        j = msess.searchsorted(dates, side="left") - 1
        prev = pd.DatetimeIndex([msess[x] if x >= 0 else pd.NaT for x in j])
        rf_acc = rf_on(prev.fillna(dates[0]), rates)
    lev = leverage_on(ticker, dates, L_now, ss_row)
    lr = lev * m["r_u"].to_numpy()
    resid0 = r_act - (lr - (lev - 1.0) * rf_acc * d)          # error of the synthetic with c = 0
    ok = np.isfinite(resid0)
    trim = ok & (np.abs(resid0 - np.nanmedian(resid0[ok])) < FIT_TRIM) if ok.any() else ok
    fitw = trim & (dates <= HO_END)                           # LIVE sessions never enter a fit (review 2026-12-18)
    c_fit = fit_cost(np.where(fitw, resid0, np.nan), d)
    c_dev = fit_cost(np.where(trim & (dates <= DEV_END), resid0, np.nan), d)
    c_se = fit_cost_se(np.where(fitw, resid0, np.nan), d)
    c_dev_se = fit_cost_se(np.where(trim & (dates <= DEV_END), resid0, np.nan), d)
    c_post = fit_cost(np.where(fitw & (dates > DEV_END), resid0, np.nan), d)
    sw = BENCH_SWITCH[ticker][0] if ticker in BENCH_SWITCH else None
    aft = (dates > pd.Timestamp(sw)) if sw else np.zeros(len(dates), dtype=bool)
    c_after = fit_cost(np.where(fitw & aft, resid0, np.nan), d) if sw else np.nan
    c_after_se = fit_cost_se(np.where(fitw & aft, resid0, np.nan), d) if sw else np.nan
    n_after = int((ok & aft & (dates <= HO_END)).sum()) if sw else 0
    devaft = trim & aft & (dates <= DEV_END)
    c_dev_after = fit_cost(np.where(devaft, resid0, np.nan), d) if sw else np.nan
    c_dev_after_se = fit_cost_se(np.where(devaft, resid0, np.nan), d) if sw else np.nan
    n_dev_after = int((ok & aft & (dates <= DEV_END)).sum()) if sw else 0
    c_use = c_fit if cost is None else cost
    err = resid0 + c_use * d
    y = r_act + (lev - 1.0) * rf_acc * d
    slope, icpt, r2 = _ols(y[fitw], lr[fitw])
    by_year = {}
    for yr in sorted(set(dates.year)):
        cy = fit_cost(np.where(fitw & (dates.year == yr), resid0, np.nan), d, min_n=120)
        if np.isfinite(cy):
            by_year[int(yr)] = cy
    big = np.flatnonzero(ok & (np.abs(err) > BIG_ERR))
    fund_al = fund.set_index("date").reindex(dates)[["split", "dividend", "open", "high", "low", "close", "volume"]] \
        .fillna({"split": 1.0, "dividend": 0.0})
    fund_al = fund_al.reset_index(drop=True)
    special = special_sessions(dates)
    # |L r_u| (the size of the day's leveraged index move) is saved for DEV dates only: past DEV_END it would be a
    # descriptive statistic of the HOLDOUT / LIVE windows (review 2026-12-18)
    errs = [{"ticker": ticker, "date": str(dates[i].date()), "err": float(err[i]),
             "abs_L_r_u": float(abs(lr[i])) if dates[i] <= DEV_END else np.nan,
             "next_err": float(err[i + 1]) if i + 1 < len(err) else np.nan,
             "class": classify_error(i, err, fund_al, d, lr, lev, dates, special)} for i in big]
    # open / high / low: the synthetic ratio to the previous close vs the fund's own (dividend-adjusted) ratio
    fa = fund.set_index("date")
    f_adj = (fa["adj_close"] / fa["close"]).reindex(dates).to_numpy()
    pc_f = fa["adj_close"].shift(1).reindex(dates).to_numpy()
    k = ((lev - 1.0) * rf_acc + c_use) * d
    sx = {}
    for nm in ("open", "high", "low"):
        src = "xo" if nm == "open" else (("xh" if nm == "high" else "xl") if L_now > 0 else
                                         ("xl" if nm == "high" else "xh"))
        syn = 1.0 + lev * m[src].to_numpy() - k
        act = m[nm].to_numpy() * f_adj / pc_f
        e = act - syn
        e[~same_prev] = np.nan
        sx[nm] = e

    def rms(a):
        a = a[np.isfinite(a)]
        return float(np.sqrt(np.mean(a ** 2))) if len(a) else np.nan

    def rms_trim(a):
        a = a[np.isfinite(a) & (np.abs(a) < FIT_TRIM)]
        return float(np.sqrt(np.mean(a ** 2))) if len(a) else np.nan
    cls = pd.Series([e["class"] for e in errs]).value_counts().to_dict() if errs else {}
    okd = np.flatnonzero(ok)
    chg = np.flatnonzero(np.diff(lev) != 0)                  # the last leverage change, if any: fit each era
    if len(chg):
        after = np.arange(len(lev)) > chg[-1]
        lev_era = {"leverage_before": float(lev[chg[-1]]), "lev_change_date": str(dates[chg[-1] + 1].date()),
                   "c_fit_before_lev": fit_cost(np.where(fitw & ~after, resid0, np.nan), d),
                   "c_fit_before_lev_se": fit_cost_se(np.where(fitw & ~after, resid0, np.nan), d),
                   "n_days_before_lev": int((ok & ~after & (dates <= HO_END)).sum()),
                   "c_fit_after_lev": fit_cost(np.where(fitw & after, resid0, np.nan), d),
                   "c_fit_after_lev_se": fit_cost_se(np.where(fitw & after, resid0, np.nan), d),
                   "n_days_after_lev": int((ok & after & (dates <= HO_END)).sum())}
    else:
        lev_era = {"leverage_before": np.nan, "lev_change_date": "", "c_fit_before_lev": np.nan,
                   "c_fit_before_lev_se": np.nan, "n_days_before_lev": 0, "c_fit_after_lev": np.nan,
                   "c_fit_after_lev_se": np.nan, "n_days_after_lev": 0}
    row = {"ticker": ticker, "underlying": key, "group": group, "leverage": L_now, "basis": info["basis"],
           "timing": timing, "close_src": info["close_src"], "ohlc_src": info["ohlc_src"], "status": "ok",
           "first": str(dates[okd[0]].date()) if len(okd) else None,
           "last": str(dates[okd[-1]].date()) if len(okd) else None,
           "n_days": int(ok.sum()), "n_dev_days": int((ok & (dates <= DEV_END)).sum()),
           "rms_daily": rms(err[ok]), "rms_daily_trim5": rms_trim(err[ok]),
           "slope": slope, "intercept_daily": icpt, "r2": r2,
           "carry_from_intercept": float(-icpt / np.nanmean(d[fitw])) if np.isfinite(icpt) else np.nan,
           "c_fit": c_fit, "c_fit_dev": c_dev, "c_fit_post2018": c_post, "c_fit_se": c_se, "c_fit_dev_se": c_dev_se,
           "benchmark_switch": sw or "", "c_fit_after_switch": c_after, "c_fit_after_switch_se": c_after_se,
           "n_days_after_switch": n_after, "c_fit_dev_after_switch": c_dev_after,
           "c_fit_dev_after_switch_se": c_dev_after_se, "n_dev_days_after_switch": n_dev_after,
           "rms_daily_after_switch": rms(err[ok & aft]) if sw else np.nan,
           "rms_daily_before_switch": rms(err[ok & ~aft]) if sw else np.nan,
           "c_sd_by_year": float(np.std(list(by_year.values()))) if len(by_year) > 2 else np.nan,
           "c_by_year": json.dumps({k2: round(v, 4) for k2, v in by_year.items()}),
           "cost_used": c_use, "n_trimmed": int((ok & ~trim).sum()),
           "n_err_gt1pct": int(len(big)), "err_classes": json.dumps(cls),
           "dates_err_gt1pct": ";".join(e["date"] for e in errs[:40]) + (";..." if len(errs) > 40 else ""),
           "rms_open": rms(sx["open"]), "rms_high": rms(sx["high"]), "rms_low": rms(sx["low"]),
           "n_open": int(np.isfinite(sx["open"]).sum()), "n_hl": int(np.isfinite(sx["high"]).sum()), **lev_era}
    return row, errs


# ----------------------------------------------------------------------------- leverage changes located in the data

# Search windows for leverage changes whose exact date is not in a source read (ticker -> underlying key, old
# leverage, new leverage, first and last candidate date). Single-stock windows bracket the ANT table's dates.
LEV_SEARCH: dict[str, tuple] = {
    **{t: (k, 3 * s, 2 * s, "2020-02-03", "2020-07-31") for t, k, s in (
        ("ERX", "ENERGY", 1), ("ERY", "ENERGY", -1), ("NUGT", "GDM", 1), ("DUST", "GDM", -1),
        ("JNUG", "GDXJ", 1), ("JDST", "GDXJ", -1), ("GUSH", "OGEP", 1), ("DRIP", "OGEP", -1))},
    **{t: (u, 1.5, 2.0, "2024-02-15", "2024-05-31") for t, u in (
        ("AAPU", "AAPL"), ("AMZU", "AMZN"), ("GGLL", "GOOGL"), ("MSFU", "MSFT"), ("NVDU", "NVDA"), ("TSLL", "TSLA"))},
    **{t: (u, o, 2.0 * (1 if o > 0 else -1), "2023-12-15", "2024-03-15") for t, u, o in (
        ("AAPB", "AAPL", 1.75), ("BABX", "BABA", 1.75), ("FBL", "META", 1.5), ("NVDL", "NVDA", 1.5),
        ("NVD", "NVDA", -1.5), ("TSLR", "TSLA", 1.75), ("TSDD", "TSLA", -1.5))},
    "TSLQ": ("TSLA", -1.0, -2.0, "2024-04-01", "2024-10-31"),
}
LEV_CHANGE_CSV = RESULTS / "letf_leverage_changes.csv"


def locate_leverage_change(ticker: str, key: str, old: float, new: float, lo: str, hi: str,
                           basis: str = "tr") -> dict:
    """First session at the new leverage: the split date c in [lo, hi] minimising the sum of squared
    (r_fund - L(t) r_u - mean) over [lo - 90d, hi + 90d], L(t) = old before c and new from c (tracking only)."""
    fund = _bars_raw(ticker)
    und, _ = underlying_frame(key, basis)
    if fund is None:
        return {"ticker": ticker, "status": "no bars"}
    m = fund.merge(und, on="date")
    dates = pd.DatetimeIndex(m["date"])
    r = fund.set_index("date")["adj_close"].pct_change(fill_method=None).reindex(dates).to_numpy()
    ru = m["r_u"].to_numpy()
    w = (dates >= pd.Timestamp(lo) - pd.Timedelta(days=90)) & (dates <= pd.Timestamp(hi) + pd.Timedelta(days=90))
    w &= np.isfinite(r) & np.isfinite(ru)
    rr, uu, dd = r[w], ru[w], dates[w]
    cand = [i for i in range(1, len(dd)) if pd.Timestamp(lo) <= dd[i] <= pd.Timestamp(hi)]
    if len(cand) < 2:
        return {"ticker": ticker, "status": "no overlap in the search window"}
    idx = np.arange(len(dd))

    def sse(lev):
        e = rr - lev * uu
        return float(np.sum((e - e.mean()) ** 2))
    s = np.array([sse(np.where(idx < i, old, new)) for i in cand])
    b = cand[int(np.argmin(s))]
    s_sorted = np.sort(s)
    sl_b = _ols(rr[:b], uu[:b])[0] if b > 20 else np.nan
    sl_a = _ols(rr[b:], uu[b:])[0] if len(dd) - b > 20 else np.nan
    return {"ticker": ticker, "underlying": key, "old": old, "new": new, "status": "ok",
            "search_from": lo, "search_to": hi, "first_new": str(dd[b].date()), "last_old": str(dd[b - 1].date()),
            "sse_best": float(s_sorted[0]), "sse_second": float(s_sorted[1]) if len(s_sorted) > 1 else np.nan,
            "sse_all_old": sse(np.full(len(dd), old)), "sse_all_new": sse(np.full(len(dd), new)),
            "slope_r_on_r_u_before": sl_b, "slope_r_on_r_u_after": sl_a, "n_window": int(len(dd))}


def run_leverage_search() -> pd.DataFrame:
    rows = [locate_leverage_change(t, *spec) for t, spec in LEV_SEARCH.items()]
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(LEV_CHANGE_CSV, index=False)
    log(f"leverage search: {len(df)} funds -> {LEV_CHANGE_CSV.relative_to(ROOT)}")
    return df


# ----------------------------------------------------------------------------- accrual-timing test (tracking only)

TIMING_TEST_FUNDS = ("SSO", "UPRO", "SPXL", "SDS", "SPXU", "SPXS", "QLD", "TQQQ", "QID", "SQQQ", "DDM", "UDOW", "DXD",
                     "SDOW", "UWM", "TNA", "TWM", "TZA")


def accrual_timing_test(funds=TIMING_TEST_FUNDS, rates: pd.DataFrame | None = None) -> list[dict]:
    """For each fund: regress y = r_fund - L r_u on [-d, -rf d] under backward and forward accrual (TR basis).
    The rate coefficient should be L - 1; the error variance compares the two timings. Tracking statistics only."""
    rates = rates if rates is not None else pd.read_parquet(RATES_PARQUET)
    out = []
    for t in funds:
        _iss, _grp, key, lev = FUND_MAP[t]
        fund, (und, _) = _bars_raw(t), underlying_frame(key, "tr")
        m = fund.merge(und, on="date")
        dates = pd.DatetimeIndex(m["date"])
        fdates, udates = pd.DatetimeIndex(fund["date"]), pd.DatetimeIndex(und["date"])
        pos, upos = fdates.get_indexer(dates), udates.get_indexer(dates)
        same = (pos > 0) & (upos > 0) & (fdates[np.maximum(pos - 1, 0)] == udates[np.maximum(upos - 1, 0)])
        r = fund.set_index("date")["adj_close"].pct_change(fill_method=None).reindex(dates).to_numpy(copy=True)
        r[~same] = np.nan
        y = r - lev * m["r_u"].to_numpy()
        rf = rf_on(dates, rates)
        rf_prev = np.r_[np.nan, rf[:-1]]
        res = {"ticker": t, "leverage": lev, "rate_coef_expected": lev - 1}
        db, dfw = accrual_master(dates, "bwd"), accrual_master(dates, "fwd")
        ok = np.isfinite(y) & np.isfinite(db) & np.isfinite(dfw) & np.isfinite(rf_prev) & (dates <= HO_END)
        ok &= np.abs(y - np.nanmedian(y[ok])) < FIT_TRIM
        for nm, d, rr in (("bwd", db, rf_prev), ("fwd", dfw, rf)):
            X = np.column_stack([-d[ok], -(rr * d)[ok]])
            beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
            e = y[ok] - X @ beta
            s2 = e @ e / (ok.sum() - 2)
            se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
            res.update({f"rate_coef_{nm}": float(beta[1]), f"rate_coef_se_{nm}": float(se[1]),
                        f"mse_x1e6_{nm}": float(np.mean(e ** 2) * 1e6)})
        res["n"] = int(ok.sum())
        out.append(res)
    return out


# ----------------------------------------------------------------------------- closed funds found on fund pages

# (ticker, issuer, group, underlying key, leverage, fund name, last trading day (last quote on the page), source, note)
CLOSED_EXTRA: list[tuple] = [
    ("UCYB", "ProShares", "b_sector", "CYBER", 2, "ProShares Ultra Nasdaq Cybersecurity", "2026-10-12",
     SA_ETF.format(t="ucyb"), "stockanalysis: delisted, last quote 2026-10-12, inception 2021-01-19 (Nasdaq CTA "
                              "Cybersecurity Index); closure notice not read"),
    ("CLDL", "Direxion", "b_sector", "CLOUD", 2, "Direxion Daily Cloud Computing Bull 2X", "2025-07-24",
     SA_ETF.format(t="cldl"), "stockanalysis: delisted, last quote 2025-07-24, inception 2021-01-08 (Indxx USA Cloud "
                              "Computing Index); closure notice not read"),
]


def closed_funds() -> list[tuple]:
    return CLOSED_ABD + CLOSED_EXTRA


def _reused(ticker: str, closed_on: str) -> bool:
    """True when Yahoo's bars for a closed fund's ticker start after the closure (the ticker now names another
    product, e.g. ZBIO, XCOM, SHNY, DULL)."""
    b = _bars_raw(ticker)
    if b is None:
        return False
    last = pd.Timestamp(closed_on) + (pd.offsets.MonthEnd(0) if len(closed_on) == 7 else pd.Timedelta(0))
    return bool(b["date"].iloc[0] > last)


# ----------------------------------------------------------------------------- tracking run over every fund

def tracking_jobs() -> list[dict]:
    """Every actual fund with an underlying proxy: index/sector/diversifier funds (FUND_MAP), closed funds whose
    Yahoo bars are theirs, and the single-stock funds of the AI universe + SMH (|L| >= 2)."""
    jobs = []
    for t, (iss, grp, key, lev) in FUND_MAP.items():
        if key:
            jobs.append({"ticker": t, "key": key, "L": float(lev), "group": grp, "issuer": iss, "ss_row": None})
    for c in closed_funds():
        t, iss, grp, key, lev, _nm, closed_on = c[:7]
        if key and t not in FUND_MAP and _bars_raw(t) is not None and not _reused(t, closed_on):
            jobs.append({"ticker": t, "key": key, "L": float(lev), "group": grp, "issuer": iss, "ss_row": None})
    for _, row in single_stock_table().iterrows():
        jobs.append({"ticker": row["ticker"], "key": row["underlying"], "L": float(row["leverage"]),
                     "group": "c_single", "issuer": row["issuer"], "ss_row": row})
    return jobs


def run_tracking(timing: str = ACCRUAL_TIMING) -> pd.DataFrame:
    """Tracking statistics of every actual fund (TR basis, plus the price basis for comparison). Writes
    letf_tracking.csv, letf_tracking_errors.csv and letf_tracking_summary.json. Statistics only."""
    rates = pd.read_parquet(RATES_PARQUET)
    rows, errs = [], []
    for j in tracking_jobs():
        row, e = track_fund(j["ticker"], j["key"], j["L"], j["group"], ss_row=j["ss_row"], basis="tr", rates=rates,
                            timing=timing)
        row["issuer"] = j["issuer"]
        if row.get("status") == "ok":
            rp, _ = track_fund(j["ticker"], j["key"], j["L"], j["group"], ss_row=j["ss_row"], basis="price",
                               rates=rates, timing=timing)
            for k in ("rms_daily", "slope", "r2", "c_fit", "c_fit_dev", "c_sd_by_year", "n_err_gt1pct",
                      "close_src"):
                row[f"{k}_price"] = rp.get(k)
        rows.append(row)
        errs.extend(e)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRACK_CSV, index=False)
    ed = pd.DataFrame(errs, columns=["ticker", "date", "err", "abs_L_r_u", "next_err", "class"])
    ed.to_csv(TRACK_ERRORS_CSV, index=False)
    summary = tracking_summary(df, ed, rates)
    _atomic_json(TRACK_JSON, summary)
    log(f"tracking: {int((df['status'] == 'ok').sum())} funds ok of {len(df)} -> {TRACK_CSV.relative_to(ROOT)}")
    return df


def _family(group: str) -> str:
    return {"a_broad": "index", "a_broad_other": "index", "b_sector": "sector", "c_single": "single",
            "d_treasury": "treasury", "d_gold": "gold"}.get(group, group)


def tracking_summary(df: pd.DataFrame, ed: pd.DataFrame, rates: pd.DataFrame) -> dict:
    ok = df[df["status"] == "ok"].copy()
    out: dict = {"what": "tracking statistics of synthetic vs actual daily fund returns (no performance numbers)",
                 "timing": ACCRUAL_TIMING, "day_basis": DAY_BASIS, "big_error": BIG_ERR,
                 "n_funds_ok": int(len(ok)), "n_funds_not_ok": int((df["status"] != "ok").sum()),
                 "not_ok": df.loc[df["status"] != "ok", ["ticker", "status"]].to_dict("records")}
    by = {}
    for g, x in ok.groupby("group"):
        w = x.loc[x["rms_daily"].idxmax()]
        by[g] = {"n_funds": int(len(x)), "median_rms_daily": float(x["rms_daily"].median()),
                 "median_rms_daily_trim5": float(x["rms_daily_trim5"].median()),
                 "worst_rms_daily": float(w["rms_daily"]), "worst_ticker": w["ticker"],
                 "median_slope": float(x["slope"].median()), "median_r2": float(x["r2"].median()),
                 "median_c_fit": float(x["c_fit"].median()),
                 "median_rms_open": float(x["rms_open"].median()), "median_rms_high": float(x["rms_high"].median()),
                 "median_rms_low": float(x["rms_low"].median()),
                 "share_days_err_gt1pct": float(x["n_err_gt1pct"].sum() / x["n_days"].sum())}
    out["by_group"] = by
    both = ok.dropna(subset=["rms_daily_price"])
    out["basis_comparison"] = {
        "n_funds": int(len(both)),
        "n_tr_rms_lower": int((both["rms_daily"] < both["rms_daily_price"]).sum()),
        "median_rms_tr": float(both["rms_daily"].median()), "median_rms_price": float(both["rms_daily_price"].median()),
        "n_tr_c_by_year_sd_lower": int((both["c_sd_by_year"] < both["c_sd_by_year_price"]).sum()),
        "n_with_both_sd": int(both[["c_sd_by_year", "c_sd_by_year_price"]].notna().all(axis=1).sum()),
        "median_c_fit_tr_long": float(both.loc[both["leverage"] > 0, "c_fit"].median()),
        "median_c_fit_tr_inverse": float(both.loc[both["leverage"] < 0, "c_fit"].median()),
        "median_c_fit_price_long": float(both.loc[both["leverage"] > 0, "c_fit_price"].median()),
        "median_c_fit_price_inverse": float(both.loc[both["leverage"] < 0, "c_fit_price"].median())}
    out["error_classes_all_funds"] = ed["class"].value_counts().to_dict() if len(ed) else {}
    if len(ed):
        common = ed.groupby("date").agg(n_funds=("ticker", "nunique"), classes=("class", lambda s: s.value_counts()
                                                                                .to_dict())).reset_index()
        common = common[common["n_funds"] >= 5].sort_values("n_funds", ascending=False)
        out["dates_with_5plus_funds_err_gt1pct"] = common.head(40).to_dict("records")
        out["n_dates_with_5plus_funds"] = int(len(common))
    out["accrual_timing_test"] = accrual_timing_test(rates=rates)
    return out


# ----------------------------------------------------------------------------- default costs and synthetic files

COSTS_CSV = RESULTS / "letf_costs.csv"
SYNTH_INDEX = RESULTS / "letf_synth_index.csv"
MIN_FIT_DAYS = 250
MIN_R2 = 0.9


def synth_name(key: str, L: float) -> str:
    return f"{key}_L{float(L):+g}"


def synth_pairs() -> list[dict]:
    """Every (underlying, leverage) pair the universe needs: current and earlier leverages of the index, sector and
    diversifier funds (open and closed), the single-stock funds' pairs, and +2 on every AI-universe name and SMH."""
    pairs: dict = {}

    def add(key, L, group, fund):
        p = pairs.setdefault((key, float(L)), {"key": key, "L": float(L), "group": group, "funds": []})
        if fund:
            p["funds"].append(fund)
    for t, (_iss, grp, key, lev) in FUND_MAP.items():
        if key:
            add(key, lev, grp, t)
            for last_old, old, _src in LEV_HISTORY.get(t, []):
                add(key, old, grp, f"{t} (to {last_old})")
    for c in closed_funds():
        if c[3]:
            add(c[3], c[4], c[2], f"{c[0]} (closed)")
    for _, row in single_stock_table().iterrows():
        add(row["underlying"], row["leverage"], "c_single", row["ticker"])
    from fearsignal.universe import tickers
    for u in sorted(set(tickers()) | {"SMH"}):
        # a name that is already a sector key (SMH) keeps its sector group, so its +2 pair takes a sector cost
        grp = next((p["group"] for (k, _L), p in pairs.items() if k == u), "c_single")
        add(u, 2.0, grp, None)
    return list(pairs.values())


def _is_stand_in(key: str) -> bool:
    """The proxy is not the fund's index over the funds' lifetimes (GDM's ^XAU history before GDX is not: its funds
    start after GDX)."""
    return (UNDERLYINGS.get(key) or {}).get("proxy_quality") == "stand-in"


SHRINK_TAU_FLOOR = 0.0025         # floor on the between-pair SD of costs within a family (0.25%/yr)
SHRINK_MIN_FAMILY = 8             # fewer usable funds in a family: its between-pair SD is pooled over all families
SE_COLS = ("c_fit_se", "c_fit_dev_se", "c_fit_after_switch_se", "c_fit_before_lev_se", "c_fit_after_lev_se")


def fund_cost_rows(track: pd.DataFrame | None = None) -> pd.DataFrame:
    """The funds' cost estimates that the default costs are built from: one row per fund and leverage era, with
    the fitted annual carry and its standard error on two bases (est_dev/se_dev: DEV dates, when the era has at
    least MIN_FIT_DAYS of them; est_full/se_full: the whole overlap, at least MIN_FIT_DAYS days), and `usable`.
    Usable = status ok, proxy not a stand-in (its fit would absorb the index gap), R^2 >= MIN_R2. A fund with an
    issuer NAV history (letf_tracking_nav.csv) counts with its NAV-based fit, free of closing-price noise (label
    '(NAV)'). A leverage change splits a fund into its eras ('(before)', '(after)'); an era that straddles DEV_END
    has no DEV fit. Funds whose benchmark changed (BENCH_SWITCH: the ProShares sector funds that tracked Dow Jones
    U.S. indices until 2023-03-17, TECL/TECS until 2012-06-28, DRN/DRV until 2022-02-25) count with their fit after
    the change only (its DEV part when it has MIN_FIT_DAYS DEV sessions), and only when its daily RMS is under 1%
    ('(after switch)'). No fit uses a LIVE session (after HO_END)."""
    track = track if track is not None else pd.read_csv(TRACK_CSV)
    ok = track[track["status"] == "ok"].copy()
    for col in SE_COLS:
        if col not in ok:
            ok[col] = np.nan
    ok["lab"] = ok["ticker"]
    if NAV_TRACK_CSV.exists():
        nv = pd.read_csv(NAV_TRACK_CSV)
        nv = nv[(nv["status"] == "ok") & nv["c_fit_nav"].notna()].set_index("ticker")
        has = ok["ticker"].isin(nv.index)
        for dst, src in (("c_fit", "c_fit_nav"), ("c_fit_dev", "c_fit_dev_nav"), ("c_fit_se", "c_fit_se_nav"),
                         ("c_fit_dev_se", "c_fit_dev_se_nav")):
            ok.loc[has, dst] = ok.loc[has, "ticker"].map(nv[src]) if src in nv else np.nan
        ok.loc[has, "lab"] = ok.loc[has, "ticker"] + "(NAV)"
    if "lev_change_date" in ok:                             # a leverage change: one row per era
        chg = ok["lev_change_date"].fillna("").astype(str) != ""
        old_era = ok[chg].copy()
        old_era["leverage"] = old_era["leverage_before"]
        old_era["c_fit"] = old_era["c_fit_before_lev"]
        old_era["c_fit_se"] = old_era["c_fit_before_lev_se"]
        old_era["n_days"] = old_era["n_days_before_lev"]
        dev_ok = pd.to_datetime(old_era["lev_change_date"]) > DEV_END
        old_era.loc[~dev_ok, ["c_fit_dev", "c_fit_dev_se"]] = np.nan   # DEV straddles the change: no clean DEV fit
        old_era["lab"] = old_era["lab"] + "(before)"
        ok.loc[chg, "c_fit"] = ok.loc[chg, "c_fit_after_lev"]
        ok.loc[chg, "c_fit_se"] = ok.loc[chg, "c_fit_after_lev_se"]
        ok.loc[chg, "n_days"] = ok.loc[chg, "n_days_after_lev"]
        ok.loc[chg, ["c_fit_dev", "c_fit_dev_se"]] = np.nan     # DEV dates belong to the old leverage
        ok.loc[chg, "n_dev_days"] = 0
        ok.loc[chg, "lab"] = ok.loc[chg, "lab"] + "(after)"
        ok = pd.concat([ok, old_era], ignore_index=True)
    ok["family"] = ok["group"].map(_family)
    ok["sign"] = np.sign(ok["leverage"]).astype(int)
    ok["absL"] = ok["leverage"].abs()
    ok["stand_in"] = ok["underlying"].map(_is_stand_in)
    sw = ok["ticker"].isin(list(BENCH_SWITCH))              # another benchmark before the change: fit after only
    for col in ("c_fit_dev_after_switch", "c_fit_dev_after_switch_se", "n_dev_days_after_switch"):
        if col not in ok:
            ok[col] = np.nan
    ok.loc[sw, "c_fit"] = ok.loc[sw, "c_fit_after_switch"]
    ok.loc[sw, "c_fit_se"] = ok.loc[sw, "c_fit_after_switch_se"]
    ok.loc[sw, "n_days"] = ok.loc[sw, "n_days_after_switch"]
    ok.loc[sw, "c_fit_dev"] = ok.loc[sw, "c_fit_dev_after_switch"]          # NaN when the change is after DEV
    ok.loc[sw, "c_fit_dev_se"] = ok.loc[sw, "c_fit_dev_after_switch_se"]
    ok.loc[sw, "n_dev_days"] = ok.loc[sw, "n_dev_days_after_switch"].fillna(0)
    ok.loc[sw, "r2"] = 1.0 - (ok.loc[sw, "rms_daily_after_switch"] > 0.01).astype(float)
    ok.loc[sw, "lab"] = ok.loc[sw, "ticker"] + "(after switch)"
    ok["usable"] = ~ok["stand_in"] & (ok["r2"] >= MIN_R2) & ok["c_fit"].notna()
    dev = (ok["n_dev_days"] >= MIN_FIT_DAYS) & ok["c_fit_dev"].notna()
    full = (ok["n_days"] >= MIN_FIT_DAYS) & ok["c_fit"].notna()
    ok["est_dev"] = ok["c_fit_dev"].where(dev)
    ok["se_dev"] = ok["c_fit_dev_se"].where(dev)
    ok["est_full"] = ok["c_fit"].where(full)
    ok["se_full"] = ok["c_fit_se"].where(full)
    ok["est"] = ok["est_dev"].fillna(ok["est_full"])
    ok["se"] = ok["se_dev"].where(ok["est_dev"].notna(), ok["se_full"])
    return ok.reset_index(drop=True)


def _pick_cost(x: pd.DataFrame, k_min: int = 3, tau: float | None = None) -> dict | None:
    """Center of the costs of a set of fund eras: on DEV fits when at least k_min have one, else on whole-overlap
    fits when at least k_min have one. Default: the median, se = sqrt(mean(se_i^2) / k). With tau: the
    random-effects mean, weights w_i = 1 / (tau^2 + se_i^2), and se = sqrt(sum(w_i^2 se_i^2)) / sum(w_i), the
    sampling part of its error (a precise fit outweighs a noisy one on the same pair, while funds of similar
    precision count about equally)."""
    for basis, est, se in (("c_fit_dev", "est_dev", "se_dev"), ("c_fit", "est_full", "se_full")):
        y = x[x[est].notna()]
        if len(y) >= k_min:
            e, s2 = y[est].to_numpy(float), y[se].to_numpy(float) ** 2
            good = np.isfinite(s2)
            if tau is not None and good.any():
                wt = 1.0 / (tau * tau + s2[good])
                c = float(np.sum(wt * e[good]) / wt.sum())
                se_c = float(np.sqrt(np.sum(wt * wt * s2[good])) / wt.sum())
            else:
                c = float(np.median(e))
                se_c = float(np.sqrt(s2[good].mean() / len(y))) if good.any() else np.nan
            return {"c": c, "se": se_c, "k": int(len(y)), "basis": basis, "labs": list(y["lab"])}
    return None


def _t_pdf(z: np.ndarray, nu: float) -> np.ndarray:
    """Standard Student-t density."""
    from math import gamma, pi, sqrt
    return gamma((nu + 1) / 2) / (sqrt(nu * pi) * gamma(nu / 2)) * (1.0 + z * z / nu) ** (-(nu + 1) / 2)


def cost_dispersion(base: pd.DataFrame, nu: float | None = None) -> dict:
    """Scale tau of the true costs around their cell, for the shrinkage: maximum likelihood of the model
    est_i - center_i = theta_i + e_i, theta_i ~ Student-t(nu, scale tau) (nu None: SHRINK_T_DF; inf: normal),
    e_i ~ N(0, se_i^2), with center_i the median estimate of the OTHER funds of i's cell (family, sign, |L|), over
    cells with at least 3 funds (a cell of one or two has no usable center). The marginal likelihood is integrated
    on a grid. Keys: the cell (family, sign, |L|) when it has at least SHRINK_MIN_FAMILY such funds, the family
    when it has, and '_pooled' (all families). tau on [SHRINK_TAU_FLOOR, 30%/yr]. The leave-one-out center adds
    its own noise, so tau errs high (less shrinkage)."""
    nu = SHRINK_T_DF if nu is None else nu
    rows = []
    for (fam, sg, aL), x in base[base["est"].notna()].groupby(["family", "sign", "absL"]):
        if len(x) < 3:
            continue
        e = x["est"].to_numpy(float)
        for i, (_, r) in enumerate(x.iterrows()):
            if np.isfinite(r["se"]):
                rows.append((fam, int(sg), float(aL), float(e[i] - np.median(np.delete(e, i))), float(r["se"])))
    d = pd.DataFrame(rows, columns=["family", "sign", "absL", "dev", "se"])
    grid = np.exp(np.linspace(np.log(SHRINK_TAU_FLOOR), np.log(0.30), 150))
    step = 1e-4
    th = np.arange(-1.0, 1.0 + step / 2, step)

    def tau(z: pd.DataFrame) -> float:
        dev, se = z["dev"].to_numpy(), np.maximum(z["se"].to_numpy(), 5e-4)
        if not np.isfinite(nu):
            s2 = se ** 2
            ll = [-0.5 * np.sum(np.log(t * t + s2) + dev ** 2 / (t * t + s2)) for t in grid]
            return float(grid[int(np.argmax(ll))])
        lik = np.exp(-0.5 * ((dev[:, None] - th[None, :]) / se[:, None]) ** 2) / (se[:, None] * np.sqrt(2 * np.pi))
        ll = [np.sum(np.log(np.maximum(lik @ (_t_pdf(th / t, nu) / t) * step, 1e-300))) for t in grid]
        return float(grid[int(np.argmax(ll))])
    out: dict = {"_pooled": tau(d), "_n": {"_pooled": int(len(d))}, "_nu": nu}
    for fam, z in d.groupby("family"):
        out["_n"][fam] = int(len(z))
        if len(z) >= SHRINK_MIN_FAMILY:
            out[fam] = tau(z)
    for (fam, sg, aL), z in d.groupby(["family", "sign", "absL"]):
        out["_n"][f"{fam}/{sg:+d}/{aL:g}"] = int(len(z))
        if len(z) >= SHRINK_MIN_FAMILY:
            out[(fam, int(sg), float(aL))] = tau(z)
    return out


def _tau_for(taus: dict, fam: str, sg: int, aL: float) -> tuple[float, str]:
    for k, lab in (((fam, int(sg), float(aL)), f"cell {fam}/{sg:+d}/{aL:g}"), (fam, f"family {fam}"),
                   ("_pooled", "pooled")):
        if k in taus:
            return float(taus[k]), lab
    return SHRINK_TAU_FLOOR, "floor"


SHRINK_T_DF = 3                   # Student-t prior: a precise fit far from its cell is believed, a noisy one is not


def shrink_t(own: float, se: float, prior: float, tau: float, nu: float = SHRINK_T_DF) -> float:
    """Posterior mean of a pair's true cost given its own estimate own ~ N(theta, se^2) and a Student-t prior on
    theta (nu degrees of freedom, center `prior`, scale `tau`), by numerical integration on a grid that covers both
    the likelihood and the prior. Heavy tails: a noisy estimate moves to the prior, a precise one far from the prior
    keeps most of its own value (a normal prior would pull it in). se not finite or not positive: own."""
    if not (np.isfinite(se) and se > 0) or not np.isfinite(own):
        return float(own)
    if not (np.isfinite(tau) and tau > 0):
        return float(prior)
    th = np.union1d(np.linspace(own - 10 * se, own + 10 * se, 2001),
                    np.linspace(prior - 60 * tau, prior + 60 * tau, 2001))
    z2 = ((th - prior) / tau) ** 2
    lp = -0.5 * z2 if not np.isfinite(nu) else -0.5 * (nu + 1) * np.log1p(z2 / nu)     # nu = inf: normal prior
    lw = -0.5 * ((own - th) / se) ** 2 + lp
    w = np.exp(lw - lw.max())
    trap = getattr(np, "trapezoid", None) or np.trapz                      # numpy 2 renamed trapz
    return float(trap(w * th, th) / trap(w, th))


def default_costs(track: pd.DataFrame | None = None) -> pd.DataFrame:
    """Annual cost c for each synthetic pair, from the funds' fitted carries (TR basis; fund_cost_rows), with
    empirical-Bayes shrinkage of noisy fits toward a prior:
    1. own estimate (c_own, se_own): the pair's usable funds, random-effects mean of their DEV fits when any has
       >= 250 DEV days, else of their whole-overlap fits (>= 250 days): weights 1 / (tau^2 + se_i^2), se_i
       Newey-West (fit_cost_se), se_own the sampling error of that mean (_pick_cost);
    2. prior (c_prior): leaving the pair's own funds out, the median of the cell (family index/sector/single/
       treasury/gold, sign, |L|) when it has >= 3 funds (DEV fits when >= 3 have one, else whole-overlap fits),
       else of the family and sign (any |L|), else of the sign;
    3. cost = the posterior mean of the pair's true cost under own ~ N(theta, se_own^2) and a Student-t prior
       (SHRINK_T_DF degrees of freedom) centered on c_prior with scale tau, the spread of true costs around their
       cell fitted by maximum likelihood under the same t model (cost_dispersion: the cell's when it has >= 8
       funds, else the family's, else pooled); w = (cost - c_prior) / (c_own - c_prior) is
       the share of its own estimate a pair keeps. A pair without usable funds of its own takes the prior (w = 0).
    A precise fit (issuer NAV, a long liquid history) keeps its own cost (w near 1), even far from its cell (the
    t prior's heavy tails); a short or noisy one (a few hundred thin closes) moves to its cell.
    Sensitivity column cost_normal_prior: the same steps with a normal prior (w = tau^2 / (tau^2 + se^2)) and the
    normal maximum-likelihood tau (tau_normal)."""
    base = fund_cost_rows(track)
    base = base[base["usable"]]
    taus = cost_dispersion(base)
    taus_n = cost_dispersion(base, nu=np.inf)                 # sensitivity: the normal prior with its own ML tau
    rows = []
    for p in synth_pairs():
        key, L, grp = p["key"], p["L"], p["group"]
        fam, sg, aL = _family(grp), int(np.sign(L)), abs(L)
        stand = _is_stand_in(key)
        tau, tau_from = _tau_for(taus, fam, sg, aL)
        tau_n = _tau_for(taus_n, fam, sg, aL)[0]
        is_own = (base["underlying"] == key) & (base["leverage"] == L)          # incl. an old-leverage era
        own = _pick_cost(base[is_own], k_min=1, tau=tau)
        rest = base[~is_own]
        prior, scope_txt = None, ""
        for scope, x in (("cell", rest[(rest["family"] == fam) & (rest["sign"] == sg) & (rest["absL"] == aL)]),
                         ("family+sign", rest[(rest["family"] == fam) & (rest["sign"] == sg)]),
                         ("sign", rest[rest["sign"] == sg])):
            prior = _pick_cost(x)
            if prior is not None:
                scope_txt = f"{scope} {fam}/{sg:+d}/{aL:g}"
                break
        prior_txt = (f"{scope_txt} median {prior['basis']} of {prior['k']} funds (own funds left out) "
                     f"= {prior['c']:.2%}")
        if own is None:
            w, c, c_n = 0.0, prior["c"], prior["c"]
            why = f"prior: {prior_txt}"
        else:
            se = own["se"]
            c = shrink_t(own["c"], se, prior["c"], tau)
            own_n = _pick_cost(base[is_own], k_min=1, tau=tau_n)
            c_n = shrink_t(own_n["c"], own_n["se"], prior["c"], tau_n, nu=np.inf)
            gap = own["c"] - prior["c"]
            w = float((c - prior["c"]) / gap) if abs(gap) > 1e-12 else 1.0       # share of its own estimate kept
            why = (f"pair: random-effects mean {own['basis']} of {own['k']}: {','.join(own['labs'])} = {own['c']:.2%} "
                   f"(se {se:.2%}); shrunk with a t{SHRINK_T_DF:g} prior (tau {tau:.2%}, {tau_from}; keeps w={w:.2f}) "
                   f"toward {prior_txt}")
        rows.append({"file": synth_name(key, L), "underlying": key, "L": L, "group": grp, "family": fam,
                     "cost": c, "cost_rule": why, "c_own": own["c"] if own else np.nan,
                     "se_own": own["se"] if own else np.nan, "n_own_funds": own["k"] if own else 0,
                     "own_basis": own["basis"] if own else "", "c_prior": prior["c"], "prior_scope": scope_txt,
                     "n_prior_funds": prior["k"], "tau": tau, "tau_from": tau_from, "w": w,
                     "cost_normal_prior": c_n, "tau_normal": tau_n, "stand_in_proxy": stand,
                     "funds": ";".join(p["funds"])})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(COSTS_CSV, index=False)
    return df


def build_synth_one(key: str, L: float, cost: float, rates: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The synthetic daily-reset fund on the TR basis from max(the underlying's first date, the first rate date)."""
    und, info = underlying_frame(key, "tr")
    und = und[und["date"] >= rates["date"].min()].reset_index(drop=True)
    m = master_sessions()
    if len(m):
        und = und[(und["date"] > m[-1]) | und["date"].isin(m)].reset_index(drop=True)
    dates = pd.DatetimeIndex(und["date"])
    rf = rf_on(dates, rates)
    d = accrual(dates, DAY_BASIS, "fwd", next_date=next_session(dates[-1]))
    p = synth_path(dates, und["r_u"].to_numpy(), L, cost, rf, und["xo"].to_numpy(), und["xh"].to_numpy(),
                   und["xl"].to_numpy(), d=d)
    for c in ("xo", "xh", "xl"):
        p[c] = und[c].to_numpy()
    p["r_u_src"] = und["src"].to_numpy()
    p["cost"] = float(cost)
    p = p[["date", "open", "high", "low", "close", "ret", "r_u", "xo", "xh", "xl", "rf", "d", "k", "wiped",
           "breach_intraday", "r_u_src", "cost"]]
    mm = m[(m >= dates[0]) & (m <= min(dates[-1], m[-1]))] if len(m) else pd.DatetimeIndex([])
    dev = p["date"] <= DEV_END
    wipe_dev = p.loc[dev & p["wiped"], "date"]
    meta = {"first": str(dates[0].date()), "last": str(dates[-1].date()), "rows": int(len(p)),
            "n_missing_sessions": int(len(mm.difference(dates))), "close_src": info["close_src"],
            "ohlc_src": info["ohlc_src"], "fill_annual": info["fill_annual"],
            "n_rows_spliced": int(pd.Series(und["src"]).str.contains("fill").sum()),
            "dev_wiped": bool(len(wipe_dev) > 0), "dev_first_wipe_date": str(wipe_dev.iloc[0].date()) if len(wipe_dev)
            else "", "dev_n_breach_intraday": int(p.loc[dev, "breach_intraday"].sum()),
            "share_rows_with_open": float(np.isfinite(p["xo"]).mean()),
            "share_rows_with_high_low": float(np.isfinite(p["xh"]).mean())}
    fx = info.get("intraday_fix") or {}                    # clean_intraday: dislocated proxy highs/lows (DEV dates)
    fx_dev = [x for x in fx.get("dates", []) if pd.Timestamp(x) <= DEV_END]
    meta.update({"n_intraday_fixed_all": len(fx.get("dates", [])), "n_intraday_fixed_dev": len(fx_dev),
                 "intraday_fixed_dev_dates": ";".join(fx_dev[:30]) + (";..." if len(fx_dev) > 30 else "")})
    return p, meta


def build_synth_all(costs: pd.DataFrame | None = None) -> pd.DataFrame:
    costs = costs if costs is not None else default_costs()
    rates = pd.read_parquet(RATES_PARQUET)
    rows = []
    SYNTH.mkdir(parents=True, exist_ok=True)
    for _, c in costs.iterrows():
        rec = {"file": f"{c['file']}.parquet", "underlying": c["underlying"], "L": c["L"], "group": c["group"],
               "cost": c["cost"], "cost_rule": c["cost_rule"], "stand_in_proxy": c["stand_in_proxy"],
               "funds": c["funds"]}
        if pd.isna(c["cost"]):
            rec["status"] = "no cost"
        else:
            try:
                p, meta = build_synth_one(c["underlying"], float(c["L"]), float(c["cost"]), rates)
                _atomic_parquet(SYNTH / rec["file"], p)
                rec.update(meta)
                rec["status"] = "ok"
            except FileNotFoundError as e:
                rec["status"] = f"no underlying bars ({e})"
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(SYNTH_INDEX, index=False)
    log(f"synth: {int((df['status'] == 'ok').sum())} files of {len(df)} pairs -> {SYNTH.relative_to(ROOT)}")
    return df


# ----------------------------------------------------------------------------- split and adjustment QA

SPLITS_CSV = RESULTS / "letf_splits.csv"
SPLITS_JSON = RESULTS / "letf_splits_summary.json"
BAR_ISSUES_CSV = RESULTS / "letf_bar_issues.csv"
STD_RATIOS = sorted({float(k) for k in range(2, 101)} | {1.0 / k for k in range(2, 101)} | {1.5, 2.5, 1 / 1.5, 1 / 2.5})


def nearest_ratio(f: float, tol: float = 0.06) -> float | None:
    """The standard split ratio (k or 1/k, k = 2..100, and 1.5, 2.5) within tol (in log) of f, if any."""
    if not np.isfinite(f) or f <= 0:
        return None
    r = min(STD_RATIOS, key=lambda x: abs(np.log(f / x)))
    return r if abs(np.log(f / r)) < tol else None
PS_SPLIT_ROW = re.compile(r"\|\s*([A-Z]{2,5})\s*\|\s*ProShares[^|]*\|\s*(\d+)\s*:\s*(\d+)\s*\|")
PS_SPLIT_DATE = re.compile(r"effective (?:prior to (?:the )?market open|before the (?:market )?open(?:ing)?)"
                           r"(?: of trading)? on ([A-Z][a-z]+ \d{1,2}, \d{4})")


def proshares_split_notices() -> pd.DataFrame:
    """(ticker, ratio as Yahoo writes it, effective date, release) from the cached ProShares share-split releases."""
    from bs4 import BeautifulSoup
    rows = []
    for p in sorted((WEB / "proshares" / "press").glob("*split*.html")):
        tx = " | ".join(BeautifulSoup(p.read_text(errors="replace"), "lxml").get_text("\n", strip=True).split("\n"))
        dates = [(m.start(), m.group(1)) for m in PS_SPLIT_DATE.finditer(tx)]
        for m in PS_SPLIT_ROW.finditer(tx):
            after = [d for pos, d in dates if pos > m.start()]
            eff = pd.to_datetime(after[0], format="%B %d, %Y", errors="coerce") if after else pd.NaT
            rows.append({"ticker": m.group(1), "ratio": int(m.group(2)) / int(m.group(3)),
                         "effective": eff, "release": PS_PRESS + p.stem, "read_date": read_date_of(p)})
    return pd.DataFrame(rows, columns=["ticker", "ratio", "effective", "release", "read_date"])


def split_qa() -> pd.DataFrame:
    """Every split event in the fund bars: close-to-close and adj_close returns on the split date, the largest
    |close-to-close return| within two sessions, and L x the underlying's return on the split date (a real move
    shows in both). Plus, per fund, the adj_close/close consistency with the dividend column, |return| >= 50% days
    off split dates, and the cross-check with ProShares' split notices. Data quality only."""
    jobs = {j["ticker"]: j for j in tracking_jobs()}
    for t, (iss, grp, key, lev) in FUND_MAP.items():
        jobs.setdefault(t, {"ticker": t, "key": key, "L": float(lev), "group": grp, "issuer": iss, "ss_row": None})
    notices = proshares_split_notices()
    rows, per_fund, issues = [], [], []
    for t, j in sorted(jobs.items()):
        b = _bars_raw(t, repair=False)
        if b is None:
            continue
        c, a = b["close"].to_numpy(float), b["adj_close"].to_numpy(float)
        rc = np.r_[np.nan, c[1:] / c[:-1] - 1]
        ra = np.r_[np.nan, a[1:] / a[:-1] - 1]
        lr = np.full(len(b), np.nan)
        if j.get("key"):
            try:
                und, _ = underlying_frame(j["key"], "tr")
                lev = leverage_on(t, b["date"], j["L"], j.get("ss_row"))
                lr = lev * pd.Series(und["r_u"].to_numpy(), index=pd.DatetimeIndex(und["date"])) \
                    .reindex(pd.DatetimeIndex(b["date"])).to_numpy()
            except FileNotFoundError:
                pass
        sp = b["split"].to_numpy(float)
        for i in np.flatnonzero(sp != 1.0):
            w = slice(max(1, i - 2), min(len(b), i + 3))
            big = abs(rc[i]) >= 0.5 if np.isfinite(rc[i]) else False
            spurious = bool(big and (not np.isfinite(lr[i]) or abs(rc[i] - lr[i]) > 0.25))
            nt = notices[(notices["ticker"] == t) & ((notices["effective"] - b["date"].iloc[i]).abs()
                                                    <= pd.Timedelta(days=3))]
            rows.append({"ticker": t, "date": str(b["date"].iloc[i].date()), "split": sp[i],
                         "ret_close": rc[i], "ret_adj": ra[i], "L_r_u": lr[i],
                         "max_abs_ret_close_pm2": float(np.nanmax(np.abs(rc[w]))),
                         "jump_ge_50pct": bool(big), "spurious_jump": spurious,
                         "proshares_notice": (f"{nt['ratio'].iloc[0]:g} effective {nt['effective'].iloc[0]:%Y-%m-%d}"
                                              if len(nt) else ""),
                         "notice_ratio_matches": bool(len(nt) and np.isclose(nt["ratio"].iloc[0], sp[i], rtol=1e-3))
                         if len(nt) else None})
        # level shifts and bad prints: a close-to-close move the underlying does not explain by 50% or more
        x = np.log1p(np.clip(rc, -0.999999, None)) - np.log1p(np.clip(np.nan_to_num(lr, nan=0.0), -0.999999, None))
        skip = -1
        for i in np.flatnonzero(np.abs(np.nan_to_num(x)) > np.log(1.5)):
            if i == skip:                                     # the day that undoes a flagged one
                continue
            y = x[i + 1] if i + 1 < len(x) and np.isfinite(x[i + 1]) else np.nan
            rev = np.isfinite(y) and x[i] * y < 0 and abs(x[i] + y) < 0.35 * abs(x[i])
            f = float(np.exp(x[i]))
            quiet = abs(np.nan_to_num(lr[i])) < 0.05 and (i + 1 >= len(lr) or abs(np.nan_to_num(lr[i + 1])) < 0.05)
            if rev:
                kind, skip = ("bad_print" if quiet else "off_nav_close_reversed"), i + 1
            elif nearest_ratio(f, tol=0.01) is not None:
                kind = "split_mismatch" if sp[i] != 1.0 else "unrecorded_split"
            else:
                kind = "unexplained_level_shift"
            if not np.isfinite(lr[i]):
                kind = "unverified_jump (no underlying)"
            rep = [r for r in BAR_REPAIRS.get(t, []) if pd.Timestamp(r[0]) == b["date"].iloc[i]]
            issues.append({"ticker": t, "date": str(b["date"].iloc[i].date()), "kind": kind,
                           "ret_close": rc[i], "L_r_u": lr[i], "implied_factor": f,
                           "standard_ratio": nearest_ratio(f, tol=0.01),
                           "recorded_split": sp[i], "next_day_unexplained_log": y,
                           "repaired_in_code": bool(rep), "repair": f"{rep[0][1]} x{rep[0][2]:g}" if rep else ""})
        # adjustment consistency: adj/close ratio changes only by (1 - dividend / previous close) on ex-dates
        ratio = a / c
        implied = ratio[:-1] / ratio[1:]
        expect = 1.0 - b["dividend"].to_numpy(float)[1:] / c[:-1]
        bad = np.abs(implied - expect) > 1e-3
        off_split = np.ones(len(b), dtype=bool)
        for i in np.flatnonzero(sp != 1.0):
            off_split[max(0, i - 1):i + 2] = False
        jumps = np.flatnonzero(off_split & (np.abs(np.nan_to_num(rc)) >= 0.5))
        unexplained = [i for i in jumps if not (np.isfinite(lr[i]) and abs(rc[i] - lr[i]) <= 0.25)]
        n_notices = notices[notices["ticker"] == t]
        missed = [f"{r.effective:%Y-%m-%d}" for r in n_notices.itertuples()
                  if pd.notna(r.effective) and r.effective >= b["date"].iloc[0] and not any(
                      abs((pd.Timestamp(x["date"]) - r.effective).days) <= 3 for x in rows if x["ticker"] == t)]
        per_fund.append({"ticker": t, "n_rows": int(len(b)), "n_splits": int((sp != 1.0).sum()),
                         "n_dividends": int((b["dividend"] != 0).sum()), "n_adj_inconsistent_days": int(bad.sum()),
                         "adj_inconsistent_dates": ";".join(str(b["date"].iloc[k + 1].date())
                                                            for k in np.flatnonzero(bad)[:10]),
                         "n_jumps_ge_50pct_off_split": int(len(jumps)),
                         "unexplained_jumps": ";".join(str(b["date"].iloc[i].date()) for i in unexplained[:10]),
                         "proshares_notices_without_yahoo_split": ";".join(missed)})
    ev = pd.DataFrame(rows)
    pf = pd.DataFrame(per_fund)
    iss = pd.DataFrame(issues, columns=["ticker", "date", "kind", "ret_close", "L_r_u", "implied_factor",
                                        "standard_ratio", "recorded_split", "next_day_unexplained_log",
                                        "repaired_in_code", "repair"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    ev.to_csv(SPLITS_CSV, index=False)
    iss.to_csv(BAR_ISSUES_CSV, index=False)
    summ = {"what": "split and adjustment QA of the fund bars (data quality only)",
            "n_funds_checked": int(len(pf)), "n_funds_with_splits": int((pf["n_splits"] > 0).sum()),
            "n_split_events": int(len(ev)), "n_reverse_splits": int((ev["split"] < 1).sum()) if len(ev) else 0,
            "n_split_days_with_close_jump_ge_50pct": int(ev["jump_ge_50pct"].sum()) if len(ev) else 0,
            "n_spurious_jumps": int(ev["spurious_jump"].sum()) if len(ev) else 0,
            "spurious": ev[ev["spurious_jump"]].to_dict("records") if len(ev) else [],
            "max_abs_ret_close_on_split_days": float(ev["ret_close"].abs().max()) if len(ev) else None,
            "n_proshares_notices": int(len(notices)),
            "n_notices_matched": int(ev["notice_ratio_matches"].eq(True).sum()) if len(ev) else 0,
            "n_notices_ratio_mismatch": int(ev["notice_ratio_matches"].eq(False).sum()) if len(ev) else 0,
            "funds_with_notices_without_yahoo_split": pf.loc[pf["proshares_notices_without_yahoo_split"] != "",
                                                             ["ticker", "proshares_notices_without_yahoo_split"]]
            .to_dict("records"),
            "n_funds_with_adj_inconsistency": int((pf["n_adj_inconsistent_days"] > 0).sum()),
            "adj_inconsistency": pf.loc[pf["n_adj_inconsistent_days"] > 0,
                                        ["ticker", "n_adj_inconsistent_days", "adj_inconsistent_dates"]]
            .to_dict("records"),
            "jumps_ge_50pct_off_split_unexplained": pf.loc[pf["unexplained_jumps"] != "",
                                                          ["ticker", "unexplained_jumps"]].to_dict("records"),
            "bar_issues_file": "research/fy/results/letf_bar_issues.csv",
            "n_bar_issues": int(len(iss)), "bar_issue_kinds": iss["kind"].value_counts().to_dict(),
            "n_bar_issues_repaired_in_code": int(iss["repaired_in_code"].sum()),
            "per_fund_file": None}
    pf.to_csv(RESULTS / "letf_splits_by_fund.csv", index=False)
    summ["per_fund_file"] = "research/fy/results/letf_splits_by_fund.csv"
    _atomic_json(SPLITS_JSON, summ)
    log(f"splits: {len(ev)} events in {summ['n_funds_with_splits']} funds; spurious jumps {summ['n_spurious_jumps']}")
    return ev


# ----------------------------------------------------------------------------- universe table

UNIVERSE_COLS = ["fund_id", "ticker", "issuer", "group", "fund_name", "underlying", "underlying_proxy",
                 "underlying_key", "leverage", "inception_date", "closed_date", "status", "expense_ratio",
                 "current_aum_usd", "adv_usd_60d", "yahoo_has_data", "first_yahoo_date", "last_yahoo_date", "notes",
                 "source_url", "source_read_date"]
NO_PROXY_NOTE = {
    "SPYQ": "calendar-period reset (not daily): no daily-reset synthetic", "QQQP": "calendar-period reset (not "
    "daily): no daily-reset synthetic", "MQQQ": "monthly reset (not daily): no daily-reset synthetic",
    "SMHB": "UBS ETRACS 2x ETN with monthly reset on a dividend index: no daily-reset synthetic",
    "HDLB": "UBS ETRACS 2x ETN with monthly reset on a dividend index: no daily-reset synthetic"}
# what the fund page says the fund tracks, for funds whose page names no index (stockanalysis, read 2026-12-18)
UNDERLYING_TEXT = {
    "SPYQ": "SPDR S&P 500 ETF Trust (SPY), 2x its calendar-quarter price return",
    "QQQP": "Invesco QQQ Trust (QQQ, Nasdaq-100), 2x its calendar-quarter price return",
    "MQQQ": "Invesco QQQ Trust (QQQ, Nasdaq-100), 2x its calendar-month price return",
    "QUAT": "actively managed: three US-listed quantum computing companies, 2x daily",
    "MEMT": "actively managed: three US-listed semiconductor memory companies, 2x daily",
    "SPAT": "actively managed: three US-listed space technology and services companies, 2x daily",
    "QPUX": "actively managed: a portfolio of quantum computing and machine learning companies, 2x daily",
    "SPCL": "actively managed: a concentrated portfolio of space-related companies, 2x daily"}


def _sa_facts(t: str) -> tuple[dict, str, str]:
    """Labeled facts from the cached stockanalysis page of t (never price or return fields), its URL and read date."""
    p = WEB / "sa" / "etf" / f"{t.lower()}.html"
    url = SA_ETF.format(t=t.lower())
    if not p.exists():
        return {}, "", ""
    st = p.with_name(p.name + ".status")
    status = int(st.read_text().split()[0]) if st.exists() else 0
    if status != 200:
        return {"http_status": status}, url, read_date_of(p)
    return parse_sa_fund(p.read_text(encoding="utf-8", errors="replace")), url, read_date_of(p)


def _proxy_text(key: str | None) -> str:
    if not key:
        return ""
    spec = UNDERLYINGS.get(key)
    if spec is None:
        return f"{key} (adj_close = total return; close = price)"
    parts = [f"{spec['tr']} (total-return proxy)"]
    if spec.get("price"):
        parts.append(f"{spec['price']} (price index)")
    if spec.get("pre"):
        parts.append(f"{spec['pre']} (history before the proxy)")
    if spec.get("etf") and spec["etf"] != spec["tr"]:
        parts.append(f"{spec['etf']} (intraday bars)")
    return "; ".join(parts)


def _yahoo_info(t: str, closed_on: str | None = None) -> dict:
    b = _bars_raw(t)
    if b is None:
        rec = _read_download_record()["missing"].get(t, "")
        return {"yahoo_has_data": False, "first_yahoo_date": "", "last_yahoo_date": "", "adv_usd_60d": None,
                "why": f"Yahoo: {rec[:120]}" if rec else "not requested from Yahoo"}
    if closed_on and _reused(t, closed_on):
        return {"yahoo_has_data": False, "first_yahoo_date": "", "last_yahoo_date": "", "adv_usd_60d": None,
                "why": f"Yahoo bars under {t} start {b['date'].iloc[0]:%Y-%m-%d}, after this fund closed: the ticker "
                       f"now names a later product"}
    m = master_sessions()
    adv = None
    if len(m) >= 5 and b["date"].iloc[-1] >= m[-5]:
        tail = b.tail(60)
        adv = float((tail["close"] * tail["volume"]).mean())
    return {"yahoo_has_data": True, "first_yahoo_date": f"{b['date'].iloc[0]:%Y-%m-%d}",
            "last_yahoo_date": f"{b['date'].iloc[-1]:%Y-%m-%d}", "adv_usd_60d": adv, "why": ""}


def _lev_note(t: str, ss_row: pd.Series | None = None) -> str:
    out = [f"leverage {old:+g} until {last_old}, then the current target ({src})"
           for last_old, old, src in LEV_HISTORY.get(t, [])]
    if ss_row is not None and pd.notna(ss_row.get("prior_leverage")):
        fn = LEV_CHANGE_FOUND.get(t)
        out.append(f"leverage {float(ss_row['prior_leverage']):+g} before "
                   f"{fn + ' (located in the data)' if fn else str(ss_row.get('leverage_change_date'))}"
                   f"; source: {str(ss_row.get('leverage_change_source') or '')[:160]}")
    return "; ".join(out)


def build_universe() -> pd.DataFrame:
    """research/fy/results/letf_universe.csv from the curated maps, the closure lists, the single-stock table and
    the cached fund pages (no network). One row per fund; closed funds included."""
    rows = []
    for t, (iss, grp, key, lev) in FUND_MAP.items():
        f, url, rd = _sa_facts(t)
        y = _yahoo_info(t)
        notes = []
        if key is None:
            notes.append(NO_PROXY_NOTE.get(t) or ("no index (actively managed basket): no synthetic"
                                                  if t in UNDERLYING_TEXT else
                                                  f"no Yahoo proxy for its index ({f.get('index_tracked')}): "
                                                  "no synthetic"))
        elif (UNDERLYINGS.get(key) or {}).get("proxy_quality"):
            notes.append(f"proxy is a {UNDERLYINGS[key]['proxy_quality']}")
        if (UNDERLYINGS.get(key) or {}).get("note"):
            notes.append(UNDERLYINGS[key]["note"])
        if t in PS_SECTOR_SWITCHED:
            notes.append(f"benchmark: a Dow Jones U.S. sector index until {PS_SECTOR_SWITCH[0]}, the S&P Select "
                         f"sector index after ({PS_SECTOR_SWITCH[1]})")
        elif t in BENCH_SWITCH:
            notes.append(f"benchmark: {BENCH_SWITCH[t][1]} until about {BENCH_SWITCH[t][0]}, the current index after "
                         f"({BENCH_SWITCH[t][2]})")
        if t in ("USD", "SSG"):
            notes.append("benchmark: Dow Jones U.S. Semiconductors Index (no Yahoo proxy; ^SOX/SOXX stand-in)")
        if iss.startswith("MicroSectors") or iss.startswith("UBS"):
            notes.append("exchange-traded note (issuer credit risk)")
        if _lev_note(t):
            notes.append(_lev_note(t))
        status = "trading"
        if t in CLOSING_ABD:
            status = "closing"
            notes.append(f"{CLOSING_ABD[t][2]} ({CLOSING_ABD[t][1]})")
        elif f.get("sa_state") == "delisted":
            status = "closed"
        if t == "DULL":
            notes.append("ticker DULL was used by the Direxion Daily Silver Miners Bear 2X until 2017 (separate row)")
        if t == "PILL":
            notes.append("ticker PILL was used by the Direxion Daily Pharmaceutical & Medical Bull 2X until 2017")
        if t in ("OILU", "OILD"):
            notes.append("ticker used by ProShares 3x crude-oil funds until 2020; Yahoo history starts with the ETN")
        if t in ("FNGU", "FNGD", "BNKU", "BNKD", "NRGU", "NRGD"):
            notes.append(f"stockanalysis inception {f.get('inception')}: the ETN series now listed; Yahoo history "
                         f"starts {y['first_yahoo_date']}")
        for fld, lab in (("inception", "inception"), ("expense_ratio", "expense ratio"), ("assets", "assets")):
            if not f.get(fld):
                notes.append(f"{lab} not on the page read" if url else f"{lab}: no fund page read")
        if y["why"]:
            notes.append(y["why"])
        er = parse_pct(f.get("expense_ratio"))
        rows.append({"ticker": t, "issuer": iss, "group": grp, "fund_name": (f.get("fund_name_page") or "")
                     .replace("&amp;", "&"), "underlying": f.get("index_tracked") or UNDERLYING_TEXT.get(t) or
                     ((UNDERLYINGS.get(key) or {}).get("name", "") if key else ""),
                     "underlying_proxy": _proxy_text(key), "underlying_key": key or "", "leverage": float(lev),
                     "inception_date": f.get("inception") or "", "closed_date": f.get("sa_quote_date", "")
                     if status == "closed" else "", "status": status,
                     "expense_ratio": er / 100 if er is not None else None,
                     "current_aum_usd": parse_money(f.get("assets")) if status != "closed" else None,
                     "adv_usd_60d": y["adv_usd_60d"], "yahoo_has_data": y["yahoo_has_data"],
                     "first_yahoo_date": y["first_yahoo_date"], "last_yahoo_date": y["last_yahoo_date"],
                     "notes": "; ".join(notes), "source_url": url, "source_read_date": rd})
    for c in closed_funds():
        t, iss, grp, key, lev, name, closed_on, src, note = c
        f, url, rd = _sa_facts(t) if src.startswith(SA_ETF.split("{t}")[0]) else ({}, "", "")
        if src.startswith(PS_PRESS):
            rd = read_date_of(WEB / "proshares" / "press" / f"{src.rsplit('/', 1)[-1]}.html")
        elif src == WIKI_DXN:
            rd = read_date_of(WEB / "wiki" / "direxion.html")
        y = _yahoo_info(t, closed_on)
        notes = [note]
        if not f.get("inception"):
            notes.append("inception not in the sources read")
        notes.append("expense ratio and assets: closed fund, not recorded")
        if y["why"]:
            notes.append(y["why"])
        rows.append({"ticker": t, "issuer": iss, "group": grp, "fund_name": name,
                     "underlying": f.get("index_tracked") or (UNDERLYINGS.get(key) or {}).get("name", ""),
                     "underlying_proxy": _proxy_text(key), "underlying_key": key or "", "leverage": float(lev),
                     "inception_date": f.get("inception") or "", "closed_date": closed_on, "status": "closed",
                     "expense_ratio": None, "current_aum_usd": None, "adv_usd_60d": None,
                     "yahoo_has_data": y["yahoo_has_data"], "first_yahoo_date": y["first_yahoo_date"],
                     "last_yahoo_date": y["last_yahoo_date"], "notes": "; ".join(notes), "source_url": src,
                     "source_read_date": rd})
    for _, r in single_stock_table().iterrows():
        t = r["ticker"]
        f, url, rd = _sa_facts(t)
        closed = f.get("sa_state") == "delisted" or r["status"] == "closed"
        closed_on = f.get("sa_quote_date") if f.get("sa_state") == "delisted" else \
            (str(r["closure_last_trade_date"]) if pd.notna(r["closure_last_trade_date"]) else "")
        y = _yahoo_info(t, closed_on if closed and closed_on else None)
        notes = []
        if _lev_note(t, r):
            notes.append(_lev_note(t, r))
        for col in ("leverage_note", "liquidation_note", "ticker_reuse_note"):
            if pd.notna(r.get(col)) and str(r.get(col)).strip():
                notes.append(str(r[col]))
        if pd.notna(r.get("sec_series_id")):
            notes.append(f"SEC series {r['sec_series_id']} ({r.get('sec_registrant')})")
        if not f:
            notes.append("no fresh fund page: facts from the 2026-12-14 single-stock table (stockanalysis + SEC)")
        if closed and not closed_on:
            notes.append("last trading day not found")
        if y["why"]:
            notes.append(y["why"])
        er = parse_pct(f.get("expense_ratio"))
        er = er / 100 if er is not None else (float(r["expense_ratio_pct"]) / 100 if pd.notna(r["expense_ratio_pct"])
                                             else None)
        aum = parse_money(f.get("assets")) if f.get("assets") else (float(r["aum_usd"]) if pd.notna(r["aum_usd"])
                                                                     else None)
        nm = r.get("underlying_name_from_description")
        rows.append({"ticker": t, "issuer": r["issuer"], "group": "c_single",
                     "fund_name": (f.get("fund_name_page") or r["fund_name"]).replace("&amp;", "&"),
                     "underlying": f"{nm} ({r['underlying']})" if pd.notna(nm) else r["underlying"],
                     "underlying_proxy": _proxy_text(r["underlying"]), "underlying_key": r["underlying"],
                     "leverage": float(r["leverage"]),
                     "inception_date": f.get("inception") or str(r["first_trade_date"] or ""),
                     "closed_date": closed_on if closed else "", "status": "closed" if closed else "trading",
                     "expense_ratio": er, "current_aum_usd": None if closed else aum,
                     "adv_usd_60d": y["adv_usd_60d"], "yahoo_has_data": y["yahoo_has_data"],
                     "first_yahoo_date": y["first_yahoo_date"], "last_yahoo_date": y["last_yahoo_date"],
                     "notes": "; ".join(notes), "source_url": url or str(r["source_urls"]).split(" ; ")[0],
                     "source_read_date": rd or "2026-12-14"})
    df = pd.DataFrame(rows)
    dup = df["ticker"].duplicated(keep=False)
    df["fund_id"] = np.where(dup & (df["status"] == "closed"),
                             df["ticker"] + ":closed" + df["closed_date"].astype(str).str[:4], df["ticker"])
    df = df[UNIVERSE_COLS]
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(UNIVERSE_CSV, index=False)
    log(f"universe: {len(df)} funds ({int((df['status'] == 'closed').sum())} closed) -> "
        f"{UNIVERSE_CSV.relative_to(ROOT)}")
    return df



# ----------------------------------------------------------------------------- fund assets history (optional)

AUM_DIR = RAW / "aum"
PS_NAV_CSV = "https://accounts.profunds.com/etfdata/ByFund/{t}-historical_nav.csv"
AUM_FUNDS_PS = ["TQQQ", "SQQQ", "UPRO", "SPXU", "QLD", "SSO", "USD", "SDS", "QID", "SSG", "ROM", "REW", "DDM", "DXD",
                "UDOW", "SDOW", "UWM", "TWM", "URTY", "SRTY", "MVV", "MZZ", "UMDD", "SMDD"]
AUM_JSON = RESULTS / "letf_aum_summary.json"


def fetch_proshares_aum(tickers=AUM_FUNDS_PS, refresh: bool = False) -> dict:
    """ProShares' daily history per fund (NAV, shares outstanding, assets), the issuer's own CSV download, saved raw
    under data/raw/letf/aum/ and as <T>.parquet: date, nav, shares_out, aum_usd. Direxion's pages refuse scripted
    requests (HTTP 403), so SOXL/SOXS/SPXL/TECL are not covered. Records coverage only (no statistic of NAVs)."""
    AUM_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in tickers:
        raw = AUM_DIR / f"{t}_proshares_historical_nav.csv"
        url = PS_NAV_CSV.format(t=t)
        st, txt = fetch_cached(url, raw, refresh=refresh)
        if st != 200 or not txt.startswith("Date,"):
            out[t] = {"status": st, "url": url, "error": "no CSV"}
            continue
        df = pd.read_csv(raw)
        need = {"Date", "Ticker", "NAV", "Shares Outstanding (000)", "Assets Under Management"}
        if not need <= set(df.columns):
            out[t] = {"status": st, "url": url, "error": f"columns {list(df.columns)[:9]}"}
            continue
        df = df[df["Ticker"].astype(str).str.upper() == t]
        p = pd.DataFrame({"date": pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce"),
                          "nav": pd.to_numeric(df["NAV"], errors="coerce"),
                          "shares_out": pd.to_numeric(df["Shares Outstanding (000)"], errors="coerce") * 1000.0,
                          "aum_usd": pd.to_numeric(df["Assets Under Management"], errors="coerce")})
        p = p.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
        _atomic_parquet(AUM_DIR / f"{t}.parquet", p)
        out[t] = {"status": st, "url": url, "read_date": read_date_of(raw), "rows": int(len(p)),
                  "first": f"{p['date'].iloc[0]:%Y-%m-%d}", "last": f"{p['date'].iloc[-1]:%Y-%m-%d}",
                  "share_rows_with_shares_out": float(p["shares_out"].notna().mean()),
                  "share_rows_with_aum": float(p["aum_usd"].notna().mean())}
    rec = {"what": "coverage of the fund-assets history (shares outstanding and net assets per day); no statistic of "
                   "NAV or assets is computed here", "source": "ProShares historical NAV CSV (issuer download)",
           "not_covered": {"SOXL": "Direxion", "SOXS": "Direxion", "SPXL": "Direxion", "TECL": "Direxion"},
           "not_covered_why": "direxion.com refuses scripted requests (HTTP 403, 2026-12-17/18); SEC EDGAR "
                              "(N-PORT, 485BPOS) refuses them too (HTTP 403 on www.sec.gov) from this machine",
           "funds": out}
    _atomic_json(AUM_JSON, rec)
    log(f"aum: {sum(1 for v in out.values() if 'rows' in v)} of {len(out)} funds -> {AUM_DIR.relative_to(ROOT)}")
    return rec



NAV_TRACK_CSV = RESULTS / "letf_tracking_nav.csv"


def track_nav(ticker: str, rates: pd.DataFrame | None = None, timing: str = ACCRUAL_TIMING) -> dict:
    """Tracking of the synthetic against the fund's own NAV (ProShares history: split-adjusted to current units),
    r_nav(t) = (NAV(t) + distribution(t)) / NAV(t-1) - 1 with Yahoo's split-adjusted distribution on its ex-date.
    The same statistics as track_fund (fitted c on the intercept, RMS, slope, R^2, large errors) plus the RMS of the
    closing-price errors on the same sessions. Statistics only."""
    key, L_now = FUND_MAP[ticker][2], float(FUND_MAP[ticker][3])
    p = AUM_DIR / f"{ticker}.parquet"
    if not p.exists():
        return {"ticker": ticker, "status": "no NAV history"}
    nav = pd.read_parquet(p)[["date", "nav"]].dropna()
    fund = _bars_raw(ticker)
    und, info = underlying_frame(key, "tr")
    m = nav.merge(und, on="date").merge(fund[["date", "adj_close", "dividend"]], on="date", how="left")
    m = m.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(m["date"])
    msess = master_sessions()
    prev_ok = np.r_[False, (msess.get_indexer(dates[1:]) - msess.get_indexer(dates[:-1])) == 1]
    r_nav = ((m["nav"] + m["dividend"].fillna(0.0)) / m["nav"].shift(1) - 1.0).to_numpy(copy=True)
    r_cls = (m["adj_close"] / m["adj_close"].shift(1) - 1.0).to_numpy(copy=True)
    r_nav[~prev_ok] = np.nan
    r_cls[~prev_ok] = np.nan
    d = accrual_master(dates, timing)
    rates = rates if rates is not None else pd.read_parquet(RATES_PARQUET)
    rf_acc = rf_on(dates, rates)
    lev = leverage_on(ticker, dates, L_now)
    lr = lev * m["r_u"].to_numpy()
    out = {"ticker": ticker, "underlying": key, "leverage": L_now, "status": "ok",
           "first": f"{dates[0]:%Y-%m-%d}", "last": f"{dates[-1]:%Y-%m-%d}"}
    for lab, r in (("nav", r_nav), ("close", r_cls)):
        resid0 = r - (lr - (lev - 1.0) * rf_acc * d)
        ok = np.isfinite(resid0)
        trim = ok & (np.abs(resid0 - np.nanmedian(resid0[ok])) < FIT_TRIM) & (dates <= HO_END)   # no LIVE fit
        c = fit_cost(np.where(trim, resid0, np.nan), d)
        err = resid0 + c * d
        slope, icpt, r2 = _ols((r + (lev - 1.0) * rf_acc * d)[trim], lr[trim])
        out.update({f"n_days_{lab}": int(ok.sum()), f"rms_daily_{lab}": float(np.sqrt(np.nanmean(err[ok] ** 2))),
                    f"rms_daily_trim5_{lab}": float(np.sqrt(np.nanmean(err[trim] ** 2))),
                    f"slope_{lab}": slope, f"r2_{lab}": r2, f"c_fit_{lab}": c,
                    f"c_fit_se_{lab}": fit_cost_se(np.where(trim, resid0, np.nan), d),
                    f"c_fit_dev_{lab}": fit_cost(np.where(trim & (dates <= DEV_END), resid0, np.nan), d),
                    f"c_fit_dev_se_{lab}": fit_cost_se(np.where(trim & (dates <= DEV_END), resid0, np.nan), d),
                    f"n_err_gt1pct_{lab}": int((ok & (np.abs(err) > BIG_ERR)).sum())})
        if lab == "nav":
            big = np.flatnonzero(ok & (np.abs(err) > BIG_ERR))
            out["dates_err_gt1pct_nav"] = ";".join(f"{dates[i]:%Y-%m-%d}" for i in big[:40])
    return out


def run_nav_tracking(tickers=AUM_FUNDS_PS) -> pd.DataFrame:
    rates = pd.read_parquet(RATES_PARQUET)
    rows = [track_nav(t, rates) for t in tickers if t in FUND_MAP]
    df = pd.DataFrame(rows)
    df.to_csv(NAV_TRACK_CSV, index=False)
    log(f"nav tracking: {int((df['status'] == 'ok').sum())} funds -> {NAV_TRACK_CSV.relative_to(ROOT)}")
    return df


# ----------------------------------------------------------------------------- loaders (each checks the window)

def _check(last, first, purpose: str, live_forward: bool = False) -> None:
    """guard.check_window on the last date a loader returns (raises HoldoutLocked past DEV_END while locked)."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import guard
    guard.check_window(pd.Timestamp(last), purpose=purpose, start=None if first is None else pd.Timestamp(first),
                       live_forward=live_forward)


def _slice(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    return df[m].reset_index(drop=True)


def _guard_frame(df: pd.DataFrame, start, end, purpose: str, live_forward: bool = False) -> None:
    if len(df):
        _check(df["date"].iloc[-1], df["date"].iloc[0], purpose, live_forward)
    elif end is not None or start is not None:                # nothing returned: check what was asked for
        _check(end if end is not None else start, start, purpose, live_forward)


def load_bars(sym: str, start=None, end=None, repair: bool = True, live_forward: bool = False) -> pd.DataFrame:
    """Daily bars of one Yahoo symbol (fund, index, ETF, stock, ^VIX...): date, open, high, low, close, adj_close,
    volume, dividend, split. BAR_REPAIRS applied unless repair=False. Checks the window on the last date returned."""
    p = bar_path(sym)
    if not p.exists():
        raise FileNotFoundError(f"no bars for {sym} ({p})")
    b = pd.read_parquet(p)
    if repair and sym in BAR_REPAIRS:
        b = apply_repairs(sym, b.copy())
    b = _slice(b.sort_values("date"), start, end)
    _guard_frame(b, start, end, f"letf_data.load_bars({sym})", live_forward)
    return b


def load_synth(underlying: str, L: float, start=None, end=None, cost: float | None = None,
               live_forward: bool = False) -> pd.DataFrame:
    """Synthetic daily-reset fund on `underlying` (an UNDERLYINGS key such as 'SPX', 'NDX', 'SOX', or a stock
    ticker) at leverage L, launched at 100 on the first returned session (so a wipe-out before `start` does not
    carry over). cost: annual c (default: the pair's c from letf_costs.csv, stored in the file). Columns: date, open,
    high, low, close, ret, r_u, rf, d, k, wiped, breach_intraday, r_u_src, cost. Checks the window."""
    p = SYNTH / f"{synth_name(underlying, L)}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"no synthetic file {p.name}; pairs are listed in {SYNTH_INDEX.name}")
    s = _slice(pd.read_parquet(p), start, end)
    if not len(s):
        _guard_frame(s, start, end, f"letf_data.load_synth({underlying}, {L:+g})", live_forward)
        return s
    c = float(s["cost"].iloc[0]) if cost is None else float(cost)
    out = synth_path(s["date"], s["r_u"].to_numpy(), float(L), c, s["rf"].to_numpy(), s["xo"].to_numpy(),
                     s["xh"].to_numpy(), s["xl"].to_numpy(), d=s["d"].to_numpy())
    out["r_u_src"] = s["r_u_src"].to_numpy()
    out["cost"] = c
    _guard_frame(out, start, end, f"letf_data.load_synth({underlying}, {L:+g})", live_forward)
    return out


def load_rates(start=None, end=None, live_forward: bool = False) -> pd.DataFrame:
    """T-bill rate per session: date, rf (decimal per year, FRED DTB3 discount basis; Yahoo ^IRX after FRED's last
    value), source. Checks the window."""
    r = _slice(pd.read_parquet(RATES_PARQUET), start, end)
    _guard_frame(r, start, end, "letf_data.load_rates", live_forward)
    return r


def load_vix(start=None, end=None, live_forward: bool = False) -> pd.DataFrame:
    """Volatility index closes: date, vix, vix3m, vxn (Yahoo, FRED filling gaps) and their sources. Checks the
    window."""
    v = _slice(pd.read_parquet(VIX_PARQUET), start, end)
    _guard_frame(v, start, end, "letf_data.load_vix", live_forward)
    return v


def load_underlying(key: str, start=None, end=None, basis: str = "tr", live_forward: bool = False) -> pd.DataFrame:
    """Guarded daily underlying series (LIVE_LETF 6.11; added by the fy forecast model, part A): underlying_frame
    (date, r_u, xo, xh, xl, src) sliced to [start, end], then the window check on the last date returned (or on the
    requested end when nothing is returned). No other change to the data set's conventions."""
    fr, _info = underlying_frame(key, basis=basis)
    fr = _slice(fr.sort_values("date"), start, end)
    _guard_frame(fr, start, end, f"letf_data.load_underlying({key})", live_forward)
    return fr


def universe(asof=None, current: bool = False) -> pd.DataFrame:
    """The fund universe as known at `asof` (default DEV_END): funds with an inception (or, failing that, a first
    Yahoo date) on or before asof; closure dates after asof blanked (status 'trading'); closed funds whose inception
    is unknown but whose closure is after asof kept with status 'inception_unknown' (they may or may not have
    existed at asof); the current-only columns (assets, 60-day dollar volume, last Yahoo date) dropped.
    A month-only closure date (YYYY-MM) counts as the last day of that month. current=True returns the full table
    as read in December 2026: a live-forward read (it needs the finalists file). Checks the window on asof (or on
    the latest read date)."""
    u = pd.read_csv(UNIVERSE_CSV, dtype=str, keep_default_na=False)
    if current:
        last = pd.to_datetime(u["source_read_date"], errors="coerce").max()
        _check(last, None, "letf_data.universe(current=True)", live_forward=True)
        return u
    asof = pd.Timestamp(asof).normalize() if asof is not None else DEV_END
    known = pd.to_datetime(u["inception_date"], errors="coerce").fillna(
        pd.to_datetime(u["first_yahoo_date"], errors="coerce"))
    clo = u["closed_date"].astype(str).str.strip()
    clo_ts = pd.to_datetime(clo.where(clo.str.len() != 7, clo + "-01"), errors="coerce")
    clo_ts = clo_ts.where(clo.str.len() != 7, clo_ts + pd.offsets.MonthEnd(0))
    existed = known.notna() & (known <= asof)                 # closed before asof: kept, with its closure date
    unknown = known.isna() & clo_ts.notna() & (clo_ts > asof)
    gone = known.isna() & clo_ts.notna() & (clo_ts <= asof)
    out = u[existed | unknown | gone].copy()
    later = clo_ts[out.index] > asof
    out.loc[later, "closed_date"] = ""
    out.loc[later, "status"] = "trading"
    out.loc[unknown[out.index], "status"] = "inception_unknown"
    out = out.drop(columns=["current_aum_usd", "adv_usd_60d", "last_yahoo_date"])
    out = _point_in_time(out, asof)
    _check(asof, None, "letf_data.universe")
    return out.reset_index(drop=True)


def _point_in_time(out: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Leverage and benchmark in force at asof (review 2026-12-18: the table holds the December 2026 values, so
    universe(DEV_END) showed ERX/ERY/NUGT/DUST/JNUG/JDST/GUSH/DRIP at 2x although they were 3x until 2020, and the
    current index of funds whose benchmark changed later). 'leverage' becomes the target at asof and 'leverage_now'
    keeps the current one; 'underlying' names the index in force at asof (BENCH_SWITCH). fund_name, expense_ratio
    and notes stay as read in December 2026."""
    out = out.copy()
    if "ticker" not in out:
        return out
    has_lev, has_und = "leverage" in out, "underlying" in out
    if has_lev:
        out["leverage_now"] = out["leverage"]
    try:
        ss = pd.read_csv(SS_TABLE).drop_duplicates("ticker").set_index("ticker")
    except (OSError, ValueError, KeyError):
        ss = pd.DataFrame()
    for i, r in out.iterrows():
        t = r["ticker"]
        cur = pd.to_numeric(pd.Series([r["leverage"]]), errors="coerce").iloc[0] if has_lev else np.nan
        if pd.notna(cur):
            row = ss.loc[t] if t in ss.index else None
            lv = float(leverage_on(t, [asof], float(cur), row)[0])
            if lv != float(cur):
                out.at[i, "leverage"] = str(lv)
        if has_und and t in BENCH_SWITCH and asof <= pd.Timestamp(BENCH_SWITCH[t][0]):
            out.at[i, "underlying"] = f"{BENCH_SWITCH[t][1]} (until about {BENCH_SWITCH[t][0]})"
    return out


# ----------------------------------------------------------------------------- manifest

def build_manifest() -> dict:
    """data/raw/letf/manifest.json: per file rows, first and last date (parquet with a date column), bytes, sha256."""
    files = {}
    for p in sorted(RAW.rglob("*")):
        if not p.is_file() or p.name.startswith(".tmp-") or p == MANIFEST:
            continue
        rel = str(p.relative_to(RAW))
        rec = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
        if p.suffix == ".parquet":
            try:
                d = pd.read_parquet(p, columns=["date"])["date"]
                rec.update({"rows": int(len(d)), "first": f"{d.min():%Y-%m-%d}" if len(d) else None,
                            "last": f"{d.max():%Y-%m-%d}" if len(d) else None})
            except Exception as e:                           # a parquet without a date column
                rec["note"] = f"no date column ({type(e).__name__})"
        files[rel] = rec
    man = {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "root": str(RAW.relative_to(ROOT)), "n_files": len(files),
           "n_bars": sum(1 for k in files if k.startswith("bars/")),
           "n_synth": sum(1 for k in files if k.startswith("synth/")), "files": files}
    _atomic_json(MANIFEST, man)
    log(f"manifest: {len(files)} files -> {MANIFEST.relative_to(ROOT)}")
    return man


# ----------------------------------------------------------------------------- command line

ETF_1X = ["SPY", "QQQ", "DIA", "IWM", "MDY", "IJH", "IJR", "SMH", "SOXX", "XLK", "XLF", "XLE", "XLV", "XBI", "XLI",
          "XLY", "XLU", "XLB", "XLP", "XLC", "XLRE", "IYR", "VNQ", "TLT", "IEF", "GLD", "IAU", "KRE", "KBE", "XRT",
          "ITB", "XHB", "ITA", "XPH", "IBB", "FDN", "XOP", "GDX", "GDXJ", "IYT", "SPHB", "RSP", "QQEW", "IYW", "VGT",
          "IGV", "SKYY", "BOTZ", "URA", "IYF", "IYH", "IYE", "IDU", "IYM", "IYJ", "IYK", "IYC", "IYZ", "VOX", "SLV",
          "SHY", "BIL", "OEF", "MGK", "IWB", "IWF", "IWD", "IWO", "IWN", "IWR", "IWP", "IWS", "IWV", "FNGS", "MAGS",
          "RSPT", "QTEC", "PSI", "XSD", "TAN", "ICLN", "JETS", "IHI", "XME", "PICK", "KIE", "IAT", "XAR", "KBWB",
          "SIL", "HACK", "FCG", "MOO", "ARKK", "AIQ", "QTOP", "NLR", "SOXQ", "FTXL"]
INDEX_SYMS = ["^GSPC", "^SP500TR", "^NDX", "^IXIC", "^DJI", "^DJT", "^RUT", "^RUTTR", "^MID", "^SP400", "^SOX",
              "^NBI", "^XAU", "^HUI", "^IXCO", "^NDXT", "^DJUSFN", "^SP500-60", "^NYFANG"]
MACRO_SYMS = ["^VIX", "^VIX3M", "^VXN", "^IRX", "^TNX", "^TYX", "^FVX", "GC=F"]


def all_download_symbols() -> list[str]:
    from fearsignal.universe import tickers
    funds = list(FUND_MAP) + [c[0] for c in closed_funds()] + list(single_stock_table()["ticker"])
    return list(dict.fromkeys(INDEX_SYMS + MACRO_SYMS + ETF_1X + sorted(tickers()) + funds))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["universe", "download", "rates", "splits", "track", "costs", "synth",
                                     "leverage", "aum", "manifest", "all"])
    ap.add_argument("--refresh", action="store_true", help="download: refetch symbols that already have a file")
    a = ap.parse_args(argv)
    steps = ["rates", "leverage", "splits", "track", "costs", "synth", "universe", "manifest"] if a.step == "all" \
        else [a.step]
    for st in steps:
        if st == "download":
            download(all_download_symbols(), refresh=a.refresh)
        elif st == "rates":
            build_rates()
            build_vix()
        elif st == "leverage":
            run_leverage_search()
        elif st == "splits":
            split_qa()
        elif st == "track":
            run_tracking()
        elif st == "costs":
            default_costs()
        elif st == "synth":
            build_synth_all()
        elif st == "universe":
            build_universe()
        elif st == "aum":
            fetch_proshares_aum()
            run_nav_tracking()
        elif st == "manifest":
            build_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
