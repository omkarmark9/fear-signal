"""T4 of the AI-thesis track: cycle history, game theory and the leverage math.

Research only: nothing here places, routes, reviews, approves or cancels an order, and nothing here reads, prices or
computes the return of an actual leveraged fund or of any trading rule.

Run with the edge venv in isolated mode from anywhere:

    PY="/home/user/.venv-edge/bin/python -I"
    $PY research/fy/code/thesis_math.py download     # Yahoo, FRED, Treasury, SEC XBRL -> data/raw/thesis/t4/ (git-ignored)
    $PY research/fy/code/thesis_math.py compute      # -> research/fy/results/thesis_math_*.csv
    $PY research/fy/code/thesis_math.py all          # both

Do not run `download` between 06:00-07:20 ET or 16:40-17:50 ET (production jobs use Yahoo then).

Hygiene (research/fy runs a pre-registered leveraged-fund study; HOLDOUT = 2019-01-02 .. 2026-11-27):
  * The analog price files are downloaded with an exclusive end of 2019-01-01, so no analog bar lies in or after the
    holdout. Synthetic daily-reset 2x/3x paths are built ONLY from those pre-2019 index/stock bars, as the task allows
    (financing at the T-bill rate + 0.5%, fee 0.95%). Buy-and-hold synthetic paths only; no entry, exit or sizing rule.
  * Current bars (from 2025-06-01) are used for realized VOLATILITY and correlation only, never for a mean return of
    anything. Every row built from a price inside 2019-01-02 .. 2026-11-27 carries holdout_informed=True. The live
    window uses only returns that end after the 2026-11-27 close (its base price is that close).
  * Scenario expected returns (bear / base / bull) are never estimated from holdout prices: they are the annualized
    drifts of the pre-2019 analogs (boom 1995-01-03 .. 2000-03-10, long run, bust 2000-03-10 .. 2002-10-09).
  * Census M3 orders/shipments/inventories, industrial production and SEC XBRL fundamentals are not prices; they are
    the preferred evidence and carry no holdout label.

Outputs (research/fy/results/):
  thesis_math_inputs.csv          r (Treasury 13-week bill, coupon equivalent), s, fee and ER assumptions with sources
  thesis_math_analog_peaks.csv    pre-2019 analog names/indices: peak, trough, peak-to-trough, months, run-up
  thesis_math_synthetic.csv       synthetic daily-reset 1x/2x/3x of ^IXIC, ^NDX, ^SOX, ^GSPC (2000-2002 windows) and
                                  of ^SOX and MU in the 2018 memory down-leg, with the growth-formula check
  thesis_math_m3.csv              Census M3 nondefense communications equipment (orders, shipments, inventories,
                                  book-to-bill, inventory/shipments) and industrial production: 2000 turn timeline and
                                  current readings, with lead/lag vs the 2000 stock peaks
  thesis_math_m3_monthly.csv      the monthly series behind thesis_math_m3.csv
  thesis_math_xbrl_quarterly.csv  SEC XBRL quarterly capex (hyperscalers), revenue, COGS, inventory, DIO (suppliers, MU)
  thesis_math_xbrl_signals.csv    capex growth and its change (second derivative), DIO and inventory-vs-revenue growth
  thesis_math_vol.csv             realized volatility: live window, 63 and 252 sessions [HI], pre-2019 regimes (clean)
  thesis_math_hurdle.csv          drift and growth an underlying must deliver for 2x / 3x to beat 1x (and 3x vs 2x)
  thesis_math_scenarios.csv       analog scenario drifts (bear / base / bull), Kelly leverage and growth at L*, 1, 2, 3
  thesis_math_sensitivity.csv     L* and growth on a drift grid; growth lost by a wrong L; L* standard error by sample
  thesis_math_voldouble.csv       growth penalty when volatility doubles (per year and per quarter), plus the
                                  empirical bust/calm volatility ratios of the pre-2019 analogs
  thesis_math_flows.csv           daily-reset rebalancing flow L(L-1) x R x AUM for 2x single-stock funds on AI names,
                                  against the stock's 20-session dollar volume (live window)
  thesis_math_manifest.csv        every input file with rows, first/last date and sha256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                       # research/fy/code
ROOT = HERE.parents[2]                                       # repository root
RAW = ROOT / "data" / "raw" / "thesis" / "t4"                # git-ignored (data/raw/)
ANALOG_DIR = RAW / "analog"                                  # Yahoo bars, exclusive end 2019-01-01 (clean)
CURRENT_DIR = RAW / "current"                                # Yahoo bars from 2025-06-01 (HI until 2026-11-27)
FRED_DIR = RAW / "fred"
SEC_DIR = RAW / "sec"
RESULTS = ROOT / "research" / "fy" / "results"

HO_START, HO_END = pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27")
ANALOG_START, ANALOG_END_EXCL = "1985-01-01", "2019-01-01"
CURRENT_START = "2025-06-01"
TD = 252
UA = "research-script/1.0"

# ---------------------------------------------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------------------------------------------
ANALOG_SYMS = {
    # indices
    "^IXIC": "Nasdaq Composite", "^NDX": "Nasdaq-100", "^SOX": "PHLX Semiconductor", "^GSPC": "S&P 500",
    # telecom / optical boom 1995-2002 (Yahoo survivors only: Nortel, Lucent, JDSU's own ticker, JNPR, WorldCom,
    # Global Crossing and Qwest are not served; their figures come from sources in the T4 note)
    "CSCO": "networking", "CIEN": "optical systems", "GLW": "fiber", "VIAV": "optical components (JDSU)",
    "NOK": "telecom equipment", "ERIC": "telecom equipment", "QCOM": "wireless", "MSI": "telecom equipment",
    "T": "carrier (SBC history)", "VZ": "carrier (Bell Atlantic history)",
    "INTC": "semis", "TXN": "semis", "AMAT": "semicap", "ORCL": "software",
    # memory cycle 2017-2018 (and semicap)
    "MU": "memory", "WDC": "storage/NAND", "STX": "storage", "LRCX": "semicap", "KLAC": "semicap",
    "000660.KS": "SK hynix (KRW)", "005930.KS": "Samsung Electronics (KRW)",
    # shale capex boom 2010-2016
    "XLE": "energy sector ETF", "XOP": "E&P ETF", "OIH": "oil services ETF", "CL=F": "WTI front-month future",
    "EOG": "shale E&P", "DVN": "shale E&P", "HAL": "oil services",
    # unleveraged ETFs, pre-2019 volatility regimes
    "QQQ": "Nasdaq-100 ETF", "SMH": "semiconductor ETF",
}
CURRENT_SYMS = ["QQQ", "SMH", "SPY", "COHR", "LITE", "FN", "AAOI", "CIEN", "ANET", "CRDO", "MRVL", "ALAB", "CLS",
                "NVDA", "AVGO", "MU", "TSM", "AMD", "PLTR", "^IRX"]
BASKETS = {
    "QQQ": ["QQQ"],
    "SMH": ["SMH"],
    "OPTICS_EW": ["COHR", "LITE", "FN", "AAOI", "CIEN"],
    "NETWORK_EW": ["ANET", "CRDO", "MRVL", "ALAB", "CLS"],
}
# Candidate 2x single-stock funds on AI names (kept only when Yahoo serves a fund-assets figure). L = +2.
SINGLE_2X = {
    "NVDL": "NVDA", "NVDU": "NVDA", "NVDX": "NVDA", "AVL": "AVGO", "AVGX": "AVGO", "AVGG": "AVGO",
    "MUU": "MU", "MULL": "MU", "TSMX": "TSM", "TSMU": "TSM", "AMDL": "AMD", "AMUU": "AMD",
    "PLTU": "PLTR", "PTIR": "PLTR", "MRVU": "MRVL", "CRDU": "CRDO", "ANEL": "ANET", "COHX": "COHR",
    "LITX": "LITE", "ALAU": "ALAB",
}

FRED_SERIES = {
    "A34DNO": "M3 new orders, nondefense communications equipment ($M, SA)",
    "A34DVS": "M3 shipments, nondefense communications equipment ($M, SA)",
    "A34DTI": "M3 total inventories, nondefense communications equipment ($M, SA)",
    "A34DUO": "M3 unfilled orders, nondefense communications equipment ($M, SA)",
    "A34SNO": "M3 new orders, computers and electronic products ($M, SA)",
    "A34SVS": "M3 shipments, computers and electronic products ($M, SA)",
    "A34STI": "M3 total inventories, computers and electronic products ($M, SA)",
    "IPG3342S": "Industrial production: communications equipment (index, SA)",
    "IPG3344S": "Industrial production: semiconductors and other electronic components (index, SA)",
    "DTB3": "3-month T-bill secondary market rate, discount basis (%)",
    "DGS3MO": "3-month Treasury constant maturity (%)",
    "DFF": "Effective federal funds rate (%)",
    "BAA10Y": "Moody's Baa corporate yield minus 10-year Treasury (%)",
    "BAMLH0A0HYM2": "ICE BofA US high yield OAS (%)",
}
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "2026/all?type=daily_treasury_bill_rates&field_tdr_date_value=2026&page&_format=csv")
TREASURY_PAGE = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?"
                 "type=daily_treasury_bill_rates&field_tdr_date_value=2026")

# SEC XBRL: hyperscaler capex and supplier inventories
HYPERSCALERS = ["MSFT", "GOOGL", "AMZN", "META", "ORCL"]
SUPPLIERS = ["NVDA", "AVGO", "MU", "ANET", "CSCO", "CIEN", "COHR", "LITE", "FN", "AAOI", "CRDO", "MRVL", "ALAB",
             "GLW", "APH", "CLS"]
CONCEPTS = {
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cogs": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"],
    "inventory": ["InventoryNet"],
    "grossprofit": ["GrossProfit"],      # GAAP gross margin; some filers (e.g. LITE after 2019) tag COGS ex-amortization
}

# ---------------------------------------------------------------------------------------------------------------
# Leverage assumptions (annual, decimal). r is read from the Treasury file at compute time.
# ---------------------------------------------------------------------------------------------------------------
S_BASE = 0.005           # financing spread over the T-bill rate (task spec for the synthetic funds); sensitivity below
S_GRID = [0.0, 0.005, 0.010, 0.020]
ER_LEV = 0.0095          # leveraged-fund expense ratio (task spec)
ER_1X = {"QQQ": 0.0018, "SMH": 0.0035, "OPTICS_EW": 0.0, "NETWORK_EW": 0.0}   # 1x vehicle; baskets held as stocks
ER_1X_SOURCE = ("QQQ 0.18%: Pensions & Investments ETF page, data as of 2026-12-10 "
                "(https://etf.pionline.com/fund/QQQ); SMH 0.35%: VanEck documents page as of 2026-10-09, "
                "seen via a search summary only; baskets held as stocks (no fund fee)")
SYNTH_SPREAD, SYNTH_FEE = 0.005, 0.0095

# Analog windows (all pre-2019)
BOOM = ("1995-01-03", "2000-03-10")
BUST = ("2000-03-10", "2002-10-09")
CAL_2000_02 = ("1999-12-31", "2002-12-31")       # base = last 1999 close, so the path covers calendar 2000-2002
ROUND_TRIP = ("1998-10-08", "2002-10-09")         # Oct-1998 low -> Oct-2002 low
MEM_2018 = ("2018-03-12", "2018-12-24")           # ^SOX 2018 high -> Christmas-Eve 2018 low (pre-2019)
LONG_RUN = {"^NDX": ("1986-01-02", "2018-12-31"), "^SOX": ("1994-05-04", "2018-12-31"),
            "^IXIC": ("1986-01-02", "2018-12-31"), "^GSPC": ("1986-01-02", "2018-12-31")}
# Scenario analog for each underlying of the leverage math (bear/bull from the analog basket, base from the index)
SCEN_ANALOG = {
    "QQQ": {"bull": ["^NDX"], "base": ["^NDX"], "bear": ["^NDX"]},
    "SMH": {"bull": ["^SOX"], "base": ["^SOX"], "bear": ["^SOX"]},
    "OPTICS_EW": {"bull": ["VIAV", "GLW"], "base": ["^SOX"], "bear": ["VIAV", "GLW", "CIEN"]},
    "NETWORK_EW": {"bull": ["CSCO"], "base": ["^SOX"], "bear": ["CSCO"]},
}


# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
def safe(sym: str) -> str:
    return sym.replace("^", "IDX_").replace("=", "_").replace("/", "_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_hi(first, last) -> bool:
    """True when the window [first, last] of PRICE dates touches 2019-01-02 .. 2026-11-27."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    return bool(first <= HO_END and last >= HO_START)


def _http_get(url: str, timeout: int = 60, tries: int = 3, agent: str | None = None) -> bytes:
    """GET through the system curl (it carries the session's proxy and CA settings; FRED's edge refuses Python
    clients). `agent` overrides curl's own User-Agent (SEC asks for a named client: a generic name is used)."""
    import subprocess
    last = None
    for k in range(tries):
        cmd = ["curl", "-sS", "-L", "--compressed", "--max-time", str(timeout), "-w", "\n%{http_code}", url]
        if agent:
            cmd[1:1] = ["-A", agent]
        p = subprocess.run(cmd, capture_output=True)
        body, _, code = p.stdout.rpartition(b"\n")
        if p.returncode == 0 and code.strip() == b"200":
            return body
        last = f"curl rc={p.returncode} http={code.strip().decode(errors='replace')} {p.stderr[-200:]!r}"
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


# ---------------------------------------------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------------------------------------------
def _yahoo_batch(syms: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    raw = yf.download(syms, start=start, end=end, auto_adjust=False, actions=False, group_by="ticker",
                      threads=False, progress=False)
    out = {}
    for s in syms:
        try:
            df = raw[s].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
        except KeyError:
            continue
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                "Adj Close": "adj_close", "Volume": "volume"})
        keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in df.columns]
        df = df[keep].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.index.name = "date"
        out[s] = df.reset_index()
    return out


def _guard_eastern_window() -> None:
    now = pd.Timestamp.now(tz="America/New_York")
    hm = now.hour * 60 + now.minute
    if 6 * 60 <= hm < 7 * 60 + 20 or 16 * 60 + 40 <= hm < 17 * 60 + 50:
        raise SystemExit(f"refusing to call Yahoo at {now:%H:%M} ET (production window)")


def download_yahoo(refresh: bool = False) -> dict:
    _guard_eastern_window()
    ANALOG_DIR.mkdir(parents=True, exist_ok=True)
    CURRENT_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    end_now = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    plans = [(ANALOG_DIR, sorted(ANALOG_SYMS), ANALOG_START, ANALOG_END_EXCL),
             (CURRENT_DIR, sorted(set(CURRENT_SYMS)), CURRENT_START, end_now)]
    for folder, syms, start, end in plans:
        todo = [s for s in syms if refresh or not (folder / f"{safe(s)}.parquet").exists()]
        for i in range(0, len(todo), 10):
            batch = todo[i:i + 10]
            got = {}
            for attempt in range(3):
                try:
                    got = _yahoo_batch(batch, start, end)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"  yahoo batch error {e!r}; retry", flush=True)
                    time.sleep(5 * (attempt + 1))
            for s in batch:
                df = got.get(s)
                if df is None or df.empty or df["close"].notna().sum() == 0:
                    log[f"{folder.name}/{s}"] = "no rows"
                    print(f"  {folder.name}/{s}: no rows", flush=True)
                    continue
                df = df[df["close"].notna()].copy()
                if folder is ANALOG_DIR:
                    assert df["date"].max() < pd.Timestamp(ANALOG_END_EXCL), s   # hygiene: nothing from 2019 on
                df.to_parquet(folder / f"{safe(s)}.parquet", index=False)
                log[f"{folder.name}/{s}"] = f"{len(df)} rows {df['date'].min().date()}..{df['date'].max().date()}"
                print(f"  {folder.name}/{s}: {log[f'{folder.name}/{s}']}", flush=True)
            time.sleep(1.5)
    return log


def download_fund_assets() -> dict:
    """Yahoo fund-assets snapshot for candidate 2x single-stock funds (descriptive input, date = retrieval time)."""
    _guard_eastern_window()
    import yfinance as yf
    out = {"_retrieved_utc": pd.Timestamp.now(tz="UTC").isoformat()}
    for f, u in SINGLE_2X.items():
        rec = {"underlying": u}
        try:
            info = yf.Ticker(f).info
            rec.update({k: info.get(k) for k in ["totalAssets", "netAssets", "longName", "fundFamily", "quoteType",
                                                  "netExpenseRatio", "annualReportExpenseRatio", "fundInceptionDate",
                                                  "regularMarketPrice"]})
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
        out[f] = rec
        time.sleep(0.8)
    (RAW / "fund_assets.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    return out


def download_fred() -> dict:
    FRED_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for sid in FRED_SERIES:
        b = _http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        (FRED_DIR / f"{sid}.csv").write_bytes(b)
        df = pd.read_csv(FRED_DIR / f"{sid}.csv")
        log[sid] = f"{len(df)} rows {df.iloc[0, 0]}..{df.iloc[-1, 0]}"
        print(f"  fred/{sid}: {log[sid]}", flush=True)
        time.sleep(0.5)
    b = _http_get(TREASURY_URL)
    (RAW / "treasury_bill_rates_2026.csv").write_bytes(b)
    log["treasury"] = pd.read_csv(RAW / "treasury_bill_rates_2026.csv").iloc[0, 0]
    print(f"  treasury bill rates: latest {log['treasury']}", flush=True)
    return log


# SEC central index keys (www.sec.gov refuses unnamed clients, so the ticker map is fixed here; every download is
# checked against the entityName the XBRL API returns, in xbrl())
CIK = {"MSFT": 789019, "GOOGL": 1652044, "AMZN": 1018724, "META": 1326801, "ORCL": 1341439, "NVDA": 1045810,
       "AVGO": 1730168, "MU": 723125, "ANET": 1596532, "CSCO": 858877, "CIEN": 936395, "COHR": 820318,
       "LITE": 1633978, "FN": 1408710, "AAOI": 1158114, "CRDO": 1807794, "MRVL": 1835632, "ALAB": 1736297,
       "GLW": 24741, "APH": 820313, "CLS": 1061026}


def download_sec() -> dict:
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    cik_of = dict(CIK)
    log = {}
    plan = [(t, "capex") for t in HYPERSCALERS] + [(t, m) for t in SUPPLIERS
                                                   for m in ("revenue", "cogs", "inventory", "grossprofit")]
    for t, metric in plan:
        cik = cik_of.get(t)
        if cik is None:
            log[f"{t}/{metric}"] = "no CIK"
            continue
        for concept in CONCEPTS[metric]:
            path = SEC_DIR / f"{t}_{concept}.json"
            if path.exists():
                continue
            url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json"
            try:
                b = _http_get(url, tries=1, agent=UA)
                path.write_bytes(b)
                log[f"{t}/{concept}"] = "ok"
            except RuntimeError as e:
                log[f"{t}/{concept}"] = str(e)[-40:]
            time.sleep(0.25)
        print(f"  sec {t}/{metric}: " + ", ".join(f"{c}:{log.get(f'{t}/{c}', 'cached')}"
                                                  for c in CONCEPTS[metric]), flush=True)
    return log


def download(refresh: bool = False, only: set | None = None) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    logp = RAW / "download_log.json"
    log = json.loads(logp.read_text()) if logp.exists() else {}
    log["utc_" + "_".join(sorted(only or []))] = pd.Timestamp.now(tz="UTC").isoformat()
    for name, fn in [("yahoo", lambda: download_yahoo(refresh)), ("fred", download_fred), ("sec", download_sec),
                     ("fund_assets", download_fund_assets)]:
        if only and name not in only:
            continue
        try:                                     # one failing source must not block the others
            log[name] = fn()
        except Exception as e:  # noqa: BLE001
            log[name] = f"FAILED: {e!r}"
            print(f"  {name}: FAILED {e!r}", flush=True)
    (RAW / "download_log.json").write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------------------------------------------
def load_bars(folder: Path, sym: str) -> pd.DataFrame | None:
    p = folder / f"{safe(sym)}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if folder == ANALOG_DIR:
        assert df.index.max() < pd.Timestamp(ANALOG_END_EXCL)
    return df


def load_fred(sid: str) -> pd.Series:
    df = pd.read_csv(FRED_DIR / f"{sid}.csv")
    df.columns = ["date", sid]
    df["date"] = pd.to_datetime(df["date"])
    s = pd.to_numeric(df[sid], errors="coerce")
    return pd.Series(s.values, index=df["date"], name=sid).dropna()


def tbill_bey(dates: pd.DatetimeIndex) -> pd.Series:
    """Daily T-bill rate as a decimal bond-equivalent yield: FRED DTB3 (discount basis) converted with
    BEY = 365 d / (360 - 91 d), carried forward to each date."""
    d = load_fred("DTB3") / 100.0
    bey = 365 * d / (360 - 91 * d)
    return bey.reindex(bey.index.union(dates)).ffill().reindex(dates)


def treasury_latest() -> dict:
    df = pd.read_csv(RAW / "treasury_bill_rates_2026.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    row = df.sort_values("Date").iloc[-1]
    return {"date": row["Date"].date().isoformat(),
            "13w_discount": float(row["13 WEEKS BANK DISCOUNT"]) / 100,
            "13w_coupon_equiv": float(row["13 WEEKS COUPON EQUIVALENT"]) / 100,
            "26w_coupon_equiv": float(row["26 WEEKS COUPON EQUIVALENT"]) / 100,
            "52w_coupon_equiv": float(row["52 WEEKS COUPON EQUIVALENT"]) / 100}


# ---------------------------------------------------------------------------------------------------------------
# 1. analog peaks and troughs (pre-2019, clean)
# ---------------------------------------------------------------------------------------------------------------
def analog_peaks() -> pd.DataFrame:
    rows = []
    cycles = [
        # cycle, peak search window, trough search end, run-up base date
        ("telecom_2000", ("1998-01-01", "2001-06-30"), "2003-12-31", "1995-01-03"),
        ("memory_2018", ("2017-06-01", "2018-10-31"), "2018-12-31", "2016-06-01"),
        ("shale_2014", ("2013-06-01", "2015-06-30"), "2016-12-31", "2010-01-04"),
    ]
    members = {
        "telecom_2000": ["^IXIC", "^NDX", "^SOX", "^GSPC", "CSCO", "CIEN", "GLW", "VIAV", "NOK", "ERIC", "QCOM",
                         "MSI", "T", "VZ", "INTC", "TXN", "AMAT", "ORCL", "MU"],
        "memory_2018": ["^SOX", "MU", "WDC", "STX", "LRCX", "AMAT", "KLAC", "000660.KS", "005930.KS", "SMH",
                        "^NDX"],
        "shale_2014": ["XLE", "XOP", "OIH", "CL=F", "EOG", "DVN", "HAL", "^GSPC"],
    }
    for cyc, (p0, p1), t_end, base in cycles:
        for sym in members[cyc]:
            df = load_bars(ANALOG_DIR, sym)
            if df is None:
                rows.append({"cycle": cyc, "symbol": sym, "status": "no Yahoo history"})
                continue
            c = df["close"]
            w = c.loc[p0:p1]
            if w.empty:
                rows.append({"cycle": cyc, "symbol": sym, "status": "no bars in peak window"})
                continue
            pk_d, pk = w.idxmax(), float(w.max())
            after = c.loc[pk_d:t_end]
            tr_d, tr = after.idxmin(), float(after.min())
            b = c.loc[:base]
            base_px = float(b.iloc[-1]) if len(b) else float(c.iloc[0])
            base_d = b.index[-1] if len(b) else c.index[0]
            rows.append({
                "cycle": cyc, "symbol": sym, "what": ANALOG_SYMS.get(sym, ""), "status": "ok",
                "first_bar": c.index[0].date(), "runup_base_date": base_d.date(),
                "runup_base_to_peak": pk / base_px - 1, "peak_date": pk_d.date(), "peak_close": pk,
                "trough_date": tr_d.date(), "trough_close": tr, "peak_to_trough": tr / pk - 1,
                "months_peak_to_trough": (tr_d - pk_d).days / 30.4375,
                "holdout_informed": is_hi(c.index[0], tr_d),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# 2. synthetic daily-reset funds on pre-2019 bars (buy and hold only)
# ---------------------------------------------------------------------------------------------------------------
def synth_path(px: pd.Series, L: float, spread: float = SYNTH_SPREAD, fee: float = SYNTH_FEE) -> pd.Series:
    """NAV of a daily-reset L-times fund built from the underlying's own daily closes:
    R_L,t = L R_t - (L - 1)(r_{t-1} + spread) dt - fee dt, dt = calendar days / 365, r = T-bill BEY of the prior day.
    For L = 1 the same costs are NOT charged (the 1x is the index itself)."""
    px = px.dropna()
    ret = px.pct_change().dropna()
    dt = pd.Series(px.index, index=px.index).diff().dt.days.reindex(ret.index) / 365.0
    r_prev = tbill_bey(px.index).shift(1).reindex(ret.index).ffill()
    if L == 1:
        rl = ret
    else:
        rl = L * ret - (L - 1) * (r_prev + spread) * dt - fee * dt
    rl = rl.clip(lower=-1.0)                                    # a fund cannot lose more than its NAV
    nav = (1 + rl).cumprod()
    return pd.concat([pd.Series([1.0], index=[px.index[0]]), nav])


def synthetic() -> pd.DataFrame:
    rows = []
    specs = []
    for sym in ["^IXIC", "^NDX", "^SOX", "^GSPC"]:
        specs += [(sym, "calendar_2000_2002", *CAL_2000_02), (sym, "boom_peak_to_bust_trough", None, None),
                  (sym, "round_trip_1998_2002", *ROUND_TRIP), (sym, "boom_1995_to_peak", BOOM[0], None)]
    specs += [("^SOX", "memory_2018_downleg", *MEM_2018), ("MU", "memory_2018_downleg", None, None)]
    for sym, label, a, b in specs:
        df = load_bars(ANALOG_DIR, sym)
        if df is None:
            continue
        px = df["adj_close"] if sym in ("MU",) else df["close"]
        if label == "boom_peak_to_bust_trough":
            pk = px.loc["1999-06-01":"2000-12-31"].idxmax()
            tr = px.loc[pk:"2003-06-30"].idxmin()
            a, b = pk, tr
        if label == "boom_1995_to_peak":
            b = px.loc["1999-06-01":"2000-12-31"].idxmax()
        if sym == "MU" and label == "memory_2018_downleg":
            a = px.loc["2018-01-01":"2018-10-31"].idxmax()
            b = px.loc[a:"2018-12-31"].idxmin()
        seg = px.loc[a:b]
        lr = np.log(seg).diff().dropna()
        sr = seg.pct_change().dropna()
        yrs = (seg.index[-1] - seg.index[0]).days / 365.25
        mu = float(sr.mean() * TD)
        sig = float(sr.std(ddof=1) * math.sqrt(TD))
        rbar = float(tbill_bey(seg.index).mean())
        for L in (1, 2, 3):
            nav = synth_path(seg, L)
            dd = nav / nav.cummax() - 1
            g_real = math.log(nav.iloc[-1]) / yrs if nav.iloc[-1] > 0 else -np.inf
            cost = 0.0 if L == 1 else (L - 1) * SYNTH_SPREAD + SYNTH_FEE
            g_formula = rbar + L * (mu - rbar) - L ** 2 * sig ** 2 / 2 - cost
            rows.append({
                "symbol": sym, "window": label, "start": seg.index[0].date(), "end": seg.index[-1].date(),
                "years": yrs, "L": L, "total_return": nav.iloc[-1] - 1, "max_drawdown": float(dd.min()),
                "min_nav": float(nav.min()), "underlying_mu_arith": mu, "underlying_sigma": sig,
                "underlying_log_growth": float(lr.sum() / yrs), "tbill_mean": rbar,
                "log_growth_realized": g_real, "log_growth_formula": g_formula,
                "formula_gap": g_real - g_formula,
                "nav_vs_L_times_index_return": (nav.iloc[-1] - 1) - L * (seg.iloc[-1] / seg.iloc[0] - 1),
                "synthetic": L != 1, "holdout_informed": False,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# 3. Census M3 communications equipment: the 2000 turn and today
# ---------------------------------------------------------------------------------------------------------------
STOCK_PEAKS_FROM = ["^IXIC", "^NDX", "^SOX", "CSCO", "VIAV", "CIEN", "GLW", "NOK", "ERIC"]


def m3() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = {sid: load_fred(sid) for sid in ["A34DNO", "A34DVS", "A34DTI", "A34DUO", "A34SNO", "A34SVS", "A34STI",
                                         "IPG3342S", "IPG3344S"]}
    m = pd.DataFrame(s).sort_index()
    m["no_3m"] = m["A34DNO"].rolling(3).mean()
    m["vs_3m"] = m["A34DVS"].rolling(3).mean()
    m["btb_3m"] = m["no_3m"] / m["vs_3m"]
    m["is_ratio"] = m["A34DTI"] / m["A34DVS"]
    m["no_yoy_3m"] = m["no_3m"] / m["no_3m"].shift(12) - 1
    m["vs_yoy_3m"] = m["vs_3m"] / m["vs_3m"].shift(12) - 1
    m["ti_yoy"] = m["A34DTI"] / m["A34DTI"].shift(12) - 1
    m["uo_yoy"] = m["A34DUO"] / m["A34DUO"].shift(12) - 1
    m["ip_comm_yoy"] = m["IPG3342S"] / m["IPG3342S"].shift(12) - 1
    m["ip_semi_yoy"] = m["IPG3344S"] / m["IPG3344S"].shift(12) - 1
    m["cep_no_yoy_3m"] = m["A34SNO"].rolling(3).mean() / m["A34SNO"].rolling(3).mean().shift(12) - 1
    m["cep_btb_3m"] = m["A34SNO"].rolling(3).mean() / m["A34SVS"].rolling(3).mean()

    w = m.loc["1997-01-01":"2003-12-31"]
    ev = []

    def add(name, date, value, note=""):
        ev.append({"block": "turn_2000", "event": name, "date": pd.Timestamp(date).date() if date is not None
                   else None, "value": value, "note": note})

    add("new orders (3m avg) growth peak (2nd derivative turns)", w["no_yoy_3m"].idxmax(), w["no_yoy_3m"].max(),
        "YoY growth of the 3-month average")
    add("new orders (3m avg) level peak", w["no_3m"].idxmax(), w["no_3m"].max(), "$M per month")
    add("new orders (monthly) level peak", w["A34DNO"].idxmax(), w["A34DNO"].max(), "$M")
    after = w.loc[w["no_3m"].idxmax():]
    add("new orders (3m avg) trough after peak", after["no_3m"].idxmin(), after["no_3m"].min() / w["no_3m"].max() - 1,
        "change from the level peak")
    add("shipments (3m avg) level peak", w["vs_3m"].idxmax(), w["vs_3m"].max(), "$M per month")
    after_s = w.loc[w["vs_3m"].idxmax():]
    add("shipments (3m avg) trough after peak", after_s["vs_3m"].idxmin(),
        after_s["vs_3m"].min() / w["vs_3m"].max() - 1, "change from the level peak")
    b = w.loc["1999-06-01":, "btb_3m"]
    first_below = b[b < 1.0].index.min()
    add("book-to-bill (3m) first below 1.00", first_below, float(b.loc[first_below]) if first_below is not None
        else None)
    add("book-to-bill (3m) low", w["btb_3m"].idxmin(), w["btb_3m"].min())
    add("inventories level peak", w["A34DTI"].idxmax(), w["A34DTI"].max(), "$M")
    add("inventory/shipments peak", w["is_ratio"].idxmax(), w["is_ratio"].max(), "months of shipments")
    pre = m.loc["1997-01-01":"1999-12-31", "is_ratio"].mean()
    add("inventory/shipments 1997-1999 mean", None, pre)
    add("unfilled orders level peak", w["A34DUO"].idxmax(), w["A34DUO"].max(), "$M")
    add("industrial production, comm equipment: peak", w["IPG3342S"].idxmax(), w["IPG3342S"].max())
    ipa = w.loc[w["IPG3342S"].idxmax():, "IPG3342S"]
    add("industrial production, comm equipment: trough after peak", ipa.idxmin(),
        ipa.min() / w["IPG3342S"].max() - 1, "change from peak")

    # lead/lag of stock peaks vs the order-growth peak and the order-level peak
    g_pk, l_pk = w["no_yoy_3m"].idxmax(), w["no_3m"].idxmax()
    for sym in STOCK_PEAKS_FROM:
        df = load_bars(ANALOG_DIR, sym)
        if df is None:
            continue
        c = df["close"].loc["1998-01-01":"2001-06-30"]
        pk = c.idxmax()
        ev.append({"block": "stock_peak_vs_orders", "event": f"{sym} price peak", "date": pk.date(),
                   "value": (pk - l_pk).days / 30.4375,
                   "note": f"months after the orders level peak (negative = before); "
                           f"{(pk - g_pk).days / 30.4375:+.1f} months vs the orders growth peak"})

    # today's readings (latest month) and the same months a year earlier
    last = m.dropna(subset=["A34DNO"]).index.max()
    cur = m.loc[last]
    for col, what in [("btb_3m", "book-to-bill (3m), nondefense comm equipment"),
                      ("no_yoy_3m", "new orders YoY (3m avg)"), ("vs_yoy_3m", "shipments YoY (3m avg)"),
                      ("is_ratio", "inventory/shipments (months)"), ("ti_yoy", "inventories YoY"),
                      ("uo_yoy", "unfilled orders YoY"), ("cep_no_yoy_3m", "computers+electronics new orders YoY (3m)"),
                      ("cep_btb_3m", "computers+electronics book-to-bill (3m)")]:
        prev = m[col].shift(12).loc[last]
        ev.append({"block": "current", "event": what, "date": last.date(), "value": float(cur[col]),
                   "note": f"12 months earlier {prev:.4f}"})
    lr = m.loc["1992-01-01":"2018-12-31", "cep_btb_3m"].dropna()
    ev.append({"block": "current", "event": "computers+electronics book-to-bill (3m): 1992-2018 mean (level reference)",
               "date": None, "value": float(lr.mean()),
               "note": f"min {lr.min():.3f}, max {lr.max():.3f}; the level sits below 1.00 in normal times, "
                       "so only changes against its own history are read"})
    # the Federal Reserve path around the 2000 peak and now (FRED DFF, monthly averages)
    dff = load_fred("DFF")
    mm = dff.resample("ME").mean()
    w = mm.loc["1999-01-01":"2001-12-31"].dropna()
    hi_m = w.idxmax()
    lo_m = w.loc[:hi_m].idxmin()
    ev.append({"block": "fed_path", "event": "2000_cycle: fed funds monthly-average low before the high",
               "date": lo_m.date(), "value": float(w[lo_m]) / 100, "note": "FRED DFF, % -> decimal"})
    ev.append({"block": "fed_path", "event": "2000_cycle: fed funds monthly-average high", "date": hi_m.date(),
               "value": float(w[hi_m]) / 100,
               "note": f"rise {float(w[hi_m] - w[lo_m]):+.2f} percentage points from the low"})
    ev.append({"block": "fed_path", "event": "2000_cycle: monthly average in December 2001", "date": w.index[-1].date(),
               "value": float(w.iloc[-1]) / 100, "note": "after the 2001 cuts"})
    w = mm.loc["2025-01-01":].dropna()
    lo_m = w.idxmin()
    d_last = dff.dropna().index[-1]
    ev.append({"block": "fed_path", "event": "now: fed funds monthly-average low since 2025-01", "date": lo_m.date(),
               "value": float(w[lo_m]) / 100, "note": f"2025-01 average {float(w.iloc[0]):.2f}%"})
    ev.append({"block": "fed_path", "event": "now: latest daily effective fed funds", "date": d_last.date(),
               "value": float(dff[d_last]) / 100,
               "note": f"{float(dff[d_last] - w[lo_m]):+.2f} percentage points vs the low monthly average"})
    x = dff.loc["2025-01-01":].dropna()
    for d, v in x[x.diff().abs() >= 0.15].items():         # step changes in the daily effective rate (policy moves)
        ev.append({"block": "fed_path", "event": "now: step change in the daily effective fed funds rate",
                   "date": d.date(), "value": float(v) / 100,
                   "note": f"{float(x.diff()[d]):+.2f} percentage points vs the prior day"})
    ev.append({"block": "fed_path", "event": "2000_cycle: fed funds monthly average in the month of the ^IXIC peak",
               "date": pd.Timestamp("2000-03-31").date(), "value": float(mm.loc["2000-03"].iloc[0]) / 100,
               "note": "Nasdaq Composite peaked 2000-03-10"})
    ipl = m.dropna(subset=["IPG3342S"]).index.max()
    for col, what in [("ip_comm_yoy", "industrial production comm equipment YoY"),
                      ("ip_semi_yoy", "industrial production semis YoY")]:
        ev.append({"block": "current", "event": what, "date": ipl.date(), "value": float(m.loc[ipl, col]),
                   "note": ""})
    ev = pd.DataFrame(ev)
    ev["holdout_informed"] = False                 # not prices
    keep = ["A34DNO", "A34DVS", "A34DTI", "A34DUO", "no_3m", "vs_3m", "btb_3m", "is_ratio", "no_yoy_3m", "vs_yoy_3m",
            "ti_yoy", "uo_yoy", "IPG3342S", "ip_comm_yoy", "IPG3344S", "ip_semi_yoy", "A34SNO", "A34SVS",
            "cep_no_yoy_3m", "cep_btb_3m"]
    monthly = m.loc["1995-01-01":, keep].reset_index().rename(columns={"index": "month"})
    return ev, monthly


# ---------------------------------------------------------------------------------------------------------------
# 4. SEC XBRL quarterly series
# ---------------------------------------------------------------------------------------------------------------
def _facts(t: str, concept: str) -> pd.DataFrame:
    p = SEC_DIR / f"{t}_{concept}.json"
    if not p.exists():
        return pd.DataFrame()
    j = json.loads(p.read_text())
    units = j.get("units", {})
    recs = units.get("USD", [])
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df = df[df["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "40-F", "6-K"])].copy()
    df["end"] = pd.to_datetime(df["end"])
    if "start" in df.columns:
        df["start"] = pd.to_datetime(df["start"])
    df["filed"] = pd.to_datetime(df["filed"])
    df["concept"] = concept
    return df


def _quarterly_flow(df: pd.DataFrame) -> pd.Series:
    """3-month values by quarter end from 10-Q/10-K facts: direct 3-month facts, else YTD differences."""
    if df.empty or "start" not in df.columns:
        return pd.Series(dtype=float)
    df = df.dropna(subset=["start"]).sort_values("filed").drop_duplicates(["start", "end"], keep="last")
    df["days"] = (df["end"] - df["start"]).dt.days
    val = {(r.start, r.end): float(r.val) for r in df.itertuples()}
    q = {}
    for r in df.itertuples():
        if 80 <= r.days <= 100:
            q[r.end] = float(r.val)
    for r in df.sort_values("days").itertuples():
        if r.end in q or r.days <= 100:
            continue
        prev = [(e, v) for (s, e), v in val.items() if s == r.start and 80 <= (r.end - e).days <= 100]
        if prev:
            e, v = max(prev)
            q[r.end] = float(r.val) - v
    return pd.Series(q).sort_index()


def _instant(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    d = df.sort_values("filed").drop_duplicates(["end"], keep="last")
    if "start" in d.columns:
        d = d[d["start"].isna()]
    return pd.Series(d["val"].astype(float).values, index=d["end"]).sort_index()


def _best(t: str, metric: str, flow: bool) -> tuple[pd.Series, str]:
    best, name = pd.Series(dtype=float), ""
    for concept in CONCEPTS[metric]:
        s = _quarterly_flow(_facts(t, concept)) if flow else _instant(_facts(t, concept))
        if s.empty:
            continue
        if best.empty or s.index.max() > best.index.max():
            if not best.empty:                       # keep older history from the previous concept
                s = s.combine_first(best)
            best, name = s, concept
        else:
            best = best.combine_first(s)
    return best, name


def xbrl() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for t in HYPERSCALERS:
        s, c = _best(t, "capex", True)
        for d, v in s.items():
            rows.append({"ticker": t, "metric": "capex", "concept": c, "quarter_end": d.date(), "value": v})
    for t in SUPPLIERS:
        for metric in ("revenue", "cogs", "grossprofit"):
            s, c = _best(t, metric, True)
            for d, v in s.items():
                rows.append({"ticker": t, "metric": metric, "concept": c, "quarter_end": d.date(), "value": v})
        s, c = _best(t, "inventory", False)
        for d, v in s.items():
            rows.append({"ticker": t, "metric": "inventory", "concept": c, "quarter_end": d.date(), "value": v})
    q = pd.DataFrame(rows)
    if q.empty:
        return q, q
    entity = {}                                          # check the fixed CIK map against the filer's own name
    for f in SEC_DIR.glob("*.json"):
        t = f.name.split("_", 1)[0]
        if t not in entity:
            try:
                entity[t] = json.loads(f.read_text()).get("entityName")
            except (json.JSONDecodeError, OSError):
                pass
    q["entity"] = q["ticker"].map(entity)
    q["quarter_end"] = pd.to_datetime(q["quarter_end"])
    sig = []
    # hyperscaler capex: YoY growth and its change (second derivative), per company and for the calendar-aligned four
    for t in HYPERSCALERS:
        s = q[(q.ticker == t) & (q.metric == "capex")].set_index("quarter_end")["value"].sort_index()
        s = s[s.index >= "2021-01-01"]
        yoy = s / s.shift(4) - 1
        for d in s.index[-8:]:
            sig.append({"block": "capex", "ticker": t, "quarter_end": d.date(), "value_usd_bn": s[d] / 1e9,
                        "yoy": yoy.get(d), "yoy_change_vs_prior_q": yoy.get(d) - yoy.shift(1).get(d)
                        if d in yoy.index else None})
    cal4 = q[(q.metric == "capex") & (q.ticker.isin(["MSFT", "GOOGL", "AMZN", "META"]))].copy()
    cal4["cq"] = cal4["quarter_end"].dt.to_period("Q")
    agg = cal4.groupby("cq").agg(value=("value", "sum"), n=("ticker", "nunique"))
    agg = agg[agg["n"] == 4]["value"]
    yoy = agg / agg.shift(4) - 1
    for p in agg.index[-10:]:
        sig.append({"block": "capex", "ticker": "BIG4 (MSFT+GOOGL+AMZN+META)", "quarter_end": str(p),
                    "value_usd_bn": agg[p] / 1e9, "yoy": yoy.get(p),
                    "yoy_change_vs_prior_q": (yoy.get(p) - yoy.shift(1).get(p)) if p in yoy.index else None})
    # suppliers: days of inventory, inventory growth vs revenue growth
    for t in SUPPLIERS:
        sub = q[q.ticker == t].pivot_table(index="quarter_end", columns="metric", values="value", aggfunc="last")
        if not {"inventory", "cogs", "revenue"} <= set(sub.columns):
            sig.append({"block": "supplier", "ticker": t, "note": "missing XBRL series: " +
                        ",".join(sorted({"inventory", "cogs", "revenue"} - set(sub.columns)))})
            continue
        sub = sub.sort_index()
        if "grossprofit" in sub.columns:                 # GAAP cost of sales = revenue - gross profit where filed
            gp_cogs = sub["revenue"] - sub["grossprofit"]
            sub["cogs_method"] = np.where(gp_cogs.notna(), "revenue-GrossProfit", "COGS tag")
            sub["cogs"] = gp_cogs.combine_first(sub["cogs"])
        else:
            sub["cogs_method"] = "COGS tag"
        sub = sub.dropna(subset=["inventory", "cogs", "revenue"])
        sub = sub[sub.index >= "2015-01-01"]
        if sub.empty or sub.index.max() < pd.Timestamp("2025-12-31"):
            sig.append({"block": "supplier", "ticker": t, "note": "stale: latest joined quarter " +
                        (str(sub.index.max().date()) if not sub.empty else "none")})
            continue
        sub["dio"] = sub["inventory"] / sub["cogs"] * 91.25
        sub["inv_yoy"] = sub["inventory"] / sub["inventory"].shift(4) - 1
        sub["rev_yoy"] = sub["revenue"] / sub["revenue"].shift(4) - 1
        sub["gm"] = 1 - sub["cogs"] / sub["revenue"]
        for d in sub.index[-6:]:
            r = sub.loc[d]
            sig.append({"block": "supplier", "ticker": t, "quarter_end": d.date(), "revenue_usd_m": r["revenue"] / 1e6,
                        "inventory_usd_m": r["inventory"] / 1e6, "dio_days": r["dio"], "gross_margin": r["gm"],
                        "inv_yoy": r["inv_yoy"], "rev_yoy": r["rev_yoy"],
                        "inv_minus_rev_yoy": r["inv_yoy"] - r["rev_yoy"], "note": r["cogs_method"]})
    # Micron in the 2017-2019 memory cycle (fundamentals; the matching price peak is pre-2019 and clean)
    sub = q[q.ticker == "MU"].pivot_table(index="quarter_end", columns="metric", values="value", aggfunc="last")
    sub = sub.sort_index().loc["2016-06-01":"2020-12-31"].dropna(subset=["revenue"])
    if not sub.empty:
        sub["gm"] = 1 - sub["cogs"] / sub["revenue"]
        sub["dio"] = sub["inventory"] / sub["cogs"] * 91.25
        for d, r in sub.iterrows():
            sig.append({"block": "mu_2017_2019", "ticker": "MU", "quarter_end": d.date(),
                        "revenue_usd_m": r["revenue"] / 1e6, "gross_margin": r["gm"], "dio_days": r["dio"],
                        "inventory_usd_m": r["inventory"] / 1e6})
    for t in ("MU", "NVDA"):
        sub = q[q.ticker == t].pivot_table(index="quarter_end", columns="metric", values="value", aggfunc="last")
        sub = sub.sort_index()
        if "grossprofit" in sub.columns:
            sub["cogs"] = (sub["revenue"] - sub["grossprofit"]).combine_first(sub["cogs"])
        sub = sub.loc["2020-09-01":"2024-03-31"].dropna(subset=["revenue", "cogs"])
        for d, r in sub.iterrows():
            sig.append({"block": "semi_2021_2023", "ticker": t, "quarter_end": d.date(),
                        "revenue_usd_m": r["revenue"] / 1e6, "gross_margin": 1 - r["cogs"] / r["revenue"],
                        "dio_days": (r["inventory"] / r["cogs"] * 91.25) if pd.notna(r.get("inventory")) else None,
                        "inventory_usd_m": r.get("inventory", float("nan")) / 1e6})
    # peak-to-trough of revenue, gross margin and inventory days in the two past chip downturns (fundamentals)
    for t, a, b in [("MU", "2017-06-01", "2020-06-30"), ("MU", "2021-06-01", "2024-03-31"),
                    ("NVDA", "2021-06-01", "2023-06-30")]:
        sub = q[q.ticker == t].pivot_table(index="quarter_end", columns="metric", values="value", aggfunc="last")
        sub = sub.sort_index()
        if "grossprofit" in sub.columns:
            sub["cogs"] = (sub["revenue"] - sub["grossprofit"]).combine_first(sub["cogs"])
        sub = sub.loc[a:b].dropna(subset=["revenue", "cogs", "inventory"])
        if sub.empty:
            continue
        gm = 1 - sub["cogs"] / sub["revenue"]
        dio = sub["inventory"] / sub["cogs"] * 91.25
        pk = sub["revenue"].idxmax()
        tr = sub.loc[pk:, "revenue"].idxmin()
        sig.append({"block": "cycle_summary", "ticker": t, "quarter_end": pk.date(),
                    "revenue_usd_m": sub.loc[pk, "revenue"] / 1e6,
                    "note": f"window {a}..{b}: revenue peak {pk.date()} -> trough {tr.date()} "
                            f"({sub.loc[tr, 'revenue'] / sub.loc[pk, 'revenue'] - 1:+.3f}); "
                            f"gross margin max {gm.max():.3f} ({gm.idxmax().date()}) -> min after it "
                            f"{gm.loc[gm.idxmax():].min():.3f} ({gm.loc[gm.idxmax():].idxmin().date()}); "
                            f"DIO min {dio.min():.0f} ({dio.idxmin().date()}) -> max after it "
                            f"{dio.loc[dio.idxmin():].max():.0f} ({dio.loc[dio.idxmin():].idxmax().date()})"})
    sig = pd.DataFrame(sig)
    sig["entity"] = sig["ticker"].map(entity)
    sig["holdout_informed"] = False                      # fundamentals, not prices
    q["quarter_end"] = q["quarter_end"].dt.date
    return q, sig


# ---------------------------------------------------------------------------------------------------------------
# 5. realized volatility
# ---------------------------------------------------------------------------------------------------------------
def _basket_returns(folder: Path, members: list[str]) -> pd.Series:
    rets = {}
    for t in members:
        df = load_bars(folder, t)
        if df is None:
            raise FileNotFoundError(t)
        rets[t] = df["adj_close"].pct_change()
    r = pd.DataFrame(rets).dropna(how="any")             # equal weight, rebalanced daily, all members present
    return np.log1p(r.mean(axis=1))


def _chi2_ci(sig: float, n: int, q: float = 0.90) -> tuple[float, float]:
    from scipy import stats
    a = (1 - q) / 2
    lo = sig * math.sqrt((n - 1) / stats.chi2.ppf(1 - a, n - 1))
    hi = sig * math.sqrt((n - 1) / stats.chi2.ppf(a, n - 1))
    return lo, hi


def vol_table() -> tuple[pd.DataFrame, dict]:
    rows = []
    sig_ref = {}
    for name, members in BASKETS.items():
        lr = _basket_returns(CURRENT_DIR, members).dropna()
        last = lr.index.max()
        live = lr[lr.index > HO_END]
        for label, seg, hi in [("live_after_2026-11-27", live, False), ("63_sessions", lr.iloc[-63:], True),
                               ("252_sessions", lr.iloc[-252:], True)]:
            n = len(seg)
            s = float(seg.std(ddof=1) * math.sqrt(TD))
            lo, up = _chi2_ci(s, n)
            rows.append({"underlying": name, "members": "+".join(members), "window": label,
                         "first_return_date": seg.index.min().date(), "last_date": last.date(), "n_returns": n,
                         "sigma": s, "sigma_ci90_lo": lo, "sigma_ci90_hi": up,
                         "holdout_informed": hi,
                         "note": "live returns only; base price is the 2026-11-27 close" if not hi else
                         "uses prices inside the holdout"})
            sig_ref[(name, label)] = s
        # EWMA(0.94) as of the last date [HI: weights reach into the holdout]
        ew = float(np.sqrt((lr ** 2).ewm(alpha=0.06, adjust=False).mean().iloc[-1] * TD))
        rows.append({"underlying": name, "members": "+".join(members), "window": "ewma_0.94",
                     "first_return_date": lr.index.min().date(), "last_date": last.date(), "n_returns": len(lr),
                     "sigma": ew, "holdout_informed": True, "note": "RiskMetrics EWMA, lambda 0.94"})
    # correlations among the four, 252 sessions [HI] and live
    allr = pd.DataFrame({n: _basket_returns(CURRENT_DIR, m) for n, m in BASKETS.items()}).dropna()
    for label, seg, hi in [("252_sessions", allr.iloc[-252:], True), ("live_after_2026-11-27",
                                                                    allr[allr.index > HO_END], False)]:
        c = seg.corr()
        for a in c.index:
            for b in c.columns:
                if a < b:
                    rows.append({"underlying": f"corr {a}~{b}", "window": label, "n_returns": len(seg),
                                 "sigma": float(c.loc[a, b]), "holdout_informed": hi,
                                 "note": "correlation of daily log returns (column sigma holds rho)"})
    # pre-2019 regimes (clean): index proxies and the analog optics basket
    regimes = {"long_run": None, "calm_1995_1997": ("1995-01-03", "1997-12-31"),
               "bust_2000-03_2002-10": BUST, "gfc_2008-09_2009-03": ("2008-09-01", "2009-03-31"),
               "calm_2017": ("2017-01-03", "2017-12-29"), "q4_2018": ("2018-10-01", "2018-12-31")}
    for sym in ["^NDX", "^SOX", "QQQ", "SMH", "^GSPC"]:
        df = load_bars(ANALOG_DIR, sym)
        if df is None:
            continue
        lr = np.log(df["adj_close"]).diff().dropna()
        for lab, win in regimes.items():
            seg = lr if win is None else lr.loc[win[0]:win[1]]
            if len(seg) < 20:
                continue
            rows.append({"underlying": sym, "window": f"pre2019_{lab}", "first_return_date": seg.index.min().date(),
                         "last_date": seg.index.max().date(), "n_returns": len(seg),
                         "sigma": float(seg.std(ddof=1) * math.sqrt(TD)), "holdout_informed": False})
        rv = lr.rolling(63).std() * math.sqrt(TD)
        rows.append({"underlying": sym, "window": "pre2019_rolling63_median", "n_returns": int(rv.notna().sum()),
                     "sigma": float(rv.median()), "holdout_informed": False})
        rows.append({"underlying": sym, "window": "pre2019_rolling63_p90", "n_returns": int(rv.notna().sum()),
                     "sigma": float(rv.quantile(0.9)), "holdout_informed": False})
        rows.append({"underlying": sym, "window": "pre2019_rolling63_max", "n_returns": int(rv.notna().sum()),
                     "sigma": float(rv.max()), "last_date": rv.idxmax().date(), "holdout_informed": False})
    for nm, mem in [("ANALOG_OPTICS_EW(VIAV,GLW,CIEN)", ["VIAV", "GLW", "CIEN"]),
                    ("ANALOG_NETWORK(CSCO)", ["CSCO"])]:
        lr = _basket_returns(ANALOG_DIR, mem)
        for lab, win in [("calm_1997-02_1998-12", ("1997-02-10", "1998-12-31")), ("bust_2000-03_2002-10", BUST)]:
            seg = lr.loc[win[0]:win[1]]
            rows.append({"underlying": nm, "window": f"pre2019_{lab}", "first_return_date": seg.index.min().date(),
                         "last_date": seg.index.max().date(), "n_returns": len(seg),
                         "sigma": float(seg.std(ddof=1) * math.sqrt(TD)), "holdout_informed": False})
    return pd.DataFrame(rows), sig_ref


# ---------------------------------------------------------------------------------------------------------------
# 6. leverage math
# ---------------------------------------------------------------------------------------------------------------
def g_fund(L: float, mu: float, sig: float, r: float, s: float, er_lev: float, er_1: float) -> float:
    """Log growth per year of wealth held fully in a daily-reset L fund (L > 1), or a fraction L <= 1 of the 1x
    vehicle with the rest in T-bills: g = r + L(mu - r) - L^2 sigma^2 / 2 - costs."""
    if L <= 1:
        return r + L * (mu - r) - L ** 2 * sig ** 2 / 2 - L * er_1
    return r + L * (mu - r) - L ** 2 * sig ** 2 / 2 - (L - 1) * s - er_lev


def hurdle_mu(L: float, sig: float, r: float, s: float, er_lev: float, er_1: float, L0: float = 1.0) -> float:
    """Arithmetic drift above which a fully invested L fund out-grows a fully invested L0 (L0 = 1: the 1x vehicle):
    mu - r - s > (L + L0) sigma^2 / 2 + (fee_L - fee_L0) / (L - L0)."""
    fee_L = er_lev
    fee_0 = er_1 if L0 == 1 else er_lev
    # g(L) - g(L0) = (L - L0)(mu - r) - (L^2 - L0^2) sig^2/2 - ((L-1) - (L0-1)) s - (fee_L - fee_0) = 0
    return r + ((L - L0) * s + fee_L - fee_0) / (L - L0) + (L + L0) * sig ** 2 / 2


def kelly_L(mu: float, sig: float, r: float, s: float) -> float:
    """The task's Kelly leverage (mu - r - s) / sigma^2 (the spread charged on every unit, the approximation used
    throughout the track)."""
    return (mu - r - s) / sig ** 2


def kelly_opt(mu: float, sig: float, r: float, s: float, er_lev: float, er_1: float, cap: float = 3.0) -> tuple:
    """Best effective leverage in [0, cap] under the piecewise costs of g_fund (grid search, 0.01 steps)."""
    grid = np.round(np.arange(0, cap + 1e-9, 0.01), 2)
    gs = np.array([g_fund(L, mu, sig, r, s, er_lev, er_1) for L in grid])
    k = int(np.argmax(gs))
    return float(grid[k]), float(gs[k])


def scenario_drifts() -> pd.DataFrame:
    """Annualized arithmetic drift (mean simple daily return x 252) and volatility of each analog in each phase."""
    rows = []
    phases = {"bull": BOOM, "bear": BUST}
    for und, spec in SCEN_ANALOG.items():
        for scen in ("bear", "base", "bull"):
            syms = spec[scen]
            if scen == "base":
                sym = syms[0]
                win = LONG_RUN[sym]
                df = load_bars(ANALOG_DIR, sym)
                sr = df["close"].pct_change().loc[win[0]:win[1]].dropna()
            else:
                win = phases[scen]
                if len(syms) == 1:
                    df = load_bars(ANALOG_DIR, syms[0])
                    col = "close" if syms[0].startswith("^") else "adj_close"
                    sr = df[col].pct_change().loc[win[0]:win[1]].dropna()
                else:
                    sr = np.expm1(_basket_returns(ANALOG_DIR, syms)).loc[win[0]:win[1]].dropna()
            rows.append({"underlying": und, "scenario": scen, "analog": "+".join(syms),
                         "window": f"{sr.index.min().date()}..{sr.index.max().date()}", "n": len(sr),
                         "mu_arith": float(sr.mean() * TD), "sigma_analog": float(sr.std(ddof=1) * math.sqrt(TD)),
                         "log_growth_analog": float(np.log1p(sr).sum() / ((sr.index.max() - sr.index.min()).days
                                                                           / 365.25)),
                         "holdout_informed": False})
    return pd.DataFrame(rows)


def leverage_tables(sig_ref: dict, r: float) -> tuple[pd.DataFrame, ...]:
    windows = ["live_after_2026-11-27", "252_sessions"]
    # hurdle table
    hr = []
    for und in BASKETS:
        er1 = ER_1X[und]
        sig_list = [(w, sig_ref[(und, w)], w != "live_after_2026-11-27") for w in windows + ["63_sessions"]]
        for w, sig, hi in sig_list:
            for s in S_GRID:
                for L, L0 in [(2, 1), (3, 1), (3, 2)]:
                    mu_req = hurdle_mu(L, sig, r, s, ER_LEV, er1, L0)
                    hr.append({"underlying": und, "sigma_window": w, "sigma": sig, "r": r, "s": s,
                               "er_lev": ER_LEV, "er_1x": er1, "L": L, "vs_L": L0,
                               "mu_minus_r_minus_s_required": mu_req - r - s, "mu_required": mu_req,
                               "underlying_median_log_growth_required": mu_req - sig ** 2 / 2,
                               "underlying_median_simple_return_required": math.expm1(mu_req - sig ** 2 / 2),
                               "mu_for_kelly_L_equal_L": r + s + L * sig ** 2,
                               "holdout_informed": hi})
    hurdle = pd.DataFrame(hr)

    # scenarios
    drifts = scenario_drifts()
    sc = []
    for und in BASKETS:
        er1 = ER_1X[und]
        for w in windows:
            sig = sig_ref[(und, w)]
            for _, d in drifts[drifts.underlying == und].iterrows():
                for sig_case, sg in [("sigma_now", sig), ("sigma_doubled", 2 * sig)]:
                    mu = d["mu_arith"]
                    Ls = kelly_L(mu, sg, r, S_BASE)
                    Lopt, gopt = kelly_opt(mu, sg, r, S_BASE, ER_LEV, er1)
                    rec = {"underlying": und, "sigma_window": w, "sigma_case": sig_case, "sigma": sg,
                           "scenario": d["scenario"], "analog": d["analog"], "analog_window": d["window"],
                           "mu_arith": mu, "r": r, "s": S_BASE, "kelly_L_formula": Ls,
                           "kelly_L_feasible_0_3": Lopt, "g_at_feasible_kelly": gopt,
                           "half_kelly_L": Lopt / 2,
                           "g_at_half_kelly": g_fund(Lopt / 2, mu, sg, r, S_BASE, ER_LEV, er1),
                           "g_cash": r}
                    for L in (1, 2, 3):
                        rec[f"g_L{L}"] = g_fund(L, mu, sg, r, S_BASE, ER_LEV, er1)
                    rec["best_of_0_1_2_3"] = max([("cash", r)] + [(f"{L}x", rec[f"g_L{L}"]) for L in (1, 2, 3)],
                                                 key=lambda x: x[1])[0]
                    rec["holdout_informed"] = w != "live_after_2026-11-27"
                    sc.append(rec)
    scen = pd.DataFrame(sc)

    # sensitivity: L* and growth on a drift grid; loss from a wrong L; L* standard error
    se = []
    for und in BASKETS:
        er1 = ER_1X[und]
        for w in windows:
            sig = sig_ref[(und, w)]
            for mu in np.round(np.arange(-0.40, 1.21, 0.05), 2):
                Ls = kelly_L(mu, sig, r, S_BASE)
                Lopt, gopt = kelly_opt(mu, sig, r, S_BASE, ER_LEV, er1)
                rec = {"underlying": und, "sigma_window": w, "sigma": sig, "mu_arith": float(mu),
                       "kelly_L_formula": Ls, "kelly_L_feasible_0_3": Lopt, "g_at_feasible_kelly": gopt,
                       "dLstar_dmu": 1 / sig ** 2, "holdout_informed": w != "live_after_2026-11-27"}
                for L in (1, 2, 3):
                    rec[f"g_L{L}"] = g_fund(L, mu, sig, r, S_BASE, ER_LEV, er1)
                    rec[f"loss_L{L}_vs_feasible_kelly"] = rec[f"g_L{L}"] - gopt
                se.append(rec)
    sens = pd.DataFrame(se)
    # standard error of L* from T years of daily data, when mu is estimated from prices (sigma known)
    sev = []
    for und in BASKETS:
        sig = sig_ref[(und, "252_sessions")]
        for T in (1, 3, 5, 10, 20, 40):
            sev.append({"underlying": und, "sigma_window": "252_sessions", "sigma": sig, "years_of_data": T,
                        "se_mu": sig / math.sqrt(T), "se_kelly_L": 1 / (sig * math.sqrt(T)),
                        "growth_cost_of_1se_error": -(1 / (sig * math.sqrt(T))) ** 2 * sig ** 2 / 2,
                        "holdout_informed": True})
    sens_se = pd.DataFrame(sev)

    # volatility doubling
    vd = []
    for und in BASKETS:
        for w in windows:
            sig = sig_ref[(und, w)]
            for L in (1, 2, 3):
                drag1 = L ** 2 * sig ** 2 / 2
                drag2 = L ** 2 * (2 * sig) ** 2 / 2
                vd.append({"underlying": und, "sigma_window": w, "sigma": sig, "L": L, "drag_at_sigma": drag1,
                           "drag_at_2sigma": drag2, "penalty_per_year": drag2 - drag1,
                           "penalty_per_quarter": (drag2 - drag1) / 4,
                           "penalty_per_quarter_simple": math.expm1(-(drag2 - drag1) / 4),
                           "holdout_informed": w != "live_after_2026-11-27"})
    return hurdle, scen, sens, sens_se, pd.DataFrame(vd), drifts


# ---------------------------------------------------------------------------------------------------------------
# 7. forced flows of 2x single-stock funds (descriptive inputs only)
# ---------------------------------------------------------------------------------------------------------------
def flows() -> pd.DataFrame:
    p = RAW / "fund_assets.json"
    if not p.exists():
        return pd.DataFrame()
    fa = json.loads(p.read_text())
    rows = []
    for f, rec in fa.items():
        if f.startswith("_") or not isinstance(rec, dict):
            continue
        aum = rec.get("totalAssets") or rec.get("netAssets")
        u = rec.get("underlying")
        df = load_bars(CURRENT_DIR, u)
        if not aum or df is None:
            rows.append({"fund": f, "underlying": u, "status": "no fund assets from Yahoo" if not aum else "no bars"})
            continue
        live = df[df.index > HO_END]
        dv = float((live["close"] * live["volume"]).tail(20).mean())
        lr = np.log(df["adj_close"]).diff()
        sig_live = float(lr[lr.index > HO_END].std(ddof=1))
        aum = float(aum)
        rows.append({"fund": f, "underlying": u, "name": rec.get("longName"), "family": rec.get("fundFamily"),
                     "L": 2, "fund_assets_usd": aum, "assets_retrieved_utc": fa.get("_retrieved_utc"),
                     "net_expense_ratio_pct": rec.get("netExpenseRatio"),      # Yahoo, percent
                     "flow_per_1pct_move_usd": 2 * 1 * 0.01 * aum,
                     "underlying_dollar_volume_live_avg": dv, "n_live_sessions": int(len(live.tail(20))),
                     "flow_per_1pct_as_share_of_dollar_volume": 2 * 0.01 * aum / dv,
                     "flow_on_a_1sigma_day_usd": 2 * sig_live * aum, "daily_sigma_live": sig_live,
                     "status": "ok", "holdout_informed": False})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# compute
# ---------------------------------------------------------------------------------------------------------------
def compute() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tre = treasury_latest()
    r = tre["13w_coupon_equiv"]
    dff = load_fred("DFF")
    inputs = pd.DataFrame([
        {"name": "r", "value": r, "date": tre["date"],
         "what": "13-week Treasury bill, coupon-equivalent yield (bank discount "
                 f"{tre['13w_discount']:.4f})", "source": "U.S. Treasury daily bill rates", "url": TREASURY_PAGE},
        {"name": "r_52w", "value": tre["52w_coupon_equiv"], "date": tre["date"],
         "what": "52-week bill, coupon equivalent", "source": "U.S. Treasury daily bill rates", "url": TREASURY_PAGE},
        {"name": "fed_funds_effective", "value": float(dff.iloc[-1]) / 100, "date": dff.index[-1].date().isoformat(),
         "what": "effective federal funds rate", "source": "FRED DFF",
         "url": "https://fred.stlouisfed.org/series/DFF"},
        {"name": "fed_funds_effective_before", "value": float(dff.loc[:"2026-12-09"].iloc[-1]) / 100,
         "date": "2026-12-09", "what": "effective federal funds rate before the December 2026 move",
         "source": "FRED DFF", "url": "https://fred.stlouisfed.org/series/DFF"},
        {"name": "s", "value": S_BASE, "date": "", "what": "financing spread over the bill rate (task spec)",
         "source": "assumption; sensitivity 0 / 0.5 / 1.0 / 2.0%", "url": ""},
        {"name": "ER_lev", "value": ER_LEV, "date": "", "what": "leveraged-fund expense ratio (task spec)",
         "source": "assumption", "url": ""},
    ] + [{"name": f"ER_1x_{k}", "value": v, "date": "", "what": "1x vehicle expense ratio",
          "source": ER_1X_SOURCE, "url": ""} for k, v in ER_1X.items()])
    inputs.to_csv(RESULTS / "thesis_math_inputs.csv", index=False)

    ap = analog_peaks()
    ap.to_csv(RESULTS / "thesis_math_analog_peaks.csv", index=False)
    sy = synthetic()
    sy.to_csv(RESULTS / "thesis_math_synthetic.csv", index=False)
    ev, monthly = m3()
    ev.to_csv(RESULTS / "thesis_math_m3.csv", index=False)
    monthly.to_csv(RESULTS / "thesis_math_m3_monthly.csv", index=False)
    xq, xs = xbrl()
    xq.to_csv(RESULTS / "thesis_math_xbrl_quarterly.csv", index=False)
    xs.to_csv(RESULTS / "thesis_math_xbrl_signals.csv", index=False)
    vt, sig_ref = vol_table()
    vt.to_csv(RESULTS / "thesis_math_vol.csv", index=False)
    hurdle, scen, sens, sens_se, vd, drifts = leverage_tables(sig_ref, r)
    hurdle.to_csv(RESULTS / "thesis_math_hurdle.csv", index=False)
    scen.to_csv(RESULTS / "thesis_math_scenarios.csv", index=False)
    drifts.to_csv(RESULTS / "thesis_math_scenario_drifts.csv", index=False)
    pd.concat([sens.assign(table="drift_grid"), sens_se.assign(table="kelly_standard_error")],
              ignore_index=True).to_csv(RESULTS / "thesis_math_sensitivity.csv", index=False)
    # empirical bust/calm vol ratios next to the analytic doubling penalty
    emp = []
    for sym in ["^NDX", "^SOX", "QQQ", "SMH", "^GSPC"]:
        v = vt[(vt.underlying == sym)].set_index("window")["sigma"]
        for calm, stress in [("pre2019_calm_1995_1997", "pre2019_bust_2000-03_2002-10"),
                             ("pre2019_calm_2017", "pre2019_gfc_2008-09_2009-03"),
                             ("pre2019_calm_2017", "pre2019_q4_2018")]:
            if calm in v and stress in v:
                emp.append({"underlying": sym, "sigma_window": f"{stress} / {calm}", "L": None,
                            "sigma": float(v[stress]), "drag_at_sigma": float(v[calm]),
                            "drag_at_2sigma": None, "penalty_per_year": None,
                            "vol_ratio_stress_over_calm": float(v[stress] / v[calm]), "holdout_informed": False,
                            "note": "empirical: column sigma = stress-window vol, drag_at_sigma = calm-window vol"})
    pd.concat([vd, pd.DataFrame(emp)], ignore_index=True).to_csv(RESULTS / "thesis_math_voldouble.csv", index=False)
    fl = flows()
    fl.to_csv(RESULTS / "thesis_math_flows.csv", index=False)

    # manifest
    man = []
    for folder in [ANALOG_DIR, CURRENT_DIR, FRED_DIR, SEC_DIR, RAW]:
        for p in sorted(folder.glob("*")):
            if p.is_dir():
                continue
            row = {"file": str(p.relative_to(ROOT)), "sha256": sha256(p), "bytes": p.stat().st_size}
            if p.suffix == ".parquet":
                d = pd.read_parquet(p, columns=["date"])
                row.update({"rows": len(d), "first": str(pd.Timestamp(d["date"].min()).date()),
                            "last": str(pd.Timestamp(d["date"].max()).date())})
            man.append(row)
    pd.DataFrame(man).to_csv(RESULTS / "thesis_math_manifest.csv", index=False)
    print(f"r = {r:.4f} ({tre['date']}); outputs in {RESULTS.relative_to(ROOT)}/thesis_math_*.csv")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["download", "compute", "all"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--only", default="yahoo,fred,sec,fund_assets",
                    help="comma list of download stages: yahoo, fred, sec, fund_assets")
    a = ap.parse_args(argv)
    if a.cmd in ("download", "all"):
        download(a.refresh, set(a.only.split(",")))
    if a.cmd in ("compute", "all"):
        compute()


if __name__ == "__main__":
    main()
