#!/usr/bin/env python
"""Checker pass on research/fy/docs/THESIS.md (thesis-v1), 2026-12-18.

Independent re-computation of the THESIS numbers that rest on public data series, from fresh downloads
(not from the files the thesis scripts used):

  FRED            BAMLH0A0HYM2 (HY OAS), DFII10 (10-year TIPS yield), DFF (effective fed funds), FEDFUNDS,
                  A34DNO / A34DVS (M3 nondefense communications equipment: new orders / shipments)
  US Treasury     2026 daily par yield curve and daily bill rates
  SEC XBRL        companyconcept facts: cash capex and operating cash flow of MSFT, GOOGL, AMZN, META, ORCL
  Yahoo           daily bars of a few stocks and unleveraged ETFs (descriptives only)

Usage (interpreter /home/user/.venv-edge/bin/python, always with -I):
  python -I research/fy/code/thesis_verify.py download   # writes data/raw/thesis/verify/ (git-ignored)
  python -I research/fy/code/thesis_verify.py check      # prints each number next to the THESIS value
  python -I research/fy/code/thesis_verify.py arith      # only the arithmetic on figures stated by sources
  python -I research/fy/code/thesis_verify.py csvcheck   # adds the checker's 'check' column to
                                                         # outputs/fy/thesis_predictions.csv (values kept)

Hygiene: no leveraged fund's return and no trading rule's return is computed. Price descriptives that use
prices inside 2019-01-02..2026-11-27 are printed with the label [HI]; prices after 2026-11-27 with [LIVE];
prices before 2019 with [PRE]. Yahoo is not called between 06:00-07:20 or 16:40-17:50 ET.
"""
from __future__ import annotations

import json
import ssl
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "thesis" / "verify"
UA = "research-client admin@example.com"  # generic contact string for SEC fair access

FRED_IDS = ["BAMLH0A0HYM2", "DFII10", "DFF", "FEDFUNDS", "A34DNO", "A34DVS"]
TSY_URLS = {
    "par_2026": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                "2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv",
    "bill_2026": "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
                 "2026/all?type=daily_treasury_bill_rates&field_tdr_date_value=2026&page&_format=csv",
}
CIK = {"MSFT": 789019, "GOOGL": 1652044, "AMZN": 1018724, "META": 1326801, "ORCL": 1341439}
CAPEX_TAG = {"MSFT": "PaymentsToAcquirePropertyPlantAndEquipment",
             "GOOGL": "PaymentsToAcquirePropertyPlantAndEquipment",
             "AMZN": "PaymentsToAcquireProductiveAssets",
             "META": "PaymentsToAcquirePropertyPlantAndEquipment",
             "ORCL": "PaymentsToAcquirePropertyPlantAndEquipment"}
OCF_TAG = "NetCashProvidedByUsedInOperatingActivities"
EXTRA_TAGS = {"GOOGL": ["PaymentsForRepurchaseOfCommonStock", "LongTermDebtNoncurrent"],
              "META": ["PaymentsForRepurchaseOfCommonStock", "LongTermDebtNoncurrent"],
              "AMZN": ["LongTermDebtNoncurrent"], "MSFT": ["LongTermDebtNoncurrent"],
              "ORCL": ["ProceedsFromIssuanceOfCommonStock"]}
YF_RECENT = ["SMH", "QQQ", "NVDA", "LITE", "COHR", "FN", "AAOI", "CIEN", "ANET", "MRVL", "GLW"]
YF_2000 = ["GLW", "CIEN", "^IXIC"]
HOLDOUT = (pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27"))


# ------------------------------------------------------------------------------------------------ download
def _ctx() -> ssl.SSLContext:
    import os
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=ca) if ca else ssl.create_default_context()


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": UA})
    with urllib.request.urlopen(req, context=_ctx(), timeout=60) as r:
        return r.read()


def yahoo_window_blocked() -> bool:
    now = datetime.now(ZoneInfo("America/New_York"))
    m = now.hour * 60 + now.minute
    return (6 * 60 <= m < 7 * 60 + 20) or (16 * 60 + 40 <= m < 17 * 60 + 50)


def download_extra() -> None:
    """Buybacks and non-current debt (added in the same checker pass)."""
    (RAW / "sec").mkdir(parents=True, exist_ok=True)
    for t, tags in EXTRA_TAGS.items():
        for tag in tags:
            url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{CIK[t]:010d}/us-gaap/{tag}.json"
            try:
                b = _get(url, {"User-Agent": UA, "Accept-Encoding": "identity"})
            except Exception as e:  # a concept the company does not use returns 404
                print(f"{t} {tag}: {e}")
                continue
            (RAW / "sec" / f"{t}_{tag}.json").write_bytes(b)
            print(f"sec/{t}_{tag}.json {len(b)} bytes")
            time.sleep(0.25)


def download() -> None:
    for sub in ("fred", "treasury", "sec", "yahoo"):
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    log = {"fetched_utc": datetime.now(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": {}}
    for sid in FRED_IDS:
        b = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        (RAW / "fred" / f"{sid}.csv").write_bytes(b)
        log["files"][f"fred/{sid}.csv"] = len(b)
        time.sleep(0.5)
    for name, url in TSY_URLS.items():
        b = _get(url)
        (RAW / "treasury" / f"{name}.csv").write_bytes(b)
        log["files"][f"treasury/{name}.csv"] = len(b)
    for t, cik in CIK.items():
        for tag in sorted({CAPEX_TAG[t], OCF_TAG}):
            url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
            b = _get(url, {"User-Agent": UA, "Accept-Encoding": "identity"})
            (RAW / "sec" / f"{t}_{tag}.json").write_bytes(b)
            log["files"][f"sec/{t}_{tag}.json"] = len(b)
            time.sleep(0.25)
    if yahoo_window_blocked():
        print("Yahoo skipped: inside a production download window (06:00-07:20 or 16:40-17:50 ET).")
    else:
        import yfinance as yf
        for t, start in [(t, "2025-01-01") for t in YF_RECENT] + [(t, "1997-01-01") for t in YF_2000]:
            d = yf.Ticker(t).history(start=start, end="2026-12-18", auto_adjust=False, actions=False)
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            tag = "2000" if start.startswith("1997") else "recent"
            fn = RAW / "yahoo" / f"{t.replace('^', 'IDX_')}_{tag}.csv"
            d.to_csv(fn)
            log["files"][f"yahoo/{fn.name}"] = int(len(d))
            time.sleep(1.0)
    (RAW / "download_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


# ------------------------------------------------------------------------------------------------ helpers
def fred(sid: str) -> pd.Series:
    d = pd.read_csv(RAW / "fred" / f"{sid}.csv")
    d.columns = ["date", "value"]
    d["date"] = pd.to_datetime(d["date"])
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    return d.dropna().set_index("date")["value"]


def quarterly(t: str, tag: str) -> pd.Series:
    """3-month values by period end, from 10-Q/10-K facts: direct 3-month facts, else YTD differences."""
    j = json.loads((RAW / "sec" / f"{t}_{tag}.json").read_text())
    facts = j["units"]["USD"]
    best: dict = {}
    for f in facts:
        if f.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in f:
            continue
        k = (f["start"], f["end"])
        if k not in best or f["filed"] > best[k]["filed"]:
            best[k] = f
    per = {(pd.Timestamp(s), pd.Timestamp(e)): float(v["val"]) for (s, e), v in best.items()}
    out = {}
    for e in sorted({e for (_, e) in per}):
        direct = [v for (s, ee), v in per.items() if ee == e and 80 <= (ee - s).days <= 100]
        if direct:
            out[e] = direct[0]
            continue
        for s, v in sorted([(s, v) for (s, ee), v in per.items() if ee == e and (ee - s).days > 100]):
            prev = [v2 for (s2, e2), v2 in per.items() if s2 == s and 80 <= (e - e2).days <= 100]
            if prev:
                out[e] = v - prev[0]
                break
    return pd.Series(out).sort_index() / 1e9


def ytd(t: str, tag: str, end: str, days_min: int, days_max: int) -> float:
    j = json.loads((RAW / "sec" / f"{t}_{tag}.json").read_text())
    vals = [(f["filed"], float(f["val"])) for f in j["units"]["USD"]
            if f.get("end") == end and "start" in f
            and days_min <= (pd.Timestamp(f["end"]) - pd.Timestamp(f["start"])).days <= days_max]
    return sorted(vals)[-1][1] / 1e9 if vals else float("nan")


def yahoo(t: str, tag: str) -> pd.DataFrame:
    d = pd.read_csv(RAW / "yahoo" / f"{t.replace('^', 'IDX_')}_{tag}.csv", index_col=0, parse_dates=True)
    return d


def show(label: str, got, thesis, ok: bool | None = None) -> None:
    flag = "" if ok is None else ("PASS" if ok else "CHECK")
    print(f"  {flag:5s} {label}: computed {got} | THESIS {thesis}")


# ------------------------------------------------------------------------------------------------ checks
def check_fred() -> None:
    print("\n[FRED] (downloaded", json.loads((RAW / "download_log.json").read_text())["fetched_utc"], ")")
    hy = fred("BAMLH0A0HYM2")
    v1216 = hy.loc["2026-12-16"]
    base = hy.loc[:"2026-11-27"].iloc[-1]
    base_d = hy.loc[:"2026-11-27"].index[-1].date()
    show("HY OAS 2026-12-16 (%)", f"{v1216:.2f}", "3.89", abs(v1216 - 3.89) < 0.005)
    show(f"HY OAS change since {base_d} (bp)", f"{(v1216 - base) * 100:+.0f}", "+21", round((v1216 - base) * 100) == 21)
    show("gap to 4.61% (bp)", f"{(4.61 - v1216) * 100:.0f}", "72", round((4.61 - v1216) * 100) == 72)
    print(f"        last HY OAS reading: {hy.index[-1].date()} {hy.iloc[-1]:.2f} [LIVE]")

    r = fred("DFII10")
    show("DFII10 2026-12-16 (%)", f"{r.loc['2026-12-16']:.2f}", "2.81", abs(r.loc["2026-12-16"] - 2.81) < 0.005)
    live = r.loc["2026-11-28":]
    show("DFII10 live range after 2026-11-27", f"{live.min():.2f}-{live.max():.2f}", "2.77-2.95",
         abs(live.min() - 2.77) < 0.005 and abs(live.max() - 2.95) < 0.005)
    show("DFII10 on 2026-10-05", f"{r.loc['2026-10-05']:.2f}" if pd.Timestamp('2026-10-05') in r.index else "n/a",
         "2.95")
    pre = r.loc[:"2025-12-31"]
    hit = pre[pre >= 2.95]
    show("last date before 2026 with DFII10 >= 2.95", hit.index[-1].date() if len(hit) else "none", "2008-11-24",
         len(hit) > 0 and str(hit.index[-1].date()) == "2008-11-24")
    print(f"        2019-2025 max DFII10: {r.loc['2019-01-01':'2025-12-31'].max():.2f} [HI-period rate, not a price]")

    f = fred("DFF")
    print(f"        DFF last: {f.index[-1].date()} {f.iloc[-1]:.2f}; June-2026 min {f.loc['2026-06'].min():.3f}; "
          f"change {f.iloc[-1] - f.loc['2026-06'].min():+.3f} pp")
    steps = f.loc["2026-01-01":].diff()
    print("        DFF step changes >= 0.15 pp in 2026:",
          ", ".join(f"{d.date()} {v:+.2f}" for d, v in steps[steps.abs() >= 0.15].items()))
    ff = fred("FEDFUNDS")
    a, b = ff.loc["1999-01-01"], ff.loc["2000-07-01"]
    show("FEDFUNDS 1999-01 -> 2000-07 (pp)", f"{a:.2f} -> {b:.2f} = {b - a:+.2f}", "+1.91", round(b - a, 2) == 1.91)

    no, vs = fred("A34DNO"), fred("A34DVS")
    btb = (no.rolling(3).sum() / vs.rolling(3).sum()).dropna()
    o3 = no.rolling(3).sum()
    print(f"        M3 last month in FRED: {no.index[-1].date()} (A34DNO), {vs.index[-1].date()} (A34DVS)")
    for m, tb, ty in [("2026-10-01", "1.048", "+33.9%"), ("2026-06-01", "1.086", "+39.7%")]:
        yy3 = o3.loc[m] / o3.loc[pd.Timestamp(m) - pd.DateOffset(years=1)] - 1
        yy1 = no.loc[m] / no.loc[pd.Timestamp(m) - pd.DateOffset(years=1)] - 1
        show(f"M3 3-month book-to-bill {m[:7]}", f"{btb.loc[m]:.3f}", tb, f"{btb.loc[m]:.3f}" == tb)
        show(f"M3 orders y/y {m[:7]} (3-month sum; monthly)", f"{yy3:+.1%}; {yy1:+.1%}", ty)
    pk = btb.loc["2026-01-01":"2026-10-31"]
    print(f"        2026 book-to-bill peak: {pk.idxmax().date()} {pk.max():.3f}")
    w = o3.loc["1999-01-01":"2001-12-31"]
    show("2000 cycle: 3-month orders peak", w.idxmax().date(), "2000-08", str(w.idxmax().date())[:7] == "2000-08")
    after = btb.loc["2000-03-01":"2002-12-31"]
    first = after[after < 1.0]
    show("2000 cycle: first 3-month book-to-bill below 1", f"{first.index[0].date()} {first.iloc[0]:.3f}",
         "2001-01 0.965", str(first.index[0].date())[:7] == "2001-01" and f"{first.iloc[0]:.3f}" == "0.965")


def check_treasury() -> None:
    print("\n[US Treasury]")
    p = pd.read_csv(RAW / "treasury" / "par_2026.csv")
    p["Date"] = pd.to_datetime(p["Date"])
    p = p.set_index("Date").sort_index()
    row = p.loc["2026-12-17"]
    show("2y on 2026-12-17", f"{row['2 Yr']:.2f}", "4.81", abs(row["2 Yr"] - 4.81) < 0.005)
    show("30y on 2026-12-17", f"{row['30 Yr']:.2f}", "5.38", abs(row["30 Yr"] - 5.38) < 0.005)
    show("3-month CMT on 2026-12-17", f"{row['3 Mo']:.2f}", "4.40 (13-week bill)")
    mx = p["30 Yr"].loc[:"2026-11-27"]
    show("2026 30y maximum to 2026-11-27", f"{mx.max():.2f} on {mx.idxmax().date()}", "5.67 on 2026-10-07",
         abs(mx.max() - 5.67) < 0.005 and str(mx.idxmax().date()) == "2026-10-07")
    b = pd.read_csv(RAW / "treasury" / "bill_2026.csv")
    b["Date"] = pd.to_datetime(b["Date"])
    b = b.set_index("Date").sort_index()
    col = [c for c in b.columns if "13" in c and "COUPON" in c.upper()]
    if col:
        show("13-week bill coupon-equivalent on 2026-12-17", f"{b.loc['2026-12-17', col[0]]:.2f}", "4.40",
             abs(b.loc["2026-12-17", col[0]] - 4.40) < 0.005)


def check_xbrl() -> None:
    print("\n[SEC XBRL] cash capex (USD bn, 3-month)")
    q = {t: quarterly(t, CAPEX_TAG[t]) for t in ["MSFT", "GOOGL", "AMZN", "META"]}
    o = {t: quarterly(t, OCF_TAG) for t in ["MSFT", "GOOGL", "AMZN", "META"]}
    ends = pd.to_datetime(["2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31",
                           "2026-03-31", "2026-06-30", "2026-09-30"])
    tab = pd.DataFrame({t: q[t].reindex(ends) for t in q})
    tab["big4"] = tab.sum(axis=1, min_count=4)
    print(tab.round(3).to_string())
    big = tab["big4"]
    yoy = lambda e: big.loc[e] / big.loc[pd.Timestamp(e) - pd.DateOffset(years=1)] - 1  # noqa: E731
    show("Q3-2026 big-4 capex", f"{big.loc['2026-09-30']:.3f}", "201.9 (201.923)", abs(big.loc["2026-09-30"] - 201.923) < 0.01)
    show("Q3-2025 big-4 capex", f"{big.loc['2025-09-30']:.3f}", "97.271", abs(big.loc["2025-09-30"] - 97.271) < 0.01)
    show("Q4-2025 big-4 capex", f"{big.loc['2025-12-31']:.3f}", "118.6 (118.632)", abs(big.loc["2025-12-31"] - 118.632) < 0.01)
    for e, th in [("2025-12-31", "+64%"), ("2026-03-31", "+80%"), ("2026-06-30", "+87%"), ("2026-09-30", "+107.6%")]:
        show(f"big-4 capex y/y {e[:7]}", f"{yoy(e):+.1%}", th)
    nine26 = big.loc["2026-01-01":"2026-09-30"].sum()
    nine25 = big.loc["2025-01-01":"2025-09-30"].sum()
    show("9M-2026 big-4 capex", f"{nine26:.3f} ({nine26 / nine25 - 1:+.1%})", "496.7, +93%", abs(nine26 - 496.723) < 0.01)
    show("TH23 bar 1.40 x 9M-2026", f"{1.4 * nine26:.2f}", "695.4", abs(1.4 * nine26 - 695.41) < 0.02)
    show("TH11 bar 2.0759 x Q4-2025 (Q3's growth)", f"{(1 + yoy('2026-09-30')) * big.loc['2025-12-31']:.2f}", "246.3")
    otab = pd.DataFrame({t: o[t].reindex(ends) for t in o}).sum(axis=1, min_count=4)
    r26 = nine26 / otab.loc["2026-01-01":"2026-09-30"].sum()
    r25 = nine25 / otab.loc["2025-01-01":"2025-09-30"].sum()
    show("capex / operating cash flow, 9M-2026 (9M-2025)", f"{r26:.3f} ({r25:.3f})", "1.00 (0.64)",
         round(r26, 2) == 1.00 and round(r25, 2) == 0.64)

    print("\n[SEC XBRL] Oracle FY27 (fiscal year from 2026-06-01)")
    capq = quarterly("ORCL", CAPEX_TAG["ORCL"])
    h1 = ytd("ORCL", CAPEX_TAG["ORCL"], "2026-11-30", 170, 190)
    ocf_h1 = ytd("ORCL", OCF_TAG, "2026-11-30", 170, 190)
    q2 = capq.get(pd.Timestamp("2026-11-30"), float("nan"))
    show("ORCL H1 FY27 capex", f"{h1:.3f}", "59.3 (59.324)", abs(h1 - 59.324) < 0.01)
    show("ORCL FQ2 FY27 capex", f"{q2:.3f}", "30.8 (30.82)", abs(q2 - 30.82) < 0.01)
    show("ORCL H1 FY27 free cash flow (OCF - capex)", f"{ocf_h1 - h1:.3f}", "-29.8 (-29.814)", abs(ocf_h1 - h1 + 29.814) < 0.01)
    show("ORCL H2 room under the $90-95B guide", f"{90 - h1:.2f}-{95 - h1:.2f}", "30.7-35.7")


def check_financing() -> None:
    print("\n[SEC XBRL] buybacks and non-current debt (USD bn)")
    for t in ["GOOGL", "META"]:
        p = RAW / "sec" / f"{t}_PaymentsForRepurchaseOfCommonStock.json"
        if not p.exists():
            print(f"        {t}: no PaymentsForRepurchaseOfCommonStock file")
            continue
        j = json.loads(p.read_text())
        rows = sorted({(f["start"], f["end"], f["filed"], float(f["val"]) / 1e9) for f in j["units"]["USD"]
                       if "start" in f and f["end"] >= "2025-09-30"})
        for s, e, fd, v in rows:
            print(f"        {t} buybacks {s}..{e}: {v:.3f} (filed {fd})")
        has26 = [r for r in rows if r[0] == "2026-01-01" and r[1] == "2026-09-30"]
        print(f"        {t} 9M-2026 buyback fact present: {bool(has26)}"
              + ("" if has26 else " -> the THESIS $0 is not an XBRL fact (absent, not reported as zero)"))
    tot = 0.0
    for t in ["MSFT", "GOOGL", "AMZN", "META"]:
        p = RAW / "sec" / f"{t}_LongTermDebtNoncurrent.json"
        if not p.exists():
            print(f"        {t}: no LongTermDebtNoncurrent file")
            continue
        j = json.loads(p.read_text())
        v = {}
        for f in j["units"]["USD"]:
            if f["end"] in ("2025-12-31", "2026-09-30"):
                if f["end"] not in v or f["filed"] > v[f["end"]][0]:
                    v[f["end"]] = (f["filed"], float(f["val"]) / 1e9)
        if len(v) == 2:
            d = v["2026-09-30"][1] - v["2025-12-31"][1]
            tot += d
            print(f"        {t} non-current debt 2025-12-31 {v['2025-12-31'][1]:.3f} -> 2026-09-30 "
                  f"{v['2026-09-30'][1]:.3f} ({d:+.3f})")
    show("big-4 non-current debt change, 2025-12-31 to 2026-09-30", f"{tot:+.3f}", "+203.9", abs(tot - 203.875) < 0.01)
    p = RAW / "sec" / "ORCL_ProceedsFromIssuanceOfCommonStock.json"
    if p.exists():
        eq = ytd("ORCL", "ProceedsFromIssuanceOfCommonStock", "2026-11-30", 170, 190)
        show("ORCL H1 FY27 proceeds from issuing common stock", f"{eq:.3f}", "29.8 (T3: 29.786)", abs(eq - 29.786) < 0.01)
    else:
        print("        ORCL: no ProceedsFromIssuanceOfCommonStock file")


def check_arith() -> None:
    """Arithmetic on figures stated by the cited sources (no prices). Inputs are typed from the sources;
    VERIFY.md gives each source's link and date."""
    print("\n[Arithmetic on source figures]")
    # TrendForce 2026-10-14: 2026 US$957B; 2027 "surpass $1.5 trillion", "a further 60% YoY increase".
    # TrendForce 2026-12-04: 2027 "approximately US$1.46 trillion", "around 55%"; 2028 "nearly US$1.67 trillion".
    oct27 = 957 * 1.60
    show("TrendForce October 2027 total, 957 x 1.60 (US$B)", f"{oct27:.1f}", "n/a")
    show("December 2027 total vs 957 x 1.60", f"{1460 / oct27 - 1:+.1%}", "cut 4.4%")
    show("December 2027 total vs the October floor of 1.5T", f"{1460 / 1500 - 1:+.1%}", "cut 4.4%")
    show("2028 vs 2027 (1.67T / 1.46T)", f"{1670 / 1460 - 1:+.1%}", "+14.4%", round((1670 / 1460 - 1) * 100, 1) == 14.4)
    show("2026 base implied by December's 1.46T at +55%", f"{1460 / 1.55:.0f}", "n/a (October: 957)")
    # Ciena 2026-12-10 release (FY26 US$6.47B; FY27 US$8.60B +/- 0.2B); SDxCentral 2026-12-11 (backlog US$10.9B).
    show("Ciena backlog / FY26 revenue (years; FY26 6.4665 unrounded, T2's sum of quarters)",
         f"{10.9 / 6.4665:.4f} (with the release's rounded 6.47: {10.9 / 6.47:.4f})", "1.69",
         round(10.9 / 6.4665, 2) == 1.69)
    show("Ciena FY27 guide vs FY26", f"{8.60 / 6.47 - 1:+.1%}", "+33%", round((8.60 / 6.47 - 1) * 100) == 33)
    # NVIDIA call 2026-11-17: FQ3 FY27 revenue US$115.844B, guide midpoint US$108B; FQ4 guide US$130B +/- 3%.
    show("NVDA FQ3 revenue vs its guide midpoint", f"{115.844 / 108 - 1:+.1%}", "n/a")
    show("NVDA FQ4 guide top (130 x 1.03)", f"{130 * 1.03:.1f}", "133.9 (TH13)", round(130 * 1.03, 1) == 133.9)
    show("TH13 bar vs FQ3 revenue", f"{133.9 / 115.844 - 1:+.1%}", "n/a")
    show("FQ4 guide midpoint vs FQ3 revenue", f"{130 / 115.844 - 1:+.1%}", "+12.3% (T2 used 115.8)")
    # T2 §3.2 next-quarter guide midpoints (US$M) over the latest quarter's revenue in thesis_t2_company_table.csv.
    seq = {"LITE": (1600, 1262.6, "+26.7%"), "AAOI": (402.5, 269.9, "+49.1%"), "AVGO": (38700, 35442, "+9.2%"),
           "MRVL": (3900, 3155.2, "+23.6%"), "CRDO": (650, 540.2, "+20.3%"), "NVDA": (130000, 115844, "+12.3%")}
    for k, (g, r, th) in seq.items():
        show(f"{k} next-quarter guide midpoint vs latest quarter", f"{g / r - 1:+.1%}", th,
             f"{g / r - 1:+.1%}" == th)
    # TSMC: Q4 guide US$52.3-54.3B at 31.8 NT$/US$; October NT$586.89B; November NT$561.91B.
    need = (52.3 + 54.3) / 2 * 31.8 - 586.89 - 561.91
    show("TH02 December NT$B for the Q4 guide midpoint", f"{need:.2f}", "546.1", round(need, 1) == 546.1)
    show("TH02 that level vs November", f"{need - 561.91:+.2f} ({need / 561.91 - 1:+.1%})", "-15.8 (-2.8%)")
    show("November vs October", f"{561.91 / 586.89 - 1:+.1%}", "-4.3%")
    # Amphenol Q3 2026: orders US$12.17B, sales US$10,229.7M; Q4 guide US$10.3-10.5B.
    show("APH Q3 book-to-bill", f"{12.17 / 10.2297:.2f}", "1.19", round(12.17 / 10.2297, 2) == 1.19)
    show("TH05 orders bar, 1.10 x 10.4", f"{1.10 * 10.4:.2f}", "11.44", round(1.10 * 10.4, 2) == 11.44)
    # Lumentum FQ2 FY27 guide US$1.575-1.625B; Coherent FQ2 guide US$2.55-2.75B.
    show("TH07 bar vs Lumentum's FQ2 guide midpoint", f"{1.85 / 1.60 - 1:+.1%}", "n/a")
    show("TH09 bar vs Coherent's guide midpoint", f"{2.65 / 2.65 - 1:+.1%}", "at the midpoint")
    # Bars of the capex and NVIDIA predictions against the verified current figures (for the probability check).
    show("TH03 bar US$80B vs TSMC's 2026 capex midpoint US$62B", f"{80 / 62 - 1:+.1%}", "n/a")
    show("TH06 bar US$200B vs Meta's 2026 outlook midpoint US$140B", f"{200 / 140 - 1:+.1%}", "n/a")
    show("TH10 bar US$300B vs Alphabet's 2026 outlook midpoint US$200B", f"{300 / 200 - 1:+.1%}", "n/a")
    show("TH22 bar US$160B vs NVIDIA's FQ4 guide midpoint; vs FQ3 revenue",
         f"{160 / 130 - 1:+.1%}; {160 / 115.844 - 1:+.1%}", "n/a")
    # Korea Customs 1-20 December: weekdays (no public holiday falls on Dec 1-20 in either year).
    wd = {y: int(np.busday_count(f"{y}-12-01", f"{y}-12-21")) for y in (2025, 2026)}
    show("TH01 weekdays Dec 1-20, 2026 vs 2025", f"{wd[2026]} vs {wd[2025]}", "14 vs 15",
         wd[2026] == 14 and wd[2025] == 15)
    show("TH25 2027-12-17 is a weekday", str(bool(np.is_busday("2027-12-17"))), "trading day")
    # Robinhood get_equity_quotes, read 2026-12-18 08:42Z: MU last non-regular trade 810.64 (08:42:09Z);
    # official 2026-12-17 close 859.81 (SIP). Micron reported FQ1 FY27 after the 12-17 close.
    show("MU overnight move after its 12-17 report [LIVE]", f"{810.64 / 859.81 - 1:+.1%} (08:42Z)", "-7% (08:05Z)")
    # Micron 8-K 2026-12-17: FQ1 FY27 revenue US$63.61B against a US$61.5B +/- 1.5B guide; FQ2 guide US$68.0B.
    show("MU FQ1 revenue vs guide top; FQ2 guide vs FQ1", f"{63.61 / 63.0 - 1:+.1%}; {68.0 / 63.61 - 1:+.1%}",
         "beat-and-raise")
    # T3 §1.6: ~US$131B of lab revenue against ~US$1.72T needed. NVIDIA 10-Q (filed 2026-12-09): FQ3 Data Center
    # revenue US$107,610M; Sequoia's method multiplies the run-rate (x4) by 2 and by 2. Anthropic 424B4
    # (2026-11-19): run-rate "approximately $81 billion as of October 31, 2026"; OpenAI ~US$50B (WSJ, 2026-12-05).
    show("required AI revenue, 107.61 x 4 x 2 x 2 (US$B)", f"{107.61 * 16:.1f}", "~1,720", round(107.61 * 16 / 10) == 172)
    show("AI-revenue coverage (50 + 81) / 1720", f"{(50 + 81) / 1720:.1%}", "7.6%", round(131 / 1720 * 100, 1) == 7.6)
    # Silicon Data B300 rental index: US$9.06/h on 2026-12-17; earliest point of the 30-day view US$7.47 on 11-18.
    show("B300 rent change over 30 days", f"{9.06 / 7.47 - 1:+.1%}", "+21.3%", round((9.06 / 7.47 - 1) * 100, 1) == 21.3)
    # REDTEAM §1.4: LightCounting 2027 Ethernet optics +76% against TrendForce 2027 AI-server units ~+30%.
    c = 1.76 / 1.30
    show("optics content per server implied; growth lost per 10-point unit cut",
         f"{c - 1:+.1%}; {(1.30 - 1.20) * c * 100:.1f} points", "+35%; ~13.5 points",
         round((c - 1) * 100) == 35 and round((0.10 * c) * 100, 1) == 13.5)
    # REDTEAM §1.2 run-rate P/Es against SMH's 22.3x.
    pe = {"ANET": 44.5, "LITE": 44.0, "MRVL": 56.0, "ALAB": 56.9, "CIEN": 49.4}
    show("earnings multiple needed to reach SMH's 22.3x", ", ".join(f"{k} {v / 22.3:.2f}" for k, v in pe.items()),
         "2.0-2.6x")
    # Big-4 quarterly cash capex from the XBRL facts (TH11 note and the Amazon "about $220B" check).
    q = {t: quarterly(t, CAPEX_TAG[t]) for t in ["MSFT", "GOOGL", "AMZN", "META"]}
    ends = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30",
                           "2026-09-30"])
    big = pd.DataFrame({t: q[t].reindex(ends) for t in q}).sum(axis=1, min_count=4)
    bar = big.loc["2026-09-30"] / big.loc["2025-09-30"] * big.loc["2025-12-31"]
    show("TH11 q/q growth needed in Q4-2026 to match Q3's y/y", f"{bar / big.loc['2026-09-30'] - 1:+.1%}", "+22.0%")
    show("big-4 capex q/q: Q3-2026, Q2-2026",
         f"{big.loc['2026-09-30'] / big.loc['2026-06-30'] - 1:+.1%}, {big.loc['2026-06-30'] / big.loc['2026-03-31'] - 1:+.1%}",
         "+22.3%, +27.2%")
    show("Q4-2026 flat at Q3's level, y/y", f"{big.loc['2026-09-30'] / big.loc['2025-12-31'] - 1:+.1%}", "+70%")
    a = q["AMZN"]
    nine = float(a.loc["2026-01-01":"2026-09-30"].sum())
    q4 = 220 - nine
    show("AMZN Q4-2026 implied by 'about $220B' (productive-asset purchases)",
         f"{q4:.1f} ({q4 / a.loc['2026-09-30'] - 1:+.0%} vs Q3 {a.loc['2026-09-30']:.1f})", "37% below Q3")


def check_filings() -> None:
    print("\n[SEC XBRL] filing dates of the latest 10-Q/10-K behind the capex facts")
    for t, end in [("MSFT", "2026-09-30"), ("GOOGL", "2026-09-30"), ("AMZN", "2026-09-30"), ("META", "2026-09-30"),
                   ("ORCL", "2026-11-30")]:
        j = json.loads((RAW / "sec" / f"{t}_{CAPEX_TAG[t]}.json").read_text())
        hits = sorted({(f["form"], f["filed"], f["accn"]) for f in j["units"]["USD"] if f.get("end") == end})
        print(f"        {t} period end {end}: " + "; ".join(f"{fm} filed {fd} ({ac})" for fm, fd, ac in hits))


def check_prices() -> None:
    print("\n[Yahoo] descriptives only (no fund or rule returns)")
    c = {}
    for t in YF_RECENT:
        try:
            d = yahoo(t, "recent")
        except FileNotFoundError:
            print(f"        {t}: no download")
            continue
        c[t] = d
    th_close = {"SMH": 468.28, "QQQ": 667.39, "COHR": 287.37, "LITE": 699.42, "FN": 393.01, "AAOI": 37.24,
                "CIEN": 297.93}
    th_off = {"LITE": -38.8, "COHR": -34.7, "FN": -47.5, "AAOI": -84.1, "CIEN": -53.3, "NVDA": -43.4, "SMH": -30.3}
    for t, d in c.items():
        last = d["Close"].loc[:"2026-12-17"]
        px = float(last.iloc[-1])
        w = d.loc["2025-12-18":"2026-12-17"]
        hc, hh = float(w["Close"].max()), float(w["High"].max())
        msg = (f"close {last.index[-1].date()} {px:.2f} [LIVE]; 52w close-high {hc:.2f} ({w['Close'].idxmax().date()}) "
               f"{px / hc - 1:+.1%}; 52w intraday-high {hh:.2f} ({w['High'].idxmax().date()}) {px / hh - 1:+.1%} [HI]")
        ok = None
        if t in th_close:
            ok = abs(px - th_close[t]) < 0.006
        print(f"  {'' if ok is None else ('PASS' if ok else 'CHECK'):5s} {t}: {msg}"
              + (f" | THESIS close {th_close[t]}" if t in th_close else "")
              + (f" | THESIS off-high {th_off[t]}%" if t in th_off else ""))
    for t, th in [("SMH", "2026-06-22"), ("QQQ", "2026-10-06"), ("NVDA", "2026-10-06"), ("LITE", "2026-10-06 (T1)")]:
        if t in c:
            y = c[t]["Close"].loc["2026-01-01":"2026-12-17"]
            show(f"{t} 2026 closing high date [HI]", f"{y.idxmax().date()} ({y.max():.2f})", th)
    if "ANET" in c:
        w = c["ANET"].loc["2025-12-18":"2026-12-17"]
        show("ANET 52w closing high on 2026-12-17? [HI]", str(w["Close"].idxmax().date()), "2026-12-17")
    if "MRVL" in c and "LITE" in c:
        m, l = float(c["MRVL"]["Close"].loc["2026-12-17"]), float(c["LITE"]["Close"].loc["2026-12-17"])
        show("MRVL-LITE gross spread 12-17 (4.5 x MRVL / LITE - 1) [LIVE]", f"{4.5 * m / l - 1:.1%}", "13.7%",
             abs(4.5 * m / l - 1 - 0.137) < 0.0006)
    for t, th in [("GLW", "2000-09-01"), ("CIEN", "2000-10-20")]:
        try:
            d = yahoo(t, "2000")
        except FileNotFoundError:
            continue
        a = d["Adj Close"].loc["1998-01-01":"2001-12-31"]
        cl = d["Close"].loc["1998-01-01":"2001-12-31"]
        show(f"{t} 1998-2001 peak [PRE] (adj close; close)", f"{a.idxmax().date()}; {cl.idxmax().date()}", th,
             str(a.idxmax().date()) == th)


# ------------------------------------------------------------------------------------------------ CSV marks
PRED = ROOT / "outputs" / "fy" / "thesis_predictions.csv"
PRED_COLS = ["id", "made_utc", "statement", "resolves_on", "source", "prob", "leg", "version"]
OPEN = "unresolved at 2026-12-18 08:45Z"
CHECKS = {
    "TH01": f"ok: Korea Customs 1-20 December release (~12-21); {OPEN}; 14 vs 15 weekdays recomputed; Dec 1-10 "
            "+243.8% verified (Korea Times 12-11); p 0.70 consistent",
    "TH02": f"ok: TSMC December report (~2027-01-08..11); {OPEN}; bar NT$546.14B recomputed from the verified Oct, "
            "Nov and Q4 guide; p 0.60 consistent (December may be 2.8% below November)",
    "TH03": f"ok: TSMC Q4 release/call (~2027-01-14, tentative); {OPEN}; 2026 capex US$60-64B and brokers' "
            "US$83-90B verified; bar +29% on 2026; p 0.45 consistent with the two-sided evidence",
    "TH04": f"ok: FOMC statement 2027-01-27 (meeting dates verified); {OPEN}; Polymarket 0.825 verified via Quiver; "
            "p 0.80 near the market",
    "TH05": f"ok: Amphenol release 2027-01-27 (verified); {OPEN}; Q3 book-to-bill 1.19 and the US$11.44B orders bar "
            "recomputed; p 0.60 consistent",
    "TH06": f"ok: Meta Q4 release (~2027-01-27, tentative); {OPEN}; 2026 outlook US$135-145B and JPMorgan ~US$255B "
            "verified; bar +43% on the 2026 midpoint; p 0.60 consistent",
    "TH07": f"ok: Lumentum FQ2 release (~2027-02-02, tentative); {OPEN}; FQ2 guide US$1.575-1.625B verified; bar "
            "+15.6% on the FQ2 guide midpoint; p 0.50 consistent",
    "TH08": f"ok: Lumentum FQ2 release/10-Q (~2027-02-02); {OPEN}; FQ1 GAAP gross margin 51.0% verified; p 0.70 "
            "consistent with the rising margin",
    "TH09": f"ok: Coherent FQ2 release (~2027-02-03, tentative); {OPEN}; guide US$2.55-2.75B verified, bar at the "
            "midpoint; p 0.70 consistent",
    "TH10": f"ok: Alphabet Q4 call (~2027-02-03, tentative); {OPEN}; 2026 outlook US$195-205B and 'increase "
            "significantly in 2027' verified; bar +50% on the 2026 midpoint; p 0.45 consistent",
    "TH11": f"minor flag: {OPEN}; bar US$246.27B recomputed from XBRL; resolves NO on a technicality if any of the "
            "four 10-K/10-Q filings is not on EDGAR by 2027-02-12 (Amazon ~02-04, tentative), although each "
            "earnings release carries the same line; p 0.65 consistent",
    "TH12": f"ok: Arista Q4 release (~2027-02-09, tentative); {OPEN}; guide US$3.9-4.0B, bar at the top; p 0.65 "
            "consistent",
    "TH13": f"FLAG probability: resolvable (NVIDIA ~2027-02-24, tentative) and {OPEN}; p 0.50 looks low for the "
            "document's evidence: FQ3 revenue US$115.844B beat its US$108B guide midpoint by 7.3%, while TH13 needs "
            "a 3.0% beat of the FQ4 midpoint (+15.6% on FQ3); no reason is given for 0.50",
    "TH14": f"ok: Broadcom release 2027-03-03 (verified); {OPEN}; FQ1 AI guide US$26.0B and FQ4 US$22.3B verified; "
            "p 0.75 consistent",
    "TH15": f"ok: Ciena FQ1 release (~2027-03-04..11, tentative); {OPEN}; guide US$1.85B +/- 0.05B verified, bar at "
            "the midpoint; p 0.60 consistent",
    "TH16": f"ok: Oracle FQ3 release/10-Q (~mid-March 2027); {OPEN}; FQ2 capex US$30.825B and H2 room "
            "US$30.68-35.68B recomputed from XBRL; p 0.55 consistent",
    "TH17": f"ok: FRED A34DNO/A34DVS, vintage 2027-06-15; {OPEN} (latest 2026-10, 1.048, recomputed); p 0.40 "
            "consistent",
    "TH18": f"ok: FRED BAMLH0A0HYM2; {OPEN} (3.89% on 12-16, recomputed); p 0.25 consistent",
    "TH19": f"FLAG source: resolvable from rating-agency releases and {OPEN}; ratings Baa2 negative / BBB- / BBB "
            "verified (FWP 2026-11-02); the cited Polymarket 0.215 (2026-12-11) was not found (unverified); the "
            "only Oracle rating market found via Quiver asks about any downgrade before 2028; p 0.20 is judgment",
    "TH20": f"ok: FCC EDOCS and Federal Register; {OPEN} (the proposed ban was still pending on 2026-11-11); p 0.12 "
            "consistent",
    "TH21": f"ok: Yahoo adjusted closes in the live window; {OPEN}; an unleveraged buy-and-hold comparison after "
            "the holdout, not a leveraged-fund or rule return; 12-17 closes verified; p 0.55 consistent",
    "TH22": f"ok: NVIDIA FQ2 FY28 release (~late August 2027); {OPEN}; bar +23.1% on the FQ4 guide midpoint; p 0.55 "
            "is judgment",
    "TH23": f"ok: 10-K/10-Q XBRL by 2027-11-10; {OPEN}; bar US$695.41B recomputed (1.40 x US$496.72B); p 0.65 "
            "consistent",
    "TH24": f"ok: Marvell or Lumentum release/8-K; {OPEN}; end-CY2027 target (call 2026-12-01) and 1H CY2028 at "
            "announcement verified; p 0.30 consistent",
    "TH25": f"ok: SMH close on 2027-12-17 (a weekday); {OPEN}; 2026-12-17 close US$468.28 verified [LIVE]; p 0.48 "
            "consistent",
}


def mark_csv() -> None:
    """Add (or refresh) the checker's 'check' column; every original value is kept byte for byte as text."""
    import csv
    with open(PRED, newline="") as f:
        r = csv.DictReader(f)
        cols = list(r.fieldnames or [])
        rows = list(r)
    assert cols[:len(PRED_COLS)] == PRED_COLS and set(cols) <= set(PRED_COLS + ["check"]), cols
    ids = [x["id"] for x in rows]
    assert ids == sorted(CHECKS) and len(ids) == 25, ids
    with open(PRED, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PRED_COLS + ["check"])
        for x in rows:
            w.writerow([x[c] for c in PRED_COLS] + [CHECKS[x["id"]]])
    print(f"wrote 'check' for {len(rows)} rows to {PRED}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "download":
        download()
        download_extra()
    elif mode == "download_extra":
        download_extra()
    elif mode == "check":
        check_fred()
        check_treasury()
        check_xbrl()
        check_financing()
        check_filings()
        check_prices()
        check_arith()
    elif mode == "arith":
        check_arith()
    elif mode == "csvcheck":
        mark_csv()
    else:
        raise SystemExit("usage: thesis_verify.py download|download_extra|check|arith|csvcheck")


if __name__ == "__main__":
    main()
