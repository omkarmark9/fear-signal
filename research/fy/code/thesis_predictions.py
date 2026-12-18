"""Write the thesis's dated, falsifiable predictions (THESIS.md section 8) to outputs/fy/thesis_predictions.csv.

Research only. The file is APPEND-ONLY: this script adds rows whose id is not yet in the file and never rewrites or
removes an existing row. made_utc is the system clock (UTC) at the moment the rows are appended.

    /home/user/.venv-edge/bin/python -I research/fy/code/thesis_predictions.py           # print + append new ids
    /home/user/.venv-edge/bin/python -I research/fy/code/thesis_predictions.py --dry-run # print only

Every threshold that is derived from a cited figure (TSMC's December level, the big-4 capex bars, the weekday count,
Amphenol's order bar, NVIDIA's guide top) is computed below from the inputs and printed. The inputs carry their
sources; the probabilities are judgment (THESIS.md sections 2-6), not model outputs. No leveraged-fund return and no
trading-rule return is computed here.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "fy" / "thesis_predictions.csv"
XBRL = ROOT / "research" / "fy" / "results" / "thesis_math_xbrl_signals.csv"   # T4's SEC XBRL capex pull
COLS = ["id", "made_utc", "statement", "resolves_on", "source", "prob", "leg", "version"]
# The checker (VERIFY.md, 2026-12-18) appended a trailing "check" column; both headers are accepted.
COLS_CHECKED = COLS + ["check"]
VERSION = "thesis-v1"
LO, HI = dt.date(2026, 12, 21), dt.date(2027, 12, 31)
LEGS = {"demand", "financing", "bottleneck", "policy", "cycle"}

# ---------------------------------------------------------------------------------------------------------------
# cited inputs
# ---------------------------------------------------------------------------------------------------------------
TSM_OCT_NTD_B = 586.890     # TSMC October 2026 revenue report, 2026-11-10 (pr.tsmc.com/english/news/3349; 6-K)
TSM_NOV_NTD_B = 561.910     # TSMC November 2026 revenue report, 6-K 2026-12-10
TSM_Q4_GUIDE_USD_B = (52.3, 54.3)   # TSMC Q3-2026 release with Q4 guidance, 6-K 2026-10-15
TSM_GUIDE_FX = 31.8         # NT$ per US$ assumed in that guidance
APH_Q3_ORDERS_B, APH_Q3_SALES_B = 12.17, 10.2297   # Amphenol Q3-2026 (T2 section 3.3)
APH_Q4_GUIDE_MID_B = 10.40  # Amphenol Q4-2026 sales guide midpoint (T2 section 3.2)
NVDA_Q4_GUIDE_B, NVDA_BAND = 130.0, 0.03            # NVIDIA FQ4 FY27 guide, US$130B +/-3% (T2)
ORCL_FY27_CAPEX_B = (90.0, 95.0)                    # Oracle FY27 capex, reaffirmed 2026-12-14 (T3 section 1.3)
ORCL_H1_CAPEX_B = 59.3                              # Oracle H1 FY27 purchases of PP&E (T3 table, 10-Q 2026-12-15)
ORCL_Q2_CAPEX_B = 30.82                             # Oracle FQ2 FY27 purchases of PP&E (XBRL, quarter to 2026-11-30)
BIG4 = ["MSFT", "GOOGL", "AMZN", "META"]


def big4_capex() -> pd.Series:
    d = pd.read_csv(XBRL)
    c = d[(d.block == "capex") & (d.ticker.isin(BIG4))]
    p = c.pivot(index="quarter_end", columns="ticker", values="value_usd_bn")
    assert set(p.columns) == set(BIG4)
    return p.sum(axis=1)


def derived() -> dict:
    q = big4_capex()
    q3_26, q3_25, q4_25 = q["2026-09-30"], q["2025-09-30"], q["2025-12-31"]
    nine_26 = q["2026-03-31":"2026-09-30"].sum()
    g_q3 = q3_26 / q3_25 - 1
    tsm_mid = sum(TSM_Q4_GUIDE_USD_B) / 2
    tsm_dec_needed = tsm_mid * TSM_GUIDE_FX - (TSM_OCT_NTD_B + TSM_NOV_NTD_B)
    # Korean weekdays in Dec 1-20 (no public holiday falls in either window)
    wd_26 = int(np.busday_count("2026-12-01", "2026-12-21"))
    wd_25 = int(np.busday_count("2025-12-01", "2025-12-21"))
    return {
        "big4_q3_2026": q3_26, "big4_q3_2025": q3_25, "big4_q4_2025": q4_25, "big4_q3_growth": g_q3,
        "big4_q4_bar": q4_25 * (1 + g_q3), "big4_9m_2026": nine_26, "big4_9m_2027_bar": 1.40 * nine_26,
        "tsm_oct_nov": TSM_OCT_NTD_B + TSM_NOV_NTD_B, "tsm_q4_mid_ntd": tsm_mid * TSM_GUIDE_FX,
        "tsm_dec_needed": tsm_dec_needed, "tsm_dec_needed_low": TSM_Q4_GUIDE_USD_B[0] * TSM_GUIDE_FX
        - (TSM_OCT_NTD_B + TSM_NOV_NTD_B), "tsm_dec_needed_high": TSM_Q4_GUIDE_USD_B[1] * TSM_GUIDE_FX
        - (TSM_OCT_NTD_B + TSM_NOV_NTD_B),
        "kr_weekdays_2026": wd_26, "kr_weekdays_2025": wd_25,
        "aph_q3_btb": APH_Q3_ORDERS_B / APH_Q3_SALES_B, "aph_orders_bar": 1.10 * APH_Q4_GUIDE_MID_B,
        "nvda_top": NVDA_Q4_GUIDE_B * (1 + NVDA_BAND),
        "orcl_h2_low": ORCL_FY27_CAPEX_B[0] - ORCL_H1_CAPEX_B, "orcl_h2_high": ORCL_FY27_CAPEX_B[1] - ORCL_H1_CAPEX_B,
        # context for the THESIS.md notes on TH02 and TH11 (added after the CSV was written; no statement uses them)
        "tsm_nov_mom": TSM_NOV_NTD_B / TSM_OCT_NTD_B - 1,
        "tsm_dec_room_vs_nov": TSM_NOV_NTD_B - tsm_dec_needed,
        "tsm_dec_room_vs_nov_pct": 1 - tsm_dec_needed / TSM_NOV_NTD_B,
        "big4_q2_qoq": q["2026-06-30"] / q["2026-03-31"] - 1, "big4_q3_qoq": q3_26 / q["2026-06-30"] - 1,
        "big4_q4_bar_qoq": q4_25 * (1 + g_q3) / q3_26 - 1, "big4_q4_flat_yoy": q3_26 / q4_25 - 1,
    }


def predictions(v: dict) -> list[tuple]:
    xbrl_src = ("10-K/10-Q cash-flow statements via SEC XBRL (PaymentsToAcquirePropertyPlantAndEquipment or "
                "PaymentsToAcquireProductiveAssets, as in research/fy/results/thesis_math_xbrl_signals.csv; "
                "Microsoft FQ2 FY27 for Oct-Dec)")
    return [
        ("TH01", f"Korea's semiconductor exports for 2026-12-01..20 are up at least 200% year on year (Dec 1-10 "
                 f"was +243.8%; Dec 1-20 has {v['kr_weekdays_2026']} weekdays against {v['kr_weekdays_2025']} a year "
                 f"earlier).",
         "2026-12-23", "Korea Customs Service 1-20 December trade release (~2026-12-21), as reported by Yonhap or "
                       "the Korea Times", 0.70, "demand"),
        ("TH02", f"TSMC's December 2026 net revenue is at least NT${v['tsm_dec_needed']:.1f}B. With October "
                 f"(NT${TSM_OCT_NTD_B:.2f}B) and November (NT${TSM_NOV_NTD_B:.2f}B) that meets the midpoint of its Q4 "
                 f"guide (US$53.3B) at the guide's {TSM_GUIDE_FX} NT$/US$.",
         "2027-01-13", "TSMC December 2026 monthly revenue report / 6-K (~2027-01-08..11), pr.tsmc.com", 0.60,
         "demand"),
        ("TH03", "TSMC guides 2027 capital expenditure with a midpoint (or single figure) of at least US$80B (2026: "
                 "US$60-64B; brokers' October forecasts US$83-90B). NO if no 2027 figure is given.",
         "2027-01-19", "TSMC Q4-2026 earnings release, call and 6-K (~2027-01-14), investor.tsmc.com", 0.45, "demand"),
        ("TH04", "The FOMC raises the federal funds target range at its 2027-01-26/27 meeting (Polymarket priced a "
                 "25bp hike at 0.825 on 2026-12-18).",
         "2027-01-28", "FOMC statement, federalreserve.gov (2027-01-27)", 0.80, "policy"),
        ("TH05", f"Amphenol's Q4-2026 book-to-bill (orders / net sales) is at least 1.10 (Q3-2026: "
                 f"{v['aph_q3_btb']:.2f}; at the US${APH_Q4_GUIDE_MID_B:.1f}B sales-guide midpoint that needs orders "
                 f"of at least US${v['aph_orders_bar']:.2f}B).",
         "2027-02-01", "Amphenol Q4-2026 earnings release (2027-01-27, date verified)", 0.60, "cycle"),
        ("TH06", "Meta's first full-year 2027 capital-expenditure outlook has a midpoint (or single figure) of at "
                 "least US$200B (2026 outlook: US$135-145B; JPMorgan expects about US$255B). NO if no 2027 figure is "
                 "given.",
         "2027-02-05", "Meta Q4-2026 earnings release and prepared remarks (~2027-01-27), investor.atmeta.com", 0.60,
         "demand"),
        ("TH07", "Lumentum guides FQ3 FY27 (quarter to about March 2027) revenue with a midpoint of at least US$1.85B "
                 "(FQ2 guide: US$1.575-1.625B). NO if no revenue guide is given.",
         "2027-02-09", "Lumentum FQ2 FY27 earnings release / 8-K (~2027-02-02)", 0.50, "bottleneck"),
        ("TH08", "Lumentum's GAAP gross margin for FQ2 FY27, (revenue - cost of sales) / revenue, is at least 51.0% "
                 "(FQ1 FY27: 51.0%).",
         "2027-02-09", "Lumentum FQ2 FY27 earnings release / 10-Q (~2027-02-02)", 0.70, "bottleneck"),
        ("TH09", "Coherent reports FQ2 FY27 revenue of at least US$2.65B (guide US$2.55-2.75B).",
         "2027-02-10", "Coherent FQ2 FY27 earnings release / 8-K (~2027-02-03)", 0.70, "bottleneck"),
        ("TH10", "Alphabet's first full-year 2027 capital-expenditure outlook has a midpoint (or single figure) of at "
                 "least US$300B (2026 outlook: US$195-205B). NO if no 2027 figure is given.",
         "2027-02-10", "Alphabet Q4-2026 earnings call and release (~2027-02-03), abc.xyz/investor", 0.45, "demand"),
        ("TH11", f"Big-4 (MSFT, GOOGL, AMZN, META) cash purchases of property and equipment for calendar Q4-2026 total "
                 f"less than US${v['big4_q4_bar']:.1f}B, i.e. year-on-year growth below Q3-2026's "
                 f"+{100 * v['big4_q3_growth']:.1f}% (Q4-2025: US${v['big4_q4_2025']:.1f}B).",
         "2027-02-12", xbrl_src, 0.65, "demand"),
        ("TH12", "Arista reports Q4-2026 revenue of at least US$4.00B (guide US$3.9-4.0B).",
         "2027-02-17", "Arista Q4-2026 earnings release (~2027-02-09..11)", 0.65, "bottleneck"),
        ("TH13", f"NVIDIA reports FQ4 FY27 revenue of at least US${v['nvda_top']:.1f}B (the top of its "
                 f"US${NVDA_Q4_GUIDE_B:.0f}B +/-3% guide).",
         "2027-03-03", "NVIDIA FQ4 FY27 press release / 8-K (~2027-02-24)", 0.50, "demand"),
        ("TH14", "Broadcom reports FQ1 FY27 AI semiconductor revenue of at least US$26.0B (its guide; FQ4 FY26: "
                 "US$22.3B).",
         "2027-03-10", "Broadcom FQ1 FY27 earnings release (2027-03-03, date verified)", 0.75, "bottleneck"),
        ("TH15", "Ciena reports FQ1 FY27 revenue of at least US$1.85B (its guide).",
         "2027-03-18", "Ciena FQ1 FY27 earnings release / 8-K (~2027-03-04..11)", 0.60, "bottleneck"),
        ("TH16", f"Oracle's purchases of property and equipment for FQ3 FY27 (Dec 2026-Feb 2027) are at most "
                 f"US$20.0B (FQ2: US${ORCL_Q2_CAPEX_B:.1f}B; the reaffirmed FY27 guide of US$90-95B leaves "
                 f"US${v['orcl_h2_low']:.1f}-{v['orcl_h2_high']:.1f}B for the second half).",
         "2027-03-24", "Oracle FQ3 FY27 earnings release / 10-Q (~mid-March 2027)", 0.55, "financing"),
        ("TH17", "The Census M3 3-month book-to-bill of nondefense communications equipment (3-month sum of A34DNO / "
                 "3-month sum of A34DVS) is below 1.00 in at least one month from 2026-11 through 2027-04 (2026-10: "
                 "1.048; 2026-06 peak: 1.086).",
         "2027-06-15", "FRED series A34DNO and A34DVS, vintage of 2027-06-15", 0.40, "cycle"),
        ("TH18", "The ICE BofA US High Yield OAS is above 4.61% on at least one day from 2026-12-21 through "
                 "2027-06-30 (3.89% on 2026-12-16).",
         "2027-07-02", "FRED series BAMLH0A0HYM2", 0.25, "financing"),
        ("TH19", "At least one of S&P, Moody's or Fitch rates Oracle's senior unsecured debt below investment grade "
                 "(BB+/Ba1 or lower) by 2027-06-30 (now BBB- / Baa2 negative / BBB; Polymarket 0.215 on "
                 "2026-12-11).",
         "2027-07-01", "Rating-agency releases or Oracle SEC filings", 0.20, "financing"),
        ("TH20", "The FCC adopts a final rule or order (not a proposal) that bars new equipment authorizations or "
                 "imports of optical transceivers from Chinese manufacturers by 2027-06-30.",
         "2027-07-01", "FCC EDOCS and the Federal Register", 0.12, "policy"),
        ("TH21", "An equal-weight buy-and-hold basket of COHR, LITE, FN, AAOI and CIEN returns less than SMH from the "
                 "2026-12-17 close to the 2027-06-30 close (adjusted closes, dividends included).",
         "2027-07-01", "Yahoo Finance adjusted closes (live window, after the holdout)", 0.55, "bottleneck"),
        ("TH22", "NVIDIA reports FQ2 FY28 (quarter to about late July 2027) revenue of at least US$160B.",
         "2027-09-08", "NVIDIA FQ2 FY28 press release / 8-K (~late August 2027)", 0.55, "demand"),
        ("TH23", f"Big-4 cash purchases of property and equipment for January-September 2027 total at least "
                 f"US${v['big4_9m_2027_bar']:.1f}B (1.40x the US${v['big4_9m_2026']:.1f}B of 9M-2026).",
         "2027-11-10", xbrl_src.replace("Microsoft FQ2 FY27 for Oct-Dec", "Microsoft FQ3 FY27-FQ1 FY28 for Jan-Sep"),
         0.65, "demand"),
        ("TH24", "Marvell's acquisition of Lumentum is completed (closing announced) by 2027-12-31 (Marvell targets "
                 "end-CY2027; 1H CY2028 at announcement).",
         "2027-12-31", "Marvell or Lumentum press release / 8-K", 0.30, "policy"),
        ("TH25", "SMH's closing price on 2027-12-17 is above US$468.28 (its 2026-12-17 close).",
         "2027-12-20", "Nasdaq / Yahoo Finance closing price of SMH on 2027-12-17", 0.48, "cycle"),
    ]


def markdown_table(near_by: str = "2027-03-03") -> None:
    """Print the written CSV (read-only) as the THESIS.md table, with counts by leg and horizon."""
    df = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    assert list(df.columns) in (COLS, COLS_CHECKED), list(df.columns)
    p = df["prob"].astype(float)
    legs = df["leg"].value_counts()
    near = int((df["resolves_on"] <= near_by).sum())
    print(f"n {len(df)}")
    print(f"made_utc {', '.join(sorted(df['made_utc'].unique()))}")
    print(f"version {', '.join(sorted(df['version'].unique()))}")
    print("legs " + ", ".join(f"{k} {v}" for k, v in legs.items()))
    print(f"near {near} (resolve by {near_by}); later {len(df) - near}; mean prob {p.mean():.3f}")
    print()
    print("| id | Statement | Resolves on | Source | p | Leg |")
    print("|---|---|---|---|---|---|")
    for (_, r), pr in zip(df.iterrows(), p):
        st, src = (r[c].replace("|", "\\|") for c in ("statement", "source"))
        print(f"| {r['id']} | {st} | {r['resolves_on']} | {src} | {pr:.2f} | {r['leg']} |")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--markdown", action="store_true",
                    help="read the written CSV and print it as a markdown table with counts; writes nothing")
    a = ap.parse_args(argv)
    if a.markdown:
        markdown_table()
        return
    v = derived()
    print("derived thresholds:")
    for k, x in v.items():
        print(f"  {k:22s} {x:.4f}" if isinstance(x, float) else f"  {k:22s} {x}")
    P = predictions(v)
    ids = [p[0] for p in P]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert 12 <= len(P) <= 25, len(P)
    for pid, st, ro, src, pr, leg in P:
        d = dt.date.fromisoformat(ro)
        assert LO <= d <= HI, (pid, ro)
        assert 0 < pr < 1, (pid, pr)
        assert leg in LEGS, (pid, leg)
        assert "\n" not in st
    legs = pd.Series([p[5] for p in P]).value_counts()
    print(f"{len(P)} predictions; legs: {legs.to_dict()}; mean prob {np.mean([p[4] for p in P]):.3f}")
    for pid, st, ro, src, pr, leg in P:
        print(f"{pid} {ro} p={pr:.2f} {leg:10s} {st}")
    if a.dry_run:
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    have, checked = set(), False
    if OUT.exists():
        with open(OUT, newline="") as f:
            r = csv.DictReader(f)
            assert r.fieldnames in (COLS, COLS_CHECKED), f"unexpected header {r.fieldnames}"
            checked = r.fieldnames == COLS_CHECKED
            have = {row["id"] for row in r}
    new = [p for p in P if p[0] not in have]
    if not new:
        print(f"nothing to append: all {len(P)} ids already in {OUT}")
        return
    made = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_header = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(COLS)
        for pid, st, ro, src, pr, leg in new:
            w.writerow([pid, made, st, ro, src, f"{pr:.2f}", leg, VERSION] + ([""] if checked else []))
    print(f"appended {len(new)} rows at {made} to {OUT}")


if __name__ == "__main__":
    main()
