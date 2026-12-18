"""Track T3 of the AI-thesis study: demand, financing and policy/macro numbers.

Run (repo root):
    /home/user/.venv-edge/bin/python -I research/fy/code/thesis_t3_demand_financing.py

Every number quoted as "computed" in research/fy/thesis/T3_demand_financing_policy.md
comes from this script. Inputs:

  1. SEC XBRL facts. FACTS below is a transcription of the values returned by the
     Robinhood get_sec_filing_facts tool on 2026-12-17/18 (USD; filing accession
     numbers in FILINGS). If data/raw/thesis/t3/t3_sec_xbrl_facts_raw.csv (the raw
     tool records, git-ignored) is present, every FACTS value is checked against it.
  2. SOURCED: company guidance and third-party figures typed in from dated
     sources (URL and date on each row). These are inputs, not computations.
  3. data/raw/thesis/t3/silicondata_{h100,h200,b200,b300}_20261217.html: Silicon
     Data GPU rental index pages (fetched 2026-12-18 00:19 ET), 30 daily readings.
  4. data/raw/thesis/t3/treasury_par_2026.csv: US Treasury daily par yield curve
     2026 (fetched 2026-12-18 00:21 ET), last row 12/17/2026.
  5. data/raw/thesis/t3/fred_copy/{BAMLH0A0HYM2,BAMLH0A1HYBB,BAMLC0A4CBBB}.csv:
     FRED ICE BofA option-adjusted spreads, copied from data/raw/edge/fred/
     (downloaded there 2026-12-17 ~06:37 ET; direct FRED download failed from
     this session). Last observation 2026-12-15.

Outputs:
  research/fy/results/thesis_t3_numbers.json   (every computed number, with labels)
  research/fy/results/thesis_t3_capex_table.csv (company capex/OCF/debt table)

Hygiene (pre-registered leveraged-fund study, holdout 2019-01-02..2026-11-27):
  * No return of any leveraged fund or trading rule is computed anywhere here.
  * The leveraged-fund hurdle block is pure algebra on assumed inputs (no data).
  * Bond yields and spreads are market prices: any statistic that uses an
    observation inside 2019-01-02..2026-11-27 is labelled "HI" (holdout-informed).
    Observations after 2026-11-27 are the live, clean window.
  * GPU rental rates are service prices (non-security "pricing" evidence).
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "raw" / "thesis" / "t3"
OUT = REPO / "research" / "fy" / "results"
HOLDOUT_START = pd.Timestamp("2019-01-02")
HOLDOUT_END = pd.Timestamp("2026-11-27")
B = 1e9

# ---------------------------------------------------------------------------
# 1. SEC XBRL facts (USD). Keys: (ticker, concept, period, axes-tag).
#    period is "start/end" for flows, "end" for instants.
# ---------------------------------------------------------------------------
CIK = {
    "AAPL": "0000320193", "MSFT": "0000789019", "AMZN": "0001018724",
    "META": "0001326801", "ORCL": "0001341439", "GOOGL": "0001652044",
    "CRWV": "0001769628",
}
FILINGS = {  # filing_id prefix -> (ticker, form, accession, filed)
    "bd412e77": ("GOOGL", "10-Q Q3-2026", "0001652044-26-000084", "2026-10-28"),
    "5aed7835": ("GOOGL", "10-K FY2025", "0001652044-26-000018", "2026-02-04"),
    "2e886185": ("META", "10-Q Q3-2026", "0001628280-26-066773", "2026-10-21"),
    "45794731": ("META", "10-K FY2025", "0001628280-26-003942", "2026-01-28"),
    "62176567": ("AMZN", "10-Q Q3-2026", "0001018724-26-000040", "2026-10-29"),
    "36801073": ("AMZN", "10-K FY2025", "0001018724-26-000004", "2026-02-05"),
    "18375ef0": ("MSFT", "10-Q Q1-FY27", "0001193125-26-436133", "2026-10-28"),
    "09941627": ("MSFT", "10-K FY2026", "0001193125-26-323660", "2026-07-29"),
    "40cc0ab1": ("MSFT", "10-Q Q2-FY26", "0001193125-26-027207", "2026-01-28"),
    "7b687e8d": ("ORCL", "10-Q Q2-FY27", "0001193125-26-497485", "2026-12-15"),
    "4e08f6d0": ("ORCL", "10-K FY2026", "0001193125-26-277521", "2026-06-22"),
    "eee8b6e5": ("CRWV", "10-Q Q3-2026", "0001769628-26-000465", "2026-11-12"),
    "bab7568e": ("CRWV", "10-K FY2025", "0001769628-26-000104", "2026-03-02"),
    "b8059ffb": ("AAPL", "10-K FY2026", "0000320193-26-000026", "2026-11-03"),
}
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
OCF = "NetCashProvidedByUsedInOperatingActivities"
FACTS = {
    # Alphabet (calendar year)
    ("GOOGL", CAPEX, "2025-01-01/2025-12-31", ""): 91.447e9,
    ("GOOGL", CAPEX, "2025-01-01/2025-09-30", ""): 63.596e9,
    ("GOOGL", CAPEX, "2026-01-01/2026-09-30", ""): 131.953e9,
    ("GOOGL", CAPEX, "2024-01-01/2024-12-31", ""): 52.535e9,
    ("GOOGL", OCF, "2025-01-01/2025-12-31", ""): 164.713e9,
    ("GOOGL", OCF, "2025-01-01/2025-09-30", ""): 112.311e9,
    ("GOOGL", OCF, "2026-01-01/2026-09-30", ""): 127.149e9,
    ("GOOGL", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31", ""): 1.988e9,
    ("GOOGL", "FinanceLeasePrincipalPayments", "2025-01-01/2025-09-30", ""): 0.394e9,
    ("GOOGL", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30", ""): 1.950e9,
    ("GOOGL", "LongTermDebtNoncurrent", "2025-12-31", ""): 46.547e9,
    ("GOOGL", "LongTermDebtNoncurrent", "2026-09-30", ""): 125.102e9,
    ("GOOGL", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-12-31", ""): 45.709e9,
    ("GOOGL", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-09-30", ""): 39.810e9,
    ("GOOGL", "PaymentsForRepurchaseOfCommonStock", "2026-01-01/2026-09-30", ""): 0.0,
    ("GOOGL", "CashCashEquivalentsAndShortTermInvestments", "2025-12-31", ""): 126.843e9,
    ("GOOGL", "CashCashEquivalentsAndShortTermInvestments", "2026-09-30", ""): 265.098e9,
    # Meta (calendar year)
    ("META", CAPEX, "2025-01-01/2025-12-31", ""): 69.691e9,
    ("META", CAPEX, "2025-01-01/2025-09-30", ""): 48.308e9,
    ("META", CAPEX, "2026-01-01/2026-09-30", ""): 83.055e9,
    ("META", CAPEX, "2024-01-01/2024-12-31", ""): 37.256e9,
    ("META", OCF, "2025-01-01/2025-12-31", ""): 115.800e9,
    ("META", OCF, "2025-01-01/2025-09-30", ""): 79.586e9,
    ("META", OCF, "2026-01-01/2026-09-30", ""): 96.873e9,
    ("META", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31", ""): 2.524e9,
    ("META", "FinanceLeasePrincipalPayments", "2025-01-01/2025-09-30", ""): 1.770e9,
    ("META", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30", ""): 2.769e9,
    ("META", "LongTermDebtNoncurrent", "2025-12-31", ""): 58.744e9,
    ("META", "LongTermDebtNoncurrent", "2026-09-30", ""): 80.922e9,
    ("META", "ProceedsFromIssuanceOfLongTermDebt", "2026-01-01/2026-09-30", ""): 24.910e9,
    ("META", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-12-31", ""): 26.248e9,
    ("META", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-09-30", ""): 26.248e9,
    ("META", "PaymentsForRepurchaseOfCommonStock", "2026-01-01/2026-09-30", ""): 0.0,
    # Amazon (calendar year). Capex concept is PaymentsToAcquireProductiveAssets (gross).
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2025-01-01/2025-12-31", ""): 131.819e9,
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2025-01-01/2025-09-30", ""): 92.297e9,
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2026-01-01/2026-09-30", ""): 175.670e9,
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2026-07-01/2026-09-30", ""): 77.259e9,
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2025-10-01/2026-09-30", ""): 215.192e9,
    ("AMZN", "PaymentsToAcquireProductiveAssets", "2024-01-01/2024-12-31", ""): 82.999e9,
    ("AMZN", OCF, "2025-01-01/2025-12-31", ""): 139.514e9,
    ("AMZN", OCF, "2025-01-01/2025-09-30", ""): 85.055e9,
    ("AMZN", OCF, "2026-01-01/2026-09-30", ""): 113.841e9,
    ("AMZN", OCF, "2025-10-01/2026-09-30", ""): 168.300e9,
    ("AMZN", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31", ""): 1.557e9,
    ("AMZN", "FinanceLeasePrincipalPayments", "2025-01-01/2025-09-30", ""): 1.172e9,
    ("AMZN", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30", ""): 1.296e9,
    ("AMZN", "LongTermDebtNoncurrent", "2025-12-31", ""): 65.648e9,
    ("AMZN", "LongTermDebtNoncurrent", "2026-09-30", ""): 173.125e9,
    ("AMZN", "LongTermDebt", "2025-12-31", ""): 68.836e9,
    ("AMZN", "LongTermDebt", "2026-09-30", ""): 180.887e9,
    ("AMZN", "ProceedsFromIssuanceOfLongTermDebt", "2026-01-01/2026-09-30", ""): 115.100e9,
    ("AMZN", "ProceedsFromIssuanceOfLongTermDebt", "2025-10-01/2026-09-30", ""): 130.027e9,
    # Microsoft (fiscal year ends June 30)
    ("MSFT", CAPEX, "2024-07-01/2025-06-30", ""): 64.551e9,
    ("MSFT", CAPEX, "2025-07-01/2026-06-30", ""): 115.948e9,
    ("MSFT", CAPEX, "2024-07-01/2024-12-31", ""): 30.727e9,
    ("MSFT", CAPEX, "2025-07-01/2025-12-31", ""): 49.270e9,
    ("MSFT", CAPEX, "2025-07-01/2025-09-30", ""): 19.394e9,
    ("MSFT", CAPEX, "2026-07-01/2026-09-30", ""): 39.367e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2024-07-01/2025-06-30", ""): 20.511e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2025-07-01/2026-06-30", ""): 24.608e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2024-07-01/2024-12-31", ""): 10.767e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2025-07-01/2025-12-31", ""): 15.477e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2025-07-01/2025-09-30", ""): 9.147e9,
    ("MSFT", "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability", "2026-07-01/2026-09-30", ""): 5.192e9,
    ("MSFT", OCF, "2024-07-01/2025-06-30", ""): 136.162e9,
    ("MSFT", OCF, "2025-07-01/2026-06-30", ""): 182.935e9,
    ("MSFT", OCF, "2024-07-01/2024-12-31", ""): 56.471e9,
    ("MSFT", OCF, "2025-07-01/2025-12-31", ""): 80.815e9,
    ("MSFT", OCF, "2025-07-01/2025-09-30", ""): 45.057e9,
    ("MSFT", OCF, "2026-07-01/2026-09-30", ""): 58.000e9,
    ("MSFT", "LongTermDebtNoncurrent", "2025-12-31", ""): 35.425e9,
    ("MSFT", "LongTermDebtNoncurrent", "2026-09-30", ""): 31.090e9,
    # Oracle (fiscal year ends May 31)
    ("ORCL", CAPEX, "2024-06-01/2025-05-31", ""): 21.215e9,
    ("ORCL", CAPEX, "2025-06-01/2026-05-31", ""): 55.663e9,
    ("ORCL", CAPEX, "2025-06-01/2025-11-30", ""): 20.535e9,
    ("ORCL", CAPEX, "2026-06-01/2026-11-30", ""): 59.324e9,
    ("ORCL", OCF, "2025-06-01/2026-05-31", ""): 31.977e9,
    ("ORCL", OCF, "2025-06-01/2025-11-30", ""): 10.206e9,
    ("ORCL", OCF, "2026-06-01/2026-11-30", ""): 29.510e9,
    ("ORCL", "OperatingLeaseLiability", "2025-05-31", ""): 13.450e9,
    ("ORCL", "OperatingLeaseLiability", "2026-05-31", ""): 30.190e9,
    ("ORCL", "OperatingLeaseLiability", "2026-11-30", ""): 42.488e9,
    ("ORCL", "ProceedsFromIssuanceOfCommonStock", "2026-06-01/2026-11-30", ""): 29.786e9,
    ("ORCL", "RevenueRemainingPerformanceObligation", "2026-05-31", ""): 638.0e9,
    ("ORCL", "RevenueRemainingPerformanceObligation", "2026-11-30", ""): 638.0e9,
    # CoreWeave (calendar year)
    ("CRWV", CAPEX, "2025-01-01/2025-12-31", ""): 10.309e9,
    ("CRWV", CAPEX, "2025-01-01/2025-09-30", ""): 6.249e9,
    ("CRWV", CAPEX, "2026-01-01/2026-09-30", ""): 23.558e9,
    ("CRWV", OCF, "2025-01-01/2025-12-31", ""): 3.058e9,
    ("CRWV", OCF, "2026-01-01/2026-09-30", ""): 5.638e9,
    ("CRWV", "LongTermDebt", "2025-12-31", ""): 21.373e9,
    ("CRWV", "LongTermDebt", "2026-09-30", "Recourse"): 41.600e9,
    ("CRWV", "LongTermDebt", "2026-09-30", "Nonrecourse"): 5.273e9,
    ("CRWV", "LongTermDebtCurrent", "2026-09-30", "Recourse"): 9.183e9,
    ("CRWV", "LongTermDebtCurrent", "2026-09-30", "Nonrecourse"): 1.389e9,
    ("CRWV", "CashAndCashEquivalentsAtCarryingValue", "2026-09-30", ""): 4.122e9,
    ("CRWV", "RevenueRemainingPerformanceObligation", "2025-12-31", ""): 60.7e9,
    ("CRWV", "RevenueRemainingPerformanceObligation", "2026-09-30", ""): 132.3e9,
    # Apple (fiscal year ends late September)
    ("AAPL", CAPEX, "2024-09-29/2025-09-27", ""): 12.715e9,
    ("AAPL", CAPEX, "2025-09-28/2026-09-26", ""): 9.041e9,
    ("AAPL", OCF, "2025-09-28/2026-09-26", ""): 145.097e9,
}


def f(t, concept, period, axes=""):
    return FACTS[(t, concept, period, axes)]


def check_facts_against_raw() -> dict:
    """Compare every FACTS value with the raw tool records (if the raw file exists)."""
    path = RAW / "t3_sec_xbrl_facts_raw.csv"
    if not path.exists():
        return {"raw_file": str(path), "present": False}
    inv = {v: k for k, v in CIK.items()}
    raw = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            t = inv.get(r["cik"])
            per = r["period"].replace("T00:00:00", "")
            ax = r["axes"]
            tag = ""
            if "RecourseStatusAxis: RecourseMember" in ax:
                tag = "Recourse"
            elif "RecourseStatusAxis: NonrecourseMember" in ax:
                tag = "Nonrecourse"
            elif ax != "[]":
                continue
            raw.setdefault((t, r["concept"], per, tag), set()).add(float(r["value"]))
    missing, mismatched = [], []
    for k, v in FACTS.items():
        vals = raw.get(k)
        if not vals:
            missing.append("|".join(k))
        elif not any(abs(x - v) <= 0.5e6 for x in vals):
            mismatched.append({"key": "|".join(k), "facts": v, "raw": sorted(vals)})
    return {"raw_file": str(path.relative_to(REPO)), "present": True, "n_checked": len(FACTS),
            "missing_in_raw": missing, "mismatched": mismatched}


# ---------------------------------------------------------------------------
# 2. Sourced inputs (typed in; each with URL and date). Tags: P primary, S secondary,
#    U unverified lead. Values in USD bn unless the unit says otherwise.
# ---------------------------------------------------------------------------
SOURCED = {
    "msft_cy2026_capex_guide_incl_fl": (170.0, "P", "2026-10-28", "https://www.microsoft.com/en-us/investor/events/fy-2027/earnings-fy-2027-q1"),
    "msft_q1fy27_capex_company_incl_fl": (45.2, "P", "2026-10-28", "https://www.microsoft.com/en-us/investor/events/fy-2027/earnings-fy-2027-q1"),
    "googl_2026_capex_guide_lo": (195.0, "P", "2026-10-28", "https://www.fool.com/earnings/call-transcripts/2026/10/29/alphabet-googl-q3-2026-earnings-call-transcript/"),
    "googl_2026_capex_guide_hi": (205.0, "P", "2026-10-28", "same"),
    "meta_2026_capex_incl_fl_lo": (135.0, "P", "2026-10-21", "https://s21.q4cdn.com/399680738/files/content_files/META-Q3-2026-Prepared-Remarks.pdf"),
    "meta_2026_capex_incl_fl_hi": (145.0, "P", "2026-10-21", "same"),
    "amzn_2026_cash_capex_guide": (220.0, "S", "2026-10-29", "https://thenextweb.com/news/amazon-q3-earnings-aws-39-free-cash-flow-2027-capex"),
    "amzn_9m2026_net_capex": (172.188, "P", "2026-10-29", "AMZN 10-Q Q3-2026 (gross purchases less proceeds from sales and incentives)"),
    "amzn_q3_2026_cash_capex_cfo": (75.9, "S", "2026-10-29", "https://www.constellationr.com/insights/news/aws-q3-revenue-growth-surges-39-capex-stings-amazons-cash-flow"),
    "orcl_fy27_capex_lo": (90.0, "P", "2026-12-14", "https://www.prnewswire.com/news-releases/oracle-announces-strong-q2-results-beating-revenue-guidance-by-nearly-1-billion-302966986.html"),
    "orcl_fy27_capex_hi": (95.0, "P", "2026-12-14", "same"),
    "orcl_debt_2026_11_30": (134.9, "P", "2026-12-14", "same"),
    "orcl_debt_2026_05_31": (129.5, "P", "2026-12-14", "same"),
    "crwv_2026_capex_guide_lo": (37.0, "U", "2026-11-10", "CoreWeave Q3-2026 8-K (lead from repo scratch notes; not re-fetched)"),
    "crwv_2026_capex_guide_hi": (39.0, "U", "2026-11-10", "same"),
    "nbis_2026_capex_guide": (27.0, "P", "2026-11-12", "https://www.sec.gov/Archives/edgar/data/0001513845/000110465926126008/tm2629571d1_ex99-2.htm"),
    "nbis_2027_capex_lo": (40.0, "P", "2026-11-12", "same"),
    "nbis_2027_capex_hi": (45.0, "P", "2026-11-12", "same"),
    "nbis_2027_revenue_lo": (12.0, "P", "2026-11-12", "same"),
    "nbis_2027_revenue_hi": (13.0, "P", "2026-11-12", "same"),
    "xai_capex_q1_2026": (7.7, "S", "2026-08", "https://pitchbook.com/news/articles/xais-neocloud-pivot-eats-up-82-7-of-spacex-capex"),
    "xai_capex_q2_2026": (15.8, "S", "2026-08", "same"),
    "trendforce_9csp_2026": (946.0, "S", "2026-12-04", "https://www.trendforce.com/presscenter/news/20261204-13338.html (chart read)"),
    "trendforce_9csp_2027": (1464.0, "S", "2026-12-04", "same (text: ~US$1.46T, ~+55%)"),
    "trendforce_9csp_2027_oct": (1531.0, "S", "2026-10-14", "TrendForce October vintage (chart read)"),
    "trendforce_9csp_2028": (1670.0, "S", "2026-12-04", "same (text: ~US$1.67T, ~+14%)"),
    "ms_gapen_hyperscaler_2027": (1600.0, "S", "2026-12-10", "https://www.tikr.com/blog/1-6-trillion-in-hyperscaler-capex-in-2027-up-from-about-1-trillion-per-morgan-stanleys-mike-gapen"),
    "ms_gapen_hyperscaler_2026": (1000.0, "S", "2026-12-10", "same ('about a trillion this year')"),
    "jpm_meta_2027_capex": (255.0, "S", "2026-11-30", "https://www.tikr.com/blog/jpmorgan-sees-metas-2027-capex-hitting-255-billion-up-78-thats-a-big-problem-for-its-free-cash-flow"),
    "consensus_meta_2027_capex": (210.0, "S", "2026-11-30", "same"),
    "nvda_fq3fy27_revenue": (115.8, "P", "2026-11-17", "https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027"),
    "nvda_fq3fy27_datacenter": (107.6, "P", "2026-11-17", "same"),
    "nvda_fq4fy27_guide": (130.0, "P", "2026-11-17", "same (14-week quarter, no China DC compute assumed)"),
    "nvda_fy27_consensus_rev": (423.0, "S", "2026-12-12", "TIKR (link above)"),
    "nvda_fy28_consensus_rev": (727.0, "S", "2026-12-12", "TIKR (link above)"),
    "openai_annualized_rev_nov2026": (50.0, "S", "2026-12-04", "https://finance.yahoo.com/markets/stocks/articles/openai-stalled-near-50-billion-123812026.html (WSJ)"),
    "openai_compute_commitments_to_2030": (750.0, "S", "2026-12-09", "https://www.silicondata.com/blog/anthropic-s1-openai-compute-commitments (citing WSJ)"),
    "anthropic_runrate_2026_10_31": (81.0, "S", "2026-12-09", "Anthropic S-1/A via https://www.silicondata.com/blog/anthropic-s1-openai-compute-commitments"),
    "anthropic_runrate_end2025": (9.0, "S", "2026-12-09", "same"),
    "anthropic_rev_q1_2026": (4.7, "S", "2026-12-09", "same"),
    "anthropic_rev_q2_2026": (11.6, "S", "2026-12-09", "same"),
    "anthropic_rev_q3_2026": (17.0, "S", "2026-12-09", "same"),
    "anthropic_commitments_total": (900.9, "S", "2026-12-09", "same"),
    "anthropic_commitments_next12m": (70.7, "S", "2026-12-09", "same"),
    "googl_cloud_q3_2026_rev": (30.7, "P", "2026-10-28", "Alphabet Q3-2026 release/call"),
    "amzn_aws_q3_2026_rev": (46.0, "S", "2026-10-29", "constellationr (approx.)"),
    "orcl_oci_q2fy27_rev": (10.0, "P", "2026-12-14", "Oracle FQ2 FY27 release"),
    "googl_tokens_per_min_q3_2026": (32e9, "P", "2026-10-28", "https://blog.google/company-news/inside-google/message-ceo/alphabet-earnings-q3-2026/ (tokens/minute, 'nearly')"),
    "googl_tokens_per_min_q2_2026": (22e9, "S", "2026-07", "Alphabet Q2-2026 call (as recorded in session notes)"),
    "sequoia_2024_required_rev": (600.0, "P", "2024-06-20", "https://www.sequoiacap.com/article/ais-600b-question/"),
    "sequoia_2024_hole": (500.0, "P", "2024-06-20", "same"),
    "fed_target_lo": (4.00, "P", "2026-12-09", "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm"),
    "fed_target_hi": (4.25, "P", "2026-12-09", "same"),
    "sep_median_end2027": (4.6, "P", "2026-12-09", "https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20261209.htm"),
    "cpi_nov2026_yoy": (3.7, "S", "2026-12-10", "BLS CPI release 2026-12-10 (as recorded in session notes)"),
    "core_cpi_nov2026_yoy": (2.9, "S", "2026-12-10", "same"),
    "nvda_guarantees_max": (118.0, "S", "2026-12-09", "https://www.datacenterknowledge.com/data-center-chips/nvidia-ai-surge-comes-with-118-billion-in-guarantees"),
    "nvda_nonmarketable_now": (65.5, "P", "2026-11-17", "NVDA FQ3 FY27 release"),
    "nvda_nonmarketable_fy_end": (22.3, "P", "2026-11-17", "same"),
}


def s(key):
    return SOURCED[key][0]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def r3(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 3)


def pct(a, b):
    return r3(100.0 * (a / b - 1.0))


# ---------------------------------------------------------------------------
# 3. Demand: capex, cash flow, implied quarters, 2027 growth
# ---------------------------------------------------------------------------
def demand_block() -> dict:
    out = {}
    # Microsoft calendar-year conversions (FY ends June 30)
    msft_cy25_cash = f("MSFT", CAPEX, "2024-07-01/2025-06-30") - f("MSFT", CAPEX, "2024-07-01/2024-12-31") + f("MSFT", CAPEX, "2025-07-01/2025-12-31")
    fl = "RightOfUseAssetObtainedInExchangeForFinanceLeaseLiability"
    msft_cy25_fl = f("MSFT", fl, "2024-07-01/2025-06-30") - f("MSFT", fl, "2024-07-01/2024-12-31") + f("MSFT", fl, "2025-07-01/2025-12-31")
    msft_9m25_cash = f("MSFT", CAPEX, "2024-07-01/2025-06-30") - f("MSFT", CAPEX, "2024-07-01/2024-12-31") + f("MSFT", CAPEX, "2025-07-01/2025-09-30")
    msft_9m26_cash = f("MSFT", CAPEX, "2025-07-01/2026-06-30") - f("MSFT", CAPEX, "2025-07-01/2025-12-31") + f("MSFT", CAPEX, "2026-07-01/2026-09-30")
    msft_9m26_fl = f("MSFT", fl, "2025-07-01/2026-06-30") - f("MSFT", fl, "2025-07-01/2025-12-31") + f("MSFT", fl, "2026-07-01/2026-09-30")
    msft_cy25_ocf = f("MSFT", OCF, "2024-07-01/2025-06-30") - f("MSFT", OCF, "2024-07-01/2024-12-31") + f("MSFT", OCF, "2025-07-01/2025-12-31")
    msft_9m25_ocf = f("MSFT", OCF, "2024-07-01/2025-06-30") - f("MSFT", OCF, "2024-07-01/2024-12-31") + f("MSFT", OCF, "2025-07-01/2025-09-30")
    msft_9m26_ocf = f("MSFT", OCF, "2025-07-01/2026-06-30") - f("MSFT", OCF, "2025-07-01/2025-12-31") + f("MSFT", OCF, "2026-07-01/2026-09-30")

    amzn_capex = "PaymentsToAcquireProductiveAssets"
    rows = {
        "MSFT": dict(cy25_capex=msft_cy25_cash, cy25_fl=msft_cy25_fl, cy25_ocf=msft_cy25_ocf,
                     m9_25_capex=msft_9m25_cash, m9_25_ocf=msft_9m25_ocf,
                     m9_26_capex=msft_9m26_cash, m9_26_fl=msft_9m26_fl, m9_26_ocf=msft_9m26_ocf,
                     note="FY ends Jun-30; CY = FY - H1(FY) + H1(next FY); leases = ROU assets obtained under finance leases"),
        "GOOGL": dict(cy25_capex=f("GOOGL", CAPEX, "2025-01-01/2025-12-31"), cy25_fl=f("GOOGL", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31"),
                      cy25_ocf=f("GOOGL", OCF, "2025-01-01/2025-12-31"),
                      m9_25_capex=f("GOOGL", CAPEX, "2025-01-01/2025-09-30"), m9_25_ocf=f("GOOGL", OCF, "2025-01-01/2025-09-30"),
                      m9_26_capex=f("GOOGL", CAPEX, "2026-01-01/2026-09-30"), m9_26_fl=f("GOOGL", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30"),
                      m9_26_ocf=f("GOOGL", OCF, "2026-01-01/2026-09-30"),
                      note="leases = finance-lease principal payments"),
        "AMZN": dict(cy25_capex=f("AMZN", amzn_capex, "2025-01-01/2025-12-31"), cy25_fl=f("AMZN", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31"),
                     cy25_ocf=f("AMZN", OCF, "2025-01-01/2025-12-31"),
                     m9_25_capex=f("AMZN", amzn_capex, "2025-01-01/2025-09-30"), m9_25_ocf=f("AMZN", OCF, "2025-01-01/2025-09-30"),
                     m9_26_capex=f("AMZN", amzn_capex, "2026-01-01/2026-09-30"), m9_26_fl=f("AMZN", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30"),
                     m9_26_ocf=f("AMZN", OCF, "2026-01-01/2026-09-30"),
                     note="capex = PaymentsToAcquireProductiveAssets (gross); leases = finance-lease principal payments"),
        "META": dict(cy25_capex=f("META", CAPEX, "2025-01-01/2025-12-31"), cy25_fl=f("META", "FinanceLeasePrincipalPayments", "2025-01-01/2025-12-31"),
                     cy25_ocf=f("META", OCF, "2025-01-01/2025-12-31"),
                     m9_25_capex=f("META", CAPEX, "2025-01-01/2025-09-30"), m9_25_ocf=f("META", OCF, "2025-01-01/2025-09-30"),
                     m9_26_capex=f("META", CAPEX, "2026-01-01/2026-09-30"), m9_26_fl=f("META", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30"),
                     m9_26_ocf=f("META", OCF, "2026-01-01/2026-09-30"),
                     note="Meta's own capex definition adds finance-lease principal payments"),
    }
    table = []
    for t, d in rows.items():
        table.append({
            "ticker": t,
            "cy2025_capex_cash_bn": r3(d["cy25_capex"] / B),
            "cy2025_leases_bn": r3(d["cy25_fl"] / B),
            "cy2025_ocf_bn": r3(d["cy25_ocf"] / B),
            "cy2025_capex_to_ocf": r3(d["cy25_capex"] / d["cy25_ocf"]),
            "m9_2025_capex_cash_bn": r3(d["m9_25_capex"] / B),
            "m9_2026_capex_cash_bn": r3(d["m9_26_capex"] / B),
            "m9_capex_growth_pct": pct(d["m9_26_capex"], d["m9_25_capex"]),
            "m9_2026_leases_bn": r3(d["m9_26_fl"] / B),
            "m9_2026_ocf_bn": r3(d["m9_26_ocf"] / B),
            "m9_2026_capex_to_ocf": r3(d["m9_26_capex"] / d["m9_26_ocf"]),
            "m9_2026_capex_incl_leases_to_ocf": r3((d["m9_26_capex"] + d["m9_26_fl"]) / d["m9_26_ocf"]),
            "m9_2026_fcf_cash_bn": r3((d["m9_26_ocf"] - d["m9_26_capex"]) / B),
            "note": d["note"],
        })
    out["big4_table"] = table
    tot = lambda k: sum(d[k] for d in rows.values())
    out["big4_cy2025_capex_cash_bn"] = r3(tot("cy25_capex") / B)
    out["big4_cy2025_capex_incl_leases_bn"] = r3((tot("cy25_capex") + tot("cy25_fl")) / B)
    out["big4_cy2025_ocf_bn"] = r3(tot("cy25_ocf") / B)
    out["big4_cy2025_capex_to_ocf"] = r3(tot("cy25_capex") / tot("cy25_ocf"))
    out["big4_9m2025_capex_cash_bn"] = r3(tot("m9_25_capex") / B)
    out["big4_9m2026_capex_cash_bn"] = r3(tot("m9_26_capex") / B)
    out["big4_9m_capex_growth_pct"] = pct(tot("m9_26_capex"), tot("m9_25_capex"))
    out["big4_9m2025_capex_to_ocf"] = r3(tot("m9_25_capex") / tot("m9_25_ocf"))
    out["big4_9m2026_ocf_bn"] = r3(tot("m9_26_ocf") / B)
    out["big4_9m2026_capex_to_ocf"] = r3(tot("m9_26_capex") / tot("m9_26_ocf"))
    out["big4_9m2026_capex_incl_leases_to_ocf"] = r3((tot("m9_26_capex") + tot("m9_26_fl")) / tot("m9_26_ocf"))
    out["big4_9m2026_fcf_cash_bn"] = r3((tot("m9_26_ocf") - tot("m9_26_capex")) / B)
    out["big4_9m_ocf_growth_pct"] = pct(tot("m9_26_ocf"), tot("m9_25_ocf"))

    # Implied Q4-2026 capex from 2026 guides (company definitions)
    msft_9m26_incl = (msft_9m26_cash + msft_9m26_fl) / B
    out["msft_9m_cy2026_incl_leases_bn"] = r3(msft_9m26_incl)
    out["msft_implied_q4cy2026_incl_leases_bn"] = r3(s("msft_cy2026_capex_guide_incl_fl") - msft_9m26_incl)
    g9 = f("GOOGL", CAPEX, "2026-01-01/2026-09-30") / B
    out["googl_implied_q4_2026_bn"] = [r3(s("googl_2026_capex_guide_lo") - g9), r3(s("googl_2026_capex_guide_hi") - g9)]
    m9 = (f("META", CAPEX, "2026-01-01/2026-09-30") + f("META", "FinanceLeasePrincipalPayments", "2026-01-01/2026-09-30")) / B
    out["meta_9m2026_incl_fl_bn"] = r3(m9)
    out["meta_implied_q4_2026_incl_fl_bn"] = [r3(s("meta_2026_capex_incl_fl_lo") - m9), r3(s("meta_2026_capex_incl_fl_hi") - m9)]
    a9 = s("amzn_9m2026_net_capex")
    out["amzn_implied_q4_2026_net_bn_if_220"] = r3(s("amzn_2026_cash_capex_guide") - a9)
    out["amzn_implied_q4_vs_q3_pct_if_220"] = pct(s("amzn_2026_cash_capex_guide") - a9, s("amzn_q3_2026_cash_capex_cfo"))
    o_h1 = f("ORCL", CAPEX, "2026-06-01/2026-11-30") / B
    out["orcl_h1fy27_capex_bn"] = r3(o_h1)
    out["orcl_implied_h2fy27_capex_bn"] = [r3(s("orcl_fy27_capex_lo") - o_h1), r3(s("orcl_fy27_capex_hi") - o_h1)]
    out["orcl_ttm_capex_to_2026_11_bn"] = r3((f("ORCL", CAPEX, "2025-06-01/2026-05-31") - f("ORCL", CAPEX, "2025-06-01/2025-11-30") + f("ORCL", CAPEX, "2026-06-01/2026-11-30")) / B)
    out["orcl_fy26_capex_to_ocf"] = r3(f("ORCL", CAPEX, "2025-06-01/2026-05-31") / f("ORCL", OCF, "2025-06-01/2026-05-31"))
    out["orcl_h1fy27_over_h1fy26_capex_multiple"] = r3(f("ORCL", CAPEX, "2026-06-01/2026-11-30") / f("ORCL", CAPEX, "2025-06-01/2025-11-30"))
    out["crwv_cy2025_capex_to_ocf"] = r3(f("CRWV", CAPEX, "2025-01-01/2025-12-31") / f("CRWV", OCF, "2025-01-01/2025-12-31"))
    out["crwv_9m_capex_multiple"] = r3(f("CRWV", CAPEX, "2026-01-01/2026-09-30") / f("CRWV", CAPEX, "2025-01-01/2025-09-30"))
    out["googl_9m2026_avg_quarter_bn"] = r3(f("GOOGL", CAPEX, "2026-01-01/2026-09-30") / 3 / B)
    out["msft_q1fy27_xbrl_capex_incl_fl_bn"] = r3((f("MSFT", CAPEX, "2026-07-01/2026-09-30") + f("MSFT", fl, "2026-07-01/2026-09-30")) / B)
    c9 = f("CRWV", CAPEX, "2026-01-01/2026-09-30") / B
    out["crwv_9m2026_capex_cash_bn"] = r3(c9)
    out["crwv_cash_capex_gap_to_guide_bn"] = [r3(s("crwv_2026_capex_guide_lo") - c9), r3(s("crwv_2026_capex_guide_hi") - c9)]
    out["aapl_fy2026_capex_change_pct"] = pct(f("AAPL", CAPEX, "2025-09-28/2026-09-26"), f("AAPL", CAPEX, "2024-09-29/2025-09-27"))
    out["xai_h1_2026_capex_bn"] = r3(s("xai_capex_q1_2026") + s("xai_capex_q2_2026"))
    out["nbis_2027_capex_growth_pct_mid"] = pct((s("nbis_2027_capex_lo") + s("nbis_2027_capex_hi")) / 2, s("nbis_2026_capex_guide"))
    out["nbis_2027_capex_to_revenue_mid"] = r3(((s("nbis_2027_capex_lo") + s("nbis_2027_capex_hi")) / 2) / ((s("nbis_2027_revenue_lo") + s("nbis_2027_revenue_hi")) / 2))
    # 2027 growth implied by forecasts
    out["trendforce_2027_growth_pct_dec"] = pct(s("trendforce_9csp_2027"), s("trendforce_9csp_2026"))
    out["trendforce_2027_revision_pct_oct_to_dec"] = pct(s("trendforce_9csp_2027"), s("trendforce_9csp_2027_oct"))
    out["trendforce_2028_growth_pct"] = pct(s("trendforce_9csp_2028"), s("trendforce_9csp_2027"))
    out["ms_gapen_2027_growth_pct"] = pct(s("ms_gapen_hyperscaler_2027"), s("ms_gapen_hyperscaler_2026"))
    meta_mid = (s("meta_2026_capex_incl_fl_lo") + s("meta_2026_capex_incl_fl_hi")) / 2
    out["meta_2027_growth_pct_jpm"] = pct(s("jpm_meta_2027_capex"), meta_mid)
    out["meta_2027_growth_pct_consensus"] = pct(s("consensus_meta_2027_capex"), meta_mid)
    out["nvda_fy28_consensus_growth_pct"] = pct(s("nvda_fy28_consensus_rev"), s("nvda_fy27_consensus_rev"))
    # token throughput
    tpm = s("googl_tokens_per_min_q3_2026")
    out["googl_tokens_per_month_quadrillion"] = r3(tpm * 60 * 24 * 30 / 1e15)
    out["googl_tokens_qoq_growth_pct_from_recorded_q2"] = pct(tpm, s("googl_tokens_per_min_q2_2026"))
    return out


# ---------------------------------------------------------------------------
# 4. Revenue vs capex: Sequoia's "$600B question" with current numbers
# ---------------------------------------------------------------------------
def sequoia_block() -> dict:
    out = {"method": "Sequoia (D. Cahn, 2024-06-20): NVIDIA run-rate revenue x2 (GPUs ~half of data-center TCO) x2 (50% gross margin for the GPU's end user) = AI revenue needed"}
    dc_rr = s("nvda_fq3fy27_datacenter") * 4
    tot_rr = s("nvda_fq4fy27_guide") * 4
    tot_rr_14w = s("nvda_fq4fy27_guide") * 52 / 14
    dc_share = s("nvda_fq3fy27_datacenter") / s("nvda_fq3fy27_revenue")
    out["nvda_dc_runrate_fq3_bn"] = r3(dc_rr)
    out["nvda_total_runrate_fq4guide_bn"] = r3(tot_rr)
    out["nvda_total_runrate_fq4guide_14wk_adj_bn"] = r3(tot_rr_14w)
    out["nvda_dc_share_fq3"] = r3(dc_share)
    req = {
        "dc_fq3": dc_rr * 4,
        "dc_fq4guide_14wk": tot_rr_14w * dc_share * 4,
        "total_fq4guide_unadjusted": tot_rr * 4,
    }
    out["required_ai_revenue_bn"] = {k: r3(v) for k, v in req.items()}
    out["multiple_of_2024_600bn"] = {k: r3(v / s("sequoia_2024_required_rev")) for k, v in req.items()}
    labs = s("openai_annualized_rev_nov2026") + s("anthropic_runrate_2026_10_31")
    clouds = 4 * (s("googl_cloud_q3_2026_rev") + s("amzn_aws_q3_2026_rev") + s("orcl_oci_q2fy27_rev"))
    out["labs_runrate_bn_openai_plus_anthropic"] = r3(labs)
    out["cloud_runrate_bn_gcp_aws_oci_x4"] = r3(clouds)
    base = req["dc_fq3"]
    out["gap_vs_labs_only_bn"] = r3(base - labs)
    out["gap_vs_labs_plus_clouds_bn"] = r3(base - labs - clouds)
    out["coverage_labs_only"] = r3(labs / base)
    out["coverage_labs_plus_clouds"] = r3((labs + clouds) / base)
    out["sequoia_2024_coverage"] = r3(1 - s("sequoia_2024_hole") / s("sequoia_2024_required_rev"))
    # if NVIDIA's FY to Jan-2028 consensus revenue is the run-rate, the same x2 x2 bar becomes:
    out["required_ai_revenue_on_fy28_consensus_bn"] = {
        "total_revenue_basis": r3(s("nvda_fy28_consensus_rev") * 4),
        "dc_share_basis": r3(s("nvda_fy28_consensus_rev") * dc_share * 4),
    }
    out["caveat"] = ("cloud revenue includes the labs' compute spend (double count, which flatters coverage); "
                     "first-party AI revenue inside ads, Office and search is not separable; NVIDIA run-rate "
                     "also funds inference capacity whose payback is >1 year; this is an order-of-magnitude check, not a forecast")
    # growth of revenue vs growth of capex
    q1, q3 = s("anthropic_rev_q1_2026"), s("anthropic_rev_q3_2026")
    out["anthropic_q3_over_q1_multiple"] = r3(q3 / q1)
    out["anthropic_runrate_multiple_end2025_to_oct2026"] = r3(s("anthropic_runrate_2026_10_31") / s("anthropic_runrate_end2025"))
    out["anthropic_9m2026_revenue_bn"] = r3(s("anthropic_rev_q1_2026") + s("anthropic_rev_q2_2026") + q3)
    out["anthropic_commitments_years_of_runrate"] = r3(s("anthropic_commitments_total") / s("anthropic_runrate_2026_10_31"))
    out["anthropic_next12m_commitments_share_of_runrate"] = r3(s("anthropic_commitments_next12m") / s("anthropic_runrate_2026_10_31"))
    out["openai_commitments_years_of_runrate"] = r3(s("openai_compute_commitments_to_2030") / s("openai_annualized_rev_nov2026"))
    return out


# ---------------------------------------------------------------------------
# 5. GPU rental prices (Silicon Data index pages)
# ---------------------------------------------------------------------------
MONTHS = {"Nov": 11, "Dec": 12}


def parse_silicondata(path: Path) -> pd.Series:
    t = path.read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"<script.*?</script>", " ", t, flags=re.S)
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " | ", t)
    t = re.sub(r"(\s*\|\s*)+", " | ", t)
    vals = {}
    for mon, day, price in re.findall(r"(Nov|Dec) (\d{1,2}), 2026 \| \$?(\d+\.\d+)", t):
        vals[pd.Timestamp(2026, MONTHS[mon], int(day))] = float(price)
    return pd.Series(vals).sort_index()


def gpu_block() -> dict:
    out = {}
    for g in ["h100", "h200", "b200", "b300"]:
        p = RAW / f"silicondata_{g}_20261217.html"
        if not p.exists():
            out[g] = {"error": f"missing {p}"}
            continue
        ser = parse_silicondata(p)
        last_d = ser.index.max()
        wk = ser[ser.index <= last_d - pd.Timedelta(days=7)]
        out[g] = {
            "n_days": int(ser.size),
            "first_date": str(ser.index.min().date()), "first_usd_hr": r3(ser.iloc[0]),
            "last_date": str(last_d.date()), "last_usd_hr": r3(ser.iloc[-1]),
            "chg_30d_pct": pct(ser.iloc[-1], ser.iloc[0]),
            "chg_7d_pct": pct(ser.iloc[-1], wk.iloc[-1]) if len(wk) else None,
            "min_usd_hr": r3(ser.min()), "max_usd_hr": r3(ser.max()),
            "live_window_chg_pct_since_2026_11_27": pct(ser.iloc[-1], ser[ser.index <= HOLDOUT_END].iloc[-1]),
        }
    out["note"] = "Silicon Data neocloud rental index, USD per GPU-hour; service prices, not security prices"
    return out


# ---------------------------------------------------------------------------
# 6. Rates, spreads, Fed path
# ---------------------------------------------------------------------------
def treasury_block() -> dict:
    p = RAW / "treasury_par_2026.csv"
    df = pd.read_csv(p)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.set_index("Date").sort_index()
    out = {"source": "https://home.treasury.gov daily par yield curve CSV, 2026 (fetched 2026-12-18 00:21 ET)"}
    last = df.index.max()
    base = df[df.index <= HOLDOUT_END].index.max()
    for col, key in [("3 Mo", "3m"), ("2 Yr", "2y"), ("10 Yr", "10y"), ("30 Yr", "30y")]:
        ser = df[col].astype(float)
        ho = ser[ser.index <= HOLDOUT_END]
        out[key] = {
            "last_date": str(last.date()), "last": r3(ser.loc[last]),
            "prev": r3(ser.iloc[-2]), "chg_1d_bp": r3(100 * (ser.iloc[-1] - ser.iloc[-2])),
            "base_2026_11_27": r3(ser.loc[base]),
            "live_chg_since_2026_11_27_bp": r3(100 * (ser.loc[last] - ser.loc[base])),
            "live_max_after_2026_11_27": r3(ser[ser.index > HOLDOUT_END].max()),
            "HI_2026_max_to_11_27": r3(ho.max()), "HI_2026_max_date": str(ho.idxmax().date()),
            "HI_2026_min_to_11_27": r3(ho.min()), "HI_2026_min_date": str(ho.idxmin().date()),
            "HI_start_2026": r3(ser.iloc[0]), "HI_start_date": str(ser.index[0].date()),
        }
    out["2s30s_bp_last"] = r3(100 * (df["30 Yr"].iloc[-1] - df["2 Yr"].iloc[-1]))
    out["2s10s_bp_last"] = r3(100 * (df["10 Yr"].iloc[-1] - df["2 Yr"].iloc[-1]))
    out["3m_bill_vs_fed_mid_bp"] = r3(100 * (df["3 Mo"].iloc[-1] - (s("fed_target_lo") + s("fed_target_hi")) / 2))
    return out


def fred_series(name: str) -> pd.Series:
    p = RAW / "fred_copy" / f"{name}.csv"
    df = pd.read_csv(p)
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    ser = pd.to_numeric(df[name], errors="coerce")
    ser.index = df["observation_date"]
    return ser.dropna()


def credit_block() -> dict:
    out = {"source": "FRED ICE BofA OAS (copied from data/raw/edge/fred, downloaded 2026-12-17)"}
    for name in ["BAMLH0A0HYM2", "BAMLH0A1HYBB", "BAMLC0A4CBBB"]:
        ser = fred_series(name)
        last_d = ser.index.max()
        ho = ser[ser.index <= HOLDOUT_END]
        live = ser[ser.index > HOLDOUT_END]
        base = ho.iloc[-1]
        d = {
            "last_date": str(last_d.date()), "last_pct": r3(ser.iloc[-1]),
            "base_2026_11_27_pct": r3(base), "base_date": str(ho.index.max().date()),
            "live_chg_bp": r3(100 * (ser.iloc[-1] - base)),
            "live_max_pct": r3(live.max()) if len(live) else None,
            "live_min_pct": r3(live.min()) if len(live) else None,
            "HI_first_date_in_file": str(ser.index.min().date()),
            "HI_pctile_of_last_vs_file_history": r3(100 * (ser < ser.iloc[-1]).mean()),
            "HI_2026_max_to_11_27": r3(ho[ho.index >= "2026-01-01"].max()),
            "HI_2026_max_date": str(ho[ho.index >= "2026-01-01"].idxmax().date()),
            "HI_2026_min_to_11_27": r3(ho[ho.index >= "2026-01-01"].min()),
            "HI_max_in_file": r3(ho.max()), "HI_max_in_file_date": str(ho.idxmax().date()),
        }
        if name == "BAMLH0A0HYM2":
            d["gap_to_4_61_bp"] = r3(100 * (4.61 - ser.iloc[-1]))
            d["live_days_above_4_61"] = int((live > 4.61).sum())
            d["live_rise_from_live_min_bp"] = r3(100 * (ser.iloc[-1] - live.min()))
            d["live_min_dates"] = [str(x.date()) for x in live[live == live.min()].index]
            d["live_sessions_since_last_min"] = int((live.index > live[live == live.min()].index.max()).sum())
            # 4.61 is the 2025-04-07 peak per research/edge/PRESSURE.md; check it in the file
            if pd.Timestamp("2025-04-07") in ser.index:
                d["HI_value_2025_04_07"] = r3(ser.loc[pd.Timestamp("2025-04-07")])
            last10 = ser.iloc[-10:]
            d["live_last10"] = {str(k.date()): r3(v) for k, v in last10.items()}
        out[name] = d
    return out


def fed_block() -> dict:
    mid = (s("fed_target_lo") + s("fed_target_hi")) / 2
    return {
        "target_mid_pct": r3(mid),
        "sep_median_end2027_pct": s("sep_median_end2027"),
        "implied_2027_change_bp": r3(100 * (s("sep_median_end2027") - mid)),
        "implied_25bp_hikes": r3((s("sep_median_end2027") - mid) / 0.25),
        "real_policy_rate_vs_headline_cpi_pct": r3(mid - s("cpi_nov2026_yoy")),
        "real_policy_rate_vs_core_cpi_pct": r3(mid - s("core_cpi_nov2026_yoy")),
    }


# ---------------------------------------------------------------------------
# 7. Financing: debt build-up, buybacks, Oracle, CoreWeave, NVIDIA
# ---------------------------------------------------------------------------
def financing_block() -> dict:
    out = {}
    dd = {}
    for t, (a, b_) in {
        "GOOGL": ("2025-12-31", "2026-09-30"), "META": ("2025-12-31", "2026-09-30"),
        "AMZN": ("2025-12-31", "2026-09-30"), "MSFT": ("2025-12-31", "2026-09-30"),
    }.items():
        v0 = f(t, "LongTermDebtNoncurrent", a)
        v1 = f(t, "LongTermDebtNoncurrent", b_)
        dd[t] = {"ltd_noncurrent_2025_12_31_bn": r3(v0 / B), "ltd_noncurrent_2026_09_30_bn": r3(v1 / B),
                 "chg_bn": r3((v1 - v0) / B), "multiple": r3(v1 / v0)}
    crwv1 = f("CRWV", "LongTermDebt", "2026-09-30", "Recourse") + f("CRWV", "LongTermDebt", "2026-09-30", "Nonrecourse")
    crwv0 = f("CRWV", "LongTermDebt", "2025-12-31")
    dd["CRWV"] = {"ltd_total_2025_12_31_bn": r3(crwv0 / B), "ltd_total_2026_09_30_bn": r3(crwv1 / B),
                  "chg_bn": r3((crwv1 - crwv0) / B), "multiple": r3(crwv1 / crwv0)}
    out["debt_change_9m2026"] = dd
    out["big4_ltd_noncurrent_chg_9m2026_bn"] = r3(sum(v["chg_bn"] for k, v in dd.items() if k != "CRWV"))
    out["big4_plus_crwv_debt_chg_9m2026_bn"] = r3(sum(v["chg_bn"] for v in dd.values()))
    out["buybacks_bn"] = {
        "GOOGL_9m2025": r3(f("GOOGL", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-09-30") / B),
        "GOOGL_9m2026": r3(f("GOOGL", "PaymentsForRepurchaseOfCommonStock", "2026-01-01/2026-09-30") / B),
        "META_9m2025": r3(f("META", "PaymentsForRepurchaseOfCommonStock", "2025-01-01/2025-09-30") / B),
        "META_9m2026": r3(f("META", "PaymentsForRepurchaseOfCommonStock", "2026-01-01/2026-09-30") / B),
    }
    out["googl_cash_st_inv_chg_9m2026_bn"] = r3((f("GOOGL", "CashCashEquivalentsAndShortTermInvestments", "2026-09-30") - f("GOOGL", "CashCashEquivalentsAndShortTermInvestments", "2025-12-31")) / B)
    out["amzn_debt_proceeds_9m2026_bn"] = r3(f("AMZN", "ProceedsFromIssuanceOfLongTermDebt", "2026-01-01/2026-09-30") / B)
    out["amzn_debt_proceeds_ttm_2026_09_bn"] = r3(f("AMZN", "ProceedsFromIssuanceOfLongTermDebt", "2025-10-01/2026-09-30") / B)
    out["amzn_ttm_capex_gross_to_ocf"] = r3(f("AMZN", "PaymentsToAcquireProductiveAssets", "2025-10-01/2026-09-30") / f("AMZN", OCF, "2025-10-01/2026-09-30"))
    out["amzn_ttm_fcf_gross_bn"] = r3((f("AMZN", OCF, "2025-10-01/2026-09-30") - f("AMZN", "PaymentsToAcquireProductiveAssets", "2025-10-01/2026-09-30")) / B)
    # Oracle
    o_ocf, o_cap = f("ORCL", OCF, "2026-06-01/2026-11-30"), f("ORCL", CAPEX, "2026-06-01/2026-11-30")
    out["orcl"] = {
        "h1fy27_ocf_bn": r3(o_ocf / B), "h1fy27_capex_bn": r3(o_cap / B),
        "h1fy27_fcf_bn": r3((o_ocf - o_cap) / B), "h1fy27_capex_to_ocf": r3(o_cap / o_ocf),
        "h1fy27_equity_raised_bn": r3(f("ORCL", "ProceedsFromIssuanceOfCommonStock", "2026-06-01/2026-11-30") / B),
        "op_lease_liab_multiple_2025_05_to_2026_11": r3(f("ORCL", "OperatingLeaseLiability", "2026-11-30") / f("ORCL", "OperatingLeaseLiability", "2025-05-31")),
        "op_lease_liab_2026_11_30_bn": r3(f("ORCL", "OperatingLeaseLiability", "2026-11-30") / B),
        "debt_chg_2026_05_to_11_bn": r3(s("orcl_debt_2026_11_30") - s("orcl_debt_2026_05_31")),
        "debt_to_rpo": r3(s("orcl_debt_2026_11_30") / (f("ORCL", "RevenueRemainingPerformanceObligation", "2026-11-30") / B)),
        "rpo_chg_2026_05_to_11_bn": r3((f("ORCL", "RevenueRemainingPerformanceObligation", "2026-11-30") - f("ORCL", "RevenueRemainingPerformanceObligation", "2026-05-31")) / B),
    }
    # CoreWeave
    c_ocf, c_cap = f("CRWV", OCF, "2026-01-01/2026-09-30"), f("CRWV", CAPEX, "2026-01-01/2026-09-30")
    cur = f("CRWV", "LongTermDebtCurrent", "2026-09-30", "Recourse") + f("CRWV", "LongTermDebtCurrent", "2026-09-30", "Nonrecourse")
    out["crwv"] = {
        "m9_2026_capex_to_ocf": r3(c_cap / c_ocf), "m9_2026_fcf_bn": r3((c_ocf - c_cap) / B),
        "current_debt_2026_09_30_bn": r3(cur / B), "cash_2026_09_30_bn": r3(f("CRWV", "CashAndCashEquivalentsAtCarryingValue", "2026-09-30") / B),
        "current_debt_to_cash": r3(cur / f("CRWV", "CashAndCashEquivalentsAtCarryingValue", "2026-09-30")),
        "debt_to_rpo": r3(crwv1 / f("CRWV", "RevenueRemainingPerformanceObligation", "2026-09-30")),
        "rpo_multiple_2025_12_to_2026_09": r3(f("CRWV", "RevenueRemainingPerformanceObligation", "2026-09-30") / f("CRWV", "RevenueRemainingPerformanceObligation", "2025-12-31")),
    }
    # NVIDIA vendor financing scale
    out["nvda"] = {
        "guarantees_to_annualized_fq3_revenue": r3(s("nvda_guarantees_max") / (4 * s("nvda_fq3fy27_revenue"))),
        "nonmarketable_multiple_vs_fy_end": r3(s("nvda_nonmarketable_now") / s("nvda_nonmarketable_fy_end")),
    }
    return out


# ---------------------------------------------------------------------------
# 8. Leveraged-fund hurdle arithmetic (assumed inputs only; no data, no returns)
# ---------------------------------------------------------------------------
def hurdle_block(r_bill: float) -> dict:
    """g_L - g_1 = (L-1)(mu-r) - (L^2-1) sigma^2/2 - (L-1)s - (ER_L - ER_1).
    L beats 1x iff mu - r > (L+1) sigma^2/2 + s + (ER_L-ER_1)/(L-1).
    Kelly leverage L* = (mu - r - s)/sigma^2.  Inputs below are ASSUMPTIONS."""
    rows = []
    for L, er in [(2, 0.0095), (3, 0.0095)]:
        for sig in [0.20, 0.35, 0.50, 0.65]:
            for spread in [0.005, 0.010, 0.020]:
                need = (L + 1) * sig ** 2 / 2 + spread + er / (L - 1)
                rows.append({"L": L, "sigma": sig, "financing_spread": spread, "ER_L": er,
                             "required_mu_minus_r": r3(need),
                             "required_mu_nominal_at_bill": r3(need + r_bill)})
    kelly = []
    for sig in [0.20, 0.35, 0.50, 0.65]:
        for excess in [0.05, 0.10, 0.20]:
            for spread in [0.005, 0.010, 0.020]:
                kelly.append({"sigma": sig, "mu_minus_r": excess, "financing_spread": spread,
                              "kelly_L": r3((excess - spread) / sig ** 2)})
    return {"r_bill_used": r3(r_bill), "beat_1x": rows, "kelly": kelly,
            "note": "illustrative algebra on assumed sigma, spread and expense ratio; not an estimate of any fund's return"}


def main() -> None:
    res = {"generated_by": "research/fy/code/thesis_t3_demand_financing.py",
           "as_of": "2026-12-18 ET (inputs through 2026-12-17)"}
    res["facts_check"] = check_facts_against_raw()
    res["demand"] = demand_block()
    res["sequoia_update"] = sequoia_block()
    res["gpu_rental"] = gpu_block()
    res["treasury"] = treasury_block()
    res["credit_spreads"] = credit_block()
    res["fed"] = fed_block()
    res["financing"] = financing_block()
    res["lev_hurdle"] = hurdle_block(res["treasury"]["3m"]["last"] / 100.0)
    res["sourced_inputs"] = {k: {"value": v[0], "tag": v[1], "date": v[2], "source": v[3]} for k, v in SOURCED.items()}
    res["filings"] = {k: {"ticker": v[0], "form": v[1], "accession": v[2], "filed": v[3]} for k, v in FILINGS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thesis_t3_numbers.json").write_text(json.dumps(res, indent=1, default=str))
    pd.DataFrame(res["demand"]["big4_table"]).to_csv(OUT / "thesis_t3_capex_table.csv", index=False)
    # console summary
    fc = res["facts_check"]
    print("facts check:", {k: (len(v) if isinstance(v, list) else v) for k, v in fc.items()})
    d = res["demand"]
    for k in ["big4_cy2025_capex_cash_bn", "big4_9m2025_capex_cash_bn", "big4_9m2026_capex_cash_bn", "big4_9m_capex_growth_pct",
              "big4_cy2025_capex_to_ocf", "big4_9m2025_capex_to_ocf", "big4_9m2026_capex_to_ocf", "big4_9m2026_capex_incl_leases_to_ocf",
              "big4_9m2026_fcf_cash_bn", "big4_9m_ocf_growth_pct", "msft_implied_q4cy2026_incl_leases_bn", "googl_implied_q4_2026_bn",
              "meta_implied_q4_2026_incl_fl_bn", "amzn_implied_q4_2026_net_bn_if_220", "amzn_implied_q4_vs_q3_pct_if_220",
              "orcl_implied_h2fy27_capex_bn", "orcl_ttm_capex_to_2026_11_bn", "crwv_cash_capex_gap_to_guide_bn",
              "trendforce_2027_growth_pct_dec", "trendforce_2027_revision_pct_oct_to_dec", "ms_gapen_2027_growth_pct",
              "meta_2027_growth_pct_jpm", "meta_2027_growth_pct_consensus", "nbis_2027_capex_growth_pct_mid",
              "nbis_2027_capex_to_revenue_mid", "xai_h1_2026_capex_bn", "aapl_fy2026_capex_change_pct",
              "googl_tokens_per_month_quadrillion", "nvda_fy28_consensus_growth_pct"]:
        print(f"demand.{k} = {d[k]}")
    for row in d["big4_table"]:
        print("  ", row)
    print("sequoia:", json.dumps(res["sequoia_update"], indent=0))
    print("gpu:", json.dumps(res["gpu_rental"], indent=0))
    print("treasury:", json.dumps(res["treasury"], indent=0))
    print("credit:", json.dumps(res["credit_spreads"], indent=0))
    print("fed:", res["fed"])
    print("financing:", json.dumps(res["financing"], indent=0))
    hb = res["lev_hurdle"]
    print("hurdle r_bill:", hb["r_bill_used"])
    for row in hb["beat_1x"]:
        if row["financing_spread"] == 0.01:
            print("  beat1x", row)
    for row in hb["kelly"]:
        if row["financing_spread"] == 0.01:
            print("  kelly", row)


if __name__ == "__main__":
    main()
