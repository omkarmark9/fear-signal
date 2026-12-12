"""Edge ask 4: advance estimates (nowcasts) of AI supply-chain numbers, with error bars, mapped to the
company guidance each one moves (research/edge/SUPPLY.md has the method, formulas, sources and limits).

Series (one predictive distribution each; intervals = point + out-of-sample errors of the SAME procedure on
past releases, rolling origin; nothing is fitted on outcomes released after FIT_END = 2026-11-27):

  memory  TrendForce quarterly contract-price forecasts (card C2: 1Q27 conventional DRAM midpoint <= 0% / >= +10%;
          Total NAND Flash midpoint <= 0%). The first 1Q27 prints (DRAM up 3~8%, 2026-11-27; NAND down 0~5%,
          2026-11-19) were early special releases; they are written as observed records (no_score), and the
          regular quarterly table (expected 12-29..01-06; grades C2), the range in force at the 2026-12-30 kill-test
          time and the later "realized" print are nowcast. DRAMeXchange December month-end contract fixings.
  gpu     Silicon Data rental indices (card C10: B200 >= $7.50 and H100 >= $3.25 by 2027-01-15; random walk, no
          drift carried forward, the Silicon Data check's choice) and the Ornn OCPI monthly averages that
          Polymarket lists (level + AR(1), half the trailing slope carried forward, the Ornn check's choice).
  korea   December semiconductor (and total) exports, conditioned on the Korea Customs Service 1-10 and
          1-20 day prints (ratio estimator on year-over-year growth).
  tsmc    December revenue and 4Q26 US$ revenue vs the US$52.3-54.3B guide (combination of a within-quarter
          ratio and the guidance anchor; FX from FRED DEXTAUS).
  odm     Hon Hai, Quanta, Wistron, Wiwynn, Inventec, Gigabyte December sales (seasonal ratio + YoY
          persistence combination, MOPS history).
  capex   MSFT, GOOGL, AMZN, META, ORCL next-quarter cash capex (guide-anchored where a full-year guide pins the
          quarter: GOOGL, META, AMZN; run-rate otherwise: MSFT, ORCL; Polymarket "Amazon 2026 capex" as the market).

CLI (unattended, < 3 minutes from cached data; refreshes a source only when a new release is due):
  python -m research.edge.supply --origin YYYY-MM-DD --run am|pm --out PATH [--refresh auto|never|force]
  python -m research.edge.supply --validate          (rolling-origin evaluation -> results/supply_validation.json)
Writes PATH (tidy CSV, one row per (key, event)) and PATH with .manifest.json. Raw data and caches live in the
git-ignored data/raw/edge/supply/ with fetch timestamps. Nothing here places orders.

Row conventions: probabilities of events not yet decided are clipped to [0.02, 0.98] (raw value kept in the flag
p_clipped_raw); rows flagged no_score are records or fragile numbers, not forecasts to score (decided rows and
benchmark rows included); undercovered_cov90=x marks a procedure whose out-of-sample 90% coverage is below 0.85.
--origin is the information date (the New York date the run is made; edgerun passes it); horizon_sessions counts
NYSE sessions after the run's base session (the file origin t0: the session before the origin for --run am, the
origin itself for --run pm) up to exit_day, and info_date / base_session are written on every row. A forecast whose
exit_day is before the information date is not written; one resolving on the information date before the run
(Asian releases) is flagged exit_day_reached;no_score. Inputs are filtered to what was public at the origin; a
back-dated --origin (before today's New York date) gives a replay: market column blank, rows flagged
backdated_replay;no_score (caches keep only the latest vintage of each value and filter by date, not time).
Market column (Polymarket, Kalshi): the bid/ask midpoint only when both sides are quoted, the spread is <= 0.10 and
(Polymarket) liquidity >= $500, from a quote fetched before the run and less than 6 h old; otherwise blank, with
bid/ask/last/liquidity in `detail` and the reason in the flag pm_blank=... A last trade is never the market value.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html as htmlmod
import json
import math
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "edge" / "supply"
RESULTS = ROOT / "research" / "edge" / "results"
VALID = RESULTS / "supply_validation.json"
NY = "America/New_York"
ENGINE = "edge-supply-1.2"   # A11: KCS HWP/HWPX data path and total-parser fix; P-ODM and drift_q challenger flags
# (A10, edge-supply-1.1: Ornn drift_end, drift_sens and beyond_validated_horizon flags; interval_sens; no model change)
FIT_END = pd.Timestamp("2026-11-27")      # estimation samples end here (outcomes released on or before)
QS = (0.05, 0.25, 0.50, 0.75, 0.95)
N_SIM = 40000
SEED = 20261211
MIN_EMPIRICAL = 25                          # below this many OOS errors, intervals use t_{n-1} * RMSE * sqrt(1+1/n)
UA = {"User-Agent": "research-script contact@example.org"}  # honest, non-browser user agent
UA_SEC = {"User-Agent": "research-script contact@example.org"}
TIME_BUDGET_S = 150.0                       # network budget per CLI run (the run must finish < 3 minutes)
COLUMNS = ["origin", "asof_ny", "section", "key", "event", "horizon_sessions", "exit_day", "model", "market", "gap",
           "unit", "model_engine", "market_method", "model_version", "flags", "maps_to", "note", "detail", "info_date",
           "base_session"]

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[supply {time.time() - _T0:6.1f}s] {msg}", flush=True)


def utc_now() -> str:
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def budget_left() -> float:
    return TIME_BUDGET_S - (time.time() - _T0)


# =============================================================================================== static inputs
# Every number below is transcribed from a primary source (URL + publication date given); the knowledge notes
# (facts_supply.md sections 1-6) hold the long form. Values marked "unverified" come from secondary sources.

TF = "https://www.trendforce.com/presscenter/news/"
# TrendForce QoQ contract-price ranges (percent; lo..hi as printed, "down 0~5%" -> (-5, 0)), per product/quarter,
# in publication order. kind: first = first range printed for the quarter, rev = later print before the quarter
# ended, real = TrendForce's after-the-fact estimate printed in the following quarter's table.
TF_PRINTS = [
    # conventional DRAM
    ("DRAM", "1Q25", "2024-12-30", -13, -8, "first", TF + "20241230-12424.html"),
    ("DRAM", "2Q25", "2025-03-25", -5, 0, "first", TF + "20250325-12528.html"),
    ("DRAM", "1Q25", "2025-03-25", -13, -8, "real", TF + "20250325-12528.html"),
    ("DRAM", "2Q25", "2025-04-17", 3, 8, "rev", TF + "20250417-12551.html"),
    ("DRAM", "2Q25", "2025-07-07", 5, 10, "real", TF + "20250707-12633.html"),
    ("DRAM", "3Q25", "2025-07-07", 10, 15, "first", TF + "20250707-12633.html"),
    ("DRAM", "3Q25", "2025-09-24", 10, 15, "real", TF + "20250924-12733.html"),
    ("DRAM", "4Q25", "2025-09-24", 8, 13, "first", TF + "20250924-12733.html"),
    ("DRAM", "4Q25", "2025-10-29", 18, 23, "rev", TF + "20251029-12758.html"),
    ("DRAM", "4Q25", "2026-01-05", 45, 50, "real", TF + "20260105-12860.html"),
    ("DRAM", "1Q26", "2026-01-05", 55, 60, "first", TF + "20260105-12860.html"),
    ("DRAM", "1Q26", "2026-02-02", 90, 95, "rev", TF + "20260202-12911.html"),
    ("DRAM", "1Q26", "2026-03-31", 93, 98, "real", TF + "20260331-12995.html"),
    ("DRAM", "2Q26", "2026-03-31", 58, 63, "first", TF + "20260331-12995.html"),
    ("DRAM", "2Q26", "2026-07-03", 58, 63, "real", TF + "20260703-13134.html"),
    ("DRAM", "3Q26", "2026-07-03", 13, 18, "first", TF + "20260703-13134.html"),
    ("DRAM", "3Q26", "2026-09-30", 13, 18, "real", TF + "20260930-13258.html"),
    ("DRAM", "4Q26", "2026-09-30", 10, 15, "first", TF + "20260930-13258.html"),
    ("DRAM", "4Q26", "2026-11-27", 10, 15, "rev", TF + "20261127-13327.html"),
    ("DRAM", "1Q27", "2026-11-27", 3, 8, "first", TF + "20261127-13327.html"),
    # total NAND Flash
    ("NAND", "1Q25", "2024-12-31", -15, -10, "first", TF + "20241231-12427.html"),
    ("NAND", "2Q25", "2025-03-26", 0, 5, "first", TF + "20250326-12530.html"),
    ("NAND", "1Q25", "2025-03-26", -20, -15, "real", TF + "20250326-12530.html"),
    ("NAND", "2Q25", "2025-04-17", 3, 8, "rev", TF + "20250417-12551.html"),
    ("NAND", "2Q25", "2025-07-09", 3, 8, "real", TF + "20250709-12638.html"),
    ("NAND", "3Q25", "2025-07-09", 5, 10, "first", TF + "20250709-12638.html"),
    ("NAND", "3Q25", "2025-09-25", 3, 8, "real", TF + "20250925-12736.html"),
    ("NAND", "4Q25", "2025-09-25", 5, 10, "first", TF + "20250925-12736.html"),
    ("NAND", "4Q25", "2026-01-05", 33, 38, "real", TF + "20260105-12860.html"),
    ("NAND", "1Q26", "2026-01-05", 33, 38, "first", TF + "20260105-12860.html"),
    ("NAND", "1Q26", "2026-02-02", 55, 60, "rev", TF + "20260202-12911.html"),
    ("NAND", "1Q26", "2026-03-31", 85, 90, "real", TF + "20260331-12995.html"),
    ("NAND", "2Q26", "2026-03-31", 70, 75, "first", TF + "20260331-12995.html"),
    ("NAND", "2Q26", "2026-07-03", 55, 60, "real", TF + "20260703-13134.html"),
    ("NAND", "3Q26", "2026-07-03", 10, 15, "first", TF + "20260703-13134.html"),
    ("NAND", "3Q26", "2026-09-30", 18, 23, "real", TF + "20260930-13258.html"),
    ("NAND", "4Q26", "2026-09-30", 15, 20, "first", TF + "20260930-13258.html"),
    ("NAND", "4Q26", "2026-11-19", 8, 13, "rev", TF + "20261119-13314.html"),
    ("NAND", "1Q27", "2026-11-19", -5, 0, "first", TF + "20261119-13314.html"),
]

# DRAMeXchange month-end average fixed transaction prices (US$/chip), as carried by Korean press and MOTIE's
# monthly release (facts_supply.md 1.2 and 4.3). Month -> value. Gaps are months not found.
FIX_DDR4_8GB = {"2025-04": 1.65, "2025-12": 9.30, "2026-01": 11.50, "2026-03": 13.00, "2026-04": 16.00,
                "2026-05": 20.00, "2026-06": 21.00, "2026-07": 24.00, "2026-08": 25.00, "2026-09": 26.00,
                "2026-10": 27.50, "2026-11": 28.00}
FIX_MLC_128GB = {"2024-12": 2.08, "2025-01": 2.18, "2025-12": 5.74, "2026-01": 9.46, "2026-03": 17.73,
                 "2026-04": 24.16, "2026-05": 26.51, "2026-06": 28.82, "2026-07": 30.05, "2026-08": 30.48,
                 "2026-09": 30.61, "2026-10": 30.61, "2026-11": 28.20}
FIX_DDR5_16GB = {"2026-04": 35.0, "2026-05": 37.5, "2026-06": 40.0, "2026-07": 45.0, "2026-08": 46.5,
                 "2026-09": 48.0, "2026-10": 50.0, "2026-11": 51.0}
FIX_SRC = ("DRAMeXchange via Sedaily/Kyunghyang 2026-11-30, Hankyung 2026-04-30, Business Post 2026-01-30, "
           "MOTIE monthly releases (facts_supply 1.2/4.3)")

# MOTIE monthly semiconductor exports (US$ million; first release on the 1st of the next month; facts_supply 4.2,
# from the Nov-2026 MOTIE release PDF) and total exports (US$ 100 million). 2025 months before Aug are implied
# from 2026 YoY and are NOT used as targets.
MOTIE_SEMI = {"2025-08": 15095, "2025-11": 17258, "2025-12": 20768, "2026-01": 20541, "2026-02": 25137,
              "2026-03": 32828, "2026-04": 31893, "2026-05": 37158, "2026-06": 44813, "2026-07": 41007,
              "2026-08": 46651, "2026-09": 60296, "2026-10": 56437, "2026-11": 62977}
MOTIE_SEMI_YOY = {"2025-08": 27.1, "2025-11": 38.6, "2025-12": 43.2, "2026-01": 102.8, "2026-02": 160.6,
                  "2026-03": 151.4, "2026-04": 173.4, "2026-05": 169.4, "2026-06": 199.5, "2026-07": 178.8,
                  "2026-08": 209.0, "2026-09": 262.8, "2026-10": 259.4, "2026-11": 264.9}
MOTIE_SRC = "MOTIE 2026-12-01 release (KDI mirror eiec.kdi.re.kr num=290515), table 20대 품목별 수출 추이"

# TSMC 4Q26 guidance (3Q26 release, 2026-10-15, SEC 6-K a3q26e_withguidancexfinal.htm): US$52.3-54.3B at 31.8.
# Cross-check only: build_tsmc flags guide_parse_mismatch when the guide parsed from the cached 6-K differs.
TSMC_GUIDE_Q4 = (52.3, 54.3, 31.8)

# Big-tech capex guidance (facts_supply 5.2; primary releases/calls Oct-Nov 2026). Units US$ bn.
# `date` = first New York date on which the guide was public (point-in-time use).
CAPEX_GUIDE = {
    "GOOGL": dict(fy="2026", lo=195.0, hi=205.0, basis="cash purchases of P&E", src="Q3-26 call 2026-10-28",
                  date="2026-10-28"),
    "META": dict(fy="2026", lo=135.0, hi=145.0, basis="incl. principal payments on finance leases",
                 src="8-K EX-99.1 2026-10-21 (filed 10-22)", date="2026-10-22"),
    "AMZN": dict(fy="2026", lo=220.0, hi=220.0, basis="cash capex net of proceeds and incentives (~$220B)",
                 src="8-K EX-99.1 2026-10-29", date="2026-10-29"),
    "MSFT": dict(fy="FQ2-27", lo=50.0, hi=np.nan, basis="company capex incl. finance leases, 'over $50B'",
                 src="FY27 Q1 call 2026-10-28", date="2026-10-28"),
    "ORCL": dict(fy="FY27", lo=90.0, hi=95.0, basis="reported capex, FY Jun-26..May-27", src="Q4 FY26 call 2026-06-10 (secondary)",
                 date="2026-06-10"),
}

# Guide-anchored capex procedure, history for its out-of-sample errors: the full-year guide restated at the Q3
# release vs the outcome on the SAME basis (US$ bn). Implied Q4 = guide mid - nine-month actual; error =
# log(actual Q4 / implied Q4). (tkr, year, guide lo, guide hi, 9M actual, Q4 actual, outcome public, source)
# META: 8-K EX-99.1 outlook sentence and "capital expenditures, including principal payments on finance leases"
# headlines (EDGAR, fetched 2026-12-11; data/raw/edge/supply/sec_guides). AMZN: Q3-call "cash capex" guide
# (net of proceeds and incentives; 2024 ~$75B per Bloomberg/Fortune call reports, 2025 ~$125B per the Motley Fool
# transcript, both secondary) and the FCF table of the 2026-02-05 EX-99.1 (FY24 net 77.658, Q4-24 27.834 - 1.782;
# FY25 net 128.320, Q4-25 39.522 - 1.053).
CAPEX_GUIDE_HIST = [
    ("META", 2020, 16.0, 16.0, 10.90, 4.82, "2021-01-27", "EX-99.1 2020-10-29 (~$16B; Q1-Q3 3.66+3.36+3.88) / 2021-01-27"),
    ("META", 2021, 19.0, 19.0, 13.70, 5.54, "2022-02-02", "EX-99.1 2021-10-25 (~$19B) / 2022-02-02"),
    ("META", 2022, 32.0, 33.0, 22.82, 9.22, "2023-02-01", "EX-99.1 2022-10-26 ($32-33B) / 2023-02-01"),
    ("META", 2023, 27.0, 29.0, 20.20, 7.90, "2024-02-01", "EX-99.1 2023-10-25 ($27-29B) / 2024-02-01"),
    ("AMZN", 2024, 75.0, 75.0, 51.606, 26.052, "2025-02-06", "Q3-24 call 2024-10-31 (~$75B, secondary) / EX-99.1 2026-02-05"),
    ("META", 2024, 38.0, 40.0, 24.39, 14.84, "2025-01-29", "EX-99.1 2024-10-30 ($38-40B) / 2025-01-29"),
    ("META", 2025, 70.0, 72.0, 50.07, 22.14, "2026-01-28", "EX-99.1 2025-10-29 ($70-72B) / 2026-01-28"),
    ("AMZN", 2025, 125.0, 125.0, 89.851, 38.469, "2026-02-05", "Q3-25 call 2025-10-30 (~$125B, secondary) / EX-99.1 2026-02-05"),
]

# Current guides that pin the last quarter of the guided year (US$ bn): nine-month actual on the guide's basis
# (None = the XBRL target series itself) and the shift from the guide basis to the target series (XBRL cash
# purchases): META minus Q4 finance-lease principal (assumed = Q3's 0.964), AMZN plus Q4 proceeds and incentives
# (assumed = Q3's 1.381). MSFT ("over $50B" for FQ2 incl. finance leases; basis not reconciled) and ORCL (FY27
# guide of June 2026 spans three unreported quarters) have no such guide: run-rate procedure only.
CAPEX_G = {"GOOGL": dict(nine=None, q3=None, adj=0.0, basis="purchases of property and equipment"),
           "META": dict(nine=85.824, q3=34.91, adj=-0.964, basis="incl. principal payments on finance leases"),
           "AMZN": dict(nine=172.188, q3=75.878, adj=1.381, basis="cash capex net of proceeds and incentives")}

# What each series moves (facts_supply.md section 6; numbers and n quoted there).
MAPS = {
    "mem": "MU;SNDK;WDC;Samsung;SK hynix;Kioxia",
    "gpu": "NVDA;CRWV;NBIS;ORCL",
    "korea": "MU;SK hynix;Samsung;SNDK",
    "tsmc": "TSM;NVDA;AVGO;AMD",
    "odm": "SMCI;DELL;HPE;NVDA",
    "capex": "NVDA;AVGO;AMD;ANET;VRT;power",
}
EVIDENCE = {
    "mem": "facts_supply 1.3: TF first-print miss SD ~18pp DRAM/~23pp NAND (n=7 qtrs); revisions pointed the right way in every big-miss qtr",
    "gpu": "facts_supply 6.1: rents feed neocloud pricing/backlog yield; no published lead-lag study (qualitative)",
    "korea": "facts_supply 6.2 with critic P1-9 (MU FQ4-26 had 14 weeks): MU q/q revenue growth per week >= Korea "
             "chip-export q/q growth in 4/5 qtrs (5/5 unadjusted; own calc, n=5; heuristic)",
    "tsmc": "facts_supply 3.3: TSMC at/above top of guide 6/7 qtrs 1Q25-3Q26, mean +2.4% vs mid; this file: 37 qtrs 2017-2026",
    "odm": "facts_supply 6.1: ODM rack builds lag NVDA GPU revenue; no published correlation (qualitative)",
    "capex": "facts_supply 6.2: TF AI-server revenue ~51% (2026) / ~63% (2027) of top-9 CSP capex",
}

ODM_CODES = {"2317": "HonHai", "2382": "Quanta", "3231": "Wistron", "6669": "Wiwynn", "2356": "Inventec",
             "2376": "Gigabyte"}
MOPS_CODES = ["2330", *ODM_CODES]

# Expected release dates (New York calendar date on which the number is public). "est" = inferred from cadence.
RELEASE = {
    "kcs_d20": ("2026-12-20", "KCS 1-20 Dec, ~09:00 KST 12-21 = 19:00 ET 12-20 (est)"),
    "motie_dec": ("2026-12-31", "MOTIE Dec-2026 exports, 09:00 KST 2027-01-01 = 19:00 ET 12-31 (est)"),
    "fix_dec": ("2026-12-31", "DRAMeXchange Dec fixings, last business day (est)"),
    "tf_table": ("2027-01-15", "latest TrendForce 1Q27 print published on or before 2027-01-15 (regular quarterly "
                               "table expected 12-29..01-06, est); grades card C2"),
    "tf_kill": ("2026-12-30", "1Q27 range in force at 2026-12-30 21:30Z (framework memory kill-test time; task disabled)"),
    "tf_real": ("2027-04-10", "TrendForce 1Q27 after-the-fact estimate in its 2Q27 table (~early Apr 2027, est)"),
    "honhai_dec": ("2027-01-05", "Hon Hai Dec sales (est, usually ~5th)"),
    "odm_dec": ("2027-01-11", "MOPS Dec sales, legal deadline 01-10 (Sunday) (est)"),
    "tsmc_dec": ("2027-01-08", "TSMC Dec revenue 6-K (est 01-08..01-11)"),
    "tsmc_q4": ("2027-01-14", "TSMC 4Q26 results (RH tentative)"),
    "sd_0115": ("2027-01-15", "Silicon Data daily index dated 2027-01-15"),
    "ornn_dec": ("2027-01-02", "Ornn OCPI Dec-2026 average final once the Dec-31 value is finalized"),
    "ornn_jan": ("2027-02-02", "Ornn OCPI Jan-2027 average final"),
    "capex_ORCL": ("2026-12-14", "ORCL FQ2-27 (Sep-Nov) results, after the close"),
    "capex_MSFT": ("2027-01-27", "MSFT FQ2-27 (Oct-Dec), RH tentative"),
    "capex_META": ("2027-01-27", "META Q4-26, RH tentative"),
    "capex_GOOGL": ("2027-02-03", "GOOGL Q4-26 (est, early Feb)"),
    "capex_AMZN": ("2027-02-04", "AMZN Q4-26 (est, early Feb)"),
}
# releases that become public after both runs of their exit day (US after-close earnings, KCS/MOTIE at 19:00 ET,
# the 21:30Z kill-test time): a run made on exit_day still precedes them. Every other release (Asian publications,
# Silicon Data/Ornn readings, TrendForce) may already be out by the am run of its exit day: rows of a run made on
# that day are flagged exit_day_reached;no_score.
AFTER_US_CLOSE = {"kcs_d20", "motie_dec", "tf_kill", "capex_ORCL", "capex_MSFT", "capex_META", "capex_GOOGL",
                  "capex_AMZN"}


class ExitDay(str):
    """An exit date string that remembers its RELEASE key (for the exit_est flag and the same-day rule)."""

    def __new__(cls, key: str):
        s = super().__new__(cls, RELEASE[key][0])
        s.key = key
        return s


# =============================================================================================== small utilities

def _get(url: str, *, params=None, data=None, headers=None, timeout=25, tries=3, pause=2.0, binary=False):
    """GET/POST with retries; returns text/bytes or None. Never raises."""
    for i in range(tries):
        if budget_left() < 5:
            return None
        try:
            if data is None:
                r = requests.get(url, params=params, headers=headers or UA, timeout=timeout)
            else:
                r = requests.post(url, data=data, headers=headers or UA, timeout=timeout)
            if r.status_code == 200:
                return r.content if binary else r.text
            if r.status_code in (404, 410):
                return None
        except Exception:
            pass
        time.sleep(pause * (i + 1))
    return None


def _write_meta(path: Path, **kw) -> None:
    kw.setdefault("fetched_utc", utc_now())
    Path(str(path) + ".meta.json").write_text(json.dumps(kw, indent=1, default=str))


def _read_meta(path: Path) -> dict:
    p = Path(str(path) + ".meta.json")
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _age_hours(path: Path) -> float:
    m = _read_meta(path)
    if not m.get("fetched_utc") or not path.exists():
        return 1e9
    return (pd.Timestamp.now(tz="UTC") - pd.Timestamp(m["fetched_utc"])).total_seconds() / 3600.0


def _attempt_age_hours(path: Path) -> float:
    """Hours since the last fetch attempt (successful or not) recorded in the meta file; 1e9 if none."""
    m = _read_meta(path)
    t = m.get("last_attempt_utc") or m.get("fetched_utc")
    if not t:
        return 1e9
    return (pd.Timestamp.now(tz="UTC") - pd.Timestamp(t)).total_seconds() / 3600.0


def _mark_attempt(path: Path, ok: bool, **kw) -> None:
    """Record a fetch attempt in the meta file: fetched_utc moves only when the attempt saved something."""
    m = _read_meta(path)
    now = utc_now()
    m["last_attempt_utc"] = now
    m["last_attempt_ok"] = bool(ok)
    if ok:
        m["fetched_utc"] = now
        m.update(kw)
    Path(str(path) + ".meta.json").write_text(json.dumps(m, indent=1, default=str))


RETRY_H = 1.0          # after a failed fetch attempt, a source is not retried for this many hours


def ym(s) -> pd.Period:
    return pd.Period(s, freq="M")


def tq(errs, qs=QS) -> np.ndarray:
    """Predictive quantiles of an error from past OOS errors: empirical (linear) quantiles when n >= MIN_EMPIRICAL,
    else location (mean) + t_{n-1} quantile * RMSE * sqrt(1 + 1/n) (methods.md H3)."""
    e = np.asarray([x for x in errs if np.isfinite(x)], float)
    n = len(e)
    if n == 0:
        return np.full(len(qs), np.nan)
    if n >= MIN_EMPIRICAL:
        return np.quantile(e, qs)
    if n < 3:
        s = max(np.sqrt(np.mean(e ** 2)), 1e-9)
        return e.mean() + stats.t.ppf(qs, 2) * s * 2.0
    rmse = np.sqrt(np.mean((e - e.mean()) ** 2) * n / (n - 1))
    return e.mean() + stats.t.ppf(qs, n - 1) * rmse * np.sqrt(1 + 1 / n)


def err_draws(errs, n=N_SIM, rng=None) -> np.ndarray:
    """Draws from the predictive error distribution implied by past OOS errors (the same rule as tq):
    smoothed bootstrap (Silverman bandwidth) when n >= MIN_EMPIRICAL, else scaled t."""
    rng = rng or np.random.default_rng(SEED)
    e = np.asarray([x for x in errs if np.isfinite(x)], float)
    k = len(e)
    if k == 0:
        return np.full(n, np.nan)
    if k >= MIN_EMPIRICAL:
        sd = e.std(ddof=1)
        iqr = np.subtract(*np.quantile(e, [0.75, 0.25]))
        bw = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * k ** (-0.2)
        return rng.choice(e, n) + rng.normal(0, bw, n)
    if k < 3:
        s = max(np.sqrt(np.mean(e ** 2)), 1e-9)
        return e.mean() + rng.standard_t(2, n) * s * 2.0
    rmse = np.sqrt(np.mean((e - e.mean()) ** 2) * k / (k - 1))
    return e.mean() + rng.standard_t(k - 1, n) * rmse * np.sqrt(1 + 1 / k)


# A10 (PS-7), presentation: interval-rule sensitivities for the three procedures whose nested checks released through
# 2025 qualified a wider rule under R-SUPPLY (review 2026-12-11). The verifier downgraded the change: W0 (err_draws)
# stays the model; the rows show the alternative's probability in a flag. tsmc_eG (TSMC Dec revenue, rule G) and
# odm_Wistron: a t3 shape at 1.73x the error sd (scale RMSE x sqrt(1+1/k), no pinball gain); odm_Gigabyte: errors
# scaled by 1.20 about their mean. Nested cov90 W0 -> rule: TSMC 0.73 -> 1.00 (15 checks), Wistron 0.79 -> 0.92 (52),
# Gigabyte 0.83 -> 0.88 (52); binomial P(<= covered | 0.9) 0.056 / 0.013 / 0.071.
INTERVAL_SENS = {"tsmc_eG": ("t3", None), "odm_Wistron": ("t3", None), "odm_Gigabyte": ("scale", 1.20)}


def interval_sens_label(proc: str) -> str:
    """'t3x1.73' (t3 shape: sd sqrt(3) = 1.73 x the scale) or 'scale1.20'; '' for a procedure without one."""
    rule = INTERVAL_SENS.get(proc)
    if rule is None:
        return ""
    return f"t3x{math.sqrt(3):.2f}" if rule[0] == "t3" else f"scale{rule[1]:.2f}"


def interval_sens_draws(proc: str, errs, n=N_SIM, rng_copy=None) -> np.ndarray | None:
    """Draws of the error under the procedure's A10 sensitivity rule, from generators that leave production's draws
    unchanged. 't3': mean + t(3) x rmse x sqrt(1 + 1/k) from its own child generator [SEED, 1010, k, proc] (the
    review's interval_draws). 'scale': err_draws on the errors scaled about their mean, from rng_copy, a copy of the
    shared generator taken just before production's err_draws (common random numbers: the production draws scaled
    about the error mean). None when the procedure has no sensitivity rule or fewer than 3 errors."""
    rule = INTERVAL_SENS.get(proc)
    e = np.asarray([x for x in errs if np.isfinite(x)], float)
    if rule is None or len(e) < 3:
        return None
    if rule[0] == "scale":
        m = e.mean()
        return err_draws((m + rule[1] * (e - m)).tolist(), n, rng_copy)
    k = len(e)
    rmse = np.sqrt(np.mean((e - e.mean()) ** 2) * k / (k - 1))
    child = np.random.default_rng([SEED, 1010, k, sum(map(ord, proc))])
    return e.mean() + child.standard_t(3, n) * rmse * np.sqrt(1 + 1 / k)


def interval_sens_flag(proc: str, draws, fn=None) -> list:
    """['interval_sens=<rule>:<p>'] for a probability row (fn: the event on the alternative's draws), or
    ['interval_sens_q90=<rule>:<q05>/<q95>'] for a distribution row (fn None); [] without a sensitivity."""
    lab = interval_sens_label(proc)
    if not lab or draws is None:
        return []
    if fn is not None:
        return [f"interval_sens={lab}:{p_of(draws, fn):.3f}"]
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return []
    lo, hi = np.quantile(d, [0.05, 0.95])
    return [f"interval_sens_q90={lab}:{lo:.4g}/{hi:.4g}"]


def rolling_coverage(errs, min_hist: int = 8, levels=(0.5, 0.9), window: int | None = None) -> dict:
    """Coverage of the interval rule itself, rolling origin: for each i >= min_hist the central interval is built
    from errs[:i] (or the last `window` of them) with tq() and we check whether errs[i] falls inside. errs must be
    in release order."""
    e = [x for x in errs if np.isfinite(x)]
    out = {"n_errors": len(e), "n_checked": max(0, len(e) - min_hist)}
    for lv in levels:
        lo_q, hi_q = (1 - lv) / 2, 1 - (1 - lv) / 2
        hits = []
        for i in range(min_hist, len(e)):
            lo, hi = tq(e[max(0, i - window) if window else 0:i], (lo_q, hi_q))
            hits.append(lo <= e[i] <= hi)
        out[f"cov{int(lv * 100)}"] = float(np.mean(hits)) if hits else None
    if e:
        out["mean_err"] = float(np.mean(e))
        out["rmse"] = float(np.sqrt(np.mean(np.square(e))))
        out["mae"] = float(np.mean(np.abs(e)))
    return out


def qdict(draws) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return {f"q{int(round(q * 100)):02d}": float(np.quantile(d, q)) for q in QS}


# =============================================================================================== sessions

def _livecal():
    for p in (ROOT / "src", ROOT / "research" / "live"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import livecal
    return livecal


def sessions_between(origin: pd.Timestamp, day: pd.Timestamp) -> int | None:
    """NYSE sessions after the origin up to and including `day` (None if the calendar is unavailable)."""
    try:
        lc = _livecal()
        s = lc.sessions_between(origin + pd.Timedelta(days=1), day)
        return int(len(s))
    except Exception:
        try:
            return int(np.busday_count(origin.date() + pd.Timedelta(days=1).to_pytimedelta(),
                                       (day + pd.Timedelta(days=1)).date()))
        except Exception:
            return None


def base_session(run: str, origin: pd.Timestamp, now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The run's base session, the t0 that edgerun writes as the file origin (live.run_origin): pm -> the origin
    (the information date; the last session before it if it is not a session); am -> the last session before the
    origin, or the origin itself when the run is made after 16:30 NY on that session. horizon_sessions counts
    sessions after this day."""
    o = pd.Timestamp(origin).normalize()
    try:
        lc = _livecal()
        is_s = bool(lc.is_session(pd.DatetimeIndex([o]))[0])
        prev = lc.sessions_between(o - pd.Timedelta(days=12), o - pd.Timedelta(days=1))[-1]
    except Exception:
        is_s = o.weekday() < 5
        prev = o - pd.offsets.BDay(1)
    prev = pd.Timestamp(prev).normalize()
    if run == "pm":
        return o if is_s else prev
    now = now if now is not None else pd.Timestamp.now(tz=NY).tz_localize(None)
    if is_s and now.normalize() == o and now >= o + pd.Timedelta(hours=16, minutes=30):
        return o
    return prev


# =============================================================================================== data: MOPS (Taiwan)

MOPS_DIR = RAW / "mops"
_MOPS_ROW = re.compile(r"<tr align=right><td align=center>(\d{4})</td><td align=left>[^<]*</td>"
                       r"<td nowrap>\s*([-\d,]+)</td><td nowrap>\s*([-\d,]+)</td><td nowrap>\s*([-\d,]+)</td>", re.I)


def _mops_month(path: Path) -> pd.Period | None:
    m = re.match(r"t21sc03_(\d+)_(\d+)_0\.html$", path.name)
    return pd.Period(f"{int(m.group(1)) + 1911}-{int(m.group(2)):02d}", freq="M") if m else None


def mops_panel(refresh: bool = False) -> pd.DataFrame:
    """Monthly revenue (NT$ bn) for TSMC and the six ODMs from every cached MOPS t21sc03 page. A month's value comes
    from its own page ('cur'), else from the next month's 'last month' column, else from the page 12 months later
    ('last year'). Columns: code, month, rev_bn, src, pub (first date the value was public, approx.)."""
    cache = RAW / "mops_panel.parquet"
    pages = sorted(MOPS_DIR.glob("t21sc03_*_0.html"))
    sig = hashlib.sha256("|".join(f"{p.name}:{p.stat().st_size}" for p in pages).encode()).hexdigest()[:16]
    if cache.exists() and not refresh and _read_meta(cache).get("sig") == sig:
        return pd.read_parquet(cache)
    vals: dict = {}
    for p in pages:
        mth = _mops_month(p)
        if mth is None:
            continue
        h = p.read_bytes().decode("cp950", errors="replace")
        for code, cur, last, ly in _MOPS_ROW.findall(h):
            if code not in MOPS_CODES:
                continue
            for k, (mm, v, pri) in {"cur": (mth, cur, 0), "last": (mth - 1, last, 1), "ly": (mth - 12, ly, 2)}.items():
                try:
                    x = float(v.replace(",", "")) / 1e6
                except ValueError:
                    continue
                key = (code, mm)
                if key not in vals or pri < vals[key][1]:
                    vals[key] = (x, pri, f"{p.name}:{k}")
    rows = [dict(code=c, month=str(m), rev_bn=v[0], src=v[2]) for (c, m), v in vals.items()]
    df = pd.DataFrame(rows).sort_values(["code", "month"]).reset_index(drop=True)
    # approximate first public date: the 10th of the following month (MOPS legal deadline)
    df["pub"] = [(ym(m) + 1).to_timestamp() + pd.Timedelta(days=9) for m in df["month"]]
    df.to_parquet(cache, index=False)
    _write_meta(cache, sig=sig, n_pages=len(pages), source="https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_<roc>_<m>_0.html")
    return df


def mops_pit(p: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Rows of mops_panel() public by the origin: available = the earlier of the legal deadline (pub, the 10th of the
    next month) and the UTC date on which the page that supplied the value was fetched (file time), so a value
    published early (Hon Hai ~5th) counts once its page is cached, and back-dated origins see deadline-passed months."""
    fetched = {}
    for src in p["src"].unique():
        fn = MOPS_DIR / str(src).split(":")[0]
        try:
            fetched[src] = pd.Timestamp(fn.stat().st_mtime, unit="s").normalize()
        except OSError:
            fetched[src] = pd.Timestamp.max
    avail = np.minimum(p["pub"].values, p["src"].map(fetched).values.astype("datetime64[ns]"))
    return p[avail <= np.datetime64(origin)].reset_index(drop=True)


def mops_refresh(origin: pd.Timestamp, refresh: str) -> list:
    """Fetch the MOPS page of the latest month whose deadline has passed (or is near) if it is not cached yet."""
    got = []
    if refresh == "never":
        return got
    MOPS_DIR.mkdir(parents=True, exist_ok=True)
    target = (pd.Period(origin, freq="M") - 1)
    # the previous month's page is complete after the 10th; fetch from the 5th on (partial pages are re-fetched)
    cands = [target - 1, target] if origin.day >= 5 else [target - 1]
    for m in cands:
        fn = MOPS_DIR / f"t21sc03_{m.year - 1911}_{m.month}_0.html"
        stale = fn.exists() and origin.day <= 12 and m == target and _age_hours(fn) > 12
        if fn.exists() and not stale and refresh != "force":
            continue
        b = _get(f"https://mopsov.twse.com.tw/nas/t21/sii/t21sc03_{m.year - 1911}_{m.month}_0.html", timeout=60,
                 tries=2, binary=True)
        if b and len(b) > 100000:
            fn.write_bytes(b)
            _write_meta(fn, url=f"t21sc03_{m.year - 1911}_{m.month}_0.html", bytes=len(b))
            got.append(str(m))
    return got


# =============================================================================================== data: FRED FX

def fred_series(sid: str, refresh: str = "auto", max_age_h: float = 20.0) -> pd.Series:
    fn = RAW / "fred" / f"{sid}.csv"
    fn.parent.mkdir(parents=True, exist_ok=True)
    if refresh == "force" or (refresh == "auto" and (_age_hours(fn) > max_age_h or not fn.exists())):
        t = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", headers=UA_SEC, timeout=30, tries=2)
        if t and "DATE" in t.upper()[:200]:
            fn.write_text(t)
            _write_meta(fn, url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
    if not fn.exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(fn)
    d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"])
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("date")["v"]


def usdtwd_daily(refresh: str = "auto", origin: pd.Timestamp | None = None,
                 q: pd.Period | None = None) -> tuple[pd.Series, dict]:
    """USD/TWD daily from FRED DEXTAUS only (H.10 noon buying rates; lags about a week). Days after FRED's last date
    are carried at the last FRED rate (fx_quarter_estimate); no other FX source is fetched (no browser-impersonating
    client). info: fred_last and, for quarter q, the business days in q from the day after fred_last to the quarter
    end that are carried (fx_carry_days)."""
    s = fred_series("DEXTAUS", refresh)
    if origin is not None:
        s = s[s.index < origin]                         # point in time (observations dated before the origin)
    info = {"fred_last": str(s.index.max().date()) if len(s) else None, "carry_days": None}
    if q is not None and len(s):
        days = pd.bdate_range(max(q.start_time, s.index.max() + pd.Timedelta(days=1)), q.end_time.normalize())
        info["carry_days"] = int(len(days))
    return s, info


# =============================================================================================== data: SEC (TSMC, capex)

SEC_TSM = RAW / "sec_tsm"


def tsmc_quarters(asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """TSMC quarterly guidance (lo, hi, FX assumption) and actual US$ revenue, parsed from the cached 6-K earnings
    releases (data/raw/edge/supply/sec_tsm/*.txt; fetched from SEC EDGAR). One row per quarter. asof: releases
    filed after this date are ignored (point in time)."""
    guides, actual = {}, {}
    for f in sorted(SEC_TSM.glob("*.txt")):
        filed = pd.Timestamp(f.name[:10])
        if asof is not None and filed > asof:
            continue
        t = htmlmod.unescape(f.read_text(errors="replace"))
        g = re.search(r"[Rr]evenue is expected to be between US\$\s?([\d.]+) billion and US\$\s?([\d.]+) billion", t)
        fx = re.search(r"exchange rate assumption of 1 US dollar to ([\d.]+) NT dollars", t)
        a = re.search(r"[Ii]n US dollars?,\s*(first|second|third|fourth) quarter revenue was \$\s?([\d.]+)\s*billion", t)
        # the release filed in month m reports quarter (m-1)//3 and guides the current quarter
        rep_q = (pd.Period(filed, freq="Q") - 1)
        if a:
            actual[rep_q] = (float(a.group(2)), filed)
        if g and fx:
            guides[pd.Period(filed, freq="Q")] = (float(g.group(1)), float(g.group(2)), float(fx.group(1)), filed)
    rows = []
    for q in sorted(set(guides) | set(actual)):
        lo, hi, fxa, gfiled = guides.get(q, (np.nan, np.nan, np.nan, pd.NaT))
        usd, afiled = actual.get(q, (np.nan, pd.NaT))
        rows.append(dict(quarter=str(q), guide_lo=lo, guide_hi=hi, guide_fx=fxa, guide_filed=gfiled,
                         usd_actual=usd, actual_filed=afiled))
    return pd.DataFrame(rows)


CAPEX_CONCEPT = {"MSFT": (789019, "PaymentsToAcquirePropertyPlantAndEquipment"),
                 "GOOGL": (1652044, "PaymentsToAcquirePropertyPlantAndEquipment"),
                 "AMZN": (1018724, "PaymentsToAcquireProductiveAssets"),
                 "META": (1326801, "PaymentsToAcquirePropertyPlantAndEquipment"),
                 "ORCL": (1341439, "PaymentsToAcquirePropertyPlantAndEquipment")}


def sec_capex(tkr: str, refresh: str = "auto") -> pd.DataFrame:
    """Quarterly cash capex (US$ bn) from SEC XBRL companyconcept: 3-month facts where tagged, else YTD differences.
    Columns: end (quarter end), val, filed. Refreshed when the cache is older than 7 days (10-Q/10-K cadence)."""
    cik, concept = CAPEX_CONCEPT[tkr]
    fn = RAW / "sec_capex" / f"{tkr}_{concept}.json"
    fn.parent.mkdir(parents=True, exist_ok=True)
    if refresh == "force" or (refresh == "auto" and (not fn.exists() or _age_hours(fn) > 24 * 7)):
        t = _get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json",
                 headers=UA_SEC, timeout=30)
        if t and t.lstrip().startswith("{"):
            fn.write_text(t)
            _write_meta(fn, url=f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json")
    if not fn.exists():
        return pd.DataFrame(columns=["end", "val", "filed"])
    j = json.loads(fn.read_text())
    f = pd.DataFrame(j["units"]["USD"])
    f["start"] = pd.to_datetime(f["start"])
    f["end"] = pd.to_datetime(f["end"])
    f["filed"] = pd.to_datetime(f["filed"])
    f["days"] = (f["end"] - f["start"]).dt.days
    f = f[f["form"].isin(["10-Q", "10-K", "10-Q/A", "10-K/A"])]
    # earliest filing of each (start, end) pair = first-reported value
    f = f.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    q3 = f[(f["days"] > 80) & (f["days"] < 100)][["start", "end", "val", "filed"]]
    out = {r.end: (r.val, r.filed) for r in q3.itertuples()}
    # missing quarters: difference of consecutive cumulative (same fiscal-year start) facts, the first of which may
    # itself be the 3-month first quarter
    for st, g in f[f["days"] > 80].groupby("start"):
        g = g.sort_values("end")
        prev = None
        for r in g.itertuples():
            if prev is not None and r.end not in out and 80 < (r.end - prev.end).days < 100:
                out[r.end] = (r.val - prev.val, r.filed)
            prev = r
    df = pd.DataFrame([dict(end=k, val=v[0] / 1e9, filed=v[1]) for k, v in out.items()]).sort_values("end")
    df = df[df["end"] >= "2014-01-01"].reset_index(drop=True)
    return df


# =============================================================================================== data: Korea Customs Service

KCS_DIR = RAW / "kcs"
_NUM = r"(△?\s?[\d,]+\.?\d*)"


def _kn(s: str) -> float:
    """Korean-report number: '△' marks a negative, commas are thousands separators."""
    s = s.replace(" ", "").replace(",", "")
    neg = s.startswith("△")
    v = float(s.lstrip("△"))
    return -v if neg else v


def _kcs_period(row: str, rel: pd.Timestamp):
    """(kind, month Period, end_day) from a KCS board row title. kind: p (1-10/1-20 partial), prelim (monthly,
    released on the 1st), final (monthly 확정치, released ~15th)."""
    if "확정" in row:
        m = re.search(r"(\d{1,2})월\s*(?:월간\s*)?수출입", row)
        if not m:
            return None
        mo = int(m.group(1))
        yr = rel.year if mo < rel.month or (mo == rel.month) else rel.year - 1
        return "final", pd.Period(f"{yr}-{mo:02d}", freq="M"), None
    m = (re.search(r"(\d{1,2})월\s*1일\s*[~∼\-]\s*(?:\d{1,2}월\s*)?(\d{1,2})일", row)
         or re.search(r"(\d{1,2})\.\s?1\.?\s*[~∼\-]\s*(?:\d{1,2}\.\s?)?(\d{1,2})", row))
    if m and int(m.group(2)) in (10, 20) and int(m.group(1)) == rel.month:
        return "p", pd.Period(f"{rel.year}-{rel.month:02d}", freq="M"), int(m.group(2))
    m = re.search(r"(\d{1,2})월\s*(?:및\s*연간\s*)?수출입", row)
    if m and rel.day <= 7:
        mo = int(m.group(1))
        yr = rel.year if mo < rel.month else rel.year - 1
        return "prelim", pd.Period(f"{yr}-{mo:02d}", freq="M"), None
    return None


_KCS_TOT_OLDER = re.compile(r"수출\s*([\d,.]+)\s*억\s*달러,\s*수입[^\n]*?전년\s*동기\s*대비\s*수출\s*" + _NUM
                            + r"\s*%\s*(?:\([^)]*\))?\s*(증가|감소)")
_KCS_YTD = re.compile(r"누계\s*\)?\s*$")


def _kcs_period_total_older(t: str):
    """The partial print's total in the older layout ('수출 158억 달러, 수입 213억 달러로 전년 동기 대비 수출 4.7% 증가').
    A11 (T1a parser fix): a match introduced by the year-to-date label '(연간누계)' is the cumulative total since 1
    January, not the 1-10/1-20 day total, and is skipped. Before A11 the 2022-02 and 2022-06 1-10 day rows read their
    year-to-date totals (71,000 and 307,700 US$M with the year-to-date YoY), because their own period sentence
    ('수출은 157억 달러, 수입은 ... 기록하며') matches neither pattern; those rows now have no total."""
    for m in _KCS_TOT_OLDER.finditer(t):
        if not _KCS_YTD.search(t[max(0, m.start() - 20):m.start()]):
            return m
    return None


def kcs_table(refresh: bool = False) -> dict:
    """Parse every cached KCS release text. Returns dict of DataFrames:
    partial: month, end_day, rel, semis (US$M), semis_yoy (%), total (US$M), total_yoy, wd_cy, wd_ly
    prelim:  month, rel, total (US$M), total_yoy, wd_cy, wd_ly        (monthly release on the 1st; no semis line)
    final:   month, rel, semis (US$M), semis_yoy                       (monthly 확정치 ~15th)
    final_yoy: month, semis_yoy, rel                                   (14-month semis YoY row of each 확정치)"""
    cache = RAW / "kcs_table.json"
    files = sorted((KCS_DIR / "txt").glob("*.txt"))
    files = [f for f in files if not f.name.endswith(".html.txt")]
    sig = hashlib.sha256("|".join(f"{f.name}:{f.stat().st_size}" for f in files).encode()).hexdigest()[:16]
    if cache.exists() and not refresh and _read_meta(cache).get("sig") == sig:
        j = json.loads(cache.read_text())
        return {k: pd.DataFrame(v) for k, v in j.items()}
    part, pre, fin, fyoy = [], [], [], []
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        if t.startswith("NO_PDF"):
            continue
        row = t.split("\n", 1)[0]
        rel = pd.Timestamp(f.name[:8])
        per = _kcs_period(row, rel)
        if per is None:
            continue
        kind, mth, endd = per
        wd = re.search(r"\(\D?(\d\d)\)\s*([\d.]+)\s*일\s*,\s*\(\D?(\d\d)\)\s*([\d.]+)\s*일", t)
        wd_ly, wd_cy = (float(wd.group(2)), float(wd.group(4))) if wd else (np.nan, np.nan)
        if kind == "p":
            s = re.search(r"^\s*반\s*도\s*체\s+([\d,]+)\s+" + _NUM, t, flags=re.M)
            tot = re.search(r"수출은\s*([\d,.]+)\s*억\s*달러로\s*전년\s*동기\s*대비\s*" + _NUM + r"\s*%\s*(증가|감소)", t)
            if not tot:     # older layout: "수출 158억 달러, 수입 213억 달러로 전년 동기 대비 수출 4.7%(...) 증가"
                tot = _kcs_period_total_older(t)
            if not s:
                continue
            ty = np.nan
            if tot:
                ty = _kn(tot.group(2))
                ty = -abs(ty) if tot.group(3) == "감소" else ty
            part.append(dict(month=str(mth), end_day=endd, rel=str(rel.date()), semis=_kn(s.group(1)),
                             semis_yoy=_kn(s.group(2)), total=_kn(tot.group(1)) * 100 if tot else np.nan,
                             total_yoy=ty, wd_cy=wd_cy, wd_ly=wd_ly))
        elif kind == "prelim":
            tot = re.search(r"수출(?:은|액은)?\s*(?:[^\d\n]{0,40})?([\d,.]+)\s*억\s*달러로\s*전년\s*(?:동기|동월)\s*대비\s*" + _NUM
                            + r"\s*%\s*(증가|감소)", t)
            ty = np.nan
            if tot:
                ty = _kn(tot.group(2))
                ty = -abs(ty) if tot.group(3) == "감소" else ty
            pre.append(dict(month=str(mth), rel=str(rel.date()), total=_kn(tot.group(1)) * 100 if tot else np.nan,
                            total_yoy=ty, wd_cy=wd_cy, wd_ly=wd_ly))
        else:
            s = re.search(r"\(반도체\)\s*전년\s*동월\s*대비\s*" + _NUM + r"\s*%\s*(증가|감소)한\s*([\d,.]+)\s*억\s*(?:(\d+)\s*천만\s*)?달러", t)
            if s:
                y = _kn(s.group(1))
                y = -abs(y) if s.group(2) == "감소" else y
                v = _kn(s.group(3)) * 100 + (float(s.group(4)) * 10 if s.group(4) else 0.0)
                fin.append(dict(month=str(mth), rel=str(rel.date()), semis=v, semis_yoy=y))
            hdr = re.search(r"구분\s+\D?(\d\d)년\s+\D?(\d\d)\.(\d{1,2})((?:\s+\D?\d{0,2}\.?\d{1,2})+)", t)
            yrow = re.search(r"^\s*반도체((?:\s+△?\d+\.\d)+)\s*$", t, flags=re.M)
            if hdr and yrow:
                vals = [_kn(x) for x in yrow.group(1).split()]
                start = pd.Period(f"20{hdr.group(2)}-{int(hdr.group(3)):02d}", freq="M")
                months = [start + i for i in range(len(vals) - 1)]
                if months and months[-1] == mth:
                    for mm, v in zip(months, vals[1:]):
                        fyoy.append(dict(month=str(mm), semis_yoy=v, rel=str(rel.date())))
    out = {"partial": pd.DataFrame(part), "prelim": pd.DataFrame(pre), "final": pd.DataFrame(fin),
           "final_yoy": pd.DataFrame(fyoy)}
    for k in out:
        if len(out[k]):
            out[k] = out[k].sort_values([c for c in ("month", "end_day", "rel") if c in out[k]]).drop_duplicates(
                [c for c in ("month", "end_day") if c in out[k]], keep="last").reset_index(drop=True)
    cache.write_text(json.dumps({k: v.to_dict(orient="list") for k, v in out.items()}, default=str))
    _write_meta(cache, sig=sig, n_files=len(files), source="https://www.customs.go.kr (board 1362, 수출입 현황)")
    return out


def kcs_last_due(origin: pd.Timestamp) -> pd.Timestamp:
    """The latest scheduled KCS release date (Korean calendar date of the board post) on or before the origin: the
    1-10 and 1-20 partial prints on the 11th and 21st, the month on the 1st and its final figures on the 15th; a
    weekend date moves to the Monday."""
    o = pd.Timestamp(origin).normalize()
    cands = []
    for m in (o.to_period("M") - 1, o.to_period("M")):
        for d in (1, 11, 15, 21):
            x = pd.Timestamp(year=m.year, month=m.month, day=d)
            while x.weekday() >= 5:
                x += pd.Timedelta(days=1)
            cands.append(x)
    return max(c for c in cands if c <= o) if any(c <= o for c in cands) else min(cands)


def kcs_refresh(origin: pd.Timestamp, refresh: str) -> list:
    """Fetch new KCS releases (partial prints on the 11th/21st, monthly on the 1st and ~15th) when one is due and
    not cached. Uses the same POST endpoints as the history scrape; skips silently when the host is down."""
    if refresh == "never":
        return []
    lst = KCS_DIR / "list.json"
    have = set()
    for f in ((KCS_DIR / "txt").glob("*.txt") if (KCS_DIR / "txt").exists() else []):
        try:
            have.add(pd.Timestamp(f.name[:8]))
        except Exception:
            pass
    last_due = kcs_last_due(origin)
    # due: the latest scheduled release (Korean board date <= the origin; 09:00 KST = 19:00/20:00 ET the day before)
    # is not cached (3-day tolerance for weekend/holiday shifts), and no attempt was made in the last hour
    due = not any(h >= last_due - pd.Timedelta(days=3) for h in have)
    if refresh != "force" and (not due or _attempt_age_hours(lst) < RETRY_H):
        return []
    got = []
    base = "https://www.customs.go.kr"
    t = _get(base + "/kcs/na/ntt/selectNttList.do", data=dict(mi="2891", bbsId="1362", currPage="1", listCo="20",
                                                               aditCol1="정보데이터", searchType="sj",
                                                               searchValue="수출입 현황"), timeout=30, tries=2)
    if not t:
        _mark_attempt(lst, False)
        return got
    items = json.loads(lst.read_text()) if lst.exists() else {}
    for rr in re.findall(r"<tr[^>]*>.*?</tr>", t, flags=re.S):
        ids = re.findall(r'data-id="([^"]+)"', rr)
        urls = re.findall(r'data-url="([^"]+)"', rr)
        if not ids:
            continue
        tx = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", rr)).strip()
        d = re.findall(r"(20\d\d\.\d\d\.\d\d)", tx)
        items[ids[0]] = dict(nttSn=ids[0], nttSnUrl=urls[0] if urls else "", row=tx, date=d[0] if d else "",
                             seen=utc_now())
    lst.write_text(json.dumps(items, ensure_ascii=False, indent=0))
    _mark_attempt(lst, True, source="KCS board list")
    for sn, it in sorted(items.items(), key=lambda kv: kv[1]["date"], reverse=True)[:6]:
        tag = it["date"].replace(".", "") + "_" + sn
        if (KCS_DIR / "txt" / f"{tag}.txt").exists() or not ("수출입 현황" in it["row"] or "수출입현황" in it["row"]):
            continue
        r = _get(base + "/kcs/na/ntt/selectNttInfo.do", data=dict(mi="2891", bbsId="1362", nttSn=sn,
                                                                  nttSnUrl=it["nttSnUrl"]), timeout=30, tries=2)
        if not r:
            continue
        found = re.findall(r'fileKey=([0-9a-f]+)"\s+title="([^"]+)"', r)
        keys, ext = [(k, ti) for k, ti in found if ".pdf" in ti.lower()], ".pdf"
        for e in ((".hwpx", ".hwp") if not keys else ()):     # A11: HWP/HWPX-only releases (kcs_attach)
            keys = [(k, ti) for k, ti in found if re.search(re.escape(e) + r"(?![a-z])", ti.lower())]
            if keys:
                ext = e
                break
        if not keys:
            continue
        b = _get(base + "/common/nttFileDownload.do", params=dict(fileKey=keys[0][0]), timeout=60, tries=2, binary=True)
        if not b:
            continue
        (KCS_DIR / ext[1:]).mkdir(parents=True, exist_ok=True)
        fp = KCS_DIR / ext[1:] / f"{tag}{ext}"
        fp.write_bytes(b)
        try:
            if ext == ".pdf":
                txt = subprocess.run(["pdftotext", "-layout", str(fp), "-"], capture_output=True,
                                     timeout=60).stdout.decode("utf-8", "replace")
            else:
                from . import kcs_attach
                txt = kcs_attach.attachment_text(str(fp))
        except Exception:
            continue
        (KCS_DIR / "txt" / f"{tag}.txt").write_text(f"# {it['row']}\n# file {keys[0][1]}\n# fetched {utc_now()}\n" + txt,
                                                     encoding="utf-8")
        got.append(tag)
    return got


# =============================================================================================== data: GPU rental indices

GPU_DIR = RAW / "gpu"
ORNN_NAMES = {"H100": "H100 SXM", "H200": "H200", "B200": "B200", "B300": "B300"}
SD_GPUS = ("h100", "h200", "b200", "b300", "a100")
# Silicon Data index levels from dated secondary compilations (facts_supply 2.2; rillor.com, gpuwerk.com, Silicon
# Data blogs quoted there; UNVERIFIED against the primary pages). Used only to measure month-scale drift/volatility.
SD_SECONDARY = {
    "h100": {"2025-05-27": 2.37, "2025-12-09": 2.00, "2026-01-06": 2.20, "2026-04-08": 2.47, "2026-05-04": 2.57,
             "2026-06-05": 2.79, "2026-07-27": 2.75, "2026-10-09": 2.85, "2026-11-07": 3.04},
    "b200": {"2026-09-01": 5.62, "2026-10-09": 5.93, "2026-11-07": 6.80},
    "h200": {"2026-05-04": 2.70, "2026-07-27": 3.09, "2026-10-09": 3.39, "2026-11-07": 3.53},
}


def _ornn_rows(j: dict, gpu: str, fetched: str) -> list:
    rows = []
    for r in (j or {}).get("data", []) or []:
        ts = r.get("timestamp") or r.get("date")
        try:
            d = pd.Timestamp(ts).tz_convert(NY).date()      # settles 12:00 AM ET -> ET calendar date
            rows.append(dict(gpu=gpu, date=str(d), value=float(r["index_value"]), fetched_utc=fetched))
        except Exception:
            continue
    return rows


def ornn_daily(refresh: str = "auto", max_age_h: float = 6.0) -> pd.DataFrame:
    """Ornn OCPI daily settled values (US$/GPU-hr) for H100 SXM, H200, B200, B300: cached history (appended at every
    fetch; later fetches override a date's value) from the free public API (3-month window per call)."""
    GPU_DIR.mkdir(parents=True, exist_ok=True)
    fn = GPU_DIR / "ornn_daily.csv"
    cols = ["gpu", "date", "value", "fetched_utc"]
    old = pd.read_csv(fn, dtype={"date": str}) if fn.exists() else pd.DataFrame(columns=cols)
    new = []
    if not fn.exists():                       # seed from the first probe (fetched 2026-12-11 03:11Z)
        for g in ORNN_NAMES:
            p = GPU_DIR / "seed" / f"ornn_hist_{g}.json"
            if p.exists():
                new += _ornn_rows(json.loads(p.read_text()), g, "2026-12-11T03:11:35Z")
    if refresh == "force" or (refresh == "auto" and _age_hours(fn) > max_age_h):
        now = utc_now()
        for g, name in ORNN_NAMES.items():
            t = _get(f"https://data.ornn.com/api/public-index/gpu/{requests.utils.quote(name)}/index-history",
                     timeout=20, tries=2)
            try:
                new += _ornn_rows(json.loads(t), g, now) if t else []
            except Exception:
                pass
        t = _get("https://data.ornn.com/api/public-index/daily-index/all", timeout=20, tries=2)
        try:
            inv = {v: k for k, v in ORNN_NAMES.items()}
            for r in json.loads(t).get("data", []) if t else []:
                if r.get("gpu_type") in inv and r.get("region", "global") == "global":
                    new += _ornn_rows({"data": [r]}, inv[r["gpu_type"]], now)
        except Exception:
            pass
        if new:
            _write_meta(fn, source="https://data.ornn.com/api/public-index/gpu/<name>/index-history; daily-index/all")
    if new:
        df = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        df = df.sort_values("fetched_utc").drop_duplicates(["gpu", "date"], keep="last").sort_values(["gpu", "date"])
        df.to_csv(fn, index=False)
        if not _read_meta(fn):
            _write_meta(fn, source="seed probe files", fetched_utc="2026-12-11T03:11:35Z")
        return df.reset_index(drop=True)
    return old


def _sd_parse(h: str) -> tuple[list, str | None]:
    """(rows [(date, value)], as_of) from a Silicon Data index page: the neo-cloud 'rental price trend' table."""
    m = re.search(r"<caption[^>]*>[^<]*rental price trend.*?</caption>(.*?)</table>", h, flags=re.S)
    rows = []
    if m:
        for d, v in re.findall(r'<th scope="row">([A-Za-z]{3} \d{1,2}, \d{4})</th><td>([\d.]+)</td>', m.group(1)):
            rows.append((str(pd.Timestamp(d).date()), float(v)))
    a = re.search(r">As of ([A-Za-z]+ \d{1,2}, \d{4})</p>", h)
    return rows, (str(pd.Timestamp(a.group(1)).date()) if a else None)


def sd_daily(refresh: str = "auto", max_age_h: float = 6.0) -> pd.DataFrame:
    """Silicon Data neo-cloud rental indices (SDH100RT, SDB200RT, ...; US$/GPU-hr), daily readings parsed from the
    public index pages (30-day window per page) and accumulated in a cache. Columns: gpu, date, value, page."""
    pages_dir = GPU_DIR / "sd_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    fn = GPU_DIR / "sd_daily.csv"
    if refresh == "force" or (refresh == "auto" and _age_hours(fn) > max_age_h and _attempt_age_hours(fn) > RETRY_H):
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%MZ")
        saved = 0
        for g in SD_GPUS:
            t = _get(f"https://www.silicondata.com/products/silicon-index/{g}", timeout=25, tries=2)
            if t and "rental price trend" in t:
                (pages_dir / f"{g}_{stamp}.html").write_text(t, encoding="utf-8")
                saved += 1
        _mark_attempt(fn, saved > 0, source="https://www.silicondata.com/products/silicon-index/{h100,h200,b200,b300,a100}",
                      n_pages=saved)
    rows = []
    for p in sorted(pages_dir.glob("*.html")):
        g = p.name.split("_")[0]
        rr, asof = _sd_parse(p.read_text(encoding="utf-8", errors="replace"))
        for d, v in rr:
            rows.append(dict(gpu=g, date=d, value=v, page=p.name, as_of=asof))
    df = pd.DataFrame(rows, columns=["gpu", "date", "value", "page", "as_of"])
    if len(df):
        df = df.sort_values("page").drop_duplicates(["gpu", "date"], keep="last").sort_values(["gpu", "date"])
    txt = df.to_csv(index=False)
    if not fn.exists() or fn.read_text() != txt:     # a read that changes nothing writes nothing
        fn.write_text(txt)
    if not _read_meta(fn):
        _write_meta(fn, source="seed pages fetched 2026-12-11T02:33Z", fetched_utc="2026-12-11T02:33:00Z")
    return df.reset_index(drop=True)


# =============================================================================================== data: prediction markets

POLY_SLUGS = {f"ornn_avg_{g}_{m}": f"{g.lower()}-average-rental-price-in-{mn}"
              for g in ("H100", "H200", "B200", "B300")
              for m, mn in (("2026-12", "december-2026"), ("2027-01", "january-2027"))}
POLY_IDS = {"ornn_avg_H100_2026-12": 1445599, "ornn_avg_B200_2026-12": 1445719, "ornn_avg_H200_2026-12": 1461523,
            "ornn_avg_B300_2026-12": 1445704, "ornn_avg_H100_2027-01": 1445760, "ornn_avg_B200_2027-01": 1445749,
            "ornn_avg_B300_2027-01": 1445720, "amzn_capex_2026": 407875}
KALSHI_SERIES = ("KXSKEXPYOY", "KXH100MON", "KXB200MON", "KXH100W", "KXB200W", "KXDRAMAY", "KXAAMMCAPEX", "KXTSM")


def poly_events(refresh: str = "auto", max_age_h: float = 3.0) -> dict:
    """Polymarket (gamma API) events by id, plus slug lookups for the Ornn monthly-average ladders. Cached JSON."""
    d = RAW / "poly"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    keys = sorted(set(POLY_IDS) | set(POLY_SLUGS))
    for k in keys:
        fn = d / f"{k}.json"
        if refresh == "force" or (refresh == "auto" and _age_hours(fn) > max_age_h):
            t = None
            if k in POLY_IDS:
                t = _get(f"https://gamma-api.polymarket.com/events/{POLY_IDS[k]}", timeout=15, tries=2)
            if not t and k in POLY_SLUGS:
                t2 = _get("https://gamma-api.polymarket.com/events", params={"slug": POLY_SLUGS[k]}, timeout=15, tries=2)
                try:
                    lst = json.loads(t2) if t2 else []
                    t = json.dumps(lst[0]) if lst else None
                except Exception:
                    t = None
            if t and t.lstrip().startswith("{"):
                fn.write_text(t)
                _write_meta(fn, url=f"https://gamma-api.polymarket.com/events/{POLY_IDS.get(k, 'slug=' + POLY_SLUGS.get(k, ''))}")
            elif not fn.exists():
                _write_meta(fn, missing=True)
        if fn.exists():
            try:
                out[k] = (json.loads(fn.read_text()), _read_meta(fn).get("fetched_utc"))
            except Exception:
                pass
    return out


PM_MAX_SPREAD = 0.10    # widest bid/ask spread (probability units) at which the midpoint is the market value
PM_MIN_LIQ = 500.0      # Polymarket book liquidity (US$) below which there is no market value; Kalshi: market liquidity
PM_MAX_AGE_H = 6.0      # a quote fetched more than this many hours before the run is stale: no market value


def _fnum(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def book_mid(bid, ask, size=None, min_size=None, max_spread: float = PM_MAX_SPREAD) -> tuple[float, str]:
    """The one market-price rule for prediction markets (probability units): the bid/ask midpoint only when the book
    has both sides (0 < bid <= ask < 1), the spread is <= max_spread and the size gate passes (size >= min_size);
    otherwise NaN and the reason: no_book, one_sided, crossed, wide_spread or thin_liq. A last trade or a displayed
    price is never used as the market value."""
    b, a = _fnum(bid), _fnum(ask)
    b = b if (b is not None and b > 0) else None
    a = a if (a is not None and a < 1) else None
    if b is None and a is None:
        return np.nan, "no_book"
    if b is None or a is None:
        return np.nan, "one_sided"
    if a < b:
        return np.nan, "crossed"
    if round(a - b, 9) > max_spread:
        return np.nan, "wide_spread"
    if min_size is not None and (_fnum(size) is None or _fnum(size) < min_size):
        return np.nan, "thin_liq"
    return 0.5 * (b + a), "mid"


def poly_ladder(ev: dict) -> list:
    """[dict(strike, p, bid, ask, last, disp, liq, q, closed, id, rule)] for an 'above $X' ladder. p and rule come from
    book_mid with the Polymarket liquidity gate (PM_MIN_LIQ): the midpoint, or NaN with the reason. The last trade and
    the displayed price are kept for the record only."""
    out = []
    for m in ev.get("markets", []) or []:
        title = m.get("groupItemTitle") or m.get("question") or ""
        s = re.search(r"\$?\s?([\d.]+)\s*([BbMm])?", title.replace(",", ""))
        if not s or "above" not in (title + m.get("question", "")).lower():
            continue
        k = float(s.group(1))
        bid, ask, last = m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice")
        try:
            disp = float(json.loads(m.get("outcomePrices", "[]"))[0])
        except Exception:
            disp = np.nan
        liq = _fnum(m.get("liquidity")) or 0.0
        p, rule = book_mid(bid, ask, liq, PM_MIN_LIQ)
        out.append(dict(strike=k, p=p, bid=bid, ask=ask, last=last, disp=disp, liq=liq, q=m.get("question", ""),
                        closed=bool(m.get("closed")), id=m.get("id"), rule=rule))
    return sorted(out, key=lambda r: r["strike"])


def quote_gate(fetched: str | None, origin: pd.Timestamp, asof_utc: pd.Timestamp | None = None,
               backdated: bool = False, tag: str = "pm") -> tuple[list, list]:
    """(reasons to blank the market value, flags) from a quote's fetch time: unknown; after the run (asof) or after
    the origin's New York date; older than PM_MAX_AGE_H at the run; or a back-dated replay (no market value)."""
    why, fl = [], []
    asof_utc = asof_utc if asof_utc is not None else pd.Timestamp.now(tz="UTC")
    ts = None
    try:
        ts = pd.Timestamp(fetched) if fetched else None
        if ts is not None and not pd.isna(ts):
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        else:
            ts = None
    except Exception:
        ts = None
    if ts is None:
        why.append("fetch_time_unknown")
        fl.append(f"{tag}_fetch_time_unknown")
    elif ts.tz_convert(NY).tz_localize(None).normalize() > origin.normalize() or ts > asof_utc:
        why.append("after_origin")
        fl.append(f"{tag}_after_origin")
    else:
        age = (asof_utc - ts).total_seconds() / 3600.0
        if age > PM_MAX_AGE_H:
            why.append("stale")
            fl.append(f"{tag}_stale={age:.0f}h")
    if backdated:
        why.append("backdated_replay")
    return why, fl


def pm_quote(r: dict, fetched: str | None, origin: pd.Timestamp, asof_utc: pd.Timestamp | None = None,
             backdated: bool = False) -> tuple[float, list, str]:
    """(market value, flags, detail) for one Polymarket ladder rung: the rung's book_mid value, blanked by quote_gate.
    Flags: pm_fetched, pm_rule, pm_liq (US$, rounded) and pm_blank=<reasons> whenever the value is blank; detail keeps
    bid / ask / last / liquidity / fetch time."""
    rule = r.get("rule")
    p = r.get("p", np.nan)
    liq = _fnum(r.get("liq")) or 0.0
    fl = [f"pm_fetched={fetched}", f"pm_rule={rule}", f"pm_liq={liq:.0f}"]
    why = [] if rule == "mid" else [str(rule)]
    w2, f2 = quote_gate(fetched, origin, asof_utc, backdated, "pm")
    why += w2
    fl += f2
    if why:
        p = np.nan
        fl.append("pm_blank=" + "+".join(why))
    detail = (f"polymarket bid {r.get('bid')} ask {r.get('ask')} last {r.get('last')} liquidity ${liq:,.0f} "
              f"fetched {fetched}" + (f"; market blank: {'+'.join(why)}" if why else "; market = midpoint"))
    return p, fl, detail


def kalshi_quote(mk: dict, fetched: str | None, origin: pd.Timestamp, asof_utc: pd.Timestamp | None = None,
                 backdated: bool = False) -> tuple[float, list, str]:
    """(market value, flags, detail) for one Kalshi market under the same rule as Polymarket: yes bid/ask (cents or
    dollars) both quoted, spread <= 10 cents, market liquidity >= PM_MIN_LIQ US$, quote fetched before the run and
    < PM_MAX_AGE_H old."""
    def dollars(k):
        v = _fnum(mk.get(f"{k}_dollars"))
        if v is None:
            c = _fnum(mk.get(k))
            v = None if c is None else c / 100.0
        return v
    bid, ask, liq = dollars("yes_bid"), dollars("yes_ask"), dollars("liquidity")
    p, rule = book_mid(bid, ask, liq, PM_MIN_LIQ)
    why = [] if rule == "mid" else [rule]
    w2, f2 = quote_gate(fetched, origin, asof_utc, backdated, "kalshi")
    why += w2
    fl = [f"kalshi_fetched={fetched}", f"kalshi_rule={rule}"] + f2
    if why:
        p = np.nan
        fl.append("pm_blank=" + "+".join(why))
    detail = (f"kalshi yes bid {bid} ask {ask} last {mk.get('last_price')} liquidity "
              f"{'n/a' if liq is None else f'${liq:,.0f}'} open interest {mk.get('open_interest')} fetched {fetched}"
              + (f"; market blank: {'+'.join(why)}" if why else "; market = midpoint"))
    return p, fl, detail


def kalshi_open(refresh: str = "auto", max_age_h: float = 6.0) -> dict:
    """Open Kalshi events for the supply-chain series (KXSKEXPYOY = South Korea exports YoY, KXH100MON/KXB200MON =
    Ornn monthly prices, ...). Cached; returns {series: [events with nested markets]}."""
    d = RAW / "kalshi"
    d.mkdir(parents=True, exist_ok=True)
    fn = d / "open_events.json"
    if refresh == "force" or (refresh == "auto" and _age_hours(fn) > max_age_h):
        res = {}
        for s in KALSHI_SERIES:
            t = _get("https://api.elections.kalshi.com/trade-api/v2/events",
                     params={"series_ticker": s, "status": "open", "with_nested_markets": "true", "limit": 20},
                     timeout=15, tries=2)
            try:
                res[s] = json.loads(t).get("events", []) if t else None
            except Exception:
                res[s] = None
        if any(v is not None for v in res.values()):
            fn.write_text(json.dumps(res))
            _write_meta(fn, url="https://api.elections.kalshi.com/trade-api/v2/events?series_ticker=<s>&status=open")
    try:
        return json.loads(fn.read_text())
    except Exception:
        return {}


# =============================================================================================== row helper

P_CLIP = (0.02, 0.98)   # model probabilities of events not yet decided are published inside this range (SUPPLY.md 1)
NO_SCORE = "no_score"   # rows carrying this flag are records or fragile numbers, not forecasts to score (SUPPLY.md 1)


class Rows:
    """Collects output rows in the edge run-file schema.

    origin = the information date (the New York date the run is made); base = the run's base session (t0, the file
    origin edgerun writes): horizon_sessions = NYSE sessions after base up to exit_day (0 when exit_day = base).
    Forecast rows (everything except observed records, flag observed_provisional) whose exit_day is before the
    information date are not written (their outcome is public); a forecast resolving on the information date is
    written with exit_day_reached;no_score unless its release comes after both runs of that day (AFTER_US_CLOSE).
    Probability rows: the model value is clipped to P_CLIP unless the event is already decided by published data
    (flag `decided`, also no_score); a clipped row keeps its raw value in the flag p_clipped_raw=... Benchmark rows
    are no_score. exit_est marks an exit date that is an estimate (RELEASE text 'est' / 'tentative'). A back-dated
    run (origin before today's New York date) is a replay: no market values, every row backdated_replay;no_score."""

    def __init__(self, origin: pd.Timestamp, asof: str, version: str, base: pd.Timestamp | None = None,
                 now_ny: pd.Timestamp | None = None):
        self.origin = pd.Timestamp(origin).normalize()
        self.base = pd.Timestamp(base).normalize() if base is not None else self.origin
        self.asof, self.version, self.rows, self.dropped = asof, version, [], []
        now_ny = now_ny if now_ny is not None else pd.Timestamp.now(tz=NY).tz_localize(None)
        self.backdated = bool(self.origin < now_ny.normalize())
        # prediction-market quotes are judged at the moment they are read (quote_gate's default, the current time):
        # a quote refreshed during this run is not "after the run"; tests pass a fixed time instead
        self.asof_utc = None

    def add(self, section, key, event, model, unit, engine, exit_day, *, market=None, market_method="none",
            flags=(), maps_to="", note="", horizon=None, decided=False, detail=""):
        ed = pd.Timestamp(exit_day).normalize()
        rk = getattr(exit_day, "key", None)
        fl = [f for f in flags if f]
        record = "observed_provisional" in fl
        no_score = NO_SCORE in fl
        if not record:
            if ed < self.origin:
                self.dropped.append(f"{key}/{event}@{ed.date()}")
                return
            if ed == self.origin and rk not in AFTER_US_CLOSE:
                fl.append("exit_day_reached")
                no_score = True
        if rk is not None and re.search(r"\best\b|tentative", RELEASE[rk][1]):
            fl.append("exit_est")
        if horizon is not None:
            h = horizon
        elif ed > self.base:
            h = sessions_between(self.base, ed)
        else:
            h = None if record else 0
        mk = None if market is None or not np.isfinite(market) else float(market)
        md = None if model is None or not np.isfinite(model) else float(model)
        if unit == "prob" and md is not None:
            if decided:
                fl.append("decided")
                no_score = True
            elif not P_CLIP[0] <= md <= P_CLIP[1]:
                fl.append(f"p_clipped_raw={md:.4g}")
                md = float(np.clip(md, *P_CLIP))
        if "benchmark_only" in fl:
            no_score = True
        if self.backdated:
            fl.append("backdated_replay")
            no_score = True
            if mk is not None:
                mk = None
                detail = (detail + "; " if detail else "") + "market blank: backdated_replay"
        if no_score and NO_SCORE not in fl:
            fl.append(NO_SCORE)
        self.rows.append(dict(origin=str(self.origin.date()), asof_ny=self.asof, section=section, key=key, event=event,
                              horizon_sessions=h, exit_day=str(ed.date()), model=md, market=mk,
                              gap=(md - mk) if (md is not None and mk is not None) else None, unit=unit,
                              model_engine=engine, market_method=market_method, model_version=self.version,
                              flags=";".join(fl), maps_to=maps_to, note=note, detail=detail,
                              info_date=str(self.origin.date()), base_session=str(self.base.date())))

    def dist(self, section, key, draws, unit, engine, exit_day, *, point=None, flags=(), maps_to="", note="",
             market=None, market_method="none"):
        """point + q05..q95 rows for one predictive distribution (draws)."""
        q = qdict(draws)
        pt = float(np.median(draws)) if point is None else float(point)
        self.add(section, key, "point", pt, unit, engine, exit_day, flags=flags, maps_to=maps_to, note=note,
                 market=market, market_method=market_method)
        for k, v in q.items():
            self.add(section, key, k, v, unit, engine, exit_day, flags=flags, maps_to=maps_to, note=note)


def p_of(draws, fn) -> float:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return float(np.mean(fn(d))) if len(d) else np.nan


UNDERCOVER = 0.85     # a procedure whose out-of-sample 90% coverage is below this is flagged undercovered_cov90=x


def undercov(cov90) -> list:
    """['undercovered_cov90=x'] when the procedure's rolling out-of-sample 90% coverage is below UNDERCOVER."""
    try:
        c = float(cov90)
    except (TypeError, ValueError):
        return []
    return [f"undercovered_cov90={c:.2f}"] if np.isfinite(c) and c < UNDERCOVER else []


# =============================================================================================== model: memory (C2)

def tf_table() -> pd.DataFrame:
    t = pd.DataFrame(TF_PRINTS, columns=["product", "quarter", "pub", "lo", "hi", "kind", "url"])
    t["pub"] = pd.to_datetime(t["pub"])
    t["mid"] = (t["lo"] + t["hi"]) / 2.0
    return t


def tf_history(t: pd.DataFrame, window_days: int = 65) -> pd.DataFrame:
    """Per (product, quarter) with a first print: delta to the latest print within `window_days` of the first print
    (0 if none; 'next-print' target) and the miss of the first print vs TrendForce's realized estimate ('real')."""
    out = []
    for (p, q), g in t.groupby(["product", "quarter"]):
        f = g[g["kind"] == "first"]
        if f.empty:
            continue
        f = f.iloc[0]
        later = g[(g["pub"] > f["pub"]) & (g["pub"] <= f["pub"] + pd.Timedelta(days=window_days))]
        nxt = later.sort_values("pub").iloc[-1] if len(later) else None
        real = g[g["kind"] == "real"]
        out.append(dict(product=p, quarter=q, first_pub=f["pub"], first_mid=f["mid"],
                        next_delta=(nxt["mid"] - f["mid"]) if nxt is not None else 0.0,
                        next_known=f["pub"] + pd.Timedelta(days=window_days),
                        real_delta=(real.iloc[0]["mid"] - f["mid"]) if len(real) else np.nan,
                        real_pub=real.iloc[0]["pub"] if len(real) else pd.NaT))
    return pd.DataFrame(out).sort_values("first_pub").reset_index(drop=True)


def tf_mixture_draws(deltas_same: list, deltas_pool: list, n=N_SIM, rng=None, p0: str = "hist") -> np.ndarray:
    """Revision/miss draws: 0 with probability p0, else a sign-symmetrised magnitude drawn from the POOLED (both
    products) non-zero history with Gaussian smoothing (bandwidth 0.25 x magnitude, floor 1pp). p0 modes:
      hist      p0 ~ Beta(z + 1/2, nz + 1/2), z/nz = unchanged/changed counts in the SAME product's history (Jeffreys);
      jeffreys  p0 ~ Beta(1/2, 1/2): the same rule with an empty reference class (z = nz = 0);
      forced    p0 = 0 (a change is certain).
    The uniform, sign and magnitude draws come first and are identical in every mode (common random numbers); the
    Beta draw comes last because its sampler uses a parameter-dependent number of random values. Sign symmetry is
    pre-declared: the 2025-26 sample is one up-cycle and cannot identify the direction of the next revision."""
    rng = rng or np.random.default_rng(SEED)
    same = np.asarray([x for x in deltas_same if np.isfinite(x)], float)
    mags = np.abs(np.asarray([x for x in deltas_pool if np.isfinite(x) and x != 0], float))
    z, nz = (int(np.sum(same == 0)), int(np.sum(same != 0))) if p0 == "hist" else (0, 0)
    if len(mags) == 0:
        return np.zeros(n)
    u = rng.random(n)
    s = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    m = rng.choice(mags, n)
    m = np.abs(m + rng.standard_normal(n) * np.maximum(0.25 * m, 1.0))
    pz = rng.beta(z + 0.5, nz + 0.5, n)
    zero = (u < pz) & (p0 != "forced")
    return np.where(zero, 0.0, s * m)


def tf_qstart(q: str) -> pd.Timestamp:
    """'1Q27' -> 2027-01-01."""
    return pd.Period(f"20{q[2:]}Q{q[0]}", freq="Q").start_time


def tf_regular_firsts(t: pd.DataFrame, product: str, upto: pd.Timestamp = FIT_END) -> pd.DataFrame:
    """The product's first prints that came in TrendForce's regular quarterly table (published within 10 days of the
    quarter start; all 1Q25-4Q26 first prints), published <= upto, with their day offset to the quarter start."""
    f = t[(t["product"] == product) & (t["kind"] == "first") & (t["pub"] <= upto)].copy()
    f["offset_days"] = [(p - tf_qstart(q)).days for p, q in zip(f["pub"], f["quarter"])]
    return f[f["offset_days"].abs() <= 10]


def tf_eval(hist: pd.DataFrame, target: str, asof: pd.Timestamp | None = None) -> dict:
    """Rolling-origin evaluation of the mixture rule: for each (product, quarter) in first-print order, build draws
    from quarters whose outcome was public before that quarter's first print; record PIT, 50/90% coverage, and the
    Brier score of the C2-style events (delta-shifted midpoint <= 0 and >= 10)."""
    col, known = ("next_delta", "next_known") if target == "next" else ("real_delta", "real_pub")
    recs = []
    for i, r in hist.iterrows():
        prior = hist[(hist[known] < r["first_pub"]) & hist[col].notna()]
        if len(prior) < 3 or not np.isfinite(r[col]) or (asof is not None and not (r[known] <= asof)):
            continue
        d = tf_mixture_draws(prior[prior["product"] == r["product"]][col].tolist(), prior[col].tolist(), 20000,
                             np.random.default_rng(SEED + i))
        y = r["first_mid"] + d
        act = r["first_mid"] + r[col]
        lo50, hi50, lo90, hi90 = np.quantile(y, [0.25, 0.75, 0.05, 0.95])
        p_le0, p_ge10 = float(np.mean(y <= 0)), float(np.mean(y >= 10))
        recs.append(dict(product=r["product"], quarter=r["quarter"], n_prior=len(prior), actual=act,
                         in50=bool(lo50 <= act <= hi50), in90=bool(lo90 <= act <= hi90),
                         pit=float(np.mean(y < act) + 0.5 * np.mean(y == act)),
                         brier_le0=(p_le0 - float(act <= 0)) ** 2, brier_ge10=(p_ge10 - float(act >= 10)) ** 2))
    df = pd.DataFrame(recs)
    if df.empty:
        return {"n": 0}
    return {"n": int(len(df)), "cov50": float(df["in50"].mean()), "cov90": float(df["in90"].mean()),
            "brier_le0": float(df["brier_le0"].mean()), "brier_ge10": float(df["brier_ge10"].mean()),
            "records": df.to_dict(orient="records")}


def fixings_fit(all_series: dict, fit_end: pd.Timestamp = FIT_END) -> tuple[float, list, list]:
    """Pooled AR(1) coefficient on consecutive MoM log changes (months released <= fit_end) and the rolling-origin
    errors of the damped-momentum rule (each forecast uses phi estimated from earlier pairs only)."""
    pairs = []
    for name, ser in all_series.items():
        s = pd.Series({ym(k): v for k, v in ser.items()}).sort_index()
        lc = np.log(s)
        for m in s.index:
            if (m - 1) in s.index and (m - 2) in s.index:
                pairs.append(dict(name=name, month=m, x=lc[m - 1] - lc[m - 2], y=lc[m] - lc[m - 1],
                                  rel=(m + 1).to_timestamp() - pd.Timedelta(days=1)))
    p = pd.DataFrame(pairs).sort_values("month").reset_index(drop=True)
    fit = p[p["rel"] <= fit_end]
    phi = float(np.clip((fit["x"] * fit["y"]).sum() / max((fit["x"] ** 2).sum(), 1e-12), -1, 1)) if len(fit) else 0.5
    errs, errs_all = [], []
    for i, r in p.iterrows():
        prior = p[(p["rel"] < r["rel"])]
        if len(prior) < 3:
            continue
        ph = float(np.clip((prior["x"] * prior["y"]).sum() / max((prior["x"] ** 2).sum(), 1e-12), -1, 1))
        e = r["y"] - ph * r["x"]
        errs_all.append(e)
        if r["rel"] <= fit_end:
            errs.append(e)
    return phi, errs, errs_all


# =============================================================================================== model: GPU rental indices (C10)

DRIFT_MULT = 0.5      # Ornn family: share of the trailing slope carried forward (its own pre-FIT_END CRPS check, validate_all)
DRIFT_GRID = (0.0, 0.5, 1.0)                # multipliers compared in validation and shown as C10 sensitivity
SD_MAX_GAP = 60       # Silicon Data variance uses intervals of at most this many days (the forecast/validation range)


def trailing_slope(dates, logv, end: pd.Timestamp, window_days: int = 60) -> float:
    """OLS slope (per calendar day) of log values over the trailing `window_days` ending at `end` (0 if < 3 points)."""
    d = pd.to_datetime(pd.Series(dates).values)
    m = (d <= end) & (d > end - pd.Timedelta(days=window_days))
    if m.sum() < 3:
        return 0.0
    x = (d[m] - end).days.values.astype(float)
    y = np.asarray(logv)[m]
    return float(np.polyfit(x, y, 1)[0])


def drift_rule(dates: pd.Series, logv: pd.Series, end: pd.Timestamp, window_days: int = 60,
               mult: float | None = None) -> tuple[float, float]:
    """Drift rule for rental indices: mult x the trailing OLS slope, with drift uncertainty sd = |mult x slope| (draws
    ~ N(mu, mu^2)). mult defaults to DRIFT_MULT = 0.5 (Ornn); Silicon Data uses SD_DRIFT_MULT = 0. Each family's
    multiplier is the argmin of its own pre-FIT_END CRPS check over DRIFT_GRID (validate_all drift_rule_check)."""
    b = trailing_slope(dates, logv, end, window_days)
    k = DRIFT_MULT if mult is None else mult
    return k * b, abs(k * b)


def sd_var(index: pd.DatetimeIndex, logv: np.ndarray, max_gap: int = SD_MAX_GAP) -> tuple[float, int, int]:
    """Per-day variance of an irregular log series (Silicon Data): intervals with 0 < gap <= max_gap days, demeaned
    by their own average drift sum(dlog)/sum(dt): var = sum((dlog - m dt)^2) / sum(dt). Returns (var, df, n_intervals),
    df = n - 1. (The first build demeaned every interval with the CURRENT trailing slope; one 196-day 2025 interval of
    a falling H100 index then supplied 91% of the sum of squares and doubled the daily sd.)"""
    idx = pd.DatetimeIndex(index)
    lv = np.asarray(logv, float)
    if len(lv) < 2:
        return np.nan, 1, 0
    dt = np.diff(idx.values).astype("timedelta64[D]").astype(float)
    dl = np.diff(lv)
    ok = (dt > 0) & (dt <= max_gap)
    if not ok.any():
        return np.nan, 1, 0
    m = dl[ok].sum() / dt[ok].sum()
    var = float(np.sum((dl[ok] - m * dt[ok]) ** 2) / dt[ok].sum())
    return var, max(int(ok.sum()) - 1, 1), int(ok.sum())


def sd_jitter(index: pd.DatetimeIndex, logv: np.ndarray) -> dict:
    """Day-to-day behaviour of a Silicon Data series: sd of 1-day log changes and the lag-1 autocorrelation of
    consecutive 1-day changes (negative = readings jitter around a smoother path, so multi-week changes are smaller
    than a random walk with the 1-day variance implies). Diagnostic for the widen-only scale rule (validate_all)."""
    idx = pd.DatetimeIndex(index)
    lv = np.asarray(logv, float)
    if len(lv) < 3:
        return dict(n_1day=0, sd_1day=None, lag1_autocorr=None, n_pairs=0)
    dt = np.diff(idx.values).astype("timedelta64[D]").astype(int)
    dl = np.diff(lv)
    d1 = dl[dt == 1]
    pr = np.array([(dl[i], dl[i + 1]) for i in range(len(dl) - 1) if dt[i] == 1 and dt[i + 1] == 1])
    ac = float(np.corrcoef(pr.T)[0, 1]) if len(pr) > 3 else None
    return dict(n_1day=int(len(d1)), sd_1day=float(np.std(d1, ddof=1)) if len(d1) > 1 else None,
                lag1_autocorr=ac, n_pairs=int(len(pr)))


def _crps(draws: np.ndarray, a: float, k: int = 1000) -> float:
    """Sample CRPS of draws against outcome a (draws thinned to about k for the pairwise term)."""
    ds = np.sort(np.asarray(draws, float))[:: max(1, len(draws) // k)]
    return float(np.mean(np.abs(ds - a)) - 0.5 * np.mean(np.abs(ds[:, None] - ds[None, :])))


def _ll_kalman(y: np.ndarray, mu: float, q: float, w: float, phi: float):
    """Level + AR(1) deviation on log values: y_t = l_t + u_t, l_t = l_{t-1} + mu + eta (var q),
    u_t = phi u_{t-1} + nu (var w). Returns (loglik, mean_T [l, u], cov_T)."""
    F = np.array([[1.0, 0.0], [0.0, phi]])
    Q = np.diag([q, w])
    Z = np.array([1.0, 1.0])
    a = np.array([y[0], 0.0])
    P = np.diag([q, w / max(1 - phi * phi, 1e-6)])
    ll = 0.0
    for t in range(len(y)):
        if t > 0:
            a = F @ a + np.array([mu, 0.0])
            P = F @ P @ F.T + Q
        S = float(Z @ P @ Z) + 1e-12
        v = y[t] - float(Z @ a)
        if t > 0:
            ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        K = (P @ Z) / S
        a = a + K * v
        P = P - np.outer(K, Z @ P)
    return ll, a, P


def ll_fit(y: np.ndarray, mu: float) -> tuple[float, float, float]:
    """MLE of (q, w, phi) for the level + AR(1) model (q, w log-parameterised, phi = tanh)."""
    from scipy.optimize import minimize
    v0 = max(np.var(np.diff(y)), 1e-6)
    f = lambda p: -_ll_kalman(y, mu, np.exp(p[0]), np.exp(p[1]), float(np.tanh(p[2])))[0]
    best = None
    for x0 in ([np.log(v0 / 4), np.log(v0 / 2), 1.0], [np.log(v0 / 2), np.log(v0 / 10), 0.0]):
        res = minimize(f, x0=x0, method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 600})
        if best is None or res.fun < best.fun:
            best = res
    return float(np.exp(best.x[0])), float(np.exp(best.x[1])), float(np.tanh(best.x[2]))


def ornn_fit(df_g: pd.DataFrame, fit_end: pd.Timestamp, mult: float | None = None) -> dict:
    """Drift rule + MLE (q, w, phi) on log values through fit_end."""
    d = df_g.copy()
    d["date"] = pd.to_datetime(d["date"])
    fit = d[d["date"] <= fit_end].sort_values("date")
    mu, mu_sd = drift_rule(fit["date"], np.log(fit["value"]), fit_end, mult=mult)
    q, w, phi = ll_fit(np.log(fit["value"].values), mu)
    return dict(mu=mu, mu_sd=mu_sd, q=q, w=w, phi=phi, n_fit=int(len(fit)))


def ornn_sim(df_g: pd.DataFrame, fit_end: pd.Timestamp, last_day: pd.Timestamp, end_day: pd.Timestamp,
             n=N_SIM, rng=None, q_floor: float = 0.0, params: dict | None = None) -> tuple[pd.DatetimeIndex, np.ndarray, dict]:
    """Simulated daily Ornn values for (last observed day, end_day]: level (random walk + drift rule) plus AR(1)
    deviation on log values, parameters by MLE through fit_end, state filtered through the last observation
    <= last_day. Returns (dates, paths[n, days], info)."""
    rng = rng or np.random.default_rng(SEED)
    d = df_g.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    pr = params or ornn_fit(d, fit_end)
    mu, mu_sd, w, phi = pr["mu"], pr["mu_sd"], pr["w"], pr["phi"]
    q = max(pr["q"], q_floor)            # level-variance floor (pile-up at zero; SUPPLY.md)
    obs = d[d["date"] <= last_day]
    _, aT, PT = _ll_kalman(np.log(obs["value"].values), mu, q, w, phi)
    T = obs["date"].max()
    dates = pd.date_range(T + pd.Timedelta(days=1), end_day, freq="D")
    k = len(dates)
    info = dict(mu=mu, mu_sd=mu_sd, q=q, q_mle=pr["q"], w=w, phi=phi, last_obs=str(T.date()), n_fit=pr["n_fit"])
    if k == 0:
        return dates, np.zeros((n, 0)), info
    L = np.linalg.cholesky(PT + 1e-12 * np.eye(2))
    s0 = aT[None, :] + rng.standard_normal((n, 2)) @ L.T
    mud = mu + mu_sd * rng.standard_normal(n)
    lev = s0[:, 0][:, None] + np.cumsum(mud[:, None] + np.sqrt(q) * rng.standard_normal((n, k)), axis=1)
    u = np.empty((n, k))
    prev = s0[:, 1]
    nu = np.sqrt(w) * rng.standard_normal((n, k))
    for j in range(k):
        prev = phi * prev + nu[:, j]
        u[:, j] = prev
    return dates, np.exp(lev + u), info


def month_average_draws(df_g: pd.DataFrame, month: pd.Period, dates, paths) -> np.ndarray:
    """Polymarket rule: arithmetic mean of the daily settled values dated within the month, rounded to the cent."""
    d = df_g.copy()
    d["date"] = pd.to_datetime(d["date"])
    known = d[(d["date"].dt.to_period("M") == month)]
    known = known[known["date"] < (dates[0] if len(dates) else pd.Timestamp.max)]
    sel = np.array([pd.Timestamp(x).to_period("M") == month for x in dates], bool) if len(dates) else np.zeros(0, bool)
    ndays = month.days_in_month
    tot = known["value"].sum() + (paths[:, sel].sum(axis=1) if sel.any() else 0.0)
    cnt = len(known) + int(sel.sum())
    avg = tot / max(cnt, 1)
    if cnt != ndays:
        avg = avg + 0.0  # a missing day is excluded by the rule (mean of published values); nothing to impute
    return np.round(avg, 2)


def sd_series(sd: pd.DataFrame, gpu: str, before: pd.Timestamp | None = None) -> pd.Series:
    """Silicon Data level series for one GPU: dated secondary points + the cached daily table (daily wins on a date);
    `before` keeps readings dated strictly before that day (point in time: a reading dated D is public on D+1 UTC)."""
    pts = {pd.Timestamp(k): v for k, v in SD_SECONDARY.get(gpu, {}).items()}
    for r in sd[sd["gpu"] == gpu].itertuples():
        pts[pd.Timestamp(r.date)] = r.value
    s = pd.Series(pts, dtype=float).sort_index()
    return s[s.index < before] if before is not None else s


def sd_model(sd: pd.DataFrame, gpu: str, fit_end: pd.Timestamp, mult: float | None = None,
             before: pd.Timestamp | None = None) -> dict:
    """Silicon Data index model inputs: drift rule (trailing 60 days through fit_end, secondary points + daily table)
    and per-day variance sd_var() over intervals of <= SD_MAX_GAP days through fit_end (df = intervals - 1)."""
    s = sd_series(sd, gpu, before)
    f = s[s.index <= fit_end]
    mu, mu_sd = drift_rule(f.index.to_series(), np.log(f.values), fit_end, mult=mult)
    var_day, dfree, n_int = sd_var(f.index, np.log(f.values))
    return dict(series=s, mu=mu, mu_sd=mu_sd, var_day=var_day, df=dfree, n_int=n_int,
                last_date=s.index.max(), last=float(s.iloc[-1]))


def sd_sim(m: dict, start_date: pd.Timestamp, start_val: float, end_day: pd.Timestamp, z: np.ndarray,
           rng=None) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Daily log random walk from (start_date, start_val) to end_day with drift draws N(mu, mu_sd^2) and per-path
    variance draws var_day * df / chi2_df (parameter uncertainty). z = standard-normal shocks [n, k] (allows
    correlated GPUs). Values rounded to the cent."""
    rng = rng or np.random.default_rng(SEED + 7)
    n, k = z.shape
    dates = pd.date_range(start_date + pd.Timedelta(days=1), end_day, freq="D")[:k]
    mud = m["mu"] + m["mu_sd"] * rng.standard_normal(n)
    var = m["var_day"] * m["df"] / rng.chisquare(m["df"], n)
    x = np.log(start_val) + np.cumsum(mud[:, None] + np.sqrt(var)[:, None] * z, axis=1)
    return dates, np.round(np.exp(x), 2)


# Card C10 (set 2026-12-10): "B200 spot index >= $7.50 and H100 >= $3.25 by Jan 15". Read as the first day on which
# both Silicon Data readings are at or above their thresholds (the trigger date), readings dated 2026-12-10..2027-01-15.
SD_DRIFT_MULT = 0.0   # Silicon Data family: its own pre-FIT_END CRPS check prefers no drift carry-forward (validate_all)
C10_START, C10_END = pd.Timestamp("2026-12-10"), pd.Timestamp("2027-01-15")
C10_THR = {"b200": 7.50, "h100": 3.25}
C10_RHO_SENS = (0.0, 0.6)


def sd_daily_rho(sd: pd.DataFrame, fit_end: pd.Timestamp, a: str = "b200", b: str = "h100") -> tuple[float, int]:
    """Correlation of consecutive-day log changes of two Silicon Data indices, readings dated <= fit_end."""
    pv = sd[sd["gpu"].isin([a, b])].pivot(index="date", columns="gpu", values="value")
    pv.index = pd.to_datetime(pv.index)
    pv = pv[pv.index <= fit_end].dropna()
    if len(pv) < 4 or a not in pv or b not in pv:
        return np.nan, 0
    lv = np.log(pv[[a, b]])
    gap = lv.index.to_series().diff().dt.days.values
    d = lv.diff()[gap == 1].dropna()
    return (float(d.corr().iloc[0, 1]), int(len(d))) if len(d) >= 3 else (np.nan, int(len(d)))


def c10_sim(sd: pd.DataFrame, origin: pd.Timestamp, mult: float, rho: float, k_sd: dict, n: int = N_SIM,
            seed: int = SEED + 2) -> dict:
    """Joint daily paths of SDB200RT and SDH100RT to C10_END: sd_model (drift multiplier `mult`, estimation through
    min(FIT_END, origin)) started from the last reading dated before the origin, shocks correlated at rho, scaled by k_sd.
    The same seed for every (mult, rho), so sensitivity rows differ only through the parameter.
    Returns {gpu: (dates, paths, start value, model)}."""
    mods = {g: sd_model(sd, g, min(FIT_END, origin), mult=mult, before=origin) for g in C10_THR
            if not sd[sd["gpu"] == g].empty}
    if len(mods) < 2:
        return {}
    start = min(m["last_date"] for m in mods.values())
    k = (C10_END - start).days
    if k <= 0:
        return {}
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((n, k))
    z2 = rho * z1 + np.sqrt(max(1 - rho * rho, 0.0)) * rng.standard_normal((n, k))
    out = {}
    for g, zz in (("b200", z1), ("h100", z2)):
        m = mods[g]
        sv = float(m["series"][m["series"].index <= start].iloc[-1])
        dates, paths = sd_sim(m, start, sv, C10_END, zz, np.random.default_rng(seed + (1 if g == "b200" else 2)))
        out[g] = (dates, np.round(_scale_paths(paths, k_sd.get(g, 1.0)), 2), sv, m)
    return out


def c10_events(sims: dict, origin: pd.Timestamp) -> dict:
    """C10 event probabilities from c10_sim paths. Per GPU: the reading dated C10_END >= threshold ('on'), some
    reading dated origin..C10_END >= threshold ('any'). Joint, card window C10_START..C10_END: both readings >= their
    thresholds on the same day ('same_day', the trigger reading), both on C10_END ('on'), each on some day ('each').
    Readings already published inside the card window settle the joint events (decided)."""
    if len(sims) < 2:
        return {}
    (db, b, _, mb), (dh, h, _, mh) = sims["b200"], sims["h100"]
    tb, th = C10_THR["b200"], C10_THR["h100"]
    out = {}
    for g, (dates, paths, _, m) in sims.items():
        win = np.asarray(dates >= origin)
        out[f"{g}_on"] = p_of(paths[:, -1], lambda v: v >= C10_THR[g])
        out[f"{g}_any"] = float(np.mean((paths[:, win] >= C10_THR[g]).any(axis=1))) if win.any() else np.nan
    sb, sh = mb["series"], mh["series"]
    ob = sb[(sb.index >= C10_START) & (sb.index <= db[0] - pd.Timedelta(days=1))]
    oh = sh[(sh.index >= C10_START) & (sh.index <= dh[0] - pd.Timedelta(days=1))]
    both_obs = pd.concat([ob >= tb, oh >= th], axis=1).dropna()
    hit_b, hit_h = bool((ob >= tb).any()), bool((oh >= th).any())
    out["same_day_decided"] = bool(len(both_obs) and both_obs.all(axis=1).any())
    out["each_decided"] = hit_b and hit_h
    sim_same = ((b >= tb) & (h >= th)).any(axis=1)
    out["same_day"] = 1.0 if out["same_day_decided"] else float(np.mean(sim_same))
    eb = np.ones(len(b), bool) if hit_b else (b >= tb).any(axis=1)
    eh = np.ones(len(h), bool) if hit_h else (h >= th).any(axis=1)
    out["each"] = float(np.mean(eb & eh))
    out["both_on"] = float(np.mean((b[:, -1] >= tb) & (h[:, -1] >= th)))
    return out


# =============================================================================================== model: Korea exports

# December working days (KCS convention: weekdays + 0.5 x Saturdays, holidays 0; Dec 25 is a holiday in both years):
# Dec-2025 = 24.0 (confirmed by the KCS 2026-01-02 release), Dec-2026 = 24.0 (computed).
KR_WD_FULL = {"2026-12": (24.0, 24.0)}      # month -> (current year, last year)


def _motie_rel(m: str) -> pd.Timestamp:
    """MOTIE releases month m at 09:00 KST on the 1st of the next month (19:00 ET the evening before)."""
    return (ym(m) + 1).to_timestamp()


def korea_panel(kcs: dict, asof: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per month: partial prints (d10, d20: value US$M, YoY %, working days), full-month target (MOTIE where
    transcribed, else KCS 확정치), its release date, and full-month working days (KCS monthly release on the 1st).
    asof: MOTIE months released after this date are left out (point in time; pass KCS tables through _pit_kcs)."""
    part, pre, fin, fyoy = kcs["partial"], kcs["prelim"], kcs["final"], kcs["final_yoy"]
    motie = {m for m in MOTIE_SEMI if asof is None or _motie_rel(m) <= asof}
    months = sorted(set(part.get("month", [])) | set(fin.get("month", [])) | motie | set(fyoy.get("month", [])))
    rows = []
    for m in months:
        r = dict(month=m)
        for cut in (10, 20):
            p = part[(part["month"] == m) & (part["end_day"] == cut)] if len(part) else part
            if len(p):
                p = p.iloc[-1]
                r.update({f"p{cut}": p["semis"], f"g{cut}": p["semis_yoy"], f"wc{cut}": p["wd_cy"],
                          f"wl{cut}": p["wd_ly"], f"rel{cut}": p["rel"], f"t{cut}": p["total"],
                          f"tg{cut}": p["total_yoy"]})
        if m in motie and m in MOTIE_SEMI_YOY:
            r.update(F=float(MOTIE_SEMI[m]), gF=float(MOTIE_SEMI_YOY[m]), src="MOTIE", relF=str(_motie_rel(m).date()))
        else:
            f = fin[fin["month"] == m] if len(fin) else fin
            if len(f):
                r.update(F=float(f.iloc[-1]["semis"]), gF=float(f.iloc[-1]["semis_yoy"]), src="KCS_final",
                         relF=f.iloc[-1]["rel"])
            else:
                fy = fyoy[fyoy["month"] == m] if len(fyoy) else fyoy
                if len(fy):
                    r.update(F=np.nan, gF=float(fy.iloc[-1]["semis_yoy"]), src="KCS_final_yoy", relF=fy.iloc[-1]["rel"])
        pr = pre[pre["month"] == m] if len(pre) else pre
        if len(pr):
            r.update(wF=pr.iloc[-1]["wd_cy"], wFl=pr.iloc[-1]["wd_ly"], T=pr.iloc[-1]["total"],
                     gT=pr.iloc[-1]["total_yoy"], relT=pr.iloc[-1]["rel"])
        if m in KR_WD_FULL and not np.isfinite(r.get("wF", np.nan)):
            r.update(wF=KR_WD_FULL[m][0], wFl=KR_WD_FULL[m][1])
        rows.append(r)
    pan = pd.DataFrame(rows).set_index("month")
    # full-month levels for months that only have a YoY (older 확정치 tables): chain F_t = F_{t-12} (1 + g_t) forward
    # and F_{t-12} = F_t / (1 + g_t) backward from the months with a published level (marked src_level = chain)
    pan["src_level"] = np.where(pan["F"].notna(), "published", None)
    for _ in range(8):
        changed = False
        for m in pan.index:
            r = pan.loc[m]
            mb = str(ym(m) - 12)
            if not np.isfinite(r.get("gF", np.nan)) or mb not in pan.index:
                continue
            if np.isfinite(r["F"]) and not np.isfinite(pan.loc[mb, "F"]):
                pan.loc[mb, "F"] = r["F"] / (1 + r["gF"] / 100.0)
                pan.loc[mb, "src_level"] = "chain"
                changed = True
            elif not np.isfinite(r["F"]) and np.isfinite(pan.loc[mb, "F"]):
                pan.loc[m, "F"] = pan.loc[mb, "F"] * (1 + r["gF"] / 100.0)
                pan.loc[m, "src_level"] = "chain"
                changed = True
        if not changed:
            break
    return pan


def _wd_log(a, b) -> float:
    """log(a / b) of two working-day counts; NaN when either is missing or not positive."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return np.nan
    return float(np.log(a / b)) if (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else np.nan


def korea_forecast(pan: pd.DataFrame, m: str, cut: int, what: str = "semis", wd: bool = False) -> dict:
    """Nowcast of month m's full-month exports from its 1-`cut` day print, in log(1 + YoY):
    K1 = log(1 + g_P)                                   (same-month-last-year ratio: F_m = F_{m-12} * P_m / P_{m-12})
    K2 = log(P_m) + mean_{s = m-1..m-3} log(F_s / P_s) - log(F_{m-12})        (recent full/partial ratio)
    K  = (K1 + K2) / 2                                  (pre-declared equal weights; Bates-Granger)
    No working-day adjustment in production (pre-declared). The adjusted variant (wd=True; partial and full-month
    YoY put on a per-working-day basis, KCS working-day counts) has a mixed record on the same months before FIT_END
    (validate_all korea wd_check): much worse for semis on the 1-10 print, about equal on the 1-20 print, better for
    total exports; rows carry its point and the comparison as flags (wd_variant_point, wd_check).
    Returns the three log-YoY forecasts (NaN if unavailable) and the outcome if known."""
    pc, gc, Fc, gFc = (f"p{cut}", f"g{cut}", "F", "gF") if what == "semis" else (f"t{cut}", f"tg{cut}", "T", "gT")
    if m not in pan.index or not np.isfinite(pan.loc[m].get(pc, np.nan)):
        return {}
    r = pan.loc[m]
    k1 = float(np.log1p(r[gc] / 100.0))
    if wd:      # partial-window YoY -> per working day -> full-month working days
        k1 += _wd_log(r.get("wF", np.nan), r.get("wFl", np.nan)) - _wd_log(r.get(f"wc{cut}", np.nan),
                                                                            r.get(f"wl{cut}", np.nan))
    base = np.nan                       # F_{m-12}: implied by the target release when known, else transcribed
    if np.isfinite(r.get(Fc, np.nan)) and np.isfinite(r.get(gFc, np.nan)):
        base = r[Fc] / (1 + r[gFc] / 100.0)
    else:
        mb = str(ym(m) - 12)
        if what == "semis" and mb in MOTIE_SEMI:
            base = float(MOTIE_SEMI[mb])
        elif mb in pan.index and np.isfinite(pan.loc[mb].get(Fc, np.nan)):
            base = float(pan.loc[mb][Fc])
    rs = []
    for j in (1, 2, 3):
        sm = str(ym(m) - j)
        if sm in pan.index:
            q = pan.loc[sm]
            if np.isfinite(q.get(Fc, np.nan)) and np.isfinite(q.get(pc, np.nan)):
                rs.append(np.log(q[Fc] / q[pc]) - (_wd_log(q.get("wF", np.nan), q.get(f"wc{cut}", np.nan)) if wd else 0.0))
    adj = _wd_log(r.get("wF", np.nan), r.get(f"wc{cut}", np.nan)) if wd else 0.0
    k2 = float(np.log(r[pc]) + np.mean(rs) + adj - np.log(base)) if (len(rs) == 3 and np.isfinite(base)) else np.nan
    k = 0.5 * (k1 + k2) if np.isfinite(k2) else np.nan
    act = float(np.log1p(r[gFc] / 100.0)) if np.isfinite(r.get(gFc, np.nan)) else np.nan
    return dict(k1=k1, k2=k2, k=k, actual=act, base=base, rel=r.get(f"rel{cut}"),
                relF=r.get("relF" if what == "semis" else "relT"))


def korea_errors(pan: pd.DataFrame, cut: int, what: str = "semis", upto: pd.Timestamp | None = None,
                 wd: bool = False) -> pd.DataFrame:
    rec = []
    for m in pan.index:
        f = korea_forecast(pan, m, cut, what, wd)
        if not f or not np.isfinite(f.get("actual", np.nan)):
            continue
        rf = pd.Timestamp(f["relF"]) if f.get("relF") else pd.NaT
        if upto is not None and not (rf <= upto):
            continue
        rec.append(dict(month=m, relF=rf, e1=f["actual"] - f["k1"],
                        e2=f["actual"] - f["k2"] if np.isfinite(f["k2"]) else np.nan,
                        e=f["actual"] - f["k"] if np.isfinite(f["k"]) else np.nan))
    return pd.DataFrame(rec, columns=["month", "relF", "e1", "e2", "e"]).sort_values("month").reset_index(drop=True)


# =============================================================================================== model: TSMC

def fx_quarter_estimate(fx: pd.Series, q: pd.Period, asof: pd.Timestamp) -> float:
    """Average USD/TWD over quarter q as known at `asof`: observed days < asof, the remaining business days of the
    quarter after the last observation carried at the last observed rate."""
    if fx is None or len(fx) == 0 or not isinstance(fx.index, pd.DatetimeIndex):
        return np.nan
    days = pd.bdate_range(q.start_time, q.end_time)
    obs = fx[(fx.index >= q.start_time) & (fx.index < asof)]
    if obs.empty:
        prev = fx[fx.index < asof]
        return float(prev.iloc[-1]) if len(prev) else np.nan
    rest = days[days > obs.index.max()]
    return float((obs.sum() + len(rest) * obs.iloc[-1]) / (len(obs) + len(rest)))


def tsmc_forecast(rev: pd.Series, tqs: pd.DataFrame, fx: pd.Series, q: pd.Period, asof: pd.Timestamp) -> dict:
    """Month-3 revenue (NT$ bn) and quarter US$ revenue of quarter q given months 1-2. Procedures (logs):
    R = log(M1+M2) + mean over the 8 prior quarters of log(M3/(M1+M2));
    G = log(guide_mid * exp(beat) * FXq - M1 - M2), beat = mean log(actual/guide_mid) over the 8 prior quarters
        whose actual was published before asof; FXq = quarter-average USD/TWD known at asof;
    C = (R + G)/2. US$ forecast = (M1 + M2 + exp(C)) / FXq."""
    m1, m2, m3 = q.asfreq("M", "s"), q.asfreq("M", "s") + 1, q.asfreq("M", "s") + 2
    if m1 not in rev.index or m2 not in rev.index:
        return {}
    M1, M2 = rev[m1], rev[m2]
    ratios = []
    for j in range(1, 9):
        pq = q - j
        a, b, c = pq.asfreq("M", "s"), pq.asfreq("M", "s") + 1, pq.asfreq("M", "s") + 2
        if all(x in rev.index for x in (a, b, c)):
            ratios.append(np.log(rev[c] / (rev[a] + rev[b])))
    R = float(np.log(M1 + M2) + np.mean(ratios)) if len(ratios) >= 4 else np.nan
    g = tqs[tqs["quarter"] == str(q)]
    G, usd_mid, fxq = np.nan, np.nan, fx_quarter_estimate(fx, q, asof)
    if len(g) and np.isfinite(g.iloc[0]["guide_lo"]):
        mid = 0.5 * (g.iloc[0]["guide_lo"] + g.iloc[0]["guide_hi"])
        prior = tqs[(tqs["actual_filed"] < asof) & tqs["usd_actual"].notna() & tqs["guide_lo"].notna()]
        prior = prior[prior["quarter"] < str(q)].tail(8)
        beat = float(np.mean(np.log(prior["usd_actual"] / (0.5 * (prior["guide_lo"] + prior["guide_hi"]))))) \
            if len(prior) >= 4 else 0.0
        nt = mid * np.exp(beat) * fxq
        if np.isfinite(nt) and nt - M1 - M2 > 0:
            G = float(np.log(nt - M1 - M2))
        usd_mid = mid
    C = 0.5 * (R + G) if np.isfinite(R) and np.isfinite(G) else (R if np.isfinite(R) else G)
    usd = (M1 + M2 + np.exp(C)) / fxq if np.isfinite(C) and np.isfinite(fxq) else np.nan
    usdG = (M1 + M2 + np.exp(G)) / fxq if np.isfinite(G) and np.isfinite(fxq) else np.nan
    usdR = (M1 + M2 + np.exp(R)) / fxq if np.isfinite(R) and np.isfinite(fxq) else np.nan
    return dict(R=R, G=G, C=C, usd=usd, usdG=usdG, usdR=usdR, fxq=fxq, M1=M1, M2=M2, guide_mid=usd_mid,
                guide=(g.iloc[0]["guide_lo"], g.iloc[0]["guide_hi"]) if len(g) else (np.nan, np.nan))


def tsmc_errors(rev: pd.Series, tqs: pd.DataFrame, fx: pd.Series, upto: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rolling-origin errors (log) for every past quarter with a guide: origin = the 11th of month 3 (months 1-2
    published by the 10th)."""
    rec = []
    for r in tqs.itertuples():
        q = pd.Period(r.quarter, freq="Q")
        m3 = q.asfreq("M", "s") + 2
        if not np.isfinite(r.guide_lo) or not np.isfinite(r.usd_actual) or m3 not in rev.index:
            continue
        asof = m3.to_timestamp() + pd.Timedelta(days=10)
        f = tsmc_forecast(rev, tqs, fx, q, asof)
        if not f or not np.isfinite(f.get("C", np.nan)):
            continue
        rel = pd.Timestamp(r.actual_filed)
        if upto is not None and not (rel <= upto):
            continue
        a3 = np.log(rev[m3])
        rec.append(dict(quarter=r.quarter, rel=rel, eR=a3 - f["R"], eG=a3 - f["G"] if np.isfinite(f["G"]) else np.nan,
                        eC=a3 - f["C"], eU=np.log(r.usd_actual) - np.log(f["usd"]),
                        eUG=np.log(r.usd_actual) - np.log(f["usdG"]) if np.isfinite(f["usdG"]) else np.nan,
                        eUR=np.log(r.usd_actual) - np.log(f["usdR"]) if np.isfinite(f["usdR"]) else np.nan,
                        above_top=float(r.usd_actual > r.guide_hi), below_bot=float(r.usd_actual < r.guide_lo)))
    return pd.DataFrame(rec)


TSMC_RULE = "G"     # guidance-anchored; chosen over R and the equal-weight C on the 2017Q3-2026Q3 rolling evaluation


# =============================================================================================== model: ODMs

def odm_forecast(x: pd.Series, t: pd.Period) -> dict:
    """Month-t sales (NT$ bn) from data through t-1. S1 = log x_{t-1} + median over the 5 prior years of the
    same-calendar month-on-month log change; S2 = log x_{t-12} + mean of the last 3 months' log YoY; C = (S1+S2)/2."""
    x = x[x > 0]
    if (t - 1) not in x.index or (t - 12) not in x.index:
        return {}
    mom = [np.log(x[t - 12 * y] / x[t - 1 - 12 * y]) for y in range(1, 6)
           if (t - 12 * y) in x.index and (t - 1 - 12 * y) in x.index]
    yoy = [np.log(x[t - j] / x[t - j - 12]) for j in (1, 2, 3) if (t - j) in x.index and (t - j - 12) in x.index]
    if len(mom) < 3 or len(yoy) < 3:
        return {}
    S1 = float(np.log(x[t - 1]) + np.median(mom))
    S2 = float(np.log(x[t - 12]) + np.mean(yoy))
    return dict(S1=S1, S2=S2, C=0.5 * (S1 + S2), base=x[t - 12], prev=x[t - 1])


def odm_errors(x: pd.Series, upto: pd.Timestamp | None = None) -> pd.DataFrame:
    rec = []
    for t in x.index:
        f = odm_forecast(x[x.index < t], t)
        if not f:
            continue
        rel = (t + 1).to_timestamp() + pd.Timedelta(days=9)
        if upto is not None and rel > upto:
            continue
        a = np.log(x[t])
        rec.append(dict(month=str(t), rel=rel, e1=a - f["S1"], e2=a - f["S2"], e=a - f["C"]))
    return pd.DataFrame(rec)


# =============================================================================================== model: capex

def capex_forecast(c: pd.DataFrame, t_end: pd.Timestamp) -> dict:
    """Run-rate procedure: log capex_t = log capex_{t-1} + mean of the last 4 quarterly log growth rates."""
    h = c[c["end"] < t_end - pd.Timedelta(days=45)].sort_values("end")
    if len(h) < 5:
        return {}
    lv = np.log(h["val"].values)
    g = np.diff(lv)[-4:]
    return dict(point=float(np.exp(lv[-1] + g.mean())), last=float(h["val"].iloc[-1]), g=float(g.mean()),
                last_end=h["end"].iloc[-1])


def capex_errors(series: dict, upto: pd.Timestamp | None = None, since: str = "2016-01-01") -> pd.DataFrame:
    rec = []
    for tkr, c in series.items():
        for r in c.itertuples():
            if r.end < pd.Timestamp(since):
                continue
            f = capex_forecast(c[c["filed"] < r.filed], r.end)
            if not f or r.val <= 0:
                continue
            if upto is not None and r.filed > upto:
                continue
            rec.append(dict(tkr=tkr, end=r.end, filed=r.filed, e=float(np.log(r.val) - np.log(f["point"]))))
    return pd.DataFrame(rec).sort_values("filed").reset_index(drop=True) if rec else pd.DataFrame(
        columns=["tkr", "end", "filed", "e"])


def capex_guide_errors(upto: pd.Timestamp | None = None) -> pd.DataFrame:
    """Out-of-sample errors of the guide-anchored procedure on past years (CAPEX_GUIDE_HIST, in outcome order):
    implied Q4 = guide mid - nine-month actual (both on the guide's basis); e = log(actual Q4 / implied Q4)."""
    rec = []
    for tkr, yr, lo, hi, nine, q4, pub, src in CAPEX_GUIDE_HIST:
        if upto is not None and pd.Timestamp(pub) > upto:
            continue
        imp = 0.5 * (lo + hi) - nine
        rec.append(dict(tkr=tkr, year=yr, guide_mid=0.5 * (lo + hi), nine=nine, implied_q4=imp, actual_q4=q4,
                        pub=pub, e=float(np.log(q4 / imp)), src=src))
    return pd.DataFrame(rec).sort_values("pub").reset_index(drop=True)


def _guide_own(ge: pd.DataFrame, tkr: str):
    """(location, scale, df, n_own, s_within) of the company-specific guide-error rule, or None when the company has
    fewer than two past guide errors: location = mean of the company's own errors; spread = within-company residuals
    pooled over all companies (df = n - number of companies), scale = s_within * sqrt(1 + 1/n_own)."""
    e = ge.dropna(subset=["e"])
    own = e[e["tkr"] == tkr]["e"].to_numpy(float)
    df = len(e) - e["tkr"].nunique()
    if len(own) < 2 or df < 2:
        return None
    res = e["e"] - e.groupby("tkr")["e"].transform("mean")
    sw = float(np.sqrt(np.sum(np.square(res)) / df))
    return float(own.mean()), sw * np.sqrt(1 + 1 / len(own)), int(df), int(len(own)), sw


def capex_guide_draws(ge: pd.DataFrame, tkr: str, n: int = N_SIM, rng=None) -> tuple[np.ndarray, dict]:
    """Guide-error draws for one company: company-specific location (_guide_own) when it has at least two past guide
    errors (AMZN +0.108/+0.090 vs META mean +0.004: t ~ 2.7 on 6 df), else the pooled errors (err_draws/tq rule)."""
    rng = rng or np.random.default_rng(SEED)
    o = _guide_own(ge, tkr)
    if o is not None:
        loc, sc, df, n_own, sw = o
        return loc + rng.standard_t(df, n) * sc, dict(method="own_location", loc=loc, scale=sc, df=df, n_own=n_own,
                                                      s_within=sw)
    e = ge["e"].dropna().tolist()
    return err_draws(e, n, rng), dict(method="pooled", loc=float(np.mean(e)) if e else np.nan, n=len(e),
                                      n_own=int((ge["tkr"] == tkr).sum()))


def capex_guide_coverage(ge: pd.DataFrame, min_hist: int = 4, own: bool = True) -> dict:
    """Rolling-origin coverage of the guide-error rule (errors in publication order): the interval for error i is
    built from errors 0..i-1 with the company-specific rule (own=True) or the pooled rule (own=False)."""
    out = {"n_errors": int(len(ge)), "n_checked": max(0, int(len(ge)) - min_hist), "n_own_rule_used": 0,
           "own_rule_used_by_tkr": {}}
    for lv in (0.5, 0.9):
        qs = ((1 - lv) / 2, 1 - (1 - lv) / 2)
        hits = []
        for i in range(min_hist, len(ge)):
            h, r = ge.iloc[:i], ge.iloc[i]
            o = _guide_own(h, r["tkr"]) if own else None
            if o is not None:
                lo, hi = o[0] + stats.t.ppf(qs, o[2]) * o[1]
                if lv == 0.5:
                    out["n_own_rule_used"] += 1
                    out["own_rule_used_by_tkr"][r["tkr"]] = out["own_rule_used_by_tkr"].get(r["tkr"], 0) + 1
            else:
                lo, hi = tq(h["e"].tolist(), qs)
            hits.append(bool(lo <= r["e"] <= hi))
        out[f"cov{int(lv * 100)}"] = float(np.mean(hits)) if hits else None
    out["n_own_rule_used"] = int(out["n_own_rule_used"])
    return out


def sd_eval(series: pd.Series, fit_end: pd.Timestamp, min_pts: int = 5, gaps=(5, 60), mult: float | None = None) -> dict:
    """Rolling-origin check of the Silicon Data random-walk rule on the irregular SD series (secondary points + daily
    table): every origin i (>= min_pts points) and every later point j with gap in [5, 60] days, both <= fit_end.
    Variance by sd_var() and drift by drift_rule(mult) on data <= origin (the production estimators). Records the
    standardized error z = (actual - median) / predictive sd (log scale), the PIT and the CRPS (log scale); `pairs`
    counts origin/target pairs (they overlap, so the effective n is smaller) and `origins` the distinct origins."""
    s = series[series.index <= fit_end].sort_index()
    zs, pits, gl, cr, orgs = [], [], [], [], set()
    for i in range(min_pts, len(s)):
        org = s.index[i - 1]
        fit = s[s.index <= org]
        lv = np.log(fit.values)
        mu, mu_sd = drift_rule(fit.index.to_series(), lv, org, mult=mult)
        var, dfree, n_int = sd_var(fit.index, lv)
        if not n_int or not np.isfinite(var):
            continue
        for j in range(i, len(s)):
            gap = (s.index[j] - org).days
            if not gaps[0] <= gap <= gaps[1]:
                continue
            rng = np.random.default_rng(i * 97 + j)
            vd = var * dfree / rng.chisquare(dfree, 4000)
            dr = lv[-1] + gap * (mu + mu_sd * rng.standard_normal(4000)) + np.sqrt(vd * gap) * rng.standard_normal(4000)
            a = np.log(s.iloc[j])
            zs.append(float((a - np.median(dr)) / dr.std()))
            pits.append(float(np.mean(dr < a)))
            cr.append(_crps(dr, a))
            gl.append(gap)
            orgs.add(org)
    p = np.asarray(pits)
    return dict(n=int(len(p)), origins=len(orgs), z=zs, gaps=gl,
                cov50=float(np.mean((p >= .25) & (p <= .75))) if len(p) else None,
                cov90=float(np.mean((p >= .05) & (p <= .95))) if len(p) else None,
                scale=float(np.sqrt(np.mean(np.square(zs)))) if zs else None,
                crps=float(np.mean(cr)) if cr else None)


def ornn_q_floor(params: dict) -> float:
    """Level-variance floor: the cross-GPU median of the MLE q (shrinks a boundary q = 0 estimate)."""
    qs = [v["q"] for v in params.values()]
    return float(np.median(qs)) if qs else 0.0


ORNN_EVAL_HORIZONS = (7, 14, 21, 28)   # days after the origin checked by ornn_eval (the validated range)


def ornn_beyond_flag(month: pd.Period, last_obs) -> list:
    """A10 (SB-2): ['beyond_validated_horizon:days=<d>'] when the month's last day is more than max(ORNN_EVAL_HORIZONS)
    days after the last reading (ornn_eval checked 7-28-day targets only); [] otherwise. Presentation: scorex
    excludes only no_score rows, so scoring is unchanged."""
    far = int((month.end_time.normalize() - pd.Timestamp(last_obs).normalize()).days)
    return [f"beyond_validated_horizon:days={far}"] if far > max(ORNN_EVAL_HORIZONS) else []


def ornn_drift_sens_params(o: pd.DataFrame, params: dict, fe: pd.Timestamp, last_day: pd.Timestamp) -> dict:
    """A10 (PS-6) drift sensitivities for the Ornn rows: the production drift is 0.5 x the trailing 60-day slope
    ending at FIT_END (fe), frozen, while ornn_eval -- which chose the multiplier and the widening -- re-estimated the
    slope at every origin. Returns {"zero": (params, q_floor), "last_reading_slope": (params, q_floor)}: no drift
    (ornn_fit with mult 0: (q, w, phi) re-fitted through fe given mu = 0, with its own cross-GPU q floor), and the
    production (q, w, phi) with the slope ending at the last reading <= last_day (production q floor)."""
    params0 = {g: ornn_fit(o[o["gpu"] == g], fe, mult=0.0) for g in params}
    params_last = {}
    for g, pr in params.items():
        dl = o[o["gpu"] == g].copy()
        dl["date"] = pd.to_datetime(dl["date"])
        dl = dl[dl["date"] <= last_day].sort_values("date")
        mu_l, sd_l = drift_rule(dl["date"], np.log(dl["value"]), dl["date"].max())
        params_last[g] = dict(pr, mu=mu_l, mu_sd=sd_l)
    return {"zero": (params0, ornn_q_floor(params0)), "last_reading_slope": (params_last, ornn_q_floor(params))}


def ornn_d0_paths(dg: pd.DataFrame, fe: pd.Timestamp, last_day: pd.Timestamp, params_g: dict, q_floor: float,
                  k: float, seed: int) -> np.ndarray | None:
    """A11 (T1b RULE.md section 8) variant D0 of the prospective Ornn drift rule: zero drift with everything else as in
    production (the production (q, w, phi) fit and cross-GPU q floor, the same seed, end day and widening k). A10's
    drift_sens 'zero' variant re-fits (q, w, phi) given mu = 0, so it is not used for D0; DL is A10's
    'last_reading_slope' variant, which matches the rule. Own random generator: production draws are unchanged."""
    try:
        _, p0, _ = ornn_sim(dg, fe, last_day, pd.Timestamp("2027-01-31"), N_SIM, np.random.default_rng(seed),
                            q_floor=q_floor, params=dict(params_g, mu=0.0, mu_sd=0.0))
        return _scale_paths(p0, k)
    except Exception:
        return None


def ornn_drift_q(df_draws, dl_draws, d0_draws) -> list:
    """['drift_q=DF:q05/q25/q50/q75/q95;DL:...;D0:...'] from monthly-average draws (DF = production); [] when a variant
    is missing (the prospective rule scores only rows that carry all three)."""
    if dl_draws is None or d0_draws is None:
        return []
    try:
        from .ornn_drift_prospective import drift_q_flag
        return [drift_q_flag({"DF": df_draws, "DL": dl_draws, "D0": d0_draws})]
    except Exception:
        return []


def ornn_eval(o: pd.DataFrame, fit_end: pd.Timestamp, horizons=ORNN_EVAL_HORIZONS, step: int = 4,
              min_fit: int = 30, n: int = 2000, use_floor: bool = True, mult: float | None = None) -> dict:
    """Rolling-origin check of the Ornn level + AR(1) model (parameters and the cross-GPU q floor re-estimated at
    each origin; drift multiplier `mult`, default DRIFT_MULT) for targets <= fit_end, pooled over H100/H200/B200/B300:
    coverage of central 50/90% intervals, standardized errors z = (actual - median) / sd and CRPS on log values."""
    o = o.copy()
    o["date"] = pd.to_datetime(o["date"])
    ser = {g: o[o["gpu"] == g].set_index("date")["value"].sort_index() for g in ORNN_NAMES}
    ser = {g: x[x.index <= fit_end] for g, x in ser.items() if len(x)}
    dates = sorted(set.intersection(*[set(x.index) for x in ser.values()]))
    recs, drs = [], []
    for i in range(min_fit, len(dates), step):
        org = dates[i - 1]
        hs = [h for h in horizons if org + pd.Timedelta(days=h) in dates]
        if not hs:
            continue
        fits = {g: x[x.index <= org] for g, x in ser.items()}
        params = {g: ornn_fit(pd.DataFrame({"date": f.index, "value": f.values}), org, mult=mult)
                  for g, f in fits.items()}
        qf = ornn_q_floor(params) if use_floor else 0.0
        for g, f in fits.items():
            df_g = pd.DataFrame({"date": f.index, "value": f.values})
            _, paths, _ = ornn_sim(df_g, org, org, org + pd.Timedelta(days=max(hs)), n=n,
                                   rng=np.random.default_rng(i * 13 + len(g)), q_floor=qf, params=params[g])
            for h in hs:
                dr = np.log(paths[:, h - 1])
                a = np.log(ser[g][org + pd.Timedelta(days=h)])
                recs.append(dict(gpu=g, origin=str(org.date()), h=h, z=float((a - np.median(dr)) / dr.std()),
                                 pit=float(np.mean(dr < a)), crps=_crps(dr, a)))
                drs.append((dr, a))
    df = pd.DataFrame(recs)
    if df.empty:
        return {"n": 0}
    out = {"n": int(len(df)), "scale": float(np.sqrt(np.mean(df["z"] ** 2))), "crps": float(df["crps"].mean()),
           "q_floor_rule": use_floor, "drift_mult": DRIFT_MULT if mult is None else mult}
    p = df["pit"].values
    out["cov50"] = float(np.mean((p >= .25) & (p <= .75)))
    out["cov90"] = float(np.mean((p >= .05) & (p <= .95)))
    out["by_h"] = {str(h): dict(n=int(len(g)), cov50=float(np.mean((g.pit >= .25) & (g.pit <= .75))),
                                cov90=float(np.mean((g.pit >= .05) & (g.pit <= .95))),
                                scale=float(np.sqrt(np.mean(g.z ** 2))), crps=float(g.crps.mean()))
                   for h, g in df.groupby("h")}
    # coverage after widening by the production factor k = clip(scale, 0.7, 2) around each draw set's median
    # (_scale_paths): PIT_k = P(med + k (dr - med) < a)
    k = float(np.clip(out["scale"], 0.7, 2.0))
    df["pit_w"] = [float(np.mean(dr < np.median(dr) + (a - np.median(dr)) / k)) for dr, a in drs]
    out["widen_k"] = k
    out["cov50_widened"] = float(np.mean((df.pit_w >= .25) & (df.pit_w <= .75)))
    out["cov90_widened"] = float(np.mean((df.pit_w >= .05) & (df.pit_w <= .95)))
    out["by_gpu"] = {g: dict(n=int(len(x)), cov90=float(np.mean((x.pit >= .05) & (x.pit <= .95))),
                             cov90_widened=float(np.mean((x.pit_w >= .05) & (x.pit_w <= .95))),
                             crps=float(x.crps.mean())) for g, x in df.groupby("gpu")}
    return out


def _scale_paths(paths: np.ndarray, k: float) -> np.ndarray:
    """Widen/narrow simulated paths around their per-day median in log space by the OOS calibration factor k."""
    if paths.size == 0 or not np.isfinite(k) or abs(k - 1) < 1e-9:
        return paths
    lp = np.log(paths)
    med = np.median(lp, axis=0, keepdims=True)
    return np.exp(med + k * (lp - med))


# =============================================================================================== builders (one per section)

def _fit_end(origin: pd.Timestamp) -> pd.Timestamp:
    """Estimation cut-off for a run: FIT_END, or the origin itself for a back-dated run (point in time)."""
    return min(FIT_END, origin)


def _exit(key: str) -> str:
    return ExitDay(key)


TF_ROW = {"DRAM": "Conventional DRAM", "NAND": "Total NAND Flash"}
TF_TABLE_BY = pd.Timestamp(RELEASE["tf_table"][0])   # C2 grades on the latest 1Q27 print published by this date
TF_KILL_AT = pd.Timestamp(RELEASE["tf_kill"][0])      # framework memory kill test, 2026-12-30 21:30Z (task disabled)
# card C2 is DRAM only (graded on the regular table); the kill rows follow the framework's memory kill test
TF_TAG = {("DRAM", "first"): "c2", ("DRAM", "table"): "c2", ("DRAM", "kill"): "dram_kill", ("DRAM", "real"): "dram",
          ("NAND", "first"): "nand_kill", ("NAND", "table"): "nand", ("NAND", "kill"): "nand_kill", ("NAND", "real"): "nand"}


def build_memory(R: Rows, origin: pd.Timestamp, diag: dict) -> None:
    """TrendForce 1Q27 contract-price prints (card C2 and the NAND kill threshold) and December contract fixings.
    The first 1Q27 prints (DRAM 11-27, NAND 11-19) were early special releases, 35-43 days before the quarter; they
    are written as observed records (no_score). The events forecast are (a) the 1Q27 range in the latest print on or
    before 2027-01-15, i.e. the regular quarterly table (expected 12-29..01-06), which grades C2; (b) the range in force
    at the kill-test time 2026-12-30 21:30Z; (c) TrendForce's after-the-fact estimate (~April)."""
    sec, mp = "supply_mem", MAPS["mem"]
    t = tf_table()
    t = t[t["pub"] <= origin]                                   # point in time
    hist = tf_history(t)
    rng = np.random.default_rng(SEED + 1)
    fe = _fit_end(origin)
    fit_next = hist[hist["next_known"] <= fe]
    fit_real = hist[hist["real_pub"] <= fe]
    ev_next, ev_real = tf_eval(hist, "next", origin), tf_eval(hist, "real", origin)
    rule = ("midpoint (lo+hi)/2 of the range TrendForce prints for the row; <= 0 is read as flat or down. TrendForce "
            "ranges are 5pp wide, so the low end is <= 0 when the midpoint is <= +2.5 (alternative reading, p_lo_le_0)")
    for prod in ("DRAM", "NAND"):
        g = t[(t["product"] == prod) & (t["quarter"] == "1Q27")].sort_values("pub")
        if g.empty:
            continue
        f = g.iloc[0]
        row = TF_ROW[prod]
        qs = tf_qstart("1Q27")
        lead = (qs - f["pub"]).days
        pub = str(f["pub"].date())
        # (0) observed record of the first print: not a forecast, never scored
        rec_fl = ["observed_provisional", NO_SCORE, f"published_{pub}", TF_TAG[(prod, "first")], f"row={row}",
                  f"days_before_quarter={lead}"]
        rec = (f"OBSERVED (provisional, not a forecast): TrendForce {pub} 1Q27F '{row}' contract price "
               f"{f['lo']:+.0f}~{f['hi']:+.0f}% QoQ, midpoint {f['mid']:+.1f}% ({f['url']}); an early release "
               f"{lead} days before the quarter, re-printed in the regular quarterly table (see tf_{prod.lower()}_1q27_table)")
        if prod == "DRAM":
            rec += "; C2 (midpoint <= 0 or >= +10) does not fire on this print (neutral zone)"
        else:
            rec += "; the NAND flat-or-down threshold (midpoint <= 0) is met on this print"
        R.add(sec, f"tf_{prod.lower()}_1q27_first", "observed_midpoint_pct", f["mid"], "pct", "observed", pub,
              flags=rec_fl, maps_to=mp, note=rec)
        for ev, val in (("observed_mid_le_0", float(f["mid"] <= 0)), ("observed_mid_ge_10", float(f["mid"] >= 10))):
            R.add(sec, f"tf_{prod.lower()}_1q27_first", ev, val, "indicator", "observed", pub, flags=rec_fl,
                  maps_to=mp, note=rec)
        # (a) the regular table, and (b) the range in force at the kill-test time
        latest = g.iloc[-1]
        regular_out = (latest["pub"] - qs).days >= -10           # a regular-table print for 1Q27 is already public
        same, pool = fit_next[fit_next["product"] == prod]["next_delta"].tolist(), fit_next["next_delta"].tolist()
        seed = SEED + 11 + (prod == "NAND")
        d = {m: tf_mixture_draws(same, pool, N_SIM, np.random.default_rng(seed), p0=m)
             for m in ("jeffreys", "forced", "hist")}
        base = float(latest["mid"])
        regs = tf_regular_firsts(t, prod, upto=fe)
        k_pub = int((regs["offset_days"] <= (TF_KILL_AT - qs).days).sum())
        n_pub = int(len(regs))
        p_pub = np.random.default_rng(seed + 100).beta(k_pub + 0.5, n_pub - k_pub + 0.5, N_SIM)
        out_by_kill = np.random.default_rng(seed + 200).random(N_SIM) < p_pub
        events = [("p_mid_le_0", lambda x: x <= 0, "midpoint <= 0.0"), ("p_mid_ge_10", lambda x: x >= 10, "midpoint >= 10.0"),
                  ("p_lo_le_0", lambda x: x <= 2.5, "low end of the range <= 0 (midpoint <= +2.5)")]
        for tgt, ex in (("table", TF_TABLE_BY), ("kill", TF_KILL_AT)):
            if ex < origin:
                continue
            key = f"tf_{prod.lower()}_1q27_{tgt}"
            if regular_out:
                draws = {m: np.full(N_SIM, base) for m in d}
            elif tgt == "table":
                draws = {m: base + d[m] for m in d}
            else:
                draws = {m: base + d[m] * out_by_kill for m in d}
            tag = TF_TAG[(prod, tgt)]
            fl = [tag, f"row={row}", "reference_class_mismatch", "p0=jeffreys_empty_class", "sign_symmetrised",
                  f"n_hist={len(fit_next)}", f"n_nonzero_pool={int((fit_next['next_delta'] != 0).sum())}"]
            if tgt == "kill":
                fl += ["kill_task_disabled", f"p_table_by_kill=beta({k_pub}+.5,{n_pub - k_pub}+.5)"]
                note = (f"midpoint of the 1Q27 '{row}' contract-price range in the latest TrendForce press release "
                        f"published before 2026-12-30 21:30Z (the framework's memory kill-test time); {rule}")
            else:
                note = (f"midpoint of the 1Q27 '{row}' contract-price range in the latest TrendForce press release "
                        f"published on or before 2027-01-15 (the regular quarterly table, expected 2026-12-29..2027-01-06; "
                        f"if none, the {latest['pub'].date()} range {latest['lo']:+.0f}~{latest['hi']:+.0f}% stands); {rule}")
            if regular_out:
                # the regular table is out, but the event is the latest print by the exit (a later print can still
                # replace it): not decided before the exit, so the 0/1 point mass is clipped like any forecast
                fl = [tag, f"row={row}", f"regular_table_published_{latest['pub'].date()}",
                      f"revisable_until_{ex.date()}"]
            eng = "edge-supply-tf-table" if tgt == "table" else "edge-supply-tf-kill"
            exd = _exit("tf_table" if tgt == "table" else "tf_kill")
            R.dist(sec, key, draws["jeffreys"], "pct", eng, exd, flags=fl, maps_to=mp, note=note)
            for evn, fn, txt in events:
                sens = "p0_sens=" + "/".join(f"{m}:{p_of(draws[m], fn):.3f}" for m in ("forced", "hist"))
                R.add(sec, key, evn, p_of(draws["jeffreys"], fn), "prob", eng, exd, flags=fl + [sens],
                      maps_to=mp, note=note + f"; event: {txt}")
        # (c) TrendForce's after-the-fact 1Q27 estimate (2Q27 table, ~early April)
        dr = float(f["mid"]) + tf_mixture_draws(fit_real[fit_real["product"] == prod]["real_delta"].tolist(),
                                                fit_real["real_delta"].tolist(), N_SIM, rng)
        key = f"tf_{prod.lower()}_1q27_real"
        fl = [TF_TAG[(prod, "real")], f"row={row}", f"n_hist={len(fit_real)}",
              f"n_nonzero={int((fit_real['real_delta'] != 0).sum())}",
              "sign_symmetrised", "early_first_print"] + undercov(ev_real.get("cov90"))
        span = (f"{int(regs['offset_days'].min()):+d}..{int(regs['offset_days'].max()):+d} days around the quarter "
                f"start (n={len(regs)})") if len(regs) else "n/a"
        note = (f"midpoint of TrendForce's after-the-fact 1Q27 '{row}' QoQ in its first release after 2027-03-15 "
                f"(2Q27 table, est. early Apr); misses measured from the first print ({pub}, {lead} days before the "
                f"quarter; past {prod} first prints in the regular table came {span}); {rule}")
        R.dist(sec, key, dr, "pct", "edge-supply-tf-miss-mixture", _exit("tf_real"), flags=fl, maps_to=mp, note=note)
        for evn, fn, txt in events:
            R.add(sec, key, evn, p_of(dr, fn), "prob", "edge-supply-tf-miss-mixture", _exit("tf_real"), flags=fl,
                  maps_to=mp, note=note + f"; event: {txt}")
    diag["tf_eval_next"] = {k: v for k, v in ev_next.items() if k != "records"}
    diag["tf_eval_real"] = {k: v for k, v in ev_real.items() if k != "records"}
    diag["tf_note"] = ("the 'table' and 'kill' events have no past analog (no regular table ever re-printed a range first "
                       "published >= 30 days before the quarter): p0 ~ Beta(1/2, 1/2); tf_eval_next validates the "
                       "historical next-print rule only")
    # month-end contract fixings (December); months whose fixing (last business day) is after the origin are unknown
    allser = {"DDR4_8Gb": FIX_DDR4_8GB, "MLC_128Gb": FIX_MLC_128GB, "DDR5_16Gb": FIX_DDR5_16GB}
    phi, errs, errs_all = fixings_fit(allser, fe)
    diag["fixings"] = dict(phi=phi, n_err_fit=len(errs), cov=rolling_coverage(errs_all, 6))
    tgt = ym("2026-12")
    for name, ser in allser.items():
        s = pd.Series({ym(k): v for k, v in ser.items()}).sort_index()
        s = s[[pd.offsets.BMonthEnd().rollforward(m.to_timestamp(how="end").normalize()) <= origin for m in s.index]]
        if tgt in s.index or (tgt - 1) not in s.index or (tgt - 2) not in s.index:
            continue
        x = np.log(s[tgt - 1] / s[tgt - 2])
        pt = np.log(s[tgt - 1]) + phi * x
        d = np.exp(pt + err_draws(errs, N_SIM, rng))
        key = f"fix_{name.lower()}_2026-12"
        fl = ["thin_history", f"n_err={len(errs)}", "secondary_source", "resolution_source_unnamed", NO_SCORE]
        note = (f"DRAMeXchange Dec-2026 month-end avg fixed transaction price (US$), via Korean press; Nov "
                f"{s[tgt - 1]:.2f}; no single named public publisher of the figure (DRAMeXchange's table is not "
                f"public), so not scored")
        R.dist(sec, key, d, "level", "edge-supply-fix-ar1", _exit("fix_dec"), point=float(np.exp(pt)), flags=fl,
               maps_to=mp, note=note)
        R.add(sec, key, "p_mom_decline", p_of(d, lambda v: np.round(v, 2) < s[tgt - 1]), "prob", "edge-supply-fix-ar1",
              _exit("fix_dec"), flags=fl, maps_to=mp, note=note + f"; event: Dec fixing < Nov {s[tgt - 1]:.2f}")


def build_gpu(R: Rows, origin: pd.Timestamp, refresh: str, diag: dict, val: dict) -> None:
    sec, mp = "supply_gpu", MAPS["gpu"]
    o = ornn_daily(refresh)
    sd = sd_daily(refresh)
    pm = poly_events(refresh)
    diag["ornn_last"] = o.groupby("gpu")["date"].max().to_dict() if len(o) else {}
    diag["sd_last"] = sd.groupby("gpu")["date"].max().to_dict() if len(sd) else {}
    k_ornn = (val.get("gpu", {}).get("ornn_eval", {}) or {}).get("scale") or 1.0
    # Silicon Data: per-GPU OOS z-RMS at the production settings, used only to WIDEN (k = clip(max(1, z-RMS), 1, 2)).
    # H100/B200 are over-covered before FIT_END (z-RMS < 1: readings jitter around a smoother path, so multi-week
    # changes are smaller than a random walk with the same per-day variance implies); narrowing on a few weeks of
    # data would be overfitting, so their k stays 1 (SUPPLY.md, GPU).
    by_gpu = (val.get("gpu", {}).get("sd_eval", {}) or {}).get("by_gpu", {}) or {}
    k_sd = {g: float(np.clip(max(1.0, (by_gpu.get(g, {}) or {}).get("scale") or 1.0), 1.0, 2.0)) for g in SD_GPUS}
    k_ornn = float(np.clip(k_ornn, 0.7, 2.0))
    diag["gpu_scale"] = dict(ornn=k_ornn, sd=k_sd, from_validation=bool(val.get("gpu")))
    # ---- C10: Silicon Data neo-cloud indices (card C10); drift multiplier SD_DRIFT_MULT, rho from Silicon Data itself
    fe = _fit_end(origin)
    rho, n_rho = sd_daily_rho(sd, fe)
    rho_src = f"sd_daily_n{n_rho}"
    if not np.isfinite(rho):
        rho, rho_src = 0.0, "none"
    diag["c10_rho"] = dict(rho=rho, n=n_rho, src=rho_src)
    sims = c10_sim(sd, origin, SD_DRIFT_MULT, rho, k_sd)
    ev = c10_events(sims, origin)
    sens_m = {mu: (ev if mu == SD_DRIFT_MULT else c10_events(c10_sim(sd, origin, mu, rho, k_sd), origin))
              for mu in DRIFT_GRID}
    sens_r = {r: c10_events(c10_sim(sd, origin, SD_DRIFT_MULT, r, k_sd), origin) for r in C10_RHO_SENS}
    # scale sensitivity: k = the OOS z-RMS itself (narrowing allowed), clipped to [0.3, 2]
    k_raw = {g: float(np.clip((by_gpu.get(g, {}) or {}).get("scale") or 1.0, 0.3, 2.0)) for g in SD_GPUS}
    sens_k = c10_events(c10_sim(sd, origin, SD_DRIFT_MULT, rho, k_raw), origin)
    diag["c10_sensitivity"] = {"drift_mult": {f"{k:g}": v for k, v in sens_m.items()},
                               "rho": {f"{k:g}": v for k, v in sens_r.items()},
                               "scale_oos_zrms": {"k": k_raw, "events": sens_k}}

    def ksens(k):
        return f"scale_sens=zrms_k:{sens_k.get(k, np.nan):.3f}"

    def dsens(k):
        return "drift_sens=" + "/".join(f"{mu:g}:{sens_m[mu].get(k, np.nan):.3f}" for mu in DRIFT_GRID)

    def rsens(k):
        return "rho_sens=" + "/".join(f"{r:g}:{sens_r[r].get(k, np.nan):.3f}" for r in C10_RHO_SENS)

    eng = "edge-supply-sd-rw"
    for g, (dates, paths, sv, m) in sims.items():
        tk = "SDB200RT" if g == "b200" else "SDH100RT"
        key, thr = f"sd_{g}_20270115", C10_THR[g]
        prior_hits = m["series"][(m["series"].index >= pd.Timestamp("2026-11-01")) & (m["series"] >= thr)]
        fl = ["c10", f"df={m['df']}", f"oos_scale={k_sd[g]:.2f}", f"drift_mult={SD_DRIFT_MULT:g}", "drift_sensitive"]
        note = (f"Silicon Data {tk} neo-cloud daily reading dated 2027-01-15 (silicondata.com/products/silicon-index/"
                f"{g}); last {sv:.2f} on {str(m['last_date'].date())}")
        R.dist(sec, key, paths[:, -1], "usd_hr", eng, _exit("sd_0115"), flags=fl, maps_to=mp, note=note)
        R.add(sec, key, f"p_ge_{thr:.2f}_on_20270115", ev[f"{g}_on"], "prob", eng, _exit("sd_0115"),
              flags=fl + [dsens(f"{g}_on"), ksens(f"{g}_on")], maps_to=mp,
              note=f"event: {tk} reading dated 2027-01-15 >= {thr:.2f}")
        R.add(sec, key, f"p_any_ge_{thr:.2f}_{origin.strftime('%Y%m%d')}_20270115", ev[f"{g}_any"], "prob", eng,
              _exit("sd_0115"),
              flags=fl + [dsens(f"{g}_any"), ksens(f"{g}_any")] + ([f"already_ge_thr_since_{str(prior_hits.index.min().date())}"]
                                                if len(prior_hits) else []),
              maps_to=mp, note=f"event: any {tk} daily reading dated {origin.date()}..2027-01-15 >= {thr:.2f}")
    if ev:
        fl = ["c10", f"rho={rho:.2f}({rho_src})", f"oos_scale=b200:{k_sd['b200']:.2f}/h100:{k_sd['h100']:.2f}",
              f"drift_mult={SD_DRIFT_MULT:g}", "drift_sensitive"]
        win = f"dated {C10_START.date()}..{C10_END.date()}"
        R.add(sec, "c10_joint", "p_both_same_day_by_20270115", ev["same_day"], "prob", eng, _exit("sd_0115"),
              decided=ev["same_day_decided"], flags=fl + ["card_reading", dsens("same_day"), rsens("same_day"),
                                                          ksens("same_day")],
              maps_to=mp, note=f"event: on some day {win}, the SDB200RT reading >= 7.50 and the SDH100RT reading "
                               f">= 3.25 on the same day (the C10 trigger; this is the reading that grades the card)")
        R.add(sec, "c10_joint", "p_both_ge_on_20270115", ev["both_on"], "prob", eng, _exit("sd_0115"),
              flags=fl + ["alt_reading", dsens("both_on"), rsens("both_on"), ksens("both_on")], maps_to=mp,
              note="event: SDB200RT >= 7.50 and SDH100RT >= 3.25, both readings dated 2027-01-15 (alternative reading)")
        R.add(sec, "c10_joint", "p_each_ge_by_20270115", ev["each"], "prob", eng, _exit("sd_0115"),
              decided=ev["each_decided"], flags=fl + ["alt_reading", dsens("each"), rsens("each"), ksens("each")],
              maps_to=mp,
              note=f"event: some SDB200RT reading >= 7.50 and some SDH100RT reading >= 3.25, not necessarily on the "
                   f"same day, {win} (alternative reading)")
    # ---- Ornn OCPI monthly averages vs Polymarket ladders
    params = {g: ornn_fit(o[o["gpu"] == g], fe) for g in ORNN_NAMES if not o[o["gpu"] == g].empty}
    # per-GPU out-of-sample 90% coverage after the pooled widening (validation; the widening factor itself was
    # estimated on the same pre-FIT_END checks, so this is in-sample for the factor)
    cov_w = {g: (r or {}).get("cov90_widened")
             for g, r in ((val.get("gpu", {}).get("ornn_eval", {}) or {}).get("by_gpu", {}) or {}).items()}
    qf = ornn_q_floor(params)
    diag["ornn_q_floor"] = qf
    # A10 (PS-6) presentation: each Ornn row says where its drift ends (drift_end) and each ladder row gives its
    # probability with no drift and with the slope ending at the last reading (drift_sens), from two extra
    # simulations with the same seed; the production paths are unchanged
    last_day = origin - pd.Timedelta(days=1)
    sens = ornn_drift_sens_params(o, params, fe, last_day)
    for g in ORNN_NAMES:
        dg = o[o["gpu"] == g]
        if dg.empty:
            continue
        dates, paths, info = ornn_sim(dg, fe, origin - pd.Timedelta(days=1), pd.Timestamp("2027-01-31"), N_SIM,
                                      np.random.default_rng(SEED + 10 + len(g)), q_floor=qf, params=params[g])
        paths = _scale_paths(paths, k_ornn)
        sens_paths = {}
        for tag_, (pr_, qf_) in sens.items():
            _, sp_, _ = ornn_sim(dg, fe, last_day, pd.Timestamp("2027-01-31"), N_SIM,
                                 np.random.default_rng(SEED + 10 + len(g)), q_floor=qf_, params=pr_[g])
            sens_paths[tag_] = _scale_paths(sp_, k_ornn)
        d0_paths = ornn_d0_paths(dg, fe, last_day, params[g], qf, k_ornn, SEED + 10 + len(g))   # A11 (T1b): drift_q D0
        diag[f"ornn_{g}"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in info.items()}
        diag[f"ornn_{g}"]["drift_per_30d"] = {"fit_end": 30 * float(params[g]["mu"]),
                                             "zero": 0.0, "last_reading": 30 * float(sens["last_reading_slope"][0][g]["mu"])}
        for mon, ex in (("2026-12", _exit("ornn_dec")), ("2027-01", _exit("ornn_jan"))):
            per = pd.Period(mon, freq="M")
            if pd.Timestamp(ex) <= origin:
                continue
            avg = month_average_draws(dg, per, dates, paths)
            avg_s = {t_: month_average_draws(dg, per, dates, sp_) for t_, sp_ in sens_paths.items()}
            key = f"ornn_avg_{g.lower()}_{mon}"
            fl = [f"q={info['q']:.2e}", f"phi={info['phi']:.2f}", f"oos_scale={k_ornn:.2f}"] + undercov(cov_w.get(g))
            if info["q_mle"] < info["q"]:
                fl.append("q_floored")
            fl += [f"drift_end={fe:%Y-%m-%d}"] + ornn_beyond_flag(per, info["last_obs"])
            note = (f"Ornn OCPI-{ORNN_NAMES[g].replace(' ', '-')} arithmetic mean of finalized daily settled values "
                    f"dated in {mon}, rounded to cent (Polymarket rule); last obs {info['last_obs']}")
            # A11 (T1b RULE.md section 8): drift_q=DF:..;DL:..;D0:.. (five quantiles of the monthly average under each
            # drift variant) on the distribution rows only; scored prospectively by ornn_drift_prospective
            dq = ornn_drift_q(avg, avg_s.get("last_reading_slope"),
                              month_average_draws(dg, per, dates, d0_paths) if d0_paths is not None else None)
            R.dist(sec, key, avg, "usd_hr", "edge-supply-ornn-llar1", ex, flags=fl + dq, maps_to=mp, note=note)
            ev = pm.get(f"ornn_avg_{g}_{mon}")
            if not ev:
                continue
            evj, fetched = ev
            for r in poly_ladder(evj):
                if r["closed"]:
                    continue
                mkt, pmf, det = pm_quote(r, fetched, origin, R.asof_utc, R.backdated)
                mf = list(fl) + pmf + (["drift_sens=" + "/".join(
                    f"{t_}:{p_of(a_, lambda v: v > r['strike']):.3f}" for t_, a_ in avg_s.items())] if avg_s else [])
                R.add(sec, key, f"p_above_{r['strike']:.2f}", p_of(avg, lambda v: v > r["strike"]), "prob",
                      "edge-supply-ornn-llar1", ex, market=mkt,
                      market_method=f"polymarket:{evj.get('id')}/Above ${r['strike']:.2f}:Yes", flags=mf, maps_to=mp,
                      note=f"event: {mon} Ornn {g} average (cent-rounded) > {r['strike']:.2f} (equal resolves No; "
                           f"Polymarket rules)", detail=det)


def build_korea(R: Rows, origin: pd.Timestamp, refresh: str, diag: dict, kalshi: dict) -> None:
    sec, mp = "supply_korea", MAPS["korea"]
    got = kcs_refresh(origin, refresh)
    kcs = _pit_kcs(kcs_table(), origin)                 # point in time: releases public by the origin
    pan = korea_panel(kcs, asof=origin)
    m = "2026-12"
    if m in pan.index and np.isfinite(pan.loc[m].get("gF", np.nan)):
        diag["korea"] = {"resolved": True}
        return
    rng = np.random.default_rng(SEED + 5)
    for what, key, unit_note in (("semis", "kr_semis_2026-12", "semiconductor exports (MOTIE 반도체, US$M)"),
                                 ("total", "kr_total_2026-12", "total exports (US$M, KCS/MOTIE monthly release)")):
        cut = None
        for c in (20, 10):
            if m in pan.index and np.isfinite(pan.loc[m].get(f"p{c}" if what == "semis" else f"t{c}", np.nan)):
                cut = c
                break
        if cut is None:
            continue
        f = korea_forecast(pan, m, cut, what)
        if not f or not np.isfinite(f["k"]):
            continue
        e = korea_errors(pan, cut, what, upto=_fit_end(origin))
        errs = e["e"].dropna().tolist()
        e_all = korea_errors(pan, cut, what)
        cov = rolling_coverage(e_all["e"].dropna().tolist(), 6)
        # working-day variant (not used; validate_all korea wd_check): its point and the same-months RMSE comparison
        fw = korea_forecast(pan, m, cut, what, wd=True)
        ew = korea_errors(pan, cut, what, upto=_fit_end(origin), wd=True)
        mm = e[["month", "e"]].merge(ew[["month", "e"]], on="month", suffixes=("_raw", "_wd")).dropna()
        wd_fl = []
        if len(mm):
            wd_fl.append(f"wd_check=raw:{np.sqrt(np.mean(mm['e_raw'] ** 2)):.3f}/wd:{np.sqrt(np.mean(mm['e_wd'] ** 2)):.3f}"
                         f"(n={len(mm)})")
        if fw and np.isfinite(fw.get("k", np.nan)):
            wd_fl.append(f"wd_variant_point={fw['base'] * np.exp(fw['k']):.0f}")
        diag[f"korea_{what}_d{cut}"] = dict(n_err_fit=len(errs), k1=f["k1"], k2=f["k2"], k=f["k"], base=f["base"],
                                            coverage_all=cov, wd_variant=fw, wd_flags=wd_fl)
        ly = f["k"] + err_draws(errs, N_SIM, rng)         # log(1 + YoY)
        val = f["base"] * np.exp(ly)
        yoy = np.expm1(ly) * 100
        fl = [f"cond_d{cut}", f"n_err={len(errs)}", "t_scaled" if len(errs) < MIN_EMPIRICAL else "empirical"] + \
            undercov(cov.get("cov90")) + wd_fl
        note = (f"Dec-2026 {unit_note}; conditioned on KCS 1-{cut} Dec print (YoY "
                f"{pan.loc[m]['g' + str(cut) if what == 'semis' else 'tg' + str(cut)]:+.1f}%); base Dec-2025 {f['base']:,.0f}")
        R.dist(sec, key, val, "usd_m", "edge-supply-kr-ratio", _exit("motie_dec"), point=float(f["base"] * np.exp(f["k"])),
               flags=fl, maps_to=mp, note=note)
        R.dist(sec, key.replace("kr_", "kr_yoy_"), yoy, "pct", "edge-supply-kr-ratio", _exit("motie_dec"),
               point=float(np.expm1(f["k"]) * 100), flags=fl, maps_to=mp, note=note)
        nov = "2026-11"
        if what == "semis" and nov in pan.index and pan.loc[nov].get("src") == "MOTIE":
            ny, nv = MOTIE_SEMI_YOY[nov], MOTIE_SEMI[nov]
            R.add(sec, key, f"p_yoy_gt_{ny:.1f}", p_of(yoy, lambda v: v > ny), "prob", "edge-supply-kr-ratio",
                  _exit("motie_dec"), flags=fl, maps_to=mp,
                  note=f"event: MOTIE Dec-2026 semis YoY as published (0.1 pp) > Nov {ny:.1f}% (acceleration; equal "
                       f"resolves No; MOTIE monthly trade release, 반도체 row)")
            R.add(sec, key, f"p_gt_{nv}", p_of(val, lambda v: v > nv), "prob", "edge-supply-kr-ratio",
                  _exit("motie_dec"), flags=fl, maps_to=mp,
                  note=f"event: MOTIE Dec-2026 semis exports as published (US$M) > Nov record {nv:,} US$M (equal "
                       f"resolves No; MOTIE monthly trade release, 반도체 row)")
            R.add(sec, key, "p_ge_70000", p_of(val, lambda v: v >= 70000), "prob", "edge-supply-kr-ratio",
                  _exit("motie_dec"), flags=fl, maps_to=mp,
                  note="event: MOTIE Dec-2026 semis exports as published (US$M) >= 70,000 US$M (equal resolves Yes; "
                       "MOTIE monthly trade release, 반도체 row)")
        elif what == "total":
            ny = float(pan.loc[nov]["gT"]) if nov in pan.index and np.isfinite(pan.loc[nov].get("gT", np.nan)) else np.nan
            if np.isfinite(ny):
                R.add(sec, key, f"p_yoy_gt_{ny:.1f}", p_of(yoy, lambda v: v > ny), "prob", "edge-supply-kr-ratio",
                      _exit("motie_dec"), flags=fl, maps_to=mp,
                      note=f"event: Dec-2026 total exports YoY as published (0.1 pp) > Nov {ny:.1f}% (equal resolves "
                           f"No; MOTIE monthly trade release headline)")
            # Kalshi South Korea exports YoY ladder, if listed: the same market rule as Polymarket (kalshi_quote);
            # its resolution rules are not checked against the MOTIE figure, so these rows are no_score
            kfetched = _read_meta(RAW / "kalshi" / "open_events.json").get("fetched_utc")
            for ev in (kalshi or {}).get("KXSKEXPYOY") or []:
                for mk in ev.get("markets", []) or []:
                    fs, cs, st = _fnum(mk.get("floor_strike")), _fnum(mk.get("cap_strike")), mk.get("strike_type")
                    if st == "greater" and fs is not None:
                        pm_, txt = p_of(yoy, lambda v: v > fs), f"> {fs:g}"
                    elif st == "greater_or_equal" and fs is not None:
                        pm_, txt = p_of(yoy, lambda v: v >= fs), f">= {fs:g}"
                    elif st == "less" and cs is not None:
                        pm_, txt = p_of(yoy, lambda v: v < cs), f"< {cs:g}"
                    elif st == "less_or_equal" and cs is not None:
                        pm_, txt = p_of(yoy, lambda v: v <= cs), f"<= {cs:g}"
                    elif st == "between" and fs is not None and cs is not None:
                        pm_, txt = p_of(yoy, lambda v: (v >= fs) & (v <= cs)), f"in [{fs:g}, {cs:g}]"
                    else:
                        continue
                    pmk, kfl, det = kalshi_quote(mk, kfetched, origin, R.asof_utc, R.backdated)
                    R.add(sec, key, f"kalshi_{mk.get('ticker')}", pm_, "prob", "edge-supply-kr-ratio",
                          _exit("motie_dec"), market=pmk, market_method=f"kalshi:{mk.get('ticker')}",
                          flags=fl + kfl + ["kalshi_rules_unchecked", NO_SCORE], maps_to=mp, detail=det,
                          note=f"event: Dec-2026 total exports YoY {txt}% as Kalshi resolves it ({ev.get('title')}; "
                               f"rules not checked)")
    diag["kcs_fetched"] = got


def tsmc_odm_challenger_flags(p: pd.DataFrame, e: pd.DataFrame, q: pd.Period, origin: pd.Timestamp,
                              m3: np.ndarray, diag: dict) -> tuple:
    """A11 (T1b RULE.md section 7, P-ODM): the challenger column for TSMC's month-3 (December) revenue, flags only.
    The shift b (z - mean z) uses the six ODMs' rule-C errors of months 1-2 of the quarter (point in time: p is the
    origin's MOPS panel) and the eG errors e released on or before the run's estimation cut-off. It moves a copy of
    the production draws m3 by exp(shift); m3 itself, the model values and the probabilities are unchanged and no
    random number is drawn. Returns (challenger draws or None, [flag]); never raises."""
    try:
        from . import supply_tsmc_odm
        odm = supply_tsmc_odm.odm_errors_by_name(p, ODM_CODES, odm_errors, ym)
        ch = supply_tsmc_odm.tsmc_odm_challenger(e, odm, q, _fit_end(origin))
        diag["tsmc_odm_challenger"] = {k: v for k, v in ch.items() if k != "flag"}
        return (m3 * np.exp(ch["shift"]) if ch["ok"] else None), [ch["flag"]]
    except Exception as ex:                       # the challenger never blocks the section
        diag["tsmc_odm_challenger"] = {"error": repr(ex)}
        return None, ["odm_shift=error"]


def build_tsmc(R: Rows, origin: pd.Timestamp, refresh: str, diag: dict) -> None:
    sec, mp = "supply_tsmc", MAPS["tsmc"]
    p = mops_pit(mops_panel(), origin)                   # point in time
    rev = p[p["code"] == "2330"].set_index(p[p["code"] == "2330"]["month"].map(ym))["rev_bn"]
    tqs = tsmc_quarters(asof=origin)
    q = pd.Period("2026Q4", freq="Q")
    fx, fxinfo = usdtwd_daily(refresh, origin, q)
    diag["fx"] = fxinfo
    if ym("2026-12") in rev.index:
        diag["tsmc"] = {"resolved_dec": True}
        return
    f = tsmc_forecast(rev, tqs, fx, q, origin)
    e = tsmc_errors(rev, tqs, fx, upto=_fit_end(origin))
    e_all = tsmc_errors(rev, tqs, fx)
    col3, colU = ("eG", "eUG") if TSMC_RULE == "G" else (("eC", "eU") if TSMC_RULE == "C" else ("eR", "eUR"))
    diag["tsmc_eval"] = {c: dict(rmse=float(np.sqrt(np.mean(e[c].dropna() ** 2))), n=int(e[c].notna().sum()),
                                 cov=rolling_coverage(e_all[c].dropna().tolist(), 12))
                         for c in ("eR", "eG", "eC", "eU", "eUG", "eUR")}
    diag["tsmc_hit_rates"] = dict(above_top=float(e["above_top"].mean()), below_bottom=float(e["below_bot"].mean()),
                                  n=int(len(e)))
    rng = np.random.default_rng(SEED + 6)
    lm3 = f[TSMC_RULE]
    proc3 = f"tsmc_{col3}"
    rng_c = copy.deepcopy(rng)          # A10: the sensitivity's own copy; production's draws below are unchanged
    m3 = np.exp(lm3 + err_draws(e[col3].dropna().tolist(), N_SIM, rng))
    a3 = interval_sens_draws(proc3, e[col3].dropna().tolist(), N_SIM, rng_c)
    m3s = None if a3 is None else np.exp(lm3 + a3)
    usd_pt = f["usdG"] if TSMC_RULE == "G" else (f["usd"] if TSMC_RULE == "C" else f["usdR"])
    usd = usd_pt * np.exp(err_draws(e[colU].dropna().tolist(), N_SIM, rng))
    lo, hi = f["guide"]
    fl = [f"n_err={int(e[col3].notna().sum())}", f"rule={TSMC_RULE}", f"fx_q={f['fxq']:.3f}",
          f"fx_fred_last={fxinfo.get('fred_last')}", f"fx_carry_days={fxinfo.get('carry_days')}"]
    if not (np.isclose(lo, TSMC_GUIDE_Q4[0]) and np.isclose(hi, TSMC_GUIDE_Q4[1])):
        fl.append("guide_parse_mismatch")
    flU = fl + undercov(diag["tsmc_eval"][colU]["cov"].get("cov90"))
    fl = fl + undercov(diag["tsmc_eval"][col3]["cov"].get("cov90"))
    m3_ch, fl_ch = tsmc_odm_challenger_flags(p, e, q, origin, m3, diag)     # A11 (T1b P-ODM): flags only

    def chp(fn):
        from .supply_tsmc_odm import challenger_prob_flag
        return [challenger_prob_flag(p_of(m3_ch, fn))] if m3_ch is not None else []
    note = (f"TSMC Dec-2026 revenue (NT$ bn, MOPS/6-K ~Jan 8-10); Oct {f['M1']:.1f}, Nov {f['M2']:.1f}; "
            f"4Q26 guide US${lo}-{hi}B @31.8")
    R.dist(sec, "tsmc_rev_2026-12", m3, "level", "edge-supply-tsmc", _exit("tsmc_dec"), point=float(np.exp(lm3)),
           flags=fl + interval_sens_flag(proc3, m3s) + fl_ch, maps_to=mp, note=note)
    dec25 = rev.get(ym("2025-12"), np.nan)
    nov_yoy = rev[ym("2026-11")] / rev[ym("2025-11")] - 1
    thr = round(float(nov_yoy) * 100, 1)
    yoy_gt = lambda v: np.round((v / dec25 - 1) * 100, 1) > thr          # noqa: E731
    R.add(sec, "tsmc_rev_2026-12", "p_yoy_gt_nov", p_of(m3, yoy_gt), "prob",
          "edge-supply-tsmc", _exit("tsmc_dec"),
          flags=fl + [f"thr={thr:.1f}"] + interval_sens_flag(proc3, m3s, yoy_gt) + fl_ch + chp(yoy_gt), maps_to=mp,
          note=f"event: Dec-2026 revenue YoY (vs {dec25:.1f}) > Nov YoY {thr:.1f}%; YoY from the MOPS t21sc03 / TSMC "
               f"monthly revenue figures (NT$ thousand), rounded to 0.1 pp; equal to the threshold resolves No")
    R.add(sec, "tsmc_rev_2026-12", "p_gt_nov", p_of(m3, lambda v: v > f["M2"]), "prob", "edge-supply-tsmc",
          _exit("tsmc_dec"), flags=fl + interval_sens_flag(proc3, m3s, lambda v: v > f["M2"]) + fl_ch
          + chp(lambda v: v > f["M2"]), maps_to=mp,
          note=f"event: Dec-2026 revenue > Nov {f['M2']:.3f} NT$ bn (MOPS t21sc03 / TSMC monthly revenue release, "
               f"NT$ thousand; equal resolves No)")
    noteu = f"TSMC 4Q26 revenue in US$ bn as stated in its 4Q26 earnings release (~2027-01-14); guide {lo}-{hi}"
    R.dist(sec, "tsmc_usd_4q26", usd, "usd_bn", "edge-supply-tsmc", _exit("tsmc_q4"), point=float(usd_pt), flags=flU,
           maps_to=mp, note=noteu)
    R.add(sec, "tsmc_usd_4q26", f"p_gt_{hi}", p_of(usd, lambda v: v > hi), "prob", "edge-supply-tsmc",
          _exit("tsmc_q4"), flags=flU, maps_to=mp,
          note=f"event: 4Q26 US$ revenue as stated in TSMC's 4Q26 earnings release (US$ bn, 2 decimals) > top of guide "
               f"{hi} (equal resolves No)")
    R.add(sec, "tsmc_usd_4q26", f"p_lt_{lo}", p_of(usd, lambda v: v < lo), "prob", "edge-supply-tsmc",
          _exit("tsmc_q4"), flags=flU, maps_to=mp,
          note=f"event: 4Q26 US$ revenue as stated in TSMC's 4Q26 earnings release (US$ bn, 2 decimals) < bottom of "
               f"guide {lo} (equal resolves No)")
    diag["tsmc_now"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in f.items() if k != "guide"}


def build_odm(R: Rows, origin: pd.Timestamp, diag: dict) -> None:
    sec, mp = "supply_odm", MAPS["odm"]
    p = mops_pit(mops_panel(), origin)                   # point in time
    t = ym("2026-12")
    rng = np.random.default_rng(SEED + 7)
    for code, nm in ODM_CODES.items():
        x = p[p["code"] == code].set_index(p[p["code"] == code]["month"].map(ym))["rev_bn"]
        if t in x.index:
            continue
        f = odm_forecast(x, t)
        if not f:
            continue
        e = odm_errors(x, upto=_fit_end(origin))
        errs = e["e"].tail(60).tolist()
        e_all = odm_errors(x)
        diag[f"odm_{nm}"] = dict(n_err=len(errs), rmse=float(np.sqrt(np.mean(np.square(errs)))),
                                 cov=rolling_coverage(e_all["e"].tolist(), 60, window=60),
                                 rmse_S1=float(np.sqrt(np.mean(e["e1"].tail(60) ** 2))),
                                 rmse_S2=float(np.sqrt(np.mean(e["e2"].tail(60) ** 2))))
        proc = f"odm_{nm}"
        rng_c = copy.deepcopy(rng) if proc in INTERVAL_SENS else None    # A10: production's shared draws unchanged
        d = np.exp(f["C"] + err_draws(errs, N_SIM, rng))
        yoy = (d / f["base"] - 1) * 100
        a_s = interval_sens_draws(proc, errs, N_SIM, rng_c)
        d_s = None if a_s is None else np.exp(f["C"] + a_s)
        yoy_s = None if d_s is None else (d_s / f["base"] - 1) * 100
        nov_yoy = (x[t - 1] / x[t - 13] - 1) * 100
        key = f"odm_{nm.lower()}_2026-12"
        ex = _exit("honhai_dec") if code == "2317" else _exit("odm_dec")
        fl = [f"n_err={len(errs)}", "empirical"] + undercov(diag[f"odm_{nm}"]["cov"].get("cov90"))
        note = (f"{nm} ({code}) Dec-2026 consolidated sales, NT$ bn (MOPS t21sc03 monthly sales, first publication); "
                f"Nov {x[t - 1]:.1f}, Dec-25 {f['base']:.1f}")
        R.dist(sec, key, d, "level", "edge-supply-odm-seas", ex, point=float(np.exp(f["C"])),
               flags=fl + interval_sens_flag(proc, d_s), maps_to=mp, note=note)
        R.dist(sec, key.replace("odm_", "odm_yoy_"), yoy, "pct", "edge-supply-odm-seas", ex,
               point=float((np.exp(f["C"]) / f["base"] - 1) * 100), flags=fl + interval_sens_flag(proc, yoy_s),
               maps_to=mp, note=note)
        thr = round(float(nov_yoy), 1)
        R.add(sec, key, f"p_yoy_gt_{thr:.1f}", p_of(yoy, lambda v: np.round(v, 1) > thr), "prob", "edge-supply-odm-seas",
              ex, flags=fl + interval_sens_flag(proc, yoy_s, lambda v: np.round(v, 1) > thr), maps_to=mp,
              note=f"event: Dec-2026 YoY > Nov YoY {thr:.1f}% (acceleration); YoY from the MOPS t21sc03 monthly sales "
                   f"figures (NT$ thousand), rounded to 0.1 pp; equal to the threshold resolves No")


CAPEX_TARGET = {"MSFT": ("2026-12-31", "FQ2-27 (Oct-Dec 2026)"), "GOOGL": ("2026-12-31", "Q4-26"),
                "AMZN": ("2026-12-31", "Q4-26"), "META": ("2026-12-31", "Q4-26"), "ORCL": ("2026-11-30", "FQ2-27 (Sep-Nov 2026)")}


def build_capex(R: Rows, origin: pd.Timestamp, refresh: str, diag: dict) -> None:
    """Next-quarter cash capex per company. Production procedure (pre-declared): guide-anchored (G) where a numeric
    full-year guide pins the target quarter (GOOGL, META, AMZN: Q4 = guide mid - 9M, errors from CAPEX_GUIDE_HIST,
    located on the company's own past guide errors when it has at least two, capex_guide_draws), else the run-rate
    procedure (RR; MSFT, ORCL; errors = each company's own rolling-origin RR errors since 2016). The guide-implied
    value and the RR point are also written for the G companies as benchmark rows. Rows built on a guide that looks
    stale (implied q/q change below -20%) carry stale_guide_risk, do_not_trade and no_score."""
    sec, mp = "supply_capex", MAPS["capex"]
    upto = min(FIT_END, origin)
    ser = {t: sec_capex(t, refresh) for t in CAPEX_CONCEPT}
    ser = {t: c[c["filed"] <= origin].reset_index(drop=True) for t, c in ser.items()}     # point in time
    e = capex_errors(ser, upto=upto)
    e_all = capex_errors(ser)
    ge = capex_guide_errors(upto=upto)
    gerr = ge["e"].tolist()
    gcov = rolling_coverage(gerr, 4)
    gcov_own = capex_guide_coverage(ge, 4, own=True)
    diag["capex_guide_errors"] = dict(n=len(gerr), mean=float(np.mean(gerr)), sd=float(np.std(gerr, ddof=1)),
                                      by_tkr={k: [round(x, 4) for x in v] for k, v in ge.groupby("tkr")["e"]},
                                      cov=gcov, cov_company_rule=gcov_own)
    pm = poly_events(refresh if refresh == "force" else "never")
    rng = np.random.default_rng(SEED + 8)
    for tkr, c in ser.items():
        tend, label = CAPEX_TARGET[tkr]
        tend = pd.Timestamp(tend)
        if (c["end"] == tend).any() or origin > pd.Timestamp(RELEASE[f"capex_{tkr}"][0]):
            continue            # reported (XBRL), or the earnings release date has passed even if XBRL lags
        f = capex_forecast(c, tend)
        if not f:
            continue
        errs = e[e["tkr"] == tkr]["e"].tolist()
        rr = f["point"] * np.exp(err_draws(errs, N_SIM, rng))
        ytd = c[(c["end"] > pd.Timestamp("2025-12-31")) & (c["end"] <= pd.Timestamp("2026-09-30"))]["val"].sum()
        key = f"capex_{tkr.lower()}_{tend.strftime('%Y-%m')}"
        ex = _exit(f"capex_{tkr}")
        concept = CAPEX_CONCEPT[tkr][1]
        gd = CAPEX_GUIDE.get(tkr, {})
        cov_rr = rolling_coverage(e_all[e_all["tkr"] == tkr]["e"].tolist(), 12)
        dg = dict(n_err_rr=len(errs), rmse_rr=float(np.sqrt(np.mean(np.square(errs)))) if errs else None,
                  cov_rr=cov_rr, rr_point=f["point"],
                  rr_q05_q95=(float(np.quantile(rr, 0.05)), float(np.quantile(rr, 0.95))), last=f["last"], g=f["g"])
        guide_known = bool(gd) and pd.Timestamp(gd["date"]) <= origin
        if tkr in CAPEX_G and guide_known:
            g = CAPEX_G[tkr]
            nine = ytd if g["nine"] is None else g["nine"]
            q3 = float(c[c["end"] == pd.Timestamp("2026-09-30")]["val"].sum()) if g["q3"] is None else g["q3"]
            imp = 0.5 * (gd["lo"] + gd["hi"]) - nine                    # guide basis
            ed, gi = capex_guide_draws(ge, tkr, N_SIM, rng)
            d = imp * np.exp(ed) + g["adj"]                               # target series (XBRL cash purchases)
            pt = float(np.median(d))
            qoq = imp / q3 - 1.0
            conflict = not (dg["rr_q05_q95"][0] <= imp + g["adj"] <= dg["rr_q05_q95"][1])
            n_chk = gcov_own["own_rule_used_by_tkr"].get(tkr, 0)
            loc_fl = (f"own_location={gi['loc']:+.3f}(n_own={gi['n_own']},df={gi['df']},oos_checks={n_chk})"
                      if gi["method"] == "own_location" else f"pooled_location={gi['loc']:+.3f}(n={gi['n']},no_own_history)")
            fl = ["guide_anchored", f"n_err={len(gerr)}", "t_scaled", "g_errors=META2020-25+AMZN2024-25", loc_fl,
                  f"guide={gd['lo']:g}-{gd['hi']:g}", f"guide_implied_qoq={qoq * 100:+.0f}%"] + undercov(gcov.get("cov90"))
            if qoq < -0.2:
                fl += ["stale_guide_risk", "do_not_trade", NO_SCORE]
            if conflict:
                fl.append("rr_guide_conflict")
            note = (f"{tkr} {label} cash capex, US$ bn: {concept} in the cash-flow statement of the earnings release "
                    f"(exit_day; SEC 8-K exhibit 99.1), the first-reported XBRL value as the check; guide-anchored: FY "
                    f"{gd['lo']:g}-{gd['hi']:g} ({g['basis']}; {gd['src']}) - 9M {nine:.3f} = {imp:.2f} on the guide "
                    f"basis, x exp(error), {g['adj']:+.3f} to the target basis; point = predictive median")
            R.dist(sec, key, d, "usd_bn", "edge-supply-capex-guide", ex, point=pt, flags=fl, maps_to=mp, note=note)
            R.add(sec, key, "guide_implied", imp + g["adj"], "usd_bn", "edge-supply-capex-guide", ex,
                  flags=["benchmark_only", "no_error_adjustment", NO_SCORE], maps_to=mp,
                  note=f"guide-implied value without the error location: {imp:.3f} {g['adj']:+.3f}")
            R.add(sec, key, "rr_point", f["point"], "usd_bn", "edge-supply-capex-rr", ex,
                  flags=["benchmark_only", NO_SCORE, f"n_err={len(errs)}"] + (["rr_guide_conflict"] if conflict else []),
                  maps_to=mp, note=f"run-rate benchmark (last qtr {f['last']:.2f} x exp(mean last-4 log growth "
                                   f"{f['g']:+.3f})); RR 90% {dg['rr_q05_q95'][0]:.1f}-{dg['rr_q05_q95'][1]:.1f}")
            dg.update(engine="G", implied=imp, point=pt, qoq=qoq, conflict=conflict, location=gi)
            eng = "edge-supply-capex-guide"
        else:
            d = rr
            fl = [f"n_err={len(errs)}", "empirical" if len(errs) >= MIN_EMPIRICAL else "t_scaled", "run_rate",
                  "model_ignores_guidance"] + undercov(cov_rr.get("cov90"))
            if tkr in CAPEX_G:
                fl.append("guide_after_origin")
            note = (f"{tkr} {label} cash capex, US$ bn: {concept} in the cash-flow statement of the earnings release "
                    f"(exit_day; SEC 8-K exhibit 99.1), the first-reported XBRL value as the check; run-rate: last qtr "
                    f"{f['last']:.2f} x exp(mean last-4 log growth {f['g']:+.3f}); guide {gd.get('fy')} "
                    f"{gd.get('lo')}-{gd.get('hi')} ({gd.get('basis')}) not used")
            R.dist(sec, key, d, "usd_bn", "edge-supply-capex-rr", ex, point=f["point"], flags=fl, maps_to=mp, note=note)
            dg.update(engine="RR")
            eng = "edge-supply-capex-rr"
        diag[f"capex_{tkr}"] = dg
        lastq = f["last"]
        R.add(sec, key, f"p_gt_prev_qtr_{lastq:.3f}", p_of(d, lambda x: x > lastq), "prob", eng, ex, flags=fl,
              maps_to=mp, note=f"event: {label} cash capex ({concept}, earnings-release cash-flow statement, US$ M) > "
                               f"previous quarter {lastq:.3f} bn as first reported (q/q increase; equal resolves No)")
        if tkr == "GOOGL" and eng == "edge-supply-capex-guide":
            for lab, v in (("lo", gd["lo"]), ("mid", 0.5 * (gd["lo"] + gd["hi"])), ("hi", gd["hi"])):
                thr = v - ytd
                R.add(sec, key, f"p_gt_guide_{lab}_implied_{thr:.2f}", p_of(d, lambda x: x > thr), "prob", eng, ex,
                      flags=fl + ["guidance_reference"], maps_to=mp,
                      note=f"event: Q4-26 purchases of P&E > FY26 guide {lab} {v:.0f} - 9M {ytd:.3f} = {thr:.2f}")
        if tkr == "META" and eng == "edge-supply-capex-guide":
            thr = 0.5 * (gd["lo"] + gd["hi"]) - 85.824 - 0.964
            R.add(sec, key, f"p_gt_guide_mid_implied_cash_{thr:.2f}", p_of(d, lambda x: x > thr), "prob", eng, ex,
                  flags=fl + ["guidance_reference", "basis_adjusted_fl_principal"], maps_to=mp,
                  note="event: Q4-26 cash P&E > (FY guide mid 140 incl. FL principal - 9M 85.824 - Q3 FL 0.964)")
        if tkr == "MSFT" and guide_known:
            thr = 50.0 - 7.4
            R.add(sec, key, f"p_gt_{thr:.1f}_guide_ex_fl", p_of(d, lambda x: x > thr), "prob", eng, ex,
                  flags=fl + ["guidance_reference", "basis_adjusted_fl", "fq1_unreconciled"], maps_to=mp,
                  note="event: FQ2-27 cash P&E > 50 ('over $50B' incl. finance leases) - 7.4 (FQ1 finance leases)")
        if tkr == "AMZN" and pm.get("amzn_capex_2026"):
            evj, fetched = pm["amzn_capex_2026"]
            for r in poly_ladder(evj):
                if r["closed"]:
                    continue
                thr = r["strike"] - ytd
                dec = thr <= 0          # nine-month gross purchases already exceed the strike
                mkt, pmf, det = pm_quote(r, fetched, origin, R.asof_utc, R.backdated)
                R.add(sec, key, f"p_fy26_gt_{r['strike']:.0f}", 1.0 if dec else p_of(d, lambda x: x > thr), "prob",
                      eng, ex, market=mkt, market_method=f"polymarket:{evj.get('id')}/{r['strike']:.0f}:Yes",
                      flags=fl + pmf + ["basis=gross_purchases"], decided=dec, maps_to=mp, detail=det,
                      note=f"event: AMZN FY2026 purchases of P&E (gross, 10-K) > {r['strike']:.0f} "
                           f"(Q4 > {thr:.2f} given 9M {ytd:.3f}; Polymarket rules)")


# =============================================================================================== point-in-time filters

def _pit_kcs(kcs: dict, origin: pd.Timestamp) -> dict:
    out = {}
    for k, v in kcs.items():
        out[k] = v[pd.to_datetime(v["rel"]) <= origin + pd.Timedelta(hours=23)].reset_index(drop=True) if len(v) else v
    return out


# =============================================================================================== validation

def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (pd.Timestamp, pd.Period)):
        return str(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _pair_mean(by: dict, key: str = "crps") -> float | None:
    """Pair-weighted mean of a per-GPU metric (weights = number of origin/target pairs)."""
    n = sum((r.get("n") or 0) for r in by.values() if r.get(key) is not None)
    return float(sum(r[key] * r["n"] for r in by.values() if r.get(key) is not None) / n) if n else None


def validate_all(origin: pd.Timestamp) -> dict:
    """Rolling-origin evaluation of every procedure (errors of the SAME rule on past releases). Parameters used by
    the CLI (GPU interval scale factors) come only from targets released on or before FIT_END; coverage is also
    reported on everything released up to `origin` as a test. Selection evidence is computed here, not typed in:
    the drift-multiplier check per GPU family, the Korea working-day check and the capex location check."""
    out = {"engine": ENGINE, "fit_end": str(FIT_END.date()), "origin": str(origin.date()), "built_utc": utc_now(),
           "code": _code_state()}
    t0 = time.time()
    # memory
    t = tf_table()
    hist = tf_history(t)
    out["mem"] = {"tf_next": tf_eval(hist, "next", origin), "tf_real": tf_eval(hist, "real", origin)}
    firsts = t[t["kind"] == "first"].copy()
    firsts["offset_days"] = [(p - tf_qstart(q)).days for p, q in zip(firsts["pub"], firsts["quarter"])]
    out["mem"]["tf_reference_class"] = {
        "note": "first prints by day offset to the quarter start; the mixture's history is all regular-table first "
                "prints (|offset| <= 10), the 1Q27 first prints were early special releases (rows flag "
                "reference_class_mismatch)",
        "first_prints": firsts[["product", "quarter", "pub", "offset_days"]].assign(pub=firsts["pub"].astype(str))
        .to_dict(orient="records")}
    phi, errs, errs_all = fixings_fit({"DDR4_8Gb": FIX_DDR4_8GB, "MLC_128Gb": FIX_MLC_128GB, "DDR5_16Gb": FIX_DDR5_16GB})
    out["mem"]["fixings"] = dict(phi=phi, errors_fit=errs, coverage_all=rolling_coverage(errs_all, 6))
    # gpu: production configuration plus the drift-multiplier check, per family, targets <= FIT_END
    o = ornn_daily("never")
    sd = sd_daily("never")
    oe_grid = {f"{m:g}": ornn_eval(o, FIT_END, mult=m) for m in DRIFT_GRID}
    oe = oe_grid[f"{DRIFT_MULT:g}"]
    sd_grid = {f"{m:g}": {g: sd_eval(sd_series(sd, g), FIT_END, mult=m) for g in ("h100", "b200", "h200")}
               for m in DRIFT_GRID}
    prod = sd_grid[f"{SD_DRIFT_MULT:g}"]
    sde = {g: {k: v for k, v in r.items() if k not in ("z", "gaps")} for g, r in prod.items()}
    z = np.concatenate([np.asarray(r["z"], float) for r in prod.values()]) if prod else np.zeros(0)
    var_tab = {}
    for g in ("h100", "b200", "h200"):
        s = sd_series(sd, g)
        s = s[s.index <= FIT_END]
        v, dfree, n_int = sd_var(s.index, np.log(s.values))
        var_tab[g] = dict(sd_day=float(np.sqrt(v)) if np.isfinite(v) else None, df=dfree, n_intervals=n_int,
                          jitter=sd_jitter(s.index, np.log(s.values)))
    chk = {"metric": "mean CRPS of log values over rolling origins, targets <= FIT_END (lower is better); "
                     "SD = Silicon Data (pairs of origin and target 5-60 days apart), Ornn = 7/14/21/28-day targets",
           "ornn": {m: dict(crps=r.get("crps"), scale=r.get("scale"), cov90=r.get("cov90"), n=r.get("n"),
                            crps_by_h={h: x["crps"] for h, x in (r.get("by_h") or {}).items()})
                    for m, r in oe_grid.items()},
           "sd": {m: dict(crps=_pair_mean(by), by_gpu={g: dict(crps=r.get("crps"), scale=r.get("scale"),
                                                               cov90=r.get("cov90"), n=r.get("n"))
                                                        for g, r in by.items()})
                  for m, by in sd_grid.items()}}
    chk["ornn_argmin"] = min(chk["ornn"], key=lambda m: chk["ornn"][m]["crps"] if chk["ornn"][m]["crps"] is not None
                             else np.inf)
    chk["sd_argmin"] = min(chk["sd"], key=lambda m: chk["sd"][m]["crps"] if chk["sd"][m]["crps"] is not None else np.inf)
    pooled = {}
    for m in chk["sd"]:
        a, b = chk["ornn"][m], chk["sd"][m]
        na, nb = a.get("n") or 0, sum((x.get("n") or 0) for x in b["by_gpu"].values())
        pooled[m] = float((a["crps"] * na + b["crps"] * nb) / (na + nb)) if (na + nb) and a["crps"] is not None \
            and b["crps"] is not None else None
    chk["pooled_pairs"] = pooled
    chk["production"] = {"ornn": DRIFT_MULT, "sd": SD_DRIFT_MULT}
    chk["production_is_argmin"] = bool(float(chk["ornn_argmin"]) == DRIFT_MULT and float(chk["sd_argmin"]) == SD_DRIFT_MULT)
    out["gpu"] = {"ornn_eval": oe,
                  "sd_eval": {"by_gpu": sde, "n": int(len(z)), "drift_mult": SD_DRIFT_MULT,
                              "scale": float(np.sqrt(np.mean(z ** 2))) if len(z) else None},
                  "sd_variance": var_tab,
                  "sd_rho_b200_h100": dict(zip(("rho", "n"), sd_daily_rho(sd, FIT_END))),
                  "drift_rule_check": chk}
    # korea (+ the working-day check on the same months)
    kcs = _pit_kcs(kcs_table(), origin)
    pan = korea_panel(kcs, asof=origin)
    out["korea"] = {}
    for what in ("semis", "total"):
        for cut in (10, 20):
            ef = korea_errors(pan, cut, what, upto=FIT_END)
            ea = korea_errors(pan, cut, what, upto=origin)
            ew = korea_errors(pan, cut, what, upto=FIT_END, wd=True)
            mm = ef[["month", "e"]].merge(ew[["month", "e"]], on="month", suffixes=("_raw", "_wd")).dropna()
            out["korea"][f"{what}_d{cut}"] = {
                "n_fit": int(ef["e"].notna().sum()),
                "rmse_fit": {c: float(np.sqrt(np.nanmean(ef[c] ** 2))) if ef[c].notna().any() else None
                             for c in ("e1", "e2", "e")},
                "wd_check": {"n_same_months": int(len(mm)),
                             "rmse_raw": float(np.sqrt(np.mean(mm["e_raw"] ** 2))) if len(mm) else None,
                             "rmse_wd": float(np.sqrt(np.mean(mm["e_wd"] ** 2))) if len(mm) else None,
                             "months": mm["month"].tolist()},
                "coverage_all": rolling_coverage(ea["e"].dropna().tolist(), 6),
                "errors": ea.assign(relF=ea["relF"].astype(str)).to_dict(orient="records")}
    # tsmc
    p = mops_pit(mops_panel(), origin)
    rev = p[p["code"] == "2330"].set_index(p[p["code"] == "2330"]["month"].map(ym))["rev_bn"]
    tqs = tsmc_quarters(asof=origin)
    fx, _ = usdtwd_daily("never", origin)
    te = tsmc_errors(rev, tqs, fx, upto=origin)
    out["tsmc"] = {"rule": TSMC_RULE,
                   "rmse_fit": {c: float(np.sqrt(np.mean(te[te["rel"] <= FIT_END][c].dropna() ** 2)))
                                for c in ("eR", "eG", "eC", "eU", "eUG", "eUR")},
                   "coverage": {c: rolling_coverage(te[c].dropna().tolist(), 12) for c in ("eG", "eUG", "eC", "eU")},
                   "above_top_rate": float(te["above_top"].mean()), "below_bottom_rate": float(te["below_bot"].mean()),
                   "n": int(len(te)), "errors": te.assign(rel=te["rel"].astype(str)).to_dict(orient="records")}
    # odm
    out["odm"] = {}
    for code, nm in ODM_CODES.items():
        x = p[p["code"] == code].set_index(p[p["code"] == code]["month"].map(ym))["rev_bn"]
        ea = odm_errors(x)
        ef = ea[ea["rel"] <= FIT_END]
        out["odm"][nm] = {"n": int(len(ea)),
                          "rmse_last60_fit": {c: float(np.sqrt(np.mean(ef[c].tail(60) ** 2))) for c in ("e1", "e2", "e")},
                          "coverage_window60": rolling_coverage(ea["e"].tolist(), 60, window=60),
                          "dec_errors": ea[ea["month"].str.endswith("-12")][["month", "e"]].to_dict(orient="records")}
    # capex
    ser = {t: sec_capex(t, "never") for t in CAPEX_CONCEPT}
    ser = {t: c[c["filed"] <= origin] for t, c in ser.items()}
    ce = capex_errors(ser)
    out["capex"] = {"by_tkr": {t: {"n": int((ce["tkr"] == t).sum()),
                                   "rmse_fit": float(np.sqrt(np.mean(ce[(ce["tkr"] == t) & (ce["filed"] <= FIT_END)]["e"] ** 2))),
                                   "coverage": rolling_coverage(ce[ce["tkr"] == t]["e"].tolist(), 12)}
                               for t in CAPEX_CONCEPT},
                    "pooled_coverage": rolling_coverage(ce["e"].tolist(), 40, window=100)}
    # guide-anchored procedure (production for GOOGL/META/AMZN) vs run-rate on the same company-years
    ge = capex_guide_errors(upto=FIT_END)
    cmp_rows = []
    for r in ge.itertuples():
        x = ce[(ce["tkr"] == r.tkr) & (pd.to_datetime(ce["end"]) == pd.Timestamp(f"{r.year}-12-31"))]
        cmp_rows.append(dict(tkr=r.tkr, year=r.year, e_guide=r.e, e_rr=float(x["e"].iloc[0]) if len(x) else None))
    cmp_df = pd.DataFrame(cmp_rows)
    both = cmp_df.dropna()
    loc = {}
    for tk in ("META", "AMZN", "GOOGL"):
        o_ = _guide_own(ge, tk)
        loc[tk] = (dict(method="own_location", loc=o_[0], scale=o_[1], df=o_[2], n_own=o_[3]) if o_ is not None
                   else dict(method="pooled", loc=float(ge["e"].mean()), n=int(len(ge))))
    by = {k: v["e"].to_numpy(float) for k, v in ge.groupby("tkr")}
    tstat = None
    if all(k in by and len(by[k]) >= 2 for k in ("AMZN", "META")):
        sw = _guide_own(ge, "AMZN")[4]
        tstat = float((by["AMZN"].mean() - by["META"].mean()) / (sw * np.sqrt(1 / len(by["AMZN"]) + 1 / len(by["META"]))))
    out["capex"]["guide_procedure"] = {
        "errors": ge.to_dict(orient="records"), "n": int(len(ge)), "mean": float(ge["e"].mean()),
        "sd": float(ge["e"].std(ddof=1)), "rmse": float(np.sqrt(np.mean(ge["e"] ** 2))),
        "coverage": rolling_coverage(ge["e"].tolist(), 4),
        "coverage_company_rule": capex_guide_coverage(ge, 4, own=True),
        "location_by_company": loc,
        "amzn_minus_meta_t": tstat, "amzn_minus_meta_df": int(len(ge) - ge["tkr"].nunique()),
        "vs_rr_same_years": {"rows": cmp_df.to_dict(orient="records"), "n_both": int(len(both)),
                             "rmse_guide": float(np.sqrt(np.mean(both["e_guide"] ** 2))) if len(both) else None,
                             "rmse_rr": float(np.sqrt(np.mean(both["e_rr"] ** 2))) if len(both) else None,
                             "note": "RR errors are on the XBRL cash-purchase basis, guide errors on the guide basis"}}
    out["runtime_s"] = round(time.time() - t0, 1)
    return _jsonable(out)


def validation_summary(v: dict) -> dict:
    """Compact coverage table (50%/90% central intervals) for the manifest and the hand-back."""
    s = {}
    try:
        s["tf_next"] = (v["mem"]["tf_next"].get("cov50"), v["mem"]["tf_next"].get("cov90"), v["mem"]["tf_next"].get("n"))
        s["tf_real"] = (v["mem"]["tf_real"].get("cov50"), v["mem"]["tf_real"].get("cov90"), v["mem"]["tf_real"].get("n"))
        c = v["mem"]["fixings"]["coverage_all"]
        s["fixings"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        s["ornn"] = (v["gpu"]["ornn_eval"].get("cov50"), v["gpu"]["ornn_eval"].get("cov90"), v["gpu"]["ornn_eval"].get("n"))
        for g, r in v["gpu"]["sd_eval"]["by_gpu"].items():
            s[f"sd_{g}"] = (r.get("cov50"), r.get("cov90"), r.get("n"))
        for k, r in v["korea"].items():
            c = r["coverage_all"]
            s[f"korea_{k}"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        for k in ("eG", "eUG"):
            c = v["tsmc"]["coverage"][k]
            s[f"tsmc_{k}"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        for nm, r in v["odm"].items():
            c = r["coverage_window60"]
            s[f"odm_{nm}"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        for t, r in v["capex"]["by_tkr"].items():
            c = r["coverage"]
            s[f"capex_rr_{t}"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        c = v["capex"]["pooled_coverage"]
        s["capex_rr_pooled"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
        c = v["capex"]["guide_procedure"]["coverage"]
        s["capex_guide"] = (c.get("cov50"), c.get("cov90"), c.get("n_checked"))
    except Exception as ex:
        s["error"] = repr(ex)
    return s


# =============================================================================================== CLI

def _code_state() -> dict:
    out = {"supply_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        out["git_head"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                         text=True, timeout=10).stdout.strip()
    except Exception:
        out["git_head"] = None
    return out


def _inputs_state() -> dict:
    out = {}
    for p in sorted(RAW.rglob("*.meta.json")):
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        rel = str(p.relative_to(RAW))[: -len(".meta.json")]
        if (rel.startswith(("mops/t21sc03", "kcs/")) and not rel.endswith(("list.json",))) or rel.startswith("sec_guides/"):
            continue                                  # per-file pages; sec_guides = static CAPEX_GUIDE_HIST sources
        if rel == "fred/yahoo_TWDX.csv":
            continue                                  # an old cache file no longer read (FX is FRED only)
        out[rel] = {k: m.get(k) for k in ("fetched_utc", "url", "source", "sig", "n_pages", "n_files") if k in m}
    return out


def run(origin: pd.Timestamp, run_tag: str, out: Path, refresh: str = "auto",
        base: pd.Timestamp | None = None) -> dict:
    t0 = time.time()
    asof = pd.Timestamp.now(tz=NY).strftime("%Y-%m-%d %H:%M")
    version = f"{ENGINE}+{_code_state()['supply_py_sha256'][:10]}"
    base = pd.Timestamp(base) if base is not None else base_session(run_tag, origin)
    R = Rows(origin, asof, version, base=base)
    diag, timings, errors = {}, {}, {}
    val = json.loads(VALID.read_text()) if VALID.exists() else {}
    if refresh != "never":
        try:
            got = mops_refresh(origin, refresh)
            diag["mops_fetched"] = got
        except Exception as ex:
            errors["mops_refresh"] = repr(ex)
    kal = {}
    try:
        kal = kalshi_open(refresh)
        diag["kalshi_open"] = {k: (len(v) if v is not None else None) for k, v in kal.items()}
    except Exception as ex:
        errors["kalshi"] = repr(ex)
    steps = [("memory", lambda: build_memory(R, origin, diag)),
             ("gpu", lambda: build_gpu(R, origin, refresh, diag, val)),
             ("korea", lambda: build_korea(R, origin, refresh, diag, kal)),
             ("tsmc", lambda: build_tsmc(R, origin, refresh, diag)),
             ("odm", lambda: build_odm(R, origin, diag)),
             ("capex", lambda: build_capex(R, origin, refresh, diag))]
    for name, fn in steps:
        t1 = time.time()
        n0 = len(R.rows)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn()
        except Exception as ex:
            import traceback
            del R.rows[n0:]                              # a failed section leaves no partial rows
            errors[name] = traceback.format_exc()[-1500:]
            log(f"section {name} FAILED (its rows removed): {ex!r}")
        timings[name] = round(time.time() - t1, 2)
        log(f"section {name} done ({timings[name]} s, rows so far {len(R.rows)})")
    df = pd.DataFrame(R.rows, columns=COLUMNS)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    code = _code_state()
    vcode = (val.get("code") or {}).get("supply_py_sha256")
    man = {"run": run_tag, "origin": str(origin.date()), "info_date": str(R.origin.date()),
           "base_session": str(R.base.date()), "backdated_replay": R.backdated, "asof_ny": asof,
           "model_version": version,
           "horizon_rule": "horizon_sessions = NYSE sessions after base_session (the file origin t0) up to exit_day",
           "forecasts_not_written_exit_passed": R.dropped,
           "engine": ENGINE, "fit_end": str(FIT_END.date()), "estimation_cutoff": str(_fit_end(origin).date()),
           "point_in_time": "inputs public on or before the origin (the information date): TrendForce pub date, "
                            "fixings month-end, KCS/MOTIE release dates, MOPS deadline or page date, SEC filed date, "
                            "FRED < origin, Silicon Data/Ornn readings dated before the origin, prediction-market quotes "
                            "fetched before the run, by the origin's NY date and < 6 h old; filters are by date, not "
                            "time, and caches keep only the latest vintage, so a back-dated run is a replay "
                            "(backdated_replay;no_score, no market values)",
           "rows": int(len(df)), "refresh": refresh,
           "code": code, "validation_code_sha256": vcode,
           "validation_code_matches": bool(vcode and vcode == code["supply_py_sha256"]),
           "inputs": _inputs_state(), "timings_s": timings,
           "runtime_s": round(time.time() - _T0, 1), "errors": errors, "diagnostics": _jsonable(diag),
           "validation_file": str(VALID.relative_to(ROOT)) if VALID.exists() else None,
           "validation_built_utc": val.get("built_utc"), "coverage_summary": validation_summary(val) if val else None,
           "maps_evidence": EVIDENCE, "release_calendar": RELEASE,
           "csv_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    Path(str(out) + ".manifest.json").write_text(json.dumps(_jsonable(man), indent=1, default=str))
    log(f"wrote {out} ({len(df)} rows) and manifest; total {time.time() - _T0:.1f} s")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Supply-chain nowcasts with error bars (edge ask 4)")
    ap.add_argument("--origin", help="forecast origin YYYY-MM-DD")
    ap.add_argument("--run", choices=["am", "pm"], default="am")
    ap.add_argument("--out", help="output CSV path")
    ap.add_argument("--refresh", choices=["auto", "never", "force"], default="auto")
    ap.add_argument("--base-session", default=None,
                    help="YYYY-MM-DD session horizons count from (default: edgerun's t0 for --run at the origin)")
    ap.add_argument("--validate", action="store_true", help="rolling-origin evaluation -> results/supply_validation.json")
    a = ap.parse_args(argv)
    origin = pd.Timestamp(a.origin) if a.origin else pd.Timestamp.now(tz=NY).normalize().tz_localize(None)
    if a.validate:
        v = validate_all(origin)
        RESULTS.mkdir(parents=True, exist_ok=True)
        VALID.write_text(json.dumps(v, indent=1, default=str))
        log(f"wrote {VALID} ({v.get('runtime_s')} s)")
        print(json.dumps(validation_summary(v), indent=1))
        return 0
    if not a.out:
        ap.error("--out is required unless --validate")
    run(origin, a.run, Path(a.out), a.refresh, pd.Timestamp(a.base_session) if a.base_session else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
