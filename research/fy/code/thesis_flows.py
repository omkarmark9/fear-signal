"""T1 of the AI-thesis track: the leg map of the AI build-out and the investor-flow descriptives.

Research only: nothing here places, routes, reviews, approves or cancels an order, and nothing here reads a
leveraged fund. Every number is a price/volume DESCRIPTIVE of stocks and unleveraged ETFs, or arithmetic on the
sourced fundamentals in INPUTS/DERIVED (each with its link and date).

Run with the edge venv in isolated mode from anywhere:

    PY="/home/user/.venv-edge/bin/python -I"
    $PY research/fy/code/thesis_flows.py download            # Yahoo daily bars -> data/raw/thesis/prices/*.parquet
    $PY research/fy/code/thesis_flows.py download --refresh  # re-download everything (or --only SYM ...)
    $PY research/fy/code/thesis_flows.py shortint            # Yahoo short-interest fields -> data/raw/thesis/
    $PY research/fy/code/thesis_flows.py compute             # -> research/fy/results/thesis_flows_*.csv

Hygiene (research/fy runs a pre-registered leveraged-fund study; HOLDOUT = 2019-01-02 .. 2026-11-27):
  * No return of any leveraged fund and no return of any trading rule (entries, exits, sizing) is computed here.
    Baskets are cross-sectional medians/means of member descriptives, never a rebalanced portfolio.
  * Every row carries `holdout_informed`: True when any price used lies inside 2019-01-02 .. 2026-11-27.
    The live window (closes after 2026-11-27, anchored on the 2026-11-27 close) is the clean one; data before 2019
    (the 1997-2003 telecom analog) is clean too.
  * The anchor of each "leg episode" is the trough of its relative line inside a stated search window. That is an
    ex-post choice made for description only; it is not a signal and must not be read as one.

Outputs (research/fy/results/):
  thesis_flows_members.csv        leg membership, sub-leg, currency, in repo universe or extension (+ why)
  thesis_flows_rs.csv             per name: log return and log relative strength vs SMH and QQQ, 8 windows
  thesis_flows_leg_rs.csv         per leg and window: median / mean relative strength, n, share beating SMH
  thesis_flows_breadth.csv        per name: distance to 52-week high, vs 50/200-day averages, volume vs 50-day avg
  thesis_flows_leg_breadth.csv    per leg: breadth counts and median volume ratios
  thesis_flows_leader_monthly.csv per calendar month 2023-01..2026-12: each leg's median relative return vs SMH
  thesis_flows_stage.csv          leg episodes aligned at their relative-line trough: path at +k months, peak, now
  thesis_flows_analog2000.csv     1997-2003 telecom build-out: peak date and drawdown by leg (clean, pre-2019)
  thesis_flows_sourced.csv        sourced fundamentals and the ratios computed from them (shares, growth rates)
  thesis_flows_short_interest.csv exchange-reported short interest (Yahoo fields), latest and prior settlement
  thesis_flows_leader_quarterly.csv per quarter: top-3 legs by summed monthly median return vs SMH, optics' rank
  thesis_flows_analyst.csv        Robinhood consensus snapshot: counts, targets, implied upside vs the AS_OF close
  thesis_flows_13f.csv            Quiver 13F filer counts (increased/new vs decreased/closed), buyer/seller ratio
  thesis_flows_live_1217.csv      live window extended to the 2026-12-17 official close (Robinhood), US names
  thesis_flows_vol.csv            realized volatility per name/leg and the (L+1)sigma^2/2 hurdle for L = 2, 3
  thesis_flows_manifest.csv       as-of date, stale series, row counts and sha256 of every input parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent                       # research/fy/code
ROOT = HERE.parents[2]                                       # repository root
if str(ROOT / "src") not in sys.path:                        # -I drops the script dir; read-only universe import
    sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw" / "thesis"                       # git-ignored (data/raw/)
PRICES = RAW / "prices"
RESULTS = ROOT / "research" / "fy" / "results"

AS_OF = pd.Timestamp("2026-12-16")       # default: last session with complete closes in BOTH Yahoo and Robinhood
                                         # at 00:30 ET on 2026-12-18 (31 names lacked a 12-17 close); --as-of overrides
HO_START, HO_END = pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27")
LIVE_ANCHOR = HO_END                     # live window = closes after the 2026-11-27 close
START_MODERN = "2021-01-01"
START_ANALOG = "1996-01-01"
UA_SLEEP = 1.5                           # seconds between Yahoo batches

# ---------------------------------------------------------------------------------------------------------------
# Legs. Each ticker has ONE primary leg for basket math; secondary exposures are noted in `note`.
# ccy: trading currency (converted to USD with Yahoo FX before any cross-market comparison).
# ---------------------------------------------------------------------------------------------------------------
LEGS: dict[str, list[tuple[str, str, str, str]]] = {
    # leg: [(ticker, sub-leg, ccy, note)]
    "accelerators": [
        ("NVDA", "GPU", "USD", "also networking (Spectrum-X, NVLink, InfiniBand)"),
        ("AMD", "GPU", "USD", ""),
        ("AVGO", "custom ASIC", "USD", "XPU ~75% of AI revenue in FQ4-26; also Tomahawk/Jericho switching, DSPs"),
        ("ARM", "IP", "USD", ""),
        ("3661.TW", "custom ASIC design", "TWD", "Alchip; extension (custom-ASIC design services)"),
        ("3443.TW", "custom ASIC design", "TWD", "Global Unichip; extension (custom-ASIC design services)"),
    ],
    "memory": [
        ("MU", "DRAM/HBM", "USD", ""),
        ("000660.KS", "DRAM/HBM", "KRW", "SK hynix; extension (HBM leader)"),
        ("005930.KS", "DRAM/HBM", "KRW", "Samsung Electronics; extension"),
        ("SNDK", "NAND", "USD", "trades from 2025-02-24"),
        ("WDC", "HDD", "USD", ""),
        ("STX", "HDD", "USD", ""),
        ("285A.T", "NAND", "JPY", "Kioxia; extension; trades from 2024-12-18"),
    ],
    "networking_switch": [
        ("ANET", "switching", "USD", ""),
        ("CSCO", "switching", "USD", "also optics (Acacia)"),
        ("CLS", "switching ODM", "USD", "white-box switches/ODM for hyperscalers"),
        ("2345.TW", "switching ODM", "TWD", "Accton; extension (white-box AI switches)"),
    ],
    "networking_silicon": [
        ("MRVL", "SerDes/DSP + custom ASIC", "USD", "agreed 2026-11-02 to buy LITE (all stock)"),
        ("CRDO", "SerDes/AEC/DSP", "USD", "extension of networking_optics (high-speed connectivity)"),
        ("ALAB", "retimers/switch fabric", "USD", "extension of networking_optics (scale-up connectivity)"),
        ("MTSI", "analog/optical drivers", "USD", ""),
        ("SMTC", "optical/copper signal integrity", "USD", ""),
    ],
    "optics": [
        ("LITE", "lasers/transceivers", "USD", "being acquired by MRVL (4.5 MRVL/LITE), trades with MRVL since 11-02"),
        ("COHR", "lasers/transceivers", "USD", ""),
        ("FN", "transceiver contract mfg", "USD", ""),
        ("AAOI", "transceivers", "USD", ""),
        ("300308.SZ", "transceivers", "CNY", "Zhongji Innolight; extension (largest AI transceiver vendor)"),
        ("300502.SZ", "transceivers", "CNY", "Eoptolink; extension"),
        ("300394.SZ", "optical components", "CNY", "TFC Optical; extension (passive/optical engines)"),
        ("AXTI", "InP substrates", "USD", "extension (indium-phosphide substrate supply)"),
    ],
    "optics_coherent_dci": [
        ("CIEN", "coherent/DCI", "USD", ""),
        ("NOK", "coherent/IP (Infinera)", "USD", "extension (owns Infinera since 2025)"),
    ],
    "fiber_connectivity": [
        ("GLW", "fiber/cable", "USD", ""),
        ("APH", "connectors/cable", "USD", ""),
        ("5803.T", "fiber/cable", "JPY", "Fujikura; extension (AI data-centre fiber)"),
        ("5801.T", "fiber/cable", "JPY", "Furukawa Electric; extension"),
        ("5802.T", "fiber/cable", "JPY", "Sumitomo Electric; extension"),
    ],
    "servers_odm": [
        ("SMCI", "servers", "USD", ""),
        ("DELL", "servers", "USD", ""),
        ("HPE", "servers", "USD", ""),
        ("JBL", "EMS", "USD", ""),
        ("FLEX", "EMS", "USD", ""),
        ("2317.TW", "ODM", "TWD", "Hon Hai; extension (largest AI-rack ODM)"),
        ("2382.TW", "ODM", "TWD", "Quanta; extension"),
        ("6669.TW", "ODM", "TWD", "Wiwynn; extension"),
    ],
    "power_cooling": [
        ("VRT", "cooling/power", "USD", ""), ("ETN", "electrical", "USD", ""), ("GEV", "turbines/grid", "USD", ""),
        ("PWR", "grid build", "USD", ""), ("NVT", "electrical", "USD", ""), ("MOD", "cooling", "USD", ""),
        ("CEG", "generation", "USD", ""), ("VST", "generation", "USD", ""), ("TLN", "generation", "USD", ""),
        ("NRG", "generation", "USD", ""), ("BE", "fuel cells", "USD", ""), ("POWL", "electrical", "USD", ""),
        ("EME", "construction", "USD", ""), ("FIX", "construction", "USD", ""), ("STRL", "construction", "USD", ""),
    ],
    "neocloud_dc": [
        ("CRWV", "neocloud", "USD", "trades from 2025-03-28"), ("NBIS", "neocloud", "USD", ""),
        ("APLD", "DC developer", "USD", ""), ("EQIX", "colocation", "USD", ""), ("DLR", "colocation", "USD", ""),
        ("IREN", "neocloud (ex-miner)", "USD", "extension (AI cloud contracts 2025-26)"),
        ("CIFR", "DC developer (ex-miner)", "USD", "extension (HPC leases 2025-26)"),
        ("ORCL", "AI cloud (OCI)", "USD", "repo segment: platforms"),
    ],
    "foundry_semicap": [
        ("TSM", "foundry/CoWoS", "USD", ""), ("ASML", "semicap", "USD", ""), ("AMAT", "semicap", "USD", ""),
        ("LRCX", "semicap", "USD", ""), ("KLAC", "semicap", "USD", ""), ("AMKR", "packaging", "USD", ""),
    ],
    "hyperscalers": [
        ("MSFT", "platform", "USD", ""), ("GOOGL", "platform", "USD", ""), ("AMZN", "platform", "USD", ""),
        ("META", "platform", "USD", ""),
    ],
    "software": [
        ("PLTR", "software", "USD", ""), ("NOW", "software", "USD", ""), ("CRM", "software", "USD", ""),
        ("ADBE", "software", "USD", ""), ("SNOW", "software", "USD", ""), ("DDOG", "software", "USD", ""),
        ("MDB", "software", "USD", ""), ("NET", "software", "USD", ""), ("CRWD", "software", "USD", ""),
        ("WDAY", "software", "USD", ""),
    ],
}
BENCH = ["SMH", "QQQ", "SPY", "SOXX", "IGV", "XLU"]
FX = {"KRW": "KRW=X", "CNY": "CNY=X", "TWD": "TWD=X", "JPY": "JPY=X"}   # local currency per USD

# 1997-2003 telecom/internet build-out (all clean: before the holdout). Survivors only (Yahoo drops delisted names
# such as Nortel, Lucent, JDS Uniphase's old ticker is served as VIAV, Sycamore, Corvis), so this is a lower bound
# on how violent the late legs were.
ANALOG_2000: dict[str, list[str]] = {
    "semis": ["INTC", "TXN", "AMAT", "KLAC", "LRCX", "MU", "^SOX"],
    "pcs_servers_storage": ["AAPL", "HPQ", "IBM"],
    "software": ["MSFT", "ORCL", "ADBE"],
    "networking": ["CSCO", "JNPR"],
    "optics_telecom_equipment": ["CIEN", "GLW", "VIAV", "NOK", "ERIC"],
    "carriers": ["T", "VZ"],
    "benchmark": ["^IXIC", "^GSPC"],
}

WINDOWS = [  # (name, kind, value)
    ("live_since_2026-11-27", "date", "2026-11-27"),
    ("1m", "sessions", 21),
    ("3m", "sessions", 63),
    ("6m", "sessions", 126),
    ("ytd_2026", "date", "2025-12-31"),
    ("12m", "sessions", 252),
    ("since_2025-01-01", "date", "2024-12-31"),
    ("since_2023-01-01", "date", "2022-12-30"),
]

# Leg episodes for the same-stage comparison: (episode, members, anchor search window start, end, benchmark).
EPISODES = [
    ("gpu_2023", ["NVDA"], "2022-06-01", "2023-06-30"),
    ("gpu_2023_basket", ["NVDA", "AMD", "SMCI"], "2022-06-01", "2023-06-30"),
    ("networking_2024", ["ANET", "AVGO", "MRVL", "CRDO", "CLS"], "2023-06-01", "2024-06-30"),
    ("power_2024", ["VRT", "VST", "CEG", "ETN", "PWR"], "2023-06-01", "2024-06-30"),
    ("memory_2025", ["MU", "000660.KS", "005930.KS", "WDC", "STX"], "2024-10-01", "2025-10-31"),
    ("optics_2025_26", ["LITE", "COHR", "FN", "AAOI", "300308.SZ", "300502.SZ", "CIEN", "GLW"],
     "2024-10-01", "2025-10-31"),
    ("optics_core_transceivers", ["LITE", "COHR", "FN", "AAOI", "300308.SZ", "300502.SZ"], "2024-10-01", "2025-10-31"),
]


# ---------------------------------------------------------------------------------------------------------------
# Sourced fundamentals (each value transcribed from the linked document; the script only does arithmetic on them).
# `status`: "primary" = company filing/press release or the tracker's own page; "secondary" = news coverage of it;
# "unverified" = page blocked or ambiguous, kept only with that label. Price-based third-party numbers that span the
# holdout carry holdout_informed=True.
# ---------------------------------------------------------------------------------------------------------------
U = {
    "lc_oct": "https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026",
    "lc_mar": "https://www.lightwaveonline.com/home/article/55362899/ai-scale-up-raises-the-stakes-for-transceivers-and-cpo-adoption",
    "lc_sep": "https://www.lightcounting.com/newsletter/en/september-2026-ethernet-optics-372",
    "tf_nov": "https://www.trendforce.com/presscenter/news/20261102-13291.html",
    "tf_oct": "https://www.trendforce.com/presscenter/news/20261014-13269.html",
    "tf_bul": "https://www.trendforce.com/research/download/RP261015UU",
    "cignal": "https://cignal.ai/2026/06/datacom-optical-component-revenue-doubles-to-7-7-billion-in-1q26/",
    "dello_capex": "https://econotimes.com/Dell-Oro-Says-Global-Data-Center-Capex-Rose-95-in-3Q-2026-1785218",
    "dello_sw": "https://www.delloro.com/newsroom/ai-back-end-switch-sales-to-approach-1-trillion-over-the-next-five-years/",
    "bi_capex": "https://finance.yahoo.com/technology/ai/articles/ai-hyperscalers-expected-finish-spending-081101595.html",
    "nvda_q3fy27": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000088/q3fy27pr.htm",
    "nvda_cfo": "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000088/q3fy27cfocommentary.htm",
    "nvda_q3fy26": "https://www.fool.com/earnings/call-transcripts/2025/11/19/nvidia-nvda-q3-2026-earnings-call-transcript/",
    "nvda_q2fy27": "https://www.fool.com/earnings/call-transcripts/2026/08/31/nvidia-nvda-q2-2027-earnings-call-transcript/",
    "nextplat": "https://www.nextplatform.com/compute/2026-11-18/nvidia-breaks-revenue-and-profit-records-and-will-keep-doing-it/5310669",
    "sdx": "https://www.sdxcentral.com/news/colette-kress-keeps-nvidia-rolling-in-the-deep-networking-waters-without-jensen/",
    "avgo": "https://www.cnbc.com/2026/12/09/broadcom-avgo-q4-2026-earnings-report.html",
    "anet": "https://www.marketbeat.com/instant-alerts/event-arista-networks-sees-ai-revenue-doubling-to-7-billion-in-2027-2026-12-07/",
    "mrvl": "https://investor.marvell.com/_assets/_ac63ce90d1ff746d1c2ef175708539b7/marvell/news/2026-12-01_Marvell_Technology_Inc_Reports_Third_Quarter_of_1045.pdf",
    "mrvl_lite": "https://investor.marvell.com/news-events/press-releases/detail/1040/marvell-and-lumentum-to-combine-creating-a-category-leader-in-ai-connectivity",
    "crdo": "https://investors.credosemi.com/news-events/news/news-details/2026/Credo-Technology-Group-Holding-Ltd-Reports-Second-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx",
    "lite": "https://www.sec.gov/Archives/edgar/data/1633978/000162828026068655/lite_ex991xq1fy27.htm",
    "cohr": "https://www.benzinga.com/news/26/11/62899438/coherent-q1-2027-earnings-call-transcript",
    "cohr_tikr": "https://www.tikr.com/blog/coherent-rises-2-on-bofa-upgrade-as-ceo-says-2027-is-basically-completely-booked-out",
    "cien": "https://www.sec.gov/Archives/edgar/data/0000936395/000162828026078279/ex9912026q4earningspressre.htm",
    "mu": "https://www.stocktitan.net/news/MU/micron-technology-inc-reports-record-results-for-the-first-quarter-qjlfmydl3gzl.html",
    "innolight": "https://www.digitimes.com/news/a20261104PD232/2026-demand-profit-communications-revenue.html",
    "eoptolink": "https://www.scmp.com/tech/tech-trends/article/3372672/chinas-optical-suppliers-extend-sell-fears-slower-ai-growth-trump-upbeat-earnings",
    "uw_smh": "https://unusualwhales.com/news/smh-vaneck-semiconductor-etf-outsized-outflow-2026-12-07",
    "etfiq": "https://www.benzinga.com/etfs/sector-etfs/26/12/64243134/sp-500s-4-month-slide-sparks-a-safety-rush-but-semiconductor-etfs-have-a-different-story-to-tell",
    "fms": "https://investinglive.com/stocks/bofa-fund-manager-survey-hedge-funds-have-capitulated-but-everyone-else-is-all-in/",
    "trefis": "https://www.trefis.com/stock/smh/articles/632620/smh-or-soxx-after-35-38-drops-different-bets/2026-12-10",
    "wallst_0623": "https://247wallst.com/investing/2026/06/23/applied-optoelectronics-plunges-13-coherent-drops-9-lumentum-falls-8-has-an-optics-valuation-reckoning-begun/",
    "jdsu_sdl": "https://www.sec.gov/Archives/edgar/data/0000934741/000095014900001472/e425.txt",
    "rhk": "https://www.lightwaveonline.com/business/market-research/article/16648101/north-american-service-provider-capital-expenditures-to-rebound-in-2003",
}


def _i(id_, what, value, unit, date, src, status="primary", ho=False):
    return {"id": id_, "what": what, "value": value, "unit": unit, "date": date, "source": U.get(src, src),
            "status": status, "holdout_informed": ho}


INPUTS: list[dict] = [
    # --- (a) spending flows: trackers --------------------------------------------------------------------------
    _i("lc_eth_growth_2025", "LightCounting: Ethernet optical transceiver sales growth 2025 (approx.)", 0.90,
       "fraction YoY", "2026-10-08", "lc_oct", "secondary"),
    _i("lc_eth_growth_2026", "LightCounting: Ethernet optical transceiver sales growth 2026 (forecast, peak year)",
       1.20, "fraction YoY", "2026-10-08", "lc_oct", "secondary"),
    _i("lc_eth_growth_2027", "LightCounting: Ethernet optical transceiver sales growth 2027 ('Soft Landing', "
       "assumes +50% cloud capex in 2027)", 0.76, "fraction YoY", "2026-10-08", "lc_oct", "secondary"),
    _i("lc_optics_share_capex_2025", "LightCounting: optics sales to top-5 cloud cos as share of their capex, 2025",
       0.027, "fraction", "2026-03-10", "lc_mar", "secondary"),
    _i("lc_optics_share_capex_2026", "LightCounting: same, 2026 (forecast)", 0.031, "fraction", "2026-03-10",
       "lc_mar", "secondary"),
    _i("lc_optics_share_capex_2031", "LightCounting: same, 2031 (forecast)", 0.041, "fraction", "2026-03-10",
       "lc_mar", "secondary"),
    _i("tf_ai_net_2024", "TrendForce: AI networking & interconnect revenue 2024", 37.9, "$B", "2026-11-02", "tf_nov"),
    _i("tf_ai_net_2027", "TrendForce: AI networking & interconnect revenue 2027 (forecast)", 279.8, "$B",
       "2026-11-02", "tf_nov"),
    _i("tf_switch_2027", "TrendForce: AI switch revenue 2027 (forecast)", 105.0, "$B", "2026-11-02", "tf_nov"),
    _i("tf_nic_2027", "TrendForce: NIC/DPU revenue 2027 (forecast)", 57.4, "$B", "2026-11-02", "tf_nov"),
    _i("tf_plug_2027", "TrendForce: pluggable optical transceiver revenue 2027 (forecast)", 84.1, "$B",
       "2026-11-02", "tf_nov"),
    _i("tf_plug_yoy_2027", "TrendForce: pluggable transceiver revenue growth 2027", 0.76, "fraction YoY",
       "2026-11-02", "tf_nov"),
    _i("tf_1p6t_share_2027", "TrendForce: 1.6T share of pluggable transceiver revenue 2027", 0.56, "fraction",
       "2026-11-02", "tf_nov"),
    _i("tf_scaleup_share_2024", "TrendForce: scale-up share of AI networking & interconnect revenue 2024", 0.11,
       "fraction", "2026-11-02", "tf_nov"),
    _i("tf_scaleup_share_2027", "TrendForce: scale-up share of AI networking & interconnect revenue 2027", 0.24,
       "fraction", "2026-11-02", "tf_nov"),
    _i("tf_csp9_capex_2026", "TrendForce: capex of 9 leading CSPs 2026 (forecast, +106% YoY)", 957.0, "$B",
       "2026-10-14", "tf_oct"),
    _i("tf_csp9_capex_2027", "TrendForce: capex of 9 leading CSPs 2027 ('surpass', +60% YoY)", 1500.0,
       "$B (lower bound)", "2026-10-14", "tf_oct"),
    _i("tf_ai_server_2026", "TrendForce: AI server market revenue 2026", 479.0, "$B", "2026-10-14", "tf_oct"),
    _i("tf_net_share_capex_2027_bulletin", "TrendForce bulletin: AI networking value as share of 9 CSPs' capex 2027",
       0.18, "fraction", "2026-10-15", "tf_bul", "unverified"),
    _i("cignal_optcomp_1q26", "Cignal AI: datacom optical component revenue 1Q26 (more than doubled YoY)", 7.7, "$B",
       "2026-06-18", "cignal"),
    _i("cignal_400g_growth_1q26", "Cignal AI: 400G+ module growth 1Q26", 1.45, "fraction YoY", "2026-06-18", "cignal"),
    _i("cignal_1p6t_units_2026", "Cignal AI: 1.6T module units 2026 (more than)", 10.0, "M units", "2026-06-18",
       "cignal"),
    _i("dello_dc_capex_yoy_3q26", "Dell'Oro: worldwide data-centre capex growth 3Q26", 0.95, "fraction YoY",
       "2026-12-10", "dello_capex", "secondary"),
    _i("dello_dc_capex_yoy_2q26", "Dell'Oro: worldwide data-centre capex growth 2Q26", 0.92, "fraction YoY",
       "2026-12-10", "dello_capex", "secondary"),
    _i("dello_ai_switch_2026_30", "Dell'Oro: AI back-end switch spending, cumulative 2026-2030 (approaches)",
       1000.0, "$B", "2026-07", "dello_sw"),
    _i("capex_2026_low", "Business Insider: 2026 capex of AMZN, GOOGL, META, MSFT, SpaceX (low)", 803.0, "$B",
       "2026-10-30", "bi_capex", "secondary"),
    _i("capex_2026_high", "Business Insider: same (high)", 828.0, "$B", "2026-10-30", "bi_capex", "secondary"),
    _i("nvda_top5_capex_2026", "NVIDIA Q2 FY27 call: top-5 hyperscaler capex 2026 (approx.)", 800.0, "$B",
       "2026-08-26", "nvda_q2fy27", "secondary"),
    _i("nvda_top5_capex_2027", "NVIDIA Q2 FY27 call: top-5 hyperscaler capex 2027 (approx.)", 1300.0, "$B",
       "2026-08-26", "nvda_q2fy27", "secondary"),
    # --- (a) spending flows: companies --------------------------------------------------------------------------
    _i("nvda_net_q3fy26", "NVIDIA networking revenue, quarter to Oct-2025 (Q3 FY26)", 8.2, "$B", "2025-11-19",
       "nvda_q3fy26", "secondary"),
    _i("nvda_dc_q3fy26", "NVIDIA data-centre revenue Q3 FY26", 51.2, "$B", "2025-11-19", "nvda_q3fy26", "secondary"),
    _i("nvda_dc_q3fy27", "NVIDIA data-centre revenue Q3 FY27 (to 2026-10-25; +110% YoY, +21% QoQ)", 107.6, "$B",
       "2026-11-17", "nvda_cfo"),
    _i("nvda_rev_q3fy27", "NVIDIA revenue Q3 FY27", 115.8, "$B", "2026-11-17", "nvda_q3fy27"),
    _i("nvda_q4fy27_guide", "NVIDIA revenue outlook Q4 FY27 (+/-3%)", 130.0, "$B", "2026-11-17", "nvda_cfo"),
    _i("nvda_net_q3fy27", "NVIDIA networking revenue Q3 FY27 ('more than $21B'; not in the SEC exhibits)", 21.0,
       "$B (lower bound)", "2026-11-18", "nextplat", "unverified"),
    _i("avgo_rev_q4fy26", "Broadcom revenue Q4 FY26", 35.44, "$B", "2026-12-09", "avgo", "secondary"),
    _i("avgo_ai_q4fy26", "Broadcom AI semiconductor revenue Q4 FY26 (+245% YoY)", 22.3, "$B", "2026-12-09", "avgo",
       "secondary"),
    _i("avgo_ai_q1fy27_guide", "Broadcom AI revenue guide Q1 FY27", 26.0, "$B", "2026-12-09", "avgo", "secondary"),
    _i("avgo_ai_fy27_guide", "Broadcom AI revenue guide FY27 (raised)", 125.0, "$B", "2026-12-09", "avgo",
       "secondary"),
    _i("avgo_ai_fy27_guide_prior", "Broadcom AI revenue guide FY27 (prior)", 115.0, "$B", "2026-12-09", "avgo",
       "secondary"),
    _i("anet_ai_2026", "Arista AI networking revenue 2026 (approx.)", 3.5, "$B", "2026-12-07", "anet", "secondary"),
    _i("anet_ai_2027", "Arista AI networking revenue 2027 (approx., guide)", 7.0, "$B", "2026-12-07", "anet",
       "secondary"),
    _i("anet_growth_2027_mid", "Arista total revenue growth guide 2027 (38-40%, midpoint)", 0.39, "fraction YoY",
       "2026-12-07", "anet", "secondary"),
    _i("anet_net_share_gw", "Arista CFO: networking share of the cost of a GW AI build-out (approx.)", 0.05,
       "fraction", "2026-12-07", "anet", "secondary"),
    _i("mrvl_rev_fq3_27", "Marvell revenue FQ3 FY27 (+52% YoY)", 3.155, "$B", "2026-12-01", "mrvl"),
    _i("mrvl_dc_fq3_27", "Marvell data-centre revenue FQ3 FY27 (+75% YoY)", 2.6504, "$B", "2026-12-01", "mrvl"),
    _i("mrvl_guide_fq4_27", "Marvell revenue guide FQ4 FY27", 3.9, "$B", "2026-12-01", "mrvl"),
    _i("crdo_rev_fq2_27", "Credo revenue FQ2 FY27", 540.2, "$M", "2026-12-01", "crdo"),
    _i("crdo_guide_fq3_27", "Credo revenue guide FQ3 FY27 (645-655, midpoint)", 650.0, "$M", "2026-12-01", "crdo"),
    _i("lite_rev_fq1_27", "Lumentum revenue FQ1 FY27 (+136.5% YoY, +25.5% QoQ)", 1262.6, "$M", "2026-11-02", "lite"),
    _i("lite_rev_yoy_fq1_27", "Lumentum revenue growth FQ1 FY27", 1.365, "fraction YoY", "2026-11-02", "lite"),
    _i("lite_guide_fq2_27", "Lumentum revenue guide FQ2 FY27 (1,575-1,625, midpoint)", 1600.0, "$M", "2026-11-02",
       "lite"),
    _i("cohr_rev_fq1_27", "Coherent revenue FQ1 FY27 (+50% YoY)", 2.37, "$B", "2026-11", "cohr", "secondary"),
    _i("cohr_dc_fq1_27", "Coherent Datacenter & Communications revenue FQ1 FY27 (+79% YoY)", 1952.0, "$M", "2026-11",
       "cohr", "secondary"),
    _i("cohr_dc_yoy_fq1_27", "Coherent Datacenter & Communications growth FQ1 FY27", 0.79, "fraction YoY", "2026-11",
       "cohr", "secondary"),
    _i("cohr_capex_q", "Coherent capex, latest quarter", 776.0, "$M", "2026-12-15", "cohr_tikr", "secondary"),
    _i("cien_rev_fy26", "Ciena revenue FY26 (+36%)", 6.47, "$B", "2026-12-10", "cien"),
    _i("cien_guide_fy27", "Ciena revenue guide FY27 (+/-0.2)", 8.6, "$B", "2026-12-10", "cien"),
    _i("cien_optical_fy26", "Ciena Optical Networking revenue FY26", 4612.4, "$M", "2026-12-10", "cien"),
    _i("mu_rev_fq1_27", "Micron revenue FQ1 FY27 (reported after the 2026-12-17 close)", 63.61, "$B", "2026-12-17",
       "mu"),
    _i("mu_rev_fq1_26", "Micron revenue FQ1 FY26 (year-ago quarter)", 13.64, "$B", "2026-12-17", "mu"),
    _i("mu_guide_fq2_27", "Micron revenue guide FQ2 FY27 (+/-1.5)", 68.0, "$B", "2026-12-17", "mu"),
    _i("innolight_rev_3q26", "Zhongji Innolight revenue 3Q26 (+172% YoY)", 27.77, "RMB B", "2026-11-04", "innolight",
       "secondary"),
    _i("innolight_rev_yoy_3q26", "Zhongji Innolight revenue growth 3Q26", 1.72, "fraction YoY", "2026-11-04",
       "innolight", "secondary"),
    _i("eoptolink_rev_3q26", "Eoptolink revenue 3Q26 (+80.3% YoY)", 10.94, "RMB B", "2026-11 (page 403)",
       "eoptolink", "unverified"),
    _i("eoptolink_rev_qoq_3q26", "Eoptolink revenue change 3Q26 vs 2Q26", -0.13, "fraction QoQ",
       "2026-11 (page 403)", "eoptolink", "unverified"),
    # --- (b) investor flows -------------------------------------------------------------------------------------
    _i("smh_outflow_1202", "SMH net outflow on 2026-12-02", 2.76, "$B", "2026-12-07", "uw_smh", "secondary"),
    _i("smh_aum_1207", "SMH assets", 55.89, "$B", "2026-12-07", "uw_smh", "secondary"),
    _i("smh_typical_flow", "SMH typical daily flow (absolute)", 0.5892, "$B", "2026-12-07", "uw_smh", "secondary"),
    _i("smh_flow_3m", "SMH net flow, trailing 3 months", 2.98, "$B", "2026-12-07", "uw_smh", "secondary"),
    _i("soxx_inflow_wk1211", "SOXX net inflow, week to 2026-12-11 (ETFIQ)", 2.28, "$B", "2026-12", "etfiq",
       "unverified"),
    _i("smh_inflow_wk1211", "SMH net inflow, week to 2026-12-11 (ETFIQ)", 0.836, "$B", "2026-12", "etfiq",
       "unverified"),
    _i("fms_semis_crowded_dec", "BofA FMS Dec-2026: 'long semis' named most crowded trade", 0.24, "share",
       "2026-12-15", "fms", "secondary"),
    _i("fms_semis_crowded_nov", "BofA FMS Nov-2026: same", 0.39, "share", "2026-12-15", "fms", "secondary"),
    _i("fms_capex_cut_dec", "BofA FMS Dec-2026: expect a hyperscaler capex cut within 6 months", 0.56, "share",
       "2026-12-15", "fms", "secondary"),
    _i("fms_capex_cut_oct", "BofA FMS Oct-2026: same", 0.30, "share", "2026-12-15", "fms", "secondary"),
    _i("trefis_smh_dd", "Trefis: SMH drawdown from the 2026-06-22 high to the 2026-12-09 close", -0.349, "fraction",
       "2026-12-10", "trefis", "secondary", ho=True),
    _i("trefis_soxx_dd", "Trefis: SOXX drawdown, same dates", -0.379, "fraction", "2026-12-10", "trefis", "secondary",
       ho=True),
    _i("optics_ytd_aaoi_0623", "24/7 Wall St: AAOI YTD return at 2026-06-23", 3.36, "fraction", "2026-06-23",
       "wallst_0623", "secondary", ho=True),
    _i("optics_pe_lite_0623", "24/7 Wall St: LITE P/E at 2026-06-23", 146.0, "x", "2026-06-23", "wallst_0623",
       "secondary", ho=True),
    _i("optics_pe_cohr_0623", "24/7 Wall St: COHR P/E at 2026-06-23", 189.0, "x", "2026-06-23", "wallst_0623",
       "secondary", ho=True),
    # --- deals and the 2000 analog ------------------------------------------------------------------------------
    _i("mrvl_lite_ev", "Marvell-Lumentum all-stock combination: implied LITE enterprise value", 115.0, "$B",
       "2026-11-02", "mrvl_lite"),
    _i("mrvl_lite_ratio", "Marvell-Lumentum exchange ratio (MRVL shares per LITE share)", 4.5, "shares",
       "2026-11-02", "mrvl_lite"),
    _i("mrvl_lite_premium", "Marvell-Lumentum premium to the unaffected 2026-10-28 price", 0.239, "fraction",
       "2026-11-02", "mrvl_lite"),
    _i("jdsu_sdl_value", "JDS Uniphase-SDL all-stock deal value (announced 2000-07-10, closed 2001-02-13)", 41.0,
       "$B", "2000-07-10", "jdsu_sdl"),
    _i("rhk_capex_2000", "RHK: North American service-provider capex 2000", 92.0, "$B", "2002-02-01", "rhk",
       "secondary"),
    _i("rhk_capex_2001", "RHK: same, 2001", 66.0, "$B", "2002-02-01", "rhk", "secondary"),
    _i("rhk_capex_2002", "RHK: same, 2002 (forecast)", 53.0, "$B", "2002-02-01", "rhk", "secondary"),
]

DERIVED: list[dict] = [  # (id, what, formula over input ids, unit)
    {"id": "nvda_net_share_dc_q3fy26", "what": "NVIDIA networking share of data-centre revenue, Q3 FY26",
     "formula": "nvda_net_q3fy26 / nvda_dc_q3fy26", "unit": "fraction"},
    {"id": "nvda_net_share_dc_q3fy27", "what": "NVIDIA networking share of DC revenue, Q3 FY27 (lower bound; "
     "numerator unverified)", "formula": "nvda_net_q3fy27 / nvda_dc_q3fy27", "unit": "fraction"},
    {"id": "nvda_net_yoy_q3fy27", "what": "NVIDIA networking growth Q3 FY27 (lower bound; numerator unverified)",
     "formula": "nvda_net_q3fy27 / nvda_net_q3fy26 - 1", "unit": "fraction YoY"},
    {"id": "nvda_dc_yoy_q3fy27", "what": "NVIDIA DC growth Q3 FY27 (check vs reported +110%)",
     "formula": "nvda_dc_q3fy27 / nvda_dc_q3fy26 - 1", "unit": "fraction YoY"},
    {"id": "tf_ai_net_cagr_24_27", "what": "TrendForce AI networking CAGR 2024-2027 (check vs reported 95%)",
     "formula": "(tf_ai_net_2027 / tf_ai_net_2024) ** (1 / 3) - 1", "unit": "fraction/yr"},
    {"id": "tf_ai_net_share_csp9_2027", "what": "AI networking 2027 / 9-CSP capex 2027 (upper bound: capex is a "
     "lower bound; not all networking is bought by these 9)", "formula": "tf_ai_net_2027 / tf_csp9_capex_2027",
     "unit": "fraction"},
    {"id": "tf_switch_share_csp9_2027", "what": "AI switches 2027 / 9-CSP capex 2027",
     "formula": "tf_switch_2027 / tf_csp9_capex_2027", "unit": "fraction"},
    {"id": "tf_plug_share_csp9_2027", "what": "Pluggable transceivers 2027 / 9-CSP capex 2027",
     "formula": "tf_plug_2027 / tf_csp9_capex_2027", "unit": "fraction"},
    {"id": "tf_plug_2026_implied", "what": "Implied pluggable transceiver revenue 2026 (2027 / 1.76)",
     "formula": "tf_plug_2027 / (1 + tf_plug_yoy_2027)", "unit": "$B"},
    {"id": "tf_1p6t_rev_2027", "what": "Implied 1.6T pluggable revenue 2027",
     "formula": "tf_1p6t_share_2027 * tf_plug_2027", "unit": "$B"},
    {"id": "tf_csp9_capex_yoy_2027", "what": "9-CSP capex growth 2027 implied by the two levels",
     "formula": "tf_csp9_capex_2027 / tf_csp9_capex_2026 - 1", "unit": "fraction YoY"},
    {"id": "tf_ai_server_share_csp9_2026", "what": "AI server revenue 2026 / 9-CSP capex 2026",
     "formula": "tf_ai_server_2026 / tf_csp9_capex_2026", "unit": "fraction"},
    {"id": "tf_ai_net_share_nvda_top5_2027", "what": "AI networking 2027 / NVIDIA's top-5 capex estimate 2027",
     "formula": "tf_ai_net_2027 / nvda_top5_capex_2027", "unit": "fraction"},
    {"id": "nvda_top5_capex_yoy_2027", "what": "NVIDIA's top-5 hyperscaler capex growth 2027 (estimate)",
     "formula": "nvda_top5_capex_2027 / nvda_top5_capex_2026 - 1", "unit": "fraction YoY"},
    {"id": "lc_optics_share_rise_25_26", "what": "LightCounting optics share of top-5 capex, relative rise 2025->26",
     "formula": "lc_optics_share_capex_2026 / lc_optics_share_capex_2025 - 1", "unit": "fraction"},
    {"id": "lc_growth_change_26_27", "what": "LightCounting Ethernet optics growth 2027 minus 2026 (deceleration)",
     "formula": "lc_eth_growth_2027 - lc_eth_growth_2026", "unit": "fraction points"},
    {"id": "capex_2026_mid", "what": "2026 capex of the five (BI), midpoint",
     "formula": "(capex_2026_low + capex_2026_high) / 2", "unit": "$B"},
    {"id": "nvda_guide_qoq", "what": "NVIDIA revenue outlook Q4 FY27 vs Q3 FY27",
     "formula": "nvda_q4fy27_guide / nvda_rev_q3fy27 - 1", "unit": "fraction QoQ"},
    {"id": "avgo_ai_share_rev", "what": "Broadcom AI share of revenue Q4 FY26",
     "formula": "avgo_ai_q4fy26 / avgo_rev_q4fy26", "unit": "fraction"},
    {"id": "avgo_ai_qoq_guide", "what": "Broadcom AI revenue guide Q1 FY27 vs Q4 FY26",
     "formula": "avgo_ai_q1fy27_guide / avgo_ai_q4fy26 - 1", "unit": "fraction QoQ"},
    {"id": "avgo_ai_fy27_raise", "what": "Broadcom FY27 AI guide raise",
     "formula": "avgo_ai_fy27_guide / avgo_ai_fy27_guide_prior - 1", "unit": "fraction"},
    {"id": "anet_ai_growth_2027", "what": "Arista AI networking revenue growth 2027 (guide)",
     "formula": "anet_ai_2027 / anet_ai_2026 - 1", "unit": "fraction YoY"},
    {"id": "mrvl_dc_share", "what": "Marvell DC share of revenue FQ3 FY27",
     "formula": "mrvl_dc_fq3_27 / mrvl_rev_fq3_27", "unit": "fraction"},
    {"id": "mrvl_guide_qoq", "what": "Marvell revenue guide FQ4 vs FQ3 FY27",
     "formula": "mrvl_guide_fq4_27 / mrvl_rev_fq3_27 - 1", "unit": "fraction QoQ"},
    {"id": "crdo_guide_qoq", "what": "Credo revenue guide FQ3 vs FQ2 FY27",
     "formula": "crdo_guide_fq3_27 / crdo_rev_fq2_27 - 1", "unit": "fraction QoQ"},
    {"id": "lite_rev_yago", "what": "Lumentum year-ago revenue implied by +136.5%",
     "formula": "lite_rev_fq1_27 / (1 + lite_rev_yoy_fq1_27)", "unit": "$M"},
    {"id": "lite_guide_qoq", "what": "Lumentum revenue guide FQ2 vs FQ1 FY27",
     "formula": "lite_guide_fq2_27 / lite_rev_fq1_27 - 1", "unit": "fraction QoQ"},
    {"id": "cohr_dc_yago", "what": "Coherent year-ago Datacenter & Communications revenue implied by +79%",
     "formula": "cohr_dc_fq1_27 / (1 + cohr_dc_yoy_fq1_27)", "unit": "$M"},
    {"id": "cohr_capex_share_rev", "what": "Coherent quarterly capex / quarterly revenue (capacity build)",
     "formula": "cohr_capex_q / (cohr_rev_fq1_27 * 1000)", "unit": "fraction"},
    {"id": "cien_fy27_growth", "what": "Ciena FY27 guide growth", "formula": "cien_guide_fy27 / cien_rev_fy26 - 1",
     "unit": "fraction YoY"},
    {"id": "cien_optical_share", "what": "Ciena Optical Networking share of FY26 revenue",
     "formula": "cien_optical_fy26 / (cien_rev_fy26 * 1000)", "unit": "fraction"},
    {"id": "mu_rev_yoy", "what": "Micron revenue growth FQ1 FY27", "formula": "mu_rev_fq1_27 / mu_rev_fq1_26 - 1",
     "unit": "fraction YoY"},
    {"id": "mu_guide_qoq", "what": "Micron revenue guide FQ2 vs FQ1 FY27", "formula": "mu_guide_fq2_27 / mu_rev_fq1_27 - 1",
     "unit": "fraction QoQ"},
    {"id": "innolight_rev_yago", "what": "Innolight year-ago 3Q revenue implied by +172%",
     "formula": "innolight_rev_3q26 / (1 + innolight_rev_yoy_3q26)", "unit": "RMB B"},
    {"id": "eoptolink_rev_2q26_implied", "what": "Eoptolink 2Q26 revenue implied by -13% QoQ (unverified inputs)",
     "formula": "eoptolink_rev_3q26 / (1 + eoptolink_rev_qoq_3q26)", "unit": "RMB B"},
    {"id": "smh_outflow_share_aum", "what": "SMH 2026-12-02 outflow / assets (check vs reported 4.9%)",
     "formula": "smh_outflow_1202 / smh_aum_1207", "unit": "fraction"},
    {"id": "smh_outflow_multiple", "what": "SMH 2026-12-02 outflow / typical daily flow (check vs reported 4.7x)",
     "formula": "smh_outflow_1202 / smh_typical_flow", "unit": "x"},
    {"id": "fms_semis_crowded_change", "what": "BofA FMS: change in 'long semis most crowded' Nov->Dec",
     "formula": "fms_semis_crowded_dec - fms_semis_crowded_nov", "unit": "share points"},
    {"id": "fms_capex_cut_change", "what": "BofA FMS: change in capex-cut expectation Oct->Dec",
     "formula": "fms_capex_cut_dec - fms_capex_cut_oct", "unit": "share points"},
    {"id": "deal_size_ratio", "what": "MRVL-LITE EV / JDSU-SDL deal value (nominal, both all-stock optics deals)",
     "formula": "mrvl_lite_ev / jdsu_sdl_value", "unit": "x"},
    {"id": "rhk_capex_yoy_2001", "what": "RHK NA carrier capex 2001 vs 2000", "formula": "rhk_capex_2001 / rhk_capex_2000 - 1",
     "unit": "fraction YoY"},
    {"id": "rhk_capex_yoy_2002", "what": "RHK NA carrier capex 2002 vs 2001", "formula": "rhk_capex_2002 / rhk_capex_2001 - 1",
     "unit": "fraction YoY"},
    {"id": "rhk_capex_2002_vs_2000", "what": "RHK NA carrier capex 2002 vs 2000",
     "formula": "rhk_capex_2002 / rhk_capex_2000 - 1", "unit": "fraction"},
]

# Robinhood get_equity_analyst_ratings, retrieved 2026-12-18T04:48Z (23:48 ET 12-17): buy, hold, sell, low, mean,
# high price target, last update (blank when the tool gave none). A snapshot: no revision history is available.
ANALYST = {
    "LITE": (23, 5, 0, 633.68, 996.6434, 1400.0, "2026-12-02"), "COHR": (26, 4, 0, 228.0, 369.5985, 524.9623, "2026-11-25"),
    "FN": (10, 2, 0, 364.0, 528.0, 800.0, ""), "AAOI": (7, 2, 0, 37.0, 98.2857, 165.0, ""),
    "CIEN": (20, 5, 0, 262.0, 384.3745, 550.0, "2026-11-07"), "GLW": (20, 4, 0, 120.0, 170.8333, 220.0, "2026-11-07"),
    "APH": (22, 2, 0, 90.0, 110.4632, 170.0, "2026-12-05"), "ANET": (34, 0, 0, 201.73, 249.9908, 305.0, "2026-11-03"),
    "CSCO": (20, 12, 0, 109.0, 129.8, 160.0, "2026-12-05"), "CLS": (25, 0, 0, 325.0, 441.7756, 535.0, ""),
    "MRVL": (38, 5, 0, 145.0, 250.0045, 370.0, "2026-12-02"), "CRDO": (21, 1, 0, 105.0, 195.7269, 310.0, ""),
    "ALAB": (21, 8, 0, 200.0, 330.6891, 500.0, ""), "AVGO": (48, 3, 0, 350.0, 491.4381, 690.0, "2026-10-27"),
    "NVDA": (55, 14, 2, 64.59, 225.9804, 369.0, "2026-11-23"), "MU": (50, 5, 0, 760.0, 1467.9787, 3000.0, "2026-11-20"),
    "SNDK": (28, 6, 0, 85.0, 235.6087, 450.0, "2026-12-03"), "AXTI": (6, 1, 0, 43.0, 82.7714, 125.0, ""),
    "NOK": (25, 5, 4, 7.2784, 12.2542, 20.0, "2026-11-25"), "MTSI": (16, 4, 0, 220.0, 318.3529, 450.0, ""),
}

# Quiver get_ticker_ownership institutional_summary, retrieved 2026-12-18T04:48Z. The tool does not state the
# period; the top-holder rows it returns are dated 2026-09-30, so these are most likely Q3-2026 13F changes.
# (held, increased, new, decreased, closed, total) = number of 13F filers in each state.
QUIVER_13F = {
    "COHR": (146, 494, 188, 430, 225, 1483), "LITE": (120, 635, 267, 382, 156, 1560),
    "CIEN": (137, 427, 135, 423, 213, 1335), "AAOI": (29, 204, 105, 127, 117, 582),
    "FN": (97, 216, 93, 270, 159, 835), "CRDO": (78, 414, 156, 302, 164, 1114),
    "ANET": (220, 1007, 274, 870, 126, 2497), "MU": (315, 2006, 330, 1322, 200, 4173),
    "NVDA": (421, 2950, 201, 2357, 130, 6059), "AVGO": (364, 2386, 187, 1805, 187, 4929),
    "GLW": (282, 1012, 155, 912, 448, 2809), "MRVL": (208, 1076, 303, 712, 193, 2492),
    "CLS": (99, 366, 172, 298, 100, 1035),
}

# Robinhood get_equity_quotes, retrieved 2026-12-18T04:58Z: official 2026-12-17 closes (close.source
# "sip-list-exchange-close", interpolated=false). Yahoo had no 12-17 close yet for 31 names, so the 12-17 session is
# added from here, for US names only. Live window: clean.
RH_CLOSE_1217 = {
    "SMH": 468.28, "QQQ": 667.39, "LITE": 699.42, "COHR": 287.37, "FN": 393.01, "AAOI": 37.24, "AXTI": 38.56,
    "CIEN": 297.93, "NOK": 8.15, "GLW": 111.99, "APH": 77.40, "ANET": 219.67, "CSCO": 125.22, "CLS": 239.36,
    "MRVL": 176.685, "CRDO": 107.14, "ALAB": 237.81, "MTSI": 271.10, "SMTC": 123.62, "NVDA": 137.77,
    "AMD": 507.18, "AVGO": 389.05, "ARM": 192.60, "MU": 859.81, "SNDK": 96.55, "WDC": 380.03, "STX": 630.78,
    "TSM": 357.07, "VRT": 190.33, "ETN": 331.68, "GEV": 805.20, "CRWV": 51.61, "NBIS": 102.34, "ORCL": 120.01,
    "MSFT": 439.20, "GOOGL": 279.92, "AMZN": 259.43, "META": 703.80, "SMCI": 25.44, "DELL": 349.76,
}
# Same call: last extended-hours trade (thin; 2026-12-18 03:56-04:57Z, after Micron's report). Context only.
RH_AFTERHOURS_1218 = {
    "SMH": 454.10, "QQQ": 660.89, "MU": 799.76, "NVDA": 133.69, "AVGO": 382.05, "AMD": 489.93, "TSM": 344.26,
    "LITE": 675.16, "COHR": 275.81, "FN": 379.36, "AAOI": 35.53, "CIEN": 287.91, "GLW": 107.92, "ANET": 215.16,
    "CSCO": 125.43, "MRVL": 169.94, "CRDO": 102.40, "ALAB": 228.61, "SNDK": 90.12, "WDC": 365.91, "STX": 607.51,
}


def all_members() -> list[tuple[str, str, str, str, str]]:
    out = []
    for leg, rows in LEGS.items():
        for t, sub, ccy, note in rows:
            out.append((t, leg, sub, ccy, note))
    return out


def safe(sym: str) -> str:
    return sym.replace("^", "IDX_").replace("=", "_").replace("/", "_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------------------------------------------
def _download_batch(syms: list[str], start: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    end = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")   # latest available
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
        df = df.reset_index()
        out[s] = df
    return out


def download(refresh: bool = False, only: list[str] | None = None) -> None:
    PRICES.mkdir(parents=True, exist_ok=True)
    modern = sorted({t for t, *_ in all_members()} | set(BENCH) | set(FX.values()))
    analog = sorted({t for v in ANALOG_2000.values() for t in v} - set(modern))
    plan = [(s, START_MODERN) for s in modern] + [(s, START_ANALOG) for s in analog]
    # analog names that are also modern members need the long history: fetch them from START_ANALOG
    long_names = {t for v in ANALOG_2000.values() for t in v}
    plan = [(s, START_ANALOG if s in long_names else st) for s, st in plan]
    if only:
        plan = [(s, st) for s, st in plan if s in set(only)]
    todo = [(s, st) for s, st in plan if refresh or not (PRICES / f"{safe(s)}.parquet").exists()]
    print(f"download: {len(todo)} of {len(plan)} symbols to fetch", flush=True)
    log = {}
    for start in sorted({st for _, st in todo}):
        syms = [s for s, st in todo if st == start]
        for i in range(0, len(syms), 15):
            batch = syms[i:i + 15]
            got = {}
            for attempt in range(2):
                try:
                    got = _download_batch(batch, start)
                    break
                except Exception as e:  # noqa: BLE001 - network hiccup: retry once
                    print(f"  batch error {e!r}; retry", flush=True)
                    time.sleep(5)
            for s in batch:
                df = got.get(s)
                if df is None or df.empty or df["close"].notna().sum() == 0:
                    log[s] = "no rows"
                    print(f"  {s}: no rows", flush=True)
                    continue
                n_nan = int(df["close"].isna().sum())
                df = df[df["close"].notna()].copy()
                df.to_parquet(PRICES / f"{safe(s)}.parquet", index=False)
                log[s] = f"{len(df)} rows {df['date'].min().date()}..{df['date'].max().date()} nan_close_dropped={n_nan}"
                print(f"  {s}: {log[s]}", flush=True)
            time.sleep(UA_SLEEP)
    (RAW / "download_log.json").write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")


SI_FIELDS = ["sharesShort", "sharesShortPriorMonth", "dateShortInterest", "sharesShortPreviousMonthDate",
             "shortPercentOfFloat", "shortRatio", "floatShares", "sharesOutstanding"]


def short_interest_download() -> None:
    """Yahoo quoteSummary short-interest fields (exchange-reported, twice-monthly settlement dates) for the US names.
    Saved raw to data/raw/thesis/short_interest.json; compute() turns them into thesis_flows_short_interest.csv."""
    import yfinance as yf
    out = {}
    us = [t for t, leg, sub, ccy, note in all_members() if ccy == "USD"]
    for t in us:
        for attempt in range(3):
            try:
                info = yf.Ticker(t).info
                out[t] = {k: info.get(k) for k in SI_FIELDS}
                break
            except Exception as e:  # noqa: BLE001 - rate limit or transient error
                out[t] = {"error": repr(e)}
                time.sleep(4 * (attempt + 1))
        time.sleep(0.7)
    out["_retrieved_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    (RAW / "short_interest.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")
    print(f"short interest: {sum(1 for v in out.values() if isinstance(v, dict) and 'sharesShort' in v)} names")


def short_interest_table() -> pd.DataFrame:
    path = RAW / "short_interest.json"
    if not path.exists():
        return pd.DataFrame()
    raw = json.loads(path.read_text())
    leg_of = {t: leg for t, leg, *_ in all_members()}
    rows = []
    for t, v in raw.items():
        if t.startswith("_") or not isinstance(v, dict) or v.get("sharesShort") is None:
            continue
        ss, prior = v.get("sharesShort"), v.get("sharesShortPriorMonth")
        d0, d1 = v.get("dateShortInterest"), v.get("sharesShortPreviousMonthDate")
        to_date = (lambda x: str(pd.Timestamp(int(x), unit="s").date()) if isinstance(x, (int, float)) else x)
        rows.append({"ticker": t, "leg": leg_of.get(t, ""), "settlement_date": to_date(d0),
                     "shares_short": ss, "prior_settlement_date": to_date(d1), "shares_short_prior": prior,
                     "change_vs_prior": (ss / prior - 1) if prior else np.nan,
                     "short_pct_float": v.get("shortPercentOfFloat"), "days_to_cover": v.get("shortRatio"),
                     "source": "Yahoo quoteSummary via yfinance, retrieved " + raw.get("_retrieved_utc", "")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------------------------------------------
def load(sym: str) -> pd.DataFrame | None:
    p = PRICES / f"{safe(sym)}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] <= AS_OF].sort_values("date").drop_duplicates("date", keep="last")
    return df.set_index("date")


def us_calendar() -> pd.DatetimeIndex:
    smh = load("SMH")
    return smh.index


def usd_panel(field: str = "adj_close") -> pd.DataFrame:
    """Field on the US (SMH) calendar, in USD, foreign closes carried forward to the US date (descriptive only)."""
    cal = us_calendar()
    fx = {}
    for ccy, sym in FX.items():
        f = load(sym)
        if f is not None:
            fx[ccy] = f["close"].reindex(cal.union(f.index)).ffill().reindex(cal)
    cols = {}
    meta = {t: ccy for t, _, _, ccy, _ in all_members()}
    for sym in sorted(set(meta) | set(BENCH)):
        d = load(sym)
        if d is None or field not in d:
            continue
        s = d[field].astype(float)
        s = s.reindex(cal.union(s.index)).ffill(limit=5).reindex(cal)
        first = d.index.min()
        s[s.index < first] = np.nan
        ccy = meta.get(sym, "USD")
        if field in ("adj_close", "close", "high", "low") and ccy != "USD":
            if ccy not in fx:
                continue
            s = s / fx[ccy]
        cols[sym] = s
    return pd.DataFrame(cols)


def volume_panel() -> dict[str, pd.Series]:
    """Each name's own volume on its OWN calendar (no carry-forward)."""
    out = {}
    for t, *_ in all_members():
        d = load(t)
        if d is not None:
            out[t] = d["volume"].astype(float)
    for b in BENCH:
        d = load(b)
        if d is not None:
            out[b] = d["volume"].astype(float)
    return out


def ho_flag(start: pd.Timestamp, end: pd.Timestamp) -> bool:
    """True when any price in [start, end] lies inside the holdout window."""
    return bool(start <= HO_END and end >= HO_START)


# ---------------------------------------------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------------------------------------------
def window_start(cal: pd.DatetimeIndex, kind: str, value) -> pd.Timestamp:
    if kind == "sessions":
        return cal[-1 - int(value)]
    d = pd.Timestamp(value)
    return cal[cal <= d][-1]


def relative_strength(px: pd.DataFrame) -> pd.DataFrame:
    cal = px.index
    end = cal[-1]
    rows = []
    for wname, kind, value in WINDOWS:
        st = window_start(cal, kind, value)
        p0, p1 = px.loc[st], px.loc[end]
        r = np.log(p1 / p0)
        for t, leg, sub, ccy, note in all_members():
            if t not in px or not np.isfinite(r.get(t, np.nan)):
                continue
            rows.append({
                "window": wname, "start_close": st.date(), "end_close": end.date(), "ticker": t, "leg": leg,
                "sub_leg": sub, "logret": r[t], "rel_smh": r[t] - r["SMH"], "rel_qqq": r[t] - r["QQQ"],
                "holdout_informed": ho_flag(st, end), "post_holdout_returns_only": bool(st >= HO_END),
            })
        for b in BENCH:
            if b in r and np.isfinite(r[b]):
                rows.append({"window": wname, "start_close": st.date(), "end_close": end.date(), "ticker": b,
                             "leg": "benchmark", "sub_leg": b, "logret": r[b], "rel_smh": r[b] - r["SMH"],
                             "rel_qqq": r[b] - r["QQQ"], "holdout_informed": ho_flag(st, end),
                             "post_holdout_returns_only": bool(st >= HO_END)})
    return pd.DataFrame(rows)


def leg_rs(rs: pd.DataFrame) -> pd.DataFrame:
    g = rs[rs["leg"] != "benchmark"].groupby(["window", "leg"])
    out = g.agg(n=("ticker", "count"), median_rel_smh=("rel_smh", "median"), mean_rel_smh=("rel_smh", "mean"),
                median_rel_qqq=("rel_qqq", "median"), share_beating_smh=("rel_smh", lambda x: float((x > 0).mean())),
                holdout_informed=("holdout_informed", "max")).reset_index()
    order = {w[0]: i for i, w in enumerate(WINDOWS)}
    out["w_order"] = out["window"].map(order)
    out["rank_in_window"] = out.groupby("window")["median_rel_smh"].rank(ascending=False).astype(int)
    return out.sort_values(["w_order", "rank_in_window"]).drop(columns="w_order")


def breadth(px_close: pd.DataFrame, vols: dict[str, pd.Series]) -> pd.DataFrame:
    cal = px_close.index
    end = cal[-1]
    rows = []
    names = [(t, leg) for t, leg, *_ in all_members()] + [(b, "benchmark") for b in BENCH]
    for t, leg in names:
        if t not in px_close:
            continue
        s = px_close[t].dropna()
        if len(s) < 60:
            continue
        last = s.iloc[-1]
        w = s.iloc[-252:]
        hi = w.max()
        ma50 = s.iloc[-50:].mean()
        ma200 = s.iloc[-200:].mean() if len(s) >= 200 else np.nan
        v = vols.get(t)
        vr1 = vr5 = vr20 = updown = np.nan
        if v is not None:
            v = v[v.index <= AS_OF].dropna()
            if len(v) >= 56:
                base = v.iloc[-51:-1].mean()                     # 50 sessions before the last one
                vr1 = v.iloc[-1] / base if base > 0 else np.nan
                base5 = v.iloc[-55:-5].mean()                    # 50 sessions before the last five
                vr5 = v.iloc[-5:].mean() / base5 if base5 > 0 else np.nan
                vr20 = v.iloc[-20:].mean() / v.iloc[-70:-20].mean() if len(v) >= 70 else np.nan
                # up-volume / down-volume over the last 20 own sessions (accumulation descriptive)
                d = load(t)
                if d is not None:
                    c = d["close"].astype(float)
                    chg = c.diff().reindex(v.index)
                    last20 = v.index[-20:]
                    up = v.loc[last20][chg.loc[last20] > 0].sum()
                    dn = v.loc[last20][chg.loc[last20] < 0].sum()
                    updown = up / dn if dn > 0 else np.nan
        rows.append({
            "ticker": t, "leg": leg, "last_close_date": s.index[-1].date(), "last_close_usd": last,
            "high_252_usd": hi, "high_252_date": w.idxmax().date(), "pct_off_52w_high": last / hi - 1,
            "within_5pct_of_high": bool(last / hi - 1 >= -0.05), "within_10pct_of_high": bool(last / hi - 1 >= -0.10),
            "above_50dma": bool(last > ma50), "above_200dma": bool(last > ma200) if np.isfinite(ma200) else None,
            "vol_last_vs_50d": vr1, "vol_5d_vs_50d": vr5, "vol_20d_vs_prior50d": vr20, "updown_vol_20d": updown,
            "holdout_informed": True,
        })
    return pd.DataFrame(rows)


def leg_breadth(br: pd.DataFrame) -> pd.DataFrame:
    g = br[br["leg"] != "benchmark"].groupby("leg")
    out = g.agg(n=("ticker", "count"), n_within_5pct_high=("within_5pct_of_high", "sum"),
                n_within_10pct_high=("within_10pct_of_high", "sum"),
                share_above_50dma=("above_50dma", "mean"),
                share_above_200dma=("above_200dma", lambda x: float(pd.Series(x).dropna().astype(float).mean())),
                median_pct_off_high=("pct_off_52w_high", "median"),
                median_vol_last_vs_50d=("vol_last_vs_50d", "median"),
                median_vol_5d_vs_50d=("vol_5d_vs_50d", "median"),
                median_vol_20d_vs_prior50d=("vol_20d_vs_prior50d", "median"),
                median_updown_vol_20d=("updown_vol_20d", "median")).reset_index()
    out["holdout_informed"] = True
    return out.sort_values("median_pct_off_high", ascending=False)


def leader_monthly(px: pd.DataFrame) -> pd.DataFrame:
    """Each calendar month: leg median of member log return minus SMH log return (month-end to month-end)."""
    me = px.groupby(px.index.to_period("M")).tail(1)
    me = me[me.index >= pd.Timestamp("2022-12-01")]
    lr = np.log(me / me.shift(1))
    rows = []
    for i in range(1, len(me)):
        m = me.index[i]
        r = lr.iloc[i]
        for leg, mem in LEGS.items():
            vals = [r[t] - r["SMH"] for t, *_ in mem if t in r and np.isfinite(r[t])]
            if len(vals) < 2:
                continue
            rows.append({"month": m.strftime("%Y-%m"), "month_end_close": m.date(), "leg": leg, "n": len(vals),
                         "median_rel_smh": float(np.median(vals)), "smh_logret": r["SMH"],
                         "holdout_informed": ho_flag(me.index[i - 1], m)})
    out = pd.DataFrame(rows)
    out["rank"] = out.groupby("month")["median_rel_smh"].rank(ascending=False).astype(int)
    # 3-month rolling median relative return per leg (smoother leadership map)
    out = out.sort_values(["leg", "month"])
    out["rel_smh_3m_sum"] = out.groupby("leg")["median_rel_smh"].transform(lambda x: x.rolling(3).sum())
    out["rank_3m"] = out.groupby("month")["rel_smh_3m_sum"].rank(ascending=False)
    return out.sort_values(["month", "rank"])


def stage(px: pd.DataFrame) -> pd.DataFrame:
    """Leg episodes aligned at the trough of the equal-weighted mean relative log line (vs QQQ and vs SMH)."""
    rows = []
    cal = px.index
    for ep, members, s0, s1 in EPISODES:
        mem = [m for m in members if m in px]
        for bench in ("QQQ", "SMH"):
            win = cal[(cal >= pd.Timestamp(s0)) & (cal <= pd.Timestamp(s1))]
            base = win[0]
            ok = [m for m in mem if np.isfinite(px.loc[base, m])]
            if not ok:
                continue
            rel = pd.DataFrame({m: np.log(px[m] / px.loc[base, m]) - np.log(px[bench] / px.loc[base, bench])
                                for m in ok}).loc[base:]
            line = rel.mean(axis=1)
            anchor = line.loc[win].idxmin()
            path = line.loc[anchor:] - line.loc[anchor]
            k_now = len(path) - 1
            peak_date = path.idxmax()
            rec = {"episode": ep, "bench": bench, "members": " ".join(ok), "n": len(ok),
                   "search_window": f"{s0}..{s1}", "anchor_trough": anchor.date(),
                   "peak_rel_log": float(path.max()), "peak_date": peak_date.date(),
                   "months_anchor_to_peak": round(path.index.get_loc(peak_date) / 21.0, 1),
                   "now_rel_log": float(path.iloc[-1]), "months_anchor_to_now": round(k_now / 21.0, 1),
                   "now_minus_peak": float(path.iloc[-1] - path.max()),
                   "holdout_informed": True}
            for k in (3, 6, 9, 12, 15, 18, 21, 24, 30, 36):
                idx = 21 * k
                rec[f"rel_log_m{k}"] = float(path.iloc[idx]) if idx < len(path) else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def analog2000() -> pd.DataFrame:
    rows = []
    bench = load("^IXIC")
    for leg, syms in ANALOG_2000.items():
        for s in syms:
            d = load(s)
            if d is None:
                rows.append({"leg": leg, "ticker": s, "status": "no Yahoo history"})
                continue
            c = d["adj_close"].astype(float)
            c = c[(c.index >= "1997-01-01") & (c.index <= "2003-12-31")].dropna()
            if len(c) < 200 or c.index.min() > pd.Timestamp("1999-12-31"):
                rows.append({"leg": leg, "ticker": s, "status": f"history starts {c.index.min().date() if len(c) else 'n/a'}"})
                continue
            w = c[(c.index >= "1998-01-01") & (c.index <= "2001-12-31")]
            pk = w.idxmax()
            after = c[c.index >= pk]
            tr = after.idxmin()
            # relative line vs Nasdaq composite: peak of (stock / ^IXIC)
            rel = (c / bench["adj_close"].reindex(c.index).ffill()).dropna()
            rw = rel[(rel.index >= "1998-01-01") & (rel.index <= "2001-12-31")]
            rows.append({
                "leg": leg, "ticker": s, "status": "ok", "first_date": c.index.min().date(),
                "peak_date": pk.date(), "logret_1998-01_to_peak": float(np.log(w.loc[pk] / w.iloc[0])),
                "trough_date_after_peak": tr.date(), "drawdown_peak_to_trough": float(after.min() / w.loc[pk] - 1),
                "rel_ixic_peak_date": rw.idxmax().date(), "holdout_informed": False,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# Sourced fundamentals and the arithmetic on them
# ---------------------------------------------------------------------------------------------------------------
def sourced_rows() -> pd.DataFrame:
    """Transcribed inputs (value, unit, date, url) and computed ratios. Inputs are typed in from the cited
    documents; every derived row names the inputs it uses."""
    ids = [r["id"] for r in INPUTS] + [d["id"] for d in DERIVED]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"duplicate sourced ids: {dup}")
    rows = [dict(r, kind="input") for r in INPUTS]
    val = {r["id"]: r["value"] for r in INPUTS}
    meta = {r["id"]: r for r in INPUTS}
    for d in DERIVED:
        v = eval(d["formula"], {"__builtins__": {}, "math": math}, dict(val))  # noqa: S307 - formulas are ours
        val[d["id"]] = v
        used = [k for k in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", d["formula"]) if k in meta]
        status = "unverified" if any(meta[k]["status"] == "unverified" for k in used) else \
            ("secondary" if any(meta[k]["status"] == "secondary" for k in used) else "primary")
        rows.append({"id": d["id"], "what": d["what"], "value": v, "unit": d.get("unit", ""),
                     "date": max(str(meta[k]["date"]) for k in used) if used else "",
                     "source": "computed: " + d["formula"], "status": status,
                     "holdout_informed": any(meta[k]["holdout_informed"] for k in used), "kind": "derived"})
    return pd.DataFrame(rows)


def analyst_table(pxc: pd.DataFrame) -> pd.DataFrame:
    """Robinhood consensus snapshot vs the last close used here (AS_OF, a live-window close: clean)."""
    rows = []
    leg_of = {t: leg for t, leg, *_ in all_members()}
    for t, (b, h, s, lo, mean, hi, upd) in ANALYST.items():
        last = float(pxc[t].loc[:AS_OF].dropna().iloc[-1]) if t in pxc else np.nan
        rows.append({"ticker": t, "leg": leg_of.get(t, ""), "buy": b, "hold": h, "sell": s,
                     "buy_share": b / (b + h + s), "target_low": lo, "target_mean": mean, "target_high": hi,
                     "target_updated": upd, "close": last, "close_date": AS_OF.date(),
                     "upside_to_mean": mean / last - 1, "upside_to_low": lo / last - 1,
                     "low_target_above_close": lo > last,
                     "source": "Robinhood get_equity_analyst_ratings, retrieved 2026-12-18T04:48Z",
                     "holdout_informed": False})
    return pd.DataFrame(rows).sort_values("upside_to_mean", ascending=False)


def f13_table() -> pd.DataFrame:
    rows = []
    leg_of = {t: leg for t, leg, *_ in all_members()}
    for t, (held, inc, new, dec, closed, tot) in QUIVER_13F.items():
        rows.append({"ticker": t, "leg": leg_of.get(t, ""), "held": held, "increased": inc, "new": new,
                     "decreased": dec, "closed": closed, "total": tot,
                     "buyers_over_sellers": (inc + new) / (dec + closed),
                     "share_adding": (inc + new) / tot, "share_cutting": (dec + closed) / tot,
                     "new_over_closed": new / closed,
                     "source": "Quiver get_ticker_ownership institutional_summary, retrieved 2026-12-18T04:48Z; "
                               "period not stated (top holders dated 2026-09-30)",
                     "holdout_informed": False})
    return pd.DataFrame(rows).sort_values("buyers_over_sellers", ascending=False)


def live_1217(px: pd.DataFrame, pxc: pd.DataFrame) -> pd.DataFrame:
    """Live window extended through the 2026-12-17 close (Robinhood official closes; US names only).
    log return = log(adj close AS_OF / adj close 2026-11-27) + log(RH close 12-17 / close AS_OF)."""
    if AS_OF != pd.Timestamp("2026-12-16"):
        return pd.DataFrame()
    base = LIVE_ANCHOR
    leg_of = {t: (leg, sub) for t, leg, sub, *_ in all_members()}
    r = {}
    for t, c17 in RH_CLOSE_1217.items():
        if t not in px or t not in pxc:
            continue
        a0, a1, c16 = px.loc[base, t], px.loc[AS_OF, t], pxc.loc[AS_OF, t]
        if not all(np.isfinite([a0, a1, c16])):
            continue
        r[t] = (np.log(a1 / a0), np.log(c17 / c16))
    rows = []
    for t, (to16, d17) in r.items():
        leg, sub = leg_of.get(t, ("benchmark", t))
        ah = RH_AFTERHOURS_1218.get(t, np.nan)
        rows.append({"ticker": t, "leg": leg, "sub_leg": sub, "logret_1127_1216": to16, "logret_1217": d17,
                     "logret_1127_1217": to16 + d17,
                     "rel_smh_1127_1217": to16 + d17 - (r["SMH"][0] + r["SMH"][1]),
                     "rel_qqq_1127_1217": to16 + d17 - (r["QQQ"][0] + r["QQQ"][1]),
                     "rel_smh_1217": d17 - r["SMH"][1],
                     "afterhours_vs_1217_close": ah / RH_CLOSE_1217[t] - 1 if np.isfinite(ah) else np.nan,
                     "holdout_informed": False, "post_holdout_returns_only": True})
    out = pd.DataFrame(rows)
    legs = (out[out["leg"] != "benchmark"].groupby("leg")
            .agg(n=("ticker", "count"), median_rel_smh_1127_1217=("rel_smh_1127_1217", "median"),
                 median_rel_smh_1217=("rel_smh_1217", "median")).reset_index())
    legs.insert(0, "ticker", "LEG_MEDIAN_US_ONLY")
    legs["holdout_informed"], legs["post_holdout_returns_only"] = False, True
    # Marvell-Lumentum spread: value of 4.5 MRVL per LITE vs LITE price (deal terms dated 2026-11-02)
    ratio = next(i["value"] for i in INPUTS if i["id"] == "mrvl_lite_ratio")
    spread = []
    for d, mr, li in ((str(AS_OF.date()), pxc.loc[AS_OF, "MRVL"], pxc.loc[AS_OF, "LITE"]),
                      ("2026-12-17", RH_CLOSE_1217["MRVL"], RH_CLOSE_1217["LITE"])):
        spread.append({"ticker": "LITE_DEAL_SPREAD", "leg": "optics", "sub_leg": d,
                       "logret_1217": np.nan, "deal_value_per_lite": ratio * mr, "lite_close": li,
                       "gross_spread": ratio * mr / li - 1, "holdout_informed": False,
                       "post_holdout_returns_only": True})
    return pd.concat([out, legs, pd.DataFrame(spread)], ignore_index=True)


def vol_table() -> pd.DataFrame:
    """Realized volatility of each member's daily log returns on its OWN calendar, local currency (a price
    descriptive of stocks; both windows lie mostly inside the holdout, so holdout-informed), and the hurdle the
    task's daily-reset formula implies: an L-times fund beats 1x only if mu - r - s > (L + 1) sigma^2 / 2 (+ fees).
    No fund return is computed; mu is not estimated."""
    rows = []
    for t, leg, sub, ccy, _ in all_members():
        d = load(t)
        if d is None:
            continue
        lr = np.log(d["adj_close"].astype(float)).diff().dropna()
        if len(lr) < 260:
            continue
        v252, v63 = lr.iloc[-252:].std() * math.sqrt(252), lr.iloc[-63:].std() * math.sqrt(252)
        rows.append({"ticker": t, "leg": leg, "sub_leg": sub, "vol_252d": v252, "vol_63d": v63,
                     "hurdle_2x_252d": 1.5 * v252 ** 2, "hurdle_3x_252d": 2.0 * v252 ** 2,
                     "end": lr.index[-1].date(), "holdout_informed": True})
    out = pd.DataFrame(rows)
    legs = out.groupby("leg").agg(n=("ticker", "count"), vol_252d=("vol_252d", "median"),
                                  vol_63d=("vol_63d", "median")).reset_index()
    legs["ticker"] = "LEG_MEDIAN"
    legs["hurdle_2x_252d"] = 1.5 * legs["vol_252d"] ** 2
    legs["hurdle_3x_252d"] = 2.0 * legs["vol_252d"] ** 2
    legs["holdout_informed"] = True
    return pd.concat([out, legs], ignore_index=True)


def leader_quarterly(lm: pd.DataFrame) -> pd.DataFrame:
    """Per calendar quarter: legs ranked by the SUM of their monthly median log return relative to SMH."""
    q = lm.copy()
    q["quarter"] = pd.PeriodIndex(q["month"], freq="M").asfreq("Q").astype(str)
    g = q.groupby(["quarter", "leg"]).agg(rel_smh_q=("median_rel_smh", "sum"), months=("month", "nunique"),
                                         holdout_informed=("holdout_informed", "max")).reset_index()
    g["rank"] = g.groupby("quarter")["rel_smh_q"].rank(ascending=False).astype(int)
    top = g[g["rank"] <= 3].sort_values(["quarter", "rank"])
    wide = top.pivot(index="quarter", columns="rank", values="leg").add_prefix("leader_")
    val = top.pivot(index="quarter", columns="rank", values="rel_smh_q").add_prefix("rel_smh_")
    opt = g[g["leg"] == "optics"].set_index("quarter")[["rank", "rel_smh_q"]].add_prefix("optics_")
    net = g[g["leg"] == "networking_switch"].set_index("quarter")[["rank", "rel_smh_q"]].add_prefix("netswitch_")
    out = wide.join(val).join(opt).join(net).reset_index()
    out["months"] = g.groupby("quarter")["months"].max().values
    out["holdout_informed"] = g.groupby("quarter")["holdout_informed"].max().values
    return out


def members_table() -> pd.DataFrame:
    try:
        from fearsignal.universe import table as utable
        uni = utable()
        in_uni = set(uni.index)
        seg = uni["segment"].to_dict()
    except Exception:  # noqa: BLE001 - the universe import is read-only and optional
        in_uni, seg = set(), {}
    rows = []
    for t, leg, sub, ccy, note in all_members():
        rows.append({"ticker": t, "leg": leg, "sub_leg": sub, "ccy": ccy, "in_repo_universe": t in in_uni,
                     "repo_segment": seg.get(t, ""), "note": note})
    return pd.DataFrame(rows)


def compute() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    px = usd_panel("adj_close")
    pxc = usd_panel("close")
    vols = volume_panel()
    print(f"panel: {px.shape[1]} series, {px.index.min().date()}..{px.index.max().date()}", flush=True)
    stale = {c: px[c].last_valid_index().date() for c in px if px[c].last_valid_index() is not None
             and px[c].last_valid_index() < AS_OF}
    outs = {
        "thesis_flows_members.csv": members_table(),
        "thesis_flows_rs.csv": relative_strength(px),
    }
    outs["thesis_flows_leg_rs.csv"] = leg_rs(outs["thesis_flows_rs.csv"])
    outs["thesis_flows_breadth.csv"] = breadth(pxc, vols)
    outs["thesis_flows_leg_breadth.csv"] = leg_breadth(outs["thesis_flows_breadth.csv"])
    outs["thesis_flows_leader_monthly.csv"] = leader_monthly(px)
    outs["thesis_flows_leader_quarterly.csv"] = leader_quarterly(outs["thesis_flows_leader_monthly.csv"])
    outs["thesis_flows_stage.csv"] = stage(px)
    outs["thesis_flows_analog2000.csv"] = analog2000()
    outs["thesis_flows_sourced.csv"] = sourced_rows()
    outs["thesis_flows_analyst.csv"] = analyst_table(pxc)
    outs["thesis_flows_13f.csv"] = f13_table()
    outs["thesis_flows_vol.csv"] = vol_table()
    live = live_1217(px, pxc)
    if len(live):
        outs["thesis_flows_live_1217.csv"] = live
    si = short_interest_table()
    if len(si):
        outs["thesis_flows_short_interest.csv"] = si
    for name, df in outs.items():
        df.to_csv(RESULTS / name, index=False, float_format="%.6g")
        print(f"wrote {name}: {len(df)} rows", flush=True)
    files = sorted(PRICES.glob("*.parquet"))
    man = [{"item": "as_of", "value": str(AS_OF.date()), "rows": "", "sha256": ""},
           {"item": "holdout", "value": f"{HO_START.date()}..{HO_END.date()}", "rows": "", "sha256": ""}]
    man += [{"item": f"stale:{k}", "value": str(v), "rows": "", "sha256": ""} for k, v in stale.items()]
    man += [{"item": f"input:{f.name}", "value": "", "rows": int(len(pd.read_parquet(f))), "sha256": sha256(f)}
            for f in files]
    man += [{"item": f"output:{k}", "value": "", "rows": int(len(v)), "sha256": ""} for k, v in outs.items()]
    pd.DataFrame(man).to_csv(RESULTS / "thesis_flows_manifest.csv", index=False)
    print(f"stale series (last date before {AS_OF.date()}): {stale}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["download", "shortint", "compute"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--as-of", default=None, help="last session to use (default 2026-12-16)")
    a = ap.parse_args()
    if a.as_of:
        global AS_OF
        AS_OF = pd.Timestamp(a.as_of)
    if a.cmd == "download":
        download(refresh=a.refresh, only=a.only)
    elif a.cmd == "shortint":
        short_interest_download()
    else:
        compute()


if __name__ == "__main__":
    main()
