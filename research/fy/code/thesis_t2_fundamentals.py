#!/usr/bin/env python
"""Track T2 (optics and networking, the "bottleneck" leg): fundamentals arithmetic.

Run (from the repo root):
    /home/user/.venv-edge/bin/python -I research/fy/code/thesis_t2_fundamentals.py

What this file does. It reads no price or volume series, so nothing here is holdout-informed.
  1. Reads data/raw/thesis/t2_rh_financials_quarterly.csv. This is Robinhood get_financials,
     quarterly, the last 9 fiscal quarters per name, pulled 2026-12-17 ~23:38 ET. For each name it
     computes:
       - revenue growth of the latest quarter, year over year (vs the same fiscal quarter a year
         earlier) and quarter over quarter;
       - GAAP gross margin now, a year ago and two years ago;
       - incremental gross margin (change in gross profit over change in revenue, year over year);
       - trailing-four-quarter growth.
  2. Holds sourced figures that Robinhood does not carry: segments, guidance, backlog, inventory,
     customer shares, FN, CLS, APH, Innolight, Eoptolink and TFC. Each figure carries its URL and
     date. It computes the ratios that T2_optics.md quotes: guidance-implied growth, backlog cover,
     inventory cover, commitment cover and segment growth.
  3. Illustrative arithmetic, labelled as assumptions (not facts, not fitted to data):
       - laser-count scenarios for the 2027 1.6T volumes forecast by the sell side;
       - leveraged-fund break-even drift and Kelly leverage on a grid of assumed volatilities.
         This is pure formula: no fund return and no trading-rule return is computed.

Outputs:
    research/fy/results/thesis_t2_fundamentals.json   (every computed number, its inputs and sources)
    research/fy/results/thesis_t2_company_table.csv   (one row per name from the Robinhood file)
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = ROOT / "data" / "raw" / "thesis" / "t2_rh_financials_quarterly.csv"
RESULTS = ROOT / "research" / "fy" / "results"
OUT_JSON = RESULTS / "thesis_t2_fundamentals.json"
OUT_CSV = RESULTS / "thesis_t2_company_table.csv"

RH_SOURCE = ("Robinhood get_financials (quarterly, limit 9), pulled 2026-12-17 ~23:38 ET; "
             "saved as data/raw/thesis/t2_rh_financials_quarterly.csv")

# ---------------------------------------------------------------------------------------------
# Sources (URL, publication or event date).
# 'secondary' means a news or summary site reporting what management said, not the filing itself.
# ---------------------------------------------------------------------------------------------
SOURCES = {
    "lite_pr": ("https://investor.lumentum.com/financial-news-releases/news-details/2026/"
                "Lumentum-Announces-First-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx",
                "2026-11-02"),
    "cohr_pr": ("https://finviz.com/news/415844/coherent-corp-reports-first-quarter-fiscal-2027-results",
                "2026-11-04"),
    "cohr_call": ("https://www.tradingkey.com/news/transcripts/262279490-", "2026-11-04"),
    "fn_pr": ("https://finviz.com/news/413587/fabrinet-announces-first-quarter-fiscal-year-2027-financial-results",
              "2026-11-02"),
    "fn_call": ("https://zacks.com/stock/news/3021838/fabrinet-q1-earnings-call-highlights-capacity-expansion-and-ai-demand",
                "2026-11-03 (secondary)"),
    "aaoi_pr": ("https://finviz.com/news/417752/applied-optoelectronics-reports-third-quarter-2026-results",
                "2026-11-05"),
    "aaoi_10q": ("https://www.sec.gov/Archives/edgar/data/1158114/000143774926035282/aaoi20260930_10q.htm",
                 "2026-11-05"),
    "cien_pr": ("https://finviz.com/news/432166/ciena-reports-fiscal-fourth-quarter-2026-and-year-end-financial-results",
                "2026-12-10"),
    "cien_sdx": ("https://www.sdxcentral.com/news/ai-demand-drives-ciena-revenue-growth-but-109b-backlog-sees-supply-chain-pressures-mount/",
                 "2026-12-11 (secondary)"),
    "cien_sa": ("https://stockanalysis.com/news/ciena-q4-fy2026-earnings-raises-outlook/", "2026-12-10/11 (secondary)"),
    "crdo_pr": ("https://finviz.com/news/428808/credo-technology-group-holding-ltd-reports-second-quarter-of-fiscal-year-2027-financial-results",
                "2026-12-01"),
    "crdo_10q": ("https://www.sec.gov/Archives/edgar/data/1807794/000162828026076748/crdo-20261031.htm",
                 "2026-12-02"),
    "mrvl_call": ("https://singjupost.com/marvell-technology-q3-fy2027-earnings-call-transcript/", "2026-12-01"),
    "avgo_pr": ("https://www.sec.gov/Archives/edgar/data/0001730168/000173016826000089/avgo-11012026x8kxex99.htm",
                "2026-12-09"),
    "avgo_call": ("https://singjupost.com/broadcom-q4-2026-earnings-call-transcript/", "2026-12-09"),
    "anet_pr": ("https://www.sec.gov/Archives/edgar/data/0001596532/000159653226000252/ex991q326-earningsrelease.htm",
                "2026-11-03"),
    "anet_call": ("https://www.tradingkey.com/news/transcripts/262270390-", "2026-11-03"),
    "anet_sa": ("https://siliconangle.com/2026/11/04/aristas-record-quarter-shows-the-network-has-become-central-to-ai/",
                "2026-11-04 (secondary)"),
    "nvda_pr": ("https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027",
                "2026-11-17"),
    "nvda_net": ("https://www.sdxcentral.com/news/colette-kress-keeps-nvidia-rolling-in-the-deep-networking-waters-without-jensen/",
                 "2026-11-19 (secondary; Kress on the 2026-11-17 call)"),
    "nvda_call_tiger": ("https://www.itiger.com/news/1137495589", "2026-11-18 (secondary)"),
    "nvda_fy26q3_pr": ("https://investor.nvidia.com/news/press-release-details/2025/"
                       "NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2026/default.aspx",
                       "2025-11-19"),
    "cls_pr": ("https://finviz.com/news/408117/celestica-announces-third-quarter-2026-financial-results-and-will-hold-2026-investor-and-analyst-day",
               "2026-10-26"),
    "cls_sec": ("https://www.storagenewsletter.com/2026/10/28/celestica-fiscal-3q26-financial-results/",
                "2026-10-28 (secondary)"),
    "glw_pr": ("https://www.sec.gov/Archives/edgar/data/0000024741/000002474126000273/glw-20261027xex99xq32026.htm",
               "2026-10-27"),
    "aph_q": ("https://quartr.com/events/amphenol-corporation-aph-q3-2026_3gbj4Pqv", "2026-10-28"),
    "cn_q3": ("https://www.innovestx.co.th/cafeinvest/th/articles/innolight-eoptolink-suzhou-tfc-3q26-earnings-20261030",
              "2026-10-30 (secondary)"),
    "inno_q3": ("https://wap.eastmoney.com/a/202610303915368433.html", "2026-10-30 (secondary)"),
    "tf_laser": ("https://www.trendforce.com/presscenter/news/20260603-13077.html", "2026-06-03"),
    "tf_fiber": ("https://www.trendforce.com/presscenter/news/20261019-13275.html", "2026-10-19"),
    "tf_xcvr": ("https://www.trendforce.com/presscenter/news/20260420-13017.html", "2026-04-20"),
    "cignal_1q26": ("https://cignal.ai/2026/06/datacom-optical-component-revenue-doubles-to-7-7-billion-in-1q26/",
                    "2026-06-18"),
    "lc_oct": ("https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026",
               "2026-10-08"),
    "sellside_16t": ("https://eu.36kr.com/en/p/4001118301425796",
                     "2026 (secondary; Morgan Stanley revision dated May 2026 in the article)"),
}

# ---------------------------------------------------------------------------------------------
# Sourced figures. Money in USD millions unless the unit says otherwise.
# ---------------------------------------------------------------------------------------------
F = {
    # Lumentum FQ1 FY27 (quarter ended 2026-09-26)
    "lite_components": (754.2, "USDm", "lite_pr"),
    "lite_systems": (508.4, "USDm", "lite_pr"),
    "lite_q2fy27_guide_lo": (1575.0, "USDm", "lite_pr"),
    "lite_q2fy27_guide_hi": (1625.0, "USDm", "lite_pr"),
    "lite_nongaap_gm": (53.2, "%", "lite_pr"),
    # Coherent FQ1 FY27 (quarter ended 2026-09-30)
    "cohr_dc_comms": (1951.7, "USDm", "cohr_pr"),
    "cohr_dc_comms_yoy_pct": (79.0, "%", "cohr_pr"),
    "cohr_q2fy27_guide_lo": (2550.0, "USDm", "cohr_pr"),
    "cohr_q2fy27_guide_hi": (2750.0, "USDm", "cohr_pr"),
    "cohr_nongaap_gm": (40.6, "%", "cohr_pr"),
    "cohr_capex_q": (775.5, "USDm", "cohr_pr"),
    # Fabrinet FQ1 FY27 (quarter ended 2026-09-26)
    "fn_rev": (1474.5, "USDm", "fn_pr"),
    "fn_rev_yago": (978.1, "USDm", "fn_pr"),
    "fn_nongaap_gm": (12.1, "%", "fn_pr"),
    "fn_nongaap_gm_yago": (12.3, "%", "fn_pr"),
    "fn_q2_guide_lo": (1600.0, "USDm", "fn_pr"),
    "fn_q2_guide_hi": (1650.0, "USDm", "fn_pr"),
    "fn_dc_rev": (777.0, "USDm", "fn_call"),
    "fn_dc_yoy_pct": (78.0, "%", "fn_call"),
    # Applied Optoelectronics Q3 2026
    "aaoi_dc": (155.609, "USDm", "aaoi_pr"),
    "aaoi_dc_yago": (43.935, "USDm", "aaoi_pr"),
    "aaoi_q4_guide_lo": (385.0, "USDm", "aaoi_pr"),
    "aaoi_q4_guide_hi": (420.0, "USDm", "aaoi_pr"),
    "aaoi_nongaap_gm": (28.7, "%", "aaoi_pr"),
    "aaoi_inventory": (378.0, "USDm", "aaoi_10q"),
    "aaoi_inventory_dec25": (183.1, "USDm", "aaoi_10q"),
    "aaoi_ar": (413.8, "USDm", "aaoi_10q"),
    "aaoi_ar_one_customer": (234.5, "USDm", "aaoi_10q"),
    "aaoi_ppe_9m": (702.1, "USDm", "aaoi_10q"),
    "aaoi_top1_pct": (41.0, "%", "aaoi_10q"),
    "aaoi_top2_pct": (28.0, "%", "aaoi_10q"),
    "aaoi_top3_pct": (23.0, "%", "aaoi_10q"),
    # Ciena FQ4 FY26 (quarter ended 2026-10-31)
    "cien_optical": (1298.1, "USDm", "cien_pr"),
    "cien_backlog": (10900.0, "USDm", "cien_sdx"),
    "cien_fy27_guide_mid": (8600.0, "USDm", "cien_pr"),
    "cien_fy27_guide_halfwidth": (200.0, "USDm", "cien_pr"),
    "cien_q1fy27_guide_mid": (1850.0, "USDm", "cien_pr"),
    "cien_top2_pct": (42.0, "%", "cien_sdx"),
    "cien_eo_charge": (128.0, "USDm", "cien_sa"),
    "cien_eo_gm_pts": (3.4, "pp", "cien_pr"),
    "cien_dso_days": (73.0, "days", "cien_pr"),
    "cien_inventory_turns": (4.4, "x", "cien_pr"),
    "cien_q1fy27_adj_gm_lo": (44.0, "%", "cien_pr"),
    "cien_fy27_adj_gm_mid": (46.0, "%", "cien_pr"),
    "cien_adj_gm": (41.5, "%", "cien_pr"),
    # Credo FQ2 FY27 (quarter ended 2026-10-31)
    "crdo_q3_guide_lo": (645.0, "USDm", "crdo_pr"),
    "crdo_q3_guide_hi": (655.0, "USDm", "crdo_pr"),
    "crdo_nongaap_gm": (67.6, "%", "crdo_pr"),
    "crdo_custA_pct": (51.0, "%", "crdo_10q"),
    "crdo_custA_pct_yago": (16.0, "%", "crdo_10q"),
    "crdo_inventory": (397.2, "USDm", "crdo_10q"),
    "crdo_inventory_may26": (250.8, "USDm", "crdo_10q"),
    "crdo_purchase_commitments": (332.5, "USDm", "crdo_10q"),
    "crdo_capacity_deposits": (113.7, "USDm", "crdo_10q"),
    # Marvell FQ3 FY27 (quarter ended 2026-10-31)
    "mrvl_dc": (2650.0, "USDm", "mrvl_call"),
    "mrvl_dc_yoy_pct": (75.0, "%", "mrvl_call"),
    "mrvl_q4_guide_mid": (3900.0, "USDm", "mrvl_call"),
    "mrvl_fy28_rev_floor": (22000.0, "USDm", "mrvl_call"),
    "mrvl_inventory": (1640.0, "USDm", "mrvl_call"),
    "mrvl_prepay_fy27": (1000.0, "USDm", "mrvl_call"),
    "mrvl_nongaap_gm": (58.4, "%", "mrvl_call"),
    # Broadcom FQ4 FY26 (quarter ended 2026-11-01)
    "avgo_semis": (26500.0, "USDm", "avgo_pr"),
    "avgo_ai": (22300.0, "USDm", "avgo_call"),
    "avgo_ai_yoy_pct": (245.0, "%", "avgo_call"),
    "avgo_q1fy27_guide": (38700.0, "USDm", "avgo_pr"),
    "avgo_q1fy27_ai_guide": (26000.0, "USDm", "avgo_pr"),
    "avgo_fy27_ai_guide": (125000.0, "USDm", "avgo_call"),
    # Arista Q3 2026
    "anet_q4_guide_lo": (3900.0, "USDm", "anet_call"),
    "anet_q4_guide_hi": (4000.0, "USDm", "anet_call"),
    "anet_fy26": (13300.0, "USDm", "anet_sa"),
    "anet_fy27": (18500.0, "USDm", "anet_sa"),
    "anet_ai_2026": (3500.0, "USDm", "anet_sa"),
    "anet_ai_2027": (7000.0, "USDm", "anet_sa"),
    "anet_purchase_commitments": (11400.0, "USDm", "anet_call"),
    "anet_purchase_commitments_q2": (9700.0, "USDm", "anet_call"),
    "anet_deferred_current": (5102.2, "USDm", "anet_pr"),
    "anet_deferred_noncurrent": (1737.3, "USDm", "anet_pr"),
    "anet_inventory": (3210.0, "USDm", "anet_call"),
    "anet_nongaap_gm": (64.0, "%", "anet_pr"),
    # NVIDIA FQ3 FY27 (quarter ended 2026-10-25)
    "nvda_rev": (115800.0, "USDm", "nvda_pr"),
    "nvda_dc": (107600.0, "USDm", "nvda_pr"),
    "nvda_networking_floor": (21000.0, "USDm", "nvda_net"),
    "nvda_networking_fy26q3": (8200.0, "USDm", "nvda_fy26q3_pr"),
    "nvda_q4_guide": (130000.0, "USDm", "nvda_pr"),
    "nvda_purchase_commitments": (390000.0, "USDm", "nvda_call_tiger"),
    "nvda_purchase_commitments_prev": (279000.0, "USDm", "nvda_call_tiger"),
    "nvda_nongaap_gm": (74.9, "%", "nvda_pr"),
    # Celestica Q3 2026
    "cls_rev": (5830.0, "USDm", "cls_pr"),
    "cls_rev_yago": (3190.0, "USDm", "cls_pr"),
    "cls_q4_guide_lo": (6275.0, "USDm", "cls_pr"),
    "cls_q4_guide_hi": (6575.0, "USDm", "cls_pr"),
    "cls_2026": (21000.0, "USDm", "cls_pr"),
    "cls_2027": (40000.0, "USDm", "cls_pr"),
    "cls_networking_q3": (3260.0, "USDm", "cls_sec"),
    "cls_networking_q3_yago": (1940.0, "USDm", "cls_sec"),
    "cls_inventory": (4500.0, "USDm", "cls_sec"),
    # Corning Q3 2026
    "glw_optical": (2380.0, "USDm", "glw_pr"),
    "glw_optical_yoy_pct": (44.0, "%", "glw_pr"),
    "glw_optical_net_income": (532.0, "USDm", "glw_pr"),
    # Amphenol Q3 2026
    "aph_rev": (10229.7, "USDm", "aph_q"),
    "aph_orders": (12170.0, "USDm", "aph_q"),
    "aph_q4_guide_lo": (10300.0, "USDm", "aph_q"),
    "aph_q4_guide_hi": (10500.0, "USDm", "aph_q"),
    # Chinese module makers, Q3 2026 (RMB millions)
    "inno_rev": (27769.0, "RMBm", "inno_q3"),
    "inno_rev_yoy_pct": (171.83, "%", "inno_q3"),
    "inno_np": (8587.0, "RMBm", "inno_q3"),
    "inno_inventory": (23900.0, "RMBm", "cn_q3"),
    "inno_gm": (46.6, "%", "cn_q3"),
    "eopt_rev": (10940.0, "RMBm", "cn_q3"),
    "eopt_rev_yoy_pct": (80.3, "%", "cn_q3"),
    "eopt_rev_qoq_pct": (-12.98, "%", "cn_q3"),
    "eopt_np": (3843.0, "RMBm", "cn_q3"),
    "eopt_inventory": (17400.0, "RMBm", "cn_q3"),
    "eopt_gm": (46.3, "%", "cn_q3"),
    "tfc_rev": (1923.0, "RMBm", "cn_q3"),
    "tfc_rev_yoy_pct": (31.5, "%", "cn_q3"),
    "tfc_np": (879.0, "RMBm", "cn_q3"),
    "tfc_gm": (65.0, "%", "cn_q3"),
    # Industry trackers
    "tf_laser_capacity_m_per_month": (50.7, "million lasers/month (EML + CW-DFB, 2026)", "tf_laser"),
    "tf_fiber_shortfall": (180.0, "million fiber-km (2026)", "tf_fiber"),
    "tf_fiber_demand": (577.0, "million fiber-km (2026)", "tf_fiber"),
    "tf_ai_xcvr_2025": (16.5, "USD bn", "tf_xcvr"),
    "tf_ai_xcvr_2026": (26.0, "USD bn", "tf_xcvr"),
    "cignal_16t_2026_floor": (10.0, "million units (2026, 'more than')", "cignal_1q26"),
    "lc_eth_growth_2026_pct": (120.0, "%", "lc_oct"),
    "lc_eth_growth_2027_pct": (76.0, "%", "lc_oct"),
    "gs_16t_2027": (71.4, "million units", "sellside_16t"),
    "ms_16t_2027": (79.0, "million units", "sellside_16t"),
}


def v(key: str) -> float:
    return F[key][0]


def src(*keys: str) -> list[dict]:
    out, seen = [], set()
    for k in keys:
        s = F[k][2] if k in F else k
        if s in seen:
            continue
        seen.add(s)
        if s == "rh":
            out.append({"source": RH_SOURCE})
        else:
            url, d = SOURCES[s]
            out.append({"source": url, "date": d})
    return out


def pct(x: float) -> float:
    return round(100.0 * x, 1)


# ---------------------------------------------------------------------------------------------
# Part 1: Robinhood quarterly financials.
# ---------------------------------------------------------------------------------------------

def load_rh() -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    with open(RAW_CSV, newline="") as fh:
        for r in csv.DictReader(fh):
            row = {
                "symbol": r["symbol"],
                "fy": int(r["fiscal_year"]),
                "fq": int(r["fiscal_quarter"]),
                "end": date.fromisoformat(r["period_end_date"]),
                "rev": float(r["revenue"]) / 1e6,
                "gp": float(r["gross_profit"]) / 1e6 if r["gross_profit"] not in ("", None) else None,
                "ni": float(r["net_income"]) / 1e6 if r["net_income"] not in ("", None) else None,
            }
            by.setdefault(row["symbol"], []).append(row)
    for s in by:
        by[s].sort(key=lambda x: x["end"], reverse=True)
    return by


def rh_row(by: dict, sym: str, fy: int, fq: int) -> dict:
    hits = [r for r in by[sym] if r["fy"] == fy and r["fq"] == fq]
    assert len(hits) == 1, (sym, fy, fq, hits)
    return hits[0]


def company_metrics(q: list[dict]) -> dict:
    assert len(q) >= 9, (q[0]["symbol"], len(q))
    cur, prev, ya, ya2 = q[0], q[1], q[4], q[8]
    # Data sanity: the year-ago rows must be the same fiscal quarter, one and two years earlier.
    assert ya["fq"] == cur["fq"] and ya["fy"] == cur["fy"] - 1, (cur, ya)
    assert ya2["fq"] == cur["fq"] and ya2["fy"] == cur["fy"] - 2, (cur, ya2)
    assert 350 <= (cur["end"] - ya["end"]).days <= 380, (cur, ya)
    # Consecutive quarters: no gap longer than ~100 days between adjacent rows.
    for a, b in zip(q[:8], q[1:9]):
        assert 80 <= (a["end"] - b["end"]).days <= 100, (a, b)
    gm = lambda r: (r["gp"] / r["rev"]) if r["gp"] is not None else None  # noqa: E731
    ttm = sum(r["rev"] for r in q[0:4])
    ttm_prev = sum(r["rev"] for r in q[4:8])
    inc_gm = None
    if cur["gp"] is not None and ya["gp"] is not None and cur["rev"] != ya["rev"]:
        inc_gm = (cur["gp"] - ya["gp"]) / (cur["rev"] - ya["rev"])
    return {
        "symbol": cur["symbol"],
        "fiscal_period": f"FY{cur['fy']} Q{cur['fq']}",
        "period_end": cur["end"].isoformat(),
        "revenue_usdm": round(cur["rev"], 1),
        "revenue_yago_usdm": round(ya["rev"], 1),
        "rev_yoy_pct": pct(cur["rev"] / ya["rev"] - 1),
        "rev_qoq_pct": pct(cur["rev"] / prev["rev"] - 1),
        "rev_2y_multiple": round(cur["rev"] / ya2["rev"], 2),
        "ttm_rev_usdm": round(ttm, 1),
        "ttm_yoy_pct": pct(ttm / ttm_prev - 1),
        "gaap_gm_pct": pct(gm(cur)) if gm(cur) is not None else None,
        "gaap_gm_yago_pct": pct(gm(ya)) if gm(ya) is not None else None,
        "gaap_gm_2yago_pct": pct(gm(ya2)) if gm(ya2) is not None else None,
        "gm_change_yoy_pp": (round(100 * (gm(cur) - gm(ya)), 1)
                             if gm(cur) is not None and gm(ya) is not None else None),
        "incremental_gm_yoy_pct": pct(inc_gm) if inc_gm is not None else None,
        "net_income_usdm": round(cur["ni"], 1) if cur["ni"] is not None else None,
    }


# Which layer of the stack each name sits in (for the margin-capture table).
LAYER = {
    "LITE": "lasers / components (InP) + OCS",
    "COHR": "lasers + transceivers (vertically integrated)",
    "AAOI": "transceivers (lasers in-house)",
    "CIEN": "coherent DCI systems + modules",
    "CRDO": "SerDes / DSP / AEC",
    "MRVL": "DSP / custom silicon",
    "ALAB": "retimers / scale-up switching",
    "AVGO": "switch silicon + custom XPU + lasers",
    "ANET": "Ethernet switches",
    "CSCO": "switches / routers / optics",
    "NVDA": "GPU platform + NVLink / InfiniBand / Spectrum-X",
    "GLW": "fiber and cable",
    "KEYS": "test and measurement",
    "MU": "memory (comparison: the other shortage)",
}


def part1(by: dict) -> tuple[list[dict], dict]:
    table = []
    for sym in by:
        m = company_metrics(by[sym])
        m["layer"] = LAYER.get(sym, "")
        table.append(m)
    table.sort(key=lambda r: -r["rev_yoy_pct"])
    extra = {}
    # LITE gross margin path (pricing power test).
    lt = [r for r in table if r["symbol"] == "LITE"][0]
    extra["lite_gaap_gm_path"] = {
        "value_pct": {"FQ1 FY25": lt["gaap_gm_2yago_pct"], "FQ1 FY26": lt["gaap_gm_yago_pct"],
                      "FQ1 FY27": lt["gaap_gm_pct"]},
        "how": "gross_profit / revenue, Robinhood quarterly rows",
        "sources": src("rh"),
    }
    # CIEN FY26 revenue from the four quarters.
    cien_fy26 = sum(rh_row(by, "CIEN", 2026, q)["rev"] for q in (1, 2, 3, 4))
    extra["cien_fy26_revenue_usdm"] = {"value": round(cien_fy26, 1),
                                       "how": "sum of CIEN FY2026 Q1..Q4 revenue", "sources": src("rh")}
    # AAOI 9-month revenue (for capex intensity).
    aaoi_9m = sum(rh_row(by, "AAOI", 2026, q)["rev"] for q in (1, 2, 3))
    extra["aaoi_9m_revenue_usdm"] = {"value": round(aaoi_9m, 1),
                                     "how": "sum of AAOI 2026 Q1..Q3 revenue", "sources": src("rh")}
    # MRVL FY27 revenue = Q1..Q3 actual + Q4 guide.
    mrvl_fy27 = sum(rh_row(by, "MRVL", 2027, q)["rev"] for q in (1, 2, 3)) + v("mrvl_q4_guide_mid")
    extra["mrvl_fy27_revenue_implied_usdm"] = {"value": round(mrvl_fy27, 1),
                                               "how": "MRVL FY2027 Q1..Q3 actual + Q4 guide midpoint",
                                               "sources": src("rh", "mrvl_q4_guide_mid")}
    return table, extra


# ---------------------------------------------------------------------------------------------
# Part 2: sourced figures and ratios.
# ---------------------------------------------------------------------------------------------

def part2(by: dict, extra: dict) -> dict:
    out: dict[str, dict] = {}

    def put(name, value, how, keys, unit=""):
        out[name] = {"value": value, "unit": unit, "how": how, "sources": src(*keys)}

    # Guidance-implied growth for the next reported quarter (guide midpoint vs actual).
    guides = [
        # name, sym, guide lo, guide hi, (fy, fq) of the same quarter a year earlier
        ("LITE FQ2 FY27 (Dec-2026 qtr)", "LITE", "lite_q2fy27_guide_lo", "lite_q2fy27_guide_hi", (2026, 2)),
        ("COHR FQ2 FY27 (Dec-2026 qtr)", "COHR", "cohr_q2fy27_guide_lo", "cohr_q2fy27_guide_hi", (2026, 2)),
        ("AAOI Q4 2026", "AAOI", "aaoi_q4_guide_lo", "aaoi_q4_guide_hi", (2025, 4)),
        ("CRDO FQ3 FY27 (Jan-2027 qtr)", "CRDO", "crdo_q3_guide_lo", "crdo_q3_guide_hi", (2026, 3)),
        ("ANET Q4 2026", "ANET", "anet_q4_guide_lo", "anet_q4_guide_hi", (2025, 4)),
    ]
    rows = []
    for label, sym, lo, hi, (yfy, yfq) in guides:
        mid = (v(lo) + v(hi)) / 2
        yago = rh_row(by, sym, yfy, yfq)["rev"]
        last = by[sym][0]["rev"]
        rows.append({"quarter": label, "guide_mid_usdm": mid, "yago_usdm": round(yago, 1),
                     "implied_yoy_pct": pct(mid / yago - 1), "implied_qoq_pct": pct(mid / last - 1),
                     "sources": src(lo, "rh")})
    # Point guides.
    for label, sym, key, (yfy, yfq), last in [
        ("CIEN FQ1 FY27 (Jan-2027 qtr)", "CIEN", "cien_q1fy27_guide_mid", (2026, 1), None),
        ("MRVL FQ4 FY27 (Jan-2027 qtr)", "MRVL", "mrvl_q4_guide_mid", (2026, 4), None),
        ("AVGO FQ1 FY27 (Jan-2027 qtr)", "AVGO", "avgo_q1fy27_guide", (2026, 1), None),
        ("NVDA FQ4 FY27 (Jan-2027 qtr)", "NVDA", "nvda_q4_guide", (2026, 4), v("nvda_rev")),
    ]:
        mid = v(key)
        yago = rh_row(by, sym, yfy, yfq)["rev"]
        lastv = last if last is not None else by[sym][0]["rev"]
        rows.append({"quarter": label, "guide_mid_usdm": mid, "yago_usdm": round(yago, 1),
                     "implied_yoy_pct": pct(mid / yago - 1), "implied_qoq_pct": pct(mid / lastv - 1),
                     "sources": src(key, "rh")})
    # Guides where Robinhood lacks the year-ago quarter: QoQ only.
    for label, lo, hi, last_key in [("FN FQ2 FY27 (Dec-2026 qtr)", "fn_q2_guide_lo", "fn_q2_guide_hi", "fn_rev"),
                                    ("CLS Q4 2026", "cls_q4_guide_lo", "cls_q4_guide_hi", "cls_rev"),
                                    ("APH Q4 2026", "aph_q4_guide_lo", "aph_q4_guide_hi", "aph_rev")]:
        mid = (v(lo) + v(hi)) / 2
        rows.append({"quarter": label, "guide_mid_usdm": mid, "yago_usdm": None, "implied_yoy_pct": None,
                     "implied_qoq_pct": pct(mid / v(last_key) - 1), "sources": src(lo, last_key)})
    out["guidance_implied_growth"] = {"value": rows, "unit": "",
                                      "how": "guide midpoint / same quarter a year earlier - 1; guide midpoint / "
                                             "latest reported quarter - 1", "sources": []}

    # Annual guides.
    cien_fy26 = extra["cien_fy26_revenue_usdm"]["value"]
    put("cien_fy27_guided_growth_pct",
        {"mid": pct(v("cien_fy27_guide_mid") / cien_fy26 - 1),
         "low": pct((v("cien_fy27_guide_mid") - v("cien_fy27_guide_halfwidth")) / cien_fy26 - 1),
         "high": pct((v("cien_fy27_guide_mid") + v("cien_fy27_guide_halfwidth")) / cien_fy26 - 1)},
        "FY27 guide ($8.6B +/- $0.2B) / FY26 revenue (sum of RH quarters) - 1", ["cien_fy27_guide_mid", "rh"], "%")
    put("cien_backlog_cover",
        {"years_of_fy27_guide": round(v("cien_backlog") / v("cien_fy27_guide_mid"), 2),
         "years_of_fy26_revenue": round(v("cien_backlog") / cien_fy26, 2)},
        "backlog $10.9B / FY27 guide midpoint; / FY26 revenue", ["cien_backlog", "cien_fy27_guide_mid", "rh"], "years")
    put("cien_optical_share_pct", pct(v("cien_optical") / rh_row(by, "CIEN", 2026, 4)["rev"]),
        "Optical Networking / total FQ4 FY26 revenue", ["cien_optical", "rh"], "%")
    cien_q4 = rh_row(by, "CIEN", 2026, 4)["rev"]
    put("cien_eo_consistency_check",
        {"usdm_implied_by_3.4pts": round(v("cien_eo_gm_pts") / 100 * cien_q4, 1),
         "gm_pts_implied_by_128m": round(100 * v("cien_eo_charge") / cien_q4, 1)},
        "the press release says ~3.4 pts; a secondary site says $128M; the two do not reconcile "
        "($128M would be ~7.1 pts of Q4 revenue)", ["cien_eo_gm_pts", "cien_eo_charge", "rh"], "")
    cien_fy25 = sum(rh_row(by, "CIEN", 2025, q)["rev"] for q in (1, 2, 3, 4))
    put("cien_fy26_growth_pct", pct(cien_fy26 / cien_fy25 - 1), "FY26 / FY25 revenue - 1 (RH quarters)",
        ["rh"], "%")
    put("anet_fy27_growth_pct", pct(v("anet_fy27") / v("anet_fy26") - 1), "FY27 ~$18.5B / FY26 ~$13.3B - 1",
        ["anet_fy27", "anet_fy26"], "%")
    put("anet_ai_networking_multiple_2027", round(v("anet_ai_2027") / v("anet_ai_2026"), 2),
        "AI networking 2027 ~$7B / 2026 ~$3.5B", ["anet_ai_2027"], "x")
    anet_q3 = rh_row(by, "ANET", 2026, 3)["rev"]
    put("anet_commitments_cover_quarters", round(v("anet_purchase_commitments") / anet_q3, 2),
        "purchase commitments $11.4B / Q3 revenue", ["anet_purchase_commitments", "rh"], "quarters")
    put("anet_commitments_qoq_pct", pct(v("anet_purchase_commitments") / v("anet_purchase_commitments_q2") - 1),
        "purchase commitments Q3 / Q2 - 1", ["anet_purchase_commitments"], "%")
    put("anet_deferred_revenue_total_usdm", round(v("anet_deferred_current") + v("anet_deferred_noncurrent"), 1),
        "current + non-current deferred revenue", ["anet_deferred_current"], "USDm")
    put("anet_deferred_cover_quarters",
        round((v("anet_deferred_current") + v("anet_deferred_noncurrent")) / anet_q3, 2),
        "total deferred revenue / Q3 revenue", ["anet_deferred_current", "rh"], "quarters")
    put("cls_2027_growth_pct", pct(v("cls_2027") / v("cls_2026") - 1), "2027 outlook $40.0B / 2026 $21.0B - 1",
        ["cls_2027"], "%")
    put("cls_q3_growth_pct", pct(v("cls_rev") / v("cls_rev_yago") - 1), "Q3 2026 / Q3 2025 - 1", ["cls_rev"], "%")
    put("cls_networking_q3_growth_pct", pct(v("cls_networking_q3") / v("cls_networking_q3_yago") - 1),
        "CCS Networking Q3 2026 / Q3 2025 - 1 (secondary)", ["cls_networking_q3"], "%")
    put("fn_rev_growth_pct", pct(v("fn_rev") / v("fn_rev_yago") - 1), "FQ1 FY27 / FQ1 FY26 - 1", ["fn_rev"], "%")
    put("fn_dc_share_pct", pct(v("fn_dc_rev") / v("fn_rev")), "data-center revenue / total (secondary)",
        ["fn_dc_rev", "fn_rev"], "%")
    put("aph_book_to_bill", round(v("aph_orders") / v("aph_rev"), 2), "orders / sales Q3 2026", ["aph_orders"], "x")

    # Segment growth and shares.
    lite_q = rh_row(by, "LITE", 2027, 1)["rev"]
    put("lite_components_share_pct", pct(v("lite_components") / lite_q), "Components / total FQ1 FY27",
        ["lite_components", "rh"], "%")
    cohr_q = rh_row(by, "COHR", 2027, 1)["rev"]
    put("cohr_dc_share_pct", pct(v("cohr_dc_comms") / cohr_q), "Datacenter & Communications / total FQ1 FY27",
        ["cohr_dc_comms", "rh"], "%")
    put("cohr_capex_to_revenue_pct", pct(v("cohr_capex_q") / cohr_q), "quarterly capex / revenue FQ1 FY27",
        ["cohr_capex_q", "rh"], "%")
    aaoi_q = rh_row(by, "AAOI", 2026, 3)["rev"]
    put("aaoi_dc_growth_pct", pct(v("aaoi_dc") / v("aaoi_dc_yago") - 1), "datacenter Q3 2026 / Q3 2025 - 1",
        ["aaoi_dc"], "%")
    put("aaoi_top3_pct", v("aaoi_top1_pct") + v("aaoi_top2_pct") + v("aaoi_top3_pct"),
        "41% + 28% + 23% (10-Q)", ["aaoi_top1_pct"], "%")
    put("aaoi_capex_to_revenue_9m", round(v("aaoi_ppe_9m") / extra["aaoi_9m_revenue_usdm"]["value"], 2),
        "9-month PP&E purchases / 9-month revenue", ["aaoi_ppe_9m", "rh"], "x")
    put("aaoi_receivables_cover_quarters", round(v("aaoi_ar") / aaoi_q, 2),
        "accounts receivable / Q3 revenue", ["aaoi_ar", "rh"], "quarters")
    put("aaoi_receivable_one_customer_share_pct", pct(v("aaoi_ar_one_customer") / v("aaoi_ar")),
        "receivable from Digicomm International / total receivables (10-Q)", ["aaoi_ar_one_customer"], "%")
    mrvl_q = rh_row(by, "MRVL", 2027, 3)["rev"]
    put("mrvl_dc_share_pct", pct(v("mrvl_dc") / mrvl_q), "data center / total FQ3 FY27", ["mrvl_dc", "rh"], "%")
    put("mrvl_fy28_floor_growth_pct", pct(v("mrvl_fy28_rev_floor") / extra["mrvl_fy27_revenue_implied_usdm"]["value"] - 1),
        "FY28 '>$22B' / FY27 (Q1-Q3 actual + Q4 guide) - 1", ["mrvl_fy28_rev_floor", "rh"], "%")
    put("mrvl_prepay_share_of_fy27_rev_pct",
        pct(v("mrvl_prepay_fy27") / extra["mrvl_fy27_revenue_implied_usdm"]["value"]),
        "~$1B capacity prepayments / implied FY27 revenue", ["mrvl_prepay_fy27", "rh"], "%")
    avgo_q = rh_row(by, "AVGO", 2026, 4)["rev"]
    put("avgo_ai_share_of_revenue_pct", pct(v("avgo_ai") / avgo_q), "AI semis / total FQ4 FY26",
        ["avgo_ai", "rh"], "%")
    put("avgo_ai_yago_implied_usdm", round(v("avgo_ai") / (1 + v("avgo_ai_yoy_pct") / 100), 0),
        "AI semis / (1 + 245%)", ["avgo_ai"], "USDm")
    put("avgo_fy27_ai_avg_q_rest_usdm", round((v("avgo_fy27_ai_guide") - v("avgo_q1fy27_ai_guide")) / 3, 0),
        "(FY27 AI $125B - Q1 AI guide $26B) / 3 = average AI revenue needed in Q2-Q4", ["avgo_fy27_ai_guide",
                                                                                        "avgo_q1fy27_ai_guide"], "USDm")
    put("avgo_fy27_ai_vs_q4_runrate", round(v("avgo_fy27_ai_guide") / (4 * v("avgo_ai")), 2),
        "FY27 AI guide / (4 x FQ4 FY26 AI)", ["avgo_fy27_ai_guide", "avgo_ai"], "x")
    put("nvda_networking_yoy_floor_pct", pct(v("nvda_networking_floor") / v("nvda_networking_fy26q3") - 1),
        "'more than $21B' / $8.2B a year earlier - 1 (a floor)", ["nvda_networking_floor", "nvda_networking_fy26q3"],
        "%")
    put("nvda_networking_share_of_dc_floor_pct", pct(v("nvda_networking_floor") / v("nvda_dc")),
        "networking floor / Data Center revenue", ["nvda_networking_floor", "nvda_dc"], "%")
    put("nvda_commitments_qoq_pct", pct(v("nvda_purchase_commitments") / v("nvda_purchase_commitments_prev") - 1),
        "purchase commitments $390B / $279B - 1", ["nvda_purchase_commitments"], "%")
    put("nvda_commitments_cover_quarters", round(v("nvda_purchase_commitments") / v("nvda_q4_guide"), 2),
        "purchase commitments / Q4 revenue guide", ["nvda_purchase_commitments", "nvda_q4_guide"], "quarters")
    glw_q = rh_row(by, "GLW", 2026, 3)["rev"]
    put("glw_optical_share_pct", pct(v("glw_optical") / glw_q), "Optical Communications / GAAP sales Q3 2026",
        ["glw_optical", "rh"], "%")
    put("glw_optical_net_margin_pct", pct(v("glw_optical_net_income") / v("glw_optical")),
        "segment net income / segment sales", ["glw_optical_net_income"], "%")
    crdo_q = rh_row(by, "CRDO", 2027, 2)["rev"]
    crdo_q4fy26 = rh_row(by, "CRDO", 2026, 4)["rev"]
    put("crdo_inventory_cover_quarters", {"2026-10-31": round(v("crdo_inventory") / crdo_q, 2),
                                          "2026-05-02": round(v("crdo_inventory_may26") / crdo_q4fy26, 2)},
        "inventory / quarterly revenue at each date", ["crdo_inventory", "rh"], "quarters")
    put("crdo_inventory_growth_pct", pct(v("crdo_inventory") / v("crdo_inventory_may26") - 1),
        "inventory 2026-10-31 / 2026-05-02 - 1", ["crdo_inventory"], "%")
    put("crdo_revenue_growth_same_window_pct", pct(crdo_q / crdo_q4fy26 - 1),
        "revenue FQ2 FY27 / FQ4 FY26 - 1 (same two-quarter window)", ["rh"], "%")
    aaoi_q4_25 = rh_row(by, "AAOI", 2025, 4)["rev"]
    put("aaoi_inventory_multiple_since_dec25", round(v("aaoi_inventory") / v("aaoi_inventory_dec25"), 2),
        "inventory 2026-09-30 / inventory 2025-12-31", ["aaoi_inventory"], "x")
    lite_rows = by["LITE"]
    lite_gm = lambda r: 100 * r["gp"] / r["rev"]  # noqa: E731
    put("lite_gaap_gm_change_pp", {"1y": round(lite_gm(lite_rows[0]) - lite_gm(lite_rows[4]), 1),
                                   "2y": round(lite_gm(lite_rows[0]) - lite_gm(lite_rows[8]), 1)},
        "GAAP gross margin FQ1 FY27 minus FQ1 FY26 and minus FQ1 FY25", ["rh"], "pp")
    put("mrvl_q4_guide_low_usdm", round(v("mrvl_q4_guide_mid") * 0.95, 1),
        "$3.9B guide minus 5% (the low end of '+/- 5%')", ["mrvl_q4_guide_mid"], "USDm")
    put("aaoi_inventory_cover_quarters", {"2026-09-30": round(v("aaoi_inventory") / aaoi_q, 2),
                                          "2025-12-31": round(v("aaoi_inventory_dec25") / aaoi_q4_25, 2)},
        "inventory / quarterly revenue at each date", ["aaoi_inventory", "rh"], "quarters")
    put("inventory_cover_quarters_latest",
        {"MRVL": round(v("mrvl_inventory") / mrvl_q, 2), "ANET": round(v("anet_inventory") / anet_q3, 2),
         "CLS": round(v("cls_inventory") / v("cls_rev"), 2), "Innolight": round(v("inno_inventory") / v("inno_rev"), 2),
         "Eoptolink": round(v("eopt_inventory") / v("eopt_rev"), 2)},
        "inventory / latest quarterly revenue (same currency)",
        ["mrvl_inventory", "anet_inventory", "cls_inventory", "inno_inventory", "eopt_inventory", "rh"], "quarters")

    # Chinese makers.
    put("inno_rev_yago_implied_rmbm", round(v("inno_rev") / (1 + v("inno_rev_yoy_pct") / 100), 0),
        "Q3 revenue / (1 + 171.83%)", ["inno_rev"], "RMBm")
    put("eopt_rev_prev_q_implied_rmbm", round(v("eopt_rev") / (1 + v("eopt_rev_qoq_pct") / 100), 0),
        "Q3 revenue / (1 - 12.98%)", ["eopt_rev"], "RMBm")
    put("cn_net_margin_pct", {"Innolight": pct(v("inno_np") / v("inno_rev")),
                              "Eoptolink": pct(v("eopt_np") / v("eopt_rev")),
                              "TFC": pct(v("tfc_np") / v("tfc_rev"))},
        "net profit / revenue, Q3 2026", ["inno_np", "eopt_np"], "%")
    put("inno_to_eopt_revenue_ratio", round(v("inno_rev") / v("eopt_rev"), 2), "Q3 revenue ratio",
        ["inno_rev", "eopt_rev"], "x")

    # Industry trackers.
    put("fiber_shortfall_share_pct", pct(v("tf_fiber_shortfall") / v("tf_fiber_demand")),
        "2026 shortfall / 2026 demand", ["tf_fiber_shortfall"], "%")
    put("laser_capacity_2026_annualized_m", round(12 * v("tf_laser_capacity_m_per_month"), 1),
        "50.7M/month x 12 (EML + CW-DFB)", ["tf_laser_capacity_m_per_month"], "million lasers/yr")
    put("ai_xcvr_market_growth_2026_pct", pct(v("tf_ai_xcvr_2026") / v("tf_ai_xcvr_2025") - 1),
        "TrendForce $26B / $16.5B - 1", ["tf_ai_xcvr_2026"], "%")
    put("lc_eth_xcvr_2027_vs_2025_multiple",
        round((1 + v("lc_eth_growth_2026_pct") / 100) * (1 + v("lc_eth_growth_2027_pct") / 100), 2),
        "(1 + 120%) x (1 + 76%)", ["lc_eth_growth_2026_pct"], "x")
    put("sellside_16t_2027_vs_2026_multiple_max",
        {"GS": round(v("gs_16t_2027") / v("cignal_16t_2026_floor"), 1),
         "MS": round(v("ms_16t_2027") / v("cignal_16t_2026_floor"), 1)},
        "2027 sell-side 1.6T units / 2026 '>10M' (an upper bound because the 2026 figure is a floor)",
        ["gs_16t_2027", "cignal_16t_2026_floor"], "x")
    return out


# ---------------------------------------------------------------------------------------------
# Part 3: illustrative arithmetic on stated assumptions (not facts, not fitted).
# ---------------------------------------------------------------------------------------------

def part3() -> dict:
    out = {}
    # (a) Laser count for 2027 1.6T volumes. 1.6T-DR8 = 8 optical lanes of 200G.
    # Assumed lasers per module: 8 (one EML per lane), 4 (one CW laser shared by 2 lanes, silicon
    # photonics), 2 (one CW laser shared by 4 lanes). These sharing ratios are ASSUMPTIONS for
    # illustration, not sourced design data.
    cap = 12 * v("tf_laser_capacity_m_per_month")
    rows = []
    for who, units in (("GS", v("gs_16t_2027")), ("MS", v("ms_16t_2027"))):
        for lpm in (2, 4, 8):
            need = units * lpm
            rows.append({"forecast": who, "units_m": units, "lasers_per_module_assumed": lpm,
                         "lasers_needed_m": round(need, 1),
                         "share_of_2026_annualized_capacity_pct": pct(need / cap)})
    out["laser_count_scenarios_2027_16T_only"] = {
        "value": rows,
        "how": "units x assumed lasers per module, vs 2026 EML+CW capacity x 12; ignores 800G, CPO, "
               "telecom and 2027 capacity additions",
        "sources": src("gs_16t_2027", "tf_laser_capacity_m_per_month"),
        "label": "ILLUSTRATIVE; lasers-per-module values are assumptions",
    }
    # (b) Leveraged-fund break-even and Kelly leverage on a grid of ASSUMED annual volatilities.
    # g_L - g_1 = (L-1) * [(mu - r - s) - (L+1) sigma^2 / 2] - (ER_L - ER_1)
    # L beats 1x iff  mu - r - s > (L+1) sigma^2 / 2 + (ER_L - ER_1)/(L-1)
    # Kelly L* = (mu - r - s) / sigma^2  ->  L* >= L needs mu - r - s >= L sigma^2.
    grid = []
    for sigma in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        for L in (2, 3):
            for d_er in (0.0, 0.01):
                grid.append({
                    "sigma_assumed": sigma, "L": L, "extra_expense_ratio_assumed": d_er,
                    "breakeven_excess_drift_vs_1x_pct": pct((L + 1) * sigma ** 2 / 2 + d_er / (L - 1)),
                    "excess_drift_for_kelly_L_pct": pct(L * sigma ** 2),
                })
    out["letf_breakeven_grid"] = {
        "value": grid,
        "how": "pure formula from the shared context (g_L = r + L(mu-r) - L^2 sigma^2/2 - (L-1)s - ER); "
               "'excess drift' means mu - r - s (arithmetic drift less T-bill less financing spread); "
               "sigma values are assumptions, not measured",
        "sources": [],
        "label": "ASSUMED PARAMETERS; no fund or rule return computed",
    }
    # (c) Worked example: an optics name with an assumed sigma of 0.60 and assumed excess drift 0.30.
    sigma, ex = 0.60, 0.30
    gap2 = (2 - 1) * (ex - 3 * sigma ** 2 / 2) - 0.01
    out["letf_worked_example"] = {
        "value": {"sigma": sigma, "excess_drift": ex, "kelly_L": round(ex / sigma ** 2, 2),
                  "g2_minus_g1_pct_per_yr": pct(gap2)},
        "how": "Kelly L* = ex / sigma^2; g_2 - g_1 = (ex - 1.5 sigma^2) - 1% extra ER",
        "sources": [], "label": "ASSUMED PARAMETERS",
    }
    return out


def main() -> None:
    by = load_rh()
    table, extra = part1(by)
    p2 = part2(by, extra)
    p3 = part3()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        for r in table:
            w.writerow(r)
    result = {
        "as_of": "2026-12-17 23:40 ET",
        "hygiene": "No price or volume data read; nothing here is holdout-informed. No leveraged-fund or "
                   "trading-rule return computed.",
        "rh_source": RH_SOURCE,
        "company_table": table,
        "derived_from_rh": extra,
        "sourced_ratios": p2,
        "illustrative": p3,
        "inputs": {k: {"value": val, "unit": unit, "source": SOURCES[s][0], "date": SOURCES[s][1]}
                   for k, (val, unit, s) in F.items()},
    }
    OUT_JSON.write_text(json.dumps(result, indent=1, default=str) + "\n")

    # Console summary.
    print(f"{'sym':5} {'period':10} {'rev $m':>9} {'YoY%':>7} {'QoQ%':>6} {'2y x':>5} {'GM%':>5} "
          f"{'GMya':>5} {'GM2y':>5} {'dGMpp':>6} {'incGM%':>6}")
    for r in table:
        print(f"{r['symbol']:5} {r['fiscal_period']:10} {r['revenue_usdm']:9.1f} {r['rev_yoy_pct']:7.1f} "
              f"{r['rev_qoq_pct']:6.1f} {r['rev_2y_multiple']:5.2f} {r['gaap_gm_pct'] or float('nan'):5.1f} "
              f"{r['gaap_gm_yago_pct'] or float('nan'):5.1f} {r['gaap_gm_2yago_pct'] or float('nan'):5.1f} "
              f"{r['gm_change_yoy_pp'] if r['gm_change_yoy_pp'] is not None else float('nan'):6.1f} "
              f"{r['incremental_gm_yoy_pct'] if r['incremental_gm_yoy_pct'] is not None else float('nan'):6.1f}")
    print()
    for k, d in extra.items():
        print(k, "=", d.get("value", d.get("value_pct")))
    print()
    for row in p2["guidance_implied_growth"]["value"]:
        print(f"{row['quarter']:32} mid {row['guide_mid_usdm']:>9.1f}  yago {row['yago_usdm']}  "
              f"YoY {row['implied_yoy_pct']}  QoQ {row['implied_qoq_pct']}")
    print()
    for k, d in p2.items():
        if k == "guidance_implied_growth":
            continue
        print(f"{k} = {d['value']} {d['unit']}")
    print()
    for row in p3["laser_count_scenarios_2027_16T_only"]["value"]:
        print(row)
    print(p3["letf_worked_example"]["value"])
    for row in p3["letf_breakeven_grid"]["value"]:
        if row["extra_expense_ratio_assumed"] == 0.01:
            print(row)
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)} and {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
