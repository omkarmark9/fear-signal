"""Part B, 19.2 "universe": the weekly rule of LIVE_LETF section 4 (fyl_universe.py) on a small synthetic tree.

Floors, median ADV, price, seasoning, capacity, pair-leader ties, groups, tags, the cross_asset exclusion, near_floor,
halted, and the summary's entries and exits."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_universe as UV
import fyl_world as W

SAT = "2026-12-12"
FRI = "2026-12-11"

# ticker, group, key, proxy text, L, status, expense, aum, sessions, close, volume per day, last bar
SPEC = [
    ("AAA", "a_broad", "SPX", "SPY (tr)", 2, "trading", 0.0090, 1e9, 100, 40.0, 1e6, FRI),
    ("AAB", "a_broad", "SPX", "SPY (tr)", 2, "trading", 0.0080, 1e9, 100, 40.0, 1e6, FRI),     # ties AAA: lower ER
    ("AAC", "a_broad", "SPX", "SPY (tr)", 2, "trading", 0.0080, 1e9, 100, 40.0, 1e6, FRI),     # ties AAB: ticker
    ("INV", "a_broad", "SPX", "SPY (tr)", -3, "trading", 0.0095, 1e9, 100, 20.0, 1e6, FRI),
    ("NEW", "a_broad", "SPX", "SPY (tr)", 3, "trading", 0.0095, 1e9, 59, 40.0, 1e6, FRI),       # unseasoned
    ("SEA", "a_broad", "SPX", "SPY (tr)", 3, "trading", 0.0095, 1e9, 60, 40.0, 1e6, FRI),       # exactly seasoned
    ("CHP", "a_broad", "NDX", "QQQ (tr)", 2, "trading", 0.0095, 1e9, 100, 2.5, 2e6, FRI),       # price below $3
    ("LOW", "a_broad", "NDX", "QQQ (tr)", -2, "trading", 0.0095, 1e9, 100, 4.0, 1e6, FRI),      # low_price flag
    ("THN", "a_broad", "NDX", "QQQ (tr)", 3, "trading", 0.0095, 1e9, 100, 10.0, 349990.0, FRI),  # capacity 34,999
    ("NRF", "b_sector", "SOX", "SOXX (tr)", 2, "trading", 0.0095, 1e9, 100, 10.0, 400000.0, FRI),  # near_floor
    ("AUM", "b_sector", "SOX", "SOXX (tr)", 3, "trading", 0.0095, 6e6, 100, 40.0, 1e6, FRI),    # aum binds
    ("GLDX", "d_gold", "GOLD", "GLD (gold)", 2, "trading", 0.0095, 1e9, 100, 40.0, 1e6, FRI),
    ("OLD", "a_broad", "SPX", "SPY (tr)", 2, "closed", 0.0095, 1e9, 100, 40.0, 1e6, FRI),
    ("CLS", "a_broad", "SPX", "SPY (tr)", 2, "closing", 0.0095, 1e9, 100, 40.0, 1e6, FRI),
    ("HLT", "c_single", "COHR", "COHR (adj)", 2, "trading", 0.0095, 1e9, 100, 40.0, 1e6, "2026-12-07"),
    ("CHX", "c_single", "COHR", "COHR (adj)", 2, "trading", 0.0099, 1e9, 100, 40.0, 1e6, FRI),
    ("NVX", "c_single", "NVDA", "NVDA (adj)", -2, "trading", 0.0099, 1e9, 100, 40.0, 1e6, FRI),
    ("NOP", "c_single", "ZZZZ", "ZZZZ (adj)", 2, "trading", 0.0099, 1e9, 100, 40.0, 1e6, FRI),   # no proxy bars
    ("BSK", "b_sector", None, "", 2, "trading", 0.0095, 1e9, 100, 40.0, 1e6, FRI),               # no model
    ("ETN1", "b_sector", "FANG", "FNGS (tr)", 3, "trading", 0.0095, 1e9, 100, 40.0, 1e6, FRI),
]


def _bars(ctx, sym, n, close, vol, last, spike=False):
    days = C.sessions_before(C.ds(pd.Timestamp(last) + pd.Timedelta(days=1)), n)
    v = np.full(n, float(vol))
    if spike:
        v[-5] = vol * 1000.0                         # one huge day: the median ignores it
    df = pd.DataFrame({"date": pd.to_datetime(days), "open": close, "high": close, "low": close, "close": close,
                       "adj_close": close, "volume": v, "dividend": 0.0, "split": 1.0})
    ctx.bars.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ctx.bars / f"{sym}.parquet", index=False)


def _tree(tmp_path, spec=SPEC, members=(("COHR", "optics"), ("NVDA", "accelerators"))):
    ctx = W.bare_ctx(tmp_path, C.at_ny(SAT, "12:45"))
    rows = []
    for tk, grp, key, prox, L, st, er, aum, n, close, vol, last in spec:
        rows.append({"fund_id": tk, "ticker": tk, "issuer": "MicroSectors (BMO)" if tk == "ETN1" else "Issuer",
                     "group": grp, "fund_name": f"{tk} fund", "underlying": key or "basket",
                     "underlying_proxy": prox, "underlying_key": key, "leverage": float(L), "inception_date":
                     "2020-01-02", "closed_date": "", "status": st, "expense_ratio": er, "current_aum_usd": aum,
                     "adv_usd_60d": np.nan, "yahoo_has_data": True, "first_yahoo_date": "2020-01-02",
                     "last_yahoo_date": "", "notes": "", "source_url": "", "source_read_date": "2026-12-01"})
        _bars(ctx, tk, n, close, vol, last, spike=(tk == "AAA"))
    for p in ("SPY", "QQQ", "SOXX", "FNGS", "COHR", "NVDA", "GLD"):
        _bars(ctx, p, 100, 100.0, 1e6, FRI)
    res = ctx.universe_csv.parent
    res.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ctx.universe_csv, index=False)
    pd.DataFrame([{"file": "SPX_L+2", "underlying": "SPX", "L": 2.0, "group": "a_broad", "family": "x",
                   "cost": 0.012, "cost_rule": "x", "c_own": np.nan, "se_own": np.nan, "n_own_funds": 3,
                   "own_basis": "c_fit_dev", "c_prior": 0.01}]).to_csv(ctx.costs_csv, index=False)
    pd.DataFrame([{"ticker": t, "leg": leg, "sub_leg": "", "ccy": "USD", "in_repo_universe": True,
                   "repo_segment": "", "note": ""} for t, leg in members]).to_csv(ctx.members_csv, index=False)
    return ctx


@pytest.fixture
def built(tmp_path):
    ctx = _tree(tmp_path)
    out = UV.build(ctx, f"{SAT}_weekly", SAT)
    return ctx, out, out["frame"].set_index("ticker")


def test_columns_and_files(built):
    ctx, out, df = built
    assert list(out["frame"].columns) == UV.COLUMNS
    assert out["csv"].name == "2026-12-14.csv" and out["json"].name == "2026-12-14.json"
    assert list(pd.read_csv(out["csv"]).columns) == UV.COLUMNS
    js = json.loads(out["json"].read_text())
    assert js["friday"] == FRI and js["monday"] == "2026-12-14" and js["csv_sha256"] == C.sha256_file(out["csv"])


def test_reasons_in_order(built):
    _, _, df = built
    want = {"OLD": "closed", "CLS": "closing", "GLDX": "cross_asset_v1", "BSK": "no_model", "NOP": "no_proxy_bars",
            "NEW": "unseasoned", "THN": "capacity", "AUM": "capacity", "CHP": "price", "HLT": "halted"}
    for tk, why in want.items():
        assert df.loc[tk, "reason"] == why and df.loc[tk, "pass"] == 0, tk
    for tk in ("AAA", "AAB", "AAC", "INV", "SEA", "LOW", "NRF", "CHX", "NVX", "ETN1"):
        assert df.loc[tk, "pass"] == 1, (tk, df.loc[tk, "reason"])
        assert pd.isna(df.loc[tk, "reason"]) or df.loc[tk, "reason"] == "", tk


def test_median_adv_capacity_and_floors(built):
    _, _, df = built
    assert df.loc["AAA", "adv60_usd"] == pytest.approx(40.0 * 1e6)          # the spike day does not move it
    assert df.loc["AAA", "capacity_usd"] == pytest.approx(min(0.01 * 4e7, 0.005 * 1e9))
    assert df.loc["AUM", "capacity_usd"] == pytest.approx(0.005 * 6e6)        # assets bind: 30,000 < 35,000
    assert df.loc["THN", "capacity_usd"] == pytest.approx(34999.0)
    assert df.loc["NRF", "capacity_usd"] == pytest.approx(40000.0) and df.loc["NRF", "near_floor"] == 1
    assert df.loc["AAA", "near_floor"] == 0
    assert df.loc["LOW", "low_price"] == 1 and df.loc["AAA", "low_price"] == 0
    assert df.loc["SEA", "sessions_own"] == 60 and df.loc["NEW", "sessions_own"] == 59


def test_aum_binds_capacity_reason(built):
    _, _, df = built
    # AUM has 6e6 of assets: 0.005 x 6e6 = 30,000 < 35,000
    assert df.loc["AUM", "pass"] == 0 or df.loc["AUM", "capacity_usd"] >= 35000
    assert df.loc["AUM", "reason"] == "capacity"


def test_pair_leader_ties_groups_and_tags(built):
    _, out, df = built
    assert df.loc["AAB", "pair_rank"] == 1 and df.loc["AAC", "pair_rank"] == 2 and df.loc["AAA", "pair_rank"] == 3
    assert df.loc["INV", "group"] == "inverse" and df.loc["INV", "subgroup"] == "inverse_broad"
    assert df.loc["NVX", "group"] == "inverse" and df.loc["NVX", "subgroup"] == "inverse_single"
    assert df.loc["AAA", "group"] == "broad" and df.loc["NRF", "group"] == "sector" and df.loc["CHX", "group"] == "single"
    assert df.loc["CHX", "u_proxy"] == "COHR" and df.loc["AAA", "u_proxy"] == "SPY" and df.loc["CHP", "u_proxy"] == "QQQ"
    assert df.loc["CHP", "ai_tag"] == "idx_ai_heavy" and df.loc["NRF", "ai_tag"] == "idx_semis"
    assert df.loc["CHX", "ai_tag"] == "networking_optics" and df.loc["CHX", "netoptics"] == 1
    assert df.loc["NVX", "ai_leg"] == "accelerators" and df.loc["NVX", "netoptics"] == 0
    assert df.loc["ETN1", "etn"] == 1 and df.loc["AAA", "etn"] == 0
    assert df.loc["AAA", "cost_c"] == pytest.approx(0.012) and df.loc["AAA", "cost_basis"] == "c_fit_dev"
    assert pd.isna(df.loc["GLDX", "pair_rank"])
    s = out["summary"]
    assert s["by_group"]["inverse"]["funds"] == 3 and "CHX" in s["netoptics"]
    assert {m["ticker"] for m in s["near_misses"]} >= {"NEW", "THN", "CHP"}


def test_entries_and_exits_against_last_week(tmp_path):
    ctx = _tree(tmp_path)
    UV.build(ctx, "2026-12-05_weekly", "2026-12-05")
    spec = [s for s in SPEC if s[0] != "AAA"] + [("AAA", *SPEC[0][1:7], 0.0, 100, 2.0, 1e6, FRI)]
    ctx2 = _tree(tmp_path, spec)
    out = UV.build(ctx2, f"{SAT}_weekly", SAT)
    assert out["summary"]["previous"] == "2026-12-07.csv"
    assert "AAA" in out["summary"]["exits"]


def test_universe_reads_are_logged_with_the_cap(built):
    ctx, out, _ = built
    lines = C.read_jsonl(ctx.state_log)
    assert lines and all(x["purpose"] == "universe" and x["reader"] == "fyl_state" for x in lines)
    bars = [x for x in lines if x["cap_sessions"] == 63]
    assert bars and all(f[3] <= 63 for x in bars for f in x["files"])
    assert all(f[2] <= FRI for x in bars for f in x["files"])
