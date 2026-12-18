"""Descriptive facts re-derived for research/fy/docs/LEARNED.md (phase LEARN).

This script only re-summarises data that earlier studies in this repo already read:

  A. KT1 straddle pairs   outputs/options/kill_pairs.csv          (research/options/KILL_TEST.md)
  B. H_VOL straddle pairs outputs/trading/v2/hvol_pairs_{dev,2026}.csv (research/trading/v2/H_VOL.md)
  C. Earnings reactions   data/raw/earnings_calendar.json + data/raw/trade_ohlcv.parquet
  D. Lot feasibility      data/raw/trade_ohlcv_live.parquet (last close), 100-share lots, 25% cap
  E. Stop/target calibration in the large, research/edge/results/{evalb_summary,confirm_summary_K1}.json

It runs no strategy test and fits nothing. Light CPU (seconds).
Run:  /home/user/.venv-edge/bin/python -I research/fy/code/learn_facts.py
Writes research/fy/results/learn_facts.json and prints a summary.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "fy" / "results" / "learn_facts.json"


def _q(s: pd.Series, q: float) -> float:
    return float(np.nanquantile(s.to_numpy(dtype=float), q))


def straddle_block(df: pd.DataFrame, net_col: str, zero_col: str | None) -> dict:
    """Descriptives of one set of ATM straddle pairs (buyer's return as a fraction of premium)."""
    lr = np.log(df["rv_tot"] / df["iv_tot"])
    out = {
        "n": int(len(df)),
        "names": int(df["name"].nunique()),
        "iv_mean": float(df["iv"].mean()),
        "iv_median": float(df["iv"].median()),
        "log_rv_over_iv_mean": float(lr.mean()),
        "log_rv_over_iv_median": float(lr.median()),
        "share_rv_gt_iv": float((lr > 0).mean()),
        "net_mean": float(df[net_col].mean()),
        "net_median": float(df[net_col].median()),
        "share_net_gt_0": float((df[net_col] > 0).mean()),
        "share_net_lt_minus90pct": float((df[net_col] < -0.9).mean()),
        "share_net_ge_plus100pct": float((df[net_col] >= 1.0).mean()),
    }
    if zero_col is not None:
        z = df[zero_col]
        out.update({
            "zero_cost_buyer_mean": float(z.mean()),
            "zero_cost_buyer_median": float(z.median()),
            # A seller at mid gets -z of premium (before costs and before margin/stock legs).
            "zero_cost_seller_mean": float(-z.mean()),
            "zero_cost_seller_median": float(-z.median()),
        })
    return out


def part_a_kt1() -> dict:
    df = pd.read_csv(ROOT / "outputs" / "options" / "kill_pairs.csv")
    df["period"] = df["period"].astype(str)
    df["exp_year"] = df["expiry"].astype(str).str[:4]
    res = {"source": "outputs/options/kill_pairs.csv",
           "cost_f_median": float(df["f"].median()),
           "cost_f_p25": _q(df["f"], 0.25), "cost_f_p75": _q(df["f"], 0.75)}
    subsets = {
        "all": df,
        "no_earnings_in_life": df[~df["earnings_in_life"].astype(bool)],
        "earnings_in_life": df[df["earnings_in_life"].astype(bool)],
        "period_dev": df[df["period"] == "dev"],
        "period_2026": df[df["period"] == "2026"],
    }
    for y in sorted(df["exp_year"].unique()):
        subsets[f"expiry_year_{y}"] = df[df["exp_year"] == y]
    for k, sub in subsets.items():
        res[k] = straddle_block(sub, "net", "net_zero")
        res[k]["net_hvol5pct_mean"] = float(sub["net_hvol"].mean())
        res[k]["net_2x_mean"] = float(sub["net_2x"].mean())
        res[k]["net_2x_median"] = float(sub["net_2x"].median())
    return res


def part_b_hvol() -> dict:
    res = {"source": "outputs/trading/v2/hvol_pairs_{dev,2026}.csv (net = 5% flat round trip)"}
    for per in ("dev", "2026"):
        df = pd.read_csv(ROOT / "outputs" / "trading" / "v2" / f"hvol_pairs_{per}.csv")
        df["period"] = df["period"].astype(str)
        blk = straddle_block(df, "net", None)
        e = df["earnings_in_life"].astype(bool)
        blk["no_earnings"] = straddle_block(df[~e], "net", None)
        blk["earnings"] = straddle_block(df[e], "net", None)
        res[per] = blk
    return res


def part_c_earnings() -> dict:
    cal = json.loads((ROOT / "data" / "raw" / "earnings_calendar.json").read_text())
    rows = [r for r in cal["rows"] if (r.get("report") or {}).get("verified")]
    px = pd.read_parquet(ROOT / "data" / "raw" / "trade_ohlcv.parquet")
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["ticker", "date"])
    recs = []
    for tk, g in px.groupby("ticker", sort=False):
        g = g.set_index("date")
        adj = g["adj_close"].astype(float)
        fac = adj / g["close"].astype(float)
        adj_open = g["open"].astype(float) * fac
        lr = np.log(adj).diff()
        sd63 = lr.rolling(63, min_periods=40).std().shift(1)
        dates = g.index
        for r in rows:
            if r["symbol"] != tk:
                continue
            d = pd.Timestamp(r["report"]["date"])
            timing = r["report"]["timing"]
            if timing == "am":
                i = dates.searchsorted(d, side="left")
            elif timing == "pm":
                i = dates.searchsorted(d, side="right")
            else:
                continue
            if i <= 0 or i >= len(dates):
                continue
            if timing == "am" and dates[i] != d:
                continue  # report date was not a session in the panel
            t, p = dates[i], dates[i - 1]
            ret = math.log(adj.loc[t] / adj.loc[p])
            gap = math.log(adj_open.loc[t] / adj.loc[p])
            recs.append({"ticker": tk, "session": t, "r": ret, "gap": gap,
                         "sd63": float(sd63.loc[t]) if np.isfinite(sd63.loc[t]) else np.nan})
    ev = pd.DataFrame(recs)
    a = ev["r"].abs()
    out = {
        "source": "data/raw/earnings_calendar.json (verified rows) + data/raw/trade_ohlcv.parquet",
        "definition": "reaction session = report date (am) or next session (pm); r = log adj close-to-close",
        "n": int(len(ev)), "names": int(ev["ticker"].nunique()),
        "first": str(ev["session"].min().date()), "last": str(ev["session"].max().date()),
        "abs_r_median": float(a.median()), "abs_r_mean": float(a.mean()), "abs_r_p90": _q(a, 0.9),
        "share_abs_gt_5pct": float((a > 0.05).mean()), "share_abs_gt_10pct": float((a > 0.10).mean()),
        "share_abs_gt_15pct": float((a > 0.15).mean()), "share_abs_gt_20pct": float((a > 0.20).mean()),
        "share_le_minus10pct": float((ev["r"] <= math.log(0.9)).mean()),
        "share_le_minus15pct": float((ev["r"] <= math.log(0.85)).mean()),
        "share_ge_plus10pct": float((ev["r"] >= math.log(1.1)).mean()),
        "share_ge_plus20pct": float((ev["r"] >= math.log(1.2)).mean()),
        "abs_r_over_sd63_median": float((a / ev["sd63"]).median()),
        "abs_r_over_sd63_mean": float((a / ev["sd63"]).mean()),
        "abs_gap_mean": float(ev["gap"].abs().mean()),
        "gap_over_abs_r_median": float((ev["gap"].abs() / a).replace([np.inf], np.nan).median()),
        "by_year": {},
    }
    ev["year"] = ev["session"].dt.year
    for y, g in ev.groupby("year"):
        aa = g["r"].abs()
        out["by_year"][str(y)] = {"n": int(len(g)), "abs_r_median": float(aa.median()),
                                  "abs_r_mean": float(aa.mean()), "share_abs_gt_10pct": float((aa > 0.10).mean())}
    return out


def part_d_lots() -> dict:
    px = pd.read_parquet(ROOT / "data" / "raw" / "trade_ohlcv_live.parquet")
    px["date"] = pd.to_datetime(px["date"])
    last = px.sort_values("date").groupby("ticker").tail(1)
    c = last["close"].astype(float)
    min_book = 400.0 * c  # one 100-share lot may be at most 25% of the book
    out = {
        "source": "data/raw/trade_ohlcv_live.parquet, last close per name",
        "as_of": str(last["date"].max().date()), "names": int(len(last)),
        "price_p10": _q(c, 0.10), "price_p25": _q(c, 0.25), "price_median": float(c.median()),
        "price_p75": _q(c, 0.75), "price_p90": _q(c, 0.90),
        "names_le_25": int((c <= 25).sum()), "names_le_50": int((c <= 50).sum()),
        "names_le_100": int((c <= 100).sum()), "names_le_200": int((c <= 200).sum()),
        "min_book_one_lot_at_25pct_cap_median": float(min_book.median()),
        "min_book_one_lot_at_25pct_cap_p25": _q(min_book, 0.25),
        "min_book_one_lot_at_25pct_cap_p75": _q(min_book, 0.75),
        "note": "per $10,000 staked, one 100-share lot fits the 25% cap only when price <= $25",
    }
    y = pd.read_parquet(ROOT / "data" / "raw" / "edge" / "yahoo" / "daily_2021_20261210.parquet")
    s = y[y["ticker"] == "SMH"].dropna(subset=["close"]).sort_values("date").tail(1)
    if len(s):
        out["smh_last_close"] = float(s["close"].iloc[0])
        out["smh_last_date"] = str(pd.Timestamp(s["date"].iloc[0]).date())
        out["smh_one_lot_notional"] = 100.0 * out["smh_last_close"]
    return out


def part_e_calibration() -> dict:
    ev = json.loads((ROOT / "research" / "edge" / "results" / "evalb_summary.json").read_text())
    cil = ev["calibration_in_the_large"]
    cf = json.loads((ROOT / "research" / "edge" / "results" / "confirm_summary_K1.json").read_text())
    out = {"evalb": {}, "confirm_2026_in_the_large": cf["in_the_large"]}
    for m in ("b1", "k1", "iv"):
        out["evalb"][m] = {k: cil[m][k] for k in ("target", "stop", "time")}
        out["evalb"][m]["stop_forecast_over_freq"] = cil[m]["stop"]["forecast"] / cil[m]["stop"]["freq"]
        out["evalb"][m]["target_forecast_over_freq"] = cil[m]["target"]["forecast"] / cil[m]["target"]["freq"]
    return out


def main() -> None:
    res = {"A_kt1": part_a_kt1(), "B_hvol": part_b_hvol(), "C_earnings": part_c_earnings(),
           "D_lots": part_d_lots(), "E_calibration": part_e_calibration()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
