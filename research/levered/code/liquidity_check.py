"""Liquidity check of the cost assumptions (5 bp per side stock, 10 bp per side 2x fund), DEV window only.

Two textbook tools, both from daily OHLC on disk:
1. Abdi & Ranaldo (2017, RFS 30(12):4437-4480, https://doi.org/10.1093/rfs/hhx084) close-high-low spread
   estimator: with c = log close and eta = (log high + log low) / 2 (split- and dividend-adjusted with the
   adj_close / close factor), s^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})], averaged by calendar month, negative
   months set to 0, s = sqrt. The cost per side of a round trip at the quoted spread is s / 2.
2. Square-root impact law (Toth et al. 2011, PRX 1:021006, https://doi.org/10.1103/PhysRevX.1.021006):
   impact = Y sigma_daily sqrt(Q / V) with Y = 1, Q = $10,000 and V = 60-session average dollar volume to
   2025-06-30.

Outputs per ticker (all 2x funds with at least 60 DEV sessions, and their underlyings): median monthly spread
estimate over DEV, ADV, sigma_daily (60 sessions to DEV end), impact per $10,000 in bp.

Run: python -I liquidity_check.py PANEL_PARQUET PAIRS_CSV OUT_JSON OUT_CSV
"""
import json
import sys

import numpy as np
import pandas as pd

DEV0, DEV1 = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")
Q_USD = 10_000.0
FOCUS = ["MU", "NVDA", "TSM", "CRDO", "ALAB", "MUU", "MULL", "NVDL", "NVDU", "NVDX", "NVD", "NVDQ", "TSMX", "TSMU"]


def ar_spread(g):
    """Median over DEV months of the Abdi-Ranaldo monthly spread estimate (fraction of price)."""
    g = g.sort_values("date")
    f = (g["adj_close"] / g["close"]).where(g["close"] > 0)
    c = np.log(g["adj_close"])
    eta = 0.5 * (np.log(g["high"] * f) + np.log(g["low"] * f))
    split = g["stock_splits"].fillna(0).ne(0)
    s2 = 4.0 * (c - eta) * (c - eta.shift(-1))
    bad = split | split.shift(-1, fill_value=False) | ~np.isfinite(s2)
    s2 = s2[~bad]
    if len(s2) < 40:
        return np.nan, 0
    m = s2.groupby(g.loc[s2.index, "date"].dt.to_period("M")).mean()
    m = m[g.loc[s2.index, "date"].dt.to_period("M").value_counts().reindex(m.index) >= 10]
    sp = np.sqrt(m.clip(lower=0.0))
    return float(sp.median()), int(len(sp))


def main(panel, pairs_csv, out_json, out_csv):
    px = pd.read_parquet(panel, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "stock_splits"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates(["ticker", "date"], keep="last")
    px = px[(px["date"] >= DEV0) & (px["date"] <= DEV1)]
    px = px[(px["high"] > 0) & (px["low"] > 0) & (px["close"] > 0) & (px["adj_close"] > 0)]
    pairs = pd.read_csv(pairs_csv)
    p2 = pairs[pairs["leverage"].abs() == 2]
    funds = set(p2["ticker"])
    unders = set(p2["underlying"].astype(str).str.replace(".", "-", regex=False))
    rows = []
    for t, g in px.groupby("ticker"):
        if t not in funds and t not in unders:
            continue
        if len(g) < 60:
            continue
        g = g.sort_values("date")
        sp, months = ar_spread(g)
        tail = g.tail(60)
        adv = float((tail["close"] * tail["volume"]).mean())
        r = tail["adj_close"].pct_change().dropna()
        sd = float(r.std())
        imp = sd * np.sqrt(Q_USD / adv) if adv > 0 else np.nan
        kind = "fund" if t in funds else "stock"
        lev = float(p2.loc[p2["ticker"] == t, "leverage"].iloc[0]) if t in funds else 1.0
        rows.append({"ticker": t, "kind": kind, "leverage": lev, "dev_sessions": int(len(g)),
                     "ar_spread_median_month": sp, "ar_months": months, "half_spread_bp": sp * 1e4 / 2 if np.isfinite(sp) else np.nan,
                     "adv60_usd": adv, "sigma_daily60": sd, "sqrt_impact_bp_per_10k": imp * 1e4})
    df = pd.DataFrame(rows).sort_values(["kind", "ticker"])
    df.to_csv(out_csv, index=False)
    out = {"window": [str(DEV0.date()), str(DEV1.date())], "q_usd": Q_USD, "y": 1.0}
    for kind in ("stock", "fund"):
        d = df[df["kind"] == kind]
        out[kind] = {"n": int(len(d)),
                     "half_spread_bp_median": float(d["half_spread_bp"].median()),
                     "half_spread_bp_q75": float(d["half_spread_bp"].quantile(0.75)),
                     "half_spread_bp_q90": float(d["half_spread_bp"].quantile(0.90)),
                     "share_half_spread_over_cost": float((d["half_spread_bp"] > (5 if kind == "stock" else 10)).mean()),
                     "impact_bp_per_10k_median": float(d["sqrt_impact_bp_per_10k"].median()),
                     "adv60_usd_median": float(d["adv60_usd"].median())}
    for kind in ("fund",):
        for L in (2.0, -2.0):
            d = df[(df["kind"] == kind) & (df["leverage"] == L)]
            out[f"fund_L{int(L):+d}"] = {"n": int(len(d)), "half_spread_bp_median": float(d["half_spread_bp"].median()),
                                         "impact_bp_per_10k_median": float(d["sqrt_impact_bp_per_10k"].median())}
    out["focus"] = {r.ticker: {"half_spread_bp": round(float(r.half_spread_bp), 2) if np.isfinite(r.half_spread_bp) else None,
                               "adv60_usd": round(r.adv60_usd), "impact_bp_per_10k": round(float(r.sqrt_impact_bp_per_10k), 3)}
                    for r in df.itertuples() if r.ticker in FOCUS}
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
