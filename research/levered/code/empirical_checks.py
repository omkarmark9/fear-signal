"""Empirical checks of the vehicle math on actual fund prices, DEV window only (2022-01-03 .. 2025-06-30).

1. Threshold identity on actual funds: for each +2x fund over its DEV life, the realized annual log-growth gap
   fund - stock against the second-order prediction m - 1.5 v - kappa (m, v from the stock's daily simple
   returns; kappa = the pooled DEV median 12.2%/yr, not the fund's own, to avoid circularity). Sign agreement,
   slope and median error.
2. Long +2x / long -2x pair on actual funds (same underlying, both trading): non-overlapping 21-session blocks,
   0.5 N+ + 0.5 N- - 1 against 2 (X^2 - RV) - carry (X, RV from the stock's daily log returns).
3. Fat-tail facts for the fund wipe-out risk: underlyings' worst and best DEV sessions; counts of |r| >= 25%
   and >= 50% sessions.
4. Rebalancing-flow arithmetic (Cheng-Madhavan): L(L-1) x AUM per 1% move, summed over each name's +/-2x funds,
   against the name's 60-session average dollar volume to 2025-06-30. AUM is the pairs table's figure as of
   2026-12-14 (no AUM history on disk), so this is an order of magnitude only.
5. Variance-forecast error: residual s.d. of next-block log RV on this block's (pooled, 21-session blocks).

Run: python -I empirical_checks.py PANEL_PARQUET PAIRS_CSV OUT_JSON
"""
import json
import math
import sys

import numpy as np
import pandas as pd

DEV0, DEV1 = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")
KAPPA2 = 0.122      # DEV median +2x carry, cash-0 frame (measure_inputs.py)


def lev_start(p):
    s = pd.Timestamp(p.first_trade_date) + pd.Timedelta(days=7)
    if isinstance(p.prior_leverage, (int, float)) and np.isfinite(p.prior_leverage):
        txt = str(p.leverage_change_date)
        s = max(s, pd.Timestamp(txt.split()[0]) + pd.Timedelta(days=14 if "approx" in txt else 3))
    return max(s, DEV0)


def main(panel_path, pairs_path, out_json):
    px = pd.read_parquet(panel_path, columns=["date", "ticker", "close", "adj_close", "volume"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates(["ticker", "date"], keep="last")
    A = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    A = A[(A.index >= DEV0 - pd.Timedelta(days=10)) & (A.index <= DEV1)]
    R = A.pct_change(fill_method=None)
    R = R[R.index >= DEV0]
    DV = (px.pivot(index="date", columns="ticker", values="close") * px.pivot(index="date", columns="ticker", values="volume")).sort_index()
    pairs = pd.read_csv(pairs_path)
    p2 = pairs[pairs["leverage"].abs() == 2].copy()
    out = {"window": [str(DEV0.date()), str(DEV1.date())]}

    # 1. threshold identity
    rows = []
    for p in p2[p2.leverage == 2].itertuples():
        f, u = p.ticker, str(p.underlying).replace(".", "-")
        if f not in R or u not in R:
            continue
        d = pd.concat([R[f].rename("f"), R[u].rename("u")], axis=1).loc[lev_start(p):DEV1].dropna()
        d = d[(d["f"] - 2 * d["u"]).abs() <= 0.25]
        if len(d) < 120:
            continue
        yrs = len(d) / 252.0
        gap = (np.log1p(d["f"]).sum() - np.log1p(d["u"]).sum()) / yrs
        m = d["u"].mean() * 252
        v = (d["u"] ** 2).mean() * 252
        rows.append({"fund": f, "u": u, "n": len(d), "m": m, "v": v, "gap_actual": gap,
                     "gap_pred": m - 1.5 * v - KAPPA2, "fund_logret": np.log1p(d["f"]).sum(),
                     "stock_logret": np.log1p(d["u"]).sum()})
    T = pd.DataFrame(rows)
    b = np.polyfit(T["gap_pred"], T["gap_actual"], 1)
    out["threshold_identity"] = {
        "funds": int(len(T)), "sign_agreement": float((np.sign(T.gap_actual) == np.sign(T.gap_pred)).mean()),
        "fund_beat_stock_share": float((T.gap_actual > 0).mean()), "slope": float(b[0]), "intercept": float(b[1]),
        "median_error": float((T.gap_actual - T.gap_pred).median()),
        "r2": float(np.corrcoef(T.gap_pred, T.gap_actual)[0, 1] ** 2),
        "funds_with_negative_total_return": int((T.fund_logret < 0).sum()),
        "their_underlyings_negative": int((T.stock_logret < 0).sum()),
        "median_m": float(T.m.median()), "median_v": float(T.v.median())}
    T.to_csv(out_json.replace(".json", "_threshold_funds.csv"), index=False)

    # 2. long-both pairs
    blocks = []
    for u, g in p2.groupby(p2["underlying"].astype(str).str.replace(".", "-", regex=False)):
        longs = [p for p in g.itertuples() if p.leverage == 2]
        invs = [p for p in g.itertuples() if p.leverage == -2]
        for pl in longs:
            for pi in invs:
                if pl.ticker not in R or pi.ticker not in R or u not in R:
                    continue
                st = max(lev_start(pl), lev_start(pi))
                d = pd.concat([R[pl.ticker].rename("p"), R[pi.ticker].rename("i"), R[u].rename("u")], axis=1).loc[st:DEV1].dropna()
                d = d[((d["p"] - 2 * d["u"]).abs() <= 0.25) & ((d["i"] + 2 * d["u"]).abs() <= 0.25)]
                for k in range(len(d) // 21):
                    s = d.iloc[k * 21:(k + 1) * 21]
                    Np, Ni = np.prod(1 + s["p"]), np.prod(1 + s["i"])
                    x = np.log1p(s["u"])
                    blocks.append({"u": u, "long": pl.ticker, "inv": pi.ticker, "start": s.index[0],
                                   "pnl": 0.5 * Np + 0.5 * Ni - 1.0, "ident_no_carry": 2 * (x.sum() ** 2 - (x ** 2).sum()),
                                   "X2_over_RV": x.sum() ** 2 / (x ** 2).sum()})
    B = pd.DataFrame(blocks)
    if len(B):
        resid = B["pnl"] - B["ident_no_carry"]
        # independent episodes: one per (underlying, calendar block start month) -> average over fund pairs
        B["ym"] = pd.to_datetime(B["start"]).dt.to_period("M")
        E = B.groupby(["u", "ym"]).agg(pnl=("pnl", "mean"), ident=("ident_no_carry", "mean")).reset_index()
        Em = E.groupby("ym")["pnl"].mean()
        out["letf_pair_blocks"] = {
            "pair_blocks": int(len(B)), "underlyings": sorted(B.u.unique().tolist()), "pairs": int(B.groupby(["long", "inv"]).ngroups),
            "mean_pnl_per_block": float(B.pnl.mean()), "median_pnl": float(B.pnl.median()),
            "mean_identity_no_carry": float(B.ident_no_carry.mean()),
            "implied_carry_per_block_mean": float(-resid.mean()), "implied_carry_annual": float(-resid.mean() * 252 / 21),
            "corr_pnl_identity": float(np.corrcoef(B.pnl, B.ident_no_carry)[0, 1]),
            "median_X2_over_RV": float(B.X2_over_RV.median()), "mean_X2_over_RV": float(B.X2_over_RV.mean()),
            "calendar_month_episodes": int(len(Em)), "episode_mean": float(Em.mean()),
            "episode_t": float(Em.mean() / (Em.std(ddof=1) / math.sqrt(len(Em)))) if len(Em) > 2 else float("nan")}

    # 3. tails of the underlyings
    unders = sorted(set(p2["underlying"].astype(str).str.replace(".", "-", regex=False)) & set(R.columns))
    U = R[unders]
    out["underlying_tails_dev"] = {"names": len(unders), "sessions": int(U.notna().sum().sum()),
                                   "worst": float(U.min().min()), "worst_name": str(U.min().idxmin()),
                                   "best": float(U.max().max()), "best_name": str(U.max().idxmax()),
                                   "n_le_-25pct": int((U <= -0.25).sum().sum()), "n_ge_25pct": int((U >= 0.25).sum().sum()),
                                   "n_le_-50pct": int((U <= -0.5).sum().sum()), "n_ge_50pct": int((U >= 0.5).sum().sum())}

    # 4. rebalancing flows (order of magnitude)
    fl = {}
    for u in ["MU", "NVDA", "TSM", "CRDO", "ALAB", "TSLA", "MSTR"]:
        g = p2[p2["underlying"].astype(str) == u]
        aum = g[g.status == "active"]
        flow = float((aum["leverage"] * (aum["leverage"] - 1) * aum["aum_usd"]).sum() * 0.01)
        adv = float(DV[u].loc[:DEV1].tail(60).mean()) if u in DV else float("nan")
        fl[u] = {"flow_per_1pct_move_usd": flow, "adv60_to_dev_end_usd": adv,
                 "flow_share_of_adv": flow / adv if adv and np.isfinite(adv) else float("nan"),
                 "funds": aum["ticker"].tolist(), "aum_asof": "2026-12-14 (pairs table)"}
    out["rebalancing_flow_order_of_magnitude"] = fl

    # 5. variance forecast error (21-session blocks, log RV)
    LR = np.log1p(U)
    recs = []
    nb = len(LR) // 21
    for u in unders:
        x = LR[u].to_numpy()
        for k in range(nb):
            s = x[k * 21:(k + 1) * 21]
            s = s[np.isfinite(s)]
            if len(s) >= 19:
                recs.append((u, k, math.log(np.mean(s ** 2) * 252 + 1e-12)))
    V = pd.DataFrame(recs, columns=["u", "k", "lrv"]).sort_values(["u", "k"])
    V["nxt"] = V.groupby("u")["lrv"].shift(-1)
    V["kn"] = V.groupby("u")["k"].shift(-1)
    V = V[V.kn == V.k + 1].dropna()
    X = np.column_stack([np.ones(len(V)), V["lrv"]])
    beta = np.linalg.lstsq(X, V["nxt"].to_numpy(), rcond=None)[0]
    e = V["nxt"].to_numpy() - X @ beta
    out["variance_forecast_error"] = {"pairs": int(len(V)), "resid_sd_log": float(e.std(ddof=2)),
                                      "shrink_exp_minus_1p5_s2": float(math.exp(-1.5 * e.var(ddof=2))),
                                      "note": "upper bound on the forecast error: the target is a noisy 21-session realized variance"}
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
