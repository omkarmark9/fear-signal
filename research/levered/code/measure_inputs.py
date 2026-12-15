"""Measured inputs for the growth-optimal vehicle rule, DEV window only (2022-01-03 .. 2025-06-30).

1. Fund carry in the owner's frame (cash earns 0): for every daily-reset +/-2x single-stock fund,
       kappa_L = -252 x mean(R_fund_t - L r_t)          (simple returns, actual fund closes, adj_close)
   which is the fund's all-in shortfall against L x the stock's simple return when idle cash earns 0. The prior
   round's 11.8% / 14.9% were measured with a 4% cash-rate adjustment (levmath.implied_cost(cash_rate=0.04)),
   i.e. R_f = L r + (1 - L) 0.04/252 - c/252; in the cash-0 frame that is kappa_2 = c + 4%, kappa_-2 = c - 12%.
   This script measures kappa directly, plus the same-session slope (effective leverage) and the cost-only
   intercept with the slope fixed at L, by fund and by calendar year.
2. Volatility vs drift forecastability on the underlyings (non-overlapping 21-session blocks):
   R^2 of next-block log realized variance on this block's (pooled panel, Mincer-Zarnowitz in logs) against
   R^2 of next-block return on this block's return.
3. GJR-GARCH(1,1)-t fits on each underlying's DEV daily log returns (arch package): parameter medians used to
   calibrate the Monte Carlo in sim_switching.py.

Run: python -I measure_inputs.py PANEL_PARQUET PAIRS_CSV OUT_JSON
Research only; reads data, writes one JSON and two CSVs next to OUT_JSON. No network."""
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DEV0, DEV1 = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")


def parse_date(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None
    approx = "approx" in s.lower()
    try:
        return pd.Timestamp(s.split()[0]), approx
    except Exception:  # noqa: BLE001
        return None


def main(panel_path, pairs_path, out_json):
    px = pd.read_parquet(panel_path, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume",
                                              "stock_splits"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates(["ticker", "date"], keep="last")
    A = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    A = A[(A.index >= DEV0 - pd.Timedelta(days=10)) & (A.index <= DEV1)]
    R = A.pct_change(fill_method=None)
    R = R[R.index >= DEV0]
    pairs = pd.read_csv(pairs_path)
    pairs = pairs[pairs["leverage"].abs() == 2].copy()

    rows, yearly, bad_days = [], [], 0
    for p in pairs.itertuples():
        f, u = p.ticker, str(p.underlying).replace(".", "-")
        if f not in R.columns or u not in R.columns:
            continue
        L = float(p.leverage)
        start = max(DEV0, pd.Timestamp(p.first_trade_date) + pd.Timedelta(days=7))
        lc = parse_date(p.leverage_change_date) if isinstance(p.prior_leverage, (int, float)) and np.isfinite(p.prior_leverage) else None
        if lc is not None:
            start = max(start, lc[0] + pd.Timedelta(days=14 if lc[1] else 3))
        end = DEV1
        if isinstance(p.closure_last_trade_date, str) and p.closure_last_trade_date.strip():
            end = min(end, pd.Timestamp(p.closure_last_trade_date) - pd.Timedelta(days=3))
        d = pd.concat([R[f].rename("f"), R[u].rename("u")], axis=1).loc[start:end].dropna()
        if len(d) < 120:
            continue
        gap = d["f"] - L * d["u"]
        bad = gap.abs() > 0.25                      # unadjusted reverse splits / bad prints
        bad_days += int(bad.sum())
        d, gap = d[~bad], gap[~bad]
        n = len(d)
        kappa = -252.0 * gap.mean()
        se = 252.0 * gap.std(ddof=1) / math.sqrt(n)
        X = np.column_stack([np.ones(n), d["u"].to_numpy(), np.r_[np.nan, d["u"].to_numpy()[:-1]]])
        ok = np.isfinite(X).all(1)
        b = np.linalg.lstsq(X[ok], d["f"].to_numpy()[ok], rcond=None)[0]
        rows.append({"fund": f, "underlying": u, "L": L, "issuer": p.issuer, "n": n, "start": str(d.index[0].date()),
                     "end": str(d.index[-1].date()), "kappa_cash0": kappa, "kappa_se": se,
                     "slope_same": float(b[1]), "slope_sum_lag1": float(b[1] + b[2]),
                     "expense_ratio": float(p.expense_ratio_pct) / 100.0 if np.isfinite(p.expense_ratio_pct) else np.nan,
                     "resid_sd_bp": float(gap.std(ddof=1) * 1e4), "under_vol": float(d["u"].std(ddof=1) * math.sqrt(252))})
        for yr, g in gap.groupby(gap.index.year):
            if len(g) >= 60:
                yearly.append({"fund": f, "L": L, "year": int(yr), "n": int(len(g)), "kappa_cash0": -252.0 * g.mean()})
    F = pd.DataFrame(rows)
    Y = pd.DataFrame(yearly)
    out = {"window": [str(DEV0.date()), str(DEV1.date())], "bad_days_dropped": bad_days}
    for L, g in F.groupby("L"):
        k = g["kappa_cash0"]
        out[f"kappa L={L:+.0f}"] = {"funds": int(len(g)), "median": float(k.median()), "q25": float(k.quantile(0.25)),
                                    "q75": float(k.quantile(0.75)),
                                    "fund_days_weighted_mean": float(np.average(k, weights=g["n"])),
                                    "median_expense_ratio": float(g["expense_ratio"].median()),
                                    "median_slope_same": float(g["slope_same"].median()),
                                    "median_slope_sum_lag1": float(g["slope_sum_lag1"].median()),
                                    "median_resid_sd_bp": float(g["resid_sd_bp"].median()),
                                    "median_under_vol": float(g["under_vol"].median())}
    if len(Y):
        out["kappa_by_year_median"] = {f"L={L:+.0f}": {int(y): [float(v["kappa_cash0"].median()), int(len(v))]
                                                        for y, v in g.groupby("year")} for L, g in Y.groupby("L")}
    focus = ["MUU", "MULL", "NVDL", "NVDU", "NVDX", "NVD", "NVDQ", "TSMX", "TSMU", "LABX", "CRDU", "CBRX", "ANUU", "ANDD"]
    out["focus_funds"] = {r.fund: {"L": r.L, "n": int(r.n), "kappa_cash0": float(r.kappa_cash0), "se": float(r.kappa_se),
                                   "start": r.start} for r in F[F.fund.isin(focus)].itertuples()}

    # ---- 2. forecastability of variance vs drift, non-overlapping 21-session blocks, underlyings
    unders = sorted(set(pairs["underlying"].astype(str).str.replace(".", "-", regex=False)) & set(R.columns))
    LR = np.log1p(R[unders])
    blocks = []
    idx = LR.index
    nb = len(idx) // 21
    for u in unders:
        x = LR[u].to_numpy()
        for b in range(nb):
            seg = x[b * 21:(b + 1) * 21]
            if np.isfinite(seg).sum() < 19:
                continue
            seg = seg[np.isfinite(seg)]
            blocks.append({"u": u, "b": b, "ret": float(seg.sum()), "lrv": float(np.log(np.mean(seg ** 2) * 252 + 1e-12))})
    B = pd.DataFrame(blocks).sort_values(["u", "b"])
    B["ret_next"] = B.groupby("u")["ret"].shift(-1)
    B["lrv_next"] = B.groupby("u")["lrv"].shift(-1)
    B["b_next"] = B.groupby("u")["b"].shift(-1)
    C = B[(B["b_next"] == B["b"] + 1)].dropna()

    def r2(y, x):
        X = np.column_stack([np.ones(len(x)), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ beta
        return float(1 - e.var() / y.var()), [float(v) for v in beta]

    r2v, bv = r2(C["lrv_next"].to_numpy(), C["lrv"].to_numpy())
    r2m, bm = r2(C["ret_next"].to_numpy(), C["ret"].to_numpy())
    # within-name (demeaned by name) versions: forecastability from the name's own variation only
    Cd = C.copy()
    for c in ("lrv", "lrv_next", "ret", "ret_next"):
        Cd[c] = Cd[c] - Cd.groupby("u")[c].transform("mean")
    r2v_w, _ = r2(Cd["lrv_next"].to_numpy(), Cd["lrv"].to_numpy())
    r2m_w, _ = r2(Cd["ret_next"].to_numpy(), Cd["ret"].to_numpy())
    # does high variance predict high return?  (risk-return trade-off, Moreira-Muir's premise)
    r2rv, brv = r2(C["ret_next"].to_numpy(), np.exp(C["lrv"].to_numpy()))
    out["forecastability_21d_blocks"] = {
        "names": int(C["u"].nunique()), "pairs": int(len(C)),
        "logRV_next_on_logRV": {"r2_pooled": r2v, "beta": bv, "r2_within_name": r2v_w},
        "ret_next_on_ret": {"r2_pooled": r2m, "beta": bm, "r2_within_name": r2m_w},
        "ret_next_on_RV": {"r2_pooled": r2rv, "beta": brv},
        "median_name_ann_vol": float(np.sqrt(LR.var().median() * 252)),
        "median_name_ann_logret": float((LR.mean() * 252).median()),
    }

    # ---- 3. GJR-GARCH(1,1)-t on each underlying with >= 500 DEV sessions
    from arch import arch_model
    gfits = []
    for u in unders:
        x = LR[u].dropna()
        if len(x) < 500:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = arch_model(100 * x, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
            except Exception:  # noqa: BLE001
                continue
        pr = res.params
        a, g, bta = float(pr["alpha[1]"]), float(pr["gamma[1]"]), float(pr["beta[1]"])
        pers = a + g / 2 + bta
        if not (0 < pers < 1):
            continue
        gfits.append({"u": u, "n": len(x), "omega": float(pr["omega"]), "alpha": a, "gamma": g, "beta": bta,
                      "nu": float(pr["nu"]), "persistence": pers,
                      "uncond_vol_ann": float(math.sqrt(pr["omega"] / (1 - pers) * 252) / 100)})
    G = pd.DataFrame(gfits)
    out["gjr_garch_t"] = {"names": int(len(G)), **{f"median_{c}": float(G[c].median()) for c in
                                                   ("omega", "alpha", "gamma", "beta", "nu", "persistence", "uncond_vol_ann")},
                          "q25_persistence": float(G["persistence"].quantile(0.25)),
                          "q75_persistence": float(G["persistence"].quantile(0.75)),
                          "focus": {r.u: {"alpha": r.alpha, "gamma": r.gamma, "beta": r.beta, "nu": r.nu,
                                          "uncond_vol_ann": r.uncond_vol_ann}
                                    for r in G[G.u.isin(["MU", "NVDA", "TSM", "CRDO", "ALAB"])].itertuples()}}
    outp = Path(out_json)
    F.to_csv(outp.with_name("fund_carry_dev.csv"), index=False)
    G.to_csv(outp.with_name("garch_dev.csv"), index=False)
    outp.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:4])
