"""Volatility facts around R1-type drops (DEV only), to apply the vehicle rule to the prior round's one promising
signal. R1 (research/single/REPORT.md section 4): a 10%+ close-to-close fall on a non-earnings session, 20-session
average dollar volume to day -1 of at least $1B, QQQ above -2% that day; buy at the close, sell 5 sessions later.

Simplifications here (so counts differ from the prior round's 299 trades, which also span 2025-07..2026-11):
- universe = the underlyings of the 2x funds in the pairs table that are in the panel;
- earnings exclusion is conservative: day 0 may not be a Nasdaq-calendar report date or the session after one;
- DEV only: day 0 in 2022-01-03 .. 2025-06-30 with day +5 on or before 2025-06-30.

Per event: ex-ante EWMA(0.94) annualized vol through day 0, 60-session realized vol through day -1, realized vol of
days +1..+5, the stock's 5-session log return, and a SYNTHETIC +2x fund's 5-session log return built from the stock
with the DEV cash-0 carry 12.2%/yr (flagged synthetic). The growth-optimal exposure for the prior round's drift
(+2.8% per 5 sessions, episode t 2.69, shrunk by t^2/(1+t^2)) uses the ex-ante EWMA variance and the frontier rule
of sim_switching.py.

Run: python -I r1_vol_check.py PANEL_PARQUET CORE_PARQUET PAIRS_CSV EARNINGS_PARQUET OUT_JSON
"""
import json
import sys

import numpy as np
import pandas as pd

DEV0, DEV1 = pd.Timestamp("2022-01-03"), pd.Timestamp("2025-06-30")
K2 = 0.122
M_R1, T_R1 = 0.028 * 252 / 5, 2.69


def opt_e(m, v, phi, k2=K2, b=1.0):
    e = phi * m / v
    if e <= b:
        return max(e, 0.0)
    if m <= b * v / phi + k2:
        return b
    return min(phi * (m - k2) / v, 2 * b)


def main(panel, core, pairs_csv, earn_pq, out_json):
    pairs = pd.read_csv(pairs_csv)
    unders = sorted(set(pairs.loc[pairs["leverage"].abs() == 2, "underlying"].astype(str).str.replace(".", "-", regex=False)))
    px = pd.read_parquet(panel, columns=["date", "ticker", "close", "adj_close", "volume"])
    px = px[px["ticker"].isin(unders)]
    px["date"] = pd.to_datetime(px["date"]).dt.normalize()
    px = px.drop_duplicates(["ticker", "date"], keep="last")
    q = pd.read_parquet(core, columns=["date", "ticker", "adj_close"])
    q = q[q["ticker"] == "QQQ"].copy()
    q["date"] = pd.to_datetime(q["date"]).dt.normalize()
    qr = q.drop_duplicates("date").set_index("date")["adj_close"].sort_index().pct_change()
    A = px.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    A = A[A.index <= DEV1]
    DV = (px.pivot(index="date", columns="ticker", values="close") * px.pivot(index="date", columns="ticker", values="volume")).reindex(A.index)
    R = A.pct_change(fill_method=None)
    L = np.log1p(R)
    E = pd.read_parquet(earn_pq, columns=["symbol", "report_date"])
    E["sym"] = E["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False)
    E["d"] = pd.to_datetime(E["report_date"]).dt.normalize()
    cal = A.index
    excl = {}
    for s, d in zip(E["sym"], E["d"]):
        i = cal.searchsorted(d)
        for j in (i, i + 1):
            if 0 <= j < len(cal):
                excl.setdefault(s, set()).add(cal[j])
    ewv = (R ** 2).ewm(alpha=0.06, adjust=False, min_periods=20).mean() * 252
    rv60 = (R ** 2).rolling(60, min_periods=40).mean().shift(1) * 252
    adv20 = DV.rolling(20, min_periods=15).mean().shift(1)
    rows = []
    idx = {d: i for i, d in enumerate(cal)}
    for t in A.columns:
        r = R[t]
        hits = r[(r <= -0.10) & (r.index >= DEV0)].index
        for d0 in hits:
            i = idx[d0]
            if i + 5 >= len(cal):
                continue
            if not (adv20[t].iloc[i] >= 1e9) or not (qr.get(d0, np.nan) > -0.02):
                continue
            if d0 in excl.get(t, set()):
                continue
            fwd = R[t].iloc[i + 1:i + 6]
            if fwd.isna().any():
                continue
            v_ex = float(ewv[t].iloc[i])
            syn = np.log1p(2 * fwd - K2 / 252).sum()
            rows.append({"ticker": t, "date": d0, "r0": float(r.iloc[i]), "ewma_vol": np.sqrt(v_ex), "rv60_vol": float(np.sqrt(rv60[t].iloc[i])),
                         "rv_fwd5_vol": float(np.sqrt((fwd ** 2).mean() * 252)), "stock_log5": float(L[t].iloc[i + 1:i + 6].sum()),
                         "stock_ret5": float(np.expm1(L[t].iloc[i + 1:i + 6].sum())), "syn2x_log5": float(syn),
                         "e_half": opt_e(M_R1 * T_R1 ** 2 / (1 + T_R1 ** 2), v_ex, 0.5),
                         "e_full": opt_e(M_R1 * T_R1 ** 2 / (1 + T_R1 ** 2), v_ex, 1.0)})
    df = pd.DataFrame(rows).sort_values("date")
    gap = df["syn2x_log5"] - df["stock_log5"]
    out = {"window": [str(DEV0.date()), str(DEV1.date())], "events": int(len(df)), "names": int(df["ticker"].nunique()),
           "ewma_vol_median": float(df["ewma_vol"].median()), "ewma_vol_q25": float(df["ewma_vol"].quantile(0.25)),
           "ewma_vol_q75": float(df["ewma_vol"].quantile(0.75)), "rv60_vol_median": float(df["rv60_vol"].median()),
           "rv_fwd5_vol_median": float(df["rv_fwd5_vol"].median()), "rv_fwd5_vol_mean_var_sqrt": float(np.sqrt((df["rv_fwd5_vol"] ** 2).mean())),
           "stock_ret5_mean": float(df["stock_ret5"].mean()), "stock_ret5_median": float(df["stock_ret5"].median()),
           "stock_log5_mean": float(df["stock_log5"].mean()), "syn2x_log5_mean": float(df["syn2x_log5"].mean()),
           "syn2x_minus_stock_log5_mean": float(gap.mean()), "syn2x_beats_stock_share": float((gap > 0).mean()),
           "e_half_median": float(df["e_half"].median()), "share_e_half_uses_fund": float((df["e_half"] > 1).mean()),
           "e_full_median": float(df["e_full"].median()), "share_e_full_uses_fund": float((df["e_full"] > 1).mean()),
           "m_r1_annual": M_R1, "m_r1_shrunk": M_R1 * T_R1 ** 2 / (1 + T_R1 ** 2), "k2_cash0": K2,
           "note": "synthetic +2x fund (stock-built, 12.2%/yr carry, cash 0), DEV only; R1 counts differ from the prior round"}
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
