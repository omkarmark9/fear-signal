"""Vehicle choice for ANT: for each holding window from the 2026-12-14 close, every allowed vehicle's per-path return
under P (the path model with overlays) and under Q (the same paths reweighted to reprice the chain), then
E_P, E_Q, the edge E_P - E_Q, P(loss), the 5% CVaR, and the growth-optimal fraction of capital under P with
estimation error (half the edge treated as uncertain: v_m = (edge/2)^2, an ASSUMPTION) and the 25% name cap.

Vehicles (options level 2, no shorting, no spreads):
  stock (5 bp half-spread); ANUU +2x (all-in cost from the 2x-fund panel, 4 bp half-spread, ASSUMED);
  ANDD -2x (panel cost, 8 bp half-spread = 1 cent on $6.41); long calls / puts held to expiry, bought at the ask;
  covered call (stock at the ask, call sold at the bid, held to expiry); cash-secured put (put sold at the bid,
  strike in cash earning 3.9%).
Fractions: 'f' is the share of capital committed: premium for long options, the stock cost (net of the call
premium) for a covered call, the strike cash for a CSP.
python -I ant_vehicles.py -> results/ant/vehicles.csv, vehicles.json"""
from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

OUT = C.RES / "ant"
Z = np.load(OUT / "ant_paths.npz")
close = Z["close"].astype(np.float64)
dates = pd.DatetimeIndex(Z["dates"])
wq = np.load(OUT / "ant_q_weights.npy")
N = close.shape[0]
wp = np.full(N, 1.0 / N)
S0, R = 123.21, 0.039
lc = json.loads((C.RES / "tier1" / "letf_check.json").read_text())
COST = {2.0: lc["fit L=+2"]["median_cost_annual"], -2.0: lc["fit L=-2"]["median_cost_annual"]}
HS = {"stock": 0.0005, 2.0: 0.0004, -2.0: 0.0008}
ch = pd.read_csv(C.ST / "data" / "chains" / "ANT_rh_20261214_close.csv")
ch = ch[(ch.bid_price > 0) & (ch.ask_price > ch.bid_price)]
EXP = ["2026-12-18", "2026-12-31", "2027-01-15", "2027-01-29", "2027-02-19", "2027-03-19"]
MONEY = [0.80, 0.90, 1.00, 1.10, 1.20, 1.30]


def fund_paths(L, j):
    """Daily-reset NAV from the S0 close to the close of session j on every path, with cost and cash."""
    lr = np.column_stack([np.full(N, S0), close[:, : j + 1]])
    r = lr[:, 1:] / lr[:, :-1] - 1.0
    rc = R / 252.0
    g = 1.0 + L * r + (1.0 - L) * rc - COST[L] / 252.0
    return np.prod(np.maximum(g, 0.0), axis=1)


def stats_for(Rv, label, extra, eq_analytic=None):
    Rv = np.asarray(Rv, float)
    ep = float(wp @ Rv)
    # path-dependent payoffs (daily-reset funds) are not priced by terminal-marginal reweighting: their
    # risk-neutral value is exact carry, so E_Q comes from the analytic value there
    eq = float(wq @ Rv) if eq_analytic is None else float(eq_analytic)
    loss = float(wp @ (Rv < 0))
    srt = np.argsort(Rv)
    cw = np.cumsum(wp[srt])
    cvar = float(np.sum(Rv[srt][cw <= 0.05] * wp[srt][cw <= 0.05]) / max(np.sum(wp[srt][cw <= 0.05]), 1e-12))
    edge = ep - eq
    # growth-optimal f under P with an uncertainty haircut: shift every path by a draw of the edge error
    fs = np.linspace(0.0, 1.0, 101)
    best_f, best_g = 0.0, 0.0
    v_sd = abs(edge) / 2.0
    shocks = np.array([-1.0, 0.0, 1.0]) * v_sd * math.sqrt(1.5)          # 3-point Gauss-Hermite in the edge error
    sw = np.array([1 / 6, 2 / 3, 1 / 6])
    for f in fs[1:]:
        gg = 0.0
        for s_, w_ in zip(shocks, sw):
            x = 1.0 + f * (Rv - s_)
            if np.any(x <= 0):
                gg = -np.inf
                break
            gg += w_ * float(wp @ np.log(x))
        if gg > best_g:
            best_f, best_g = float(f), gg
    q = np.quantile(Rv, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"window_end": label, **extra, "E_P": ep, "E_Q": eq, "edge": edge, "P_loss": loss, "CVaR5_P": cvar,
            "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
            "kelly_f_haircut": best_f, "kelly_f_capped": min(best_f, 0.25), "growth_at_f": best_g}


rows = []
for exp in EXP:
    j = int(dates.searchsorted(pd.Timestamp(exp)))
    if j >= len(dates) or dates[j] != pd.Timestamp(exp):
        continue
    ST = close[:, j]
    T = (pd.Timestamp(exp) - pd.Timestamp("2026-12-14")).days / 365.0
    # stock and funds
    sp = (1 - HS["stock"]) / (1 + HS["stock"])
    eq_stock = math.exp((R - 0.003) * T) * sp - 1.0
    rows.append(stats_for(ST / S0 * sp - 1.0, exp, {"vehicle": "stock", "K": None}, eq_stock))
    for L, nm in ((2.0, "ANUU"), (-2.0, "ANDD")):
        nav = fund_paths(L, j)
        fsp = (1 - HS[L]) / (1 + HS[L])
        eq_f = (1.0 + (L * (R - 0.003) + (1.0 - L) * R - COST[L]) / 252.0) ** (j + 1) * fsp - 1.0
        rows.append(stats_for(nav * fsp - 1.0, exp, {"vehicle": nm, "K": None}, eq_f))
    g = ch[ch.expiration_date == exp]
    for m in MONEY:
        for typ in ("call", "put"):
            gg = g[g.type == typ]
            if gg.empty:
                continue
            o = gg.iloc[(gg.strike_price - m * S0).abs().argsort()[:1]].iloc[0]
            K, bid, ask = float(o.strike_price), float(o.bid_price), float(o.ask_price)
            if (ask - bid) > 0.5 * (ask + bid):
                continue
            pay = np.maximum(ST - K, 0.0) if typ == "call" else np.maximum(K - ST, 0.0)
            # tail-driven quotes: a premium under $0.25 or a model chance of finishing in the money under 5% makes the
            # "edge" a statement about the model's extreme tail, which nothing here validates; flagged, not ranked
            p_itm = float(wp @ (pay > 0))
            tail = (ask < 0.25) or (p_itm < 0.05)
            extra = {"K": K, "bid": bid, "ask": ask, "spread_pct_mid": (ask - bid) / (0.5 * (ask + bid)),
                     "p_itm_P": p_itm, "tail_flag": bool(tail)}
            rows.append(stats_for(pay / ask - 1.0, exp, {"vehicle": f"long {typ}", **extra}))
            if typ == "call" and m >= 1.0:          # covered call: stock at ask, call at bid, to expiry
                cost = S0 * (1 + HS["stock"]) - bid
                val = np.minimum(ST, K) * (1 - HS["stock"])
                rows.append(stats_for(val / cost - 1.0, exp, {"vehicle": "covered call", **extra}))
            if typ == "put" and m <= 1.0:           # cash-secured put: premium at bid, strike cash at 3.9%
                cash = K
                val = cash * math.exp(R * T) + bid - pay
                rows.append(stats_for(val / cash - 1.0, exp, {"vehicle": "cash-secured put", **extra}))
D = pd.DataFrame(rows)
D.to_csv(OUT / "vehicles.csv", index=False)
top = D.sort_values("growth_at_f", ascending=False).groupby("window_end").head(3)
print(top[["window_end", "vehicle", "K", "E_P", "E_Q", "edge", "P_loss", "CVaR5_P", "kelly_f_haircut", "growth_at_f"]]
      .round(4).to_string())
json.dump({"n_paths": int(N), "overlays": json.loads((OUT / "overlays.json").read_text()).get("version")
           if (OUT / "overlays.json").exists() else "none", "rows": len(D)}, open(OUT / "vehicles.json", "w"), indent=1)
