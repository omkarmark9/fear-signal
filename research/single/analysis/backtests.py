"""Section 4 of the pre-registration: every tier-1 effect mapped to a trade, with the brief's fills, on the analog
panels; split by regime at entry (calm VIX < 20 vs volatile) and by period (<= 2024 vs 2025+).

Vehicles (long-only, options level 2):
  stock / +2x fund (bullish), -2x fund or long put (bearish). Funds are synthetic daily-reset funds built from
  the underlying (the panel has no 2x fund for most names) with the measured all-in cost of real single-stock
  2x funds (results/tier1/letf_check.json: about 12%/yr for +2x, 15%/yr for -2x) and 4% cash; fund half-spread
  15 bp a side; stock 5 bp. Options: Black-Scholes at an ASSUMED implied vol = 1.1 x trailing 20-session realized
  vol (no option history for the panel), 30 calendar days, at the money, 2% of mid half-spread (min $0.05).
Exit variants: 'time' = the window's own end (the test's window); 'scaled' = GTC +20% x |L| / close stop -25% x |L|
for funds (+20%/-25% for stock) inside the same horizon; 'fixed' = +20% / -15% on the vehicle inside the horizon.
python -I backtests.py -> results/backtests/*.csv"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import backtest as BT  # noqa: E402

OUT = C.RES / "backtests"
OUT.mkdir(parents=True, exist_ok=True)
SMP = C.RES / "tier1" / "samples"
px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
cal = C.sessions(px)
core = pd.read_parquet(C.ST / "data" / "core.parquet")
market = core[core.ticker.isin(["SPY", "QQQ", "SMH", "^VIX", "^VIX3M"])].copy()
lc = json.loads((C.RES / "tier1" / "letf_check.json").read_text())
COST_LONG = lc["fit L=+2"]["median_cost_annual"]
COST_INV = lc["fit L=-2"]["median_cost_annual"]
costs = BT.Costs(stock=0.0005, fund=0.0015, option=0.02, option_min=0.05)

# assumed IV: 1.1 x trailing 20-session realized vol, long frame (date, ticker, iv)
w = px.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
rv = np.log(w).diff().rolling(20, min_periods=15).std() * np.sqrt(252) * 1.1
IV = rv.stack().rename("iv").reset_index().rename(columns={"level_1": "ticker"})
IV = IV[np.isfinite(IV["iv"]) & (IV["iv"] > 0.05)]


def sig_from(sample: str, offset_entry, horizon, extra=None):
    """offset_entry: entry close at day0 + offset (int) or a column name holding the entry date."""
    f = SMP / f"{sample}.csv"
    if not f.exists():
        return pd.DataFrame()
    m = pd.read_csv(f)
    rows = []
    for r in m.itertuples():
        i0 = int(r.i0)
        if isinstance(offset_entry, int):
            ie = i0 + offset_entry
            h = horizon
        else:
            da = getattr(r, offset_entry)
            if not isinstance(da, str):
                continue
            ie = int(cal.searchsorted(pd.Timestamp(da)))
            h = i0 - ie if horizon is None else horizon
        if ie < 0 or ie >= len(cal) or h < 1:
            continue
        row = {"ticker": r.ticker, "date": cal[ie], "horizon": int(h)}
        if extra:
            row.update(extra(r))
        rows.append(row)
    return pd.DataFrame(rows)


VEH = {
    "stock": BT.Vehicle(kind="stock"),
    "long2x": BT.Vehicle(kind="letf", leverage=2.0, annual_cost=COST_LONG, cash_rate=0.04, fund_source="synthetic"),
    "inv2x": BT.Vehicle(kind="letf", leverage=-2.0, annual_cost=COST_INV, cash_rate=0.04, fund_source="synthetic"),
    "call": BT.Vehicle(kind="call", moneyness=1.0, dte=30),
    "put": BT.Vehicle(kind="put", moneyness=1.0, dte=30),
}


def rules_for(veh, variant, h):
    L = abs(VEH[veh].leverage) if VEH[veh].kind == "letf" else 1.0
    if variant == "time":
        return BT.ExitRules(horizon=h)
    if variant == "scaled":
        return BT.ExitRules(horizon=h, target=0.20 * L, stop=min(0.25 * L, 0.95))
    return BT.ExitRules(horizon=h, target=0.20, stop=0.15)


# strategy: (sample, entry offset or date column, horizon or None (= to day 0), bullish?, label)
STRATS = [
    ("S1_lockup_bear", "P1", -6, 7, False, "lock-up: entry close d-6, exit close d+1 (P1 window [-5,+1])"),
    ("S1r_lockup_bear_robust", "P1_robust", -6, 7, False, "lock-up robustness panel"),
    ("S2_ndx_add_tradable", "ndx_add", "day_a", None, True, "NDX add: entry close of day a, exit close d0 (CAR[a+1,0])"),
    ("S2b_ndx_add_last4", "ndx_add", -4, 4, True, "NDX add: entry close d-4, exit close d0"),
    ("S3_spx_add_tradable", "spx_add", "day_a", None, True, "S&P add: entry close of day a, exit close d0"),
    ("S4_ndx_post_bear", "ndx_add", 0, 10, False, "NDX add reversal: entry close d0, exit close d+10"),
    ("S4s_spx_post_bear", "spx_add", 0, 10, False, "S&P add reversal: entry close d0, exit close d+10"),
    ("S5_initiation_bull", "P5", -6, 6, True, "initiation: entry close d-6, exit close d0"),
    ("S5p_initiation_post", "P5", 0, 10, True, "initiation post: entry close d0, exit close d+10"),
    ("S6_first_earn_runup", "P6", -6, 5, True, "first earnings: entry close d-6, exit close d-1"),
]
summ, alltr = [], []
for name, smp, off, hor, bull, label in STRATS:
    S = sig_from(smp, off, hor)
    if S.empty:
        print(name, "no signals")
        continue
    vehs = ["stock", "long2x", "call"] if bull else ["inv2x", "put"]
    for veh in vehs:
        for variant in ("time", "scaled", "fixed"):
            if variant != "time" and veh in ("call", "put"):
                continue
            sigs = S.copy()
            base = rules_for(veh, variant, int(sigs["horizon"].max()))
            try:
                res = BT.run_backtest(px, sigs, VEH[veh], base, costs, strategy=f"{name}|{veh}|{variant}",
                                      iv=IV if veh in ("call", "put") else None, market=market, allow_overlap=True)
            except Exception as e:  # noqa: BLE001
                print(name, veh, variant, "ERROR", type(e).__name__, str(e)[:200])
                continue
            if res.trades.empty:
                continue
            sm = res.summary(size_usd=10_000.0, episode_rule="day0")
            sm["label"] = label
            summ.append(sm)
            t = res.trades.copy()
            t["strategy"] = f"{name}|{veh}|{variant}"
            alltr.append(t)
            a = sm[sm.split == "all"].iloc[0]
            print(f"{name:28s} {veh:7s} {variant:6s} n={int(a.get('n_trades', 0)):4d} ep={int(a.get('n_episodes', 0)):3d} "
                  f"mean={a.get('mean', np.nan):+.4f} med={a.get('median', np.nan):+.4f} t={a.get('ep_t', np.nan):+.2f} ep_mean={a.get('ep_mean', np.nan):+.4f} losers={a.get('pct_losers', np.nan):.2f} worst={a.get('worst', np.nan):+.3f}")

# ---- P7 fear trigger (AI names, cluster starts), P8 fade of non-earnings 10% moves, P9 earnings drift
import sys as _s
_s.path.insert(0, "/home/user/fear-signal/src")
from fearsignal import universe as _U
p7 = json.loads((C.RES / "tier1" / "P7.json").read_text())
starts = [pd.Timestamp(c["d"] if isinstance(c, dict) else c) for c in p7.get("clusters", [])]
ai = [t for t in _U.tickers() if t in set(px["ticker"])]
S7 = pd.DataFrame([{"ticker": t, "date": d, "horizon": 10} for d in starts for t in ai if d in cal])
MOVES = []
for smp, h, off, lab in (("move_noearn", 5, 0, "S8_fade_noearn"), ("move_earn", 19, 1, "S9_drift_earn")):
    f = SMP / f"{smp}.csv"
    if f.exists():
        m = pd.read_csv(f)
        m["ie"] = m["i0"].astype(int) + off
        m = m[m["ie"] < len(cal)]
        m["date"] = [cal[i] for i in m["ie"]]
        m["horizon"] = h
        MOVES.append((lab, m))
EXTRA = [("S7_fear_rebound_ai", S7, True, "fear trigger: entry close of the cluster start, 10 sessions, each AI name")]
for lab, m in MOVES:
    up, dn = m[m["sign"] > 0], m[m["sign"] < 0]
    if lab.startswith("S8"):                    # fade: after an up-move buy the bear vehicle, after a down-move the bull one
        EXTRA += [(lab + "_after_up", up[["ticker", "date", "horizon"]], False, "fade +10% non-earnings days, 5 sessions"),
                  (lab + "_after_down", dn[["ticker", "date", "horizon"]], True, "fade -10% non-earnings days, 5 sessions")]
    else:                                       # drift: follow the move from day +1 close for 19 sessions
        EXTRA += [(lab + "_after_up", up[["ticker", "date", "horizon"]], True, "follow +10% earnings days, d+1..d+20"),
                  (lab + "_after_down", dn[["ticker", "date", "horizon"]], False, "follow -10% earnings days, d+1..d+20")]
for name, S, bull, label in EXTRA:
    if S is None or len(S) == 0:
        print(name, "no signals"); continue
    vehs = ["stock", "long2x"] if bull else ["inv2x", "put"]
    for veh in vehs:
        for variant in ("time", "scaled", "fixed"):
            if variant != "time" and veh in ("call", "put"):
                continue
            base = rules_for(veh, variant, int(S["horizon"].max()))
            try:
                res = BT.run_backtest(px, S.copy(), VEH[veh], base, costs, strategy=f"{name}|{veh}|{variant}",
                                      iv=IV if veh in ("call", "put") else None, market=market, allow_overlap=True)
            except Exception as e:  # noqa: BLE001
                print(name, veh, variant, "ERROR", type(e).__name__, str(e)[:200]); continue
            if res.trades.empty:
                continue
            sm = res.summary(size_usd=10_000.0, episode_rule="day0")
            sm["label"] = label
            summ.append(sm)
            t = res.trades.copy(); t["strategy"] = f"{name}|{veh}|{variant}"; alltr.append(t)
            a = sm[sm.split == "all"].iloc[0]
            print(f"{name:28s} {veh:7s} {variant:6s} n={int(a.get('n_trades', 0)):5d} ep={int(a.get('n_episodes', 0)):3d} "
                  f"mean={a.get('mean', np.nan):+.4f} med={a.get('median', np.nan):+.4f} t={a.get('ep_t', np.nan):+.2f} "
                  f"ep_mean={a.get('ep_mean', np.nan):+.4f} losers={a.get('pct_losers', np.nan):.2f} worst={a.get('worst', np.nan):+.3f}")

S = pd.concat(summ, ignore_index=True) if summ else pd.DataFrame()
S.to_csv(OUT / "summary_events.csv", index=False)
if alltr:
    pd.concat(alltr, ignore_index=True).to_csv(OUT / "trades_events.csv.gz", index=False)
print("saved", len(S), "summary rows")
