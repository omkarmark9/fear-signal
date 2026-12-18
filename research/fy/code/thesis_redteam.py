"""Red-team numbers for research/fy/thesis/REDTEAM.md.

Run:  /home/user/.venv-edge/bin/python -I research/fy/code/thesis_redteam.py

Reads local files only (no network, no Yahoo download):
  - data/raw/thesis/prices/*.parquet        T1's Yahoo bars (closes through 12-16 or 12-17)
  - data/raw/thesis/t4/analog/*.parquet      T4's pre-2019 Yahoo bars (2000 analog)
  - data/raw/thesis/redteam/rh_snapshot_20261217.json   Robinhood fundamentals + official 12-17 closes
  - data/raw/thesis/redteam/fred/*.csv       FRED series fetched 2026-12-18 (curl --http1.1)
  - research/fy/results/thesis_t2_company_table.csv, thesis_t2_fundamentals.json (T2, fundamentals)
  - research/fy/results/thesis_math_xbrl_signals.csv (T4, XBRL inventory and revenue)

Labels printed next to every number:
  LIVE = prices after the 2026-11-27 close only (returns are anchored at that close)
  HI   = uses prices inside the holdout window 2019-01-02..2026-11-27 (holdout-informed)
  PRE  = prices before 2019 only
  FUND = company fundamentals or published forecasts, no prices
  ALG  = algebra on assumed inputs (no price data at all)

Hygiene: this script computes no return of any leveraged fund and no return of any trading
rule over any period. Section E evaluates the task's g_L formula on assumed inputs only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PRICES = ROOT / "data/raw/thesis/prices"
ANALOG = ROOT / "data/raw/thesis/t4/analog"
RT = ROOT / "data/raw/thesis/redteam"
RES = ROOT / "research/fy/results"

HOLDOUT_START = pd.Timestamp("2019-01-02")
HOLDOUT_END = pd.Timestamp("2026-11-27")
SNAP = json.loads((RT / "rh_snapshot_20261217.json").read_text())


def hdr(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def ycl(ticker: str, folder: Path = PRICES) -> pd.Series:
    df = pd.read_parquet(folder / f"{ticker}.parquet")
    s = df.assign(date=pd.to_datetime(df["date"])).set_index("date")["close"].astype(float)
    return s.sort_index()


def yadj(ticker: str, folder: Path = ANALOG) -> pd.Series:
    df = pd.read_parquet(folder / f"{ticker}.parquet")
    s = df.assign(date=pd.to_datetime(df["date"])).set_index("date")["adj_close"].astype(float)
    return s.sort_index().dropna()


def rh_close(ticker: str) -> float:
    return float(SNAP["quotes"][ticker]["close_1217"])


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# --------------------------------------------------------------------------------------------
# A. LITE's live-window "optics leadership" = MRVL beta + merger-arbitrage spread compression
# --------------------------------------------------------------------------------------------
def section_a() -> None:
    hdr("A. LITE vs SMH in the live window, decomposed (LIVE; anchored at the 2026-11-27 close)")
    ratio = 4.5  # MRVL shares per LITE share (Marvell release 2026-11-02, as quoted in T1)
    base = pd.Timestamp("2026-11-27")
    lite, mrvl, smh = ycl("LITE"), ycl("MRVL"), ycl("SMH")
    ends = {
        "2026-12-16 (Yahoo)": (lite[pd.Timestamp("2026-12-16")], mrvl[pd.Timestamp("2026-12-16")],
                               smh[pd.Timestamp("2026-12-16")]),
        "2026-12-17 (Robinhood official)": (rh_close("LITE"), rh_close("MRVL"), rh_close("SMH")),
    }
    l0, m0, s0 = lite[base], mrvl[base], smh[base]
    sp0 = ratio * m0 / l0 - 1
    print(f"base 11-27 closes: LITE {l0:.2f}  MRVL {m0:.2f}  SMH {s0:.2f}; gross spread to 4.5xMRVL {sp0:+.1%}")
    for lab, (l1, m1, s1) in ends.items():
        rl, rm, rs = math.log(l1 / l0), math.log(m1 / m0), math.log(s1 / s0)
        sp1 = ratio * m1 / l1 - 1
        spread_term = math.log(1 + sp0) - math.log(1 + sp1)
        assert abs(rl - (rm + spread_term)) < 1e-12
        print(f"end {lab}: LITE {l1:.2f} MRVL {m1:.2f} SMH {s1:.2f}; spread {sp1:+.1%}")
        print(f"   log LITE-SMH {rl - rs:+.3f} = MRVL-SMH {rm - rs:+.3f} + spread compression {spread_term:+.3f}"
              f"  -> MRVL share {(rm - rs) / (rl - rs):.0%}, spread share {spread_term / (rl - rs):.0%}")
    print("Other US optics names, log vs SMH, 11-27 close -> 12-17 official close (LIVE):")
    for t in ["COHR", "FN", "CIEN", "AAOI", "ANET", "CRDO", "ALAB", "CLS", "CSCO", "GLW", "NVDA", "AVGO", "MU"]:
        p0 = ycl(t)[base]
        print(f"   {t:5s} {math.log(rh_close(t) / p0) - math.log(rh_close('SMH') / s0):+.3f}")
    m = mrvl.loc["2026-10-26":"2026-11-27"]
    lo_d = m.loc["2026-11-02":].idxmin()
    print("MRVL around the 2026-11-02 deal announcement (HI: holdout prices): " +
          ", ".join(f"{d.date()} {v:.2f}" for d, v in m.loc["2026-10-27":"2026-11-03"].items()) +
          f"; low close {m[lo_d]:.2f} on {lo_d.date()}")
    print(f"   10-30 close -> low {m[lo_d] / m[pd.Timestamp('2026-10-30')] - 1:+.1%}; "
          f"11-02 close -> low {m[lo_d] / m[pd.Timestamp('2026-11-02')] - 1:+.1%}; "
          f"10-28 close -> 10-30 close {m[pd.Timestamp('2026-10-30')] / m[pd.Timestamp('2026-10-28')] - 1:+.1%}")
    print("Overnight 24-hour-session trade (thin) vs 12-17 official close, ~01:00-01:18 ET 12-18 (LIVE):")
    row = []
    for t, q in SNAP["quotes"].items():
        row.append(f"{t} {q['overnight'] / q['close_1217'] - 1:+.1%}")
    print("   " + ", ".join(row))


# --------------------------------------------------------------------------------------------
# B. Valuation at live prices (Robinhood 12-17 market caps) against fundamentals
# --------------------------------------------------------------------------------------------
def section_b() -> None:
    hdr("B. Valuation at the 2026-12-17 close (LIVE prices x FUND)")
    ct = pd.read_csv(RES / "thesis_t2_company_table.csv")
    f = SNAP["fundamentals"]
    pe_smh = f["SMH"]["pe_ratio"]
    print(f"Robinhood trailing P/E: SMH {pe_smh:.1f}, SOXX {f['SOXX']['pe_ratio']:.1f}, QQQ {f['QQQ']['pe_ratio']:.1f}, "
          f"SPY {f['SPY']['pe_ratio']:.1f}")
    rows = []
    for _, r in ct.iterrows():
        t = r["symbol"]
        if t not in f:
            continue
        mc = f[t]["market_cap"] / 1e6  # USD m
        q_rev, q_ni = float(r["revenue_usdm"]), float(r["net_income_usdm"])
        rr_pe = mc / (4 * q_ni) if q_ni > 0 else float("nan")
        rows.append({
            "ticker": t, "period_end": r["period_end"], "mcap_bn": mc / 1e3,
            "rh_trailing_pe": f[t]["pe_ratio"],
            "runrate_pe": rr_pe,
            "runrate_ps": mc / (4 * q_rev),
            "ttm_ps": mc / float(r["ttm_rev_usdm"]),
            "rev_yoy_pct": r["rev_yoy_pct"],
            "eps_multiple_to_smh_pe_flat_price": rr_pe / pe_smh if q_ni > 0 else float("nan"),
        })
    out = pd.DataFrame(rows).sort_values("runrate_ps", ascending=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(out.round(2).to_string(index=False))
    print("Note: NVDA's T2 row is FQ2 FY27 (to 2026-07-26), so its run-rate ratios are stale; use RH trailing P/E.")
    print("Names without a T2 row (RH trailing P/E only):",
          ", ".join(f"{t} {f[t]['pe_ratio']:.1f}" for t in ["FN", "CLS", "APH", "TSM", "AXTI", "ORCL", "NBIS"]))
    hi = ["LITE", "COHR", "FN", "AAOI", "CIEN", "GLW", "ANET", "CRDO", "ALAB", "MRVL", "NVDA", "MU", "AVGO", "SMH"]
    print("Distance of the 12-17 close from the 52-week high (HI: the highs are holdout prices):")
    for t in hi:
        px = rh_close(t) if t in SNAP["quotes"] else None
        if px is None:
            continue
        print(f"   {t:5s} close {px:9.2f}  52w high {f[t]['high_52w']:9.2f} ({f[t]['high_52w_date']})  "
              f"{px / f[t]['high_52w'] - 1:+.1%}")


# --------------------------------------------------------------------------------------------
# C. Units vs dollars: TrendForce December revision and LightCounting's 2027 optics forecast
# --------------------------------------------------------------------------------------------
def section_c() -> None:
    hdr("C. TrendForce units vs capex dollars, and optics content per server (FUND, published forecasts)")
    capex_2027_g = 0.548    # TrendForce 2026-12-04, ~$1.46T, growth as computed in T3 [M]
    capex_2028_g = 1.67 / 1.46 - 1  # TrendForce 2026-12-04: 2028 nearly $1.67T
    units = {"2027 Oct vintage": 0.36, "2027 Dec vintage": 0.30, "2028 Dec vintage": 0.10}  # TF 10-14 / 12-04
    lc_2027 = 0.76          # LightCounting Ethernet transceivers 2027 (Lightwave 2026-10-08)
    print(f"2028 capex growth implied by $1.46T -> $1.67T: {capex_2028_g:+.1%}")
    print(f"2027 unit-forecast revision Oct->Dec: {(1 + units['2027 Dec vintage']) / (1 + units['2027 Oct vintage']) - 1:+.1%} "
          "to the 2027 unit level")
    d27 = (1 + capex_2027_g) / (1 + units["2027 Dec vintage"]) - 1
    d28 = (1 + capex_2028_g) / (1 + units["2028 Dec vintage"]) - 1
    print(f"capex dollars per AI server: 2027 {d27:+.1%}, 2028 {d28:+.1%}  (price/mix inflation, incl. memory)")
    content = (1 + lc_2027) / (1 + units["2027 Dec vintage"]) - 1
    print(f"optics revenue per AI server implied for 2027 (LC +76% / TF units +30%): {content:+.1%}")
    for u in [0.30, 0.20, 0.10]:
        print(f"   if 2027 units are {u:+.0%} at that content growth, optics revenue grows {(1 + u) * (1 + content) - 1:+.1%}")
    print(f"second derivative of capex growth 2027->2028: {capex_2028_g - capex_2027_g:+.1%} points")


# --------------------------------------------------------------------------------------------
# D. T4's inventory-days convention, and T2's AAOI inventory claim
# --------------------------------------------------------------------------------------------
def section_d() -> None:
    hdr("D. Days of inventory: which quarter T4's start values come from (FUND, SEC XBRL via T4's CSV)")
    x = pd.read_csv(RES / "thesis_math_xbrl_signals.csv")
    s = x[x["block"] == "supplier"].copy()
    s["quarter_end"] = pd.to_datetime(s["quarter_end"])
    t4 = {"COHR": (133, 211), "CSCO": (54, 87), "CRDO": (146, 186), "ALAB": (75, 113),
          "NVDA": (106, 124), "LITE": (134, 119), "CIEN": (110, 71), "ANET": (245, 220)}
    for t, (start, end) in t4.items():
        g = s[s["ticker"] == t].sort_values("quarter_end").reset_index(drop=True)
        if g.empty:
            print(f"{t}: no rows")
            continue
        n = len(g) - 1
        dio = g["dio_days"].to_numpy()
        lags = [k for k in range(1, min(7, n + 1)) if abs(dio[n - k] - start) < 0.6]
        yoy = dio[n - 4] if n >= 4 else float("nan")
        lag5 = dio[n - 5] if n >= 5 else float("nan")
        print(f"{t:5s} latest {g['quarter_end'][n].date()} DIO {dio[n]:.0f} (T4 end {end}); T4 start {start} matches lag(s) "
              f"{lags} quarters; YoY (lag 4) DIO {yoy:.0f}; lag-5 DIO {lag5:.0f}; "
              f"min of lags 1-6 {np.nanmin(dio[max(0, n - 6):n]):.0f}; inv YoY {g['inv_yoy'][n]:+.0%} vs rev YoY {g['rev_yoy'][n]:+.0%}")
    j = json.loads((RES / "thesis_t2_fundamentals.json").read_text())
    sr = j["sourced_ratios"]
    print("AAOI (T2's own JSON): inventory multiple since Dec-2025 =",
          sr["aaoi_inventory_multiple_since_dec25"]["value"], "x; inventory cover (quarters of revenue) =",
          sr["aaoi_inventory_cover_quarters"]["value"])


# --------------------------------------------------------------------------------------------
# E. Pre-mortem algebra for a 2x daily-reset position (ALG: assumed inputs only)
# --------------------------------------------------------------------------------------------
R, S_SPREAD, ER, L = 0.044, 0.005, 0.0095, 2.0  # r = 13-week bill 12-17 (T4); s and ER as in T4


def fund_log(x_under: float, sigma: float, t: float = 1.0) -> float:
    """Log growth of a daily-reset L-x position given the underlying's log move x and realized sigma.
    Identity implied by the task's g_L formula: ln F = L x - (L-1)(r+s)T - ER T - L(L-1) sigma^2 T/2."""
    return L * x_under - (L - 1) * (R + S_SPREAD) * t - ER * t - L * (L - 1) * sigma ** 2 * t / 2


def section_e() -> None:
    hdr("E. Pre-mortem algebra: 2x daily-reset, 1 year (ALG; r 4.40%, s 0.5%, ER 0.95%)")
    sigmas = [0.50, 0.60, 0.76, 0.82, 1.00]   # 0.76 / 0.82 = T4's live networking / optics basket sigma (14 returns)
    print("Fund outcome when the underlying ends flat or down 20%, by realized sigma:")
    for sg in sigmas:
        print(f"   sigma {sg:.2f}: flat underlying -> fund {math.exp(fund_log(0.0, sg)) - 1:+.1%}; "
              f"underlying -20% -> fund {math.exp(fund_log(math.log(0.8), sg)) - 1:+.1%}; "
              f"underlying move that gives fund -70%: {math.exp((math.log(0.3) + (L - 1) * (R + S_SPREAD) + ER + L * (L - 1) * sg ** 2 / 2) / L) - 1:+.1%}")
    print("P(fund <= -70% after 1 year) under GBM, by the underlying's median (geometric) log growth g1:")
    for sg in sigmas:
        cells = []
        for g1 in [-0.20, 0.0, 0.20, 0.40]:
            m = fund_log(g1, sg)                # median fund log growth
            p = phi((math.log(0.3) - m) / (L * sg))
            cells.append(f"g1 {g1:+.0%}: {p:.0%} (median fund {math.exp(m) - 1:+.0%})")
        print(f"   sigma {sg:.2f}: " + "; ".join(cells))
    print("Underlying median growth g1 at which the 2x median just matches 1x (g1 = (L-1)(r+s)+ER+L(L-1)s^2/2)/(L-1)):")
    for sg in sigmas:
        print(f"   sigma {sg:.2f}: g1* = {((L - 1) * (R + S_SPREAD) + ER + L * (L - 1) * sg ** 2 / 2) / (L - 1):.1%} log/yr")


# --------------------------------------------------------------------------------------------
# F. 2000 analog: what came after a -62% drawdown in the optics/telecom names (PRE)
# --------------------------------------------------------------------------------------------
def section_f() -> None:
    hdr("F. 2000 analog: further fall after the first close 62% below the 1999-2001 peak (PRE, adj_close)")
    rows = []
    for t in ["GLW", "CIEN", "VIAV", "CSCO", "NOK", "ERIC", "IDX_NDX", "IDX_SOX"]:
        s = yadj(t)
        win = s.loc["1999-01-01":"2001-06-30"]
        pk_d, pk = win.idxmax(), win.max()
        after = s.loc[pk_d:"2003-12-31"]
        hit = after[after <= 0.38 * pk]
        if hit.empty:
            rows.append({"ticker": t, "peak_date": pk_d.date(), "note": "never -62%"})
            continue
        d62, p62 = hit.index[0], hit.iloc[0]
        tail = s.loc[d62:"2003-12-31"]
        tr_d, tr = tail.idxmin(), tail.min()
        seg = s.loc[d62:tr_d]
        run_min = seg.cummin()
        best_rally = (seg / run_min - 1).max()
        lr = np.log(seg).diff().dropna()
        rows.append({
            "ticker": t, "peak_date": pk_d.date(), "date_at_-62%": d62.date(),
            "months_peak_to_-62": round((d62 - pk_d).days / 30.44, 1),
            "trough_date": tr_d.date(), "months_-62_to_trough": round((tr_d - d62).days / 30.44, 1),
            "further_fall_from_-62": f"{tr / p62 - 1:+.0%}", "peak_to_trough": f"{tr / pk - 1:+.1%}",
            "best_rally_before_trough": f"{best_rally:+.0%}",
            "vol_-62_to_trough": f"{lr.std() * math.sqrt(252):.0%}",
        })
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(rows).to_string(index=False))
    print("Survivors only (no JDSU-era names missing from Yahoo such as Nortel, Lucent, JNPR, Sycamore).")


# --------------------------------------------------------------------------------------------
# G. Credit and rates (FRED, fetched 2026-12-18)
# --------------------------------------------------------------------------------------------
def fred(name: str) -> pd.Series:
    df = pd.read_csv(RT / "fred" / f"{name}.csv")
    df.columns = ["date", "v"]
    df["v"] = pd.to_numeric(df["v"], errors="coerce")
    return df.dropna().assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["v"]


def section_g() -> None:
    hdr("G. Credit and rates (FRED)")
    hy = fred("BAMLH0A0HYM2")
    print(f"HY OAS latest {hy.index[-1].date()} {hy.iloc[-1]:.2f}; 11-27 {hy.get(pd.Timestamp('2026-11-27'), float('nan')):.2f}; "
          f"max since 2026-10-01 {hy.max():.2f} on {hy.idxmax().date()}; gap to 4.61 = {(4.61 - hy.iloc[-1]) * 100:.0f}bp")
    print(f"   HY OAS change in the live window: {(hy.iloc[-1] - hy[pd.Timestamp('2026-11-27')]) * 100:+.0f}bp")
    for n in ["BAMLC0A4CBBB", "DGS10", "DGS30", "DFII10", "T10YIE"]:
        s = fred(n)
        b = s.get(pd.Timestamp('2026-11-27'), float('nan'))
        print(f"{n:13s} latest {s.index[-1].date()} {s.iloc[-1]:.2f}; 11-27 {b:.2f}; change {(s.iloc[-1] - b) * 100:+.0f}bp")
    full = fred("DFII10_full")
    last = full.iloc[-1]
    live = full[full.index > HOLDOUT_END]
    print(f"DFII10 full history from {full.index[0].date()}: latest {last:.2f} ({full.index[-1].date()}); "
          f"live-window range {live.min():.2f}-{live.max():.2f}")
    before_live = full[(full.index <= HOLDOUT_END) & (full >= last)]
    print(f"   last close at or above {last:.2f} before the live window: "
          f"{before_live.index[-1].date() if len(before_live) else 'none'} (HI: scans 2019-2026 rates)")
    hold = full[(full.index >= HOLDOUT_START) & (full.index <= HOLDOUT_END)]
    print(f"   max inside 2019-01-02..2026-11-27: {hold.max():.2f} on {hold.idxmax().date()} (HI); "
          f"latest is {(hold.max() - last) * 100:.0f}bp below it")
    pre = full[full.index < HOLDOUT_START]
    print(f"   max before 2019: {pre.max():.2f} on {pre.idxmax().date()} (PRE); last pre-2019 close at or above "
          f"{live.max():.2f}: {pre[pre >= live.max()].index[-1].date() if (pre >= live.max()).any() else 'none'} (PRE)")


# --------------------------------------------------------------------------------------------
# H. How fragile T4's 14-return live volatility is (LIVE)
# --------------------------------------------------------------------------------------------
def section_h() -> None:
    hdr("H. SMH live realized volatility, 11-27 close -> 12-17 close (LIVE)")
    smh = ycl("SMH").loc["2026-11-27":"2026-12-16"].copy()
    smh.loc[pd.Timestamp("2026-12-17")] = rh_close("SMH")
    lr = np.log(smh).diff().dropna()
    ann = lambda v: float(np.sqrt((v ** 2).mean() * 252)) if len(v) else float("nan")  # zero-mean convention
    print(f"n = {len(lr)} returns; 12-16 {math.exp(lr.iloc[-2]) - 1:+.1%}, 12-17 {math.exp(lr.iloc[-1]) - 1:+.1%}")
    print(f"vol all {ann(lr):.0%}; ex 12-17 {ann(lr.iloc[:-1]):.0%}; ex 12-16 and 12-17 {ann(lr.iloc[:-2]):.0%}; "
          f"sample-sd convention all {lr.std() * math.sqrt(252):.0%}")
    loo = [ann(lr.drop(lr.index[i])) for i in range(len(lr))]
    print(f"leave-one-out range {min(loo):.0%} to {max(loo):.0%}")


if __name__ == "__main__":
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
    section_f()
    section_g()
    section_h()
