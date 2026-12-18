"""THESIS.md sections 6-7: priors, haircut Kelly leverage in calm and volatile regimes, and the vehicle table.

Research only. Nothing here places, routes, reviews, approves or cancels an order. Nothing here reads, prices or
computes the return of a leveraged fund or of any trading rule, over any period. Leveraged funds enter only through
their static facts (assets, 60-session dollar volume, expense ratio, inception) taken from
research/fy/results/letf_universe.csv, and through the drag FORMULA evaluated at the UNDERLYING's volatility.

Run with the edge venv in isolated mode:

    PY="/home/user/.venv-edge/bin/python -I"
    $PY research/fy/code/thesis_priors.py download   # Yahoo daily bars of the underlyings -> data/raw/thesis/priors/
    $PY research/fy/code/thesis_priors.py download --only XLK   # one symbol; the other files are left as they are
    $PY research/fy/code/thesis_priors.py compute    # prints every table used in research/fy/docs/THESIS.md
    $PY research/fy/code/thesis_priors.py markdown   # the same numbers as the markdown tables pasted into THESIS.md

The script writes no results file (the THESIS task names only THESIS.md and the predictions CSV); rerun `compute`
to reproduce the printed tables. Do not run `download` between 06:00-07:20 ET or 16:40-17:50 ET.

Hygiene (pre-registered leveraged-fund study, HOLDOUT = 2019-01-02 .. 2026-11-27):
  * Volatility is a price descriptive of stocks and unleveraged ETFs. Any figure that uses a price inside the holdout
    is tagged [HI]. The live window uses only returns that end after the 2026-11-27 close [LIVE].
  * Pre-2019 regimes for QQQ and SMH come from T4's analog files (exclusive end 2019-01-01) [PRE].
  * The priors are JUDGMENT (a scenario table typed in below), not estimates from any price window. No mean return
    of anything is estimated from prices here.
  * 60-session dollar volumes in letf_universe.csv span holdout dates [HI]; assets and fees are static facts.

Model (see THESIS.md section 6):
  * Prior on the 12-month drift m = E[mu] - r (arithmetic, excess of T-bills): a three-scenario mixture
    S1 boom extends / S2 delivered but de-rated / S3 order-cycle or financing bust, with probabilities SCEN_P and a
    normal spread inside each scenario; single names add an idiosyncratic drift spread TAU_IDIO.
  * tau = sd of that prior. Haircut Kelly L = (m - s) / (sigma^2 + tau^2): the one-year buy-and-hold variance of a
    position whose drift is uncertain (the owner's play holds funds with a take-profit, not a daily-rebalanced
    constant leverage). Half Kelly = L / 2. Also: the task formula without haircut, (m - s) / sigma^2, and the
    feasible optimum under thesis_math.g_fund's piecewise costs at sigma_eff = sqrt(sigma^2 + tau^2), cap 3.
  * Regimes: calm = 25th percentile of rolling 63-session sigma since 2021 or listing [HI]; volatile = the latest
    63-session sigma to 2026-12-17 [HI]; live = returns after the 2026-11-27 close [LIVE] (13-14 returns).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thesis_math as TM  # noqa: E402  (g_fund, hurdle_mu, kelly_L, kelly_opt, Yahoo helpers, constants)

ROOT = HERE.parents[2]
RAW = ROOT / "data" / "raw" / "thesis" / "priors"          # git-ignored (data/raw/)
ANALOG_DIR = ROOT / "data" / "raw" / "thesis" / "t4" / "analog"
LETF = ROOT / "research" / "fy" / "results" / "letf_universe.csv"
UNIVERSE_PY = ROOT / "src" / "fearsignal" / "universe.py"

HO_START, HO_END = pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27")
START, END_EXCL = "2021-01-01", "2026-12-18"
TD = 252
R = 0.044          # 13-week bill, coupon equivalent, 2026-12-17 (T4: thesis_math_inputs.csv, U.S. Treasury)
S = TM.S_BASE      # 0.5% financing spread over the bill (task spec); 1.0% shown as a sensitivity
S_HI = 0.010
ER_LEV = TM.ER_LEV # 0.95% for the generic 2x of the Kelly table; fund-specific ERs in the vehicle table
SEED = 20261218

BASKETS = {"QQQ": ["QQQ"], "SMH": ["SMH"],
           "OPTICS_EW": ["COHR", "LITE", "FN", "AAOI", "CIEN"],
           "NETWORK_EW": ["ANET", "CRDO", "MRVL", "ALAB", "CLS"]}
ER_1X = {"QQQ": 0.0018, "SMH": 0.0035, "OPTICS_EW": 0.0, "NETWORK_EW": 0.0}   # T4's sources; stocks carry no fee

# ---------------------------------------------------------------------------------------------------------------
# JUDGMENT: scenario drifts (12-month arithmetic excess return over T-bills, decimal) and probabilities.
# S1 boom extends: 2027 capex lands at +50% or more, 2028 is revised up, multiples hold.
# S2 delivered but de-rated: 2027 grows as guided, the 2028 slowdown is priced during 2027, multiples compress.
# S3 bust: an order-cycle (double-ordering) or financing break; capex growth is cut, multiples halve.
# The thesis leg (optics, networking) gets the largest S1 drifts with the debt-funded clouds (+65-75%): if the boom
# extends, their earnings could roughly double in a year at a steady multiple (T2 guides). Most optics names sit
# 35-84% below their 52-week highs at the 12-17 close [HI], while ANET made a 52-week high that day (REDTEAM).
# S3 copies the 2000 analog, where optics names already 62% down fell a further 95-97% (REDTEAM, T4).
# ---------------------------------------------------------------------------------------------------------------
SCEN_P = (0.35, 0.40, 0.25)
PROFILES = {        # (S1, S2, S3, spread inside a scenario)
    "index_qqq": (0.20, 0.03, -0.20, 0.04),
    "semis_smh": (0.42, 0.00, -0.42, 0.06),
    "networking": (0.65, -0.05, -0.55, 0.08),
    "optics": (0.75, -0.10, -0.65, 0.10),
    "platform": (0.22, 0.03, -0.22, 0.05),
    "compute": (0.45, 0.00, -0.45, 0.06),
    "foundry_equip": (0.35, 0.02, -0.35, 0.06),
    "memory": (0.45, -0.05, -0.55, 0.08),      # peak margins (MU GAAP GM 86.8%): mean set to zero, not negative
    "systems": (0.40, -0.05, -0.45, 0.08),
    "debt_funded_cloud": (0.75, -0.15, -0.75, 0.10),   # the financing leg's most exposed names
    "power": (0.45, 0.00, -0.50, 0.08),
    "software": (0.30, 0.00, -0.35, 0.06),
}
AGG_PROFILE = {"QQQ": "index_qqq", "SMH": "semis_smh", "NETWORK_EW": "networking", "OPTICS_EW": "optics"}
TAU_IDIO = 0.10     # extra drift uncertainty of a single name (no stock-picking skill is claimed inside a segment)
# Thesis profile of each underlying that has a long 2x fund (inside the repo's AI universe)
NAME_PROFILE = {
    # networking/interconnect (thesis networking leg); LITE trades as a Marvell proxy while the all-stock deal
    # (4.5 MRVL per LITE) is pending, so it takes Marvell's profile, not the optics one
    "ANET": "networking", "CRDO": "networking", "MRVL": "networking", "ALAB": "networking", "CLS": "networking",
    "APH": "networking", "LITE": "networking",
    "COHR": "optics", "AAOI": "optics", "CIEN": "optics",
    "CSCO": "platform",
    "NVDA": "compute", "AMD": "compute", "AVGO": "compute", "ARM": "compute", "QCOM": "compute", "INTC": "compute",
    "MPWR": "compute", "SITM": "compute", "NVTS": "compute", "RMBS": "compute",
    "TSM": "foundry_equip", "AMKR": "foundry_equip", "ASML": "foundry_equip", "AMAT": "foundry_equip",
    "LRCX": "foundry_equip",
    "MU": "memory", "SNDK": "memory", "WDC": "memory", "STX": "memory",
    "SMCI": "systems", "DELL": "systems", "NTAP": "systems",
    "CRWV": "debt_funded_cloud", "NBIS": "debt_funded_cloud", "APLD": "debt_funded_cloud", "ORCL": "debt_funded_cloud",
    "MSFT": "platform", "GOOGL": "platform", "AMZN": "platform", "META": "platform", "AAPL": "platform",
    "IBM": "platform", "TSLA": "platform", "BABA": "platform",
    "VRT": "power", "GEV": "power", "CEG": "power", "VST": "power", "BE": "power", "OKLO": "power", "SMR": "power",
    "PLTR": "software", "SNOW": "software", "NOW": "software", "CRM": "software", "ADBE": "software",
    "APP": "software", "DOCN": "software", "CRWD": "software", "PANW": "software", "PATH": "software",
    "SOUN": "software", "TEM": "software", "UPST": "software",
}
THESIS_NAMES = ["LITE", "COHR", "AAOI", "CIEN", "ANET", "CSCO", "CRDO", "MRVL", "ALAB", "CLS", "APH",
                "NVDA", "AVGO", "TSM", "MU", "AMD", "MSFT", "GOOGL", "AMZN", "META", "ORCL", "CRWV", "NBIS"]
EXTRA = ["QQQ", "SMH", "SOXX", "LYTE", "FN", "GLW", "MAGS", "XLK"]   # XLK: 1x proxy of the TECL/ROM index
MAG7 = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"]


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
def _universe_module():
    if "fearsignal_universe_ro" in sys.modules:
        return sys.modules["fearsignal_universe_ro"]
    spec = importlib.util.spec_from_file_location("fearsignal_universe_ro", UNIVERSE_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_universe_segments() -> dict:
    return {t: seg for seg, names in _universe_module()._SEGMENTS.items() for t in names}


def trade_start(sym: str) -> pd.Timestamp | None:
    ts = _universe_module()._TRADE_START.get(sym)        # de-SPAC / spin-off starts from the repo's universe
    return pd.Timestamp(ts) if ts else None


def letf() -> pd.DataFrame:
    d = pd.read_csv(LETF)
    d["inception_date"] = d["inception_date"].fillna("not found")
    return d


def underlyings_with_2x() -> list[str]:
    seg = load_universe_segments()
    d = letf()
    c = d[(d.group == "c_single") & (d.leverage > 1) & (d.status == "trading")]
    return sorted(u for u in c.underlying_key.astype(str).unique() if u in seg)


def download(only: list[str] | None = None) -> None:
    TM._guard_eastern_window()
    RAW.mkdir(parents=True, exist_ok=True)
    syms = sorted(set(underlyings_with_2x()) | set(EXTRA) | set(sum(BASKETS.values(), [])))
    if only:                     # fetch only these symbols; the other files stay as downloaded
        syms = sorted(set(only))
    got = {}
    for i in range(0, len(syms), 25):
        got.update(TM._yahoo_batch(syms[i:i + 25], START, END_EXCL))
    for s, df in got.items():
        df = df.dropna(subset=["close"])
        if len(df):
            df.to_parquet(RAW / f"{TM.safe(s)}.parquet", index=False)
            print(f"{s:6s} {len(df):5d} rows {df.date.min().date()}..{df.date.max().date()}")
    miss = sorted(set(syms) - {s for s, df in got.items() if len(df.dropna(subset=['close']))})
    print("missing:", miss)


def bars(sym: str) -> pd.DataFrame | None:
    p = RAW / f"{TM.safe(sym)}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    ts = trade_start(sym)
    return df[df.index >= ts] if ts is not None else df


def logret(sym: str) -> pd.Series | None:
    df = bars(sym)
    if df is None:
        return None
    px = df["adj_close"].where(df["adj_close"] > 0)
    return np.log(px).diff().dropna()


def basket_logret(members: list[str]) -> pd.Series:
    rets = {}
    for t in members:
        df = bars(t)
        rets[t] = df["adj_close"].pct_change()
    r = pd.DataFrame(rets).dropna(how="any")          # equal weight, daily rebalanced, all members present
    return np.log1p(r.mean(axis=1))


# ---------------------------------------------------------------------------------------------------------------
# volatility regimes
# ---------------------------------------------------------------------------------------------------------------
def sigma_row(name: str, lr: pd.Series) -> dict:
    lr = lr.dropna()
    live = lr[lr.index > HO_END]
    roll = (lr.rolling(63).std(ddof=1) * math.sqrt(TD)).dropna()
    return {"name": name, "first": lr.index.min().date(), "last": lr.index.max().date(), "n": len(lr),
            "sig_live": float(live.std(ddof=1) * math.sqrt(TD)) if len(live) > 5 else np.nan, "n_live": len(live),
            "sig_63": float(lr.iloc[-63:].std(ddof=1) * math.sqrt(TD)),
            "sig_252": float(lr.iloc[-252:].std(ddof=1) * math.sqrt(TD)) if len(lr) >= 252 else np.nan,
            "sig_calm_p25": float(roll.quantile(0.25)) if len(roll) >= 120 else np.nan,
            "sig_p50": float(roll.quantile(0.50)) if len(roll) >= 120 else np.nan,
            "sig_p75": float(roll.quantile(0.75)) if len(roll) >= 120 else np.nan,
            "n_roll": len(roll)}


def sigma_table(names: list[str]) -> pd.DataFrame:
    rows = []
    for agg, mem in BASKETS.items():
        lr = logret(mem[0]) if len(mem) == 1 else basket_logret(mem)
        rows.append(sigma_row(agg, lr))
    for n in names:
        lr = logret(n)
        if lr is None or len(lr) < 70:
            rows.append({"name": n, "n": 0 if lr is None else len(lr)})
            continue
        rows.append(sigma_row(n, lr))
    for n in ["SOXX", "LYTE", "FN", "GLW", "XLK"]:
        lr = logret(n)
        if lr is not None and len(lr) > 20:
            rows.append(sigma_row(n, lr))
    rows.append(sigma_row("MAG7_EW", basket_logret(MAG7)))
    return pd.DataFrame(rows).set_index("name")


def pre2019_calm() -> pd.DataFrame:
    rows = []
    for sym in ["QQQ", "SMH", "^NDX", "^SOX"]:
        df = TM.load_bars(ANALOG_DIR, sym)
        if df is None:
            continue
        lr = np.log(df["adj_close"]).diff().dropna()
        roll = (lr.rolling(63).std(ddof=1) * math.sqrt(TD)).dropna()
        rows.append({"sym": sym, "first": lr.index.min().date(), "last": lr.index.max().date(),
                     "p25": roll.quantile(0.25), "p50": roll.quantile(0.5), "p75": roll.quantile(0.75)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# priors and Kelly
# ---------------------------------------------------------------------------------------------------------------
def prior_stats(profile: str, single: bool, rng: np.random.Generator, n: int = 400_000) -> dict:
    s1, s2, s3, w = PROFILES[profile]
    mus = np.array([s1, s2, s3])
    p = np.array(SCEN_P)
    sd_in = math.sqrt(w ** 2 + (TAU_IDIO ** 2 if single else 0.0))
    k = rng.choice(3, size=n, p=p)
    draw = mus[k] + sd_in * rng.standard_normal(n)
    mean = float(p @ mus)
    var = float(p @ (mus - mean) ** 2 + sd_in ** 2)
    return {"profile": profile, "S1": s1, "S2": s2, "S3": s3, "sd_in": sd_in, "m": mean, "tau": math.sqrt(var),
            "p10": float(np.quantile(draw, 0.10)), "p50": float(np.quantile(draw, 0.50)),
            "p90": float(np.quantile(draw, 0.90)), "_draw": draw}


def kelly_block(m: float, tau: float, sig: float, er_1: float, s: float = S) -> dict:
    if not np.isfinite(sig):
        return {"L_nohc": np.nan, "L_full": np.nan, "L_half": np.nan, "L_feas": np.nan, "hurdle2": np.nan,
                "m_for_L1": np.nan, "m_for_L2": np.nan}
    v = sig ** 2 + tau ** 2
    L_nohc = TM.kelly_L(m + R, sig, R, s)                      # task formula, no haircut
    L_full = max(0.0, (m - s) / v)                              # haircut
    L_feas, _ = TM.kelly_opt(m + R, math.sqrt(v), R, s, ER_LEV, er_1, cap=3.0)
    hurdle2 = TM.hurdle_mu(2.0, sig, R, s, ER_LEV, er_1) - R    # drift above r for a 2x to out-grow 1x
    return {"L_nohc": max(0.0, L_nohc), "L_full": L_full, "L_half": L_full / 2, "L_feas": L_feas,
            "hurdle2": hurdle2, "m_for_L1": s + v, "m_for_L2": s + 2 * v}


def predictive_interval(draw: np.ndarray, sig: float, rng: np.random.Generator) -> tuple[float, float, float]:
    """80% interval and median of the realized 12-month EXCESS return of the 1x underlying: lognormal diffusion at
    sigma around the drawn drift (a model, not data)."""
    z = rng.standard_normal(len(draw))
    gross = np.exp(R + draw - sig ** 2 / 2 + sig * z)     # GBM: E[gross] = exp(r + drift)
    ex = gross - math.exp(R)
    return float(np.quantile(ex, 0.10)), float(np.quantile(ex, 0.50)), float(np.quantile(ex, 0.90))


def verdict(Lh_calm: float, Lf_calm: float, Lh_vol: float, Lf_vol: float) -> str:
    def one(lh, lf):
        if not np.isfinite(lf):
            return "n/a"
        if lh > 1:
            return ">1x"
        if lf > 1:
            return "<=1x (only full Kelly >1)"
        if lf >= 0.25:
            return "<1x"
        return "~0"
    return f"calm {one(Lh_calm, Lf_calm)}; volatile {one(Lh_vol, Lf_vol)}"


def kelly_table(sig: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    rows, draws = [], {}
    items = [(a, AGG_PROFILE[a], False, ER_1X[a]) for a in BASKETS] + \
            [(n, NAME_PROFILE[n], True, 0.0) for n in names if n in NAME_PROFILE]
    for name, prof, single, er1 in items:
        ps = prior_stats(prof, single, rng)
        draws[name] = ps.pop("_draw")
        sr = sig.loc[name] if name in sig.index else None
        row = {"name": name, **ps}
        for reg, col in [("calm", "sig_calm_p25"), ("vol", "sig_63"), ("live", "sig_live")]:
            sg = float(sr[col]) if sr is not None and col in sr and pd.notna(sr[col]) else np.nan
            row[f"sig_{reg}"] = sg
            kb = kelly_block(ps["m"], ps["tau"], sg, er1)
            row.update({f"{k}_{reg}": v for k, v in kb.items()})
            # boom-certain Kelly (S1 only, spread inside S1)
            row[f"L_S1_{reg}"] = max(0.0, (ps["S1"] - S) / (sg ** 2 + ps["sd_in"] ** 2)) if np.isfinite(sg) else np.nan
        row["L_full_vol_s1pct"] = max(0.0, (ps["m"] - S_HI) / (row["sig_vol"] ** 2 + ps["tau"] ** 2)) \
            if np.isfinite(row["sig_vol"]) else np.nan
        row["verdict"] = verdict(row["L_half_calm"], row["L_full_calm"], row["L_half_vol"], row["L_full_vol"])
        if name in BASKETS:
            row["pred_p10_vol"], row["pred_p50_vol"], row["pred_p90_vol"] = predictive_interval(
                draws[name], row["sig_vol"], rng)
            row["pred_p10_calm"], row["pred_p50_calm"], row["pred_p90_calm"] = predictive_interval(
                draws[name], row["sig_calm"], rng)
            # P(1x underlying ends the 12 months above its start), from the same model
            z = rng.standard_normal(len(draws[name]))
            g = R + draws[name] - row["sig_vol"] ** 2 / 2 + row["sig_vol"] * z
            row["p_up_vol"] = float((g > 0).mean())
            z = rng.standard_normal(len(draws[name]))
            g = R + draws[name] - row["sig_calm"] ** 2 / 2 + row["sig_calm"] * z
            row["p_up_calm"] = float((g > 0).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("name"), draws


# ---------------------------------------------------------------------------------------------------------------
# vehicles
# ---------------------------------------------------------------------------------------------------------------
INDEX_PROXY = {"NDX": "QQQ", "NASDAQ 100 Index": "QQQ", "Dow Jones U.S. Semiconductors Index": "SOXX",
               "NYSE Semiconductor Index": "SOXX", "VettaFi Semiconductor Fund-Tracking Index": "SMH",
               "Indxx Magnificent 7 Index": "MAG7_EW", "Magnificent Seven basket (MAGS as proxy)": "MAG7_EW",
               "TECH": "XLK"}
SECTOR_TICKERS = ["QLD", "TQQQ", "QQUP", "QQXL", "EQQQ", "MQQQ", "QQQP", "USD", "SOXL", "SMHU", "TSXU", "ROM", "TECL",
                  "AIBU", "UBOT", "AIQU", "FNGO", "FNGU", "FNGG", "BULZ", "MAGX", "QQQU", "MEMT"]
INVERSE_TICKERS = ["SQQQ", "QID", "SOXS", "SSG", "SMHD", "TSXD", "AIBD", "AIQD", "QQDN"]


def drag(L: float, sig: float, er: float, s: float = S) -> tuple[float, float, float, float]:
    """Annual drag of a daily-reset L fund relative to L times the underlying's log growth (from g_L):
    (L-1)(r+s) financing, (L^2-L) sigma^2/2 volatility, ER fee. Formula only; no fund price is used.
    L is SIGNED: an inverse fund (L < 0) has the larger volatility term (L^2 - L) sigma^2 / 2 (6 sigma^2 at -3x);
    its interest and borrow terms are not modelled (financing returned as NaN; total = volatility + fee)."""
    vol = (L * L - L) * sig ** 2 / 2
    if L < 0:
        return np.nan, vol, er, vol + er
    fin = (L - 1) * (R + s)
    return fin, vol, er, fin + vol + er


def flag(aum: float, adv: float) -> str:
    f = []
    if not np.isfinite(aum):
        f.append("assets not found")
    elif aum < 10e6:
        f.append("TOO SMALL (<$10M: closure risk)")
    elif aum < 25e6:
        f.append("small ($10-25M)")
    if not np.isfinite(adv):
        f.append("volume not found")
    elif adv < 1e6:
        f.append("ILLIQUID (<$1M/day: $35k > 3.5% of a day)")
    elif adv < 3e6:
        f.append("thin ($1-3M/day)")
    return "; ".join(f) if f else "ok"


def vehicle_table(sig: pd.DataFrame) -> pd.DataFrame:
    d = letf()
    seg = load_universe_segments()
    live = d[d.status == "trading"].copy()
    rows = []
    for _, f in live.iterrows():
        key = str(f.underlying_key)
        is_single = f.group == "c_single" and key in seg
        is_sector = f.ticker in SECTOR_TICKERS or f.ticker in INVERSE_TICKERS
        if not (is_single or is_sector):
            continue
        if f.ticker in SECTOR_TICKERS or f.ticker in INVERSE_TICKERS:
            proxy = INDEX_PROXY.get(key, INDEX_PROXY.get(str(f.underlying), None))
        else:
            proxy = key
        sg = float(sig.loc[proxy, "sig_63"]) if proxy in sig.index else np.nan
        sgl = float(sig.loc[proxy, "sig_live"]) if proxy in sig.index else np.nan
        L = float(f.leverage)
        er = float(f.expense_ratio) if pd.notna(f.expense_ratio) else ER_LEV
        fin, vol, fee, tot = drag(L, sg, er) if np.isfinite(sg) else (np.nan,) * 4
        rows.append({"ticker": f.ticker, "issuer": f.issuer, "group": f.group, "underlying": key if is_single else
                     f.underlying, "proxy": proxy, "L": L, "aum_musd": f.current_aum_usd / 1e6,
                     "adv60_musd": f.adv_usd_60d / 1e6, "er": er if pd.notna(f.expense_ratio) else np.nan,
                     "inception": f.inception_date, "sig_63": sg, "sig_live": sgl,
                     "drag_fin": fin, "drag_vol": vol, "drag_total": tot,
                     "drag_total_live": drag(L, sgl, er)[3] if np.isfinite(sgl) else np.nan,
                     "flag": flag(f.current_aum_usd, f.adv_usd_60d), "source": f.source_url,
                     "read": f.source_read_date})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
def pct(x, nd=0):
    return "" if x is None or not np.isfinite(x) else f"{100 * x:+.{nd}f}%"


def compute() -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 400)
    names = underlyings_with_2x()
    print(f"underlyings in the AI universe with a trading long 2x fund: {len(names)}")
    print(" ".join(names))
    sig = sigma_table(names)
    print("\n== sigma (annualized, daily log returns of adjusted closes) ==")
    print("sig_live [LIVE] after the 2026-11-27 close; sig_63, sig_252, percentiles of rolling 63 since 2021 [HI]")
    print(sig[["first", "last", "n", "n_live", "sig_live", "sig_63", "sig_252", "sig_calm_p25", "sig_p50",
               "sig_p75"]].round(3).to_string())
    print("\n== pre-2019 rolling-63 sigma percentiles [PRE] ==")
    print(pre2019_calm().round(3).to_string())

    kt, draws = kelly_table(sig, names)
    print("\n== priors: 12-month drift (expected excess return over T-bills), judgment mixture ==")
    print(f"scenario probabilities S1/S2/S3 = {SCEN_P}; r = {R}; s = {S}; single names add tau_idio = {TAU_IDIO}")
    print(kt[["profile", "S1", "S2", "S3", "m", "tau", "p10", "p50", "p90"]].round(3).to_string())

    print("\n== Kelly (haircut L = (m - s)/(sigma^2 + tau^2); half = L/2; nohc = (m - s)/sigma^2; feas = "
          "thesis_math.kelly_opt at sigma_eff, cap 3) ==")
    cols = ["sig_calm", "L_nohc_calm", "L_full_calm", "L_half_calm", "L_feas_calm", "L_S1_calm",
            "sig_vol", "L_nohc_vol", "L_full_vol", "L_half_vol", "L_feas_vol", "L_S1_vol",
            "sig_live", "L_full_live", "L_full_vol_s1pct", "verdict"]
    print(kt[cols].round(3).to_string())
    print("\n== drift needed (excess over r) for haircut full Kelly to reach 1x and 2x, and the 2x-beats-1x hurdle ==")
    print(kt[["p90", "m_for_L1_calm", "m_for_L2_calm", "hurdle2_calm", "m_for_L1_vol", "m_for_L2_vol",
              "hurdle2_vol"]].round(3).to_string())
    agg = kt.loc[list(BASKETS)]
    print("\n== aggregates: predictive 80% interval of the realized 12-month excess return (model) and P(up) ==")
    print(agg[["pred_p10_calm", "pred_p50_calm", "pred_p90_calm", "p_up_calm", "pred_p10_vol", "pred_p50_vol",
               "pred_p90_vol", "p_up_vol"]].round(3).to_string())

    # scenario sensitivity for the aggregates: more bullish and more bearish scenario weights
    print("\n== sensitivity of haircut full Kelly (volatile / calm) to the scenario weights ==")
    for p in [(0.50, 0.35, 0.15), (0.35, 0.40, 0.25), (0.20, 0.45, 0.35)]:
        out = []
        for a in BASKETS:
            s1, s2, s3, w = PROFILES[AGG_PROFILE[a]]
            mus = np.array([s1, s2, s3])
            pp = np.array(p)
            m = float(pp @ mus)
            tau = math.sqrt(float(pp @ (mus - m) ** 2) + w ** 2)
            Lv = max(0.0, (m - S) / (kt.loc[a, "sig_vol"] ** 2 + tau ** 2))
            Lc = max(0.0, (m - S) / (kt.loc[a, "sig_calm"] ** 2 + tau ** 2))
            out.append(f"{a} m={m:+.3f} L_vol={Lv:.2f} L_calm={Lc:.2f}")
        print(p, " | ".join(out))

    print("\n== compact: thesis names (drift prior in %, sigma in %, haircut Kelly) ==")
    cmp_ = kt.loc[[n for n in THESIS_NAMES if n in kt.index]]
    out = pd.DataFrame({
        "profile": cmp_["profile"], "p50%": 100 * cmp_["p50"], "p10%": 100 * cmp_["p10"], "p90%": 100 * cmp_["p90"],
        "mean%": 100 * cmp_["m"], "tau%": 100 * cmp_["tau"], "sig_calm%": 100 * cmp_["sig_calm"],
        "sig_vol%": 100 * cmp_["sig_vol"], "sig_live%": 100 * cmp_["sig_live"],
        "Lfull_calm": cmp_["L_full_calm"], "Lhalf_calm": cmp_["L_half_calm"], "Lfull_vol": cmp_["L_full_vol"],
        "Lhalf_vol": cmp_["L_half_vol"], "LS1_calm": cmp_["L_S1_calm"], "LS1_vol": cmp_["L_S1_vol"],
        "m_for_L1_calm%": 100 * cmp_["m_for_L1_calm"], "m_for_L1_vol%": 100 * cmp_["m_for_L1_vol"]})
    print(out.round(2).to_string())
    singles = kt.drop(index=list(BASKETS))
    print("\nall", len(singles), "single names: max haircut full Kelly calm =",
          round(float(singles["L_full_calm"].max()), 3), "(", singles["L_full_calm"].idxmax(), ") volatile =",
          round(float(singles["L_full_vol"].max()), 3), "(", singles["L_full_vol"].idxmax(), ")")
    print("names with haircut full Kelly >= 0.25 in calm:", ", ".join(singles.index[singles["L_full_calm"] >= 0.25]))
    print("names with boom-certain (S1) Kelly > 1 at volatile sigma:",
          ", ".join(f"{n} {v:.2f}" for n, v in singles["L_S1_vol"].items() if v > 1))
    print("median single-name sigma: calm", round(float(singles["sig_calm"].median()), 3), "volatile",
          round(float(singles["sig_vol"].median()), 3), "live", round(float(singles["sig_live"].median()), 3))

    vt = vehicle_table(sig)
    print("\n== vehicles: long and inverse funds on the thesis underlyings (static facts from letf_universe.csv; "
          "drag at the underlying's 63-session sigma [HI] and live sigma [LIVE]) ==")
    vt = vt.sort_values(["group", "underlying", "aum_musd"], ascending=[True, True, False])
    vt["und"] = vt["underlying"].astype(str).str.slice(0, 22)
    vt["iss"] = vt["issuer"].astype(str).str.slice(0, 12)
    print(vt[["ticker", "iss", "und", "proxy", "L", "aum_musd", "adv60_musd", "er", "inception",
              "sig_63", "drag_fin", "drag_vol", "drag_total", "drag_total_live", "flag"]].round(3).to_string())
    print("\n== compact vehicles (ER and drags in % a year; ADV = 60-session average daily dollar volume [HI]) ==")
    cv = vt.assign(**{"aum$M": vt.aum_musd.round(1), "adv$M": vt.adv60_musd.round(2), "er%": (100 * vt.er).round(2),
                      "drag%": (100 * vt.drag_total).round(1), "drag_live%": (100 * vt.drag_total_live).round(1),
                      "sig63%": (100 * vt.sig_63).round(1)})
    print(cv[["ticker", "iss", "und", "L", "aum$M", "adv$M", "er%", "inception", "sig63%", "drag%", "drag_live%",
              "flag"]].to_string(index=False))
    n_long = vt[vt.L > 0]
    print("\nlong single-stock 2x funds on AI-universe names:", int(((n_long.group == "c_single")).sum()),
          "| flagged TOO SMALL or ILLIQUID:",
          int(((n_long.group == "c_single") & n_long.flag.str.contains("TOO SMALL|ILLIQUID")).sum()))
    d = letf()
    print("closed or closing funds in letf_universe.csv:", int(d.status.isin(["closed", "closing"]).sum()),
          "| closed tickers:", " ".join(sorted(d[d.status.isin(["closed", "closing"])].ticker.astype(str))))
    # latest closes used by the predictions file
    for sym in ["SMH", "QQQ", "COHR", "LITE", "FN", "AAOI", "CIEN"]:
        b = bars(sym)
        print(f"close {sym} {b.index.max().date()} {b['close'].iloc[-1]:.2f} adj {b['adj_close'].iloc[-1]:.2f}")


def analog_paths() -> pd.DataFrame:
    """[PRE] Two pre-2019 paths of a 30-35% index drawdown, for THESIS.md section 4 (index levels, no fund):
    1998, the mid-cycle correction after which the boom resumed; 2000-02, the bust. Price descriptives only."""
    rows = []
    for sym in ["^NDX", "^SOX"]:
        df = TM.load_bars(ANALOG_DIR, sym)
        if df is None:
            continue
        c = df["adj_close"].dropna()
        c = c[c.index < pd.Timestamp("2019-01-01")]
        tr98 = c["1998-08-01":"1998-10-31"].idxmin()
        pk98 = c[tr98 - pd.Timedelta(days=365):tr98].idxmax()
        top = c["1999-01-01":"2000-12-31"].idxmax()
        bot = c[top:"2003-12-31"].idxmin()
        hit = c[top:][c[top:] <= 0.65 * c[top]].index[0]
        seg = c[hit:bot]
        rows.append({"index": sym,
                     "1998_peak": pk98.date(), "1998_trough": tr98.date(), "1998_drawdown": c[tr98] / c[pk98] - 1,
                     "rise_1998_trough_to_2000_top": c[top] / c[tr98] - 1, "2000_top": top.date(),
                     "first_close_-35%": hit.date(), "months_top_to_-35%": (hit - top).days / 30.44,
                     "further_fall_after_-35%": c[bot] / c[hit] - 1, "bust_trough": bot.date(),
                     "total_top_to_trough": c[bot] / c[top] - 1, "best_rally_after_-35%": float((seg / seg.cummin()).max() - 1)})
    return pd.DataFrame(rows)


def _f(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def _p(x, nd=0):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{nd}f}"


def _ps(x, nd=0):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.{nd}f}"


def justified(lh: float, lf: float) -> str:
    """Leverage a regime justifies, read off haircut half Kelly (lh) with full Kelly (lf) as the upper bound."""
    if not np.isfinite(lf):
        return "n/a"
    if lh >= 2:
        return "2x"
    if lh >= 1:
        return "1x-2x"
    if lf >= 1:
        return "<=1x"
    if lf >= 0.25:
        return f"<1x ({lf:.2f})"
    return "~0"


def markdown() -> None:
    """Print the THESIS.md section 6-7 tables as markdown, from the same functions and seed as `compute`."""
    names = underlyings_with_2x()
    sig = sigma_table(names)
    kt, _ = kelly_table(sig, names)
    lab = {"QQQ": "QQQ", "SMH": "SMH", "OPTICS_EW": "Optics basket (EW COHR, LITE, FN, AAOI, CIEN)",
           "NETWORK_EW": "Networking basket (EW ANET, CRDO, MRVL, ALAB, CLS)"}
    print("### TABLE 6.1 aggregates")
    print("| Asset | Drift prior: median [P10, P90], mean, tau (%) | sigma calm / volatile / live (%) "
          "| Haircut Kelly full (half): calm | volatile | live | No haircut: calm / volatile "
          "| Boom-only (S1) Kelly: calm / volatile | Drift needed for full Kelly 1x: calm / volatile (%) "
          "| 2x-beats-1x drift hurdle: calm / volatile (%) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a in BASKETS:
        r = kt.loc[a]
        print(f"| {lab[a]} | {_ps(r.p50, 1)} [{_ps(r.p10, 0)}, {_ps(r.p90, 0)}], {_ps(r.m, 1)}, {_p(r.tau, 1)} "
              f"| {_p(r.sig_calm, 1)} / {_p(r.sig_vol, 1)} / {_p(r.sig_live, 1)} "
              f"| {_f(r.L_full_calm)} ({_f(r.L_half_calm)}) | {_f(r.L_full_vol)} ({_f(r.L_half_vol)}) "
              f"| {_f(r.L_full_live)} | {_f(r.L_nohc_calm)} / {_f(r.L_nohc_vol)} "
              f"| {_f(r.L_S1_calm, 1)} / {_f(r.L_S1_vol, 2)} | {_p(r.m_for_L1_calm, 1)} / {_p(r.m_for_L1_vol, 1)} "
              f"| {_p(r.hurdle2_calm, 1)} / {_p(r.hurdle2_vol, 1)} |")
    print("\n### TABLE 6.1b predictive range of the realized 12-month excess return (1x underlying, model)")
    print("| Asset | Calm: P10 / median / P90 (%) | P(up), calm | Volatile: P10 / median / P90 (%) | P(up), volatile |")
    print("|---|---|---|---|---|")
    for a in BASKETS:
        r = kt.loc[a]
        print(f"| {lab[a]} | {_ps(r.pred_p10_calm)} / {_ps(r.pred_p50_calm)} / {_ps(r.pred_p90_calm)} "
              f"| {_f(r.p_up_calm)} | {_ps(r.pred_p10_vol)} / {_ps(r.pred_p50_vol)} / {_ps(r.pred_p90_vol)} "
              f"| {_f(r.p_up_vol)} |")

    singles = kt.drop(index=list(BASKETS))
    print("\n### TABLE 6.2 drift priors by profile (single names; tau includes tau_idio)")
    print("| Profile | S1 / S2 / S3 drift (%) | Median [P10, P90] (%) | Mean (%) | tau (%) | Names |")
    print("|---|---|---|---|---|---|")
    for prof in PROFILES:
        sub = singles[singles.profile == prof]
        if sub.empty:
            continue
        s1, s2, s3, _w = PROFILES[prof]
        print(f"| {prof} | {_ps(s1)} / {_ps(s2)} / {_ps(s3)} | {_ps(sub.p50.median())} "
              f"[{_ps(sub.p10.median())}, {_ps(sub.p90.median())}] | {_ps(sub.m.iloc[0], 1)} | {_p(sub.tau.iloc[0])} "
              f"| {', '.join(sub.index)} |")
    print("\n### TABLE 6.3 every single name with a long 2x fund (65)")
    print("| Name | Profile | Drift prior: median [P10, P90] (%) | sigma calm / volatile / live (%) "
          "| Haircut Kelly full (half): calm | volatile "
          "| Boom-only (S1) Kelly, volatile | Drift needed for full Kelly 1x: calm / volatile (%) "
          "| Justifies: calm | volatile |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted(singles.index, key=lambda x: (list(PROFILES).index(singles.loc[x, "profile"]), x)):
        r = singles.loc[n]
        print(f"| {n} | {r.profile} | {_ps(r.p50)} [{_ps(r.p10)}, {_ps(r.p90)}] "
              f"| {_p(r.sig_calm)} / {_p(r.sig_vol)} / {_p(r.sig_live)} "
              f"| {_f(r.L_full_calm)} ({_f(r.L_half_calm)}) | {_f(r.L_full_vol)} ({_f(r.L_half_vol)}) "
              f"| {_f(r.L_S1_vol)} | {_p(r.m_for_L1_calm)} / {_p(r.m_for_L1_vol)} "
              f"| {justified(r.L_half_calm, r.L_full_calm)} | {justified(r.L_half_vol, r.L_full_vol)} |")
    allk = kt
    print("\ncounts over", len(allk), "rows (4 aggregates + singles):",
          "full >= 1 calm:", int((allk.L_full_calm >= 1).sum()), "| full >= 1 volatile:",
          int((allk.L_full_vol >= 1).sum()), "| half >= 1 any:",
          int(((allk.L_half_calm >= 1) | (allk.L_half_vol >= 1)).sum()),
          "| full >= 0.25 calm:", int((allk.L_full_calm >= 0.25).sum()),
          "| full >= 0.25 volatile:", int((allk.L_full_vol >= 0.25).sum()))

    vt = vehicle_table(sig)
    keep_single = set(THESIS_NAMES)
    vt = vt[(vt.group != "c_single") | vt.underlying.isin(keep_single)].copy()
    vt["kind"] = np.where(vt.group == "c_single", "single", "index")
    vt = vt.sort_values(["kind", "underlying", "L", "aum_musd"], ascending=[True, True, False, False])
    und_name = {"NASDAQ 100 Index": "Nasdaq-100", "NASDAQ-100 Equally Weighted Index": "Nasdaq-100 Equal Weight",
                "Nasdaq-100 Mega Index": "Nasdaq-100 Mega", "Nasdaq-100 Top 30 Index": "Nasdaq-100 Top 30",
                "Dow Jones U.S. Semiconductors Index": "Dow Jones US Semiconductors",
                "NYSE Semiconductor Index": "NYSE Semiconductor",
                "NYSE Semiconductor Top 5 Equal Weight Index": "NYSE Semiconductor Top 5 EW",
                "VettaFi Semiconductor Fund-Tracking Index": "VettaFi Semiconductor (SMH)",
                "Indxx Magnificent 7 Index": "Indxx Magnificent 7",
                "Magnificent Seven basket (MAGS as proxy)": "Magnificent Seven basket",
                "NYSE FANG+ Index": "NYSE FANG+", "Solactive FANG Innovation Index": "Solactive FANG Innovation",
                "S&P Technology Select Sector": "S&P Technology Select Sector",
                "Technology Select Sector Index": "Technology Select Sector",
                "Solactive US AI & Big Data Index": "Solactive US AI & Big Data",
                "BITA AI Leaders Select Index": "BITA AI Leaders Select",
                "Indxx Global Robotics & Artificial Intelligence Thematic Index": "Indxx Global Robotics & AI"}

    def und_label(u: str) -> str:
        if u.startswith("Invesco QQQ Trust"):
            return "QQQ, " + ("monthly" if "month" in u else "quarterly") + " reset (not daily)"
        if u.startswith("actively managed"):
            return "active: three US memory makers"
        return und_name.get(u, u)

    def short_flag(f: str) -> str:
        out = []
        for part in str(f).split("; "):
            out.append(part.split(" (")[0])
        return ", ".join(out)

    for title, kind in [("TABLE 7.1 index and sector funds", "index"),
                        ("TABLE 7.2 single-stock funds on the thesis names (long and inverse)", "single")]:
        sub = vt[vt.kind == kind]
        if kind == "index":       # Nasdaq-100 family, semis, tech, AI thematic, memory
            order = ["TQQQ", "QLD", "QID", "SQQQ", "QQQU", "MAGX", "MQQQ", "QQQP", "EQQQ", "QQUP", "QQDN", "QQXL",
                     "USD", "SSG", "SOXL", "SOXS", "SMHU", "SMHD", "TSXU", "TSXD", "TECL", "ROM", "FNGU", "FNGO",
                     "FNGG", "BULZ", "AIBU", "AIBD", "AIQU", "AIQD", "UBOT", "MEMT"]
            sub = sub.assign(_o=sub.ticker.map(lambda t: order.index(t) if t in order else 99)).sort_values("_o")
        print(f"\n### {title}")
        print("| Fund | Underlying | L | Issuer | Assets ($M) | ADV 60d ($M) [HI] | ER (%) | Launch "
              "| Drag at 63-session / live sigma (%/yr) | Flag |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            dr = "n/a" if not np.isfinite(r.drag_total) else f"{_p(r.drag_total)} / {_p(r.drag_total_live)}"
            print(f"| {r.ticker} | {und_label(str(r.underlying))} | {r.L:+.0f} | {r.issuer} | {r.aum_musd:,.1f} "
                  f"| {r.adv60_musd:,.2f} | {_f(100 * r.er) if np.isfinite(r.er) else 'n/a'} | {r.inception} "
                  f"| {dr} | {short_flag(r.flag)} |")
    print("\nsigma proxies used for index funds:", ", ".join(sorted(f"{k} -> {v}" for k, v in INDEX_PROXY.items())))

    print("\n### TABLE 4 analog index paths [PRE] (adjusted closes; Nasdaq-100 and PHLX Semiconductor indexes)")
    ap_ = analog_paths()
    print("| Index | 1998: peak -> trough (drawdown) | Rise from the 1998 trough to the 2000 top | 2000 top "
          "| First close 35% below the top (months after) | Further fall to the trough | Trough "
          "| Top to trough | Best rally on the way down |")
    print("|---|---|---|---|---|---|---|---|---|")
    for _, r in ap_.iterrows():
        print(f"| {r['index']} | {r['1998_peak']} -> {r['1998_trough']} ({_ps(r['1998_drawdown'], 1)}) "
              f"| {_ps(r['rise_1998_trough_to_2000_top'])} | {r['2000_top']} "
              f"| {r['first_close_-35%']} ({r['months_top_to_-35%']:.1f}) | {_ps(r['further_fall_after_-35%'])} "
              f"| {r['bust_trough']} | {_ps(r['total_top_to_trough'])} | {_ps(r['best_rally_after_-35%'])} |")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "compute", "markdown"])
    ap.add_argument("--only", nargs="*", default=None, help="download: fetch only these symbols")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        download(a.only)
    else:
        {"compute": compute, "markdown": markdown}[a.cmd]()


if __name__ == "__main__":
    main()
