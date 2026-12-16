"""Independent checker (2026-12-16): re-derive the M03-X7dd25-K1 HOLDOUT read's statistics from the SAVED files with
this file's own code. It does not import the runner (code/ml_holdout_m03_r1.py) nor engine.py; it loads no price
panel. External input besides the saved files: the VIX closes from the same source the runner used
(research/edge/scoreedge.vix_closes(cutoff=2026-11-27, refresh=False), imported read-only, no bytecode written), and
ant/panel/letf_pairs.csv (fund dates only, for the point-in-time fund flags).

Re-derived here (written to checker/m03_ho_recheck.json, with the reported value beside each number):
  1. calendar of the 16 full blocks from the (i, date) pairs of the daily files; regime per block (VIX close < 20 at
     the close before the block); the finalist's and the base's block excess vs hold-stock, annual excess, block t,
     one-sided p (df 15), NW t, IR, calm/volatile split, vs hold fund, Sharpe with Lo SE, max drawdown, turnover,
     cost drag, synthetic shares; the exit series (X7 - base), its t and p; benchmarks.
  2. Holm / BH / Bonferroni over the family of 4 (T10's two p-values from holdout_results.json), K x p, labels by
     PREREG 12 (tested: >= 12 blocks, Holm p <= P(T_df >= 2), pool PBO <= 0.5, not R1-contaminated, events also
     HOLDOUT growth > 0; promising: positive estimate that misses a bar; failed otherwise).
  3. per-name MU, NVDA, TSM excess vs hold-stock and t over the 16 blocks (finalist and base).
  4. sensitivities from the saved daily files: K2, K3, next close, synthetic cost; point-in-time fund universe and
     actual-fund-only as cell filters (the cell flags of cells.parquet; pit flags also re-derived from the pairs file).
Nothing is selected or tuned; every number here is a recomputation of a pre-declared statistic.

Usage (from W): OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B checker/m03_ho_recheck.py \
    /home/user/fear-signal ../ant/panel/letf_pairs.csv
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HO = os.path.join(W, "results", "holdout")
FIN = os.path.join(HO, "M03-X7dd25-K1")
OUT_JSON = os.path.join(W, "checker", "m03_ho_recheck.json")
OUT_CSV = os.path.join(W, "checker", "m03_ho_recheck_compare.csv")
FEAR = sys.argv[1] if len(sys.argv) > 1 else "/home/user/fear-signal"
PAIRS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(W), "ant", "panel", "letf_pairs.csv")

BLK = 21
KB = 252.0 / 21.0
HO_START, HO_END = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-11-27")


# ------------------------------------------------------------------------------------------------ primitives (own)

def tstat(x):
    x = np.asarray(x, float)
    n = len(x)
    sd = x.std(ddof=1)
    return float(x.mean() / (sd / math.sqrt(n)))


def p_one_sided(t, df):
    return float(stats.t.sf(t, df))


def nw_t(x, lags=21):
    """t of the mean with the Bartlett-kernel HAC variance (Newey-West 1987), written out."""
    x = np.asarray(x, float)
    n = len(x)
    u = x - x.mean()
    g0 = np.dot(u, u) / n
    lrv = g0
    for k in range(1, min(lags, n - 1) + 1):
        lrv += 2.0 * (1.0 - k / (lags + 1.0)) * np.dot(u[k:], u[:-k]) / n
    return float(x.mean() / math.sqrt(lrv / n))


def holm_adj(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    cur = 0.0
    for r, i in enumerate(o):
        cur = max(cur, min(1.0, (m - r) * p[i]))
        adj[i] = cur
    return adj


def bh_adj(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="mergesort")
    adj = np.empty(m)
    cur = 1.0
    for r in range(m - 1, -1, -1):
        i = o[r]
        cur = min(cur, p[i] * m / (r + 1))
        adj[i] = cur
    return adj


def max_dd(lr):
    v = np.cumsum(np.asarray(lr, float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], v]))[1:]
    return float(np.min(np.exp(v - peak) - 1.0))


# ------------------------------------------------------------------------------------------------ files

def rd(path):
    return pd.read_parquet(path)


x7 = rd(os.path.join(FIN, "daily_returns.parquet"))
base = rd(os.path.join(HO, "M03", "daily_returns.parquet"))
hst = rd(os.path.join(FIN, "bench", "hold_stock.parquet"))
hfu = rd(os.path.join(FIN, "bench", "hold_fund.parquet"))
hca = rd(os.path.join(FIN, "bench", "cash.parquet"))
sens = {k: rd(os.path.join(FIN, "sens", f"{k}.parquet")) for k in
        ("X7dd25-K2", "X7dd25-K3", "nextclose_X7dd25-K1", "nextclose_M03", "syncost_X7dd25-K1", "syncost_M03")}
cells = rd(os.path.join(FIN, "cells.parquet"))
targets = rd(os.path.join(HO, "M03", "targets.parquet"))
with open(os.path.join(HO, "m03_holdout.json")) as fh:
    REP = json.load(fh)
with open(os.path.join(HO, "holdout_results.json")) as fh:
    HR = json.load(fh)
with open(os.path.join(W, "docs", "FINALISTS.json")) as fh:
    FINJ = json.load(fh)

checks = []      # rows: item, reported, rederived, match


def cmp(item, reported, mine, tol=1e-9, kind="num"):
    if kind == "num":
        if reported is None or mine is None:
            ok = reported is None and mine is None
        else:
            ok = bool(abs(float(reported) - float(mine)) <= tol * max(1.0, abs(float(reported))))
    else:
        ok = reported == mine
    checks.append({"item": item, "reported": reported, "rederived": mine, "match": ok})
    return ok


# ------------------------------------------------------------------------------------------------ 0. structure

struct = {}
key = ["ticker", "run", "i"]
for nm, d in [("x7", x7), ("base", base), ("hold_stock", hst), ("hold_fund", hfu), ("cash", hca)] + list(sens.items()):
    struct[nm] = {"rows": int(len(d)), "dup_keys": int(d.duplicated(["ticker", "i"]).sum()),
                  "names": int(d["ticker"].nunique()), "i_min": int(d["i"].min()), "i_max": int(d["i"].max()),
                  "finite_lr": bool(np.isfinite(d["lr"]).all())}
# all paths cover the same (ticker, i) cells?
ref_cells = set(zip(hst["ticker"], hst["i"]))
struct["same_cells_as_hold_stock"] = {nm: set(zip(d["ticker"], d["i"])) == ref_cells
                                      for nm, d in [("x7", x7), ("base", base), ("hold_fund", hfu), ("cash", hca)]
                                      + list(sens.items())}

# ------------------------------------------------------------------------------------------------ 1. calendar (own)

ci = pd.concat([d[["i", "date"]] for d in (x7, base, hst)]).drop_duplicates().sort_values("i")
assert ci["i"].is_unique and ci["date"].is_unique, "one date per session index"
ii = ci["i"].to_numpy()
assert np.all(np.diff(ii) == 1), "contiguous sessions"
cal_dates = pd.DatetimeIndex(ci["date"])
assert cal_dates[0] == HO_START and cal_dates[-1] == HO_END
i0 = int(ii[0])
blocks = []
for k, s in enumerate(range(i0, int(ii[-1]) + 1, BLK)):
    e = min(s + BLK - 1, int(ii[-1]))
    blocks.append({"block": k, "s": s, "e": e, "start": str(ci.set_index("i").loc[s, "date"].date()),
                   "end": str(ci.set_index("i").loc[e, "date"].date()), "full": (e - s + 1) == BLK})
BL = pd.DataFrame(blocks)
FULL = BL[BL["full"]]
dec_dates = targets.loc[targets["decision"], "date"].drop_duplicates().sort_values().reset_index(drop=True)
open_close = pd.Timestamp(dec_dates.iloc[0])
calendar = {"sessions": int(len(ii)), "i_first": i0, "i_last": int(ii[-1]), "first": str(cal_dates[0].date()),
            "last": str(cal_dates[-1].date()), "full_blocks": int(BL["full"].sum()),
            "partial_sessions": int((BL["e"] - BL["s"] + 1)[~BL["full"]].sum()), "open_close": str(open_close.date()),
            "decision_dates": [str(pd.Timestamp(d).date()) for d in dec_dates],
            "blocks": blocks}
# decision dates should be the closes before each block's first session: the open close + the last session of
# each block except the last
want_dec = [open_close] + [pd.Timestamp(b["end"]) for b in blocks[:-1]]
calendar["decision_dates_are_closes_before_blocks"] = [pd.Timestamp(d) for d in dec_dates] == want_dec
rep_blp = pd.read_json(os.path.join(FIN, "calendar.json"), typ="series")["blp"]
calendar["matches_calendar_json"] = [{k: b[k] for k in ("block", "s", "e", "start", "end", "full")} for b in rep_blp] == \
    [{k: b[k] for k in ("block", "s", "e", "start", "end", "full")} for b in blocks]
cmp("calendar: full blocks", 16, calendar["full_blocks"])
cmp("calendar: partial block sessions", 20, calendar["partial_sessions"])

# ------------------------------------------------------------------------------------------------ VIX (same source)

vix_info = {}
try:
    if FEAR not in sys.path:
        sys.path.insert(0, FEAR)
    from research.edge import scoreedge  # read-only import (python -B, dont_write_bytecode)
    vix, rec = scoreedge.vix_closes(cutoff=HO_END, refresh=False)
    vix_info = {"source": "research/edge/scoreedge.vix_closes(cutoff=2026-11-27, refresh=False)",
                "record": {k: v for k, v in rec.items()}}
except Exception as ex:  # fall back to core.parquet ^VIX (the engine's documented fallback)
    core = pd.read_parquet(os.path.join(os.path.dirname(W), "ant", "data", "core.parquet"), columns=["date", "ticker", "close"])
    core = core[core["ticker"] == "^VIX"]
    vix = pd.Series(core["close"].to_numpy(float), index=pd.to_datetime(core["date"]).dt.normalize())
    vix_info = {"source": "core.parquet ^VIX (fallback)", "scoreedge_error": f"{type(ex).__name__}: {ex}"}
vix = vix.sort_index()
vix = vix[vix.index <= HO_END]
# Yahoo ^VIX on disk as a second opinion (not used for the regime)
core = pd.read_parquet(os.path.join(os.path.dirname(W), "ant", "data", "core.parquet"), columns=["date", "ticker", "close"])
core = core[core["ticker"] == "^VIX"]
yvix = pd.Series(core["close"].to_numpy(float), index=pd.to_datetime(core["date"]).dt.normalize()).sort_index()

regime, vix_open, vix_date = {}, {}, {}
for b in blocks:
    dclose = open_close if b["block"] == 0 else pd.Timestamp(blocks[b["block"] - 1]["end"])
    sub = vix[vix.index <= dclose]
    v = float(sub.iloc[-1])
    vix_open[b["block"]] = v
    vix_date[b["block"]] = str(sub.index[-1].date())
    regime[b["block"]] = "calm" if v < 20.0 else "volatile"
yv = {b["block"]: (float(yvix[yvix.index <= (open_close if b["block"] == 0 else pd.Timestamp(blocks[b["block"] - 1]["end"]))].iloc[-1]))
      for b in blocks}
vix_check = {"vix_at_block_open": vix_open, "vix_date_used": vix_date, "regime": regime,
             "yahoo_core_vix_at_block_open": yv,
             "regime_by_yahoo_same": all((yv[k] < 20) == (vix_open[k] < 20) for k in yv),
             "calm_full": int(sum(regime[b] == "calm" for b in FULL["block"])),
             "volatile_full": int(sum(regime[b] == "volatile" for b in FULL["block"]))}
for k in range(17):
    cmp(f"VIX at block {k} open", REP["calendar"]["vix_at_block_open"][str(k)], vix_open[k], tol=1e-12)
    cmp(f"regime block {k}", REP["calendar"]["regime"][str(k)], regime[k], kind="eq")
cmp("calm full blocks", 14, vix_check["calm_full"])
cmp("volatile full blocks", 2, vix_check["volatile_full"])

# ------------------------------------------------------------------------------------------------ block machinery

blk_of = np.full(int(ii[-1]) + 1, -1)
for b in blocks:
    blk_of[b["s"]:b["e"] + 1] = b["block"]
FULLSET = set(FULL["block"])
FULL_SESS = np.concatenate([np.arange(b["s"], b["e"] + 1) for b in blocks if b["full"]])


def bsums(d, col="lr"):
    x = d[["i", "ticker", col]].copy()
    x["block"] = blk_of[x["i"].to_numpy()]
    x = x[x["block"] >= 0]
    return x.groupby(["block", "ticker"], sort=True)[col].sum()


def excess(a, b, cell_filter=None):
    """per (block, name) sums, inner join, D = a - b, cross-name mean per FULL block"""
    A, B = bsums(a).rename("S"), bsums(b).rename("B")
    m = pd.concat([A, B], axis=1, join="inner").reset_index()
    m = m[m["block"].isin(FULLSET)]
    if cell_filter is not None:
        m = m[[(int(bb), t) in cell_filter for bb, t in zip(m["block"], m["ticker"])]]
    m["D"] = m["S"] - m["B"]
    g = m.groupby("block").agg(D=("D", "mean"), S=("S", "mean"), B=("B", "mean"), n=("ticker", "nunique"))
    return g


def series_stats(g):
    D = g["D"].to_numpy(float)
    n = len(D)
    t = tstat(D)
    reg = np.array([regime[int(b)] for b in g.index])
    out = {"blocks": n, "df": n - 1, "mean_block": float(D.mean()), "annual": float(D.mean() * KB), "t": t,
           "p_one_sided": p_one_sided(t, n - 1), "ir": float(D.mean() / D.std(ddof=1) * math.sqrt(KB)),
           "S_annual": float(g["S"].mean() * KB), "B_annual": float(g["B"].mean() * KB),
           "mean_names": float(g["n"].mean()),
           "calm_annual": float(D[reg == "calm"].mean() * KB), "volatile_annual": float(D[reg == "volatile"].mean() * KB),
           "blocks_calm": int((reg == "calm").sum()), "blocks_volatile": int((reg == "volatile").sum()),
           "D": [float(x) for x in D]}
    return out


def daily_nw(a, b):
    m = a[["i", "ticker", "lr"]].merge(b[["i", "ticker", "lr"]], on=["i", "ticker"], suffixes=("", "_b"))
    m = m[m["i"].isin(FULL_SESS)]
    dx = (m["lr"] - m["lr_b"]).groupby(m["i"]).mean().sort_index()
    return nw_t(dx.to_numpy(), 21)


def path_extras(d):
    sf = d[d["i"].isin(FULL_SESS)]
    g = excess(d, hst)
    blockret = np.expm1(g["S"].to_numpy(float))
    sr = blockret.mean() / blockret.std(ddof=1)
    n = len(blockret)
    mdd = [max_dd(x.sort_values("i")["lr"].to_numpy()) for _, x in sf.groupby(["ticker", "run"])]
    ny = len(sf) / 252.0
    held = sf["e_held"].to_numpy(float) > 1.0
    return {"sharpe": float(sr * math.sqrt(KB)), "sharpe_lo_se": float(math.sqrt((1 + sr * sr / 2) / n) * math.sqrt(KB)),
            "mdd_median_run": float(np.median(mdd)), "mdd_worst_run": float(np.min(mdd)),
            "turnover_per_year": float(sf["turnover"].sum() / ny), "cost_drag_per_year": float(sf["cost"].sum() / ny),
            "synthetic_share_all_rows": float(sf["fund_synth"].mean()),
            "synthetic_share_fund_held": float(sf["fund_synth"].to_numpy(bool)[held].mean()) if held.any() else None,
            "fund_held_rows": int(held.sum())}


res = {"calendar": calendar, "structure": struct, "vix": vix_check, "vix_info": vix_info}

# benchmarks
gb = excess(hfu, hst)
bst = series_stats(gb)
gcash = excess(hca, hst)
res["benchmarks"] = {"hold_stock_annual": bst["B_annual"], "hold_fund_annual": bst["S_annual"],
                     "fund_minus_stock_annual": bst["annual"], "fund_minus_stock_t": bst["t"],
                     "fund_minus_stock_calm": bst["calm_annual"], "fund_minus_stock_volatile": bst["volatile_annual"],
                     "cash_annual": float(gcash["S"].mean() * KB), "cash_max_abs_lr": float(hca["lr"].abs().max()),
                     "hold_fund_synthetic_share_full_rows": float(hfu[hfu["i"].isin(FULL_SESS)]["fund_synth"].mean()),
                     "names": int(hst["ticker"].nunique())}
RB = REP["benchmarks"]
cmp("hold stock annual", RB["hold_stock_annual"], res["benchmarks"]["hold_stock_annual"])
cmp("hold fund annual", RB["hold_fund_annual"], res["benchmarks"]["hold_fund_annual"])
cmp("fund - stock annual", RB["fund_minus_stock_annual"], res["benchmarks"]["fund_minus_stock_annual"])
cmp("fund - stock t", RB["fund_minus_stock_t"], res["benchmarks"]["fund_minus_stock_t"])
cmp("fund - stock calm", RB["fund_minus_stock_calm"], res["benchmarks"]["fund_minus_stock_calm"])
cmp("fund - stock volatile", RB["fund_minus_stock_volatile"], res["benchmarks"]["fund_minus_stock_volatile"])
cmp("hold fund synthetic share", RB["hold_fund_share_sessions_synthetic"], res["benchmarks"]["hold_fund_synthetic_share_full_rows"])
cmp("cash annual", RB["cash_annual"], res["benchmarks"]["cash_annual"])
cmp("names", RB["names"], res["benchmarks"]["names"])

# finalist and base
for lab, d, rkey in (("finalist", x7, "finalist_M03-X7dd25-K1"), ("base", base, "base_M03")):
    g = excess(d, hst)
    s = series_stats(g)
    s["nw_t"] = daily_nw(d, hst)
    s.update(path_extras(d))
    gf = excess(d, hfu)
    s["vs_fund_annual"] = float(gf["D"].mean() * KB)
    s["vs_fund_t"] = tstat(gf["D"])
    s["mean_exposure_all_rows"] = float(d["e_held"].mean())
    res[lab] = s
    R = REP[rkey]
    cmp(f"{lab}: annual log growth", R["annual_log_growth"], s["S_annual"])
    cmp(f"{lab}: hold stock annual", R["bench_annual_log_growth"], s["B_annual"])
    cmp(f"{lab}: excess annual", R["excess_annual"], s["annual"])
    cmp(f"{lab}: block t", R["excess_t"], s["t"])
    cmp(f"{lab}: one-sided p", R["excess_p_one_sided"], s["p_one_sided"])
    cmp(f"{lab}: mean block excess", R["mean_block_excess"], s["mean_block"])
    cmp(f"{lab}: IR", R["ir"], s["ir"])
    cmp(f"{lab}: NW t", R["excess_nw_t"], s["nw_t"])
    cmp(f"{lab}: calm annual", R["excess_annual_calm"], s["calm_annual"])
    cmp(f"{lab}: volatile annual", R["excess_annual_volatile"], s["volatile_annual"])
    cmp(f"{lab}: blocks calm", R["blocks_calm"], s["blocks_calm"])
    cmp(f"{lab}: blocks volatile", R["blocks_volatile"], s["blocks_volatile"])
    cmp(f"{lab}: vs hold fund annual", R["excess_vs_fund_annual"], s["vs_fund_annual"])
    cmp(f"{lab}: vs hold fund t", R["excess_vs_fund_t"], s["vs_fund_t"])
    cmp(f"{lab}: Sharpe", R["sharpe_blocks"]["sr"], s["sharpe"])
    cmp(f"{lab}: Lo SE", R["sharpe_blocks"]["se"], s["sharpe_lo_se"])
    cmp(f"{lab}: max DD median run", R["max_drawdown_median_run"], s["mdd_median_run"])
    cmp(f"{lab}: max DD worst run", R["max_drawdown_worst_run"], s["mdd_worst_run"])
    cmp(f"{lab}: turnover / yr", R["turnover_per_year"], s["turnover_per_year"])
    cmp(f"{lab}: cost drag / yr", R["cost_drag_per_year"], s["cost_drag_per_year"])
    cmp(f"{lab}: synthetic share (all full-block rows)", R["share_sessions_fund_synthetic"], s["synthetic_share_all_rows"])
    cmp(f"{lab}: synthetic share of fund-held rows", R["share_fund_held_sessions_synthetic"], s["synthetic_share_fund_held"])
    cmp(f"{lab}: mean names per block", R["mean_names_per_block"], s["mean_names"])
    for k, (a, b) in enumerate(zip(R["block_series"]["D"], s["D"])):
        cmp(f"{lab}: block {k} D", a, b, tol=1e-9)

# exit (X7 - base)
ge = excess(x7, base)
ex = series_stats(ge)
ex["nw_t"] = daily_nw(x7, base)
# identity: exit D = finalist D - base D (same cells)
ex["identity_exit_equals_difference_maxabs"] = float(np.max(np.abs(np.array(ex["D"]) - (np.array(res["finalist"]["D"]) - np.array(res["base"]["D"])))))
res["exit"] = ex
RE = REP["exit_X7_minus_base"]
cmp("exit: annual", RE["annual"], ex["annual"])
cmp("exit: mean block", RE["mean_block"], ex["mean_block"])
cmp("exit: t", RE["t"], ex["t"])
cmp("exit: one-sided p", RE["p_one_sided"], ex["p_one_sided"])
cmp("exit: NW t", RE["nw_t"], ex["nw_t"])
cmp("exit: IR", RE["ir"], ex["ir"])
cmp("exit: calm annual", RE["calm_annual"], ex["calm_annual"])
cmp("exit: volatile annual", RE["volatile_annual"], ex["volatile_annual"])

# ------------------------------------------------------------------------------------------------ 2. Holm family of 4

hyp = {h["id"]: h for h in HR["hypotheses"]}
t10m, t10x = hyp["T10-mix-X2_a10b10-K1:main"], hyp["T10-mix-X2_a10b10-K1:exit"]
t10h = HR["T10_holdout"]["T10-mix-X2_a10b10-K1"]
fam = [
    {"id": "M03-X7dd25-K1:main", "p": res["finalist"]["p_one_sided"], "t": res["finalist"]["t"], "df": 15,
     "estimate": res["finalist"]["mean_block"], "n": res["finalist"]["blocks"], "kind": "path"},
    {"id": "M03-X7dd25-K1:exit", "p": ex["p_one_sided"], "t": ex["t"], "df": 15, "estimate": ex["mean_block"],
     "n": ex["blocks"], "kind": "path"},
    {"id": "T10-mix-X2_a10b10-K1:main", "p": float(t10m["p"]), "t": float(t10m["t"]), "df": int(t10m["df"]),
     "estimate": float(t10m["estimate"]), "n": int(t10m["episodes"]), "kind": "event"},
    {"id": "T10-mix-X2_a10b10-K1:exit", "p": float(t10x["p"]), "t": float(t10x["t"]), "df": int(t10x["df"]),
     "estimate": float(t10x["estimate"]), "n": int(t10x["episodes"]), "kind": "event"},
]
# T10's p recomputed from its t and df (consistency of the file on record)
for h in fam[2:]:
    h["p_from_t"] = p_one_sided(h["t"], h["df"])
p = np.array([h["p"] for h in fam])
H, BH, BON = holm_adj(p), bh_adj(p), np.minimum(1.0, 4 * p)
m_pbo = float(FINJ["path_finalists"][0]["pool_pbo"])
t10_pbo = float(HR["T10_dev"]["pool_pbo"])
t10_G = float(t10h["G_own_session"])
for k, h in enumerate(fam):
    bar = p_one_sided(2.0, h["df"])
    h.update({"holm": float(H[k]), "bh": float(BH[k]), "bonferroni": float(BON[k]), "k292xp": float(min(1.0, 292 * p[k])),
              "k285xp": float(min(1.0, 285 * p[k])), "bar_p_t2": bar, "hlz_t_ge_3": bool(h["t"] >= 3)})
    if h["kind"] == "path":
        extra_ok, contaminated, pbo = True, False, m_pbo
    else:
        extra_ok, contaminated, pbo = (t10_G > 0), True, t10_pbo
    passes = (h["n"] >= 12) and (H[k] <= bar) and (pbo <= 0.5) and extra_ok and not contaminated
    h["label"] = "tested" if (h["estimate"] > 0 and passes) else ("promising" if h["estimate"] > 0 else "failed")
    h["label_inputs"] = {"n": h["n"], "holm<=bar": bool(H[k] <= bar), "pool_pbo": pbo, "extra_ok": extra_ok,
                         "r1_contaminated": contaminated}
res["holm_family"] = fam
RH = {h["id"]: h for h in REP["holm"]["family"]}
for h in fam:
    r = RH[h["id"]]
    cmp(f"Holm {h['id']}: p", r["p"], h["p"])
    cmp(f"Holm {h['id']}: holm_4", r["holm_4"], h["holm"])
    cmp(f"Holm {h['id']}: bh_4", r["bh_4"], h["bh"])
    cmp(f"Holm {h['id']}: bonferroni_4", r["bonferroni_4"], h["bonferroni"])
    cmp(f"Holm {h['id']}: 292xp", r["allK_292xp_amendment1"], h["k292xp"])
    cmp(f"Holm {h['id']}: bar p(T>=2)", r["bar_p_t2"], h["bar_p_t2"])
    cmp(f"Holm {h['id']}: label", r["label"], h["label"], kind="eq")
    if "p_from_t" in h:
        cmp(f"T10 file consistency {h['id']}: p vs t-derived p", h["p"], h["p_from_t"], tol=1e-9)
# reported csv equals json
csv = pd.read_csv(os.path.join(HO, "m03_holm_family.csv"))
for _, r in csv.iterrows():
    cmp(f"m03_holm_family.csv {r['id']}: holm_4 == json", RH[r["id"]]["holm_4"], float(r["holm_4"]), tol=1e-12)
    cmp(f"m03_holm_family.csv {r['id']}: label == json", RH[r["id"]]["label"], r["label"], kind="eq")

# ------------------------------------------------------------------------------------------------ 3. one stock

one = {}
for u in ("MU", "NVDA", "TSM"):
    a, b, f, bs = (d[d["ticker"] == u] for d in (x7, hst, hfu, base))
    g = excess(a, b)
    s = series_stats(g)
    gb_ = excess(bs, b)
    sb = series_stats(gb_)
    held = a[a["i"].isin(FULL_SESS)]
    hm = held["e_held"].to_numpy(float) > 1.0
    one[u] = {"blocks": s["blocks"], "annual_log_growth": s["S_annual"], "hold_stock_annual": s["B_annual"],
              "excess_annual": s["annual"], "t": s["t"], "calm_annual": s["calm_annual"],
              "volatile_annual": s["volatile_annual"],
              "base_excess_annual": sb["annual"], "base_t": sb["t"],
              "finalist_minus_base_full_blocks_maxabs_D": float(np.max(np.abs(np.array(s["D"]) - np.array(sb["D"])))),
              "finalist_minus_base_all_sessions_log": float(a["lr"].sum() - bs["lr"].sum()),
              "finalist_minus_base_partial_block_log": float(a[a["i"] > 1210]["lr"].sum() - bs[bs["i"] > 1210]["lr"].sum()),
              "x7_out_sessions_full_blocks": int((held["state"] == "out").sum()),
              "x7_out_sessions_partial_block": int((a[a["i"] > 1210]["state"] == "out").sum()),
              "per10000_finalist": round(10000 * math.exp(float(g["S"].sum())), 0),
              "per10000_hold_stock": round(10000 * math.exp(float(g["B"].sum())), 0),
              "fund_held_rows_full": int(hm.sum()),
              "synthetic_share_fund_held": float(held["fund_synth"].to_numpy(bool)[hm].mean()) if hm.any() else None}
    R = REP["one_stock"]["per_name"][u]
    cmp(f"one-stock {u}: excess annual", R["excess_vs_stock_annual"], one[u]["excess_annual"])
    cmp(f"one-stock {u}: t", R["excess_t"], one[u]["t"])
    cmp(f"one-stock {u}: blocks", R["blocks"], one[u]["blocks"])
    cmp(f"one-stock {u}: base excess annual (as reported)", R["base_M03_excess_vs_stock_annual"], one[u]["base_excess_annual"])
    cmp(f"one-stock {u}: base t (as reported)", R["base_M03_excess_t"], one[u]["base_t"])
    cmp(f"one-stock {u}: synthetic share fund-held", R["share_fund_held_sessions_synthetic"], one[u]["synthetic_share_fund_held"])
    cmp(f"one-stock {u}: per 10000 finalist", R["per_10000_end_value_over_member_full_blocks"]["finalist"], one[u]["per10000_finalist"])
    cmp(f"one-stock {u}: per 10000 hold stock", R["per_10000_end_value_over_member_full_blocks"]["hold_stock"], one[u]["per10000_hold_stock"])
one["pick"] = FINJ["one_stock"]["pick"]
one["confirmed"] = bool(one[one["pick"]]["excess_annual"] > 0)
cmp("one-stock pick confirmed", REP["one_stock"]["confirmation"]["confirmed"], one["confirmed"], kind="eq")
res["one_stock"] = one

# ------------------------------------------------------------------------------------------------ 4. sensitivities

sv = {}
RS = REP["sensitivities"]


def sens_main(d, comp, rk, lab, rbase=None, dbase=None):
    g = excess(d, hst)
    s = series_stats(g)
    s["nw_t"] = daily_nw(d, hst)
    ge_ = excess(d, comp)
    e_ = series_stats(ge_)
    out = {"main": s, "exit": e_}
    r = RS[rk]
    cmp(f"sens {lab}: excess annual", r["main"]["excess_annual"], s["annual"])
    cmp(f"sens {lab}: t", r["main"]["excess_t"], s["t"])
    cmp(f"sens {lab}: p", r["main"]["excess_p_one_sided"], s["p_one_sided"])
    cmp(f"sens {lab}: calm", r["main"]["excess_annual_calm"], s["calm_annual"])
    cmp(f"sens {lab}: volatile", r["main"]["excess_annual_volatile"], s["volatile_annual"])
    cmp(f"sens {lab}: NW t", r["main"]["excess_nw_t"], s["nw_t"])
    cmp(f"sens {lab}: exit annual", r["exit"]["annual"], e_["annual"])
    cmp(f"sens {lab}: exit t", r["exit"]["t"], e_["t"])
    cmp(f"sens {lab}: exit p", r["exit"]["p_one_sided"], e_["p_one_sided"])
    if dbase is not None:
        gbb = excess(dbase, hst)
        sb = series_stats(gbb)
        out["base_main"] = sb
        cmp(f"sens {lab}: base excess annual", r["base_main"]["excess_annual"], sb["annual"])
        cmp(f"sens {lab}: base t", r["base_main"]["excess_t"], sb["t"])
    return out


sv["K2"] = sens_main(sens["X7dd25-K2"], base, "cadence_K2", "K2")
sv["K3"] = sens_main(sens["X7dd25-K3"], base, "cadence_K3", "K3")
sv["next_close"] = sens_main(sens["nextclose_X7dd25-K1"], sens["nextclose_M03"], "next_close", "next close",
                             dbase=sens["nextclose_M03"])
sv["syncost"] = sens_main(sens["syncost_X7dd25-K1"], sens["syncost_M03"], "synthetic_cost_12.2_-8.1", "syncost",
                          dbase=sens["syncost_M03"])

# next-close structural checks: the first session of each run is a zero-return cash row
nc = sens["nextclose_X7dd25-K1"]
first_rows = nc.sort_values(["ticker", "run", "i"]).groupby(["ticker", "run"]).head(1)
sv["next_close"]["first_row_of_each_run_zero"] = bool((first_rows["lr"] == 0).all() and (first_rows["cost"] == 0).all())

# synthetic cost: only fund-synthetic sessions can differ from the as-run finalist
for nm, a_, b_ in (("syncost_X7", sens["syncost_X7dd25-K1"], x7), ("syncost_M03", sens["syncost_M03"], base)):
    m = a_.merge(b_, on=["ticker", "run", "i"], suffixes=("", "_r"))
    diff = np.abs(m["lr"] - m["lr_r"]) > 1e-15
    sv.setdefault("syncost_structure", {})[nm] = {
        "rows_differing": int(diff.sum()), "of_which_fund_synth_either": int((diff & (m["fund_synth"] | m["fund_synth_r"])).sum())}

# cell filters: point-in-time fund universe, actual-fund-only
allc = set(zip(cells["block"].astype(int), cells["ticker"]))
for col, rk in (("pit_fund", "point_in_time_fund_universe"), ("actual_only", "actual_fund_only")):
    cs = set(zip(cells.loc[cells[col], "block"].astype(int), cells.loc[cells[col], "ticker"]))
    gm, gx, gb2 = excess(x7, hst, cs), excess(x7, base, cs), excess(base, hst, cs)
    sm, sx, sbm = series_stats(gm), series_stats(gx), series_stats(gb2)
    sv[col] = {"main": sm, "exit": sx, "base_main": sbm, "cells": [len(cs), len(allc)]}
    r = RS[rk]
    cmp(f"sens {col}: excess annual", r["main"]["excess_annual"], sm["annual"])
    cmp(f"sens {col}: t", r["main"]["t"], sm["t"])
    cmp(f"sens {col}: blocks", r["main"]["blocks"], sm["blocks"])
    cmp(f"sens {col}: names per block", r["main"]["mean_names_per_block"], sm["mean_names"])
    cmp(f"sens {col}: exit annual", r["exit"]["excess_annual"], sx["annual"])
    cmp(f"sens {col}: exit t", r["exit"]["t"], sx["t"])
    cmp(f"sens {col}: base excess annual", r["base_main"]["excess_annual"], sbm["annual"])
    cmp(f"sens {col}: cells kept", r["cells_kept_of_run_name_blocks"][0], len(cs))
    cmp(f"sens {col}: calm", r["main"]["calm_annual"], sm["calm_annual"])
    cmp(f"sens {col}: volatile", r["main"]["volatile_annual"], sm["volatile_annual"])
# cells cover exactly the full-block (block, name) cells of the runs
run_cells = set((int(b), t) for (b, t) in bsums(hst).index if int(b) in FULLSET)
sv["cells_equal_full_block_run_cells"] = (allc == run_cells)
sv["cells_block_sessions_all_21"] = bool((cells["block_sessions"] == 21).all())
sv["cells_actual_only_consistent"] = bool(((cells["n_actual_sessions"] == cells["block_sessions"]) == cells["actual_only"]).all())

# point-in-time flags re-derived from the pairs file (own reading of PREREG 2 / section 12)
pr = pd.read_csv(PAIRS)
pr["underlying"] = pr["underlying"].astype(str).str.replace(".", "-", regex=False)
pr = pr[(pr["leverage"] == 2.0) & (pr["direction"] == "long")].copy()
ftd = pd.to_datetime(pr["first_trade_date"], errors="coerce")
lcd = pd.to_datetime(pr["leverage_change_date"].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce")
chg = pr["prior_leverage"].notna() & lcd.notna()
eff = ftd.copy()
eff[chg & ftd.notna()] = np.maximum(ftd[chg & ftd.notna()], lcd[chg & ftd.notna()])
eff[chg & ftd.isna()] = lcd[chg & ftd.isna()]
pr["eff"] = eff
pr["last"] = pd.to_datetime(pr["closure_last_trade_date"], errors="coerce")
mine_pit, mine_pit_blockstart = {}, {}
for b in blocks:
    if not b["full"]:
        continue
    dclose = open_close if b["block"] == 0 else pd.Timestamp(blocks[b["block"] - 1]["end"])
    d0 = pd.Timestamp(b["start"])
    live = pr[pr["eff"].notna() & (pr["eff"] <= dclose) & (pr["last"].isna() | (pr["last"] >= d0))]
    live2 = pr[pr["eff"].notna() & (pr["eff"] <= d0) & (pr["last"].isna() | (pr["last"] >= d0))]
    s1, s2 = set(live["underlying"]), set(live2["underlying"])
    for t in cells.loc[cells["block"] == b["block"], "ticker"]:
        mine_pit[(b["block"], t)] = t in s1
        mine_pit_blockstart[(b["block"], t)] = t in s2
rep_pit = {(int(bb), t): bool(v) for bb, t, v in zip(cells["block"], cells["ticker"], cells["pit_fund"])}
diff_pit = sorted(k for k in rep_pit if rep_pit[k] != mine_pit.get(k))
diff_pit2 = sorted(k for k in rep_pit if rep_pit[k] != mine_pit_blockstart.get(k))
sv["pit_flags_rederived_from_pairs"] = {"cells": len(rep_pit), "differ_eff_start_le_decision_close": [list(x) for x in diff_pit],
                                        "differ_if_eff_start_le_block_first_session": [list(x) for x in diff_pit2]}
cmp("pit flags re-derived (eff_start <= decision close): cells that differ", 0, len(diff_pit))
res["sensitivities"] = sv

# self-check: all cells == path summary
cmp("self-check all cells == path", REP["sensitivities"]["self_check_all_cells_equals_path_summary"]["excess_annual"][0],
    series_stats(excess(x7, hst, allc))["annual"])

# ------------------------------------------------------------------------------------------------ headline (rounded)

head = [
    ("finalist log growth /yr (+27.7%)", 27.7, round(res["finalist"]["S_annual"] * 100, 1)),
    ("hold stock (+13.8%)", 13.8, round(res["finalist"]["B_annual"] * 100, 1)),
    ("excess (+13.9%)", 13.9, round(res["finalist"]["annual"] * 100, 1)),
    ("block t (0.91)", 0.91, round(res["finalist"]["t"], 2)),
    ("p (0.188)", 0.188, round(res["finalist"]["p_one_sided"], 3)),
    ("calm (+12.3%)", 12.3, round(res["finalist"]["calm_annual"] * 100, 1)),
    ("volatile (+25.2%)", 25.2, round(res["finalist"]["volatile_annual"] * 100, 1)),
    ("base excess (+19.8%)", 19.8, round(res["base"]["annual"] * 100, 1)),
    ("base t (1.28)", 1.28, round(res["base"]["t"], 2)),
    ("exit (-5.9%)", -5.9, round(res["exit"]["annual"] * 100, 1)),
    ("exit t (-0.99)", -0.99, round(res["exit"]["t"], 2)),
    ("exit p (0.832)", 0.832, round(res["exit"]["p_one_sided"], 3)),
    ("K2 (+15.6%)", 15.6, round(sv["K2"]["main"]["annual"] * 100, 1)),
    ("K3 (+15.1%)", 15.1, round(sv["K3"]["main"]["annual"] * 100, 1)),
    ("next close (+14.9%)", 14.9, round(sv["next_close"]["main"]["annual"] * 100, 1)),
    ("syncost (+13.9%)", 13.9, round(sv["syncost"]["main"]["annual"] * 100, 1)),
    ("PIT (+21.8%)", 21.8, round(sv["pit_fund"]["main"]["annual"] * 100, 1)),
    ("PIT t (1.44)", 1.44, round(sv["pit_fund"]["main"]["t"], 2)),
    ("actual-only (+22.5%)", 22.5, round(sv["actual_only"]["main"]["annual"] * 100, 1)),
    ("actual-only t (1.48)", 1.48, round(sv["actual_only"]["main"]["t"], 2)),
    ("MU (+21.4%)", 21.4, round(one["MU"]["excess_annual"] * 100, 1)),
    ("MU t (0.67)", 0.67, round(one["MU"]["t"], 2)),
    ("NVDA (+14.4%)", 14.4, round(one["NVDA"]["excess_annual"] * 100, 1)),
    ("NVDA t (1.18)", 1.18, round(one["NVDA"]["t"], 2)),
    ("TSM (+30.1%)", 30.1, round(one["TSM"]["excess_annual"] * 100, 1)),
    ("TSM t (2.63)", 2.63, round(one["TSM"]["t"], 2)),
]
res["headline"] = [{"item": a, "reported": b, "rederived": c, "match": b == c} for a, b, c in head]

res["checks"] = checks
res["n_checks"] = len(checks)
res["mismatches"] = [c for c in checks if not c["match"]]
res["headline_mismatches"] = [h for h in res["headline"] if not h["match"]]
with open(OUT_JSON, "w") as fh:
    json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
pd.DataFrame(checks).to_csv(OUT_CSV, index=False)
print(f"checks {len(checks)}, mismatches {len(res['mismatches'])}, headline mismatches {len(res['headline_mismatches'])}")
for c in res["mismatches"]:
    print("MISMATCH", c)
for h in res["headline_mismatches"]:
    print("HEADLINE MISMATCH", h)
print(json.dumps(res["headline"], indent=0))
print("exit identity max abs", ex["identity_exit_equals_difference_maxabs"])
print("one-stock:", json.dumps({u: {k: one[u][k] for k in ("excess_annual", "t", "base_excess_annual", "base_t",
                                                       "finalist_minus_base_full_blocks_maxabs_D",
                                                       "finalist_minus_base_partial_block_log",
                                                       "x7_out_sessions_full_blocks", "x7_out_sessions_partial_block")}
                                for u in ("MU", "NVDA", "TSM")}, indent=1))
print("structure:", json.dumps(struct["same_cells_as_hold_stock"]))
print("cells:", sv["cells_equal_full_block_run_cells"], sv["cells_block_sessions_all_21"], sv["cells_actual_only_consistent"])
print("pit re-derived:", json.dumps(sv["pit_flags_rederived_from_pairs"])[:600])
print("syncost structure:", json.dumps(sv["syncost_structure"]))
print("next-close first rows zero:", sv["next_close"]["first_row_of_each_run_zero"])
print("vix:", json.dumps({k: vix_check[k] for k in ("calm_full", "volatile_full", "regime_by_yahoo_same")}), vix_info.get("source"))
print("calendar:", {k: calendar[k] for k in ("sessions", "first", "last", "full_blocks", "partial_sessions", "open_close",
                                             "decision_dates_are_closes_before_blocks", "matches_calendar_json")})
