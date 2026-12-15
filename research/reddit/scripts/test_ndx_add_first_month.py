"""T1 ndx_add_first_month (PREREG.md section 3): do Nasdaq-100 additions fall in their first month vs QQQ?

Research only: reads price files, writes results under work_as/results. No orders, no repo edits.
Usage (python -I):
  test_ndx_add_first_month.py CORE NDX_LETF SPX IPO YF NDX_CSV SAMPLE_CSV COMMON_DIR OUT_JSON OUT_TXT
"""
import sys

sys.dont_write_bytecode = True  # import common/research code without writing caches anywhere

import json
import math

import numpy as np
import pandas as pd
from scipy import stats

(core_p, ndx_p, spx_p, ipo_p, yf_p, ndx_csv, sample_csv, common_dir, out_json, out_txt) = sys.argv[1:11]
sys.path.insert(0, common_dir)
import common as C  # noqa: E402  (read-only use: sessions, nonchain_episodes, episode_test; never save())

SIGN = -1  # hypothesis: mean AR < 0
LAST_DATA = pd.Timestamp("2026-12-14")
SRC_ORDER = [("ndx_letf", ndx_p), ("spx", spx_p), ("ipo", ipo_p), ("core", core_p), ("yf", yf_p)]
IPO_LISTED = ["GFS", "RIVN", "DASH", "ARM", "ALAB", "CRWV", "SPCX"]
REG_LIST = ("ODFL 2022-01-24; AZN 2022-02-22; ENPH 2022-11-21; BKR, CSGP, FANG, GFS, RIVN 2022-12-19; GEHC "
            "2023-06-07; ON 2023-06-20; TTD 2023-07-17; CCEP, CDW, DASH, MDB, ROP, TTWO 2023-12-18; LIN 2024-03-18; "
            "ARM 2024-06-24; SMCI 2024-07-22; APP 2024-11-18; AXON, MSTR, PLTR 2024-12-23; SHOP 2025-05-19; TRI "
            "2025-07-28; ALNY, FER, INSM, MPWR, STX, WDC 2025-12-22; WMT 2026-01-20; SNDK 2026-04-20; LITE "
            "2026-05-18; ALAB, CRWV, NBIS, RKLB, TER 2026-06-22; SPCX 2026-07-07; MRNA 2026-10-09")


def load(p):
    d = pd.read_parquet(p, columns=["date", "ticker", "close", "adj_close"])
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d


SRC = {name: load(p) for name, p in SRC_ORDER}
core = SRC["core"]
cal = pd.DatetimeIndex(sorted(core.loc[core.ticker == "SPY", "date"].unique()))  # SPY calendar


def ser(df, t, col="adj_close"):
    return df[df.ticker == t].drop_duplicates("date").set_index("date")[col].sort_index()


def pick(t):
    """One source per name: the first source in the registered order that holds the ticker at all."""
    for name, _ in SRC_ORDER:
        if (SRC[name].ticker == t).any():
            return name, ser(SRC[name], t)
    return "none", pd.Series(dtype=float)


QQQ = ser(core, "QQQ")
VIX = ser(core, "^VIX", "close")


def px(s, d):
    v = s.get(d, np.nan)
    return float(v) if v is not None and np.isfinite(v) and v > 0 else np.nan


# ---------------- registered sample (dates only), cross-checked against the change list ----------------
samp = pd.read_csv(sample_csv)
chg = pd.read_csv(ndx_csv)
adds = chg[chg.action == "add"].copy()
rederived = []
for r in adds.itertuples():
    i = cal.searchsorted(pd.Timestamp(r.eff_date))
    if i + 20 < len(cal) and cal[i + 20] <= LAST_DATA and r.type != "spin_off_add" and r.ticker not in ("WBD", "SPLK"):
        rederived.append((r.ticker, str(pd.Timestamp(r.eff_date).date())))
reg = []
for part in REG_LIST.split("; "):
    names, d = part.rsplit(" ", 1)
    reg += [(n.strip(), d) for n in names.split(",")]
check = {"sample_csv_matches_prereg_list": sorted(zip(samp.ticker, samp.eff_date)) == sorted(reg),
         "change_list_rederivation_matches": sorted(rederived) == sorted(reg),
         "n_registered": len(reg)}
assert check["sample_csv_matches_prereg_list"] and check["change_list_rederivation_matches"], check

rows, dropped = [], []
for r in samp.itertuples():
    eff = pd.Timestamp(r.eff_date)
    i0 = int(cal.searchsorted(eff))
    d_m2, d_m1, d0, d20 = cal[i0 - 2], cal[i0 - 1], cal[i0], cal[i0 + 20]
    src, s = pick(r.ticker)
    assert src == r.source, (r.ticker, src, r.source)
    p_m1, p0, p20 = px(s, d_m1), px(s, d0), px(s, d20)
    q_m1, q0, q20 = px(QQQ, d_m1), px(QQQ, d0), px(QQQ, d20)
    if not all(np.isfinite([p_m1, p20, q_m1, q20])):
        dropped.append({"ticker": r.ticker, "eff_date": str(eff.date()), "why": "missing/NaN/non-positive price at entry or exit"})
        continue
    ret, qret = p20 / p_m1 - 1, q20 / q_m1 - 1
    ret0 = p20 / p0 - 1 if np.isfinite(p0) else np.nan
    qret0 = q20 / q0 - 1 if np.isfinite(q0) else np.nan
    rows.append(dict(ticker=r.ticker, type=r.type, listing=r.listing, ann_date=r.ann_date, eff_date=eff, i0=i0,
                     entry=d_m1, exit=d20, d_m2=d_m2, source=src, p_entry=p_m1, p_day0=p0, p_exit=p20,
                     ret=ret, qqq_ret=qret, ar=ret - qret, ret_d0=ret0, qqq_ret_d0=qret0, ar_d0=ret0 - qret0,
                     vix_m2=float(VIX.get(d_m2, np.nan)), ipo_listed=r.ticker in IPO_LISTED))
E = pd.DataFrame(rows)
# data-quality check only (does not change any registered number): adj_close vs close returns, SPY context
SPY_ = ser(core, "SPY")
QQQc = ser(core, "QQQ", "close")
dq = []
for j, r in E.iterrows():
    s_close = ser(SRC[r.source], r.ticker, "close")
    rc = px(s_close, r.exit) / px(s_close, r.entry) - 1
    qc = px(QQQc, r.exit) / px(QQQc, r.entry) - 1
    E.loc[j, "ret_closecol"] = rc
    E.loc[j, "spy_ret"] = px(SPY_, r.exit) / px(SPY_, r.entry) - 1
    if abs(rc - r.ret) > 0.02 or abs(qc - r.qqq_ret) > 0.02:
        dq.append({"ticker": r.ticker, "ret_adj": r.ret, "ret_close": rc, "qqq_adj": r.qqq_ret, "qqq_close": qc})
data_quality = {"adj_vs_close_return_gaps_over_2pp": dq,
                "max_abs_gap_stock": float((E.ret_closecol - E.ret).abs().max()),
                "corr_qqq_spy_window_returns": float(np.corrcoef(E.qqq_ret, E.spy_ret)[0, 1])}
E["regime"] = np.where(E.vix_m2 < 20, "calm", "volatile")
E["ep5"] = C.nonchain_episodes(E.i0.to_numpy(), 5)
E["ep21"] = C.nonchain_episodes(E.i0.to_numpy(), 21)
src_counts = E.source.value_counts().to_dict()


def etest(df, col, k=5, vix=None, label=""):
    d = df.reset_index(drop=True)
    return C.episode_test(d[col], d["i0"], d["eff_date"], SIGN, k=k,
                          entry_vix=(d[vix] if vix else None), label=label)


def brief(o):
    keys = ["label", "n_events", "n_episodes", "mean", "median", "t", "p_one", "frac_against", "p_sign_one",
            "p_wcb_one", "wcb_G", "event_mean", "event_median", "worst", "best", "sd", "se"]
    return {k: o.get(k) for k in keys if k in o}


# ---------------- main registered test ----------------
main = etest(E, "ar", 5, vix="vix_m2", label="T1 main: AR days 0..+20 (close -1 to close +20) vs QQQ, 5-session episodes")
ep_vals = np.array([e["v"] for e in main["episodes"]])
main["share_episodes_negative"] = float(np.mean(ep_vals < 0))
main["share_events_negative_ar"] = float(np.mean(E.ar < 0))

# ---------------- robustness ----------------
rob = {}
# (1) 21-session episodes (no overlapping windows)
rob["r1_episodes_21"] = brief(etest(E, "ar", 21, label="R1: 21-session non-chaining episodes"))
# (2) drop the two episodes most in the predicted direction (lowest episode means)
g = E.groupby("ep5")["ar"].mean().sort_values()
drop_eps = list(g.index[:2])
E2 = E[~E.ep5.isin(drop_eps)]
r2 = brief(etest(E2, "ar", 5, label="R2: without the two most negative episodes"))
r2["dropped_episodes"] = [{"day0": str(E.loc[E.ep5 == e, "eff_date"].iloc[0].date()),
                           "names": E.loc[E.ep5 == e, "ticker"].tolist(), "mean_ar": float(g[e])} for e in drop_eps]
n_neg = int((E.ret < 0).sum()); n_pos = int((E.ret > 0).sum())
r2["raw_return_sign"] = {"n_names": int(len(E)), "n_negative_raw": n_neg, "n_positive_raw": n_pos,
                         "share_negative_raw": n_neg / len(E),
                         "sign_test_p_one_sided_share_gt_half": float(stats.binomtest(n_neg, n_neg + n_pos, 0.5, alternative="greater").pvalue),
                         "mean_raw_return": float(E.ret.mean()), "median_raw_return": float(E.ret.median())}
rob["r2_drop_two_best_episodes"] = r2
# (3) entry at the close of day 0 (days +1..+20), plus spin-off adds entered at their first regular-way close
sp_rows, sp_drop = [], []
for r in adds[adds.type == "spin_off_add"].itertuples():
    eff = pd.Timestamp(r.eff_date)
    i0 = int(cal.searchsorted(eff))
    if i0 + 20 >= len(cal) or cal[i0 + 20] > LAST_DATA:
        continue
    frt = pd.Timestamp(r.first_trade_date) if isinstance(r.first_trade_date, str) else eff
    ient = int(cal.searchsorted(frt))  # first regular-way session
    src, s = pick(r.ticker)
    d_in, d20 = cal[ient], cal[i0 + 20]
    p_in, p20, q_in, q20 = px(s, d_in), px(s, d20), px(QQQ, d_in), px(QQQ, d20)
    if not all(np.isfinite([p_in, p20, q_in, q20])):
        sp_drop.append({"ticker": r.ticker, "why": "missing price at first regular-way close or day +20"})
        continue
    sp_rows.append(dict(ticker=r.ticker, eff_date=eff, i0=i0, entry=d_in, exit=d20, source=src,
                        first_bar_in_source=str(s.index.min().date()), entry_offset_sessions=ient - i0,
                        ret_d0=p20 / p_in - 1, qqq_ret_d0=q20 / q_in - 1, ar_d0=(p20 / p_in - 1) - (q20 / q_in - 1)))
SP = pd.DataFrame(sp_rows)
E3 = pd.concat([E[["ticker", "eff_date", "i0", "ar_d0"]], SP[["ticker", "eff_date", "i0", "ar_d0"]]], ignore_index=True)
E3 = E3.dropna(subset=["ar_d0"]).sort_values("i0", kind="stable")
rob["r3_day0_entry_plus_spinoffs"] = brief(etest(E3, "ar_d0", 5, label="R3: entry close day 0 (+1..+20), spin-off adds included"))
rob["r3_day0_entry_plus_spinoffs"]["spin_off_rows"] = [
    {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in x.items()} for x in sp_rows]
rob["r3_day0_entry_plus_spinoffs"]["spin_off_dropped"] = sp_drop
rob["r3a_day0_entry_registered_names_only"] = brief(etest(E.dropna(subset=["ar_d0"]), "ar_d0", 5,
                                                          label="R3a (decomposition): entry close day 0, 42 registered names only"))
main_sign = np.sign(main["mean"])
flags = {}
for k, v in rob.items():
    m = v.get("mean")
    flags[k] = {"mean": m, "sign_reversal_vs_main": bool(np.sign(m) != main_sign),
                "against_predicted_sign": bool(SIGN * m < 0)}
flags["r2_raw_return_share_negative"] = {"share": r2["raw_return_sign"]["share_negative_raw"],
                                         "against_predicted_majority": bool(r2["raw_return_sign"]["share_negative_raw"] < 0.5)}

# ---------------- descriptive: IPO-listed adds ----------------
ipo = E[E.ipo_listed]
desc = {"ipo_listed_adds": [{"ticker": r.ticker, "eff_date": str(r.eff_date.date()), "ar": r.ar, "ret": r.ret}
                            for r in ipo.itertuples()],
        "ipo_listed_mean_ar": float(ipo.ar.mean()), "ipo_listed_median_ar": float(ipo.ar.median()),
        "ipo_listed_share_negative_ar": float(np.mean(ipo.ar < 0)),
        "non_ipo_mean_ar": float(E.loc[~E.ipo_listed, "ar"].mean()),
        "non_ipo_median_ar": float(E.loc[~E.ipo_listed, "ar"].median()),
        "event_level_naive": {"n": int(len(E)), "mean_ar": float(E.ar.mean()), "median_ar": float(E.ar.median()),
                              "share_negative_ar": float(np.mean(E.ar < 0)),
                              "t_naive_iid": float(E.ar.mean() / (E.ar.std(ddof=1) / math.sqrt(len(E))))},
        "last10_adds_raw_negative": None}
last10 = E.sort_values(["eff_date", "ticker"]).tail(10)
desc["last10_adds_raw_negative"] = {"names": last10.ticker.tolist(), "n_negative_raw": int((last10.ret < 0).sum()),
                                    "n_negative_ar": int((last10.ar < 0).sum()),
                                    "note": "last 10 adds in this sample by day 0 (ties by ticker); raw = stock return close -1 to close +20"}

# ---------------- worst and best events ----------------
Es = E.sort_values("ar")
best_ev = [{"ticker": r.ticker, "eff_date": str(r.eff_date.date()), "ar": r.ar, "ret": r.ret} for r in Es.head(3).itertuples()]
worst_ev = [{"ticker": r.ticker, "eff_date": str(r.eff_date.date()), "ar": r.ar, "ret": r.ret} for r in Es.tail(3).iloc[::-1].itertuples()]

# ---------------- verdict before Holm ----------------
N, t, p = main["n_episodes"], main.get("t", float("nan")), main.get("p_one", float("nan"))
sign_ok = SIGN * main["mean"] > 0
if N >= 12 and p < 0.05:
    verdict = "eligible for 'tested' (raw one-sided p < 0.05 with >= 12 episodes); final label depends on Holm"
elif sign_ok and abs(t) >= 1:
    verdict = "promising (sign matches, |t| >= 1, raw p >= 0.05)"
else:
    verdict = "failed" + (" (wrong sign)" if not sign_ok else " (sign matches but |t| < 1)")

out = {"key": "ndx_add_first_month", "test": "T1", "hypothesis": "mean AR vs QQQ over days 0..+20 < 0",
       "ran_as_registered": True, "deviations": [], "sample_checks": check, "price_source_counts": src_counts,
       "mechanical_drops": dropped, "data_quality": data_quality, "main": main, "robustness": rob, "robustness_flags": flags,
       "descriptive": desc, "best_events_for_hypothesis": best_ev, "worst_events_for_hypothesis": worst_ev,
       "verdict_before_holm": verdict,
       "events": [{k: (str(v.date()) if isinstance(v, pd.Timestamp) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
                   for k, v in r.items()} for r in E.to_dict("records")]}
with open(out_json, "w") as f:
    json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

# ---------------- readable text ----------------
P = lambda x: f"{100 * x:+.2f}%" if x is not None and np.isfinite(x) else "n/a"  # noqa: E731
L = []
L.append("T1 ndx_add_first_month: Nasdaq-100 additions vs QQQ, buy close day -1, sell close day +20 (days 0..+20)")
L.append("Hypothesis: mean abnormal return < 0. Research only; computed by scripts/test_ndx_add_first_month.py")
L.append(f"Sample checks: {check}; price sources {src_counts}; mechanical drops: {dropped or 'none'}")
L.append(f"Data quality (not part of the test): {data_quality}")
L.append("Columns: stock/QQQ = buy-and-hold return close day -1 to close day +20 (adj_close); AR = stock - QQQ; "
         "AR(d0) = robustness 3 entry at close day 0; VIX-2 = ^VIX close day -2; SPY = SPY return same window")
L.append("")
L.append(f"{'#':>2} {'ticker':6} {'type':22} {'day0':10} {'entry(-1)':10} {'exit(+20)':10} {'src':8} "
         f"{'stock':>8} {'QQQ':>8} {'AR':>8} {'AR(d0)':>8} {'SPY':>8} {'VIX-2':>6} {'regime':8} ep5 ep21 ipo")
for j, r in enumerate(E.sort_values(["i0", "ticker"]).itertuples(), 1):
    L.append(f"{j:>2} {r.ticker:6} {r.type[:22]:22} {r.eff_date.date()!s:10} {r.entry.date()!s:10} {r.exit.date()!s:10} "
             f"{r.source:8} {P(r.ret):>8} {P(r.qqq_ret):>8} {P(r.ar):>8} {P(r.ar_d0):>8} {P(r.spy_ret):>8} {r.vix_m2:6.2f} {r.regime:8} "
             f"{r.ep5:>3} {r.ep21:>4} {'Y' if r.ipo_listed else ''}")
L.append("")
L.append("Episodes (5-session, non-chaining; value = mean AR of its names):")
for e in main["episodes"]:
    L.append(f"  {e['d']}  n={e['n']}  {P(e['v'])}")
L.append("")
L.append(f"MAIN: events {main['n_events']}, episodes {N}; episode mean {P(main['mean'])}, median {P(main['median'])}; "
         f"t {t:.3f} (df {N - 1}); one-sided p (mean<0) {p:.4f}")
L.append(f"  share of episodes negative {main['share_episodes_negative']:.3f}; share against {main['frac_against']:.3f}; "
         f"sign test p {main['p_sign_one']:.4f}; wild cluster bootstrap p {main['p_wcb_one']:.4f} (G={main['wcb_G']})")
L.append(f"  event-level mean {P(main['event_mean'])}, median {P(main['event_median'])}, share of names with AR<0 "
         f"{main['share_events_negative_ar']:.3f}")
cm = main.get("calm_minus_volatile", {})
L.append(f"  calm (VIX day -2 < 20): {main['calm']}; volatile: {main['volatile']}; calm-volatile diff "
         f"{P(cm.get('diff'))} Welch t {cm.get('t', float('nan')):.3f}; regime consistent {main.get('regime_consistent')}")
L.append("")
for k, v in rob.items():
    L.append(f"{k}: events {v['n_events']}, episodes {v['n_episodes']}, mean {P(v['mean'])}, median {P(v['median'])}, "
             f"t {v.get('t', float('nan')):.3f}, p one-sided {v.get('p_one', float('nan')):.4f}; flags {flags[k]}")
L.append(f"  R2 dropped episodes: {r2['dropped_episodes']}")
L.append(f"  R2 raw-return sign: {r2['raw_return_sign']}")
L.append(f"  R3 spin-off rows: {rob['r3_day0_entry_plus_spinoffs']['spin_off_rows']}")
L.append("")
L.append(f"Descriptive, IPO-listed adds: mean AR {P(desc['ipo_listed_mean_ar'])}, median {P(desc['ipo_listed_median_ar'])}, "
         f"share AR<0 {desc['ipo_listed_share_negative_ar']:.3f}; non-IPO mean {P(desc['non_ipo_mean_ar'])}")
for x in desc["ipo_listed_adds"]:
    L.append(f"  {x['ticker']:5} {x['eff_date']}  AR {P(x['ar'])}  raw {P(x['ret'])}")
L.append(f"Last 10 adds in sample: {desc['last10_adds_raw_negative']}")
L.append(f"Best events for the hypothesis (most negative AR): {best_ev}")
L.append(f"Worst events for the hypothesis (most positive AR): {worst_ev}")
L.append("")
L.append(f"VERDICT BEFORE HOLM: {verdict}")
with open(out_txt, "w") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L))
