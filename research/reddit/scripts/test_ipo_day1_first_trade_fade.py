"""T2 `ipo_day1_first_trade_fade` exactly as pre-registered in work_as/PREREG.md section 4 (research only; no orders).

Hypothesis: mean AR < 0, AR = (session-1 close / session-1 open - 1) - (QQQ close / QQQ open - 1), same session.
On a listing's first session the daily open is the first trade. Episodes: common.nonchain_episodes (k = 5) on the
first trade date; statistic via common.episode_test (episode mean, t with N-1 df, one-sided p for mean < 0, median,
sign test, month-clustered wild bootstrap, calm/volatile split on the ^VIX close of the session before day one).

Usage (python -I):
  test_ipo_day1_first_trade_fade.py CORE NDX_LETF SPX IPO_PANEL MISSING_YF IPOS_CSV SAMPLE_CSV ANALYSIS_DIR OUT_JSON OUT_TXT
"""
import sys

sys.dont_write_bytecode = True  # importing common/research.single.events must not write caches into the repo

import json
import math

import numpy as np
import pandas as pd
from scipy import stats

(core_p, ndx_p, spx_p, ipo_p, yf_p, ipos_csv, sample_csv, analysis_dir, out_json, out_txt) = sys.argv[1:11]
sys.path.insert(0, analysis_dir)
import common  # noqa: E402  (read-only helpers; common.save() is never called)

KEY = "ipo_day1_first_trade_fade"
SIGN = -1  # predicted: mean AR < 0
K = 5      # non-chaining 5-session episodes
D0, D1 = pd.Timestamp("2022-01-13"), pd.Timestamp("2026-07-30")
REG_PRIMARY = ("TPG ARM BIRK KSPI AS VIK LINE SARO VG SAIL CRWV CRCL NIQ FIG BLSH BETA MDLN FPS MAIR ARXS XE FRVO "
               "CBRS BXDC QNT SPCX BSP SKHY CSQR JMKE").split()
REG_NO_BAR = ["CRBG", "KVUE", "KLAR", "INIO"]
REG_N_EP, REG_N_COMB, REG_N_EP_COMB = 26, 71, 41
deviations = []
notes = []

# ---------------------------------------------------------------- prices: one source per name, registered priority
SRC = [("ndx_letf", ndx_p), ("spx", spx_p), ("ipo", ipo_p), ("core", core_p), ("yf", yf_p)]
KEEP = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
frames = {}
for name, p in SRC:
    d = pd.read_parquet(p)[KEEP].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["ticker"] = d["ticker"].astype(str)
    frames[name] = d
src_of = {}
for name, _ in SRC:
    for t in frames[name]["ticker"].unique():
        src_of.setdefault(t, name)


def bars(t):
    s = src_of.get(t)
    if s is None:
        return None, None, 0
    d = frames[s]
    d = d[d["ticker"] == t].sort_values("date")
    ndup = int(d.duplicated("date").sum())
    d = d.drop_duplicates("date", keep="first").set_index("date")
    return s, d, ndup


core = frames["core"]
cal = pd.DatetimeIndex(sorted(core.loc[core["ticker"] == "SPY", "date"].unique()))
qsrc, Q, _ = bars("QQQ")
vsrc, V, _ = bars("^VIX")
notes.append(f"QQQ bars from source '{qsrc}', ^VIX from '{vsrc}'; calendar = SPY sessions in core "
             f"({cal[0].date()} to {cal[-1].date()}, {len(cal)} sessions).")
# cross-check QQQ in every source that carries it (same-session open/close should agree)
for name, _ in SRC:
    d = frames[name]
    if name != qsrc and (d["ticker"] == "QQQ").any():
        q2 = d[d["ticker"] == "QQQ"].drop_duplicates("date").set_index("date")
        j = Q[["open", "close"]].join(q2[["open", "close"]], rsuffix="_b", how="inner")
        if len(j):
            rel = ((j["close"] / j["open"]) / (j["close_b"] / j["open_b"]) - 1).abs().max()
            notes.append(f"QQQ cross-check vs '{name}': {len(j)} common sessions, max |diff| of close/open ratio {rel:.2e}.")


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


# ---------------------------------------------------------------- per-event rows (dates and bars; returns below)
ipo = pd.read_csv(ipos_csv)
ipo["ftd"] = pd.to_datetime(ipo["first_trade_date"]).dt.normalize()


def event_row(r):
    s, B, ndup = bars(r.ticker)
    ftd = r.ftd
    i0 = int(cal.searchsorted(ftd))
    row = {"ticker": r.ticker, "tier": r.tier, "ftd": ftd, "first_trade_date": str(ftd.date()),
           "proceeds_base": fnum(r.gross_proceeds_base_usd), "offer": fnum(r.offer_price), "source": s or "none",
           "dup_bars_in_source": ndup, "i0": i0, "ftd_is_session": bool(i0 < len(cal) and cal[i0] == ftd)}
    has = B is not None and ftd in B.index
    row["has_session1"] = bool(has)
    row["first_bar_in_source"] = str(B.index.min().date()) if B is not None and len(B) else ""
    for c in ("open", "high", "low", "close", "volume"):
        row[c + "1"] = fnum(B.loc[ftd, c]) if has else float("nan")
    row["qqq_open"] = fnum(Q.loc[ftd, "open"]) if ftd in Q.index else float("nan")
    row["qqq_close"] = fnum(Q.loc[ftd, "close"]) if ftd in Q.index else float("nan")
    prev = cal[i0 - 1] if i0 >= 1 else None
    row["vix_prev_date"] = str(prev.date()) if prev is not None else ""
    row["vix_prev"] = fnum(V.loc[prev, "close"]) if prev is not None and prev in V.index else float("nan")
    px = [row["open1"], row["close1"], row["qqq_open"], row["qqq_close"]]
    row["price_ok"] = bool(has and all(np.isfinite(v) and v > 0 for v in px))
    nan = float("nan")
    if row["price_ok"]:
        row["raw"] = row["close1"] / row["open1"] - 1
        row["qqq_oc"] = row["qqq_close"] / row["qqq_open"] - 1
        row["ar"] = row["raw"] - row["qqq_oc"]
    else:
        row["raw"] = row["qqq_oc"] = row["ar"] = nan
    ok_off = has and np.isfinite(row["offer"]) and row["offer"] > 0
    row["open_over_offer"] = row["open1"] / row["offer"] if ok_off else nan
    row["offer_to_close"] = row["close1"] / row["offer"] - 1 if ok_off else nan
    # bar-quality screen (robustness 3): open == offer exactly, open outside [low, high], or zero volume
    o, h, lo, v = row["open1"], row["high1"], row["low1"], row["volume1"]
    row["flag_open_eq_offer"] = bool(has and ok_off and abs(o - row["offer"]) < 1e-6)
    row["flag_open_outside_hl"] = bool(has and np.isfinite(h) and np.isfinite(lo)
                                       and (o > h * (1 + 1e-9) or o < lo * (1 - 1e-9)))
    row["flag_zero_volume"] = bool(has and np.isfinite(v) and v == 0)
    row["flag_volume_missing"] = bool(has and not np.isfinite(v))
    row["bar_screen_pass"] = bool(has and not (row["flag_open_eq_offer"] or row["flag_open_outside_hl"]
                                               or row["flag_zero_volume"]))
    return row


rows = [event_row(r) for r in ipo.itertuples()]
EV = pd.DataFrame(rows)
EV["regime"] = np.where(EV["vix_prev"] < 20, "calm", np.where(EV["vix_prev"] >= 20, "volatile", "n/a"))

# ---------------------------------------------------------------- sample construction and checks vs registration
in_window = (EV["ftd"] >= D0) & (EV["ftd"] <= D1)
prim_all = EV[(EV["tier"] == "primary") & in_window]
no_bar = prim_all.loc[~prim_all["has_session1"], "ticker"].tolist()
prim = prim_all[prim_all["has_session1"]].copy()
if sorted(no_bar) != sorted(REG_NO_BAR):
    deviations.append(f"No-bar exclusions differ from registration: found {no_bar}, registered {REG_NO_BAR}.")
if sorted(prim["ticker"]) != sorted(REG_PRIMARY):
    deviations.append(f"Primary sample differs from registration: extra {sorted(set(prim.ticker) - set(REG_PRIMARY))}, "
                      f"missing {sorted(set(REG_PRIMARY) - set(prim.ticker))}.")
outside = EV[(EV["tier"] == "primary") & ~in_window]["ticker"].tolist()
if outside:
    notes.append(f"Primary rows outside the first-trade window (not in sample): {outside}.")
reg = pd.read_csv(sample_csv)
regp = reg[(reg["tier"] == "primary") & reg["has_session1"]]
mism = []
for r in regp.itertuples():
    m = prim[prim["ticker"] == r.ticker]
    if m.empty or int(m["i0"].iloc[0]) != int(r.i0) or m["source"].iloc[0] != r.source:
        mism.append(r.ticker)
if mism:
    deviations.append(f"Rows whose i0/source differ from results/t23_ipo_sample.csv: {mism}.")
if not prim["ftd_is_session"].all():
    deviations.append(f"first_trade_date not an SPY session: {prim.loc[~prim.ftd_is_session, 'ticker'].tolist()}.")
dropped_mech = prim.loc[~prim["price_ok"], "ticker"].tolist()
if dropped_mech:
    deviations.append(f"Mechanical drops (missing/NaN/non-positive price at entry or exit): {dropped_mech}.")
pre_bars = prim.loc[prim["first_bar_in_source"] < prim["first_trade_date"], "ticker"].tolist()
if pre_bars:
    notes.append(f"Names whose source has bars before first_trade_date (session-1 bar still used as registered): {pre_bars}.")
if (prim["dup_bars_in_source"] > 0).any():
    notes.append("Duplicate (ticker, date) bars dropped keep-first: "
                 + str(prim.loc[prim.dup_bars_in_source > 0, ["ticker", "dup_bars_in_source"]].values.tolist()))
vmiss = prim.loc[prim["flag_volume_missing"], "ticker"].tolist()
if vmiss:
    notes.append(f"Session-1 volume missing (NaN) for {vmiss}; the registered screen drops zero volume only, so these pass it.")


# ---------------------------------------------------------------- tests
def run(df, col, label):
    d = df[df["price_ok"]].dropna(subset=[col]).sort_values(["i0", "ticker"]).reset_index(drop=True)
    res = common.episode_test(d[col], d["i0"], d["ftd"], SIGN, k=K, entry_vix=d["vix_prev"], label=label)
    y = d[col].to_numpy(float)
    eps = np.array([e["v"] for e in res.get("episodes", [])], float)
    res["share_events_claimed"] = float(np.mean(SIGN * y > 0)) if len(y) else float("nan")
    res["share_episodes_claimed"] = float(np.mean(SIGN * eps > 0)) if len(eps) else float("nan")
    res["tickers"] = d["ticker"].tolist()
    return res, d


main, MD = run(prim, "ar", "T2 primary: AR first trade to session-1 close vs QQQ open-to-close")
MD["episode"] = common.nonchain_episodes(MD["i0"].to_numpy(), K)
if main["n_episodes"] != REG_N_EP or main["n_events"] != len(REG_PRIMARY):
    deviations.append(f"Main test has {main['n_events']} events / {main['n_episodes']} episodes "
                      f"(registered {len(REG_PRIMARY)} / {REG_N_EP}).")

rob = {}
rob["r1_raw_no_qqq"], _ = run(prim, "raw", "R1 primary: raw first-trade-to-close return (no QQQ adjustment)")
comb_all = EV[EV["tier"].isin(["primary", "secondary"]) & in_window]
comb = comb_all[comb_all["has_session1"]].copy()
rob["r2_primary_plus_secondary"], CD = run(comb, "ar", "R2 primary + secondary ($500M+): AR")
rob["r2_primary_plus_secondary"]["excluded_no_bar"] = comb_all.loc[~comb_all["has_session1"], "ticker"].tolist()
sec_out = EV[(EV["tier"] == "secondary") & ~in_window]["ticker"].tolist()
rob["r2_primary_plus_secondary"]["secondary_outside_window"] = sec_out
if rob["r2_primary_plus_secondary"]["n_events"] != REG_N_COMB or rob["r2_primary_plus_secondary"]["n_episodes"] != REG_N_EP_COMB:
    deviations.append(f"R2 has {rob['r2_primary_plus_secondary']['n_events']} events / "
                      f"{rob['r2_primary_plus_secondary']['n_episodes']} episodes (registered {REG_N_COMB} / {REG_N_EP_COMB}).")
scr = prim[prim["bar_screen_pass"]].copy()
rob["r3_bar_quality_screen"], _ = run(scr, "ar", "R3 primary, bar-quality screen passed: AR")
rob["r3_bar_quality_screen"]["dropped"] = {
    t: [k for k in ("flag_open_eq_offer", "flag_open_outside_hl", "flag_zero_volume") if bool(prim.set_index("ticker").loc[t, k])]
    for t in prim.loc[~prim["bar_screen_pass"], "ticker"]}
for k, r in rob.items():
    r["sign_reversal_vs_main"] = bool(np.sign(r.get("mean", np.nan)) != np.sign(main["mean"]))


# ---------------------------------------------------------------- descriptive only
def desc(x):
    x = pd.Series(x, dtype=float).dropna()
    o = {"n": int(len(x))}
    if len(x):
        o.update(mean=float(x.mean()), median=float(x.median()))
    if len(x) >= 2 and x.std(ddof=1) > 0:
        o["t_event"] = float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))
    return o


descr = {}
for nm, base in (("primary", prim), ("primary_plus_secondary", comb)):
    ok = base[base["price_ok"] & base["open_over_offer"].between(0.5, 3)]
    o = desc(ok["offer_to_close"])
    o["share_close_below_offer"] = float((ok["close1"] < ok["offer"]).mean()) if len(ok) else float("nan")
    o["n_close_below_offer"] = int((ok["close1"] < ok["offer"]).sum())
    o["share_close_at_offer"] = float(np.isclose(ok["close1"], ok["offer"], rtol=0, atol=1e-6).mean()) if len(ok) else float("nan")
    o["excluded_split_check"] = base.loc[base["price_ok"] & ~base["open_over_offer"].between(0.5, 3), "ticker"].tolist()
    o["mean_open_over_offer_minus_1"] = float((ok["open_over_offer"] - 1).mean()) if len(ok) else float("nan")
    o["median_open_over_offer_minus_1"] = float((ok["open_over_offer"] - 1).median()) if len(ok) else float("nan")
    descr["offer_to_first_close_" + nm] = o
big = MD[MD["proceeds_base"] >= 2e9]
small = MD[MD["proceeds_base"] < 2e9]
split = {"ge_2B": desc(big["ar"]), "lt_2B": desc(small["ar"]),
         "ge_2B_tickers": big["ticker"].tolist()}
if len(big) >= 2 and len(small) >= 2:
    tt = stats.ttest_ind(big["ar"], small["ar"], equal_var=False)
    split["welch_t_ge_minus_lt_event"] = float(tt.statistic)
eb, _ = run(prim[prim["proceeds_base"] >= 2e9], "ar", "AR, base proceeds >= $2B")
es, _ = run(prim[prim["proceeds_base"] < 2e9], "ar", "AR, base proceeds < $2B")
split["ge_2B_episode"] = {k: eb.get(k) for k in ("n_events", "n_episodes", "mean", "median", "t", "p_one")}
split["lt_2B_episode"] = {k: es.get(k) for k in ("n_events", "n_episodes", "mean", "median", "t", "p_one")}
okb = MD[MD["open_over_offer"].between(0.5, 3)]
split["offer_to_close_ge_2B"] = desc(okb.loc[okb["proceeds_base"] >= 2e9, "offer_to_close"])
split["offer_to_close_lt_2B"] = desc(okb.loc[okb["proceeds_base"] < 2e9, "offer_to_close"])
descr["proceeds_split_2B"] = split

# ANT (tier 'subject'), reported separately
ant = EV[EV["tier"] == "subject"]
ant_out = {}
if len(ant):
    a = ant.iloc[0]
    ant_out = {k: (a[k] if not isinstance(a[k], (np.floating, float)) else float(a[k])) for k in
               ("ticker", "first_trade_date", "source", "offer", "open1", "high1", "low1", "close1", "volume1",
                "qqq_open", "qqq_close", "raw", "qqq_oc", "ar", "open_over_offer", "offer_to_close", "vix_prev",
                "vix_prev_date", "regime", "bar_screen_pass", "has_session1")}
    if np.isfinite(ant_out.get("ar", float("nan"))):
        ant_out["pct_of_primary_events_with_lower_ar"] = float((MD["ar"] < a["ar"]).mean())

# ---------------------------------------------------------------- verdict before Holm (orchestrator applies Holm)
n_ep, t, p = main["n_episodes"], main.get("t", float("nan")), main.get("p_one", float("nan"))
sign_ok = bool(np.isfinite(t) and SIGN * t > 0)
if n_ep >= 12 and np.isfinite(p) and p < 0.05:
    verdict = ("passes 5% one-sided before Holm: 'tested' if it survives Holm across T1-T3, "
               + ("else 'promising' (sign matches, |t| >= 1)" if sign_ok and abs(t) >= 1 else "else 'failed'"))
elif sign_ok and abs(t) >= 1:
    verdict = "promising (sign matches, |t| >= 1, p >= 0.05; cannot pass Holm)"
else:
    verdict = "failed (" + ("wrong sign" if not sign_ok else "|t| < 1") + ")"
flags = [k for k, r in rob.items() if r["sign_reversal_vs_main"]]

# ---------------------------------------------------------------- outputs
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


ev_cols = ["ticker", "tier", "first_trade_date", "proceeds_base", "offer", "source", "open1", "high1", "low1", "close1",
           "volume1", "qqq_open", "qqq_close", "raw", "qqq_oc", "ar", "open_over_offer", "offer_to_close", "vix_prev_date",
           "vix_prev", "regime", "flag_open_eq_offer", "flag_open_outside_hl", "flag_zero_volume", "bar_screen_pass",
           "first_bar_in_source", "i0"]
prim_tab = MD[ev_cols + ["episode"]].to_dict("records")
sec_tab = CD[CD["tier"] == "secondary"][ev_cols].to_dict("records")
worst = MD.sort_values("ar", ascending=False).head(3)[["ticker", "first_trade_date", "ar"]].to_dict("records")
best = MD.sort_values("ar", ascending=True).head(3)[["ticker", "first_trade_date", "ar"]].to_dict("records")
out = {"key": KEY, "prereg": "work_as/PREREG.md section 4", "sign_predicted": SIGN, "k_episode": K,
       "ran_as_registered": not deviations, "deviations": deviations, "notes": notes,
       "main": main, "robustness": rob, "descriptive": descr, "ant_subject": ant_out,
       "worst_events_against": worst, "best_events_for": best,
       "verdict_before_holm": verdict, "robustness_sign_reversals": flags,
       "events_primary": prim_tab, "events_secondary": sec_tab}
with open(out_json, "w") as f:
    json.dump(clean(out), f, indent=1)


def pc(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:+.{nd}f}%"


def fx(x, nd=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def summ(r):
    s = (f"events {r['n_events']}, episodes {r['n_episodes']}, episode mean {pc(r.get('mean'))}, median {pc(r.get('median'))}, "
         f"t {fx(r.get('t'), 2)}, one-sided p {fx(r.get('p_one'), 4)}, sign-test p {fx(r.get('p_sign_one'), 4)}, "
         f"wild bootstrap p {fx(r.get('p_wcb_one'), 4)} (G={r.get('wcb_G')}); share in claimed direction: events "
         f"{fx(r.get('share_events_claimed'), 3)}, episodes {fx(r.get('share_episodes_claimed'), 3)}; event mean "
         f"{pc(r.get('event_mean'))}, event median {pc(r.get('event_median'))}")
    return s


def reg_line(r):
    c, v = r.get("calm", {}), r.get("volatile", {})
    s = (f"calm (VIX<20) {c.get('n', 0)} ep mean {pc(c.get('mean'))} t {fx(c.get('t'), 2)}; volatile {v.get('n', 0)} ep "
         f"mean {pc(v.get('mean'))} t {fx(v.get('t'), 2)}")
    if "calm_minus_volatile" in r:
        s += f"; calm-minus-volatile {pc(r['calm_minus_volatile']['diff'])}, Welch t {fx(r['calm_minus_volatile']['t'], 2)}"
    return s


L = [f"T2 {KEY} (pre-registered, work_as/PREREG.md section 4). Research only.",
     "AR = (session-1 close / session-1 open - 1) - (QQQ close / QQQ open - 1), same session; predicted mean AR < 0.",
     f"Ran as registered: {not deviations}." + ("" if not deviations else " Deviations: " + " | ".join(deviations)), "",
     "MAIN (primary tier, $1B+ base proceeds):", "  " + summ(main), "  Regime: " + reg_line(main),
     f"  Verdict before Holm: {verdict}", ""]
L.append("ROBUSTNESS (do not change the label; sign reversals flagged):")
for k, r in rob.items():
    L.append(f"  {r['label']}: " + summ(r) + ("  [SIGN REVERSAL]" if r["sign_reversal_vs_main"] else ""))
    L.append("     Regime: " + reg_line(r))
L.append(f"  R2 excluded for no first-trade bar: {rob['r2_primary_plus_secondary']['excluded_no_bar']}")
L.append(f"  R3 dropped by bar screen: {rob['r3_bar_quality_screen']['dropped']}")
L.append("")
L.append("DESCRIPTIVE ONLY:")
for nm in ("primary", "primary_plus_secondary"):
    o = descr["offer_to_first_close_" + nm]
    L.append(f"  Offer -> first close ({nm}, open/offer in [0.5, 3]): n {o['n']}, mean {pc(o.get('mean'))}, median "
             f"{pc(o.get('median'))}, closing below offer {o['n_close_below_offer']}/{o['n']} ({fx(o['share_close_below_offer'], 3)}); "
             f"mean first-trade pop (open/offer-1) {pc(o['mean_open_over_offer_minus_1'])}, median "
             f"{pc(o['median_open_over_offer_minus_1'])}; excluded by split check {o['excluded_split_check']}")
sp = descr["proceeds_split_2B"]
L.append(f"  AR by base proceeds: >= $2B {sp['ge_2B_episode']} | < $2B {sp['lt_2B_episode']}; event Welch t (>= minus <) "
         f"{fx(sp.get('welch_t_ge_minus_lt_event'), 2)}; >= $2B names {sp['ge_2B_tickers']}")
L.append(f"  Offer -> first close by proceeds: >= $2B {sp['offer_to_close_ge_2B']} | < $2B {sp['offer_to_close_lt_2B']}")
L.append("")
if ant_out:
    L.append(f"ANT (subject, excluded): first trade {ant_out['first_trade_date']} source {ant_out['source']} offer {ant_out['offer']} "
             f"open {fx(ant_out['open1'], 2)} close {fx(ant_out['close1'], 2)} raw {pc(ant_out['raw'])} QQQ {pc(ant_out['qqq_oc'])} "
             f"AR {pc(ant_out['ar'])} offer->close {pc(ant_out['offer_to_close'])} VIX prev {fx(ant_out['vix_prev'], 2)} "
             f"({ant_out['regime']}); share of primary events with lower AR {fx(ant_out.get('pct_of_primary_events_with_lower_ar'), 3)}")
    L.append("")
L.append("WORST (most against: highest AR): " + "; ".join(f"{w['ticker']} {w['first_trade_date']} {pc(w['ar'])}" for w in worst))
L.append("BEST (most for: lowest AR): " + "; ".join(f"{w['ticker']} {w['first_trade_date']} {pc(w['ar'])}" for w in best))
L.append(f"Episode-level worst/best: {pc(main.get('worst'))} / {pc(main.get('best'))}")
L.append("")
hdr = (f"{'tkr':6}{'tier':5}{'first_trade':12}{'base$B':>7}{'offer':>8}{'open1':>9}{'high1':>9}{'low1':>9}{'close1':>9}"
       f"{'vol1(M)':>9}{'open/off':>9}{'raw':>9}{'QQQ':>8}{'AR':>9}{'off>cls':>9}{'VIXprev':>8}{'regime':>9}{'ep':>4}{'screen':>8}  src")


def tab_lines(recs, with_ep):
    out_l = [hdr]
    for r in recs:
        fl = "".join(c for c, k in (("O", "flag_open_eq_offer"), ("H", "flag_open_outside_hl"), ("V", "flag_zero_volume")) if r[k])
        out_l.append(f"{r['ticker']:6}{r['tier'][:4]:5}{r['first_trade_date']:12}{r['proceeds_base'] / 1e9:7.2f}{r['offer']:8.2f}"
                     f"{r['open1']:9.2f}{r['high1']:9.2f}{r['low1']:9.2f}{r['close1']:9.2f}{r['volume1'] / 1e6:9.2f}"
                     f"{r['open_over_offer']:9.3f}{pc(r['raw']):>9}{pc(r['qqq_oc']):>8}{pc(r['ar']):>9}{pc(r['offer_to_close']):>9}"
                     f"{r['vix_prev']:8.2f}{r['regime']:>9}{(str(r['episode']) if with_ep else '-'):>4}"
                     f"{('pass' if r['bar_screen_pass'] else 'drop:' + fl):>8}  {r['source']}")
    return out_l


L.append("PER-EVENT TABLE, primary sample (screen flags: O open==offer, H open outside high-low, V zero volume):")
L += tab_lines(prim_tab, True)
L.append("")
L.append("Per-episode values (main): " + "; ".join(f"{e['d']} n={e['n']} {pc(e['v'])}" for e in main["episodes"]))
L.append("")
L.append("PER-EVENT TABLE, secondary tier (R2 only):")
L += tab_lines(sec_tab, False)
L.append("")
L.append("Notes: " + " | ".join(notes))
with open(out_txt, "w") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L[:40]))
