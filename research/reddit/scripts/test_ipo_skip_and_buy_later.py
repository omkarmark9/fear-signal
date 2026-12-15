"""T3 `ipo_skip_and_buy_later` exactly as pre-registered in work_as/PREREG.md section 5 (research only; no orders).

Hypothesis: mean AR < 0 from the session-1 close to the session-21 close, where
AR = (adj_close[s21] / adj_close[s1] - 1) - (QQQ adj_close[s21] / QQQ adj_close[s1] - 1), same closes.
Session 1 = first_trade_date (panel/ipos.csv); session 21 = the 20th SPY session after it (20 sessions held).
Sample: the 30 primary IPOs of T2 (first trade 2022-01-13 .. 2026-07-30, ANT excluded). Episodes: common.nonchain_episodes
(k = 5) on the first trade date; statistic via common.episode_test (episode mean, t with N-1 df, one-sided p for
mean < 0, median, sign test, month-clustered wild bootstrap, calm/volatile split on the ^VIX close of the session
before the first trade date).
Robustness: (1) 60-session horizon (s1 close -> s61 close); (2a) + secondary tier, (2b) primary without 2026 IPOs;
(3a) 20-session non-chaining episodes, (3b) leave out the two episodes most in the predicted direction.

Usage (python -I):
  test_ipo_skip_and_buy_later.py CORE NDX_LETF SPX IPO_PANEL MISSING_YF IPOS_CSV SAMPLE_CSV ANALYSIS_DIR OUT_JSON OUT_TXT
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

KEY = "ipo_skip_and_buy_later"
SIGN = -1  # predicted: mean AR < 0
K = 5      # non-chaining 5-session episodes (main)
H, H_LONG = 20, 60  # session 1 -> session 21 (20 sessions held); robustness: session 1 -> session 61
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
# cross-check QQQ adj_close 20-session returns in every other source that carries QQQ
for name, _ in SRC:
    d = frames[name]
    if name != qsrc and (d["ticker"] == "QQQ").any():
        q2 = d[d["ticker"] == "QQQ"].drop_duplicates("date").set_index("date")["adj_close"]
        j = pd.concat([Q["adj_close"].rename("a"), q2.rename("b")], axis=1, join="inner").dropna()
        if len(j) > H:
            ra, rb = j["a"].pct_change(H), j["b"].pct_change(H)
            notes.append(f"QQQ cross-check vs '{name}': {len(j)} common sessions, max |diff| of 20-bar adj_close "
                         f"returns {float((ra - rb).abs().max()):.2e}.")


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return x


def pos(x):
    return bool(np.isfinite(x) and x > 0)


# ---------------------------------------------------------------- per-event rows
ipo = pd.read_csv(ipos_csv)
ipo["ftd"] = pd.to_datetime(ipo["first_trade_date"]).dt.normalize()
nan = float("nan")


def event_row(r):
    s, B, ndup = bars(r.ticker)
    ftd = r.ftd
    i0 = int(cal.searchsorted(ftd))
    row = {"ticker": r.ticker, "tier": r.tier, "ftd": ftd, "first_trade_date": str(ftd.date()),
           "proceeds_base": fnum(r.gross_proceeds_base_usd), "offer": fnum(r.offer_price), "source": s or "none",
           "dup_bars_in_source": ndup, "i0": i0, "ftd_is_session": bool(i0 < len(cal) and cal[i0] == ftd)}
    has1 = B is not None and ftd in B.index
    row["has_session1"] = bool(has1)
    row["first_bar_in_source"] = str(B.index.min().date()) if B is not None and len(B) else ""
    row["adj1"] = fnum(B.loc[ftd, "adj_close"]) if has1 else nan
    row["close1"] = fnum(B.loc[ftd, "close"]) if has1 else nan
    row["q1"] = fnum(Q.loc[ftd, "adj_close"]) if ftd in Q.index else nan
    prev = cal[i0 - 1] if i0 >= 1 else None
    row["vix_prev_date"] = str(prev.date()) if prev is not None else ""
    row["vix_prev"] = fnum(V.loc[prev, "close"]) if prev is not None and prev in V.index else nan
    for h, tag in ((H, "21"), (H_LONG, "61")):
        ix = cal[i0 + h] if i0 + h < len(cal) else None
        row["date" + tag] = str(ix.date()) if ix is not None else ""
        hasx = has1 and ix is not None and ix in B.index
        row["has_s" + tag] = bool(hasx)
        row["adj" + tag] = fnum(B.loc[ix, "adj_close"]) if hasx else nan
        row["close" + tag] = fnum(B.loc[ix, "close"]) if hasx else nan
        row["q" + tag] = fnum(Q.loc[ix, "adj_close"]) if ix is not None and ix in Q.index else nan
        # bars present in the source strictly after session 1 up to and including the exit session (expect h)
        row["nbars_" + tag] = int(((B.index > ftd) & (B.index <= ix)).sum()) if hasx else 0
        ok = has1 and all(pos(row[c]) for c in ("adj1", "q1", "adj" + tag, "q" + tag))
        row["ok" + tag] = bool(ok)
        if ok:
            row["raw" + tag] = row["adj" + tag] / row["adj1"] - 1
            row["qqq" + tag] = row["q" + tag] / row["q1"] - 1
            row["ar" + tag] = row["raw" + tag] - row["qqq" + tag]
            # split/dividend drift between adj_close and close over the window (0 when no corporate action)
            row["adj_vs_close_drift" + tag] = ((row["adj" + tag] / row["adj1"]) / (row["close" + tag] / row["close1"]) - 1
                                               if pos(row["close1"]) and pos(row["close" + tag]) else nan)
        else:
            row["raw" + tag] = row["qqq" + tag] = row["ar" + tag] = row["adj_vs_close_drift" + tag] = nan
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
outside = EV[(EV["tier"] != "subject") & ~in_window]["ticker"].tolist()
if outside:
    notes.append(f"Rows outside the registered first-trade window 2022-01-13..2026-07-30 (not in any sample): {outside}.")
reg = pd.read_csv(sample_csv)
regp = reg[(reg["tier"] == "primary") & reg["has_session1"]]
mism = []
for r in regp.itertuples():
    m = prim[prim["ticker"] == r.ticker]
    if (m.empty or int(m["i0"].iloc[0]) != int(r.i0) or m["source"].iloc[0] != r.source
            or not bool(m["has_s21"].iloc[0]) == bool(r.has_s21) or not bool(m["has_s61"].iloc[0]) == bool(r.has_s61)):
        mism.append(r.ticker)
if mism:
    deviations.append(f"Rows whose i0/source/s21/s61 differ from results/t23_ipo_sample.csv: {mism}.")
if not prim["ftd_is_session"].all():
    deviations.append(f"first_trade_date not an SPY session: {prim.loc[~prim.ftd_is_session, 'ticker'].tolist()}.")
drop21 = prim.loc[~prim["ok21"], "ticker"].tolist()
if drop21:
    deviations.append(f"Mechanical drops, main window (missing/NaN/non-positive adj_close at entry or exit): {drop21}.")
drop61 = prim.loc[~prim["ok61"], "ticker"].tolist()
if drop61:
    notes.append(f"Mechanical drops, 60-session window: {drop61}.")
gaps = prim.loc[prim["ok21"] & (prim["nbars_21"] != H), ["ticker", "nbars_21"]].values.tolist()
if gaps:
    notes.append(f"Names with fewer/more than 20 source bars between session 1 and session 21 (endpoints still used): {gaps}.")
gaps61 = prim.loc[prim["ok61"] & (prim["nbars_61"] != H_LONG), ["ticker", "nbars_61"]].values.tolist()
if gaps61:
    notes.append(f"Names with other than 60 source bars between session 1 and session 61: {gaps61}.")
drift = prim.loc[prim["adj_vs_close_drift21"].abs() > 1e-6, ["ticker", "adj_vs_close_drift21"]].values.tolist()
notes.append(f"adj_close vs close ratio drift over sessions 1-21 (corporate actions), |drift| > 1e-6: {drift if drift else 'none'}.")
pre_bars = prim.loc[prim["first_bar_in_source"] < prim["first_trade_date"], "ticker"].tolist()
if pre_bars:
    notes.append(f"Names whose source has bars before first_trade_date (session-1 bar still used as registered): {pre_bars}.")
if (prim["dup_bars_in_source"] > 0).any():
    notes.append("Duplicate (ticker, date) bars dropped keep-first: "
                 + str(prim.loc[prim.dup_bars_in_source > 0, ["ticker", "dup_bars_in_source"]].values.tolist()))


# ---------------------------------------------------------------- tests
def run(df, col, label, k=K):
    ok = "ok61" if col.endswith("61") else "ok21"
    d = df[df[ok]].dropna(subset=[col]).sort_values(["i0", "ticker"]).reset_index(drop=True)
    res = common.episode_test(d[col], d["i0"], d["ftd"], SIGN, k=k, entry_vix=d["vix_prev"], label=label)
    y = d[col].to_numpy(float)
    eps = np.array([e["v"] for e in res.get("episodes", [])], float)
    res["k_episode"] = k
    res["share_events_claimed"] = float(np.mean(SIGN * y > 0)) if len(y) else float("nan")
    res["share_episodes_claimed"] = float(np.mean(SIGN * eps > 0)) if len(eps) else float("nan")
    res["tickers"] = d["ticker"].tolist()
    return res, d


main, MD = run(prim, "ar21", "T3 primary: AR session-1 close -> session-21 close vs QQQ (adj_close)")
MD["episode"] = common.nonchain_episodes(MD["i0"].to_numpy(), K)
MD["episode20"] = common.nonchain_episodes(MD["i0"].to_numpy(), 20)
if main["n_episodes"] != REG_N_EP or main["n_events"] != len(REG_PRIMARY):
    deviations.append(f"Main test has {main['n_events']} events / {main['n_episodes']} episodes "
                      f"(registered {len(REG_PRIMARY)} / {REG_N_EP}).")

rob = {}
# (1) 60-session horizon
rob["r1_60_session_horizon"], _ = run(prim, "ar61", "R1 primary: AR session-1 close -> session-61 close vs QQQ")
# (2a) add the secondary tier
comb_all = EV[EV["tier"].isin(["primary", "secondary"]) & in_window]
comb = comb_all[comb_all["has_session1"]].copy()
rob["r2a_primary_plus_secondary"], CD = run(comb, "ar21", "R2a primary + secondary ($500M+): AR s1 -> s21")
rob["r2a_primary_plus_secondary"]["excluded_no_bar"] = comb_all.loc[~comb_all["has_session1"], "ticker"].tolist()
rob["r2a_primary_plus_secondary"]["mechanical_drops"] = comb.loc[~comb["ok21"], "ticker"].tolist()
if (rob["r2a_primary_plus_secondary"]["n_events"] != REG_N_COMB
        or rob["r2a_primary_plus_secondary"]["n_episodes"] != REG_N_EP_COMB):
    deviations.append(f"R2a has {rob['r2a_primary_plus_secondary']['n_events']} events / "
                      f"{rob['r2a_primary_plus_secondary']['n_episodes']} episodes (registered {REG_N_COMB} / {REG_N_EP_COMB}).")
# (2b) drop the 2026 IPOs
p_no26 = prim[prim["ftd"].dt.year < 2026].copy()
rob["r2b_primary_without_2026"], _ = run(p_no26, "ar21", "R2b primary without 2026 IPOs: AR s1 -> s21")
rob["r2b_primary_without_2026"]["dropped_2026"] = prim.loc[prim["ftd"].dt.year == 2026, "ticker"].tolist()
# (3a) 20-session non-chaining episodes
rob["r3a_episodes_20_sessions"], _ = run(prim, "ar21", "R3a primary, 20-session non-chaining episodes: AR s1 -> s21", k=20)
# disclose: do adjacent k=20 episodes still have overlapping member windows? (window = returns over i0+1..i0+20)
e20 = MD.groupby("episode20")["i0"].agg(["min", "max"]).sort_index()
ov = [(int(a), int(b)) for (a, b) in zip(e20.index[:-1], e20.index[1:]) if e20.loc[b, "min"] - e20.loc[a, "max"] <= H - 1]
rob["r3a_episodes_20_sessions"]["adjacent_episode_pairs_with_overlapping_member_windows"] = ov
starts = e20["min"].to_numpy()
rob["r3a_episodes_20_sessions"]["episode_start_windows_overlap"] = bool(np.any(np.diff(starts) <= H - 1))


# (3b) leave out the two episodes most in the predicted direction (lowest episode AR), main k = 5 episodes;
#      companion: the same on the k = 20 episodes
def drop_two(res, D, epcol, k, label, against=False):
    ev = pd.DataFrame(res["episodes"])
    ev["ep"] = range(len(ev))
    # registered: most in the predicted direction (most negative first when SIGN = -1);
    # against=True (post hoc mirror only): most against the predicted direction (most positive first)
    two = ev.sort_values("v", ascending=(SIGN < 0) != against).head(2)
    keep = D[~D[epcol].isin(two["ep"])]
    r, _ = run(keep, "ar21", label, k=k)
    r["dropped_episodes"] = [{"ep": int(e.ep), "d": e.d, "v": float(e.v),
                              "tickers": D.loc[D[epcol] == e.ep, "ticker"].tolist()} for e in two.itertuples()]
    return r


# sanity: episode numbering in MD matches the order of main["episodes"] (both by date order of the episode start)
assert [str(x.date()) for x in MD.groupby("episode")["ftd"].min()] == [e["d"] for e in main["episodes"]]
rob["r3b_drop_two_most_predicted_episodes"] = drop_two(
    main, MD, "episode", K, "R3b primary, leaving out the two most-negative 5-session episodes: AR s1 -> s21")
r3a = rob["r3a_episodes_20_sessions"]
assert [str(x.date()) for x in MD.groupby("episode20")["ftd"].min()] == [e["d"] for e in r3a["episodes"]]
rob["r3b2_drop_two_on_20_session_episodes"] = drop_two(
    r3a, MD, "episode20", 20, "R3b' (companion) 20-session episodes, leaving out the two most negative: AR s1 -> s21")
for k_, r in rob.items():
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
# the literal "buy later at a discount": raw price change s1 close -> s21 close (no benchmark), primary
rr = MD["raw21"]
descr["raw_s1_to_s21_primary"] = {**desc(rr), "share_below_session1_close": float((rr < 0).mean()),
                                  "n_below": int((rr < 0).sum())}
descr["raw_s1_to_s21_primary_episode"] = {k: v for k, v in run(prim, "raw21", "raw s1->s21 (no QQQ)")[0].items()
                                          if k in ("n_events", "n_episodes", "mean", "median", "t", "p_one",
                                                   "share_events_claimed")}
descr["qqq_s1_to_s21_primary_events"] = desc(MD["qqq21"])
big, small = MD[MD["proceeds_base"] >= 2e9], MD[MD["proceeds_base"] < 2e9]
sp = {"ge_2B": desc(big["ar21"]), "lt_2B": desc(small["ar21"]), "ge_2B_tickers": big["ticker"].tolist()}
if len(big) >= 2 and len(small) >= 2:
    sp["welch_t_ge_minus_lt_event"] = float(stats.ttest_ind(big["ar21"], small["ar21"], equal_var=False).statistic)
descr["ar21_by_base_proceeds_2B"] = sp
# POST HOC (added after the main result was seen; not registered; does not change the label): the mirror image of
# registered check 3b, leaving out the two 5-session episodes most AGAINST the prediction. Reported only so the reader
# sees how much the wrong-sign mean rests on single names; the two together bracket the result.
ph = drop_two(main, MD, "episode", K, "POST HOC mirror of 3b: leaving out the two most-positive 5-session episodes",
              against=True)
descr["post_hoc_mirror_drop_two_most_against"] = {k: ph.get(k) for k in (
    "label", "n_events", "n_episodes", "mean", "median", "t", "p_one", "p_sign_one", "p_wcb_one",
    "share_episodes_claimed", "dropped_episodes")}
# ANT (tier 'subject'): excluded; session-1 close to its latest close, descriptive only
ant_out = {}
ant = EV[EV["tier"] == "subject"]
if len(ant):
    a = ant.iloc[0]
    s, B, _ = bars(a["ticker"])
    if B is not None and a["ftd"] in B.index:
        last = B.index.max()
        n_sess = int(((cal >= a["ftd"]) & (cal <= last)).sum())
        r_ = B.loc[last, "adj_close"] / B.loc[a["ftd"], "adj_close"] - 1
        q_ = Q.loc[last, "adj_close"] / Q.loc[a["ftd"], "adj_close"] - 1 if last in Q.index else nan
        ant_out = {"ticker": a["ticker"], "first_trade_date": a["first_trade_date"], "source": s,
                   "last_date": str(last.date()), "session_number_of_last_date": n_sess,
                   "adj1": float(B.loc[a["ftd"], "adj_close"]), "adj_last": float(B.loc[last, "adj_close"]),
                   "raw_s1_to_last": float(r_), "qqq_s1_to_last": float(q_), "ar_s1_to_last": float(r_ - q_),
                   "vix_prev": float(a["vix_prev"]), "regime": a["regime"]}
        ant_out["share_primary_events_with_lower_ar21"] = float((MD["ar21"] < ant_out["ar_s1_to_last"]).mean())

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
flags = [k_ for k_, r in rob.items() if r["sign_reversal_vs_main"]]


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


ev_cols = ["ticker", "tier", "first_trade_date", "proceeds_base", "source", "date21", "date61", "adj1", "adj21", "adj61",
           "close1", "close21", "raw21", "qqq21", "ar21", "raw61", "qqq61", "ar61", "nbars_21", "nbars_61",
           "vix_prev_date", "vix_prev", "regime", "first_bar_in_source", "i0"]
prim_tab = MD[ev_cols + ["episode", "episode20"]].to_dict("records")
sec_tab = CD[CD["tier"] == "secondary"][ev_cols].to_dict("records")
worst = MD.sort_values("ar21", ascending=False).head(3)[["ticker", "first_trade_date", "ar21", "raw21"]].to_dict("records")
best = MD.sort_values("ar21", ascending=True).head(3)[["ticker", "first_trade_date", "ar21", "raw21"]].to_dict("records")
out = {"key": KEY, "prereg": "work_as/PREREG.md section 5", "sign_predicted": SIGN, "k_episode": K,
       "window": "adj_close, session-1 close (first_trade_date) -> session-21 close (cal index i0+20)",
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
    return (f"events {r['n_events']}, episodes {r['n_episodes']} (k={r['k_episode']}), episode mean {pc(r.get('mean'))}, "
            f"median {pc(r.get('median'))}, t {fx(r.get('t'), 2)}, one-sided p {fx(r.get('p_one'), 4)}, sign-test p "
            f"{fx(r.get('p_sign_one'), 4)}, wild bootstrap p {fx(r.get('p_wcb_one'), 4)} (G={r.get('wcb_G')}); share in "
            f"claimed direction (AR<0): events {fx(r.get('share_events_claimed'), 3)}, episodes "
            f"{fx(r.get('share_episodes_claimed'), 3)}; event mean {pc(r.get('event_mean'))}, event median "
            f"{pc(r.get('event_median'))}")


def reg_line(r):
    c, v = r.get("calm", {}), r.get("volatile", {})
    s = (f"calm (VIX<20) {c.get('n', 0)} ep mean {pc(c.get('mean'))} t {fx(c.get('t'), 2)}; volatile {v.get('n', 0)} ep "
         f"mean {pc(v.get('mean'))} t {fx(v.get('t'), 2)}")
    if "calm_minus_volatile" in r:
        s += f"; calm-minus-volatile {pc(r['calm_minus_volatile']['diff'])}, Welch t {fx(r['calm_minus_volatile']['t'], 2)}"
    return s


L = [f"T3 {KEY} (pre-registered, work_as/PREREG.md section 5). Research only.",
     "AR = (adj_close s21 / adj_close s1 - 1) - (QQQ adj_close s21 / QQQ adj_close s1 - 1); s1 = first trade date close, "
     "s21 = 20 SPY sessions later. Predicted mean AR < 0.",
     f"Ran as registered: {not deviations}." + ("" if not deviations else " Deviations: " + " | ".join(deviations)), "",
     "MAIN (primary tier, $1B+ base proceeds):", "  " + summ(main), "  Regime (VIX close on the session before the first "
     "trade date): " + reg_line(main), f"  Verdict before Holm: {verdict}", ""]
L.append("ROBUSTNESS (do not change the label; sign reversals flagged):")
for k_, r in rob.items():
    L.append(f"  {r['label']}: " + summ(r) + ("  [SIGN REVERSAL]" if r["sign_reversal_vs_main"] else ""))
    L.append("     Regime: " + reg_line(r))
L.append(f"  R2a excluded for no first-trade bar: {rob['r2a_primary_plus_secondary']['excluded_no_bar']}; mechanical drops: "
         f"{rob['r2a_primary_plus_secondary']['mechanical_drops']}")
L.append(f"  R2b dropped 2026 IPOs: {rob['r2b_primary_without_2026']['dropped_2026']}")
L.append(f"  R3a: episode-start windows overlap: {r3a['episode_start_windows_overlap']}; adjacent episode pairs whose member "
         f"windows still overlap: {r3a['adjacent_episode_pairs_with_overlapping_member_windows']}")
for nm in ("r3b_drop_two_most_predicted_episodes", "r3b2_drop_two_on_20_session_episodes"):
    L.append(f"  {nm} dropped: " + "; ".join(f"{e['d']} {e['tickers']} {pc(e['v'])}" for e in rob[nm]["dropped_episodes"]))
L.append("")
L.append("DESCRIPTIVE ONLY:")
d0 = descr["raw_s1_to_s21_primary"]
L.append(f"  Raw price s1 close -> s21 close (the literal 'discount'): n {d0['n']}, mean {pc(d0.get('mean'))}, median "
         f"{pc(d0.get('median'))}, below the session-1 close {d0['n_below']}/{d0['n']}; episode test "
         f"{ {k: (round(v, 4) if isinstance(v, float) else v) for k, v in descr['raw_s1_to_s21_primary_episode'].items()} }")
L.append(f"  QQQ over the same windows (events): {descr['qqq_s1_to_s21_primary_events']}")
sp = descr["ar21_by_base_proceeds_2B"]
L.append(f"  AR by base proceeds: >= $2B {sp['ge_2B']} | < $2B {sp['lt_2B']}; Welch t (>= minus <) "
         f"{fx(sp.get('welch_t_ge_minus_lt_event'), 2)}; >= $2B names {sp['ge_2B_tickers']}")
ph = descr["post_hoc_mirror_drop_two_most_against"]
ph_drop = "; ".join(str(e["d"]) + " " + str(e["tickers"]) + " " + pc(e["v"]) for e in ph["dropped_episodes"])
L.append(f"  POST HOC, not registered, does not change the label: mirror of 3b, leaving out the two episodes most against "
         f"the prediction ({ph_drop}): "
         f"events {ph['n_events']}, episodes {ph['n_episodes']}, mean {pc(ph.get('mean'))}, median {pc(ph.get('median'))}, "
         f"t {fx(ph.get('t'), 2)}, one-sided p {fx(ph.get('p_one'), 4)}, sign-test p {fx(ph.get('p_sign_one'), 4)}, "
         f"wild bootstrap p {fx(ph.get('p_wcb_one'), 4)}; share of episodes AR<0 {fx(ph.get('share_episodes_claimed'), 3)}")
if ant_out:
    L.append(f"  ANT (subject, excluded): first trade {ant_out['first_trade_date']}, last bar {ant_out['last_date']} = session "
             f"{ant_out['session_number_of_last_date']}; raw {pc(ant_out['raw_s1_to_last'])}, QQQ {pc(ant_out['qqq_s1_to_last'])}, "
             f"AR {pc(ant_out['ar_s1_to_last'])} (not a session-21 value); share of primary s21 ARs below it "
             f"{fx(ant_out['share_primary_events_with_lower_ar21'], 3)}")
L.append("")
L.append("WORST (most against: highest AR): " + "; ".join(f"{w['ticker']} {w['first_trade_date']} AR {pc(w['ar21'])} (raw {pc(w['raw21'])})" for w in worst))
L.append("BEST (most for: lowest AR): " + "; ".join(f"{w['ticker']} {w['first_trade_date']} AR {pc(w['ar21'])} (raw {pc(w['raw21'])})" for w in best))
L.append(f"Episode-level worst/best: {pc(main.get('worst'))} / {pc(main.get('best'))}")
L.append("")
hdr = (f"{'tkr':6}{'tier':5}{'first_trade':12}{'s21_date':12}{'base$B':>7}{'adj_s1':>9}{'adj_s21':>9}{'raw21':>9}{'QQQ21':>8}"
       f"{'AR21':>9}{'raw61':>9}{'QQQ61':>8}{'AR61':>9}{'VIXprev':>8}{'regime':>9}{'ep5':>4}{'ep20':>5}  src")


def tab_lines(recs, with_ep):
    out_l = [hdr]
    for r in recs:
        out_l.append(f"{r['ticker']:6}{r['tier'][:4]:5}{r['first_trade_date']:12}{r['date21']:12}{r['proceeds_base'] / 1e9:7.2f}"
                     f"{r['adj1']:9.2f}{r['adj21']:9.2f}{pc(r['raw21']):>9}{pc(r['qqq21']):>8}{pc(r['ar21']):>9}"
                     f"{pc(r['raw61']):>9}{pc(r['qqq61']):>8}{pc(r['ar61']):>9}{r['vix_prev']:8.2f}{r['regime']:>9}"
                     f"{(str(r['episode']) if with_ep else '-'):>4}{(str(r['episode20']) if with_ep else '-'):>5}  {r['source']}")
    return out_l


L.append("PER-EVENT TABLE, primary sample (main test; AR61 is robustness 1):")
L += tab_lines(prim_tab, True)
L.append("")
L.append("Per-episode values (main, k=5): " + "; ".join(f"{e['d']} n={e['n']} {pc(e['v'])}" for e in main["episodes"]))
L.append("Per-episode values (R3a, k=20): " + "; ".join(f"{e['d']} n={e['n']} {pc(e['v'])}" for e in r3a["episodes"]))
L.append("")
L.append("PER-EVENT TABLE, secondary tier (R2a only):")
L += tab_lines(sec_tab, False)
L.append("")
L.append("Notes: " + " | ".join(notes))
with open(out_txt, "w") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L[:45]))
