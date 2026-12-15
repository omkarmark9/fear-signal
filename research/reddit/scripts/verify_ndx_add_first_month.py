"""Independent re-derivation of T1 ndx_add_first_month (research only; no orders, no trading tools).

Written without reading the tester's script. Builds the sample from the event list, picks one price source per
name, computes AR = stock buy-and-hold minus QQQ buy-and-hold (adj_close) from the day -1 close to the day +20
close, groups events into non-chaining episodes, and runs the episode t-test and the registered checks.

Usage (python -I):
  verify_ndx_add_first_month.py NDX_CSV CORE NDX_LETF SPX IPO MISSING_YF SAMPLE_CSV OUT_JSON [REPO_DAILY] [COMMON_DIR]
REPO_DAILY (optional) is only an extra cross-check source; COMMON_DIR (optional) lets the script cross-check its own
statistics against analysis/common.episode_test (read-only import; save() is never called).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

A = sys.argv[1:]
NDX_CSV, CORE, LETF, SPX, IPO, MYF, SAMPLE_CSV, OUT_JSON = A[:8]
REPO_DAILY = A[8] if len(A) > 8 and A[8] != "-" else None
COMMON_DIR = A[9] if len(A) > 9 else None
LAST = pd.Timestamp("2026-12-14")


def load(p: str) -> pd.DataFrame:
    d = pd.read_parquet(p)
    d = d[[c for c in ["date", "ticker", "open", "close", "adj_close", "volume"] if c in d.columns]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d.sort_values(["ticker", "date"])


SRC_ORDER = [("ndx_letf", LETF), ("spx", SPX), ("ipo", IPO), ("core", CORE), ("missing_yf", MYF)]
SRC = {k: load(p) for k, p in SRC_ORDER}
core = SRC["core"]
cal = pd.DatetimeIndex(sorted(core.loc[core["ticker"] == "SPY", "date"].unique()))
pos = {d: i for i, d in enumerate(cal)}
qqq = core[core["ticker"] == "QQQ"].set_index("date")["adj_close"].sort_index()
qqq_close = core[core["ticker"] == "QQQ"].set_index("date")["close"].sort_index()
spy = core[core["ticker"] == "SPY"].set_index("date")["adj_close"].sort_index()
vix = core[core["ticker"] == "^VIX"].set_index("date")["close"].sort_index()
assert cal.max() == LAST, cal.max()


def ser(src: str, tk: str) -> pd.DataFrame:
    d = SRC[src]
    return d[d["ticker"] == tk].set_index("date").sort_index()


def ok_px(s: pd.DataFrame, d) -> bool:
    return d in s.index and np.isfinite(s.at[d, "adj_close"]) and s.at[d, "adj_close"] > 0


# ---------------------------------------------------------------- events
ch = pd.read_csv(NDX_CSV)
adds = ch[ch["action"] == "add"].copy()
adds["eff"] = pd.to_datetime(adds["eff_date"])
adds["ann"] = pd.to_datetime(adds["ann_date"])
not_session = adds.loc[~adds["eff"].isin(cal) & (adds["eff"] <= LAST), "ticker"].tolist()

rows = []
for r in adds.itertuples():
    if r.eff not in pos:
        rows.append({"ticker": r.ticker, "type": r.type, "eff": r.eff, "in_window": False, "why": "eff not a session"})
        continue
    i0 = pos[r.eff]
    dm1, dm2 = cal[i0 - 1], cal[i0 - 2]
    dp20 = cal[i0 + 20] if i0 + 20 < len(cal) else None
    rec = {"ticker": r.ticker, "type": r.type, "listing": str(r.listing_type).split(" ")[0], "ann": r.ann,
           "ann_time": r.ann_time_et, "eff": r.eff, "i0": i0, "d_m1": dm1, "d_m2": dm2, "d_p20": dp20,
           "in_window": dp20 is not None and dp20 <= LAST, "wiki_match": r.eff_matches_wikipedia}
    # first source holding the ticker at all, and first source with valid prices at day -1 and day +20
    rec["first_any"] = next((k for k, _ in SRC_ORDER if (SRC[k]["ticker"] == r.ticker).any()), None)
    rec["source"] = None
    if dp20 is not None:
        for k, _ in SRC_ORDER:
            s = ser(k, r.ticker)
            if len(s) and ok_px(s, dm1) and ok_px(s, dp20):
                rec["source"] = k
                break
    # main AR (entry close day -1, exit close day +20)
    if rec["source"] and r.type != "spin_off_add":
        s = ser(rec["source"], r.ticker)
        win = cal[i0 - 1:i0 + 21]
        rec["bars_in_window"] = int(s.index.isin(win).sum())
        rs = s.at[dp20, "adj_close"] / s.at[dm1, "adj_close"] - 1
        rq = qqq.at[dp20] / qqq.at[dm1] - 1
        rec.update(raw=rs, qqq=rq, ar=rs - rq,
                   raw_close=s.at[dp20, "close"] / s.at[dm1, "close"] - 1,
                   qqq_close=qqq_close.at[dp20] / qqq_close.at[dm1] - 1,
                   spy=spy.at[dp20] / spy.at[dm1] - 1)
        # day-0 entry (close day 0 -> close day +20)
        if ok_px(s, r.eff):
            rec["ar_d0"] = (s.at[dp20, "adj_close"] / s.at[r.eff, "adj_close"] - 1) - (qqq.at[dp20] / qqq.at[r.eff] - 1)
        # inclusion-close volume spike: day -1 volume / median volume of days -30..-2
        if "volume" in s.columns:
            pre = s.loc[(s.index >= cal[max(i0 - 30, 0)]) & (s.index <= dm2), "volume"]
            rec["vol_spike_m1"] = float(s.at[dm1, "volume"] / pre.median()) if len(pre) and pre.median() > 0 else np.nan
            w = s.loc[s.index.isin(cal[max(i0 - 10, 0):i0 + 6]), "volume"]
            rec["max_vol_day"] = int(pos[w.idxmax()] - i0) if len(w) else None
    # spin-off adds: entry at the first regular-way close (= close of eff date, first_trade_date) to day +20
    if r.type == "spin_off_add" and dp20 is not None and dp20 <= LAST:
        k0 = next((k for k, _ in SRC_ORDER if (SRC[k]["ticker"] == r.ticker).any()), None)
        s = ser(k0, r.ticker)
        rec["spin_first_bar"] = s.index.min()
        rec["spin_first_trade_date"] = r.first_trade_date
        if ok_px(s, r.eff) and ok_px(s, dp20):
            rec["source_spin"] = k0
            rec["ar_d0"] = (s.at[dp20, "adj_close"] / s.at[r.eff, "adj_close"] - 1) - (qqq.at[dp20] / qqq.at[r.eff] - 1)
    # public before entry: sessions strictly after the announcement date up to and including day -1
    if pd.notna(r.ann):
        first_public = cal[cal > r.ann][0]  # announcements are after the close (20:00 ET) or time unknown
        rec["sessions_public_before_entry"] = int(pos[dm1] - pos[first_public] + 1)
    rows.append(rec)

E = pd.DataFrame(rows)
win = E[E["in_window"]].copy()
sample = win[(win["type"] != "spin_off_add") & win["ar"].notna()].copy().sort_values(["eff", "ticker"])
excluded = win[~win.index.isin(sample.index)][["ticker", "type", "eff", "first_any", "source"]]
sample["vix_m2"] = sample["d_m2"].map(vix)

# compare with the registered sample file
reg = pd.read_csv(SAMPLE_CSV)
reg_set = set(reg["ticker"])
my_set = set(sample["ticker"])
src_cmp = reg.set_index("ticker")["source"].to_dict()
src_mismatch = {t: (src_cmp.get(t), s) for t, s in sample.set_index("ticker")["source"].items() if src_cmp.get(t) != s}


# ---------------------------------------------------------------- statistics (own code)
def nonchain(i0: np.ndarray, k: int) -> np.ndarray:
    order = np.argsort(i0, kind="stable")
    ep = np.empty(len(i0), int)
    g, start = -1, None
    for j in order:
        if g < 0 or i0[j] - start > k:
            g += 1
            start = i0[j]
        ep[j] = g
    return ep


def tstat(y):
    y = np.asarray(y, float)
    n = len(y)
    if n < 2 or y.std(ddof=1) == 0:
        return {"n": n, "mean": float(y.mean()) if n else None}
    t = y.mean() / (y.std(ddof=1) / math.sqrt(n))
    return {"n": n, "mean": float(y.mean()), "median": float(np.median(y)), "sd": float(y.std(ddof=1)),
            "t": float(t), "p_one_less": float(stats.t.cdf(t, n - 1))}


def episodes(df: pd.DataFrame, col: str, k: int) -> pd.DataFrame:
    d = df.dropna(subset=[col]).copy().sort_values(["i0", "ticker"])
    d["i0"] = d["i0"].astype(int)
    d["ep"] = nonchain(d["i0"].to_numpy(), k)
    g = d.groupby("ep")
    out = pd.DataFrame({"v": g[col].mean(), "n": g.size(), "i0": g["i0"].min(), "d0": g["eff"].min(),
                        "names": g["ticker"].apply(lambda x: " ".join(x))})
    out["vix_m2"] = [vix.get(cal[int(i) - 2]) for i in out["i0"]]
    return out


def ep_test(df, col, k):
    Ep = episodes(df, col, k)
    r = tstat(Ep["v"])
    nneg = int((Ep["v"] < 0).sum())
    npos = int((Ep["v"] > 0).sum())
    r.update(n_events=int(df[col].notna().sum()), n_episodes=len(Ep), n_neg_ep=nneg,
             share_in_claimed_dir=nneg / len(Ep),
             p_sign_one=float(stats.binomtest(nneg, nneg + npos, 0.5, alternative="greater").pvalue))
    calm = Ep.loc[Ep["vix_m2"] < 20, "v"].to_numpy(float)
    vol = Ep.loc[Ep["vix_m2"] >= 20, "v"].to_numpy(float)
    r["calm"] = tstat(calm)
    r["volatile"] = tstat(vol)
    if len(calm) >= 2 and len(vol) >= 2:
        w = stats.ttest_ind(calm, vol, equal_var=False)
        r["calm_minus_volatile"] = {"diff": float(calm.mean() - vol.mean()), "welch_t": float(w.statistic)}
    return r, Ep


main, Ep5 = ep_test(sample, "ar", 5)
r21, Ep21 = ep_test(sample, "ar", 21)
r20, Ep20 = ep_test(sample, "ar", 20)
# drop the two episodes most in the predicted direction (most negative)
drop2_eps = Ep5.nsmallest(2, "v")
r_drop2 = tstat(Ep5.drop(drop2_eps.index)["v"])
r_drop2["dropped"] = [f"{r.names} {r.d0.date()} {100 * r.v:.2f}%" for r in drop2_eps.itertuples()]
# leave-one-episode-out
loo = []
for i in Ep5.index:
    tt = tstat(Ep5.drop(i)["v"])
    loo.append({"episode": f"{Ep5.at[i, 'names']} {Ep5.at[i, 'd0'].date()}", "v": float(Ep5.at[i, "v"]),
                "mean_wo": tt["mean"], "t_wo": tt["t"]})
loo = sorted(loo, key=lambda x: x["t_wo"])
# drop the two episodes most against the hypothesis (not registered; symmetry check)
top2 = Ep5.nlargest(2, "v")
r_drop_top2 = tstat(Ep5.drop(top2.index)["v"])
r_drop_top2["dropped"] = [f"{r.names} {r.d0.date()} {100 * r.v:.2f}%" for r in top2.itertuples()]
# share of names with negative raw return
nneg_raw = int((sample["raw"] < 0).sum())
raw_share = {"n_neg": nneg_raw, "n": len(sample), "share": nneg_raw / len(sample),
             "p_sign_one": float(stats.binomtest(nneg_raw, len(sample), 0.5, alternative="greater").pvalue),
             "mean_raw": float(sample["raw"].mean()), "median_raw": float(sample["raw"].median()),
             "n_neg_ar": int((sample["ar"] < 0).sum())}
# day-0 entry, registered names plus spin-off adds
spins = win[(win["type"] == "spin_off_add") & win["ar_d0"].notna()].copy()
d0_all = pd.concat([sample, spins], ignore_index=True)
r_d0_all, Ep_d0_all = ep_test(d0_all, "ar_d0", 5)
r_d0_42, _ = ep_test(sample, "ar_d0", 5)
# IPO-listed adds (descriptive)
ipo = sample[sample["listing"] == "ipo"]
ipo_desc = {"names": {t: round(100 * v, 2) for t, v in zip(ipo["ticker"], ipo["ar"])},
            "mean": float(ipo["ar"].mean()), "median": float(ipo["ar"].median()), "n_neg": int((ipo["ar"] < 0).sum()),
            "others_mean": float(sample.loc[sample["listing"] != "ipo", "ar"].mean()),
            "others_t_episode": ep_test(sample[sample["listing"] != "ipo"], "ar", 5)[0]}
# the post's "last 10" claim
last10 = sample.sort_values(["eff", "ticker"]).tail(10)
last10_incl_spin = pd.concat([sample, spins]).sort_values(["eff", "ticker"])
last10_incl_spin = last10_incl_spin[last10_incl_spin["eff"] <= pd.Timestamp("2026-12-06")].tail(10)
claim = {"last10_sample": {"names": last10["ticker"].tolist(), "n_raw_neg": int((last10["raw"] < 0).sum()),
                           "n_ar_neg": int((last10["ar"] < 0).sum())},
         "last10_incl_spinoffs_day0_entry": {"names": last10_incl_spin["ticker"].tolist(),
                                             "n_ar_d0_neg": int((last10_incl_spin["ar_d0"] < 0).sum())},
         "binom_8_of_10_p": float(stats.binomtest(8, 10, 0.5, alternative="greater").pvalue)}
# data checks
gap = (sample["raw"] - sample["raw_close"]).abs()
qgap = float((sample["qqq"] - sample["qqq_close"]).abs().max())
checks = {"eff_not_session": not_session,
          "bars_in_window_short": sample.loc[sample["bars_in_window"] < 22, ["ticker", "bars_in_window"]].values.tolist(),
          "adj_vs_close_gap_gt_2pt": sample.loc[gap > 0.02, "ticker"].tolist(),
          "max_adj_vs_close_gap": float(gap.max()), "qqq_adj_vs_close_gap_max": qgap,
          "first_any_ne_source": sample.loc[sample["first_any"] != sample["source"], ["ticker", "first_any", "source"]].values.tolist(),
          "min_sessions_public_before_entry": int(sample["sessions_public_before_entry"].min()),
          "sessions_public_before_entry": sample.set_index("ticker")["sessions_public_before_entry"].to_dict(),
          "wiki_match_not_Y": sample.loc[sample["wiki_match"] != "Y", "ticker"].tolist(),
          "vol_spike_m1_median": float(sample["vol_spike_m1"].median()),
          "vol_spike_m1_lt2": sample.loc[sample["vol_spike_m1"] < 2, ["ticker", "vol_spike_m1"]].round(2).values.tolist(),
          "max_vol_day_counts": sample["max_vol_day"].value_counts().to_dict()}
# cross-source check against the repo's daily file
xsrc = []
if REPO_DAILY:
    rd = pd.read_parquet(REPO_DAILY, columns=["date", "ticker", "adj_close"])
    rd["date"] = pd.to_datetime(rd["date"]).dt.normalize()
    for r in sample.itertuples():
        s = rd[rd["ticker"] == r.ticker].set_index("date")["adj_close"]
        if r.d_m1 in s.index and r.d_p20 in s.index:
            xsrc.append({"ticker": r.ticker, "raw_main": r.raw, "raw_repo": s.at[r.d_p20] / s.at[r.d_m1] - 1})
    if REPO_DAILY:
        for tk in ["WBD", "SPLK"]:
            s = rd[rd["ticker"] == tk]
            checks[f"repo_daily_{tk}_bars"] = int(len(s))
xsrc = pd.DataFrame(xsrc)
if len(xsrc):
    xsrc["diff"] = (xsrc["raw_main"] - xsrc["raw_repo"]).abs()
    checks["repo_daily_crosscheck"] = {"n": len(xsrc), "max_abs_diff": float(xsrc["diff"].max()),
                                       "n_diff_gt_0.5pt": int((xsrc["diff"] > 0.005).sum())}
# CRWV is in both ipo and core
s1, s2 = ser("ipo", "CRWV"), ser("core", "CRWV")
rc = sample[sample["ticker"] == "CRWV"].iloc[0]
checks["CRWV_ipo_vs_core"] = [float(s1.at[rc.d_p20, "adj_close"] / s1.at[rc.d_m1, "adj_close"] - 1),
                              float(s2.at[rc.d_p20, "adj_close"] / s2.at[rc.d_m1, "adj_close"] - 1)]
# excluded names: what bars exist in any source
excl_detail = {}
for r in excluded.itertuples():
    have = {k: int((SRC[k]["ticker"] == r.ticker).sum()) for k, _ in SRC_ORDER}
    excl_detail[r.ticker] = {"type": r.type, "eff": str(r.eff.date()), "bars_by_source": have}

# optional cross-check of my statistics against common.episode_test (read-only)
xcommon = None
if COMMON_DIR:
    sys.path.insert(0, COMMON_DIR)
    import common  # noqa: E402

    s2 = sample.reset_index(drop=True)
    vix_entry = s2["d_m2"].map(vix)
    res = common.episode_test(s2["ar"], s2["i0"], s2["eff"], -1, k=5, entry_vix=vix_entry, label="T1")
    xcommon = {k: res.get(k) for k in ["n_events", "n_episodes", "mean", "median", "t", "p_one", "frac_against",
                                        "p_sign_one", "wcb_G", "p_wcb_one", "calm", "volatile", "calm_minus_volatile"]}
    res21 = common.episode_test(s2["ar"], s2["i0"], s2["eff"], -1, k=21, label="T1_21")
    xcommon["k21"] = {k: res21.get(k) for k in ["n_episodes", "mean", "t", "p_one", "p_wcb_one"]}


def pct(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(100 * x, 3)


per_event = sample[["ticker", "type", "listing", "eff", "d_m1", "d_p20", "source", "raw", "qqq", "ar", "ar_d0",
                    "vix_m2", "sessions_public_before_entry", "vol_spike_m1"]].copy()
for c in ["raw", "qqq", "ar", "ar_d0"]:
    per_event[c] = (100 * per_event[c]).round(2)
for c in ["eff", "d_m1", "d_p20"]:
    per_event[c] = per_event[c].dt.strftime("%Y-%m-%d")
ep_tab = Ep5.assign(v=(100 * Ep5["v"]).round(2), d0=Ep5["d0"].dt.strftime("%Y-%m-%d"))
out = {
    "sample": {"n": len(sample), "matches_registered_sample": my_set == reg_set,
               "only_mine": sorted(my_set - reg_set), "only_registered": sorted(reg_set - my_set),
               "source_counts": sample["source"].value_counts().to_dict(), "source_mismatch_vs_file": src_mismatch,
               "excluded_in_window": excl_detail,
               "eff_range": [str(sample["eff"].min().date()), str(sample["eff"].max().date())]},
    "main_k5": main, "k21": r21, "k20": r20, "drop2_most_negative": r_drop2,
    "drop2_most_positive_unregistered": r_drop_top2, "leave_one_episode_out": loo,
    "raw_negative_share": raw_share, "day0_entry_with_spinoffs": r_d0_all, "day0_entry_42": r_d0_42,
    "spinoffs_day0": spins[["ticker", "eff", "spin_first_bar", "spin_first_trade_date", "source_spin", "ar_d0"]]
    .assign(ar_d0=lambda x: (100 * x["ar_d0"]).round(2)).astype(str).to_dict("records"),
    "ipo_listed_descriptive": ipo_desc, "post_claim_last10": claim, "checks": checks,
    "common_episode_test_crosscheck": xcommon,
    "episodes_k5": ep_tab[["d0", "n", "names", "v", "vix_m2"]].to_dict("records"),
    "per_event": per_event.to_dict("records"),
}
Path(OUT_JSON).write_text(json.dumps(out, indent=1, default=str))

# ---------------------------------------------------------------- printout
pd.set_option("display.width", 200)
print(f"sample n={len(sample)} matches registered: {my_set == reg_set}; only mine {sorted(my_set - reg_set)}; "
      f"only registered {sorted(reg_set - my_set)}; sources {sample['source'].value_counts().to_dict()}; "
      f"source mismatches {src_mismatch}")
print("excluded in window:", excl_detail)
for name, r in [("MAIN k=5", main), ("k=21", r21), ("k=20", r20), ("day0+spin", r_d0_all), ("day0 42", r_d0_42)]:
    print(f"{name}: events {r['n_events']} episodes {r['n_episodes']} mean {pct(r['mean'])}% median {pct(r['median'])}% "
          f"t {r['t']:.3f} p {r['p_one_less']:.4f} neg-ep {r['n_neg_ep']}/{r['n_episodes']} sign p {r['p_sign_one']:.3f}")
    print(f"   calm {r['calm'].get('n')} mean {pct(r['calm'].get('mean'))} t {r['calm'].get('t')}; volatile "
          f"{r['volatile'].get('n')} mean {pct(r['volatile'].get('mean'))} t {r['volatile'].get('t')}; "
          f"diff {r.get('calm_minus_volatile')}")
print("drop2 most negative:", r_drop2)
print("drop2 most positive (unregistered):", r_drop_top2)
print("raw share:", raw_share)
print("IPO-listed:", {k: v for k, v in ipo_desc.items() if k != 'others_t_episode'},
      "others episode t:", ipo_desc["others_t_episode"]["t"], ipo_desc["others_t_episode"]["mean"])
print("claim:", claim)
print("LOO (lowest t first):", loo[:3], "... highest:", loo[-3:])
print("checks:", json.dumps(checks, default=str)[:3000])
print("spinoffs:", out["spinoffs_day0"])
print("common cross-check:", json.dumps(xcommon, default=str))
print(ep_tab[["d0", "n", "names", "v", "vix_m2"]].to_string())
print(per_event.sort_values("ar").to_string())

# ---------------------------------------------------------------- extra sensitivity (added after the first run)
extra = {}
# (a) excluded for missing data (WBD delisted stub, SPLK acquired by Cisco): impute AR and re-run the episode test
miss = win[win["ticker"].isin(["WBD", "SPLK"])][["ticker", "type", "listing", "eff", "i0"]].copy()
for imp in (-0.5, -0.25, 0.25, 0.5):
    aug = pd.concat([sample, miss.assign(ar=imp)], ignore_index=True)
    rr, _ = ep_test(aug, "ar", 5)
    extra[f"impute_WBD_SPLK_ar_{imp:+.2f}"] = {"n_events": rr["n_events"], "n_episodes": rr["n_episodes"],
                                              "mean": rr["mean"], "t": rr["t"], "p": rr["p_one_less"]}
# (b) names whose largest volume in days -10..+5 is not day -1
extra["max_volume_not_day_m1"] = sample.loc[sample["max_vol_day"] != -1, ["ticker", "max_vol_day", "vol_spike_m1"]] \
    .round(2).values.tolist()
# (c) TTWO on Wikipedia's 2023-12-14 date instead of Nasdaq's 2023-12-18
alt = sample.copy()
j = alt.index[alt["ticker"] == "TTWO"][0]
i0a = pos[pd.Timestamp("2023-12-14")]
s = ser(alt.at[j, "source"], "TTWO")
alt.at[j, "i0"] = i0a
alt.at[j, "eff"] = pd.Timestamp("2023-12-14")
alt.at[j, "ar"] = (s.at[cal[i0a + 20], "adj_close"] / s.at[cal[i0a - 1], "adj_close"] - 1) - (qqq.at[cal[i0a + 20]] / qqq.at[cal[i0a - 1]] - 1)
rr, _ = ep_test(alt, "ar", 5)
extra["TTWO_wiki_date"] = {"ar": float(alt.at[j, "ar"]), "n_episodes": rr["n_episodes"], "mean": rr["mean"], "t": rr["t"],
                           "p": rr["p_one_less"]}
# (d) Holm bound: T1's p against the most lenient Holm threshold (0.05) and the strictest (0.05/3)
extra["holm"] = {"p_T1": main["p_one_less"], "passes_even_if_last_in_holm_order": bool(main["p_one_less"] <= 0.05)}
# (e) event-level (not episode) t for reference
extra["event_level"] = tstat(sample["ar"])
o = json.loads(Path(OUT_JSON).read_text())
o["extra_sensitivity"] = extra
Path(OUT_JSON).write_text(json.dumps(o, indent=1, default=str))
print("EXTRA:", json.dumps(extra, default=str, indent=1))
