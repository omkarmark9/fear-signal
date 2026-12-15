"""Independent re-derivation of T2 `ipo_day1_first_trade_fade` (research only; no orders, no repo writes).

Written without reading the tester's script. Everything is computed here from the raw price files:
  AR = (session-1 close / session-1 open - 1) - (QQQ close / QQQ open - 1), same session (the first trade date).
  Hypothesis: mean AR < 0. Non-chaining 5-session episodes on the first trade date (own implementation),
  episode mean, episode t (N-1 df), one-sided p for mean < 0. Calm/volatile on ^VIX close of the session before
  the first trade date. Robustness and descriptive checks as registered, plus leave-out checks.
Only at the end (section X) is the shared helper common.episode_test called read-only as a cross-check.

Run: python -I verify_ipo_day1_first_trade_fade.py --ipos ... --ndx ... --spx ... --ipo-px ... --core ... --myf ...
     --sample-csv ... --out-json ... --out-txt ... [--common-dir ...]
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write .pyc anywhere (incl. the repo, if the helper is imported)

import argparse
import json
import math

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
for a in ("--ipos", "--ndx", "--spx", "--ipo-px", "--core", "--myf", "--sample-csv", "--out-json", "--out-txt"):
    ap.add_argument(a, required=True)
ap.add_argument("--common-dir", default=None)
A = ap.parse_args()

LINES: list[str] = []


def say(s: str = "") -> None:
    print(s)
    LINES.append(s)


COLS = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]


def load(f: str) -> pd.DataFrame:
    x = pd.read_parquet(f)
    x = x[[c for c in COLS if c in x.columns]].copy()
    x["date"] = pd.to_datetime(x["date"]).dt.normalize()
    return x


# registered source priority, one source per name
SRC = [("ndx", A.ndx), ("spx", A.spx), ("ipo", A.ipo_px), ("core", A.core), ("myf", A.myf)]
P = {k: load(f) for k, f in SRC}
core = P["core"]
cal = pd.DatetimeIndex(sorted(core.loc[core["ticker"] == "SPY", "date"].unique()))
qqq = core[core["ticker"] == "QQQ"].drop_duplicates("date").set_index("date").sort_index()
vix = core[core["ticker"] == "^VIX"].drop_duplicates("date").set_index("date")["close"].sort_index()


def source_for(t: str):
    for k, _ in SRC:
        y = P[k][P[k]["ticker"] == t]
        if len(y):
            return k, y.sort_values("date")
    return None, None


ipos = pd.read_csv(A.ipos)
ipos["ftd"] = pd.to_datetime(ipos["first_trade_date"])
ipos["pdate"] = pd.to_datetime(ipos["pricing_date"])

rec = []
for r in ipos.itertuples():
    k, y = source_for(r.ticker)
    d = dict(ticker=r.ticker, tier=r.tier, ftd=r.ftd, pricing=r.pdate, offer=float(r.offer_price),
             proceeds=float(r.gross_proceeds_base_usd), still_listed=r.still_listed, source=k)
    # which other sources also carry the name (for a cross-source check of the day-1 bar)
    d["also_in"] = ",".join(kk for kk, _ in SRC if kk != k and (P[kk]["ticker"] == r.ticker).any())
    if y is None:
        d["status"] = "no_source"
        rec.append(d)
        continue
    d["first_bar"] = y["date"].min()
    d["n_bars"] = len(y)
    d["n_dup_dates"] = int(y["date"].duplicated().sum())
    d["n_pre_listing_bars"] = int((y["date"] < r.ftd).sum())
    # pricing -> first trade: next session?
    ip = cal.searchsorted(r.pdate, side="right")
    d["ftd_is_next_session_after_pricing"] = bool(ip < len(cal) and cal[ip] == r.ftd)
    b = y[y["date"] == r.ftd]
    if not len(b):
        d["status"] = "no_ftd_bar"
        rec.append(d)
        continue
    b = b.iloc[0]
    if r.ftd not in cal or r.ftd not in qqq.index:
        d["status"] = "ftd_not_session"
        rec.append(d)
        continue
    i0 = int(cal.get_loc(r.ftd))
    q = qqq.loc[r.ftd]
    O, H, L, C, V = (float(b[c]) for c in ("open", "high", "low", "close", "volume"))
    d.update(i0=i0, O=O, H=H, L=L, C=C, V=V, qO=float(q["open"]), qC=float(q["close"]))
    d["vix_prev"] = float(vix.loc[cal[i0 - 1]]) if cal[i0 - 1] in vix.index else np.nan
    if not (np.isfinite(O) and np.isfinite(C) and O > 0 and C > 0):
        d["status"] = "mech_drop"
        rec.append(d)
        continue
    d["raw"] = C / O - 1
    d["qqq"] = d["qC"] / d["qO"] - 1
    d["ar"] = d["raw"] - d["qqq"]
    d["open_over_offer"] = O / d["offer"]
    d["offer_to_close"] = C / d["offer"] - 1
    d["bar_bad"] = bool(O == d["offer"] or O > H or O < L or V == 0)
    d["bar_bad_why"] = ";".join(w for w, c in (("open==offer", O == d["offer"]), ("open>high", O > H),
                                                ("open<low", O < L), ("volume==0", V == 0)) if c)
    # cross-source check of the day-1 bar
    diffs = []
    for kk, _ in SRC:
        if kk == k:
            continue
        z = P[kk][(P[kk]["ticker"] == r.ticker) & (P[kk]["date"] == r.ftd)]
        if len(z):
            diffs.append(f"{kk}:O={z['open'].iloc[0]:.4f},C={z['close'].iloc[0]:.4f}")
    d["other_source_bars"] = " ".join(diffs)
    d["status"] = "ok"
    rec.append(d)

R = pd.DataFrame(rec)
W0, W1 = pd.Timestamp("2022-01-13"), pd.Timestamp("2026-07-30")


def nonchain(i0: np.ndarray, k: int = 5) -> np.ndarray:
    """Own implementation of the registered rule: in date order, an episode starts at the first unassigned event;
    every later event whose day 0 is within k sessions after that start joins it."""
    order = np.argsort(i0, kind="stable")
    ep = np.full(len(i0), -1)
    g, start = -1, None
    for j in order:
        if start is None or i0[j] - start > k:
            g += 1
            start = i0[j]
        ep[j] = g
    return ep


def wcb_p(y: np.ndarray, clusters: np.ndarray, sign: int, B: int = 9999, seed: int = 12345) -> tuple[int, float]:
    """Own wild cluster bootstrap (null imposed, Rademacher, CR1-studentized mean). One-sided in `sign`."""
    codes = pd.factorize(pd.Series(clusters))[0]
    G = codes.max() + 1
    N = len(y)
    if G < 2:
        return int(G), float("nan")

    def tstat(yy):
        m = yy.mean()
        s = np.bincount(codes, weights=yy - m, minlength=G)
        v = G / (G - 1) * (s ** 2).sum() / N ** 2
        return m / math.sqrt(v) if v > 0 else 0.0

    t0 = tstat(y)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], size=G)
        ts = tstat(y * w[codes])
        cnt += (sign * ts >= sign * t0)
    return int(G), float((cnt + 1) / (B + 1))


def test(df: pd.DataFrame, col: str = "ar", sign: int = -1, k: int = 5, boot: bool = False) -> dict:
    d = df.dropna(subset=[col]).sort_values(["ftd", "ticker"]).copy()
    d["i0"] = d["i0"].astype(int)
    d["ep"] = nonchain(d["i0"].to_numpy(int), k)
    g = d.groupby("ep")
    E = pd.DataFrame({"v": g[col].mean(), "d": g["ftd"].min(), "i0": g["i0"].min(), "n": g.size(),
                      "names": g["ticker"].agg(lambda s: "+".join(s))})
    E["vix"] = [float(vix.loc[cal[int(i) - 1]]) for i in E["i0"]]
    y = E["v"].to_numpy(float)
    N = len(y)
    o = {"n_events": int(len(d)), "n_episodes": int(N), "mean": float(y.mean()), "median": float(np.median(y)),
         "event_mean": float(d[col].mean()), "event_median": float(d[col].median()),
         "event_share_below0": float((d[col] < 0).mean()), "episode_share_below0": float((y < 0).mean())}
    if N >= 2:
        sd = y.std(ddof=1)
        t = y.mean() / (sd / math.sqrt(N))
        o.update(sd=float(sd), t=float(t), p_one=float(stats.t.cdf(t, N - 1) if sign < 0 else stats.t.sf(t, N - 1)))
        npred, nag = int((sign * y > 0).sum()), int((sign * y < 0).sum())
        o["sign_test"] = {"n_pred": npred, "n_against": nag,
                          "p_one": float(stats.binomtest(npred, npred + nag, 0.5, alternative="greater").pvalue)}
        if boot:
            G, p = wcb_p(y, E["d"].dt.to_period("M").astype(str).to_numpy(), sign)
            o["wcb"] = {"G": G, "p_one": p}
    for name, m in (("calm", E["vix"] < 20), ("volatile", E["vix"] >= 20)):
        yy = E.loc[m, "v"].to_numpy(float)
        r = {"n_episodes": int(len(yy)), "n_events": int(E.loc[m, "n"].sum())}
        if len(yy):
            r["mean"] = float(yy.mean())
        if len(yy) >= 2:
            r["t"] = float(yy.mean() / (yy.std(ddof=1) / math.sqrt(len(yy))))
        o[name] = r
    a, b = E.loc[E["vix"] < 20, "v"].to_numpy(float), E.loc[E["vix"] >= 20, "v"].to_numpy(float)
    if len(a) >= 2 and len(b) >= 2:
        tt = stats.ttest_ind(a, b, equal_var=False)
        o["calm_minus_volatile"] = {"diff": float(a.mean() - b.mean()), "welch_t": float(tt.statistic)}
    else:
        o["calm_minus_volatile"] = "not computable (needs >= 2 episodes per group)"
    o["_E"] = E
    o["_d"] = d
    return o


def fmt(o: dict) -> str:
    s = (f"events {o['n_events']}, episodes {o['n_episodes']}, mean {100*o['mean']:+.2f}%, "
         f"median {100*o['median']:+.2f}%")
    if "t" in o:
        s += f", t {o['t']:.2f}, one-sided p(mean<0) {o['p_one']:.4f}"
    return s


def pub(o: dict) -> dict:
    return {k: v for k, v in o.items() if not k.startswith("_")}


OUT: dict = {}
say("=== Verification of T2 ipo_day1_first_trade_fade (independent code) ===")
say(f"Calendar: SPY sessions {cal[0].date()}..{cal[-1].date()} ({len(cal)}); QQQ and ^VIX from core.parquet")

# ---------------- sample ----------------
prim = R[(R["tier"] == "primary") & (R["ftd"] >= W0) & (R["ftd"] <= W1)]
say(f"\nPrimary tier rows in window {W0.date()}..{W1.date()}: {len(prim)}; ANT tier = "
    f"{R.loc[R['ticker'] == 'ANT', 'tier'].tolist()}")
drop = prim[prim["status"] != "ok"]
for r in drop.itertuples():
    say(f"  excluded {r.ticker} ({r.ftd.date()}): {r.status}; source {r.source}; first bar "
        f"{getattr(r, 'first_bar', None)}; still_listed {r.still_listed}")
S = prim[prim["status"] == "ok"].sort_values(["ftd", "ticker"]).copy()
S["ftd_is_next_session_after_pricing"] = S["ftd_is_next_session_after_pricing"].astype(bool)
S["bar_bad"] = S["bar_bad"].astype(bool)
say(f"Sample: {len(S)} IPOs: {', '.join(S['ticker'])}")
reg = pd.read_csv(A.sample_csv)
reg_ok = reg[(reg["tier"] == "primary") & (reg["has_session1"].astype(str) == "True")]
same_names = sorted(reg_ok["ticker"]) == sorted(S["ticker"])
m = S.merge(reg_ok[["ticker", "first_trade_date", "source", "i0"]], on="ticker", how="left", suffixes=("", "_reg"))
same_i0 = bool((m["i0"] == m["i0_reg"]).all())
same_src = bool((m["source"] == m["source_reg"]).all())
say(f"Registered sample file match: names {same_names}, i0 {same_i0}, source {same_src}")
say(f"Sources used: {S['source'].value_counts().to_dict()}")
say(f"Pre-listing bars in sample names: {int(S['n_pre_listing_bars'].sum())}; duplicate dates: "
    f"{int(S['n_dup_dates'].sum())}; first bar == first_trade_date for all: "
    f"{bool((S['first_bar'] == S['ftd']).all())}")
say(f"first_trade_date is the next session after pricing_date for all sample names: "
    f"{bool(S['ftd_is_next_session_after_pricing'].all())}; exceptions: "
    f"{S.loc[~S['ftd_is_next_session_after_pricing'], 'ticker'].tolist()}")
xs = S[S["other_source_bars"].astype(str) != ""]
for r in xs.itertuples():
    say(f"  cross-source day-1 bar {r.ticker}: used {r.source} O={r.O:.4f} C={r.C:.4f}; {r.other_source_bars}")
OUT["sample"] = {"n": int(len(S)), "names": S["ticker"].tolist(),
                 "excluded": {r.ticker: r.status for r in drop.itertuples()},
                 "matches_registered_file": {"names": same_names, "i0": same_i0, "source": same_src}}

# ---------------- headline ----------------
H = test(S, "ar", -1, boot=True)
say("\n--- Headline (AR vs QQQ same session) ---")
say(fmt(H))
say(f"event mean {100*H['event_mean']:+.2f}%, event median {100*H['event_median']:+.2f}%, "
    f"share of IPOs with AR<0 {100*H['event_share_below0']:.1f}%, share of episodes with AR<0 "
    f"{100*H['episode_share_below0']:.1f}%")
say(f"share of IPOs closing below first trade (raw<0): {100*(S['raw'] < 0).mean():.1f}%")
say(f"sign test (episodes in claimed direction {H['sign_test']['n_pred']} vs {H['sign_test']['n_against']}): "
    f"one-sided p {H['sign_test']['p_one']:.3f}; own wild cluster bootstrap by month: G {H['wcb']['G']}, "
    f"one-sided p {H['wcb']['p_one']:.3f}")
say(f"calm: {H['calm']}; volatile: {H['volatile']}; calm-volatile: {H['calm_minus_volatile']}")
E = H["_E"]
say("Episodes:")
for r in E.itertuples():
    say(f"  {r.d.date()} n={r.n} {r.names:<18} AR {100*r.v:+7.2f}%  VIX(prev) {r.vix:.2f}")
OUT["headline"] = pub(H)
OUT["headline"]["share_events_raw_below0"] = float((S["raw"] < 0).mean())

say("\nPer-event table:")
say(f"{'tkr':<5} {'ftd':<10} {'src':<4} {'offer':>7} {'open':>8} {'high':>8} {'low':>8} {'close':>8} "
    f"{'vol':>11} {'raw%':>7} {'qqq%':>6} {'AR%':>7} {'vixp':>6} {'off->C%':>8} bar")
for r in S.itertuples():
    say(f"{r.ticker:<5} {str(r.ftd.date()):<10} {r.source:<4} {r.offer:7.2f} {r.O:8.2f} {r.H:8.2f} {r.L:8.2f} "
        f"{r.C:8.2f} {r.V:11.0f} {100*r.raw:+7.2f} {100*r.qqq:+6.2f} {100*r.ar:+7.2f} {r.vix_prev:6.2f} "
        f"{100*r.offer_to_close:+8.2f} {r.bar_bad_why}")

# ---------------- leave-out / influence ----------------
say("\n--- Influence ---")
Es = E.sort_values("v")
for lab, keep in (("drop 2 most positive episodes", Es.index[:-2]), ("drop 2 most negative episodes", Es.index[2:]),
                  ("drop most positive episode", Es.index[:-1])):
    y = E.loc[keep, "v"].to_numpy(float)
    t = y.mean() / (y.std(ddof=1) / math.sqrt(len(y)))
    say(f"{lab}: N {len(y)}, mean {100*y.mean():+.2f}%, t {t:.2f}, p(mean<0) {stats.t.cdf(t, len(y)-1):.3f}; "
        f"dropped {', '.join(E.loc[sorted(set(E.index) - set(keep)), 'names'])}")
jk = []
for i in E.index:
    y = E.drop(i)["v"].to_numpy(float)
    jk.append((y.mean() / (y.std(ddof=1) / math.sqrt(len(y))), E.loc[i, "names"]))
say(f"jackknife over episodes: t ranges {min(jk)[0]:.2f} (without {min(jk)[1]}) to {max(jk)[0]:.2f} "
    f"(without {max(jk)[1]})")
for kdrop in range(1, 6):
    y = Es["v"].to_numpy(float)[:-kdrop]
    t = y.mean() / (y.std(ddof=1) / math.sqrt(len(y)))
    say(f"drop top {kdrop} most positive episodes: mean {100*y.mean():+.2f}%, t {t:.2f}, "
        f"p(mean<0) {stats.t.cdf(t, len(y)-1):.3f}")
# unregistered: names already listed abroad (KSPI: LSE/AIX GDRs; SKHY: KOSPI) have no true day-1 price discovery
Sx = S[~S["ticker"].isin(["KSPI", "SKHY"])]
say(f"without KSPI and SKHY (already listed abroad; unregistered): {fmt(test(Sx, 'ar', -1))}")
y = E["v"].to_numpy(float)
tr = stats.trim_mean(y, 0.1)
w = np.clip(y, np.quantile(y, 0.1), np.quantile(y, 0.9))
say(f"10% trimmed episode mean {100*tr:+.2f}%; 10/90 winsorized mean {100*w.mean():+.2f}% "
    f"(t {w.mean()/(w.std(ddof=1)/math.sqrt(len(w))):.2f})")
say(f"Episode extremes: max {100*y.max():+.2f}% ({E.loc[E['v'].idxmax(), 'names']}), "
    f"min {100*y.min():+.2f}% ({E.loc[E['v'].idxmin(), 'names']})")
ev_t = S["ar"].mean() / (S["ar"].std(ddof=1) / math.sqrt(len(S)))
say(f"Event-level (no clustering): mean {100*S['ar'].mean():+.2f}%, t {ev_t:.2f}")
OUT["influence"] = {"jackknife_t_min": float(min(jk)[0]), "jackknife_t_max": float(max(jk)[0]),
                    "trimmed10": float(tr), "event_level_t": float(ev_t)}

# ---------------- robustness ----------------
say("\n--- Robustness (registered) ---")
R1 = test(S, "raw", -1)
say(f"(1) raw first-trade-to-close: {fmt(R1)}")
sec = R[(R["tier"].isin(["primary", "secondary"]))]
sec_ok = sec[sec["status"] == "ok"]
sec_drop = sec[(sec["tier"] == "secondary") & (sec["status"] != "ok")]
say(f"(2) secondary-tier exclusions: {[(r.ticker, r.status, str(getattr(r, 'first_bar', ''))[:10]) for r in sec_drop.itertuples()]}")
sec_w = sec_ok[(sec_ok["ftd"] >= W0) & (sec_ok["ftd"] <= W1)]
say(f"    secondary rows with a bar outside the primary window: "
    f"{sec_ok.loc[~sec_ok.index.isin(sec_w.index), 'ticker'].tolist()}")
pre = sec_ok[sec_ok["n_pre_listing_bars"] > 0]
say(f"    names with bars dated before first_trade_date: "
    f"{[(r.ticker, int(r.n_pre_listing_bars), str(r.first_bar.date())) for r in pre.itertuples()]}")
R2 = test(sec_ok, "ar", -1)
say(f"(2) primary+secondary: {fmt(R2)}; event median {100*R2['event_median']:+.2f}%, share raw<0 "
    f"{100*(sec_ok['raw'] < 0).mean():.1f}%, share AR<0 {100*R2['event_share_below0']:.1f}%")
say(f"    regime: calm {R2['calm']}; volatile {R2['volatile']}; calm-volatile {R2['calm_minus_volatile']}")
S3 = S[~S["bar_bad"]]
R3 = test(S3, "ar", -1)
say(f"(3) bar screen drops {[(r.ticker, r.bar_bad_why) for r in S[S['bar_bad']].itertuples()]}: {fmt(R3)}")
OUT["robustness"] = {"raw": pub(R1), "plus_secondary": pub(R2), "bar_screen": pub(R3),
                     "bar_screen_dropped": S.loc[S["bar_bad"], "ticker"].tolist()}

say("\n--- Descriptive ---")
for lab, D in (("primary", S), ("primary+secondary", sec_ok)):
    ok = D[(D["open_over_offer"] >= 0.5) & (D["open_over_offer"] <= 3)]
    say(f"{lab}: split-check failures {D.loc[~D.index.isin(ok.index), 'ticker'].tolist()}; offer->first close "
        f"mean {100*ok['offer_to_close'].mean():+.2f}%, median {100*ok['offer_to_close'].median():+.2f}%, "
        f"{int((ok['offer_to_close'] < 0).sum())} of {len(ok)} closed below offer")
big, small = S[S["proceeds"] >= 2e9], S[S["proceeds"] < 2e9]
Tb, Ts = test(big, "ar", -1), test(small, "ar", -1)
wt = stats.ttest_ind(big["ar"], small["ar"], equal_var=False)
say(f"$2B+ : {fmt(Tb)} [{', '.join(big['ticker'])}]")
say(f"<$2B : {fmt(Ts)}")
say(f"event-level Welch t (>=2B minus <2B): {wt.statistic:.2f}; event means {100*big['ar'].mean():+.2f}% vs "
    f"{100*small['ar'].mean():+.2f}%")
OUT["descriptive"] = {"ge2b": pub(Tb), "lt2b": pub(Ts), "welch_event_t": float(wt.statistic)}

# ---------------- ANT ----------------
a = R[R["ticker"] == "ANT"].iloc[0]
say("\n--- ANT (subject, reported separately) ---")
say(f"source {a['source']} (also {a['also_in']}); O {a['O']:.2f} C {a['C']:.2f}; raw {100*a['raw']:+.2f}%; "
    f"QQQ {100*a['qqq']:+.2f}%; AR {100*a['ar']:+.2f}%; offer->close {100*a['offer_to_close']:+.2f}%; "
    f"VIX prev {a['vix_prev']:.2f}; primary IPOs with lower AR: {int((S['ar'] < a['ar']).sum())} of {len(S)}")
OUT["ANT"] = {k: (float(a[k]) if isinstance(a[k], (int, float, np.floating)) else str(a[k]))
              for k in ("O", "C", "raw", "qqq", "ar", "offer_to_close", "vix_prev")}

# ---------------- benchmark timing note: QQQ open vs IPO open time mismatch ----------------
# daily data cannot place the IPO's first trade intraday; show how much of QQQ's day the benchmark includes
say(f"\nQQQ same-session open-to-close on sample days: mean {100*S['qqq'].mean():+.2f}%, "
    f"sd {100*S['qqq'].std():.2f}%")

# ---------------- survivorship / data-gap bound ----------------
# The 4 primary names without a day-1 bar (CRBG, KVUE delisted, KLAR, INIO). Add them with a common AR value x
# (same i0 rules; INIO shares QNT's day) and find the x at which the episode mean reaches 0 and at which the
# one-sided p for mean < 0 reaches 0.05. Purely a bound: their actual day-1 bars are not in any source.
miss = prim[prim["status"] != "ok"].copy()
miss["i0"] = [int(cal.get_loc(d)) for d in miss["ftd"]]
miss["vix_prev"] = [float(vix.loc[cal[i - 1]]) for i in miss["i0"]]


def with_missing(x: float) -> dict:
    mm = miss[["ticker", "ftd", "i0", "vix_prev"]].copy()
    mm["ar"] = x
    return test(pd.concat([S[["ticker", "ftd", "i0", "vix_prev", "ar"]], mm], ignore_index=True), "ar", -1)


grid = np.arange(0.0, -1.0001, -0.0025)
x0 = next((x for x in grid if with_missing(x)["mean"] <= 0), None)
x5 = next((x for x in grid if with_missing(x).get("p_one", 1) <= 0.05), None)
w0 = with_missing(0.0)
say(f"\nData-gap bound: excluded primary names {miss['ticker'].tolist()} would form "
    f"{w0['n_episodes'] - H['n_episodes']} new episodes (INIO joins QNT's day). With AR = 0 for all four: "
    f"{fmt(w0)}. Common AR needed for episode mean <= 0: "
    f"{'none down to -100%' if x0 is None else f'{100*x0:.2f}%'}; for p(mean<0) <= 0.05: "
    f"{'none down to -100%' if x5 is None else f'{100*x5:.2f}%'}")
OUT["data_gap_bound"] = {"x_mean0": x0, "x_p05": x5, "with_zero": pub(w0)}

# ---------------- X: cross-check with the shared helper (read-only) ----------------
if A.common_dir:
    sys.path.insert(0, A.common_dir)
    import common  # noqa: E402  (helper only; its save() is never called)
    r = common.episode_test(S["ar"].reset_index(drop=True), S["i0"].reset_index(drop=True),
                            S["ftd"].reset_index(drop=True), -1,
                            entry_vix=S["vix_prev"].reset_index(drop=True), label="xcheck")
    say("\n--- Cross-check with common.episode_test (shared helper) ---")
    say(f"events {r['n_events']}, episodes {r['n_episodes']}, mean {100*r['mean']:+.2f}%, median "
        f"{100*r['median']:+.2f}%, t {r['t']:.2f}, p {r['p_one']:.4f}, sign p {r['p_sign_one']:.3f}, "
        f"wcb G {r['wcb_G']} p {r['p_wcb_one']:.3f}; calm {r.get('calm')}; volatile {r.get('volatile')}")
    OUT["helper_crosscheck"] = {k: v for k, v in r.items() if k != "episodes"}

with open(A.out_json, "w") as f:
    json.dump(OUT, f, indent=1, default=str)
with open(A.out_txt, "w") as f:
    f.write("\n".join(LINES) + "\n")
