"""Independent verification of T3 ipo_skip_and_buy_later (research only, no orders).

Written without reading or importing the tester's script. Recomputes, from the raw parquet files:
AR = IPO buy-and-hold (adj_close) minus QQQ buy-and-hold (adj_close), session-1 close -> session-21 close,
sessions = SPY sessions in core.parquet, session 1 = first_trade_date from panel/ipos.csv.
Episodes: own non-chaining clustering (k sessions on the session-1 calendar index), episode value = mean AR.
Test: episode mean, t with N-1 df, one-sided p for mean < 0. Regime: ^VIX close on the session before session 1.

Usage: python -I verify_ipo_skip_and_buy_later.py IPOS_CSV PANEL_IPO CORE OUT_JSON OUT_TXT
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

IPOS, PANEL, CORE, OUT_JSON, OUT_TXT = sys.argv[1:6]
FT0, FT1 = pd.Timestamp("2022-01-13"), pd.Timestamp("2026-07-30")   # registered first-trade window

lines: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- data
ipos = pd.read_csv(IPOS)
ipos["ftd"] = pd.to_datetime(ipos["first_trade_date"])
px = pd.read_parquet(PANEL)
core = pd.read_parquet(CORE)
for d in (px, core):
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
cal = pd.DatetimeIndex(sorted(core.loc[core["ticker"] == "SPY", "date"].unique()))
qqq = core[core["ticker"] == "QQQ"].set_index("date")["adj_close"].sort_index()
vix = core[core["ticker"] == "^VIX"].set_index("date")["close"].sort_index()
say(f"calendar: {len(cal)} SPY sessions {cal[0].date()} .. {cal[-1].date()}; QQQ bars {len(qqq)}; VIX bars {len(vix)}")
assert qqq.index.is_unique and vix.index.is_unique

adj = {t: g.set_index("date")["adj_close"].sort_index() for t, g in px.groupby("ticker")}
raw = {t: g.set_index("date")["close"].sort_index() for t, g in px.groupby("ticker")}


def pos(d):
    i = cal.searchsorted(d)
    return int(i) if i < len(cal) and cal[i] == d else None


def event_rows(tiers):
    out, dropped = [], []
    for r in ipos[ipos["tier"].isin(tiers)].itertuples():
        t, d = r.ticker, r.ftd
        if not (FT0 <= d <= FT1):
            dropped.append((t, str(d.date()), "first trade outside registered window"))
            continue
        i1 = pos(d)
        if i1 is None:
            dropped.append((t, str(d.date()), "first_trade_date not a SPY session"))
            continue
        s = adj.get(t)
        if s is None or d not in s.index or not np.isfinite(s.get(d, np.nan)) or s.get(d) <= 0:
            first = None if s is None or s.empty else str(s.index.min().date())
            dropped.append((t, str(d.date()), f"no valid bar on first_trade_date (first bar {first})"))
            continue
        row = {"ticker": t, "tier": r.tier, "ftd": d, "i1": i1, "proceeds": float(r.gross_proceeds_base_usd),
               "still_listed": r.still_listed, "vix_prev": float(vix.get(cal[i1 - 1], np.nan))}
        for h in (21, 61):
            j = i1 + h - 1
            if j >= len(cal):
                row[f"ar{h}"] = np.nan
                row[f"miss{h}"] = "beyond data"
                continue
            dx = cal[j]
            p0, p1 = s.get(d, np.nan), s.get(dx, np.nan)
            q0, q1 = qqq.get(d, np.nan), qqq.get(dx, np.nan)
            ok = all(np.isfinite(v) and v > 0 for v in (p0, p1, q0, q1))
            row[f"exit{h}"] = dx
            row[f"r{h}"] = p1 / p0 - 1 if ok else np.nan
            row[f"q{h}"] = q1 / q0 - 1 if ok else np.nan
            row[f"ar{h}"] = (p1 / p0 - 1) - (q1 / q0 - 1) if ok else np.nan
            rw = raw[t]
            row[f"rawpx{h}"] = rw.get(dx, np.nan) / rw.get(d, np.nan) - 1
            row[f"miss{h}"] = "" if ok else f"missing price at {dx.date()}"
        out.append(row)
    return pd.DataFrame(out), dropped


def cluster(i0, k):
    """Non-chaining: episode starts at the first unassigned event in date order; events whose session index is
    within k sessions after that start join it."""
    i0 = np.asarray(i0, int)
    order = np.argsort(i0, kind="stable")
    ep = np.empty(len(i0), int)
    g, start = -1, None
    for j in order:
        if start is None or i0[j] - start > k:
            g += 1
            start = i0[j]
        ep[j] = g
    return ep


def tstat(y):
    y = np.asarray(y, float)
    n = len(y)
    if n < 2:
        return float("nan"), float("nan")
    sd = y.std(ddof=1)
    t = y.mean() / (sd / math.sqrt(n))
    return float(t), float(stats.t.cdf(t, n - 1))     # one-sided p for mean < 0


def episodes(E, col, k=5):
    E = E.dropna(subset=[col]).copy()
    E["ep"] = cluster(E["i1"].to_numpy(), k)
    E = E.sort_values(["i1", "ticker"])
    g = E.groupby("ep")
    ep = pd.DataFrame({
        "start": g["ftd"].min(), "i_start": g["i1"].min(), "i_last": g["i1"].max(), "n": g.size(),
        "members": g["ticker"].apply(lambda s: ",".join(s)), "v": g[col].mean(),
        # regime of the episode = VIX on the session before its earliest event
        "vix": g.apply(lambda x: x.sort_values("i1")["vix_prev"].iloc[0], include_groups=False)})
    return E, ep.sort_values("i_start").reset_index(drop=True)


def summarize(E, col, label, k=5, regime=True):
    E2, ep = episodes(E, col, k)
    y = ep["v"].to_numpy(float)
    t, p = tstat(y)
    npos, nneg = int((y > 0).sum()), int((y < 0).sum())
    out = {"label": label, "n_events": int(len(E2)), "n_episodes": int(len(y)), "mean_pct": 100 * y.mean(),
           "median_pct": 100 * float(np.median(y)), "t": t, "p_one_sided_lt0": p,
           "share_ep_below0": nneg / len(y), "events_below0": int((E2[col] < 0).sum()),
           "event_mean_pct": 100 * E2[col].mean(), "event_median_pct": 100 * E2[col].median(),
           "sign_test_p_one": float(stats.binomtest(nneg, npos + nneg, 0.5, alternative="greater").pvalue)}
    if regime:
        calm, vol = ep[ep["vix"] < 20], ep[ep["vix"] >= 20]
        for nm, part in (("calm", calm), ("volatile", vol)):
            yy = part["v"].to_numpy(float)
            r = {"n": int(len(yy))}
            if len(yy):
                r["mean_pct"] = 100 * yy.mean()
            if len(yy) >= 2:
                r["t"] = tstat(yy)[0]
            if len(yy) and len(yy) <= 6:
                r["episodes"] = [(str(a.start.date()), a.members, round(a.vix, 2), round(100 * a.v, 2))
                                 for a in part.itertuples()]
            out[nm] = r
        if len(calm) >= 2 and len(vol) >= 2:
            w = stats.ttest_ind(calm["v"], vol["v"], equal_var=False)
            out["welch_calm_minus_volatile"] = {"diff_pct": 100 * (calm["v"].mean() - vol["v"].mean()),
                                                "t": float(w.statistic)}
        else:
            out["welch_calm_minus_volatile"] = "not computable (a group has fewer than 2 episodes)"
    return out, E2, ep


def fmt(o):
    s = (f"{o['label']}: events {o['n_events']}, episodes {o['n_episodes']}, mean {o['mean_pct']:+.3f}%, "
         f"median {o['median_pct']:+.3f}%, t {o['t']:+.3f}, p(mean<0) {o['p_one_sided_lt0']:.4f}, "
         f"episodes<0 {o['share_ep_below0']:.0%}, events<0 {o['events_below0']}, sign p {o['sign_test_p_one']:.3f}, "
         f"event mean {o['event_mean_pct']:+.3f}%")
    if "calm" in o:
        c, v = o["calm"], o["volatile"]
        s += (f"\n    calm n {c['n']} mean {c.get('mean_pct', float('nan')):+.3f}% t {c.get('t', float('nan')):+.3f}"
              f" | volatile n {v['n']} mean {v.get('mean_pct', float('nan')):+.3f}% t {v.get('t', float('nan')):+.3f}"
              f" | Welch {o['welch_calm_minus_volatile']}")
        for nm in ("calm", "volatile"):
            if "episodes" in o[nm]:
                s += f"\n    {nm} episodes: {o[nm]['episodes']}"
    return s


R = {}
# ---------------------------------------------------------------- main sample
P, dropP = event_rows(["primary"])
say("\nPRIMARY drops before returns:", dropP)
say("primary events with bars:", len(P), "missing at s21:", P.loc[P["miss21"] != "", ["ticker", "miss21"]].values.tolist(),
    "missing at s61:", P.loc[P["miss61"] != "", ["ticker", "miss61"]].values.tolist())
main, Em, epm = summarize(P, "ar21", "MAIN s1->s21 close, k=5")
say("\n" + fmt(main))
R["main"] = main
say("\nEvents (session-1 close -> session-21 close):")
for r in Em.sort_values("ftd").itertuples():
    say(f"  {r.ticker:5s} {r.ftd.date()} exit {r.exit21.date()} ep {r.ep:2d} VIXprev {r.vix_prev:6.2f} "
        f"IPO {100*r.r21:+8.2f}% QQQ {100*r.q21:+7.2f}% AR {100*r.ar21:+8.2f}% raw-close {100*r.rawpx21:+8.2f}% "
        f"proceeds ${r.proceeds/1e9:.2f}B")
say("\nEpisodes:")
for r in epm.itertuples():
    say(f"  {r.Index:2d} {r.start.date()} n {r.n} [{r.members}] VIX {r.vix:.2f} v {100*r.v:+.2f}%")
R["main_events"] = Em[["ticker", "ftd", "exit21", "ep", "vix_prev", "r21", "q21", "ar21", "rawpx21"]].assign(
    ftd=lambda x: x.ftd.astype(str), exit21=lambda x: x.exit21.astype(str)).to_dict("records")

# regime split robustness: VIX by event row order instead of earliest event (only matters for multi-event episodes)
multi = epm[epm["n"] > 1]
say("\nMulti-event episodes (VIX of each member on its own previous session):")
for r in multi.itertuples():
    mem = Em[Em["ep"] == Em.loc[Em["ticker"] == r.members.split(",")[0], "ep"].iloc[0]]
    say(f"  {r.start.date()} {[(a.ticker, str(a.ftd.date()), round(a.vix_prev, 2)) for a in mem.itertuples()]}")

# ---------------------------------------------------------------- robustness
o, _, _ = summarize(P, "ar61", "R1 60-session horizon s1->s61")
say("\n" + fmt(o)); R["r1_h60"] = o
S, dropS = event_rows(["primary", "secondary"])
say("\nPRIMARY+SECONDARY drops before returns:", dropS)
say("missing at s21:", S.loc[S["miss21"] != "", ["ticker", "miss21"]].values.tolist())
o, Es, eps = summarize(S, "ar21", "R2a add secondary tier")
say(fmt(o)); R["r2a_secondary"] = o
o, _, _ = summarize(P[P["ftd"].dt.year < 2026], "ar21", "R2b drop 2026 IPOs")
say("\n" + fmt(o)); R["r2b_drop2026"] = o
o, E20, ep20 = summarize(P, "ar21", "R3a 20-session non-chaining episodes", k=20)
say("\n" + fmt(o)); R["r3a_k20"] = o
say("  k=20 episodes:")
for r in ep20.itertuples():
    say(f"   {r.start.date()} idx {r.i_start}-{r.i_last} n {r.n} [{r.members}] v {100*r.v:+.2f}%")
# overlap check: window of an event spans [i1, i1+20]; does any member window of episode e overlap any of e+1?
ov = []
for a, b in zip(ep20.itertuples(), list(ep20.itertuples())[1:]):
    if a.i_last + 20 > b.i_start:
        ov.append((str(a.start.date()), str(b.start.date()), int(a.i_last + 20 - b.i_start)))
say("  adjacent k=20 episode pairs whose member windows overlap (pair, sessions of overlap):", ov)
R["r3a_overlaps"] = ov

# drop the two episodes most in the predicted direction (lowest values)
for k, (lab, ep_) in {5: ("main k=5", epm), 20: ("k=20", ep20)}.items():
    low2 = ep_.nsmallest(2, "v")
    keep = ep_.drop(low2.index)["v"].to_numpy(float)
    t, p = tstat(keep)
    o = {"label": f"R3b drop two lowest episodes ({lab})", "dropped": low2[["members", "v"]].assign(
        v=lambda x: 100 * x.v).values.tolist(), "n_episodes": len(keep), "mean_pct": 100 * keep.mean(), "t": t, "p": p}
    say(f"\nR3b ({lab}): dropped {o['dropped']}; {len(keep)} episodes, mean {o['mean_pct']:+.3f}%, t {t:+.3f}, p {p:.4f}")
    R[f"r3b_{k}"] = o

# ---------------------------------------------------------------- influence / descriptive
say("\nInfluence: leave-one-episode-out on main (largest moves):")
y = epm["v"].to_numpy(float)
loo = []
for i in range(len(y)):
    yy = np.delete(y, i)
    loo.append((epm.loc[i, "members"], 100 * y[i], 100 * yy.mean(), tstat(yy)[0]))
loo.sort(key=lambda x: x[3])
for row in loo[:3] + loo[-3:]:
    say(f"  drop {row[0]:12s} (v {row[1]:+7.2f}%) -> mean {row[2]:+.2f}% t {row[3]:+.2f}")
R["loo"] = loo
# post-hoc mirror: drop the two highest episodes
hi2 = epm.nlargest(2, "v")
keep = epm.drop(hi2.index)["v"].to_numpy(float)
t, p = tstat(keep)
say(f"Post hoc (not registered): drop two highest episodes {hi2['members'].tolist()} -> n {len(keep)}, "
    f"mean {100*keep.mean():+.2f}%, t {t:+.2f}, p {p:.4f}")
R["posthoc_drop_top2"] = {"dropped": hi2["members"].tolist(), "mean_pct": 100 * keep.mean(), "t": t, "p": p}
# winsorized / rank-based companions
say(f"Wilcoxon signed-rank one-sided (episodes, mean<0): p {stats.wilcoxon(y, alternative='less').pvalue:.4f}")
# raw price
say(f"Raw adj price s1->s21: mean {100*Em['r21'].mean():+.2f}%, median {100*Em['r21'].median():+.2f}%, "
    f"below first close {(Em['r21'] < 0).sum()} of {len(Em)}; raw close-only (unadjusted) mean "
    f"{100*Em['rawpx21'].mean():+.2f}%")
big = Em[Em["proceeds"] >= 2e9]["ar21"]; small = Em[Em["proceeds"] < 2e9]["ar21"]
w = stats.ttest_ind(big, small, equal_var=False)
say(f">= $2B base: n {len(big)} mean {100*big.mean():+.2f}% event t {tstat(big)[0]:+.2f}; < $2B: n {len(small)} mean "
    f"{100*small.mean():+.2f}%; Welch t {w.statistic:+.2f}")
R["raw"] = {"mean": 100 * Em["r21"].mean(), "median": 100 * Em["r21"].median(), "below": int((Em["r21"] < 0).sum())}
R["drops"] = {"primary": dropP, "with_secondary": dropS}

json.dump(R, open(OUT_JSON, "w"), indent=1, default=str)
open(OUT_TXT, "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- extra integrity checks (appended)
say("\nData integrity: first bar in panel vs first_trade_date, and bars before it:")
bad = []
for r in Em.itertuples():
    s = adj[r.ticker]
    if s.index.min() != r.ftd:
        bad.append((r.ticker, str(s.index.min().date()), str(r.ftd.date())))
say("  events whose first panel bar is not the first_trade_date:", bad)
gaps = []
for r in Em.itertuples():
    win = cal[r.i1: r.i1 + 21]
    miss = [str(d.date()) for d in win if d not in adj[r.ticker].index]
    if miss:
        gaps.append((r.ticker, miss))
say("  events with missing bars inside sessions 1..21:", gaps)
say("  max |adj-return - raw-close-return| over events:", float((Em["r21"] - Em["rawpx21"]).abs().max()))
c = raw["CRCL"]
say(f"  CRCL close {c.get(pd.Timestamp('2025-06-05'))} on 2025-06-05, {c.get(pd.Timestamp('2025-07-07'))} on 2025-07-07, "
    f"max close in window {c.loc['2025-06-05':'2025-07-07'].max()}")

# KVUE (delisted, no first-day bar): AR it would need, as a 27th episode, to turn the main result
y = epm["v"].to_numpy(float)
for target in (0.0, -1.0, -1.7):
    lo, hi = -0.99, 0.5
    f = (lambda x: np.append(y, x).mean()) if target == 0.0 else (lambda x: tstat(np.append(y, x))[0])
    if f(lo) > target:
        say(f"  KVUE break-even for {'mean 0' if target == 0 else f't {target}'}: not reachable even at AR -99%")
        continue
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= target else (lo, mid)   # f increases in x: keep the largest x with f <= target
    say(f"  KVUE as a 27th episode would need AR <= {100*lo:.1f}% for {'mean < 0' if target == 0 else f't <= {target}'}")

# not registered: the three still-listed primary names with a late first bar, entered at their first available close
extra = []
for t in ("CRBG", "KLAR", "INIO"):
    r = ipos[ipos["ticker"] == t].iloc[0]
    i1 = pos(r.ftd)
    s = adj[t]
    d0 = s.index.min()
    j = i1 + 20
    ar = (s[cal[j]] / s[d0] - 1) - (qqq[cal[j]] / qqq[d0] - 1)
    extra.append({"ticker": t, "tier": "primary", "ftd": r.ftd, "i1": i1, "proceeds": float(r.gross_proceeds_base_usd),
                  "still_listed": r.still_listed, "vix_prev": float(vix[cal[i1 - 1]]), "ar21": ar})
    say(f"  not registered: {t} entry {d0.date()} (first bar) exit {cal[j].date()} AR {100*ar:+.2f}%")
Px = pd.concat([P, pd.DataFrame(extra)], ignore_index=True)
o, _, _ = summarize(Px, "ar21", "Not registered: main + CRBG/KLAR/INIO from first available close")
say(fmt(o)); R["nonreg_plus3"] = o

# ANT for reference only
ant = core[core["ticker"] == "ANT"].set_index("date")["adj_close"].sort_index()
a0, a1 = ant.index.min(), ant.index.max()
n_s = pos(a1) - pos(a0) + 1
say(f"ANT reference: first bar {a0.date()}, last {a1.date()} (session {n_s}); AR from first close "
    f"{100*((ant[a1]/ant[a0]-1)-(qqq[a1]/qqq[a0]-1)):+.2f}% (raw {100*(ant[a1]/ant[a0]-1):+.2f}%)")

# cross-check with the registered helper (imported read-only; its save() is never called)
sys.path.insert(0, str(__import__("pathlib").Path(IPOS).resolve().parents[1] / "analysis"))
import common  # noqa: E402
for lab, D, k in (("main", P, 5), ("secondary", S, 5), ("k20", P, 20)):
    D = D.dropna(subset=["ar21"]).reset_index(drop=True)
    r = common.episode_test(D["ar21"], D["i1"], D["ftd"], -1, k=k, entry_vix=D["vix_prev"], label=lab)
    say(f"common.episode_test {lab}: events {r['n_events']} episodes {r['n_episodes']} mean {100*r['mean']:+.3f}% "
        f"t {r['t']:+.3f} p {r['p_one']:.4f} sign p {r['p_sign_one']:.3f} wcb p {r['p_wcb_one']:.3f} (G {r['wcb_G']}) "
        f"calm {r.get('calm')} volatile {r.get('volatile')} diff {r.get('calm_minus_volatile')}")
    R[f"common_{lab}"] = {k2: v for k2, v in r.items() if k2 != "episodes"}

json.dump(R, open(OUT_JSON, "w"), indent=1, default=str)
open(OUT_TXT, "w").write("\n".join(lines) + "\n")
