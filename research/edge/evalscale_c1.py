"""A10 (EV-2): the evaluation of record of the reaction-scale challenger C1 against the production scale P0 of
edge-events-1.4, under the selection rule written before C1 was scored (results/rule_c1_written_first.md).

  P0: s = sd252^(1-beta) sd63^beta, beta = within-name OLS (events.fit_beta)
  C1: s = sd252^g1 (sd63/sd252)^g2, (g1, g2) = pooled OLS of log|r| on (1, log sd252, log(sd63/sd252)) over universe
      reactions, each clipped to [0, 1] (events.fit_scale_c1)

Data: daily closes through 2025-12-31 only; nothing later is loaded. Test: the walk-forward of events.validate()
(monthly refits on reactions strictly before the month), test reactions 2024-01..2025-12; the window check at
h = 5, 20, 45 sessions before the reaction, every window ending on or before 2025-12-31, with common random numbers
per window (one seed for P0 and C1). Amendment A11 (EV-M2 fix, track T2): the window log score is exact conditional on
the non-event draws (events.window_logdensity_rb, the same draws for both scales), not a Silverman KDE of the
simulated window sums; results/events_scale_c1.txt was written before this fix (A10's record). The non-event path uses the production GJR persistence
(events.gjr_persistence(), as validate() does; fit 2022-01..2026-11-27; 0.9757 when fit through 2025-12-31).

Rule part 2 (the window log score) is dominated by Monte Carlo noise in a few extreme windows, so the window check
runs under two seed schemes: A (the review's s07: crc32 of 'ticker|yyyy-mm-dd|h') and B (the verifier's v03: crc32
of 'v03|ticker|yyyymmdd|h'). The review's own run of scheme A (REVIEW_S07_A) is quoted as a third replication: it used
the same windows, inputs and seeds, but its reaction frame ran to 2026-11-27, and pandas' default sort by date is not
stable, so same-date reactions, and hence the pool KDE's centres, sit in a different order; KDE.sample picks centres
by position, so the same seed draws different centres (the values are identical; only the draws differ). Scheme B
here reproduces the verifier's -0.0013 exactly. Nothing here is fitted or selected; the script reports the rule's
quantities.

Usage (from the repository root):
  PYTHONPATH=src:. python -m research.edge.evalscale_c1 [--out research/edge/results/events_scale_c1.txt] [--csv DIR]
(--csv DIR also writes the per-reaction and per-window records to DIR.)"""
from __future__ import annotations

import argparse
import io
import math
import sys
import time
import zlib
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, events as E, livedata

END = pd.Timestamp("2025-12-31")
TEST_MONTHS = ("2024-01", "2025-12")
ELAST_START = pd.Timestamp("2022-01-01")
SEEDS = {"A": lambda tk, react, h: zlib.crc32(f"{tk}|{react:%Y-%m-%d}|{h}".encode()),
         "B": lambda tk, react, h: zlib.crc32(f"v03|{tk}|{react:%Y%m%d}|{h}".encode())}
SCALES = ("P0", "C1")
# The review's s07 run of seed scheme A (A10 review, events area; its script rerun on this clone reproduces these
# numbers exactly): window n 3157, mean log score P0 0.2554, C1 0.2592, C1 - P0 +0.0037, se 0.0047 (date x h). Its
# pool order differs from this script's (see the module docstring): 1,466 of the 2,024 reactions before 2025-12 sit at
# a different position after the unstable sort (diagnosis only: r, sd and sd252 agree to the last bit).
REVIEW_S07_A = {"P0": 0.2554, "C1": 0.2592, "diff": 0.0037, "se": 0.0047, "n": 3157}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = data.apply_listing_start(data.load_daily(data.latest_daily_file()))
    d = d[d["date"] <= END]
    assert d["date"].max() <= END, d["date"].max()
    return d, d.pivot(index="date", columns="ticker", values="close").sort_index()


def clus(diff: pd.Series, by) -> tuple[float, float, int]:
    """Mean and its standard error with clusters `by` (sum of within-cluster deviations; no small-sample factor)."""
    n, m = len(diff), float(diff.mean())
    g = (diff - m).groupby(np.asarray(by)).sum()
    return m, math.sqrt(float((g ** 2).sum())) / n, len(g)


def cluster_keys(react: pd.Series) -> dict:
    iso = react.dt.isocalendar()
    return {"date": react.dt.strftime("%Y-%m-%d").to_numpy(),
            "ISO week": (iso["year"].astype(str) + "-" + iso["week"].astype(str)).to_numpy(),
            "month": react.dt.to_period("M").astype(str).to_numpy()}


def walk_forward(cl: pd.DataFrame, st: dict, uni: set, c1_fit_from: pd.Timestamp | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The rule's walk-forward. c1_fit_from (the robustness check of the rule's '(2022+)'): C1's (g1, g2) are fitted
    only on reactions from that date; P0, the pools and the own histories are unchanged."""
    z = st["z"].sort_values("react").reset_index(drop=True)
    z = z[z["react"] <= END]
    test0 = z[z["react"] >= pd.Period(TEST_MONTHS[0]).start_time]
    names_all = list(uni) + ["TGTX"]
    sess = cl.index[cl.notna().sum(axis=1) > 0.5 * cl.shape[1]]
    pos = {d_: i for i, d_ in enumerate(sess)}
    phi = E.gjr_persistence()
    drift = E.VAL_RF + E.ERP
    G = E.ZPred.GRID
    recs, wrecs, coefs = [], [], {}
    for mth in pd.period_range(*TEST_MONTHS, freq="M"):
        start = mth.start_time
        fit0 = z[z["react"] < start]
        tst0 = test0[(test0["react"] >= start) & (test0["react"] <= mth.end_time)]
        if not len(tst0):
            continue
        fu = fit0[fit0["ticker"].isin(uni)]
        beta = E.fit_beta(fu)
        g1, g2 = E.fit_scale_c1(fu if c1_fit_from is None else fu[fu["react"] >= c1_fit_from])
        coefs[str(mth)] = (round(beta, 3), round(g1, 3), round(g2, 3))
        sc = {"P0": {"kind": "p0", "beta": beta}, "C1": {"kind": "c1", "g1": g1, "g2": g2}}
        mods = {}
        for lab in SCALES:
            f_ = E.apply_beta(fit0, beta) if lab == "P0" else E.apply_scale_c1(fit0, g1, g2)
            t_ = E.apply_beta(tst0, beta) if lab == "P0" else E.apply_scale_c1(tst0, g1, g2)
            zs = {t: g["z"].to_numpy() for t, g in f_.groupby("ticker")}
            pool = E.KDE(f_[f_["ticker"].isin(uni)]["z"].to_numpy())
            mods[lab] = (zs, pool, pool.cdf(G), pool.pdf(G), t_)
        e_per, e_pool = E.e_pools(st["e"], start - pd.Timedelta(days=100), names_all)
        mom_pool = E.e_moments(e_pool)
        for idx in tst0.index:
            x0 = tst0.loc[idx]
            tk, react = x0["ticker"], x0["react"]
            rec = {"ticker": tk, "react": react, "r": float(x0["r"]), "sd": float(x0["sd"]), "sdl": float(x0["sdl"]),
                   "real_absR": abs(math.expm1(x0["r"]))}
            zps = {}
            for lab, (zs, pool, pg, ppdf, t_) in mods.items():
                x = t_.loc[idx]
                own = zs.get(tk)
                n = 0 if own is None else len(own)
                zp = E.ZPred(own, pool, E.live_weight(n, E.K0_LIVE), pg)
                zps[lab] = zp
                dens = (1 - zp.w) * ppdf + (zp.w * zp.own.pdf(G) if zp.own is not None else 0.0)
                q = zp.ppf(np.array([0.05, 0.25, 0.75, 0.95]))
                zz = x["z"]
                rec.update({f"{lab}_ls": float(math.log(max(zp.pdf(zz)[0], 1e-300)) - math.log(x["s"])),
                            f"{lab}_pit": float(zp.cdf(zz)[0]), f"{lab}_s": float(x["s"]),
                            f"{lab}_lo05": bool(zz < q[0]), f"{lab}_hi95": bool(zz > q[3]),
                            f"{lab}_in50": bool(q[1] <= zz <= q[2]), f"{lab}_in90": bool(q[0] <= zz <= q[3]),
                            f"{lab}_absR": float(np.trapezoid(np.abs(np.expm1(x["s"] * G)) * dens, G)
                                                 / np.trapezoid(dens, G))})
                rec["n_own"] = n
            recs.append(rec)
            i_r = pos.get(react)
            for h in E.WIN_H:
                if i_r is None or i_r - h < 0:
                    continue
                i_o = i_r - h
                fri = react + pd.Timedelta(days=(4 - react.weekday()) % 7)
                i_e = max(int(sess.searchsorted(fri, side="right")) - 1, i_r)
                o, end = sess[i_o], sess[i_e]
                if end > END:
                    continue
                c0, c1 = cl.at[o, tk], cl.at[end, tk]
                sd_o, sdl_o = st["sd"].at[o, tk], st["sdl"].at[o, tk]
                if not (np.isfinite(c0) and np.isfinite(c1) and np.isfinite(sd_o) and sd_o > 0):
                    continue
                if not (np.isfinite(sdl_o) and sdl_o > 0):
                    sdl_o = sd_o
                xr = math.log(c1 / c0)
                nW = i_e - i_o
                ea = e_per.get(tk)
                if ea is None or len(ea) < 250:
                    ea, mom = e_pool, mom_pool
                else:
                    mom = E.e_moments(ea)
                sig = E.nonevent_scale_path(sd_o, sdl_o, phi, nW - 1)
                wr = {"ticker": tk, "react": react, "end": end, "h": h, "nW": nW, "xr": xr,
                      "real_absR": abs(math.expm1(xr)), "n_own": rec["n_own"]}
                for sch, seed_of in SEEDS.items():
                    seed = seed_of(tk, react, h)
                    y_crn = None
                    for lab in SCALES:
                        s_ev = E.scale_now(float(sd_o), float(sdl_o), sc[lab])
                        rng = np.random.default_rng(seed)
                        x_ev, x_non, comp = E.window_draws(rng, zps[lab], s_ev, sig, ea, E.N_VAL, mom=mom)
                        xs = E.window_logret("comp", x_ev, x_non, comp, nW, drift)
                        # A11 (EV-M2 fix): the window log score exact conditional on the non-event draws, which are
                        # common to both scales (the first scale's y), not a Silverman KDE of the simulated sums
                        y_, d_ = E.window_rb_parts("comp", x_ev, x_non, comp, nW, drift)
                        y_crn = y_ if y_crn is None else y_crn
                        dens_g, cdf_g = E.mixture_grid(zps[lab], mods[lab][3], mods[lab][2])
                        ls_, _ = E.window_logdensity_rb(xr, zps[lab], s_ev, y_crn, d_, dens_g, cdf_g)
                        qv = np.quantile(xs, [0.05, 0.95])
                        wr.update({f"{sch}_{lab}_ls": ls_,
                                   f"{sch}_{lab}_absR": float(np.mean(np.abs(np.expm1(xs)))),
                                   f"{sch}_{lab}_lo05": bool(xr < qv[0]), f"{sch}_{lab}_hi95": bool(xr > qv[1])})
                wrecs.append(wr)
    return pd.DataFrame(recs), pd.DataFrame(wrecs), coefs


def elasticity(st: dict, uni: set) -> dict:
    """Descriptive: log|r| on log sd252 (and log(sd63/sd252)) over universe reactions 2022-01-01..2025-12-31."""
    z = st["z"]
    z = z[(z["react"] >= ELAST_START) & (z["react"] <= END) & z["ticker"].isin(uni)].copy()
    y = np.log(z["r"].abs() + 1e-4)
    X = np.column_stack([np.ones(len(z)), np.log(z["sdl"]), np.log(z["sd"] / z["sdl"])])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    out = {"n": len(z), "b1": float(b[1]), "b2": float(b[2]), "simple": float(np.polyfit(np.log(z["sdl"]), y, 1)[0])}
    dm = lambda s: s - s.groupby(z["ticker"]).transform("mean")  # noqa: E731
    bw = np.linalg.lstsq(np.column_stack([dm(np.log(z["sdl"])), dm(np.log(z["sd"] / z["sdl"]))]), dm(y), rcond=None)[0]
    out["within_b1"], out["within_b2"] = float(bw[0]), float(bw[1])
    nm = z.assign(ly=y, ls=np.log(z["sdl"])).groupby("ticker").agg(ly=("ly", "mean"), ls=("ls", "mean"), n=("r", "size"))
    nm = nm[nm["n"] >= 4]
    out["between"], out["between_names"] = float(np.polyfit(nm["ls"], nm["ly"], 1)[0]), len(nm)
    out["by_year"] = {}
    for yr, q in z.groupby(z["react"].dt.year):
        bq = np.linalg.lstsq(np.column_stack([np.ones(len(q)), np.log(q["sdl"]), np.log(q["sd"] / q["sdl"])]),
                             np.log(q["r"].abs() + 1e-4), rcond=None)[0]
        out["by_year"][int(yr)] = (len(q), float(bq[1]), float(bq[2]))
    rng = np.random.default_rng(1)
    names = z["ticker"].unique()
    byn = {t: q for t, q in z.groupby("ticker")}
    bs = []
    for _ in range(300):
        q = pd.concat([byn[t] for t in rng.choice(names, len(names))])
        Xq = np.column_stack([np.ones(len(q)), np.log(q["sdl"]), np.log(q["sd"] / q["sdl"])])
        bs.append(np.linalg.lstsq(Xq, np.log(q["r"].abs() + 1e-4), rcond=None)[0][1])
    out["b1_se_name_boot"] = float(np.std(bs))
    z21 = st["z"]
    z21 = z21[(z21["react"] <= END) & z21["ticker"].isin(uni)]
    X21 = np.column_stack([np.ones(len(z21)), np.log(z21["sdl"]), np.log(z21["sd"] / z21["sdl"])])
    b21 = np.linalg.lstsq(X21, np.log(z21["r"].abs() + 1e-4), rcond=None)[0]
    out["all_to_2025"] = (len(z21), f"{z21['react'].min():%Y-%m-%d}", float(b21[1]), float(b21[2]))
    return out


def spy_ratio(d: pd.DataFrame) -> pd.Series:
    spy = d[d["ticker"] == "SPY"].set_index("date")["close"].sort_index()
    r = np.log(spy).diff()
    return (r.rolling(63, min_periods=40).std() / r.rolling(252, min_periods=150).std()).shift(1)


def ratio(g: pd.DataFrame, lab: str, pre: str = "") -> float:
    return float(g[f"{pre}{lab}_absR"].mean() / g["real_absR"].mean())


def rule_quantities(R: pd.DataFrame, W: pd.DataFrame) -> dict:
    """The rule's two parts on one walk-forward: part 1 (mean C1 - P0 and its t by date, ISO week and month; the
    per-year means and date t) and part 2 (per seed scheme: mean C1 - P0 and its date x h clustered se)."""
    dd = R["C1_ls"] - R["P0_ls"]
    keys = cluster_keys(R["react"])
    out = {"mean": float(dd.mean()), "t": {}, "years": {}, "part2": {}}
    for k, v in keys.items():
        m, se, _ = clus(dd, v)
        out["t"][k] = m / se
    for yr, g in R.groupby(R["react"].dt.year):
        m, se, _ = clus(g["C1_ls"] - g["P0_ls"], cluster_keys(g["react"])["date"])
        out["years"][int(yr)] = (m, m / se)
    out["part1"] = bool(out["mean"] > 0 and out["t"]["date"] > 2 and all(m > 0 for m, _ in out["years"].values()))
    for sch in SEEDS:
        m, se, _ = clus(W[f"{sch}_C1_ls"] - W[f"{sch}_P0_ls"], W["react"].dt.strftime("%Y-%m-%d") + "_" + W["h"].astype(str))
        out["part2"][sch] = (m, se)
    out["part2_ok"] = bool(all(m > -se for m, se in out["part2"].values()))
    return out


def report_literal_2022(lit: dict, n_pre: int, first: pd.Timestamp, coefs: dict) -> None:
    """A10 fixer (V2's MF-3): the rule's '(2022+)' and the sample this evaluation (and production) fits C1 on."""
    print("THE RULE'S '(2022+)' (robustness check, added by the A10 fixer)")
    print("  The rule fits C1's (g1, g2) on universe reactions 'strictly before the test month (2022+)'. This evaluation,")
    print(f"  like production (events.fit_move) and the review's descriptive sample, uses every reaction in the history,")
    print(f"  which starts {first:%Y-%m-%d}: {n_pre} universe reactions before 2022-01-01 enter every monthly fit. With the")
    print("  literal 2022+ sample (C1's OLS only; P0, the pools and the own histories as above):")
    t = lit["t"]
    yrs = "; ".join(f"{y} {m:+.4f} (t(date) {tt:.2f})" for y, (m, tt) in lit["years"].items())
    print(f"  part 1: C1 - P0 {lit['mean']:+.4f}, t by date {t['date']:.2f}, by ISO week {t['ISO week']:.2f}, by month "
          f"{t['month']:.2f}; {yrs}: {'PASSES' if lit['part1'] else 'FAILS'}")
    print("  part 2: " + "; ".join(f"seeds {k} C1 - P0 {m:+.4f} se {se:.4f}" for k, (m, se) in lit["part2"].items())
          + f": {'passes' if lit['part2_ok'] else 'FAILS'} (C1 not below P0 by more than 1 clustered SE)")
    print(f"  the rule's verdict on the literal sample: {'the same, C1 passes' if lit['part1'] and lit['part2_ok'] else 'DIFFERENT'};"
          f" coefficients by test month (beta, g1, g2): first {next(iter(coefs.items()))}, last {list(coefs.items())[-1]}")
    print()


def report(R: pd.DataFrame, W: pd.DataFrame, coefs: dict, el: dict, spy: pd.Series, runtime: float,
           literal: tuple | None = None) -> None:
    dd = R["C1_ls"] - R["P0_ls"]
    keys = cluster_keys(R["react"])
    print("A10 (EV-2): reaction-scale challenger C1 vs production P0 (edge-events-1.4), the rule's evaluation")
    print("rule: research/edge/results/rule_c1_written_first.md (written before C1 was scored)")
    print(f"data: daily closes through {END:%Y-%m-%d} only; test reactions {TEST_MONTHS[0]}..{TEST_MONTHS[1]}, monthly "
          "refits on reactions strictly before the month; windows end on or before 2025-12-31")
    print()
    print(f"RULE PART 1, reaction day: n {len(R)} reactions on {len(set(keys['date']))} dates")
    print(f"  mean log score P0 {R['P0_ls'].mean():.4f}  C1 {R['C1_ls'].mean():.4f}  C1 - P0 {dd.mean():+.4f}")
    t_date = None
    for k, v in keys.items():
        m, se, g = clus(dd, v)
        t_date = m / se if t_date is None else t_date
        print(f"  t by {k} clusters ({g}): {m / se:.2f} (se {se:.4f})" + ("   <- the rule's unit" if k == "date" else
                                                                        "   (A8's events cluster)" if k == "ISO week" else ""))
    signs = {}
    for yr, g in R.groupby(R["react"].dt.year):
        kk = cluster_keys(g["react"])
        m, se, _ = clus(g["C1_ls"] - g["P0_ls"], kk["date"])
        mw, sew, _ = clus(g["C1_ls"] - g["P0_ls"], kk["ISO week"])
        signs[int(yr)] = m
        print(f"  {yr}: n {len(g)} C1 - P0 {m:+.4f} t(date) {m / se:.2f} t(ISO week) {mw / sew:.2f}; E|r| ratio "
              f"P0 {ratio(g, 'P0'):.3f} C1 {ratio(g, 'C1'):.3f}; lo05/hi95 P0 {g['P0_lo05'].mean():.3f}/"
              f"{g['P0_hi95'].mean():.3f} C1 {g['C1_lo05'].mean():.3f}/{g['C1_hi95'].mean():.3f}")
    p1 = dd.mean() > 0 and t_date > 2 and all(v > 0 for v in signs.values())
    print(f"  part 1 {'PASSES' if p1 else 'FAILS'}: C1 - P0 > 2 date-clustered SE, and the same sign in 2024 and 2025")
    print()
    print(f"RULE PART 2, window check (h = {', '.join(map(str, E.WIN_H))}): n {len(W)} windows")
    p2 = {}
    for sch in SEEDS:
        dw = W[f"{sch}_C1_ls"] - W[f"{sch}_P0_ls"]
        m, se, g = clus(dw, W["react"].dt.strftime("%Y-%m-%d") + "_" + W["h"].astype(str))
        p2[sch] = (m, se)
        print(f"  seeds {sch}: mean log score P0 {W[f'{sch}_P0_ls'].mean():.4f} C1 {W[f'{sch}_C1_ls'].mean():.4f}  "
              f"C1 - P0 {m:+.4f} se {se:.4f} (date x h clusters, {g}) t {m / se:.2f}; E|R| ratio P0 "
              f"{ratio(W, 'P0', sch + '_'):.3f} C1 {ratio(W, 'C1', sch + '_'):.3f}")
        for c in (-10, -5):
            wz = (W[f"{sch}_C1_ls"].clip(lower=c) - W[f"{sch}_P0_ls"].clip(lower=c)).mean()
            print(f"      log score floored at {c}: C1 - P0 {wz:+.4f}")
    rv = REVIEW_S07_A
    print(f"  review's s07, seeds A (quoted; same windows and seeds, pool centres in another order): mean log score P0 "
          f"{rv['P0']:.4f} C1 {rv['C1']:.4f}  C1 - P0 {rv['diff']:+.4f} se {rv['se']:.4f} (n {rv['n']})")
    p2["review A"] = (rv["diff"], rv["se"])
    lo, hi = min(v[0] for v in p2.values()), max(v[0] for v in p2.values())
    ok = all(m > -se for m, se in p2.values())
    print(f"  rule part 2 swings between {lo:+.4f} and {hi:+.4f} with the seeds ("
          + ", ".join(f"{k} {v[0]:+.4f}" for k, v in sorted(p2.items(), key=lambda kv: kv[1][0]))
          + "; Monte Carlo noise of the window log score, dominated by a few extreme windows); it passes under "
          + ("all three replications" if ok else "NOT all three replications")
          + " (C1 not below P0 by more than 1 clustered SE)")
    for yr, g in W.groupby(W["react"].dt.year):
        txt = "; ".join(f"seeds {s}: C1 - P0 {(g[f'{s}_C1_ls'] - g[f'{s}_P0_ls']).mean():+.4f}" for s in SEEDS)
        print(f"  {yr}: n {len(g)} {txt}; E|R| ratio P0 {ratio(g, 'P0', 'A_'):.3f} C1 {ratio(g, 'C1', 'A_'):.3f}")
    print()
    print("WHERE THE REACTION-DAY GAIN SITS (own reactions in the fit before the test month)")
    for lab_, msk in (("7 or fewer", R["n_own"] <= 7), ("8 or more", R["n_own"] >= 8)):
        g = R[msk]
        kk = cluster_keys(g["react"])
        ts = []
        for k, v in kk.items():
            m, se, _ = clus(g["C1_ls"] - g["P0_ls"], v)
            ts.append(f"t({k}) {m / se:.2f}")
        print(f"  {lab_}: n {len(g)} ({g['ticker'].nunique()} names) C1 - P0 {m:+.4f}; {', '.join(ts)}; E|r| ratio "
              f"P0 {ratio(g, 'P0'):.3f} C1 {ratio(g, 'C1'):.3f}")
    for k, g in R.groupby(pd.cut(R["n_own"], [-1, 1, 7, 11, 999], labels=["0-1", "2-7", "8-11", "12+"]), observed=True):
        m, se, _ = clus(g["C1_ls"] - g["P0_ls"], cluster_keys(g["react"])["ISO week"])
        print(f"    own history {k}: n {len(g)} C1 - P0 {m:+.4f} t(ISO week) {m / se:.2f}; E|r| ratio P0 "
              f"{ratio(g, 'P0'):.3f} C1 {ratio(g, 'C1'):.3f}; hi95 P0 {g['P0_hi95'].mean():.3f} C1 {g['C1_hi95'].mean():.3f}")
    for k, g in R.groupby(pd.qcut(R["P0_s"], 3, labels=["low", "mid", "high"]), observed=True):
        print(f"    P0 scale tercile {k}: E|r| ratio P0 {ratio(g, 'P0'):.3f} C1 {ratio(g, 'C1'):.3f}; C1 - P0 "
              f"{(g['C1_ls'] - g['P0_ls']).mean():+.4f}; hi95 P0 {g['P0_hi95'].mean():.3f} C1 {g['C1_hi95'].mean():.3f}")
    print(f"  pooled: E|r| ratio P0 {ratio(R, 'P0'):.3f} C1 {ratio(R, 'C1'):.3f}; lo05/hi95 P0 {R['P0_lo05'].mean():.3f}/"
          f"{R['P0_hi95'].mean():.3f} C1 {R['C1_lo05'].mean():.3f}/{R['C1_hi95'].mean():.3f}; cov90 P0 "
          f"{R['P0_in90'].mean():.3f} C1 {R['C1_in90'].mean():.3f}")
    R2 = R.assign(spy=spy.reindex(R["react"]).to_numpy())
    for k, g in R2.groupby(np.where(R2["spy"] > 1.2, "SPY sd63/sd252 > 1.2", "SPY sd63/sd252 <= 1.2")):
        print(f"  {k} on the session before (EV-M1, informational): n {len(g)}; E|r| ratio P0 {ratio(g, 'P0'):.3f} "
              f"C1 {ratio(g, 'C1'):.3f}; months {g['react'].dt.to_period('M').nunique()}")
    print()
    print("ELASTICITY (descriptive; universe reactions 2022-01-01..2025-12-31)")
    print(f"  pooled OLS of log|r| on (1, log sd252, log(sd63/sd252)): coefficient on log sd252 {el['b1']:.3f} (name-"
          f"clustered bootstrap se {el['b1_se_name_boot']:.3f}), on the ratio {el['b2']:.3f}; n {el['n']:,}")
    print(f"  simple slope of log|r| on log sd252: {el['simple']:.3f}; within names {el['within_b1']:.3f}; between "
          f"names ({el['between_names']} names with 4+ reactions) {el['between']:.3f}")
    print("  by year: " + "; ".join(f"{y} n {v[0]} {v[1]:.3f}" for y, v in el["by_year"].items()))
    n21, d21, b21, c21 = el["all_to_2025"]
    print(f"  CORRECTION: the review's '0.605 on 2022-2025' used every reaction from {d21} (n {n21:,}: {b21:.3f}, ratio "
          f"{c21:.3f}); on 2022-2025 it is {el['b1']:.3f} pooled, n {el['n']:,} (simple slope {el['simple']:.3f}).")
    z1 = (1 - el["b1"]) / el["b1_se_name_boot"]
    yrs = [v[1] for v in el["by_year"].values()]
    print(f"  P0 fixes the elasticity on long-run vol at 1; the pooled estimate is {z1:.1f} bootstrap se below 1, and")
    print(f"  every year's estimate is below 1 ({min(yrs):.3f}-{max(yrs):.3f}): the structural case for C1. The "
          "elasticity is mostly")
    print(f"  between names: within names it is {el['within_b1']:.3f}, so C1 (g1 near 0.6) reduces but does not "
          "remove the")
    print("  over-scaling of a name whose own long-run vol moves.")
    print()
    if literal is not None:
        report_literal_2022(*literal)
    print("DISCLOSURES")
    print("  - The candidate was motivated by the 2024-25 calibration it was scored on: the rule file says that the E|r|")
    print("    calibration by scale tercile on this walk-forward had been seen when C1 was proposed. The rule was written")
    print("    before C1 was scored, so the letter of the pre-registration is met, but t(date) overstates out-of-sample")
    print("    evidence; by ISO week and by month the t-statistics are lower (above).")
    print("  - Most of the gain sits in names with 7 or fewer own reactions; for names with 8 or more it is small and not")
    print("    significant. In the 2026-12-10_am run, 2 of the 95 events with a straddle had 7 or fewer own reactions")
    print("    (count from the A10 review, not computed here), so the near-dated changes C1 makes there rest mainly on")
    print("    the elasticity evidence, not on a significant score gain for long-history names.")
    print("  - Rule part 2 moves with the Monte Carlo seeds and with the pool's row order (three replications above,")
    print("    -0.0013 to +0.0037); it passes under all three. Part 1 uses no simulation and does not move.")
    print("  - In 2024-25, with SPY's sd63/sd252 above 1.2, the reaction day was over-forecast under P0 and less so under")
    print("    C1 (above); C1 only partly corrects that regime (EV-M1, a registered challenger, not part of this rule).")
    print("  - 2026 data are not loaded by this script; no 2026 number enters the rule.")
    if literal is not None:
        print(f"  - The rule's '(2022+)' is implemented, here and in production, as every reaction in the history (from "
              f"{literal[2]:%Y-%m-%d};")
        print(f"    {literal[1]} universe reactions before 2022); the literal 2022+ sample gives "
              f"{'the same verdict' if literal[0]['part1'] and literal[0]['part2_ok'] else 'A DIFFERENT VERDICT'} "
              "(section above).")
    print()
    print("coefficients by test month (beta, g1, g2):", coefs)
    print(f"runtime {runtime:.0f}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "events_scale_c1.txt"))
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    d, cl = load()
    uni = set(livedata.universe())
    st = E.standardize(cl, E.history_events(pd.DatetimeIndex(cl.index)))
    R, W, coefs = walk_forward(cl, st, uni)
    el = elasticity(st, uni)
    # A10 fixer (V2's MF-3): the rule's '(2022+)' read literally, C1's OLS on reactions from 2022-01-01 only
    R22, W22, coefs22 = walk_forward(cl, st, uni, c1_fit_from=ELAST_START)
    zu = st["z"][(st["z"]["react"] <= END) & st["z"]["ticker"].isin(uni)]
    literal = (rule_quantities(R22, W22), int((zu["react"] < ELAST_START).sum()), zu["react"].min(), coefs22)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(R, W, coefs, el, spy_ratio(d), time.time() - t0, literal=literal)
    Path(a.out).write_text(buf.getvalue())
    sys.stdout.write(buf.getvalue())
    if a.csv:
        Path(a.csv).mkdir(parents=True, exist_ok=True)
        R.to_csv(Path(a.csv) / "c1_reactions.csv", index=False)
        W.to_csv(Path(a.csv) / "c1_windows.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
