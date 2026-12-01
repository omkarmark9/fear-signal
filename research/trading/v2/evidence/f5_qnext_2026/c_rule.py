"""How informative is a P-F5 pass about q's event, and does the reviewer's proposed condition protect q?
Worlds = the observed daily series of the two out-of-sample windows (2026; dev walk-forward), as is and with
the tail-status part (and the Brier gain) recentred to exactly zero, keeping P-F5's total mean unchanged.
Each draw: 400 sessions, stationary bootstrap (mean block 10), P-F5 statistic built exactly as
pipeline.challenger_comparison (day sums, NW(10)).  Descriptive simulation; nothing is fitted or selected."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from f5common import OUT  # noqa: E402  (puts the repository's src on the path)
from fearsignal import stats  # noqa: E402

rng = np.random.default_rng(20261201)
B, L, MB = 4000, 400, 10


def sb_index(n, L, mb):
    idx = np.empty(L, int)
    i = rng.integers(n)
    for k in range(L):
        if k and rng.random() < 1 / mb:
            i = rng.integers(n)
        idx[k] = i
        i = (i + 1) % n
    return idx


def stat(sum_day, n):
    g = sum_day.sum() / n.sum()
    se = stats.newey_west_se_mean(sum_day, 10) * len(sum_day) / n.sum()
    return g, g / se


def world(path, null_tail):
    z = np.load(path)
    n = z["n"].astype(float)
    sLS, sB = z["dLS"] * n, z["dB"] * n
    sC = sLS - sB
    br = z["dbrier"].copy()
    if null_tail:
        gB = sB.sum() / n.sum()
        sB = sB - gB * n
        sC = sC + gB * n           # total unchanged
        br = br - br.mean()
    return n, sB + sC, sB, br


for name, path in (("2026 (dev-fit F5 vs v2 S1)", "a_2026_daily.npz"), ("dev walk-forward (out of fold)", "b_devwf_daily.npz")):
    for null_tail in (False, True):
        n, sLS, sB, br = world(os.path.join(OUT, path), null_tail)
        g0, t0 = stat(sLS, n)
        gb0, tb0 = stat(sB, n)
        res = []
        for _ in range(B):
            ix = sb_index(len(n), L, MB)
            _, tL = stat(sLS[ix], n[ix])
            gB, tB = stat(sB[ix], n[ix])
            brm = br[ix].mean()
            tbr = brm / stats.newey_west_se_mean(br[ix], 5)
            res.append((tL > 1.645, gB > 0, brm > 0, tB > 1.645, tbr > 1.645))
        r = np.array(res)
        p = r[:, 0]
        print(f"\n[{name}; tail part {'recentred to 0' if null_tail else 'as observed'}] population: P-F5 gain {g0:+.5f}/obs, "
              f"tail-status part {gb0:+.5f}/obs, daily Brier gain {br.mean():+.2e}")
        print(f"  P(P-F5 passes at N=400) = {p.mean():.3f}")
        if p.any():
            print(f"  given a pass: P(tail log-loss gain > 0) {r[p,1].mean():.3f}; P(Brier gain > 0) {r[p,2].mean():.3f}; "
                  f"P(both > 0: reviewer's condition) {(r[p,1] & r[p,2]).mean():.3f}; "
                  f"P(tail part one-sided p<0.05) {r[p,3].mean():.3f}; P(Brier gain one-sided p<0.05) {r[p,4].mean():.3f}")
            print(f"  unconditional: P(pass and reviewer's condition) {(p & r[:,1] & r[:,2]).mean():.3f}; "
                  f"P(pass and tail part p<0.05) {(p & r[:,3]).mean():.3f}")
