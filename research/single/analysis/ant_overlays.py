"""ANT event overlays for the path model: empirical-Bayes (normal-normal) shrinkage of each panel effect toward 0,
spread evenly over the ANT sessions that remain in its window. A forecast input, not a test.

Prior sd tau per effect family is an ASSUMPTION (labelled in the output), set from the size of the effect in the
published literature: lock-up windows 2%, index-addition windows 1%, initiation drift 1.5%, first-earnings run-up 2%,
long-run IPO alpha 0.05%/day. Posterior mean m = x tau^2/(tau^2+se^2); posterior sd sqrt(tau^2 se^2/(tau^2+se^2)).
Dose: if the lock-up dose regression (sqrt form) has |t_b| >= 2, the lock-up mean is scaled by the fitted value at
ANT's dose over the fitted value at the panel median dose (capped at 3x); else no dose scaling.
Event-day variance: first earnings |AR0| from the panel (mean |AR| x sqrt(pi/2) as the sd), added as extra variance
on the scenario reaction day; lock-up and index days get none (no evidence asked for it).
python -I ant_overlays.py [earnings_release_date=2027-02-24]  -> results/ant/overlays.json
"""
from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import paths as P  # noqa: E402

REL = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp("2027-02-24")   # scenario: release after close
T1 = C.RES / "tier1"
dates = P.trading_dates("2026-12-15", 65, P.NYSE_HOLIDAYS_2026_2027)
cal_hist = pd.DatetimeIndex(pd.read_parquet(C.ST / "data" / "core.parquet").query("ticker == 'SPY'")["date"].sort_values().unique())
allcal = cal_hist.append(dates).unique().sort_values()


def J(name):
    f = T1 / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def shrink(x, se, tau):
    w = tau ** 2 / (tau ** 2 + se ** 2)
    return float(x * w), float(math.sqrt(tau ** 2 * se ** 2 / (tau ** 2 + se ** 2))), float(w)


def at(d0, off):
    i = int(allcal.searchsorted(pd.Timestamp(d0)))
    j = i + off
    return allcal[j] if 0 <= j < len(allcal) else None


events, notes = [], []


def spread(label, family, d0, a, b, x, se, tau, scale=1.0):
    """Spread the shrunk window mean over days a..b around d0; keep only days inside the simulation."""
    m, s, w = shrink(x, se, tau)
    m0 = m
    m *= scale
    days = [at(d0, k) for k in range(a, b + 1)]
    live = [d for d in days if d is not None and d >= dates[0] and d <= dates[-1]]
    per = math.log1p(m) / len(days)
    for d in live:
        events.append({"date": str(d.date()), "mean_shift": per, "extra_var": 0.0, "jump_prob": 0.0, "at": "intraday",
                       "label": f"{label} [{a},{b}]"})
    notes.append({"label": label, "family": family, "window": [a, b], "day0": str(pd.Timestamp(d0).date()),
                  "panel_mean": x, "panel_se": se, "tau_assumed": tau, "shrink_weight": w, "posterior_mean": m0, "applied_mean": m,
                  "posterior_sd": s, "dose_scale": scale, "ant_days_in_sim": len(live), "days_in_window": len(days),
                  "total_shift_in_sim": per * len(live)})


def se_of(d):
    if d is None:
        return None
    if "se" in d and d["se"]:
        return d["se"]
    return abs(d["mean"] / d["t"]) if d.get("t") else None


# ---- lock-ups (P1 primary sample; companion post [+2,+10])
p1, p1p, dose = J("P1"), J("P1_companion_post_2_10"), J("P1_dose")
scale_of = {}
ant_doses = {"2026-12-15": 303 / 1442, "2027-01-05": 303 / 1745, "2027-01-19": 353 / 2048, "2027-02-02": 353 / 2401}
fy_rel = at(REL, 2)                                                       # 2nd full trading day after the release
ant_doses[str(fy_rel.date())] = 1769 / 2754
if dose and "sqrt" in dose and abs(dose["sqrt"]["t_b"]) >= 2:
    a_, b_, med_d = dose["sqrt"]["a"], dose["sqrt"]["b"], dose["sqrt"]["dose_median"]
    base_fit = a_ + b_ * math.sqrt(med_d)
    for k, dz in ant_doses.items():
        scale_of[k] = float(np.clip((a_ + b_ * math.sqrt(dz)) / base_fit, 0.0, 3.0)) if base_fit != 0 else 1.0
for k in ant_doses:
    sc = scale_of.get(k, 1.0)
    if p1:
        spread(f"lock-up {k}", "P1", pd.Timestamp(k), -5, 1, p1["mean"], se_of(p1), 0.02, sc)
    if p1p:
        spread(f"lock-up {k} post", "P1 companion", pd.Timestamp(k), 2, 10, p1p["mean"], se_of(p1p), 0.02, sc)

# ---- Nasdaq-100 entry: remaining pre-close days and the post-entry window (descriptive profile)
prof = J("index_profile")
if prof:
    nd = prof["ndx_add"]
    d0 = pd.Timestamp("2026-12-18")
    spread("NDX entry pre", "NDX profile CAR[-3,0]", d0, -3, 0, nd["CAR[-3,0]"]["mean"], nd["CAR[-3,0]"]["se"], 0.01)
    spread("NDX entry post", "NDX profile CAR[1,3]", d0, 1, 3, nd["CAR[1,3]"]["mean"], nd["CAR[1,3]"]["se"], 0.01)
    rest = nd["CAR[1,10]"]["mean"] - nd["CAR[1,3]"]["mean"]
    spread("NDX entry post 4-10", "NDX profile CAR[4,10] (difference)", d0, 4, 10, rest, nd["CAR[1,10]"]["se"], 0.01)

# ---- initiations (companion post [+1,+10]); day 0 = 2026-12-14
p5p = J("P5_companion_post_1_10")
if p5p:
    spread("initiations post", "P5 companion", pd.Timestamp("2026-12-14"), 1, 10, p5p["mean"], se_of(p5p), 0.015)

# ---- first earnings (scenario): run-up [-5,-1] and reaction-day variance
rx = at(REL, 1)                                                           # after-close release -> next session reacts
p6, p6a = J("P6"), J("P6_companion_abs_ar0")
if p6:
    spread("first earnings run-up (scenario)", "P6", rx, -5, -1, p6["mean"], se_of(p6), 0.02)
if p6a and rx is not None and dates[0] <= rx <= dates[-1]:
    sd0 = p6a["mean_abs_ar0"] * math.sqrt(math.pi / 2.0)
    events.append({"date": str(rx.date()), "mean_shift": 0.0, "extra_var": sd0 ** 2, "jump_prob": 0.0, "at": "open",
                   "label": "first earnings reaction (scenario)"})
    notes.append({"label": "first earnings reaction variance", "family": "P6 companion |AR0|",
                  "day0": str(rx.date()), "sd_added": sd0, "note": "extra variance at the open gap; scenario date"})

# ---- long-run IPO alpha (P11), sessions 20-120 -> every simulated session from ANT session 20 on
p11 = J("P11")
if p11:
    se = abs(p11["alpha"] / p11["t_alpha"])
    m, s, w = shrink(p11["alpha"], se, 0.0005)
    first_trade = pd.Timestamp("2026-11-19")
    k0 = int(allcal.searchsorted(first_trade))
    for d in dates:
        age = int(allcal.searchsorted(d)) - k0 + 1
        if 20 <= age <= 120:
            events.append({"date": str(d.date()), "mean_shift": math.log1p(m), "extra_var": 0.0, "jump_prob": 0.0,
                           "at": "intraday", "label": "IPO long-run alpha (P11)"})
    notes.append({"label": "IPO long-run alpha", "family": "P11", "panel_alpha_daily": p11["alpha"], "se": se,
                  "tau_assumed": 0.0005, "shrink_weight": w, "posterior_daily": m, "posterior_sd": s})

# merge same-day events (sum mean shifts and extra variances)
by = {}
for e in events:
    k = (e["date"], e["at"])
    if k not in by:
        by[k] = dict(e)
    else:
        by[k]["mean_shift"] += e["mean_shift"]
        by[k]["extra_var"] += e["extra_var"]
        by[k]["label"] += " + " + e["label"]
merged = sorted(by.values(), key=lambda e: e["date"])
tot = sum(e["mean_shift"] for e in merged)
out = {"version": f"ov1-{REL.date()}", "earnings_release_scenario": str(REL.date()),
       "fy26_release_day0": str(fy_rel.date()), "ant_doses": ant_doses, "dose_scale": scale_of,
       "events": merged, "notes": notes, "total_log_shift_to_2027-03-19": tot}
(C.RES / "ant").mkdir(parents=True, exist_ok=True)
(C.RES / "ant" / "overlays.json").write_text(json.dumps(out, indent=1))
for n in notes:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in n.items()})
print("events", len(merged), "total log shift", round(tot, 4))
