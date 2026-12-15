"""Out-of-sample test of the ANT path-model recipe on analog IPOs, in calm and in volatile markets.

Each analog IPO (primary + secondary tiers, ANT excluded) with at least 82 sessions is forecast from the close of
its session 17 (ANT's age at the Dec 14 close) over the next 65 sessions, with the recipe of ant_pmodel.py:
  - path dynamics: the panel GJR-t + Kou-jump model (fit_panel), fitted LEAVE-ONE-YEAR-OUT: every IPO that first
    traded in the forecast IPO's calendar year is left out of the fit;
  - vol level: the vol regression of vol_forecast.py (log rv 18-60 on log rv 2-17, log rv 13-17, log VIX at
    session 17), also leave-one-year-out; per-path vol draws with the regression's residual sd net of sampling noise;
  - start state: 10-session Yang-Zhang range vol; drift 6% a year; no event overlays (the base model is tested).
Benchmarks: B1 driftless lognormal at the IPO's own close-to-close vol of sessions 2-17; B2 driftless lognormal at
the regression's median vol. Both get daily paths with Brownian-bridge highs for the barrier question.

Scores, per IPO: PIT and central-interval coverage of the log return at 4, 12, 27, 45 and 65 sessions; CRPS of the
log return; for the exit question (GTC +20% fills at the open if it gaps above, else at the limit; a close at or
below -15% stops out), the Brier score of P(target first) and P(stop first) within 45 sessions.
Regimes: calm = VIX below 20 at the forecast date, volatile = 20 or above. Forecast windows overlap in time, so
standard errors are clustered by forecast month. python -I pmodel_oos.py [n_paths]
"""
from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import norm  # noqa: E402

import common as C  # noqa: E402
from research.single import paths as P  # noqa: E402

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
AGE, H = 17, 65
HZ = [4, 12, 27, 45, 65]
BAR_WIN = 45
UP, DN = 1.20, 0.85
OUT = C.RES / "oos"
OUT.mkdir(parents=True, exist_ok=True)

px = C.load_prices()
cal = C.sessions(px)
vix = C.vix_series(px).reindex(cal).ffill()
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[(ipos.ticker != "ANT") & ipos.tier.isin(["primary", "secondary"])].copy()
ipos["first_trade_date"] = pd.to_datetime(ipos["first_trade_date"])
ipo_dates = {r.ticker: r.first_trade_date for r in ipos.itertuples()}

pan = px[px.ticker.isin(ipo_dates)][["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]].copy()
f = pan["adj_close"] / pan["close"]
for c in ("open", "high", "low", "close"):
    pan[c] = pan[c] * f
pan = pan.drop(columns=["adj_close"]).sort_values(["ticker", "date"])
pan = pan[pan["date"] >= pan["ticker"].map(ipo_dates)]
bars = {tk: g.set_index("date") for tk, g in pan.groupby("ticker")}


def rv(lr):
    lr = lr[np.isfinite(lr)]
    return float(np.sqrt(np.mean(lr ** 2) * 252.0))


def yang_zhang(o, h, l, c, c_prev, n=10):
    co = np.log(o[-n:] / c_prev[-n:])
    oc = np.log(c[-n:] / o[-n:])
    rs = np.log(h[-n:] / c[-n:]) * np.log(h[-n:] / o[-n:]) + np.log(l[-n:] / c[-n:]) * np.log(l[-n:] / o[-n:])
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return float(np.sqrt((np.var(co, ddof=1) + k * np.var(oc, ddof=1) + (1 - k) * np.mean(rs)) * 252.0))


# ------------------------------------------------------------------ per-IPO features and realized outcomes
rows = []
for tk, b in bars.items():
    b = b[~b.index.duplicated()].sort_index()
    if len(b) < 18:
        continue
    lr = np.log(b["close"]).diff().to_numpy()
    rec = {"tk": tk, "year": ipo_dates[tk].year, "first": ipo_dates[tk]}
    rec["rv_2_17"] = rv(lr[1:17])
    rec["rv_13_17"] = rv(lr[12:17])
    rec["origin"] = b.index[16]
    rec["vix17"] = float(vix.loc[b.index[16]])
    rec["rv_18_60"] = rv(lr[17:60]) if len(b) >= 60 else np.nan
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    rec["yz10"] = yang_zhang(o[7:17], h[7:17], l[7:17], c[7:17], c[6:16])
    rec["complete"] = len(b) >= AGE + H
    if rec["complete"]:
        c0 = c[16]
        rec["real_close"] = c[17:17 + H] / c0
        rec["real_open"] = o[17:17 + H] / c0
        rec["real_high"] = h[17:17 + H] / c0
    rows.append(rec)
D = pd.DataFrame(rows)
print("IPOs with 17 sessions:", len(D), "| with 82 sessions:", int(D.complete.sum()),
      "| by year:", D[D.complete].year.value_counts().sort_index().to_dict())


def barrier(op, hi, cl, win=BAR_WIN):
    """First event within win sessions: 1 = target (+20% GTC) first, -1 = stop (close <= -15%) first, 0 = neither.
    A session where the target fills intraday and the close is below the stop counts as the target (it filled
    first). Arrays [n, H] relative to the origin close."""
    up = (hi[:, :win] >= UP) | (op[:, :win] >= UP)
    dn = cl[:, :win] <= DN
    big = win + 1
    fu = np.where(up.any(1), up.argmax(1), big)
    fd = np.where(dn.any(1), dn.argmax(1), big)
    return np.where((fu < big) & (fu <= fd), 1, np.where(fd < big, -1, 0))


def gbm_paths(sig, n, h, rng):
    """Driftless (in price) lognormal daily closes with Brownian-bridge highs; opens = previous close."""
    s = sig / math.sqrt(252.0)
    z = rng.standard_normal((n, h))
    x = -0.5 * s * s + s * z
    lc = np.cumsum(x, axis=1)
    lo = np.column_stack([np.zeros(n), lc[:, :-1]])
    e = rng.exponential(1.0, (n, h))
    lh = lo + (x + np.sqrt(x * x + 2.0 * s * s * e)) / 2.0
    return np.exp(lo), np.exp(lh), np.exp(lc)


def crps_sample(y, x):
    y = np.sort(y)
    n = len(y)
    i = np.arange(1, n + 1)
    return float(np.mean(np.abs(y - x)) - np.sum((2 * i - n - 1) * y) / (n * n))


def crps_normal(m, s, x):
    z = (x - m) / s
    return float(s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi)))


# ------------------------------------------------------------------ leave-one-year-out fits
first_sess = pan.groupby("ticker")["date"].transform("min")
pan_fit = pan[pan["date"] > first_sess]
res = []
for Y in sorted(D[D.complete].year.unique()):
    keep = [t for t in ipo_dates if ipo_dates[t].year != Y]
    fit = P.fit_panel(pan_fit[pan_fit.ticker.isin(keep)], ipo_dates={t: ipo_dates[t] for t in keep},
                      fit_start="2022-01-03", fit_end="2026-11-27", age_decay=False, jumps=True, seed=0)
    base = fit.params()
    T = D[(D.year != Y) & D.rv_18_60.notna()]
    X = sm.add_constant(np.column_stack([np.log(T.rv_2_17), np.log(T.rv_13_17), np.log(T.vix17)]))
    reg = sm.OLS(np.log(T.rv_18_60), X).fit()
    sd = float(np.sqrt(reg.scale))
    # sampling noise of a 43-session realized vol at fixed vol, measured on the fitted model (as in ant_pmodel.py)
    pp = P.PathParams(sigma_d=0.8 / math.sqrt(252.0), alpha=base.alpha, gamma=base.gamma, beta=base.beta,
                      nu=base.nu, theta_d=base.theta_d, lam=base.lam, p_up=base.p_up, eta_up=base.eta_up,
                      eta_dn=base.eta_dn)
    pil = P.simulate_paths(pp, 4000, 43, s0=1.0, seed=3)
    plr = np.diff(np.log(np.column_stack([np.ones(4000), pil.close])), axis=1)
    sd_noise = float(np.std(np.log(np.sqrt((plr ** 2).mean(axis=1) * 252))))
    sd_true = math.sqrt(max(sd ** 2 - sd_noise ** 2, 0.0))
    print(f"fold {Y}: fit on {len(keep)} IPOs, regression n={len(T)} r2={reg.rsquared:.2f} sd={sd:.3f} "
          f"noise={sd_noise:.3f} true={sd_true:.3f}", flush=True)
    for k, r in D[(D.year == Y) & D.complete].iterrows():
        x0 = np.array([1.0, math.log(r.rv_2_17), math.log(max(r.rv_13_17, 1e-3)), math.log(r.vix17)])
        med = float(np.exp(reg.params @ x0))
        rng = np.random.default_rng(1000 + k)
        vol_draw = np.exp(math.log(med) + sd_true * rng.standard_normal(NP))
        sig_d = vol_draw / math.sqrt(252.0)
        h_ratio = (r.yz10 ** 2) / (med ** 2)
        prm = P.PathParams(sigma_d=sig_d, alpha=base.alpha, gamma=base.gamma, beta=base.beta, nu=base.nu,
                           theta_d=base.theta_d, lam=base.lam, p_up=base.p_up, eta_up=base.eta_up,
                           eta_dn=base.eta_dn, jump_cap=base.jump_cap, t_cap=base.t_cap, mu_d=0.06 / 252.0,
                           drift_gap_share=0.5, h0=sig_d ** 2 * h_ratio, age0=None, s2_cap=0.25)
        pth = P.simulate_paths(prm, NP, H, s0=1.0, seed=int(2000 + k))
        mo, mh, mc = pth.open, pth.high, pth.close
        b1o, b1h, b1c = gbm_paths(r.rv_2_17, NP, H, rng)
        b2o, b2h, b2c = gbm_paths(med, NP, H, rng)
        rc, ro, rh = r.real_close, r.real_open, r.real_high
        out = {"tk": r.tk, "year": Y, "origin": r.origin, "vix": r.vix17, "med_vol": med, "yz10": r.yz10,
               "rv_2_17": r.rv_2_17, "real_rv": rv(np.diff(np.log(np.r_[1.0, rc])))}
        for hz in HZ:
            x = math.log(rc[hz - 1])
            y = np.log(mc[:, hz - 1])
            out[f"pit_{hz}"] = float(np.mean(y < x))
            for name, sig in (("b1", r.rv_2_17), ("b2", med)):
                s = sig * math.sqrt(hz / 252.0)
                out[f"pit_{name}_{hz}"] = float(norm.cdf((x + 0.5 * s * s) / s))
                out[f"crps_{name}_{hz}"] = crps_normal(-0.5 * s * s, s, x)
            out[f"crps_m_{hz}"] = crps_sample(y, x)
        real = int(barrier(ro[None, :], rh[None, :], rc[None, :])[0])
        out["bar_real"] = real
        for name, (o_, h_, c_) in (("m", (mo, mh, mc)), ("b1", (b1o, b1h, b1c)), ("b2", (b2o, b2h, b2c))):
            bb = barrier(o_, h_, c_)
            out[f"pu_{name}"] = float(np.mean(bb == 1))
            out[f"pd_{name}"] = float(np.mean(bb == -1))
        res.append(out)
R = pd.DataFrame(res)
R["month"] = pd.to_datetime(R["origin"]).dt.to_period("M").astype(str)
R["regime"] = np.where(R["vix"] < 20, "calm", "volatile")
R.to_csv(OUT / "pmodel_oos_rows.csv", index=False)


def clustered_mean(v, groups):
    v = np.asarray(v, float)
    m = float(np.mean(v))
    g = pd.Series(v - m).groupby(np.asarray(groups)).sum()
    n, G = len(v), len(g)
    se = float(np.sqrt((g ** 2).sum() * G / max(G - 1, 1)) / n) if G > 1 else float("nan")
    return m, se, (m / se if se and se > 0 else float("nan")), G


summary = {}
for reg_name, S in (("all", R), ("calm", R[R.regime == "calm"]), ("volatile", R[R.regime == "volatile"])):
    if S.empty:
        continue
    d = {"n": int(len(S)), "clusters": int(S.month.nunique()), "vix_median": float(S.vix.median())}
    for hz in HZ:
        u = S[f"pit_{hz}"].to_numpy()
        d[f"h{hz}"] = {
            "mean_pit": float(u.mean()),
            "cover50": float(np.mean((u > 0.25) & (u < 0.75))), "cover80": float(np.mean((u > 0.10) & (u < 0.90))),
            "cover90": float(np.mean((u > 0.05) & (u < 0.95))),
            "below5": float(np.mean(u <= 0.05)), "above95": float(np.mean(u >= 0.95)),
            "crps_m": float(S[f"crps_m_{hz}"].mean()), "crps_b1": float(S[f"crps_b1_{hz}"].mean()),
            "crps_b2": float(S[f"crps_b2_{hz}"].mean()),
            "crps_m_minus_b1": clustered_mean(S[f"crps_m_{hz}"] - S[f"crps_b1_{hz}"], S.month)[:3],
            "crps_m_minus_b2": clustered_mean(S[f"crps_m_{hz}"] - S[f"crps_b2_{hz}"], S.month)[:3],
            "cover90_b1": float(np.mean((S[f"pit_b1_{hz}"] > 0.05) & (S[f"pit_b1_{hz}"] < 0.95))),
        }
    yu = (S.bar_real == 1).astype(float)
    yd = (S.bar_real == -1).astype(float)
    bar = {"real_target_first": float(yu.mean()), "real_stop_first": float(yd.mean())}
    for name in ("m", "b1", "b2"):
        bar[f"mean_pu_{name}"] = float(S[f"pu_{name}"].mean())
        bar[f"mean_pd_{name}"] = float(S[f"pd_{name}"].mean())
        bar[f"brier_u_{name}"] = float(np.mean((S[f"pu_{name}"] - yu) ** 2))
        bar[f"brier_d_{name}"] = float(np.mean((S[f"pd_{name}"] - yd) ** 2))
    for name in ("b1", "b2"):
        bar[f"brier_u_m_minus_{name}"] = clustered_mean((S["pu_m"] - yu) ** 2 - (S[f"pu_{name}"] - yu) ** 2, S.month)[:3]
        bar[f"brier_d_m_minus_{name}"] = clustered_mean((S["pd_m"] - yd) ** 2 - (S[f"pd_{name}"] - yd) ** 2, S.month)[:3]
    d["barrier_45"] = bar
    d["vol"] = {"median_forecast": float(S.med_vol.median()), "median_realized": float(S.real_rv.median()),
                "mean_log_ratio": float(np.mean(np.log(S.real_rv / S.med_vol)))}
    summary[reg_name] = d
(OUT / "pmodel_oos.json").write_text(json.dumps(summary, indent=1, default=float))
for k, v in summary.items():
    print("==", k, {kk: v[kk] for kk in ("n", "clusters", "vix_median")})
    for hz in (12, 45, 65):
        h_ = v[f"h{hz}"]
        print(f"  h{hz}: mean PIT {h_['mean_pit']:.3f} cover50/80/90 {h_['cover50']:.2f}/{h_['cover80']:.2f}/"
              f"{h_['cover90']:.2f} (b1 90: {h_['cover90_b1']:.2f}) CRPS m {h_['crps_m']:.4f} b1 {h_['crps_b1']:.4f} "
              f"b2 {h_['crps_b2']:.4f} m-b1 t {h_['crps_m_minus_b1'][2]:.2f} m-b2 t {h_['crps_m_minus_b2'][2]:.2f}")
    print("  barrier45", {kk: (round(vv, 4) if isinstance(vv, float) else [round(x, 4) for x in vv])
                         for kk, vv in v["barrier_45"].items()})
    print("  vol", v["vol"])
