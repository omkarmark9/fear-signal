"""ANT real-world (P) path model and option-implied (Q) path weights on the same paths.

1. Fit the daily path model (GJR-t, Kou gap jumps, overnight/intraday split) on the IPO panel
   (primary + secondary tiers, 2022-01-03 .. 2026-11-27).
2. ANT's level: per-path seasoned vol drawn from the panel regression forecast of realized vol in sessions
   18-60 (vol_forecast.json: log-normal, median and residual sd), so vol uncertainty is in the paths.
   Start state: ANT's own GJR-filtered variance relative to that level. No age multiplier (the regression is
   already age-specific).
3. Event overlays from results/ant/overlays.json (tier-1 posteriors; written by ant_overlays.py), if present.
4. Simulate N paths, Dec 15 2026 .. Mar 19 2027 (65 sessions).
5. Q: weighted Monte Carlo (min relative entropy) weights that reprice the ANT chain (OTM mids within half
   spreads) and the carry forwards at all 9 expiries.
python -I ant_pmodel.py [n_paths]
"""
from __future__ import annotations

import importlib.util as _iu
import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
from research.single import paths as P  # noqa: E402

_sp = _iu.spec_from_file_location("edge_wmc", "/home/user/fear-signal/research/edge/wmc.py")
wmc = _iu.module_from_spec(_sp); sys.modules["edge_wmc"] = wmc; _sp.loader.exec_module(wmc)
_sp2 = _iu.spec_from_file_location("edge_chains", "/home/user/fear-signal/research/edge/chains.py")
chains = _iu.module_from_spec(_sp2); sys.modules["edge_chains"] = chains; _sp2.loader.exec_module(chains)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
S0, R, BORROW = 123.21, 0.039, 0.003
OUT = C.RES / "ant"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 1. panel fit
px = C.load_prices()
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv")
ipos = ipos[(ipos.ticker != "ANT") & ipos.tier.isin(["primary", "secondary"])]
ipo_dates = {r.ticker: pd.Timestamp(r.first_trade_date) for r in ipos.itertuples()}
pan = px[px.ticker.isin(ipo_dates)][["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]].copy()
f = pan["adj_close"] / pan["close"]
for c in ("open", "high", "low", "close"):
    pan[c] = pan[c] * f
pan = pan.drop(columns=["adj_close"])
# first session of each IPO is excluded (listing-day mechanics)
first = pan.groupby("ticker")["date"].transform("min")
pan = pan[pan["date"] > first]
fit = P.fit_panel(pan, ipo_dates=ipo_dates, fit_start="2022-01-03", fit_end="2026-11-27", age_decay=False,
                  jumps=True, seed=0)
summ = fit.summary()
print("fit", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()})

# ------------------------------------------------------------------ 2. ANT level and state
vf = json.loads((C.RES / "tier1" / "vol_forecast.json").read_text())
med, sd = vf["ant_pred_median"], vf["resid_sd_log"]
rng = np.random.default_rng(20261214)
# the regression's residual sd mixes true-vol uncertainty with the sampling noise of a 43-session realized vol;
# measure that noise on the fitted model at fixed vol and keep only the remainder for the per-path vol draws
_b = fit.params()
_pp = P.PathParams(sigma_d=med / math.sqrt(252.0), alpha=_b.alpha, gamma=_b.gamma, beta=_b.beta, nu=_b.nu,
                   theta_d=_b.theta_d, lam=_b.lam, p_up=_b.p_up, eta_up=_b.eta_up, eta_dn=_b.eta_dn)
_pilot = P.simulate_paths(_pp, 4000, 43, s0=1.0, seed=3)
_lr = np.diff(np.log(np.column_stack([np.ones(4000), _pilot.close])), axis=1)
sd_noise = float(np.std(np.log(np.sqrt((_lr ** 2).mean(axis=1) * 252))))
sd_true = math.sqrt(max(sd ** 2 - sd_noise ** 2, 0.0))
print("vol draw: residual sd", round(sd, 3), "sampling noise", round(sd_noise, 3), "true-vol sd", round(sd_true, 3))
vol_draw = np.exp(np.log(med) + sd_true * rng.standard_normal(N))       # annual, per path
base = fit.params()
a, g, b = base.alpha, base.gamma, base.beta
ant = px[px.ticker == "ANT"].sort_values("date") if (px.ticker == "ANT").any() else None
core = pd.read_parquet(C.ST / "data" / "core.parquet")
ant = core[core.ticker == "ANT"].sort_values("date")
r_ant = np.log(ant["adj_close"]).diff().dropna().to_numpy()[:, None]
tgt = (med ** 2) / 252.0
h_path = P.gjr_filter(r_ant, a, g, b, np.array([tgt]))
h_ratio_cc = float(h_path[-1, 0] / tgt)                                   # close-to-close GJR state (reported)
# Start state from the 10-session Yang-Zhang range estimator (Yang & Zhang 2000): with 16 returns, close-to-close
# variance is very noisy (ANT's 5-session close-to-close vol was 38% while its daily ranges ran 8-14%); range-based
# estimators use the high, low and open and are several times more efficient. Reported beside the GJR state.
_o, _h, _l, _c = (np.log(ant[k].to_numpy(float)) for k in ("open", "high", "low", "close"))
_n = 10
_co = (_o[1:] - _c[:-1])[-_n:]
_oc = (_c - _o)[-_n:]
_rs = ((_h - _c) * (_h - _o) + (_l - _c) * (_l - _o))[-_n:]
_k = 0.34 / (1.34 + (_n + 1) / (_n - 1))
yz10 = float(np.sqrt((np.var(_co, ddof=1) + _k * np.var(_oc, ddof=1) + (1 - _k) * np.mean(_rs)) * 252))
h_ratio = (yz10 ** 2 / 252.0) / tgt
print("ANT state: close-to-close GJR vol", round(math.sqrt(h_path[-1, 0] * 252), 3), "Yang-Zhang 10d", round(yz10, 3),
      "level", round(med, 3), "ratio used", round(h_ratio, 3), "(cc ratio", round(h_ratio_cc, 3), ")")
sig_d = vol_draw / math.sqrt(252.0)
params = P.PathParams(sigma_d=sig_d, alpha=a, gamma=g, beta=b, nu=base.nu, theta_d=base.theta_d, lam=base.lam,
                      p_up=base.p_up, eta_up=base.eta_up, eta_dn=base.eta_dn, jump_cap=base.jump_cap,
                      t_cap=base.t_cap, mu_d=0.06 / 252.0, drift_gap_share=0.5, h0=sig_d ** 2 * h_ratio,
                      age0=None, s2_cap=0.25)

# ------------------------------------------------------------------ 3. events
dates = P.trading_dates("2026-12-15", 65, P.NYSE_HOLIDAYS_2026_2027)
assert dates[-1] == pd.Timestamp("2027-03-19"), dates[-1]
events = []
ov_path = OUT / "overlays.json"
overlays = json.loads(ov_path.read_text()) if ov_path.exists() else {"events": []}
for e in overlays["events"]:
    events.append(P.Event(when=pd.Timestamp(e["date"]), mean_shift=e.get("mean_shift", 0.0),
                          extra_var=e.get("extra_var", 0.0), jump_prob=e.get("jump_prob", 0.0),
                          at=e.get("at", "open"), label=e.get("label", "")))
print("overlays", len(events), overlays.get("version", "none"))

# ------------------------------------------------------------------ 4. simulate
paths = P.simulate_paths(params, N, len(dates), s0=S0, seed=7, events=events, dates=dates)
np.savez_compressed(OUT / "ant_paths.npz", open=paths.open.astype(np.float32), high=paths.high.astype(np.float32),
                    low=paths.low.astype(np.float32), close=paths.close.astype(np.float32),
                    vol_draw=vol_draw.astype(np.float32), dates=np.array([str(d.date()) for d in dates]))

# ------------------------------------------------------------------ 5. Q weights (WMC on the chain)
q = json.loads((C.RES / "ant" / "ant_q_20261214.json").read_text())
ch = pd.read_csv(C.ST / "data" / "chains" / "ANT_rh_20261214_close.csv")
ASOF = pd.Timestamp("2026-12-14 16:00")
WMC_EXP = ("2026-12-18", "2026-12-31", "2027-01-08", "2027-01-15", "2027-02-19", "2027-03-19")   # weeklies Dec 24, Jan 22/29: wide, unreliable


def build_instruments(close):
  cols, tgt_c, eps_c, labels = [], [], [], []
  for exp, rec in q["expiries"].items():
    j = int(dates.searchsorted(pd.Timestamp(exp)))
    if j >= len(dates) or dates[j] != pd.Timestamp(exp) or exp not in WMC_EXP:
        continue
    ST_ = close[:, j]
    T = rec["T"]
    D = math.exp(-R * T)
    F = S0 * math.exp((R - BORROW) * T)
    g_ = ch[ch.expiration_date == exp]
    for _, o in g_.iterrows():
        K, typ = float(o.strike_price), o.type
        bid, ask = float(o.bid_price), float(o.ask_price)
        if not (bid > 0 and ask > bid) or (ask - bid) > 0.5 * (ask + bid):
            continue
        if (typ == "call" and K < F) or (typ == "put" and K >= F):
            continue                                   # OTM only
        if abs(math.log(K / F)) > 2.5 * rec["atm_iv"] * math.sqrt(T):
            continue
        pay = np.maximum(ST_ - K, 0.0) if typ == "call" else np.maximum(K - ST_, 0.0)
        cols.append(pay / S0)
        tgt_c.append(0.5 * (bid + ask) / D / S0)
        eps_c.append(0.5 * (ask - bid) / D / S0)
        labels.append(f"{exp} {typ[0].upper()}{K:g}")
    cols.append(ST_ / S0)
    tgt_c.append(F / S0)
    eps_c.append(0.0005 * F / S0)
    labels.append(f"{exp} forward")
  return np.column_stack(cols), tgt_c, eps_c, labels


G, tgt_c, eps_c, labels = build_instruments(paths.close)
res = wmc.calibrate(G, np.array(tgt_c), np.array(eps_c), maxiter=800)
wq = res.weights / res.weights.sum()
fitted = G.T @ wq
miss = (fitted - np.array(tgt_c)) / np.array(eps_c)
print("WMC: instruments", G.shape[1], "success", res.success, "ESS/N", round(res.ess, 4),
      "max |miss|/eps", round(float(np.max(np.abs(miss))), 2), "share within eps", round(float(np.mean(np.abs(miss) <= 1.0)), 3))
np.save(OUT / "ant_q_weights.npy", wq.astype(np.float64))
# P vs Q check at each expiry: ATM straddle and tails
chk = {}
for exp, rec in q["expiries"].items():
    j = int(dates.searchsorted(pd.Timestamp(exp)))
    if j >= len(dates) or dates[j] != pd.Timestamp(exp):
        continue
    ST_ = paths.close[:, j]
    pa = float(np.mean(ST_ >= 1.2 * S0)); qa = float(np.sum(wq * (ST_ >= 1.2 * S0)))
    pb = float(np.mean(ST_ <= 0.85 * S0)); qb = float(np.sum(wq * (ST_ <= 0.85 * S0)))
    sP = float(np.std(np.log(ST_ / S0)) / math.sqrt(max(rec["sessions"], 1) / 252.0))
    chk[exp] = {"P_up20": pa, "Q_up20": qa, "smile_up20": rec["p_above"]["1.20"], "P_dn15": pb, "Q_dn15": qb,
                "smile_dn15": 1 - rec["p_above"]["0.85"], "P_logvol_ann": sP, "atm_iv": rec["atm_iv"]}
# ------------------------------------------------------------------ 6. Q-base paths for path-dependent market odds
# Weighting the P paths reprices every terminal marginal, but it does not make the weighted path measure a martingale
# between expiries: a stopped payoff (a GTC sell or a stop) then carries a drift error (about +0.8% to Jan 29 on the
# stock exit). A separate base with the same dynamics, the carry drift (exact compensation: mu_d is the log of the
# expected gross session return), no event overlays and vol scaled to the Mar 19 ATM IV is a martingale by
# construction; a light WMC tilt to the same instruments then fixes the smile with little path distortion.
_pl = float(np.std(np.log(paths.close[:, -1] / S0)) / math.sqrt(len(dates) / 252.0))
m_vol = float(q["expiries"]["2027-03-19"]["atm_iv"]) / _pl
sig_q = sig_d * m_vol
params_q = P.PathParams(sigma_d=sig_q, alpha=a, gamma=g, beta=b, nu=base.nu, theta_d=base.theta_d, lam=base.lam,
                        p_up=base.p_up, eta_up=base.eta_up, eta_dn=base.eta_dn, jump_cap=base.jump_cap,
                        t_cap=base.t_cap, mu_d=(R - BORROW) / 252.0, drift_gap_share=0.5, h0=sig_q ** 2 * h_ratio,
                        age0=None, s2_cap=0.25)
qpaths = P.simulate_paths(params_q, N, len(dates), s0=S0, seed=11, events=(), dates=dates)
Gq, tq, eq_, _ = build_instruments(qpaths.close)
resq = wmc.calibrate(Gq, np.array(tq), np.array(eq_), maxiter=800)
wqb = resq.weights / resq.weights.sum()
missq = (Gq.T @ wqb - np.array(tq)) / np.array(eq_)
print("Q-base: vol multiplier", round(m_vol, 4), "instruments", Gq.shape[1], "success", resq.success,
      "ESS/N", round(resq.ess, 4), "max |miss|/eps", round(float(np.max(np.abs(missq))), 2),
      "share within eps", round(float(np.mean(np.abs(missq) <= 1.0)), 3))
np.savez_compressed(OUT / "ant_qpaths.npz", open=qpaths.open.astype(np.float32), high=qpaths.high.astype(np.float32),
                    low=qpaths.low.astype(np.float32), close=qpaths.close.astype(np.float32),
                    dates=np.array([str(d.date()) for d in dates]))
np.save(OUT / "ant_qbase_weights.npy", wqb.astype(np.float64))
for exp, rec in q["expiries"].items():
    j = int(dates.searchsorted(pd.Timestamp(exp)))
    if j >= len(dates) or dates[j] != pd.Timestamp(exp) or exp not in chk:
        continue
    STq = qpaths.close[:, j]
    chk[exp]["Qbase_up20"] = float(np.sum(wqb * (STq >= 1.2 * S0)))
    chk[exp]["Qbase_dn15"] = float(np.sum(wqb * (STq <= 0.85 * S0)))
    chk[exp]["Qbase_mean_over_fwd"] = float(np.sum(wqb * STq) / (S0 * math.exp((R - BORROW) * rec["T"])))
json.dump({"fit": summ, "ant_state_ratio": h_ratio, "ant_state_ratio_cc": h_ratio_cc, "yz10": yz10, "vol_level_median": med, "vol_resid_sd": sd, "vol_sd_true": sd_true, "vol_sd_noise": sd_noise, "n_paths": N,
           "wmc": {"n_instr": int(G.shape[1]), "ess": float(res.ess), "success": bool(res.success),
                   "max_abs_miss_eps": float(np.max(np.abs(miss)))},
           "qbase": {"vol_multiplier": m_vol, "n_instr": int(Gq.shape[1]), "ess": float(resq.ess),
                     "success": bool(resq.success), "max_abs_miss_eps": float(np.max(np.abs(missq))),
                     "share_within_eps": float(np.mean(np.abs(missq) <= 1.0))},
           "check": chk, "overlays_version": overlays.get("version", "none")},
          open(OUT / "ant_pmodel.json", "w"), indent=1, default=float)
for k, v in chk.items():
    print(k, {a: round(b, 3) for a, b in v.items()})
