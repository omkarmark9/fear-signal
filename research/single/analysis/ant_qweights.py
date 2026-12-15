"""Martingale-consistent market (Q) weights on the ANT Q-base paths.

The plain WMC tilt (ant_pmodel.py section 6) reprices the Dec 14 close chain and the carry forwards at six expiries,
but it leaves the tilted path measure off a martingale between expiries: the discounted value of a stopped exit
(a GTC sell at +20% or a close-based stop) then prices at about 1.0095 instead of 1 (optional stopping). This script
re-solves the same minimum-relative-entropy problem with two families of no-arbitrage constraints added:

  1. conditional martingale on a coarse filtration: for consecutive constrained dates t_j < t_k and each decile bin B
     of S(t_j) under the base, E_w[(S(t_k) / c_jk - S(t_j)) 1(S(t_j) in B)] = 0, c_jk the carry growth;
  2. fair value of every exit we report: E_w[V(tau) / g^(tau+1)] = 1 for the stock, ANUU and ANDD exits (both windows),
     V the exit value per unit, g the vehicle's risk-neutral expected gross session return. Any true Q satisfies this
     (a self-financing strategy stopped at tau has zero discounted gain), so it is a constraint, not a fit.

python -I ant_qweights.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import importlib.util as _iu
import json, math
import numpy as np, pandas as pd
import common as C

_sp = _iu.spec_from_file_location("edge_wmc", "/home/user/fear-signal/research/edge/wmc.py")
wmc = _iu.module_from_spec(_sp); sys.modules["edge_wmc"] = wmc; _sp.loader.exec_module(wmc)
_src = open("ant_exits.py").read().split("XP, dates = load")[0]
EX = {}; exec(_src, EX)

S0, R, BORROW = 123.21, 0.039, 0.003
XQ, dates = EX["load"]("ant_qpaths.npz")
close = XQ["close"]; N = close.shape[0]
q = json.loads((C.RES / "ant" / "ant_q_20261214.json").read_text())
ch = pd.read_csv(C.ST / "data" / "chains" / "ANT_rh_20261214_close.csv")
WMC_EXP = ("2026-12-18", "2026-12-31", "2027-01-08", "2027-01-15", "2027-02-19", "2027-03-19")

cols, tgt, eps, lab = [], [], [], []
for exp, rec in q["expiries"].items():
    if exp not in WMC_EXP:
        continue
    j = int(dates.get_loc(pd.Timestamp(exp)))
    ST_ = close[:, j]
    T = rec["T"]; D = math.exp(-R * T); F = S0 * math.exp((R - BORROW) * T)
    for _, o in ch[ch.expiration_date == exp].iterrows():
        K, typ = float(o.strike_price), o.type
        bid, ask = float(o.bid_price), float(o.ask_price)
        if not (bid > 0 and ask > bid) or (ask - bid) > 0.5 * (ask + bid):
            continue
        if (typ == "call" and K < F) or (typ == "put" and K >= F):
            continue
        if abs(math.log(K / F)) > 2.5 * rec["atm_iv"] * math.sqrt(T):
            continue
        pay = np.maximum(ST_ - K, 0.0) if typ == "call" else np.maximum(K - ST_, 0.0)
        cols.append(pay / S0); tgt.append(0.5 * (bid + ask) / D / S0); eps.append(0.5 * (ask - bid) / D / S0)
        lab.append(f"opt {exp} {typ[0].upper()}{K:g}")
    cols.append(ST_ / S0); tgt.append(F / S0); eps.append(0.0005 * F / S0); lab.append(f"fwd {exp}")
n_opt = len(cols)
# 1. conditional martingale on decile bins of the earlier date
idx = [0] + [int(dates.get_loc(pd.Timestamp(e))) for e in WMC_EXP]
for a_, b_ in zip(idx[1:-1], idx[2:]):
    c_jk = math.exp((R - BORROW) * (b_ - a_) / 252.0)
    Sa, Sb = close[:, a_], close[:, b_]
    edges = np.quantile(Sa, np.linspace(0, 1, 11)[1:-1])
    bins = np.searchsorted(edges, Sa)
    for k in range(10):
        m = (bins == k)
        cols.append((Sb / c_jk - Sa) * m / S0); tgt.append(0.0); eps.append(0.0005 * float(m.mean()))
        lab.append(f"mart {dates[a_].date()}->{dates[b_].date()} bin{k}")
n_mart = len(cols) - n_opt
# 2. fair value of each reported exit
wins = {"to Jan 29": int(dates.get_loc(pd.Timestamp("2027-01-29"))) + 1,
        "to assumed report (Feb 24)": int(dates.get_loc(pd.Timestamp("2027-02-24"))) + 1}
for wname, win in wins.items():
    for lab_, L, o, h, c, up, dn, hs in EX["specs"](XQ, brief=False):
        code, val, tau = EX["first_exit"](o, h, c, up, dn, win)
        cols.append(val * EX["carry_gross"](L) ** -(tau + 1.0)); tgt.append(1.0); eps.append(0.0005)
        lab.append(f"exit {wname} {lab_}")
G = np.column_stack(cols); tgt = np.array(tgt); eps = np.array(eps)
res = wmc.calibrate(G, tgt, eps, maxiter=4000)
w = res.weights / res.weights.sum()
miss = (G.T @ w - tgt) / eps
grp = np.array([l.split()[0] for l in lab])
print("instruments: options+forwards", n_opt, "martingale bins", n_mart, "exit fair values", len(cols) - n_opt - n_mart)
print("success", res.success, res.message, "ESS/N", round(res.ess, 4))
for gname in ("opt", "fwd", "mart", "exit"):
    m = grp == gname
    print(f"  {gname}: max |miss|/eps {np.max(np.abs(miss[m])):.2f}, share within eps {np.mean(np.abs(miss[m]) <= 1):.3f}")
np.save(C.RES / "ant" / "ant_qbase_weights.npy", w)
json.dump({"n_options_forwards": n_opt, "n_martingale": int(n_mart), "n_exit": int(len(cols) - n_opt - n_mart),
           "success": bool(res.success), "message": str(res.message), "ess": float(res.ess),
           "max_abs_miss_eps": {g_: float(np.max(np.abs(miss[grp == g_]))) for g_ in ("opt", "fwd", "mart", "exit")},
           "share_within_eps": {g_: float(np.mean(np.abs(miss[grp == g_]) <= 1)) for g_ in ("opt", "fwd", "mart", "exit")}},
          open(C.RES / "ant" / "ant_qweights.json", "w"), indent=1)
