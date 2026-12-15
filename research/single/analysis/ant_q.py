"""ANT option-implied (Q) distributions from the 2026-12-14 close chain: forwards, ATM vols, forward variances,
SVI smiles, Breeden-Litzenberger densities, quantiles and digitals. python -I ant_q.py"""
from __future__ import annotations

import json
import math
import sys

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import importlib.util as _iu  # noqa: E402
_sp = _iu.spec_from_file_location('edge_chains', '/home/user/fear-signal/research/edge/chains.py')
chains = _iu.module_from_spec(_sp); sys.modules['edge_chains'] = chains; _sp.loader.exec_module(chains)
from research.single import levmath as lm  # noqa: E402

S0, ASOF, R = 123.21, pd.Timestamp("2026-12-14 16:00"), 0.039
c = pd.read_csv(C.ST / "data" / "chains" / "ANT_rh_20261214_close.csv")
c = c[c["chain_symbol"] == "ANT"]
out = {"spot": S0, "asof": str(ASOF), "rate": R, "expiries": {}}
sessions = pd.bdate_range("2026-12-15", "2027-03-19")
hol = pd.to_datetime(["2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15"])
sessions = sessions[~sessions.isin(hol)]
prev = None
smiles = {}
for exp, g in sorted(c.groupby("expiration_date")):
    def side(t):
        x = g[g["type"] == t]
        return pd.DataFrame({"strike": x["strike_price"], "bid": x["bid_price"], "ask": x["ask_price"],
                             "lastPrice": x["mark_price"], "volume": x["volume"], "openInterest": x["open_interest"],
                             "lastTradeDate": np.nan})
    ex = chains.build_expiry("ANT", pd.Timestamp(exp), ASOF, S0, R, side("call"), side("put"))
    if ex is None:
        print("skip", exp)
        continue
    # one carry forward for every expiry (no dividend; borrow ~0.3%): parity forwards of the wide weeklies are noise
    F_carry = S0 * math.exp((R - 0.003) * ex.T)
    F_par = ex.F
    q = ex.quotes.copy()
    if abs(F_par / F_carry - 1) > 0.002:
        calls_all = chains.clean_side(side("call"), True)
        puts_all = chains.clean_side(side("put"), False)
        q = pd.concat([calls_all[calls_all["K"] >= F_carry], puts_all[puts_all["K"] < F_carry]], ignore_index=True).sort_values("K")
        q["s"] = chains.implied_total_vol(q["mid"].to_numpy(), F_carry, q["K"].to_numpy(), ex.D, q["is_call"].to_numpy())
        q["k"] = np.log(q["K"] / F_carry)
        q = q[np.isfinite(q["s"])].reset_index(drop=True)
        atm_w, _ = chains.atm_total_variance(q)
        ex.flags.append(f"F_parity_{F_par:.2f}_replaced")
        ex = chains.Expiry(ex.ticker, ex.expiry, ex.T, ex.D, F_carry, 0, S0, q, atm_w, float("nan"), ex.flags)
    w = q["s"].to_numpy() ** 2
    k = q["k"].to_numpy()
    keep = np.abs(k) <= 4.0 * math.sqrt(ex.atm_w)
    svi, info = lm.fit_svi(k[keep], w[keep], T=ex.T)
    rnd = lm.rnd_svi(svi, ex.F)
    n_sess = int(((sessions > pd.Timestamp("2026-12-14")) & (sessions <= pd.Timestamp(exp))).sum())
    atm_iv = math.sqrt(ex.atm_w / ex.T)
    rec = {"T": ex.T, "sessions": n_sess, "F": ex.F, "F_over_S": ex.F / S0, "D": ex.D, "atm_iv": atm_iv,
           "atm_w": ex.atm_w, "n_quotes": int(len(q)), "flags": ex.flags, "svi": vars(svi), "svi_info": info,
           "rnd_flags": rnd.flags, "rnd_mass": rnd.mass,
           "quantiles": {str(p): float(rnd.quantile(p)) for p in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "p_above": {f"{m:.2f}": float(rnd.prob_above(m * S0)) for m in (0.7, 0.8, 0.85, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)},
           "atm_straddle_pct": float((lm.black_undiscounted(ex.F, ex.F, math.sqrt(ex.atm_w), True) * 2 * ex.D) / S0)}
    if prev is not None and ex.T > prev[0]:
        rec["fwd_vol_from_prev"] = math.sqrt(max(ex.atm_w - prev[1], 0.0) / (ex.T - prev[0]))
        rec["fwd_var_sessions"] = n_sess - prev[2]
    prev = (ex.T, ex.atm_w, n_sess)
    out["expiries"][exp] = rec
    smiles[exp] = rec
(C.RES / "ant").mkdir(parents=True, exist_ok=True)
(C.RES / "ant" / "ant_q_20261214.json").write_text(json.dumps(out, indent=1, default=float))
print(f"{'expiry':<11}{'sess':>5}{'F/S':>7}{'atmIV':>7}{'fwdIV':>7}{'strad%':>8}{'q05':>8}{'q50':>8}{'q95':>8}{'P>1.2':>7}{'P<.85':>7} flags")
for e, r in out["expiries"].items():
    print(f"{e:<11}{r['sessions']:>5}{r['F_over_S']:>7.3f}{r['atm_iv']:>7.3f}{r.get('fwd_vol_from_prev', float('nan')):>7.3f}"
          f"{100*r['atm_straddle_pct']:>8.2f}{r['quantiles']['0.05']:>8.2f}{r['quantiles']['0.5']:>8.2f}{r['quantiles']['0.95']:>8.2f}"
          f"{r['p_above']['1.20']:>7.3f}{1-r['p_above']['0.85']:>7.3f} {r['flags']} {r['rnd_flags']} rmse={r['svi_info']['rmse_w']:.4f} bfly={r['svi_info']['butterfly_ok']}")
