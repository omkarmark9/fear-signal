"""First-passage check on HOLDOUT for T10-mix-X2_a10b10-K1 (stock legs, K1 = continuous watch), by Monte Carlo of
X_t = nu t + s W_t (s = EWMA daily vol at entry; band log levels +-s sqrt5; horizon min(10, sessions to the window
end)), 4000 paths per trade, 64 steps per session with the Broadie-Glasserman-Kou inward barrier shift
0.5826 s sqrt(dt) to correct discrete monitoring. P0: martingale price, nu = -s^2/2. P1: nu = R1 X0 stock trades'
sum log(1+R) / sum h. Also reports which R1 trades the team's P1 drift uses (summary.json P1_drifts.stock).
Usage: same args as t10_ho.py (OUT_JSON last)"""
import sys, os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho.py")).read().split("res = {}")[0]
exec(compile(src, "t10_ho_head", "exec"))
import numpy as np, pandas as pd
T = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "t10_ho_trades_K1.csv"))
nu_all = float(np.log1p(r1.R).sum() / r1.h.sum())
dev = r1[r1.exit_i < HO0]
nu_dev = float(np.log1p(dev.R).sum() / dev.h.sum())
rng = np.random.default_rng(7); NP, M = 4000, 64; beta = 0.5825971579390106
res = {"nu_P1_all_R1_trades_incl_holdout": nu_all, "nu_P1_dev_trades_only": nu_dev, "n_r1_trades_all": int(len(r1)), "n_r1_dev": int(len(dev))}
for lab, nufun in (("P0", lambda s: -s * s / 2), ("P1", lambda s: nu_all), ("P1_dev_only", lambda s: nu_dev)):
    pu, pd_ = [], []
    for n, i in zip(T.ticker, T.i):
        s = float(np.sqrt(EW[n][i])); Tm = int(min(10, WEND - i)); dt = 1.0 / M
        a = s * np.sqrt(5) - beta * s * np.sqrt(dt); b = a
        X = np.zeros(NP); alive = np.ones(NP, bool); up = np.zeros(NP, bool); dn = np.zeros(NP, bool)
        nu = nufun(s)
        for _ in range(Tm * M):
            X = X + nu * dt + s * np.sqrt(dt) * rng.standard_normal(NP)
            hu = alive & (X >= a); hd = alive & (X <= -b)
            up |= hu; dn |= hd; alive &= ~(hu | hd)
        pu.append(up.mean()); pd_.append(dn.mean())
    res[lab] = dict(p_up_mean=float(np.mean(pu)), p_dn_mean=float(np.mean(pd_)))
res["empirical_target_hit"] = float(T.why.str.startswith("target").mean()); res["empirical_stop_hit"] = float(T.why.str.startswith("stop").mean())
res["team"] = dict(P0_up=0.38871386178313655, P0_dn=0.46774083106347564, P1_up=0.46029759445541696, P1_dn=0.3954483522672742, P1_drift_stock=0.002397256218383333)
json.dump(res, open(sys.argv[5], "w"), indent=1); print(json.dumps(res, indent=1))
