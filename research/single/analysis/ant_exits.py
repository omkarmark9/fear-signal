"""ANT exits in real-world (P) and market (Q) odds: chance that a GTC sell at the target fills before a close at or
below the stop, within the window to the assumed first report (Feb 24 close) and to Jan 29; the stop-out chance and
the expected return. Stock, ANUU and ANDD with leverage-scaled exits (+40%/-30% NAV) and fixed exits on the funds.

P: the real-world path model (ant_paths.npz, equal weights).
Q: the martingale Q-base (ant_qpaths.npz: same dynamics, carry drift, no event overlays, vol scaled to the Mar 19
   ATM IV) tilted by WMC weights that reprice the Dec 14 close chain (ant_qbase_weights.npy). Path details come from
   the model, so path-dependent Q numbers are market-consistent, not market-observed.
Q_onP (diagnostic, the earlier method): the WMC weights on the P paths, which reprice each expiry but leave a drift
   error in stopped payoffs. The optional-stopping check (mart_err) measures it: E_Q of the exit value discounted at
   the vehicle's carry should be 1 for any exit rule.
python -I ant_exits.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import json, math
import numpy as np, pandas as pd
import common as C

S0, R, BORROW = 123.21, 0.039, 0.003
lc = json.loads((C.RES / "tier1" / "letf_check.json").read_text())
COST = {2.0: lc["fit L=+2"]["median_cost_annual"], -2.0: lc["fit L=-2"]["median_cost_annual"]}


def load(npz):
    Z = np.load(C.RES / "ant" / npz)
    return {k: Z[k].astype(np.float64) for k in ("open", "high", "low", "close")}, pd.DatetimeIndex(Z["dates"])


def first_exit(lvl_open, lvl_high, lvl_close, up, dn, win):
    """Return (code, exit value relative to entry, exit session index): +1 target (fills at max(open, up) if the open
    gaps above), -1 stop at that close, 0 time exit at the last close of the window."""
    u = (lvl_high[:, :win] >= up) | (lvl_open[:, :win] >= up)
    d = lvl_close[:, :win] <= dn
    big = win + 1
    fu = np.where(u.any(1), u.argmax(1), big); fd = np.where(d.any(1), d.argmax(1), big)
    code = np.where((fu < big) & (fu <= fd), 1, np.where(fd < big, -1, 0))
    idx = np.arange(len(code))
    val = np.where(code == 1, np.maximum(lvl_open[idx, np.minimum(fu, win - 1)], up),
                   np.where(code == -1, lvl_close[idx, np.minimum(fd, win - 1)], lvl_close[:, win - 1]))
    tau = np.where(code == 1, fu, np.where(code == -1, fd, win - 1))
    return code, val, tau


def fund_ohlc(X, L):
    """Daily-reset fund NAV path (close) with intraday open/high approximated from the stock's bar."""
    op, hi, lo, cl = X["open"], X["high"], X["low"], X["close"]
    n = cl.shape[0]
    prev = np.column_stack([np.full(n, S0), cl[:, :-1]])
    r_c = cl / prev - 1.0
    g = 1.0 + L * r_c + (1.0 - L) * R / 252.0 - COST[L] / 252.0
    nav = np.cumprod(np.maximum(g, 0.0), axis=1)
    nav_prev = np.column_stack([np.ones(n), nav[:, :-1]])
    o = nav_prev * np.maximum(1.0 + L * (op / prev - 1.0), 0.0)
    ext = hi if L > 0 else lo
    h = nav_prev * np.maximum(1.0 + L * (ext / prev - 1.0), 0.0)
    return o, h, nav


def specs(X, brief=True):
    """The first five are the exits the Q weights are constrained to price fairly (ant_qweights.py); the brief's
    leverage-scaled variant (GTC +20% x L, stop -25% x L) follows and is checked by its own optional-stopping error."""
    out = [("stock +20%/-15%", 1.0, X["open"] / S0, X["high"] / S0, X["close"] / S0, 1.20, 0.85, 0.0005)]
    funds = {}
    for L, nm in ((2.0, "ANUU"), (-2.0, "ANDD")):
        o, h, c = fund_ohlc(X, L)
        funds[nm] = (L, o, h, c)
        hs = 0.0004 if L > 0 else 0.0008
        out.append((f"{nm} scaled +40%/-30%", L, o, h, c, 1.40, 0.70, hs))
        out.append((f"{nm} fixed +20%/-15%", L, o, h, c, 1.20, 0.85, hs))
    if brief:
        out.append(("stock +20%/-25% (brief)", 1.0, X["open"] / S0, X["high"] / S0, X["close"] / S0, 1.20, 0.75, 0.0005))
        for nm, (L, o, h, c) in funds.items():
            hs = 0.0004 if L > 0 else 0.0008
            out.append((f"{nm} brief +40%/-50%", L, o, h, c, 1.40, 0.50, hs))
    return out


def carry_gross(L):
    """Risk-neutral expected gross return of one session for the vehicle (stock: L = 1)."""
    st = math.exp((R - BORROW) / 252.0) - 1.0
    if L == 1.0:
        return 1.0 + st
    return 1.0 + L * st + (1.0 - L) * R / 252.0 - COST[L] / 252.0


XP, dates = load("ant_paths.npz")
XQ, dq = load("ant_qpaths.npz")
assert (dates == dq).all()
NP = XP["close"].shape[0]; wp = np.full(NP, 1.0 / NP)
wq_onP = np.load(C.RES / "ant" / "ant_q_weights.npy").astype(np.float64)
wqb = np.load(C.RES / "ant" / "ant_qbase_weights.npy").astype(np.float64)
SP, SQ = specs(XP), specs(XQ)

rows = []
wins = {"to Jan 29": int(dates.get_loc(pd.Timestamp("2027-01-29"))) + 1,
        "to assumed report (Feb 24)": int(dates.get_loc(pd.Timestamp("2027-02-24"))) + 1}
for wname, win in wins.items():
    for (lab, L, o, h, c, up, dn, hs), (_, _, oq, hq, cq, _, _, _) in zip(SP, SQ):
        code, val, tau = first_exit(o, h, c, up, dn, win)
        codeq, valq, tauq = first_exit(oq, hq, cq, up, dn, win)
        r = val * (1 - hs) / (1 + hs) - 1.0
        rq = valq * (1 - hs) / (1 + hs) - 1.0
        disc_q = carry_gross(L) ** -(tauq + 1.0)
        disc_p = carry_gross(L) ** -(tau + 1.0)
        rows.append({"window": wname, "sessions": win, "vehicle": lab,
                     "P_target_first": float(wp @ (code == 1)), "Q_target_first": float(wqb @ (codeq == 1)),
                     "P_stopped": float(wp @ (code == -1)), "Q_stopped": float(wqb @ (codeq == -1)),
                     "P_exp_return": float(wp @ r), "Q_exp_return": float(wqb @ rq),
                     "P_median_return": float(np.median(r)),
                     "Q_carry_return": float(wqb @ (carry_gross(L) ** (tauq + 1.0))) * (1 - hs) / (1 + hs) - 1.0,
                     "Q_mart_err": float(wqb @ (valq * disc_q)) - 1.0,
                     "Q_onP_target_first": float(wq_onP @ (code == 1)), "Q_onP_stopped": float(wq_onP @ (code == -1)),
                     "Q_onP_exp_return": float(wq_onP @ r), "Q_onP_mart_err": float(wq_onP @ (val * disc_p)) - 1.0,
                     "P_exp_sessions": float(wp @ (tau + 1.0)), "Q_exp_sessions": float(wqb @ (tauq + 1.0))})
X = pd.DataFrame(rows)
X["edge_target"] = X["P_target_first"] - X["Q_target_first"]
X["edge_stopped"] = X["P_stopped"] - X["Q_stopped"]
X["edge_return"] = X["P_exp_return"] - X["Q_exp_return"]
X.to_csv(C.RES / "ant" / "exits.csv", index=False)
pd.set_option("display.width", 250)
print(X.round(4).to_string(index=False))
