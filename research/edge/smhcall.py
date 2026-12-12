"""SMH call rows (ask 1): the ~3-month ATM monthly call with a GTC limit at +20% of the entry, else sold
~3:55pm five sessions before expiry (the C9 ticket), and the ~2-month ATM monthly call with a 2x GTC (rule 28),
under P, Q and the owner's convention (B0). Amendment A2.

Marks along each path: Black-76 with the entry-day smile of that expiry in log-moneyness ln(K/F_t) (sticky
moneyness), forward F_t from the expiry's parity carry, discount from the T-bill rate. Under Q the smile is
also scaled by the engine's expected volatility over the option's remaining life relative to entry (implied
vol rises after selloffs, as the variance state does); under P (B1, constant volatility) it is not scaled,
as in the owner's checker. Entry at the ask.

The resolved event (Amendment A10, from engine edge-live-1.4; research/edge/callres.py):
  target  the contract trades at or above the limit on some session t0 < s <= sell-by, i.e. its daily session
          high >= limit; the GTC sell then fills at that session's open if the contract opened at or above the
          limit, else at the limit;
  time    otherwise, sold at the bid at the sell-by close (floored at zero).
callres decides a row only from a complete record (snapshot.py's per-contract daily OHLC for every session, an
explicit no-trade row counting, and the sell-by closing quote) and voids it otherwise; a closing quote never decides
a session.
What the columns price is a stricter proxy of that event: the contract's MARK reaching the limit at a few points of
each session (P and Q here: at the underlying's open, filled at the open's mark, or at its session high, filled at
the limit; B0: the BS mark on 13 sub-steps, filled at the limit); the time leg is the mark less the half spread at the
sell-by close, floored at zero. A trade at the limit can print at the ask while the mark is about half a spread lower
(entry half spread about 1.03 on the 3m row's 54.30 limit and 1.13 on the 2m row's 78.30, 2026-12-10_am), and the
mark can peak between the monitored points; only a session high that passes without a trade at it works the other
way. So the resolved target is expected at least as often as P, Q and B0 price it, which favours the highest target
probability (P) in the informational scores; PREREG_P.md A10 (f) gives the size (pricing the ask instead would add
about +0.008 to +0.016 to the target probabilities of 2026-12-10_am's rows). The engines are unchanged by this note.
Before A10 (rows logged through 2026-12-11, engine edge-live-1.3) the event was: the GTC sell fills when the BID
(mark - half spread) reaches the limit, at the open's bid if the open's bid is already above it, else at the limit
when the bid at the underlying's session high reaches it. That bid event is not observable after the fact, so those
rows are not resolved (callres returns them as void_pre_A10).

P: production B1 for SMH (trailing 63-session volatility, CAPM drift; opens at the prior close, bridge highs).
Q: the risk-neutral FHS (research/edge/qfhs.py) calibrated to every SMH expiry used (the pre-event set plus the
call expiries), so the calls' own smiles are fitted. B0: the owner's checker (smh_check.py, 2026-12-10): GBM at
r = 4.5%, q = 0.4%, constant IV, Black-Scholes marks, 13 sub-steps per session with calendar-day variance
(his variant "A2_cal_bygap"); target when the BS mark reaches the limit (A10; before: the BS mark minus the half
spread), filled at the limit; otherwise the BS mark minus the half spread at the sell-by close.
Other (A10): the B1S challenger (live.b1s_sd, 'shrinkage toward the 252-day vol') on P's own draws at the B1S vol
for the row's hold; informational: it never replaces P and sizes nothing (its Kelly rows are blank).

Under Q, E[R] is about minus the spread cost (the option is a martingale at the mark); a P - Q gap in E[R] here
is a model view (drift and the variance premium), unlike for a stock (research/edge/PREREG_P.md s. 11).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from . import chains, evalp, live, pb1, qfhs, simlive
from .simbatch import BatchPools

TICK = 0.05
OWNER_Q = 0.004
SELL_BY = 5
# Amendment A10: the call rows' fill event (written into each row's detail; callres resolves only rows that carry it)
EVENT_A10 = "event A10: traded high >= limit (fill at open if open >= limit, else limit); else bid at sell-by close"


def lim(m: float, cost: float) -> float:
    """The owner's limit: m x cost rounded up to the tick."""
    return math.ceil(round(m * cost / TICK, 9)) * TICK


def avg_var(kind: str, prm, tgt: float, ratio: float, s2n: np.ndarray, qn: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Expected average variance over the next n sessions given the next-session variance s2n (and long-run
    component qn): closed forms for the three recursions."""
    n = np.maximum(np.asarray(n, float), 1.0)
    if kind == "cgarchx":
        psi = prm.a + prm.g / 2 + prm.b
        rho = prm.rho
        return (tgt + (qn - tgt) * (1 - rho ** n) / (n * (1 - rho)) +
                (s2n - qn) * (1 - psi ** n) / (n * (1 - psi)))
    phi = prm.a + prm.g / 2 + prm.b if kind == "gjr" else prm.a * ratio + prm.g / 2 + prm.b
    return tgt + (s2n - tgt) * (1 - phi ** n) / (n * (1 - phi))


def occ_symbol(root: str, expiry: pd.Timestamp, right: str, K: float) -> str:
    """The OCC option symbol Yahoo uses, e.g. SMH270319C00415000 (strike x 1000, eight digits)."""
    return f"{root}{pd.Timestamp(expiry):%y%m%d}{right}{int(round(K * 1000)):08d}"


def pick_call(e: chains.Expiry, calls: pd.DataFrame, spot: float):
    c = chains.clean_side(calls, True)
    if c.empty:
        return None
    K = float(c.iloc[(c["K"] - spot).abs().argsort()[:1]]["K"].iloc[0])
    r = c[c["K"] == K].iloc[0]
    sym = occ_symbol("SMH", e.expiry, "C", K)
    if "contractSymbol" in calls:          # A10: the contract's own symbol (callres and the snapshot archive key on it)
        m = calls.loc[pd.to_numeric(calls["strike"], errors="coerce") == K, "contractSymbol"].dropna()
        if len(m):
            sym = str(m.iloc[0])
    return {"K": K, "bid": float(r["bid"]), "ask": float(r["ask"]), "mid": float(r["mid"]), "half": float(r["half"]),
            "contract": sym}


def b0_call(S0, K, sig, r, q, T0, cost, half, limit, days, buy_day, expiry, n_paths=200000, seed=20261210, sub=13):
    """The owner's A2_cal_bygap checker: per session, its calendar gap carries the variance; option tau by
    calendar; barrier from inverting the BS price; hold to the last day (sell-by) at BS - half.
    Amendment A10: the target is the BS mark reaching the limit (the event P and Q use); before A10 it was the BS
    mark minus the half spread (the bid) reaching it. Filled at the limit (sub-steps spread each gap's variance, so
    there is no separate open)."""
    def bs(S, tau):
        S = np.asarray(S, float)
        if tau <= 1e-12:
            return np.maximum(S - K, 0.0)
        sq = sig * math.sqrt(tau)
        d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * tau) / sq
        return S * math.exp(-q * tau) * ndtr(d1) - K * math.exp(-r * tau) * ndtr(d1 - sq)
    dt, tau, prev = [], [], buy_day
    for day in days:
        g = (day - prev).days
        t_prev = (expiry - prev).days / 365
        for j in range(1, sub + 1):
            dt.append(g / 365 / sub)
            tau.append(t_prev - j * g / 365 / sub)
        prev = day
    dt, tau = np.array(dt), np.array(tau)
    tgt = limit                   # A10: the mark reaches the limit (pre-A10: limit + half, the bid reaching it)
    bar = np.array([math.log(brentq(lambda s: float(bs(s, t)) - tgt, 1e-6 * S0, 50.0 * S0, xtol=1e-10)) for t in tau])
    rng = np.random.default_rng(seed)
    hits, procs = [], []
    B = 20000
    for _ in range(max(n_paths // B, 1)):
        Z = rng.standard_normal((len(dt), B))
        inc = ((r - q - 0.5 * sig ** 2) * dt)[:, None] + (sig * np.sqrt(dt))[:, None] * Z
        lS = math.log(S0) + np.cumsum(inc, axis=0)
        fin = np.maximum(bs(np.exp(lS[-1]), tau[-1]) - half, 0.0)
        hit = (lS >= bar[:, None]).any(axis=0)
        hits.append(hit)
        procs.append(np.where(hit, limit, fin))
    hit = np.concatenate(hits)
    R = np.concatenate(procs) / cost - 1.0
    return float(hit.mean()), R


def mark(S, tau, F_carry, K, r, smile_k, smile_s, T0, scale):
    """Black-76 call value at underlying S with tau years left; implied vol from the entry smile at
    ln(K/F_t) times scale."""
    F = S * np.exp(F_carry * tau)
    k = np.log(K / F)
    sig = np.interp(k, smile_k, smile_s) / math.sqrt(T0) * scale
    s = sig * np.sqrt(np.maximum(tau, 1e-10))
    return chains.b76_price(F, K, np.exp(-r * tau), s, True)


def outcomes(path: dict, S_ref: float, n_sb: int, dates: pd.DatetimeIndex, expiry: pd.Timestamp, K: float,
             r: float, carry: float, e: chains.Expiry, kind: str, prm, tgt: float, ratio: float, s2_1: float,
             q_1: float, n_exp: int, entry: float, half: float, limit: float, scaled: bool = True):
    """Exit return of the call on each path: the GTC limit vs the contract's mark at the open and at the
    underlying's session high (Amendment A10: the contract trades at or above the limit; fill at the open's mark
    if it opens at or above the limit, else at the limit), else the bid at the sell-by close (floored at 0).
    Pre-A10 event (rows through 2026-12-11): the BID (mark - half) at the open / at the high against the limit, a
    fill at the open's bid or at the limit; the time exit is unchanged.
    scaled: scale the smile by the path's expected remaining volatility (Q); False keeps it fixed (P = B1)."""
    sk = e.quotes.sort_values("k")
    smile_k, smile_s = sk["k"].to_numpy(), sk["s"].to_numpy()
    n = path["close"].shape[0]
    if not scaled:
        path = dict(path, s2=np.full((n, path["close"].shape[1]), s2_1), q=np.full((n, path["close"].shape[1]), q_1))
    v0 = avg_var(kind, prm, tgt, ratio, np.array([s2_1]), np.array([q_1]), np.array([n_exp]))[0]
    alive = np.ones(n, bool)
    proceeds = np.zeros(n)
    etype = np.full(n, 2, np.int8)
    eday = np.full(n, n_sb, np.int16)
    s2_start, q_start = np.full(n, s2_1), np.full(n, q_1)
    for t in range(1, n_sb + 1):
        tau = ((expiry - dates[t - 1]).days) / 365.0
        sc_start = (np.sqrt(avg_var(kind, prm, tgt, ratio, s2_start, q_start, np.full(n, n_exp - t + 1)) / v0)
                    if scaled else np.ones(n))
        # A10: the contract's open and session high are its marks at the underlying's open and high (a call's mark
        # rises with the underlying); pre-A10 these were the bids, mark - half
        Mo = mark(S_ref * path["open"][:, t - 1], tau, carry, K, r, smile_k, smile_s, e.T, sc_start)
        Mh = mark(S_ref * path["high"][:, t - 1], tau, carry, K, r, smile_k, smile_s, e.T, sc_start)
        go = alive & (Mo >= limit)
        gh = alive & ~go & (Mh >= limit)
        proceeds[go] = Mo[go]
        proceeds[gh] = limit
        hit = go | gh
        etype[hit] = 0
        eday[hit] = t
        alive &= ~hit
        s2_start, q_start = path["s2"][:, t - 1], path["q"][:, t - 1]
        if t == n_sb:
            sc = (np.sqrt(avg_var(kind, prm, tgt, ratio, s2_start, q_start, np.full(n, max(n_exp - t, 1))) / v0)
                  if scaled else np.ones(n))
            Cc = np.maximum(mark(S_ref * path["close"][:, t - 1], tau, carry, K, r, smile_k, smile_s, e.T, sc) - half, 0.0)
            proceeds[alive] = Cc[alive]
    return etype, eday, proceeds / entry - 1.0


def rows(fit, r_smh: dict, qin: dict, chrec: dict, s2T: float, qT: float, r_f: float, fut: pd.DatetimeIndex,
         t0: pd.Timestamp, n_paths: int, run: str) -> list:
    vp = fit.params
    nm = "SMH"
    built = qin["built"]
    spot = r_smh.get("spot_quote", r_smh["S0"])
    S_ref = qin["S_impl"]
    S0 = r_smh["S0"]
    tgt, ratio = vp.target[nm], vp.rv_ratio[nm]
    w = evalp.intercept(vp, nm)
    cap = evalp.S2_CAP * tgt
    mu_p = math.log1p(r_f + fit.beta[nm] * evalp.LAMBDA) / 252.0
    exps = {e.expiry: (n, e) for n, e in qin["pre"]}
    for k_, e_ in qin["extra"].items():
        if e_ in built:
            exps[e_] = (qin["n_of"][e_], built[e_])
    qn = sorted(exps.values(), key=lambda x: x[0])
    nmax = max(n for n, _ in qn)
    mu_q, _ = live.q_carry(qin["pre"][0], qn[-1])      # the same carry rule as the exits (A9)
    st = {"w": np.array([w]), "s2": np.array([s2T]), "q": np.array([qT]), "ratio": np.array([ratio]),
          "cap": np.array([cap]), "mu_q": np.array([mu_q])}
    seed_day = int(t0.strftime("%Y%m%d"))
    run_code = 1 if run == "am" else 2
    bp = simlive.add_segment_cgf(BatchPools.build([fit.pools[nm]], fit.xs, 0.3))
    kint, lv, qstats, _ = qfhs.calibrate_joint(bp, vp.kind, vp, st, [qn], np.array([S_ref]), live.N_CAL,
                                               [live.SEED, seed_day, run_code, 9], iters=live.LM_ITERS)
    kap = live.kappa_matrix(kint[0], [n for n, _ in qn], nmax)[None, :]
    jj = np.zeros(n_paths, int)
    simq = simlive.simulate(bp, jj, vp.kind, vp, st["w"], st["s2"], st["q"], st["ratio"], st["mu_q"], np.array([1]),
                            np.random.default_rng([live.SEED, seed_day, run_code, 10]), kappa=kap, keep_path=nmax,
                            s2_cap=st["cap"], lv=(lv[:, 0], lv[:, 1]), split=True)
    sd = r_smh.get("sd_b1", np.nan)
    simp = pb1.simulate(np.array([sd]), np.array([mu_p]), np.array([1]),
                        np.random.default_rng([live.SEED, seed_day, run_code, 11]), n_paths, keep_path=nmax)
    t252 = r_smh.get("sigma_T252_ann", np.nan) / math.sqrt(252)       # A10: for the B1S challenger
    out = []
    for label, months_n, mult in (("3m_t20", 63, 1.20), ("2m_t2x", 42, 2.00)):
        e_ = qin["extra"].get(months_n)
        if e_ is None or e_ not in built:
            continue
        e = built[e_]
        n_exp = qin["n_of"][e_]
        n_sb = n_exp - SELL_BY
        if n_sb < 2:
            continue
        calls, _ = chrec["raw"][e_]
        pc = pick_call(e, calls, spot)
        if pc is None:
            continue
        entry, half = pc["ask"], pc["half"]
        limit = lim(mult, entry)
        carry = math.log(e.F / S_ref) / e.T
        dates = fut[:n_sb]
        args = (n_sb, dates, e.expiry, pc["K"], r_f, carry, e, vp.kind, vp, tgt, ratio, s2T, qT, n_exp, entry, half, limit)
        etq, edq, Rq = outcomes(simq["path"], S_ref, *args, scaled=True)
        etp, edp, Rp = outcomes(simp["path"], S_ref, *args, scaled=False)
        # A10: the B1S challenger (the 'other' column) on P's draws (P's generator seed and layout), at the B1S vol
        # for this row's hold of n_sb sessions
        sds = live.b1s_sd(sd, t252, n_sb)
        ets = Rs = None
        if np.isfinite(sds):
            sims = pb1.simulate(np.array([sds]), np.array([mu_p]), np.array([1]),
                                np.random.default_rng([live.SEED, seed_day, run_code, 11]), n_paths, keep_path=nmax)
            ets, _, Rs = outcomes(sims["path"], S_ref, *args, scaled=False)
        iv_k = float(np.interp(math.log(pc["K"] / e.F), e.quotes.sort_values("k")["k"], e.quotes.sort_values("k")["s"]) / math.sqrt(e.T))
        hb, Rb = b0_call(spot, pc["K"], iv_k, live.OWNER_R, OWNER_Q, (e.expiry - t0).days / 365.0, entry, half, limit,
                         list(pd.DatetimeIndex(dates)), t0, e.expiry, n_paths=100000)
        key = f"SMH_C_{e.expiry:%Y%m%d}_{pc['K']:g}_{label}"
        b1s_txt = f"{sds * math.sqrt(252):.4f}" if np.isfinite(sds) else "n/a"
        detail = (f"expiry {e.expiry:%Y-%m-%d}; strike {pc['K']:g}; entry(ask) {entry:.2f}; bid {pc['bid']:.2f}; "
                  f"limit {limit:.2f} ({mult:g}x); sell-by {dates[-1]:%Y-%m-%d} ({n_sb} sessions); IV(K) {iv_k:.4f}; "
                  f"B1 vol {sd * math.sqrt(252):.4f}; Q lev a,b {lv[0][0]:+.3f},{lv[0][1]:+.3f}; "
                  f"Q smile RMSE {qstats[0]['iv_rmse']:.4f}; kappa {';'.join(f'{x:.3f}' for x in kint[0])}")
        base = {"section": "call", "key": key, "horizon_sessions": n_sb, "exit_day": f"{dates[-1]:%Y-%m-%d}",
                "S0": spot, "flags": ";".join(qstats[0]["flags"] + (["q_smile_fit_poor"] if qstats[0]["z_rms"] > 3 else [])),
                "detail": detail + f"; Q z_rms {qstats[0]['z_rms']:.2f}" +
                f"; B1S vol {b1s_txt}; contract {pc['contract']}; {EVENT_A10}",
                "market_method": "rnfhs", "model_engine": "B1", "other_name": "B1S_challenger" if Rs is not None else ""}

        def qt(x, p=0.5):
            return float(np.quantile(x, p))
        cash_p = r_f * edp / 252.0
        cash_q = r_f * edq / 252.0
        vals = [("target", float((etp == 0).mean()), float((etq == 0).mean()), hb, "prob"),
                ("time", float((etp == 2).mean()), float((etq == 2).mean()), 1 - hb, "prob"),
                ("e_ret", float(Rp.mean()), float(Rq.mean()), float(Rb.mean()), "return"),
                ("ret_q05", qt(Rp, 0.05), qt(Rq, 0.05), qt(Rb, 0.05), "return"),
                ("ret_q50", qt(Rp), qt(Rq), qt(Rb), "return"),
                ("ret_q95", qt(Rp, 0.95), qt(Rq, 0.95), qt(Rb, 0.95), "return"),
                ("p_loss_gt50", float((Rp <= -0.5).mean()), float((Rq <= -0.5).mean()), float((Rb <= -0.5).mean()), "prob"),
                ("kelly_half", live.kelly_half(Rp), live.kelly_half(Rq), live.kelly_half(Rb), "fraction"),
                ("kelly_half_excess", live.kelly_half(Rp, None, cash_p), live.kelly_half(Rq, None, cash_q), np.nan, "fraction")]
        if Rs is not None:          # the same statistics for B1S, in the order of vals; no Kelly (it sizes nothing)
            ovals = [float((ets == 0).mean()), float((ets == 2).mean()), float(Rs.mean()), qt(Rs, 0.05), qt(Rs),
                     qt(Rs, 0.95), float((Rs <= -0.5).mean()), np.nan, np.nan]
        else:
            ovals = [np.nan] * len(vals)
        for (ev, pv, qv, bv, unit), ov in zip(vals, ovals):
            out.append(dict(base, event=ev, model=pv, market=qv, owner=bv, gap=pv - qv, unit=unit, other=ov))
    return out
