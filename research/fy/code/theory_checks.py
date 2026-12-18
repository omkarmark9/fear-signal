"""Legacy theory checks of the fy program, kept after the switch from options to leveraged funds: Monte Carlo and
closed forms on SYNTHETIC paths only (fixed seeds; no real data is read; no option data or option pricing; research
only). The leveraged-fund theory lives in theory_letf.py (another workflow); the engine's own checks are the tests of
letf_engine.py.

(1) Wald's identity. Under GBM(mu, sigma) every bounded exit rule (a resting limit at +x within the horizon T, a
    close stop, a trailing stop, a time exit) satisfies E[log S_tau / S_0] = (mu - sigma^2/2) E[tau], and with cash
    at r after the exit E[log V_T] = (mu - sigma^2/2) E[tau] + r E[T - tau]. An exit rule changes expected log growth
    only through the time spent in the asset.
(2) Two barriers. The log price with drift nu = mu - sigma^2/2 reaches +a before -b with probability
    P = (1 - exp(2 nu b / sigma^2)) / (exp(-2 nu a / sigma^2) - exp(2 nu b / sigma^2)) (-> b / (a + b) as nu -> 0);
    checked against simulation monitored finely (continuous) and daily, the latter with the Broadie-Glasserman-Kou
    shift of both barriers by 0.5826 sigma sqrt(dt).
(3) Martingale check of the take-profit fill model. With mu = r, the discounted value of holding and of a resting
    limit at +x (filled at the first monitored print at or above it, or with the daily-bar convention below) is
    S_0 in expectation; the daily-bar convention sits below by at most r x one session x P(fill).

Daily-bar convention (the same as letf_engine.py): a resting limit fills at the open when the open is at or above
it, otherwise at the limit when the intraday path reaches it (Brownian-bridge crossing, exact for continuous
monitoring); proceeds earn r from the close of the fill session. gbm_gtc_analytic gives the exact expectations of
holding and of the limit under GBM for that convention.

Dropped with the options (2026-12-17, "Skip options altogether"): the covered-call P-advantage grid, the buy-write
Q-fairness check, Merton call pricing and the break-even implied-volatility ratios. Their old result files
(research/fy/results/theory_grid.csv, theory_q_fair.csv) are no longer produced.

Run:  nice -n 19 /home/user/.venv-edge/bin/python -I research/fy/code/theory_checks.py [--quick] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy import integrate
from scipy.special import log_ndtr, ndtr

HERE = os.path.dirname(os.path.abspath(__file__))

SEED = 20261218
R = 0.04                         # annual T-bill rate of the martingale check
TD = 252                         # sessions per year
DT = 1.0 / TD
BGK = 0.5825971579390106         # -zeta(1/2) / sqrt(2 pi)
RESULTS = os.path.join(os.path.dirname(HERE), "results")

# =====================================================================================================================
# Closed forms
# =====================================================================================================================


def p_up_closed(a: float, b: float, nu: float, sigma: float) -> float:
    """P(X reaches +a before -b), X_t = nu t + sigma W_t, X_0 = 0 (any consistent time unit)."""
    if not (a > 0 and b > 0 and sigma > 0):
        raise ValueError("need a > 0, b > 0, sigma > 0")
    c = 2.0 * nu / sigma ** 2
    if abs(c * (a + b)) < 1e-12:
        return b / (a + b)
    c = max(min(c, 600.0 / (a + b)), -600.0 / (a + b))
    return math.expm1(-c * b) / math.expm1(-c * (a + b))    # = (1 - e^{cb}) / (e^{-ca} - e^{cb})


def fp_cdf(b: float, nu: float, sigma: float, t):
    """P(max_{s <= t} X_s >= b) for X_s = nu s + sigma W_s, b > 0 (inverse-Gaussian first passage)."""
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    ok = t > 0
    st = sigma * np.sqrt(t[ok])
    z1 = (-b + nu * t[ok]) / st
    z2 = (-b - nu * t[ok]) / st
    out[ok] = ndtr(z1) + np.exp(2.0 * nu * b / sigma ** 2 + log_ndtr(z2))
    return np.clip(out, 0.0, 1.0)


def gbm_gtc_analytic(mu: float, sigma: float, n_days: int, x: float, r: float = R) -> dict:
    """Exact expectations per unit of S0 for the daily-bar convention under GBM: holding, and a resting limit at
    1 + x (continuous monitoring, cash at r from the close of the fill day)."""
    T = n_days * DT
    nu = mu - 0.5 * sigma ** 2
    b, L = math.log1p(x), 1.0 + x
    out = {"an_log_hold": nu * T, "an_simple_hold": math.expm1(mu * T)}
    k = np.arange(1, n_days + 1)
    F = fp_cdf(b, nu, sigma, k * DT)
    p = np.diff(np.r_[0.0, F])
    etau = integrate.quad(lambda t: 1.0 - float(fp_cdf(b, nu, sigma, np.array([t]))[0]), 0.0, T, limit=200,
                          epsabs=1e-13)[0]
    out["an_log_gtc"] = nu * etau + r * float(np.sum(p * (T - k * DT)))
    Fs = float(fp_cdf(b, mu + 0.5 * sigma ** 2, sigma, np.array([T]))[0])
    out["an_simple_gtc"] = L * float(np.sum(p * np.exp(r * (T - k * DT)))) + math.exp(mu * T) * (1.0 - Fs) - 1.0
    out["an_p_fill"] = float(F[-1])
    out["an_e_tau_sessions"] = etau / DT
    return out

# =====================================================================================================================
# Daily-bar fill model
# =====================================================================================================================


def gtc_fill(lo: np.ndarray, lc: np.ndarray, u: np.ndarray, sig_d: float, x: float) -> tuple:
    """First fill session (1-based; 0 = none) and fill price of a GTC limit at S0 (1 + x): the open when it gaps to
    or above the limit, else the limit when the intraday Brownian bridge from open to close reaches it."""
    b = math.log1p(x)
    gap = lo >= b
    with np.errstate(over="ignore", invalid="ignore"):
        pc = np.exp(-2.0 * np.maximum(b - lo, 0.0) * np.maximum(b - lc, 0.0) / (sig_d ** 2 * DT))
    hit = gap | (lc >= b) | (u < pc)
    any_ = hit.any(axis=1)
    first = np.where(any_, hit.argmax(axis=1), -1)
    rows = np.arange(len(first))
    px = np.where(any_, np.where(gap[rows, np.maximum(first, 0)], np.exp(lo[rows, np.maximum(first, 0)]), 1.0 + x),
                  np.nan)
    return first + 1, px


def _pair_stats(v: np.ndarray, half: int) -> tuple:
    m = 0.5 * (v[:half] + v[half:])
    return float(m.mean()), float(m.std(ddof=1) / math.sqrt(half))


def _z(diff: float, se: float, tol: float = 1e-12) -> float:
    """diff / se; 0 when both are at rounding level (e.g. E[log S_T] under GBM is exact on antithetic pairs)."""
    if se > tol:
        return diff / se
    return 0.0 if abs(diff) <= 1e-10 else math.copysign(math.inf, diff)

# =====================================================================================================================
# (1) Wald's identity
# =====================================================================================================================


def _exit_rules(X: np.ndarray, n_sub: int, x: float, s: float, trail: float) -> dict:
    """tau (in sub-steps, 1-based) and X_tau for each rule on fine paths X (n x m, log price, X_0 = 0)."""
    n, m = X.shape
    rows = np.arange(n)
    b, sb, tr = math.log1p(x), math.log1p(-s), math.log1p(-trail)
    closes_idx = np.arange(n_sub - 1, m, n_sub)

    def first(hit, idx_map=None):
        any_ = hit.any(axis=1)
        f = hit.argmax(axis=1)
        tau = np.where(any_, (f if idx_map is None else idx_map[f]) + 1, m)
        return tau

    out = {"time": np.full(n, m)}
    out["gtc"] = first(X >= b)
    Cc = X[:, closes_idx]
    out["stop_close"] = first(Cc <= sb, closes_idx)
    out["gtc+stop_close"] = np.minimum(out["gtc"], out["stop_close"])
    run_max = np.maximum.accumulate(np.maximum(Cc, 0.0), axis=1)
    out["trailing_close"] = first(Cc <= run_max + tr, closes_idx)
    return {k: (tau, X[rows, tau - 1]) for k, tau in out.items()}


def check_wald(n_paths: int = 200_000, n_days: int = 20, n_sub: int = 10, seed: int = SEED, r: float = R,
               params=((0.0, 0.6), (0.40, 0.6), (0.15, 0.9), (-0.30, 0.4)), x: float = 0.10, s: float = 0.10,
               trail: float = 0.10, chunk: int = 25_000) -> pd.DataFrame:
    """E[log V_T] vs (mu - sigma^2/2) E[tau] + r E[T - tau] for bounded exit rules on GBM paths monitored n_sub times
    a session (the GTC fills at the first monitored price at or above the limit, i.e. at the stopped process value;
    stops act on session closes). z is the mean of D = log S_tau - nu tau over its standard error (Wald: E[D] = 0)."""
    rng = np.random.default_rng(seed)
    rows = []
    m = n_days * n_sub
    d = DT / n_sub
    T = n_days * DT
    for mu, sig in params:
        nu = mu - 0.5 * sig ** 2
        acc = {}
        done = 0
        while done < n_paths:
            k = min(chunk, n_paths - done)
            X = np.cumsum(nu * d + sig * math.sqrt(d) * rng.standard_normal((k, m)), axis=1)
            for rule, (tau_i, Xt) in _exit_rules(X, n_sub, x, s, trail).items():
                tau = tau_i * d
                a = acc.setdefault(rule, {"tau": [], "logV": [], "D": []})
                a["tau"].append(tau)
                a["logV"].append(Xt + r * (T - tau))
                a["D"].append(Xt - nu * tau)
            done += k
        for rule, a in acc.items():
            tau, lv, D = (np.concatenate(a[q]) for q in ("tau", "logV", "D"))
            pred = nu * tau.mean() + r * (T - tau.mean())
            se = D.std(ddof=1) / math.sqrt(len(D))
            rows.append({"mu": mu, "sigma": sig, "nu": nu, "rule": rule, "x": x, "stop": s, "trail": trail,
                         "T_sessions": n_days, "n_sub": n_sub, "n_paths": len(D), "E_tau_sessions": tau.mean() / DT,
                         "E_logV": lv.mean(), "pred_wald": pred, "diff": lv.mean() - pred, "mean_D": D.mean(),
                         "se_D": se, "z": D.mean() / se if se > 0 else 0.0, "E_logV_minus_hold": lv.mean() - nu * T,
                         "pred_minus_hold": (r - nu) * (T - tau.mean())})
    return pd.DataFrame(rows)

# =====================================================================================================================
# (2) Two barriers
# =====================================================================================================================


def _mc_two_barrier(rng, n: int, a: float, b: float, nu: float, sig: float, steps: int, max_days: int = 4000) -> dict:
    """Simulate X on a grid of `steps` per day (daily units) until it leaves (-b, a); P(up first), its SE and the
    share of paths still inside after max_days."""
    d = 1.0 / steps
    x = np.zeros(n)
    idx = np.arange(n)
    res = np.zeros(n, np.int8)
    for _ in range(max_days * steps):
        if len(idx) == 0:
            break
        x[idx] += nu * d + sig * math.sqrt(d) * rng.standard_normal(len(idx))
        xi = x[idx]
        up, dn = xi >= a, xi <= -b
        res[idx[up]], res[idx[dn]] = 1, -1
        idx = idx[~(up | dn)]
    p = float(np.mean(res == 1))
    return {"p": p, "se": math.sqrt(max(p * (1 - p), 1e-12) / n), "unresolved": float(np.mean(res == 0))}


def check_two_barrier(n_daily: int = 400_000, n_fine: int = 100_000, steps_fine: int = 64, seed: int = SEED + 1,
                      sigma: float = 0.6, mus=(-0.30, 0.0, 0.40),
                      bands=((0.10, 0.10), (0.20, 0.10), (0.05, 0.15))) -> pd.DataFrame:
    """Closed form vs simulation, in daily units (nu_d = (mu - sigma^2/2) / 252, sigma_d = sigma / sqrt(252)).
    Fine monitoring (steps_fine per day) is compared with the closed form at barriers shifted by
    0.5826 sigma_d / sqrt(steps_fine) (the residual discreteness) and unshifted; daily monitoring with the BGK-shifted
    closed form (shift 0.5826 sigma_d) and the unshifted one."""
    rng = np.random.default_rng(seed)
    sd = sigma / math.sqrt(TD)
    rows = []
    for mu in mus:
        nu = (mu - 0.5 * sigma ** 2) / TD
        for a, b in bands:
            pc = p_up_closed(a, b, nu, sd)
            sh_f, sh_d = BGK * sd / math.sqrt(steps_fine), BGK * sd
            pf = p_up_closed(a + sh_f, b + sh_f, nu, sd)
            pdly = p_up_closed(a + sh_d, b + sh_d, nu, sd)
            mf = _mc_two_barrier(rng, n_fine, a, b, nu, sd, steps_fine)
            md = _mc_two_barrier(rng, n_daily, a, b, nu, sd, 1)
            rows.append({"mu": mu, "sigma": sigma, "a": a, "b": b, "nu_daily": nu, "p_closed": pc,
                         "p_limit_b_over_ab": b / (a + b),
                         "mc_fine": mf["p"], "se_fine": mf["se"], "p_closed_fine_shift": pf,
                         "z_fine_vs_shifted": (mf["p"] - pf) / mf["se"], "z_fine_vs_closed": (mf["p"] - pc) / mf["se"],
                         "mc_daily": md["p"], "se_daily": md["se"], "p_bgk_daily": pdly,
                         "err_daily_vs_bgk": md["p"] - pdly, "z_daily_vs_bgk": (md["p"] - pdly) / md["se"],
                         "err_daily_vs_closed": md["p"] - pc, "z_daily_vs_closed": (md["p"] - pc) / md["se"],
                         "unresolved": max(mf["unresolved"], md["unresolved"])})
    return pd.DataFrame(rows)

# =====================================================================================================================
# (3) Martingale check of the fill model
# =====================================================================================================================


def check_martingale(n_paths: int = 400_000, n_days: int = 20, n_sub: int = 10, seed: int = SEED + 2, r: float = R,
                     sigmas=(0.4, 0.9), xs=(0.05, 0.10, 0.20), chunk: int = 50_000) -> pd.DataFrame:
    """With mu = r: discounted expected value per unit of S0 of holding, of the resting limit filled at the first
    monitored print at or above it (an exact stopping rule, n_sub prints a session), and of the limit with the daily
    bridge and cash from the close of the fill day (slightly below 1 by about r x half a session x P(fill)). Each
    value minus 1, with SE and z; 'paired' columns are differences from holding on the same paths (antithetic)."""
    rng = np.random.default_rng(seed)
    T = n_days * DT
    rows = []
    for sig in sigmas:
        nu = r - 0.5 * sig ** 2
        d = DT / n_sub
        m = n_days * n_sub
        res = {}
        done = 0
        while done < n_paths:
            k = min(chunk, n_paths - done) // 2
            z = rng.standard_normal((k, m))
            z = np.vstack([z, -z])
            X = np.cumsum(nu * d + sig * math.sqrt(d) * z, axis=1)
            u = rng.random((k, n_days))
            u = np.vstack([u, u])
            lc = X[:, n_sub - 1::n_sub]
            lo = np.c_[np.zeros(2 * k), lc[:, :-1]]
            hold = np.exp(-r * T + X[:, -1])
            for x in xs:
                b = math.log1p(x)
                hit = X >= b
                any_ = hit.any(axis=1)
                f = hit.argmax(axis=1)
                tau = np.where(any_, (f + 1) * d, T)
                g_print = np.exp(-r * tau + X[np.arange(2 * k), np.where(any_, f, m - 1)])
                kd, px = gtc_fill(lo, lc, u, sig, x)
                g_lim = np.where(kd > 0, px * np.exp(-r * kd * DT), hold)
                for name, v in (("hold", hold), ("gtc_print", g_print), ("gtc_limit_daily", g_lim)):
                    a_ = res.setdefault((x, name), {"v": [], "dv": []})
                    a_["v"].append(0.5 * (v[:k] + v[k:]))
                    a_["dv"].append(0.5 * ((v - hold)[:k] + (v - hold)[k:]))
            done += 2 * k
        for (x, name), a_ in res.items():
            v, dv = np.concatenate(a_["v"]), np.concatenate(a_["dv"])
            se, sed = v.std(ddof=1) / math.sqrt(len(v)), dv.std(ddof=1) / math.sqrt(len(dv))
            rows.append({"sigma": sig, "mu": r, "r": r, "x": x, "T_sessions": n_days, "strategy": name,
                         "n_paths": 2 * len(v), "disc_value_minus_1": v.mean() - 1.0, "se": se,
                         "z": (v.mean() - 1.0) / se if se > 0 else 0.0, "paired_minus_hold": dv.mean(),
                         "se_paired": sed, "z_paired": dv.mean() / sed if sed > 0 else 0.0})
    return pd.DataFrame(rows)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="legacy theory checks of the fy engine (synthetic only)")
    ap.add_argument("--quick", action="store_true", help="small path counts (smoke run)")
    ap.add_argument("--out", default=RESULTS)
    ap.add_argument("--only", default="wald,barrier,martingale")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    q = a.quick
    only = set(a.only.split(","))
    summary = {"seed": SEED, "r": R, "quick": q}
    t0 = time.time()
    if "wald" in only:
        w = check_wald(n_paths=20_000 if q else 200_000)
        w.to_csv(os.path.join(a.out, "theory_wald.csv"), index=False)
        summary["wald"] = {"max_abs_z": float(w["z"].abs().max()), "rows": int(len(w))}
        print(w[["mu", "sigma", "rule", "E_tau_sessions", "E_logV", "pred_wald", "diff", "se_D", "z"]]
              .round(5).to_string(index=False), flush=True)
    if "barrier" in only:
        tb = check_two_barrier(n_daily=40_000 if q else 400_000, n_fine=10_000 if q else 100_000)
        tb.to_csv(os.path.join(a.out, "theory_two_barrier.csv"), index=False)
        summary["two_barrier"] = {"max_abs_z_fine_vs_shifted": float(tb["z_fine_vs_shifted"].abs().max()),
                                  "max_abs_err_daily_vs_bgk": float(tb["err_daily_vs_bgk"].abs().max()),
                                  "max_abs_err_daily_vs_closed": float(tb["err_daily_vs_closed"].abs().max())}
        print(tb[["mu", "a", "b", "p_closed", "mc_fine", "z_fine_vs_shifted", "mc_daily", "p_bgk_daily",
                  "err_daily_vs_bgk", "err_daily_vs_closed"]].round(4).to_string(index=False), flush=True)
    if "martingale" in only:
        mg = check_martingale(n_paths=40_000 if q else 400_000)
        mg.to_csv(os.path.join(a.out, "theory_martingale.csv"), index=False)
        summary["martingale"] = {s_: {"max_abs_z": float(g["z"].abs().max()),
                                      "max_abs_z_paired": float(g["z_paired"].abs().max()),
                                      "max_abs_dev": float(g["disc_value_minus_1"].abs().max())}
                                 for s_, g in mg.groupby("strategy")}
        print(mg.round(6).to_string(index=False), flush=True)
    summary["seconds"] = time.time() - t0
    with open(os.path.join(a.out, "theory_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=_json_default)


if __name__ == "__main__":
    main()
