"""Helpers of the part A tests (LIVE_LETF 19.1): calendars and frames, GBM set-ups of both engines, the sub-step
two-barrier simulator (T3's test switch), the exact quadrature of the production rules on a grid of the fund's log
level (T4), synthetic pools and synthetic DEV data trees (T13, T17). Synthetic data only."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

import fy_model as M


# --------------------------------------------------------------------------------------------- frames

def calendar_frame(entry: str = "2026-12-18", d=None, half=None, sessions=None) -> pd.DataFrame:
    """Schema C: 31 rows k = 0..30. Default sessions: business days from `entry`; d from the gaps (forward)."""
    if sessions is None:
        s = pd.bdate_range(entry, periods=32)
        sessions = [str(x.date()) for x in s]
    sessions = list(sessions)
    if d is None:
        d = [(pd.Timestamp(sessions[i + 1]) - pd.Timestamp(sessions[i])).days / 360.0 for i in range(31)]
    if half is None:
        half = [False] * 31
    return pd.DataFrame({"k": np.arange(31, dtype=np.int64), "session": sessions[:31], "d": np.asarray(d, float)[:31],
                         "half_day": np.asarray(half, bool)[:31]})


def livecal_calendar(entry: str) -> pd.DataFrame:
    """Schema C from research/live/livecal (sessions without closures, half days, forward accrual)."""
    import sys
    root = Path(__file__).resolve().parents[4]
    p = str(root / "research" / "live")
    if p not in sys.path:
        sys.path.insert(0, p)
    import livecal
    ss = livecal.sessions_from(entry, 32)
    sessions = [str(x.date()) for x in ss]
    d = [(ss[i + 1] - ss[i]).days / 360.0 for i in range(31)]
    half = [livecal.is_half_day(x) for x in ss[:31]]
    return calendar_frame(entry, d=d, half=half, sessions=sessions)


def ustate_row(key: str, group: str, *, h=0.0002, q=0.0002, ss62=None, sigma_c_d=0.015, partial=float("nan"),
               react_today=False, react_k=float("nan"), earn_status=None, rf=0.04, n_paths=4000, n_hist=1260,
               asof="2026-12-17", flags="") -> dict:
    if ss62 is None:
        ss62 = 62 * sigma_c_d ** 2
    if earn_status is None:
        earn_status = "confirmed" if group == "single" else "not_single"
    return {"underlying_key": key, "model_group": group, "asof": asof, "n_hist": int(n_hist), "h": float(h),
            "q": float(q), "ss62": float(ss62), "sigma_c_d": float(sigma_c_d), "partial": float(partial),
            "react_today": bool(react_today), "react_k": float(react_k), "earn_status": earn_status, "rf": float(rf),
            "n_paths": int(n_paths), "flags": flags}


def funds_frame(rows) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": t, "underlying_key": u, "L": int(L), "c": float(c), "cost_side_bps": float(b)}
                         for (t, u, L, c, b) in rows], columns=list(M.F_COLUMNS))


# ------------------------------------------------------------------------------------------ GBM set-ups

def comparator_paths(sigma: float, phi_g: float, rf: float, N: int, seed: int, d=1.0 / 360, half=None) -> dict:
    d = np.full(31, float(d)) if np.ndim(d) == 0 else np.asarray(d, float)
    half = np.zeros(31, bool) if half is None else np.asarray(half, bool)
    return M.simulate_comparator(sigma, phi_g, d, half, rf, N, np.random.default_rng(seed))


def gaussian_pool(n: int, phi_g: float, seed: int) -> np.ndarray:
    """Moment-matched independent Gaussian (zg, zc) with E[zg^2] = phi_g, E[zc^2] = 1 - phi_g exactly."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, 2))
    a = a - a.mean(axis=0)
    a = a / a.std(axis=0)
    zg = a[:, 0] * math.sqrt(phi_g)
    zc = a[:, 1] * math.sqrt(1 - phi_g)
    zc = zc - zg * float(np.mean(zg * zc)) / max(float(np.mean(zg * zg)), 1e-300) if phi_g > 0 else zc
    zc = zc - zc.mean()
    zc = zc * math.sqrt((1 - phi_g) / float(np.mean(zc * zc)))
    return np.column_stack([zg, zc])


def flat_umodel(pool: np.ndarray, kappa=(1.0, 0.0), group: str = "broad") -> M.UModel:
    """A model engine with constant variance (alpha = gamma = beta = phi = 0) on a given pool."""
    z = pool[:, 0] + pool[:, 1]
    hz = math.sqrt(M.HALF_RATIO)
    kt = M.KTable([(1.0, z)])
    kth = M.KTable([(1.0, pool[:, 0] + hz * pool[:, 1])])
    vg, vc = float(np.mean(pool[:, 0] ** 2)), float(np.mean(pool[:, 1] ** 2))
    return M.UModel(key="FLAT", group=group, alpha=0.0, gamma=0.0, beta=0.0, phi=0.0, pi=M.pool_pi(pool), rho=0.0,
                    k0h=kappa[0], k1h=kappa[1], k0l=kappa[0], k1l=kappa[1], phi_g=vg / (vg + vc), v_c=vc, w_own=0.0,
                    own=None, grp=pool, ktab=kt, ktab_half=kth, earn=None, enough_history=True, params_src="dev_own")


def one_barrier_p(b: float, nu: float, s: float, T: float) -> float:
    """P(max over [0, T] of nu t + s W_t >= b), b > 0."""
    st = s * math.sqrt(T)
    return float(ndtr((nu * T - b) / st) + math.exp(2 * nu * b / s ** 2) * ndtr((-b - nu * T) / st))


def one_barrier_min_p(b: float, nu: float, s: float, T: float) -> float:
    """P(min over [0, T] of nu t + s W_t <= -b), b > 0."""
    st = s * math.sqrt(T)
    return float(ndtr((-b - nu * T) / st) + math.exp(-2 * nu * b / s ** 2) * ndtr((-b + nu * T) / st))


def two_barrier_mc(a: float, b: float, nu: float, s: float, H: int, N: int, seed: int, substeps: int = 78,
                   gap_share: float = 0.0) -> dict:
    """T3's test switch: X = nu t + s W per session, each session split into `substeps` steps; the take-profit (+a)
    by fy_model.bridge_p_max and the stop (-b) by fy_model.bridge_p_min on every step (the stop monitored by the
    bridge minimum, not on the close). With gap_share > 0 the first step of a session is an overnight jump of that
    variance share (touches at the open by the jump's end point only). Returns p_up, p_dn, p_none."""
    rng = np.random.default_rng(seed)
    x = np.zeros(N)
    up = np.zeros(N, bool)
    dn = np.zeros(N, bool)
    dt = 1.0 / substeps
    for _k in range(H):
        alive = ~(up | dn)
        if gap_share > 0:
            g = x + nu * 0.0 + s * math.sqrt(gap_share) * rng.standard_normal(N)
            hit_u = alive & (g >= a)
            hit_d = alive & ~hit_u & (g <= -b)
            up |= hit_u
            dn |= hit_d
            x = g
            sc = s * math.sqrt(1 - gap_share)
        else:
            sc = s
        for _j in range(substeps):
            alive = ~(up | dn)
            xn = x + nu * dt + sc * math.sqrt(dt) * rng.standard_normal(N)
            s2 = sc * sc * dt
            pu = M.bridge_p_max(a, x, xn, s2)
            pd_ = M.bridge_p_min(-b, x, xn, s2)
            u = rng.random(N)
            v = rng.random(N)
            hu = alive & (u < pu)
            hd = alive & (v < pd_)
            both = hu & hd
            # both in one sub-step: negligible; split by which bound the end point is nearer
            hu_f = hu & (~both | (xn >= 0.5 * (a - b)))
            hd_f = hd & ~hu_f
            up |= hu_f
            dn |= hd_f
            x = xn
    return {"p_up": float(up.mean()), "p_dn": float(dn.mean()), "p_none": float((~(up | dn)).mean())}


# --------------------------------------------------------------------------------- T4: exact quadrature

class QuadResult:
    def __init__(self, probs: dict, e_ret: float, atoms: dict, edges: np.ndarray, hist: np.ndarray):
        self.p = probs
        self.e_ret = e_ret
        self.atoms = atoms                    # value -> mass
        self.edges = edges
        self.hist = hist

    def cdf(self, x: float) -> float:
        """Mass at or below x: bins uniform inside, atoms as jumps."""
        lo, hi = self.edges[:-1], self.edges[1:]
        frac = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        c = float(np.sum(self.hist * frac))
        c += sum(m for v, m in self.atoms.items() if v <= x)
        return c

    def total(self) -> float:
        return float(self.hist.sum() + sum(self.atoms.values()))

    def quantile(self, q: float) -> float:
        """The smallest x with cdf(x) >= q total (bisection)."""
        tot = self.total()
        lo, hi = -1.0 - 1e-9, float(self.edges[-1]) + 1e-9
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) >= q * tot:
                hi = mid
            else:
                lo = mid
        return hi

    def density(self, x: float, half_width: float = 0.004) -> float:
        lo, hi = x - half_width, x + half_width
        i0 = max(int(np.searchsorted(self.edges, lo)) - 1, 0)
        i1 = min(int(np.searchsorted(self.edges, hi)), len(self.hist))
        return float(self.hist[i0:i1].sum() / (self.edges[i1] - self.edges[i0]))


def quad_comparator(L: float, c: float, rf: float, d: float, sigma: float, phi: float, tp: float, stop: float,
                    H: int, cost_bps: float = 10.0, dy: float = 5e-4, n_g: int = 200, n_i: int = 400,
                    r_lo: float = -0.7, r_hi: float = 0.7, nbin: int = 7000) -> QuadResult:
    """Exact quadrature of the production rules (6.8) for the comparator's GBM (gap share phi, bridge variance
    (1 - phi) sigma^2), a fund (L, c), constant rf and d, take-profit tp and close stop `stop`, hold H: a recursion on a
    grid of the fund's log level with the overnight step (gap fill at the open), the session step (bridge touch, close
    stop, the stop winning a same-session tie, ruin by the other extreme) and Gaussian integrals by exact cell
    masses split at every threshold."""
    b_ = cost_bps / 1e4
    cf = (1 - b_) / (1 + b_)
    kk = ((L - 1) * rf + c) * d
    sg, sc = sigma * math.sqrt(phi), sigma * math.sqrt(1 - phi)
    s2 = sc * sc
    mu_c = math.log1p(rf * d) - 0.5 * sigma * sigma
    Ptp, Psl = 1 + tp, 1 - stop
    jlo, jhi = math.ceil(math.log(Psl) / dy), math.floor(math.log(Ptp) / dy)
    ys = np.arange(jlo, jhi + 1) * dy
    Mn = len(ys)
    i0 = -jlo
    edges = np.linspace(r_lo, r_hi, nbin + 1)
    bw = edges[1] - edges[0]

    def hist_add(store, rows, vals, w):
        """store (J, nbin) += histogram of vals with weights w per row."""
        J = vals.shape[0]
        v = vals.reshape(J, -1)
        ww = w.reshape(J, -1)
        idx = np.clip(((v - r_lo) / bw).astype(np.int64), 0, nbin - 1)
        flat = (np.arange(J)[:, None] * nbin + idx).ravel()
        store[rows] += np.bincount(flat, weights=ww.ravel(), minlength=J * nbin).reshape(J, nbin)

    ge = np.linspace(-8 * sg, 8 * sg, n_g + 1) if sg > 0 else None
    ie = np.linspace(mu_c - 8 * sc, mu_c + 8 * sc, n_i + 1)
    Phi_i = ndtr((ie - mu_c) / sc)
    T = np.zeros((Mn, Mn))
    out = {k: np.zeros(Mn) for k in ("gap", "gapR", "tp", "stop", "stopR", "ruin", "surv", "survR")}
    gapH = np.zeros((Mn, nbin))
    stopH = np.zeros((Mn, nbin))
    survH = np.zeros((Mn, nbin))
    if L > 0:
        br = math.log(1 - (1 - kk - M.ZERO) / L)
    else:
        br = math.log(1 + (1 - kk - M.ZERO) / (-L))
    J = 8
    for j0 in range(0, Mn, J):
        rows = np.arange(j0, min(Mn, j0 + J))
        F = np.exp(ys[rows])                                  # (J,)
        argt = 1 + (Ptp / F - 1 + kk) / L
        gstar = np.where(argt > 0, np.log(np.where(argt > 0, argt, 1.0)), np.inf if L < 0 else -np.inf)
        if L < 0:
            gstar = np.where(argt > 0, gstar, -np.inf)       # L < 0: gap region g <= g*; none if impossible
        args = 1 + (Psl / F - 1 + kk) / L
        xs = np.where(args > 0, np.log(np.where(args > 0, args, 1.0)), (-np.inf if L > 0 else np.inf))
        # g cells: (J, n_g) non-gap and gap parts
        if sg > 0:
            lo, hi = ge[:-1][None, :], ge[1:][None, :]
            gs = gstar[:, None]
            if L > 0:
                a_lo, a_hi = lo, np.minimum(hi, gs)
                b_lo, b_hi = np.maximum(lo, gs), hi
            else:
                a_lo, a_hi = np.maximum(lo, gs), hi
                b_lo, b_hi = lo, np.minimum(hi, gs)
            m_ng = np.clip(ndtr(a_hi / sg) - ndtr(a_lo / sg), 0, None) * (a_hi > a_lo)
            m_gp = np.clip(ndtr(b_hi / sg) - ndtr(b_lo / sg), 0, None) * (b_hi > b_lo)
            g_ng = 0.5 * (a_lo + a_hi)
            g_gp = 0.5 * (b_lo + b_hi)
        else:
            m_ng = np.ones((len(rows), 1))
            m_gp = np.zeros((len(rows), 1))
            g_ng = np.zeros((len(rows), 1))
            g_gp = np.zeros((len(rows), 1))
        # gap take-profit at the open
        fo = 1 + L * np.expm1(g_gp) - kk
        Rg = F[:, None] * np.maximum(fo, 0) * cf - 1
        out["gap"][rows] += m_gp.sum(axis=1)
        out["gapR"][rows] += (m_gp * Rg).sum(axis=1)
        hist_add(gapH, rows, Rg, m_gp)
        # session: i cells split at the stop threshold i_s = x_s - g
        i_s = xs[:, None, None] - g_ng[:, :, None]           # (J, n_g, 1)
        lo, hi = ie[:-1][None, None, :], ie[1:][None, None, :]
        if L > 0:
            s_lo, s_hi = lo, np.minimum(hi, i_s)             # stop part (x below)
            c_lo, c_hi = np.maximum(lo, i_s), hi
        else:
            s_lo, s_hi = np.maximum(lo, i_s), hi             # stop part (x above)
            c_lo, c_hi = lo, np.minimum(hi, i_s)
        m_st = np.clip(ndtr((s_hi - mu_c) / sc) - ndtr((s_lo - mu_c) / sc), 0, None) * (s_hi > s_lo)
        m_ct = np.clip(ndtr((c_hi - mu_c) / sc) - ndtr((c_lo - mu_c) / sc), 0, None) * (c_hi > c_lo)
        g3 = g_ng[:, :, None]
        w3 = m_ng[:, :, None]
        x_st = g3 + 0.5 * (s_lo + s_hi)
        x_ct = g3 + 0.5 * (c_lo + c_hi)

        def ruin_p(x):
            if L > 0:
                return M.bridge_p_min(br, g3, x, s2)
            return M.bridge_p_max(br, g3, x, s2)

        fc_st = 1 + L * np.expm1(x_st) - kk
        pr_st = np.where(fc_st <= M.ZERO, 1.0, ruin_p(x_st))
        fc_ct = 1 + L * np.expm1(x_ct) - kk
        pr_ct = np.where(fc_ct <= M.ZERO, 1.0, ruin_p(x_ct))
        gs3 = gstar[:, None, None]
        if L > 0:
            pt = M.bridge_p_max(gs3, g3, x_ct, s2)
        else:
            pt = np.where(np.isfinite(gs3), M.bridge_p_min(gs3, g3, x_ct, s2), 0.0)
        wst = w3 * m_st
        wct = w3 * m_ct
        Fj = F[:, None, None]
        Rst = Fj * np.maximum(fc_st, 0) * cf - 1
        out["stop"][rows] += (wst * (1 - pr_st)).sum(axis=(1, 2))
        out["stopR"][rows] += (wst * (1 - pr_st) * Rst).sum(axis=(1, 2))
        hist_add(stopH, rows, Rst, wst * (1 - pr_st))
        out["ruin"][rows] += (wst * pr_st).sum(axis=(1, 2)) + (wct * pr_ct).sum(axis=(1, 2))
        out["tp"][rows] += (wct * (1 - pr_ct) * pt).sum(axis=(1, 2))
        ws = wct * (1 - pr_ct) * (1 - pt)
        Rs = Fj * np.maximum(fc_ct, 0) * cf - 1
        out["surv"][rows] += ws.sum(axis=(1, 2))
        out["survR"][rows] += (ws * Rs).sum(axis=(1, 2))
        hist_add(survH, rows, Rs, ws)
        # transition of survivors to the grid (linear split in log level)
        yn = ys[rows][:, None, None] + np.log(np.maximum(fc_ct, 1e-300))
        u = np.clip((yn - ys[0]) / dy, 0, Mn - 1)
        k0 = np.floor(u).astype(np.int64)
        k0 = np.minimum(k0, Mn - 2)
        fr = u - k0
        Jn = len(rows)
        base = (np.arange(Jn)[:, None, None] * Mn)
        T[rows] += (np.bincount((base + k0).ravel(), weights=(ws * (1 - fr)).ravel(), minlength=Jn * Mn)
                    + np.bincount((base + k0 + 1).ravel(), weights=(ws * fr).ravel(), minlength=Jn * Mn)
                    ).reshape(Jn, Mn)
    p = np.zeros(Mn)
    p[i0] = 1.0
    acc = {"tp_gap": 0.0, "tp_touch": 0.0, "stop_close": 0.0, "ruin": 0.0, "time": 0.0}
    er = 0.0
    hist = np.zeros(nbin)
    for t in range(1, H + 1):
        acc["tp_gap"] += p @ out["gap"]
        acc["tp_touch"] += p @ out["tp"]
        acc["stop_close"] += p @ out["stop"]
        acc["ruin"] += p @ out["ruin"]
        er += p @ out["gapR"] + p @ out["stopR"] + (p @ out["tp"]) * (Ptp * cf - 1) - (p @ out["ruin"])
        hist += p @ gapH + p @ stopH
        if t < H:
            p = p @ T
        else:
            acc["time"] = p @ out["surv"]
            er += p @ out["survR"]
            hist += p @ survH
    probs = {"p_tp": acc["tp_gap"] + acc["tp_touch"], "p_stop": acc["stop_close"] + acc["ruin"],
             "p_time": acc["time"], "p_tp_gap": acc["tp_gap"], "p_ruin": acc["ruin"]}
    atoms = {Ptp * cf - 1: acc["tp_touch"], -1.0: acc["ruin"]}
    return QuadResult(probs, er, atoms, edges, hist)


# --------------------------------------------------------------------------------- synthetic DEV trees

def gjr_simulate(n_names: int, n: int, alpha: float, gamma: float, beta: float, phi: float, pool: np.ndarray,
                 seed: int, rf_d: float = 0.03 / 360, h0: float = 1e-4) -> np.ndarray:
    """Daily log returns (n_names, n) of the component GJR with FHS shocks from `pool` and the exact mean."""
    z = pool[:, 0] + pool[:, 1]
    kt = M.KTable([(1.0, z)])
    pi = M.pool_pi(pool)
    rho = alpha + gamma * pi + beta
    rng = np.random.default_rng(seed)
    h = np.full(n_names, h0) * np.exp(rng.normal(0, 0.3, n_names))
    q = h.copy()
    R = np.empty((n_names, n))
    for t in range(n):
        sig = np.sqrt(h)
        zz = z[rng.integers(0, len(z), n_names)]
        eps = sig * zz
        R[:, t] = math.log1p(rf_d) - kt(sig) + eps
        qn = (1 - phi) * q + phi * eps * eps
        h = (1 - rho) * qn + alpha * eps * eps + gamma * np.where(eps < 0, eps * eps, 0) + beta * h
        q = qn
    return R


def write_bars(root: Path, sym: str, dates, close, rng, open_ratio_sd=0.004) -> None:
    """A Yahoo-shaped bar file (date, open, high, low, close, adj_close, volume, dividend, split)."""
    close = np.asarray(close, float)
    n = len(close)
    pc = np.r_[close[0], close[:-1]]
    o = pc * np.exp(rng.normal(0, open_ratio_sd, n))
    hi = np.maximum(o, close) * np.exp(np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, close) * np.exp(-np.abs(rng.normal(0, 0.004, n)))
    df = pd.DataFrame({"date": pd.DatetimeIndex(dates), "open": o, "high": hi, "low": lo, "close": close,
                       "adj_close": close, "volume": np.full(n, 1e6), "dividend": np.zeros(n), "split": np.zeros(n)})
    root.mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / f"{sym}.parquet", index=False)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "") not in ("", "0")
