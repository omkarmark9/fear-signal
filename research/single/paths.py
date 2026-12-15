"""Daily OHLC price paths for one stock (or a panel of stocks), and the fitter that calibrates them.

Research only: nothing here places, routes or previews an order. Prices are simulated; no data is downloaded.

Parametric model (mode='param'), sessions t = 1..H, prices O_t, H_t, L_t, C_t, C_0 = s0
  session variance       sigma_t^2 = min(h_t m(a_t)^2, s2_cap)
  IPO-age multiplier     m(a)^2 = 1 + A exp(-a / tau),   a = sessions since the first session (IPO day = 0)
  standardized shock     e_t = eps_g + eps_c   (mean 0, variance 1)
     overnight (gap)     eps_g = sqrt(theta_d) z1 + (J_t - lam E[Y]),   J_t = sum_{k <= N_t} Y_k, N_t ~ Poisson(lam)
     intraday (body)     eps_c = sqrt(theta_c) z2,   theta_c = 1 - theta_d - lam E[Y^2]
     z1, z2: unit-variance Student-t(nu) clipped at +-t_cap sd and rescaled to unit variance (normal if nu=inf)
     Y: Kou double exponential in sigma units: +Exp(mean eta_up) w.p. p_up, else -Exp(mean eta_dn), each
        truncated at jump_cap (so every moment generating function below is finite)
  log gap   ln(O_t/C_{t-1}) = s_g mu_d       - K_g(sigma_t) + sigma_t eps_g
  log body  ln(C_t/O_t)     = (1 - s_g) mu_d - K_c(sigma_t | w_t) + sigma_t eps_c
     K_g is the cumulant generating function of sigma eps_g. The body's t is drawn as a normal scale mixture,
     z2 = clip(sqrt(w_t) N, +-t_cap) with w_t = (nu - 2) / chi2_nu (times the unit-variance rescaling), and
     K_c(sigma | w) = ln E[exp(sigma eps_c) | w] (= sigma^2 theta_c w / 2 unless the clip binds), so
     E[O_t/C_{t-1} | past] = exp(s_g mu_d) and E[C_t/O_t | past, w_t] = exp((1 - s_g) mu_d) EXACTLY:
     mu_d is the log of the expected gross return of a session (s_g = drift_gap_share).
  GJR-GARCH(1,1) on the seasoned (de-aged) variance, variance targeted:
     h_{t+1} = omega + (alpha + gamma 1[e_t < 0]) h_t e_t^2 + beta h_t,
     omega = sigma_d^2 (1 - alpha - beta - gamma kappa),  kappa = E[e^2 1(e < 0)]  (1/2 when symmetric),
     so the long-run variance of a session at age a is m(a)^2 sigma_d^2. When
     E[(beta + (alpha + gamma 1(e < 0)) e^2)^2] >= 1 (PathParams.moment4_condition; the defaults give 1.08)
     the variance has a power-law tail and returns have infinite kurtosis: rare explosive episodes dominate
     pooled statistics, and s2_cap (absolute, on h and on sigma_t^2) bounds them.
  Highs and lows (hl='bridge'): given w_t the intraday log path is a Brownian motion with variance
     v_t = sigma_t^2 theta_c w_t (a t-day is a Gaussian day at a random clock), so given O_t and C_t it is a
     Brownian bridge whose maximum and minimum have the exact laws
     ln(H/O) = (c + sqrt(c^2 + 2 v_t E1)) / 2,   ln(L/O) = (c - sqrt(c^2 + 2 v_t E2)) / 2,   E1, E2 ~ Exp(1)
     (drawn independently: the joint law of the two is not used). Because the intraday price is then a
     martingale (times the drift) given w_t, a limit order filled where the path first touches it is
     consistent with optional stopping; a bridge at the unconditional variance with t-distributed closes is
     not (it understates the range of big-move days: a +20% GTC target then loses about 0.2% per trade on
     a driftless 90%-vol stock). hl='bootstrap' instead draws the shadows (ln H - max(ln O, ln C)) / sigma and
     (min(ln O, ln C) - ln L) / sigma of a fitted panel, jointly, from the bucket of the simulated
     standardized body.
Filtered historical simulation (mode='fhs'): standardized bars (g, u, dn, c) / sigma of a fitted panel are
  resampled (own name w.p. 1 - w_xs, any name otherwise), with the same GJR variance and an exact drift from
  the empirical CGFs of the resampled gap and of the resampled session return (as research/edge/sim.py).
  Its default highs and lows are the resampled bar's own (hl='pool'); hl='bridge' there uses the
  unconditional intraday variance (no mixing variable is known for a resampled bar).
Events: deterministic overlays on chosen sessions (1-based index or date): a mean shift (log of the expected
  gross multiplier of that session), an extra variance (absolute, an extra clipped-t shock, drawn as a scale
  mixture like the body) and an extra jump with a probability (Kou size law x jump_scale x sigma_t), at the
  open or intraday, each compensated exactly; by default they do not feed the GARCH state (as the repo treats
  earnings days). An intraday event jump is spread into the bridge variance (treated as diffusion).
Fitter (fit_panel): pooled Gaussian QML of the GJR with per-name variance targets shrunk toward the
  cross-sectional median (SHRINK_DAYS = 60, MIN_DAYS = 40), event days neutral in the filter and excluded
  from the likelihood, missing days leaving the state unchanged, each name starting at its target, all as in
  research/edge/pmodel.py (gjr_filter reproduces pmodel.filter_variance); an optional IPO-age profile by
  profile QML before that; Student-t dof from the intraday bodies; the gap's diffusion share and Kou jumps by
  maximum likelihood with an FFT density; standardized-residual pools and high/low shapes for FHS.
"""
from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

TRADING_DAYS = 252.0
SHRINK_DAYS = 60.0      # prior weight (days) of the cross-sectional variance in each name's target (pmodel)
MIN_DAYS = 40           # valid fit-window days a name needs to enter the likelihood (pmodel)
SQRT2PI = math.sqrt(2.0 * math.pi)

# NYSE full-day closures 2026-2027 (rule-derived; verify against the exchange calendar before relying on them)
NYSE_HOLIDAYS_2026_2027 = (
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
)

__all__ = [
    "PathParams", "Event", "as_events", "Paths", "simulate_paths", "ClippedT", "clipped_t", "Kou", "FHSPool",
    "HLShapes", "PanelArrays", "panel_arrays", "gjr_filter", "gjr_loglik", "fit_age_profile", "PanelFit",
    "fit_panel", "simulate_panel", "bar_stats", "panel_stats", "path_stats", "trading_dates",
    "age_multiplier", "NYSE_HOLIDAYS_2026_2027",
]


# =====================================================================================================
# Innovation laws: clipped Student-t and truncated Kou jumps
# =====================================================================================================

_LG = np.linspace(math.log(1e-6), math.log(4.0), 400)      # log-argument grid of the CGF tables
_G = np.exp(_LG)
_DLG = _LG[1] - _LG[0]


class ClippedT:
    """Unit-variance Student-t (nu dof; standard normal when nu is inf or > 300) clipped at +-cap and rescaled
    to unit variance. Exact cumulant generating function K(s) = ln E[exp(s z)] on a table (symmetric law)."""

    def __init__(self, nu: float, cap: float):
        self.nu, self.cap = float(nu), float(cap)
        self.normal = (not math.isfinite(self.nu)) or self.nu > 300
        if not self.normal and self.nu <= 2.05:
            raise ValueError("nu must exceed 2.05 (finite variance)")
        self.sc = 1.0 if self.normal else math.sqrt((self.nu - 2.0) / self.nu)
        x = np.linspace(0.0, self.cap, 8001)
        if self.normal:
            pdf = np.exp(-0.5 * x * x) / SQRT2PI
            tail = float(special.ndtr(-self.cap))
        else:
            pdf = stats.t.pdf(x / self.sc, self.nu) / self.sc
            tail = float(stats.t.sf(self.cap / self.sc, self.nu))
        var = 2.0 * integrate.simpson(x * x * pdf, x=x) + 2.0 * tail * self.cap ** 2
        self.rs = 1.0 / math.sqrt(var)
        self.tail = tail
        # E[e^{a X}] - 1 = 2 int_0^c (cosh(a x) - 1) pdf + 2 tail (cosh(a c) - 1), cosh(y) - 1 = 2 sinh(y/2)^2
        a = _G[:, None] * self.rs
        em1 = 2.0 * integrate.simpson(2.0 * np.sinh(0.5 * a * x[None, :]) ** 2 * pdf[None, :], x=x, axis=1)
        em1 += 2.0 * tail * 2.0 * np.sinh(0.5 * a[:, 0] * self.cap) ** 2
        self._k = np.log1p(em1) / (_G * _G)                         # K(s) / s^2 (-> 1/2 as s -> 0)

    def draw(self, rng: np.random.Generator, size) -> np.ndarray:
        z = rng.standard_normal(size) if self.normal else rng.standard_t(self.nu, size) * self.sc
        np.clip(z, -self.cap, self.cap, out=z)
        z *= self.rs
        return z

    @property
    def wcap(self) -> float:
        """Largest conditional variance factor used for a bridge: (cap x rescale)^2, the clip in final units."""
        return (self.cap * self.rs) ** 2

    def draw_mix(self, rng: np.random.Generator, size):
        """Draws with the law of draw(), built as a normal scale mixture z = clip(sqrt(w) N, +-cap rs) with
        w = (sc rs)^2 nu / chi2_nu (normal law: w = rs^2), and the mixing variance w itself (the variance of z
        given w before clipping). Given w, z is a (clipped) normal, so a t-day is a Gaussian day run at a
        random clock: its intraday path can be bridged with variance proportional to w."""
        if self.normal:
            z = rng.standard_normal(size)
            w = np.full(z.shape, self.rs * self.rs)
        else:
            w = (self.nu * (self.sc * self.rs) ** 2) / rng.chisquare(self.nu, size)
            z = rng.standard_normal(size) * (np.sqrt(w) / self.rs)
        np.clip(z, -self.cap, self.cap, out=z)
        z *= self.rs
        return z, w

    def K(self, s) -> np.ndarray:
        s = np.abs(np.asarray(s, float))
        ls = np.log(np.clip(s, _G[0], _G[-1]))
        return s * s * np.interp(ls, _LG, self._k)

    def K_cond(self, s, w) -> np.ndarray:
        """ln E[exp(s z) | w] for the law of draw_mix given its mixing variance w: s^2 w / 2 unless the clip
        is within 8.3 conditional sd, else exactly
        ln( e^{s^2 w/2} [Phi(c/q - s q) - Phi(-c/q - s q)] + Phi(-c/q) (e^{s c} + e^{-s c}) ),  q = sqrt(w),
        c = cap rs (computed in logs)."""
        s, w = np.broadcast_arrays(np.abs(np.asarray(s, float)), np.asarray(w, float))
        out = 0.5 * s * s * w
        q = np.sqrt(w)
        c = self.cap * self.rs
        m = c < 8.3 * q
        if np.any(m):
            sm, qm = s[m], q[m]
            x1, x2 = c / qm - sm * qm, -c / qm - sm * qm
            up = x2 > 0                                   # both arguments in the upper tail: use 1 - Phi
            l_big = np.where(up, special.log_ndtr(-x2), special.log_ndtr(x1))
            l_small = np.where(up, special.log_ndtr(-x1), special.log_ndtr(x2))
            l_mid = 0.5 * sm * sm * qm * qm + l_big + np.log1p(-np.exp(l_small - l_big))
            l_tail = special.log_ndtr(-c / qm) + np.logaddexp(sm * c, -sm * c)
            out = np.array(out, float, copy=True)
            out[m] = np.logaddexp(l_mid, l_tail)
        return out


@functools.lru_cache(maxsize=64)
def clipped_t(nu: float, cap: float) -> ClippedT:
    """Cached ClippedT(nu, cap)."""
    return ClippedT(nu, cap)


def _t_cf(u, nu: float) -> np.ndarray:
    """Characteristic function of the unit-variance Student-t (clipping ignored: it is beyond 15 sd)."""
    u = np.abs(np.asarray(u, float))
    if not math.isfinite(nu) or nu > 300:
        return np.exp(-0.5 * u * u)
    x = math.sqrt(nu - 2.0) * u
    out = np.ones_like(x)
    pos = x > 1e-12
    h = 0.5 * nu
    xp = x[pos]
    out[pos] = np.exp(h * np.log(xp) + np.log(special.kve(h, xp)) - xp - special.gammaln(h) - (h - 1.0) * math.log(2.0))
    return out


def _e1(a, c: float):
    """(1 - exp(-a c)) / a with its limit c at a = 0 (a real or complex)."""
    a = np.asarray(a)
    ac = a * c
    small = np.abs(ac) < 1e-8
    safe = np.where(small, 1.0, a)
    return np.where(small, c * (1.0 - 0.5 * ac), -np.expm1(-ac) / safe)


@dataclass(frozen=True)
class Kou:
    """Compound-Poisson double-exponential jumps in sigma units: N ~ Poisson(lam) per session, each jump +Exp
    (mean eta_up) w.p. p_up else -Exp(mean eta_dn), both truncated at cap."""
    lam: float
    p_up: float
    eta_up: float
    eta_dn: float
    cap: float = 20.0

    def _side(self, eta: float):
        e = math.exp(-self.cap / eta)
        z = -math.expm1(-self.cap / eta)
        m1 = (eta - e * (self.cap + eta)) / z
        m2 = (2 * eta * eta - e * (self.cap ** 2 + 2 * self.cap * eta + 2 * eta * eta)) / z
        return 1.0 / eta, z, m1, m2

    @property
    def m1(self) -> float:
        """E[Y] of one jump."""
        return self.p_up * self._side(self.eta_up)[2] - (1 - self.p_up) * self._side(self.eta_dn)[2]

    @property
    def m2(self) -> float:
        """E[Y^2] of one jump."""
        return self.p_up * self._side(self.eta_up)[3] + (1 - self.p_up) * self._side(self.eta_dn)[3]

    def mgf(self, t):
        """E[exp(t Y)] of one jump (t real or complex)."""
        bu, zu, _, _ = self._side(self.eta_up)
        bd, zd, _, _ = self._side(self.eta_dn)
        t = np.asarray(t)
        return self.p_up * bu * _e1(bu - t, self.cap) / zu + (1 - self.p_up) * bd * _e1(bd + t, self.cap) / zd

    def K(self, s):
        """CGF of the compensated session sum J - lam E[Y] at s."""
        s = np.asarray(s, float)
        if self.lam <= 0:
            return np.zeros_like(s)
        return self.lam * (np.real(self.mgf(s)) - 1.0) - s * self.lam * self.m1

    def cf(self, u):
        """Characteristic function of J - lam E[Y]."""
        u = np.asarray(u, float)
        if self.lam <= 0:
            return np.ones(u.shape, complex)
        return np.exp(self.lam * (self.mgf(1j * u) - 1.0) - 1j * u * self.lam * self.m1)

    def sizes(self, rng: np.random.Generator, k: int) -> np.ndarray:
        """k independent jump sizes Y."""
        up = rng.random(k) < self.p_up
        eta = np.where(up, self.eta_up, self.eta_dn)
        z = -np.expm1(-self.cap / eta)
        y = -eta * np.log1p(-rng.random(k) * z)
        return np.where(up, y, -y)

    def draw(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Session sums J (uncompensated) for n paths."""
        if self.lam <= 0:
            return np.zeros(n)
        N = rng.poisson(self.lam, n)
        k = int(N.sum())
        if k == 0:
            return np.zeros(n)
        return np.bincount(np.repeat(np.arange(n), N), weights=self.sizes(rng, k), minlength=n)


def _fft_density(cf, X: float = 60.0, N: int = 2 ** 15):
    """Density on a grid of [-X, X) from a characteristic function (FFT inversion)."""
    dx = 2.0 * X / N
    x = -X + dx * np.arange(N)
    u = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)
    f = np.real(np.fft.fft(cf(u) * np.exp(1j * u * X))) / (N * dx)
    return x, np.maximum(f, 0.0)


@functools.lru_cache(maxsize=256)
def _kappa_param(nu, cap, theta_d, theta_c, lam, p_up, eta_up, eta_dn, jump_cap) -> float:
    kou = Kou(lam, p_up, eta_up, eta_dn, jump_cap)
    cf = lambda u: _t_cf(u * math.sqrt(theta_d), nu) * kou.cf(u) * _t_cf(u * math.sqrt(theta_c), nu)
    x, f = _fft_density(cf, X=max(60.0, 3.0 * jump_cap), N=2 ** 16)
    dx = x[1] - x[0]
    neg = x < 0
    return float(np.sum(x[neg] ** 2 * f[neg]) * dx / (np.sum(x * x * f) * dx))


def age_multiplier(age, A: float, tau: float) -> np.ndarray:
    """Variance multiplier m(a)^2 = 1 + A exp(-a/tau) (a = sessions since the IPO; NaN age -> 1, seasoned)."""
    a = np.asarray(age, float)
    out = 1.0 + A * np.exp(-np.maximum(np.nan_to_num(a, nan=np.inf), 0.0) / tau)
    return out


# =====================================================================================================
# Parameters, events, paths
# =====================================================================================================

@dataclass
class PathParams:
    """Parameters of one stock's daily path model. Array-valued sigma_d, mu_d, h0, age0 give per-path values."""
    sigma_d: float | np.ndarray = 0.05     # seasoned daily vol: long-run sd of a session's log return at m = 1
    alpha: float = 0.05
    gamma: float = 0.08
    beta: float = 0.85
    nu: float = 5.0                        # Student-t dof of z1, z2 (np.inf: normal)
    theta_d: float = 0.08                  # diffusive overnight share of the standardized variance
    lam: float = 0.02                      # jumps per session (Poisson mean), at the open
    p_up: float = 0.5
    eta_up: float = 2.5                    # mean up-jump, sigma units
    eta_dn: float = 2.5                    # mean down-jump, sigma units
    jump_cap: float = 20.0                 # jump sizes truncated at this many sigma
    t_cap: float = 15.0                    # t shocks clipped at this many sd
    mu_d: float | np.ndarray = 0.0         # log of the expected gross return of a session
    drift_gap_share: float = 0.5           # share of mu_d earned overnight
    h0: float | np.ndarray | None = None   # seasoned variance of the first session (None: sigma_d^2)
    age0: float | np.ndarray | None = None  # sessions since the IPO at the first simulated session (None: no age effect)
    age_A: float = 0.0
    age_tau: float = 60.0
    s2_cap: float = 0.25                   # cap on a session's variance (sd 50%)
    kappa: float | None = None             # E[e^2 1(e<0)]; None: computed from the innovation law

    @classmethod
    def from_annual(cls, vol: float, mu: float = 0.0, days: float = TRADING_DAYS, **kw) -> "PathParams":
        """sigma_d = vol / sqrt(days); mu_d = mu / days (mu: continuously compounded expected return a year)."""
        return cls(sigma_d=vol / math.sqrt(days), mu_d=mu / days, **kw)

    def kou(self) -> Kou:
        return Kou(self.lam, self.p_up, self.eta_up, self.eta_dn, self.jump_cap)

    def ct(self) -> ClippedT:
        return clipped_t(float(self.nu), float(self.t_cap))

    @property
    def theta_c(self) -> float:
        return 1.0 - self.theta_d - (self.lam * self.kou().m2 if self.lam > 0 else 0.0)

    def kappa_value(self) -> float:
        if self.kappa is not None:
            return float(self.kappa)
        return _kappa_param(float(self.nu), float(self.t_cap), float(self.theta_d), float(self.theta_c),
                            float(self.lam), float(self.p_up), float(self.eta_up), float(self.eta_dn),
                            float(self.jump_cap))

    def persistence(self, kappa: float | None = None) -> float:
        k = self.kappa_value() if kappa is None else kappa
        return self.alpha + self.beta + self.gamma * k

    def moment4_condition(self, n: int = 2_000_000, seed: int = 0) -> float:
        """E[(beta + (alpha + gamma 1(e < 0)) e^2)^2] under the innovation law (Monte Carlo, n draws). Below 1
        the stationary GJR variance has a finite second moment (returns have finite kurtosis). At or above 1
        it has a power-law tail: sample kurtosis and pooled variance shares are dominated by rare explosive
        episodes (a name's volatility at many times its long-run level for weeks), and the caps (s2_cap,
        jump_cap, t_cap) decide the extremes. Fat-tailed shocks with jumps feeding the GARCH make this common:
        the defaults give about 1.08."""
        rng = np.random.default_rng(seed)
        ct, kou = self.ct(), self.kou()
        e = math.sqrt(self.theta_d) * ct.draw(rng, n) + math.sqrt(self.theta_c) * ct.draw(rng, n)
        if kou.lam > 0:
            e += kou.draw(rng, n) - kou.lam * kou.m1
        return float(np.mean((self.beta + (self.alpha + self.gamma * (e < 0)) * e * e) ** 2))

    def validate(self) -> None:
        if min(self.alpha, self.gamma, self.beta) < 0:
            raise ValueError("GARCH coefficients must be non-negative")
        if not 0 <= self.theta_d < 1 or self.lam < 0 or not 0 <= self.p_up <= 1:
            raise ValueError("bad gap parameters")
        if self.theta_c <= 0.01:
            raise ValueError(f"theta_c = {self.theta_c:.4f}: gap diffusion plus jump variance exceed the total")
        if self.persistence() >= 0.9999:
            raise ValueError("GJR persistence alpha + beta + gamma kappa must be below 1")
        if math.isfinite(self.nu) and self.nu <= 2.05:
            raise ValueError("nu must exceed 2.05 (or be inf)")

    def age_mult2(self, age) -> np.ndarray:
        return age_multiplier(age, self.age_A, self.age_tau)

    def long_run_var(self, age=None) -> np.ndarray:
        """Long-run variance of a session's log return at the given age (seasoned when None)."""
        s2 = np.asarray(self.sigma_d, float) ** 2
        return s2 if age is None else s2 * self.age_mult2(age)

    def annual_vol(self, age=None, days: float = TRADING_DAYS) -> np.ndarray:
        return np.sqrt(self.long_run_var(age) * days)

    def variance_path(self, n_sessions: int) -> np.ndarray:
        """E[sigma_t^2] for t = 1..n (GARCH mean reversion from h0 times the age multiplier; cap ignored);
        its sum is the expected integrated variance over the horizon. Shape [n] or [paths, n]."""
        s2 = np.asarray(self.sigma_d, float) ** 2
        h = s2 if self.h0 is None else np.asarray(self.h0, float)
        s2, h = np.broadcast_arrays(s2, h)
        t = np.arange(n_sessions)
        eh = s2[..., None] + (h - s2)[..., None] * self.persistence() ** t
        if self.age0 is not None:
            eh = eh * self.age_mult2(np.asarray(self.age0, float)[..., None] + t)
        return eh


@dataclass
class Event:
    """Deterministic overlay on one session.
    when: 1-based session index of the simulation, or a date (resolved against the simulation's dates).
    mean_shift: log of the expected gross multiplier of that session (exact: E[gross] *= exp(mean_shift)).
    extra_var: extra variance of the session's log return (absolute units, e.g. 0.08**2), a clipped-t shock.
    jump_prob: probability of one extra jump, size = Kou size law x jump_scale x sigma_t.
    at: 'open' (the gap) or 'intraday' (the body; the bridge then gets the extra variance as diffusion).
    feedback: whether the event's extra shock enters the GARCH update (False: neutral, as the repo's earnings)."""
    when: int | str | pd.Timestamp
    mean_shift: float = 0.0
    extra_var: float = 0.0
    jump_prob: float = 0.0
    jump_scale: float = 1.0
    at: str = "open"
    feedback: bool = False
    label: str = ""


def as_events(events) -> list:
    """Normalize Event objects, tuples (when, mean_shift, extra_var, jump_prob[, jump_scale, at, feedback])
    and dicts into a list of Event."""
    out = []
    for e in events or ():
        if isinstance(e, Event):
            out.append(e)
        elif isinstance(e, dict):
            out.append(Event(**e))
        else:
            out.append(Event(*e))
    for e in out:
        if e.at not in ("open", "intraday"):
            raise ValueError("Event.at must be 'open' or 'intraday'")
        if e.extra_var < 0 or not 0 <= e.jump_prob <= 1:
            raise ValueError(f"bad event {e}")
    return out


def trading_dates(start, n: int, holidays: Sequence = ()) -> pd.DatetimeIndex:
    """The n weekday sessions from start (rolled forward to a session), skipping the given holidays."""
    hol = np.array(pd.to_datetime(list(holidays)).values.astype("datetime64[D]")) if len(holidays) else []
    d0 = np.busday_offset(np.datetime64(pd.Timestamp(start).date()), 0, roll="forward", holidays=hol)
    return pd.DatetimeIndex(np.busday_offset(d0, np.arange(n), roll="forward", holidays=hol))


def _resolve_events(events, H: int, dates) -> dict:
    out: dict = {}
    for e in as_events(events):
        if isinstance(e.when, (int, np.integer)):
            t = int(e.when) - 1
        else:
            if dates is None:
                raise ValueError("a dated event needs the simulation's dates")
            ts = pd.Timestamp(e.when)
            i = int(dates.searchsorted(ts))
            if i >= len(dates) or dates[i] != ts:
                raise ValueError(f"event date {ts.date()} is not a simulated session")
            t = i
        if not 0 <= t < H:
            raise ValueError(f"event session {e.when} outside 1..{H}")
        out.setdefault(t, []).append(e)
    return out


@dataclass
class Paths:
    """Simulated daily bars, arrays [paths, sessions]; s0 the last close before session 1."""
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    s0: float | np.ndarray = 1.0
    sigma: np.ndarray | None = None        # conditional sd of each session's log return
    dates: pd.DatetimeIndex | None = None
    h_end: np.ndarray | None = None        # seasoned GARCH variance for the session after the last
    meta: dict = field(default_factory=dict)

    @property
    def n_paths(self) -> int:
        return self.close.shape[0]

    @property
    def n_sessions(self) -> int:
        return self.close.shape[1]

    def prev_close(self) -> np.ndarray:
        s0 = np.broadcast_to(np.asarray(self.s0, float), (self.n_paths,))
        return np.concatenate([s0[:, None], self.close[:, :-1]], axis=1)

    def log_returns(self) -> np.ndarray:
        return np.log(self.close / self.prev_close())

    def gaps(self) -> np.ndarray:
        return np.log(self.open / self.prev_close())

    def as_dict(self) -> dict:
        return {"open": self.open, "high": self.high, "low": self.low, "close": self.close, "s0": self.s0}

    def check(self, rtol: float = 1e-12) -> dict:
        """OHLC consistency: all finite and positive, low <= min(open, close) <= max(open, close) <= high."""
        o, h, l, c = self.open, self.high, self.low, self.close
        fin = bool(np.all(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)))
        pos = bool(np.all((o > 0) & (h > 0) & (l > 0) & (c > 0)))
        bad_h = int(np.sum(h < np.maximum(o, c) * (1 - rtol)))
        bad_l = int(np.sum(l > np.minimum(o, c) * (1 + rtol)))
        return {"finite": fin, "positive": pos, "bad_high": bad_h, "bad_low": bad_l,
                "ok": fin and pos and bad_h == 0 and bad_l == 0}

    def to_panel(self, tickers: Sequence[str] | None = None, start="2000-01-03") -> pd.DataFrame:
        """Long format (date, ticker, open, high, low, close, volume) of all paths (each path one ticker)."""
        n, H = self.close.shape
        dates = self.dates if self.dates is not None else pd.bdate_range(start, periods=H)
        tick = list(tickers) if tickers is not None else [f"P{i:05d}" for i in range(n)]
        return pd.DataFrame({"date": np.tile(dates.values, n), "ticker": np.repeat(tick, H),
                             "open": self.open.ravel(), "high": self.high.ravel(), "low": self.low.ravel(),
                             "close": self.close.ravel(), "volume": np.nan})


# =====================================================================================================
# FHS pools and high/low shapes
# =====================================================================================================

_PG = np.exp(np.linspace(math.log(1e-4), math.log(1.0), 160))     # sigma grid of the empirical CGF tables
_PLG = np.log(_PG)
_PDLG = _PLG[1] - _PLG[0]


def _log_mean_exp_grid(x: np.ndarray, chunk: int = 20000) -> np.ndarray:
    """ln mean exp(s x) for each s on the sigma grid _PG (log-sum-exp, chunked over x)."""
    out = np.full(len(_PG), -np.inf)
    for i in range(0, len(x), chunk):
        y = _PG[:, None] * x[None, i:i + chunk]
        m = y.max(axis=1, keepdims=True)
        out = np.logaddexp(out, m[:, 0] + np.log(np.exp(y - m).sum(axis=1)))
    return out - math.log(len(x))


@dataclass
class FHSPool:
    """Standardized bar 4-vectors (g, u, dn, c) / sigma for filtered historical simulation. One or more own-name
    pools (concatenated in `own`, pool p = rows starts[p] .. starts[p] + sizes[p]) and a cross-name pool `xs`
    drawn with probability w_xs. Each pool is scaled so that E[(g + c)^2] = 1 (the GARCH variance target)."""
    own: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    xs: np.ndarray
    w_xs: float
    names: list
    kx: np.ndarray = None          # [P, G] ln E[exp(s (g + c))] under the mixture, on _PG
    kg: np.ndarray = None          # [P, G] ln E[exp(s g)]
    kappa: np.ndarray = None       # [P] E[e^2 1(e < 0)], e = g + c

    @classmethod
    def build(cls, own_list: Sequence[np.ndarray], xs: np.ndarray, w_xs: float = 0.3, names=None,
              normalize: bool = True) -> "FHSPool":
        def norm(z):
            z = np.asarray(z, float)
            z = z[np.all(np.isfinite(z), axis=1)]
            if normalize and len(z):
                z = z / math.sqrt(np.mean((z[:, 0] + z[:, 3]) ** 2))
            return z
        own_list = [norm(z) for z in own_list]
        xs = norm(xs)
        if any(len(z) == 0 for z in own_list) and w_xs < 1:
            raise ValueError("empty own pool: use w_xs = 1 for names without history")
        sizes = np.array([len(z) for z in own_list], int)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
        own = np.concatenate(own_list) if len(own_list) else np.zeros((0, 4))
        P = len(own_list)
        kx, kg, kap = np.empty((P, len(_PG))), np.empty((P, len(_PG))), np.empty(P)
        lx_x, lg_x = _log_mean_exp_grid(xs[:, 0] + xs[:, 3]), _log_mean_exp_grid(xs[:, 0])
        ex = xs[:, 0] + xs[:, 3]
        kap_x = float(np.mean(ex * ex * (ex < 0)))
        w = float(w_xs)
        for p, z in enumerate(own_list):
            if len(z) == 0:
                kx[p], kg[p], kap[p] = lx_x, lg_x, kap_x
                continue
            e = z[:, 0] + z[:, 3]
            lo_x, lo_g = _log_mean_exp_grid(e), _log_mean_exp_grid(z[:, 0])
            k_o = float(np.mean(e * e * (e < 0)))
            if w <= 0:
                kx[p], kg[p], kap[p] = lo_x, lo_g, k_o
            elif w >= 1:
                kx[p], kg[p], kap[p] = lx_x, lg_x, kap_x
            else:
                kx[p] = np.logaddexp(math.log1p(-w) + lo_x, math.log(w) + lx_x)
                kg[p] = np.logaddexp(math.log1p(-w) + lo_g, math.log(w) + lg_x)
                kap[p] = (1 - w) * k_o + w * kap_x
        return cls(own, starts, sizes, xs, w, list(names) if names is not None else list(range(P)), kx, kg, kap)

    def draw(self, rng: np.random.Generator, pidx: np.ndarray, n: int) -> np.ndarray:
        size = self.sizes[pidx]
        if np.any(size == 0) and self.w_xs < 1:
            raise ValueError("empty own pool")
        if self.w_xs >= 1:
            return self.xs[rng.integers(0, len(self.xs), n)]
        z = self.own[self.starts[pidx] + rng.integers(0, np.maximum(size, 1))]
        if self.w_xs > 0:
            use = rng.random(n) < self.w_xs
            k = int(use.sum())
            if k:
                z[use] = self.xs[rng.integers(0, len(self.xs), k)]
        return z

    def K(self, which: str, pidx: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Empirical CGF of the pooled g ('g') or g + c ('x') at s (per path pool), interpolated in log s
        (linear in s below the grid)."""
        tab = self.kx if which == "x" else self.kg
        s = np.asarray(s, float)
        j = (np.log(np.clip(s, _PG[0], _PG[-1])) - _PLG[0]) / _PDLG
        i0 = np.clip(np.floor(j).astype(int), 0, len(_PG) - 2)
        w = j - i0
        k = tab[pidx, i0] * (1 - w) + tab[pidx, i0 + 1] * w
        return np.where(s < _PG[0], tab[pidx, 0] * s / _PG[0], k)


@dataclass
class HLShapes:
    """Joint high/low shadows in sigma units, (ln H - max(ln O, ln C)) / sigma and (min(ln O, ln C) - ln L) / sigma,
    bucketed by the standardized body c / sigma (quantile buckets)."""
    edges: np.ndarray
    shapes: list

    @classmethod
    def from_arrays(cls, zc: np.ndarray, us: np.ndarray, ls: np.ndarray, n_buckets: int = 8) -> "HLShapes":
        ok = np.isfinite(zc) & np.isfinite(us) & np.isfinite(ls)
        zc, us, ls = zc[ok], np.maximum(us[ok], 0.0), np.maximum(ls[ok], 0.0)
        edges = np.quantile(zc, np.linspace(0, 1, n_buckets + 1)[1:-1])
        b = np.searchsorted(edges, zc)
        return cls(edges, [np.stack([us[b == k], ls[b == k]], axis=1) for k in range(n_buckets)])

    def draw(self, rng: np.random.Generator, zc: np.ndarray):
        b = np.searchsorted(self.edges, zc)
        us, ls = np.empty(len(zc)), np.empty(len(zc))
        for k, sh in enumerate(self.shapes):
            m = b == k
            cnt = int(m.sum())
            if cnt:
                pick = sh[rng.integers(0, len(sh), cnt)]
                us[m], ls[m] = pick[:, 0], pick[:, 1]
        return us, ls


# =====================================================================================================
# Simulation
# =====================================================================================================

def _event_draw(e: Event, sig: np.ndarray, ct: ClippedT, kou: Kou, rng: np.random.Generator, n: int):
    """Additive log-price term of an event, its centered standardized shock, and its extra intraday variance."""
    add = np.full(n, float(e.mean_shift))
    extra = np.zeros(n)
    vadd = np.zeros(n)
    if e.extra_var > 0:
        s = math.sqrt(e.extra_var)
        z3, w3 = ct.draw_mix(rng, n)
        z3 *= s
        add += z3 - ct.K_cond(s, w3)
        extra += z3
        vadd += e.extra_var * np.minimum(w3, ct.wcap)
    if e.jump_prob > 0:
        hit = rng.random(n) < e.jump_prob
        y = np.zeros(n)
        k = int(hit.sum())
        if k:
            y[hit] = kou.sizes(rng, k)
        js = e.jump_scale * sig
        add += js * y - np.log1p(e.jump_prob * (np.real(kou.mgf(js)) - 1.0))
        extra += js * (y - e.jump_prob * kou.m1)
        vadd += e.jump_prob * kou.m2 * js * js
    return add, extra / sig, vadd


def simulate_paths(params: PathParams, n_paths: int, n_sessions: int, *, s0=1.0, seed=None, events=(),
                   dates=None, mode: str = "param", pool: FHSPool | None = None, pool_index=0,
                   hl: str | None = None, hl_shapes: HLShapes | None = None, keep_sigma: bool = True,
                   dtype=np.float64) -> Paths:
    """Simulate n_paths x n_sessions daily bars (see the module docstring for the model).
    mode: 'param' (GJR-t + Kou gaps) or 'fhs' (resampled standardized bars of a fitted panel; needs `pool`,
    and `pool_index` selects each path's own-name pool). hl: 'bridge' (default for 'param'), 'bootstrap'
    (needs hl_shapes) or 'pool' (FHS only, the default there: the resampled bar's own high and low).
    events: Event list (see Event / as_events); dated events need `dates` (e.g. trading_dates(...)).
    Seeded by `seed`; vectorized over paths (one numpy pass per session)."""
    p = params
    p.validate()
    if mode not in ("param", "fhs"):
        raise ValueError("mode must be 'param' or 'fhs'")
    hl = hl or ("bridge" if mode == "param" else "pool")
    if hl == "pool" and mode != "fhs":
        raise ValueError("hl='pool' needs mode='fhs'")
    if hl == "bootstrap" and hl_shapes is None:
        raise ValueError("hl='bootstrap' needs hl_shapes")
    rng = np.random.default_rng(seed)
    n, H = int(n_paths), int(n_sessions)
    s2bar = np.broadcast_to(np.asarray(p.sigma_d, float) ** 2, (n,)).copy()
    h = s2bar.copy() if p.h0 is None else np.broadcast_to(np.asarray(p.h0, float), (n,)).copy()
    mu = np.broadcast_to(np.asarray(p.mu_d, float), (n,))
    sg = float(p.drift_gap_share)
    ages = None if p.age0 is None else np.broadcast_to(np.asarray(p.age0, float), (n,))
    ct, kou = p.ct(), p.kou()
    if mode == "fhs":
        if pool is None:
            raise ValueError("mode='fhs' needs a pool")
        pidx = np.broadcast_to(np.asarray(pool_index, int), (n,))
        kappa = pool.kappa[pidx]
    else:
        pidx = None
        kappa = p.kappa_value()
    omega = s2bar * (1.0 - p.alpha - p.beta - p.gamma * kappa)
    if np.any(omega <= 0):
        raise ValueError("non-positive GARCH intercept: persistence too high for this innovation law")
    sqd, sqc = math.sqrt(p.theta_d), math.sqrt(p.theta_c)
    if dates is not None:
        dates = pd.DatetimeIndex(dates)
        if len(dates) != H:
            raise ValueError("dates must have one entry per session")
    evs = _resolve_events(events, H, dates)
    O, Hh, Lw, C = (np.empty((n, H), dtype) for _ in range(4))
    SIG = np.empty((n, H), dtype) if keep_sigma else None
    lS = np.log(np.broadcast_to(np.asarray(s0, float), (n,))).astype(float)
    for t in range(H):
        m2 = 1.0 if ages is None else age_multiplier(ages + t, p.age_A, p.age_tau)
        s2 = np.minimum(h * m2, p.s2_cap)
        sig = np.sqrt(s2)
        if mode == "param":
            eg = sqd * ct.draw(rng, n) if sqd > 0 else np.zeros(n)
            if kou.lam > 0:
                eg += kou.draw(rng, n) - kou.lam * kou.m1
            ec, wc = ct.draw_mix(rng, n)
            ec *= sqc
            Kg = ct.K(sig * sqd) + kou.K(sig)
            gap = sg * mu - Kg + sig * eg
            dc = (1.0 - sg) * mu - ct.K_cond(sig * sqc, wc)     # exact given the day's mixing variance
            body = dc + sig * ec
            e = eg + ec
            v = s2 * p.theta_c * np.minimum(wc, ct.wcap)       # the day's intraday variance
            zu = zd = None
        else:
            z = pool.draw(rng, pidx, n)
            Kx, Kg = pool.K("x", pidx, sig), pool.K("g", pidx, sig)
            gap = sg * mu - Kg + sig * z[:, 0]
            dc = (1.0 - sg) * mu - (Kx - Kg)
            body = dc + sig * z[:, 3]
            e = z[:, 0] + z[:, 3]
            v = s2 * p.theta_c
            zu, zd = z[:, 1], z[:, 2]
        shift_in = np.zeros(n)
        for ev in evs.get(t, ()):
            add, extra, vadd = _event_draw(ev, sig, ct, kou, rng, n)
            if ev.at == "open":
                gap = gap + add
            else:
                body = body + add
                shift_in = shift_in + add
                v = v + vadd
            if ev.feedback:
                e = e + extra
        h = omega + (p.alpha + p.gamma * (e < 0)) * h * e * e + p.beta * h
        np.minimum(h, p.s2_cap, out=h)
        lO = lS + gap
        if hl == "pool":
            u = sig * zu + dc + shift_in
            d = sig * zd + dc + shift_in
        elif hl == "bootstrap":
            us, ls = hl_shapes.draw(rng, (body - dc - shift_in) / sig)
            u = np.maximum(body, 0.0) + sig * us
            d = np.minimum(body, 0.0) - sig * ls
        else:
            u = 0.5 * (body + np.sqrt(body * body + 2.0 * v * rng.standard_exponential(n)))
            d = 0.5 * (body - np.sqrt(body * body + 2.0 * v * rng.standard_exponential(n)))
        u = np.maximum(u, np.maximum(body, 0.0))
        d = np.minimum(d, np.minimum(body, 0.0))
        O[:, t] = np.exp(lO)
        C[:, t] = np.exp(lO + body)
        Hh[:, t] = np.exp(lO + u)
        Lw[:, t] = np.exp(lO + d)
        if keep_sigma:
            SIG[:, t] = sig
        lS = lO + body
    meta = {"mode": mode, "hl": hl, "kappa": kappa if np.ndim(kappa) == 0 else np.asarray(kappa),
            "seed": seed, "events": [e for t_ in sorted(evs) for e in evs[t_]]}
    return Paths(O, Hh, Lw, C, s0, SIG, dates, h, meta)


# =====================================================================================================
# Panel arrays, GJR filter (pmodel-compatible), likelihood
# =====================================================================================================

@dataclass
class PanelArrays:
    """A long panel pivoted to [T, N] (union calendar x names); log features as research/edge/data.bar_features:
    g = ln(O/C_prev), u = ln(H/O), dn = ln(L/O), c = ln(C/O), r = g + c (NaN where missing)."""
    dates: pd.DatetimeIndex
    names: list
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    g: np.ndarray
    u: np.ndarray
    dn: np.ndarray
    c: np.ndarray
    r: np.ndarray
    event: np.ndarray
    first: np.ndarray            # first row with a close, per name
    last: np.ndarray             # last row with a close, per name


def panel_arrays(panel: pd.DataFrame, event_col: str | None = None) -> PanelArrays:
    """Clean (positive prices, high >= max(open, close), low <= min(open, close), one row per date and ticker)
    and pivot a long panel with columns date, ticker, open, high, low, close [, event_col]."""
    cols = ["date", "ticker", "open", "high", "low", "close"] + ([event_col] if event_col else [])
    d = panel[cols].copy()
    d["date"] = pd.to_datetime(d["date"])
    px = d[["open", "high", "low", "close"]].to_numpy(float)
    d = d[np.all(np.isfinite(px) & (px > 0), axis=1)]
    d = d.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
    d["high"] = np.maximum(d["high"], np.maximum(d["open"], d["close"]))
    d["low"] = np.minimum(d["low"], np.minimum(d["open"], d["close"]))
    prev = d.groupby("ticker")["close"].shift()
    d["g"] = np.log(d["open"] / prev)
    d["u"] = np.log(d["high"] / d["open"])
    d["dn"] = np.log(d["low"] / d["open"])
    d["c"] = np.log(d["close"] / d["open"])
    d["r"] = d["g"] + d["c"]
    names = sorted(d["ticker"].unique())
    dates = pd.DatetimeIndex(sorted(d["date"].unique()))
    piv = {k: d.pivot(index="date", columns="ticker", values=k).reindex(index=dates, columns=names).to_numpy(float)
           for k in ("open", "high", "low", "close", "g", "u", "dn", "c", "r")}
    if event_col:
        ev = d.pivot(index="date", columns="ticker", values=event_col).reindex(index=dates, columns=names)
        event = ev.fillna(False).to_numpy().astype(bool)
    else:
        event = np.zeros(piv["r"].shape, bool)
    has = np.isfinite(piv["close"])
    first = np.argmax(has, axis=0)
    last = len(dates) - 1 - np.argmax(has[::-1], axis=0)
    return PanelArrays(dates, names, piv["open"], piv["high"], piv["low"], piv["close"], piv["g"], piv["u"],
                       piv["dn"], piv["c"], piv["r"], event, first, last)


def _gjr_filter_np(r, ev, a, g, b, w, tgt, kappa, t_end):
    T, N = r.shape
    s2 = np.full((t_end + 1, N), np.nan)
    cur = tgt.astype(float).copy()
    started = np.zeros(N, bool)
    for t in range(t_end):
        rt = r[t]
        valid = np.isfinite(rt)
        cur = np.where(valid & ~started, tgt, cur)
        started |= valid
        s2[t] = np.where(started, cur, np.nan)
        e = ev[t] & valid
        r2 = np.where(valid & ~e, np.where(valid, rt, 0.0) ** 2, cur)
        neg = np.where(valid & ~e, (np.where(valid, rt, 0.0) < 0).astype(float), kappa)
        cur = np.where(valid, w + (a + g * neg) * r2 + b * cur, cur)
    s2[t_end] = np.where(started, cur, np.nan)
    return s2


def _gjr_nll_np(r, ev, lm, a, g, b, w, tgt, kappa, t_end):
    s2 = _gjr_filter_np(r, ev, a, g, b, w, tgt, kappa, t_end)[:t_end]
    x = r[:t_end]
    m = lm[:t_end]
    return float(np.sum((np.log(s2) + x * x / s2)[m]))


try:  # numba kernels (same arithmetic as the numpy versions above)
    import numba as _nb

    @_nb.njit(cache=False)
    def _gjr_filter_nb(r, ev, a, g, b, w, tgt, kappa, t_end):
        T, N = r.shape
        s2 = np.full((t_end + 1, N), np.nan)
        for i in range(N):
            cur = tgt[i]
            started = False
            for t in range(t_end):
                x = r[t, i]
                if x == x and not started:
                    started = True
                    cur = tgt[i]
                if started:
                    s2[t, i] = cur
                if x == x:
                    if ev[t, i]:
                        r2 = cur
                        neg = kappa
                    else:
                        r2 = x * x
                        neg = 1.0 if x < 0 else 0.0
                    cur = w[i] + (a + g * neg) * r2 + b * cur
            if started:
                s2[t_end, i] = cur
        return s2

    @_nb.njit(cache=False)
    def _gjr_nll_nb(r, ev, lm, a, g, b, w, tgt, kappa, t_end):
        T, N = r.shape
        tot = 0.0
        for i in range(N):
            cur = tgt[i]
            for t in range(t_end):
                x = r[t, i]
                if x == x:
                    if lm[t, i]:
                        tot += math.log(cur) + x * x / cur
                    if ev[t, i]:
                        r2 = cur
                        neg = kappa
                    else:
                        r2 = x * x
                        neg = 1.0 if x < 0 else 0.0
                    cur = w[i] + (a + g * neg) * r2 + b * cur
        return tot

    _HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    _HAVE_NUMBA = False


def _intercept(a, g, b, tgt, kappa):
    return np.maximum(np.asarray(tgt, float) * (1.0 - a - g * kappa - b), 1e-12)


def gjr_filter(r: np.ndarray, alpha: float, gamma: float, beta: float, targets, *, event=None,
               kappa: float = 0.5, t_end: int | None = None, use_numba: bool = True) -> np.ndarray:
    """Conditional variance s2[t] of day t given days < t, [t_end + 1, N] (last row: the next session), for
    returns r [T, N] (NaN = missing: state unchanged). Variance targeting omega = tgt (1 - a - g kappa - b),
    each name starting at its target on its first valid day; event days update neutrally (r^2 -> s2,
    1[r < 0] -> kappa). With kappa = 0.5 this is research/edge/pmodel.filter_variance(kind='gjr')."""
    r = np.asarray(r, float)
    T, N = r.shape
    t_end = T if t_end is None else int(t_end)
    ev = np.zeros((T, N), bool) if event is None else np.asarray(event, bool)
    tgt = np.broadcast_to(np.asarray(targets, float), (N,)).astype(float)
    w = _intercept(alpha, gamma, beta, tgt, kappa)
    if use_numba and _HAVE_NUMBA:
        return _gjr_filter_nb(np.ascontiguousarray(r), np.ascontiguousarray(ev), float(alpha), float(gamma),
                              float(beta), w, tgt, float(kappa), t_end)
    return _gjr_filter_np(r, ev, alpha, gamma, beta, w, tgt, kappa, t_end)


def gjr_loglik(r, alpha, gamma, beta, targets, mask, *, event=None, kappa: float = 0.5, t_end=None,
               use_numba: bool = True) -> float:
    """Gaussian quasi log-likelihood -0.5 sum_mask [ln s2 + r^2 / s2] (constant dropped), as pmodel.fit."""
    r = np.asarray(r, float)
    T, N = r.shape
    t_end = T if t_end is None else int(t_end)
    ev = np.zeros((T, N), bool) if event is None else np.asarray(event, bool)
    tgt = np.broadcast_to(np.asarray(targets, float), (N,)).astype(float)
    w = _intercept(alpha, gamma, beta, tgt, kappa)
    lm = np.asarray(mask, bool)
    if use_numba and _HAVE_NUMBA:
        nll = _gjr_nll_nb(np.ascontiguousarray(r), np.ascontiguousarray(ev), np.ascontiguousarray(lm),
                          float(alpha), float(gamma), float(beta), w, tgt, float(kappa), t_end)
    else:
        nll = _gjr_nll_np(r, ev, lm, alpha, gamma, beta, w, tgt, kappa, t_end)
    return -0.5 * float(nll)


def _targets(r: np.ndarray, m: np.ndarray, min_days: int, shrink_days: float):
    """pmodel._targets: per-name mean r^2 on the fit mask, shrunk toward the cross-sectional median."""
    r2 = np.where(m, r * r, np.nan)
    n = np.sum(m, axis=0).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s2 = np.nanmean(r2, axis=0)
        xs = np.nanmedian(s2[n >= min_days]) if np.any(n >= min_days) else np.nanmedian(s2)
    s2 = np.where(np.isfinite(s2), s2, xs)
    return (n * s2 + shrink_days * xs) / (n + shrink_days), n


# =====================================================================================================
# IPO-age profile
# =====================================================================================================

def _age_matrix(dates: pd.DatetimeIndex, names: list, ipo_dates) -> np.ndarray:
    """Sessions since the IPO [T, N] on the union calendar (business days before the calendar starts);
    NaN for names without an IPO date and for rows before the IPO."""
    T = len(dates)
    age = np.full((T, len(names)), np.nan)
    if ipo_dates is None:
        return age
    ipo = pd.Series(ipo_dates) if not isinstance(ipo_dates, pd.Series) else ipo_dates
    for j, nm in enumerate(names):
        if nm not in ipo.index or pd.isna(ipo[nm]):
            continue
        d0 = pd.Timestamp(ipo[nm])
        i0 = int(dates.searchsorted(d0))
        if i0 < T and dates[i0] == d0:
            base = np.arange(T) - i0
        elif i0 == 0:
            off = int(np.busday_count(np.datetime64(d0.date()), np.datetime64(dates[0].date())))
            base = np.arange(T) + off
        else:
            base = np.arange(T) - i0           # IPO on a non-calendar day inside the panel
        age[:, j] = np.where(base >= 0, base, np.nan)
    return age


def fit_age_profile(r: np.ndarray, age: np.ndarray, mask: np.ndarray, *, h: np.ndarray | None = None,
                    A_max: float = 20.0, tau_bounds=(2.0, 250.0)) -> dict:
    """Gaussian QML of the IPO-age variance multiplier m(a)^2 = 1 + A exp(-a/tau).
    h=None (first stage): r_ti^2 ~ s_i^2 m(a_ti)^2 with each name's level s_i^2 profiled out (ignores volatility
    clustering: consistent, not efficient). h given (second stage, h = the seasoned GARCH variance filtered from
    the de-aged returns): r_ti^2 ~ h_ti m(a_ti)^2. Names without an age (NaN) carry m = 1.
    Returns A, tau, s.e. (Hessian; for the second stage also sandwich s.e. robust to fat tails, and clustered by
    name, which also covers persistent name-level volatility regimes: use the clustered ones), and the
    likelihood-ratio statistic against A = 0 (Gaussian; only indicative under fat tails). Bounds keep tau within
    a year of sessions so the seasoned level (m = 1) is reached inside typical samples. Weakly identified with
    few IPOs and persistent fat-tailed volatility; confounded with calendar-time regimes when IPOs cluster."""
    m = np.asarray(mask, bool) & np.isfinite(r)
    if h is not None:
        m &= np.isfinite(h) & (np.asarray(h) > 0)
    R2 = np.where(m, r * r, 0.0)
    agem = np.where(m & np.isfinite(age), age, np.inf)
    n_i = m.sum(axis=0).astype(float)
    use = n_i > 0
    n_i_u = n_i[use]
    X = np.where(m, R2 / np.where(m, h, 1.0), 0.0) if h is not None else None

    def nll(par):
        A, lt = par
        m2 = 1.0 + A * np.exp(-agem / math.exp(lt))
        if X is not None:
            return float(np.sum(np.where(m, np.log(m2) + X / m2, 0.0)))
        s2 = np.sum(np.where(m, R2 / m2, 0.0), axis=0)[use] / n_i_u
        return float(np.sum(n_i_u * np.log(np.maximum(s2, 1e-300))) + np.sum(np.where(m, np.log(m2), 0.0)))

    lo, hi = math.log(tau_bounds[0]), math.log(tau_bounds[1])
    best = None
    for A0 in (0.5, 2.0, 6.0):
        for t0 in (10.0, 40.0, 150.0, 600.0):
            res = optimize.minimize(nll, x0=[A0, math.log(t0)], method="L-BFGS-B",
                                    bounds=[(0.0, A_max), (lo, hi)])
            if best is None or res.fun < best.fun:
                best = res
    A, lt = float(best.x[0]), float(best.x[1])
    tau = math.exp(lt)
    out = {"A": A, "tau": tau, "se_A": float("nan"), "se_tau": float("nan"), "se_A_robust": float("nan"),
           "se_tau_robust": float("nan"), "se_A_cluster": float("nan"), "se_tau_cluster": float("nan"),
           "lr_stat": float(nll([0.0, lt]) - best.fun), "n_obs": int(m.sum()),
           "n_with_age": int(np.sum(m & np.isfinite(age))), "stage": 1 if h is None else 2}
    try:
        hA, ht = max(1e-4, 1e-3 * A), 1e-3
        f = lambda a_, l_: nll([a_, l_])
        H11 = (f(A + hA, lt) - 2 * f(A, lt) + f(A - hA, lt)) / hA ** 2
        H22 = (f(A, lt + ht) - 2 * f(A, lt) + f(A, lt - ht)) / ht ** 2
        H12 = (f(A + hA, lt + ht) - f(A + hA, lt - ht) - f(A - hA, lt + ht) + f(A - hA, lt - ht)) / (4 * hA * ht)
        cov = 2.0 * np.linalg.inv(np.array([[H11, H12], [H12, H22]]))       # nll = -2 x log-likelihood
        if np.all(np.diag(cov) > 0):
            out["se_A"], out["se_tau"] = float(math.sqrt(cov[0, 0])), float(tau * math.sqrt(cov[1, 1]))
    except Exception:  # noqa: BLE001
        pass
    if X is not None and A > 0:
        a_ = agem[m]
        x_ = X[m]
        e = np.where(np.isfinite(a_), np.exp(-a_ / tau), 0.0)
        m2 = 1.0 + A * e
        g = np.stack([e, A * e * np.where(np.isfinite(a_), a_, 0.0) / tau ** 2], axis=1)     # d m^2 / d(A, tau)
        sc = (-(0.5 / m2) * (1.0 - x_ / m2))[:, None] * g
        Hx = -(g / (2.0 * m2[:, None] ** 2)).T @ g
        Bx = sc.T @ sc
        S = np.zeros((m.shape[1], 2))
        np.add.at(S, np.nonzero(m)[1], sc)                 # scores summed by name: cluster-robust
        try:
            Hi = np.linalg.inv(Hx)
            V = Hi @ Bx @ Hi
            out["se_A_robust"], out["se_tau_robust"] = float(math.sqrt(V[0, 0])), float(math.sqrt(V[1, 1]))
            Vc = Hi @ (S.T @ S) @ Hi
            out["se_A_cluster"], out["se_tau_cluster"] = float(math.sqrt(Vc[0, 0])), float(math.sqrt(Vc[1, 1]))
        except np.linalg.LinAlgError:
            pass
    return out


# =====================================================================================================
# Innovation fits
# =====================================================================================================

def _fit_t(z: np.ndarray) -> dict:
    """MLE of scale and dof of a (demeaned) unit-variance Student-t sample: returns theta = scale^2, nu."""
    z = z - z.mean()

    def nll(par):
        s, nu = math.exp(par[0]), 2.05 + math.exp(par[1])
        y = z / s
        return -float(np.sum(special.gammaln(0.5 * (nu + 1)) - special.gammaln(0.5 * nu)
                             - 0.5 * math.log(math.pi * (nu - 2)) - math.log(s)
                             - 0.5 * (nu + 1) * np.log1p(y * y / (nu - 2))))
    res = optimize.minimize(nll, x0=[math.log(z.std()), math.log(3.0)], method="L-BFGS-B",
                            bounds=[(math.log(z.std()) - 3, math.log(z.std()) + 3), (math.log(0.05), math.log(300.0))])
    s, nu = math.exp(res.x[0]), 2.05 + math.exp(res.x[1])
    return {"theta": s * s, "nu": nu, "n": len(z), "nll": float(res.fun)}


def _fit_gap(zg: np.ndarray, nu: float, jump_cap: float, jumps: bool = True) -> dict:
    """MLE of the standardized gap law sqrt(theta_d) t_nu + (Kou compound Poisson, centered), nu fixed, with the
    density from an FFT of the characteristic function."""
    zg = zg - zg.mean()
    mad = 1.4826 * float(np.median(np.abs(zg - np.median(zg))))
    if not jumps:
        return {"theta_d": float(zg.var()), "lam": 0.0, "p_up": 0.5, "eta_up": 3.0, "eta_dn": 3.0, "n": len(zg)}
    X = max(60.0, 1.2 * float(np.max(np.abs(zg))))
    N = 2 ** 15 if X <= 80 else 2 ** 16

    def unpack(par):
        return (math.exp(par[0]), math.exp(par[1]), special.expit(par[2]), math.exp(par[3]), math.exp(par[4]))

    def nll(par):
        th, lam, p, eu, ed = unpack(par)
        kou = Kou(lam, p, eu, ed, jump_cap)
        x, f = _fft_density(lambda u: _t_cf(u * math.sqrt(th), nu) * kou.cf(u), X, N)
        return -float(np.sum(np.log(np.maximum(np.interp(zg, x, f), 1e-300))))
    th0 = max(mad * mad, 1e-3)
    bounds = [(math.log(0.002), math.log(1.5)), (math.log(1e-4), math.log(0.3)), (-4.0, 4.0),
              (math.log(0.5), math.log(20.0)), (math.log(0.5), math.log(20.0))]
    best = None
    for st in ((th0, 0.02, 0.0, 3.0, 3.0), (0.7 * th0, 0.06, 0.0, 2.0, 2.0), (th0, 0.01, 0.0, 6.0, 6.0)):
        x0 = [math.log(st[0]), math.log(st[1]), st[2], math.log(st[3]), math.log(st[4])]
        x0 = [min(max(v, b[0]), b[1]) for v, b in zip(x0, bounds)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = optimize.minimize(nll, x0=x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        if best is None or res.fun < best.fun:
            best = res
    th, lam, p, eu, ed = unpack(best.x)
    x, f = _fft_density(lambda u: _t_cf(u * math.sqrt(th), nu), X, N)
    nll0 = -float(np.sum(np.log(np.maximum(np.interp(zg, x, f), 1e-300))))
    return {"theta_d": th, "lam": lam, "p_up": p, "eta_up": eu, "eta_dn": ed, "n": len(zg), "nll": float(best.fun),
            "lr_vs_no_jumps": float(nll0 - best.fun)}


# =====================================================================================================
# Panel fit
# =====================================================================================================

@dataclass
class PanelFit:
    """Fitted panel: pooled GJR dynamics, per-name variance targets (seasoned units), IPO-age profile,
    innovation law, and FHS pools. Use params(name) for a PathParams and pool(names) for an FHSPool."""
    names: list
    alpha: float
    gamma: float
    beta: float
    kappa_filter: float
    nu: float
    theta_d: float
    lam: float
    p_up: float
    eta_up: float
    eta_dn: float
    jump_cap: float
    t_cap: float
    age_A: float
    age_tau: float
    targets: pd.Series
    h_last: pd.Series
    age_next: pd.Series
    n_days: pd.Series
    loglik: float
    n_obs: int
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    dates: pd.DatetimeIndex
    first: np.ndarray
    last: np.ndarray
    age_first: np.ndarray
    own_pools: dict
    xs_pool: np.ndarray
    hl_shapes: HLShapes | None
    info: dict = field(default_factory=dict)

    def params(self, name=None, mu_d: float = 0.0, **overrides) -> PathParams:
        """PathParams for a fitted name (its target, next-session GARCH state and age), or the cross-sectional
        median target for name=None; overrides replace any field (e.g. sigma_d for a new name)."""
        if name is None:
            kw = dict(sigma_d=float(np.sqrt(np.median(self.targets))), h0=None, age0=None)
        else:
            a = self.age_next.get(name, np.nan)
            kw = dict(sigma_d=float(np.sqrt(self.targets[name])), h0=float(self.h_last[name]),
                      age0=None if not np.isfinite(a) else float(a))
        base = PathParams(alpha=self.alpha, gamma=self.gamma, beta=self.beta, nu=self.nu, theta_d=self.theta_d,
                          lam=self.lam, p_up=self.p_up, eta_up=self.eta_up, eta_dn=self.eta_dn,
                          jump_cap=self.jump_cap, t_cap=self.t_cap, mu_d=mu_d, age_A=self.age_A,
                          age_tau=self.age_tau, **kw)
        return replace(base, **overrides)

    def pool(self, names=None, own_weight: float = 0.7) -> FHSPool:
        """FHS pool with one own-name pool per requested name (names=None: every fitted name); a name without
        history (or not fitted) draws only from the cross-name pool."""
        names = self.names if names is None else ([names] if isinstance(names, str) else list(names))
        own = [self.own_pools.get(nm, np.zeros((0, 4))) for nm in names]
        if any(len(z) == 0 for z in own):
            own = [z if len(z) else self.xs_pool for z in own]
        return FHSPool.build(own, self.xs_pool, 1.0 - own_weight, names)

    def summary(self) -> dict:
        return {"alpha": self.alpha, "gamma": self.gamma, "beta": self.beta, "nu": self.nu,
                "theta_d": self.theta_d, "theta_c": self.params().theta_c, "lam": self.lam, "p_up": self.p_up,
                "eta_up": self.eta_up, "eta_dn": self.eta_dn, "kappa": self.params().kappa_value(),
                "moment4": self.params().moment4_condition(400_000), "age_A": self.age_A, "age_tau": self.age_tau, "median_ann_vol": float(
                    np.sqrt(np.median(self.targets) * TRADING_DAYS)), "n_names": len(self.names),
                "n_obs": self.n_obs, "loglik": self.loglik, **{k: v for k, v in self.info.items()
                                                                if isinstance(v, (int, float, str))}}


def fit_panel(panel: pd.DataFrame, *, ipo_dates=None, ipo_col: str | None = None, fit_start=None, fit_end=None,
              age_decay: bool = False, jumps: bool = True, event_col: str | None = None,
              min_days: int = MIN_DAYS, shrink_days: float = SHRINK_DAYS, x0=(0.05, 0.08, 0.85),
              jump_cap: float = 20.0, t_cap: float = 15.0, hl_buckets: int = 8, max_fit_obs: int = 200000,
              max_xs_pool: int = 200000, age_iter: int = 2, seed: int = 0) -> PanelFit:
    """Fit the path model to a long panel (date, ticker, open, high, low, close[, volume, event_col, ipo_col]).
    1. Clean and pivot (panel_arrays); event rows (event_col True) are neutral in the filter and excluded from
       the likelihood, the innovation fits and the pools.
    2. Optional IPO-age profile (age_decay; IPO dates from ipo_dates {ticker: date} or ipo_col): profile QML with
       per-name levels, then age_iter rounds of (GJR fit on the de-aged returns r / m(a), age QML given the
       filtered GARCH variance); everything after uses the de-aged returns.
    3. Pooled GJR Gaussian QML with per-name targets shrunk to the cross-sectional median (pmodel conventions,
       kappa = 1/2 in the filter), Nelder-Mead from x0, on [fit_start, fit_end].
    4. Standardized bars z = (g, u, dn, c) / sigma_t: Student-t dof and intraday share from the bodies, the
       gap's diffusion share and Kou jumps by FFT maximum likelihood (dof fixed), rescaled to unit variance.
    5. FHS pools (own name, cross-section) and high/low shapes for the bootstrap high/low mode."""
    rng = np.random.default_rng(seed)
    A = panel_arrays(panel, event_col)
    T, N = A.r.shape
    fs = A.dates[0] if fit_start is None else pd.Timestamp(fit_start)
    fe = A.dates[-1] if fit_end is None else pd.Timestamp(fit_end)
    tmask = (A.dates >= fs) & (A.dates <= fe)
    t_end = int(A.dates.searchsorted(fe, side="right"))
    valid = np.isfinite(A.r)
    m = tmask[:, None] & valid & ~A.event
    # IPO ages
    if ipo_col is not None and ipo_dates is None:
        ipo_dates = panel.groupby("ticker")[ipo_col].first()
    age = _age_matrix(A.dates, A.names, ipo_dates)
    info: dict = {}
    age_A, age_tau = 0.0, 60.0
    if age_decay:
        if not np.any(np.isfinite(age) & m):
            raise ValueError("age_decay needs IPO dates for some names")
        ap = fit_age_profile(A.r, age, m)
        age_A, age_tau = ap["A"], ap["tau"]
    kf = 0.5
    theta0 = np.array(x0, float)
    n_rounds = 1 + (int(age_iter) if age_decay else 0)
    for it in range(n_rounds):
        m2 = age_multiplier(age, age_A, age_tau) if age_decay else np.ones((T, N))
        rd = A.r / np.sqrt(m2)
        # pooled GJR QML with per-name targets (pmodel conventions)
        tgt, n = _targets(rd, m, min_days, shrink_days)
        use = n >= min_days
        if not np.any(use):
            raise ValueError(f"no name has {min_days} valid fit-window days")
        lm = m & use[None, :]

        def nll(theta):
            a, g, b = theta
            if min(a, g, b) < 0 or a + g * kf + b >= 0.999:
                return 1e12
            return -2.0 * gjr_loglik(rd, a, g, b, tgt, lm, event=A.event, kappa=kf, t_end=t_end)
        res = optimize.minimize(nll, x0=theta0, method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-4, "maxiter": 4000, "maxfev": 4000})
        a, g, b = (float(v) for v in res.x)
        s2 = gjr_filter(rd, a, g, b, tgt, event=A.event, kappa=kf)              # [T + 1, N], seasoned
        if it < n_rounds - 1:            # second-stage age profile given the GARCH variance, then refit
            ap = fit_age_profile(A.r, age, m, h=s2[:T])
            age_A, age_tau = ap["A"], ap["tau"]
            theta0 = np.array([a, g, b])
    if age_decay:
        info.update({f"age_{k}": v for k, v in ap.items()})
    sig = np.sqrt(s2[:T] * m2)
    # standardized bars on fit-window non-event days
    zok = m & np.isfinite(sig) & np.isfinite(A.g) & np.isfinite(A.u) & np.isfinite(A.dn)
    Z = np.stack([A.g, A.u, A.dn, A.c], axis=-1) / sig[..., None]
    zc_all, zg_all = Z[..., 3][zok], Z[..., 0][zok]
    if len(zc_all) > max_fit_obs:
        pick = rng.choice(len(zc_all), max_fit_obs, replace=False)
        zc_fit, zg_fit = zc_all[pick], zg_all[pick]
    else:
        zc_fit, zg_fit = zc_all, zg_all
    bt = _fit_t(zc_fit)
    gp = _fit_gap(zg_fit, bt["nu"], jump_cap, jumps)
    kou = Kou(gp["lam"], gp["p_up"], gp["eta_up"], gp["eta_dn"], jump_cap)
    tot = gp["theta_d"] + (gp["lam"] * kou.m2 if gp["lam"] > 0 else 0.0) + bt["theta"]
    theta_d = gp["theta_d"] / tot
    eta_up, eta_dn = gp["eta_up"] / math.sqrt(tot), gp["eta_dn"] / math.sqrt(tot)
    info.update({"body_theta_raw": bt["theta"], "gap_theta_raw": gp["theta_d"], "unit_var_scale": tot,
                 "gap_lr_vs_no_jumps": gp.get("lr_vs_no_jumps", 0.0), "qml_converged": bool(res.success),
                 "n_fit_bars": int(zok.sum())})
    # pools and high/low shapes
    own = {nm: Z[:, j][zok[:, j]] for j, nm in enumerate(A.names)}
    xs = Z[zok]
    if len(xs) > max_xs_pool:
        xs = xs[rng.choice(len(xs), max_xs_pool, replace=False)]
    zc = Z[..., 3][zok]
    us = (A.u[zok] - np.maximum(A.c[zok], 0.0)) / sig[zok]
    ls = (np.minimum(A.c[zok], 0.0) - A.dn[zok]) / sig[zok]
    hls = HLShapes.from_arrays(zc, us, ls, hl_buckets) if len(zc) > 20 * hl_buckets else None
    # next-session state and age per name
    last = A.last
    h_last = s2[T]
    age_next = np.array([age[last[j], j] + 1 if np.isfinite(age[last[j], j]) else np.nan for j in range(N)])
    # age at the calendar's first row (negative for later IPOs; ages are linear in the row index)
    age_first = np.array([age[last[j], j] - last[j] if np.isfinite(age[last[j], j]) else np.nan for j in range(N)])
    if not age_decay:
        age_next = np.full(N, np.nan)
        age_first = np.full(N, np.nan)
    return PanelFit(names=list(A.names), alpha=a, gamma=g, beta=b, kappa_filter=kf, nu=bt["nu"], theta_d=theta_d,
                    lam=gp["lam"], p_up=gp["p_up"], eta_up=eta_up, eta_dn=eta_dn, jump_cap=jump_cap, t_cap=t_cap,
                    age_A=age_A, age_tau=age_tau, targets=pd.Series(tgt, A.names), h_last=pd.Series(h_last, A.names),
                    age_next=pd.Series(age_next, A.names), n_days=pd.Series(n, A.names),
                    loglik=-0.5 * float(res.fun), n_obs=int(lm.sum()), fit_start=fs, fit_end=fe, dates=A.dates,
                    first=A.first, last=A.last, age_first=age_first,
                    own_pools=own, xs_pool=xs, hl_shapes=hls, info=info)


def simulate_panel(fit: PanelFit, *, mode: str = "param", seed=None, mu_d: float = 0.0, names=None,
                   hl: str | None = None, own_weight: float = 0.7, s0: float = 100.0) -> pd.DataFrame:
    """A synthetic panel shaped like the fitted one: each name simulated on the union calendar from its target
    (start at the target, as the filter), with its age path, kept between its first and last observed dates.
    Returns the long format (date, ticker, open, high, low, close, volume)."""
    names = fit.names if names is None else list(names)
    idx = [fit.names.index(nm) for nm in names]
    T = len(fit.dates)
    tg = fit.targets[names].to_numpy(float)
    af = np.asarray(fit.age_first, float)[idx]
    age0 = af if (fit.age_A > 0 and np.any(np.isfinite(af))) else None      # NaN: seasoned (m = 1)
    p = fit.params(None, mu_d=mu_d, sigma_d=np.sqrt(tg), h0=tg.copy(), age0=age0)
    pool = fit.pool(names, own_weight) if mode == "fhs" else None
    hl_shapes = fit.hl_shapes
    pth = simulate_paths(p, len(names), T, s0=s0, seed=seed, mode=mode, pool=pool,
                         pool_index=np.arange(len(names)), hl=hl, hl_shapes=hl_shapes, keep_sigma=False)
    frames = []
    for k, j in enumerate(idx):
        sl = slice(int(fit.first[j]), int(fit.last[j]) + 1)
        frames.append(pd.DataFrame({"date": fit.dates[sl], "ticker": names[k], "open": pth.open[k, sl],
                                    "high": pth.high[k, sl], "low": pth.low[k, sl], "close": pth.close[k, sl],
                                    "volume": np.nan}))
    return pd.concat(frames, ignore_index=True)


# =====================================================================================================
# Statistics of bars (panel or simulated)
# =====================================================================================================

def bar_stats(g, c, u=None, dn=None, *, sd=None, days: float = TRADING_DAYS) -> dict:
    """Pooled statistics of bars, arrays [T, N] (time x series, NaN allowed): annualized vol (pooled and median
    across series), excess kurtosis and tail ratio (q99 - q01)/(q75 - q25) of returns standardized by each
    series' RMS (or sd), overnight variance share, gap frequencies beyond k sd and absolute 5% / 10% moves,
    mean range ln(H/L) in sd."""
    g, c = np.asarray(g, float), np.asarray(c, float)
    r = g + c
    ok = np.isfinite(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rms = np.sqrt(np.nanmean(np.where(ok, r * r, np.nan), axis=0)) if sd is None else \
            np.broadcast_to(np.asarray(sd, float), (r.shape[1],))
        z = (r / rms)[ok]
        zg = (g / rms)[ok]
        out = {"n": int(ok.sum()),
               "ann_vol_pooled": float(math.sqrt(days * np.mean(r[ok] ** 2))),
               "ann_vol_median": float(np.nanmedian(rms) * math.sqrt(days)),
               "excess_kurtosis": float(np.mean(z ** 4) / np.mean(z ** 2) ** 2 - 3.0),
               "tail_ratio": float((np.quantile(z, 0.99) - np.quantile(z, 0.01))
                                   / (np.quantile(z, 0.75) - np.quantile(z, 0.25))),
               "overnight_var_share": float(np.sum(g[ok] ** 2) / np.sum(r[ok] ** 2)),
               "p_gap_gt_2sd": float(np.mean(np.abs(zg) > 2)), "p_gap_gt_3sd": float(np.mean(np.abs(zg) > 3)),
               "p_gap_gt_5sd": float(np.mean(np.abs(zg) > 5)),
               "p_abs_gap_ge_5pct": float(np.mean(np.abs(np.expm1(g[ok])) >= 0.05)),
               "p_abs_ret_ge_10pct": float(np.mean(np.abs(np.expm1(r[ok])) >= 0.10)),
               "skew": float(np.mean((z - z.mean()) ** 3) / np.std(z) ** 3)}
        if u is not None and dn is not None:
            rng_ = ((np.asarray(u, float) - np.asarray(dn, float)) / rms)[ok]
            out["range_sd"] = float(np.nanmean(rng_))
    return out


def panel_stats(panel: pd.DataFrame, event_col: str | None = None, **kw) -> dict:
    """bar_stats of a long panel (event rows excluded)."""
    A = panel_arrays(panel, event_col)
    keep = ~A.event
    f = lambda x: np.where(keep, x, np.nan)
    return bar_stats(f(A.g), f(A.c), f(A.u), f(A.dn), **kw)


def path_stats(paths: Paths, sd=None, **kw) -> dict:
    """bar_stats of simulated paths (each path one series; sd: per-path or scalar standardization, default
    each path's RMS)."""
    prev = paths.prev_close()
    g = np.log(paths.open / prev).T
    c = np.log(paths.close / paths.open).T
    u = np.log(paths.high / paths.open).T
    dn = np.log(paths.low / paths.open).T
    return bar_stats(g, c, u, dn, sd=sd, **kw)
