"""The forecast model `fy-fc-1.0` and its comparator `fy-cmp-1.0` of the daily leveraged-fund runs.

Binding specification: research/fy/docs/LIVE_LETF.md (letf-live-1.0), sections 6-8 and the interface of 18.3.
Part A of the build. Pure: reads only the parameter files (load_params); no network, no clock, no data files.

Model (section 6): the underlying's daily log total return R_t = m_t + sigma_t z_t with m_t = log(1 + rf_t d_t) -
K(sigma_t) (K the log-MGF of the shock law, so E[1 + r_t] = 1 + rf_t d_t exactly); the variance follows a GJR with an
integrated slow component (q, h); shocks are (gap, session) pairs drawn from DEV pools (filtered historical
simulation); single stocks get a scheduled earnings jump with scale k (sqrt q)^alphaE; the take-profit is touched
inside a session by a Brownian bridge between the open and the close with variance sigma^2 v_c kappa(u).
Comparator (section 7): a lognormal at the trailing 63-session volatility, flat over the hold, with the group's gap
share phi_g and a plain bridge. Both engines share the fund mapping (6.7 = letf_engine.fund_path), the order of a
session (6.8 = letf_engine._find_exit), the exit grid and the outputs (6.10).
"""
from __future__ import annotations

import bisect
import hashlib
import io
import json
import math
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

SPEC_VERSION = "letf-live-1.0"
MODEL_VERSION = "fy-fc-1.0"
CMP_VERSION = "fy-cmp-1.0"
MODEL_GROUPS = ("broad", "sector", "single")
DATASET_GROUP_TO_MODEL = {"a_broad": "broad", "a_broad_other": "broad", "b_sector": "sector", "c_single": "single"}

RESULTS = Path(__file__).resolve().parents[1] / "results"
PARAMS_JSON = RESULTS / "fy_forecast_params_v1.json"
PARAMS_NPZ = RESULTS / "fy_forecast_pools_v1.npz"
PARAMS_SHA = RESULTS / "fy_forecast_params_v1.sha256"

# ----------------------------------------------------------------------------------------------- fixed constants
HALF_RATIO = 3.5 / 6.5          # session share of a half day (6.4, 7)
ANN = 252                       # annualization
DELTA = 1.0 / ANN
ZERO = 1e-12                    # a daily growth factor at or below this is a wipe-out (letf_engine._ZERO)
K_GRID_N = 4000                 # K tabulation points (6.2)
K_S_MIN, K_S_MAX = 1e-4, 1.0
K_LOG_S = np.log(np.geomspace(K_S_MIN, K_S_MAX, K_GRID_N))
K_S = np.exp(K_LOG_S)
N_LIVE, N_DEGRADE, N_DEV = 20000, 10000, 4000
SEED_BASE = 20261218
ENGINE_ID = {"m": 1, "c": 2}
KIND_ID = {"am": 1, "pm": 2, "dev": 3}
COST_SIDE_BPS = 10.0
PROB_FLOOR = 1e-4
INFORMATIVE_MAX = 0.98
FILTER_WINDOW, CMP_WINDOW, MIN_HIST, SHORT_HIST, ENOUGH_DEV = 1260, 63, 60, 500, 1000
TP_LEVELS = (None, 0.05, 0.10, 0.20, 0.30, 0.50)
STOP_LEVELS = (None, 0.15, 0.25)
HOLDS = (5, 10, 30)
HEADLINE = "tp20_s15_h30"
THRU = "tp20_s15_h30_thru"
SCORED = ("tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30")
MAX_K = 30                      # holding sessions simulated
LEVERAGES = (-3, -2, 2, 3)
NOT_SINGLE = "not_single"

# ----------------------------------------------------------------------------------------------------- schemas
U_COLUMNS = ("underlying_key", "model_group", "asof", "n_hist", "h", "q", "ss62", "sigma_c_d", "partial",
             "react_today", "react_k", "earn_status", "rf", "n_paths", "flags")
F_COLUMNS = ("ticker", "underlying_key", "L", "c", "cost_side_bps")
C_COLUMNS = ("k", "session", "d", "half_day")
E_COLUMNS = ("exit_id", "tp", "stop", "max_hold", "earn_cut", "headline", "in_S")
OUT_NAMES = ("p_tp", "p_stop", "p_time", "e_hold", "e_ret", "e_xlr", "r_q05", "r_q25", "r_q50", "r_q75", "r_q95",
             "p_ruin", "p_tp_gap", "p_ambig", "p_slip10", "e_overshoot", "tau_tp", "tau_stop", "sigma")
CARRY_COLUMNS = ("be_mu_m", "be_mu_c", "drag_vol_hold", "drag_carry_hold", "drag_hold", "hurdle_u_hold",
                 "tp_u_move", "stop_u_move")
ID_COLUMNS = ("ticker", "underlying_key", "L", "exit_id", "tp", "stop", "max_hold", "earn_cut", "headline", "in_S",
              "hold_eff", "n_paths")
M_COLUMNS = tuple(f"{c}_m" for c in OUT_NAMES)
CMP_COLUMNS = tuple(f"{c}_c" for c in OUT_NAMES)
FC_COLUMNS = ID_COLUMNS + M_COLUMNS + CMP_COLUMNS + CARRY_COLUMNS + ("model_flags",)
FORECAST_COLUMNS = M_COLUMNS + CMP_COLUMNS + CARRY_COLUMNS
INT_COLUMNS = ("L", "max_hold", "headline", "in_S", "hold_eff", "n_paths")
STR_COLUMNS = ("ticker", "underlying_key", "exit_id", "earn_cut", "model_flags")
FLAG_ORDER = ("earn_block", "earn_unknown", "params_peers", "short_history", "n_10k", "no_forecast")
QS = (0.05, 0.25, 0.50, 0.75, 0.95)
REQUIRED_KEYS = ("meta", "groups", "earnings", "underlyings", "costs", "comparator", "exits", "simulation", "state",
                 "scoring", "timing", "calibration")


class ParamsError(Exception):
    """The parameter files are missing, malformed or do not match their recorded hashes."""


# ------------------------------------------------------------------------------------------------ canonical form

def canonical_bytes(doc: dict) -> bytes:
    """The canonical form of 6.12 (sorted keys, compact separators, ASCII, no NaN), UTF-8."""
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pools_digest(pools: Mapping[str, np.ndarray]) -> str:
    """A content hash of the pools (sorted ids; shape, dtype and bytes), independent of the npz container."""
    h = hashlib.sha256()
    for k in sorted(pools):
        a = np.ascontiguousarray(np.asarray(pools[k], dtype=np.float64))
        h.update(k.encode("utf-8"))
        h.update(repr(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def npz_bytes(pools: Mapping[str, np.ndarray]) -> bytes:
    bio = io.BytesIO()
    np.savez(bio, **{k: np.asarray(pools[k], dtype=np.float64) for k in sorted(pools)})
    return bio.getvalue()


# ---------------------------------------------------------------------------------------------------- Params

@dataclass(frozen=True)
class Params:
    doc: dict
    pools: Mapping[str, np.ndarray]
    sha256: str
    model_version: str
    param_hash: str
    cmp_version: str
    synthetic: bool

    def underlying_info(self, key: str, model_group: str) -> dict:
        """{"model_group", "enough_history", "params_src", "w_own"}; a key absent from the fit (or fitted in another
        group) gets the peer defaults of model_group (6.6)."""
        if model_group not in MODEL_GROUPS:
            raise ValueError(f"model_group must be one of {MODEL_GROUPS}, not {model_group!r}")
        u = self.doc.get("underlyings", {}).get(str(key))
        if u is None or u.get("model_group") != model_group or not u.get("enough_history"):
            return {"model_group": model_group, "enough_history": False, "params_src": "dev_peers+trailing_vol",
                    "w_own": 0.0}
        w = float(u.get("w_own", 0.0)) if u.get("own_pool") else 0.0
        return {"model_group": model_group, "enough_history": True, "params_src": "dev_own", "w_own": w}

    def own_pool_id(self, key: str, model_group: str) -> str | None:
        info = self.underlying_info(key, model_group)
        if info["w_own"] <= 0:
            return None
        return self.doc["underlyings"][str(key)].get("own_pool")

    def scored_set(self) -> list[str]:
        S = list(self.doc["exits"]["S"])
        order = {e: i for i, e in enumerate(exit_grid()["exit_id"])}
        return sorted(S, key=lambda e: order.get(e, 10 ** 6))

    def scoring(self) -> dict:
        return dict(self.doc["scoring"])

    def state_spec(self) -> dict:
        return dict(self.doc["state"])


def params_from(doc: dict, pools: Mapping[str, np.ndarray], synthetic: bool | None = None) -> Params:
    """A Params object from a document and its pools; the digest is the canonical JSON's sha256 (the document must
    carry meta.pools_digest equal to pools_digest(pools))."""
    pools = {str(k): np.ascontiguousarray(np.asarray(v, dtype=np.float64)) for k, v in pools.items()}
    for k, v in pools.items():
        if v.ndim != 2 or v.shape[1] != 2 or not np.all(np.isfinite(v)):
            raise ParamsError(f"pool {k}: need a finite (n, 2) array")
    if doc.get("meta", {}).get("pools_digest") != pools_digest(pools):
        raise ParamsError("meta.pools_digest does not match the pools")
    sha = sha256_bytes(canonical_bytes(doc))
    syn = bool(doc.get("meta", {}).get("synthetic")) if synthetic is None else bool(synthetic)
    _validate_doc(doc, pools)
    return Params(doc=doc, pools=pools, sha256=sha, model_version=f"{MODEL_VERSION}+p{sha[:8]}",
                  param_hash=sha[:16], cmp_version=CMP_VERSION, synthetic=syn)


def _validate_doc(doc: dict, pools: Mapping[str, np.ndarray]) -> None:
    miss = [k for k in REQUIRED_KEYS if k not in doc]
    if miss:
        raise ParamsError(f"parameter file lacks top-level keys {miss}")
    m = doc["meta"]
    if m.get("spec") != SPEC_VERSION or m.get("model") != MODEL_VERSION or m.get("comparator") != CMP_VERSION:
        raise ParamsError("meta spec/model/comparator do not match this code")
    for g in MODEL_GROUPS:
        gd = doc["groups"].get(g)
        if gd is None:
            raise ParamsError(f"groups.{g} missing")
        for k in ("alpha", "gamma", "beta", "phi", "pi", "rho", "kappa0", "kappa1", "kappa0_lo", "kappa1_lo",
                  "v_g", "v_c", "phi_g", "pool"):
            if k not in gd:
                raise ParamsError(f"groups.{g}.{k} missing")
        if gd["pool"] not in pools:
            raise ParamsError(f"groups.{g}.pool {gd['pool']} not in the pools")
    e = doc["earnings"]
    for k in ("k", "alphaE", "v_c_E", "pool"):
        if k not in e:
            raise ParamsError(f"earnings.{k} missing")
    if e["pool"] not in pools:
        raise ParamsError("earnings pool missing")
    for key, u in doc["underlyings"].items():
        if u.get("own_pool") and u["own_pool"] not in pools:
            raise ParamsError(f"underlyings.{key}.own_pool missing from the pools")


def load_params(json_path=PARAMS_JSON, npz_path=PARAMS_NPZ, sha_path=PARAMS_SHA) -> Params:
    """Load and verify the frozen parameter file (6.12): the JSON must be in canonical form and hash to the digest in
    the .sha256 file; the npz must hash to meta.pools_npz_sha256 and its arrays to meta.pools_digest."""
    try:
        raw = Path(json_path).read_bytes()
        want = Path(sha_path).read_text(encoding="ascii").strip()
        npz_raw = Path(npz_path).read_bytes()
    except OSError as exc:
        raise ParamsError(f"cannot read the parameter files: {exc}") from exc
    got = sha256_bytes(raw)
    if got != want:
        raise ParamsError(f"parameter JSON sha256 {got[:16]} does not match the .sha256 file {want[:16]}")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ParamsError(f"parameter JSON does not parse: {exc}") from exc
    if canonical_bytes(doc) != raw:
        raise ParamsError("parameter JSON is not in canonical form")
    meta = doc.get("meta", {})
    if sha256_bytes(npz_raw) != meta.get("pools_npz_sha256"):
        raise ParamsError("pools npz sha256 does not match meta.pools_npz_sha256")
    try:
        with np.load(io.BytesIO(npz_raw), allow_pickle=False) as z:
            pools = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    except Exception as exc:                                   # noqa: BLE001 - any corrupt container is refused
        raise ParamsError(f"pools npz does not load: {exc}") from exc
    p = params_from(doc, pools)
    if p.sha256 != want:
        raise ParamsError("canonical digest mismatch")
    return p


def write_params(doc: dict, pools: Mapping[str, np.ndarray], json_path, npz_path, sha_path) -> Params:
    """Write the npz, record its sha256 and the pools digest in meta, write the canonical JSON and its .sha256;
    returns the loaded Params (load_params round trip)."""
    nb = npz_bytes(pools)
    doc = json.loads(json.dumps(doc))
    doc.setdefault("meta", {})
    doc["meta"]["pools_npz_sha256"] = sha256_bytes(nb)
    doc["meta"]["pools_digest"] = pools_digest(pools)
    raw = canonical_bytes(doc)
    for path, data in ((npz_path, nb), (json_path, raw), (sha_path, (sha256_bytes(raw) + "\n").encode("ascii"))):
        p = Path(path)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
    return load_params(json_path, npz_path, sha_path)


# --------------------------------------------------------------------------------------------- pools and K tables

def standardize_pool(zg: np.ndarray, zc: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Centre each component on its mean, then scale both by one factor so that E[(zg + zc)^2] = 1 (6.4).
    Returns (array (n, 2), v_g, v_c)."""
    zg = np.asarray(zg, dtype=float) - float(np.mean(zg))
    zc = np.asarray(zc, dtype=float) - float(np.mean(zc))
    f = 1.0 / math.sqrt(float(np.mean((zg + zc) ** 2)))
    a = np.column_stack([zg * f, zc * f])
    return a, float(np.mean(a[:, 0] ** 2)), float(np.mean(a[:, 1] ** 2))


def pool_pi(pool: np.ndarray) -> float:
    z = pool[:, 0] + pool[:, 1]
    return float(np.mean(np.where(z < 0, z * z, 0.0)))


def subsample_pool(a: np.ndarray, pool_id: str, cap: int = 20000) -> np.ndarray:
    """At most `cap` elements, without replacement, by default_rng([20261218, crc32(pool_id)]) (6.4)."""
    if len(a) <= cap:
        return a
    rng = np.random.default_rng([SEED_BASE, zlib.crc32(pool_id.encode("utf-8"))])
    idx = np.sort(rng.choice(len(a), size=cap, replace=False))
    return a[idx]


def _k_on_grid(z: np.ndarray) -> np.ndarray:
    """K(s) = log mean exp(s z) on the 4,000 grid points: a 40-term Taylor series in the raw moments where
    s max|z| <= 1 (truncation below 1e-40), direct log-sum-exp elsewhere."""
    z = np.asarray(z, dtype=float)
    out = np.empty(K_GRID_N)
    zmax = float(np.max(np.abs(z))) if len(z) else 0.0
    small = K_S * zmax <= 1.0
    if np.any(small):
        nk = 40
        mom = np.empty(nk + 1)
        p = np.ones_like(z)
        for k in range(nk + 1):
            mom[k] = float(np.mean(p)) if k else 1.0
            p = p * z
        coef = np.array([mom[k] / math.factorial(k) for k in range(1, nk + 1)])
        s = K_S[small]
        acc = np.zeros_like(s)
        for c in coef[::-1]:                                   # Horner on s: sum_{k>=1} c_k s^k
            acc = (acc + c) * s
        out[small] = np.log1p(acc)
    idx = np.flatnonzero(~small)
    step = max(1, int(4_000_000 // max(len(z), 1)))
    for i in range(0, len(idx), step):
        j = idx[i:i + step]
        a = np.multiply.outer(K_S[j], z)
        mx = a.max(axis=1, keepdims=True)
        out[j] = np.log(np.exp(a - mx).mean(axis=1)) + mx[:, 0]
    return out


def _k_exact(s: np.ndarray, comps: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    """K at arbitrary s for a mixture [(weight, z)], by log-sum-exp (used beyond the grid)."""
    s = np.asarray(s, dtype=float)
    acc = None
    for w, z in comps:
        if w <= 0:
            continue
        a = np.multiply.outer(s, z)
        mx = a.max(axis=-1, keepdims=True)
        lm = np.log(np.exp(a - mx).mean(axis=-1)) + mx[..., 0] + math.log(w)
        acc = lm if acc is None else np.logaddexp(acc, lm)
    return acc


class KTable:
    """K(s) of a shock law Z (a mixture of pools), tabulated on 4,000 log-spaced points of s in [1e-4, 1] as
    K(s) / s^2 and interpolated linearly in log s (exact for a Gaussian law); below 1e-4 the first point's K / s^2;
    beyond 1.0 computed exactly. grids: the components' K on the grid when already known (cached per pool)."""

    def __init__(self, comps: Sequence[tuple[float, np.ndarray]], grids: Sequence[np.ndarray] | None = None):
        keep = [i for i, (w, _z) in enumerate(comps) if w > 0]
        self.comps = [(float(comps[i][0]), np.asarray(comps[i][1], dtype=float)) for i in keep]
        lk = None
        for n_, i in enumerate(keep):
            w, z = comps[i]
            g = _k_on_grid(z) if grids is None else np.asarray(grids[i], dtype=float)
            k = g + math.log(w)
            lk = k if lk is None else np.logaddexp(lk, k)
        self.k = lk
        self.q = lk / (K_S * K_S)

    def __call__(self, s) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        ls = np.log(np.clip(s, K_S_MIN, K_S_MAX))
        out = np.interp(ls, K_LOG_S, self.q) * s * s
        big = s > K_S_MAX
        if np.any(big):
            out = np.array(out, dtype=float, copy=True)
            out[big] = _k_exact(s[big], self.comps)
        return out

    def exact(self, s) -> np.ndarray:
        return _k_exact(np.asarray(s, dtype=float), self.comps)


def gauss_k(s) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return 0.5 * s * s


_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()


def _cached(key, make):
    v = _CACHE.get(key)
    if v is None:
        v = make()
        with _CACHE_LOCK:
            if len(_CACHE) > 4000:
                _CACHE.clear()
            _CACHE.setdefault(key, v)
            v = _CACHE[key]
    return v


@dataclass
class UModel:
    """Everything the model engine needs for one underlying (built from Params and cached)."""
    key: str
    group: str
    alpha: float
    gamma: float
    beta: float
    phi: float
    pi: float
    rho: float
    k0h: float
    k1h: float
    k0l: float
    k1l: float
    phi_g: float
    v_c: float
    w_own: float
    own: np.ndarray | None
    grp: np.ndarray
    ktab: KTable
    ktab_half: KTable
    earn: dict | None = field(default=None)
    enough_history: bool = False
    params_src: str = "dev_peers+trailing_vol"


def _group_dyn(params: Params, group: str) -> dict:
    return params.doc["groups"][group]


def umodel(params: Params, key: str, group: str) -> UModel:
    """The underlying's engine set-up: its group's dynamics, its shock law (own pool w = 0.7 with the group pool, or
    the group pool alone) with K tables, its bridge constants and (single stocks) the earnings layer."""
    def make():
        info = params.underlying_info(key, group)
        g = _group_dyn(params, group)
        grp = params.pools[g["pool"]]
        own_id = params.own_pool_id(key, group)
        own = params.pools[own_id] if own_id else None
        w = float(info["w_own"]) if own is not None else 0.0
        vc_g = float(g["v_c"])
        vc_o = float(np.mean(own[:, 1] ** 2)) if own is not None else vc_g
        vc = w * vc_o + (1 - w) * vc_g
        hz = math.sqrt(HALF_RATIO)
        gid = g["pool"]

        def grid(pid, arr, half):
            return _cached(("kg", params.sha256, pid, half),
                           lambda: _k_on_grid(arr[:, 0] + (hz if half else 1.0) * arr[:, 1]))

        comps, comps_h, gr, gr_h = [], [], [], []
        if own is not None and w > 0:
            comps.append((w, own[:, 0] + own[:, 1]))
            comps_h.append((w, own[:, 0] + hz * own[:, 1]))
            gr.append(grid(own_id, own, False))
            gr_h.append(grid(own_id, own, True))
        comps.append((1 - w, grp[:, 0] + grp[:, 1]))
        comps_h.append((1 - w, grp[:, 0] + hz * grp[:, 1]))
        gr.append(grid(gid, grp, False))
        gr_h.append(grid(gid, grp, True))
        kt = KTable(comps, gr)
        kth = KTable(comps_h, gr_h)
        earn = None
        if group == "single":
            e = params.doc["earnings"]
            pe = params.pools[e["pool"]]
            kte = KTable([(1.0, pe[:, 0] + pe[:, 1])], [grid(e["pool"], pe, False)])
            earn = {"k": float(e["k"]), "alphaE": float(e["alphaE"]), "pool": pe, "v_c": float(e["v_c_E"]),
                    "ktab": kte}
        return UModel(key=key, group=group, alpha=float(g["alpha"]), gamma=float(g["gamma"]), beta=float(g["beta"]),
                      phi=float(g["phi"]), pi=float(g["pi"]), rho=float(g["alpha"]) + float(g["gamma"]) * float(g["pi"])
                      + float(g["beta"]), k0h=float(g["kappa0"]), k1h=float(g["kappa1"]), k0l=float(g["kappa0_lo"]),
                      k1l=float(g["kappa1_lo"]), phi_g=float(g["phi_g"]), v_c=vc, w_own=w, own=own, grp=grp,
                      ktab=kt, ktab_half=kth, earn=earn, enough_history=bool(info["enough_history"]),
                      params_src=info["params_src"])
    return _cached(("um", params.sha256, str(key), group), make)


# --------------------------------------------------------------------------------------------------- the filter

def filter_core(um: UModel, R: np.ndarray, rfd: np.ndarray, react: np.ndarray, h0: np.ndarray, q0: np.ndarray,
                kfun=None, loglik: bool = False, skip: np.ndarray | None = None, llmask: np.ndarray | None = None,
                path: bool = False):
    """Run the component GJR (6.3) over rows of R (M, n), from (h0, q0) (M,), and return the state for the session
    after the last column. Reaction sessions and non-finite returns are variance-neutral. kfun: the K used in m_t
    (default the underlying's table). With loglik, also the per-row Gaussian QML log-likelihood over normal sessions
    whose column index is >= skip (M,) (the DEV fit's warm-up) and where llmask (M, n) is True, and the per-row count.
    With path, also the (M, n) arrays of h and q in force at each session (the DEV fit's sigma_t and q_t)."""
    R = np.atleast_2d(np.asarray(R, dtype=float))
    rfd = np.broadcast_to(np.atleast_2d(np.asarray(rfd, dtype=float)), R.shape)
    react = np.broadcast_to(np.atleast_2d(np.asarray(react, dtype=bool)), R.shape)
    M, n = R.shape
    h = np.array(np.broadcast_to(np.asarray(h0, dtype=float), (M,)), dtype=float)
    q = np.array(np.broadcast_to(np.asarray(q0, dtype=float), (M,)), dtype=float)
    kf = um.ktab if kfun is None else kfun
    a, g_, b, ph, pi, rho = um.alpha, um.gamma, um.beta, um.phi, um.pi, um.rho
    one_m_rho = 1.0 - rho
    ll = np.zeros(M) if loglik else None
    cnt = np.zeros(M, dtype=np.int64) if loglik else None
    sk = None if skip is None else np.asarray(skip)
    lm = None if llmask is None else np.broadcast_to(np.atleast_2d(np.asarray(llmask, dtype=bool)), R.shape)
    HP = np.empty((M, n)) if path else None
    QP = np.empty((M, n)) if path else None
    lrf = np.log1p(rfd)
    log2pi = math.log(2 * math.pi)
    for t in range(n):
        r = R[:, t]
        normal = np.isfinite(r) & ~react[:, t]
        if path:
            HP[:, t] = h
            QP[:, t] = q
        sig = np.sqrt(h)
        m = lrf[:, t] - kf(sig)
        eps = np.where(normal, r - m, 0.0)
        e2 = np.where(normal, eps * eps, h)
        en2 = np.where(normal, np.where(eps < 0, eps * eps, 0.0), pi * h)
        if loglik:
            use = normal if sk is None else (normal & (t >= sk))
            if lm is not None:
                use = use & lm[:, t]
            ll += np.where(use, -0.5 * (np.log(h) + eps * eps / h + log2pi), 0.0)
            cnt += use
        qn = (1.0 - ph) * q + ph * e2
        h = one_m_rho * qn + a * e2 + g_ * en2 + b * h
        q = qn
    out = (h, q)
    if loglik:
        out = out + (ll, cnt)
    if path:
        out = out + (HP, QP)
    return out


def start_values(R: np.ndarray, react: np.ndarray, enough_history: bool) -> tuple[float, str]:
    """q_0 = h_0 (6.6): enough history -> the mean square of the first 60 normal returns of the window; peer rule ->
    the mean square of the demeaned normal returns over the last min(n, 252) sessions."""
    R = np.asarray(R, dtype=float)
    normal = np.isfinite(R) & ~np.asarray(react, dtype=bool)
    if enough_history:
        z = R[normal][:MIN_HIST]
        if len(z) == 0:
            raise ValueError("no normal return in the state window")
        return float(np.mean(z * z)), "first60"
    k = min(len(R), 252)
    z = R[-k:][normal[-k:]]
    if len(z) < 2:
        raise ValueError("too few normal returns for the trailing start")
    z = z - z.mean()
    return float(np.mean(z * z)), "trailing252_demeaned"


def filter_state(params: Params, underlying_key: str, model_group: str, R: np.ndarray, rfd: np.ndarray,
                 reaction: np.ndarray) -> dict:
    """The model state for the session after the last return (6.6, 6.9) and the comparator's inputs (7).
    R: daily log total returns oldest first, 60 <= len(R) <= 1260 (ValueError otherwise); rfd = rf_t d_t per session;
    reaction: bool mask of reaction-session candidates (variance-neutral, out of the start values).
    Non-finite returns are variance-neutral (declared). -> {"h", "q", "ss62", "sigma_c_d", "n_used", "params_src",
    "start_rule", "flags"}."""
    R = np.asarray(R, dtype=float).reshape(-1)
    n = len(R)
    st = params.state_spec()
    lo, hi = int(st.get("min_hist", MIN_HIST)), int(st.get("filter_window", FILTER_WINDOW))
    if n < lo or n > hi:
        raise ValueError(f"filter_state: {n} returns, need {lo}..{hi}")
    rfd = np.asarray(rfd, dtype=float).reshape(-1)
    reaction = np.asarray(reaction, dtype=bool).reshape(-1)
    if len(rfd) != n or len(reaction) != n:
        raise ValueError("filter_state: R, rfd and reaction must have the same length")
    if not np.all(np.isfinite(rfd)):
        raise ValueError("filter_state: rfd must be finite")
    um = umodel(params, str(underlying_key), model_group)
    v0, rule = start_values(R, reaction, um.enough_history)
    h, q = filter_core(um, R[None, :], rfd[None, :], reaction[None, :], np.array([v0]), np.array([v0]))
    ss62, sc = comparator_inputs(R)
    flags = []
    if um.params_src != "dev_own":
        flags.append("params_peers")
    if n < int(st.get("short_hist", SHORT_HIST)):
        flags.append("short_history")
    return {"h": float(h[0]), "q": float(q[0]), "ss62": ss62, "sigma_c_d": sc, "n_used": int(n),
            "params_src": um.params_src, "start_rule": rule, "flags": ";".join(flags)}


def comparator_inputs(R: np.ndarray) -> tuple[float, float]:
    """(ss62, sigma_c_d): the sum of the last 62 squared returns and the root mean square of the last 63 (all of them
    when fewer than 63), finite returns only, not demeaned, earnings days included (7)."""
    r = np.asarray(R, dtype=float)
    r = r[np.isfinite(r)]
    ss62 = float(np.sum(r[-62:] ** 2))
    w = r[-CMP_WINDOW:]
    return ss62, float(math.sqrt(np.mean(w * w))) if len(w) else float("nan")


# --------------------------------------------------------------------------------------------------- earnings

def _iso_list(sessions: Sequence) -> list[str]:
    """Sessions as sorted ISO date strings (already-formatted lists pass through without re-parsing)."""
    if isinstance(sessions, (list, tuple)) and all(type(x) is str and len(x) == 10 and x[4] == "-" for x in sessions):
        return list(sessions)
    return [str(pd.Timestamp(x).date()) for x in sessions]


def reaction_sessions(report_date: str, timing: str, sessions: Sequence[str]) -> list[str]:
    """Reaction-session candidates of a report (6.5): am -> [s]; pm -> [s+1]; anything else -> [s, s+1], s the report
    date. A report dated on a non-session counts from the first session after it (before the open of that session):
    [that session] for every timing (declared). `sessions` = sorted NYSE sessions covering them (ISO dates)."""
    ss = _iso_list(sessions)
    d = str(pd.Timestamp(report_date).date())
    i = bisect.bisect_left(ss, d)
    if i >= len(ss):
        return []
    if ss[i] != d:
        return [ss[i]]
    t = (timing or "").strip().lower()
    if t == "am":
        return [ss[i]]
    if t == "pm":
        return [ss[i + 1]] if i + 1 < len(ss) else []
    return [ss[i]] + ([ss[i + 1]] if i + 1 < len(ss) else [])


def next_reaction(entry_session: str, reports: Sequence[tuple[str, str]], sessions: Sequence[str]
                  ) -> tuple[float, bool]:
    """(react_k, react_today): react_k = the offset 1..31 of the earliest reaction candidate at or after e+1 (NaN if
    none within 31 sessions); react_today = e itself is a candidate (8.2)."""
    ss = _iso_list(sessions)
    e = str(pd.Timestamp(entry_session).date())
    if e not in ss:
        raise ValueError(f"next_reaction: entry session {e} is not in sessions")
    ie = ss.index(e)
    best, today = None, False
    for rd, tm in reports:
        for c in reaction_sessions(rd, tm, ss):
            j = ss.index(c) - ie
            if j == 0:
                today = True
            elif 1 <= j <= 31 and (best is None or j < best):
                best = j
    return (float(best) if best is not None else float("nan")), today


# ------------------------------------------------------------------------------------------------------ the grid

def _pct(x) -> str:
    return "none" if x is None else str(int(round(x * 100)))


def exit_grid() -> pd.DataFrame:
    """Schema E: the 54 exits (tp outer, stop middle, hold inner) and the headline held through earnings."""
    rows = []
    for tp in TP_LEVELS:
        for st in STOP_LEVELS:
            for h in HOLDS:
                eid = f"tp{_pct(tp)}_s{_pct(st)}_h{h}"
                rows.append({"exit_id": eid, "tp": np.nan if tp is None else float(tp),
                             "stop": np.nan if st is None else float(st), "max_hold": int(h), "earn_cut": "pre",
                             "headline": int(eid == HEADLINE), "in_S": int(eid in SCORED)})
    rows.append({"exit_id": THRU, "tp": 0.20, "stop": 0.15, "max_hold": 30, "earn_cut": "thru", "headline": 0,
                 "in_S": 0})
    e = pd.DataFrame(rows, columns=list(E_COLUMNS))
    e["max_hold"] = e["max_hold"].astype(np.int64)
    e["headline"] = e["headline"].astype(np.int64)
    e["in_S"] = e["in_S"].astype(np.int64)
    e["tp"] = e["tp"].astype(np.float64)
    e["stop"] = e["stop"].astype(np.float64)
    return e


# ------------------------------------------------------------------------------------------- path simulation

def seed_for(entry_session: str, underlying_key: str, engine: str, run_kind: str) -> list[int]:
    """[20261218, yyyymmdd(e), crc32(underlying_key), engine_id, kind_id] (6.9)."""
    ymd = int(str(pd.Timestamp(entry_session).date()).replace("-", ""))
    return [SEED_BASE, ymd, zlib.crc32(str(underlying_key).encode("utf-8")), ENGINE_ID[engine], KIND_ID[run_kind]]


def _bridge_p_max(b, g, x, s2):
    """P(max of a Brownian bridge from g to x with variance s2 >= b)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p = np.exp(-2.0 * (b - g) * (b - x) / s2)
    return np.where(b <= np.maximum(g, x), 1.0, p)


def _bridge_p_min(b, g, x, s2):
    """P(min of a Brownian bridge from g to x with variance s2 <= b)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p = np.exp(-2.0 * (g - b) * (x - b) / s2)
    return np.where(b >= np.minimum(g, x), 1.0, p)


bridge_p_max = _bridge_p_max
bridge_p_min = _bridge_p_min


def _model_step_update(um: UModel, h, q, eps, neutral):
    """One variance update (6.3); neutral (bool or array) -> eps^2 -> h and 1{eps<0} eps^2 -> pi h."""
    e2 = np.where(neutral, h, eps * eps)
    en2 = np.where(neutral, um.pi * h, np.where(eps < 0, eps * eps, 0.0))
    qn = (1.0 - um.phi) * q + um.phi * e2
    hn = (1.0 - um.rho) * qn + um.alpha * e2 + um.gamma * en2 + um.beta * h
    return hn, qn


def pm_update(um: UModel, h0: float, q0: float, partial: float, rfd0: float, react_today: bool) -> tuple[float, float]:
    """The pm's deterministic update with the observed partial return of e (6.9): one filter step (normal K)."""
    if react_today:
        h, q = _model_step_update(um, np.array([h0]), np.array([q0]), np.array([0.0]), True)
        return float(h[0]), float(q[0])
    if not math.isfinite(partial):
        raise ValueError("pm run without a partial return")
    h, q = filter_core(um, np.array([[partial]]), np.array([[rfd0]]), np.array([[False]]), np.array([h0]),
                       np.array([q0]))
    return float(h[0]), float(q[0])


def simulate_model(um: UModel, h0: float, q0: float, run_kind: str, partial: float, react_today: bool,
                   react_k: float, d: np.ndarray, half: np.ndarray, rf: float, N: int,
                   rng: np.random.Generator, mu: float = 0.0) -> dict:
    """N paths of sessions 1..30 of the model engine (6.2-6.5, 6.8, 6.9). d, half: the calendar's 31 rows (k = 0 is
    e). Returns arrays (N, 30): G (gap, log), X (close, log), eG, eX (simple), s2h, s2l (bridge variances for highs
    and lows), U, V (uniforms), v (sigma^2 of the session: h, or (sigma^E)^2 on a reaction session); and rfd (30,)."""
    K = MAX_K
    d = np.asarray(d, dtype=float)
    half = np.asarray(half, dtype=bool)
    rfd = rf * d
    lrf = np.log1p(rfd)
    h = np.full(N, float(h0))
    q = np.full(N, float(q0))
    own, grp, w = um.own, um.grp, um.w_own
    n_own = 0 if own is None else len(own)
    n_grp = len(grp)

    def draw_pair():
        ig = rng.integers(0, n_grp, N)
        zg, zc = grp[ig, 0], grp[ig, 1]
        if n_own and w > 0:
            sel = rng.random(N) < w
            io_ = rng.integers(0, n_own, N)
            zg = np.where(sel, own[io_, 0], zg)
            zc = np.where(sel, own[io_, 1], zc)
        return zg, zc

    # session e (k = 0)
    if run_kind == "am":
        if react_today:
            h, q = _model_step_update(um, h, q, 0.0, True)
        else:
            zg, zc = draw_pair()
            if half[0]:
                zc = math.sqrt(HALF_RATIO) * zc
            sig = np.sqrt(h)
            h, q = _model_step_update(um, h, q, sig * (zg + zc), False)
    else:
        hh, qq = pm_update(um, float(h0), float(q0), float(partial), float(rfd[0]), bool(react_today))
        h, q = np.full(N, hh), np.full(N, qq)
    G = np.empty((N, K))
    X = np.empty((N, K))
    s2h = np.empty((N, K))
    s2l = np.empty((N, K))
    v = np.empty((N, K))
    rk = int(react_k) if (react_k is not None and math.isfinite(react_k) and um.earn is not None) else -1
    tilt = mu * DELTA
    for k in range(1, K + 1):
        j = k - 1
        if k == rk:
            e = um.earn
            pe = e["pool"]
            ie = rng.integers(0, len(pe), N)
            wg, wc = pe[ie, 0], pe[ie, 1]
            sE = e["k"] * np.power(np.sqrt(q), e["alphaE"])
            mE = lrf[k] + tilt - e["ktab"](sE)
            G[:, j] = sE * wg
            X[:, j] = G[:, j] + mE + sE * wc
            u2 = wc * wc / e["v_c"]
            base = sE * sE * e["v_c"]
            s2h[:, j] = base * (um.k0h + um.k1h * u2)
            s2l[:, j] = base * (um.k0l + um.k1l * u2)
            v[:, j] = sE * sE
            h, q = _model_step_update(um, h, q, 0.0, True)
        else:
            zg, zc = draw_pair()
            hf = HALF_RATIO if half[k] else 1.0
            kt = um.ktab_half if half[k] else um.ktab
            sig = np.sqrt(h)
            zce = math.sqrt(hf) * zc if half[k] else zc
            m = lrf[k] + tilt - kt(sig)
            G[:, j] = sig * zg
            X[:, j] = G[:, j] + m + sig * zce
            u2 = zc * zc / um.v_c
            base = h * um.v_c * hf
            s2h[:, j] = base * (um.k0h + um.k1h * u2)
            s2l[:, j] = base * (um.k0l + um.k1l * u2)
            v[:, j] = h
            h, q = _model_step_update(um, h, q, sig * (zg + zce), False)
    np.maximum(s2h, 1e-300, out=s2h)
    np.maximum(s2l, 1e-300, out=s2l)
    U = rng.random((N, K))
    V = rng.random((N, K))
    return {"G": G, "X": X, "eG": np.expm1(G), "eX": np.expm1(X), "s2h": s2h, "s2l": s2l, "U": U, "V": V, "v": v,
            "rfd": rfd[1:K + 1].copy(), "d": d[1:K + 1].copy()}


def comparator_sigma(sigma_c_d: float, ss62: float, partial: float, n_hist: int, run_kind: str) -> float:
    """The comparator's daily volatility (7): am -> sigma_c_d; pm/dev -> sqrt((ss62 + partial^2) / (min(n, 62) + 1))."""
    if run_kind == "am":
        return float(sigma_c_d)
    if not math.isfinite(partial):
        raise ValueError("pm run without a partial return")
    return math.sqrt((float(ss62) + float(partial) ** 2) / (min(int(n_hist), 62) + 1))


def simulate_comparator(sigma_c: float, phi_g: float, d: np.ndarray, half: np.ndarray, rf: float, N: int,
                        rng: np.random.Generator, mu: float = 0.0) -> dict:
    """N paths of sessions 1..30 of the comparator (7): flat sigma_C, Gaussian gap and session parts."""
    K = MAX_K
    d = np.asarray(d, dtype=float)
    half = np.asarray(half, dtype=bool)
    rfd = rf * d
    lrf = np.log1p(rfd)
    s = float(sigma_c)
    G = np.empty((N, K))
    X = np.empty((N, K))
    s2 = np.empty((N, K))
    sg = math.sqrt(phi_g)
    tilt = mu * DELTA
    for k in range(1, K + 1):
        j = k - 1
        zg = rng.standard_normal(N)
        zc = rng.standard_normal(N)
        hf = HALF_RATIO if half[k] else 1.0
        var_c = (1.0 - phi_g) * hf
        G[:, j] = s * sg * zg
        X[:, j] = G[:, j] + lrf[k] + tilt - 0.5 * s * s * (phi_g + var_c) + s * math.sqrt(var_c) * zc
        s2[:, j] = max(s * s * var_c, 1e-300)
    U = rng.random((N, K))
    V = rng.random((N, K))
    v = np.full((N, K), s * s)
    return {"G": G, "X": X, "eG": np.expm1(G), "eX": np.expm1(X), "s2h": s2, "s2l": s2, "U": U, "V": V, "v": v,
            "rfd": rfd[1:K + 1].copy(), "d": d[1:K + 1].copy()}


# ----------------------------------------------------------------------------------------------- fund and exits

def fund_factors(L: float, kk, eG, eX, eHi=None, eLo=None):
    """The mapping of 6.7 (= letf_engine.fund_path): growth factors of the fund's open, close (and high and low when
    the underlying's are given), relative to the previous fund close, before the zero floor. e* = simple returns of
    the underlying's open/close/high/low relative to its previous close; kk = ((L - 1) rf + c) d."""
    fo = 1.0 + L * eG - kk
    fc = 1.0 + L * eX - kk
    if eHi is None:
        return fo, fc
    xp, xm = (eHi, eLo) if L > 0 else (eLo, eHi)
    fh = 1.0 + L * xp - kk
    fl = 1.0 + L * xm - kk
    return fo, fc, fh, fl


def fund_ohlc(L: float, c: float, rf, d, eG, eX, eHi, eLo, base: float = 1.0) -> dict:
    """Deterministic fund bars from the underlying's (1-D, sessions 1..n; rf, d per session): the mapping and zero floor
    of 6.7 with intraday ruin. Used by T1 against letf_engine.fund_path and letf_data.synth_path."""
    rf = np.broadcast_to(np.asarray(rf, dtype=float), np.shape(eX))
    kk = ((L - 1.0) * rf + c) * np.asarray(d, dtype=float)
    eG, eX, eHi, eLo = (np.asarray(a, dtype=float) for a in (eG, eX, eHi, eLo))
    eHi = np.maximum(eHi, np.maximum(eG, eX))
    eLo = np.minimum(eLo, np.minimum(eG, eX))
    fo, fc, fh, fl = fund_factors(L, kk, eG, eX, eHi, eLo)
    dead = (fc <= ZERO) | (fl <= ZERO)
    gc = np.where(dead, 0.0, fc)
    C = base * np.cumprod(gc)
    P = np.r_[base, C[:-1]]
    O = P * np.maximum(fo, 0.0)
    H = P * np.maximum(fh, 0.0)
    Lo = P * np.maximum(fl, 0.0)
    H = np.maximum(H, np.maximum(O, C))
    Lo = np.minimum(Lo, np.minimum(O, C))
    Lo[dead] = 0.0
    return {"open": O, "high": H, "low": Lo, "close": C, "dead": dead}


class FundPaths:
    """Session arrays of one fund on one set of underlying paths: carry, closes, previous closes, opens, ruin."""

    def __init__(self, P: dict, L: int, c: float, rf: float):
        self.P = P
        self.L = float(L)
        d = P["d"]
        self.kk = ((self.L - 1.0) * rf + c) * d                      # (K,)
        fo, fc = fund_factors(self.L, self.kk, P["eG"], P["eX"])
        G, X = P["G"], P["X"]
        if self.L > 0:
            br = np.log(1.0 - (1.0 - self.kk - ZERO) / self.L)
            pr = _bridge_p_min(br, G, X, P["s2l"])
        else:
            br = np.log(1.0 + (1.0 - self.kk - ZERO) / (-self.L))
            pr = _bridge_p_max(br, G, X, P["s2h"])
        self.ruin = (fc <= ZERO) | (fo <= ZERO) | (P["V"] < pr)
        F = np.cumprod(np.where(self.ruin, 0.0, fc), axis=1)
        Fp = np.empty_like(F)
        Fp[:, 0] = 1.0
        Fp[:, 1:] = F[:, :-1]
        self.F, self.Fp = F, Fp
        self.FO = Fp * np.maximum(fo, 0.0)

    def touch(self, level: float) -> np.ndarray:
        """touched(b) = U < P(extreme beyond b | g, x) for the take-profit `level` on the fund (6.8)."""
        P, L = self.P, self.L
        alive = self.Fp > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            arg = 1.0 + (level / np.where(alive, self.Fp, 1.0) - 1.0 + self.kk) / L
        ok = alive & (arg > 0)
        b = np.log(np.where(ok, arg, 1.0))
        if L > 0:
            p = _bridge_p_max(b, P["G"], P["X"], P["s2h"])
        else:
            p = _bridge_p_min(b, P["G"], P["X"], P["s2l"])
        return ok & (P["U"] < p)

    def gap(self, level: float) -> np.ndarray:
        return self.FO >= level

    def stop(self, level: float) -> np.ndarray:
        return self.F <= level


def exit_outcomes(fp: FundPaths, tp: float | None, stop: float | None, holds: Sequence[int], cost_side_bps: float,
                  cache: dict | None = None) -> dict:
    """Per-path outcomes of one (tp, stop) for each hold in `holds` (6.8): {hold: dict(cat (0 TP, 1 STOP, 2 TIME),
    k (exit offset), R (net of costs), gap, amb, ruin)}."""
    cache = {} if cache is None else cache
    F, N, K = fp.F, fp.F.shape[0], fp.F.shape[1]
    ev = fp.ruin.copy()
    gp = to = st = None
    if tp is not None:
        lvl = 1.0 + tp
        gp = cache.get(("gap", tp))
        if gp is None:
            gp = cache[("gap", tp)] = fp.gap(lvl)
        to = cache.get(("touch", tp))
        if to is None:
            to = cache[("touch", tp)] = fp.touch(lvl)
        ev |= gp | to
    if stop is not None:
        st = cache.get(("stop", stop))
        if st is None:
            st = cache[("stop", stop)] = fp.stop(1.0 - stop)
        ev |= st
    first = np.argmax(ev, axis=1)
    rows = np.arange(N)
    has = ev[rows, first]
    first = np.where(has, first, K)
    j0 = np.minimum(first, K - 1)
    g_ = gp[rows, j0] if gp is not None else np.zeros(N, dtype=bool)
    ru = fp.ruin[rows, j0]
    s_ = st[rows, j0] if st is not None else np.zeros(N, dtype=bool)
    t_ = to[rows, j0] if to is not None else np.zeros(N, dtype=bool)
    typ = np.where(g_, 0, np.where(ru, 1, np.where(s_, 2, 3)))                 # at the first event
    val_ev = np.where(typ == 0, fp.FO[rows, j0], np.where(typ == 1, 0.0, np.where(typ == 2, F[rows, j0],
                                                                                   (1.0 + tp) if tp else 0.0)))
    cat_ev = np.where(typ == 0, 0, np.where(typ == 1, 1 if stop is not None else 2, np.where(typ == 2, 1, 0)))
    amb_ev = (typ == 1) | (typ == 2)
    amb_ev &= t_
    cf = (1.0 - cost_side_bps / 1e4) / (1.0 + cost_side_bps / 1e4)
    out = {}
    for H in holds:
        H = int(H)
        ex = first < H
        jt = H - 1
        val = np.where(ex, val_ev, F[:, jt])
        out[H] = {"cat": np.where(ex, cat_ev, 2).astype(np.int8), "k": np.where(ex, first + 1, H).astype(np.int64),
                  "R": val * cf - 1.0, "gap": ex & (typ == 0), "amb": ex & amb_ev, "ruin": ex & (typ == 1)}
    return out


def outcome_stats(o: dict, tp: float | None, stop: float | None, hold_eff: int, cumlog_cash: np.ndarray,
                  sigma_ann: float) -> dict:
    """The 19 outputs of 6.10 for one engine from per-path outcomes."""
    cat, k, R = o["cat"], o["k"], o["R"]
    n = float(len(R))
    ntp = int(np.count_nonzero(cat == 0))
    nst = int(np.count_nonzero(cat == 1))
    nti = int(len(R) - ntp - nst)
    qv = np.quantile(R, QS)
    xlr = np.log(np.maximum(1.0 + R, 1e-4)) - cumlog_cash[k - 1]
    st_mask = cat == 1
    out = {"p_tp": ntp / n, "p_stop": nst / n, "p_time": nti / n, "e_hold": float(np.mean(k)),
           "e_ret": float(np.mean(R)), "e_xlr": float(np.mean(xlr)),
           "r_q05": float(qv[0]), "r_q25": float(qv[1]), "r_q50": float(qv[2]), "r_q75": float(qv[3]),
           "r_q95": float(qv[4]), "p_ruin": float(np.count_nonzero(o["ruin"]) / n),
           "p_tp_gap": float(np.count_nonzero(o["gap"]) / n), "p_ambig": float(np.count_nonzero(o["amb"]) / n),
           "p_slip10": float("nan"), "e_overshoot": float("nan"),
           "tau_tp": float(np.median(k[cat == 0])) if ntp else float("nan"),
           "tau_stop": float(np.median(k[st_mask])) if nst else float("nan"), "sigma": float(sigma_ann)}
    if stop is not None:
        out["p_slip10"] = float(np.count_nonzero(st_mask & (R <= -(stop + 0.10))) / n)
        if nst:
            out["e_overshoot"] = float(np.mean(-stop - R[st_mask]))
    return out


def carry_columns(L: float, c: float, rf: float, d: np.ndarray, hold_eff: int, sigma_m: float, sigma_c: float,
                  tp: float | None, stop: float | None, tau_tp: float, tau_stop: float) -> dict:
    """6.10's carry columns. d: accrual fractions of sessions 1..30. tau rounded half up (declared)."""
    L = float(L)
    d = np.asarray(d, dtype=float)
    Dc = np.r_[0.0, np.cumsum(d)]
    carry = (L - 1.0) * rf + c

    def drag(tau: int) -> float:
        return (L * L - L) * sigma_m ** 2 / 2.0 * tau / ANN + carry * Dc[tau]

    D = Dc[hold_eff]
    dv = (L * L - L) * sigma_m ** 2 / 2.0 * hold_eff / ANN
    dc = carry * D
    out = {"be_mu_m": (c + L * L * sigma_m ** 2 / 2.0) / L, "be_mu_c": (c + L * L * sigma_c ** 2 / 2.0) / L,
           "drag_vol_hold": dv, "drag_carry_hold": dc, "drag_hold": dv + dc, "hurdle_u_hold": (dv + dc + rf * D) / L,
           "tp_u_move": float("nan"), "stop_u_move": float("nan")}
    if tp is not None and math.isfinite(tau_tp):
        t = min(max(int(math.floor(tau_tp + 0.5)), 1), len(d))
        out["tp_u_move"] = math.exp((math.log(1.0 + tp) + drag(t)) / L) - 1.0
    if stop is not None and math.isfinite(tau_stop):
        t = min(max(int(math.floor(tau_stop + 0.5)), 1), len(d))
        out["stop_u_move"] = math.exp((math.log(1.0 - stop) + drag(t)) / L) - 1.0
    return out


# ------------------------------------------------------------------------------------------------------- forecast

def _f(x) -> float | None:
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _validate_inputs(ustate: pd.DataFrame, funds: pd.DataFrame, calendar: pd.DataFrame, run_kind: str,
                     entry_session: str, exits: pd.DataFrame, mu: float) -> tuple[pd.DataFrame, dict]:
    if run_kind not in KIND_ID:
        raise ValueError(f"run_kind must be am, pm or dev, not {run_kind!r}")
    if mu != 0.0:
        raise ValueError("mu must be 0.0 in v1")
    for name, frame, cols in (("ustate", ustate, U_COLUMNS), ("funds", funds, F_COLUMNS),
                              ("calendar", calendar, C_COLUMNS), ("exits", exits, E_COLUMNS)):
        miss = [c for c in cols if c not in frame.columns]
        if miss:
            raise ValueError(f"{name}: missing columns {miss}")
    if ustate["underlying_key"].duplicated().any():
        raise ValueError("ustate: one row per underlying")
    bad = ~ustate["model_group"].isin(MODEL_GROUPS)
    if bad.any():
        raise ValueError(f"ustate: model_group must be one of {MODEL_GROUPS}")
    if not funds["underlying_key"].isin(set(ustate["underlying_key"])).all():
        raise ValueError("funds: every underlying_key must be in ustate")
    Ls = pd.to_numeric(funds["L"], errors="coerce")
    if not Ls.isin(LEVERAGES).all():
        raise ValueError("funds: L must be one of -3, -2, 2, 3")
    if funds["ticker"].duplicated().any():
        raise ValueError("funds: duplicate ticker")
    cal = calendar.reset_index(drop=True)
    if len(cal) != MAX_K + 1 or list(pd.to_numeric(cal["k"]).astype(int)) != list(range(MAX_K + 1)):
        raise ValueError("calendar: 31 rows, k = 0..30")
    sess = [str(pd.Timestamp(s).date()) for s in cal["session"]]
    if sess != sorted(sess) or len(set(sess)) != len(sess):
        raise ValueError("calendar: sessions must increase")
    if sess[0] != str(pd.Timestamp(entry_session).date()):
        raise ValueError("calendar: k = 0 must be the entry session")
    d = pd.to_numeric(cal["d"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError("calendar: d must be positive")
    half = cal["half_day"].astype(bool).to_numpy()
    for c in ("tp", "stop"):
        v = pd.to_numeric(exits[c], errors="coerce")
        if (v.notna() & ~((v > 0) & (v < 10))).any():
            raise ValueError(f"exits: bad {c}")
    if not pd.to_numeric(exits["max_hold"]).between(1, MAX_K).all():
        raise ValueError("exits: max_hold must be in 1..30")
    if not exits["earn_cut"].isin(("pre", "thru")).all():
        raise ValueError("exits: earn_cut must be pre or thru")
    return cal, {"d": d, "half": half, "sessions": sess}


def _hold_eff(group: str, earn_cut: str, max_hold: int, react_k: float) -> int:
    if group == "single" and earn_cut == "pre" and react_k is not None and math.isfinite(react_k):
        return int(max(0, min(int(max_hold), int(react_k) - 1)))
    return int(max_hold)


def _flags(*, block: bool, earn_unknown: bool, peers: bool, short: bool, n10k: bool, nof: str | None) -> str:
    f = []
    if block:
        f.append("earn_block")
    if earn_unknown:
        f.append("earn_unknown")
    if peers:
        f.append("params_peers")
    if short:
        f.append("short_history")
    if n10k:
        f.append("n_10k")
    if nof:
        f.append(f"no_forecast:{nof}")
    return ";".join(f)


def _underlying_rows(params: Params, u: dict, fl: list[dict], exits: list[dict], cal: dict, run_kind: str,
                     entry_session: str, mu: float) -> list[dict]:
    """All rows of one underlying's funds (never raises for the underlying's own failure)."""
    key, group = str(u["underlying_key"]), str(u["model_group"])
    info = params.underlying_info(key, group)
    n_hist = int(u["n_hist"])
    N = int(u["n_paths"])
    react_k = _f(u.get("react_k"))
    react_k = float("nan") if react_k is None else react_k
    earn_status = str(u.get("earn_status") or "")
    st = params.state_spec()
    base_flags = {"earn_unknown": group == "single" and earn_status == "none_found",
                  "peers": info["params_src"] != "dev_own", "short": n_hist < int(st.get("short_hist", SHORT_HIST)),
                  "n10k": N == N_DEGRADE}
    applicable = [e for e in exits if e["earn_cut"] == "pre" or group == "single"]
    holds = {e["exit_id"]: _hold_eff(group, e["earn_cut"], e["max_hold"], react_k) for e in applicable}
    nof = None
    results = {}
    try:
        if n_hist < int(st.get("min_hist", MIN_HIST)):
            nof = "too_new"
        else:
            results = _simulate_underlying(params, u, fl, applicable, holds, cal, run_kind, entry_session, mu)
    except Exception as exc:                                  # noqa: BLE001 - one underlying's failure, rows go on
        nof = type(exc).__name__
        results = {}
    rows = []
    for f in fl:
        for e in applicable:
            he = holds[e["exit_id"]]
            row = {"ticker": f["ticker"], "underlying_key": key, "L": int(f["L"]), "exit_id": e["exit_id"],
                   "tp": e["tp"], "stop": e["stop"], "max_hold": int(e["max_hold"]), "earn_cut": e["earn_cut"],
                   "headline": int(e["headline"]), "in_S": int(e["in_S"]), "hold_eff": he, "n_paths": N}
            vals = results.get((f["ticker"], e["exit_id"])) if (nof is None and he > 0) else None
            for c in FORECAST_COLUMNS:
                row[c] = float("nan") if vals is None else vals[c]
            row["model_flags"] = _flags(block=he == 0, nof=nof, **base_flags)
            rows.append(row)
    return rows


def _simulate_underlying(params: Params, u: dict, fl: list[dict], exits: list[dict], holds: dict, cal: dict,
                         run_kind: str, entry_session: str, mu: float) -> dict:
    key, group = str(u["underlying_key"]), str(u["model_group"])
    N = int(u["n_paths"])
    if N < 1:
        raise ValueError("n_paths must be positive")
    h0, q0 = float(u["h"]), float(u["q"])
    if not (math.isfinite(h0) and math.isfinite(q0) and h0 > 0 and q0 > 0):
        raise ValueError("h and q must be positive")
    rf = float(u["rf"])
    if not math.isfinite(rf):
        raise ValueError("rf must be finite")
    partial = _f(u.get("partial"))
    partial = float("nan") if partial is None else partial
    react_today = bool(u.get("react_today")) if pd.notna(u.get("react_today")) else False
    react_k = _f(u.get("react_k"))
    react_k = float("nan") if react_k is None else react_k
    d, half = cal["d"], cal["half"]
    um = umodel(params, key, group)
    pm_paths = simulate_model(um, h0, q0, run_kind, partial, react_today, react_k, d, half, rf, N,
                              np.random.default_rng(seed_for(entry_session, key, "m", run_kind)), mu)
    sc = comparator_sigma(float(u["sigma_c_d"]), float(u["ss62"]), partial, int(u["n_hist"]), run_kind)
    if not (math.isfinite(sc) and sc > 0):
        raise ValueError("comparator volatility must be positive")
    pc_paths = simulate_comparator(sc, um.phi_g, d, half, rf, N,
                                   np.random.default_rng(seed_for(entry_session, key, "c", run_kind)), mu)
    dk = pm_paths["d"]
    cumlog_cash = np.cumsum(np.log1p(rf * dk))
    vm = np.cumsum(pm_paths["v"].mean(axis=0))
    sig_m_of = {H: math.sqrt(vm[H - 1] / H) * math.sqrt(ANN) for H in range(1, MAX_K + 1)}
    sig_c = sc * math.sqrt(ANN)
    out = {}
    for f in fl:
        L, c, bps = int(f["L"]), float(f["c"]), float(f["cost_side_bps"])
        per_engine = {}
        for eng, P in (("m", pm_paths), ("c", pc_paths)):
            fp = FundPaths(P, L, c, rf)
            cache = {}
            by_ts = {}
            for e in exits:
                he = holds[e["exit_id"]]
                if he <= 0:
                    continue
                by_ts.setdefault((_f(e["tp"]), _f(e["stop"])), set()).add(he)
            res = {}
            for (tp, sp), hs in by_ts.items():
                oc = exit_outcomes(fp, tp, sp, sorted(hs), bps, cache)
                for H, o in oc.items():
                    sig = sig_m_of[H] if eng == "m" else sig_c
                    res[(tp, sp, H)] = outcome_stats(o, tp, sp, H, cumlog_cash, sig)
            per_engine[eng] = res
        for e in exits:
            he = holds[e["exit_id"]]
            if he <= 0:
                continue
            tp, sp = _f(e["tp"]), _f(e["stop"])
            sm, scs = per_engine["m"][(tp, sp, he)], per_engine["c"][(tp, sp, he)]
            vals = {f"{k}_m": v for k, v in sm.items()}
            vals.update({f"{k}_c": v for k, v in scs.items()})
            vals.update(carry_columns(L, c, rf, dk, he, sm["sigma"], scs["sigma"], tp, sp, sm["tau_tp"],
                                      sm["tau_stop"]))
            out[(f["ticker"], e["exit_id"])] = vals
    return out


def forecast(params: Params, ustate: pd.DataFrame, funds: pd.DataFrame, calendar: pd.DataFrame, *,
             run_kind: str, entry_session: str, exits: pd.DataFrame | None = None, workers: int = 4,
             mu: float = 0.0) -> pd.DataFrame:
    """Schema FC (18.3): one row per fund and applicable exit, in funds order then grid order (`_thru` rows only for
    single-stock underlyings). Deterministic: every (underlying, engine) has its own seed (6.9), so the result does
    not depend on the worker count or on which other underlyings are in the call. An underlying that fails gets rows
    with empty forecasts and `no_forecast:<exception class>`."""
    exits = exit_grid() if exits is None else exits.reset_index(drop=True)
    cal, calv = _validate_inputs(ustate, funds, calendar, run_kind, entry_session, exits, float(mu))
    ex = [{"exit_id": str(r.exit_id), "tp": _f(r.tp), "stop": _f(r.stop), "max_hold": int(r.max_hold),
           "earn_cut": str(r.earn_cut), "headline": int(r.headline), "in_S": int(r.in_S)}
          for r in exits.itertuples(index=False)]
    exits_tp = {e["exit_id"]: e for e in ex}
    U = {str(r["underlying_key"]): r for r in ustate.to_dict("records")}
    fl_all = [{"ticker": str(r["ticker"]), "underlying_key": str(r["underlying_key"]), "L": int(r["L"]),
               "c": float(r["c"]), "cost_side_bps": float(r["cost_side_bps"])} for r in funds.to_dict("records")]
    order = []
    by_u: dict[str, list] = {}
    for f in fl_all:
        if f["underlying_key"] not in by_u:
            order.append(f["underlying_key"])
        by_u.setdefault(f["underlying_key"], []).append(f)

    def job(key):
        exl = [dict(exits_tp[e["exit_id"]], tp=np.nan if e["tp"] is None else e["tp"],
                    stop=np.nan if e["stop"] is None else e["stop"]) for e in ex]
        return key, _underlying_rows(params, U[key], by_u[key], exl, calv, run_kind, entry_session, float(mu))

    w = max(1, int(workers))
    if w == 1 or len(order) <= 1:
        done = dict(job(k) for k in order)
    else:
        with ThreadPoolExecutor(max_workers=w) as pool:
            done = dict(pool.map(job, order))
    rows_by_ticker = {}
    for key in order:
        for r in done[key]:
            rows_by_ticker.setdefault(r["ticker"], []).append(r)
    rows = []
    for f in fl_all:
        rows.extend(rows_by_ticker.get(f["ticker"], []))
    return _frame(rows)


def _frame(rows: list[dict]) -> pd.DataFrame:
    fc = pd.DataFrame(rows, columns=list(FC_COLUMNS))
    for c in INT_COLUMNS:
        fc[c] = fc[c].astype(np.int64)
    for c in ("tp", "stop") + FORECAST_COLUMNS:
        fc[c] = fc[c].astype(np.float64)
    for c in STR_COLUMNS:
        fc[c] = fc[c].astype(object)
    return fc.reset_index(drop=True)


def check_forecast_frame(fc: pd.DataFrame, funds: pd.DataFrame, exits: pd.DataFrame) -> None:
    """Raise ValueError on any violation of schema FC or of its invariants (18.3)."""
    if list(fc.columns) != list(FC_COLUMNS):
        raise ValueError("FC: columns differ from FC_COLUMNS (names or order)")
    if not isinstance(fc.index, pd.RangeIndex) or fc.index.start != 0 or fc.index.step != 1:
        raise ValueError("FC: the index must be a default RangeIndex")
    for c in ("tp", "stop") + FORECAST_COLUMNS:
        if fc[c].dtype != np.float64:
            raise ValueError(f"FC: {c} must be float64")
    for c in INT_COLUMNS:
        if not pd.api.types.is_integer_dtype(fc[c].dtype):
            raise ValueError(f"FC: {c} must be an integer column")
    for c in STR_COLUMNS:
        if not all(isinstance(x, str) for x in fc[c]):
            raise ValueError(f"FC: {c} must hold strings")
    ex = exits.reset_index(drop=True)
    pre = ex[ex["earn_cut"] == "pre"]
    thru = ex[ex["earn_cut"] == "thru"]
    pos = 0
    expect = []
    for f in funds.to_dict("records"):
        n_pre = len(pre)
        seg = fc.iloc[pos:pos + n_pre]
        if len(seg) < n_pre or list(seg["exit_id"]) != list(pre["exit_id"]):
            raise ValueError(f"FC: rows of {f['ticker']} are not the exit grid in order")
        k = n_pre
        tail = fc.iloc[pos + n_pre:pos + n_pre + len(thru)]
        if len(thru) and len(tail) == len(thru) and list(tail["exit_id"]) == list(thru["exit_id"]) \
                and (tail["ticker"] == f["ticker"]).all():
            k += len(thru)
        block = fc.iloc[pos:pos + k]
        if not (block["ticker"] == f["ticker"]).all() or not (block["underlying_key"] == f["underlying_key"]).all():
            raise ValueError(f"FC: ticker/underlying of {f['ticker']} rows")
        if not (block["L"] == int(f["L"])).all():
            raise ValueError(f"FC: L of {f['ticker']} rows")
        expect.append(ex.set_index("exit_id").loc[list(block["exit_id"])])
        pos += k
    if pos != len(fc):
        raise ValueError("FC: rows beyond the funds' rows")
    E = pd.concat(expect) if expect else ex.iloc[:0].set_index("exit_id")
    for c in ("tp", "stop"):
        a, b = fc[c].to_numpy(dtype=float), E[c].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(a), np.isnan(b)) or not np.allclose(a[~np.isnan(a)], b[~np.isnan(b)]):
            raise ValueError(f"FC: {c} differs from the exit grid")
    for c in ("max_hold", "earn_cut", "headline", "in_S"):
        if list(fc[c]) != list(E[c]):
            raise ValueError(f"FC: {c} differs from the exit grid")
    he = fc["hold_eff"].to_numpy()
    if np.any(he < 0) or np.any(he > fc["max_hold"].to_numpy()):
        raise ValueError("FC: hold_eff must be in 0..max_hold")
    blocked = he == 0
    flags = fc["model_flags"].astype(str)
    fvals = fc[list(FORECAST_COLUMNS)].to_numpy(dtype=float)
    if np.any(blocked & ~flags.str.split(";").apply(lambda x: "earn_block" in x).to_numpy()):
        raise ValueError("FC: hold_eff = 0 rows must carry earn_block")
    if np.any(np.isfinite(fvals[blocked])):
        raise ValueError("FC: hold_eff = 0 rows must have empty forecasts")
    nof = flags.str.contains("no_forecast:").to_numpy()
    if np.any(np.isfinite(fvals[nof])):
        raise ValueError("FC: no_forecast rows must have empty forecasts")
    for flag in flags:
        for x in [y for y in flag.split(";") if y]:
            if x.split(":")[0] not in FLAG_ORDER:
                raise ValueError(f"FC: unknown model flag {x}")
    for eng in ("m", "c"):
        P = fc[[f"p_tp_{eng}", f"p_stop_{eng}", f"p_time_{eng}"]].to_numpy(dtype=float)
        have = np.isfinite(P).all(axis=1)
        some = np.isfinite(P).any(axis=1)
        if np.any(some & ~have):
            raise ValueError(f"FC: partial probability vector ({eng})")
        if np.any(np.abs(P[have].sum(axis=1) - 1.0) > 1e-9):
            raise ValueError(f"FC: p_tp + p_stop + p_time != 1 ({eng})")
        if np.any((P[have] < -1e-12) | (P[have] > 1 + 1e-12)):
            raise ValueError(f"FC: probability outside [0, 1] ({eng})")
        notp = fc["tp"].isna().to_numpy() & have
        if np.any(P[notp, 0] != 0):
            raise ValueError(f"FC: p_tp must be 0 without a take-profit ({eng})")
        nost = fc["stop"].isna().to_numpy() & have
        if np.any(P[nost, 1] != 0):
            raise ValueError(f"FC: p_stop must be 0 without a stop ({eng})")
        if np.any(~have & ~blocked & ~nof):
            raise ValueError(f"FC: missing forecast on a row that is neither blocked nor no_forecast ({eng})")


# ----------------------------------------------------------------------------------------------- test parameters

def _synthetic_pool(rng: np.random.Generator, n: int, gap_share: float, skew: float, df: float) -> np.ndarray:
    t = rng.standard_t(df, size=(n, 2)) * math.sqrt((df - 2) / df)
    zg = math.sqrt(gap_share) * t[:, 0]
    zc = math.sqrt(1 - gap_share) * (t[:, 1] + skew * (t[:, 1] ** 2 - 1))
    a, _, _ = standardize_pool(zg, zc)
    return a


def default_doc_sections() -> dict:
    """The fixed sections of the parameter file (6.12) that do not come from a fit."""
    g = exit_grid()
    return {
        "comparator": {"window": CMP_WINDOW, "annualization": ANN, "half_day_ratio": HALF_RATIO,
                       "version": CMP_VERSION},
        "exits": {"grid": [{k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()}
                           for r in g.to_dict("records")], "S": list(SCORED), "headline": HEADLINE},
        "simulation": {"n_live": N_LIVE, "n_degrade": N_DEGRADE, "n_dev": N_DEV,
                       "seed_rule": "default_rng([20261218, yyyymmdd(e), crc32(underlying_key), engine_id (m 1, c 2), "
                                    "kind_id (am 1, pm 2, dev 3)])", "cost_side_bps": COST_SIDE_BPS,
                       "prob_floor": PROB_FLOOR, "informative_max": INFORMATIVE_MAX, "k_grid_n": K_GRID_N,
                       "k_s_range": [K_S_MIN, K_S_MAX], "k_interp": "K(s)/s^2 linear in log s"},
        "state": {"filter_window": FILTER_WINDOW, "cmp_window": CMP_WINDOW, "min_hist": MIN_HIST,
                  "short_hist": SHORT_HIST, "enough_dev": ENOUGH_DEV},
        "scoring": {"primary": "logscore3", "secondary": ["brier3"], "selloff_ratio": 1.25, "selloff_base": 50,
                    "selloff_gap": 5, "merge_window": 30, "looks": [12, 18, 24, 36, 48], "c": 2.5, "harm": -2.5},
    }


def make_test_params(seed: int = 0) -> Params:
    """Synthetic, schema-valid parameters (synthetic=True) for tests and dry runs only: three group pools, own pools
    for SPX, SOX and NVDA, an earnings pool; plausible dynamics. Never written to the frozen file names."""
    rng = np.random.default_rng([SEED_BASE, 77, int(seed)])
    pools = {"grp:broad": _synthetic_pool(rng, 6000, 0.25, -0.05, 5.0),
             "grp:sector": _synthetic_pool(rng, 6000, 0.25, -0.04, 5.0),
             "grp:single": _synthetic_pool(rng, 6000, 0.22, 0.0, 4.5),
             "own:SPX": _synthetic_pool(rng, 4000, 0.25, -0.06, 5.0),
             "own:SOX": _synthetic_pool(rng, 4000, 0.25, -0.03, 5.0),
             "own:NVDA": _synthetic_pool(rng, 4000, 0.20, 0.02, 4.5),
             "earn:single": _synthetic_pool(rng, 3000, 0.85, 0.0, 4.0)}
    groups = {}
    dyn = {"broad": (0.02, 0.12, 0.88, 0.010), "sector": (0.03, 0.10, 0.87, 0.012), "single": (0.04, 0.06, 0.88, 0.015)}
    for g, (a, gm, b, ph) in dyn.items():
        pool = pools[f"grp:{g}"]
        pi = pool_pi(pool)
        vg, vc = float(np.mean(pool[:, 0] ** 2)), float(np.mean(pool[:, 1] ** 2))
        groups[g] = {"alpha": a, "gamma": gm, "beta": b, "phi": ph, "pi": pi, "rho": a + gm * pi + b,
                     "kappa0": 0.9, "kappa1": 0.15, "kappa0_lo": 0.9, "kappa1_lo": 0.15, "kappa_split": False,
                     "v_g": vg, "v_c": vc, "phi_g": vg / (vg + vc), "n_names": 0, "n_name_days": 0, "loglik": 0.0,
                     "se": {}, "pool": f"grp:{g}", "dynamics_from": g}
    pe = pools["earn:single"]
    doc = {"meta": {"spec": SPEC_VERSION, "model": MODEL_VERSION, "comparator": CMP_VERSION, "synthetic": True,
                    "fit_windows": {}, "written_utc": "2026-12-18T00:00:00Z", "code_git_sha": "synthetic",
                    "input_files": [], "seed": int(seed)},
           "groups": groups,
           "earnings": {"k": 2.4, "alphaE": 0.7, "se": {}, "n_reactions": 0, "v_c_E": float(np.mean(pe[:, 1] ** 2)),
                        "pool": "earn:single", "timing_counts": {}, "masked_name_years": 0},
           "underlyings": {"SPX": {"model_group": "broad", "dev_sessions": 8000, "enough_history": True,
                                   "w_own": 0.7, "own_pool": "own:SPX"},
                           "SOX": {"model_group": "sector", "dev_sessions": 6000, "enough_history": True,
                                   "w_own": 0.7, "own_pool": "own:SOX"},
                           "NVDA": {"model_group": "single", "dev_sessions": 4000, "enough_history": True,
                                    "w_own": 0.7, "own_pool": "own:NVDA"},
                           "INTC": {"model_group": "single", "dev_sessions": 4000, "enough_history": True,
                                    "w_own": 0.0, "own_pool": None}},
           "costs": {}, "timing": {}, "calibration": {"synthetic": True}}
    doc.update(default_doc_sections())
    doc["meta"]["pools_digest"] = pools_digest(pools)
    return params_from(doc, pools, synthetic=True)
