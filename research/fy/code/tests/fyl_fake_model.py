"""A deterministic stand-in for part A's fy_model and fy_scoring with the exact signatures and schemas of section 18.3
of research/fy/docs/LIVE_LETF.md. Used by part B's unit tests and by `fyl_ctl.py dry-run --model fake`.

The forecasts are arithmetic, not a model: closed forms of a driftless normal at the state's volatility, chosen only so
that every invariant of schema FC holds. The scoring functions follow the spec's definitions (they are what the runner
calls), and resolve_path follows the session order of section 6.8 (= letf_engine._find_exit).

    model    the fy_model namespace      scoring    the fy_scoring namespace
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import types
import zlib
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

SPEC_VERSION = "letf-live-1.0"
MODEL_VERSION = "fy-fc-1.0"
CMP_VERSION = "fy-cmp-1.0"
MODEL_GROUPS = ("broad", "sector", "single")
DATASET_GROUP_TO_MODEL = {"a_broad": "broad", "a_broad_other": "broad", "b_sector": "sector", "c_single": "single"}
PARAMS_JSON = "research/fy/results/fy_forecast_params_v1.json"
PARAMS_NPZ = "research/fy/results/fy_forecast_pools_v1.npz"
PARAMS_SHA = "research/fy/results/fy_forecast_params_v1.sha256"

U_COLUMNS = ("underlying_key", "model_group", "asof", "n_hist", "h", "q", "ss62", "sigma_c_d", "partial",
             "react_today", "react_k", "earn_status", "rf", "n_paths", "flags")
F_COLUMNS = ("ticker", "underlying_key", "L", "c", "cost_side_bps")
C_COLUMNS = ("k", "session", "d", "half_day")
E_COLUMNS = ("exit_id", "tp", "stop", "max_hold", "earn_cut", "headline", "in_S")
_OUT = ("p_tp", "p_stop", "p_time", "e_hold", "e_ret", "e_xlr", "r_q05", "r_q25", "r_q50", "r_q75", "r_q95", "p_ruin",
        "p_tp_gap", "p_ambig", "p_slip10", "e_overshoot", "tau_tp", "tau_stop", "sigma")
FC_COLUMNS = (("ticker", "underlying_key", "L", "exit_id", "tp", "stop", "max_hold", "earn_cut", "headline", "in_S",
               "hold_eff", "n_paths") + tuple(f"{o}_m" for o in _OUT) + tuple(f"{o}_c" for o in _OUT)
              + ("be_mu_m", "be_mu_c", "drag_vol_hold", "drag_carry_hold", "drag_hold", "hurdle_u_hold", "tp_u_move",
                 "stop_u_move", "model_flags"))
_INT_FC = ("L", "max_hold", "headline", "in_S", "hold_eff", "n_paths")
_STR_FC = ("ticker", "underlying_key", "exit_id", "earn_cut", "model_flags")


class ParamsError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Params:
    doc: dict
    pools: Mapping[str, np.ndarray]
    sha256: str
    model_version: str
    param_hash: str
    cmp_version: str
    synthetic: bool

    def underlying_info(self, key: str, model_group: str) -> dict:
        u = (self.doc.get("underlyings") or {}).get(key)
        if u and u.get("enough_history"):
            return {"model_group": u.get("model_group", model_group), "enough_history": True,
                    "params_src": "dev_own", "w_own": float(u.get("w_own", 0.0))}
        return {"model_group": model_group, "enough_history": False, "params_src": "dev_peers+trailing_vol",
                "w_own": 0.0}

    def scored_set(self) -> list[str]:
        return list(self.doc["exits"]["S"])

    def scoring(self) -> dict:
        return dict(self.doc["scoring"])

    def state_spec(self) -> dict:
        return dict(self.doc["state"])


def _canon(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def _doc(synthetic: bool, seed: int) -> dict:
    return {
        "meta": {"spec": SPEC_VERSION, "model": MODEL_VERSION, "comparator": CMP_VERSION, "synthetic": synthetic,
                 "seed": seed, "written_utc": "2026-12-18T00:00:00Z"},
        "groups": {g: {"alpha": 0.05, "gamma": 0.1, "beta": 0.85, "phi": 0.01, "phi_g": 0.2} for g in MODEL_GROUPS},
        "earnings": {"k": 2.0, "alphaE": 1.0},
        "underlyings": {"SPX": {"model_group": "broad", "enough_history": True, "w_own": 0.7},
                        "NDX": {"model_group": "broad", "enough_history": True, "w_own": 0.7}},
        "costs": {},
        "comparator": {"window": 63, "annualization": 252, "half_day_ratio": 3.5 / 6.5},
        "exits": {"S": ["tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30"], "headline": "tp20_s15_h30"},
        "simulation": {"n_live": 20000, "n_degrade": 10000, "n_dev": 4000, "cost_side_bps": 10,
                       "prob_floor": 1e-4, "informative_max": 0.98},
        "state": {"filter_window": 1260, "cmp_window": 63, "min_hist": 60, "short_hist": 500, "enough_dev": 1000},
        "scoring": {"primary": "logscore3", "secondary": ["brier3"], "selloff_ratio": 1.25, "selloff_base": 50,
                    "selloff_gap": 5, "merge_window": 30, "looks": [12, 18, 24, 36, 48], "c": 2.5, "harm": -2.5},
        "timing": {}, "calibration": {}}


def _params_from(doc: dict, pools: dict) -> Params:
    sha = hashlib.sha256(_canon(doc)).hexdigest()
    return Params(doc=doc, pools=pools, sha256=sha, model_version=f"{MODEL_VERSION}+p{sha[:8]}",
                  param_hash=sha[:16], cmp_version=CMP_VERSION, synthetic=bool(doc["meta"]["synthetic"]))


def make_test_params(seed: int = 0) -> Params:
    rng = np.random.default_rng([20261218, seed])
    return _params_from(_doc(True, seed), {"broad": rng.standard_normal((50, 2))})


def write_params(prefix, params: Params, synthetic: bool | None = None):
    """Test helper: write json/npz/sha files (the runner's start checks read them). Returns the three paths."""
    import io
    doc = dict(params.doc)
    if synthetic is not None:
        doc = json.loads(json.dumps(doc))
        doc["meta"]["synthetic"] = synthetic
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in params.pools.items()})
    npz = buf.getvalue()
    doc = json.loads(json.dumps(doc))
    doc["meta"]["npz_sha256"] = hashlib.sha256(npz).hexdigest()
    js = _canon(doc)
    paths = (f"{prefix}.json", f"{prefix}.npz", f"{prefix}.sha256")
    with open(paths[0], "wb") as f:
        f.write(js)
    with open(paths[1], "wb") as f:
        f.write(npz)
    with open(paths[2], "w") as f:
        f.write(hashlib.sha256(js).hexdigest() + "\n")
    return paths


def load_params(json_path=PARAMS_JSON, npz_path=PARAMS_NPZ, sha_path=PARAMS_SHA) -> Params:
    try:
        raw = open(json_path, "rb").read()
        doc = json.loads(raw)
        want = open(sha_path).read().strip()
        npz = open(npz_path, "rb").read()
    except (OSError, ValueError) as e:
        raise ParamsError(f"parameter files unreadable: {e}") from e
    sha = hashlib.sha256(_canon(doc)).hexdigest()
    if sha != want or hashlib.sha256(raw).hexdigest() != want:
        raise ParamsError("parameter file sha256 differs from the .sha256 file")
    if doc.get("meta", {}).get("npz_sha256") not in (None, hashlib.sha256(npz).hexdigest()):
        raise ParamsError("pool file sha256 differs from the one recorded")
    import io
    with np.load(io.BytesIO(npz)) as z:
        pools = {k: z[k] for k in z.files}
    return _params_from(doc, pools)


def exit_grid() -> pd.DataFrame:
    rows = []
    for tp in (None, 0.05, 0.10, 0.20, 0.30, 0.50):
        for st in (None, 0.15, 0.25):
            for h in (5, 10, 30):
                eid = f"tp{'none' if tp is None else int(round(tp * 100))}_s{'none' if st is None else int(round(st * 100))}_h{h}"
                rows.append((eid, np.nan if tp is None else tp, np.nan if st is None else st, h, "pre",
                             int(eid == "tp20_s15_h30"), int(eid in ("tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30"))))
    rows.append(("tp20_s15_h30_thru", 0.20, 0.15, 30, "thru", 0, 0))
    e = pd.DataFrame(rows, columns=list(E_COLUMNS))
    e["max_hold"] = e["max_hold"].astype(np.int64)
    e["headline"] = e["headline"].astype(np.int64)
    e["in_S"] = e["in_S"].astype(np.int64)
    return e


def reaction_sessions(report_date: str, timing: str, sessions: Sequence[str]) -> list[str]:
    ss = [str(pd.Timestamp(s).date()) for s in sessions]
    d = str(pd.Timestamp(report_date).date())
    later = [s for s in ss if s >= d]
    if not later:
        return []
    s0 = later[0]
    i = ss.index(s0)
    nxt = ss[i + 1] if i + 1 < len(ss) else None
    if s0 != d:                            # a report on a non-session: its first session reacts
        return [s0]
    if timing == "am":
        return [s0]
    if timing == "pm":
        return [nxt] if nxt else []
    return [s0] + ([nxt] if nxt else [])


def next_reaction(entry_session: str, reports: Sequence[tuple[str, str]], sessions: Sequence[str]
                  ) -> tuple[float, bool]:
    ss = [str(pd.Timestamp(s).date()) for s in sessions]
    e = str(pd.Timestamp(entry_session).date())
    if e not in ss:
        raise ValueError("entry session not in sessions")
    ie = ss.index(e)
    best, today = math.nan, False
    for date, timing in reports:
        for s in reaction_sessions(date, timing, ss):
            k = ss.index(s) - ie
            if k == 0:
                today = True
            elif 1 <= k <= 31 and (math.isnan(best) or k < best):
                best = float(k)
    return best, today


def filter_state(params: Params, underlying_key: str, model_group: str, R: np.ndarray, rfd: np.ndarray,
                 reaction: np.ndarray) -> dict:
    R = np.asarray(R, float)
    if len(R) > 1260 or len(R) < 60 or len(rfd) != len(R) or len(reaction) != len(R):
        raise ValueError(f"filter_state: {len(R)} returns (60..1260, same lengths)")
    m = ~np.asarray(reaction, bool)
    x = R[m]
    info = params.underlying_info(underlying_key, model_group)
    q = float(np.mean(x ** 2))
    h = float(0.94 * np.mean(x[-60:] ** 2) + 0.06 * q)
    ss62 = float(np.sum(R[-62:] ** 2))
    flags = [] if info["enough_history"] else ["params_peers"]
    if len(R) < 500:
        flags.append("short_history")
    return {"h": h, "q": q, "ss62": ss62, "sigma_c_d": float(np.sqrt(np.sum(R[-63:] ** 2) / min(63, len(R)))),
            "n_used": int(m.sum()), "params_src": info["params_src"],
            "start_rule": "first60" if info["enough_history"] else "trailing252", "flags": ";".join(flags)}


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _engine(L, sd, tp, st, hold, rf, c, d_sum):
    """Closed-form-ish numbers for one fund, exit and engine (sd: the underlying's daily sd)."""
    out = dict.fromkeys(_OUT, np.nan)
    s = abs(L) * sd * math.sqrt(max(hold, 1))
    p_tp = 0.0 if tp is None else min(0.9, 2.0 * (1.0 - _phi(math.log1p(tp) / max(s, 1e-9))))
    p_st = 0.0 if st is None else min(0.9, 2.0 * _phi(math.log1p(-st) / max(s, 1e-9)))
    tot = p_tp + p_st
    if tot > 0.98:
        p_tp, p_st = p_tp * 0.98 / tot, p_st * 0.98 / tot
    out["p_tp"], out["p_stop"] = float(p_tp), float(p_st)
    out["p_time"] = 1.0 - out["p_tp"] - out["p_stop"]
    out["e_hold"] = float(hold * (1.0 - 0.5 * (p_tp + p_st)))
    carry = ((L - 1) * rf + c) * d_sum
    out["e_ret"] = float(-carry)
    out["e_xlr"] = float(-carry - 0.5 * s * s - rf * d_sum)
    for q, z in (("r_q05", -1.6449), ("r_q25", -0.6745), ("r_q50", 0.0), ("r_q75", 0.6745), ("r_q95", 1.6449)):
        lo = -1.0 if st is None else -st - 0.05
        hi = math.inf if tp is None else tp
        out[q] = float(min(max(math.expm1(z * s) - carry, lo), hi))
    out["p_ruin"] = 0.0
    out["p_tp_gap"] = 0.1 * p_tp
    out["p_ambig"] = 0.01 * p_st
    out["p_slip10"] = np.nan if st is None else 0.05 * p_st
    out["e_overshoot"] = np.nan if (st is None or p_st == 0) else 0.02
    out["tau_tp"] = np.nan if p_tp == 0 else float(max(1, hold // 2))
    out["tau_stop"] = np.nan if p_st == 0 else float(max(1, hold // 2))
    out["sigma"] = float(sd * math.sqrt(252.0))
    return out


def forecast(params: Params, ustate: pd.DataFrame, funds: pd.DataFrame, calendar: pd.DataFrame, *,
             run_kind: str, entry_session: str, exits: pd.DataFrame | None = None, workers: int = 4,
             mu: float = 0.0) -> pd.DataFrame:
    if mu != 0.0:
        raise ValueError("mu must be 0.0 in v1")
    if run_kind not in ("am", "pm", "dev"):
        raise ValueError(run_kind)
    exits = exit_grid() if exits is None else exits
    if list(calendar.columns) != list(C_COLUMNS) or len(calendar) != 31:
        raise ValueError("calendar must be schema C with 31 rows")
    if str(calendar["session"].iloc[0]) != str(pd.Timestamp(entry_session).date()):
        raise ValueError("calendar k = 0 must be the entry session")
    U = ustate.set_index("underlying_key")
    rows = []
    for f in funds.itertuples(index=False):
        u = U.loc[f.underlying_key]
        group = u["model_group"]
        L, c = int(f.L), float(f.c)
        rf = float(u["rf"])
        fail = "FAIL" in str(f.underlying_key)
        too_new = int(u["n_hist"]) < 60                    # the real model's min_hist rule (no_forecast:too_new)
        part = float(u["partial"]) if run_kind == "pm" and np.isfinite(u["partial"]) else 0.0
        sd_m = math.sqrt(max(float(u["h"]), 1e-12) * (1.0 if run_kind != "pm" else 0.9) + (0.1 * part * part
                                                                                              if run_kind == "pm" else 0.0))
        sd_c = (math.sqrt((float(u["ss62"]) + part * part) / 63.0) if run_kind == "pm" else float(u["sigma_c_d"]))
        uflags = [x for x in str(u["flags"] or "").split(";") if x in ("params_peers", "short_history")]
        for e in exits.itertuples(index=False):
            if e.earn_cut == "thru" and group != "single":
                continue
            tp = None if not np.isfinite(e.tp) else float(e.tp)
            st = None if not np.isfinite(e.stop) else float(e.stop)
            hold = int(e.max_hold)
            flags = list(uflags)
            if group == "single" and e.earn_cut == "pre" and np.isfinite(u["react_k"]):
                hold = int(min(hold, int(u["react_k"]) - 1))
            if group == "single" and str(u["earn_status"]) == "none_found":
                flags.append("earn_unknown")
            if int(u["n_paths"]) == 10000:
                flags.append("n_10k")
            rec = {"ticker": f.ticker, "underlying_key": f.underlying_key, "L": L, "exit_id": e.exit_id,
                   "tp": e.tp, "stop": e.stop, "max_hold": int(e.max_hold), "earn_cut": e.earn_cut,
                   "headline": int(e.headline), "in_S": int(e.in_S), "hold_eff": hold, "n_paths": int(u["n_paths"])}
            d_sum = float(calendar["d"].iloc[1:hold + 1].sum()) if hold > 0 else 0.0
            if hold == 0 or fail or too_new:
                for o in _OUT:
                    rec[f"{o}_m"] = np.nan
                    rec[f"{o}_c"] = np.nan
                for k in ("be_mu_m", "be_mu_c", "drag_vol_hold", "drag_carry_hold", "drag_hold", "hurdle_u_hold",
                          "tp_u_move", "stop_u_move"):
                    rec[k] = np.nan
                if hold == 0:
                    flags.insert(0, "earn_block")
                if fail or too_new:
                    flags.append("no_forecast:" + ("too_new" if too_new else "RuntimeError"))
            else:
                for eng, sd in (("m", sd_m), ("c", sd_c)):
                    for o, v in _engine(L, sd, tp, st, hold, rf, c, d_sum).items():
                        rec[f"{o}_{eng}"] = v
                sig_m, sig_c = sd_m * math.sqrt(252), sd_c * math.sqrt(252)
                rec["be_mu_m"] = (c + L * L * sig_m ** 2 / 2) / L
                rec["be_mu_c"] = (c + L * L * sig_c ** 2 / 2) / L
                rec["drag_vol_hold"] = (L * L - L) * sig_m ** 2 / 2 * hold / 252
                rec["drag_carry_hold"] = ((L - 1) * rf + c) * d_sum
                rec["drag_hold"] = rec["drag_vol_hold"] + rec["drag_carry_hold"]
                rec["hurdle_u_hold"] = (rec["drag_hold"] + rf * d_sum) / L
                rec["tp_u_move"] = np.nan if tp is None else math.expm1((math.log1p(tp) + rec["drag_hold"]) / L)
                rec["stop_u_move"] = np.nan if st is None else math.expm1((math.log1p(-st) + rec["drag_hold"]) / L)
            rec["model_flags"] = ";".join(dict.fromkeys(flags))
            rows.append(rec)
    fc = pd.DataFrame(rows, columns=list(FC_COLUMNS))
    for col in FC_COLUMNS:
        if col in _INT_FC:
            fc[col] = fc[col].astype(np.int64)
        elif col in _STR_FC:
            fc[col] = fc[col].astype(object)
        else:
            fc[col] = fc[col].astype(np.float64)
    return fc


def check_forecast_frame(fc: pd.DataFrame, funds: pd.DataFrame, exits: pd.DataFrame) -> None:
    if list(fc.columns) != list(FC_COLUMNS):
        raise ValueError("FC columns differ from schema FC")
    if not isinstance(fc.index, pd.RangeIndex) or fc.index.start != 0:
        raise ValueError("FC must have a plain RangeIndex")
    for col in FC_COLUMNS:
        if col not in _INT_FC and col not in _STR_FC and fc[col].dtype != np.float64:
            raise ValueError(f"{col} is not float64")
    if not set(fc["ticker"]) <= set(funds["ticker"]):
        raise ValueError("FC has a ticker outside funds")
    if not set(fc["exit_id"]) <= set(exits["exit_id"]):
        raise ValueError("FC has an exit outside the grid")
    ok = fc["p_tp_m"].notna()
    for eng in ("m", "c"):
        s = fc.loc[ok, f"p_tp_{eng}"] + fc.loc[ok, f"p_stop_{eng}"] + fc.loc[ok, f"p_time_{eng}"]
        if (np.abs(s - 1.0) > 1e-9).any():
            raise ValueError("probabilities do not sum to 1")
        if (fc.loc[ok & fc["tp"].isna(), f"p_tp_{eng}"] != 0).any():
            raise ValueError("p_tp must be 0 without a take-profit")
        if (fc.loc[ok & fc["stop"].isna(), f"p_stop_{eng}"] != 0).any():
            raise ValueError("p_stop must be 0 without a stop")
    if (fc["hold_eff"] > fc["max_hold"]).any():
        raise ValueError("hold_eff > max_hold")
    blk = fc["hold_eff"] == 0
    if blk.any() and (fc.loc[blk, "p_tp_m"].notna().any() or
                      not fc.loc[blk, "model_flags"].str.contains("earn_block").all()):
        raise ValueError("hold_eff = 0 rows need NaN forecasts and earn_block")


# --------------------------------------------------------------------------- the fy_scoring stand-in

FLOOR = 1e-4
INFORMATIVE_MAX = 0.98
CATEGORIES = ("TP", "STOP", "TIME")
_TOL = 1e-9


def floor_renorm(P: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
    P = np.asarray(P, float).copy()
    A = np.ones_like(P, bool) if active is None else np.asarray(active, bool)
    Q = np.where(A, np.maximum(P, FLOOR), 0.0)
    return Q / Q.sum(axis=1, keepdims=True)


def informative(Pm: np.ndarray, Pc: np.ndarray, thresh: float = INFORMATIVE_MAX) -> np.ndarray:
    M = (np.asarray(Pm, float) + np.asarray(Pc, float)) / 2.0
    return M.max(axis=1) <= thresh


def row_scores(Pm: np.ndarray, Pc: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    Pm, Pc, y = np.asarray(Pm, float), np.asarray(Pc, float), np.asarray(y, int)
    i = np.arange(len(y))
    onehot = np.zeros_like(Pm)
    onehot[i, y] = 1.0
    ls_m, ls_c = np.log(Pm[i, y]), np.log(Pc[i, y])
    return pd.DataFrame({"ls_m": ls_m, "ls_c": ls_c, "d": ls_m - ls_c,
                         "brier_m": ((Pm - onehot) ** 2).sum(1), "brier_c": ((Pc - onehot) ** 2).sum(1)})


def run_score(rows: pd.DataFrame) -> dict:
    """Equal weight per pair over the informative rows with a finite d (11.2); Brier on the same rows."""
    inf = rows[rows["informative"].astype(bool)]
    inf = inf[np.isfinite(inf["d"].to_numpy(dtype=float))]
    keys = ("d_run", "model_mean", "comp_mean", "brier_d_run", "brier_model_mean", "brier_comp_mean")
    out = dict.fromkeys(keys, np.nan)
    if not inf.empty:
        g = inf.assign(bd=inf["brier_m"] - inf["brier_c"]).groupby("pair_id")[
            ["d", "ls_m", "ls_c", "bd", "brier_m", "brier_c"]].mean()
        out = {"d_run": float(g["d"].mean()), "model_mean": float(g["ls_m"].mean()),
               "comp_mean": float(g["ls_c"].mean()), "brier_d_run": float(g["bd"].mean()),
               "brier_model_mean": float(g["brier_m"].mean()), "brier_comp_mean": float(g["brier_c"].mean())}
    out["n_informative"] = int(len(inf))
    out["n_pairs"] = int(inf["pair_id"].nunique()) if not inf.empty else 0
    return out


def resolve_path(fund_open, fund_high, fund_low, fund_close, entry_close: float, tp: float | None,
                 stop: float | None, hold_eff: int) -> dict:
    O, H, C = (np.asarray(x, float) for x in (fund_open, fund_high, fund_close))
    tp = None if tp is None or not np.isfinite(tp) else float(tp)
    stop = None if stop is None or not np.isfinite(stop) else float(stop)
    lim = entry_close * (1 + tp) if tp is not None else math.inf
    stl = entry_close * (1 - stop) if stop is not None else -math.inf
    n = min(len(C), int(hold_eff))
    for j in range(n):
        o, h, c = O[j], H[j], C[j]
        if np.isfinite(o) and o > 0 and o >= lim * (1 - _TOL):
            return {"category": "TP", "exit_k": j + 1, "ambiguous": False, "tp_gap": True, "ruin": False}
        hit = bool(np.isfinite(h) and h >= lim * (1 - _TOL))
        if np.isfinite(c) and c <= 0:
            return {"category": "STOP" if stop is not None else "TIME", "exit_k": j + 1, "ambiguous": hit,
                    "tp_gap": False, "ruin": True}
        if np.isfinite(c) and c <= stl * (1 + _TOL):
            return {"category": "STOP", "exit_k": j + 1, "ambiguous": hit, "tp_gap": False, "ruin": False}
        if hit:
            return {"category": "TP", "exit_k": j + 1, "ambiguous": False, "tp_gap": False, "ruin": False}
    if n >= int(hold_eff):
        return {"category": "TIME", "exit_k": int(hold_eff), "ambiguous": False, "tp_gap": False, "ruin": False}
    return {"category": "PENDING", "exit_k": None, "ambiguous": False, "tp_gap": False, "ruin": False}


def selloff_days(vix: pd.Series, ratio=1.25, base=50, gap=5) -> tuple[list, list]:
    v = vix.dropna()
    b = v.rolling(base).mean().shift(1)
    days = list(v.index[(v >= ratio * b).to_numpy()])
    pos = {d: i for i, d in enumerate(v.index)}
    eps, last = [], None
    for d in days:
        if last is None or pos[d] - pos[last] > gap:
            eps.append(d)
        last = d
    return days, eps


def clusters(episode_starts: Sequence, sessions: Sequence, window: int = 30) -> pd.DataFrame:
    pos = {str(pd.Timestamp(s).date()): i for i, s in enumerate(sessions)}
    rows, cur, first = [], None, None
    for e in sorted(str(pd.Timestamp(x).date()) for x in episode_starts):
        if cur is None or pos[e] - pos[first] > window:
            cur = (rows[-1][0] + 1) if rows else 1
            first = e
            rows.append([cur, e, [e]])
        else:
            rows[-1][2].append(e)
    return pd.DataFrame([(c, f, ";".join(es)) for c, f, es in rows],
                        columns=["cluster_id", "first_day", "episode_starts"])


def promotion_stat(d: np.ndarray) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    t = mean / (sd / math.sqrt(n))
    i = int(np.argmax(np.abs(d - mean)))
    r = np.delete(d, i)
    t_loo = float(r.mean() / (r.std(ddof=1) / math.sqrt(len(r))))
    return {"n": n, "mean": mean, "sd": sd, "t": float(t), "i_star": i, "t_loo": t_loo}


def look_decision(stat: dict, looks=(12, 18, 24, 36, 48), c=2.5, harm=-2.5) -> str:
    n = stat["n"]
    if n not in looks:
        return "ended" if n > max(looks) else "not_a_look"
    if stat["t"] <= harm:
        return "harm_stop"
    if stat["mean"] > 0 and stat["t"] >= c and stat["t_loo"] >= c:
        return "promote"
    return "ended" if n == max(looks) else "continue"


def false_promotion_sim(n_rep: int, seed: int = 20261218) -> float:
    return 0.027


def _ns(name: str, names: Sequence[str]) -> types.ModuleType:
    m = types.ModuleType(name)
    g = globals()
    for n in names:
        setattr(m, n, g[n])
    return m


model = _ns("fy_model_fake", ["SPEC_VERSION", "MODEL_VERSION", "CMP_VERSION", "MODEL_GROUPS", "DATASET_GROUP_TO_MODEL",
                              "PARAMS_JSON", "PARAMS_NPZ", "PARAMS_SHA", "ParamsError", "Params", "load_params",
                              "make_test_params", "exit_grid", "reaction_sessions", "next_reaction", "filter_state",
                              "forecast", "U_COLUMNS", "F_COLUMNS", "C_COLUMNS", "E_COLUMNS", "FC_COLUMNS",
                              "check_forecast_frame", "write_params"])
scoring = _ns("fy_scoring_fake", ["FLOOR", "INFORMATIVE_MAX", "CATEGORIES", "floor_renorm", "informative", "row_scores",
                                  "run_score", "resolve_path", "selloff_days", "clusters", "promotion_stat",
                                  "look_decision", "false_promotion_sim"])
model.FAKE = True
scoring.FAKE = True
_ = zlib
