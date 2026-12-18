"""fy_calib: the DEV calibration study and the gates of LIVE_LETF section 17 (part A).

The model `fy-fc-1.0` (fitted through 2006-12-29 by fy_fit) and the comparator `fy-cmp-1.0` forecast the exit
categories of synthetic DEV leveraged funds from origins 2007-01-03 .. 2018-12-31 (every 5th session plus the first
day of every DEV selloff episode); outcomes come from fy_scoring.resolve_path on the synthetic funds' bars. Everything
is DEV (on or before 2018-12-31) and read through letf_data's guarded loaders. Research only: no order is placed,
changed, reviewed or cancelled, and nothing here evaluates a trading rule after 2018.

CLI (/home/user/.venv-edge/bin/python -I -B research/fy/code/fy_calib.py ...):
  run [--every 5] [--workers 4] [--max-origins N]   the study (rows under data/raw/letf/fy_calib/), gates G1-G2,
                                                     the tables; writes fy_calib_v1.json and fy_calib_v1_tables.csv
  gates                                             G0 (the part-A tests), G3 and G4 on the calibration parameters,
                                                     G5 on them, G1-G2 from the stored rows; updates fy_calib_v1.json
  freeze                                            refuses unless G0, G1 and G2 passed; the final fit through
                                                     2018-12-31, G0/G3/G4/G5 on it, then fy_forecast_params_v1.*

Declared choices:
- the synthetic fund is letf_data.synth_path on the underlying's DEV bars from the origin's close (base 1), carry with
  the pair's c and the session's DEV rate; an intraday breach of the zero floor ends the fund at 0 that session (the
  model's and letf_engine.fund_path's intraday ruin); sessions missing from the underlying carry the level;
- the state at an origin e: fy_model.filter_state on the underlying's last <= 1,260 returns through e - 1 (its own
  sessions), then the full return of e as the pm's partial (run_kind "dev");
- the forecasts hold rf at the origin's rate over the hold (as live), and the realized xlr's cash leg uses that rate;
  the synthetic fund itself accrues each session's DEV rate (the path a real fund would have had); d from the master
  calendar; every session a full day;
- G1's standard errors: se_b (iid) and se_b_cluster / se_cluster (CR1, clustered on blocks of 13 consecutive origin
  dates); the verdict compares the point estimates with the bounds, as 17.2 writes it;
- reaction sessions and the earnings cut from fy_earnings_dev.csv as live (earn_status "confirmed" for single names);
- RV21 terciles: each underlying's own DEV RV21 history through 2006-12-29 (at least 252 values), else its group's
  pooled cuts.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fy_fit as FF  # noqa: E402
import fy_model as M  # noqa: E402
import fy_scoring as SC  # noqa: E402
import letf_data as LD  # noqa: E402

sys.dont_write_bytecode = True

ROOT = HERE.parents[2]
RESULTS = HERE.parent / "results"
CALIB_JSON = RESULTS / "fy_calib_params.json"
CALIB_NPZ = RESULTS / "fy_calib_params.npz"
CALIB_SHA = RESULTS / "fy_calib_params.sha256"
OUT_JSON = RESULTS / "fy_calib_v1.json"
OUT_TABLES = RESULTS / "fy_calib_v1_tables.csv"
RV_CUTS_CSV = RESULTS / "theory_letf_s9_rv_trend_cuts.csv"
ROWS_DIR = ROOT / "data" / "raw" / "letf" / "fy_calib"
PY_TESTS = ROOT / ".venv" / "bin" / "python"

STUDY_START = "2007-01-03"
DEV_END = "2018-12-31"
CUTS_THROUGH = "2006-12-29"
EVERY = 5
EVERY_FALLBACK = 10
N_DEV = M.N_DEV
MIN_BEFORE = 252
VIX_CUTS = (14.79, 20.74)
G1_SLOPE = (0.80, 1.25)
COV50 = (0.45, 0.55)
COV90 = (0.86, 0.94)
G2_MIN = -2.0
BLOCK = 13
N_BOOT = 2000
G2_SEED = (20261211, 20070103)
G3_LIMIT = 360.0
G3_N = M.N_LIVE
G3_UNDERLYINGS, G3_SINGLE, G3_FUNDS = 70, 59, 123
HOLDS = M.HOLDS
COST_FACTOR = (1.0 - M.COST_SIDE_BPS / 1e4) / (1.0 + M.COST_SIDE_BPS / 1e4)
CAT = {"TP": 0, "STOP": 1, "TIME": 2, "PENDING": -1}
SCORER_NOTE = "per-row scores as 11.1; d per origin = mean over pairs of the pair's mean d over its informative S rows"


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------ study inputs

def master_sessions() -> pd.DatetimeIndex:
    """DEV sessions = ^GSPC bar dates through 2018-12-31 (guarded)."""
    b = LD.load_bars("^GSPC", end=DEV_END)
    return pd.DatetimeIndex(b["date"]).normalize()


def vix_series(sessions: pd.DatetimeIndex) -> pd.Series:
    v = LD.load_vix(end=DEV_END)
    s = pd.Series(v["vix"].to_numpy(dtype=float), index=pd.DatetimeIndex(v["date"]).normalize()).dropna()
    return s[s.index.isin(sessions)]


def origins(sessions: pd.DatetimeIndex, vix: pd.Series, every: int = EVERY) -> tuple[list, list, int]:
    """(origins, selloff episode starts used, index of the last allowed origin): every `every`-th session from
    2007-01-03 whose 30-session window ends on or before 2018-12-31, plus the first day of every DEV selloff episode
    in that span."""
    ss = list(sessions)
    i0 = int(sessions.searchsorted(pd.Timestamp(STUDY_START)))
    last = len(ss) - 1 - M.MAX_K
    base = [ss[i] for i in range(i0, last + 1, every)]
    _days, eps = SC.selloff_days(vix)
    lo, hi = ss[i0], ss[last]
    ep = [pd.Timestamp(e) for e in eps if lo <= pd.Timestamp(e) <= hi]
    allo = sorted(set(base) | set(ep))
    return allo, ep, last


class KeyData:
    """One underlying's full DEV arrays (its own sessions) for states, outcomes and covariates."""

    def __init__(self, key: str, group: str, rates: pd.DataFrame, reports: dict, earn_names: set,
                 masks: dict):
        fr = LD.load_underlying(key, end=DEV_END)
        if len(fr) == 0:
            raise FF.FitError(f"{key}: no DEV rows")
        self.key, self.group = key, group
        self.dates = pd.DatetimeIndex(fr["date"]).normalize()
        self.iso = [str(t.date()) for t in self.dates]
        self.pos = {t: i for i, t in enumerate(self.dates)}
        r_u = fr["r_u"].to_numpy(dtype=float)
        self.r_u = r_u
        self.R = np.where(np.isfinite(r_u) & (r_u > -1), np.log1p(np.where(r_u > -1, r_u, 0.0)), np.nan)
        self.xo, self.xh, self.xl = (fr[c].to_numpy(dtype=float) for c in ("xo", "xh", "xl"))
        self.rf = LD.rf_on(self.dates, rates)
        self.d = LD.accrual_master(self.dates)
        self.rfd = np.nan_to_num(self.rf * self.d, nan=0.0)
        self.react = np.zeros(len(self.dates), dtype=bool)
        self.reports = []
        self.masked_years = set()
        if group == "single":
            self.reports = list(reports.get(key, []))
            for rd, tm in self.reports:
                for c in M.reaction_sessions(rd, tm, self.iso):
                    self.react[_bisect(self.iso, c)] = True
            self.masked_years = set(masks.get(key, set()))
            self.earn_status = "confirmed" if key in earn_names else "none_found"
        else:
            self.earn_status = M.NOT_SINGLE
        r2 = pd.Series(self.R * self.R, index=self.dates)
        self.rv21 = np.sqrt(r2.rolling(21, min_periods=21).mean() * M.ANN).to_numpy()


def _bisect(iso: list, s: str) -> int:
    import bisect
    i = bisect.bisect_left(iso, s)
    if i >= len(iso) or iso[i] != s:
        raise KeyError(s)
    return i


def rv_cuts(data: dict) -> dict:
    """Tercile cuts of RV21 per underlying from its DEV history through 2006-12-29 (>= 252 values), else the group's
    pooled cuts."""
    cut_t = pd.Timestamp(CUTS_THROUGH)
    pooled: dict = {}
    own = {}
    for k, kd in data.items():
        sel = (kd.dates <= cut_t) & np.isfinite(kd.rv21)
        v = kd.rv21[sel]
        pooled.setdefault(kd.group, []).append(v)
        if len(v) >= 252:
            own[k] = (float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3)), "own")
    gcut = {g: (float(np.quantile(np.concatenate(v), 1 / 3)), float(np.quantile(np.concatenate(v), 2 / 3)), "group")
            for g, v in pooled.items() if sum(len(x) for x in v) > 0}
    return {k: own.get(k, gcut.get(kd.group, (math.nan, math.nan, "none"))) for k, kd in data.items()}


def pairs_table(keys: dict) -> pd.DataFrame:
    c = pd.read_csv(FF.COSTS_CSV)
    c = c[c["group"].isin(FF.DATASET_GROUPS) & c["L"].isin([-3, -2, 2, 3])].copy()
    c["model_group"] = c["group"].map(M.DATASET_GROUP_TO_MODEL)
    c = c[c["underlying"].isin(list(keys))]
    return c[["file", "underlying", "L", "model_group", "cost"]].rename(columns={"file": "ticker", "cost": "c"}) \
        .sort_values(["underlying", "L"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------- one origin (worker)

_W: dict = {}


def _init_worker(params_paths: tuple, keys: dict, every_sessions: list) -> None:
    sys.dont_write_bytecode = True
    _W["params"] = M.load_params(*params_paths)
    rates = LD.load_rates(end=DEV_END)
    reports = FF.load_reports()
    masks, earn_names = FF.load_masks()
    data = {}
    for k, g in keys.items():
        try:
            data[k] = KeyData(k, g, rates, reports, earn_names, masks)
        except (FileNotFoundError, FF.FitError):
            continue
    _W["data"] = data
    _W["cuts"] = rv_cuts(data)
    _W["pairs"] = pairs_table({k: keys[k] for k in data})
    ms = pd.DatetimeIndex(every_sessions)
    _W["master"] = ms
    _W["master_d"] = LD.accrual_master(ms)
    vix = vix_series(ms)
    _W["vix"] = vix
    _W["rates"] = rates


def _fund_bars(kd: KeyData, sess: pd.DatetimeIndex, d: np.ndarray, L: int, c: float) -> dict:
    idx = [kd.pos.get(t) for t in sess]
    take = lambda a: np.array([a[i] if i is not None else np.nan for i in idx], dtype=float)  # noqa: E731
    r_u, xo, xh, xl = take(kd.r_u), take(kd.xo), take(kd.xh), take(kd.xl)
    rf = take(kd.rf)
    rf = pd.Series(rf).ffill().bfill().to_numpy()
    sp = LD.synth_path(sess, r_u, float(L), float(c), rf, xo, xh, xl, base=1.0, d=d)
    O, H, Lo, C = (sp[k].to_numpy(dtype=float).copy() for k in ("open", "high", "low", "close"))
    br = sp["breach_intraday"].to_numpy(dtype=bool)
    if br[1:].any():                                          # intraday ruin ends the fund (fund_path semantics)
        j = 1 + int(np.argmax(br[1:]))
        C[j:] = 0.0
        Lo[j:] = 0.0
        O[j + 1:] = 0.0
        H[j + 1:] = 0.0
    return {"O": O, "H": H, "L": Lo, "C": C}


def process_origin(e) -> dict:
    """Forecast and resolve every qualifying pair at origin e; returns the rows and a summary."""
    t0 = time.time()
    P = _W["params"]
    data, pairs, ms = _W["data"], _W["pairs"], _W["master"]
    e = pd.Timestamp(e)
    ie = int(ms.searchsorted(e))
    sess = ms[ie: ie + M.MAX_K + 1]
    d = _W["master_d"][ie: ie + M.MAX_K + 1]
    e_iso = str(e.date())
    cal = pd.DataFrame({"k": np.arange(M.MAX_K + 1, dtype=np.int64), "session": [str(t.date()) for t in sess],
                        "d": d.astype(float), "half_day": np.zeros(M.MAX_K + 1, dtype=bool)})
    vix_e = float(_W["vix"].get(e, np.nan))
    U, skipped = [], {}
    for k, kd in data.items():
        ke = kd.pos.get(e)
        if ke is None:
            skipped[k] = "not_traded_on_e"
            continue
        if ke < MIN_BEFORE:
            skipped[k] = "short"
            continue
        partial = kd.R[ke]
        if not math.isfinite(partial):
            skipped[k] = "no_partial"
            continue
        lo = max(0, ke - M.FILTER_WINDOW)
        try:
            st = M.filter_state(P, k, kd.group, kd.R[lo:ke], kd.rfd[lo:ke], kd.react[lo:ke])
        except ValueError:
            skipped[k] = "state"
            continue
        if kd.group == "single":
            win = kd.iso[max(0, ke - 5): ke + 45]
            reps = [(rd, tm) for rd, tm in kd.reports if win[0] <= rd <= win[-1]]
            rk, rt = M.next_reaction(e_iso, reps, win)
        else:
            rk, rt = float("nan"), False
        U.append({"underlying_key": k, "model_group": kd.group, "asof": kd.iso[ke - 1], "n_hist": int(ke - lo),
                  "h": st["h"], "q": st["q"], "ss62": st["ss62"], "sigma_c_d": st["sigma_c_d"], "partial": partial,
                  "react_today": bool(rt), "react_k": rk, "earn_status": kd.earn_status, "rf": float(kd.rf[ke]),
                  "n_paths": N_DEV, "flags": ""})
    if not U:
        return {"origin": e_iso, "rows": None, "summary": {"origin": e_iso, "n_underlyings": 0, "skipped": skipped}}
    ustate = pd.DataFrame(U)
    F = pairs[pairs["underlying"].isin(ustate["underlying_key"])]
    funds = pd.DataFrame({"ticker": F["ticker"].astype(str).to_numpy(), "underlying_key": F["underlying"].astype(str)
                          .to_numpy(), "L": F["L"].astype(np.int64).to_numpy(), "c": F["c"].astype(float).to_numpy(),
                          "cost_side_bps": np.full(len(F), M.COST_SIDE_BPS)})
    ustate = ustate[ustate["underlying_key"].isin(funds["underlying_key"])].reset_index(drop=True)
    fc = M.forecast(P, ustate, funds, cal, run_kind="dev", entry_session=e_iso, workers=1)
    M.check_forecast_frame(fc, funds, M.exit_grid())
    # outcomes
    cat = np.full(len(fc), -2, dtype=np.int64)
    exit_k = np.full(len(fc), -1, dtype=np.int64)
    amb = np.zeros(len(fc), dtype=bool)
    gap = np.zeros(len(fc), dtype=bool)
    ruin = np.zeros(len(fc), dtype=bool)
    R_hold = np.full(len(fc), np.nan)
    xlr_hold = np.full(len(fc), np.nan)
    urow = {r["underlying_key"]: r for r in U}
    bars_cache = {}
    tick = fc["ticker"].to_numpy()
    tpv, stv = fc["tp"].to_numpy(dtype=float), fc["stop"].to_numpy(dtype=float)
    he = fc["hold_eff"].to_numpy(dtype=np.int64)
    flags = fc["model_flags"].to_numpy()
    fmap = {r.ticker: r for r in funds.itertuples(index=False)}
    for i in range(len(fc)):
        if he[i] <= 0 or "no_forecast" in flags[i]:
            continue
        t = tick[i]
        f = fmap[t]
        if t not in bars_cache:
            bars_cache[t] = _fund_bars(data[f.underlying_key], sess, d, int(f.L), float(f.c))
        b = bars_cache[t]
        res = SC.resolve_path(b["O"][1:], b["H"][1:], b["L"][1:], b["C"][1:], 1.0,
                              None if not math.isfinite(tpv[i]) else tpv[i],
                              None if not math.isfinite(stv[i]) else stv[i], int(he[i]))
        cat[i] = CAT[res["category"]]
        if res["exit_k"] is not None:
            exit_k[i] = int(res["exit_k"])
        amb[i], gap[i], ruin[i] = res["ambiguous"], res["tp_gap"], res["ruin"]
        if not math.isfinite(tpv[i]) and not math.isfinite(stv[i]) and res["category"] == "TIME":
            k = int(res["exit_k"])
            Rr = float(b["C"][k]) * COST_FACTOR - 1.0
            R_hold[i] = Rr
            rf_e = float(urow[f.underlying_key]["rf"])
            xlr_hold[i] = math.log(max(1.0 + Rr, 1e-4)) - float(np.sum(np.log1p(rf_e * d[1:k + 1])))
    rows = fc[["ticker", "underlying_key", "L", "exit_id", "tp", "stop", "max_hold", "earn_cut", "in_S", "hold_eff",
               "model_flags", "p_tp_m", "p_stop_m", "p_time_m", "p_tp_c", "p_stop_c", "p_time_c",
               "r_q05_m", "r_q25_m", "r_q50_m", "r_q75_m", "r_q95_m", "r_q05_c", "r_q25_c", "r_q50_c", "r_q75_c",
               "r_q95_c", "e_ret_m", "e_ret_c", "e_xlr_m", "e_xlr_c", "sigma_m", "sigma_c"]].copy()
    rows.insert(0, "origin", e_iso)
    grp = {r["underlying_key"]: r["model_group"] for r in U}
    rows["model_group"] = rows["underlying_key"].map(grp)
    rows["cat"], rows["exit_k"], rows["ambiguous"], rows["tp_gap"], rows["ruin"] = cat, exit_k, amb, gap, ruin
    rows["R_hold"], rows["xlr_hold"] = R_hold, xlr_hold
    rows["vix"] = vix_e
    rk = {r["underlying_key"]: r["react_k"] for r in U}
    rt = {r["underlying_key"]: r["react_today"] for r in U}
    rows["react_k"] = rows["underlying_key"].map(rk).astype(float)
    rows["react_today"] = rows["underlying_key"].map(rt).astype(bool)
    rv = {}
    rvt = {}
    for k in ustate["underlying_key"]:
        kd = data[k]
        v = float(kd.rv21[kd.pos[e]])
        lo_c, hi_c, _src = _W["cuts"][k]
        rv[k] = v
        rvt[k] = (np.nan if not (math.isfinite(v) and math.isfinite(lo_c)) else (0 if v <= lo_c else (1 if v <= hi_c
                                                                                                      else 2)))
    rows["rv21"] = rows["underlying_key"].map(rv).astype(float)
    rows["rv21_tercile"] = rows["underlying_key"].map(rvt).astype(float)
    my = {k: (e.year in data[k].masked_years) for k in ustate["underlying_key"]}
    rows["masked_year"] = rows["underlying_key"].map(my).astype(bool)
    # S-row scores
    sc_cols = {c: np.full(len(rows), np.nan) for c in ("ls_m", "ls_c", "d", "brier_m", "brier_c")}
    inf = np.zeros(len(rows), dtype=bool)
    s_ok = (rows["in_S"].to_numpy() == 1) & (cat >= 0)
    if s_ok.any():
        idx = np.flatnonzero(s_ok)
        Pm = rows[["p_tp_m", "p_stop_m", "p_time_m"]].to_numpy(dtype=float)[idx]
        Pc = rows[["p_tp_c", "p_stop_c", "p_time_c"]].to_numpy(dtype=float)[idx]
        act = np.ones_like(Pm, dtype=bool)
        Pm, Pc = SC.floor_renorm(Pm, act), SC.floor_renorm(Pc, act)
        infm = SC.informative(Pm, Pc)
        sr = SC.row_scores(Pm, Pc, cat[idx])
        for c in sc_cols:
            sc_cols[c][idx] = sr[c].to_numpy(dtype=float)
        inf[idx] = infm
    for c, v in sc_cols.items():
        rows[c] = v
    rows["informative"] = inf
    sel = rows[rows["informative"]]
    d_o = float(sel.groupby("ticker")["d"].mean().mean()) if len(sel) else float("nan")
    summ = {"origin": e_iso, "n_underlyings": int(len(ustate)), "n_pairs": int(len(funds)), "n_rows": int(len(rows)),
            "n_S": int((rows["in_S"] == 1).sum()), "n_informative": int(inf.sum()),
            "n_pending": int((cat == -1).sum()), "n_blocked": int((cat == -2).sum()), "d_origin": d_o,
            "n_pairs_informative": int(sel["ticker"].nunique()) if len(sel) else 0, "vix": vix_e,
            "seconds": round(time.time() - t0, 2), "skipped": skipped}
    return {"origin": e_iso, "rows": rows, "summary": summ}


def _run_chunk(origins_chunk: list, out_dir: str) -> list:
    out = []
    for e in origins_chunk:
        p = Path(out_dir) / f"{pd.Timestamp(e):%Y%m%d}.parquet"
        r = process_origin(e)
        if r["rows"] is not None:
            tmp = p.with_name(p.name + ".tmp")
            r["rows"].to_parquet(tmp, index=False)
            tmp.replace(p)
        js = p.with_suffix(".json")
        js.write_text(json.dumps(FF.clean(r["summary"]), sort_keys=True))
        out.append(r["summary"])
    return out


# --------------------------------------------------------------------------------------------------- the study

def run_study(every: int = EVERY, workers: int = 4, max_origins: int | None = None,
              params_paths=(CALIB_JSON, CALIB_NPZ, CALIB_SHA), rows_dir: Path = None) -> dict:
    rows_dir = ROWS_DIR if rows_dir is None else Path(rows_dir)
    P = M.load_params(*params_paths)
    if P.synthetic and rows_dir == ROWS_DIR:
        raise RuntimeError("the study needs the calibration fit, not synthetic parameters")
    sessions = master_sessions()
    vix = vix_series(sessions)
    allo, eps, last = origins(sessions, vix, every)
    if max_origins:
        allo = allo[:max_origins]
    sub = rows_dir / f"rows_{P.sha256[:12]}_every{every}"
    sub.mkdir(parents=True, exist_ok=True)
    keys = FF.fit_keys()
    todo = [e for e in allo if not (sub / f"{pd.Timestamp(e):%Y%m%d}.json").exists()]
    _log(f"study: {len(allo)} origins ({len(eps)} selloff starts), {len(todo)} to do, {workers} workers -> {sub}")
    t0 = time.time()
    init = ((str(params_paths[0]), str(params_paths[1]), str(params_paths[2])), keys, list(sessions))
    if todo:
        chunks = [todo[i::max(1, workers * 6)] for i in range(max(1, workers * 6))]
        chunks = [c for c in chunks if c]
        if workers <= 1:
            _init_worker(*init)
            for c in chunks:
                _run_chunk(c, str(sub))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=init) as ex:
                futs = [ex.submit(_run_chunk, c, str(sub)) for c in chunks]
                done = 0
                for f in futs:
                    f.result()
                    done += 1
                    _log(f"  chunk {done}/{len(futs)} done ({time.time() - t0:.0f}s)")
    return {"params": P, "rows_dir": sub, "origins": allo, "episodes": eps, "seconds": time.time() - t0,
            "every": every, "n_todo": len(todo)}


def load_rows(sub: Path, columns: list | None = None) -> pd.DataFrame:
    parts = sorted(Path(sub).glob("*.parquet"))
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)


def load_summaries(sub: Path) -> pd.DataFrame:
    recs = [json.loads(p.read_text()) for p in sorted(Path(sub).glob("*.json"))]
    return pd.DataFrame(recs)


# ------------------------------------------------------------------------------------------------------ gates

def _cluster_ids(clusters, ok: np.ndarray) -> tuple[np.ndarray, int] | None:
    if clusters is None:
        return None
    cl = np.asarray(clusters).reshape(-1)
    if len(cl) != len(ok):
        raise ValueError("clusters must have one label per row")
    _u, inv = np.unique(cl[ok], return_inverse=True)
    return inv.reshape(-1), int(len(_u))


def logistic_recal(p: np.ndarray, y: np.ndarray, clusters=None) -> dict:
    """logit P(y = 1) = a + b logit(p) by Newton-Raphson; rows with p in [1e-4, 1 - 1e-4]. se_b is the model-based
    (iid) error. With `clusters` (one label per row) also se_b_cluster, the CR1 sandwich error over the clusters
    (Review (statistics) S1: rows of one origin date share one path, so the iid error is far too small)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & (p >= 1e-4) & (p <= 1 - 1e-4) & np.isfinite(y)
    cid = _cluster_ids(clusters, ok)
    p, y = p[ok], y[ok]
    n = int(len(p))
    if n < 50 or y.min() == y.max():
        return {"a": None, "b": None, "se_b": None, "n": n, "events": int(y.sum()) if n else 0}
    x = np.log(p / (1 - p))
    X = np.column_stack([np.ones(n), x])
    beta = np.array([0.0, 1.0])
    none = {"a": None, "b": None, "se_b": None, "n": n, "events": int(y.sum()), "mean_p": float(p.mean()),
            "rate": float(y.mean())}
    done = False
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for _ in range(100):
            mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
            W = np.clip(mu * (1 - mu), 1e-12, None)
            try:
                step = np.linalg.solve((X * W[:, None]).T @ X, X.T @ (y - mu))
            except np.linalg.LinAlgError:
                return {**none, "note": "singular information matrix"}
            if not np.all(np.isfinite(step)):
                return {**none, "note": "no convergence"}
            beta = beta + step
            if np.max(np.abs(step)) < 1e-10:
                done = True
                break
        if not done:                                   # e.g. complete separation in a small sample
            return {**none, "note": "no convergence in 100 Newton steps"}
        mu = 1.0 / (1.0 + np.exp(-(X @ beta)))
        try:
            cov = np.linalg.inv((X * (mu * (1 - mu))[:, None]).T @ X)
        except np.linalg.LinAlgError:
            return {**none, "note": "singular information matrix"}
    out = {"a": float(beta[0]), "b": float(beta[1]), "se_b": float(math.sqrt(max(cov[1, 1], 0.0))), "n": n,
           "events": int(y.sum()), "mean_p": float(p.mean()), "rate": float(y.mean())}
    if cid is not None:
        inv, G = cid
        out["n_clusters"] = G
        out["se_b_cluster"] = None
        if G >= 2:
            g = np.zeros((G, 2))
            np.add.at(g, inv, X * (y - mu)[:, None])
            V = cov @ (g.T @ g * (G / (G - 1.0))) @ cov
            out["se_b_cluster"] = float(math.sqrt(max(V[1, 1], 0.0)))
    return out


def coverage(R: np.ndarray, lo: np.ndarray, hi: np.ndarray, clusters=None) -> dict:
    """Share of R inside [lo, hi]; with `clusters` also se_cluster, the clustered standard error of that share."""
    ok = np.isfinite(R) & np.isfinite(lo) & np.isfinite(hi)
    if ok.sum() == 0:
        return {"coverage": None, "n": 0}
    cid = _cluster_ids(clusters, ok)
    inside = (R[ok] >= lo[ok] - 1e-12) & (R[ok] <= hi[ok] + 1e-12)
    out = {"coverage": float(inside.mean()), "n": int(ok.sum()), "below": float((R[ok] < lo[ok] - 1e-12).mean()),
           "above": float((R[ok] > hi[ok] + 1e-12).mean())}
    if cid is not None:
        inv, G = cid
        out["n_clusters"] = G
        out["se_cluster"] = None
        if G >= 2:
            e = inside.astype(float) - float(inside.mean())
            s = np.bincount(inv, weights=e, minlength=G)
            out["se_cluster"] = float(math.sqrt(G / (G - 1.0) * float(s @ s)) / len(e))
    return out


def origin_blocks(origins, block: int = BLOCK) -> np.ndarray:
    """Cluster labels for study rows: blocks of `block` consecutive origin dates (G2's block of 13). Rows of one
    origin share one market path and origins 5 sessions apart share up to 25 of their 30 sessions, so G1's
    standard errors are clustered on these blocks (Review (statistics) S1)."""
    o = pd.Series(origins).astype(str).to_numpy()
    uniq, inv = np.unique(o, return_inverse=True)            # sorted ISO dates = time order
    return (inv.reshape(-1) // int(block)).astype(np.int64)


def g1(rows: pd.DataFrame, eng: str = "m") -> dict:
    """G1 (17.2) per hold and pooled. The verdict uses the point estimates as written; se_b / se_cluster are
    reported, the clustered ones over blocks of 13 consecutive origin dates when the rows carry `origin`."""
    keep = (rows["cat"] >= 0).to_numpy()
    res = rows[keep]
    blocks = origin_blocks(rows["origin"])[keep] if "origin" in rows.columns else None
    out = {}
    for H in list(HOLDS) + ["pooled"]:
        sel = np.ones(len(res), dtype=bool) if H == "pooled" else (res["max_hold"] == H).to_numpy()
        r = res[sel]
        bl = blocks[sel] if blocks is not None else None
        tpm = np.isfinite(r["tp"].to_numpy(dtype=float))
        stm = np.isfinite(r["stop"].to_numpy(dtype=float))
        hm = ~tpm & ~stm & (r["hold_eff"] == r["max_hold"]).to_numpy()
        tp_rows, st_rows, hold = r[tpm], r[stm], r[hm]
        Rh = hold["R_hold"].to_numpy(dtype=float)
        cut = (lambda m: None) if bl is None else (lambda m: bl[m])  # noqa: E731
        out[str(H)] = {
            "tp": logistic_recal(tp_rows[f"p_tp_{eng}"].to_numpy(), (tp_rows["cat"] == 0).to_numpy(), cut(tpm)),
            "stop": logistic_recal(st_rows[f"p_stop_{eng}"].to_numpy(), (st_rows["cat"] == 1).to_numpy(), cut(stm)),
            "cov50": coverage(Rh, hold[f"r_q25_{eng}"].to_numpy(dtype=float), hold[f"r_q75_{eng}"].to_numpy(dtype=float),
                              cut(hm)),
            "cov90": coverage(Rh, hold[f"r_q05_{eng}"].to_numpy(dtype=float), hold[f"r_q95_{eng}"].to_numpy(dtype=float),
                              cut(hm)),
        }
    return out


def g1_verdict(G: dict) -> tuple[bool, list]:
    fails = []
    for H, v in G.items():
        for kind in ("tp", "stop"):
            b = v[kind]["b"]
            if b is None or not (G1_SLOPE[0] <= b <= G1_SLOPE[1]):
                fails.append(f"H={H} {kind} slope {b if b is None else round(b, 4)} outside {list(G1_SLOPE)}")
        c5, c9 = v["cov50"]["coverage"], v["cov90"]["coverage"]
        if c5 is None or not (COV50[0] <= c5 <= COV50[1]):
            fails.append(f"H={H} [q25,q75] coverage {c5 if c5 is None else round(c5, 4)} outside {list(COV50)}")
        if c9 is None or not (COV90[0] <= c9 <= COV90[1]):
            fails.append(f"H={H} [q05,q95] coverage {c9 if c9 is None else round(c9, 4)} outside {list(COV90)}")
    return (not fails), fails


def mbb_se(x: np.ndarray, block: int = BLOCK, B: int = N_BOOT, seed=G2_SEED) -> float:
    """Moving-block bootstrap standard error of the mean (blocks of `block` consecutive values, B resamples)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return float("nan")
    b = min(block, n)
    nb = int(math.ceil(n / b))
    rng = np.random.default_rng(list(seed))
    starts = rng.integers(0, n - b + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(B, nb * b)[:, :n]
    means = x[idx].mean(axis=1)
    return float(np.std(means, ddof=1))


def g2(summ: pd.DataFrame) -> dict:
    s = summ.dropna(subset=["d_origin"]).sort_values("origin")
    x = s["d_origin"].to_numpy(dtype=float)
    se = mbb_se(x)
    mean = float(np.mean(x)) if len(x) else float("nan")
    ratio = mean / se if (math.isfinite(se) and se > 0) else float("nan")
    return {"n_origins": int(len(x)), "n_origins_without_informative_rows": int(summ["d_origin"].isna().sum()),
            "mean_d": mean, "se_mbb": se, "ratio": ratio, "threshold": G2_MIN, "block": BLOCK, "resamples": N_BOOT,
            "seed": list(G2_SEED), "pass": bool(math.isfinite(ratio) and ratio > G2_MIN)}


def _row_metrics(r: pd.DataFrame) -> dict:
    S = r[(r["in_S"] == 1) & (r["cat"] >= 0)]
    I = S[S["informative"]]
    tp = r[np.isfinite(r["tp"].to_numpy(dtype=float)) & (r["cat"] >= 0)]
    st = r[np.isfinite(r["stop"].to_numpy(dtype=float)) & (r["cat"] >= 0)]
    hold = r[(r["cat"] >= 0) & ~np.isfinite(r["tp"].to_numpy(dtype=float)) & ~np.isfinite(r["stop"].to_numpy(dtype=float))
             & (r["hold_eff"] == r["max_hold"])]
    Rh = hold["R_hold"].to_numpy(dtype=float)

    def cov(eng, a, b):
        return coverage(Rh, hold[f"r_{a}_{eng}"].to_numpy(dtype=float), hold[f"r_{b}_{eng}"].to_numpy(dtype=float))[
            "coverage"]

    return {"n_rows": int(len(r)), "n_S": int(len(S)), "n_informative": int(len(I)),
            "d_mean_row": float(I["d"].mean()) if len(I) else None,
            "d_mean_pair": float(I.groupby(["origin", "ticker"])["d"].mean().mean()) if len(I) else None,
            "ls_m": float(I["ls_m"].mean()) if len(I) else None, "ls_c": float(I["ls_c"].mean()) if len(I) else None,
            "brier_m": float(S["brier_m"].mean()) if len(S) else None,
            "brier_c": float(S["brier_c"].mean()) if len(S) else None,
            "p_tp_m": float(tp["p_tp_m"].mean()) if len(tp) else None,
            "p_tp_c": float(tp["p_tp_c"].mean()) if len(tp) else None,
            "tp_rate": float((tp["cat"] == 0).mean()) if len(tp) else None,
            "p_stop_m": float(st["p_stop_m"].mean()) if len(st) else None,
            "p_stop_c": float(st["p_stop_c"].mean()) if len(st) else None,
            "stop_rate": float((st["cat"] == 1).mean()) if len(st) else None,
            "n_hold": int(len(hold)), "cov50_m": cov("m", "q25", "q75"), "cov90_m": cov("m", "q05", "q95"),
            "cov50_c": cov("c", "q25", "q75"), "cov90_c": cov("c", "q05", "q95"),
            "e_ret_m_hold": float(hold["e_ret_m"].mean()) if len(hold) else None,
            "e_ret_c_hold": float(hold["e_ret_c"].mean()) if len(hold) else None,
            "R_hold_mean": float(np.nanmean(Rh)) if len(hold) else None}


def tables(rows: pd.DataFrame, cluster_of: dict, cuts: dict) -> pd.DataFrame:
    r = rows
    vt = np.where(r["vix"] <= VIX_CUTS[0], "low", np.where(r["vix"] <= VIX_CUTS[1], "mid", "high"))
    vt = np.where(np.isfinite(r["vix"].to_numpy(dtype=float)), vt, "na")
    rvt = r["rv21_tercile"].map({0.0: "low", 1.0: "mid", 2.0: "high"}).fillna("na").to_numpy()
    single = (r["model_group"] == "single").to_numpy()
    rk = r["react_k"].to_numpy(dtype=float)
    ein = np.where(~single, "not_single", np.where((np.isfinite(rk) & (rk <= 30)) | r["react_today"].to_numpy(),
                                                   "earnings_in_window", "no_earnings_in_window"))
    cl = r["origin"].map(lambda o: cluster_of.get(o, "none")).to_numpy()
    dims = {"all": np.full(len(r), "all"), "model_group": r["model_group"].to_numpy(),
            "L": r["L"].astype(str).to_numpy(), "max_hold": r["max_hold"].astype(str).to_numpy(), "vix_tercile": vt,
            "rv21_tercile": rvt, "earnings": ein, "selloff_cluster": cl}
    out = []
    for dim, lab in dims.items():
        for lv in sorted(set(lab)):
            m = _row_metrics(r[lab == lv])
            out.append({"dimension": dim, "level": lv, **m})
    t = pd.DataFrame(out)
    note = []
    if RV_CUTS_CSV.exists():
        ic = pd.read_csv(RV_CUTS_CSV)
        for rec in ic.itertuples(index=False):
            note.append(f"{rec.series}: {rec.rv21_cut_low:.4f}/{rec.rv21_cut_high:.4f}")
    own = {k: v for k, v in cuts.items() if k in ("SPX", "NDX", "SOX", "RUT")}
    t["note"] = ""
    t.loc[t["dimension"] == "rv21_tercile", "note"] = ("own DEV cuts through 2006 (e.g. " + "; ".join(
        f"{k} {v[0]:.4f}/{v[1]:.4f}" for k, v in own.items() if math.isfinite(v[0])) + "); index cuts of "
        "theory_letf_s9_rv_trend_cuts.csv: " + "; ".join(note))
    return t


def dev_preview(summ: pd.DataFrame, sessions: pd.DatetimeIndex, eps: list) -> dict:
    """The DEV preview of 11.4 on DEV clusters 2007-2018 (merge window 30): d_c = d of the cluster's first day."""
    cl = SC.clusters(eps, sessions, SC.MERGE_WINDOW)
    dmap = dict(zip(summ["origin"], summ["d_origin"]))
    dc = [dmap.get(str(pd.Timestamp(f).date())) for f in cl["first_day"]]
    dc_ok = np.array([x for x in dc if x is not None and math.isfinite(x)], dtype=float)
    st = SC.promotion_stat(dc_ok) if len(dc_ok) >= 3 else {"n": int(len(dc_ok))}
    look = SC.look_decision(st) if len(dc_ok) >= 3 else "not_a_look"
    return {"n_clusters": int(len(cl)), "n_complete": int(len(dc_ok)), "stat": st, "decision_at_n": look,
            "cluster_first_days": [str(pd.Timestamp(x).date()) for x in cl["first_day"]],
            "d_c": [None if (x is None or not math.isfinite(x)) else float(x) for x in dc],
            "note": "reported, not gated; DEV only"}


def drift_explanation(rows: pd.DataFrame) -> dict:
    """Per group: the underlying's annual excess drift that would zero the hold rows' mean excess-log-return error
    (H = 30, hold_eff = 30); an explanation, never an input."""
    h = rows[(rows["cat"] == 2) & ~np.isfinite(rows["tp"].to_numpy(dtype=float))
             & ~np.isfinite(rows["stop"].to_numpy(dtype=float)) & (rows["max_hold"] == 30) & (rows["hold_eff"] == 30)]
    out = {}
    for g, s in h.groupby("model_group"):
        err = (s["xlr_hold"] - s["e_xlr_m"]).to_numpy(dtype=float)
        mu = err / (s["L"].to_numpy(dtype=float) * 30 / M.ANN)
        errc = (s["xlr_hold"] - s["e_xlr_c"]).to_numpy(dtype=float)
        out[g] = {"n": int(len(s)), "mean_xlr_error_m": float(np.nanmean(err)),
                  "mean_xlr_error_c": float(np.nanmean(errc)), "drift_to_zero_m": float(np.nanmean(mu))}
    return out


def evaluate(study: dict) -> dict:
    sub = study["rows_dir"]
    cols = ["origin", "ticker", "underlying_key", "model_group", "L", "exit_id", "tp", "stop", "max_hold", "in_S",
            "hold_eff", "p_tp_m", "p_stop_m", "p_time_m", "p_tp_c", "p_stop_c", "p_time_c", "r_q05_m", "r_q25_m",
            "r_q75_m", "r_q95_m", "r_q05_c", "r_q25_c", "r_q75_c", "r_q95_c", "e_ret_m", "e_ret_c", "e_xlr_m",
            "e_xlr_c", "cat", "R_hold", "xlr_hold", "vix", "rv21_tercile", "react_k", "react_today", "ls_m", "ls_c",
            "d", "brier_m", "brier_c", "informative", "masked_year"]
    rows = load_rows(sub, cols)
    summ = load_summaries(sub)
    G1m, G1c = g1(rows, "m"), g1(rows, "c")
    ok1, fails1 = g1_verdict(G1m)
    G2 = g2(summ)
    sessions = master_sessions()
    eps = study["episodes"]
    clus = SC.clusters(eps, sessions, SC.MERGE_WINDOW)
    cluster_of = {}
    for rec in clus.itertuples(index=False):
        for e in str(rec.episode_starts).split(";"):
            if e:
                cluster_of[str(pd.Timestamp(e).date())] = f"cluster_{int(rec.cluster_id):02d}"
    keys = FF.fit_keys()
    rates = LD.load_rates(end=DEV_END)
    reports = FF.load_reports()
    masks, earn_names = FF.load_masks()
    cdata = {}
    for k, g in keys.items():
        try:
            cdata[k] = KeyData(k, g, rates, reports, earn_names, masks)
        except (FileNotFoundError, FF.FitError):
            pass
    cuts = rv_cuts(cdata)
    T = tables(rows, cluster_of, cuts)
    pairs = sorted(rows["ticker"].unique())
    res = {
        "G1": {"model": G1m, "pass": ok1, "fails": fails1, "comparator_reported": G1c},
        "G2": G2,
        "counts": {"rows": int(len(rows)), "resolved": int((rows["cat"] >= 0).sum()),
                   "pending": int((rows["cat"] == -1).sum()), "blocked_or_no_forecast": int((rows["cat"] == -2).sum()),
                   "S_rows": int(((rows["in_S"] == 1) & (rows["cat"] >= 0)).sum()),
                   "informative_S_rows": int(rows["informative"].sum()), "pairs": len(pairs),
                   "underlyings": int(rows["underlying_key"].nunique()), "origins": int(summ["origin"].nunique()),
                   "masked_year_rows": int(rows["masked_year"].sum())},
        "calibration_in_the_large": {g: _row_metrics(s) for g, s in rows.groupby("model_group")}
        | {"all": _row_metrics(rows)},
        "drift_explanation": drift_explanation(rows),
        "dev_preview": dev_preview(summ, sessions, eps),
        "pair_list": pairs,
        "tables": T,
        "rv21_cuts": {k: list(v) for k, v in cuts.items()},
        "summaries": summ,
    }
    return res


# ------------------------------------------------------------------------------------------- G0, G3, G4, G5

def g0(test_files: list | None = None) -> dict:
    files = test_files or [str(HERE / "tests" / f) for f in ("test_fy_model.py", "test_fy_model_exact.py",
                                                            "test_fy_scoring.py", "test_fy_fit.py",
                                                            "test_fy_calib.py", "test_fy_contract.py")]
    files = [f for f in files if Path(f).exists()]
    py = str(PY_TESTS) if PY_TESTS.exists() else sys.executable
    t0 = time.time()
    if not files:
        return {"pass": False, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "files": [], "returncode": None,
                "summary": ["no test files"], "seconds": 0.0}
    import tempfile
    import xml.etree.ElementTree as ET
    with tempfile.TemporaryDirectory(prefix="fy_g0_") as td:
        xml_path = Path(td) / "g0.xml"
        # counts come from the junit report: the repo's pyproject adds -q, which with ours makes -qq, and pytest
        # then prints no final count line
        r = subprocess.run([py, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml_path}",
                            *files], capture_output=True, text=True, cwd=str(ROOT), timeout=7200,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        n = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        if xml_path.exists():
            root = ET.parse(xml_path).getroot()
            for ts in (root.iter("testsuite") if root.tag != "testsuite" else [root]):
                for k in n:
                    n[k] += int(ts.get(k, 0) or 0)
    passed = n["tests"] - n["failures"] - n["errors"] - n["skipped"]
    tail = [ln for ln in (r.stdout or "").strip().splitlines() if ln.strip()][-3:]
    return {"pass": bool(r.returncode == 0 and n["failures"] == 0 and n["errors"] == 0 and passed > 0),
            "passed": passed, "failed": n["failures"], "errors": n["errors"], "skipped": n["skipped"],
            "files": [Path(f).name for f in files], "returncode": r.returncode, "summary": tail,
            "seconds": round(time.time() - t0, 1)}


def g3_universe(params: M.Params, n_paths: int = G3_N) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The synthetic timing universe of G3: 123 funds on 70 underlyings (59 single-stock), keys from the fit
    (single names with own pools first), synthetic states, a 31-session weekday calendar."""
    und = params.doc.get("underlyings", {})

    def rank(k):
        u = und[k]
        return (0 if u.get("own_pool") else (1 if u.get("enough_history") else 2), k)

    singles = sorted([k for k, u in und.items() if u.get("model_group") == "single"], key=rank)[:G3_SINGLE]
    others = sorted([k for k, u in und.items() if u.get("model_group") in ("broad", "sector")], key=rank)
    others = others[:G3_UNDERLYINGS - len(singles)]
    while len(singles) < G3_SINGLE:
        singles.append(f"SYN{len(singles):02d}")
    while len(others) < G3_UNDERLYINGS - G3_SINGLE:
        others.append(f"SYX{len(others):02d}")
    keys = [(k, "single") for k in singles] + [(k, und.get(k, {}).get("model_group", "sector")) for k in others]
    U, F = [], []
    n_two = G3_FUNDS - G3_UNDERLYINGS
    for i, (k, g) in enumerate(keys):
        h = {"broad": 1.2e-4, "sector": 2.5e-4, "single": 7e-4}[g]
        U.append({"underlying_key": k, "model_group": g, "asof": "2027-01-01", "n_hist": 1260, "h": h, "q": h * 0.9,
                  "ss62": 62 * h, "sigma_c_d": math.sqrt(h), "partial": 0.004, "react_today": False,
                  "react_k": (float(5 + i % 20) if (g == "single" and i % 3 == 0) else float("nan")),
                  "earn_status": "confirmed" if g == "single" else M.NOT_SINGLE, "rf": 0.04, "n_paths": int(n_paths),
                  "flags": ""})
        Ls = ((2, -2) if g == "single" else (3, -3)) if i < n_two else ((2,) if g == "single" else (3,))
        for L in Ls:
            F.append({"ticker": f"{k}_L{L:+d}", "underlying_key": k, "L": int(L), "c": 0.012, "cost_side_bps": 10.0})
    sess = pd.bdate_range("2027-01-04", periods=M.MAX_K + 2)
    d = np.array([(sess[j + 1] - sess[j]).days / 360.0 for j in range(M.MAX_K + 1)])
    C = pd.DataFrame({"k": np.arange(M.MAX_K + 1, dtype=np.int64), "session": [str(s.date()) for s in sess[:M.MAX_K + 1]],
                      "d": d, "half_day": np.zeros(M.MAX_K + 1, dtype=bool)})
    return pd.DataFrame(U), pd.DataFrame(F), C


def g3_g4(params: M.Params, workers: int = 4) -> tuple[dict, dict]:
    U, F, C = g3_universe(params)
    t0 = time.time()
    fa = M.forecast(params, U, F, C, run_kind="pm", entry_session=C["session"].iloc[0], workers=workers)
    t_a = time.time() - t0
    M.check_forecast_frame(fa, F, M.exit_grid())
    G3 = {"seconds": round(t_a, 1), "limit": G3_LIMIT, "n_underlyings": int(len(U)),
          "n_single": int((U["model_group"] == "single").sum()), "n_funds": int(len(F)), "n_paths": G3_N,
          "workers": workers, "seconds_per_underlying": round(t_a / len(U), 3), "pass": bool(t_a <= G3_LIMIT),
          "rows": int(len(fa)), "includes_k_table_build": True}
    t1 = time.time()
    fb = M.forecast(params, U, F, C, run_kind="pm", entry_session=C["session"].iloc[0], workers=1)
    t_b = time.time() - t1
    fc = M.forecast(params, U, F, C, run_kind="pm", entry_session=C["session"].iloc[0], workers=workers)
    same_1 = _identical(fa, fb)
    same_4 = _identical(fa, fc)
    G4 = {"identical_1_vs_4_workers": same_1, "identical_repeat_4_workers": same_4, "seconds_1_worker": round(t_b, 1),
          "pass": bool(same_1 and same_4)}
    return G3, G4


def _identical(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            if not np.array_equal(x, y, equal_nan=True):
                return False
            if not np.array_equal(np.signbit(x[np.isfinite(x)]), np.signbit(y[np.isfinite(y)])):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


def g5(params_doc: dict, recheck: bool = True) -> dict:
    inp = params_doc.get("meta", {}).get("input_files", [])
    missing = [r.get("path") for r in inp if not r.get("sha256")]
    no_slice = [r.get("path") for r in inp if r.get("kind") in ("bars", "rates", "vix", "earnings")
                and not r.get("dev_slice_sha256")]
    out = {"n_files": len(inp), "missing_sha256": missing, "missing_dev_slice": no_slice,
           "n_bars": sum(1 for r in inp if r.get("kind") == "bars")}
    if recheck:
        changed = []
        for rec in inp:
            if not rec.get("dev_slice_sha256"):
                continue
            k = rec["kind"]
            now = (FF.bars_slice_sha(rec["symbol"]) if k == "bars" else FF.rates_slice_sha() if k == "rates"
                   else FF.vix_slice_sha() if k == "vix" else FF.earnings_slice_sha(ROOT / rec["path"]))
            if now["dev_slice_sha256"] != rec["dev_slice_sha256"] or now["sha256"] != rec["sha256"]:
                changed.append(rec["path"])
        out["changed_since_fit"] = changed
    out["pass"] = bool(inp) and not missing and not no_slice and not out.get("changed_since_fit")
    return out


# ------------------------------------------------------------------------------------------------- the files

def write_results(study: dict, ev: dict, extra: dict | None = None) -> dict:
    P = study["params"]
    sub = study["rows_dir"]
    T = ev.pop("tables")
    summ = ev.pop("summaries")
    tmp = OUT_TABLES.with_name(OUT_TABLES.name + ".tmp")
    T.to_csv(tmp, index=False, float_format="%.6g")
    tmp.replace(OUT_TABLES)
    rows_manifest = sorted(p.name for p in Path(sub).glob("*.parquet"))
    h = __import__("hashlib").sha256()
    for nm in rows_manifest:
        h.update(nm.encode())
        h.update(M.sha256_file(Path(sub) / nm).encode())
    summ_p = Path(sub) / "origins_summary.csv"
    summ.drop(columns=["skipped"], errors="ignore").to_csv(summ_p, index=False)
    gates = {"G1": {"pass": ev["G1"]["pass"]}, "G2": {"pass": ev["G2"]["pass"]}}
    if extra:
        for k, v in extra.items():
            gates[k] = {"pass": v.get("pass")}
    calib_pass = bool(ev["G1"]["pass"] and ev["G2"]["pass"])
    doc = {
        "spec": M.SPEC_VERSION, "model": M.MODEL_VERSION, "comparator": M.CMP_VERSION, "written_utc": _now(),
        "settings": {"fit_through": P.doc["meta"].get("through"), "params_json": FF._rel(CALIB_JSON),
                     "params_sha256": P.sha256, "params_model_version": P.model_version,
                     "origins": f"every {study['every']}th session from {STUDY_START} with a 30-session window "
                                f"ending on or before {DEV_END}, plus the first day of every DEV selloff episode",
                     "n_paths": N_DEV, "kind": "dev", "min_sessions_before_origin": MIN_BEFORE,
                     "leverages": [-3, -2, 2, 3], "vix_cuts": list(VIX_CUTS), "g1_slope": list(G1_SLOPE),
                     "cov50": list(COV50), "cov90": list(COV90), "g2_min": G2_MIN, "block": BLOCK, "resamples": N_BOOT,
                     "g2_seed": list(G2_SEED), "scorer": SC.SCORER_VERSION, "scores": SCORER_NOTE,
                     "declared": __doc__.split("Declared choices:")[1].strip()},
        "origins": {"n": len(study["origins"]), "first": str(pd.Timestamp(study["origins"][0]).date()),
                    "last": str(pd.Timestamp(study["origins"][-1]).date()),
                    "selloff_starts": [str(pd.Timestamp(e).date()) for e in study["episodes"]],
                    "seconds": round(study["seconds"], 1)},
        "pairs": ev.pop("pair_list"),
        "row_file": {"dir": FF._rel(sub), "n_parts": len(rows_manifest), "sha256_of_parts": h.hexdigest(),
                     "origins_summary": FF._rel(summ_p), "origins_summary_sha256": M.sha256_file(summ_p),
                     "committed": False},
        **ev,
        "gates": gates,
        "verdict": {"calibration_gates_pass": calib_pass,
                    "text": ("G1 and G2 pass on DEV: the design may proceed to the final fit (G0, G3, G4, G5 there)"
                             if calib_pass else "G1 and/or G2 FAIL: the model does not go live; the design returns to "
                             "review; nothing is frozen")},
    }
    if extra:
        doc.update(extra)
    doc = FF.clean(doc)
    raw = json.dumps(doc, sort_keys=True, indent=1, allow_nan=False)
    tmp = OUT_JSON.with_name(OUT_JSON.name + ".tmp")
    tmp.write_text(raw + "\n")
    tmp.replace(OUT_JSON)
    return doc


def register(doc: dict, variant: str) -> None:
    import letf_engine as LE
    rec = {"timestamp": _now(), "spec_hash": LE.spec_hash(doc.get("settings", {})), "family": "fy-fc-1.0-calib",
           "variant": variant, "window": {"start": STUDY_START, "end": DEV_END},
           "metrics": {"G1_pass": doc["G1"]["pass"], "G2": {k: doc["G2"][k] for k in ("mean_d", "se_mbb", "ratio",
                                                                                      "n_origins", "pass")},
                       "gates": {k: v.get("pass") for k, v in doc.get("gates", {}).items()},
                       "G1_slopes": {H: {"tp": v["tp"]["b"], "stop": v["stop"]["b"], "cov50": v["cov50"]["coverage"],
                                         "cov90": v["cov90"]["coverage"]} for H, v in doc["G1"]["model"].items()},
                       "results_sha256": M.sha256_file(OUT_JSON)},
           "notes": "DEV calibration study of the forecast model (LIVE_LETF 17); forecasts of exit categories only"}
    LE.register_trial(rec)


# --------------------------------------------------------------------------------------------------- freeze

def freeze(log=_log) -> dict:
    if not OUT_JSON.exists():
        raise RuntimeError("freeze: fy_calib_v1.json missing; run the study first")
    cdoc = json.loads(OUT_JSON.read_text())
    need = ("G0", "G1", "G2")
    bad = [g for g in need if not cdoc.get("gates", {}).get(g, {}).get("pass")]
    if bad:
        raise RuntimeError(f"freeze refused: gates {bad} have not passed")
    if M.PARAMS_JSON.exists() or M.PARAMS_SHA.exists() or M.PARAMS_NPZ.exists():
        raise RuntimeError("freeze refused: the frozen parameter file exists (a change is a new version)")
    log("final fit through 2018-12-31")
    res = FF.fit(DEV_END, log=log)
    doc, pools = res["doc"], res["pools"]
    doc["meta"]["pools_digest"] = M.pools_digest(pools)
    P = M.params_from(doc, pools)
    log("G0 (tests)")
    G0 = g0()
    log(f"  G0 {G0['pass']} ({G0['passed']} passed, {G0['failed']} failed)")
    log("G3/G4 (timing, reproducibility)")
    G3, G4 = g3_g4(P)
    log(f"  G3 {G3['seconds']}s pass={G3['pass']}; G4 pass={G4['pass']}")
    G5 = g5(doc)
    log(f"  G5 pass={G5['pass']}")
    gates = {"G0": G0, "G3": G3, "G4": G4, "G5": G5}
    if not all(v["pass"] for v in gates.values()):
        raise RuntimeError(f"freeze refused: final-fit gates failed: {[k for k, v in gates.items() if not v['pass']]}")
    doc["timing"] = {"g3_seconds": G3["seconds"], "seconds_per_underlying": G3["seconds_per_underlying"],
                     "n_underlyings": G3["n_underlyings"], "n_funds": G3["n_funds"], "n_paths": G3["n_paths"],
                     "workers": G3["workers"], "measured_utc": _now()}
    doc["calibration"] = {"fy_calib_v1_sha256": M.sha256_file(OUT_JSON),
                          "calibration_gates": {g: cdoc["gates"][g] for g in ("G0", "G1", "G2")},
                          "final_gates": {"G0": {k: G0[k] for k in ("pass", "passed", "failed")},
                                          "G3": {k: G3[k] for k in ("pass", "seconds", "seconds_per_underlying")},
                                          "G4": G4, "G5": {k: G5[k] for k in ("pass", "n_files")}},
                          "g1": {H: {"tp": v["tp"]["b"], "stop": v["stop"]["b"], "cov50": v["cov50"]["coverage"],
                                     "cov90": v["cov90"]["coverage"]} for H, v in cdoc["G1"]["model"].items()},
                          "g2": {k: cdoc["G2"][k] for k in ("mean_d", "se_mbb", "ratio", "n_origins")}}
    doc = FF.clean(doc)
    p = FF.write_paths({"doc": doc, "pools": pools, "trial": FF.trial_record(doc, DEV_END)}, M.PARAMS_JSON,
                       M.PARAMS_NPZ, M.PARAMS_SHA)
    return {"sha256": p.sha256, "model_version": p.model_version, "gates": gates}


# ------------------------------------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fy_calib.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--every", type=int, default=EVERY)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max-origins", type=int, default=None)
    g = sub.add_parser("gates")
    g.add_argument("--every", type=int, default=EVERY)
    g.add_argument("--skip-g0", action="store_true")
    sub.add_parser("freeze")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        st = run_study(a.every, a.workers, a.max_origins)
        ev = evaluate(st)
        doc = write_results(st, ev)
        register(doc, f"study_every{a.every}" + (f"_first{a.max_origins}" if a.max_origins else ""))
        print(json.dumps({"status": "ok", "G1": doc["G1"]["pass"], "G2": doc["G2"]["pass"],
                          "g2_ratio": doc["G2"]["ratio"], "json": FF._rel(OUT_JSON)}))
        return 0
    if a.cmd == "gates":
        prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
        st = run_study(a.every, 4, None)
        if st["n_todo"] == 0 and prev.get("settings", {}).get("params_sha256") == st["params"].sha256:
            st["seconds"] = prev.get("origins", {}).get("seconds", st["seconds"])    # the study's own run time
        ev = evaluate(st)
        P = st["params"]
        extra = {}
        extra["G0"] = {"pass": None, "skipped": True} if a.skip_g0 else g0()
        G3, G4 = g3_g4(P)
        extra["G3"], extra["G4"] = G3, G4
        extra["G5"] = g5(P.doc)
        doc = write_results(st, ev, extra)
        register(doc, f"gates_every{a.every}")      # binds the rewritten results file (its sha256) to a trial line
        print(json.dumps({"status": "ok", "gates": {k: v["pass"] for k, v in doc["gates"].items()}}))
        return 0
    out = freeze()
    print(json.dumps({"status": "ok", "sha256": out["sha256"], "model_version": out["model_version"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
