"""Model 1's live layers (docs/LAYERS.md): F2 and H on q_next, V1 on the sizing yardstick.

Display and scoring only. v3's raw q stays the number that is scored, flagged and pre-registered,
and the yardstick stays the one the trading model sizes with, until a layer passes its own
prospective test, declared in its spec (config/layer_*.json) before its first session.

What counts in the declared tests (docs/LAYERS.md, "What counts"):
- a layers file is written before its target session opens (09:30 New York), from a snapshot fetched
  before that open (make() refuses after the open);
- the specs are those in config/layers_lock.json, and each layers, score and guarded score file was
  written by a code version declared there, and committed, before the file was written
  (``layers.py lock``), from committed code. Every writer here refuses otherwise
  (livecal.write_problems), so a file that could never count is not written;
- sessions are live sessions (declared closures skipped, livecal.py); F2's targets are full sessions.

  python research/live/layers.py forecast --target D   after guard.py forecast, before D opens; writes outputs/live/layers_<D>.json
  python research/live/layers.py score --target D      after D's guarded score; writes outputs/live/layer_scores/tail_<D>.json
  python research/live/layers.py score --pending       every target with a layers file and a guarded score but no tail score
  python research/live/layers.py score-vol             V1 for every stored origin whose window is complete and final
  python research/live/layers.py read [--reason TEXT] [--rerun-reason TEXT]
                                                       the declared prospective read (refuses until complete); written once
  python research/live/layers.py lock --reason TEXT    declare the current code version (config/layers_lock.json), then commit it
  python research/live/layers.py contradictions FILE   share of committed F2 flags a later calendar contradicts
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binom, norm
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import earnings_pit  # noqa: E402
import guard  # noqa: E402
import livecal  # noqa: E402
from fearsignal import forecast  # noqa: E402
from fearsignal.trading import sizing  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "live"
SCORES = OUT / "layer_scores"
SPEC = {"F2": ROOT / "config/layer_earnings_f2.json", "H": ROOT / "config/layer_halfday_h.json",
        "V1": ROOT / "config/layer_vol_v1.json"}
READ = OUT / "layers_read.json"
LAYERS_NAME = re.compile(r"layers_(\d{4}-\d{2}-\d{2})\.json")
CLIP = 1e-6
EWC_NU = 8
INSAMPLE_END = pd.Timestamp("2026-11-23")      # the fit's last session (fit_layers.END)


def spec(name: str) -> dict:
    return json.loads(SPEC[name].read_text())


def spec_sha() -> dict[str, str]:
    return livecal.spec_sha()


def provenance() -> dict:
    return {"specs_sha256": spec_sha(), "code": livecal.code_info(), "closures": livecal.closures_info(),
            "stored_calendar_sha256": earnings_pit.stored_sha256()}


def lock_doc() -> dict | None:
    return livecal.lock_doc()


def _load(path: Path) -> dict | None:
    """A JSON file, or None when it cannot be read."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def layers_files() -> list[tuple[str, Path]]:
    """(target, path) of every outputs/live/layers_<date>.json, by target."""
    out = []
    for f in sorted(OUT.glob("layers_*.json")):
        m = LAYERS_NAME.fullmatch(f.name)
        if m:
            out.append((m.group(1), f))
    return out


def _refuse_unless_writable() -> None:
    bad = livecal.write_problems()
    if bad:
        raise SystemExit("not written: " + "; ".join(bad))


# --------------------------------------------------------------------------- statistics

def ewc(d) -> dict:
    """Mean, EWC long-run s.e. with nu cosine terms (Lazarus, Lewis, Stock & Watson 2018), and t.
    Reference distribution: Student t with nu degrees of freedom."""
    d = np.asarray(d, float)
    T = len(d)
    if T == 0:                                    # nothing counted: the read is impaired, not a crash
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "n": 0, "nu": EWC_NU}
    e = d - d.mean()
    u = (np.arange(1, T + 1) - 0.5) / T
    lam = np.array([np.sqrt(2.0 / T) * np.sum(np.cos(np.pi * j * u) * e) for j in range(1, EWC_NU + 1)])
    se = float(np.sqrt(np.mean(lam ** 2) / T))
    return {"mean": float(d.mean()), "se": se, "t": float(d.mean() / se) if se > 0 else float("nan"),
            "n": int(T), "nu": EWC_NU}


def p_one_sided(t: float) -> float:
    """P(T_nu >= t): small when the layer is better (t oriented so that positive favours the layer)."""
    return float(student_t.sf(t, EWC_NU))


def _ll(p, y):
    p = np.clip(np.asarray(p, float), CLIP, 1 - CLIP)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


# --------------------------------------------------------------------------- the layers

def f2_q(q: pd.Series, fl: dict, target: str, sp: dict) -> pd.DataFrame:
    """F2 on one target from one snapshot's flags. ``q``: raw v3 q_next by ticker."""
    pE, dN = sp["params"]["p_E"], sp["params"]["d_N"]
    E = pd.Series({k: target in v for k, v in fl["verified"].items()}).reindex(q.index).fillna(False).astype(bool)
    U = pd.Series({k: target in v for k, v in fl["uncertain"].items()}).reindex(q.index).fillna(False).astype(bool)
    shifted = expit(logit(np.clip(q.to_numpy(float), CLIP, 1 - CLIP)) + dN)
    qq = np.where(E, pE, np.where(U, q.to_numpy(float), shifted))
    return pd.DataFrame({"q_v3": q, "q_F2": qq, "reaction": E, "uncertain": U & ~E})


def h_q(alpha: np.ndarray, sp3: dict, c: float) -> np.ndarray:
    """q_half = sum_k pred_k (1 - z0) 2 Phi(-3 / (c s_k)), pred = alpha A (frozen v3)."""
    A = np.asarray(sp3["stock_model"]["A"], float)
    A = A / A.sum(axis=1, keepdims=True)
    s = np.asarray(sp3["stock_model"]["s"], float)
    tail = (1 - sp3["dev_zero_rate"]) * 2 * norm.sf(3.0 / (c * s))
    return (np.asarray(alpha, float) @ A) @ tail


def thinned_counts(counts: np.ndarray, r: float) -> dict:
    """Quantiles of the mixture over analog counts n_i of Binomial(n_i, r)."""
    n = np.rint(np.asarray(counts, float)).astype(int)
    k = np.arange(n.max() + 1)
    pmf = np.mean([binom.pmf(k, ni, r) for ni in n], axis=0)
    cdf = np.cumsum(pmf)
    q = lambda p: int(k[np.searchsorted(cdf, p - 1e-12)])
    return {"q05": q(0.05), "q50": q(0.50), "q95": q(0.95), "mean": float((k * pmf).sum()),
            "p_zero": float(pmf[0]), "p_at_least_3": float(pmf[3:].sum())}


def v1_forecast(sigma: pd.Series, P: pd.DataFrame, E5: pd.Series, U5: pd.Series, sp3: dict, sv: dict) -> pd.DataFrame:
    """Yardstick F_h = (kappa_h sigma-tilde_h)^2 and the layer F'_h at the origin, per stock."""
    sm = sp3["stock_model"]
    one = lambda s: pd.DataFrame([s.to_numpy(float)], columns=s.index)
    out = {}
    for h in (5, 20):
        st = sizing.unscaled_sigma_tilde(one(sigma), one(P["P_calm"]), one(P["P_stressed"]), one(P["P_panic"]),
                                         [], h, sm["A"], sm["s"]).iloc[0]
        F = (sv["kappa"][str(h)] * st) ** 2
        p = sv["params"][str(h)]
        lf = p["c"] + p["b"] * np.log(F)
        if h == 5:
            lf = lf + p["g_E5"] * E5.reindex(F.index).fillna(False).astype(float)
            lf = lf.where(~U5.reindex(F.index).fillna(False).astype(bool))
        out[f"F_{h}"], out[f"Fv1_{h}"] = F, np.exp(lf)
    df = pd.DataFrame(out)
    for h in (5, 20):
        df[f"vol_{h}_ann"] = np.sqrt(df[f"F_{h}"] * 252 / h)
        df[f"vol_v1_{h}_ann"] = np.sqrt(df[f"Fv1_{h}"] * 252 / h)
    return df


@functools.lru_cache(maxsize=1)
def _insample_f2() -> pd.DataFrame:
    """v3's in-sample (q, y) pairs, 2023-11..2026-11-23, with F2's q and the reaction flag from the stored
    calendar (fetched after the fact)."""
    import fit_layers as FL
    v = FL.v3_tables()
    E = FL.reaction_sessions(v["grid"], v["tickers"])
    P = FL.tail_pairs(v)
    P = P[(P.date >= FL.F2_FROM) & (P.date <= FL.END)].copy()
    sp = spec("F2")["params"]
    P["e"] = E.to_numpy()[P.t, P.n].astype(bool)
    P["q2"] = np.where(P.e, sp["p_E"], expit(logit(np.clip(P.q, CLIP, 1 - CLIP)) + sp["d_N"]))
    return P


def f2_history() -> pd.DataFrame:
    """In-sample daily (sum of F2's q, realized count), 2023-11..2026-11-23, with the stored calendar
    (fetched after the fact). The F2 count line's similar-day range comes from it."""
    g = _insample_f2().groupby("date")
    return pd.DataFrame({"pred": g.q2.sum(), "real": g.y.sum()})


# --------------------------------------------------------------------------- samples and what counts

def f2_sample() -> pd.DatetimeIndex:
    """F2's declared targets: the first ``sessions`` live full sessions from first_target."""
    p = spec("F2")["prospective"]
    n = int(p["sessions"])
    cand = livecal.sessions_from(p["first_target"], n + 40)
    full = cand[~cand.isin(forecast.HALF_DAYS)]
    if len(full) < n:
        raise ValueError("too few full sessions in the candidate span")
    return full[:n]


def v1_sample() -> pd.DatetimeIndex:
    """V1's declared origins: the first ``origins`` live sessions from first_origin."""
    p = spec("V1")["prospective"]
    return livecal.sessions_from(p["first_origin"], int(p["origins"]))


def _late(lay: dict, target) -> str | None:
    """Why a layers file (or the block a score file copied from it) does not count as written before
    its target's open, or None."""
    opens = livecal.open_utc(target)
    w = lay.get("written_utc")
    if w is None or livecal.utc(w) >= opens:
        return "its layers file was not written before the target's open"
    snap = lay.get("earnings_snapshot")
    if snap and livecal.utc(snap["fetched_utc"]) >= opens:
        return "its snapshot was fetched at or after the target's open"
    return None


def _declared(code: dict | None, when, lockd: dict) -> str | None:
    """None if ``code`` (a file's recorded code_info) is a version that took effect (declared and
    committed, livecal.lock_view) before ``when``."""
    return livecal.declared(code, when, lockd)


def _counts(lay_block: dict, own_code: dict | None, own_when, lockd: dict | None) -> str | None:
    """Spec and code-version checks for a score file and the layers file it came from."""
    if lockd is None:
        return None
    prov = lay_block.get("provenance") or {}
    if prov.get("specs_sha256") != lockd["specs_sha256"]:
        return "its specs are not the declared ones"
    return _declared(prov.get("code"), lay_block.get("written_utc"), lockd) or _declared(own_code, own_when, lockd)


def tail_counts(d, lockd: dict | None) -> tuple[dict | None, str | None]:
    """A F2 sample session's tail score if it counts, else (None, why)."""
    ds = str(pd.Timestamp(d).date())
    p = SCORES / f"tail_{ds}.json"
    if not (OUT / f"layers_{ds}.json").exists():
        return None, "no layers file"
    if not p.exists():
        return None, "no tail score"
    doc = _load(p)
    if doc is None:
        return None, "unreadable tail file"
    if doc.get("void"):
        return None, "void (declared closure)"
    if not doc.get("scoreable", True):
        return None, "unscoreable"
    if "F2" not in doc:
        return None, "F2 not computed"
    lb = doc.get("layers_file") or {}
    gs = doc.get("guarded_score") or {}
    why = (_late(lb, ds) or _counts(lb, doc.get("code"), doc.get("scored_at_utc"), lockd)
           or (lockd is not None and _declared(gs.get("code"), gs.get("scored_at_utc"), lockd)
               and "its guarded score: " + _declared(gs.get("code"), gs.get("scored_at_utc"), lockd)) or None)
    return (None, why) if why else (doc, None)


def vol_counts(d, h: int, lockd: dict | None) -> tuple[dict | None, str | None]:
    p = SCORES / f"vol_h{h}_{pd.Timestamp(d).date()}.json"
    if not p.exists():
        return None, "no vol score"
    doc = _load(p)
    if doc is None:
        return None, "unreadable vol file"
    lb = doc.get("layers") or {}
    tgt = lb.get("target_session")
    if not tgt or not (OUT / f"layers_{tgt}.json").exists():
        return None, "no layers file"
    if pd.Timestamp(tgt) in livecal.closures():
        return None, "its layers file's target is a declared closure (void)"
    if livecal.next_session(d) != pd.Timestamp(tgt):
        return None, "its origin is no longer the live session before its target (a closure was retracted)"
    why = _late(lb, tgt) or _counts(lb, doc.get("code"), doc.get("scored_at_utc"), lockd)
    return (None, why) if why else (doc, None)


def f2_monitor(origin, target) -> dict:
    """F2's declared harm stop and drift monitor as they stand at ``origin`` (written into each layers file)."""
    sp = spec("F2")["prospective"]
    hs, dm = sp["harm_stop"], sp["drift_monitor"]
    o, tgt = pd.Timestamp(origin), pd.Timestamp(target)
    lockd = livecal.lock_view()                  # sessions count as the read counts them
    gains, live = [], {}
    for d in f2_sample():
        if d > o:
            break
        doc, _ = tail_counts(d, lockd)
        if doc is not None:
            gains.append(doc["F2"]["log_loss_gain"])
            live[d] = (doc["F2"]["reaction_rows"], doc["F2"]["reaction_hits"])
    t = ewc(gains)["t"] if len(gains) >= hs["after_sessions"] else None
    before = False
    for d, f in layers_files():
        if pd.Timestamp(d) < tgt:
            doc = _load(f) or {}
            before |= bool(((doc.get("F2") or {}).get("harm_stop") or {}).get("triggered"))
    trig = bool(before or (t is not None and t < hs["t_below"]))
    P = _insample_f2()
    ins = P[P.e].groupby("date").y.agg(["size", "sum"])
    grid = pd.DatetimeIndex(sorted(P.date.unique()))
    window = grid.append(livecal.sessions_between(INSAMPLE_END + pd.Timedelta(days=1), o))[-dm["window_sessions"]:]
    rows = hits = 0
    for d in window:
        if d in ins.index:
            rows, hits = rows + int(ins.loc[d, "size"]), hits + int(ins.loc[d, "sum"])
        elif d in live:
            rows, hits = rows + live[d][0], hits + live[d][1]
    rate = hits / rows if rows else None
    outside = bool(rate is not None and rate < dm["rate_below"])
    return {"drift": {"window": [str(window[0].date()), str(window[-1].date())], "sessions": int(len(window)),
                      "rows": rows, "hits": hits, "rate": rate, "outside_validated_range": outside},
            "harm_stop": {"sample_sessions_counted": len(gains), "t": t, "triggered": trig},
            "displayed": not trig, "label": "outside validated range" if outside else None}


# --------------------------------------------------------------------------- the layers file

def _part(fn) -> dict:
    try:
        return fn()
    except Exception as e:                       # one layer's failure never loses the others
        return {"computed": False, "error": f"{type(e).__name__}: {e}"}


def _f2_part(q, fl, snap_err, target, o) -> dict:
    if livecal.is_half_day(target):
        return {"computed": False, "why": "half-day target: outside F2's validated domain (no reaction session fell "
                                          "on a half-day in its fit window) and not an F2 sample session; H applies"}
    if fl is None:
        return {"computed": False, "why": snap_err or "no point-in-time earnings snapshot fetched on the origin's "
                                                     "date or later and before the target's open"}
    sp = spec("F2")
    df = f2_q(q, fl, target, sp)
    cnt = guard.count_forecast(float(df.q_F2.sum()), f2_history(), len(df))
    try:
        mon = f2_monitor(o, target)
    except Exception as e:                       # the monitors are display states: q_F2 is still written
        mon = {"displayed": False, "label": None, "drift": None,
               "harm_stop": {"error": f"{type(e).__name__}: {e}"}, "monitor_error": f"{type(e).__name__}: {e}"}
    return {"computed": True, "displayed": mon["displayed"], "label": mon["label"], "params": sp["params"],
            **({"monitor_error": mon["monitor_error"]} if "monitor_error" in mon else {}),
            "reaction_names": sorted(df.index[df.reaction]), "uncertain_names": sorted(df.index[df.uncertain]),
            "timing_filled": fl["timing_filled"], "rows_skipped": fl.get("rows_skipped", []),
            "sum_q_v3": float(df.q_v3.sum()), "sum_q_F2": float(df.q_F2.sum()),
            "count_range_F2": {k: cnt["realized_on_similar_days"][k] for k in ("q05", "q50", "q95", "mean")},
            "count_note": "the F2 count range comes from 2023-11..2026-11-23 with a calendar fetched after "
                          "the fact (data/raw/earnings_calendar.json)",
            "drift": mon["drift"], "harm_stop": mon["harm_stop"],
            "stocks": {k: {"q_v3": round(float(r.q_v3), 5), "q_F2": round(float(r.q_F2), 5),
                           "reaction": bool(r.reaction), "uncertain": bool(r.uncertain)}
                       for k, r in df.sort_values("q_F2", ascending=False).iterrows()}}


def _h_part(s, q, o, target) -> dict:
    if not livecal.is_half_day(target):
        return {"computed": False, "why": "the target is a full session"}
    c = spec("H")["params"]["c"]
    i = s.feat.obs.dates.get_loc(o)
    cols = list(s.feat.obs.tickers)
    alpha = pd.DataFrame(s.sig.alpha[i], index=cols).loc[q.index].to_numpy()
    qh = pd.Series(h_q(alpha, s.spec, c), index=q.index)
    counts, _ = forecast.history()
    sim, info = guard.analog_counts(float(q.sum()), counts, len(q))
    r = float(qh.sum() / q.sum())
    return {"computed": True, "c": c, "sum_q_v3": float(q.sum()), "sum_q_half": float(qh.sum()),
            "thinning_ratio": r, "analogs": info, "count_range_half_day": thinned_counts(sim, r),
            "outside_validated_domain": bool(float(s.mk.loc[o, "M_pct"]) >= 1.5),
            "zero_rate_note": "q_half keeps v3's full-day zero rate (0.200); 28% of the fitting half-days' "
                              "stock-days had no drawdown",
            "stocks_q_half": {k: round(float(v), 5) for k, v in qh.sort_values(ascending=False).items()}}


def _v1_part(s, q, t0, fl, o) -> dict:
    if fl is None:
        E5 = pd.Series(False, index=q.index)
        U5 = pd.Series(True, index=q.index)            # no snapshot: no h = 5 layer (never E = 0)
    else:
        E5 = pd.Series({k: True for k in fl["verified"]}).reindex(q.index).fillna(False).astype(bool)
        U5 = pd.Series({k: True for k in fl["uncertain"]}).reindex(q.index).fillna(False).astype(bool) & ~E5
    sv = spec("V1")
    i = s.feat.obs.dates.get_loc(o)
    sig_row = pd.Series(s.feat.sigma[i], index=list(s.feat.obs.tickers)).loc[q.index]
    vf = v1_forecast(sig_row, t0[["P_calm", "P_stressed", "P_panic"]], E5, U5, s.spec, sv)
    return {"computed": True, "params": sv["params"], "earnings_in_next_5": sorted(E5.index[E5]),
            "h5_not_computed_for": sorted(U5.index[U5]) if fl is not None else "all (no snapshot)",
            "median_vol_ann": {f"{w}_{h}": (None if vf[c].notna().sum() == 0 else float(vf[c].median()))
                               for h in (5, 20) for w, c in (("yardstick", f"vol_{h}_ann"),
                                                             ("layer", f"vol_v1_{h}_ann"))},
            "stocks": {k: {kk: (None if not np.isfinite(vv) else float(vv)) for kk, vv in r.items()}
                       for k, r in vf.iterrows()}}


def make(target: str, written_utc=None) -> dict:
    """The layers for ``target`` from its stored guarded forecast. Refuses at or after the target's open
    (wall clock). ``written_utc`` (tests only) may not be later than the clock."""
    target = livecal.canon(target)
    wall = livecal.now_utc()
    opens = livecal.open_utc(target)
    if wall >= opens:
        raise SystemExit(f"{target} opened at {livecal.iso(opens)}; a layers file is written before its target "
                         f"session opens")
    written = wall if written_utc is None else livecal.utc(written_utc)
    if written > wall:
        raise ValueError("written_utc is later than the clock")
    if pd.Timestamp(target) in livecal.closures():
        raise SystemExit(f"{target} is a declared closure (config/live_closures.json); it is no target")
    fpath = OUT / f"forecast_{target}.json"
    if not fpath.exists():
        raise SystemExit(f"no guarded forecast for {target} yet: run guard.py forecast first (nothing written)")
    fc = json.loads(fpath.read_text())
    if target >= livecal.GUARDED_FROM and not ("made_at_utc" in fc and "guards" in fc):
        raise SystemExit(f"the forecast for {target} was not written by guard.py forecast; no layers file")
    origin = fc["made_from_close_of"]
    s = guard.live_state(fc["data"]["source"])
    bad = guard.broken(s.guard)
    if bad:
        raise SystemExit("the panel is broken: " + "; ".join(bad))
    if str(s.st["date"].max().date()) != origin:
        raise SystemExit(f"the {fc['data']['source']} panel now ends {s.st['date'].max().date()}, not at the "
                         f"forecast's origin {origin}; compute the layers right after the forecast")
    o = pd.Timestamp(origin)
    t0 = s.st[s.st["date"] == o].set_index("ticker")
    q = t0["q_next"]
    stored = pd.Series(fc["stocks_q_next"])
    if not np.allclose(q.reindex(stored.index).round(4), stored, atol=1e-4):
        raise SystemExit("the recomputed q_next differs from the stored forecast's")
    now = livecal.iso(written)
    snap = fl = snap_err = None
    seen: dict = {}
    try:
        snap = earnings_pit.snapshot_for(o, now, target, report=seen)
        if snap is not None:
            fl = earnings_pit.flags(snap["rows_data"], o)
    except (Exception, SystemExit) as e:             # recorded: F2 and V1's h = 5 term are not computed
        fl, snap_err = None, f"{type(e).__name__}: {e}"
    out = {"target_session": target, "made_from_close_of": origin, "written_utc": now,
           "target_open_utc": livecal.iso(opens),
           "headline": "v3's raw q and the committed yardstick; the layers are display only until their "
                       "prospective tests pass (docs/LAYERS.md)",
           "specs": {k: {"file": str(SPEC[k].relative_to(ROOT)), "sha256": livecal.sha256(SPEC[k])} for k in SPEC},
           "provenance": provenance(),
           "earnings_snapshot": None if snap is None else {k: snap[k] for k in ("file", "sha256", "fetched_utc",
                                                                                "start_date", "days")}}
    if seen.get("rejected"):
        out["earnings_snapshots_not_used"] = seen["rejected"]
    if snap_err:
        out["earnings_snapshot_error"] = snap_err
    out["F2"] = _part(lambda: _f2_part(q, fl, snap_err, target, o))
    out["H"] = _part(lambda: _h_part(s, q, o, target))
    out["V1"] = _part(lambda: _v1_part(s, q, t0, fl, o))
    return out


def write_layers(target: str) -> Path:
    target = livecal.canon(target)
    path = OUT / f"layers_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; layers are written once, before the target session")
    _refuse_unless_writable()
    doc = make(target)
    done = livecal.now_utc()                     # the state took time: the write time counts
    if done >= livecal.open_utc(target):
        raise SystemExit(f"{target} opened at {doc['target_open_utc']} before the layers file was written; "
                         f"nothing written")
    doc["started_utc"], doc["written_utc"] = doc["written_utc"], livecal.iso(done)
    path.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    return path


# --------------------------------------------------------------------------- scoring

def score_tail(target: str) -> dict | None:
    """F2 and H on the target, on exactly the guarded score's stocks (forecast and one-session x).
    None when the target has no layers file."""
    lp = OUT / f"layers_{target}.json"
    if not lp.exists():
        return None
    lay = json.loads(lp.read_text())
    sp = OUT / f"score_{target}_guarded.json"
    if not sp.exists():
        raise SystemExit(f"{target}: waits for its guarded score (guard.py score); nothing written")
    sc = json.loads(sp.read_text())
    fc = json.loads((OUT / f"forecast_{target}.json").read_text())
    if "scoreable" not in sc or (sc.get("guard") or {}).get("rule") != guard.RULE:
        raise SystemExit(f"score_{target}_guarded.json is not a first score written by guard.py; not scored")
    out = {"target_session": target, "scored_at_utc": livecal.iso(livecal.now_utc()), "code": livecal.code_info(),
           "layers_file": {k: lay.get(k) for k in ("written_utc", "target_open_utc", "earnings_snapshot", "provenance")},
           "guarded_score": {"scoreable": sc["scoreable"], "void": bool(sc.get("void")),
                             "target_bars": sc.get("target_bars"), "code": sc.get("code"),
                             "scored_at_utc": sc.get("scored_at_utc")},
           "scoreable": bool(sc["scoreable"]) and not sc.get("void")}
    if sc.get("void"):
        out["void"] = True
        return out
    if sc.get("realized_count_ge_3sigma") is None:          # unscoreable, no realized numbers
        return out
    names = sorted(set(fc["stocks_q_next"]) - set(sc["guard"]["left_out"]))
    y = pd.Series(0.0, index=names)
    y[[k for k in sc["stocks_hit"] if k in y.index]] = 1.0
    out.update({"stocks": len(names), "hits": int(y.sum())})
    F2 = lay.get("F2") or {}
    if F2.get("computed"):
        st = F2["stocks"]
        q0 = np.array([st[k]["q_v3"] for k in names])
        q2 = np.array([st[k]["q_F2"] for k in names])
        e = np.array([st[k]["reaction"] for k in names], bool)
        out["F2"] = {"log_loss_gain": float(np.mean(_ll(q2, y.values) - _ll(q0, y.values))),
                     "brier_gain": float(np.mean((q0 - y.values) ** 2 - (q2 - y.values) ** 2)),
                     "reaction_rows": int(e.sum()), "reaction_hits": int(y.values[e].sum()),
                     "displayed": bool(F2.get("displayed", True))}
    H = lay.get("H") or {}
    if H.get("computed"):
        qh = np.array([H["stocks_q_half"].get(k, np.nan) for k in names])
        q0 = np.array([fc["stocks_q_next"][k] for k in names])
        out["H"] = {"brier_v3": float(np.mean((q0 - y.values) ** 2)), "brier_half": float(np.nanmean((qh - y.values) ** 2)),
                    "brier_climatology": float(np.mean((0.0338 - y.values) ** 2)),
                    "sum_q_v3": float(q0.sum()), "sum_q_half": float(np.nansum(qh)), "realized": int(y.sum())}
    return out


def write_tail_score(target: str) -> Path | None:
    target = livecal.canon(target)
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / f"tail_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; written once")
    if not (OUT / f"layers_{target}.json").exists():
        return None
    _refuse_unless_writable()
    res = score_tail(target)
    if res is None:
        return None
    path.write_text(json.dumps(res, indent=1) + "\n")
    return path


def write_pending_tails() -> dict:
    """Tail-score every target that has a layers file and a first guarded score but no tail score."""
    out = {}
    for d, _ in layers_files():
        if (SCORES / f"tail_{d}.json").exists() or not (OUT / f"score_{d}_guarded.json").exists():
            continue
        try:
            out[d] = str(write_tail_score(d))
        except SystemExit as e:
            out[d] = f"waits or refused: {e}"
    return out


def score_vol(states: dict | None = None, now=None) -> list[Path]:
    """V1 for every stored origin whose h-session window is complete, final and not yet scored, on the
    forecast's own source (Robinhood: once its saved bars are final through the window, with the declared
    Yahoo fallback; livecal.bars_source) and the gap-masked returns (a masked stock-day leaves its window
    out). Windows run over live sessions."""
    SCORES.mkdir(parents=True, exist_ok=True)
    states = {} if states is None else states
    done = []
    closed = livecal.closures()
    checked = False
    for d, f in layers_files():
        if pd.Timestamp(d) in closed:
            continue                                       # void: its origin is scored from the next target's file
        lay = _load(f) or {}
        v1 = lay.get("V1") or {}
        if not v1.get("computed"):
            continue
        o = pd.Timestamp(lay["made_from_close_of"])
        source = json.loads((OUT / f"forecast_{lay['target_session']}.json").read_text())["data"]["source"]
        for h in (5, 20):
            path = SCORES / f"vol_h{h}_{o.date()}.json"
            if path.exists():
                continue
            win = livecal.sessions_after(o, h)
            if not livecal.final(win[-1], now):
                continue
            names = sorted(k for k, v in v1["stocks"].items() if v.get(f"F_{h}") is not None and v.get(f"Fv1_{h}") is not None)
            try:
                use, bars = livecal.bars_source(source, win[-1], names, now)
            except SystemExit as e:
                print(f"vol_h{h}_{o.date()}: waits ({e})", file=sys.stderr)
                continue
            if use not in states:
                states[use] = guard.live_state(use)
            state = states[use]
            if guard.broken(state.guard, through=win[-1]):
                print(f"vol_h{h}_{o.date()}: waits (the {use} panel is broken: {guard.broken(state.guard, win[-1])})",
                      file=sys.stderr)
                continue
            if use == "robinhood" and pd.Timestamp(state.report.get("last_robinhood_session") or "1900-01-01") < win[-1]:
                print(f"vol_h{h}_{o.date()}: waits (Robinhood's own bars end {state.report.get('last_robinhood_session')})",
                      file=sys.stderr)
                continue
            if not checked:
                _refuse_unless_writable()
                checked = True
            dates = state.feat.obs.dates
            if o not in dates:
                continue
            i = dates.get_loc(o)
            if not dates[i + 1:i + 1 + h].equals(win):
                continue                                   # a session of the window is not in the panel yet
            cols = list(state.feat.obs.tickers)
            r = pd.DataFrame(state.feat.r[i + 1:i + 1 + h], columns=cols)
            rv = (r ** 2).sum(min_count=h)
            rows = []
            for k in names:
                v = v1["stocks"][k]
                y = rv.get(k, np.nan)
                if not np.isfinite(y) or y <= 0:
                    continue
                rows.append((k, v[f"F_{h}"], v[f"Fv1_{h}"], y))
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=["ticker", "F", "Fl", "y"])
            qf = lambda f: df.y / f - np.log(df.y / f) - 1
            res = {"origin": str(o.date()), "h": h, "source": source, "window": [str(d.date()) for d in win],
                   "target_bars": bars, "stocks": int(len(df)),
                   "qlike_yardstick": float(qf(df.F).mean()), "qlike_layer": float(qf(df.Fl).mean()),
                   "diff_layer_minus_yardstick": float((qf(df.Fl) - qf(df.F)).mean()),
                   "scored_at_utc": livecal.iso(livecal.now_utc() if now is None else now), "code": livecal.code_info(),
                   "layers": {"file": f.name, "target_session": lay["target_session"],
                              **{k: lay.get(k) for k in ("written_utc", "target_open_utc", "earnings_snapshot",
                                                         "provenance")}}}
            path.write_text(json.dumps(res, indent=1) + "\n")
            done.append(path)
    return done


# --------------------------------------------------------------------------- the declared read

def lock(reason: str) -> dict:
    """Declare the current code version of the layers' tests (append-only config/layers_lock.json).
    The code and the specs must be committed; the specs never change once declared."""
    if not reason or not reason.strip():
        raise SystemExit("a code version is declared with a reason")
    files = [*livecal.LOCKED_CODE, *(str(p.relative_to(ROOT)) for p in SPEC.values()), *livecal.DIRTY_SCOPE]
    st = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT,
                        capture_output=True, text=True, check=True).stdout.strip()
    if st:
        raise SystemExit(f"commit the code, the specs and the lock first ({', '.join(livecal.DIRTY_SCOPE)} must be "
                         f"clean, untracked files included):\n{st}")
    if livecal.code_info()["dirty"] is not False:
        raise SystemExit("git cannot tell whether research/live, config and src/fearsignal are committed")
    view = livecal.lock_view()
    if view is not None and view["problems"]:
        raise SystemExit("config/layers_lock.json: " + "; ".join(view["problems"]))
    doc = lock_doc() or {
        "what": "The declared versions of the code that defines the live layers' prospective tests "
                "(docs/LAYERS.md, What counts). Append-only.",
        "rule": "A layers, tail or vol file (and the guarded score a tail score uses) counts in a read only if "
                "its specs are the ones below and the code it records is a version that took effect before the "
                "file was written: declared here, and this file committed, before it. A new version is declared "
                "with `layers.py lock --reason TEXT` from committed code, and this file is committed right after.",
        "specs_sha256": spec_sha(), "versions": []}
    if doc["specs_sha256"] != spec_sha():
        raise SystemExit("the layer specs differ from the declared ones; they never change inside the samples")
    code = livecal.code_info()
    if any(v["code_sha256"] == code["sha256"] for v in doc["versions"]):
        raise SystemExit("this code version is declared already")
    doc["versions"].append({"number": len(doc["versions"]) + 1, "declared_utc": livecal.iso(livecal.now_utc()),
                            "reason": reason.strip(), "code_sha256": code["sha256"], "git_head": code["git_head"]})
    livecal.LAYERS_LOCK.write_text(json.dumps(doc, indent=1) + "\n")
    return doc["versions"][-1]


READ_GRACE = livecal.FALLBACK_SESSIONS + 1   # sessions after a sample's last bars before the read (see _read_waits)


def _read_waits(last, what: str, now) -> None:
    """The read waits until every file of a sample can exist, not only until its last bars are final. A
    score or vol score waits for Robinhood's bars up to FALLBACK_SESSIONS sessions (then Yahoo's count), so
    the read waits until the READ_GRACE-th session after the sample's last session is final: the routine
    has then had a full session to write the last files."""
    ready = livecal.sessions_after(last, READ_GRACE)[-1]
    if not livecal.final(ready, now):
        raise SystemExit(f"{what} ends {pd.Timestamp(last).date()}; its last files can be written until "
                         f"{ready.date()} has closed, so the read waits until then (run `guard.py score "
                         "--pending`, `layers.py score --pending` and `layers.py score-vol` first)")


def read(now=None, reason: str | None = None) -> dict:
    """The prospective read of each layer, exactly as its spec declares. Refuses until complete, and when
    the lock, the specs or the running code are not the declared ones (unless a reason is given, which
    write_read records)."""
    reason = reason.strip() if reason and reason.strip() else None
    f2 = spec("F2")["prospective"]
    tg = f2_sample()
    _read_waits(tg[-1], "F2's sample", now)
    v1 = spec("V1")["prospective"]
    org = v1_sample()
    for h in (5, 20):
        _read_waits(livecal.sessions_after(org[-1], h)[-1], f"V1 h={h}: the last window", now)
    lockd = livecal.lock_view()
    if lockd is None:
        raise SystemExit("config/layers_lock.json is missing")
    cur = livecal.code_info()
    problems = list(lockd["problems"])
    if spec_sha() != lockd["specs_sha256"]:
        problems.append("the layer specs are not the declared ones")
    if not any(v["code_sha256"] == cur["sha256"] for v in lockd["versions"]):
        problems.append("the code running the read is not a declared version")
    if cur["dirty"] is not False:
        problems.append("research/live or config has uncommitted changes (or git cannot tell)")
    if problems and not reason:
        raise SystemExit("the read refuses: " + "; ".join(problems) + " (a read despite this needs --reason, "
                         "which is recorded)")
    out = {"code": cur, "lock_versions": [{k: v.get(k) for k in ("number", "declared_utc", "effective_utc", "reason")}
                                          for v in lockd["versions"]],
           "problems": problems, "reason": reason}
    rows, missing = [], {}
    for d in tg:
        doc, why = tail_counts(d, lockd)
        if doc is None:
            missing[str(d.date())] = why
        else:
            rows.append(doc["F2"])
    g = ewc([r["log_loss_gain"] for r in rows])
    b = float(np.mean([r["brier_gain"] for r in rows]))
    share = len(missing) / len(tg)
    passed = p_one_sided(g["t"]) < f2["alpha"]
    R = np.array([r["reaction_rows"] for r in rows], float)
    H = np.array([r["reaction_hits"] for r in rows], float)
    rate = float(H.sum() / R.sum()) if R.sum() else float("nan")
    n = len(rows)
    se = float(np.sqrt(np.sum((H - rate * R) ** 2) * n / max(n - 1, 1)) / R.sum()) if R.sum() else float("nan")
    out["F2"] = {"log_loss_gain": g, "p": p_one_sided(g["t"]), "brier_gain": b, "missing_sessions": missing,
                 "impaired": share > f2["max_missing_share"], "passed": bool(passed),
                 "promote": bool(passed and b > 0 and share <= f2["max_missing_share"]),
                 "reaction_hit_rate": {"rows": int(R.sum()), "hits": int(H.sum()), "rate": rate,
                                       "se_session_clustered": se, "p_E": spec("F2")["params"]["p_E"]}}
    res = {}
    for h in (5, 20):
        ds, miss = [], {}
        for d in org:
            doc, why = vol_counts(d, h, lockd)
            if doc is None:
                miss[str(d.date())] = why
            else:
                ds.append(doc["diff_layer_minus_yardstick"])
        e = ewc(-np.asarray(ds))                         # positive favours the layer
        res[h] = {"qlike_diff": -e["mean"], "se": e["se"], "t_layer_better": e["t"], "p": p_one_sided(e["t"]),
                  "origins_scored": len(ds), "missing_origins": miss,
                  "impaired": len(miss) / len(org) > v1["max_missing_share"]}
    out["V1_code_versions_counted"] = sorted({_version_of(doc, lockd) for d in org for h in (5, 20)
                                              for doc in [vol_counts(d, h, lockd)[0]] if doc is not None})
    ps = sorted(((res[h]["p"], h) for h in res))
    alpha, holm = v1["alpha"], {}
    for k, (p, h) in enumerate(ps):                      # Holm, step-down, over h = 5 and 20
        holm[h] = p <= alpha / (len(ps) - k) and all(holm.get(hh, True) for _, hh in ps[:k])
    for h in res:
        res[h]["passed_holm"] = bool(holm[h])
    out["V1"] = res
    return out


def _version_of(doc: dict, lockd: dict) -> int | None:
    code = (doc.get("code") or {}).get("sha256")
    return next((v.get("number") for v in lockd["versions"] if v["code_sha256"] == code), None)


def write_read(now=None, reason: str | None = None, rerun_reason: str | None = None) -> Path:
    """The read, written once to outputs/live/layers_read.json (with its code, lock versions, problems
    and reason). A second read needs a rerun reason and is written as layers_read_r<k>.json."""
    path = READ
    if READ.exists():
        if not (rerun_reason and rerun_reason.strip()):
            raise SystemExit(f"{READ} exists; the read is made once (a rerun needs --rerun-reason)")
        k = 2
        while (OUT / f"layers_read_r{k}.json").exists():
            k += 1
        path = OUT / f"layers_read_r{k}.json"
    res = read(now=now, reason=reason)
    res["read_at_utc"] = livecal.iso(livecal.now_utc() if now is None else now)
    if path != READ:
        res["rerun"] = {"reason": rerun_reason.strip(), "earlier": sorted(f.name for f in OUT.glob("layers_read*.json"))}
    path.write_text(json.dumps(res, indent=1, default=float) + "\n")
    return path


def contradictions(path, cover=None) -> dict:
    """Reported, not gated: the share of the F2 flags committed in the layers files (reaction_names) that a
    calendar fetched later contradicts. ``path``: a saved connector result (a snapshot file of
    earnings_pit, or any file with data.results or rows) fetched after the sample. Only targets whose
    reports the calendar covers count (from a week before the origin through the target): ``cover``
    (first, last date), or the snapshot's own window. Targets that became declared closures are skipped."""
    doc = json.loads(Path(path).read_text())
    rows = ((doc.get("payload") or doc).get("data") or {}).get("results") if ("payload" in doc or "data" in doc) \
        else doc.get("rows")
    inp = doc.get("input") or {}
    if cover is None:
        if not (inp.get("start_date") and inp.get("days")):
            raise SystemExit("the file records no calendar window (input.start_date, days); give --from and --to")
        cover = earnings_pit._window(inp)
    lo, hi = pd.Timestamp(cover[0]), pd.Timestamp(cover[1])
    closed = livecal.closures()
    flagged, contra, missed, outside = 0, [], [], []
    for d, f in layers_files():
        lay = _load(f) or {}
        F2 = lay.get("F2") or {}
        if not F2.get("computed") or pd.Timestamp(d) in closed:
            continue
        tgt = lay["target_session"]
        if not (lo <= pd.Timestamp(lay["made_from_close_of"]) - pd.Timedelta(days=7) and pd.Timestamp(tgt) <= hi):
            outside.append(tgt)                        # the later calendar does not cover this target's reports
            continue
        later = earnings_pit.flags(rows, lay["made_from_close_of"], horizon=1)
        react = {k for k, v in later["verified"].items() if tgt in v}
        fl = set(F2["reaction_names"])
        flagged += len(fl)
        contra += [(tgt, k) for k in sorted(fl - react)]
        missed += [(tgt, k) for k in sorted(react - fl - set(F2.get("uncertain_names", [])))]
    return {"calendar": {"file": str(path), "sha256": livecal.sha256(Path(path)),
                         "covers": [str(lo.date()), str(hi.date())]}, "flags": flagged,
            "contradicted": len(contra), "share_contradicted": len(contra) / flagged if flagged else 0.0,
            "contradicted_flags": contra, "reactions_not_flagged": missed, "targets_not_covered": outside}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("forecast")
    p.add_argument("--target", required=True)
    p = sub.add_parser("score")
    g1 = p.add_mutually_exclusive_group(required=True)
    g1.add_argument("--target")
    g1.add_argument("--pending", action="store_true")
    sub.add_parser("score-vol")
    rd = sub.add_parser("read")
    rd.add_argument("--reason", default=None)
    rd.add_argument("--rerun-reason", default=None)
    lk = sub.add_parser("lock")
    lk.add_argument("--reason", required=True)
    ct = sub.add_parser("contradictions")
    ct.add_argument("file")
    ct.add_argument("--from", dest="lo", default=None)
    ct.add_argument("--to", dest="hi", default=None)
    a = ap.parse_args()
    if a.cmd == "forecast":
        print("wrote", write_layers(a.target))
    elif a.cmd == "score" and a.pending:
        print(json.dumps(write_pending_tails(), indent=1))
    elif a.cmd == "score":
        p = write_tail_score(a.target)
        print(f"no layers file for {a.target}; nothing to score" if p is None else f"wrote {p} {p.read_text()}")
    elif a.cmd == "score-vol":
        print([str(p) for p in score_vol()])
    elif a.cmd == "lock":
        print(json.dumps(lock(a.reason), indent=1))
    elif a.cmd == "contradictions":
        cov = (a.lo, a.hi) if a.lo and a.hi else None
        print(json.dumps(contradictions(a.file, cov), indent=1, default=str))
    else:
        p = write_read(reason=a.reason, rerun_reason=a.rerun_reason)
        print("wrote", p, p.read_text())
