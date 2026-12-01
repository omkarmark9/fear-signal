"""Model 1's live layers (docs/LAYERS.md): F2 and H on q_next, V1 on the sizing yardstick.

Display and scoring only. v3's raw q stays the number that is scored, flagged and pre-registered,
and the yardstick stays the one the trading model sizes with, until a layer passes its own
prospective test, declared in its spec (config/layer_*.json) before its first session.

  python research/live/layers.py forecast --target D   after guard.py forecast; writes outputs/live/layers_<D>.json
  python research/live/layers.py score --target D      after D's guarded score; writes outputs/live/layer_scores/
  python research/live/layers.py score-vol             V1 for every stored origin whose windows are complete
  python research/live/layers.py read                  the declared prospective read (refuses until complete)
"""

from __future__ import annotations

import argparse
import json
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
from fearsignal import forecast, frozen  # noqa: E402
from fearsignal.trading import calendar, sizing  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "live"
SCORES = OUT / "layer_scores"
SPEC = {"F2": ROOT / "config/layer_earnings_f2.json", "H": ROOT / "config/layer_halfday_h.json",
        "V1": ROOT / "config/layer_vol_v1.json"}
CLIP = 1e-6
EWC_NU = 8


def spec(name: str) -> dict:
    return json.loads(SPEC[name].read_text())


# --------------------------------------------------------------------------- statistics

def ewc(d) -> dict:
    """Mean, EWC long-run s.e. with nu cosine terms (Lazarus, Lewis, Stock & Watson 2018), and t.
    Reference distribution: Student t with nu degrees of freedom."""
    d = np.asarray(d, float)
    T = len(d)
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


def f2_history() -> pd.DataFrame:
    """In-sample daily (sum of F2's q, realized count), 2023-11..2026-11-23, with the stored calendar
    (fetched after the fact). The F2 count line's similar-day range comes from it."""
    import fit_layers as FL
    v = FL.v3_tables()
    E = FL.reaction_sessions(v["grid"], v["tickers"])
    P = FL.tail_pairs(v)
    P = P[(P.date >= FL.F2_FROM) & (P.date <= FL.END)].copy()
    sp = spec("F2")["params"]
    e = E.to_numpy()[P.t, P.n]
    P["q2"] = np.where(e, sp["p_E"], expit(logit(np.clip(P.q, CLIP, 1 - CLIP)) + sp["d_N"]))
    g = P.groupby("date")
    return pd.DataFrame({"pred": g.q2.sum(), "real": g.y.sum()})


def make(target: str, written_utc: str | None = None) -> dict:
    fc = json.loads((OUT / f"forecast_{target}.json").read_text())
    origin = fc["made_from_close_of"]
    s = guard.live_state(fc["data"]["source"])
    if str(s.st["date"].max().date()) != origin:
        raise SystemExit(f"the {fc['data']['source']} panel now ends {s.st['date'].max().date()}, not at the "
                         f"forecast's origin {origin}; compute the layers right after the forecast")
    o = pd.Timestamp(origin)
    t0 = s.st[s.st["date"] == o].set_index("ticker")
    q = t0["q_next"]
    stored = pd.Series(fc["stocks_q_next"])
    if not np.allclose(q.reindex(stored.index).round(4), stored, atol=1e-4):
        raise SystemExit("the recomputed q_next differs from the stored forecast's")
    now = written_utc or pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    snap = earnings_pit.snapshot_for(o, now)
    sp3 = s.spec
    out = {"target_session": target, "made_from_close_of": origin, "written_utc": now,
           "headline": "v3's raw q and the committed yardstick; the layers are display only until their "
                       "prospective tests pass (docs/LAYERS.md)",
           "specs": {k: {"file": str(SPEC[k].relative_to(ROOT)),
                         "sha256": __import__("hashlib").sha256(SPEC[k].read_bytes()).hexdigest()} for k in SPEC},
           "earnings_snapshot": None if snap is None else {k: snap[k] for k in ("file", "sha256", "fetched_utc",
                                                                                "start_date", "days")}}
    # F2
    if snap is None:
        out["F2"] = {"computed": False, "why": "no point-in-time earnings snapshot for this forecast"}
        fl = None
    else:
        fl = earnings_pit.flags(snap["rows_data"], o)
        sp = spec("F2")
        df = f2_q(q, fl, target, sp)
        hist = f2_history()
        cnt = guard.count_forecast(float(df.q_F2.sum()), hist, len(df))
        out["F2"] = {"computed": True, "params": sp["params"],
                     "reaction_names": sorted(df.index[df.reaction]), "uncertain_names": sorted(df.index[df.uncertain]),
                     "timing_filled": fl["timing_filled"],
                     "sum_q_v3": float(df.q_v3.sum()), "sum_q_F2": float(df.q_F2.sum()),
                     "count_range_F2": {k: cnt["realized_on_similar_days"][k] for k in ("q05", "q50", "q95", "mean")},
                     "count_note": "the F2 count range comes from 2023-11..2026-11-23 with a calendar fetched after "
                                   "the fact (data/raw/earnings_calendar.json)",
                     "stocks": {k: {"q_v3": round(float(r.q_v3), 5), "q_F2": round(float(r.q_F2), 5),
                                    "reaction": bool(r.reaction), "uncertain": bool(r.uncertain)}
                                for k, r in df.sort_values("q_F2", ascending=False).iterrows()}}
    # H
    if pd.Timestamp(target) in forecast.HALF_DAYS:
        c = spec("H")["params"]["c"]
        i = s.feat.obs.dates.get_loc(o)
        cols = list(s.feat.obs.tickers)
        alpha = pd.DataFrame(s.sig.alpha[i], index=cols).loc[q.index].to_numpy()
        qh = pd.Series(h_q(alpha, sp3, c), index=q.index)
        counts, _ = forecast.history()
        sim, info = guard.analog_counts(float(q.sum()), counts, len(q))
        r = float(qh.sum() / q.sum())
        out["H"] = {"computed": True, "c": c, "sum_q_v3": float(q.sum()), "sum_q_half": float(qh.sum()),
                    "thinning_ratio": r, "analogs": info,
                    "count_range_half_day": thinned_counts(sim, r),
                    "outside_validated_domain": bool(float(s.mk.loc[o, "M_pct"]) >= 1.5),
                    "stocks_q_half": {k: round(float(v), 5) for k, v in qh.sort_values(ascending=False).items()}}
    else:
        out["H"] = {"computed": False, "why": "the target is a full session"}
    # V1
    if fl is None:
        E5 = pd.Series(False, index=q.index)
        U5 = pd.Series(True, index=q.index)            # no snapshot: no h = 5 layer (never E = 0)
    else:
        E5 = pd.Series({k: True for k in fl["verified"]}).reindex(q.index).fillna(False).astype(bool)
        U5 = pd.Series({k: True for k in fl["uncertain"]}).reindex(q.index).fillna(False).astype(bool) & ~E5
    sv = spec("V1")
    i = s.feat.obs.dates.get_loc(o)
    sig_row = pd.Series(s.feat.sigma[i], index=list(s.feat.obs.tickers)).loc[q.index]
    P = t0[["P_calm", "P_stressed", "P_panic"]]
    vf = v1_forecast(sig_row, P, E5, U5, sp3, sv)
    out["V1"] = {"computed": True, "params": sv["params"], "earnings_in_next_5": sorted(E5.index[E5]),
                 "h5_not_computed_for": sorted(U5.index[U5]) if fl is not None else "all (no snapshot)",
                 "median_vol_ann": {f"{w}_{h}": (None if vf[c].notna().sum() == 0 else float(vf[c].median()))
                                    for h in (5, 20) for w, c in (("yardstick", f"vol_{h}_ann"),
                                                                  ("layer", f"vol_v1_{h}_ann"))},
                 "stocks": {k: {kk: (None if not np.isfinite(vv) else float(vv)) for kk, vv in r.items()}
                            for k, r in vf.iterrows()}}
    return out


def write_layers(target: str) -> Path:
    path = OUT / f"layers_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; layers are written once, before the target session")
    doc = make(target)
    path.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    return path


# --------------------------------------------------------------------------- scoring

def score_tail(target: str) -> dict:
    """F2 and H on the target, on exactly the guarded score's stocks (forecast and one-session x)."""
    lay = json.loads((OUT / f"layers_{target}.json").read_text())
    sc = json.loads((OUT / f"score_{target}_guarded.json").read_text())
    fc = json.loads((OUT / f"forecast_{target}.json").read_text())
    names = sorted(set(fc["stocks_q_next"]) - set(sc["guard"]["left_out"]))
    y = pd.Series(0.0, index=names)
    y[[k for k in sc["stocks_hit"] if k in y.index]] = 1.0
    out = {"target_session": target, "scoreable": sc.get("scoreable", True), "stocks": len(names), "hits": int(y.sum())}
    if lay["F2"]["computed"]:
        st = lay["F2"]["stocks"]
        q0 = np.array([st[k]["q_v3"] for k in names])
        q2 = np.array([st[k]["q_F2"] for k in names])
        e = np.array([st[k]["reaction"] for k in names])
        out["F2"] = {"log_loss_gain": float(np.mean(_ll(q2, y.values) - _ll(q0, y.values))),
                     "brier_gain": float(np.mean((q0 - y.values) ** 2 - (q2 - y.values) ** 2)),
                     "reaction_rows": int(e.sum()), "reaction_hits": int(y.values[e].sum())}
    if lay["H"]["computed"]:
        qh = np.array([lay["H"]["stocks_q_half"].get(k, np.nan) for k in names])
        q0 = np.array([fc["stocks_q_next"][k] for k in names])
        out["H"] = {"brier_v3": float(np.mean((q0 - y.values) ** 2)), "brier_half": float(np.nanmean((qh - y.values) ** 2)),
                    "brier_climatology": float(np.mean((0.0338 - y.values) ** 2)),
                    "sum_q_v3": float(q0.sum()), "sum_q_half": float(np.nansum(qh)), "realized": int(y.sum())}
    return out


def write_tail_score(target: str) -> Path:
    SCORES.mkdir(parents=True, exist_ok=True)
    path = SCORES / f"tail_{target}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; written once")
    path.write_text(json.dumps(score_tail(target), indent=1) + "\n")
    return path


def score_vol(states: dict | None = None) -> list[Path]:
    """V1 for every stored origin whose h-session window is complete and not yet scored, on the
    forecast's own source and the gap-masked returns (a masked stock-day leaves its window out)."""
    SCORES.mkdir(parents=True, exist_ok=True)
    states = {} if states is None else states
    done = []
    for f in sorted(OUT.glob("layers_*.json")):
        lay = json.loads(f.read_text())
        o = pd.Timestamp(lay["made_from_close_of"])
        source = json.loads((OUT / f"forecast_{lay['target_session']}.json").read_text())["data"]["source"]
        for h in (5, 20):
            path = SCORES / f"vol_h{h}_{o.date()}.json"
            if path.exists():
                continue
            if source not in states:
                states[source] = guard.live_state(source)
            state = states[source]
            dates = state.feat.obs.dates
            if o not in dates or dates.get_loc(o) + h >= len(dates):
                continue
            i = dates.get_loc(o)
            win = calendar.sessions(pd.DatetimeIndex([o]), n_future=h)[1:]
            if not dates[i + 1:i + 1 + h].equals(win):
                continue                                   # a session of the window is not in the panel yet
            cols = list(state.feat.obs.tickers)
            r = pd.DataFrame(state.feat.r[i + 1:i + 1 + h], columns=cols)
            rv = (r ** 2).sum(min_count=h)
            rows = []
            for k, v in lay["V1"]["stocks"].items():
                F, Fl = v.get(f"F_{h}"), v.get(f"Fv1_{h}")
                y = rv.get(k, np.nan)
                if F is None or Fl is None or not np.isfinite(y) or y <= 0:
                    continue
                rows.append((k, F, Fl, y))
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=["ticker", "F", "Fl", "y"])
            qf = lambda f: df.y / f - np.log(df.y / f) - 1
            res = {"origin": str(o.date()), "h": h, "source": source, "stocks": int(len(df)),
                   "qlike_yardstick": float(qf(df.F).mean()), "qlike_layer": float(qf(df.Fl).mean()),
                   "diff_layer_minus_yardstick": float((qf(df.Fl) - qf(df.F)).mean())}
            path.write_text(json.dumps(res, indent=1) + "\n")
            done.append(path)
    return done


# --------------------------------------------------------------------------- the declared read

def sample_sessions(first: str, n: int) -> pd.DatetimeIndex:
    s = pd.Timestamp(first)
    return pd.DatetimeIndex([s]).append(calendar.sessions(pd.DatetimeIndex([s]), n_future=n - 1)[1:])


def _over(last: pd.Timestamp, now=None) -> bool:
    """True once ``last``'s bars are final (its close plus the settle time has passed)."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return bool(calendar.final([last], now)[0])


def read(now=None) -> dict:
    """The prospective read of each layer, exactly as its spec declares. Refuses until complete."""
    out = {}
    f2 = spec("F2")["prospective"]
    tg = sample_sessions(f2["first_target"], f2["sessions"])
    if not _over(tg[-1], now):
        raise SystemExit(f"F2's sample runs to {tg[-1].date()}; the read waits")
    rows, missing = [], []
    for d in tg:
        p = SCORES / f"tail_{d.date()}.json"
        doc = json.loads(p.read_text()) if p.exists() else None
        if doc is None or "F2" not in doc or not doc.get("scoreable", True):
            missing.append(str(d.date()))              # no snapshot, no score, or unscoreable
            continue
        rows.append(doc["F2"])
    g = ewc([r["log_loss_gain"] for r in rows])
    b = float(np.mean([r["brier_gain"] for r in rows]))
    share_missing = len(missing) / len(tg)
    passed = p_one_sided(g["t"]) < f2["alpha"]
    out["F2"] = {"log_loss_gain": g, "p": p_one_sided(g["t"]), "brier_gain": b, "missing_sessions": missing,
                 "impaired": share_missing > f2["max_missing_share"], "passed": bool(passed),
                 "promote": bool(passed and b > 0 and share_missing <= f2["max_missing_share"])}
    v1 = spec("V1")["prospective"]
    org = sample_sessions(v1["first_origin"], v1["origins"])
    res = {}
    for h in (5, 20):
        last = calendar.sessions(pd.DatetimeIndex([org[-1]]), n_future=h)[-1]
        if not _over(last, now):
            raise SystemExit(f"V1 h={h}: the last window ends {last.date()}; the read waits")
        ds, miss = [], []
        for d in org:
            p = SCORES / f"vol_h{h}_{d.date()}.json"
            if p.exists():
                ds.append(json.loads(p.read_text())["diff_layer_minus_yardstick"])
            else:
                miss.append(str(d.date()))
        e = ewc(-np.asarray(ds))                         # positive favours the layer
        res[h] = {"qlike_diff": -e["mean"], "se": e["se"], "t_layer_better": e["t"], "p": p_one_sided(e["t"]),
                  "origins_scored": len(ds), "missing_origins": miss,
                  "impaired": len(miss) / len(org) > v1["max_missing_share"]}
    ps = sorted(((res[h]["p"], h) for h in res))
    alpha, holm = v1["alpha"], {}
    for k, (p, h) in enumerate(ps):                      # Holm, step-down, over h = 5 and 20
        holm[h] = p <= alpha / (len(ps) - k) and all(holm.get(hh, True) for _, hh in ps[:k])
    for h in res:
        res[h]["passed_holm"] = bool(holm[h])
    out["V1"] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("forecast", "score"):
        p = sub.add_parser(c)
        p.add_argument("--target", required=True)
    sub.add_parser("score-vol")
    sub.add_parser("read")
    a = ap.parse_args()
    if a.cmd == "forecast":
        print("wrote", write_layers(a.target))
    elif a.cmd == "score":
        p = write_tail_score(a.target)
        print("wrote", p, p.read_text())
    elif a.cmd == "score-vol":
        print([str(p) for p in score_vol()])
    else:
        print(json.dumps(read(), indent=1, default=float))
