"""Forward scoring of the edge run files and the promotion tracker (research/edge/PREREG_P.md section 10).

Every run file (outputs/edge/runs/<origin>_<run>.csv) is a forecast logged before its outcome. This module
resolves outcomes from official daily bars once they are known and scores each forecast with proper scoring
rules, for the model (P), the market (Q), the owner's convention (B0) and the K1 challenger:

  exit   the owner's rule from S0 = the official close of the origin session: target (a session high at
         or above 1.20 x S0; a gap-up fills at the open), stop (a close at or below 0.85 x S0), else time exit
         at the recorded exit session. Categorical log score over {target, stop, time} (probabilities
         floored at 1e-4 and renormalised) and the three-outcome Brier score.
  drop   x3_next_session: the next session's low at least 3 sigma_MAD below the origin close (binary);
         front_close_le_level: the close at the front pre-event expiry at or below the recorded level.
  pressure  the ask-2 rows (research/edge/pressres.py): binary log score and Brier per column against the
         official series; the judgmental credit rows resolve from the event log once a check covers the window.
The SMH call rows are not scored here (their outcome needs the option's own quotes along the path).

Outputs: outputs/edge/scores/rows.csv (one row per resolved name-event), outputs/edge/scores/summary.json
(mean paired differences model - market with a moving-block bootstrap over origin dates, calibration in
the large, and the promotion tracker).

Promotion (section 10, fixed): selloff episodes = sessions whose VIX close is >= 1.25 x its prior 50-session
mean, > 5 sessions apart, from the first logged run on; for each, the 3:15pm run of the episode's first day
(else the next session's 6:12am run); d_e = mean over names of (exit log score P - exit log score Q). P may
size trades only when >= 12 episodes are resolved, mean d_e > 0 with t >= 2, and t >= 2 without the most
influential episode. Until then every Kelly column is informational.

  python -m research.edge.scoreedge [--bars FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evalp, evalrun

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
SCORES = ROOT / "outputs" / "edge" / "scores"
UP, DN = 1.20, 0.85
RUN_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}_(am|pm)\.csv$")   # the combined run files only (no dev tags)
FLOOR = 1e-4
MIN_EPISODES, T_MIN = 12, 2.0


def latest_bars(path: str | None = None, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Official daily bars for scoring (Amendment A9): the record's newest bar file by information time
    (data.record_bar_files: daily_<D>_am, written the next morning, outranks daily_<D>_pm; tagged development files
    are never read), a pm file's origin row (the session so far) dropped, and nothing after the last completed
    session (pressres.complete_through, the 16:30 New York rule). An unresolved forecast waits for official bars."""
    if path:
        d = data.load_daily(Path(path))
    else:
        files = data.record_bar_files(ROOT / "data" / "raw" / "edge" / "yahoo_live")
        if not files:
            d = data.load_daily(None)
        else:
            f, origin, run = files[-1]
            d = data.complete_sessions(data.load_daily(f), origin, run)
    if cutoff is None:
        from . import pressres
        cutoff = pressres.complete_through()
    return d[d["date"] <= pd.Timestamp(cutoff).normalize()].reset_index(drop=True)


def resolve_exit(bars: pd.DataFrame, origin: pd.Timestamp, exit_day: pd.Timestamp):
    """(outcome 0/1/2, sessions held, return) or None while unresolved. bars: one name, indexed by date."""
    if origin not in bars.index:
        return None
    s0 = float(bars.loc[origin, "close"])
    after = bars[(bars.index > origin) & (bars.index <= exit_day)]
    for k, (d, r) in enumerate(after.iterrows(), start=1):
        if r["open"] >= UP * s0:
            return 0, k, r["open"] / s0 - 1
        if r["high"] >= UP * s0:
            return 0, k, UP - 1
        if r["close"] <= DN * s0:
            return 1, k, r["close"] / s0 - 1
    if len(after) and after.index[-1] == exit_day:
        return 2, len(after), float(after["close"].iloc[-1]) / s0 - 1
    return None


def cat_scores(p: np.ndarray, y: int) -> tuple[float, float]:
    p = np.asarray(p, float)
    if not np.all(np.isfinite(p)):
        return np.nan, np.nan
    q = np.clip(p, FLOOR, 1.0)
    q = q / q.sum()
    return float(math.log(q[y])), float(np.sum((p / p.sum() - np.eye(3)[y]) ** 2))


def bin_scores(p: float, y: int) -> tuple[float, float]:
    if not np.isfinite(p):
        return np.nan, np.nan
    q = min(max(p, FLOOR), 1 - FLOOR)
    return float(math.log(q) if y else math.log(1 - q)), float((p - y) ** 2)


def score_run(fn: Path, bars: pd.DataFrame, today: pd.Timestamp) -> list:
    t = pd.read_csv(fn)
    if t.empty:
        return []
    wide_fn = fn.with_name(fn.name.replace(".csv", ".wide.csv"))
    wide = pd.read_csv(wide_fn).set_index("name") if wide_fn.exists() else pd.DataFrame()
    run, origin = t["run"].iloc[0], pd.Timestamp(t["origin"].iloc[0])
    out = []
    by = {n: g.set_index("date").sort_index() for n, g in bars.groupby("ticker")}
    for name, g in t[t["section"] == "exit"].groupby("key"):
        ev = g.set_index("event")
        if not {"target", "stop", "time"} <= set(ev.index) or name not in by:
            continue
        ex = pd.Timestamp(ev.loc["target", "exit_day"])
        res = resolve_exit(by[name], origin, ex)
        if res is None:
            continue
        y, days, ret = res
        rec = {"run": run, "origin": origin, "key": name, "section": "exit", "event": "exit3", "y": y,
               "days": days, "ret": ret, "exit_day": ex}
        for col in ("model", "market", "owner", "other"):
            ls, br = cat_scores(ev.loc[["target", "stop", "time"], col].to_numpy(float), y)
            rec[f"ls_{col}"], rec[f"br_{col}"] = ls, br
        out.append(rec)
    for name, g in t[t["section"] == "drop"].groupby("key"):
        if name not in by:
            continue
        b = by[name]
        ev = g.set_index("event")
        if origin not in b.index:
            continue
        s0 = float(b.loc[origin, "close"])
        nxt = b[b.index > origin]
        if "x3_next_session" in ev.index and len(nxt) >= 1 and name in wide.index:
            sm = float(wide.loc[name, "sig_mad"])
            if np.isfinite(sm):
                y = int(float(nxt["low"].iloc[0]) <= s0 * math.exp(-3.0 * sm))
                rec = {"run": run, "origin": origin, "key": name, "section": "drop", "event": "x3_next_session", "y": y}
                for col in ("model", "market", "other"):
                    rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(float(ev.loc["x3_next_session", col]), y)
                out.append(rec)
        if "front_close_le_level" in ev.index and name in wide.index:
            fe = pd.Timestamp(wide.loc[name, "front_expiry"]) if pd.notna(wide.loc[name].get("front_expiry")) else None
            lvl_rel = float(wide.loc[name, "front_level"]) / float(wide.loc[name, "S0"]) if "front_level" in wide else np.nan
            if fe is not None and fe in b.index and np.isfinite(lvl_rel):
                y = int(float(b.loc[fe, "close"]) <= s0 * lvl_rel)
                rec = {"run": run, "origin": origin, "key": name, "section": "drop", "event": "front_close_le_level", "y": y}
                for col in ("model", "market", "other"):
                    rec[f"ls_{col}"], rec[f"br_{col}"] = bin_scores(float(ev.loc["front_close_le_level", col]), y)
                out.append(rec)
    return out


def paired(df: pd.DataFrame, a: str, b: str) -> dict:
    d = df.dropna(subset=[a, b])
    if d.empty:
        return {"n": 0}
    per = (d[a] - d[b]).groupby(d["origin"]).mean().sort_index()
    se = evalrun.block_bootstrap_se(per.to_numpy(), block=13) if len(per) >= 3 else np.nan
    return {"n": int(len(d)), "n_origins": int(len(per)), "mean": float(per.mean()), "se": se,
            "t": float(per.mean() / se) if se and np.isfinite(se) and se > 0 else np.nan}


def promotion(rows: pd.DataFrame, vix: pd.Series, first_origin: pd.Timestamp, section: str = "exit") -> dict:
    """The standing promotion rule on one section's rows (exit: the sizing decision; pressure: the market-
    comparable ask-2 rows, informational)."""
    v = vix.dropna()
    base = v.rolling(50).mean().shift(1)
    days = list(v.index[(v >= 1.25 * base).to_numpy()])
    pos = {d: i for i, d in enumerate(v.index)}
    eps, last = [], None
    for d in days:
        if last is None or pos[d] - pos[last] > 5:
            eps.append(d)
        last = d
    eps = [d for d in eps if d >= first_origin]
    ex = rows[(rows["section"] == section)].dropna(subset=["ls_model", "ls_market"])
    res = []
    for e in eps:
        pm = ex[ex["run"] == f"{e:%Y-%m-%d}_pm"]
        src = "pm"
        if pm.empty:
            nxt = v.index[v.index > e]
            pm = ex[ex["run"] == f"{nxt[0]:%Y-%m-%d}_am"] if len(nxt) else pm
            src = "next_am"
        if len(pm):
            res.append({"episode": str(e.date()), "source": src, "n_names": int(len(pm)),
                        "d": float((pm["ls_model"] - pm["ls_market"]).mean())})
    x = np.array([r["d"] for r in res])
    out = {"episodes": res, "n_resolved": int(len(x)), "rule": f">= {MIN_EPISODES} episodes, mean > 0, t >= {T_MIN}, "
           "and t >= 2 without the most influential episode"}
    if len(x) >= 2:
        t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))
        i = int(np.argmax(np.abs(x - x.mean())))
        xr = np.delete(x, i)
        tr = xr.mean() / (xr.std(ddof=1) / math.sqrt(len(xr))) if len(xr) >= 2 else np.nan
        out.update(mean=float(x.mean()), t=float(t), t_without_most_influential=float(tr))
        out["promoted"] = bool(len(x) >= MIN_EPISODES and x.mean() > 0 and t >= T_MIN and tr >= T_MIN)
    else:
        out["promoted"] = False
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", default=None)
    a = ap.parse_args(argv)
    bars = latest_bars(a.bars)
    today = bars["date"].max()
    files = sorted(f for f in RUNS.glob("2*_*.csv") if RUN_FILE.match(f.name))
    rows = []
    from . import pressres
    S = pressres.Series(pressres.complete_through())
    for fn in files:
        rows.extend(score_run(fn, bars, today))
        t = pd.read_csv(fn)
        if "section" in t and (t["section"] == "pressure").any():
            rows.extend(pressres.score_pressure(t, S))
    SCORES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    summ = {"as_of": str(today.date()), "n_run_files": len(files), "n_resolved": int(len(df))}
    if len(df):
        df.to_csv(SCORES / "rows.csv", index=False, float_format="%.6g")
        df["group"] = np.where(df["section"] == "pressure",
                               df["key"].astype(str) + ":" + df["event"].astype(str).str.replace(r"_by_\d{4}-\d{2}-\d{2}$", "_by_date", regex=True)
                               + ":h" + df.get("h", pd.Series(index=df.index, dtype=float)).map(
                                   lambda v: f"{int(v)}" if pd.notna(v) else ""), df["event"])
        for (sec, evn), g in df.groupby(["section", "group"]):
            k = f"{sec}:{evn}"
            binary = sec in ("drop", "pressure")
            summ[k] = {"n": int(len(g)), "event_rate" if binary else "outcome_freq":
                       (float(g["y"].mean()) if binary else {o: float((g["y"] == i).mean()) for i, o in enumerate(("target", "stop", "time"))}),
                       "logscore": {c: float(g[f"ls_{c}"].mean()) for c in ("model", "market", "owner", "other") if f"ls_{c}" in g and g[f"ls_{c}"].notna().any()},
                       "brier": {c: float(g[f"br_{c}"].mean()) for c in ("model", "market", "owner", "other") if f"br_{c}" in g and g[f"br_{c}"].notna().any()},
                       "model_minus_market_logscore": paired(g, "ls_model", "ls_market"),
                       "model_minus_market_brier_neg": paired(g.assign(nb_model=-g["br_model"], nb_market=-g["br_market"]),
                                                              "nb_model", "nb_market")}
        first = pd.Timestamp(min(f.name[:10] for f in files))
        vix = data.fred("VIXCLS")
        summ["promotion"] = promotion(df, vix, first)
        summ["promotion_pressure_informational"] = promotion(df, vix, first, "pressure")
    else:
        summ["promotion"] = {"n_resolved": 0, "promoted": False}
    # asks 3 and 4 (events, supply): scorex.py, outcomes from closes and outputs/edge/outcomes.csv (A6, A8)
    from . import scorex
    R2, C2, s2 = scorex.score_all(files, bars)
    scorex.write(R2, C2, s2, summ["as_of"])
    summ["events_supply"] = s2
    json.dump(summ, open(SCORES / "summary.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k != "promotion"}, indent=1, default=str)[:3000])
    print("promotion:", json.dumps({k: v for k, v in summ["promotion"].items() if k != "episodes"}, default=str))


if __name__ == "__main__":
    main()
