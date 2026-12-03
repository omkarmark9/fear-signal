"""CW's dev evaluation, 2024-01-02..2025-12-31, run once (research/trading/long/CW.md, section 4).

    python research/trading/long/cw_dev.py --counts-only     # signal-side counts, no return computed
    python research/trading/long/cw_dev.py                   # the single run (needs the committed lock)
    python research/trading/long/cw_dev.py --rerun-reason TEXT

Inputs (4.1): model 1's panel from data.load_dev_panel() (dev.parquet); trade_ohlcv.parquet,
pit_signals.parquet and pit_market.parquet each cut to dates <= 2025-12-31 immediately after reading;
each file's SHA-256 checked against config/trading_inputs.json. holdout.parquet, data.load_live_panel,
signals.fear_features() and backtest.load_inputs() are never called.

The run refuses unless the committed lock matches the files on disk and the tree is clean. Its start
is logged in outputs/trading/long/CW/dev/RUNLOG.md before any return is computed; the four declared
signal counts are reproduced before any return; a mismatch stops the run.

Writes outputs/trading/long/CW/dev/ (dev_result.json, results.md, RUNLOG.md, trial_series.parquet,
daily.parquet, events_CW1.csv, events_CW2.csv) and appends CW1 and CW2 to the new registry
outputs/trading/long/trials.jsonl. v2's and IB's registries are read, never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cw  # noqa: E402
import cw_lock  # noqa: E402

from fearsignal import archive, data as fdata, features, universe  # noqa: E402
from fearsignal.trading import (backtest, engine, families as F, gates, multitest as mt,  # noqa: E402
                                pit as pit_mod, placebo, signals)
from fearsignal.trading.market_data import COLS, PATH as TRADE_PATH  # noqa: E402

ROOT = cw.ROOT
RAW = fdata.RAW
CUT = pd.Timestamp("2025-12-31")
START, END = gates.DEV
OUT = ROOT / "outputs" / "trading" / "long" / "CW" / "dev"
RUNLOG = OUT / "RUNLOG.md"
RESULT = OUT / "dev_result.json"
TRIALS = ROOT / "outputs" / "trading" / "long" / "trials.jsonl"
V2_SERIES = ROOT / "outputs" / "trading" / "v2" / "trial_series.parquet"
IB_SERIES = ROOT / "outputs" / "trading" / "v2" / "ib" / "trial_series.parquet"
INPUT_FILES = ("dev.parquet", "trade_ohlcv.parquet", "pit_signals.parquet", "pit_market.parquet", "pit_refits.json")
EXPECTED = {"CW1": {"events": 190, "signal_days": 21, "2024": 103, "2025": 87, "names": 87},
            "CW2": {"events": 117, "signal_days": 18, "2024": 80, "2025": 37},
            "CW1_without_nd1_block": 197, "DW_H63": 201}
SPA_B = SPA_R = 999
STEPM_B = 4000
N_PLACEBO, PLACEBO_SEED = 1000, 20261202
CAL_REPS, CAL_B, CAL_SEED = 300, 199, 20261202
DELTA_MIN = 2.0e-4                      # 2 bp a day
N_DEV, N_SAMPLE = 502, 484


# ------------------------------------------------------------------------------------------ inputs

def input_hashes() -> dict:
    """SHA-256 of the dev inputs, checked against config/trading_inputs.json (holdout.parquet is not read)."""
    lock = json.loads((ROOT / "config" / "trading_inputs.json").read_text())["sha256"]
    now = {f: hashlib.sha256((RAW / f).read_bytes()).hexdigest() for f in INPUT_FILES}
    bad = {f: (lock.get(f), h) for f, h in now.items() if lock.get(f) != h}
    if bad:
        raise cw_lock.Refused(f"inputs differ from config/trading_inputs.json: {sorted(bad)}")
    return now


def load_prices_dev() -> engine.Prices:
    """market_data.load(None) with the 2025-12-31 cut applied right after the read."""
    long = pd.read_parquet(TRADE_PATH)
    long["date"] = pd.to_datetime(long["date"])
    long = long[long["date"] <= CUT].copy()
    for t, d in universe.table()["trade_start"].dropna().items():
        long = long[~((long["ticker"] == t) & (long["date"] < pd.Timestamp(d)))]
    w = {c: long.pivot(index="date", columns="ticker", values=c).reindex(columns=universe.tickers()) for c in COLS}
    live_day = w["adj_close"].index.isin(archive.sessions(long, "trade"))
    if not live_day.all():
        w = {c: v[live_day] for c, v in w.items()}
    factor = w["adj_close"] / w["close"]
    bad = ~(np.isfinite(w["open"]) & (w["open"] > 0) & np.isfinite(factor) & (factor > 0))
    adj_open = (w["open"] * factor).mask(bad)
    return engine.Prices(adj_open, w["adj_close"], w["close"] * w["volume"], w["close"], w["volume"])


def load_pit_dev() -> pit_mod.PIT:
    """pit_signals and pit_market cut to <= 2025-12-31 right after the read."""
    st = pd.read_parquet(pit_mod.CACHE)
    st["date"] = pd.to_datetime(st["date"])
    st = st[st["date"] <= CUT]
    mk = pd.read_parquet(pit_mod.MARKET_CACHE)
    mk.index = pd.to_datetime(mk.index)
    mk = mk[mk.index <= CUT]
    return pit_mod.PIT(st, mk, json.loads((RAW / "pit_refits.json").read_text()))


def load_dev(check_hashes: bool = True):
    """(rf, prices, hashes): rule features and prices on 2023-01-03..2025-12-31 only."""
    hashes = input_hashes() if check_hashes else None
    panel = fdata.load_dev_panel()
    assert panel.dates.max() <= CUT
    feat = features.compute(panel)
    prices = load_prices_dev()
    assert prices.dates.max() <= CUT
    inp = signals.build(load_pit_dev(), prices)
    rf = signals.rule_features(inp, feat)
    return rf, prices, hashes


# ------------------------------------------------------------------------------------------ counts

def _window(sig: pd.DataFrame, prices, H: int, delay: int = cw.DELAY) -> pd.DataFrame:
    last = gates.last_signal_date(prices.dates, H, delay, END)
    d = pd.to_datetime(sig["date"])
    return sig[(d >= START) & (d <= last)].reset_index(drop=True)


def counts(rule: cw.Rule) -> dict:
    """The declared signal-side counts (CW.md 3.6). No return is computed."""
    p = rule.prices
    out = {}
    for name in cw.ORDER:
        s = _window(rule.entries(name), p, cw.VARIANTS[name])
        y = pd.to_datetime(s["date"]).dt.year.value_counts()
        per = s.groupby("date").size()
        out[name] = {"events": int(len(s)), "signal_days": int(per.size), "2024": int(y.get(2024, 0)),
                     "2025": int(y.get(2025, 0)), "names": int(s["ticker"].nunique()),
                     "max_per_name": int(s["ticker"].value_counts().max()) if len(s) else 0,
                     "first_signal": str(pd.to_datetime(s["date"]).min().date()),
                     "last_signal": str(pd.to_datetime(s["date"]).max().date()),
                     "new_per_cohort": [int(v) for v in per.to_numpy()]}
    out["CW1_without_nd1_block"] = int(len(_window(rule.contrast("CW", 63, block=False), p, 63)))
    out["DW_H63"] = int(len(_window(rule.contrast("DW", 63), p, 63)))
    out["W_H63"] = int(len(_window(rule.contrast("W", 63), p, 63)))
    out["DW_H126"] = int(len(_window(rule.contrast("DW", 126), p, 126)))
    out["W_H126"] = int(len(_window(rule.contrast("W", 126), p, 126)))
    sched = cw.schedule_days(p.dates)
    out["dev_schedule_days"] = [str(d.date()) for d in sched[(sched >= START) & (sched <= END)]]
    # open positions per session (CW1), from the signals alone (entry t+1, exit open t+64)
    s1 = _window(rule.entries("CW1"), p, 63)
    pos = {d: i for i, d in enumerate(p.dates)}
    held = np.zeros(len(p.dates))
    for d in pd.to_datetime(s1["date"]):
        held[pos[d] + 1: pos[d] + 1 + 63] += 1
    w = np.flatnonzero((p.dates >= START) & (p.dates <= END))
    third = pos[pd.Timestamp(out["dev_schedule_days"][2])] + 1
    steady = held[third: w[-1] + 1]
    out["CW1_open_positions"] = {"median_from_third_cohort": float(np.median(steady[steady > 0])),
                                 "max": int(held[w].max())}
    return out


def check_counts(c: dict) -> list[str]:
    bad = []
    for k in ("CW1", "CW2"):
        for f, v in EXPECTED[k].items():
            if c[k][f] != v:
                bad.append(f"{k}.{f}: {c[k][f]} != {v}")
    for k in ("CW1_without_nd1_block", "DW_H63"):
        if c[k] != EXPECTED[k]:
            bad.append(f"{k}: {c[k]} != {EXPECTED[k]}")
    if c["dev_schedule_days"] != json.loads(cw.CONFIG.read_text())["rule"]["schedule"]["dev_schedule_days"]:
        bad.append("dev schedule days differ from the config")
    return bad


# ------------------------------------------------------------------------------------------ statistics

def _stats(x: pd.Series) -> dict:
    st = gates.variant_stats(x, START, END)
    return {k: st[k] for k in ("n_days", "mean_daily", "se_daily", "t", "ann_excess", "days_invested")}


def event_stats(tr: pd.DataFrame) -> dict:
    if len(tr) < 3:
        return {"n_events": int(len(tr))}
    e = tr["excess_net"].to_numpy(float)
    r = gates.ols_cluster(e, np.ones((len(e), 1)), pd.to_datetime(tr["signal_date"]).to_numpy())
    y = pd.to_datetime(tr["signal_date"]).dt.year
    return {"n_events": int(len(e)), "n_cohorts": int(tr["signal_date"].nunique()),
            "n_names": int(tr["ticker"].nunique()), "mean": float(e.mean()), "median": float(np.median(e)),
            "se_cr1_cohort": float(r["se"][0]), "t_cr1_cohort": float(r["t"][0]), "clusters": int(r["clusters"]),
            "by_year": {int(k): {"n": int((y == k).sum()), "mean": float(e[(y == k).to_numpy()].mean())}
                        for k in sorted(y.unique())}}


def at(frame: pd.DataFrame, tr: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(tr["signal_date"])
    return frame.reindex(index=d).to_numpy()[np.arange(len(tr)), [frame.columns.get_loc(t) for t in tr["ticker"]]]


def c2_signature(rule: cw.Rule, H: int, cache: dict) -> dict:
    """C2: every winner on every dev schedule day (block applied; no re-entry, no cap); OLS of e on
    [1, z(MOM), z(ID)] across each day's winners (days with >= 3), CR1 by signal day; ID slope < 0."""
    rf, p = rule.rf, rule.prices
    sig = _window(rule.all_winners(block=True), p, H)
    res = cw.run(sig, rf, p, H, START, END, cache=cache)
    tr = res.trades.copy()
    tr["MOM"], tr["ID"] = at(rule.mom, tr), at(rule.ID, tr)
    rows = []
    for d, g in tr.groupby("signal_date"):
        if len(g) < 3:
            continue
        z = g.copy()
        for c in ("MOM", "ID"):
            sd = g[c].std(ddof=1)
            z["z" + c] = (g[c] - g[c].mean()) / sd if sd > 0 else 0.0
        rows.append(z)
    z = pd.concat(rows)
    X = np.column_stack([np.ones(len(z)), z["zMOM"].to_numpy(float), z["zID"].to_numpy(float)])
    r = gates.ols_cluster(z["excess_net"].to_numpy(float), X, pd.to_datetime(z["signal_date"]).to_numpy())
    return {"n_events": int(len(z)), "n_days": int(z["signal_date"].nunique()),
            "b": {"const": float(r["b"][0]), "zMOM": float(r["b"][1]), "zID": float(r["b"][2])},
            "t": {"const": float(r["t"][0]), "zMOM": float(r["t"][1]), "zID": float(r["t"][2])},
            "zscore": "per signal day across its entered winners, sd with ddof 1", "pass": bool(r["b"][2] < 0)}


def placebo_names(sig: pd.DataFrame, rule: cw.Rule, rng, delay: int = cw.DELAY) -> pd.DataFrame:
    """The variant's real signal days and new-name counts; names uniform from U_t that are
    engine-tradable at t with an open at t+1 (CW.md 4.4)."""
    p = rule.prices
    ok = engine.tradable(p)
    ao = p.adj_open.to_numpy(float)
    U = rule.s.U.to_numpy(bool)
    cols = p.adj_close.columns
    pos = {d: i for i, d in enumerate(p.dates)}
    rows = []
    for d, k in sig.groupby(pd.to_datetime(sig["date"])).size().items():
        t = pos[d]
        cand = np.flatnonzero(U[t] & ok[t] & np.isfinite(ao[t + delay]))
        pick = rng.choice(cand, size=min(int(k), cand.size), replace=False)
        rows += [(d, cols[j]) for j in pick]
    return pd.DataFrame(rows, columns=["date", "ticker"]).assign(weight=1.0)


def random_name_placebo(rule: cw.Rule, sig: pd.DataFrame, H: int, real: dict, cache: dict) -> dict:
    rf, p = rule.rf, rule.prices
    rng = np.random.default_rng(PLACEBO_SEED)
    g, e, gp = [], [], []
    for _ in range(N_PLACEBO):
        ps = placebo_names(sig, rule, rng)
        r = cw.run(ps, rf, p, H, START, END, cache=cache)
        g.append(float(gates.window(r.daily["ct_excess_net"], START, END).mean()))
        e.append(float(r.trades["excess_net"].mean()))
        rp = cw.run(ps, rf, p, H, START, END, beta=False, cache=cache)
        gp.append(float(gates.window(rp.daily["ct_excess_net"], START, END).mean()))
    g, e, gp = map(np.asarray, (g, e, gp))
    return {"draws": N_PLACEBO, "seed": PLACEBO_SEED,
            "percentile": float(np.mean(g < real["gate_mean"])),
            "placebo_gate_mean": {"mean": float(g.mean()), "sd": float(g.std()), "q05": float(np.quantile(g, 0.05)),
                                  "q95": float(np.quantile(g, 0.95))},
            "per_event_percentile": float(np.mean(e < real["event_mean"])),
            "placebo_event_mean": {"mean": float(e.mean()), "sd": float(e.std())},
            "plain_basket_percentile": float(np.mean(gp < real["plain_gate_mean"])),
            "placebo_plain_gate_mean": {"mean": float(gp.mean()), "sd": float(gp.std())}}


def calibration(sigs: dict, prices: engine.Prices) -> dict:
    """placebo.calibrate's replications, one process, on the dev-cut prices (CW.md 4.4)."""
    fams = [{"id": "CW", "side": "long",
             "variants": [{"name": n, "signals": sigs[n], "H": cw.VARIANTS[n], "delay": 1,
                           "series": "ct_excess_net"} for n in cw.ORDER]}]
    cache: dict = {}
    out = []
    for rep in range(CAL_REPS):
        rng = np.random.default_rng([CAL_SEED, rep])
        out.append(placebo.gate_once(fams, prices, rng, START, END, B=CAL_B, R=CAL_B, cache=cache))
    rate = float(np.mean([o["any_adopted"] for o in out]))
    return {"reps": CAL_REPS, "B": CAL_B, "R": CAL_B, "seed": CAL_SEED, "false_adoption_a_and_b": rate,
            "mc_se": float(np.sqrt(rate * (1 - rate) / CAL_REPS)),
            "calibrated_p_le_05_rate": float(np.mean([o["p"]["CW"] <= 0.05 for o in out])),
            "note": "gates (a)+(b) only, on placebo names from the basket's universe with CW1's and CW2's real "
                    "timing and counts, plain-basket benchmark, zero cost (placebo.gate_once)"}


def union_registry(cw_series: dict) -> tuple[pd.DataFrame, dict]:
    """229 series on the 502 dev sessions (missing = 0): v2's 215, IB's 12, CW1 and CW2."""
    v2 = pd.read_parquet(V2_SERIES)
    ib = pd.read_parquet(IB_SERIES)
    idx = pd.DatetimeIndex(cw_series["CW1"].index).as_unit("ns")
    if len(idx) != N_DEV:
        raise RuntimeError(f"the CW series has {len(idx)} sessions, not {N_DEV}")
    for fr in (v2, ib):
        fr.index = pd.DatetimeIndex(fr.index).as_unit("ns")
        if not fr.index.equals(idx):
            raise RuntimeError("a prior registry's sessions are not the 502 dev sessions")
    cwf = pd.DataFrame({f"CW|{n}": cw_series[n].to_numpy(float) for n in cw.ORDER}, index=idx)
    M = pd.concat([v2, ib, cwf], axis=1).fillna(0.0)
    return M, {"v2": int(v2.shape[1]), "ib": int(ib.shape[1]), "cw": 2, "union": int(M.shape[1]),
               "n_sessions": int(len(idx))}


def registry_stats(M: pd.DataFrame, chosen_col: str, B: int = STEPM_B) -> dict:
    X = M.to_numpy(float)
    ids = list(M.columns)
    k = ids.index(chosen_col)
    neff = mt.effective_trials(X)
    sm = mt.stepm(X, alpha=0.10, block=gates.BLOCK, B=B, seed=0)
    pbo = mt.pbo_cscv(X, S=16)
    sr = X.mean(axis=0) / X.std(axis=0, ddof=1)
    dsr = mt.deflated_sharpe(X[:, k], sr, N=neff)
    dsr_raw = mt.deflated_sharpe(X[:, k], sr, N=X.shape[1])
    cwk = [i for i, c in enumerate(ids) if c.startswith("CW|")]
    return {"n_series": int(X.shape[1]), "n_eff": float(neff),
            "stepm": {"rejected_chosen": bool(sm["rejected"][k]), "t_chosen": float(sm["t"][k]),
                      "critical_t_first": sm["critical_t_first"], "n_rejected": int(sm["rejected"].sum()),
                      "rejected": [ids[i] for i in np.flatnonzero(sm["rejected"])],
                      "t_CW": {ids[i]: float(sm["t"][i]) for i in cwk}},
            "pbo": {k2: pbo[k2] for k2 in ("pbo", "n_splits", "median_logit", "p_selected_oos_sharpe_below_0")},
            "dsr_N_eff": dsr, "dsr_N_raw": dsr_raw}


def power(se_dev: float, deltas: dict) -> dict:
    se_p = se_dev * np.sqrt(N_DEV / N_SAMPLE)
    return {"se_dev": se_dev, "se_p": float(se_p),
            "power": {k: {"delta_daily": float(d), "expected_t": float(d / se_p),
                          "power": float(1 - norm.cdf(1.645 - d / se_p))} for k, d in deltas.items()}}


def by_year(x: pd.Series) -> dict:
    out = {}
    for y in sorted(set(x.index.year)):
        xs = x[x.index.year == y]
        st = gates.variant_stats(xs, xs.index[0], xs.index[-1])
        out[int(y)] = {"mean_daily": st["mean_daily"], "t": st["t"], "n_days": st["n_days"]}
    return out


def gate_t(sig, rule, H, cache, **kw) -> float:
    r = cw.run(sig, rule.rf, rule.prices, H, START, END, cache=cache, **kw)
    return float(gates.variant_stats(gates.window(r.daily["ct_excess_net"], START, END), START, END)["t"])


def reported(rule: cw.Rule, name: str, sig: pd.DataFrame, base, cache: dict) -> dict:
    """CW.md 4.6 for one variant (reported only; nothing here is a gate)."""
    rf, p, H = rule.rf, rule.prices, cw.VARIANTS[name]
    tr = base.trades.copy()
    x = gates.window(base.daily["ct_excess_net"], START, END)
    out = {"by_year_gate": by_year(x)}
    seg = signals.segments(p.adj_close.columns)
    tr["segment"] = tr["ticker"].map(seg)
    out["by_segment"] = {s: {"n": int(len(g)), "mean_e": float(g["excess_net"].mean())}
                         for s, g in tr.groupby("segment")}
    sseg = sig["ticker"].map(seg)
    loso = {s: gate_t(sig[sseg != s], rule, H, cache) for s in sorted(sseg.unique())}
    out["leave_one_segment_out_t"] = {"min_t": float(min(loso.values())), "by_segment": loso}
    lono = {t: gate_t(sig[sig["ticker"] != t], rule, H, cache) for t in sorted(sig["ticker"].unique())}
    tmin = min(lono, key=lono.get)
    out["leave_one_name_out_t"] = {"min_t": float(lono[tmin]), "name": tmin, "max_t": float(max(lono.values()))}
    mp = rf.M_pct.reindex(pd.to_datetime(tr["signal_date"])).to_numpy(float)
    e = tr["excess_net"].to_numpy(float)
    out["M_pct_split"] = {"ge_1": {"n": int((mp >= 1).sum()), "mean_e": float(e[mp >= 1].mean()) if (mp >= 1).any() else None},
                          "lt_1": {"n": int((mp < 1).sum()), "mean_e": float(e[mp < 1].mean()) if (mp < 1).any() else None},
                          "schedule_days_ge_1": int((rf.M_pct.reindex(cw.schedule_days(p.dates)[
                              (cw.schedule_days(p.dates) >= START) & (cw.schedule_days(p.dates) <= END)]) >= 1).sum())}
    calm = F._days(~rf.systemic & ~rf.half_day, rf.v)
    shock = ((rf.v.abs() >= 3) & calm).astype(float).rolling(21, min_periods=1).max() > 0
    sh = at(shock, tr).astype(bool)
    out["calm_shock_split"] = {"with_calm_v_ge_3_in_t20_t": {"n": int(sh.sum()), "mean_e": float(e[sh].mean()) if sh.any() else None},
                               "without": {"n": int((~sh).sum()), "mean_e": float(e[~sh].mean()) if (~sh).any() else None}}
    p21 = F.partial_excess(tr, p, 21, "long", end=END)
    pH = F.partial_excess(tr, p, H, "long", end=END)
    gross = (tr["ret"] - tr["beta"] * tr["basket_ret"]).mean()
    out["share_by_session_21"] = {"mean_partial_21": float(p21.mean()), "mean_partial_H": float(pH.mean()),
                                  "share_of_partial_H": float(p21.mean() / pH.mean()) if pH.mean() else None,
                                  "mean_gross_H_excess": float(gross),
                                  "share_of_gross_H": float(p21.mean() / gross) if gross else None}
    return out


def contrasts(rule: cw.Rule, cache: dict, cw_event_mean: dict) -> dict:
    out = {}
    for name in cw.ORDER:
        H = cw.VARIANTS[name]
        for which in ("W", "DW"):
            s = _window(rule.contrast(which, H), rule.prices, H)
            r = cw.run(s, rule.rf, rule.prices, H, START, END, cache=cache)
            out[f"{which}_H{H}"] = {"gate": _stats(gates.window(r.daily["ct_excess_net"], START, END)),
                                    "events": event_stats(r.trades)}
        out[f"CW_minus_DW_mean_e_H{H}"] = cw_event_mean[name] - out[f"DW_H{H}"]["events"]["mean"]
    return out


def phase_shifts(rf, prices, cache: dict) -> dict:
    out = {}
    rows_by = {n: [] for n in cw.ORDER}
    for s in range(cw.STEP):
        rule = cw.Rule(rf, prices, shift=s)
        for name in cw.ORDER:
            H = cw.VARIANTS[name]
            sig = _window(rule.entries(name), prices, H)
            r = cw.run(sig, rf, prices, H, START, END, cache=cache)
            st = _stats(gates.window(r.daily["ct_excess_net"], START, END))
            rows_by[name].append({"shift": s, "mean_daily": st["mean_daily"], "t": st["t"],
                                  "n_events": int(len(r.trades))})
    for name in cw.ORDER:
        rows = rows_by[name]
        m = np.array([r["mean_daily"] for r in rows])
        t = np.array([r["t"] for r in rows])
        out[name] = {"by_shift": rows, "mean_of_means": float(m.mean()), "min_t": float(t.min()),
                     "median_t": float(np.median(t)), "max_t": float(t.max()), "share_t_gt_0": float((t > 0).mean())}
    return out


# ------------------------------------------------------------------------------------------ the run

def log(line: str) -> None:
    RUNLOG.parent.mkdir(parents=True, exist_ok=True)
    new = not RUNLOG.exists()
    with open(RUNLOG, "a") as fh:
        if new:
            fh.write("# CW dev run log (research/trading/long/CW.md 4.1)\n\n")
        fh.write(f"- {cw_lock.utc_now().strftime('%Y-%m-%d %H:%M:%S')} UTC: {line}\n")


def prior_runs() -> list[str]:
    return [str(f.relative_to(ROOT)) for f in (RUNLOG, RESULT) if f.exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--counts-only", action="store_true", help="signal-side counts only; no return is computed")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--env-reason")
    ap.add_argument("--counts-out", help="--counts-only: where to write the counts (JSON)")
    a = ap.parse_args(argv)
    if a.counts_only:
        rf, prices, hashes = load_dev()
        rule = cw.Rule(rf, prices)
        c = counts(rule)
        bad = check_counts(c)
        c["mismatches"] = bad
        c["input_sha256"] = hashes
        c["rule_code_sha256"] = cw.code_sha256()
        txt = json.dumps(c, indent=1)
        if a.counts_out:
            Path(a.counts_out).write_text(txt + "\n")
        print(txt)
        return 1 if bad else 0
    prior = prior_runs()
    if prior and not a.rerun_reason:
        raise cw_lock.Refused(f"the dev run has already started ({prior}); a second run needs --rerun-reason")
    lk = cw_lock.verify_lock(env_reason=a.env_reason)
    t0 = time.time()
    log(f"run started; reason: {a.rerun_reason or 'first run'}; HEAD {lk['head'][:12]}; lock {lk['lock_sha256'][:12]} "
        f"(commit {lk['lock_commit'][:12]}); rule code cw.py {cw.code_sha256()[:12]}; no return computed yet")
    rf, prices, hashes = load_dev()
    log("inputs " + ", ".join(f"{k} {v[:12]}" for k, v in hashes.items()) + " (match config/trading_inputs.json)")
    rule = cw.Rule(rf, prices)
    c = counts(rule)
    bad = check_counts(c)
    if bad:
        log("STOPPED before any return: signal counts differ from the declaration: " + "; ".join(bad))
        print("count mismatch:", bad)
        return 2
    log(f"signal counts reproduced (CW1 {c['CW1']['events']} / {c['CW1']['signal_days']} days, CW2 "
        f"{c['CW2']['events']} / {c['CW2']['signal_days']}, CW1 without the ND1 block {c['CW1_without_nd1_block']}, "
        f"DW H63 {c['DW_H63']}); computing returns now")
    cache: dict = {}
    sigs, runs, var = {}, {}, {}
    daily = {}
    for name in cw.ORDER:
        H = cw.VARIANTS[name]
        sig = _window(rule.entries(name), prices, H)
        sigs[name] = sig
        base = cw.run(sig, rf, prices, H, START, END, cache=cache)
        runs[name] = base
        x = gates.window(base.daily["ct_excess_net"], START, END)
        v = {"H": H, "n_signals": int(len(sig)), "engine_events": int(len(base.trades)),
             "gate_10bps": _stats(x), "events": event_stats(base.trades)}
        daily[f"{name}_ct_10"] = x
        for bps in (25.0, 50.0):
            r = cw.run(sig, rf, prices, H, START, END, cost_bps=bps, cache=cache)
            xs = gates.window(r.daily["ct_excess_net"], START, END)
            v[f"gate_{int(bps)}bps"] = _stats(xs)
            v[f"event_mean_{int(bps)}bps"] = float(r.trades["excess_net"].mean())
            daily[f"{name}_ct_{int(bps)}"] = xs
        for dl in (2,):
            r = cw.run(sig, rf, prices, H, START, END, delay=dl, cache=cache)
            xs = gates.window(r.daily["ct_excess_net"], START, END)
            v["gate_delay2"] = _stats(xs)
            v["event_mean_delay2"] = float(r.trades["excess_net"].mean())
            daily[f"{name}_ct_delay2"] = xs
        rp = cw.run(sig, rf, prices, H, START, END, beta=False, cache=cache)
        xp = gates.window(rp.daily["ct_excess_net"], START, END)
        v["plain_basket"] = {**_stats(xp), "event_mean": float(rp.trades["excess_net"].mean())}
        daily[f"{name}_ct_plain"] = xp
        x1h = gates.window(base.daily["excess_net"], START, END)
        v["one_over_H_series"] = _stats(x1h)
        daily[f"{name}_1overH_10"] = x1h
        base_ss = backtest.same_stock_baseline(rf, prices, H, START, END)
        v["same_stock_adj_mean"] = float((base.trades["excess_net"] - base.trades["ticker"].map(base_ss)).mean())
        var[name] = v
    log("base runs done")
    stats = [var[n]["gate_10bps"] for n in cw.ORDER]
    k = gates.one_se_choice(stats)
    chosen = cw.ORDER[k]
    D = pd.DataFrame({n: daily[f"{n}_ct_10"] for n in cw.ORDER}).fillna(0.0)
    sp = gates.family_spa(D, B=SPA_B, R=SPA_R, seed=0)
    holm = gates.holm({"CW": sp["p_c_calibrated"]})
    log(f"SPA done: calibrated p {sp['p_c_calibrated']:.4f}")
    H = cw.VARIANTS[chosen]
    tr = runs[chosen].trades
    c1 = F._ols_intercept(tr)
    c1["pass"] = bool(c1["a"] > 0)
    c2 = c2_signature(rule, H, cache)
    base_ss = backtest.same_stock_baseline(rf, prices, H, START, END)
    adj = tr["excess_net"] - tr["ticker"].map(base_ss)
    c3 = {"mean_e_minus_base": float(adj.mean()), "n": int(adj.notna().sum()), "pass": bool(adj.mean() > 0)}
    robust = {"mean_25bps": var[chosen]["gate_25bps"]["mean_daily"], "mean_delay2": var[chosen]["gate_delay2"]["mean_daily"]}
    robust["pass"] = bool(robust["mean_25bps"] > 0 and robust["mean_delay2"] > 0)
    log("signatures and robustness done")
    real = {"gate_mean": var[chosen]["gate_10bps"]["mean_daily"], "event_mean": var[chosen]["events"]["mean"],
            "plain_gate_mean": var[chosen]["plain_basket"]["mean_daily"]}
    plac = {chosen: random_name_placebo(rule, sigs[chosen], H, real, cache)}
    other = [n for n in cw.ORDER if n != chosen][0]
    real_o = {"gate_mean": var[other]["gate_10bps"]["mean_daily"], "event_mean": var[other]["events"]["mean"],
              "plain_gate_mean": var[other]["plain_basket"]["mean_daily"]}
    plac[other] = random_name_placebo(rule, sigs[other], cw.VARIANTS[other], real_o, cache)
    log("placebo done")
    M, sizes = union_registry({n: daily[f"{n}_ct_10"] for n in cw.ORDER})
    reg = registry_stats(M, f"CW|{chosen}")
    M_noib = M[[c for c in M.columns if c not in pd.read_parquet(IB_SERIES).columns]]
    reg_noib = registry_stats(M_noib, f"CW|{chosen}")
    prior227 = M[[c for c in M.columns if not c.startswith("CW|")]]
    neff227 = float(mt.effective_trials(prior227.to_numpy(float)))
    log(f"registry done: N_eff {reg['n_eff']:.2f} (227 prior: {neff227:.2f}); StepM rejects chosen "
        f"{reg['stepm']['rejected_chosen']}; DSR {reg['dsr_N_eff']['dsr']:.3f}; PBO {reg['pbo']['pbo']:.3f}")
    ev_t = var[chosen]["events"]["t_cr1_cohort"]
    gate_e = {"stepm_rejects": reg["stepm"]["rejected_chosen"], "dsr_ge_0_95": bool(reg["dsr_N_eff"]["dsr"] >= 0.95),
              "pbo_lt_0_5": bool(reg["pbo"]["pbo"] < 0.5),
              "placebo_ge_0_95": bool(plac[chosen]["percentile"] >= 0.95), "event_t_ge_2": bool(ev_t >= 2.0)}
    gates_ = {"a_t_ge_1": bool(var[chosen]["gate_10bps"]["t"] >= 1.0),
              "b_spa_le_0_05": bool(holm["CW"]["pass"]),
              "c_signatures": bool(c1["pass"] and c2["pass"] and c3["pass"]),
              "d_25bps_and_delay": robust["pass"],
              "e_registry": bool(all(gate_e.values()))}
    adopted = bool(all(gates_.values()))
    rep = {n: reported(rule, n, sigs[n], runs[n], cache) for n in cw.ORDER}
    con = contrasts(rule, cache, {n: var[n]["events"]["mean"] for n in cw.ORDER})
    log("reported diagnostics done; phase shifts next")
    ph = phase_shifts(rf, prices, cache)
    log("phase shifts done; gate calibration next")
    cal = calibration(sigs, prices)
    log(f"gate calibration done: false adoption {cal['false_adoption_a_and_b']:.3f}")
    m1 = var["CW1"]["gate_10bps"]["mean_daily"]
    deltas = {"delta_min": DELTA_MIN, "2_delta_min": 2 * DELTA_MIN}
    if m1 > 0:
        deltas["half_dev_mean"] = m1 / 2
    if m1 > 0 or adopted:
        deltas["dev_mean"] = m1
    pw = power(var["CW1"]["gate_10bps"]["se_daily"], deltas)
    pw["headline"] = {"branch": "dev mean (adopted on dev)" if adopted else "delta_min (not adopted on dev)",
                      **pw["power"]["dev_mean" if adopted else "delta_min"]}
    res = {"family": "CW", "window": [str(START.date()), str(END.date())], "n_sessions": int(len(D)),
           "declaration_commit": lk["declaration_commit"], "head": lk["head"], "lock": lk,
           "rule_code_sha256": cw.code_sha256(), "dev_code_sha256": cw_lock.sha256(Path(__file__)),
           "input_sha256": hashes, "signal_counts": c,
           "variants": var, "one_se_choice": chosen, "spa": sp, "holm": holm,
           "signatures": {"C1_intercept": c1, "C2_frog_in_the_pan": c2, "C3_same_stock": c3},
           "robustness": robust, "placebo": plac, "registry_union_229": {**reg, "sizes": sizes},
           "registry_without_ib_217": reg_noib, "n_eff_227_prior": neff227,
           "gates": gates_, "gate_e_detail": gate_e, "adopted_on_dev": adopted,
           "verdict": "adopted on dev" if adopted else "not adopted on dev",
           "verdict_effects": "sets the headline power branch of P-CW; CW1's dev events enter IR_post. It never changes "
                              "P-CW, its sample, threshold or tier rule, and never raises the tier (CW.md 4.7).",
           "reported": rep, "contrasts": con, "phase_shifts": ph, "gate_calibration": cal, "power": pw,
           "runtime_seconds": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(daily).to_parquet(OUT / "daily.parquet")
    for n in cw.ORDER:
        runs[n].trades.to_csv(OUT / f"events_{n}.csv", index=False)
    ser = pd.DataFrame({f"CW|{json.dumps({'variant': n}, sort_keys=True)}": daily[f"{n}_ct_10"] for n in cw.ORDER})
    ser.to_parquet(OUT / "trial_series.parquet")
    from fearsignal.trading import protocol
    protocol.write_json(RESULT, res)
    TRIALS.parent.mkdir(parents=True, exist_ok=True)
    with open(TRIALS, "a") as fh:
        for n in cw.ORDER:
            v = var[n]
            row = {"id": f"CW|{json.dumps({'variant': n}, sort_keys=True)}", "family": "CW", "kind": "event",
                   "params": {"variant": n, "H": v["H"]}, "round": "long-equity CW (declared 2026-12-02)",
                   "series": "ct_excess_net (calendar-time, beta x basket, 10 bps)",
                   "mean": v["gate_10bps"]["mean_daily"], "se": v["gate_10bps"]["se_daily"], "t": v["gate_10bps"]["t"],
                   "n_events": v["events"]["n_events"], "n_signal_days": v["events"]["n_cohorts"],
                   "event_mean": v["events"]["mean"], "event_t_cohort": v["events"]["t_cr1_cohort"],
                   "same_stock_adj_mean": v["same_stock_adj_mean"],
                   "mean_25bps": v["gate_25bps"]["mean_daily"], "mean_delay_plus1": v["gate_delay2"]["mean_daily"],
                   "one_over_H_mean": v["one_over_H_series"]["mean_daily"], "H": v["H"], "side": "long", "delay": 1,
                   "declaration_commit": lk["declaration_commit"], "rule_code_sha256": cw.code_sha256(),
                   "union_registry_count_after": sizes["union"]}
            fh.write(json.dumps(protocol.jsonable(row)) + "\n")
    try:
        (OUT / "results.md").write_text(results_md(res))
    except Exception as exc:                          # a formatting slip never voids the run
        log(f"results.md not written ({type(exc).__name__}: {exc}); dev_result.json is complete")
    log(f"run complete in {res['runtime_seconds']} s: {res['verdict']}; gates " +
        ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in gates_.items()))
    print(json.dumps({"verdict": res["verdict"], "gates": gates_, "chosen": chosen,
                      "CW1": var["CW1"]["gate_10bps"], "CW2": var["CW2"]["gate_10bps"]}, indent=1, default=str))
    return 0


def _f(x, n=2, pct=False):
    if x is None:
        return "n/a"
    return f"{x * 100:.{n}f}%" if pct else f"{x:.{n}f}"


def results_md(r: dict) -> str:
    ch = r["one_se_choice"]
    v = r["variants"]
    bp = lambda x: f"{x * 1e4:+.2f} bp/day"
    L = [f"# CW dev results, {r['window'][0]}..{r['window'][1]} (run once)", "",
         f"Verdict: **{r['verdict']}**. 1-SE choice: {ch}. Rule code (cw.py) SHA-256 `{r['rule_code_sha256'][:16]}...`; "
         f"declaration commit `{r['declaration_commit'][:12]}`; lock commit `{r['lock']['lock_commit'][:12]}`.", "",
         "| variant | events (engine) | gate mean (10 bps) | s.e. | t | 25 bps | delay 2 | 50 bps | plain basket | 1/H t |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n in ("CW1", "CW2"):
        x = v[n]
        L.append(f"| {n} (H {x['H']}) | {x['n_signals']} ({x['engine_events']}) | {bp(x['gate_10bps']['mean_daily'])} | "
                 f"{x['gate_10bps']['se_daily'] * 1e4:.2f} | {x['gate_10bps']['t']:+.2f} | {bp(x['gate_25bps']['mean_daily'])} | "
                 f"{bp(x['gate_delay2']['mean_daily'])} | {bp(x['gate_50bps']['mean_daily'])} | "
                 f"{bp(x['plain_basket']['mean_daily'])} (t {x['plain_basket']['t']:+.2f}) | {x['one_over_H_series']['t']:+.2f} |")
    L += ["", "Events (e = R - beta R_B - round trip at 10 bps; CR1 t clustered by cohort):", ""]
    for n in ("CW1", "CW2"):
        e = v[n]["events"]
        L.append(f"- {n}: n {e['n_events']} in {e['n_cohorts']} cohorts, {e['n_names']} names; mean {_f(e['mean'], 2, True)}, "
                 f"median {_f(e['median'], 2, True)}, t {e['t_cr1_cohort']:+.2f}; by year " +
                 ", ".join(f"{y}: n {b['n']} mean {_f(b['mean'], 2, True)}" for y, b in e["by_year"].items()) +
                 f"; same-stock adjusted mean {_f(v[n]['same_stock_adj_mean'], 2, True)}")
    g = r["gates"]
    sig = r["signatures"]
    reg = r["registry_union_229"]
    pl = r["placebo"][ch]
    L += ["", "Gates (CW.md 4.2):", "",
          f"- (a) {ch} t {v[ch]['gate_10bps']['t']:+.2f} >= 1: **{'pass' if g['a_t_ge_1'] else 'fail'}**",
          f"- (b) SPA_c calibrated p {r['spa']['p_c_calibrated']:.3f} (raw {r['spa']['p_c_raw']:.3f}) <= 0.05: "
          f"**{'pass' if g['b_spa_le_0_05'] else 'fail'}**",
          f"- (c) C1 intercept {_f(sig['C1_intercept']['a'], 2, True)} ({'pass' if sig['C1_intercept']['pass'] else 'fail'}); "
          f"C2 ID slope {_f(sig['C2_frog_in_the_pan']['b']['zID'], 2, True)} per s.d. (t {sig['C2_frog_in_the_pan']['t']['zID']:+.2f}; "
          f"{'pass' if sig['C2_frog_in_the_pan']['pass'] else 'fail'}); C3 mean e - base {_f(sig['C3_same_stock']['mean_e_minus_base'], 2, True)} "
          f"({'pass' if sig['C3_same_stock']['pass'] else 'fail'}): **{'pass' if g['c_signatures'] else 'fail'}**",
          f"- (d) 25 bps {bp(r['robustness']['mean_25bps'])}, delay {bp(r['robustness']['mean_delay2'])}: "
          f"**{'pass' if g['d_25bps_and_delay'] else 'fail'}**",
          f"- (e) StepM rejects {ch}: {reg['stepm']['rejected_chosen']} (t {reg['stepm']['t_chosen']:+.2f}, first critical t "
          f"{reg['stepm']['critical_t_first']:.2f}); DSR {reg['dsr_N_eff']['dsr']:.3f} (N_eff {reg['n_eff']:.1f}); PBO "
          f"{reg['pbo']['pbo']:.3f}; placebo percentile {pl['percentile']:.3f}; event t {v[ch]['events']['t_cr1_cohort']:+.2f}: "
          f"**{'pass' if g['e_registry'] else 'fail'}**", "",
          f"Union registry: {reg['sizes']['union']} series ({reg['sizes']['v2']} v2 + {reg['sizes']['ib']} IB + 2 CW) on "
          f"{reg['sizes']['n_sessions']} sessions; N_eff {reg['n_eff']:.2f} (the 227 before CW: {r['n_eff_227_prior']:.2f}); "
          f"DSR with N = 229: {reg['dsr_N_raw']['dsr']:.3f}. Without IB (217): N_eff {r['registry_without_ib_217']['n_eff']:.2f}, "
          f"DSR {r['registry_without_ib_217']['dsr_N_eff']['dsr']:.3f}, PBO {r['registry_without_ib_217']['pbo']['pbo']:.3f}, "
          f"StepM rejects {r['registry_without_ib_217']['stepm']['rejected_chosen']}.", "",
          f"Placebo ({pl['draws']} draws from U_t, seed {pl['seed']}): gate percentile {pl['percentile']:.3f}, per-event "
          f"{pl['per_event_percentile']:.3f}, plain basket {pl['plain_basket_percentile']:.3f}. Gate calibration "
          f"({r['gate_calibration']['reps']} reps, B = R = {r['gate_calibration']['B']}): false adoption of (a)+(b) "
          f"{r['gate_calibration']['false_adoption_a_and_b']:.3f} (MC s.e. {r['gate_calibration']['mc_se']:.3f}).", ""]
    pw = r["power"]
    L += [f"Power of P-CW (6.5): se_dev {pw['se_dev'] * 1e4:.2f} bp/day, se_p {pw['se_p'] * 1e4:.2f} bp/day; " +
          "; ".join(f"{k} ({d['delta_daily'] * 1e4:.2f} bp/day): power {d['power']:.3f}, expected t {d['expected_t']:.2f}"
                    for k, d in pw["power"].items()) + f". Headline: {pw['headline']['branch']}.", ""]
    con = r["contrasts"]
    L += ["Reported only (4.6): " +
          "; ".join(f"{k} gate t {d['gate']['t']:+.2f}, mean e {_f(d['events']['mean'], 2, True)}"
                    for k, d in con.items() if isinstance(d, dict)) +
          "; " + "; ".join(f"{k} {_f(d, 2, True)}" for k, d in con.items() if not isinstance(d, dict)) + ".", ""]
    for n in ("CW1", "CW2"):
        rp = r["reported"][n]
        ph = r["phase_shifts"][n]
        L.append(f"- {n}: by year " + ", ".join(f"{y} t {b['t']:+.2f}" for y, b in rp["by_year_gate"].items()) +
                 f"; leave-one-segment-out min t {rp['leave_one_segment_out_t']['min_t']:+.2f}; leave-one-name-out min t "
                 f"{rp['leave_one_name_out_t']['min_t']:+.2f} ({rp['leave_one_name_out_t']['name']}); M_pct >= 1: n "
                 f"{rp['M_pct_split']['ge_1']['n']} mean e {_f(rp['M_pct_split']['ge_1']['mean_e'], 2, True)}, < 1: n "
                 f"{rp['M_pct_split']['lt_1']['n']} mean e {_f(rp['M_pct_split']['lt_1']['mean_e'], 2, True)}; calm |v| >= 3 "
                 f"in t-20..t: n {rp['calm_shock_split']['with_calm_v_ge_3_in_t20_t']['n']} mean e "
                 f"{_f(rp['calm_shock_split']['with_calm_v_ge_3_in_t20_t']['mean_e'], 2, True)}, none: n "
                 f"{rp['calm_shock_split']['without']['n']} mean e {_f(rp['calm_shock_split']['without']['mean_e'], 2, True)}; "
                 f"share of the excess by session 21 {_f(rp['share_by_session_21']['share_of_partial_H'])}; 21 phase "
                 f"shifts: t from {ph['min_t']:+.2f} to {ph['max_t']:+.2f} (median {ph['median_t']:+.2f}).")
    L += ["", "Full detail: dev_result.json. Series: daily.parquet, trial_series.parquet. Events: events_CW1.csv, "
          "events_CW2.csv. Run log: RUNLOG.md.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except cw_lock.Refused as exc:
        print("refused:", exc)
        sys.exit(3)
