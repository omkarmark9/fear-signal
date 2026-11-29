"""IB: insider purchases into fear (research/trading/v2/PLAN_insider.md).

Everything here follows the plan, which was committed before any IB data was pulled:
- the qualifying records, their filing-date timing and the daily value per name;
- the 12 event trials, run with v2's event machinery (explore.run_event) and registered in
  IB's own registry (outputs/trading/v2/ib/);
- v2's selection rule over the union of v2's and IB's registries;
- the single 2026 read.

The locked tree (src/fearsignal) is not changed: the IB family is added to
``explore.event_rule`` at run time, and the registry paths are pointed at IB's.

Usage (from the repo root, with the package installed):
    python research/trading/v2/ib.py dev        # run the 12 trials on dev and apply the selection rule
    python research/trading/v2/ib.py holdout    # once: the 2026 read the plan declares
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from fearsignal.trading import diagnostics as D, explore as X, families as F, gates, multitest as mt, protocol

PLAN = "research/trading/v2/PLAN_insider.md"
RAW = protocol.RAW / "insider_purchases.jsonl"
TRADE = protocol.RAW / "trade_ohlcv.parquet"          # hash-locked in config/trading_inputs.json
LOCK = protocol.ROOT / "config" / "trading_ib_inputs.json"
REG = X.REG / "ib"
TRIALS, SERIES = REG / "trials.jsonl", REG / "trial_series.parquet"
SELECTION = REG / "selection.json"
HOLDOUT = REG / "holdout_2026.json"
RUNLOG = REG / "RUNLOG.md"

VALUES = (50_000.0, 250_000.0)
HORIZONS = (20, 60)
CONDITIONS = ("none", "name_fear", "market_fear")
Z_FEAR, Z_LOOKBACK, M_FEAR = 1.5, 10, 1.0
CAP = 10
RATIOS = (1, 1.5, 2, 3, 4, 5, 8, 10, 15, 20)         # Amendment 1: split ratios between a purchase and the cache
TOL = 0.01
MIN_EVENTS = 30
ALPHA, DSR_MIN, EVT_T_MIN, PLACEBO_MIN, PBO_MAX = 0.10, 0.95, 2.0, 0.95, 0.5     # v2's rule
REPLICATE_T, REPLICATE_PLACEBO = 2.0, 0.95


# ----------------------------------------------------------------------------- data

def check_inputs() -> dict:
    """Refuse unless the raw records are the locked ones."""
    lock = json.loads(LOCK.read_text())["insider_purchases.jsonl"]
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if sha != lock["sha256"]:
        raise SystemExit(f"{RAW} is not the locked file ({sha[:12]} vs {lock['sha256'][:12]})")
    return {"insider_purchases.jsonl": sha}


def trade_bars() -> pd.DataFrame:
    """The trade cache's (low, high) by (ticker, date), after checking its lock."""
    want = json.loads((protocol.ROOT / "config" / "trading_inputs.json").read_text())["sha256"]["trade_ohlcv.parquet"]
    sha = hashlib.sha256(TRADE.read_bytes()).hexdigest()
    if sha != want:
        raise SystemExit(f"{TRADE} is not the locked file ({sha[:12]} vs {want[:12]})")
    t = pd.read_parquet(TRADE, columns=["date", "ticker", "low", "high"])
    t["date"] = pd.to_datetime(t["date"])
    return t.drop_duplicates(["ticker", "date"], keep="last").set_index(["ticker", "date"])[["low", "high"]]


def priced_as_traded(df: pd.DataFrame, bars: pd.DataFrame) -> pd.Series:
    """Amendment 1: the transaction date is a session with a bar for the name, and the price,
    divided by some split ratio in RATIOS, lies within that bar's low - 1% and high + 1%."""
    j = df.join(bars, on=["ticker", "date"])
    lo, hi, px = (j[c].to_numpy(float) for c in ("low", "high", "price"))
    ok = np.zeros(len(j), bool)
    with np.errstate(invalid="ignore"):
        for r in RATIOS:
            ok |= (px / r >= lo * (1 - TOL)) & (px / r <= hi * (1 + TOL))
    return pd.Series(ok & np.isfinite(lo) & np.isfinite(hi), index=df.index)


def qualifying(records: list[dict], bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """The plan's qualifying records: code P, acquired, shares and price > 0, filed by an officer
    or a director, and (Amendment 1, when ``bars`` is given) priced as the listed security traded
    that day; one row per (owner, transaction date, shares, price), at its earliest filing."""
    rows = []
    for r in records:
        try:
            sh, px = float(r.get("shares") or 0), float(r.get("price") or 0)
        except (TypeError, ValueError):
            continue
        if (r.get("transaction_type") != "P" or r.get("acquired_disposed") != "A" or not (sh > 0 and px > 0)
                or not (r.get("is_officer") is True or r.get("is_director") is True)):
            continue
        rows.append({"ticker": str(r["ticker"]).upper(), "owner": str(r.get("owner") or ""),
                     "date": pd.Timestamp(r["date"]), "file_date": pd.Timestamp(r["file_date"]),
                     "shares": sh, "price": px, "value": sh * px})
    df = pd.DataFrame(rows, columns=["ticker", "owner", "date", "file_date", "shares", "price", "value"])
    if not len(df):
        return df
    if bars is not None:
        df = df[priced_as_traded(df, bars)]
    df = df.sort_values("file_date", kind="stable")
    return df.drop_duplicates(["ticker", "owner", "date", "shares", "price"], keep="first").reset_index(drop=True)


def daily_value(q: pd.DataFrame, sessions: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """V[t, i]: the qualifying value with signal session t (the first session on or after the
    filing date) for name i. Filings after the last session are left out."""
    V = pd.DataFrame(0.0, index=sessions, columns=list(tickers))
    if not len(q):
        return V
    pos = sessions.searchsorted(q["file_date"].to_numpy(), side="left")
    keep = (pos < len(sessions)) & q["ticker"].isin(V.columns).to_numpy()
    for (p, tk), v in pd.Series(q["value"].to_numpy()[keep]).groupby(
            [pos[keep], q["ticker"].to_numpy()[keep]]).sum().items():
        V.iat[int(p), V.columns.get_loc(tk)] += float(v)
    return V


_V = {}


def value_frame(ctx: X.Ctx) -> pd.DataFrame:
    key = id(ctx)
    if key not in _V:
        check_inputs()
        recs = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
        _V[key] = daily_value(qualifying(recs, trade_bars()), ctx.rf.x.index, ctx.rf.x.columns)
    return _V[key]


# ----------------------------------------------------------------------------- the family

def ib_rule(tr: X.Trial, ctx: X.Ctx):
    """(entry mask, priority, H, cap, side, delay), as explore.event_rule returns for v2's families."""
    rf, p = ctx.rf, tr.params
    V = value_frame(ctx)
    m = F._names(rf) & (V >= p["V"])
    if p["cond"] == "name_fear":
        m = m & (rf.Z.rolling(Z_LOOKBACK, min_periods=1).max() >= Z_FEAR)
    elif p["cond"] == "market_fear":
        m = m & F._days(rf.M_pct >= M_FEAR, rf.x)
    elif p["cond"] != "none":
        raise ValueError(p["cond"])
    return m, -V, int(p["H"]), CAP, "long", 1


_orig_rule = X.event_rule


def _event_rule(tr, ctx):
    return ib_rule(tr, ctx) if tr.family == "IB" else _orig_rule(tr, ctx)


def install() -> None:
    """Add IB to the event rules and point the registry at IB's own."""
    X.event_rule = _event_rule
    X.REG, X.TRIALS, X.SERIES = REG, TRIALS, SERIES


def trials() -> list[X.Trial]:
    return [X.Trial("IB", "event", {"V": v, "H": h, "cond": c}, round=8)
            for v in VALUES for h in HORIZONS for c in CONDITIONS]


def _log(text: str) -> None:
    REG.mkdir(parents=True, exist_ok=True)
    with open(RUNLOG, "a") as fh:
        fh.write(f"| {datetime.now(timezone.utc):%Y-%m-%d %H:%M} | {text} |\n")


# ----------------------------------------------------------------------------- dev and selection

def select(ctx: X.Ctx, B: int = 4000, n_placebo: int = 200, seed: int = 0) -> dict:
    recs = pd.DataFrame([json.loads(l) for l in TRIALS.read_text().splitlines() if l.strip()])
    v2s = pd.read_parquet(REG.parent / "trial_series.parquet")
    ibs = pd.read_parquet(SERIES)
    if not ibs.index.equals(v2s.index):
        raise SystemExit("IB's daily series is not on v2's dev dates")
    S = pd.concat([v2s, ibs], axis=1)
    M = S.fillna(0.0).to_numpy(float)
    ids = list(S.columns)
    ib_ids = list(ibs.columns)
    neff = mt.effective_trials(M)
    sm = mt.stepm(M, alpha=ALPHA, block=gates.BLOCK, B=B, seed=seed)
    pbo = mt.pbo_cscv(M, S=16)
    sr = M.mean(axis=0) / M.std(axis=0, ddof=1)
    # reported, never a selection: StepM over IB's 12 trials alone, and DSR with IB's own N
    Mi = ibs.fillna(0.0).to_numpy(float)
    sm_ib = mt.stepm(Mi, alpha=ALPHA, block=gates.BLOCK, B=B, seed=seed)
    neff_ib = mt.effective_trials(Mi)
    sr_ib = Mi.mean(axis=0) / Mi.std(axis=0, ddof=1)
    rows = {}
    for j, cid in enumerate(ib_ids):
        i = ids.index(cid)
        r = recs[recs.id == cid].iloc[0]
        dsr = mt.deflated_sharpe(M[:, i], sr, N=neff)
        n_ev = int(r.get("n_events", 0) or 0)
        crit = {"stepm": bool(sm["rejected"][i]), "dsr": bool(dsr["dsr"] >= DSR_MIN),
                "robust_25bps_delay": bool(r["mean_25bps"] > 0 and r["mean_delay_plus1"] > 0),
                "event_t_episode": bool((r.get("event_t_episode") or 0) >= EVT_T_MIN),
                "same_stock": bool((r.get("same_stock_adj_mean") if pd.notna(r.get("same_stock_adj_mean")) else -1) > 0),
                "pbo": bool(pbo["pbo"] < PBO_MAX), "min_events": bool(n_ev >= MIN_EVENTS)}
        diag = None
        if crit["stepm"] or bool(sm_ib["rejected"][j]):
            tr = X.Trial("IB", "event", r["params"], int(r["round"]))
            diag = D.event_diagnostics(tr, ctx, *gates.DEV, n_placebo=n_placebo, seed=seed)
            crit["placebo"] = bool(diag["placebo"]["percentile"] >= PLACEBO_MIN)
        else:
            crit["placebo"] = False
        rows[cid] = {"t": float(sm["t"][i]), "sharpe_annual": dsr["sr_annual"], "n_events": n_ev,
                     "dsr": dsr, "criteria": crit, "candidate": all(crit.values()), "diagnostics": diag,
                     "reported_only": {"stepm_ib_alone_rejects": bool(sm_ib["rejected"][j]),
                                       "dsr_ib_alone": mt.deflated_sharpe(Mi[:, j], sr_ib, N=neff_ib)}}
    cands = [k for k, v in rows.items() if v["candidate"]]
    chosen = max(cands, key=lambda k: rows[k]["sharpe_annual"]) if cands else None
    return {"plan": PLAN,
            "union": {"n_trials": len(ids), "n_v2": int(v2s.shape[1]), "n_ib": len(ib_ids), "n_eff": neff,
                      "stepm_first_critical_t": sm["critical_t_first"], "stepm_steps": sm["steps"], "pbo": pbo},
            "ib_alone_reported": {"n_eff": neff_ib, "stepm_first_critical_t": sm_ib["critical_t_first"],
                                  "rejected": [ib_ids[j] for j in np.flatnonzero(sm_ib["rejected"])]},
            "trials": rows, "candidates": cands, "chosen": chosen,
            "rule": {"alpha": ALPHA, "dsr_min": DSR_MIN, "event_t_min": EVT_T_MIN, "placebo_min": PLACEBO_MIN,
                     "pbo_max": PBO_MAX, "min_events": MIN_EVENTS, "B": B, "n_placebo": n_placebo, "seed": seed}}


def dev() -> dict:
    install()
    code = protocol.code_state()
    inputs = check_inputs()
    _log(f"dev run started | {len(trials())} trials | code {code['head'][:12]}")
    ctx = X.Ctx()
    X.run(trials(), ctx)
    out = select(ctx)
    out["inputs"] = inputs
    out["code"] = code
    protocol.write_json(SELECTION, out)
    _log(f"dev run completed | candidates {out['candidates']} | chosen {out['chosen']}")
    return out


def holdout(rerun_reason: str | None = None) -> dict:
    """The single 2026 read the plan declares, from the committed selection."""
    if (HOLDOUT.exists() or "2026 read started" in (RUNLOG.read_text() if RUNLOG.exists() else "")) and not rerun_reason:
        raise SystemExit("the IB 2026 read has already run; pass a rerun reason")
    install()
    code = protocol.code_state()
    inputs = check_inputs()
    sel = json.loads(SELECTION.read_text())
    if sel["chosen"]:
        read = [sel["chosen"]]
        status = "the frozen IB candidate (tiers: agrees -> 1, t >= 1 -> 2)"
    else:
        read = sel["ib_alone_reported"]["rejected"]
        status = "descriptive (Tier 0): StepM over IB alone rejects these"
    if not read:
        raise SystemExit("nothing to read: IB is recorded as not supported, and 2026 is not read")
    _log(f"2026 read started | {read} | {rerun_reason or 'first read'}")
    recs = pd.DataFrame([json.loads(l) for l in TRIALS.read_text().splitlines() if l.strip()])
    ctx = X.Ctx()
    out = {}
    for cid in read:
        r = recs[recs.id == cid].iloc[0]
        tr = X.Trial("IB", "event", r["params"], int(r["round"]))
        d = D.event_diagnostics(tr, ctx, *gates.HOLDOUT, n_placebo=200, seed=1)
        sig, H, side, delay = D._signals(tr, ctx)
        res, _ = D._run(sig, ctx, H, side, delay, *gates.HOLDOUT)
        d["events"] = X._event_stats(res.trades, ctx.prices)        # the per-event mean and its episode t
        if sel["chosen"]:
            d["tier"] = 2 if d["t"] >= 1 else (1 if d["mean"] > 0 else 0)
        else:
            d["replicates"] = bool((d["events"].get("event_t_episode") or 0) >= REPLICATE_T
                                   and (d.get("placebo") or {}).get("percentile", 0) >= REPLICATE_PLACEBO)
        out[cid] = d
    out["_meta"] = {"window": [str(x.date()) for x in gates.HOLDOUT], "status": status, "plan": PLAN,
                    "inputs": inputs, "code": code, "price_and_model_inputs": protocol.input_manifest()}
    protocol.write_json(HOLDOUT, out)
    _log(f"2026 read completed | {rerun_reason or 'first read'}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "dev":
        res = dev()
        print(json.dumps({k: res[k] for k in ("union", "ib_alone_reported", "candidates", "chosen")}, indent=1, default=str))
    elif cmd == "holdout":
        print(json.dumps(holdout(sys.argv[2] if len(sys.argv) > 2 else None), indent=1, default=str)[:4000])
    else:
        raise SystemExit(__doc__)
