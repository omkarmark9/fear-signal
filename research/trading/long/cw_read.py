"""CW's prospective read, P-CW (research/trading/long/CW.md 6.2-6.4 and 6.7). Once.

    python research/trading/long/cw_read.py [--closed DATE ... --calendar-reason TEXT]
        [--exited TICKER=YYYY-MM-DD ... --exit-reason TEXT] [--rerun-reason TEXT] [--env-reason TEXT]

The sample is the sessions the NYSE holds from the first countable cohort's entry (t1+1) to the 21st
countable cohort's exit (t21+64): 484 sessions without an unscheduled closure. The countable cohorts are
the first 21 CW1 schedule days whose 09:30 New York open is later than the declaration commit and the
lock's commit (cw_lock.countable_after).

It refuses, computing nothing:
- before the bars of the sample's last session are final (its close + 30 minutes);
- unless the locked files, src/fearsignal's tree and the environment match the lock (the environment:
  unless --env-reason is logged), and with any uncommitted change under research/trading/long or config;
- if a trace of an earlier read exists (outputs/trading/long/CW/prospective/, its run log, or the
  git-ignored marker data/raw/cw_read_marker.jsonl), unless --rerun-reason is logged;
- after the tracker's interim harm stop (there is no read).
Its start (window, last cohort, input SHA-256s) is written to the marker and the run log before any
outcome is computed. The data must hold every sample session (and no declared closure) with usable bars
for >= 90% of the universe less declared exits (never < 75%) in both caches.

P-CW: CW1 is claimed iff the gate series' (ct_excess_net, 10 bps) SB(20) t >= 1.645 (one-sided p < 0.05,
so its mean > 0), the per-event mean e > 0, and the gate mean at 25 bps per side > 0. The result goes to
outputs/trading/long/CW/prospective/read_<time>.json, a git-ignored copy in data/raw/cw_reads/, and a
completion record in the marker.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "live"))
import cw  # noqa: E402
import cw_lock  # noqa: E402
import cw_paper  # noqa: E402
import livecal  # noqa: E402

from fearsignal import universe  # noqa: E402
from fearsignal.data import RAW  # noqa: E402
from fearsignal.trading import backtest, engine, families as F, gates, protocol, signals, sizing  # noqa: E402

ROOT = cw.ROOT
OUT = ROOT / "outputs" / "trading" / "long" / "CW" / "prospective"
RUNLOG = OUT / "RUNLOG.md"
MARKER = RAW / "cw_read_marker.jsonl"
COPIES = RAW / "cw_reads"
DEV_EVENTS = ROOT / "outputs" / "trading" / "long" / "CW" / "dev" / "events_CW1.csv"
T_CRIT = 1.645
MIN_SHARE, EXIT_FLOOR = 0.90, 0.75
N_PLACEBO, PLACEBO_SEED = 1000, 20261202


# ------------------------------------------------------------------------------------------ the sample

def calendar_sessions(closed=()) -> pd.DatetimeIndex:
    """Sessions from the anchor on the exchange's calendar, less declared closures (config/live_closures.json
    and the read's --closed)."""
    cal = livecal.sessions_between(cw.ANCHOR, cw_paper.COVER_END)
    return cal.difference(pd.DatetimeIndex(pd.to_datetime(list(closed)))) if len(closed) else cal


def sample(closed=(), countable_after="git") -> dict:
    """The countable cohorts and the sample's sessions, from the calendar alone (no data)."""
    cal = calendar_sessions(closed)
    ca = cw_lock.countable_after() if countable_after == "git" else livecal.utc(countable_after)
    if ca is None:
        raise cw_lock.Refused("no lock is committed, so there is no countable cohort")
    sched = cal[np.arange(len(cal)) % cw.STEP == 0]
    days = [d for d in sched if cw_lock.open_utc(d) > ca][:cw_paper.N_COUNTABLE["CW1"]]
    if len(days) < cw_paper.N_COUNTABLE["CW1"] or int(cal.get_loc(days[-1])) + cw_paper.SAMPLE_EXIT >= len(cal):
        raise cw_lock.Refused("the NYSE tables do not cover the sample yet; extend them (operational)")
    p1, p21 = int(cal.get_loc(days[0])), int(cal.get_loc(days[-1]))
    sess = cal[p1 + 1: p21 + cw_paper.SAMPLE_EXIT + 1]
    return {"countable_after": ca, "cohorts": days, "cw2_cohorts": days[:cw_paper.N_COUNTABLE["CW2"]],
            "sessions": sess, "first": sess[0], "last": sess[-1], "n_sessions": int(len(sess))}


def parse_exits(exited) -> dict:
    out = {}
    for x in exited or ():
        t, _, d = str(x).partition("=")
        if t not in universe.tickers() or t in out:
            raise cw_lock.Refused(f"declared exit {x!r}: unknown or repeated ticker")
        out[t] = pd.Timestamp(d)
    return out


def floor(sess: pd.DatetimeIndex, exits: dict) -> pd.Series:
    n = len(universe.tickers())
    return pd.Series([max(EXIT_FLOOR * n, MIN_SHARE * (n - sum(d < s for d in exits.values()))) for s in sess],
                     index=sess)


def check_data(data: cw_paper.Data, smp: dict, closed, exits: dict) -> dict:
    """Every sample session present (no extra, no declared closure) with enough usable bars in both caches."""
    dates = data.prices.dates
    sess = smp["sessions"]
    have = dates[(dates >= sess[0]) & (dates <= sess[-1])]
    if dates[-1] < sess[-1]:
        raise cw_lock.Refused(f"the data end {dates[-1].date()}, before the sample's last session {sess[-1].date()}")
    if not have.equals(sess):
        raise cw_lock.Refused(f"price dates disagree with the sample's sessions: extra "
                              f"{[str(d.date()) for d in have.difference(sess)][:5]}, missing "
                              f"{[str(d.date()) for d in sess.difference(have)][:5]}")
    opened = pd.DatetimeIndex(pd.to_datetime(list(closed))).intersection(dates)
    if len(opened):
        raise cw_lock.Refused(f"declared closures have bars: {[str(d.date()) for d in opened]}")
    fl = floor(sess, exits)
    px = (data.prices.adj_close.notna() & data.prices.adj_open.notna()).reindex(sess).sum(axis=1)
    pn = data.rf.r.notna().reindex(sess).sum(axis=1)
    thin = {"price cache": [str(d.date()) for d in sess[px < fl]], "model-1 panel": [str(d.date()) for d in sess[pn < fl]]}
    if thin["price cache"] or thin["model-1 panel"]:
        raise cw_lock.Refused(f"sessions with too few names (90% of the universe less exits, never < 75%): {thin}")
    return {"names_per_session_min": {"price cache": int(px.min()), "model-1 panel": int(pn.min())}}


# ------------------------------------------------------------------------------------------ records

def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def prior_reads() -> list[str]:
    found = [_rel(p) for p in sorted(OUT.glob("read_*.json"))] if OUT.exists() else []
    found += [str(p) for p in (RUNLOG, MARKER) if p.exists()]
    log = cw_lock.git("log", "--all", "--format=%H", "--", "outputs/trading/long/CW/prospective/").split()
    if log:
        found.append(f"commits touching outputs/trading/long/CW/prospective/: {log[:3]}")
    return found


def _marker(rec: dict) -> None:
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    with open(MARKER, "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


def _runlog(line: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    new = not RUNLOG.exists()
    with open(RUNLOG, "a") as fh:
        if new:
            fh.write("# CW prospective read log (research/trading/long/CW.md 6.3)\n\n")
        fh.write(f"- {cw_lock.utc_now().strftime('%Y-%m-%d %H:%M:%S')} UTC: {line}\n")


def input_sha256() -> dict:
    from fearsignal.trading import prospective
    return {k: v for k, v in prospective.live_inputs_sha256().items()
            if k in ("live.parquet", "trade_ohlcv_live.parquet") or k.startswith("archive/")}


def harm_stop(paper: Path | None = None) -> str | None:
    paper = paper or cw_paper.PAPER
    for p in sorted(paper.glob("session_*.json")) if paper.exists() else []:
        s = json.loads(p.read_text())
        if (s.get("interim") or {}).get("decision") == "stop for harm":
            return s["date"]
    return None


def preflight(now, rerun_reason, env_reason, closed, calendar_reason, exits, exit_reason,
              countable_after="git", verify=True, paper: Path | None = None) -> dict:
    """Every refusal that needs no data."""
    if len(closed) and not calendar_reason:
        raise cw_lock.Refused("a declared closure needs a logged reason (--calendar-reason)")
    if exits and not exit_reason:
        raise cw_lock.Refused("declared exits need a logged reason (--exit-reason)")
    smp = sample(closed, countable_after)
    due = livecal.close_utc(smp["last"]) + pd.Timedelta(minutes=30)
    if livecal.utc(now) < due:
        raise cw_lock.Refused(f"the sample ends {smp['last'].date()}; the read runs once its bars are final "
                              f"(after {livecal.iso(due)}), not at {livecal.iso(now)}")
    lk = cw_lock.verify_lock(env_reason=env_reason) if verify else {}
    prior = prior_reads()
    if prior and not rerun_reason:
        raise cw_lock.Refused(f"an earlier read exists ({prior}); a second read needs --rerun-reason")
    stop = harm_stop(paper)
    if stop:
        raise cw_lock.Refused(f"the tracker's interim look stopped the test for harm on {stop}: there is no read")
    return {"sample": smp, "lock": lk, "prior_reads": prior}


# ------------------------------------------------------------------------------------------ statistics

def decide(gate_t: float, gate_mean: float, event_mean: float, mean_25: float, ir_post: float) -> dict:
    claimed = bool(gate_t >= T_CRIT and gate_mean > 0 and event_mean > 0 and mean_25 > 0)
    if claimed and ir_post > 0:
        c = {"outcome": "claimed, IR_post > 0", "tier": 1, "tracker": "continues",
             "note": "Tier 1 for cohorts signalled after the read; earlier positions stay paper"}
    elif claimed:
        c = {"outcome": "claimed; not traded", "tier": 0, "tracker": "continues"}
    elif gate_mean > 0 and event_mean > 0:
        c = {"outcome": "inconclusive", "tier": 0, "tracker": "continues",
             "note": "a further test needs a new declaration that counts this read"}
    else:
        c = {"outcome": "not supported", "tier": 0, "tracker": "stops issuing tickets"}
    return {"claimed": claimed, **c}


def _gate(res, first, last) -> dict:
    x = gates.window(res.daily["ct_excess_net"], first, last)
    st = gates.variant_stats(x, first, last)
    return {k: st[k] for k in ("n_days", "mean_daily", "se_daily", "t", "days_invested")}


def compute(data: cw_paper.Data, smp: dict, paper: Path | None = None) -> dict:
    import cw_dev
    paper = paper or cw_paper.PAPER
    rf, p = data.rf, data.prices
    rule = cw.Rule(rf, p)
    first, last = smp["first"], smp["last"]
    cache: dict = {}
    out, sigs, runs = {}, {}, {}
    for name, days in (("CW1", smp["cohorts"]), ("CW2", smp["cw2_cohorts"])):
        H = cw.VARIANTS[name]
        s = rule.entries(name)
        s = s[pd.to_datetime(s["date"]).isin(days)].reset_index(drop=True)
        sigs[name] = s

        def go(cost=cw.BASE_BPS, delay=cw.DELAY, beta=True):
            return engine.run_cohorts(s, p, H=H, cost_bps=cost, delay=delay, side="long", start=days[0], end=days[-1],
                                      cache=cache, beta=rf.beta if beta else None)
        base = go()
        runs[name] = base
        v = {"H": H, "n_cohorts": len(days), "n_signals": int(len(s)), "gate_10bps": _gate(base, first, last),
             "events": cw_dev.event_stats(base.trades)}
        for bps in (25.0, 50.0):
            r = go(cost=bps)
            v[f"gate_{int(bps)}bps"] = _gate(r, first, last)
        r2 = go(delay=cw.DELAY_CHECK)
        v["gate_delay2"] = {**_gate(r2, first, last), "n_cohorts_observable": int(len(r2.cohorts))}
        rp = go(beta=False)
        v["plain_basket"] = _gate(rp, first, last)
        x1 = gates.window(base.daily["excess_net"], first, last)
        v["one_over_H"] = {k: gates.variant_stats(x1, first, last)[k] for k in ("mean_daily", "se_daily", "t")}
        out[name] = v
    g = out["CW1"]["gate_10bps"]
    ev = out["CW1"]["events"]
    dev = pd.read_csv(DEV_EVENTS)
    allev = pd.concat([dev[["entry", "excess_net"]], runs["CW1"].trades[["entry", "excess_net"]]], ignore_index=True)
    irp = sizing.ir_post(allev["excess_net"].to_numpy(float), pd.to_datetime(allev["entry"]))
    irp.update(n_dev_events=int(len(dev)), n_sample_events=int(len(runs["CW1"].trades)))
    dec = decide(g["t"], g["mean_daily"], ev.get("mean", -1.0), out["CW1"]["gate_25bps"]["mean_daily"], irp["IR_post"])
    tr = runs["CW1"].trades.copy()
    rep = {}
    c1 = F._ols_intercept(tr)
    ss = backtest.same_stock_baseline(rf, p, 63, smp["cohorts"][0], last)
    c3 = float((tr["excess_net"] - tr["ticker"].map(ss)).mean())
    win = rule.all_winners(block=True)
    win = win[pd.to_datetime(win["date"]).isin(smp["cohorts"])]
    wr = engine.run_cohorts(win, p, H=63, cost_bps=cw.BASE_BPS, start=smp["cohorts"][0], end=smp["cohorts"][-1],
                            cache=cache, beta=rf.beta).trades
    wr["MOM"], wr["ID"] = cw_dev.at(rule.mom, wr), cw_dev.at(rule.ID, wr)
    z = []
    for _, gg in wr.groupby("signal_date"):
        if len(gg) >= 3:
            gg = gg.copy()
            for c in ("MOM", "ID"):
                sd = gg[c].std(ddof=1)
                gg["z" + c] = (gg[c] - gg[c].mean()) / sd if sd > 0 else 0.0
            z.append(gg)
    z = pd.concat(z)
    r2 = gates.ols_cluster(z["excess_net"].to_numpy(float),
                           np.column_stack([np.ones(len(z)), z["zMOM"], z["zID"]]).astype(float),
                           pd.to_datetime(z["signal_date"]).to_numpy())
    rep["signatures"] = {"C1_intercept": c1["a"], "C1_pass": bool(c1["a"] > 0), "C2_ID_slope": float(r2["b"][2]),
                         "C2_pass": bool(r2["b"][2] < 0), "C3_mean_e_minus_base": c3, "C3_pass": bool(c3 > 0)}
    rng = np.random.default_rng(PLACEBO_SEED)
    pm = []
    for _ in range(N_PLACEBO):
        ps = cw_dev.placebo_names(sigs["CW1"], rule, rng)
        rr = engine.run_cohorts(ps, p, H=63, cost_bps=cw.BASE_BPS, start=smp["cohorts"][0], end=smp["cohorts"][-1],
                                cache=cache, beta=rf.beta)
        pm.append(float(gates.window(rr.daily["ct_excess_net"], first, last).mean()))
    rep["placebo_percentile"] = float(np.mean(np.asarray(pm) < g["mean_daily"]))
    seg = signals.segments(p.adj_close.columns)
    rep["by_segment"] = {s: {"n": int(len(x)), "mean_e": float(x["excess_net"].mean())}
                         for s, x in tr.groupby(tr["ticker"].map(seg))}
    mp = rf.M_pct.reindex(pd.to_datetime(tr["signal_date"])).to_numpy(float)
    e = tr["excess_net"].to_numpy(float)
    rep["M_pct_split_frozen_v3"] = {"ge_1": {"n": int((mp >= 1).sum()), "mean_e": float(e[mp >= 1].mean()) if (mp >= 1).any() else None},
                                    "lt_1": {"n": int((mp < 1).sum()), "mean_e": float(e[mp < 1].mean()) if (mp < 1).any() else None}}
    rep["tracker_vs_read"] = tracker_differences(paper, sigs["CW1"], runs["CW1"].trades)
    return {"variants": out, "P_CW": {"gate_t": g["t"], "p_one_sided": float(1 - norm.cdf(g["t"])),
                                      "gate_mean": g["mean_daily"], "event_mean": ev.get("mean"),
                                      "gate_mean_25bps": out["CW1"]["gate_25bps"]["mean_daily"]},
            "IR_post": irp, "decision": dec, "reported": rep}


def tracker_differences(paper: Path, sig: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """Countable CW1 buys and rolls the tracker issued against the read's event set (the read's data govern)."""
    t = [r for r in cw_paper.read_rows(paper, "tickets")
         if r["variant"] == "CW1" and r["action"] in ("buy", "roll") and str(r.get("sample", "")).startswith("countable")]
    issued = {(r["signal_date"], r["ticker"]) for r in t}
    read = {(str(pd.Timestamp(d).date()), tk) for d, tk in zip(sig["date"], sig["ticker"])}
    entered = {(str(pd.Timestamp(d).date()), tk) for d, tk in zip(trades["signal_date"], trades["ticker"])}
    return {"tracker_countable_tickets": len(issued), "read_signals": len(read), "read_entered": len(entered),
            "in_tracker_not_read": sorted(issued - read), "in_read_not_tracker": sorted(read - issued)}


def read(rerun_reason=None, env_reason=None, closed=(), calendar_reason=None, exited=(), exit_reason=None,
         now=None, data: cw_paper.Data | None = None, countable_after="git", verify=True,
         paper: Path | None = None) -> dict:
    now = livecal.utc(now) if now is not None else livecal.now_utc()
    closed = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(closed))))) if len(closed) else pd.DatetimeIndex([])
    exits = parse_exits(exited)
    pre = preflight(now, rerun_reason, env_reason, closed, calendar_reason, exits, exit_reason,
                    countable_after=countable_after, verify=verify, paper=paper)
    smp = pre["sample"]
    stamp = livecal.iso(now).replace(":", "").replace("-", "")
    start = {"kind": "start", "time_utc": livecal.iso(now), "window": [str(smp["first"].date()), str(smp["last"].date())],
             "first_cohort": str(smp["cohorts"][0].date()), "last_cohort": str(smp["cohorts"][-1].date()),
             "closed": [str(d.date()) for d in closed], "calendar_reason": calendar_reason,
             "exits": {k: str(v.date()) for k, v in exits.items()}, "exit_reason": exit_reason,
             "rerun_reason": rerun_reason, "env_reason": env_reason,
             "inputs_sha256": input_sha256() if data is None else {"data": data.source}}
    _marker(start)                                       # before any outcome is computed
    _runlog(f"read started: window {start['window']}, cohorts {start['first_cohort']}..{start['last_cohort']}; "
            f"reason: {rerun_reason or 'first read'}")
    if data is None:
        allc = livecal.closures().union(closed)
        data = cw_paper.live_data(closed=allc)
    cov = check_data(data, smp, closed, exits)
    res = compute(data, smp, paper)
    doc = {"family": "CW", "claim": "P-CW", **res, "coverage": cov, "start": start,
           "sample": {"first": str(smp["first"].date()), "last": str(smp["last"].date()), "n_sessions": smp["n_sessions"],
                      "cohorts": [str(d.date()) for d in smp["cohorts"]],
                      "countable_after_utc": livecal.iso(smp["countable_after"])},
           "lock": pre["lock"], "code_sha256": {"cw.py": cw.code_sha256(), "cw_read.py": cw_lock.sha256(Path(__file__))},
           "consequence": res["decision"], "data": {"source": data.source,
                                                    **{k: v for k, v in data.report.items() if k != "history_bars_filled"}}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"read_{stamp}.json"
    with open(path, "x") as fh:
        fh.write(json.dumps(protocol.jsonable(doc), indent=1, default=str) + "\n")
    COPIES.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, COPIES / path.name)
    _marker({"kind": "complete", "time_utc": livecal.iso(livecal.now_utc()), "result": _rel(path),
             "sha256": cw_lock.sha256(path), "claimed": res["decision"]["claimed"],
             "outcome": res["decision"]["outcome"]})
    _runlog(f"read complete: {res['decision']['outcome']} (t {res['P_CW']['gate_t']:+.2f}); {_rel(path)}")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CW's prospective read (P-CW), once")
    ap.add_argument("--closed", nargs="*", default=[])
    ap.add_argument("--calendar-reason")
    ap.add_argument("--exited", nargs="*", default=[])
    ap.add_argument("--exit-reason")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--env-reason")
    a = ap.parse_args(argv)
    doc = read(a.rerun_reason, a.env_reason, a.closed, a.calendar_reason, a.exited, a.exit_reason)
    print(json.dumps(protocol.jsonable({"P_CW": doc["P_CW"], "decision": doc["decision"]}), indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except cw_lock.Refused as exc:
        print("refused:", exc)
        sys.exit(3)
