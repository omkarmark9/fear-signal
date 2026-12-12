"""One combined forecast file per run (the five asks): outputs/edge/runs/<origin>_<am|pm>.csv.

  am  after model 1's 06:12 ET run; inputs are the prior close and the option quotes as of that close.
  pm  started about 14:53 ET on live prices; lands by about 15:10 ET, before the 15:25 decision.

Parts (independent parts run in parallel; each is its own process with its own log):
  live      asks 1 and 5: per-name exits, P vs the option-implied Q (and the owner's B0), and the drop list
            net of options -> <run>.csv, renamed <run>.exits.csv (its manifest's sha256 still matches)
  pressure  ask 2 -> <run>.pressure.csv
  supply    ask 4 -> <run>.supply.csv
  events    ask 3; started when live ends, reusing live's archived option chains -> <run>.events.csv
The union of their rows (one row per name or event; model, market, model_version on every row) is written
atomically to <run>.csv with <run>.run.json (each part's status, seconds, rows, sha256). A failed or
overdue part (still running at the deadline: 09:25 for am, 15:50 for pm) is left out and named in the run
manifest; the run still lands. A pm part that lands after 15:10 misses the 15:25 decision but is still logged
before the close, so it is scored.

  python -m research.edge.edgerun --run am|pm [--rerun]                  the record (default parts and deadline)
  python -m research.edge.edgerun --run am|pm --tag TAG [--parts live,pressure,supply,events] [--deadline HH:MM]
An untagged run refuses to start after its deadline or to replace an existing run file without --rerun (the
manifest then records the replaced file's sha256; git keeps the earlier version).

Amendment A10: <run>.run.json also carries 'regime' (section 10's selloff proxy for the origin, a label for the
reader that changes no forecast; regime_label) and 'warnings' (codes, with 'warnings_detail'): spy_q_error when the
pressure part's SPY market (Q) branch did not price (its manifest or rows say why; C9's market column is then blank),
vix_source_stale when the VIX closes the label and the scorer read end before the last completed session, and
part_not_included:<part> for a requested part that is not in the run file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
LOGS = ROOT / "data" / "raw" / "edge" / "runlogs"
NY = "America/New_York"
COLS = ["run", "origin", "asof_ny", "section", "key", "event", "horizon_sessions", "S0", "exit_day", "model", "market",
        "gap", "owner", "other", "other_name", "unit", "model_engine", "market_method", "model_version", "flags", "detail"]
# a part still running at the deadline is stopped and left out: forecasts must be logged before the window opens
# (am: before 09:30, the first session of its window; pm: before the origin's own close, its S0 when scored)
DEFAULT_DEADLINE = {"am": "09:25", "pm": "15:50"}
# parts in the record (the scheduled runs use this default): asks 1+5 (live), 2 (pressure), and asks 4 (supply)
# and 3 (events), which joined with their validated code (Amendments A5, A6)
DEFAULT_PARTS = ("live", "pressure", "supply", "events")


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).tz_localize(None)


def _sha(fn: Path) -> str:
    return hashlib.sha256(fn.read_bytes()).hexdigest() if fn.exists() else ""


def market_coverage(df: pd.DataFrame) -> dict:
    """How many rows carry a market value, per part: a low count means the option or prediction-market data was
    unavailable (Yahoo rate limits; Yahoo blanks option bids and asks overnight), not that the market agrees."""
    out = {}
    sec, ev, mk = df["section"].astype(str), df["event"].astype(str), df["market"].notna()
    t = (sec == "exit") & (ev == "target")
    if t.any():
        out["exits_target"] = f"{int((t & mk).sum())}/{int(t.sum())}"
    st = (sec == "events.move") & (ev == "straddle_move")
    if st.any():
        out["events_straddle"] = f"{int((st & mk).sum())}/{int(st.sum())}"
    sp = sec.str.startswith("supply")
    if sp.any():
        out["supply_rows_with_market"] = f"{int((sp & mk).sum())}/{int(sp.sum())}"
    return out


def market_coverage_detail(df: pd.DataFrame) -> dict:
    """Amendment A10 (R8): coverage against the rows that could have a market. Most supply rows name no contract (122/441
    on 2026-12-10_am read as a gap, but 122 of the 125 rows that name a contract had a value); pressure's SPY/C9 rows
    (option-implied) are counted apart from its prediction-market rows; exit names without a market are split by their
    first cause flag (q_suppressed:<gate>, no_pre_event_expiry, pre_event_quotes_unusable, chain_error, no_origin_bar;
    else other). market_coverage is unchanged."""
    out = {}
    sec, ev, mk = df["section"].astype(str), df["event"].astype(str), df["market"].notna()
    mm = (df["market_method"] if "market_method" in df else pd.Series("", index=df.index)).astype(str).str.strip().str.lower()
    named = ~mm.isin(["", "none", "nan", "<na>"])
    sp = sec.str.startswith("supply")
    if sp.any():
        out["supply_contract_rows_with_market"] = f"{int((sp & named & mk).sum())}/{int((sp & named).sum())}"
    ps = sec == "pressure"
    if ps.any():
        spy = ps & df["key"].astype(str).isin(["spy", "c9"]) & (ev.str.startswith("close_le_") | (ev == "fires"))
        out["pressure_contract_rows_with_market"] = f"{int((ps & named & mk).sum())}/{int((ps & named).sum())}"
        out["pressure_spy_c9_with_market"] = f"{int((spy & mk).sum())}/{int(spy.sum())}"
    t = (sec == "exit") & (ev == "target") & ~mk
    if t.any() and "flags" in df:
        why = {}
        for f in df.loc[t, "flags"].fillna("").astype(str):
            parts = [x for x in f.split(";") if x.startswith(("q_suppressed", "no_pre_event", "pre_event_quotes",
                                                              "chain_error", "no_origin_bar"))]
            k = parts[0] if parts else "other"
            why[k] = why.get(k, 0) + 1
        out["exits_without_market_by_cause"] = dict(sorted(why.items()))
    return out


def spy_snapshot_record(t0: pd.Timestamp, tag: str = "") -> dict:
    """Amendment A10 (R9): did the evening snapshot the am run reads archive SPY's chains (C9's market column)? From
    snapshot.spy_status: {'ok', 'reason', 'recorded'}; recorded is False when the snapshot predates A10 (no spy_ok in
    its _complete.json) or is missing or unreadable (the run's chains_source says so). Never raises."""
    try:
        from .snapshot import spy_status
        ok, why = spy_status(t0, tag)
    except Exception as ex:
        return {"ok": False, "reason": f"error:{type(ex).__name__}: {str(ex)[:120]}", "recorded": False}
    unrecorded = why.startswith(("snapshot has no spy_ok", "no ", "unreadable"))
    return {"ok": bool(ok), "reason": why, "recorded": not unrecorded}


def regime_label(t0: pd.Timestamp, vix: pd.Series | None = None, info: dict | None = None) -> dict:
    """Amendment A10 (a label for the reader; it changes no forecast): section 10's selloff proxy for the run's origin,
    on the series the scorer reads (scoreedge.vix_closes: Cboe's official closes, FRED VIXCLS for dates Cboe lacks,
    NYSE sessions only, nothing after the last completed session): ratio = the origin's close / the mean of the 50
    prior session closes; a selloff day when the ratio is >= 1.25; the first day of an episode when the previous
    selloff day is more than 5 sessions earlier. Section 10 decides episodes at scoring time, from the same series.
    A pm run is made before its origin's close: status origin_vix_missing, with the close at which the origin would be
    a selloff day when the closes run through the session before it. Never raises."""
    try:
        from . import livedata, scoreedge as se
        t0 = pd.Timestamp(t0).normalize()
        if vix is None:
            vix, info = se.vix_closes()
        v = pd.Series(vix, dtype=float).dropna().sort_index()
        out = {"origin": f"{t0:%Y-%m-%d}",
               "rule": (f"VIX close >= {se.SELLOFF_RATIO} x the mean of the prior {se.BASE_SESSIONS} session closes; "
                        f"first day of an episode when the previous selloff day is more than {se.EPISODE_GAP} sessions "
                        "earlier (PREREG_P.md section 10)"),
               "vix_source": info or {}}
        days, _ = se.selloff_days(v)
        pos = {d: i for i, d in enumerate(v.index)}
        prior = v[v.index < t0]
        base = float(prior.iloc[-se.BASE_SESSIONS:].mean()) if len(prior) >= se.BASE_SESSIONS else float("nan")
        prev = [d for d in days if d < t0]
        out["previous_selloff_day"] = f"{prev[-1]:%Y-%m-%d}" if prev else ""
        if t0 in pos:
            gap = pos[t0] - pos[prev[-1]] if prev else None
            c = float(v.loc[t0])
            sel = bool(np.isfinite(base) and c >= se.SELLOFF_RATIO * base)
            out.update(status="ok", vix_close=c, vix_prior50_mean=base,
                       ratio=c / base if np.isfinite(base) else float("nan"), label="selloff" if sel else "ordinary",
                       episode_first_day=bool(sel and (gap is None or gap > se.EPISODE_GAP)),
                       sessions_since_previous_selloff=gap)
            return out
        out.update(status="origin_vix_missing", last_vix_date=f"{v.index[-1]:%Y-%m-%d}" if len(v) else "")
        lc = livedata._livecal()
        before = lc.sessions_between(t0 - pd.Timedelta(days=12), t0 - pd.Timedelta(days=1))
        if len(prior) and len(before) and prior.index[-1] == before[-1] and np.isfinite(base):
            gap = len(prior) - pos[prev[-1]] if prev else None
            out.update(vix_prior50_mean=base, selloff_if_close_at_or_above=se.SELLOFF_RATIO * base,
                       episode_first_day_if_selloff=bool(gap is None or gap > se.EPISODE_GAP),
                       sessions_since_previous_selloff=gap)
        return out
    except Exception as ex:
        return {"status": f"error:{type(ex).__name__}", "detail": str(ex)[:200]}


def spy_q_failure(manifest: dict | None, rows: pd.DataFrame | None) -> str:
    """Why the pressure part's SPY market (Q) branch gave no price (Amendment A10), '' when nothing says it failed: its
    manifest (spy.flags 'spy_q_error:...'; flags 'spy_error:...' when the whole SPY block failed), else its rows (a
    spy or c9 row flagged 'q_error:...')."""
    if manifest:
        for f in (manifest.get("spy") or {}).get("flags") or []:
            if str(f).startswith("spy_q_error"):
                return str(f)
        for f in manifest.get("flags") or []:
            if str(f).startswith("spy_error"):
                return str(f)
    if rows is not None and len(rows) and {"key", "flags"} <= set(rows.columns):
        m = rows["key"].astype(str).isin(["spy", "c9"]) & rows["flags"].astype(str).str.contains("q_error:", regex=False)
        if m.any():
            return "rows:" + str(rows.loc[m, "flags"].iloc[0])
    return ""


def run_warnings(man: dict, parts, pressure_manifest: dict | None, pressure_rows: pd.DataFrame | None) -> tuple[list, dict]:
    """(codes, detail) for <run>.run.json (Amendment A10): part_not_included:<part>, spy_q_error, spy_snapshot_not_ok
    (an am run whose evening snapshot recorded that SPY's chains were not archived), vix_source_stale."""
    codes, detail = [], {}
    for k in parts:
        st = man["parts"].get(k, {})
        if not st.get("included"):
            codes.append(f"part_not_included:{k}")
            detail[f"part_not_included:{k}"] = f"rc={st.get('rc')}"
    if "pressure" in parts and man["parts"].get("pressure", {}).get("included"):
        why = spy_q_failure(pressure_manifest, pressure_rows)
        if why:
            codes.append("spy_q_error")
            detail["spy_q_error"] = why
    ss = man.get("spy_snapshot") or {}
    if "pressure" in parts and ss.get("recorded") and not ss.get("ok"):
        codes.append("spy_snapshot_not_ok")
        detail["spy_snapshot_not_ok"] = str(ss.get("reason", ""))
    vs = (man.get("regime") or {}).get("vix_source") or {}
    if vs.get("stale"):
        codes.append("vix_source_stale")
        detail["vix_source_stale"] = (f"VIX closes used through {vs.get('used_through')}, last completed session "
                                      f"{vs.get('cutoff')}")
    return codes, detail


def _start(part: str, args: list, run_id: str) -> tuple[subprocess.Popen, Path]:
    LOGS.mkdir(parents=True, exist_ok=True)
    lf = LOGS / f"{run_id}_{part}.log"
    fh = open(lf, "w")
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    p = subprocess.Popen([sys.executable, "-m", f"research.edge.{part}"] + args, cwd=ROOT, stdout=fh,
                         stderr=subprocess.STDOUT, env=env)
    return p, lf


def run(run: str, tag: str = "", parts=DEFAULT_PARTS, deadline: str | None = None,
        live_names: str | None = None, rerun: bool = False) -> Path:
    from .live import run_origin
    now = ny_now()
    t0 = run_origin(run, now)
    run_id = f"{t0:%Y-%m-%d}_{run}" + (f"_{tag}" if tag else "")
    dl = None
    if deadline:
        hh, mm = (int(x) for x in deadline.split(":"))
        dl = now.normalize() + pd.Timedelta(hours=hh, minutes=mm)
    prev = ""
    if not tag:
        # the record: never start after the deadline, and never replace a logged file without saying so
        if dl is not None and now >= dl:
            raise SystemExit(f"{run_id}: it is {now:%H:%M} NY, past the {deadline} deadline; not run")
        if (RUNS / f"{run_id}.csv").exists():
            if not rerun:
                raise SystemExit(f"{run_id}.csv exists; pass --rerun to replace it before the deadline")
            prev = _sha(RUNS / f"{run_id}.csv")
    tagargs = ["--tag", tag] if tag else []
    man = {"run": run_id, "origin": f"{t0:%Y-%m-%d}", "started_ny": f"{now:%Y-%m-%d %H:%M:%S}", "deadline_ny": deadline,
           "parts_requested": list(parts), "parts": {}}
    if prev:
        man["replaces_csv_sha256"] = prev
    procs = {}
    T = {}
    # am: the option quotes as of t0's close come from the evening snapshot (snapshot.py, Amendment A7), because
    # Yahoo blanks option bids and asks overnight; without a usable snapshot the parts fetch live and say so
    snap = None
    if run == "am":
        from .snapshot import snapshot_dir, usable
        ok, why = usable(t0)
        man["chains_source"] = f"close_snapshot:{snapshot_dir(t0).name}" if ok else f"yahoo_live ({why})"
        if ok:
            snap = snapshot_dir(t0).name
        man["spy_snapshot"] = spy_snapshot_record(t0)            # A10 (R9)
    else:
        man["chains_source"] = "yahoo_live"
    if "live" in parts:
        procs["live"] = _start("live", ["--run", run] + tagargs + (["--names", live_names] if live_names else [])
                               + (["--replay", snap] if snap else []), run_id)
    if "pressure" in parts:
        # the SPY chains for C9 come from the same snapshot (Amendment A9; a snapshot without SPY leaves the market
        # column blank with q_error:not_in_replay instead of pricing from blanked overnight quotes)
        procs["pressure"] = _start("pressure", ["--run", run] + tagargs + (["--replay", snap] if snap else []), run_id)
    if "supply" in parts:
        # supply's --origin is the information date, the New York date the run is made: its inputs are filtered to
        # what was public by then (an am run is made the morning after t0, after Asian releases and with that
        # morning's prediction-market quotes); t0 stays the file's origin
        info_day = now.normalize()
        man["supply_origin"] = f"{info_day:%Y-%m-%d}"
        procs["supply"] = _start("supply", ["--origin", f"{info_day:%Y-%m-%d}", "--run", run, "--out",
                                            str(RUNS / f"{run_id}.supply.csv")], run_id)
    for k in procs:
        T[k] = time.time()
    events_started = "events" not in parts
    status = {}
    while procs:
        for k, (p, lf) in list(procs.items()):
            rc = p.poll()
            if rc is not None:
                status[k] = {"rc": rc, "seconds": round(time.time() - T[k], 1), "log": str(lf.relative_to(ROOT))}
                del procs[k]
        if not events_started and "live" not in procs:
            live_ok = status.get("live", {}).get("rc") == 0
            args = ["--origin", f"{t0:%Y-%m-%d}", "--run", run, "--out", str(RUNS / f"{run_id}.events.csv")] + tagargs
            if snap:
                args += ["--chains", snap]
            elif live_ok:
                args += ["--chains", run_id]
            procs["events"] = _start("events", args, run_id)
            T["events"] = time.time()
            events_started = True
        if dl is not None and ny_now() >= dl:
            for k, (p, lf) in list(procs.items()):
                p.terminate()
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                status[k] = {"rc": "terminated_at_deadline", "seconds": round(time.time() - T[k], 1),
                             "log": str(lf.relative_to(ROOT))}
                del procs[k]
            break
        time.sleep(2)

    # gather the parts
    frames = []
    live_fn, exits_fn = RUNS / f"{run_id}.csv", RUNS / f"{run_id}.exits.csv"
    if status.get("live", {}).get("rc") == 0 and live_fn.exists():
        live_fn.replace(exits_fn)
    src = {"live": exits_fn, "pressure": RUNS / f"{run_id}.pressure.csv", "supply": RUNS / f"{run_id}.supply.csv",
           "events": RUNS / f"{run_id}.events.csv"}
    part_chains = {"live": f"close_snapshot:{snap}" if snap else "yahoo_live",
                   "pressure": f"close_snapshot:{snap}" if snap else "yahoo_live",
                   "events": (f"close_snapshot:{snap}" if snap else
                              (f"archive:{run_id} (the live part's chains), else yahoo_live"
                               if status.get("live", {}).get("rc") == 0 else "yahoo_live")),
                   "supply": "none"}
    # pressure's own manifest says whether its SPY market column was priced from those chains (Amendment A9)
    pmf = RUNS / f"{run_id}.pressure.manifest.json"
    pman = None
    if status.get("pressure", {}).get("rc") == 0 and pmf.exists():
        try:
            pm_ = json.load(open(pmf))
            pman = pm_
            bad = ([f for f in ((pm_.get("spy") or {}).get("flags") or []) if str(f).startswith("spy_q_error")]
                   + [f for f in (pm_.get("flags") or []) if str(f).startswith("spy_error")])
            if bad:
                part_chains["pressure"] += f" (SPY market column not priced: {bad[0]})"
        except Exception as ex:
            part_chains["pressure"] += f" (pressure manifest unreadable: {type(ex).__name__})"
    prows = None
    for k, fn in src.items():
        st = status.get(k, {"rc": "not_run"})
        ok = st.get("rc") == 0 and fn.exists()
        st.update(file=fn.name if fn.exists() else "", sha256=_sha(fn) if ok else "", included=ok,
                  chains_source=part_chains[k])
        if ok:
            d = pd.read_csv(fn)
            st["rows"] = int(len(d))
            d["part"] = k
            frames.append(d)
            if k == "pressure":
                prows = d
        man["parts"][k] = st
    # supply's own manifest says which sections failed and whether its validation file matches its code
    smf = RUNS / f"{run_id}.supply.csv.manifest.json"
    if "supply" in man["parts"] and smf.exists():
        try:
            sm = json.load(open(smf))
            sp = man["parts"]["supply"]
            if sp.get("included") and sm.get("csv_sha256") == sp.get("sha256"):
                sp.update(section_errors=sm.get("errors", {}),
                          validation_code_matches=sm.get("validation_code_matches"))
            else:
                sp["manifest_not_for_this_file"] = True
        except Exception as ex:
            man["parts"]["supply"]["manifest_unreadable"] = type(ex).__name__
    out = RUNS / f"{run_id}.csv"
    if frames:
        df = pd.concat(frames, ignore_index=True, sort=False)
        df["run"] = run_id
        df["origin"] = f"{t0:%Y-%m-%d}"
        for c in COLS:
            if c not in df:
                df[c] = pd.NA
        rest = [c for c in df.columns if c not in COLS]
        df = df[COLS + rest]
        tmp = out.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False, float_format="%.6g")
        tmp.replace(out)
        man["n_rows"] = int(len(df))
        man["rows_by_section"] = {str(k): int(v) for k, v in df["section"].value_counts().items()}
        man["csv_sha256"] = _sha(out)
        man["market_coverage"] = market_coverage(df)
        man["market_coverage_detail"] = market_coverage_detail(df)          # A10 (R8)
        # A10: each part's model_version as logged on its rows (the engine strings; e.g. edge-live-1.4, events-1.5)
        man["model_versions"] = {str(k): sorted({str(v) for v in g.dropna()})
                                 for k, g in df.groupby("part", sort=True)["model_version"]}
    # Amendment A10: section 10's selloff label for the origin (after the parts, so the VIX cache is the one the
    # pressure part refreshed) and the run's warnings; the run file itself is already written and does not change
    man["regime"] = regime_label(t0)
    man["warnings"], man["warnings_detail"] = run_warnings(man, parts, pman, prows)
    man["finished_ny"] = f"{ny_now():%Y-%m-%d %H:%M:%S}"
    json.dump(man, open(RUNS / f"{run_id}.run.json", "w"), indent=1, default=str)
    print(json.dumps({k: man[k] for k in ("run", "started_ny", "finished_ny", "n_rows", "market_coverage", "warnings")
                      if k in man}))
    for k, st in man["parts"].items():
        print(f"  {k}: rc={st.get('rc')} rows={st.get('rows', 0)} {st.get('seconds', '')}s included={st.get('included')}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["am", "pm"], required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--parts", default=",".join(DEFAULT_PARTS))
    ap.add_argument("--deadline", default=None, help="HH:MM New York; default 09:25 for am, 15:50 for pm")
    ap.add_argument("--live-names", default=None, help="development only: a subset of names for the live part")
    ap.add_argument("--rerun", action="store_true", help="replace an existing run file (before the deadline only)")
    a = ap.parse_args(argv)
    dl = a.deadline if a.deadline is not None else DEFAULT_DEADLINE[a.run]
    if a.live_names and not a.tag:
        raise SystemExit("--live-names is for tagged development runs only")
    if not a.tag and (a.deadline is not None or a.parts != ",".join(DEFAULT_PARTS)):
        raise SystemExit("the record uses the default parts and deadline; use --tag for anything else")
    run(a.run, a.tag, tuple(a.parts.split(",")), dl, a.live_names, a.rerun)


if __name__ == "__main__":
    main()
