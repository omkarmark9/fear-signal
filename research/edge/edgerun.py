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
    if status.get("pressure", {}).get("rc") == 0 and pmf.exists():
        try:
            pm_ = json.load(open(pmf))
            bad = ([f for f in ((pm_.get("spy") or {}).get("flags") or []) if str(f).startswith("spy_q_error")]
                   + [f for f in (pm_.get("flags") or []) if str(f).startswith("spy_error")])
            if bad:
                part_chains["pressure"] += f" (SPY market column not priced: {bad[0]})"
        except Exception as ex:
            part_chains["pressure"] += f" (pressure manifest unreadable: {type(ex).__name__})"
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
    man["finished_ny"] = f"{ny_now():%Y-%m-%d %H:%M:%S}"
    json.dump(man, open(RUNS / f"{run_id}.run.json", "w"), indent=1, default=str)
    print(json.dumps({k: man[k] for k in ("run", "started_ny", "finished_ny", "n_rows", "market_coverage") if k in man}))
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
