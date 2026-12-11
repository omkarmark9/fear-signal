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
# parts in the record: asks 3 (events) and 4 (supply) join from the first run after their code is committed
# with its own validation (Amendment A5); the scheduled runs use this default
DEFAULT_PARTS = ("live", "pressure")


def ny_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY).tz_localize(None)


def _sha(fn: Path) -> str:
    return hashlib.sha256(fn.read_bytes()).hexdigest() if fn.exists() else ""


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
    if "live" in parts:
        procs["live"] = _start("live", ["--run", run] + tagargs + (["--names", live_names] if live_names else []), run_id)
    if "pressure" in parts:
        procs["pressure"] = _start("pressure", ["--run", run] + tagargs, run_id)
    if "supply" in parts:
        procs["supply"] = _start("supply", ["--origin", f"{t0:%Y-%m-%d}", "--run", run, "--out",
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
            args = ["--origin", f"{t0:%Y-%m-%d}", "--run", run, "--out", str(RUNS / f"{run_id}.events.csv")]
            if live_ok:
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
    for k, fn in src.items():
        st = status.get(k, {"rc": "not_run"})
        ok = st.get("rc") == 0 and fn.exists()
        st.update(file=fn.name if fn.exists() else "", sha256=_sha(fn) if ok else "", included=ok)
        if ok:
            d = pd.read_csv(fn)
            st["rows"] = int(len(d))
            d["part"] = k
            frames.append(d)
        man["parts"][k] = st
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
    man["finished_ny"] = f"{ny_now():%Y-%m-%d %H:%M:%S}"
    json.dump(man, open(RUNS / f"{run_id}.run.json", "w"), indent=1, default=str)
    print(json.dumps({k: man[k] for k in ("run", "started_ny", "finished_ny", "n_rows") if k in man}))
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
