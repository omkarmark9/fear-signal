"""The runner's CLI (LIVE_LETF 18.4):

    /home/user/.venv-edge/bin/python -I research/fy/code/fyl_ctl.py <command>

    am start | am finish --transcript <path>
    pm start | pm finish --transcript <path>
    weekly start | weekly finish --transcript <path>
    score [--through <date>]
    publish <run_id>
    dry-run [--kind am|pm] [--date <T>] [--model fake|real]     (outputs/fy_dryrun/ only)
    status
    flags: --rerun <reason>, --rehearsal (real read-only calls, outputs/fy_rehearsal/, no commit), --now <ISO> (tests)

Exit codes: 0 done, 3 retry these calls, 10 quiet, 20 stop and tell, 30 deadline passed, 40 hygiene check failed.
The last line printed is one JSON object: {"status", "run_id", "exit", "calls" or "retry", "message_path", ...}.

Research only: nothing here places, changes, reviews or cancels an order; the plans name read tools only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE) in sys.path:                                   # python -I: our own path, first (research/live has
    sys.path.remove(str(HERE))                              # a guard.py of model 1 that must not shadow ours)
sys.path.insert(0, str(HERE))
for _p in (str(REPO / "src"), str(REPO / "research" / "live"), str(REPO)):
    if _p not in sys.path:
        sys.path.append(_p)
sys.dont_write_bytecode = True

import fyl_common as C                                                  # noqa: E402


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fyl_ctl.py", description="fy leveraged-fund forecast runs (forecast only)")
    ap.add_argument("command", choices=["am", "pm", "weekly", "score", "publish", "dry-run", "status"])
    ap.add_argument("arg", nargs="?", help="start | finish (am, pm, weekly); a run id (publish)")
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--rerun", default=None, metavar="REASON")
    ap.add_argument("--rehearsal", action="store_true")
    ap.add_argument("--now", default=None, help="tests only: the clock's first reading (ISO)")
    ap.add_argument("--through", default=None)
    ap.add_argument("--kind", default="pm", choices=["am", "pm"])
    ap.add_argument("--date", default=None)
    ap.add_argument("--model", default="fake", choices=["fake", "real"])
    ap.add_argument("--dryrun-root", default=None, help=argparse.SUPPRESS)      # tests: a temporary world root
    ap.add_argument("--paths", type=int, default=None, help=argparse.SUPPRESS)  # dry-run: paths per engine
    return ap


def _today(ctx: C.Ctx) -> str:
    return C.ds(C.ny(ctx.now()))


def dispatch(a, ctx: C.Ctx | None) -> dict:
    import fyl_run as RUN
    if a.command == "dry-run":
        import fyl_world as W
        if str(HERE / "tests") not in sys.path:
            sys.path.insert(1, str(HERE / "tests"))                 # the fake model lives with the tests
        T = a.date or "2026-12-18"
        root = Path(a.dryrun_root) if a.dryrun_root else (REPO / C.cfg()["paths"]["dryrun"] /
                                                           C.compact(C.Clock()()))
        out = W.dry_run(root, kind=a.kind, T=T, model=a.model, n_paths=a.paths)
        last = out.get(a.kind) or out.get(f"{a.kind}_start") or {}
        mp = last.get("message_path")
        return {"status": last.get("status", "stop"), "run_id": last.get("run_id"), "exit": last.get("exit", 20),
                "message_path": str(root / mp) if mp else None, "world": str(root),
                "reason": last.get("reason")}
    if ctx is None:
        mode = "rehearsal" if a.rehearsal else "live"
        ctx = C.repo_ctx(mode, now=a.now)
    elif a.now:
        ctx.now = C.Clock(start=a.now)
    if a.command in ("am", "pm", "weekly"):
        if a.arg not in ("start", "finish"):
            raise C.FylStop(C.STOP, f"{a.command} needs start or finish")
        T = a.date or _today(ctx)
        if a.arg == "start":
            return RUN.start(ctx, a.command, T, rerun=a.rerun)
        tr = a.transcript or C.default_transcript()
        if tr is None or not Path(tr).exists():
            raise C.FylStop(C.STOP, "transcript not found")
        return RUN.finish(ctx, a.command, T, tr)
    if a.command == "score":
        return RUN.score(ctx, a.through)
    if a.command == "publish":
        if not a.arg:
            raise C.FylStop(C.STOP, "publish needs a run id")
        r = RUN.publish(ctx, a.arg)
        return {"status": "done" if r.get("pushed") else "stop", "run_id": a.arg,
                "exit": C.DONE if r.get("pushed") or not ctx.git else C.STOP, **r}
    if a.command == "status":
        return RUN.status(ctx)
    raise C.FylStop(C.STOP, f"unknown command {a.command}")


def main(argv=None, ctx: C.Ctx | None = None, out=None) -> int:
    out = out or sys.stdout
    a = parser().parse_args(argv)
    try:
        r = dispatch(a, ctx)
    except C.FylStop as e:
        r = {"status": e.status, "run_id": None, "exit": e.code, "reason": e.reason, **e.extra}
    except Exception as e:                                          # noqa: BLE001 - one line, stop and tell
        r = {"status": "stop", "run_id": None, "exit": C.STOP, "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    if r.get("reason") and r.get("status") != "quiet":
        print(str(r["reason"]).splitlines()[0][:300], file=out)
    keep = {k: v for k, v in r.items() if k in ("status", "run_id", "exit", "calls", "retry", "message_path",
                                                 "pushed", "reason", "warnings", "world", "universe",
                                                 "action_needed", "through", "changed", "leases", "unsealed",
                                                 "unpushed", "last_sealed", "lock_file", "basis_missing")}
    print(json.dumps(C.clean(keep), sort_keys=True, separators=(",", ":")), file=out)
    return int(r.get("exit", C.STOP))


if __name__ == "__main__":
    sys.exit(main())
