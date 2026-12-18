"""The am and pm runs (LIVE_LETF sections 5, 9, 14, 15) and the weekly finish.

start:  session and deadline checks, recovery, the start checks of section 14 (data set, parameter file, committed
        code, guard self-check), the lock and the lease, the plan of Robinhood calls.
finish: parse and save the calls (fyl_rh); Yahoo (am: incremental refresh after 07:20; pm: fallback prices only); the
        forecast-only state (fyl_state); forecasts (fy_model) under the degrade ladder; rows (9.2-9.4), hook, message;
        staging, seal (fyl_files), publish (fyl_git); the am then resolves and scores (fyl_score).

Nothing is written to outputs/fy at or after the nothing-written time; an ops row is kept under
data/raw/letf/live/runs/<run_id>/ until the next publish commits it (so no fy file is left uncommitted in outputs/fy at
the end of a turn). fyl_run reads market data only through fyl_state (and the snapshot it writes).
"""
from __future__ import annotations

import gzip
import inspect
import io
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_common as C
import fyl_files as FF
import fyl_git as GIT
import fyl_hook as HOOK
import fyl_message as MSG
import fyl_plan as PL
import fyl_rh as RH
import fyl_state as S
import fyl_yahoo as Y

R = C.cfg()["run"]
FLAG_ORDER = ("earn_block", "earn_unknown", "earn_unverified", "earn_timing_unknown", "params_peers", "short_history",
              "state_stale", "src_yahoo_last", "source_conflict", "suspect_jump", "close_revised", "yahoo_stale",
              "no_rh",
              "no_live_quote", "stale_quote", "quote_mismatch", "wide_spread", "low_price", "near_floor", "etn",
              "aum_stale", "n_10k", "no_forecast")
WIDE_CORE = ["run_id", "entry_session", "ticker", "group", "subgroup", "pair_id", "leverage", "pair_rank", "ai_tag",
             "netoptics", "scored", "px_ref", "u_ret_today", "u_trend200", "u_dd252", "sigma_m", "sigma_c", "exit_id",
             "hold_eff", "p_tp_m", "p_tp_c", "p_stop_m", "p_stop_c", "p_time_m", "p_time_c", "e_hold_m", "e_hold_c",
             "e_xlr_m", "e_xlr_c", "e_xlr_gap", "p_slip10_m", "p_slip10_c", "be_mu_m", "be_mu_c", "drag_hold",
             "hurdle_u_hold", "capacity_usd", "spread_bps", "cost_side_bps", "earn_next", "earn_in_hold",
             "rule_status", "rule_F", "rule_tp", "rule_stop", "rule_hold", "rule_size", "model_version", "param_hash",
             "cmp_version", "flags"]
WIDE_DETAIL = ["run_kind", "written_utc", "state_asof", "issuer", "underlying_key", "model_group", "ai_leg", "etn",
               "u_proxy", "u_px_ref", "px_ref_src", "px_ref_time", "rf", "cost_c", "cost_basis", "params_src", "tp",
               "stop", "max_hold", "earn_cut", "tp_px_ind", "stop_px_ind", "tp_u_move", "stop_u_move", "tau_tp_m",
               "tau_stop_m", "r_q05_m", "r_q25_m", "r_q50_m", "r_q75_m", "r_q95_m", "r_q05_c", "r_q50_c", "r_q95_c",
               "p_ruin_m", "p_ruin_c", "p_tp_gap_m", "p_tp_gap_c", "p_ambig_m", "p_ambig_c", "e_overshoot_m",
               "drag_vol_hold", "drag_carry_hold", "adv60_usd", "aum_usd", "aum_src", "aum_asof", "ruin_u_day",
               "earn_status", "earn_timing", "earn_react", "earn_src", "n_paths", "rule_id", "rule_hash", "note"]
WIDE_COLUMNS = WIDE_CORE + WIDE_DETAIL
GRID_COLUMNS = ["run_id", "ticker", "pair_id", "exit_id", "tp", "stop", "max_hold", "earn_cut", "hold_eff", "in_S",
                "p_tp_m", "p_tp_c", "p_stop_m", "p_stop_c", "e_hold_m", "e_hold_c", "e_xlr_m", "e_xlr_c", "r_q05_m",
                "r_q50_m", "r_q95_m", "r_q05_c", "r_q95_c", "p_slip10_m", "p_slip10_c", "p_ruin_m", "model_version",
                "param_hash", "cmp_version", "flags"]
PROB_COLS = {"p_tp_m", "p_tp_c", "p_stop_m", "p_stop_c", "p_time_m", "p_time_c", "p_slip10_m", "p_slip10_c",
             "p_ruin_m", "p_ruin_c", "p_tp_gap_m", "p_tp_gap_c", "p_ambig_m", "p_ambig_c"}
RET5_COLS = {"u_ret_today", "u_trend200", "u_dd252", "sigma_m", "sigma_c", "e_xlr_m", "e_xlr_c", "e_xlr_gap",
             "be_mu_m", "be_mu_c", "drag_hold", "hurdle_u_hold", "tp_u_move", "stop_u_move", "r_q05_m", "r_q25_m",
             "r_q50_m", "r_q75_m", "r_q95_m", "r_q05_c", "r_q50_c", "r_q95_c", "e_overshoot_m", "drag_vol_hold",
             "drag_carry_hold", "rf", "cost_c", "ruin_u_day"}
NUM2_COLS = {"e_hold_m", "e_hold_c", "tau_tp_m", "tau_stop_m"}
STATUS = {C.DONE: "done", C.RETRY: "retry", C.QUIET: "quiet", C.STOP: "stop", C.LATE: "late", C.HYGIENE: "hygiene"}


# --------------------------------------------------------------------------- small helpers

def res(status: str, run_id: str | None, code: int, **kw) -> dict:
    out = {"status": status, "run_id": run_id, "exit": code}
    out.update(kw)
    return out


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


U_FLOAT = ("h", "q", "ss62", "sigma_c_d", "partial", "react_k", "rf")


def u_row(u: dict) -> dict:
    """A schema-U row with the dtypes of 18.3 (the snapshot is JSON, where NaN is stored as null)."""
    row = dict(u)
    for c in U_FLOAT:
        row[c] = _f(row.get(c))
    row["n_hist"] = int(row.get("n_hist") or 0)
    row["n_paths"] = int(row.get("n_paths") or R["n_paths"])
    row["react_today"] = bool(row.get("react_today"))
    for c in ("underlying_key", "model_group", "asof", "earn_status", "flags"):
        row[c] = "" if row.get(c) is None else str(row.get(c))
    return row


def _r(x, nd):
    v = _f(x)
    return np.nan if not math.isfinite(v) else round(v, nd)


def order_flags(flags) -> str:
    """Row flags in the order of 9.9; no_forecast keeps its reason."""
    seen = {}
    for f in flags:
        if not f:
            continue
        base = f.split(":")[0]
        if base in FLAG_ORDER and base not in seen:
            seen[base] = f
    return ";".join(seen[b] for b in FLAG_ORDER if b in seen)


def universe_age_days(monday: str, T: str) -> int:
    """Calendar days from the universe snapshot's Monday to T."""
    return int((pd.Timestamp(T) - pd.Timestamp(monday)).days)


def universe_old(age_days: int) -> bool:
    """More than 6 calendar days (L4; A1 P10, review HO-3): on a session (Monday to Friday) exactly when the snapshot's
    Monday is before the Monday of T's week, i.e. the last weekly build failed or did not run."""
    return int(age_days) > int(R["universe_old_days"])


def _split_flags(s) -> list[str]:
    return [x for x in str(s or "").split(";") if x and x != "nan"]


def attempts(ctx: C.Ctx, T: str, kind: str) -> list[str]:
    """Run ids of (T, kind) that have a run directory, oldest first."""
    base = C.make_run_id(T, kind)
    if not ctx.runs_dir.exists():
        return []
    out = []
    for p in ctx.runs_dir.iterdir():
        if p.is_dir() and (p.name == base or p.name.startswith(base + "_r")):
            try:
                C.parse_run_id(p.name)
            except Exception:
                continue
            out.append(p.name)
    return sorted(out, key=lambda r: C.parse_run_id(r)[2])


def publish_info(ctx: C.Ctx, run_id: str) -> dict:
    return C.read_json(ctx.run_dir(run_id) / "publish.json", {}) or {}


def is_pushed(ctx: C.Ctx, run_id: str) -> bool:
    if not ctx.git:
        return True
    return bool(publish_info(ctx, run_id).get("pushed_utc"))


def _ops(ctx: C.Ctx, run_id: str, kind: str, command: str, started, code: int, phase: str, note: str = "",
         sealed=None, committed=None, pushed=None, degrade="", n_warn=0) -> None:
    row = {"run_id": run_id, "kind": kind, "command": command, "started_utc": C.iso(started),
           "ended_utc": C.iso(ctx.now()), "exit_code": code, "phase_reached": phase, "sealed_utc": sealed or "",
           "committed_utc": committed or "", "pushed_utc": pushed or "", "degrade_steps": degrade,
           "n_warnings": n_warn, "note": MSG._scrub(str(note))[:300]}
    FF.ops_row(ctx, row, writable=False)


# --------------------------------------------------------------------------- start checks (section 14)

def _lost_note(rep: dict | None) -> str:
    """The ops-log phrase for optional Robinhood calls that were lost (A1, P1): never silent."""
    ks = [x["k"] for x in (rep or {}).get("optional_lost", [])]
    return f"optional lost: {','.join(ks)}" if ks else ""


def _join_notes(*parts) -> str:
    return "; ".join(str(p) for p in parts if p)


def _release_after_error(ctx: C.Ctx, run_id: str, where: str, exc: BaseException) -> None:
    """An unexpected error ends the command: free the run's lease at once (review R3), so a `--rerun` (a new run id)
    is not refused by a dead attempt's lease for up to 40 minutes, i.e. past the pm's no-start time. The run lock
    already keeps commands apart; the lease only spans the gap between start and finish of one live attempt."""
    try:
        FF.release(ctx, run_id, f"{where}: {type(exc).__name__}: {str(exc)[:120]}")
    except Exception:                                              # noqa: BLE001 - never mask the original error
        pass


def guard_self_check() -> dict:
    import guard
    h = C.cfg()["hygiene"]
    here = Path(getattr(guard, "__file__", "")).resolve() == (C.CODE / "guard.py").resolve()
    if not here or not hasattr(guard, "check_window"):
        return {"ok": False, "why": "the imported guard is not research/fy/code/guard.py"}
    sig = str(inspect.signature(guard.check_window))
    ok = (sig == h["check_window_signature"] and pd.Timestamp(guard.DEV_END) == pd.Timestamp(h["dev_end"])
          and pd.Timestamp(guard.HO_END) == pd.Timestamp(h["ho_end"]))
    return {"ok": bool(ok), "signature": sig, "dev_end": C.ds(guard.DEV_END), "ho_end": C.ds(guard.HO_END)}


def imported_modules() -> dict[str, str]:
    """sha256 of every imported module under research/fy/code (the code section of the manifest)."""
    out = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            rel = p.relative_to(C.CODE.resolve())
        except ValueError:
            continue
        if p.suffix == ".py" and p.exists():
            out[str(rel)] = C.sha256_file(p)
    return dict(sorted(out.items()))


def checks(ctx: C.Ctx, kind: str) -> tuple[object, list[dict]]:
    """Returns (params, warnings); raises FylStop 20 or 40."""
    warnings = []
    missing = [n for n, p in (("data/raw/letf/bars", ctx.bars), ("manifest.json", ctx.raw / "manifest.json"),
                              ("rates.parquet", ctx.raw / "rates.parquet"), ("vix.parquet", ctx.raw / "vix.parquet"))
               if not Path(p).exists()]
    if missing:
        raise C.FylStop(C.STOP, f"the git-ignored data set is missing ({', '.join(missing)}): rebuild with "
                                "letf_data.py all outside 06:00-07:20 and 16:40-17:50 ET")
    g = guard_self_check()
    if not g["ok"]:
        raise C.FylStop(C.HYGIENE, f"guard self-check failed: {g}")
    if Path(ctx.finalists).exists():
        raise C.FylStop(C.HYGIENE, "FINALISTS.json is present; v1 expects none")
    model = ctx.get_model()
    try:
        params = model.load_params(*[str(p) for p in ctx.params_paths])
    except Exception as exc:                                     # ParamsError, OSError
        raise C.FylStop(C.STOP, f"parameter file: {type(exc).__name__}: {str(exc)[:160]}") from None
    if params.synthetic and ctx.mode in ("live", "rehearsal"):
        raise C.FylStop(C.STOP, "the parameter file is synthetic (make_test_params): live runs refuse it")
    if ctx.mode == "live":
        paths = [C.CODE / m for m in imported_modules()] + [C.CONFIG_PATH] + list(ctx.params_paths) + \
                [ctx.costs_csv, ctx.universe_csv]
        d = GIT.dirty(ctx.repo, [p for p in paths if Path(p).exists()])
        if d:
            raise C.FylStop(C.STOP, f"uncommitted or untracked changes: {d[:4]}; forecasts must come from "
                                    "committed code")
    try:
        if C.free_gb(ctx.live) < R["min_free_gb"]:
            warnings.append({"code": "disk", "detail": f"{C.free_gb(ctx.live):.1f} GB free"})
    except OSError:
        pass
    ctx.params = params
    return params, warnings


# --------------------------------------------------------------------------- start

def start(ctx: C.Ctx, kind: str, T, rerun: str | None = None) -> dict:
    T = C.ds(T)
    if kind == "weekly":
        return weekly_start(ctx, T)
    now = C.utc(ctx.now())
    if not C.is_session(T):
        return res("quiet", None, C.QUIET, reason="not a session")
    with FF.RunLock(C.run_lock_path_for(ctx), f"{kind} start"):
        FF.recover(ctx)
        att = attempts(ctx, T, kind)
        sealed = [a for a in att if FF.sealed_entry(ctx, a)]
        if rerun is None:
            if sealed:
                last = sealed[-1]
                if ctx.mode == "rehearsal":                    # review HO-1: a rehearsal pushes nothing
                    return res("quiet", last, C.QUIET, reason="already sealed (rehearsal, not pushed)")
                if is_pushed(ctx, last):
                    return res("quiet", last, C.QUIET, reason="already sealed and pushed")
                pub = publish(ctx, last, locked=True)
                return res("done", last, C.DONE, reason="already sealed", pushed=pub.get("pushed", False))
            run_id = att[-1] if att else C.make_run_id(T, kind)
        else:
            run_id = _rerun_id(ctx, T, kind, att, now)
        dl = C.deadlines(kind, T)
        if now > dl["no_start_after"]:
            C.atomic_write_json(ctx.run_dir(run_id) / "stub_manifest.json",
                                {"run_id": run_id, "kind": kind, "entry_session": T, "started_utc": C.iso(now),
                                 "reason": "started after the no-start time", "no_start_after":
                                 C.iso(dl["no_start_after"])})
            _ops(ctx, run_id, kind, "start", now, C.LATE, "start", "started after the no-start time")
            if kind == "pm" and C.is_half_day(T) and now >= C.close_utc(T):
                return res("late", run_id, C.LATE, reason=f"half day {T}: no pm run was made")
            return res("late", run_id, C.LATE, reason=f"{kind} not written: started {C.ny_hm(now)} ET")
        try:
            params, warnings = checks(ctx, kind)
        except C.FylStop as e:
            e.extra.setdefault("run_id", run_id)
            _ops(ctx, run_id, kind, "start", now, e.code, "checks", e.reason)
            raise
        notes = FF.take_lease(ctx, run_id, "plan")
        try:
            rd = S.Reader(ctx, run_id)
            uni, uinfo = S.read_universe(rd, T)
            ok = uni[uni["pass"].astype(int) == 1]
            funds = list(ok["ticker"].astype(str))
            proxies = list(dict.fromkeys(ok["u_proxy"].astype(str)))
            singles = sorted(set(ok.loc[ok["model_group"] == "single", "underlying_key"].astype(str)))
            extra = {"universe": uinfo, "rerun_reason": rerun, "warnings": warnings, "notes": notes}
            if kind == "am":
                import fyl_score
                calls = PL.am_calls(T, funds, proxies, singles, fyl_score.oldest_unresolved(ctx))
            else:
                calls = PL.pm_calls(T, funds, proxies)
                if _am_snapshot_path(ctx, T) is None:
                    calls = PL.am_calls(T, funds, proxies, singles) + calls
                    extra["am_snapshot_missing"] = True
            PL.write_plan(ctx, run_id, kind, T, calls, extra)
        except BaseException as exc:
            _release_after_error(ctx, run_id, "start failed", exc)
            raise
        FF.set_phase(ctx, run_id, "calls")
        _ops(ctx, run_id, kind, "start", now, C.DONE, "plan", f"{len(calls)} calls")
        return res("go", run_id, C.DONE, calls=PL.printable(calls), notes=notes,
                   warnings=[w["code"] for w in warnings])


def _rerun_id(ctx: C.Ctx, T: str, kind: str, att: list[str], now) -> str:
    dl = C.deadlines(kind, T)
    if now > dl["no_start_after"]:
        raise C.FylStop(C.LATE, f"rerun refused: past the no-start time ({C.ny_hm(dl['no_start_after'])} ET)")
    if not att:
        raise C.FylStop(C.STOP, "rerun refused: no earlier attempt of this run")
    last = att[-1]
    sealed = FF.sealed_entry(ctx, last)
    if sealed and ctx.mode != "rehearsal":                     # review HO-1: a rehearsal may run a sealed run again
        man = C.read_json(ctx.out_runs / f"{last}.run.json", {}) or {}
        if not (man.get("warnings") or man.get("errors")):
            raise C.FylStop(C.STOP, f"rerun refused: {last} sealed without a transient failure")
    n = max(C.parse_run_id(a)[2] for a in att) + 1
    return C.make_run_id(T, kind, n)


def _am_snapshot_path(ctx: C.Ctx, T: str) -> Path | None:
    for a in reversed(attempts(ctx, T, "am")):
        p = ctx.run_dir(a) / "state_snapshot.json"
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------- finish

def finish(ctx: C.Ctx, kind: str, T, transcript) -> dict:
    T = C.ds(T)
    if kind == "weekly":
        return weekly_finish(ctx, T, transcript)
    t0 = C.utc(ctx.now())
    if not C.is_session(T):
        return res("quiet", None, C.QUIET, reason="not a session")
    with FF.RunLock(C.run_lock_path_for(ctx), f"{kind} finish"):
        FF.recover(ctx)
        att = [a for a in attempts(ctx, T, kind) if (ctx.run_dir(a) / "plan.json").exists()]
        if not att:
            return res("stop", None, C.STOP, reason=f"no plan for {T} {kind}: run start first")
        run_id = att[-1]
        if FF.sealed_entry(ctx, run_id):
            if is_pushed(ctx, run_id):
                return res("done", run_id, C.DONE, reason="already sealed", pushed=True,
                           message_path=_msg_rel(ctx, run_id))
            pub = publish(ctx, run_id, locked=True)
            return res("done", run_id, C.DONE, reason="already sealed", pushed=pub.get("pushed", False),
                       message_path=_msg_rel(ctx, run_id))
        if not C.writable(kind, T, t0):
            _ops(ctx, run_id, kind, "finish", t0, C.LATE, "start", "after the nothing-written time")
            return res("late", run_id, C.LATE, reason=f"{kind} not written: finish started {C.ny_hm(t0)} ET")
        dl = C.deadlines(kind, T)
        if kind == "am" and t0 > dl["no_new_phase_after"]:
            _ops(ctx, run_id, kind, "finish", t0, C.LATE, "start", "after 08:25")
            return res("late", run_id, C.LATE, reason=f"am not written: finish started {C.ny_hm(t0)} ET")
        run = Run(ctx, kind, T, run_id, t0)
        try:
            return run.go(transcript)
        except C.FylStop as e:
            e.extra.setdefault("run_id", run_id)
            _ops(ctx, run_id, kind, "finish", t0, e.code, run.phase, e.reason, n_warn=len(run.warnings))
            if e.code != C.RETRY:
                FF.release(ctx, run_id, f"stopped at {run.phase}: {e.reason[:120]}")
            raise
        except BaseException as exc:                                # noqa: BLE001 - recorded, lease freed, re-raised
            try:
                _ops(ctx, run_id, kind, "finish", t0, C.STOP, run.phase, f"{type(exc).__name__}: {str(exc)[:160]}",
                     n_warn=len(run.warnings))
            except Exception:                                      # noqa: BLE001
                pass
            _release_after_error(ctx, run_id, f"crashed at {run.phase}", exc)
            raise


def _msg_rel(ctx: C.Ctx, run_id: str) -> str | None:
    p = ctx.out_runs / f"{run_id}.msg.txt"
    return ctx.rel(p) if p.exists() else None


class Run:
    """One finish of an am or pm run."""

    def __init__(self, ctx: C.Ctx, kind: str, T: str, run_id: str, t0):
        self.ctx, self.kind, self.T, self.run_id, self.t0 = ctx, kind, T, run_id, t0
        self.dl = C.deadlines(kind, T)
        self.phase = "start"
        self.timings: dict[str, list] = {}
        self.warnings: list[dict] = []
        self.errors: list[dict] = []
        self.degrade: list[dict] = []
        self.inputs: dict = {}

    # phases ------------------------------------------------------------------------------------------
    def enter(self, phase: str, protected: bool = False) -> None:
        now = C.utc(self.ctx.now())
        if self.phase in self.timings:
            self.timings[self.phase].append(C.iso(now))
        if not protected and self.kind == "am" and now > self.dl["no_new_phase_after"]:
            raise C.FylStop(C.LATE, f"am not written: phase {phase} would start {C.ny_hm(now)} ET, after 08:25")
        if not C.writable(self.kind, self.T, now):
            raise C.FylStop(C.LATE, f"{self.kind} not written: {phase} at {C.ny_hm(now)} ET is past the "
                                    "nothing-written time")
        self.phase = phase
        self.timings[phase] = [C.iso(now)]
        FF.set_phase(self.ctx, self.run_id, phase)

    def warn(self, code: str, detail: str = "") -> None:
        self.warnings.append({"code": code, "detail": str(detail)[:300]})

    # the run -----------------------------------------------------------------------------------------
    def go(self, transcript) -> dict:
        ctx = self.ctx
        params, w = checks(ctx, self.kind)
        self.warnings += w
        self.params, self.model = params, ctx.get_model()
        FF.take_lease(ctx, self.run_id, "save")
        self.enter("save")
        st = C.read_json(FF.state_path(ctx, self.run_id), {}) or {}
        n_fin = int(st.get("rh_finishes", 0))
        st["rh_finishes"] = n_fin + 1
        C.atomic_write_json(FF.state_path(ctx, self.run_id), st)
        rep = RH.finish(ctx, self.run_id, transcript, retry_allowed=(n_fin == 0))
        if rep["exit"] == C.RETRY:
            _ops(ctx, self.run_id, self.kind, "finish", self.t0, C.RETRY, "save",
                 f"retry {len(rep['retry'])} calls")
            return res("retry", self.run_id, C.RETRY, retry=rep["retry"],
                       reason="some Robinhood calls failed: make the retry calls once")
        for m in rep["missing"]:
            self.warn("rh_missing", m)
        lost = {x["k"] for x in rep.get("optional_lost", [])}
        for x in rep["warnings"]:
            if x.split(":", 1)[0] not in lost or "optional call lost" not in x:
                self.warn("rh", x)
        for x in rep.get("optional_lost", []):                   # never silent (A1, P1)
            self.warn("rh_optional_lost", f"{x['k']} {x['tool']}: {x['reason']}")
        self.saves = RH.saved_files(ctx, self.run_id)
        self.save_report = rep
        self.inputs["robinhood"] = [{"k": k, "tool": v["tool"], "tool_use_id": v["tool_use_id"],
                                     "fetched_utc": v["fetched_utc"], "file": v.get("file"), "sha256": v["sha256"],
                                     "symbols_requested": v["symbols_requested"],
                                     "symbols_returned": v["symbols_returned"]} for k, v in rep["saved"].items()]
        self.inputs["robinhood_missing"] = rep["missing"]
        self.rd = S.Reader(ctx, self.run_id)
        for pp in ctx.params_paths:                                # the frozen parameter files (9.5 inputs)
            self.rd.note("params", pp)
        if self.kind == "am":
            self._yahoo_am()
            self.enter("state")
            self.uni, self.uinfo = S.read_universe(self.rd, self.T)
            self._universe_age()
            self.snap = self._am_state()
            self.pm = None
        else:
            self.enter("state")
            self.uni, self.uinfo = S.read_universe(self.rd, self.T)
            self._universe_age()
            self.snap = self._pm_snapshot()
            self.pm = self._pm_state()
        self.enter("forecast")
        if self.kind == "pm" and C.utc(ctx.now()) > self.dl["no_start_after"]:
            raise C.FylStop(C.LATE, f"pm not written: compute would start {C.ny_hm(ctx.now())} ET, after the "
                                    "no-start time")
        fc, funds = self.compute()
        self.enter("write")
        out = self.rows(fc, funds)
        floor = self.floor(out["wide"])
        if not floor["ok"]:
            raise C.FylStop(C.STOP, f"only {floor['have']} of {floor['n']} pair leaders have forecasts (floor "
                                    f"{R['seal_floor']:.0%}); not sealed; a rerun may follow before the deadline")
        staged = self.stage(out)
        self.enter("seal", protected=True)
        FF.mark_ready(ctx, self.run_id)
        line = FF.seal(ctx, self.run_id, enforce_deadline=True)
        self.timings["seal"].append(C.iso(ctx.now()))
        self.phase = "publish"
        pub = publish(ctx, self.run_id, locked=True) if ctx.git else {"pushed": False, "committed": False,
                                                                       "note": "no git in this mode"}
        degrade = ",".join(d["step"] for d in self.degrade)
        _ops(ctx, self.run_id, self.kind, "finish", self.t0, C.DONE, "publish",
             _join_notes(pub.get("note", ""), _lost_note(self.save_report)),
             sealed=line["sealed_utc"], committed=pub.get("committed_utc"), pushed=pub.get("pushed_utc"),
             degrade=degrade, n_warn=len(self.warnings))
        if not ctx.git:
            FF.flush_ops(ctx)
        FF.release(ctx, self.run_id, "sealed")
        score = None
        if self.kind == "am":
            t_score = C.utc(ctx.now())
            score = self._score_phase()
        if score and score.get("refused"):          # the O1 gate (A1, P7): the run is sealed; scoring stops and tells
            _ops(ctx, self.run_id, self.kind, "finish", t_score, C.STOP, "score", score["refused"],
                 sealed=line["sealed_utc"], committed=pub.get("committed_utc"), pushed=pub.get("pushed_utc"))
            if not ctx.git:                          # review HO-5: the refusal has its own ops row (exit 20)
                FF.flush_ops(ctx)
            return res("stop", self.run_id, C.STOP, reason=score["refused"],
                       message_path=ctx.rel(ctx.out_runs / f"{self.run_id}.msg.txt"), pushed=bool(pub.get("pushed")),
                       sealed_utc=line["sealed_utc"], wide_sha8=staged["wide_sha8"], score=score,
                       warnings=[w["code"] for w in self.warnings])
        missing = (score or {}).get("basis_missing")   # review HO-6: named to the operator (tickers and reasons)
        return res("done", self.run_id, C.DONE, message_path=ctx.rel(ctx.out_runs / f"{self.run_id}.msg.txt"),
                   pushed=bool(pub.get("pushed")), sealed_utc=line["sealed_utc"], wide_sha8=staged["wide_sha8"],
                   score=score, warnings=[w["code"] for w in self.warnings],
                   **({"basis_missing": missing} if missing else {}))

    def _universe_age(self) -> None:
        """L4 (A1 P10): a manifest warning and a note on message line 6 when the snapshot is more than
        run.universe_old_days (6) days older than T."""
        age = universe_age_days(self.uinfo["monday"], self.T)
        self.uinfo["age_days"] = age
        if universe_old(age):
            self.warn("universe_old", f"newest universe snapshot {self.uinfo['monday']} is {age} days older than "
                                      f"{self.T} (limit {R['universe_old_days']}): the weekly build did not run")

    # Yahoo (am) --------------------------------------------------------------------------------------
    def _yahoo_am(self) -> None:
        ctx = self.ctx
        self.enter("yahoo")
        self.yrep = {"applied": False}
        if not ctx.yahoo:
            self.warn("yahoo_off", "Yahoo disabled in this mode")
            return
        if Y.in_no_go(ctx.now()):
            self.warn("yahoo_stale", "inside a production window: no Yahoo request")
            return
        uni, _ = S.read_universe(self.rd, self.T)
        ok = uni[uni["pass"].astype(int) == 1]
        syms = list(dict.fromkeys(list(ok["ticker"].astype(str)) + list(ok["u_proxy"].astype(str))))
        try:
            self.yrep = Y.refresh_am(ctx, self.T, syms, run_id=self.run_id)
        except Exception as exc:                                   # noqa: BLE001 - stored history plus Robinhood
            self.warn("yahoo_stale", f"refresh failed: {type(exc).__name__}")
            self.yrep = {"failed": True}
            return
        for purpose, fl in (self.yrep.pop("read_files", None) or {}).items():
            self.rd.add(purpose, fl)
        if self.yrep.get("stopped") or self.yrep.get("stale"):
            self.warn("yahoo_stale", f"stopped: {self.yrep.get('stopped')}; stale {len(self.yrep.get('stale', []))}")
        if self.yrep.get("revision"):
            self.warn("yahoo_revision", ",".join(r.get("symbol", "") if isinstance(r, dict) else str(r)
                                                 for r in self.yrep["revision"])[:200])
        self.inputs["yahoo"] = {k: self.yrep.get(k) for k in ("appended", "rebased", "quarantined", "failed",
                                                              "stale", "new", "ticker_reuse", "stopped")}

    # state -------------------------------------------------------------------------------------------
    def _am_state(self) -> dict:
        ctx = self.ctx
        no_rh = not S.hist_keys(self.saves)          # H ("all") and S ("split"); one basis alone: see am_state
        if no_rh:
            self.warn("no_rh", "no Robinhood historicals: Yahoo-only state")
        snap = S.am_state(ctx, self.rd, self.T, self.uni, self.saves, self.params, self.model, no_rh=no_rh,
                          n_paths=R["n_paths"], yahoo_rep=getattr(self, "yrep", None))
        C.atomic_write_json(ctx.run_dir(self.run_id) / "state_snapshot.json", snap)
        for w in snap.get("warnings", []):
            self.warnings.append(w)
        return snap

    def _pm_snapshot(self) -> dict:
        ctx = self.ctx
        p = _am_snapshot_path(ctx, self.T)
        if p is not None:
            snap = next(iter(self.rd.docs("am_state", [p]).values()))
            self.inputs["am_snapshot"] = {"file": ctx.rel(p), "sha256": C.sha256_file(p)}
            return snap
        self.warn("am_snapshot_missing", "state built by the pm from stored data")
        return self._am_state()

    def _pm_state(self) -> dict:
        ctx = self.ctx
        yprices = None
        if not any(k.startswith("Q") for k in self.saves):
            self.warn("no_live_quotes", "no Robinhood quotes")
            if ctx.yahoo and not Y.in_no_go(ctx.now()):
                try:
                    syms = list(self.snap["funds"]) + [u["proxy"] for u in self.snap["underlyings"].values()]
                    Y.intraday(ctx, list(dict.fromkeys(syms)), self.T, self.run_id)
                    yprices = {"path": ctx.live / "yahoo" / self.T / self.run_id / "intraday.json"}
                except Exception as exc:                           # noqa: BLE001 - previous closes then
                    self.warn("yahoo_intraday_failed", type(exc).__name__)
        pm = S.pm_state(ctx, self.rd, self.T, self.snap, self.saves, yprices)
        for w in pm.get("warnings", []):
            self.warnings.append(w)
        return pm

    # forecasts ---------------------------------------------------------------------------------------
    def fund_frame(self) -> pd.DataFrame:
        """The run's funds: passing universe rows minus funds skipped by the state (halted, no quote)."""
        uni = self.uni[self.uni["pass"].astype(int) == 1].copy()
        skipped = dict(self.snap.get("skipped", {}))
        if self.pm is not None:
            skipped.update(self.pm.get("skipped", {}))
        self.skipped = skipped
        uni = uni[~uni["ticker"].astype(str).isin(skipped)]
        uni = uni[uni["ticker"].astype(str).isin(self.snap["funds"])]
        return uni.reset_index(drop=True)

    def compute(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        ctx, model, params = self.ctx, self.model, self.params
        funds = self.fund_frame()
        cal = C.calendar_frame(self.T, 31)
        exits = model.exit_grid()
        S_set = set(params.scored_set())
        head = R["headline"]
        part = exits[exits["exit_id"].isin(S_set | {head, head + "_thru"})].reset_index(drop=True)
        Urows = {}
        for key, u in self.snap["underlyings"].items():
            row = u_row(u["U"])
            if self.pm is not None:
                pu = self.pm["u"].get(key, {})
                row["partial"] = float(pu.get("partial", 0.0) or 0.0)
                fl = _split_flags(row.get("flags")) + list(pu.get("flags", []))
                row["flags"] = ";".join(dict.fromkeys(fl))
            Urows[key] = row
        order = list(dict.fromkeys(funds["underlying_key"].astype(str)))
        n_full, n_deg = int(ctx.extra.get("n_paths", R["n_paths"])), int(ctx.extra.get("n_degrade", R["n_degrade"]))
        workers = int(ctx.workers or R["workers"])
        probe = max(1, math.ceil(R["degrade_probe_share"] * len(order)))
        N, partial, decided = n_full, False, False
        t_start = C.utc(ctx.now())
        frames: dict[str, pd.DataFrame] = {}
        done = 0
        stopped_at = None
        i = 0
        while i < len(order):
            now = C.utc(ctx.now())
            if now > self.dl["no_start_after"] or not C.writable(self.kind, self.T, now):
                stopped_at = C.iso(now)
                self.warn("compute_stopped", f"no compute after the no-start time; {len(order) - i} underlyings "
                                             "without forecasts")
                for key in order[i:]:
                    frames[key] = self._blank_rows(funds[funds["underlying_key"] == key], Urows[key],
                                                   part if partial else exits, "deadline")
                break
            chunk = order[i:i + workers]
            ex = part if partial else exits
            for key in chunk:
                Urows[key]["n_paths"] = N
            frames.update(self._forecast_chunk(chunk, funds, Urows, cal, ex, workers))
            i += len(chunk)
            done += len(chunk)
            if done >= probe and len(order) - done > 0:
                now = C.utc(ctx.now())
                per = max((now - t_start).total_seconds(), 0.0) / done
                rest = len(order) - done
                margin = 15.0
                scale = (n_deg / n_full) if N == n_deg else 1.0
                proj = now + pd.Timedelta(seconds=per * rest * (scale if decided else 1.0) + margin)
                if not decided:
                    decided = True
                    if proj > self.dl["degrade_n10k_after"] and N != n_deg:
                        N = n_deg
                        self.degrade.append({"step": "n_10k", "utc": C.iso(now), "projected_seal": C.iso(proj),
                                             "after_underlyings": done})
                        proj = now + pd.Timedelta(seconds=per * rest * (n_deg / n_full) + margin)
                if not partial and proj > self.dl["degrade_partial_after"]:
                    partial = True
                    self.degrade.append({"step": "grid_partial", "utc": C.iso(now), "projected_seal": C.iso(proj),
                                         "after_underlyings": done})
        self.partial = partial
        self.stopped_at = stopped_at
        self.n_used = N
        fc = pd.concat([frames[k] for k in order], ignore_index=True) if order else pd.DataFrame()
        # back to the universe order of funds
        pos = {t: j for j, t in enumerate(funds["ticker"].astype(str))}
        if len(fc):
            ex_pos = {e: j for j, e in enumerate(exits["exit_id"])}
            fc = fc.assign(_f=fc["ticker"].map(pos), _e=fc["exit_id"].map(ex_pos)).sort_values(
                ["_f", "_e"], kind="stable").drop(columns=["_f", "_e"]).reset_index(drop=True)
        self.exits = exits
        return fc, funds

    def _forecast_chunk(self, chunk, funds, Urows, cal, ex, workers) -> dict[str, pd.DataFrame]:
        model, params = self.model, self.params
        out = {}
        runnable = []
        # a fund failing the identity check gets no forecast (13.5; A1 P4); its underlying's other funds do
        jump = {tk for tk, fs in self.snap["funds"].items() if fs.get("suspect_jump")}
        is_jump = funds["ticker"].astype(str).isin(jump)
        held = {}
        for key in chunk:
            u = self.snap["underlyings"][key]
            mine = funds["underlying_key"] == key
            if u.get("error"):
                why = "too_new" if u["error"] == "too_new" else "state_error"
                out[key] = self._blank_rows(funds[mine], Urows[key], ex, why)
                continue
            if (mine & is_jump).any():
                held[key] = self._blank_rows(funds[mine & is_jump], Urows[key], ex, "suspect_jump")
            if (mine & ~is_jump).any():
                runnable.append(key)
            else:
                out[key] = held.pop(key)
        if not runnable:
            return out
        U = pd.DataFrame([Urows[k] for k in runnable], columns=list(model.U_COLUMNS))
        F = self._F(funds[funds["underlying_key"].isin(runnable) & ~is_jump])
        try:
            fc = model.forecast(params, U, F, cal, run_kind=self.kind, entry_session=self.T, exits=ex,
                                workers=workers, mu=0.0)
            model.check_forecast_frame(fc, F, ex)
        except Exception as exc:                                   # noqa: BLE001 - these funds get no forecast
            self.warn("forecast_failed", f"{','.join(runnable)}: {type(exc).__name__}: {str(exc)[:120]}")
            for key in runnable:
                mine = (funds["underlying_key"] == key) & ~is_jump
                out[key] = pd.concat([self._blank_rows(funds[mine], Urows[key], ex, type(exc).__name__)]
                                     + ([held[key]] if key in held else []), ignore_index=True)
            return out
        for key in runnable:
            out[key] = pd.concat([fc[fc["underlying_key"] == key]] + ([held[key]] if key in held else []),
                                 ignore_index=True)
        return out

    def _F(self, funds: pd.DataFrame) -> pd.DataFrame:
        c = pd.to_numeric(funds["cost_c"], errors="coerce")
        er = pd.to_numeric(funds["expense_ratio"], errors="coerce").fillna(0.0095)
        c = c.where(c.notna(), er)
        if R.get("cost_source") == "dev":
            dev = (self.params.doc.get("costs") or {})
            c = pd.Series([float(dev.get(p, {}).get("c_dev", v)) if isinstance(dev.get(p), dict) else v
                           for p, v in zip(funds["pair_id"], c)], index=funds.index)
        return pd.DataFrame({"ticker": funds["ticker"].astype(str).to_numpy(),
                             "underlying_key": funds["underlying_key"].astype(str).to_numpy(),
                             "L": funds["leverage"].astype(int).to_numpy(), "c": c.astype(float).to_numpy(),
                             "cost_side_bps": float(R["cost_side_bps"])})

    def _blank_rows(self, funds: pd.DataFrame, U: dict, ex: pd.DataFrame, why: str) -> pd.DataFrame:
        """Runner-made rows with empty forecasts and no_forecast:<why> (an underlying without a usable state, or a
        suspect_jump fund)."""
        model = self.model
        mg = str(U.get("model_group"))
        rk = _f(U.get("react_k"))
        rows = []
        for f in funds.itertuples(index=False):
            for e in ex.itertuples(index=False):
                if e.earn_cut == "thru" and mg != "single":
                    continue
                he = int(e.max_hold)
                if mg == "single" and e.earn_cut == "pre" and math.isfinite(rk):
                    he = int(max(0, min(he, int(rk) - 1)))
                r = {c: np.nan for c in model.FC_COLUMNS}
                r.update({"ticker": str(f.ticker), "underlying_key": str(f.underlying_key), "L": int(f.leverage),
                          "exit_id": e.exit_id, "tp": e.tp, "stop": e.stop, "max_hold": int(e.max_hold),
                          "earn_cut": e.earn_cut, "headline": int(e.headline), "in_S": int(e.in_S), "hold_eff": he,
                          "n_paths": int(U.get("n_paths") or R["n_paths"]),
                          "model_flags": order_flags((["earn_block"] if he == 0 else []) + [f"no_forecast:{why}"])})
                rows.append(r)
        df = pd.DataFrame(rows, columns=list(model.FC_COLUMNS))
        for c in ("L", "max_hold", "headline", "in_S", "hold_eff", "n_paths"):
            df[c] = df[c].astype(np.int64)
        return df

    # rows --------------------------------------------------------------------------------------------
    def rows(self, fc: pd.DataFrame, funds: pd.DataFrame) -> dict:
        ctx, T, kind, run_id = self.ctx, self.T, self.kind, self.run_id
        p = self.params
        head = R["headline"]
        written = C.iso(ctx.now())
        self.written_utc = written
        snap, pm = self.snap, self.pm
        aum_stale = set()
        js = ctx.universe_dir / f"{self.uinfo['monday']}.json"
        if js.exists():
            from fyl_universe import aum_stale_tickers
            self.rd.note("universe", js)
            aum_stale = aum_stale_tickers(js)
        hrows = fc[fc["exit_id"] == head].set_index("ticker") if len(fc) else pd.DataFrame()
        wide = []
        for f in funds.to_dict("records"):
            tk = str(f["ticker"])
            key = str(f["underlying_key"])
            h = hrows.loc[tk] if tk in hrows.index else None
            fs = snap["funds"][tk]
            us = snap["underlyings"][key]
            U = us["U"]
            pf = pm["funds"].get(tk, {}) if pm is not None else {}
            pu = pm["u"].get(key, {}) if pm is not None else {}
            L = int(f["leverage"])
            flags = []
            flags += _split_flags(h["model_flags"]) if h is not None else ["no_forecast:missing"]
            flags += [x for x in _split_flags(U.get("flags")) if x in FLAG_ORDER]
            flags += list(fs.get("flags", []))
            jumped = bool(fs.get("suspect_jump"))
            if jumped:
                flags.append("suspect_jump")
            e = us.get("earn") or {}
            flags += list(e.get("flags", []))
            flags += list(pf.get("flags", []))
            if int(f.get("low_price") or 0):
                flags.append("low_price")
            if int(f.get("near_floor") or 0):
                flags.append("near_floor")
            if int(f.get("etn") or 0):
                flags.append("etn")
            if tk in aum_stale:
                flags.append("aum_stale")
            if kind == "am":
                px, px_src, px_time = fs.get("last_close"), "close", (C.iso(C.close_utc(fs["last_close_date"]))
                                                                       if fs.get("last_close_date") else None)
                u_px = us.get("u_close")
            else:
                px, px_src, px_time = pf.get("px_ref"), pf.get("px_ref_src"), pf.get("px_ref_time")
                u_px = pu.get("px")
            g = (lambda c: _f(h[c]) if h is not None else float("nan"))
            hold = int(h["hold_eff"]) if h is not None else 0
            mg = str(f["model_group"])
            single = mg == "single"
            ruin = -1.0 / L
            rec = {"run_id": run_id, "entry_session": T, "ticker": tk, "group": f["group"],
                   "subgroup": "" if pd.isna(f.get("subgroup")) else f.get("subgroup"), "pair_id": f["pair_id"],
                   "leverage": L, "pair_rank": int(f["pair_rank"]), "ai_tag": f.get("ai_tag") or "",
                   "netoptics": int(f.get("netoptics") or 0), "scored": int(int(f["pair_rank"]) == 1 and not jumped),
                   "px_ref": _r(px, 4), "u_ret_today": _r(pu.get("u_ret_today"), 5) if pm is not None else np.nan,
                   "u_trend200": _r(us.get("u_trend200"), 5), "u_dd252": _r(us.get("u_dd252"), 5),
                   "sigma_m": _r(g("sigma_m"), 5), "sigma_c": _r(g("sigma_c"), 5), "exit_id": head,
                   "hold_eff": hold}
            for c in ("p_tp", "p_stop", "p_time"):
                rec[f"{c}_m"], rec[f"{c}_c"] = _r(g(f"{c}_m"), 4), _r(g(f"{c}_c"), 4)
            rec.update({"e_hold_m": _r(g("e_hold_m"), 2), "e_hold_c": _r(g("e_hold_c"), 2),
                        "e_xlr_m": _r(g("e_xlr_m"), 5), "e_xlr_c": _r(g("e_xlr_c"), 5),
                        "e_xlr_gap": _r(g("e_xlr_m") - g("e_xlr_c"), 5), "p_slip10_m": _r(g("p_slip10_m"), 4),
                        "p_slip10_c": _r(g("p_slip10_c"), 4), "be_mu_m": _r(g("be_mu_m"), 5),
                        "be_mu_c": _r(g("be_mu_c"), 5), "drag_hold": _r(g("drag_hold"), 5),
                        "hurdle_u_hold": _r(g("hurdle_u_hold"), 5), "capacity_usd": _r(f.get("capacity_usd"), 0),
                        "spread_bps": _r(pf.get("spread_bps"), 1) if pm is not None else np.nan,
                        "cost_side_bps": float(R["cost_side_bps"]),
                        "earn_next": (e.get("next") or "") if single else "",
                        "earn_in_hold": int(single and h is not None and hold < int(h["max_hold"])),
                        "model_version": p.model_version, "param_hash": p.param_hash, "cmp_version": p.cmp_version,
                        "flags": order_flags(flags)})
            rec.update({"run_kind": kind, "written_utc": written, "state_asof": snap.get("asof"),
                        "issuer": f.get("issuer") or "", "underlying_key": key, "model_group": mg,
                        "ai_leg": "" if pd.isna(f.get("ai_leg")) else (f.get("ai_leg") or ""),
                        "etn": int(f.get("etn") or 0), "u_proxy": f.get("u_proxy") or "", "u_px_ref": _r(u_px, 4),
                        "px_ref_src": px_src or "", "px_ref_time": px_time or "", "rf": _r(U.get("rf"), 5),
                        "cost_c": _r(f.get("cost_c"), 5),
                        "cost_basis": "" if pd.isna(f.get("cost_basis")) else (f.get("cost_basis") or "prior"),
                        "params_src": us.get("params_src") or "", "tp": 0.20, "stop": 0.15, "max_hold": 30,
                        "earn_cut": "pre", "tp_px_ind": _r(px * 1.20, 4) if px else np.nan,
                        "stop_px_ind": _r(px * 0.85, 4) if px else np.nan, "tp_u_move": _r(g("tp_u_move"), 5),
                        "stop_u_move": _r(g("stop_u_move"), 5), "tau_tp_m": _r(g("tau_tp_m"), 2),
                        "tau_stop_m": _r(g("tau_stop_m"), 2)})
            for q in ("r_q05_m", "r_q25_m", "r_q50_m", "r_q75_m", "r_q95_m", "r_q05_c", "r_q50_c", "r_q95_c"):
                rec[q] = _r(g(q), 5)
            for q in ("p_ruin_m", "p_ruin_c", "p_tp_gap_m", "p_tp_gap_c", "p_ambig_m", "p_ambig_c"):
                rec[q] = _r(g(q), 4)
            rec.update({"e_overshoot_m": _r(g("e_overshoot_m"), 5), "drag_vol_hold": _r(g("drag_vol_hold"), 5),
                        "drag_carry_hold": _r(g("drag_carry_hold"), 5), "adv60_usd": _r(f.get("adv60_usd"), 0),
                        "aum_usd": _r(f.get("aum_usd"), 0), "aum_src": f.get("aum_src") or "",
                        "aum_asof": "" if pd.isna(f.get("aum_asof")) else str(f.get("aum_asof") or ""),
                        "ruin_u_day": _r(ruin, 5),
                        "earn_status": (U.get("earn_status") or "") if single else "not_single",
                        "earn_timing": (e.get("timing") or "") if single else "",
                        "earn_react": (e.get("react_date") or "") if single else "",
                        "earn_src": (e.get("src") or "") if single else "",
                        "n_paths": int(h["n_paths"]) if h is not None else int(self.n_used),
                        "note": pf.get("note", "") if pm is not None else ""})
            wide.append(rec)
        wide = pd.DataFrame(wide, columns=[c for c in WIDE_COLUMNS if c not in HOOK.RULE_COLUMNS[:6]
                                           and c not in ("rule_id", "rule_hash")])
        hk = HOOK.apply(wide, {"run_id": run_id, "kind": kind, "T": T}, ctx.finalists, ctx.out / "promotion.json")
        for c in HOOK.RULE_COLUMNS:
            wide[c] = wide["ticker"].map(hk[c]).fillna("").to_numpy()
        wide = wide[WIDE_COLUMNS]
        # grid (pm) and the full grid (both)
        grid = fc.copy()
        lead = set(wide.loc[wide["scored"] == 1, "ticker"])          # pair leaders without suspect_jump (A1 P4)
        pairs = dict(zip(wide["ticker"], wide["pair_id"]))
        grid["run_id"] = run_id
        grid["pair_id"] = grid["ticker"].map(pairs)
        grid["in_S"] = [int(t in lead and e in set(p.scored_set())) for t, e in zip(grid["ticker"], grid["exit_id"])]
        rowflags = dict(zip(wide["ticker"], wide["flags"]))
        nonmodel = {t: [x for x in _split_flags(fl) if x.split(":")[0] not in
                        ("earn_block", "earn_unknown", "params_peers", "short_history", "n_10k", "no_forecast")]
                    for t, fl in rowflags.items()}
        grid["flags"] = [order_flags(_split_flags(mf) + nonmodel.get(t, []))
                         for t, mf in zip(grid["ticker"], grid["model_flags"])]
        grid["model_version"], grid["param_hash"], grid["cmp_version"] = p.model_version, p.param_hash, p.cmp_version
        logrows = self.log_rows(grid, wide)
        market = self.market_row(wide)
        sell = self.selloff_rows() if kind == "am" else pd.DataFrame(columns=FF.SELLOFF_COLUMNS)
        return {"wide": wide, "grid": grid, "log": logrows, "market": market, "selloff": sell}

    def log_rows(self, grid: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
        sc = self.ctx.get_scoring()
        p = self.params
        Sx = list(p.scored_set())
        g = grid[(grid["in_S"] == 1)].copy()
        g = g[g["exit_id"].isin(Sx)]
        w = wide.set_index("ticker")
        prev = self._superseded()
        rows = []
        for r in g.to_dict("records"):
            tk = r["ticker"]
            wr = w.loc[tk]
            has_tp, has_st = math.isfinite(_f(r["tp"])), math.isfinite(_f(r["stop"]))
            Pm = np.array([[_f(r["p_tp_m"]), _f(r["p_stop_m"]), _f(r["p_time_m"])]])
            Pc = np.array([[_f(r["p_tp_c"]), _f(r["p_stop_c"]), _f(r["p_time_c"])]])
            act = np.array([[has_tp, has_st, True]])
            ok = int(r["hold_eff"]) > 0 and np.isfinite(Pm).all() and np.isfinite(Pc).all()
            if ok:
                fm, fcm = sc.floor_renorm(Pm, act), sc.floor_renorm(Pc, act)
                inf = int(bool(sc.informative(fm, fcm)[0]))
                pm_, pc_ = [round(float(x), 6) for x in fm[0]], [round(float(x), 6) for x in fcm[0]]
            else:
                inf, pm_, pc_ = 0, [np.nan] * 3, [np.nan] * 3
            fid = f"{self.run_id}:{tk}:{r['exit_id']}"
            sup = prev.get((tk, r["exit_id"]), "")
            rows.append({"forecast_id": fid, "run_id": self.run_id, "kind": self.kind, "entry_session": self.T,
                         "sealed_utc": "", "ticker": tk, "pair_id": r["pair_id"], "pair_rank": int(wr["pair_rank"]),
                         "group": wr["group"], "underlying_key": wr["underlying_key"], "leverage": int(wr["leverage"]),
                         "exit_id": r["exit_id"], "tp": _r(r["tp"], 4), "stop": _r(r["stop"], 4),
                         "max_hold": int(r["max_hold"]), "hold_eff": int(r["hold_eff"]), "earn_cut": r["earn_cut"],
                         "earn_react": wr["earn_react"], "px_ref": wr["px_ref"], "px_ref_src": wr["px_ref_src"],
                         "p_tp_m": pm_[0], "p_stop_m": pm_[1], "p_time_m": pm_[2], "p_tp_c": pc_[0],
                         "p_stop_c": pc_[1], "p_time_c": pc_[2], "e_xlr_m": _r(r["e_xlr_m"], 6),
                         "e_xlr_c": _r(r["e_xlr_c"], 6), "r_q05_m": _r(r["r_q05_m"], 6),
                         "r_q50_m": _r(r["r_q50_m"], 6), "r_q95_m": _r(r["r_q95_m"], 6), "informative": inf,
                         "model_version": p.model_version, "param_hash": p.param_hash, "cmp_version": p.cmp_version,
                         "run_file_sha8": "", "supersedes": sup, "flags": r["flags"]})
        df = pd.DataFrame(rows, columns=FF.FORECAST_COLUMNS)
        if len(df) > R["max_log_rows"]:
            raise C.FylStop(C.STOP, f"{len(df)} forecast-log rows (at most {R['max_log_rows']} a run)")
        if df["forecast_id"].duplicated().any():
            raise C.FylStop(C.STOP, "duplicate forecast ids")
        return df

    def _superseded(self) -> dict:
        """(ticker, exit_id) -> forecast_id of the latest earlier sealed attempt of this run."""
        ctx = self.ctx
        earlier = [a for a in attempts(ctx, self.T, self.kind) if a != self.run_id and FF.sealed_entry(ctx, a)]
        if not earlier:
            return {}
        log = FF.read_csv_text(ctx.out / FF.FORECAST_LOG)
        if log.empty:
            return {}
        prev = log[log["run_id"] == earlier[-1]]
        return {(r["ticker"], r["exit_id"]): r["forecast_id"] for r in prev.to_dict("records")}

    def market_row(self, wide: pd.DataFrame) -> pd.DataFrame:
        mk = dict(self.pm["market"] if self.pm is not None else self.snap["market"])
        last_sell = mk.get("last_selloff_day")
        mk["new_episode_possible"] = (last_sell is None or
                                      len(C.sessions_between(last_sell, self.T)) - 1 > C.cfg()["vix"]["gap"])
        self.market = mk
        row = {"run_id": self.run_id, "kind": self.kind, "entry_session": self.T, "written_utc": self.written_utc,
               "vix": _r(mk.get("vix"), 2), "vix_time": mk.get("vix_time") or "", "vix_src": mk.get("vix_src") or "",
               "vix_band": mk.get("vix_band") or "", "vix_ratio50": _r(mk.get("vix_ratio50"), 4),
               "selloff_state": mk.get("selloff_state") or "none", "vix3m": _r(mk.get("vix3m"), 2),
               "vix_vix3m": _r(mk.get("vix_vix3m"), 4), "vix3m_asof": mk.get("vix3m_asof") or "",
               "vxn": _r(mk.get("vxn"), 2), "vxn_asof": mk.get("vxn_asof") or "", "rf": _r(self.snap.get("rf"), 5),
               "rf_date": self.snap.get("rf_date") or "", "half_day": int(C.is_half_day(self.T)),
               "n_funds": int(len(wide)), "n_pairs": int(wide["pair_id"].nunique())}
        return pd.DataFrame([row], columns=FF.MARKET_COLUMNS)

    def selloff_rows(self) -> pd.DataFrame:
        have = FF.read_csv_text(self.ctx.out / FF.SELLOFF_LOG)
        cur = {}
        if not have.empty:
            for r in have.to_dict("records"):
                cur[r["session"]] = r                                    # the latest row of a session counts
        out = []
        for r in self.snap.get("selloff_rows", []):
            old = cur.get(r["session"])
            row = {"session": r["session"], "vix_close": r["vix_close"], "vix_ratio50": r["vix_ratio50"],
                   "selloff_day": int(r["selloff_day"]), "vix_src": r["vix_src"], "recorded_by": self.run_id,
                   "recorded_utc": self.written_utc, "supersedes": ""}
            if old is None:
                out.append(row)
            elif abs(_f(old["vix_close"]) - float(r["vix_close"])) > 1e-4 or \
                    int(_f(old["selloff_day"])) != int(r["selloff_day"]):
                row["supersedes"] = f"{old['session']}:{old['recorded_by']}"
                out.append(row)
        return pd.DataFrame(out, columns=FF.SELLOFF_COLUMNS)

    def floor(self, wide: pd.DataFrame) -> dict:
        lead = wide[wide["pair_rank"] == 1]
        have = int(sum(1 for f in lead["flags"] if "no_forecast" not in str(f)))
        n = int(len(lead))
        return {"n": n, "have": have, "ok": n > 0 and have >= R["seal_floor"] * n}

    # staging -----------------------------------------------------------------------------------------
    def stage(self, out: dict) -> dict:
        ctx, run_id = self.ctx, self.run_id
        wide = out["wide"]
        wide_b = FF.csv_bytes(wide, WIDE_COLUMNS)
        wide_sha = C.sha256_bytes(wide_b)
        files = {f"{run_id}.csv": wide_b}
        grid_info = {}
        grid = out["grid"]
        gfull = io.BytesIO()
        with gzip.GzipFile(fileobj=gfull, mode="wb", mtime=0) as gz:
            gz.write(grid.to_csv(index=False, lineterminator="\n").encode())
        C.atomic_write_bytes(ctx.run_dir(run_id) / "grid_full.csv.gz", gfull.getvalue())
        grid_info["grid_full_sha256"] = C.sha256_bytes(gfull.getvalue())
        if self.kind == "pm":
            g = grid.copy()
            for c in GRID_COLUMNS:
                if c in PROB_COLS:
                    g[c] = [_r(x, 4) for x in g[c]]
                elif c in RET5_COLS:
                    g[c] = [_r(x, 5) for x in g[c]]
                elif c in NUM2_COLS:
                    g[c] = [_r(x, 2) for x in g[c]]
            gb = _gz(FF.csv_bytes(g[GRID_COLUMNS], GRID_COLUMNS))
            partial = bool(self.partial)
            if len(gb) > R["grid_max_bytes"]:
                keep = g[(g["in_S"] == 1) | (g["exit_id"] == R["headline"])]
                gb = _gz(FF.csv_bytes(keep[GRID_COLUMNS], GRID_COLUMNS))
                partial = True
            files[f"{run_id}.grid.csv.gz"] = gb
            grid_info["grid_partial"] = partial
        sealed_plan = C.utc(ctx.now())
        log = out["log"].copy()
        log["sealed_utc"] = C.iso(sealed_plan)
        log["run_file_sha8"] = wide_sha[:8]
        uni_in, uni_out = self._universe_moves()
        msg = MSG.build(self.kind, self.T, run_id, wide, self.market,
                        {"model_version": self.params.model_version, "cmp_version": self.params.cmp_version,
                         "wide_sha8": wide_sha[:8], "sealed_hm": C.ny_hm(sealed_plan),
                         "warnings": list(dict.fromkeys(w["code"] for w in self.warnings)),
                         "universe_in": uni_in, "universe_out": uni_out, "runs_dir": ctx.rel(ctx.out_runs),
                         "universe_old_days": (self.uinfo.get("age_days")
                                               if universe_old(self.uinfo.get("age_days") or 0) else None)})
        probs = MSG.check(msg)
        if probs:
            self.warn("message", "; ".join(probs))
        files[f"{run_id}.msg.txt"] = msg.encode()
        man = self.manifest(out, files, log, grid_info, sealed_plan)
        files[f"{run_id}.run.json"] = C.pretty_json(man).encode()
        appends = {FF.FORECAST_LOG: log, FF.MARKET_LOG: out["market"]}
        if len(out["selloff"]):
            appends[FF.SELLOFF_LOG] = out["selloff"]
        FF.stage(ctx, run_id, files, appends, {"kind": self.kind, "T": self.T, "sealed_plan_utc": C.iso(sealed_plan)})
        return {"wide_sha8": wide_sha[:8], "files": list(files)}

    def _universe_moves(self) -> tuple[int, int]:
        js = self.ctx.universe_dir / f"{self.uinfo['monday']}.json"
        doc = C.read_json(js, {}) or {}
        return len(doc.get("entries", [])), len(doc.get("exits", []))

    def manifest(self, out: dict, files: dict, log: pd.DataFrame, grid_info: dict, sealed_plan) -> dict:
        ctx, p = self.ctx, self.params
        wide = out["wide"]
        rerun_of = None
        n = C.parse_run_id(self.run_id)[2]
        if n:
            rerun_of = [a for a in attempts(ctx, self.T, self.kind) if a != self.run_id][-1]
        plan = C.read_json(ctx.run_dir(self.run_id) / "plan.json", {}) or {}
        calls_t = None
        rs = [x for x in self.inputs.get("robinhood", [])]
        if rs:
            calls_t = [min(x["fetched_utc"] for x in rs), max(x["fetched_utc"] for x in rs)]
        uni_all = self.uni[self.uni["pass"].astype(int) == 1]
        by_group = {}
        for g in ("broad", "sector", "single", "inverse"):
            planned = int((uni_all["group"] == g).sum())
            fc_n = int((wide["group"] == g).sum())
            by_group[g] = {"planned": planned, "forecast": fc_n, "skipped": planned - fc_n}
        labels = {"late": bool(self.kind == "pm" and C.utc(sealed_plan) > self.dl["land"]),
                  "after_decision": bool(self.kind == "pm" and C.utc(sealed_plan) > self.dl["decision"]),
                  "fallback_am": False}
        try:
            import importlib.metadata as md
            vers = {k: md.version(k) for k in ("pandas", "numpy", "pyarrow") if _has(k)}
        except Exception:                                          # noqa: BLE001
            vers = {}
        return C.clean({
            "spec": C.cfg()["spec"], "runner_version": C.cfg()["runner_version"],
            "identity": {"run_id": self.run_id, "kind": self.kind, "entry_session": self.T,
                         "half_day": bool(C.is_half_day(self.T)), "close_utc": C.iso(C.close_utc(self.T)),
                         "deadlines": {k: C.iso(v) for k, v in self.dl.items()}, "rerun_of": rerun_of,
                         "rerun_reason": plan.get("rerun_reason")},
            "timings": {"created_utc": plan.get("created_utc"), "phases": self.timings, "calls": calls_t,
                        "degrade": self.degrade, "staged_utc": C.iso(sealed_plan), "compute_stopped": self.stopped_at},
            "code": {"git_commit": GIT.head(ctx.repo) if ctx.mode == "live" else None,
                     "dirty": False if ctx.mode == "live" else None, "modules": imported_modules(),
                     "python": platform.python_version(), "packages": vers},
            "model": {"model_version": p.model_version, "params_sha256": p.sha256, "cmp_version": p.cmp_version,
                      "n_paths": int(self.n_used), "n_paths_full": int(ctx.extra.get("n_paths", R["n_paths"])),
                      "workers": int(ctx.workers or R["workers"]),
                      "seed_rule": "default_rng([20261218, yyyymmdd(e), crc32(underlying_key), engine_id, kind_id])",
                      "synthetic": bool(p.synthetic), "mu": 0.0, "cost_source": R["cost_source"]},
            "inputs": {"universe": self.uinfo, **self.inputs, "files": self.rd.inputs_files()},
            "universe": {"snapshot": self.uinfo.get("snapshot"), "sha256": self.uinfo.get("sha256"),
                         "by_group": by_group, "skipped": dict(self.skipped)},
            "state": {k: v["U"] for k, v in self.snap["underlyings"].items()},
            "market": {k: v for k, v in self.market.items()},
            "outputs": {"files": {n: {"bytes": len(b), "sha256": C.sha256_bytes(b),
                                      **({"rows": int(len(wide))} if n.endswith(".csv") else {})}
                                  for n, b in files.items()},
                        "forecast_log": {"rows": int(len(log)),
                                         "first": log["forecast_id"].iloc[0] if len(log) else None,
                                         "last": log["forecast_id"].iloc[-1] if len(log) else None,
                                         "block_sha256": C.sha256_bytes(FF.csv_bytes(log, FF.FORECAST_COLUMNS,
                                                                                     header=False))},
                        **grid_info},
            "warnings": self.warnings, "errors": self.errors,
            "hygiene": {"read_log_lines": self.rd.line_range(), "guard": guard_self_check(),
                        "finalists_absent": not Path(ctx.finalists).exists()},
            "labels": labels})

    # the am's resolve and score phase ----------------------------------------------------------------
    def _score_phase(self) -> dict | None:
        ctx = self.ctx
        now = C.utc(ctx.now())
        if now > self.dl["no_new_phase_after"]:
            return {"skipped": "after 08:25"}
        try:
            import fyl_score
            out = fyl_score.run(ctx, through=C.session_before(self.T), run_id=self.run_id)
        except C.FylStop as e:
            if e.extra.get("gate") == "o1":
                return {"refused": e.reason}
            return {"stopped": e.reason}
        except Exception as exc:                                   # noqa: BLE001 - scores wait for the next am
            return {"failed": f"{type(exc).__name__}: {str(exc)[:160]}"}
        if ctx.git and out.get("changed"):
            out["publish"] = publish_scores(ctx, out.get("through"), locked=True)
        return {k: v for k, v in out.items() if k in ("changed", "through", "n_resolved", "n_scores", "publish",
                                                      "basis_missing")}


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except Exception:                                              # noqa: BLE001
        return False


def _gz(b: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(b)
    return buf.getvalue()


# --------------------------------------------------------------------------- publish

def run_paths(ctx: C.Ctx, run_id: str) -> list[Path]:
    line = FF.sealed_entry(ctx, run_id)
    files = [ctx.out_runs / n for n in (line or {}).get("files", {})]
    logs = [ctx.out / n for n in (FF.FORECAST_LOG, FF.MARKET_LOG, FF.SELLOFF_LOG, FF.LEDGER, FF.OPS_LOG,
                                  FF.SCORES_LOG, "promotion.json")]
    return [p for p in files + logs + [ctx.state_log, ctx.resolution_log] if p.exists()]


def publish(ctx: C.Ctx, run_id: str, locked: bool = False) -> dict:
    """Commit and push a sealed run (explicit paths only). Records committed_utc and pushed_utc in
    runs/<run_id>/publish.json."""
    if not ctx.git:
        return {"pushed": False, "committed": False, "note": "no git in this mode"}
    if not locked:
        with FF.RunLock(C.run_lock_path_for(ctx), f"publish {run_id}"):
            return publish(ctx, run_id, locked=True)
    line = FF.sealed_entry(ctx, run_id)
    if line is None:
        raise C.FylStop(C.STOP, f"{run_id} is not sealed")
    info = publish_info(ctx, run_id)
    FF.flush_ops(ctx)
    sha8 = line["files"].get(f"{run_id}.csv", "")[:8]
    if not info.get("committed_utc"):
        c = GIT.commit(ctx, run_paths(ctx, run_id), f"FY {run_id}: sealed {sha8}")
        if c["committed"] or c["note"] == "nothing to commit":
            info.update({"committed_utc": C.iso(ctx.now()), "commit": c["sha"] or GIT.head(ctx.repo)})
        else:
            info["note"] = f"sealed {C.ny_hm(line['sealed_utc'])}, not committed: {c['note']}"
            C.atomic_write_json(ctx.run_dir(run_id) / "publish.json", info)
            return {"pushed": False, "committed": False, "note": info["note"]}
    p = GIT.push(ctx)
    if p["pushed"]:
        info["pushed_utc"] = C.iso(ctx.now())
        info["note"] = ""
    else:
        info["note"] = f"committed, not pushed: {p['note']}"
    C.atomic_write_json(ctx.run_dir(run_id) / "publish.json", info)
    return {"pushed": bool(p["pushed"]), "committed": True, "committed_utc": info.get("committed_utc"),
            "pushed_utc": info.get("pushed_utc"), "note": info.get("note", "")}


def publish_scores(ctx: C.Ctx, through: str | None, locked: bool = False) -> dict:
    if not ctx.git:
        return {"pushed": False, "committed": False}
    FF.flush_ops(ctx)
    paths = [p for p in (ctx.out / FF.SCORES_LOG, ctx.out / "promotion.json", ctx.out / FF.OPS_LOG, ctx.state_log,
                         ctx.resolution_log) if p.exists()]
    c = GIT.commit(ctx, paths, f"FY scores through {through}")
    if not c["committed"]:
        return {"pushed": False, "committed": False, "note": c["note"]}
    p = GIT.push(ctx)
    return {"pushed": bool(p["pushed"]), "committed": True, "note": p.get("note", "")}


# --------------------------------------------------------------------------- weekly

def weekly_start(ctx: C.Ctx, saturday: str) -> dict:
    from fyl_universe import saturday_on_or_before
    saturday = saturday_on_or_before(saturday)                 # review HO-2: a weekday is its week's weekly
    run_id = C.make_run_id(saturday, "weekly")
    now = C.utc(ctx.now())
    with FF.RunLock(C.run_lock_path_for(ctx), "weekly start"):
        FF.recover(ctx)
        if (ctx.out / "universe" / f"{_monday(saturday)}.csv").exists() and \
                (C.read_json(ctx.run_dir(run_id) / "weekly_done.json") or {}).get("pushed_utc"):
            return res("quiet", run_id, C.QUIET, reason="already built and pushed")
        g = guard_self_check()
        if not g["ok"]:
            raise C.FylStop(C.HYGIENE, f"guard self-check failed: {g}")
        if Path(ctx.finalists).exists():
            raise C.FylStop(C.HYGIENE, "FINALISTS.json is present; v1 expects none")
        FF.take_lease(ctx, run_id, "plan")
        try:
            rd = S.Reader(ctx, run_id)
            uni = rd.csvs("universe", [ctx.universe_csv])[str(ctx.universe_csv)]
            cands = [str(t) for t, s in zip(uni["ticker"], uni["status"]) if str(s) not in ("closed",)]
            calls = PL.weekly_calls(cands)
            PL.write_plan(ctx, run_id, "weekly", saturday, calls, {})
        except BaseException as exc:
            _release_after_error(ctx, run_id, "weekly start failed", exc)
            raise
        _ops(ctx, run_id, "weekly", "start", now, C.DONE, "plan", f"{len(calls)} calls")
        return res("go", run_id, C.DONE, calls=PL.printable(calls))


def _monday(saturday: str) -> str:
    from fyl_universe import monday_after
    return monday_after(saturday)


def weekly_finish(ctx: C.Ctx, saturday: str, transcript) -> dict:
    from fyl_universe import saturday_on_or_before
    saturday = saturday_on_or_before(saturday)                 # review HO-2: the same Saturday as weekly start
    run_id = C.make_run_id(saturday, "weekly")
    t0 = C.utc(ctx.now())
    with FF.RunLock(C.run_lock_path_for(ctx), "weekly finish"):
        FF.recover(ctx)
        if not (ctx.run_dir(run_id) / "plan.json").exists():
            return res("stop", run_id, C.STOP, reason="no weekly plan: run weekly start first")
        FF.take_lease(ctx, run_id, "save")
        try:
            return _weekly_finish_locked(ctx, saturday, transcript, run_id, t0)
        except BaseException as exc:
            _release_after_error(ctx, run_id, "weekly finish failed", exc)
            raise


def _weekly_finish_locked(ctx: C.Ctx, saturday: str, transcript, run_id: str, t0) -> dict:
    """The body of weekly_finish, under the run lock and the run's lease."""
    import fyl_universe as UV
    warnings = []
    rep = RH.finish(ctx, run_id, transcript, retry_allowed=False)
    for m in rep["missing"]:
        warnings.append(f"rh_missing {m}")
    for x in rep.get("optional_lost", []):              # A1, P1: a lost FU call leaves its funds on the table's assets
        warnings.append(f"rh_optional_lost {x['k']} ({x['tool']}): {x['reason']}")
    rh_warn = [x for x in warnings if x.startswith(("rh_missing", "rh_optional_lost"))]
    saves = RH.saved_files(ctx, run_id)
    fu = [saves[k] for k in sorted(saves) if k.startswith("FU")]
    rd = S.Reader(ctx, run_id)
    uni = rd.csvs("universe", [ctx.universe_csv])[str(ctx.universe_csv)]
    live = uni[uni["status"].astype(str) != "closed"]
    inception = {str(t): str(d) for t, d in zip(live["ticker"], live.get("inception_date", []))
                 if isinstance(d, str) and d}
    proxies = UV.yahoo_proxies(live)                     # A1, P3: proxy tickers (proxy_of), never the proxy text
    yrep = {}
    if ctx.yahoo:
        if Y.in_no_go(ctx.now()):
            warnings.append("yahoo: inside a production window")
        else:
            try:
                yrep = Y.refresh_weekly(ctx, saturday, list(live["ticker"].astype(str)) + proxies,
                                        inception=inception, run_id=run_id)
            except Exception as exc:                           # noqa: BLE001
                warnings.append(f"yahoo refresh failed: {type(exc).__name__}")
            singles = sorted({str(k) for k, g in zip(live["underlying_key"], live["group"])
                              if str(g) == "c_single" and isinstance(k, str)})
            try:
                eh = Y.earnings_history(ctx, singles, saturday)
                if eh.get("failed"):
                    warnings.append(f"earnings history failed for {len(eh['failed'])}")
            except Exception as exc:                           # noqa: BLE001
                warnings.append(f"earnings history failed: {type(exc).__name__}")
    built = UV.build(ctx, run_id, saturday, fu_paths=fu, write=True, warnings=rh_warn)
    dev = _dev_slice_check(ctx)
    if dev.get("status") not in ("ok", "skipped"):
        warnings.append(f"dev-slice check: {dev.get('status')}")
    gz = RH.gzip_old(ctx, C.utc(ctx.now()))
    report = _ops_report(ctx, saturday, built, yrep, dev, gz, warnings)
    rp = ctx.out / "ops" / f"{saturday}.json"
    C.atomic_write_json(rp, report)
    pushed = False
    note = ""
    if ctx.git:
        FF.flush_ops(ctx)
        paths = [built["csv"], built["json"], rp, ctx.state_log]
        c = GIT.commit(ctx, [p for p in paths if Path(p).exists()], f"FY weekly {saturday}: universe "
                                                                     f"{built['monday']}")
        if c["committed"]:
            pp = GIT.push(ctx)
            pushed = pp["pushed"]
            note = pp.get("note", "")
        else:
            note = c["note"]
    C.atomic_write_json(ctx.run_dir(run_id) / "weekly_done.json", {"utc": C.iso(ctx.now()),
                                                                    "pushed_utc": C.iso(ctx.now()) if pushed
                                                                    else None})
    _ops(ctx, run_id, "weekly", "finish", t0, C.DONE, "publish", _join_notes(_lost_note(rep), note),
         n_warn=len(warnings))
    if not ctx.git:
        FF.flush_ops(ctx)
    FF.release(ctx, run_id, "done")
    return res("done", run_id, C.DONE, universe=ctx.rel(built["csv"]), warnings=warnings, pushed=pushed,
               action_needed=report["action_needed"])


def _dev_slice_check(ctx: C.Ctx) -> dict:
    if ctx.mode != "live":
        return {"status": "skipped", "why": f"{ctx.mode} mode"}
    fit = C.CODE / "fy_fit.py"
    if not fit.exists():
        return {"status": "missing", "why": "fy_fit.py absent"}
    try:
        p = subprocess.run([sys.executable, "-I", str(fit), "check-slices"], capture_output=True, text=True,
                           timeout=600, cwd=str(ctx.repo))
    except Exception as exc:                                       # noqa: BLE001
        return {"status": "failed", "why": type(exc).__name__}
    return {"status": "ok" if p.returncode == 0 else "failed", "exit": p.returncode,
            "tail": (p.stdout or p.stderr).strip()[-300:]}


def _ops_report(ctx: C.Ctx, saturday: str, built: dict, yrep: dict, dev: dict, gz: dict, warnings: list) -> dict:
    lc = C.livecal()
    today = pd.Timestamp(saturday)
    try:
        horizon = C.calendar_horizon()
    except Exception:                                              # noqa: BLE001 - reported, never a stop
        horizon = None
    halves = sorted(C.ds(d) for d in getattr(lc, "HALF_DAYS", []) if 0 <= (pd.Timestamp(d) - today).days <= 45)
    try:
        free = round(C.free_gb(ctx.live), 1)
    except OSError:
        free = None
    action = []
    if horizon is not None and (horizon - today).days <= 90:
        action.append(f"calendar horizon {C.ds(horizon)} within 90 days")
    if halves:
        action.append(f"half days within 45 days: {', '.join(halves)} (check each has its 11:53 one-shot task)")
    if free is not None and free < R["min_free_gb"]:
        action.append(f"disk: {free} GB free")
    try:
        if C.read_json(C.SESSIONS_FILE) != C.sessions_doc():
            action.append("fyl_sessions.json differs from livecal: regenerate it (fyl_common.write_sessions_file)")
    except Exception as exc:                                       # noqa: BLE001
        action.append(f"fyl_sessions.json check failed: {type(exc).__name__}")
    action += list(warnings)                             # A1, P1: a lost Robinhood call is never silent
    s = built["summary"]
    return C.clean({"saturday": saturday, "written_utc": C.iso(ctx.now()), "universe": {
        "monday": built["monday"], "n_pass": s["n_pass"], "n_pairs": s["n_pairs"], "entries": s["entries"],
        "exits": s["exits"], "aum_stale": s["aum_stale"]},
        "yahoo": {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in (yrep or {}).items()
                  if k in ("appended", "rebased", "quarantined", "failed", "stale", "new", "ticker_reuse",
                           "stopped")},
        "dev_slices": dev, "gzip": gz, "disk_free_gb": free,
        "calendar_horizon": C.ds(horizon) if horizon is not None else None, "half_days_45": halves,
        "warnings": warnings, "action_needed": action})


# --------------------------------------------------------------------------- score and status

def score(ctx: C.Ctx, through: str | None = None) -> dict:
    import fyl_score
    t0 = C.utc(ctx.now())
    with FF.RunLock(C.run_lock_path_for(ctx), "score"):
        FF.recover(ctx)
        out = fyl_score.run(ctx, through=through, run_id=f"score_{C.compact(t0)}")
        pub = publish_scores(ctx, out.get("through"), locked=True) if (ctx.git and out.get("changed")) else {}
        if not ctx.git:
            FF.flush_ops(ctx)
        return res("done", None, C.DONE, through=out.get("through"), changed=out.get("changed"),
                   n_resolved=out.get("n_resolved"), n_scores=out.get("n_scores"), pushed=pub.get("pushed"),
                   **({"basis_missing": out["basis_missing"]} if out.get("basis_missing") else {}))   # HO-6


def status(ctx: C.Ctx) -> dict:
    lock = ""
    lp = C.run_lock_path_for(ctx)
    if lp.exists():
        lock = lp.read_text().strip()
    leases, unsealed, unpushed = [], [], []
    if ctx.runs_dir.exists():
        for p in sorted(ctx.runs_dir.iterdir()):
            st = C.read_json(p / "state.json", {}) or {}
            if st.get("lease"):
                leases.append({"run_id": p.name, **st["lease"]})
            if (p / "staging" / "MANIFEST.json").exists() and not FF.sealed_entry(ctx, p.name):
                unsealed.append(p.name)
            if FF.sealed_entry(ctx, p.name) and ctx.git and not is_pushed(ctx, p.name):
                unpushed.append(p.name)
    last = [x["run_id"] for x in FF.ledger_lines(ctx)[-5:]]
    return res("done", None, C.DONE, lock_file=lock, leases=leases, unsealed=unsealed, unpushed=unpushed,
               last_sealed=last)


def _unused():
    return shutil, json
