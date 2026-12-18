"""Robinhood results from the session transcript: reader, decoder, matcher, validator and saver (section 13.3).

The agent makes the planned calls; this module never types a result. It reads the transcript named on the command
line plus every *.jsonl of its project folder and of the subagents folders modified after the plan was written,
pairs each tool_use with its tool_result, decodes the envelope (inline text, a list of text parts, or one of the
harness's two saved-file notices: "Output has been saved to <path>.txt" and `<persisted-output>` / "Full output saved
to: <path>.txt" plus a preview; LIVE_LETF.md 21 A1), matches the calls to the plan, validates them per tool and saves
each good result verbatim under data/raw/letf/live/rh/<T>/<run_id>/<k>_<tool>.json (never overwritten; one
MANIFEST.jsonl line per write). A saved file is opened only when it lies in a tool-results folder of the transcript's
project folder, as written and with every symlink resolved.

Only the seven read tools of the allowlist are expected; any other Robinhood tool used in the run's stretch of the
transcript stops the run (exit 20). The stretch is the run's own threads between its plan and finish (run_threads;
LIVE_LETF.md 21 A1, round 2, HO-7): other streams of the project folder (other workflows, agents started before the
plan, other sessions) never stop it. Research only: nothing here places, changes, reviews or cancels an order.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

import fyl_common as C

PREFIX = C.cfg()["rh"]["server_prefix"]
ALLOW = tuple(C.cfg()["rh"]["allowlist"])
SAVED = tuple(re.compile(x) for x in C.cfg()["rh"]["saved_file_patterns"])
SAVED_FOLDER = C.cfg()["rh"]["saved_file_folder"]
PERSISTED_TAG = "<persisted-output>"
_ABS_PATH = re.compile(r"(?<![\w.])/(?:[^\s/]+/)+[^\s/]+")
_ID_RE = re.compile(r'"tool_use_id":"([^"]+)"')


def full_name(tool: str) -> str:
    return tool if tool.startswith("mcp__") else PREFIX + tool


def bare(name: str) -> str:
    return name.split("__")[-1]


def is_robinhood(name: str) -> bool:
    return "robinhood" in str(name).lower()


def canon_input(inp) -> str:
    return json.dumps(inp, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


# --------------------------------------------------------------------------- decoding

def _text_of(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def decode_pit(content, root: Path | None = None) -> tuple[dict | None, str | None]:
    """The same envelope rules and reasons as research/live/earnings_pit._results (tested equal on every fixture):
    the payload must hold data.results. ``root`` (optional) confines saved files to the transcript's project folder."""
    pay, reason, _ = decode(content, root)
    if pay is None:
        return None, reason
    if not isinstance(pay, dict) or not isinstance((pay.get("data") or {}).get("results"), list):
        return None, "result has no data.results"
    return pay, None


def notice_path(text: str) -> str | None:
    """The file a saved-file notice names, or None. Only the notice's first line is read (after an opening
    <persisted-output> tag): a path in the preview, or anywhere else in the text, is never used."""
    body = text.lstrip()
    if body.startswith(PERSISTED_TAG):
        body = body[len(PERSISTED_TAG):].lstrip("\r\n")
    first = body.split("\n", 1)[0]
    if first.lstrip().startswith(("{", "[")):        # a (cut) JSON text is never a notice
        return None
    for rx in SAVED:
        m = rx.search(first)
        if m:
            return m.group(1)
    return None


def saved_path_problem(raw: str, root: Path | None) -> str | None:
    """Why the named file may not be opened, or None. Always: an absolute path to a .txt file with no '..' step.
    With ``root`` (the transcript's project folder): the path as written and the path with every symlink resolved
    both lie in a tool-results folder under ``root`` (the folder is the file's own parent)."""
    path = Path(raw)
    if not raw.startswith("/") or not raw.endswith(".txt"):
        return f"saved result {path} is not an absolute .txt path"
    if ".." in path.parts:
        return f"saved result {path} has a '..' step"
    if root is None:
        return None
    for p, r in ((path, Path(os.path.abspath(root))), (path.resolve(), Path(root).resolve())):
        try:
            rel = p.relative_to(r)
        except ValueError:
            return f"saved result {path} is outside the transcript's project folder"
        if len(rel.parts) < 2 or rel.parts[-2] != SAVED_FOLDER:
            return f"saved result {path} is not in a {SAVED_FOLDER} folder of the transcript's project folder"
    return None


def short_reason(reason) -> str:
    """A failure reason for committed files (manifest warnings, ops log): file paths cut to their last part."""
    return _ABS_PATH.sub(lambda m: m.group(0).rsplit("/", 1)[-1], str(reason or ""))[:200]


def decode(content, root: Path | None = None) -> tuple[object | None, str | None, str | None]:
    """(payload, None, exact text) or (None, reason, text). The exact text is what result_sha256 covers: the inline
    text, or the saved file's text. A notice's file is opened only after saved_path_problem passes."""
    text = _text_of(content)
    try:
        return json.loads(text), None, text
    except json.JSONDecodeError:
        pass
    raw = notice_path(text)
    if raw is None:
        return None, "result is not JSON", text
    why = saved_path_problem(raw, root)
    if why:
        return None, why, text
    path = Path(raw)
    if not path.is_file():
        return None, f"saved result {path} is missing", text
    try:
        saved = path.read_text()
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"saved result {path} is unreadable ({type(exc).__name__})", text
    try:
        doc = json.loads(saved)
    except json.JSONDecodeError:
        return None, f"saved result {path} is not JSON", saved
    if isinstance(doc, list):                       # a list of content parts
        try:
            doc = json.loads("".join(p.get("text", "") for p in doc if isinstance(p, dict)))
        except json.JSONDecodeError:
            return None, f"saved result {path} holds parts that are not JSON", saved
    return doc, None, saved


# --------------------------------------------------------------------------- the transcript

def transcript_files(transcript, since) -> list[Path]:
    """The transcript, every *.jsonl in its project folder, and every *.jsonl under <project>/*/subagents/,
    modified at or after ``since``."""
    t = Path(transcript)
    proj = t.parent
    since_s = C.utc(since).timestamp() - 1.0
    out, seen = [], set()
    cands = [t] + sorted(proj.glob("*.jsonl")) + sorted(proj.glob("*/subagents/**/*.jsonl"))
    for p in cands:
        try:
            rp = p.resolve()
            if rp in seen or not p.is_file():
                continue
            if p != t and p.stat().st_mtime < since_s:
                continue
        except OSError:
            continue
        seen.add(rp)
        out.append(p)
    return out


def _ts(rec) -> pd.Timestamp | None:
    try:
        return C.utc(rec.get("timestamp"))
    except Exception:
        return None


def read_calls(files, since, until=None) -> list[dict]:
    """Every tool call (any tool) whose tool_use record is dated at or after ``since`` (and not after ``until``),
    paired with its tool_result. Each: {name, input, id, use_ts, file, result: {content, is_error, ts} or None}."""
    since = C.utc(since)
    until = C.utc(until) if until is not None else None
    uses: dict[str, dict] = {}
    results: dict[str, dict] = {}
    for f in files:
        with open(f, errors="replace") as fh:
            for line in fh:
                if "tool_use" not in line and "tool_result" not in line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = rec.get("message") or {}
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                ts = _ts(rec)
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use" and b.get("id"):
                        if ts is None or ts < since or (until is not None and ts > until):
                            continue
                        uses.setdefault(b["id"], {"name": b.get("name", ""), "input": b.get("input"),
                                                  "id": b["id"], "use_ts": ts, "file": str(f)})
                    elif b.get("type") == "tool_result" and b.get("tool_use_id"):
                        if ts is None or ts < since:
                            continue
                        results.setdefault(b["tool_use_id"], {"content": b.get("content"),
                                                              "is_error": bool(b.get("is_error")), "ts": ts})
    out = []
    for i, u in uses.items():
        u = dict(u)
        u["result"] = results.get(i)
        out.append(u)
    out.sort(key=lambda u: (u["use_ts"], u["id"]))
    return out


def forbidden(calls) -> list[dict]:
    """Robinhood tool calls outside the allowlist (stop and tell when the run's own threads made them)."""
    return [c for c in calls if is_robinhood(c["name"]) and
            (bare(c["name"]) not in ALLOW or not c["name"].startswith(PREFIX))]


def _meta(path: Path) -> dict | None:
    """The harness's metadata of a subagent transcript, <name>.meta.json beside <name>.jsonl, or None when it is
    missing or unreadable. An agent started by a tool call names that call's id as `toolUseId`; a workflow's agents
    name none and mark themselves instead (`inWorkflowRun`, `workflowPhase`, agentType workflow-subagent)."""
    try:
        doc = json.loads(path.with_name(path.name.removesuffix(".jsonl") + ".meta.json").read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _session_of(f: Path, proj: Path) -> tuple[str, bool] | None:
    """(the session a transcript of the project folder belongs to, whether it is a subagent's), or None outside it:
    <proj>/<session>.jsonl is the session's own thread, <proj>/<session>/subagents/**/*.jsonl its agents'."""
    try:
        rel = f.relative_to(proj)
    except ValueError:
        return None
    if len(rel.parts) == 1:
        return f.stem, False
    if len(rel.parts) >= 3 and rel.parts[1] == "subagents":
        return rel.parts[0], True
    return None


def _is_workflow_agent(meta: dict) -> bool:
    """Whether a subagent's metadata marks it positively as a workflow's agent (round 2 review R2-1)."""
    return (meta.get("inWorkflowRun") is True or "workflowPhase" in meta
            or meta.get("agentType") == "workflow-subagent")


def run_threads(transcript, files, calls, planned_ids) -> set[str]:
    """The run's own threads (LIVE_LETF.md 21 A1, round 2, HO-7): the files, named as read_calls names them, whose
    non-allowlisted Robinhood calls in the stretch stop the run (exit 20). They are the transcript named on the
    command line (or picked by default); each file that holds one of the run's planned calls (``planned_ids``: the
    thread that made them); each subagent transcript started in the stretch by a tool call of one of these files (its
    metadata names the call as toolUseId), and so on down; and each subagent transcript of these threads' sessions
    whose metadata is missing or unreadable, or names neither a starting call nor a workflow (who started it is
    unknown, so it counts: the rule fails closed if the harness renames or drops `toolUseId`, review R2-1). Every
    other file of the project folder is another stream: another session and its agents, a workflow's agent (its
    metadata marks it as one), an agent started before the plan or by another thread. Its allowlisted calls still match the
    plan as before; its other Robinhood calls are listed in the save report (`outside_run`) and never stop the run.
    ``calls`` are read_calls' records of the stretch."""
    t = Path(transcript)
    proj = t.parent
    own = {str(t)} | {c["file"] for c in calls if c["id"] in planned_ids}
    ids: dict[str, set] = {}
    for c in calls:
        ids.setdefault(c["file"], set()).add(c["id"])
    subs: dict[str, tuple[str, str | None, bool]] = {}   # subagent file -> (session, starting call id, metadata lost)
    for f in map(Path, files):
        where = _session_of(f, proj)
        if str(f) in own or where is None or not where[1]:
            continue                                     # top-level files are sessions of their own
        meta = _meta(f)
        tid = (meta or {}).get("toolUseId")
        tid = tid if isinstance(tid, str) and tid else None
        lost = meta is None or (tid is None and not _is_workflow_agent(meta))
        subs[str(f)] = (where[0], tid, lost)
    grew = True
    while grew:
        started = set().union(*(ids.get(f, set()) for f in own))
        sessions = {w[0] for w in (_session_of(Path(f), proj) for f in own) if w is not None}
        new = {f for f, (sess, tid, lost) in subs.items() if f not in own and
               ((tid is not None and tid in started) or (lost and sess in sessions))}
        own |= new
        grew = bool(new)
    return own


# --------------------------------------------------------------------------- matching

def _symbols(inp) -> list[str] | None:
    s = (inp or {}).get("symbols", (inp or {}).get("instrument_ids"))
    if isinstance(s, str):
        return [x.strip() for x in s.split(",") if x.strip()]
    if isinstance(s, list):
        return [str(x) for x in s]
    return None


def _sym_key(inp) -> str:
    return "symbols" if "symbols" in (inp or {}) else "instrument_ids"


def _reordered(a, b) -> bool:
    """True when two inputs differ only in the order of their symbols."""
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    ka = _sym_key(a)
    sa, sb = _symbols(a), _symbols(b)
    if sa is None or sb is None or sorted(sa) != sorted(sb) or len(set(sa)) != len(sa):
        return False
    rest_a = {k: v for k, v in a.items() if k != ka}
    rest_b = {k: v for k, v in b.items() if k != ka}
    return canon_input(rest_a) == canon_input(rest_b)


def _match(pc: dict, c: dict) -> bool | None:
    """How a transcript call ``c`` matches the planned call ``pc``: None (it does not), False (equal tool names and
    canonical inputs), True (the same symbols reordered)."""
    if bare(c["name"]) != bare(pc["tool"]):
        return None
    if canon_input(c["input"]) == canon_input(pc["input"]):
        return False
    return True if _reordered(pc["input"], c["input"]) else None


def _diff(plan_inp, got) -> str:
    if not isinstance(got, dict):
        return "input is not an object"
    parts = []
    for k in sorted(set(plan_inp) | set(got)):
        if k in ("symbols", "instrument_ids"):
            sp, sg = set(_symbols({k: plan_inp.get(k)}) or []), set(_symbols({k: got.get(k)}) or [])
            if sp != sg:
                parts.append(f"{k}: missing {sorted(sp - sg)[:5]} extra {sorted(sg - sp)[:5]}")
        elif canon_input(plan_inp.get(k)) != canon_input(got.get(k)):
            parts.append(f"{k}: planned {plan_inp.get(k)!r} got {got.get(k)!r}")
    return "; ".join(parts) or "differs"


# --------------------------------------------------------------------------- validation

def _num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _day(x) -> str | None:
    try:
        return str(pd.Timestamp(str(x)[:10]).date())
    except Exception:
        return None


def _time_ok(x) -> bool:
    if x in (None, ""):
        return True
    try:
        C.utc(x)
        return True
    except Exception:
        return False


def validate(tool: str, inp: dict, pay, T: str) -> tuple[str | None, list[str], list[str], dict]:
    """(fatal reason or None, no_data symbols, warnings, info). A fatal reason fails the attempt."""
    if not isinstance(pay, dict):
        return "result is not an object", [], [], {}
    if "error" in pay and "data" not in pay:
        return f"error: {str(pay.get('error'))[:200]}", [], [], {}
    data = pay.get("data")
    if not isinstance(data, dict):
        return "result has no data", [], [], {}
    req = _symbols(inp) or []
    nod, warn, info = [], [], {}
    if tool == "get_equity_historicals":
        res = data.get("results")
        if not isinstance(res, list):
            return "historicals without data.results", [], [], {}
        start, end = _day(inp.get("start_time")), _day(inp.get("end_time"))
        got = []
        for r in res:
            sym = r.get("symbol")
            if sym not in req:
                return f"extra symbol {sym}", [], [], {}
            if r.get("interval") != "day" or r.get("bounds") != "regular":
                return f"{sym}: interval {r.get('interval')} bounds {r.get('bounds')}", [], [], {}
            # one rule for the validator, the state and the outcomes (C.hist_symbol_problem; review R1)
            bad, good = C.hist_symbol_problem(r.get("bars") or [], start, end)
            if bad:
                warn.append(f"{sym}: {bad}; symbol unused")
                nod.append(sym)
            elif good == 0:
                nod.append(sym)
            else:
                got.append(sym)
        nod += [s for s in req if s not in got and s not in nod]
        info["returned"] = got
    elif tool == "get_index_historicals":
        res = data.get("results")
        if not isinstance(res, list):
            return "index historicals without data.results", [], [], {}
        start, end = _day(inp.get("start_time")), _day(inp.get("end_time")) or "9999-12-31"
        got = []
        for r in res:
            iid = r.get("instrument_id")
            if iid not in req:
                return f"extra instrument {iid}", [], [], {}
            prev, good = None, 0
            for b in r.get("bars") or []:
                d = _day(b.get("begins_at"))
                if d is None or not (start <= d < end) or (prev is not None and d <= prev):
                    return f"index bar {b.get('begins_at')} out of order or window", [], [], {}
                prev = d
                if not b.get("interpolated") and (_num(b.get("close_value")) or 0) > 0:
                    good += 1
            (got if good else nod).append(iid)
        nod += [s for s in req if s not in got and s not in nod]
        info["returned"] = got
    elif tool == "get_equity_quotes":
        res = data.get("results")
        if not isinstance(res, list):
            return "quotes without data.results", [], [], {}
        prev_s = C.session_before(T)
        got = []
        for r in res:
            sym = r.get("symbol")
            q = r.get("quote") or {}
            if sym not in req:
                return f"extra symbol {sym}", [], [], {}
            if sym in got:
                return f"two quotes for {sym}", [], [], {}
            need = [_num(q.get(k)) for k in ("last_trade_price", "previous_close", "adjusted_previous_close")]
            if any(x is None for x in need) or not isinstance(q.get("has_traded"), bool) or \
                    not _time_ok(q.get("venue_last_trade_time")):
                warn.append(f"{sym}: quote fields missing or unparsable")
                nod.append(sym)
                continue
            if _num(q.get("bid_price")) is None or _num(q.get("ask_price")) is None:
                warn.append(f"{sym}: no bid or ask")
            if _day(q.get("previous_close_date")) != prev_s:
                warn.append(f"prev_close_date:{sym}:{q.get('previous_close_date')}")
            got.append(sym)
        nod += [s for s in req if s not in got and s not in nod]
        info["returned"] = got
        if data.get("closes_error"):
            info["closes_error"] = str(data.get("closes_error"))[:200]
    elif tool == "get_index_quotes":
        res = data.get("quotes")
        if not isinstance(res, list):
            return "index quotes without data.quotes", [], [], {}
        got = []
        for q in res:
            key = q.get("instrument_id") if "instrument_ids" in inp else q.get("symbol")
            if key not in req:
                return f"extra index {key}", [], [], {}
            if _num(q.get("value")) is None or not q.get("venue_timestamp") or not _time_ok(q.get("venue_timestamp")):
                warn.append(f"{q.get('symbol')}: index quote without a value or time")
                nod.append(key)
                continue
            got.append(key)
        for r in data.get("restricted") or []:
            warn.append(f"restricted:{r.get('symbol')}")
        nod += [s for s in req if s not in got and s not in nod]
        info["returned"] = got
    elif tool == "get_earnings_calendar":
        res = data.get("results")
        if not isinstance(res, list):
            return "earnings without data.results", [], [], {}
        for r in res:
            if r.get("symbol") not in req:
                return f"extra symbol {r.get('symbol')}", [], [], {}
            rep = r.get("report") or {}
            if _day(rep.get("date")) is None:
                return f"{r.get('symbol')}: report date unparsable", [], [], {}
            if rep.get("timing") not in ("am", "pm", "", None):
                warn.append(f"{r.get('symbol')}: timing {rep.get('timing')!r} read as unknown")
        if data.get("next_start_date"):
            info["next_start_date"] = data.get("next_start_date")
        info["returned"] = sorted({r.get("symbol") for r in res})
    elif tool == "get_equity_fundamentals":
        res = data.get("results")
        if not isinstance(res, list):
            return "fundamentals without data.results", [], [], {}
        got = []
        for r in res:
            sym = r.get("symbol")
            if sym not in req:
                return f"extra symbol {sym}", [], [], {}
            got.append(sym)
        nod += [s for s in req if s not in got]
        info["returned"] = got
    elif tool == "get_indexes":
        res = data.get("indexes")
        if not isinstance(res, list):
            return "indexes without data.indexes", [], [], {}
        ids = C.cfg()["rh"]["index_ids"]
        for r in res:
            if r.get("symbol") in ids and r.get("id") != ids[r.get("symbol")]:
                warn.append(f"index_id_changed:{r.get('symbol')}:{r.get('id')}")
        for r in data.get("restricted") or []:
            warn.append(f"restricted:{r.get('symbol')}")
        info["returned"] = [r.get("symbol") for r in res]
    else:
        return f"tool {tool} is not allowlisted", [], [], {}
    return None, nod, warn, info


# --------------------------------------------------------------------------- saving

def save_dir(ctx: C.Ctx, T: str, run_id: str) -> Path:
    return ctx.rh_dir / T / run_id


def _dumps(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def save(ctx: C.Ctx, T: str, run_id: str, k: str, tool: str, call: dict, pay, text: str, transcript) -> Path:
    """Write the result; never overwrite. The same tool_use_id is a no-op; a newer attempt is <k>_<tool>_r<fetched>."""
    d = save_dir(ctx, T, run_id)
    fetched = call["result"]["ts"]
    names = [f"{k}_{tool}.json", f"{k}_{tool}_r{C.compact(fetched)}.json"]
    for name in names:
        p = d / name
        if p.exists():
            try:
                old = json.loads(p.read_text())
            except json.JSONDecodeError:
                old = {}
            if old.get("tool_use_id") == call["id"]:
                return p
            continue
        doc = {"tool": tool, "k": k, "input": call["input"], "tool_use_id": call["id"],
               "requested_utc": C.iso(call["use_ts"]), "fetched_utc": C.iso(fetched),
               "transcript": str(transcript), "result_sha256": C.sha256_text(text), "data": pay}
        sha = C.atomic_write_bytes(p, _dumps(doc))
        C.append_jsonl(ctx.rh_dir / "MANIFEST.jsonl", {"file": ctx.rel(p), "sha256": sha, "run_id": run_id, "k": k,
                                                        "tool_use_id": call["id"], "fetched_utc": C.iso(fetched)})
        return p
    raise C.FylStop(C.STOP, f"cannot save {k}: both {names} exist with other tool_use ids")


def load_save(path) -> dict:
    """fyl_rh reads its own saves only to validate them (the state read reads them for the run)."""
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        import gzip
        raw = gzip.decompress(raw)
    return json.loads(raw)


def gzip_old(ctx: C.Ctx, now, days: int = 30) -> dict:
    """The weekly run: compress saves whose session directory is older than ``days`` to .json.gz, keeping each file's
    pre-compression sha256 in rh/GZIP_MANIFEST.jsonl (the original bytes come back exactly)."""
    import gzip
    root = ctx.rh_dir
    if not root.exists():
        return {"compressed": 0}
    cut = C.ds(C.utc(now) - pd.Timedelta(days=days))
    n = 0
    for tdir in sorted(root.iterdir()):
        if not tdir.is_dir() or _day(tdir.name) is None or tdir.name >= cut:
            continue
        for p in sorted(tdir.rglob("*.json")):
            data = p.read_bytes()
            gz = gzip.compress(data, mtime=0)
            q = p.with_name(p.name + ".gz")
            gsha = C.atomic_write_bytes(q, gz)
            if gzip.decompress(q.read_bytes()) != data:
                q.unlink()
                continue
            C.append_jsonl(root / "GZIP_MANIFEST.jsonl", {"file": ctx.rel(p), "sha256": C.sha256_bytes(data),
                                                          "gz_sha256": gsha, "utc": C.iso(now)})
            p.unlink()
            n += 1
    return {"compressed": n}


# --------------------------------------------------------------------------- finish

def plan_calls(ctx: C.Ctx, run_id: str) -> tuple[dict, list[dict]]:
    rd = ctx.run_dir(run_id)
    plan = C.read_json(rd / "plan.json")
    if plan is None:
        raise C.FylStop(C.STOP, f"no plan for {run_id}: run start first")
    calls = list(plan["calls"])
    retry = C.read_json(rd / "retry.json", {"calls": []})
    have = {c["k"] for c in calls}
    calls += [c for c in retry.get("calls", []) if c["k"] not in have]
    return plan, calls


def _split_quotes(call: dict, n: int) -> list[dict]:
    syms = _symbols(call["input"]) or []
    out = []
    for i in range(0, len(syms), n):
        out.append({"k": f"{call['k']}.{i // n + 1}", "tool": call["tool"], "input": {"symbols": syms[i:i + n]},
                    "purpose": call["purpose"], "required": call["required"], "parent": call["k"]})
    return out


def finish(ctx: C.Ctx, run_id: str, transcript, retry_allowed: bool = True) -> dict:
    """Parse, match, validate and save the run's calls. Returns the save report (also written to save_report.json):
    saved, missing, failed, mismatched, no_data, warnings, retry, exit (0 or 3), and outside_run (non-allowlisted
    Robinhood calls of other streams, listed only). Raises FylStop(20) on a non-allowlisted Robinhood tool in the
    run's stretch: its own threads between the plan and now (run_threads; A1 round 2, HO-7)."""
    plan, calls = plan_calls(ctx, run_id)
    T = plan["T"]
    since = C.utc(plan["created_utc"])
    files = transcript_files(transcript, since)
    got = read_calls(files, since, ctx.now())
    rh_calls = [c for c in got if is_robinhood(c["name"])]
    planned = {c["id"] for c in rh_calls if any(_match(pc, c) is not None for pc in calls)}
    own = run_threads(transcript, files, got, planned)
    bad = forbidden([c for c in got if c["file"] in own])
    if bad:
        names = sorted({b["name"] for b in bad})
        raise C.FylStop(C.STOP, f"non-allowlisted Robinhood tool in the run's stretch: {', '.join(names)}")
    outside = forbidden([c for c in got if c["file"] not in own])       # other streams': listed, never a stop
    root = Path(transcript).parent
    report = {"run_id": run_id, "transcript_files": len(files), "run_files": sum(str(f) in own for f in files),
              "saved": {}, "missing": [], "failed": [], "mismatched": [], "no_data": {}, "warnings": [],
              "optional_lost": [], "retry": [], "exit": C.DONE,
              "outside_run": [{"tool": c["name"], "tool_use_id": c["id"], "requested_utc": C.iso(c["use_ts"])}
                              for c in outside]}
    claimed = set()
    by_k = {}
    for pc in calls:
        tool = bare(pc["tool"])
        cands = []
        for c in rh_calls:
            m = _match(pc, c)
            if m is not None:
                cands.append((c, m))
        ok = None
        for c, reord in sorted(cands, key=lambda x: (x[0]["result"] or {}).get("ts") or x[0]["use_ts"],
                               reverse=True):
            claimed.add(c["id"])
            res = c["result"]
            if res is None:
                report["failed"].append({"k": pc["k"], "tool_use_id": c["id"], "reason": "no tool_result"})
                continue
            if res["is_error"]:
                report["failed"].append({"k": pc["k"], "tool_use_id": c["id"], "rejected": True,
                                         "reason": "tool error: " + C.clean(str(res["content"]))[:200]})
                continue
            pay, reason, text = decode(res["content"], root)
            if pay is None:
                report["failed"].append({"k": pc["k"], "tool_use_id": c["id"], "reason": reason})
                continue
            fatal, nod, warn, info = validate(tool, c["input"] if reord else pc["input"], pay, T)
            if fatal:
                report["failed"].append({"k": pc["k"], "tool_use_id": c["id"], "reason": fatal,
                                         "rejected": "error" in str(fatal)})
                continue
            if ok is None:
                ok = (c, pay, text, nod, warn, info, reord)
            else:
                report["warnings"].append(f"{pc['k']}: older successful attempt {c['id']} not used")
        if ok is None:
            if pc.get("required", True):
                report["missing"].append(pc["k"])
            else:                                   # never silent (A1, P1): a warning and an optional_lost entry
                why = "; ".join(dict.fromkeys(short_reason(f["reason"]) for f in report["failed"]
                                              if f["k"] == pc["k"])) or "no attempt in the transcript"
                report["optional_lost"].append({"k": pc["k"], "tool": tool, "reason": why[:300]})
                report["warnings"].append(f"{pc['k']}: optional call lost ({why[:200]})")
            continue
        c, pay, text, nod, warn, info, reord = ok
        if reord:
            report["warnings"].append(f"{pc['k']}: symbols reordered")
        path = save(ctx, T, run_id, pc["k"], tool, c, pay, text, transcript)
        by_k[pc["k"]] = path
        report["saved"][pc["k"]] = {"file": ctx.rel(path), "path": str(path), "tool": tool, "tool_use_id": c["id"],
                                    "requested_utc": C.iso(c["use_ts"]), "fetched_utc": C.iso(c["result"]["ts"]),
                                    "sha256": C.sha256_file(path), "symbols_requested": _symbols(pc["input"]) or [],
                                    "symbols_returned": info.get("returned", []),
                                    **({"parent": pc["parent"]} if pc.get("parent") else {})}
        if nod:
            report["no_data"][pc["k"]] = nod
        report["warnings"] += [f"{pc['k']}: {w}" for w in warn]
    listed = {c["id"] for c in outside}
    for c in rh_calls:
        if c["id"] in claimed or c["id"] in listed:
            continue
        tool = bare(c["name"])
        near = [pc for pc in calls if bare(pc["tool"]) == tool]
        diff = _diff(near[0]["input"], c["input"]) if near else "no planned call of this tool"
        report["mismatched"].append({"tool": tool, "tool_use_id": c["id"], "diff": diff})
    # a parent call is satisfied when all of its retry parts are saved
    parts: dict[str, list] = {}
    for pc in calls:
        if pc.get("parent"):
            parts.setdefault(pc["parent"], []).append(pc["k"])
    for parent, ks in parts.items():
        if all(k in report["saved"] for k in ks):
            report["missing"] = [m for m in report["missing"] if m not in ks and m != parent]
        elif parent in report["saved"]:
            report["missing"] = [m for m in report["missing"] if m not in ks]
        else:
            report["missing"] = [m for m in report["missing"] if m not in ks]
            if parent not in report["missing"]:
                report["missing"].append(parent)
    if report["missing"] and retry_allowed:
        retry = []
        rejected = {f["k"] for f in report["failed"] if f.get("rejected")}
        for pc in calls:
            if pc["k"] not in report["missing"] or pc.get("parent"):
                continue
            tool = bare(pc["tool"])
            if tool == "get_equity_quotes" and pc["k"] in rejected and \
                    len(_symbols(pc["input"]) or []) > C.cfg()["rh"]["batch"]["quotes_fallback"]:
                retry += _split_quotes(pc, C.cfg()["rh"]["batch"]["quotes_fallback"])
            else:
                retry.append({k: pc[k] for k in ("k", "tool", "input", "purpose", "required")})
            if tool in ("get_index_historicals", "get_index_quotes") and not any(r["k"] == "IDX" for r in retry):
                retry.append({"k": "IDX", "tool": full_name("get_indexes"), "input": {"symbols": "VIX,SPX,NDX"},
                              "purpose": "index id lookup after a failed index call", "required": False})
                report["warnings"].append(f"{pc['k']}: index call failed; get_indexes lookup added")
        old = C.read_json(ctx.run_dir(run_id) / "retry.json", {"calls": []})
        keep = {c["k"]: c for c in old.get("calls", [])}
        for r in retry:
            keep.setdefault(r["k"], r)
        C.atomic_write_json(ctx.run_dir(run_id) / "retry.json", {"created_utc": C.iso(ctx.now()),
                                                                 "calls": list(keep.values())})
        report["retry"] = [{k: r[k] for k in ("k", "tool", "input")} for r in retry]
        report["exit"] = C.RETRY
    C.atomic_write_json(ctx.run_dir(run_id) / "save_report.json", report)
    return report


def saved_files(ctx: C.Ctx, run_id: str) -> dict[str, Path]:
    """k -> the save used by the run (from save_report.json)."""
    rep = C.read_json(ctx.run_dir(run_id) / "save_report.json", {"saved": {}})
    return {k: Path(v["path"]) for k, v in rep.get("saved", {}).items()}
