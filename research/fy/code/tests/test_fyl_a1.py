"""Amendment A1 of LIVE_LETF.md (2026-12-18): the dry run's problems P1-P10 (LIVE_LETF_TRIGGERS.md 7) and the
orchestrator's decisions O1-O3, on the synthetic world (fyl_world) only. Parser-level tests of P1 are in
test_fyl_rh.py; the price-basis unit tests of P8 are in test_fyl_basis.py."""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

import fyl_common as C
import fyl_files as FF
import fyl_run as RUN
import fyl_world as W

T = "2026-12-18"
SAT = "2026-12-19"


def et(d, hm):
    return C.at_ny(d, hm)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("a1base"), T)


@pytest.fixture
def world(base, tmp_path):
    w = W.clone(base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


def _ops_rows(w, run_id, command="finish") -> pd.DataFrame:
    ops = pd.read_csv(w.root / "outputs/fy/ops_log.csv", dtype=str, keep_default_na=False)
    return ops[(ops["run_id"] == run_id) & (ops["command"] == command)]


def _weekly(w, mk, saturday=SAT, **answer_kw):
    ctx = mk(et(saturday, "12:41"))
    st = RUN.weekly_start(ctx, saturday)
    assert st["exit"] == C.DONE and st["status"] == "go", st
    tr = w.answer_plan(mk(et(saturday, "12:43")), st["run_id"], now=et(saturday, "12:43"), **answer_kw)
    fctx = mk(et(saturday, "12:46"))
    fin = RUN.weekly_finish(fctx, saturday, tr)
    return st, fin, fctx


# --------------------------------------------------------------------------- P1: a lost optional call is never silent

def test_p1_optional_call_lost_in_an_am_warns_in_manifest_and_ops_log(world):
    w, mk = world
    ctx = mk(et(T, "07:31"))
    s = RUN.start(ctx, "am", T)
    plan_p = ctx.run_dir(s["run_id"]) / "plan.json"
    plan = json.loads(plan_p.read_text())
    for c in plan["calls"]:
        if c["k"] == "E3":
            c["required"] = False
    C.atomic_write_json(plan_p, plan)
    tr = w.answer_plan(ctx, s["run_id"], now=et(T, "07:33"), drop=("E3",))
    ctx.now = C.Clock(start=et(T, "07:36"))
    f = RUN.finish(ctx, "am", T, tr)
    assert f["exit"] == C.DONE and "rh_optional_lost" in f["warnings"]
    man = json.loads((w.root / f"outputs/fy/runs/{T}_am.run.json").read_text())
    lost = [x for x in man["warnings"] if x["code"] == "rh_optional_lost"]
    assert len(lost) == 1 and lost[0]["detail"].startswith("E3 get_earnings_calendar: no attempt")
    row = _ops_rows(w, f"{T}_am").iloc[-1]
    assert "optional lost: E3" in row["note"] and int(row["n_warnings"]) >= 1


def test_p1_weekly_fundamentals_lost_reach_the_ops_report_universe_and_ops_log(world):
    w, mk = world
    st, fin, ctx = _weekly(w, mk, drop=("FU1",))
    plan = json.loads((ctx.run_dir(st["run_id"]) / "plan.json").read_text())
    assert all(c["required"] is False for c in plan["calls"] if c["k"].startswith("FU"))      # optional calls
    assert fin["exit"] == C.DONE
    assert any(x.startswith("rh_optional_lost FU1") for x in fin["warnings"])
    assert any(x.startswith("rh_optional_lost FU1") for x in fin["action_needed"])
    rep = json.loads((w.root / f"outputs/fy/ops/{SAT}.json").read_text())
    assert any(x.startswith("rh_optional_lost FU1") for x in rep["action_needed"])
    uj = json.loads((w.root / "outputs/fy/universe/2026-12-21.json").read_text())
    assert any(x.startswith("rh_optional_lost FU1") for x in uj["warnings"])
    assert "optional lost: FU1" in _ops_rows(w, st["run_id"]).iloc[-1]["note"]


# --------------------------------------------------------------------------- P3: the weekly sends Yahoo proxy tickers

def test_p3_weekly_sends_yahoo_tickers_never_proxy_text(world):
    w, mk = world
    st, fin, ctx = _weekly(w, mk)
    sent = [s for call in ctx.yf.log for s in call["symbols"]]
    assert sent, "the weekly made no Yahoo request"
    bad = [s for s in sent if " " in s or "(" in s or ")" in s or re.search(r"[a-z]{2,}", s)]
    assert bad == []
    assert {"SPY", "QQQ", "SOXX", "FNGS", "NVDA", "COHR", "MU", "GLD"} <= set(sent)


# --------------------------------------------------------------------------- P2: --rehearsal has its own universe

def _cli(argv):
    import io

    import fyl_ctl as CTL
    buf = io.StringIO()
    code = CTL.main(argv, out=buf)
    lines = buf.getvalue().strip().splitlines()
    return code, json.loads(lines[-1]), lines


def _tree(root):
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and "claude" not in p.relative_to(root).parts[:1]:
            out[str(p.relative_to(root))] = hash(p.read_bytes())
    return out


def _rehearsal_env(w, monkeypatch):
    import fyl_fake_model as F
    root = w.root
    W.write_test_params(root / "research" / "fy" / "results", synthetic=False)    # a rehearsal refuses synthetic
    monkeypatch.setattr(C, "REPO", root)
    orig = C.repo_ctx

    def repo_ctx(mode="live", now=None, **kw):
        ctx = orig(mode, now=now, **kw)
        ctx.model, ctx.scoring, ctx.sleep = F.model, F.scoring, (lambda s: None)
        ctx.yf = w.fake_yf(None, clock=ctx.now)
        return ctx
    monkeypatch.setattr(C, "repo_ctx", repo_ctx)
    return repo_ctx


def test_p2_rehearsal_weekly_am_pm_on_their_own_snapshot(world, monkeypatch):
    """No live snapshot exists (the state before the first live weekly): the rehearsal weekly builds its own under
    outputs/fy_rehearsal/, the rehearsal am and pm read it, nothing is written under outputs/fy/ or data/raw (the
    shared run lock aside), and the messages name the rehearsal files (P10)."""
    import shutil
    w, mk = world
    root = w.root
    repo_ctx = _rehearsal_env(w, monkeypatch)
    shutil.rmtree(root / "outputs" / "fy")                            # no live outputs at all
    reh = root / "outputs" / "fy_rehearsal"
    probe = repo_ctx("rehearsal")
    assert probe.universe_dir == reh / "fy" / "universe" and probe.read_out is None
    lock = root / "data" / "raw" / "letf" / "live" / "fy_run.lock"
    before = _tree(root)
    now = lambda d, hm: C.iso(et(d, hm))                              # noqa: E731
    code, js, lines = _cli(["am", "start", "--rehearsal", "--date", T, "--now", now(T, "07:31")])
    assert code == C.STOP and "outputs/fy_rehearsal/fy/universe" in lines[0]
    code, js, _ = _cli(["weekly", "start", "--rehearsal", "--date", "2026-12-12", "--now", now(T, "09:00")])
    assert code == C.DONE and js["status"] == "go", js
    tr = w.answer_plan(repo_ctx("rehearsal", now=et(T, "09:01")), js["run_id"], now=et(T, "09:01"))
    code, js, _ = _cli(["weekly", "finish", "--rehearsal", "--date", "2026-12-12", "--now", now(T, "09:03"),
                        "--transcript", str(tr)])
    assert code == C.DONE and js["universe"] == "outputs/fy_rehearsal/fy/universe/2026-12-14.csv", js
    code, js, _ = _cli(["am", "start", "--rehearsal", "--date", T, "--now", now(T, "07:31")])
    assert code == C.DONE and js["status"] == "go", js
    tr = w.answer_plan(repo_ctx("rehearsal", now=et(T, "07:33")), js["run_id"], now=et(T, "07:33"))
    code, js, _ = _cli(["am", "finish", "--rehearsal", "--date", T, "--now", now(T, "07:36"), "--transcript", str(tr)])
    assert code == C.DONE and js["status"] == "done", js
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    code, js, _ = _cli(["pm", "start", "--rehearsal", "--date", T, "--now", C.iso(t0)])
    assert code == C.DONE and js["status"] == "go", js
    tr = w.answer_plan(repo_ctx("rehearsal", now=t0 + pd.Timedelta(minutes=2)), js["run_id"],
                       now=t0 + pd.Timedelta(minutes=2))
    code, js, _ = _cli(["pm", "finish", "--rehearsal", "--date", T, "--now", C.iso(t0 + pd.Timedelta(minutes=3)),
                        "--transcript", str(tr)])
    assert code == C.DONE and js["status"] == "done", js
    after = _tree(root)
    diff = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    outside = {k for k in diff if not k.startswith("outputs/fy_rehearsal/") and root / k != lock}
    assert diff and outside == set()
    assert not (root / "outputs" / "fy").exists()
    for kind in ("am", "pm"):
        man = json.loads((reh / "fy" / "runs" / f"{T}_{kind}.run.json").read_text())
        assert man["inputs"]["universe"]["snapshot"] == "outputs/fy_rehearsal/fy/universe/2026-12-14.csv"
        msg = (reh / "fy" / "runs" / f"{T}_{kind}.msg.txt").read_text()
        files = [x for x in msg.splitlines() if x.startswith("Files: ")]
        assert files and files[0].startswith(f"Files: outputs/fy_rehearsal/fy/runs/{T}_{kind}.csv")
        assert "outputs/fy/runs" not in msg


# --------------------------------------------------------------------------- P8: the price basis, end to end

@pytest.fixture(scope="module")
def dist_base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("a1dist"), T, fund_dists=W.FUND_DISTS)


@pytest.fixture
def dworld(dist_base, tmp_path):
    w = W.clone(dist_base[0], tmp_path / "w")
    return w, W.make_ctx_factory(w)


def _snap(w, run_id):
    return json.loads((w.root / f"data/raw/letf/live/runs/{run_id}/state_snapshot.json").read_text())


def test_p8_am_fetches_both_bases_and_distributions_raise_no_conflict(dworld):
    """The world's SPXL pays a TECL-like distribution (16%, ex 2026-12-10, in Yahoo's dividend column) and SOXS a
    HIBL-like one (12%, ex 2026-12-16, missing from Yahoo's column); Robinhood's "all" bars apply both additively.
    The am fetches "split" bars beside them (S calls), the merge compares total returns on one basis: no
    source_conflict, no suspect_jump; SOXS's missing distribution comes from Robinhood (warning yahoo_dist_missing)."""
    w, mk = dworld
    ctx = mk(et(T, "07:31"))
    s = RUN.start(ctx, "am", T)
    calls = s["calls"]
    hs = {c["k"]: c["input"] for c in calls if c["k"][0] in "HS" and c["k"][1:].isdigit()}
    assert sorted(hs) == ["H1", "S1"] and hs["H1"]["adjustment_type"] == "all"
    assert hs["S1"] == dict(hs["H1"], adjustment_type="split")
    tr = w.answer_plan(ctx, s["run_id"], now=et(T, "07:33"))
    ctx.now = C.Clock(start=et(T, "07:36"))
    f = RUN.finish(ctx, "am", T, tr)
    assert f["exit"] == C.DONE, f
    snap = _snap(w, f"{T}_am")
    for tk in ("SPXL", "SOXS"):
        fd = snap["funds"][tk]
        assert "source_conflict" not in fd["flags"] and fd["suspect_jump"] is False, (tk, fd)
    spxl = dict((d, x) for d, x in snap["funds"]["SPXL"]["dists"])
    soxs = dict((d, x) for d, x in snap["funds"]["SOXS"]["dists"])
    assert "2026-12-10" in spxl and "2026-12-16" in soxs                  # SOXS's from Robinhood's two bases
    codes = {(x["code"], x["detail"].split(":")[0]) for x in snap["warnings"]}
    assert ("yahoo_dist_missing", "SOXS") in codes and ("yahoo_dist_missing", "SPXL") not in codes
    assert not any(c == "rh_basis_missing" for c, _ in codes)
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_am.csv", dtype=str, keep_default_na=False)
    assert not wide["flags"].str.contains("source_conflict").any()


def test_p8_missing_split_call_retries_then_never_uses_the_additive_bars(dworld):
    """S1 fails: exit 3 with S1 in the retry list (a required call); fails again: the am goes on on Yahoo's bars,
    flagged no_rh, with the reason in the warnings; Robinhood's "all" bars are never used alone."""
    w, mk = dworld
    ctx = mk(et(T, "07:31"))
    s = RUN.start(ctx, "am", T)
    tr = w.answer_plan(ctx, s["run_id"], now=et(T, "07:33"), drop=("S1",))
    ctx.now = C.Clock(start=et(T, "07:36"))
    f1 = RUN.finish(ctx, "am", T, tr)
    assert f1["exit"] == C.RETRY and [r["k"] for r in f1["retry"]] == ["S1"]
    assert f1["retry"][0]["input"]["adjustment_type"] == "split"
    tr = w.answer_plan(ctx, s["run_id"], now=et(T, "07:40"), retry=True, drop=("S1",))
    ctx.now = C.Clock(start=et(T, "07:42"))
    f2 = RUN.finish(ctx, "am", T, tr)
    assert f2["exit"] == C.DONE, f2
    snap = _snap(w, f"{T}_am")
    assert snap["no_rh"] is True
    codes = {x["code"] for x in snap["warnings"]}
    assert {"no_rh", "rh_basis_missing"} <= codes
    assert all("no_rh" in fd["flags"] for fd in snap["funds"].values())
    man = json.loads((w.root / f"outputs/fy/runs/{T}_am.run.json").read_text())
    assert any(x["code"] == "rh_missing" and x["detail"] == "S1" for x in man["warnings"])


def test_p8_pm_without_its_am_snapshot_makes_both_calls(world):
    w, mk = world
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    ctx = mk(t0)
    s = RUN.start(ctx, "pm", T)
    ks = [c["k"] for c in s["calls"]]
    assert "H1" in ks and "S1" in ks and "Q1" in ks


# --------------------------------------------------------------------------- P7: the O1 gate on the am and the score command

def _live_params(w):
    W.write_test_params(w.root / "research" / "fy" / "results", synthetic=False)     # rows of this world are live


@pytest.mark.parametrize("o1", ["missing", "false", "confirmed"])
def test_p7_am_score_phase_and_score_command_follow_the_o1_key(world, monkeypatch, o1):
    """Live rows logged by the am of 2026-12-18 are due on Monday 12-21. Without the key, or with confirmed false,
    the score command exits 20 with the reason and resolves nothing, and Monday's am is sealed but its finish exits
    20 (its score phase refused). With the key confirmed both go on (exit 0)."""
    import io

    import fyl_ctl as CTL
    import fyl_resolve as RS
    w, mk = world
    _live_params(w)
    cfg = C.cfg()
    if o1 == "missing":
        monkeypatch.delitem(cfg, "o1", raising=False)
    elif o1 == "false":
        monkeypatch.setitem(cfg, "o1", dict(cfg["o1"], confirmed=False))
    f0 = W.am(w, mk, T)["finish"]
    assert f0["exit"] == C.DONE, f0                                   # nothing due yet: no gate
    man = json.loads((w.root / f"outputs/fy/runs/{T}_am.run.json").read_text())
    assert man["model"]["synthetic"] is False
    T2 = "2026-12-21"
    ctx = mk(et(T2, "06:50"))
    buf = io.StringIO()
    code = CTL.main(["score"], ctx=ctx, out=buf)
    w.write_tree(T, params=False)                                     # the tree through Friday for Monday's am
    f = W.am(w, mk, T2)["finish"]
    if o1 == "confirmed":
        assert code == C.DONE, buf.getvalue()
        assert f["exit"] == C.DONE and "refused" not in (f.get("score") or {}), f
    else:
        assert code == C.STOP and "O1" in buf.getvalue().splitlines()[0]
        assert f["exit"] == C.STOP and "O1" in f["reason"] and f["score"]["refused"] == f["reason"], f
        assert f["sealed_utc"] and (w.root / f"outputs/fy/runs/{T2}_am.msg.txt").exists()
        assert not RS.store_path(ctx).exists()                         # nothing resolved


# --------------------------------------------------------------------------- P4: a suspect_jump fund gets no forecast

def _jump_soxl(w, factor=1.3, day="2026-12-10"):
    """A level jump in SOXL's stored Yahoo bars on a day without a split (the stored bars only)."""
    p = w.root / "data/raw/letf/bars/SOXL.parquet"
    df = pd.read_parquet(p)
    j = df.index[df["date"] == pd.Timestamp(day)][0]
    for col in ("open", "high", "low", "close"):
        df.loc[j:, col] = df.loc[j:, col] * factor
    df.to_parquet(p, index=False)


def _am_yahoo_only(w, mk, day=T):
    """An am whose two historicals calls (H1, S1) fail twice: the state is Yahoo's alone."""
    out = W.am(w, mk, day, drop=("H1", "S1"))
    assert out["finish"]["exit"] == C.RETRY, out["finish"]
    ctx = out["ctx"]
    tr = w.answer_plan(ctx, out["start"]["run_id"], now=et(day, "07:40"), retry=True, drop=("H1", "S1"))
    ctx.now = C.Clock(start=et(day, "07:42"))
    f = RUN.finish(ctx, "am", day, tr)
    assert f["exit"] == C.DONE, f
    return f


def test_p4_suspect_jump_fund_gets_no_forecast_and_stays_out_of_log_and_scored_set(world):
    """13.5: a fund failing the identity check (suspect_jump) gets no forecast. Its wide row stays, flagged
    suspect_jump and no_forecast:suspect_jump, with empty forecast columns and scored 0; it has no forecast-log row
    and no in_S grid row. SOXS, on the same underlying, is forecast as usual."""
    w, mk = world
    _jump_soxl(w)
    _am_yahoo_only(w, mk)
    snap = _snap(w, f"{T}_am")
    assert snap["funds"]["SOXL"]["suspect_jump"] is True and snap["funds"]["SOXS"]["suspect_jump"] is False
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_am.csv")
    r = wide[wide["ticker"] == "SOXL"]
    assert len(r) == 1
    r = r.iloc[0]
    fl = str(r["flags"]).split(";")
    assert "suspect_jump" in fl and "no_forecast:suspect_jump" in fl, fl
    assert fl == [x for x in fl if x] and RUN.order_flags(fl) == r["flags"]      # 9.9 order
    assert int(r["pair_rank"]) == 1 and int(r["scored"]) == 0
    for c in ("sigma_m", "sigma_c", "p_tp_m", "p_tp_c", "p_stop_m", "p_stop_c", "p_time_m", "p_time_c", "e_xlr_m",
              "e_xlr_c", "r_q50_m", "be_mu_m"):
        assert pd.isna(r[c]), c
    soxs = wide[wide["ticker"] == "SOXS"].iloc[0]
    assert pd.notna(soxs["p_tp_m"]) and "suspect_jump" not in str(soxs["flags"])
    assert int(soxs["scored"]) == int(int(soxs["pair_rank"]) == 1)
    log = pd.read_csv(w.root / "outputs/fy/letf_forecasts.csv", dtype=str, keep_default_na=False)
    assert (log["run_id"] == f"{T}_am").any()
    assert not (log["ticker"] == "SOXL").any()
    grid = pd.read_csv(w.root / f"data/raw/letf/live/runs/{T}_am/grid_full.csv.gz")
    g = grid[grid["ticker"] == "SOXL"]
    assert len(g) and (g["in_S"] == 0).all() and g["p_tp_m"].isna().all()
    msg = (w.root / f"outputs/fy/runs/{T}_am.msg.txt").read_text()
    assert "suspect_jump" in msg.splitlines()[6]                          # reported (13 table: a message line)


# --------------------------------------------------------------------------- P9: the manifest lists every file read

def _read_log(w, run_id) -> list[dict]:
    p = w.root / "research/fy/results/live_state_reads.jsonl"
    return [x for x in (json.loads(s) for s in p.read_text().splitlines() if s.strip()) if x.get("run_id") == run_id]


def _check_inputs_files(w, run_id) -> dict:
    """Every file of the run's read-log lines is in the manifest's inputs.files (path, full sha256 matching the
    logged sha8, first, last, rows), and every listed file exists with that sha256 or was read before a rewrite."""
    man = json.loads((w.root / f"outputs/fy/runs/{run_id}.run.json").read_text())
    files = man["inputs"]["files"]
    assert files and all({"path", "sha256", "first", "last", "rows", "purposes"} <= set(f) for f in files)
    assert all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in files)
    have = {(f["path"], f["sha256"][:8]): f for f in files}
    lines = _read_log(w, run_id)
    assert lines
    for ln in lines:
        for path, first, last, rows, sha8 in ln["files"]:
            f = have.get((path, sha8))
            assert f is not None, (ln["purpose"], path)
            assert ln["purpose"] in f["purposes"]
            if rows:
                assert f["rows"] >= rows, (path, f, rows)
            if first is not None:
                assert f["first"] <= first and f["last"] >= last, (path, f, first, last)
    return man


def test_p9_am_manifest_inputs_list_every_file_read(world):
    w, mk = world
    f = W.am(w, mk, T)["finish"]
    assert f["exit"] == C.DONE, f
    man = _check_inputs_files(w, f"{T}_am")
    paths = {x["path"] for x in man["inputs"]["files"]}
    monday = man["inputs"]["universe"]["monday"]
    assert {f"outputs/fy/universe/{monday}.csv", f"outputs/fy/universe/{monday}.json"} <= paths
    assert {"data/raw/letf/rates.parquet", "data/raw/letf/vix.parquet"} <= paths
    assert any(p.startswith("data/raw/letf/bars/") for p in paths)                 # Yahoo's files
    pf = {x["path"] for x in man["inputs"]["files"] if "params" in x["purposes"]}
    assert pf == {"research/fy/results/" + n for n in ("fy_forecast_params_v1.json", "fy_forecast_pools_v1.npz",
                                                       "fy_forecast_params_v1.sha256")}, pf
    assert "research/fy/results/letf_costs.csv" in paths                         # the fund costs (O2)
    rh = man["inputs"]["robinhood"]
    assert rh and all(x["file"].startswith(f"data/raw/letf/live/rh/{T}/{T}_am/") for x in rh)
    for x in rh:
        if x["k"][0] in "HSE" or x["k"] == "IX":                                # the saves the am state reads
            assert x["file"] in paths, x["k"]
    by = {x["path"]: x for x in man["inputs"]["files"]}
    h1 = next(x for x in rh if x["k"] == "H1")
    assert by[h1["file"]]["sha256"] == h1["sha256"]
    spy = by.get("data/raw/letf/bars/SPY.parquet")
    assert spy and spy["first"] and spy["last"] and spy["last"] < T and spy["rows"] > 0


def test_p9_pm_manifest_lists_the_am_snapshot_and_quotes(world):
    w, mk = world
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    f = W.pm(w, mk, T)["finish"]
    assert f["exit"] == C.DONE, f
    man = _check_inputs_files(w, f"{T}_pm")
    paths = {x["path"] for x in man["inputs"]["files"]}
    assert f"data/raw/letf/live/runs/{T}_am/state_snapshot.json" in paths
    q = [x["file"] for x in man["inputs"]["robinhood"] if x["k"].startswith("Q")]
    assert q and set(q) <= paths


# --------------------------------------------------------------------------- P10: quote flags, line 5, the universe's age

def _quotes_off(w, monkeypatch, prev_close=(), mid=()):
    """Quotes of ``prev_close`` symbols have an old last trade and a 6% spread (px_ref = prev_close); those of ``mid``
    an old last trade and a tight spread (rh_mid)."""
    orig = w.rh_payload

    def pay(tool, inp, T_, now):
        out = orig(tool, inp, T_, now)
        if tool == "get_equity_quotes":
            old = C.iso(C.utc(now) - pd.Timedelta(minutes=30))
            for it in out["data"]["results"]:
                q = it["quote"]
                if it["symbol"] in set(prev_close) | set(mid):
                    q["venue_last_trade_time"] = old
                if it["symbol"] in prev_close:
                    px = float(q["last_trade_price"])
                    q["bid_price"], q["ask_price"] = f"{px * 0.97:.6f}", f"{px * 1.03:.6f}"
        return out
    monkeypatch.setattr(w, "rh_payload", pay)


def test_p10_pm_row_on_prev_close_carries_no_live_quote_only(world, monkeypatch):
    """13.4: a row on prev_close is no_live_quote; its proxy on a stale mid must not add stale_quote to it. A fund on a
    stale mid whose proxy is live keeps stale_quote."""
    w, mk = world
    _quotes_off(w, monkeypatch, prev_close=("SOXL",), mid=("SOXX", "TQQQ"))
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    f = W.pm(w, mk, T)["finish"]
    assert f["exit"] == C.DONE, f
    wide = pd.read_csv(w.root / f"outputs/fy/runs/{T}_pm.csv", dtype=str, keep_default_na=False)
    row = wide.set_index("ticker")
    soxl = row.loc["SOXL", "flags"].split(";")
    assert row.loc["SOXL", "px_ref_src"] == "prev_close"
    assert "no_live_quote" in soxl and "stale_quote" not in soxl, soxl
    tqqq = row.loc["TQQQ", "flags"].split(";")
    assert row.loc["TQQQ", "px_ref_src"] == "rh_mid" and "stale_quote" in tqqq and "no_live_quote" not in tqqq
    assert not any({"no_live_quote", "stale_quote"} <= set(str(x).split(";")) for x in wide["flags"])


def _many_earnings_wide(n_earn=17, n_net=5):
    rows = []
    for i in range(max(n_earn, n_net) + 2):
        rows.append({"ticker": f"Q{chr(65 + i // 26)}{chr(65 + i % 26)}LX", "pair_id": f"U{i}:3", "pair_rank": 1,
                     "hold_eff": 12, "p_tp_m": 0.31, "p_tp_c": 0.30, "p_stop_m": 0.19, "p_stop_c": 0.20, "flags": "",
                     "capacity_usd": 1e6, "netoptics": int(i < n_net), "earn_in_hold": int(i < n_earn),
                     "earn_next": f"2027-01-{10 + i % 18:02d}" if i < n_earn else ""})
    return pd.DataFrame(rows)


def test_p10_message_line_5_stays_within_200_characters():
    import fyl_message as MSG
    info = {"model_version": "fy-fc-1.0+p0123abcd", "cmp_version": "fy-cmp-1.0", "wide_sha8": "0123abcd",
            "sealed_hm": "15:12", "warnings": [], "universe_in": 0, "universe_out": 0}
    market = {"vix": 18.0, "vix_band": "middle", "vix_ratio50": 1.0, "vix_vix3m": 0.9, "vxn": 22.0,
              "selloff_state": "none"}
    for n_earn in (0, 1, 3, 17, 40):
        wide = _many_earnings_wide(n_earn)
        text = MSG.build("pm", T, f"{T}_pm", wide, market, info)
        l5 = text.split("\n")[4]
        assert len(l5) <= 200, (n_earn, len(l5), l5)
        assert MSG.check(text) == []
        listed = re.findall(r"Q[A-Z]{2}LX \d\d-\d\d", l5.split("earnings in hold: ")[1])
        more = re.search(r"\+(\d+) more$", l5)
        assert len(listed) + (int(more.group(1)) if more else 0) == n_earn, l5
        if n_earn == 0:
            assert l5.endswith("earnings in hold: none")
        if n_earn >= 17:
            assert more and listed, l5


def test_p10_universe_snapshot_from_an_earlier_week_warns(world):
    """L4: the newest snapshot on or before T is from an earlier week than T's (a failed or missed weekly build): a
    manifest warning and a one-phrase note on line 6; this week's snapshot: nothing. Review HO-3: the warning starts
    the Monday after a missed build (7 days), not after 9 days (which left the Monday to Wednesday runs silent)."""
    import fyl_run as RUN_
    for d, age in (("2026-12-18", 4), ("2026-12-21", 7), ("2026-12-23", 9), ("2026-12-24", 10)):
        assert RUN_.universe_age_days("2026-12-14", d) == age
        assert RUN_.universe_old(age) is (age >= 7), (d, age)
    for monday, T_ in (("2026-12-21", "2026-12-25"), ("2026-12-14", "2026-12-21"), ("2026-12-14", "2026-12-22")):
        this_week = C.ds(pd.Timestamp(T_) - pd.Timedelta(days=pd.Timestamp(T_).weekday()))
        assert RUN_.universe_old(RUN_.universe_age_days(monday, T_)) is (monday < this_week)
    w, mk = world
    d = w.root / "outputs/fy/universe"
    for ext in ("csv", "json"):
        (d / f"2026-12-14.{ext}").rename(d / f"2026-12-07.{ext}")
    f = W.am(w, mk, T)["finish"]
    assert f["exit"] == C.DONE, f
    man = json.loads((w.root / f"outputs/fy/runs/{T}_am.run.json").read_text())
    old = [x for x in man["warnings"] if x["code"] == "universe_old"]
    assert len(old) == 1 and "2026-12-07" in old[0]["detail"] and "11" in old[0]["detail"], man["warnings"]
    lines = (w.root / f"outputs/fy/runs/{T}_am.msg.txt").read_text().split("\n")
    assert "universe +0/-0 (snapshot 11 days old)" in lines[5], lines[5]
    assert "universe_old" in lines[6]


# --------------------------------------------------------------------------- review of A1, round 1 (operations)

def _reh_weekly(w, repo_ctx, day=T, date=None):
    now = lambda d, hm: C.iso(et(d, hm))                              # noqa: E731
    dated = ["--date", date] if date else []
    code, st, _ = _cli(["weekly", "start", "--rehearsal", "--now", now(day, "09:00"), *dated])
    assert code == C.DONE and st["status"] == "go", st
    tr = w.answer_plan(repo_ctx("rehearsal", now=et(day, "09:01")), st["run_id"], now=et(day, "09:01"))
    code, fin, _ = _cli(["weekly", "finish", "--rehearsal", "--now", now(day, "09:03"), "--transcript", str(tr),
                         *dated])
    assert code == C.DONE, fin
    return st, fin


def _reh_pm(w, repo_ctx, extra=()):
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    code, js, _ = _cli(["pm", "start", "--rehearsal", "--date", T, "--now", C.iso(t0), *extra])
    if code != C.DONE or js["status"] != "go":
        return code, js
    t1 = t0 + pd.Timedelta(minutes=2)
    tr = w.answer_plan(repo_ctx("rehearsal", now=t1), js["run_id"], now=t1)
    code, js, _ = _cli(["pm", "finish", "--rehearsal", "--date", T, "--now", C.iso(t1 + pd.Timedelta(minutes=1)),
                        "--transcript", str(tr)])
    return code, js


def test_ho2_weekly_on_a_weekday_builds_the_snapshot_of_its_week(world, monkeypatch):
    """Review HO-2: a weekly dated on a weekday (a rehearsal, or a by-hand rebuild after a failed Saturday build) is
    the weekly of the last Saturday on or before that day, so it builds the snapshot of that day's week (not the next
    Monday's, which no run of the week reads), and a same-day run reads it."""
    from fyl_universe import saturday_on_or_before
    days = ("2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21", "2026-12-25")
    assert [saturday_on_or_before(d) for d in days] == ["2026-12-12", "2026-12-19", "2026-12-19", "2026-12-19",
                                                        "2026-12-19"]
    w, mk = world
    repo_ctx = _rehearsal_env(w, monkeypatch)
    st, fin = _reh_weekly(w, repo_ctx)                               # undated, on Friday T
    assert st["run_id"] == "2026-12-12_weekly", st
    assert fin["universe"] == "outputs/fy_rehearsal/fy/universe/2026-12-14.csv", fin
    assert not (w.root / "outputs/fy_rehearsal/fy/universe/2026-12-21.csv").exists()
    code, js = _reh_pm(w, repo_ctx)
    assert code == C.DONE and js["status"] == "done", js
    man = json.loads((w.root / f"outputs/fy_rehearsal/fy/runs/{T}_pm.run.json").read_text())
    assert man["inputs"]["universe"]["snapshot"] == "outputs/fy_rehearsal/fy/universe/2026-12-14.csv"
    # a weekday date given by hand maps the same way
    st2, _ = _reh_weekly(w, repo_ctx, date="2026-12-17")
    assert st2["run_id"] == "2026-12-12_weekly", st2


def test_ho1_rehearsal_sealed_run_is_not_called_pushed_and_may_be_rerun(world, monkeypatch):
    """Review HO-1: a rehearsal commits and pushes nothing, so a sealed rehearsal run is reported as "already sealed
    (rehearsal, not pushed)" (quiet), and --rerun may run it again (a new attempt that supersedes it) within the run's
    no-start time. A live run keeps the rule: a clean sealed run is never rerun (test_rerun_refused_after_a_clean_
    seal)."""
    w, mk = world
    repo_ctx = _rehearsal_env(w, monkeypatch)
    _reh_weekly(w, repo_ctx, date="2026-12-12")
    code, js = _reh_pm(w, repo_ctx)
    assert code == C.DONE and js["status"] == "done", js
    code, js = _reh_pm(w, repo_ctx)
    assert code == C.QUIET and js["reason"] == "already sealed (rehearsal, not pushed)", js
    code, js = _reh_pm(w, repo_ctx, extra=("--rerun", "rehearsal again"))
    assert code == C.DONE and js["status"] == "done" and js["run_id"] == f"{T}_pm_r1", js
    man = json.loads((w.root / f"outputs/fy_rehearsal/fy/runs/{T}_pm_r1.run.json").read_text())
    assert man["identity"]["rerun_of"] == f"{T}_pm" and man["identity"]["rerun_reason"] == "rehearsal again"
    # the no-start time still binds a rehearsal
    late = C.iso(C.at_ny(T, "15:40"))
    code, js, _ = _cli(["pm", "start", "--rehearsal", "--date", T, "--now", late, "--rerun", "too late"])
    assert code == C.LATE, js


def test_ho5_refused_score_phase_has_its_own_ops_row_and_the_message_is_replied(world, monkeypatch):
    """Review HO-5: when the O1 gate refuses the am's score phase, the am is already sealed and published (its ops row:
    exit 0, phase publish); the refusal gets its own ops row (exit 20, phase score), finish's result carries the
    message_path, and the am prompt replies the sealed message before it stops (step 3)."""
    w, mk = world
    _live_params(w)
    monkeypatch.delitem(C.cfg(), "o1", raising=False)
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    w.write_tree(T, params=False)
    T2 = "2026-12-21"
    f = W.am(w, mk, T2)["finish"]
    assert f["exit"] == C.STOP and f["message_path"] == f"outputs/fy/runs/{T2}_am.msg.txt", f
    rows = _ops_rows(w, f"{T2}_am")
    assert list(zip(rows["exit_code"], rows["phase_reached"])) == [("0", "publish"), ("20", "score")], rows
    assert "O1" in rows.iloc[-1]["note"] and rows.iloc[-1]["sealed_utc"] == f["sealed_utc"]
    step3 = (C.CODE / "fyl_prompts" / "am.md").read_text().split("\n3. ")[1].split("\n4. ")[0]
    assert "Exit 20 with a `message_path`" in step3 and "steps 5 and 6" in step3, step3


def test_ho6_basis_missing_reaches_the_operator(world, monkeypatch):
    """Review HO-6: funds without both Robinhood bases (A1 P8: never silent) are named in the score command's printed
    JSON and at the top of am finish's result (tickers and reasons only)."""
    import io

    import fyl_ctl as CTL
    import fyl_score
    w, mk = world
    _live_params(w)
    assert W.am(w, mk, T)["finish"]["exit"] == C.DONE
    saves = list((w.root / f"data/raw/letf/live/rh/{T}/{T}_am").glob("S*_get_equity_historicals*"))
    assert saves
    for p in saves:                                                   # the split saves lost
        p.unlink()
    buf = io.StringIO()
    code = CTL.main(["score"], ctx=mk(et("2026-12-21", "06:50")), out=buf)
    js = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert code == C.DONE and js.get("basis_missing"), js
    assert set(js["basis_missing"].values()) == {"no split bars"}, js
    orig = fyl_score.run

    def run(ctx, through=None, run_id=""):
        return {**orig(ctx, through=through, run_id=run_id), "basis_missing": {"TQQQ": "no split bars"}}
    monkeypatch.setattr(fyl_score, "run", run)
    w.write_tree(T, params=False)
    f = W.am(w, mk, "2026-12-21")["finish"]
    assert f["exit"] == C.DONE and f["basis_missing"] == {"TQQQ": "no split bars"}, f


# --------------------------------------------------------------------------- review of A1, round 2

def test_ho7_other_streams_do_not_stop_a_run_its_own_thread_does(world):
    """Review HO-7 (A1 round 2), end to end. The am's own thread uses a non-allowlisted Robinhood tool between its
    plan and finish: exit 20 at phase save, nothing sealed. In the pm's stretch a workflow agent of the same session
    and an agent the session started before the plan use such tools: the pm seals; their calls are listed in the
    save report (outside_run, under data/raw) and in no committed file."""
    w, mk = world
    search = "mcp__Robinhood__search"
    with pytest.raises(C.FylStop) as e:
        W.am(w, mk, T, extra_tools=[(search, {"query": "synthetic"})])
    assert e.value.code == C.STOP and search in e.value.reason, e.value.reason
    pending = C.read_jsonl(w.root / f"data/raw/letf/live/runs/{T}_am/ops_pending.jsonl")
    assert [(r["command"], r["exit_code"], r["phase_reached"]) for r in pending][-1] == ("finish", C.STOP, "save")
    assert not (w.root / f"outputs/fy/runs/{T}_am.csv").exists()
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    sess, tres = w.project() / "sess-0000", w.project() / "sess-0000" / "tool-results"
    early = W.write_records(w.transcript(), [("Agent", {"description": "d", "prompt": "p"},
                                              {"__raw__": "Async agent launched successfully."}, None)],
                            t0 - pd.Timedelta(minutes=20), tres)[0]
    ctx = mk(t0)
    s = RUN.start(ctx, "pm", T)
    assert s["exit"] == C.DONE and s["status"] == "go", s
    tr = w.answer_plan(ctx, s["run_id"], now=t0 + pd.Timedelta(minutes=2))
    t1 = t0 + pd.Timedelta(minutes=2, seconds=30)
    for rel, meta in (("subagents/workflows/wf_other/agent-w1", {"agentType": "workflow-subagent"}),
                      ("subagents/agent-bg1", {"agentType": "general-purpose", "toolUseId": early})):
        p = sess / f"{rel}.jsonl"
        W.write_records(p, [(search, {"query": "synthetic"}, {"__raw__": "{}"}, None)], t1, tres)
        p.with_name(p.name.replace(".jsonl", ".meta.json")).write_text(json.dumps(meta))
    ctx.now = C.Clock(start=t0 + pd.Timedelta(minutes=3))
    f = RUN.finish(ctx, "pm", T, tr)
    assert f["exit"] == C.DONE and f["status"] == "done", f
    rep = json.loads((ctx.run_dir(f["run_id"]) / "save_report.json").read_text())
    assert [x["tool"] for x in rep["outside_run"]] == [search, search], rep["outside_run"]
    assert rep["run_files"] == 1 and rep["mismatched"] == [], rep
    pm_files = list((w.root / "outputs/fy/runs").glob(f"{f['run_id']}.*"))
    assert pm_files and not any(search in p.read_text(errors="replace") for p in pm_files if p.suffix != ".gz")
    assert not any(search in str(n) for n in _ops_rows(w, f["run_id"])["note"])      # only the am's stop names it
