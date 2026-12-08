"""Tests of research/v3/read_companions.py (addendum A3's reported-only companion lines).

Synthetic fixtures only (in memory or under tmp_path): no test reads data/, a prospective file or a live
output, and post mode is driven with a synthetic results file and a synthetic State, never the read.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RC = _load("read_companions", "research/v3/read_companions.py")
N_BOOT = 12          # small resample count: the tests check the plumbing, not the intervals


# ----------------------------------------------------------------------------- synthetic samples

def _state(start, T, episodes, seed, sample_start=None, N=70):
    """A synthetic sample on a business-day calendar: N names (more than rules_h2's 67 so shock days exist),
    M_pct with acute episodes, q_next with day and name effects, y drawn from the previous q_next."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, periods=T)
    names = [f"N{j:02d}" for j in range(N)]
    tickers = names[1::2] + names[0::2]                 # not alphabetical: the top-5 tie rule sorts by name
    t = np.arange(T)
    mp = 0.55 + 0.45 * np.sin(t / 9.0) + rng.normal(0, 0.2, T)
    starts = [int(cal.searchsorted(pd.Timestamp(d))) for d, _, _ in episodes]
    for i, (_, length, height) in zip(starts, episodes):
        mp[i:i + length] += height
    mp = np.clip(mp, -1.0, 6.0)
    mp[:25] = np.nan
    M = np.nan_to_num(mp, nan=0.4) + rng.normal(0, 0.05, T)
    lq = ((-3.3 + 0.35 * np.nan_to_num(mp, nan=0.5) + rng.normal(0, 0.3, T))[:, None]
          + rng.normal(0, 0.5, N)[None, :] + rng.normal(0, 0.4, (T, N)))
    q_next = 1 / (1 + np.exp(-lq))
    qa = np.vstack([np.full((1, N), 0.03), q_next[:-1]])
    y = (rng.random((T, N)) < qa).astype(float)
    for i in starts:                                    # a shock day and a severe day per episode
        if i + 1 < T:
            y[i + 1, rng.choice(N, 25, replace=False)] = 1.0
        if i + 2 < T:
            y[i + 2, rng.choice(N, 36, replace=False)] = 1.0
    gone = rng.random((T, N)) < 0.004
    gone[:40, 3] = True
    q_next[gone] = np.nan
    y[gone] = np.nan
    prev = pd.DataFrame(np.nan_to_num(y)).shift(1).ewm(alpha=0.06).mean().to_numpy()
    ewma_abs = 0.01 + 0.8 * prev
    ewma_abs[:5] = np.nan
    ewma_sq = 0.003 + 0.9 * ewma_abs
    R = rng.normal(0, 0.012, T) * (1 + 0.25 * np.nan_to_num(mp, nan=0.5))
    vxn = pd.Series(20 + 3 * np.nan_to_num(mp, nan=0.5) + rng.normal(0, 1.5, T), index=cal).drop(cal[[30, 77]])
    first_m = pd.Timestamp(cal[np.flatnonzero(np.isfinite(mp))[0]])
    ss = first_m if sample_start is None else pd.Timestamp(sample_start)
    mask = np.ones(T, bool) if sample_start is None else np.asarray(cal >= ss)
    return RC.State(calendar=cal, tickers=tickers, universe=list(tickers), q_next=q_next, y=y, ewma_abs=ewma_abs,
                    ewma_sq=ewma_sq, M=M, M_pct=mp, R=R, vxn=vxn, usable=~gone, mask=mask, clim=0.03,
                    vxn_threshold=24.67, alert_threshold=2.0, sample_start=ss)


def _history(st):
    """forecast.history's layout from a synthetic in-sample State."""
    m = np.isfinite(st.M_pct)
    qa = RC._aligned_q(st.q_next)
    have = np.isfinite(st.y)
    pred = np.where(have & np.isfinite(qa), qa, 0.0).sum(axis=1)
    real = np.where(have, st.y, 0.0).sum(axis=1)
    keep = np.arange(len(st.calendar)) >= 1
    return RC.History(st.M_pct[m], pd.DatetimeIndex(st.calendar[m]), pred[keep], real[keep],
                      pd.DatetimeIndex(st.calendar[keep]), -1.0)


INSAMPLE_EPISODES = [("2025-08-11", 4, 2.3), ("2025-12-01", 4, 2.2), ("2026-03-16", 5, 2.4), ("2026-08-03", 4, 2.2)]
POST_EPISODES = [("2026-04-06", 4, 2.3), ("2026-11-19", 6, 2.3), ("2027-01-11", 4, 2.4), ("2027-02-22", 3, 2.2)]


def _insample():
    st = _state("2025-06-02", 380, INSAMPLE_EPISODES, seed=1)
    assert st.calendar[-1] <= RC.CUTOFF
    return RC.Insample(state=st, hist=_history(st), files={"synthetic": {"sha256": "0" * 64}},
                       dev_slope=-0.0048, checks={"synthetic": True})


@pytest.fixture(scope="module")
def ins():
    return _insample()


@pytest.fixture(scope="module")
def ref_doc(ins):
    return RC.reference_document(ins, n_boot=N_BOOT, cross=False)


def _read_for(st):
    """A results file in prospective_results.json's layout whose registered numbers are this State's, and the
    State's recomputed statistics (as read_state would set them)."""
    reg = RC.registered_from_arrays(st)
    d5 = {"rho": 0.5, "lo": 0.4, "hi": 0.6}
    read = {"v3": {"days": reg["days"], "first_day": reg["first_day"], "last_day": reg["last_day"],
                   "tail_forecast": reg["tail_forecast"], "forward_returns_20d": reg["forward_returns_20d"],
                   "alerts": reg["alerts"],
                   "thermometer": {"share_3sigma_loss_days_Z_ge_1.5": 0.97,
                                   "share_panic_readings_without_2sigma_dip_in_5d": 0.02},
                   "vxn": {"M": {"d5_spearman": d5}, "H1b_d5_spearman_v2M_minus_v1legacy": {"lo": 0.01, "hi": 0.2}}},
            "v2_frozen": {"tail_forecast": {"bss_vs_climatology": 0.01, "calibration": {"slope": 0.9}},
                          "vxn": {"M": {"d5_spearman": d5}}},
            "H1b_v3_minus_v2": {"diff": 0.02, "lo": -0.01, "hi": 0.05},
            "P_H1": {"d5_spearman_ci975": {"lo": 0.35, "hi": 0.6}, "pass": True},
            "P_H1b_v3_minus_v1": {"lo": 0.01, "hi": 0.2},
            "P_H2_detail": {"loo_slope_min": 0.8, "loo_slope_max": 1.1, "within_between": reg["within_between"]},
            "H4_recursive": reg["har_recursive"],
            "P_F5_challenger": {"gain_per_obs": 0.001, "p_one_sided": 0.2, "market_condition_met": True,
                                "claim_F5_better": False},
            "frozen_v3_sha256": "f" * 64, "data_manifest_sha256": {"dev": "a", "holdout": "b", "prospective": "c"}}
    read = json.loads(json.dumps(read, default=float))
    st.statistics = {k: copy.deepcopy(read[k]) for k in RC.V3_STATISTICS}
    return read


@pytest.fixture()
def post_setup(tmp_path, ref_doc, ins, monkeypatch):
    """A synthetic read: results file under tmp_path/outputs/prospective, a reference file written by
    reference mode on the synthetic in-sample sample, and the post State."""
    monkeypatch.setattr(RC, "PROSPECTIVE_DIR", tmp_path / "outputs" / "prospective")
    st = _state("2026-02-02", 300, POST_EPISODES, seed=2, sample_start="2026-11-24")
    read = _read_for(st)
    results = tmp_path / "outputs" / "prospective" / "prospective_results.json"
    results.parent.mkdir(parents=True)
    results.write_text(json.dumps(read, indent=2, default=float) + "\n")
    reference = RC.write_json(ref_doc, tmp_path / "read_companions_reference.json")
    out = tmp_path / "outputs" / "v3" / "read_companions_post.json"
    return {"st": st, "read": read, "results": results, "reference": reference, "out": out, "hist": ins.hist}


def _post(s, **kw):
    args = dict(results_path=s["results"], reference_path=s["reference"], out_first=s["out"], state=s["st"],
                hist=s["hist"], n_boot=N_BOOT)
    args.update(kw)
    return RC.run_post(**args)


# ----------------------------------------------------------------------------- post mode refuses

def test_post_refuses_without_the_results_file(tmp_path, post_setup):
    missing = tmp_path / "outputs" / "prospective" / "missing.json"
    with pytest.raises(RC.Refused, match="does not exist"):
        _post(post_setup, results_path=missing)
    assert not post_setup["out"].exists()


def test_post_command_exits_2_without_the_results_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RC, "PROSPECTIVE_DIR", tmp_path / "outputs" / "prospective")
    monkeypatch.setattr(RC, "RESULTS", tmp_path / "outputs" / "prospective" / "prospective_results.json")
    monkeypatch.setattr(RC, "REFERENCE", tmp_path / "ref.json")
    monkeypatch.setattr(RC, "POST_OUT", tmp_path / "post.json")
    assert RC.main(["post"]) == 2
    assert "refused" in capsys.readouterr().err
    assert not (tmp_path / "post.json").exists()


def test_post_refuses_when_the_recomputed_statistics_differ(post_setup):
    read = copy.deepcopy(post_setup["read"])
    read["v3"]["tail_forecast"]["calibration"]["slope"] *= 1 + 1e-9
    post_setup["results"].write_text(json.dumps(read, indent=2))
    with pytest.raises(RC.Refused, match="recomputed on the read's inputs are not the read's"):
        _post(post_setup)
    assert not post_setup["out"].exists()


@pytest.mark.parametrize("path", [("tail_forecast", "bss_vs_climatology"), ("tail_forecast", "calibration", "slope"),
                                  ("tail_forecast", "bss_vs_ewma_abs"), ("forward_returns_20d", "slope_per_M")])
def test_post_refuses_when_the_companion_arrays_do_not_give_the_read(post_setup, path):
    # the read and its recomputed statistics agree, but the companion's own arrays give other numbers
    read = copy.deepcopy(post_setup["read"])
    node = read["v3"]
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = node[path[-1]] * (1 + 1e-9) + 1e-12
    post_setup["results"].write_text(json.dumps(read, indent=2))
    post_setup["st"].statistics = {k: copy.deepcopy(read[k]) for k in RC.V3_STATISTICS}
    with pytest.raises(RC.Refused, match="do not give the read's numbers"):
        _post(post_setup)
    assert not post_setup["out"].exists()


def test_post_refuses_a_cw_t_the_companion_cannot_reproduce(post_setup):
    read = copy.deepcopy(post_setup["read"])
    read["H4_recursive"]["clark_west_t"] += 1e-6
    post_setup["results"].write_text(json.dumps(read, indent=2))
    post_setup["st"].statistics = {k: copy.deepcopy(read[k]) for k in RC.V3_STATISTICS}
    with pytest.raises(RC.Refused):
        _post(post_setup)
    assert not post_setup["out"].exists()


def test_post_refuses_a_reference_another_version_wrote(post_setup, ref_doc):
    bad = copy.deepcopy(ref_doc)
    bad["code_sha256"]["read_companions.py"] = "0" * 64
    RC.write_json(bad, post_setup["reference"])
    with pytest.raises(RC.Refused, match="not written by this version"):
        _post(post_setup)


@pytest.mark.parametrize("text", ['{"v3": {"days": 4', "", "[1, 2]", "\xff\xfe"])
def test_post_refuses_an_unreadable_results_file(post_setup, text):
    post_setup["results"].write_bytes(text.encode("latin-1"))
    with pytest.raises(RC.Refused, match="the read's results"):
        _post(post_setup)
    assert not post_setup["out"].exists()


def test_post_refuses_a_truncated_reference_file(post_setup):
    post_setup["reference"].write_text(post_setup["reference"].read_text()[:200])
    with pytest.raises(RC.Refused, match="the reference file"):
        _post(post_setup)
    assert not post_setup["out"].exists()


def test_exit_statuses_are_distinct(tmp_path, monkeypatch, capsys):
    # 2: refused (here a truncated results file, which used to escape as an uncaught JSONDecodeError, exit 1)
    monkeypatch.setattr(RC, "PROSPECTIVE_DIR", tmp_path / "outputs" / "prospective")
    monkeypatch.setattr(RC, "RESULTS", tmp_path / "outputs" / "prospective" / "prospective_results.json")
    monkeypatch.setattr(RC, "POST_OUT", tmp_path / "post.json")
    RC.RESULTS.parent.mkdir(parents=True)
    RC.RESULTS.write_text('{"v3": ')
    assert RC.main(["post"]) == 2 and "not readable JSON" in capsys.readouterr().err
    # 3: any other error, with a traceback; nothing written
    def boom(**kw):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(RC, "run_post", boom)
    assert RC.main(["post"]) == 3
    err = capsys.readouterr().err
    assert "Traceback" in err and "synthetic failure" in err and "exit 3" in err
    assert not (tmp_path / "post.json").exists()
    # 1 only when --check finds a difference; 0 when identical
    monkeypatch.setattr(RC, "insample_inputs", lambda: None)
    monkeypatch.setattr(RC, "reference_document", lambda ins: {"mode": "reference", "x": 1.0})
    monkeypatch.setattr(RC, "REFERENCE", tmp_path / "reference.json")
    RC.REFERENCE.write_text(RC.dumps({"mode": "reference", "x": 2.0}))
    assert RC.main(["reference", "--check"]) == 1
    RC.REFERENCE.write_text(RC.dumps({"mode": "reference", "x": 1.0}))
    assert RC.main(["reference", "--check"]) == 0


def test_post_never_writes_under_outputs_prospective(post_setup):
    with pytest.raises(RC.Refused, match="never writes"):
        _post(post_setup, out_first=RC.PROSPECTIVE_DIR / "read_companions_post.json")
    for p in (RC.PROSPECTIVE_DIR / "x.json", RC.PROSPECTIVE_DIR / "sub" / "y.json",
              post_setup["out"].parent / "RUNLOG.md"):
        with pytest.raises(RC.Refused):
            RC.write_text(p, "{}")
        assert not p.exists()


# ----------------------------------------------------------------------------- post mode writes once

def test_post_within_tolerance_writes_its_file_once(post_setup):
    read = copy.deepcopy(post_setup["read"])
    read["v3"]["tail_forecast"]["calibration"]["slope"] *= 1 + 1e-14          # inside 1e-12
    post_setup["results"].write_text(json.dumps(read, indent=2))
    out = _post(post_setup)
    assert out == post_setup["out"]
    text = out.read_text()
    doc = json.loads(text)
    assert text == RC.dumps(doc) and text.endswith("\n")
    assert set(doc) == {"about", "mode", "code_sha256", "reference", "read", "reproduces_the_read", "monte_carlo",
                        "post", "verdicts", "beside_reference", "rerun_reason", "earlier_outputs"}
    assert doc["mode"] == "post"
    assert set(doc["post"]) == {"sample", "p_h2_dependence", "f6_lines", "p_h2b", "p_h6", "products",
                                "universe_completeness", "p_h4", "p_h5"}
    assert doc["post"]["sample"]["first_target"] >= "2026-11-24"
    assert doc["reproduces_the_read"]["tolerance"] == 1e-12
    dep = doc["post"]["p_h2_dependence"]
    assert dep["clustered"]["block_5"]["clusters"] < dep["clustered"]["day"]["clusters"]
    assert set(dep["stationary_bootstrap"]) == {"label", "block_20", "block_60"}
    assert "descriptive" in dep["stationary_bootstrap"]["label"]
    assert set(dep["leave_one_block_out"]) == {"block_5", "block_10", "block_20"}
    assert "unable to validate" in doc["post"]["products"]["label"]
    assert set(doc["verdicts"]["rows"]) >= {"P-H1", "P-H2", "P-H2b", "P-H4", "P-H5", "P-H6", "P-F5"}
    assert doc["post"]["p_h5"]["coupled_null_p"] is None
    assert "pre_sample_episode_reaching_the_sample" in dep["counts"]
    infl = doc["post"]["p_h4"]["episode_influence"]
    assert {"episodes", "top_episode", "outside_every_episode", "rule", "label"} <= set(infl)
    fill = doc["post"]["universe_completeness"]["archive_filled_sensitivity"]
    assert fill["computed"] is False and "a test" in fill["why"]          # a synthetic State: the pull is not read
    # a second run needs a reason, writes _r2 and records the first file; the lines are the same
    with pytest.raises(RC.Refused, match="runs once"):
        _post(post_setup)
    out2 = _post(post_setup, rerun_reason="test rerun")
    assert out2.name == "read_companions_post_r2.json"
    doc2 = json.loads(out2.read_text())
    assert doc2["earlier_outputs"] == [{"file": out.name, "sha256": RC.sha256(out)}]
    assert doc2["post"] == doc["post"]


def test_post_writes_a_nan_p_h3_share_as_no_case(post_setup):
    read = copy.deepcopy(post_setup["read"])
    read["v3"]["thermometer"]["share_3sigma_loss_days_Z_ge_1.5"] = float("nan")
    post_setup["results"].write_text(json.dumps(read, indent=2, default=float) + "\n")     # writes NaN
    assert "NaN" in post_setup["results"].read_text()
    post_setup["st"].statistics = {k: copy.deepcopy(read[k]) for k in RC.V3_STATISTICS}
    v = json.loads(_post(post_setup).read_text())["verdicts"]
    assert v["rows"]["P-H3"]["share"] is None and v["rows"]["P-H3"]["pass"] is None and "note" in v["rows"]["P-H3"]
    assert [val for k, val in v["mapping"].items() if k.startswith("v3 validated")] == [None]


# ----------------------------------------------------------------------------- the P-H2 episode at the seam

def _seam_ref(*episodes):
    return {"insample": {"p_h2_dependence": {"counts": {"episode_list": [
        {"first_shock_day": f, "last_shock_day": l_, "span_end": e} for f, l_, e in episodes]}}}}


def test_pre_sample_episode_reaching_the_sample():
    cal = pd.bdate_range("2026-10-01", "2027-01-29").drop(pd.Timestamp("2026-11-26"))      # Thanksgiving
    out = RC.pre_sample_episode(_seam_ref(("2026-11-05", "2026-11-05", "2026-11-12"),
                                          ("2026-11-20", "2026-11-20", "2026-11-23")), cal)
    assert out["episode"] == {"first_shock_day": "2026-11-20", "last_shock_day": "2026-11-20",
                              "span_end_in_the_reference": "2026-11-23"}
    # 11-20 + 5 positions: 11-23, 11-24, 11-25, 11-27, 11-30
    assert out["sample_sessions_inside_its_uncut_span"] == ["2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30"]
    assert out["carried_into_the_sample"] is False and out["note"].startswith("not carried in")
    none = RC.pre_sample_episode(_seam_ref(("2026-11-05", "2026-11-05", "2026-11-12")), cal)
    assert none["episode"] is None and "reaches past" in none["note"]
    assert RC.pre_sample_episode(_seam_ref(), cal)["episode"] is None
    assert RC.pre_sample_episode({}, cal)["episode"] is None
    # 11-16 + 5 positions ends on 11-23: no sample session inside
    assert RC.pre_sample_episode(_seam_ref(("2026-11-16", "2026-11-16", "2026-11-23")), cal)["episode"] is None
    # 11-17 + 5 positions reaches 11-24 only
    assert RC.pre_sample_episode(_seam_ref(("2026-11-17", "2026-11-17", "2026-11-23")), cal)[
        "sample_sessions_inside_its_uncut_span"] == ["2026-11-24"]


# ----------------------------------------------------------------------------- P-H4's episode influence

def _h4_state(T=160, alerts=(40, 43, 90, 91, 92, 150), start=60):
    cal = pd.bdate_range("2026-06-01", periods=T)
    mp = np.full(T, 0.5)
    mp[list(alerts)] = 2.4
    z = np.zeros((T, 1))
    return RC.State(calendar=cal, tickers=["A"], universe=["A"], q_next=z, y=z, ewma_abs=z, ewma_sq=z, M=mp,
                    M_pct=mp, R=np.zeros(T), vxn=pd.Series(20.0, index=cal), usable=z > -1,
                    mask=np.arange(T) >= start, clim=0.03, vxn_threshold=24.67, alert_threshold=2.0,
                    sample_start=cal[start])


def test_p_h4_episode_influence_rows_shares_and_leave_outs():
    st = _h4_state()
    rows = np.arange(30, 155)                          # scored origins (calendar positions)
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1, len(rows))
    a = y + rng.normal(0, 0.5, len(rows))
    b = y + rng.normal(0, 0.4, len(rows))
    out = RC.p_h4_episode_influence(st, rows, y, a, b)
    f = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    eps = out["episodes"]
    # alert episodes: [40, 43], [90, 91, 92], [150]; rows from 5 before the first alert day to 5 after the last
    assert [(e["first_alert_day"], e["last_alert_day"]) for e in eps] == [
        (RC._ds(st.calendar, 40), RC._ds(st.calendar, 43)), (RC._ds(st.calendar, 90), RC._ds(st.calendar, 92)),
        (RC._ds(st.calendar, 150), RC._ds(st.calendar, 150))]
    spans = [(35, 48), (85, 97), (145, 154)]            # the last is cut by the scored rows (to 154)
    covered = np.zeros(len(rows), bool)
    for e, (lo, hi) in zip(eps, spans):
        m = (rows >= lo) & (rows <= hi)
        covered |= m
        assert e["rows"] == m.sum() and e["first_row"] == RC._ds(st.calendar, lo)
        assert e["differential_sum"] == pytest.approx(f[m].sum(), rel=1e-12)
        cw = RC.stats.clark_west(y[~m], a[~m], b[~m], horizon=5)
        assert e["without"]["clark_west_t_bartlett4"] == pytest.approx(cw["t"], rel=1e-12)
        assert e["without"]["t_rectangular4"] == pytest.approx(RC.cw_rect(f[~m], 4)[0], rel=1e-12)
        if f.sum() > 0:
            assert e["share_of_cw_numerator"] == pytest.approx(f[m].sum() / f.sum(), rel=1e-12)
    assert [e["counted_in_p_h6"] for e in eps] == [False, True, True]      # the first starts before sample_start
    top = max(eps, key=lambda e: e["differential_sum"])
    assert out["top_episode"]["first_alert_day"] == top["first_alert_day"]
    cw_out = RC.stats.clark_west(y[~covered], a[~covered], b[~covered], horizon=5)
    assert out["outside_every_episode"]["clark_west_t_bartlett4"] == pytest.approx(cw_out["t"], rel=1e-12)
    assert out["outside_every_episode"]["rows"] == int((~covered).sum())
    assert out["all_rows"]["differential_sum"] == pytest.approx(f.sum(), rel=1e-12)
    # too few rows left: no t
    few = RC.p_h4_episode_influence(st, rows[:16], y[:16], a[:16], b[:16])
    assert few["episodes"][0]["without"]["clark_west_t_bartlett4"] is None
    # no episode touches the rows
    none = RC.p_h4_episode_influence(st, np.arange(100, 140), y[:40], a[:40], b[:40])
    assert none["episodes"] == [] and none["top_episode"] is None


def test_p_h4_lines_carry_the_influence_line(ins):
    st = ins.state
    out = RC.p_h4_lines(st)
    infl = out["episode_influence"]
    assert infl["all_rows"]["rows"] == out["n"]
    assert 0 < len(infl["episodes"]) <= len(RC.alert_episodes(st.M_pct))
    assert all(e["rows"] > 0 for e in infl["episodes"]) and "F1(3)" in infl["label"]


# ----------------------------------------------------------------------------- gap 3: the archive-filled sensitivity

def _panel_of(base):
    """A synthetic stand-in for panel_from_pull: the calendar is base's pre-sample rows plus every sample date
    with a usable bar in the long frame (as data.to_panel keeps dates), prices from the long frame."""
    def build(long):
        d = pd.to_datetime(long["date"])
        start = pd.Timestamp("2026-11-24")
        past = base.calendar[base.calendar < start]
        usable = np.all([np.isfinite(long[f].to_numpy(float)) & (long[f].to_numpy(float) > 0)
                         for f in ("adj_close", "close", "low")], axis=0)
        dates = past.union(pd.DatetimeIndex(sorted(d[(d >= start).to_numpy() & usable].unique())))
        col = {t: j for j, t in enumerate(base.tickers)}
        arr = np.full((len(dates), len(base.tickers)), np.nan)
        i = dates.get_indexer(d)
        j = np.array([col[t] for t in long["ticker"]])
        ok = i >= 0
        arr[i[ok], j[ok]] = long["close"].to_numpy(float)[ok]
        for r, dd in enumerate(dates):                 # pre-sample bars: base's
            if dd < start:
                arr[r] = np.where(base.usable[base.calendar.get_loc(dd)], 1.0, np.nan)
        return RC.SimpleNamespace(dates=dates, tickers=list(base.tickers), adj_close=arr, close=arr.copy(),
                                  low=arr.copy())
    return build


def _state_of(truth):
    """A synthetic stand-in for point_state: the truth's arrays, with q_next and y missing where the panel has no
    usable bar."""
    def build(panel, spec3, vxn, mask_from=None, sample_start=None):
        if not pd.DatetimeIndex(panel.dates).equals(truth.calendar):
            raise AssertionError("panel calendar")
        u = RC._usable(panel)
        q, y = truth.q_next.copy(), truth.y.copy()
        q[~u], y[~u] = np.nan, np.nan
        return RC.replace(truth, q_next=q, y=y, usable=u, statistics=None), None, None
    return build


def _long(st, keep):
    """Long rows (date, ticker, prices) for the cells ``keep`` from 2026-11-02 on."""
    rows = [(st.calendar[i], st.tickers[j], 10.0 + j) for i, j in zip(*np.nonzero(keep))
            if st.calendar[i] >= pd.Timestamp("2026-11-02")]
    df = pd.DataFrame(rows, columns=["date", "ticker", "close"])
    return df.assign(adj_close=df["close"], low=df["close"] * 0.99)


@pytest.fixture()
def fill_setup():
    truth = _state("2026-02-02", 300, POST_EPISODES, seed=2, sample_start="2026-11-24")
    j0 = 5
    gone = np.zeros_like(truth.usable)
    gone[truth.calendar >= pd.Timestamp("2026-11-24"), j0] = True               # the name the pull lacks
    pull = _long(truth, truth.usable & ~gone)
    panel_of, state_of = _panel_of(truth), _state_of(truth)
    read_st = state_of(panel_of(pull), None, truth.vxn)[0]
    extra = pd.Timestamp("2026-12-05")                                           # a Saturday: no session
    arch = pd.concat([_long(truth, truth.usable & gone),
                      pd.DataFrame({"date": [extra], "ticker": [truth.tickers[0]], "close": [10.0],
                                    "adj_close": [10.0], "low": [9.9]})], ignore_index=True)

    def merge(p):
        return (pd.concat([p, arch], ignore_index=True),
                {"from_archive": {truth.tickers[j0]: "absent from the pull"},
                 "archive_only_sessions": [str(extra.date())]})
    return {"truth": truth, "j0": j0, "gone": gone, "pull": pull, "read_st": read_st, "merge": merge,
            "panel_of": panel_of, "state_of": state_of}


def _fill(s, **kw):
    args = dict(spec3={}, pull=s["pull"], merge=s["merge"], panel_of=s["panel_of"], state_of=s["state_of"])
    args.update(kw)
    return RC.archive_fill_sensitivity(s["read_st"], **args)


def test_archive_fill_sensitivity_fills_a_dropped_name(fill_setup):
    s = fill_setup
    out = _fill(s)
    assert out["computed"] is True and "no verdict" in out["label"]
    name = s["truth"].tickers[s["j0"]]
    assert out["names_from_the_archive"] == {name: "absent from the pull"}
    assert out["archive_only_sessions_left_out"] == ["2026-12-05"]       # left out: the calendar stays the read's
    n_added = int((s["truth"].usable & s["gone"]).sum())
    assert out["sample_bars_by_name"] == {name: {"bars_added": n_added, "bars_removed": 0, "bars_changed": 0}}
    want_read = RC._p_h2_numbers(RC.registered_from_arrays(s["read_st"]))
    want_filled = RC._p_h2_numbers(RC.registered_from_arrays(s["state_of"](
        s["panel_of"](_long(s["truth"], s["truth"].usable)), None, None)[0]))
    assert out["read"] == want_read and out["archive_filled"] == want_filled
    assert out["archive_filled"]["scored_stock_days"] > out["read"]["scored_stock_days"]
    assert out["difference"]["pooled_slope"] == pytest.approx(want_filled["pooled_slope"] - want_read["pooled_slope"])


def test_archive_fill_sensitivity_lists_only_sessions_the_archive_holds(fill_setup):
    s = fill_setup
    empty = pd.DataFrame({"date": [pd.Timestamp("2026-12-12")], "ticker": [s["truth"].tickers[1]],
                          "close": [np.nan], "adj_close": [np.nan], "low": [np.nan]})    # an empty vendor row
    out = _fill(s, pull=pd.concat([s["pull"], empty], ignore_index=True))
    assert out["computed"] is True
    assert out["archive_only_sessions_left_out"] == ["2026-12-05"]       # the pull's empty row is not listed


def test_archive_fill_sensitivity_says_why_it_was_not_computed(fill_setup):
    s = fill_setup
    no_archive = _fill(s, merge=lambda p: None)
    assert no_archive["computed"] is False and "no live archive" in no_archive["why"]
    nothing = _fill(s, merge=lambda p: (p, {"from_archive": {}}))
    assert nothing["computed"] is True and nothing["names_from_the_archive"] == {}
    assert nothing["archive_filled"] == nothing["read"] and set(nothing["difference"].values()) == {0}

    def off_state(panel, spec3, vxn, mask_from=None, sample_start=None):      # a rebuild that misses the read
        st, _, _ = s["state_of"](panel, spec3, vxn)
        y = st.y.copy()
        i = int(np.searchsorted(st.calendar, pd.Timestamp("2026-12-01")))
        j = np.flatnonzero(np.isfinite(y[i]))[:3]
        y[i, j] = 1 - y[i, j]                                                 # three stock-days differ
        return RC.replace(st, y=y), None, None
    off = _fill(s, state_of=off_state)
    assert off["computed"] is False and "does not give the read's numbers" in off["why"]

    def boom(p):
        raise RuntimeError("archive unreadable")
    err = _fill(s, merge=boom)
    assert err["computed"] is False and "archive unreadable" in err["why"]
    # the stand-in panel keeps every sample date it is given, so the archive-only Saturday, had it not been left
    # out, would have changed the calendar (as data.to_panel would) and the line would not be computed
    assert "2026-12-05" in set(str(d.date()) for d in s["panel_of"](s["merge"](s["pull"])[0]).dates)


def test_post_writes_the_archive_fill_line(post_setup, fill_setup):
    s = fill_setup
    st = s["read_st"]
    read = _read_for(st)
    post_setup["results"].write_text(json.dumps(read, indent=2, default=float) + "\n")
    post_setup.update(st=st, read=read)
    out = _post(post_setup, archive_fill=lambda state: _fill(dict(s, read_st=state)))
    fill = json.loads(out.read_text())["post"]["universe_completeness"]["archive_filled_sensitivity"]
    assert fill["computed"] is True and fill["names_from_the_archive"]


def test_archive_merge_is_the_live_merge_and_writes_nothing(tmp_path, monkeypatch):
    from fearsignal import archive
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path / "archive")
    dates = pd.bdate_range("2026-11-02", "2026-12-18").drop(pd.Timestamp("2026-11-26"))
    pull = pd.DataFrame([(d, t, p, p, p * 0.99) for d in dates for t, p in (("NVDA", 180.0), ("AMD", 220.0))
                         if not (t == "AMD" and d >= pd.Timestamp("2026-11-24"))],
                        columns=["date", "ticker", "adj_close", "close", "low"])
    assert RC.archive_merge(pull) is None                                   # no live archive here
    (tmp_path / "archive" / "live").mkdir(parents=True)
    pd.DataFrame({"date": dates, "ticker": "AMD", "adj_close": 220.0, "close": 220.0, "low": 217.8}).to_parquet(
        tmp_path / "archive" / "live" / "AMD.parquet", index=False)
    before = sorted(p.name for p in (tmp_path / "archive" / "live").iterdir())
    merged, rep = RC.archive_merge(pull)
    assert set(rep["from_archive"]) == {"AMD"}
    amd = merged[merged["ticker"] == "AMD"]
    assert pd.DatetimeIndex(pd.to_datetime(amd["date"])).equals(dates)        # the sample bars are back
    assert sorted(p.name for p in (tmp_path / "archive" / "live").iterdir()) == before


# ----------------------------------------------------------------------------- reference mode

def test_reference_is_deterministic(ins, ref_doc):
    again = RC.reference_document(ins, n_boot=N_BOOT, cross=False)
    text = RC.dumps(ref_doc)
    assert RC.dumps(again) == text
    assert text.endswith("\n") and text == json.dumps(json.loads(text), sort_keys=True, indent=1) + "\n"
    assert np.array_equal(RC.sb_weights(50, 20, 7), RC.sb_weights(50, 20, 7))


def test_reference_lines_add_up(ref_doc):
    ins_ = ref_doc["insample"]
    for part in ("all_days", "quiet_origin_days", "loud_origin_days"):
        split = ins_["f6_lines"][part]["brier_split"]
        assert abs(split["parts_sum_minus_bss"]) < 1e-12
        assert split["bss_day_level"] + split["bss_within_day"] == pytest.approx(split["bss"], abs=1e-9)
    assert abs(ins_["p_h2b"]["episode_window_decomposition"]["sum_minus_bss"]) < 1e-12
    counts = ins_["p_h2_dependence"]["counts"]
    assert counts["shock_days"] >= counts["severe_days"] >= 1 and counts["episodes"] >= 1
    assert len(ins_["p_h2_dependence"]["leave_one_episode_out"]) == counts["episodes"]
    days = ins_["f6_lines"]["quiet_origin_days"]["days"] + ins_["f6_lines"]["loud_origin_days"]["days"]
    assert days == ins_["f6_lines"]["all_days"]["days"]
    assert ref_doc["constants"]["p_h5_dev_reference_slope"] < 0
    assert ins_["products"]["origins"] > 0


def test_block_of_one_session_is_the_day_clustered_se(ins, monkeypatch):
    st = ins.state
    sc = RC.scored(st)
    cs = RC.RULES.classify_sample(sc.pos, sc.y, last_pos=int(np.flatnonzero(st.mask)[-1]))
    monkeypatch.setattr(RC, "CLUSTER_BLOCKS", (1,))
    out = RC.p_h2_lines(st, sc, {20: RC.sb_weights(len(sc.days), 20, 3)}, cs, 0.05, RC.origin_shock_flags(st))
    b1 = out["clustered"]["block_1"]
    for k in ("se_pooled_slope", "se_within_day_slope", "se_between_day_slope", "se_bss"):
        assert b1[f"{k}_over_day_clustered"] == pytest.approx(1.0, abs=1e-12)
    assert out["pooled_slope_se_day_clustered"] == pytest.approx(out["clustered"]["day"]["se_pooled_slope"], rel=1e-12)


def test_reference_refuses_a_calendar_past_the_cutoff():
    st = _state("2025-09-01", 340, INSAMPLE_EPISODES, seed=3)
    assert st.calendar[-1] > RC.CUTOFF
    with pytest.raises(RC.Refused, match="after 2026-11-23"):
        RC.reference_document(RC.Insample(st, _history(st), {}, -0.0048, {}), n_boot=2, cross=False)


def test_reference_inputs_refuse_rows_after_the_cutoff(tmp_path):
    dates = pd.bdate_range("2026-11-18", "2026-11-24")              # the last row is a sample session
    stock = pd.DataFrame({"date": np.repeat(dates, 2), "ticker": ["A", "B"] * len(dates),
                          "q_next": 0.05, "x": 1.0})
    market = pd.DataFrame({"M_pct": np.linspace(0.5, 1.5, len(dates))}, index=pd.Index(dates, name="date"))
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"m_map": {"z0": -1.0}}))
    stock.to_csv(tmp_path / "stock.csv.gz", index=False)
    market.to_csv(tmp_path / "market.csv")
    with pytest.raises(RC.Refused, match="after 2026-11-23"):
        RC.history(tmp_path / "market.csv", tmp_path / "stock.csv.gz", frozen)
    stock[stock["date"] <= RC.CUTOFF].to_csv(tmp_path / "stock_ok.csv.gz", index=False)
    with pytest.raises(RC.Refused, match="market file"):
        RC.history(tmp_path / "market.csv", tmp_path / "stock_ok.csv.gz", frozen)
    market[market.index <= RC.CUTOFF].to_csv(tmp_path / "market_ok.csv")
    h = RC.history(tmp_path / "market_ok.csv", tmp_path / "stock_ok.csv.gz", frozen)
    assert h.mpct_dates[-1] == RC.CUTOFF and h.m_floor == -1.0
    pd.DataFrame({"observation_date": [str(d.date()) for d in dates], "VXNCLS": 25.0}).to_csv(
        tmp_path / "vxn.csv", index=False)
    with pytest.raises(RC.Refused, match="VXN file"):
        RC.load_vxn(tmp_path / "vxn.csv")
    with pytest.raises(RC.Refused, match="without a date"):
        RC.refuse_after(["2026-11-20", None], "x")


def test_reference_command_exits_2_on_a_late_raw_row(tmp_path, monkeypatch, capsys):
    rows = pd.DataFrame({"date": pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-24"]), "ticker": "A",
                         "adj_close": 1.0, "close": 1.0, "low": 1.0})
    rows.iloc[:2].to_parquet(tmp_path / "dev.parquet")
    rows.to_parquet(tmp_path / "holdout.parquet")
    monkeypatch.setattr(RC, "RAW_INSAMPLE", {"dev": tmp_path / "dev.parquet", "holdout": tmp_path / "holdout.parquet"})
    monkeypatch.setattr(RC, "REFERENCE", tmp_path / "reference.json")
    assert RC.main(["reference"]) == 2
    assert "after 2026-11-23" in capsys.readouterr().err
    assert not (tmp_path / "reference.json").exists()
    assert RC.main(["reference", "--check"]) == 2


# ----------------------------------------------------------------------------- P-H6's episode table

def _p_h6_state():
    cal = pd.bdate_range("2026-10-01", "2027-03-31").drop(pd.Timestamp("2026-11-26"))
    T = len(cal)
    at = cal.get_loc
    mp = np.full(T, 0.5)
    for d in ("2026-11-05",                                                       # a run that ends before the sample
              "2026-11-20", "2026-11-24", "2026-11-27", "2026-12-04",             # a run into the sample
              "2026-12-14",                                                       # 6 sessions after 12-04: new
              "2027-01-20", "2027-01-22", "2027-02-10", "2027-03-24"):
        mp[at(pd.Timestamp(d))] = 2.3
    vx = np.full(T, 20.0)
    for d in ("2026-12-14", "2026-12-15", "2027-01-25", "2027-02-08", "2027-02-09", "2027-02-10"):
        vx[at(pd.Timestamp(d))] = 26.0
    vx[at(pd.Timestamp("2027-03-01")):at(pd.Timestamp("2027-03-24")) + 1] = 26.0    # a VXN run longer than 10
    mask = np.asarray(cal >= pd.Timestamp("2026-11-24"))
    mask[at(pd.Timestamp("2026-12-08"))] = False       # a session without a scored day still counts on the calendar
    z = np.zeros((T, 1))
    return RC.State(calendar=cal, tickers=["A"], universe=["A"], q_next=z, y=z, ewma_abs=z, ewma_sq=z, M=mp,
                    M_pct=mp, R=np.zeros(T), vxn=pd.Series(vx, index=cal), usable=z > -1, mask=mask, clim=0.03,
                    vxn_threshold=24.67, alert_threshold=2.0, sample_start=pd.Timestamp("2026-11-24"))


def test_p_h6_lists_continuing_runs_and_counts_sample_episodes():
    st = _p_h6_state()
    out = RC.p_h6_table(st, read_alerts={"base_rate_vxn_elevated": 0.1})
    listed = out["continuing_runs_listed_not_counted"]
    assert [(r["first_alert_day"], r["last_alert_day"], r["alert_days"], r["alert_days_in_sample"]) for r in listed] \
        == [("2026-11-20", "2026-12-04", 4, 3)]                         # the 11-05 run ended before the sample
    eps = out["episodes"]
    assert [(r["first_alert_day"], r["last_alert_day"]) for r in eps] == [
        ("2026-12-14", "2026-12-14"), ("2027-01-20", "2027-01-22"), ("2027-02-10", "2027-02-10"),
        ("2027-03-24", "2027-03-24")]
    assert [r["first_alert_day_vxn_elevated"] for r in eps] == [True, False, True, True]
    assert [r["lead_lag_sessions"] for r in eps] == [0, 3, -2, -10]
    assert [r["lead_lag_censored"] for r in eps] == [False, False, False, True]
    n, k = out["n_episodes"], out["k_first_alert_days_vxn_elevated"]
    assert (n, k) == (4, 3)
    ok = st.mask & np.isfinite(st.M_pct)
    b = float((st.vxn.reindex(st.calendar).to_numpy() >= 24.67)[ok].mean())
    assert out["base_rate_b"] == pytest.approx(b, rel=1e-15) and b == pytest.approx(24 / ok.sum())
    assert out["p_bin_n_b_ge_k"] == pytest.approx(float(sst.binom.sf(2, 4, b)), rel=1e-12)
    ci = sst.binomtest(3, 4).proportion_ci(confidence_level=0.95, method="exact")
    assert out["clopper_pearson_95_two_sided"] == pytest.approx([ci.low, ci.high], abs=1e-9)
    assert out["clopper_pearson_95_one_sided_lower"] == pytest.approx(float(sst.beta.ppf(0.05, 3, 2)), abs=1e-12)
    assert "clopper_pearson_95" not in out and "two-sided" in out["clopper_pearson_definition"]
    assert out["alert_days_in_sample"] == 8 and out["alert_day_precision"] == pytest.approx(3 / 8)
    assert out["registered_alerts_block_from_the_read"] == {"base_rate_vxn_elevated": 0.1}


def test_lead_lag_walks_to_the_vxn_run_start():
    vx = np.array([30, 20, 30, 30, np.nan, 30, 30, 20, 20, 20, 30], float)
    assert RC.lead_lag(vx, 24.67, 6, w=10) == {"lead_lag_sessions": -1, "lead_lag_censored": False}   # nan breaks
    assert RC.lead_lag(vx, 24.67, 3, w=10) == {"lead_lag_sessions": -1, "lead_lag_censored": False}
    assert RC.lead_lag(vx, 24.67, 3, w=1) == {"lead_lag_sessions": -1, "lead_lag_censored": False}
    assert RC.lead_lag(vx, 24.67, 6, w=1) == {"lead_lag_sessions": -1, "lead_lag_censored": False}
    assert RC.lead_lag(vx, 24.67, 7, w=10) == {"lead_lag_sessions": 3, "lead_lag_censored": False}
    assert RC.lead_lag(vx, 24.67, 7, w=2) == {"lead_lag_sessions": None, "lead_lag_censored": True}
    run = np.full(30, 30.0)
    assert RC.lead_lag(run, 24.67, 20, w=10) == {"lead_lag_sessions": -10, "lead_lag_censored": True}
    assert RC.lead_lag(run, 24.67, 10, w=10) == {"lead_lag_sessions": -10, "lead_lag_censored": False}


def test_alert_episodes_gap_is_counted_on_the_full_calendar():
    v = np.full(30, 0.0)
    v[[2, 7, 13, 14, 19, 26]] = 2.0                     # 5 apart: joined; 6 apart: split
    v[25] = np.nan
    assert RC.alert_episodes(v) == [[2, 7], [13, 14, 19], [26]]
    assert RC.alert_episodes(v, gap=4) == [[2], [7], [13, 14], [19], [26]]


# ----------------------------------------------------------------------------- gap 3: completeness

def test_completeness_counts_missing_names():
    dates = pd.bdate_range("2026-11-23", periods=6)
    tickers = ["B", "A", "C"]                           # D is in the universe but not in the pull
    usable = np.ones((6, 3), bool)
    usable[2, 0] = False                                # B misses the third session
    usable[4, 2] = False                                # C misses the fifth
    usable[0, 1] = False                                # outside the selected sessions: not counted
    sel = np.arange(6) >= 1
    out = RC.completeness(dates, tickers, usable, ["A", "B", "C", "D"], sel)
    assert out["sessions"] == 5 and out["first"] == str(dates[1].date())
    assert out["sessions_with_a_bar_by_name"] == {"A": 5, "B": 4, "C": 4, "D": 0}
    assert out["names_in_the_pull"] == 3 and out["names_with_every_session"] == 1
    miss = {r["name"]: r for r in out["names_missing_any_session"]}
    assert sorted(miss) == ["B", "C", "D"]
    assert (miss["B"]["missing"], miss["B"]["first_missing"]) == (1, str(dates[2].date()))
    assert (miss["D"]["missing"], miss["D"]["in_the_pull"]) == (5, False)
    short = {r["date"]: r for r in out["sessions_with_fewer_than_all_names"]}
    assert len(short) == 5                              # D has no bar on any session
    assert short[str(dates[2].date())]["missing_names"] == ["B", "D"]
    assert short[str(dates[2].date())]["names_with_a_bar"] == 2
    full = RC.completeness(dates, ["A", "B"], np.ones((6, 2), bool), ["A", "B"], np.ones(6, bool))
    assert full["names_missing_any_session"] == [] and full["sessions_with_fewer_than_all_names"] == []


# ----------------------------------------------------------------------------- statistics against scipy

@pytest.mark.parametrize("k,n", [(0, 1), (0, 6), (1, 6), (2, 3), (3, 7), (7, 7), (12, 40), (39, 40)])
def test_clopper_pearson_matches_scipy(k, n):
    lo, hi = RC.clopper_pearson(k, n)
    ci = sst.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)
    if k > 0:
        assert float(sst.binom.sf(k - 1, n, lo)) == pytest.approx(0.025, abs=1e-10)
    if k < n:
        assert float(sst.binom.cdf(k, n, hi)) == pytest.approx(0.025, abs=1e-10)


@pytest.mark.parametrize("k,n", [(0, 4), (1, 6), (2, 2), (3, 3), (7, 7), (12, 40)])
def test_clopper_pearson_one_sided_lower_bound(k, n):
    lo1 = RC.clopper_pearson_lower(k, n)
    if k == 0:
        assert lo1 == 0.0
    else:
        assert float(sst.binom.sf(k - 1, n, lo1)) == pytest.approx(0.05, abs=1e-10)   # 5% in the lower tail
        assert lo1 > RC.clopper_pearson(k, n)[0]                                        # above the two-sided bound
    if k == n:
        assert lo1 == pytest.approx(0.05 ** (1 / n), abs=1e-12)       # 3 of 3: 0.368; 2 of 2: 0.224
    assert RC.clopper_pearson_lower(0, 0) is None


@pytest.mark.parametrize("k,n,b", [(0, 5, 0.3), (1, 5, 0.3), (2, 3, 0.13), (5, 5, 0.6), (4, 12, 0.21), (9, 40, 0.1)])
def test_binomial_tail_matches_scipy(k, n, b):
    want = float(sum(sst.binom.pmf(j, n, b) for j in range(k, n + 1)))
    assert RC.binom_tail(k, n, b) == pytest.approx(want, rel=1e-12, abs=1e-15)
    if k > 0:
        assert RC.binom_tail(k, n, b) == pytest.approx(sst.binomtest(k, n, b, alternative="greater").pvalue, rel=1e-12)


def test_auc_counts_ties_one_half():
    assert RC.auc(np.array([0.1, 0.2, 0.3]), np.array([0, 0, 1])) == 1.0
    assert RC.auc(np.array([0.2, 0.2]), np.array([0, 1])) == 0.5
    assert RC.auc(np.array([0.2, 0.3]), np.array([0, 0])) is None


def test_p_h5_wording():
    fr = {"slope_per_M": -0.01, "hodrick_1b_t": -2.5, "hodrick_1b_p": 0.01, "n": 380}
    assert RC.p_h5_verdict(fr, -0.0048)["claimed"] is True
    assert RC.p_h5_verdict(dict(fr, slope_per_M=0.01), -0.0048)["wording"] == "not claimed: opposite to dev"
    assert RC.p_h5_verdict(dict(fr, hodrick_1b_p=0.2), -0.0048)["wording"] == "not claimed: 1B p >= 0.05"


def _verdict_read(slope=0.95, bss=0.01, h3=0.97, h3b=0.02, cw_p=0.01, h1_pass=True):
    d5 = {"rho": 0.5, "lo": 0.4, "hi": 0.6}
    tf = {"bss_vs_climatology": bss, "bss_vs_ewma_abs": 0.005, "calibration": {"slope": slope, "se_slope": 0.1}}
    return {"v3": {"tail_forecast": tf, "vxn": {"M": {"d5_spearman": d5}},
                   "thermometer": {"share_3sigma_loss_days_Z_ge_1.5": h3,
                                   "share_panic_readings_without_2sigma_dip_in_5d": h3b},
                   "forward_returns_20d": {"slope_per_M": -0.01, "hodrick_1b_t": -1.0, "hodrick_1b_p": 0.3, "n": 380}},
            "P_H2_detail": {"within_between": {"within": 0.6, "between": 1.5}, "loo_slope_min": 0.8,
                            "loo_slope_max": 1.1},
            "P_H1": {"pass": h1_pass, "d5_spearman_ci975": {"lo": 0.35, "hi": 0.6}},
            "H1b_v3_minus_v2": {"lo": -0.01}, "P_H1b_v3_minus_v1": {"lo": 0.02},
            "H4_recursive": {"clark_west_t": 2.5, "clark_west_p_one_sided": cw_p},
            "P_F5_challenger": {"claim_F5_better": False},
            "v2_frozen": {"tail_forecast": {"bss_vs_climatology": 0.01, "calibration": {"slope": 0.9}},
                          "vxn": {"M": {"d5_spearman": d5}}}}


def test_verdicts_apply_the_registered_rules_mechanically():
    h2b = {"sb20_interval": {"lo": -0.01, "hi": 0.02}, "wording": "w", "evidence_of_an_edge": False}
    h4 = {"t_rectangular4": 1.9, "p_one_sided_rectangular4": 0.03, "wording": "w"}
    h5 = RC.p_h5_verdict(_verdict_read()["v3"]["forward_returns_20d"], -0.0048)
    key_cal = [k for k in RC.verdicts(_verdict_read(), h2b, h4, h5)["mapping"] if k.startswith("calibrated")][0]
    key_th = [k for k in RC.verdicts(_verdict_read(), h2b, h4, h5)["mapping"] if k.startswith("v3 validated")][0]
    v = RC.verdicts(_verdict_read(), h2b, h4, h5)
    assert v["rows"]["P-H2"]["pass"] and v["mapping"][key_th] is True and v["mapping"][key_cal] is True
    assert v["rows"]["P-H2"]["wording"].startswith("pooled slope 0.950 in [0.8, 1.25] and BSS > 0")
    v = RC.verdicts(_verdict_read(slope=1.3), h2b, h4, h5)
    assert v["rows"]["P-H2"]["pass"] is False and v["mapping"][key_cal] is False
    assert v["rows"]["P-H2"]["wording"].startswith("pooled slope 1.300 outside the band")
    assert RC.verdicts(_verdict_read(bss=-0.001), h2b, h4, h5)["rows"]["P-H2"]["wording"].startswith("BSS <= 0")
    v = RC.verdicts(_verdict_read(h3b=None), h2b, h4, h5)          # no Z >= 2.5 reading: not decided here
    assert v["rows"]["P-H3b"]["pass"] is None and v["mapping"][key_th] is None and v["mapping"][key_cal] is None
    v = RC.verdicts(_verdict_read(h3b=None, h1_pass=False), h2b, h4, h5)
    assert v["mapping"][key_th] is False and v["mapping"][key_cal] is False
    assert RC.verdicts(_verdict_read(cw_p=0.06), h2b, h4, h5)["rows"]["P-H4"]["claimed"] is False
    key_f5 = [k for k in v["mapping"] if k.startswith("v4 adopts")][0]
    assert "its effect on the market layer gets its own dev-only evaluation" in key_f5        # PREREGISTRATION:116
    assert "A2" in key_f5 and "not for q_next" in key_f5                                     # A2's narrow reading


def _h2b_h4_h5(read):
    h2b = {"sb20_interval": {"lo": -0.01, "hi": 0.02}, "wording": "w", "evidence_of_an_edge": False}
    h4 = {"t_rectangular4": 1.9, "p_one_sided_rectangular4": 0.03, "wording": "w"}
    return h2b, h4, RC.p_h5_verdict(read["v3"]["forward_returns_20d"], -0.0048)


@pytest.mark.parametrize("which", ["h3", "h3b"])
def test_verdicts_read_a_nan_share_as_no_case(which):
    # validate.thermometer returns float(np.mean([])) = NaN when there is no case (validate.py:105); the read
    # writes it with json.dumps(default=float) as NaN and json.loads gives NaN back
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        share = float((np.zeros(0) >= 1.5).mean())
    read = json.loads(json.dumps(_verdict_read(**{which: share}), indent=2, default=float))
    v = RC.verdicts(read, *_h2b_h4_h5(read))
    row = v["rows"]["P-H3" if which == "h3" else "P-H3b"]
    assert row["pass"] is None and "nothing to apply to" in row["note"]
    for start in ("v3 validated", "calibrated", "M carries"):
        assert [val for k, val in v["mapping"].items() if k.startswith(start)] == [None]
    written = json.loads(RC.dumps(v))["rows"]["P-H3" if which == "h3" else "P-H3b"]
    assert written["share"] is None and written["pass"] is None and "note" in written
    # with P-H1 failing the thermometer line is decided (False) whatever P-H3 says
    read_f = json.loads(json.dumps(_verdict_read(h1_pass=False, **{which: share}), default=float))
    assert [val for k, val in RC.verdicts(read_f, *_h2b_h4_h5(read_f))["mapping"].items()
            if k.startswith("v3 validated")] == [False]


@pytest.mark.parametrize("slope,txt,ok", [(0.79996, "0.79996", False), (0.8, "0.800", True), (0.95, "0.950", True),
                                          (1.25, "1.250", True), (1.25004, "1.25004", False),
                                          (0.7999999999999999, "0.7999999999999999", False), (1.3, "1.300", False)])
def test_p_h2_wording_shows_the_side_of_the_band_edge(slope, txt, ok):
    read = _verdict_read(slope=slope)
    row = RC.verdicts(read, *_h2b_h4_h5(read))["rows"]["P-H2"]
    assert row["pass"] is ok and RC.slope_text(slope) == txt
    if ok:
        assert row["wording"].startswith(f"pooled slope {txt} in [0.8, 1.25] and BSS > 0")
    else:
        side = "below 0.8" if slope < 0.8 else "above 1.25"
        assert row["wording"].startswith(f"pooled slope {txt} outside the band ({side})")
        assert (float(txt) < 0.8) == (slope < 0.8) and (float(txt) > 1.25) == (slope > 1.25)


# ----------------------------------------------------------------------------- the analog products are guard's

def test_analogs_are_the_live_guards():
    G = _load("guard", "research/live/guard.py")
    rng = np.random.default_rng(5)
    v = np.clip(0.6 + 0.6 * np.sin(np.arange(300) / 7) + rng.normal(0, 0.3, 300), -1.0, 6.0)
    mp = pd.Series(v, index=pd.bdate_range("2025-01-02", periods=300))
    cand = np.arange(len(v) - 5)
    for m in (0.4, 1.2, 2.6, 4.5):                       # the last two take guard's nearest-days fallback
        mine = RC.market_analog(m, v, cand, G.M_FLOOR)
        g = G.market_forecast(m, mp)
        assert mine["fallback"] == ("fallback" in g["guard"] and g["guard"]["fallback"] is not False)
        assert np.allclose(mine["quantiles"], [g["next_m_pct"][f"q{int(p * 100):02d}"] for p in RC.QUANTILES],
                           rtol=0, atol=1e-12)
        assert mine["acute"] == pytest.approx(g["p_next_acute_or_worse"], abs=1e-15)
        assert mine["calm5"] == pytest.approx(g["p_calm_within_5_sessions"], abs=1e-15)
        bands = dict(zip(RC.BAND_ORDER, mine["bands"]))
        assert {k: b for k, b in bands.items() if b > 0} == pytest.approx(g["next_band_probabilities"], abs=1e-15)
    pred = np.exp(rng.normal(1.0, 0.6, 400))
    real = rng.poisson(pred).astype(float)
    counts = pd.DataFrame({"pred": pred, "real": real}, index=pd.bdate_range("2024-01-02", periods=400))
    for mm in (2.7, 9.0, 40.0):                           # 40: the fallback
        mine = RC.count_analog(mm, pred, real, np.arange(len(pred)), 70)
        sample, info = G.analog_counts(mm, counts, 70)
        assert mine["fallback"] == info["fallback"]
        assert np.allclose(mine["quantiles"], np.quantile(sample, RC.QUANTILES), rtol=0, atol=1e-12)


# ----------------------------------------------------------------------------- what the file promises

def test_docstring_states_what_it_never_does():
    doc = RC.__doc__
    for phrase in ("never runs, starts, records or attempts the read", "never writes under outputs/prospective/",
                   "RUNLOG.md", "imports src/fearsignal read-only", "A3 records this file's SHA-256",
                   "dated, disclosed addendum"):
        assert phrase in doc
    src = (ROOT / "research" / "v3" / "read_companions.py").read_text()
    assert ".prospective(" not in src and "download" not in src
    assert src.count(".write_text(") == 1                # only write_text writes, and it refuses outputs/prospective/
