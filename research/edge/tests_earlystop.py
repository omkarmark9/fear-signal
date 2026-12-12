"""Tests for research/edge/earlystop.py (Amendment A11, the early stop) on synthetic data only; no network.

  python -m research.edge.tests_earlystop

Track T0's 15 tests (its keep_first_reads test replaced by the integrated recorded-reads rule), plus the integration:
selloff days equal scoreedge.selloff_days; no read below 2(L + 1) units for drops; a row counts on the scorer's own
resolved_on and a scored row without it is pending (A11 D-T0(a)); no statistic before a read is made (D-T0(b)); a
made read reports its units' model-minus-market offset beside the simulation's (D-T0(c)); the state file (made
reads, retirement, first run affected); the run builder blanks a retired section (live.write_run) and is
byte-identical to A10's otherwise; scoreedge.main writes the block and resolved_on, keeps section 10 identical to
A10's with nothing retired, and leaves a retired section out of section 10. Fixes after verification: a read is taken
only when the completed sessions and the VIX closes reach its data_through, and is recorded made or not (D-V2); an
unreadable state file never stops a run or the scorer (D-V3); an exit retirement also blanks the SMH call rows (D-V4).
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import earlystop as es


def _crit_fast(n, lag, q=es.Q_CRIT):
    return es.critical_value(n, lag, q, draws=20_000)


def _sessions(start="2026-12-07", end="2028-01-31"):
    return pd.bdate_range(start, end)


def _vix(sessions, spikes=()):
    """Flat VIX at 20 with a 30 on each spike date (a selloff day: 30 >= 1.25 x 20)."""
    pre = pd.bdate_range(end=sessions[0] - pd.Timedelta(days=1), periods=60)
    v = pd.Series(20.0, index=pre.append(sessions))
    for d in spikes:
        v.loc[pd.Timestamp(d)] = 30.0
    return v


def _run_frame(run_id, names, section_rows=("exit", "drop"), market_missing=(), horizon=30, sessions=None):
    """A synthetic combined run file: exit target/stop/time rows and a drop x3 row per name."""
    origin = pd.Timestamp(run_id[:10])
    sess = sessions if sessions is not None else _sessions()
    i0 = sess.searchsorted(origin)
    rows = []
    for k, nm in enumerate(names):
        h = horizon if np.ndim(horizon) == 0 else horizon[k]
        mk = np.nan if nm in market_missing else 0.3
        if "exit" in section_rows:
            for ev, p in (("target", 0.4), ("stop", 0.4), ("time", 0.2)):
                rows.append({"run": run_id, "origin": origin.date(), "section": "exit", "key": nm, "event": ev,
                             "horizon_sessions": h, "exit_day": sess[i0 + h].date(), "model": p,
                             "market": mk if ev != "time" else (np.nan if nm in market_missing else 0.4)})
        if "drop" in section_rows:
            rows.append({"run": run_id, "origin": origin.date(), "section": "drop", "key": nm, "event": es.X3,
                         "horizon_sessions": 1, "exit_day": sess[i0 + 1].date(), "model": 0.03,
                         "market": np.nan if nm in market_missing else 0.02})
    return pd.DataFrame(rows)


def test_nw_matches_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.standard_normal(200)) * 0.05 + rng.standard_normal(200)
    for lag in (0, 5, 12):
        m, se, t = es.nw_t(x, lag)
        r = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
        assert abs(m - r.params[0]) < 1e-12
        assert abs(se - r.bse[0]) < 1e-10, (lag, se, r.bse[0])
    tm = es.nw_t_matrix(np.vstack([x, x[::-1]]), 5)
    assert abs(tm[0] - es.nw_t(x, 5)[2]) < 1e-10 and abs(tm[1] - es.nw_t(x[::-1], 5)[2]) < 1e-10


def test_critical_value_properties():
    c_big = es.critical_value(400, 5, draws=40_000)
    c_mid = es.critical_value(40, 10, draws=40_000)
    c_small = es.critical_value(22, 10, draws=40_000)
    assert 1.95 < c_big < 2.2, c_big                      # near the normal 2.0 when n >> lag
    assert c_small > c_mid > c_big                        # the small-sample correction grows as lag/n grows
    assert es.critical_value(40, 10, draws=40_000) == c_mid   # reproducible (fixed seed)
    # size check: independent data rejects about 2.3% of the time with the corrected threshold
    rng = np.random.default_rng(7)
    t = es.nw_t_matrix(rng.standard_normal((20_000, 40)), 10)
    assert abs(np.mean(t <= -c_mid) - 0.02275) < 0.006
    assert np.mean(t <= -2.0) > 0.04                       # the plain t <= -2 is far too lax here


def test_section_quantiles():
    """RULE_ERRATA E5: drops use the 99.5% quantile (RULE.md B8), exits 97.725%; same reproducible draws."""
    assert es.Q_BY_SECTION == {"exit": 0.97725, "drop": 0.995}
    base = pd.bdate_range("2027-01-04", periods=150)
    rng = np.random.default_rng(11)

    def uv_of(d, horizons):
        return pd.DataFrame({"unit": range(len(d)), "run": "x", "origin": base[:len(d)], "n_eligible": 100,
                             "n_resolved": 100, "n_void": 0, "n_pending": 0, "complete": True, "d": d,
                             "d_other": np.nan, "d_owner": np.nan, "horizons": [np.asarray(horizons)] * len(d)})
    seen = []

    def rec(n, lag, q):
        seen.append((n, lag, q))
        return 2.5
    rd = es.read_section(uv_of(-0.003 + 0.01 * rng.standard_normal(120), [1.0]), "drop", crit=rec)
    rx = es.read_section(uv_of(-0.05 + 0.1 * rng.standard_normal(40), np.linspace(30, 50, 21)), "exit", crit=rec)
    assert seen == [(120, 5, 0.995), (40, 10, 0.97725)], seen
    assert rd["q"] == 0.995 and rx["q"] == 0.97725 and rd["c"] == rx["c"] == 2.5
    # default threshold: the full Part A draws reproduce the values the simulation used (sim/out/crit.json)
    assert abs(es.critical_value(115, 5) - 2.1409046343637517) < 1e-12
    assert abs(es.critical_value(115, 5, es.Q_CRIT_DROP) - 2.8238282429168713) < 1e-12
    r = es.read_section(uv_of(-0.003 + 0.01 * rng.standard_normal(115), [1.0]), "drop")
    assert r["made"] and r["q"] == 0.995 and abs(r["c"] - 2.8238282429168713) < 1e-12
    # 99.5% is stricter than 97.725% and tends to the normal 2.576 for long samples
    big = es.critical_value(1000, 5, 0.995, draws=20_000, chunk=5_000)
    assert 2.45 < big < 2.75, big


def test_selloff_flags_and_ordinary():
    s = _sessions("2027-01-04", "2027-03-31")
    v = _vix(s, spikes=["2027-02-10"])
    f = es.selloff_flags(v)
    assert f.loc["2027-02-10"] and not f.loc["2027-02-09"] and not f.loc["2027-02-11"]
    assert es.ordinary_status("2027-02-10", f) is False
    assert es.ordinary_status("2027-02-11", f) is True
    assert es.ordinary_status("2027-04-15", f) is None     # no VIX close yet: the run waits


def test_eligible_rows():
    names = [f"N{i:02d}" for i in range(25)]
    t = _run_frame("2027-01-05_pm", names, market_missing={"N00", "N01"})
    t.loc[(t["key"] == "N02") & (t["event"] == "time"), "market"] = np.nan      # one outcome without market
    e = es.eligible_rows(t, "exit")
    assert set(e["key"]) == set(names) - {"N00", "N01", "N02"}
    d = es.eligible_rows(t, "drop")
    assert set(d["key"]) == set(names) - {"N00", "N01"}
    assert (d["exit_day"] == pd.Timestamp("2027-01-06")).all()


def test_choose_units():
    s = _sessions()
    names = [f"N{i:02d}" for i in range(25)]
    few = names[:10]                                       # a degraded run: fewer than 20 eligible rows
    frames = {
        "2027-01-04_pm": _run_frame("2027-01-04_pm", names),      # Monday: a selloff day -> excluded
        "2027-01-04_am": _run_frame("2027-01-04_am", names),
        "2027-01-05_pm": _run_frame("2027-01-05_pm", few),        # Tuesday pm degraded -> its am run
        "2027-01-05_am": _run_frame("2027-01-05_am", names),
        "2027-01-06_pm": _run_frame("2027-01-06_pm", names),
        "2027-01-11_am": _run_frame("2027-01-11_am", names),      # next week: Monday am only
        "2027-01-12_pm": _run_frame("2027-01-12_pm", names),
        "2027-01-12_dev": _run_frame("2027-01-12_pm", names),     # not a record file name: ignored
    }
    cat = es.catalog_frames(frames)
    assert "2027-01-12_dev" not in cat
    flags = es.selloff_flags(_vix(s, spikes=["2027-01-04"]))
    du = es.choose_units(cat, flags, "drop")
    assert list(du["run"]) == ["2027-01-05_am", "2027-01-06_pm", "2027-01-11_am", "2027-01-12_pm"]
    eu = es.choose_units(cat, flags, "exit")
    assert list(eu["run"]) == ["2027-01-05_am", "2027-01-11_am"]
    assert list(eu["unit"]) == ["2027-W01", "2027-W02"]


def _scored_rows(cat, run_id, d_by_key, section, sess, days=5):
    """Scorer rows as scoreedge writes them (A11): resolved_on = the session of the resolving bar (exits: the days-th
    session after the origin; x3: the next session, its exit_day)."""
    origin = cat[run_id]["origin"]
    j = int(pd.DatetimeIndex(sess).searchsorted(origin))
    rows = []
    for k, d in d_by_key.items():
        if section == "exit":
            rows.append({"run": run_id, "origin": origin, "key": k, "section": "exit", "event": "exit3", "y": 2,
                         "days": days, "ls_model": -1.0 + d, "ls_market": -1.0, "ls_other": -1.1, "ls_owner": -0.9,
                         "resolved_on": f"{sess[j + days]:%Y-%m-%d}"})
        else:
            rows.append({"run": run_id, "origin": origin, "key": k, "section": "drop", "event": es.X3, "y": 0,
                         "ls_model": -0.03 + d, "ls_market": -0.03, "ls_other": -0.04,
                         "resolved_on": f"{sess[j + 1]:%Y-%m-%d}"})
    return rows


def test_unit_states_resolved_void_pending():
    s = _sessions()
    names = [f"N{i:02d}" for i in range(22)]
    cat = es.catalog_frames({"2027-01-05_pm": _run_frame("2027-01-05_pm", names, horizon=10, sessions=s)})
    units = pd.DataFrame([{"unit": "2027-W01", "run": "2027-01-05_pm", "origin": pd.Timestamp("2027-01-05"),
                           "kind": "pm"}])
    # 20 names resolved early (barrier after 3 sessions), N20 never scored (missing bars), N21 resolves at exit_day
    rows = _scored_rows(cat, "2027-01-05_pm", {k: 0.1 for k in names[:20]}, "exit", s, days=3)
    rows += _scored_rows(cat, "2027-01-05_pm", {"N21": -0.5}, "exit", s, days=10)
    sv = es.scored_values(pd.DataFrame(rows), "exit", s)
    exit_day = s[s.searchsorted(pd.Timestamp("2027-01-05")) + 10]
    # cutoff before N21's exit_day: N20 and N21 pending -> incomplete
    uv = es.unit_values(units, cat, sv, s, exit_day - pd.Timedelta(days=1), "exit")
    assert not uv["complete"].iloc[0] and uv["n_pending"].iloc[0] == 2 and np.isnan(uv["d"].iloc[0])
    # at exit_day: N21 resolved, N20 still pending (void needs 5 completed sessions after its exit_day)
    uv = es.unit_values(units, cat, sv, s, exit_day, "exit")
    assert uv["n_resolved"].iloc[0] == 21 and uv["n_pending"].iloc[0] == 1
    # 5 sessions later N20 is void and the unit is complete; d is the mean over resolved rows
    later = s[s.searchsorted(exit_day) + 5]
    uv = es.unit_values(units, cat, sv, s, later, "exit")
    assert uv["complete"].iloc[0] and uv["n_void"].iloc[0] == 1
    assert abs(uv["d"].iloc[0] - (20 * 0.1 - 0.5) / 21) < 1e-12
    assert abs(uv["d_other"].iloc[0] - (-0.1)) < 1e-12 and abs(uv["d_owner"].iloc[0] - 0.1) < 1e-12
    # a row resolved after the cutoff does not count at that cutoff (reads are reproducible)
    uv = es.unit_values(units, cat, sv, s, s[s.searchsorted(pd.Timestamp("2027-01-05")) + 2], "exit")
    assert uv["n_resolved"].iloc[0] == 0


def test_read_section_decisions():
    rng = np.random.default_rng(3)
    base = pd.bdate_range("2027-01-04", periods=150)

    def uv_of(d, horizons=None):
        return pd.DataFrame({"unit": range(len(d)), "run": "x", "origin": base[:len(d)], "n_eligible": 100,
                             "n_resolved": 100, "n_void": 0, "n_pending": 0, "complete": True, "d": d,
                             "d_other": np.nan, "d_owner": np.nan,
                             "horizons": [np.asarray(horizons if horizons is not None else [30.0])] * len(d)})
    r = es.read_section(uv_of(-0.02 + 0.01 * rng.standard_normal(120)), "drop", crit=_crit_fast)
    assert r["made"] and r["retire"] and r["lag"] == 5 and r["t"] < -r["c"]
    r = es.read_section(uv_of(0.01 * rng.standard_normal(120)), "drop", crit=_crit_fast)
    assert r["made"] and r["retire"] == bool(r["mean"] < 0 and r["t"] <= -r["c"])
    r = es.read_section(uv_of(0.02 + 0.01 * rng.standard_normal(120)), "drop", crit=_crit_fast)
    assert r["made"] and not r["retire"]                    # a winning model is never "adopted", just not retired
    # exits: lag from the horizons (P90 48 sessions -> 10 weeks); 14 units < 2 x 11 -> no read
    r = es.read_section(uv_of(-0.05 + 0.01 * rng.standard_normal(14), horizons=np.linspace(30, 50, 21)), "exit",
                        crit=_crit_fast)
    assert r["lag"] == 10 and not r["made"] and "too few" in r["reason"] and not r["retire"]
    r = es.read_section(uv_of(-0.05 + 0.01 * rng.standard_normal(40), horizons=np.linspace(30, 50, 21)), "exit",
                        crit=_crit_fast)
    assert r["made"] and r["min_units"] == 22 and r["c"] > 2.2 and r["retire"]


def test_exit_lag():
    assert es.exit_lag([47.9]) == 10 and es.exit_lag([50.0]) == 10 and es.exit_lag([50.1]) == 11
    assert es.exit_lag(np.arange(1, 64)) == math.ceil(np.percentile(np.arange(1, 64), 90) / 5)


def _world(n_days, d_drop, d_exit, spikes=(), start="2026-12-10"):
    """Synthetic record: daily pm runs with 25 names; drop rows resolve next session; exit rows (horizon 10)
    resolve at exit_day. Scores: model beats/loses to market by the given per-row amounts."""
    s = _sessions("2026-11-02", "2028-03-31")
    days = s[s >= pd.Timestamp(start)][:n_days]
    names = [f"N{i:02d}" for i in range(25)]
    frames, rows = {}, []
    for D in days:
        rid = f"{D:%Y-%m-%d}_pm"
        frames[rid] = _run_frame(rid, names, horizon=10, sessions=s)
    cat = es.catalog_frames(frames)
    rng = np.random.default_rng(11)
    for rid in frames:
        rows += _scored_rows(cat, rid, {k: d_drop + 0.01 * rng.standard_normal() for k in names}, "drop", s)
        rows += _scored_rows(cat, rid, {k: d_exit + 0.05 * rng.standard_normal() for k in names}, "exit", s, days=10)
    return cat, pd.DataFrame(rows), s, _vix(s, spikes)


def test_summary_reads_and_retirement():
    cat, scored, s, vix = _world(300, d_drop=-0.01, d_exit=0.01, spikes=["2026-12-10", "2027-03-01"])
    sess = s[s <= pd.Timestamp("2027-06-09")]
    # before 2027-06-10: counts only (A11 D-T0(b)); no statistic anywhere in the block
    out = es.earlystop_summary(cat, scored, sess, vix, "2027-06-09", crit=_crit_fast)
    assert out["drop"]["reads"] == [] and "running" not in out["drop"] and out["drop"]["progress"]["n_units"] > 0
    assert not _stat_keys(out)
    # on 2027-06-10 with bars through 06-09: read 1; the drops (model worse by 0.01 per row) are retired
    out = es.earlystop_summary(cat, scored, sess, vix, "2027-06-10", crit=_crit_fast)
    r1 = out["drop"]["reads"][0]
    assert r1["made"] and r1["retire"] and out["drop"]["retired"] and out["drop"]["retired_at"] == "read1"
    assert es.retired({"earlystop": out}, "drop") and not es.retired({"earlystop": out}, "exit")
    # selloff days never enter: 2026-12-10 and 2027-03-01 are not units
    du = es.choose_units(cat, es.selloff_flags(vix), "drop")
    assert pd.Timestamp("2026-12-10") not in set(du["origin"]) and pd.Timestamp("2027-03-01") not in set(du["origin"])
    # later scorer runs reproduce read 1 exactly (more bars, more resolved rows), and no read 2 after a retirement
    sess2 = s[s <= pd.Timestamp("2027-12-09")]
    out2 = es.earlystop_summary(cat, scored, sess2, vix, "2027-12-10", crit=_crit_fast)
    assert out2["drop"]["reads"][0]["t"] == r1["t"] and len(out2["drop"]["reads"]) == 1
    # exits (model better by 0.01 per row): reads 1 and 2 are made and never retire (nothing is adopted either)
    ex = out2["exit"]["reads"]
    assert [r["read"] for r in ex] == [1, 2] and not out2["exit"]["retired"]
    # bars not yet through data_through: the read waits for the next scorer run
    out3 = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-08")], vix, "2027-06-10", crit=_crit_fast)
    assert out3["drop"]["reads"][0]["made"] is False and "bars" in out3["drop"]["reads"][0]["reason"]


def _stat_keys(block) -> set:
    """Every statistic key anywhere in a block (A11 D-T0(b): none may appear before a read is made)."""
    bad = {"mean", "se", "t", "c", "c_informational", "info", "mbb_t", "offset", "plain_t_le_minus2", "d_bar"}
    found = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in bad:
                    found.add(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(block)
    return found


def test_resolved_on_required_and_all_void():
    """A11 D-T0(a): the scorer's resolved_on is the only resolution date. A scored row counts on it (even when `days`
    would say otherwise) and a scored row without it is pending: never resolved, never void, however late. Before the
    integration the date was inferred from `days` (this test fails on that code)."""
    s = _sessions()
    names = [f"N{i:02d}" for i in range(22)]
    cat = es.catalog_frames({"2027-01-05_pm": _run_frame("2027-01-05_pm", names, horizon=10, sessions=s)})
    units = pd.DataFrame([{"unit": "2027-W01", "run": "2027-01-05_pm", "origin": pd.Timestamp("2027-01-05"),
                           "kind": "pm"}])
    j = s.searchsorted(pd.Timestamp("2027-01-05"))
    rows = _scored_rows(cat, "2027-01-05_pm", {k: 0.1 for k in names}, "exit", s, days=3)
    late = s[j + 6]
    for r in rows:
        if r["key"] == "N00":
            r["resolved_on"] = f"{late:%Y-%m-%d}"            # the scorer's date wins over days = 3
        if r["key"] == "N01":
            r["resolved_on"] = np.nan                        # no resolved_on: pending
    sv = es.scored_values(pd.DataFrame(rows), "exit", s)   # (extra args ignored)
    assert sv.set_index("key").loc["N00", "resolved_on"] == late
    assert pd.isna(sv.set_index("key").loc["N01", "resolved_on"])
    assert sv.set_index("key").loc["N02", "resolved_on"] == s[j + 3]
    uv = es.unit_values(units, cat, sv, s, s[j + 4], "exit")
    assert uv["n_resolved"].iloc[0] == 20 and uv["n_pending"].iloc[0] == 2           # N00 (later) and N01 (no date)
    # long after exit_day: N01 is still pending (a scored row never voids) and the unit never completes
    st = es.row_states(cat["2027-01-05_pm"]["exit"], "2027-01-05_pm", sv, s, s[j + 40], "exit")
    assert st.set_index("key").loc["N01", "state"] == "pending" and (st["state"] == "resolved").sum() == 21
    uv = es.unit_values(units, cat, sv, s, s[j + 40], "exit")
    assert not uv["complete"].iloc[0] and uv["n_void"].iloc[0] == 0
    # an old rows.csv without the column: every scored row is pending, none is inferred
    old = pd.DataFrame(rows).drop(columns="resolved_on")
    st = es.row_states(cat["2027-01-05_pm"]["exit"], "2027-01-05_pm", es.scored_values(old, "exit", s), s, s[j + 40],
                       "exit")
    assert (st["state"] == "pending").all()
    # x3: the scorer's resolved_on (its bar, dated exit_day); blank -> pending, never replaced by exit_day
    drows = _scored_rows(cat, "2027-01-05_pm", {k: -0.01 for k in names}, "drop", s)
    drows[0]["resolved_on"] = ""
    svd = es.scored_values(pd.DataFrame(drows), "drop", s)
    st = es.row_states(cat["2027-01-05_pm"]["drop"], "2027-01-05_pm", svd, s, s[j + 30], "drop")
    assert (st["state"] == "resolved").sum() == 21 and st.set_index("key").loc["N00", "state"] == "pending"
    assert (st.loc[st["state"] == "resolved", "resolved_on"] == s[j + 1]).all()
    st0 = es.row_states(cat["2027-01-05_pm"]["drop"], "2027-01-05_pm", svd, s, s[j], "drop")
    assert (st0["state"] == "pending").all()
    # every row void (never scored): the unit is dropped for good and counted apart from pending units
    exit_day = s[j + 10]
    uv = es.unit_values(units, cat, es.scored_values(pd.DataFrame(), "exit", s), s, s[s.searchsorted(exit_day) + 5],
                        "exit")
    assert uv["all_void"].iloc[0] and not uv["complete"].iloc[0] and uv["n_void"].iloc[0] == 22
    r = es.read_section(uv, "exit", crit=_crit_fast)
    assert r["n_units"] == 0 and r["n_units_all_void"] == 1 and r["n_units_pending"] == 0 and not r["retire"]
    return {"N00": str(late.date())}


def test_counts_only_until_a_read_and_offsets():
    """A11 D-T0(b): between reads (and at a read that is not made) the `earlystop` block shows counts only: no mean,
    SE, t, c or information-only statistic anywhere in it (only this block: A10's per-event comparison and the per-row
    scores stay public; A11 point 5 as corrected after verification, D-V1). D-T0(c): a made read shows all of point 7 and the offset of its units (mean
    over units of the mean over resolved rows of model - market, per event) beside the simulation's offsets."""
    cat, scored, s, vix = _world(300, d_drop=-0.01, d_exit=0.01, spikes=["2026-12-10", "2027-03-01"])
    pre = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-09")], vix, "2027-06-09", crit=_crit_fast)
    assert not _stat_keys(pre), _stat_keys(pre)
    for sec in ("exit", "drop"):
        b = pre[sec]
        assert b["state"] == "waiting" and b["basis"].startswith("no read made")
        assert b["n_units"] == b["progress"]["n_units"] > 0 and b["min_units"] == b["progress"]["min_units"]
        assert {"n_units_pending", "n_units_all_void", "n_void_rows", "read_dates"} <= set(b)
    # a read date with too few units: the read is not made and shows counts only
    few = {k: v for k, v in list(cat.items())[:8]}
    thin = es.earlystop_summary(few, scored, s[s <= pd.Timestamp("2027-06-09")], vix, "2027-06-10", crit=_crit_fast)
    r = thin["drop"]["reads"][0]
    assert not r["made"] and "too few" in r["reason"] and not _stat_keys(thin)
    # a made read: everything in point 7, and the offsets (model 0.4/0.4/0.2 vs market 0.3/0.3/0.4; x3 0.03 vs 0.02)
    out = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-09")], vix, "2027-06-10", crit=_crit_fast)
    for sec, want in (("drop", {es.X3: 0.01}), ("exit", {"target": 0.1, "stop": 0.1, "time": -0.2})):
        rd = out[sec]["reads"][0]
        assert rd["made"] and {"mean", "se", "t", "c", "lag", "q", "min_units", "n_units_pending",
                               "n_units_all_void", "n_void_rows", "retire", "info"} <= set(rd)
        off = rd["offset"]
        assert set(off["current"]) == set(want) and off["simulation"] == es.SIM_OFFSETS[sec]
        assert all(abs(off["current"][e] - v) < 1e-12 for e, v in want.items()), off["current"]
        lr = {es.X3: math.log(0.03 / 0.02)} if sec == "drop" else {"target": math.log(0.4 / 0.3),
                                                                  "stop": math.log(0.4 / 0.3), "time": math.log(0.5)}
        assert all(abs(off["current_log_ratio"][e] - v) < 1e-12 for e, v in lr.items())
        assert out[sec]["t"] == rd["t"] and out[sec]["offset"] == off and out[sec]["basis"] == "read1"
    return {"drop_offset": out["drop"]["reads"][0]["offset"]["current"][es.X3]}


def test_sim_offsets_from_templates():
    """SIM_OFFSETS equal template_offsets on the two logged template runs (2026-12-10_am, 2026-12-11_pm), and S0 is the
    logged mean of model - market over the eligible rows."""
    for rid in ("2026-12-10_am", "2026-12-11_pm"):
        fn = es.RUNS / f"{rid}.csv"
        if not fn.exists():
            return {"skipped": "template run files absent"}
        t = pd.read_csv(fn, low_memory=False)
        for sec in ("exit", "drop"):
            ref = es.SIM_OFFSETS[sec][rid]
            for scen, mult in (("S0", 0), ("S3", 1), ("S5", 2)):
                got = es.template_offsets(t, sec, mult)
                assert got["n_rows"] == ref["n_rows"]
                assert all(abs(got["offset"][e] - ref[scen][e]) < 5e-7 for e in es.PROB_EVENTS[sec]), (rid, sec, scen)
                assert all(abs(got["mu_nats"][e] - ref["mu_nats"][e]) < 5e-7 for e in es.PROB_EVENTS[sec])
            el = es.eligible_rows(t, sec)
            for e in es.PROB_EVENTS[sec]:
                assert abs(float((el[f"p_{e}"] - el[f"q_{e}"]).mean()) - ref["S0"][e]) < 1e-6
    return {"ok": True}


def test_recorded_reads_and_lapse():
    """A read recorded as made stands as recorded (A11 point 5): the scorer passes the recorded reads in, a
    recomputation that differs is listed beside them and never re-decides; a recorded non-retiring read 1 leads on to
    read 2 even when a recomputation would retire at read 1; after read 2 the early stop lapses."""
    cat, scored, s, vix = _world(300, d_drop=-0.01, d_exit=0.01, spikes=["2026-12-10", "2027-03-01"])
    out1 = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-09")], vix, "2027-06-10", crit=_crit_fast)
    assert out1["drop"]["retired"] and not out1["drop"]["lapsed"] and out1["drop"]["state"] == "retired"
    # a recorded retiring read 1 stands although the recomputation (here: no exits rows) would not retire
    rec = {"drop": [r for r in out1["drop"]["reads"] if r["made"]]}
    no_drop = scored[scored["section"] != "drop"]
    kept = es.earlystop_summary(cat, no_drop, s[s <= pd.Timestamp("2027-06-09")], vix, "2027-06-11",
                                crit=_crit_fast, recorded=rec)
    assert kept["drop"]["retired"] and kept["drop"]["retired_at"] == "read1"
    assert kept["drop"]["reads"][0]["t"] == out1["drop"]["reads"][0]["t"]
    assert kept["drop"]["recomputed_differs"][0]["read"] == 1
    # a recorded NON-retiring read 1 stands and leads on to read 2 (the reference code stopped here: discrepancy D3)
    flipped = json.loads(json.dumps(rec, default=str))
    flipped["drop"][0].update(retire=False, t=-1.0)
    out2 = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-12-09")], vix, "2027-12-10", crit=_crit_fast,
                                recorded=flipped)
    rd = out2["drop"]["reads"]
    assert [r["read"] for r in rd] == [1, 2] and rd[0]["retire"] is False and rd[0]["t"] == -1.0
    assert rd[1]["made"] and rd[1]["retire"] and out2["drop"]["retired_at"] == "read2"
    # exits (model better): read 2 made, nothing retired, the early stop has lapsed
    assert out2["exit"]["lapsed"] and not out2["exit"]["retired"] and out2["exit"]["state"] == "lapsed"
    assert [r["read"] for r in out2["exit"]["reads"]] == [1, 2]
    # between the reads: state 'read' (read 1 made, read 2 to come); before read 1: 'waiting'; due without bars:
    # 'read_due'
    mid = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-09-01")], vix, "2027-09-02", crit=_crit_fast)
    assert mid["exit"]["state"] == "read" and len(mid["exit"]["reads"]) == 1
    pre = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-08")], vix, "2027-06-09", crit=_crit_fast)
    assert pre["exit"]["state"] == pre["drop"]["state"] == "waiting" and pre["exit"]["reads"] == []
    due = es.earlystop_summary(cat, scored, s[s <= pd.Timestamp("2027-06-08")], vix, "2027-06-10", crit=_crit_fast)
    assert due["drop"]["state"] == "read_due"


def test_apply_retirement():
    names = [f"N{i:02d}" for i in range(3)]
    t = _run_frame("2027-01-05_pm", names)
    t["gap"] = t["model"] - t["market"]
    t["flags"] = pd.Series("date_estimated", index=t.index).where(t["key"] == "N00")
    extra = pd.DataFrame([{"run": "2027-01-05_pm", "section": "exit", "key": "N01", "event": "kelly_half",
                           "model": 0.1, "market": 0.0, "gap": 0.1},
                          {"run": "2027-01-05_pm", "section": "drop", "key": "N01", "event": "front_close_le_level",
                           "model": 0.2, "market": 0.1, "gap": 0.1},
                          {"run": "2027-01-05_pm", "section": "pressure", "key": "vix_vix3m", "event": "close_ge_1.10",
                           "model": 0.3, "market": 0.2, "gap": 0.1}])
    t = pd.concat([t, extra], ignore_index=True)
    r = es.apply_retirement(t, ["drop"])
    dr = r["section"] == "drop"
    assert r.loc[dr, "model"].isna().all() and r.loc[dr, "gap"].isna().all()
    assert r.loc[dr, "market"].notna().all() and r.loc[dr, "flags"].str.contains("retired_A11").all()
    assert r.loc[~dr, "model"].notna().all() and not r.loc[~dr, "flags"].fillna("").str.contains("retired").any()
    r2 = es.apply_retirement(t, ["exit"])
    ex = r2["section"] == "exit"
    assert r2.loc[ex, "model"].isna().all() and r2.loc[ex & (r2["key"] == "N00"), "flags"].str.startswith(
        "date_estimated;retired_A11").all()
    assert t["model"].notna().all()                         # the input frame is not modified
    assert es.apply_retirement(t, []).equals(t)


def test_scorer_block_from_files():
    cat, scored, s, vix = _world(120, d_drop=-0.01, d_exit=0.0, spikes=["2026-12-10"])
    names = [f"N{i:02d}" for i in range(25)]
    bars = pd.DataFrame({"date": s[s <= pd.Timestamp("2027-06-09")]}).assign(ticker="N00")
    with tempfile.TemporaryDirectory() as d:
        files = []
        for rid in cat:
            fn = Path(d) / f"{rid}.csv"
            _run_frame(rid, names, horizon=10, sessions=s).to_csv(fn, index=False)
            files.append(fn)
        blk = es.scorer_block(sorted(files), scored, bars, vix, prev=None, now="2027-06-10", crit=_crit_fast)
        ref = es.earlystop_summary(cat, scored, pd.DatetimeIndex(bars["date"]), vix, "2027-06-10", crit=_crit_fast)
        assert blk["drop"]["reads"][0]["t"] == ref["drop"]["reads"][0]["t"] and blk["drop"]["retired"]
        assert es.retired_sections({"earlystop": blk}) == ["drop"]
        # the next scorer run keeps the recorded read
        blk2 = es.scorer_block(sorted(files), scored.iloc[::2], bars, vix, prev=blk, now="2027-06-11", crit=_crit_fast)
        assert blk2["drop"]["retired"] and blk2["drop"]["reads"][0]["t"] == blk["drop"]["reads"][0]["t"]


def test_catalog_reads_files(tmp=None):
    s = _sessions()
    names = [f"N{i:02d}" for i in range(22)]
    with tempfile.TemporaryDirectory() as d:
        for rid in ("2027-01-05_pm", "2027-01-06_am"):
            _run_frame(rid, names, sessions=s).to_csv(Path(d) / f"{rid}.csv", index=False)
        _run_frame("2027-01-06_pm", names, sessions=s).to_csv(Path(d) / "2027-01-06_pm_a9r1.csv", index=False)
        before = sorted(p.name for p in Path(d).iterdir())
        cat = es.catalog(sorted(Path(d).glob("*.csv")))
        assert set(cat) == {"2027-01-05_pm", "2027-01-06_am"} and len(cat["2027-01-05_pm"]["exit"]) == 22
        assert sorted(p.name for p in Path(d).iterdir()) == before       # nothing written


# ----------------------------------------------------------------------------- A11 integration (gov-events)

def test_selloff_flags_equal_scoreedge():
    from . import scoreedge
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2026-01-02", periods=260)
    v = pd.Series(np.exp(np.log(18) + np.cumsum(rng.normal(0, 0.06, len(idx)))), index=idx)
    v.iloc[[80, 81, 150, 200]] *= 1.6                      # spikes: some selloff days
    days, _ = scoreedge.selloff_days(v)
    f = es.selloff_flags(v)
    assert set(f.index[f]) == set(days) and len(days) >= 3, (len(days), int(f.sum()))
    return {"selloff_days": len(days)}


def test_min_units_drops():
    base = pd.bdate_range("2027-01-04", periods=40)
    d = -0.05 + 0.001 * np.random.default_rng(2).standard_normal(13)

    def uv_of(x):
        return pd.DataFrame({"unit": range(len(x)), "run": "x", "origin": base[:len(x)], "n_eligible": 30,
                             "n_resolved": 30, "n_void": 0, "n_pending": 0, "complete": True, "all_void": False,
                             "d": x, "d_other": np.nan, "d_owner": np.nan, "horizons": [np.asarray([1.0])] * len(x)})
    r11 = es.read_section(uv_of(d[:11]), "drop", crit=_crit_fast)
    r12 = es.read_section(uv_of(d[:12]), "drop", crit=_crit_fast)
    assert r11["min_units"] == 12 and not r11["made"] and not r11["retire"] and "too few" in r11["reason"]
    assert r12["made"] and r12["retire"] and r12["min_units"] == 12
    return {"t12": round(r12["t"], 2), "c12": round(r12["c"], 3)}


def test_scorer_writes_resolved_on():
    """A11 D-T0(a), scorer side: scoreedge.score_run writes resolved_on on every resolved row, the session date of the
    bar that resolved it: an exit on its target / stop bar or (time) on exit_day, also when a bar is missing inside
    the hold (the scorer's own walk, not a calendar count); x3 on the bar dated exit_day; front_close_le_level on its
    expiry. Fails before the integration (no such column)."""
    from . import scoreedge
    from .tests_edge import _bar_frame, _exit_rows, _run_csv
    tmp = Path(tempfile.mkdtemp())
    try:
        rows = []
        for nm in ("A", "B", "C", "D"):
            rows += _exit_rows(nm, "2026-12-16")
        rows.append({"section": "drop", "key": "A", "event": "x3_next_session", "exit_day": "2026-12-11",
                     "model": 0.05, "market": 0.04, "other": 0.06, "flags": ""})
        rows.append({"section": "drop", "key": "B", "event": "front_close_le_level", "exit_day": "2026-12-18",
                     "model": 0.2, "market": 0.1, "other": np.nan, "flags": ""})
        fn = tmp / "2026-12-10_am.csv"
        _run_csv(fn, "2026-12-10_am", rows)
        pd.DataFrame([{"name": nm, "sig_mad": 0.02, "S0": 100.0, "front_level": 90.0, "front_expiry": "2026-12-15"}
                      for nm in ("A", "B", "C", "D")]).to_csv(tmp / "2026-12-10_am.wide.csv", index=False)
        b = [("2026-12-10", nm, 100, 101, 99, 100) for nm in "ABCD"]
        b += [("2026-12-11", "A", 100, 101, 99, 100), ("2026-12-14", "A", 101, 121, 100, 118),       # A: target 12-14
              ("2026-12-11", "B", 99, 99, 90, 92), ("2026-12-14", "B", 90, 90, 83, 84),             # B: stop 12-14
              ("2026-12-15", "B", 84, 85, 80, 85),
              ("2026-12-11", "C", 100, 102, 99, 101), ("2026-12-14", "C", 100, 102, 99, 101),       # C: time 12-16
              ("2026-12-15", "C", 100, 102, 99, 101), ("2026-12-16", "C", 100, 102, 99, 101),
              ("2026-12-11", "D", 100, 102, 99, 101),                                               # D: no 12-14 bar,
              ("2026-12-15", "D", 101, 121, 100, 118)]                                              # target 12-15
        got = pd.DataFrame(scoreedge.score_run(fn, _bar_frame(b), pd.Timestamp("2026-12-16")))
        on = {(r.section, r.key, r.event): r.resolved_on for r in got.itertuples()}
        assert on[("exit", "A", "exit3")] == "2026-12-14" and on[("exit", "B", "exit3")] == "2026-12-14"
        assert on[("exit", "C", "exit3")] == "2026-12-16" and on[("exit", "D", "exit3")] == "2026-12-15"
        assert on[("drop", "A", "x3_next_session")] == "2026-12-11"
        assert on[("drop", "B", "front_close_le_level")] == "2026-12-15"
        assert got["resolved_on"].notna().all()
        assert got[(got["key"] == "D") & (got["section"] == "exit")]["days"].iloc[0] == 2   # 2 bars, 3 sessions
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return {"rows": len(got)}


def test_state_file_and_first_run():
    cat, scored, s, vix = _world(120, d_drop=-0.01, d_exit=0.0, spikes=["2026-12-10"])
    names = [f"N{i:02d}" for i in range(25)]
    bars = pd.DataFrame({"date": s[s <= pd.Timestamp("2027-06-09")]}).assign(ticker="N00")
    with tempfile.TemporaryDirectory() as d:
        files = []
        for rid in cat:
            fn = Path(d) / f"{rid}.csv"
            _run_frame(rid, names, horizon=10, sessions=s).to_csv(fn, index=False)
            files.append(fn)
        sd = Path(d) / "scores"
        b0 = es.scorer_block(sorted(files), scored, bars[bars["date"] <= "2027-06-08"], vix, now="2027-06-09 16:30",
                             crit=_crit_fast, scores_dir=sd)
        assert b0["drop"]["state"] == "waiting" and not (sd / es.STATE_NAME).exists()     # no read: no file
        blk = es.scorer_block(sorted(files), scored, bars, vix, now="2027-06-10 16:30", crit=_crit_fast, scores_dir=sd)
        st = json.load(open(sd / es.STATE_NAME))
        ret = st["drop"]["retirement"]
        assert blk["drop"]["retired"] and blk["drop"]["retirement"] == ret and "retirement" not in st.get("exit", {})
        assert ret["section"] == "drop" and ret["read"] == 1 and ret["read_date"] == "2027-06-10"
        assert ret["recorded_ny"] == "2027-06-10 16:30:00" and ret["first_run_affected"] == "2027-06-10_am"
        assert ret["statistics"]["t"] == blk["drop"]["reads"][0]["t"] and ret["flag"] == "retired_A11"
        assert [r["read"] for r in st["exit"]["reads"]] == [1] and st["exit"]["reads"][0]["made"]
        # runs: a run that started before the scorer recorded it is not affected; the next one is
        p = sd / es.STATE_NAME
        assert es.retired_for_run("2027-06-10 14:53", p) == []
        assert es.retired_for_run("2027-06-11 06:35", p) == ["drop"]
        assert es.retired_for_run(pd.Timestamp("2027-06-11 10:35", tz="UTC"), p) == ["drop"]     # 06:35 ET
        # the next scorer run: the recorded reads stand (the file is not rewritten with a different read)
        es.scorer_block(sorted(files), scored.iloc[::3], bars, vix, now="2027-06-11 16:30", crit=_crit_fast,
                        scores_dir=sd)
        assert json.load(open(p))["drop"]["retirement"] == ret
        # a failed computation keeps the recorded retirement visible (section 10 and the run builder still see it)
        eb = es.block_on_error(ValueError("x"), sd)
        assert eb["drop"]["retired"] and eb["drop"]["retirement"] == ret and not eb["exit"]["retired"]
    assert es.next_run_id("2027-06-10 06:00") == "2027-06-09_am" and es.next_run_id("2027-06-10 07:00") == "2027-06-10_pm"
    assert es.next_run_id("2027-06-11 15:00") == "2027-06-11_am"          # Friday after the pm run: Monday's am run
    return {"first_run_affected": ret["first_run_affected"]}


def _wide_a10():
    base = {"H": 5, "S0": 100.0, "exit_day": pd.Timestamp("2026-12-17"), "p_target": 0.3, "q_target": 0.25,
            "b0_target": 0.2, "k1_target": 0.28, "p_stop": 0.2, "q_stop": 0.22, "p_x3": 0.02, "q_x3": 0.015,
            "m1_f2_x3": 0.01, "sig_mad": 0.02, "p_front_le": 0.05, "q_front_le": 0.04,
            "q_front_le_smile": 0.045, "front_level": 80.0, "front_expiry": pd.Timestamp("2026-12-18"),
            "n_front": 5, "next_session": pd.Timestamp("2026-12-11"), "report_date": pd.Timestamp("2026-12-18"),
            "hold_to_report": True}
    w = pd.DataFrame([dict(base, name="EST", flags="date_estimated", report_source="estimated"),
                      dict(base, name="RH", flags="", report_source="robinhood"),
                      dict(base, name="QS", flags="date_estimated;q_suppressed:spot", report_source="estimated")])
    w["hold_to_report"] = w["hold_to_report"].astype(bool)
    return w


def test_write_run_blanks_retired_section():
    """live.write_run (the code that assembles the exit and drop rows): with no retirement recorded the run file is
    byte-identical to A10's; after a recorded retirement of a section, every run that starts later writes that
    section's `model` and `gap` blank with flag retired_A11 (market, owner, other and other sections unchanged)."""
    import shutil
    from . import live
    from .tests_a11_events import base_a10
    tmp = Path(tempfile.mkdtemp())
    old = (live.RUNS, es.SCORES)
    args = ("2026-12-10_am_t", pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11 06:40"), None)
    man = {"fit": {"fit_end": "2026-11-27", "kind": "gjr"}}
    out = {}
    try:
        live.RUNS, es.SCORES = tmp / "runs", tmp / "scores"
        plain = pd.read_csv(live.write_run(*args, _wide_a10(), [], dict(man)))
        raw_new = (tmp / "runs" / "2026-12-10_am_t.csv").read_bytes()
        a10 = base_a10("live.py")                # raises when A10's code is not available (D-V5: never skipped)
        a10.RUNS = tmp / "runs_a10"
        a10.write_run(*args, _wide_a10(), [], dict(man))
        assert (tmp / "runs_a10" / "2026-12-10_am_t.csv").read_bytes() == raw_new
        out["a10_identical"] = True
        (tmp / "scores").mkdir()
        state = {"exit": {"reads": [], "retirement": {"section": "exit", "recorded_ny": "2026-12-11 06:00:00",
                                                      "first_run_affected": "2026-12-10_am", "flag": "retired_A11"}}}
        json.dump(state, open(tmp / "scores" / es.STATE_NAME, "w"))
        t = pd.read_csv(live.write_run(*args, _wide_a10(), [], dict(man)))
        mf = json.load(open(tmp / "runs" / "2026-12-10_am_t.manifest.json"))
        assert mf["earlystop_retired_sections"] == ["exit"]
        ex, ex0 = t["section"] == "exit", plain["section"] == "exit"
        assert ex.sum() == ex0.sum() > 0 and t.loc[ex, "model"].isna().all() and t.loc[ex, "gap"].isna().all()
        assert t.loc[ex, "flags"].str.split(";").map(lambda z: z[-1] == "retired_A11").all()
        assert t.loc[ex, "market"].equals(plain.loc[ex0, "market"]) and t.loc[ex, "owner"].equals(plain.loc[ex0, "owner"])
        rest = [c for c in plain.columns if c not in ("model", "gap", "flags")]
        assert t.loc[~ex, rest].equals(plain.loc[~ex0, rest]) and t.loc[~ex].equals(plain.loc[~ex0])
        # a run that started before the scorer recorded the retirement is unchanged
        t2 = pd.read_csv(live.write_run("2026-12-10_am_t", pd.Timestamp("2026-12-10"),
                                        pd.Timestamp("2026-12-11 05:59"), None, _wide_a10(), [], dict(man)))
        assert t2.drop(columns="asof_ny").equals(plain.drop(columns="asof_ny"))      # (asof_ny is the run time)
        out["blanked_exit_rows"] = int(ex.sum())
    finally:
        live.RUNS, es.SCORES = old
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def test_scoreedge_main_block_and_section10():
    """scoreedge.main: the earlystop block (state waiting, zero units on a fresh record); everything else in
    summary.json and rows.csv as A10's scoreedge.main writes it; with a retirement of 'exit' recorded, section 10
    leaves the section out (excluded_A11, no episodes)."""
    import shutil
    from . import callres, pressdata as pdx, pressres, scoreedge, scorex
    from .tests_a10_integration import _pit
    from .tests_a11_events import base_a10
    from .tests_edge import _bar_frame, _exit_rows, _run_csv, _stub_vix_sources, _vix as _vix_e
    tmp = Path(tempfile.mkdtemp())
    runs, pit, arch = tmp / "runs", tmp / "pit", tmp / "chains"
    runs.mkdir()
    arch.mkdir()
    rows = []
    for nm in ("A", "B", "C"):
        rows += _exit_rows(nm, "2026-12-11")
    for nm, p, q in (("A", 0.05, 0.04), ("B", 0.10, 0.20)):
        rows.append({"section": "drop", "key": nm, "event": "x3_next_session", "exit_day": "2026-12-11", "model": p,
                     "market": q, "other": 0.06, "flags": "approximate"})
    _run_csv(runs / "2026-12-10_am.csv", "2026-12-10_am", rows)
    pd.DataFrame([{"name": nm, "sig_mad": 0.02, "S0": 100.0} for nm in ("A", "B", "C")]).to_csv(
        runs / "2026-12-10_am.wide.csv", index=False)
    bars = _bar_frame([("2026-12-10", "A", 100, 101, 99, 100), ("2026-12-11", "A", 101, 121, 100, 118),
                       ("2026-12-10", "B", 100, 101, 99, 100), ("2026-12-11", "B", 99, 99, 83, 84),
                       ("2026-12-10", "C", 100, 101, 99, 100), ("2026-12-11", "C", 100, 102, 99, 101)])
    b_all = tmp / "bars.parquet"
    bars.to_parquet(b_all, index=False)
    _pit(pit, "2026-12-10T21:47:58Z", "2026-12-10", [("C", "2026-12-11", "am", True, None)], symbols=("A", "B", "C"))
    a10 = base_a10("scoreedge.py")               # raises when A10's code is not available (D-V5: never skipped)
    mods = [scoreedge, a10]
    old = [(pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, callres.ARCHIVE)] + \
          [(m.RUNS, m.SCORES, m.EARNINGS_PIT) for m in mods]
    out = {}
    try:
        _stub_vix_sources(_vix_e("2026-12-11"), _vix_e("2026-12-11"))
        pressres.complete_through = lambda now=None: pd.Timestamp("2026-12-11")
        callres.ARCHIVE = arch
        summ = {}
        for lab, m in (("a11", scoreedge), ("a10", a10)):
            if m is None:
                continue
            sc = tmp / f"scores_{lab}"
            scorex.SCORES, m.RUNS, m.SCORES, m.EARNINGS_PIT = sc, runs, sc, pit
            m.main(["--bars", str(b_all)])
            summ[lab] = (json.load(open(sc / "summary.json")), pd.read_csv(sc / "rows.csv"))
        s, r = summ["a11"]
        blk = s["earlystop"]
        for sec in ("exit", "drop"):
            assert blk[sec]["state"] == "waiting" and blk[sec]["n_units"] == 0 and blk[sec]["reads"] == []
            assert blk[sec]["read_dates"] == ["2027-06-10", "2027-12-10"] and not blk[sec]["retired"]
        assert not (tmp / "scores_a11" / es.STATE_NAME).exists()
        if "a10" in summ:
            s0, r0 = summ["a10"]
            a = {k: v for k, v in s.items() if k != "earlystop"}
            assert json.dumps(a, sort_keys=True, default=str) == json.dumps(s0, sort_keys=True, default=str), (
                sorted(k for k in set(a) | set(s0) if a.get(k) != s0.get(k)))
            assert r.drop(columns="resolved_on").equals(r0)        # A11 adds resolved_on, nothing else changes
            out["a10_identical_without_block"] = True
        assert (r["resolved_on"] == "2026-12-11").all() and len(r) == 5
        assert s["promotion"]["episodes"], s["promotion"]
        # a recorded retirement of the exits: section 10 leaves them out from the next scorer run
        sc = tmp / "scores_a11"
        state = {"exit": {"reads": [{"read": 1, "made": True, "retire": True, "t": -3.1, "data_through": "2027-06-09",
                                     "read_date": "2027-06-10"}],
                          "retirement": {"section": "exit", "read": 1, "recorded_ny": "2026-12-11 16:00:00",
                                         "first_run_affected": "2026-12-11_am", "flag": "retired_A11"}}}
        json.dump(state, open(sc / es.STATE_NAME, "w"))
        scorex.SCORES, scoreedge.RUNS, scoreedge.SCORES, scoreedge.EARNINGS_PIT = sc, runs, sc, pit
        scoreedge.main(["--bars", str(b_all)])
        s2 = json.load(open(sc / "summary.json"))
        pr = s2["promotion"]
        assert pr["excluded_A11"]["section"] == "exit" and pr["episodes"] == [] and pr["n_resolved"] == 0
        assert pr["promoted"] is False and s2["earlystop"]["exit"]["retired"]
        assert s2["earlystop"]["exit"]["retirement"]["first_run_affected"] == "2026-12-11_am"
        assert s2["exit:exit3"] == s["exit:exit3"]                         # scoring itself is unchanged
        out["section10_excluded"] = True
    finally:
        (pdx.cboe, pdx.fred, pressres.complete_through, scorex.SCORES, callres.ARCHIVE) = old[0]
        for m, o in zip(mods, old[1:]):
            (m.RUNS, m.SCORES, m.EARNINGS_PIT) = o
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def test_unless_retired():
    calls = []
    blk = {"exit": {"retired": False}, "drop": {"retired": True, "retired_at": "read1"}}
    assert es.unless_retired(blk, "exit", lambda: calls.append(1) or {"x": 1}) == {"x": 1} and calls == [1]
    r = es.unless_retired({"exit": {"retired": True, "retired_at": "read2", "retirement": {"read": 2}}}, "exit",
                          lambda: calls.append(2))
    assert calls == [1] and r["excluded_A11"]["retired_at"] == "read2" and r["promoted"] is False
    assert es.retired_sections({"earlystop": blk}) == ["drop"]
    return {"ok": True}


def _files_for(cat, d, s, names=None):
    names = names or [f"N{i:02d}" for i in range(25)]
    files = []
    for rid in cat:
        fn = Path(d) / f"{rid}.csv"
        _run_frame(rid, names, horizon=10, sessions=s).to_csv(fn, index=False)
        files.append(fn)
    return sorted(files)


def test_read_needs_vix_and_a_taken_read_stands():
    """A11 fixes after verification (D-V2; V-CODE-5, V-RULES-3). A read is taken at the first scorer run whose
    completed sessions AND VIX closes both reach its data_through: with the VIX closes lagging, read 1 waits (not
    recorded, no state file) instead of being made on fewer units. A taken read is recorded whether made or not, and
    a read recorded as not made (below the minimum) stands: a later run whose recomputation would make it never makes
    it (it is listed under recomputed_differs) and the section waits for read 2. Both fail on the integration
    (16f1806): it made read 1 on the units whose VIX closes had arrived, and re-made an unrecorded read later."""
    cat, scored, s, vix = _world(140, d_drop=-0.01, d_exit=0.0, spikes=["2026-12-10"])
    bars = pd.DataFrame({"date": s[s <= pd.Timestamp("2027-06-09")]}).assign(ticker="N00")
    out = {}
    with tempfile.TemporaryDirectory() as d:
        files = _files_for(cat, d, s)
        sd = Path(d) / "scores"
        lag_vix = vix[vix.index <= pd.Timestamp("2027-05-28")]
        b = es.scorer_block(files, scored, bars, lag_vix, now="2027-06-10 16:30", crit=_crit_fast, scores_dir=sd)
        r1 = b["drop"]["reads"][0]
        assert r1["made"] is False and r1.get("waiting") and "VIX closes do not reach" in r1["reason"], r1
        assert b["drop"]["state"] == "read_due" and not (sd / es.STATE_NAME).exists() and not _stat_keys(b)
        full = es.scorer_block(files, scored, bars, vix, now="2027-06-11 16:30", crit=_crit_fast, scores_dir=sd)
        assert full["drop"]["reads"][0]["made"] and full["drop"]["retired"]
        out["vix_wait_then_made_units"] = full["drop"]["reads"][0]["n_units"]
    with tempfile.TemporaryDirectory() as d:
        files = _files_for(cat, d, s)
        sd = Path(d) / "scores"
        first = sorted(cat)[:5]                     # only 5 runs scored by the read: 5 drop units < 12, not made
        thin = scored[scored["run"].isin(first)]
        b1 = es.scorer_block(files, thin, bars, vix, now="2027-06-10 16:30", crit=_crit_fast, scores_dir=sd)
        r1 = b1["drop"]["reads"][0]
        assert r1["made"] is False and "too few units" in r1["reason"] and not r1.get("waiting")
        st = json.load(open(sd / es.STATE_NAME))
        assert [(r["read"], r["made"]) for r in st["drop"]["reads"]] == [(1, False)]
        assert st["drop"]["reads"][0]["recorded_ny"] == "2027-06-10 16:30:00"
        # a later scorer run sees every row (e.g. a late bar): the recomputation would make read 1 and retire; the
        # recorded not-made read stands, nothing is retired and the section waits for read 2
        b2 = es.scorer_block(files, scored, bars, vix, now="2027-06-11 16:30", crit=_crit_fast, scores_dir=sd)
        assert b2["drop"]["reads"][0]["made"] is False and not b2["drop"]["retired"] and b2["drop"]["state"] == "read"
        diff = b2["drop"]["recomputed_differs"][0]
        assert diff["read"] == 1 and diff["recomputed"]["made"] and set(diff["recomputed"]) == {"made", "n_units"}
        assert json.load(open(sd / es.STATE_NAME)) == st
        assert not _stat_keys(b2["drop"]), _stat_keys(b2["drop"])     # no t anywhere in the block, diffs included
        out["not_made_stands"] = diff["recomputed"]["n_units"]
    return out


def _corrupt(p: Path, text: str = "<<<<<<< HEAD\n{\"drop\": {}}\n=======\n"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_unreadable_state_never_stops_a_run_or_the_scorer():
    """A11 fixes after verification (D-V3; V-CODE-4, V-RULES-12). An unreadable earlystop_state.json (here: git
    conflict markers) never stops the run builder or the scorer. The previous summary.json block stands in; when that
    is unreadable too, before 2027-06-10 both sections stay open (and the run is flagged), on or after it both fail
    closed (model and gap blank with retired_A11:state_unreadable, the call rows included). The manifest and the block
    name the error. On the integration (16f1806) retired_for_run, scorer_block and block_on_error raise."""
    from . import live
    import shutil
    tmp = Path(tempfile.mkdtemp())
    old = (live.RUNS, es.SCORES)
    out = {}
    try:
        live.RUNS, es.SCORES = tmp / "runs", tmp / "scores"
        sp = tmp / "scores" / es.STATE_NAME
        _corrupt(sp)
        assert es.read_state(sp)[1].startswith("JSONDecodeError")
        _corrupt(tmp / "x.json", "[1, 2]")
        assert es.read_state(tmp / "x.json")[1].startswith("ValueError")
        # 1. no summary.json: before 2027-06-10 open (flagged), on or after it fail closed
        info = {}
        assert es.retired_for_run("2026-12-14 06:35", sp, info=info) == []
        assert info["error"].startswith("JSONDecodeError") and info["fail_closed"] is False
        info = {}
        assert es.retired_for_run("2027-06-11 06:35", sp, info=info) == ["exit", "drop"] and info["fail_closed"]
        assert info["flag"] == es.UNREADABLE_FLAG
        # 2. a readable previous summary.json block stands in (its retirement, when recorded before the run)
        blk = {"exit": {"retired": False}, "drop": {"retired": True, "retirement": {"recorded_ny": "2027-06-10 16:30:00"}}}
        json.dump({"earlystop": blk}, open(tmp / "scores" / "summary.json", "w"))
        info = {}
        assert es.retired_for_run("2027-06-11 06:35", sp, info=info) == ["drop"] and not info["fail_closed"]
        assert es.retired_for_run("2027-06-10 14:53", sp) == []
        (tmp / "scores" / "summary.json").unlink()
        # 3. the run builder: the run file is always written; the manifest names the error
        args = ("2026-12-10_am_t", pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11 06:40"), None)
        man = {"fit": {"fit_end": "2026-11-27", "kind": "gjr"}}
        call = [{"run": "2026-12-10_am_t", "section": "call", "key": "SMH_C_x", "event": ev, "model": 0.1,
                 "market": 0.0, "gap": 0.1, "unit": "fraction"} for ev in ("target", "kelly_half")]
        sp.unlink()
        plain = pd.read_csv(live.write_run(*args, _wide_a10(), call, dict(man)))
        _corrupt(sp)
        t = pd.read_csv(live.write_run(*args, _wide_a10(), call, dict(man)))
        mf = json.load(open(tmp / "runs" / "2026-12-10_am_t.manifest.json"))
        assert mf[es.STATE_UNREADABLE]["error"].startswith("JSONDecodeError") and "earlystop_retired_sections" not in mf
        assert mf["flags"] == [es.STATE_UNREADABLE]
        assert t.drop(columns="asof_ny").equals(plain.drop(columns="asof_ny"))          # open: values unchanged
        late = ("2026-12-10_am_t", pd.Timestamp("2026-12-10"), pd.Timestamp("2027-06-11 06:40"), None)
        t2 = pd.read_csv(live.write_run(*late, _wide_a10(), call, dict(man)))
        mf2 = json.load(open(tmp / "runs" / "2026-12-10_am_t.manifest.json"))
        assert mf2["earlystop_retired_sections"] == ["exit", "drop"] and mf2[es.STATE_UNREADABLE]["fail_closed"]
        blank = t2["section"].isin(["exit", "call"]) | ((t2["section"] == "drop") & t2["event"].isin(
            es.RETIRE_EVENTS["drop"]))
        assert blank.sum() > 0 and t2.loc[blank, "model"].isna().all() and t2.loc[blank, "gap"].isna().all()
        assert t2.loc[blank, "flags"].str.endswith(es.UNREADABLE_FLAG).all() and t2.loc[blank, "market"].notna().any()
        out["fail_closed_rows"] = int(blank.sum())
        # 4. the scorer: before 2027-06-10 the block is computed (counts only), flagged, the file left as it is
        cat, scored, s, vix = _world(40, d_drop=-0.01, d_exit=0.0)
        bars = pd.DataFrame({"date": s[s <= pd.Timestamp("2027-02-05")]}).assign(ticker="N00")
        with tempfile.TemporaryDirectory() as d:
            files = _files_for(cat, d, s)
            raw = sp.read_text()
            b = es.scorer_block(files, scored, bars, vix, now="2027-02-08 16:30", crit=_crit_fast,
                                scores_dir=tmp / "scores")
            assert b[es.STATE_UNREADABLE]["fail_closed"] is False and b["drop"]["state"] == "waiting"
            assert not b["drop"]["retired"] and sp.read_text() == raw and not _stat_keys(b)
            # on or after 2027-06-10 with no readable summary: fail closed, no read made or recorded
            fc = es.scorer_block(files, scored, bars, vix, now="2027-06-10 16:30", crit=_crit_fast,
                                 scores_dir=tmp / "scores")
            assert fc["fail_closed"] and fc["exit"]["retired"] and fc["drop"]["retired"] and sp.read_text() == raw
            assert es.unless_retired(fc, "exit", lambda: {"x": 1})["excluded_A11"]["section"] == "exit"
        # 5. the scorer's error path never raises either
        eb = es.block_on_error(ValueError("x"), tmp / "scores", now=pd.Timestamp("2026-12-14 17:00"))
        assert eb[es.STATE_UNREADABLE]["fail_closed"] is False and not eb["exit"]["retired"]
        eb = es.block_on_error(ValueError("x"), tmp / "scores", now=pd.Timestamp("2027-06-14 17:00"))
        assert eb["fail_closed"] and eb["drop"]["retired"]
    finally:
        live.RUNS, es.SCORES = old
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def test_exit_retirement_blanks_the_call_rows():
    """A11 fixes after verification (D-V4; V-CODE-7): an exit retirement also blanks the SMH call rows' `model` and
    `gap` (same engine B1), their P Kelly sizes included; a drop retirement leaves them alone. On the integration
    (16f1806) the call rows kept their values."""
    t = pd.DataFrame([{"section": "call", "key": "SMH_C_20270319_425_3m_t20", "event": ev, "model": m, "market": q,
                       "gap": m - q, "owner": 0.0, "model_engine": "B1", "flags": np.nan}
                      for ev, m, q in (("target", 0.85, 0.78), ("time", 0.15, 0.22), ("kelly_half", 0.0786, 0.0),
                                       ("kelly_half_excess", 0.0721, 0.0))]
                     + [{"section": "exit", "key": "N00", "event": "target", "model": 0.4, "market": 0.3, "gap": 0.1,
                         "flags": "date_estimated"},
                        {"section": "pressure", "key": "spy", "event": "x", "model": 0.2, "market": 0.1, "gap": 0.1}])
    r = es.apply_retirement(t, ["exit"])
    c = r["section"] == "call"
    assert r.loc[c, "model"].isna().all() and r.loc[c, "gap"].isna().all() and (r.loc[c, "flags"] == es.RETIRED_FLAG).all()
    assert r.loc[r["section"] == "exit", "flags"].tolist() == ["date_estimated;" + es.RETIRED_FLAG]
    # an all-blank flags column (read from CSV as float) takes the flag too
    r0 = es.apply_retirement(t.assign(flags=np.nan), ["exit"])
    assert (r0.loc[r0["section"] == "call", "flags"] == es.RETIRED_FLAG).all()
    assert r.loc[c, "market"].tolist() == t.loc[c, "market"].tolist() and r.loc[c, "owner"].eq(0.0).all()
    assert r.loc[r["section"] == "pressure", "model"].notna().all()
    d = es.apply_retirement(t, ["drop"])
    assert d.loc[d["section"] == "call", "model"].notna().all()
    return {"blanked_call_rows": int(c.sum())}


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in tests:
        f()
        print("ok", f.__name__)
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
