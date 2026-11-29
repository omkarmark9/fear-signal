import json

import numpy as np
import pandas as pd
import pytest

from fearsignal.config import HoldoutLocked
from fearsignal.trading import calendar, engine, gates, prospective as P, protocol

HAVE_INPUTS = (protocol.OUT / "holdout" / "holdout_results.json").exists() and \
    (protocol.RAW / "trade_ohlcv.parquet").exists()


def _dates(n_after: int) -> pd.DatetimeIndex:
    before = pd.bdate_range("2026-09-01", P.LAST_KNOWN)
    before = before[~before.isin(calendar.NYSE_HOLIDAYS)]
    return before.append(P.exchange_sessions(P.LAST_KNOWN, n_after))


def test_window_is_the_first_400_exchange_sessions():
    d = _dates(410)
    a, b, sess = P.window(d)
    assert a == pd.Timestamp("2026-11-30") and len(sess) == 400 and b == sess[-1] == pd.Timestamp("2028-07-03")
    assert not sess.isin(calendar.NYSE_HOLIDAYS).any() and (sess.day_of_week < 5).all()
    assert pd.Timestamp("2026-12-25") not in sess and pd.Timestamp("2027-11-25") not in sess


def test_window_refusals():
    with pytest.raises(HoldoutLocked, match="only"):
        P.window(_dates(300))
    d = _dates(410)
    with pytest.raises(HoldoutLocked, match="disagree"):          # a vendor bar on a holiday
        P.window(d.append(pd.DatetimeIndex(["2026-12-25"])).sort_values())
    with pytest.raises(HoldoutLocked, match="disagree.*--closed"):  # a missing session
        P.window(d.delete(d.get_loc(pd.Timestamp("2027-03-10"))))
    counts = pd.Series(130, index=d)
    counts[pd.Timestamp("2027-05-05")] = 40
    with pytest.raises(HoldoutLocked, match="too few names"):
        P.window(d, counts)


def test_window_floor_is_the_universe_not_the_sample_median():
    """A shortfall spread evenly over the sample moved the old relative floor with it."""
    d = _dates(410)
    assert P.REF_NAMES == 134
    with pytest.raises(HoldoutLocked, match="too few names"):
        P.window(d, pd.Series(110, index=d))
    assert P.window(d, pd.Series(121, index=d))[2].size == 400
    counts = pd.Series(130, index=d)
    opens = pd.Series(130, index=d)
    opens[pd.Timestamp("2027-08-02")] = 60                          # opens checked as well as closes
    with pytest.raises(HoldoutLocked, match="opens"):
        P.window(d, {"closes": counts, "opens": opens})


def test_window_absorbs_a_declared_closure():
    d = _dates(410)
    shut = pd.Timestamp("2027-06-08")
    d2 = d.delete(d.get_loc(shut))
    with pytest.raises(HoldoutLocked, match="missing \\['2027-06-08'\\]"):
        P.window(d2)
    a, b, sess = P.window(d2, closed=["2027-06-08"])
    assert len(sess) == 400 and shut not in sess and b == pd.Timestamp("2028-07-05")
    assert sess[-2] == pd.Timestamp("2028-07-03")
    with pytest.raises(HoldoutLocked, match="exchange was open"):    # a closure cannot delete a real session
        P.window(d, closed=["2027-06-08"])
    with pytest.raises(HoldoutLocked, match="not scheduled"):        # nor be a day the table already closes
        P.window(d2, closed=["2027-12-25"])
    counts = pd.Series(130, index=d)                                  # an all-empty date counts as absent
    counts[shut] = 0
    assert P.window(d, counts, closed=["2027-06-08"])[1] == pd.Timestamp("2028-07-05")


def test_a_closure_after_the_sample_is_refused():
    with pytest.raises(HoldoutLocked, match="after the sample"):
        P.sample_sessions(["2028-07-05"])                        # the 401st scheduled session
    sess = P.sample_sessions(["2027-06-08", "2028-07-05"])       # a pair: the sample then ends 07-06
    assert len(sess) == 400 and sess[-1] == pd.Timestamp("2028-07-06")


def test_coverage_report_lists_every_universe_name():
    from fearsignal import universe
    sess = P.exchange_sessions(P.LAST_KNOWN, 10)
    names = universe.tickers()
    ok = pd.DataFrame(True, index=sess, columns=names[1:])     # the first name is missing altogether
    ok.iloc[:5, 1] = False
    rep = P.coverage_report(sess, {"x": ok})["x"]
    assert len(rep["share_of_sessions_by_name"]) == 134 and rep["share_of_sessions_by_name"][names[0]] == 0.0
    assert set(rep["names_below_90pct_of_sessions"]) == {names[0], names[2]}


def test_read_refuses_a_closure_without_a_reason():
    with pytest.raises(HoldoutLocked, match="calendar-reason"):
        P.read(closed=["2027-06-08"])


def _trades(means, sd=0.02, seed=0, start="2026-12-01"):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=len(means) * 7)
    rows = [{"signal_date": days[i * 7], "ticker": f"T{i}", "excess_net": m + sd * rng.standard_normal()}
            for i, m in enumerate(means)]
    return pd.DataFrame(rows), days


def test_guard_and_rolling_demotion():
    tr, days = _trades([0.02] * 60)
    m = P.monitor(tr, days, dev_mean=0.023, tier=1)
    assert m["suspended_at"] is None and m["demotions_at"] == [] and m["tier_effective"] == 1
    tr, days = _trades([-0.03] * 60)
    m = P.monitor(tr, days, dev_mean=0.023, tier=1)
    assert m["suspended_at"] == 25 and m["tier_effective"] == 0
    tr, days = _trades([0.0008] * 80, sd=0.002)                   # within 2 s.e. of dev: nothing fires
    m = P.monitor(tr, days, dev_mean=0.001, tier=2)
    assert m["suspended_at"] is None and m["demotions_at"] == [] and m["tier_effective"] == 2
    tr, days = _trades([-0.001] * 80, sd=0.002)                   # guard disarmed by a very low dev mean
    m = P.monitor(tr, days, dev_mean=-1.0, tier=2)
    assert m["demotions_at"] == [40, 80] and m["tier_effective"] == 0
    assert P.monitor(tr.iloc[:79], days, dev_mean=-1.0, tier=2)["demotions_at"] == [40]
    # rolling, not blocks: 40 good events then a bad run fires before the 80th event
    tr, days = _trades([0.01] * 40 + [-0.03] * 35, sd=0.002)
    m = P.monitor(tr, days, dev_mean=-1.0, tier=1)
    assert m["demotions_at"] and 40 < m["demotions_at"][0] < 76 and m["tier_effective"] == 0


def test_monitors_use_the_per_trade_se():
    e = np.array([0.03, -0.01, 0.02, 0.0, 0.05, -0.02])
    s = P.trade_stats(e)
    assert s["se"] == pytest.approx(e.std(ddof=1) / np.sqrt(len(e)))
    # 40 events in 4 tight clusters: CR1 by episode is tiny, the per-trade s.e. is not
    days = pd.bdate_range("2026-12-01", periods=400)
    vals = np.r_[np.full(10, -0.004), np.full(10, 0.002), np.full(10, -0.003), np.full(10, 0.001)]
    vals = vals + np.tile(np.linspace(-0.05, 0.05, 10), 4)
    tr = pd.DataFrame({"signal_date": np.repeat(days[[0, 50, 100, 150]], 10),
                       "ticker": [f"T{i}" for i in range(40)], "excess_net": vals})
    m = P.monitor(tr, days, dev_mean=-1.0, tier=1)
    assert m["demotions_at"] == []                                 # mean -0.001 is within one per-trade s.e.
    assert P.episode_stats(tr, days)["se"] < P.trade_stats(vals)["se"] / 2


def test_decide_follows_the_declaration():
    r2 = {"claimed": True, "switch_to_ewma": False}
    good = {"claimed": True, "per_event": {"mean": 0.02}, "gate_series": {"mean_daily": 0.001}}
    assert P.decide(good, r2, 1, 0.01, False)["ND_tier_after"] == 2
    assert P.decide(good, r2, 1, -0.01, False)["ND_tier_after"] == 0          # IR_post <= 0 -> Tier 0
    d = P.decide(good, r2, 0, 0.01, True)                                     # claimed, but pending review
    assert d["ND_tier_after"] == 0 and d["ND_tier_after_review"] == 2 and "review" in d["why"]
    assert P.decide(good, r2, 0, 0.01, False)["ND_tier_after"] == 2           # one demotion: the claim promotes
    bad = {"claimed": False, "per_event": {"mean": -0.01}, "gate_series": {"mean_daily": 0.0002}}
    assert P.decide(bad, r2, 1, 0.01, False)["ND_tier_after"] == 0
    mid = {"claimed": False, "per_event": {"mean": 0.01}, "gate_series": {"mean_daily": 0.0002}}
    assert P.decide(mid, r2, 1, 0.01, False)["ND_tier_after"] == 1
    assert P.decide(mid, r2, 0, 0.01, True)["ND_tier_after"] == 0            # a suspension is not undone
    assert P.decide(mid, {"claimed": False, "switch_to_ewma": True}, 1, 0.01, False)["risk_yardstick"] == "ewma"
    none = {"claimed": False, "per_event": {"mean": None}, "gate_series": {"mean_daily": 0.0}}
    assert P.decide(none, r2, 1, 0.01, False)["ND_tier_after"] == 0          # no events at all


def test_apply_monitor_only_lowers():
    st = {"ND": {"tier": 1, "why": "x"}, "SR": {"tier": 0}}
    assert P.apply_monitor(st, {"tier_effective": 2})["ND"]["tier"] == 1
    out = P.apply_monitor(st, {"tier_effective": 0})
    assert out["ND"]["tier"] == 0 and "lowered" in out["ND"]["why"] and st["ND"]["tier"] == 1


class _Prices:
    def __init__(self, dates):
        self.dates = dates


def _patch_events(monkeypatch, frame, seen=None):
    def fake(rf, prices, as_of=None, after=P.LAST_KNOWN):
        if seen is not None:
            seen.append(pd.Timestamp(after))
        return frame() if callable(frame) else frame
    monkeypatch.setattr(P, "closed_nd1_events", fake)


def test_firings_persist_and_stand(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MONITOR_LOG", tmp_path / "firings.jsonl")
    bad, days = _trades([-0.03] * 30)
    good, _ = _trades([0.03] * 30)
    _patch_events(monkeypatch, bad)
    m1 = P.nd_monitor(None, _Prices(days), 1)
    assert m1["tier_effective"] == 0 and (tmp_path / "firings.jsonl").exists()
    f = json.loads((tmp_path / "firings.jsonl").read_text().splitlines()[0])
    assert f["rule"] == "guard" and f["event"] == {"signal_date": str(bad.signal_date[24].date()), "ticker": "T24"}
    _patch_events(monkeypatch, good)                                                    # a vendor revision
    m2 = P.nd_monitor(None, _Prices(days), 1)
    assert m2["suspended_at"] is None and m2["suspended"] and m2["tier_effective"] == 0  # the firing stands
    assert m2["pending_review"]


def test_the_monitor_log_survives_checkouts():
    assert P.MONITOR_LOG.parent == protocol.RAW == P.MARKER.parent      # git-ignored, like the marker


def _demotion_case():
    tr, days = _trades([0.0] * 30 + [-0.02] * 30, sd=0.002)
    return tr, days


def _dev_mean(monkeypatch, tmp_path, value):
    f = tmp_path / "selected.json"
    f.write_text(json.dumps({"families": {"ND": {"chosen_stats": {"mean_event_excess": value}}}}))
    monkeypatch.setattr(protocol, "SELECTED", f)


def _exact(values, extra_at=None):
    days = pd.bdate_range("2026-12-01", periods=len(values) * 3 + 10)
    rows = [{"signal_date": days[3 * i + 1], "ticker": f"T{i}", "excess_net": v} for i, v in enumerate(values)]
    if extra_at is not None:                       # an earlier event a backfilled bar made tradable
        rows.insert(extra_at, {"signal_date": days[3 * extra_at], "ticker": "EXTRA", "excess_net": 0.0})
    return pd.DataFrame(rows), days


def test_a_shifted_index_is_still_one_demotion(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MONITOR_LOG", tmp_path / "firings.jsonl")
    _dev_mean(monkeypatch, tmp_path, -1.0)                       # guard disarmed
    vals = [0.0] * 39 + [-0.01] * 21
    tr, days = _exact(vals)
    _patch_events(monkeypatch, tr)
    m1 = P.nd_monitor(None, _Prices(days), 2)
    assert m1["demotions_at"] == [41] and m1["tier_effective"] == 1
    tr2, _ = _exact(vals, extra_at=1)
    assert P.monitor(tr2, days, -1.0, 2)["demotions_at"] == [42]    # the same demotion, one index later
    _patch_events(monkeypatch, tr2)
    m2 = P.nd_monitor(None, _Prices(days), 2)
    logged = m2["logged_firings"][0]
    assert logged["event"] == {"signal_date": str(tr.signal_date[40].date()), "ticker": "T40"}
    assert P._position(logged, P._event_index(tr2)) == 42
    assert m2["new_firings"] == [] and m2["demotions_counted"] == [42] and m2["tier_effective"] == 1
    assert len((tmp_path / "firings.jsonl").read_text().splitlines()) == 1


def test_logged_firings_stand_as_they_are(tmp_path, monkeypatch):
    """Two demotions logged 40 apart stay two after a revision drops an event between them."""
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    _dev_mean(monkeypatch, tmp_path, -1.0)
    tr, days = _exact([0.01] * 100)                               # nothing would fire today
    ev = lambda k: {"signal_date": str(tr.signal_date[k - 1].date()), "ticker": f"T{k - 1}"}
    rows = [{"rule": "demotion", "at_event": 46, "event": ev(46), "after": "2026-11-27", "as_of": "2027-06-01"},
            {"rule": "demotion", "at_event": 86, "event": ev(86), "after": "2026-11-27", "as_of": "2027-09-01"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    revised = tr.drop(index=60).reset_index(drop=True)            # one event between them is gone
    _patch_events(monkeypatch, revised)
    m = P.nd_monitor(None, _Prices(days), 2)
    assert m["demotions_counted"] == [46, 85] and m["demotions"] == 2 and m["pending_review"]
    assert m["tier_effective"] == 0 and m["new_firings"] == []


def test_every_counted_firing_is_logged(tmp_path, monkeypatch):
    """The recomputation adds only firings the log does not cover, and logs each one it adds."""
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    _dev_mean(monkeypatch, tmp_path, -1.0)
    vals = [0.0] * 41 + [-0.01] * 50
    tr, days = _exact(vals)
    # logged at event 44 (a revision has since moved the first firing one event earlier)
    first = {"rule": "demotion", "at_event": 44, "after": "2026-11-27", "as_of": "2027-01-01",
             "event": {"signal_date": str(tr.signal_date[43].date()), "ticker": "T43"}}
    log.write_text(json.dumps(first) + "\n")
    _patch_events(monkeypatch, tr)
    assert P.monitor(tr, days, -1.0, 2)["demotions_at"][:2] == [43, 83]   # unaware of the log
    m = P.nd_monitor(None, _Prices(days), 2)
    assert m["demotions_counted"] == [44, 84] and [f["at_event"] for f in m["new_firings"]] == [84]
    assert [json.loads(x)["at_event"] for x in log.read_text().splitlines()] == [44, 84]
    again = P.nd_monitor(None, _Prices(days), 2)                     # idempotent: nothing new
    assert again["new_firings"] == [] and again["demotions_counted"] == [44, 84]


def test_interim_firings_stand_after_the_read(tmp_path, monkeypatch):
    """A firing logged after the sample's end and before the read lowers the read's tier."""
    from fearsignal.trading import live
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    log.write_text(json.dumps({"rule": "demotion", "at_event": 118, "event": None, "after": "2026-11-27",
                               "as_of": "2028-07-20"}) + "\n")
    good, gdays = _trades([0.03] * 10, start="2028-06-02")
    _patch_events(monkeypatch, good)
    status = {"ND": {"tier": 2, "why": "prospective read: P2-1 claimed",
                     "prospective_read": {"window": ["2026-11-30", "2028-07-03"],
                                          "monitors_count_signals_after": "2028-06-01"}}, "SR": {"tier": 0}}
    out = live.live_monitors(status, None, _Prices(gdays))
    mon = out["ND"]["monitor"]
    assert out["ND"]["tier"] == 1 and len(mon["carried_firings"]) == 1 and mon["new_firings"] == []
    assert len(log.read_text().splitlines()) == 1                    # carried firings are never re-logged


def test_the_firings_log_is_validated_field_by_field(tmp_path):
    base = {"rule": "demotion", "at_event": 40, "event": {"signal_date": "2027-03-01", "ticker": "NVDA"},
            "after": "2026-11-27", "as_of": "2027-04-01"}
    f = tmp_path / "firings.jsonl"
    f.write_text(json.dumps(base) + "\n")
    assert len(P._persisted(f)) == 1
    for bad in ({"event": "T039"}, {"event": {"signal_date": "2027-03-01"}}, {"as_of": "2027-04-01T00:00:00+00:00"},
                {"after": None}, {"at_event": True}, {"at_event": 0}, {"rule": "other"}, {"as_of": "soon"}):
        f.write_text(json.dumps({**base, **bad}) + "\n")
        with pytest.raises(HoldoutLocked, match="line 1"):
            P._persisted(f)


def test_firings_after_as_of_or_from_another_count_are_not_merged(tmp_path, monkeypatch):
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    good, days = _trades([0.03] * 30)
    rows = [{"rule": "guard", "at_event": 25, "event": None, "after": "2026-11-27", "as_of": "2028-07-06"},
            {"rule": "guard", "at_event": 25, "event": None, "after": "2028-06-01", "as_of": "2028-06-20"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    _patch_events(monkeypatch, good)
    m = P.nd_monitor(None, _Prices(days), 1, as_of=pd.Timestamp("2028-07-03"), persist=False)
    assert not m["suspended"] and m["tier_effective"] == 1 and m["logged_firings"] == []
    seen = []
    late, late_days = _trades([0.03] * 30, start="2028-06-02")
    _patch_events(monkeypatch, late, seen)
    m = P.nd_monitor(None, _Prices(late_days), 2, after=pd.Timestamp("2028-06-01"), persist=False)
    assert seen == [pd.Timestamp("2028-06-01")] and m["suspended"] and m["tier_effective"] == 0


def test_live_after_a_read_counts_only_post_sample_events(tmp_path, monkeypatch):
    """The read's tier already counts every in-sample firing; live must not apply them again."""
    from fearsignal.trading import live
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    log.write_text(json.dumps({"rule": "demotion", "at_event": 40, "event": None, "after": "2026-11-27",
                               "as_of": "2028-01-10"}) + "\n")
    seen = []
    good, gdays = _trades([0.03] * 10, start="2028-06-02")
    _patch_events(monkeypatch, good, seen)
    status = {"ND": {"tier": 2, "why": "prospective read: P2-1 claimed",
                     "prospective_read": {"window": ["2026-11-30", "2028-07-03"],
                                          "monitors_count_signals_after": "2028-06-01"}}, "SR": {"tier": 0}}
    out = live.live_monitors(status, None, _Prices(gdays))
    assert seen == [pd.Timestamp("2028-06-01")] and out["ND"]["tier"] == 2
    seen.clear()
    before = {"ND": {"tier": 1, "why": "adopted"}, "SR": {"tier": 0}}
    out = live.live_monitors(before, None, _Prices(gdays))
    assert seen == [P.LAST_KNOWN] and out["ND"]["tier"] == 0                 # before the read it does count


def test_prospective_consequence_hands_live_the_post_sample_count(tmp_path, monkeypatch):
    from fearsignal import frozen
    from fearsignal.trading import live
    monkeypatch.setattr(P, "OUT", tmp_path)
    monkeypatch.setattr(P, "DECL", tmp_path / "decl.json")
    (tmp_path / "decl.json").write_text("{}")
    monkeypatch.setattr(frozen, "committed_spec_hash", lambda path=None: "abc")
    (tmp_path / "read.json").write_text(json.dumps({
        "declaration_sha256": "abc", "window": ["2026-11-30", "2028-07-03"], "last_countable_signal": "2028-06-01",
        "decision": {"ND_tier_after": 0, "ND_tier_after_review": 2, "why": "P2-1 claimed; Tier 2 waits"}}))
    nd = live._prospective_consequence({"tier": 1, "why": "adopted"})
    assert nd["tier"] == 0 and nd["prospective_read"]["monitors_count_signals_after"] == "2028-06-01"
    assert nd["prospective_read"]["tier_after_review"] == 2


def test_empty_trade_sets_do_not_crash(monkeypatch):
    assert P.episode_stats(pd.DataFrame(), pd.bdate_range("2027-01-01", periods=5))["n_events"] == 0
    assert P.episode_stats(pd.DataFrame([]), pd.bdate_range("2027-01-01", periods=5))["mean"] is None
    m = P.monitor(pd.DataFrame([]), pd.bdate_range("2027-01-01", periods=5), 0.02, 1)
    assert m["closed_events"] == 0 and m["tier_effective"] == 1
    from fearsignal.trading import registry
    days = P.exchange_sessions(P.LAST_KNOWN, 60)
    empty = engine.Result(pd.DataFrame(index=days), pd.DataFrame([]), pd.DataFrame([]))
    monkeypatch.setattr(registry, "run", lambda *a, **k: empty)
    out = P.closed_nd1_events(None, _Prices(days))
    assert len(out) == 0 and list(out.columns) == ["signal_date", "ticker", "excess_net"]
    from fearsignal.trading import backtest
    zero = pd.Series(0.0, index=days)
    monkeypatch.setattr(backtest, "run_window", lambda *a, **k: (empty, zero))
    r1 = P.p21(None, _Prices(days), days[0], days[-1])
    assert r1["per_event"]["n_events"] == 0 and not r1["claimed"]
    assert P.decide(r1, {"claimed": False, "switch_to_ewma": False}, 1, 0.01, False)["ND_tier_after"] == 0


def test_preflight_refusals(monkeypatch):
    env = P.environment()
    decl = {"src_tree": "aaa", "committed_inputs_sha256": {f: P._sha(f) for f in P.LOCKED_FILES},
            "environment": env}
    monkeypatch.setattr(P, "prior_reads", lambda: [])
    with pytest.raises(HoldoutLocked, match="tree"):
        P.preflight(decl, {"src_tree": "bbb"}, None, None)
    assert P.preflight(decl, {"src_tree": "aaa"}, None, None)["prior_reads"] == []
    bad = {**decl, "committed_inputs_sha256": {**decl["committed_inputs_sha256"], P.LOCKED_FILES[0]: "0" * 64}}
    with pytest.raises(HoldoutLocked, match="committed inputs"):
        P.preflight(bad, {"src_tree": "aaa"}, None, None)
    monkeypatch.setattr(P, "prior_reads", lambda: ["outputs/trading/prospective/RUNLOG.md"])
    with pytest.raises(HoldoutLocked, match="earlier prospective read"):
        P.preflight(decl, {"src_tree": "aaa"}, None, None)
    assert P.preflight(decl, {"src_tree": "aaa"}, "logged reason", None)
    other = {**decl, "environment": {**env, "packages": {**env["packages"], "pandas": "0.0"}}}
    monkeypatch.setattr(P, "prior_reads", lambda: [])
    with pytest.raises(HoldoutLocked, match="environment"):
        P.preflight(other, {"src_tree": "aaa"}, None, None)
    assert P.preflight(other, {"src_tree": "aaa"}, None, "rebuilt venv, logged")


def test_environment_policy(monkeypatch):
    """Python and the four numerical packages are checked; yfinance and the freeze are recorded."""
    env = P.environment()
    assert set(env["packages"]) == {"numpy", "pandas", "scipy", "pyarrow"} and "yfinance" in env["recorded"]
    assert env["python"].count(".") == 1
    monkeypatch.setattr(P, "prior_reads", lambda: [])
    base = {"src_tree": "aaa", "committed_inputs_sha256": {}, "environment": env}
    py = {**base, "environment": {**env, "python": "2.7"}}
    with pytest.raises(HoldoutLocked, match="python"):
        P.preflight(py, {"src_tree": "aaa"}, None, None)
    yf = {**base, "environment": {**env, "recorded": {"yfinance": "0.0.1"}, "freeze_sha256": "0" * 64}}
    rec = P.preflight(yf, {"src_tree": "aaa"}, None, None)["environment"]["differs_from_declaration"]
    assert rec["checked"] == {} and "yfinance" in rec["recorded"] and rec["freeze"]


def test_prior_reads_sees_runlog_and_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "RUNLOG", P.ROOT / "outputs" / "trading" / "prospective" / "RUNLOG.md")
    monkeypatch.setattr(P, "MARKER", tmp_path / "marker.jsonl")
    base = P.prior_reads()
    (tmp_path / "marker.jsonl").write_text("{}\n")
    assert len(P.prior_reads()) == len(base) + 1


def test_prior_reads_refuses_when_git_cannot_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", tmp_path)                       # not a git repository
    monkeypatch.setattr(P, "MARKER", tmp_path / "marker.jsonl")
    monkeypatch.setattr(P, "RUNLOG", tmp_path / "RUNLOG.md")
    with pytest.raises(HoldoutLocked, match="git"):
        P.prior_reads()


def test_one_read_at_a_time(tmp_path):
    lock = tmp_path / "read.lock"
    with P._exclusive(lock):
        with pytest.raises(HoldoutLocked, match="another prospective read"):
            with P._exclusive(lock):
                pass
    with P._exclusive(lock):                                       # released afterwards
        pass


def test_an_input_that_appears_mid_read_refuses(tmp_path, monkeypatch):
    f = tmp_path / "cal.json"
    monkeypatch.setattr(P, "live_inputs", lambda: {"cal": f})
    f.write_text("{}")
    with pytest.raises(HoldoutLocked, match="appeared"):
        P._copy_inputs(tmp_path / "copy", {"cal": None})


def test_the_read_needs_fcntl(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(HoldoutLocked, match="POSIX"):
        with P._exclusive(tmp_path / "lock"):
            pass


def test_tree_on_disk_must_be_heads(tmp_path, monkeypatch):
    import subprocess
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(P.ROOT), str(clone)], check=True)
    monkeypatch.setattr(P, "ROOT", clone)
    P.tree_on_disk_is_head()                                   # a fresh checkout of HEAD passes
    f = clone / "src" / "fearsignal" / "trading" / "gates.py"
    subprocess.run(["git", "update-index", "--assume-unchanged", "src/fearsignal/trading/gates.py"], cwd=clone, check=True)
    f.write_text(f.read_text() + "\n# changed\n")
    assert subprocess.run(["git", "status", "--porcelain"], cwd=clone, capture_output=True, text=True).stdout == ""
    with pytest.raises(HoldoutLocked, match="not HEAD's"):
        P.tree_on_disk_is_head()


def test_code_state_refuses_when_git_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "ROOT", tmp_path)            # not a git repository
    with pytest.raises(HoldoutLocked, match="git"):
        protocol.code_state()


def test_a_corrupt_firings_log_refuses(tmp_path):
    log = tmp_path / "firings.jsonl"
    log.write_text(json.dumps({"rule": "guard", "at_event": 25, "event": None, "after": "2026-11-27",
                               "as_of": "2027-02-01"}) + "\n{\"rule\": \"dem")
    with pytest.raises(HoldoutLocked, match="line 2"):
        P._persisted(log)


def _calendar(months, names=134, fetched="2028-07-10T00:00:00Z"):
    rows = []
    for m in months:
        p = pd.Period(m, "M")
        first = p.asfreq("Q").asfreq("M", "s") == p          # every name reports in a quarter's first month
        for i in range(names if first else 6):
            rows.append({"symbol": f"S{i}", "report": {"date": str(p.start_time.date() + pd.Timedelta(days=9)),
                                                       "timing": "pm", "verified": True}})
    return {"fetched_utc": fetched, "windows": [str(pd.Period(m, "M").start_time.date()) for m in months], "rows": rows}


def test_calendar_coverage(tmp_path):
    f = tmp_path / "cal.json"
    a, b = pd.Timestamp("2026-11-30"), pd.Timestamp("2028-07-03")
    months = [str(m) for m in pd.period_range("2026-08", "2028-07", freq="M")]
    f.write_text(json.dumps(_calendar(months)))
    assert P.calendar_covers(f, a, b) == (True, "covered")
    f.write_text(json.dumps(_calendar([m for m in months if m != "2027-06"])))
    ok, why = P.calendar_covers(f, a, b)
    assert not ok and "2027-06" in why
    assert not P.calendar_covers(tmp_path / "missing.json", a, b)[0]
    doc = _calendar(months)
    doc["rows"] = []                                               # windows claimed, no data: not covered
    f.write_text(json.dumps(doc))
    ok, why = P.calendar_covers(f, a, b)
    assert not ok and "report rows" in why
    f.write_text(json.dumps(_calendar(months, names=100)))         # most names missing in every quarter
    ok, why = P.calendar_covers(f, a, b)
    assert not ok and "of the universe reports" in why
    f.write_text(json.dumps(_calendar(months, fetched="2028-06-30T00:00:00Z")))
    ok, why = P.calendar_covers(f, a, b)
    assert not ok and "not after the sample" in why
    for broken in ('{"windows": [', '["2027-01-01"]', '{"windows": [{"m": 1}]}', '{"windows": ["not a date"]}'):
        f.write_text(broken)
        ok, why = P.calendar_covers(f, a, b)
        assert not ok and "unreadable" in why
    # it never raises: a null or empty fetch time, or a report date with a time zone
    for fetched in (None, ""):
        f.write_text(json.dumps(_calendar(months, fetched=fetched)))
        ok, why = P.calendar_covers(f, a, b)
        assert not ok
    doc = _calendar(months)
    doc["rows"][0]["report"]["date"] = "2026-08-10T16:00:00-04:00"
    f.write_text(json.dumps(doc))
    assert P.calendar_covers(f, a, b) == (True, "covered")
    # the month the sample ends in is not complete, and no event uses it: it needs no rows
    doc = _calendar(months)
    doc["rows"] = [r for r in doc["rows"] if not r["report"]["date"].startswith("2028-07")]
    f.write_text(json.dumps(doc))
    assert P.calendar_covers(f, a, b) == (True, "covered")


def test_cli_passes_every_declared_flag(monkeypatch):
    from fearsignal import cli
    got = {}
    monkeypatch.setattr(P, "read", lambda *a: got.setdefault("args", a) and {})
    cli.main(["trading-prospective", "--rerun-reason", "r", "--env-reason", "e",
              "--closed", "2027-06-08", "--closed", "2027-06-09", "--calendar-reason", "c",
              "--without-calendar", "w", "--held", "2027-08-02", "--exited", "SNDK=2027-05-04",
              "--exit-reason", "x"])
    assert got["args"] == ("r", "e", ["2027-06-08", "2027-06-09"], "c", "w", ["2027-08-02"], ["SNDK=2027-05-04"], "x")


def test_declaration_record_refuses_an_uncommitted_input(monkeypatch):
    head = P._git("rev-parse", "HEAD").strip()
    monkeypatch.setattr(protocol, "code_state", lambda: {"head": head,
                                                         "src_tree": P._git("rev-parse", "HEAD:src/fearsignal").strip()})
    monkeypatch.setattr(P, "tree_on_disk_is_head", lambda: None)   # tested on its own above
    real = P._sha
    monkeypatch.setattr(P, "_sha", lambda f: "0" * 64 if f == P.LOCKED_FILES[0] else real(f))
    with pytest.raises(HoldoutLocked, match="differs from its content"):
        P.declaration_record(head)


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_p21_reproduces_the_v1_holdout_read():
    """P2-1 is the v1 gate statistic: on the 2026 window it must equal the recorded holdout read."""
    from fearsignal.trading import backtest
    rf, prices = backtest.load_inputs()
    r = P.p21(rf, prices, *gates.HOLDOUT)
    h = json.loads((protocol.OUT / "holdout" / "holdout_results.json").read_text())["ND.ND1"]["stats"]
    assert r["gate_series"]["t"] == pytest.approx(h["t"], rel=1e-9)
    assert r["gate_series"]["mean_daily"] == pytest.approx(h["mean_daily"], rel=1e-9)
    assert r["per_event"]["n_events"] == h["n_events"]


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_p22_path_reproduces_the_2026_qlike_check():
    from fearsignal.trading import backtest, sizing
    rf, _ = backtest.load_inputs()
    cal = json.loads((protocol.OUT / "sizing_calibration.json").read_text())
    q = sizing.qlike_oos(rf, sizing.load_refits(), cal["kappa"], cal["kappa_ewma"], *gates.HOLDOUT, hs=(20,))[20]
    want = json.loads((protocol.OUT / "sizing_qlike_2026.json").read_text())
    w = want["oos_2026"]["20"]
    assert q["diff_mean"] == pytest.approx(w["diff_mean"], rel=1e-9) and q["n_days"] == w["n_days"]


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_p22_itself_on_the_frozen_v3_branch():
    """The read's own call: no refits, frozen v3's A and s, p = Phi(t), the declared switch rule."""
    from scipy import stats
    from fearsignal import frozen
    from fearsignal.trading import backtest, sizing
    rf, _ = backtest.load_inputs()
    cal = json.loads((protocol.OUT / "sizing_calibration.json").read_text())
    spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())["stock_model"]
    r = P.p22(rf, spec3["A"], spec3["s"], cal["kappa"], cal["kappa_ewma"], *gates.HOLDOUT)
    q = sizing.qlike_oos(rf, [], cal["kappa"], cal["kappa_ewma"], *gates.HOLDOUT, hs=(20,),
                         A_live=spec3["A"], s_live=spec3["s"])[20]
    pit = sizing.qlike_oos(rf, sizing.load_refits(), cal["kappa"], cal["kappa_ewma"], *gates.HOLDOUT, hs=(20,))[20]
    assert r["diff_mean"] == q["diff_mean"] and r["n_days"] == q["n_days"] == pit["n_days"]
    assert r["diff_mean"] != pit["diff_mean"]                     # frozen v3, not the PIT refits
    assert r["p_one_sided"] == pytest.approx(stats.norm.cdf(r["t"])) and np.isfinite(r["t"])
    assert r["switch_to_ewma"] == (r["diff_mean"] > r["diff_se"])


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_ir_post_all_refuses_overlapping_windows():
    from fearsignal.trading import backtest
    rf, prices = backtest.load_inputs()
    with pytest.raises(RuntimeError, match="two windows"):
        P.ir_post_all(rf, prices, pd.Timestamp("2026-06-01"), gates.HOLDOUT[1])


@pytest.mark.skipif(not HAVE_INPUTS, reason="needs the locked inputs")
def test_ir_post_all_with_no_prospective_events(monkeypatch):
    from fearsignal.trading import backtest
    rf, prices = backtest.load_inputs()
    real = backtest.run_window
    empty = engine.Result(pd.DataFrame(), pd.DataFrame([]), pd.DataFrame([]))

    def fake(v, rf_, prices_, a, b, *k, **kw):
        return (empty, pd.Series(dtype=float)) if rf_ is None else real(v, rf_, prices_, a, b, *k, **kw)
    monkeypatch.setattr(backtest, "run_window", fake)
    out = P.ir_post_all(None, None, pd.Timestamp("2026-11-30"), pd.Timestamp("2028-07-03"))
    assert out["n_events"]["prospective"] == 0 and out["n_events"]["dev"] > 0 and np.isfinite(out["IR_post"])


def _pr(**kw):
    return {"window": ["2026-11-30", "2028-07-03"], "monitors_count_signals_after": "2028-06-01",
            "read_closed_events": 100, "read_demotions_at": [], **kw}


def test_interim_firings_on_in_sample_events_are_the_reads():
    """A firing logged after the sample's end on an in-sample event was judged by the read (round 4)."""
    on = lambda d, k, rule="demotion": {"rule": rule, "at_event": k, "after": "2026-11-27", "as_of": "2028-07-06",
                                        "event": {"signal_date": d, "ticker": "NVDA"}}
    logged = [on("2028-06-01", 100),                                 # in-sample event: the read's
              on("2028-06-10", 104, "guard"),                        # a post-sample event: carried
              {**on("2028-06-12", 106), "as_of": "2028-07-03"},      # logged by the end: the read's
              {**on("2028-06-15", 108), "event": None}]              # no identity: placed by at_event > 100
    out = P.interim_firings(logged, _pr())
    assert [(f["rule"], f["at_event"]) for f in out] == [("guard", 104), ("demotion", 108)]
    # a demotion within 40 events of one the read counted is the same demotion
    assert [f["at_event"] for f in P.interim_firings([on("2028-06-10", 104)], _pr(read_demotions_at=[90]))] == []
    assert [f["at_event"] for f in P.interim_firings([on("2028-06-10", 140)], _pr(read_demotions_at=[90]))] == [140]


def test_a_repeated_log_line_counts_once(tmp_path, monkeypatch):
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    _dev_mean(monkeypatch, tmp_path, -1.0)
    tr, days = _exact([0.01] * 100)
    line = {"rule": "demotion", "at_event": 46, "after": "2026-11-27", "as_of": "2027-06-01",
            "event": {"signal_date": str(tr.signal_date[45].date()), "ticker": "T45"}}
    log.write_text((json.dumps(line) + "\n") * 2)                   # two runs appended the same firing
    _patch_events(monkeypatch, tr)
    m = P.nd_monitor(None, _Prices(days), 2)
    assert m["demotions"] == 1 and m["tier_effective"] == 1 and not m["pending_review"]


def test_an_append_starts_on_a_fresh_line(tmp_path, monkeypatch):
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    log.write_text('{"partial": 1}')                                 # no trailing newline
    P._append(['{"a": 1}', '{"b": 2}'])
    assert log.read_text().splitlines() == ['{"partial": 1}', '{"a": 1}', '{"b": 2}']


def test_firings_of_no_known_count_refuse(tmp_path):
    f = tmp_path / "firings.jsonl"
    base = {"rule": "guard", "at_event": 25, "event": None, "after": "2026-11-27", "as_of": "2027-04-01"}
    for bad in ("2026-11-27T09:30", "2026", "27/11/2026"):
        f.write_text(json.dumps({**base, "after": bad}) + "\n")
        with pytest.raises(HoldoutLocked, match="YYYY-MM-DD"):
            P._persisted(f)
    f.write_text(json.dumps({**base, "after": "2027-01-15"}) + "\n")
    logged = P._persisted(f)
    with pytest.raises(HoldoutLocked, match="no known count"):
        P.check_counts(logged, {P.LAST_KNOWN})
    P.check_counts(logged, {P.LAST_KNOWN, pd.Timestamp("2027-01-15")})


def test_a_hidden_change_to_a_committed_file_is_caught(tmp_path, monkeypatch):
    import subprocess
    from fearsignal import frozen
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(P.ROOT), str(clone)], check=True)
    f = clone / "config" / "frozen_v3.json"
    monkeypatch.setattr(frozen, "ROOT", clone)
    assert frozen.committed_spec_hash(f)                           # clean: passes
    subprocess.run(["git", "update-index", "--skip-worktree", "config/frozen_v3.json"], cwd=clone, check=True)
    f.write_text(f.read_text().replace("{", "{ ", 1))
    with pytest.raises(HoldoutLocked, match="not the committed file"):
        frozen.committed_spec_hash(f)
    # code_state sees untracked files whatever status.showUntrackedFiles says
    subprocess.run(["git", "update-index", "--no-skip-worktree", "config/frozen_v3.json"], cwd=clone, check=True)
    subprocess.run(["git", "checkout", "-q", "--", "config/frozen_v3.json"], cwd=clone, check=True)
    subprocess.run(["git", "config", "status.showUntrackedFiles", "no"], cwd=clone, check=True)
    (clone / "src" / "sitecustomize.py").write_text("x = 1\n")
    monkeypatch.setattr(protocol, "ROOT", clone)
    with pytest.raises(HoldoutLocked, match="sitecustomize"):
        protocol.code_state()


# ----------------------------------------------------------------------------- round 5

def _recorded_read(tmp_path, monkeypatch, decision=None, last="2028-06-01", through="2028-07-07"):
    """A completed read as read() records it: outputs, a git-ignored copy, and the marker's records."""
    from fearsignal import frozen
    out, raw = tmp_path / "out", tmp_path / "raw"
    out.mkdir()
    (raw / "prospective_reads" / "20280710T120000Z").mkdir(parents=True)
    monkeypatch.setattr(P, "OUT", out)
    monkeypatch.setattr(P, "MARKER", raw / "prospective_read_marker.jsonl")
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "DECL", tmp_path / "decl.json")
    (tmp_path / "decl.json").write_text("{}")
    monkeypatch.setattr(frozen, "committed_spec_hash", lambda path=None: "abc")
    res = {"declaration_sha256": "abc", "window": ["2026-11-30", "2028-07-03"], "last_countable_signal": last,
           "data_through": through,
           "decision": decision or {"ND_tier_after": 2, "ND_tier_after_review": None, "why": "P2-1 claimed"},
           "monitor_at_end": {"closed_events": 120, "demotions_counted": [60]}}
    name = "read_20280710T120000Z.json"
    protocol.write_json(out / name, res)
    protocol.write_json(out / "read.json", res)
    copy = raw / "prospective_reads" / "20280710T120000Z" / P.RESULT_COPY
    copy.write_bytes((out / name).read_bytes())
    sha = P._sha(out / name)
    P.MARKER.write_text(json.dumps({"event": "read started", "when_utc": "2028-07-10T12:00:00+00:00",
                                    "last_countable_signal": last}) + "\n"
                        + json.dumps({"event": "read completed", "file": name, "sha256": sha,
                                      "copy": str(copy.relative_to(tmp_path)), "last_countable_signal": last,
                                      "data_through": through, "decision": res["decision"]}) + "\n")
    return out, copy


def test_the_read_record_survives_a_checkout_that_removes_outputs(tmp_path, monkeypatch):
    """Round 5: after the declared in-place checkout deletes the committed read files, the post-read
    count is still known and live applies the read from its git-ignored copy."""
    from fearsignal.trading import live
    out, copy = _recorded_read(tmp_path, monkeypatch)
    for f in out.iterdir():
        f.unlink()                                                 # git checkout <declaration commit>
    assert P.counts_of_reads() == ["2028-06-01"]
    P.check_counts([{"rule": "guard", "at_event": 25, "event": None, "after": "2028-06-01",
                     "as_of": "2028-11-01"}], {P.LAST_KNOWN} | {pd.Timestamp(c) for c in P.counts_of_reads()})
    nd = live._prospective_consequence({"tier": 1, "why": "adopted"})
    assert nd["tier"] == 2 and nd["why"] == "prospective read: P2-1 claimed"
    assert "copy" in nd["prospective_read"]["source"] and nd["prospective_read"]["data_through"] == "2028-07-07"
    copy.unlink()                                                 # and the copy is gone too: refuse, never fall back
    with pytest.raises(HoldoutLocked, match="completed prospective read is recorded"):
        live._prospective_consequence({"tier": 1, "why": "adopted"})


def test_a_stale_read_json_never_hides_a_later_read(tmp_path, monkeypatch):
    from fearsignal.trading import live
    out, _ = _recorded_read(tmp_path, monkeypatch)
    older = json.loads((out / "read.json").read_text())
    older["decision"] = {"ND_tier_after": 0, "ND_tier_after_review": None, "why": "IR_post <= 0"}
    (out / "read.json").write_text(json.dumps(older))             # an older commit's read.json
    nd = live._prospective_consequence({"tier": 1, "why": "adopted"})
    assert nd["tier"] == 2 and "copy" in nd["prospective_read"]["source"]


def test_live_refuses_without_the_declaration_once_a_read_is_recorded(tmp_path, monkeypatch):
    from fearsignal.trading import live
    _recorded_read(tmp_path, monkeypatch)
    (tmp_path / "decl.json").unlink()
    with pytest.raises(HoldoutLocked, match="not in this checkout"):
        live._prospective_consequence({"tier": 1, "why": "adopted"})


def test_a_corrupt_marker_refuses(tmp_path, monkeypatch):
    _recorded_read(tmp_path, monkeypatch)
    with open(P.MARKER, "a") as fh:
        fh.write("{not json\n")
    with pytest.raises(HoldoutLocked, match="line 3"):
        P.completed_reads()


def test_interim_firings_stop_at_the_reads_data():
    """Round 5: a pre-read-count firing computed on data the read never had is no interim firing."""
    f = {"rule": "guard", "at_event": 104, "after": "2026-11-27", "event": {"signal_date": "2028-06-10", "ticker": "AMD"}}
    assert len(P.interim_firings([{**f, "as_of": "2028-07-07"}], _pr(data_through="2028-07-07"))) == 1
    assert P.interim_firings([{**f, "as_of": "2028-09-01"}], _pr(data_through="2028-07-07")) == []


def test_the_read_counts_an_in_sample_firing_logged_after_the_end(tmp_path, monkeypatch):
    """Round 5: live skipped the sample's last sessions and logged an in-sample demotion afterwards; a
    revision then removed the crossing. The firing stands: the read counts it."""
    _dev_mean(monkeypatch, tmp_path, -1.0)
    tr, days = _exact([0.01] * 100)                                # nothing fires on the read's data
    f = {"rule": "demotion", "at_event": 95, "after": "2026-11-27", "as_of": "2028-07-06",
         "event": {"signal_date": str(tr.signal_date[94].date()), "ticker": "T94"}}
    _patch_events(monkeypatch, tr)
    end = pd.Timestamp("2028-07-03")
    last = pd.Timestamp(tr.signal_date.iloc[-1])
    m = P.nd_monitor(None, _Prices(days), 2, as_of=end, persist=False, logged=[f], insample_through=last)
    assert m["demotions_counted"] == [95] and m["tier_effective"] == 1
    m = P.nd_monitor(None, _Prices(days), 2, as_of=end, persist=False, logged=[f])     # without the rule
    assert m["demotions_counted"] == [] and m["tier_effective"] == 2


def test_concurrent_live_runs_log_one_demotion(tmp_path, monkeypatch):
    """Round 5: the log is read, checked, recomputed and appended under one lock. Two runs on caches one
    revision apart would otherwise both log a demotion, one event apart."""
    import threading
    import time
    from fearsignal.trading import live
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    _dev_mean(monkeypatch, tmp_path, -1.0)
    vals = [0.0] * 39 + [-0.01] * 21
    a, days = _exact(vals)
    b = a.copy()
    b.loc[30, "excess_net"] = -0.03                               # one revised event: B demotes one event earlier
    assert P.monitor(a, days, -1.0, 2)["demotions_at"][0] != P.monitor(b, days, -1.0, 2)["demotions_at"][0]
    monkeypatch.setattr(P, "closed_nd1_events", lambda rf, prices, as_of=None, after=P.LAST_KNOWN: rf)
    real_append = P._append

    def slow_append(lines):
        time.sleep(0.4)                                            # the other run reads the log meanwhile
        real_append(lines)
    monkeypatch.setattr(P, "_append", slow_append)
    status = lambda: {"ND": {"tier": 2, "why": "adopted"}, "SR": {"tier": 0}}
    outs = {}
    ts = [threading.Thread(target=lambda k=k, ev=ev: outs.__setitem__(k, live.live_monitors(status(), ev, _Prices(days))))
          for k, ev in (("A", a), ("B", b))]
    for t in ts:
        t.start()
        time.sleep(0.1)
    for t in ts:
        t.join()
    lines = log.read_text().splitlines()
    assert len(lines) == 1, lines


def test_a_run_on_an_older_cache_logs_nothing(tmp_path, monkeypatch):
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    _dev_mean(monkeypatch, tmp_path, -1.0)
    tr, days = _exact([0.0] * 39 + [-0.01] * 21)
    newer = {"rule": "guard", "at_event": 25, "event": None, "after": "2026-11-27",
             "as_of": str((days[-1] + pd.Timedelta(days=7)).date())}
    log.write_text(json.dumps(newer) + "\n")
    _patch_events(monkeypatch, tr)
    m = P.nd_monitor(None, _Prices(days), 2)
    assert m["suspended"] and m["new_firings"] and "newer cache" in m["not_logged"]
    assert len(log.read_text().splitlines()) == 1


def test_an_ignored_untracked_file_under_src_refuses(tmp_path, monkeypatch):
    """Round 5: ignore rules (info/exclude, a nested .gitignore, core.excludesFile) cannot hide a file
    Python would import ahead of a tracked module."""
    import subprocess
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(P.ROOT), str(clone)], check=True)
    monkeypatch.setattr(protocol, "ROOT", clone)
    monkeypatch.setattr(P, "ROOT", clone)
    protocol.code_state()
    P.tree_on_disk_is_head()
    shadow = clone / "src" / "fearsignal" / "trading" / "calendar"
    shadow.mkdir()
    (shadow / "__init__.py").write_text("NYSE_HOLIDAYS = []\n")
    with open(clone / ".git" / "info" / "exclude", "a") as fh:
        fh.write("src/fearsignal/trading/calendar/\n")
    assert subprocess.run(["git", "status", "--porcelain", "-uall"], cwd=clone, capture_output=True,
                          text=True).stdout == ""                 # git status sees nothing
    with pytest.raises(HoldoutLocked, match="untracked"):
        protocol.code_state()
    with pytest.raises(HoldoutLocked, match="untracked"):
        P.tree_on_disk_is_head()
    (shadow / "__init__.py").unlink()
    (shadow / ".gitignore").write_text("*\n")                       # hides itself
    with pytest.raises(HoldoutLocked, match="untracked"):
        protocol.code_state()
    (shadow / ".gitignore").unlink()
    pyc = clone / "src" / "fearsignal" / "__pycache__"
    pyc.mkdir(exist_ok=True)
    (pyc / "x.cpython-313.pyc").write_bytes(b"\0")                  # a bytecode cache entry is tolerated
    protocol.code_state()


def test_a_crlf_file_committed_as_is_is_its_own_bytes(tmp_path, monkeypatch):
    """Round 5: the disk-vs-HEAD comparison hashes raw bytes (--no-filters), so an end-of-line setting
    neither refuses a committed CRLF file nor lets converted bytes pass."""
    import subprocess
    from fearsignal import frozen
    repo = tmp_path / "r"
    (repo / "config").mkdir(parents=True)
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.com")
    run("config", "user.name", "t")
    (repo / "config" / "x.json").write_bytes(b'{"a": 1}\r\n')
    run("add", ".")
    run("commit", "-qm", "x")
    run("config", "core.autocrlf", "input")
    monkeypatch.setattr(frozen, "ROOT", repo)
    assert frozen.committed_spec_hash(repo / "config" / "x.json")


def test_the_refresh_default_ends_at_the_latest_final_session():
    """Round 5: both refreshes default to the day after the latest session whose close plus 30 minutes
    has passed (New York time). Two commands started on either side of that time can still end on
    different sessions (round 6), which is why `fearsignal refresh` reads the clock once for both."""
    assert calendar.end_exclusive_now("2026-11-30T21:20Z") == "2026-11-30"   # 16:20 New York: not final yet
    assert calendar.end_exclusive_now("2026-11-30T21:31Z") == "2026-12-01"
    assert calendar.end_exclusive_now("2026-12-01T03:00Z") == "2026-12-01"   # 22:00 New York, same day
    assert calendar.end_exclusive_now("2026-11-27T18:31Z") == "2026-11-28"   # a half day closes at 13:00
    assert calendar.end_exclusive_now("2026-11-26T22:00Z") == "2026-11-26"   # Thanksgiving: no session


def test_the_closure_table_matches_the_vendors_history():
    if not (protocol.RAW / "trade_ohlcv.parquet").exists():
        pytest.skip("needs the locked inputs")
    d = pd.DatetimeIndex(sorted(pd.to_datetime(pd.read_parquet(protocol.RAW / "trade_ohlcv.parquet",
                                                               columns=["date"])["date"]).unique()))
    wk = pd.bdate_range(d.min(), d.max())
    assert wk[calendar.scheduled(wk)].equals(d)


# ----------------------------------------------------------------------------- round 6

def test_declared_exits_lower_the_floor_never_below_75_percent():
    d = _dates(410)
    sess = P.sample_sessions()
    counts = pd.Series(134, index=d)
    gone = {f"N{i}": sess[100 + i] for i in range(14)}
    later = d > sess[113]
    counts[later] = 120                                             # 14 names left the market
    with pytest.raises(HoldoutLocked, match="too few names"):
        P.window(d, counts)                                         # undeclared: refused
    assert P.window(d, counts, exits=gone)[2].size == 400            # declared: 0.9 x 120 = 108
    f = P.name_floor(sess, {f"N{i}": sess[10] for i in range(60)})
    assert f.iloc[-1] == pytest.approx(0.75 * 134)                  # never below 75% of the universe


def test_a_declared_exit_must_be_the_names_last_bar():
    sess = P.sample_sessions()
    idx = sess[:50]
    price = pd.DataFrame(True, index=idx, columns=["NVDA", "AMD"])
    price.loc[idx[30]:, "AMD"] = False                              # AMD's last bar: idx[29]
    panel = price.copy()
    P.check_exits({"AMD": idx[29]}, price, panel, sess[-1])
    for bad in (idx[28], idx[31]):
        with pytest.raises(HoldoutLocked, match="last usable bar"):
            P.check_exits({"AMD": bad}, price, panel, sess[-1])
    with pytest.raises(HoldoutLocked, match="last usable bar"):
        P.check_exits({"NVDA": idx[29]}, price, panel, sess[-1])      # it still trades
    assert P.parse_exits(["AMD=2027-01-05"]) == {"AMD": pd.Timestamp("2027-01-05")}
    for bad in (["XXXX=2027-01-05"], ["AMD=2027-1-5"], ["AMD=2027-01-05", "AMD=2027-01-06"]):
        with pytest.raises(HoldoutLocked):
            P.parse_exits(bad)


def test_the_calendar_quarter_rule_leaves_out_declared_exits(tmp_path):
    f = tmp_path / "c.json"
    months = pd.period_range("2026-08", "2028-07", freq="M")
    rows = []
    for m in months:
        for i in range(120):
            rows.append({"symbol": f"S{i}", "report": {"date": str((m.start_time + pd.Timedelta(days=10)).date())}})
    f.write_text(json.dumps({"fetched_utc": "2028-07-10T00:00:00Z", "windows": [str(m.start_time.date()) for m in months],
                             "rows": rows}))
    start, end = pd.Timestamp("2026-11-30"), pd.Timestamp("2028-07-03")
    ok, why = P.calendar_covers(f, start, end)
    assert not ok and "quarters" in why
    exits = {f"X{i}": pd.Timestamp("2026-12-01") for i in range(14)}
    assert P.calendar_covers(f, start, end, exits) == (True, "covered")


def test_coverage_counts_an_exited_name_up_to_its_exit():
    sess = P.sample_sessions()
    ok = pd.DataFrame(True, index=sess, columns=["NVDA", "AMD"])
    ok.loc[sess[200]:, "AMD"] = False
    rep = P.coverage_report(sess, {"x": ok}, exits={"AMD": sess[199]})["x"]
    assert rep["share_of_sessions_by_name"]["AMD"] == 1.0 and "AMD" not in rep["names_below_90pct_of_sessions"]


def test_a_torn_write_is_completed(tmp_path, monkeypatch):
    """Round 6: a short write is retried until every byte is on disk."""
    import os
    f = tmp_path / "m.jsonl"
    real = os.write
    monkeypatch.setattr(os, "write", lambda fd, b: real(fd, bytes(b[:7])))
    P._append_record(f, json.dumps({"event": "read started", "x": "y" * 100}))
    P._append_record(f, json.dumps({"event": "read completed"}))
    assert [json.loads(x)["event"] for x in f.read_text().splitlines()] == ["read started", "read completed"]



# ----------------------------------------------------------------------------- round 7

def test_an_exit_is_judged_on_the_price_caches_usable_bars():
    """Round 7: a last row with a close but no open is not a usable bar of the price cache."""
    idx = P.sample_sessions()[:20]
    ac = pd.DataFrame(1.0, index=idx, columns=["AMD"])
    ao = ac.copy()
    ac.loc[idx[11]:, "AMD"] = np.nan
    ao.loc[idx[10]:, "AMD"] = np.nan                                 # idx[10]: a close, no open
    bars = P.price_bars(type("Px", (), {"adj_close": ac, "adj_open": ao})())
    P.check_exits({"AMD": idx[9]}, bars, bars, idx[-1])
    with pytest.raises(HoldoutLocked):
        P.check_exits({"AMD": idx[10]}, bars, bars, idx[-1])


def test_the_log_lock_refuses_clearly_without_fcntl(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_fcntl(name, *a, **k):
        if name == "fcntl":
            raise ImportError("no fcntl here")
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_fcntl)
    with pytest.raises(HoldoutLocked, match="POSIX"):
        with P._log_lock():
            pass


def test_an_interim_demotion_is_placed_in_the_reads_sequence():
    """Round 7: live logged its demotion at its own index (one early event fewer than the read had);
    placed by the event it fired on, it sits exactly 40 after the read's demotion and is carried."""
    post, _ = _exact([0.0] * 50)
    post["signal_date"] = pd.bdate_range("2028-06-05", periods=50)
    ev = {"signal_date": str(post.signal_date[31].date()), "ticker": post.ticker[31]}
    f = {"rule": "demotion", "at_event": 131, "after": "2026-11-27", "as_of": "2028-07-20", "event": ev}
    pr = _pr(read_closed_events=100, read_demotions_at=[92])
    assert P.interim_firings([f], pr) == []                         # by its logged index: 131 - 92 = 39
    assert P.interim_firings([f], pr, post) == [f]                  # by its event: 100 + 32 - 92 = 40


def test_torn_records_name_the_repair_never_a_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MARKER", tmp_path / "marker.jsonl")
    (tmp_path / "marker.jsonl").write_text('{"event": "read started"}\n{"event": "read compl')
    with pytest.raises(HoldoutLocked) as e:
        P.completed_reads()
    msg = str(e.value)
    assert "line 2" in msg and "cut short" in msg and "Repair that line" in msg and "never restore" in msg
    log = tmp_path / "firings.jsonl"
    monkeypatch.setattr(P, "MONITOR_LOG", log)
    log.write_text('{"rule": "guard", "at_ev')
    with pytest.raises(HoldoutLocked) as e:
        P._persisted(log)
    assert "delete only that line" in str(e.value) and "Never replace the log" in str(e.value)
    with pytest.raises(HoldoutLocked) as e:
        P.check_counts([{"rule": "guard", "at_event": 25, "event": None, "after": "2027-01-15",
                         "as_of": "2027-04-01"}], {P.LAST_KNOWN})
    assert "restore data/raw from" not in str(e.value) and "Never restore" in str(e.value)


def test_the_archive_is_described_on_declared_dates(tmp_path, monkeypatch):
    from fearsignal import archive, universe
    monkeypatch.setattr(archive, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(universe, "tickers", lambda: ["AAA", "BBB"])
    monkeypatch.setattr(archive, "_now", lambda: pd.Timestamp("2031-01-02 12:00", tz="UTC"))
    days = pd.bdate_range("2027-06-01", "2027-06-10")
    rows = []
    for t in ("AAA", "BBB"):
        rows.append(pd.DataFrame({"date": days, "ticker": t, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0,
                                  "adj_close": 10.0, "volume": 1e6}))
    trade = pd.concat(rows, ignore_index=True)
    trade.loc[(trade.ticker == "BBB") & (trade.date == pd.Timestamp("2027-06-08")), ["high", "low", "volume"]] = [10.0, 10.0, 0.0]
    archive.update(trade, "trade")
    archive.update(trade[["date", "ticker", "adj_close", "close", "low"]], "live")
    got = P.archive_bars_on(pd.DatetimeIndex(["2027-06-08"]))
    assert got == {"2027-06-08": {"live": 2, "trade": 2, "trade_bars_that_traded": 1}}
