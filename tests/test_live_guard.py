import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load("guard", "research/live/guard.py")
AL = _load("alarm", "research/live/alarm.py")

from fearsignal import features, forecast  # noqa: E402
from fearsignal.data import Panel  # noqa: E402


def _panel(dates, n=3, holes=()):
    T = len(dates)
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, n)), axis=0))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.01, (T, n))))
    for (t, j) in holes:
        c[t, j] = np.nan
        lo[t, j] = np.nan
    return Panel(pd.DatetimeIndex(dates), [f"S{j}" for j in range(n)], c.copy(), c.copy(), lo)


def test_gap_mask_marks_only_post_freeze_bars_that_follow_a_missing_session():
    dates = pd.bdate_range("2026-11-16", "2026-12-04")
    dates = dates[dates != pd.Timestamp("2026-11-26")]               # Thanksgiving: not a session
    i = {d: k for k, d in enumerate(dates)}
    p = _panel(dates, holes=[(i[pd.Timestamp("2026-11-18")], 0),     # in sample: reported, not masked
                             (i[pd.Timestamp("2026-11-24")], 1), (i[pd.Timestamp("2026-11-25")], 1),
                             (i[pd.Timestamp("2026-12-01")], 2)])
    m, info = G.gap_mask(p)
    got = {(r["ticker"], r["date"], r["sessions_spanned"]) for r in info["masked"]}
    assert got == {("S1", "2026-11-27", 3), ("S2", "2026-12-02", 2)}
    assert m.sum() == 2 and m[i[pd.Timestamp("2026-11-27")], 1] and m[i[pd.Timestamp("2026-12-02")], 2]
    assert [(r["ticker"], r["date"]) for r in info["in_sample_gaps"]] == [("S0", "2026-11-19")]
    # the Thanksgiving holiday itself is not a gap: 11-25 -> 11-27 is one session for S0 and S2
    assert not m[i[pd.Timestamp("2026-11-27")], 0] and not m[i[pd.Timestamp("2026-11-27")], 2]
    assert info["sessions_without_any_bar"] == [] and info["unscheduled_panel_dates"] == []


def test_a_session_missing_for_every_name_and_a_stray_date_are_reported():
    dates = pd.bdate_range("2026-11-30", "2026-12-04")
    p = _panel(dates.delete(2))                                      # 12-02 absent from every name
    _, info = G.gap_mask(p)
    assert info["sessions_without_any_bar"] == ["2026-12-02"]
    assert {r["date"] for r in info["masked"]} == {"2026-12-03"}
    _, info = G.gap_mask(p, closed=["2026-12-02"])                   # declared closed: no gap at all
    assert info["sessions_without_any_bar"] == [] and info["masked"] == []
    q = _panel(pd.DatetimeIndex(["2026-12-24", "2026-12-25", "2026-12-28"]))
    assert G.gap_mask(q)[1]["unscheduled_panel_dates"] == ["2026-12-25"]


def test_masked_sets_the_stock_day_missing_and_leaves_the_rest():
    dates = pd.bdate_range("2023-01-03", periods=200)
    p = _panel(dates, n=2)
    f = features.compute(p)
    m = np.zeros(f.obs.x.shape, bool)
    m[150, 0] = True
    g = G.masked(f, m)
    assert g.obs.kind[150, 0] == features.MISSING and np.isnan(g.obs.x[150, 0]) and np.isnan(g.r[150, 0])
    keep = ~m
    assert np.array_equal(g.obs.kind[keep], f.obs.kind[keep])
    assert np.allclose(np.nan_to_num(g.obs.x[keep]), np.nan_to_num(f.obs.x[keep]))
    assert f.obs.kind[150, 0] != features.MISSING                     # the input is not modified


def _counts(n=300, seed=1):
    rng = np.random.default_rng(seed)
    pred = np.exp(rng.uniform(np.log(2), np.log(15), n))
    real = rng.poisson(pred).astype(float)
    return pd.DataFrame({"pred": pred, "real": real}, index=pd.bdate_range("2023-07-10", periods=n))


def test_count_guard_is_the_frozen_function_on_dense_windows_and_scales_beyond_the_history():
    c = _counts()
    out = G.count_forecast(6.0, c, 134)
    ref = forecast.count_forecast(6.0, c)
    assert out["guard"]["fallback"] is False
    assert {k: v for k, v in out.items() if k != "guard"} == ref
    with pytest.raises(IndexError):
        forecast.count_forecast(30.0, c)                             # the frozen function's empty window
    hi = G.count_forecast(30.0, c, 134)
    assert hi["guard"]["fallback"] and hi["similar_days"] == 40
    assert hi["realized_on_similar_days"]["q50"] > 15                # scaled up, not the history's levels
    assert G.count_forecast(400.0, c, 134)["realized_on_similar_days"]["q95"] <= 134


def test_market_guard_is_the_frozen_function_on_dense_windows_and_recentres_beyond_the_history():
    rng = np.random.default_rng(2)
    m = pd.Series(np.clip(np.cumsum(rng.normal(0, 0.15, 800)) * 0.2 + 1.0, -1, 3.0),
                  index=pd.bdate_range("2023-07-07", periods=800))
    v = float(m.median())
    assert {k: x for k, x in G.market_forecast(v, m).items() if k != "guard"} == forecast.market_forecast(v, m)
    with pytest.raises(IndexError):
        forecast.market_forecast(4.0, m)
    out = G.market_forecast(4.0, m)
    assert out["guard"]["fallback"] and out["similar_days"] == 40
    assert 3.0 < out["next_m_pct"]["q50"] < 5.0                     # re-centred on today's level
    assert out["p_calm_within_5_sessions"] == 0.0


def _write(d, name, obj):
    (d / name).write_text(json.dumps(obj))


def test_scores_are_written_once_and_a_rerun_is_a_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "OUT", tmp_path)
    fake = lambda target: {"target_session": target, "flagged": False, "scoreable": True, "source": "robinhood",
                           "realized_count_ge_3sigma": 2, "count_range_90": [0.0, 21.0], "realized_m_pct": 1.5,
                           "m_pct_range_90": [1.1, 2.4], "brier_model": 0.01, "brier_climatology": 0.02}
    monkeypatch.setattr(G, "score", fake)
    p = G.write_score("2026-12-01")
    assert p.name == "score_2026-12-01_guarded.json"
    with pytest.raises(SystemExit, match="first score stands"):
        G.write_score("2026-12-01")
    r = G.write_score("2026-12-01", reason="Robinhood published the final bar")
    assert r.name == "score_2026-12-01_guarded_r2.json"
    assert json.loads(r.read_text())["revision"]["reason"] == "Robinhood published the final bar"
    rows = [x for x in (tmp_path / "SCOREBOARD.md").read_text().splitlines() if x.startswith("| 2026-12-01")]
    assert rows == ["| 2026-12-01 | 2 (0.0-21.0) | 1.50 (1.10-2.40) | 0.0100 / 0.0200 | no | robinhood |"]


def test_the_alarm_skips_unscoreable_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(AL, "OUT", tmp_path)
    _write(tmp_path, "score_2026-12-01_guarded.json", {"flagged": None, "scoreable": False})
    _write(tmp_path, "score_2026-12-02_guarded.json", {"flagged": True, "scoreable": True})
    _write(tmp_path, "score_2026-12-02_guarded_r2.json", {"flagged": False, "scoreable": True})
    assert AL.flags() == [("2026-12-02", True)]
