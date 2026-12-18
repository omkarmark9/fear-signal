"""The holdout lock: windows, the finalists file, the read log, the engine's non-logging check and the trial
registry's window labels (synthetic data only)."""
import inspect
import json
import os

import numpy as np
import pandas as pd
import pytest

import guard
import letf_engine as E
from fy_helpers import bdays, make_bars


def _freeze(names=("A",)):
    with open(guard.FINALISTS_PATH, "w") as fh:
        json.dump({"finalists": list(names)}, fh)


def test_window_constants():
    assert (guard.DEV_START, guard.DEV_END) == (pd.Timestamp("1986-01-02"), pd.Timestamp("2018-12-31"))
    assert (guard.HO_START, guard.HO_END) == (pd.Timestamp("2019-01-02"), pd.Timestamp("2026-11-27"))
    assert guard.LIVE_START == pd.Timestamp("2026-11-28")
    assert guard.window_of("1985-12-31") == "PRE"
    assert guard.window_of("1986-01-02") == "DEV"
    assert guard.window_of("2018-12-31") == "DEV"
    assert guard.window_of("2019-01-01") == "HOLDOUT"          # the New Year gap before HO_START is locked too
    assert guard.window_of("2019-01-02") == "HOLDOUT"
    assert guard.window_of("2026-11-27") == "HOLDOUT"
    assert guard.window_of("2026-11-30") == "LIVE"
    assert guard.window_bounds("dev") == (guard.DEV_START, guard.DEV_END)
    assert guard.window_bounds("HOLDOUT") == (guard.HO_START, guard.HO_END)


def test_check_window_signature_is_unchanged():
    """Other agents' loaders call it: the signature is part of the contract."""
    sig = inspect.signature(guard.check_window)
    assert list(sig.parameters) == ["end", "purpose", "start", "finalists_path", "log_path", "live_forward"]
    assert sig.parameters["end"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    for p in ("purpose", "start", "finalists_path", "log_path", "live_forward"):
        assert sig.parameters[p].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["purpose"].default == "" and sig.parameters["live_forward"].default is False
    assert sig.parameters["start"].default is None and sig.parameters["log_path"].default is None


def test_dev_reads_are_free_and_not_logged():
    assert guard.check_window("2018-12-31", purpose="t")["window"] == "DEV"
    assert guard.check_window("1980-06-02")["window"] == "PRE"
    assert not os.path.exists(guard.HOLDOUT_LOG)


def test_holdout_needs_finalists_file():
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window("2019-01-02")
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window(guard.DEV_END + pd.Timedelta(days=1))
    with open(guard.FINALISTS_PATH, "w") as fh:
        fh.write('{"finalists": []}')
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window("2020-06-01")
    with open(guard.FINALISTS_PATH, "w") as fh:
        fh.write("not json")
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window("2020-06-01")
    assert not guard.holdout_unlocked()
    assert not os.path.exists(guard.HOLDOUT_LOG)


def test_holdout_read_is_logged_with_sha():
    with open(guard.FINALISTS_PATH, "w") as fh:
        json.dump({"finalists": ["TQQQ_trend200", {"id": "SPXL_dip10_tp5"}]}, fh)
    assert guard.holdout_unlocked()
    rec = guard.check_window("2026-11-27", purpose="unit test", start="2019-01-02")
    assert rec["window"] == "HOLDOUT"
    assert rec["finalists"] == ["TQQQ_trend200", "SPXL_dip10_tp5"]
    with open(guard.HOLDOUT_LOG) as fh:
        lines = [json.loads(x) for x in fh]
    assert len(lines) == 1
    assert lines[0]["finalists_sha256"] == guard.sha256_file(guard.FINALISTS_PATH)
    assert lines[0]["purpose"] == "unit test" and lines[0]["start"] == "2019-01-02"
    assert lines[0]["caller"].startswith("test_fy_guard.py:")
    guard.check_window("2021-03-03")
    with open(guard.HOLDOUT_LOG) as fh:
        assert len(fh.readlines()) == 2                            # appended, never overwritten


def test_explicit_paths_are_honoured(tmp_path):
    fin = tmp_path / "F.json"
    log = tmp_path / "reads.log"
    fin.write_text(json.dumps({"finalists": ["X"]}))
    guard.check_window("2020-01-02", finalists_path=str(fin), log_path=str(log))
    assert log.exists() and not os.path.exists(guard.HOLDOUT_LOG)


def test_after_holdout_is_live_forward_only():
    _freeze()
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window("2026-11-30")
    rec = guard.check_window("2026-11-30", live_forward=True, purpose="track")
    assert rec["window"] == "LIVE"
    os.remove(guard.FINALISTS_PATH)
    with pytest.raises(guard.HoldoutLocked):
        guard.check_window("2026-11-30", live_forward=True)


def test_window_allowed_never_logs():
    assert guard.window_allowed("2018-12-31") == "DEV"
    with pytest.raises(guard.HoldoutLocked):
        guard.window_allowed("2019-01-02")
    with pytest.raises(guard.HoldoutLocked):
        guard.window_allowed("2026-12-01", live_forward=True)        # live needs the finalists too
    _freeze()
    assert guard.window_allowed("2019-01-02") == "HOLDOUT"
    with pytest.raises(guard.HoldoutLocked):
        guard.window_allowed("2026-12-01")
    assert guard.window_allowed("2026-12-01", live_forward=True) == "LIVE"
    assert not os.path.exists(guard.HOLDOUT_LOG)


def _real_like_market(start, n):
    """A NON-synthetic market (as if loaded): the engine must apply the lock to it."""
    d = bdays(start, n)
    c = 100 * np.exp(np.cumsum(np.full(n, 0.0005)))
    b = make_bars(d, c)
    return E.Market(d, 0.02, under={"U": b}, funds={"F": E.FundSpec(lev=2.0, underlying="U")})


def test_engine_refuses_dates_past_dev_end_until_frozen():
    m = _real_like_market("2018-11-01", 60)                          # runs into January 2019
    pol = E.Policy("constant", {"fund": "F"})
    with pytest.raises(guard.HoldoutLocked):
        E.run(m, pol)
    r = E.run(m, pol, end="2018-12-31")                              # a DEV-only window of the same market is fine
    assert r.dates[-1] <= guard.DEV_END
    _freeze()
    assert E.run(m, pol).dates[-1] > guard.DEV_END
    assert not os.path.exists(guard.HOLDOUT_LOG)                    # the engine never logs: the loader does


def test_engine_live_window_needs_live_forward():
    _freeze()
    m = _real_like_market("2026-11-02", 30)
    pol = E.Policy("constant", {"fund": "F"})
    with pytest.raises(guard.HoldoutLocked):
        E.run(m, pol)
    assert E.run(m, pol, live_forward=True).dates[-1] > guard.HO_END


def test_synthetic_markets_are_exempt_and_labelled():
    m = E.synthetic_market({"U": make_bars(bdays("2030-01-02", 50), np.linspace(100, 110, 50))},
                           {"F": ("U", 3.0)})
    assert m.synthetic
    E.run(m, E.Policy("constant", {"fund": "F"}))                   # future dates, synthetic: no lock
    ts = "2026-12-18T00:00:00Z"
    with pytest.raises(ValueError):
        E.evaluate_trial(m, E.Policy("constant", {"fund": "F"}), E.Book(), family="x", variant="v", window="DEV",
                         timestamp=ts, controls=())
    real = _real_like_market("2010-01-04", 40)
    with pytest.raises(ValueError):
        E.evaluate_trial(real, E.Policy("constant", {"fund": "F"}), E.Book(), family="x", variant="v",
                         window="SYNTH", timestamp=ts, controls=())
    late = _real_like_market("2018-12-03", 40)
    with pytest.raises(ValueError):                                  # a DEV label on dates past DEV_END
        _freeze()
        E.evaluate_trial(late, E.Policy("constant", {"fund": "F"}), E.Book(), family="x", variant="v",
                         window="DEV", timestamp=ts, controls=())
    assert E.read_registry() == []
