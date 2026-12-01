"""Tests for the fixes from the completeness critic of the review of b723854 (research/trading/v2/LOG.md,
2026-12-01, late evening): a late forecast's scoreboard row without numbers, and the read's wait."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "live"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


L = _load("layers", "research/live/layers.py")
LC = L.livecal
G = L.guard


def test_a_late_forecasts_row_says_so_with_or_without_numbers():
    base = {"target_session": "2026-12-03", "source": "robinhood", "late": {"reason": "r"},
            "realized_count_ge_3sigma": None}
    void = dict(base, void=True)
    assert G.board_row(void) == "| 2026-12-03 | - | - | - | void (declared closure) (late forecast) | robinhood |\n"
    bad = dict(base, scoreable=False, target_bars={"bars": "yahoo"})
    assert G.board_row(bad) == "| 2026-12-03 | - | - | - | unscoreable (late forecast) | robinhood; bars: yahoo |\n"
    on_time = {k: v for k, v in void.items() if k != "late"}
    assert G.board_row(on_time) == "| 2026-12-03 | - | - | - | void (declared closure) | robinhood |\n"
    nums = dict(base, realized_count_ge_3sigma=2, count_range_90=[1.0, 9.0], realized_m_pct=1.5,
                m_pct_range_90=[0.5, 2.5], brier_model=0.01, brier_climatology=0.02, flagged=False)
    assert G.board_row(nums).split("|")[5].strip() == "no (late forecast)"


def _at(d, minutes):
    return LC.iso(LC.close_utc(pd.Timestamp(d)) + pd.Timedelta(minutes=minutes))


def test_the_read_waits_until_every_file_of_the_sample_can_exist(monkeypatch):
    monkeypatch.setattr(LC, "lock_view", lambda: None)                # past the waits, the read stops here
    tg, org = L.f2_sample(), L.v1_sample()
    f2_ready = LC.sessions_after(tg[-1], LC.FALLBACK_SESSIONS + 1)[-1]
    with pytest.raises(SystemExit, match="F2's sample ends .* the read waits"):
        L.read(now=_at(tg[-1], 60))                                   # its bars are final; its score may not be
    last = LC.sessions_after(org[-1], 20)[-1]                         # V1's last window, 2027-12-31
    assert L.READ_GRACE == 3 and last > f2_ready
    with pytest.raises(SystemExit, match="V1 h=20: the last window ends .* the read waits"):
        L.read(now=_at(last, 60))
    ready = LC.sessions_after(last, L.READ_GRACE)[-1]
    with pytest.raises(SystemExit, match="the read waits"):
        L.read(now=_at(ready, 10))                                    # closed, not settled
    with pytest.raises(SystemExit, match="layers_lock.json is missing"):
        L.read(now=_at(ready, 31))
