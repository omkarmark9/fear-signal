"""Synthetic inputs for the live-path tests: a 134-name panel on NYSE sessions and the guarded state built
from it by research/live/guard.py's own live_state (data.live_panel replaced)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fearsignal import data, frozen
from fearsignal.trading import calendar

UNIVERSE = json.loads(frozen.FROZEN_V3_PATH.read_text())["universe"]


def panel(start="2025-09-01", end="2026-12-11", drop=(), holes=(), stray=(), seed=0) -> data.Panel:
    """Daily bars for the frozen universe on the scheduled sessions in [start, end] minus ``drop``, plus
    rows on the non-session dates in ``stray``. ``holes``: (date, ticker) pairs with no usable bar."""
    days = pd.bdate_range(start, end)
    days = days[calendar.scheduled(days)].difference(pd.DatetimeIndex(pd.to_datetime(list(drop))))
    days = days.union(pd.DatetimeIndex(pd.to_datetime(list(stray))))
    rng = np.random.default_rng(seed)
    T, N = len(days), len(UNIVERSE)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (T, N)), axis=0))
    lo = c * np.exp(-np.abs(rng.normal(0, 0.012, (T, N))))
    for d, tk in holes:
        i, j = days.get_loc(pd.Timestamp(d)), UNIVERSE.index(tk)
        c[i, j] = lo[i, j] = np.nan
    return data.Panel(days, list(UNIVERSE), c, c.copy(), lo)


def truncate(p: data.Panel, last) -> data.Panel:
    keep = p.dates <= pd.Timestamp(last)
    return data.Panel(p.dates[keep], list(p.tickers), p.adj_close[keep], p.close[keep], p.low[keep])


def declare(monkeypatch, livecal, tmp_path, dates=()) -> None:
    """Point livecal at a closures file in ``tmp_path`` declaring ``dates``."""
    f = tmp_path / "live_closures.json"
    f.write_text(json.dumps({"closures": [{"date": d, "reason": "test closure", "source": "test",
                                           "declared_utc": "2026-12-01T00:00:00Z"} for d in dates]}))
    monkeypatch.setattr(livecal, "CLOSURES", f)


def state(monkeypatch, guard, p: data.Panel, source="yahoo", rh_last=None):
    """guard.live_state on panel ``p`` (the closures are whatever livecal reads). For Robinhood the
    report says its own bars end on ``rh_last`` (default: the panel's last date)."""
    rep = {"source": source}
    if source == "robinhood":
        rep["last_robinhood_session"] = str(pd.Timestamp(rh_last or p.dates[-1]).date())
    monkeypatch.setattr(guard.data, "live_panel", lambda src, live_path=None, closed=None: (p, dict(rep)))
    return guard.live_state(source)
