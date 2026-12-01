"""Guarded scoring of model 1's live forecasts.

Review of 2026-12-01: forecast.score counts x >= 3 on the target session, where x is the
drawdown from the stock's last VALID close. A stock with missing bars before the target is
therefore scored on a multi-session drawdown (SNDK on 2026-11-27). Here a stock-day counts
only if the stock has a valid bar on the forecast's origin session (made_from_close_of), so x
is a one-session drawdown, and the count covers only stocks that have a forecast.

This leaves src/fearsignal, which the prospective lock pins, untouched: it calls the
package's own loader and scorer on a filtered set of stocks.

Superseded on 2026-12-01 by research/live/guard.py (the gap mask, the session guard, write-once scores
with revisions). Running this script now refuses: it would replace guard.py's first score, which is
written once. The first guarded scores of 2026-11-27 and 2026-11-30 were written by this script, under
the origin-bar rule on the Yahoo source, before the gap mask existed; they stand as first scores
(outputs/live/CORRECTIONS.md).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from fearsignal import forecast, pipeline

OUT = pipeline.OUT / "live"


def score(target: str, source: str = "yahoo", state=None) -> dict:
    fc = json.loads((OUT / f"forecast_{target}.json").read_text())
    mk, st, _, feat, _ = state if state is not None else pipeline._live_state(source)
    origin = pd.Timestamp(fc["made_from_close_of"])
    i = feat.obs.dates.get_loc(origin)
    valid = {t for j, t in enumerate(feat.obs.tickers) if np.isfinite(feat.r[i, j])}
    keep = set(fc["stocks_q_next"]) & valid
    fc2 = {**fc, "stocks_q_next": {k: v for k, v in fc["stocks_q_next"].items() if k in keep}}
    res = forecast.score(fc2, mk, st[st["ticker"].isin(keep)])
    res["source"] = source
    res["guard"] = {"origin": str(origin.date()), "stocks_scored": len(keep),
                    "left_out": sorted(set(fc["stocks_q_next"]) - keep),
                    "rule": "a stock-day counts only if the stock has a valid bar on the origin session"}
    return res


if __name__ == "__main__":
    raise SystemExit("superseded: use research/live/guard.py score --target D (docs/LIVE.md); this script would "
                     "replace a first score, which is written once")
