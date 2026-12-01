"""Scores for the live forecasts that the frozen scorer never looks at (docs/LIVE.md).

forecast.score checks only the count and M_pct ranges and the per-stock Brier score. Every forecast
also publishes the next band's probabilities, P(calm within 5 sessions) and an 80% range for the
5-session basket volatility. Here each is scored once its outcome is known. They are reported, never
flagged, and nothing here feeds the alarm:
- bands: the ranked probability score (RPS) over the five ordered bands, and the probability given
  to the band that happened;
- P(calm within 5): the Brier score, once the 5 sessions after the forecast's close are known
  (the event is M_pct < 1 on any of them, as the forecast defines it);
- volatility: the realized annualized 5-session volatility of the equal-weight basket over the same
  5 sessions (sqrt(252 mean R^2), the forecast's own measure), whether it fell inside the 80% range,
  and log(realized / point).
Each forecast is scored on its own source with the gap-masked state (research/live/guard.py).

Usage: python research/live/extra_scores.py      (rewrites outputs/live/EXTRA_SCORES.md)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402
from fearsignal import validate  # noqa: E402
from fearsignal.config import BANDS  # noqa: E402
from fearsignal.trading import calendar  # noqa: E402

OUT = guard.OUT
ORDER = [b[2] for b in BANDS]


def rps(probs: dict, realized: str) -> float:
    p = np.array([probs.get(b, 0.0) for b in ORDER])
    o = np.array([b == realized for b in ORDER], float)
    return float(np.sum((np.cumsum(p) - np.cumsum(o)) ** 2) / (len(ORDER) - 1))


def score_one(fc: dict, s: guard.State) -> dict:
    o, tgt = pd.Timestamp(fc["made_from_close_of"]), pd.Timestamp(fc["target_session"])
    out = {"target_session": str(tgt.date()), "source": fc["data"]["source"]}
    mk = s.mk
    if tgt in mk.index and np.isfinite(mk.loc[tgt, "M_pct"]):
        band = str(mk.loc[tgt, "band"])
        probs = fc["market"].get("next_band_probabilities", {})
        out["band"] = {"realized": band, "rps": rps(probs, band), "p_realized_band": float(probs.get(band, 0.0))}
    win = calendar.sessions(pd.DatetimeIndex([o]), n_future=5)[1:]
    if all(d in mk.index for d in win):
        calm = bool((mk.loc[win, "M_pct"] < 1.0).any())
        p = float(fc["market"].get("p_calm_within_5_sessions", np.nan))
        out["calm_within_5"] = {"realized": calm, "p": p, "brier": float((p - calm) ** 2)}
        R = pd.Series(validate.basket_returns(s.feat), index=s.feat.obs.dates).reindex(win)
        if R.notna().all():
            real = float(np.sqrt(252 * np.mean(R.to_numpy() ** 2)))
            v = fc["volatility_5_sessions"]
            lo, hi = v["range_80"]
            out["volatility"] = {"realized_annualized": real, "point": v["point_annualized"], "range_80": [lo, hi],
                                 "inside_80": bool(lo <= real <= hi), "log_realized_over_point":
                                 float(np.log(real / v["point_annualized"]))}
    return out


def main() -> Path:
    states, rows = {}, []
    for f in sorted(OUT.glob("forecast_*.json")):
        fc = json.loads(f.read_text())
        src = fc["data"]["source"]
        if src not in states:
            states[src] = guard.live_state(src)
        rows.append(score_one(fc, states[src]))
    lines = ["# Extra scores (reported, never flagged)", "",
             "Written by `research/live/extra_scores.py` from the stored forecasts and the gap-masked state "
             "of each forecast's source. A blank cell is an outcome not known yet.", "",
             "| target | band (RPS, p given) | calm within 5 (p, happened, Brier) | 5-session vol (realized, 80% range, inside) |",
             "|---|---|---|---|"]
    for r in rows:
        b = r.get("band")
        c = r.get("calm_within_5")
        v = r.get("volatility")
        lines.append(f"| {r['target_session']} | "
                     + (f"{b['realized']} ({b['rps']:.3f}, {b['p_realized_band']:.2f})" if b else "") + " | "
                     + (f"{c['p']:.2f}, {'yes' if c['realized'] else 'no'}, {c['brier']:.3f}" if c else "") + " | "
                     + (f"{v['realized_annualized']:.0%}, {v['range_80'][0]:.0%}-{v['range_80'][1]:.0%}, "
                        f"{'yes' if v['inside_80'] else 'no'}" if v else "") + " |")
    n_c = [r["calm_within_5"]["brier"] for r in rows if "calm_within_5" in r]
    n_v = [r["volatility"]["inside_80"] for r in rows if "volatility" in r]
    lines += ["", f"Sessions with a band outcome: {sum('band' in r for r in rows)}; mean RPS "
              + (f"{np.mean([r['band']['rps'] for r in rows if 'band' in r]):.3f}" if any('band' in r for r in rows) else "n/a")
              + f". Calm-within-5 outcomes: {len(n_c)}" + (f", mean Brier {np.mean(n_c):.3f}" if n_c else "")
              + f". Volatility outcomes: {len(n_v)}" + (f", inside the 80% range {np.mean(n_v):.0%}" if n_v else "") + ".", ""]
    path = OUT / "EXTRA_SCORES.md"
    path.write_text("\n".join(lines))
    (OUT / "extra_scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    return path


if __name__ == "__main__":
    print("wrote", main())
