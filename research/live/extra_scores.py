"""Scores for the live forecasts that the frozen scorer never looks at (docs/LIVE.md).

forecast.score checks only the count and M_pct ranges and the per-stock Brier score. Every forecast
also publishes the next band's probabilities, P(calm within 5 sessions) and an 80% range for the
5-session basket volatility. Here each is scored once its outcome is known. They are reported, never
flagged, and nothing here feeds the alarm:
- band: the ranked probability score (RPS) over the five ordered bands, and the probability given
  to the band that happened;
- calm_within_5: the Brier score, once the 5 live sessions after the forecast's close are known
  (the event is M_pct < 1 on any of them, as the forecast defines it);
- volatility: the realized annualized 5-session volatility of the equal-weight basket over the same
  5 sessions (sqrt(252 mean R^2), the forecast's own measure), whether it fell inside the 80% range,
  and log(realized / point).

Each outcome is scored once, when the bars it needs are final in the forecast's own source (for
Robinhood, once its saved bars are final, with the declared Yahoo fallback; livecal.bars_source), on
the gap-masked state, and written to outputs/live/extra_scores/<target>_<outcome>.json, never
rewritten. EXTRA_SCORES.md and extra_scores.json are views rebuilt from those files. The band rows of
2026-11-27 and 2026-11-30 were first published in extra_scores.json on 2026-12-01 and are carried
over as they stand (outputs/live/CORRECTIONS.md).

Usage: python research/live/extra_scores.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard  # noqa: E402
import livecal  # noqa: E402
from fearsignal import validate  # noqa: E402
from fearsignal.config import BANDS  # noqa: E402

OUT = guard.OUT
EXTRA = OUT / "extra_scores"
ORDER = [b[2] for b in BANDS]
OUTCOMES = ("band", "calm_within_5", "volatility")
CARRIED = ("first published in extra_scores.json on 2026-12-01 (commit 32a889e), computed on that day's state; "
           "the bars behind it were not recorded")


def rps(probs: dict, realized: str) -> float:
    p = np.array([probs.get(b, 0.0) for b in ORDER])
    o = np.array([b == realized for b in ORDER], float)
    return float(np.sum((np.cumsum(p) - np.cumsum(o)) ** 2) / (len(ORDER) - 1))


def score_one(fc: dict, s: guard.State, what: str) -> dict | None:
    """One outcome of one forecast on state ``s``, or None while it is not known."""
    o, tgt = pd.Timestamp(fc["made_from_close_of"]), pd.Timestamp(fc["target_session"])
    mk = s.mk
    if what == "band":
        if tgt not in mk.index or not np.isfinite(mk.loc[tgt, "M_pct"]) or "error" in fc["market"]:
            return None
        band = str(mk.loc[tgt, "band"])
        probs = fc["market"].get("next_band_probabilities", {})
        return {"realized": band, "rps": rps(probs, band), "p_realized_band": float(probs.get(band, 0.0))}
    win = livecal.sessions_after(o, 5)
    if not all(d in mk.index for d in win):
        return None
    if what == "calm_within_5":
        if "error" in fc["market"]:
            return None
        calm = bool((mk.loc[win, "M_pct"] < 1.0).any())
        p = float(fc["market"].get("p_calm_within_5_sessions", np.nan))
        return {"realized": calm, "p": p, "brier": float((p - calm) ** 2), "window": [str(d.date()) for d in win]}
    R = pd.Series(validate.basket_returns(s.feat), index=s.feat.obs.dates).reindex(win)
    v = fc["volatility_5_sessions"]
    if not R.notna().all() or "error" in v:
        return None
    real = float(np.sqrt(252 * np.mean(R.to_numpy() ** 2)))
    lo, hi = v["range_80"]
    return {"realized_annualized": real, "point": v["point_annualized"], "range_80": [lo, hi],
            "inside_80": bool(lo <= real <= hi), "log_realized_over_point": float(np.log(real / v["point_annualized"])),
            "window": [str(d.date()) for d in win]}


def _carry_over() -> None:
    """Write the band rows first published in extra_scores.json as their per-outcome files, once."""
    old = OUT / "extra_scores.json"
    if not old.exists():
        return
    for row in json.loads(old.read_text()):
        for what in OUTCOMES:
            if what in row and isinstance(row[what], dict) and "outcome" not in row:
                path = EXTRA / f"{row['target_session']}_{what}.json"
                if not path.exists():
                    path.write_text(json.dumps({"target_session": row["target_session"], "outcome": what,
                                                "source": row.get("source"), "carried_over": CARRIED,
                                                **row[what]}, indent=1) + "\n")


def update(now=None) -> list[Path]:
    """Score every outcome that is known and not yet written."""
    EXTRA.mkdir(parents=True, exist_ok=True)
    _carry_over()
    closed = livecal.closures()
    states, new = {}, []
    for f in sorted(OUT.glob("forecast_*.json")):
        fc = json.loads(f.read_text())
        o, tgt = pd.Timestamp(fc["made_from_close_of"]), pd.Timestamp(fc["target_session"])
        if tgt in closed:
            continue                                      # void: the target was no session
        for what in OUTCOMES:
            path = EXTRA / f"{tgt.date()}_{what}.json"
            if path.exists():
                continue
            last = tgt if what == "band" else livecal.sessions_after(o, 5)[-1]
            if not livecal.final(last, now):
                continue
            try:
                use, bars = livecal.bars_source(fc["data"]["source"], last, sorted(fc["stocks_q_next"]), now)
            except SystemExit:
                continue                                  # Robinhood's bars are not saved yet
            if use not in states:
                states[use] = guard.live_state(use)
            s = states[use]
            if guard.broken(s.guard, through=last):
                continue
            res = score_one(fc, s, what)
            if res is None:
                continue
            path.write_text(json.dumps({"target_session": str(tgt.date()), "outcome": what,
                                        "source": fc["data"]["source"], "target_bars": bars,
                                        "scored_at_utc": livecal.iso(livecal.now_utc() if now is None else now),
                                        **res}, indent=1) + "\n")
            new.append(path)
    return new


def rebuild() -> Path:
    """EXTRA_SCORES.md and extra_scores.json, rebuilt from the per-outcome files."""
    rows: dict[str, dict] = {}
    for f in sorted(OUT.glob("forecast_*.json")):
        t = json.loads(f.read_text())["target_session"]
        rows[t] = {"target_session": t}
    for f in sorted(EXTRA.glob("*.json")):
        d = json.loads(f.read_text())
        rows.setdefault(d["target_session"], {"target_session": d["target_session"]})[d["outcome"]] = {
            k: v for k, v in d.items() if k not in ("target_session", "outcome")}
    rows = [rows[k] for k in sorted(rows)]
    lines = ["# Extra scores (reported, never flagged)", "",
             "Built by `research/live/extra_scores.py` from the write-once files in `outputs/live/extra_scores/` "
             "(one per target and outcome, scored on the forecast's own source once its bars are final). "
             "A blank cell is an outcome not known yet.", "",
             "| target | band (RPS, p given) | calm within 5 (p, happened, Brier) | 5-session vol (realized, 80% range, inside) |",
             "|---|---|---|---|"]
    for r in rows:
        b, c, v = r.get("band"), r.get("calm_within_5"), r.get("volatility")
        lines.append(f"| {r['target_session']} | "
                     + (f"{b['realized']} ({b['rps']:.3f}, {b['p_realized_band']:.2f})" if b else "") + " | "
                     + (f"{c['p']:.2f}, {'yes' if c['realized'] else 'no'}, {c['brier']:.3f}" if c else "") + " | "
                     + (f"{v['realized_annualized']:.0%}, {v['range_80'][0]:.0%}-{v['range_80'][1]:.0%}, "
                        f"{'yes' if v['inside_80'] else 'no'}" if v else "") + " |")
    nb = [r["band"]["rps"] for r in rows if "band" in r]
    n_c = [r["calm_within_5"]["brier"] for r in rows if "calm_within_5" in r]
    n_v = [r["volatility"]["inside_80"] for r in rows if "volatility" in r]
    lines += ["", f"Sessions with a band outcome: {len(nb)}; mean RPS " + (f"{np.mean(nb):.3f}" if nb else "n/a")
              + f". Calm-within-5 outcomes: {len(n_c)}" + (f", mean Brier {np.mean(n_c):.3f}" if n_c else "")
              + f". Volatility outcomes: {len(n_v)}" + (f", inside the 80% range {np.mean(n_v):.0%}" if n_v else "") + ".", ""]
    path = OUT / "EXTRA_SCORES.md"
    path.write_text("\n".join(lines))
    (OUT / "extra_scores.json").write_text(json.dumps(rows, indent=1) + "\n")
    return path


def main() -> Path:
    update()
    return rebuild()


if __name__ == "__main__":
    print("wrote", main())
