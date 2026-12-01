"""Model 1's live course-correction alarm (docs/LIVE.md): 9 or more flagged sessions within any
20 consecutive scored sessions. Computed from one score per target session, the guarded score
where it exists, so a rerun cannot count a session twice. A target that is now a declared closure
(config/live_closures.json) is void, whatever its first score says: a declaration is a correction
of fact. A session whose forecast was written late (after its target opened, with a reason) counts
as written, and is listed."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import livecal  # noqa: E402
from fearsignal import pipeline  # noqa: E402

OUT = pipeline.OUT / "live"
K, W = 9, 20


GUARDED_FROM = "2026-12-02"      # from here a first score must be guard.py's (it carries "scoreable" and the rule)
RULE_MARK = "(gap mask)"


NAME = re.compile(r"score_(\d{4}-\d{2}-\d{2})(_guarded(_r\d+)?)?\.json")


def _chosen() -> dict:
    """The score file that counts for each session: the first guarded score where one exists. A file
    named score_*.json that is no score of a YYYY-MM-DD session (or a revision of one) is refused."""
    chosen = {}
    for f in sorted(OUT.glob("score_*.json")):
        m = NAME.fullmatch(f.name)
        if not m or str(pd.Timestamp(m.group(1)).date()) != m.group(1):
            raise SystemExit(f"{f.name}: not a score file of a YYYY-MM-DD session; rename or remove it")
        if m.group(3):
            continue                                       # a revision never replaces the first score
        if m.group(2) or m.group(1) not in chosen:
            chosen[m.group(1)] = f
    return chosen


def flags() -> list[tuple[str, bool]]:
    """One (session, flagged) per scored session. The first guarded score stands (revisions,
    score_<d>_guarded_r<k>.json, do not replace it); an unscoreable or void session is left out, and so
    is a target declared closed after its first score. From 2026-12-02 a first score not written by
    guard.py (no "scoreable", or not its rule) is refused."""
    closed = {str(d.date()) for d in livecal.closures()}
    best = {}
    for d, f in _chosen().items():
        doc = json.loads(f.read_text())
        if d >= GUARDED_FROM and ("scoreable" not in doc or RULE_MARK not in (doc.get("guard") or {}).get("rule", "")):
            raise SystemExit(f"{f.name} is not a first score written by research/live/guard.py")
        if d in closed:
            best[d] = None
            continue
        best[d] = None if doc.get("scoreable", True) is False else bool(doc["flagged"])
    return sorted((d, v) for d, v in best.items() if v is not None)


def alarm() -> dict:
    fl = flags()
    worst = max((sum(v for _, v in fl[i:i + W]) for i in range(max(1, len(fl) - W + 1))), default=0)
    scored = {d for d, _ in fl}
    late = sorted(d for d, f in _chosen().items() if d in scored and json.loads(f.read_text()).get("late"))
    closed = sorted({str(x.date()) for x in livecal.closures()} & set(_chosen()))
    return {"sessions_scored": len(fl), "flagged": sum(v for _, v in fl), "max_in_any_20": worst,
            "alarm": worst >= K, "rule": f">= {K} flagged sessions within any {W}",
            "late_forecasts_counted": late, "void_after_declaration": closed}


if __name__ == "__main__":
    print(json.dumps(alarm(), indent=1))
