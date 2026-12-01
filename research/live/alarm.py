"""Model 1's live course-correction alarm (docs/LIVE.md): 9 or more flagged sessions within any
20 consecutive scored sessions. Computed from one score per target session, the guarded score
where it exists, so a rerun cannot count a session twice."""

from __future__ import annotations

import json
import re

from fearsignal import pipeline

OUT = pipeline.OUT / "live"
K, W = 9, 20


GUARDED_FROM = "2026-12-02"      # from here a first score must be guard.py's (it carries "scoreable" and the rule)
RULE_MARK = "(gap mask)"


def flags() -> list[tuple[str, bool]]:
    """One (session, flagged) per scored session. The first guarded score stands (revisions,
    score_<d>_guarded_r<k>.json, do not replace it); an unscoreable or void session is left out.
    From 2026-12-02 a first score not written by guard.py (no "scoreable", or not its rule) is refused."""
    chosen = {}
    for f in sorted(OUT.glob("score_*.json")):
        m = re.fullmatch(r"score_(\d{4}-\d{2}-\d{2})(_guarded)?\.json", f.name)
        if m and (m.group(2) or m.group(1) not in chosen):
            chosen[m.group(1)] = f
    best = {}
    for d, f in chosen.items():
        doc = json.loads(f.read_text())
        if d >= GUARDED_FROM and ("scoreable" not in doc or RULE_MARK not in (doc.get("guard") or {}).get("rule", "")):
            raise SystemExit(f"{f.name} is not a first score written by research/live/guard.py")
        best[d] = None if doc.get("scoreable", True) is False else bool(doc["flagged"])
    return sorted((d, v) for d, v in best.items() if v is not None)


def alarm() -> dict:
    fl = flags()
    worst = max((sum(v for _, v in fl[i:i + W]) for i in range(max(1, len(fl) - W + 1))), default=0)
    return {"sessions_scored": len(fl), "flagged": sum(v for _, v in fl), "max_in_any_20": worst,
            "alarm": worst >= K, "rule": f">= {K} flagged sessions within any {W}"}


if __name__ == "__main__":
    print(json.dumps(alarm(), indent=1))
