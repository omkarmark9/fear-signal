"""Model 1's live course-correction alarm (docs/LIVE.md): 9 or more flagged sessions within any
20 consecutive scored sessions. Computed from one score per target session, the guarded score
where it exists, so a rerun cannot count a session twice."""

from __future__ import annotations

import json
import re

from fearsignal import pipeline

OUT = pipeline.OUT / "live"
K, W = 9, 20


def flags() -> list[tuple[str, bool]]:
    """One (session, flagged) per scored session. The first guarded score stands (revisions,
    score_<d>_guarded_r<k>.json, do not replace it); an unscoreable session is left out."""
    best = {}
    for f in sorted(OUT.glob("score_*.json")):
        m = re.fullmatch(r"score_(\d{4}-\d{2}-\d{2})(_guarded)?\.json", f.name)
        if not m:
            continue
        if m.group(2) or m.group(1) not in best:
            doc = json.loads(f.read_text())
            best[m.group(1)] = None if doc.get("scoreable", True) is False else bool(doc["flagged"])
    return sorted((d, v) for d, v in best.items() if v is not None)


def alarm() -> dict:
    fl = flags()
    worst = max((sum(v for _, v in fl[i:i + W]) for i in range(max(1, len(fl) - W + 1))), default=0)
    return {"sessions_scored": len(fl), "flagged": sum(v for _, v in fl), "max_in_any_20": worst,
            "alarm": worst >= K, "rule": f">= {K} flagged sessions within any {W}"}


if __name__ == "__main__":
    print(json.dumps(alarm(), indent=1))
