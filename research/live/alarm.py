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
    best = {}
    for f in sorted(OUT.glob("score_*.json")):
        m = re.fullmatch(r"score_(\d{4}-\d{2}-\d{2})(_guarded)?\.json", f.name)
        if not m:
            continue
        if m.group(2) or m.group(1) not in best:
            best[m.group(1)] = bool(json.loads(f.read_text())["flagged"])
    return sorted(best.items())


def alarm() -> dict:
    fl = flags()
    worst = max((sum(v for _, v in fl[i:i + W]) for i in range(max(1, len(fl) - W + 1))), default=0)
    return {"sessions_scored": len(fl), "flagged": sum(v for _, v in fl), "max_in_any_20": worst,
            "alarm": worst >= K, "rule": f">= {K} flagged sessions within any {W}"}


if __name__ == "__main__":
    print(json.dumps(alarm(), indent=1))
