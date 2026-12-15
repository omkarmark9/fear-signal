# Levered-fund study (2026-12-15)

Can a single stock and its daily-reset 2x funds give a tested edge, using finance theorems to generate the rules,
machine-learning models rebuilt from public GitHub repositories, and tested exit rules and monitoring cadences?

**Result: no.** Nothing passed the out-of-sample bar (at least 12 independent episodes and |t| >= 2 after Holm),
so no rule gets a position size. Research only; nothing here is an order.

- `docs/REPORT.md`: the results, checks, fixes and what was not run.
- `docs/PREREG.md`: the plan, frozen before any result (with Amendments 1 and 2).
- `docs/FAILURES.md`: every failed idea with its numbers. `docs/SOURCES.md`: links.
- `docs/survey_math.md`, `docs/survey_ml.md`: the theorem and GitHub-model surveys.
- `code/`: engine, strategies, exits and controls (`python -I -B -m unittest discover -s code -p test_engine.py`).
- `checker/`, `adversarial/`: the independent re-derivations and attacks. `results/`: summary files only.
