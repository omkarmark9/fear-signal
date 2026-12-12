# T1b RULE errata

RULE.md stays as hashed (sha256 3f1d54d7..., 2026-12-11 22:45:24 UTC). These notes are clarifications, made after the
interval and TSMC decisions. Neither touches a decided item.

1. **Section 8 (Ornn, prospective): what was clarified.**
   * The flag in RULE.md was written as `drift_q=DL:...;D0:...`. The implementation also writes DF's own quantiles:
     `drift_q=DF:q05/../q95;DL:...;D0:...`. This makes the scorer self-contained. DF's values equal the logged
     distribution rows.
   * "6 complete resolution months after A11's commit" is implemented as resolution months whose first day is after
     the A11 commit date. Only runs that carry the flag are scored.
   * Both are clarifications of an untested prospective rule. No outcome was looked at.
2. **Section 6, "production use after adoption".** Not used: no interval candidate was adopted or logged as a challenger.
3. **Same-process ordering.** `code/eval_intervals.py` writes the decision (`results/intervals_selection.json`, from the
   selection sample only) first. It then computes the 2026 checks in the same process. The decision function never
   receives 2026 rows. `code/eval_tsmc_point.py` does the same.
