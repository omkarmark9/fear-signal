# F5 on q_next's event: the evidence behind PREREGISTRATION_v3 A2

docs/PREREGISTRATION_v3.md, addendum A2, reads a P-F5 claim narrowly: it adopts F5 for the x
density and the stock state, not for q_next. These are the scripts and printed outputs behind
that reading. They come from a skeptic of the model-improvement review of 2026-12-01
(research/trading/v2/LOG.md), who tested whether F5's x log-score gain carries over to the event
q_next forecasts (x ≥ 3).

Nothing here is fitted or selected. The models are rebuilt from stored parameters
(`outputs/v3/posthoc_2026_F5.json`, `outputs/dev/family_F5.json`, the frozen specs), and no
session after 2026-11-23 is loaded.

| script | what | printed output |
|---|---|---|
| `f5common.py` | helpers: the exact split of P-F5's statistic into a tail-status part and a conditional part, and the q metrics | |
| `a_2026.py` | F5 fitted on dev against v2's frozen S1, on 2026-01-02..2026-11-23 (v2's out-of-sample year) | `a_2026.out` |
| `b_devwf.py` | the dev walk-forward that decided F5 (out of fold, 2024-07-01..2025-12-31) | `b_devwf.out` |
| `c_rule.py` | how often a P-F5 pass at 400 sessions comes with a gain on q's event (a simulation on the daily series of a and b) | `c_rule.out` |
| `d_frozen_pair.py` | the frozen pair P-F5 will compare, in sample (descriptive only) | `d_frozen_pair.out` |

## What it shows

- **2026, out of sample** (225 days, 30,148 stock-days):
  - P-F5's statistic, the x log score, gains +0.00274 per observation (NW(10) t 1.18).
  - Its tail-status part, the part that is about q's event, is +0.00005 (t 0.06). The rest is
    the conditional part, +0.00269 (t 1.55).
  - On q_next's event F5 does no better than S1:
    - Brier score 0.034905 against 0.034887 (0.05% worse, daily t −0.25);
    - tail log loss +0.00005 (t 0.06);
    - within-day AUC 0.605 against 0.616.
- **Dev walk-forward, out of fold** (378 days):
  - The x log score gains +0.00241 (t 2.16), and the tail-status part +0.00058 (t 1.25).
  - The Brier score gains 0.22% (daily t 0.99).
- **What a pass would say about q** (`c_rule.out`), given a P-F5 pass at 400 sessions:
  - in a 2026-like world, the tail-status part is itself significant (one-sided 0.05) only 7%
    of the time;
  - in a dev-like world, 38% of the time.

So a P-F5 claim is evidence about the x density, not about q_next's event.

## Running it

From the repository root, with the package on the path:

```
PYTHONPATH=src python research/trading/v2/evidence/f5_qnext_2026/a_2026.py
PYTHONPATH=src python research/trading/v2/evidence/f5_qnext_2026/b_devwf.py
PYTHONPATH=src python research/trading/v2/evidence/f5_qnext_2026/c_rule.py      # after a and b
PYTHONPATH=src python research/trading/v2/evidence/f5_qnext_2026/d_frozen_pair.py
```

- The scripts are as they were run, except for their paths. They now point at this repository
  (the runs used a clone at 86c7e82). The daily series that a and b save for c go to
  `$F5_QNEXT_OUT`, by default `<tmp>/f5_qnext_2026`, never into this folder.
- Each `.out` file is the run's printed output, timing lines included.
- Rerun from this folder on 2026-12-01 (src/fearsignal at the locked tree), the four scripts
  printed the same lines as the `.out` files, apart from the timings.
