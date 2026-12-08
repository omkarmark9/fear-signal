# Addendum A3: operating characteristics and scope checks (2026-12)

These scripts and outputs back addendum A3 of `docs/PREREGISTRATION_v3.md`
(eval audit of 2026-12-05). They use pre-sample data only. Every script cuts
its inputs at 2026-11-23 and refuses a later row. Nothing here changes a
hypothesis, statistic, threshold, N = 400, verdict mapping or claim rule, and
nothing here runs, starts or records the read. A3.14 records the SHA-256 of
every script and output below, and of `research/v3/read_companions.py` and
its reference file. It does not record this README.

## Files in this directory

| file | what it holds | used in | audit item |
|---|---|---|---|
| `rules_h2.py` | P-H2 shock days, severe days and episodes, as pure functions; `research/v3/read_companions.py` imports them | A3.3 | F1 fix (1)(c) |
| `rules_h2.json` | the rules, their in-sample counts, the threshold gaps and the sensitivity to the thresholds and the gap | A3.1, A3.3 | F1 fix (1)(c) |
| `oc_h2_episodes.py` | P-H2's operating characteristic at N = 400 by dependence: four worlds, mean blocks 20 and 60, true slopes 0.7 to 1.25, and the OC by the count of distinct severe days | A3.1 | F1 fix (1)(a) |
| `oc_h2_episodes.json` | its output | A3.1 | F1 fix (1)(a) |
| `oc_family.py` | false-claim rates of P-H2b, P-H4 and P-H5 at N = 400; P-H5's reference; P-H4's rectangular-kernel line; the family table | A3.5, A3.6, A3.8, A3.9 | F20 fix (1), (2), (4), (5) |
| `oc_family.json` | its output | A3.5, A3.6, A3.8, A3.9 | F20 fix (1), (2), (4), (5) |
| `timing_g1.py` | decision timing: the share of each x ≥ 3 drop already in place at the open, q's skill on events still ahead at the open, and the audit's trigger | A3.11 | gap 1 |
| `timing_g1.json` | its output | A3.11 | gap 1 |
| `README.md` | this file | | |

Related files outside this directory:

* `research/v3/read_companions.py`, the post-read companion lines. Its
  reference mode writes `research/v3/read_companions_reference.json`, the
  in-sample reference values in A3.2, A3.4, A3.6 to A3.8, A3.11 and A3.12.
* The tests, on synthetic fixtures only: `tests/test_oc_addendum_h2.py`,
  `tests/test_oc_addendum_family.py` and `tests/test_read_companions.py`.
* The registered OC files one level up (`oc_h1.py`, `oc_h1_report.py`,
  `oc_h2.py` and their outputs) are unchanged.

## Inputs

All inputs are read only. Each output records the SHA-256 of its inputs
(key `inputs`) and of its own code (`code_sha256`, or
`about.script_sha256`).

| script | inputs | on a row after 2026-11-23 |
|---|---|---|
| `rules_h2.py` | `outputs/v3/stock_fear_v3_insample.csv.gz`, `outputs/v3/market_fear_v3_insample.csv`, `config/frozen_v3.json`, and `outputs/v3/estimation_reference.json` as a check (`--reference none` skips it) | exit 1, nothing written |
| `oc_h2_episodes.py` | the same four files (`--reference none` skips the check), and `../oc_h2.json` (the registered normal approximation) | exit 1, nothing written |
| `oc_family.py` | `data/raw/dev.parquet`, `data/raw/holdout.parquet`, the two in-sample files above, `config/frozen_v3.json`, `outputs/v3/estimation_reference.json`, `outputs/dev/dev_reference.json`, `outputs/dev/walkforward.json`, and the `## Hypotheses` section of `docs/PREREGISTRATION_v3.md` (only that section is hashed, so text appended under the Addenda does not change the output) | exit 2 |
| `timing_g1.py` | `data/raw/dev.parquet`, `data/raw/holdout.parquet`, `data/raw/trade_ohlcv.parquet`, `outputs/v3/stock_fear_v3_insample.csv.gz`, `config/frozen_v3.json`, `outputs/v3/estimation_reference.json` | exit 2 |
| `read_companions.py reference` | `data/raw/dev.parquet`, `data/raw/holdout.parquet`, `data/raw/vxn_full.csv`, the two in-sample files, `config/frozen_v3.json`, `outputs/v3/estimation_reference.json`, `outputs/dev/dev_reference.json`, `outputs/reports/caveats.json`, `rules_h2.json`; and `config/frozen.json`, which must be committed and clean in a git checkout (the holdout lock: `data.load_v3_estimation_panel` calls `frozen.committed_spec_hash`, `src/fearsignal/frozen.py:28-47`) | exit 2, nothing written |

Each output names its inputs by their path from the repository root. To
rerun the four scripts in this directory in a copy of the repository, copy
the inputs in; they do not need git. An input reached through a symbolic
link to a place outside the copy is recorded under another name, and the
output then differs. `read_companions.py reference` needs a git checkout
in which `config/frozen.json` is committed and clean. In a plain copy it
refuses ("refused: config/frozen.json is not committed", exit 2).

## Seeds, draws and Monte Carlo error

| script | seed and streams | draws | Monte Carlo s.e. |
|---|---|---|---|
| `rules_h2.py` | none: deterministic | none | none |
| `oc_h2_episodes.py` | 20261205 (`--seed`); `default_rng([seed, world code, block])` | 20,000 per world and block (`--draws`); the first 3 draws of each (`--check-draws`) are recomputed with `validate.tail_forecast` and must agree within 1e-8 | at most 0.5 / sqrt(draws) for a P(pass), 0.00354 at 20,000 (`design.mc_se_max_p_pass`); each conditional cell prints its own, the largest 0.063 (`design.largest_p_pass_mc_se`) |
| `oc_family.py` | 20261205; `SeedSequence([seed, k])`, k listed per data model | P-H2b: 4,000 samples of 400 sessions per model, 2,000 resamples in each interval; P-H4: 20,000 replications per model (10,000 per sensitivity setting), burn-in 500; P-H5: 20,000 (10,000 per sensitivity setting), burn-in 300 (`monte_carlo`) | printed beside each figure (`monte_carlo.mc_se` gives the rules) |
| `timing_g1.py` | 20261205; `default_rng([seed, k])` | 2,000 stationary-bootstrap resamples of whole days, mean block 20 | printed beside each interval end |
| `read_companions.py reference` | 20261205; `default_rng((seed, block))`, and `default_rng((seed + 1, 20))` for the analog products | 2,000 resamples of whole days per block length (20 and 60) | printed beside each interval end |

## Runtime

Measured on the evening of 2026-12-07 (New York) on a 4-core machine.
`timing_g1.py`, `oc_family.py` and `oc_h2_episodes.py --jobs 2` ran side by
side, so each had about one core per process.

| script | runtime |
|---|---|
| `rules_h2.py` | about 2 s (1.8 s measured) |
| `oc_h2_episodes.py` | 804 s (about 13 minutes) measured with `--jobs 2`; the docstring gives about 7 minutes with 4 processes |
| `oc_family.py` | 666 s (about 11 minutes) measured; the docstring gives about eight minutes on one core |
| `timing_g1.py` | 48 s measured; the docstring gives about a minute on one core |
| `read_companions.py reference --check` | 90 s measured |

## How to rerun

From the repository root, in this order (`oc_h2_episodes.py` and
`read_companions.py` import the rules from `rules_h2.py`, and the reference
records `rules_h2.json`):

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/v3/operating-characteristics/addendum_2026-12/rules_h2.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/v3/operating-characteristics/addendum_2026-12/oc_h2_episodes.py --jobs 4
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/v3/operating-characteristics/addendum_2026-12/oc_family.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/v3/operating-characteristics/addendum_2026-12/timing_g1.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python research/v3/read_companions.py reference --check
```

* Every output is JSON with sorted keys, indent 1 and a trailing newline. A
  rerun on the same inputs and code is byte-identical, so
  `git diff --exit-code -- research/v3/operating-characteristics/addendum_2026-12/`
  checks it.
* On 2026-12-07 the four scripts were rerun in a scratch copy of the
  repository, with the inputs copied in. Each exited 0, and all four
  outputs were byte-identical to the files here (`cmp`).
  `read_companions.py reference --check`, run in a git checkout (see
  Inputs), reported the committed reference identical.
* `--jobs` changes the run time of `oc_h2_episodes.py`, not its output.
* `read_companions.py reference --check` writes nothing and exits 1 if the
  committed reference differs.
* `read_companions.py post` is for after the read only (A3.4, A3.13). It
  refuses while `outputs/prospective/prospective_results.json` does not
  exist, and a second run needs `--rerun-reason`.
* Any edit of `read_companions.py` or `rules_h2.py` after A3 is a dated,
  disclosed addendum (A3.14).

## Tests

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m pytest tests/test_oc_addendum_h2.py tests/test_oc_addendum_family.py tests/test_read_companions.py -p no:cacheprovider
```

`pyproject.toml` already adds `-q`. On 2026-12-07: 140 passed in 41 s.

## Keys that A3 cites

| A3 section | file | keys |
|---|---|---|
| A3.1 | `oc_h2_episodes.json` | `oc.<world>.<block>.by_b` (`p_fail`, `slope_sd`), `oc.<world>.<block>.likelihood_ratios`, `worlds`, `conditional_on_severe_days` (its `no_repeat` cells are under `<world>.<block>.by_distinct_count.<count>.no_repeat`), `audit`, `audit_comparison`, `design`, `registered_normal_approximation` |
| A3.3 | `rules_h2.json` | `rule`, `insample.counts`, `insample.episodes`, `insample.sensitivity`, `insample.what_shock_days_carry`, `insample.insample_reference_lines` |
| A3.5, A3.6, A3.8, A3.9 | `oc_family.json` | `family_table` (with `simulated_false_claim_rate`, `likelihood_ratio_of_a_claim_at_the_dev_edge`, `interval_reading`, `sensitivity_not_calibrated`, `t_of_registered_statistic` and `robustness_line_rect4`), `P-H5.calibration`, `P-H5.sensitivity`, `family_wise_independence_approximation`, `audit_comparison` |
| A3.11 | `timing_g1.json` | `windows.in_sample.groups.all`, `arm_b_skill_on_events_still_ahead_at_the_open.audit_window_2024_2025`, `arm_b_skill_on_events_still_ahead_at_the_open.in_sample`, `trigger`, `consequences` |
