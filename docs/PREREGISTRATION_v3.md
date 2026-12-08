# Pre-registration: the v3 prospective read

First committed together with `config/frozen_v3.json` and
`config/frozen_v3_challenger_F5.json` (f8a698a). Two later commits amended
it, both before any market data dated after 2026-11-23 existed in this
repository or its data cache:
- 07f7739 added the operating characteristics and tightened P-H1;
- the commit applying the v3 review added these clarifications.
`fearsignal download-prospective` refuses to run until the v3 spec is
committed, and `data.load_prospective_panel` refuses to return anything until
the full sample below exists.

* **v3 spec:** `config/frozen_v3.json`, SHA-256
  `c3804d1ffe9822ebc1d8c6408f2429cb68794a4cda38bd4c964d9a24965fd14a`.
  - S1, re-estimated on 2023-01-03..2026-11-23: s = (0.960, 1.563, 3.760), converged; 200 of 200 bootstrap replicates converged.
  - Market index M = (logit breadth − μ)/σ, with μ = −0.301 and σ = 0.849.
  - Bands, alerts and conviction are defined on M_pct, the percentile score.
* **Challenger:** `config/frozen_v3_challenger_F5.json`, SHA-256
  `126c32c800066f727f9ea98469b42c1ebd518129e00f63df5cf641290b52c8cb`
  (family F5, persistence by shock type), fitted on the same window.
* **Comparators re-read on the same sample:** v2 frozen (`config/frozen.json`, `7be905b1…`) and v1 as published.
* **Sample:** exactly the first **400 sessions after 2026-11-23** (expected to end near 2028-06-28). There is **one read**, with no interim looks, and a second read needs a logged reason (`outputs/prospective/RUNLOG.md`).
* **Nothing is refit.** VXN is used only for validation. The VXN "elevated" threshold (24.67, the 80th percentile over 2023-07..2026-11) and the tail climatology (3.38%) are frozen.

**Live monitoring is not the prospective test.** `fearsignal live` applies
the frozen v3 spec to recent bars for display. Its bars go to a separate,
git-ignored cache (`data/raw/live.parquet`) with no manifest. It reads no
VXN, computes none of the statistics below, and cannot alter the
hash-locked spec. The prospective read uses its own pull
(`fearsignal download-prospective`).

**Live forecast scoreboard (added 2026-11-25, before any of its forecasts
was scored).** `docs/LIVE.md` scores next-session forecasts one session at a
time. That is an interim look at prospective sessions. It cannot affect the
read: N is fixed at 400, v3 is hash-locked, and any course correction
becomes a separate version judged on sessions after its own freeze. It
computes none of the statistics above.

## Hypotheses

Stationary-bootstrap intervals use mean block 20 (60 for levels), 2000
resamples and the 95% level. Five-session changes are taken on the full
session calendar.

| id | claim | statistic | pass / claim rule |
|---|---|---|---|
| P-H1 | **v3's M measures fear** | Spearman ρ, 5-session changes of M vs VXN; stationary-bootstrap percentile intervals at 97.5% and 95% | pass if the **lower bound of the 97.5% interval** (its 1.25th percentile) > 0.30; the 95% interval is reported |
| P-H1b | v3 vs v2-frozen and vs v1 | paired bootstrap ρ differences | reported; "better" claimed only if the lower bound > 0 (minimum detectable effect ≈ 0.05: the dev-scale gains of 0.02–0.04 are **not** detectable, as stated in advance) |
| P-H2 | **q is calibrated and skilful** | Brier skill vs frozen climatology; logistic slope (day-clustered s.e.); leave-one-day-out range; within/between-day slopes | pass if BSS > 0 and the slope is in [0.8, 1.25] |
| P-H2b | q beats an \|x\| EWMA | Brier skill | claimed if > 0 |
| P-H3 / H3b | reads high when hit; no false panic | as in v2 | ≥ 0.95 / ≤ 0.05 (H3 is near-mechanical and kept for continuity) |
| P-H4 | M adds to HAR for 5-day basket volatility | recursive expanding-window HAR vs HAR+M (rows s ≤ t−5), **Clark–West** t; frozen-coefficient DM-HLN reported as secondary | "adds" claimed if the one-sided p < 0.05; **underpowered** (about 5 years are needed for 80% power at the dev effect size) |
| P-H5 | M predicts basket returns (secondary) | 20-day slope; Hodrick 1B | claimed only if p < 0.05 **and** the sign matches dev |
| P-H6 | alert precision (descriptive) | days with M_pct ≥ 2 and with M_pct_lo ≥ 2 vs VXN ≥ 24.67 | reported against the base rate |
| P-F5 | the F5 challenger forecasts stocks better than v3's S1 | daily one-step log-score gain, NW(10) s.e. | "F5 better" claimed if the one-sided p < 0.05 **and** the challenger's market-layer ρ is not lower than v3's by more than one s.e. (these test dev criteria (a)/(b) and (d) again. Criterion (c), the mechanism signature, is a property of the frozen parameters, not of the prospective sample. It held in only 1 of 3 dev folds, and it holds in the frozen full-window fit: stressed self-transition 0.851 after idiosyncratic days vs 0.976 after systemic days; panic 0.128 vs 0.475. It is reported, not re-tested) |
| replication | v2-frozen P-H1 and P-H2 on the same sample | as above | an independent second test of v2 |

Multiplicity: P-H4 and P-F5 are the two claim-type tests. Holm at
family-wise 0.10 with each threshold capped at 0.05 means each needs a
one-sided p < 0.05. P-H1 and P-H2 are pass/fail rules with the operating
characteristics stated below. In P-F5, the market-layer s.e. is the paired
bootstrap CI width divided by 3.92.

## Operating characteristics, stated before the read

Simulated before any prospective data existed
(`research/v3/operating-characteristics/`). There were three
data-generating processes: a Gaussian AR(1) pair with the dev
autocorrelations, and the 2026 and dev-OOS daily change pairs resampled by
stationary bootstrap and tuned to the target correlation. The intervals use
mean block 20 and 2000 resamples, as in the code.

**P-H1, why the pass rule is the 97.5% interval.** With the originally
drafted rule (95% interval, lower bound > 0.30) and a true ρ of exactly
0.30 at N = 400, the false-pass rate is 4.0% (Gaussian), 2.2% (2026
structure) and 5.0% (dev structure), against a nominal 2.5% (MC s.e.
0.2–0.35 pp, 4000 replications). The block bootstrap's s.d. is 8–9% below
the true sampling s.d. under the Gaussian and dev-structure processes, and
6% above it under the 2026 structure. Interval coverage is 91–96%. The rule was therefore tightened
before any data existed: with the 97.5% interval the boundary false-pass
rate is 2.4% / 1.1% / 3.0%.

| true ρ (N = 400) | P(pass), 97.5% rule: Gaussian / 2026 / dev | 95% rule, for reference |
|---|---|---|
| 0.30 (boundary) | 0.024 / 0.011 / 0.030 | 0.040 / 0.022 / 0.050 |
| 0.45 | 0.49 / 0.54 / 0.39 | 0.59 / 0.63 / 0.49 |
| 0.55 | 0.90 / 0.95 / 0.83 | 0.94 / 0.97 / 0.89 |
| 0.60 | 0.98 / 0.995 / 0.97 | 0.99 / 0.998 / 0.98 |

A pass is evidence that ρ > 0.30 at a one-sided error rate of at most
about 3%. Power is above 0.8 for the ρ ≈ 0.55 seen on dev and in 2026.

**P-H2.** These are upper bounds on P(pass), because Brier skill > 0 is also
required. Under a normal approximation for the slope estimate:

| s.e. assumption at N = 400 | true slope 1.0 | 0.9 | 0.8 | 0.7 |
|---|---|---|---|---|
| 2026 day-clustered s.e. scaled (0.089) | 0.99 | 0.87 | 0.50 | 0.13 |
| dev day-clustered s.e. scaled (0.183) | 0.78 | 0.68 | 0.49 | 0.29 |

A true slope at the 0.8 edge passes half the time, so a pass does not
establish a slope ≥ 0.8. With the dev-sized s.e., even a perfectly
calibrated forecast fails about 22% of the time. The slope, its s.e., the
leave-one-day-out range, and the within-day and between-day slopes are
reported with the verdict.

**P-H1b, P-H4, P-H5 and P-F5** are underpowered by design (minimum
detectable P-H1b difference ≈ 0.05; P-H4 needs about five years; P-H5 sees a
handful of episodes). A null result there is not evidence of no effect.

## Verdict mapping

* P-H1, P-H3 and P-H3b pass: **v3 validated as a fear thermometer** out of sample.
* P-H2 passes in addition: **calibrated tail-risk forecaster**.
* P-H4 claimed in addition: M carries volatility information beyond HAR.
* P-F5 claimed: v4 adopts the F5 stock layer for stock-level outputs, and its effect on the market layer gets its own dev-only evaluation.
* Nothing about returns unless P-H5 is claimed.

## Addenda (2026-12-01, before the read; no hypothesis, statistic or threshold changes)

These were made after four sessions of the sample had traded (11-24,
11-25, 11-27 and 11-30). A1's reported-only lines cover the whole sample,
these four sessions included: its motivating gap, SNDK on 2026-11-27, is one
of them. No verdict uses them, and nothing else here touches them. The live
layers and guards that came from the same review (docs/LAYERS.md,
docs/LIVE.md) are separate versions judged on sessions after their own
commit.

**A1. A sensitivity check for multi-session drawdowns (reported only).**
- **Why.** x is the drawdown to the low from a stock's last valid close.
  When a vendor misses a stock's bars, the next bar's x spans several
  sessions, and the frozen filter reads it as one session's drawdown.
  - In the estimation window P(x ≥ 3) is 3.4% for a one-session x and 17%
    for a five-session x.
  - No eligible stock-day of the estimation window spans more than one
    session.
  - The live cache already had one such stock-day: SNDK on 2026-11-27,
    five sessions.
- **What is added.** Beside every statistic above, the same statistic
  recomputed with each such stock-day of the prospective pull set to
  MISSING before the frozen filter runs. These are stock-days whose
  previous valid bar is not the previous NYSE session. The rule is the live
  path's `gap_mask` and `masked` (`research/live/guard.py` as committed in
  509f702), held verbatim in `research/trading/read_sensitivity.py` and
  pinned with it. The masked stock-days are listed.
- **How it is computed.** The read itself does not compute these lines.
  They are computed after the read, from the branch checkout, by
  `research/trading/read_sensitivity.py v3`, on the read's own pull, into
  `outputs/prospective/sensitivity_gap.json`:
  - it refuses before the read (`outputs/prospective/prospective_results.json`),
    and unless `data/raw/dev.parquet`, `holdout.parquet` and
    `prospective.parquet` match their manifests, which must be the ones the
    read recorded (`data_manifest_sha256`), and the three specs are the
    pre-registered ones;
  - it first recomputes every statistic on the unmasked pull, with
    `data/raw/vxn_prospective.csv`, and refuses unless each equals the
    read's (`prospective_results.json`, after the same JSON round trip,
    within 1e-12, relative above 1). This checks the VXN file, whose
    SHA-256 the output records, and the code;
  - rows of the prospective panel after 2026-11-23 on a date that is no
    NYSE session (a weekend, a scheduled holiday) are dropped before the
    mask and listed. They are never refused, and no declaration applies to
    them;
  - **closures** are declared from the exchange's record. A scheduled
    session with no bar at all refuses until it is declared: `--closed DATE`
    if the exchange was closed (no session: nothing is masked across it,
    and any rows on it are dropped), or `--held DATE` if it was open and the
    vendor dropped it (the mask applies to the next bars). One
    `--reason TEXT` gives the exchange's record for every declared date and
    names each (YYYY-MM-DD); a repeated `--reason`, or one that leaves a
    declared date unnamed, refuses;
  - every statistic above is recomputed on ONE masked Features object that
    v3, frozen v2, v1 as published and the F5 challenger all read;
  - the code is pinned in `config/read_sensitivity_pins.json`, as for model
    2's read (research/trading/PROSPECTIVE.md, Amendment 2). A pinned file
    committed after the read started (its start row in
    `outputs/prospective/RUNLOG.md`) needs `--repin-reason TEXT`, which the
    output records;
  - the first output stands: a rerun needs `--rerun-reason TEXT` and writes
    `sensitivity_gap_r2.json` (then `_r3`, ...), which records the earlier
    files' SHA-256 and declarations.
- **What does not change.** The verdicts use the primaries as registered.

**A2. P-F5's verdict mapping, read narrowly.**
- **What P-F5 tests.** P-F5 tests the one-step log score of the whole x
  density. On the event q_next forecasts (x ≥ 3), the dev-fitted F5 showed
  no out-of-sample gain in 2026, while its x log score was positive (review
  of 2026-12-01; scripts and printed outputs in
  `research/trading/v2/evidence/f5_qnext_2026/`):
  - in 2026 (2026-01-02..11-23, against v2's frozen S1, 225 days), the x
    log score gained +0.0027 per observation (t 1.18), of which the part
    that is about the event's status was +0.00005 (t 0.06). q_next's Brier
    score was 0.05% worse (daily t −0.25);
  - on the dev walk-forward that decided F5, the x log score gained
    +0.0024 (t 2.16), the event part +0.0006 (t 1.25), and the Brier score
    0.22% (daily t 0.99).
- **The narrow reading.** A P-F5 claim therefore adopts F5 for the x
  density and the stock state, not for q_next. F5 would enter q_next only
  after its own declared test on q's event.
- This narrows what a claim implies. It changes no statistic or threshold.

**Revision (2026-12-01, before first use).**
- "five sessions" is corrected to four. At the commit (10:02 UTC on 12-01)
  the sessions of 11-24, 11-25, 11-27 and 11-30 had traded.
- A1 said "the read reports" the masked statistics and "the read lists" the
  stock-days, but the read computes neither. It now names the script, the
  pull, the closures and the file.
- A2 cited LOG.md, which holds only the conclusion. The evidence is now
  committed and cited.

**Second revision (2026-12-01, before first use).**
- The addenda said nothing here touches the four sessions already traded,
  but A1's lines cover them, and its motivating gap is one of them. It now
  says so.
- A1 said closures are declared "each with `--reason TEXT`", but the script
  takes one reason, and a repeated flag silently kept only the last. One
  reason now names every declared date, and a repeated flag refuses.
- The procedure checked only the prospective pull. It now checks the dev and
  holdout caches too, and reproduces the read's statistics before it masks.
- The pins could be rewritten after the read, and a rerun overwrote the
  first output. The rule moved into the pinned script, as for model 2.

**A3. How the read's results are read and written up (2026-12-07, before the read; no hypothesis, statistic, threshold, N or verdict mapping changes).**
- **When.** A3 was begun on 2026-12-05, after the sample's first sessions
  had traded. The work paused at 18:04 UTC that day (checkpoint 8bf6aa2) and
  resumed on the evening of 2026-12-07. The operator commits A3 before the
  2026-12-08 open (09:30 New York). By then nine sessions of the sample have
  traded: 2026-11-24, 11-25, 11-27, 11-30, 12-01, 12-02, 12-03, 12-04 and
  12-07 (the NYSE schedule in `src/fearsignal/trading/calendar.py`). If the
  commit slips past that open, the operator adds the later sessions to this
  list before committing.
  - The opening paragraph of these Addenda (lines 121-127) was written for
    A1 and A2. A3's reported-only lines (in A3.3, A3.4, A3.6 to A3.8, A3.11
    and A3.12) cover the whole sample, the sessions listed above included,
    and no verdict uses them. Its write-up rules and P-H5's resolved
    reference (A3.2 and A3.5 to A3.8) apply to the verdicts on the whole
    sample. They change no verdict rule.
- **Who saw what.** The eval audit and every agent that built A3 were blind
  to live outcomes and opened none of them. The operator saw the daily
  messages. They showed each session's own outcomes, one session at a
  time, and no aggregate beyond the counts that declared code computes,
  such as the alarm's (`docs/LIVE.md:302-311`; from 2026-12-05 also the
  never-aggregate rule, `docs/LIVE.md:313-346`, and `docs/DAILY_MESSAGE.md`).
  The operator states that nothing in A3 was chosen from what the messages
  showed. A3 was motivated by in-sample and 2026-holdout evidence only. Two
  exposures bear on P-H2:
  - until 2026-12-05 the messages also quoted each session's Brier
    comparison of q against climatology (`docs/LIVE.md:348-350`). Summed,
    those figures would give P-H2's BSS on part of the sample, and the rule
    against such sums dates from 2026-12-05 (`docs/LIVE.md:313-318`);
  - `EXTRA_SCORES.md`'s pooled means were computed on every run.
    `docs/LIVE.md:332-337` records them as never read.
- **Why.** The eval audit of 2026-12-05: findings F1, F6, F19 and F20, the
  residual notes of the rejected findings F5 and F18, completeness gaps 1
  and 3, and conflict C2. Its record is
  `research/evals/audit_2026-12-05/result.json`, committed in 46d5490
  (SHA-256 `cdedec041c6ccad756f4c7c83ae1fc0440bce41d7b768b9841fda35e8220dfa7`).
- **What does not change.** No hypothesis, statistic, threshold, N = 400,
  verdict mapping or claim rule. There is no "inconclusive" category, P-H2b
  is not relabelled as descriptive, and no pass condition is added. A3 says
  how results are read and written up, states operating characteristics by
  dependence, and declares reported-only lines. No verdict uses those lines.
  - One state is neither a pass nor a fail, and it is not an
    "inconclusive" reading of a result: P-H3 or P-H3b may have no case to
    apply its rule to (its share is None or NaN). `read_companions.py` then
    prints that row's pass, and each mapping line that needs it, as null
    with a note (its `verdicts`, lines 2121-2122 and 2181-2192). The
    registered mapping does not cover that case. The write-up reports it as
    such, and no rule for it is chosen after the read. On 2026, v2's read
    had 559 and 139 cases (`docs/RESULTS.md:84-85`).
- **Sources.** Every number below is quoted from a committed file, computed
  by a script committed with A3 (each cuts its inputs at 2026-11-23 and
  refuses a later row), or labelled an audit estimate (2026-12-05). A file
  named without a folder is in
  `research/v3/operating-characteristics/addendum_2026-12/`; its README
  lists inputs, seeds, draws, runtimes and how to rerun. "The reference" is
  `research/v3/read_companions_reference.json`, and its keys below are
  under `insample`. Line numbers cited in other files refer to those files
  as committed with A3.

**A3.1. P-H2's operating characteristic, by dependence (audit F1).**
- **What it is.** P(pass) of P-H2's rule (BSS > 0 and a pooled slope in
  [0.8, 1.25]) at N = 400, when q's true slope is b. Whole sessions are
  drawn from an in-sample world by a circular stationary bootstrap (mean
  block 20; block 60 in brackets), and q is rescaled to slope b. There are
  20,000 draws per world and block, seed 20261205, with a Monte Carlo s.e.
  of at most 0.0036 for each P(pass) and P(fail) (`oc_h2_episodes.json`,
  keys `oc` and `design`).

| world (`oc.<world>`) | b = 1.25 | 1.0 | 0.9 | 0.8 | 0.7 |
|---|---|---|---|---|---|
| 2026-like (`w2026`: 225 sessions, 1 severe day) | 0.52 (0.51) | 0.95 (0.96) | 0.83 (0.85) | 0.48 (0.49) | 0.09 (0.08) |
| episodic (`insample`: 849 sessions, 7 severe days) | 0.51 (0.55) | 0.64 (0.68) | 0.57 (0.58) | 0.41 (0.40) | 0.21 (0.20) |

- **P(fail).** With in-sample dependence, a calibrated q fails 0.04–0.05 of
  the time in the 2026-like world and 0.32–0.36 in the episodic one
  (`by_b.b_1.00.p_fail`). The registered table (lines 96-99), a normal
  approximation with a day-clustered s.e., puts this at about 0.01 and
  0.22 (its 2026 and dev rows). The slope's s.d. at b = 1 is 0.10–0.11 and
  0.20–0.22 (`slope_sd`), where that table assumed 0.089 and 0.183.
- **What a verdict is worth** (`likelihood_ratios`). For a true slope of
  1.0 against 0.7, a pass multiplies the odds by 10.4–12.8 in the 2026-like
  world and by 3.0–3.4 in the episodic one; a fail divides them by
  19.6–22.2 and by 2.2–2.5. For 1.0 against 0.8, a pass multiplies them by
  about 2.0 and by 1.6–1.7; a fail divides them by 11.2–12.3 and by
  1.6–1.9. Their Monte Carlo s.e. (delta method) is at most 0.32 for a
  pass and 0.76 for a fail (`pass_mc_se`, `fail_mc_se`).
- **One episode.** `one_episode` adds the April 2025 span (2025-04-03..04-17:
  11 sessions, 3 severe days) unchanged to every draw from 2026's sessions.
  At block 20 its P(pass) is 0.98 at b = 1.0, an upper bound, and 0.08 at
  b = 0.7, a lower bound, for a sample that holds one such episode; its
  slope spread is a lower bound. It is not the OC with one episode of that
  size (`worlds.one_episode.note`). With the span's sessions resampled
  (`one_episode_resampled`), P(pass) is 0.84 / 0.72 / 0.46 / 0.17 at
  b = 1.0 / 0.9 / 0.8 / 0.7.
- **The realized count.** The OC depends on how many distinct P-H2 severe
  days (A3.3) the 400 sessions hold. Episodic world, block 20
  (`conditional_on_severe_days.insample.block_20.by_distinct_count`; cell
  s.e. at most 0.030):

| distinct severe days | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| share of draws | 0.11 | 0.18 | 0.18 | 0.21 | 0.15 | 0.09 | 0.06 | 0.01 |
| P(pass), b = 1.0 | 0.38 | 0.45 | 0.66 | 0.78 | 0.79 | 0.71 | 0.71 | 0.82 |
| P(pass), b = 0.8 | 0.03 | 0.05 | 0.23 | 0.54 | 0.69 | 0.84 | 0.91 | 0.87 |
| P(pass), b = 0.7 | 0.00 | 0.00 | 0.05 | 0.26 | 0.37 | 0.54 | 0.60 | 0.46 |
| median slope, b = 1.0 | 0.76 | 0.78 | 0.88 | 1.02 | 1.09 | 1.16 | 1.17 | 1.13 |

  - With 0 or 1 severe day, a calibrated q passes only 0.38–0.45 here: its
    pooled slope reads low (median 0.76–0.78). In sample, too, the pooled
    slope is 0.739 without the episode spans (A3.3).
  - With 5 or more, a slope of 0.8 passes more often than a slope of 1.0 in
    this table: the pooled slope reads high (median 1.13–1.17 at b = 1.0).
    Part of this comes from draws that repeat a severe session, which a
    real sample cannot: 49% to 63% of those draws do. In the draws without
    a repeat (`no_repeat`), P(pass) at b = 0.8 against b = 1.0 is still
    0.84 against 0.82 at 5 and 0.92 against 0.82 at 6; at 7 it is 0.80
    against 0.90 (105 draws). Cell s.e. 0.012 to 0.039. With that many
    severe days a pass says little about 1.0 against 0.8.
  - In the 2026-like world a calibrated q passes 0.95–0.96 with 0 or 1
    severe day (`conditional_on_severe_days.w2026`). Which world the sample
    resembles is not known in advance. So the verdict is written beside the
    realized count (A3.4) and both tables above.
  - A3.1's tables change no verdict and no wording. A pass or a fail is
    written as A3.2 says, whatever the count. The cell for the realized
    count is quoted beside the verdict as an operating characteristic,
    never as a reason to set the verdict aside.
- **The audit's figures** (audit estimate (2026-12-05)): 0.97 / 0.5 / 0.13
  at b = 1.0 / 0.8 / 0.7 on 2026-like days, and 0.68 / 0.41 / 0.26–0.30
  "with an episode the size of April 2025" (`audit`). The second set is
  the episodic world's (`audit_comparison`, row (ii)). The gaps come from
  the method (the audit recentred the slope; here q is rescaled), from the
  q used (v2's frozen q in the audit's 2026-like world) and from the
  audit's Monte Carlo error (`audit_comparison`).

**A3.2. How P-H2 is written (audit F1, and F6 item B).**
- **A pass** is written "pooled slope X in [0.8, 1.25] and BSS > 0", always
  beside the within-day and between-day slopes (the read's
  `P_H2_detail.within_between`). It is never written "calibrated" alone. X
  has enough decimals to show its side of each edge. The verdict mapping's
  label "calibrated tail-risk forecaster" (line 114) is unchanged, and it
  is written with the same wording beside it.
- **A fail** is written "pooled slope X outside the band (below 0.8)" or
  "(above 1.25)", or "BSS <= 0", or both, beside the same two slopes.
- There is no "inconclusive" category. No outcome changes v3, which stays
  hash-locked (lines 34-36). The read's outcome can lead only to a
  dev-only investigation under `docs/V3.md` §1 (declared candidates,
  selection on the 2023–2025 walk-forward, the SPA gate). Anything it
  adopts is a new version, judged on sessions after its own freeze.
- **What a pass shows.** A P-H2 pass shows calibration pooled over all
  scored stock-days, and only as the pooled slope and BSS measure it. It
  does not establish a slope ≥ 0.8 (lines 101-102); A3.1 states what it is
  worth. A P-H2b claim, read as A3.6 says, adds at most that q's Brier
  score beat the |x| EWMA's on the sample. It is evidence that q is better
  scaled only when its SB(20) lower bound is above 0. Neither shows that
  the per-name probabilities are right, or that q ranks names well within
  a day. This narrows what a pass implies; it changes no statistic or
  threshold.
  - Audit F6(B) words it more strongly: "A P-H2 or P-H2b pass certifies
    pooled and day-level calibration, and that q is better scaled than the
    |x| EWMA". A3 departs from that wording on purpose. F20(2) makes a
    P-H2b claim weak evidence (A3.6). And the rule does not test day-level
    calibration: the between-day slope is a separate reported line (1.572
    in sample, below).
- **Why.** The pooled slope blends the within-day and between-day slopes,
  so one can offset the other, and a forecast with no per-name information
  can pass:
  - In sample, the pooled slope of 0.970 combined a within-day slope of
    0.586 and a between-day slope of 1.572 (`p_h2_dependence.estimates`).
  - Ranked by q, names within a day fared no better than ranked by the
    EWMA: within-day AUC 0.574 against 0.577, difference −0.003, SB(20)
    [−0.018, +0.012], each of 601 days weighted equally
    (`f6_lines.all_days.within_day_auc` and `.stationary_bootstrap`).
  - The within-day part of the BSS was 0.0011 of 0.0142, SB(20) [−0.0020,
    +0.0038] (`f6_lines.all_days.brier_split`).
  - On 2026, a forecast giving every name that day's mean of v2's frozen q
    would have met P-H2's rule (BSS +0.38%, slope 1.06, s.e. 0.40), and
    v2's q ranked names within a day slightly worse than the EWMA (AUC
    difference −0.026, 95% interval −0.051 to −0.001). These are audit
    estimates (2026-12-05).
- `research/v3/read_companions.py` prints these wordings (its `verdicts`).

**A3.3. P-H2 shock days, severe days and episodes (`rules_h2.py`; output `rules_h2.json`).**
- **Shock day.** A target session on which at least 1/4 of the stock-days
  P-H2 scores have x ≥ 3. **Severe day:** at least 1/2. A session with
  fewer than 67 scored stock-days (half of the 134 names) is thin and never
  counts.
- **Episode.** Shock days at most 5 positions apart form one episode. Its
  span runs from its first shock day through the 5th position after its
  last, cut at the sample's end. A position is a row of the read's own
  panel.
- **Input.** The stock-days P-H2 scores, with A1's mask not applied. These
  are not the daily caveat's shock days, which are origins with at least 5,
  10 or 20 names at x ≥ 3 (`outputs/reports/caveats.json`,
  `at_risk.after_shock_days`).
- **At the sample's start.** The rules classify the sample's own sessions,
  so the sample's first shock day starts a new episode. The last in-sample
  episode (shock day 2026-11-20; `insample.episodes`) has an uncut span that
  passes 2026-11-23. `read_companions.py post` names the sample sessions
  inside it (`counts.pre_sample_episode_reaching_the_sample`). Its
  leave-one-episode-out lines and P-H2b's decomposition do not cover them.
- **Chosen on in-sample data only,** as round fractions that sit in gaps of
  the daily shares. Any shock threshold from 0.2389 to 0.2835 gives the
  same 18 days, any severe threshold from 0.4716 to 0.5365 the same 7 days,
  and any gap from 3 to 10 the same 12 episodes (`insample.sensitivity`).
  The audit's exploratory 0.20 share gives 26 days and 15 to 19 episodes
  over those gaps.
- **In sample** (849 sessions, 122 to 134 scored names each, none thin): 18
  shock days, 7 severe days and 12 episodes covering 77 sessions
  (`insample.counts`). The shock days carry 84.5% of the pooled slope's
  day-clustered variance and 98.9% of the net Brier gain over climatology
  (`insample.what_shock_days_carry`). Without every episode span, the
  pooled slope is 0.739 and the BSS 0.0024
  (`insample.insample_reference_lines.without_all_episode_spans`).
- They are descriptive strata for the OC table and the companion lines.
  They change no statistic, threshold or verdict.

**A3.4. Post-read lines, with their in-sample reference values (audit F1(2), F6(C), F20(7)).**
- `research/v3/read_companions.py post` computes these after the read, from
  the read's own pull. It first reproduces every registered number within
  1e-12, and refuses otherwise. Every line is reported only, beside the
  verdicts. It also prints the sample's counts of shock days, severe days
  and episodes, which A3.1's conditional table is read against.
- Its reference mode computed the same lines on the in-sample window: 849
  target sessions (2023-07-10..2026-11-23), 109,082 stock-days and 3,690
  events (`sample`). They are reference values, not evidence.

| line (key under `insample`) | in sample |
|---|---|
| pooled / within-day / between-day slope; BSS (`p_h2_dependence.estimates`) | 0.970 / 0.586 / 1.572; 0.0142 |
| pooled-slope s.e. by day / 5-session / 20-session block (`p_h2_dependence.clustered`) | 0.123 (849 clusters) / 0.146 (170) / 0.152 (43) |
| BSS s.e. by day / 20-session block (`p_h2_dependence.clustered`) | 0.0051 / 0.0067 |
| SB(20) intervals, descriptive (`p_h2_dependence.stationary_bootstrap`) | pooled [0.673, 1.240]; within-day [0.464, 0.708]; between-day [0.947, 1.945]; BSS [0.0024, 0.0270] |
| leave one 5-, 10- or 20-session block out (`p_h2_dependence.leave_one_block_out`) | pooled slope 0.846–1.013; lowest BSS 0.0079–0.0083 |
| leave one episode out (`p_h2_dependence.leave_one_episode_out`) | without April 2025: slope 0.834, BSS 0.0076 |
| share of the net Brier gain from the top 5 / 10 days (`p_h2_dependence.brier_gain_top_days`) | 0.730 / 0.993 |
| observed over forecast by origin (`p_h2_dependence.reliability_by_origin_strata`) | acute fear or worse 1.91 (20 sessions); a shock day 1.98 (18); day-mean q below its median 0.85 |
| within-day AUC, q / EWMA (`f6_lines.all_days.within_day_auc`) | 0.574 / 0.577 (601 days) |
| top 5 by q: realized over stated; over all names (`f6_lines.all_days.top5_q`) | 0.733; 1.79 |
| observed over forecast at q ≥ 0.10; quiet-day standouts (`f6_lines.all_days.q_ge_0.10`; `f6_lines.quiet_origin_days.quiet_day_standouts`) | 1.09; 0.50 (19 hits in 281 stock-days) |

- The lines of P-H2b, P-H4, P-H5 and P-H6 are in A3.5 to A3.8, the products
  in A3.11 and universe completeness in A3.12.

**A3.5. P-H5's reference, resolved (audit F20(1)).**
- **The reference.** "The sign matches dev" reads dev's stored 20-day slope,
  −0.00484 per unit of M (`outputs/dev/dev_reference.json:268`; its 1B t
  was −0.33, p 0.74, on 605 rows, :267-270). v2's renderer applied the rule
  this way (`src/fearsignal/report.py:41-42`; the slope is passed at :71).
  For v3 the read computes no P-H5 verdict; `read_companions.py` applies
  the rule the same way (`p_h5_verdict`, lines 1110-1119). So P-H5 is
  claimed only if the Hodrick 1B p < 0.05 and the prospective 20-day slope
  is ≤ 0. This resolves the reference; it does not redefine it.
- The estimation window's slope (+0.00137, 1B t −0.016;
  `outputs/v3/estimation_reference.json:268-269`) is a tier-C in-sample fit
  (`docs/V3.md:24`). It is not the reference.
- A significant positive slope is written "not claimed: opposite to dev".
- **Coupling bias.** Fear rises on the days the basket falls. In sample, the
  return shock and M's same-day innovation correlate at −0.68, and M's
  persistence is 0.929 (`oc_family.json`, `P-H5.calibration`). With no
  predictability, this pushes the 1B t up: its mean is +0.33 to +0.35,
  against −0.01 uncoupled. A false claim then has probability 0.010, and a
  significant positive slope 0.0484 or 0.0515, against about 0.025 each
  uncoupled (`family_table`, P-H5). At persistence 0.98, not calibrated, a
  significant positive slope has probability 0.067 (`P-H5.sensitivity`).
  So the claimable side is conservative, and a significant positive slope
  is weak evidence.
- **Hindsight.** The universe was chosen with 2026 hindsight
  (`README.md:225-227`). That biases the pre-sample references, dev's slope
  among them, not the prospective returns.
- **No costs.** P-H5 uses close-to-close returns with no costs. It measures
  predictability, not a trade.

**A3.6. How P-H2b is written (audit F20(2)).**
- The claim rule is as registered: claimed if the BSS against the |x| EWMA
  is > 0. P-H2b is not relabelled.
- A claim is printed "point estimate above zero; P(claimed | no edge) about
  0.5", with its SB(20) interval. With no edge the rule claims 0.50 to 0.56
  of the time: 0.55 and 0.56 with all in-sample days (blocks 20 and 60),
  0.50 with 2026's days (block 20); Monte Carlo s.e. 0.008 (`oc_family.json`,
  `family_table`, P-H2b, `simulated_false_claim_rate`). At the dev
  walk-forward edge (+0.35%, `outputs/dev/walkforward.json:771`), a claim
  multiplies the odds of an edge by only 1.265, 1.293 or 1.637 (Monte Carlo
  s.e. 0.012 to 0.023; `likelihood_ratio_of_a_claim_at_the_dev_edge`).
- It is called evidence of an edge only if the interval's lower bound is
  above 0. With no edge that happens 0.014–0.076 of the time
  (`interval_reading`).
- In sample: BSS 0.0156, SB(20) [0.0027, 0.0284]. The April 2025 span
  contributed −0.0050 and the days outside every episode span +0.0176 (the
  spans of A3.3; `p_h2b`).

**A3.7. P-H6 stays descriptive (audit F20(3)).**
- It is reported against the base rate, as registered. The companion adds
  an episode view with a frozen rule: days with M_pct ≥ 2 at most 5
  sessions apart form one episode, on the full calendar. A sample episode
  starts on or after 2026-11-24. A run that began before the sample and
  continues into it is listed, not counted.
  - Only the run of the last in-sample alert day, 2026-11-20, can continue
    into the sample. It does if the sample has an alert day within 5
    sessions of it (2026-11-24 to 11-30). In the reference, 2026-11-05 and
    2026-11-20 are separate one-day episodes (`p_h6.episodes`), so the
    11-05 run ended before the sample.
  - Audit F20(3), and `read_companions.py`'s docstring (line 106), name
    both alerts. Its code lists a run only if the run reaches the sample
    (lines 1175-1189).
- It prints: n episodes; k of n first alert days with VXN ≥ 24.67; the
  two-sided 95% Clopper-Pearson interval and the one-sided 95% lower bound;
  the base rate b and P(Bin(n, b) ≥ k); and each first alert day's lead or
  lag to VXN.
- **Write-up rule.** Day-level precision, of alert days (M_pct ≥ 2) and of
  conviction days (M_pct_lo ≥ 2) alike, is written only beside that episode
  table.
- In sample: 7 of 7 episodes (20 alert days), interval [0.590, 1.000],
  lower bound 0.652, b = 0.20 (by construction: the threshold is the
  in-sample 80th percentile, line 23), P(Bin(7, 0.20) ≥ 7) = 1.3e-5
  (`p_h6`).

**A3.8. P-H4's real size, and a robustness line (audit F20(4)).**
- **Size.** At N = 400 the registered rule (Clark-West t, Bartlett 4 lags,
  one-sided p < 0.05) claims 0.054–0.069 of the time with no effect, in
  four data models calibrated in sample: GARCH-t or SV-t returns, with an
  AR(1) or a two-component residual for M. There are 20,000 replications
  each, with a Monte Carlo s.e. of at most 0.0018 (`oc_family.json`,
  `family_table`, P-H4). With more persistent residuals, not calibrated, it
  reaches 0.067–0.082 (`sensitivity_not_calibrated`). The audit's analytic
  8.7% (audit estimate (2026-12-05); 0.0875 here for a triangular MA(4))
  assumes a centred t; the simulated t's mean is −0.30 to −0.35
  (`t_of_registered_statistic`).
- **Robustness line.** The same differential with a rectangular 4-lag
  long-run variance, the kernel of `stats.diebold_mariano` (Bartlett
  weights if that variance is not positive; one-sided normal p). Its size
  is 0.036–0.046 in the calibrated models, and 0.040–0.055 in the settings
  that are not calibrated (`robustness_line_rect4`,
  `sensitivity_not_calibrated`).
- **Write-up rule.** The claim rule does not change. The result is written
  (`read_companions.py`, lines 1036-1040):
  - claimed, and that line's p ≥ 0.05: "claimed by the registered rule;
    not robust to the 5-day overlap";
  - claimed, and that line's p < 0.05: "claimed by the registered rule;
    the rectangular-kernel line agrees";
  - not claimed: "not claimed by the registered rule", whatever that line
    shows.
- In sample: Clark-West t 3.90, rectangular t 3.28 (p 0.0005). The top
  market episode (2024-08-01..08-05) carries 0.17 of the numerator; without
  it t is 3.62. On the rows outside every episode t is 2.57 (rectangular
  2.21) (`p_h4`).

**A3.9. False-claim rates of the tests with a claim rule (audit F20(5)).**
The registered multiplicity rule (lines 58-62: Holm over P-H4 and P-F5) is
unchanged. This table only states each test's false-claim rate at N = 400
(`oc_family.json`, `family_table`):

| test | claim rule | false-claim rate |
|---|---|---|
| P-H1b | lower bound > 0, for each of two comparisons | not simulated, nominal 0.025 each |
| P-H2b | BSS vs the \|x\| EWMA > 0 | 0.50–0.56, simulated |
| P-H4 | one-sided p < 0.05 | 0.054–0.069, simulated (nominal 0.05) |
| P-H5 | 1B p < 0.05 and a slope ≤ 0 | 0.010, simulated with coupling (nominal 0.025) |
| P-F5 | one-sided p < 0.05 and the market condition | not simulated, nominal 0.05 |

- If the tests were independent, P(at least one false claim) would be
  0.611, or 0.161 without P-H2b (`family_wise_independence_approximation`).
  They are not independent. The line shows only that P-H2b's point-estimate
  rule dominates these five rates.

**A3.10. What P-H5 and P-H6 do not say (audit F20(6)).** Neither tells
whether acute fear calls for de-risking or for buying. The registered
tradable lines are model 2's reported-only RF1, a de-risking overlay, and
SR1, a systemic-reversal buy (`research/trading/PROSPECTIVE.md:488-494`;
`docs/TRADING.md:52` and `:54`; RF's dev pass rests on one episode,
`docs/TRADING.md:79-80`), and CW's read of its long-equity family
(`research/trading/long/CW.md`, sections 6.3 and 6.4, from line 315). No
tradability layer is added to model 1.

**A3.11. Scope of the read's labels (audit F19(4), F5 and gap 1).**
- **Live products.** The labels do not cover the next session's band
  probabilities, P(acute or worse), P(calm within 5), the count range, the
  vol range or the band line on model 2's action sheet. A pass validates
  none of them. `read_companions.py`'s product lines score them after the
  read, and they are declared now as unable to validate them: the audit
  puts the sessions needed at 926 for the band RPS gap and about 6,900 for
  P(acute or worse) (audit estimate (2026-12-05)). The lines compare each
  analog product (for the vol range, the HAR+M forecast) with the
  baselines that apply to it: the band table, persistence and climatology.
  They score them by the RPS, the Brier score, the pinball loss and the
  interval score, over all origins and in strata defined at the origin
  only (its band), each with its origin and episode counts, and give SB(20)
  intervals for the mean differences over all origins (`products`).
  - In sample, the 20 acute-or-worse origins fall in 7 episodes
    (`products.by_origin_band`). Over all 849 origins, the analog band
    probabilities beat the band table on the RPS (0.0257 against 0.0279),
    but not on those 20 origins (0.135 against 0.113). Over all origins the
    table also scored better on P(acute or worse) (Brier 0.0194 against
    0.0210). A handful of episodes decides each comparison.
- **Not "beyond VXN or option IV".** No label of the read (due in 2028)
  means "beyond VXN or listed option IV". P-H4's "beyond HAR" is beyond a
  HAR of past basket volatility. H_VOL1 (`research/trading/v2/H_VOL.md:56`)
  and R-HVOL2 (`research/trading/PROSPECTIVE.md:435`) ask the
  implied-volatility question.
- **Decision timing.** A P-H2 pass bears only on the close-anchored event:
  a low at least 3 own sigma below the previous close. It does not show
  that acting at the open avoids such drops.
  - In sample, 16% of the 3,690 drops of x ≥ 3 had already opened at least
    3 sigma below the previous close, and 41% at least 1.5 sigma. The
    median share of the drop already in place at the open was 0.31
    (`timing_g1.json`, `windows.in_sample.groups.all`).
  - In 2024–2025, q's Brier skill against climatology on events still
    ahead at the open was +0.0158 [−0.0034, +0.0352] for x ≥ 3 not already
    3 sigma down at the open, and +0.0101 [−0.0060, +0.0300] for an
    open-to-low drop of 3 sigma. The registered event on the same
    stock-days scored +0.0179 [−0.0017, +0.0364], so that window's
    intervals all cover 0
    (`arm_b_skill_on_events_still_ahead_at_the_open.audit_window_2024_2025`).
    Over the whole in-sample window, the first event's interval excludes 0
    (+0.0124 [+0.0003, +0.0253]) and the second's does not (+0.0063
    [−0.0047, +0.0188]) (the same key's `in_sample`).
  - These shares describe paths to the session's low, which no order
    realizes.
- **The audit's gap-1 trigger fired** (`trigger`). On 2024–2025 days with 1
  or 2 names hit, 0.51 of the drops had already opened at least 1.5 sigma
  down, and the 2024–2025 intervals above cover 0. Its three items are
  handled as follows:
  - the scope sentence: the bullet above;
  - a fixed pre-open line: its text is in `timing_g1.json`
    (`consequences.fixed_pre_open_line_text`). Quoting it in the daily
    message is a change to the Fixed caveats of `docs/DAILY_MESSAGE.md`,
    made through that file's own channel, not here;
  - an open-anchored post-read line: `read_companions.py` has none. One can
    be added only by a dated, disclosed addendum that edits that file
    (A3.14).

**A3.12. Universe completeness (gap 3).** `read_companions.py post` prints,
beside the verdicts and descriptive only, each name's sample sessions with
a usable bar in the read's pull, and the names that miss any session. It
also prints a sensitivity, reported only and with no verdict: P-H2's BSS
and pooled slope, and P-H2b's BSS, with the bars the pull lacks filled from
the live archive (`data/raw/archive/live/`, read only). The read's code is
unchanged. In the reference (the last 400 in-sample sessions,
2025-04-23..2026-11-23), 133 of 134 names are complete; SNDK lacks
2026-11-20 and 11-23 (`universe_completeness`).

**A3.13. Rerun procedure (audit F18).**
- The read is deterministic: its bootstrap intervals use fixed seeds
  (`src/fearsignal/stats.py:146` and `:165`). A rerun on the same inputs and
  code repeats its numbers.
- As the sample line says (line 22), a second read needs a logged reason.
  `pipeline.prospective` refuses to run again without one, and it writes
  each start, with its reason, to `outputs/prospective/RUNLOG.md` before it
  loads any bar (`src/fearsignal/pipeline.py:446-448` and `:464-468`).
- A rerun overwrites `prospective_results.json` (`pipeline.py:498`), and
  RUNLOG.md records only each start and completion, not results
  (`:464-468` and `:504-505`). So before any rerun, the first results file
  is committed, or copied with its SHA-256 written into the rerun's logged
  reason.
- Which read stands is fixed now, before any rerun: the first completed
  read. A later read replaces it only if the rerun's logged reason shows,
  by a check that does not use the first read's results, that the first
  read did not compute the registered statistics on the registered inputs.
  If the read is ever run again, the write-up gives every completed read,
  each with its RUNLOG.md rows and reason. The reads that do not stand are
  reported beside the one that does, as sensitivities.
- After the read has started, a name missing from its pull is handled by
  A3.12's sensitivity, not by a new pull or a rerun. Audit gap 3 calls a
  re-pull after the read a second look.
- `read_companions.py post` reproduces the results file on disk and
  records its SHA-256, so its lines name the read they describe. Its own
  second run needs `--rerun-reason` and writes
  `read_companions_post_r2.json` beside the first.

**A3.14. Code of record (audit conflict C2).**
- `research/v3/read_companions.py` is committed with A3. Its SHA-256 is
  `ab2baf0dcdd62ef6f27e42d9fbbf0da5fd21d9930bdfdcd305b78a32cba921f8`.
  Any later edit of it is a dated, disclosed addendum. Post mode refuses a
  reference file that another version wrote (or a changed `rules_h2.py`),
  so the edited file then regenerates the reference.
- The files behind the numbers above, with their SHA-256 at this addendum:

| file | SHA-256 |
|---|---|
| `research/v3/read_companions_reference.json` | `c00622095bc8e2bf9f1818d387610b9251c0632db533193662f7a0a77a11bea2` |
| `rules_h2.py` | `513e4c1ca75caa9724e0987d2fe225283fe753934c268e780d076449ea76b9cb` |
| `rules_h2.json` | `d547c87112f67646fec52b190f0e104a24e1436c1e71b8c43286ed02a7a5f391` |
| `oc_h2_episodes.py` | `4f2285d4e7d9d5d04b22a805681a3b09d924dbcea1f8bede4e6f3ebf8dbd6566` |
| `oc_h2_episodes.json` | `d6dd2a9405ade3b469c2357734d622523d12cf7c15ec6f06983067f94550276f` |
| `oc_family.py` | `28300b33c85e43c3dc08cc44f21d4e1fc9f28a7ae1a7d845163fe659a4381de1` |
| `oc_family.json` | `9471e3421dd0b48311783a8acde153175802ecf37501111e0ed5017dbd9407a2` |
| `timing_g1.py` | `01a7fec08085ac5e77a72ca1a0edd5bdc3090e53950f50e51d55935cd7ab0e57` |
| `timing_g1.json` | `40f7796f9996d53d7788ce6d5878b93c3db6b4e083dd99b817b1d1bc07a3dc89` |

- Their tests use synthetic fixtures only: `tests/test_read_companions.py`,
  `tests/test_oc_addendum_h2.py` and `tests/test_oc_addendum_family.py`.
- The registered OC files in `research/v3/operating-characteristics/`
  (`oc_h1.py`, `oc_h1_report.py`, `oc_h2.py` and their outputs) are
  unchanged.
