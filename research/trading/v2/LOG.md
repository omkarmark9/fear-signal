# Trading model v2: research log (checkpoints)

Newest entries at the bottom. Each entry gives the time (UTC), what ran,
the result, the commit, and the next step. To resume after a reset, read
this file and `PLAN.md`, then continue from the last "next" line.

## 2026-11-28, start

**State.** v1 is complete:
- dev selection 3065e17;
- holdout b3be90a;
- review fixes through 6ad09dc.

ND1 is at Tier 1 (pilot, rotation); SR is at Tier 0; RF is off.

**Done.** PLAN.md declares:
- the permutation space: 108 Round-1 trials plus 10 v1 trials;
- the statistics: StepM, SPA, PBO/CSCV, DSR;
- the mechanical selection rule.

It was written before any v2 trial ran.

**Next.**
1. Fetch the earnings calendar for 2023-12..2026-11 (background agent).
2. Build `trading/multitest.py` and `trading/explore.py`, with tests.
3. Register the v1 trials.
4. Run Round 1.

## 2026-11-28, framework built; Round 1 run (except E4)

**Done.**
- `trading/multitest.py`: StepM, PBO/CSCV, DSR, effective trials (eeba2f6).
- `engine.run_weights` (eeba2f6).
- `trading/explore.py`, the runner and append-only registry (f3fcbd7).
- Registered: the 10 v1 trials plus 96 Round-1 trials. Total 106, in
  `outputs/trading/v2/trials.jsonl` and `trial_series.parquet`.

**Round-1 results on dev** (t of each trial's performance series):

| family | t range | note |
|---|---|---|
| E1, news drift (bearish information) | +0.56 to +1.98 | positive in all 32; best calm, x ≥ 3, g ≤ −1.5, H 40 |
| E2, good-news drift (long) | −3.11 to −0.17 | negative in all 16: good-news gaps on calm days reverse (MAX/lottery-like) |
| E3, systemic reversal (long) | −1.77 to +1.54 | v ≤ −1.5 negative; v ≤ −2.5 positive (best H 10) |
| E5, fear factor | −1.35 to −0.20 | Z and I rank identically, so 4 pairs are duplicates |
| P, risk-based construction | −0.62 to +0.81 | no Sharpe gain; EWMA k = 2 best |
| T, overlays | −0.58 to +1.33 | staircase on 1.0, cut 0.5 best; vol target negative |
| V1 | SR −1.30..−0.60, ND +1.65..+2.02, RF +0.88..+1.21 | 1/H series |

**Next.**
1. Run E4 once the earnings calendar is in.
2. Compute the registry statistics: StepM, PBO, DSR.
3. Round 2, adaptive and logged:
   - E2 faded (both signs counted);
   - idiosyncratic-shock and IVOL/MAX avoidance;
   - more extreme E3.

## 2026-11-28, Rounds 2–5 run: 191 trials registered

**Earnings data.** 1,657 report dates (Robinhood calendar, 2023-11..2026-11).
After dropping stale unverified dates, 1,651 remain, covering 1,049
reaction sessions in dev. The SHA-256 is locked in
`config/trading_v2_inputs.json`.

**Results on dev**, as t of each trial's performance series:

| round | family | result |
|---|---|---|
| R1 | E4, earnings reaction | bad reactions as bearish information +1.8 to +2.9 (all 6 positive); good reactions held long −0.6 to −2.2 (all 6 negative) |
| R2 | E2F, good-news gap-ups faded | up to +2.28 |
| R2 | E6, idiosyncratic gap of either sign | +2.60 (H 10) |
| R2 | MAX / IVOL avoidance | −0.35 / −0.96: the classic anomalies do not hold here |
| R2 | E3 with v ≤ −3 | negative |
| R2 | ensembles | E1 +1.81, E6 +2.13, E1+E2F +2.04 |
| R2 | clean basket (gaps, H 20), long-only | **+2.72** |
| R3 | **E7**, earnings reaction of either sign ≥ 3σ, bearish information | **+3.17 (H 20), +3.65 (H 40)** |
| R3 | clean basket on earnings flags | +0.2 to +2.1; H 20 gaps remains the best clean basket |
| R3 | theme ensembles | +2.25 / +2.42 |
| R4 | E7 conditioned on model 1 | calm market +3.09 against high fear +1.36; Z ≥ 2 +2.92 against Z < 2 +1.92; inverse-vol weights +3.38; thr 4: +2.77; H 60: +2.73. No gain over plain E7. |
| R5 | E8, EPS surprise | good surprises long −2.0 (negative); bad weak |
| R5 | E9, beat and drop | +2.26 (H 40) |
| R5 | E10, announcement premium | +1.74 held through the report, +0.20 if not |

**Theme.** A stock-specific news shock is followed by underperformance
against β × basket for 20–40 sessions, *whichever its sign*.
- Bad news drifts on.
- Good news reverses.

Six independently built families agree. Model 1's conditioning adds
nothing to the news rule.

**Registry statistics after Round 3** (165 trials):
- effective independent trials 11.4;
- StepM rejects E7 at H 40 and H 20 (critical t 3.06);
- PBO 0.32;
- DSR of E7 H40 0.84, short of the 0.95 required.

**Next.**
1. Recompute the registry statistics at 191 trials.
2. Run candidate diagnostics on the StepM-rejected trials: placebo,
   same-stock, intercept and plain basket, by year, leave-one-episode-out,
   top-event dependence.
3. Apply the declared selection rule.

**Declared now, before any 2026 read of v2.** If no trial passes the
whole rule, the StepM-rejected trials are still read on 2026 once, as
descriptive figures. They stay at Tier 0 and become the pre-registered
hypotheses for the prospective test.

## 2026-11-28, exploration closed; declared selection applied

**Rounds 6–7.**
- E11 no-news losers bought as reversals: t −3.5 to −3.9; faded: +3.16.
- E11 no-news winners as bearish information: +3.30.
- Segment shocks: negative.
- Model 1's q_next spike: about 0.
- The unified any-shock rule (E14): only +0.05 to +1.67, and its clean
  basket is null. The theme does not survive unification, which argues
  that its strong members are partly products of how they were cut.

**Registry.** 215 trials, 14.6 effective; StepM critical t 3.14; PBO 0.184.

**StepM rejects five trials** (`outputs/trading/v2/selection.json`):

| trial | t | Sharpe | DSR | other gates |
|---|---|---|---|---|
| E7 H 20, thr 3 | 3.17 | 2.05 | 0.70 | episode t 1.79 < 2 |
| E7 H 40, thr 3 | 3.65 | 2.13 | 0.74 | all others pass |
| E7 H 40, inverse vol | 3.38 | 2.04 | 0.70 | all others pass |
| E11 winners, H 5 | 3.30 | 2.47 | 0.87 | all others pass |
| E11F, H 10 | 3.16 | 1.82 | 0.58 | all others pass |

**Selection result: NO v2 CANDIDATE.** All five fail the deflated-Sharpe
rule (≥ 0.95). As declared above, the five are now read on 2026 once,
descriptively. They stay at Tier 0 and become pre-registered hypotheses
for the prospective test.

## 2026-11-28, descriptive 2026 read of the five StepM survivors: none replicates

`outputs/trading/v2/holdout_2026.json`; its start was logged in
`HOLDOUT_RUNLOG.md` before anything was computed.

| trial | dev t | 2026 t | 2026 placebo percentile | 2026 event mean (median) |
|---|---|---|---|---|
| E7 H 20 | 3.17 | 0.57 | 0.745 | +1.00% (+1.79%) |
| E7 H 40 | 3.65 | −0.07 | 0.555 | +0.70% (+1.21%) |
| E7 H 40, inverse vol | 3.38 | −0.24 | 0.500 | +0.70% |
| E11 winners H 5 | 3.30 | −0.50 | 0.330 | −0.94% |
| E11F H 10 | 3.16 | −0.38 | 0.475 | −0.75% |

**Conclusion.**
- The deflated-Sharpe gate was right to reject all five. They passed
  StepM, the placebo, the intercept test and both dev years, and still
  did not replicate.
- After 215 trials, v2 finds no return edge that survives.
- Model 1's validated skill is risk forecasting.

**Declared before running it.** The live sizing yardstick's QLIKE
advantage over EWMA (dev: −0.109 at h 5, −0.107 at h 20) is re-checked
on 2026 once. Same code, h ∈ {5, 20}, realized windows ending by
2026-11-27.

**Next.**
1. The 2026 QLIKE re-check.
2. A feasibility pilot for reconstructing historical implied volatility
   from Robinhood's expired contracts: can model 1's forecast volatility
   price options better than IV?

## 2026-11-28, the 2026 QLIKE re-check confirms the risk skill out of sample

`outputs/trading/sizing_qlike_2026.json`. It uses dev κ and dev code;
nothing was fitted on 2026.

| h | regime QLIKE | EWMA QLIKE | diff | s.e. | t | days |
|---|---|---|---|---|---|---|
| 5 | 0.4603 | 0.5059 | −0.0457 | 0.0351 | −1.30 | 223 |
| 20 | 0.2333 | 0.2934 | −0.0602 | 0.0447 | −1.35 | 208 |

The direction holds. The size is about half the dev advantage, and with
one year it is not significant on its own.

## 2026-11-28, H_VOL is pre-registered and its data collected

`research/trading/v2/H_VOL.md` asks whether model 1's forecast volatility
prices options: whether σ̃ adds information about realized vol beyond
implied vol, and whether straddles bought when σ̃ ≥ IV beat the rest.
- **Sample:** 10 split-free names × 34 monthly expiries (2024-02..2026-11),
  ATM call and put, entry 28 days before expiry.
- **Committed before any sample price was collected:**
  - d9629a1, the design;
  - ee71c7f, the operational details.

**Collection pass 1** used 7 background agents to fetch Robinhood
expired-contract daily bars. 136 of the 340 pairs came back with
placeholder entry bars, either interpolated or flat at 0.01. Those
strikes were listed after the entry day.

**Amendment 1** (f76facb) was made before any computation: use the
nearest strike that was listed at entry. Pass 2 (4 agents) applies it to
the 136 pairs.

Vendor data stays uncommitted. `config/hvol_inputs.json` locks it by
hash.

## 2026-11-28, H_VOL read: not supported (dev p 0.053); IV beats σ̃

Pass 2 found a listed-at-entry strike for 135 of the 136 placeholder
pairs. Mechanical checks of both passes found no violations, and the
inputs were locked at 61fa3ab before any computation. Each period was
then read once.

| | dev | 2026 |
|---|---|---|
| H_VOL1: σ̃'s information beyond IV | t 0.97, p 0.17 | t 0.82, p 0.21 |
| H_VOL2: straddles, σ̃ ≥ IV minus the rest | +14.5 points, p 0.053 | +27.6 points, p 0.11 |
| all straddles, mean net | +11.4% | +27.8% |

The declared rule says not supported. The full table and the post-hoc
QLIKE diagnostic are in `H_VOL.md`.
- Model 1's forecast beats EWMA but not implied volatility.
- Realized volatility ran above IV throughout 2024–26, which is a
  period effect.

**Next.**
- The model-2 prospective declaration: ND1, the risk-skill check, and the
  v2 and H_VOL hypotheses as exploratory.
- The v2 docs.

## 2026-11-28, prospective test drafted; review before the code lock

`research/trading/PROSPECTIVE.md` and `trading/prospective.py` were
committed at 4a1453d. The docs followed at d901138.
- **Sample.** The first 400 sessions after 2026-11-27, read once.
- **P2-1.** The ND1 gate series. A test checks that it reproduces the
  v1 2026 read exactly.
- **P2-2.** The QLIKE advantage over EWMA, with frozen v3 and h 20.
- **Multiplicity.** Holm, so each claim needs p < 0.05.
- **Live monitors.** The declared sequential guard and demotion now run
  in `trading-live` and can only lower a tier. There are no prospective
  events yet.

**Before locking.** An independent review is checking hvol.py,
prospective.py and both docs. `config/trading_prospective.json` will
pin the code tree only after its findings are resolved.

**Open item.** The holdout_v2 docstring and this log said the five v2
StepM survivors would "become the prospective test's pre-registered
hypotheses". PROSPECTIVE.md lists them as reported only. That will be
reconciled with a declared statistic and a strict replication rule
before the lock.

## 2026-11-28, correction: IV does not "beat" σ̃

The heading and text of the H_VOL read entry above said "IV beats σ̃" and
"Model 1's forecast beats EWMA but not implied volatility". The IV
comparison is a post-hoc QLIKE diagnostic, and it is **not
significant**: t 1.5 on dev and 0.4 in 2026 (H_VOL.md, HV-1). The
correct reading:
- listed IV's point estimates are better than σ̃'s, but not
  significantly;
- whether IV would make a better sizing yardstick is a hypothesis, not a
  finding.

The entry is left as it was written. This entry corrects it.

## 2026-11-28, review fixes (65fd237), then a second verification before the lock

**65fd237** fixed PR-1..PR-11 and HV-1..HV-9 (`REVIEW_hvol_prospective.md`).
That closes the open item above. The five v2 survivors are now
pre-registered replications with a strict rule: p < 0.01 and a placebo
percentile ≥ 0.95.

**Second verification.** A 141-agent adversarial workflow verified those
fixes before the lock (`REVIEW_prospective_lock.md`). It confirmed 63
findings, which reduce to 17 defects, L-1..L-17. All are fixed or
declared before the lock. The ones that mattered most:
- **L-1.** An unscheduled NYSE closure would have made the read refuse
  forever. A logged `--closed` declaration, checked against the data, now
  absorbs it.
- **L-2.** The firings log sat in a tracked folder that the read's
  checkout deletes. It moved to `data/raw`.
- **L-4.** After a read, live would have applied in-sample firings again.
  Live now counts afresh after the sample.
- **L-5.** An empty ND1 trade set crashed `trading-live`, with about an
  80% chance on 2026-12-30.
- **L-9.** A broken SNDK bar in the locked holdout pull would block every
  live run once Yahoo backfills it. The alignment now uses only usable
  overlap bars, and every existing panel is byte-identical.
- **L-10.** Names the vendor purges would leave the read with their
  events, which biases P2-1 toward a claim. Live pulls are now archived
  per ticker.
- **L-13.** The monitors' CR1-by-episode s.e. demoted ND on its own dev
  events. Both monitors now use the per-trade s.e. At the dev effect,
  ending at Tier 0 falls from 44% to 24% of samples, with the same
  detection when the edge is gone (`outputs/trading/monitor_oc.json`).

The claims P2-1 and P2-2, their thresholds and their power are
unchanged.

**Next.**
- Commit the fixes.
- Write `config/trading_prospective.json` from
  `prospective.declaration_record(<that commit>)`, commit it and push.
- Seed the per-ticker archive from the current pulls (git-ignored).
- Confirm that `fearsignal trading-prospective` refuses with "only N
  exist".

## 2026-11-28, round-3 verification of the L fixes; correction to L-13

**Run.** A third adversarial verification (six lenses, skeptics, a
completeness critic) checked 2ba0ae5 before the lock. A container restart
interrupted it, and it resumed from its journal. The six finders reported
31 findings. They reduce to 14 defects, R3-1..R3-14 (`REVIEW_prospective_lock.md`,
round 3).

**The serious ones.**
- **R3-1.** The archive itself was flawed. One harmless vendor revision
  in the first weeks froze a name for good, and a reused symbol or
  restarted history was later accepted over the old company's bars, after
  which the live panel could not be built. The archive is now the union
  of every pull:
  - the new pull wins wherever it has a bar;
  - archived bars fill only dates the pull lacks, on the pull's price
    basis;
  - another company's history is never merged.
- **R3-2.** The two monitor rules disagreed: re-spacing logged demotions
  versus deciding what to log. A logged firing could stop standing, and a
  counted one could go unlogged. The log is now the state: logged firings
  stand as they are, and the recomputation adds and logs only what they do
  not cover.
- **R3-3.** Firings logged between the sample's end and the read lapsed
  once the read ran. They now stand on top of its tier.
- **R3-4.** An all-NaN vendor row inside the sample could have become a
  401st session. Both loaders drop such dates, which changes no existing
  panel.
- **R3-5.** A malformed earnings calendar could still crash the read after
  its marker. The check now never raises.

**Correction to L-13.** The LOG entry above says the per-trade s.e. keeps
"the same detection when the edge is gone". At zero effect it is slightly
lower: Tier 0 in 67% of 110-event samples against 71% under the CR1
draft. At −1% and −2% per event it is higher (83% against 82%, 94%
against 93%). The 44% → 24% figure at the dev effect is right. As before,
the entry above is left as written and corrected here.

**Next.**
- Finish the round-3 skeptic pass and fix anything new.
- Lock: `config/trading_prospective.json` from
  `prospective.declaration_record(<the fix commit>)`.

## 2026-11-28, round-4 verification of the R3 fixes

A fourth verification checked b186bb6. A second container restart stopped
it after three of its four finders. Their 14 findings came with
reproductions, and most with tested patches. They reduce to 11 defects,
R4-1..R4-11 (`REVIEW_prospective_lock.md`, round 4), all fixed here.

**The serious ones.**
- **R4-1.** An in-sample firing first logged after the sample's end was
  counted twice, by the read and again after it. Only firings on
  post-sample events now carry.
- **R4-2.** A revised dividend made the archive call a name another
  company and freeze it. "Same company" is now judged on raw closes.
- **R4-3.** One bar served on a holiday came back on every load and made
  the read refuse. Fills are limited to sessions, and such bars are
  purged.
- **R4-5.** A dividend revised inside the November overlap would have
  stopped every live run. A single step now takes the junction's
  constant, and is reported.

Every existing panel and backtest input is byte-identical, and the full
suite passes.

**Next.** End-to-end reruns at this commit, then the lock.

## 2026-11-29, round-5 verification of the R4 fixes

A fifth verification checked 3c869db with three finder lenses, skeptics
on every finding and a completeness critic (49 agents). Its 26 confirmed
findings reduce to 14 defects, R5-1..R5-14 (`REVIEW_prospective_lock.md`,
round 5), all fixed here. None changes a claim, a threshold or the
stated power.

**The serious ones.**
- **R5-1.** R4-3's vendor-wide clause could not tell a placeholder served
  for most names on a holiday or a closure from a real session the vendor
  dropped. Only final bars of scheduled sessions are archived now; the
  read serves no archived bar on a declared closure; `archive-drop`
  removes such bars, logged.
- **R5-2.** A shorter pull was filled past its own end from provisional
  archived bars, which hid the caches-on-different-sessions refusal.
  Nothing is served after a pull's last session, and bars pulled before
  their session's close plus 30 minutes are never archived.
- **R5-4.** One corrected close or low in the November overlap would have
  stopped every live run and the read for good. The split factor is now
  the ratio most rows agree with; corrected bars are listed.
- **R5-5.** The read's result lived only in outputs/, which the declared
  checkout deletes. The marker now records each read's completion, with a
  git-ignored copy of its result; live applies it or refuses, never
  falls back silently.
- **R5-6.** Ignored untracked files were invisible to the clean-tree
  checks. Untracked files are now listed with no ignore rule applied.

Every existing panel and backtest input is byte-identical (18 digests).
The full suite and the end-to-end scenarios below pass.

**End-to-end checks** (a scratch harness, sha256 3ea0b0a0d7e716bd…,
committed in round 6 as `research/trading/e2e_prospective.py`; run on src
tree 6b9fbc54, which differs from e36f1b6's 1926f234 only in one
docstring of `data.live_panel`):
- **normal:** the read completes on 2026-11-30..2028-07-03 with exactly
  round 4's statistics; the result copy matches its record; a second read
  is refused.
- **closure:** 2027-06-08 declared with a reason gives 2026-11-30..2028-07-05.
- **noreason:** refused without a reason; left undeclared, refused with
  "missing ['2027-06-08']" and the `--closed` hint.
- **nocal:** refused before the marker (no marker written); with
  `--without-calendar` the five replications are not computable.
- **vwclosure, vwholiday, holrow, corrected:** each read completes with
  the statistics of closure or normal; the corrected bars are listed.
- **checkout:** with the outputs removed, live applied the read from its
  copy, and a re-read with a post-read firing completed.
- **live_today:** strict JSON, ND Tier 1, 0 closed events, the same
  next-session actions.

**Next.** A sixth, smaller verification of these fixes, then the lock.

## 2026-11-29, round-6 verification of the R5 fixes

A sixth verification checked e36f1b6 the same way (29 agents). Its 15
confirmed findings reduce to 10 defects, R6-1..R6-10
(`REVIEW_prospective_lock.md`, round 6), all fixed here. None changes a
claim, a threshold or the stated power.

**The serious ones.**
- **R6-1.** A vendor revision spanning several November-overlap rows (two
  adjacent corrected bars, a moved ex-date) still stopped every live run
  and the read. Only the junction's constant enters the panel, so the
  alignment now takes it from the rows after the last step and lists
  every step; it refuses only when no junction constant exists.
- **R6-4.** An undeclared closure whose withdrawn placeholder the archive
  held was read silently. The read now refuses a sample session that
  neither pull serves until it is declared closed or held.
- **R6-5.** 14 acquisitions or delistings during the sample would have
  stopped the read for good. Exits are declared at the read and checked
  against the data; each session's floor counts them, never below 75% of
  the universe.

Every existing panel and backtest input is byte-identical (18 digests),
and the full suite passes.

**End-to-end checks** (`research/trading/e2e_prospective.py`, sha256
f6b7282bece80223…, on src tree 0e060114, this commit's):
- **normal, closure:** exactly round 5's statistics; the result copy
  matches its record; a second read is refused.
- **vwundecl:** an undeclared closure whose placeholder the archive holds
  is refused ("come only from the archive"); declared, it reads as closure.
- **vgap:** a real session the vendor dropped for every name is refused
  until `--held`, and a wrong `--held` date is refused; then the read is
  normal's.
- **exits:** 14 undeclared departures are refused (too few names), as is a
  wrong exit date; declared, the read completes with at least 120 names.
- **adj2:** two adjacent corrected bars and an ex-date moved two sessions
  inside the overlap read as normal, with each step listed.
- **vwclosure, vwholiday, holrow, corrected:** as closure or normal.
- **checkout:** with the outputs removed, the counts come from the marker,
  live applies the read from its copy, and a re-read completes.
- **noreason, nocal:** refused as declared, before the marker.
- **live_today:** strict JSON, ND Tier 1, the same eight next-session
  actions as round 5.

**Next.** A seventh verification of these fixes, then the lock.

## 2026-11-29, round-7 verification of the R6 fixes

A seventh verification checked 9d393f7 the same way (21 agents). Its 12
confirmed findings reduce to 10 defects, R7-1..R7-10
(`REVIEW_prospective_lock.md`, round 7), all fixed here. None changes a
claim, a threshold, a statistic or the stated power. Most are documents
that stated more than the code does.

**The serious ones.**
- **R7-4.** A declared closure can remove a real session if the vendor
  dropped that session for every name, because the read cannot tell a
  dropped session from a withdrawn placeholder. The declaration, from the
  exchange's record, decides. The read now records, for every declared or
  archive-only date, how many names each archive holds and how many of the
  archived trade bars traded. These figures appear in the refusal, the
  marker and the result: a placeholder shows 0 traded bars, a real session
  shows nearly all.
- **R7-7.** The refusals for a torn marker or firings-log line told the
  operator to restore data/raw from a backup. That drops later records
  and firings that stand. Each message now names the line-level repair and
  forbids an older backup.
- **R7-8.** The interim demotion spacing compared positions from two
  event sequences. A logged demotion is now placed in the read's sequence
  by the event it fired on.
- **R7-6.** A declared exit is now judged on the price cache's usable bar
  (open, close and adjusted close), not the adjusted close alone.

Every existing panel and backtest input is byte-identical (18 digests),
and the full suite passes (259 tests).

**End-to-end checks** (`research/trading/e2e_prospective.py`, sha256
f6b7282bece80223…, unchanged; on src tree e448f965, this commit's).
Every scenario gives round 6's output. The only difference is in
vwundecl's and vgap's undeclared refusals, which now describe the archive
on the date:
- vwundecl's placeholder shows 134 names held, 0 traded bars;
- vgap's dropped session shows 134 names held, 134 traded bars.

live_today gives the same eight next-session actions.

**Next.** An eighth verification of this commit, including a rehearsal of
the lock in a scratch clone, then the lock.

## 2026-12-01, the lock (late), and a partial round 8

**Round 8 (on 0eb64a1) ran only in part.** The weekly usage limit stopped
14 of its 16 agents, so no skeptic verified any finding. Two lenses
completed:
- **The round-7 code lens.**
- **The docs-regression lens:**
  - the suite passes (259 tests);
  - 27 digests are byte-identical between 9d393f7 and 0eb64a1;
  - the e2e scenarios normal, vgap, exits and checkout match round 7;
  - trading-live's output is unchanged;
  - a lock rehearsal in a scratch clone: preflight passes, and the read
    refuses ("only 0 exist") and writes nothing.

The independent statistics lens and the dedicated lock-rehearsal lens did
not run. The unverified findings are recorded here as known issues. They
are not fixed in the locked tree, and any fix needs a logged amendment:
1. **(MAJOR, unverified)** Take an unscheduled closure on which a pull
   still serves a stray bar for a few names, while the archive holds no
   placeholder. The read then refuses under every declaration: undeclared,
   too few names; declared, "declared closures have bars". The documents
   say such a day reads as a session, which is true only when the archive
   fills the other names.
2. **(MINOR)** R7-4's archive description covers declared dates and dates
   that both caches serve only from the archive, but not a date that only
   one cache serves from the archive.
3. **(MINOR)** The read-time repair of a torn firings-log line can lose
   an interim firing.
4. **(MINOR, wording)**
   - The overlap boundary is "at least half" in TRADING.md and REVIEW
     R7-9, but the code refuses only above half.
   - The opening of PROSPECTIVE.md's firings-log paragraph.
   - The revision history stops at round 6.
   - The floor wording of the window and calendar refusal messages
     (queued since round 7).

**The lock.** `config/trading_prospective.json` pins src tree e448f965,
the tree of 0eb64a1, committed and pushed on 2026-11-29 at 11:59 UTC,
before the sample. It also pins:
- the 8 committed inputs;
- the 7 hash-locked raw inputs;
- the environment: Python 3.13; numpy 2.5.5, pandas 3.1.1, scipy 1.18.1
  and pyarrow 26.0.1.

**The deadline was missed.** The declaration was written on 2026-12-01
at 02:10 UTC, after the sample's first session (2026-11-30) had closed.
This session was down from Sunday afternoon until Tuesday, so the
declared deadline (Monday 21:00 UTC) passed.
- **Nothing the declaration pins was written or changed after the
  sample began:** not the code tree, not the committed inputs, not the
  raw inputs.
- **No sample-period data has been pulled:** both live caches end
  2026-11-27.
- PROSPECTIVE.md's "fixed before the sample exists" holds for the code
  and the inputs, not for the date of the declaration file. The read
  stays credible because its code predates the sample on a public remote.

**The read refuses now** with "only 0 exist" (checked in a clean clone of
this commit, with data/raw copied). trading-live did not run on
2026-11-30. No monitor firing is lost: no event signalled after
2026-11-27 can close before its 20 sessions, and the next run computes
from the data.

## 2026-12-01, IB (insider purchases into fear): not supported

**The run.** The 12 pre-registered trials ran on dev at 6273b07
(`outputs/trading/v2/ib/`). v2's registry is untouched.

| V | H | none | name fear | market fear |
|---|---|---|---|---|
| $50k | 20 | t −0.77 (59 events) | −1.07 (34) | −0.29 (22) |
| $50k | 60 | −1.08 (52) | −1.91 (30) | −0.79 (17) |
| $250k | 20 | −0.73 (37) | −0.20 (19) | −0.19 (15) |
| $250k | 60 | −1.28 (32) | −1.00 (16) | −1.84 (11) |

- Every t is negative, and every per-event mean excess return is negative
  (−0.6% to −13.1%).
- StepM rejects none:
  - over the union of 227 trials, the critical t is 3.15;
  - over IB alone, reported only, it is 2.14.
- The union's PBO is 0.17, with 15.9 effective trials.
- There is no candidate. By the plan, IB is not supported and 2026 is not
  read.

**The pre-run review ran only in part,** because of the usage limit.
- Its data-integrity lens re-extracted all 575 records byte for byte. It
  reproduced Amendment 1's counts and the per-trial event counts above.
- Its findings are unverified:
  - a few private block purchases pass the price test;
  - Amendment 1's premise about TSM is out of date: foreign private
    issuers' insiders have filed Form 4 since 2026-03-18. This touches
    only 2026 records, which were never read;
  - one misflagged PLTR purchase is excluded;
  - the vendor's file_date may differ from EDGAR's for some records;
  - deduplication can merge distinct purchases made in one filing.
- None plausibly changes the outcome. A claim needs a t above +3.1, and
  every trial's t is negative.

**Reading.** In this universe in 2024–25, officers' and directors'
purchases were followed by underperformance against β × the basket,
though not significantly. That includes purchases made into fear. It
matches v2's theme: stock-specific news is followed by underperformance,
whichever its sign.

## 2026-12-01, the model-improvement review, and three layers on top of v3

**The review.** A 56-agent workflow, resumed after a container restart,
looked through four lenses:
- tail probabilities;
- volatility forecasts;
- the live forecast ranges;
- the locked read and the live outputs.

A critic then looked for what the lenses missed, and a planner ranked the
work. Every finding had to survive three skeptics told to refute it: 27 of
31 did. Scripts and logs are in the session scratchpad (`improve/`). The
review changed nothing in the repository, and it fitted or selected nothing
on sessions after 2026-11-23.

**Built (all outside src/fearsignal; the lock's tree e448f965 and v3's spec
are untouched):**
- **Guards on the live path,** in `research/live/guard.py` (docs/LIVE.md,
  "Guards").
  - **Gap mask.** A stock-day whose previous valid bar is not the previous
    session is set to MISSING before the frozen filter runs. SNDK's
    2026-11-27 bar spanned five sessions.
  - **Range guards.** A minimum of 40 days stands behind any published
    range: the nearest days, scaled for the count and re-centred for the
    market.
  - **Scoring** on the forecast's own source, written once, with an
    unscoreable rule.
  - With no gap, the forecasts are identical to frozen v3's. Re-making the
    12-01 forecast changes only its basket-volatility line (56.94% →
    56.97%).
- **Three frozen layers** (docs/LAYERS.md). Each was fitted on data through
  2026-11-23 and declared with its own prospective test before its first
  session.
  - **F2, earnings on q_next.** On reaction sessions q' = 0.3352; elsewhere
    the logit shifts by −0.1409. Out of sample on v2's 2026: Brier skill
    +0.0072 → +0.0358, log-loss t 5.9, gain in 11 of 11 months.
    - Test: 252 targets from 2026-12-02, EWC(8) against t(8), one-sided at
      0.05.
    - It needs a point-in-time earnings calendar, which
      `research/live/earnings_pit.py` takes after each close. The first
      snapshot was taken 2026-12-01 09:43 UTC.
  - **H, half-days.** c = 0.3899: on an early close the drawdown scale is
    39% of a full session's. It removes v3's ~27-fold half-day
    over-forecast. It is display only, because just three half-days fall in
    the sample.
  - **V1, volatility.** At both horizons a power b < 1 shrinks σ̃'s
    over-dispersed levels, and at h = 5 it adds an earnings-window term.
    - Fit on 2024–25 and tested on 2026 (a disclosure check, run after the
      form was declared): QLIKE −0.077 (t −5.4) at h = 5 and −0.024
      (t −5.5) at h = 20.
    - Test: 252 origins, EWC(8), Holm over the two horizons.
- **P2-2's reported-only companions,** in `research/trading/p22_companions.py`
  (PROSPECTIVE.md, Amendment 1). They add an EWC(8) robustness line, a
  regime-layer line and a fair-level line, with write-up rules fixed before
  the first P2-2 window closes.
- **Amendment 2:** a reported-only sensitivity check that masks
  multi-session drawdowns in both reads (and docs/PREREGISTRATION_v3.md,
  A1).
- **Amendment 3:** the procedure for stray bars on an unscheduled closure.
  This is round 8's MAJOR finding, now reproduced by three skeptics. The
  procedure avoids writing RUNLOG.md before the read, which the first
  proposal did, and which would have made the read refuse as a second read.
- **Smaller items:**
  - the extra scores of bands, P(calm within 5) and the volatility range
    (`research/live/extra_scores.py`);
  - corrections to the published SNDK numbers (`outputs/live/CORRECTIONS.md`);
  - the alarm skips unscoreable sessions;
  - LIVE.md now says the count range is one-sided in practice, the
    volatility point ran 17% low in 2026, and one session's Brier score
    against climatology says little;
  - PREREGISTRATION_v3 A2 reads P-F5's verdict narrowly: a P-F5 claim does
    not put F5 into q_next.

**Confirmed but not built (each would be a separately declared variant):**
- **C2,** the blend of σ̃, HAR and EWMA. Its weights are unstable, it gained
  nothing walk-forward in 2025, and it reversed in 2026Q4. D4, the simpler
  form, is inside V1.
- **R1,** always re-centring the market analogs. It raises the flag rate to
  0.17–0.18. Only its sparse-day form is in the range guard.
- **P2,** the critic's earnings-blind filter for q_next. It is real but
  small and uneven (fold 2024H2 negative; 2026H2 t 0.8).
- **Not adopted:**
  - the logit-shift earnings form E2, whose slope of 1 is rejected at
    z = −8.2;
  - every recalibration of q tried (Platt, Platt + M_pct, isotonic), which
    all fail out of sample;
  - the rolling-window basket volatility fix Vb1, which worsened MSE and
    coverage.
- **Findings that did not survive the skeptics:**
  - "q ranks stocks no better than an EWMA of |x|";
  - "κ is stale";
  - "CR1 can collapse to G = 2";
  - "define 'flagged' on the scoreboard";
  - the critic's HAR-with-x variant.

**Freeze.** The layer specs and this log entry are committed before the
2026-12-01 close. F2's first target is 2026-12-02, made from that close.
V1's first origin is 2026-12-02.

## 2026-12-01 (afternoon), verification of the layers commit, and the fixes

**The verification.** A 19-agent adversarial workflow checked commit 32a889e
through four lenses (the guards, the tail layers F2 and H, the volatility
layer with P2-2's companions, the protocol text) and a critic. Every serious
finding had to survive skeptics told to refute it.
- 13 serious findings survived (1 MAJOR, 12 MEDIUM); none was refuted.
- 24 minor ones were listed.
- No published number that drives a flag, band, count or alarm was wrong.
  Most findings were latent defects in procedures that run during the
  samples; a few were mislabelled numbers.

**Fixed on the live side** (research/live and config; before the first
layers file):
- **G1, V1-2, P-1 (closures and stray bars).** An unscheduled closure would
  have broken the guarded path. Every later forecast would have been refused
  for good, every name masked on the next session, and V1's h = 20 read
  impaired by one closure (21 of 252 origins). A stray bar on a holiday
  inverted the gap-mask rule. Now:
  - `config/live_closures.json` (append-only) is read by every live command;
  - `research/live/livecal.py` gives live sessions everywhere: the
    forecast's target check, the mask, the layers' samples and windows, the
    earnings reaction sessions and the extra scores;
  - rows on non-session dates are dropped and listed;
  - a live session with no bar, or with usable bars for fewer than 90% of
    the names listed, makes the forecast, the score and the check refuse.
    It is never written as a permanent "unscoreable";
  - a forecast whose target became a declared closure gets a void first
    score.
- **G2, C3 (whose bars a score uses).** A Robinhood-source score silently
  used Yahoo's provisional bars for its target and recorded 'robinhood'.
  Now scores (guard, V1 and the extra scores) wait until Robinhood's saved
  bars are final through the target for every name, from each saved call's
  request and fetch time. A declared Yahoo fallback applies after two more
  sessions, and each score records which bars it used.
- **G3.** The superseded `score_guarded.py` could overwrite a first score;
  it now refuses. From 12-02 the alarm refuses a first score that guard.py
  did not write.
- **T1, G6 (timing).** Nothing tied the snapshot or the layers file to the
  target's open. Now the layers file refuses at or after the open, and the
  guarded forecast does too unless `--late-reason` is given (and then says
  so); a snapshot fetched at or after the open is never used, and every
  file records its times.
- **C2 (pinning).** Nothing pinned the code or the specs of the layers'
  declared tests. Now:
  - `config/layers_lock.json` pins the specs and declares code versions;
  - every layers, tail and vol file records the code's SHA-256, git HEAD and
    a dirty flag;
  - the read counts a file only if its specs and code version were declared
    before it was written, and refuses to run from undeclared code unless a
    recorded reason is given;
  - `fit_layers.py --write` refuses once any layers file exists.
- **T2, V1-4, T5 (robustness).** A calendar call of another shape (end_date,
  a filter) would have poisoned the manifest and stopped every later layers
  file, and an F2 failure took V1 with it. Now `collect()` saves only the
  declared call shape and reports what it skips, malformed manifest entries
  are skipped, and each layer is computed on its own.
- **T3, P-8, C4 (F2's monitors).** F2's harm stop, drift label and reported
  items had no code. Now:
  - each layers file records the drift rate (the 252 sessions ending at the
    origin, defined across the in-sample/live seam) and the harm-stop state;
  - a stop hides F2 but keeps scoring it;
  - the read reports the reaction-row hit rate;
  - `layers.py contradictions` measures the flags a later calendar
    contradicts;
  - half-days are no longer F2 targets.
- **T4 (tentative dates).** A tentative reaction on the origin now makes the
  target uncertain, and a stale tentative row of a verified quarter is
  dropped, as in explore.
- **G4, G5, P-10.**
  - An errored section, or an empty stock set, is unscoreable instead of a
    crash.
  - The market fallback stays inside M_pct's range.
  - The routine gains the closure, alarm and extra-score steps.
  - Extra scores are written once per outcome.

**Re-declared before first use.** The three specs were rewritten by the same
fit. Parameters, fit statistics and inputs are identical; only the fit
script's hash and the `prospective` blocks changed (what counts, the
samples, the harm stop, the drift monitor). No layers file existed, and F2's
first target and V1's first origin (both 12-02) are still ahead.

**Corrected text.**
- **V1-1.** The reason given for leaving out the h = 20 earnings term came
  from a different model. In V1's own form the term would have helped in
  2026 (−0.0205, EWC(8) t −2.15). It stays out because it was unstable
  inside dev.
- **V1-3, C5.** The quoted t's are now given under the declared EWC(8)
  statistic: V1 −3.65 / −3.96, F2 3.98.
- **T7, P-9, G7.** A mislabelled hit rate, the slope's window, "rank 2 of
  134", and the first-score provenance of 11-27 and 11-30
  (outputs/live/CORRECTIONS.md).
- **T6.** H's full-day zero rate is disclosed.
- **C1.** The overlap of V1's h = 20 yardstick arm with P2-2 is disclosed.

**Fixed on model 2's side** (research/trading and docs). A separate workflow
made the fixes, and a second adversarial review of those fixes found 1 MEDIUM
and 16 minor issues, all fixed the same day. Nothing in the locked tree
(src/fearsignal), its inputs or v3's frozen files changed, and no line was
computed on a sample session.
- **P22-1 (levels).** Amendment 1 said both forecasters were leveled by the
  same rule. In fact frozen v3's σ̃ sits at the PIT σ̃'s κ_20 = 0.9516: 10%
  above its own ratio of sums (0.9066) and 4% below its dev QLIKE optimum.
  That tilts the layer line towards σ̃, and about half of its dev value
  (−0.0254 against −0.0128) is that tilt. Now:
  - the levels are stated;
  - a fourth line is added: σ̃ against the regime-free null, each at its own
    dev QLIKE optimum (`k2_null` = 2.0338, fitted on dev only; the old levels
    were re-fitted byte-identical);
  - the regime layer is credited only when both layer lines are negative.
- **P22-2, P-6 (the check).** The amendment promised a check that the
  declared line reproduces P2-2 "to machine precision", and none existed.
  `companions()` now runs `prospective.p22` on the same inputs and refuses on
  any difference above 1e-12.
- **P-2 (how the lines are computed).** Both amendments said "the read's
  report adds" their lines, but the locked read cannot.
  `research/trading/read_sensitivity.py` now computes them after each read,
  on the read's byte-copied inputs, into separate files:
  - it refuses unless it reproduces the read's numbers within 1e-12;
  - the gap-mask rule is 509f702's, held verbatim in the script;
  - the script, the companions and their dev levels are pinned
    (`config/read_sensitivity_pins.json`), and a pin committed after a read
    needs a recorded reason;
  - reruns write new files.

  A rehearsal on a stand-in read over 2026-01-02..11-27 reproduced it to
  6.9e-18. The mask set one stock-day missing: SNDK on 11-27.
- **P22-3 and the 2026 figures.** The 2026 layer share quoted, 31%, was the
  PIT yardstick's. Frozen σ̃'s share is 18% on dev and 38% on v3's in-sample
  state. On the read's kind of state through 11-27 it is 33%, and there both
  layer lines are negative. The three different "P2-2 on 2026" figures
  (−0.0623, −0.0597 and the body's −0.060) are now told apart.
- **P-3, P-4 (Amendment 3's text).** Three corrections:
  - a closure whose placeholder bars reach the name floor is read as a
    session with no archive involved;
  - step 2 now covers a day the exchange's record shows closed but some rows
    traded;
  - the text now says where the declaration's text is written in each case.

  The procedure is otherwise unchanged.
- **P-7 (PREREGISTRATION_v3).** The addenda were made after four sample
  sessions had traded, not five, and A1's procedure is written out. A2's
  evidence is committed under `research/trading/v2/evidence/f5_qnext_2026/`:
  the F5 q_next scripts and their printed outputs, which reproduce the logged
  numbers exactly.
- **C1.** The P2-2 overlap is also disclosed in PROSPECTIVE.md.

## 2026-12-01 (evening), verification of the fixes (509f702), and a second round

**The verification.** A second adversarial workflow checked 509f702 through
four lenses (sessions, scoring, layers, docs), with skeptics told to refute
each serious finding and a completeness critic. It found 7 MEDIUM and 25
minor issues; the skeptics refuted none of the serious ones they checked,
and downgraded two to minor. Nothing published was wrong: every finding
was a procedure that could have failed during the samples or tonight.

**Fixed** (research/live, config, docs; before the layers lock and the
first layers file):
- **Robinhood's coverage (MEDIUM).** A saved call counted as final through
  the day before its fetch even when it held none of that day's bars. A
  call made after midnight UTC but before Robinhood published a session
  would have let a "Robinhood" forecast and its scores use Yahoo's
  provisional rows. Now:
  - a call counts only through the latest bar it holds;
  - the forecast and every score also check that Robinhood's own bars reach
    their close or target;
  - `rh_bars.py` saves a later call for the same window under a name that
    sorts last (before, it kept the earlier file), and lists the calls it
    skips.
- **The 5% band (MEDIUM).** A gap on 7–13 names passed the 90% panel rule
  but made the session unscoreable for good. A score now waits, writing
  nothing, while more than 5% of the forecast's names lack a one-session x,
  until the bars of the second session after the target are final. Only
  then is it written as unscoreable. `guard.py score --pending` catches up
  on every waiting target, and `layers.py score --pending` on the tail
  scores.
- **Wrong declarations (MEDIUM, downgraded to minor by its skeptic).** A
  declared closure was never checked against the bars. A panel in which a
  declared closure has traded bars (more than 10% of the names listed moved
  from their previous close) now refuses. A declaration made in error is
  withdrawn under `retractions`.
- **Placeholder sessions and v3's window.** A live session on which half or
  more of the names repeat their previous close now refuses (a closure the
  vendor filled with placeholders). So does any date that is no session, or
  any multi-session gap, inside v3's estimation window. Neither source has
  one today, so nothing changes now, but a re-fetch can no longer move the
  in-sample state silently.
- **Files that could never count (MEDIUM, twice).**
  - Nothing at write time checked the layers lock. An uncommitted edit
    anywhere in research/live or config would have voided every layers,
    tail and vol file of that night, unnoticed until the read.
  - `layers.py forecast`, `score` and `score-vol`, and `guard.py score` for
    a target with a layers file, now refuse unless the lock is committed,
    the specs are the declared ones and the running code is a committed
    version in effect.
  - The routine gains step 0: commit, lock, commit the lock.
- **The lock itself (MEDIUM, downgraded to minor by its skeptic).** A
  version's time was the wall clock `lock` wrote. Append-only was not
  enforced, an uncommitted lock counted, and "git could not tell" counted
  as clean. Now:
  - a version takes effect when the lock that holds it is committed, read
    from git;
  - a rewritten history or an uncommitted lock refuses;
  - unknown cleanliness never counts.
- **Code that was not pinned.** The guarded score that sets F2's outcome now
  records its code version, and a tail score counts only if its guarded
  score does too. `fit_layers.py`, which feeds F2's drift monitor and count
  range, joins the pinned code.
- **Timing.**
  - A late forecast is refused once its target has closed.
  - The write time, not the start, is checked against the open.
  - Scores of every source wait until the target's bars are final.
  - A late forecast's score and scoreboard row say so, and the alarm lists
    those sessions.
- **Void targets.** A target declared closed after its first score is void
  in the alarm, the extra-score view and the layers. `layers.py forecast`
  refuses a closure target, V1 scores an origin from the next target's
  file, and a vol file whose target became void does not count.
- **Robustness.**
  - A failure of F2's monitors no longer loses F2: q_F2 is written and
    hidden.
  - A bad manifest line is skipped.
  - Unused newer snapshots are listed in the layers file.
  - `contradictions` counts only targets its calendar covers.
  - The read is written once to `outputs/live/layers_read.json`, and a
    blank reason is no reason.
- **Extra scores.** The carry-over takes only the two rows first published
  at 32a889e, with the bars the correction names
  (outputs/live/CORRECTIONS.md).

**Re-declared before first use.** The specs were rewritten by the same fit
to state the tightened rule (`what_counts`). Parameters, fit statistics and
inputs are identical; only the fit script's hash and that text changed. No
layers file existed.

**Corrected text.**
- F2's conservative-statistic paragraph quoted four chosen windows as if
  they were the rolling range. Over all 517 rolling 252-session windows,
  the 7th and 8th cosine terms carry 16–92% of the variance estimate
  (median 65%), and t runs from 2.3 to 6.1 (recomputed here).
- LIVE.md's "4 of 7" clipped fallback days is 4 of the 29 low-end fallback
  days.
- The equivalence test of the reaction rule now runs through the
  calendar's last verified report. The tentative-date residuals are
  documented as conservative and left as declared.

**The review's completeness critic** added four minor findings, fixed in
the same round:
- **Spelling and provenance.** A target spelled "2026-12-2" made a second
  forecast and a second first score for one session, lost F2's reaction
  flags, and could hide a flag from the alarm. An old-format forecast
  passed every check. Now every target must be written YYYY-MM-DD, the alarm
  refuses a score file whose name is not a session's, and from 12-02 a
  score or layers file refuses a forecast that `guard.py forecast` did not
  write.
- **Bar revisions.** Robinhood's guide says the close on its most recent
  bar is not the official settled close, and both the forecast's origin bar
  and the score's target bar are always the newest bar of the night's save.
  No saved bar has been revised so far: 1,206 bars served by two or more
  files, none changed. Each forecast now records its origin bars, and its
  score lists any that a later save revised (docs/LIVE.md, guard 5).
- **A test of F2's statistic.** The per-session log-loss gain written by
  `layers.py score` is now checked against an independent computation, with
  a left-out name and an uncertain one.
- Model 2's six untouched items were fixed in d6f3a73 (above).

**The review of these fixes (b723854)** found, before anything was used:
- **Robinhood publishes name by name (MAJOR).** This session's own call at
  02:30 UTC on 12-01 returned real 11-30 bars for some names and gap-fill
  bars for most; every name was real by 10:05 UTC. Counting a whole call
  through its latest bar would have marked unpublished names as final: a
  Robinhood forecast missing up to 10% of its names, or a first score
  leaving up to 5% out for good. A saved call now serves each name only
  through its own latest real bar. An earlier session counts as complete
  once any name in the call has a later one, which covers a halted name.
  The forecast refuses until every name is served, and the routine calls
  again later. `rh_bars.py` writes a newer call that covers a later date
  even when its data are identical, skips an older one, and lists failed
  calls.
- **A wrong declaration's own score (MEDIUM).** The target of a closure
  declared in error got a void first score at once, before the traded-bars
  check could run. A void score is now written only once the next
  session's bars are final and show no trading on the date; otherwise the
  score refuses. A forecast made across a closure that is later retracted is
  unscoreable (it is no longer a one-session forecast). A void score already
  written under such a declaration stands, and the restored session counts
  as missing (documented).
- In v3's window up to 4 names of a session (3%) have an unchanged close,
  not 1; the placeholder (50%) and traded (10%) rules keep a wide margin.
- **The lock's time (MEDIUM, twice).** A version took effect at the commit
  time of the lock's first commit. A rebase, amend or cherry-pick resets
  that time (as the integration of 799bd22 did), so a rejected push
  resolved by `git pull --rebase` tonight would have voided F2's first
  session, unnoticed. A shallow clone made its boundary look like the
  lock's first commit. Now the author time counts (kept by all three), a
  shallow history refuses, the routine pushes the lock before any file is
  written, and a commit holding the lock is never rewritten. A read in
  which nothing counts is written as impaired instead of crashing.
- **Minor, also fixed.**
  - The layers file's write time is checked against the open, as the
    forecast's is.
  - "Uncommitted" now covers untracked files in research/live and edits in
    src/fearsignal.
  - The refusals say what to do: commit or revert; declare a new version
    only for a pinned file; wait when the lock commit is in the future.


**The review's completeness critic** (after fc3344a, which holds the fixes
above) added three minor findings. All three were fixed before the lock:
- **A late forecast's row.** A score with no numbers (void, or unscoreable
  with no numbers) carried `late` in its file, but its scoreboard row did
  not say so. Every row now marks a late forecast. It also names the bars
  when they are not the source's.
- **The read's wait.** The read refused only until each sample's last bars
  were final. A score or vol score can wait two more sessions for
  Robinhood's bars, and the read is written once. A read made as soon as it
  could run would have counted V1's last h = 20 origin as missing. The
  read now waits until the third session after each sample's last day has
  closed and settled.
- **Part 2's order.** The routine was planned in two parts: scores at
  21:45 UTC, then Robinhood's bars and the forecast at 00:20 UTC. Under
  that plan each Robinhood-source score and its tail would be written a
  night late, so every layers file's harm stop and drift monitor would leave
  out the origin's own session. Part 2 now runs the scores after
  Robinhood's save and before the forecast, the order docs/LAYERS.md's
  routine already gives.

**What else the review found.** It refuted nothing and left nothing
serious unverified. Its reviewers' 47 checks and the critic's 11 passed.
One of the critic's was a rehearsal at b723854 of ten nights of the routine
on synthetic bars after 11-30, run under a lock committed in a clone. Every
score, tail, vol score and layers file was written once and counted.

**A last check before the lock.** Two reviewers checked fc3344a and
d9d813c, with a skeptic for each serious finding. One reviewer read the
diff against every earlier finding. The other rehearsed tonight and the
next two nights at d9d813c on synthetic bars, with a lock committed in a
clone:
- all 134 names published by 00:20 UTC;
- most names still gap-filled, with later calls at 03:00 and 10:15 UTC;
- a name halted all day;
- a layers file that would finish after the open;
- the 12-02 score and tail written in part 2, before the 12-03 forecast.

The reviewers confirmed that RH-1, LOCK-1/2, D1, S2-2/3, CR-1/2 and the
minors are closed, apart from the cases below. All of these were fixed
before the lock:
- **A wrong declaration on a partly published date (MEDIUM, skeptic
  confirmed).** S2-1 was only partly closed. Suppose a session is declared
  closed in error, and the next night's Robinhood save holds that date
  for 1 to 13 names (the rest still unpublished). The traded-bars test
  divided by all 134 names, so it passed: the check, the next forecast
  (written across the date) and the void first score all went through,
  and after the retraction both sessions would have been lost. Now any
  name that moved on a Robinhood panel's own bars on a declared date counts
  as trading, and the void score uses the bars that count (Robinhood's,
  final for every forecast name, or the Yahoo fallback).
- **Halted names.** A name without a real Robinhood bar on the session
  before the close is no longer waited for. It is listed in the forecast
  and the check, and it gets no forecast. Before, a multi-day halt or a
  delisting would have blocked every Robinhood forecast. A name halted on
  the close itself still blocks that night, as documented (use
  `--source yahoo` near the open).
- **Minor.**
  - A score on the Yahoo fallback no longer lists a Robinhood forecast's
    origin bars as revised: two vendors' bars differ with no revision.
  - The thin-session refusal says "call again later" for a Robinhood
    session still being published.
  - The lock's refusals in a shallow clone name only the real problem.
  - `rh_bars.py` no longer saves an old call as a "later call" for windows
    saved before fetch times were recorded. Tonight it would have written
    four such files.
  - The extra scores skip a forecast across a retracted closure.

**The check of d0d8267** (a diff review plus a rehearsal: all routine
cases, a real closure with and without placeholders, and wrong
declarations with 1, 10 and 13 names published) confirmed nothing serious.
The rehearsal's forecast and layers file for 12-02 are identical to
d9d813c's on the same inputs. The reviewers raised five minor points. All
were handled before the lock:
- **One stray bar.** Under the any-name rule, a single moved Robinhood bar
  on a genuinely closed date would have blocked the Robinhood path for
  good. The any-name rule now applies only while the date is Robinhood's
  latest own date, the only time it can be partly published. Once a later
  session is published, the date is complete and the 10% rule judges it.
  That is the same assumption `rh_served_through` makes. A wrong
  declaration is still caught on the night it matters.
- **No bars at all.** A wrong declaration is caught only once some source
  holds the date's bars. If part 1's refresh is skipped on the declared
  day and Robinhood has published none of it, the next forecast is written
  across the date (a pre-existing gap). LAYERS.md step 1 now says to run
  the refresh anyway and to check both sources before forecasting across a
  declared closure.
- A layers forecast without its guarded forecast now refuses with a
  message instead of a traceback.
- Two docstrings and LIVE.md said a name that is not waited for could
  still get a forecast. It cannot: its x on the close is masked.

**The check of 27168c5** reran the routine and closure cases. Tonight's
routine output is unchanged apart from code provenance. A wrong
declaration is refused in every case. One stray Robinhood bar on a real
closure blocks the Robinhood path only for the night its date is
Robinhood's latest, after which the void is written. One residual point
was kept and documented (LIVE.md): a traded date that Robinhood still
holds for 10% of the names or fewer after it has published a later session
passes the 10% rule on Robinhood's bars. That requires out-of-order
publication, which `rh_served_through` already rules out, and the check on
Yahoo's bars refuses it.

**The lock.** Version 1 of `config/layers_lock.json` declares the code of
the layers' tests as committed at 27168c5. It was declared at 21:59:24 UTC
and committed at 21:59:30 UTC (661f2fa), so it takes effect at 21:59:30.
The commit was pushed to both branches before any layers file. The first
layers file, for 12-02, is written by part 2 after 00:20 UTC.

## 2026-12-02, the first layers file

Robinhood published 12-01 for 28 of 134 names by 00:20 UTC. The calls at
03:00, 06:00 and 08:30 UTC returned byte-identical data. One call with the
window written as RFC3339 timestamps rules out caching. All 134 names were
published by 10:15 UTC. Each earlier attempt refused cleanly: a thin
session, with the advice to call again later. The 10:15 call was saved as
a later-call file, and the check passed with no name short, masked or
dropped.

The 12-02 forecast was written from Robinhood's bars at 10:17:25 UTC, and
`layers_2026-12-02.json` at 10:18:07 UTC, with the declared code (version 1)
and a clean tree.
- F2 used the 21:46 UTC snapshot and flagged the six 12-01 after-close
  reporters: CRDO, CRNC, GTLB, MDB, MRVL and NTAP.
- No newer snapshot went unused.
- The harm stop counts 0 sessions so far.
- The drift rate is 0.289, inside the validated range.

From now on the routine's Robinhood step runs at about 10:15 UTC.

## 2026-12-05, checkpoint: all work paused at the user's request

The user paused all work at 18:04 UTC (13:04 New York, a Saturday).

At the pause, production was at 0d1f6d9 (the batch U merge) on main and
claude/fear-index-ai-stocks-ist8aa. Its tree was clean and matched origin.

Since 12-02, the work has been logged elsewhere:
- CW: `research/trading/long/LOG.md`.
- The daily runs: their own commits and messages.
- The eval audit and batch U:
  - `docs/LIVE.md`, `docs/LAYERS.md` and `docs/DAILY_MESSAGE.md`;
  - CW's log;
  - `research/evals/audit_2026-12-05/` (46d5490).

**State.**
- No locked file has changed since its lock:
  - `config/frozen_v3.json`;
  - layers lock v1;
  - model 2's tree e448f96;
  - CW's lock.
- Checks run on 12-05 after the batch U merge:
  - the layers code version is clean and equal to lock v1;
  - lock problems are [];
  - CW's dry run exited 0;
  - the alarm's SHA-256 equals the one in `docs/LIVE.md`.
- The three daily runs stay scheduled into this session, on weekdays:
  - pre-open at 06:12 New York;
  - backstop at 08:38;
  - close at 16:47.

  The next is Mon 2026-12-07 06:12 New York (11:12 UTC), the first under
  batch U's prompts. CW's countable start is Mon 2026-12-07 14:30 UTC.

**Paused in flight: batch A3** (model 1's addendum A3, due 2026-12-23).
- Run wf_49ee74fb-4ea stopped during TC, the stage that writes the
  addendum text and the notes.
- Done:
  - the builds of TA1, TA2, TB and TD;
  - their verification lenses (two each; one for TD);
  - one fixer per track.
- Not done:
  - TC's build (partly written);
  - TC's verification;
  - the final recheck;
  - the commits.
- Nothing from A3 is in production.
- The work in progress is saved in `research/checkpoints/2026-12-05/`.
  Its README says how to restore it.

**Pending.**
- A3, by 2026-12-23. If it lands after 2026-12-07 09:30 New York, update
  its list of traded sessions. Before then the list is 8 sessions,
  11-24..12-04.
- Batch M2, by 2026-12-29/30:
  - model 2's Amendment 4 to PROSPECTIVE.md;
  - `p21_companions.py`, with its pins and tests;
  - `monitor_oc_2026.py`;
  - the F22 docs, before 12-29;
  - `research/reports/nd_firing_basket.py`, before 2026-12-30 09:30 New
    York;
  - the F13 decision.
- Batch S. Each script comes before the data it touches exists:

  | Script | Deadline |
  |---|---|
  | `research/diagnostics/f2_pe_check.py` | before F2 session 63, about 2027-03-05 |
  | `cw_monitor_oc.py` | about 2027-03-11 |
  | F2's no-effect-rate script | before session 126, about 2027-06-04 |
  | `cw_companions.py` (with pins) and `cw_oc_study.py` | before 2027-11-23 |
  | `f2_influence.py` | before F2's read |
  | `v1_companion.py` | before V1's read |
  | `cw_diagnostics.py` | none; it runs once, on dev |

  S also covers the alarm cap and the removal of the EXTRA_SCORES pooled
  line. Optional: a direction counter and an analog-episode helper.

**Waiting for the user.**
- F13. After an ND suspension or a second demotion, may a P2-1 claim move
  ND to Tier 2?
  - (a) Yes, after a mechanical review. The audit recommends this.
  - (b) No; that needs a new test.

  With no answer by 2026-12-30, the default is (b).
- Whether ND's typed exits will be acted on. If not, a known limit is
  logged.
- Whether the daily message keeps its short caveats inline or carries only
  the pointer to them.
- Whether the daily runs pause too. They were left on because a missed
  session cannot be backfilled:
  - each counts against the layers' 12-session allowance;
  - each leaves a gap in the v3 and model 2 records;
  - CW catches up late sessions and flags them.

**Not in git.**
- `data/raw`, by design. Each daily run stops and says so if it is
  missing.
- The A3 scratch clone and the workflow's journal.
  `research/checkpoints/2026-12-05/` replaces them.

**Next.** On resume:
1. Check that production is clean and matches origin.
2. Read the daily runs' latest messages.
3. Restore and finish A3, then merge it outside the run windows.
4. Then M2, then S.

## 2026-12-07, resumed (22:00 UTC): A3 resumed, M2 started

The user asked to resume work at about 22:00 UTC (17:00 New York), after
the 12-07 close run (6f456de).

- Production was clean and matched origin at 6f456de. Both daily runs of
  12-07 ran normally (bb4c20e, 6f456de).
- **A3.** Run wf_49ee74fb-4ea resumed from its journal. Its 15 finished
  agents replayed from the journal; TC, its two lenses, its fixer and the
  final recheck run now. TC's brief now lists 9 traded sessions
  (2026-11-24..12-07, for a commit before 2026-12-08 09:30 New York). It
  also says who saw what: the audit and A3's agents were blind to live
  outcomes; the operator saw the daily messages, one session at a time.
- **M2.** Run wf_53994c2a-3a9 started in a scratch clone: branch
  evalfix-m2 at 6f456de, with byte copies of model 2's seven hash-locked
  inputs, each ending by 2026-11-27. Its tracks:
  - `research/trading/p21_companions.py` with its pins (F11 A, F12, ND1's
    episode influence);
  - `research/trading/monitor_oc_2026.py` (F13's OC sensitivity and review
    mode, F12's label rates);
  - `research/reports/nd_firing_basket.py` (F11 C);
  - the docs known limits (F22, F21, F11 B, F12);
  - then Amendment 4.

  Amendment 4 and its scripts are committed only after the user chooses
  F13's route. With no answer by 2026-12-30, the default is (b).
- Neither run is in production yet. If this session is lost:
  - restore A3 from `research/checkpoints/2026-12-05/`;
  - restart M2 from the audit's plan, steps 7 and 9.

**Next.**
1. Merge A3 before 2026-12-08 06:00 New York (outside the run windows).
2. Commit M2's docs and basket helper once verified.
3. Ask the user for F13.

## 2026-12-07, decision: F13 route (b) (about 23:40 UTC)

The user answered "No" to audit F13's question: after an ND suspension or
a second demotion, may a P2-1 claim move ND to Tier 2? That is option
(b): there is no route back to Tier 2, and Tier 2 would need a further
declared test. It is also the declared default. Amendment 4 states it.

M2's first run (wf_53994c2a-3a9) was stopped before it wrote any file, so
that its amendment track writes the user's choice rather than the default.
M2 restarts from this commit.

## 2026-12-08, A3 merged (02:02 UTC; 21:02 New York on 12-07)

The container restarted at about 01:00 UTC. Both runs stopped and were
resumed from their journals at 01:22 UTC. Checkpoint 6b17995 saved their
work in git.

**A3 is in production.** Its final recheck passed at 01:54 UTC. I
committed the batch as four commits and merged them with --no-ff:
- c3e23c9: P-H2's episode rules and operating characteristics at
  N = 400 (rules_h2, oc_h2_episodes, oc_family, timing_g1);
- d66224d: read_companions.py and its in-sample reference;
- 30520e6: what F2's promotion switches (docs/LAYERS.md and
  f2_switch_size.py; audit gap 5);
- e09d78d: addendum A3 in docs/PREREGISTRATION_v3.md, with notes in
  RESULTS, README and PROTOCOL;
- 13dfa88: the merge.

This meets A3's "When" bullet: A3 was committed before the 2026-12-08
open, after the nine sample sessions it lists (2026-11-24..12-07). The
merge changes 22 files, none of them locked. src/fearsignal's tree is
still e448f96, and no frozen spec, layer spec, pinned file or CW lock
file changed. The prospective read was not run.

The recheck found that:
- the 152 new tests and the existing report, action-sheet and alarm
  suites (47 tests) pass;
- the outputs reproduce byte for byte in a fresh clone;
- read_companions.py's SHA-256 matches A3.14;
- the nine sessions match the trading calendar (2026-11-26 was closed).

After the recheck I added two sentences. Both only add text:
- A3's Sources bullet now says that line numbers A3 cites in other files
  refer to those files as committed with A3. M2's work in progress
  inserts lines above four of those citations (in README.md,
  research/trading/PROSPECTIVE.md twice, and
  research/trading/v2/H_VOL.md). The sentence fixes which version they
  mean, so M2 need not edit A3.
- docs/LAYERS.md's 2026-12-05 section now says it was written on
  2026-12-05, saved in checkpoint 8bf6aa2 that day, and committed with
  A3 on 2026-12-07 (New York time). The rest of the section is identical
  to that checkpoint.

The four new test files passed again after the edits (152 passed).

**A process slip, disclosed.** During its scope check, the recheck agent
ran one `git diff --stat 0d1f6d9 HEAD` in production. It printed file
paths, with git's per-file changed-line counts, under outputs/live/,
outputs/trading/live/ and outputs/trading/long/CW/paper/.
- No file's contents were opened, and the agent changed nothing in
  production.
- The batch's files were final before the recheck began; the recheck
  made no edits.
- My two later sentences concern dates and line numbers only.
- After the slip the agent used only git commands limited to specific
  paths.

**Checkpoints.** This commit removes `research/checkpoints/2026-12-05/`
and the a3_* files in `research/checkpoints/2026-12-08/`. They stay in
git history (8bf6aa2, 6b17995). M2's files stay until M2 is merged.

**Next.**
1. M2 (run wf_ef98d775-9fe) continues in its scratch clone. When it
   finishes, review its recheck. Then commit its three groups outside
   the run windows:
   - the docs known limits;
   - nd_firing_basket and the DAILY_MESSAGE notes;
   - Amendment 4 with its scripts, stating F13 = (b).
2. Then batch S.
3. The daily runs continue: pre-open 2026-12-08 at 06:12 New York.

## 2026-12-08, work stopped at the user's request (04:13 UTC)

At 23:13 New York on 2026-12-07 the user wrote "Stop all work."
- Both running workflows were stopped: M2 (run wf_ef98d775-9fe) and
  the build of batch S's CW items (run wf_b1c22a94-d9e). The 05:30 UTC
  check-in was disabled.
- M2: the builds, both verification lenses of every track, and the
  fixes of MA and MC are done. The fixes of MB and MD were stopped
  mid-run. ME (Amendment 4), its verification, the recheck and the
  commits were not started. Nothing of M2 is in production.
- S: both plans are final. The CW build had written no file, and the
  model-1 build had not started.
- The unfinished work, and how to restore it, is in
  `research/checkpoints/2026-12-08/README.md`.
- The three daily runs (06:12, 08:38 and 16:47 New York) were left
  scheduled; the user was asked whether to stop them too.

## 2026-12-08, model 2 retired at the owner's request

The owner reviewed the evidence and retired model 2. No family has shown an
edge: SR failed dev, RF failed its 2026 read, ND's 2026 read was
uninformative, and v2's 215 further trials, H_VOL and IB found nothing. ND's
advice, in the owner's words, is common sense that needs ownership to act
on.
- No message carries a model-2 line from 2026-12-09
  (`docs/DAILY_MESSAGE.md`, "Retirement of model 2 and CW (2026-12-08)").
  `action_sheet.py` no longer runs in any routine.
- The close still runs `fearsignal trading-live`, only for the model-1 row
  that the close message's first line and caveat R-shock read. Its model-2
  entries are written but not read.
- The prospective read (PROSPECTIVE.md: 400 sessions, 2026-11-30 ..
  2028-07-03) will not run unless the owner revives model 2, which would
  need a new pre-registered test. No prospective event was ever read; none
  could close before 2026-12-30.
- Batch M2 (Amendment 4 and the F22 docs) is cancelled. Its work in
  progress stays in checkpoint 06b0754 (`research/checkpoints/2026-12-08/`)
  and is not merged.
- No locked file changed: `src/fearsignal`, `config` and the declarations
  are as locked.
- The one lead the owner kept is in options: a kill test of H_VOL's
  straddle sorting on new names, with a forward paper test only if it
  passes (`research/options/`, from 2026-12-09).
