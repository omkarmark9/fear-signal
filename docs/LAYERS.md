# Live layers on top of frozen v3

Declared 2026-12-01, after the model-improvement review of that day and
before the first session any layer is judged on.

Frozen v3 does not change: its spec, its outputs, its pre-registered
statistics and the locked code tree (src/fearsignal) stay as they are. Three
layers sit beside it. Each was fitted once on data through 2026-11-23,
written to its own spec and committed. Each is judged only on sessions after
that commit.

**Revised the same day, before first use (2026-12-01, after the verification
review).** The specs were rewritten by the same fit with identical
parameters (only the fit script's hash and the declared `prospective`
blocks changed). The revision defines what counts in the tests, takes
declared closures and half-days out of F2's sample, defines F2's harm stop
and drift monitor precisely, and corrects several numbers below. Nothing in
it uses an outcome after 2026-11-23, and no layers file existed before it.
`config/layers_lock.json`, made and committed before the first layers file,
pins the specs and the code from then on. A second review that evening
tightened what counts (below): the lock takes effect when it is committed,
and every writer refuses code that is not committed and declared.

Until a layer passes its test, the numbers that count stay v3's raw
`q_next` and the committed sizing yardstick: they are the ones scored,
flagged, pre-registered and used for sizing. The layers are shown beside
them and scored separately.

| layer | spec | what it changes | why |
|---|---|---|---|
| F2 | `config/layer_earnings_f2.json` | v3's `q_next` on earnings reaction sessions | q_next has no input for scheduled earnings, and those sessions carry 13–17% of all ≥ 3σ drops |
| H | `config/layer_halfday_h.json` | v3's `q_next` on NYSE early-close sessions | v3 over-forecasts half-days about 27-fold |
| V1 | `config/layer_vol_v1.json` | the sizing yardstick σ̃ at h = 5 and 20 | σ̃'s levels are over-dispersed, and no forecaster here priced earnings |

Code: `research/live/fit_layers.py` (the fit), `research/live/layers.py`
(live values, scoring and the read), `research/live/earnings_pit.py` (the
point-in-time calendar), `research/live/livecal.py` (live sessions, declared
closures, open times, Robinhood coverage). Tests: `tests/test_live_layers.py`.

## What counts (declared for F2 and V1)

A session or origin counts in a read only if all of these hold. Otherwise
it is missing, and more than 5% missing marks the read as impaired.

- **Timing.** Its layers file was written before the target session opened
  (09:30 New York), from an earnings snapshot fetched before that open.
  `layers.py forecast` refuses at or after the open (wall clock, checked at
  the start and again when the file is written; the file records both
  times), and a snapshot fetched at or after it is never chosen.
- **Specs.** The specs recorded in its layers file are the ones pinned in
  `config/layers_lock.json`. The specs never change inside the samples;
  `fit_layers.py --write` refuses once any layers file exists.
- **Code.** Every layers, tail and vol file, and every guarded score
  (`guard.py score`), records the SHA-256 of the code that defines the
  tests (`layers.py`, `earnings_pit.py`, `guard.py`, `livecal.py`,
  `fit_layers.py`, which feeds F2's drift monitor and count range), git
  HEAD and whether research/live or config had uncommitted changes. A file
  counts only if that code was committed and was a version that had taken
  effect before the file was written. A tail score counts only if its
  guarded score does too.
  - A version is declared with
    `python research/live/layers.py lock --reason TEXT`, from committed
    code, and takes effect when `config/layers_lock.json` is committed
    right after: its effective time is the later of its declared time and
    the author time of the first commit of the lock that holds it, read
    from git. The author time survives a rebase, an amend or a
    cherry-pick, but a commit that holds the lock is still never rebased,
    amended, squashed or cherry-picked: it is committed on the branch
    itself and pushed before the next layers file is written.
  - The lock is append-only: the read and every writer refuse a lock that
    is uncommitted, has uncommitted changes, or whose committed history
    rewrote an earlier entry, and they refuse a shallow git history, in
    which the lock's first commit cannot be read (`git fetch
    --unshallow`). A file whose code was uncommitted, or where git could
    not tell, never counts. "Uncommitted" covers research/live, config and
    src/fearsignal, untracked files included.
  - `layers.py forecast`, `score` and `score-vol`, and `guard.py score` for
    a target that has a layers file, refuse (writing nothing) unless the
    lock is committed, the specs are the declared ones and the running code
    is a committed version in effect (`livecal.write_problems`). So a file
    that could never count is not written; the fix (commit, lock, commit
    the lock) can be made before the target opens.
  - The read lists every file that does not count, with the reason. It
    refuses to run from undeclared code or specs unless a reason is given,
    and it is written once, with that reason, to
    `outputs/live/layers_read.json` (a second read needs a rerun reason).
- **Sessions.** Sessions are live sessions: NYSE's schedule minus the
  closures declared in `config/live_closures.json` (docs/LIVE.md, guard 2).
  A declared closure is never a target or an origin; each sample runs on
  past it, and every window runs over live sessions. `layers.py forecast`
  refuses a declared closure as its target. A layers file whose target was
  declared closed after it was written is void: V1 scores its origin from
  the next target's file, and its F2 session is void.
- **Bars.** Scores use final bars in the forecast's own source, with
  Robinhood's declared Yahoo fallback (docs/LIVE.md, guard 5), and record
  which bars they used.

## F2: earnings layer on q_next

**Rule.**
- **On a stock's earnings reaction session:** q' = p_E = 0.3352.
- **On every other stock-day:** q' = sigmoid(logit q + d_N), with
  d_N = −0.1409.
- **Reaction session:** the report date for an 'am' report, and the next
  session for a 'pm' report made on a session. This is the repo's own rule
  (`trading/explore.py`, `earnings_sessions`). The test suite checks that
  the live implementation reproduces it on every verified report in the
  stored calendar, for every target from 2023-10 through the calendar's
  last session.
- **Fit.** p_E is the hit rate on reaction sessions. d_N keeps the other
  stock-days calibrated.
  - Data: v3's in-sample outputs, targets 2023-11-01..2026-11-23.
  - Reaction sessions: 542 hits in 1,617 reaction stock-days, out of
    99,200 stock-days.
- **Why this flat form.** Within reaction sessions the hit rate does not
  depend on q: the slope on logit q is 0.018 (s.e. 0.11) on v2's dev
  reaction sessions (1,106 stock-days), and 0.051 (s.e. 0.094) over F2's
  fit window.
  - A logit shift (the review's first form, E2) lost its edge in 2026H2.
  - Inside dev the flat form was also preferred (fit through 2024, test
    2025). But the 2026 results had been seen during the review (they
    showed E2's edge fading), so the choice was not blind to 2026.
- **Evidence (review of 2026-12-01).** Fit through 2025-12, applied to
  v2's 2026 outputs, which are out of sample for the fit:
  - Brier skill against climatology rises from +0.0072 to +0.0358;
  - the daily log-loss gain has t 3.98 under the declared EWC(8) statistic
    (one-sided p 0.002); the 5.9 quoted before was a Newey-West (5 lags)
    t, and the daily Brier gain's Newey-West t is 4.6;
  - the gain is positive in 11 of 11 months.
  - The 2026 numbers were seen before the form was chosen, so they are not
    a blind test. The prospective test is.
- **The declared statistic is conservative.** F2's daily gain is
  concentrated in earnings seasons. With 252 sessions, EWC(8)'s 7th and 8th
  cosine terms have periods of 72 and 63 sessions, the quarterly cycle.
  Over all 517 rolling 252-session windows of the fit data they carry
  16–92% of its variance estimate (median 65%), and the windows' EWC(8) t
  runs from 2.3 to 6.1. The s.e. is therefore often wide, and the test
  valid but conservative. (The first text gave 60–85% and t 2.6–5.1: those
  are four windows, ending 2024-12, 2025-06, 2025-12 and 2026-11, not the
  rolling range.)
- **Half-days.** No reaction session fell on a half-day in F2's fit, so F2
  is not computed on early-close targets (H applies there) and they are not
  F2 sample sessions.

**Calendar, point in time.**
- The stored calendar was fetched on 2026-11-28, after the fact, so the
  live layer never takes its flags from it.
- **Snapshots.** After each close, and before that close's forecast is
  written, the agent calls the Robinhood connector's
  `get_earnings_calendar` with:
  - the 134 names;
  - start_date = the session just closed;
  - days = 14.
- **Storage.** `earnings_pit.py collect` saves each call verbatim, taken
  from the session transcript, to `data/raw/earnings_pit/`. MANIFEST.jsonl
  records each file's SHA-256, and a snapshot is never overwritten.
- **Which snapshot a forecast uses.** The newest one fetched on the
  origin session's date (New York time) or later, before the layers file is
  written and before the target session opens, whose window runs from the
  origin through the fifth live session after it.
  - Its name, time and SHA-256 go into the forecast's layers file, which
    is committed before the target session opens.
  - Without such a snapshot the layer is not computed. It never defaults
    to "no earnings", because d_N would then lower q on a real reaction day.
  - Any newer snapshot that could not be used (fetched after the file was
    written or at or after the open, or a window that does not cover the
    five sessions) is printed and listed in the layers file
    (`earnings_snapshots_not_used`), so a fresher call that was skipped is
    visible.
- **The call.** Exactly the keys symbols (all 134 names), start_date and
  days (an integer). `earnings_pit.py collect` skips, with a message, any
  universe-wide call of another shape (end_date, a filter, a missing key)
  and any call that failed, and warns when a saved call's window cannot
  cover its start date's next five sessions. A malformed manifest line or
  entry is skipped and reported, never fatal.
- **Verified and tentative dates.** Only a verified date flags a reaction
  session. A name with an unverified date whose reaction session is within
  one session of the target stays on raw q; that includes a tentative
  reaction on the origin itself. As in trading/explore.py, an unverified
  row is dropped when the same symbol, fiscal year and quarter has a
  verified row. A row with no report date is skipped and listed.
  `eps.actual` is not used: the declared rule keys on the verified flag.
  - **Known residuals (conservative, left as declared).** The stale-row
    drop works within one snapshot: when a quarter's verified row is dated
    before the snapshot's start, its stale tentative row survives and the
    name stays on raw q (and gets no V1 h = 5 term) near that date; the
    stored calendar has two such rows. A row without a report date leaves
    its name treated as having no event (the d_N shift), not as
    uncertain.
- **Missing timing.** A missing am/pm label takes the name's usual timing
  in the stored calendar. Both cases are logged in the layers file.

**Prospective test (declared).**
- **Sample.** The first 252 live full sessions from 2026-12-02 (about four
  earnings seasons); half-days and declared closures are not targets.
- **Statistic.** For each session, the mean over the guarded score's stocks
  of log-loss(q_v3) − log-loss(q_F2). Those are the stocks with a forecast
  and a one-session x.
- **Test.** One-sided, using an EWC long-run standard error with ν = 8
  (Lazarus, Lewis, Stock & Watson 2018) against Student t(8), at α 0.05.
- **Missing sessions.** A session with no tail score, with F2 not computed
  (no snapshot), with an unscoreable guarded score, or whose files do not
  count (What counts) is missing. More than 5% missing marks the read as
  impaired.
- **Promotion.** If the test passes, the mean daily Brier gain is above 0,
  and the read is not impaired, then q_F2 becomes the headline q as a new
  version.
- **Harm stop.** Evaluated in every layers file once at least 126 sample
  sessions with a target on or before its origin count (as the read counts
  them; a session counts once its tail exists, which in the routine's order
  is before the next forecast). If the statistic's EWC(8) t is below −2, F2 is not displayed for
  the rest of the sample (`displayed: false`). q_F2 is still computed,
  written and scored, so the read is not impaired by the stop.
- **Drift monitor.** The reaction hit rate is drifting down: 0.357 in
  2023-11..2025-12 (0.335 over the whole fit window, which is p_E itself),
  0.288 in 2026 and 0.251 in 2026H2. Each layers file records the hit rate
  over the 252 sessions ending at its origin. Sessions through 2026-11-23
  use the fit's own reaction rows (stored calendar, explore's rule); sample
  sessions use their tail scores; 2026-11-24..12-01 and sessions that do not
  count add no rows. While the rate is below 0.20, F2 is labelled "outside
  validated range". It is never refitted inside the sample. On 2026-11-23
  the trailing rate was 0.291.
- **Reported, not gated.**
  - the daily Brier gain;
  - the hit rate on reaction rows against p_E, with a session-clustered
    s.e. (the read);
  - the share of the F2 flags committed in the layers files that a calendar
    fetched after the sample contradicts
    (`python research/live/layers.py contradictions FILE`). Only targets
    whose reports that calendar covers count (from a week before the origin
    through the target: the snapshot's own window, or `--from`/`--to` for
    a file that records none); the others are listed, and void targets are
    skipped.
- **If the monitors fail.** The harm stop and the drift label are display
  states. If computing them fails, q_F2 is still computed, written and
  scored, F2 is hidden (`displayed` false) and the error is recorded.

## H: half-day layer on q_next

**Rule.**
- **On an NYSE early-close target:**
  q_half = Σ_k pred_k (1 − z0) 2Φ(−3 / (c s_k)), with c = 0.3899.
  - pred = α_t A comes from the frozen filter.
  - s_k and z0 are v3's.
  - At c = 1 this is v3's own q_next (tested).
- **Fit of c.** c is the maximum-likelihood scale of the drawdowns
  observed on v3's 7 in-sample half-days, 2023-11-24..2025-12-24 (645
  drawdowns). Per-day estimates run from 0.30 to 0.48.
- **Count line.** The similar days' realized counts are thinned by
  r = Σq_half / Σq_v3, as a mixture of binomials.
  - The q_half mean is never fed to the count range: on full days the
    count's variance is about 24 times a Poisson-binomial's.
  - On 2026-11-27 this would have given r = 0.04 and a 90% range of 0–2.
    That forecast's origin (11-25, M_pct 2.38) lay outside H's validated
    domain.
- **Zero rate.** q_half keeps v3's full-day zero rate (0.200). On the 7
  fitting half-days 28% of stock-days had no drawdown (19.9% on full days),
  so q_half sits about 12% above the same model with a half-day zero share.
  Not refitted (H's spec says so).
- **Validated domain.** q_half is labelled "outside validated domain" when
  M_pct at the forecast's close is 1.5 or more; every fitting day had 1.30
  or less.

**Prospective.**
- No confirmatory test is possible: only 2026-12-24, 2027-11-26 and
  2028-07-03 fall in the sample.
- Each half-day is tallied:
  - the per-stock Brier score of q_half, of q_v3 and of climatology;
  - the realized count against Σq_half.

## V1: volatility layer on the sizing yardstick

**Rule.**
- **Yardstick.** F_h = (κ_h σ̃_h)², the yardstick with frozen v3's A and s
  and the committed dev κ_h (`outputs/trading/sizing_calibration.json`).
- **Layer.**
  - log F'_5 = −0.8418 + 0.8689 log F_5 + 1.2500 E5;
  - log F'_20 = −0.7025 + 0.8045 log F_20.
- **E5.** E5 = 1 when a verified reaction session falls in t+1..t+5,
  according to the point-in-time snapshot.
- **No h = 5 layer** for a name with an unverified date in that span, or
  for any name when there is no snapshot.
- **What the parameters do.**
  - The power b < 1 shrinks σ̃'s over-dispersed levels. This is the
    review's two-parameter D4, which held up across splits better than the
    3-weight blend C2.
  - g prices scheduled earnings.
  - **No earnings term at h = 20 (reason corrected 2026-12-01).** It is
    left out because it was unstable inside dev: fitted on 2024 and tested
    on 2025 it lost (+0.019 in QLIKE, t +0.58; all of it in March–April
    2025 origins, where its lower base level under-forecast the stress),
    fitted on 2025 and tested on 2024 it gained (−0.039); g was 0.74 fitted
    on 2024 and 0.28 on 2025. In V1's own form the 2026 disclosure check
    would have favoured it (−0.0205, t −2.69 SB(20), −2.15 EWC(8)); about
    half of that comes from forecasting non-earnings windows 17% lower. The
    "2026 t −0.17" given before came from a different model, the review's
    multiplier-only form on the point-in-time yardstick, with windows to
    11-27. The term could only be added as a separately declared variant.
- **Fit.** QLIKE, on origins 2024-01-02..2026-11-23 whose windows end by
  2026-11-23:
  - h = 5: 93,540 stock-days. In-sample QLIKE 0.549 → 0.456.
  - h = 20: 91,530 stock-days. In-sample QLIKE 0.275 → 0.260.
- **Disclosure check,** run after the form was declared and not used to
  choose it: fit on 2024–25, test on 2026-01..11-23.

  | horizon | QLIKE | daily difference (t: SB20 / EWC(8), the declared statistic) | by quarter |
  |---|---|---|---|
  | h = 5 | 0.460 → 0.383 | −0.077 (−5.4 / −3.65) | all four negative |
  | h = 20 | 0.232 → 0.208 | −0.024 (−5.5 / −3.96) | 2026Q4 is +0.006, the reversal the review flagged |

**Prospective test (declared).**
- **Sample.** The first 252 live sessions from 2026-12-02 as origins;
  declared closures are not origins, and each window is the next h live
  sessions. An origin with no vol score, or whose files do not count (What
  counts), is missing.
- **Statistic.** For each origin and h, the mean over stocks of
  QLIKE(layer) − QLIKE(yardstick), on the realized variance of t+1..t+h
  from gap-masked returns.
- **Test.** One-sided, EWC(ν = 8) against t(8), with Holm over h = 5 and
  h = 20 at family-wise α 0.05. More than 5% missing origins marks the
  read as impaired.
- **Promotion.** A horizon that passes may size trades only in a later,
  separately declared version of model 2. Until then V1 is display only.
- **Overlap with model 2's P2-2 (disclosed).** At h = 20 a vol score's
  `qlike_yardstick` is the σ̃ arm of model 2's P2-2 statistic on the live
  data, and each layers file carries the per-stock F_20. No live output
  computes P2-2's EWMA arm or its differential. Under PROSPECTIVE.md any
  rule change is judged only on sessions after its commit, so nothing seen
  in these files can change P2-2.

## Known limits found by the eval audit (2026-12-05)

Added 2026-12-05, after the audit of that day checked whether each
evaluation fits its problem. This section changes no spec, sample,
threshold, pinned code or read. The specs, `config/layers_lock.json`, the
code it pins and the declared tests above stay as they are. The section
says what the reads can and cannot show, and how their results will be
written up. A number marked "audit estimate (2026-12-05)" is the audit's
own figure; no committed code computes it. Every other number is quoted
from the line cited (a line number without a file is this file's).

**V1: what a pass can and cannot show (audit F16).**
- **A pass is pooled.** V1's test averages its per-origin statistic over
  all 252 origins (lines 311-321). A pass does not show that V1 forecasts
  well in fear episodes or in windows without a report.
- **Few fear episodes.** Fear origins are origins with M_pct ≥ 1.5 at
  their own close. The fear-state test below merges them into one
  episode when they are at most max(10, h) sessions apart. Audit estimate
  (2026-12-05), recomputed with that rule over the 599 rolling
  252-session windows of `outputs/v3/market_fear_v3_insample.csv`
  (2023-07-07..2026-11-23): a window held a median of 23 fear origins.
  - h = 5 (merged within 10 sessions): 0-5 episodes, median 4, and 1-4
    in about 93% of windows.
  - h = 20 (merged within 20 sessions): 0-4 episodes, median 2, and 4 in
    only about 2% of windows.
- **Report windows at h = 5.** 8.2% of the fit's h = 5 stock-days had a
  report in the window (`config/layer_vol_v1.json:37`,
  `earnings_window_share` 0.0816). The audit estimated that these
  windows carry most of the in-sample gain (0.549 → 0.456, line 301).
  F16 asks for that share to be recomputed before it is written. No
  committed file stores it and no committed code computes it yet, so no
  figure is given here.
- **Direction.** With no report in the window, V1 forecasts less variance
  than the yardstick for every name above about 29% (h = 5) or 59%
  (h = 20) annualized volatility. Audit estimate (2026-12-05): these are
  the points where the formulas at lines 277-278 leave F unchanged,
  annualized as `layers.py` does (√(F × 252 / h)). A smaller variance
  forecast means a larger position. As a sizing input, V1 would enlarge
  positions in high-volatility names and in fear.
- **Size.** On persistent, skewed daily differences the pooled test can
  reject more often than its nominal 5%. Audit estimate (2026-12-05):
  8-17% in simulations and proxies.
- **Overlap.** One vol score is one overlapping window: consecutive
  h = 20 scores share 19 of their 20 sessions.

**Default for any later model-2 version that sizes with V1.**
- It sizes with max(F'_h, F_h), so V1 can only shrink positions. This
  binds nothing in V1's own test.
- The default lifts at a horizon only if that horizon's read is not
  impaired and one of these holds (the audit's conflict C5):
  1. **The fear-state test passes at that horizon.** Fear origins are the
     sample origins that count (What counts) with M_pct ≥ 1.5 at their own
     close. Fear origins at most max(10, h) live sessions apart form one
     episode, so no two episodes share a window session. The test takes
     the mean of V1's per-origin statistic over the fear origins, with a
     CR1 s.e. clustered by episode, one-sided at 0.05 against Student
     t(G − 1), where G is the number of episodes. It needs at least 10
     fear origins and G ≥ 4; with fewer it is "not estimable". It passes
     only if the mean also stays below 0 (in V1's favour) when each
     episode in turn is left out.
  2. **The later version passes its own prospective test,** on sessions
     after its own freeze.
- In the in-sample windows above, the fear-state test would have been
  estimable (at least 10 fear origins and G ≥ 4) in about 53% of the
  windows at h = 5 and about 2% at h = 20 (audit estimate, 2026-12-05).
  So at h = 20 the default will in practice lift only through path 2.
- The fear-state test is computed once, at V1's read, by a reported-only
  companion, `research/layers_diag/v1_companion.py`. It sits outside
  research/live, writes outside outputs/live, and is committed before it
  reads any sample origin.

**Write-up rules for a V1 pass (fixed now).** The declared result, the
display and the promotion text above do not change.
- A pass that fails the fear-state test, or where it is not estimable, is
  written "passed the pooled test; not shown in fear states". So is any
  pass while the companion does not exist.
- The companion also computes, on data through 2026-11-23 only, a
  critical value for the declared EWC(8) t under dev-like dependence: a
  centred stationary bootstrap of the in-sample per-origin differential,
  mean block 126, T = 252, at the level Holm applied to that horizon, with
  the seed and the draw count fixed in the script. The bar is that value
  or the declared critical value, whichever is larger. A pass whose t is
  not beyond that bar is written "not robust to dev-like dependence".

**F2: what a pass and p_E can and cannot show (audit F10).**
- **A pass or a promotion shows only that q_F2 beats earnings-blind v3.**
  Both compare q_F2 with q_v3, which has no input for earnings. Neither
  says that p_E's level is right: with a true reaction hit rate well below
  p_E = 0.3352 (line 101), F2 can still pass. Audit estimate (2026-12-05):
  F2 still gains on average down to a true rate of about 0.12-0.16 for
  log loss and 0.18-0.19 for Brier. Promotion has no calibration
  condition, and none is added.
- **p_E is the fit window's average,** targets 2023-11-01..2026-11-23
  (line 112). The rate drifted down inside that window: 0.357 in
  2023-11..2025-12, 0.288 in 2026 and 0.251 in 2026H2 (lines 214-216).
  The trailing 252-session rate was 0.291 on 2026-11-23 (line 222).
- **The drift label is weak by design.** It pools the sample's reaction
  rows with pre-sample rows over 252 sessions, and it is one-sided at
  0.20 (lines 217-221). A live rate of 0.25, for example, never switches
  it on.
- **The harm stop cannot act before session 126** (lines 208-211): about
  2027-06-04, audit estimate (2026-12-05).
- **A failed read means "not shown at this power",** not that F2 is
  wrong.
- **No live tally before the read (the audit's conflict C1).** Live
  reaction-row counts, hits and hit rates are not reported before F2's
  read. Daily messages show p_E with its pre-sample drift (0.288 in 2026,
  0.251 in 2026H2) and only the drift label's on/off state, not the
  trailing rate. They report F2's states (displayed or harm-stopped),
  never the harm-stop t. The reason: most of F2's gain is the
  reaction-day constant p_E (about 97%, audit estimate (2026-12-05)), so
  the live hit rate alone fixes the sign of the harm-stop statistic and
  of the read.
- **F2's operating characteristics are quoted only from committed
  pre-sample scripts (audit F10).** No committed script computes the two
  no-effect rates below yet, so until one does they are provisional
  audit estimates (2026-12-05), context only. If F2 has no effect, the
  running EWC(8) t crosses 1.86 (Student t(8)'s one-sided 5% point, the
  read's bar) at some look between sessions 126 and 251 with probability
  about 0.15, and the harm stop fires at some look with probability
  about 0.11-0.13. A committed pre-sample script is to replace both
  before session 126 (about 2027-06-04, audit estimate (2026-12-05)), the
  first session at which either can fire. A running t beyond the bar is
  not a pass: only the read tests.

**F2: episode influence (audit F1, item 3), declared now, reported
only.** The episode rule is fixed here, before any outcome is used.
- **Episodes.** F2's episodes are earnings seasons: the calendar quarter
  of the target session. Names report about once a quarter, so a quarter
  is about one reporting cycle. Audit estimate (2026-12-05), from the
  exchange calendar (`src/fearsignal/trading/calendar.py`) with no
  closure declared: F2's sample (lines 194-195) spans five quarters,
  2026Q4 to 2027Q4, with 20, 60, 63, 64 and 45 sessions; the first and
  last are partial.
- **What it reports.** For each season k: the read's statistic (the mean
  daily log-loss gain) and its EWC(8) t over the counted sessions outside
  k, kept in time order (descriptive); and k's sum of daily log-loss
  gains, with its share of the sample's total and its number of counted
  sessions. For each of these, the line gives the smallest and the
  largest value over the seasons, with the season behind each.
- **The file.** `research/layers_diag/f2_influence.py`, reported only,
  outside research/live and the layers lock, writing outside
  outputs/live. It is committed before it reads any sample session. It
  runs only after F2's read: it refuses until
  `outputs/live/layers_read.json` exists, and unless it reproduces the
  read's F2 mean and t within 1e-12, counting sessions as the read does.
- It changes no read, promotion, harm stop, display or spec.

**Timing: what F2 and V1 can inform (audit F14).**
- **Both layers are anchored at the previous close.** F2's event is v3's:
  a low ≥ 3 own-σ below the origin's close. V1's E5 counts reaction
  sessions in t+1..t+5, close to close (line 279). A layers file is
  written before the target opens, so an order at the target's open can
  no longer avoid a reaction gap that comes at that open.
- **A pass is not evidence that exiting or hedging before reports
  helps.** In v2's dev trials, an E10 long held through the report (sold
  at the reaction session's open) averaged +0.65% per event, and the same
  entry sold the session before averaged +0.03%
  (`outputs/trading/v2/trials.jsonl:190-191`, each 876 events in 12
  episodes; the trials are defined at
  `src/fearsignal/trading/explore.py:689-690`).
- **V1's E5 window does not match open-to-open holding.** A position
  entered at t+1's open and held h sessions bears the gaps at the opens
  of t+2..t+h+1. So a model-2 version that sizes with V1 must declare a
  matching window, chosen on pre-sample data, and be judged on sessions
  after its freeze.

**The missing-session allowance (audit F24).**
- Each sample (F2's targets; V1's origins at h = 5 and at h = 20) has 252
  sessions, and more than 5% missing impairs its read (line 43;
  `max_missing_share` 0.05 at `config/layer_earnings_f2.json:45` and
  `config/layer_vol_v1.json:70`). So 12 losses leave a read
  unimpaired, and the 13th impairs it (12/252 = 4.8%; 13/252 = 5.2%).
- `research/reports/layers_budget.py` counts the losses already decided
  in each sample against those 12, with their reasons, and lists the
  scores still pending or overdue. It reads whether files exist, count,
  are void or can be scored, and their times and code versions. It never
  reads a score value. The routine reports its line (Daily routine,
  below).
- The line is operational, not a docs/LIVE.md trigger. A loss beyond the
  allowance changes no spec, sample or threshold. It only means that F2
  cannot be promoted at its read, or that the V1 horizon reads impaired.

**The never-aggregate rule (audit F2+F7, item E).** This section states
the rule in full. Its master copy is in docs/LIVE.md ("Relation to the
pre-registered test"), which also says what the exemption covers and
what the rule does not reach. The rule reads:

> until each declared read, no routine, review or audit may sum, average,
> chart, count wins of, or compute ratios or running statistics from the
> per-session Brier columns or realized counts against sum(q), tail
> log-loss/Brier gains, vol QLIKE differences, extra scores, or CW's marks
> and exits; exempt is what declared code computes (the alarm; F2's harm
> stop, drift label and read; V1's read; H's tallies; model 2's monitors
> and read; CW's session-242 look and read).

For the layers, this rules out any running mean, running t or win count
of tail or vol scores before the reads.

**Open item: what F2's promotion switches (audit completeness gap 5).**
Lines 205-207 say only that q_F2 "becomes the headline q as a new
version". They do not say which outputs switch, from which session, how
the count range and the alarm handle the switch, or which test the new
version faces. The later this is decided, the more of F2's live record
is in view when it is designed. So a dated declaration here, designed on
pre-sample days only, will state:
- which outputs take q_F2 (the at-risk list, the count's model mean and
  its analog range, the count flag, the 9-in-20 alarm, the extra scores),
  and from which session;
- the count range's analog basis (v3's days rescaled, or q_F2 replayed on
  pre-sample days);
- how the alarm restarts;
- which prospective test, on which sample, the promoted version faces;
- how large the switch is on pre-sample days: Σq_F2 − Σq_v3 on the
  heaviest report days, and how often the count's analog window changes.

It is due before 2026-12-23, the date the audit set for v3's addendum
A3, and at the latest before the harm stop is first evaluated, once 126
sample sessions count (about 2027-06-04, audit estimate (2026-12-05)).
This item adds no condition to the promotion rule at lines 205-207: the
read and its `promote` flag (`research/live/layers.py:749`) stay as
declared.

## Daily routine (after each close)

Everything is committed before it is used; nothing below may run from
uncommitted code (What counts), and the writers refuse it.

From 2026-12-02 the routine runs as three scheduled tasks on New York
time, every weekday that is an NYSE session:
- **16:47, the close evaluation:** step 2's calendar call first, right
  after the check that the day is a session, before the run can stop for
  missing data or uncommitted code (revised 2026-12-05, audit F24); then
  steps 1-4 and 6 on Yahoo's bars, the evaluation against the declared
  rules only, and the decided-loss line (step 4).
- **06:12, the pre-open run:** Robinhood's bars, step 4 again (with the
  decided-loss line), and step 5 with `--source robinhood`. While
  Robinhood is still publishing, it retries once about 75 minutes later.
- **08:38, the backstop:** if no forecast is written yet, it calls
  Robinhood once more, else falls back to `--source yahoo`, before the
  09:30 open.
- **The layers file (revised 2026-12-05, audit F24).** The pre-open run,
  its retry and the backstop run step 5's layers part whenever the next
  session's layers file is missing before 09:30, even when its forecast
  exists. If no eligible snapshot exists, they take one first (step 5).

0. **Code.** Before the first layers file, and after any change to
   `layers.py`, `earnings_pit.py`, `guard.py`, `livecal.py` or
   `fit_layers.py`: commit the code, run
   `python research/live/layers.py lock --reason TEXT`, commit
   `config/layers_lock.json` right after on the branch itself, and push it
   before any layers, tail or vol file is written. A version takes effect
   only when the lock is committed. Never rebase, amend, squash or
   cherry-pick a commit that holds the lock, and run the routine from a
   clone with the full history.
1. **Closures.** If the exchange announced an unscheduled full-day closure,
   append it to `config/live_closures.json` and commit it before anything
   else runs. A declaration made in error is withdrawn under `retractions`.
   On the night after a declared closure, still run `fearsignal refresh`
   (after the closed date's scheduled close plus 30 minutes), and run
   `guard.py check --source yahoo` as well as `--source robinhood` before
   the forecast across it: a wrong declaration is caught only once some
   source holds the date's bars.
2. **Earnings snapshot.** The agent calls `get_earnings_calendar` with
   exactly the 134 names, start_date = the session just closed and
   days = 14, then runs:
   `python research/live/earnings_pit.py collect <session transcript>`
   - **When (revised 2026-12-05, audit F24).** In the close evaluation the
     call is made first, right after the check that the day is a session,
     before the run can stop for missing data or uncommitted code. The
     call writes nothing in the repo, so step 1's order still holds for
     everything that does. `collect` runs here, as before. If the run
     stops before `collect`, a later `collect` of the same transcript
     keeps the call's own fetch time, which it reads from the transcript
     (`earnings_pit.py`, `_calls`), so the snapshot can still serve the
     next forecast.
3. **Bars.**
   - `fearsignal refresh` (Yahoo, both live caches), after the session's
     close plus 30 minutes;
   - after 00:00 UTC the agent fetches Robinhood's daily bars with
     `get_equity_historicals`: one call for `universe.tickers()[:75]` and
     one for `universe.tickers()[75:]`, the symbols in the universe's order,
     each with start_time 2026-11-13, end_time the day after the session,
     interval day, adjustment_type all and bounds regular. Then:
     `python research/live/rh_bars.py <session transcript>`, which lists
     any call it skipped and why;
   - `python research/live/guard.py check --source robinhood` exits
     non-zero on a broken panel and shows how far Robinhood's bars are
     final (`robinhoods_own_bars_end`, and `names_short_of_latest_session`).
     Robinhood publishes a session name by name for hours after the close,
     so until every name has a real bar, call again later and save it.
     Every name was real by 10:05 UTC on 12-01. On 12-02, 28 of 134 were
     published by 00:20 UTC and the rest between 08:31 and 10:15 UTC, so
     the Robinhood step runs at about 10:15 UTC. `rh_bars.py` saves the new
     call under a name that sorts last. While fewer than 90% of the names
     are published, the check reports a thin session: that too means call
     again later, not a closure. A name with no real bar on the session
     before (halted or delisted) is not waited for
     (`names_not_waited_for`). If every name cannot be served before the
     open, forecast with `--source yahoo`.
4. **Score:**
   - `python research/live/guard.py score --pending` (every target not
     scored yet, the session just closed included; each one waits, writing
     nothing, until its bars are final in its own source);
   - `python research/live/layers.py score --pending` (the tail scores of
     every target that has a layers file and a guarded score);
   - `python research/live/layers.py score-vol`;
   - `python research/live/extra_scores.py` and
     `python research/live/alarm.py`. From 2026-12-05 the routine reads
     the alarm only after `sha256sum research/live/alarm.py` matches the
     value in docs/LIVE.md ("5. The alarm after it fires"); on a mismatch
     it reports the mismatch and does not read the alarm;
   - in the close evaluation, the pre-open run and the backstop,
     `python research/reports/layers_budget.py`: its JSON holds the
     decided-loss line (`line`) and each sample's `counted` and `happened`
     (added 2026-12-05, audit F24; `--text` prints the line alone). It is
     operational, not a docs/LIVE.md trigger (Known limits, above).
5. **Forecast the next session, before it opens:**
   - `python research/live/guard.py forecast --target <next session>`
     (`--source robinhood` when Robinhood's bars are final through the
     close, else `--source yahoo`);
   - then, once that forecast is written,
     `python research/live/layers.py forecast --target <next session>`.
   - **Snapshot fallback (revised 2026-12-05, audit F24).** The pre-open
     run, its retry and the 08:38 backstop do this whenever
     `outputs/live/layers_<next session>.json` is missing before 09:30:
     1. run `python research/live/earnings_pit.py collect <session
        transcript>`;
     2. check with the writer's own rule,
        `earnings_pit.snapshot_for(origin, now, target)`, where origin is
        the session just closed. If it returns None or raises, make the
        declared call with start_date = the origin (not the target),
        days = 14 and the 134 names, collect it and check again. If the
        call fails, retry it once. If the check still returns None, make
        the call once more, collect and check again; only then write the
        layers file without a snapshot, and list that in the message's
        process items (docs/DAILY_MESSAGE.md);
     3. run `guard.py forecast` if the forecast is missing, then
        `layers.py forecast`.

     `layers.py forecast` runs whenever the layers file is missing, not
     only when the forecast is. It writes the file even without a
     snapshot, because H and V1's h = 20 need none. F2 and V1's h = 5
     term are then not computed, and F2's target session and V1's h = 5
     origin are lost (What counts). A morning call with start_date = the
     origin is eligible: it is fetched on or after the origin's New York
     date and before the target opens, and its window covers the origin's
     next five sessions (Which snapshot a forecast uses, above).
6. **Model 2:** `fearsignal trading-live`, then
   `python research/live/action_sheet.py`.
7. **Commit** the outputs before the next open.

When the routine runs in two parts (Yahoo's refresh and the Yahoo-source
scores after the close; Robinhood's bars and the forecast after 00:00 UTC),
step 4 runs again in the second part: after step 3's Robinhood save, before
step 5. A Robinhood-source score waits for Robinhood's bars, so without that
its score and tail are written a night later, and each layers file's harm
stop and drift monitor leave out the origin's own session.

`python research/live/layers.py read` is the declared read. It refuses
until every file of each sample can exist: until the third session after
F2's last target, and after the last day of each V1 window, has closed and
settled. A score or vol score waits for Robinhood's bars for up to two
sessions, after which Yahoo's count, so by then the routine has had a full
session to write the last files. Run step 4 first. The read writes its
result once to `outputs/live/layers_read.json`.

## Declared 2026-12-05: what F2's promotion switches (audit completeness gap 5)

This section answers the open item at lines 530-552. It was designed on
pre-sample days only: no F2 sample session, layers file, tail score or
live outcome was used. It adds no condition to the promotion rule (lines
205-207). It changes no spec, sample, threshold or pinned code. The read
and its `promote` flag (`research/live/layers.py:749`) stay as declared.
It was written on 2026-12-05, saved in git that day in checkpoint
8bf6aa2, and committed with v3's addendum A3 on 2026-12-07 (New York
time).

Figures are keys of `outputs/layers_diag/f2_switch_size.json`, written
by `research/layers_diag/f2_switch_size.py`. Every other number is
quoted from the line cited (a line number without a file is this
file's).
- **The replay.** The script replays q_F2 as `layers._insample_f2` forms
  it on pre-sample days, with the stored calendar. It covers the 768
  targets of F2's fit window, 2023-11-01..2026-11-23
  (`replay.sessions`). It stops unless the replay reproduces the spec's
  fit block (`replay.reproduces_spec_fit`).
- **The days measured.** The figures cover the 761 full-day targets
  (`replay.evaluated_sessions`). The new version keeps v3's raw q on a
  half-day (below), so nothing switches on the 7 half-days among the 768
  (`replay.half_day_targets`). They stay in the replay and in both
  analog pools.
- **In sample.** The comparisons are in sample, with each target's ±20
  sessions left out of the analog pool (the `leave_out_20` keys). Heavy
  report days are the 43 with 9 or more reaction names, the top decile
  of report days (`groups`).

**What is declared.**
- **The new version.** It computes q_F2 by F2's pinned spec, not
  refitted. It is new code, frozen with its own SHA-256 and committed
  before its first session (docs/LIVE.md:298-300). v3's code, forecasts,
  scores, flags, alarm and read do not change and keep running beside it.
  docs/LIVE.md and docs/DAILY_MESSAGE.md change with the version, not
  before.
- **From which session.** Its first session is the first live full
  session whose forecast it writes after its freeze. Until then v3's raw
  q stays the headline, as now (lines 24-27). No earlier session is
  re-scored, re-flagged or re-labelled.
- **Outputs that take q_F2, from that session.**
  - The at-risk list: the 5 highest q_F2, in place of the 5 highest q
    (docs/DAILY_MESSAGE.md:267). Every reaction name has q_F2 = p_E
    (line 101), so ties are ordered by q_v3, then by name. The list marks
    reaction names and says how many share p_E.
  - The count's model mean: Σq_F2 over the forecast's names.
  - The count's 90% range, on the analog basis below, and the count
    flag: the realized count outside that range (`forecast.score`).
  - The 9-in-20 alarm: a new one (below).
  - Not the extra scores: they use no q
    (`research/live/extra_scores.py:60-87`). M_pct's forecast, range and
    flag and the volatility forecast do not change either.
- **Targets without q_F2.** On a half-day (lines 141-143) or without a
  usable snapshot (lines 163-164), every output keeps v3's raw q and
  range, labelled so, and its alarm skips the session. Half-days are not
  in its sample. A session without a snapshot is missing from its test
  (lines 201-204).
- **Analog basis: q_F2 replayed on pre-sample days.** It is the second
  of the two candidates at lines 540-541. The range applies guard.py's
  similar-day rule (`research/live/guard.py:345-358`) to
  `layers.f2_history()`: per target 2023-11-01..2026-11-23, Σq_F2 and the
  realized count. It is the `count_range_F2` every layers file already
  carries (`research/live/layers.py:355`, `:366`). The pool is fixed: live
  sessions never join it. Why, from the measurement:
  - Keying v3's own pool on Σq_F2 is rejected. On heavy report days, 43%
    of its similar days had a fear origin (M_pct ≥ 1.5 at the close
    before, as lines 346-347), against 8% of v3's own. Its median q95 is
    37.0, against v3's 17.55
    (`analog_window.leave_out_20.{naive,v3}.heavy_report_days`).
  - The replay has the lowest mean CRPS of the four forms in every group
    of days (`count_range.leave_out_20.*.*.mean_crps`). CRPS is a proper
    score of the similar days' whole distribution. Over all days: 3.229,
    against 3.255 for v3's days rescaled by Σq_F2/Σq_v3 and 3.304 for
    v3's own range. Rescaled means scaled linearly and capped, as
    `research/live/guard.py:356` scales; H's binomial thinning
    (`research/live/layers.py:151`) cannot raise counts. On heavy report
    days: 5.643 against 5.712. The edge over rescaled is small: paired
    EWC(8) t −1.31 over all days, −1.84 with the whole pool
    (`count_range.*.paired_crps.replay_minus_rescaled`).
  - Both candidates narrow the gap in v3's flags between report days and
    other days. v3's range flags 7.0% of report days and 3.6% of other
    days; the replay 6.3% and 6.0%; rescaled 6.3% and 4.8%
    (`count_range.leave_out_20.*.*.rate`).
  - Only the replay's range can flag too few drops. Its q05 is above 0 on
    21% of heavy report days
    (`count_range.leave_out_20.replay.heavy_report_days.share_days_q05_above_0`).
    Rescaled counts keep v3's q05 of 0. An over-stated p_E, which a pass
    does not rule out (lines 416-422), would show as too few drops on
    those days. v3's range can never flag that (docs/LIVE.md:38-42).
  - The cost: on heavy report days, 29% of the replay's similar days had
    a fear origin, and its median q95 is 29.35 (rescaled: 27.62)
    (`analog_window.leave_out_20.{replay,rescaled}.heavy_report_days`).
  - The pool's reaction flags come from the stored calendar, fetched
    after the fact (`research/live/layers.py:367-368`). Its rule also
    keeps an unverified date whose fiscal quarter has no verified row:
    one replay stock-day is flagged only by such a row
    (`replay.reaction_stock_days_from_unverified_rows_only`). Live keys
    come from point-in-time snapshots, where a tentative date keeps raw q
    (lines 176-179).
- **The alarm restarts.** The new version gets its own 9-in-20 alarm,
  counted from its own freeze (docs/LIVE.md:541). Its first window starts
  at its first scored session. A session is flagged if the realized count
  is outside its range or M_pct is outside the unchanged market range
  (docs/LIVE.md:254-256). v3's flags never enter it, and a fired v3 alarm
  does not carry over. The rule (docs/LIVE.md:260-262) and its stated
  operating characteristics (docs/LIVE.md:279-281) are not retuned. It
  runs for at most 400 of its scored sessions, the span those
  characteristics cover (docs/LIVE.md:532-536). In the replay its count
  flag fires on 47 of 761 days, and v3's on 42
  (`count_range.leave_out_20.{replay,v3}.all_days.flagged`). These are
  in-sample replays, not null rates. v3's own alarm runs on to its 400
  scored sessions.
- **Its test.** F2's declared test (lines 193-204), unchanged: per
  session, the mean log-loss(q_v3) − log-loss(q_F2) over the guarded
  score's stocks; EWC(8) against t(8), one-sided at α 0.05; the same
  missing rule. Its sample is the first 252 live full sessions from its
  first session. Half-days and declared closures are not targets, and no
  F2 sample session counts again. It is read once, after its sample, by
  code committed and declared before its first session.
- **Its monitors.** F2's harm stop and drift label (lines 208-222) apply
  to the new version.
  - **Harm stop.** It counts the new version's own sample sessions only,
    and is evaluated once 126 of them count (lines 208-211). If it fires,
    v3's raw q is the headline again from the next forecast until a new
    version is declared, and the new alarm stops.
  - **Drift label.** It keeps the window of lines 214-221: the 252 live
    sessions ending at the origin. From the new version's first session
    on, a session adds the reaction rows and hits of the new version's
    tail score of it. An earlier session adds those of F2's tail score of
    it. Only tail scores that count (What counts) add rows. The label is a
    display state, so F2's sample sessions may serve in it; they count
    again in no test.
  - **A monitor that fails.** If computing the harm stop or the drift
    label fails (lines 234-236), the error is recorded. That forecast's
    outputs keep v3's raw q and range, labelled so, and the new alarm
    skips the session. The session still counts in the test.
  - In every case q_F2 is still computed, written and scored, so its read
    is not impaired. Apart from targets without q_F2, only the harm stop,
    a monitor that fails (for that forecast only) or a new declared
    version changes the headline.
  - As for F2 (lines 435-443), no live reaction-row tally of its sample
    is reported before its read. Messages show its states and the
    label's on/off state, never the trailing rate or the harm-stop t.
  - A failed read is written "not shown at this power" (line 433).
- **The switch on pre-sample days** (`switch`, `at_risk_top5`).
  - Days without a report (332): every q's logit moves by d_N (line 103).
    Σq_F2 is 0.871-0.884 of Σq_v3, lower by 0.25 to 1.79 (median 0.48).
  - Report days (429): D = Σq_F2 − Σq_v3 has median +0.21 and 95th
    percentile +2.66.
  - Heavy report days (43): D runs from +1.04 to +4.81 (median +2.66).
    Σq_F2 is 1.56 times Σq_v3 at the median, and 2.72 at most.
  - The heaviest (`switch.heaviest_10_report_days`): 2024-11-07, 17
    reaction names, Σq 4.09 to 8.90, realized 2; 2026-08-06, 17, 4.67 to
    9.31, realized 6; 2025-07-31, 16, 2.77 to 7.55, realized 10, above
    v3's q95 of 8.0 (the replay's q95 is 29.35).
  - Keyed on Σq_F2, guard.py's similar days change on 98.3% of days in
    v3's pool (median Jaccard overlap 0.62), and on every day in the
    replay's pool (0.54) (`analog_window.leave_out_20`).
  - The at-risk list changes on 98.1% of report days and never on other
    days. On report days it holds 2.9 reaction names on average; on heavy
    report days, only reaction names.
