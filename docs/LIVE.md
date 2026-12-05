# Live forecasts and the scoreboard

From 2026-12-02 the live forecasts are written by the guarded path,
`python research/live/guard.py forecast --target <session>`, using only
data through the latest close. The file is written once and committed
before the target session opens; the command refuses once the target has
opened (a late forecast needs `--late-reason` and says so), and the file
records `made_at_utc`. The guards are described below. Where no guard is
triggered, the forecast's numbers are those frozen v3's own
`fearsignal forecast` writes; the file adds the guard records and the
corrected alarm rule (9 in 20).

After the session, `python research/live/guard.py score --target <session>`
scores it once, and that first score writes the session's scoreboard row.
The layers beside v3 (earnings, half-day and volatility) and the full daily
routine are in docs/LAYERS.md. The forecasts for 2026-11-27, 11-30 and 12-01
were written by `fearsignal forecast`.

## What is forecast

| forecast | where it comes from |
|---|---|
| number of stocks whose low falls ≥ 3 own-σ below the previous close | model mean = Σ q_next. The range comes from the realized counts on past days with a model mean within ±25% (the count is very over-dispersed, because one market shock hits all stocks together) |
| each stock's chance of such a drop | q_next, the model's own probability |
| next-session market fear (M_pct) and its band | past days with M_pct within ±0.30 of today's |
| chance of a return to calm within 5 sessions | the same past days |
| 5-session realized volatility of the equal-weight basket | HAR + M re-estimated recursively; the range comes from recursive out-of-sample residuals |

**Calibration windows.**
- The count and market ranges are calibrated on 2023-07..2026-11-23, the
  window in which v3's in-sample outputs exist.
- The volatility range is not: its residuals are recursive and include
  sessions after 2026-11-23 (corrected 2026-12-01; the effect is small).

Returns are not forecast: the evidence says the model has no return skill.

**How to read the ranges (review of 2026-12-01).**
- **The count range is one-sided in practice.**
  - Its 5th percentile is 0 on 99.6% of days, because 20–22% of similar
    days have no drop at all.
  - So the count can be flagged only for too MANY drops: an over-forecast
    can never be flagged.
  - Its upper bound is exceeded on about 8–10% of sessions out of sample.
  - The range barely beats a constant 0–14: its width is the common market
    shock, which no tested feature predicts.
- **The volatility point is a median-type (geometric) forecast.**
  - Out of sample in 2026 it ran low: the realized volatility averaged
    about 1.17 times the point (log bias +0.16, t 3.5).
  - About half of that came from the Oct–Nov 2026 episode.
  - The 80% range covered 81%, but its misses were lopsided: 15% above
    the top and 4% below the bottom.
- **One session's Brier score against climatology says little.**
  - A single session's per-stock Brier is dominated by its one common
    shock.
  - Even in sample, v3 loses that comparison on about half of all sessions
    and on two-thirds or more of fear sessions, while having positive
    skill overall.
  - The two "worse than climatology" sessions so far (11-27, 11-30) are
    what a correct model shows.
- **Bands, P(calm within 5) and the volatility range** are scored
  (reported, not flagged) by `research/live/extra_scores.py`.

## Guards (declared 2026-12-01, before any session they can change)

v3's code cannot change (the prospective lock pins it), so the guards wrap
it in `research/live/guard.py`. The session, timing and source rules
(items 2, 4 and 5) were tightened the same day after the verification
review, and again that evening after the review of those fixes, before
the first forecast the guarded path writes (12-02).

1. **Gap mask.** x is the drawdown to the low from the stock's last VALID
   close.
   - When a vendor misses a stock's bars, the next bar's x spans several
     sessions. The filter then reads it as one session's drawdown.
   - In v3's estimation window, P(x ≥ 3) is 3.4% for a one-session x, 7.8%
     for two sessions and 17% for five.
   - **Rule.** A stock-day after 2026-11-23 whose previous valid bar is not
     the previous live session is set to MISSING before the filter runs:
     its x, its observation kind, d and r. Live sessions are NYSE's
     scheduled sessions minus the declared closures (item 2).
   - No eligible stock-day in v3's estimation window spans more than one
     session (0 of 109,216), so the in-sample state is unchanged.
   - The masked stock-days are listed in each forecast.
   - SNDK's 2026-11-27 bar spanned five sessions. outputs/live/CORRECTIONS.md
     lists what it changed in the outputs already published.
2. **Sessions and closures.**
   - **Declared closures.** An unscheduled full-day closure (a day of
     mourning, a weather or systems closure) is declared in
     `config/live_closures.json` (append-only: date, the exchange's reason,
     the record's source, the time declared). Every live command reads it.
     A declared closure is no session: no row counts on it, the next
     session's drawdown is measured from the session before it, and no
     forecast targets it. A forecast written for it before it was declared
     gets a void first score (no flag, not missing). A declaration is a
     correction of fact, not an amendment. If it comes after the session's
     first score, the alarm, the extra-score view and the layers still treat
     the session as void; its scoreboard row stays as published.
   - **A wrong declaration is caught.** The forecast, the score and the
     check refuse a panel in which a declared closure has traded bars: more
     than 10% of the names listed closed away from their previous close or,
     when the date is the latest of a Robinhood panel's own bars, any name
     did. Robinhood publishes a session name by name for hours after its
     close (gap-fill bars, which are dropped, until then), so a save can hold
     its latest date for only a few names. Once a later session is
     published the date is complete and the 10% rule judges it, so one
     stray bar cannot block a real closure for good. A wrong declaration is
     caught only once some source holds the date's bars: after declaring a
     closure, still run part 1's `fearsignal refresh` after that date's
     close, and before forecasting across it run `guard.py check` on both
     sources. This assumes Robinhood publishes sessions in order, as
     `rh_served_through` does: a traded date that Robinhood still held for
     10% of the names or fewer once it had published a later session would
     pass the 10% rule on Robinhood's bars, and only the Yahoo check would
     refuse it.
     Placeholder bars repeat the previous close; in v3's window at most 4
     names of a session (3%) have an unchanged close, and 0 or 1 on 90% of
     sessions. A declaration made in error is withdrawn by an entry under
     `retractions` in the same file (same keys); the date is then a session
     again.
   - **A void score waits for the bars.** The void first score of a declared
     closure is written only once the next live session's bars are final
     and in the panel (for a Robinhood-source forecast, Robinhood's own bars,
     final for every forecast name, with the Yahoo fallback of guard 5), and
     only if the declared date shows no traded bars
     (otherwise the score refuses, so a wrong declaration never deletes a
     session). After a retraction, a forecast made across the date is no
     longer a one-session forecast: it is unscoreable, and the restored
     session, which has no forecast, counts as missing. A void score already
     written under a declaration that is later retracted stands; that
     session counts as missing too.
   - **Rows on non-session dates.** After 2026-11-23, rows on a date that
     is no live session (a vendor's placeholder on a holiday or weekend, or
     any row on a declared closure) are dropped before anything is computed,
     and listed in the forecast.
   - **Broken panels.** The forecast, the score and the check refuse a
     panel:
     - in which a live session has no bar for any name, or usable bars for
       fewer than 90% of the names listed around it (a name counts as
       listed if it has a bar on that session or one of the 5 before);
     - in which a live session after 2026-11-23 has an unchanged close for
       half or more of the names with a bar: a closure the vendor filled
       with placeholders is caught only this way, or by its declaration;
     - in which v3's estimation window holds a date that is no session, or
       a stock-day whose previous valid bar is not the previous session.
       Neither exists in either source (0 of 109,216 stock-days), so the
       in-sample state can never change silently, for example through a
       stray bar in a Robinhood re-fetch.

     The fix is to refetch the bars (on a Robinhood panel's latest session,
     which Robinhood is still publishing, call again later), or to declare
     the closure if the exchange's own record shows it was closed. Neither
     the 90% rule (the names listed are those
     of the last 6 sessions) nor the score's 5% rule (a name without a bar
     at the origin has no forecast, so it is left out of one score only)
     catches a slow loss of names, such as a delisting or a long halt. Each
     forecast lists the universe's names it has no forecast for
     (`guards.gap_mask.no_forecast_for`); the routine reads that list.
   - `guard.py check` lists every stock whose latest bar follows a missing
     session, the dropped rows and, for Robinhood, how far its saved bars
     are final. It exits non-zero on a broken panel. It is a routine step
     before the forecast, and `guard.py forecast` and `guard.py score` refuse
     the same panels themselves.
3. **Range guards.** A similar-day window with fewer than 40 usable days
   is replaced.
   - **Count:** the 40 days nearest by |log model mean|, their counts
     scaled by the ratio of model means and capped at the number of stocks
     forecast.
   - **Market:** the 40 days nearest by |M_pct − m|, with their paths
     re-centred on today's M_pct and kept inside M_pct's attainable range,
     −3.24 (the m_map floor) to 6 (Z_CLIP). Without the clip, 4 of the 29
     in-sample fallback days at the low end would publish a 5th percentile
     M_pct cannot reach; no fallback day at the high end would exceed 6.
   - **Why.** The frozen windows raise an error beyond the history's
     extremes (model mean above 20.6, M_pct above 3.67). Near them they
     publish degenerate ranges: the 11-27 forecast's market range used 12
     days and published P(calm within 5) = 0.
   - In the review's replays the market guard kept coverage and the flag
     rate, and improved the interval score on sparse days. The count guard
     raised sparse-day coverage from 0.81 to 0.88.
   - Each forecast section is computed on its own, so one failure no
     longer loses the whole file.
4. **Timing and source.**
   - A forecast is written before its target session opens (09:30 New
     York) and records `made_at_utc`, the time it was written (the state
     takes about 40 seconds, so the clock is checked again before writing).
   - A late forecast needs `--late-reason` and records it. None is written
     once the target has closed. A late forecast's score and scoreboard row
     say so, and the alarm counts the session as written and lists it.
   - A Robinhood-source forecast needs Robinhood's own saved bars through
     its close for every name that had a real Robinhood bar on the session
     before; otherwise use `--source yahoo`. A name without one (halted or
     delisted since) is not waited for: it is listed in the forecast
     (`robinhood_names_not_waited_for`) and in the check. It has no
     forecast either way, since its x on the close is masked (guard 1), so
     not waiting loses nothing. A name halted on the
     close itself is never published, so it keeps the forecast waiting; if
     a name is still short near the open, use `--source yahoo`. Robinhood
     publishes a session's daily bars name by name, for hours after the
     close: on 2026-12-01 a call at 02:30 UTC still returned gap-fill bars
     for most names of 11-30, and every name was real by 10:05 UTC. So a
     saved call serves each name only through its own latest real bar (an
     earlier session counts as complete once any name in the call has a
     later one, which also covers a halted name), and the forecast refuses,
     rather than use Yahoo's provisional row, until every name is served.
     `rh_bars.py` saves a later call for the same window under a name that
     sorts after the earlier file, so the routine simply calls again later
     (before the open).
5. **Scoring.**
   - **What a score counts.** It uses the forecast's own data source and the
     masked state. It counts only stocks that have a forecast and a
     one-session x on the target.
   - **Final bars only.** A score waits (writes nothing) until the target's
     bars are final: its close plus 30 minutes, in every source. For a
     Robinhood-source forecast, it also waits until Robinhood's saved bars
     are final through the target for every forecast name, and until
     Robinhood's own bars reach the target. If they still are not once the
     second session after the target has closed, the Yahoo source with the
     archive's restored bars counts instead. The score records which bars it
     used (`target_bars`), the data report and its code version.
   - **Written once.** A rerun needs a logged reason and is written as a
     revision; the first score stands. A score refuses, and writes nothing,
     on a broken panel up to its target.
   - **Unscoreable sessions.** If more than 5% of the forecast's stocks lack
     a one-session x, the session is unscoreable and carries no flag either
     way, but only once the bars of the second live session after the
     target are final. Until then the score waits, so that refetched bars
     can still count and a vendor glitch does not become a permanent first
     score. A forecast whose count or market section errored is unscoreable
     at once.
   - **Pending scores.** `guard.py score --pending` scores every target
     from 2026-12-01 on whose forecast has no first score yet, and reports
     the ones that still wait. It is a routine step.
   - **Declared code.** A score of a target that has a layers file
     (docs/LAYERS.md) is written only from committed, declared code, since
     it feeds F2's declared test.
   - **Bar revisions.** Each forecast records its origin's close and low per
     name (`origin_bars`), and its score lists the names whose bars changed
     since (`guard.origin_bar_revisions`). The newest bar of a save may be
     revised: Robinhood's guide says the close on its most recent bar is not
     the official settled close, and Yahoo's newest bar is provisional. The
     forecast for D+1 starts from D's close, so the score of D+1 shows
     whether the bars that scored D moved. A revision that would change D's
     flag is written as a revision of D's score, with the reason, and in
     `outputs/live/CORRECTIONS.md`. A score made on the Yahoo fallback does
     not compare a Robinhood forecast's origin bars, since two vendors' bars
     differ without any revision (`guard.origin_bars_not_compared`).
   - **Only guarded forecasts.** From 2026-12-02 a score, and a layers file,
     refuse a forecast that `guard.py forecast` did not write (one without
     `made_at_utc` and `guards`). Every target is written YYYY-MM-DD, and the
     alarm refuses a score file whose name is not a session's.

## Course-correction rule, fixed before any outcome is seen

* A session is **flagged** if its realized count, or its realized M_pct,
  falls outside the forecast's central 90% range (for the count, in
  practice, above its upper bound).
* **One session never changes the model.** A single day is roughly one
  independent observation, because every stock trades through the same
  market.
* **Alarm (corrected 2026-12-01, after two scored sessions, neither flagged):**
  9 or more flagged sessions within any 20 scored sessions. Unscoreable
  sessions are skipped.
  - An alarm starts a dev-only investigation under the v3 protocol
    (`docs/V3.md`): declared candidates, selection on 2023–2025
    walk-forward, and the SPA gate.
  - `research/live/alarm.py` computes it from the first guarded score of
    each session. A session whose target is now a declared closure is
    void, whatever its first score says. Sessions with a late forecast
    count and are listed.
  - **Why it changed.** The rule first read "5 or more within any 20, with
    probability about 0.04". That 0.04 is P(Binomial(20, 0.1) ≥ 5) for ONE
    fixed window.
  - The rule scans every window of the 400-session run, and a session's null
    flag rate is the union of two correlated flags, about 0.12–0.14 out of
    sample.
  - Under correct ranges, "5 in any 20" would therefore fire with
    probability 0.89–1.00 over the run (simulation, independent flags at a
    10–14% rate).
  - "9 in any 20" fires with probability 0.007 / 0.026 / 0.078 at a 10% /
    12% / 14% null rate. It detects a true flag rate of 25% / 30% within 100
    sessions with probability 0.43 / 0.74.
  - The 5-in-20 value in the forecasts written by `fearsignal forecast`
    (`forecast.ALARM`, in the locked tree) is kept as a historical field. The
    guarded forecasts record 9-in-20.
* **Guarded scoring (2026-12-01).** `forecast.score` counts x ≥ 3 on the
  target session, but x is the drawdown from the stock's last VALID close. A
  stock with missing bars before the target was therefore scored on a
  multi-session drawdown: SNDK's 2026-11-27 "hit" was a 5-session drawdown,
  and the true count was 0.
  - The first fix, `research/live/score_guarded.py`, required a valid bar
    on the forecast's origin session. The gap mask above replaces it, and
    the script now refuses to run, because it would replace a first score.
    The first guarded scores of 11-27 and 11-30 were written by it, on
    Yahoo, before the mask existed. They stand (outputs/live/CORRECTIONS.md).
  - From 2026-12-02 the alarm refuses a first score that guard.py did not
    write.
  - From 2026-12-01 the scoreboard uses the guarded scores.
* **v3 itself cannot change.** It is hash-locked for its 400-session
  prospective read. Any fix becomes a new version, frozen with its own
  hash and judged on sessions after its own freeze (docs/LAYERS.md).

## Relation to the pre-registered test

The scoreboard looks at prospective sessions one at a time, which is an
interim look. It cannot bias the pre-registered read:
- the read happens at exactly 400 sessions, whatever the scoreboard shows;
- the v3 spec cannot be altered;
- no test statistic of `docs/PREREGISTRATION_v3.md` is computed here.

The scoreboard reports per-session counts and Brier scores, not the
400-session statistics.

**The never-aggregate rule (added 2026-12-05, audit F2+F7, item E).** The
third bullet above says no test statistic is computed here. Sums or running
statistics of the per-session scores would compute one by another route:
summing the two Brier columns, for example, would give P-H2's Brier skill
score (docs/PREREGISTRATION_v3.md:49) on part of the sample. So from
2026-12-05 this rule holds. This file holds its master copy; docs/LAYERS.md
and research/trading/long/LOG.md mirror it.

> until each declared read, no routine, review or audit may sum, average,
> chart, count wins of, or compute ratios or running statistics from the
> per-session Brier columns or realized counts against sum(q), tail
> log-loss/Brier gains, vol QLIKE differences, extra scores, or CW's marks
> and exits; exempt is what declared code computes (the alarm; F2's harm
> stop, drift label and read; V1's read; H's tallies; model 2's monitors
> and read; CW's session-242 look and read).

- What the exemption covers. The parenthesis names the declared rules; the
  exemption covers the committed code that computes them. It also covers,
  by name, one view written before this rule:
  `research/live/extra_scores.py:188-193` pools the extra scores (mean
  RPS, mean Brier, share inside the 80% range) into EXTRA_SCORES.md on
  every run. The routine runs the script for its per-outcome score files.
  The pooled figures are computed but never read, quoted, charted or used
  before the reads. Removing them is a change to that script (not pinned
  by layers lock v1), left to a later commit.
- What the rule does not reach, because none of it is a sum or a
  statistic of scores: counts of sessions or files (scores written,
  pending, overdue or lost, as `research/reports/layers_budget.py` counts
  them); the counts and states in CW's session files; one session's own
  score line with its direction; and the list of the flagged sessions in
  a fired alarm's window, each with the direction its own first score
  records.
- The audit's own text also exempted "declared checkpoint diagnostics". Its
  conflict C1 found that exemption circular, so the rule leaves it out.

**What the daily messages quote (2026-12-05).** The messages no longer
quote a per-session Brier comparison. The scoreboard still records
`brier_model` and `brier_climatology` for every session, and every scorer
runs unchanged. The reason: one session is about one observation of the
day's common shock (lines 257-259), so the comparison mostly reports the
fear state at the forecast's close (lines 52-59). A correct, skilful model
loses it on about 45% of sessions after a calm close and on 70-80% after a
non-calm close (audit estimate (2026-12-05), from v3 in sample and v2 out
of sample in 2026). docs/DAILY_MESSAGE.md states what the messages quote
instead.

## Half-day sessions

On NYSE early-close sessions the model's inputs read quiet. There are about
3.5 hours of trading in which to make a low, but the model's σ is
calibrated on full days.

**History.**
- In v3's estimation window, all 7 half-days had at most one stock with a
  ≥ 3σ drop: realized 0, 0, 1, 0, 0, 0, 0, against model means of 2.3–6.5.
- An earlier version of the list wrongly included 2026-07-02. That was a
  full NYSE session, because July 3 was the observed holiday and only the
  bond market closed early. It had 32 such drops.
- The list was corrected on 2026-11-27, and it adds 2026-12-24.
- Each forecast reports `target_is_half_day` and the half-day history, so
  a half-day is visible in advance.

**Ranges and flags.**
- The count range for a half-day is still the ordinary one, and its lower
  end is 0, so a half-day's over-forecast is never flagged.
- The half-day layer H (docs/LAYERS.md) shows the scaled-down forecast
  beside v3's from 2026-12-24.

The first scored session, 2026-11-27, was a half-day:

| | as published | gap-masked recomputation (CORRECTIONS.md) |
|---|---|---|
| realized count | 1 (SNDK), against a model mean of 8.1 and a range of 0–37 | 0 |
| market fear (M_pct) | 1.93, against a range of 1.60–3.19 | 1.92 (Yahoo); 1.93 on Robinhood's own bars (the r2 revision) |
| Brier score | 0.0104, worse than climatology's 0.0081 | 0.0039 against 0.0011 |

The first guarded score file for 11-27 (`score_2026-11-27_guarded.json`)
was written before the gap mask existed and holds the unmasked M_pct 1.93;
it stands as the first score. It was not flagged on any of these. The model
over-forecast the drops, as expected on a half-day.

Robinhood had not published its daily bar for that session when the
forecast was scored. It was therefore scored on Yahoo's final bar, and the
score file records the source. From 2026-12-02 a Robinhood-source score
waits for Robinhood's own bars instead (guard 5).

## Known limits found by the eval audit (2026-12-05)

Added 2026-12-05, after the audit of that day checked whether each
evaluation fits its problem: rare 3σ drops that land on the same days, and
fear in a few persistent episodes. This section changes no rule, forecast,
score or pinned code above. A number marked "audit estimate (2026-12-05)"
is the audit's own figure; no committed code computes it. A number from
`outputs/reports/caveats.json` is written by
`research/reports/caveat_numbers.py` from v3's in-sample files (849 origin
days, 2023-07-07..2026-11-20, each scored on the next session; key
`window`), and its key is given. Every other number is quoted from the line
cited (a line number without a file is this file's).

**1. What a flag can show (audit F2+F7).**
- Each flag has a direction. The count flag fires only for too many drops
  (lines 38-42). The M_pct flag fires when fear rose faster than its
  analogs (above its range) or faded faster (below it). The directions
  mean opposite things, so a flag is reported with its direction, read
  from the score file: `realized_count_ge_3sigma` against
  `count_range_90`, and `realized_m_pct` against `m_pct_range_90`.
- Directional null rates per session under correct ranges, in sample (out
  of sample in brackets). They are audit estimates (2026-12-05), except
  the count's out-of-sample rate, which is line 43:
  - count above its range: 5.4-5.8% (8-10%);
  - M_pct above its range: 5.4-5.5% (7.2%, pseudo-out-of-sample);
  - M_pct below its range: 1.5-2.0% (3.4%, pseudo-out-of-sample).
- Under correct ranges, a 20-session window holds 4-5 flags at its 95th
  percentile (audit estimate (2026-12-05)). The alarm's bar is 9.
- Neither flag judges q's level, the q ≥ 0.10 bin or the within-day
  ranking. The count range's 5th percentile is 0 on 99.6% of days (line
  39), so a q that is too high is never flagged.

**2. What the alarm can see (audit F2+F7).**
- It cannot see an over-stated q. Audit estimate (2026-12-05), from
  replays of the live range construction on v3's in-sample outputs, with
  the target's ±20 sessions left out of the analog pool: the alarm fires
  within 252 sessions with probability about 0.01-0.03 with a correct q,
  0.01-0.02 with q twice the truth, 0.03-0.07 with q 1.5 times too low,
  and 0.27-0.28 with q half the truth (0.11-0.12 within 100 sessions).
- These replay figures swing with how the analog pool is built. They
  describe power in q units; lines 279-281 state the rule's operating
  characteristics.
- So a firing most likely marks an episode the analog pool lacks. The
  replays above keep every episode in the pool except the target's own
  ±20 sessions. In two pseudo-out-of-sample replays the pool held only
  earlier days. With a correct q, P(alarm within 252 sessions) was then
  0.00 with the pool cut before 2025-07-01, and 0.90-0.93 with it cut
  before 2025-01-02, a pool without 2025's episodes (audit estimate
  (2026-12-05)). A window made mostly of "count above range" flags also
  fits a q that is too low.
- A firing is reported with the direction of each flag in its window:
  the message lists the window's flagged sessions, each with the direction
  its own first score records (docs/DAILY_MESSAGE.md, Triggers). No
  committed code splits the flags by direction yet; the audit's optional
  direction counter (its plan, step 12) would.

**3. How to read the at-risk list (audit F6, item A; conflict C3).**
The pre-open message lists the names with the highest q_next. In v3's
in-sample files (`outputs/reports/caveats.json`):
- The ranking is roughly a trailing-volatility screen. q's within-day AUC
  averaged 0.574 over 601 days (`at_risk.within_day_auc.mean_auc`; 0.594
  or 0.606 with days weighted by pairs or by hits,
  `variants_for_comparison.stock.within_day_auc_weighted`). In 2026 q
  ranked names within a day no better than an |x| EWMA (audit estimate
  (2026-12-05)).
- Each day's top 5 names were hit 1.78 times as often as all names (rate
  0.0601 against 0.0338, 255 hits in 4,245 name-days;
  `at_risk.top5.realized_rate_over_all_pairs_rate`). They realized 0.73 of
  their stated q (`at_risk.top5.realized_over_stated`).
- Quiet-day standouts, q_next ≥ 0.10 on a day whose mean q_next is below
  its window median of 0.0315, realized about half their stated q: 0.50,
  19 hits in 281 stock-days (`at_risk.quiet_day_standouts`).
- Sessions right after a shock day ran above Σq. Realized drops over Σq
  were 1.13 after days with at least 5 names at x ≥ 3 (189 sessions), 1.27
  after at least 10 (83) and 1.50 after at least 20 (37), against 0.99
  over all 849 (`at_risk.after_shock_days`). These strata are fixed at the
  origin. Days picked by their own outcome, such as shock days that
  followed shock days, show much larger ratios under any forecast, so
  they are not quoted.
- Fear days and q ≥ 0.10 show no consistent bias (audit estimate
  (2026-12-05)). Half-days are over-stated (Half-day sessions, above).
- A P-H2 or P-H2b pass (docs/PREREGISTRATION_v3.md:49-50) certifies pooled
  and day-level calibration, and that q is better scaled than the |x|
  EWMA. It does not certify per-name probabilities or the within-day
  ranking (audit F6, item B; addendum A3 is to state this for the read).
- Before the read, no routine keeps a running within-day tally of live
  scores (AUC, top-k hits, within-day slope, Brier split). The within-day
  slope is a listed P-H2 statistic (docs/PREREGISTRATION_v3.md:49).

**4. Which outputs the read's labels cover (audit F19).**
- Covered (docs/PREREGISTRATION_v3.md:47-56; verdict mapping, :113-117):
  M_pct as a fear measure (P-H1, P-H3, P-H3b), q's pooled calibration and
  skill (P-H2, P-H2b), M's information about basket volatility beyond HAR
  (P-H4), and returns (P-H5).
- Not covered: the next session's band probabilities, P(acute or worse),
  P(calm within 5 sessions), the count's 90% range, the volatility range,
  and the band line on the action sheet. No label of the read judges them,
  and a pass does not validate them. `research/live/extra_scores.py`
  scores three of them, reported and never flagged (lines 60-61).
- **guard.py's market fallback runs high at panic levels.** With fewer
  than 40 similar days (`research/live/guard.py:381-383`), the forecast
  takes the 40 nearest days and re-centres their next-session moves on
  today's M_pct (guard.py:387-391). At the top of the history this puts
  stressed-day moves on a panic level, and P(acute or worse)
  (guard.py:397) comes out high.
  - In sample, the next session stayed at M_pct ≥ 2 after 4 of 10 closes
    at ≥ 2.3 (5 episodes by the audit's F20 rule) and after 3 of 6 closes
    at ≥ 2.5 (`market.after_high_closes`).
  - A band-transition table on the same days gives P(acute or worse next)
    0.004 after a calm close (3 of 715 days), 0.038 after an uneasy one (3
    of 78), 0.167 after a stressed one (6 of 36) and 0.40 after an
    acute-or-worse one (8 of 20, 7 episodes) (`market.band_transition.rows`).
  - Audit estimate (2026-12-05): after any close at M_pct ≥ 2.4 the
    fallback publishes 0.78-0.975. Pseudo-out-of-sample it averaged about
    0.90 against 0.43 realized, where the band table gives about 0.45.
    Below M_pct 2.3 it is roughly calibrated and ties the table.
  - The pinned fallback is not patched: guard.py is under layers lock v1.
    Any change to the product is a new version, judged on sessions after
    its own freeze (lines 298-300).
  - The pre-open message prints P(acute or worse) beside the band table's
    value for today's band (docs/DAILY_MESSAGE.md).

**5. The alarm after it fires (audit completeness gap 2).**
- It stays fired by design. It counts the most flags in any 20 scored
  sessions since the first (`research/live/alarm.py:97`), so a later
  cluster gives the same verdict.
- From 2026-12-05 alarm.py also reports `first_fired` (the scored session
  at which the last 20 scored sessions first held 9 flags, with that
  window) and `trailing_20` (the flags among the latest 20 scored
  sessions). trailing_20 is reported only; no rule reads it. So a later
  cluster stays visible. A late first score for an earlier session, or a
  change to the declared closures, can still move or clear first_fired
  (alarm.py:16-20).
- The stated operating characteristics (lines 279-281) cover 400 scored
  sessions. After 400 scored sessions this alarm ends, and any later
  monitoring needs its own declared rule. Run longer, the same rule fires
  more often by chance: about twice as often by 800 sessions (audit
  estimate (2026-12-05)).
- alarm.py itself has no cap: it takes the most flags over every window
  (alarm.py:97). So the messages stop quoting its verdict once
  `sessions_scored` passes 400 (docs/DAILY_MESSAGE.md, The tally). A cap
  in alarm.py is an open item for that script.
- A new model version gets its own alarm, counted from its own freeze.
- No lock pins alarm.py (`config/layers_lock.json` pins layers.py,
  earnings_pit.py, guard.py, livecal.py and fit_layers.py), and its rule
  was changed once already (line 260). So its SHA-256 is recorded here.
  research/live/alarm.py as of 2026-12-05:
  `73ef19b8cc3b75807140fae69c63d0789fa17c3c6310e05d7d55c85a9f3d3c02`
- The routine checks alarm.py against this value before it reads the
  alarm. On a mismatch it reports the mismatch and does not read the
  alarm. A change to alarm.py updates this value in the same commit, with
  a dated reason here. The rule itself (9 in any 20) is not retuned on
  live outcomes.
