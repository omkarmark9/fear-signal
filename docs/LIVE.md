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
