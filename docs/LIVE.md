# Live forecasts and the scoreboard

From 2026-12-02 the live forecasts are written by the guarded path,
`python research/live/guard.py forecast --target <session>`, using only
data through the latest close. The file is written once and committed
before the target session opens. The guards are described below. Where no
guard is triggered, the forecast is exactly what frozen v3's own
`fearsignal forecast` writes.

After the session, `python research/live/guard.py score --target <session>`
scores it once, and the scoreboard row is taken from that file. The layers
beside v3 (earnings, half-day and volatility) and the full daily routine are
in docs/LAYERS.md. The forecasts for 2026-11-27, 11-30 and 12-01 were
written by `fearsignal forecast`.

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
it in `research/live/guard.py`.

1. **Gap mask.** x is the drawdown to the low from the stock's last VALID
   close.
   - When a vendor misses a stock's bars, the next bar's x spans several
     sessions. The filter then reads it as one session's drawdown.
   - In v3's estimation window, P(x ≥ 3) is 3.4% for a one-session x, 7.8%
     for two sessions and 17% for five.
   - **Rule.** A stock-day after 2026-11-23 whose previous valid bar is not
     the previous NYSE session is set to MISSING before the filter runs:
     its x, its observation kind, d and r.
   - No eligible stock-day in v3's estimation window spans more than one
     session (0 of 109,216), so the in-sample state is unchanged.
   - The masked stock-days are listed in each forecast.
   - SNDK's 2026-11-27 bar spanned five sessions. outputs/live/CORRECTIONS.md
     lists what it changed in the outputs already published.
   - `guard.py check` runs before each forecast. It lists every stock whose
     latest bar follows a missing session, and it refuses a panel with a
     session that has no bar at all or a date that is no session.
2. **Range guards.** A similar-day window with fewer than 40 usable days
   is replaced.
   - **Count:** the 40 days nearest by |log model mean|, their counts
     scaled by the ratio of model means and capped at the number of stocks
     forecast.
   - **Market:** the 40 days nearest by |M_pct − m|, with their paths
     re-centred on today's M_pct.
   - **Why.** The frozen windows raise an error beyond the history's
     extremes (model mean above 20.6, M_pct above 3.67). Near them they
     publish degenerate ranges: the 11-27 forecast's market range used 12
     days and published P(calm within 5) = 0.
   - In the review's replays the market guard kept coverage and the flag
     rate, and improved the interval score on sparse days. The count guard
     raised sparse-day coverage from 0.81 to 0.88.
   - Each forecast section is computed on its own, so one failure no
     longer loses the whole file.
3. **Scoring.**
   - **What a score counts.** It uses the forecast's own data source and the
     masked state. It counts only stocks that have a forecast and a
     one-session x on the target.
   - **Written once.** A rerun needs a logged reason and is written as a
     revision; the first score stands.
   - **Unscoreable sessions.** If more than 5% of the forecast's stocks lack
     a one-session x, the session is unscoreable and carries no flag either
     way.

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
    each session.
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
    on the forecast's origin session. The gap mask above replaces it.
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

| | as published | guarded |
|---|---|---|
| realized count | 1 (SNDK), against a model mean of 8.1 and a range of 0–37 | 0 |
| market fear (M_pct) | 1.93, against a range of 1.60–3.19 | 1.92 |
| Brier score | 0.0104, worse than climatology's 0.0081 | 0.0039 against 0.0011 |

It was not flagged. The model over-forecast the drops, as expected on a
half-day.

Robinhood had not published its daily bar for that session when the
forecast was scored. It was therefore scored on Yahoo's final bar, and the
score file records the source.
