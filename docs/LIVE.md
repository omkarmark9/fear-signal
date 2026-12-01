# Live forecasts and the scoreboard

`fearsignal forecast --target <session>` writes next-session forecasts from
the frozen v3 model, using only data through the latest close. The file is
written once and committed before the target session opens.
`fearsignal score-forecast --target <session>` scores it afterwards and
appends a row to `outputs/live/SCOREBOARD.md`.

## What is forecast

| forecast | where it comes from |
|---|---|
| number of stocks whose low falls ≥ 3 own-σ below the previous close | model mean = Σ q_next. The range comes from the realized counts on past days with a model mean within ±25% (the count is very over-dispersed, because one market shock hits all stocks together) |
| each stock's chance of such a drop | q_next, the model's own probability |
| next-session market fear (M_pct) and its band | past days with M_pct within ±0.30 of today's |
| chance of a return to calm within 5 sessions | the same past days |
| 5-session realized volatility of the equal-weight basket | HAR + M re-estimated recursively; the range comes from recursive out-of-sample residuals |

Every range is calibrated on 2023-07..2026-11-23, the window in which v3's
in-sample outputs exist. Returns are not forecast: the evidence says the
model has no return skill.

## Course-correction rule, fixed before any outcome is seen

* A session is **flagged** if its realized count, or its realized M_pct,
  falls outside the forecast's central 90% range.
* **One session never changes the model.** A single day is roughly one
  independent observation, because every stock trades through the same
  market.
* **Alarm (corrected 2026-12-01, after two scored sessions, neither flagged):**
  9 or more flagged sessions within any 20. An alarm starts a dev-only
  investigation under the v3 protocol (`docs/V3.md`): declared candidates,
  selection on 2023–2025 walk-forward, and the SPA gate.
  `research/live/alarm.py` computes it from the guarded score files.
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
  - The 5-in-20 value written into each forecast's JSON (`forecast.ALARM`,
    in the locked tree) is kept as a historical field.
* **Guarded scoring (2026-12-01).** `forecast.score` counts x ≥ 3 on the
  target session, but x is the drawdown from the stock's last VALID close. A
  stock with missing bars before the target was therefore scored on a
  multi-session drawdown: SNDK's 2026-11-27 "hit" was a 5-session drawdown,
  and the true count was 0.
  - `research/live/score_guarded.py` counts a stock-day only if the stock
    has a valid bar on the forecast's origin session, and only for stocks
    that have a forecast.
  - From 2026-12-01 the scoreboard uses the guarded scores.
* **v3 itself cannot change.** It is hash-locked for its 400-session
  prospective read. Any fix becomes a new version, frozen with its own
  hash and judged on sessions after its own freeze.

## Relation to the pre-registered test

The scoreboard looks at prospective sessions one at a time, which is an
interim look. It cannot bias the pre-registered read:
- the read happens at exactly 400 sessions, whatever the scoreboard shows;
- the v3 spec cannot be altered;
- no test statistic of `docs/PREREGISTRATION_v3.md` is computed here.
The scoreboard reports per-session counts and Brier scores, not the
400-session statistics.

## Half-day sessions

On NYSE early-close sessions the model's inputs read quiet: there are about
3.5 hours of trading in which to make a low, but the model's σ is
calibrated on full days. In v3's estimation window, all 7 half-days had
at most one stock with a ≥ 3σ drop (realized 0, 0, 1, 0, 0, 0, 0, against
model means of 2.3–6.5). An earlier version of the list wrongly included
2026-07-02. That was a full NYSE session, because July 3 was the observed
holiday and only the bond market closed early. It had 32 such drops. The
list was corrected on 2026-11-27, and it adds 2026-12-24. Each
forecast reports `target_is_half_day` and the half-day history, so it is
visible in advance. The count range for a half-day is still the ordinary
one, and a half-day is not flagged unless it falls outside it.

The first scored session, 2026-11-27, was a half-day:

| | value |
|---|---|
| realized count | 1 (SNDK), against a model mean of 8.1 and a range of 0–37 |
| market fear (M_pct) | 1.93, against a range of 1.60–3.19 |
| Brier score | 0.0104, worse than climatology's 0.0081 |

It was not flagged. The model over-forecast the drops, as expected on a
half-day.
Robinhood had not published its daily bar for that session when the
forecast was scored, so it was scored on Yahoo's final bar and the score
file records the source.
