# Live layers on top of frozen v3

Declared 2026-12-01, after the model-improvement review of that day and
before the first session any layer is judged on.

Frozen v3 does not change: its spec, its outputs, its pre-registered
statistics and the locked code tree (src/fearsignal) stay as they are. Three
layers sit beside it. Each was fitted once on data through 2026-11-23,
written to its own spec and committed. Each is judged only on sessions after
that commit.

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
point-in-time calendar). Tests: `tests/test_live_layers.py`.

## F2: earnings layer on q_next

**Rule.**
- **On a stock's earnings reaction session:** q' = p_E = 0.3352.
- **On every other stock-day:** q' = sigmoid(logit q + d_N), with
  d_N = −0.1409.
- **Reaction session:** the report date for an 'am' report, and the next
  session for a 'pm' report made on a session. This is the repo's own rule
  (`trading/explore.py`, `earnings_sessions`). The test suite checks that
  the live implementation reproduces it on every verified report of
  2023-11..2026-11.
- **Fit.** p_E is the hit rate on reaction sessions. d_N keeps the other
  stock-days calibrated.
  - Data: v3's in-sample outputs, targets 2023-11-01..2026-11-23.
  - Reaction sessions: 542 hits in 1,617 reaction stock-days, out of
    99,200 stock-days.
- **Why this flat form.** Within reaction sessions the hit rate does not
  depend on q: the slope on logit q is 0.018 (s.e. 0.11).
  - A logit shift (the review's first form, E2) lost its edge in 2026H2.
  - The flat form was preferred on a split inside dev (fit through 2024,
    test 2025) before 2026 was looked at for this choice.
- **Evidence (review of 2026-12-01).** Fit through 2025-12, applied to
  v2's 2026 outputs, which are genuinely out of sample:
  - Brier skill against climatology rises from +0.0072 to +0.0358;
  - the daily Brier t is 4.6 and the log-loss t 5.9;
  - the gain is positive in 11 of 11 months.
  - The 2026 numbers were seen before the form was chosen, so they are not
    a blind test. The prospective test is.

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
  origin session's date (New York time) or later, before the forecast is
  written, whose window runs from the origin through the fifth session
  after it.
  - Its name, time and SHA-256 go into the forecast's layers file, which
    is committed before the target session opens.
  - Without such a snapshot the layer is not computed. It never defaults
    to "no earnings", because d_N would then lower q on a real reaction day.
- **Verified and tentative dates.** Only a verified date flags a reaction
  session. A name with an unverified date within one session of the
  target stays on raw q.
- **Missing timing.** A missing am/pm label takes the name's usual timing
  in the stored calendar. Both cases are logged in the layers file.

**Prospective test (declared).**
- **Sample.** The 252 target sessions from 2026-12-02, about four earnings
  seasons.
- **Statistic.** For each session, the mean over the guarded score's stocks
  of log-loss(q_v3) − log-loss(q_F2). Those are the stocks with a forecast
  and a one-session x.
- **Test.** One-sided, using an EWC long-run standard error with ν = 8
  (Lazarus, Lewis, Stock & Watson 2018) against Student t(8), at α 0.05.
- **Missing sessions.** A session with no snapshot, or one that is
  unscoreable, is missing. More than 5% missing marks the read as impaired.
- **Promotion.** If the test passes, the mean daily Brier gain is above 0,
  and the read is not impaired, then q_F2 becomes the headline q as a new
  version.
- **Harm stop.** After 126 sample sessions, if the same statistic has
  t < −2, the display stops. Scoring goes on.
- **Drift monitor.** The reaction hit rate is drifting down: 0.357 in the
  fit window, 0.288 in 2026 and 0.251 in 2026H2. While its trailing
  252-session value is below 0.20, F2 is labelled "outside validated
  range". It is never refitted inside the sample.
- **Reported, not gated.**
  - the daily Brier gain;
  - the hit rate on reaction rows against p_E;
  - the share of snapshot flags that a later calendar contradicts.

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
  - There is no earnings term at h = 20, because there it did not hold out
    of sample (2026 t −0.17).
- **Fit.** QLIKE, on origins 2024-01-02..2026-11-23 whose windows end by
  2026-11-23:
  - h = 5: 93,540 stock-days. In-sample QLIKE 0.549 → 0.456.
  - h = 20: 91,530 stock-days. In-sample QLIKE 0.275 → 0.260.
- **Disclosure check,** run after the form was declared and not used to
  choose it: fit on 2024–25, test on 2026-01..11-23.

  | horizon | QLIKE | daily difference (t, SB20) | by quarter |
  |---|---|---|---|
  | h = 5 | 0.460 → 0.383 | −0.077 (−5.4) | all four negative |
  | h = 20 | 0.232 → 0.208 | −0.024 (−5.5) | 2026Q4 is +0.006, the reversal the review flagged |

**Prospective test (declared).**
- **Sample.** The 252 origins from 2026-12-02.
- **Statistic.** For each origin and h, the mean over stocks of
  QLIKE(layer) − QLIKE(yardstick), on the realized variance of t+1..t+h
  from gap-masked returns.
- **Test.** One-sided, EWC(ν = 8) against t(8), with Holm over h = 5 and
  h = 20 at family-wise α 0.05. More than 5% missing origins marks the
  read as impaired.
- **Promotion.** A horizon that passes may size trades only in a later,
  separately declared version of model 2. Until then V1 is display only.

## Daily routine (after each close)

1. **Earnings snapshot.** The agent calls `get_earnings_calendar` as
   above, then runs:
   `python research/live/earnings_pit.py collect <session transcript>`
2. **Bars.** Refresh, then check for gaps:
   - `fearsignal refresh` (Yahoo, both live caches);
   - after 00:00 UTC, when Robinhood's daily bar for the session is
     complete, the agent fetches it with `get_equity_historicals`. It
     makes one call for the universe's first 75 names and one for the
     other 59, each with start 2026-11-13, end the day after the
     session, interval day, adjustment all and bounds regular. Then:
     `python research/live/rh_bars.py <session transcript>`;
   - `python research/live/guard.py check` lists every stock whose latest
     bar follows a missing session. It exits non-zero on a broken panel.
   - The forecast uses the Robinhood source when its bars cover the
     forecast's close, and Yahoo otherwise. The source is recorded in the
     forecast.
3. **Score the session that just closed:**
   - `python research/live/guard.py score --target <session just closed>`;
   - `python research/live/layers.py score --target <same>`;
   - `python research/live/layers.py score-vol`.
4. **Forecast the next session:**
   - `python research/live/guard.py forecast --target <next session>`;
   - then `python research/live/layers.py forecast --target <next session>`.
5. **Model 2:** `fearsignal trading-live`, then
   `python research/live/action_sheet.py`.
6. **Commit** before the next open.

`python research/live/layers.py read` is the declared read. It refuses
until each sample is complete.
