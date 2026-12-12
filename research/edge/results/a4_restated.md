# A4's section 8 read, restated (Amendment A10, 2026-12-11)

Source: `research/edge/results/evalb_rows.csv`, the rows A4 logged (scheduled exits on or before 2026-11-27). Code: `research/edge/evalp.py` (`restate_a4`). Full numbers: `a4_restated.json`. Nothing here is fitted or chosen; the rows from 2026 are seen data; not used for any choice.

## What was wrong

`evalp.betas` gave SPY a NaN beta in the 2024 walk-forward fit (fit end 2023-12-29): SPY regressed on itself has zero residual, so the shrinkage formula was inf/inf. B1 and K1 then forecast all 252 SPY origins of 2024 at (0, 0, 1) (B1: 252, K1: 252 rows). All 252 were time exits, so both models scored almost no loss there, a free advantage over B0_IV. A10 returns the OLS beta when its sampling variance is zero or not finite (SPY: 1.0); a beta whose sampling variance is positive and finite is unchanged, and the production fit's betas (SPY 1.0) are unchanged, so no live forecast changes.

## Restated rows

* B1: SPY's 252 rows of 2024 are redrawn with the fixed beta (1.0000) and evalb's own seeds. The same redraw reproduces 665 of the 665 other SPY rows exactly at the file's six digits (largest difference 0).
* K1: redrawing needs the 2024 K1 fit, which is not kept, and each origin's whole batch, so SPY's 2024 rows are dropped for K1 (not redrawn).
* Common sample: both models with SPY's 2024 rows dropped.
* Episode first days: A4 read FRED VIXCLS as stored, which carries non-session dates; section 10 counts NYSE sessions (A10's `scoreedge.vix_closes`, cut at 2026-11-27). In this window that moves 2024-07-18 to 2024-07-19, 2025-03-03 to 2025-02-27. The tables use the session dates; A4's dates are in the JSON (`episodes_as_a4`).

## Pooled over all dates

Mean over dates of the per-date mean log-score difference (model minus B0_IV), moving-block bootstrap SE (block 63). Origin dates 2023-01-03 to 2026-10-02; the 2026 dates are seen data; not used for any choice.

| | A4 as published | restated | common sample (SPY 2024 dropped) |
|---|---|---|---|
| B1 - IV | -0.0485 (t -0.89, 941 dates) | -0.0497 (t -0.91, 941 dates) | -0.0524 (t -0.97, 941 dates) |
| K1 - IV | -0.0459 (t -1.48, 941 dates) | -0.0556 (t -1.81, 941 dates) | -0.0556 (t -1.81, 941 dates) |

## By year (pooled over the year's dates)

| year | B1 - IV | K1 - IV | |
|---|---|---|---|
| 2023 | +0.0518 (t +2.70, 250 dates) | -0.1634 (t -2.67, 250 dates) |  |
| 2024 | +0.0598 (t +5.78, 252 dates) | -0.0335 (t -1.69, 252 dates) |  |
| 2025 | -0.2319 (t -1.73, 250 dates) | -0.0360 (t -0.71, 250 dates) |  |
| 2026 | -0.0892 (t -1.40, 189 dates) | +0.0314 (t +0.51, 189 dates) | seen data; not used for any choice |

## Selloff-episode first days

Section 10's statistic: d_e = mean over the day's underlyings; mean and t over episodes, and without the most influential episode.

| | episodes | n | mean | t | without the most influential (date): mean, t |
|---|---|---|---|---|---|
| B1 - IV | A4 as published | 13 | +0.0780 | +1.58 | t +4.42 |
| K1 - IV | A4 as published | 13 | +0.0037 | +0.10 | t +0.62 |
| B1 - IV | restated, session dates | 13 | +0.0349 | +0.39 | +0.1198, t +4.39 (2025-02-27) |
| K1 - IV | restated, session dates | 13 | -0.0340 | -0.70 | +0.0030, t +0.09 (2025-02-27) |
| B1 - IV | restated, A4's dates | 13 | +0.0763 | +1.55 | +0.1188, t +4.36 (2025-03-03) |
| K1 - IV | restated, A4's dates | 13 | -0.0159 | -0.45 | +0.0008, t +0.02 (2023-09-26) |

Rows with scheduled exits on or before 2025-12-31 only (the data a variant may be chosen on): B1 - IV pooled -0.0625 (t -0.93), episodes +0.0361 (t +0.31, n 10); K1 - IV pooled -0.0973 (t -3.18), episodes -0.0502 (t -0.85, n 10).

## Where the 2023-25 episode advantage comes from (MISSED-2)

Episode first days in 2023-2025, rows with scheduled exits on or before 2025-12-31; B1 - IV log score per row. SPY's B0_IV reads VIX3M (a 3-month index, matching its 63-session horizon); every other row's B0_IV reads a 30-day index (QQQ, SMH, the single names) at 26 to 63 sessions.

| sample | days | SPY (VIX3M): n, mean | 30-day-index rows: n, mean | other dates: SPY; 30-day |
|---|---|---|---|---|
| restated: SPY 2024 redrawn, session dates | 10 | 10, -0.091 | 29, -0.005 | -0.096; -0.047 |
| SPY 2024 dropped, session dates | 10 | 5, -0.383 | 29, -0.005 | -0.198; -0.047 |
| SPY 2024 dropped, A4's dates (the review's sample) | 10 | 5, +0.276 | 29, -0.006 | -0.206; -0.047 |

By underlying on those days (restated sample): AAPL -0.093 (5), AMZN -0.103 (4), GOOGL +0.042 (5), IBM +0.110 (5), QQQ -0.004 (10), SPY -0.091 (10). Outcomes: 3 target, 4 stop, 32 time. K1 - IV on the same days (SPY 2024 dropped): SPY -0.260 (5), 30-day-index rows -0.032 (29).

Reading: on A4's dates (the review's sample) B1 - IV is +0.276 over SPY's 5 rows and -0.006 over the 29 rows priced off 30-day indices, so A4's 2023-25 episode advantage for B1 came from SPY's few rows. It does not survive counting sessions: with 2024-07-18 moved to 2024-07-19, 2025-03-03 moved to 2025-02-27, SPY's rows give -0.383 (5 rows; -0.091 over 10 rows with SPY's 2024 rows redrawn) and the 30-day-index rows -0.005. A4 is not evidence that B1 beats the options on selloff days, on single names, sector ETFs or SPY, and today's selloff-day reading should not lean on it. No model changes.
