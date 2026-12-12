# T3 exits and drops: pre-registered rule (written before any candidate score is computed)

Track T3 of the A11 improvement round. Written 2026-12-11 about 17:00 New York, before any score of any
candidate below has been computed or seen. Production code at 6acbd09 (read only); A10 (in review) adds the
B1S exit challenger. Nothing here can change the promotion rule (PREREG_P section 10).

Data: the pre-outcome copy of data/raw (daily bars through 2026-12-10). Every fit, map and selection below
uses only outcomes known by 2025-12-31: panels are loaded through 2025-12-31 for the exits; the drop work
uses the cached walk-forward K1 fits of the section-6 build (fit ends 2022-12-30 [ETF panel], 2023-12-29,
2024-12-31) whose filters use only data before each session, and no row whose outcome falls after
2025-12-31 is read. **No exit or drop variant is evaluated on 2026 data; no 2026 number is printed for
either.** The only 2026 computation is part 3 (today's forecasts on the logged 2026-12-11_pm rows), which
involves no outcome.

## 1. Exits (ask 1)

Production P = **B1**: lognormal daily closes at t63 = std (ddof 1) of the non-earnings close-to-close log
returns in the 63 sessions through the origin (>= 20 returns), CAPM drift mu = log1p(r_f + beta x 0.05)/252,
Brownian-bridge intraday high, stop on a close <= 0.85 S0, time exit at H (section 1's rule).

Candidates (only sigma changes; B1's law, drift, horizon and barriers unchanged). Windows end at the
origin session (included) and exclude own-earnings reaction days (p.earn), as B1's does.
- **E1 B1-YZ**: Yang-Zhang variance over B1's 63-session window: s2 = var(g) + k var(c) + (1 - k) mean(RS),
  g = ln(O/C_prev), c = ln(C/O), RS = u(u - c) + d(d - c) (u = ln(H/O), d = ln(L/O)), sample variances with
  ddof 1, k = 0.34 / (1.34 + (n + 1)/(n - 1)), n the number of days used (>= 20).
- **E2 B1-HAR**: daily range-based variance v = g^2 + RS (pmodel's rv). M_n = mean of v over the last n
  sessions' non-earnings days (n = 5, 21, 63, 252; at least 3, 10, 20, 100 days). Forecast of the mean daily
  variance over the next h sessions f_h = c5 M5 + c21 M21 + c63 M63 + c252 M252 (all c >= 0), fitted per
  anchor h in {5, 21, 63} by minimising pooled QLIKE, mean(RV_h / f + log f), where RV_h = mean of the squared
  non-earnings close-to-close log returns over sessions t+1..t+h (>= 60% of h present). Training rows: every
  session from 2022-01-03 for the 134 universe names whose window t+1..t+h ends before Y-01-01 for scored
  year Y (walk-forward, annual). f for a row with hold H is linear in H between the anchors, flat outside
  (B1S's interpolation). sigma = sqrt(f).
- **E3 B1-YZS**: f_h = (1 - k_h) YZ63^2 + k_h YZ252^2 (YZ252: the same YZ formula over 252 sessions, >= 100
  days); k_h in [0, 1] (grid step 0.01) fitted by the same QLIKE on the same walk-forward training rows;
  interpolated in H as E2.
- Reference only, never chosen: **B1S-WF**, A10's B1S form (1 - k_h) t63^2 + k_h t252^2 (t252 >= 100 days)
  with k_h fitted walk-forward by the same QLIKE (A10's frozen k 0.34/0.40/0.49 are fits through 2025 and
  would be in-sample here).

Sample: section 6's framework. 2024-2025: exactly the name-origins of results/select_K1.csv (every 5th
session from 2024-01-02, exits on or before 2025-12-31; its H, beta and outcome; the outcome is recomputed
with evalp.realized and must match). 2023: origins every 5th session from 2023-01-03 with evalp.run's
eligibility (>= 250 sessions of history, >= 100 pool bars in the K1 fit through 2022-12-30 [the cached
ETF-panel fit], H >= 1 by evalp.horizon_for, finite origin close), beta = evalp.betas through 2022-12-30
(a non-finite beta -> 1.0, EX5), outcome by evalp.realized. A row enters only if B1 and every candidate
(and the reference) have a finite sigma; the dropped count is reported.

Engine for scoring: B1's law evaluated from one table P(target, stop, time | sigma, mu, H) built by Monte
Carlo with common random numbers (100,000 paths, seed default_rng([20261211, 311])), sigma on 90 log-spaced
points 0.003..0.25 per session, mu on a grid covering the sample, H = 1..63; linear interpolation in
log sigma and mu (clipped to the grid). Every model, B1 included, is read from the same table, so a
difference between models comes only from sigma. Check (reported, not a condition): the table's B1 against
the logged b1_* of select_K1.csv (mean absolute difference and the logged mean log score).

Metric: section 6's categorical log score over {target, stop, time}, probabilities floored at 1e-4 and
renormalised; per origin date the mean over names; the estimate is the mean over dates of the per-date mean
of (candidate - B1). Brier, coverage-free calibration and splits (year, t63/t252 >= 1.25, selloff-day
origins) are reported, not decisive.

Uncertainty: t by origin date (per-date means treated as independent), t by calendar month (the mean over
months of the monthly mean of the per-date differences, its SE across months), and section 6's moving-block
bootstrap over dates (block 13, 2,000 resamples, seed evalp.SEED). **t_decide = min(t_month, t_block13)**
(the coarser of the clusterings; holds overlap up to 63 sessions, so month alone is not independent).

Decision for each exit candidate (B1 stays P in every case; section 12 allows no exit replacement without a
prospective test):
- PASS -> logged as a non-promotion **challenger column** (wide file + scoreedge), only if all hold:
  (a) mean gain over dates > 0 with t_decide >= 2; (b) the mean gain is > 0 in 2023, 2024 and 2025 separately
  (origin year); (c) calibration in the large is not worse: |mean P(target) - freq(target)| and
  |mean P(stop) - freq(stop)| each at most B1's + 0.005 on the whole sample.
- If more than one passes, only the one with the largest mean gain is logged. It is also compared with
  B1S-WF (reported; logging a candidate that is below B1S-WF on the same rows is flagged in the report as
  adding little beside A10's B1S).
- PARTIAL (mean gain > 0 with t_decide >= 1 but a part fails): reported only, no column.
- Otherwise REJECTED.

## 2. Drops (ask 5)

Production drop engine = **K1**: P(next session's low <= S0 exp(-3 sigma_MAD)) from K1's filtered sigma and
standardised bar pool (70% own, 30% cross-name). Evaluated exactly (the pool expectation, the limit of
the Monte Carlo): P = 0.7 F_own(z*) + 0.3 F_xs(z*), F = the pool's empirical CDF of (z_gap + z_low),
z* = (-3 sigma_MAD - mu + K(sigma)) / sigma, K = the pool cumulant of simbatch (log E exp(sigma (z_gap +
z_close)) under the mixture). Check (reported): the exact K1 against the logged 4,000-path p_x3.

Candidates:
- **D1 K1-LR**: logit p' = a + b logit(p_K1) + c log(VIX/VIX3M) + d log(SPY sd63/sd252), p_K1 clipped to
  [1e-5, 1 - 1e-5]; VIX, VIX3M = FRED VIXCLS, VXVCLS on or before the origin; SPY sd = std (ddof 1) of SPY's
  close-to-close log returns over 63 and 252 sessions through the origin. Maximum likelihood (L2 penalty 1e-3
  on b, c, d). Walk-forward annual: the map for origins in year Y is fitted on every session (not every 5th)
  of the years 2023..Y-1 whose outcome session is before Y-01-01, with K1 from that year's walk-forward fit
  (2023: the cached ETF-panel fit through 2022-12-30), eligibility as the evaluation rows (>= 250 sessions,
  >= 100 pool bars, finite sigma_MAD, next session not an own-earnings reaction day).
- **D2 K1-HAR**: K1's pool and cumulant at sigma = sqrt(f), f = c1 v_t + c5 M5 + c21 M21 + c63 M63 + c252 M252
  (the range-based components of E2 plus the origin day's own v_t; c >= 0), fitted by pooled QLIKE against the
  next session's squared close-to-close log return (non-earnings next session), walk-forward annual on every
  session from 2022-01-03 whose next session is before Y-01-01 (134 names).
- Reported only, never chosen: D1 without the two state terms (a + b logit p_K1), to show what the state adds.

Sample: the 2024-2025 rows of results/select_K1.csv with finite x3 and sigma_MAD (A3's selection rows; x3
recomputed from bars and must match). 2023 has no prior K1 year to train D1, so it is training data only;
D2 is scored on the same 2024-2025 rows for a common sample.

Metric: binary log score (floor 1e-4), per-date mean, mean over dates of (candidate - K1). Same t's and
t_decide as section 1. Brier and calibration by decile reported.

Decision for each drop candidate:
- ADOPT (recommended to replace K1 as the drop list's model column from the first run after A11, K1 kept
  beside it in the wide file and scored as a challenger) only if: (a) mean gain > 0 with t_decide >= 2;
  (b) mean gain > 0 in 2024 and in 2025 separately; (c) |mean p - event rate| at most K1's + 0.002.
  If both pass, the larger mean gain.
- CHALLENGER (mean gain > 0 with t_decide >= 1, a part fails): logged as a challenger column only.
- Otherwise REJECTED.
Coverage is not defined for these categorical/binary forecasts; the calibration conditions replace it.

## 3. Part 3 and implementation

For each exit candidate that PASSes and each drop candidate adopted or logged: compute it on the logged
2026-12-11_pm inputs (B1's engine on P's own random numbers, as A10's b1_variants) and report the mean
model-minus-market target and stop gaps beside B1's, over the names with a published market. Nothing else
about 2026 is computed. Implementation for anything adopted or logged: functions in the production module
layout plus synthetic-data tests and identity tests that production columns are unchanged.

Corrections after this file is hashed go to RULE_ERRATA.md with a reason; this file is never edited.
