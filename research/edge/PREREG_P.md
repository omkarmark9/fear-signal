# Edge system: pre-registration of the real-world (P) model and its tests

Written 2026-12-11 (New York night of 12-10), before any 2024+ forecast of the candidates below was scored.
Nothing after 2026-11-27 is used to fit or select anything. The code that runs these tests is committed
with this file; any later change to it is an amendment (section 12).

## 1. What is being forecast

The owner's exit rule for a stock bought at S0 (the official close of the origin session t0; the first
simulated session is t0+1):

- **Target (A):** a GTC limit sell at 1.20 x S0. Filled on the first session whose high reaches it, at
  max(open, 1.20 x S0) (a gap-up fills at the open).
- **Stop (B):** the first close at or below 0.85 x S0; sold at that close (a market order ~3:55pm ET).
  Gaps through the stop are kept: the loss can exceed 15%.
- **Time exit (C):** sold at the close of the last session before the name's next earnings reaction
  (a report before the open on day E: the session before E; after the close on E: E itself; untimed: the
  session before E). With no report within 63 sessions, at the 63rd session. A target and a stop in the
  same session count as the target (the high comes before the 3:55pm sale).
- Outputs per name: P(A), P(B), P(C), E[R] (simple return at exit), E[R | B], P(R <= -25%), E[days held].

Not modelled in these tests: rule 19 (deferring a non-kill sale on a fear close). The live file flags
it. The secondary event for the drop list (section 9): **x >= 3** in model 1's definition, the next
session's low at least 3 robust sigmas below the prior close (ln(prev close / low) >= 3 sigma_MAD,
sigma_MAD = 1.4826 x the median |log return| over the prior 126 sessions, model 1's scale).

## 2. Data

- Daily OHLC, Yahoo, split-adjusted (auto_adjust=False; dividends not added back), 2021-01-04 ..
  2026-11-27 for this pre-registration. 2021 is only a burn-in for the variance filter; every
  likelihood, pool, beta and score uses 2022-01-03 onward.
- De-SPAC names start at their merger dates (OKLO 2024-05-10, SYM 2022-06-08, SMR 2022-05-03,
  AUR 2021-11-04, BBAI 2021-12-02).
- Earnings reaction sessions: Robinhood calendar rows (2021-12 .. 2026-11; timing am/pm; untimed rows
  mark both candidate sessions). Own-earnings reaction days are excluded from every likelihood and bar
  pool and are variance-neutral in the filter.
- Risk-free rate: FRED DTB3 (latest value on or before the origin).

## 3. The P model (fixed parts)

- **Bars.** Filtered historical simulation: each simulated session draws a standardized 4-vector
  (gap, ln(H/O), ln(L/O), ln(C/O)) / sigma_t from the name's own non-earnings pool (70%) or the pooled
  cross-name pool (30%; fixed a priori for tail robustness, not tuned).
- **Drift.** mu = r_f + beta_i x lambda with lambda = 5% a year (CAPM prior; no alpha); beta_i is the OLS
  beta on SPY over the fit window, shrunk to a N(1, 0.5^2) prior. The per-session log shift is set so that
  E[S_t+1 / S_t] = exp(mu / 252) exactly under the empirical bar distribution at that sigma.
- **Variance targeting.** Per-name long-run variance from the fit window (non-earnings days), shrunk 60
  sessions toward the cross-sectional median; dynamics parameters pooled across names (quasi-ML).

## 4. Candidates (exactly three)

| id | variance recursion | parameters |
|---|---|---|
| K1 | GJR-GARCH(1,1) on close-to-close returns | a, g, b |
| K2 | GARCH-X: realized measure rv = gap^2 + Rogers-Satchell, plus a leverage term | a, g, b |
| K3 | Component GARCH-X (Engle-Lee long-run component driven by rv / its mean ratio) | a, g, b, rho, phi |

Simplicity order K1 < K2 < K3.

## 5. Baselines

- **B1:** lognormal daily closes at the trailing 63-session close-to-close volatility, the same CAPM
  drift, intraday high from the Brownian-bridge maximum, no overnight gap. Same exit rule.
- **B2:** climatology: the 2022+ (fit-window) frequency of A/B/C by horizon bucket (1-5, 6-10, 11-20,
  21-40, 41-63 sessions), pooled across names.
- **B0 (market convention, used in section 8 and live):** driftless lognormal at an implied volatility.

## 6. Selection (2024-2025)

- Walk-forward annual fits: origins in year Y use a fit on 2022-01-03 .. the last session of Y-1
  (filter burn-in from 2021-01-04).
- Origins: every 5th session from 2024-01-02; a forecast is scored only if its exit session is on or
  before 2025-12-31. Eligible names: >= 250 sessions of history at the origin, >= 100 pool bars,
  horizon >= 1.
- 4,000 paths per name-origin; seeds fixed (numpy default_rng([20261211, YYYYMMDD])).
- Score: categorical log score over {A, B, C} (probabilities floored at 1e-4 and renormalized); Brier
  reported too. Per origin date the mean over names; then the mean over dates.
- Uncertainty: moving-block bootstrap over origin dates, block = 13 origins (65 sessions, the longest
  horizon), 2,000 resamples, of the per-date paired difference.
- **Rule:** choose the candidate with the highest mean log score, unless a simpler candidate is within
  one bootstrap SE of it, in which case the simplest such candidate.

## 7. Confirmation (2026, one shot)

- The selected candidate, fitted through 2025-12-31, on origins from 2026-01-02 (every 5th session)
  with exits on or before 2026-11-27. Compared with B1, B2 and the other candidates (reported, not
  re-selected).
- **Consequence (fixed now):** if its mean log score is below B1's with t <= -2 (same bootstrap),
  production P uses B1's volatility with K-bars switched off; otherwise production uses the selected
  candidate. Either way the result is published with calibration tables (reliability of P(A) and P(B)
  in deciles) and calibration-in-the-large (mean forecast vs frequency for A, B, C).
- Production fit: the selected candidate on 2022-01-03 .. 2026-11-27, 20,000 paths per name per run.

## 8. Historical evidence against implied-vol odds (not a promotion)

The owner's rule says a backtest alone does not promote; this section is evidence only.
- Underlyings with free implied-vol histories (CBOE index CSVs, model-free 30-day implied vol unless
  noted): SPY (VIX3M, 3-month; SPX index vol used for SPY), QQQ (VXN), AAPL (VXAPL), AMZN (VXAZN),
  GOOGL (VXGOG), IBM (VXIBM); SMH (VXSMH) from 2025-09-16 only.
- Origins: every session from 2023-01-03 with exits on or before 2026-11-27 (walk-forward annual fits of
  the selected candidate; ETFs enter the panel as names without earnings). Single names: only origins
  whose next earnings reaction is more than 30 calendar days away, so the 30-day vol excludes the print.
- Market odds B0_IV: driftless lognormal at sigma = index / 100, same exit rule and bar construction as B1.
- Statistics: per underlying and pooled, the mean paired log-score difference (P minus B0_IV) with a
  moving-block bootstrap (block 63 sessions); and the per-episode version of section 10's test over the
  episodes in 2023-2026. Reported as found, whatever the sign.

## 9. Drop list (ask 5)

- P: the production model's probability of x >= 3 at the next session (same paths).
- Q: the option-implied probability of the same event from the calibrated Q paths (front expiry; section
  11); flagged "approximate" because options price the expiry distribution, not one session's low.
  Exact companion: P vs Q of the close on the front pre-earnings expiry at or below S0 x (1 - 3 sigma_MAD
  x sqrt(n)), n = sessions to that expiry.
- Ranking: P - Q and log(P / Q). Gap list: P(exit return <= -20% | stopped) from section 1's paths.
- 2024-2025 and 2026 calibration of P(x >= 3) is reported with the confirmation (Brier and log score
  vs a trailing 250-session frequency per name).

## 10. Forward log, scoring and promotion

- Every run writes one file (one row per name or event: model probability, market probability, model
  version, inputs hash) before the outcome can be known, committed to git the same day.
- Outcomes are resolved by code from official closes and session highs. Scores: categorical log score
  and Brier for P, Q and B0 on every resolved forecast.
- **Selloff episodes (objective proxy, fixed now):** a selloff day is a session whose VIX close is at
  least 1.25 x its mean close over the prior 50 sessions; episodes are selloff days more than 5 sessions
  apart (the owner's spacing). On 2022-01-03 .. 2026-12-10 this gives 23 episodes and matches 10 of the
  owner's 12 listed selloffs within 10 days. The owner's own gauge-based count is reported beside it when
  his readings are available.
- **Promotion test (the owner's standing rule):** for each episode, the forecasts of the 3:15pm run on the
  episode's first day (the 6:12am run of the next session if the 3:15pm run is missing); d_e = mean over
  names of (log score P - log score Q). P may size trades only when n_e >= 12 resolved episodes, the mean
  of d_e > 0 with t >= 2, and t >= 2 also without the most influential episode. Until then every Kelly
  column is informational.
- Expected pace: ~4-5 proxy episodes a year, so promotion cannot happen before about 2029 unless selloffs
  are unusually frequent.

## 11. Market (Q) odds, live (not tested historically: no option history is used)

- Yahoo option chains (CBOE quotes are blocked from this container; Robinhood is the fallback);
  pre-earnings expiries only; OTM quotes with bid > 0, ask > bid; forward from put-call parity near the
  money; discount from DTB3; Black-76 implied vols recomputed from mids.
- The P engine's paths with a per-interval volatility scale (kappa) matched to each expiry's ATM
  straddle, then weighted Monte Carlo (minimum relative entropy; Avellaneda et al. 2001) to reprice every
  OTM quote within half its spread and each forward within 5 bp. Q odds are the weighted outcome
  frequencies. ESS and fit errors are reported per name; names whose fit misses by more than 1.5 half
  spreads on more than 10% of quotes are flagged.
- B0: the owner's current convention, driftless lognormal at the ATM implied vol interpolated to the
  horizon (total variance linear in sessions between pre-earnings expiries).
- Under Q the discounted price is a martingale, so E_Q[R] ~ carry x E[days held] for any stopping rule;
  for a stock position the expected-return gap P - Q is the assumed risk premium (beta x lambda), not
  mispricing. A probability gap is an edge for an option position, and risk information for a stock.

## 12. Amendments

Any change after this commit is an amendment: dated, with its reason, before the data it could affect
is scored. A failed confirmation is reported as failed; no variant is tried on the 2026 confirmation data.

**A1 (2026-12-11 ~02:10 UTC; no selection or confirmation score had been computed or seen).**
- *Horizon defect.* `evalp.horizon_for` skipped a report dated on the origin session itself, so an
  origin on the day of an after-close (or untimed) report was given the next quarter's horizon and its
  realized path ran through that report, against section 1's rule. Fixed: a report on the origin day
  counts unless it was before the open (its reaction is then already in the origin close); such origins
  get H = 0 and are not eligible. About 1% of name-origins; the same rows for every candidate and
  baseline.
- *Variance guard.* With K2's fit, a few simulated paths overflowed: after repeated extreme pool draws
  the simulated variance compounded without bound. The simulated variance (and K3's long-run component)
  is now capped at 50 x the name's long-run target. On the 2022-2024 fit window the filtered variance of
  real data never exceeds 49x its target (K2; 11x for K1), so the cap does not bind on paths like the
  observed history; it only stops the numerical explosion. Same cap for every candidate, live and in
  evaluation.
- *What was discarded.* The first selection run had finished K1 (written to `select_K1.csv`) and was
  inside K2 when the defects were found. That file was moved aside unopened
  (`results/discarded_unread/`, git-ignored) and every candidate is re-run with the fixes.
- *Execution only.* The three candidates now run as separate processes (`evalrun select1`), then
  `evalrun selectsum` applies section 6's rule unchanged; seeds and results are identical to one process.
  B1 is reported beside the candidates (not part of the rule).

**A2 (2026-12-11 ~02:35 UTC; after the confirmation read; before any x >= 3 score, section 8 statistic or
live forecast has been computed).**
- *Selection and confirmation, as read.* Selection (2024-2025, 99 dates): K1 -0.73939, K2 -0.73882,
  K3 -0.74033; K2 best but K1 within one SE (K1 - K2 = -0.00057, SE 0.0017), so section 6's rule chose
  K1. Confirmation (2026, 45 dates, 5,433 forecasts): K1 -0.91182, B1 -0.88651; K1 - B1 = -0.0253,
  SE 0.0088, t = -2.88. K1 under-forecast both the target (mean 0.241 vs frequency 0.301) and the stop
  (0.260 vs 0.334) in 2026 (results/confirm_summary_K1.json).
- *Consequence applied as fixed in section 7.* Production P for the exit event (asks 1 and the SMH call)
  is **B1**: lognormal daily closes at the trailing 63-session close-to-close volatility (own-earnings
  days excluded), the CAPM drift of section 3 (beta from the 2022-01-03 .. 2026-11-27 window), intraday
  high from the Brownian-bridge maximum, no overnight gap. No variant is tried on the 2026 data.
- *K1 as a challenger (informational only).* K1 fitted on 2022-01-03 .. 2026-11-27 (SMH, SPY and QQQ
  in the panel as names without earnings) runs beside B1 in every live file (columns k1_*), logged and
  scored the same way. It cannot replace B1 or size anything without a later amendment written before
  the data it would be judged on.
- *Drop event (section 9), rule fixed before any x >= 3 score is computed.* Section 7's consequence was
  written for the exit event; B1 has Gaussian tails and no overnight gap, so its next-session P(x >= 3)
  is not assumed adequate. The drop list's P engine is chosen among three candidates by section 6's rule
  on the 2024-2025 selection rows (the name-origins of select_K1.csv): **F250**, the name's x >= 3
  frequency over its prior 250 non-earnings sessions, (k + 0.5) / (n + 1); **B1**, the closed-form
  bridge-minimum probability at B1's daily volatility and drift; **K1**, the selected candidate's
  simulated next-session low. Score: per-date mean binary log score (probabilities floored at 1e-4),
  then the mean over dates; moving-block bootstrap SE (13 origins); simplicity order F250 < B1 < K1; the
  simplest candidate within one SE of the best is chosen. The 2026 rows are then reported for all three
  and not used to choose. Model 1's F2 per-name probability is shown beside it for context only (its
  development overlapped 2024-2025).
- *Market odds engine (section 11) replaced before any live forecast.* Terminal reweighting (weighted
  Monte Carlo) breaks the martingale property between expiries, which biases every stopped quantity: on
  the 2026-12-10 test chains, AAPL's stopped E_Q[R] came out +1.84% against the carry-implied +0.88%
  (+0.98% for the same paths unweighted), weighted intermediate means drifted (+0.23% at 30 sessions),
  and NVDA's fit did not converge (largest error 50.8 half-spreads, ESS 0.45). Q is now a risk-neutral
  filtered historical simulation (Barone-Adesi, Engle and Mancini 2008; exponential tilt as in Esscher
  1932 / Christoffersen, Heston and Jacobs 2013): K1's dynamics and bar pools; the volatility scaled by
  kappa_k on each pre-event expiry interval, fixed so the simulated ATM straddle matches the market's at
  each such expiry; each session's bar drawn from the name's bar distribution tilted by
  exp(theta1 rho + theta2 |rho|) (rho = the bar's standardized close-to-close return), with the log
  shift reset under the tilted distribution so that E_Q[S_t+1 / S_t] = exp(implied carry per session)
  exactly. theta is fitted per name to every cleaned OTM quote of the pre-event expiries within 2.5 ATM
  standard deviations, in implied-vol points weighted by each quote's half spread (Levenberg-Marquardt on
  common random numbers, kappa re-fixed after each step; |theta1| <= 1, -0.4 <= theta2 <= 0.6). Every
  simulated price is a martingale after carry at every session, so any stopped position has E_Q[R] =
  carry x E_Q[days held] up to Monte Carlo error; the run file reports that check and the smile's
  implied-vol RMSE per name. The kappa-only (untilted) odds are kept as a diagnostic column.
- *Live data rules.* Expiries are usable from 2 sessions out (was 3), so names reporting within a week
  get market odds. When no next report date is listed, it is estimated as the same fiscal quarter's
  report date a year earlier plus 364 days, moved 7 days earlier (the hold ends before the likely date),
  flagged date_estimated.
- *Section 8 evidence* is reported for B1 (production) and K1 (selected) against B0_IV.

**A3 (2026-12-11 ~02:50 UTC; before any live forecast is logged; development runs on archived 2026-12-10
chains only).**
- *Drop engine, as read under A2's rule* (results/x3_engine.json): on the 2024-2025 selection rows (event
  rate 2.7%) mean log scores were K1 -0.1141, F250 -0.1245, B1 -0.1298; K1 - F250 = +0.0104 (SE 0.0042,
  t 2.48), so **K1** is the drop list's P engine. Reported 2026 (rate 3.5%): K1 -0.1490, F250 -0.1511, B1
  -0.1593 (K1 - F250 t 0.93; K1 - B1 t 2.44).
- *Market odds engine as implemented.* A2's exponential tilt of the bar distribution could not produce the
  market's skew: on AAPL's 2026-12-10 quotes the implied-vol RMSE was 4.4 points with the kappas alone and
  3.4 with the tilt (the model smile stayed nearly symmetric: 30% vs the market's 36% at 20% below the
  forward), and its optimizer did not converge reliably. The tilt is replaced, before any live forecast, by
  a **leverage function** (local-stochastic volatility): each session's volatility is K1's GARCH volatility
  x kappa_k x L, L = exp(a x + b x^2) clipped to [0.2, 5], x the path's log price relative to its forward;
  the log shift is computed at the full volatility, so prices remain martingales after carry. Per name,
  (log kappa_1..m, a, b) are fitted jointly by Levenberg-Marquardt (8 iterations, forward differences on
  common random numbers) to every OTM quote within 2.5 ATM standard deviations, in implied-vol errors
  divided by each quote's half spread (floor 0.5 points), starting from the straddle-matched kappas; bounds
  a in [-8, 3], b in [-5, 40], kappa in [0.2, 5]. On the same chains the RMSE fell to 1.2-1.4 points for
  AAPL (z_rms 1.5 half spreads), 2.2-2.8 for MU, 2.0 for NVDA, 2.3 for SMH, with the stopped-position
  martingale check within 2 Monte Carlo SE. The run file reports, per name, the RMSE, the RMS error in half
  spreads, the share of quotes within their half spread, the martingale check and the kappa-only odds;
  names with an RMS error above 3 half spreads are flagged q_smile_fit_poor. Per-quote fits are archived
  (data/raw/edge/qfit/).

**A4 (2026-12-11 ~03:50 UTC; before any live forecast is logged; development runs on archived 2026-12-10
chains only).**
- *Section 8 evidence, as read once* (results/evalb_summary.json; 941 dates, 4,511 forecasts; SPY, QQQ,
  AAPL, AMZN, GOOGL, IBM from 2023, SMH from 2025-09-16; implied-vol odds B0_IV = driftless lognormal at
  the volatility index's level, one vol and no smile). Pooled mean log-score difference against B0_IV:
  B1 -0.049 (SE 0.055, t -0.89), K1 -0.046 (SE 0.031, t -1.48): neither beats the implied-vol odds on
  ordinary days. Calibration in the large (realized target / stop / time 0.111 / 0.061 / 0.828): B1
  0.102 / 0.089 / 0.809, K1 0.128 / 0.126 / 0.746, B0_IV 0.104 / 0.144 / 0.752 (implied-vol odds forecast
  2.4 times too many stops). Selloff episodes (section 10's definition; 13 episodes): B1 - B0_IV mean
  +0.078 per forecast, 10 of 13 positive, t 1.58 (4.42 without the most influential episode, 2025-03-03 at
  -0.433); K1 - B0_IV +0.004 (t 0.10). This would not meet section 10's bar (t < 2), it is historical
  and against a one-vol approximation of the market, and it promotes nothing.
- *Q engine numerics.* (i) Per-segment drift correction: the gap carries the carry minus the gap's own
  cumulant and the whole intraday bar is shifted by minus the intraday cumulant, so the open is a
  martingale given the previous close and the close is a martingale given the open (A3 corrected the sum
  only, leaving an intraday drift that a target filled intraday inherited). On the 12 names with the
  largest stopped-martingale errors in the 135-name dry run (40,000 paths) the mean absolute error fell
  from 0.0037 to 0.0027. (ii) The rest (e.g. ARM -0.006, CRNC -0.007 at 40,000 paths) comes from the
  empirical bars themselves: on days a trending name touches +20% it tends to close above it, which a
  continuous martingale path would not do. Under P that is the real cost of a limit sale; under Q it is an
  inconsistency. Q's target, stop and time odds, E[R], P(R <= -25%), E[days] and the two drop-list
  probabilities are therefore estimated with the control variate y = discounted stopped value - 1 (mean 0
  under Q): mean(f) - beta mean(y), beta = cov(f, y) / var(y); the three exit odds are clipped to [0, 1]
  and renormalized. Quantiles, conditional means and the Kelly columns stay raw. The raw martingale error
  stays in the file as a diagnostic. (iii) Each name's calibration uses its own random numbers (seeded by
  the name), so its market odds no longer depend on which names share its batch (AAPL's fitted b was
  -5.0 in one batch and -0.7 in another on the same chains), and weak Gaussian priors a ~ N(0, 3^2),
  b ~ N(0, 10^2) enter the fit as two extra residuals (one half spread per prior sd); they only matter
  where the quotes leave (a, b) flat.
- *Gate.* The market column, and the owner's B0 column computed from the same chain, are withheld (blank;
  the row is excluded from the P - Q score) when the smile fit's RMS error exceeds 3 half spreads, the
  option-implied spot differs from the quote by more than 3%, fewer than 6 quotes are usable, or the
  implied-vol RMSE exceeds 15 points; flag q_suppressed:<reasons>. In the after-hours dry run this
  withheld 8 of 124 names (BABA, MOD, VECO, SITM, TSEM, SERV, CRNC, KLIC); MOD's chain implied a spot 28%
  below the quote and gave a 0.1% target probability against B1's 48%, a spurious "edge".
- *Runs.* Two runs per NYSE session: am (after model 1's 06:12 ET pre-open run; inputs are the prior
  close and the option quotes as of that close) and pm (started ~14:58 ET on live quotes, which can lag
  by up to about 15 minutes on Yahoo; it lands by ~15:12 ET, before the 15:25 decision). The pm run is the one
  section 10 scores for an episode's first day. ENGINE edge-live-1.2.

**A5 (2026-12-11 ~04:15 UTC; before any live forecast is logged).**
- *Ask 2 (pressure points)* joins the run file as section `pressure` (research/edge/PRESSURE.md, code
  pressure.py, ENGINE pressure-1.0). Its models were chosen by the rolling-origin tests of pressval.py,
  which use fits, pools and outcomes on or before 2026-11-27 only (results/pressure_validation.json):
  - yields and HY OAS: a random walk at the trailing-63 RMS change with bootstrapped standardized changes;
  - VIX/VIX3M: AR(1)-GARCH(1,1) filtered historical simulation, with the kernel analog logged as the
    challenger;
  - C9's SPY leg: K1, with B1 as the challenger. B1 stays the exits' P. For SPY closes a fraction of a
    sigma below the origin close, the GARCH family beat B1 at 1, 5 and 21 sessions (t -2.0 to -4.5,
    1,246 origins 2012-2026), because B1's lognormal overstates small dips and understates large ones;
  - credit events 1, 2 and 4: stated hazards, scored from an event log that needs a recorded news check
    covering the window (outputs/edge/pressure_events.csv, pressure_checks.csv).
  Pressure rows are scored with the binary log score and Brier score (pressres.py, scoreedge.py). The
  promotion tracker runs on them too, labelled informational: sizing follows the exits' tracker (section
  10).
- *One file per run.* research/edge/edgerun.py runs the parts in parallel. Its parts are the exits and
  drop list (live.py; its own file is kept as <run>.exits.csv), pressure, supply (ask 4) and events (ask 3,
  after live, reusing live's chains). It writes their union to outputs/edge/runs/<origin>_<am|pm>.csv,
  with a run manifest (<run>.run.json) recording each part's status, rows and sha256. The scorer reads
  only these combined files. Asks 3 and 4 enter the file from the first run after their code is committed
  with its own validation; until then their parts are not run.
- *Timing.* The am run starts about 06:35 ET (after model 1's 06:12 run). The pm run starts about 14:53 ET
  so that it lands by about 15:10 ET (the dry run of the exits took 11 minutes). Deadlines: a part still
  running at 09:25 (am) or 15:50 (pm) is stopped and left out, so that every logged forecast precedes its
  window: the am window opens at 09:30, and the pm forecast is scored from the origin's own close.

**A6 (2026-12-11 ~07:30 UTC; before any events or supply forecast is logged).**
- *Ask 3 (scheduled events)* joins the run file as rows `events.*` (research/edge/EVENTS.md, code events.py,
  ENGINE edge-events-1.3). For each earnings report or company event inside a hold window: the move's
  5/25/50/75/95% range (a mixture of the name's own and the universe's standardized reactions with prior
  strength k = 60, non-event days bootstrapped at the GJR persistence) beside the option-implied range (SVI
  smile with the wing slope capped at 1.9, below Lee's bound of 2; quantiles only inside the quoted strikes;
  smiles with negative density, zeroed or one-sided quotes are not used) and the ATM straddle; the chance of
  beating consensus (beta-binomial base rate on 2,474 reports); and the owner's thresholds (MU's FQ2 revenue
  guide above $61.5B; TGTX's Q4 U.S. BRIUMVI above $265M), mapped leg by leg (whisper legs print n/a until a
  whisper exists). Validation (results/events_validation.json; 1,576 reactions 2024-01 to 2026-11; the model
  was chosen on 2024-2025 by mean log score; fits on data to 2026-11-27): in 2026 the k60 mixture beat the
  normal baseline by +0.109 nats per reaction (t 2.28, clustered by date), the pooled model by +0.012
  (t 2.21) and the name-only model by +0.027 (t 2.05); over all years +0.087 (t 2.60). Reaction-day 90%
  coverage 0.85 / 0.95 / 0.92 and 50% coverage 0.36 / 0.57 / 0.53 in 2024 / 2025 / 2026. 2026 is not a
  clean holdout (it was seen while building); the forward record is the test. No option history exists, so
  the model-vs-market comparison of moves starts with the first logged run.
- *Ask 4 (supply chain)* joins as rows `supply_*` (SUPPLY.md, supply.py, ENGINE edge-supply-1.0, sha256
  e12a058e...): TrendForce DRAM/NAND contract-price prints (card C2 and the NAND kill), Silicon Data and
  Ornn GPU rental indices (card C10), Korea chip exports, TSMC and Taiwan server-maker monthly sales, and
  big-tech capex, each with its rolling-origin interval coverage in results/supply_validation.json, whose
  recorded code hash must equal supply.py's. Out-of-sample 90% coverage: TrendForce next print 0.75
  (n 12) and realized 0.56 (n 9); Ornn H100 0.84 (n 132); Korea semis 10-day 0.91 (n 11) and 20-day 0.80;
  TSMC month 0.80 to 0.92 by error type (n 25); Quanta 0.89 (n 70); capex pooled 0.93, the guide
  procedure 0.75 (n 8). Procedures below 0.85 are flagged `undercovered_cov90` in their rows.
- *Information time.* events receives the origin t0 (its base session). supply receives the New York date of
  the run as its information date, so its point-in-time filters keep what was public by the run (an am run
  is made the morning after t0, after the Asian releases); a forecast whose release is already out when the
  run is made is not written.
- *Markets.* Option-implied quantiles and straddles for moves; Polymarket or Kalshi where a contract
  matches the event. A prediction-market value is the midpoint only when both sides are quoted, the spread
  is at most 0.10 and (Polymarket) liquidity is at least $500; otherwise the market column is blank and the
  book stays in the row. The last trade is never used. A row without a market is scored for calibration
  only.
- *Scoring.* Binary rows: log score and Brier, model and market. Quantile rows: pinball loss summed over the
  five quantiles, and 50% and 90% interval coverage, model and option-implied. Probabilities of undecided
  events are published within [0.02, 0.98] (the raw value is kept in the row). Rows flagged `no_score`
  (observed records, provisional prints, fragile or stale-guide numbers, date-unconfirmed reports) are
  never scored, and the reason is in the row. Every scored row names its resolution date (exit_day), source
  and tie rule (`resolves:`); a row whose exit date is an estimate (`exit_est`) is scored at the actual
  publication date, and a row logged after that date is void.
- *Promotion.* The standing rule sizes trades from the exits' tracker (section 10). Asks 3 and 4 are
  informational for sizing: their record is scored and reported per independent cluster (events: the
  reaction week; supply: the release), and they size nothing unless the owner extends the rule to them. The
  proposed extension, not in force: at least 12 independent clusters with the model's mean score above the
  market's at t >= 2, also without the most influential cluster.
- *Known limits at entry* (EVENTS.md section 8, SUPPLY.md section 6): the model's move ranges are wider than
  the options' in most valid smiles, mostly in the right tail; the market's 5% quantile is often below the
  lowest quoted strike and then blank; revenue-beat odds rest on a base rate (only ORCL has a name history)
  and disagree strongly with Kalshi's ORCL ladder, flagged `low_confidence`; MU's guide model rests on 10
  pairs from one up-cycle; TGTX on 4 target beats; whisper numbers are not available; event-day and window
  moves are not separated on the market side; TrendForce has 9-12 quarters and Korea 15-16 errors; the
  Ornn-vs-Polymarket gaps (up to 0.26) may be model error; HBM prices and street consensus for TSMC, Korea
  and capex are not modelled.

**A7 (2026-12-11 ~07:30 UTC; before any live forecast is logged). Market data plumbing.**
- *Closing quotes for the am run.* Yahoo blanks option bids and asks overnight (seen between about 23:05 and
  00:52 ET), so an am run cannot price from live quotes. A snapshot job (research/edge/snapshot.py), run on
  each session day after 16:30 ET, archives the chains every part will ask for (the exits' planned expiries
  and the first expiry after each event reaction) to data/raw/edge/chains/<t0>_close/, with a completion
  record. The am run replays that archive (live --replay, events --chains) when the record says it was
  taken on t0 after 16:15 with bids for at least 80% of names; otherwise it fetches live and the manifest
  says so (`chains_source`). Options do not trade between the close and the next open, so a chain fetched
  in that interval holds t0's closing quotes or blanked ones; blanked chains are gated out
  (`chain_quotes_zeroed`). For the first am run (origin 2026-12-10) the snapshot was assembled after the
  fact from chains fetched on the evening of 2026-12-10 (21:48 to 23:11 ET) by development runs; its
  completion record names the source archives and the assembly time, and the files are copied unchanged.
- *Rate limits.* yfinance 1.8 stores a rate-limited crumb response ("Too Many Requests") as the crumb and
  reuses it, after which every options request in the process returns an empty list. chains.py now discards
  such a crumb and treats an empty expiry list as a rate limit to retry with backoff. Each run manifest
  records market coverage (exits with a market target, events with a straddle, supply rows with a market)
  so that a degraded run is visible; a degraded record run may be rerun before its deadline.
- *User agents.* All Yahoo option and consensus data come through the yfinance library with its default
  session (which yfinance 1.8 builds with curl_cffi's Chrome impersonation), as in every earlier part of this
  project; a plain-agent session was refused by Yahoo (HTTP 429) in every probe on 2026-12-11. The Nasdaq
  earnings calendar (livedata.py, unchanged) is sent "Mozilla/5.0 (research-script)", the only agent it
  answered. Every other direct request (Kalshi, Polymarket, FRED, SEC, TrendForce, KCS and other public
  pages) sends "research-script contact@example.org".

**A8 (2026-12-11 ~07:15 UTC; before any events or supply outcome is known). Scoring of asks 3 and 4.**
- research/edge/scorex.py implements A6's scoring and is called by scoreedge.py. events.move rows resolve from
  official closes: R = close(exit_day) / close(t_b) - 1, with t_b and exit_day read from the row's `resolves:`
  clause. Every other scored row resolves from outputs/edge/outcomes.csv, an append-only log of published numbers
  (quantity lines: key, quantity, value) and settled events (event lines: key, event, y), each with its New York
  publication time and its source; a correction is a later line for the same item.
- Quantile rows and simple threshold rows resolve from quantity lines, with each row's stated tie rule (gt, above,
  lt, below: equality resolves No; ge, le: Yes). Joint, path, beat-vs-consensus, kill-test and contract rows need
  event lines. A row logged after its outcome's publication time is void; a publication recorded as a date only
  counts from 00:00 New York time on that date.
- Scores: binary log score (probabilities floored at 1e-4) and Brier score; pinball loss per quantile; squared error
  of |R| for E_absR and straddle_move; 50% and 90% interval coverage per forecast; each for model and market.
  Summary statistics average within independent clusters (events: the report's ISO week; supply: the section and
  the publication date) and test model minus market across clusters, with t and t without the most influential
  cluster. A6's proposed sizing extension is evaluated per kind and labelled informational.
- Outcomes are recorded by the pre-open routine from the sources the rows name (`python -m research.edge.scorex
  --due` lists the items due); recording an outcome never changes a logged forecast.

**A9 (2026-12-11 ~08:30 UTC; before the first record run and before any outcome). Fixes from an independent
review of the record path.** Two reviewers (point in time and record integrity; like-for-like model vs market),
each followed by a refuter, read the code at b1fbb4b and the 2026-12-10 rehearsal files; no outcome was looked at.
They confirmed eleven defects, all fixed here. A second pair of reviewers, each followed by a refuter, then read
the fixes and the rehearsal (2026-12-10_am_a9r1) and confirmed eleven more defects in or around them (merged below
into seven items, marked *round 2*), and a third check of those fixes confirmed three more about SPY's dividend
and bars (*round 3*); all are fixed here before the first record run. Engines: edge-live-1.3,
edge-events-1.4, pressure-1.1 (supply unchanged); no fitted parameter changes.
- *Market (Q) gate, every chosen expiry (high).* A4's gate checked only the front pre-event expiry's parity spot,
  but Q's carry comes from the last chosen expiry's forward and every chosen expiry's quotes enter the fit. On
  2026-12-10 ZS's 2027-01-08 quotes were stale (parity spot +13.6%; last trades 12-01 to 12-04), giving a 47%
  annual carry, a market stop probability of 0.28 against P's 0.50 (the largest gap of 114 names) and the only
  market half-Kelly at the 0.5 cap. Q (and the owner column from the same chain) is now also withheld when any
  later chosen pre-event expiry's parity spot F x D is more than 3% from S0 (`q_suppressed:forward`, the same 3% as
  `spot`), or when the ATM-straddle match error after the kappa fixed point exceeds 10% (`straddle_fit`: a calendar
  inversion the engine cannot fit). The 10% was set after seeing the rehearsal's distribution of that error
  (median 1.7%; largest otherwise published 5.3%; ZS 34%). Rehearsal effect: ZS and VRT (01-08 at +5.3%) withheld,
  12 of 124 names in all.
- *Q starts at S0 (medium).* Q's paths started at the option-implied spot S_impl (the front expiry's F x D) with
  the barriers at 1.20 S0 and 0.85 S0, so any parity offset under the 3% gate acted as a jump at t = 0: q_e_ret
  equalled (S_impl/S0) exp(carry x days) - 1 (correlation with the offset 0.9999), and the one-session drop
  threshold moved by the offset (AI: 1.81 front sd below S0, 2.19 below S_impl). In the close snapshot the offset
  is quote noise (the underlying's quote equals S0 at 16:00:0x for 132 of 135 names; median offset +0.18%, positive
  for 98 of 124). Q now starts at S0 and keeps the calibrated smile in moneyness (sticky moneyness): S_impl only
  gates and is reported, and E_Q[R] is the carry over the days held, as section 11 and A2 state (rehearsal:
  |q_e_ret - (exp(carry x E[days]) - 1)| at most 1.2e-4, from up to 2.1e-2). The smile-only front number (`other`
  on front_close_le_level) is read at the same moneyness (strike = level x S_impl). Unchanged on purpose: the SMH
  call rows start P and Q at S_impl (the call's entry ask is quoted against it), the SPY/C9 rows price absolute
  levels in the option market's own frame, and the event market side measures returns from the base close in the
  absolute frame (EVENTS.md 3.4), now inside a 3% gate. Rehearsal effect on the 112 names published in both runs:
  market target -0.0075 on average (largest 0.056), mean P - Q target gap +0.050 (was +0.043); the drop list's
  top 10 by log ratio lost INOD, AI and NVTS and gained GFS, TSLA and AMD.
- *B0 is the owner's convention (low).* Sections 5 and 11 describe B0 as a driftless lognormal at the ATM implied
  vol interpolated between pre-earnings expiries. Since A3 the code has replicated the owner's actual convention
  instead: GBM with r = 4.5% at the mean call/put implied vol at the listed strike nearest spot, on the listed
  expiry nearest the exit day, which for many names lies after the earnings reaction (45 names in the 12-10
  rehearsal). This amendment adopts the implemented convention as B0's definition (B0 is a reported benchmark,
  outside the promotion rule) and adds `b0_post_event` to the run file's flags where that expiry is after the
  reaction.
- *Smile number withheld with Q (low).* The drop rows' smile-only `other` number comes from the same chain as Q
  but was published when Q was withheld (e.g. SITM 0.673 against a model 0.004); it is now withheld with Q.
- *Released reports (medium).* An am run kept a report dated its base session t_b, which is out before 06:35
  (after t_b's close, or before its open with the reaction on t_b): such events got horizon 0 and inputs fetched
  after the release (the 12-15 am run would have logged ORCL's 12-14 report, the 12-18 am run MU's 12-17 owner
  thresholds). An am run's event window now starts the session after t_b; a pm run keeps an after-close or untimed
  report dated its own day and drops one released before that day's open. TGTX's prelim and the listed company
  items follow the same rule, and the snapshot job (same calendar code) no longer archives chains for them.
- *Official bars for scoring (medium).* The scorer read the name-sorted last bar file, and daily_<D>_pm sorts after
  daily_<D>_am, so every pass between D's pm run and the next pm run scored session D from the 14:53 bar (false or
  missed stops, x3 drops after 14:53 missed, time exits at the 14:53 price). Bar files are now ranked by
  information time (daily_<D>_am, written the next morning with D's official bar, outranks daily_<D>_pm), a pm
  file's origin row (the session so far) is dropped, and nothing after the last completed session (16:30 rule) is
  used. A forecast whose outcome needs a newer session waits.
- *Refresh base (medium).* The am run's bar refresh started from the previous pm file; for a name whose download
  failed, the 14:53 bar silently stood as its official close (S0). Every run's refresh base (live, and pressure's
  SPY bars) is now the newest record bar file by information time, cut to complete sessions before the origin, so
  the origin's bar always comes from the run's own download and a failure shows as a missing origin bar (no
  forecast for that name; a panel without the origin stops the run). The pressure gauge cache (pressdata.yahoo)
  was rewritten even when its refresh downloaded nothing, resetting its 3-hour freshness clock, and could keep a pm
  run's partial bars; it is now rewritten only when something was downloaded, and rows cached while their session
  was in progress are dropped and re-downloaded once that session has closed.
- *Tagged runs (low).* Development runs wrote the record's untagged bar names (daily_<t0>_<run>,
  spy_bars_<t0>_<run>), which record runs read. Tagged runs now write <name>_<tag>.parquet, the events part reads
  the tagged file in a tagged run (edgerun passes --tag), and record runs and the scorer read untagged files only.
  The 12-10 rehearsal allparts3 wrote daily_20261210_am.parquet before this fix; the first record run (origin
  12-10) uses only its rows before 12-10 as the refresh base and then replaces it.
- *SPY chains in the am run (low).* The am run replayed the evening snapshot for live and events only; pressure
  fetched SPY's chains live at 06:35, when Yahoo's quotes are blank, so the C9/SPY market column was always blank
  in am runs while run.json reported a close snapshot. The snapshot now also archives SPY's 21-session plan,
  edgerun passes the snapshot to pressure, and run.json records each part's chain source. The snapshot assembled
  for origin 12-10 holds no SPY chain, so the first record run's C9/SPY market values are blank
  (`q_error:not_in_replay`); the 18:25 snapshot of 12-11 is the first with SPY.
- *Event market side, spot gate (low).* The event market side flagged a parity spot more than 3% from the base
  close (`spot_mismatch`) but still published its quantiles, E|R| and straddle (TSEM: its 12-18 parity spot was
  the 12-09 close; SDGR); they are now withheld, as the exits withhold Q.
- *Drop rows (low).* Drop rows carried the exit rule's exit day. They now carry the session they resolve on
  (x3_next_session: the next session; front_close_le_level: the front expiry) and a `detail` with the threshold
  relative to the origin's official close as the scorer applies it. The live manifest records the wide file's
  SHA-256, since the scorer reads sig_mad and the front level from it.
- *Round 2, Q's carry in one frame (medium).* With Q starting at S0, the carry log(F_last / S_impl) / n_last still
  mixed frames when the last chosen expiry had no parity forward: chains.py then sets F = spot / D (flag
  `forward_from_rate`), which is in the quote's frame, while S_impl is the front expiry's parity spot, so the
  parity offset came back as drift of the opposite sign (35 of 112 published names in the rehearsal; AI: offset
  +2.1%, carry -14%/yr, market stop 0.504 against P's 0.458). The carry is now log(F_last / (F_front D_front)) /
  n_last only when both the front and the last expiry have parity forwards (a common offset cancels), and the rate
  carry -log(D_last) / n_last otherwise (`q_carry_src` = parity or rate in the wide file). The SMH call rows and
  pressure's SPY Q use the same rule (SPY's dividend: round 3 below).
  Rehearsal 2026-12-10_am_a9r2: 42 of the 124 names with a market column take the rate carry; for them
  |q_e_ret - (exp(r_f x E[days] / 252) - 1)| averages 0.0002 (was 0.0029; largest 0.0004, was 0.031); parity-carry
  names and every P number are unchanged; AI's market stop probability is 0.470 (was 0.504; P 0.458).
- *Round 2, TGTX bars (medium).* live.py downloaded the names, SMH, SPY and QQQ only; TGTX's bars came from the
  refresh base, so once the base was cut before the origin (above) TGTX never had an origin bar: its event move
  rows had a blank model value, and no record bar file would ever hold the closes that resolve them. TGTX is now
  downloaded with the names (it is not in the fit and is never an exit row); in the a9r2 rehearsal its January rows
  have model values again. The missing-origin-bar list now covers only the tickers a run downloads (it listed 20
  tickers that no run downloads) and is logged in full.
- *Round 2, origin bars from 5-minute data (low).* refresh_daily drops a downloaded row with a missing close
  (Yahoo's evening defect) before fill_origin_close looks for one, so the 5-minute repair never ran; with the base
  cut before the origin such a name had no origin bar. Every run (and pressure's SPY bars) now fills a downloaded
  ticker with no origin row from that session's 5-minute bars (`close_from_intraday`); a name the 5-minute data
  cannot fill stays without an origin bar.
- *Round 2, a SPY failure drops only SPY and C9 (low).* A SPY panel without the origin raised outside spy_block's
  error handling and stopped the whole pressure part (every ask-2 row). It is now caught: the SPY and C9 rows are
  left out, the part's flags say `spy_error:...`, and the other rows are written. A SPY row whose market column
  failed now names the reason (`q_error:<reason>`, e.g. `q_error:not_in_replay`), and run.json's chain source for
  pressure says when the SPY market column was not priced from the named chains.
- *Round 2, atomic bar files (low).* edgerun starts live and pressure together, and pressure's refresh base is the
  newest record bar file, which in an am run can be the file live is writing. Bar files are now written under a
  temporary name and renamed, so a reader sees a complete file.
- *Round 2, event window (low).* The am window start (the first open day) dropped an estimated report date that
  `estimate_next_report` had floored onto a day with no session (t0 + 1 calendar day after a Friday or before a
  holiday) although the neighbouring runs kept it; such a date now stays in the window. The am run also leaves out a
  pre-market report dated the first open day: these are often released before 06:35, and the previous session's pm
  run logged them before the release (untimed reports stay; the scorer voids a binary row logged after its outcome).
- *Round 2, labels (low).* Spot-gated event rows now give the reason in their note ("market blank: parity spot more
  than 3% from the base close (spot_mismatch)"), and the rehearsal count above is 112 names, not 110.
- *Round 3, SPY's dividend around the ex-date (medium).* SPY_DIV (ex 2026-12-18, $1.85) was applied without asking
  where the ex-date lies: (i) when the front chosen expiry is on or after the ex-date (origins 12-16 and 12-17), its
  parity spot F0 x D0 is already ex-dividend and the parity carry holds no dividend, yet the drift added the
  dividend back and the ex-date drop removed it again (Q closes about 0.25% low at h = 1); (ii) from origin 12-18 on,
  S0 is ex-dividend, but the dividend was dropped again from every P (B1, K1) and Q close (about -0.26% at every
  horizon) until the constant changed. Q now starts at the cum-dividend spot (S_impl, or S_impl + amount when the
  front forward holds the dividend), adds the dividend back to the drift only for a parity carry from a front
  without it to a last expiry with it, and drops it on the ex-date; nothing is dropped or added once the ex-date is
  on or before t0 (pressure.spy_div_plan, div_k_ex). A test checks E_Q[close] against dividend-consistent forwards
  for six front/last placements (parity and rate forwards) and the no-drop rule after the ex-date. On the archived
  12-10 22:41 SPY chains the Q paths' control variate averages -0.00005 (se 0.0005) with the drop applied once.
  The row detail now says whether the ex-dividend date was applied, and to which columns.
- *Round 3, SPY's 5-minute origin bar is flagged (low).* pressure's SPY bars discarded the list of names filled from
  5-minute bars, so a SPY origin bar taken from them left no trace; the SPY block's flags now hold
  `close_from_intraday` and the SPY, C9 and touch rows carry `spy_close_from_intraday`.

**A10 (2026-12-11; its content fixed by the review of the first record run, finished before the 2026-12-11 close, and implemented on a pre-outcome copy of the data; on outcomes, see below).**
Four reviewers (record integrity; exits and the drop list; scheduled events; pressure points and supply), each
followed by a verifier, read the first record run (2026-12-10_am) and the code at 70f4dbe; where a verifier changed
a reviewer's correction, the verifier's version is the one adopted, and the implementation was checked on both
logged runs (2026-12-10_am, 2026-12-11_pm). Every number below that bears on a choice uses data through 2025-12-31
(fits through FIT_END where production already fits so); 2026 numbers are marked seen data; not used for any choice.
Outcomes: the reviews and their verifications were finished at 14:18 ET on 2026-12-11, before the first logged
forecasts resolved at that day's close. The implementation (committed after the close), its two verifications and
the fixes they required worked on a copy of data/raw made at 11:50 ET that day (bars through 2026-12-10), on which
the scorer's dry run on both logged runs resolves 0 rows, and every change traces to an item of the review or of
those verifications. The session that coordinated the work read the first one-session rows of 2026-12-10_am
provisionally after the close; whether that read came before the integration is not recorded, and nothing in A10
refers to it. Effective time:
the scorer-defect fixes in (a) and the restatement in (b) apply to every logged run file, because they implement the
written rules' own words; everything else applies from the first run after the merge commit (planned: Monday
2026-12-14 06:35 ET), and runs logged before it keep their values and are scored under the rules that applied to
them. Engines: edge-live-1.4, edge-events-1.5, pressure-1.2, edge-supply-1.1 (flags only); run.json lists each
part's model_version. The only fitted parameters that change are the events reaction scale's ((c)). Every
behavioural change has a synthetic test that fails on 6acbd09; every column not meant to change was checked
identical (given the seeds) to 6acbd09's, on archived pre-outcome inputs where the data rule allows a replay (exits
and events of 2026-12-10_am, supply of 2026-12-11_pm) and on synthetic inputs otherwise.

*(a) Scorer-defect fixes (retroactive; section 10's rule and every threshold unchanged).*
- *Source run of an episode (R1, EX3, PS-1; high).* Section 10 scores "the 3:15pm run on the episode's first day
  (the 6:12am run of the next session if the 3:15pm run is missing)". Am files are named for their origin (the run
  made at 06:35 on the session after D is `<D>_am`), but the scorer read `<first VIX date after D>_am`, the run two
  sessions later (for the 12-10 episode Monday's 2026-12-11_am), and listed no episode when the VIX series ended on
  D. It now takes `<D>_pm` when that run file is logged, else `<D>_am`, from the logged run names only, never from
  which rows have resolved; no other run is substituted. "Missing" means no run file: a logged pm run with no
  eligible forecast is listed under no_forecast and does not fall back to the am run. Sources are labelled pm /
  next_morning_am. Episode 2026-12-10 is scored on 2026-12-10_am (112 eligible names).
- *VIX closes (R2, MISSED-1; high).* The tracker read data/raw/edge/fred/VIXCLS.csv, which no job refreshes (it
  ended 2026-12-09), so 2026-12-10 (VIX 26.23) was invisible: 22 episodes on 2022-01-03..2026-12-10 instead of the
  23 section 10 states. The closes are now Cboe's official VIX history (pressdata.cboe, refreshed after 3 hours),
  with FRED VIXCLS (pressdata.fred, refreshed after 12 hours) only for dates Cboe lacks (the two agree on all 1,273
  shared dates since 2022), NYSE sessions only (29 non-session dates such as 2026-11-26 dropped), and nothing after
  the last completed session (pressres.complete_through). On sessions 2026-12-10 has ratio 1.308 (1.294 on raw
  dates) and is the 23rd episode's first day, 10 sessions after the selloff day 2026-11-25. summary.json gives
  vix_source (each source's last date or error, the last date used, the cutoff) and the warning vix_source_stale
  when the series ends before the cutoff; the scheduled messages are to quote it (a change to the scheduled tasks,
  outside the repository, due with the merge).
- *Resolved episode (R3, EX4; medium).* An episode counted as soon as one forecast resolved, with d_e over the names
  resolved so far: the early resolvers are barrier hits, a subset selected by outcome. An episode now enters the
  mean and t only when every eligible forecast of its source run is resolved or void. Eligible, counted from the
  logged file: exit names with a numeric model and market probability for each of target, stop and time (A4: a name
  whose market is withheld is outside P - Q); for the informational pressure tracker, rows with both. Until then the
  episode is listed under pending with counts only (n_eligible, n_resolved, n_void): no provisional d is shown.
  Episodes whose source run has no eligible forecast, or whose eligible forecasts are all void, are listed under
  no_forecast. d_e is the mean over the resolved names.
- *Void rule (R3, verifier; needed by the item above).* A bar-resolved row (exit, x3_next_session,
  front_close_le_level) that has not resolved is void once 5 completed sessions follow its resolving day and the
  name has no official bar on that day. A row whose name has no official bar on its origin (or none at all) can
  never resolve: it is void once 5 completed sessions follow the origin, so its episode does not wait for the exit
  day (A10 fixer). Completed sessions are NYSE sessions with an official bar in the record bar files; the decision
  reads which bars exist, never prices. A row that resolved earlier (a barrier hit) stays resolved, so a missing
  exit-day bar can void only a row without a hit: the rule is not blind to the outcome, but it reaches only names
  missing an official bar on one day. A bar missing inside the hold is not checked (as before A10). Void rows are
  never scored and are listed in summary.json (run, key, event, exit_day, cause).
- *Credit rows' window (R4; medium).* The 12 judgmental credit rows of each run (ev1_coreweave_loan,
  ev2_oracle_two_junk, ev4_new_gate and second_break at h 1, 5, 21) were logged with a blank exit_day and could
  never resolve. The scorer now uses PRESSURE.md's window: exit_day = the h-th NYSE session after the origin, flag
  exit_day_derived (2026-12-10_am: 12-11, 12-17, 2027-01-12; 2026-12-11_pm: 12-14, 12-18, 2027-01-13); pressure-1.2
  logs it. second_break still waits until BAMLH0A0HYM2 reaches the window end.
- *x3 session (M2; low).* x3_next_session rows resolved from the first bar after the origin; they now resolve from
  the bar dated their exit_day (rows without one, logged before A9, keep the first bar after the origin), and a
  missing exit-day bar falls under the void rule.
- *Labels beside the scores, none changing them (R7, M3, R5/PS-2).* The x3 block of summary.json is labelled "Q
  approximate (section 9)" for every run. An exit forecast whose window (origin, exit_day] holds the reaction
  session of a report confirmed in a later earnings snapshot (Robinhood, verified or with reported EPS; never
  inferred from prices) is marked react_inside_window: it is scored as logged, and the tracker shows each d_e with
  and without the marked names (A2's estimated dates fell before the hold end in about 4% of 2023-25 cases; about 3
  of the first episode's 78 estimated eligible names). The pressure comparisons are also shown on the rows whose
  logged book passes the quote rule in (e) (pressure_market_clean; one venue per event, no interpolated value;
  liquidity unknown before A10): 2026-12-10_am 54 rows with a market, 33 clean (mean model - market +0.066 all,
  +0.037 clean); 2026-12-11_pm 54 and 34 (+0.081, +0.060).
- *Other columns scored beside the model.* scorex scores an events or supply row's `other` (pinball, squared error,
  log score and Brier, coverage; model minus other over clusters) where it is a number; files without it score as
  before. scoreedge scores B1S ((d)) from the wide file as 'b1s', paired against the model, and passes the call rows
  to callres ((f)); neither enters section 10.

*(b) A4 restated (results/a4_restated.md and .json; evalp.restate_a4).*
- *Evaluation defect (EX5; low).* evalp.betas gave SPY a NaN beta in the 2024 walk-forward fit (SPY on itself: zero
  residual, inf/inf), so B1 and K1 forecast SPY's 252 origins of 2024 at (0, 0, 1), all of which were time exits: a
  free advantage over B0_IV. betas now returns the OLS beta when its sampling variance is zero or not finite (SPY
  1.0); every other beta is unchanged bit for bit, including the production fit's 137, so no live forecast changes.
  B1's SPY 2024 rows are redrawn with evalb's seeds (the same redraw reproduces the other 665 SPY rows exactly);
  K1's are dropped (its 2024 fit is not kept).
- *Pooled over all dates (mean of per-date means, block-bootstrap SE).* B1 - IV: published -0.0485 (t -0.89),
  restated -0.0497 (t -0.91), common sample -0.0524 (t -0.97). K1 - IV: -0.0459 (t -1.48), restated -0.0556
  (t -1.81). By year, B1 / K1: 2023 +0.0518 (t 2.70) / -0.1634 (t -2.67); 2024 +0.0598 (t 5.78) / -0.0335 (t -1.69);
  2025 -0.2319 (t -1.73) / -0.0360 (t -0.71); 2026 -0.0892 / +0.0314, seen data; not used for any choice. Through
  2025 only: B1 -0.0625 (t -0.93), K1 -0.0973 (t -3.18).
- *Episodes.* On section 10's session dates (A4 read FRED's non-session dates: 2024-07-18 becomes 07-19 and
  2025-03-03 becomes 02-27), 13 episodes: B1 - IV +0.0349 (t 0.39; +0.1198, t 4.39 without 2025-02-27), K1 - IV
  -0.0340 (t -0.70); on A4's dates B1 +0.0763 (t 1.55), K1 -0.0159 (t -0.45) (A4 published +0.078, t 1.58 and
  +0.004, t 0.10).
- *Where the 2023-25 episode advantage came from (MISSED-2).* On A4's dates (SPY's 2024 rows dropped) B1 - IV is
  +0.276 over SPY's 5 rows (B0_IV from VIX3M) and -0.006 over the other 29 rows (QQQ and single names, priced from
  30-day indices); on session dates SPY's rows give -0.383 (5 rows; -0.091 over 10 with 2024 redrawn). A4 is
  therefore not evidence that the model beats the options on single names or sector ETFs on selloff days, and
  today's selloff-day reading should not lean on it. Nothing is chosen from this restatement.

*(c) Production change: the events reaction-day scale C1 (EV-2, with EV-1; prospective).*
- *Model.* P0 (edge-events-1.4) scaled the reaction day by s = sd252^(1-beta) sd63^beta, an elasticity of 1 on
  long-run vol. C1 (edge-events-1.5): s = sd252^g1 (sd63/sd252)^g2, (g1, g2) by pooled OLS of log(|r| + 1e-4) on (1,
  log sd252, log(sd63/sd252)) over universe reactions through FIT_END, each clipped to [0, 1] (today 0.597, 0.296;
  P0's beta 0.284); everything else as before.
- *Rule.* Adopted under results/rule_c1_written_first.md, written before C1 was scored (copied verbatim): C1
  replaces P0 only if its reaction-day log score beats P0's by more than 2 date-clustered SE on 2024-25 with the
  same sign in each year, and its window log score is not worse by more than 1 SE. results/events_scale_c1.txt
  (research/edge/evalscale_c1.py; closes through 2025-12-31, monthly refits on earlier reactions): part 1, n 1,055
  reactions on 280 dates, P0 0.7043, C1 0.7261, +0.0218 nats, t 2.81 by date (the rule's unit), 2.60 by ISO week
  (A8's cluster), 1.81 by month; 2024 +0.0151 (t 1.11), 2025 +0.0280 (t 3.60); passes. Part 2, 3,157 windows: C1 -
  P0 swings between -0.0013 and +0.0037 with the Monte Carlo seeds and the pool's row order; passes under all three
  replications. The rule fits C1 on reactions "(2022+)"; the evaluation and production use every reaction in the
  history, which starts 2021-12-02 (19 universe reactions before 2022), as the review's descriptive sample did.
  With the literal 2022+ sample the verdict is the same (part 1 +0.0218, t 3.03 by date, 2.82 by week, 1.99 by
  month, 2024 +0.0163, 2025 +0.0269; part 2 +0.0014 and -0.0017 under the two seed sets), and production would have
  g1 0.605, g2 0.305 instead of 0.597, 0.296 (A10 fixer; events_scale_c1.txt prints both).
- *Caveats (verifier).* (i) The candidate was motivated by the 2024-25 calibration it was scored on (the rule file
  says the tercile calibration had been seen), so t 2.81 overstates the out-of-sample evidence; the letter of
  section 12 is met and overriding the rule now would itself be a post-hoc choice. (ii) The gain sits mostly in
  names with 7 or fewer own reactions (n 84: +0.1153, t 3.80; E|r| ratio 1.85 to 1.27); with 8 or more it is +0.0137
  (t 1.74 by date, 1.70 by week, 1.19 by month). In 2026-12-10_am, 2 of the 95 events with a straddle had 7 or
  fewer, so today's near-dated changes rest mainly on the elasticity evidence: 0.615 pooled on 2022-25 reactions (n
  2,013; name-clustered bootstrap SE 0.078; simple slope 0.599; by year 0.647 / 0.779 / 0.693 / 0.596; between names
  0.640, within names 0.080), so an elasticity of 1 is rejected in every year. Correction: the review's "0.605 on
  2022-2025" used reactions from 2021-12-02 (n 2,032). (iii) C1 does not settle how reactions scale with a name's
  vol relative to its own history: it implies a slope of 0.640 (P0 0.913), against 0.185 realized on 1,241 reactions
  in 2023-25 (SE 0.119 clustered by name, 0.151 by month: t 1.2, about 3 SE below C1), 0.679 in 2023-24 and 0.165 in
  2025; with SPY's sd63/sd252 above 1.2 the within-name slope was -0.294 (n 151), against +0.323 (n 1,090) otherwise
  (EV-3). (iv) In 2024-25, with SPY's sd63/sd252 above 1.2 (it is 1.35 now), the reaction-day E|r| was 1.47x
  realized under P0 and 1.30x under C1, over 7 months, mostly 2025 and about two episodes (EV-M1).
- *Effect on 2026-12-10_am (offline, same bars, chains and seeds; market columns unchanged).* Median change: E_absR
  -0.0077, R_q95 -0.028, R_q05 +0.006. MU E|R| 19.70% to 16.79% (straddle 13.49%), ORCL 16.44% to 14.48% (15.84%),
  JBL 11.95% to 11.28% (10.67%); model above the straddle on 80 of 95 events (was 81), median ratio 1.169 (was
  1.196).
- *Record.* Runs before the merge stay P0 and are scored under A6 and A8. From the merge, P0 is logged in `other`
  (other_name P0_scale_1.4, same seed) on R_q05..R_q95, E_absR and straddle_move and scored beside the model, never
  as the model; the manifest records reaction_scale_c1.
- *Decomposition rows (EV-1).* Each event also logs E_absR_nonevent_part, event_share_of_logvar, nonevent_vol_ann
  and event_sd_log (never scored: no_score_reason decomposition), the market side from the pre-event implied vol and
  blank for a name whose Q is withheld (q_suppressed); event_sd_log's market side, sqrt((straddle sqrt(pi/2))^2 -
  iv^2 (nW - 1)/252), is a normal approximation that ignores the term structure between the IV's expiry and the
  event's. On 2026-12-10_am the model's non-event vol was a median 1.114 times the market's (89 events), and
  event_sd_log had a market value for 69 of the 95 straddle events.

*(d) Challengers (prospective; logged and scored beside the model; they size nothing and never enter section 10).*
- *B1S (EX7, EX2): shrinkage toward the 252-day vol.* Daily variance (1 - k_H) t63^2 + k_H t252^2 (t252: the
  trailing 252 returns without earnings days, at least 100), k_H = 0.34 / 0.40 / 0.49 at H = 5 / 21 / 63, linear in
  H and flat outside. These are the walk-forward rule's frozen fits through 2025, never scored themselves; at H =
  63, k went from 0.31 to 0.49 when 2025 was added. B1S is not a production change: its rule was written after the
  form had been fitted on 2023-25 windows and applied to the day's rows, and the test samples cover the same years.
  On section 6's 2024-25 selection rows (11,488) B1S - B1 is +0.0176 (t 3.82; 2024 +0.0139, 2025 +0.0215), but the
  second sample failed (+0.002, t 0.18; 2023 -0.016, t -2.02). The gain is not a post-spike correction: +0.0117
  (t 4.32) when t63/t252 < 1.25, +0.0254 (t 1.92) above, +0.0017 (t 0.26) on selloff days; B1's post-spike
  over-forecast of variance is itself not stable across years and rests mostly on 2025 (per-date mean RV/t63^2
  after spikes at h = 63: 0.674 in 2023, 1.051 in 2024, 0.560 in 2025, the year of 5,734 of the 10,999 post-spike
  rows at h = 63); T252 alone scores +0.0263
  (t 1.59) on the same rows but -0.0418 (t -1.58) on selloff days, so the particular k is not uniquely supported. It
  runs on P's draws (fresh generators from P's seed, so P is unchanged), is written to the wide file (sd_b1s,
  sigma_B1S_ann, b1s_target, b1s_stop, b1s_time, b1s_e_ret), scored as 'b1s', and logged in the SMH call rows'
  `other` (other_name B1S_challenger; blank on the two Kelly rows).
- *K1_lows_challenger (PS-4).* On the SPY December-low ladder B1's bridge stays the model (R-SPY: gjr - B1 log loss
  at h21 -0.027, t -1.25); `other` becomes the touch probability from K1's own session lows (ex-dividend drop
  applied). simlive keeps lows beyond the first session only when keep_path is set: no new draws, and every existing
  output is identical in an identity test with real exit barriers. 12-10 values at 650 / 660 / 670 / 680 / 690 /
  700: K1 0.143 / 0.224 / 0.342 / 0.496 / 0.684 / 0.887; B1 0.105 / 0.192 / 0.318 / 0.485 / 0.688 / 0.916.

*(e) Presentation and flags (prospective; no forecast value changes).*
- *Gap attribution (EX1).* The wide file adds pivh_* (B1's engine on P's draws at the horizon ATM implied vol iv_h,
  P's CAPM drift) and pivhrf_* (iv_h, risk-free drift) for target, stop, time and e_ret, and gapvol = p - pivh,
  gapdrift = pivh - pivhrf, gaprest = pivhrf - q for target, stop and e_ret (they sum to gap_*; to the file's 6
  significant figures), vol_ratio_b1_iv = sigma_B1 / iv_h, sigma_T252_ann, vol_state = t63/t252, hold_to_report and
  n_pre_planned, after the pre-A10 columns. gaprest is the engine difference between B1 and Q's filtered historical
  simulation at equal ATM vol (bar shape, GARCH, smile tilt, carry), not a P error. On 2026-12-10_am, over the 112
  names with a published Q, the mean target gap +0.0484 is vol +0.0087, drift +0.0135, rest +0.0262; stop +0.0147
  = +0.0090 - 0.0138 + 0.0195 (the gap columns are also written on the 12 q_suppressed rows, as gap_* was; over all
  124 rows the mean target gap is +0.0459). Reading: the
  gap is mostly engine shape and CAPM drift; which engine is right is untested (on section 6's 2024-25 rows B1's
  target odds were too low on average, 0.217 against 0.253 realized). Today B1's vol is above iv_h for 86 of 112
  names; A4's episodes had B1 below the 30-day indices, which are not like-for-like with iv_h (EX6).
- *Regime label and warnings (EX1, R2, R8, R9).* run.json gives `regime`: section 10's proxy for the origin on the
  scorer's series (VIX close, prior-50 mean, ratio, selloff or ordinary, episode first day, sessions since the
  previous selloff day; for a pm run, origin_vix_missing with the close that would make it a selloff); 2026-12-10:
  ratio 1.308, selloff, an episode's first day. `warnings`: part_not_included:<part>, spy_q_error,
  spy_snapshot_not_ok (the evening snapshot recorded spy_ok false; snapshots now record spy_ok and spy_reason in
  _complete.json) and vix_source_stale, with details. snapshot.py prints a warning when spy_ok is false; the
  evening snapshot task is to retry before 22:45 and say so, and the scheduled messages are to quote these warnings
  (changes to the scheduled tasks, outside the repository, due with the merge). market_coverage_detail counts
  against the rows that could have a market (2026-12-10_am supply 122 of 125 rows that name a contract; SPY/C9
  apart; exits without a market by cause).
- *Exit and drop flags (R7, R8, M3).* Every x3_next_session row is flagged approximate (section 9).
  no_pre_event_expiry now means that no usable pre-event expiry is listed (at least 2 sessions out, before the
  reaction, on or before the exit); when one was planned but none could be built (fewer than 4 usable OTM quotes, or
  not archived in a replay) the flag is pre_event_quotes_unusable, with the count in n_pre_planned (2026-12-10_am: 9
  of the 11 names; JBL and ORCL keep no_pre_event_expiry). Exit rows of a name whose hold ends at a report dated by
  A2's estimate or by Nasdaq alone carry report_date_estimated (130 names); holds capped at 63 sessions are not
  flagged.
- *Ask 2 quote rule (R5, PS-2).* A6's rule is extended to pressure: the market is the mid only when 0 < bid <= ask <
  1, the spread is at most 0.10 and a Polymarket book has liquidity of at least $500; never the last trade;
  otherwise blank, with pm_blank:<reasons> and the book in flags. The 2y logit interpolation uses only rungs with a
  value and is never a market (pm_interp=<v> in flags). One venue per (key, event, h): a qualifying book first, then
  the tighter spread, then higher liquidity, then Kalshi; the other venue's mid and book go in flags
  (other_venue=...).
- *Pressure detail (SB-1, PS-3).* SPY ladder rows carry q_options_touch=<p>, the options' own touch probability from
  Q's session lows, when the Q gate is clean (12-10 chains: 0.191 / 0.260 / 0.357 / 0.490 / 0.666 / 0.875 at
  650-700); B1 is below the options at 650-670 and under-forecast down moves after selloff days through 2025
  (realized / forecast 2.25 / 1.93 / 1.42 at h1 / h5 / h21). Rates rows' detail ends with rms63/rms252 (2y 1.25 on
  12-10, 86th percentile of 2000-25).
- *Supply flags (PS-6, SB-2, PS-7).* Every Ornn row carries drift_end=2026-11-27; ladder rows carry
  drift_sens=zero:<p>/last_reading_slope:<p> from two extra simulations with the same seed; rows whose month ends
  more than 28 days (the longest validated horizon) after the last reading carry beyond_validated_horizon:days=<n>
  (every January-average row: ladder, quantile and point). The 12-10 mean model - Polymarket gap of +0.051 falls to
  +0.016 with zero drift and +0.001 with the slope at the last reading (gaps of probabilities clipped to [0.02,
  0.98], as the model column is published; the drift_sens flags hold unclipped values): the Ornn "model above
  market" gaps are drift-driven, not an edge. The slope
  stays frozen at FIT_END (SUPPLY.md section 1) until the owner decides whether it is a fitted parameter or a
  conditioning input. TSMC December revenue, Wistron and Gigabyte rows carry interval_sens=<rule>:<p> or
  interval_sens_q90=<rule>:<q05>/<q95> from rule R-SUPPLY's candidates (t3 at 1.73x the error sd; scale 1.20), drawn
  from a copy of the generator; W0 stays the model and undercovered_cov90 stays.
- *Events flags (EV-6).* The ORCL Kalshi revenue ladder keeps A6's treatment (scored, low_confidence), adds
  not_guide_conditioned and, when the consensus came from an unverified fallback, consensus_unverified; its note
  gives the consensus's position in the company's guide range and the model median (2026-12-10_am: 0.71 of
  $20.875-21.518B; $21.52B). These rows are not to be read as edge: a guide-conditioned challenger, from at least 8
  quarters of guide low/high, consensus and actual through 2025 with its rule written first, must come before any
  model value on these ladders is treated as a signal.
- *Kalshi supply series (R7).* They stay no_score. A series may be scored only after its contract terms (settlement
  source and figure, unit, rounding, revisions, tie rule) are written to a versioned file in research/edge before
  the row is logged; earlier rows stay no_score.

*(f) SMH call rows (R6, EX2; prospective).*
- *Event.* The rows forecast a fill when the bid reached the limit (at the open, or at the underlying's session
  high), and no rule or archive resolved them. From edge-live-1.4 the resolved event (smhcall.EVENT_A10) is
  observable: the contract trades at or above the limit on some session in (t0, sell-by], filled at the open if it
  opened at or above the limit, else at the limit; otherwise it is sold at the bid at the sell-by close, floored at
  0. The columns price a stricter proxy of it, the contract's mark reaching the limit at a few points of each
  session (P and Q: at the underlying's open, filled at the open's mark, and at its session high, filled at the
  limit; the owner column: the Black-Scholes mark on 13 sub-steps, filled at the limit). A trade at the limit can
  print at the ask while the mark is about half a spread lower (entry half spread 1.03 on the 3m row's 54.30 limit
  and 1.13 on the 2m row's 78.30, 2026-12-10_am), and the mark can peak between the monitored points; only a
  session high that passes without a trade at it works the other way. The resolved target is therefore expected at
  least as often as every column prices it, which in the informational scores favours the highest target
  probability (P on 2026-12-10_am's rows). Size, from an offline replay of 2026-12-10_am's call rows (archived
  chains, same seeds; not logged values): pricing the ask (the mark plus the entry half spread) reaching the limit
  would raise the target probabilities by +0.0120 / +0.0152 / +0.0164 (P / Q / owner, 3m) and +0.0075 / +0.0084 /
  +0.0085 (2m), about the size of A10's own step from the bid to the mark. The engines are not changed (A10 fixer,
  V2's MF-2): an ask-based target would be a new engine version, for P, Q and the owner column alike. The detail
  names the contract.
- *Archive.* The evening snapshot plans the listed expiry of every logged call contract whose sell-by is on or after
  t0 and stores each contract's closing quote and daily OHLC (_call_quotes.json, _call_ohlc.parquet).
- *Resolution (research/edge/callres.py).* A row is decided only from a complete record, whatever its outcome:
  every session in (t0, sell-by] needs the contract's daily OHLC record (a bar dated on its archive's own session
  counts only if fetched after 16:15; a zero-volume row is an explicit no-trade record, which a traded bar
  outranks; a row with neither a high nor a volume is no record), and the sell-by session needs its closing quote
  (from a record snapshot started after 16:15 that day). A traded high at or above the limit is a target, filled at
  the open if the open is at or above the limit, else at the limit; otherwise the row is a time exit at the sell-by
  closing bid, floored at 0. A closing quote never decides a session: a bid below the limit cannot rule out a trade
  at or above it, and a bid at or above it is not a trade. The whole record is required of every row because a
  target needs records only up to its hit while a time exit needs all of them, so deciding rows as early as
  possible would over-represent targets, the outcome selection that (a) removes from section 10 (A10 fixer, V1's
  R6 concern and V2's MF-1). Until the record is complete the row is pending (hit_seen shows a hit already in the
  record, unscored); once the scorer's date passes the sell-by an incomplete row is void, with the sessions that
  lack a record. Scores: categorical log score over {target, time} (floor 1e-4) and
  squared error of e_ret; Brier and quantile pinball informational; Kelly rows unscored. Rows from engines before
  1.4, or without EVENT_A10 in the detail, are void_pre_A10 (all 4 call forecasts logged so far, 36 rows). Results
  are reported apart (call_rows_informational), never in section 10.
- *Reading (EX2).* Whether the call rows' model E[R] is positive depends on a vol forecast that 2023-25 cannot pin
  down: for the logged pre-A10 rows of 2026-12-10_am (the bid event), with SMH's vol calibrated per year (0.524 /
  0.654 / 0.477 for 2023 / 2024 / 2025) the CAPM-drift E[R] is -0.36% / +3.45% / -2.21% for the 3m row and +2.92% /
  +15.55% / -2.46% for the 2m row (logged market -3.59%), spanning both breakevens; only a 2025-type vol brings
  either row within about 1 point of the market. Replayed under the A10 event (same inputs and seeds), the rows
  read P / Q / owner E[R] +4.40% / -0.80% / -4.48% (3m) and +15.47% / -2.51% / -4.64% (2m). SMH's own evidence for
  B1S is thin (101 post-spike origins over about two spikes; 12 overlapping exit rows through 2025), so B1S's
  support is cross-sectional; it is logged in `other` for that reason.

*(g) Event-log void rule (M1; prospective).*
- Pressure rows resolved from the event log counted every event dated in the window whenever it became public, but
  an am row is logged the morning after its origin, so an event of that evening, night or weekend was known when the
  row was written. Rows logged at or after 2026-12-14 00:00 New York (pressres.A10_FROM_NY) by engine pressure-1.2
  or later (the row's model_version, pressres.A10_ENGINE; so a merge that lands after a run cannot apply the rule
  to rows the earlier code wrote; A10 fixer, V1's M1 concern) are void when a qualifying event was published at or
  before the row's asof_ny: dated in (origin, end], or, for rows priced on a "by <date>" contract
  (oracle_one_junk_by_*), dated on or before end. outputs/edge/pressure_events.csv gains published_ny; an event
  without it counts from 00:00 New York on its date (A6's convention), so a date-only event dated on an am run's own
  day voids that run's rows even if it was published after the run. The pre-open news check is therefore to record
  the publication time of every event it logs (a change to the scheduled task, outside the repository, due with the
  merge). Void rows are listed (cause event_public_before_logged) and never scored; rows logged earlier, or by an
  earlier engine, keep the old rule.

*(h) Examined and not changed.*
- *VIX/VIX3M recalibration (PS-5).* Under R-VIX, written first, free or shrunk logistic recalibration is worse out
  of sample through 2025 (h21 +0.021 and +0.019 log loss, t 2.2); the AR(1)-GARCH FHS model stays, with the kernel
  challenger.
- *Rates windows (PS-3).* Under R-RATES no window beats rw63 through 2025 (2y h14: rw252 worse by 0.049, t 2.26);
  rw63 stays. Through 2025 the 2y model over-forecast moves near 1 sigma sqrt(h) by about 0.04 (k = 1 up, h14: 0.271
  against 0.234) and under-forecast moves beyond about 2 (k = 2: 0.039 against 0.049; k = 2.5: 0.011 against 0.022);
  at origins with rms63/rms252 >= 1.2, as now, its k = 1 forecast was calibrated (0.278 against 0.281). A 2y
  recalibration would need its own pre-declared test.
- *Supply widening (PS-7).* Presentation only ((e)): the candidates that qualified had no pinball gain beyond one
  SE, and a variance-matched t3 does not raise coverage.
- *SPY state-dependent model (SB-1).* It would need its own rule, written first and tested on data through 2025; it
  would not qualify now (gjr - B1 log loss after selloff days, h21: -0.031, t -0.47).
- *C3, a market-vol regressor in the reaction scale (EV-M1); C2, a scale anchored to the name's own past reactions
  (EV-3).* Future challengers, each with its rule written first (listing the market-wide dimension) and evaluated on
  the 2024-25 walk-forward; a design motivated by 2023-25 observations is not an independent test, the forward
  record is.
- *Monte Carlo noise in the window log score (EV-M2).* validate()'s and C1's window log score moves by about 0.013
  with the seeds alone (nine windows differ by more than 2 nats); floored at -10 nats the C1 - P0 difference is
  stable (+0.0080, +0.0073 in EV-M2's replication; +0.0078, +0.0080 under evalscale_c1's seed sets). Noted:
  evalscale_c1 reports two seeds and the floored companion; A6's comp-versus-baseline +0.011 (t 1.2) is of the same
  order as this noise.
- *Also confirmed without a change:* no implied-vol variant or blend beats B1 under a walk-forward rule through 2025
  (EX6); K1's drop odds do not share B1's post-spike over-forecast: on section 6's 2024-25 rows with t63/t252 at
  least 1.25 (1,899 rows, 96 dates, event rate 0.0442) the mean odds are K1 0.0507, B1 0.0635, F250 0.0407, and K1's
  log score beats F250's by +0.0356 (t 2.58) and B1's by +0.0346 (t 2.34), so A3's choice of K1 stands (EX8); window
  E|R| is calibrated on average, with swings of about 18% by year (EV-4); the EPS beat base rate is calibrated
  (EV-5); undercovered supply procedures cannot be re-chosen under the data rule (PS-8); M3's optional void of
  marked rows is not adopted (marks only).
