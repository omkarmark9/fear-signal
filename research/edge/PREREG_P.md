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
