# Ask 2: odds that each pressure point breaks within 1, 5 and 21 sessions

Code: `research/edge/pressure.py` (forecasts), `pressdata.py` (data), `pressres.py` (outcomes),
`pressval.py` (validation), `tests_pressure.py` (checks). Written 2026-12-11, before any pressure forecast was
logged. Every fit, pool and selection uses data through 2026-11-27 only (PREREG_P section 3). Section 3's
choices are fixed from the first live run. Any later change is an amendment, logged with its date before the
run that uses it.

## 1. What is forecast

There are two runs per session: am (after 06:12 ET, from the prior close) and pm (started about 14:58 ET from
live prices, landing by about 15:12 ET). A row's window is the h sessions after its origin (t0+1 .. t0+h);
`exit_day` is the window's last session. The pm run's origin is the session in progress, so its window
starts tomorrow. When the latest official value predates the origin (for example the Treasury curve before
its evening release, or FRED's HY OAS a day late), the unpublished sessions are simulated too. They count
toward rules that look back, but not toward the window (flag `anchor_lag:k`).

| key / event | official series | rule |
|---|---|---|
| `ust2y_par touch_ge_5.06` | Treasury daily par curve, 2-year | max over the window >= 5.06% |
| `ust2y_par c4_on` | same | C4 at some close: 2y(t) - 2y(t - 63 sessions) >= 0.50 (its line moves daily: 5.06 on 12-11, then 5.13, 5.15, ...) |
| `ust30y_tyx close_gt_5.481` | Cboe 30-year yield index (^TYX) | some close > 5.481 |
| `ust30y_tyx shock_rule` | same | some close >= 5.00 and above the max of the prior 20 closes |
| `vix_vix3m close_ge_1.10` | Cboe VIX and VIX3M closes | some close with VIX / VIX3M >= 1.10 |
| `hy_oas gt_4.61` | ICE BofA US High Yield OAS (FRED BAMLH0A0HYM2) | some day > 4.61 (the 2025-04-07 peak) |
| `credit ev5_hy_oas_with_bb_bbb` | + BB and BBB OAS | the above with BB and BBB both wider than 21 observations earlier |
| `credit ev1_coreweave_loan` | news (event log) | the CoreWeave Meta-linked GPU loan pulled, or priced above 8% |
| `credit ev2_oracle_two_junk` | news (event log) | Oracle rated junk by a second agency (two of Moody's, S&P, Fitch at Ba1/BB+ or lower) |
| `credit ev4_new_gate` | news (event log) | a first-time withdrawal limit at a private-credit fund, BDC or interval fund (repeat caps do not count) |
| `credit second_break` | the four above | at least one of ev1, ev2, ev4, ev5 (the Nscale/Anthropic pause of 12-09 is the first break; a second instance of that kind does not count) |
| `spy close_le_701.18` | SPY official close | some close <= 0.90 x the 252-session closing high (701.18 now) |
| `c9 fires` | SPY, the market gauge, C4 | at one close: SPY <= the line, the market gauge < 20 and C4 off |

Rows with a market (`market` column):
- **SPY's options.** For the `spy` and `c9` rows: the risk-neutral FHS fitted to SPY's own quotes (qfhs).
- **Polymarket and Kalshi ladders through 12-31.** These cover the 2-year par yield (Polymarket event
  1116514; Kalshi KX2YRDIRHM), the 30-year par yield (Kalshi KX30YRDIRHM; Polymarket 956929), SPY's
  regular-hours low (Polymarket 1456698) and Oracle junk at one agency (Polymarket 1219847).

No market exists for the VIX ratio, HY OAS, private-credit gates or the CoreWeave loan. Those rows carry the
model's odds only.

## 2. Models

| point | production (P) | challenger (`other`) | market (Q) |
|---|---|---|---|
| 2y, 30y (par and ^TYX) | random walk at the trailing-63 RMS daily change, bootstrapped standardized changes (pool 2016..2026-11-27) | none | prediction-market ladders |
| VIX / VIX3M | AR(1)-GARCH(1,1) on 10 ln(VIX/VIX3M), bootstrapped residuals, fit 2009-09..2026-11-27 | kernel analog: share of past origins with a similar ratio whose next h closes reached 1.10 | none |
| HY OAS | random walk on log OAS at the trailing-63 RMS (pool 2024-01..); unpublished days nowcast from HYG and IEF returns (fit through 2026-11-27) | none | none |
| credit events 1, 2, 4 | stated hazards (section 5) | none | Polymarket for Oracle's first junk rating |
| second break | one-factor Gaussian copula (rho 0.3) over events 1, 2, 4, 5 | the independence union (an upper bound under positive dependence) | none |
| SPY leg of C9 | K1: GJR-GARCH FHS of daily bars, fitted through 2026-11-27; the 12-18 dividend (about $1.85, unconfirmed) is a discrete drop | B1 (the exits' lognormal) | rnfhs on SPY's options, with the same discrete dividend |
| C9 | K1's P(SPY close <= line) x gauge factor x (1 - P(C4 on within h)) | the same with B1 | the same with Q |

The C9 gauge factor is the share of past fear states for which SPY then reached the line with the gauge
below 20 at that close. Past fear states are dates with the replica gauge within 5 points of today's
(history 2013-08..2026-11-27). The share is an episode-level Beta(0.5, 0.5) posterior mean. With the gauge
at 6.5 it is 0.98: 21 episodes, no misses. C4 is treated as independent of SPY (flag
`c4_independent_of_spy`). P(C4 within 21 sessions) is 0.09, so the assumption moves C9 by at most a few
points.

The gauge is a replica of the owner's market gauge (`pressure.gauge_replica`). It is the mean of six
756-session percentile ranks: momentum, volatility, safe haven, junk, strength and breadth. Strength and
breadth use the S&P 500's 503 constituents. Against the owner's four readings it matched 12-10 exactly and
12-09 within 0.1, was 1.3 high on 12-03 and 4.7 low on 12-08 (mean absolute error 1.5). The owner's gauge
uses about 700 tickers.

## 3. Validation (research/edge/results/pressure_validation.json; `python -m research.edge.pressval`)

The design is a rolling origin. Every fit uses only earlier data (yields, Baa and SPY GARCH: refit yearly on
the prior 5 years; VIX: an expanding window). Each origin's whole outcome window ends by 2026-11-27. The
events are barrier hits at k sqrt(h) trailing-RMS units (k from 0.25 to 2.5), on both sides where that
applies. Scores are the mean log loss and the paired difference against production per origin. The
paired-difference error uses a moving-block bootstrap over origins (63-session blocks); "t" below is the
difference over its error, and a positive difference means production was better. Calibration is the mean
forecast against the frequency, plus a logistic recalibration slope (below 1 means over-confident).

**Yields.** 2016-2026 had 906 origins per tenor; 2022+ had 403.
- 30-year (par and ^TYX), 2022+: production beat the 5-year GJR-GARCH at h = 5, 14 and 21 (t 1.7 to 2.5).
  It tied the 21-session RMS and the 21/252 mix. Calibration was 0.179 forecast against 0.181 frequency at
  h = 14, slope 0.95 to 1.0.
- 2-year: production beat GARCH at h = 14 and 21 (t about 1) and lost slightly to the 21-session RMS at
  h = 1 and 5 (t -1.5 and -0.9, 2016+). Calibration in the large holds (h = 21: 0.184 forecast against
  0.180 frequency). The slope at h = 21 is 0.72 (2016+) and 0.80 (2022+): long-horizon 2-year odds are
  somewhat over-confident. Recalibrating today's 0.311 (touch 5.06 within 21) gives 0.298, a negligible
  change.

**VIX / VIX3M >= 1.10.** 2012-2026 had 1,838 origins. There have been 13 episodes since 2009, at least 21
sessions apart.
- Production beat climatology in every cell (t 1.3 to 14). It beat the kernel analog in most cells, by
  0.0003 to 0.008 nats, t up to 2.8.
- It is calibrated in the large: 0.072 forecast against 0.065 at h = 21.
- It is over-confident: slope 0.54 at h = 21, 0.73 at h = 5 and 0.71 at h = 1. Recalibrated, today's
  0.027 / 0.110 / 0.203 would be about 0.020 / 0.074 / 0.120. The kernel analog says 0.027 / 0.081 / 0.141.
- With 13 episodes the recalibration is too noisy to adopt. It is reported here, and the kernel is logged
  as the challenger.
- A 50/50 mix of GARCH and kernel did not improve the score (t -0.4 to 2.1, mostly worse).

**Credit spreads.**
- HY OAS (a short sample, 313 origins from 2024-06): production tied the 21-session RMS. Its slope is 0.67
  at h = 21 (0.48 on the widening side).
- The long proxy, Moody's Baa minus the 10-year (1995-2026, 2,666 origins):
  - 1995 onward: production lost to the 21/252 mix and to variance-targeted GARCH at h = 21 (t -3.5 and
    -2.9). All three under-predict widening (forecast 0.17 to 0.18 against a frequency of 0.20; 0.175 against
    0.245 in 2008-09).
  - 2022 onward: production was best (t up to 2.7 against GARCH).
- 21-session variance ratios of spread changes swing from 0.9 (2022+) to 3.0 (2016-21), so no
  persistence correction is stable.
- Production stays, with the known bias: in trending widening episodes the HY row understates the odds.
  The current widening (2.68 in September to 3.65) is such a trend.

**SPY closes below the origin close (C9's SPY leg).** 2012-2026 had 1,246 origins.
- For small distances (k = 0.25 to 1, the C9 line is about 0.3% away) the GARCH family beat B1:
  - h = 1: t -3.8, -4.5 and -2.9 for k = 0.25, 0.5 and 1.
  - h = 5: t -3.0 at k = 0.25 and -3.2 at k = 0.5.
  - h = 21: t -2.6 at k = 0.25 and -2.0 at k = 0.5.
- B1 overstates small dips: P(close <= S0 exp(-0.25 sigma)) next session is 0.39 against a frequency of
  0.32. It understates large ones: at k = 2.5, h = 21, B1 forecasts 0.007 against 0.043. Daily returns are
  more peaked and fatter-tailed than a lognormal.
- The SPY rows therefore use K1 in production, with B1 as the challenger. The exits keep B1, which won the
  exit test (far barriers, long horizons; PREREG_P section 8).

**Gauge.** When SPY closed at or below 0.90 x its 252-session high (404 closes in 18 episodes since 2015),
the replica was below 20 on 44% of those closes. In 16 of the 18 episodes it was below 20 on at least one of
them. The two exceptions were short episodes in June 2020, during the rebound. Long episodes (2022) spend
most of their closes with the gauge recovered above 20. The C9 factor conditions on today's state (gauge
6.5), not on these averages.

## 4. Reading the market comparisons

- **2-year.** The models price larger rate moves than the prediction markets. Through 12-31: P(2y par >=
  5.06) is 0.205 against Polymarket's interpolated 0.091; >= 5.00 is 0.305 against 0.155. The ladder implies
  about 4 bp a day of volatility; the trailing realized figure is 6.4 bp. The backtest shows no bias that
  would close this gap: 2022+ calibration at h = 14 is 0.173 forecast against 0.171 frequency. These
  markets are thin, and the gap is information about rates risk. It is not a trade available to an
  AI-equity book.
- **SPY.**
  - Polymarket's December low ladder prices fatter left tails than B1 (650: 0.19 against 0.11). B1 is
    known to understate large moves (section 3), so part of the gap is B1's. A K1 ladder needs K1 lows,
    which the bar engine does not keep, so the ladder stays on B1 with a Brownian-bridge low.
  - For C9's SPY leg, K1, B1 and the option-implied Q agree within 0.04 at every horizon.
  - The Q fit for SPY sits at its leverage bound (flag `q_lv_at_bound`), with a good fit (IV RMSE 0.011,
    308 quotes).

## 5. The judgmental credit hazards

Sources: the knowledge notes of 2026-12-11 (facts_macro section 6), with primary sources where reachable.

- **ev1, CoreWeave's Meta-linked loan** (0.002 / 0.006 / 0.015). It launched and was reported
  oversubscribed (over $10bn of orders) at about SOFR+300 (about 7%), below the 8% line. The final terms
  come from secondary outlets only. A pull after allocation is rare.
- **ev2, Oracle junk at a second agency** (0.001 / 0.004 / 0.010).
  - Ratings per the SEC-filed term sheet of 2026-11-02: Moody's Baa2 negative, S&P BBB- stable, Fitch BBB
    stable.
  - Two junk ratings need S&P to cut one notch and Moody's or Fitch two.
  - The 12-14 earnings report is the catalyst.
  - The first junk rating (one agency, by 12-31) is a separate row: 0.03 against Polymarket's 0.05.
- **ev4, a first-time private-credit gate** (0.015 / 0.07 / 0.25).
  - First-time caps in 2026: about four in Q1, two in Q2, none since.
  - Q4 tender results at Apollo, Ares, BlackRock/HPS and Blue Owl are due in December (Reuters 12-05).
    Most of those funds have capped before, and repeat caps do not count.
- **ev5** comes from the HY model above.

These rows resolve from `outputs/edge/pressure_events.csv` (date, event, source, note). A row scores 0
only after `outputs/edge/pressure_checks.csv` records a news check covering its whole window. The am run
appends that check.

## 6. Scoring and trust

- `python -m research.edge.scoreedge` resolves each row once its window is published. It scores the model,
  market and challenger columns with the binary log score and Brier score, and reports paired
  model-minus-market differences with a block bootstrap over origins.
- The standing promotion rule applies to the sizing decision (the exits). The pressure section gets the
  same tracker, labelled informational: per selloff episode, the mean log-score difference on the
  market-comparable pressure rows of the episode's 3:15pm run.
- Overlapping windows (h = 21 against episodes more than 5 sessions apart) make episodes dependent. A t of
  2 on overlapping windows overstates the evidence, and the report says so.

## 7. Limits

1. The judgmental hazards are judgments. They are sourced and logged before the outcome, and they can be
   scored but not fitted.
2. HY OAS has three years of public history. The long proxy is an investment-grade spread, and the model
   under-predicts widening in trending episodes.
3. The gauge is a replica. Resolving C9 uses the replica, which can differ from the owner's reading by a
   few points (12-08: 4.7).
4. C4 is assumed independent of SPY inside C9.
5. The VIX-ratio odds are over-confident at 21 sessions, and only 13 episodes since 2009 inform them.
6. The 30-year rolling rule's line falls mechanically as the 11-13 high (5.481) leaves the 20-session
   window after 12-11. The shock rule's high odds at 21 sessions (0.57) are mostly that.
7. SPY's December dividend amount and ex-date are not confirmed by the issuer.

## 8. What the readings mean (development run on the 2026-12-10 close; the live runs supersede it)

| point | 1 session | 5 sessions | 21 sessions | market |
|---|---|---|---|---|
| SPY close <= 701.18 (K1) | 0.37 | 0.66 | 0.82 | SPY options: 0.41 / 0.65 / 0.79 |
| C9 fires (K1 x 0.98 x (1 - P(C4))) | 0.36 | 0.64 | 0.73 | 0.40 / 0.64 / 0.71 |
| 2y touches 5.06 | 0.0003 | 0.03 | 0.31 | Polymarket by 12-31: 0.09 (model 0.21) |
| C4 on | 0.0003 | 0.004 | 0.09 | none |
| 30y ^TYX close > 5.481 | 0.001 | 0.06 | 0.37 | Kalshi par >= 5.48 by 12-31: 0.20 (model 0.28) |
| VIX / VIX3M >= 1.10 | 0.027 | 0.11 | 0.20 | none (analog 0.027 / 0.081 / 0.141) |
| HY OAS > 4.61 | 0.0002 | 0.006 | 0.09 | none |
| a second credit break | 0.018 | 0.08 | 0.31 | none |

Fear days, as decision inputs:
- C9 is the likeliest break (about two in three within a week), and the SPY option market agrees with the
  model. It is not an edge, only a shared expectation.
- The rates and credit lines are unlikely within a week. Within a month the 2-year and 30-year lines are
  live (0.3 to 0.4), and the prediction markets price them lower.
- A second credit break within a month is about 0.3, driven by December's gate decisions.
- The bands stay context. A fear day changes a trade only through these probabilities or the exits'.
