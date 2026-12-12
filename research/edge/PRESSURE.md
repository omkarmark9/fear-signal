# Ask 2: odds that each pressure point breaks within 1, 5 and 21 sessions

Code: `research/edge/pressure.py` (forecasts), `pressdata.py` (data), `pressres.py` (outcomes),
`pressval.py` (validation), `tests_pressure.py` (checks). Written 2026-12-11, before any pressure forecast was
logged. Every fit, pool and selection uses data through 2026-11-27 only (PREREG_P section 3). Section 3's
choices are fixed from the first live run. Any later change is an amendment, logged with its date before the
run that uses it.

## 1. What is forecast

There are two runs per session: am (after 06:12 ET, from the prior close) and pm (started about 14:58 ET from
live prices, landing by about 15:12 ET). A row's window is the h sessions after its origin (t0+1 .. t0+h);
`exit_day` is the window's last session (the judgmental credit rows logged before A10 left it blank; the
scorer derives it from this definition, flag `exit_day_derived`). The pm run's origin is the session in
progress, so its window starts tomorrow. When the latest official value predates the origin (for example the
Treasury curve before its evening release, or FRED's HY OAS a day late), the unpublished sessions are
simulated too. They count toward rules that look back, but not toward the window (flag `anchor_lag:k`).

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

The quote rule (A10, extending A6's rule to ask 2; rows logged before keep their values). A prediction-market cell
is the mid only when 0 < bid <= ask < 1, the spread is at most 0.10 and, for Polymarket, the book's liquidity is at
least $500. It is never the last trade. Otherwise the cell is blank, with `pm_blank:<reasons>` (`no_quote`,
`one_sided`, `crossed`, `wide_book`, `low_liquidity`, and `liquidity_unknown` for a Polymarket book whose
liquidity was not reported; joined by `+`) and the book in the flags: `pm_quote=<bid>/<ask>`, `pm_last=<x>` (the
last trade, kept for the record and never used). Each row also records its book's liquidity in US$, `pm_liq=<x>`
or `kalshi_liq=<x>`, when the venue reports it. The 2-year ladder's logit interpolation uses only rungs with a
value, and its result is never a market (`pm_interp=<v>` in the flags). Each (key, event, h) has one venue: a qualifying book first, then the tighter
spread, then higher liquidity, then Kalshi. The other venue's mid and book go in the flags (`other_venue=...`).
On 2026-12-10_am this rule would have kept 33 of the 54 rows with a market (the scorer reports the comparisons on
those rows beside the logged ones, `pressure_market_clean`).

## 2. Models

| point | production (P) | challenger (`other`) | market (Q) |
|---|---|---|---|
| 2y, 30y (par and ^TYX) | random walk at the trailing-63 RMS daily change, bootstrapped standardized changes (pool 2016..2026-11-27) | 2y `touch_ge` rows: R2, the rw63 standardized-path bootstrap (`rw63_pathboot_challenger`, A11, section 9); otherwise none | prediction-market ladders |
| VIX / VIX3M | AR(1)-GARCH(1,1) on 10 ln(VIX/VIX3M), bootstrapped residuals, fit 2009-09..2026-11-27 | kernel analog: share of past origins with a similar ratio whose next h closes reached 1.10 | none |
| HY OAS | random walk on log OAS at the trailing-63 RMS (pool 2024-01..); unpublished days nowcast from HYG and IEF returns (fit through 2026-11-27) | none | none |
| credit events 1, 2, 4 | stated hazards (section 5) | none | Polymarket for Oracle's first junk rating |
| second break | one-factor Gaussian copula (rho 0.3) over events 1, 2, 4, 5 | the independence union (an upper bound under positive dependence) | none |
| SPY leg of C9 | K1: GJR-GARCH FHS of daily bars, fitted through 2026-11-27; the 12-18 dividend (about $1.85, unconfirmed) is a discrete drop | B1 (the exits' lognormal) | rnfhs on SPY's options, with the same discrete dividend |
| C9 | K1's P(SPY close <= line) x gauge factor x (1 - P(C4 on within h)) | the same with B1 | the same with Q |
| SPY December-low ladder (touch by 12-31) | B1 with a Brownian-bridge low | K1's own session lows (`K1_lows_challenger`, A10) | Polymarket; SPY's options in the flag `q_options_touch` (A10) |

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
  as the challenger. A10 tested it under a rule written first (yearly refits on earlier data, tested
  2014-2025): free and shrunk recalibrations were both worse out of sample (h = 21: +0.021 and +0.019 log
  loss, t 2.2), because the early fits had slopes above 1. Production stays.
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
- **Rates windows (A10).** Under a rule written first (R-RATES) no window beats the 63-session RMS through
  2025; longer windows lose for the 2-year (252 sessions: worse by 0.049, t 2.26 at h = 14). Through 2025 the
  2-year model over-forecast moves near 1 sigma sqrt(h) by about 0.04 (up moves, k = 1, h = 14: 0.271 against
  0.234) and under-forecast moves beyond about 2 (k = 2: 0.039 against 0.049; k = 2.5: 0.011 against 0.022). At
  origins where the 63-session RMS was at least 1.2 times the 252-session RMS, as now (1.25 on 12-10, the 86th
  percentile of 2000-2025; 30-year 1.24), the k = 1 forecast was calibrated (0.278 against 0.281), so the 0.04
  does not carry over to today. A 2-year recalibration would need its own pre-declared test. Each rates row's
  detail ends with `rms63/rms252`.
- **SPY.**
  - December low ladder (A10). SPY's options, through production's Q engine with intraday lows, imply 0.19 /
    0.26 / 0.36 / 0.49 / 0.67 / 0.875 for 650 / 660 / 670 / 680 / 690 / 700 (12-10 chains; flag
    `q_options_touch`). B1 is below the options at 650-670 (0.105 / 0.192 / 0.318), and its left tail is known
    to be thin after selloff days: through 2025, after selloff days, closes at least k = 1 trailing sigma
    sqrt(h) down happened 2.25 / 1.93 / 1.42 times as often as B1 forecast at h = 1 / 5 / 21. Polymarket matches the
    options at 650-660 and sits 0.05-0.07 above them at 670-680, in thin books. So part of the gap is B1's.
  - The ladder stays on B1 with a Brownian-bridge low (R-SPY: through 2025 the GJR engine's log loss at h = 21
    was lower by 0.027, t 1.25, short of the rule's 2). K1's own session lows are now kept, and the ladder's
    `other` is K1's touch probability
    (`K1_lows_challenger`: 0.143 / 0.224 / 0.342 / 0.496 / 0.684 / 0.887 on 12-10). A model that switches
    engine after selloff days would need its own rule, written first; it would not qualify now (after selloff
    days the GJR engine's log loss at h = 21 is lower by only 0.031, t 0.47).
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

These rows resolve from `outputs/edge/pressure_events.csv` (date, event, source, note, published_ny). A row
scores 0 only after `outputs/edge/pressure_checks.csv` records a news check covering its whole window. The am
run appends that check. From A10 (rows logged from 2026-12-14 00:00 New York on by engine pressure-1.2 or
later; rows of an earlier engine keep the old rule, so a merge after a run cannot reach back), a row is void when a
qualifying event was published at or before the row was logged: an am row is written the morning after its
origin, so an event of that evening, night or weekend lies in its window but was already known. Qualifying
means dated in the window, or, for a row priced on a "by <date>" contract (`oracle_one_junk_by_*`), dated on or
before its end. The publication time is `published_ny`; an event without it counts from 00:00 New York on its
date, so a date-only event dated on an am run's own day voids that run's rows even when it was published after
the run. The pre-open news check is therefore to record the publication time of every event it logs (a change to
the scheduled task, outside the repository).

## 6. Scoring and trust

- `python -m research.edge.scoreedge` resolves each row once its window is published. It scores the model,
  market and challenger columns with the binary log score and Brier score, and reports paired
  model-minus-market differences with a block bootstrap over origins.
- The standing promotion rule applies to the sizing decision (the exits). The pressure section gets the
  same tracker, labelled informational: per selloff episode, the mean log-score difference on the
  market-comparable pressure rows of the episode's 3:15pm run (else the next morning's am run, named for the
  episode day). An episode counts once every such row is resolved or void (A10).
- Rows logged before A10 are scored as logged. Beside them the scorer repeats the comparison, and the tracker,
  on the rows whose logged book passes the quote rule of section 1 (`pressure_market_clean`; liquidity is
  unknown for those rows). On 2026-12-10_am the mean model-minus-market gap is +0.066 on all 54 rows and
  +0.037 on the 33 clean rows; 47 of the 54 belong to the two rate ladders.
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

## 9. A11 challengers (track T4): R2 and the selloff state; S2 not logged

Engine pressure-1.3 (from the first run after A11's merge; its model_version adds
`ust2y_touch_ge:other=rw63_pathboot(R2)`). Two input changes come with it, both from A11 (e): the S&P 500 panel
refresh first drops the rows dated after the replaced file's last closed session (a ticker whose download failed has
no row there, never a pre-close one), and the scorer reads the Cboe and panel files only through the session that had
closed when each was fetched (capture cut).

Pre-registered in T4's RULE.md (written before any score). A candidate replaces production only with a mean log-score
gain > 0, decisive t >= 2 (the smaller of CR1 and Newey-West at the coarser clustering), a gain in every calendar year
and 90% coverage no worse; one that improves but fails a part is logged as a challenger. No production value changed:
an offline replay of the 2026-12-11 pm inputs (A10 vs A11, same seeds) differs only in the engine string, R2's `other`
cells on the 23 2y `touch_ge` rows and the `selloff_state` flags on the 9 `spy` and 3 `c9` rows
(`research/edge/results/a11/replays_1211pm.json`). The verifier reproduced every verdict below with its own code
(`research/edge/results/a11/verify_models.json`).

* **Selloff state** (flag on every `spy` and `c9` row): `selloff_state:on(<day>)` when the VIX close was >= 1.25 x the
  mean of its prior 50 closes on the origin (a pm run counts its live VIX) or within the 5 sessions before it, `<day>`
  the latest such session; else `selloff_state:off`. The series is this part's VIX closes (Cboe, filled from Yahoo) on
  NYSE sessions only, as section 10's is (fixed after verification: as built the Cboe file's non-session dates, e.g.
  2026-11-26, entered the prior-50 mean, giving 2026-12-10 a ratio of 1.2945 against section 10's 1.308). On
  2026-12-11 it was on (last 2026-12-10; the ratio at the 12-11 origin, with the pm run's live VIX, is 1.14 on NYSE
  sessions, 1.13 on the file's own dates).
* **S2, selloff-state path bootstrap: a challenger, not logged (A11, D-T4).** Pool: the standardized 21-session close
  and low paths of every state-S origin from 2004-04 whose window ends by FIT_END (1,124 origins, 78 episodes), scaled by
  the run's own B1 sd and S0, with SPY's dividend as a discrete drop; P = (E f + p_B1) / (E + 1), E the number of
  episodes. Ladder evidence vs B1's bridge (857 checks): +0.036 nats per event, t 3.47 by episode (63) and 3.74 by month,
  coverage 0.870 vs 0.658, but worse in 2013, 2017 and 2023 in every run (T4: 2013 -0.026, 2017 -0.016, 2023 -0.011;
  2022 about 0: -0.001 in T4's run, +0.0016 in the verifier's 4,000-path run), so only a challenger. It is not logged:
  the ladder's scored challenger slot (`other`) already holds A10's `K1_lows_challenger`, which scored the same on the
  ladder history (S2 minus K1_lows -0.00216, t -0.19 by episode, 2010-2025: T4's exploratory check after the decision,
  `results/a11/t4_explore_s2_vs_k1l.json`, quoted by the verifier), and a flag-only S2 would never be scored, so it could never build a record. The code that
  would log it (`s2_selloff_boot`) was removed before the merge. Its offline values on 2026-12-11 (rungs 650..700): 0.151,
  0.211, 0.304, 0.426, 0.593, 0.754 (B1 bridge 0.073, 0.142, 0.250, 0.402, 0.597, 0.820).
* **R2, rw63 standardized-path bootstrap** (`other` of every `ust2y_par touch_ge_X[_by_D]` row whose A10 `other` is
  empty, which is all of them; `other_name` `rw63_pathboot_challenger`). Pool: every session from 1990-04 whose 22-session
  path of standardized cumulative 2y changes ends by FIT_END (FRED DGS2 spliced with the Treasury CSV; 9,147 paths),
  scaled by the run's own trailing-63 RMS from its own anchor; P = (hits + 0.5) / (n + 1); by-date rows count the anchor's
  lag sessions as production does. A row whose window would end after the stored 22-session paths (anchor lag + h >
  22, e.g. lag 2 with h 21 after a bond-market-only holiday, about 3% of pm runs) keeps `other` blank and carries the
  flag `r2_window_short:<lag + h>/22` (fixed after verification; as built it used a shortened window, about 0.009
  low). Evidence vs rw63 (830 origins): +0.0052, t 2.02 by month in T4's run (NW, decisive;
  CR1 2.54); the verifier's runs give a decisive t of 1.86-1.92 (rw63's own score depends on its Monte Carlo seed), so
  'just past t = 2' is not robust. Coverage 0.897 vs 0.883, but worse in 4 of 10 years (2016 -0.004, 2017 -0.010, 2018
  -0.013, 2024 -0.002, in every run), and worse on the seen 2026 data (-0.0104, t -2.09 by month; not used for any
  choice), so a challenger only. On 2026-12-11:
  touch 5.06 at 1/5/21 sessions 0.005 / 0.048 / 0.273 (rw63 0.003 / 0.049 / 0.325); by 12-31: 5.00 0.263 (rw63 0.307).
  The scorer scores `other` beside the model, so R2 is scored with no further change.
* **Tested and rejected.** S1 (in state S, B1 and its bridge with the volatility multiplied by a fitted m_h) and S2 for the close rows and C9's SPY leg (vs the K1 proxy:
  -0.013, t -1.14 and -0.005, t -0.53 by episode; nothing changes for C9 or `close_le`), R1 (walk-forward logistic
  recalibration of the 2y rows: -0.0005, t -0.81). S1 also improved the ladder (+0.011, t 1.10) but is not logged: the
  rule logs only the larger-mean challenger. Seen 2026 (2 SPY episodes; not used): on the ladder S2 +0.076 and K1_lows
  +0.103 vs the bridge.
