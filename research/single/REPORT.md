# ANT single-stock study: report

Written 2026-12-15, before the open. Research only: nothing here places, changes or cancels an order, and no
size in this file is a recommendation. The plan was fixed in advance in `PREREG.md` (sections 0-7 and
Amendments 1-6; Amendments 7 and 8, written after the results, record errata, departures and changes to the
forecast log and its grading); every number below comes from code run on downloaded data. The scripts are in
`research/single/analysis/` and the checker's report is `CHECKER.md`. Failed ideas, with their numbers, are in
`FAILURES.md`; the event calendar with a trade or no-trade per date is `CALENDAR.md`.

Disclosure: this study was written by Claude, which Anthropic builds. It used no non-public information about
Anthropic and treated ANT like any other stock.

## Bottom line

1. **No tested edge at ANT's scheduled events.** Lock-ups, the research start, the Nasdaq-100 entry, year-end and
   the unlocks through Feb 2 have no rule that passed the pre-registered bar and applies to ANT. Every scheduled
   date in the calendar is "no trade".
2. **Two tier-1 effects passed, and neither applies to ANT.** The S&P 500 addition run-up (P3) happens almost
   entirely in the overnight gap after the announcement, so it cannot be traded, and ANT is not eligible for the
   S&P 500 until about Nov 2027. The overnight-minus-intraday premium of new listings (P10) is not shown for IPOs
   of ANT's size: the 6 listings of $3bn or more average -0.05% a day (t -0.29 across the 6 names; +0.08% a day,
   t 0.33, in P10's calendar-time form), and ANT's offering ($81.3bn, or $93.5bn with the underwriters' option)
   is larger than any IPO in the panel (the largest, SPCX, had base proceeds of $75bn, or $86.2bn with its full
   option).
3. **One conditional rule is promising in the panel and fails for ANT's case.** R1 buys a liquid stock at the
   close of a 10%+ single-name, non-earnings drop and holds 5 sessions. Across all listing ages it averaged +2.8%
   (299 trades, 86 episodes, episode t 2.69; median +0.47%, 52% up), but the rebound comes from repeat drops,
   names that had already had such a drop in the previous 65 sessions (+5.1%, t 3.07). ANT has never fallen 10%
   in a day, so its next qualifying drop would be a first drop, and first drops show no rebound: -0.5% (123
   trades, 48% up, t 0.58), and -5.0% in young listings like ANT (12 trades, t -1.08). The first-drop split was
   found after the results, and R1 itself was chosen after the tier-2 grid was seen (PREREG Amendment 8). The
   base case for ANT is no trade; rows 103 and 104 log the rule as dated forecasts, graded if it triggers. The
   first-report run-up (P6) is the other promising result (27 episodes, t 1.95; 25 and t 1.99 under
   Amendment 5 exactly), logged as row 102.
4. **The calm/volatile test.** Only R1's mean is positive in both regimes. In calm markets most trades lose
   (median -0.85%, 48% up; 217 trades, t 1.76); in volatile markets 63% are up (82 trades, t 1.64), and most of
   that is market beta (hedged +1.2%, t 1.09). Neither regime is significant on its own, and the two do not
   differ significantly (Welch t 0.49). First drops lose in calm markets (88 trades, 44% up, -1.8%). The effect
   sits in clustered theme selloffs: two episodes carry 58% of the summed returns, an isolated drop averages
   +0.8% (t 0.74), and it is stronger in 2025-26 than in 2022-24, which is not what a stable effect looks like.
5. **The real-world price model does not beat simple benchmarks out of sample** on 76 earlier IPOs, so its gaps
   from option-implied odds are not an edge. Option prices are close to the model's volatility forecast (Jan-Mar
   ATM IV 0.76-0.79 vs a seasoned-vol forecast of 0.76 and median realized-vol forecasts of 0.76-0.79), so
   options add no edge either way.
6. **Vehicle math.** For any directional view held more than a few sessions, ANT stock beats ANUU per unit of
   risk: ANUU loses about 2.1% of log return over 5 sessions and 12% over 30 at ANT's current 102% volatility, and
   ANDD three times that. Shrinking Kelly by 1 - 1/t^2 for estimation error trims a size by 19% at t 2.27 (the
   final test's ANT-like calm cohort) and by 5% at t 4.65 (S8), and zeroes it only when t is 1 or less; half Kelly
   then halves what remains.

## 1. Question, data, method

- **Question** (PREREG section 0): a positive-expectancy rule for one stock and its 2x funds and listed options
  around scheduled events through Feb 2027, and the growth-optimal vehicle and size for any view.
- **Panels, 2022-01-03 to 2026-12-11:** 34 US IPOs with base proceeds of $1B or more (33 with usable prices; 77
  priced names with the $0.5-1B robustness tier); Nasdaq-100 and S&P 500 additions and deletions with
  announcement and effective dates; 199 US single-stock 2x funds (176 long, 23 inverse) with their underlyings;
  the project's 134-name AI universe.
- **Event dates:** filings (S-1/424B4 lock-up terms, 8-K), index-provider notices and two agreeing sources;
  dates with only an assumed day are a robustness panel. ANT's own facts are in `CALENDAR.md` with sources.
- **Inference:** episode-level (events whose day 0 falls within 5 sessions form one episode, non-chaining);
  Holm across the 11 pre-registered tier-1 tests; "tested" needs Holm p <= 0.0228 (one-sided, |t| = 2) and at
  least 12 episodes. Tier 2 (the 10%+ move grid) can be at most "promising".
- **Regimes:** calm if VIX < 20 at the entry close, volatile if 20 or more. Dec 14 was volatile (VIX 24.50;
  QQQ 631.80 below its 200-day average of 686.23).
- **Fills:** entries at the close; GTC sells fill at the limit, or at the open when the open gaps through;
  stops trigger on a close; 5 bp a side for stocks and the measured all-in cost for 2x funds.

## 2. Tier 1: the pre-registered tests

Estimate = mean abnormal return per episode (P10: per day; P11: daily alpha, -28% a year; the median new listing
lost 24% against QQQ from session 20 to 120). Holm over all 11.

| ID | Event and window | Estimate | Episode t | Episodes | Holm p | Label | Checker |
|---|---|---|---|---|---|---|---|
| P1 | Lock-up release, CAR[-5,+1] (predicted negative) | +0.59% | 0.31 | 25 | 1.000 | failed | reproduced |
| P2 | Nasdaq-100 add, announcement to inclusion close | +1.87% | 1.93 | 22 | 0.278 | promising | 94% of it is the announcement gap; days -3..0 give +0.28% (t 0.26) |
| P3 | S&P 500 add, announcement to inclusion close | +4.47% | 4.81 | 42 | 0.0001 | **tested** | untradable: about 90% is the overnight gap; Holm 1.0 on the tradable window; ANT not eligible |
| P4 | Index add, CAR[+1,+10] after inclusion (predicted negative) | -0.81% | -0.66 | 52 | 1.000 | promising | does not survive cleaning (rests on two names) |
| P5 | Research initiation, CAR[-5,0] (predicted positive) | -2.42% | -1.28 | 26 | 1.000 | failed | reproduced |
| P6 | First report after the IPO, CAR[-5,-1] | +1.74% | 1.95 | 27 | 0.278 | promising | survives, thin |
| P7 | Fear trigger, AI basket 10-session excess return | +3.25% | 1.67 | 11 | 0.443 | promising | next-close entry +1.23% (t 0.40) |
| P8 | Non-earnings 10%+ moves, signed CAR[+1,+5] (predicted reversal) | -0.01% | -0.03 | 206 | 1.000 | promising | flips sign under cleaning |
| P9 | Earnings 10%+ moves, signed CAR[+2,+20] (predicted drift) | +0.37% | 0.60 | 166 | 1.000 | promising | does not survive |
| P10 | New listings, sessions 2-60: overnight minus intraday | +0.41%/day | 3.41 (Newey-West, 867 days) | 33 names (28 episodes) | 0.003 | **tested** | borderline: t 2.82 (Holm 0.024, above the 0.0228 bar) without one name, BETA; about zero in large IPOs |
| P11 | New listings, sessions 20-120, calendar-time alpha | -0.11%/day | -1.27 (Newey-West, 995 days) | 33 names (28 episodes) | 0.615 | promising | a 2026 effect |

E[max |z|] of 11 pure-noise tests is 1.92; the two-sided Bonferroni bar is 2.84. Companions (not tested): after a
lock-up release, CAR[+2,+10] -4.2% (t -1.70, 24 episodes); after a research start, CAR[+1,+10] +1.9% (t 0.71);
the first report's day-0 |AR| is a median 2.88 times the name's median |AR| (the registered companion; the raw
median |AR| is 5.9%). A lock-up dose-response fit (13 events, 9 episodes) has the wrong sign and includes one
release that never triggered; it is not a test result, but it scales the price model's lock-up overlays
(x0.66-0.89, and zero for the Feb 26 unlock), and without that scaling the model's logged odds would differ by up
to 2.5 points.

## 3. Strategies as trades (2022-26, non-chaining 5-session episodes)

Time exits, entry at the close. Mean, median, losers and worst are per trade; t is the episode t.

| Strategy | Trades | Episodes | Mean | Median | Lost | Worst | t | t calm | t volatile |
|---|---|---|---|---|---|---|---|---|---|
| S8 buy after a -10% non-earnings day, stock, 5 sessions (all names) | 3916 | 195 | +3.25% | +0.89% | 47% | -70% | 4.65 | 3.23 | 4.17 |
| S8 same, 2x long | 3916 | 195 | +6.06% | -0.61% | 51% | -100% | 4.10 | 2.96 | 3.79 |
| S6 first-report run-up, stock, d-6 to d-1 | 33 | 28 | +2.95% | +1.20% | 42% | -5.1% | 2.39 | 1.92 | 1.40 |
| S6 same, 2x long, fixed exits (best t of the three exit rules; time exits +5.10%, t 2.07) | 33 | 28 | +6.50% | +6.21% | 36% | -15% | 3.05 | 2.28 | 2.17 |
| S7 AI basket after a fear trigger, stock, 10 sessions | 1399 | 11 | +4.62% | +3.32% | 35% | -56% | 2.29 | - | 2.29 |
| S3 S&P add, tradable window (day a close to d0) | 72 | 42 | +1.13% | +1.14% | 42% | -21% | 1.07 | 0.40 | 1.26 |
| S5p after a research start, d0 to d+10 | 33 | 26 | +1.24% | -1.76% | 52% | -24% | 1.04 | 0.62 | 0.99 |
| S2b Nasdaq-100 add, last 4 sessions | 42 | 22 | +1.33% | +1.39% | 43% | -12% | 0.60 | 0.51 | 0.33 |
| S1 lock-up, 2x inverse, d-6 to d+1 | 35 | 25 | -2.10% | -4.63% | 63% | -65% | -0.56 | 0.40 | -1.91 |
| S1r lock-up robustness panel, 2x inverse | 68 | 39 | -6.15% | -5.19% | 65% | -65% | -1.43 | -0.32 | -3.05 |
| S9 follow +10% earnings days, d+1 to d+20 | 1278 | 150 | +1.12% | -0.68% | 52% | -71% | 0.81 | -0.41 | 1.36 |
| S9 follow -10% earnings days with the inverse fund | 1080 | 146 | -5.79% | -7.55% | 61% | -100% | -0.71 | -0.35 | -0.53 |
| S8 fade +10% non-earnings days with the inverse fund | 6366 | 201 | -1.58% | -1.87% | 53% | -100% | 1.01 | 0.58 | 0.23 |

The S7 row has 11 episodes (all volatile by construction), below the 12-episode bar; the S6 rows have 28, which
pass it but come from 33 reports and a test (P6) that is only promising. The S8 all-names row includes penny and
illiquid names, which carry much of it: without names trading under $10M a day or priced under $5, the checker's
episode mean falls by about 45% (+3.91% to +2.17%, t 4.64 to 3.23) and its trade mean from +3.28% to +2.80%
(K2-6e); its tradable, liquid version is R1 below. The t column is computed on episode means, which can differ in
sign from the trade mean when a few large episodes dominate. Capacity: a $10,000 position is at most 0.012% of the
median event's average daily value traded (S6; 0.001-0.007% for the other strategies); the binding limit for the
2x funds is fund assets (ANUU $37.0M, ANDD $35.2M).

## 4. The drop-rebound rule (R1) and the final calm/volatile test

R1: a 10%+ close-to-close fall on a non-earnings session in a name whose 20-session average dollar volume to day
-1 is at least $1B, with QQQ above -2% that day (a single-name drop); buy at the close, sell at the close 5
sessions later.

| Cut (stock, 5 sessions, gross) | Trades | Episodes | Mean | Median | Up | Episode t |
|---|---|---|---|---|---|---|
| All listing ages (pre-registered liquidity window) | 299 | 86 | +2.79% | +0.47% | 52.2% | 2.69 |
| Seasoned listings (250+ sessions) | 273 | 83 | +3.44% | +0.53% | 52.7% | 2.89 |
| **Young listings (< 250 sessions), ANT's class** | 26 | 19 | **-4.04%** | -3.86% | 46.2% | -1.03 |
| Calm (VIX < 20) | 217 | 59 | +2.02% | -0.85% | 47.9% | 1.76 |
| Volatile | 82 | 32 | +4.84% | +3.61% | 63.4% | 1.64 |
| First drops (none in the same name in the previous 65 sessions), ANT's case | 123 | 54 | -0.47% | -0.77% | 48.0% | 0.58 |
| Repeat drops | 176 | 64 | +5.07% | +0.72% | 55.1% | 3.07 |
| **First drops in young listings** | 12 | 10 | **-4.95%** | -5.00% | 41.7% | -1.08 |

- **First drops.** ANT's largest one-day fall since listing is -8.5% (2026-11-20, 17 sessions of history), so
  its next qualifying drop would be a first drop. First drops show no rebound; they lose in calm markets (88
  trades, 44% up, -1.80%) and gain in volatile ones (35 trades, 57% up, +2.89%). Weighting each drop by the
  number of 65-session windows in which it is the first gives 49.0% up and +0.25% (young: 41.1%, -4.96%). This
  split was found by the adversarial review after the results, so it is post hoc; rows 103 and 104 log it before
  the Dec 15 open and supersede rows 100 and 101.
- **Calm and volatile.** Only the means are positive in both regimes. With pooled episodes labelled by their
  first drop: calm 55 episodes, t 2.24; volatile 31, t 1.48; Welch t of the difference 0.49.
- **Concentration.** Only 32% of R1 trades were the only liquid 10%+ drop that day; those 95 averaged +2.15% (t
  1.44). Isolated drops (the only liquid drop, and at most 5 drops in the whole panel that day) averaged +0.83%
  (68 trades, t 0.74). The episodes starting 2025-01-10 and 2026-11-24 carry 37% and 21% of the summed
  returns; without them the median is -0.15% and 49.5% of trades are up (t 2.36). Episode t by year: 2022
  -0.13, 2023 +1.76, 2024 +0.74, 2025 +2.21, 2026 +1.66.

From the final test (all ADV >= $1B drops, before the QQQ filter, with dollar volume averaged through day 0
rather than the registered day -1; `solution_test.txt`; under the registered window the checker's K2 re-run gives
the ANT-like cohort t 2.40 calm on 59 episodes and 1.93 volatile on 39):

- **Both regimes, ANT-like cohort** (liquid and 60-session vol of 60% or more): calm +1.89% (t 2.27, 60 episodes);
  volatile +6.47% (t 2.16, 40 episodes). QQQ-hedged: +1.37% overall (t 2.46); volatile hedged +1.19% (t 1.09), so
  in volatile markets the rebound is mostly the market's.
- **Broad vs sector selloffs (all names):** broad selloff +7.2% (t 3.94); sector-only +5.0%; no selloff +1.7%.
- **Single-name vs market-wide drops** (an exploratory split, `market_split.txt`): liquid single-name +2.68% (t
  2.47, hedged t 2.18); ANT-like market-wide +5.74% but t 1.31 on 28 episodes, and QQQ-hedged t -0.11: a
  market-wide drop's rebound looks like beta.
- **Time:** ANT-like 2022-24 +0.86% (t 0.97) vs 2025-26 +4.80% (t 3.35); two episodes (2026-10-30 and
  2026-11-20) give about half of the liquid returns.
- **Fill:** buying at the next open instead of the close keeps +2.33% (t 2.84) of the ANT-like +4.12%; about 43%
  of the liquid trade mean (about 17% of the episode mean) is the first overnight gap, so the rule needs a
  market-on-close order decided before 4 pm.
- **Walk-forward sizing** (half Kelly from prior episodes only, shrunk by 1 - 1/t^2, capped at 25%, at least 12
  prior episodes): ANT-like stock grows 1 to a median 1.75x over 2022-26 (5-95%: 1.36-2.25), median max
  drawdown -12.6%. In-sample full Kelly is an exposure of 1.5x capital, which says the sample is short and clean,
  not that a 1.5x bet is safe.
- **What can break it** (checker K2): survivorship (failed banks are missing; a collapse stress takes the liquid t
  to 0.7-1.7); a hindsight universe (names selected at the time give t 2.97 and an episode mean of +2.32%,
  against 4.64 and +3.91% for all names and 5.04 and +4.96% for names known only with hindsight; liquid at-time
  t 2.69 survives); and the young-listing split, which the checker found after the results were seen (post hoc,
  but it is ANT's class).

Tier 2 (360 cells of the 10%+ move grid, 60 months): Romano-Wolf StepM rejects 8 cells at 10%; the best cell
(non-earnings down moves, no filter, days 1-5, long) has episode t 4.37 but a deflated Sharpe ratio of 0.22 (the
chance it beats the best of 360 noise trials) and a probability of backtest overfitting of 0.29. Choosing the
best cell on four years and testing on the fifth gives held-out means of -0.4% (2022), -4.0% (2023), +13.6%
(2024), +2.7% (2025) and +1.2% (2026). R1 itself combines two filters (at least $1B of daily volume, QQQ above
-2%) chosen after the grid was seen; it is not a grid cell, so these corrections do not cover it.

## 5. ANT in real-world vs market odds

- **The price model (ant-p1.0):** GJR-t daily variance, Kou jumps for gaps, separate overnight and intraday
  parts, Brownian-bridge highs and lows; fitted on the IPO panel; ANT's seasoned volatility drawn from a panel
  regression (median 0.762, 80% range 0.51-1.14); 6% a year drift plus event overlays. 40,000 paths to Mar 19.
- **Out of sample on 76 earlier IPO forecasts (32 clusters):** 45-session CRPS 0.1759 vs 0.1768 for a lognormal
  benchmark at the IPO's own vol over sessions 2-17 and 0.1755 for one at the regression's median vol (no
  better); mean PIT 0.44 (leaning optimistic, weak evidence; 0.53 in volatile markets, ANT's regime); 90% bands
  cover 86%. For a +20% target and a -15% stop over 45 sessions, the stop came first 51% of the time against 42%
  predicted (the two benchmarks predicted 42-45%), and 56% against 44% in volatile markets (18 forecasts); the
  target came first 36% of the time against 38%.
- **Market odds:** SVI smiles fitted to the Dec 14 close chain give Breeden-Litzenberger probabilities; path
  quantities come from martingale paths tilted to reprice the chain. ANT at $123.21: P(close >= $123.21 on Jan
  29) is 0.405 for the model and 0.489 for the market; P(+20%) 0.178 vs 0.214; P(-15%) 0.359 vs 0.283. The model
  gives a lower chance than the market of closing at or above $123.21 on all six dates, though a higher chance of
  +20% on Dec 18 and Dec 31. The checker splits the gap at Jan 29 and Mar 19 into about 50-60% event overlays
  (lock-up and index priors that were never tested out of sample), about 40% the market's heavier left tail and
  about 10% higher volatility; the out-of-sample test says none of it should be trusted.
- **How exact the market numbers are.** The exit values in rows 083-098 use the optional-stopping formula and
  are within about 0.1%. Other market path quantities are not: forwards between the fitted dates drift by up to
  0.26%, the window rows 071, 072 and 102 sit 0.09-0.16% below the carry, and Monte Carlo error is 0.14-0.49% on
  values and about 0.6 points on odds. Every logged model number includes the untested event overlays.
- **Exits to Jan 29, stock +20%/-15%:** target first 0.384 (model) vs 0.387 (market); stopped 0.484 vs 0.437;
  expected return -0.93% vs the fair +0.11%. The market and the model agree on the target odds. Neither the study
  nor the checker splits the model's extra stop-outs; of its 8.4-point lower chance of closing at or above $123.21
  on Jan 29, the checker puts 5.0 points on the event overlays, 3.2 on shape and 0.7 on higher volatility, while
  the base drift (+6% a year) adds 0.5 the other way.

## 6. Vehicle and size mathematics

- **Daily-reset funds.** NAV_t = NAV_{t-1} (1 + L r_t + (1 - L) r_cash - c). The log return is L times the
  stock's minus L(L-1)/2 times realized variance, so a +2x fund is short 1 unit of variance and a -2x fund short
  3 units, with nothing collected for it. Measured all-in cost (fees, financing spread, tracking): median 11.8% a
  year for +2x funds and 14.9% for -2x (199 funds; slope of actual on predicted drag 1.10 and 1.00).
- **ANT now:** at 101.7% realized volatility (16 returns since listing), ANUU gives up about 2.1% of log return
  over 5 sessions and 12% over 30; ANDD 6.2% and 37%. At the seasoned 76% forecast: 1.2% and 6.9% (ANUU), 3.5%
  and 21% (ANDD).
- **Growth-optimal exposure** for a view with excess return m and variance s^2 over the hold is f* = m / s^2;
  with an estimated m, the expected-growth-maximizing fraction shrinks by about 1 - 1/t^2, and half of that is
  used. A 2x fund reaches a given exposure with half the cash, but its variance drag and costs are paid on the
  whole exposure, so it beats the stock only for holds of a few sessions and only when cash is the constraint.
- **Options.** A long call or put buys variance at the implied level; a covered call or cash-secured put sells
  it. ANT's Jan-Mar ATM implied vols (0.76-0.79) sit on the model's seasoned forecast (0.76) and its median
  realized-vol forecasts (0.76 to Jan 29, 0.79 to Mar 19; rows 074-075), so neither side has a variance edge; a
  directional edge is cheaper to carry in the stock. Quotes priced mainly off the model's tail (under $0.25, or
  under 5% to finish in the money) are flagged but not removed from the vehicle ranking by growth (the top-ranked
  vehicle for Dec 18, a $160 call at $0.10, is one).
- **Leveraged-fund rebalancing at the close** is about $13.3M per 1% move in ANT across all ANT funds (0.069% of
  daily volume): too small to trade against.
- **Exits.** In a fair game no exit rule changes expected value (optional stopping); exits only reshape the
  outcomes. Scaling the exits with leverage (+20% x L, -25% x L) changed the odds of the target and stop and also
  the expected return: for ANUU to Jan 29 it is -0.37% with +20%/-15% exits, -2.55% with the same exits scaled
  (+40%/-30%) and -3.63% with +40%/-50% under the model, and -0.25%, -0.58% and -0.75% at fair value, where the
  gap is the fund's costs over a longer expected hold (5, 15 and 20 sessions). Before costs no exit rule adds fair
  value, so every rule's edge must come from its entry.

## 7. The forecast log

`outputs/single/forecasts.csv` holds 104 rows (79 logged on Dec 14, 25 on Dec 15, all before the Dec 15 open):
terminal odds on six dates, exits, event windows, realized volatility, the drop-rebound trigger and its outcome,
and the first-earnings run-up. Each row carries the model's number and the model version, and the market's number
where one exists: the trigger rows 076, 077 and 099 have none, and the conditional rows get theirs from a snapshot
at the trigger close. Most Dec 15 rows supersede earlier ones where the checker found a fault: the Jan 29 market
odds (the weekly quotes were too wide to read), the market's expected exit returns (now the optional-stopping fair
value), the trigger's earnings session (Feb 25, where the paths put it), the conditional's definitions, and (rows
103-104) the first-drop numbers; each of these rows names the row it replaces, while rows 101 (the young-listing
version of row 100) and 102 (the first-report run-up) are new. If the announced first-report date falls on the
other side of a row's window from Feb 25, the row is void (PREREG Amendment 8). `research/single/grade.py` grades
each row once its outcome is final (Brier and log loss for the model and, where the row has one, for the market's
number; for the 32 exit rows that give an expected return, the squared error instead); a scheduled task outside
the repository runs it at 5:23 pm ET each weekday, and `grade.py` counts the day's own session only when it runs
after 4:30 pm ET. Nothing here sizes a trade until rows like these beat the market's odds over at least 12
independent episodes with |t| >= 2.

## 8. What would change the conclusion

- A drop in ANT that meets R1 (rows 103-104, and the superseded 100-101, resolve 5 sessions later): one
  outcome, so it informs but cannot decide.
- The first-report date: if announced, row 102's window is fixed or voided and the run-up (P6) gets its single
  live test.
- More first drops: the first-vs-repeat split (-0.5% vs +5.1%) decides whether R1 says anything about ANT,
  and it rests on 123 first drops.
- A larger young-listing sample: the young-vs-seasoned gap in R1 (-6.5 points, bootstrap p 0.004, on row 079's
  liquidity window through day 0; -7.5 points, not bootstrapped, on the registered window of rows 100-101) is the
  single most decision-relevant number and rests on 26-34 trades in 10-12 names.
