# Levered-fund round: report

2026-12-15, America/New_York. Research only. Nothing here is an order or a live rule, and no backtest becomes one by
itself. Money is per $10,000. All paths are relative to `research/levered/`; large per-trade and daily files are not in the repo (the code rebuilds them from the price data). Every number below comes from a
script in `code/`, `checker/` or `adversarial/`; the file is named next to it.

DEV = 2022-01-03..2025-06-30 (fitting and selection). HOLDOUT = 2025-07-01..2026-11-27 (read once, finalists only).

## 1. Bottom line

1. **Nothing is "tested".** No strategy, theorem rule, ML model or exit passed the out-of-sample bar (at least 12
   independent episodes and |t| >= 2 after Holm). So this report gives **no position size** to any rule from this
   round: $0 per $10,000.
2. **The theorems now generate strategies (criticism 1).** Ten theorem rules were built (Kelly/Merton exposure,
   volatility-managed exposure, 200-day leverage timing, volatility pumping, Shannon's demon, Kelly sizing of the
   prior round's drop signal). On DEV **all nine always-in-market rules grew less than simply holding the stock**
   (by 6.5% to 34.3% a year). The theory itself held: the daily-reset fund identity fits 69 actual funds with slope
   1.009 and R^2 0.995.
3. **GitHub ML models were searched and tested (criticism 2).** 25 candidates were reviewed; 9 were rebuilt from
   their papers and repositories and tested walk-forward. **8 of 9 were killed on DEV.** The survivor (random
   forests into the Merton rule, Pinelis and Ruppert) became a finalist only with a drawdown circuit-breaker, and an
   adversarial check showed that result hangs on one re-entry date (2025-04-08). Its HOLDOUT read was **NOT RUN**
   (time).
4. **Exits (the owner's principle).** No exit rule passed its controls out of sample. On DEV, no event exit beat both
   the matched-holding-time control (C1) and the random-exit placebo (C2) under resting orders, and the one drawdown
   breaker that beat its placebo (on M03) rests on one re-entry date. Across exit rules, mean log return per trade fell by 0.40% per extra session held
   (R^2 0.78), which is what optional stopping predicts when exits only change the holding time. The R1 drop
   signal's selected exit (a volatility-scaled bracket on Kelly-sized trades, T10) **lost money on HOLDOUT** (-0.45 a
   year per session held) and the plain 5-session time exit beat it under every cadence.
5. **One stock.** The DEV rule picked **MU / MUU** under the ML finalist. HOLDOUT confirmation is **NOT RUN**, and
   the pick fails the plan's own next-close sensitivity on DEV. Treat it as no pick.
6. **What a 2x fund is good for:** only for exposure above the 25% name cap, and only when the stock's log drift
   beats its variance plus the fund's carry (at 55% volatility: an arithmetic drift above about 58% a year). No
   model here could forecast that. Over HOLDOUT, holding the +2x fund lost 58% a year against its stock across 157
   names (t -1.68), while MUU beat MU (+237% vs +152% a year, log) in a strong up-trend.

## 2. What the checks found and what was fixed (2026-12-15, 17:53-18:05 ET)

Two independent checkers re-derived the numbers from their own code; an adversary attacked the finalists. Every
reported number they re-derived reproduced. The confirmed findings that changed a number were fixed and re-run
(same finalists, no re-selection). Before/after: `results/fixes_before_after.csv` (`code/fixes_record.py`).

| Finding | What was wrong | Fix | Before | After |
|---|---|---|---|---|
| H-1 | HOLDOUT first-passage P1 drift used HOLDOUT trades too | `code/theorems_t10_holdout.py` now reads the DEV value (PREREG 7.7) | P1 target 46.0%, stop 39.5% | P1 target 50.6%, stop 35.2% |
| H-2 | "-0.11% per trade vs X0" was per episode | `code/holdout_report.py` reports both | -0.11% "per trade" | -0.11% per episode (t -0.15); **-1.05% per trade** |
| H-3 / ADV-8 | MU "20% of fund sessions synthetic" was a share of all sessions | report both shares | 20% | 20% of all sessions; **35% of fund-held sessions** (TSM 30%, NVDA 0%) |
| H-4 | trades per year used the full-block span only | whole HOLDOUT span | 138.8 / yr | 131.0 / yr (124.5 for full blocks only) |
| ADV-10 | K left out the 7 M03 100-tree sensitivity runs that were seen | Amendment 1: K = 292 | DSR 0.0037 / 0.159 | DSR 0.0036 / 0.158; smallest all-K Holm p 0.229 -> 0.235 |

Only the P1 columns changed in the re-run; every trade and every other statistic was identical (max difference 0). The
checker's own Monte Carlo with the DEV drift had predicted 50.5% / 35.3% (`checker/fp_check.json`).

**Process incident, disclosed.** The first re-run for H-1 omitted the `--only` filter, so the script also computed
the 22 non-finalist T10 exit combinations on HOLDOUT. Their output folders were deleted, nothing was selected or
reported from them, and a second run with the filter (the same 4 combinations as the original read) produced the
outputs used here. The read log records both runs and a note (`results/holdout/holdout_reads.log`); the accidental
log is kept only for audit (`logs/T10_holdout_fixH1_ACCIDENTAL_ALL26_NOT_FOR_USE.log`). No label depends on it.

Documented, no number changed: CHK-1 (the T10 finalist's C2 gate is thin: 0.895-0.97 over 20 other seeds), CHK-2
(for R1 rows the C3 gate equals G_half > 0), CHK-3 (per-pair drag slopes, section 9), CHK-4 (X2 uses an EWMA of
simple returns), CHK-5 (per-name hold-stock in `ml_paths_summary.csv` includes the partial block 41; `per_pair.csv`
uses full blocks), CHK-8 (HOLDOUT was read before the checker re-applied the selection; it matched), H-5 (gap
slippage is measured against the stop level), H-6 (C3 held the +2x fund in 237 of 3,700 random entries, 33 of them
synthetic; with C3 scaled to each trade's own size the main test is +0.77% per episode, t 0.82, p 0.21), H-7 (the
main t ranges 0.20-1.08 over other C3 seeds), H-8 (the trades file's `block` column is the entry block; the report
uses exit blocks), H-9 (the read log lives in `results/holdout/`), ADV-2, ADV-3, ADV-5, ADV-7, ADV-11 (sections
below). Amendment 2 in PREREG.md records the clarifications.

**OPEN (confirmed, not fixed in time):** ADV-1 (the finalist's calendar fragility; it is a finding about robustness,
not a bug; its effect is in sections 1 and 6). ADV-4 (T10's sizing formula adds v/2 to the shrunk drift, so every
trade gets at least 0.25 of the sleeve even with no evidence; removing it would shrink T10's exposures and its
losses on HOLDOUT; the verdict cannot change because T10 already lost). ADV-9 (X7 breaker fills on actual-fund legs
use the stock bar mapped through exposure; 2 of 299 exits fill at a fund price the fund never traded; immaterial).

**Not acted on (unconfirmed):** CHK-6 (X7 peak convention; the team's convention reproduces all 299 exits), CHK-7
(0.1% gap in M03's excess from the checker's cost-free benchmark), CHK-9 (checker's own fund set), ADV-6 (the
"just leverage" attack failed: at matched exposure the excess is unchanged), ADV-12 (no look-ahead found).

## 3. Theorems turned into strategies (criticism 1)

Source math and every formula: `docs/survey_math.md` (25 theorem rules with predictions). The ten that became
pre-registered strategies (PREREG section 5) ran on the T pool: 131 names, 26 full DEV blocks from 2023-04-05.
Holding the stock grew 28.4% a year (log); holding the +2x fund 4.2%.

| Id | Theorem -> rule | DEV log growth vs hold-stock (block t) | Calm / volatile blocks | Note |
|---|---|---|---|---|
| T01 | [Kelly](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) / [Merton](https://doi.org/10.2307/1926560) frontier, EWMA variance, prior drift 0.10 | -18.0% (-0.88) | +5.5% / -96.3% | never holds the fund |
| T02 | Same, [HAR-RV](https://doi.org/10.1093/jjfinec/nbp001) variance | -20.3% (-0.95) | +3.7% / -100.5% | never holds the fund |
| T03 | Same, [Thorp](https://doi.org/10.1016/S1872-0978(06)01009-X)-shrunk trailing drift | -12.9% (-0.78) | +4.7% / -71.7% | +11.2% vs hold fund |
| T04 | Volatility-managed exposure ([Moreira and Muir](https://doi.org/10.1111/jofi.12513)) | -7.8% (-0.79) | -6.1% / -13.7% | best information ratio |
| T05 | 200-day rule, fund or cash ([Gayed and Bilello](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701)) | **-34.3% (-2.48)** | | significantly worse; median-run drawdown -61% |
| T06 | 200-day rule, fund or stock | -22.2% (-1.30) | -37.2% / +27.5% | |
| T07 | 200-day rule, stock or cash | -12.8% (-1.10) | +1.1% / -59.1% | |
| T08 | Volatility pumping, 50% fund / 50% cash | **-6.5% (-4.16)** | | shortfall = half the fund carry, as the identity predicts |
| T09 | Shannon's demon, 50% stock / 50% cash ([Fernholz and Shay](https://www.econbiz.de/Record/stochastic-portfolio-theory-and-stock-market-equilibrium-fernholz-robert/10005302524)) | -9.3% (-0.74) | +4.4% / -54.9% | |
| T10 | Kelly size and vehicle for the R1 drop signal | event rule, see section 5 | | lost on HOLDOUT |

Files: `results/dev/theorem_paths_summary.csv`, `results/dev/Txx/`. Code: `code/theorems_paths.py`,
`code/theorems_t10.py`. T-pool PBO 0.652 (above 0.5, so any T finalist would be capped at "promising"; none was
eligible).

What the math predicted and what happened:

- **The daily-reset identity ([Avellaneda and Zhang 2010](https://doi.org/10.1137/090760805)) holds.** 69 actual +2x
  funds on DEV: actual vs predicted log growth slope 1.009, intercept -0.051, R^2 0.995; median carry 12.8% a year
  (`results/benchmarks_dev.json`). Fund minus stock vs the predicted gap m - 1.5v - 0.122 across 40 funds: slope
  1.086, R^2 0.969, same sign in 92.5%.
- **Kelly with an honest drift never uses the fund.** At these names' volatility (45-80%), growth-optimal exposure is
  below 1, so T01 and T02 held 0.26-0.33 of the sleeve. That under-holds in rebounds, which is why they lose in
  volatile blocks and lose to the stock overall. The math said this would be decided by the period's realized drift,
  and DEV's drift was high (28% a year).
- **Volatility timing gains are small** (survey: -1.6% to +2.0% a year at matched exposure). T04 came closest but is
  still -7.8% a year.
- **Trend-timed leverage whipsaws on single stocks.** T05 lost to the stock with t -2.48.
- **Volatility pumping through the fund costs half the carry,** exactly as predicted (-6.5% vs 0.5 x 11.8%).

## 4. ML models from GitHub (criticism 2)

25 candidates were reviewed (`docs/survey_ml.md`; links in `docs/SOURCES.md`). Nothing downloaded was executed:
each method was read and rebuilt in our code. Torch and TensorFlow models could not run here (no torch; the CPU wheel
is not on PyPI), so the foundation models (Chronos-Bolt, TimesFM, Moirai, Lag-Llama, Kronos) were not run.

All nine ran on the M pool: 131 names, 15 full DEV blocks from 2024-03-07, walk-forward with monthly refits, a
purge and a 5-session embargo. Holding the stock grew 18.5% a year; holding the +2x fund -25.1%; the 200-day rule
(T05, benchmark B3) -36.7%. Kill rules: out-of-sample R^2 <= 0, or not beating both hold-stock and T05.

| Id | Model (source) | DEV vs hold-stock (block t) | Forecast quality | Verdict |
|---|---|---|---|---|
| M01 | qlib LightGBM on Alpha158 ([repo](https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM)); sklearn stand-in | -24.3% (-1.40) | R^2 -0.038; IC 0.002 | killed (both rules) |
| M02 | Deep Momentum Network ([paper](https://arxiv.org/abs/1904.04912), [repo](https://github.com/kieranjwood/trading-momentum-transformer)); MLP stand-in | -3.5% (-0.18) | R^2 <= 0 | killed (both) |
| M03 | Random forests into Merton ([Pinelis and Ruppert](https://arxiv.org/abs/2003.00656)) | +1.9% (0.13) | R^2 +0.002 (CI spans 0) | passes kill rules; fails volatile blocks (-28.0%) |
| M04 | 2-state Markov switching ([hmmlearn](https://github.com/hmmlearn/hmmlearn) method, statsmodels) | -11.0% (-0.49) | | killed (growth) |
| M05 | Statistical jump model, Kelly ([paper](https://arxiv.org/abs/2402.05272), [repo](https://github.com/Yizhan-Oliver-Shu/jump-models)) | -17.1% (-0.81) | | killed (growth) |
| M06 | Same jump model, faithful 0/1 rule | -9.9% (-0.46) | | killed (growth) |
| M07 | GBDT volatility forecast into Kelly | -14.1% (-0.42) | QLIKE 0.347 vs HAR 0.401 | killed (growth) |
| M08 | Fitted Q-iteration ([Ernst et al.](https://www.jmlr.org/papers/v6/ernst05a.html)), stand-in for [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | -20.5% (-2.35) | | killed (growth) |
| M09 | Direct 3-class policy (cash / stock / fund) on M01's features | -49.0% (-2.78) | | killed; 0 of 65 exit combinations eligible |

Every ML variant beat the 200-day rule on DEV (by 6.3% to 57.1% a year, t 0.20 to 1.68), because T05 was so bad.
None beat holding the stock in a way that survived the rules. All nine lost in volatile blocks (-28% to -94% a
year vs the stock). The gradient-boosted return models found no signal:
early stopping kept the first checkpoint at every refit. Files: `results/dev/ml_paths_summary.csv`,
`results/dev/Mxx/`. Code: `code/ml_*.py`.

**The one ML finalist, M03-X7dd25-K1** (M03 plus a breaker: go to cash 25% below the running peak, re-enter at the
next monthly decision). DEV: +15.6% a year vs hold-stock (t 1.03), calm +23.2%, volatile +0.33%; beats its base by
13.7% a year, above the placebo's 90th percentile (1.8%). M-pool PBO 0.172; DSR 0.0036 at K = 292. HOLDOUT: **NOT
RUN** (two 500-tree forests with 16 monthly refits on 63k-110k rows; about 45+ minutes).

The adversary found it fragile (`adversarial/adv_x7phase.py`, `adv_nextclose.py`, `adv_m03*.py`, `adv_pbo.py`):

- Its breaker re-entered 101 sleeves at the 2025-04-08 close; the next session returned +15.6%. Shifting the
  re-entry calendar by 1 to 10 sessions either way makes the volatile-block excess negative every time (-5.7% to
  -62.7% a year). Weekly re-entry: +4.9% a year, volatile -27.7%.
- The plan's own next-close sensitivity: +2.5% a year (t 0.13), volatile -38.0%. Under K2 and K3 the volatile gate
  fails too (-8.9%, -3.6%).
- Two blocks (blocks 37-38, February to April 2025) carry all of the breaker's gain; in the other 13 blocks it
  costs 3.4% a year (t -1.73), as [Kaminski and Lo](https://doi.org/10.1016/j.finmar.2013.07.001) predict for stops
  outside regime switches.
- Within the M03 family, PBO is 0.592 (0.815 with the phase variants), not 0.172.
- What survived: it is not just more leverage (at matched exposure the excess is unchanged), and it holds on the
  actual-fund subset (+16.0% a year, t 1.39).

## 5. Exits and monitoring (the owner's principle)

The framing math (PREREG section 0): under [optional stopping](https://en.wikipedia.org/wiki/Optional_stopping_theorem)
no exit changes the expected return of a martingale; exits help only through path structure (mean reversion favours
targets; momentum favours stops) or by cutting the left tail so the Kelly size rises. Every exit is compared with
C1 (same trades, time exit at the same holding time), C2 (200 random-exit draws with the rule's holding times) and C3
(the same rule on 20x random entries in the same names and quarters).

Each entry at a glance (cadence K1 = resting orders; G = growth per session held: half-Kelly G_half per session for
R1 and M09, the pre-sized G_own per year of sessions held for T10; "vs C3" = unsized log growth per session over the
random entries, or for T10 the sized difference per year):

| Entry (vehicle) | Window | Time exit X0 | Best exit under K1 | Its C1 | C2 percentile | Signal vs C3 | Verdict |
|---|---|---|---|---|---|---|---|
| R1, stock | DEV | 0.0025 | X5 full 0.0025 | 0.0044 | 0.53 | +0.009 | exit adds nothing (vs C1 t -1.66) |
| R1, actual +2x fund (11 episodes) | DEV | 0.0023 | X5 mid 0.0160 | 0.0146 | 0.865 | +0.045 | < 12 episodes; vs C1 t -0.17 |
| R1, synthetic +2x fund | DEV | 0.0017 | X5 mid 0.0078 | 0.0096 | 0.95 | +0.026 | loses to C1 (t -0.79) |
| T10, Kelly-sized R1 | DEV | +0.623 / yr | X2 a1.0/b1.0 +0.674 / yr | +0.313 / yr | 0.935 | +0.742 / yr | finalist |
| T10, Kelly-sized R1 | HOLDOUT | +0.044 / yr | X2 a1.0/b1.0 -0.452 / yr | -0.545 / yr | 0.055 | +0.163 / yr (t 0.89) | rule lost; exit failed |
| M09 model entries | DEV | loses on every vehicle | actual fund X3 0.00023 | 0 | 0.775 | -0.0007 | none of 65 eligible |
| M03 path + X7 breaker | DEV | base +1.9% / yr vs stock | dd25 +15.6% / yr vs stock | placebo p90 +1.8% / yr over base | | | fragile; HOLDOUT NOT RUN |

Sources: `results/dev/exits_r1/summary.csv`, `results/dev/exits_theorems/t10_summary.csv`,
`results/holdout/holdout_results.json`, `results/dev/exits_ml/summary.csv`, `results/dev/exits_ml/x7/summary_x7.csv`.

### 5.1 R1 drop-rebound entries (DEV; `results/dev/exits_r1/`, `code/exits_r1.py`)

93 events in 30 names, 51 episodes. Stock, time exit X0 (5 sessions): mean +5.33% per trade, mean log +2.86%,
41.9% lost, worst -34.3%. Its random entries (C3) lost -2.46% log per trade.

| Stock, cadence K1 | Mean | Mean log | Hold | G_half per session | Half-Kelly fraction | C1 G_half |
|---|---|---|---|---|---|---|
| X0 time exit 5 sessions | +5.33% | +2.86% | 5.0 | 0.0025 | 0.27 | 0.0025 |
| X1 owner's bracket +20% / -15% | +0.26% | -1.43% | 7.0 | 0 | 0 | 0 |
| X2 vol bracket a1.0 / b1.0 | +6.01% | +2.94% | 6.1 | 0.0023 | 0.27 | 0 |
| X2 vol bracket a1.5 / b1.0 | +6.33% | +2.96% | 7.3 | 0.0014 | 0.19 | 0.0011 |
| X3 chandelier trail | -2.06% | -5.95% | 26.4 | 0 | 0 | 0 |
| X4 scale-out | -0.77% | -4.75% | 18.5 | 0 | 0 | 0 |
| X5 gap-fill target (full) | +4.40% | +2.50% | 4.4 | 0.0025 | 0.29 | 0.0044 |
| X5 gap-fill target (mid) | +2.34% | +1.56% | 2.6 | 0.0025 | 0.31 | 0.0049 |

- **No exit beats both C1 and C2 under resting orders:** 0 of 23 non-X0 K1 combinations across stock, actual fund
  and synthetic fund. The best exit vs C1 has paired episode t 1.66 (stock X2_a10b10-K1).
- **Optional stopping fits:** mean log return per trade = 0.041 - 0.0040 x mean holding time (R^2 0.78, 26 stock
  combinations). The rebound comes in the first sessions; each extra session costs about the martingale drag -s^2/2
  (median 0.0042 per session).
- **First passage:** stops were hit far less often than a martingale predicts (X2_a10b10 30.1% vs 49.7%, episode
  t -3.83), targets about as often (38.7% vs 39.4%). That is mean reversion off the lows, so stops cut good trades
  and the time exit already collects the rebound.
- **Half-Kelly size:** shorter exits raise the Kelly fraction a little (X5: 0.29-0.31 vs 0.27) but not the growth
  per session (0.0025 for both), and C1 with the same holding times does better (0.0044-0.0049). The holding time
  does the work, not the level.
- **2x-fund drag:** the synthetic fund's variance drag is 0.052 log per X0 trade (0.010 per session); the owner's
  bracket holds 2.6 sessions and cuts it to 0.018, but that saving does not beat C1, which holds the same sessions.
- **Resting orders vs close-only:** no reliable difference. Over 23 pairs, K1 had the higher G_half in 9 and the
  lower in 7 (7 ties); mean per-trade log difference +1.1% (t from -2.42 to +1.74). The only |t| >= 2 favours
  close-only: on actual funds the owner's +20% resting limit sold rebounding funds early (-7.7% log per trade,
  t -2.42, 11 episodes).
- **Gap-through slippage (K1, measured against the stop level):** stock X1 10 trades, 3.7%; X4 13, 8.3%; X5 full 8,
  5.3%; synthetic fund X4 14, 9.7%; X2 5, 16.3%. Same-bar ambiguity: 0 trades. One synthetic +2x trade lost 100%
  (UPST, held through a -56% earnings gap under X4).

### 5.2 T10: Kelly-sized R1 through the vehicle rule (the R1-family finalist)

| | DEV (77 trades, 39 episodes) | HOLDOUT (185 trades, 37 episodes) |
|---|---|---|
| Finalist X2_a10b10-K1: mean / median per trade | +1.98% / +0.38% | -0.70% / -3.64% |
| % lost / worst | 45.5% / -12.3% | 54.6% / -13.4% |
| Growth per session held (G_own, a year) | +0.674 | **-0.452** |
| C1 (time exit, same holds) | +0.313 | -0.545 |
| C2 percentile (random exits) | 0.935 | 0.055 |
| C3 (random entries, same rule) | -0.068 | -0.615 |
| Signal minus C3, per episode | t 1.30 | +0.84%, t 0.89, Holm 0.763 -> **promising** |
| Exit minus C1, per episode | t 1.87 | -0.001%, t -0.004, Holm 1.0 -> **failed** |
| Time exit X0 (carried) | +0.623 | +0.044 |
| Cadence K2 / K3 (G_own a year) | | -0.691 / -0.652 |
| Target hit vs first passage P0 / P1 | 40.3% vs 39.1% / 51.0% | 29.2% vs 38.9% / 50.6% |
| Stop hit vs P0 / P1 | 29.9% | 45.9% vs 46.8% / 35.2% |
| Gap-throughs (mean slippage vs the stop) | 3 | 12 (1.67%); K3 28 (1.82%) |
| Calm / volatile excess over C3 | +1.75% / +1.98% | -0.66% (32 ep.) / +3.73% (11 ep.) |
| Trades per year | | 131 |

"Promising" here is the mechanical label (positive estimate, misses the bar). As a trading rule it lost money: it
only lost less than random entries in the same names and quarters. The exit added nothing beyond holding time and
sat at the 5.5th percentile of random exits. On HOLDOUT the target was hit far less often than the DEV-fitted drift
predicted (29% vs 51%) and the stop about as often as a martingale predicts. R1 is contaminated (selected on data
through 2026) and its DEV support comes mostly from 2025, especially the March-April 2025 rebound (ADV-5: 2022-23
episodes have mean log +0.3%, t 0.10).

Files: `results/holdout/holdout_results.json`, `results/holdout/T10/`, `results/dev/T10/`.

### 5.3 M09 model entries (DEV; `results/dev/exits_ml/summary.csv`)

1,597 trades on 131 names, 43 episodes; X0-X4 and X6 on stock, actual fund and synthetic fund under K1/K2/K3/KM.
None of the 65 combinations is eligible, and random entries under the same exits did better than M09's entries in
all 65. The edge-decay exit X6 held 2.3-2.9 sessions with a mean log return of +0.3% on the stock, at C2's 50th
percentile.

### 5.4 X7 drawdown breaker on always-in-market paths (DEV)

- Theorem paths (42 combinations): every breaker version still loses to holding the stock. Three beat their base and
  the placebo's 90th percentile under K1 (T05-dd15 +13.5% a year over base, t 0.92; T06-dd15 +7.6%; T04-dd15 +2-3%);
  under close-only checks (K2) the same breakers on T05 and T06 lose to their base. On T01-T03 and T08 the breakers
  sit at the 0-17.5th percentile of the placebo: after drawdowns these paths mean-revert.
- ML paths (48 combinations): only M03-X7dd25-K1 qualified (section 4), and only at the frozen calendar.
- Gap-throughs are common: T05-dd15-K1 had 476 of 2,528 exits gap through the level (mean slippage 6.1%);
  M03-X7dd25-K1 had 75 of 299 breaker exits fill at the open.

### 5.5 Answer to "which exit, watched how closely, adds growth beyond holding for the same time?"

None that survives the controls. On DEV, 0 of 23 R1 exits and 0 of 65 M09 exits passed both C1 and C2 under
resting orders; the T10 bracket passed on DEV and failed on HOLDOUT; the M03 breaker passed only at its frozen
calendar. Resting orders (K1) were not reliably better than a 3:25 pm close check (K2) on DEV, and on
HOLDOUT the finalist lost under every cadence (K1 -0.45, K3 -0.65, K2 -0.69 a year). The one place where watching
matters is risk: intraday stops cut the left tail on the 2x fund (synthetic fund: K1 raised mean log return in 8 of
8 pairs, +4.0% per trade on average, none with t >= 2). Exits shorten holds, and shorter holds in a 2x fund cut
variance drag; but that saving is already in C1.

## 6. DEV and HOLDOUT summary

| Finalist | DEV | HOLDOUT | Label |
|---|---|---|---|
| M03-X7dd25-K1 (path) | +15.6% a year vs hold-stock, t 1.03, 15 blocks; DSR 0.0036; fragile (ADV-1, ADV-2) | **NOT RUN** | at most promising (DEV only) |
| T10-mix-X2_a10b10-K1, main | signal minus C3 t 1.30 | +0.84% per episode, t 0.89, Holm 0.763 | promising (rule lost money) |
| T10-mix-X2_a10b10-K1, exit | exit minus C1 t 1.87 | t -0.004, Holm 1.0 | failed |

Holm family of 4 declared hypotheses (the two M03 ones entered at p = 1). With K = 292, 292 x p = 1 for both T10
hypotheses. Harvey-Liu-Zhu t >= 3: none. DSR on DEV: 0.0036 (M03-X7), 0.158 (T10). PBO: M paths 0.172 (within M03
0.592), R1 family 0.757, T paths 0.652.

HOLDOUT benchmarks (157 names, 16 full blocks): hold stock +13.8% a year (log), hold +2x fund -44.4%, fund minus
stock -58.2% (t -1.68; 26.6% of fund sessions synthetic), cash 0.

## 7. Calm vs volatile (VIX close < 20 before the block or entry)

- DEV T pool (20 calm, 6 volatile blocks): the Kelly rules gain a little in calm blocks and lose heavily in volatile
  ones (T01 +5.5% / -96.3%), because low exposure misses rebounds. Holding the fund vs the stock: calm -48.5%,
  volatile +57.0%.
- M03: calm +16.8%, volatile -28.0%; with the breaker +23.2% / +0.33% (fragile).
- R1 on DEV: positive in both (calm +5.6% log, 30 episodes; volatile +4.7%, 21). T10 on HOLDOUT: calm -0.66% per
  episode over C3 (32), volatile +3.73% (11).

## 8. Actual vs synthetic funds

- Synthetic funds use the brief's all-in costs (11.8% a year for +2x, 14.9% for -2x) and are flagged. DEV leans on
  them: 46-86.5% of fund sessions in the theorem paths, 79.3% in the M pool, 71% of M03-X7's fund-holding sessions.
- Theorem paths lose to the stock in both subsets (`results/dev/theorem_paths_actual_vs_synthetic.csv`; e.g. T01
  -14.9% on actual-fund blocks, -17.5% on the rest).
- M03-X7 on name-blocks with an actual fund: +16.0% a year (t 1.39); without: +15.1%.
- R1 through actual funds: 18 trades in 11 episodes (too few to label).
- Cost-frame caveat (survey_math note 4): the brief's synthetic costs mix cash frames; in a cash-0 frame the DEV
  median carries are 12.2% (+2x) and -8.1% (-2x). The pre-declared sensitivity was NOT RUN.

## 9. Named pairs and the one-stock result

Full table: `results/per_pair.csv` (`code/per_pair.py`; 904 rows; DEV per-name M-pool numbers use full blocks only).

| Pair | DEV hold stock / hold fund (T pool, log a year) | Fund sessions synthetic | Drag slope (theory -1) | HOLDOUT hold stock / hold fund (t) |
|---|---|---|---|---|
| MU / MUU | 35.0% / 31.4% | 68% | -1.19 (SE 0.07) | 152.1% / 237.1% (1.09) |
| NVDA / NVDL | 78.7% / 116.6% | 36% | -1.07 (SE 0.03) | 22.8% / 22.2% (-0.02) |
| TSM / TSMX | 42.0% / 56.7% | 67% | -0.85 (SE 0.08) | 49.4% / 73.0% (0.95) |
| ALAB / LABX | 2 DEV blocks only | | no DEV fund prices | 87.5% / 71.4% (-0.18) |
| CRDO / CRDU | | | no DEV fund prices | 43.4% / -9.2% (-0.78) |
| CBRS / CBRX | no DEV data | | | no HOLDOUT member run |
| ANT / ANUU | no DEV data | | | no HOLDOUT member run |

ANT note: The author of this analysis is made by Anthropic, has no non-public information about it, and treated ANT
like any other stock. ANT's funds began on 2026-11-20, so this round has no DEV or HOLDOUT test of ANT; the prior
round found no edge at ANT's scheduled events.

**One-stock rule (PREREG 13).** Candidates with a +2x fund of at least $50M AUM and 12 DEV blocks: MU, NVDA, TSM
(ALAB, CRDO, CBRS and ANT are out on AUM or history; for ANT: The author of this analysis is made by Anthropic, has
no non-public information about it, and treated ANT like any other stock). Under M03-X7dd25-K1 the DEV information
ratios are MU 1.673, TSM 1.644, NVDA 1.476, so the pick is **MU**: DEV +79.2% a year vs holding MU (t 1.87). But:

- HOLDOUT confirmation is **NOT RUN**.
- MU's breaker gain (+46.9% a year over its base) comes from one block (block 38, +0.72 log); the other blocks give
  -11.2% a year (ADV-2).
- 35% of MU's fund-holding sessions are synthetic (fund before MUU existed).
- Under the plan's next-close sensitivity the finalist fails, and then PREREG 13 gives no pick.

So there is **no single-stock rule** to act on. The arithmetic the plan asks for, shown only to make the point: full
Kelly 1.0 of the sleeve, shrink 0.714, half Kelly 0.357, capped at 0.25 = $2,500 per $10,000, with an in-sample DEV
growth of $3,177 a year ($1,912 without MU's best block). This is not a recommendation, because nothing is tested.

## 10. What a 2x fund is good for

- **Leverage above the name cap.** Under a 25% per-name cap, the +2x fund is the only way to hold more than 0.25
  of exposure to one stock. The cheapest way is stock plus fund; fund plus cash costs about 6% a year
  more at the same exposure (survey T03).
- **Only when the drift is large.** The fund beats the stock only if m > 1.5 v + carry: about 58% a year of
  arithmetic drift at 55% volatility, 108% at 80%. Above 80% volatility, stay out (wipe-out risk).
- **Short holds in strong, low-volatility trends.** The variance drag grows with time held, and the carry is real:
  T08 (half the sleeve in the fund, half in cash, the same exposure as the stock) trailed the stock by 6.5% a year,
  half the fund's carry.
- **Not for timing, and not for bets against.** No model here forecast the drift well enough (best R^2 +0.002).
  Every inverse-fund strategy in the prior round lost, and holding both +2x and -2x funds lost 0.90% per block on DEV.

## 11. Sizes per $10,000

Only results labelled "tested" get a size. **None is tested, so no size is given.** The current practice the prior
round documented stays as it is.

## 12. NOT RUN (time or tools), with the reason

- M03-X7dd25-K1 HOLDOUT read, its base and the MU confirmation: about 45+ minutes of forest refits; cutting trees
  would change a frozen parameter. The frozen specification can still be read cleanly once.
- PREREG 12 sensitivities on HOLDOUT (next-close execution, synthetic costs 12.2% / -8.1%, KM, point-in-time
  universe, actual-fund-only). The adversary ran next-close on DEV for M03 (above).
- HOLDOUT daily-reset identity on actual funds; M09 PBO.
- Foundation models (Chronos-Bolt, TimesFM, Moirai, Lag-Llama, Kronos) and torch/TensorFlow models (DMN LSTM,
  ALSTM, TRA, HIST, Momentum Transformer, FinRL, QuantConnect CNN-LSTM): no torch. Meta-labeling of R1: too few
  episodes. GJR-GARCH Kelly: CPU budget. M08 used 50 trees, not 200.
- Option-based theorem rules (put-call parity, variance risk premium, P vs Q): no option history on disk.
- Checks not re-derived: the X7 placebo's 90th percentile, T01-T09 by an independent checker (the builder's own
  check covered T05-T07), the HOLDOUT C3 under shifted calendars, a scaler look-ahead check of M02 and M05 (both
  already killed).

## 13. What would change the conclusion

- A clean single HOLDOUT read of M03-X7dd25-K1 as frozen, showing positive excess in both calm and volatile blocks
  with t >= 2. Even then, ADV-1 says the result depends on the re-entry calendar, so a forward log would be needed.
- A forward, out-of-sample log of R1 entries (R1's HOLDOUT is contaminated).
- A T-bill series on disk (fixes the cash-frame artifact in the -2x carry).
- Option chain history (for covered calls, cash-secured puts and deep in-the-money calls vs the fund).
- A drift forecast with real out-of-sample skill; the vehicle math shows the value of even R^2 0.5% is small
  (at most 1.25% a year from fund switching).

## 14. Files

Plan: `docs/PREREG.md` (with Amendments 1 and 2). Surveys: `docs/survey_math.md`, `docs/survey_ml.md`. Failures:
`docs/FAILURES.md`. Sources: `docs/SOURCES.md`. Finalists: `docs/FINALISTS.json`, `results/selection.json`.
HOLDOUT: `results/holdout/`. Fixes: `results/fixes_before_after.csv`, `results/amendment1_k292.json`. Checker:
`checker/`. Adversary: `adversarial/`.
