# Levered-fund round: failure log

Every idea this round tried that did not become a rule, with its numbers. 2026-12-15, America/New_York; updated
2026-12-16 after the one HOLDOUT read of M03-X7dd25-K1 (2026-12-15, 22:13-23:10 ET). Research only; nothing here is
an order. Paths are relative to `research/levered/`. "Failed" = the pre-registered test went the wrong way or
missed its bar; "killed" = a pre-declared DEV kill rule stopped it; "not run" = never tested (reason given). DEV =
2022-01-03..2025-06-30; HOLDOUT = 2025-07-01..2026-11-27 (finalists only). Log growth is per year unless stated.
"Post hoc" marks diagnostics computed after the HOLDOUT read; they change no label and are not rules. The prior
round's failures are in `research/single/FAILURES.md` and are not repeated.

## 1. Theorem rules as always-in-market strategies (DEV, T pool: 131 names, 26 full blocks)

Holding the stock grew 28.4% a year; holding the +2x fund 4.2%. Source: `results/dev/theorem_paths_summary.csv`.

| Idea (theorem) | Excess vs hold-stock (block t) | Calm / volatile | Why it failed |
|---|---|---|---|
| T01 Kelly/Merton frontier, EWMA variance, drift prior 0.10 | -18.0% (-0.88) | +5.5% / -96.3% | Exposure 0.33 on average, never the fund; misses rebounds. NVDA -52% (t -2.05). |
| T02 Same with HAR-RV variance | -20.3% (-0.95) | +3.7% / -100.5% | Same reason; exposure 0.26. |
| T03 Kelly with Thorp-shrunk trailing drift | -12.9% (-0.78) | +4.7% / -71.7% | Trailing drift is noise (median name t 0.77). |
| T04 Volatility-managed exposure (Moreira-Muir) | -7.8% (-0.79) | -6.1% / -13.7% | Best of the family, still negative; matches the survey's small timing gain. |
| T05 200-day rule, fund or cash | -34.3% (-2.48) | | Significantly worse; whipsaw; median-run drawdown -61%. |
| T06 200-day rule, fund or stock | -22.2% (-1.30) | -37.2% / +27.5% | Median-run drawdown -66%. |
| T07 200-day rule, stock or cash | -12.8% (-1.10) | +1.1% / -59.1% | Out of the market in rebounds. |
| T08 Volatility pumping, 50% fund / 50% cash | -6.5% (-4.16) | | Costs half the fund carry (0.5 x 11.8%), exactly as the identity says. |
| T09 Shannon's demon, 50% stock / 50% cash | -9.3% (-0.74) | +4.4% / -54.9% | The rebalancing bonus (v/8) is smaller than the drift given up. |

T pool PBO 0.652. The actual-fund and synthetic-fund subsets are both negative for every rule
(`results/dev/theorem_paths_actual_vs_synthetic.csv`).

## 2. Drawdown circuit-breaker X7 (DEV; the finalist also on HOLDOUT)

| Idea | Result | Why it failed |
|---|---|---|
| X7 on T01-T06 and T08 (42 combinations) | All still negative vs hold-stock; best T05-dd15-K1 +13.5% over its base (t 0.92) but -20.7% vs the stock | Under close-only checks the T05/T06 breakers lose to their base (-4.4%, -10.1%). On T01-T03 and T08 the breakers sit at the 0-17.5th percentile of the placebo: these paths mean-revert after drawdowns. |
| X7 on M01, M02, M04, M05, M07, M08, M09 | M01-dd15 +3.4% over base (still -20.9% vs stock); M02 +0.6% (-2.9%); M04 +0.55% (-10.4%); M05 +4.6% (-12.4%); M07 -0.1%; M08 +3.9% (-16.3%) | None beats holding the stock; volatile blocks stay deeply negative (M04 -69%, M08 -49%, M02 -56%). |
| M03-X7dd15-K1 | volatile blocks -7.1% | Fails the volatile-block gate. |
| M03-X7dd25-K1 (the finalist), DEV | DEV +15.6% vs stock (t 1.03); +13.7% over its base (t 1.10) | Fragile on DEV: every shifted re-entry calendar (1-10 sessions), weekly re-entry, next-close execution (+2.5%, volatile -38.0%), K2 (-8.9% volatile) and K3 (-3.6%) fail the volatile gate. Two blocks carry its gain; within-family PBO 0.592. See `adversarial/`. |
| **M03-X7dd25-K1 breaker on HOLDOUT (the exit hypothesis): failed** | Finalist minus its base -5.9% a year (t -0.99, one-sided p 0.832, Holm 1); calm -5.4%, volatile -9.5%; K2 -4.2%, K3 -4.7%, next close -5.4%, synthetic costs -5.9% (`results/holdout/m03_holdout.json`) | Post hoc (`adversarial/adv_ho_breaker.json`): it knocked levered sleeves out before rebounds; 336 exits in 145 of 157 names; the 57 spells that began in May 2026 (re-entry 2026-06-01) cost -10.93 of the total -11.03 log; without that block -0.15% a year (t -0.07). Re-entry calendars shifted by 1-10 sessions give -8.4% to -5.0%; 0 of 20 beat the base. Its DEV gain hinged on one re-entry date (2025-04-08). |
| M03-X7dd25-K1 main on HOLDOUT (not failed; promising) | +13.9% a year vs hold-stock (t 0.91, p 0.188, Holm 0.754) | Misses the bar (raw p would have had to be below about 0.008). Post hoc: median +0.4% a year over 20 shifted decision calendars (`adversarial/adv_ho_decphase.json`); a market-timing bet on 16 blocks, two of which (Nov 2025, Jul 2026) carry 117% of it (`adv_ho_concentration.json`). No size. |

## 3. ML models (DEV, M pool: 131 names, 15 full blocks)

Holding the stock grew 18.5% a year; the +2x fund -25.1%; the 200-day rule -36.7%. Source:
`results/dev/ml_paths_summary.csv`.

| Model | Excess vs hold-stock (block t) | Kill rule | Numbers behind it |
|---|---|---|---|
| M01 qlib LightGBM / Alpha158 stand-in | -24.3% (-1.40) | R^2 and growth | Out-of-sample R^2 -0.0378 (90% CI -0.062 to -0.014); IC 0.0024, RankIC 0.0052; early stopping kept the first checkpoint at every refit. |
| M02 Deep Momentum Network (MLP stand-in) | -3.5% (-0.18) | R^2 and growth | R^2 -0.0032; no view in its first two refits (too little history). |
| M03 Random forests into Merton | +1.9% (0.13) | passes | Fails path selection: volatile blocks -28.0%; R^2 +0.0019 with a CI spanning 0. |
| M04 Markov-switching regime | -11.0% (-0.49) | growth | Holds the fund 12.7% of sessions. |
| M05 Statistical jump model, Kelly | -17.1% (-0.81) | growth | |
| M06 Jump model, faithful 0/1 | -9.9% (-0.46) | growth | |
| M07 GBDT volatility into Kelly | -14.1% (-0.42) | growth | Good variance forecast (QLIKE 0.347 vs HAR 0.401) but a 10% drift gives exposure 0.23; calm +26.0%, volatile -94.2%. |
| M08 Fitted Q-iteration (RL stand-in; 50 trees, not the declared 200) | -20.5% (-2.35) | growth | |
| M09 Direct cash/stock/fund classifier | -49.0% (-2.78) | growth | Its 65 exit combinations: none eligible; random entries beat its entries in all 65. |

The ML family tried K = 129 combinations (9 paths, 48 X7, 65 M09 exits, 7 for the M03 100-tree sensitivity).

**M03's return forecast had no skill on HOLDOUT.** Pooled out-of-sample R^2 vs the zero forecast -0.0065 (90% CI
-0.068 to 0.055; n 51,272; correlation 0.10; `results/holdout/M03/meta.json`), after +0.0019 on DEV (CI -0.076 to
0.077). Report-only: the kill rules are DEV-only (PREREG 6), so the "KILLED (R^2 <= 0)" text in that file has no
force, and M03's HOLDOUT label comes from its path hypothesis (promising). Post hoc (`adversarial/adv_ho_forecast.json`,
`adv_ho_r2.json`, `adv_ho_leverage.json`): per-date rank IC 0.022 (t 0.36); 75% of the squared error is
cross-sectional; the cross-sectional part of the base's excess is -6.8% a year (t -1.50); giving every name the same
month-by-month average target reproduces 105% of the base's excess. The volatility forecast was accurate (per-date
rank correlation 0.81) but sizing by it alone earned +0.9% a year (t 0.05).

## 4. Exits on discrete entries

| Idea | Result | Why it failed |
|---|---|---|
| Owner's bracket X1 (+20% limit / -15% close stop / earnings / 30 sessions), R1 stock, K1 | mean +0.26%, mean log -1.43%, 56.5% lost, G_half 0 | Sells the rebound early and stops out on noise; stops hit far less than a martingale predicts after drops. |
| X1 on the actual +2x fund, resting (K1) vs close-only (K2) | K1 worse by 7.7% log per trade (t -2.42, 11 episodes) | The resting +20% limit sells a fund that is still rebounding. |
| X2 volatility bracket a1.0/b1.0 (R1 stock, DEV) | G_half 0.0023 vs X0 0.0025; beats C1 but below C2's 90th percentile | Exit edge over C1: t 1.66. |
| X2 a1.5/b1.0 (R1 stock, DEV) | G_half 0.0014 | Below X0 and C2. |
| X3 chandelier trailing stop (R1 stock) | mean log -5.95%, hold 26.4 sessions | Long holds pay the martingale drag (about -0.4% per session). |
| X4 scale-out (R1 stock) | mean log -4.75%, hold 18.5 | Same; one synthetic +2x trade lost 100% (UPST, earnings gap -56%). |
| X5 gap-fill targets (R1 stock) | G_half 0.0025 vs C1 0.0044 (full) and 0.0049 (mid) | Limit sells below the exit-day close; C1 with the same holds does better. |
| X5 mid on the actual fund, K1 | G_half 0.016 per session, 18 trades | Only 11 episodes (< 12); C2 86.5th percentile; edge over C1 t -0.17. |
| Any R1 exit under K1 (23 combinations) | 0 beat both C1 and the C2 90th percentile | Optional stopping: log return per trade = 0.041 - 0.0040 x holding time (R^2 0.78). |
| M09 exits incl. edge-decay X6 (65 combinations) | none eligible; X6 at C2's 50th percentile | No entry signal to exit from. |
| T10 finalist X2_a10b10-K1 on HOLDOUT | G_own -0.452 a year per session held; mean -0.70%, 54.6% lost | Lost money; signal minus C3 +0.84% per episode (t 0.89, Holm 0.754 in the final family of 4, 0.763 at the T10 read: promising only mechanically); exit minus C1 t -0.004 (failed); C2 5.5th percentile; target hit 29.2% vs P1 50.6%. K2 -0.691, K3 -0.652. |
| M03 X7 breaker as an exit on HOLDOUT | -5.9% a year vs the same path without it (t -0.99): failed | See section 2. |
| T10 time exit X0 on HOLDOUT (carried) | G_own +0.044 a year; signal adds +0.663 (t 1.18) | Not a finalist hypothesis; below any bar. |
| T10 DEV support | mostly 2025 | 2024-25 is 88.5% of R1's summed log return; 2022-23 episodes mean log +0.3% (t 0.10). |

## 5. Vehicles and benchmarks

| Idea | Result | Why it failed |
|---|---|---|
| Hold the +2x fund instead of the stock | DEV T pool -24.1% (t -0.93); DEV M pool -43.7% (t -1.07); HOLDOUT -58.2% (t -1.68, 157 names) | Fund wins only if log drift > variance + carry; few names clear it. |
| Long both +2x and -2x funds (variance-ratio bet) | DEV -0.90% per block, 20 episodes, t -0.38 | Unconditional mean <= 0, as the identity says. |
| -2x funds generally | not selectable | Beat cash only if m < -v - K/2 (a 34-38% fall within a year at 55% vol). |
| Fund + cash instead of stock at the same exposure | costs 6.1% a year at e = 1 | Pays carry on exposure the stock gives for free. |
| One-stock rule: MU / MUU under M03-X7dd25-K1 (the DEV pick) | HOLDOUT +21.4% a year vs holding MU (t 0.67): "confirmed" by the plan's bar (excess > 0), which is a confirmation, not a test | No rule: nothing is tested. The breaker never fired on MU in a full block (finalist = base); post hoc the model's common exposure path applied to MU earned +26.4% (`adversarial/adv_ho_onestock.json`); the finalist trailed holding MUU by 63.6% a year (t -0.69). |
| TSM under M03-X7dd25-K1 (a candidate, not the pick) | HOLDOUT +30.1% a year vs holding TSM (t 2.63) | Not the pick (DEV information ratio 1.644 vs MU's 1.673); choosing it now would be selection on HOLDOUT. Post hoc: 3rd of 121 names with 16 blocks; p 0.029 adjusted for 3 candidates, 1.0 for 121 names. No label. |

## 6. Things not run (so neither passed nor failed)

- For M03-X7dd25-K1 on HOLDOUT: the KM cadence (not defined for X7), the X7 spell placebo, M03-X7dd15, T05, the other
  M variants, and the T-family paths, DSR and PBO (`results/holdout/m03_computed.json`); the effect of the other
  reading of the point-in-time fund flag (1 cell). T10's next-close and KM sensitivities on HOLDOUT (time).
- Foundation models (Chronos-Bolt, TimesFM, Moirai, Lag-Llama, Kronos), the DMN LSTM, qlib ALSTM/TRA/HIST, the
  Momentum Transformer, FinRL deep RL and the QuantConnect CNN-LSTM: need torch or TensorFlow, not installed; the
  CPU torch wheel is not on PyPI. The published zero-shot evidence is negative (Chronos-large R^2 -1.37%, TimesFM
  -2.80% on US daily stock returns).
- Meta-labeling of R1 (too few episodes), GJR-GARCH Kelly (CPU), the variance-risk-premium and option rules (no
  option history), Kyle-lambda size limits (no fill log), the Cheng-Madhavan rebalancing-flow reversal (no AUM
  history).
- The daily-bar Abdi-Ranaldo spread estimator was tried and failed (MU half-spread 0, NVDA 25 bp).

ANT appears only as a named pair with no DEV or HOLDOUT data in this round.
The author of this analysis is made by Anthropic, has no non-public information about it, and treated ANT like any other stock.
