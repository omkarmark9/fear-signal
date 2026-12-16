# Levered-fund round: report

2026-12-15, America/New_York; updated 2026-12-16 (00:30 ET) after the one HOLDOUT read of M03-X7dd25-K1 (2026-12-15,
22:13-23:10 ET). Research only. Nothing here is an order or a live rule, and no backtest becomes one by itself. Money
is per $10,000. All paths are relative to `research/levered/`; large per-trade and daily files are not in the repo (the code rebuilds them from the price data). Every number below comes from a script in `code/`,
`checker/` or `adversarial/`; the file is named next to it. Numbers marked **post hoc** were computed after the
HOLDOUT read to explain it: they change no label, nothing was selected or tuned on them, and none of them is a rule.

DEV = 2022-01-03..2025-06-30 (fitting and selection). HOLDOUT = 2025-07-01..2026-11-27 (read once, finalists only).

## 1. Bottom line

1. **Nothing is "tested".** No strategy, theorem rule, ML model or exit passed the out-of-sample bar (at least 12
   independent episodes and a Holm-adjusted one-sided p at or below the p of t = 2). Both HOLDOUT reads are now
   done: of the four declared hypotheses, two are "promising" (a positive estimate that misses a bar) and two
   "failed". So this report gives **no position size** to any rule from this round: $0 per $10,000.
2. **The theorems now generate strategies (criticism 1).** Ten theorem rules were built (Kelly/Merton exposure,
   volatility-managed exposure, 200-day leverage timing, volatility pumping, Shannon's demon, Kelly sizing of the
   prior round's drop signal). On DEV **all nine always-in-market rules grew less than simply holding the stock**
   (by 6.5% to 34.3% a year). The theory itself held: the daily-reset fund identity fits 69 actual funds with slope
   1.009 and R^2 0.995.
3. **GitHub ML models were searched and tested (criticism 2).** 25 candidates were reviewed; 9 were rebuilt from
   their papers and repositories and tested walk-forward. **8 of 9 were killed on DEV.** The survivor (random
   forests into the Merton rule, Pinelis and Ruppert) became a finalist only with a drawdown circuit-breaker, and an
   adversarial check showed that its DEV result hangs on one re-entry date (2025-04-08). Its one HOLDOUT read (frozen
   specification, 16 monthly blocks): the finalist grew 27.7% a year (log) against 13.8% for holding the stock, an
   excess of **+13.9% a year, t 0.91** (one-sided p 0.188, Holm 0.754): **promising**, not tested. The same forests
   without the breaker did better (+19.8%, t 1.28). Post hoc, the positive estimate is weak evidence: on 20
   neighbouring monthly decision calendars its median is +0.4% a year; it comes from month-to-month changes in the
   overall exposure level (a market-timing bet with 16 outcomes, two of which carry it), not from choosing stocks;
   and the return forecast had no skill (pooled R^2 vs the zero forecast -0.0065).
4. **Exits (the owner's principle).** No exit rule passed its controls out of sample. On DEV, no event exit beat both
   the matched-holding-time control (C1) and the random-exit placebo (C2) under resting orders, and the one drawdown
   breaker that beat its placebo (on M03) rested on one re-entry date. **On HOLDOUT that breaker lost to the same
   forests without it: -5.9% a year (t -0.99, one-sided p 0.832): failed.** Across exit rules, mean log return per
   trade fell by 0.40% per extra session held (R^2 0.78), which is what optional stopping predicts when exits only
   change the holding time. The R1 drop signal's selected exit (a volatility-scaled bracket on Kelly-sized trades,
   T10) **lost money on HOLDOUT** (-0.45 a year per session held) and the plain 5-session time exit beat it under
   every cadence.
5. **One stock.** The DEV rule picked **MU / MUU** under the ML finalist. On HOLDOUT the finalist beat holding MU by
   21.4% a year (t 0.67), which meets the plan's confirmation bar (excess > 0; one name is a confirmation, not a
   test). It carries no MU-specific evidence: the breaker never fired on MU in a full block, the model's common
   month-by-month exposure applied to MU would have done better (post hoc), and simply holding MUU beat the strategy
   by 63.6% a year. TSM had the largest t of the three candidates (2.63), but it was not the pick and, post hoc, it
   is the 3rd best of 121 names. No single-stock rule is tested; treat it as no pick.
6. **What a 2x fund is good for:** only for exposure above the 25% name cap, and only when the stock's log drift
   beats its variance plus the fund's carry (at 55% volatility: an arithmetic drift above about 58% a year). No
   model here could forecast that. Over HOLDOUT, holding the +2x fund lost 58% a year against its stock across 157
   names (t -1.68), while MUU beat MU (+237% vs +152% a year, log) in a strong up-trend.

## 2. Checks, fixes and the HOLDOUT reads

### 2.1 Checks of the DEV round and the T10 read (2026-12-15, 17:53-18:05 ET)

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
not a bug; its effect is in sections 1 and 6, and its HOLDOUT counterpart is HA-1 in section 4). ADV-4 (T10's sizing
formula adds v/2 to the shrunk drift, so every trade gets at least 0.25 of the sleeve even with no evidence; removing
it would shrink T10's exposures and its losses on HOLDOUT; the verdict cannot change because T10 already lost). ADV-9
(X7 breaker fills on actual-fund legs use the stock bar mapped through exposure; 2 of 299 exits fill at a fund price
the fund never traded; immaterial. On HOLDOUT: 6 of 78 such exits, HA-10 below, about +0.003% a year if bounded).

**Not acted on (unconfirmed):** CHK-6 (X7 peak convention; the team's convention reproduces all 299 exits), CHK-7
(0.1% gap in M03's excess from the checker's cost-free benchmark), CHK-9 (checker's own fund set), ADV-6 (the
"just leverage" attack failed: at matched exposure the excess is unchanged), ADV-12 (no look-ahead found).

### 2.2 The one HOLDOUT read of M03-X7dd25-K1 (2026-12-15, 22:13-23:10 ET) and its checks

**The read.** `code/ml_holdout_m03_r1.py` (SHA-256 a8e4c77af683d0cb...) ran the frozen specification once: two
500-tree forests refit at 17 monthly closes with data through each close, the X7 breaker (dd25, K1), the base M03,
the PREREG 12 sensitivities and the benchmarks. Read-log entry 2026-12-16T03:13:10Z
(`results/holdout/holdout_reads.log`); run log `logs/M03_holdout_read.log` (forests 3,374 seconds, whole run 3,398
seconds, 0 errors). Its preflight found every frozen hash unchanged (PREREG's frozen text, `code/config.json`,
`code/engine.py`, `docs/FINALISTS.json`, the ML modules), no earlier M03 HOLDOUT read and no earlier M03 HOLDOUT
output. Outputs: `results/holdout/m03_holdout.json`, `m03_holdout_summary.txt`, `m03_holm_family.csv`,
`m03_computed.json`, `M03/`, `M03-X7dd25-K1/`, `M03_forest_checkpoint/`.

**Before the read** (DEV data only, or a pseudo-HOLDOUT cut of DEV; no HOLDOUT data):

- The first runner (`code/ml_holdout_m03.py`) passed its builder's checks, including a 20-tree DEV rehearsal
  (`code/ml_holdout_m03_checks.py`, `results/rehearsal_m03/checks/`).
- Review round 1 (`code/skeptic_m03_r1.py`, `results/skeptic_m03_r1/`): a 500-tree DEV run with n_jobs 4
  reproduced the frozen DEV forests (the same leaf size at all 32 refits, validation MSE within 1e-12); the
  look-ahead, pseudo-HOLDOUT and statistics checks passed. It found one problem, R1-F1
  (`code/skeptic_m03_r1_crash.py`, `results/skeptic_m03_r1/crash_demo.json`): a failure after the forests, about 56
  minutes into the read, would have left nothing on disk and forced a second HOLDOUT read.
- The fix: the runner used (`code/ml_holdout_m03_r1.py`) writes a crash-safe checkpoint of every forest refit as soon
  as it exists and can resume from it only as a declared, logged re-run (PREREG Amendment 3, item 2). Its checks
  (`code/ml_holdout_m03_r1_checks.py`, `results/rehearsal_m03_r1/checks/`) all passed: checkpoint contents; a kill
  in mid-run followed by a resume; corrupted or mismatched checkpoint parts rejected and refitted; a pseudo-HOLDOUT
  read and its resume; refusals; isolation; and its 20-tree DEV rehearsal equal to the first runner's within 1e-12.
- Review round 2 (`code/review_r2_*.py`, `results/review_r2/`): a 500-tree DEV run of the fixed runner with n_jobs 4
  equals the frozen DEV outputs (forecasts within 1.9e-16, the same leaf sizes, the kill R^2 0.001890762 identical,
  daily returns within 8.3e-16; `compare_dev500.json`), and all 28 frozen context settings are the same
  (`context.json`). A look-ahead test found float-level differences in earlier forecasts when later data are added.
  They come from rounding in the frozen volatility label (a rolling mean over the reversed series; at most 4.9e-15
  relative) and are the size of running the same inputs twice (1.2e-12 vs 2.8e-13 relative), not information from
  later data (`lookahead_diag500/label_diag_500.json`).
- The machine restarted at 2026-12-16 00:55 UTC (19:55 ET), after the first rehearsal and before the reviews. File
  snapshots from before (00:41 UTC, `results/rehearsal_m03/checks/snapshot_after.json`) and after (02:04 UTC,
  `results/rehearsal_m03_r1/checks/snapshot_before.json`) have the same SHA-256 for all 109 common files, including
  the 45 under `results/holdout/`, and the read log kept its 7 lines. The restart did not touch HOLDOUT.

**Operational deviations** (PREREG Amendment 3): forests built with n_jobs 4 (the same trees; only the float order of
the average differs); the crash-safe checkpoints (none was read back in the read); the next-close definition; base
comparators under next-close and synthetic costs; the point-in-time and actual-fund-only sensitivities as cell
filters; KM not defined for X7.

**After the read.** An independent checker re-derived every reported number with its own code: 258 checks, 0
mismatches (`checker/m03_ho_recheck.py`, `checker/m03_ho_recheck.json`). It made one logged verification read (read
log, 2026-12-16T04:30:28Z; `checker/m03_ho_panel_check.py`, `checker/m03_ho_panel_check_HOLDOUT.json`, 9 minutes):
the calendar, universe, price bars, the R^2, the fund flags of all 2,512 cells, all 11 path variants re-simulated
from prices and the saved targets, and both forests re-fitted at the first two refits all match (predictions within
5.6e-17 with n_jobs 2). An adversary then ran post-hoc diagnostics (`adversarial/adv_ho_*.py`,
`adversarial/adv_dev_*.py`; its 11 HOLDOUT price loads are logged in `adversarial/adv_ho_reads.jsonl`) and also
reproduced the daily files exactly from the saved targets (`adversarial/adv_ho_repro.json`). Nothing was selected or
tuned.

Findings on this read (HC-n = the checker's, HA-n = the adversary's):

| Finding | What | Effect |
|---|---|---|
| HC-1 | The verification read was made once and logged; nothing else changed | none |
| HC-2 | n_jobs 2 instead of 4 changes the forest predictions by about 1e-17 | none |
| HC-3 | For MU, NVDA and TSM the breaker never fired in a full block, so the finalist equals its base for them | the one-stock lines say nothing about the breaker (section 9) |
| HC-4 | The `cells_kept_of_run_name_blocks` counts in `m03_holdout.json` (1,778 and 1,693 of 2,512) include 263 non-member cells; the statistics use the 1,698 and 1,615 member cells | count label only; no number changes |
| HC-5 | Reading "the fund already traded at the block start" as "by the block's first session" would flip 1 cell (block 7, RDW) | effect not computed (section 12) |
| HC-6 | `ml_common.r2_kill`'s docstring says member-run names; the code, and the reported R^2, use every name with a forecast | on member cells only R^2 is -0.0152 (post hoc), the same sign |
| HC-7 | T10's calm (32) and volatile (11) episodes add up to 43 of 37 | by definition: 6 episodes have trades in both regimes (`results/holdout/T10/exits/T10-mix-X2_a10b10-K1/trades.parquet`) |
| HA (label) | `results/holdout/M03/meta.json` says "KILLED (R^2 <= 0)" | the kill rules are DEV-only (PREREG 6); on HOLDOUT the R^2 is report-only and M03 is not killed |
| HA-1 to HA-9, HA-11, HA-12 | Post-hoc diagnostics of what drives the result | sections 4, 5.4, 7, 8 and 9; no label changes |
| HA-10 | 6 of 78 intraday breaker exits made while an actual fund was held fill the fund leg below the fund's own low (the frozen NAV mapping; ADV-9) | the fill is pessimistic; bounding it adds about +0.003% a year |
| HA-13 | The adversary's HOLDOUT loads were logged separately; the T10-era checker scripts `checker/t10_ho.py` and `checker/ho_bench.py` read HOLDOUT prices with no log entry | disclosed (PREREG Amendment 3, item 11); no label depends on them |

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
13.7% a year, above the placebo's 90th percentile (1.8%). M-pool PBO 0.172; DSR 0.0036 at K = 292. HOLDOUT: read
once (section 2.2); the result follows the DEV findings below.

On DEV the adversary found it fragile (`adversarial/adv_x7phase.py`, `adv_nextclose.py`, `adv_m03*.py`, `adv_pbo.py`):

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

**HOLDOUT read of M03-X7dd25-K1** (2025-07-01..2026-11-27: 16 full 21-session blocks; the 20-session partial block
at the end is left out of the block statistics; 157 names, 127-150 per block; `results/holdout/m03_holdout.json`,
reproduced by `checker/m03_ho_recheck.py`):

| HOLDOUT, per year | Finalist M03-X7dd25-K1 | Base M03 (carried, no breaker) |
|---|---|---|
| Log growth (hold stock +13.8%, hold +2x fund -44.4%) | +27.7% | +33.6% |
| Excess vs hold-stock: block t (df 15), one-sided p | **+13.9%**: t 0.91, p 0.188 | +19.8%: t 1.28, p 0.110 |
| Newey-West t; information ratio | 0.90; 0.79 | 1.24; 1.11 |
| Calm (14 blocks) / volatile (2 blocks) | +12.3% / +25.2% | +17.7% / +34.7% |
| Excess vs hold +2x fund | +72.1% (t 1.51) | +78.0% (t 1.71) |
| Max drawdown: median run / worst run | -36.8% / -75.6% | -37.2% / -69.5% |
| Turnover; cost drag | 7.6; 0.47% | 6.1; 0.38% |
| Mean exposure (1 = the stock) | 0.66 | 0.73 |
| Main hypothesis: Holm (family of 4) -> label (PREREG 12) | 0.754 -> **promising** | outside Holm |
| Exit hypothesis (finalist minus base) | -5.9% (t -0.99, p 0.832), Holm 1 -> **failed** | |

"Promising" is the plan's mechanical label for a positive estimate that misses a bar. With 16 blocks the
Holm-adjusted p had to be at most P(T15 >= 2) = 0.032, so the raw p had to be below about 0.008; it was 0.188.

The return forecast's pooled out-of-sample R^2 vs the zero forecast was -0.0065 (90% CI -0.068 to 0.055; n 51,272;
correlation 0.10; `results/holdout/M03/meta.json`). This is report-only: the kill rules apply on DEV (PREREG 6), so
M03 is not "killed" on HOLDOUT, although the shared code writes "KILLED (R^2 <= 0)" into that file.

Sensitivities (finalist excess vs hold-stock; `m03_holdout.json` `sensitivities`; definitions in PREREG Amendment
3): K2 +15.6% (t 1.03), K3 +15.1% (t 1.00), next close +14.9% (t 0.96), synthetic costs 12.2% / -8.1% +13.9%
(t 0.91), point-in-time fund universe +21.8% (t 1.44), actual-fund-only +22.5% (t 1.48). KM is not defined for X7.
None reaches the bar, and the breaker loses to its base under every one (-4.2% to -5.9% a year).

What drives the HOLDOUT estimate (**post hoc**, adversary; nothing selected, no label changes):

- **It depends on the phase of the monthly calendar** (HA-1; `adversarial/adv_ho_decphase.json`). Moving all 16
  decisions after the opening by -10 to +10 sessions (each moved decision uses the model's own target for that date)
  gives a median finalist excess of +0.4% a year (range -13.1% to +17.9%); 9 of the 20 shifts are at or below 0 and
  only 1 beats the as-run +13.9%. Base: median +6.3%. On DEV the same test put the finalist's +15.6% above all 20
  shifts (median -4.6%; `adversarial/adv_dev_decphase.json`): the DEV selection found a favourable phase.
- **It is not leverage** (HA-2; `adversarial/adv_ho_leverage.json`, `adv_ho_mix.json`). Mean exposure was below 1
  (0.66; base 0.73), and constant mixes at the same mean exposure earned -5.9% to +1.6% a year.
- **It is market timing, not stock choice** (HA-3; `adv_ho_leverage.json`, `adv_ho_shuffle_xs.json`,
  `adv_ho_shuffle_time.json`, `adv_ho_forecast.json`). Giving every name the same month-by-month average target earns
  +20.7% a year (t 1.58), 105% of the base's excess. Shuffling targets across names on the same date keeps most of
  it (base mean +17.4% over 200 draws); shuffling them across dates removes it (base mean -2.7%; 0 of 200 draws at
  or above the actual). The cross-sectional part of the base's excess is -6.8% a year (t -1.50). The average target
  at each decision correlated 0.60 with the next block's average return from holding the stocks (16 blocks).
- **Two sell-off months carry it** (HA-4; `adv_ho_concentration.json`). Blocks 4 (2025-10-29..11-26) and 12
  (2026-07-02..07-31), entered with low average targets (0.34 and 0.44), give 117% of the finalist's summed excess;
  without them it is -2.7% a year (t -0.23). In the 6 blocks where holding the stocks lost, the finalist beat them
  by 75.3% a year; in the 10 where holding them gained, it trailed by 22.9% a year.
- **The forecasts** (HA-6; `adv_ho_forecast.json`, `adv_ho_r2.json`). The volatility forecast was accurate (per-date
  rank correlation with realized volatility 0.81), but sizing by it alone at the same mean exposure earned +0.9% a
  year (t 0.05). The return forecast had no cross-sectional skill (per-date rank IC 0.022, t 0.36); 75% of its
  squared error is cross-sectional.

So the HOLDOUT estimate is positive and labelled "promising", but post hoc it is a bet on the overall market level
with 16 outcomes, its size depends on the calendar phase, and it is not evidence that the model picks stocks.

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
| M03 path + X7 breaker | DEV | base +1.9% / yr vs stock | dd25 +15.6% / yr vs stock | placebo p90 +1.8% / yr over base | | | finalist; fragile (ADV-1) |
| M03 path + X7 breaker | HOLDOUT | base +19.8% / yr vs stock | dd25 +13.9% / yr vs stock | placebo not run on HOLDOUT | | | breaker minus base -5.9% / yr (t -0.99): exit failed |

Sources: `results/dev/exits_r1/summary.csv`, `results/dev/exits_theorems/t10_summary.csv`,
`results/holdout/holdout_results.json`, `results/dev/exits_ml/summary.csv`, `results/dev/exits_ml/x7/summary_x7.csv`,
`results/holdout/m03_holdout.json`.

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
| Signal minus C3, per episode | t 1.30 | +0.84%, t 0.89, Holm 0.754 -> **promising** |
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

Holm 0.754 is the final family of 4, adjusted after the M03-X7dd25-K1 read (`results/holdout/m03_holm_family.csv`);
at the T10 read, with the two M03 hypotheses entered at p = 1, it was 0.763. The label is the same. The calm and
volatile episode counts add up to more than 37 because 6 episodes have trades in both regimes (HC-7).

Files: `results/holdout/holdout_results.json` (now with a note pointing to the final Holm family),
`results/holdout/m03_holm_family.csv`, `results/holdout/T10/`, `results/dev/T10/`.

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
- **HOLDOUT (M03-X7dd25-K1, the one read):** the breaker lost to its base by 5.9% a year (t -0.99, one-sided p
  0.832; calm -5.4%, volatile -9.5%; `results/holdout/m03_holdout.json` `exit_X7_minus_base`): **failed**. Post hoc
  (HA-5, `adversarial/adv_ho_breaker.json`): it fired 336 times (296 intraday stops; 40 fills at the open after a
  gap, mean slippage 4.1%, worst 20.0%) in 145 of 157 names and kept 7.8% of name-sessions in cash; 38.7% of the
  336 spells saved money against staying in. Almost all of the loss is one episode: the 57 spells that began in block
  10 (May 2026, re-entry at the 2026-06-01 close) cost -10.93 of the total -11.03 log; without that block the exit
  statistic is -0.15% a year (t -0.07). Its sign does not depend on the re-entry phase: re-entry calendars shifted by
  1 to 10 sessions either way give -8.4% to -5.0% a year, and 0 of 20 beat the base. On DEV the breaker's gain
  hinged on one re-entry date; on HOLDOUT its loss hinges on one episode.

### 5.5 Answer to "which exit, watched how closely, adds growth beyond holding for the same time?"

None that survives the controls. On DEV, 0 of 23 R1 exits and 0 of 65 M09 exits passed both C1 and C2 under
resting orders; the T10 bracket passed on DEV and failed on HOLDOUT; the M03 breaker passed on DEV only at its frozen
calendar and lost to its base on HOLDOUT (-5.9% a year, t -0.99: failed). Resting orders (K1) were not reliably
better than a 3:25 pm close check (K2) on DEV. On HOLDOUT the T10 finalist lost under every cadence (K1 -0.45, K3
-0.65, K2 -0.69 a year), and the M03 breaker lost to its base under every cadence (K1 -5.9%, K2 -4.2%, K3 -4.7% a
year; `results/holdout/m03_holdout.json` `sensitivities`). The one place where watching matters is risk: intraday
stops cut the left tail on the 2x fund (synthetic fund: K1 raised mean log return in 8 of 8 pairs, +4.0% per trade
on average, none with t >= 2). Exits shorten holds, and shorter holds in a 2x fund cut variance drag; but that saving
is already in C1.

## 6. DEV and HOLDOUT summary

| Hypothesis | DEV | HOLDOUT (one-sided p) | Holm, family of 4 | Label |
|---|---|---|---|---|
| M03-X7dd25-K1, main: excess vs hold-stock | +15.6% a year, t 1.03, 15 blocks; DSR 0.0036; fragile (ADV-1, ADV-2) | +13.9% a year, t 0.91, 16 blocks (p 0.188) | 0.754 | **promising** |
| M03-X7dd25-K1, exit: finalist minus its base | +13.7% a year, t 1.10; above the placebo's 90th percentile (1.8%) | -5.9% a year, t -0.99 (p 0.832) | 1 | **failed** |
| T10-mix-X2_a10b10-K1, main | signal minus C3 t 1.30 | +0.84% per episode, t 0.89, 37 episodes (p 0.191) | 0.754 | **promising** (rule lost money) |
| T10-mix-X2_a10b10-K1, exit | exit minus C1 t 1.87 | t -0.004 (p 0.501) | 1 | **failed** |
| M03 base (carried for comparison, outside Holm) | +1.9% a year, t 0.13 | +19.8% a year, t 1.28 (p 0.110) | | no label |

Holm family of 4 declared hypotheses, adjusted once after both reads (`results/holdout/m03_holm_family.csv`;
`m03_holdout.json` `holm` and `labels`). To be "tested", an adjusted p had to be at most P(T15 >= 2) = 0.032 (M03,
16 blocks) or P(T36 >= 2) = 0.027 (T10, 37 episodes), so the smallest raw p had to be below about 0.008; the
smallest was 0.188. Benjamini-Hochberg: 0.381, 0.832, 0.381, 0.669; Bonferroni: 0.754, 1, 0.763, 1. With K = 292,
292 x p = 1 for all four. Harvey-Liu-Zhu t >= 3: none. DSR on DEV: 0.0036 (M03-X7), 0.158 (T10). PBO: M paths 0.172
(within M03 0.592), R1 family 0.757, T paths 0.652. At the T10 read the M03 hypotheses entered at p = 1 and T10
main's Holm was 0.763; `results/holdout/holdout_results.json` now begins with a note that points to the final
family (nothing in it was deleted).

HOLDOUT benchmarks (157 names, 16 full blocks): hold stock +13.8% a year (log), hold +2x fund -44.4%, fund minus
stock -58.2% (t -1.68; 26.6% of fund sessions synthetic), cash 0.

## 7. Calm vs volatile (VIX close < 20 before the block or entry)

- DEV T pool (20 calm, 6 volatile blocks): the Kelly rules gain a little in calm blocks and lose heavily in volatile
  ones (T01 +5.5% / -96.3%), because low exposure misses rebounds. Holding the fund vs the stock: calm -48.5%,
  volatile +57.0%.
- M03 on DEV: calm +16.8%, volatile -28.0%; with the breaker +23.2% / +0.33% (fragile).
- M03 on HOLDOUT (14 calm and 2 volatile blocks; the volatile ones, March and April 2026, had VIX closes of 21.4 and
  25.3 before them): finalist calm +12.3%, volatile +25.2%; base +17.7% / +34.7%; the breaker lost in both (-5.4% /
  -9.5%) (`results/holdout/m03_holdout.json`). The volatile figure rests on 2 blocks, fewer than the 3 the plan asks
  of a regime on DEV (PREREG 11), so it is noted, not evidence. Post hoc (HA-9, `adversarial/adv_ho_checks.json`): 7
  of the 14 calm blocks had VIX at or above 20 inside the block, and the 5 calm blocks in which holding the stocks
  lost give 185% of the finalist's summed excess, so the split by VIX before each block says little here.
- R1 on DEV: positive in both (calm +5.6% log, 30 episodes; volatile +4.7%, 21). T10 on HOLDOUT: calm -0.66% per
  episode over C3 (32), volatile +3.73% (11).

## 8. Actual vs synthetic funds

- Synthetic funds use the brief's all-in costs (11.8% a year for +2x, 14.9% for -2x) and are flagged. DEV leans on
  them: 46-86.5% of fund sessions in the theorem paths, 79.3% in the M pool, 71% of M03-X7's fund-holding sessions.
- Theorem paths lose to the stock in both subsets (`results/dev/theorem_paths_actual_vs_synthetic.csv`; e.g. T01
  -14.9% on actual-fund blocks, -17.5% on the rest).
- On DEV, M03-X7 on name-blocks with an actual fund: +16.0% a year (t 1.39); without: +15.1%.
- On HOLDOUT the finalist held a synthetic fund in 19.7% of its fund-held sessions (3.5% of all sessions); holding the
  fund in every name: 26.6%. Point-in-time fund universe: +21.8% a year (t 1.44; 106 names per block);
  actual-fund-only: +22.5% (t 1.48; 101 names per block) (`results/holdout/m03_holdout.json` `sensitivities`). Post
  hoc (HA-11): the higher excess on these subsets comes from a weaker benchmark there (holding the stock grew -4.4%
  and -4.2% a year on the same cells), not from stronger growth (the finalist grew 17.4% and 18.3% there, against
  27.7% over all cells).
- R1 through actual funds: 18 trades in 11 episodes (too few to label).
- Cost-frame caveat (survey_math note 4): the brief's synthetic costs mix cash frames; in a cash-0 frame the DEV
  median carries are 12.2% (+2x) and -8.1% (-2x). The pre-declared sensitivity was run on HOLDOUT for M03: +13.9% a
  year (t 0.91), within 0.1% of the main result. It was not run for T10, whose HOLDOUT trades never held a fund
  (`results/holdout/holdout_status.json`).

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

ANT note:
The author of this analysis is made by Anthropic, has no non-public information about it, and treated ANT like any other stock.
ANT's funds began on 2026-11-20, so this round has no DEV or HOLDOUT test of ANT; the prior round found no edge at
ANT's scheduled events.

**One-stock rule (PREREG 13).** Candidates with a +2x fund of at least $50M AUM and 12 DEV blocks: MU, NVDA, TSM
(ALAB, CRDO, CBRS and ANT are out on AUM or history; for ANT: The author of this analysis is made by Anthropic, has
no non-public information about it, and treated ANT like any other stock). Under M03-X7dd25-K1 the DEV information
ratios are MU 1.673, TSM 1.644, NVDA 1.476, so the pick is **MU**: DEV +79.2% a year vs holding MU (t 1.87).

HOLDOUT, under the finalist, over each name's 16 full blocks (`results/holdout/m03_holdout.json` `one_stock`):

| Name (fund) | DEV excess vs hold-stock (t) | HOLDOUT excess vs hold-stock (t) | HOLDOUT excess vs holding the fund | $10,000 after the 16 blocks: finalist / hold stock |
|---|---|---|---|---|
| **MU (MUU), the pick** | +79.2% (1.87) | +21.4% (0.67): **confirmed** (excess > 0) | -63.6% | $101,018 / $75,970 |
| NVDA (NVDL) | +34.3% (1.65) | +14.4% (1.18) | +15.0% | $16,428 / $13,550 |
| TSM (TSMX) | +42.4% (1.84) | +30.1% (2.63) | +6.5% | $28,851 / $19,318 |

- "Confirmed" is the plan's bar for the one pick (PREREG 13): a confirmation, not a test. It says nothing about the
  breaker: X7 never fired on MU, NVDA or TSM in a full block, so the finalist equals its base for all three (HC-3).
- It carries no MU-specific evidence (post hoc, HA-8; `adversarial/adv_ho_onestock.json`). The model's common
  month-by-month exposure applied to MU would have beaten holding MU by 26.4% a year (t 0.81), more than the
  finalist's 21.4% (finalist minus that path -5.0%, t -0.24). MU rose 152% a year (log) while the finalist held on
  average 0.52 of the sleeve; holding MUU beat holding MU by 85.0% a year (t 1.09), and the finalist trailed holding
  MUU by 63.6% a year (t -0.69). MUU traded on every HOLDOUT session (no synthetic fund).
- TSM's t 2.63 (raw one-sided p 0.0095) is the largest of the three, but TSM was not the pick, and choosing it now
  would be selection on HOLDOUT. Post hoc (HA-7; `adversarial/adv_ho_concentration.json`, `adv_ho_onestock.json`):
  adjusted for the 3 candidates its p is 0.029; among the 121 names with 16 blocks it ranks 3rd (ARM t 2.74, ASML
  2.67), adjusted for 121 names its p is 1.0, and 5 of the 121 (4.1%) have t >= 2. Names share the same blocks, so
  their t values are correlated. TSM has no label.
- On DEV, MU's breaker gain (+46.9% a year over its base) came from one block (block 38, +0.72 log; the other blocks
  give -11.2% a year, ADV-2), and 35% of MU's fund-holding sessions were synthetic (fund before MUU existed). Under
  the plan's next-close sensitivity on DEV the finalist fails its selection gates (ADV-1), and then PREREG 13 gives
  no pick.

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
- **Not for timing, and not for bets against.** No model here forecast the drift well enough (best DEV R^2 +0.002;
  on HOLDOUT M03's return forecast scored R^2 -0.0065 against the zero forecast). Every inverse-fund strategy in the
  prior round lost, and holding both +2x and -2x funds lost 0.90% per block on DEV.

## 11. Sizes per $10,000

Only results labelled "tested" get a size. **None is tested, so every size is $0 per $10,000:** M03-X7dd25-K1
(promising), its breaker (failed), T10-mix-X2_a10b10-K1 (promising; the rule lost money), T10's exit (failed), and
the MU one-stock pick (confirmed, which is not a test). The current practice the prior round documented stays as it
is.

## 12. NOT RUN (time or tools), with the reason

- For M03-X7dd25-K1 on HOLDOUT (`results/holdout/m03_computed.json` `not_computed`): the KM cadence (not defined
  for X7; PREREG Amendment 3, item 6), the X7 spell placebo, M03-X7dd15, T05 (the DEV kill comparator), the other M
  variants, and the T-family paths, DSR and PBO. None is a declared HOLDOUT hypothesis.
- The effect of the other reading of the point-in-time fund flag (HC-5; 1 cell).
- PREREG 12 sensitivities for T10 on HOLDOUT (next-close execution, KM): time. Its HOLDOUT trades never held a fund,
  so the cost and actual-fund-only sensitivities would not change it (`results/holdout/holdout_status.json`).
- HOLDOUT daily-reset identity on actual funds; M09 PBO.
- Foundation models (Chronos-Bolt, TimesFM, Moirai, Lag-Llama, Kronos) and torch/TensorFlow models (DMN LSTM,
  ALSTM, TRA, HIST, Momentum Transformer, FinRL, QuantConnect CNN-LSTM): no torch. Meta-labeling of R1: too few
  episodes. GJR-GARCH Kelly: CPU budget. M08 used 50 trees, not 200.
- Option-based theorem rules (put-call parity, variance risk premium, P vs Q): no option history on disk.
- Checks not re-derived: the X7 placebo's 90th percentile, T01-T09 by an independent checker (the builder's own
  check covered T05-T07), the HOLDOUT C3 under shifted calendars, a scaler look-ahead check of M02 and M05 (both
  already killed), and the adversary's post-hoc HOLDOUT diagnostics (HA-1 to HA-12; checked here only against the
  adversary's own output files, not re-derived by the checker).

## 13. What would change the conclusion

- A forward, out-of-sample log of M03 (with or without the breaker) over many more monthly decisions. Sixteen blocks
  gave t 0.91; at the HOLDOUT block Sharpe ratio of the excess (0.23 per block, `results/holdout/m03_holdout.json`),
  t = 2 would need about 77 blocks, more than six years.
- A result that does not depend on the decision phase. Post hoc, the HOLDOUT estimate is near 0 on most neighbouring
  monthly calendars (HA-1), and the DEV selection favoured its phase. A phase-free version would have to be
  pre-registered and tested on new data; choosing one from this HOLDOUT would be selection on HOLDOUT.
- A drift forecast with real out-of-sample skill across stocks (post hoc, M03's HOLDOUT per-date rank IC was 0.022,
  t 0.36); the vehicle math shows the value of even R^2 0.5% is small (at most 1.25% a year from fund switching).
- A forward, out-of-sample log of R1 entries (R1's HOLDOUT is contaminated).
- A T-bill series on disk (fixes the cash-frame artifact in the -2x carry).
- Option chain history (for covered calls, cash-secured puts and deep in-the-money calls vs the fund).

## 14. Files

Plan: `docs/PREREG.md` (with Amendments 1-3). Surveys: `docs/survey_math.md`, `docs/survey_ml.md`. Failures:
`docs/FAILURES.md`. Sources: `docs/SOURCES.md`. Finalists: `docs/FINALISTS.json`, `results/selection.json`.
HOLDOUT: `results/holdout/` (read log `holdout_reads.log`; T10 read: `holdout_results.json`, which now begins with a
note pointing to the final Holm family; M03-X7dd25-K1 read: `m03_holdout.json`, `m03_holdout_summary.txt`,
`m03_holm_family.csv`, `m03_computed.json`, `M03/meta.json`, `M03-X7dd25-K1/calendar.json`). `holdout_status.json`
and `holm_family.csv` were written at the T10 read; their M03 and one-stock entries are superseded by the M03 read.
Runner and its reviews: `code/ml_holdout_m03_r1.py`, `code/ml_holdout_m03_r1_checks.py`, `code/ml_holdout_m03.py`,
`code/ml_holdout_m03_checks.py`, `code/skeptic_m03_r1.py`, `code/skeptic_m03_r1_crash.py`, `code/review_r2_*.py`;
results in `results/rehearsal_m03/`, `results/rehearsal_m03_r1/`, `results/skeptic_m03_r1/`,
`results/review_r2/`; run log `logs/M03_holdout_read.log`. Fixes: `results/fixes_before_after.csv`,
`results/amendment1_k292.json`. Checker: `checker/` (this read: `m03_ho_recheck.*`, `m03_ho_panel_check*`).
Adversary: `adversarial/` (this read, post hoc: `adv_ho_*`, `adv_dev_attribution.*`, `adv_dev_decphase.*`).
