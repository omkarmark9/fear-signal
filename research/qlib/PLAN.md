# Qlib on US stocks: plan, written before any US result was seen

Question: does Microsoft Qlib's published recipe, used the way it was designed (rank a broad list of
stocks every day), pick US stocks well enough to be worth trading, and does it improve model 1?

## Fixed choices (nothing is tuned)
- Code: pyqlib 0.9.7's own Alpha158 handler, LGBModel and TopkDropoutStrategy. Hyperparameters exactly as in
  examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml.
- Control: China CSI300 on Qlib's own data, train 2008-2014, validate 2015-2016, test 2017-01 to 2020-08.
  Must land near the published IC 0.045 / RankIC 0.047, else our setup is wrong and nothing else counts.
- T1 (primary): S&P 500 members as of each day, same label (close t+1 to close t+2).
  a) published dates, on Qlib's own US data: test 2017-01 to 2020-10
  b) recent years: for each test year Y in 2021..2026, train Y-9..Y-3, validate Y-2..Y-1 (the published
     7y/2y shape rolled forward). Prices from Yahoo. Nothing after 2026-11-27.
- T2: same as T1 but the label is the 20-session return (close t+1 to close t+21), held in 20 staggered books.
  This is the version a person could trade, with far less turnover.
- T3: T1b's yearly models used to rank our 134 AI names against each other, 2023-2026. The list was drawn up in
  2026, so only the comparison inside the list means anything.
- T4 (risk): Alpha158 + LightGBM for "sharp drop next day" on the 134 names, 2025 and 2026, each fitted only on
  earlier data, against the same baseline used in docs/FEEDS.md (with and without the daily open/high/low ranges).
- Portfolio for T1/T3: hold the top 50 (T3: top 15), swap 5 a day (T3: 2), equal weight, trades at the next close.
- Costs: 2 bp a side for S&P 500 names, 5 bp a side for the AI list; the break-even cost is reported too.
- Compared with: the equal-weight list it picks from (primary), and SPY / QQQ.

## Bar
- "Works": after-cost excess over the equal-weight list with t >= 3, positive in 2017-20 and in 2021-26.
- "Lead": t >= 2 in both windows. Anything less: not used.
- T4 works if log loss improves with t >= 3 and the same sign in both years.

## Power, before looking
- t = IR x sqrt(years). About 9.8 test years, so t = 3 needs IR 0.96 and t = 2 needs IR 0.64.
- Qlib's published China result (IR 1.02 over 3.6 years) is itself only t = 1.9; its best model (IR 1.34) is t = 2.5
  and was the best of about 18.

## Known biases, stated in advance
- Yahoo lacks many companies that were bought or failed, so T1b leans towards survivors (coverage will be reported).
- About 1,000 trials were already run in this project, so a lone pass at t = 2 would be weak evidence.
- Calm and volatile markets: only the strategy's excess over its list is split, never the index's own return.

---
# Correction round, written 2026-12-29 05:05 ET, before the rerun

Everything above this line is the original plan, unchanged. Three checkers found errors in the first run. This round fixes them and
reruns everything once. The bar does not move.

- Data: put back index members that were left out (First Republic as FRCB, GPS as GAP, WLTW as WTW, and FOX, FOXA, NWSA, IR, UA from their
  first valid price); use WestRock's and MeadWestvaco's own prices instead of Smurfit Kappa's; correct S&P 500 membership for 2017-20;
  repair two false price jumps (ETN 2019-08-15, LYB 2019-01-14).
- Simulator: holdings drift instead of being levelled every day for free; a name that leaves the index stays until its batch ends;
  results are filed under the day the money was made, not the day of the signal.
- Luck: every LightGBM version is fitted with seeds 0 to 4 and scored with several orders for tied names. The average is the result, and
  the range is shown.
- Qlib's Linear model (published settings) joins on both labels. It is an addition made after a checker saw it do well on the first data,
  so its result carries that hindsight.
- Same comparisons (equal-weight list first, then SPY and QQQ) and costs (2 bp a side; 5 and 10 bp shown). Same bar: works = t of 3 or more
  against the list and positive in both windows; lead = t of 2 or more in both windows.
- T4: model 1 is refitted on earlier years only, so neither side has seen the test year. docs/FEEDS.md gets the same repair.

---
# Second correction, written 2026-12-29 05:45 ET, before the rerun

A second set of three checkers rebuilt the results table and agreed with it, but found four errors. Only these change. No setting, bar or
comparison moves.

- 2017-20 list: until 2020-03-03 the ticker IR in Qlib's prices is Gardner Denver, which was not a member. The member, Ingersoll-Rand, has
  its prices under TT. The list now uses TT for those years. The 2017-20 models are refitted and rescored.
- 2017-20 prices: a third false jump is repaired. HWM on 2020-04-01 becomes -7.0% instead of -17.8% (13.20 plus a quarter of the 6.92 spun
  off, against 16.06), and its scores are blank for the next 60 sessions, as for ETN and LYB.
- Luck of picking the best of four: blocks now wrap around the end of the data, and the real and redrawn results use the same t.
- docs/FEEDS.md: the off-exchange direction row starts in 2025 like every other row.

Two statements in the round above were wrong. It was saved at 04:57 ET, not 05:05. MeadWestvaco has no prices in either source, so it
stays out. Ingersoll-Rand before March 2020 is also missing from the 2021-26 set. Both gaps touch training years only, and that set is
not refitted.
