# Does Microsoft's Qlib help?

Run on 2026-12-29. **Short answer: no, not enough to use.** Its stock rankings did not reliably beat SPY or QQQ, and its
sharp-drop odds add nothing reliable to model 1. Its simplest model did best, but it still misses the bar set in advance.

- The plan was written before any US result: `research/qlib/PLAN.md`. Its first part has sha256 `fbcab7f666b3261d...`.
- Independent checkers then found mistakes, in two rounds. Each data fix was written into the plan before its rerun. The
  numbers below are the corrected ones, and the main output is in `research/qlib/results/`.
- Published settings, nothing tuned. No price data after 2026-11-27 in any test.
- This is a backtest. Nothing is live, and no frozen or locked file was changed.

## What Qlib is

- **A free research toolkit** (MIT license): 158 price and volume measures, models that score every stock each day, a
  rule that holds the 50 best and swaps 5 a day, and a backtester.
- **It ranks stocks against each other, and its standard setup is always invested.** It never says "don't buy".
- **It has no resting sell order, stop or time limit.** It cannot test "buy, then sell at +x%" without new code. This
  repo's own engine already can (`research/fy/code/letf_engine.py`). Here, 8 sell rules were tried on stocks, their 2x
  funds and simulated 2x funds, and 0 of the 23 tests beat both simple controls (`research/levered/docs/REPORT.md`, 5.1
  and 5.5).
- **All its example settings are for Chinese stocks.** The setup here reproduces its published China result: a daily score
  (IC, the correlation between forecasts and results) of 0.046 against 0.045 published.

## Picking US stocks

S&P 500 members as they were on each day, top 50, after costs of 2 bp (0.02%) a side. Each cell is the extra return a
year, with its t. "The list" is an equal mix of the same stocks.

| Version | Years | Against the list | Against SPY | Against QQQ |
|---|---|---|---|---|
| LightGBM, predicts 1 day | 2017 to Oct 2020 | +3.8% (0.94) | +0.8% (0.12) | -10.1% (-1.09) |
|  | 2021 to Nov 2026 | +1.3% (0.55) | +0.1% (0.02) | -1.5% (-0.26) |
|  | **both** | **+2.3% (1.06)** | **+0.4% (0.11)** | **-4.9% (-0.98)** |
| LightGBM, predicts 20 days | 2017 to Oct 2020 | +3.6% (1.03) | +0.7% (0.13) | -9.5% (-1.28) |
|  | 2021 to Nov 2026 | +3.1% (1.88) | +1.9% (0.57) | +0.6% (0.10) |
|  | **both** | **+3.3% (1.94)** | **+1.4% (0.48)** | **-3.3% (-0.70)** |
| Linear, predicts 1 day | 2017 to Oct 2020 | +3.3% (1.02) | +0.3% (0.06) | -10.6% (-1.50) |
|  | 2021 to Nov 2026 | +7.0% (2.20) | +5.7% (1.58) | +4.2% (0.72) |
|  | **both** | **+5.5% (2.39)** | **+3.6% (1.29)** | **-1.7% (-0.37)** |
| Linear, predicts 20 days | 2017 to Oct 2020 | +3.7% (1.37) | +0.8% (0.17) | -9.4% (-1.38) |
|  | 2021 to Nov 2026 | +3.2% (1.40) | +2.0% (0.60) | +0.7% (0.12) |
|  | **both** | **+3.4% (1.94)** | **+1.5% (0.56)** | **-3.2% (-0.72)** |

The bar was t of 3 against the list and positive in both windows to call it working, or t of 2 in both windows to call it
a lead. **No version meets either.**

- **These leads add up daily differences.** Compounded, which is what an investor gets, the four "both" rows are -0.5%,
  +0.8%, +3.6% and +1.0% a year against SPY, and -5.6%, -3.6%, -1.4% and -3.4% against QQQ.
- **The Linear model was not in the first plan.** A checker added it after seeing it do well, so its numbers carry some
  hindsight.
- **Luck:** if none of the four had any edge, the best of them would still look this good 1% of the time against the list,
  about 14% against SPY and 72% against QQQ. The 1% ignores the hindsight above and about 1,000 earlier trials in this
  project.
- **Noise:** LightGBM rows average 5 random seeds and 10 orders for tied names. Single runs ranged from +0.4% to +5.4%
  (1 day) and +2.4% to +4.4% (20 days) against the list. Replacing one wrong company in the 2017-20 list moved the 1-day
  result for those years by a full point a year. Small numerical choices move the Linear lead for 2021-26 between +6.1%
  and +7.0%.
- **It trades a lot.** The 1-day versions swap 5 of 50 stocks every day. At 10 bp a side the Linear lead over the list
  falls to +1.4% (t 0.62).
- **In dollars,** the Linear model made about $361 a year more than SPY on $10,000 before tax, and $140 less than QQQ.
  With 24% tax on each year's trading gains, it made $126 more than an SPY holding that is sold and taxed 15% at the end of
  each window, and $36 less than one that is simply kept.
- **Most of the gain comes from a few stretches.** 2020 and 2025 supply 56% to 89% of each version's lead over the list.
  Without the last 40 sessions, the Linear lead over QQQ since 2021 falls from +4.2% to +1.6% a year.
- **Calm and volatile markets:** the leads over the list were +8% to +11% a year with the VIX at 20 or more (t 1.6 to 2.2),
  and -1% to +4% below 20 (t -0.7 to 1.6).
- **Best published model (DoubleEnsemble), 2017 to Oct 2020 only, one seed:** +6.3% against the list (t 0.89), +3.2%
  against SPY (0.34), -7.7% against QQQ (-0.67).

**Which stock will beat the others is very hard to learn from these inputs.** Training stops when a model no longer
improves on two held-out years. In 36 of 70 LightGBM fits, even the best model was worse there than a constant guess, and
the best of all 70 beat it by 0.24%. The 1-day scores ranked stocks a little better than chance (t 1.1 to 3.1), at a
twentieth to a fifth of the strength seen in China. Fitted to sharp drops instead, the same recipe found 14 to 133 useful
steps.

**Our 134 AI names cannot test this.** The list was drawn up in 2026, so it already holds the winners. The versions beat it
by about +8% to +18% a year from 2023, but so does almost any rule that picks jumpy names from it.

## Qlib's inputs on 2x single-stock funds

An earlier study here gave the same 158 inputs, plus 6 market ones, to a similar model that mixed a stock, its 2x fund and
cash (`research/levered/docs/REPORT.md`, section 4, M01). It lost 5.6% a year while the stocks gained 20.4% (t -1.40,
March 2024 to June 2025). All 131 names have a 2x fund, and about half are on our AI list. That short test
is a warning, not proof.

## Sharp-drop odds for our 134 names

Same rows and scoring as [FEEDS.md](FEEDS.md): 63,031 stock-days, January 2025 to November 2026, every model fitted on
earlier years only.

| Odds | Better than a guess, 2025 | 2026 |
|---|---|---|
| Model 1 with report dates | 10.9% | 6.3% |
| Qlib with report dates | 8.9% | 3.9% |
| Both together | 11.7% | 5.9% |

- **Adding Qlib to model 1:** t 0.60, better in 2025 and worse in 2026. Not used.
- **Model 1 against Qlib on equal terms:** model 1 is ahead in both years, but t 2.18 misses the bar of 3. Without report
  dates on either side, t is 1.43. Qlib's odds were learned on S&P 500 stocks.
- **On the 29 days with 20 or more sharp drops,** all of them quoted 4% to 5%, and 32% happened.

## What others found

- **Similar tree models on large US stocks,** five papers: with Qlib's 158 inputs or similar ones, from 3.6% a year behind
  the index to 1.7% ahead ([1](https://arxiv.org/abs/2502.16789), [2](https://arxiv.org/abs/2608.30192),
  [3](https://arxiv.org/abs/2610.14959), [4](https://arxiv.org/abs/2505.15155), [5](https://arxiv.org/abs/2603.20247)).
- **Qlib's larger set of 360 inputs** did better in the two papers that show it: +1.6% a year on the S&P 500 in 2021-24
  (paper 3), and +7.6% on the Nasdaq-100 from January 2024 to June 2025 (paper 4, t about 0.7). It was not tested here.
- **A linear model on the 158 inputs** trailed by 13.6% a year in paper 3, the opposite of the result above.
- **Three US funds that let AI pick stocks** trailed the S&P 500 over five years: QRFT 10.9% a year and AMOM 10.0% against
  13.1% (to 2026-04-30), and AIEQ 2.9% against 11.5% (to 2026-11-30). The first two are slightly ahead since May 2019, at
  16.6% and 17.2% against 16.1%.
- **Microsoft's RD-Agent** reports 28.4% a year on Nasdaq-100 stocks from January 2024 to June 2025, when QQQ itself grew
  about 23% a year. On the S&P 500 in other years, other teams measured 1.6% to 6.0% above the index. Its released code
  picks ideas using the same years it then reports.

## Traps in Qlib's backtester

- **It never sells a company that has been bought out.** The dead names fill the swap slots until trading stops. In the
  2017-20 test, daily turnover fell from 20% in 2017 to almost zero by 2019.
- **By default it adds up daily returns instead of compounding them,** which flatters jumpy portfolios.
- **Its US data stops on 2020-11-10,** leans towards survivors and has false price jumps (ETN +68% on 2019-08-15).
- **Tickers that changed hands carry the new owner's prices.** IR before March 2020 is Gardner Denver, not Ingersoll-Rand.
- **Its default costs, benchmark and account size are Chinese.**

## Worth keeping

- **Past Nasdaq-100 lists.** Nasdaq's own free address, which Qlib uses, returns the members on any trading day back to
  January 2003 (`research/qlib/ndx_hist.py`). Testing on those lists avoids the hindsight in our own 134 names.

## What changed from the first run

- **Data:** First Republic, WTW, GAP, FOX, FOXA, NWSA, IR and UA were missing from 2021-26 and are back. WestRock had
  another company's prices. For 2017-20, Qlib's own member list added some later winners early, and IR was the wrong
  company.
- **Simulator:** holdings now drift instead of being evened out daily for free, and returns are filed under the day they
  were made.
- **Luck:** averages over seeds and tied names replaced a single run, and the luck odds were recomputed.
- **Numbers the owner was given earlier:** the 20-day LightGBM lead over the list was first +4.3% a year, then +3.7%, and is
  +3.3% (t 1.94). For 2017 to October 2020 the 1-day version was first given as 1.8% a year ahead of SPY. It is 0.8% ahead
  before compounding and 0.7% behind after it.
- **Model 1's odds had seen the test years.** They are now refitted on earlier years only. FEEDS.md had the same flaw and
  is corrected.

## Limits

- **Small edges would be missed.** For the Linear model, the data fit anything from 1.8% a year behind SPY to 9.0% ahead.
- **Not tested here:** Qlib's 360-input set, its neural nets, intraday data and smaller companies. November and December 2020
  fall between the two windows.
- **Some members have no prices,** mostly companies that were bought or failed: 40 of 505 in mid-2021, 6 of 503 in
  mid-2026. The list beat the equal-weight S&P 500 fund (RSP) by 0.7% to 0.8% a year, so every lead over SPY and QQQ may be
  flattered by about that much.
- **Two gaps in the training years only:** MeadWestvaco has no prices in either source, and Ingersoll-Rand before March 2020
  is missing from the 2021-26 set.

## Rerun

Scripts are in `research/qlib/`. `names.py`, `dl.py`, `fetch_fix.py`, `pit.py` and `todir_fix.py` build the data, `prep.py`
computes the measures, `roll_fix.py` and `roll.py` fit the models, and `score_fix.py`, `extra_fix.py`, `dens_fix.py` and
`t4_all.py` score them. `t_sim2.py` checks the simulator. Each file's first lines give its arguments. The membership list
comes from the public GitHub dataset `fja05680/sp500`, prices from Yahoo and Qlib's US data set.
