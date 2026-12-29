# Does Microsoft's Qlib help?

Run on 2026-12-29. **Short answer: no, not enough to use.** Its stock rankings did not reliably beat SPY or QQQ, and its
sharp-drop odds add nothing to model 1. Its simplest model did best, but it still misses the bar set in advance.

- The plan was written before any US result: `research/qlib/PLAN.md`. Its first part has sha256 `fbcab7f666b3261d...`.
- Three independent checkers then found mistakes in the first run. The fixes were written into the plan, and everything
  was rerun once. The numbers below are the corrected ones.
- Published settings, nothing tuned. No data after 2026-11-27.
- This is a backtest. Nothing is live, and no frozen or locked file was changed.

## What Qlib is

- **A free research toolkit** (MIT license): 158 price and volume measures, models that score every stock each day, a
  rule that holds the 50 best and swaps 5 a day, and a backtester.
- **It ranks stocks against each other and is always invested.** It never says "don't buy".
- **It has no resting sell order, stop or time limit.** It cannot test "buy, then sell at +x%" without new code. This
  repo's own engine already can (`research/fy/code/letf_engine.py`).
- **All its example settings are for Chinese stocks.** The setup here reproduces its published China result: daily rank
  score (IC) 0.046 against 0.045 published.

## Picking US stocks

S&P 500 members as they were on each day, top 50, after costs of 2 bp (0.02%) a side. Each cell is the extra return a
year, with its t. "The list" is an equal mix of the same stocks.

| Version | Years | Against the list | Against SPY | Against QQQ |
|---|---|---|---|---|
| LightGBM, predicts 1 day | 2017 to Oct 2020 | +2.8% (0.69) | -0.2% (-0.03) | -11.1% (-1.21) |
| | 2021 to Nov 2026 | +1.3% (0.55) | +0.1% (0.02) | -1.5% (-0.26) |
| | **both** | **+1.9% (0.88)** | **-0.1% (-0.02)** | **-5.3% (-1.06)** |
| LightGBM, predicts 20 days | 2017 to Oct 2020 | +4.4% (1.18) | +1.4% (0.26) | -8.7% (-1.17) |
| | 2021 to Nov 2026 | +3.1% (1.88) | +1.9% (0.57) | +0.6% (0.10) |
| | **both** | **+3.6% (2.05)** | **+1.7% (0.57)** | **-3.0% (-0.64)** |
| Linear, predicts 1 day | 2017 to Oct 2020 | +3.6% (1.13) | +0.6% (0.14) | -10.3% (-1.46) |
| | 2021 to Nov 2026 | +7.0% (2.20) | +5.7% (1.58) | +4.2% (0.72) |
| | **both** | **+5.6% (2.45)** | **+3.7% (1.35)** | **-1.5% (-0.34)** |
| Linear, predicts 20 days | 2017 to Oct 2020 | +3.7% (1.36) | +0.8% (0.16) | -9.4% (-1.39) |
| | 2021 to Nov 2026 | +3.2% (1.40) | +2.0% (0.60) | +0.7% (0.12) |
| | **both** | **+3.4% (1.93)** | **+1.5% (0.56)** | **-3.3% (-0.72)** |

The bar was t of 3 against the list and positive in both windows to call it working, or t of 2 in both windows to call it
a lead. **No version meets either.** LightGBM rows average 5 random seeds and 10 orders for tied names.

- **The Linear model was not in the first plan.** A checker added it after seeing it do well, so its numbers carry some
  hindsight. If none of the four had any edge, the best of them would still look this good against SPY 8% of the time, and
  against QQQ 65% of the time.
- **It trades a lot.** It swaps 5 of 50 stocks every day. At 10 bp a side its lead over the list falls to +1.6% (t 0.68).
- **In dollars,** the Linear model made about $376 a year more than SPY on $10,000 before tax, and $125 less than QQQ.
  With 24% tax on each year's trading gains, that is $137 more than SPY and $313 less than QQQ.
- **Most of the gain comes from two years.** 2020 and 2025 supply 53% to 89% of each version's lead over the list.
- **Calm and volatile markets:** the leads over the list were +8% to +11% a year with the VIX at 20 or more (t 1.4 to 2.2),
  and -1% to +4% below 20 (t -0.6 to 1.6).
- **Best published model (DoubleEnsemble), 2017 to Oct 2020 only:** +3.5% against SPY (t 0.37), -7.4% against QQQ (t -0.65).

**Direction is close to unlearnable from these inputs.** Training stops when a model no longer improves on two held-out
years. In 40 of 70 LightGBM fits, even the best model was worse there than a constant guess. The best of all 70 beat it by
0.24%. Fitted to sharp drops instead, the same recipe found 14 to 133 useful steps. Prices say something about risk and
almost nothing about direction.

**Our 134 AI names cannot test this.** The list was drawn up in 2026, so it already holds the winners. The versions beat it
by +8% to +18% a year from 2023, but so does almost any rule that picks jumpy names from it.

## Sharp-drop odds for our 134 names

Same rows and scoring as [FEEDS.md](FEEDS.md): 63,031 stock-days, January 2025 to November 2026, every model fitted on
earlier years only.

| Odds | Better than a guess, 2025 | 2026 |
|---|---|---|
| Model 1 with report dates | 10.9% | 6.3% |
| Qlib with report dates | 8.9% | 3.9% |
| Both together | 11.7% | 5.9% |

- **Adding Qlib to model 1:** t 0.60, better in 2025 and worse in 2026. Not used.
- **Model 1 against Qlib on equal terms:** model 1 is ahead, t 2.18.
- **On the 29 days with 20 or more sharp drops,** all of them quoted 4% to 5%, and 32% happened.

## What others found

- **Similar tree models on large US stocks,** five papers: from 3.6% a year behind the index to 1.7% ahead
  ([1](https://arxiv.org/abs/2502.16789), [2](https://arxiv.org/abs/2608.30192), [3](https://arxiv.org/abs/2610.14959),
  [4](https://arxiv.org/abs/2505.15155), [5](https://arxiv.org/abs/2603.20247)). In paper 3 a linear model on the same 158
  inputs trailed by 13.6% a year in 2021-24, the opposite of the result above.
- **US funds that let AI pick stocks** trailed the S&P 500 over five years: QRFT 10.9% a year and AMOM 10.0% against 13.1%
  (to 2026-04-30), and AIEQ 2.9% against 11.5% (to 2026-11-30).
- **Microsoft's RD-Agent** reports 28.4% a year on Nasdaq-100 stocks. Other teams measured 1.6% to 6.0% above the S&P 500,
  and its released code picks ideas using the same years it then reports.

## Traps in Qlib's backtester

- **It never sells a company that has been bought out.** The dead names fill the swap slots until trading stops. In the
  2017-20 test, daily turnover fell from 20% in 2017 to almost zero by 2019.
- **It adds yearly returns instead of compounding them,** which flatters jumpy portfolios.
- **Its US data stops on 2020-11-10,** leans towards survivors and has false price jumps (ETN +68% on 2019-08-15).
- **Its default costs, benchmark and account size are Chinese.**

## Worth keeping

- **Past Nasdaq-100 lists.** Nasdaq's own free address, which Qlib uses, returns the members on any past date back to 2003
  (`research/qlib/ndx_hist.py`). Testing on those lists avoids the hindsight in our own 134 names.

## What changed from the first run

- **Data:** First Republic, WTW, GAP, FOX, FOXA, NWSA, IR and UA were missing and are back. WestRock had another company's
  prices. The 2017-20 list used Qlib's own membership file, which adds some later winners early.
- **Simulator:** holdings now drift instead of being evened out daily for free, and returns are filed under the day they
  were made.
- **Luck:** averages over seeds and tied names replaced a single run. The 20-day lead over the list was first reported as
  +4.3% (t 2.60), then +3.7%. It is +3.6% (t 2.05).
- **Model 1's odds had seen the test years.** They are now refitted on earlier years only. FEEDS.md had the same flaw and
  is corrected.

## Limits

- **Small edges would be missed.** For the Linear model, the data fit anything from 1.7% a year behind SPY to 9.1% ahead.
- **Some members have no prices,** mostly companies that were bought or failed: 40 of 505 in mid-2021, 6 of 503 in
  mid-2026. The list beat the equal-weight S&P 500 fund (RSP) by 0.7% to 0.8% a year, so every lead over SPY and QQQ may be
  flattered by about that much.
- **About 1,000 trials** had already been run in this project, so a lone t near 2 is weak evidence.

## Rerun

Scripts are in `research/qlib/`. `names.py`, `dl.py`, `fetch_fix.py`, `pit.py` and `todir_fix.py` build the data, `prep.py`
computes the measures, `roll_fix.py` and `roll.py` fit the models, and `score_fix.py`, `extra_fix.py`, `dens_fix.py` and
`t4_all.py` score them. `t_sim2.py` checks the simulator. Each file's first lines give its arguments. The membership list
comes from the public GitHub dataset `fja05680/sp500`, prices from Yahoo and Qlib's US data set.
