# Pattern hunt and what it says about model 1 (2026-12-22)

A record of what was searched, what broke and what held, so that nobody searches the same data again.
Research only: nothing here places a trade, and no rule below has earned the right to size one.

## Bottom line

- **No pattern about direction survived.** Five separate searches looked at about 1.08 million variants on earlier years and froze 59. The 55 that
  promised a profit averaged +110 bp a trade there and -4 bp on the later years, after costs and net of the market's own move. That is what luck gives.
- **What stayed predictable is the size of moves.** That can set how much to hold. It does not say which way.
- **"The edge is where patterns break" was tested directly and failed.** See "Did owning stocks before they broke away pay?" below.

## Data used up

Each pattern was chosen on LEARN, frozen, then read once on CHECK. **Both windows are now spent for these ideas; any retest needs sessions after 2026-11-27.**

| Patterns on | LEARN | CHECK |
|---|---|---|
| stocks | 2018-06 to 2022-12 | 2023-01 to 2026-11-27 |
| index and sector funds | each fund's start to 2018-12 | 2019-01 to 2026-11-27 |
| model 1's own odds (search "misses") | 2024-01 to 2025-06 | 2025-07 to 2026-11-27 |

- Panel: 1,928 stocks, 134 of them on the AI list (drawn up in 2026). Almost no delisted companies, which flatters every rule that buys fallen stocks.
- The items sealed by `research/fy/docs/PREREG_LETF.md` stay sealed. Three patterns that came too close to them are marked DROPPED and their numbers are withheld.

## The frozen patterns

Basis points per trade, t value in brackets. CHECK figures are the referee's own re-derivation, from separate code. Hold is in sessions.
UNCLEAR means positive but not distinguishable from luck after allowing for 59 tries.
Rows marked * forecast the size of the next day's swing, not a profit (100 = 1% larger or smaller than a standard forecast).

| id | search | hold | rule | LEARN | CHECK | verdict |
|---|---|---|---|---|---|---|
| A1 | misfit | 5 | An AI stock beats what QQQ and its 10 closest peers pointed to by 1.5+ usual misfits, at least 70% of it overnight, on at least twice normal volume. | +120 (3.8) | +2 (0.1) | BROKE |
| A2 | misfit | 20 | A tech stock whose moves are normally at least 60% explained by QQQ and its peers falls 1.5+ usual misfits behind them in one day. Tech = on the AI list, or at least 4 of its ... | +108 (2.8) | -28 (-0.5) | BROKE |
| A3 | misfit | 20 | First stumble of a leader: a tech stock that had clearly beaten its group over the previous 19 sessions (summed misfits divided by the square root of 19 at 1.5 or more) falls ... | +133 (2.8) | +106 (1.6) | UNCLEAR |
| A4 | misfit | 5 | A tech stock falls with its falling group but 1.5+ usual misfits further, on at least twice normal volume. | +70 (1.9) | -18 (-0.5) | BROKE |
| A5 | misfit | 5 | The stock that refuses to fall: an AI stock whose group points to a fall of 1.5+ of its own daily standard deviations falls less than half that much. | +95 (2.2) | -33 (-0.7) | BROKE |
| B1 | misfit | 5 | A stock trading $200M+ a day falls 1.5+ usual misfits behind a group that rises, on at least twice normal volume. | +71 (2.8) | +3 (0.1) | BROKE |
| B2 | misfit | 5 | A stock trading $200M+ a day beats its group by 3+ usual misfits, on at least twice normal volume, on a day QQQ rises. | +87 (3.0) | +4 (0.2) | BROKE |
| B3 | misfit | 5 | A stock trading $200M+ a day beats its group by 1.5+ usual misfits for at least the third time in ten sessions, on at least twice normal volume. | +84 (2.5) | -10 (-0.3) | BROKE |
| B4 | misfit | 20 | A stock trading $200M+ a day moves the same way as its group but 3+ usual misfits further, on at least twice normal volume. | +170 (2.6) | -35 (-0.9) | BROKE |
| B5 | misfit | 5 | Any tradable stock that moved just as its group did (misfit under 1) on at least twice normal volume, while the group moved at least half a daily standard deviation. | +19 (1.6) | -2 (-0.2) | BROKE |
| R01 | relations | 20 | Two close partners that each trade $200M+ a day (one is among the other's 5 highest 126-session correlations, 0.50-0.97 with QQQ taken out). Over 5 sessions one falls 2+ of ... | +89 (2.6) | -50 (-1.4) | BROKE |
| R02 | relations | 20 | The same quiet fall, but the faller is one of the 134 AI names ($20M+ a day) and the partner can be any stock. Buy the faller alone. | +332 (3.4) | +230 (2.3) | UNCLEAR |
| R03 | relations | 20 | Two AI names that are close partners. One runs 2+ standard deviations ahead over 5 sessions, at least 70% of the gap is its own rise, and it had report-like news in those ... | +161 (2.0) | +77 (0.8) | BROKE |
| R04 | relations | 20 | An AI name is up 10%+ over 21 sessions with QQQ taken out, moves closely with its 10 nearest peers (21-session correlation 0.60+) and had no report-like news in those 21 ... | +230 (2.3) | -222 (-1.4) | BROKE |
| R05 | relations | 5 | At least 70% of a stock's 10 closest peers are up 3%+ over 5 sessions; the stock ($200M+ a day) is up less than 1% and had no report-like news. Buy the laggard. | +23 (1.1) | +12 (0.6) | BROKE |
| R06 | relations | 5 | A stock's 21-session correlation with its 10 closest peers drops 2+ of its own standard deviations, and at least 0.40, below its past-year average, after report-like news and ... | +36 (1.3) | +0 (0.0) | BROKE |
| R07 | relations | 20 | A stock is down 10%+ over 21 sessions with QQQ taken out while moving closely with its 10 nearest peers (21-session correlation 0.60+). Bet that the shared fall bounces. | +85 (1.2) | -29 (-0.6) | BROKE |
| R08 | relations | 20 | An AI name moves 5%+ against QQQ on a report-like day. AI names of the same theme with no news of their own in 3 sessions that moved 1%+ the same way that day: follow the ... | +93 (2.3) | -38 (-0.7) | BROKE |
| R09 | relations | 20 | Two sector or industry ETFs that are close partners (one is among the other's 3 highest correlations, 0.50+ with QQQ taken out) gap 2+ standard deviations apart over 5 ... | +42 (2.5) | -23 (-1.1) | BROKE |
| R10 | relations | 5 | The ten strongest weekly leader-to-follower links among sector and industry ETFs in 1999-2018 (for example TLT to IYR). When the leader has moved 1+ standard deviation ... | +17 (2.1) | -6 (-0.5) | BROKE |
| R11 | relations | 20 | An AI theme basket ends 5 sessions 2+ standard deviations away from what its closest theme implies (slope and closest theme taken from the 126 sessions before). Bet that the ... | +41 (0.6) | -63 (-1.1) | BROKE |
| R12 | relations | 5 | A stock ($200M+ a day) has outrun its 10 closest peers by 2+ standard deviations over 20 sessions, on volume of 1.5x normal or more in the last 5 sessions and without ... | +77 (1.8) | -36 (-1.2) | BROKE |
| M01 | misses | 20 | Calm by the model: buy the stocks in the lowest tenth of model 1's next-day drop odds that evening. | +292 (2.9) | -119 (-1.0) | BROKE |
| M02 | misses | 20 | Calm by the model but weak by price: the same lowest tenth of odds, only stocks that are down over the past 60 sessions. | +459 (2.7) | -322 (-2.0) | BROKE |
| M03 | misses | 20 | Beaten-down and rated risky: bet against stocks 25% or more below their 126-day high that are also in the top third of that day's odds. | +119 (1.6) | -6 (-0.1) | BROKE |
| M04 | misses | 20 | Surprise drop: the low was 3+ sigma under the prior close, no earnings report, and the odds the evening before were in the bottom third of all odds of the past 250 sessions. ... | +140 (0.9) | +70 (0.5) | BROKE |
| M05 | misses | 20 | Expected drop: the same 3+ sigma low with no report, but the odds the evening before were in the top tenth of all odds of the past 250 sessions. Buy it. | +134 (0.6) | +542 (2.5) | UNCLEAR |
| M06 | misses | 5 | Report drop: a 3+ sigma low on the session that reacts to earnings. Bet on further falls. | +88 (2.0) | -18 (-0.3) | BROKE |
| M07 | misses | 20 | False alarm: odds in the top tenth of the past 250 sessions, yet the low stayed within 1 sigma of the prior close. Bet against it. | -1 (-0.0) | -283 (-2.6) | BROKE |
| M08 | misses | 1 | Unexplained jump: the stock closed up 3+ sigma with no earnings report. Fade it for one session. | +44 (1.7) | -20 (-0.9) | BROKE |
| M09 | misses | 20 | Quiet build-up: the odds at least doubled in 5 sessions without a 3-sigma drop. Buy it. | +245 (2.2) | +0 (0.0) | BROKE |
| M10 | misses | 20 | Held up on a bad day: at least 10 names and 3 times the stated number had a 3-sigma low, and this stock's low stayed within 1 sigma. Buy it. | +182 (2.0) | -17 (-0.2) | BROKE |
| M11 | misses | 20 | Far more drops than stated: at least 10 names and 3 times the stated number had a 3-sigma low. Buy an equal-weight basket of the AI names. | +63 (0.8) | +120 (1.1) | UNCLEAR |
| M12 | misses | 5 | Far fewer drops than stated: the summed odds were in the top fifth of the past 250 sessions and at most a quarter of that number came (half-days left out). Buy the AI basket. | +60 (1.9) | -39 (-1.0) | BROKE |
| R1 | breadthdays | 1 | SPY opens down by at least 2 times its average opening gap of the past 42 sessions and still closes above the previous close: a big gap down that fully recovers. Claim: SMH ... | withheld | withheld | DROPPED |
| R2 | breadthdays | 1 | The average Nasdaq-100 stock (QQEW) has fallen behind its usual link to QQQ by 2 or more standard deviations over 20 sessions. Claim: IWM lags QQQ, after beta, in the next ... | +34 (3.2) | +2 (0.2) | BROKE |
| R3 | breadthdays | 5 | DIA has fallen behind its usual link to SPY by 2 or more standard deviations over 5 sessions. Claim: the AI basket does worse than usual over the next 5 sessions. | +174 (3.2) | -138 (-1.2) | BROKE |
| R4 | breadthdays | 20 | The nine sector funds end the day unusually far apart: the log of their spread is 2 or more standard deviations above what the size of SPY's move explains. As run, the line ... | withheld | withheld | DROPPED |
| R5 | breadthdays | 20 | SPY rises by at least 0.25 of its usual daily move while at most 4 of the 9 sector funds rise. Claim: IWM beats QQQ, after beta, over the next 20 sessions. | +187 (3.4) | +85 (1.0) | UNCLEAR |
| R6 | breadthdays | 5 | SPY and long Treasuries (TLT) both rise by at least 0.5 of their usual daily move. Claim: SMH does worse than usual over the next 5 sessions. | +77 (2.6) | +38 (1.0) | BROKE |
| R7 | breadthdays | 5 | SMH rises by at least 0.75 of its usual daily move on volume at least 25% below its 63-session median. Claim: IWM does worse than usual over the next 5 sessions. | +66 (2.6) | -31 (-0.7) | BROKE |
| R8 | breadthdays | 1 | SPY rises by at least 0.5 of its usual daily move and gold (GLD) by at least 1. Claim: SPY does worse than usual in the next session. | +19 (2.6) | -1 (-0.1) | BROKE |
| R9 | breadthdays | 5 | SPY falls by at least 0.5 of its usual daily move, yet high-beta stocks hold up better than low-beta ones (rank correlation of today's return with beta above zero across the ... | +67 (2.5) | +16 (1.1) | UNCLEAR |
| V1* | breadthdays | 1 | VOLATILITY, NOT A RETURN: 100 = a next-day swing 1% larger than a standard forecast. The average stock has fallen behind its usual link to SPY by 1.75 or more standard ... | +2053 (4.1) | -11 (-0.0) | BROKE |
| V2* | breadthdays | 1 | VOLATILITY, NOT A RETURN: 100 = a next-day swing 1% larger than a standard forecast. Same day type as R4: the nine sector funds end the day unusually far apart. Claim: SPY's ... | withheld | withheld | DROPPED |
| V3* | breadthdays | 1 | VOLATILITY, NOT A RETURN: 100 = a next-day swing 1% smaller than a standard forecast. SPY moves by at least 0.75 of its usual daily move while the gap between the day's best ... | +1436 (5.5) | +598 (1.4) | UNCLEAR |
| S01 | search | 5 | Boosted-tree model on 45 price and volume features, trained on 2018-11 to 2022-12 to rank the next 5 sessions net of beta x QQQ. Each day buy its top tenth and sell its ... | -32 (-1.6) | -5 (-0.5) | BROKE |
| S02 | search | 5 | The same model, buying only its top tenth each day. Hold 5 sessions. | -10 (-0.6) | -5 (-0.5) | BROKE |
| S03 | search | 5 | Buy a stock that fell 2.8%+ today, lost 4.8%+ over its last five overnight moves combined, and whose largest overnight gap of the past 21 sessions is at least 10 sessions old ... | +151 (3.6) | +41 (1.1) | UNCLEAR |
| S04 | search | 5 | Buy a stock that opened today 2%+ below the last close while its 10 closest peers lost 1.8%+ on the day against QQQ, with 21-day volatility at least 0.9 times its 126-day ... | +110 (3.6) | -8 (-0.3) | BROKE |
| S05 | search | 5 | Buy a stock above $200M a day that is up 62%+ over the past 126 sessions and still moving (5-day volatility at least 0.75 times its 63-day level) while QQQ is up over the ... | +157 (3.7) | +24 (0.7) | BROKE |
| S06 | search | 5 | Sell or avoid a stock above $200M a day that jumps today by 1.6+ of its own daily sigmas against QQQ on at least normal volume, within 21 sessions of a one-day fall of 11%+. ... | +204 (3.8) | -65 (-1.2) | BROKE |
| S07 | search | 5 | Sell or avoid a stock above $200M a day that is up 1%+ over 21 sessions, has been very quiet (5-day volatility at most 0.38 times its 63-day level) and today trades a range ... | +70 (4.0) | -15 (-0.8) | BROKE |
| S08 | search | 1 | Sell or avoid, for the next daytime session only, a stock above $1B a day that closed up today although its daytime moves over the past 21 sessions add up to -11% or worse. | +41 (4.0) | -20 (-2.0) | BROKE |
| S09 | search | 1 | Sell or avoid, for the next daytime session only, a stock above $200M a day whose overnight moves over 21 sessions add up to 8.7%+ and that rallied 3.2%+ from open to close ... | +62 (4.2) | -19 (-1.2) | BROKE |
| S10 | search | 1 | Buy, for the next daytime session only, a stock above $200M a day that fell 9%+ in 5 sessions, did not gap up today, and is still ahead of its 10 closest peers over 21 ... | +48 (3.4) | -3 (-0.2) | BROKE |
| S11 | search | 5 | Buy a stock above $200M a day that is down 34%+ over 126 sessions, whose 10 closest peers lost 6.4%+ in 5 sessions against QQQ, and that itself lagged QQQ by 0.75+ of its own ... | +300 (3.8) | +19 (0.3) | BROKE |
| S12 | search | 5 | Buy a stock above $200M a day that fell 2+ of its own 5-day sigmas against QQQ with no news-like gap (3%+ overnight on twice normal volume) in those 5 sessions. Hold 5 ... | +36 (1.5) | -4 (-0.3) | BROKE |

The 59th, R1 of the misfit search, is a volatility gauge and held (t 10.7 against an ordinary gauge): trim a stock's one-day jumps before
measuring how much it normally moves. Otherwise positions are about 20% too small for a month after each jump.

M05 was first reported as held. The referee lowered it to UNCLEAR: it fails both multiple-testing corrections (p 0.37 and 0.19), and the same
stocks bought on random dates made +160 bp, against its +542.

## Did owning stocks before they broke away pay?

A break is a day when a stock moves two or more of its usual misfits away from what QQQ and its group implied.

- On the AI list in 2023-26, breaks were 4.8% of stock-days and supplied +5.3 bp a day, more than the whole gain over beta x QQQ (+4.4).
  **This is hindsight:** the list was drawn up in 2026.
- On lists that could have been drawn at the time (rebuilt monthly from past data), breaks supplied +0.3 to +0.8 bp a day (t at most 1.2) in 2023-26 and nothing in 2020-22.
- Buying at the close after a break did no better than buying a similar stock the same day (t at most 1.0 in 2023-26 on six lists).

## What the choice of holding does (random picks, 20 sessions, 1-in-20 loss)

| Choice | 2023-26 | Before 2023 |
|---|---|---|
| One stock instead of five, lists drawn at the time | loss 42% to 66% larger, same average | 27% to 38% larger, same average |
| QQQ instead of five random technology stocks | same average (t 0.1), loss 42% to 51% smaller | same average (t 0.8), loss 19% to 26% smaller |
| SMH instead of the same five | average 1.1% to 1.9% higher per 20 sessions, loss about the same (15% smaller to 6% larger) | average higher but unproven, loss about the same |
| Less in the stocks that swing most | loss 8% to 12% smaller, no proven cost | 4% to 9% smaller |
| Stepping aside around earnings | loss 3% smaller, average lower | loss 4% smaller, average lower |

SMH was the best of nine technology funds checked, so its lead is partly hindsight about which fund to pick.

**2x single-stock funds.** 109 funds cost a median 13.0% a year against twice the stock's daily move (13.6% if early 1.5x periods are left in).
$5,000 in the fund plus $5,000 in cash ended behind $10,000 of the stock in 76% of 20-session holds since 2024, by $51 on average, with nearly the same bad month.
Kept in balance for a year it cost a median $486 and was worse for 59 of 60 stocks. Over five sessions the gap is about $12.

**Exits.** 0 of 23 sell rules beat both controls, selling after the same number of days and selling on random days (`research/fy/docs/LEARNED.md`).

## A loss line that held up out of sample

For a stock with at least 126 sessions of history:

- slow = 1.4826 x median absolute daily log move over the past 126 sessions, today excluded (model 1's sigma)
- fast = square root of the exponentially weighted mean (0.94 a day) of [ln(max(high, prior close) / min(low, prior close))]^2 / (4 ln 2)
- s = average of the two; **1-in-20 loss = 1 - exp(-m x s)**

| m | 1 session | 5 sessions | 20 sessions |
|---|---|---|---|
| fitted on 2018-06 to 2022-12, no earnings report in the hold | 1.82 | 4.00 | 7.74 |
| the same, report in the hold | 5.83 | 7.36 | 10.40 |
| refitted to 2026-11-27, for use from now on, no report | 1.77 | 3.89 | 7.14 |
| the same, report in the hold | 6.06 | 7.27 | 9.92 |

Share of holds that lost more than the line in 2023-26 (target 5%): one AI stock 4.5% / 4.5% / 3.6%; five AI stocks (average line x 0.77 / 0.77 / 0.73) 4.1% / 3.5% / 2.9%;
SMH 4.2% / 3.6% / 3.1%; SOXL 5.2% / 5.7% / 5.0%; 2x single-stock funds at twice the stock's line 4.6% / 4.2% / 3.0%.

It is a typical bad outcome, not a limit:

- Misses come together. 21% of the 20-session lines started in October 2026 were passed.
- When the line is passed, it is typically by 20% to 25%, and one time in ten by 60% to 90% or more.
- It is about the end of the hold. The price dips below the line on the way about twice as often.
- The choice among sensible volatility formulas matters only 1% to 3%. This version was named best after seeing 2023-26, so that ranking is partly hindsight.

## Where model 1 is wrong

- **After a fall of 3+ usual moves on an earnings report** it said 13.7% for another sharp drop the next session and 3.8% happened (157 cases, 2025-07 to 2026-11).
  Over 2024-01 to 2025-06 it was about right (8.0% said, 8.8% happened). The stated odds jumped at the October 2024 refit.
- **After a rise of 3+ usual moves with no report** it said 4.2% and 6.8% happened (630 cases, 2025-07 to 2026-11); without the two biggest days, 4.1% and 5.5%.
- **No earnings calendar in its longer volatility forecast.** AI stocks swing about 30% more over the next 20 sessions when a report is due than just after one.
- **The VIX no longer describes AI stocks.** At a VIX of 15 to 20 their median daily range was 2.4% to 3.1% in 2019-2025 and 4.4% in 2026; SPY's stayed at 0.8%.

None of this changes the frozen model. A fix would be a new layer, written down in advance and scored on sessions after 2026-11-27.

## Slips, disclosed

- Two scripts of the model-odds search briefly printed unhedged averages for AI stocks after market-wide bad days. The column was removed and nothing uses it.
- The market-day search computed CHECK results for a corrected version of one pattern before acting on its failed date screen. Nothing uses them.
- The shared panel's $5 price screen uses split-adjusted prices. The referee used prices as traded for the patterns; for the loss figures the difference is under 1%.
