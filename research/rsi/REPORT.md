# RSI oversold test on the AI universe (2022–2026)

The owner asked for a trading video's RSI claims to be tested on our stocks. The claims tested were:
- buying when RSI first drops below 30 is a coin flip;
- an oversold reading in a downtrend is a warning, not a buy;
- RSI below 30 almost never happens in an uptrend;
- a pullback to RSI 40 in an uptrend is only a little better than a random day;
- waiting for a confirmed turn (higher low, close above the last bounce high and the 50-day EMA) is the way in.

Everything below follows the rule in `prereg/RULE.md`. It was written and hashed before any RSI statistic, signal or
outcome was computed on this data: sha256 `c06f07bb…2fa2f`, hashed 2026-12-12 18:48 UTC. Its date line was corrected
from 12-11 to 12-12 before any computation; the first hash was `08ec7fb4…`.

## In brief

- **The headline claim: better than a coin flip, but only because the group bounced.**
  - An AI name was higher 10 sessions after its RSI(14) first closed below 30 in 59.2% of cases, against 52.5% on any
    day.
  - Measured against the AI group on the same day, the oversold name did no better: +0.38 points, inside noise.
  - So RSI < 30 says the group sold off, not which name to buy.
- **The downtrend warning is not supported.** Oversold names in a downtrend did about the same as other oversold names
  (−1.9 points; interval −9.5 to +6.2). The warning held in 2022–23 and reversed in 2024–26.
- **Two smaller claims hold or show no edge.**
  - RSI < 30 almost never happens in an uptrend: 0.11% of uptrend days (the video says under 0.5%).
  - Pullbacks to 40 in an uptrend were no better than a random uptrend day.
- **The confirmed-reversal trade made money but did worse than random entries.**
  - With the video's stop, half at 2R and a trailed rest, it averaged +0.47 R.
  - Random entries in the same quarter with the same stop size and exits averaged +0.62 R.
  - The difference is −0.14 R (interval −0.28 to −0.02). The profit came from the exits and a rising, survivor-only
    universe, not from the entry signal.
- **Nothing here changes a trade.** No rule from this study is worth adding to the daily runs. Any use would first need
  a forward test under the owner's promotion rule.

## Data and definitions

- **Prices:** Yahoo daily bars for the 134 universe names, plus SMH, SPY and QQQ as references. The file is
  `daily_2021_20261210.parquet` (sha256 `2abe0758…e4f9`, not committed). Prices are fully adjusted (OHLC × adj_close
  / close).
  - The 12-10 row has no close for any ticker and is dropped, so the last session is 2026-12-09.
  - Eligible days need 252 prior sessions, every indicator defined, and the price 10 sessions later. They run from
    2022-01-03 to 2026-11-24: 151,871 name-days in 59 months.
- **Indicators:** RSI is Wilder's, 14 sessions. EMA50 and EMA200 are plain exponential averages. Swing highs and lows
  are 5-bar pivots for the trend check and 3-bar pivots for the trade. Each pivot counts only once it is confirmed,
  so no indicator uses future data.
- **Trend (the video's three checks, majority of three):**
  - structure: the last two confirmed swing highs and lows are both rising or both falling;
  - the 200-day EMA: the close above it with the EMA rising over 20 sessions, or below it with the EMA falling;
  - the RSI range: the 40-session minimum at or above 40 means up; the maximum at or below 60 means down.
  - Two checks agreeing set the trend; otherwise the market is sideways.
- **Signal (O30):** RSI(14) closes below 30 after closing at or above 30 the session before, with no other signal in
  that name in the prior 10 sessions. There are 1,180 signals on 412 days in 59 months.
- **Outcomes:**
  - W10: higher 10 sessions later (the video's win rule).
  - X10: the 10-session return minus the same-day average of all eligible AI names. This is the stock-specific part.
- **Inference:** signals cluster in selloffs, so the unit is the calendar month. Months are resampled 5,000 times
  (seed 20261211); a check resamples ISO weeks instead. The four primary tests use Holm correction at 5% family-wise.
  Secondary tests are uncorrected.

## Primary results

| Test | Oversold | Comparison | Difference (95% interval) | p | Holm p |
|---|---|---|---|---|---|
| H1a: higher 10 sessions later | 59.2% (1,180) | 52.5% (all 151,871 days) | +6.7 pts (+0.8 to +12.3) | 0.027 | 0.107 |
| H1b: return vs the AI group that day | +0.38% | 0 by construction | +0.38 pts (−0.38 to +1.13) | 0.317 | 0.950 |
| H2a: higher 10 sessions later, downtrend vs not | 58.2% (586) | 60.1% (594) | −1.9 pts (−9.5 to +6.2) | 0.631 | 1 |
| H2b: return vs the group, downtrend vs not | +0.18% | +0.58% | −0.39 pts (−1.75 to +0.97) | 0.544 | 1 |

How to read these against the rule's section 8, which was fixed in advance:

- **H1a:**
  - Its interval excludes 0 upward. By section 8, that would read as a short-term win-rate edge against the video.
  - It does not pass the pre-registered Holm correction at the month unit (0.107).
  - With weekly clusters, the check that is not the primary unit, it would pass: p 0.008, Holm 0.032.
- **H1b:** inside noise. Against the AI group on the same day, buying the oversold name was a coin flip, so H1a's gain
  is the group's own bounce.
- **H2a and H2b:** inside noise. "Do not buy oversold names in a downtrend" does not hold for these stocks. Without 2022
  both signs flip.

## Secondary results (uncorrected)

- **S1. Where RSI < 30 happens:**
  - RSI(14) is below 30 on 0.11% of uptrend days (57 of 53,921), 3.2% of sideways days and 7.6% of downtrend days.
  - Of the 1,180 signals, 33 (2.8%) came in uptrends, 561 sideways and 586 in downtrends.
  - The video's "under 0.5% of uptrend candles" holds here.
- **S2. Uptrend pullback below RSI 40** (462 signals):
  - higher 10 sessions later in 52.4% of cases, against 53.3% for all uptrend days (−0.9 pts, −7.6 to +6.3, p 0.84);
  - against the group, +0.23 pts (p 0.59).
  - So it is no better than a random uptrend day.
- **S3. Variants against all days** (higher 10 sessions later; return against the group):

  | Variant | Signals | Higher after 10 | Difference (95% interval) | p | Vs group | p |
  |---|---|---|---|---|---|---|
  | Every crossing (no 10-day block) | 4,847 | 58.3% | +5.8 pts (−0.1 to +11.7) | 0.057 | +0.42 pts | 0.28 |
  | RSI(7) | 3,932 | 55.3% | +2.8 pts (−1.3 to +7.0) | 0.17 | +0.02 pts | 0.90 |
  | RSI(21) | 349 | 62.2% | +9.7 pts (+3.2 to +16.6) | 0.003 | +1.39 pts (−0.63 to +4.44) | 0.25 |
  | Level 20 | 79 | 54.4% | +1.9 pts (−9.2 to +13.2) | 0.73 | +0.26 pts | 0.88 |

  No variant beats the AI group on the same day. RSI(21)'s win rate is the strongest of eight uncorrected
  comparisons, and its return against the group is inside noise.
- **S4. Broad selloffs against isolated ones:**
  - Market-wide means at least 15% of eligible names have RSI below 30: 445 signals on only 54 days in 15 months.
    Isolated signals: 735 on 358 days.
  - Market-wide signals were higher 10 sessions later in 66.7% of cases, against 54.6% for isolated ones: +12.2 pts
    (−1.2 to +25.3, p 0.070; weekly clusters +0.7 to +23.3).
  - Against the group, the difference is −0.11 pts (p 0.88).
  - Broad selloffs were followed by group bounces more often, but the oversold name still did not beat its group.
- **S5. The confirmed-reversal trade:** see the next section.
- **S6. Stability:**
  - H1a by year: 2022 +12.1, 2023 +3.4, 2024 +14.3, 2025 +3.1, 2026 +6.4 pts. Five of the 59 months carry 70% of it.
  - H2a by year: 2022 −6.7, 2023 −5.4, 2024 +2.1, 2025 +0.5, 2026 +7.2 pts. Leaving out 2022 flips the sign of H2a
    and H2b.
- **Out-of-sample split:**
  - H1a: 2022–25 +7.0 pts (+1.6 to +12.5, p 0.014); 2026 +6.4 pts (−10.6 to +21.8, p 0.42). Same direction.
  - H2a: 2022–25 −4.4 pts (p 0.30); 2026 +7.2 pts (p 0.52). Opposite directions.
- **S7. The exit link:** the share of cases reaching +20% before a close at −15% within 60 sessions (target / stop /
  neither).

  | Trend | Oversold (n) | All days of that trend | Target difference |
  |---|---|---|---|
  | All | 49.0 / 31.1 / 19.9 (1,036) | 43.4 / 34.8 / 21.8 | +5.6 pts (−0.6 to +12.6), p 0.083 |
  | Down | 52.2 / 33.3 / 14.4 (513) | 44.1 / 38.1 / 17.7 | +8.1 pts (+0.9 to +14.4), p 0.028 |
  | Sideways | 46.4 / 29.3 / 24.2 (491) | 42.6 / 36.1 / 21.3 | +3.9 pts, p 0.17 (stop −6.8 pts, p 0.057) |
  | Up | 37.5 / 21.9 / 40.6 (32) | 43.8 / 31.0 / 25.2 | −6.3 pts, p 0.49 |

  If anything, oversold names in a downtrend reached +20% first more often, the opposite of the video's warning. These
  figures are uncorrected and absolute, so they are not net of the group, and survivorship pushes them up.
- **S8. The reference funds:**

  | Fund | Signals | Higher after 10 | Average 10-session return | All days | Difference (95% interval) |
  |---|---|---|---|---|---|
  | SPY | 8 | 7 | +3.75% | +0.46% | +3.3 pts (+0.9 to +5.3) |
  | QQQ | 8 | 6 | +3.56% | +0.55% | +3.0 pts (+0.07 to +6.7) |
  | SMH | 5 | 2 | +2.24% | +1.13% | +1.1 pts (−3.6 to +7.3) |

  The video's S&P exception points the same way on SPY and QQQ, but on 8 signals each, several of them on the same
  dates.

## The confirmed-reversal trade (S5)

The rules, one trade per oversold signal:
- **Entry:** wait for a confirmed higher low above the running bottom. Then buy at the first close above the high made
  since the bottom and above the 50-day EMA, within 60 sessions.
- **Stop:** the higher low. A gap through it fills at the open.
- **Target:** sell half at entry + 2R and trail the rest under each newly confirmed swing low.
- **Other terms:** a stop and target hit in the same session count as a stop. Costs are 10 bps per fill and the
  maximum hold is 250 sessions.

| | Reversal trade | Matched random entries |
|---|---|---|
| Trades | 794 of 1,180 signals (254 no entry in 60 sessions; 132 cut off by the data end) | 20 per trade: same quarter, same stop %, same exits |
| Mean R | +0.47 | +0.62 |
| Mean return | +7.6% | +9.7% |
| Median R / median return | −1.01 / −6.0% | |
| Win rate | 46.0% | |
| Target reached | 45.2% | |
| Exited through a gapped stop | 16.9% | |
| Entry above the bottom | 30% on average (median 27%) | |
| Stop distance | 14.3% on average (median 13.4%) | |
| Average hold | 55 sessions | |

- **Trade minus matched entries:** −0.14 R (−0.28 to −0.02, p 0.020) and −2.2 pts of return (−4.5 to −0.05,
  p 0.045), over 55 months.
- **Other reading of the rule:** if a later higher low may replace the first one, the result is −0.13 R (−0.27 to
  −0.01, p 0.033). The conclusion is the same.
- **What it means:** waiting for the confirmed turn cost money relative to entering at random with the same exits.
  - Most trades lose a full R; the average is carried by a minority of large winners.
  - One trade in six exits below its stop price because the price gapped through it.

## Verification

- **Builder.** 29 unit tests pass. They cover:
  - RSI against two naive computations;
  - EMA against pandas;
  - pivots invisible before confirmation;
  - look-ahead, by truncating the data after the day: 90 real (name, day) pairs, 552 entry decisions and 361 live trade
    paths unchanged;
  - ten hand-made trade paths, including gaps and same-session stop and target;
  - bootstrap coverage under a null, and Holm.

  Two deliberately injected look-ahead bugs were both caught.
- **Blind re-implementation from the rule alone.** It matched every number exactly once it used the same eligibility
  start.
  - The only difference was one reading of the rule: it started eligibility at 250 prior sessions instead of 252. The
    builder counts the 252-session beta among the indicators that must be defined; the verifier confirmed the builder
    fixed this reading before seeing results.
  - That reading adds 268 name-days and one signal. H1a becomes p 0.029, Holm 0.115, and no conclusion changes.
- **Independent verifier.**
  - Its own loops reproduce all 1,180 signals and every statistic.
  - Look-ahead: on 81 (name, day) pairs, every value is unchanged both with the data cut after the day and with every
    later bar randomly perturbed (0 failures).
  - S5 reproduces trade by trade, including the matched baseline.
  - It hand-checked 8 trades from raw bars and ran 40 adversarial path checks, with no differences.
  - A clean re-run is byte-identical.
- **Three minor findings, all wording, now fixed.** The S5 note wrongly called the two higher-low readings equivalent;
  it is corrected, and the variant result is reported above. The H1a reading now states both rules. The X10 benchmark
  is described as the AI group's same-day average, not the market.

  The outputs are in `verification/`. The verifier's scripts ran in a scratch copy and are not committed.

## Limits

- **Survivorship.** The 134 names were chosen in 2026, so every name survived and most did well. This inflates every
  bounce measure and the trade's absolute returns. The group-relative tests (X10, H2, the matched trade baseline)
  reduce this but do not remove it. Since the stock-specific tests already show nothing, a survivor-free sample would
  likely show no more.
- **Few independent episodes.** There are 412 signal days but only 59 months. Five months carry 70% of H1a, and
  market-wide signals come from 15 months.
- **Daily bars only.** The order within a session is unknown, so a session that hit both the stop and the target is
  treated as a stop, which is conservative for the trade.
- **Narrow sample.** It covers 2022–2026 AI stocks only, while the video tested Bitcoin, Ether, gold, EUR/USD and the
  S&P 500.
- **Other caveats.**
  - About 30 secondary comparisons are uncorrected.
  - Costs are 10 bps per fill, with no taxes or extra slippage beyond gaps.
  - Prices are adjusted as of the download.

## Files

- `prereg/RULE.md`, `prereg/RULE.sha256`: the rule, fixed before any computation.
- `rsi_test.py`: the study. Run it with
  `PYTHONPATH=src:. python -m research.rsi.rsi_test --data <daily_2021_20261210.parquet> --out research/rsi/results`.
- `tests_rsi.py`: the unit tests. Run them with `PYTHONPATH=src:. python -m research.rsi.tests_rsi --data <parquet>`.
- `results/rsi_results.json`: every number above. `results/signals_o30.csv`: the 1,180 signals with their outcomes.
  `results/trades_s5.csv`: the trades. `results/s8_reference_signals.csv`: the reference-fund signals.
  `results/tests_rsi_output.txt`: the test log.
- `verification/`: the independent checks (match table, hand checks, look-ahead, the S5 reading variant).
