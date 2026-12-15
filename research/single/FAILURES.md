# ANT single-stock study: failure log

Every idea that was tried and did not become a rule, with its numbers. Written 2026-12-15 before the open.
Numbers come from the scripts in `research/single/analysis/` on 2022-01-03 to 2026-12-11 panel data; ANT's own
figures use its bars and option chain through the Dec 14 close, and the funds' rebalancing estimate comes from
the ANT fact sheet behind `CALENDAR.md`. An independent checker re-derived the tier-1 rows (`CHECKER.md`). Its
own scripts, which are not in that folder, are the only source of P2's and P3's gap shares, the next-close
entries (P2, P3, P7), the P4 and P9 leave-outs, the P8 cleanings, P9's years, P10's Holm p without BETA, P11
before 2026, and in the R1 table the calm cut's episodes, median and t, the isolated drops, the two-episode
share and the liquidity cut. The S8 fade's leave-out and busiest-episode figures were recomputed later from
the study's trades file. Episodes are non-chaining 5-session clusters; t is the episode t (for P10 and P11,
the Newey-West t on daily calendar-time returns). "Failed" means the pre-registered sign did not appear;
"dropped" means it was not robust, not tradable, or did not apply to ANT.

## Event effects (tier 1, pre-registered windows)

| Idea | Result | Why it was dropped |
|---|---|---|
| P1: prices fall into a lock-up release, CAR[-5,+1] | +0.59%, t 0.31, 25 episodes | **Failed**: wrong sign. The post-release companion CAR[+2,+10] is -4.2% (t -1.70, 24 episodes): weak and untested. A dose-response fit (13 events) had the wrong sign and included a release that never triggered. |
| P5: prices rise into research initiation, CAR[-5,0] | -2.42%, t -1.28, 26 episodes | **Failed**: wrong sign. After the start, CAR[+1,+10] +1.9% (t 0.71). |
| P4: index adds reverse after inclusion, CAR[+1,+10] | -0.81%, t -0.66, 52 episodes | Rests on two names (SPCX -23.9%, TPL -22.1%); without them +0.08% (t 0.07). |
| P8: non-earnings 10%+ moves reverse, CAR[+1,+5] | -0.01%, t -0.03, 206 episodes | A coin flip: the sign turns positive when SBNY's post-failure series, the zero-volume bars or the top two episodes are dropped, and stays slightly negative when winsorized or without the two ANSS moves from a reused ticker (-0.01% to -0.10%, t -0.03 to -0.37). |
| P9: earnings 10%+ moves drift, CAR[+2,+20] | +0.37%, t 0.60, 166 episodes | The event-level mean is -0.16% (wrong sign); without KMX and AEHR the episode mean is -0.37% (t -0.55); 2024, 2025 and 2026 are each negative. |
| P2: Nasdaq-100 adds rise to the inclusion close | +1.87%, t 1.93, 22 episodes | 94% of it is the overnight gap after the 8 pm announcement. From the next close: +0.19% (t 0.18). ANT's announcement was Dec 3. |
| P3: S&P 500 adds rise to the inclusion close | +4.47%, t 4.81, 42 episodes (**tested**) | About 90% is the overnight gap after the evening announcement; from the next close +0.33% (t 0.58). ANT is not eligible for the S&P 500 until about Nov 2027. |
| P7: the AI basket rebounds after a fear trigger | +3.25%, t 1.67, 11 episodes | Needs entry at the trigger-day close, but VIX settles after the stock close; from the next close +1.23% (t 0.40). 11 episodes can never meet the 12-episode bar. |
| P10: new listings earn overnight, lose intraday | +0.41%/day, t 3.41, 33 names (**tested**) | Borderline (dropping one name, BETA, gives t 2.82 and Holm 0.024 > 0.0228), and the size fit extrapolates to +0.01%/day at ANT's $93.5B offering (slope t -1.21). |
| P11: new listings underperform, sessions 20-120 | -0.11%/day alpha (-28% a year), t -1.27, 33 names | A 2026 effect: before 2026 the alpha is -0.02%/day (t -0.20). |

## Strategies as trades (tier 2 and the brief's list)

| Idea | Trades / episodes | Mean (median) per trade | Lost | Worst | t | Why it was dropped |
|---|---|---|---|---|---|---|
| S1: 2x inverse fund into a lock-up, d-6 to d+1 | 35 / 25 | -2.10% (-4.63%) | 63% | -65% | -0.56 | Lost money; volatile markets t -1.91. |
| S1r: same, robustness panel (assumed dates) | 68 / 39 | -6.15% (-5.19%) | 65% | -65% | -1.43 | Worse. |
| S2: Nasdaq-100 add, tradable window | 42 / 22 | +0.79% (+0.86%) | 45% | -12% | 0.04 | Nothing after the announcement gap. |
| S2b: same, last 4 sessions | 42 / 22 | +1.33% (+1.39%) | 43% | -12% | 0.60 | Not significant. |
| S3: S&P add, tradable window | 72 / 42 | +1.13% (+1.14%) | 42% | -21% | 1.07 | Not significant; ANT not eligible. |
| S4: 2x inverse after a Nasdaq-100 inclusion | 42 / 22 | +4.01% (+1.05%) | 45% | -46% | 0.23 | Not significant: a few large wins; volatile markets t -0.15. |
| S4s: 2x inverse after an S&P inclusion | 73 / 42 | -0.64% (+0.10%) | 49% | -49% | 0.13 | Nothing there. |
| S5: buy into a research initiation | 33 / 26 | -1.11% (+1.26%) | 42% | -25% | -0.87 | Wrong sign. |
| S5p: buy after the research start, d0 to d+10 | 33 / 26 | +1.24% (-1.76%) | 52% | -24% | 1.04 | Not significant; median negative. |
| S8 fade: 2x inverse after +10% non-earnings days | 6366 / 201 | -1.58% (-1.87%) | 53% | -100% | 1.01 | Loses per trade; the episode mean (+1.24%, t 1.01) is positive only because of a few episodes with very large gains: without the 5 best of 201 it is -0.11% (t -0.10), and the 21 busiest episodes (53 or more trades) average -2.78%. |
| S9: follow +10% earnings days, d+1 to d+20 | 1278 / 150 | +1.12% (-0.68%) | 52% | -71% | 0.81 | Not significant; calm markets t -0.41. |
| S9: follow -10% earnings days with the inverse fund | 1080 / 146 | -5.79% (-7.55%) | 61% | -100% | -0.71 | Lost money. |
| Leveraged-fund rebalancing at the close | - | - | - | - | - | Rejected by arithmetic: all ANT funds trade about $13.3M per 1% move, 0.069% of ANT's daily volume. |
| Switching between ANUU and ANDD on a signal | - | - | - | - | - | No signal passed to switch on; holding ANDD gives up three units of variance (about 37% of log return over 30 sessions, or 31% of value, at ANT's 102% realized volatility since listing). |
| Covered calls on ANT vs owning ANUU | - | - | - | - | - | Jan 15-Mar 19 ATM implied vol 0.76-0.78 sits on the vol regression's seasoned forecast 0.76 and near the model's median realized vol (0.76 to Jan 29, 0.79 to Mar 19), but 8-10 points below the annualized spread of the model's log prices at the same expiries (0.84-0.87, with ANT's current state and the event overlays); the model fails out of sample, so none of these comparisons is a tradable variance premium. |

## The drop rebound (R1) where it fails

| Cut | Trades / episodes | Mean | t | Note |
|---|---|---|---|---|
| Young listings (< 250 sessions), ANT's class | 26 / 19 | -4.04% (median -3.86%, 46% up) | -1.03 | Found by the checker after the results were seen (post hoc), but it is ANT's class. |
| First drops (none in the same name in the previous 65 sessions), ANT's case | 123 / 54 | -0.47% (median -0.77%, 48% up) | 0.58 | Found by the adversarial review after the results (post hoc). The pooled rebound comes from repeat drops (176 / 64, +5.07%, t 3.07). Row 103 supersedes row 100. |
| First drops in young listings | 12 / 10 | -4.95% (median -5.00%, 42% up) | -1.08 | Wrong sign. Row 104 supersedes row 101. |
| Calm markets (VIX < 20) | 217 / 59 | +2.02% (median -0.85%, 48% up) | 1.76 | Only the mean is positive: most calm trades lose. Calm first drops: 88 trades, 44% up, -1.80%. |
| Isolated drops (the only liquid 10%+ drop, at most 5 drops in the whole panel that day) | 68 / - | +0.83% (54% up) | 0.74 | The effect sits in clustered theme selloffs; two episodes (2025-01-10 and 2026-11-24) carry 58% of the summed returns. |
| ANT-like, market-wide drops (QQQ at or below -2%) | - | +5.74% | 1.31 | QQQ-hedged t -0.11: the rebound is the market's beta. |
| ANT-like, volatile markets, QQQ-hedged | - | +1.19% | 1.09 | Most of the volatile-market rebound is beta. |
| ANT-like, 2022-24 | - | +0.86% | 0.97 | Against +4.80% (t 3.35) in 2025-26: not a stable effect. |
| All names including penny and illiquid stocks | 3916 / 195 | +3.25% | 4.65 | Inflated: without names trading under $10M a day or priced under $5 the episode mean falls from +3.91% to +2.17% (t 3.23) in the checker's re-run (3,902 trades and 194 episodes before the cut, 2,885 and 175 after); this row's own episode mean is +3.90%. |

## Tier 2 grid (360 cells)

The best cell (non-earnings down moves, days 1-5, long) has episode t 4.37 and is one of the 8 of 360 cells that
StepM rejects at 10%, but it has a deflated Sharpe ratio of 0.22 and a probability of backtest overfitting of
0.29. Picking the best cell on four years and testing it on the fifth gives -0.4% (2022), -4.0% (2023), +13.6%
(2024), +2.7% (2025) and +1.2% (2026): one good year carries it.

## Models

| Model | Result | Why it was dropped |
|---|---|---|
| Real-world price model ant-p1.0, 76 earlier IPO forecasts (32 clusters) | 45-session CRPS 0.1759 vs 0.1768 (lognormal at the IPO's own vol in sessions 2-17) and 0.1755 (lognormal at the vol regression's forecast); mean PIT 0.44; 90% bands cover 86% | Not better than simple benchmarks, and leaning optimistic (weak evidence; in volatile markets, ANT's regime, the mean PIT is 0.53); a +20%/-15% exit was stopped first 51% of the time against 42% predicted (the two benchmarks predicted 42% and 45%), and 56% against 44% in volatile markets (18 forecasts). Its gaps from the option-implied odds are therefore not an edge. |
| Long options ranked first by the model (puts by growth from Dec 31 on; calls by expected value through Jan 15) | - | Only because the model's distribution differs from the options' (a fatter right tail on Dec 18, more bearish from Dec 31, and wider than implied vol after Dec 18); the model fails out of sample, and quotes priced off its tail are flagged but not removed from the ranking. |

## Not done

- **Reddit (r/Anthropic, past 10 months):** a direct request to reddit.com returned HTTP 403, the web search tool
  reported reddit.com as not accessible, and a request to a Reddit archive API was declined by this environment's
  permission settings, so no Reddit page was read. Web searches and Hacker News links turned up 19 items:
  13 r/Anthropic posts, none about trading, and 6 news items about Reddit threads whose subreddit is unconfirmed.
  Three ideas from the news items (Zoom as an Anthropic proxy, a supply drag from mega-IPOs, both 2x funds losing
  together) were worked through as side notes; none was tested as a rule. Nothing from Reddit is used.
- **BMP test with the Kolari-Pynnonen adjustment** (a pre-registered secondary): not run; the sign test and the
  wild cluster bootstrap were.
