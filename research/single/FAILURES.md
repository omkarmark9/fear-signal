# ANT single-stock study: failure log

Every idea that was tried and did not become a rule, with its numbers. Written 2026-12-15 before the open; all
numbers come from the scripts in `research/single/analysis/` on 2022-01-03 to 2026-12-11 data, and the tier-1
rows were re-derived by an independent checker (`CHECKER.md`). Episodes are non-chaining 5-session clusters;
t is the episode t. "Failed" means the pre-registered sign did not appear; "dropped" means it was not robust,
not tradable, or did not apply to ANT.

## Event effects (tier 1, pre-registered windows)

| Idea | Result | Why it was dropped |
|---|---|---|
| P1: prices fall into a lock-up release, CAR[-5,+1] | +0.59%, t 0.31, 25 episodes | **Failed**: wrong sign. The post-release companion CAR[+2,+10] is -4.2% (t -1.70, 24 episodes): weak and untested. A dose-response fit (13 events) had the wrong sign and included a release that never triggered. |
| P5: prices rise into research initiation, CAR[-5,0] | -2.42%, t -1.28, 26 episodes | **Failed**: wrong sign. After the start, CAR[+1,+10] +1.9% (t 0.71). |
| P4: index adds reverse after inclusion, CAR[+1,+10] | -0.81%, t -0.66, 52 episodes | Rests on two names (SPCX -23.9%, TPL -22.1%); without them +0.08% (t 0.07). |
| P8: non-earnings 10%+ moves reverse, CAR[+1,+5] | -0.01%, t -0.03, 206 episodes | A coin flip that changes sign under every cleaning (dropping SBNY's post-failure series, zero-volume bars, or the top two episodes). |
| P9: earnings 10%+ moves drift, CAR[+2,+20] | +0.37%, t 0.60, 166 episodes | The event-level mean is -0.18% (wrong sign); without KMX and AEHR it is -0.37%; 2024, 2025 and 2026 are each negative. |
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
| S8 fade: 2x inverse after +10% non-earnings days | 6366 / 201 | -1.58% (-1.87%) | 53% | -100% | 1.01 | Loses per trade; the episode t is positive only because a few large episodes dominate. |
| S9: follow +10% earnings days, d+1 to d+20 | 1278 / 150 | +1.12% (-0.68%) | 52% | -71% | 0.81 | Not significant; calm markets t -0.41. |
| S9: follow -10% earnings days with the inverse fund | 1080 / 146 | -5.79% (-7.55%) | 61% | -100% | -0.71 | Lost money. |
| Leveraged-fund rebalancing at the close | - | - | - | - | - | Rejected by arithmetic: all ANT funds trade about $13.3M per 1% move, 0.069% of ANT's daily volume. |
| Switching between ANUU and ANDD on a signal | - | - | - | - | - | No signal passed to switch on; holding ANDD costs three units of variance (about 37% over 30 sessions at ANT's current volatility). |
| Covered calls on ANT vs owning ANUU | - | - | - | - | - | Jan-Mar ATM implied vol 0.76-0.78 equals the model's seasoned forecast 0.76: no variance premium to sell or buy. |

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
| All names including penny and illiquid stocks | 3916 / 195 | +3.25% | 4.65 | Inflated: without names trading under $10M a day or priced under $5 the episode mean falls from +3.91% to +2.17% (t 3.23). |

## Tier 2 grid (360 cells)

The best cell (non-earnings down moves, days 1-5, long) has episode t 4.37 but a deflated Sharpe ratio of 0.22
and a probability of backtest overfitting of 0.29. Picking the best cell on four years and testing it on the
fifth gives -0.4% (2022), -4.0% (2023), +13.6% (2024), +2.7% (2025) and +1.2% (2026): one good year carries it.

## Models

| Model | Result | Why it was dropped |
|---|---|---|
| Real-world price model ant-p1.0, 76 earlier IPO forecasts (32 clusters) | 45-session CRPS 0.1759 vs 0.1768 (constant vol) and 0.1755 (empirical); mean PIT 0.44; 90% bands cover 86% | Not better than simple benchmarks and too optimistic; a +20%/-15% exit was stopped first 51% of the time against 42% predicted. Its gaps from the option-implied odds are therefore not an edge. |
| Long puts ranked first by expected value | - | Only because the model is more bearish than the options; the model fails out of sample, and quotes priced off its tail are excluded. |

## Not done

- **Reddit (r/Anthropic, past 10 months):** reddit.com refused automated requests (HTTP 403) and the archive
  request was not permitted in this environment, so no posts were read. Nothing from Reddit is used.
- **BMP test with the Kolari-Pynnonen adjustment** (a pre-registered secondary): not run; the sign test and the
  wild cluster bootstrap were.
