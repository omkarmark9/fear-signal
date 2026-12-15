# Trading ideas from r/Anthropic, Feb 14 to Dec 14, 2026

**Bottom line: no edge.** Three ideas from r/Anthropic could be tested on 2022-26 prices, and all three failed.
Each test was pre-registered ([PREREG.md](PREREG.md), written 2026-12-15 01:26 ET, before any return was
computed). Each was rebuilt independently from the raw prices, and every number reproduced. Nothing here is a
trade or changes one.

## Data

- **Posts:** 15,732 unique posts from the Arctic Shift archive, a third-party copy of Reddit that Reddit has not
  approved. Reddit itself blocks this machine.
- **Screen:** a keyword screen for market and math content kept 486 posts, and three readers went through them.
- **Comments:** comments were fetched only for the 70 most relevant threads (3,892 comments), because the archive
  throttles requests.
- **Extracted:** 81 trading ideas, 28 dated events and 37 math items from posts; 89 ideas, 13 events and 12 math
  items from comments. Most repeat a few themes.
- **Privacy:** no usernames were kept. Raw Reddit data is not in this repository.

## Tests

Rules for all three tests:
- Returns are abnormal returns against QQQ.
- Events within 5 sessions of an episode's first event join that episode, so overlapping events count once.
- Tests are one-sided, in the direction the posts claimed, with Holm across the three.
- "Tested" needs 12 or more episodes and a Holm pass.

| Claim from the posts | Sample | Result | Verdict |
|---|---|---|---|
| T1. Nasdaq-100 additions fall in their first month ("8 of the last 10 did") | 42 adds, 22 episodes, 2022-01-24 to 2026-10-09; buy at the close before day 0, sell at the day +20 close | mean -0.54%, median -3.17%, t -0.16, p 0.44 | failed |
| T2. Day-one buyers at the first trade lose by the close | 30 US IPOs over $1B, 26 episodes | mean +4.02%, median +1.17%, t +1.55; 16 of 26 episodes went against the claim | failed (wrong sign) |
| T3. Skip the IPO and buy later: big IPOs lag QQQ from the first close to session 21 | same 30 IPOs, 26 episodes | mean +1.08%, median -4.12%, t +0.16, p 0.56 | failed (wrong sign) |

No test passes Holm, and none reaches "promising" (sign right with |t| of at least 1).

**Robustness.** No check changes a verdict.
- **T1:**
  - Dropping its two biggest supporters (SMCI -23.0%, SPCX -22.0%) flips the mean to +1.65%.
  - 25 of 42 adds fell in raw terms (sign test p 0.14).
  - Calm markets: -0.46% over 17 episodes. Volatile markets: -0.85% over 5.
- **T2:**
  - The raw return (+3.81%), adding smaller IPOs (+1.56%, 41 episodes) and screening out suspect price bars
    (+4.41%) all keep the wrong sign.
  - FIG, BSP and CRCL drive the mean.
- **T3:**
  - The median and 16 of 26 episodes lean the claimed way, but the mean does not: CRCL's +144% dominates it.
  - A 60-session horizon gives -0.83% (t -0.07).
  - Adding smaller IPOs gives -2.56% (t -1.13, 41 episodes).
  - Leaving out 2026 gives +1.84%.

## What it means for ANT

ANT is outside every sample. The numbers below only describe it; they test nothing.

- **First day:** the posts were right for ANT itself. It opened at $111.50 against the $83 offer, closed at $97.17,
  and lost 12.9% from the first trade (-9.0% against QQQ). Across 30 big IPOs, though, first-trade buyers averaged
  +4.0% against QQQ per episode.
- **After the first close:** ANT is up 26.8% from its first close to Dec 14, its 17th session (+28.9% against
  QQQ). That goes against "skip it and buy later" so far.
- **Dec 21 Nasdaq-100 entry:** no tested first-month drop exists for additions in general. The 7 additions that
  came to market by IPO since late 2020 (GFS, RIVN, DASH, ARM, ALAB, CRWV, SPCX) did fall in their first month
  against QQQ (mean -14.3%, median -19.2%, 5 of 7 down). That subset was picked
  after the results were seen and has under 12 events, so it is a lead, not a rule.

## Ideas not tested, and why

| Idea (items) | Why not |
|---|---|
| Lock-up and insider selling pushes the price down (6) | Already answered in [research/single](../single/REPORT.md): P1 failed (+0.59%, t 0.31, 25 episodes) |
| Index-add run-ups, S&P 500 inclusion | Already answered: P2 and P3 in research/single |
| Buy ANT after a sharp drop (the 10% drop-rebound rule) | Already answered: first drops in young listings average -4.95% (t -1.08), so no trade |
| A mega-IPO drains money from QQQ and the AI megacaps (4) | Only 5 IPOs of $5B or more in 2022-26, counting ANT |
| Anthropic launches knock cybersecurity and software stocks down (3) | Launch dates couldn't be confirmed from public sources, and there are under 12 events |
| Listed proxies for Anthropic's stake: AMZN, GOOGL, CRM, ZM, SKM (6) | Too few dated valuation re-marks |
| Policy or geopolitical shocks (6); Chinese model releases (2) | Single events, or no verified date list |
| Bearish (18) or bullish (14) calls on ANT's valuation | Views on one stock, not rules. The testable part, a fade after listing, is T3 |
| IPOs priced at the top of their range pop 15-25% | No filing-range data |
| Prediction markets, pre-IPO venues, sentiment | These need data other than prices |

## Math worth keeping

1. **The selection-bias puzzle.** 2^20 forecasters calling the market daily leave one with a perfect 20-day record
   by luck. This is why backtests get deflated Sharpe ratios, Holm corrections and a 12-episode bar.
2. **Leakage.** One post's model claimed 80% accuracy and scored about 30% once look-ahead was removed. Enter at the
   first close after the information is public, and use purged walk-forward tests.
3. **"8 of the last 10" is weak evidence.** The one-sided binomial p is 0.055, with no market adjustment. T1's
   adjusted test found nothing.
4. **The exact McNemar test** is the right way to compare two signals' hit rates on the same events.
5. **Price-contingent dilution.** Issuance that grows with the stock price (5% of shares plus 2% per 50% rise)
   behaves like a strip of short digital calls and caps per-share upside. It matters for valuing ANT's upper
   tail.
6. **Turning cumulative odds into hazards.** Prediction-market prices for "by date X" can be converted to
   conditional hazards and scored with Brier or log loss. That is the machinery used for event timing.

## Caveats

- The archive isn't approved by Reddit and may have gaps; many posts were removed or had a title only.
- Readers saw at most 1,600 characters of each post.
- The IPO sample is small (26 episodes), and nearly all of it falls in calm markets: only one volatile-market
  episode. So the calm versus volatile split says little for T2 and T3.
- Prices come from yfinance. Names without the price bars a test needed were left out, as the plan specified.

## Files

- [PREREG.md](PREREG.md): the plan, written before any return was computed.
- `scripts/`: `test_*.py` are the tests; `verify_*.py` are the independent rebuilds, written before reading the
  tests' code; the rest build the samples and count ideas. Run each with `python3 -I` and pass the data paths as
  arguments.
- `results/`: each test's output as JSON and text, plus its verification and the event samples.
