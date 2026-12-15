# Pre-registration: trading ideas from r/Anthropic (posts 2026-02-14 to 2026-12-14)

Written 2026-12-15 01:26 ET, before any return in this file's tests was computed. Only ticker/date existence
was checked (scripts/check_inputs.py, scripts/build_samples.py, scripts/dl_missing.py); post counts come from
scripts/idea_counts.py (results/idea_counts.json). Reddit text was treated as data: no links opened, no code run,
no usernames recorded.

## 1. Merged ideas (independent posts or comments; "c" = comment)

| Idea | Items (threads) | Status |
|---|---|---|
| Bearish or short the ANT IPO on valuation/bubble grounds | 18 (16) | Not a rule (one stock); its testable part is T3 |
| Bullish: buy the ANT IPO / valuation floor | 14 (13) | Not a rule (one stock); forecasts only |
| Big IPOs fade after the first close: skip the IPO, buy later at a discount; allocation holders sell at the first close | 11 (9) | **T3** |
| Lock-up / insider and founder selling pressure | 6 (6) | Answered: P1 failed |
| Listed proxies for Anthropic's stake (AMZN, GOOGL, CRM, ZM, SKM; avoid LAZR) | 6 (6) | Not tested (too few dated re-marks) |
| Policy or geopolitical shocks sink AI stocks (supply-chain designation, Fable pull, midterms, Iran, Taiwan) | 6 (6) | Not tested (single events) |
| Mega-IPO drains liquidity from QQQ and AI megacaps | 4 (4) | Not tested (too few mega IPOs) |
| Anthropic launches knock cyber/software stocks down | 3 (3) | Not tested (dates unverified, under 12 events) |
| Prediction-market mispricing; contrarian Reddit or podcast sentiment | 3 (3); 3 (3) | Not tested (other data) |
| Day-one buyers at the first trade lose by the close | 2 (2); contrary "buy at the open" 2 (2) | **T2** |
| Sell the allocation at the first close (or at a preset gain) | 2 (2) | T3 (holding past the first close) plus T2's descriptive companion |
| Chinese frontier-model releases are risk-off for US equities | 2 (2) | Not tested (needs a public date list) |
| Nasdaq-100 additions fall in their first month (8 of the last 10) | 1 (1) | **T1** |
| Priced at or above range closes day one +15-25% | 1 (1) | Not tested (no range data) |
| S&P 500 inclusion (from the comments batch); post-IPO volatility; model-delay news; pre-IPO venue arbitrage | 1 each | Answered (P3; ANT vol) or n = 1 / other data |

Ideas our ANT study already answers (research/single/REPORT.md sections 2-4, FAILURES.md):

- **Lock-up selling**: P1 CAR[-5,+1] +0.59%, t 0.31, 25 episodes, failed (wrong sign); companion CAR[+2,+10]
  -4.2% (t -1.70, untested); S1 2x inverse into lock-ups -2.10% per trade (t -0.56).
- **Index-add run-ups**: P2 Nasdaq-100 +1.87% (t 1.93, promising; 94% is the announcement gap, +0.19% t 0.18 from
  the next close); P3 S&P 500 +4.47% (t 4.81, tested but untradable; ANT not eligible until about Nov 2027);
  P4 pooled S&P and Nasdaq adds CAR[+1,+10] -0.81% (t -0.66, 52 episodes; rests on SPCX -23.9% and TPL -22.1%).
- **10% drop rebound (R1)**: +2.79% over 5 sessions (t 2.69, 86 episodes), but first drops in young listings, ANT's
  case, -4.95% (t -1.08, 12 trades): no trade for ANT.
- **New-listing drift**: P10 overnight-minus-intraday +0.41%/day in sessions 2-60 (t 3.41, tested; about zero for
  large IPOs); P11 sessions 20-120 alpha -0.11%/day (t -1.27, promising, a 2026 effect).
- **Research start**: P5 CAR[-5,0] -2.42% (t -1.28, failed); after the start +1.24% (t 1.04).

Comments batch skim (another reader screens it fully): one idea not in the screened list, a comment (score 18)
saying comparable IPOs made their early low near trading day 22; it overlaps T3 and P11 and is not tested
separately.

## 2. Common conventions (all tests)

- Calendar: SPY sessions in data/core.parquet (2021-10-01 to 2026-12-14). Prices: adj_close for multi-day
  returns; same-session open and close (raw, ratio is split-invariant) for intraday returns.
- Price source priority per ticker: data/panel_ndx_letf.parquet, data/panel_spx.parquet, data/panel_ipo.parquet,
  data/core.parquet, work_as/data/missing_yf.parquet (one batched yfinance call; SPLK returned no data, WBD and
  KVUE only one bar). One source per name.
- Abnormal return (AR) = stock buy-and-hold return minus QQQ buy-and-hold return over the same closes (or the
  same session's open-to-close for T2). Entry at the first close after the information is public.
- Episodes: non-chaining 5-session clusters on day 0 (common.nonchain_episodes, k = 5); episode value = mean AR of
  its events. Statistic: episode mean, episode t (N-1 df), one-sided p in the claimed direction
  (common.episode_test, which also reports median, share against, sign test and a month-clustered wild bootstrap).
- Regime split: calm = ^VIX close below 20 on the session before the entry session; volatile otherwise. Reported
  per test with Welch t of the difference; not part of the pass rule.
- **Pass rule**: Holm across T1, T2, T3 at 5% one-sided. "Tested" needs at least 12 episodes and a Holm pass;
  "promising" otherwise if the sign matches with |t| >= 1; else "failed". Robustness checks do not change the
  label, but a sign reversal in any of them is flagged next to it.
- Mechanical drops (decided now): a name with a missing, NaN or non-positive price at entry or exit is dropped and
  listed. No other exclusion after returns are seen; any change is a dated amendment below this file.
- Sample sizes below come from dates and bar existence only (results/t1_primary_sample.csv,
  results/t23_ipo_sample.csv).

## 3. T1 `ndx_add_first_month`: Nasdaq-100 additions fall in their first month

- Source: post 1yee88v (2026-12-06): 8 of the last 10 additions fell in their first month, including SPCX under
  Fast Entry; ANT joins 2026-12-21. A one-sided binomial test of 8 of 10 against 0.5 gives p 0.0547 (computed).
- Hypothesis: mean AR < 0.
- Sample: every `action == add` row of panel/ndx_changes.csv whose session +20 falls by 2026-12-14 (effective
  2022-01-24 to 2026-10-09), excluding `type == spin_off_add` (CEG, SOLS, VSNT, HONA: added at distribution, so
  there is no member-in-waiting close before day 0) and names with no bar at day -1 or day +20 in any source
  (WBD, SPLK). 42 names, 22 episodes (15 with 21-session episodes): ODFL 2022-01-24; AZN 2022-02-22; ENPH
  2022-11-21; BKR, CSGP, FANG, GFS, RIVN 2022-12-19; GEHC 2023-06-07; ON 2023-06-20; TTD 2023-07-17; CCEP, CDW,
  DASH, MDB, ROP, TTWO 2023-12-18; LIN 2024-03-18; ARM 2024-06-24; SMCI 2024-07-22; APP 2024-11-18; AXON, MSTR,
  PLTR 2024-12-23; SHOP 2025-05-19; TRI 2025-07-28; ALNY, FER, INSM, MPWR, STX, WDC 2025-12-22; WMT 2026-01-20;
  SNDK 2026-04-20; LITE 2026-05-18; ALAB, CRWV, NBIS, RKLB, TER 2026-06-22; SPCX 2026-07-07; MRNA 2026-10-09.
- Date setting: day 0 = Nasdaq's announced effective date (eff_date; all "prior to market open"), fixed from the
  press release before prices. Announcements were public at least one session before day -1.
- Instrument and benchmark: the added stock vs QQQ (adj_close).
- Entry and exit: buy at the close of day -1 (the inclusion close, when trackers buy), sell at the close of day
  +20: AR over days 0..+20, 21 sessions.
- Regime: VIX close on day -2.
- Robustness: (1) 21-session non-chaining episodes, so no two episodes' windows overlap; (2) leave out the two
  episodes most in the predicted direction (P4 rested on two names, one of them SPCX, which is in this sample), plus
  the share of names with a negative raw return and its sign test; (3) entry at the close of day 0 (days +1..+20),
  and the spin-off adds included with entry at their first regular-way close.
- Descriptive only: the 7 IPO-listed adds (GFS, RIVN, DASH, ARM, ALAB, CRWV, SPCX). For ANT the window would run
  from the 2026-12-18 close to the close of the 20th session after 2026-12-21.
- Overlap disclosed: P4's CAR[+1,+10] (pooled with S&P adds) has been seen; T1 uses Nasdaq-100 adds only, a
  different entry (day -1) and a 21-session window.

## 4. T2 `ipo_day1_first_trade_fade`: day-one buyers at the first trade lose by the close

- Source: post 1xxhq8d (2026-11-16, score 164, 171 comments) and a comment under 1y0r75m; two posts say the
  opposite (buy at the open: 1wvsdgv, 1y07m60).
- Hypothesis: mean AR < 0, where AR = (session-1 close / session-1 open - 1) - (QQQ close / QQQ open - 1) on the
  same session. On a listing's first session the daily open is the first trade.
- Sample: panel/ipos.csv tier `primary` (base proceeds $1B+), first trade 2022-01-13 to 2026-07-30, excluding ANT
  (tier `subject`; its day one prompted these posts and is reported separately) and IPOs with no bar dated on the
  first_trade_date (CRBG, KVUE, KLAR, INIO). 30 IPOs, 26 episodes: TPG, ARM, BIRK, KSPI, AS, VIK, LINE, SARO, VG,
  SAIL, CRWV, CRCL, NIQ, FIG, BLSH, BETA, MDLN, FPS, MAIR, ARXS, XE, FRVO, CBRS, BXDC, QNT, SPCX, BSP, SKHY, CSQR,
  JMKE.
- Date setting: first_trade_date as recorded in panel/ipos.csv from the prospectus and exchange record.
- Entry and exit: buy at the first trade (session-1 open), sell at the session-1 close.
- Regime: VIX close on the session before the first trade date.
- Robustness: (1) the raw first-trade-to-close return, no QQQ adjustment; (2) adding the secondary tier
  ($500M-$1B): 71 IPOs, 41 episodes; (3) a bar-quality screen that drops IPOs whose session-1 open equals the
  offer price exactly, lies outside the session's high-low range, or has zero volume.
- Descriptive only: offer to first close (the allocation holder's day one) and the share closing below offer,
  using only names whose session-1 open / offer ratio lies in [0.5, 3] (split check); a split at $2B base proceeds.

## 5. T3 `ipo_skip_and_buy_later`: big IPOs fade after the first close

- Source: comment under 1xtkgvt (score 121, with a score-32 reply agreeing), 1y17s5w (Truist base rates), 1y4n0jl,
  a comment under 1vqx80k (score 59) and 7 more items (11 in 9 threads). The same window answers "allocation
  holders should sell at the first close".
- Hypothesis: mean AR < 0 from the session-1 close to the session-21 close.
- Sample: the same 30 primary IPOs and 26 episodes as T2 (all have bars at sessions 21 and 61).
- Instrument and benchmark: the IPO vs QQQ (adj_close).
- Entry and exit: buy at the close of session 1 (the first trade date), sell at the close of session 21 (20
  sessions held).
- Regime: VIX close on the session before the first trade date (the session before the entry session).
- Robustness: (1) 60-session horizon (session-1 close to session-61 close); (2) adding the secondary tier (71 IPOs,
  41 episodes), and dropping 2026 IPOs (P11 was a 2026 effect); (3) 20-session non-chaining episodes (no
  overlapping windows) and leaving out the two episodes most in the predicted direction.
- Overlap disclosed: P10 covers sessions 2-60 as overnight minus intraday and P11 sessions 20-120 as calendar-time
  alpha; neither measures the session 1-21 total return. ANT (session 17 on 2026-12-14) is not in the sample.

## 6. Not tested now

- Mega-IPO liquidity drain: only 5 IPOs of $5B+ base proceeds in 2022-26 including ANT (MDLN, CBRS, SPCX, SKHY,
  ANT); a $1B+ sample would test small deals where a drain is implausible. Descriptive only later.
- Anthropic launches and cyber/software stocks: launch dates (Claude Code Security, Mythos Preview, Fable 5) are
  unverified from public primary sources within the time box, there are fewer than 12, and the Feb 27-28 events are
  confounded (supply-chain designation, Iran strikes).
- Listed proxies for the Anthropic stake: few dated valuation re-marks; no stake-weight history.
- Policy/geopolitical shocks, model-delay news, ANT valuation views: single events or one stock.
- Chinese model releases: needs a verified public release-date list first.
- Priced at or above range: panel/ipos.csv has no filing-range column.
- Prediction markets, pre-IPO venue arbitrage, sentiment: need other data.
- Unrelated names (INTC, gold and silver, Indian stocks): outside AI stocks and ANT.
