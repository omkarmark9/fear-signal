# ANT calendar through 2027 (players mapped through March 2027): trade or no trade

Written 2026-12-15 before the open. Research only: every row says what the study found, not an order. Facts
come from the filings and notices linked in each row; rows marked `derived` follow from the NYSE calendar or
from a lock-up formula, and rows marked `scenario` depend on a date the company has not announced. The study's
base case for every scheduled date is **no trade** (see `REPORT.md`, bottom line).

Three current forecasts in `outputs/single/forecasts.csv` bear on trades: rows 102-104 below. The log also holds
earlier versions of rows 103 and 104 and event-window, terminal-odds, exit, trigger and volatility rows; `grade.py`
grades each row once its outcome is final, and a scheduled task outside this repository runs it at 5:23 pm ET each
weekday. They are paper only:

- **Rows 103 and 104 (the first qualifying session from Dec 15 to Mar 19):** if ANT falls 10% or more on a
  non-earnings session while QQQ is above -2%, the chance it closes higher 5 sessions later. ANT has never had such
  a drop, so the rows use first drops only (none in the same name in the previous 65 sessions): 0.48 (mean -0.5%),
  and 0.42 (mean -5.0%) for young listings like ANT. They supersede rows 100 and 101 (all drops: 0.52 and 0.46),
  which are still graded. The market's number is taken at the trigger close.
- **Row 102 (Feb 17 to Feb 24 close):** the first-report run-up, model 0.58 against the market's 0.49; void if
  the reaction session is not Feb 25.

Assumption used everywhere below: ANT's first report comes after the close of **2027-02-24** with the reaction on
**2027-02-25** (no date is announced; the brief's window was Feb 23-25). This corrects the Dec 14 notes, which
said Feb 23 and Feb 24.

## Dates

| Date | Time (ET) | Event | Shares or flow | Status | Source | Study's call |
|---|---|---|---|---|---|---|
| 2026-11-18 | after close | IPO priced at $83.00; prospectus date = lock-up day 0 | 980M base + 147M option (exercised) | done | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074937/anthropicpbc-fwppricing.htm) | context only |
| 2026-11-19 | regular session | ANT first trade (Nasdaq GS); day-1 early release opens | up to 315M Class A (10% of non-founder director/officer/employee/consultant holdings) | done | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | context only |
| 2026-11-20 |  | IPO and concurrent private placement close (8-K) | 1,127M Class A sold; 313.25M Class N placed | done | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026075973/ant-20261119.htm) | context only |
| 2026-11-23 | 09:30 | Listed ANT options begin trading (all 20 US options exchanges) |  | done | [link](https://www.cboe.com/insights/posts/what-to-know-about-the-launch-of-anthropic-options) | context only |
| 2026-11-25 | 16:00 | Morningstar US indexes (VTI, VV, VUG) add ANT | VTI 0.18%, VV 0.20%, VUG 0.39% initial weights | done | [link](https://advisors.vanguard.com/insights/article/anthropics-ipo-puts-index-rules-in-the-spotlight) | context only |
| 2026-11-27 | 13:00 early close | Half day; CFO sells 830,000 shares (Form 4) | 830,000 shares @ ~$90.0-91.9 | done | [link](https://www.sec.gov/Archives/edgar/data/2130357/000215800226000003/form4-12012026_091245.xml) | context only |
| 2026-11-30 | 16:00 | NDX IPO reference date (7th trading day) = reconstitution reference date; MSCI early inclusion (Large Cap) at close; S&P Completion add (VXF 1.37%) | ANT close $106.45 | done | [link](https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf) | context only |
| 2026-12-03 | after close | Nasdaq announces ANT Nasdaq-100 entry (fast entry, with Dec reconstitution) | JPM est. ~$12.7B buying (published Dec 1) | done | [link](https://www.newsquawk.com/headlines/anthropic-ant-is-to-join-the-nasdaq-100-index-effective-december-21st) | context only |
| 2026-12-11 | after close | Nasdaq-100 reconstitution announced (adds ANT, GM, HLT, KMB, MDLN; deletes ALNY, CRWV, DXCM, MCHP, ODFL); Russell 1000/Top 200/Small Cap Completeness add ANT (after close) | Russell share total 980M | done | [link](https://mondovisione.com/news/nasdaq-announces-annual-reconstitution-of-the-nasdaq100-index-20261212/) | context only |
| 2026-12-14 | pre-open | Research quiet period ends: >=16 initiations, all Buy-equivalent | PT mean $160.25, range $140-$185 | done | [link](https://www.cnbc.com/2026/12/14/anthropic-stock-analyst-ratings-price-targets.html) | context only |
| 2026-12-15 | 06:00 | Lock-up release, day 27 | up to 303M (174M A + 129M N); 1.93 days of 2-wk ADV | confirmed | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (lock-up drift failed: P1 t 0.31; inverse-fund version S1 lost money) |
| 2026-12-18 | 16:00 | Nasdaq-100 reconstitution trades at close (effective Dec 21 open); FTSE GEIS fast-entry add at close; quarterly (monthly) options expiration | NDX buy est. $6B-$12.7B (49M-103M sh); Dec 18 ANT option OI 621,535 contracts (12-11) | confirmed (close timing inferred) | [link](https://mondovisione.com/news/nasdaq-announces-annual-reconstitution-of-the-nasdaq100-index-20261212/) | No trade (the Nasdaq-100 run-up was in the announcement gap; tradable part about zero) |
| 2026-12-21 | 09:30 | ANT effective in Nasdaq-100 and FTSE All-World/Developed/Global Large Cap |  | confirmed | [link](https://research.ftserussell.com/products/index-notices/home/getnotice/?id=2622566) | No trade (post-inclusion reversal P4 rests on two names) |
| 2026-12-24 | 13:00 early close | Half day; weekly ANT options expiration (Thursday) |  | derived | Robinhood option chain | no trade (no tested effect) |
| 2026-12-25 | closed | Market holiday |  | derived |  |  |
| 2026-12-31 | 16:00 | Weekly ANT options expiration (Thursday; Jan 1 holiday) |  | derived | Robinhood option chain | no trade (no tested effect) |
| 2027-01-01 | closed | Market holiday |  | derived |  |  |
| 2027-01-05 | 06:00 | Lock-up release, day 48 | up to 303M (174M A + 129M N) | confirmed | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (as Dec 15) |
| 2027-01-15 | 16:00 | Monthly ANT options expiration |  | derived | Robinhood option chain | no trade (no tested effect) |
| 2027-01-18 | closed | Market holiday (MLK Day) |  | derived |  |  |
| 2027-01-19 | 06:00 | Lock-up release, day 62 | up to 353M (203M A + 151M N) | confirmed | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (as Dec 15) |
| 2027-02-02 | 06:00 | Lock-up release, day 76 (cumulative date-fixed releases 1,627M incl. day-1) | up to 353M (203M A + 151M N) | confirmed | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (as Dec 15) |
| 2027-02-09 |  | MSCI February 2027 Index Review announcement |  | confirmed | [link](https://www.msci.com/eqb/pressreleases/archive/ir_dates.pdf) | no trade (no tested effect) |
| 2027-02-15 | closed | Market holiday (Presidents' Day) |  | derived |  |  |
| 2027-02-16 |  | Rule 701 90-day mark (Rule 701 resales permitted, subject to lock-ups) |  | derived | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) |  |
| 2027-02-19 | 16:00 | Monthly ANT options expiration |  | derived | Robinhood option chain | no trade (no tested effect) |
| 2027-02-24 | after close (assumed) | FY2026 earnings release: study's assumption (brief's tentative window Feb 23-25; no date announced) |  | unverified |  | Study assumes after the close Feb 24, reaction Feb 25. No trade; paper forecast row 102 (run-up Feb 17-24) |
| 2027-02-25 | 06:00 | Scenario: FY26 +2 full trading days lock-up release if FY26 results are released after the close 2027-02-23 | up to 1.7B (1.5B A + 269M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (date not set; lock-up drift failed) |
| 2027-02-26 | 06:00 | Scenario: FY26 +2 full trading days lock-up release if FY26 results are released after the close 2027-02-24 | up to 1.7B (1.5B A + 269M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (date not set; lock-up drift failed) |
| 2027-02-26 | 16:00 | Nasdaq-100 March rebalance reference date (float/TSO update basis); MSCI Feb review implemented at close (effective Mar 1) | possible ANT NDX share increase if released shares count as float | derived | [link](https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf) | no trade (no tested effect) |
| 2027-03-01 | 06:00 | Scenario: FY26 +2 full trading days lock-up release if FY26 results are released after the close 2027-02-25 | up to 1.7B (1.5B A + 269M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | No trade (date not set; lock-up drift failed) |
| 2027-03-09 | 06:00 | Scenario (FY26 results released after the close Feb 24): FY26 +13 calendar-day release | up to 480M (275M A + 204M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-03-12 | after close | Nasdaq-100 March rebalance announcement |  | derived | [link](https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf) |  |
| 2027-03-19 | 16:00 | Nasdaq-100 March rebalance trades at close; quarterly options expiration |  | derived | [link](https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf) | no trade (no tested effect) |
| 2027-03-22 | 09:30 | Nasdaq-100 March rebalance effective |  | derived | [link](https://indexes.nasdaqomx.com/docs/methodology_NDX.pdf) |  |
| 2027-03-23 | 06:00 | Scenario (FY26 results released after the close Feb 24): FY26 +27 calendar-day release | up to 480M (275M A + 204M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-03-31 |  | Latest date for the FY2026 10-K (non-accelerated filer, 90 days) |  | derived | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074934/anthropicpbc-sx8resale.htm) |  |
| 2027-04-06 | 06:00 | Scenario (FY26 results released after the close Feb 24): FY26 +41 calendar-day release | up to 480M (275M A + 204M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-04-20 | 06:00 | Scenario (FY26 results released after the close Feb 24): FY26 +55 calendar-day release | up to 480M (275M A + 204M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-05-04 | 06:00 | Scenario (FY26 results released after the close Feb 24): FY26 +69 calendar-day release | up to 480M (275M A + 204M N) | scenario | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-05-17 | after close | Day 180 (alternative to Q1-2027 release +2 full trading days, whichever is earlier): main lock-up ends; founders may transfer up to 29% | up to 3.0B (2.7B A + 336M N) + founders' 29% | derived | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |
| 2027-06-01 |  | Day 195: certain holders may hedge up to 20% of locked shares | up to ~719M shares hedgeable | derived | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) |  |
| 2027-11-18 | after close | Day 365 (alternative to Q3-2027 release +2): final lock-up expiry | up to 1.9B (1.4B A + 503M N) | derived | [link](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) | no trade (lock-up drift failed) |

## Player map for the key dates

Tags: *measured* = computed from data or taken from a filing or index notice; *assumed* = a judgment call; it shapes the story but no model number depends on it unless stated.

### 2026-12-15: Unlock 1: 303M shares become sellable at 6:00 AM

- **Newly unlocked holders (180-day group, >0.5% holders)** (discretionary; measured): wants sell some above cost; most bought far below $83 (all existing holders together paid $11.49 a share on average, per the 424B4 dilution table). Flow: up to 303M shares = 1.93 days of 2-week average volume.
- **Short sellers** (discretionary; assumed): wants cover into the new supply after shorting ahead of it; borrow is cheap (about 0.3-0.7% a year, ~15% of lendable shares on loan). Flow: unknown size.
- **Index funds (Nasdaq-100, FTSE)** (forced; measured): wants nothing until the Dec 18 close, then they must buy at any price. Flow: Nasdaq-100 trackers absorb 49M-103M shares on Dec 18 (published estimates); no estimate was found for the FTSE add.
- Evidence: Past lock-up expiries, 2022-26: no drop before the unlock ([-5,+1] +0.6%, t 0.3); After the unlock ([2,10]): -4.2%, t -1.7, 24 episodes - weak, not significant.
- **No trade: no tested edge on unlock days.**

### 2026-12-18: Index close: Nasdaq-100 and FTSE buy at the close; quarterly options expiry

- **Nasdaq-100 trackers (QQQ, QQQM and others)** (forced; measured): wants the closing price, whatever it is. Flow: $6B-$12.7B, 49M-103M shares (published estimates), 0.3-0.7 days of volume.
- **Traders who bought after the Dec 3 announcement** (discretionary; assumed): wants sell to the index funds at the close. Flow: unknown.
- **Option dealers** (forced (hedging); assumed): wants hedge 621,535 contracts of Dec 18 open interest (put/call 1.19); hedging can pin the price near big strikes. Flow: unknown.
- Evidence: Past Nasdaq-100 adds: +1.9% from announcement to the day before entry (t 1.93, promising); After the announcement is public, the tradable part was about zero.
- **No trade: the run-up was mostly before Dec 14.**

### 2026-12-21: First session in the Nasdaq-100

- **Index-add buyers who front-ran the add** (discretionary; assumed): wants exit after the forced buying is done. Flow: unknown.
- **Active funds benchmarked to the Nasdaq-100** (discretionary; assumed): wants close an underweight slowly. Flow: unknown.
- Evidence: Past index adds, after entry: -0.8% (promising only).
- **No trade.**

### 2026-12-31: Year end

- **Holders with gains** (discretionary; assumed): wants sell in January instead of December to push the tax bill out a year. Flow: shifts unlocked supply from late December into early January.
- **Buyers above today's price** (discretionary; assumed): wants harvest a tax loss before Dec 31. Flow: small: most holders are in profit.
- Evidence: No test in this study; a timing story only.
- **No trade.**

### 2027-01-05: Unlock 2: 303M shares

- **Unlocked holders, plus December sellers who waited for the new tax year** (discretionary; measured (shares) / assumed (tax timing)): wants sell above cost. Flow: up to 303M shares.
- Evidence: Same lock-up evidence as Dec 15: weak post-unlock drift only.
- **No trade.**

### 2027-01-15: Monthly options expiry

- **Option dealers** (forced (hedging); assumed): wants hedge expiring positions. Flow: unknown.
- **No trade.**

### 2027-01-19: Unlock 3: 353M shares (Jan 18 is a holiday)

- **Unlocked holders** (discretionary; measured): wants sell above cost. Flow: up to 353M shares (203M A + 151M N).
- Evidence: Same lock-up evidence: weak post-unlock drift only.
- **No trade.**

### 2027-01-29: Example view date (Jan 30 is a Saturday)

- **Big-tech reporters in late January** (information; assumed): wants their AI spending plans move AI stocks. Flow: news, not a flow.
- **Set a view here to see the routes and vehicles.**

### 2027-02-02: Unlock 4: 353M shares (1.63B released on fixed dates in total)

- **Unlocked holders** (discretionary; measured): wants sell above cost. Flow: up to 353M shares.
- Evidence: Same lock-up evidence: weak post-unlock drift only.
- **No trade.**

### 2027-02-19: Monthly options expiry

- **Option dealers** (forced (hedging); assumed): wants hedge expiring positions. Flow: unknown.
- **No trade.**

### 2027-02-24: First report (scenario: after the close Feb 24, reaction Feb 25; date not announced)

- **Company and analysts** (information; measured (ratings) / assumed (date)): wants a first report that clears 16 Buy ratings (mean target $160). Flow: news.
- **Locked-up holders** (discretionary; measured (terms) / assumed (date)): wants the largest release yet: up to 1.7B shares two full sessions after the report. Flow: up to 1.7B shares, then 5 x 480M over the next 10 weeks.
- Evidence: Past first reports by new IPOs: +1.7% in the 5 sessions before (t 1.95, 27 episodes, promising); Typical report-day move: median 5.9%, mean 8.7% either way.
- **No trade: promising only, and the date is not set.**

### 2027-03-19: Quarterly expiry; Nasdaq-100 March rebalance trades this close

- **Nasdaq-100 trackers** (forced; assumed): wants adjust ANT's weight if released shares count as float. Flow: unknown until the Mar 12 announcement.
- **No trade.**

## Why the forced flows do not make a trade

- **Index buying (Dec 18 close).** Nasdaq-100 trackers must buy about $6B-$12.7B at the close, 0.3-0.7 days of
  volume. In 22 past Nasdaq-100 adds the gain from the announcement to the inclusion close was +1.9% (t 1.93),
  but 94% of it came in the overnight gap after the announcement; from the next close it was +0.2% (t 0.18).
  ANT's announcement came on Dec 3, so that gap is gone.
- **Unlocks.** Each release adds up to 303-353M sellable shares, about 2 days of volume, but borrowing ANT is
  cheap and available, so short sellers can position in advance. In 25 past lock-up episodes the predicted
  drop did not appear (CAR[-5,+1] +0.6%, t 0.31), and the 2x inverse fund lost money over the same window.
- **Leveraged-fund rebalancing.** All ANT 2x and inverse funds together trade about $13.3M per 1% move in ANT,
  0.07% of a day's volume: too small to move the price.
- **Tax timing.** Holders with gains may wait for January to sell, which could weigh on Jan 5; there is no
  tested estimate of its size.
