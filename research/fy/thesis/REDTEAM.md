# Red team: long the AI build-out, the optics/networking leg, with leverage, through 2027

**As of:** 2026-12-17 23:40 ET (Thursday). Prices run through the 12-17 close. Overnight quotes run to 2026-12-18 01:18 ET.

This is research only. No order was placed, reviewed or changed. Options are not used.

**Numbers:** every computed number comes from `research/fy/code/thesis_redteam.py`, sections A-H. Run it with `/home/user/.venv-edge/bin/python -I research/fy/code/thesis_redteam.py`. Its inputs are local:

- T1's and T4's Yahoo files;
- `data/raw/thesis/redteam/rh_snapshot_20261217.json`, from Robinhood fundamentals and official 12-17 closes, retrieved 2026-12-18 ~06:17Z;
- `data/raw/thesis/redteam/fred/`, the FRED series, fetched 2026-12-18.

Nothing was downloaded from Yahoo.

**Labels.** Sources:

- [P] primary (filing, company release, official data);
- [S] secondary (press, or a tracker quoted in the press);
- [U] unverified (search snippet, paywalled, undated or chart-read);
- [M] a management claim.

Numbers:

- [LIVE] uses only prices after the 2026-11-27 close (returns are anchored at that close);
- [HI] uses prices inside 2019-01-02..2026-11-27 (holdout-informed);
- [PRE] uses only data before 2019;
- [FUND] uses fundamentals or published forecasts;
- [ALG] is algebra on assumed inputs, with no price data.

**Hygiene.** No leveraged-fund return and no trading-rule return is computed over any period. Section E evaluates the task's g_L formula on assumed inputs only.

---

## 0. Bottom line

1. **Leverage is the weakest link, before any view on AI.**
   - At the volatility T4 measured in the live window (optics basket 82%, networking 76%), a 2x daily-reset position loses 70% in a year if the basket merely falls 21% (25% at 76%).
   - If the basket ends 2027 flat, the 2x position still loses 52% [ALG].
   - The probability of a 70% loss within one year is 22-39%, even when the basket's median path is flat to +40% a year [ALG].
2. **The leg the tip points to is the one priced for durable growth** [LIVE x FUND].
   - Networking/optics trade at 32-57x run-rate GAAP earnings and 6-19x run-rate sales.
   - The market already prices memory and the GPU leader as peak-cycle earnings: MU 7x run-rate, NVDA 13x trailing.
   - At today's prices, earnings must roughly double for ANET, LITE, MRVL, ALAB or CIEN just to reach SMH's 22x.
3. **The trackers' own forecasts already contain a 2028 air pocket that no track maps onto optics** [FUND].
   - TrendForce (2026-12-04) cut 2027 AI-server units to about +30% (from about 36%).
   - It has 2028 capex at +14% and units at +10%.
   - LightCounting's +76% optics growth for 2027 needs +35% optics revenue per server on top of the units.
4. **Late-cycle signs are dated and concrete.**
   - BofA's December survey triggered its sell signal.
   - The leg's leaders sold new stock in Hong Kong: Innolight about US$7B in July 2026, and Eoptolink filed for up to US$5B.
   - An all-stock $115B mega-merger.
   - Good news is being sold: MU fell 7% overnight after a record quarter and higher guide, and Chinese optics fell 8-20% on strong results.
   - In 2000, optics names that were already 62% off their highs fell another 95-97% [PRE].
5. **The tracks' worst errors:**
   - T1 reads the December fund manager survey as "positioning washed out"; the source says the opposite.
   - T1 and T4 use TrendForce's stale October forecast.
   - T1's live "optics leadership" is partly LITE, which is now a merger-arbitrage proxy for MRVL.
   - T2 reports NVIDIA's CEO as still out.
   - T4 says cash is at a record low (it is not) and picks ALAB's trough quarter.
   - T4 calls valuation uncomputable without holdout prices. It is computable from live closes.

---

## 1. The bear case

### 1.1 Volatility decay makes a 70% loss an ordinary outcome for 2x [ALG, section E]

These are assumed inputs, not data:

- r = 4.40% (13-week bill on 12-17, from T4);
- financing spread s = 0.5% and expense ratio 0.95% (T4's values);
- one year, daily reset, GBM.

The identity behind the table follows from the task's g_L formula: ln(F_T/F_0) = 2·ln(S_T/S_0) − (r+s) − ER − σ².

| Realized σ | 2x if the basket ends flat | 2x if the basket ends −20% | Basket fall that makes 2x −70% | Basket median growth (log/yr) needed for the 2x median to match 1x |
|---|---|---|---|---|
| 0.50 | −26.5% | −53.0% | −36.1% | 30.9% |
| 0.60 | −34.2% | −57.9% | −32.5% | 41.9% |
| 0.76 (networking basket, live [T4]) | −47.1% | −66.1% | −24.7% | 63.6% |
| 0.82 (optics basket, live [T4]) | −51.9% | −69.2% | −21.1% | 73.1% |
| 1.00 (single-name stress) | −65.3% | −77.8% | −7.0% | 105.8% |

Probability that the 2x position is down 70% or more after one year, by the basket's median (geometric) growth g1. The 2x median is in brackets.

| σ | g1 = −20% | g1 = 0 | g1 = +20% | g1 = +40% |
|---|---|---|---|---|
| 0.60 | 37% (−56%) | 26% (−34%) | 16% (−2%) | 9% (+46%) |
| 0.76 | 46% (−65%) | 35% (−47%) | 26% (−21%) | 18% (+18%) |
| 0.82 | 48% (−68%) | 39% (−52%) | 30% (−28%) | 22% (+7%) |
| 1.00 | 55% (−77%) | 47% (−65%) | 39% (−48%) | 32% (−23%) |

**Reading:**

- At today's volatility, even a strong year for optics (+40% log, about +49%) leaves the 2x median roughly flat. One time in five it still ends 70% down.
- GBM understates fat tails and volatility clustering, so the real odds in a selloff are worse.
- The repo's own record points the same way: 2x single-stock funds grew 4.2%/yr in 2022-25 against 28.4%/yr for their stocks (`research/fy/docs/LEARNED.md`).

**How solid the volatility input is.**

- T4's live σ rests on 14 daily returns.
- SMH's 14-return volatility is 66-68%. Without the +8.3% day on 12-17 it is 58%, and the leave-one-out range is 58-68% [LIVE, section H].
- So σ itself is uncertain. Even the low end (0.6) puts the 2x break-even at about 42% log a year.

### 1.2 Growth is already in the price [LIVE prices x FUND, section B]

Market caps are Robinhood's at the 12-17 close. The latest quarter comes from T2's table (`research/fy/results/thesis_t2_company_table.csv`, SEC/Robinhood financials).

"Run-rate" means the latest quarter times 4. The last column is the factor by which run-rate earnings must grow for the stock to trade at SMH's trailing P/E (22.3) at an unchanged price.

| Name | Quarter end | Run-rate P/E | Run-rate P/S | TTM P/S | Revenue YoY | EPS multiple to reach SMH's P/E |
|---|---|---|---|---|---|---|
| ANET | 2026-09-30 | 44.5 | 19.0 | 23.4 | +58.5% | 2.0x |
| ALAB | 2026-09-30 | 56.9 | 17.8 | 26.7 | +153.7% | 2.6x |
| AVGO | 2026-11-01 | 29.5 | 13.1 | 17.4 | +96.7% | 1.3x |
| LITE | 2026-09-26 | 44.0 | 12.6 | 17.0 | +136.5% | 2.0x |
| MRVL | 2026-10-31 | 56.0 | 12.3 | 14.7 | +52.1% | 2.5x |
| CRDO | 2026-10-31 | 32.3 | 9.4 | 10.9 | +101.5% | 1.4x |
| COHR | 2026-09-30 | 36.8 | 6.0 | 7.2 | +49.9% | 1.6x |
| CIEN | 2026-10-31 | 49.4 | 5.9 | 6.5 | +33.0% | 2.2x |
| GLW | 2026-09-30 | 35.5 | 5.0 | 5.4 | +18.4% | 1.6x |
| AAOI | 2026-09-30 | 138.1 | 3.2 | 4.7 | +127.5% | 6.2x |
| MU | 2026-09-03 | **7.3** | 5.1 | 8.3 | +379.3% | **0.33x** |

Robinhood trailing P/E for reference:

- NVDA 13.2 (T2's NVDA row is stale, FQ2 FY27);
- FN 27.3, CLS 21.8, APH 32.0, TSM 21.5;
- SMH 22.3, QQQ 27.2.

**Reading:**

- The market has already decided that memory and GPU earnings are cyclical peaks. MU's earnings could fall two-thirds and it would still be at SMH's multiple.
- Networking and optics get the opposite treatment. ANET, the live-window leader, made a new 52-week high on 12-17 (219.93 intraday, close 219.67) at 23x trailing sales.
- A 2028 deceleration therefore hits this leg twice, through estimates and through the multiple. This is the "growth already priced" risk; no track computed it (T2:694 and T4:232 say so).

**Distance from 52-week highs at the 12-17 close [HI].** The highs are holdout prices.

| Name | From 52-week high |
|---|---|
| LITE | −38.8% |
| COHR | −34.7% |
| FN | −47.5% |
| AAOI | −84.1% |
| CIEN | −53.3% |
| GLW | −58.8% |
| CRDO | −65.3% |
| ALAB | −52.4% |
| MRVL | −46.4% |
| NVDA | −43.4% |
| SMH | −30.3% |

### 1.3 Late-cycle and crowding signs

**BofA Global Fund Manager Survey, December 2026** (taken Dec 4-10; 161 managers, $464B) ([investingLive, 2026-12-15](https://investinglive.com/stocks/bofa-fund-manager-survey-hedge-funds-have-capitulated-but-everyone-else-is-all-in/) [S]; [XTB, 2026-12-15](https://www.xtb.com/int/market-analysis/news-and-research/funds-invest-in-stocks-but-fear-an-ai-bubble-bofa-fms) [S]):

- Cash fell to 3.5%, which **triggers BofA's sell signal**.
- Equity overweight is net 51%, about one standard deviation above its long-run average.
- Only hedge funds capitulated, with net exposure at its lowest since February 2009.
- The most crowded trade was long USD.
- 56% expect a hyperscaler capex cut within six months; only 14% want more capex.
- The top tail risks are an AI bubble (35%) and a hyperscaler credit event (34%).
- The author's reading: positioning is "all-in rather than washed out".

**Equity supply from the leg's leaders, near the top:**

- Innolight's Hong Kong IPO (about US$7B) was cut to a HK$980 maximum and slid on its debut ([Caixin, 2026-07-31](https://www.caixinglobal.com/2026-07-31/zhongji-innolight-slides-in-hong-kong-debut-following-7-billion-ipo-102469715.html) [S]; [The Standard](https://www.thestandard.com.hk/innovation/article/338320/Zhongji-Innolight-slashes-max-IPO-price-to-980-HKEX-adds-options-and-short-selling-upon-its-debut) [S]).
- Eoptolink filed for up to $5B in Hong Kong ([TNW, 2026-07-17](https://thenextweb.com/news/eoptolink-5bn-hong-kong-listing-ai-optical) [S]).
- Marvell is paying for Lumentum in stock: $115B, announced 2026-11-02 (T1:449 [P]).

**Good news sold:**

- Chinese optical-module stocks fell on 2026-10-30 despite surging earnings: TFC −19.8%, Eoptolink −11.1%, Innolight −8.5% ([Caixin, 2026-10-30](https://www.caixinglobal.com/2026-10-30/china-optical-module-stocks-slump-despite-surging-earnings-102498895.html) [S]).
- Micron reported FQ1 FY27 revenue of $63.61B, against a guide of $61.5B, and guided FQ2 to about $68B ([CNBC, 2026-12-17](https://www.cnbc.com/2026/12/17/micron-mu-q1-earnings-report-2027.html) [S]).
- In the thin 24-hour session at about 01:15 ET on 12-18 [LIVE, section A]:
  - MU traded −7.0%;
  - LITE −4.1%, COHR −4.6%, FN −4.2%, AAOI −5.0%, CRDO −4.7%;
  - SMH −3.1%.

**LightCounting:**

- 2026 is the growth peak (+120%), then +76% in 2027.
- "The supply chain is clearly overreacting."
- Growth periods of 2-3 years are followed by a flat or negative year, expected again in 2027-2030.
- Source: [Lightwave, 2026-10-08](https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026) [S].

**The 2000 analog: being 62% below the high is not a floor** [PRE, section F; Yahoo adjusted closes, survivors only]:

| Name | 2000-01 peak | First close −62% | Further fall to trough | Trough | Best rally on the way down | Volatility, −62% to trough |
|---|---|---|---|---|---|---|
| Corning (GLW) | 2000-09-01 | 2001-02-09 | **−97%** | 2002-10-08 | +53% | 94% |
| Ciena (CIEN) | 2000-10-20 | 2001-03-12 | **−95%** | 2002-10-07 | +129% | 106% |
| JDSU (VIAV) | 2000-03-06 | 2000-11-30 | **−97%** | 2002-10-07 | +129% | 110% |
| Ericsson | 2000-03-03 | 2001-02-09 | −96% | 2002-09-30 | +87% | 97% |
| Cisco | 2000-03-27 | 2001-02-08 | −71% | 2002-10-08 | +94% | 72% |
| Nasdaq-100 | 2000-03-27 | 2001-03-12 | −52% | 2002-10-07 | +53% | 48% |

- T1 reads today's optics leg as "a rebound inside a broken leg" (median −61.8% off its high [HI]).
- In 2000, rebounds of +53% to +129% occurred after the −62% mark and before a further 95-97% fall that lasted 19-22 months.
- The names missing from Yahoo (Nortel, Lucent, Sycamore) did worse, so this sample is biased toward the milder outcomes.

### 1.4 2027 digestion and the 2028 air pocket [FUND, section C]

**TrendForce, 2026-12-04** ([release](https://www.trendforce.com/presscenter/news/20261204-13338.html) [S]):

- 9-CSP capex is about $1.46T in 2027, about +55% (T3:103 computes +54.8%, −4.4% against October).
- 2028 capex is nearly $1.67T, **+14.4%**.
- AI-server shipments are about +30% in 2027, cut from about 36%, which cuts the 2027 unit level by 4.4%. They are **about +10% in 2028**.
- Reasons given:
  - the BIS rule;
  - post-midterm construction delays from 2H27;
  - GPU ramp delays;
  - tighter GPU financing;
  - kitting shortages.

**Capex dollars are not units.**

- TrendForce's October release attributes part of the capex rise to "higher component quotations amid supply shortages" and to advance payments that bring cash spending forward ([2026-10-14](https://www.trendforce.com/presscenter/news/20261014-13269.html) [S]).
- Capex dollars per AI server rise about **+19% in 2027** and about +4% in 2028.
- Optics demand scales with servers and ports, not with memory-inflated dollars.

**What LightCounting's 2027 forecast requires.**

- +76% in 2027 against +30% units implies **+35% optics revenue per AI server**.
- At that content growth, optics grows +62.5% if units are +20%, and +48.9% if units are +10%.
- So each 10-point cut in unit growth removes about 13.5 points of optics growth.

**The 2028 turn.**

- Capex growth decelerates by about 40 points, from +54.8% to +14.4%.
- LightCounting's scenarios, presented at OCP 2026 and chart-read in a third-party write-up ([simpletechtrend](https://www.simpletechtrend.com/en/post/ocp-2026-lightcounting-cpo-npo-forecast-scenarios-en), October 2026 [U]):
  - "Soft Landing" has 2028 at about +19%, then roughly flat;
  - "Bumpy Ride" peaks in 2027, with a 2029 trough about 35% lower.
- Stocks discount about 12 months ahead. In 2000 the Nasdaq peaked about 9 months before the investment peak (T4).
- So 2027 is when the market prices 2028.

### 1.5 Co-packaged optics: a ceiling on terminal value more than a 2027 volume problem

- LightCounting's OCP 2026 forecast, via simpletechtrend [U]:
  - CPO about 2.5M ports and NPO about 2M in 2027; about 9M and 7.5M in 2028; about 190M combined by 2031.
  - Transceivers' share of capex falls from about 5% to 3.5-4% by 2029-30.
- NVIDIA says CPO for scale-out is in volume production (SDxCentral, 2026-11-19, via T1 [S]).
- CPO uses about 4x fewer lasers per port (T2).
- Value moves toward TSMC/SPIL packaging and switch silicon, away from module assemblers: FN, AAOI and the Chinese makers (T2).
- The names trade at 6-19x run-rate sales (section 1.2), so most of their value lies after 2028, which is exactly where CPO bites.

### 1.6 Chinese share and pricing

- Chinese makers supply about 56-67% of transceivers ([ChipDispatch](https://chipdispatch.com/articles/56-67-of-optical-transceivers-are-chinese-made-fcc-may-restrict-them) [U]; T2: about 56% of capacity).
- With scale they earn about 46% gross margin, against AAOI's 28% (T2).
- **1.6T price-war rumours.** Reports of quotes near US$600 were called "seriously untrue" by Innolight. Innolight [M] also said almost all customers have placed 2027 orders and some have given 2028 demand ([wallstreetcn, 07-29, year not shown; context indicates 2026](https://wallstreetcn.com/articles/3778180) [S]).
- **800G pricing.** 800G is "a crowded field under intense price pressure" ([Credence Research](https://www.credenceresearch.com/news/aoi-hyperscaler-long-term-agreement-2-2-billion-800g-transceivers-laser-diodes), undated [U]).
- AAOI signed a 4-year, $2.2B minimum-commitment hyperscaler agreement for 800G and lasers, December 2026 to December 2030 ([IEEE ComSoc techblog, 2026-11-24](https://techblog.comsoc.org/2026/11/24/aois-multi-year-tier-1-hyperscaler-deal-with-forecasted-demand-exceeding-committed-volumes/) [S]). That trades volume for price at the top of the cycle.
- Policy cuts both ways:
  - An FCC ban on Chinese transceivers would give US makers share but remove about 60% of hyperscaler datacom supply (T2:290).
  - Without a ban, Chinese capacity funded by the Hong Kong IPOs competes on price in 2027-28.

### 1.7 Financing stress

**OpenAI:**

- Some banks are resisting an expansion of its unused revolver, which was about $5.2B by July ([Reuters via WTAQ, 2026-12-16](https://wtaq.com/2026/12/16/openai-faces-resistance-from-banks-in-bid-for-additional-credit-sources-say/) [S]).
- The same report, citing The Information, puts 2026 cash burn at about $45B, against an earlier $25B projection, and gives about $40B for 2027.

**CoreWeave** ([investingLive, 2026-10-15](https://investinglive.com/stocks/coreweave-bonds-trade-like-distressed-debt-as-ai-spending-outpaces-balance-sheets/) [S]):

- Its 2032 notes yielded about 14.8% and its 2031 notes about 14.9%, against about 7.24% for Oracle's 2032s.
- Alphabet, Amazon, Meta and Oracle issued more than $228B of bonds in 2026 through 10-13 (LSEG).

**NVIDIA's 10-Q** ([DCK](https://www.datacenterknowledge.com/data-center-chips/nvidia-ai-surge-comes-with-118-billion-in-guarantees) [S]; T3:326-330):

- $118.0B of maximum guarantee exposure, of which $105.0B is for SB Energy's OpenAI-linked Ohio campus.
- Non-marketable equity of $65.5B, up from $22.3B.
- Neocloud financing and construction challenges have become "more pronounced" ([TNW, 2026-12-05](https://thenextweb.com/news/nvidia-material-weaknesses-10-q-delay-puri-board-investigation) [S]).

**Credit** [LIVE, FRED, section G]:

- HY OAS was 3.89% on 12-16, +21bp in the live window (3.68% on 11-27) and 72bp below T3's 4.61% line.
- BBB OAS was 1.29%, +7bp.

**Self-funding has ended** (T3 [P]):

- Big-4 capex equals 100% of operating cash flow.
- Alphabet and Meta bought back no stock.
- Oracle's H1 FY27 free cash flow of −$29.8B was funded with new stock.

### 1.8 The AI revenue gap

- T3's Sequoia-style arithmetic needs about $1.7T of AI revenue against about $131B at the two labs, 7.6% coverage.
- OpenAI is flat near $50B ([WSJ via Yahoo, 2026-12-05](https://finance.yahoo.com/markets/stocks/articles/openai-stalled-near-50-billion-123812026.html) [S]).
- Anthropic's ~$81B run-rate is a secondary reading of its S-1/A (Silicon Data, 2026-12-09, via T3). It has not been checked against the filing.

### 1.9 Power

- PJM's 2028/29 auction cleared at the $325/MW-day cap and 6,831 MW short ([PJM, 2026-07-14](https://insidelines.pjm.com/pjm-capacity-auction-procures-138318-mw-of-generation-resources-as-work-continues-to-address-growing-electricity-demand/) [P], via T3).
- AAOI's US plant is late on "time to obtain necessary electrical power" (AAOI, 2026-11-05, via T2 [P]).
- Nscale's 8 GW Anthropic campus is on hold pending financing (TechCrunch, 2026-12-10, via T3 [S]).
- TrendForce's December cut cites construction delays from 2H27.
- Power slows deployments, and so the optics pull, even when budgets are intact.

### 1.10 Policy and governance

**The MRVL-LITE merger needs SAMR approval:**

- China accounts for about 42% of Marvell's shipments and about 27% of Lumentum's ([ChinaTalk, 2026-10-07](https://www.chinatalk.media/p/china-the-fcc-and-the-logic-of-transceivers) [S]).
- Bernstein calls SAMR the critical bottleneck ([KuCoin summary](https://www.kucoin.com/news/flash/bernstein-report-marvell-s-s-4-filing-accelerates-lumentum-merger-but-three-major-risks-remain), undated [U]).

**Inputs:** China tightened scrutiny of indium exports, the input to InP, the binding laser substrate ([Business Standard, 2026-06-19](https://www.business-standard.com/world-news/china-tightens-indium-metal-s-export-scrutiny-as-ai-demand-increases-126061901430_1.html) [S]).

**FCC:** the Covered List extension to Chinese transceivers is still only a statement or draft (T1, T2 [U]).

**NVIDIA, the cycle's lead customer and kingmaker:**

- The board accepted Jen-Hsun Huang's resignation on 2026-11-11 and named an interim CEO ([8-K, acc. 0001045810-26-000082, filed 2026-11-12](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000082/) [P]).
- He was reinstated on 2026-11-22 ([8-K, acc. 0001045810-26-000090, filed 2026-11-23](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/) [P]).
- The FQ3 10-Q ([acc. 0001045810-26-000101](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000101/nvda-20261025.htm) [P], read via [TNW, 2026-12-05](https://thenextweb.com/news/nvidia-material-weaknesses-10-q-delay-puri-board-investigation) and [Cestrian, 2026-12-09](https://www.cestriancapitalresearch.com/nvidia-nvda-late-10-q-no-restatement-controls-not-effective/) [S]) reports:
  - two material weaknesses, "tone at the top" and unreported relationships;
  - disclosure controls not effective at 2026-10-25;
  - PwC's internal-control opinion as of 2026-01-25 no longer to be relied on;
  - no restatement.
- The SEC, DOJ, Commerce and several states are investigating.
- A late-filing notice came on 12-04, and NVDA fell 7.8% that day [S].
- NVDA is 43% below its 52-week high [HI].

### 1.11 Rates

- The Fed hiked to 4.00-4.25% on 2026-12-09. The SEP median of 4.6% for end-2027 implies about two more hikes (T3:439-443 [P]).
- The 30-year yielded 5.38% on 12-17 (Treasury, via T3).
- The 10-year real yield (FRED DFII10) was 2.81% on 12-16. It touched 2.95% in the live window, as it did on 2026-10-05 [HI]. The last time before that it was at 2.95% or higher was **2008-11-24** [PRE] (section G).
- Valuations of 32-57x run-rate earnings are long-duration assets and are rate-sensitive.

---

## 2. Attacks on the tracks

| ID | File:line | Claim | Problem | Fix | Severity |
|---|---|---|---|---|---|
| T1-1 | T1_legs.md:313, 439 | "long semis" named the most crowded trade by 24%; "Positioning washed out" listed as a sign of *acceleration* | **Misread of the cited source.** investingLive (2026-12-15): <br>• the most crowded trade was long USD; <br>• cash 3.5% triggers BofA's sell signal; <br>• equity overweight net 51%; <br>• only hedge funds capitulated; <br>• the author concludes "all-in rather than washed out". | Move this item to the exhaustion column. | **High** (inverts a sign) |
| T1-2 | T1_legs.md:44, 150-153, 168, 438 | 9-cloud capex "more than $1.5T in 2027 (+60%)" (TrendForce 10-14), and the capex-share ratios built on it | **Stale.** TrendForce cut 2027 on 12-04 (about $1.46T; units 36% to 30%) and published 2028 at +14% capex and +10% units. T3:103,117 already has the cut. | Recompute the shares. Add the 2028 deceleration. | **High** |
| T1-3 | T1_legs.md:34 | Live optics leadership: LITE +0.221 vs SMH [LIVE] | **LITE is a merger-arbitrage instrument.** By identity, +0.221 = MRVL vs SMH +0.142 plus spread compression +0.079 (64% / 36%). At 12-17: +0.245 = +0.167 + 0.078 [LIVE, section A]. LITE's move is fully accounted for by MRVL and the narrowing deal spread. <br>COHR (+0.188) and FN (+0.183) do lead, but MU (+0.222) and CSCO (+0.193) match them. The live window is a broad rebound outside NVDA (−0.150). | Drop LITE from the leadership evidence, or show it net of MRVL. | Medium |
| T1-4 | T1_legs.md:449 | "MRVL fell about 40% after the announcement" | Uses holdout prices without the [HI] label. "About 40%" is the 10-30 close to the 11-20 low (−37.7%) [HI], but 10-30 is before the 11-02 announcement. From the 11-02 close it is −28.7%. MRVL had already fallen −22.0% from 10-28 to 10-30 (section A). | Label [HI] and state the anchor. | Low |
| T1-5 | T1_legs.md:406 | "LITE's broad 13F buying in Q3" supports the leg | The positions are dated 2026-09-30, before the 11-02 deal and 11 weeks stale. | Drop it, or date it. | Low |
| T2-1 | T2_optics.md:492 | "Colette Kress is interim CEO, and a search is under way" | **Stale.** Huang was reinstated on 11-22 (8-K filed 2026-11-23 [P]). T3:331 cites "see T2" for the reinstatement, so the tracks contradict each other. | Update, and add the 10-Q's material weaknesses. | Medium |
| T2-2 | T2_optics.md:488-490, 555 | NVIDIA networking "≥+156%" vs Data Center +110%, tagged [C] | The numerator (">$21B") is [U] by T1's own note (T1:154-158). A computed number inherits the weakest input. The claim anchors "interconnect grows faster than compute". | Tag it [U]. | Medium |
| T2-3 | T2_optics.md:60, 592 | "AAOI 2.06x inventory since Dec-2025" as double-ordering evidence | T2's own JSON shows inventory cover went from **1.36 to 1.40 quarters**: inventory grew with revenue. CRDO (+58% vs +24%) is the valid example. | Remove AAOI from that list. | Medium |
| T2-4 | T2_optics.md:31, 221, 540; 68 | "Lumentum ships >30% below demand"; 71-79M 1.6T units in 2027 | Stale bases: a July 2026 remark and a May 2026 sell-side revision, used as current. The unit forecasts embed customer double-ordering, which T2 itself notes at line 95. | Date them in the text, or replace them. | Low-medium |
| T2-5 | T2_optics.md:402, 560 | "No oversupply risk through calendar '28" | A management claim [M] used as evidence of tightness. Suppliers are the last to see double-ordering. | Tag it [M], and keep it out of the evidence. | Low |
| T2-6 | T2_optics.md:694, 649 | "Hold the scarce layers" | Recommended without asking what the price already discounts. Section 1.2 shows the scarce layers trade at 2.0-2.6x the earnings SMH's multiple implies. | Add a priced-in check. | Medium (omission) |
| T3-1 | T3_demand_financing_policy.md:331 | "reinstated ~11-23 (see T2)" | T2 says the opposite. The 8-K gives 11-22 (filed 11-23). | Cite the 8-K. | Low |
| T3-2 | T3_demand_financing_policy.md:335 | OpenAI revolver "[U] not re-found by search" | Found: Reuters via WTAQ (2026-12-16). The report also gives cash burn of about $45B in 2026 (vs a $25B projection) and about $40B in 2027, citing The Information. | Upgrade to [S]. | Low |
| T3-3 | T3_demand_financing_policy.md:40, 343-347, 537 | HY OAS 3.91% "and rising" sets the leverage gate | FRED shows 3.89% on 12-16, down 2bp. A gate that flips daily needs smoothing, for example a 5-day average. | Specify the smoothing. | Low |
| T3-4 | T3_demand_financing_policy.md:294 | "Beignet notes around 91 cents" | Undated, with no source. | Date and source it, or drop it. | Low |
| T3-5 | T3_demand_financing_policy.md:146-150 | Anthropic run-rate ~$81B, 9x in ten months | A secondary source (Silicon Data) for a primary filing. The 9x depends on the end-2025 base. | Read the S-1/A or 424B4. | Low-medium |
| T4-1 | T4_history_gametheory.md:230 | "cash 3.5%, a record low" | **Wrong.** <br>• The record was 3.3% in December 2025 ("lowest level on record": [Yahoo, 2025-12-16](https://finance.yahoo.com/news/fund-managers-most-bullish-theyve-025641024.html) [S]). <br>• The December 2026 reading triggered BofA's sell signal. <br>• T4's source is Crypto Briefing. | Correct it. Cite investingLive or XTB. | Medium |
| T4-2 | T4_history_gametheory.md:223 | Inventory days "ALAB 75→113" (and the other names) | **Cherry-picked start.** 75 is 2026-03-31 (two quarters back), the six-quarter low. Every other name's start matches five quarters back: COHR 133, CSCO 54, CRDO 146, NVDA 106, LITE 134, CIEN 110, ANET 245. On that convention ALAB is **115→113 (flat)**; year on year it is 86→113. <br>T4 also mixes a five-quarter inventory-days comparison with year-on-year growth rates: COHR's year-on-year inventory days are 149→211, not 133→211 (section D). | Use year-on-year throughout. | Medium |
| T4-3 | T4_history_gametheory.md:57 | SMH live volatility 68% vs 63% in the 2000-02 bust: "bust-like" | 14 returns. Without the 12-17 +8.3% day it is 58%; without 12-16/17 it is 56%; the leave-one-out range is 58-68% [LIVE, section H]. The comparison rests on one day. | Report a range, or a longer window labelled [HI]. | Medium |
| T4-4 | T4_history_gametheory.md:59, 477-484 | "volatility rose 2.2-5.3x"; "doubling is a mild stress case" | The table shows 1.8x-8.4x, measured against the calmest baselines (1995-97, 2017). Calm-baseline multipliers do not apply to a volatility that is already stressed. | Restate. | Low |
| T4-5 | T4_history_gametheory.md:232 | Valuation "not computed ... would need holdout-window prices" | **Wrong.** Live closes (after 11-27) times reported fundamentals suffice (section 1.2). Valuation was on the task's list. | Compute it. | Medium (omission) |
| T4-6 | T4_history_gametheory.md:60, 132-134, 144, 167 | Synthetic daily-reset 2x/3x paths: Nasdaq-100 and SOX 2000-02, Micron 3x 2018 | **Conflicts with shared rule (1):** "never compute the return of any leveraged fund ... over any period". T4 says its task allowed it. The data is pre-2019, so the holdout is not contaminated. | The orchestrator should confirm the permission or strike the numbers. | Process |
| T4-7 | T4_history_gametheory.md:220, 268 | Capex second derivative "green: no turn yet", citing TrendForce +60% | Stale input. The 12-04 cut, and 2028 at +14% capex and +10% units, are the turn in the forecasts, though not yet in reported capex. | Make it amber. | Medium |

---

## 3. What the tracks missed

1. **Live valuation** (section 1.2). No track asked what the price already discounts. Networking and optics trade at 2.0-2.6x the earnings that SMH's multiple implies. Memory and GPUs are already priced as peaks.
2. **Units versus dollars** (section 1.4). Optics scales with servers and ports. TrendForce's 2027 units (+30%) are half its capex growth (+55%), and its 2028 units are +10%. LightCounting's +76% needs +35% content per server.
3. **The 2028 air pocket mapped onto optics.** T3 notes 2028 capex at +14% but does not connect it to the optics leg. LightCounting's own scenarios have 2027 as the peak or near it.
4. **Equity supply from the leg's leaders.** Innolight cut its maximum Hong Kong IPO price to HK$980 and fell on its debut (2026-07-30/31). Eoptolink filed for up to $5B. In 2000, issuance by the winners marked the top (T4 has the JDSU-SDL deal but not the IPO wave).
5. **Merger mechanics.**
   - LITE now trades as MRVL plus a deal spread (13.7% on 12-17), so it is no longer a clean optics signal.
   - SAMR risk is real, given China's share of both companies.
   - A break would re-rate LITE as a standalone stock.
   - A 2x LITE fund would have to change its underlying or close when the deal closes (expected 1H CY2028, T1). [inferred]
6. **Product risk of 2x single-stock funds.** T4's data (Yahoo, undated) shows tiny assets: ANEL $12M, CRDU $40M, LITX $87M. That brings closure risk (forced liquidation at a bad time), wide spreads, and swap capacity limits in a selloff. [inferred]
7. **NVIDIA governance and legal risk as a sector risk.** T3 covers the guarantees and the controls. No track treats the CEO resignation and reinstatement, the material weaknesses, the late filing and the investigations as a risk to the lead customer, which qualifies much of the optics supply chain.
8. **Reaction function.** Strong results now meet selling: Micron after 12-17, China optics after 10-30. That is the late-cycle tell; no track tracks it.
9. **History of drawdowns.** In 2000, −62% was a waypoint, not a floor (section 1.3). Rallies of +53% to +129% on the way down are what "leadership" looks like over short windows.
10. **Real yields.** The 10-year TIPS yield at 2.81-2.95% is near its highest since 2008. T3 tracks nominal yields only.

---

## 4. Pre-mortem: December 2027, and a 2x optics/networking position is down 70%

**Set-up.** A 2x daily-reset position bought on 2026-12-18 and held: a basket of 2x single-stock funds or the equivalent.

- At the live volatility, the bar is low. A basket fall of about 21% (σ 0.82) or 25% (σ 0.76) is enough [ALG].
- The unconditional odds at σ 0.82 are 30-39% if the basket's median path is 0 to +20% a year [ALG].

The probabilities below are judgments conditional on the loss, informed by those numbers. They are not estimates from data.

| # | Path | Probability (given the −70%) | Mechanism | Earliest observable warning and date |
|---|---|---|---|---|
| 1 | **No bust: a de-rating at high volatility** | **40%** | Reported growth continues through 2027 (supply-limited). In mid-2027 the market prices 2028: capex +14%, units +10%, LightCounting's peak. Multiples move from 32-57x toward the 7-13x already paid for memory and GPUs. Realized volatility stays at 70-90%. The basket ends −15% to −30%, and the 2x position loses 60-80% through decay. | **Already visible.** Live volatility is 76-82% (T4, to 12-16). The "good news sold" reaction came on 12-17/18 (MU −7.0% overnight) and on 10-30 (China optics). The first optics test is LITE FQ2 (about 2027-02-02) and COHR FQ2 (about 02-03), tentative per T2: a beat with the stock down confirms the path. |
| 2 | **Order-cycle bust (double-ordering unwinds)** | **35%** | Some or all of: <br>• 2027 hyperscaler guides at or below about +40%; <br>• a second TrendForce unit cut; <br>• rising inventory cover and 2027 price cuts at module makers; <br>• sequential declines at the Chinese makers (Eoptolink −13% q/q in 3Q26 [U] was the first). <br>Optics falls 50-70%, as in 2001 or 2022, and the 2x position falls 85-95%. | Korea's December 1-20 exports (about 12-21, per T3); TSMC Q4 and 2027 capex (2027-01-14, tentative per T3); Amphenol book-to-bill (2027-01-27, verified per T2); Microsoft and Meta (01-27), Alphabet (02-03) and Amazon (02-04) 2027 capex guides (tentative per T3). Next TrendForce update: date not found. |
| 3 | **Financing or rates shock** | **15%** | HY OAS above 4.61%; a neocloud or AI-project financing fails (CoreWeave paper already at about 15%); OpenAI's funding tightens; the Fed delivers the SEP's two hikes; long yields rise further. AI hardware de-rates 40% or more with volatility above 100%. | Private-credit Q4 tender results (about 2026-12-21..23, per T3); CPI (2027-01-13); FOMC (2027-01-26/27, [U] per T3); HY OAS daily on FRED (3.89% on 12-16, 72bp below 4.61%). |
| — | Residual: idiosyncratic or policy | 10% | Any of: <br>• SAMR blocks or delays MRVL-LITE; <br>• NVIDIA legal or governance escalates; <br>• an FCC order, or Chinese retaliation on indium/InP; <br>• a small 2x fund closes and liquidates. | SAMR: no date found. NVIDIA FQ4 (about 2027-02-24, tentative per T2). FCC: no date found. |

**What would change the red team's view:**

- **Realized basket volatility below about 50% for a quarter.** The 2x break-even then falls to about 31% log a year (section E).
- **2027 hyperscaler guides at +55% or more**, with TrendForce raising 2027 units back above 35%.
- **The reaction function flips:** optics beats are met with buying.
- **HY OAS back below about 3.5%.**
- **Stable or falling inventory cover** at COHR, CRDO and ALAB while revenue grows.

Even then, 2x single-stock funds at σ ≥ 0.6 need about 42% log a year to beat 1x. On this evidence the AI exposure belongs at 1x or in diversified baskets, with any leverage taken at the index level (QQQ's live σ is 32%, per T4).

---

## 5. Gaps

- **Not read in the primary filing:**
  - NVIDIA's 10-Q Item 4: SEC Archives returned 403 here, so the material-weakness wording comes from TNW and Cestrian.
  - Anthropic's S-1/A.
- **Undated or unverified:** the Bernstein SAMR note (KuCoin summary); the Credence Research article; the wallstreetcn year; LightCounting's OCP 2026 scenario values (chart-read by a third party).
- **Not found:** TrendForce's next update date; any SAMR timetable; a CPO volume figure from NVIDIA or Broadcom themselves.
- **Overnight quotes** (12-18, about 01:15 ET) are thin 24-hour-session trades: context only.
- **The 2000 analog** uses Yahoo survivors only and is a single episode.
- **Section E** assumes GBM with constant σ, so it understates crash risk.
