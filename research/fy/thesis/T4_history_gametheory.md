# T4: cycle history, game theory and the leverage math

**Track T4 of the AI-thesis workflow.**
- Written 2026-12-18, about 01:00 ET (Friday). The "as of" date is 2026-12-17 23:40 ET.
- Code: `research/fy/code/thesis_math.py`.
- Results: `research/fy/results/thesis_math_*.csv`.
- Research only. No order, review or approval tool was used. No leveraged-fund or trading-rule return was computed on real fund prices, for any period.

**Labels used below**

Sources:
- **[P]** primary: a filing, an issuer or agency page, or the company itself.
- **[S]** secondary: press or a tracker summary.
- **[U]** seen only in a search snippet or summary, or the page was blocked. Treat as unverified.
- **[T1] / [T2] / [T3]** taken from a sibling track's document, which cites its own source.

Numbers:
- **[C]** computed by `thesis_math.py`; the CSV is named.

Price windows:
- **[PRE]** uses prices before 2019 only.
- **[HI]** holdout-informed: uses prices inside 2019-01-02..2026-11-27.
- **[LIVE]** uses only prices after the 2026-11-27 close.

Fundamentals (filings, Census, FRED) are not prices and carry no window label.

---

## 0. Bottom line

1. **The 2000 analog says the stocks peak first and the fundamentals confirm late.**
   - In 2000, the Nasdaq Composite peaked on 2000-03-10.
   - Census new orders for communications equipment peaked 4.7 months later (2000-08, 3-month average). Book-to-bill fell below 1.00 ten months later (2001-01) [C, `thesis_math_m3.csv`].
   - Real communications-equipment investment peaked in 2000Q4 [P, Richmond Fed 2003].
   - Optics and fiber peaked last: Corning on 2000-09-01 and Ciena on 2000-10-20. That was 6-7 months after Cisco and the Nasdaq, and 1-3 months after the order peak.
   - Optics then fell the most: Corning −99.0%, Ciena −98.4%, JDSU (today's VIAV) −98.9% [C, PRE].
   - An "optics leg after networking" is therefore the late leg of the 2000 pattern, not an early one. This is an inference.
2. **Today's turn signals are mixed. The order book is cooling at the margin while capex is still accelerating.**
   - Big-4 hyperscaler cash capex grew +108% year on year in 2026Q3, up from +87% in Q2. The second derivative is still positive [C, SEC XBRL].
   - US communications-equipment book-to-bill peaked at 1.086 in 2026-06 and has fallen for four straight months to 1.048 in 2026-10. Order growth slowed from +39.7% to +33.9% year on year [C, Census M3].
   - Inventory is growing much faster than revenue at Coherent (+105% vs +50%), Cisco (+88% vs +24%), Credo (+164% vs +101%) and Astera Labs (+289% vs +154%). This is a bullwhip warning [C, XBRL].
   - Micron's gross margin is 86.8%, against a 61% peak in 2018.
   - The Fed has hiked twice since September 2026 (+0.51 pp). In 1999-2000 it raised rates by 1.9 pp into the peak [C, FRED].
3. **Game theory.**
   - No hyperscaler cuts first. Each one's best response is to keep spending, because the stated cost of underinvesting is greater than the cost of overinvesting.
   - The equilibrium tends to break from outside the game: credit, rates, or a demand shock. The marginal capex dollar is now partly debt-financed, which gives credit markets the role of coordinator.
   - Upstream, prepayments and purchase commitments (Innolight prepayments >10x, Eoptolink 77x [T2]; Lumentum >$5B and Arista >$11B in commitments [T1/T2]) are the 2000-style double-ordering setup.
4. **Leverage math. At today's volatility, leverage on the AI baskets needs boom-level returns to pay.** Inputs: r = 4.40%, the 13-week bill on 2026-12-17 [P, Treasury].
   - For a 2x fund to beat holding the basket at 1x, the underlying must compound at least the following per year (spread s = 0.5%, fund ER 0.95%) [C, `thesis_math_hurdle.csv`]:
     - QQQ: 17.4% [LIVE]; 12.4% [HI, 1-year vol].
     - SMH: 67% [LIVE]; 35% [HI].
     - Optics basket (COHR, LITE, FN, AAOI, CIEN): 106% [LIVE]; 141% [HI].
     - Networking basket (ANET, CRDO, MRVL, ALAB, CLS): 89% [LIVE]; 82% [HI].
   - Kelly leverage at the live volatility with long-run drifts: QQQ 0.99, SMH 0.25, optics 0.17, networking 0.20.
   - With the 1995-2000 boom drift, Kelly is about 1.0-1.3 for SMH and the baskets. Only QQQ reaches the 3x cap [C, `thesis_math_scenarios.csv`].
5. **Volatility is the killer, and it is already bust-like for semis.**
   - SMH's live realized volatility is 68%, against 63% for SMH in the 2000-02 bust [LIVE vs PRE].
   - If volatility doubles, a 2x fund's annual drag rises by 1.5·L²·σ²: +62 pp a year on QQQ and +276 pp a year on SMH at live volatility.
   - In past selloffs, volatility rose 2.2-5.3x [C, PRE].
   - Synthetic daily-reset funds in the 2000-2002 bust: Nasdaq-100 2x −98.75% and 3x −99.95%; SOX 2x −99.3% and 3x −99.99%, against −82.9% and −83.9% at 1x [C, PRE].
6. **The right leverage cannot be estimated from price data.**
   - dL*/dμ = 1/σ². A 10-point error in QQQ's expected return moves L* by 0.96.
   - Even 40 years of data leave a standard error of 0.65 on QQQ's Kelly leverage [C, `thesis_math_sensitivity.csv`].
   - Leverage has to come from the thesis, used as a prior, and sized at a fraction of Kelly.

---

## 1. Analogs, quantified

### 1.1 Telecom and optics, 1995-2002

**The boom in numbers.** All figures are from sources.

| Quantity | Value | Source |
|---|---|---|
| Real communications-equipment investment | about $62B/yr (1996Q1) → over $135B/yr (2000Q4), about 18%/yr. Then 7 quarters of negative year-on-year growth. Low under $93B in 2001Q4, 69% of a year earlier. | [P] [Couper, Hejkal & Wolman, Richmond Fed Economic Quarterly, Fall 2003](https://www.richmondfed.org/-/media/RichmondFedOrg/publications/research/economic_quarterly/2003/fall/pdf/wolman.pdf) |
| Nasdaq telecom index | 198 (April 1997) → 1,230 (2000-03-10), about +84%/yr. Then 136 by 2003-05-16. | same |
| Competitive local carriers (CLECs) | 30 → 711 firms (1996-2000). Revenue under $5B → $43B. Market cap $3B → $86B (1996-99), then $32.1B (Feb 2001, −63%) and $3.77B (Feb 2002, −88%). | same |
| Fiber deployment | annual deployment more than 4x over 1996-99; Lucent expanding fiber output 60% in early 2000 | same |
| Telecom employment | peak about 1.59M (March 2001) → 1.30M (July 2003), −22% | same |
| North American service-provider capex | $92B (2000) → about $66B (2001, −28%) → about $53B (2002) | [S] [RHK via Lightwave, 2002-02-01](https://www.lightwaveonline.com/business/market-research/article/16648101/north-american-service-provider-capital-expenditures-to-rebound-in-2003) |
| Optical-component market | peak $9.1B (2000). Shipments in 2002 under one-fifth of 2000. Double-ordering and safety stock because nobody wanted to be short of a "$20 part". | [S] [Lightwave 2003-03-01](https://lightwaveonline.com/business/market-research/article/16649418/optical-component-growth-to-hover-around-30-this-year); [Lightwave 2003-02-01](https://www.lightwaveonline.com/business/earnings-statements/article/16649384/2003-promises-higher-component-revenues) |
| Excess optical inventory | about $1.8B, with more than $2.9B written off (RHK) | [U] search summary only |

**Vendor financing, double-ordering and inventory, from the filings.**
- **Lucent** [P] ([10-K405 for FY to 2001-09-30](https://www.sec.gov/Archives/edgar/data/1006240/000095011701501896/a31752.txt)):
  - Customer financing (loans plus guarantees) was $8.1B on 2000-09-30 and $5.3B on 2001-09-30.
  - Provisions for bad debts and customer financing: $66M (FY99) → $505M (FY00) → $2,249M (FY01). About $1.3B of FY01 came from three projects, including Winstar and One.Tel.
  - Revenue fell from $28.9B to $21.3B. Backlog fell from $8.7B to $4.3B.
  - Reading: the vendors financed their own demand, so when the customers failed, revenue and credit losses hit at the same time.
- **Cisco** [P] ([10-Q for the quarter to 2001-04-28](https://www.sec.gov/Archives/edgar/data/0000858877/000089161801500994/f73006e10-q.txt)):
  - Net sales fell from $6.75B (FQ2-01) to $4.73B (FQ3-01), in one quarter.
  - Inventory was $1,913M, up from $1,232M on 2000-07-29, nine months earlier.
  - Excess-inventory charge of $2.25B.
- **JDSU** [S]: FY2001 loss of $50.6B, including goodwill reductions of $38.7B and $6.1B ([CNN, 2001-07-26](https://money.cnn.com/2001/07/26/technology/earns_jdsu/)).
- **Nortel** [S]:
  - Peak share price $124.50 on 2000-07-26 ([Global News timeline](https://globalnews.ca/news/200009/timeline-nortel-the-rise-and-fall-of-a-telecom-giant)).
  - Peak market cap $283B ([Fortune/CNN](https://money.cnn.com/galleries/2010/fortune/1002/gallery.biggest_losers.fortune/5.html)).
  - A $19B quarterly loss in June 2001 [P, Richmond Fed 2003].
  - 2002 low: the sources disagree, at 39¢, 43¢ or 69¢. Any of these is less than 1% of the peak.

**The order of the collapse.** Stocks are peak closes [C, PRE, `thesis_math_analog_peaks.csv`]; fundamentals are Census M3 nondefense communications equipment [C, `thesis_math_m3.csv`].

| Stage | First peak | Then |
|---|---|---|
| Carriers (stocks) | SBC (Yahoo ticker T, today's AT&T) 1999-07-16, Verizon 1999-10-04; the CLEC market cap peaked in 1999 [P] | SBC −67%, Verizon −61% |
| Equipment and index (stocks) | Ericsson 2000-03-03, JDSU 2000-03-06, Nasdaq 2000-03-10, SOX 2000-03-10, Cisco 2000-03-27, Nokia 2000-06-19, Nortel 2000-07-26 [S] | Ericsson −98.6%, JDSU −98.9%, Cisco −89.3%, Nokia −82.6% |
| Optics, fiber, chips (stocks) | Intel 2000-08-31, Corning 2000-09-01, Ciena 2000-10-20 | Corning −99.0%, Ciena −98.4%, Intel −82.3% |
| Orders (M3) | monthly peak 2000-06; 3-month-average peak 2000-08; unfilled orders peak 2000-11 | 3-month orders −69% by 2002-10 |
| Shipments, production, inventory (M3, FRED) | shipments 2001-01; industrial production of communications equipment 2001-01; inventories 2001-02; book-to-bill first below 1.00 in 2001-01 (0.965) | shipments −56% by 2003-05; book-to-bill low 0.746 (2002-11); inventory/shipments 2.50 months (2002-10) vs 1.54 in 1997-99 |
| Investment (BEA, via Richmond Fed) | real communications-equipment investment 2000Q4 [P] | −31% by 2001Q4 |

**Time from the capex peak to the stock peak.**
- Against investment and capex: the stocks came first.
  - The Nasdaq and the Nasdaq telecom index peaked on 2000-03-10.
  - Real communications-equipment investment peaked in 2000Q4, about 9 months later.
  - Carrier capex peaked in calendar 2000 and fell 28% in 2001.
- Against new orders: the index and equipment stocks peaked 4.2-5.0 months before the 3-month order peak. Corning and Ciena peaked 1.0 and 2.6 months after it [C].
- Against book-to-bill: the stocks led its drop below 1.00 by about 10 months.
- The second derivative was the earlier warning.
  - Order growth (3-month average, year on year) peaked first at +52.6% in 1997-09. It had a second high of +42.1% in 2000-01.
  - It then slowed to +13.1% by 2000-09 and turned negative in 2000-12 [C, `thesis_math_m3_monthly.csv`].
- The Fed was tightening into the peak.
  - Monthly-average fed funds rose from 4.63% (1999-01) to 6.54% (2000-07), +1.91 pp. It was 5.85% in the month of the Nasdaq peak.
  - It was 1.82% by 2001-12 [C, FRED DFF, `thesis_math_m3.csv` block `fed_path`].

**Peak-to-trough, 2000 peak to 2002 low** [C, PRE, closes from Yahoo]:
- Indices: Nasdaq −77.9% (31.0 months), Nasdaq-100 −82.9%, SOX −83.9%, S&P 500 −49.1%.
- Single names: Cisco −89.3%, Ciena −98.4% (23.6 months), Corning −99.0%, JDSU/VIAV −98.9%, Qualcomm −86.8%, Motorola −87.2%, Oracle −84.2%, Micron −93.0%.
- JDSU's run-up from 1995-01-03 to its peak was +32,519%; the Nasdaq-100's was +1,082% [C, PRE].

**Synthetic daily-reset 2x and 3x**
- How they are built: from each index's own daily returns, with financing at the 3-month T-bill plus 0.5% and a 0.95% fee [C, PRE, `thesis_math_synthetic.csv`].
- These are synthetic indices built before 2019, not real funds. This test was allowed by the task.

| Window | Index | 1x | 2x | 3x |
|---|---|---|---|---|
| Boom, 1995-01-03 to the 2000 peak | Nasdaq-100 | +1,082% | +6,227% | +22,544% |
| | SOX | +875% | +2,690% | +3,346% |
| Peak to 2002 trough | Nasdaq-100 | −82.9% | −98.75% | −99.95% |
| | Nasdaq | −77.9% | −97.4% | −99.8% |
| | SOX | −83.9% | −99.3% | −99.99% |
| | S&P 500 | −49.2% | −80.2% | −93.1% |
| Calendar 2000-2002 | Nasdaq-100 | −73.5% | −97.3% | −99.88% |
| | SOX | −59.0% | −96.3% | −99.91% |
| Round trip, 1998-10-08 to 2002-10-09 | Nasdaq-100 | −28.5% | −83.6% | −98.4% |
| | SOX | **+12.7%** | **−76.9%** | **−98.9%** |

Reading the table:
- Over a full boom-and-bust round trip, the 1x SOX holder ended up 12.7%. The 2x holder lost 77% and the 3x holder lost 99%.
- In the SOX boom itself, 3x made +3,346% against +2,690% for 2x and +875% for 1x. At about 41% volatility, the drag was already eating most of the third turn of leverage.
- The g_L formula in the task matches the realized log growth of the synthetic paths to within 0.02 a year for the indices. The exceptions are SOX 3x (0.04) and Micron 3x (0.13), where the daily returns have fat tails. The formula is fit for use.

### 1.2 Memory, 2017-2019

- **Prices turned first.**
  - TrendForce saw 3Q18 as the inflection after nine straight quarters of gains [U].
  - 4Q18 DRAM revenue fell 18.3% quarter on quarter. Operating margins fell: Samsung 70→66%, SK hynix 66→58%, Micron 62→58% [S] ([TrendForce, 2019-02-25](https://www.trendforce.com/presscenter/news/20190225-10106.html)).
  - 1Q19 contract prices fell nearly 30% quarter on quarter, the sharpest drop since 2011, with about 6 weeks of supplier inventory [S] ([TrendForce, 2019-03-05](https://www.trendforce.com/presscenter/news/20190305-10109.html)).
- **Micron's fundamentals** [C, SEC XBRL, `thesis_math_xbrl_signals.csv` block `mu_2017_2019`]:
  - Revenue peaked at $8,440M in FQ4-18 (quarter to 2018-08-30). Gross margin peaked at 61.0% in the same quarter.
  - Days of inventory rose from 94 (2018-03-01) to 100 (2018-05-31), 107 (2018-11-29) and 151 (2019-05-30).
  - Revenue troughed at $4,788M in 2019-05 (−43.3% from the peak), and gross margin at 26.6% (2019-11) [C, block `cycle_summary`].
- **Micron's stock peaked first**: 2018-05-29, a quarter before the revenue and margin peak, and while DIO was just starting to rise.
  - From there to 2018-12-24 it fell −53.7% [C, PRE].
  - Other names in the same window: SK hynix −38.5%, Samsung −33.2% (peak 2017-11-01), WDC −67.1%, Lam −46.1%, AMAT −52.9%, SOX −26.0%, SMH −28.4%.
  - A synthetic 3x on Micron over that down-leg lost −93.6% [C, PRE].

### 1.3 Semiconductors, 2021-2023 (fundamentals only; the stock side is inside the holdout and was not computed)

- **Industry sales:** $574.1B in 2022, a record, then $526.8B in 2023 (−8.2%) [P] ([SIA, 2024-02](https://www.semiconductors.org/global-semiconductor-sales-decrease-8-2-in-2023/)).
- **Lead times** (Susquehanna) [S] ([Bloomberg, 2022-10-17](https://www.bloomberg.com/news/articles/2022-10-17/chip-delivery-times-shrink-in-sign-that-supply-crunch-is-easing)):
  - 26.6 weeks in March 2022 and 27.1 weeks in May 2022, the highest on record.
  - Shrinking from about August 2022.
  - So lead times turned after revenue growth had already peaked. They are a coincident or lagging signal.
- **Micron** [C, XBRL, blocks `semi_2021_2023` and `cycle_summary`]:
  - Revenue $8,642M (FQ3-22, to 2022-06-02) → $3,693M (FQ2-23), −57.3%.
  - Gross margin 47.3% (2021-09) → −32.7% (2023-03).
  - Days of inventory 111 → 239 (2022-12-01).
- **NVIDIA** [C, XBRL]:
  - Revenue $8,288M (quarter to 2022-05-01) → $5,931M (2022-10-30), −28.4%.
  - Gross margin dipped to 43.5% (quarter to 2022-07-31).
  - Days of inventory 82 → 212 (2023-01-29).
  - Then the AI ramp: revenue $22.1B by the quarter to 2024-01-28.
- **The pattern** is the same as in 2000 and 2018. Inventory days doubled, margin collapsed, and the turn came from double-ordered demand normalizing, not from end demand vanishing.

### 1.4 Other capex booms

- **Shale, 2014-2016:**
  - The oil rig count peaked at 1,609 on 2014-10-10 [S] ([OGJ](https://ogj.com/drilling-production/article/17251277/bhi-us-rig-count-records-smallest-decline-of-year)).
  - The total rig count fell from nearly 1,800 (fall 2014) to a weekly low of 404 (May 2016). Crude output in May 2016 was only 2% below October 2014 [P] ([EIA, 2016-08-05](https://www.eia.gov/todayinenergy/detail.php?id=27392)).
  - Stocks [C, PRE]: XOP −71.7% (2014-06-23 → 2016-02-23), DVN −76.5%, OIH −63.0%, XLE −48.9%.
  - Front-month crude fell −76.3% from the window high on 2013-09-06 to 2016-02-11. The window started in 2013, so this high predates the 2014 top.
  - Lesson: capacity built in a boom keeps producing through the bust. Output fell 2% while the price fell 76%.
- **Railway mania, 1840s:**
  - Investment was about £200M, near 40% of GDP; about one third was lost to investors; mileage went from 2,240 (1844) to 3,945 (1847) [U]. These figures are Odlyzko's, from search snippets; the paper's host was unreachable.
- **Electrification:** no dated, quantified source was found. Not used.

### 1.5 What carries over, and what does not (inferred)

**Carries over:**
- vendor and customer financing, now as hyperscaler debt, private-credit joint ventures and NVIDIA equity in suppliers;
- double-ordering under shortage, now as prepayments and multi-year purchase commitments;
- an inventory build upstream while end demand is still growing;
- stocks peaking on the second derivative;
- an all-stock mega-merger near the top. T1 compares Marvell-Lumentum, at a $115B EV, with JDSU-SDL in July 2000.

**Does not carry over:**
- Buyers' balance sheets. The 2000 buyers were levered CLECs with no cash flow. Today's main buyers are the most profitable firms in the world, and only the marginal dollar is borrowed.
- The bottleneck. Today it is physical (lasers, indium, power, CoWoS and SPIL capacity [T2]), not imagined capacity.

The analog says how the bust would run. It does not say when.

---

## 2. What signalled the turn, how early, and what we can read today

| Signal | In 2000 / 2018 / 2022 | Today's reading | Status | Source and frequency |
|---|---|---|---|---|
| **Second derivative of buyer capex** | 2000: carrier capex growth slowed through 2000, then fell 28% in 2001 [S]. Stocks peaked while capex was still growing. | Big-4 cash capex year on year: +64% (2025Q4), +80% (2026Q1), +87% (Q2), **+108% (Q3)**. Still accelerating. Oracle +156% (FQ ending 2026-11-30). 2027 forecast: more than $1.5T for 9 clouds, +60% (TrendForce) [T1]. | green: no turn yet | 10-Q/10-K XBRL, quarterly, about 4-6 weeks after quarter end [C, `thesis_math_xbrl_signals.csv`] |
| **Order growth (second derivative)** | 2000: M3 order growth +42% (2000-01) → +13% (2000-09) → negative (2000-12) | M3 communications-equipment orders, year on year (3-month average): peaked at **+39.7% (2026-06)**, **+33.9% (2026-10)**. Slowing for 4 months. | amber | Census M3, monthly, about 5 weeks after the month [C, `thesis_math_m3.csv`] |
| **Book-to-bill** | 2000: 1.19 (2000-08) → 1.00 (2000-12) → 0.965 (2001-01). That was 10 months after the Nasdaq peak, so it confirms late. | M3 communications equipment: **1.086 (2026-06) → 1.048 (2026-10)**, against 0.986 a year earlier. Amphenol 1.19 [T2]. | amber: still above 1, falling | Census M3, monthly; company calls, quarterly |
| **Inventory (days, and growth vs revenue)** | Cisco inventory $1.23B → $1.91B in 9 months before a $2.25B write-down (2001). Micron DIO 94→151 (2018-19), 111→239 (2022). NVIDIA DIO 82→212 (2022-23). | Building, latest quarter: COHR DIO 133→211 (inventory +105% vs revenue +50%); CSCO 54→87 (+88% vs +24%); CRDO 146→186 (+164% vs +101%); ALAB 75→113 (+289% vs +154%); AVGO +153% vs +97%; FN +65% vs +51%; NVDA DIO 106→124 (+101% vs +103%). Lean: LITE DIO 134→119 (+52% vs +137%); CIEN 110→71; ANET 245→220; GLW and APH flat. M3 inventory/shipments 1.32 months, against 1.61 a year earlier. | amber at modules and components; green at systems | XBRL, quarterly; M3, monthly [C] |
| **Component pricing and margins** | 2018: DRAM contract prices turned in 3Q18, a quarter after Micron's stock peak. Micron's gross margin peaked at 61% in the peak quarter. | Micron gross margin **86.8%** (FQ4-26), revenue +379% year on year [C]. Module-maker margins about 46% (Innolight, Eoptolink) [T2]. | red flag by analogy: record margins invite capacity | XBRL, quarterly; TrendForce contract prices, monthly [S] |
| **Lead times** | 2022: peaked at 27.1 weeks (May 2022) after the revenue growth peak; a lagging signal | Arista lead times about 1 year, purchase commitments above $11B [T1]. Coherent: 2027 "basically completely booked out" [T2]. No aggregate optics lead-time series was found. | green, but this signal lags | company calls, quarterly; Susquehanna, monthly (paywalled) |
| **Prepayments and purchase commitments** | 2000: vendor financing at Lucent was $8.1B | Innolight material prepayments >10x, Eoptolink 77x, TFC customer advances >3x [T2]. Lumentum NPO/CPO commitments above $5B [T2]. | amber: the double-ordering setup | company reports, quarterly |
| **Financing stress** | 2001: Lucent's provisions rose from $505M to $2,249M. CLEC market cap −88%. | Oracle CDS 294bp (2026-11-03), against 212bp in July 2026 [U] ([Axios](https://www.axios.com/2026/11/03/ai-bonds-rates-cds)). Goldman: $489B of AI-related debt supply by July 2026 [U]. Meta–Blue Owl $27B Hyperion joint venture [U]. Details in T3. | amber | CDS and spreads, daily (press); FRED BAA10Y and HY OAS, daily |
| **Monetary policy** | Fed funds +1.91 pp from 1999-01 to 2000-07; the Nasdaq peaked mid-hike | Hikes on 2026-09-17 (3.63%→3.88%) and 2026-12-10 (→4.14%): +0.51 pp from the 2026 low [C, FRED DFF]. FOMC raised the target to 4.00-4.25% on 2026-12-09, "Inflation remains elevated" [P] ([Fed](https://federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm)). | amber/red | FRED DFF, daily; FOMC, about 6-weekly |
| **Customer concentration** | 2000: Lucent's exposure to failed CLECs (Winstar, One.Tel) | Credo: 51% of revenue from one customer [T2]. Innolight: 57.3% of 2025 revenue from US sales [T2]. Google's 800G+ volume largely with two Chinese makers [T2]. | amber for single-customer names | 10-K and 20-F, annual |
| **Positioning and sentiment** | 2000: not measured comparably | BofA Global Fund Manager Survey, December 2026 (161 managers, $464B): 56% expect a hyperscaler capex cut within 6 months; cash 3.5%, a record low; tail risks: AI bubble 35%, hyperscaler credit event 34%; only 14% want higher capex [S] ([Crypto Briefing, 2026-12-15](https://cryptobriefing.com/bofa-survey-fund-managers-ai-capex-cuts/)). | crowded but skeptical | BofA survey, monthly |
| **Realized volatility regime** | Bust-period volatility: SOX 68%, Nasdaq-100 53%, analog optics basket (VIAV, GLW, CIEN) 89%, Cisco 73% [C, PRE] | SMH **68%** [LIVE] (63% for SMH in the 2000-02 bust). Optics basket 82% [LIVE]. Networking basket 76% [LIVE]. QQQ 32% [LIVE]. | red for leverage | daily prices [C, `thesis_math_vol.csv`] |
| **Valuations** | 2000: extreme | not computed here, because it would need holdout-window prices. Analyst targets are in T1. | n/a | — |

Not used, and why:
- The computers-and-electronics book-to-bill (A34SNO/A34SVS) is 0.897 now. Its 1992-2018 level averaged 0.834 (range 0.767-0.910), so its level is not comparable with 1.00 [C].
- The M3 communications-equipment series covers manufacturing located in the US. Most AI optics is assembled in Thailand, China and Malaysia, so it is a weak proxy for the optics leg.

**Lead and lag summary across the three cycles** [C + sources]:

| Cycle | What happened first, and when |
|---|---|
| 2000 | Stocks peaked 4-5 months before the order peak, about 9 months before the investment peak, and about 10 months before book-to-bill fell below 1. |
| 2018 | Micron's stock peaked about 1 quarter before revenue, margin and DRAM prices turned. |
| 2022 | Lead times peaked after revenue growth had peaked. |

**The useful early signals are:**
- order or capex growth slowing (the second derivative);
- component prices turning;
- inventory growing faster than revenue upstream;
- financing and rates tightening.

**Book-to-bill below 1 and shrinking lead times confirm a turn but do not anticipate it.**

---

## 3. Game theory

### 3.1 The hyperscaler capex arms race

**Why no one cuts first.**
- The payoff is asymmetric, and the firms say so. Pichai: "the risk of underinvesting is dramatically greater than the risk of overinvesting" [S] ([Alphabet Q2 2024 call, via Quartz, July 2024](https://qz.com/google-stock-sinks-weak-youtube-sales-big-ai-expenditur-1851603824)).
- If a rival may win a platform shift, each firm's best response to the others spending is to spend. That makes "everyone spends" a Nash equilibrium even when "everyone spends less" would pay more jointly, so the game is a prisoner's dilemma.
- A unilateral cut is also a public signal of losing, which the stock market punishes. Multi-year leases, power contracts and take-or-pay capacity deals make a cut slow to execute.

**Measured:**
- Big-4 cash capex was $201.9B in 2026Q3, +108% year on year, still accelerating [C].
- Alphabet's CFO said 2027 capex would "significantly increase" [T1].
- TrendForce sees more than $1.5T for 9 clouds in 2027 [T1].

**What breaks the equilibrium.** These are inferred, in rough order of how they hit:
1. **Credit as the coordinator.** The marginal dollar is now partly debt and off-balance-sheet: Goldman's $489B, Meta–Blue Owl, Oracle's CDS [U]. If spreads widen or a project lender fails, all players are cut at once. That removes the "who goes first" problem, because the market moves first. Oracle, the most levered player, is the canary. Its capex is still +156% year on year [C].
2. **Rates.** The Fed is hiking (+0.51 pp since September 2026) [C]. In 1999-2000 the Fed raised rates 1.9 pp into the peak.
3. **Shareholder revolt.** A capex-heavy guide punished on earnings day; BofA's survey says 56% of managers expect a cut [S]. This becomes binding when free cash flow turns negative at a big-4 player. Not measured here; see T3.
4. **Demand or price disappointment** in AI services: tokens, seats, cloud AI revenue. See T3.
5. **Technology that strands capex.** Examples are CPO with 4x fewer lasers per port [T2], or model efficiency gains. These cut component volumes even if capex holds.
6. **Physical limits** (power, lasers, packaging). These delay rather than cancel spending, which spreads the cycle out.

**Falsifiable checks for the next four quarters.**
- The turn is signalled by:
  - Big-4 capex growth in 2026Q4 below 2026Q3's +108%;
  - a 2027 guide that implies growth below 50%;
  - Oracle capex falling quarter on quarter.
- Continued acceleration, or 2027 guides at +60% or more, would argue against the turn.

### 3.2 Supplier capacity races, double-ordering and the bullwhip

**The mechanism.**
- A buyer orders demand plus the change in the safety stock it wants. Safety stock scales with lead time and with fear of allocation.
- When lead times stretch, buyers order ahead and from several suppliers. The order book then grows faster than end demand.
- When lead times shrink, buyers draw stock down and cancel duplicates. Orders then fall far below demand even if demand is still growing.
- The amplification increases at each step upstream: from cloud to system, to module, to laser and DSP, to substrate and indium.

**2000 evidence:**
- Optical-component shipments in 2002 were under one-fifth of 2000, while traffic kept growing [S].
- Cisco built inventory from $1.23B to $1.91B in nine months and then wrote off $2.25B [P].

**Today's evidence:**
- The upstream build is visible at module, DSP and connectivity makers: COHR, CRDO, ALAB, AVGO, FN and CSCO all grew inventory faster than revenue [C].
- Prepayments jumped (Innolight >10x, Eoptolink 77x) [T2].
- Two parallel capacity races are under way:
  - Chinese makers hold about 56% of module capacity [T2];
  - US and Thai capacity is backed by NVIDIA equity: $2B each in Lumentum and Coherent on 2026-03-02 [S] ([Bloomberg](https://www.bloomberg.com/news/articles/2026-03-02/nvidia-to-invest-4-billion-in-data-center-optics-companies)).
- Eoptolink's revenue fell 13% quarter on quarter on component shortages [T2]. That is a sign that the binding constraint is moving upstream.
- **Inferred:** this is the phase before a bullwhip, not the bust itself. The tell would be lead times shortening at modules while the module makers' inventories keep rising.

### 3.3 NVIDIA's vertical integration against the component suppliers

- **NVIDIA's position.**
  - NVIDIA is both the largest buyer of optical interconnect and a designer of what replaces part of it: co-packaged optics in volume production, the Spectrum-X Photonics switches with "4x fewer lasers", and a five-vendor CPO supply chain [T2].
  - It is also funding its suppliers. Its equity stakes are a hold-up remedy: they secure scarce laser capacity now and give it bargaining power later.
- **The game.**
  - While lasers bind, suppliers capture rent. LITE's gross margin rose from 34% (quarter to 2025-09-27) to 51% (quarter to 2026-09-26) [C].
  - Once capacity catches up, the buyer captures the rent, and CPO moves value toward TSMC, SPIL and NVIDIA [T2]. SPIL's optical-engine capacity rises 15x by mid-2027 [T2].
- **Inferred implications:**
  - Pluggable module makers (AAOI, Innolight, Eoptolink, and FN as assembler) are the most exposed when CPO volumes ramp. CPO timing: Arista says CPO comes "in the '28 to '30 time frame"; Fabrinet puts CPO "further out" than NPO (2H FY27); Coherent starts CPO/NPO scale-up shipments in 2H CY2027 [T2].
  - Laser makers (LITE, COHR) keep the scarce input. Their per-port laser count falls 4x under CPO, so they need port growth above 4x to offset it.

### 3.4 Chinese supply

- **Share:**
  - Chinese makers hold about 56% of module contract capacity in 2026; Innolight, Eoptolink and CIG together about 46% [T2] ([TrendForce, 2026-08-05](https://www.trendforce.com/presscenter/news/20260805-13169.html)).
  - Innolight and Eoptolink were expected to win about 80% of Google's more than 6M modules at 800G and above [T2].
  - China supplies about 70% of refined indium and has tightened export controls [T2].
- **The policy game.**
  - An FCC draft would bar imports of new Chinese transceiver models. It was still a draft as of the sources [T2] ([Dow Jones via Morningstar, 2026-08-05](https://www.morningstar.com/news/dow-jones/202608051855/chinese-optical-module-stocks-fall-after-report-of-possible-us-import-ban)).
  - The US can move share toward US, Thai and Malaysian assembly (FN, COHR, LITE, AAOI).
  - China can retaliate on indium and InP substrates, which binds everyone's laser supply.
- **Inferred:** a ban raises US-listed module makers' prices and volumes for a while, but adds a capacity race, which is bullwhip fuel. An indium squeeze is the tail risk for the whole optics leg.

### 3.5 Forced flows that move these stocks

**Single-stock 2x funds' daily rebalancing.**
- To keep exposure at L, a fund must trade L(L−1)·R·A at each close, where R is the day's return and A is the fund's assets. For a 2x fund that is 2·R·A, in the same direction as the move.
- Computed with fund assets from Yahoo, retrieved 2026-12-18 05:37Z; the figure dates are unknown [C, `thesis_math_flows.csv`]:

| Fund (underlying) | Assets | Flow per 1% move | As % of the stock's live average dollar volume | On a 1-sigma day |
|---|---|---|---|---|
| NVDL (NVDA) | $1.95B | $39M | 0.10% | $191M |
| NVDL + NVDU + NVDX (NVDA) | $2.55B | $51M | 0.13% | |
| MUU (MU) | $1.39B | $28M | 0.09% | $155M |
| MUU + MULL (MU) | $1.61B | $32M | 0.11% | |
| TSMX (TSM) | $0.38B | $7.5M | 0.15% | |
| PLTU (PLTR) | $0.24B | $4.8M | 0.15% | |
| LITX (LITE) | $87M | $1.7M | 0.07% | |
| CRDU (CRDO) | $40M | $0.8M | 0.08% | |
| ANEL (ANET) | $12M | $0.24M | 0.02% | |

- For the AI names these flows are small next to volume: about 0.1-0.15% of daily dollar volume per 1% move. COHX and ALAU have no assets figure.
- For comparison, etf.com reported MUU at $5.4B and NVDL at about $4.5B on 2026-05-28 [S]. The gap from today's figures is not reconciled; doing so would need fund returns, which the hygiene rules forbid.
- Index funds are larger. Another workstream estimated about $2.27B per 1% Nasdaq-100 move from the 2x/3x Nasdaq funds, about 0.75% of constituent dollar volume, and about 0.86% for SOX (`research/fy/results/theory_letf_s7_summary.json`; not recomputed here).
- US leveraged and inverse ETF assets were $151.7B on 2026-11-13, per S&P Global [U].

**Volatility-control and target funds.**
- Exposure is proportional to target volatility divided by realized volatility, so a doubling of volatility halves exposure. That is the same 1/σ shape as Kelly's (μ − r)/σ².
- Reuters (via Kitco, 2026-10-01) [S] ([link](https://www.kitco.com/news/off-the-wire/2026-10-01/volatility-control-funds-near-record-equity-exposure-raising-selloff)):
  - $300-500B in assets;
  - equity allocations at the 98th percentile since 2010 (Deutsche Bank);
  - UBS: a 2-sigma move could trigger 5x more selling than buying;
  - Barclays: a 10%-target fund at 88% allocation could sell more than $100B in a bearish case.
- **Inferred:** a Kelly-sized leveraged book sells into the same volatility spikes as this $300-500B. Its exits are crowded by construction.

**Index changes.**
- The Nasdaq-100 annual reconstitution was announced 2026-12-11, effective before the open on 2026-12-21 [S] ([Mondo Visione](https://mondovisione.com/news/nasdaq-announces-annual-reconstitution-of-the-nasdaq100-index-20261212/)).
  - It adds Anthropic (fast entry, announced 12-03), GM, Hilton, Kimberly-Clark and Medline.
  - It removes CoreWeave, DexCom, Alnylam and others.
- Index trackers sell the removals and buy the adds around the 12-18 close, before the effective date. An AI-infrastructure name (CoreWeave) leaves while an AI lab enters.
- No 2026 S&P 500 additions of optics names were checked here. Not found.

**Momentum funds and dealer hedging.**
- Momentum funds rebalance on fixed calendars and amplify trends.
- Dealers who are short gamma amplify moves.
- Options are not our vehicle, and no dated, quantified 2026 figure was found for either, so they are mechanisms only, with no numbers.

---

## 4. Leverage math

Formulas, coded in `thesis_math.py`:
- Growth of an L-times daily-reset fund: g(L) = r + L(μ − r) − L²σ²/2 − (L−1)s − ER_L.
- For L ≤ 1 (the 1x vehicle plus T-bills): g(L) = r + L(μ − r) − L²σ²/2 − L·ER_1.
- L beats L0 when μ > r + [(L − L0)s + ER_L − ER_L0]/(L − L0) + (L + L0)σ²/2.
- Kelly leverage: L* = (μ − r − s)/σ².
- The table also shows the compound growth rate of the underlying, μ − σ²/2. This is what a 1x holder sees as compound growth.

### 4.1 Inputs

| Input | Value | Date | Source |
|---|---|---|---|
| r: 13-week bill, coupon equivalent | **4.40%** (bank discount 4.29%) | 2026-12-17 | [P] [Treasury daily bill rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_bill_rates&field_tdr_date_value=2026) |
| 52-week bill | 4.71% | 2026-12-17 | same |
| Effective fed funds | 4.14% (3.89% before 2026-12-10) | 2026-12-16 | [P] FRED DFF |
| s: financing spread | 0.5% (sensitivity 0, 1.0 and 2.0%) | — | task specification |
| ER of the leveraged fund | 0.95% | — | task specification. Real 2x single-stock funds: 0.76-1.50% (Yahoo net expense ratios, retrieved 2026-12-18) [C, `thesis_math_flows.csv`]. |
| ER of the 1x vehicle | QQQ 0.18%; SMH 0.35%; baskets held as stocks: 0 | QQQ data as of 2026-12-10 | QQQ [S] [Pensions & Investments](https://etf.pionline.com/fund/QQQ). SMH [U]: VanEck page as of 2026-10-09, search summary only. |

**Realized volatility, annualized, of daily log returns** [C, `thesis_math_vol.csv`]. Baskets are equal-weight, rebalanced daily. Optics = COHR, LITE, FN, AAOI, CIEN. Networking = ANET, CRDO, MRVL, ALAB, CLS.

| Underlying | Live since 2026-11-27 [LIVE] (n, 90% CI) | 63 sessions [HI] | 252 sessions [HI] | Bust 2000-02 [PRE] | Long run before 2019 [PRE] |
|---|---|---|---|---|---|
| QQQ | **32.2%** (14; 24.6-47.9%) | 33.8% | 24.5% | 52.1% | 27.9% |
| SMH | **67.8%** (14; 51.7-100.7%) | 66.5% | 49.4% | 62.8% | 34.4% |
| Optics basket | **81.6%** (13; 61.7-123.7%) | 102.9% | 90.7% | 88.9% (VIAV, GLW, CIEN) | — |
| Networking basket | **76.2%** (13; 57.5-115.4%) | 91.5% | 73.4% | 73.3% (CSCO) | — |

Notes on the volatility table:
- Correlations [LIVE] are 0.88-0.97 across the four. The spray across these names is close to one bet.
- The optics and networking live windows end 2026-12-16, because Yahoo had no 12-17 bar for LITE, AAOI, ANET, CRDO or ALAB.

### 4.2 The yearly return each underlying must deliver for 2x or 3x to beat 1x

Computed at s = 0.5% [C, `thesis_math_hurdle.csv`]. Each cell is the required compound growth of the underlying per year, with the required arithmetic drift μ in parentheses.

| Underlying | σ window | 2x beats 1x | 3x beats 1x | 3x beats 2x |
|---|---|---|---|---|
| QQQ | live 32.2% | **17.4%** (μ 21.2%) | 23.2% (26.0%) | 29.3% (30.9%) |
| QQQ | 1 year 24.5% [HI] | 12.4% (14.6%) | 15.3% (17.3%) | 18.4% (19.9%) |
| SMH | live 67.8% | **67.4%** (74.5%) | 110% (97.2%) | 164% (119.9%) |
| SMH | 1 year 49.4% [HI] | 34.9% (42.1%) | 51.9% (54.0%) | 71.1% (65.9%) |
| Optics basket | live 81.6% | **106%** (105.7%) | 187% (138.6%) | 298% (171.4%) |
| Optics basket | 1 year 90.7% [HI] | 141% (129.3%) | 263% (170.0%) | 445% (210.7%) |
| Networking basket | live 76.2% | **89%** (92.9%) | 152% (121.4%) | 235% (150.0%) |
| Networking basket | 1 year 73.4% [HI] | 82% (86.6%) | 137% (113.1%) | 208% (139.6%) |

The spread matters little: on QQQ at live σ, the 2x hurdle is 16.8% with s = 0 and 19.2% with s = 2%. Volatility is what matters.

### 4.3 Kelly leverage and growth under bear, base and bull drifts

Scenario drifts are arithmetic μ from past regimes [C, PRE, `thesis_math_scenario_drifts.csv`]:

| Underlying | Bear | Base | Bull |
|---|---|---|---|
| QQQ | Nasdaq-100 in the 2000-02 bust, −53.4% | Nasdaq-100 1986-2018, +15.2% | Nasdaq-100 1995-2000, +50.9% |
| SMH | SOX in the bust, −46.9% | SOX 1994-2018, +16.4% | SOX 1995-2000, +51.8% |
| Optics basket | VIAV, GLW and CIEN in the bust, −98.9% | SOX, +16.4% | VIAV and GLW in the boom, +91.7% |
| Networking basket | Cisco in the bust, −51.5% | SOX, +16.4% | Cisco in the boom, +78.0% |

**Kelly leverage and growth at the live σ** [C, `thesis_math_scenarios.csv`]:

| Underlying (σ) | Scenario | Kelly L* | Growth at 1x | Growth at 2x | Growth at 3x | Best of cash, 1x, 2x, 3x |
|---|---|---|---|---|---|---|
| QQQ (32%) | bear | < 0 | −58.7% | −133% | −218% | cash |
| | base | **0.99** | 9.8% | 3.7% | −11.9% | 1x |
| | bull | 4.43 (capped at 3) | 45.5% | 75.1% | 95.2% | 3x |
| SMH (68%) | base | **0.25** | −7.0% | −65% | −169% | cash, or 0.25x |
| | bull | 1.02 | 28.5% | 5.8% | −62% | 1x |
| Optics (82%) | base | **0.17** | −16.9% | −106% | −261% | cash, or 0.17x |
| | bull | 1.30 | 58.4% | 44.3% | −35% | 1x (1.3x mix: 60.5%) |
| Networking (76%) | base | **0.20** | −12.6% | −89% | −223% | cash, or 0.2x |
| | bull | 1.26 | 49.0% | 34.1% | −38% | 1x |

Growth figures are continuously compounded log rates a year. The bear row is cash for every underlying.

**With the 1-year σ [HI]:**
- QQQ base L* = 1.72, where 2x is marginally best (12.5% against 12.0% at 1x).
- SMH bull L* = 1.92.
- The baskets stay near or below 1.4 even in the bull case.

**With σ doubled:**
- From the live σ: every bull case falls to L* ≤ 1.11, and every base case to L* ≤ 0.25.
- From the 1-year σ [HI]: QQQ bull is 1.92 and the other bull cases are ≤ 0.48; every base case is ≤ 0.43.

### 4.4 The growth penalty when volatility doubles in a selloff

The penalty is 1.5·L²·σ² of extra drag a year [C, `thesis_math_voldouble.csv`]:

| Underlying (live σ) | 1x | 2x | 3x | 2x over one quarter, simple |
|---|---|---|---|---|
| QQQ (32%) | +15.6 pp/yr | **+62.3 pp/yr** | +140 pp/yr | −14.4% |
| SMH (68%) | +69 pp | **+276 pp** | +621 pp | −49.8% |
| Optics (82%) | +100 pp | +400 pp | +899 pp | −63.2% |
| Networking (76%) | +87 pp | +348 pp | +783 pp | −58.1% |

How much volatility actually rose in past selloffs [C, PRE]:

| Index | Stress window vs calm window | Ratio |
|---|---|---|
| Nasdaq-100 | 2000-02 bust vs 1995-97 | 2.2x |
| | GFC 2008-09 vs 2017 | 5.3x |
| | Q4 2018 vs 2017 | 3.2x |
| SOX | bust vs 1995-97 | 1.8x |
| | GFC vs 2017 | 3.5x |
| S&P 500 | GFC vs 2017 | 8.4x |

Doubling is therefore a mild stress case.

### 4.5 How sensitive the right leverage is to the return estimate

**The slope.** dL*/dμ = 1/σ² [C, `thesis_math_sensitivity.csv`]:

| Underlying (live σ) | dL*/dμ | L* moves this much per ±10 pp of μ |
|---|---|---|
| QQQ | 9.6 | ±0.96 |
| SMH | 2.2 | ±0.22 |
| Optics | 1.5 | ±0.15 |
| Networking | 1.7 | ±0.17 |

Examples on QQQ at live σ: L* is 0.49 at μ = 10%, 0.97 at 15%, 1.46 at 20%, 2.42 at 30%, and at least 3 at 40%.

**The cost of a wrong L.** The growth lost by holding L instead of L* is σ²(L − L*)²/2. Holding 2x QQQ when μ is really 15% costs 6.2% a year against the optimum.

**How well the data pin L* down.** The standard error of L* estimated from T years of data is 1/(σ√T):

| Underlying (σ) | 1 year | 10 years | 40 years |
|---|---|---|---|
| QQQ (24.5% [HI]) | 4.1 | 1.3 | 0.65 |
| SMH | 2.0 | 0.64 | 0.32 |
| Optics | 1.1 | 0.35 | 0.17 |

- A 1-standard-error mistake costs 1/(2T) of growth a year: 50% a year at T = 1 and 5% at T = 10.
- **Conclusion:** price history cannot tell 1x from 2x for QQQ. The expected return has to come from the thesis, as a prior. Fractional Kelly is the robust choice: half Kelly keeps 3/4 of the excess growth and quarters the variance, which is the standard algebra of the quadratic.
- Mixing note: an L between 1 and 2 can be built as a daily mix of the 1x vehicle and a 2x fund. The fee is then charged on the 2x part only, for example about (L−1)·ER_2x. The "feasible Kelly" figures above charge the full fund ER for any L > 1, which is conservative.

### 4.6 What this means for F (buy, size, leverage) and y (take-profit)

This is inferred and has not been backtested, per the hygiene rules.

1. **Leverage should be set from volatility, not from conviction alone.**
   - At live volatility, 2x on the optics or networking baskets needs the stocks to compound about 90-106% a year just to break even against 1x. On SMH it needs about 67%.
   - Only QQQ-type volatility (25-32%) leaves room for 2x under a plausible bull drift.
2. **Single-stock 2x funds on 60-90% volatility AI names need the stock itself to roughly double every year** to beat holding the stock. This agrees with the lesson in LEARNED.md: in 2022-25, the 2x funds grew 4.2% a year against 28.4% for their stocks.
3. **Volatility-scaled exposure, L_t = (μ̂ − r − s)/σ_t², is the growth-optimal policy.**
   - A daily-reset fund keeps L fixed while σ moves, which is exactly wrong in a selloff.
   - A take-profit y at +x% works as a crude leverage reset after a run-up, when μ̂ should be revised down.
   - A volatility trigger (cut L when σ_t doubles) addresses the larger term.
   - Both would need a pre-registered test before use.
4. **Timing** (from §1-2):
   - The analogs say stocks roll over while fundamentals still look strong.
   - A rule that waits for book-to-bill < 1 or for lead times to shrink exits about 10 months late, as in 2000.
   - The earlier, readable signals are: capex and order growth slowing, inventory growing faster than revenue upstream, component margins at records, and credit and rates tightening. Four of these are amber today.

---

## 5. Universe: a research grouping (thesis tag only; `src/fearsignal/universe.py` is not edited)

The current `networking_optics` group is: ANET, CSCO, CIEN, LITE, COHR, AAOI, FN, APH, GLW, KEYS. For thesis monitoring, add the following as a research-only tag, `thesis_optics_cycle`:

| Name | Why it belongs in the cycle map | Signal it carries |
|---|---|---|
| CRDO | AECs and DSPs. 51% of revenue from one customer [T2]. Inventory +164% vs revenue +101% [C]. | concentration; bullwhip |
| MRVL | optical DSPs and custom silicon. Acquiring LITE (all stock, $115B EV) [T1]. | top-of-cycle deal |
| AVGO | DSPs, Tomahawk switches, CPO. Inventory +153% vs revenue +97% [C]. | upstream build |
| ALAB | connectivity. Inventory 2.9x year on year [C]. | bullwhip |
| CLS | assembles hyperscaler switches. Files without us-gaap XBRL, so not readable here. | systems demand |
| NVDA | the buyer and integrator. CPO; equity in suppliers [S]. | value shift to CPO |
| TSM | CoWoS and CPO packaging (with SPIL) [T2] | bottleneck |
| MU | memory pricing. Gross margin 86.8%, the late-cycle margin signal [C]. | component pricing |
| Innolight (300308.SZ), Eoptolink (300502.SZ), TFC (300394.SZ) | about 46% of module capacity; prepayments; first to show shortages [T2]. Not US-tradeable. | read-through only |

These names are already in other universe groups (`compute`, `foundry_memory`, `systems`). The tag only groups them for this thesis.

---

## 6. Measured vs inferred

**Measured from filings, agencies or computed outputs:**
- the 2000-2002, 2018 and 2014-16 drawdowns and peak dates [PRE];
- the synthetic 2x and 3x paths [PRE];
- the M3 turn sequence and today's M3 readings;
- the Fed path;
- hyperscaler capex growth and supplier inventory and margins (XBRL);
- realized volatility [LIVE/HI/PRE];
- the leverage hurdles, Kelly leverage, penalties and sensitivities;
- 2x-fund rebalancing flows, from Yahoo assets with unknown figure dates.

**Taken from sources and not re-derived:**
- the Richmond Fed boom figures, Lucent and Cisco from their filings, and the RHK and Strategies Unlimited figures;
- TrendForce DRAM, SIA, Susquehanna, EIA and the BofA survey;
- Reuters on volatility-control funds;
- the Nasdaq-100 reconstitution;
- facts carried over from T1, T2 and T3.

**Inferred:**
- that today's optics leg is the late leg;
- that the equilibrium breaks through credit and rates;
- the bullwhip phase;
- who gains from CPO;
- the policy implications for F and y.

---

## 7. Gaps

- **Nortel's 2002 low:** sources disagree (39¢ to 69¢).
- **Unverified figures:**
  - RHK's optical inventory and write-off figures are from a search summary only.
  - The railway-mania figures are search snippets; the Odlyzko PDF host was unreachable.
- **Not found:**
  - a quantified electrification analog;
  - the 2021-23 stock-side timing. It was not computed, to avoid holdout prices.
- **Financing facts:** Axios (Oracle CDS, $489B of debt) and S&P Global (leveraged-ETF assets) returned 403. These figures are search-summary level [U].
- **No 2027 capex guidance figures from the hyperscalers themselves.** Only the TrendForce forecast and Alphabet's CFO wording [T1].
- **SEC XBRL coverage:**
  - CLS has no us-gaap XBRL, so it is missing from the inventory table.
  - COHR has no GrossProfit tag, so its COGS tag was used.
  - Micron's FQ1-27 10-Q was not yet in XBRL; the latest quarter used is FQ4-26.
- **Fund assets:**
  - Yahoo's fund assets are undated, and two funds (COHX, ALAU) have none.
  - They conflict with etf.com's May 2026 figures, which cannot be reconciled without fund returns (forbidden).
- **Live volatility windows are short** (13-14 returns, with wide confidence intervals). Five names lack a 2026-12-17 bar.
- **No aggregate series for optical lead times or prices.** LightCounting, Cignal and Susquehanna are paywalled.
- **The M3 series is a weak proxy for AI optics.** It covers US-located manufacturing only.
- **SMH's expense ratio** is from a search summary only.
- **No numbers for momentum-fund or dealer-gamma flows** (mechanisms only). Index leveraged-ETF flows come from another workstream, not recomputed here.
- **The scenario drifts are past-regime means, not forecasts.** The bull and bear drifts are extreme by construction.

---

## 8. Reproduce

```
/home/user/.venv-edge/bin/python -I research/fy/code/thesis_math.py download   # Yahoo (pre-2019 analogs; live window), FRED, Treasury, SEC XBRL, fund assets
/home/user/.venv-edge/bin/python -I research/fy/code/thesis_math.py compute    # writes research/fy/results/thesis_math_*.csv
```

- Raw files go under `data/raw/thesis/t4/`, which is git-ignored. The manifest with sha256 hashes is `research/fy/results/thesis_math_manifest.csv`.
- Analog downloads end before 2019-01-01; an assert enforces this. Current downloads start 2025-06-01.
- Every row that uses prices in 2019-01-02..2026-11-27 has `holdout_informed = True`.
- No leveraged-fund price was downloaded, and no trading rule was evaluated.
