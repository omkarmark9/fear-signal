# T3: the demand, financing and policy legs

Track T3 of the AI-thesis work. It covers three of the four legs the owner names (financing, bottleneck, demand, policy). We cannot read the owner's document, so this file uses only those leg names and builds each leg from dated public evidence. The bottleneck/optics leg is in [T2_optics.md](T2_optics.md). The leg map and price flows are in [T1_legs.md](T1_legs.md).

Written 2026-12-18, 00:25-01:40 ET.
- **Inputs:**
  - SEC filings through 2026-12-15 (Oracle 10-Q).
  - Company releases through 2026-12-17 (Micron).
  - Treasury yields through 2026-12-17.
  - ICE BofA spreads through 2026-12-15 (the latest FRED observation in the repo copy).
  - Silicon Data GPU rental indices through 2026-12-17.
- **Code:** [`research/fy/code/thesis_t3_demand_financing.py`](../code/thesis_t3_demand_financing.py). Run it with `/home/user/.venv-edge/bin/python -I`.
- **Results:** `research/fy/results/thesis_t3_numbers.json` and `thesis_t3_capex_table.csv`.
- **Raw data:** under `data/raw/thesis/t3/` (git-ignored).
- **SEC check:** all 101 SEC XBRL values used were checked against the raw tool records: 0 missing, 0 mismatched.

**Hygiene.**
- No return of any leveraged fund and no return of any trading rule is computed here.
- Section 5 is algebra on *assumed* inputs only.
- Most evidence is not price: capex, cash flow, debt, guidance, backlog, revenue, tokens, rental rates, policy texts.
- Bond yields and spreads are market prices. Any statistic that uses a bond observation inside 2019-01-02..2026-11-27 is marked **[HI]**. Changes measured only after the 2026-11-27 close are marked **[LIVE]**.
- GPU rental rates are service prices, not security prices.

**Tags.**
- **[P]:** primary source (a filing, a company release or call, a government text).
- **[S]:** secondary source (news or analyst coverage; link given).
- **[U]:** an unverified lead. It comes from repo notes or an earlier check log and was not re-fetched in this session.
- **[M]:** computed by the script from primary data.
- **[I]:** my inference.

All dollar figures are USD billions unless stated otherwise.

---

## 0. The answer in brief

| Leg | Current state (dated) | Direction | What would flip it | Next hard data |
|---|---|---|---|---|
| **Demand** | Big-4 cash capex was **$496.7B in 9M-2026, +93% y/y** [M]. Implied Q4-2026 quarters are the largest yet [M]. Anthropic's run-rate rose about **9x** to ~$81B in ten months [S]. GPU rents are rising: B300 **+21.3%** in 30 days to $9.06/h on 12-17 [M]. But OpenAI is **flat near $50B** (WSJ 12-04) [S], and 2027 forecasts were being *trimmed* in December (TrendForce 2027 9-CSP capex -4% vs October) [S]. | **Strengthening in level, decelerating at the margin** | Weaker: big-4 2027 guides at or below about +40% on Jan 27-Feb 4, a second TrendForce cut, H100 rent back under ~$2.50/h, TSMC/Korea growth halving. Stronger: guides above about +55% and OpenAI at $70B or more. | Korea Dec 1-20 exports (~12-21); TSMC Dec sales (~01-08..11); TSMC Q4 and 2027 capex (01-14); MSFT/META (01-27); GOOGL (02-03); AMZN (02-04) |
| **Financing** | Capex now absorbs **100% of big-4 operating cash flow** (9M-2026 ratio 0.997 vs 0.641 in 9M-2025) [M]. Alphabet and Meta bought back **$0** of stock in 9M-2026 (vs $39.8B and $26.2B a year earlier) [M]. Big-4 non-current debt rose **+$203.9B in 9 months** [M]. Oracle's H1 FY27 FCF was **-$29.8B**, funded by $29.8B of new equity [M]. CoreWeave's debt doubled to $46.9B [M]. HY OAS **3.91%** (12-15), +43bp in 8 sessions but **70bp below the 4.61% line** [M][LIVE]. | **Weakening** | Weaker: HY OAS above 4.61, Oracle junk at a second agency, a neocloud/GPU facility pulled or priced above 8%, a first-time private-credit gate. Stronger: HY back under ~3.5%, big-4 buybacks resume, Oracle outlook back to stable. | FRED HY OAS (daily, 1-day lag); private-credit Q4 tender results (late Dec); January IG supply; CRWV Q4 (~late Feb); ORCL FQ3 (~mid-Mar) |
| **Policy/macro** | Fed **hiked to 4.00-4.25%** on 12-09 (12-0). The SEP median of **4.6%** for end-2027 implies ~2 more hikes [P][M]. 2y **4.81%**, 30y **5.38%** on 12-17 [M]. BIS rule (FR 11-19) closes the SE-Asia/remote-access channel [S]. PJM capacity cleared at the cap and **6.8 GW short** [P]. Post-midterm state data-center pause proposals [S]. Offsets: the Section 232 chip tariff exempts US data centers [S], and CHIPS money continues as equity-stake R&D awards [P]. | **Weakening** | Weaker: 30y above its 5.67% 2026 high, a January hike with hawkish guidance, moratoria enacted in TX/VA, new HBM/networking export rules. Stronger: the Fed signals a pause, 30y below 5% sustained, broad SE-Asia licenses, PJM 2029/30 clearing below the cap. | Jobs (01-08), CPI (01-13), FOMC (01-26/27), PJM 2029/30 BRA results (not found), Treasury refunding (02-03) |

**One-line thesis for the long-term play [I].**
- Demand is real and measured in cash, so a long AI exposure is supported.
- The marginal dollar of that demand is now borrowed: by hyperscalers, Oracle, neoclouds, SPVs and NVIDIA's balance sheet. It is borrowed at a time of rising policy rates and long yields.
- The risk that matters for a leveraged spray is not a sudden collapse in AI usage. It is a financing-led cut in the 2027-28 capex *growth rate*. That would show up first in spreads and in the January/February 2027 capex guides.
- Higher r, higher financing spreads and higher volatility all raise the bar a 2x fund must clear (section 5).

---

## 1. Demand leg

### 1.1 Capex actually spent (cash, from cash-flow statements) [M]

Source: SEC XBRL facts from the 10-Ks and 10-Qs listed in section 8 (accession numbers in the JSON). Microsoft's fiscal year ends June 30. Calendar periods are built as FY - H1 + next H1.

| Company | CY2025 capex | 9M-2025 | 9M-2026 | 9M growth | Capex / OCF, CY2025 | Capex / OCF, 9M-2026 | 9M-2026 FCF (OCF - cash capex) |
|---|---|---|---|---|---|---|---|
| Microsoft | 83.1 (+25.2 finance-lease assets) | 53.2 | 106.0 (+14.3 leases) | +99% | 0.52 | 0.66 (0.75 with leases) | +54.1 |
| Alphabet | 91.4 | 63.6 | 132.0 | +107% | 0.56 | **1.04** | **-4.8** |
| Amazon (gross) | 131.8 | 92.3 | 175.7 | +90% | 0.94 | **1.54** | **-61.8** |
| Meta | 69.7 (+2.5 finance-lease principal) | 48.3 | 83.1 (+2.8) | +72% | 0.60 | 0.86 (0.89) | +13.8 |
| **Big-4** | **376.1** | **257.4** | **496.7** | **+93%** | **0.65** | **1.00** (1.04 with leases) | **+1.3** |
| Oracle (FY Jun-May) | FY26: 55.7; 12 months to Nov-26: 94.5 | H1 FY26: 20.5 | H1 FY27: 59.3 | x2.9 | FY26: 1.74 | H1 FY27: **2.01** | H1 FY27: **-29.8** |
| CoreWeave | 10.3 | 6.2 | 23.6 | x3.8 | 3.37 | **4.18** | **-17.9** |
| Apple (FY Sep) | FY25: 12.7 | | FY26: 9.0 (-29%) | | | | |

- Big-4 operating cash flow grew **+24%** (9M-2026 vs 9M-2025) while capex grew **+93%** [M]. That gap is the financing leg (section 2).
- Apple is not a scale AI capex buyer: FY26 cash capex fell 29% to $9.0B (10-K filed 2026-11-03) [M]. Its AI demand runs through partners, which this track did not measure.
- Oracle's FY26 capex/OCF (1.74), CoreWeave's CY2025 ratio (3.37) and the x2.9 / x3.8 growth multiples are all computed by the script [M].

### 1.2 Calendar 2026: guides and what they imply for Q4

| Company | 2026 guide (company definition) | Source, date | Implied Q4-2026 (guide minus 9M) [M] |
|---|---|---|---|
| Microsoft | CY2026 ~$170B including finance leases. Cut from ~$175B because "some third-party capacity deliveries we expected in Q1 were delayed". Q2 FY27 (Oct-Dec) "over $50 billion". | [FY27 Q1 call, 2026-10-28](https://www.microsoft.com/en-us/investor/events/fy-2027/earnings-fy-2027-q1) [P]; [TIKR, 2026-12-12](https://www.tikr.com/blog/1-6-trillion-in-hyperscaler-capex-in-2027-up-from-about-1-trillion-per-morgan-stanleys-mike-gapen) [S] | ~$49.6B, matching the company's "over $50B" |
| Alphabet | $195-205B, unchanged | [Q3 call, 2026-10-28](https://www.fool.com/earnings/call-transcripts/2026/10/29/alphabet-googl-q3-2026-earnings-call-transcript/) [P] | $63.0-73.0B (the 9M average was $44.0B a quarter) |
| Meta | $135-145B including finance-lease principal (narrowed from $130-145B) | [Q3-2026 prepared remarks](https://s21.q4cdn.com/399680738/files/content_files/META-Q3-2026-Prepared-Remarks.pdf) [P] | $49.2-59.2B (Q3 was $34.9B) |
| Amazon | "about $220B" cash capex, kept | [The Next Web](https://thenextweb.com/news/amazon-q3-earnings-aws-39-free-cash-flow-2027-capex), [Constellation](https://www.constellationr.com/insights/news/aws-q3-revenue-growth-surges-39-capex-stings-amazons-cash-flow), 2026-10-29/30 [S] | $47.8B net. That is **-37% vs Q3's $75.9B**, which conflicts with "meaningfully more" in 2027. I treat the 2026 total as **unconfirmed** [I]. |
| Oracle | FY27 (Jun-26..May-27) $90-95B, reaffirmed. Net cash outlay ~$70B after a ~$110B shift to customer prepayments ($40B), customer-provided hardware ($45B) and vendor financing ($25B). | [FQ2 FY27 release, 2026-12-14](https://www.prnewswire.com/news-releases/oracle-announces-strong-q2-results-beating-revenue-guidance-by-nearly-1-billion-302966986.html) [P] | H2 FY27: $30.7-35.7B. The quarterly rate roughly halves from Q2's $30.8B. |
| CoreWeave | $37-39B (accrual basis) | CRWV 8-K, 2026-11-10 [U] | Cash gap to guide $13.4-15.4B |
| Nebius | ~$27B (raised from $20-25B) | [Q3 shareholder letter, 2026-11-12](https://www.sec.gov/Archives/edgar/data/0001513845/000110465926126008/tm2629571d1_ex99-2.htm) [P] | n/a |
| xAI (inside SpaceX) | Q1 $7.7B, Q2 $15.8B (82.7% of SpaceX capex). Q3 and Q4 were expected "at roughly current levels". | [PitchBook](https://pitchbook.com/news/articles/xais-neocloud-pivot-eats-up-82-7-of-spacex-capex), [Morningstar](https://www.morningstar.com/stocks/xais-neocloud-pivot-eats-up-spacex-capital-expenditure), Aug 2026 [S] | H1 = $23.5B [M]. H2: not found. |

**Industry totals [S]:**
- TrendForce puts the nine largest cloud providers' capex at ~$946B in 2026 (chart read, 2026-12-04; ~$957B in the October vintage).
- Dell'Oro: 3Q26 data-center capex +95% y/y (see T1).
- Morgan Stanley's Gapen: "about a trillion this year".

### 1.3 2027: guides and forecasts

**Company language (no 2027 dollar guides yet; the first come in late January):**
- Alphabet: "We continue to expect our CapEx to increase significantly in 2027" (CFO, 2026-10-28) [P].
- Amazon: "meaningfully more" (Jassy, 2026-10-29) [S]. Jassy also expects AWS growth above 40% in 2027 and 2028 [S].
- Meta: no 2027 number. Its first 2027 plan is due with Q4 results (~2027-01-27) ([TIKR, 2026-11-30](https://www.tikr.com/blog/jpmorgan-sees-metas-2027-capex-hitting-255-billion-up-78-thats-a-big-problem-for-its-free-cash-flow)) [S].
- Microsoft: a calendar-2027 figure was not found.
- Nebius: preliminary 2027 capex $40-45B (+57% at the midpoint) on revenue of $12-13B. Capex is therefore **3.4x revenue** [M from P].

**Forecasts:**

| Forecaster | 2027 figure | Growth | Date |
|---|---|---|---|
| TrendForce, 9 largest CSPs | ~$1.46T | **+54.8%** [M]. Revised **-4.4%** from the October vintage (~$1.53T). 2028 ~$1.67T (+14%). | [2026-12-04](https://www.trendforce.com/presscenter/news/20261204-13338.html) [S] |
| Morgan Stanley (M. Gapen) | ~$1.6T vs ~$1.0T | +60% | Podcast 2026-12-10, via [TIKR](https://www.tikr.com/blog/1-6-trillion-in-hyperscaler-capex-in-2027-up-from-about-1-trillion-per-morgan-stanleys-mike-gapen) [S] |
| JPMorgan, five biggest spenders | n/a | ~+44% | TIKR 2026-12-12 [S]. A separate "+58% to $1.27T" JPM figure appears in a source I could not open (HTTP 403) [U]. |
| Bloomberg Intelligence, hyperscalers + neoclouds | n/a | ~+40%, after cutting Microsoft by 11% and Amazon by 2% | TIKR 2026-12-12 [S] |
| JPMorgan, Meta only | $255B vs ~$210B consensus | +82% vs +50% on the 2026 guide midpoint [M] | TIKR 2026-11-30 [S] |
| NVIDIA revenue consensus | FY to Jan-2028 $727B vs $423B | +71.9% [M] | TIKR 2026-12-12 [S] |

**TrendForce's reasons for the December cut** [S, 2026-12-04]:
- the new BIS rule, "blocking third-country transshipments and compute power leasing"
- possible post-midterm construction delays in 2H27, and state regulation in 2028
- NVIDIA/AMD ramp delays
- tightened GPU financing
- kitting shortages

It also cut 2027 AI-server growth from 36% to ~30%. Survey: 56% of fund managers expect a hyperscaler capex cut within six months (BofA FMS, 2026-12-15; see T1) [S].

### 1.4 Other buyers: neoclouds, sovereigns, labs

- **Neoclouds:**
  - CoreWeave: RPO rose from $60.7B (2025-12-31) to $132.3B (2026-09-30), x2.18 [M].
  - Nebius: ARR $6.4B at Sept-end. It dropped its $7-9B December ARR target and now sees ">$7B for February". Colocation deliveries "shifted into the first half of 2027". New Jersey Microsoft capacity was delayed to 2Q27 after temporary generation was retired (letter 2026-11-12) [P].
  - Lambda: capex not found. It appears in Anthropic's commitments at $41.3B (below).
- **Sovereign buyers:**
  - Commerce authorized G42 (UAE) and Humain (KSA) to buy up to ~35,000 GB300-class chips each ([The National](https://www.thenationalnews.com/future/technology/2025/11/20/uae-ai-nvidia-chips-us/), [Commerce](https://commerce.gov/news/press-releases/2025/11/statement-uae-and-saudi-chip-exports), 2025-11-19/20) [S].
  - Humain said it planned 600k NVIDIA chips [S].
  - **2026 status** (deliveries, Stargate UAE go-live): **not found**.
- **OpenAI / Stargate:**
  - The WSJ reported on 2026-12-12 that OpenAI withdrew from the Lordstown, Ohio Stargate agreement. I saw this only via an aggregator ([Baxtel](https://baxtel.com/news/data-centers/openai-stargate-lordstown-campus)) and did not verify it [S].
  - OpenAI is in talks to put ~300 MW of its own chips at SB Energy's 1.2 GW Milam County site (Baxtel, 2026-12-03) [S].
  - NVIDIA guarantees up to $105.0B for SB Energy's OpenAI-linked Ohio campus (NVDA 10-Q, via [DCK](https://www.datacenterknowledge.com/data-center-chips/nvidia-ai-surge-comes-with-118-billion-in-guarantees), ~2026-12-09) [S].
  - Abilene's December status: **not found**. Epoch AI's April-2026 tracker projected 1.2 GW in Q3 2026 ([Epoch](https://epoch.ai/blog/openai-stargate-where-the-us-sites-stand)) [S].
  - AMD-OpenAI (6 GW, first 1 GW of MI450 in 2H26; [OpenAI, 2025-10-06](https://openai.com/index/openai-amd-strategic-partnership)): delivery status **not found**.
- **Anthropic compute commitments**, from its S-1/A via [Silicon Data, 2026-12-09](https://www.silicondata.com/blog/anthropic-s1-openai-compute-commitments) [S]:
  - $900.9B in total; $70.7B due in the next 12 months; $451.6B before end-2030; ~$186.2B conditional.
  - Named counterparties: Broadcom TPU leases $161.2B, SpaceXAI $120.5B, Google Cloud $114.5B, AWS $110.0B, Azure $44.9B, Nscale $44.6B, Lambda $41.3B.
  - Nscale has put the 8 GW Monarch campus (WV) on hold pending financing, "likely into 2027" ([TechCrunch, 2026-12-10](https://techcrunch.com/2026/12/10/nscales-anthropic-data-center-on-hold-as-nvidias-austerity-bites)) [S].

### 1.5 AI revenue and usage

**Model labs:**
- **OpenAI:** ~$50B annualized at end-November, flat for about two months and ~20% below its internal Q4 target. The year-end goal is $70B or more. Ads run at a ~$3B run-rate. (WSJ, via [Yahoo Finance, 2026-12-05](https://finance.yahoo.com/markets/stocks/articles/openai-stalled-near-50-billion-123812026.html)) [S]
  - Its funding round was scaled back to ~$20B (Reuters/FT, 2026-12-01) [U].
  - Compute commitments of ~$750B through 2030 equal **15.0 years** of the current run-rate [M from S].
- **Anthropic** (listed 2026-11-19, ticker ANT), from the S-1/A via Silicon Data [S]:
  - run-rate ~$81B at 2026-10-31, vs ~$9B at end-2025: **x9.0** [M]
  - revenue Q1 $4.7B, Q2 $11.6B, Q3 $17.0B (Q3/Q1 = **x3.6**; 9M = $33.3B) [M]
  - compute was 58% of Q3 revenue
  - commitments equal **11.1 years** of run-rate; next-12-month commitments equal **87%** of run-rate [M]

**Clouds (backlog is the demand signal):**
- **Google Cloud:** Q3 revenue $30.7B (+103%), backlog $561B (~55% recognized within 24 months). First-party API tokens were "nearly 32 billion tokens per minute", more than 4x y/y ([CEO letter, 2026-10-28](https://blog.google/company-news/inside-google/message-ceo/alphabet-earnings-q3-2026/)) [P].
  - That is about **1.38 quadrillion tokens per 30 days** [M].
  - Session notes record 22B/min for Q2-2026, which gives +45% q/q against the letter's "+40%". The small inconsistency is unresolved.
- **Microsoft:** Azure +48% (guide 49-50% cc), commercial RPO $677B (+73%), bookings -12%. "Customer demand continues to exceed available supply." An analyst on the call put OpenAI at ~11% of revenue (2026-10-28) [P]. A dollar figure for Azure AI revenue: **not disclosed / not found**.
- **AWS:** +39% to ~$46B, backlog $578B (2026-10-29) [S].
- **Oracle:** OCI $10.0B (+146%), cloud $14.3B (+80%). RPO $638B, **flat over six months** (2026-05-31 and 2026-11-30 XBRL) [M]. New OCI contracts of $42B with Google, Meta and others (2026-12-14) [P].

**Memory and foundry thermometers:**
- **Micron** FQ1 FY27 (12-17): revenue $63.61B vs guide $61.5B ±1.5B, GM 86.7%, FQ2 guide ~$68B ([CNBC](https://www.cnbc.com/2026/12/17/micron-mu-q1-earnings-report-2027.html), [StockTitan](https://www.stocktitan.net/news/MU/micron-technology-inc-reports-record-results-for-the-first-quarter-qjlfmydl3gzl.html)) [S].
- **Korea** November chip exports: $62.98B (+264.9%) (MOTIE, 12-01) [U].
- **TSMC** November revenue: NT$561.9B (+63.5%) (12-10) [U].

### 1.6 The "$600B question", updated [M]

Sequoia's method (David Cahn, ["AI's $600B Question"](https://www.sequoiacap.com/article/ais-600b-question/), 2024-06-20) [P]:
- Take NVIDIA's run-rate revenue.
- Multiply by 2, because GPUs are about half of data-center total cost of ownership.
- Multiply by 2 again, for a 50% gross margin for the GPU's end user.
- The result is the AI revenue needed to pay back the year's build. In 2024 it was $600B, with a $500B "hole" after the revenue Sequoia assumed.

| Input | Value |
|---|---|
| NVIDIA Data Center revenue FQ3 FY27 (to 2026-10-25) x4 | $430.4B [M from P] |
| NVIDIA FQ4 guide $130B x4 | $520B. A 14-week quarter, so x52/14 = $482.9B [M] |
| **Required AI revenue, data-center basis (FQ3)** | **$1.72T = 2.87x the 2024 figure** [M] |
| Required, FQ4 guide basis (14-week adjusted, data-center share 92.9%) | $1.79T (2.99x) [M] |
| Required, total-revenue basis (unadjusted) | $2.08T (3.47x) [M] |
| OpenAI + Anthropic run-rate | $131B, covering **7.6%** [M] |
| Plus GCP + AWS + OCI quarterly revenue x4 | $346.8B, covering **27.8%** together with the labs [M] |
| Gap (labs only / labs + clouds) | **$1.59T / $1.24T** [M] |
| Sequoia 2024 coverage (1 - 500/600) | 16.7% |

**How to read it [I]:**
- The hole in dollars is roughly 2.5-3x larger than in June 2024.
- Coverage is not obviously worse, because lab revenue is growing at a pace 2024 did not have (Anthropic x9 in ten months).
- The cloud line double-counts the labs' compute spend, which flatters coverage.
- First-party AI value inside ads, search and Office is not separable.
- This is an order-of-magnitude check, not a forecast.
- The point for the thesis: the required revenue grows with NVIDIA's run-rate. If 2027 consensus holds ($727B NVIDIA revenue for the year to Jan-2028), the same x2 x2 bar becomes **$2.70T** on a data-center basis or **$2.91T** on a total-revenue basis [M]. Revenue must keep compounding at lab-like rates for the financing to stay voluntary.

### 1.7 GPU rental prices (Silicon Data neocloud index) [M]

Each index page holds the 30 latest daily readings (2026-11-18..2026-12-17). The pages were fetched 2026-12-18 00:19 ET.

| GPU | 2026-12-17 ($/GPU-hour) | 30-day change | 7-day change | Live change since 2026-11-27 | 30-day range |
|---|---|---|---|---|---|
| H100 | 3.19 | +6.0% | 0.0% | +3.9% | 3.01-3.21 |
| H200 | 3.70 | -1.6% | +0.3% | 0.0% | 3.51-3.77 |
| B200 | 7.55 | +8.8% | -1.7% | +7.6% | 6.94-7.68 |
| B300 | 9.06 | +21.3% | +0.3% | +15.6% | 7.47-9.06 |

- The pages label the headline change "(7D)", but the values equal the 30-day change.
- Year-on-year, Silicon Data's blog gives H100 at $3.18 on 12-05, **+61% y/y** (trough ~$2.00 in Dec-2025 [U]), and B200 +73% since end-2025 ([2026-12-09](https://www.silicondata.com/blog/anthropic-s1-openai-compute-commitments)) [S].
- **Reading [I]:** rents for the newest parts (B300) are rising fastest, and older parts are flat. That is a supply-constrained market for frontier capacity, not a glut. A glut would show up first as H100/H200 falling.
- NVIDIA's 10-Q mentions GPU resale price support (TechCrunch 12-10) [S]. That means part of the older-GPU price floor may be vendor-supported.

### 1.8 Demand leg: direction, flip conditions, indicators

**Direction: strengthening in level, decelerating at the margin [I].**

Evidence for strength [M/P]:
- capex +93%
- implied record Q4s
- Anthropic x9
- tokens 4x y/y
- backlogs of $561B, $578B, $677B and $638B
- frontier rents rising
- Micron beat its guide by ~$2B

Evidence of deceleration [S]:
- OpenAI flat near $50B
- 2027 forecasts cut in December (TrendForce -4%, BI -11% on Microsoft)
- Microsoft cut 2026 to ~$170B on delivery delays
- Oracle RPO flat for six months
- Nscale paused
- the OpenAI Lordstown exit
- 56% of fund managers expect capex cuts

**What would flip it to weakening:**
1. Two or more of the big-4 guide 2027 capex growth below ~+40% (the low end of current forecasts) at the Jan 27-Feb 4 reports.
2. TrendForce cuts 2027 again in its January update.
3. OpenAI is still at $55B or less at the next datapoint, or Anthropic's run-rate adds less than ~$3B a month.
4. Silicon Data H100 falls below ~$2.50/h, or B300 falls more than 15% within a month.
5. TSMC's monthly revenue growth falls below +25% y/y, or Korea's chip exports decelerate sharply.

**What would confirm strength:** 2027 guides above ~+55% with Microsoft re-accelerating, OpenAI at $70B or more by year-end, and backlogs still growing at the Q4 reports.

| Indicator | Next release | Status |
|---|---|---|
| Korea exports, Dec 1-20 (semis) | ~2026-12-21 | Dec 1-10 semis $18.12B, +243.8% [U] |
| Silicon Data GPU indices | daily | table above |
| TrendForce DRAM/NAND contract prices | month-end (2026-12-31) and early-January outlook | DRAM 1Q27 +3-8%, NAND 1Q27 -0-5% [U] |
| Korea exports, full December | 2027-01-01 | |
| TSMC December revenue | ~2027-01-08..11 (by the 10th) | Nov NT$561.9B +63.5% [U] |
| TSMC Q4 results and 2027 capex | 2027-01-14 (pm, tentative per Robinhood calendar) | |
| ASML Q4 | 2027-01-27 (am, verified) | |
| Microsoft FQ2 FY27; Meta Q4 (first 2027 capex plan); IBM; Celestica; Lam | 2027-01-27 (pm, tentative) | |
| Apple FQ1; KLA | 2027-01-28 (tentative) | |
| AMD Q4 | 2027-02-02 (tentative) | |
| Alphabet Q4 (2027 capex) | 2027-02-03 (tentative) | |
| Amazon Q4 (2027 capex) | 2027-02-04 (tentative) | |
| Arista Q4; Nebius Q4 | 2027-02-11 (tentative) | |
| NVIDIA FQ4 FY27 | ~2027-02-24 (tentative; see T2) | |
| CoreWeave Q4 | late Feb / Mar 2027 (date not found) | |
| Broadcom FQ1 FY27 | 2027-03-03 (see T2) | |
| Oracle FQ3 FY27 | ~mid-March 2027 (date not found) | |

---

## 2. Financing leg

### 2.1 Who pays for the capex [M]

1. **Operating cash flow no longer covers it.**
   - Big-4 cash capex / OCF was 0.65 in CY2025 and 0.64 in 9M-2025. It reached **1.00 in 9M-2026**, or 1.04 counting finance leases.
   - Alphabet (1.04) and Amazon (1.54) ran negative free cash flow over 9M-2026: -$4.8B and -$61.8B. Amazon's 12-month gross FCF to 2026-09-30 was -$46.9B; the company's own definition gives -$42.4B [S].
2. **Buybacks stopped.** Alphabet repurchased **$0** in 9M-2026 (vs $39.8B in 9M-2025 and $45.7B in FY2025). Meta also repurchased **$0** (vs $26.2B in 9M-2025) [M].
3. **Debt rose.** Non-current long-term debt, 2025-12-31 to 2026-09-30 [M]:

   | Company | 2025-12-31 | 2026-09-30 | Change |
   |---|---|---|---|
   | Alphabet | 46.5 | 125.1 | x2.7 |
   | Amazon | 65.6 | 173.1 | x2.6 |
   | Meta | 58.7 | 80.9 | +22.2 |
   | Microsoft | 35.4 | 31.1 | -4.3 |
   | **Big-4** | | | **+$203.9B** |
   | CoreWeave (total LTD) | | 46.9 | +$25.5B |

   - Big-4 plus CoreWeave: +$229.4B.
   - Amazon raised **$115.1B** of long-term debt in 9M-2026 ($130.0B over 12 months), in USD, EUR, CHF, CAD and GBP.
   - Alphabet's cash and short-term investments rose **+$138.3B** to $265.1B. It is pre-funding the spend.
4. **Microsoft is the exception.**
   - 9M FCF was +$54.1B and debt is falling.
   - It leans instead on finance leases ($14.3B of lease assets in 9M-2026) and third-party capacity (neoclouds) [M].
   - It said it "will access additional sources of funding when we believe it is attractive" (2026-10-28) [P].
5. **Market aggregates [S]:**
   - S&P Global (via [Fortune, 2026-07-31](https://fortune.com/2026/07/31/ai-debt-hypescalers-capex-capital-spending-hidden-borrowing-bond-issuance/)): hyperscaler-related bonds of $225B by mid-2026 (+973.7% y/y), on pace for ~$400B. Moody's counts $1.2T of off-balance-sheet commitments, more than $820B tied to data centers under construction. Nikkei puts "hidden" debt at $1.65T vs $1.35T on balance sheet.
   - [Crypto Briefing, 2026-11-28](https://cryptobriefing.com/global-ai-debt-issuance-record-599-billion/): ~$599B of AI-linked debt globally in 2026 YTD (~$368B investment grade). The Fed's FSR counts more than $680B through October. JPMorgan projects ~$450B of investment-grade AI bonds in 2027.
6. **SPVs [S]:**
   - Meta/Blue Owl Hyperion ("Beignet"): $27.3B at 6.581% due 2049 (Oct-2025, S&P A+, Blue Owl 80% / Meta 20%).
   - The 2026 follow-on ("Sopaipilla", with BlackRock) priced June-2048 bonds at 7.50% and "fell flat" ([IFR, Aug 2026](https://www.ifre.com/bonds/2463746/bond-market-begins-to-question-ai-boom-as-beignet-sequel-falls-flat)).
   - Beignet notes are around 91 cents [U].
   - SPV and lease financing moves the debt off the hyperscaler balance sheet, but not off the AI system.

### 2.2 Oracle [M]/[P]

- **Cash flow:**
  - H1 FY27 (Jun-Nov 2026): OCF $29.5B vs capex $59.3B, so FCF **-$29.8B** and capex/OCF **2.01** [M].
  - The company guides 2H FY27 FCF at ~-$5B and says it is "fully funded for its fiscal 2027 through fiscal 2030 investment cycle, excluding refinancing of existing debt" (2026-12-14) [P].
- **Funding:**
  - **$29.8B of common stock** was issued in H1 FY27: an ATM of $19.9B (Jun-Aug) and an underwritten $9.9B (Sep-Nov) [M/P].
  - A further $20B raise was announced: ~$10B of stock (86.2M shares at $116.00) and $10B of notes [P].
- **Debt, leases, backlog:**
  - Debt was $134.9B at 2026-11-30 vs $129.5B at 2026-05-31 [P].
  - Operating-lease liabilities reached **$42.5B**, x3.2 since 2025-05-31 [M].
  - RPO is $638B and flat since May, so debt/RPO is 0.21 [M].
- **Ratings:**
  - Moody's Baa2 (negative), S&P BBB- (stable), Fitch BBB (stable) ([FWP, 2026-11-02](https://www.sec.gov/Archives/edgar/data/1341439/000119312526443918/d87441dfwp.htm)) [P]. They were unchanged through 2026-12-17, per the repo's daily credit checks ([`outputs/edge/pressure_checks.csv`](../../../outputs/edge/pressure_checks.csv)) [U].
  - The $10B notes priced at coupons from **7.000% (2029) to 8.650% (2046)**. That is high-yield-like pricing for a BBB credit [P].
  - CDS ~356-385bp [U]. Polymarket put "Oracle junk by 2027-06-30" at 0.215 (2026-12-11) [U].

### 2.3 CoreWeave [M]/[P]/[S]

- **Debt and cash:**
  - Debt was **$46.9B** at 2026-09-30, x2.19 in nine months: recourse $41.6B, non-recourse $5.3B. It includes DDTL 4.0/5.0/5.5 at $8.5B, $3.1B and $2.6B; 9.75% 2031 and 9.625% 2032 notes; $8.2B of converts; and €2.0B notes [M].
  - Current debt is $10.6B vs cash of $4.1B (x2.6). Capex/OCF is 4.18 and 9M FCF -$17.9B [M].
- **New facility, 2026-12-14:** DDTL 4.5 closed at $4.347B, SOFR+300, maturing Dec-2032. It is rated Fitch A-, Moody's Baa1, DBRS A(low), with an implied yield of ~7.4%, and funds 59,688 GB300s for Meta at Dalton, GA ([Finviz/PR](https://finviz.com/news/433169/coreweave-closes-43-billion-investment-grade-financing-facility-further-capitalizing-on-the-strength-of-its-contracted-customer-demand)) [P/S].
  - So the Meta-linked GPU loan was **neither pulled nor priced above 8%**. The repo's credit event ev1 did not trigger [I].
- **Corporate credit:** BB-/Ba3/B+, unsecured yields above 16%, CDS ~1,314bp (~2026-11-30; [TheStreet via Yahoo](https://finance.yahoo.com/technology/ai/articles/coreweaves-4-3-billion-loan-013700386.html)) [S].
- **Reading [I]:** contract-backed, investment-grade-rated GPU loans still clear. The corporate risk is priced as distressed. The spread between the two is the market's view of counterparty quality (Meta and Microsoft) vs CoreWeave itself.

### 2.4 Vendor financing and circular deals

- **NVIDIA** (FQ3 release 2026-11-17 [P]; 10-Q filed ~2026-12-09, via [DCK](https://www.datacenterknowledge.com/data-center-chips/nvidia-ai-surge-comes-with-118-billion-in-guarantees) and [24/7 Wall St](https://247wallst.com/investing/2026/12/10/nvidias-10-q-shows-up-to-9-5-billion-of-guarantees-for-its-ai-cloud-partners/) [S]):
  - Guarantees with maximum gross exposure of **$118.0B**: $105.0B for SB Energy's OpenAI-linked Ohio campus, $3.5B for neocloud land/power/shell, $9.5B for power and systems. That is **25.5%** of annualized FQ3 revenue [M].
  - Non-marketable equity securities of $65.5B, **x2.9** since fiscal year-end ($22.3B) [M from P].
  - More than $40B of equity investments in 2026, and neocloud cloud-service commitments of $32B (from $36B).
  - The 10-Q says neoclouds "have experienced, and may continue to experience, delays or changes in planned capital raising". It also says internal controls "should no longer be relied upon" (TechCrunch 2026-12-10) [S].
  - CEO Huang resigned 2026-11-12 and was reinstated ~11-23 (see T2) [S].
- **Nscale/Anthropic:** the 8 GW campus was paused pending financing (2026-12-10) [S]. The repo's PRESSURE.md calls this "the first break".
- **Nebius** finances with converts ($5.75B, Aug), ABS ($775M at SOFR+250, Jul), a Citi secured facility ($3.5B, Oct), its ATM (~$1.0B in Q3), and customer prepayments. Prepayments covered more than 100% of Q3-deal capex, and prepayments plus ABS are expected to cover 75-85% of 2027 capex (2026-11-12) [P].
- **AMD-OpenAI:** the 6 GW deal of 2025-10-06 [P]. Its 2026 delivery and financing status: **not found**.
- **OpenAI:** banks were reported resisting an expansion of its unused revolver (Reuters 2026-12-16, per the repo's check log; not re-found by search) [U].

### 2.5 Credit spreads and private credit

ICE BofA option-adjusted spreads from FRED (repo copy downloaded 2026-12-17; last observation 2026-12-15) [M]:

| Series | 2026-12-15 | 2026-11-27 | Live change | Live range | 2026 high before 11-27 [HI] | Percentile within the 3-year file [HI] |
|---|---|---|---|---|---|---|
| HY OAS | **3.91%** | 3.68% | **+23bp** | 3.48-3.91 | 3.77 (11-25) | 98th |
| BB OAS | 2.41% | 2.19% | +22bp | 2.04-2.41 | 2.29 (11-20) | 98th |
| BBB OAS | 1.28% | 1.22% | +6bp | 1.17-1.28 | 1.24 (11-25) | 93rd |

- HY OAS rose **43bp in 8 sessions** (3.48 on 12-02/03 to 3.91 on 12-15) [LIVE]. It is now above every 2026 reading [HI] but **70bp below the 4.61% line**, which is the 2025-04-07 tariff-shock peak and the file's maximum [HI]. HY OAS has not closed above 4.61 in the live window.
- The widening is in high yield (BB +22bp). BBB has widened only 6bp. The stress sits in leveraged borrowers (neoclouds, miners, private-credit-linked issuers), not yet in investment-grade hyperscaler paper [I].

**Private credit in 2026:**
- **Withdrawal limits:**
  - Apollo Debt Solutions: Q2 requests of 16.8% (~$2.4B) were capped at 5% ([CNBC, 2026-06-23](https://www.cnbc.com/2026/06/23/apollo-private-credit-fund-withdrawals-redemptions.html)) [S, fetched and checked 2026-12-18].
  - BCRED capped at 5% after requests of 10% in Q2 (same article) [S].
  - Cliffwater: Q4 was its fourth straight cap (Bloomberg, 2026-12-03) [U].
  - BCRED Q4 cap of 5% (Reuters via Gulf Times, 2026-12-05) [U].
  - Morgan Stanley North Haven Q1 (Bloomberg, 2026-03-11) [U].
  - KKR FS exceeded its cap (Bloomberg, 2026-10-05) [U].
- **Flows:** in Q2, more than $14.5B was sought and $8.6B returned (Benzinga, 2026-09-04) [U]. Private-wealth credit fundraising fell 49% to $46.5B through October (Stanger via Reuters, 2026-12-05) [U].
- **Repo daily checks, 12-11..12-17 [U]:**
  - No *first-time* gate was found. Cliffwater and BCRED were repeats.
  - OSCF's Q4 tender result was due ~12-21..23.
  - Alceon (Australia) suspended redemptions at two real-estate private-credit funds (AFR, 2026-12-09).
  - Lenders were tightening terms on new deals (CNBC, 12-17).
  - TeraWulf priced $5.25B of notes (12-16).
- **Pulled AI loans in 2026:** none confirmed. The Nscale campus is paused, not pulled.

### 2.6 Financing leg: direction, flip conditions, indicators

**Direction: weakening [I].**
- The cash cushion is gone at the big-4 level.
- Equity issuance (Oracle), debt doubling (CoreWeave, Alphabet, Amazon) and vendor guarantees (NVIDIA) carry the marginal capex.
- HY spreads are widening, though from tight levels.
- The structure is still functioning. Contract-backed loans clear at investment-grade prices (CoreWeave DDTL 4.5) and Oracle sold $10B of notes.

**What would flip it further negative** (the repo's credit events in PRESSURE.md):
- HY OAS closes above 4.61%.
- Oracle is cut to junk at a second agency.
- A CoreWeave or neocloud GPU facility is pulled or priced above 8%.
- A first-time private-credit gate.
- A hyperscaler bond deal is pulled or needs an outsized concession.
- OpenAI's round or revolver fails.

**What would flip it positive:** HY back under ~3.5%, Alphabet or Meta resume buybacks, Oracle's Moody's outlook back to stable, neocloud ABS pricing tighter than SOFR+250.

| Indicator | Next release |
|---|---|
| HY/BB/BBB OAS (FRED) | daily, one-day lag |
| Silicon Data rents (as a collateral value) | daily |
| Private-credit Q4 tender results (OSCF etc.) | ~2026-12-21..23 |
| January investment-grade issuance (hyperscaler deals) | Jan 2027 |
| Big-4 Q4 cash flow, debt and buybacks | 2027-01-27 to 02-04 |
| NVIDIA FQ4 and 10-K (guarantees) | ~02-24, then 10-K |
| CoreWeave Q4 | late Feb / Mar 2027 |
| Oracle FQ3 | ~mid-March 2027 |
| Rating actions | event-driven |

---

## 3. Policy and macro leg

### 3.1 Export controls

- **BIS interim final rule, "Addressing Remote Access to Advanced Semiconductors".** Public inspection 2026-11-16; Federal Register 2026-11-19 ([MoFo, 2026-11-19](https://www.mofo.com/resources/insights/261119-bis-issues-interim-final-rule); Akin; Covington) [S]. It does three things:
  - requires a license for advanced computing items to Brazil, Indonesia, Malaysia, Singapore and Thailand, with an exclusion for US-headquartered firms that report
  - licenses remote access by China/Macau-parented firms above 12M aggregate TPP
  - formally rescinds the AI Diffusion Rule
  - TrendForce cites it in cutting 2027 capex and AI-server growth (2026-12-04) [S].
- **China:** NVIDIA's FQ4 guide assumes no China data-center compute (2026-11-17) [P].
  - Enforcement is active: DOJ subpoenaed NVIDIA as a witness in smuggling probes (early Dec), and the Megaspeed indictment was unsealed on 2026-12-08 [S].
  - **The current status of H20/H200-class sales to China: not found.**
- **Section 232 (semiconductors):** Proclamation 11002 (2026-01-14) put a 25% tariff on a narrow set of advanced chips (e.g. H200, MI325X), effective 2026-01-15. Imports for US data centers are exempt (HTS 9903.79.03) ([EY, 2026-02-09](https://globaltaxnews.ey.com/news/2026-0209-us-section-232-proclamation-imposes-25-percent-tariff-on-certain-semiconductors)) [S]. A Commerce update was due 2026-07-01; its **status was not found**.

### 3.2 CHIPS Act

- 2026 awards are R&D letters of intent and agreements that come with minority, non-voting **equity stakes** [P]:
  - SandboxAQ, $500M, definitive agreement ([NIST, June 2026](https://nist.gov/news-events/news/2026/06/department-commerce-announces-definitive-agreement-sandboxaq-500-million))
  - seven companies, $874M, compute supply chain ([NIST, July 2026](https://nist.gov/news-events/news/2026/07/department-commerce-announces-letters-intent-7-companies-874-million))
  - four companies including Helion, $389M ([NIST, Oct 2026](https://nist.gov/news-events/news/2026/10/department-commerce-announces-letters-intent-4-companies-389-million-rd))
- No December 2026 action was found. The program is a modest, slow tailwind for US supply, not a demand driver [I].

### 3.3 Power and permitting

- **PJM 2028/29 capacity auction** (2026-07-14): cleared at the **$325/MW-day cap**, 138,318 MW, **6,831 MW short** of the reliability requirement ([PJM](https://insidelines.pjm.com/pjm-capacity-auction-procures-138318-mw-of-generation-resources-as-work-continues-to-address-growing-electricity-demand/)) [P].
  - The 2029/30 auction ran under the same $175-325 collar and closed ~2026-12-15. Its reliability requirement is 158,712 MW ([APPA](https://www.publicpower.org/periodical/article/pjm-capacity-auction-procures-138318-mw-generation-resources-capacity-price-comes-cap-325); [PJM parameters](https://www.pjm.com/-/media/DotCom/markets-ops/rpm/rpm-auction-info/2029-2030/2029-2030-planning-period-parameters-for-base-residual-auction-report.pdf)) [P/S].
  - **Results: not found.**
- **Post-midterm (2026-11-03) state actions** [S]:
  - New York: a pause of up to a year on projects of 50 MW or more.
  - Michigan: the governor-elect pledged a moratorium.
  - Georgia and Ohio: conditional pauses were pledged.
  - Forbes (2026-11-24): 41% of planned data-center capacity (159 GW, 88 GW of it in Texas) sits in states with potential pauses.
  - The AP tied part of the 2026-11-05 selloff to that risk (session notes; S&P Global page blocked) [U].
- **Delivery slippage is already visible** [P]:
  - Microsoft: delayed third-party capacity (Q1 FY27).
  - Nebius: colocation sites shifted to 1H27; the New Jersey site waits for permanent power.
  - TrendForce models construction delays in 2H27.

### 3.4 Rates and the Fed

- **FOMC, 2026-12-09:** +25bp to **4.00-4.25%**, vote 12-0. "Inflation remains elevated." There was no explicit forward guidance ([statement](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm)) [P]. This was the second hike of 2026, after September [U for the September date].
- **SEP medians** ([table](https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20261209.htm)) [P]:
  - Fed funds: 4.1% (end-2026), **4.6% (end-2027)**, 4.1% (end-2028), 3.4% (longer run).
  - PCE: 3.7% (2026), 2.4% (2027). Core PCE: 3.3%, 2.7%. GDP: 2.9%, 2.5%.
  - The 2027 median is **+47.5bp above the current midpoint, about 1.9 hikes** [M].
- **CPI, November** (BLS, 2026-12-10): 3.7% y/y [P]; core 2.9% [S]. The real policy rate is ~+0.4pp on headline and ~+1.2pp on core [M].
- **Treasury par curve** ([Treasury CSV](https://home.treasury.gov/), fetched 2026-12-18) [M]:

  | Tenor | 12-17 | 1-day change | Live change since 11-27 | 2026 range to 11-27 [HI] |
  |---|---|---|---|---|
  | 3-month | 4.40 | | +5bp | |
  | 2-year | **4.81** | +10bp | **+12bp** | 3.38 (02-27) to 4.92 (09-28) |
  | 10-year | 4.99 | | +5bp | |
  | 30-year | **5.38** | +8bp | +5bp | 4.64 (02-27) to 5.67 (10-07) |

  - 2s30s is +57bp and 2s10s +18bp.
  - The 3-month bill is 27.5bp above the Fed midpoint, consistent with a January hike being priced [M/I].
- **Market pricing and macro leads [U]:** prediction markets put a January hike at ~66-70% (2026-12-11). The Chair is Kevin Warsh. Energy shock: Brent ~$90.

### 3.5 Policy/macro leg: direction, flip conditions, indicators

**Direction: weakening [I].**
- The Fed is tightening into 3.7% inflation.
- Long yields sit near 5.4% after 5.67% in October [HI].
- The export rule removes a 2027 demand channel.
- Power is the binding physical constraint, and the political mood on data centers turned after the midterms.
- Offsets: the tariff exempts US data centers, and federal policy remains pro-build (CHIPS equity awards).

**What would flip it:**
- Positive: a pause signal at the 01-26/27 FOMC or a soft CPI on 01-13, 30y below 5% sustained, broad SE-Asia licensing, PJM 2029/30 clearing below the cap, moratoria failing in big states.
- Negative: 30y above 5.67%, two hikes with hawkish guidance, an HBM/networking export rule, the 232 tariff widened to data-center imports, moratoria enacted in Texas or Virginia.

| Indicator | Next release |
|---|---|
| PCE (November) | 2026-12-23 [U] |
| Jobs (December) | 2027-01-08 [U] |
| CPI (December) | 2027-01-13 [S] |
| FOMC | 2027-01-26/27 [U] |
| Treasury refunding | 2027-02-03 [U] |
| PJM 2029/30 auction results | date not found |
| Commerce 232 update; BIS license practice | event-driven |

---

## 4. Leading-indicator calendar (all three legs)

| Date (ET) | Event | Leg |
|---|---|---|
| daily | HY/BB/BBB OAS (FRED); Silicon Data GPU rents; Treasury par curve | financing, demand, macro |
| ~2026-12-21 | Korea exports, Dec 1-20 | demand |
| ~2026-12-21..23 | Private-credit Q4 tender results (OSCF and others) | financing |
| 2026-12-23 | PCE (November) [U] | macro |
| 2026-12-31 | DRAMeXchange/TrendForce month-end contract fixings | demand |
| 2027-01-01 | Korea exports, full December | demand |
| 2027-01-08 | US jobs (December) [U] | macro |
| ~2027-01-08..11 | TSMC December revenue | demand |
| 2027-01-13 | CPI (December) | macro |
| 2027-01-14 | TSMC Q4 and 2027 capex (tentative) | demand |
| 2027-01-21 | Intel Q4 (tentative) | demand |
| 2027-01-26/27 | FOMC | macro |
| 2027-01-27 | ASML (am, verified); Microsoft, Meta, IBM, Celestica, Lam (pm, tentative) | demand, financing |
| 2027-01-28 | Apple, KLA (tentative) | demand |
| 2027-02-02 | AMD (tentative) | demand |
| 2027-02-03 | Alphabet (tentative); Treasury refunding [U] | demand, financing, macro |
| 2027-02-04 | Amazon (tentative) | demand, financing |
| 2027-02-11 | Arista, Nebius (tentative) | demand, financing |
| ~2027-02-24 | NVIDIA FQ4 FY27 (tentative) | demand, financing |
| late Feb-Mar 2027 | CoreWeave Q4; Broadcom (03-03); Oracle FQ3 (~mid-March) | all |

The report dates come from the Robinhood `get_earnings_calendar`, queried 2026-12-18. Unverified dates are tentative.

---

## 5. What the three legs mean for policy F and take-profit y [I]

The rules for buying, sizing and leverage are being fitted in the pre-registered study. Nothing here is a backtest, and nothing here estimates any fund's return. This section only says which way each leg pushes the inputs of the growth formula. For a daily-reset L-times fund:

g_L = r + L(mu - r) - L^2 sigma^2/2 - (L-1)s - ER

So L beats 1x only if mu - r > (L+1) sigma^2/2 + s + ER/(L-1). The Kelly leverage is L* = (mu - r - s)/sigma^2.

The table below is algebra on **assumed** inputs from the script: s = 1.0% financing spread, ER = 0.95%, and r = 4.40% (the 3-month bill on 12-17).

| L | Assumed sigma | Required mu - r to beat 1x | Required nominal mu |
|---|---|---|---|
| 2 | 0.20 (index-like) | 8.0% | 12.3% |
| 2 | 0.35 | 20.3% | 24.7% |
| 2 | 0.50 (single AI name) | 39.5% | 43.9% |
| 2 | 0.65 | 65.3% | 69.7% |
| 3 | 0.20 | 9.5% | 13.9% |
| 3 | 0.35 | 26.0% | 30.4% |

**Kelly leverage at s = 1%:**
- With sigma = 0.50 and mu - r = 10% / 20%, L* = **0.36 / 0.76**.
- With sigma = 0.20 and the same excess returns, L* = **2.25 / 4.75**.

**How the legs map to F:**
1. **Demand leg (strong level): supports being long the theme.** It does not, by itself, support L > 1 on single names. For 2x single-stock funds, the volatility term dominates any plausible mu. The repo's lesson of 4.2%/yr vs 28.4%/yr in 2022-25 [HI] is consistent with this algebra.
2. **Financing leg (weakening): the regime switch to watch.** A financing-led slowdown would raise sigma and s together and lower mu, all at once. The first observable signs are HY OAS toward 4.61, a failed deal, or January guides below ~+40%. A sensible F gate is: no new leverage while HY OAS is above its prior-2026 high (3.77) *and* rising. It currently is: 3.91 on 12-15. This is a suggestion for the pre-registration, not a tested rule.
3. **Policy/macro leg (weakening): raises r and probably s.** r enters g_L - g_1 only through mu - r. If equity mu does not rise with r, each 25bp hike trims (L-1) x 0.25pp from the leveraged fund's edge, before any effect on sigma.
4. **Take-profit y:** this track adds one input. The scheduled catalysts (01-27 to 02-04 capex guides, 02-24 NVIDIA) are the dates when the demand-financing gap is repriced. A take-profit level is more likely to be hit, or a drawdown to start, around them. Whether that improves y is an empirical question for the pre-registered study.

---

## 6. Extending the universe (monitoring, with reasons)

The suggested names (CRDO, MRVL, AVGO, ALAB, CLS, NVDA, TSM, MU) are **already** in `src/fearsignal/universe.py` (compute, foundry_memory, systems). T2 covers their place in the optics/networking leg. For the three legs here I propose the additions below. They are mostly **gauges**, not spray candidates. I have not edited `universe.py`.

| Proposed name | Group | Why (dated evidence) |
|---|---|---|
| ANT (Anthropic) | `ai_labs` (new) | The cleanest listed read on AI demand: run-rate ~$81B, x9 in 10 months; $900.9B of compute commitments (S-1/A, via Silicon Data 2026-12-09). Listed 2026-11-19. The repo's ANT study already tracks it and its 2x funds. |
| OWL (Blue Owl) | `financing_watch` (new) | 80% equity holder of Meta's Hyperion SPV; private-credit gates are the financing leg's early warning. |
| APO, BX | `financing_watch` | Apollo Debt Solutions capped Q2 redemptions at 5% vs 16.8% requested; BCRED capped (CNBC 2026-06-23). |
| SoftBank (9984.T / SFTBY) | `financing_watch` | OpenAI/Stargate funder. SB Energy's Ohio campus carries NVIDIA guarantees of $105B (NVDA 10-Q, ~12-09). |
| WULF, IREN, CIFR | `datacenter_cloud` (extend) | Former miners turned AI hosts, financed with high-yield notes (TeraWulf $5.25B notes, 2026-12-16 [U]). They are the most leveraged end of the financing chain. |
| Samsung (005930.KS), SK hynix (000660.KS) | `foundry_memory` (foreign comparables) | Korea's chip exports (+264.9% in November [U]) are the earliest monthly demand print. Micron's FQ1 beat (12-17) shows memory pricing power. |
| ORCL, CRWV, NBIS (already in) | also tag `financing_watch` | Oracle: FCF -$29.8B, funded with equity. CoreWeave: debt x2.2. Nebius: capex 3.4x 2027 revenue. They are the first places a financing break would show. |

---

## 7. Gaps (not closed)

1. **Amazon's 2026 capex guide:** primary text not seen. "~$220B" is secondary and, taken literally, implies an implausible Q4 drop (-37% q/q).
2. **2027 company guides:** none exist yet; they are due 2027-01-27 to 02-04. A calendar-2027 figure for Microsoft was not found.
3. **CoreWeave guides:** the 2026 capex guide ($37-39B) is from repo notes, not re-fetched. Its 2027 guide was not found. Lambda's capex and financing were not found. xAI's H2-2026 capex was not found.
4. **Sovereign buyers:** 2026 status of Humain, G42/Stargate UAE and other sovereign programs not found.
5. **OpenAI/Stargate:** December status of Abilene not found. The Lordstown withdrawal comes only from an aggregator citing the WSJ. AMD-OpenAI MI450 delivery status not found.
6. **AI revenue detail:** Azure AI revenue in dollars, Microsoft's AI run-rate, and Google's AI-only revenue were not found. Token data exists only for Google; OpenAI and Microsoft token volumes were not found.
7. **Spread data:** HY OAS for 12-16 and 12-17 not seen. Direct FRED downloads failed from this session (HTTP/2 errors), so the repo copy through 12-15 was used.
8. **Repo-log items:** the Reuters (12-16, OpenAI revolver) and CNBC (12-17, lender tightening) stories appear only in the repo's check log; search did not find them. Several private-credit gate items are [U].
9. **Policy items:** PJM 2029/30 auction results not found. December 2026 CHIPS actions not found. The status of the Section 232 semiconductor update (due 2026-07-01) and of H20/H200 sales to China not found.
10. **Bond totals:** no primary full-year 2026 tally of hyperscaler/AI bond issuance; only secondary aggregations ($225B by mid-year; ~$599B of global AI debt YTD).
11. **GPU rent history:** the index pages hold only 30 days. Year-on-year figures come from Silicon Data's blog (secondary); the Ornn index (H100 $2.90, B200 $8.62 on 12-09) is [U].
12. **Macro leads:** the September 2026 hike date, Chair Warsh, prediction-market odds, Brent ~$90, and the PCE, jobs and refunding dates are from repo notes [U]. The Fed statement, SEP and the November CPI headline were verified.
13. **Like-for-like capex:** company definitions differ (gross vs net, finance leases), so the big-4 sum is a cash-PP&E sum. Microsoft's company-reported Q1 FY27 capex ($45.2B including $7.4B of finance leases) differs from the XBRL-derived $44.6B.

---

## 8. Sources

**SEC filings** (XBRL facts via Robinhood `get_sec_filing_facts`, 2026-12-17/18):

| Company | Filing (accession, filed) |
|---|---|
| Alphabet | 10-K 0001652044-26-000018 (2026-02-04); 10-Q 0001652044-26-000084 (2026-10-28) |
| Meta | 10-K 0001628280-26-003942 (2026-01-28); 10-Q 0001628280-26-066773 (2026-10-21) |
| Amazon | 10-K 0001018724-26-000004 (2026-02-05); 10-Q 0001018724-26-000040 (2026-10-29) |
| Microsoft | 10-Q 0001193125-26-027207 (2026-01-28); 10-K 0001193125-26-323660 (2026-07-29); 10-Q 0001193125-26-436133 (2026-10-28) |
| Oracle | 10-K 0001193125-26-277521 (2026-06-22); 10-Q 0001193125-26-497485 (2026-12-15); FWP 0001193125-26-443918 (2026-11-02) |
| CoreWeave | 10-K 0001769628-26-000104 (2026-03-02); 10-Q 0001769628-26-000465 (2026-11-12) |
| Apple | 10-K 0000320193-26-000026 (2026-11-03) |
| Nebius | 6-K ex99.2, Q3 letter (2026-11-12) |

**Company releases and calls:**
- Microsoft FY27 Q1 (2026-10-28)
- Alphabet Q3 call (2026-10-28) and CEO letter (2026-10-28)
- Meta Q3-2026 prepared remarks
- Oracle FQ2 FY27 (2026-12-14)
- NVIDIA FQ3 FY27 (2026-11-17)
- Micron FQ1 FY27 (2026-12-17, via CNBC/StockTitan)
- CoreWeave DDTL 4.5 (2026-12-14)

**Government:**
- Federal Reserve statement and SEP (2026-12-09)
- BLS CPI (2026-12-10)
- US Treasury par yield curve (2026, through 12-17)
- FRED ICE BofA OAS (through 12-15)
- NIST CHIPS releases (Jun, Jul, Oct 2026)
- PJM 2028/29 auction release (2026-07-14) and 2029/30 parameters
- BIS rule (via MoFo, 2026-11-19)
- Section 232 Proclamation 11002 (via EY, 2026-02-09)

**Trackers and analysts:**
- TrendForce (2026-12-04)
- Silicon Data index pages (2026-12-17) and blog (2026-12-09)
- TIKR (2026-11-30, 2026-12-12)
- Sequoia (2024-06-20)
- Epoch AI (Apr 2026)
- PitchBook/Morningstar (Aug 2026)

**News:**
- WSJ via Yahoo Finance (2026-12-05)
- TechCrunch (2026-12-10)
- Data Center Knowledge and 24/7 Wall St (~2026-12-09/10)
- Fortune (2026-07-31)
- Crypto Briefing (2026-11-28)
- IFR (Aug 2026)
- CNBC (2026-06-23)
- The Next Web and Constellation Research (2026-10-29/30)
- Finviz/PR and TheStreet via Yahoo (CoreWeave)
- Baxtel (Dec 2026)
- The National and Commerce (2025-11-19/20)

Links are inline above.

**Repo files read:**
- `research/fy/thesis/T1_legs.md`, `T2_optics.md`
- `research/edge/PRESSURE.md`
- `outputs/edge/pressure_checks.csv`
- `research/fy/docs/LEARNED.md`
- `src/fearsignal/universe.py`
