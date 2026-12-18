# T1: the leg map and the flows

Track T1 of the AI-thesis work: which part of the AI-infrastructure stack led, and when, from 2023 to 2026, and whether optics is now the leg "seeing higher inflows, like networking" (the owner's tip of 2026-12-17 23:40 ET).

Written 2026-12-18, 00:10-01:00 ET.
- **Prices:** Yahoo daily bars through the **2026-12-16** close. Official **2026-12-17** closes come from Robinhood, for 40 US names only (section 4.3).
- **Sources:** dated up to 2026-12-17.
- **Code:** [`research/fy/code/thesis_flows.py`](../code/thesis_flows.py).
- **Results:** `research/fy/results/thesis_flows_*.csv`.

**Hygiene.**
- No return of any leveraged fund and no return of any trading rule is computed anywhere in this track.
- Every number built from prices between 2019-01-02 and 2026-11-27 is marked **[HI]** (holdout-informed). Each CSV row carries `holdout_informed`.
- The live window is marked **[LIVE]**. It runs from the 2026-11-27 close onward, so it contains only post-holdout returns. Under the strict rule its rows still carry `holdout_informed=True`, because the 11-27 base close is the last holdout day. `post_holdout_returns_only=True` marks them as live.
- The 1997-2003 analog is clean. Fundamentals (revenue, guidance, capex, shares of spend) are not prices and are preferred evidence.

**Sources.** Each sourced figure is tagged:
- **[P] primary:** a filing, a company release, or the tracker's own page
- **[S] secondary:** news coverage of one of those
- **[U] unverified:** the page was blocked, or the figure is ambiguous

---

## 0. The answer in brief

1. **Leg map.** Price leadership rotated through every layer of the stack: accelerators (2023), networking and power (2023-H2 to 2024), and optics (first in 2024-Q3). Then came networking silicon (2024-Q4), memory (2025-Q1), and neoclouds (2025-Q2). **Optics led for three straight quarters, 2025-Q3 to 2026-Q1.** Memory took over in 2026-Q2, software and platforms in 2026-Q3, and **networking switching (ANET, CSCO) leads 2026-Q4 and the live window** [HI/LIVE].
2. **The tip in the spending sense (a): supported.** The share of AI capex going to networking and optics is rising on every measure found:
   - TrendForce: AI networking and interconnect grows from $37.9B (2024) to $279.8B (2027), about 18.7% of the nine largest clouds' 2027 capex.
   - TrendForce: the scale-up share of AI networking grows from 11% (2024) to 24% (2027).
   - LightCounting: optics was 2.7% of top-5 cloud capex in 2025, 3.1% in 2026, and 4.1% by 2031.
   - The optics and networking suppliers guide the fastest sequential growth in the stack (next quarter vs this one): Lumentum +26.7%, Marvell +23.6%, Credo +20.3%. NVIDIA guides +12.3% and Micron +6.9%.
   - But LightCounting calls 2026 the *peak growth year*: Ethernet optics +120% in 2026, then +76% in 2027.
3. **The tip in the investor-flow sense (b): only partly supported.**
   - *Supporting:* optics is the #1 leg over 1 month (+0.213 log vs SMH [HI]). Its US majors are strong in the live window: LITE +0.221, FN +0.179, COHR +0.164 vs SMH [LIVE]. On the 12-17 rally, US optics leads the US-only leg medians (+0.183 vs SMH, 11-27 to 12-17 [LIVE]).
   - *Against:* this is a rebound inside a broken leg.
     - The optics median is 61.8% below its 52-week high, with 0 of 8 names above the 200-day average [HI].
     - Volume is below its own 50-day average (0.79x).
     - The China optics names lag in the live window (Innolight -0.136, Eoptolink -0.118).
     - Short interest rose in November.
   - *Strongest leg on investor-flow measures:* networking switching. It is the only leg positive vs SMH on all 8 windows, the only hardware leg with names within 10% of their 52-week highs (2 of 4; one software and one neocloud name also are), and its volume is above average with up-volume dominant.
4. **Exhaustion vs acceleration.** The *spending* signs still point to acceleration into 2027:
   - order books: COHR "2027 basically completely booked out"; ANET AI revenue doubling in 2027
   - the CPO/scale-up ramp
   - 2027 capex of more than $1.5T

   The *investor-flow* and *cycle* signs point to a leg past its peak:
   - LightCounting's "peak of this super-cycle"
   - capacity races (COHR capex about 33% of revenue)
   - an all-stock mega-merger near the top (Marvell-Lumentum, $115B EV, 2.8x JDSU-SDL in 2000)
   - 56% of fund managers expecting a hyperscaler capex cut within 6 months
5. **What follows.**
   - **2000 analog (clean data):** optics and fiber were the *last* hardware leg to peak. GLW peaked 2000-09-01 and CIEN 2000-10-20, 6-7 months after the Nasdaq top. Late software (ORCL, ADBE) and carriers peaked about the same time. Optics then fell the most (-98% to -99%). Carrier capex fell 28% in 2001 and 20% in 2002.
   - **This cycle [HI]:** memory and optics again peaked around the semiconductor index top (June 2026), and leadership then moved to software, platforms and switching.
   - **Spending roadmaps:** the next networking sub-leg is scale-up and co-packaged optics in 2027-28. It moves value from pluggable modules into switch silicon. That favours switching and SerDes silicon (AVGO, NVDA, MRVL, ANET) over module makers.

---

## 1. The legs

Each ticker belongs to **one** primary leg for the basket arithmetic. Secondary exposure is noted. The full table is `thesis_flows_members.csv` (88 names; `in_repo_universe` shows overlap with `src/fearsignal/universe.py`, which this track reads but does not edit).

| Leg | Sub-legs and members (primary) | Why it is a separate leg |
|---|---|---|
| accelerators | GPU: NVDA, AMD; custom ASIC: AVGO, Alchip 3661.TW, GUC 3443.TW; IP: ARM | the first leg of the build-out (2023); compute is the largest line of cluster cost |
| memory | DRAM/HBM: MU, SK hynix 000660.KS, Samsung 005930.KS; NAND/HDD: SNDK, WDC, STX, Kioxia 285A.T | HBM supply limited accelerator output 2024-26; the leg peaked with the semis index in June 2026 |
| networking_switch | ANET, CSCO, CLS (white-box switch ODM), Accton 2345.TW | scale-out Ethernet switching (NVIDIA Spectrum-X sits inside NVDA) |
| networking_silicon | MRVL (SerDes/DSP + custom), CRDO (AECs/DSPs), ALAB (retimers/fabric), MTSI, SMTC | the electrical side of the interconnect: SerDes, DSPs, retimers, drivers |
| optics | LITE, COHR, FN, AAOI, Innolight 300308.SZ, Eoptolink 300502.SZ, TFC 300394.SZ, AXTI | lasers, transceivers and their inputs (InP substrates) |
| optics_coherent_dci | CIEN, NOK (owns Infinera) | coherent optics, data-centre interconnect between sites |
| fiber_connectivity | GLW, APH, Fujikura 5803.T, Furukawa 5801.T, Sumitomo Electric 5802.T | fiber, cable and connectors |
| servers_odm | SMCI, DELL, HPE, JBL, FLEX, Hon Hai 2317.TW, Quanta 2382.TW, Wiwynn 6669.TW | rack assembly |
| power_cooling | VRT, ETN, GEV, PWR, NVT, MOD, CEG, VST, TLN, NRG, BE, POWL, EME, FIX, STRL | power, grid, cooling and construction |
| neocloud_dc | CRWV, NBIS, APLD, EQIX, DLR, IREN, CIFR, ORCL | GPU clouds and data-centre landlords |
| foundry_semicap | TSM, ASML, AMAT, LRCX, KLAC, AMKR | wafers and advanced packaging (CoWoS) |
| hyperscalers | MSFT, GOOGL, AMZN, META | the buyers (capex), and AI platforms |
| software | PLTR, NOW, CRM, ADBE, SNOW, DDOG, MDB, NET, CRWD, WDAY | the users of the capacity |

**Extensions to the repo universe, and why** (all in the members table, `note` column):

| Names | Reason |
|---|---|
| **Innolight, Eoptolink, TFC** | They are the largest AI transceiver vendors. Cignal AI names Innolight the leader ([Cignal AI, 2026-06-18](https://cignal.ai/2026/06/datacom-optical-component-revenue-doubles-to-7-7-billion-in-1q26/) [P]). Chinese vendors hold about 56-67% of the market ([Chip Dispatch](https://chipdispatch.com/articles/56-67-of-optical-transceivers-are-chinese-made-fcc-may-restrict-them) [S]). A US-only optics leg would miss most of the volume. |
| **AXTI** | It supplies the indium-phosphide substrates behind the lasers. |
| **Fujikura, Furukawa, Sumitomo Electric** | These are the fiber and cable plays for AI data centres. |
| **Accton** | It is the white-box switch ODM. |
| **Alchip, GUC** | They are custom-ASIC design houses. |
| **Hon Hai, Quanta, Wiwynn** | They are the AI rack ODMs. |
| **Kioxia** | It is a NAND peer of SNDK. |
| **NOK** | It owns Infinera, so it is a coherent-optics name. |
| **IREN, CIFR** | They are former miners now selling AI capacity. |
| **CRDO, MRVL, AVGO, ALAB, CLS, NVDA, TSM, MU** | These were already in the repo universe. Here they are re-grouped by what they sell to the cluster. |

Limits of the classification:
- AVGO is booked as an accelerator because about 75% of its AI revenue is XPUs ([CNBC, 2026-12-09](https://www.cnbc.com/2026/12/09/broadcom-avgo-q4-2026-earnings-report.html) [S]), but it is also the largest switch-silicon vendor.
- NVDA's networking is inside NVDA.
- LITE has traded on MRVL's price since the 2026-11-02 merger agreement (section 5.2).

---

## 2. The leg map, 2023-2026 (price leadership) [HI]

The measure is the sum, over each calendar quarter, of the monthly median of (member log return minus SMH log return), by leg (`thesis_flows_leader_quarterly.csv`; the monthly series is in `thesis_flows_leader_monthly.csv`). The numbers are measured; calling a leg "the leader" is shorthand for this ranking. The quarter 2026-Q4 runs to 2026-12-16.

| Quarter | #1 leg (rel. SMH, log) | #2 | #3 | Optics rank (of 13) | Networking-switch rank |
|---|---|---|---|---|---|
| 2023-Q1 | accelerators (+0.165) | neocloud_dc | hyperscalers | 4 | 6 |
| 2023-Q2 | accelerators (+0.173) | optics | servers_odm | 2 | 11 |
| 2023-Q3 | networking_switch (+0.242) | power_cooling | memory | 13 | 1 |
| 2023-Q4 | accelerators (+0.090) | neocloud_dc | software | 11 | 8 |
| 2024-Q1 | power_cooling (+0.130) | servers_odm | optics | 3 | 9 |
| 2024-Q2 | foundry_semicap (+0.029) | memory | networking_switch | 10 | 3 |
| 2024-Q3 | **optics** (+0.260) | optics_coherent_dci | power_cooling | 1 | 7 |
| 2024-Q4 | networking_silicon (+0.552) | networking_switch | software | 11 | 2 |
| 2025-Q1 | memory (+0.191) | optics_coherent_dci | foundry_semicap | 10 | 9 |
| 2025-Q2 | neocloud_dc (+0.412) | **optics** | networking_silicon | 2 | 5 |
| 2025-Q3 | **optics** (+0.385) | neocloud_dc | networking_silicon | 1 | 6 |
| 2025-Q4 | **optics** (+0.363) | memory | optics_coherent_dci | 1 | 6 |
| 2026-Q1 | **optics** (+0.345) | fiber_connectivity | optics_coherent_dci | 1 | 10 |
| 2026-Q2 | memory (+0.557) | networking_silicon | servers_odm | 8 | 10 |
| 2026-Q3 | software (+0.379) | hyperscalers | servers_odm | **13 (last)** | 5 |
| 2026-Q4 (to 12-16) | **networking_switch** (+0.234) | hyperscalers | power_cooling | 10 | 1 |

What the map says:
- The optics leg (transceivers and lasers) was the dominant *price* leg from 2025-Q2 to 2026-Q1. Its relative line vs SMH peaked on **2026-04-20**, and vs QQQ on **2026-05-13** (`thesis_flows_stage.csv`).
- Absolute 52-week highs:
  - optics names topped from 2026-05-13 (AAOI) to 2026-06-25 (Eoptolink); LITE topped late, on 2026-10-06
  - SMH topped 2026-06-22
  - memory topped between 2026-06-02 (Samsung) and 2026-06-25 (MU, SNDK)
  - NVDA, QQQ and SPY topped 2026-10-06
- Since 2026-04 the optics leg has ranked 8th, then 13th (last), then 10th.

Dated price episodes from news, for reference (all [HI], all [S]):
- **2026-05-13:** all four US optics names were up more than 100% year to date, AAOI +440% ([Invezz via TradingView](https://www.tradingview.com/news/invezz:9e4350190094b:0-coherent-lumentum-stocks-continues-surge-how-high-can-the-ai-trade-go/)).
- **2026-06-23:** "has an optics valuation reckoning begun": AAOI -13%, COHR -9%, LITE -8% vs SMH -6%. Valuations: LITE P/E 146x, COHR P/E 189x ([24/7 Wall St, 2026-06-23](https://247wallst.com/investing/2026/06/23/applied-optoelectronics-plunges-13-coherent-drops-9-lumentum-falls-8-has-an-optics-valuation-reckoning-begun/)). The same day memory sold off with a KOSPI circuit breaker ([Yahoo, 2026-06-23](https://finance.yahoo.com/markets/stocks/articles/sk-hynix-micron-sink-6-145855269.html)).
- **2026-07-02:** AAOI -17%, COHR -10%, LITE -10%, a "valuation-driven, sector-wide reset" ([Yahoo, 2026-07-02](https://finance.yahoo.com/markets/stocks/articles/applied-optoelectronics-plunges-17-coherent-173411730.html)).
- **2026-11-12 to 11-23:** NVIDIA's CEO resigned and was reinstated 11 days later ([Euronews, 2026-11-23](https://www.euronews.com/video/2026/11/23/nvidia-reinstates-jensen-huang-as-ceo-11-days-after-he-resigned)). NVDA fell 12% on a reported SEC accounting probe ([Yahoo, 2026-11-20](https://finance.yahoo.com/markets/article/nvidia-amd-and-broadcom-lead-chip-stocks-lower-133658985.html)).

---

## 3. Test (a): spending flows. Is a rising share of AI capex going to networking and optics?

### 3.1 Networking and optics as a share of cluster cost or capex

The answer depends heavily on the denominator. All figures in the table are measured or transcribed; the ratios were computed in `thesis_flows_sourced.csv`.

| Measure | 2024-25 | 2026 | 2027+ | Source (date) |
|---|---|---|---|---|
| Optics sold to top-5 clouds, as % of their capex | 2.7% (2025) | 3.1% | 4.1% (2031) | LightCounting via [Lightwave, 2026-03-10](https://www.lightwaveonline.com/home/article/55362899/ai-scale-up-raises-the-stakes-for-transceivers-and-cpo-adoption) [S] |
| AI networking & interconnect revenue | $37.9B (2024) | n/a | $279.8B (2027); CAGR 94.7%/yr (reported 95%) | [TrendForce, 2026-11-02](https://www.trendforce.com/presscenter/news/20261102-13291.html) [P] |
| Same, / capex of the 9 largest clouds | n/a | n/a | **18.7%** of more than $1.5T (2027; an upper bound, since capex is given as a lower bound) | computed with [TrendForce, 2026-10-14](https://www.trendforce.com/presscenter/news/20261014-13269.html) [P]. TrendForce's own bulletin says 18% ([2026-10-15](https://www.trendforce.com/research/download/RP261015UU) [U]: search snippet) |
| Scale-up share of AI networking revenue | 11% (2024) | n/a | 24% (2027) | TrendForce 2026-11-02 [P] |
| AI switches / 9-cloud capex | n/a | n/a | 7.0% (2027) | computed: $105B / $1.5T |
| Pluggable transceivers / 9-cloud capex | n/a | n/a | 5.6% (2027) | computed: $84.1B / $1.5T |
| NVIDIA networking / NVIDIA data-centre revenue | 16.0% (quarter to Oct-2025: $8.2B / $51.2B) | at least 19.5% (quarter to Oct-2026: more than $21B / $107.6B) | n/a | [Fool transcript, 2025-11-19](https://www.fool.com/earnings/call-transcripts/2025/11/19/nvidia-nvda-q3-2026-earnings-call-transcript/) [S]; the 2026 numerator is [U] (see note) |
| Networking share of the cost of a GW AI build-out (incl. facility) | n/a | about 5% | n/a | Arista CFO via [MarketBeat, 2026-12-07](https://www.marketbeat.com/instant-alerts/event-arista-networks-sees-ai-revenue-doubling-to-7-billion-in-2027-2026-12-07/) [S] |

Notes on the NVIDIA row:
- The 2026 numerator ("more than $21B") comes from call coverage ([Next Platform, 2026-11-18](https://www.nextplatform.com/compute/2026-11-18/nvidia-breaks-revenue-and-profit-records-and-will-keep-doing-it/5310669), paywalled; [SDxCentral, 2026-11-19](https://www.sdxcentral.com/news/colette-kress-keeps-nvidia-rolling-in-the-deep-networking-waters-without-jensen/), whose text attaches "$21 billion" ambiguously).
- The [CFO commentary](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000088/q3fy27cfocommentary.htm) and the supplemental exhibit (SEC, 2026-11-17) give no networking split. They give only data-centre revenue of $107.6B, +110% YoY and +21% QoQ.

**Measured:** every series that has two dates rises:
- LightCounting 2.7% to 3.1%, a relative rise of 14.8%
- TrendForce scale-up share 11% to 24%
- NVIDIA networking share 16.0% to at least 19.5% [U]

**Inferred:** networking and optics take a growing slice of a capex pool that is itself growing fast:
- Dell'Oro: data-centre capex +95% YoY in 3Q26 ([EconoTimes, 2026-12-10](https://econotimes.com/Dell-Oro-Says-Global-Data-Center-Capex-Rose-95-in-3Q-2026-1785218) [S])
- TrendForce: 9-cloud capex $957B in 2026 (+106%), and more than $1.5T in 2027 (+60%)

The figures range from about 5% (whole-site cost, ANET) to about 19% (AI networking value / cloud capex). They are not contradictory: they use different numerators and denominators.

### 3.2 Units and revenue: 800G, 1.6T, 3.2T, and optical TAM

| Item | Value | Source (date) |
|---|---|---|
| Ethernet optical transceiver sales growth | 2024 roughly doubled; 2025 about +90%; **2026 +120% (peak)**; **2027 +76%** ("Soft Landing", which assumes +50% capex in 2027); about +20% by 2031 | LightCounting via [Lightwave, 2026-10-08](https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026) [S] |
| LightCounting September 2026 newsletter title | "We Must Be at the Peak of This Super-cycle" | [lightcounting.com](https://www.lightcounting.com/newsletter/en/september-2026-ethernet-optics-372) (title only; page 403) [U] |
| Datacom optical component revenue, 1Q26 | $7.7B, more than doubled YoY; 400G+ modules +145%; about 20M modules in the quarter | [Cignal AI, 2026-06-18](https://cignal.ai/2026/06/datacom-optical-component-revenue-doubles-to-7-7-billion-in-1q26/) [P] |
| 1.6T modules, 2026 | more than 10M units | Cignal AI 2026-06-18 [P] |
| Pluggable transceiver revenue | about $47.8B in 2026 (implied: $84.1B / 1.76) → **$84.1B in 2027 (+76%)**; 1.6T about 56% of it (about $47.1B) | TrendForce 2026-11-02 [P]; the 2026 figure and the 1.6T dollars are computed |
| AI back-end switch spending, 2026-2030 | approaching $1T cumulative | [Dell'Oro, 2026-07](https://www.delloro.com/newsroom/ai-back-end-switch-sales-to-approach-1-trillion-over-the-next-five-years/) [P] |
| 3.2T forecasts | **not found** | n/a |
| Yole optical-component TAM | **not found** | n/a |

### 3.3 Company results and guides by leg

All growth rates are reported, except the "guided QoQ" column, which is computed as next-quarter guide midpoint / last quarter.

| Leg | Company, latest quarter | YoY growth | Guided QoQ | Source (date) |
|---|---|---|---|---|
| memory | Micron FQ1-27 revenue $63.61B | **+366%** | +6.9% (FQ2 guide $68.0B) | [press release, 2026-12-17](https://www.stocktitan.net/news/MU/micron-technology-inc-reports-record-results-for-the-first-quarter-qjlfmydl3gzl.html) [P] |
| accelerators | Broadcom AI revenue $22.3B (63% of revenue) | +245% | +16.6% (Q1 AI guide $26B); FY27 AI guide $125B, raised from $115B | [CNBC, 2026-12-09](https://www.cnbc.com/2026/12/09/broadcom-avgo-q4-2026-earnings-report.html) [S] |
| accelerators | NVIDIA data-centre revenue $107.6B | +110% | +12.3% (Q4 guide $130B, total revenue) | [SEC, 2026-11-17](https://www.sec.gov/Archives/edgar/data/1045810/000104581026000088/q3fy27pr.htm) [P] |
| optics | Lumentum FQ1-27 revenue $1,262.6M | +136.5% | **+26.7%** (guide $1,575-1,625M); a second NPO/CPO win with commitments above $5B | [8-K, 2026-11-02](https://www.sec.gov/Archives/edgar/data/1633978/000162828026068655/lite_ex991xq1fy27.htm) [P] |
| optics | Innolight 3Q26 revenue RMB 27.77B | +172% | n/a | [Digitimes, 2026-11-04](https://www.digitimes.com/news/a20261104PD232/2026-demand-profit-communications-revenue.html) [S] |
| optics | Coherent Datacenter & Communications $1,952M | +79% | FY27 pro-forma growth above 60% | [call transcript, 2026-11](https://www.benzinga.com/news/26/11/62899438/coherent-q1-2027-earnings-call-transcript) [S] |
| optics | Eoptolink 3Q26 revenue RMB 10.94B | +80.3% | **-13% vs 2Q26** (already reported) | [SCMP](https://www.scmp.com/tech/tech-trends/article/3372672/chinas-optical-suppliers-extend-sell-fears-slower-ai-growth-trump-upbeat-earnings) (page 403; figures from search coverage) [U] |
| networking_silicon | Marvell data-centre revenue $2,650M (84% of revenue) | +75% | **+23.6%** (Q4 guide $3.9B); FY28 data-centre revenue expected about +100% | [Marvell, 2026-12-01](https://investor.marvell.com/_assets/_ac63ce90d1ff746d1c2ef175708539b7/marvell/news/2026-12-01_Marvell_Technology_Inc_Reports_Third_Quarter_of_1045.pdf) [P] |
| networking_silicon | Credo FQ2-27 revenue $540.2M | n/a | **+20.3%** (guide $645-655M); one customer about 50% | [Credo, 2026-12-01](https://investors.credosemi.com/news-events/news/news-details/2026/Credo-Technology-Group-Holding-Ltd-Reports-Second-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx) [P] |
| networking_switch | Arista: AI revenue about $3.5B (2026) → about $7B (2027) | +100% in 2027 (AI); total +38-40% | n/a; purchase commitments above $11B; lead times about 1 year | MarketBeat 2026-12-07 [S] |
| optics_coherent_dci | Ciena FY26 revenue $6.47B (Optical Networking 71%) | +36% (FY); +33% (Q4) | FY27 guide $8.6B (+32.9%); "record orders and backlog" | [8-K, 2026-12-10](https://www.sec.gov/Archives/edgar/data/0000936395/000162828026078279/ex9912026q4earningspressre.htm) [P] |

**Verdict on (a): supported.** Measured shares and guides show money moving toward the interconnect:
- networking and optics take a rising share of capex
- the optics and networking-silicon suppliers guide the highest *sequential* growth (+20% to +27% QoQ, against +7% to +17% for memory and accelerators)

The caveats:
- *Year-on-year*, memory (+366%) and Broadcom AI (+245%) still grow faster than optics (+80% to +172%).
- The trackers put the optics growth peak *in 2026*. The second derivative turns negative in 2027 (LightCounting +120% to +76%, -44 points), though growth stays high.
- Eoptolink already reported a sequential revenue decline [U].

---

## 4. Test (b): investor flows. Is money flowing into optics stocks?

### 4.1 Relative strength by leg (median member log return minus SMH; `thesis_flows_leg_rs.csv`)

| Leg | live, 11-27 to 12-16 [LIVE] | 1m [HI] | 3m [HI] | 6m [HI] | YTD-26 [HI] | 12m [HI] | since 2025-01-01 [HI] | since 2023-01-01 [HI] |
|---|---|---|---|---|---|---|---|---|
| networking_switch | **+0.158** | +0.211 | **+0.224** | +0.171 | +0.194 | +0.164 | +0.192 | +0.473 |
| networking_silicon | +0.142 | +0.157 | -0.154 | -0.224 | +0.187 | +0.161 | -0.134 | -0.031 |
| accelerators | +0.124 | +0.002 | +0.158 | +0.266 | +0.139 | +0.103 | -0.192 | +0.485 |
| memory | +0.093 | +0.129 | -0.086 | -0.262 | **+0.544** | **+0.662** | **+1.459** | **+1.222** |
| optics_coherent_dci | +0.068 | +0.107 | -0.005 | -0.150 | -0.007 | +0.030 | +0.303 | -0.312 |
| fiber_connectivity | +0.035 | +0.050 | -0.122 | -0.366 | -0.092 | -0.074 | +0.181 | -0.079 |
| hyperscalers | -0.006 | +0.020 | +0.176 | +0.449 | -0.231 | -0.236 | -0.440 | -0.360 |
| **optics** | **-0.025** | **+0.213 (#1)** | -0.365 | -0.492 | -0.157 | -0.115 | +0.714 | +1.209 (#2) |
| software | -0.037 | -0.029 | +0.037 | **+0.470** | -0.314 | -0.353 | -0.396 | -0.990 |
| SMH log return (reference) | -0.018 | -0.066 | -0.260 | -0.367 | +0.183 | +0.206 | +0.583 | +1.463 |

Against QQQ, the optics leg's median is:
- **-0.738 over 6 months** [HI]
- -0.024 in the live window
- +0.182 over 1 month
- +1.065 since 2025-01-01

Networking switching is the only leg positive against SMH on all eight windows.

### 4.2 The optics leg is split in two in the live window [LIVE]

Log return vs SMH, 2026-11-27 to 12-16:

| Group | Names (log vs SMH) | Group median |
|---|---|---|
| US majors | LITE +0.221, FN +0.179, COHR +0.164 | **+0.179** |
| China | Innolight -0.136, Eoptolink -0.118, TFC -0.037 | **-0.118** |
| US small caps | AAOI -0.189, AXTI -0.013 | n/a |

- **Measured:** the 8-name leg median (-0.025) hides strong US majors and weak China and small-cap names.
- **Inferred, not tested:** US policy risk to Chinese transceivers is a plausible reason.
  - The FCC's October 2026 final rule left Chinese transceiver makers off the Covered List. Innolight rose about 4% that day ([SCMP, 2026-10](https://www.scmp.com/tech/big-tech/article/3367219/chinese-optical-transceiver-makers-dodge-us-ban-now-fcc-updates-rules)).
  - A 2026-12-09 signal from the FCC chair that the list would be extended is reported only in an op-ed ([Cryptobriefing on a CyberScoop op-ed](https://cryptobriefing.com/fcc-urged-restrict-chinese-optical-transceivers/); undated in our fetch) [U].
- The BofA upgrade of COHR to Buy (PT $325) on 2026-12-14 ([Unusual Whales](https://unusualwhales.com/news/coherent-upgraded-bofa-securities-2026-12-14) [S]) and of MRVL on 2026-12-15 ([Yahoo](https://finance.yahoo.com/markets/stocks/articles/marvell-stock-climbs-bofa-reverses-165737418.html) [S]) fall inside this window.

### 4.3 The 2026-12-17 session added [LIVE] (`thesis_flows_live_1217.csv`)

Yahoo had no 2026-12-17 close for 31 names at 00:30 ET on 12-18. The official 12-17 closes (Robinhood `get_equity_quotes`, source "sip-list-exchange-close", not interpolated, retrieved 2026-12-18 04:58Z) extend the live window for 40 US names. 12-17 was a +8.3% SMH day (468.28 vs 432.29). Drivers: NVDA +11.8%, Commerce Secretary Lutnick's testimony, and Anthropic chip financing ([Yahoo live blog, 2026-12-17](https://finance.yahoo.com/markets/live/stock-market-today-thursday-december-17-dow-sp-500-nasdaq-lutnick-hearing-micron-earnings-on-deck-091548221.html) [S]).

US-only leg medians, log vs SMH:

| Leg (US names) | 11-27 to 12-17 | 12-17 alone |
|---|---|---|
| optics (LITE, COHR, FN, AAOI, AXTI) | **+0.183** | +0.024 |
| memory (MU, SNDK, WDC, STX) | +0.176 | -0.001 |
| networking_silicon | +0.167 | +0.025 |
| networking_switch (ANET, CSCO, CLS) | +0.167 | -0.039 |
| accelerators (NVDA, AMD, AVGO, ARM) | +0.085 | +0.031 |
| hyperscalers | -0.043 | -0.042 |

After-hours trades on 12-17 to 12-18 came after Micron's record quarter. They were thin, so they are context only: MU -7.0% vs its close, SMH -3.0%, LITE -3.5%, COHR -4.0%. **Measured:** across the live window, the US optics names finish at the top of the US leg ranking on the strongest semis day of the window.

### 4.4 Volume against each name's own 50-day average [HI] (`thesis_flows_leg_breadth.csv`, 2026-12-16)

| Leg | last day / 50d | 5d / 50d | 20d / prior 50d | up-volume / down-volume (20d) |
|---|---|---|---|---|
| networking_switch | 1.22 | 1.11 | 1.28 | **1.42** (CSCO 2.50) |
| accelerators | 1.33 | 1.15 | 1.29 | 1.07 (NVDA 0.56) |
| memory | 1.01 | 1.03 | 1.02 | 1.43 |
| **optics** | **0.79** | **0.76** | 1.00 | 1.23 (TFC 2.86; AAOI 0.54) |
| US optics majors | LITE 0.60, COHR 0.67, FN 0.69 | LITE 0.74, COHR 0.79, FN 0.65 | 0.78 to 1.02 | LITE 1.47, COHR 1.07, FN 1.29 |

**Measured:** the US optics rebound has come on *below-average* volume, with more volume on up days than down days. That is a weak accumulation signal, not an inflow surge. Networking switching shows above-average volume and up-volume dominance.

### 4.5 Breadth near highs [HI] (`thesis_flows_breadth.csv`, 2026-12-16)

| Leg | n | within 5% of 52w high | within 10% | above 50-day | above 200-day | median off high |
|---|---|---|---|---|---|---|
| networking_switch | 4 | 0 | **2** (ANET -5.8%, CSCO -7.6%) | 75% | 50% | -24.0% |
| accelerators | 6 | 0 | 0 | 33% | 50% | -28.1% |
| memory | 7 | 0 | 0 | 29% | 14% | -53.4% |
| networking_silicon | 5 | 0 | 0 | 20% | 0% | -49.7% |
| fiber_connectivity | 5 | 0 | 0 | 0% | 0% | -59.2% |
| **optics** | 8 | **0** | **0** | 25% | **0%** | **-61.8%** |
| SMH (reference) | | | | | | -35.4% (high 2026-06-22) |

By name, the optics leg is down from its high by:
- AAOI -85.1%
- AXTI -75.0%
- Innolight -67.5%
- Eoptolink -66.9%
- TFC -56.6%
- FN -51.6%
- LITE -44.4% (high 2026-10-06)
- COHR -39.3%

In the 52 weeks to 2026-12-16, none of the 94 names or benchmarks is within 5% of its high.

### 4.6 News-reported ETF and fund flows

- **SMH:** net outflow of about **$2.76B on 2026-12-02**, 4.9% of assets and 4.7 times a typical day. It was the largest since 2026-09-21. Over the trailing 3 months SMH still took in a net +$2.98B ([Unusual Whales, 2026-12-07](https://unusualwhales.com/news/smh-vaneck-semiconductor-etf-outsized-outflow-2026-12-07) [S]; ratios recomputed: 4.9%, 4.68x).
- **SOXX** took in about **+$2.28B** in the week to 2026-12-11, and SMH +$836M (ETFIQ via [Benzinga](https://www.benzinga.com/etfs/sector-etfs/26/12/64243134/sp-500s-4-month-slide-sparks-a-safety-rush-but-semiconductor-etfs-have-a-different-story-to-tell); page 403, figures from search coverage) [U].
- **BofA Global Fund Manager Survey**, December 2026 (survey taken Dec 4-10) ([investingLive, 2026-12-15](https://investinglive.com/stocks/bofa-fund-manager-survey-hedge-funds-have-capitulated-but-everyone-else-is-all-in/) [S]):
  - "long semis" was named the most crowded trade by **24%**, down from 39% in November
  - **56%** expect a hyperscaler capex cut within 6 months, up from 30% in October
  - hedge-fund net exposure is the lowest since February 2009
  - cash is at 3.5%
- **SMH and SOXX drawdowns:** SMH -34.9% and SOXX -37.9% from the 2026-06-22 high to the 2026-12-09 close ([Trefis, 2026-12-10](https://www.trefis.com/stock/smh/articles/632620/smh-or-soxx-after-35-38-drops-different-bets/2026-12-10) [S], [HI]).
- **No optics-specific ETF flow data was found.**

### 4.7 13F changes, most likely Q3 2026 (`thesis_flows_13f.csv`)

These are Quiver institutional-summary counts of 13F filers, retrieved 2026-12-18 04:48Z. The period is not stated by the tool; the top-holder rows are dated 2026-09-30. Buyers = increased + new; sellers = decreased + closed.

| Ticker | buyers / sellers | share of filers adding | new / closed |
|---|---|---|---|
| LITE | **1.68** | 58% | 1.71 |
| MU | 1.53 | 56% | 1.65 |
| MRVL | 1.52 | 55% | 1.57 |
| CLS | 1.35 | 52% | 1.72 |
| AVGO | 1.29 | 52% | 1.00 |
| ANET | 1.29 | 51% | 2.17 |
| NVDA | 1.27 | 52% | 1.55 |
| AAOI | 1.27 | 53% | 0.90 |
| CRDO | 1.22 | 51% | 0.95 |
| COHR | 1.04 | 46% | 0.84 |
| CIEN | 0.88 | 42% | 0.63 |
| GLW | 0.86 | 42% | 0.35 |
| FN | **0.72** | 37% | 0.59 |

**Measured:** in the quarter to 2026-09-30, institutions added LITE broadly (before LITE's 10-06 high). They net-sold FN, CIEN and GLW, and were flat on COHR. This is no broad institutional inflow into the optics leg as a whole.

Caveats:
- Wolverine's LITE row (125.8M shares) looks like option notional, so the data quality is caveated.
- Insider transactions were net selling at nearly all names. COHR's 2026-Q4 insider total is a net buy of 255,910 shares.

### 4.8 Short interest (`thesis_flows_short_interest.csv`; settlement 2026-11-30 vs 2026-10-30; Yahoo fields, retrieved 2026-12-18 04:50Z)

| Ticker | Short % of float | Change in shares short |
|---|---|---|
| AXTI | 28.5% | +34% |
| AAOI | 23.0% | +12% |
| FN | 8.0% | +31% |
| LITE | 7.5% | -17% (merger-arbitrage shorts sit in MRVL: MRVL +38%) |
| COHR | 6.0% | +17% |
| CIEN | 5.1% | +18% |
| ALAB | 7.0% | +17% |
| CRDO | 5.9% | +1% |
| SNDK | 5.1% | +48% |
| MU | 2.2% | +4% |
| ANET | 1.3% | +16% |
| CSCO | 1.8% | +19% |
| NVDA | 1.4% | +19% |

**Measured:** shorts were added across the complex in November, most in small-cap optics and in FN. **Inferred:** that is fuel for squeezes (part of the December rebound) and also evidence that the bear case on optics was growing into late November.

### 4.9 Analyst ratings and targets (`thesis_flows_analyst.csv`; Robinhood snapshot retrieved 2026-12-18 04:48Z vs 12-16 closes [LIVE])

| Ticker | Buy share | Mean target vs close | Lowest target vs close | Target last updated |
|---|---|---|---|---|
| AAOI | 78% | +196% | **+11%** | n/a |
| AXTI | 86% | +135% | **+22%** | n/a |
| CRDO | 95% | +111% | **+13%** | n/a |
| CLS | 100% | +92% | **+41%** | n/a |
| GLW | 83% | +62% | **+14%** | 2026-11-07 |
| LITE | 82% | +58% | **+0.5%** | 2026-12-02 |
| APH | 92% | +50% | **+22%** | 2026-12-05 |
| FN | 83% | +46% | **+0.7%** | n/a |
| COHR | 87% | +43% | -12% | 2026-11-25 |
| CIEN | 80% | +38% | -6% | 2026-11-07 |
| ANET | 100% | +22% | -1% | 2026-11-03 |
| CSCO | 63% | +8% | -9% | 2026-12-05 |
| NVDA | 77% | +83% | -48% | 2026-11-23 |
| MU | 91% | +83% | -5% | 2026-11-20 |

**Measured:**
- For 8 of the 20 names (bold), even the *lowest* published target is above the price. The targets lag the drawdown: no wave of cuts has come.
- Fresh revisions are upward: the BofA upgrades of COHR (2026-12-14, PT $325 from $240) and MRVL (2026-12-15, PT $200 from $180, a "top-5 pick for 2027"), and the JPM Analyst Focus List PT of $385 for COHR ([TIKR, 2026-12-15](https://www.tikr.com/blog/coherent-rises-2-on-bofa-upgrade-as-ceo-says-2027-is-basically-completely-booked-out) [S]).

**Gap:** there is no revision history, only a snapshot.

### 4.10 Same stage, earlier legs [HI] (`thesis_flows_stage.csv`)

Each episode is the equal-weighted mean relative log line vs QQQ, aligned at its trough inside a stated search window. The anchor is chosen after the fact, so this is description, not a signal.

| Episode (members) | Trough (anchor) | +6m | +12m | +18m | Peak (date; months from anchor) | Now (months) | Now minus peak |
|---|---|---|---|---|---|---|---|
| GPU 2023 (NVDA) | 2022-10-14 | +0.70 | +1.01 | +1.53 | +2.01 (2025-11-03; 36.4) | +1.48 (49.8) | -0.53 |
| Networking 2024 (ANET, AVGO, MRVL, CRDO, CLS) | 2023-06-06 | +0.16 | +0.38 | +0.79 | +1.49 (2026-06-02; 35.7) | +1.17 (42.2) | -0.32 |
| Memory 2025 (MU, SK hynix, Samsung, WDC, STX) | 2024-12-26 | +0.35 | +1.02 | +1.94 | +2.18 (2026-06-25; 17.8) | +1.69 (23.5) | -0.48 |
| **Optics 2025-26** (LITE, COHR, FN, AAOI, Innolight, Eoptolink, CIEN, GLW) | 2025-04-11 | **+0.81** | **+1.72** | +1.36 | +1.84 (2026-05-13; **13.0**) | +1.13 (20.1) | **-0.71** |
| Optics core (6 transceiver names) | 2025-04-11 | +0.88 | +1.82 | +1.47 | +1.97 (2026-06-04; 13.7) | +1.21 (20.1) | -0.76 |

**Measured:** at the same stage, the optics leg rose the fastest of the three: +1.72 log vs QQQ after 12 months, against +1.01 for GPU 2023 and +1.02 for memory 2025. It also peaked the earliest, at 13 months against 18 (memory) and 36 (GPU), and has given back the most from its peak (-0.71). At its own month 20, optics is 0.71 below its peak and falling. GPU 2023 at month 21 was +1.74 and still rising. Memory 2025 peaked at month 17.8. **Inferred:** the optics price leg behaved like a short, sharp component cycle, not like the multi-year GPU leg.

**Verdict on (b): partly supported.**
- *Supporting:* the 1-month and live-window strength of the US optics majors; BofA upgrades; LITE's broad 13F buying in Q3.
- *Against, on the measures that define a leading leg (breadth, volume, distance from highs, institutional breadth):*
  - optics is the weakest hardware leg
  - its rebound is on light volume
  - shorts are rising
  - China optics is not participating
- The leg with investor-flow leadership now is **networking switching**, with networking silicon and memory next in the live window.

---

## 5. Answers

### 5.1 Which leg leads now, and since when?

| Sense | Leader now | Since when | Evidence |
|---|---|---|---|
| Spending (fundamentals) | **Interconnect: optics, networking silicon and switching** | Optics revenue growth accelerated in 2024. 2026 is the forecast peak year: LightCounting +120% (2026), then +76% (2027). The *sequential* guide lead is from the Nov-Dec 2026 reports. | Sections 3.1-3.3: LITE +26.7%, MRVL +23.6%, CRDO +20.3% guided QoQ, vs NVDA +12.3% and MU +6.9%; a rising networking share of capex |
| Investor flows (prices, volume, breadth) | **Networking switching (ANET, CSCO)** | 2026-Q4: #1 for the quarter and for the live window. The leg has been positive vs SMH on every window from 1 month to 4 years. | Sections 4.1, 4.4, 4.5 [HI/LIVE] |
| Investor flows, the last month | Optics (+0.213 vs SMH over 1m), led by the US majors | From mid-November 2026; on 12-17 the US optics names lead the US leg medians | Sections 4.1-4.3 [HI/LIVE] |
| Investor flows, the last 2 years | Memory (+1.459 vs SMH since 2025-01-01), then optics (+0.714) | Memory led 2025-Q1 and 2026-Q2; optics led 2025-Q3 to 2026-Q1 | Section 2 [HI] |

### 5.2 Acceleration or exhaustion?

Signs of acceleration:

| Sign | Value | Source (date) |
|---|---|---|
| Orders booked a year out | Coherent CEO: 2027 "basically completely booked out", with hyperscaler bookings into 2028 | TIKR, 2026-12-15 [S] |
| Order books | Ciena: "record orders and backlog", FY27 guide +33% | 8-K, 2026-12-10 [P] |
| AI revenue doubling | Arista AI revenue: $3.5B → $7B (2027) | MarketBeat, 2026-12-07 [S] |
| Next optics wave | Lumentum: a second CPO/NPO win, commitments above $5B. NVIDIA: CPO for scale-out "in volume production", optics capacity 15x in 2027. | 8-K, 2026-11-02 [P]; SDxCentral, 2026-11-19 [S] |
| Tracker forecasts for 2027 | pluggables +76%; AI networking $279.8B; scale-up share 24% | TrendForce, 2026-11-02 [P] |
| Capex pool | 9-cloud capex more than $1.5T in 2027 (+60%); data-centre capex +95% YoY (3Q26) | TrendForce, 2026-10-14 [P]; Dell'Oro via EconoTimes, 2026-12-10 [S] |
| Positioning washed out | "long semis" crowding 24% (from 39%); hedge-fund net exposure lowest since 2009 | BofA FMS, 2026-12-15 [S] |
| Upgrades | BofA: COHR (12-14), MRVL (12-15) | [S] |

Signs of exhaustion:

| Sign | Value | Source (date) |
|---|---|---|
| Growth peak called | 2026 is the peak growth year (+120%), then +76% in 2027; "supply chain clearly overreacting"; "growth periods of 2-3 years are interrupted by a flat or negative year"; September newsletter titled "We Must Be at the Peak of This Super-cycle" | LightCounting via Lightwave, 2026-10-08 [S] |
| First sequential decline | Eoptolink 3Q26 revenue -13% QoQ | SCMP [U] |
| Capacity race | Coherent capex $776M in a quarter, about 33% of revenue; AAOI capacity above 1M 800G/1.6T units per month by end-2027; NVIDIA optics capacity 15x in 2027 | TIKR, 2026-12-15 [S]; computed ratio |
| All-stock mega-deal near the top | Marvell-Lumentum: implied EV $115B, 4.5 MRVL per LITE, 23.9% premium, close expected in 1H CY2028. That is 2.8x the JDSU-SDL deal (about $41B, announced 2000-07-10, two weeks before JDSU's relative-to-Nasdaq peak of 2000-07-26). MRVL fell about 40% after the announcement. LITE trades at a 13.6% gross spread to the deal terms (12-16 and 12-17 [LIVE]). | [Marvell, 2026-11-02](https://investor.marvell.com/news-events/press-releases/detail/1040/marvell-and-lumentum-to-combine-creating-a-category-leader-in-ai-connectivity) [P]; [SEC 425, 2000-07-10](https://www.sec.gov/Archives/edgar/data/0000934741/000095014900001472/e425.txt) [P]; Yahoo, 2026-12-15 [S] |
| Expected capex cut | 56% of fund managers expect a hyperscaler capex cut within 6 months (30% in October) | BofA FMS, 2026-12-15 [S] |
| Price structure | optics -61.8% median off its high; 0 of 8 names above the 200-day; a light-volume rebound; shorts up | Sections 4.4-4.8 [HI] |
| Fast cycle | optics peaked 13 months after its trough (memory 18, GPU 36) | Section 4.10 [HI] |
| Sell-the-news risk | Micron's record quarter (+366%) traded -7% after hours (thin) | Robinhood quote, 2026-12-18 04:57Z [LIVE] |

**Net assessment (inferred):**
- **Spending:** still accelerating in dollars through 2027. The growth *rate* peaks in 2026.
- **Investor flows:** the optics price leg peaked in April-June 2026. What is running now is a policy- and upgrade-driven rebound in the US optics majors. It is not yet new leadership.

### 5.3 What usually follows the optics/networking leg? (rotation order)

**One clean analog, 1997-2003** (`thesis_flows_analog2000.csv`; Yahoo survivors only, so it understates the bust; delisted names such as Nortel, Lucent and JNPR's history are missing). Peak dates:

| Group | Absolute peak | Relative-to-Nasdaq peak | Peak to trough |
|---|---|---|---|
| Nasdaq | 2000-03-10 | n/a | -77.9% |
| ^SOX | 2000-03-10 | n/a | -83.9% |
| VIAV (JDSU) | 2000-03-06 | 2000-07-26 | -98.9% |
| ERIC | 2000-03-03 | n/a | -98.6% |
| CSCO (networking) | 2000-03-27 | n/a | -89.3% |
| AMAT, KLAC, LRCX (semicap) | 2000-04-07 | n/a | n/a |
| NOK | 2000-06-19 | n/a | n/a |
| MU (memory) | 2000-07-14 | n/a | n/a |
| INTC | 2000-08-31 | n/a | n/a |
| ORCL (software) | 2000-09-01 | n/a | n/a |
| GLW (fiber) | **2000-09-01** | n/a | -99.0% |
| CIEN (optical systems) | **2000-10-20** | 2000-10-20 | -98.4% |
| ADBE (software) | 2000-11-06 | n/a | n/a |
| T (carrier) | 2000-11-22 | n/a | n/a |

Carrier capex then fell: North American service-provider capex was $92B (2000), about $66B (2001, -28%), and about $53B (2002, -20%; -42% vs 2000) (RHK via [Lightwave, 2002-02-01](https://www.lightwaveonline.com/business/market-research/article/16648101/north-american-service-provider-capital-expenditures-to-rebound-in-2003) [S]).

**This cycle [HI]:**
- quarterly price leadership: accelerators → networking/power → optics → networking silicon → memory → neoclouds → **optics (3 quarters)** → memory → software and platforms → networking switching
- absolute peaks: optics names (May-June 2026, LITE October), memory (June), SMH (06-22), NVDA and QQQ (10-06)

**What follows the optics/networking leg:**

1. **In prices (one analog plus this cycle, so weak evidence).** The component legs (memory, optics and fiber) peak *last*, around or after the semiconductor index top. They are followed by the users of the capacity (software and platforms, ORCL and ADBE in 2000; software and hyperscalers in 2026-Q3) and by defensive networking (CSCO now). Then comes a digestion phase in which the buyers cut capex.
   - In 2000 the cut followed the optics and fiber peak (Sept-Oct 2000) within the next calendar year: carrier capex fell 28% in 2001 (RHK).
   - The equivalent risk here: 2027 capex is forecast up 50-60% (TrendForce; LightCounting's base case), while 56% of fund managers expect a cut.
   - The analog says the optics/fiber leg falls the most if capex rolls over.
2. **In spending (vendor roadmaps, not prices).** The next sub-leg of networking is **scale-up and co-packaged optics in 2027-28**:
   - TrendForce: scale-up share rises from 11% to 24%, and CPO moves optical value into switching equipment
   - Lumentum: CPO/NPO commitments above $5B
   - NVIDIA: CPO in volume production, optics capacity 15x in 2027
   - Arista: scale-up ASIC production in 2028
   - LightCounting: CPO for scale-up "can exceed our forecast ... 2028-2031"
   - **Inferred:** inside the interconnect, value shifts from pluggable-module assemblers toward switch and SerDes silicon and laser and CPO component makers. Power and cooling remain the binding constraint, together with memory (Dell'Oro).

---

## 6. What this means for the long-term leveraged play (math only, no fund returns)

The task's daily-reset formula is g_L = r + L(mu - r) - L^2 sigma^2 / 2 - (L - 1)s - ER. It implies that **L beats 1x only if mu - r - s > (L + 1) sigma^2 / 2** (plus fee terms), and that the Kelly leverage is L* = (mu - r - s) / sigma^2.

Realized volatility and hurdles come from `thesis_flows_vol.csv`. Volatility is over the last 252 sessions on each name's own calendar, so it is [HI]; mu is **not** estimated.

| Leg (median name) | sigma, 252d | sigma, 63d | 2x hurdle (excess drift per year) | 3x hurdle | Excess drift for Kelly L* = 1 (sigma^2) |
|---|---|---|---|---|---|
| hyperscalers | 35% | 38% | 18% | 24% | 12% |
| networking_switch | 66% | 78% | **66%** | 88% | 44% |
| accelerators | 77% | 93% | 88% | 117% | 59% |
| memory | 88% | 94% | 117% | 156% | 78% |
| networking_silicon | 91% | 114% | 125% | 166% | 83% |
| **optics** | **95%** | **109%** | **135%** | 180% | 90% |

**Inferred:**
- A 2x single-stock fund on a typical optics name needs an expected excess return above about 135% a year just to beat holding the stock unlevered.
- Kelly sizing says to hold *less than* 1x of the stock itself unless expected excess return exceeds about 90% a year.
- This is consistent with the prior lesson in `research/fy/docs/LEARNED.md`: 2x single-stock funds grew 4.2%/yr against 28.4%/yr for their stocks in 2022-25.
- The thesis may be right (the spending leg is real), and leverage on the individual optics names can still be the wrong instrument. Lower-volatility index or sector exposure to the interconnect would be more suitable, though choosing among vehicles is outside T1.

---

## 7. Gaps not closed

- Yahoo had no 2026-12-17 close for 31 names. Those names (and all foreign names) are measured through 12-16; the 12-17 session is added for 40 US names from Robinhood.
- **NVIDIA's networking revenue for Q3 FY27 is not in the SEC exhibits.** "More than $21B" is from paywalled or ambiguous coverage [U].
- LightCounting pages return 403; its numbers come via Lightwave (secondary). Yole's optical TAM was not found. SemiAnalysis's cluster-cost split is not public (not found). 3.2T unit and revenue forecasts were not found.
- TrendForce's "18% of nine CSPs' capex" was seen only in a search snippet. The 18.7% here is computed from two TrendForce releases.
- **13F:** Quiver does not state the period. There are no Q2-to-Q3 share totals, and one LITE holder row looks like option notional.
- **Analysts:** there is no revision history, only a snapshot.
- **Optics-specific ETF flows:** not found. The ETFIQ SOXX and SMH weekly flows come from a Benzinga page that returned 403 [U].
- **Pages read only through search coverage:** Eoptolink (SCMP 403) and Innolight (Digitimes, secondary). The Innolight Hong Kong H-share listing was not examined.
- **FCC status of Chinese transceivers:** the 2026-12-09 signal is reported only in an op-ed [U].
- **Analog limits:** the 2000 analog uses survivors only (no JNPR, Nortel, Lucent, Sycamore). Only one analog was examined.
- **Stage-comparison limits:** the anchors are chosen after the fact, and the power episode's trough equals its window start, so it is poorly identified.
- Micron's 12-17 after-hours reaction rests on a thin-trading quote, with no news confirmation found.

## 8. Reproduce

```bash
PY="/home/user/.venv-edge/bin/python -I"
$PY research/fy/code/thesis_flows.py download     # Yahoo bars -> data/raw/thesis/prices/ (git-ignored); not 06:00-07:20 or 16:40-17:50 ET
$PY research/fy/code/thesis_flows.py shortint     # Yahoo short-interest fields -> data/raw/thesis/short_interest.json
$PY research/fy/code/thesis_flows.py compute      # -> research/fy/results/thesis_flows_*.csv (as of 2026-12-16)
```

The script's outputs, in `research/fy/results/`:

| File | Contents |
|---|---|
| `thesis_flows_members.csv` | leg membership |
| `thesis_flows_rs.csv` | per-name relative strength |
| `thesis_flows_leg_rs.csv` | per-leg relative strength |
| `thesis_flows_breadth.csv` | per-name breadth and volume |
| `thesis_flows_leg_breadth.csv` | per-leg breadth and volume |
| `thesis_flows_leader_monthly.csv` | monthly leg leadership |
| `thesis_flows_leader_quarterly.csv` | quarterly leg leadership |
| `thesis_flows_stage.csv` | same-stage leg comparison |
| `thesis_flows_analog2000.csv` | the 1997-2003 analog |
| `thesis_flows_sourced.csv` | transcribed inputs with links and dates, and the ratios computed from them |
| `thesis_flows_analyst.csv` | analyst snapshot |
| `thesis_flows_13f.csv` | 13F filer counts |
| `thesis_flows_short_interest.csv` | short interest |
| `thesis_flows_live_1217.csv` | live window to the 12-17 close |
| `thesis_flows_vol.csv` | realized volatility and leverage hurdles |
| `thesis_flows_manifest.csv` | as-of date, input hashes, row counts |
