# AI thesis for the long-term leveraged play (thesis-v1)

Written 2026-12-18, 03:05 ET (08:05Z). Research only: nothing here places, changes or reviews an order. The owner's
thesis has four legs (demand, financing, bottleneck, policy); only their names were used, not the owner's document.
Checked 2026-12-18 (about 08:05-09:00Z) by an independent checker: corrections are marked "(corrected: ...)", claims that
could not be confirmed "(unverified)", and every check is listed in [VERIFY](../thesis/VERIFY.md).

- **Inputs:** [T1](../thesis/T1_legs.md), [T2](../thesis/T2_optics.md), [T3](../thesis/T3_demand_financing_policy.md),
  [T4](../thesis/T4_history_gametheory.md), the red team [REDTEAM](../thesis/REDTEAM.md),
  [`letf_universe.csv`](../results/letf_universe.csv) and [LEARNED](LEARNED.md). Facts cited as "T2 §3.3" carry
  their links and dates in that file.
- **Numbers computed here** come from [`thesis_priors.py`](../code/thesis_priors.py) (`compute`, `markdown`), which
  imports [`thesis_math.py`](../code/thesis_math.py), and from [`thesis_predictions.py`](../code/thesis_predictions.py).
  Run both with `/home/user/.venv-edge/bin/python -I`. Prices sit in `data/raw/thesis/priors/` (git-ignored).
- **Labels.** Sources: [P] primary (filing, company or tracker release, government), [S] secondary (press),
  [U] unverified. Claims: [C] computed by a `thesis_*.py` script, [I] inference, [J] judgment. Price windows:
  [HI] holdout-informed (uses prices inside 2019-01-02..2026-11-27), [LIVE] after the 2026-11-27 close only,
  [PRE] before 2019 only. Fundamentals carry no window label.
- **No leveraged fund's return and no trading rule's return is computed anywhere in this note.**

---

## 1. Bottom line

- **Thesis.** AI infrastructure spending keeps rising through 2027 on cash-measured, contracted demand, and a rising share goes to interconnect, where InP lasers bind until about 2028. The risk is not AI usage; it is a financing- or order-led cut to 2027-28 growth, which markets will price during 2027.
- **The leg we are in.** In spending, the bottleneck leg (optics and networking), as the owner says. In prices, optics peaked in April-June 2026 (relative to SMH on 04-20; AAOI, FN, COHR and CIEN closing highs 05-13..06-02), except LITE, whose closing high was on 10-06 with NVDA and QQQ [HI] (corrected: LITE exception added from the checker's Yahoo closes); networking switching leads now. On the 2000 map: after the stock peak, before the order peak.
- **Confidence.** High that 2027 supplier revenue grows (supply-gated and booked). Low that the stocks reward it: 32-57x run-rate earnings, and trackers already show 2028 capex at +14%. Scenario weights [J]: boom extends 35%, delivered but de-rated 40%, bust 25%.
- **Leverage.** At today's volatility the haircut full-Kelly leverage is 0.19x for QQQ, 0.07x for SMH, 0.04x for the optics basket and 0.06x for the networking basket (calm regime: 0.53x, 0.20x, 0.12x, 0.14x). None of 69 rows reaches 1x, so the priors justify no 2x or 3x fund in either regime [C, HI] (corrected: label [HI] added; the calm and today's σ use prices inside the holdout).
- **The play.** Hold the thesis at 1x or less, diversified, and let tested rules size any leverage. Re-test it on the 2027-01-14..02-24 prints: TSMC, the hyperscalers' 2027 capex, APH, LITE, COHR, ANET, NVDA (section 8).

---

## 2. The thesis, leg by leg

| Leg | State on 2026-12-17 | Direction | Turns against the thesis if |
|---|---|---|---|
| Demand | Reported cash capex still accelerating (+108% y/y in Q3); 2027 forecasts of +40-60% trimmed in December | Up in level; slowing at the margin in 2027-28 | Two of the big-4 guide 2027 at +40% or less; TrendForce cuts again |
| Financing | Capex = 100% of big-4 operating cash flow; debt and new equity fund the margin; HY OAS 3.89% | Weakening | HY OAS above 4.61%; a first-time private-credit gate; Oracle at junk |
| Bottleneck | InP lasers bind optics revenue; networking's share of capex rising | Tight through CY2027, easing from 2028 | Inventory cover up two quarters running; a 1.6T price war; beats sold |
| Policy | Fed hiking (4.00-4.25%; SEP 4.6% at end-2027); BIS remote-access rule; FCC ban not adopted; power short | Weakening | A January hike with guidance for more; 30y above 5.67%; indium curbs; a SAMR block |

### 2.1 Demand: strong in level, decelerating at the margin

- **Big-4 cash capex** (MSFT, GOOGL, AMZN, META; 10-Q XBRL [GOOGL], [META], [AMZN], [MSFT], filed 2026-10-22..30; corrected: was 10-21..29, EDGAR dates are META 10-22, MSFT 10-28, GOOGL 10-29, AMZN 10-30) [C]: 9M-2026 $496.7B, +93% y/y; Q3-2026 $201.9B, +107.6% y/y after +87% in Q2 (T3 §1.1, T4 §2).
- **2026 guides:** Microsoft ~$170B including finance leases, FQ2 "over $50 billion" ([MSFT-Q1], 2026-10-28) [P]; Alphabet $195-205B ([GOOGL-Q3], 2026-10-28) [P]; Meta $135-145B ([META-Q3], October 2026) [P]; Amazon "about $220B" ([AMZN-Q3], 2026-10-31; corrected: the article is dated 10-31, not 10-29) [S], unconfirmed because it implies Q4 37% below Q3 on Amazon's net definition (T3 §1.2; 43% below on gross purchases, checker [C]); Oracle FY27 $90-95B, reaffirmed ([ORCL-FQ2], 2026-12-14) [P].
- **2027 forecasts:** TrendForce, nine largest clouds ~$1.46T, "around 55%" y/y, cut from October's "surpass $1.5 trillion" (+60% on $957B; [TF-OCT], 2026-10-14) [P]; AI-server units ~+30% (from 36%); 2028 capex "nearly US$1.67 trillion" (+14.4% [C]) and units ~+10% ([TF-1204], 2026-12-04) [P] (corrected: the release says ~55%, not 54.8%, and states no 2028 capex growth, so +14.4% is 1.67/1.46; neither release states a 4.4% cut: the text gives a cut of 2.7% against $1.5T and 4.6% against $957B × 1.60 [C], so 4.4% rests on chart reads). Morgan Stanley ~$1.6T (+60%); JPMorgan, five biggest, ~+44%; Bloomberg Intelligence ~+40% ([TIKR-1212], 2026-12-12) [S]. Alphabet expects capex to "increase significantly in 2027" ([GOOGL-Q3]) [P]; JPMorgan sees Meta at ~$255B ([JPM-META], 2026-11-30) [S].
- **Monthly upstream:** TSMC October NT$586.89B, +59.7% y/y ([TSM-OCT], 2026-11-10) [P], and November NT$561.91B, +63.5% ([TSM-NOV], 2026-12-10) [P]; Q4 guide US$52.3-54.3B ([TSM-Q3], 2026-10-15) [P]. Korea's chip exports, December 1-10, $18.1B, +243.8% ([KOREA], 2026-12-11) [S]. Dell'Oro: data-center capex +95% y/y in 3Q26 ([DELLORO], 2026-12-10) [S].
- **Backlog and usage:** Google Cloud backlog $561B (CFO on the call, [GOOGL-Q3], 2026-10-28) [P] and "nearly 32 billion tokens per minute" ([GOOGL-LETTER], 2026-10-28) [P] (corrected: the CEO letter has no backlog figure); B300 rent $9.06/h, +21.3% in 30 days (Silicon Data, read 2026-12-17; T3 §1.7) [S].
- **Against:** OpenAI's revenue flat near $50B annualized ([OPENAI-WSJ], 2026-12-05) [S]; Sequoia-style payback needs ~$1.72T of AI revenue against ~$131B at the two labs, 7.6% coverage (T3 §1.6) [C] (checker: NVIDIA's FQ3 Data Center revenue of $107.6B in [NVDA-10Q] gives the $1.72T; Anthropic's run-rate of "approximately $81 billion as of October 31, 2026" is in its prospectus [ANT-424B4], 2026-11-19 [P]); 56% of fund managers expect an AI hyperscaler to announce a capex cut within six months ([FMS], 2026-12-15) [S] (corrected: "within six months" added).
- **Direction:** up in level through 2027; the second derivative turns down in the forecasts (2027 +55%, 2028 +14%).

### 2.2 Financing: weakening; the marginal dollar is borrowed or raised as equity

- **Big-4** [C] (T3 §2.1): capex/operating cash flow 1.00 in 9M-2026 (0.64 in 9M-2025); Alphabet and Meta bought back $0 of stock in 9M-2026 ($39.8B and $26.2B a year earlier); non-current debt +$203.9B in nine months.
- **Oracle:** H1 FY27 FCF −$29.8B, funded with $29.8B of new stock (10-Q [ORCL-10Q], 2026-12-15) [P]. The reaffirmed FY27 capex guide leaves $30.7-35.7B for H2 after $59.3B in H1, through a ~$110B shift to customer prepayments, customer-provided hardware and vendor financing ([ORCL-FQ2]; T3 §1.2) [P]. Ratings Baa2 negative / BBB- / BBB ([ORCL-FWP], 2026-11-02) [P].
- **Neoclouds and vendors:** CoreWeave 2032 notes ~14.8% ([CRWV-BONDS], 2026-10-15) [S]; NVIDIA $118.0B maximum guarantee exposure (FQ3 10-Q [NVDA-10Q], filed 2026-12-09) [P], reported earlier as "$118 billion maximum gross exposure" ([NVDA-DCK], 2026-11-18) [S] (corrected: the article is dated 11-18, not ~12-09); banks resisted expanding OpenAI's revolver ([OPENAI-REV], 2026-12-16) [S]; Nscale's Anthropic campus on hold ([NSCALE], 2026-12-10) [S].
- **What still clears:** CoreWeave DDTL 4.5, $4.3B at SOFR+300, A- (Fitch) / Baa1 (Moody's), backed by a long-term contract with an unnamed "investment-grade customer" ([CRWV-DDTL], 2026-12-14) [P]; press ties it to Meta's Dalton, Georgia build ([CRWV-META], 2026-11-30) [S] (corrected: the release says $4.3B and names no customer; $4.35B would round a reported $4.347B maximum commitment, unverified).
- **Credit:** HY OAS 3.89% on 2026-12-16, +21bp in the live window, 72bp below the 4.61% line ([FRED-HY]) [LIVE]. Private credit: repeated 5% withdrawal caps ([APOLLO], 2026-06-23) [S]; no first-time gate found 12-11..12-17 (T3 §2.5; unverified: T3 marks these daily checks [U]).
- **Direction:** weakening. No hyperscaler cuts first, because under-investing is seen as costlier than over-investing (T4 §3.1), so the equilibrium breaks from outside, most likely through credit [I].

### 2.3 Bottleneck: optics and networking (depth in section 3)

- **State:** InP lasers bind optics revenue now; for AI deployment as a whole they are a second-tier constraint. NVIDIA names wafers, substrates, packaging and memory ([NVDA-TIGER], call 2026-11-17) [S]; Broadcom: "supply wafers, memory substrates, all been so tight and precious" ([AVGO-CALL], 2026-12-09) [S] (corrected: "wafers, memory, substrates" was not verbatim); memory has the most pricing power (MU GAAP gross margin 86.8% in FQ4 FY26, T2 §2.4 [C]; 86.7% in FQ1 FY27, reported 2026-12-17 after this note's data, [MU-FQ1] [P], checker addition).
- **Supply short:** Lumentum ships more than 30% below demand on five InP fabs ([LITE-TOMS], 2026-07-31) [S]; Ciena: "we're so far behind" ([CIEN-SDX], 2026-12-11) [S]; Coherent: InP "one of the constraints" for 1.5 years ([COHR-CALL], 2026-11-04) [S]; TrendForce: the InP gap lasts beyond 2027 ([TF-INP], 2026-08-06) [S].
- **Share of spend rising:** optics 2.7% of top-5 cloud capex in 2025, 3.1% in 2026 ([LC-MAR], 2026-03-10) [S]; AI networking $37.9B (2024) → $279.8B (2027), scale-up's share 11% → 24% ([TF-1102], 2026-11-02) [P].
- **Next-quarter guides,** sequential [C] (T2 §3.2): Lumentum +26.7%, Marvell +23.6%, Credo +20.3%, against NVIDIA +12.2% and Broadcom +9.2% (corrected: NVIDIA's +12.3% used FQ3 revenue rounded to $115.8B; $115.844B gives +12.2%) (checker: a selection from the same table; AAOI +49.1% is above NVIDIA, while COHR +11.8%, FN +10.2%, CLS +10.2%, ANET +8.0%, CIEN +2.9% and APH +1.7% are below it).
- **Direction:** tight through CY2027; first plausible easing in 2028 (section 3.2).

### 2.4 Policy and macro: weakening on rates, two-sided on trade

- **Fed:** hiked to 4.00-4.25% on 2026-12-09 ([FED-1209]) [P]; SEP median 4.6% for end-2027, about two more hikes ([FED-SEP]) [P]; Polymarket prices a 25bp January hike at 0.825 ([POLY-JAN], read 2026-12-18 07:30Z) [S]; November CPI 3.7% y/y ([BLS-CPI], 2026-12-10) [P].
- **Yields:** 2-year 4.81%, 30-year 5.38% on 12-17 ([TSY]) [P]; 10-year real 2.81% on 12-16; it touched 2.95% in the live window and on 2026-10-05, a level last reached before 2026 on 2008-11-24 ([FRED-REAL]; REDTEAM §1.11).
- **Trade:** the BIS remote-access rule ([BIS-MOFO], 2026-11-19) [S] is one of TrendForce's reasons for its cut. The FCC drafted a ban on new Chinese transceiver models ([DJ-FCC], 2026-08-05) [S], but SCMP reports the final equipment-authorization rules let Chinese makers "dodge" it ([SCMP-FCC], date not confirmed) [S]; on 2026-11-11 the proposed ban was still described as pending, with Microsoft lobbying against it ([FCC-WCCF]) [S] (checker addition). SAMR must approve MRVL-LITE (unverified: neither the merger release nor the cited article names SAMR or China's review; an inference from China's share) [I]; shipments to China were ~42% of Marvell's revenue in the quarter to 08-01 and 27% ($804M) of Lumentum's FY26 revenue, with Hong Kong ([CHINATALK], 2026-10-07) [S]. China tightened indium export scrutiny ([INDIUM], 2026-06-19) [S]. The Section 232 chip tariff exempts imports for use in US data centers ([EY-232], 2026-01-15; corrected: the alert is dated 01-15, the proclamation 01-14, not 02-09) [S].
- **Power:** PJM's 2028/29 auction cleared at the cap, 6,831 MW short ([PJM], 2026-07-14) [P].
- **Lead customer governance:** NVIDIA's CEO resigned on 11-11 and was reinstated on 11-22 ([NVDA-8K-RES], [NVDA-8K-REIN]) [P]; its FQ3 10-Q, filed 2026-12-09 after a late-filing notice on 12-04, reports two material weaknesses ([NVDA-10Q]) [P]; [NVDA-TNW] (2026-12-05) [S] describes them without a count (corrected: primary source and filing date added).

### 2.5 The owner's tip, tested

"We are in the leg where optics is seeing higher inflows, like networking."

- **Spending sense: supported.** Every dated measure of the optics and networking share of capex rises (2.3), and the laser, DSP and module names guide faster sequential growth than NVIDIA (AAOI +49.1%, LITE +26.7%, MRVL +23.6%, CRDO +20.3% against +12.2%), while COHR, FN, ANET, CIEN and APH guide slower (T2 §3.2) [C] (corrected: was "these suppliers guide the fastest sequential growth in the stack").
- **Investor-flow sense: partly.** For: the US optics leg (median of LITE, COHR, FN, AAOI, AXTI) led in the live window, +0.183 log vs SMH from 11-27 to 12-17, narrowly ahead of memory (+0.176) and networking silicon and switching (+0.167 each) (T1 §4.3) [LIVE] (corrected: +0.183 is that five-name median, not the "majors'", whose median was +0.179 to 12-16, T1 §4.2; the lead is narrow). Against: that rebound came on 0.79x average volume against 1.22x for networking switching (T1 §4.4) [HI]; LITE's lead is the MRVL deal (+0.221 = MRVL +0.142 + spread compression +0.079; REDTEAM T1-3) [LIVE]; no optics-ETF flow data was found, and the only US optics ETF, LYTE, holds $140.39M ([LYTE], read 2026-12-18) [S]; optics' line relative to SMH peaked on 2026-04-20 [HI].
- **The flow leader is networking switching** (ANET, CSCO): positive vs SMH on all eight windows; ANET made a 52-week high on 12-17 (T1 §4.5; REDTEAM §1.2) [HI].
- **Verdict:** money flows to optics and networking in budgets and orders; in the stocks, to switching, and only weakly to optics. "Own the bottleneck" is a statement about revenue, not about prices.

---

## 3. The optics/networking leg in depth

### 3.1 Why now

1. **Bandwidth per accelerator steps up.** Cignal AI, 3Q26 ([CIGNAL-3Q], 2026-12-08) [P]: record datacom and telecom revenue; "nearly 70% of Datacom modules were 800GbE, with 1.6TbE breaking multi-million units"; the first CPO deployment and a large LPO application were announced.
2. **Interconnect outgrows compute.** AI networking ~95%/yr to $279.8B in 2027; pluggable transceivers $84.1B in 2027 (+76%), ~56% of it 1.6T ([TF-1102]) [P].
3. **Lasers bind.** EML + CW-DFB capacity ~50.7M a month in 2026, about 2x y/y (corrected: "and still short" removed; the release does not say supply is short); Lumentum, Broadcom and Mitsubishi Electric hold ~72% of EML ([TF-LASER], 2026-06-03) [P].
4. **The lead buyer locked supply.** NVIDIA put $2B each into Lumentum and Coherent with capacity rights ([NVDA-LITE], [NVDA-COHR], both 2026-03-02) [P] and named six partners in substrates, packaging, testing and optical engines, funding three of them (IBIDEN a multibillion prepayment, KYEC a $1.1B advance, Unimicron a capacity reservation) ([NVDA-SUPPLY], 2026-10-21) [P] (corrected: the Lumentum release does not cover Coherent; the supply release states funding for three of the six, not six prepayments).
5. **Orders booked a year out.** Coherent: 2027 "basically completely booked out", hyperscaler bookings into 2028 ([COHR-TIKR], last updated 2026-12-15) [S]. Ciena: backlog $10.9B ([CIEN-SDX], 2026-12-11) [S], 1.69 years of FY26 revenue [C], FY27 guide $8.6B ± $0.2B, +33% ([CIEN-PR], 2026-12-10) [P]. Arista: AI revenue "doubling" to ~$7B in 2027, so ~$3.5B for 2026 is implied, not stated ([ANET-MB], 2026-12-07) [S] (corrected: COHR-TIKR's date; the backlog is not in Ciena's release; Arista's 2026 figure is implied).

### 3.2 How long

- **Capacity lands in 2027-28** (T2 §4): Coherent "more than double[s]" internal InP output again by end-CY2027 ([COHR-CALL]) [S]; Lumentum's Greensboro fab ramps around 2028 ([LITE-TOMS]) [S]; NVIDIA/SPIL CPO engine capacity 15x by mid-2027 ([NVDA-SUPPLY]) [P]; fiber short "until at least 2028" ([TF-FIBER], 2026-10-19) [P].
- **Units, not dollars, set optics volume** (REDTEAM §1.4) [C]: 2027 AI-server units +30% against capex dollars +55%, so LightCounting's 2027 Ethernet-optics +76% ([LC-OCT], 2026-10-08) [S] needs +35% optics content per server; each 10-point cut to unit growth removes ~13.5 points.
- **The trackers already show a slowdown:** LightCounting calls 2026 the growth peak (+120%, then +76%) and expects a flat or negative year in 2027-2030 ([LC-OCT]) [S]; TrendForce has 2028 units at +10% ([TF-1204]) [P]. Sell-side 1.6T unit forecasts for 2027 were raised during 2026: Morgan Stanley from 24M to 79M (May), Goldman Sachs from 42M to 71.4M (2026-09-07). For 2026 the estimates run from more than 8.6M units (LightCounting) to 32.8M (Goldman Sachs); Innolight's interim report puts 2026 demand at about 25M against about 15M of effective capacity ([36KR], 2026-09-27; broker reports not seen) [S]. Rising forecasts with this much spread are what late-cycle forecast inflation looks like [I].
- **Read** [I]: the bottleneck holds through CY2027 and pricing power fades in 2028 as 6-inch InP and CPO land. Forecasters called the end too early twice in 2026 (T2 §0), which argues against betting on an earlier end. Stocks discount about 12 months ahead, so 2027 is when the market prices 2028.

### 3.3 Who captures the margin

GAAP gross margins from T2 §2.4 [C], ranked by evidence of pricing power:

1. **Memory** competes for the same capex dollar: MU 86.8%, against 44.7% a year earlier.
2. **InP lasers:** LITE 23.1% → 34.0% → 51.0% over two years, incremental 63.5%: the clearest pricing power in optics. COHR (39.1%) is diluted by modules and industrial lines.
3. **Switch and platform silicon:** NVDA 75.0% (FQ2 FY27; 74.8% in FQ3, [NVDA-10Q], checker), AVGO 67.7%; high and stable, and they buy capacity rights and integrate CPO.
4. **DSP, AEC, retimers:** ALAB 72.3%, CRDO 63.9%, MRVL 52.8%; high but slipping (CRDO −3.7 points, ALAB −4.0), with extreme concentration (CRDO: one customer 51% of revenue in the quarter to 2026-10-31, 16% a year earlier; [CRDO-10Q], filed 2026-12-02, checker).
5. **Systems:** ANET 63.6%, CSCO 63.7%, CIEN 40.5%, each 1.0-2.2 points below a year earlier (corrected: was "1-2"; CIEN is 2.2 points below).
6. **Modules:** Innolight 46.6% and Eoptolink 46.3% ([CN-Q3], 2026-10-30) [S] against AAOI 28.2%; scale and laser access explain the gap [I].
7. **Contract manufacturing:** FN 12.1% non-GAAP ([FN-PR], 2026-11-02) [P].
8. **Fiber:** spot prices up 2.8-5x ([TF-FIBER]) but GLW's margin flat at 37.3%; long-term contracts delay the price effect [I].

### 3.4 What disrupts it

| Disruptor | Size and timing | Who loses | Status |
|---|---|---|---|
| Co-packaged optics | 4x fewer lasers, baseline not stated ([NVDA-SR], 2026-08-15) [S]; Arista: "We think they'll come on to the market in the '28 to '30 time frame", "It's not imminent" ([ANET-CALL], 2026-11-03) [S] (corrected: "per port" and "broad adoption" are not in the sources) | module assemblers (AAOI, FN, Chinese makers); lasers need port growth above 4x | small in 2027; a terminal-value risk from 2028 |
| Chinese share and price | ~56% of global optical-module contract-manufacturing capacity in 2026 ([TF-CN], 2026-08-05) [P] (corrected: scope); Hong Kong IPO money: Innolight ~US$7B ([INNO-IPO], 2026-07-31), Eoptolink up to $5B ([EOPT-IPO], 2026-07-17) [S] | US module makers' pricing | live; 1.6T price-war rumours denied (REDTEAM §1.6; wallstreetcn, dated "07/29" with no year shown, so the date is unverified) [S] |
| NVIDIA in-sourcing | equity and capacity rights at LITE, COHR, GLW; own CPO switches; SPIL engines (T2 §5.4) | laser makers' pricing at their largest buyer | under way |
| Double-ordering | prepayments: Innolight >10x, Eoptolink 77x ([CN-Q3]) [S]; inventory vs revenue: CRDO +58% vs +24% over two quarters (T2 §3.3), COHR +105% vs +50% (T4 §0) [C]; AAOI's cover only 1.36 → 1.40 quarters (REDTEAM T2-3) | everyone upstream at once | the setup is present; no unwind yet |
| Fewer optics per accelerator | TPU and multi-plane networks need fewer transceivers per XPU ([LC-OCT]) [S] | module volume | structural |
| Policy | FCC (two-sided), indium curbs, SAMR on MRVL-LITE | optics broadly; LITE | drafts and reviews; no dates found |
| Valuation | run-rate P/E: ANET 44.5, ALAB 56.9, MRVL 56.0, LITE 44.0, CIEN 49.4, COHR 36.8, CRDO 32.3, AAOI 138.1, against SMH 22.3 and MU 7.3 (REDTEAM §1.2) [LIVE] | the stocks, through the multiple, even if revenue holds | now |

**Price state** [HI]: off 52-week highs at the 12-17 close, LITE −38.8%, COHR −34.7%, FN −47.5%, AAOI −84.1%, CIEN −53.3%, NVDA −43.4%, SMH −30.3% (REDTEAM §1.2); the eight-name optics median was −61.8% on 12-16 with none above its 200-day average (T1 §4.5).

### 3.5 Universe: thesis tags (`src/fearsignal/universe.py` is not edited)

The file is the production model's universe (one segment per ticker; duplicates raise an error) and is not a file this
task may write. Every US name the research points to is already in it except AXTI (no 2x fund, thin evidence):
CRDO, MRVL, AVGO, ALAB, NVDA, AMD in `compute`; CLS in `systems`; TSM, MU in `foundry_memory`; ANET, CSCO, CIEN, LITE,
COHR, AAOI, FN, APH, GLW, KEYS in `networking_optics`; ORCL in `platforms`; CRWV, NBIS, APLD in `datacenter_cloud`.
The research-only tags used in sections 6-9:

| Tag | Names | Why |
|---|---|---|
| `thesis_optics` | COHR, AAOI, CIEN, FN, GLW | lasers, modules, DCI, assembly, fiber (T2) |
| `thesis_networking` | ANET, CSCO, CRDO, MRVL, ALAB, CLS, APH, LITE | switching, DSP/AEC/retimers, switch assembly, connectivity; LITE sits here while it trades as 4.5 MRVL plus a 13.7% deal spread (12-17; REDTEAM) [LIVE] |
| `thesis_compute_foundry_memory` | NVDA, AVGO, TSM, MU, AMD | buyers and integrators, the CPO foundry, the memory margin signal |
| `thesis_financing_exposed` | ORCL, CRWV, NBIS, APLD | the debt-funded capex builders |
| `thesis_watch_only` | Innolight (300308.SZ), Eoptolink (300502.SZ), Suzhou TFC (300394.SZ), AXTI | no 2x funds; the Chinese makers show shortages and prepayments first; AXTI's evidence is thin (T2 §7) |

If MRVL-LITE closes (Marvell targets end-CY2027, [MRVL-CALL], call 2026-12-01; 1H CY2028 at announcement, [MRVL-LITE-8K], 2026-11-02), LITE leaves
the universe and its 2x funds must change underlying or close [I].

---

## 4. Where we are in the cycle

### 4.1 The analog map (2000 telecom and optics)

| Phase, in 2000's order | 2000 | Today | Status |
|---|---|---|---|
| 1. Buyer capex accelerates | carrier capex grew into 2000 | big-4 cash capex +64% (2025-Q4), +80%, +87%, +108% (2026-Q3) [C] (T4 §2) | in progress |
| 2. The Fed tightens into the boom | +1.91pp, 1999-01 to 2000-07 | +0.51pp since September 2026; the SEP adds about two hikes ([FRED-DFF], [FED-SEP]) [C] | in progress, smaller |
| 3. Stocks peak first | Nasdaq 2000-03-10; JDSU 2000-03-06 | SMH 2026-06-22; optics vs SMH 2026-04-20; NVDA and QQQ 2026-10-06 (T1 §2) [HI] | probably done |
| 4. Winners issue equity, all-stock megadeals | JDSU-SDL, ~$41B, 2000-07-10 | Innolight ~US$7B IPO ([INNO-IPO]); Eoptolink up to $5B ([EOPT-IPO]); MRVL-LITE, all stock, 2026-11-02 ([MRVL-LITE-8K]) | present |
| 5. Order growth peaks | M3 communications-equipment orders, 3-month peak 2000-08 | orders +39.7% y/y (2026-06) → +33.9% (2026-10); book-to-bill 1.086 → 1.048 ([CENSUS-M3]; T4 §2) [C] | in progress |
| 6. Optics and fiber peak last | GLW 2000-09-01, CIEN 2000-10-20 | most optics names peaked with or before semis (closing highs AAOI 05-13 to COHR and CIEN 06-02; SMH 06-22), but GLW on 06-29 and LITE on 10-06 [HI] (corrected: GLW and LITE added) | **differs** for most of the leg: optics led the top |
| 7. Book-to-bill below 1 | 0.965 in 2001-01, 10 months after the top | 1.048 (2026-10) | not yet |
| 8. Capex cut | North American carrier capex −28% (2001, estimate) and −20% (2002, forecast), as of February 2002 ([RHK-2002]) [S]; real investment peaked 2000Q4 ([RICHMOND]) [P] | 2028 forecast +14% (TrendForce); no cut announced | forecast only |

- **Placement** [I]: after the stock peak (3), before the order peak (5); roughly mid-2000.
- **What differs:** optics' early price top; buyers fund capex from cash flow plus investment-grade debt (2000's CLECs used junk debt and vendor financing); contract backlogs are large (Google Cloud $561B, Microsoft commercial RPO $677B, AWS $578B; T3 §1.5).
- **The minority case** is a 1998-style mid-cycle correction after which the boom resumed: scenario S1 in section 6.

### 4.2 Two index paths after a large fall [PRE, C]

Today SMH is 30.3% below its 52-week high (12-17 close; REDTEAM §1.2) [HI].

| Index | 1998: peak -> trough (drawdown) | Rise from the 1998 trough to the 2000 top | 2000 top | First close 35% below the top (months after) | Further fall to the trough | Trough | Top to trough | Best rally on the way down |
|---|---|---|---|---|---|---|---|---|
| ^NDX | 1998-07-20 -> 1998-10-08 (-23.0) | +317 | 2000-03-27 | 2000-05-23 (1.9) | -73 | 2002-10-07 | -83 | +53 |
| ^SOX | 1997-10-13 -> 1998-10-08 (-51.3) | +602 | 2000-03-10 | 2000-09-27 (6.6) | -75 | 2002-10-09 | -84 | +80 |

- **Read** [I]: in 1998 the semiconductor index fell 51% and then rose six-fold; in 2000 a 35% fall was followed by a further 73-75%. The size of a fall does not separate the two paths; orders, capex guides and credit do. After first closing 62% below the top, GLW, CIEN and JDSU fell a further 95-97% (REDTEAM §1.3) [PRE].

### 4.3 Turn signals and their next readings

| Signal | Latest reading (date) | A turn reads as | Next reading | Source |
|---|---|---|---|---|
| Korea chip exports | Dec 1-10 +243.8% y/y (2026-12-11) | growth below about +100% | Dec 1-20: ~2026-12-21; December: 2027-01-01 | Korea Customs Service via [KOREA] |
| TSMC monthly revenue | Oct NT$586.89B (+59.7%), Nov NT$561.91B (+63.5%) | y/y below +25% | December: ~2027-01-08..11 (NT$546.1B meets the Q4 guide midpoint [C]) | [TSM-OCT], [TSM-NOV] |
| TSMC Q4 and 2027 capex | 2026 capex $60-64B, "prudent" on 2027 ([TSM-TNW], 2026-10-17); brokers $83-90B for 2027 ([TSM-BROKERS], 2026-10-16) | 2027 capex at or below 2026 | 2027-01-14 (tentative) | TSMC release |
| Big-4 capex, second derivative | Q3-2026 +107.6% y/y (Q2 +87%) | Q4 growth below Q3; 2027 guides at +40% or less | MSFT, META 2027-01-27; GOOGL 02-03; AMZN 02-04 (tentative) | 10-Q/10-K XBRL; calls |
| M3 communications book-to-bill, 3-month | 1.048 (2026-10; peak 1.086, 2026-06) | below 1.00 | November data, early January 2027 (date not verified) | [CENSUS-M3]; FRED A34DNO, A34DVS |
| Amphenol book-to-bill | 1.19 (Q3, 2026-10-28) | below 1.0 | 2027-01-27 (verified) | [APH-Q] |
| Prints and the reaction to them | MU −7% overnight after a beat-and-raise (2026-12-17/18, thin session) [LIVE]; checker: beat-and-raise confirmed (FQ1 revenue $63.61B above the $60.0-63.0B guide; FQ2 guide $68.0B ± $1.5B, [MU-FQ1], 2026-12-17) [P]; −5.7% at 08:42Z (Robinhood quote vs the $859.81 close) [C, LIVE]; the −7% reading could not be re-read | beats met with selling | FN ~02-01, LITE ~02-02, COHR ~02-03, ALAB and ANET ~02-09, NVDA ~02-24, AAOI ~02-25, AVGO 03-03, CRDO ~03-03, MRVL ~03-04, CIEN ~03-04..11 | releases; Robinhood earnings calendar (pulled 2026-12-17/18; APH, AVGO, CSCO verified, rest tentative) |
| Supplier inventory vs revenue | CRDO +58% vs +24% (two quarters to 2026-10-31); COHR inventory days 149 → 211 y/y [C] | cover rising two quarters running at module makers | Q4 filings, Feb-Mar 2027 | 10-Q/10-K XBRL (T2, T4, REDTEAM) |
| HY OAS | 3.89% (2026-12-16) | above 4.61% (5-day average) | daily, 1-day lag | [FRED-HY] |
| Private-credit redemptions | repeated 5% caps; no first-time gate (12-11..12-17) | a first-time gate at a large fund | Q4 tender results ~2026-12-21..23 (OSCF; unverified) | fund filings and press (T3 §2.5) |
| Fed | 4.00-4.25%; SEP 4.6%; January hike priced at 0.825 | a hike with guidance for more | CPI 2027-01-13; FOMC 2027-01-26/27 | [BLS-CPI], [FED-1209], [POLY-JAN] |
| Long and real yields | 30y 5.38% (12-17); 10y real 2.81% (12-16) | 30y above 5.67%; 10y real at 3.0% or more | daily | [TSY], [FRED-REAL] |
| Tracker forecasts | TrendForce 2027 units +30%, 2028 +10% (12-04); LightCounting 2027 +76% (10-08) | a second cut | TrendForce: date not found; Cignal 4Q26: ~March 2027 (not confirmed) | [TF-1204], [LC-OCT], [CIGNAL-3Q] |
| Positioning | BofA survey (Dec 4-10): cash 3.5% triggers its sell signal; "everyone else is all-in", and hedge-fund de-grossing does not show the market is "washed out" (2026-12-15; corrected: "all-in rather than washed out" was a paraphrase, not a quote) | already late-cycle | January survey, mid-January 2027 (date not found) | [FMS] |
| MRVL-LITE deal spread | 13.7% (12-17) [LIVE] | widens on SAMR news | daily; SAMR date not found | prices; [MRVL-LITE-8K] |
| Chinese module makers | Eoptolink revenue −13% q/q in 3Q26 on component shortages ([CN-Q3], 2026-10-30) [S] | a second q/q fall; prepayments not turning into revenue | annual reports ~April 2027 (not verified) | Shenzhen filings |
| Realized volatility | live: SMH 68%, optics basket 87%, networking basket 84% [LIVE] | sets leverage, not the turn | daily | section 6 |

---

## 5. The bear case and the pre-mortem

### 5.1 The strongest bear points (REDTEAM, with its numbers)

1. **Leverage decay comes before any view on AI** [C]. At the live volatility of the optics (82%) and networking (76%) baskets (T4, to 12-16), a 2x daily-reset position is down 70% after a year if the basket falls only 21-25%, and 47-52% if it ends flat; the chance of being down 70% or more after one year is 18-39% even with a median basket path of 0 to +40% a year (REDTEAM §1.1, a formula on assumed inputs, not a fund's history; σ [LIVE]) (corrected: was "52%", "within a year" and "22-39%", which used only the 82% row; the formula gives the one-year end point, not the worst point within the year, which is worse).
2. **Growth is priced.** Networking and optics trade at 32-57x run-rate earnings and 6-19x sales; ANET, LITE, MRVL, ALAB and CIEN need 2.0-2.6x their earnings to reach SMH's 22x; MU (7x) and NVDA (13x) are priced as peaks (REDTEAM §1.2) [LIVE].
3. **A 2028 air pocket and late-cycle signs:** TrendForce's 2028 is +14% capex and +10% units; BofA's sell signal triggered; the leg's leaders issue equity (Hong Kong IPOs); good news is sold (Micron 12-17; China optics 10-30, [CN-SELL]); in 2000, optics names already 62% down fell another 95-97% [PRE].

### 5.2 Pre-mortem: December 2027, a 2x optics/networking position is down 70%

REDTEAM's judgment, conditional on the loss:

| Path | Probability | Earliest warning |
|---|---|---|
| No bust, a de-rating at high volatility: revenue grows, multiples fall toward memory's | 40% | visible now: live volatility 76-82%, beats sold; next test LITE and COHR ~02-02/03 |
| Order-cycle bust: double-ordering unwinds, guides of +40% or less | 35% | TSMC 01-14; APH, MSFT, META 01-27; GOOGL 02-03; AMZN 02-04 |
| Financing or rates shock | 15% | private-credit tenders ~12-21..23; CPI 01-13; FOMC 01-26/27; HY OAS above 4.61% |
| Residual: SAMR, NVIDIA legal, FCC, a fund closure | 10% | event-driven; no dates found |

### 5.3 What the thesis answers and what it cannot

| Bear point | Answered? |
|---|---|
| "AI demand is not real" | **Yes, for 2027:** cash capex, backlogs ($561B GCP, $677B Microsoft RPO, $578B AWS), booked supply, rising GPU rents |
| "Optics is not a bottleneck" | **Yes, for optics revenue;** no for AI deployment as a whole, where memory and packaging bind first |
| Double-ordering | **Partly:** backlogs and prepayments explain the inventory, but they are also what double-ordering looks like; open until inventory cover is read for two more quarters |
| Financing stress | **Partly:** contracted investment-grade GPU loans clear (DDTL 4.5), while neocloud corporate credit is priced as distressed; gated by HY OAS |
| Co-packaged optics | **For 2027, yes** (CPO ports small, scale-up stays copper); **for terminal value, no** |
| Leverage decay at 76-104% volatility | **No.** A thesis cannot lower volatility; only sizing can. Hence 1x or less (section 6) |
| Growth already priced | **No.** Multiples are not a thesis output; S2 (de-rated) carries 40% |
| The 2028 air pocket | **It agrees:** the thesis is a 2027 revenue view; the play must not depend on 2028 being revised up |
| Late-cycle signs | **No:** they are kill conditions (section 9) |
| Policy, legal, fund closures | **No:** event risks, handled by exits only |

### 5.4 Track errors corrected here (REDTEAM §2)

- The December survey is not washed out: cash fell to 3.5% (BofA's sell signal), and outside hedge funds positioning is "all-in", not "washed out" ([FMS]; corrected: the earlier wording was a paraphrase, not a quote); 3.5% is not a record low, December 2025's 3.3% was ([FMS-2025], 2025-12-16).
- TrendForce's 2027 figures are the 12-04 cut (~$1.46T, units +30%), not October's +60%.
- LITE's live lead is the MRVL deal spread; NVIDIA's CEO was reinstated on 11-22; AAOI's inventory cover (1.36 → 1.40) is not double-ordering evidence; ALAB's inventory days are flat over five quarters (115 → 113); NVIDIA networking "≥+156%" is [U].
- Valuation uses live closes; T4's synthetic 2x/3x paths are not used, because rule (1) forbids leveraged-fund returns.

---

## 6. Priors for the long-term play

**These priors are judgment, not tested.** They are a scenario table typed into `thesis_priors.py`; no return was
estimated from any price window, and they have no track record. They set expectations for sizing research; they are
not an output of the pre-registered study.

**Method** [J, C]:
- **Drift prior.** Each asset's 12-month expected return in excess of T-bills (m) is a mixture of three scenarios, weighted 35/40/25: S1 boom extends (2027 capex +50% or more, 2028 revised up, multiples hold); S2 delivered but de-rated (2027 as guided, 2028's slowdown priced in 2027, multiples compress); S3 bust (an order-cycle or financing break, capex growth cut, multiples halve). Each scenario has a 4-10 point spread; single names add 10 points of idiosyncratic spread (no stock-picking skill is claimed). The thesis leg gets S1 drifts of +65% (networking) and +75% (optics), the largest with the debt-funded clouds: if the boom extends, their earnings could roughly double in a year at a steady multiple. Most optics names already sit 35-84% below their 52-week highs [HI], while ANET made a 52-week high on 12-17.
- **Kelly with an estimation-error haircut.** L = (m − s)/(σ² + τ²), τ = the prior's standard deviation: the Kelly leverage of a one-year buy-and-hold position whose drift is uncertain, which fits a play that buys, holds and takes profit. Half Kelly = L/2. The task's formula without the haircut, (m − s)/σ², and the feasible optimum of `thesis_math.kelly_opt` (piecewise costs, cap 3) are computed too. Inputs: s = 0.5%, r = 4.40% (13-week bill, 2026-12-17), a generic 2x expense ratio of 0.95%.
- **Regimes.** Calm: the 25th percentile of rolling 63-session σ since 2021 or listing [HI]. Volatile: the latest 63-session σ to 2026-12-17 [HI]. Live: the 14 returns after 2026-11-27 [LIVE], noisy (SMH's leave-one-out range is 58-68%; REDTEAM T4-3). Every calm or volatile σ in sections 6.1-6.4, 7 and K10, and every Kelly value, hurdle, drag and price distribution computed from one, is therefore [HI] even where a table header omits the label (checker note). Pre-2019 calm 25th percentiles for reference [PRE]: QQQ 13.8%, SMH 19.1%, Nasdaq-100 14.7%, SOX 21.7%.

### 6.1 QQQ, SMH and the two baskets

The baskets are T4's equal-weight baskets, so LITE sits in the optics basket; as a single name (6.3) it takes the
networking profile, because it trades as 4.5 MRVL plus a deal spread (section 3.5).

| Asset | Drift prior: median [P10, P90], mean, τ (%) | σ calm / volatile / live (%) | Haircut Kelly full (half): calm | volatile | live | No haircut: calm / volatile | Boom-only (S1) Kelly: calm / volatile | Drift needed for full Kelly 1x: calm / volatile (%) | 2x-beats-1x drift hurdle: calm / volatile (%) |
|---|---|---|---|---|---|---|---|---|---|
| QQQ | +4.2 [-21, +22], +3.2, 15.8 | 16.0 / 33.8 / 32.2 | 0.53 (0.27) | 0.19 (0.10) | 0.21 | 1.05 / 0.24 | 7.1 / 1.68 | 5.6 / 14.4 | 5.1 / 18.4 |
| SMH | +1.9 [-44, +45], +4.2, 32.8 | 27.8 / 66.5 / 67.8 | 0.20 (0.10) | 0.07 (0.03) | 0.07 | 0.48 / 0.08 | 5.1 / 0.93 | 19.0 / 55.5 | 12.7 / 67.4 |
| Optics basket (EW COHR, LITE, FN, AAOI, CIEN) | -6.8 [-68, +81], +6.0, 55.9 | 37.9 / 104.4 / 86.8 | 0.12 (0.06) | 0.04 (0.02) | 0.05 | 0.38 / 0.05 | 4.8 / 0.68 | 46.2 / 140.7 | 23.0 / 164.8 |
| Networking basket (EW ANET, CRDO, MRVL, ALAB, CLS) | -2.5 [-57, +70], +7.0, 47.5 | 50.5 / 93.7 / 84.1 | 0.14 (0.07) | 0.06 (0.03) | 0.07 | 0.26 / 0.07 | 2.5 / 0.73 | 48.6 / 111.0 | 39.7 / 133.3 |

The drift prior's range is a range for the *expected* return. The realized 12-month excess return of the 1x asset is
wider, because volatility adds to it (lognormal model) [C]:

| Asset | Calm: P10 / median / P90 (%) | P(up), calm | Volatile: P10 / median / P90 (%) | P(up), volatile |
|---|---|---|---|---|
| QQQ | -26 / +3 / +37 | 0.62 | -41 / -2 / +60 | 0.52 |
| SMH | -45 / +1 / +78 | 0.55 | -71 / -17 / +122 | 0.43 |
| Optics basket (EW COHR, LITE, FN, AAOI, CIEN) | -61 / -5 / +154 | 0.50 | -90 / -40 / +192 | 0.36 |
| Networking basket (EW ANET, CRDO, MRVL, ALAB, CLS) | -64 / -7 / +141 | 0.49 | -86 / -32 / +176 | 0.38 |

The volatile-regime medians of SMH and the baskets (−17% to −40%) assume today's 63-session σ (66-104%) lasts a full
year; in a lognormal model the median log return sits σ²/2 below the log of the mean, so they are a stress case, not
a forecast.

**Sensitivity to the scenario weights** (haircut full Kelly, calm / volatile) [C]:
- Bullish (50/35/15): QQQ 1.60 / 0.56; SMH 0.82 / 0.26; optics 0.54 / 0.17; networking 0.47 / 0.20.
- Base (35/40/25): QQQ 0.53 / 0.19; SMH 0.20 / 0.07; optics 0.12 / 0.04; networking 0.14 / 0.06.
- Bearish (20/45/35): 0 everywhere; the means turn negative (QQQ −1.6%, SMH −6.3%, optics −12.2%, networking −8.5%).
- A 1.0% financing spread instead of 0.5% lowers the volatile values to 0.16, 0.06, 0.04 and 0.05.

### 6.2 Drift priors by profile (single names)

| Profile | S1 / S2 / S3 drift (%) | Median [P10, P90] (%) | Mean (%) | τ (%) | Names |
|---|---|---|---|---|---|
| networking | +65 / -5 / -55 | -1 [-58, +72] | +7.0 | 49 | ALAB, ANET, APH, CLS, CRDO, LITE, MRVL |
| optics | +75 / -10 / -65 | -6 [-69, +83] | +6.0 | 57 | AAOI, CIEN, COHR |
| platform | +22 / +3 / -22 | +5 [-25, +29] | +3.4 | 20 | AAPL, AMZN, BABA, CSCO, GOOGL, IBM, META, MSFT, TSLA |
| compute | +45 / +0 / -45 | +4 [-48, +52] | +4.5 | 36 | AMD, ARM, AVGO, INTC, MPWR, NVDA, NVTS, QCOM, RMBS, SITM |
| foundry_equip | +35 / +2 / -35 | +6 [-38, +42] | +4.3 | 29 | AMAT, AMKR, ASML, LRCX, TSM |
| memory | +45 / -5 / -55 | -1 [-58, +52] | +0.0 | 40 | MU, SNDK, STX, WDC |
| systems | +40 / -5 / -45 | -1 [-48, +47] | +0.7 | 35 | DELL, NTAP, SMCI |
| debt_funded_cloud | +75 / -15 / -75 | -10 [-79, +83] | +1.5 | 61 | APLD, CRWV, NBIS, ORCL |
| power | +45 / +0 / -50 | +4 [-53, +52] | +3.2 | 39 | BE, CEG, GEV, OKLO, SMR, VRT, VST |
| software | +30 / +0 / -35 | +3 [-38, +37] | +1.8 | 27 | ADBE, APP, CRM, CRWD, DOCN, NOW, PANW, PATH, PLTR, SNOW, SOUN, TEM, UPST |

### 6.3 Every single name with a long 2x fund in the universe (65)

"Justifies" reads haircut half Kelly against full Kelly: "~0" full below 0.25; "<1x (L)" full between 0.25 and 1;
"<=1x" only full reaches 1; "1x-2x" or "2x" half reaches that level.

| Name | Profile | Drift prior: median [P10, P90] (%) | σ calm / volatile / live (%) | Haircut Kelly full (half): calm | volatile | Boom-only (S1) Kelly, volatile | Drift needed for full Kelly 1x: calm / volatile (%) | Justifies: calm | volatile |
|---|---|---|---|---|---|---|---|---|---|
| ALAB | networking | -1 [-58, +72] | 85 / 120 / 112 | 0.07 (0.03) | 0.04 (0.02) | 0.45 | 97 / 167 | ~0 | ~0 |
| ANET | networking | -1 [-58, +72] | 39 / 70 / 57 | 0.17 (0.08) | 0.09 (0.04) | 1.26 | 39 / 74 | ~0 | ~0 |
| APH | networking | -1 [-58, +72] | 20 / 59 / 60 | 0.24 (0.12) | 0.11 (0.06) | 1.78 | 28 / 59 | ~0 | ~0 |
| CLS | networking | -1 [-58, +72] | 42 / 94 / 97 | 0.16 (0.08) | 0.06 (0.03) | 0.71 | 42 / 113 | ~0 | ~0 |
| CRDO | networking | -1 [-58, +72] | 62 / 119 / 111 | 0.11 (0.05) | 0.04 (0.02) | 0.45 | 62 / 166 | ~0 | ~0 |
| LITE | networking | -1 [-58, +72] | 40 / 113 / 78 | 0.16 (0.08) | 0.04 (0.02) | 0.50 | 40 / 152 | ~0 | ~0 |
| MRVL | networking | -1 [-58, +72] | 49 / 100 / 76 | 0.14 (0.07) | 0.05 (0.03) | 0.63 | 48 / 125 | ~0 | ~0 |
| AAOI | optics | -5 [-69, +83] | 78 / 124 / 101 | 0.06 (0.03) | 0.03 (0.01) | 0.48 | 94 / 186 | ~0 | ~0 |
| CIEN | optics | -6 [-69, +83] | 36 / 105 / 100 | 0.12 (0.06) | 0.04 (0.02) | 0.66 | 46 / 144 | ~0 | ~0 |
| COHR | optics | -6 [-69, +83] | 46 / 110 / 91 | 0.10 (0.05) | 0.04 (0.02) | 0.61 | 54 / 154 | ~0 | ~0 |
| AAPL | platform | +5 [-25, +29] | 21 / 21 / 19 | 0.35 (0.17) | 0.33 (0.17) | 3.68 | 9 / 9 | <1x (0.35) | <1x (0.33) |
| AMZN | platform | +5 [-25, +29] | 27 / 36 / 27 | 0.25 (0.13) | 0.17 (0.09) | 1.54 | 12 / 17 | <1x (0.25) | ~0 |
| BABA | platform | +5 [-25, +29] | 37 / 39 / 26 | 0.16 (0.08) | 0.15 (0.07) | 1.30 | 18 / 20 | ~0 | ~0 |
| CSCO | platform | +5 [-25, +29] | 18 / 46 / 44 | 0.40 (0.20) | 0.11 (0.06) | 0.95 | 8 / 26 | <1x (0.40) | ~0 |
| GOOGL | platform | +5 [-25, +29] | 26 / 43 / 47 | 0.27 (0.13) | 0.13 (0.06) | 1.07 | 11 / 23 | <1x (0.27) | ~0 |
| IBM | platform | +5 [-25, +29] | 20 / 34 / 50 | 0.37 (0.18) | 0.18 (0.09) | 1.65 | 8 / 16 | <1x (0.37) | ~0 |
| META | platform | +5 [-25, +29] | 31 / 49 / 43 | 0.21 (0.11) | 0.10 (0.05) | 0.84 | 14 / 29 | ~0 | ~0 |
| MSFT | platform | +5 [-25, +29] | 20 / 32 / 42 | 0.36 (0.18) | 0.20 (0.10) | 1.82 | 9 / 15 | <1x (0.36) | ~0 |
| TSLA | platform | +5 [-25, +29] | 47 / 56 / 61 | 0.11 (0.06) | 0.08 (0.04) | 0.65 | 27 / 36 | ~0 | ~0 |
| AMD | compute | +4 [-48, +52] | 44 / 98 / 97 | 0.12 (0.06) | 0.04 (0.02) | 0.46 | 33 / 110 | ~0 | ~0 |
| ARM | compute | +4 [-48, +52] | 53 / 101 / 96 | 0.10 (0.05) | 0.03 (0.02) | 0.43 | 42 / 116 | ~0 | ~0 |
| AVGO | compute | +4 [-48, +52] | 33 / 63 / 66 | 0.17 (0.08) | 0.07 (0.04) | 1.07 | 25 / 54 | ~0 | ~0 |
| INTC | compute | +4 [-48, +52] | 37 / 105 / 83 | 0.15 (0.07) | 0.03 (0.02) | 0.40 | 27 / 124 | ~0 | ~0 |
| MPWR | compute | +4 [-48, +52] | 42 / 90 / 95 | 0.13 (0.06) | 0.04 (0.02) | 0.54 | 31 / 95 | ~0 | ~0 |
| NVDA | compute | +4 [-48, +52] | 37 / 82 / 78 | 0.15 (0.07) | 0.05 (0.02) | 0.65 | 27 / 81 | ~0 | ~0 |
| NVTS | compute | +4 [-48, +52] | 75 / 111 / 99 | 0.06 (0.03) | 0.03 (0.01) | 0.35 | 71 / 138 | ~0 | ~0 |
| QCOM | compute | +4 [-48, +52] | 30 / 64 / 67 | 0.18 (0.09) | 0.07 (0.04) | 1.04 | 23 / 55 | ~0 | ~0 |
| RMBS | compute | +4 [-48, +52] | 39 / 89 / 78 | 0.14 (0.07) | 0.04 (0.02) | 0.55 | 29 / 94 | ~0 | ~0 |
| SITM | compute | +4 [-48, +52] | 63 / 109 / 114 | 0.08 (0.04) | 0.03 (0.02) | 0.37 | 53 / 133 | ~0 | ~0 |
| AMAT | foundry_equip | +6 [-38, +42] | 37 / 79 / 79 | 0.17 (0.09) | 0.05 (0.03) | 0.54 | 22 / 72 | ~0 | ~0 |
| AMKR | foundry_equip | +6 [-38, +42] | 43 / 88 / 83 | 0.14 (0.07) | 0.04 (0.02) | 0.44 | 27 / 87 | ~0 | ~0 |
| ASML | foundry_equip | +6 [-38, +42] | 33 / 54 / 52 | 0.19 (0.10) | 0.10 (0.05) | 1.14 | 20 / 38 | ~0 | ~0 |
| LRCX | foundry_equip | +6 [-38, +42] | 35 / 85 / 81 | 0.18 (0.09) | 0.05 (0.02) | 0.47 | 22 / 81 | ~0 | ~0 |
| TSM | foundry_equip | +6 [-38, +42] | 32 / 61 / 60 | 0.20 (0.10) | 0.08 (0.04) | 0.89 | 19 / 46 | ~0 | ~0 |
| MU | memory | -1 [-58, +52] | 39 / 96 / 89 | 0.00 (0.00) | 0.00 (0.00) | 0.47 | 32 / 110 | ~0 | ~0 |
| SNDK | memory | -1 [-58, +52] | 92 / 113 / 108 | 0.00 (0.00) | 0.00 (0.00) | 0.34 | 102 / 144 | ~0 | ~0 |
| STX | memory | -1 [-58, +52] | 33 / 96 / 98 | 0.00 (0.00) | 0.00 (0.00) | 0.48 | 28 / 109 | ~0 | ~0 |
| WDC | memory | -1 [-58, +52] | 37 / 95 / 89 | 0.00 (0.00) | 0.00 (0.00) | 0.49 | 31 / 106 | ~0 | ~0 |
| DELL | systems | -1 [-48, +47] | 31 / 99 / 92 | 0.01 (0.01) | 0.00 (0.00) | 0.40 | 22 / 111 | ~0 | ~0 |
| NTAP | systems | -1 [-48, +47] | 26 / 62 / 69 | 0.01 (0.01) | 0.00 (0.00) | 0.97 | 19 / 52 | ~0 | ~0 |
| SMCI | systems | -1 [-48, +47] | 61 / 85 / 89 | 0.01 (0.00) | 0.00 (0.00) | 0.53 | 50 / 86 | ~0 | ~0 |
| APLD | debt_funded_cloud | -10 [-79, +83] | 93 / 113 / 111 | 0.01 (0.00) | 0.01 (0.00) | 0.58 | 123 / 165 | ~0 | ~0 |
| CRWV | debt_funded_cloud | -11 [-79, +83] | 92 / 120 / 119 | 0.01 (0.00) | 0.01 (0.00) | 0.51 | 122 / 182 | ~0 | ~0 |
| NBIS | debt_funded_cloud | -10 [-79, +83] | 98 / 127 / 127 | 0.01 (0.00) | 0.01 (0.00) | 0.46 | 133 / 198 | ~0 | ~0 |
| ORCL | debt_funded_cloud | -10 [-79, +83] | 29 / 73 / 73 | 0.02 (0.01) | 0.01 (0.01) | 1.36 | 45 / 90 | ~0 | ~0 |
| BE | power | +4 [-53, +52] | 68 / 118 / 129 | 0.04 (0.02) | 0.02 (0.01) | 0.31 | 62 / 155 | ~0 | ~0 |
| CEG | power | +4 [-53, +52] | 34 / 59 / 59 | 0.10 (0.05) | 0.05 (0.03) | 1.20 | 27 / 51 | ~0 | ~0 |
| GEV | power | +4 [-53, +52] | 44 / 65 / 75 | 0.08 (0.04) | 0.05 (0.02) | 1.00 | 35 / 58 | ~0 | ~0 |
| OKLO | power | +4 [-53, +52] | 91 / 90 / 92 | 0.03 (0.01) | 0.03 (0.01) | 0.53 | 98 / 97 | ~0 | ~0 |
| SMR | power | +4 [-53, +52] | 61 / 85 / 80 | 0.05 (0.03) | 0.03 (0.02) | 0.61 | 52 / 87 | ~0 | ~0 |
| VRT | power | +4 [-53, +52] | 46 / 87 / 86 | 0.08 (0.04) | 0.03 (0.02) | 0.57 | 36 / 92 | ~0 | ~0 |
| VST | power | +4 [-53, +52] | 31 / 67 / 47 | 0.11 (0.06) | 0.05 (0.02) | 0.96 | 25 / 60 | ~0 | ~0 |
| ADBE | software | +3 [-38, +37] | 29 / 37 / 37 | 0.08 (0.04) | 0.06 (0.03) | 1.96 | 16 / 22 | ~0 | ~0 |
| APP | software | +3 [-38, +37] | 61 / 85 / 63 | 0.03 (0.01) | 0.02 (0.01) | 0.40 | 46 / 81 | ~0 | ~0 |
| CRM | software | +4 [-38, +37] | 27 / 39 / 34 | 0.08 (0.04) | 0.05 (0.03) | 1.77 | 15 / 23 | ~0 | ~0 |
| CRWD | software | +3 [-38, +37] | 41 / 67 / 86 | 0.05 (0.03) | 0.02 (0.01) | 0.64 | 25 / 53 | ~0 | ~0 |
| DOCN | software | +3 [-38, +37] | 54 / 100 / 73 | 0.03 (0.02) | 0.01 (0.01) | 0.29 | 38 / 108 | ~0 | ~0 |
| NOW | software | +3 [-38, +37] | 29 / 76 / 47 | 0.08 (0.04) | 0.02 (0.01) | 0.50 | 16 / 65 | ~0 | ~0 |
| PANW | software | +3 [-38, +37] | 33 / 65 / 77 | 0.07 (0.03) | 0.03 (0.01) | 0.68 | 19 / 50 | ~0 | ~0 |
| PATH | software | +3 [-38, +37] | 50 / 47 / 47 | 0.04 (0.02) | 0.04 (0.02) | 1.24 | 33 / 30 | ~0 | ~0 |
| PLTR | software | +3 [-38, +37] | 52 / 56 / 52 | 0.04 (0.02) | 0.03 (0.02) | 0.91 | 35 / 39 | ~0 | ~0 |
| SNOW | software | +3 [-38, +37] | 46 / 56 / 62 | 0.04 (0.02) | 0.03 (0.02) | 0.91 | 29 / 39 | ~0 | ~0 |
| SOUN | software | +3 [-38, +37] | 76 / 71 / 89 | 0.02 (0.01) | 0.02 (0.01) | 0.57 | 66 / 58 | ~0 | ~0 |
| TEM | software | +3 [-38, +37] | 66 / 87 / 89 | 0.02 (0.01) | 0.01 (0.01) | 0.38 | 51 / 84 | ~0 | ~0 |
| UPST | software | +3 [-38, +37] | 74 / 62 / 49 | 0.02 (0.01) | 0.03 (0.01) | 0.74 | 63 / 47 | ~0 | ~0 |

### 6.4 What leverage the priors justify

- **No asset justifies 1x of leverage, let alone 2x** [C, HI] (corrected: label [HI] added). Across 69 rows (4 aggregates, 65 names), full Kelly reaches 1x in no row in either regime, and half Kelly in none; full Kelly reaches even 0.25x in 7 rows when calm and 1 when volatile.
  - **Calm:** QQQ 0.53 (half 0.27), SMH 0.20 (0.10), optics 0.12 (0.06), networking 0.14 (0.07). The best single names are platforms: CSCO 0.40, IBM 0.37, MSFT 0.36, AAPL 0.35, GOOGL 0.27, AMZN 0.25. Thesis names: APH 0.24, ANET 0.17, LITE 0.16, CLS 0.16, MRVL 0.14, CIEN 0.12, CRDO 0.11, COHR 0.10, ALAB 0.07, AAOI 0.06.
  - **Volatile:** QQQ 0.19, SMH 0.07, the baskets 0.04-0.06; the best single name is AAPL at 0.33; thesis names 0.03-0.11.
  - Why: the thesis leg's mean is positive (+6-7%) but its spread (τ 48-57%) is as large as its volatility, and both enter the denominator.
- **Only a near-certain boom in a calm market justifies leverage.** Boom-only Kelly (S1 drift and spread) when calm: QQQ 7.1x, SMH 5.1x, optics 4.8x, networking 2.5x; at today's volatility 1.68x, 0.93x, 0.68x, 0.73x. The thesis gives the boom 35%, not certainty.
- **The bars today** [C, HI]: excess drift needed for full Kelly to reach 1x: QQQ 14%, SMH 56%, optics 141%, networking 111% a year. Excess drift needed for a 2x fund to out-grow 1x: QQQ 18%, SMH 67%, optics 165%, networking 133%.
- **For the spray** [I]: in a volatile regime no thesis asset justifies a leveraged fund; in a calm regime only index exposure approaches 1x, and only bullish weights take QQQ above 1x (1.60 full, 0.80 half); single-stock 2x funds on the thesis names are not justified in either regime. Any leverage must come from a tested rule that beats these priors on live data, not from the thesis.

---

## 7. Vehicles

- **Drag:** the yearly log growth a daily-reset L-times fund loses against L times its underlying's log growth at the underlying's σ: (L − 1)(r + s) + (L² − L)σ²/2 + ER. For inverse funds only the volatility and fee terms are counted. A formula; no fund price was used. σ proxies: QQQ (Nasdaq-100), SOXX (the two semiconductor indexes), SMH (VettaFi), XLK (Technology Select Sector), an equal-weight Magnificent 7; "n/a" means no proxy was priced, or the fund does not reset daily (MQQQ, QQQP). Drag at the 63-session σ uses prices inside the holdout [HI]; drag at the live σ uses only prices after 2026-11-27 [LIVE] (checker: labels added).
- **Facts:** assets, expense ratio and launch date from each fund's stockanalysis.com page, read 2026-12-18, via `letf_universe.csv`; ADV = 60-session average daily dollar volume from Yahoo [HI]. MicroSectors funds are BMO-issued ETNs (credit risk of the issuer).
- **Flags** for a $10k-$35k position: TOO SMALL (assets below $10M: closure risk); small ($10-25M); ILLIQUID (ADV below $1M, so $35k is more than 3.5% of a day); thin (ADV $1-3M).

### 7.1 Index and sector funds

| Fund | Underlying | L | Issuer | Assets ($M) | ADV 60d ($M) [HI] | ER (%) | Launch | Drag at 63-session / live σ (%/yr) | Flag |
|---|---|---|---|---|---|---|---|---|---|
| TQQQ | Nasdaq-100 | +3 | ProShares | 28,410.0 | 4,957.83 | 0.78 | 2010-02-09 | 45 / 42 | ok |
| QLD | Nasdaq-100 | +2 | ProShares | 10,890.0 | 514.92 | 0.89 | 2006-06-19 | 17 / 16 | ok |
| QID | Nasdaq-100 | -2 | ProShares | 276.1 | 453.32 | 0.95 | 2006-07-11 | 35 / 32 | ok |
| SQQQ | Nasdaq-100 | -3 | ProShares | 1,650.0 | 2,464.73 | 0.94 | 2010-02-09 | 70 / 63 | ok |
| QQQU | Indxx Magnificent 7 | +2 | Direxion | 43.7 | 1.93 | 0.98 | 2024-03-07 | 17 / 16 | thin |
| MAGX | Magnificent Seven basket | +2 | Roundhill | 49.8 | 2.46 | 0.95 | 2024-02-29 | 17 / 16 | thin |
| MQQQ | QQQ, monthly reset (not daily) | +2 | Tradr | 18.8 | 12.46 | 1.03 | 2024-09-03 | n/a | small |
| QQQP | QQQ, quarterly reset (not daily) | +2 | Tradr | 10.2 | 0.29 | 1.00 | 2024-09-30 | n/a | small, ILLIQUID |
| EQQQ | Nasdaq-100 Equal Weight | +2 | ProShares | 4.7 | 0.08 | 0.95 | 2026-07-21 | n/a | TOO SMALL, ILLIQUID |
| QQUP | Nasdaq-100 Mega | +2 | ProShares | 17.3 | 0.21 | 0.95 | 2025-06-10 | n/a | small, ILLIQUID |
| QQDN | Nasdaq-100 Mega | -2 | ProShares | 1.3 | 0.05 | 0.95 | 2025-06-10 | n/a | TOO SMALL, ILLIQUID |
| QQXL | Nasdaq-100 Top 30 | +2 | ProShares | 4.0 | 0.11 | 0.96 | 2025-08-13 | n/a | TOO SMALL, ILLIQUID |
| USD | Dow Jones US Semiconductors | +2 | ProShares | 1,310.0 | 64.76 | 0.94 | 2007-01-30 | 58 / 62 | ok |
| SSG | Dow Jones US Semiconductors | -2 | ProShares | 40.2 | 14.40 | 0.95 | 2007-01-30 | 158 / 169 | ok |
| SOXL | NYSE Semiconductor | +3 | Direxion | 12,160.0 | 11,304.79 | 0.75 | 2010-03-11 | 168 / 179 | ok |
| SOXS | NYSE Semiconductor | -3 | Direxion | 1,260.0 | 4,691.49 | 1.00 | 2010-03-11 | 316 / 337 | ok |
| SMHU | VettaFi Semiconductor (SMH) | +3 | MicroSectors (BMO) | 56.7 | 0.95 | 0.70 | 2026-08-05 | 143 / 148 | ILLIQUID |
| SMHD | VettaFi Semiconductor (SMH) | -3 | MicroSectors (BMO) | 26.1 | 0.10 | 0.70 | 2026-08-05 | 266 / 277 | ILLIQUID |
| TSXU | NYSE Semiconductor Top 5 EW | +2 | Direxion | 10.3 | 9.52 | 0.97 | 2025-10-01 | n/a | small |
| TSXD | NYSE Semiconductor Top 5 EW | -2 | Direxion | 1.9 | 0.27 | 0.99 | 2025-10-01 | n/a | TOO SMALL, ILLIQUID |
| TECL | S&P Technology Select Sector | +3 | Direxion | 2,540.0 | 150.42 | 0.87 | 2008-12-17 | 66 / 66 | ok |
| ROM | Technology Select Sector | +2 | ProShares | 832.9 | 7.96 | 0.93 | 2007-01-30 | 24 / 24 | ok |
| FNGU | NYSE FANG+ | +3 | MicroSectors (BMO) | 1,620.0 | 76.65 | 0.95 | 2025-02-19 | n/a | ok |
| FNGO | NYSE FANG+ | +2 | MicroSectors (BMO) | 575.7 | 0.52 | 0.95 | 2018-08-06 | n/a | ILLIQUID |
| FNGG | NYSE FANG+ | +2 | Direxion | 65.3 | 0.82 | 0.97 | 2021-09-30 | n/a | ILLIQUID |
| BULZ | Solactive FANG Innovation | +3 | MicroSectors (BMO) | 1,490.0 | 23.79 | 0.95 | 2021-08-20 | n/a | ok |
| AIBU | Solactive US AI & Big Data | +2 | Direxion | 13.7 | 0.37 | 0.96 | 2024-05-15 | n/a | small, ILLIQUID |
| AIBD | Solactive US AI & Big Data | -2 | Direxion | 9.8 | 0.80 | 1.05 | 2024-05-15 | n/a | TOO SMALL, ILLIQUID |
| AIQU | BITA AI Leaders Select | +3 | MicroSectors (BMO) | 7.9 | 0.23 | 0.95 | 2026-06-03 | n/a | TOO SMALL, ILLIQUID |
| AIQD | BITA AI Leaders Select | -3 | MicroSectors (BMO) | 29.4 | 0.10 | 0.95 | 2026-06-03 | n/a | ILLIQUID |
| UBOT | Indxx Global Robotics & AI | +2 | Direxion | 15.4 | 0.29 | 1.32 | 2018-04-19 | n/a | small, ILLIQUID |
| MEMT | active: three US memory makers | +2 | Tradr | 0.3 | 0.20 | 1.49 | 2026-12-01 | n/a | TOO SMALL, ILLIQUID |

### 7.2 Single-stock funds on the thesis names (long and inverse)

| Fund | Underlying | L | Issuer | Assets ($M) | ADV 60d ($M) [HI] | ER (%) | Launch | Drag at 63-session / live σ (%/yr) | Flag |
|---|---|---|---|---|---|---|---|---|---|
| AAOX | AAOI | +2 | Tradr | 33.9 | 79.68 | 1.49 | 2026-03-23 | 160 / 108 | ok |
| AAOZ | AAOI | -2 | Tradr | 4.5 | 22.39 | 1.49 | 2026-07-14 | 462 / 306 | TOO SMALL |
| LABX | ALAB | +2 | Tradr | 20.2 | 12.59 | 1.30 | 2025-08-11 | 149 / 131 | small |
| AMDL | AMD | +2 | GraniteShares | 482.6 | 171.94 | 1.87 | 2024-03-04 | 103 / 101 | ok |
| AMUU | AMD | +2 | Direxion | 38.9 | 16.54 | 1.06 | 2025-02-12 | 102 / 100 | ok |
| AMDG | AMD | +2 | Leverage Shares | 17.2 | 5.14 | 0.78 | 2025-01-24 | 102 / 100 | small |
| DAMD | AMD | -2 | Defiance | 13.6 | 63.03 | 1.30 | 2025-11-13 | 289 / 283 | small |
| AMZU | AMZN | +2 | Direxion | 280.6 | 57.58 | 0.99 | 2022-09-07 | 19 / 13 | ok |
| AMZZ | AMZN | +2 | GraniteShares | 38.1 | 3.96 | 1.15 | 2024-03-04 | 19 / 13 | ok |
| AMZO | AMZN | -2 | Tradr | 1.4 | 0.76 | 1.49 | 2026-03-23 | 40 / 23 | TOO SMALL, ILLIQUID |
| ANEL | ANET | +2 | Defiance | 11.8 | 1.08 | 1.45 | 2025-09-03 | 56 / 39 | small, thin |
| APHU | APH | +2 | Tuttle Capital Management | 0.7 | 0.09 | 1.50 | 2026-02-18 | 41 / 43 | TOO SMALL, ILLIQUID |
| AVL | AVGO | +2 | Direxion | 231.7 | 34.80 | 1.00 | 2024-10-10 | 46 / 49 | ok |
| AVGX | AVGO | +2 | Defiance | 146.6 | 17.39 | 1.31 | 2024-08-21 | 46 / 50 | ok |
| AVGG | AVGO | +2 | Leverage Shares | 54.2 | 5.08 | 0.76 | 2025-05-16 | 46 / 49 | ok |
| AVGU | AVGO | +2 | GraniteShares | 30.1 | 4.06 | 1.53 | 2025-07-15 | 47 / 50 | ok |
| CIEX | CIEN | +2 | Tradr | 0.9 | 0.28 | 1.49 | 2026-06-30 | 117 / 107 | TOO SMALL, ILLIQUID |
| CSEX | CLS | +2 | Tradr | 8.8 | 1.73 | 1.30 | 2025-11-12 | 95 / 100 | TOO SMALL, thin |
| COHX | COHR | +2 | Tradr | 63.6 | 28.05 | 1.49 | 2026-02-18 | 127 / 88 | ok |
| COHQ | COHR | -2 | Tradr | 6.7 | 2.86 | 1.49 | 2026-08-17 | 364 / 248 | TOO SMALL, thin |
| CRDU | CRDO | +2 | Tradr | 25.7 | 30.75 | 1.30 | 2025-09-15 | 148 / 129 | ok |
| CRWG | CRWV | +2 | Leverage Shares | 57.1 | 69.08 | 0.77 | 2025-08-11 | 151 / 147 | ok |
| CWVX | CRWV | +2 | Tradr | 26.2 | 25.39 | 1.30 | 2025-07-10 | 151 / 148 | ok |
| CRWU | CRWV | +2 | Tuttle Capital Management | 10.0 | 5.57 | 1.50 | 2025-07-25 | 151 / 148 | TOO SMALL |
| CORD | CRWV | -2 | Tuttle Capital Management | 42.7 | 99.90 | 1.50 | 2025-09-26 | 437 / 426 | ok |
| CSCL | CSCO | +2 | Direxion | 9.7 | 1.03 | 1.07 | 2025-06-25 | 27 / 25 | TOO SMALL, thin |
| GGLL | GOOGL | +2 | Direxion | 881.2 | 143.76 | 0.96 | 2022-09-07 | 25 / 28 | ok |
| GOOX | GOOGL | +2 | Tuttle Capital Management | 31.6 | 7.99 | 1.05 | 2024-01-11 | 25 / 28 | ok |
| GOU | GOOGL | +2 | GraniteShares | 17.5 | 3.62 | 1.18 | 2025-12-02 | 25 / 28 | small |
| GOOL | GOOGL | +2 | Leverage Shares | 11.3 | 2.31 | 0.99 | 2026-07-02 | 25 / 28 | small, thin |
| LITX | LITE | +2 | Tradr | 72.6 | 67.83 | 1.49 | 2026-01-26 | 134 / 67 | ok |
| LITU | LITE | +2 | Tuttle Capital Management | 2.0 | 1.43 | 1.50 | 2026-05-21 | 134 / 67 | TOO SMALL, thin |
| LITZ | LITE | -2 | Tradr | 1.3 | 24.02 | 1.49 | 2026-04-22 | 385 / 182 | TOO SMALL |
| METU | META | +2 | Direxion | 320.6 | 101.89 | 1.02 | 2024-06-05 | 30 / 25 | ok |
| FBL | META | +2 | GraniteShares | 153.9 | 16.66 | 1.05 | 2022-12-13 | 30 / 25 | ok |
| METQ | META | -2 | Tradr | 2.0 | 4.79 | 1.49 | 2026-08-17 | 75 / 58 | TOO SMALL |
| MVLL | MRVL | +2 | GraniteShares | 118.7 | 63.68 | 1.97 | 2025-03-03 | 108 / 64 | ok |
| MRVU | MRVL | +2 | Direxion | 44.5 | 15.28 | 0.97 | 2026-02-11 | 107 / 63 | ok |
| MRVQ | MRVL | -2 | Tradr | 0.5 | 0.75 | 1.49 | 2026-12-01 | 303 / 173 | TOO SMALL, ILLIQUID |
| MSFU | MSFT | +2 | Direxion | 233.6 | 86.67 | 0.98 | 2022-09-07 | 16 / 23 | ok |
| MSFL | MSFT | +2 | GraniteShares | 29.6 | 4.58 | 1.15 | 2024-03-04 | 17 / 23 | ok |
| MSFX | MSFT | +2 | Tuttle Capital Management | 8.9 | 1.02 | 1.05 | 2024-01-11 | 16 / 23 | TOO SMALL, thin |
| MUU | MU | +2 | Direxion | 1,540.0 | 698.39 | 1.01 | 2024-10-10 | 99 / 85 | ok |
| MULL | MU | +2 | GraniteShares | 199.2 | 107.01 | 1.68 | 2024-11-11 | 99 / 85 | ok |
| MUZ | MU | -2 | Defiance | 10.9 | 98.95 | 1.31 | 2026-06-08 | 279 / 237 | small |
| NBIL | NBIS | +2 | GraniteShares | 70.4 | 93.35 | 1.41 | 2025-10-07 | 167 / 167 | ok |
| NBIG | NBIS | +2 | Leverage Shares | 34.4 | 41.06 | 0.76 | 2025-10-27 | 166 / 166 | ok |
| NEBX | NBIS | +2 | Tradr | 34.0 | 44.62 | 1.30 | 2025-09-08 | 167 / 167 | ok |
| NBIZ | NBIS | -2 | Tradr | 29.5 | 61.81 | 1.49 | 2026-01-21 | 483 / 483 | ok |
| NVDL | NVDA | +2 | GraniteShares | 1,490.0 | 574.89 | 1.64 | 2022-12-13 | 74 / 67 | ok |
| NVDU | NVDA | +2 | Direxion | 222.6 | 64.63 | 0.92 | 2023-09-13 | 73 / 66 | ok |
| NVDX | NVDA | +2 | Tuttle Capital Management | 207.2 | 105.10 | 1.05 | 2023-10-18 | 73 / 66 | ok |
| NVDG | NVDA | +2 | Leverage Shares | 39.1 | 9.24 | 0.76 | 2024-12-13 | 73 / 66 | ok |
| NVDB | NVDA | +2 | ProShares | 6.3 | 1.49 | 0.95 | 2025-09-08 | 73 / 66 | TOO SMALL, thin |
| NVD | NVDA | -2 | GraniteShares | 73.5 | 423.54 | 1.30 | 2023-08-21 | 203 / 182 | ok |
| NVDQ | NVDA | -2 | Tuttle Capital Management | 28.2 | 75.25 | 1.05 | 2023-10-18 | 203 / 182 | ok |
| ORCX | ORCL | +2 | Defiance | 115.8 | 32.89 | 1.31 | 2025-02-06 | 59 / 60 | ok |
| ORCU | ORCL | +2 | Direxion | 84.8 | 29.52 | 0.97 | 2025-11-19 | 59 / 59 | ok |
| ORCZ | ORCL | -2 | Tradr | 6.7 | 5.22 | 1.49 | 2026-07-14 | 159 / 162 | TOO SMALL |
| TSMX | TSM | +2 | Direxion | 250.3 | 38.84 | 0.99 | 2024-10-03 | 43 / 42 | ok |
| TSMU | TSM | +2 | GraniteShares | 27.9 | 3.23 | 1.53 | 2024-11-11 | 44 / 43 | ok |
| TSMG | TSM | +2 | Leverage Shares | 20.8 | 1.74 | 0.76 | 2025-01-14 | 43 / 42 | small, thin |

### 7.3 Reading the tables

- **Index level is where leverage is cheapest** [HI]: QLD costs ~17% a year of log growth at QQQ's σ (34%), TQQQ ~45%; USD ~58% at SOXX's σ, SOXL ~168%; TECL ~66% and ROM ~24% at XLK's σ (43%). SMHU (3x SMH) costs ~143% and is ILLIQUID ($0.95M a day).
- **Optics and networking 2x funds cost 100-160% a year at 63-session σ** [HI]: LITX 134% (67% at LITE's live σ [LIVE]), COHX 127%, AAOX 160%, CRDU 148%, LABX 149%, MVLL 108% (ER 1.97%), MRVU 107%. ANEL (ANET) costs 56% but is small and thin. CIEX, APHU, CSEX, CSCL and LITU are TOO SMALL. Of the 109 long single-stock 2x funds on universe names, 31 are TOO SMALL or ILLIQUID [C].
- **Inverse single-stock funds** [HI] cost 159-483% a year at 63-session σ on the hardware and debt-funded cloud names (ORCZ to NBIZ) and 40-75% on AMZN and META (AMZO, METQ), and many are TOO SMALL; they are not hedges for this play.
- **The 1x alternatives:** QQQ (ER 0.18%), SMH (0.35%), and LYTE, the only US optics ETF ([LYTE], read 2026-12-18) [S]: $140.39M, ER 0.65%, launched 2026-08-06; COHR 24.1%, LITE 19.6%, an Innolight swap 13.6%, CIEN 10.6% plus a 6.3% CIEN swap, an Eoptolink swap 7.4%, FN 6.1%.
- **Product risks** [I]: LITE's 2x funds change underlying or close if MRVL-LITE closes; 44 funds in `letf_universe.csv` are closed or closing; small funds can liquidate at a bad time.
- **The repo's prior lesson** [HI]: from 2022-01 to 2025-06, holding the 2x single-stock funds grew 4.2% a year against 28.4% for their stocks ([LEARNED] §1.9).
- **If a tested rule ever calls for leverage**, the vehicles, in order of cost and liquidity: QLD then TQQQ; USD then SOXL; then the largest long fund per thesis name with ADV above $10M: NVDL, MUU, AMDL, GGLL, METU, MSFU, AMZU, TSMX, AVL, MVLL, LITX, COHX, AAOX, CRDU, LABX (small), ORCX, CRWG, NBIL.

---

## 8. Dated, falsifiable predictions

- Written to [`outputs/fy/thesis_predictions.csv`](../../../outputs/fy/thesis_predictions.csv) at made_utc
  **2026-12-18T07:52:33Z**, version `thesis-v1`, by [`thesis_predictions.py`](../code/thesis_predictions.py), which also
  computes every derived threshold (TSMC's December level, the big-4 bars, Amphenol's order bar, NVIDIA's guide top).
- The file is append-only from now on: a revision gets a new id and version; no row is edited.
- Probabilities are judgment [J]. A prediction resolves YES or NO from the named source; company figures use the
  company's own definitions; a prediction whose event has not happened by the resolution date (a delayed report, no
  figure given) resolves NO.
- 25 predictions: 9 demand, 3 financing, 7 bottleneck, 3 policy, 3 cycle. 13 resolve by 2027-03-03 (the next 11 weeks); the rest in 2027.
- **The 1.6T ramp has no clean public series:** Cignal AI's 3Q26 summary says only "multi-million units" ([CIGNAL-3Q]), and 2026 estimates run from more than 8.6M units to 32.8M ([36KR]). TH07-TH09 test the ramp through Lumentum's and Coherent's revenue and Lumentum's laser-driven margin.

| id | Statement | Resolves on | Source | p | Leg |
|---|---|---|---|---|---|
| TH01 | Korea's semiconductor exports for 2026-12-01..20 are up at least 200% year on year (Dec 1-10 was +243.8%; Dec 1-20 has 14 weekdays against 15 a year earlier). | 2026-12-23 | Korea Customs Service 1-20 December trade release (~2026-12-21), as reported by Yonhap or the Korea Times | 0.70 | demand |
| TH02 | TSMC's December 2026 net revenue is at least NT$546.1B. With October (NT$586.89B) and November (NT$561.91B) that meets the midpoint of its Q4 guide (US$53.3B) at the guide's 31.8 NT$/US$. | 2027-01-13 | TSMC December 2026 monthly revenue report / 6-K (~2027-01-08..11), pr.tsmc.com | 0.60 | demand |
| TH03 | TSMC guides 2027 capital expenditure with a midpoint (or single figure) of at least US$80B (2026: US$60-64B; brokers' October forecasts US$83-90B). NO if no 2027 figure is given. | 2027-01-19 | TSMC Q4-2026 earnings release, call and 6-K (~2027-01-14), investor.tsmc.com | 0.45 | demand |
| TH04 | The FOMC raises the federal funds target range at its 2027-01-26/27 meeting (Polymarket priced a 25bp hike at 0.825 on 2026-12-18). | 2027-01-28 | FOMC statement, federalreserve.gov (2027-01-27) | 0.80 | policy |
| TH05 | Amphenol's Q4-2026 book-to-bill (orders / net sales) is at least 1.10 (Q3-2026: 1.19; at the US$10.4B sales-guide midpoint that needs orders of at least US$11.44B). | 2027-02-01 | Amphenol Q4-2026 earnings release (2027-01-27, date verified) | 0.60 | cycle |
| TH06 | Meta's first full-year 2027 capital-expenditure outlook has a midpoint (or single figure) of at least US$200B (2026 outlook: US$135-145B; JPMorgan expects about US$255B). NO if no 2027 figure is given. | 2027-02-05 | Meta Q4-2026 earnings release and prepared remarks (~2027-01-27), investor.atmeta.com | 0.60 | demand |
| TH07 | Lumentum guides FQ3 FY27 (quarter to about March 2027) revenue with a midpoint of at least US$1.85B (FQ2 guide: US$1.575-1.625B). NO if no revenue guide is given. | 2027-02-09 | Lumentum FQ2 FY27 earnings release / 8-K (~2027-02-02) | 0.50 | bottleneck |
| TH08 | Lumentum's GAAP gross margin for FQ2 FY27, (revenue - cost of sales) / revenue, is at least 51.0% (FQ1 FY27: 51.0%). | 2027-02-09 | Lumentum FQ2 FY27 earnings release / 10-Q (~2027-02-02) | 0.70 | bottleneck |
| TH09 | Coherent reports FQ2 FY27 revenue of at least US$2.65B (guide US$2.55-2.75B). | 2027-02-10 | Coherent FQ2 FY27 earnings release / 8-K (~2027-02-03) | 0.70 | bottleneck |
| TH10 | Alphabet's first full-year 2027 capital-expenditure outlook has a midpoint (or single figure) of at least US$300B (2026 outlook: US$195-205B). NO if no 2027 figure is given. | 2027-02-10 | Alphabet Q4-2026 earnings call and release (~2027-02-03), abc.xyz/investor | 0.45 | demand |
| TH11 | Big-4 (MSFT, GOOGL, AMZN, META) cash purchases of property and equipment for calendar Q4-2026 total less than US$246.3B, i.e. year-on-year growth below Q3-2026's +107.6% (Q4-2025: US$118.6B). | 2027-02-12 | 10-K/10-Q cash-flow statements via SEC XBRL (PaymentsToAcquirePropertyPlantAndEquipment or PaymentsToAcquireProductiveAssets, as in research/fy/results/thesis_math_xbrl_signals.csv; Microsoft FQ2 FY27 for Oct-Dec) | 0.65 | demand |
| TH12 | Arista reports Q4-2026 revenue of at least US$4.00B (guide US$3.9-4.0B). | 2027-02-17 | Arista Q4-2026 earnings release (~2027-02-09..11) | 0.65 | bottleneck |
| TH13 | NVIDIA reports FQ4 FY27 revenue of at least US$133.9B (the top of its US$130B +/-3% guide). | 2027-03-03 | NVIDIA FQ4 FY27 press release / 8-K (~2027-02-24) | 0.50 | demand |
| TH14 | Broadcom reports FQ1 FY27 AI semiconductor revenue of at least US$26.0B (its guide; FQ4 FY26: US$22.3B). | 2027-03-10 | Broadcom FQ1 FY27 earnings release (2027-03-03, date verified) | 0.75 | bottleneck |
| TH15 | Ciena reports FQ1 FY27 revenue of at least US$1.85B (its guide). | 2027-03-18 | Ciena FQ1 FY27 earnings release / 8-K (~2027-03-04..11) | 0.60 | bottleneck |
| TH16 | Oracle's purchases of property and equipment for FQ3 FY27 (Dec 2026-Feb 2027) are at most US$20.0B (FQ2: US$30.8B; the reaffirmed FY27 guide of US$90-95B leaves US$30.7-35.7B for the second half). | 2027-03-24 | Oracle FQ3 FY27 earnings release / 10-Q (~mid-March 2027) | 0.55 | financing |
| TH17 | The Census M3 3-month book-to-bill of nondefense communications equipment (3-month sum of A34DNO / 3-month sum of A34DVS) is below 1.00 in at least one month from 2026-11 through 2027-04 (2026-10: 1.048; 2026-06 peak: 1.086). | 2027-06-15 | FRED series A34DNO and A34DVS, vintage of 2027-06-15 | 0.40 | cycle |
| TH18 | The ICE BofA US High Yield OAS is above 4.61% on at least one day from 2026-12-21 through 2027-06-30 (3.89% on 2026-12-16). | 2027-07-02 | FRED series BAMLH0A0HYM2 | 0.25 | financing |
| TH19 | At least one of S&P, Moody's or Fitch rates Oracle's senior unsecured debt below investment grade (BB+/Ba1 or lower) by 2027-06-30 (now BBB- / Baa2 negative / BBB; Polymarket 0.215 on 2026-12-11 (unverified)). | 2027-07-01 | Rating-agency releases or Oracle SEC filings | 0.20 | financing |
| TH20 | The FCC adopts a final rule or order (not a proposal) that bars new equipment authorizations or imports of optical transceivers from Chinese manufacturers by 2027-06-30. | 2027-07-01 | FCC EDOCS and the Federal Register | 0.12 | policy |
| TH21 | An equal-weight buy-and-hold basket of COHR, LITE, FN, AAOI and CIEN returns less than SMH from the 2026-12-17 close to the 2027-06-30 close (adjusted closes, dividends included). | 2027-07-01 | Yahoo Finance adjusted closes (live window, after the holdout) | 0.55 | bottleneck |
| TH22 | NVIDIA reports FQ2 FY28 (quarter to about late July 2027) revenue of at least US$160B. | 2027-09-08 | NVIDIA FQ2 FY28 press release / 8-K (~late August 2027) | 0.55 | demand |
| TH23 | Big-4 cash purchases of property and equipment for January-September 2027 total at least US$695.4B (1.40x the US$496.7B of 9M-2026). | 2027-11-10 | 10-K/10-Q cash-flow statements via SEC XBRL (PaymentsToAcquirePropertyPlantAndEquipment or PaymentsToAcquireProductiveAssets, as in research/fy/results/thesis_math_xbrl_signals.csv; Microsoft FQ3 FY27-FQ1 FY28 for Jan-Sep) | 0.65 | demand |
| TH24 | Marvell's acquisition of Lumentum is completed (closing announced) by 2027-12-31 (Marvell targets end-CY2027; 1H CY2028 at announcement). | 2027-12-31 | Marvell or Lumentum press release / 8-K | 0.30 | policy |
| TH25 | SMH's closing price on 2027-12-17 is above US$468.28 (its 2026-12-17 close). | 2027-12-20 | Nasdaq / Yahoo Finance closing price of SMH on 2027-12-17 | 0.48 | cycle |

Notes on the less obvious probabilities [J]:
- **TH02 (0.60).** November was 4.3% below October; December can be up to NT$15.8B (2.8%) below November and still meet the guide midpoint at 31.8 NT$/US$ [C]. A stronger NT$ than the guide's rate lowers the NT$ figure for the same US$ revenue.
- **TH03 (0.45).** Brokers expect $83-90B ([TSM-BROKERS]), but TSMC called itself "prudent" on 2027 ([TSM-TNW]).
- **TH11 (0.65).** To match Q3's +107.6% y/y, Q4 cash capex must rise 22.0% q/q, Q3's own pace (+22.3%, after +27.2% in Q2); a Q4 flat at Q3's level would be +70% y/y [C]. Amazon's "about $220B" for 2026, if confirmed, implies a lower Q4 (T3 §1.2).
- **TH16 (0.55).** Oracle's own capex must roughly halve for its reaffirmed guide to hold; a quarter above $20B would mean the shift to customer and vendor financing is slower than planned.
- **TH21 (0.55).** The de-rating path (S2, 40%) and the bust (25%) favor SMH; the live-window rebound favors optics.

Checker notes on the predictions (2026-12-18, [VERIFY](../thesis/VERIFY.md); the table rows above are unchanged except
TH19's "(unverified)" marker; the CSV keeps every original value and carries a new `check` column):
- All 25 are resolvable from the named public source by their dates, and none had resolved at 2026-12-18 08:45Z.
- **TH13 (0.50) looks low** for the evidence here: NVIDIA's FQ3 revenue ($115.8B) beat its own guide midpoint ($108B)
  by 7.3%, while TH13 needs the FQ4 midpoint beaten by 3.0% (+15.6% on FQ3) [C]; the note gives no reason for 0.50.
- **TH19:** the cited Polymarket price (0.215, 2026-12-11) could not be found (unverified); the only Oracle rating
  market found through Quiver on 2026-12-18 asks about any downgrade before 2028, not a cut to junk. p = 0.20 rests on
  judgment alone; the ratings (Baa2 negative / BBB- / BBB) are verified.
- **TH11:** if any of the four 10-K/10-Q filings is not on EDGAR by 02-12 (Amazon reports ~02-04, tentative), the
  named XBRL source is incomplete and by the rule above the row would resolve NO on a technicality; each company's
  earnings release carries the same cash-flow line.

---

## 9. Kill conditions

Each condition is observable and dated. The action applies to the thesis sleeve. Inverse funds only as a small,
short-dated hedge on an index (QID or SQQQ, 32-70% a year of drag at QQQ's σ), never single-stock inverses (section 7.3).

| # | Kill condition | Threshold | Where and when | Action |
|---|---|---|---|---|
| K1 | 2027 capex guides disappoint | two or more of MSFT, GOOGL, AMZN, META guide 2027 capex growth of +40% or less | releases 2027-01-27..02-04 | de-lever to 1x or less; no new leveraged entries; halve optics and networking single names |
| K2 | Reported capex rolls over | big-4 Q4-2026 cash capex growth below +60% y/y, or a second TrendForce cut to 2027 | 10-K XBRL by ~02-12; TrendForce | cash for optics and networking names; QQQ at 1x or less |
| K3 | The order book turns | M3 3-month book-to-bill below 1.00, or Amphenol book-to-bill below 1.0 | monthly M3; APH 2027-01-27 | 1x at most; exit module makers (AAOI, FN, COHR) |
| K4 | Double-ordering confirmed | inventory cover up two quarters running at two of COHR, CRDO, ALAB, AAOI, or a disclosed cancellation or push-out | Q4 and Q1 filings | exit optics single names; index at 1x or less |
| K5 | Bottleneck pricing breaks | LITE's GAAP gross margin falls q/q, COHR cites price pressure, or two sources confirm a 1.6T price cut | 2027-02-02/03; press | exit laser and module names; switching and silicon at 1x or less |
| K6 | Good news sold | a beat-and-raise met with a next-day fall of more than 5% at two of LITE, COHR, ANET | 2027-02-02..02-11 | no leverage on the leg for a quarter (pre-mortem path 1) |
| K7 | Credit breaks | HY OAS 5-day average above 4.61%; a first-time gate at a large private-credit fund; a GPU financing pulled or priced above 8%; Oracle cut to junk | daily and event-driven | cash for the AI sleeve; an index inverse hedge of at most 10% of the sleeve, reviewed weekly |
| K8 | Rates bite | a January hike with guidance for more, plus a 30y above 5.67% or a 10y real yield of 3.0% or more | 2027-01-27; daily | de-lever to 1x or less |
| K9 | Policy or legal shock | SAMR blocks MRVL-LITE; China restricts indium or InP exports; NVIDIA restates or faces charges | event-driven | exit the affected names (LITE funds; optics; NVDA-linked leverage) |
| K10 | Volatility spikes | the held underlying's 63-session σ doubles from entry or exceeds 100% | daily | cut to the haircut Kelly of section 6 (today 0.04-0.19x for the aggregates [HI], i.e. 1x or less) |
| K11 | The fund degrades | assets below $10M, ADV below $1M, or a closure notice | issuer notices | move to the stock, or to a larger fund on the same underlying |
| — | **Thesis reversed** | K1 + K2 + K7 together (a capex cut with credit stress) | — | cash, plus a small index inverse hedge held for days or weeks, not months; re-enter only through tested rules |

**What would raise the scenario weights** (not the leverage): 2027 guides of +55% or more; TrendForce raising 2027
units back above 35%; HY OAS below 3.5%; optics beats met with buying; basket volatility below 50% for a quarter.
Even then, at σ = 0.6 a 2x fund only matches 1x at about 42% log return a year (REDTEAM §1.1).

---

## 10. How the thesis enters the pre-registered study

1. **The thesis sets the universe tags and the priors; tested rules do the sizing.** The policy F (buy or not, how much, which leverage) and the take-profit y come from rules fitted on 1986-2018 and read once on the 2019-01-02..2026-11-27 holdout. This note sets no F and no y.
2. **Thesis-informed rules are graded on live data only.** This note was written with knowledge of 2019-2026 prices [HI], so any rule that uses its tags, priors or kill conditions is graded only on data after 2026-11-27 and never claims a holdout result.
3. **The priors are a declared input, not a fitted one.** They may enter a live-graded rule as a version-stamped prior (thesis-v1, 2026-12-18) with the haircut of section 6; they enter no holdout-graded rule; changing them creates thesis-v2 with a date, and earlier results stay attached to v1.
4. **The kill conditions are monitors.** A live-graded rule may use them as declared exits; their effect is reported apart from the rule's own signal.
5. **The predictions are scored** from `outputs/fy/thesis_predictions.csv` with Brier scores per leg and overall as they resolve; a leg whose Brier score is worse than 0.25 (the score of always saying 0.5) by mid-2027 is flagged for review.
6. **Hygiene kept here:** no leveraged-fund or trading-rule return was computed; volatility, drawdowns and ADV that touch 2019-01-02..2026-11-27 are labelled [HI]; index analogs use pre-2019 data [PRE]. (Checker, 2026-12-18: true of this note, `thesis_priors.py` and `thesis_predictions.py` once the missing [HI] labels were added; but `thesis_math.py`, which `thesis_priors.py` imports, also builds synthetic daily-reset 2x/3x index paths on pre-2019 data and writes their total returns to `thesis_math_synthetic.csv` for T4, which rule (1) as worded ("over any period") forbids. No holdout price is used there; see [VERIFY](../thesis/VERIFY.md).)
   Decision (2026-12-18, after the check): recorded as a disclosed exception, not deleted. The synthetic paths use only
   pre-2019 bars, which are the study's own development window (1986-2018) and which its control `control_hold_fund`
   will compute anyway; no holdout price is involved. No rule in the study may cite these numbers as evidence, and
   TH13's probability stays at 0.50 despite the checker's flag, because the predictions file is append-only.

---

## Sources

Repo files: [T1](../thesis/T1_legs.md), [T2](../thesis/T2_optics.md), [T3](../thesis/T3_demand_financing_policy.md),
[T4](../thesis/T4_history_gametheory.md), [REDTEAM](../thesis/REDTEAM.md), [LEARNED](LEARNED.md),
[`letf_universe.csv`](../results/letf_universe.csv), [`thesis_priors.py`](../code/thesis_priors.py),
[`thesis_predictions.py`](../code/thesis_predictions.py), [`thesis_math.py`](../code/thesis_math.py). The track notes
hold further links for facts cited by section number.

- [GOOGL] Alphabet 10-Q, Q3 2026, filed 2026-10-29 (corrected from 10-28). [META] Meta 10-Q, Q3 2026, filed 2026-10-22 (corrected from 10-21). [AMZN] Amazon 10-Q, Q3 2026, filed 2026-10-30 (corrected from 10-29). [MSFT] Microsoft 10-Q, FQ1 FY27, filed 2026-10-28.
- [MSFT-Q1] Microsoft FY27 Q1 earnings, 2026-10-28. [GOOGL-Q3] Alphabet Q3 2026 call transcript (call 2026-10-28), posted 2026-10-29. [GOOGL-LETTER] Alphabet CEO letter, 2026-10-28. [META-Q3] Meta Q3 2026 prepared remarks, October 2026 (PDF dated 2026-10-21). [AMZN-Q3] The Next Web on Amazon Q3 2026, 2026-10-31 (corrected from 10-29). [JPM-META] TIKR on JPMorgan's Meta 2027 capex view, 2026-11-30.
- [ORCL-FQ2] Oracle FQ2 FY27 release, 2026-12-14. [ORCL-10Q] Oracle 10-Q, filed 2026-12-15. [ORCL-FWP] Oracle free-writing prospectus, 2026-11-02.
- [TSM-OCT] TSMC October 2026 revenue report, 2026-11-10. [TSM-NOV] TSMC November 2026 revenue, 6-K, 2026-12-10. [TSM-Q3] TSMC Q3 2026 results with Q4 guidance, 6-K, 2026-10-15. [TSM-TNW] The Next Web on TSMC Q3 2026, 2026-10-17. [TSM-BROKERS] TrendForce on brokers' TSMC capex forecasts, 2026-10-16.
- [NVDA-8K-RES] NVIDIA 8-K, CEO resignation, filed 2026-11-12. [NVDA-8K-REIN] NVIDIA 8-K, CEO reinstated, filed 2026-11-23. [NVDA-TNW] The Next Web on NVIDIA's material weaknesses, 2026-12-05. [NVDA-DCK] Data Center Knowledge on NVIDIA's $118B of guarantees, 2026-11-18 (corrected from ~12-09). [NVDA-10Q] NVIDIA 10-Q, FQ3 FY27 (quarter to 2026-10-25), filed 2026-12-09. [NVDA-SR] StorageReview on Spectrum-X Photonics, 2026-08-15. [NVDA-SUPPLY] NVIDIA supply-chain release, 2026-10-21. [NVDA-LITE] NVIDIA-Lumentum release, 2026-03-02. [NVDA-COHR] NVIDIA-Coherent release, 2026-03-02. [NVDA-TIGER] Tiger Brokers on NVIDIA's FQ3 FY27 call, 2026-11-18. [MU-FQ1] Micron FQ1 FY27 release (8-K exhibit 99.1), 2026-12-17. [ANT-424B4] Anthropic, PBC prospectus (424B4), filed 2026-11-19. [CRDO-10Q] Credo 10-Q for the quarter to 2026-10-31, filed 2026-12-02.
- [AVGO-CALL] Broadcom FQ4 FY26 call transcript, posted 2026-12-09. [LITE-TOMS] Tom's Hardware on Lumentum and InP, 2026-07-31. [COHR-CALL] Coherent FQ1 FY27 call transcript, 2026-11-04. [COHR-TIKR] TIKR on Coherent's booked-out 2027, last updated 2026-12-15 (corrected from 12-14). [CIEN-PR] Ciena FQ4 FY26 release, 2026-12-10. [CIEN-SDX] SDxCentral on Ciena, 2026-12-11. [FN-PR] Fabrinet FQ1 FY27 release, 2026-11-02. [ANET-CALL] Arista Q3 2026 call transcript, 2026-11-03. [ANET-MB] MarketBeat on Arista's 2027 AI revenue, 2026-12-07. [APH-Q] Amphenol Q3 2026 results, 2026-10-28. [MRVL-LITE-8K] Marvell-Lumentum merger release, 2026-11-02. [MRVL-CALL] Marvell FQ3 FY27 call transcript (call 2026-12-01), posted 2026-12-02.
- [CN-Q3] InnovestX on Innolight, Eoptolink and TFC 3Q26, 2026-10-30. [CN-SELL] Caixin on China optical-module stocks, 2026-10-30. [INNO-IPO] Caixin on Innolight's Hong Kong debut, 2026-07-31. [EOPT-IPO] The Next Web on Eoptolink's filing, 2026-07-17. [36KR] 36kr, "Seven turning points of optical modules", 2026-09-27 (republished from Semiconductor Industry Observer; cites Goldman Sachs, Morgan Stanley, LightCounting and Innolight's interim report; read 2026-12-18).
- [TF-1204] TrendForce, 2027 cloud capex, 2026-12-04. [TF-OCT] TrendForce, 2026-27 cloud capex, 2026-10-14. [TF-1102] TrendForce, AI networking, 2026-11-02. [TF-INP] TrendForce, InP shortage, 2026-08-06. [TF-CN] TrendForce, Chinese optics supply, 2026-08-05. [TF-LASER] TrendForce, laser capacity, 2026-06-03. [TF-FIBER] TrendForce, fiber shortage, 2026-10-19. [LC-OCT] Lightwave on LightCounting, 2026-10-08. [LC-MAR] Lightwave on LightCounting, 2026-03-10. [CIGNAL-3Q] Cignal AI 3Q26 summary, 2026-12-08 (read 2026-12-18). [DELLORO] EconoTimes on Dell'Oro 3Q26, 2026-12-10. [TIKR-1212] TIKR on 2027 capex forecasts, 2026-12-12.
- [OPENAI-WSJ] WSJ via Yahoo Finance on OpenAI revenue, 2026-12-05. [OPENAI-REV] OpenAI and bank resistance, 2026-12-16. [NSCALE] TechCrunch on Nscale, 2026-12-10. [APOLLO] CNBC on private-credit withdrawal limits, 2026-06-23. [CRWV-BONDS] investingLive on CoreWeave bonds, 2026-10-15. [CRWV-DDTL] CoreWeave DDTL 4.5 release, 2026-12-14. [CRWV-META] Dealroom on CoreWeave's Meta-linked GPU loan, 2026-11-30.
- [FRED-HY] FRED HY OAS (read to 2026-12-16). [FRED-REAL] FRED 10-year TIPS yield (read to 2026-12-16). [FRED-DFF] FRED effective fed funds. [FED-1209] FOMC statement, 2026-12-09. [FED-SEP] FOMC projections, 2026-12-09. [POLY-JAN] Polymarket, January 2027 Fed decision (read via Quiver 2026-12-18 07:30Z). [BLS-CPI] BLS CPI for November 2026, 2026-12-10. [TSY] US Treasury yield curve (read for 2026-12-17).
- [BIS-MOFO] Morrison Foerster on the BIS rule, 2026-11-19. [DJ-FCC] Dow Jones via Morningstar on a possible import ban, 2026-08-05. [SCMP-FCC] SCMP on the FCC rules update (date not confirmed). [CHINATALK] ChinaTalk on the FCC and transceivers, 2026-10-07. [INDIUM] Business Standard on indium exports, 2026-06-19. [EY-232] EY on the Section 232 proclamation, 2026-01-15 (corrected from 02-09; "2026-0209" in the URL is not a date). [PJM] PJM 2028/29 auction, 2026-07-14. [FCC-WCCF] Wccftech on Microsoft and the FCC proposal, 2026-11-11.
- [CENSUS-M3] Census M3 survey. [FMS] investingLive on the BofA December survey, 2026-12-15. [FMS-2025] Yahoo Finance on the December 2025 survey, 2025-12-16. [KOREA] Korea Times on December 1-10 exports, 2026-12-11. [RICHMOND] Richmond Fed Economic Quarterly, fall 2003. [RHK-2002] Lightwave on RHK carrier capex, 2002-02-01. [LYTE] stockanalysis.com LYTE page, read 2026-12-18.

[GOOGL]: https://www.sec.gov/Archives/edgar/data/1652044/000165204426000084/
[META]: https://www.sec.gov/Archives/edgar/data/1326801/000162828026066773/
[AMZN]: https://www.sec.gov/Archives/edgar/data/1018724/000101872426000040/
[MSFT]: https://www.sec.gov/Archives/edgar/data/789019/000119312526436133/
[MSFT-Q1]: https://www.microsoft.com/en-us/investor/events/fy-2027/earnings-fy-2027-q1
[GOOGL-Q3]: https://www.fool.com/earnings/call-transcripts/2026/10/29/alphabet-googl-q3-2026-earnings-call-transcript/
[GOOGL-LETTER]: https://blog.google/company-news/inside-google/message-ceo/alphabet-earnings-q3-2026/
[META-Q3]: https://s21.q4cdn.com/399680738/files/content_files/META-Q3-2026-Prepared-Remarks.pdf
[AMZN-Q3]: https://thenextweb.com/news/amazon-q3-earnings-aws-39-free-cash-flow-2027-capex
[JPM-META]: https://www.tikr.com/blog/jpmorgan-sees-metas-2027-capex-hitting-255-billion-up-78-thats-a-big-problem-for-its-free-cash-flow
[ORCL-FQ2]: https://www.prnewswire.com/news-releases/oracle-announces-strong-q2-results-beating-revenue-guidance-by-nearly-1-billion-302966986.html
[ORCL-10Q]: https://www.sec.gov/Archives/edgar/data/1341439/000119312526497485/
[ORCL-FWP]: https://www.sec.gov/Archives/edgar/data/1341439/000119312526443918/d87441dfwp.htm
[TSM-OCT]: https://pr.tsmc.com/english/news/3349
[TSM-NOV]: https://www.sec.gov/Archives/edgar/data/0001046179/000104617926000870/tsm-revenue20261210.htm
[TSM-Q3]: https://www.sec.gov/Archives/edgar/data/0001046179/000104617926000726/a3q26e_withguidancexfinal.htm
[TSM-TNW]: https://thenextweb.com/news/tsmc-q3-2026-record-profit-prudent-2027
[TSM-BROKERS]: https://www.trendforce.com/news/2026/10/16/news-after-tsmcs-3q26-earnings-key-brokerage-takeaways-as-2028-capex-forecasts-reach-us105b/
[NVDA-8K-RES]: https://www.sec.gov/Archives/edgar/data/1045810/000104581026000082/
[NVDA-8K-REIN]: https://www.sec.gov/Archives/edgar/data/1045810/000104581026000090/
[NVDA-TNW]: https://thenextweb.com/news/nvidia-material-weaknesses-10-q-delay-puri-board-investigation
[NVDA-DCK]: https://www.datacenterknowledge.com/data-center-chips/nvidia-ai-surge-comes-with-118-billion-in-guarantees
[NVDA-SR]: https://www.storagereview.com/news/nvidia-spectrum-x-ethernet-photonics-enters-full-production-with-4x-fewer-lasers-and-a-five-vendor-cpo-supply-chain
[NVDA-SUPPLY]: https://nvidianews.nvidia.com/news/nvidia-and-supply-chain-partners-expand-capacity-to-accelerate-ai-infrastructure-buildout
[NVDA-LITE]: https://nvidianews.nvidia.com/news/nvidia-announces-strategic-partnership-with-lumentum-to-develop-state-of-the-art-optics-technology
[NVDA-COHR]: https://nvidianews.nvidia.com/news/nvidia-and-coherent-announce-strategic-partnership-to-develop-optics-technology-to-scale-next-generation-data-center-architecture
[NVDA-10Q]: https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000101/nvda-20261025.htm
[MU-FQ1]: https://www.sec.gov/Archives/edgar/data/0000723125/000072312526000042/a2027q1ex991-pressrelease.htm
[ANT-424B4]: https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm
[CRDO-10Q]: https://www.sec.gov/Archives/edgar/data/1807794/000162828026076748/crdo-20261031.htm
[MRVL-CALL]: https://singjupost.com/marvell-technology-q3-fy2027-earnings-call-transcript/
[TF-OCT]: https://www.trendforce.com/presscenter/news/20261014-13269.html
[CRWV-META]: https://dealroom.co/news/177115-coreweave-launches-4-3b-gpu-backed-loan-for-meta-buildout/
[FCC-WCCF]: https://wccftech.com/microsoft-fights-trump-administration-ban-chinese-optical-ai-parts-data-center-rollout/
[NVDA-TIGER]: https://www.itiger.com/news/1137495589
[AVGO-CALL]: https://singjupost.com/broadcom-q4-2026-earnings-call-transcript/
[LITE-TOMS]: https://www.tomshardware.com/tech-industry/semiconductors/lumentum-ceo-says-the-indium-phosphide-shortage-will-become-worse-than-memory
[COHR-CALL]: https://www.tradingkey.com/news/transcripts/262279490-
[COHR-TIKR]: https://www.tikr.com/blog/coherent-rises-2-on-bofa-upgrade-as-ceo-says-2027-is-basically-completely-booked-out
[CIEN-PR]: https://finviz.com/news/432166/ciena-reports-fiscal-fourth-quarter-2026-and-year-end-financial-results
[CIEN-SDX]: https://www.sdxcentral.com/news/ai-demand-drives-ciena-revenue-growth-but-109b-backlog-sees-supply-chain-pressures-mount/
[FN-PR]: https://finviz.com/news/413587/fabrinet-announces-first-quarter-fiscal-year-2027-financial-results
[ANET-CALL]: https://www.tradingkey.com/news/transcripts/262270390-
[ANET-MB]: https://www.marketbeat.com/instant-alerts/event-arista-networks-sees-ai-revenue-doubling-to-7-billion-in-2027-2026-12-07/
[APH-Q]: https://quartr.com/events/amphenol-corporation-aph-q3-2026_3gbj4Pqv
[MRVL-LITE-8K]: https://www.sec.gov/Archives/edgar/data/0001633978/000119312526442758/d163169dex991.htm
[CN-Q3]: https://www.innovestx.co.th/cafeinvest/th/articles/innolight-eoptolink-suzhou-tfc-3q26-earnings-20261030
[CN-SELL]: https://www.caixinglobal.com/2026-10-30/china-optical-module-stocks-slump-despite-surging-earnings-102498895.html
[INNO-IPO]: https://www.caixinglobal.com/2026-07-31/zhongji-innolight-slides-in-hong-kong-debut-following-7-billion-ipo-102469715.html
[EOPT-IPO]: https://thenextweb.com/news/eoptolink-5bn-hong-kong-listing-ai-optical
[36KR]: https://eu.36kr.com/en/p/4001118301425796
[TF-1204]: https://www.trendforce.com/presscenter/news/20261204-13338.html
[TF-1102]: https://www.trendforce.com/presscenter/news/20261102-13291.html
[TF-INP]: https://trendforce.com/news/2026/08/06/news-inp-shortage-emerges-as-ai-optical-interconnect-bottleneck/
[TF-CN]: https://www.trendforce.com/presscenter/news/20260805-13169.html
[TF-LASER]: https://www.trendforce.com/presscenter/news/20260603-13077.html
[TF-FIBER]: https://www.trendforce.com/presscenter/news/20261019-13275.html
[LC-OCT]: https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026
[LC-MAR]: https://lightwaveonline.com/home/article/55362899/ai-scale-up-raises-the-stakes-for-transceivers-and-cpo-adoption
[CIGNAL-3Q]: https://cignal.ai/category/latest/
[DELLORO]: https://econotimes.com/Dell-Oro-Says-Global-Data-Center-Capex-Rose-95-in-3Q-2026-1785218
[TIKR-1212]: https://www.tikr.com/blog/1-6-trillion-in-hyperscaler-capex-in-2027-up-from-about-1-trillion-per-morgan-stanleys-mike-gapen
[OPENAI-WSJ]: https://finance.yahoo.com/markets/stocks/articles/openai-stalled-near-50-billion-123812026.html
[OPENAI-REV]: https://wtaq.com/2026/12/16/openai-faces-resistance-from-banks-in-bid-for-additional-credit-sources-say/
[NSCALE]: https://techcrunch.com/2026/12/10/nscales-anthropic-data-center-on-hold-as-nvidias-austerity-bites
[APOLLO]: https://www.cnbc.com/2026/06/23/apollo-private-credit-fund-withdrawals-redemptions.html
[CRWV-BONDS]: https://investinglive.com/stocks/coreweave-bonds-trade-like-distressed-debt-as-ai-spending-outpaces-balance-sheets/
[CRWV-DDTL]: https://finviz.com/news/433169/coreweave-closes-43-billion-investment-grade-financing-facility-further-capitalizing-on-the-strength-of-its-contracted-customer-demand
[FRED-HY]: https://fred.stlouisfed.org/series/BAMLH0A0HYM2
[FRED-REAL]: https://fred.stlouisfed.org/series/DFII10
[FRED-DFF]: https://fred.stlouisfed.org/series/DFF
[FED-1209]: https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm
[FED-SEP]: https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20261209.htm
[POLY-JAN]: https://polymarket.com/event/fed-decision-in-january-20260729233815502
[BLS-CPI]: https://www.bls.gov/news.release/cpi.nr0.htm
[TSY]: https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value=2026
[BIS-MOFO]: https://www.mofo.com/resources/insights/261119-bis-issues-interim-final-rule
[DJ-FCC]: https://www.morningstar.com/news/dow-jones/202608051855/chinese-optical-module-stocks-fall-after-report-of-possible-us-import-ban
[SCMP-FCC]: https://www.scmp.com/tech/big-tech/article/3367219/chinese-optical-transceiver-makers-dodge-us-ban-now-fcc-updates-rules
[CHINATALK]: https://www.chinatalk.media/p/china-the-fcc-and-the-logic-of-transceivers
[INDIUM]: https://www.business-standard.com/world-news/china-tightens-indium-metal-s-export-scrutiny-as-ai-demand-increases-126061901430_1.html
[EY-232]: https://globaltaxnews.ey.com/news/2026-0209-us-section-232-proclamation-imposes-25-percent-tariff-on-certain-semiconductors
[PJM]: https://insidelines.pjm.com/pjm-capacity-auction-procures-138318-mw-of-generation-resources-as-work-continues-to-address-growing-electricity-demand/
[CENSUS-M3]: https://www.census.gov/manufacturing/m3/index.html
[FMS]: https://investinglive.com/stocks/bofa-fund-manager-survey-hedge-funds-have-capitulated-but-everyone-else-is-all-in/
[FMS-2025]: https://finance.yahoo.com/news/fund-managers-most-bullish-theyve-025641024.html
[KOREA]: https://www.koreatimes.co.kr/economy/others/20261211/exports-up-83-in-first-10-days-of-dec
[RICHMOND]: https://www.richmondfed.org/-/media/RichmondFedOrg/publications/research/economic_quarterly/2003/fall/pdf/wolman.pdf
[RHK-2002]: https://www.lightwaveonline.com/business/market-research/article/16648101/north-american-service-provider-capital-expenditures-to-rebound-in-2003
[LYTE]: https://stockanalysis.com/etf/lyte/
[LEARNED]: LEARNED.md
