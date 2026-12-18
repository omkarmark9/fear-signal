# Checker report on THESIS.md (thesis-v1)

Checked 2026-12-18 between about 08:05Z and 09:00Z (03:05-04:00 ET) by an independent checker. Research only: no
order, review or approval tool was called. Files checked: [`THESIS.md`](../docs/THESIS.md) and
[`outputs/fy/thesis_predictions.csv`](../../../outputs/fy/thesis_predictions.csv); the track files (T1-T4, REDTEAM)
only where THESIS relies on them.

## 1. Result

| Item | Count or verdict |
|---|---|
| Claims checked (section 4) | 190 |
| Predictions checked (section 5) | 25 |
| Claims corrected in place in THESIS.md, each with a "(corrected: ...)" or "checker" note | 45 |
| Claims that could not be verified, marked "(unverified)" (section 7) | 9 |
| Predictions flagged in the new CSV column `check` | 3 (TH13, TH19; TH11 minor) |
| Script re-runs | 7 thesis scripts, outputs byte-identical; the checker's own script: 53 PASS, 1 CHECK (corrected) |
| Hygiene | **Not fully held** (section 6): the thesis code computed synthetic 2x/3x index returns on pre-2019 data, and several [HI] labels were missing (now added) |

The corrections that matter most:
- **TrendForce:** the 12-04 release says "around 55%", not 54.8%; neither release states a "4.4%" cut (the text gives
  −2.7% against October's "surpass $1.5 trillion" and −4.6% against $957B × 1.60); "+14.4%" for 2028 is computed, not
  stated.
- **Section 5.1 (leverage decay):** a 2x position is down 70% *after* a year (not "within") if the basket falls
  21-25%; 47-52% (not "52%") if flat; the chance is 18-39% (not 22-39%), because the original used only the 82% row.
- **Price peaks:** LITE's closing high was 2026-10-06 with NVDA and QQQ, and GLW's 06-29, so "optics peaked first"
  holds for most of the leg, not all of it.
- **Owner's tip:** the +0.183 live lead is the five-name US optics median (with AAOI and AXTI), only narrowly ahead of
  memory (+0.176) and networking (+0.167); the eight-name leg was −0.025 against SMH to 12-16.
- **Sources:** four 10-Q filing dates, five article dates, the CoreWeave loan ($4.3B, customer unnamed in the release),
  the Broadcom quote, the FMS paraphrase, NVIDIA's guarantee and material-weakness facts (now cited to the 10-Q),
  NVIDIA's supply release (funding for three of six partners, not six prepayments).
- **NVIDIA's next-quarter guide** is +12.2% over FQ3 ($130B / $115.844B), not +12.3%.

## 2. Method

- Every cited web source was opened with WebFetch (90 distinct URLs; PDFs through `pdftotext` on saved copies). Where
  a site refused the checker (Morningstar, Business Standard, DataCenterDynamics, SCMP body, PJM page), the claim was
  checked against search results and other outlets and is marked "(search)" below.
- SEC filings were read on EDGAR (generic client name); XBRL facts through the companyconcept API.
- Robinhood read tools: `get_equity_quotes` (MU after its report) and `get_earnings_calendar`. Quiver:
  `search_datasets`, then `get_polymarket_markets`.
- Every number the checker computed comes from [`thesis_verify.py`](../code/thesis_verify.py), run with
  `/home/user/.venv-edge/bin/python -I`. Modes: `download` (FRED, US Treasury, SEC XBRL, Yahoo; run at
  2026-12-18T08:26Z = 03:26 ET, outside the Yahoo windows), `check` (all comparisons), `arith` (arithmetic on figures
  stated by sources), `csvcheck` (writes the CSV column). Raw files sit in `data/raw/thesis/verify/` (git-ignored).
- Verdicts: **confirmed** (source or recomputation agrees), **confirmed (script)** (agrees with a re-run thesis script
  output), **confirmed (search)**, **corrected** (THESIS changed in place with a note), **corrected (label)** (window
  or claim label added), **added** (checker addition, nothing wrong), **unverified** (marked in THESIS), **judgment**
  (not checkable).

## 3. Script re-runs

| Script | Re-run | Outcome |
|---|---|---|
| `thesis_priors.py` (`compute`, `markdown`) | yes | outputs byte-identical; tables 6.1, 6.1b, 6.2, 6.3, 7.1, 7.2 match THESIS |
| `thesis_predictions.py --dry-run` / `--markdown` | yes | derived bars identical; `--markdown` now stops at its header assert because of the new `check` column (section 5) |
| `thesis_math.py compute` | yes | byte-identical (all 35 thesis result files across these re-runs matched, including `thesis_math_synthetic.csv`, see section 6) |
| `thesis_flows.py` | yes | byte-identical; T1 tables and `thesis_flows_live_1217.csv` match |
| `thesis_t2_fundamentals.py` | yes | byte-identical; T2 margin and guide tables match |
| `thesis_t3_demand_financing.py` | yes | byte-identical |
| `thesis_redteam.py` | yes | byte-identical; section E algebra matches the corrected section 5.1 |
| `thesis_verify.py check` (checker) | 2026-12-18 ~08:55Z | 53 PASS, 1 CHECK (NVIDIA +12.3% vs +12.2%, corrected) |

## 4. Claims checked, by THESIS section

Links for keys in square brackets are in the THESIS Sources list; links for sources only the checker used are in
section 8.

### 4.1 Bottom line (section 1)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| A1 | Optics peaked April-June 2026 (vs SMH 04-20; AAOI, FN, COHR, CIEN closing highs 05-13..06-02) | `thesis_flows.py`; Yahoo closes via `thesis_verify.py` (AAOI 05-13, FN 05-14, COHR and CIEN 06-02) | corrected | LITE's closing high was 10-06, with NVDA and QQQ; exception added, [HI] |
| A2 | Networking switching leads now | T1 §4.1 (`thesis_flows_leg_rs.csv`): +0.158 live, positive on all eight windows | confirmed (script) | — |
| A3 | 32-57x run-rate earnings | REDTEAM §1.2: CRDO 32.3 to ALAB 56.9 (AAOI 138.1 outside) | confirmed (script) | — |
| A4 | Trackers show 2028 capex at +14% | [TF-1204] 2026-12-04: "nearly US$1.67 trillion" against ~US$1.46T | confirmed | growth is computed (see B12) |
| A5 | Scenario weights 35/40/25 | — | judgment | — |
| A6 | Haircut Kelly 0.19/0.07/0.04/0.06 today; calm 0.53/0.20/0.12/0.14 | `thesis_priors.py` | corrected (label) | values confirmed; [HI] added |
| A7 | None of 69 rows reaches 1x | `thesis_priors.py`: "full >= 1 calm: 0, volatile: 0" | confirmed (script) | — |
| A8 | Re-test on the 2027-01-14..02-24 prints | Robinhood earnings calendar (read 2026-12-17/18): TSM 01-14, NVDA 02-24, both tentative | confirmed | — |

### 4.2 Demand (sections 2 and 2.1)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| B1 | Big-4 10-Qs filed 2026-10-21..29 | EDGAR: META 10-22, MSFT 10-28, GOOGL 10-29, AMZN 10-30 | corrected | span 10-22..30; Sources dates fixed |
| B2 | 9M-2026 cash capex $496.7B, +93% | SEC XBRL: 496.723, +93.0% | confirmed | — |
| B3 | Q3-2026 $201.9B, +107.6% y/y, after +87% in Q2 | XBRL: 201.923; +107.6%; +87.0% | confirmed | — |
| B4 | Microsoft ~$170B for CY2026 incl. finance leases; FQ2 "over $50 billion" | [MSFT-Q1] 2026-10-28 | confirmed | — |
| B5 | Alphabet 2026 capex $195-205B | [GOOGL-Q3] call 2026-10-28, transcript posted 10-29 | confirmed | Sources date clarified |
| B6 | Meta 2026 capex $135-145B | [META-Q3] prepared remarks, PDF dated 2026-10-21 | confirmed | Sources date clarified |
| B7 | Amazon "about $220B" | [AMZN-Q3] The Next Web, dated 2026-10-31 | corrected | date 10-29 → 10-31; implied Q4 is 37% below Q3 on Amazon's net definition (T3 §1.2) and 43% below on gross purchases (220 − 175.67 = 44.3 vs 77.3, checker [C]) |
| B8 | Oracle FY27 $90-95B, reaffirmed | [ORCL-FQ2] 2026-12-14 | confirmed | — |
| B9 | TrendForce 2027 ~$1.46T, 54.8% | [TF-1204] 2026-12-04: "approximately US$1.46 trillion", "around 55%" | corrected | 54.8% → "around 55%" |
| B10 | Cut 4.4% from October | [TF-OCT] 2026-10-14: 2026 $957B (+106%); 2027 "surpass $1.5 trillion", "a further 60%" | corrected | no release states 4.4%; −2.7% vs $1.5T and −4.6% vs 957 × 1.60 = 1,531 [C]; 4.4% rests on chart reads (unverified) |
| B11 | AI-server units ~+30% (from 36%) | [TF-1204]: "lowered from 36% to nearly 30%" | confirmed | — |
| B12 | 2028 "nearly US$1.67 trillion", +14.4%; units ~+10% | [TF-1204] | corrected (label) | the release states no 2028 capex growth; +14.4% = 1.67/1.46, marked [C] |
| B13 | Morgan Stanley ~$1.6T (+60%); JPMorgan five biggest ~+44%; Bloomberg Intelligence ~+40% | [TIKR-1212], updated 2026-12-12 | confirmed | — |
| B14 | Alphabet: capex to "increase significantly in 2027" | [GOOGL-Q3] | confirmed | — |
| B15 | JPMorgan: Meta ~$255B in 2027 | [JPM-META], updated 2026-11-30 | confirmed | — |
| B16 | TSMC October NT$586.89B, +59.7% | [TSM-OCT] 2026-11-10 | confirmed | — |
| B17 | TSMC November NT$561.91B, +63.5% | [TSM-NOV] 6-K 2026-12-10 | confirmed | — |
| B18 | TSMC Q4 guide US$52.3-54.3B at 31.8 NT$/US$ | [TSM-Q3] 6-K 2026-10-15 | confirmed | — |
| B19 | Korea chip exports Dec 1-10 $18.1B, +243.8% | [KOREA] Korea Times 2026-12-11 | confirmed | — |
| B20 | Dell'Oro: data-center capex +95% in 3Q26 | [DELLORO] EconoTimes 2026-12-10 | confirmed | — |
| B21 | Google Cloud backlog $561B (CEO letter) | [GOOGL-Q3] CFO on the 2026-10-28 call | corrected | cited to the call; the letter has no backlog figure |
| B22 | "nearly 32 billion tokens per minute" | [GOOGL-LETTER] 2026-10-28 | confirmed | — |
| B23 | B300 rent $9.06/h, +21.3% in 30 days | Silicon Data B300 index (read 2026-12-18): $9.06 on 12-17, $7.47 on 11-18; +21.3% [C] | confirmed | — |
| B24 | OpenAI flat near $50B annualized | [OPENAI-WSJ] 2026-12-05 | confirmed | — |
| B25 | $1.72T needed against ~$131B, 7.6% coverage | [NVDA-10Q]: FQ3 Data Center revenue $107,610M (× 16 = $1,721.8B); [ANT-424B4] 2026-11-19: run-rate "approximately $81 billion as of October 31, 2026"; (50 + 81)/1,720 = 7.6% [C] | confirmed | primary sources added |
| B26 | 56% of fund managers expect a hyperscaler capex cut | [FMS] investingLive 2026-12-15 | corrected | "within six months" added |

### 4.3 Financing (section 2.2)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| C1 | Capex/operating cash flow 1.00 in 9M-2026 (0.64 a year earlier) | XBRL: 0.997 (0.641) | confirmed | — |
| C2 | Alphabet and Meta bought back $0 in 9M-2026 ($39.8B, $26.2B a year earlier) | XBRL PaymentsForRepurchaseOfCommonStock: 0.000 and 0.000; 9M-2025 39.810 (as re-reported 2026-10-29) and 26.248 | confirmed | — |
| C3 | Non-current debt +$203.9B in nine months | XBRL LongTermDebtNoncurrent: GOOGL +78.6, AMZN +107.5, META +22.2, MSFT −4.3 | confirmed | — |
| C4 | Oracle H1 FY27 FCF −$29.8B | XBRL: −29.814 | confirmed | — |
| C5 | Funded with $29.8B of new stock; 10-Q filed 2026-12-15 | XBRL ProceedsFromIssuanceOfCommonStock 29.786; EDGAR 0001193125-26-497485 | confirmed | — |
| C6 | $30.7-35.7B left for H2 after $59.3B in H1 | XBRL 59.324; guide $90-95B | confirmed | — |
| C7 | ~$110B shift to prepayments, customer hardware, vendor financing | [ORCL-FQ2]: $40B + $45B + $25B, ">$110B" | confirmed | — |
| C8 | Oracle ratings Baa2 negative / BBB- / BBB | [ORCL-FWP] 2026-11-02 | confirmed | — |
| C9 | CoreWeave 2032 notes ~14.8% | [CRWV-BONDS] 2026-10-15 | confirmed | — |
| C10 | NVIDIA $118B guarantee exposure (DCK, ~12-09) | [NVDA-10Q] filed 2026-12-09: $118.0B maximum; [NVDA-DCK] dated 2026-11-18 | corrected | primary source added; DCK date 11-18 |
| C11 | Banks resisted expanding OpenAI's credit | [OPENAI-REV] 2026-12-16 | confirmed | — |
| C12 | Nscale's Anthropic campus on hold | [NSCALE] 2026-12-10 | confirmed | — |
| C13 | CoreWeave DDTL 4.5, $4.35B, Meta | [CRWV-DDTL] 2026-12-14: $4.3B, SOFR+300, A- Fitch / Baa1 Moody's, unnamed "investment-grade customer"; [CRWV-META] Dealroom 2026-11-30 ties it to Meta's Dalton build | corrected | $4.3B; customer unnamed in the release; $4.347B unverified |
| C14 | HY OAS 3.89% on 12-16, +21bp live, 72bp below 4.61% | FRED BAMLH0A0HYM2 (downloaded 2026-12-18) | confirmed | — |
| C15 | Repeated 5% withdrawal caps | [APOLLO] CNBC 2026-06-23 | confirmed | — |
| C16 | No first-time private-credit gate 12-11..12-17 | T3 §2.5, where the daily checks are marked [U] | unverified | marked |
| C17 | Under-investing seen as costlier (T4 §3.1) | — | judgment | — |

### 4.4 Bottleneck (section 2.3)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| D1 | NVIDIA names wafers, substrates, packaging and memory | [NVDA-TIGER] (call 2026-11-17) | confirmed | — |
| D2 | Broadcom: "wafers, memory, substrates" | [AVGO-CALL] posted 2026-12-09 | corrected | verbatim: "supply wafers, memory substrates, all been so tight and precious" |
| D3 | MU GAAP gross margin 86.8% | T2 table: FQ4 FY26 (to 2026-09-03), 44.7% a year earlier; [MU-FQ1] 8-K 2026-12-17: 86.7% in FQ1 FY27 | corrected (label) | quarter named; FQ1 FY27 added |
| D4 | Lumentum >30% below demand on five InP fabs | [LITE-TOMS] 2026-07-31: "five indium phosphide fabs", "more than 30% below what customers want" | confirmed | — |
| D5 | Ciena: "we're so far behind" | [CIEN-SDX] 2026-12-11 | confirmed | — |
| D6 | Coherent: InP "one of the constraints" for 1.5 years | [COHR-CALL] 2026-11-04 ("past year or 1.5 years") | confirmed | — |
| D7 | TrendForce: InP gap beyond 2027 | [TF-INP] 2026-08-06 | confirmed | — |
| D8 | Optics 2.7% of top-5 cloud capex in 2025, 3.1% in 2026 | [LC-MAR] 2026-03-10 | confirmed | — |
| D9 | AI networking $37.9B → $279.8B; scale-up 11% → 24% | [TF-1102] 2026-11-02 | confirmed | — |
| D10 | Next-quarter guides: LITE +26.7%, MRVL +23.6%, CRDO +20.3%, AVGO +9.2% | `thesis_verify.py` on T2 §3.2 inputs (guide midpoints; latest revenue from XBRL) | confirmed | — |
| D11 | NVIDIA +12.3% | 130,000 / 115,844 = +12.2% [C] | corrected | +12.2% (T2 rounded FQ3 to $115.8B) |
| D12 | Suppliers vs NVIDIA (the list) | T2 §3.2 table | corrected | note: a selection; AAOI +49.1% above NVIDIA; COHR, FN, CLS, ANET, CIEN, APH below |

### 4.5 Policy and macro (section 2.4)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| E1 | Fed hiked to 4.00-4.25% on 2026-12-09 | [FED-1209]; FRED DFF 4.14 on 12-16, steps +0.25 on 09-17 and 12-10 | confirmed | — |
| E2 | SEP median 4.6% at end-2027 | [FED-SEP] 2026-12-09 | confirmed | — |
| E3 | Polymarket January hike 0.825 | [POLY-JAN] re-read via Quiver 2026-12-18 (50bp+ 0.0095) | confirmed | — |
| E4 | November CPI 3.7% | [BLS-CPI] 2026-12-10 (core 2.9%; next release 2027-01-13) | confirmed | — |
| E5 | 2-year 4.81%, 30-year 5.38% on 12-17 | US Treasury daily par curve | confirmed | — |
| E6 | 10-year real 2.81% (12-16); 2.95% in the live window and on 10-05; last before 2026 on 2008-11-24 | FRED DFII10 | confirmed | — |
| E7 | BIS remote-access rule, one of TrendForce's reasons | [BIS-MOFO] 2026-11-19; [TF-1204] | confirmed | — |
| E8 | FCC drafted a ban on new Chinese transceiver models | [DJ-FCC] (Morningstar refused the checker); search results dated 2026-08-04/05; Tom's Hardware 2026-08-11 (a proposal) | confirmed (search) | — |
| E9 | SCMP: Chinese makers "dodge" the ban | [SCMP-FCC]: headline confirmed, date not shown | unverified | date already marked "not confirmed" |
| E10 | Ban still pending on 2026-11-11, Microsoft lobbying against | [FCC-WCCF] wccftech 2026-11-11 | added | checker addition |
| E11 | SAMR must approve MRVL-LITE | [MRVL-LITE-8K] 2026-11-02, [MRVL-CALL] and [CHINATALK]: none names SAMR or China's review | unverified | marked "(unverified ...)" [I] |
| E12 | China ~42% of Marvell's and 27% ($804M) of Lumentum's revenue | [CHINATALK] 2026-10-07 | corrected | scope made precise: Marvell, quarter to 2026-08-01; Lumentum, FY26 including Hong Kong |
| E13 | China tightened indium export scrutiny | [INDIUM] 2026-06-19 (site refused; search results 06-19/20) | confirmed (search) | — |
| E14 | Section 232 tariff exempts US data-center imports ([EY-232], 2026-02-09) | [EY-232] dated 2026-01-15 (proclamation 01-14) | corrected | date; "2026-0209" in the URL is not a date |
| E15 | PJM 2028/29 auction at the cap, 6,831 MW short | [PJM] 2026-07-14 (page empty to the checker; search: $325/MW-day cap, 6,831 MW) | confirmed (search) | — |
| E16 | NVIDIA's CEO resigned 11-11, reinstated 11-22 | 8-Ks filed 2026-11-12 and 2026-11-23 | confirmed | — |
| E17 | Two material weaknesses ([NVDA-TNW]) | [NVDA-10Q] filed 2026-12-09 after a late-filing notice on 12-04; [NVDA-TNW] 2026-12-05 gives no count | corrected | primary source and date added |

### 4.6 The owner's tip (section 2.5)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| F1 | Every dated measure of the optics/networking share of capex rises | [LC-MAR], [TF-1102] | confirmed | — |
| F2 | "These suppliers guide the fastest sequential growth in the stack" | T2 §3.2 | corrected | replaced by the split (AAOI, LITE, MRVL, CRDO above NVIDIA; COHR, FN, ANET, CIEN, APH below) |
| F3 | The US optics majors led the live window, +0.183 | `thesis_flows_live_1217.csv`: LITE 0.245, COHR 0.188, FN 0.183, AAOI −0.156, AXTI −0.004 | corrected | +0.183 is the five-name US leg median, narrowly ahead of memory +0.176 and networking +0.167; the majors' median was +0.179 to 12-16 |
| F4 | Rebound on 0.79x average volume vs 1.22x for networking switching [HI] | T1 §4.4 | confirmed (script) | — |
| F5 | LITE's lead is the MRVL deal: +0.221 = +0.142 + 0.079 | REDTEAM T1-3 | confirmed (script) | — |
| F6 | No optics-ETF flow data; LYTE, the only US optics ETF, $140.39M | [LYTE] read 2026-12-18 | confirmed | — |
| F7 | Optics' line relative to SMH peaked 2026-04-20 [HI] | `thesis_flows.py` | confirmed (script) | — |
| F8 | Switching positive on all eight windows; ANET 52-week high on 12-17 | T1 §4.1; Yahoo (closing high 219.67 on 12-17) | confirmed | — |
| F9 | Verdict: "only weakly to optics" | `thesis_flows_leg_rs.csv`: eight-name optics leg −0.025 vs SMH to 12-16, rank 11 of 13 | confirmed | — |

### 4.7 The optics/networking leg (sections 3.1-3.2)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| G1 | Cignal 3Q26: records; "nearly 70% of Datacom modules were 800GbE, with 1.6TbE breaking multi-million units"; first CPO deployment, a large LPO application | [CIGNAL-3Q] 2026-12-08 | confirmed | — |
| G2 | AI networking ~95%/yr; pluggables $84.1B in 2027 (+76%), ~56% 1.6T | [TF-1102] | confirmed | — |
| G3 | EML + CW-DFB ~50.7M/month, ~2x, "still short"; ~72% EML share | [TF-LASER] 2026-06-03 | corrected | "still short" removed (not in the release) |
| G4 | NVIDIA put $2B each into Lumentum and Coherent ([NVDA-LITE]) | [NVDA-LITE] and [NVDA-COHR], both 2026-03-02 | corrected | Coherent release added |
| G5 | Six partners with prepayments | [NVDA-SUPPLY] 2026-10-21: six named, funding stated for three (IBIDEN, KYEC $1.1B, Unimicron) | corrected | "funding three of them" |
| G6 | Coherent 2027 "basically completely booked out" ([COHR-TIKR], 12-14) | [COHR-TIKR] last updated 2026-12-15 | corrected | date |
| G7 | Ciena backlog $10.9B ([CIEN-PR]) | [CIEN-SDX] 2026-12-11; not in the release | corrected | source |
| G8 | Backlog = 1.69 years of FY26 revenue | 10.9 / 6.4665 = 1.686 [C] | confirmed | — |
| G9 | FY27 guide $8.6B, +33% | [CIEN-PR] 2026-12-10: $8.60B ± $0.2B; +32.9% [C] | corrected | "± $0.2B" added |
| G10 | Arista AI revenue "doubling" to ~$7B, from ~$3.5B | [ANET-MB] 2026-12-07 | corrected | 2026 figure is implied, not stated |
| G11 | Coherent "more than double" internal InP output again by end-CY2027 | [COHR-CALL] 2026-11-04 | confirmed | — |
| G12 | Lumentum's Greensboro fab ramps around 2028 | [LITE-TOMS]: "ramping around 2028" | confirmed | — |
| G13 | NVIDIA/SPIL CPO engine capacity 15x by mid-2027 | [NVDA-SUPPLY] | confirmed | — |
| G14 | Fiber short "until at least 2028" | [TF-FIBER] 2026-10-19 | confirmed | — |
| G15 | Units +30% vs dollars +55%; +35% optics content per server; ~13.5 points per 10-point unit cut | REDTEAM §1.4; `thesis_verify.py` (+35.4%; 13.5) | confirmed | — |
| G16 | LightCounting: 2026 the peak (+120%, then +76%); a flat or negative year in 2027-2030 | [LC-OCT] 2026-10-08 | confirmed | — |
| G17 | 1.6T forecasts: MS 24M → 79M, GS 42M → 71.4M (09-07); 2026 >8.6M to 32.8M; Innolight ~25M demand vs ~15M capacity | [36KR] 2026-09-27 (broker reports not seen) | confirmed | — |

### 4.8 Margins (section 3.3; T2 table `thesis_t2_company_table.csv`, re-run)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| H1 | MU 86.8% vs 44.7% | T2 table, FQ4 FY26 | confirmed (script) | — |
| H2 | LITE 23.1 → 34.0 → 51.0%, incremental 63.5% | T2 table; Lumentum FQ1 release 2026-11-02 (51.0%) | confirmed | — |
| H3 | COHR 39.1% | T2 table | confirmed (script) | — |
| H4 | NVDA 75.0% | T2 table = FQ2 FY27 (to 2026-07-26); [NVDA-10Q]: 74.8% in FQ3 | corrected | quarter named, FQ3 added |
| H5 | AVGO 67.7% | T2 table | confirmed (script) | — |
| H6 | ALAB 72.3%, CRDO 63.9%, MRVL 52.8%; CRDO −3.7, ALAB −4.0 points | T2 table | confirmed (script) | — |
| H7 | CRDO: one customer ~51% | [CRDO-10Q] filed 2026-12-02: Customer A 51% of revenue (16% a year earlier) | confirmed | primary source added |
| H8 | ANET 63.6%, CSCO 63.7%, CIEN 40.5%, "each 1-2 points below" | T2 table: −1.0, −1.8, −2.2 | corrected | "1.0-2.2 points" |
| H9 | Innolight 46.6%, Eoptolink 46.3% | [CN-Q3] 2026-10-30 | confirmed | — |
| H10 | AAOI 28.2% | T2 table | confirmed (script) | — |
| H11 | FN 12.1% non-GAAP | [FN-PR] 2026-11-02 | confirmed | — |
| H12 | Fiber spot prices up 2.8-5x; GLW flat at 37.3% | [TF-FIBER]: "2.8–5 times their 2025 levels or higher"; T2 table 37.1 → 37.3 | confirmed | — |

### 4.9 Disruptors and price state (section 3.4)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| I1 | CPO: 4x fewer lasers "per port" | [NVDA-SR] 2026-08-15 | corrected | baseline not stated; "per port" removed |
| I2 | Arista: CPO "broad adoption" in 2028-30 | [ANET-CALL] 2026-11-03 | corrected | exact quote: "'28 to '30 time frame", "It's not imminent" |
| I3 | ~56% Chinese share | [TF-CN] 2026-08-05 | corrected | scope: global optical-module contract-manufacturing capacity in 2026 |
| I4 | Innolight ~US$7B IPO | [INNO-IPO] Caixin 2026-07-31 ("$7 Billion"; HK$53.4B ≈ US$6.8B) | confirmed | — |
| I5 | Eoptolink up to $5B | [EOPT-IPO] 2026-07-17 | confirmed | — |
| I6 | 1.6T price-war rumours denied | wallstreetcn article 3778180, dated "07/29" with no year | unverified | date marked unverified |
| I7 | Prepayments: Innolight >10x, Eoptolink 77x | [CN-Q3] | confirmed | — |
| I8 | CRDO inventory +58% vs revenue +24%; COHR +105% vs +50%; AAOI cover 1.36 → 1.40 | T2 §3.3 (+58.4% vs +23.6%), T4 §0, REDTEAM T2-3 (XBRL) | confirmed (script) | — |
| I9 | TPU and multi-plane networks need fewer transceivers per XPU | [LC-OCT]: "TPU-based clusters and multi-plane networks require fewer transceivers per XPU" | confirmed | — |
| I10 | Run-rate P/E (ANET 44.5 ... AAOI 138.1; SMH 22.3; MU 7.3) [LIVE] | REDTEAM §1.2 | confirmed (script) | — |
| I11 | Off 52-week highs at the 12-17 close: LITE −38.8, COHR −34.7, FN −47.5, AAOI −84.1, CIEN −53.3, NVDA −43.4, SMH −30.3% [HI] | Yahoo via `thesis_verify.py` (intraday-high basis; on closing highs the values are 0.1-2.0 points smaller) | confirmed | — |
| I12 | Eight-name optics median −61.8% on 12-16, none above its 200-day average | `thesis_flows_leg_breadth.csv` (−0.6176; 0) | confirmed (script) | — |

### 4.10 Universe (section 3.5)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| J1 | 134-name universe; segments as listed; AXTI not in it | `src/fearsignal/universe.py` (read 2026-12-18) | confirmed | — |
| J2 | Marvell targets end-CY2027; 1H CY2028 at announcement | [MRVL-CALL] (call 2026-12-01, posted 12-02); [MRVL-LITE-8K] 2026-11-02 | corrected | call transcript added as the source of the new target |
| J3 | LITE trades as 4.5 MRVL plus a 13.7% spread (12-17) [LIVE] | Yahoo closes: 4.5 × 176.69 / 699.42 − 1 = 13.7% | confirmed | — |

### 4.11 Cycle placement (sections 4.1-4.3)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| K1 | Big-4 capex +64%, +80%, +87%, +108% | XBRL | confirmed | — |
| K2 | Fed +1.91pp, 1999-01 to 2000-07 | FRED FEDFUNDS 4.63 → 6.54 | confirmed | — |
| K3 | +0.51pp since September 2026 | FRED DFF (two +0.25 steps; +0.52 from the June low) | confirmed | — |
| K4 | Nasdaq top 2000-03-10; JDSU 2000-03-06 [PRE] | analog files of `thesis_math.py`/`thesis_flows.py` | confirmed (script) | — |
| K5 | SMH 06-22; optics vs SMH 04-20; NVDA and QQQ 10-06 [HI] | Yahoo closing highs; `thesis_flows.py` | confirmed | — |
| K6 | JDSU-SDL, ~$41B, 2000-07-10 | SEC Form 425 press release, 2000-07-10: "approximately $41 billion", 3.8 shares per SDL share | confirmed | — |
| K7 | MRVL-LITE all stock, 2026-11-02 | [MRVL-LITE-8K] | confirmed | — |
| K8 | M3 orders +39.7% (2026-06) → +33.9% (2026-10); book-to-bill 1.086 → 1.048 | FRED A34DNO, A34DVS | confirmed | — |
| K9 | GLW 2000-09-01, CIEN 2000-10-20 [PRE] | Yahoo | confirmed | — |
| K10 | Optics and fiber peaked before semis today | Yahoo closing highs: GLW 06-29, LITE 10-06 | corrected | "most optics names", exceptions added |
| K11 | Book-to-bill 0.965 in 2001-01 | FRED | confirmed | — |
| K12 | Carrier capex −28% (2001), −20% (2002) | [RHK-2002] Lightwave 2002-02-01 | corrected | North America; an estimate (2001) and a forecast (2002) as of February 2002 |
| K13 | Real investment peaked 2000Q4 | [RICHMOND] fall 2003 | confirmed | — |
| K14 | Backlogs: GCP $561B, Microsoft RPO $677B, AWS $578B | [GOOGL-Q3], [MSFT-Q1], [AMZN-Q3] | confirmed | — |
| L1 | Index path table ^NDX, ^SOX [PRE] | `thesis_math.py` analog peaks | confirmed (script) | — |
| L2 | GLW, CIEN, JDSU fell a further 95-97% after closing 62% below the top [PRE] | REDTEAM §1.3 | confirmed (script) | — |
| L3 | SMH 30.3% below its 52-week high | Yahoo | confirmed | — |
| M1 | TSMC December ~01-08..11; NT$546.1B meets the guide midpoint | `thesis_verify.py`: 546.14 | confirmed | — |
| M2 | TSMC 2026 capex $60-64B, "prudent"; brokers $83-90B | [TSM-TNW] 2026-10-17; [TSM-BROKERS] 2026-10-16 (UBS ~90, MS 83, GS 85, BofA 85) | confirmed | — |
| M3 | Report dates: APH 01-27 and AVGO 03-03 verified; others tentative | Robinhood earnings calendar | confirmed | — |
| M4 | Amphenol book-to-bill 1.19 (Q3) | [APH-Q] 2026-10-28: orders $12.17B / sales $10,229.7M | confirmed | — |
| M5 | MU −7% overnight after a beat-and-raise | [MU-FQ1] 8-K 2026-12-17: revenue $63.61B vs the $60.0-63.0B guide, FQ2 guide $68.0B ± $1.5B; Robinhood quote 08:42Z $810.64 vs the $859.81 close = −5.7% [C, LIVE] | unverified | beat-and-raise confirmed; the −7% reading at 08:05Z could not be re-read; note added |
| M6 | COHR inventory days 149 → 211 y/y | REDTEAM §D (XBRL) | confirmed (script) | — |
| M7 | Private-credit Q4 tender results ~12-21..23 | T3 §2.5 ([U] there; OSCF) | unverified | marked |
| M8 | CPI 2027-01-13; FOMC 2027-01-26/27 | [BLS-CPI]; Fed FOMC calendar | confirmed | — |
| M9 | BofA survey: "all-in rather than washed out" | [FMS] 2026-12-15 | corrected | paraphrase replaced by the quotes "everyone else is all-in" and not "washed out" |
| M10 | Eoptolink revenue −13% q/q in 3Q26 | [CN-Q3] | confirmed | — |
| M11 | Live volatility: SMH 68%, optics 87%, networking 84% | `thesis_priors.py` | confirmed (script) | — |

### 4.12 Bear case (section 5)

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| N1 | 2x down 70% "within a year" if the basket falls 21-25%; 52% if flat; 22-39% chance | REDTEAM §1.1 section E: σ 0.76 flat −47.1%, −70% at −24.7%; σ 0.82 flat −51.9%, −70% at −21.1%; P(≤ −70% after 1 year) 18-35% at 0.76 and 22-39% at 0.82 | corrected | "after a year"; 47-52%; 18-39%; σ [LIVE] |
| N2 | 6-19x sales; MU 7x, NVDA 13x; 2.0-2.6x needed | REDTEAM §1.2; `thesis_verify.py` (2.00-2.55) | confirmed | — |
| N3 | China optics sold on good news (10-30) | [CN-SELL] Caixin 2026-10-30 | confirmed | — |
| N4 | Pre-mortem path weights | — | judgment | — |
| N5 | December survey "all-in, not washed out"; 3.3% record in December 2025 | [FMS]; [FMS-2025] 2025-12-16 | corrected | paraphrase fixed; 3.3% confirmed |
| N6 | ALAB inventory days 115 → 113; AAOI cover not double-ordering evidence | REDTEAM T2-3, T4-2 | confirmed (script) | — |
| N7 | "T4's synthetic 2x/3x paths are not used" | THESIS text | confirmed | they were computed by `thesis_math.py` (section 6) |

### 4.13 Priors, vehicles, kill conditions, study link (sections 6-10) and Sources

| # | Claim | Source and date | Verdict | Correction |
|---|---|---|---|---|
| O1 | r = 4.40% (13-week bill, 12-17) | US Treasury bill rates | confirmed | — |
| O2 | Tables 6.1-6.3 and the calm/volatile σ | `thesis_priors.py` | corrected (label) | values confirmed; every calm and volatile σ and what is derived from it labelled [HI] (section 6 note) |
| O3 | Pre-2019 calm 25th percentiles: QQQ 13.8, SMH 19.1, Nasdaq-100 14.7, SOX 21.7% | `thesis_priors.py` [PRE] | confirmed (script) | — |
| O4 | SMH leave-one-out range 58-68% | REDTEAM T4-3 | confirmed (script) | — |
| O5 | Sensitivity: bullish, bearish weights; 1.0% spread gives 0.16, 0.06, 0.04, 0.05 | `thesis_priors.py` (L_full_vol_s1pct 0.158, 0.058, 0.036, 0.054) | confirmed (script) | — |
| O6 | 69 rows; full Kelly ≥ 0.25 in 7 calm rows and 1 volatile | `thesis_priors.py` | confirmed (script) | — |
| O7 | Section 6.4 bullets ("No asset justifies 1x", "The bars today") | table 6.1 | corrected (label) | [C, HI] |
| O8 | Most optics names 35-84% below their highs; ANET at a high [HI] | Yahoo | confirmed | — |
| P1 | Fund facts from stockanalysis.com read 2026-12-18 via `letf_universe.csv` | `letf_universe.csv` (source_read_date 2026-12-18); spot checks of TQQQ (ER 0.78%, launch 2010-02-09; assets $27.54B at the checker's read vs $28.41B in the file, assets move daily), NVDL, LITX, SMHU | confirmed | — |
| P2 | Drag at 63-session and live σ (tables 7.1, 7.2) | `thesis_priors.py` (formula, no fund price) | corrected (label) | [HI] for the 63-session σ, [LIVE] for the live σ |
| P3 | 109 long single-stock 2x funds; 31 TOO SMALL or ILLIQUID | `thesis_priors.py` | confirmed (script) | — |
| P4 | 44 funds closed or closing | `thesis_priors.py` | confirmed (script) | — |
| P5 | LYTE: ER 0.65%, launched 2026-08-06, holdings | [LYTE] | confirmed | — |
| P6 | Prior lesson 4.2% vs 28.4% a year (2022-01 to 2025-06) | [LEARNED] §1.9 (quoted, not computed here) | confirmed | — |
| P7 | Section 7.3 cost bullets | tables 7.1, 7.2 | corrected (label) | [HI]; LITX's live figure [LIVE] |
| Q1 | QID or SQQQ cost 32-70% a year at QQQ's σ | table 7.1 | confirmed (script) | — |
| Q2 | At σ = 0.6, 2x matches 1x at ~42% log return a year | REDTEAM §1.1 (41.9%) | confirmed (script) | — |
| Q3 | K10: today 0.04-0.19x | table 6.1 | corrected (label) | [HI] |
| Q4 | Section 10.6: "no leveraged-fund or trading-rule return was computed" | thesis code (section 6) | corrected | checker note: true of THESIS, `thesis_priors.py`, `thesis_predictions.py`; not of `thesis_math.py` |
| R1 | Source dates | EDGAR and the articles | corrected | [GOOGL] 10-29, [META] 10-22, [AMZN] 10-30, [AMZN-Q3] 10-31, [NVDA-DCK] 11-18, [COHR-TIKR] 12-15, [EY-232] 01-15 |
| R2 | New source keys | — | added | [NVDA-10Q], [NVDA-COHR], [MU-FQ1], [MRVL-CALL], [TF-OCT], [CRWV-META], [FCC-WCCF], [ANT-424B4], [CRDO-10Q] |
| R3 | Every reference key resolves | link check of THESIS.md | confirmed | no undefined or unused key |

## 5. Predictions (`outputs/fy/thesis_predictions.csv`)

All 25 rows were kept; every original value is byte-identical (checked by script). A new last column, `check`, carries
the checker's mark, written by `thesis_verify.py csvcheck`. None had resolved at 2026-12-18 08:45Z; each resolves from
the named public source by its date.

| id | Resolvable by its date from | p | Check |
|---|---|---|---|
| TH01 | Korea Customs 1-20 December release (~12-21) | 0.70 | ok: 14 vs 15 weekdays recomputed; Dec 1-10 +243.8% verified |
| TH02 | TSMC December report (~2027-01-08..11) | 0.60 | ok: bar NT$546.14B recomputed |
| TH03 | TSMC Q4 release (~2027-01-14) | 0.45 | ok: bar +29% on 2026's midpoint; two-sided evidence |
| TH04 | FOMC statement 2027-01-27 | 0.80 | ok: market 0.825 verified |
| TH05 | Amphenol release 2027-01-27 (verified) | 0.60 | ok: 1.19 and the $11.44B bar recomputed |
| TH06 | Meta Q4 release (~2027-01-27) | 0.60 | ok: bar +43% on the 2026 midpoint; JPMorgan ~$255B |
| TH07 | Lumentum FQ2 release (~2027-02-02) | 0.50 | ok: bar +15.6% on the FQ2 guide midpoint |
| TH08 | Lumentum FQ2 release/10-Q | 0.70 | ok: FQ1 51.0% verified |
| TH09 | Coherent FQ2 release (~2027-02-03) | 0.70 | ok: bar at the guide midpoint |
| TH10 | Alphabet Q4 call (~2027-02-03) | 0.45 | ok: bar +50% on the 2026 midpoint |
| TH11 | 10-K/10-Q XBRL by 2027-02-12 | 0.65 | **minor flag:** resolves NO on a technicality if any filing is not on EDGAR by 02-12 (Amazon ~02-04, tentative), though each release carries the line; bar $246.27B recomputed |
| TH12 | Arista Q4 release (~2027-02-09) | 0.65 | ok: bar at the guide top |
| TH13 | NVIDIA FQ4 release (~2027-02-24) | 0.50 | **FLAG (probability):** FQ3 beat its guide midpoint by 7.3%, TH13 needs a 3.0% beat (+15.6% on FQ3); 0.50 looks low and the note gives no reason |
| TH14 | Broadcom release 2027-03-03 (verified) | 0.75 | ok: bar is the guide |
| TH15 | Ciena FQ1 release (~2027-03-04..11) | 0.60 | ok: bar at the guide midpoint |
| TH16 | Oracle FQ3 release/10-Q (~mid-March 2027) | 0.55 | ok: FQ2 $30.825B and H2 room recomputed |
| TH17 | FRED A34DNO/A34DVS, vintage 2027-06-15 | 0.40 | ok: latest 1.048 recomputed |
| TH18 | FRED BAMLH0A0HYM2 | 0.25 | ok: 3.89% recomputed |
| TH19 | Rating-agency releases or Oracle filings | 0.20 | **FLAG (source):** the cited Polymarket 0.215 (12-11) was not found; the only Oracle rating market found asks about any downgrade before 2028; ratings verified |
| TH20 | FCC EDOCS and the Federal Register | 0.12 | ok: still a proposal on 2026-11-11 |
| TH21 | Yahoo adjusted closes, live window | 0.55 | ok: unleveraged buy-and-hold after the holdout |
| TH22 | NVIDIA FQ2 FY28 release (~late August 2027) | 0.55 | ok: bar +23.1% on the FQ4 guide midpoint (+38.1% on FQ3) |
| TH23 | 10-K/10-Q XBRL by 2027-11-10 | 0.65 | ok: bar $695.41B recomputed |
| TH24 | Marvell or Lumentum release/8-K | 0.30 | ok: end-CY2027 target and 1H CY2028 verified |
| TH25 | SMH close on 2027-12-17 (a weekday) | 0.48 | ok: $468.28 verified [LIVE] |

**Side effect for the orchestrator:** `thesis_predictions.py` asserts that the CSV header is exactly its eight columns
(line 179 in `--markdown`, line 230 before an append). With the `check` column both modes now stop with an
AssertionError before writing anything. Either let `COLS` accept a trailing `check` column, or move the column to a
side file, before the next append.

## 6. Hygiene

| # | Check | Finding | Verdict |
|---|---|---|---|
| Y1 | THESIS.md computes no leveraged-fund or rule return | Section 5.1 and section 9 use REDTEAM's formula algebra on assumed inputs; section 7 drags are formula values from σ; section 7.3 quotes LEARNED's past result, labelled [HI] | held |
| Y2 | `thesis_priors.py`, `thesis_predictions.py` | g_L, Kelly and drag formulas on σ only; no NAV path, no entry or exit | held |
| Y3 | `thesis_math.py` (imported by `thesis_priors.py`; used by T4) | builds synthetic daily-reset 1x/2x/3x NAV paths of ^IXIC, ^NDX, ^SOX, ^GSPC and MU on pre-2019 bars and writes their `total_return` and `max_drawdown` to `thesis_math_synthetic.csv` (54 rows, 36 with L > 1, last bar 2018-12-24, `holdout_informed` False); T4 reports them (for example Nasdaq-100 2x −98.75%, 3x −99.95%, peak to 2002 trough). Rule (1) says "never compute the return of any leveraged fund ... over any period". No holdout price is used; T4 says its task allowed the test, which the checker cannot see. THESIS does not use these numbers (section 5.4) | **breach of rule (1) as worded** |
| Y4 | `thesis_math_scenarios.csv` | growth g at L = 1, 2, 3 from analog drifts and σ: formula values, not a return series; the 24 rows that use 252-session σ carry `holdout_informed` True | held (gray area, labelled) |
| Y5 | `thesis_math_flows.csv` | rebalancing flow per 1% move, L(L−1) × AUM, with live σ: not a return | held |
| Y6 | [HI] labels in THESIS | missing in section 1 (leg peak dates, leverage bullet), the section 6 regimes and 6.4 bullets, the section 7 drag bullet and 7.3 bullets, and K10; all added. Every remaining number that uses 2019-01-02..2026-11-27 prices carries [HI] | held after the fixes |
| Y7 | The checker's own work | `thesis_verify.py` computes descriptives of stocks and unleveraged ETFs only, labelled [HI], [LIVE] or [PRE]; Yahoo was called at 03:26 ET. Re-running `thesis_math.py compute` (required by item 1) re-created the existing pre-2019 synthetic file byte for byte; no new leveraged-fund number was read or used | held, disclosed |

**Verdict: hygiene did not fully hold** (Y3; and Y6 before the fixes). THESIS.md itself is clean after the label
fixes. `thesis_math.py`, `thesis_math_synthetic.csv` and T4 are not files this checker may edit; the orchestrator
should decide whether to delete the synthetic block or record it as an exception granted to T4.

## 7. Could not be verified (marked "(unverified)" in THESIS.md, or flagged)

1. TrendForce's "4.4%" cut (rests on chart reads; not in either release's text).
2. CoreWeave's $4.347B maximum commitment (press only; the release says $4.3B).
3. SAMR approval of MRVL-LITE (no cited source names SAMR or China's review).
4. The date of SCMP's "dodge" article.
5. The year of the wallstreetcn price-war denial ("07/29").
6. "No first-time private-credit gate 12-11..12-17" (T3 marks it [U]).
7. The OSCF Q4 tender-result date ~12-21..23 (T3 marks it [U]).
8. MU "−7%" at 08:05Z (the checker read −5.7% at 08:42Z).
9. Polymarket 0.215 for an Oracle junk rating on 2026-12-11 (TH19).

Still tentative as THESIS already says: TSMC, Microsoft, Meta, Alphabet and Amazon report dates; the M3 November
release date; TrendForce's next update; Cignal's 4Q26 report; the January BofA survey.

## 8. Sources used only by the checker

- SEC XBRL companyconcept API, `https://data.sec.gov/api/xbrl/companyconcept/CIK{cik}/us-gaap/{tag}.json`, read
  2026-12-18 (tags in `thesis_verify.py`).
- FRED graph CSVs for BAMLH0A0HYM2, DFII10, DFF, FEDFUNDS, A34DNO, A34DVS; US Treasury daily par-curve and bill-rate
  CSVs for 2026 (URLs in `thesis_verify.py`), read 2026-12-18 08:26Z.
- Silicon Data B300 index, https://www.silicondata.com/products/silicon-index/b300, read 2026-12-18.
- JDS Uniphase-SDL Form 425 (press release 2000-07-10),
  https://www.sec.gov/Archives/edgar/data/0000934741/000095014900001472/e425.txt
- wallstreetcn, https://wallstreetcn.com/articles/3778180 (dated "07/29", no year).
- Tom's Hardware on the FCC proposal, 2026-08-11,
  https://www.tomshardware.com/tech-industry/fcc-proposes-import-ban-on-chinese-optical-transceivers-blockade-targets-key-ai-interconnects-as-china-holds-56-percent-global-market-share
- Lumentum FQ1 FY27 release, 2026-11-02,
  https://investor.lumentum.com/financial-news-releases/news-details/2026/Lumentum-Announces-First-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx
- Federal Reserve FOMC calendar, https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm, read 2026-12-18.
- stockanalysis.com pages for TQQQ, NVDL, LITX, SMHU and LYTE, read 2026-12-18.
- Robinhood `get_equity_quotes` (MU, 2026-12-18 08:42Z) and `get_earnings_calendar` (2026-12-17/18); Quiver
  `get_polymarket_markets` (2026-12-18).

## 9. Files changed by the checker

- `research/fy/docs/THESIS.md`: corrections in place with notes; "(unverified)" marks; a header line pointing here.
- `outputs/fy/thesis_predictions.csv`: new column `check` only.
- `research/fy/code/thesis_verify.py`: the checker's script (new).
- `research/fy/thesis/VERIFY.md`: this file (new).
- Downloads under `data/raw/thesis/verify/` (git-ignored).
