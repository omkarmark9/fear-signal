# T2: Optics and networking, the bottleneck leg

**As of:** 2026-12-17 23:40 ET (Thursday). This is research only: no orders, and no option data or option vehicles.

**Where the numbers come from:**
- Every computed number comes from `research/fy/code/thesis_t2_fundamentals.py`. Run it with `/home/user/.venv-edge/bin/python -I research/fy/code/thesis_t2_fundamentals.py`.
- The script writes `research/fy/results/thesis_t2_fundamentals.json` (each value with its inputs and sources) and `research/fy/results/thesis_t2_company_table.csv`.
- Its raw input is `data/raw/thesis/t2_rh_financials_quarterly.csv` (git-ignored). This is Robinhood `get_financials`, quarterly, 9 quarters per name, pulled 2026-12-17 at about 23:38 ET.
- Robinhood returned nothing for FN, CLS, APH and TSM. NVDA's latest Robinhood row is FQ2 FY27, so its FQ3 figures below come from the press release.

**Hygiene:**
- The script reads no price or volume series, and it computes no leveraged-fund or trading-rule return.
- The only price-based statements here are a few stock reactions and the MRVL/LITE deal terms, quoted from news.
  - Those dated inside 2019-01-02..2026-11-27 are marked **holdout-informed**.
  - Those after 2026-11-27 are marked **live window (clean)**.
- The 2x-fund lesson from `LEARNED.md` (2022-25) is also holdout-informed.

**Evidence tags:**
- **[M]** Measured: reported by the company (release, filing, own transcript) or by a named industry tracker.
- **[S]** Secondary: a news site or call summary reporting what was said.
- **[C]** Computed by the script from [M] or [S] inputs.
- **[I]** Inference: my judgement, stated as such.

Every fact carries a source tag in square brackets. The links and dates are in section 10.

---

## 0. Verdict

1. **Optics, and InP lasers above all, is a binding constraint on optics revenue now.** [M]
   - Lumentum runs five InP fabs and still ships >30% below demand ([LITE-TOMS], remarks July 2026).
   - Ciena's CFO: "we're so far behind right now"; supply and demand not in balance before 2028 ([CIEN-SDX], 2026-12-11).
   - Coherent: "one of the constraints has been indium phosphide" for 1.5 years ([COHR-CALL], 2026-11-04).
   - Eoptolink's revenue fell 13% quarter on quarter on shortages of key components, and Innolight missed consensus on shortages ([CN-Q3], 2026-10-30).
   - TrendForce calls the InP gap larger than DRAM/NAND and expects it beyond 2027 ([TF-INP], 2026-08-06).
2. **Optics is not the binding constraint on AI deployment as a whole.** [M]
   - NVIDIA, the largest buyer of optics, named wafers, substrates, advanced packaging and memory, not optics ([NVDA-TIGER], call 2026-11-17).
   - Broadcom named "wafers, memory, substrates" ([AVGO-CALL], 2026-12-09).
   - The strongest pricing signal in the chain is memory. Micron's GAAP gross margin is 86.8% vs 44.7% a year earlier, and 97.9% of its added revenue fell to gross profit [C].
   - **Read:** optics is the bottleneck of the interconnect sub-chain, and a second-tier bottleneck of the AI build. [I]
3. **Duration: tight through calendar 2027, first plausible easing in 2028.** [M]/[I] Capacity arrives in 2027-28:
   - Coherent doubles internal InP output again by end-CY2027, with Zurich 6-inch in 1H CY2027 ([COHR-CALL]).
   - Lumentum's Greensboro fab ramps around 2028 ([LITE-TOMS]).
   - NVIDIA/SPIL CPO optical engines go to 15x by mid-2027 and 2x again by end-2028 ([NVDA-SUPPLY], 2026-10-21).
   - AAOI targets >1M units/month by end-2027, delayed by power ([AAOI-PR], 2026-11-05).
   - New fiber preform capacity takes 18-24 months, and the fiber shortage lasts "until at least 2028" ([TF-FIBER], 2026-10-19).
   - Forecasters have repeatedly called the end too early. LightCounting said mid-2026 in March 2026 ([LC-MAR]) and end-2026 in April 2026 ([LITE-TOMS]).
4. **Who captures the margin** [C]:
   - **InP lasers.** Lumentum's GAAP gross margin went 23.1% → 34.0% → 51.0% over two years, with an incremental margin of 63.5%. This is the clearest pricing-power evidence in optics.
   - **Electrical interconnect silicon.** CRDO GAAP 63.9%, ALAB 72.3%, MRVL 52.8%. These are high, but CRDO (−3.7 pts) and ALAB (−4.0 pts) are falling and MRVL rose only 1.3 pts. They hold rich margins without gaining pricing.
   - **Switch and platform silicon.** AVGO 67.7%, NVDA 75.0%, ANET 63.6%; ANET is down 1.0 pt on cost inflation.
   - **Modules** sit in the middle: Innolight 46.6%, Eoptolink 46.3% ([CN-Q3]), COHR 39.1%, AAOI 28.2%.
   - **Contract manufacturing** is at the bottom: FN at 12.1% non-GAAP ([FN-PR]).
   - **Fiber.** Spot prices are up 2.8-5x ([TF-FIBER]), but Corning's GAAP margin is flat at 37.3% vs 37.1%. Long-term contracts delay the price effect. [C]/[I]
5. **Disruptors**, each sized in section 5.4:
   - **CPO.** It is in volume at NVIDIA and uses 4x fewer lasers per port ([NVDA-SR]). It moves value to TSMC, SPIL and NVIDIA.
   - **Chinese share and policy.** Chinese makers hold about 56% of module capacity ([TF-CN]). The FCC import ban is still a draft.
   - **NVIDIA in-sourcing**, through optical engines and equity stakes in LITE, COHR and Corning.
   - **Double-ordering.** Signals are rising:
     - Inventory: AAOI 2.06x since Dec-2025; CRDO +58% while revenue rose 24% over the same window [C].
     - Prepayments: Innolight >10x, Eoptolink 77x ([CN-Q3]).
     - Customer concentration: CRDO 51% from one customer, AAOI top-3 92%, CIEN top-2 42%.
   - **Fewer transceivers per accelerator** in TPU and multi-plane networks ([LC-OCT]).
6. **The 2027 setup** [C]:
   - Guidance midpoints imply next-quarter growth of +30% (CIEN) to +200% (AAOI) year on year.
   - Annual guides: CIEN FY27 +33.0%, ANET FY27 +39.1%, CLS 2027 +90.5%, MRVL FY28 >+80%.
   - LightCounting's base case is Ethernet transceivers +120% in 2026, then +76% in 2027 ([LC-OCT]).
   - The sell side expects 71-79M 1.6T units in 2027, against >10M in 2026: up to 7-8x ([SELL-16T], [CIGNAL]).
   - **Read:** 2027 growth is supply-gated and highly visible (backlogs, LTAs, prepayments). The risk sits in 2028, when capacity lands together and capex growth decelerates. [I]
7. **For the leveraged spray: the bottleneck is a reason to own the scarce layers, not a reason to lever single optics names.** [C]/[I]
   - Under the shared growth formula, a 2x fund beats its stock only if the excess drift μ − r − s > 1.5σ² + ΔER.
   - At assumed σ of 0.6, 0.7 and 0.9, that hurdle is 55%, 74.5% and 122.5% a year (with 1% extra expense ratio).
   - The fundamentals here measure revenue and margins, not μ or σ.

---

## 1. Technology and timing

### 1.1 Data rates: 800G → 1.6T → 3.2T

- **1Q26 volumes (Cignal AI)** [M] ([CIGNAL], 2026-06-18):
  - about 20M 400G-and-faster modules shipped in the quarter (+145% YoY);
  - 1.6T up 50% quarter on quarter;
  - more than 10M 1.6T units expected in 2026, nearly all DR (silicon photonics);
  - datacom optical components $7.7B in the quarter (more than 2x YoY).
- **1.6T ramp status.**
  - Marvell: "Our 1.6T business is in high-volume production"; 800G demand "remains strong" [M] ([MRVL-CALL], 2026-12-01).
  - Coherent: ramping 1.6T with multiple customers; "800-gig revenue continues to grow through calendar '27" [M] ([COHR-CALL], 2026-11-04).
  - Celestica: early production volumes for 1.6T programs [S] ([CLS-SUM], 2026-10-27).
  - Eoptolink: 1.6T ramp delayed by shortages [S] ([CN-Q3], 2026-10-30).
  - AAOI: a faster move to 1.6T and a revised manufacturing timetable [S] ([AAOI-CALL], 2026-11-05).
- **2027 1.6T volume forecasts** [S] ([SELL-16T], 2026; the Morgan Stanley revision is dated May 2026):
  - Goldman Sachs 71.4M units (from 42M); Morgan Stanley 79M (from 24M).
  - Against Cignal's ">10M" in 2026, that is at most 7.1x and 7.9x [C]. These are upper bounds because the 2026 figure is a floor.
  - Sell-side volume forecasts in a shortage embed customer forecasts, which may include double-ordering. [I]
- **3.2T** [S]:
  - 400G-per-lane parts were shown at OFC 2026 (March 2026): Broadcom's Taurus BCM83640, which it calls the first 400G/lane DSP ([AVGO-TAURUS]); Coherent's 400G/lane differential EML, a silicon-photonics PIC and a 3.2T OSFP pluggable ([COHR-OFC]); Eoptolink's 1.6T DR4 at 400G per lane.
  - OpenLight 3.2T DR8 PIC beta samples are due in Q4 2026 ([OPENLIGHT]).
  - Marvell demonstrated a 2nm 400G/lane PAM DSP at ECOC [M] ([MRVL-CALL]).
  - Timing: small volumes in 2H 2027 ([NADDOD], undated 2026) or end-2027 / early-2028 ([EM-32T], 2026-03-20).
  - **Read:** 2027 is the 1.6T year; 3.2T is 2028 revenue. [I]

### 1.2 Scale-out vs scale-up vs scale-across

- **Scale-out (between racks, Ethernet / InfiniBand).**
  - Arista AI networking: about $3.5B in 2026, doubling to about $7B in 2027 [M] ([ANET-CALL], 2026-11-03).
  - NVIDIA Spectrum-X Ethernet: 2.6x YoY in FQ2 FY27 [S] ([NVDA-FY27Q2], 2026-08-26).
  - Broadcom Tomahawk 6 is "the only switch in its class shipping in volume". Tomahawk 7 (200T) is expected late 2027 and "will surpass Tomahawk 6" [M] ([AVGO-CALL], 2026-12-09).
  - Marvell scale-out switching: more than double in FY27 and again in FY28. Teralynx T100 (102.4T) ramps "by the end of next year, but certainly more meaningfully in the '28 timeframe" [M] ([MRVL-CALL]).
  - InfiniBand: no separate revenue figure found.
- **Scale-up (inside the accelerator domain).**
  - Today it is copper. Broadcom: scale-up "is still very much in copper". Ethernet scale-up arrives in the "middle of the second half of '27, but definitely in '28" [M] ([AVGO-CALL]).
  - Arista: ESUN-based scale-up trials in 2027, production in 2028; "I don't think there's a material number associated with scale up in '27" [M] ([ANET-CALL]; [ANET-SA], 2026-11-04).
  - Marvell [M] ([MRVL-CALL]):
    - "there is no longer a market for dedicated UALink switches";
    - scale-up switching to "significantly exceed $1 billion" in FY28;
    - scale-up optics above a $1B annual run-rate by end-FY28 and "multiple billions" in FY29;
    - pre-production today.
  - Coherent: the first optical scale-up deployments use InP high-power CW lasers; VCSEL-based NPO comes in early 2028 [M] ([COHR-CALL]).
- **Scale-across (data center to data center).**
  - Ciena: scale-across is a major part of its $10.9B backlog [S] ([CIEN-SDX], 2026-12-11).
  - Marvell's 1.6T ZR/ZR+ revenue is "already approaching a billion-dollar annual run rate" [M] ([MRVL-CALL]).
  - Broadcom uses Jericho for scale-across [M] ([AVGO-CALL]).
  - Arista: scale-across was about 30% of AI demand in 2026 and is rising in 2027 [S] ([ANET-SA]).

### 1.3 Copper vs optics inside the rack (NVL72, NVL144, Rubin Ultra, Kyber)

- NVLink scale-up inside NVL72 and Vera Rubin racks runs on copper (Broadcom's industry view above [M]).
- Kyber supports "both copper and co-packaged optics scale-up" [M] ([NVDA-GTC], 2026-03-16).
- An NVLink 8 CPO ASIC brings silicon photonics to NVLink in 2028 [S] ([NVDA-HPCW], 2026-03-17).
- Vera Rubin Ultra is "on track" for 2027 and Feynman for 2028 [M] ([NVDA-SDX], 2026-11-19).
- Vera Rubin made nearly $20B in its first shipping quarter, with volume from August 2026 [S] ([NVDA-TIGER]).
- Copper AECs are the in-rack winner for now [M] ([CRDO-10Q], 2026-12-02; [CRDO-SUM]):
  - Credo's AECs drove more than 90% of its year-on-year revenue increase;
  - 1.6T AECs start ramping late in FY27, meaningful in FY28.
- **Read:** copper holds inside the rack through 2027, and optical scale-up is a 2028+ market expansion. This matters for lasers: the first scale-up optics use InP CW lasers (COHR), adding demand on the same constrained fabs. [I]

### 1.4 CPO, LPO/LRO, AEC

- **NVIDIA.**
  - Spectrum-X Ethernet Photonics entered full production with "4x fewer lasers" and a five-vendor CPO supply chain [S] ([NVDA-SR], 2026-08-15).
  - CPO for scale-out is "in volume production" [M] ([NVDA-SDX], 2026-11-19).
  - Lambda made the first production deployment of NVIDIA Photonics CPO switches, linking more than 10,000 GB300 GPUs [S] ([NVDA-TIGER]).
  - Vendor claims vs pluggables: 5x power efficiency, 15x reliability, 10% lower latency.
  - NVIDIA plans to scale optics manufacturing capacity fifteen-fold in 2027 [S] ([NVDA-SDX]).
  - SPIL optical-engine capacity for CPO rises 15x by mid-2027, then another 2x by end-2028 [M] ([NVDA-SUPPLY], 2026-10-21).
- **Broadcom.**
  - The 51.2T "Bailly" CPO switch is in volume manufacturing [S] ([CPO-ICON], 2026, citing TrendForce).
  - CPO was not discussed on the FQ4 call [M] ([AVGO-CALL]).
- **TSMC.** COUPE-on-substrate mass production is targeted for 2H 2026 [S] ([TF-COUPE], 2026-05-18).
- **Optical makers on CPO and NPO.**
  - Lumentum: "second major NPO/CPO win, backed by purchase commitments exceeding $5 billion" [M] ([LITE-PR], 2026-11-02).
  - Coherent [M] ([COHR-CALL]):
    - PhotonLink CPO/NPO scale-up shipments start in 2H CY2027;
    - PhotonLink revenue above $100M in the March quarter, and above $250M per quarter before end-CY2027;
    - chip-to-chip optics around 2029-30.
  - Fabrinet: NPO contributes in 2H FY27, CPO further out [S] ([FN-CALL]).
- **Arista (switch vendor view)** [M] ([ANET-CALL], 2026-11-03):
  - CPO will "come on to the market in the '28 to '30 time frame";
  - "long live pluggable optics".
- **Pluggables are evolving.** Cisco and NVIDIA announced USFP, a 400G-per-lane pluggable form factor (12.8T in an OSFP-size footprint) [M] ([CSCO-USFP], OCP Summit, 2026-10).
- **LPO/LRO.**
  - No reliable deployment share was found.
  - Market-size estimates for 2025 conflict ($0.38B to $2.07B) [S].
  - OpenLight offers 1.6T DR8 LRO and LPO variants ([OPENLIGHT]).
- **Tracker views.**
  - Cignal: CPO reaches tens of millions of ports a year by 2030; optical circuit switches (OCS) exceed $1B in 2026 [M] ([CIGNAL]).
  - LightCounting: optics were 3.1% of top-5 cloud capex in 2026 (2.7% in 2025), rising to 4.1% by 2031 [M] ([LC-MAR], 2026-03-10).
  - TrendForce: AI optical transceiver market $16.5B (2025) → $26B (2026), +57.6% [M]/[C] ([TF-XCVR], 2026-04-20).

### 1.5 Coherent DCI and ZR (CIEN, MRVL, COHR)

- **Ciena** [M] ([CIEN-PR], 2026-12-10; [CIEN-SA], [CIEN-SDX]):
  - Optical Networking $1,298.1M = 72.2% of FQ4 FY26 revenue [C];
  - record orders; backlog $10.9B, more than 2x a year earlier, with deliveries into 2028;
  - direct cloud revenue up about 68% [S].
- **Marvell:** ZR/ZR+ approaching a $1B run-rate [M] ([MRVL-CALL]).
- **Cignal:** Acacia (Cisco) leads Meta's 800ZR+ [M] ([CIGNAL]).
- **Coherent:** no ZR revenue figure found.

### 1.6 Fiber (GLW) and hollow-core

- **TrendForce fiber outlook** [M] ([TF-FIBER], 2026-10-19):
  - 2026 shortfall of 180M fiber-km against demand of 577M fiber-km, so 31.2% of demand is unmet [C];
  - utilization 92%; inventory about 1 month (4 months in 2024);
  - spot prices vs 2025: telecom fiber ~3.7x, bend-insensitive >5x, AI backbone ~2.8x;
  - new preform capacity takes 18-24 months; shortage "until at least 2028";
  - data centers' share of demand rises from 18-20% to 30-35% in 2027.
- **Corning Q3 2026** [M] ([GLW-PR], 2026-10-27):
  - Optical Communications $2.38B (+44%), 49.0% of GAAP sales [C];
  - Enterprise Networks +84%; Gen-AI sales more than doubled;
  - segment net income $532M, a 22.4% segment net margin [C].
- **NVIDIA-Corning (May 2026)** [S] ([GLW-NVDA], 2026-05-06; [GLW-BB]):
  - NVIDIA invests $500M, with the right to buy up to 15M Corning shares at $180;
  - US optical-connectivity capacity rises 10x, US fiber capacity +50%, through three new plants in North Carolina and Texas.
  - [GLW-TOMS] reported $300M; the discrepancy is unresolved.
- **Other Corning contracts** [S] ([TF-FIBER] and search summaries):
  - Meta-Corning deal up to $6B (January 2026); the first plant (Hickory, NC) broke ground 2026-03-31.
  - Verizon-Corning: 129M fiber-km for 2027-2032 delivery (September 2026).
- **Hollow-core fiber.**
  - Microsoft is scaling it with Corning and Heraeus ([AZURE-HCF], Sept 2025) and has scaled up production ([FBA-HCF], 2026-04-02).
  - 1,280 km is deployed carrying live traffic ([IEEE-HCF], date not confirmed).
  - **Read:** a DCI and latency niche in 2027, not a volume driver. [I]

---

## 2. Supply

### 2.1 The laser bottleneck (InP EML and CW lasers)

- **Capacity and market shares (TrendForce)** [M] ([TF-LASER], 2026-06-03):
  - EML + CW-DFB capacity about 50.7M lasers a month in 2026, roughly 2x YoY; that is 608M a year annualized [C];
  - EML: Lumentum, Broadcom and Mitsubishi Electric hold about 72%;
  - CW-DFB: Broadcom and Sumitomo Electric lead, then Coherent and LandMark/LuxNet, together about 74%;
  - Lumentum demonstrated a 400G-per-lane EML at OFC 2026.
- **InP shortage (TrendForce)** [M] ([TF-INP], 2026-08-06):
  - the InP gap exceeds DRAM/NAND and is expected to persist beyond 2027;
  - China supplies about 70% of refined indium and has tightened export controls;
  - of the two laser suppliers NVIDIA funded, one doubled 6-inch capacity and plans another expansion by end-2027 (consistent with COHR); the other is upgrading a 6-inch line for 2028 mass production (consistent with LITE Greensboro).
- **Lumentum** [S] ([LITE-TOMS], 2026-07-31; [LITE-Q4-CALL], call 2026-08-11):
  - five InP fabs, shipping >30% below demand;
  - "I don't think we can service the demand that Nvidia and others are now putting on us";
  - supply up 50% from one December quarter to the next (said 2026-05-06);
  - Greensboro, NC: a converted gallium-arsenide fab, 4- and 6-inch capable, ramping around 2028;
  - more than 50% EML unit growth expected in the December-2026 quarter YoY;
  - pump lasers "effectively sold out";
  - added InP substrate supply from AXT.
- **Coherent** [M] ([COHR-CALL], 2026-11-04):
  - "We doubled our internal indium phosphide output capacity year-over-year in Q1, 1 quarter ahead of our original plan", and plans to "more than double ... again by the end of calendar '27";
  - 6-inch lines in Texas and Sweden yield above the 3-inch lines; Zurich 6-inch starts 1H CY2027;
  - more than five substrate suppliers, "secured" for the expansion;
  - internal/external laser mix unchanged in a year.
  - A 6-inch line yields more than 4x the devices of a 3-inch line at under half the cost (CEO, via [LITE-TOMS]).
- **NVIDIA's laser lock-up.**
  - NVIDIA invested $2B each in Lumentum and Coherent (2026-03-02) with multibillion purchase commitments and capacity-access rights [M] ([NVDA-LITE]; [TT-MAY], 2026-05-27).
  - TechTimes: this "$4B laser lockup pushes rivals past 2027", and analysts expect double-digit 200G EML price increases in 2026 [S] ([TT-MAY]).
  - NVIDIA extended the same approach to testing, substrates and optical engines through six-partner capacity prepayments [S] ([TT-OCT], 2026-10-22; terms in [NVDA-SUPPLY]).
- **Chinese share of EML/CW capacity:** 16.05% in 2025, rising to 27.58% in 2028 [M] ([TF-CN], 2026-08-05).
- **Not found:** Mitsubishi Electric, Sumitomo Electric and Broadcom laser capacity numbers or expansion dates.
- **Illustrative laser count, 1.6T only** [C]. Assumptions, not sourced:
  - 1.6T-DR8 has 8 lanes; lasers per module are assumed to be 2, 4 or 8 (CW shared by 4 lanes, shared by 2, or one EML per lane).
  - The 2027 sell-side volumes then need 143M-632M lasers, which is 23%-104% of 2026 annualized EML+CW capacity.
  - **Read:** whether lasers bind in 2027 depends on the silicon-photonics/CW share, where one laser feeds several lanes, and on CPO, with 4x fewer lasers per port. Laser-count efficiency is the main release valve; an EML-heavy 1.6T mix would absorb all of 2026 capacity alone. [I]

### 2.2 Silicon photonics, DSPs and other inputs

- **Silicon photonics.**
  - 1.6T DR is nearly all silicon photonics ([CIGNAL]).
  - TSMC COUPE is targeted for 2H 2026 ([TF-COUPE]).
  - Coherent did not discuss silicon photonics on its call ([COHR-CALL]).
- **DSPs.**
  - Marvell: "It's still very tight from a capacity standpoint", with no "fundamental relief" [M] ([MRVL-CALL]).
  - About $1B of capacity prepayments in FY27, which is 8.2% of implied FY27 revenue [C]; inventory $1.64B, +21% quarter on quarter.
  - Broadcom: supply of "wafers, memory substrates, all been so tight and precious" [M] ([AVGO-CALL]).
  - No DSP-specific shortage statement was found.
- **Credo (fabless)** [M] ([CRDO-10Q]):
  - $113.7M of refundable capacity-reservation deposits with assembly subcontractors, on 2-6-year terms;
  - purchase commitments $332.5M.
- **Component shortages at module makers:** Innolight's revenue missed consensus by about 3-4% on component shortages, and Eoptolink cited "shortage of key components" [S] ([CN-Q3], 2026-10-30).

### 2.3 Chinese transceiver makers, tariffs and export controls

- **Share.**
  - Chinese makers hold about 56% of module contract capacity in 2026; Innolight, Eoptolink and CIG together about 46% [M] ([TF-CN], 2026-08-05).
  - Innolight is #1 "by a wide margin" ([CIGNAL]).
  - ITIF [S] ([ITIF], 2026-11-23):
    - Chinese makers supply about two-thirds of units and about 60% of datacom revenue;
    - Innolight's US sales were 57.3% of its 2025 revenue;
    - Innolight and Eoptolink were expected to win about 80% of Google's >6M 800G-and-faster modules (TrendForce, Feb 2026).
- **Q3 2026 results** (reported 2026-10-29/30) [S] ([INNO-Q3], [CN-Q3]):

  | Maker | Q3 revenue (RMB) | YoY | Net profit (RMB) | Net margin [C] | Gross margin | Inventory cover [C] |
  |---|---|---|---|---|---|---|
  | Innolight (300308.SZ) | 27.77B | +171.8% | 8.59B (+173.7%) | 30.9% | 46.6% | 0.86 quarters |
  | Eoptolink (300502.SZ) | 10.94B | +80.3% (−13.0% QoQ) | 3.84B (+61.2%) | 35.1% | 46.3% | 1.59 quarters |
  | Suzhou TFC (300394.SZ) | 1.92B | +31.5% (24% below consensus) | 0.88B (+55.3%) | 45.7% | 65.0% | n/a |

  - Material prepayments rose more than 10x at Innolight and 77x at Eoptolink; TFC customer advances more than 3x [S] ([CN-Q3]).
  - Innolight's revenue is 2.54x Eoptolink's [C].
  - **Holdout-informed:** the shares fell after the results: Eoptolink −11.1% (then −15% intraday), TFC −19.8%, Innolight −8.5% [S] ([CN-SCMP], about 2026-10-30; only snippets seen).
- **Policy.**
  - On 2026-08-05, Reuters reported that the FCC was drafting a measure to bar imports of new Chinese optical-transceiver models, with Innolight the likely main target [S] ([DJ-FCC]).
  - Innolight was added to the Pentagon's Chinese-military list in June 2026 [S] (search summary of [DJ-FCC] / [TOMS-FCC]).
  - A related FCC proposal on equipment authorization was published 2026-08-07, with comments from 2026-09-08 [S] ([KH-FCC]; not re-verified).
  - Microsoft and others pressed to drop the ban [S].
  - SCMP reports an FCC "final decision" on equipment-authorization rules that eased fears ([SCMP-FCC], date not confirmed).
  - **Status:** no source found showing an enacted ban as of 2026-12-17.
  - Hedging: Innolight and Eoptolink run high-volume automated lines in Thailand [S] ([CP-FCC]); Eoptolink is expanding in Chengdu and Thailand ([CN-Q3]).
  - Tariffs: AAOI's 10-Q tags an "IEEPA Tariff Refund Claim" with no narrative [M] ([AAOI-10Q]). Tariff rates on modules: not found.
- **Read:** policy is two-sided. A ban would raise US-sourced module prices and share (AAOI, COHR, FN's customers), but would also cut supply for US hyperscalers that buy about 60% of datacom revenue from Chinese makers. That tightens the bottleneck and could slow deployments. [I]

### 2.4 Pricing, margins, lead times: who has pricing power

GAAP gross margin from Robinhood rows [C]. Non-GAAP figures are as reported [M].

| Layer | Name | Latest qtr | GAAP GM now | a year ago | 2 yrs ago | Incremental GM YoY | Reported non-GAAP GM |
|---|---|---|---|---|---|---|---|
| InP lasers / components / OCS | LITE | FQ1 FY27 | 51.0% | 34.0% | 23.1% | 63.5% | 53.2% ([LITE-PR]) |
| Lasers + transceivers | COHR | FQ1 FY27 | 39.1% | 36.6% | 34.1% | 44.2% | 40.6% ([COHR-PR]) |
| Transceivers | AAOI | Q3 2026 | 28.2% | 28.0% | 24.4% | 28.4% | 28.7% ([AAOI-PR]) |
| Contract manufacturing | FN | FQ1 FY27 | n/a in RH | | | | 12.1% vs 12.3% ([FN-PR]) |
| SerDes / DSP / AEC | CRDO | FQ2 FY27 | 63.9% | 67.5% | 63.2% | 60.2% | 67.6%; guide 65-67% ([CRDO-PR]) |
| DSP / custom silicon | MRVL | FQ3 FY27 | 52.8% | 51.6% | 23.0%* | 55.3% | 58.4%; guide 59-60% ([MRVL-CALL]) |
| Retimers / scale-up | ALAB | Q3 2026 | 72.3% | 76.2% | 77.7% | 69.7% | |
| Switch silicon + XPU | AVGO | FQ4 FY26 | 67.7% | 68.0% | 64.1% | 67.3% | |
| Ethernet switches | ANET | Q3 2026 | 63.6% | 64.6% | 64.2% | 61.9% | 64.0% vs 65.2%; guide 63-64% ([ANET-CALL]) |
| Switches / routers | CSCO | FQ1 FY27 | 63.7% | 65.5% | 65.9% | 56.2% | |
| DCI systems | CIEN | FQ4 FY26 | 40.5% | 42.7% | 40.9% | 33.7% | 41.5% after ~3.4 pts E&O charge; FY27 guide 46% ±1 ([CIEN-PR]) |
| GPU platform | NVDA | FQ2 FY27 | 75.0% | 72.4% | 75.1% | 77.4% | FQ3 74.9%; FQ4 guide 71-72% (memory costs) ([NVDA-PR], [NVDA-TIGER]) |
| Fiber / cable | GLW | Q3 2026 | 37.3% | 37.1% | 33.5% | 38.4% | |
| Test and measurement | KEYS | FQ4 FY26 | 66.2% | 61.2% | 62.3% | 78.6% | |
| Memory (comparison) | MU | FQ4 FY26 | 86.8% | 44.7% | 35.3% | 97.9% | |

\* MRVL's FQ3 FY25 row has a GAAP net loss of −$676M; the low margin reflects one-off items that were not investigated.

- **Lumentum is the one optics name whose margin path shows pricing power** [C]:
  - +17.0 pts of GAAP margin in a year and +27.9 pts in two;
  - incremental margin 63.5%, above its average margin.
  - Coherent's margin drivers in order: new products, 6-inch operating leverage, "pricing", then cost [M] ([COHR-CALL]). Coherent targets above 45% before end-CY2028.
- **Interconnect silicon (CRDO, ALAB) and switch vendors (ANET, CSCO) have high but falling margins.** Costs (memory, components) rise faster than their prices. Arista cited "product cost inflation" [M] ([ANET-CALL]). [C]/[I]
- **Module makers.**
  - Chinese leaders earn ~46% gross margin ([CN-Q3]), well above AAOI (28%) and above COHR's 39% on a blended basis.
  - Scale and laser access, not the assembly step, explain the gap. [I]
- **Fiber.** Spot prices are up 2.8-5x ([TF-FIBER]), yet Corning's GAAP margin is flat (37.3% vs 37.1%). Its volumes run on long-term agreements, so the price effect is delayed. [C]/[I]
- **Lead times.**
  - No numeric lead times were found.
  - Arista: about two quarters of direct visibility, and longer lead times for advanced AI products [M] ([ANET-CALL]).
  - Ciena's backlog delivers into 2028 [S] ([CIEN-SDX]).
- **Prices.**
  - Double-digit 200G EML price increases expected for 2026 [S] ([TT-MAY]).
  - Lumentum: demand outpacing supply through 2027, with "pricing elevated for long-term contracts" [S] ([LITE-SA-TR], StockAnalysis transcript summary seen only in a search result, Nov 2026; page not loaded).
  - Module selling-price trend: not found.

---

## 3. Latest results, company by company

### 3.1 Computed growth from Robinhood rows [C]

| Name | Quarter (end) | Revenue $M | YoY | QoQ | 2-yr multiple | TTM YoY |
|---|---|---|---|---|---|---|
| LITE | FQ1 FY27 (2026-09-26) | 1,262.6 | +136.5% | +25.5% | 3.75x | +103.2% |
| COHR | FQ1 FY27 (2026-09-30) | 2,370.3 | +49.9% | +15.9% | 1.76x | +30.8% |
| AAOI | Q3 2026 (2026-09-30) | 269.9 | +127.5% | +40.6% | 4.14x | +77.2% |
| CIEN | FQ4 FY26 (2026-10-31) | 1,797.6 | +33.0% | +7.6% | 1.60x | +35.6% |
| CRDO | FQ2 FY27 (2026-10-31) | 540.2 | +101.5% | +12.8% | 7.50x | +134.0% |
| MRVL | FQ3 FY27 (2026-10-31) | 3,155.2 | +52.1% | +15.2% | 2.08x | +35.1% |
| AVGO | FQ4 FY26 (2026-11-01) | 35,442 | +96.7% | +19.8% | 2.52x | +66.7% |
| ANET | Q3 2026 (2026-09-30) | 3,657.6 | +58.5% | +20.5% | 2.02x | +40.7% |
| NVDA | FQ2 FY27 (2026-07-26) | 96,221 | +105.9% | +17.9% | 3.20x | +83.4% |
| ALAB | Q3 2026 (2026-09-30) | 584.9 | +153.7% | +49.1% | 5.17x | +115.2% |
| GLW | Q3 2026 (2026-09-30) | 4,855 | +18.4% | +7.8% | 1.43x | +18.8% |
| CSCO | FQ1 FY27 (2026-10-24) | 18,517 | +24.4% | +7.3% | 1.34x | +16.1% |
| KEYS | FQ4 FY26 (2026-10-31) | 1,994 | +40.5% | +8.0% | 1.55x | +33.2% |
| MU | FQ4 FY26 (2026-09-03) | 54,229 | +379.3% | +30.8% | 7.00x | +256.3% |

### 3.2 Guidance-implied growth for the next quarter [C]

Guide midpoint vs the same quarter a year earlier (Robinhood) and vs the latest quarter.

| Next quarter | Guide midpoint $M | YoY | QoQ |
|---|---|---|---|
| LITE FQ2 FY27 (Dec-26) | 1,600 | +140.4% | +26.7% |
| AAOI Q4 2026 | 402.5 | +199.8% | +49.1% |
| AVGO FQ1 FY27 (Jan-27) | 38,700 | +100.4% | +9.2% |
| NVDA FQ4 FY27 (Jan-27) | 130,000 | +90.8% | +12.3% (vs FQ3 $115.8B) |
| MRVL FQ4 FY27 (Jan-27) | 3,900 | +75.8% | +23.6% |
| CRDO FQ3 FY27 (Jan-27) | 650 | +59.7% | +20.3% |
| ANET Q4 2026 | 3,950 | +58.8% | +8.0% |
| COHR FQ2 FY27 (Dec-26) | 2,650 | +57.2% | +11.8% |
| CIEN FQ1 FY27 (Jan-27) | 1,850 | +29.6% | +2.9% |
| FN FQ2 FY27 (Dec-26) | 1,625 | n/a (no RH data) | +10.2% |
| CLS Q4 2026 | 6,425 | n/a | +10.2% |
| APH Q4 2026 | 10,400 | n/a | +1.7% |

### 3.3 Company notes

Report dates are the press-release dates. "Next report" dates come from Robinhood `get_earnings_calendar` (pulled 2026-12-17); APH and AVGO are verified, the rest tentative.

**Lumentum (LITE)**, reported 2026-11-02 ([LITE-PR]). Next report about 2027-02-02 (tentative).
- **Results** [C]: revenue $1,262.6M, +136.5% YoY. GAAP gross margin 51.0%; non-GAAP 53.2%; non-GAAP operating margin 42.3%.
- **Segments:** Components $754.2M (59.7% [C]), Systems $508.4M.
- **Drivers:** pump lasers and OCS led. OCS can become "a multi-billion-dollar annual revenue stream".
- **CPO:** second NPO/CPO win backed by more than $5B of purchase commitments.
- **Guide:** FQ2 $1.575-1.625B, non-GAAP operating margin 45-46%.
- **Customer concentration:** not found in the sources read.
- **Supply:** see 2.1.
- **Odd GAAP loss:** FQ4 FY26 shows a GAAP net loss of −$7,161.7M in Robinhood ([LITE-SN] confirms the loss). The cause was not established here.
- **Merger** [M] ([MRVL-LITE-8K], 2026-11-02; [MRVL-LITE-LR]):
  - Marvell agreed to acquire Lumentum, all stock, 4.500 MRVL shares per LITE share; MRVL holders own 67%, LITE 33%;
  - more than $1B of cost synergies;
  - close expected 1H 2028; Marvell now aims for end-CY2027 ([MRVL-CALL]);
  - Marvell says Lumentum's CY2027 plan implies more than $10.5B of revenue.
  - **Holdout-informed:** implied EV about $115B, a 23.9% premium to the 2026-10-28 unaffected price.

**Coherent (COHR)**, reported 2026-11-04 ([COHR-PR], [COHR-CALL]). Next report about 2027-02-03 (tentative).
- **Results:** revenue $2,370.3M, +49.9% [C] (+56% pro forma). Datacenter & Communications $1,951.7M (+79%; 82.3% of revenue [C]).
- **Margins:** non-GAAP gross margin 40.6%; operating margin 23.2%.
- **Cash:** capex $775.5M, 32.7% of revenue [C]; operating cash flow −$92.7M.
- **Guide:** FQ2 $2.55-2.75B, gross margin 40-42%.
- **Targets:** FY27 pro forma growth above 60%; first $3B quarter by end of FY27 (June 2027); "a clear line of sight" to a $4B quarter in FY28.
- **Oversupply view:** "I don't see an oversupply risk through calendar '28".
- **China:** in ultra-high-power lasers, "we really only have one competitor".
- **OCS:** "at least $4 billion by 2030".

**Fabrinet (FN)**, reported 2026-11-02 ([FN-PR]). Next report about 2027-02-01 (tentative).
- **Results:** revenue $1,474.5M, +50.8% [C]. Non-GAAP gross margin 12.1% (12.3% a year earlier).
- **Guide:** FQ2 $1.60-1.65B.
- **Capex:** $158.7M.
- **Data center** [S] ([FN-CALL]): $777M (+78%), 52.7% of sales [C].
- **Capacity:** Building 10 adds $3-3.5B of revenue capacity [S].
- **NVIDIA:** an August 2026 article mentions reduced business with key customer NVIDIA ([FN-OPTICS]; content not retrieved). Size not found.

**Applied Optoelectronics (AAOI)**, reported 2026-11-05 ([AAOI-PR], [AAOI-10Q]). Next report about 2027-02-25 (tentative).
- **Results:** revenue $269.9M, +127.5% [C]. Data center $155.6M, +254.2% [C]; CATV $110.9M. GAAP gross margin 28.2% [C].
- **Guide:** Q4 $385-420M, +199.8% YoY at the midpoint [C]. Consensus of about $427M sat above the range [S] ([AAOI-CALL]).
- **Capacity:** about 330k units/month now, more than 500k/month of 800G/1.6T by end-2026, more than 1M/month by end-2027. The US 2027 expansion runs late because of "longer than expected time to obtain necessary electrical power".
- **Concentration** (10-Q):
  - top three customers 41%, 28% and 23%, so the top 3 are 92% [C]; top ten 99%;
  - receivables $413.8M = 1.53 quarters of revenue [C], 56.7% of it from one distributor, Digicomm International [C].
- **Balance sheet:**
  - inventory $378.0M = 1.40 quarters of revenue, vs 1.36 at Dec-2025 [C];
  - nine-month PP&E purchases $702.1M = 1.15x nine-month revenue [C].
- **Contract:** a multi-year Tier-1 hyperscaler agreement worth $1-1.5B, June 2026 to May 2029 [S].

**Ciena (CIEN)**, reported 2026-12-10 ([CIEN-PR]). Next report about 2027-03-04 (tentative).
- **Results:** FQ4 revenue $1,797.6M, +33.0%; FY26 $6,466.5M, +35.6% [C].
- **Margins:** adjusted gross margin 41.5%, cut about 3.4 pts by an excess-and-obsolete inventory charge on routing/switching and legacy 6500 hardware.
  - StockAnalysis puts the charge at $128M, but $128M would be 7.1 pts of Q4 revenue [C]. The two figures do not reconcile.
- **Concentration:** two customers 42.0% of Q4 revenue (38.0% of FY).
- **Backlog:** $10.9B = 1.27 years of FY27 guidance and 1.69 years of FY26 revenue [C].
- **Guide:** FY27 $8.6B ±$0.2B, +33.0% (range +29.9% to +36.1%) [C]; FY27 adjusted gross margin 46% ±1; FQ1 $1.85B with gross margin 44-45%.
- **Supply** [S] ([CIEN-SDX]):
  - the CFO does not expect supply and demand to "come into balance before 2028": "we're so far behind right now";
  - two new long-term supply agreements signed in Q4.
- **Market reaction (live window, clean):** shares fell about 11.6% after the report ([CIEN-SDX], 2026-12-11).

**Credo (CRDO)**, reported 2026-12-01 ([CRDO-PR], [CRDO-10Q]). Next report about 2027-03-01 (tentative).
- **Results:** revenue $540.2M, +101.5% [C], above its own $525-535M guide.
- **Margins:** non-GAAP gross margin 67.6%; FQ3 guide 65-67%.
- **Guide:** FQ3 $645-655M, +59.7% YoY [C]. FY27 growth above 85% [S] ([CRDO-SUM]).
- **Concentration:**
  - Customer A 51% of revenue (16% a year earlier). End customers D and E 12% each (42% and 24% a year earlier).
  - Management named xAI as about half of revenue [S] ([CRDO-FOOL], 2026-12-02).
- **Balance sheet** [C]:
  - inventory $397.2M, +58.4% since 2026-05-02, while revenue rose 23.6% over the same two quarters;
  - inventory cover 0.74 quarters vs 0.57.
  - The 10-Q attributes the build to "unfulfilled backlog and related new product ramps".
- **Market reaction (live window, clean):** the stock fell after the report ([CRDO-FOOL]).

**Marvell (MRVL)**, reported 2026-12-01 ([MRVL-CALL]). Next report about 2027-03-04 (tentative).
- **Results:** revenue $3,155.2M, +52.1% [C]. Data center $2.65B (+75%; 84.0% of revenue [C]). Non-GAAP gross margin 58.4%.
- **Guide:** FQ4 $3.9B ±5%, +75.8% YoY [C].
- **Outlook:** FY28 revenue above $22B, more than 80% growth; +80.1% vs implied FY27 of $12.21B [C].
- **Interconnect:**
  - scale-out interconnect about 2x in FY27 and similar in FY28;
  - 1.6T in high-volume production;
  - ZR/ZR+ near a $1B run-rate;
  - scale-up optics above a $1B run-rate by end-FY28.
- **Supply:** "still very tight"; about $1B of prepayments; inventory $1.64B.
- **Concentration:** 85-90% of the transceivers and modules it ships go to the Big-4 US hyperscalers or into the US.

**Broadcom (AVGO)**, reported 2026-12-09 ([AVGO-PR], [AVGO-CALL]). Next report 2027-03-03 (verified).
- **Results:** revenue $35,442M, +96.7% [C]. Semiconductors $26.5B (+140%). AI semis $22.3B (+245%; 62.9% of revenue [C]).
- **Guide:** FQ1 FY27 $38.7B, +100.4% YoY [C], with AI $26.0B.
- **FY27 AI guide** raised to $125B (from $115B). That needs an average of $33.0B a quarter in Q2-Q4, 1.40x the FQ4 FY26 AI run-rate [C].
- **Networking:** Tomahawk 6 in volume; Tomahawk 7 late 2027.
- **Supply:** "Some delays, but still not in a massive manner". Demand "continues to exceed our ability to supply".
- **Customers:** XPU customers in volume go from 3 (2026) to 4 (FY27).
- **FY28:** Hock Tan declined to confirm a $230B FY28 AI figure.

**Arista (ANET)**, reported 2026-11-03 ([ANET-PR], [ANET-CALL], [ANET-SA]). Next report about 2027-02-11 (tentative).
- **Results:** revenue $3,657.6M, +58.5% [C]. Non-GAAP gross margin 64.0% (65.2% a year earlier).
- **Guide:** Q4 $3.9-4.0B, +58.8% [C]. FY27 +38-40% to about $18.5B; FY27 vs FY26 = +39.1% [C].
- **AI networking:** about $3.5B in 2026, about $7B in 2027.
- **Commitments and backlog** [C]:
  - purchase commitments $11.4B (from $9.7B; +17.5%) = 3.12 quarters of revenue;
  - deferred revenue $6.84B = 1.87 quarters;
  - inventory $3.21B = 0.88 quarters.
- **Concentration:** "at least 3 and maybe 4" customers at 10% or more.
- **CPO:** 2028-30.

**NVIDIA (NVDA)**, reported 2026-11-17 ([NVDA-PR]). Next report about 2027-02-24 (tentative).
- **Results:** revenue $115.8B (+103%). Data Center $107.6B (+110%). Non-GAAP gross margin 74.9%.
- **Guide:** Q4 $130.0B ±3%, +90.8% YoY [C]. Gross margin 71-72%, which management calls the trough (memory costs) [S].
- **Networking:**
  - more than $21B per the CFO [S] ([NVDA-SDX], [NVDA-NP]);
  - at least +156% vs $8.2B a year earlier ([NVDA-FY26Q3], 2025-11-19) [C];
  - at least 19.5% of Data Center [C].
  - Interconnect is growing faster than the platform: networking ≥+156% vs Data Center +110%. [C]
- **Purchase commitments:** $390B vs $279B, +39.8% in a quarter [C], mainly multi-year memory [S].
- **Leadership** [S] ([NVDA-TIGER]): CEO Jensen Huang resigned on 2026-11-12. CFO Colette Kress is interim CEO, and a search is under way.

**Celestica (CLS)**, reported 2026-10-26 ([CLS-PR]). Next report about 2027-01-27 (tentative).
- **Results:** revenue $5.83B, +82.8% [C]. CCS $4.87B (+102%). HPS about $2.3B (+70%), on 1.6T/800G switch programs.
- **Networking (CCS)** [S] ([CLS-SUM], [CLS-SN]): $3.26B vs $1.94B, +68.0% [C]; full-year 2026 networking about $11.8B (+66%).
- **Outlook:** 2026 $21.0B; 2027 $40.0B, +90.5% [C]; 2027 capex $1.5-2.0B.
- **Cash:** 2026 free cash flow cut to $460M; inventory $4.5B = 0.77 quarters [C].

**Corning (GLW)**, reported 2026-10-27 ([GLW-PR]). Next report about 2027-01-27 (tentative).
- **Results:** GAAP sales $4,855M, +18.4% [C]; core sales $5.08B (+19%). Optical Communications as in 1.6.
- **Guide:** Q4 core sales $5.2-5.3B.
- **Plan:** "Springboard" targets a $40B run-rate by end-2030.

**Amphenol (APH)**, reported 2026-10-28 ([APH-Q]). Next report 2027-01-27 (verified).
- **Results:** sales $10,229.7M (+65%; +37% organic). Orders $12.17B; book-to-bill 1.19 [C].
- **Guide:** Q4 $10.3-10.5B; IT datacom up mid-single digits quarter on quarter. FY26 $36.9-37.1B, including a CommScope contribution of $5.1B.
- **Not found:** IT datacom dollars.

---

## 4. Supply-demand timeline: capacity coming online

| Date | Event | Source |
|---|---|---|
| Sept-2026 qtr | COHR internal InP output 2x YoY, done a quarter early | [COHR-CALL] [M] |
| Dec-2026 qtr | LITE EML units >+50% YoY | [LITE-Q4-CALL] [S] |
| end-2026 | AAOI >500k units/month of 800G/1.6T | [AAOI-PR] [M] |
| 2H 2026 | TSMC COUPE on substrate in mass production (target) | [TF-COUPE] [S] |
| Mar-2027 qtr | COHR PhotonLink revenue >$100M | [COHR-CALL] [M] |
| 1H CY2027 | COHR Zurich 6-inch InP starts | [COHR-CALL] [M] |
| Apr-2027 | KYEC US test capacity in high volume (NVIDIA $1.1B advance) | [NVDA-SUPPLY] [M] |
| Q2 2027 → mid-2028 | Unimicron substrate capacity for NVIDIA | [NVDA-SUPPLY] [M] |
| mid-2027 | SPIL CPO optical engines 15x; LITE 200G ≥50% of EML volume | [NVDA-SUPPLY] [M]; [LITE-Q4-CALL] [S] |
| 2H CY2027 | COHR CPO/NPO scale-up shipments; Ethernet scale-up begins (AVGO); new CIEN LTAs help 2H FY27 | [COHR-CALL]; [AVGO-CALL]; [CIEN-SDX] |
| late 2027 | Broadcom Tomahawk 7 | [AVGO-CALL] [M] |
| end-CY2027 | COHR InP 2x again; AAOI >1M units/month (power-delayed); target close of MRVL-LITE | [COHR-CALL]; [AAOI-PR]; [MRVL-CALL] |
| 2028 | LITE Greensboro ramps; NVLink 8 CPO; Arista scale-up production; CPO broad adoption (Arista 2028-30); fiber shortage "until at least 2028"; CIEN balance "not before 2028" | [LITE-TOMS]; [NVDA-HPCW]; [ANET-CALL]; [TF-FIBER]; [CIEN-SDX] |
| end-2028 | SPIL CPO engines another 2x; Amkor interposer +300% | [NVDA-SUPPLY] [M] |

**Read** [I]: the pieces of new capacity — 6-inch InP at two US-anchored makers, CPO engines that use 4x fewer lasers per port, new fiber preforms, and Chinese EML/CW share rising to 27.6% by 2028 ([TF-CN]) — converge on 2028. That is the year to watch for price normalization, the end of the margin-expansion phase at the laser layer, and a possible inventory correction. 2027 looks supply-gated.

---

## 5. Answers

### 5.1 Is optics the binding constraint now?

**For optics revenue, yes.** Measured evidence:
- Lumentum ships >30% below demand on five fabs ([LITE-TOMS]).
- Ciena is "so far behind", with $10.9B of backlog, 1.69 years of FY26 revenue [C] ([CIEN-SDX]).
- Coherent names InP as a constraint ([COHR-CALL]).
- Marvell: "still very tight" ([MRVL-CALL]).
- The Chinese leaders missed on component shortages ([CN-Q3]).
- NVIDIA locked up laser supply with $4B of equity plus purchase commitments ([TT-MAY]).
- Laser makers' margins are rising fastest: LITE +17 pts YoY [C].

**For AI deployment overall, no; it is one of several.** Measured evidence:
- NVIDIA's named constraints are wafers, substrates, packaging and memory ([NVDA-TIGER]).
- Broadcom's are wafers, memory and substrates ([AVGO-CALL]).
- Power delays AAOI's US plant ([AAOI-PR]).
- Memory has the most pricing power: MU incremental gross margin 97.9% [C].

**Inference** [I]: the owner's tip that optics sees "higher inflows, like networking" matches the fundamentals.
- Interconnect revenue is growing faster than compute: NVDA networking ≥+156% vs Data Center +110%; AVGO AI +245%; ALAB +153.7%; LITE +136.5%; CRDO +101.5% [C].
- But optics is a downstream bottleneck. If memory or packaging slows accelerator shipments, optics demand slows with them.

### 5.2 How long does it last?

- Tight through CY2027, with balance "not before 2028" (CIEN). Coherent sees no oversupply risk "through calendar '28". TrendForce expects the InP imbalance beyond 2027 and the fiber shortage until at least 2028.
- Capacity dates are in section 4.
- **Read** [I]: the best estimate for the end of the laser-pricing phase is 2028. Forecasters' track record (LightCounting: mid-2026, then end-2026) argues for not betting on an earlier end. The 2028 convergence of capacity argues against assuming the bottleneck lasts beyond it.

### 5.3 Who captures the margin?

Ranked by evidence of pricing power, from the table in 2.4 [C]/[I]:
1. **Memory** (outside optics, but it competes for the same capex dollars and sets the platform's cost inflation).
2. **InP lasers.** LITE is the cleanest case. COHR is diluted by modules and industrial lines.
3. **Switch and platform silicon** (NVDA, AVGO). Margins are high and stable; they capture value by integrating CPO and buying capacity rights.
4. **DSP, AEC and retimer silicon** (CRDO, MRVL, ALAB). Margins are high but slightly falling, and customer concentration is extreme.
5. **Systems** (ANET, CSCO, CIEN). Gross margins fall 1-2 pts on cost inflation. CIEN expects recovery to 46% in FY27.
6. **Modules.** Chinese leaders earn about 46% with scale; AAOI 28%.
7. **Contract manufacturing** (FN 12%, CLS about 9% adjusted operating margin [S]).
8. **Fiber.** Spot prices are up sharply, but Corning's company margin is flat so far.

### 5.4 What could disrupt it?

1. **CPO displacing pluggables.**
   - Size: NVIDIA claims 4x fewer lasers per port ([NVDA-SR]).
   - Timing: NVIDIA scale-out CPO is in volume now; broad adoption 2028-30 (Arista); Cignal sees tens of millions of ports by 2030.
   - Effect: value moves from module assemblers (FN, AAOI, the Chinese makers) to TSMC COUPE, SPIL, NVIDIA and Broadcom. Lasers stay in the bill of materials as external light sources, and Lumentum and Coherent have CPO/NPO wins.
   - Net [I]: negative for module makers from 2028, roughly neutral for laser makers in units, and negative for laser pricing once 6-inch capacity lands.
2. **Chinese share gains.**
   - The 56% capacity share and Innolight's #1 position ([TF-CN], [CIGNAL]) already put the price ceiling on modules.
   - Chinese EML/CW share rises to 27.6% by 2028 ([TF-CN]), which erodes the laser layer's scarcity.
   - A US ban (draft only) would work in the other direction.
3. **NVIDIA in-sourcing.**
   - Equity and capacity rights at LITE, COHR and Corning; its own CPO switches; SPIL optical engines.
   - Fabrinet reportedly lost some NVIDIA business ([FN-OPTICS], unverified size).
   - Read [I]: NVIDIA is turning optics into a controlled input. That caps laser makers' pricing power at its largest buyer.
4. **Double-ordering** [C]. Evidence:
   - inventory: AAOI 2.06x since Dec-2025; CRDO +58% vs revenue +24%; Eoptolink 1.59 quarters; Innolight 0.86;
   - prepayments: Innolight >10x, Eoptolink 77x;
   - receivables: AAOI 1.53 quarters, 57% from one distributor;
   - legacy write-down: CIEN's charge on legacy products;
   - concentration: CRDO customer A 51%, AAOI top-3 92%, CIEN top-2 42%.
   - These signals fit both a real shortage and hoarding. [I] They would separate on falling book-to-bill (APH 1.19 now), cancellations, or rising inventory cover two quarters in a row.
5. **Fewer optics per accelerator.**
   - LightCounting: TPU-based and multi-plane networks need fewer transceivers per XPU. Its 2027 base assumes capex +50%, against about 70% expected by some forecasters including NVIDIA ([LC-OCT]).
   - Scale-up stays copper through 2027.
6. **Governance and event risk.** NVIDIA's CEO resigned on 2026-11-12 ([NVDA-TIGER]). The MRVL-LITE merger is pending.

### 5.5 The 2027 setup

- **Base case** [I]: a supply-gated growth year with unusually high visibility.
  - Next-quarter guides imply +30% to +200% YoY (3.2).
  - Annual guides: CIEN FY27 +33%, ANET FY27 +39%, CLS 2027 +90.5%, AVGO FY27 AI $125B, MRVL FY28 >+80%.
  - LightCounting expects Ethernet transceivers +76% after +120%, a 3.87x level vs 2025 [C].
- **The debate is about 2028, not 2027.**
  - The sell-side 1.6T forecasts (up to 7.9x the 2026 floor) and the prepayment surge make 2027 orders front-loaded.
  - Any capex pause in 2H 2027 would meet the 2028 capacity wave.
- **Falsifiable checkpoints** (report dates from Robinhood, mostly tentative):

| Date | Check | "Bottleneck intact" if | "Weakening" if |
|---|---|---|---|
| 2027-01-27 | APH Q4; GLW Q4; CLS Q4 + 2027 | APH book-to-bill ≥1.0; GLW Optical growth ≥+30%; CLS keeps $40B | book-to-bill <1.0; CLS cuts 2027 |
| 2027-02-02/03 | LITE FQ2; COHR FQ2 | LITE ≥$1.575B with GAAP gross margin ≥51%; COHR ≥$2.55B and InP plan on track | LITE gross margin falls QoQ; COHR cites pricing pressure |
| 2027-02-11 | ANET Q4 + FY27 | FY27 +38-40% kept; purchase commitments up | commitments down; gross margin <63% |
| 2027-02-24 | NVDA FQ4 | networking share of Data Center ≥ 19.5% | networking growth < Data Center growth |
| 2027-02-25 | AAOI Q4 | ≥$385M; inventory cover ≤1.4 quarters | inventory cover rising; receivables >1.5 quarters |
| 2027-03-01/04 | CRDO FQ3; AVGO FQ1; CIEN FQ1; MRVL FQ4 | CRDO ≥$645M; AVGO AI ≥$26B; CIEN backlog ≥$10.9B, gross margin 44-45%; MRVL ≥$3.7B (−5%) | CIEN backlog falls; CRDO inventory cover >0.8 quarters |
| Apr-2027 (not verified) | Chinese makers' Q1 | QoQ growth resumes; prepayments convert to revenue | Eoptolink down a second quarter; inventory up again |
| any time | FCC rule; LightCounting/TrendForce revisions | ban enacted (US makers up, supply tighter) | 2027 cuts below +76% |

---

## 6. Mapping to the leveraged-fund play (F and y)

**Math** (shared context; no fund or rule return computed):
- Growth of a daily-reset fund: g_L = r + L(μ − r) − L²σ²/2 − (L − 1)s − ER.
- L beats 1x iff μ − r − s > (L + 1)σ²/2 + ΔER/(L − 1).
- Kelly leverage: L* = (μ − r − s)/σ².

**Grid on assumed σ (not measured), ΔER = 1%** [C] (`letf_breakeven_grid` in the JSON):

| σ (assumed) | 2x beats 1x if excess drift > | Kelly L* ≥ 2 needs excess drift ≥ | 3x beats 1x if > | Kelly L* ≥ 3 needs ≥ |
|---|---|---|---|---|
| 0.30 | 14.5% | 18% | 18.5% | 27% |
| 0.40 | 25.0% | 32% | 32.5% | 48% |
| 0.50 | 38.5% | 50% | 50.5% | 75% |
| 0.60 | 55.0% | 72% | 72.5% | 108% |
| 0.70 | 74.5% | 98% | 98.5% | 147% |
| 0.90 | 122.5% | 162% | 162.5% | 243% |

- **Worked example** [C], with assumed σ = 0.60 and excess drift 30%/yr: Kelly L* = 0.83, and g_2 − g_1 = −25 pts/yr.
- **Prior evidence** (`LEARNED.md`, **holdout-informed**): 2x single-stock funds grew 4.2%/yr vs 28.4%/yr for their stocks in 2022-25.

**What T2 implies for F** [I]. These are hypotheses for the pre-registered program, not rules; T2 has no return evidence.
1. **Where to have exposure.** The bottleneck rewards the scarce layers: InP lasers, interconnect and switch silicon, and memory. It does not reward assembly (FN) or high-concentration mid-tier module makers (AAOI).
2. **How much leverage.**
   - Optics single names are high-σ. Their volatility was not measured here; measuring it would be holdout-informed.
   - A 2x single-stock fund needs excess drift of roughly 55-120%+ a year to beat the stock at plausible σ.
   - Revenue growth of 50-140% is not drift: prices already discount it.
   - So the thesis supports 1x (or small) single-name optics exposure, with leverage applied to lower-σ diversified baskets, where (L + 1)σ²/2 is small.
3. **When to stop.**
   - The bottleneck has a dated horizon: capacity converges in 2028, and CIEN and COHR both frame 2028 as the balance point.
   - A long-term levered position in the laser layer carries a known regime-change risk then.
   - The 5.5 checkpoints are candidate "thesis-off" monitors. They should be pre-registered as descriptive monitors and not fitted to holdout returns.
4. **y (take-profit).** Fundamentals say nothing about a +x% threshold. One relevant fact: results days can move these names sharply against good numbers. CIEN fell about 11.6% on a raised outlook (live window, clean).

---

## 7. Universe: extensions and why

`src/fearsignal/universe.py`: `networking_optics` = ANET, CSCO, CIEN, LITE, COHR, AAOI, FN, APH, GLW, KEYS.
- **Do not edit that file for this thesis.** Prospective model code may read it. Keep any thesis grouping in `research/fy`.
- **Already in the universe under other groups, with direct T2 evidence.** Recommend an `interconnect` thesis tag on top of `networking_optics`:
  - CRDO (AEC/DSP; the copper-in-rack winner);
  - MRVL (DSPs, ZR, scale-up optics; acquiring LITE);
  - AVGO (Tomahawk, Jericho, lasers, CPO);
  - ALAB (retimers, scale-up);
  - NVDA (networking ≥$21B a quarter; CPO);
  - CLS (1.6T/800G switch programs);
  - TSM (COUPE, the CPO foundry).
- **In the universe but not researched in T2:** MTSI and SMTC (optical drivers/analog), TSEM and GFS (silicon-photonics foundries), JBL, AMKR and ASX (packaging/assembly). They are candidates for the tag only after a check.
- **MU:** keep it in `foundry_memory`. It is the comparison bottleneck, not optics.
- **New US-listed candidate: AXTI** (InP substrates). Lumentum said it added AXT substrate supply ([LITE-Q4-CALL], 2026-08). Evidence here is thin; watch, but do not add without a dedicated check.
- **Foreign comparables, watch-only** (not US-listed; read-through on demand and pricing):
  - Innolight (300308.SZ), Eoptolink (300502.SZ), Suzhou TFC (300394.SZ);
  - laser suppliers Mitsubishi Electric and Sumitomo Electric (their capacity numbers were not found).
- **Structural change:** if MRVL-LITE closes (target end-CY2027, 1H 2028 at announcement), LITE leaves the universe. MRVL becomes the main US-listed InP-laser-plus-DSP name.

---

## 8. Measured vs inferred: what this note does not know

- **Measured:** revenue, segment lines, guidance, backlog, commitments, inventory, customer shares, margins, capacity plans and tracker estimates, each dated in section 10.
- **Inferred:**
  - that optics is a second-tier bottleneck to memory and packaging;
  - that 2028 is the convergence year;
  - the margin-capture ranking;
  - the CPO, NVIDIA and policy effects;
  - every statement about F and y.
- **Not estimated anywhere here:** stock drift μ, volatility σ, valuation, or what the market already prices.

---

## 9. Gaps (not closed)

1. Mitsubishi Electric, Sumitomo Electric and Broadcom laser capacity numbers and expansion dates.
2. Numeric lead times for lasers, DSPs or modules. Module selling-price trend (only "double-digit 200G EML increases", from a secondary source).
3. LPO/LRO deployment share; 2025 market-size estimates conflict.
4. NVIDIA networking by product (InfiniBand vs Spectrum-X vs NVLink). Its official YoY growth; only "more than $21B" was found.
5. Fabrinet's NVIDIA exposure and the size of the reported reduction (the optics.org article did not load).
6. Amphenol IT datacom revenue in dollars. Celestica networking figures come from secondary summaries only.
7. Lumentum's FQ4 FY26 GAAP loss of −$7.16B: cause not established.
8. Ciena's inventory charge: the $128M (secondary) and the ~3.4 pts (release) figures do not reconcile.
9. FCC: date and scope of the "final decision" SCMP reported. No tariff rates for modules found.
10. Hollow-core deployment total: the 1,280 km figure is undated.
11. NVIDIA FY28 outlook: SDxCentral says a figure was raised from 70% to 75%, with the base unclear; not verified against a transcript.
12. Coherent customer concentration and its internal/external laser split (not disclosed).
13. Optics single-name σ and μ were deliberately not measured (holdout window); the leverage tables use assumed σ.
14. Broadcom Bailly CPO volume and USFP: exact dates not confirmed.
15. MU's FQ1 FY27 results are not in the Robinhood rows used.

---

## 10. Sources

Companies:
- [LITE-PR]: Lumentum FQ1 FY27 release, 2026-11-02.
- [LITE-Q1-SUM]: Quartr summary of Lumentum FQ1 FY27, 2026-11-02 (secondary).
- [LITE-Q4-CALL]: Zacks summary of Lumentum's FQ4 FY26 call (call 2026-08-11; secondary).
- [LITE-TOMS]: Tom's Hardware, Lumentum CEO on the InP shortage, 2026-07-31 (remarks July 2026; secondary).
- [LITE-SN]: StorageNewsletter on Lumentum FQ1 FY27, 2026-12-02 (secondary).
- [LITE-SA-TR]: StockAnalysis transcript page for Lumentum, Nov 2026 (secondary; not loaded).
- [MRVL-LITE-8K]: Marvell 8-K exhibit 99.1 on the Lumentum acquisition, 2026-11-02.
- [MRVL-LITE-LR]: Light Reading on the deal, 2026-11-02/03 (secondary).
- [NVDA-LITE]: NVIDIA-Lumentum partnership release, 2026-03-02.
- [COHR-PR]: Coherent FQ1 FY27 release, 2026-11-04.
- [COHR-CALL]: Coherent FQ1 FY27 call transcript (TradingKey), 2026-11-04.
- [COHR-OFC]: LEDinside on Coherent at OFC 2026, March 2026 (secondary).
- [FN-PR]: Fabrinet FQ1 FY27 release, 2026-11-02.
- [FN-CALL]: Zacks summary of Fabrinet's call, about 2026-11-03 (secondary).
- [FN-OPTICS]: optics.org on Fabrinet, August 2026 (secondary; not loaded).
- [AAOI-PR]: AAOI Q3 2026 release, 2026-11-05.
- [AAOI-10Q]: AAOI 10-Q, filed 2026-11-05.
- [AAOI-CALL]: Zacks summary of AAOI's Q3 call, about 2026-11-05 (secondary).
- [CIEN-PR]: Ciena FQ4 FY26 release (Business Wire), 2026-12-10.
- [CIEN-SDX]: SDxCentral on Ciena, 2026-12-11 (secondary).
- [CIEN-SA]: StockAnalysis on Ciena, 2026-12-10/11 (secondary).
- [CRDO-PR]: Credo FQ2 FY27 release, 2026-12-01.
- [CRDO-10Q]: Credo 10-Q, filed 2026-12-02.
- [CRDO-FOOL]: Motley Fool on Credo's results, 2026-12-02 (secondary).
- [CRDO-SUM]: Quartr summary of Credo FQ2 FY27, 2026-12-01 (secondary).
- [MRVL-CALL]: Marvell FQ3 FY27 call transcript, 2026-12-01.
- [AVGO-PR]: Broadcom FQ4 FY26 release (8-K exhibit 99), 2026-12-09.
- [AVGO-CALL]: Broadcom FQ4 FY26 call transcript, 2026-12-09.
- [AVGO-TAURUS]: Broadcom blog on 400G/lane optics, OFC 2026 (exact date not confirmed).
- [ANET-PR]: Arista Q3 2026 release (exhibit 99.1), 2026-11-03.
- [ANET-CALL]: Arista Q3 2026 call transcript (TradingKey; auto-transcribed), 2026-11-03.
- [ANET-SA]: SiliconANGLE on Arista's quarter, 2026-11-04 (secondary).
- [NVDA-PR]: NVIDIA FQ3 FY27 release, 2026-11-17.
- [NVDA-SDX]: SDxCentral on NVIDIA networking, 2026-11-19 (secondary).
- [NVDA-TIGER]: Tiger summary of NVIDIA's FQ3 call, 2026-11-18 (secondary).
- [NVDA-NP]: The Next Platform on NVIDIA's quarter, 2026-11-18 (secondary; paywalled).
- [NVDA-FY26Q3]: NVIDIA FQ3 FY26 release, 2025-11-19.
- [NVDA-FY27Q2]: NVIDIA FQ2 FY27 release, 2026-08-26.
- [NVDA-SUPPLY]: NVIDIA and supply-chain partners expand capacity, 2026-10-21.
- [NVDA-GTC]: NVIDIA GTC 2026 news blog, 2026-03-16.
- [NVDA-HPCW]: HPCwire on NVIDIA's roadmap, 2026-03-17 (secondary).
- [NVDA-SR]: StorageReview on Spectrum-X Ethernet Photonics, 2026-08-15 (secondary).
- [CSCO-USFP]: Cisco blog on USFP, OCP Summit, 2026-10.
- [CLS-PR]: Celestica Q3 2026 release, 2026-10-26.
- [CLS-SN]: StorageNewsletter on Celestica, 2026-10-28 (secondary).
- [CLS-SUM]: summary of Celestica's Q3 call, 2026-10-27 (secondary).
- [GLW-PR]: Corning Q3 2026 release (exhibit 99), 2026-10-27.
- [GLW-NVDA]: TNW on NVIDIA's Corning investment, 2026-05-06 (secondary).
- [GLW-BB]: Broadband Breakfast on Corning's new plants, May 2026 (secondary).
- [GLW-TOMS]: Tom's Hardware on the NVIDIA-Corning deal, May 2026 (secondary; reports $300M).
- [APH-Q]: Quartr page for Amphenol Q3 2026, 2026-10-28.
- [CN-Q3]: InnovestX on Innolight, Eoptolink and TFC Q3 2026, 2026-10-30 (secondary).
- [INNO-Q3]: Eastmoney on Innolight Q3 2026, 2026-10-30 (secondary).
- [CN-SCMP]: SCMP on the Chinese optical suppliers' sell-off, about 2026-10-30 (secondary; only snippets seen).

Trackers, technology and policy:
- [CIGNAL]: Cignal AI, 1Q26 datacom optical components, 2026-06-18.
- [LC-OCT]: Lightwave on LightCounting's Ethernet transceiver forecast, 2026-10-08.
- [LC-MAR]: Lightwave on LightCounting's scale-up and CPO view, 2026-03-10.
- [TF-XCVR]: TrendForce, AI optical transceiver market, 2026-04-20.
- [TF-LASER]: TrendForce, EML and CW-DFB capacity, 2026-06-03.
- [TF-CN]: TrendForce, Chinese module capacity share, 2026-08-05.
- [TF-INP]: TrendForce, InP shortage, 2026-08-06.
- [TF-FIBER]: TrendForce, fiber shortage, 2026-10-19.
- [TF-COUPE]: TrendForce, TSMC COUPE on substrate, 2026-05-18.
- [CPO-ICON]: I-Connect007 on NVIDIA and Broadcom CPO switch production, 2026 (date not confirmed).
- [SELL-16T]: 36Kr on sell-side 1.6T forecasts, 2026 (secondary).
- [NADDOD]: Naddod 3.2T/NPO market analysis, 2026 (date not confirmed).
- [EM-32T]: Eastmoney brokerage note on 3.2T, 2026-03-20.
- [OPENLIGHT]: Laser Focus World, OpenLight 3.2T DR8 PIC release, 2026 (date not confirmed).
- [TT-MAY]: TechTimes on the laser shortage and NVIDIA's $4B lockup, 2026-05-27 (secondary).
- [TT-OCT]: TechTimes on NVIDIA's six-partner prepayments, 2026-10-22 (secondary).
- [ITIF]: ITIF on optical-transceiver trade restrictions, 2026-11-23.
- [DJ-FCC]: Dow Jones (via Morningstar) on the Reuters FCC report, 2026-08-05 (secondary).
- [TOMS-FCC]: Tom's Hardware on the FCC import-ban proposal, 2026-08 (date not confirmed).
- [CP-FCC]: Counterpoint on the FCC China ban, 2026 (date not confirmed).
- [SCMP-FCC]: SCMP on Chinese makers and the FCC rules update, 2026 (date not confirmed).
- [KH-FCC]: Keller and Heckman note on the FCC equipment-authorization proposal, 2026 (not re-verified).
- [AZURE-HCF]: Microsoft Azure blog on hollow-core fiber, 2025-09.
- [FBA-HCF]: Fiber Broadband Association on Microsoft's hollow-core production, 2026-04-02.
- [IEEE-HCF]: IEEE Spectrum on hollow-core fiber (date not confirmed).
- Robinhood `get_financials` quarterly rows: pulled 2026-12-17 about 23:38 ET (file in `data/raw/thesis/`).
- Robinhood `get_earnings_calendar`: pulled 2026-12-17 (next report dates).

[LITE-PR]: https://investor.lumentum.com/financial-news-releases/news-details/2026/Lumentum-Announces-First-Quarter-of-Fiscal-Year-2027-Financial-Results/default.aspx
[LITE-Q1-SUM]: https://quartr.com/events/lumentum-holdings-inc-lite-q1-2027_3PpxDQiF
[LITE-Q4-CALL]: https://www.zacks.com/stock/news/2973530/lumentum-q4-earnings-call-focuses-on-ai-optics-ocs-npo-ramps
[LITE-TOMS]: https://www.tomshardware.com/tech-industry/semiconductors/lumentum-ceo-says-the-indium-phosphide-shortage-will-become-worse-than-memory
[LITE-SN]: https://www.storagenewsletter.com/2026/12/02/lumentum-fiscal-1q27-financial-results/
[LITE-SA-TR]: https://stockanalysis.com/stocks/lite/transcripts/
[MRVL-LITE-8K]: https://www.sec.gov/Archives/edgar/data/0001633978/000119312526442758/d163169dex991.htm
[MRVL-LITE-LR]: https://lightreading.com/ai-machine-learning/marvell-strikes-115b-deal-for-lumentum
[NVDA-LITE]: https://nvidianews.nvidia.com/news/nvidia-announces-strategic-partnership-with-lumentum-to-develop-state-of-the-art-optics-technology
[COHR-PR]: https://finviz.com/news/415844/coherent-corp-reports-first-quarter-fiscal-2027-results
[COHR-CALL]: https://www.tradingkey.com/news/transcripts/262279490-
[COHR-OFC]: https://ledinside.com/node/35927
[FN-PR]: https://finviz.com/news/413587/fabrinet-announces-first-quarter-fiscal-year-2027-financial-results
[FN-CALL]: https://zacks.com/stock/news/3021838/fabrinet-q1-earnings-call-highlights-capacity-expansion-and-ai-demand
[FN-OPTICS]: https://optics.org/news/fabrinet-smashes-sales-record-as-data-center-demand-accelerates
[AAOI-PR]: https://finviz.com/news/417752/applied-optoelectronics-reports-third-quarter-2026-results
[AAOI-10Q]: https://www.sec.gov/Archives/edgar/data/1158114/000143774926035282/aaoi20260930_10q.htm
[AAOI-CALL]: https://zacks.com/stock/news/3025579/aaoi-q3-earnings-call-highlights-1-6t-shift-and-capacity-delays
[CIEN-PR]: https://finviz.com/news/432166/ciena-reports-fiscal-fourth-quarter-2026-and-year-end-financial-results
[CIEN-SDX]: https://www.sdxcentral.com/news/ai-demand-drives-ciena-revenue-growth-but-109b-backlog-sees-supply-chain-pressures-mount/
[CIEN-SA]: https://stockanalysis.com/news/ciena-q4-fy2026-earnings-raises-outlook/
[CRDO-PR]: https://finviz.com/news/428808/credo-technology-group-holding-ltd-reports-second-quarter-of-fiscal-year-2027-financial-results
[CRDO-10Q]: https://www.sec.gov/Archives/edgar/data/1807794/000162828026076748/crdo-20261031.htm
[CRDO-FOOL]: https://www.fool.com/investing/2026/12/02/why-credo-technology-group-stock-tumbled-today/
[CRDO-SUM]: https://quartr.com/events/credo-technology-group-holding-ltd-crdo-q2-2027_Fktv9rdE
[MRVL-CALL]: https://singjupost.com/marvell-technology-q3-fy2027-earnings-call-transcript/
[AVGO-PR]: https://www.sec.gov/Archives/edgar/data/0001730168/000173016826000089/avgo-11012026x8kxex99.htm
[AVGO-CALL]: https://singjupost.com/broadcom-q4-2026-earnings-call-transcript/
[AVGO-TAURUS]: https://www.broadcom.com/blog/400g-lane-optical-solutions-pave-the-path-toward-200t
[ANET-PR]: https://www.sec.gov/Archives/edgar/data/0001596532/000159653226000252/ex991q326-earningsrelease.htm
[ANET-CALL]: https://www.tradingkey.com/news/transcripts/262270390-
[ANET-SA]: https://siliconangle.com/2026/11/04/aristas-record-quarter-shows-the-network-has-become-central-to-ai/
[NVDA-PR]: https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-third-quarter-fiscal-2027
[NVDA-SDX]: https://www.sdxcentral.com/news/colette-kress-keeps-nvidia-rolling-in-the-deep-networking-waters-without-jensen/
[NVDA-TIGER]: https://www.itiger.com/news/1137495589
[NVDA-NP]: https://www.nextplatform.com/compute/2026-11-18/nvidia-breaks-revenue-and-profit-records-and-will-keep-doing-it/5310669
[NVDA-FY26Q3]: https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2026/default.aspx
[NVDA-FY27Q2]: https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-second-quarter-fiscal-2027
[NVDA-SUPPLY]: https://nvidianews.nvidia.com/news/nvidia-and-supply-chain-partners-expand-capacity-to-accelerate-ai-infrastructure-buildout
[NVDA-GTC]: https://blogs.nvidia.com/blog/gtc-2026-news/
[NVDA-HPCW]: https://www.hpcwire.com/2026/03/17/huang-shares-nvidia-roadmap-showing-more-chips-nvl1152-scale-up-cpo/
[NVDA-SR]: https://www.storagereview.com/news/nvidia-spectrum-x-ethernet-photonics-enters-full-production-with-4x-fewer-lasers-and-a-five-vendor-cpo-supply-chain
[CSCO-USFP]: https://blogs.cisco.com/news/cisco-and-nvidia-announce-usfp-expanding-the-path-to-ai-connectivity
[CLS-PR]: https://finviz.com/news/408117/celestica-announces-third-quarter-2026-financial-results-and-will-hold-2026-investor-and-analyst-day
[CLS-SN]: https://www.storagenewsletter.com/2026/10/28/celestica-fiscal-3q26-financial-results/
[CLS-SUM]: https://www.dailypolitical.com/2026/10/27/what-celestica-cls-said-on-its-q3-earnings-call.html
[GLW-PR]: https://www.sec.gov/Archives/edgar/data/0000024741/000002474126000273/glw-20261027xex99xq32026.htm
[GLW-NVDA]: https://thenextweb.com/news/nvidia-corning-500m-warrant-fiber-optics-partnership
[GLW-BB]: https://broadbandbreakfast.com/corning-to-build-three-new-manufacturing-plants-after-500-million-nvidia-investment/
[GLW-TOMS]: https://www.tomshardware.com/tech-industry/artificial-intelligence/nvidia-invests-usd300-million-in-corning-to-build-three-new-us-based-optical-fiber-plants-ai-infrastructure-deal-would-boost-fiber-production-capacity-by-over-50-percent
[APH-Q]: https://quartr.com/events/amphenol-corporation-aph-q3-2026_3gbj4Pqv
[CN-Q3]: https://www.innovestx.co.th/cafeinvest/th/articles/innolight-eoptolink-suzhou-tfc-3q26-earnings-20261030
[INNO-Q3]: https://wap.eastmoney.com/a/202610303915368433.html
[CN-SCMP]: https://scmp.com/tech/tech-trends/article/3372672/chinas-optical-suppliers-extend-sell-fears-slower-ai-growth-trump-upbeat-earnings
[CIGNAL]: https://cignal.ai/2026/06/datacom-optical-component-revenue-doubles-to-7-7-billion-in-1q26/
[LC-OCT]: https://www.lightwaveonline.com/home/news/55410716/ethernet-optical-transceiver-set-to-grow-120-in-2026
[LC-MAR]: https://lightwaveonline.com/home/article/55362899/ai-scale-up-raises-the-stakes-for-transceivers-and-cpo-adoption
[TF-XCVR]: https://www.trendforce.com/presscenter/news/20260420-13017.html
[TF-LASER]: https://www.trendforce.com/presscenter/news/20260603-13077.html
[TF-CN]: https://www.trendforce.com/presscenter/news/20260805-13169.html
[TF-INP]: https://trendforce.com/news/2026/08/06/news-inp-shortage-emerges-as-ai-optical-interconnect-bottleneck/
[TF-FIBER]: https://www.trendforce.com/presscenter/news/20261019-13275.html
[TF-COUPE]: https://www.trendforce.com/news/2026/05/18/news-tsmc-targets-2h26-coupe-on-substrate-nvidia-could-eye-long-term-substrate-deals-amid-cpo-push/
[CPO-ICON]: https://iconnect007.com/article/150934/nvidia-broadcom-ramp-cpo-switch-production/150931/aep
[SELL-16T]: https://eu.36kr.com/en/p/4001118301425796
[NADDOD]: https://www.naddod.com/ai-insights/3-2t-npo-market-trend-analysis
[EM-32T]: https://caifuhao.eastmoney.com/news/20260320190128674268420
[OPENLIGHT]: https://www.laserfocusworld.com/directory/finished-optics-coatings-components/optics/press-release/55363665/openlight-photonics-inc-openlight-introduces-32t-dr8-silicon-photonics-pics-as-well-as-16t-dr8-lro-and-lpo-variants
[TT-MAY]: https://www.techtimes.com/articles/317281/20260527/ai-data-center-optical-component-shortage-nvidias-4b-laser-lockup-pushes-rivals-past-2027.htm
[TT-OCT]: https://www.techtimes.com/articles/329352/20261022/nvidia-locks-ai-chip-testing-optics-capacity-six-partner-prepayment-push.htm
[ITIF]: https://itif.org/publications/2026/11/23/optical-transceiver-trade-restrictions-won-t-solve-america-s-china-dependency/
[DJ-FCC]: https://www.morningstar.com/news/dow-jones/202608051855/chinese-optical-module-stocks-fall-after-report-of-possible-us-import-ban
[TOMS-FCC]: https://www.tomshardware.com/tech-industry/fcc-proposes-import-ban-on-chinese-optical-transceivers-blockade-targets-key-ai-interconnects-as-china-holds-56-percent-global-market-share
[CP-FCC]: https://counterpointresearch.com/en/insights/fcc-china-ban-ai-component
[SCMP-FCC]: https://www.scmp.com/tech/big-tech/article/3367219/chinese-optical-transceiver-makers-dodge-us-ban-now-fcc-updates-rules
[KH-FCC]: https://www.khlaw.com/index%2Ephp/insights/united-states-federal-communications-commission-proposes-changes-equipment-authorization
[AZURE-HCF]: https://azure.microsoft.com/blog/how-hollow-core-fiber-is-accelerating-ai/
[FBA-HCF]: https://fiberbroadband.org/2026/04/02/microsoft-scales-up-hollow-core-fiber-production/
[IEEE-HCF]: https://spectrum.ieee.org/hollow-core-fiber
