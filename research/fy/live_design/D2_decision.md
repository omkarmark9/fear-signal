# D2: the 3:25pm decision (universe, runs, rows, reading a row, message)

This is a design for the daily leveraged-fund runs. They replace the option-based edge runs, which amendment A13
closed. It was written on 2026-12-18 (a Friday, before the open) as step D2 of the live-design workflow. Its version
is D2-v1. It is a design only: nothing here has been built or run live.

**What the owner decides.** At 3:25pm ET the owner chooses F and y, and fills at about the 3:55pm close:
- **F**: buy or not, which fund, and how much;
- **y**: a GTC take-profit at +x%, together with a stop on the close and a maximum hold.

**What this design fixes:**
- the funds each run covers (section 1);
- the two daily runs, and which one is scored (section 2);
- the files and every column (section 3);
- how a reader goes from a row to F + y, and where tested rules will plug in (section 4);
- the message sent after each run (section 5).

**Who owns the rest.** D1 owns the forecaster: the model and its parameters. D3 owns outcome resolution, scoring and
promotion. Section 7 lists what this design needs from each.

**Read with:**
- `research/fy/docs/LETF_DATA.md` (data set, costs, loaders);
- `research/fy/docs/ENGINE_LETF.md` (fund identity, fill order);
- `research/fy/results/theory_letf_s*_summary.json` (there is no THEORY_LETF.md yet);
- section 0 of `research/fy/docs/LEARNED.md`;
- `research/edge/README.md` (the old run file);
- `research/live/rh_bars.py` and `research/live/earnings_pit.py` (saving Robinhood results without retyping).

**Nothing in v1 tells the owner to trade.** Every row and every message says "no tested rule yet" until a frozen,
pre-registered rule has passed its HOLDOUT test (section 4.8). No size appears until the promotion rule is met:
the model must beat the comparator over at least 12 independent selloff episodes with |t| >= 2.

**Hygiene.** This design computed no return, growth, hit rate, drawdown or other performance number for any fund,
underlying or rule after 2018, and it fitted nothing. Its numbers come from three places:
- liquidity, assets and price levels of current funds, read through the forecast-only path and logged (section 8);
- DEV reference bands quoted from `research/fy/results/theory_letf_s9_regimes.json`;
- arithmetic on stated, illustrative inputs (section 4).

---

## 0. Decisions

| # | Question | Decision | Main reason |
|---|---|---|---|
| 1 | Universe | Point in time and built weekly (section 1.1). A fund must: <ul><li>be trading, with no liquidation announced;</li><li>be daily-reset, with a modeled underlying;</li><li>have at least 60 sessions of its own bars;</li><li>have capacity = min(1% of its median 60-session dollar volume, 0.5% of its assets) of at least $35,000;</li><li>be priced at $3 or more.</li></ul> | A $35,000 order stays at or below 1% of a normal day's trading and 0.5% of the fund. Small funds close: 14 of the data set's funds closed in 2026. |
| 1 | Count | **129 funds in 98 (underlying, L) pairs pass on data through 2026-12-17.** <ul><li>broad 12;</li><li>sector 18;</li><li>single stock 59;</li><li>inverse 34;</li><li>cross-asset 6 (context only).</li></ul> 7 funds carry the networking/optics thesis leg. | Section 1.4 lists every fund by group. |
| 2 | Scored run | **pm**: starts 14:53, uses Robinhood quotes as a provisional close, and lands by 15:15. The am run (06:40, disk only) is a logged preview and a diagnostic. If no pm file is sealed before the close, that session's am run is the record. | The pm run is what the 3:25 decision uses and the closest forecast to the fill. Fixing it in advance means one record per decision and no choice between runs after the fact. |
| 3 | Layout | Per run: <ul><li>a wide file, one row per fund, for the headline exit X1 (the owner's bracket: +20% GTC limit, -15% stop on the close, 30 sessions, cut at the close before earnings);</li><li>a long grid file, one row per fund and exit (pm only);</li><li>a manifest with the market header;</li><li>the message text.</li></ul> Each model column sits next to its comparator (C0) column. Every row carries the model version and the parameter hash. | One readable row per fund, without hiding the full exit grid that D1 and D3 need. |
| 4 | Row to F + y | Read in a fixed order: <ul><li>capacity;</li><li>events in the hold;</li><li>carry (break-even drift vs a stated view, drag, hurdle);</li><li>exit odds, model vs C0;</li><li>gap risk through the stop;</li><li>pair leader;</li><li>the rule hook (`rule_status` = "no tested rule yet").</li></ul> | The carry arithmetic answers the first question and needs no model. Exits only reshape a bet (Wald), so whatever the model adds must show as a scored model-C0 gap. |
| 5 | Message | 8 lines: <ul><li>the run;</li><li>the market;</li><li>the largest model-C0 tilts in each direction;</li><li>the networking/optics leg;</li><li>flags;</li><li>files and hash;</li><li>a fixed closing line.</li></ul> | It never contains buy, sell, sizes, performance, skill claims or options. |

---

## 1. The universe of a run

### 1.1 The rule

**When it is built.** The universe for the runs of a trading week is built on the Saturday before, from data through
Friday's close. Every input is dated before the first run that uses it.

A fund is in when all of these hold:

1. **Current.**
   - Its `status` in `research/fy/results/letf_universe.csv`, as refreshed that Saturday, is `trading`.
   - Closed funds are out. So are funds with an announced liquidation (`closing`). Today those are SDD and SKYU,
     whose trading is halted before the open on 2027-01-06.
2. **Modeled.**
   - It resets daily, and its underlying has a series (`underlying_key` is present).
   - A fund that resets monthly or quarterly, tracks an index with no series on disk, or is an actively managed
     basket has no fund identity to forecast with.
3. **Seasoned.**
   - It has at least 60 sessions of its own bars.
   - Its dollar volume is then measured on a full window, past the launch-period flows.
4. **Capacity.** `capacity_usd = min(0.01 x ADV60, 0.005 x assets)` must be at least $35,000. Equivalently, ADV60 is
   at least $3.5M and assets are at least $7M.
   - ADV60 is the median of close x volume over the fund's last 60 sessions through Friday.
   - Assets come from Robinhood's `market_cap` (shares outstanding x price), read in Friday's pm run. If that is
     missing, the issuer's figure is used.
   - The source and date are kept. `aum_stale` is set when the figure is more than 10 sessions old.
5. **Price.** Friday's close is at least $3.

**Exclusions that apply at once, in any run:**
- a liquidation announced during the week;
- in the pm run, no regular-session quote (the quote's state is not active, or it has not traded that day).

An excluded fund gets no row. It is listed in the manifest with the reason. A fund that leaves the universe changes
nothing about the rows already logged for it.

**No hysteresis.** The weekly cadence already limits churn. A band would keep funds that fail the stated floor.
- `near_floor` marks capacity under $50,000.
- Entries and exits are named in Monday's first message.

**Outputs of the weekly build** (`outputs/fy/universe/`):
- `<monday>.csv`: every current fund, pass or fail, the reason, and the inputs with their dates;
- `<monday>.json`: counts, entries and exits against the previous week, the near-miss list, and input hashes.

### 1.2 Why these floors

**Sized for the top of the range.** The floors are set for the largest position in the owner's $10,000-$35,000
range. A smaller position is then a smaller share still.

**1% of the median day's dollar volume.** At that size, a market-on-close or near-close order is too small to move the
price of a fund that trades at least $3.5M a day. The GTC limit at +20% is also a small share of what trades at
that price.

**Median, not mean.** One heavy day can lift a 60-day mean far above a normal day: a launch, an index rebalance, or
the underlying's earnings day. The median is what a typical day offers. Nine funds pass on the mean but fail on the
median at today's floor: AMZZ, AVGU, GOU, METQ, ORCZ, IBX, NVTX, STXL and VSTL.

**0.5% of fund assets.**
- Small funds close. Of the data set's 42 closed funds, 14 closed in 2026, and 13 of those were single-stock funds.
- The two funds now closing had assets of $1.4M (SDD) and $3.0M (SKYU).
- A position held for up to 30 sessions should not be a visible share of a fund's shares outstanding.

**Price of at least $3.**
- At $3, one cent is no more than 0.33% of the price.
- The five funds that fail on price alone sit between $1.80 and $2.62: ADBG, NBIG, NBIL, NOWL and OKLL. All are
  single-stock funds that have lost most of their value.
- That is the profile of funds that reverse-split, and a split can cancel open orders.

**Sensitivity.** The same data and rule, with other settings:

| Variant | ADV60 floor | Assets floor | Price floor | Funds | Pairs | Broad | Sector | Single | Inverse | Cross-asset |
|---|---|---|---|---|---|---|---|---|---|---|
| **chosen: $35k at 1% / 0.5%** | $3.5M | $7M | $3 | **129** | **98** | 12 | 18 | 59 | 34 | 6 |
| no price floor | $3.5M | $7M | none | 134 | 101 | 12 | 18 | 64 | 34 | 6 |
| price floor $5 | $3.5M | $7M | $5 | 119 | 94 | 12 | 18 | 51 | 33 | 5 |
| looser fractions (2% / 1%) | $1.75M | $3.5M | $3 | 153 | 117 | 12 | 24 | 70 | 41 | 6 |
| tighter fractions (0.5% / 0.25%) | $7M | $14M | $3 | 109 | 87 | 10 | 17 | 47 | 29 | 6 |
| $10k position (1% / 0.5%) | $1M | $2M | $3 | 170 | 126 | 14 | 25 | 80 | 43 | 8 |
| $50k position (1% / 0.5%) | $5M | $10M | $3 | 115 | 90 | 10 | 18 | 50 | 31 | 6 |

The broad and sector groups barely move. The floors mostly decide how many single-stock and inverse single-stock
funds are in.

### 1.3 Groups and tags

**`group`**, from the data set's group and the sign of L:

| group | Data set group, sign | Content today |
|---|---|---|
| `broad` | a_broad, a_broad_other; L > 0 | S&P 500, Nasdaq-100, Dow, Russell 2000, S&P 500 high beta |
| `sector` | b_sector; L > 0 | sector and theme indices, gold miners included (equity funds) |
| `single` | c_single; L > 0 | single-stock funds. The data set holds them only on AI-universe names (LETF_DATA.md scope (c)), so every one carries an AI segment |
| `inverse` | any equity group; L < 0 | `subgroup` is inverse_broad, inverse_sector or inverse_single |
| `cross_asset` | d_gold, d_treasury; either sign | `subgroup` is gold or rates. Outside the owner's four groups: kept in the file as context, never in the message's leads, never in the promotion pool |

**AI and thesis tags:**
- **`ai_tag`**:
  - For `single` and `inverse_single`, the underlying's segment in `src/fearsignal/universe.py`. There are 11
    segments: compute, foundry_memory, semicap, eda_ip, networking_optics, systems, power_cooling, datacenter_cloud,
    platforms, software, applications.
  - For index underlyings: `idx_semis` for SOX and DJSEMI (SMH if a fund on it ever passes). `idx_ai_heavy` for
    NDX, FANG and TECH (also NDXMEGA, MAG7, COMM, INTERNET, CLOUD and ROBO when they pass).
  - Blank otherwise.
- **`ai_leg`**: the thesis leg from `research/fy/results/thesis_flows_members.csv`. The legs are accelerators, memory,
  networking_switch, networking_silicon, optics, optics_coherent_dci, fiber_connectivity, servers_odm,
  power_cooling, neocloud_dc, foundry_semicap, hyperscalers and software. Blank when the name is not mapped.
- **`netoptics`**: 1 when `ai_tag` is networking_optics, or when `ai_leg` is one of networking_switch,
  networking_silicon, optics, optics_coherent_dci or fiber_connectivity.
  - MRVL, CRDO and ALAB are `compute` in universe.py but `networking_silicon` in the thesis. Both tags are kept.

**Pairs and other tags:**
- **`pair_id`**: `<underlying_key>_L<signed L>`, for example `SOX_L+3` or `NVDA_L-2`. Funds in one pair carry nearly
  the same forecast and the same outcome.
- **`pair_rank`**: 1 for the pair's fund with the largest capacity. Ties go to the lower expense ratio. The message's
  leads and the promotion pool read pair leaders only, so a pair counts once.
- **`etn`**: 1 for exchange-traded notes. They carry issuer credit risk and can be accelerated. Today: FNGU, FNGD,
  GDXU, GDXD and GLLD.

### 1.4 Today's count

**What this is.** A preview of the first weekly build. It uses the rule above on the research data set:
- `letf_universe.csv` as read 2026-12-17/18 (status and assets);
- the bars manifest;
- the last 60 rows of each fund's bar file. The last bar is 2026-12-16 for 88 of the passing funds and 2026-12-17
  for 41.

The reads are logged (section 8). Only liquidity and price levels were computed.

| Step | Removed | Left |
|---|---|---|
| all funds in letf_universe.csv | | 324 |
| closed | 42 | 282 |
| liquidation announced (SDD, SKYU) | 2 | 280 |
| no daily-reset model: <ul><li>3 reset monthly or quarterly (SPYQ, QQQP, MQQQ);</li><li>14 track indices with no series (SMHB, HDLB, AIBU, AIBD, TSXU, TSXD, TTXU, TTXD, TBXU, TEXU, BULZ, BERZ, AIQU, AIQD);</li><li>5 are actively managed baskets (QUAT, MEMT, SPAT, QPUX, SPCL).</li></ul> | 22 | 258 |
| fewer than 60 sessions of own bars (XLCD, XLPD, MRVQ) | 3 | 255 |
| capacity below $35,000 (41 between $10k and $35k; 80 lower, or low-priced) | 121 | 134 |
| price below $3 (ADBG, NBIG, NBIL, NOWL, OKLL) | 5 | **129** |

**How to read the lists.**
- Each entry is ticker, L, then capacity in $ thousands.
- `*` marks the pair leader (`pair_rank` 1).
- Brackets give `ai_tag`, then `ai_leg`.

**broad: 12 funds, 9 pairs**
- SPX: SSO* 2x 2,679; SPUU 2x 47; SPXL* 3x 5,056; UPRO 3x 3,172
- NDX [idx_ai_heavy]: QLD* 2x 4,456; TQQQ* 3x 45,311
- DJI: DDM* 2x 102; UDOW* 3x 1,342
- RUT: UWM* 2x 166; TNA* 3x 2,742; URTY 3x 310
- SPXHB (S&P 500 high beta): HIBL* 3x 50

**sector: 18 funds, 18 pairs**
- SOX [idx_semis]: SOXL* 3x 60,800
- DJSEMI [idx_semis]: USD* 2x 587
- TECH [idx_ai_heavy]: ROM* 2x 73; TECL* 3x 1,299
- FANG [idx_ai_heavy]: FNGU* 3x 649 (ETN)
- Financials and real estate:
  - FIN: FAS* 3x 610
  - REGBANK: DPST* 3x 252
  - REIT: DRN* 3x 143
  - HOME: NAIL* 3x 423
- Health:
  - HEALTH: CURE* 3x 85
  - XBI: LABU* 3x 749
- Utilities and defense:
  - UTIL: UTSL* 3x 61
  - AERO: DFEN* 3x 120
- Energy:
  - ENERGY: ERX* 2x 272
  - OGEP: GUSH* 2x 186
- Gold miners:
  - GDM: NUGT* 2x 903; GDXU* 3x 1,624 (ETN)
  - GDXJ: JNUG* 2x 331

**single: 59 funds, 37 pairs**, by AI segment. All are 2x.

compute (18 funds):
- NVDA [accelerators]: NVDL* 4,471; NVDX 927; NVDU 416; NVDG 53
- AMD [accelerators]: AMDL* 1,401; AMUU 131; AMDG 35
- AVGO [accelerators]: AVL* 302; AVGX 144; AVGG 43
- ARM [accelerators]: ARMG* 85
- MRVL [networking_silicon]: MVLL* 542; MRVU 119
- CRDO [networking_silicon]: CRDU* 128
- ALAB [networking_silicon]: LABX* 101
- INTC: INTW* 821; LINT 64
- QCOM: QCML* 42

platforms (15 funds):
- TSLA: TSLL* 4,771; TSLT 205; TSLG 158; TSLR 140
- GOOGL [hyperscalers]: GGLL* 1,125; GOOX 52
- META [hyperscalers]: METU* 783; FBL 117
- MSFT [hyperscalers]: MSFU* 775; MSFL 37
- AMZN [hyperscalers]: AMZU* 512
- ORCL [neocloud_dc]: ORCX* 263; ORCU 243
- AAPL: AAPU* 215
- BABA: BABX* 87

foundry_memory (6 funds):
- MU [memory]: MUU* 6,281; MULL 966
- SNDK [memory]: SNXX* 2,226; SNDU 333
- TSM [foundry_semicap]: TSMX* 338
- WDC [memory]: WDCX* 216

datacenter_cloud (5 funds):
- CRWV [neocloud_dc]: CRWG* 286; CWVX 131; CRWU 48
- NBIS [neocloud_dc]: NEBX* 170
- APLD [neocloud_dc]: APLX* 70

software (6 funds):
- PLTR [software]: PTIR* 370; PLTU 205
- APP: APPX* 102
- CRWD [software]: CRWL* 92
- CRM [software]: CRMG* 49
- PANW: PALU* 48

The remaining segments (6 funds):
- networking_optics (3 funds):
  - LITE [optics]: LITX* 363
  - COHR [optics]: COHX* 259
  - AAOI [optics]: AAOX* 170
- systems (3 funds):
  - SMCI [servers_odm]: SMCX* 313; SMCL 73
  - DELL [servers_odm]: DLLL* 310
- power_cooling (2 funds):
  - BE [power_cooling]: BEX* 500
  - VRT [power_cooling]: VRTL* 36
- applications (1 fund):
  - TEM: TEMT* 39

**inverse: 34 funds, 28 pairs**

inverse_broad (11 funds, 9 pairs):
- SPX: SPXU* -3x 2,018; SPXS -3x 1,646; SDS* -2x 2,264
- NDX [idx_ai_heavy]: SQQQ* -3x 8,250; QID* -2x 1,381
- DJI: SDOW* -3x 775; DXD* -2x 220
- RUT: TZA* -3x 980; SRTY -3x 302; TWM* -2x 195
- SPXHB: HIBS* -3x 39

inverse_sector (12 funds, 11 pairs):
- Semis and tech:
  - SOX [idx_semis]: SOXS* -3x 6,300
  - DJSEMI [idx_semis]: SSG* -2x 124
  - TECH [idx_ai_heavy]: TECS* -3x 308
  - FANG [idx_ai_heavy]: FNGD* -3x 106 (ETN)
- Financials and biotech:
  - FIN: FAZ* -3x 446
  - XBI: LABD* -3x 285
- Energy:
  - ENERGY: ERY* -2x 252; DUG -2x 42
  - OGEP: DRIP* -2x 292
- Gold miners:
  - GDM: GDXD* -3x 351 (ETN); DUST* -2x 369
  - GDXJ: JDST* -2x 158

inverse_single (11 funds, 8 pairs; all -2x):
- NVDA [compute; accelerators]: NVD* 367; NVDQ 141
- AMD [compute; accelerators]: DAMD* 68
- MU [foundry_memory; memory]: MUZ* 55
- SNDK [foundry_memory; memory]: SNDQ* 979
- CRWV [datacenter_cloud; neocloud_dc]: CORD* 214
- NBIS [datacenter_cloud; neocloud_dc]: NBIZ* 147
- SMCI [systems; servers_odm]: SMCZ* 39
- TSLA [platforms]: TSLQ* 397; TSDD 118; TSLZ 105

**cross_asset: 6 funds, 6 pairs (context only)**
- GOLD: UGL* 2x 1,124; GLL* -2x 350; GLLD* 3x 72 (ETN)
- TSY20: TMF* 3x 1,521; TMV* -3x 532; TBT* -2x 93

**Flags among the 129:**
- `low_price` (under $5): GLLD, CRMG, CRWG, CORD, INTW, ORCU, SMCL, SMCX, SNDU, TSLG.
- `near_floor` (capacity under $50k): SPUU, HIBL, HIBS, DUG, AMDG, AVGG, CRMG, CRWU, MSFL, SMCZ, VRTL, PALU, QCML,
  TEMT.
- No passing fund had a zero-volume session in its 60-session window.

**Near misses: 41 funds with capacity between $10k and $35k** (ticker, underlying, L, capacity in $k):
- broad: MIDU (MID 3x, 16); URSP (SPXEW 2x, 15).
- sector: RETL (RETAIL 3x, 29); DIG (ENERGY 2x, 24); MAGX (MAG7 2x, 22); WEBL (INTERNET 3x, 22); NRGU (BIGOIL 3x,
  21); OILU (OGEP 3x, 19); QQQU (MAG7 2x, 15).
- single (all 2x):
  - AVGU (AVGO, 35, just under); STXL (STX, 33); TSMU (TSM, 29); AMZZ (AMZN, 28); IBX (IBM, 27); GOU (GOOGL, 25);
    LRCU (LRCX, 24); NVTX (NVTS, 23);
  - VSTL (VST, 20); GEVX (GEV, 19); AMA (AMAT, 18); GOOL (GOOGL, 16); CSEX (CLS, 15); QCMU (QCOM, 15); TSMG (TSM,
    15); SNOU (SNOW, 14); STXX (STX, 14);
  - SMU (SMR, 13); ASMG (ASML, 11); AAPX (AAPL, 10); LITU (LITE, 10).
- inverse: BEZ (BE -2x, 33); ORCZ (ORCL -2x, 29); DRV (REIT -3x, 24); AAOZ (AAOI -2x, 22); OILD (OGEP -3x, 22);
  COHQ (COHR -2x, 20); APLZ (APLD -2x, 18); PLTZ (PLTR -2x, 15); METQ (META -2x, 10).
- cross-asset: UGLD (GOLD 2x, 14); UBT (TSY20 2x, 12).

No semicap fund passes. AMAT, LRCX and ASML funds are near misses.

**The networking/optics leg today.** 7 funds in 6 pairs pass, all long:

| Thesis leg | Passing | Near miss ($10k-$35k) | Below $10k or unseasoned |
|---|---|---|---|
| optics | LITX (LITE 2x, 363), COHX (COHR 2x, 259), AAOX (AAOI 2x, 170) | LITU (LITE 2x, 10), COHQ (COHR -2x, 20), AAOZ (AAOI -2x, 22) | LITZ (LITE -2x, 7) |
| networking_silicon | MVLL (MRVL 2x, 542), MRVU (MRVL 2x, 119), CRDU (CRDO 2x, 128), LABX (ALAB 2x, 101) | | MRVQ (MRVL -2x, launched 2026-12-01: unseasoned) |
| networking_switch | none | CSEX (CLS 2x, 15) | ANEL (ANET 2x, 8), CSCL (CSCO 2x, 6) |
| optics_coherent_dci | none | | CIEX (CIEN 2x, 2) |
| fiber_connectivity | none | | APHU (APH 2x, 1) |

So through funds that pass, the leg is carried by optics and networking silicon only. The switch, coherent/DCI and
fiber names have no fund that passes. Funds on SOX and DJSEMI carry the leg only as index weight.

---

## 2. Two runs a day

### 2.1 Timeline (New York time)

**Rules for every step:**
- Every step checks `livecal.is_session`, and no run happens on a non-session.
- Half days take their times from the close that livecal gives (13:00 on 2026-12-24 and 2027-11-26).
- Yahoo is never called inside model 1's windows: 06:12-07:20 and 16:40-17:50.

| Step | Regular day | Half day | Network |
|---|---|---|---|
| State refresh for the next am run | 18:10 the evening before; a 05:35 catch-up; hard stop 06:05 | same | Yahoo: fund and underlying bars, ^VIX, ^VIX3M, ^VXN, ^IRX |
| am run starts | 06:40 | 06:40 | none: disk only |
| am: no start after, nothing written after | 09:25 | 09:25 | |
| pm run starts | 14:53 (close - 67 min) | 11:53 | Robinhood: equity quotes, index quotes, fundamentals, earnings calendar. Yahoo: intraday VIX3M and VXN |
| pm lands (target) | 15:15 (close - 45 min) | 12:15 | |
| owner's decision | 15:25 (close - 35 min) | 12:25 | |
| owner's fill | about 15:55 | about 12:55 | |
| pm: no start after | 15:35 | 12:35 | |
| pm: nothing written at or after | 15:50 | 12:50 | |
| weekly universe build | Saturday 10:00 | | Yahoo, issuer pages |

**What each run does:**
- **The am run** reads only disk, so it cannot collide with model 1's 06:12-07:20 window. It prepares everything that
  does not depend on today's prices:
  - the parameters;
  - the earnings dates, from the previous pm snapshot;
  - the trailing volatilities through t-1;
  - the base state.
- **The pm run** starts from that base. It adds today's provisional move and runs the forecasts again.
  - If the am run failed, the pm run builds the base itself from disk.
  - It needs about 20 Robinhood calls:
    - fund and proxy quotes in batches of at most 20 (Robinhood leaves out its close block above 20 symbols);
    - one index-quote call;
    - two fundamentals calls of at most 100 symbols;
    - three earnings-calendar calls (section 4.6).
  - It leaves about 10 minutes for compute and writing before 15:15. D1's budget is 8 minutes for about 130 funds.

### 2.2 Both runs forecast the same event

**The event.** A row is a forecast about a position bought at the official close of the entry session t:
- its take-profit and stop are set from that close;
- it is held for at most the exit's hold, counted in sessions after t.

**Run names.** Both of a day's runs carry the entry session: `<t>_am` and `<t>_pm`.
- This differs from the edge runs, which were named by origin: their morning file was `<last session>_am`.
- The change has a reason. The morning run on day t forecasts the trade entered at t's close, not a trade entered
  at t-1's close, which was decided the day before.

**What each run knows.**
- The am run knows the state through t-1. The barriers are relative to the entry price, so the only gap to the
  entry is one session of state update. D1 rolls the state forward one session (section 7).
- The pm run knows most of day t.
- Because the event is the same, the difference between the am and pm scores measures what the day adds (section
  2.4).

### 2.3 The pm provisional close

Fund and proxy prices come from Robinhood `get_equity_quotes`, read at about 14:53-14:58. VIX comes from
`get_index_quotes`, and VIX3M and VXN from Yahoo (below).

**The fund's reference price `px_ref`** is the first of these that applies:
1. the last regular-session trade, if its venue time is within 5 minutes of the read;
2. else the bid/ask midpoint, if the spread is at most 2% of the mid (flag `stale_quote`);
3. else the previous official close (flag `no_live_quote`).

**The underlying's provisional move `u_ret_today`.**
- It is the proxy's price from the same rule, divided by its `adjusted_previous_close`, minus 1. The adjusted close
  absorbs a dividend that goes ex that day.
- The proxy is the stock for single-stock funds. For indices it is the total-return proxy named in
  `letf_universe.csv`:

| Index | Proxy |
|---|---|
| SPX | SPY |
| NDX | QQQ |
| DJI | DIA |
| RUT | IWM |
| SPXHB | SPHB |
| SOX, DJSEMI | SOXX |
| TECH | XLK |
| FANG | FNGS |
| ENERGY | XLE |
| FIN | XLF |
| HEALTH | XLV |
| REIT | IYR |
| UTIL | XLU |
| XBI | XBI |
| HOME | ITB |
| REGBANK | KRE |
| AERO | ITA |
| OGEP | XOP |
| GDM | GDX |
| GDXJ | GDXJ |
| GOLD | GLD |
| TSY20 | TLT |

- `get_index_quotes` gives SPX and NDX as a cross-check, and gives VIX.

**Consistency check.** The run flags `quote_mismatch` when the fund's quote disagrees with its identity:
`|px_ref / prev_close - 1 - L x u_ret_today|` is above `max(0.01, 3 x quoted spread)`. This is a data check on the
current quote, not a return statistic.

**VIX3M and VXN.**
- Robinhood does not serve them: `get_indexes` lists VIX but not VIX3M or VXN.
- They come from a Yahoo intraday quote, which is allowed at 14:53, with its time.
- If that fails, the previous close is used, with flag `vix3m_prev_close` or `vxn_prev_close`.

**If Robinhood is down.**
- Yahoo intraday quotes stand in, with `px_ref_src = yahoo_quote`.
- If those fail too, previous closes are used. The message then says "no live quotes".

**Saving and logging.**
- Every Robinhood result is saved verbatim from the session transcript. This follows the `rh_bars.py` pattern: no
  retyping, never overwritten, each saved with `fetched_utc` and `tool_use_id`.
- The files go to `data/raw/robinhood/fy/<run>/`, which is git-ignored like `data/raw/`. Their sha256 goes in the
  manifest.
- Each read is logged to `research/fy/results/live_state_reads.jsonl`.

### 2.4 The scored decision run is the pm run

**Why the pm run:**
1. **It is what the decision uses.** The 3:25 decision reads the pm file. Scoring it measures the tool as used.
2. **It is the most informed forecast before the fill.** About five and a half of the session's six and a half
   hours are in its state. The last hour adds little variance, and the barriers are relative to the entry, so a
   level change after 14:55 hardly moves the forecast.
3. **One record per decision.** The am and pm forecasts share one outcome per fund.
   - Scoring both would count the same outcome twice.
   - Choosing between them after the fact would be a forking path.
   - Fixing pm now removes both problems.
4. **Continuity.** The edge program also scored the afternoon run of each episode's first day (PREREG_P section 10).

**Precedence:**
- **Record.** The record for entry session t is the pm file, if it was sealed before t's close (at most 15:50, or
  12:50 on a half day).
  - Flag `late` if it landed after 15:15. Flag `after_decision` if it landed after 15:25. It is still the record: it
    was logged before the outcome.
- **Fallback.** With no sealed pm file, the record is the same session's am file, with flag `fallback_am`. It
  forecasts the same event and was logged before it.
  - The edge fallback, the next morning's run, does not carry over. Here that run forecasts entry at the next close,
    which is a different trade.
- **Diagnostic.** The am run is logged and scored as a diagnostic only. The am-minus-pm score difference measures the
  value of the intraday update and checks the pm pipeline: if the am run beat the pm run steadily, the provisional
  close handling would be broken. The am run is never pooled with pm and never used for promotion.

**Which rows feed promotion** (D3 owns the test):
- the record run of the first day of each selloff episode;
- pair leaders only (`pair_rank` 1);
- the owner's four groups only (`cross_asset` excluded);
- the headline exit X1 only.

**Selloff days.**
- A selloff day is set by the official VIX close: at least 1.25 x the mean of the prior 50 session closes. Episodes
  are more than 5 sessions apart.
- The pm header shows a provisional state from the intraday VIX, but the record is chosen by the official close.
  Every pm run is logged whatever its VIX, so this choice cannot bias the record.
- At the edge program's pace of about 4-5 episodes a year (PREREG_P section 10), 12 episodes take about two and a
  half to three years. The am diagnostic does not shorten that.

### 2.5 Failures and reruns

- A logged file is replaced only by an explicit rerun before the run's deadline, after a transient failure (network,
  throttling). The rerun is written as `<run>_r<n>` with the reason in its manifest, and the message says so. This is
  the edge rule.
- A file sealed after its deadline is listed, never scored.
- If the pm run has sealed no file by 15:50, the message says so in line 1, and the am file is the record.
- On a half day, every pm time moves with the close (section 2.1).

---

## 3. Files and rows

### 3.1 Files

Each run writes to `outputs/fy/runs/`, where `<run>` is `<entry_session>_<am|pm>`.

| File | Content |
|---|---|
| `<run>.csv` | the wide file. One row per fund in the run's universe, for the headline exit X1. The core columns come first (section 3.4), then the detail block (section 3.5) |
| `<run>.grid.csv.gz` | pm runs only: the long grid, one row per fund and exit spec (section 3.6) |
| `<run>.run.json` | the manifest. It holds: <ul><li>timings and deadline status;</li><li>every input with its first and last date, and its sha256;</li><li>Robinhood saves with their tool_use_id;</li><li>counts by group and exclusions with reasons;</li><li>model, comparator, parameter, cost, view and universe file hashes;</li><li>the code commit;</li><li>the rule-hook state;</li><li>the market header (section 3.7);</li><li>warnings;</li><li>the sha256 of each written file;</li><li>the line range this run appended to `live_state_reads.jsonl`.</li></ul> |
| `<run>.msg.txt` | the message as sent (section 5) |
| `ledger.jsonl` | one line per sealed file (run_id, file, sha256, sealed_utc), appended before the message is sent |
| `market_log.csv` | the market header, one row per run, for time series |

Scores go to `outputs/fy/scores/` (D3). These locations are proposals. The orchestrator reconciles them with D1 and
D3.

### 3.2 Units and conventions

| Item | Convention |
|---|---|
| probabilities | decimals in [0, 1], 4 decimal places |
| moves and returns | decimals: 0.20 is +20% |
| move | a simple return |
| `lr` | a natural-log return |
| `xlr` | a log return in excess of cash over the same days. Cash earns `rf` on ACT/360 |
| drift and volatility | decimals per year. Volatility = sd of daily log returns x sqrt(252). Drift = arithmetic, in excess of cash |
| money | USD, whole dollars |
| spreads and costs | basis points |
| time | NYSE sessions. Dates are YYYY-MM-DD (New York trading date). Timestamps are UTC ISO-8601 ending in Z |
| fund identity | r_fund = L r_u - ((L - 1) rf + c) d, as in ENGINE_LETF: <ul><li>d = ACT/360 days to the next session (a Friday carries 3);</li><li>c = the pair's cost from `letf_costs.csv`;</li><li>zero floor;</li><li>an inverse fund earns (1 + abs(L)) rf on its cash.</li></ul> |
| fill order | as in ENGINE_LETF section 4.3: take-profit gap at the open; ruin; stop on the close; take-profit touch at the limit; time. A session where the high reached the take-profit and the close breached the stop takes the stop and is flagged `ambiguous` at resolution |
| barrier prices | raw prices, split-adjusted but not distribution-adjusted, because that is what the orders and the owner's screen see. A known distribution lowers the raw price on its ex-date. The trade's return includes the cash. The engine's actual-bar mode uses total-return-adjusted prices instead; section 7 lists this as an alignment point |
| hold | session 1 is the first session after t. A 30-session hold exits at the close of session 30 |

### 3.3 The comparator C0

This is a proposal. If D1 names a different comparator, the `_c` columns follow D1 and C0 is the fallback.

**Definition.**
- The underlying follows a continuous lognormal path with zero excess drift.
- Its volatility is constant over the hold and equals the underlying's trailing 63-session realized volatility,
  computed on total return:
  - the am run uses data through t-1;
  - the pm run adds today's provisional move.
- The fund follows the same identity, costs, distributions, fill order and earnings cut as the model.
- On a continuous path the take-profit fills at the limit when touched, and the stop sells at the first close at or
  below it.

**Labels.**
- `cmp_version` is `C0-1`.
- `cmp_param_hash` hashes the settings: window 63, annualization 252, the cost file's sha256 and the path
  convention.

**Why C0:**
- **No fitted parameter.**
- **The owner's own yardstick.** It is the owner's old B0 convention (a driftless lognormal at the ATM implied
  volatility), with realized volatility in place of implied, since options are out.
- **Exits are neutral under it** (Wald, section 4.7): every exit spec has the same expected log growth per session
  held. A model that beats C0 therefore knows something about drift, the path of volatility or the tails over the
  hold.

**Its known bias, and C1.**
- Driftless yardsticks over-forecast -15% stops when markets rise (LEARNED 0.5). On 7 large underlyings in
  2023-26, a driftless lognormal at a 30-day implied-volatility index forecast stops at 2.36x the realized rate. B1
  (trailing volatility with a CAPM drift) did so at 1.46x on the same rows. In 2026 the sign reversed.
- A model can therefore beat C0 partly by carrying a positive drift.
- The detail block adds **C1**: C0 plus the stated view's drift (`view_mu`, section 4.2). A reader can then see how
  much of a model-C0 gap is just the assumed premium.
- C1 is logged and scored beside the model as context. It sizes nothing and is not the promotion comparator unless
  D3 decides otherwise.

### 3.4 The wide file: core columns, in order

`_m` is the model (D1) and `_c` is the comparator (C0). Each pair sits side by side.

| Column | Unit | Definition |
|---|---|---|
| `run_id` | text | `<entry_session>_<am\|pm>` |
| `entry_session` | date | the session whose official close is the hypothetical entry |
| `ticker` | text | the fund |
| `group` | text | broad, sector, single, inverse, cross_asset (section 1.3) |
| `subgroup` | text | inverse_broad, inverse_sector, inverse_single, gold, rates. Blank otherwise |
| `pair_id` | text | `<underlying_key>_L<signed L>` |
| `leverage` | number | L, signed (3, 2, -2, -3) |
| `pair_rank` | integer | 1 = the pair's leader by capacity |
| `ai_tag` | text | the universe.py segment, `idx_semis`, `idx_ai_heavy`, or blank |
| `netoptics` | 0/1 | the networking/optics thesis leg (section 1.3) |
| `px_ref` | USD | the fund's reference price. pm: the provisional close (section 2.3). am: the last official close |
| `u_ret_today` | decimal | pm: the underlying's move from its previous close to its provisional close. am: blank |
| `u_trend200` | decimal | the underlying's price / its 200-session simple average - 1, on the state |
| `u_dd252` | decimal, at most 0 | the underlying's price / its highest close of the last 252 sessions - 1 |
| `sigma_m` | decimal per year | model: the forecast volatility of the underlying's daily log returns over the headline hold (square root of the mean forecast variance over `hold_eff` sessions), annualized |
| `sigma_c` | decimal per year | C0: the trailing 63-session realized volatility of the underlying |
| `exit_id` | text | `X1`: the owner's bracket. <ul><li>A GTC limit at +0.20, filled in the regular session only.</li><li>A stop at -0.15 on the close, sold at that close.</li><li>A maximum of 30 sessions.</li><li>For single-stock and inverse single-stock funds, a cut at the close before the next earnings reaction.</li></ul> Source: `research/levered/docs/PREREG.md` section 7.2, X1 `fixed` |
| `hold_eff` | sessions | the headline's effective maximum hold: min(30, sessions to the earnings cut). 0 means blocked: forecasts are blank and the flag is `earn_block` |
| `tp_u_move` | decimal | the underlying's move from entry at which the fund reaches +20%: `exp((ln 1.20 + drag(tau_tp)) / L) - 1`, at the model's median time to the take-profit given a hit |
| `stop_u_move` | decimal | the same for the -15% close (`ln 0.85`), at the model's median time to the stop given a stop |
| `p_tp_m`, `p_tp_c` | probability | the take-profit fills first: at the open on a gap, or at the limit |
| `p_stop_m`, `p_stop_c` | probability | a close at or below -15% comes first and is sold at that close. Ruin is included |
| `p_time_m`, `p_time_c` | probability | neither happens within `hold_eff`: sold at the last close, the earnings cut included. The three probabilities sum to 1 |
| `e_hold_m`, `e_hold_c` | sessions | expected sessions held |
| `e_xlr_m`, `e_xlr_c` | decimal (log) | expected log return of the trade in excess of cash over the days held. It is net of `cost_side_bps` on both sides and includes distributions: E[ln(exit proceeds / entry cost) - rf x days held / 360] |
| `e_xlr_gap` | decimal (log) | `e_xlr_m - e_xlr_c` |
| `p_slip10_m`, `p_slip10_c` | probability | the trade ends by the stop or by ruin at a fund return of -0.25 or worse, 10 points through the stop. This is the gap risk |
| `be_mu_m`, `be_mu_c` | decimal per year | the break-even excess drift of the underlying, `(c + L^2 sigma^2 / 2) / L`, at `sigma_m` and at `sigma_c`. It is negative when L < 0: the underlying must then fall at least that fast |
| `view_mu` | decimal per year | the stated view of the underlying's excess drift (section 4.2). Default: beta_DEV x 0.05 |
| `view_margin` | decimal per year | `sign(L) x (view_mu - be_mu_m)`. Above 0 means that under the view, holding the fund beats cash in log terms. The fund's expected excess log growth is `abs(L) x view_margin` per year |
| `drag_hold` | decimal (log) | the fund's shortfall against L x the underlying's log return over `hold_eff`: `(L^2 - L) sigma_m^2 / 2 x S / 252 + ((L - 1) rf + c) x D / 360`, where S = `hold_eff` and D = its calendar days |
| `hurdle_u_hold` | decimal (log) | the underlying's log return over the hold at which the fund just matches cash: `(drag_hold + rf D / 360) / L`. When L < 0 it is a fall of at least that size |
| `capacity_usd` | USD | `min(0.01 x ADV60, 0.005 x assets)`, from the weekly build |
| `spread_bps` | bps | pm: `(ask - bid) / mid` at the quote. am: blank |
| `cost_side_bps` | bps | the cost per side the forecasts assume: the engine default of 10, unless the cost file says otherwise |
| `earn_next` | date | the underlying's next earnings report date. Single-stock and inverse single-stock funds only |
| `earn_in_hold` | 0/1 | the report's reaction session falls within 30 sessions of entry, so the cut binds |
| `exdiv_next` | date | the fund's next ex-distribution date inside the hold, if known |
| `exdiv_pct` | decimal | that distribution / `px_ref`. Estimated when not declared; `exdiv_src` says which |
| `rule_status` | text | `no tested rule yet` in v1 (section 4.8) |
| `rule_F` | text | blank in v1. Later: `buy` or `no` from a frozen rule |
| `rule_tp`, `rule_stop` | decimal | blank in v1 |
| `rule_hold` | sessions | blank in v1 |
| `rule_size` | decimal of capital | blank in v1. It also stays blank until the promotion gate (section 4.8) |
| `model_version` | text | D1's forecaster version, for example `fyfc-1.0.0` |
| `param_hash` | 16 hex | the first 16 hex of the sha256 of the canonical JSON of every parameter that produced the row: the pair's parameters, the global parameters and the parameter-file version |
| `cmp_version` | text | `C0-1` |
| `flags` | text | semicolon-separated, in a fixed order (section 3.8). Blank when there are none |

In a spreadsheet, freeze `run_id` through `pair_rank` and hide the detail block. The core then reads from left to right
in the order of section 4.1.

### 3.5 The wide file: the detail block, after `flags`

| Column | Unit | Definition |
|---|---|---|
| `run_kind` | text | am or pm |
| `written_utc` | timestamp | when the row was written |
| `state_asof` | date | the last official close in the state (t-1) |
| `issuer`, `underlying_key`, `ai_leg`, `etn` | text, 0/1 | as in section 1.3 |
| `px_ref_src` | text | `rh_last`, `rh_mid`, `yahoo_quote`, `prev_close` (pm), or `close` (am) |
| `px_ref_time` | timestamp | the quote time |
| `u_proxy`, `u_px_ref` | text, USD | the symbol used for the underlying's state, and its price |
| `u_rv21` | decimal per year | the underlying's 21-session realized volatility |
| `mu_m` | decimal per year | the model's excess drift of the underlying over the hold. 0 if the model has none |
| `rf` | decimal per year | the latest T-bill rate (`rates.parquet` convention) |
| `cost_c` | decimal per year | the pair's c from `letf_costs.csv` |
| `params_src` | text | `dev_own`, or `dev_peers+trailing_vol`. The second is the declared exception: an underlying without enough DEV history takes its volatility level from a trailing window and its other parameters from a pooled DEV fit of peers |
| `beta_dev` | number | the beta behind the default view (section 4.2) |
| `view_src` | text | `default_beta`, or `owner:<asof>` |
| `tp`, `stop`, `max_hold`, `earn_cut` | decimal, sessions, text | the headline settings. `earn_cut` is `pre` or `none` |
| `tp_px_ind`, `stop_px_ind` | USD | `px_ref x 1.20` and `px_ref x 0.85`. Indicative only: the real levels come from the fill |
| `tau_tp`, `tau_stop` | sessions | the times used for `tp_u_move` and `stop_u_move` |
| `r_q05_m`, `r_q50_m`, `r_q95_m`, `r_q05_c`, `r_q95_c` | decimal | quantiles of the trade's net simple return |
| `p_ruin_m`, `p_ruin_c` | probability | the fund reaches zero within the hold. This is part of `p_stop` |
| `p_tp_gap_m` | probability | the take-profit fills at the open, above the limit |
| `stop_q05_m` | decimal | the 5% quantile of the return given a stop exit |
| `drag_vol_hold`, `drag_carry_hold` | decimal (log) | the two parts of `drag_hold` |
| `g_view_hold` | decimal (log) | `abs(L) x view_margin x hold_eff / 252`: the expected excess log return from holding the fund to `hold_eff` under the view, with no exits |
| `p_tp_c1`, `p_stop_c1`, `e_xlr_c1` | probability, log | C1: C0 with the view's drift (section 3.3) |
| `adv60_usd`, `aum_usd`, `aum_src`, `aum_asof` | USD, text, date | the capacity inputs |
| `pos35_adv`, `pos35_aum` | decimal | 35,000 / ADV60 and 35,000 / assets |
| `tick_bps` | bps | 0.01 / `px_ref` x 10^4 |
| `ruin_u_day` | decimal | -1/L: the one-session move of the underlying that zeroes the fund |
| `u_worst_day_dev` | decimal | the underlying's worst DEV session. For underlyings without DEV history, the peers' median, flagged `params_peers` |
| `earn_status` | text | `confirmed`, `unverified` (the calendar's estimate), `estimated` (last report + 91 days), `none_in_window`, or `unknown` |
| `earn_src` | text | the calendar snapshot file and its fetch time |
| `exdiv_src` | text | `declared`, `rh_fundamentals`, `estimated`, or `stale` |
| `events_hold` | text | a semicolon list of what falls in the hold: <ul><li>for index funds, reports of the top constituents, from a dated, declared constituents file;</li><li>declared macro dates;</li><li>half days;</li><li>index rebalance days.</li></ul> |
| `rule_id`, `rule_hash`, `rule_fund` | text | blank in v1 (section 4.8) |
| `cmp_param_hash` | 16 hex | the comparator's settings hash |
| `note` | text | free text written by code only, for example the reason for a fallback |

### 3.6 The grid file (`<run>.grid.csv.gz`, pm only)

**What it holds.** One row per fund and exit spec:
- `tp` in {0.05, 0.10, 0.20, 0.30, 0.50};
- `stop` in {0.15, 0.25, none};
- `max_hold` in {5, 10, 30, 63};
- that makes 60 specs per fund, the headline included;
- single-stock and inverse single-stock funds have one more row, `X1_thru`: the headline held through earnings,
  which shows that risk.

**Earnings cut.** The cut applies in every other row of those funds. At 63 sessions it binds for nearly all of them.

**Size.** About 7,800 rows a run, roughly 250 kB compressed. The am run writes no grid. D1 may change the sets, for
example to the frozen pre-registration's exits, within a 1 MB compressed budget.

**Columns:**
- `run_id`, `ticker`, `pair_id`;
- `exit_id` (for example `tp20_s15_h30`, `tp10_snone_h10`, `X1_thru`), `tp`, `stop`, `max_hold`, `earn_cut`,
  `hold_eff`;
- `headline` (0/1);
- forecasts: `p_tp_m`, `p_tp_c`, `p_stop_m`, `p_stop_c`, `e_hold_m`, `e_xlr_m`, `e_xlr_c`, `r_q05_m`, `r_q95_m`,
  `p_slip10_m`;
- provenance: `model_version`, `param_hash`, `cmp_version`.

Units are as in section 3.4. `p_time` is 1 - `p_tp` - `p_stop`. Grid cells are diagnostics and do not enter
promotion.

### 3.7 The market header (in `run.json` and `market_log.csv`)

Every band carries the label "context only". Fear bands alone are context and never a signal (the owner's rule).

| Field | Source and definition | DEV reference (theory_letf_s9_regimes.json) |
|---|---|---|
| `vix`, `vix_time`, `vix_src` | pm: Robinhood `get_index_quotes`, intraday. am: the last official close | VIX terciles 14.79 / 20.74 (1990-2018); 8% of days above 30 |
| `vix3m`, `vix_vix3m` | pm: Yahoo intraday, else the previous close (flagged). The ratio VIX / VIX3M | VIX/VIX3M median 0.896, 90th percentile 1.012 (2007-2018); above 1 on 12.4% of days |
| `vxn` | as `vix3m` | VXN terciles 17.37 / 24.94 (2001-2018) |
| `vix_ratio50`, `selloff_state`, `episode_first_day`, `sessions_since_selloff` | VIX / the mean of the prior 50 session closes (NYSE sessions). `selloff_state` is `none`; `provisional` (pm, ratio at least 1.25 on the intraday VIX); or `day` (official close, in the am run for t-1) | the selloff rule of PREREG_P section 10 |
| `spy_*`, `qqq_*` | price, SMA50, SMA200, above50, above200, `dd252`, `rv21` and its band. pm uses the provisional price | rv21 cuts: ^GSPC 0.107 / 0.160; ^NDX 0.150 / 0.226. Share of days above the 200-day average: ^GSPC 75.3%, ^NDX 74.1% |
| `rf`, `rf_date` | the latest T-bill rate | |
| `model1_*` | from `outputs/live/forecast_<entry_session>.json` if present, else the latest file with flag `model1_stale`. Fields: <ul><li>file, made_from_close_of, target_session, made_at_utc;</li><li>`market.next_band_probabilities` (calm, uneasy, stressed);</li><li>`market.p_next_acute_or_worse`, `market.p_calm_within_5_sessions`;</li><li>`count_ge_3sigma.model_mean`;</li><li>`volatility_5_sessions.point_annualized` and `range_80`;</li><li>`flag_rule.alarm`.</li></ul> | Label: "model 1 measures risk; its fear level does not predict returns (LEARNED 0.3: H5, t 0.70)". Model 1's per-name `q_next` is not certified (README.md line 13), so it stays out of the rows |
| `calendar` | is_half_day and the close time; the next non-session; an index rebalance day (the third Friday of March, June, September, December: 2026-12-18 is one); declared macro dates from `config/fy_macro_calendar.json` if that file exists | |

### 3.8 Flags

| Flag | Meaning |
|---|---|
| `no_live_quote`, `stale_quote`, `quote_mismatch` | pm price checks (section 2.3) |
| `wide_spread` | half the quoted spread is above `cost_side_bps`, or the spread is above 50 bps. The forecasts' costs are then optimistic |
| `low_price`, `near_floor`, `etn`, `aum_stale` | universe and capacity notes (section 1) |
| `earn_block`, `earn_unverified`, `earn_estimated`, `earn_unknown` | earnings date status (section 4.6) |
| `exdiv_in_hold`, `exdiv_stale` | a distribution falls in the hold; the amount is not reliable |
| `params_peers` | the declared parameter exception (section 3.5) |
| `state_stale` | the underlying's last bar is older than t-1 |
| `late`, `after_decision`, `fallback_am` | timing and record (section 2.4) |
| `selloff_provisional` | header-level: this pm run may be an episode's record |
| `model1_stale` | header-level: model 1's file is not for this entry session |

### 3.9 Provenance and logging before the outcome

**On every row:** `model_version`, `param_hash` and `cmp_version`. The manifest carries everything needed to rebuild a
row: the code commit and the sha256 of the parameter, cost, view and universe files.

**Sealing.** After writing, the run seals each file:
1. it computes each file's sha256;
2. it appends a line to `ledger.jsonl`;
3. the message carries the first 8 hex of the wide file's hash.

**Commit and push.** The scheduled session commits and pushes the same day, before the outcome can start:
- pm files before the entry session's close;
- am files before the open.

The push time on the remote, the message's own timestamp and the hash prefix together show that each forecast was
logged before its outcome. A sealed file is never edited (section 2.5).

---

## 4. From a row to F + y

### 4.1 Reading order

| Step | Columns | Question |
|---|---|---|
| 1 | `capacity_usd`, `spread_bps` vs `cost_side_bps`; `low_price`, `near_floor`, `etn` | Can this fund take the intended size, at the costs the forecast assumes? |
| 2 | `hold_eff`, `earn_next`, `earn_in_hold`, `exdiv_next`, `exdiv_pct`, `events_hold` | What falls inside the hold, and does the bracket's hold shrink? |
| 3 | `be_mu_m`, `be_mu_c` vs `view_mu`; `view_margin`; `drag_hold`; `hurdle_u_hold` | Under my view, does holding this fund beat cash before any timing? |
| 4 | `p_tp`, `p_stop`, `p_time`, `e_hold`, `e_xlr` (model vs C0, and `e_xlr_gap`); `tp_u_move`, `stop_u_move`; the grid for other y | What do the exits do, and where does the model disagree with the yardstick? |
| 5 | `p_slip10` (model vs C0), `stop_q05_m`, `ruin_u_day`, `u_worst_day_dev` | How bad can a stop exit be? |
| 6 | `pair_rank`, the flags | Which fund carries the pair? |
| 7 | `rule_status` and the `rule_*` columns | What does a tested rule say? In v1: "no tested rule yet" |

**How the steps map to F and y.**
- **F (buy or not, which fund):** steps 1-3 and 6. The carry and the capacity are arithmetic and need no model.
- **F (how much):** waits for a tested rule (step 7). Under C0 every Kelly fraction is zero: with zero excess drift in
  the underlying, the fund's expected excess return is -c. A positive size needs a drift the comparator does not
  have, and the owner's rule requires that drift to be tested first.
- **y (the +x% take-profit):** steps 4-5 and the grid. Section 4.7 says what a take-profit can and cannot add.

### 4.2 Break-even drift against a stated view

**The formula.** In continuous time, holding a daily-reset fund for T years gives an expected excess log return over
cash of

    E[ln(F_T / F_0)] - rf T = [ L (mu - rf) - c - L^2 sigma^2 / 2 ] T

where mu is the underlying's arithmetic drift and sigma its volatility. Setting it to zero gives the break-even
excess drift, `be_mu = (c + L^2 sigma^2 / 2) / L`. Under a view v of the underlying's excess drift, the fund's
expected excess log growth is `L (v - be_mu) = abs(L) x view_margin`.

**Cross-checks.** This matches the theory files:
- `theory_letf_s2_breakeven.csv`: 0.0663 for 3x at sigma 0.20 against cash;
- `theory_letf_s5_state_breakeven.csv`: 0.0327 for 3x on ^GSPC above its 200-day average, sigma 0.1326.
Both use c = 1.9% for 3x (1.4% for 2x).

**The view.**
- `view_mu` defaults to beta_DEV x 0.05 per year: a conventional equity premium scaled by the underlying's beta to
  the S&P 500's daily excess returns.
  - Beta is fitted on DEV (1986-2018).
  - For underlyings listed after 2018, it is the peers' DEV median, under the declared exception.
  - It is 0 for cross-asset funds.
- It is a stated assumption, not a forecast, and it is never scored.
- The owner can replace it per underlying in `config/fy_views.json`, which is dated. `view_src` records which view
  was used.

**Worked examples.** The inputs are illustrative, not today's values. Each uses a 30-session hold (about 42 calendar
days) and rf = 0.04.

| | 3x index | 3x semiconductor index | 2x single stock | -3x index |
|---|---|---|---|---|
| sigma of the underlying | 0.18 | 0.38 | 0.60 | 0.18 |
| c | 0.014 | 0.020 | 0.0875 | 0.016 |
| view v | 0.05 | 0.08 | 0.075 | 0.05 |
| `be_mu` | +0.053 | +0.223 | +0.404 | -0.054 |
| `view_margin` | -0.003 | -0.143 | -0.329 | -0.104 |
| excess log growth under the view, per year | -0.010 | -0.430 | -0.658 | -0.312 |
| `drag_hold` (volatility + carry) | 0.0225 (0.0116 + 0.0110) | 0.0632 (0.0516 + 0.0117) | 0.0577 (0.0429 + 0.0149) | 0.0063 (0.0231 - 0.0168) |
| `hurdle_u_hold` (underlying log return over 30 sessions) | +0.0091 | +0.0226 | +0.0312 | -0.0037 |
| `tp_u_move` at tau = 10 sessions | +0.065 | +0.070 | +0.106 | -0.060 |
| `stop_u_move` at tau = 10 sessions | -0.050 | -0.046 | -0.069 | +0.055 |
| `ruin_u_day` | -0.333 | -0.333 | -0.500 | +0.333 |

**What the examples show:**
- **3x index.** Under a conventional premium a 3x index fund sits close to break-even.
- **3x semiconductor index.** At 38% volatility the index must rise 2.3% (log) over 30 sessions just to match cash.
  Under an 8% view the fund loses about 43% a year to cash in log terms.
- **2x single stock.** A 2x fund on a 60%-volatility stock needs about 40% a year of excess drift to break even.
- **-3x index.**
  - The fund earns (1 + abs(L)) rf on its cash, which offsets most of its volatility drag (0.6% over 30 sessions
    here).
  - It is a bet against the view: under a +5% view it loses about 31% a year in log terms.
  - Its break-even requires the index's excess drift to be below -5.4% a year.

### 4.3 Drag over the hold and the hurdle

**The formulas.** These are the columns of section 3.4. The volatility part uses sessions/252; the carry part uses
calendar days/360, as the engine does.

    drag_hold     = (L^2 - L) sigma_m^2 / 2 x S / 252  +  ((L - 1) rf + c) x D / 360
    hurdle_u_hold = (drag_hold + rf D / 360) / L

**How to read them.**
- **`drag_hold`** is how far the fund falls short of L times the underlying's log return over the hold.
- **`hurdle_u_hold`** is the underlying's log return that leaves the fund level with cash. Compare it with what you
  expect of the underlying over `hold_eff` sessions.
- **Second order only.** Both are second-order, continuous-time approximations. `e_xlr_m` and `e_xlr_c` are exact under
  each model's simulation. With fat tails the true drag is larger; that difference is part of what the model is
  scored on.

**C0's own expectation.** Under C0 the fund's expected excess log return per session held is about
-(c + L^2 sigma_c^2 / 2) / 252. So `e_xlr_c` is close to -(c + L^2 sigma_c^2 / 2) x `e_hold_c` / 252, minus the two
sides' costs. It is negative for every fund. Over 30 sessions with no exits, the four examples above give -0.019,
-0.080, -0.096 and -0.019.

### 4.4 Capacity

- **`capacity_usd`** is the largest position that keeps both fractions: 1% of a median day's dollar volume, and 0.5%
  of the fund's assets.
- **`pos35_adv` and `pos35_aum`** show the shares a $35,000 position would take.
- **The spread.** Compare half the quoted spread (`spread_bps` / 2) with `cost_side_bps`. A wider spread makes
  `e_xlr` optimistic by the difference on each side, and the row is flagged `wide_spread`.
- **Other notes:**
  - `etn`: issuer credit and acceleration risk.
  - `low_price`: a tick of 20 bps or more (`tick_bps`), and a history that often ends in a reverse split.
  - `near_floor`: the fund can leave the universe at the next weekly build.

### 4.5 Gap risk through the stop

**How the stop works.** The stop is checked on the close and sold at that close, so a session's move is taken in
full before the stop can act.

**The extremes.**
- **`ruin_u_day` = -1/L.** A one-session move of the underlying of that size zeroes the fund: -33.3% for a 3x fund,
  -50% for a 2x fund.
- **`u_worst_day_dev`.** The underlying's worst DEV session, which shows how close history came. The S&P 500's
  -20.5% on 1987-10-19 would take a 3x fund down about 61% in one session.
- **`p_slip10_m` and `stop_q05_m`.** The chance, and the size, of a stop exit far past -15%.
  - C0's lognormal has thin tails, so `p_slip10_c` is small except for high-volatility underlyings.
  - The model's tails make `p_slip10_m` the more realistic number. Because it is scored, it gets tested.

**Earnings gaps on single stocks.** These are the main source of slippage.
- The median absolute reaction is 7.2%, and 34.8% of reactions exceed 10%.
- About 87% of the move is already in the opening gap, so a stop cannot cap it (LEARNED 0.6).
- X1 avoids the report by cutting the hold at the close before it. The grid's `X1_thru` row shows the risk of holding
  through.

### 4.6 Earnings and distributions inside the hold

**Earnings dates.**
- **The cut.**
  - A report after the close of session s means exiting at s's close.
  - A report before the open of s, or with unknown timing, means exiting at the close of s-1.
  - `hold_eff` counts sessions from entry to that exit. When it is 0 the bracket cannot be opened: the forecasts are
    blank and the row is flagged `earn_block`.
- **Source.** The pm run makes three Robinhood `get_earnings_calendar` calls of 31 days each, starting at the entry
  session.
  - The tool returns at most 31 days per call, and three calls cover the 63-session grid.
  - The symbols are the underlyings of the single-stock funds and the top constituents of the AI-heavy index funds.
  - The results are saved verbatim, as `earnings_pit.py` does.
  - The am run uses the previous pm snapshot and flags it when it is more than 3 sessions old.
- **Missing dates.** Suppose the calendar shows no report in the window, but the last report was 70 or more days ago.
  The date is then estimated as the last report + 91 days, taking the earliest date in the window, and flagged
  `earn_estimated`.
- **Index funds.** No cut is applied. `events_hold` names the top constituents' reports inside the hold, for example
  NVDA for SOX and NDX funds.

**Distributions.** The barrier sees the raw price.
- **The take-profit.** A GTC sell limit is generally not lowered for a cash distribution: FINRA Rule 5330 lowers open
  buy limits and sell stops, not sell limits. A distribution of k% inside the hold therefore means:
  - the +20% limit needs about +20% + k% of total return;
  - the raw close moves k% closer to the -15% stop.
  The forecasts include both effects, and `e_xlr` includes the cash.
- **Stale fields.** Robinhood's dividend fields can be stale. In the design-time read of the fields, one fund showed a
  dividend amount with a 2023 pay date next to a current ex-date. So `exdiv_src` and `exdiv_stale` say what was used.
- **December.** Many funds distribute in December, so the flag matters most in the last weeks of the year.

### 4.7 What a take-profit can and cannot add

**Under iid increments.** A take-profit and a stop leave the expected log growth per session held unchanged. They are
equivalent to a time exit (optional stopping; theory s4). The record agrees:
- 0 of 23 exit rules beat their holding-time controls on DEV;
- mean log return per trade falls with the holding time as predicted (LEARNED 0.2).

**What this means for reading a row:**
- **Under C0**, choosing y changes the shape of the outcome (more small wins, rarer large ones), not the expected log
  growth per session.
- **A model that orders the grid's take-profit levels differently from C0**, per session held, is making a claim
  about the path: reversal after the entry, or momentum. That claim is scored (D3) before anyone may lean on it.
- **The move needed grows with time.** A take-profit needs the underlying's `tp_u_move`, which grows with the time
  held as the drag builds. In theory s4's tp map, a 3x fund's +10% hit came at an average index move of 5.3%, against
  a naive 3.3%.

### 4.8 The rule hook

**The columns.**
- Core: `rule_status`, `rule_F`, `rule_tp`, `rule_stop`, `rule_hold`, `rule_size`.
- Detail: `rule_id`, `rule_hash`, `rule_fund`.

**v1.** `rule_status` = `no tested rule yet`, and every other rule column is blank.

**When the columns may fill.** A run fills them only when all of these hold:
1. `research/fy/results/FINALISTS.json` exists and names the rule;
2. the rule's pre-registered HOLDOUT test has passed, as recorded in its read record;
3. the rule module's file sha256 equals the hash frozen in FINALISTS.json;
4. the module receives only the inputs it was tested on: state, and forecasts only if the test used them.

**Sizing.** `rule_size` stays blank until the promotion gate also passes, as recorded in D3's promotion state file:
- at least 12 resolved selloff episodes;
- a mean per-episode score difference above 0, with t >= 2;
- t >= 2 also without the most influential episode.

**Status strings.** `no tested rule yet`, then `rule <id> informational (not sized)`, then `rule <id> sized`.

**Separation.**
- The hook writes the rule's decisions into the rule columns only. It never changes a forecast column.
- The decisions are also logged in `outputs/fy/rules/<run>.csv` and scored separately (D3) on realized log growth.
- If the pre-registration keeps the engine's total-return barrier convention, the hook translates the rule's levels
  into raw-price levels using the known distributions (section 3.2).

**In code.** The hook is one function, `apply(row_state, finalists) -> dict`. A test pins its v1 output.

### 4.9 What v1 never does

v1 never:
- recommends, ranks as picks, or sizes anything;
- reports the performance of any fund or rule after 2018;
- reads or mentions option data;
- touches the owner's account;
- calls a Robinhood order, review or approval tool.

The am and pm runs make read-only Robinhood calls: quotes, index quotes, fundamentals and the earnings calendar.

---

## 5. The message (at most 8 lines)

### 5.1 Template

Angle brackets are filled by code. `model|C0` pairs are probabilities. "tp" is the +20% take-profit first and "st"
is the -15% stop first, both under X1.

    FY pm <entry> | entry at today's close | <n> funds, <k> pairs | model <model_version> vs C0 | no tested rule yet
    Market (context only): VIX <v> (<band>; 50-session ratio <r>) | VIX/VIX3M <x> | VXN <y> | SPY <trend>, QQQ <trend> | model 1: calm <p>, acute <q>
    Model tilts to tp: <T1> tp <m>|<c> st <m>|<c>; <T2> ...; <T3> ...
    Model tilts to st: <T1> tp <m>|<c> st <m>|<c>; <T2> ...; <T3> ...
    Networking/optics (<n> funds): <T> tp <m>|<c> st <m>|<c>; ... (+<j> in file) | earnings in hold: <T mm-dd, ...>
    Flags: earnings cut <a> (blocked: <T,...>) | ex-dist in hold <b> (<T mm-dd>) | wide spread <s> | universe +<i>/-<o> | stale <z> | <selloff provisional or none>
    Files: outputs/fy/runs/<run>.csv (+grid, run.json) sha256 <8 hex> | sealed <hh:mm> ET | warnings: <list or none>
    Forecasts only. No rule has passed a test; nothing here says buy, sell or how much.

### 5.2 What leads

**Lines 1-2: the run and the market.** Line 1 always carries `rule_status`. Line 2 is context only. When
`selloff_provisional` is set and the day would start a new episode (more than 5 sessions since the last selloff day),
line 2 ends with: "if VIX closes at or above <level>, this run is an episode record".

**Lines 3-4: the largest model-C0 disagreements, in both directions.** These are the model's information, and they
are what gets scored.
- **Pool.** Pair leaders in broad, sector, single and inverse, with `hold_eff` of at least 5 and no data flag
  (`no_live_quote`, `stale_quote`, `quote_mismatch`, `state_stale`).
- **Ranking.** By the tilt `(p_tp_m - p_tp_c) - (p_stop_m - p_stop_c)`: the three most positive on line 3, the three
  most negative on line 4. Ties go to the larger capacity.
- **Why a tilt.** It separates direction from volatility. A model that only expects more movement raises both
  probabilities and tilts neither way.

**Line 5: the thesis leg.**
- It shows the `netoptics` funds, pair leaders first, ranked by the absolute value of the tilt. At most 3 are named,
  and the count of the rest is given.
- It also gives their earnings dates when they fall inside the hold. For part of every quarter a 30-session hold
  reaches the next report, and in those weeks the cut shortens these brackets.

### 5.3 What is flagged (line 6)

Line 6 gives counts, each with the most important name:
- earnings cuts that bind, with the `earn_block` funds named;
- distributions in the hold, with the nearest;
- `wide_spread`;
- universe changes since the last build (Monday's first run);
- stale data (`state_stale`, `no_live_quote`, `aum_stale`, `model1_stale`, earnings snapshot age);
- the provisional selloff state.

Line 7 names the files, the 8-hex hash prefix that proves logging before the outcome, the sealing time and the
manifest's warnings.

### 5.4 What is never said

Lines 1-7 are generated from the template and line 8 is fixed text. `test_message` checks lines 1-7 of every
message against a banned list: buy, sell, short, add, trim, should, recommend, consider, opportunity, attractive,
cheap, signal, size, Kelly, allocate, and any dollar amount. "Hold" stays allowed because the template uses it as a
noun ("earnings in hold"). Lines 1-7 never contain:
- **Advice.** Buy, sell, hold, add, trim or short as advice; "should", "recommend", "consider"; "opportunity",
  "attractive", "cheap" or "signal".
- **Amounts.** Any size, weight, Kelly fraction or dollar amount.
- **Results.** Any P&L, return, hit rate, Sharpe ratio or other performance of any fund, underlying or rule. Nothing
  about the owner's positions or account.
- **Skill claims.** "The model is right" or "the model beats", until D3's promotion state says so, and then only in
  D3's scored wording.
- **Fear as a signal.** A fear band framed as a reason to act.
- **Options.**
- **Personal or account details.**

### 5.5 The am message and failures

**The am message.** It uses the same eight lines. Line 1 reads `FY am <entry> | preview, not the record (the pm run
is)`. Its universe and flags lines are identical in form to the pm message's.

**Failure messages:**
- **pm run.** Line 1 becomes `FY pm <entry> FAILED at <step>: <reason> | record: <entry>_am (fallback_am)`, or `FY pm
  <entry> LATE (sealed <hh:mm> ET)` with the normal lines after it.
- **No live quotes.** Line 7 says "no live quotes: previous closes used".
- **A rerun.** The message says which file it replaces and why (section 2.5).

---

## 6. Code layout and tests (proposal)

**New package: `research/fy/live/`.** Scripts that read downloaded data run with `python -I`.

| Module | Job |
|---|---|
| `state_read.py` | The only path to post-2018 data. It reads raw files directly, never through the guarded loaders:<ul><li>the evening Yahoo refresh in `data/raw/fy_live/`;</li><li>the latest rows of `data/raw/letf/`;</li><li>the Robinhood saves in `data/raw/robinhood/fy/`.</li></ul>Its limits:<ul><li>at most the last 300 sessions before the entry session;</li><li>a declared purpose on every call;</li><li>one log line per read in `research/fy/results/live_state_reads.jsonl` (file, first and last date, purpose, time).</li></ul>It computes only state: volatility, trend, drawdown, today's move, dollar volume and earnings dates. It computes no return of a fund or rule over a period |
| `refresh_state.py` | The 18:10 and 05:35 Yahoo refresh. It refuses to run in 06:12-07:20 or 16:40-17:50 ET |
| `rh_save.py` | Saves Robinhood results from the transcript (the `rh_bars.py` pattern: no retyping, never overwriting) |
| `universe_build.py` | The weekly build (section 1) |
| `run.py` | am and pm: state, D1's forecaster and C0, rows, files, ledger |
| `hook.py` | The rule hook (section 4.8) |
| `message.py` | The 8 lines (section 5) |

**Tests: `research/fy/live/tests/`**, run with `.venv/bin/python -m pytest`.
- `test_universe_rule`: the floors, the median, the price floor, pair-leader ties, groups and tags, on a fixture.
- `test_schema`: checks that:
  - every column of sections 3.4-3.6 is present, in order;
  - the three exit probabilities sum to 1;
  - `e_xlr_gap = e_xlr_m - e_xlr_c`;
  - `hold_eff` is at most 30;
  - every row has `model_version`, `param_hash` and `cmp_version`.
- `test_carry_formulas`: `be_mu`, `view_margin`, `drag_hold` and `hurdle_u_hold` against section 4.2's table and
  `theory_letf_s2_breakeven.csv`.
- `test_hook_v1`: without FINALISTS.json the hook returns exactly `no tested rule yet` and blanks.
- `test_message`: at most 8 lines; the fixed closing line; no banned word in lines 1-7; never a size.
- `test_state_read_isolation`: checks that:
  - no module except `run.py` and `universe_build.py` imports `state_read`;
  - every read writes one log line;
  - a read reaching back more than 300 sessions is refused;
  - `guard.check_window`'s signature is unchanged.
- `test_times`: run ids, deadlines, half days and holidays, through livecal.

---

## 7. Interfaces with D1 and D3

### 7.1 What D2 needs from D1 (the forecaster)

**Outputs per fund, exit spec and run:**
- `p_tp`, `p_stop`, `p_time`;
- `e_hold`, `e_xlr`, `r_q05`, `r_q50`, `r_q95`;
- `p_ruin`, `p_tp_gap`, `p_slip10`, `stop_q05`;
- `tau_tp` and `tau_stop` (median sessions to each barrier, given a hit);
- `sigma` (the average over the hold) and `mu`;
- `params_src`, `model_version`, `param_hash`;
- the same outputs from C0 (or D1's comparator) and from C1.

**Inputs D2 passes:**
- the state (from `state_read`);
- the fund spec: L, c, rf, ACT/360 days;
- the exit specs and `hold_eff`;
- known distributions (ex-date, amount);
- `cost_side_bps`.

**Constraints:**
- parameters fitted on DEV only, with the declared exception;
- about 130 funds x 61 exit specs in at most 8 minutes;
- deterministic, with the seed taken from a hash of run_id and ticker.

**Two decisions for D1:**
- how the am run rolls the t-1 state to the entry close (section 2.2);
- the barrier price convention. This design uses raw prices because the orders do. The engine's actual-bar mode
  uses total-return-adjusted prices. D1 and the pre-registration should either use raw barriers or let the hook
  translate (section 4.8).

### 7.2 What D2 needs from D3 (scoring)

**Outcome resolution**, from official bars:
- the entry at t's official close;
- the take-profit by an open gap, or by a high at or above the limit;
- the stop on the close;
- time;
- the earnings cut;
- distributions;
- the engine's same-session ambiguity rule;
- void when the fund is halted or delisted before the exit (listed, not scored).

**Scores:**
- log score and Brier score of the three-way outcome (take-profit, stop, time) for the model, C0 and C1;
- `e_xlr` squared error as a secondary score.

**For the promotion test:**
- the per-episode record (section 2.4);
- a decision on how to count episodes whose 30-session holds overlap: episodes need only be more than 5 sessions
  apart, so two can share part of their outcome window;
- a promotion state file that the hook reads (`outputs/fy/scores/promotion.json`).

**The am-minus-pm diagnostic.**

### 7.3 Open points

- **The grid sets.** They may change to the frozen pre-registration's exits. The headline X1 stays.
- **The 22 funds without a daily-reset model.** Some are on the AI thesis: AIBU and AIBD, TSXU and TSXD, MEMT, BULZ
  and BERZ, AIQU and AIQD. A DEV basket series built from their constituents would admit them.
- **Mid-week liquidation announcements.** These are caught at the next weekly build unless a feed is added. A closure
  is announced weeks before the halt.
- **The pm source for VIX3M and VXN** is Yahoo intraday, with the previous close as fallback.

---

## 8. Hygiene record of this design

**Reads.** Fourteen lines were appended to `research/fy/results/live_state_reads.jsonl` on 2026-12-18, between
06:26 and 07:05 UTC (01:26-02:05 ET). Every read they record ran between 06:20 and 06:50 UTC (01:20-01:50 ET),
outside every production window. Each line has a `reader` field starting "D2 design". Twelve were written at the
time; the three Robinhood lines were written about ten minutes after the calls and carry the call time. Two lines
are marked RETROACTIVE: they record reads that ran without a log line, an early floor exploration and some ad-hoc
lookups of descriptive fields. The lines cover:
- `letf_universe.csv`: status, group, leverage, underlying, proxy, assets, dollar volume and closure fields;
- `data/raw/letf/manifest.json`: row counts;
- the last 60 rows (date, close, volume) of the seasoned funds' bar files, dated 2026-09-23 to 2026-12-17;
- the same rows for nine networking/optics funds below the floor;
- model 1's `outputs/live/forecast_2026-12-17.json`, for its field names (section 3.7);
- three read-only Robinhood calls at about 06:21-06:22 UTC (01:21-01:22 ET):
  - `get_equity_quotes` and `get_equity_fundamentals` for five funds, to learn the fields and how they update;
  - `get_indexes`, to see which volatility indices are served.

No value from model 1's file or from the Robinhood calls is used in any file. They are cited only to describe fields
(sections 2.3, 3.7 and 4.6).

**Computed.** Medians of 60-session dollar volume, capacity, price levels and counts. Nothing else:
- no return, growth, drawdown, hit rate or performance of any fund, underlying or rule;
- no fit;
- no guarded loader for a post-2018 date: the reads went to raw files directly, as the forecast-only path will.

**Unchanged.** `guard.check_window` is untouched. FINALISTS.json does not exist, and nothing here waits for it.

**Quoted, not computed.** DEV reference numbers come from `theory_letf_s9_regimes.json`, the s2, s4 and s5 theory
files, and LEARNED.md.

**Scratch scripts** (not committed), in
`/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/d2/`: `explore.py`, `count.py`,
`cascade.py`, `sens.py` and `fmt.py`. These files can vanish, so section 1 of this document is the record of their
numbers.
