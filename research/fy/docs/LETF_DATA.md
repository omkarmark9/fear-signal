# LETF_DATA: the leveraged-ETF data set of the fy program

Built 2026-12-18 by `research/fy/code/letf_data.py`. Every number below was computed by that module or by a short
script over its result files, and is a data-quality or tracking statistic. Nothing here is a return, growth rate,
hit rate, Sharpe ratio, drawdown or terminal value of any trading rule or of buy-and-hold (pre-registration
hygiene: research/fy/docs/PREREG_LETF.md is not frozen yet). Money elsewhere in the program is per $10,000 staked;
this file has no money amounts.

Windows: DEV 1986-01-02..2018-12-31, HOLDOUT 2019-01-02..2026-11-27 (read once, later), LIVE after 2026-11-27.
The files on disk reach 2026-12-17, so the loaders gate every read through `guard.check_window` (section 10).
Tracking statistics below (RMS, error counts) use every overlapping session, including HOLDOUT and LIVE dates, as
the task allows for tracking error. Every fit (costs, slopes, the accrual test) stops at 2026-11-27, so no LIVE
session is used to fit; costs are fitted on DEV dates where a fund has at least 250 of them, else on its sessions
through 2026-11-27. Section 15 is an independent review (2026-12-18); the outputs were rebuilt after its fixes, and
the numbers of sections 3, 6 and 7 were refreshed from the rebuilt files.

Why this data set: no entry signal and no exit rule has survived a locked read in this repo [LEARNED 0], and the
earlier leveraged-fund tests were on 2x single-stock funds over 2022-26 [LEARNED 1.9]. Index and sector funds over
long histories have not been tested here, and they need history from before the funds existed, hence the
synthetic daily-reset series in section 5.

## 1. What exists

| path | what |
|---|---|
| `data/raw/letf/bars/<SYMBOL>.parquet` | 544 Yahoo daily bar files: funds, index levels, 1x ETFs, AI-universe stocks, ^IRX, ^VIX, ^VIX3M, ^VXN. Columns date, open, high, low, close, adj_close, volume, dividend, split |
| `data/raw/letf/synth/<KEY>_L<sign><L>.parquet` | 296 synthetic daily-reset series on 187 underlyings (L counts: +2: 171, -2: 50, +3: 40, -3: 35) |
| `data/raw/letf/rates.parquet` | T-bill rate per session: date, rf (decimal per year), source |
| `data/raw/letf/vix.parquet` | date, vix, vix3m, vxn and their sources |
| `data/raw/letf/aum/` | ProShares daily NAV, shares outstanding and net assets for 24 funds (section 9) |
| `data/raw/letf/web/` | cached source pages (stockanalysis.com, proshares.com, Wikipedia, the ANT study's fund table) |
| `data/raw/letf/manifest.json` | per file: rows, first and last date, bytes, sha256 |
| `research/fy/results/letf_universe.csv` | the fund universe, one row per fund, source URL and read date per row |
| `research/fy/results/letf_download.json` | every symbol saved or missing, with the reason |
| `research/fy/results/letf_splits*.csv/json`, `letf_bar_issues.csv` | split and bar QA |
| `research/fy/results/letf_leverage_changes.csv` | located dates of leverage changes |
| `research/fy/results/letf_tracking.csv`, `letf_tracking_errors.csv`, `letf_tracking_summary.json` | synthetic vs actual, close-based |
| `research/fy/results/letf_tracking_nav.csv` | synthetic vs issuer NAV for 24 ProShares funds |
| `research/fy/results/letf_costs.csv`, `letf_synth_index.csv` | the cost per pair and how it was set; per synthetic file: source series, first and last date, flags |
| `research/fy/results/letf_aum_summary.json` | coverage of the fund-assets history |

## 2. Universe (`letf_universe.csv`)

324 funds: Direxion 96, ProShares 72, Tradr 53, MicroSectors (BMO) 25, GraniteShares 25, Defiance 18, Tuttle Capital Management 16, Leverage Shares 13, UBS ETRACS 2, KraneShares 2, Roundhill 1, Tradr (AXS) 1. Columns: ticker, issuer, group, fund_name, underlying (the index or stock the fund
names), underlying_proxy (the Yahoo series used), underlying_key (the synthetic key), leverage (signed),
inception_date, closed_date, status, expense_ratio, current_aum_usd, adv_usd_60d, yahoo_has_data,
first_yahoo_date, last_yahoo_date, notes, source_url, source_read_date. Blank fields say why in `notes`.

| group | trading | closing | closed | all |
|---|---|---|---|---|
| a_broad | 27 | 0 | 2 | 29 |
| a_broad_other | 12 | 1 | 0 | 13 |
| b_sector | 97 | 1 | 25 | 123 |
| c_single | 130 | 0 | 13 | 143 |
| d_gold | 5 | 0 | 1 | 6 |
| d_treasury | 9 | 0 | 1 | 10 |
| All | 280 | 2 | 42 | 324 |

- Groups follow the task: (a) broad indices, split into the five main indices (`a_broad`) and other broad indices
  (`a_broad_other`: S&P SmallCap 600, equal weight, high beta, Nasdaq-100 mega); (b) sectors and industries,
  including FANG+ and MicroSectors ETNs; (c) 2x (and -2x, 1.5x, 1.75x) single-stock funds on the AI universe
  (`src/fearsignal/universe.py tickers()`, 134 names) and SMH, from every issuer found; (d) Treasury and gold
  funds for a cross-asset spray.
- `yahoo_has_data` is true for 280 funds: every trading fund except SMHB and HDLB (no Yahoo history yet). Yahoo
  holds no bars for any closed fund in the list, so closed funds exist here as rows, not as price history.
- Facts come from issuer pages, SEC filings, ProShares press releases, Wikipedia (Direxion) and
  stockanalysis.com ETF pages (an ETF database); each row names its page and the date it was read.

### Survivorship and closures

42 closed funds and 2 closing (SDD, SKYU: liquidation announced 2026-12-09, trading halted before the
open on 2027-01-06): COWL (Direxion, 2012-09); COWS (Direxion, 2012-09); MATS (Direxion, 2012-09); RETS (Direxion, 2012-09); BARS (Direxion, 2014-12); MATL (Direxion, 2015-10); MDLL (Direxion, 2015-10); SYTL (Direxion, 2015-10); HAKD (Direxion, 2017-04); PILS (Direxion, 2017-04); CLAW (Direxion, 2017-09); DULL (Direxion, 2017-09); HAKK (Direxion, 2017-09); SICK (Direxion, 2017-09); SHNY (Direxion, 2018-09); FINU (ProShares, 2020-03-27); FINZ (ProShares, 2020-03-27); SCOM (ProShares, 2020-03-27); UBIO (ProShares, 2020-03-27); UCOM (ProShares, 2020-03-27); ZBIO (ProShares, 2020-03-27); GASL (Direxion, 2020-04); GASX (Direxion, 2020-04); MIDZ (Direxion, 2020-04); WDRW (Direxion, 2020-04); XCOM (ProShares, 2020-10-01); YCOM (ProShares, 2020-10-01); CLDL (Direxion, 2025-07-24); AURU (Tradr, 2026-02-19); NETX (Tradr, 2026-02-19); ARMU (Tuttle Capital Management, 2026-03-16); DOGD (Tradr, 2026-04-20); MDBX (Tradr, 2026-04-20); SNPX (Tradr, 2026-04-20); OKLS (Defiance, 2026-08-27); UCYB (ProShares, 2026-10-12); PONX (Tradr, 2026-10-19); SMZ (Tradr, 2026-10-19); TSEU (Tradr, 2026-10-19); KBAB (KraneShares, 2026-10-26); KBDU (KraneShares, 2026-10-26); STSM (Defiance, 2026-11-16).

- ProShares' 2020 closures and the 2026 single-stock closures carry exact last trading days from the issuer's
  release or the 497 liquidation filing. Direxion's closures before 2021 carry only the month (Wikipedia's
  Direxion page); `universe()` treats a month-only closure as the month end.
- The list of funds closed before 2020 is incomplete: ProShares and Rydex closures before 2020, and other
  issuers' early leveraged sector funds, were not found in the sources read. A test that picks funds by today's
  list therefore favors survivors; use `universe(asof=...)` (section 10), and prefer synthetic series, which
  exist whether or not a fund survived.
- Ticker reuse: DULL, SHNY, ZBIO, XCOM and COWS now name different products; Yahoo bars under those tickers
  start after the closed fund's last day and belong to the new product (noted per row). PILL named a 2x fund
  before the current 3x fund.

## 3. Coverage

Synthetic series start at the first date of their underlying's close series (TR where it exists), and the costs
are those of section 6. A fund's inception date is from its source page.

### Index, sector and diversifier underlyings

| key | index (as the funds name it) | synthetic from | close series (total return) | L: cost %/yr | funds (inception; closure) |
|---|---|---|---|---|---|
| SPX | S&P 500 | 1954-01-04 | ^SP500TR:close (2 days repaired from ^GSPC + local dividend fill) from 1988-01-05; before: ^GSPC:close + dividend fill 0.0357/yr (mean daily ^SP500TR - ^GSPC difference over 756 sessions from 1988-01-05) | -3: 1.66, -2: 0.38, +2: 1.54, +3: 1.80 | SSO +2 (2006-06-19); SDS -2 (2006-07-11); SPXL +3 (2008-11-05); SPXS -3 (2008-11-05); SPXU -3 (2009-06-25); UPRO +3 (2009-06-25); SPUU +2 (2014-05-28) |
| MID | S&P MidCap 400 | 1981-01-02 | ^MID:close + trailing 252-session MDY distribution yield from 1995-10-23; before: constant fill 0.0118/yr (MDY distributions / previous close over 756 sessions from 1995-05-04) | -3: 2.51, -2: 1.60, +2: 1.20, +3: 1.14 | MDLL +2 (inception ?, closed 2015-10); MIDZ -3 (inception ?, closed 2020-04); MVV +2 (2006-06-19); MZZ -2 (2006-07-11); MIDU +3 (2009-01-08); SMDD -3 (2010-02-11); UMDD +3 (2010-02-11) |
| NDX | Nasdaq-100 | 1985-10-01 | ^NDX:close + trailing 252-session QQQ distribution yield from 1999-08-27; before: constant fill 0.0000/yr (QQQ distributions / previous close over 756 sessions from 1999-03-10) | -3: 1.21, -2: 1.08, +2: 1.36, +3: 1.58 | QLD +2 (2006-06-19); QID -2 (2006-07-11); SQQQ -3 (2010-02-09); TQQQ +3 (2010-02-09) |
| RUT | Russell 2000 | 1987-09-10 | ^RUTTR:close (32 days repaired from ^RUT + local dividend fill) from 1995-06-02; before: ^RUT:close + dividend fill 0.0140/yr (mean daily ^RUTTR - ^RUT difference over 756 sessions from 1995-06-02) | -3: 4.01, -2: 2.35, +2: 1.04, +3: 1.20 | TWM -2 (2007-01-23); UWM +2 (2007-01-23); TNA +3 (2008-11-05); TZA -3 (2008-11-05); SRTY -3 (2010-02-11); URTY +3 (2010-02-11) |
| DJI | Dow Jones Industrial Average | 1992-01-02 | ^DJI:close + trailing 252-session DIA distribution yield from 1998-07-10; before: constant fill 0.0140/yr (DIA distributions / previous close over 756 sessions from 1998-01-20) | -3: 1.16, -2: 1.01, +2: 1.33, +3: 1.58 | DDM +2 (2006-06-19); DXD -2 (2006-07-11); SDOW -3 (2010-02-09); UDOW +3 (2010-02-11) |
| NDXMEGA | Nasdaq-100 Mega / Top 30 (no Yahoo proxy; QQQ used as a stand-in) [stand-in proxy] | 1999-03-10 | QQQ:adj_close | -2: 1.05, +2: 1.37 | QQDN -2 (2025-06-10); QQUP +2 (2025-06-10); QQXL +2 (2025-08-13) |
| SML | S&P SmallCap 600 | 2000-05-26 | IJR:adj_close | -2: 1.01, +2: 1.29 | SAA +2 (2007-01-23); SDD -2 (2007-01-23, closing) |
| SPXEW | S&P 500 Equal Weight | 2003-05-01 | RSP:adj_close | +2: 1.40 | URSP +2 (2025-08-25) |
| NDXEW | Nasdaq-100 Equal Weighted | 2006-05-02 | QQEW:adj_close | +2: 1.37 | EQQQ +2 (2026-07-21) |
| SPXHB | S&P 500 High Beta | 2011-05-05 | SPHB:adj_close | -3: 3.70, +3: 1.42 | HIBL +3 (2019-11-07); HIBS -3 (2019-11-07) |
| GDM | NYSE Arca Gold Miners Index | 1983-12-19 | GDX:adj_close from 2006-05-23; before: ^XAU:close + dividend fill 0.0065/yr (GDX distributions / previous close over 756 sessions from 2006-05-22) | -3: 5.68, -2: 1.62, +2: 2.17, +3: 4.69 | DUST -2 (2010-12-08); NUGT +2 (2010-12-08); GDXD -3 (2020-12-07); GDXU +3 (2020-12-07) |
| TRANS | S&P Transportation Select Industry FMC Capped Index (TPOR today); IYT as proxy | 1992-01-02 | IYT:adj_close from 2004-01-05; before: ^DJT:close + dividend fill 0.0055/yr (IYT distributions / previous close over 756 sessions from 2004-01-02) | +3: 3.16 | TPOR +3 (2017-05-03) |
| NBI | Nasdaq Biotechnology Index | 1993-10-29 | IBB:adj_close from 2001-02-13; before: ^NBI:close + dividend fill 0.0000/yr (IBB distributions / previous close over 756 sessions from 2001-02-12) | -3: 5.57, -2: 1.62, +2: 1.87, +3: 3.63 | UBIO +3 (inception ?, closed 2020-03-27); ZBIO -3 (inception ?, closed 2020-03-27); BIB +2 (2010-04-08); BIS -2 (2010-04-08) |
| DJSEMI | Dow Jones U.S. Semiconductors Index (USD, SSG); ^SOX used as the price proxy [stand-in proxy] | 1994-05-04 | SOXX:adj_close from 2021-10-01; before: ^SOX:close + dividend fill 0.0111/yr (SOXX distributions / previous close over 756 sessions from 2011-01-03) | -2: 1.65, +2: 1.94 | SSG -2 (2007-01-30); USD +2 (2007-01-30) |
| SOX | PHLX Semiconductor (SOX); NYSE (ICE) Semiconductor Index for SOXL/SOXS today | 1994-05-04 | SOXX:adj_close from 2021-10-01; before: ^SOX:close + dividend fill 0.0111/yr (SOXX distributions / previous close over 756 sessions from 2011-01-03) | -3: 4.75, +3: 1.28 | SOXL +3 (2010-03-11); SOXS -3 (2010-03-11) |
| BIGOIL | Solactive MicroSectors U.S. Big Oil (XLE used as a stand-in) [stand-in proxy] | 1998-12-22 | XLE:adj_close | -3: 5.57, +3: 3.63 | NRGD -3 (2025-02-19); NRGU +3 (2025-02-19) |
| DISC | Consumer Discretionary Select Sector Index | 1998-12-22 | XLY:adj_close | -2: 1.72, +2: 1.98, +3: 2.84 | SCC -2 (2007-01-30); UCC +2 (2007-01-30); WANT +3 (2018-11-29) |
| ENERGY | Energy Select Sector Index | 1998-12-22 | XLE:adj_close | -3: 2.57, -2: 1.56, +2: 1.88, +3: 3.71 | DIG +2 (2007-01-30); DUG -2 (2007-01-30); ERX +2 (2008-11-06); ERY -2 (2008-11-06) |
| ENERGYMS | Solactive MicroSectors Energy Index (XLE used as a stand-in) [stand-in proxy] | 1998-12-22 | XLE:adj_close | -3: 5.57, +3: 3.63 | WTIU +3 (2023-02-15); WTID -3 (2023-02-17) |
| FIN | Financial Select Sector Index | 1998-12-22 | XLF:adj_close | -3: 5.71, -2: 1.65, +2: 1.91, +3: 2.73 | FINU +3 (inception ?, closed 2020-03-27); FINZ -3 (inception ?, closed 2020-03-27); SKF -2 (2007-01-30); UYG +2 (2007-01-30); FAS +3 (2008-11-06); FAZ -3 (2008-11-06) |
| HEALTH | Health Care Select Sector Index | 1998-12-22 | XLV:adj_close | -3: 5.57, -2: 1.64, +2: 1.90, +3: 3.01 | SICK -3 (inception ?, closed 2017-09); RXD -2 (2007-01-30); RXL +2 (2007-01-30); CURE +3 (2011-06-15) |
| INDU | Industrials Select Sector Index | 1998-12-22 | XLI:adj_close | -2: 1.67, +2: 1.93, +3: 3.54 | SIJ -2 (2007-01-30); UXI +2 (2007-01-30); DUSL +3 (2017-05-03) |
| MATERIALS | Materials Select Sector Index | 1998-12-22 | XLB:adj_close | -3: 5.57, -2: 1.64, +2: 1.93, +3: 3.63 | MATL +3 (inception ?, closed 2015-10); MATS -3 (inception ?, closed 2012-09); SMN -2 (2007-01-30); UYM +2 (2007-01-30) |
| STAPLES | Consumer Staples Select Sector Index | 1998-12-22 | XLP:adj_close | -3: 5.57, -2: 1.59, +2: 1.97 | SZK -2 (2007-01-30); UGE +2 (2007-01-30); XLPD -3 (2026-09-10) |
| TECH | Technology Select Sector Index | 1998-12-22 | XLK:adj_close | -3: 2.99, -2: 1.67, +2: 1.94, +3: 2.52 | REW -2 (2007-01-30); ROM +2 (2007-01-30); TECL +3 (2008-12-17); TECS -3 (2008-12-17) |
| UTIL | Utilities Select Sector Index | 1998-12-22 | XLU:adj_close | -2: 1.67, +2: 2.01, +3: 3.57 | SDP -2 (2007-01-30); UPW +2 (2007-01-30); UTSL +3 (2017-05-03) |
| SMH | VanEck Semiconductor ETF (SMH) | 2000-06-05 | SMH:adj_close | -3: 5.57, +2: 1.94, +3: 3.63 | SMHD -3 (2026-08-05); SMHU +3 (2026-08-05) |
| REIT | Real Estate Select Sector Index / Dow Jones U.S. Real Estate (IYR used: longer history) | 2000-06-19 | IYR:adj_close | -3: 4.18, -2: 1.67, +2: 1.91, +3: 2.53 | SRS -2 (2007-01-30); URE +2 (2007-01-30); DRN +3 (2009-07-16); DRV -3 (2009-07-16) |
| XBI | S&P Biotechnology Select Industry Index | 2006-02-06 | XBI:adj_close | -3: 6.35, +3: 2.79 | LABD -3 (2015-05-28); LABU +3 (2015-05-28) |
| AERO | Dow Jones U.S. Select Aerospace & Defense Index | 2006-05-05 | ITA:adj_close | +3: 1.92 | DFEN +3 (2017-05-03) |
| HOME | Dow Jones U.S. Select Home Construction Index | 2006-05-05 | ITB:adj_close | -3: 5.57, +3: 4.77 | CLAW -3 (inception ?, closed 2017-09); NAIL +3 (2015-08-19) |
| OGEP | S&P Oil & Gas Exploration & Production Select Industry Index | 2006-06-22 | XOP:adj_close | -3: 6.85, -2: 1.65, +2: 1.86, +3: 3.39 | DRIP -2 (2015-05-28); GUSH +2 (2015-05-28); OILD -3 (2021-11-08); OILU +3 (2021-11-12) |
| PHARMA | S&P Pharmaceuticals Select Industry Index | 2006-06-22 | XPH:adj_close | -2: 1.65, +3: 3.26 | PILS -2 (inception ?, closed 2017-04); PILL +3 (2017-11-15) |
| REGBANK | S&P Regional Banks Select Industry Index | 2006-06-22 | KRE:adj_close | -3: 5.57, +3: 3.68 | WDRW -3 (inception ?, closed 2020-04); DPST +3 (2015-08-19) |
| RETAIL | S&P Retail Select Industry Index | 2006-06-22 | XRT:adj_close | -3: 5.57, +3: 3.53 | RETS -3 (inception ?, closed 2012-09); RETL +3 (2010-07-14) |
| INTERNET | Dow Jones Internet Composite Index | 2006-06-23 | FDN:adj_close | -3: 4.59, +3: 2.40 | WEBL +3 (2019-11-07); WEBS -3 (2019-11-07) |
| NATGASEQ | Natural gas related equities (FCG as a stand-in) [stand-in proxy] | 2007-05-11 | FCG:adj_close | -3: 5.57, +3: 3.63 | GASL +3 (inception ?, closed 2020-04); GASX -3 (inception ?, closed 2020-04) |
| AGRI | Agribusiness (MOO as a stand-in) [stand-in proxy] | 2007-09-05 | MOO:adj_close | -3: 5.57, +3: 3.63 | COWL +3 (inception ?, closed 2012-09); COWS -3 (inception ?, closed 2012-09) |
| GDXJ | MVIS Global Junior Gold Miners Index | 2009-11-11 | GDXJ:adj_close | -3: 5.60, -2: 1.66, +2: 2.08, +3: 5.90 | JDST -2 (2013-10-03); JNUG +2 (2013-10-03) |
| SILMIN | Silver miners (SIL used as a stand-in) [stand-in proxy] | 2010-04-20 | SIL:adj_close | -2: 1.65, +2: 1.94 | DULL -2 (inception ?, closed 2017-09); SHNY +2 (inception ?, closed 2018-09) |
| URANIUM | Uranium industry (URA used as a stand-in) [stand-in proxy] | 2010-11-05 | URA:adj_close | +2: 1.94 | URAA +2 (2024-06-26) |
| CLOUD | ISE CTA Cloud Computing Index | 2011-07-06 | SKYY:adj_close | +2: 1.94 | CLDL +2 (2021-01-08, closed 2025-07-24); SKYU +2 (2021-01-19, closing) |
| BIGBANK | Solactive MicroSectors U.S. Big Banks (KBWB used as a stand-in) [stand-in proxy] | 2011-11-01 | KBWB:adj_close | -3: 5.57, +3: 3.63 | BNKD -3 (2025-02-19); BNKU +3 (2025-02-19) |
| ARKK | ARK Innovation ETF (ARKK) | 2014-10-31 | ARKK:adj_close | +2: 2.62 | TARK +2 (2022-05-02) |
| CYBER | Cyber security (HACK as a stand-in) [stand-in proxy] | 2014-11-12 | HACK:adj_close | -2: 1.65, +2: 1.94 | HAKD -2 (inception ?, closed 2017-04); HAKK +2 (inception ?, closed 2017-09); UCYB +2 (2021-01-19, closed 2026-10-12) |
| TRAVEL | Travel (JETS as a stand-in) [stand-in proxy] | 2015-04-30 | JETS:adj_close | -3: 5.57, +3: 3.63 | FLYD -3 (2022-06-24); FLYU +3 (2022-06-24) |
| ROBO | Indxx Global Robotics & AI Thematic (BOTZ) | 2016-09-13 | BOTZ:adj_close | +2: 1.90 | UBOT +2 (2018-04-19) |
| COMM | Communication Services Select Sector Index | 2018-06-19 | XLC:adj_close | -3: 5.57, -2: 1.65, +2: 1.97, +3: 3.63 | SCOM -3 (inception ?, closed 2020-03-27); UCOM +3 (inception ?, closed 2020-03-27); XCOM +2 (inception ?, closed 2020-10-01); YCOM -2 (inception ?, closed 2020-10-01); LTL +2 (2008-03-27); XLCD -3 (2026-09-10) |
| FANG | NYSE FANG+ Index (FNGS, the 1x ETN, as proxy) | 2019-11-13 | FNGS:adj_close | -3: 5.90, +2: 1.92, +3: 5.63 | FNGD -3 (2018-01-25); FNGO +2 (2018-08-06); FNGG +2 (2021-09-30); FNGU +3 (2025-02-19) |
| MAG7 | Magnificent Seven basket (MAGS as proxy) | 2023-04-11 | MAGS:adj_close | +2: 1.99 | MAGX +2 (2024-02-29); QQQU +2 (2024-03-07) |
| TSY20 | ICE U.S. Treasury 20+ Year Index | 2002-07-30 | TLT:adj_close | -3: 2.60, -2: 2.80, +2: 0.69, +3: 2.04 | TBT -2 (2008-05-01); TMF +3 (2009-04-16); TMV -3 (2009-04-16); UBT +2 (2010-01-19); TTT -3 (2012-03-27) |
| TSY710 | ICE U.S. Treasury 7-10 Year Index | 2002-07-30 | IEF:adj_close | -3: 3.51, -2: 2.86, +2: 0.76, +3: 0.66 | SYTL +2 (inception ?, closed 2015-10); PST -2 (2008-05-01); TYD +3 (2009-04-16); TYO -3 (2009-04-16); UST +2 (2010-01-19) |
| GOLD | Gold (Bloomberg Gold Subindex for UGL/GLL; GLD as the spot proxy) | 2004-11-18 | GLD:adj_close | -3: 8.72, -2: 2.99, +2: 1.98, +3: 12.78 | BARS -3 (inception ?, closed 2014-12); GLL -2 (2008-12-01); UGL +2 (2008-12-01); GLLD +3 (2023-02-21); DULL -3 (2023-02-24); UGLD +2 (2026-05-27) |

### AI-universe stocks with a leveraged single-stock fund

| stock | synthetic from | L: cost %/yr | funds (issuer; inception; closure) |
|---|---|---|---|
| AAOI | 2013-09-26 | -2: 9.54, +2: 8.50 | AAOX +2 (Tradr; 2026-03-23); AAOZ -2 (Tradr; 2026-07-14) |
| AAPL | 1980-12-12 | +2: 5.74 | AAPB +2 (GraniteShares; 2022-08-09); AAPU +2 (Direxion; 2022-08-09); AAPX +2 (Tuttle Capital Management; 2024-01-11) |
| ADBE | 1986-08-13 | +2: 9.23 | ADBG +2 (Leverage Shares; 2025-03-21); ADBU +2 (Direxion; 2026-03-25) |
| ALAB | 2024-03-20 | +2: 6.48 | LABX +2 (Tradr; 2025-08-11) |
| AMAT | 1980-03-17 | +2: 8.50 | AMA +2 (Defiance; 2026-04-30) |
| AMD | 1980-03-17 | -2: 10.56, +2: 7.93 | AMDL +2 (GraniteShares; 2024-03-04); AMDG +2 (Leverage Shares; 2025-01-24); AMUU +2 (Direxion; 2025-02-12); DAMD -2 (Defiance; 2025-11-13) |
| AMKR | 1998-05-01 | +2: 8.50 | AMKL +2 (Defiance; 2026-05-04) |
| AMZN | 1997-05-15 | -2: 9.54, +2: 5.56 | AMZU +2 (Direxion; 2022-09-07); AMZZ +2 (GraniteShares; 2024-03-04); AMZO -2 (Tradr; 2026-03-23) |
| ANET | 2014-06-06 | +2: 9.80 | ANEL +2 (Defiance; 2025-09-03) |
| APH | 1991-11-08 | +2: 8.50 | APHU +2 (Tuttle Capital Management; 2026-02-18) |
| APLD | 2022-04-13 | -2: 9.54, +2: 16.95 | APLX +2 (Tradr; 2025-09-08); APLZ -2 (Tradr; 2026-01-21) |
| APP | 2021-04-15 | +2: 8.34 | APPX +2 (Tradr; 2025-04-24) |
| ARM | 2023-09-14 | +2: 9.23 | ARMG +2 (Leverage Shares; 2025-01-14); ARMU +2 (Tuttle Capital Management; 2025-03-04, closed 2026-03-16) |
| ASML | 1995-03-15 | +2: 9.18 | ASMG +2 (Leverage Shares; 2025-01-14); ASMU +2 (Direxion; 2026-02-11) |
| AUR | 2021-05-10 | +2: 8.50 | AURU +2 (Tradr; 2025-10-07, closed 2026-02-19) |
| AVGO | 2009-08-06 | +2: 8.91 | AVGX +2 (Defiance; 2024-08-21); AVL +2 (Direxion; 2024-10-10); AVGG +2 (Leverage Shares; 2025-05-16); AVGU +2 (GraniteShares; 2025-07-15) |
| BABA | 2014-09-19 | +2: 4.68 | BABX +2 (GraniteShares; 2022-12-13); KBAB +2 (KraneShares; 2025-03-11, closed 2026-10-26); BABU +2 (Direxion; 2026-02-11) |
| BE | 2018-07-25 | -2: 9.54, +2: 9.10 | BEX +2 (Tradr; 2025-11-12); BEZ -2 (Tradr; 2026-02-10) |
| BIDU | 2005-08-05 | +2: 8.50 | KBDU +2 (KraneShares; 2025-11-19, closed 2026-10-26) |
| CEG | 2022-01-19 | +2: 7.00 | CEGX +2 (Tradr; 2025-07-10) |
| CIEN | 1997-02-07 | +2: 8.50 | CIEX +2 (Tradr; 2026-06-30) |
| CLS | 1998-06-30 | +2: 6.17 | CSEX +2 (Tradr; 2025-11-12) |
| COHR | 1987-10-02 | -2: 9.54, +2: 8.50 | COHX +2 (Tradr; 2026-02-18); COHQ -2 (Tradr; 2026-08-17) |
| CRDO | 2022-01-27 | +2: 8.40 | CRDU +2 (Tradr; 2025-09-15) |
| CRM | 2004-06-23 | +2: 9.76 | CRMG +2 (Leverage Shares; 2025-04-04) |
| CRWD | 2019-06-12 | +2: 13.51 | CRWL +2 (GraniteShares; 2024-11-11) |
| CRWV | 2025-03-28 | -2: 12.67, +2: 10.35 | CWVX +2 (Tradr; 2025-07-10); CRWU +2 (Tuttle Capital Management; 2025-07-25); CRWG +2 (Leverage Shares; 2025-08-11); CORD -2 (Tuttle Capital Management; 2025-09-26) |
| CSCO | 1990-02-16 | +2: 7.24 | CSCL +2 (Direxion; 2025-06-25) |
| DDOG | 2019-09-19 | +2: 8.50 | DOGD +2 (Tradr; 2025-08-11, closed 2026-04-20) |
| DELL | 2016-08-17 | +2: 5.91 | DLLL +2 (GraniteShares; 2025-02-13) |
| DOCN | 2021-03-24 | +2: 8.50 | OCNL +2 (Tuttle Capital Management; 2026-08-06) |
| GEV | 2024-03-27 | +2: 5.87 | GEVX +2 (Tradr; 2025-07-10) |
| GOOGL | 2004-08-19 | +2: 7.49 | GGLL +2 (Direxion; 2022-09-07); GOOX +2 (Tuttle Capital Management; 2024-01-11); GOU +2 (GraniteShares; 2025-12-02); GOOL +2 (Leverage Shares; 2026-07-02) |
| IBM | 1962-01-02 | +2: 8.50 | IBX +2 (Tradr; 2026-03-23) |
| INTC | 1980-03-17 | +2: 7.61 | INTW +2 (GraniteShares; 2025-02-13); LINT +2 (Direxion; 2025-11-19) |
| LITE | 2015-07-23 | -2: 9.54, +2: 8.50 | LITX +2 (Tradr; 2026-01-26); LITZ -2 (Tradr; 2026-04-22); LITU +2 (Tuttle Capital Management; 2026-05-21) |
| LRCX | 1984-05-04 | +2: 5.21 | LRCU +2 (Tradr; 2025-08-18) |
| MDB | 2017-10-19 | +2: 8.50 | MDBX +2 (Tradr; 2025-08-18, closed 2026-04-20) |
| META | 2012-05-18 | -2: 9.54, +2: 6.02 | FBL +2 (GraniteShares; 2022-12-13); METU +2 (Direxion; 2024-06-05); METQ -2 (Tradr; 2026-08-17) |
| MPWR | 2004-11-19 | +2: 8.50 | MPWX +2 (Tradr; 2026-04-24) |
| MRVL | 2000-06-30 | -2: 9.54, +2: 12.92 | MVLL +2 (GraniteShares; 2025-03-03); MRVU +2 (Direxion; 2026-02-11); MRVQ -2 (Tradr; 2026-12-01) |
| MSFT | 1986-03-13 | +2: 6.67 | MSFU +2 (Direxion; 2022-09-07); MSFX +2 (Tuttle Capital Management; 2024-01-11); MSFL +2 (GraniteShares; 2024-03-04) |
| MU | 1984-06-01 | -2: 9.54, +2: 11.32 | MUU +2 (Direxion; 2024-10-10); MULL +2 (GraniteShares; 2024-11-11); MUZ -2 (Defiance; 2026-06-08) |
| NBIS | 2024-10-21 | -2: 9.54, +2: 11.05 | NEBX +2 (Tradr; 2025-09-08); NBIL +2 (GraniteShares; 2025-10-07); NBIG +2 (Leverage Shares; 2025-10-27); NBIZ -2 (Tradr; 2026-01-21) |
| NET | 2019-09-13 | +2: 8.50 | NETX +2 (Tradr; 2025-10-07, closed 2026-02-19) |
| NOW | 2012-06-29 | +2: 10.38 | NOWL +2 (GraniteShares; 2025-07-15) |
| NTAP | 1995-11-21 | +2: 8.50 | NTAL +2 (GraniteShares; 2026-07-14) |
| NVDA | 1999-01-22 | -2: 7.02, +2: 9.29 | NVDL +2 (GraniteShares; 2022-12-13); NVD -2 (GraniteShares; 2023-08-21); NVDU +2 (Direxion; 2023-09-13); NVDQ -2 (Tuttle Capital Management; 2023-10-18); NVDX +2 (Tuttle Capital Management; 2023-10-18); NVDG +2 (Leverage Shares; 2024-12-13); NVDB +2 (ProShares; 2025-09-08) |
| NVTS | 2021-10-20 | +2: 15.69 | NVTX +2 (Tradr; 2025-09-08) |
| OKLO | 2021-07-08 | -2: 9.54, +2: 25.23 | OKLL +2 (Defiance; 2025-06-23); OKLS -2 (Defiance; 2025-11-25, closed 2026-08-27) |
| ORCL | 1986-03-12 | -2: 9.54, +2: 8.74 | ORCX +2 (Defiance; 2025-02-06); ORCU +2 (Direxion; 2025-11-19); ORCZ -2 (Tradr; 2026-07-14) |
| PANW | 2012-07-20 | +2: 7.07 | PALU +2 (Direxion; 2025-03-26) |
| PATH | 2021-04-21 | +2: 8.50 | PATX +2 (Tradr; 2026-01-12) |
| PLTR | 2020-09-30 | -2: 13.07, +2: 8.37 | PTIR +2 (GraniteShares; 2024-09-03); PLTU +2 (Direxion; 2024-12-11); PLTG +2 (Leverage Shares; 2025-04-25); PLTZ -2 (Defiance; 2025-06-05); PLTA +2 (ProShares; 2025-09-08) |
| PONY | 2024-11-27 | +2: 8.50 | PONX +2 (Tradr; 2025-09-08, closed 2026-10-19) |
| QCOM | 1991-12-13 | +2: 8.59 | QCML +2 (GraniteShares; 2025-02-13); QCMU +2 (Direxion; 2025-06-25) |
| RMBS | 1997-05-14 | +2: 8.50 | RMBX +2 (Tradr; 2026-06-30) |
| SITM | 2019-11-20 | +2: 8.50 | SITX +2 (Tradr; 2026-08-10) |
| SMCI | 2007-03-29 | -2: 31.24, +2: 29.45 | SMCX +2 (Defiance; 2024-08-21); SMCL +2 (GraniteShares; 2024-12-12); SMCZ -2 (Defiance; 2025-03-31) |
| SMR | 2022-03-01 | -2: 9.54, +2: 17.23 | SMU +2 (Tradr; 2025-07-10); SMUP +2 (Tuttle Capital Management; 2025-07-25); SMZ -2 (Tradr; 2026-02-10, closed 2026-10-19) |
| SNDK | 2025-02-13 | -2: 9.54, +2: 8.50 | SNXX +2 (Tradr; 2026-01-26); SNDU +2 (Tuttle Capital Management; 2026-03-12); SNDQ -2 (Tradr; 2026-04-22) |
| SNOW | 2020-09-16 | +2: 8.09 | SNOU +2 (Tuttle Capital Management; 2025-04-24) |
| SNPS | 1992-02-26 | +2: 8.50 | SNPX +2 (Tradr; 2025-11-12, closed 2026-04-20) |
| SOUN | 2022-04-28 | +2: 33.08 | SOUX +2 (Defiance; 2025-06-23) |
| STX | 2002-12-11 | +2: 8.50 | STXL +2 (Defiance; 2026-04-22); STXX +2 (Tradr; 2026-04-24) |
| TEM | 2024-06-14 | +2: 11.07 | TEMT +2 (Tradr; 2025-05-12) |
| TSEM | 1994-10-26 | +2: 8.50 | TSEU +2 (Tradr; 2026-06-30, closed 2026-10-19) |
| TSLA | 2010-06-29 | -2: 6.55, +2: 8.86 | TSLQ -2 (Tradr; 2022-07-14); TSLL +2 (Direxion; 2022-08-09); TSDD -2 (GraniteShares; 2023-08-21); TSLR +2 (GraniteShares; 2023-08-21); TSLT +2 (Tuttle Capital Management; 2023-10-18); TSLZ -2 (Tuttle Capital Management; 2023-10-18); TSLG +2 (Leverage Shares; 2024-12-13); TSLI +2 (ProShares; 2025-09-08) |
| TSM | 1997-10-09 | -2: 9.54, +2: 9.37 | TSMX +2 (Direxion; 2024-10-03); TSMU +2 (GraniteShares; 2024-11-11); TSMG +2 (Leverage Shares; 2025-01-14); STSM -2 (Defiance; 2025-11-18, closed 2026-11-16) |
| UPST | 2020-12-16 | +2: 12.44 | UPSX +2 (Tradr; 2025-06-09) |
| VRT | 2018-08-02 | +2: 10.40 | VRTL +2 (GraniteShares; 2025-03-25) |
| VST | 2016-10-05 | +2: 13.47 | VSTL +2 (Defiance; 2025-07-21) |
| WDC | 1978-10-31 | +2: 8.50 | WDCX +2 (Tradr; 2026-01-26) |

AI-universe names without a leveraged fund (61; +2 only, at the cell cost 8.50%/yr): ACMR (2017-11-02), AEHR (1997-08-15), AI (2020-12-09), AMBA (2012-10-10), ASX (2000-10-02), BBAI (2021-04-05), CAMT (2000-07-28), CDNS (1987-06-10), CEVA (2002-11-01), CRNC (2019-09-16), DLR (2004-10-29), DT (2019-08-01), EME (1995-01-10), ENTG (2000-07-11), EQIX (2000-08-11), ESTC (2018-10-05), ETN (1972-06-01), FIX (1997-06-27), FLEX (1994-03-18), FN (2010-06-25), FORM (2003-06-12), GFS (2021-10-28), GLW (1981-12-31), GTLB (2021-10-14), HIMX (2006-03-31), HPE (2015-10-19), ICHR (2016-12-09), INOD (1993-08-10), INTU (1993-03-12), JBL (1993-05-03), KEYS (2014-10-20), KLAC (1980-10-08), KLIC (1973-02-21), LSCC (1989-11-09), MBLY (2022-10-26), MKSI (1999-03-30), MOD (1982-09-20), MTSI (2012-03-15), NRG (2003-12-02), NVMI (2000-04-11), NVT (2018-04-24), ONTO (2019-10-28), PDFS (2001-07-31), PLAB (1987-03-10), POWL (1980-03-17), PWR (1998-02-12), RXRX (2021-04-16), S (2021-06-30), SDGR (2020-02-06), SERV (2024-03-08), SIMO (2005-06-30), SMTC (1980-03-17), STRL (1991-07-12), SYM (2021-03-09), TER (1973-02-21), TLN (2023-06-02), UCTT (2004-03-25), VECO (1994-11-29), WDAY (2012-10-12), WRD (2024-10-25), ZS (2018-03-16)

- 52 synthetic series on 43 underlyings start after DEV_END (stocks listed after 2018 and FANG, MAG7
  and the like); they have no DEV history.
- Stocks listed before 1986 start at Yahoo's first bar (e.g. IBM 1962, AMD 1980). SPX starts in 1954 because the
  T-bill series starts on 1954-01-04.

## 4. Daily bars

- Source: Yahoo Finance through yfinance (auto_adjust=False, actions=True), downloaded 2026-12-17 and 2026-12-18
  (UTC) in batches with pauses, outside the production Yahoo windows. AI-universe stocks come from Yahoo from their
  first date (data/raw/opthist/prices was not needed). Depending on the batch, files end 2026-12-16 or 2026-12-17.
- Saved: 544 symbols. Missing: 74 (35 index symbols Yahoo does not carry:
  ^DJINET, ^DJITR, ^DJUSBM, ^DJUSCY, ^DJUSEN, ^DJUSHB, ^DJUSHC, ^DJUSIN, ^DJUSNC, ^DJUSRE, ^DJUSSC, ^DJUSTC, ^DJUSTL, ^DJUSUT, ^GDM, ^IXT, ^SML, ^SP400TR, ^SP500-10, ^SP500-15, ^SP500-20, ^SP500-25, ^SP500-30, ^SP500-35, ^SP500-40, ^SP500-45, ^SP500-50, ^SP500-55, ^SPSIBI, ^SPSIOP, ^SPSIPH, ^SPSIRBK, ^SPSIRE, ^XLK, ^XNDX; 37 closed funds; HDLB, SMHB: no history yet). Every miss is in
  `letf_download.json` with the reason.
- Prices: open/high/low/close are split-adjusted as of the download, not dividend-adjusted; adj_close is split-
  and dividend-adjusted; dividend is the cash amount on its ex-date; split is the ratio on its ex-date (0.1 for a
  1-for-10 reverse split).
- Split QA (`letf_splits_summary.json`): 280 funds checked, 160 with
  splits, 464 split events (315 reverse). On split days, close-to-close
  returns show 1 spurious jump of 50% or more (SMUP 2026-01-26: Yahoo recorded a 1-for-10
  split while the prices on both sides were already on the same basis; repaired in `BAR_REPAIRS`). Of the
  145 ProShares split notices read, 86 matched a Yahoo split event, with
  0 ratio mismatches, and no fund has a notice without a Yahoo split.
  adj_close is consistent with close, dividend and split for every fund
  (0 inconsistencies).
- Other bar issues (`letf_bar_issues.csv`). `load_bars` applies the repairs (`repair=False` returns the raw file):

| fund | date | kind | close-to-close | L x r_u | handling |
|---|---|---|---|---|---|
| AIQD | 2026-11-23 | unverified_jump (no underlying) | -35.5% |  | left as is; flagged |
| BERZ | 2025-04-09 | unverified_jump (no underlying) | -44.3% |  | left as is; flagged |
| DFEN | 2024-06-03 | bad_print | -64.4% | 1.2% | bad_print x1 |
| DRIP | 2020-03-16 | unexplained_level_shift | -29.7% | 16.9% | left as is; flagged |
| FBL | 2023-12-27 | unexplained_level_shift | -33.4% | 1.3% | missed_distribution x0.6574 |
| JNUG | 2020-03-12 | off_nav_close_reversed | -61.6% | -78.8% | left as is; flagged |
| LITZ | 2026-12-11 | unexplained_level_shift | -85.9% | -8.0% | left as is; flagged |
| LRCU | 2026-12-14 | unexplained_level_shift | -52.0% | -8.4% | left as is; flagged |
| NAIL | 2020-03-16 | off_nav_close_reversed | -19.5% | -60.6% | left as is; flagged |
| SDP | 2008-12-23 | unexplained_level_shift | -36.4% | 2.3% | missed_distribution x0.6219 |
| SIJ | 2008-12-23 | unexplained_level_shift | -43.3% | 0.6% | missed_distribution x0.5634 |
| SMCX | 2024-08-22 | unexplained_level_shift | 68.1% | -6.1% | left as is; flagged |
| SMN | 2008-12-23 | unexplained_level_shift | -38.0% | 0.7% | missed_distribution x0.6154 |
| SMUP | 2026-01-26 | split_mismatch | -91.4% | -13.9% | level_shift x0.1 |
| SPCL | 2026-06-12 | unverified_jump (no underlying) | 56.6% |  | left as is; flagged |
| SSG | 2008-12-23 | unexplained_level_shift | -30.8% | 5.6% | missed_distribution x0.6554 |
| TSXD | 2026-11-23 | unverified_jump (no underlying) | -34.1% |  | left as is; flagged |

## 5. Synthetic daily-reset series

### Formula

For session t with underlying total return r_u(t), T-bill rate rf(t) and accrual d(t):

    r_fund(t) = L * r_u(t) - ((L - 1) * rf(t) + c) * d(t)

- Long fund (L > 1): it holds its net assets and borrows (L - 1) of them through swaps or futures, paying the
  financing rate on the borrowed part; c is the expense ratio plus the swap spread over the T-bill rate.
- Inverse fund (L < 0): it keeps its net assets in cash or T-bills (earning rf) and is short |L| x NAV of total-
  return swaps, whose financing leg it receives (another |L| rf). So it earns (1 + |L|) rf = -(L - 1) rf before
  costs: the same formula with L < 0. c is then the expense ratio plus the spread charged on the short swaps.
  On actual inverse funds the fitted rate coefficients sit near -(L - 1) (table below), which validates the sign
  of the interest credit; its size is less certain (on issuer NAV about 0.7 (L - 1): section 15, R9).
- Zero floor: if 1 + L r_u(t) <= 0 (or 1 + r_fund(t) <= 0), the fund is worth 0 from that day on (`wiped`).
  In DEV, 6 synthetic series are wiped out: AAPL_L+2 2000-09-29, AMD_L-2 2016-04-22, COHR_L-2 2000-03-02, RMBS_L+2 2011-11-16, PWR_L+2 2002-07-02, STRL_L+2 1997-07-02. These are synthetic single-stock 2x series
  (STRL's 1997 day is a thin early print, an artifact). No index or sector series is wiped in DEV.
- OHLC: open(t) = close_f(t-1) x (1 + L (open_u(t)/close_u(t-1) - 1) - k(t)), k(t) = ((L-1) rf(t) + c) d(t) the
  day's carry; high and low the same with high_u and low_u for L > 0, and swapped (low_u gives the high) for
  L < 0. `breach_intraday` flags a day whose low touches zero while the close survives. The underlying's high and
  low are first cleaned of 1x-proxy dislocations (`clean_intraday`; section 15, R1): 4 DEV days remain flagged,
  all single-stock (CIEN 1998-08-21, EQIX 2001-04-06, INOD 2005-01-05, SMCI 2018-10-04).
- Each file holds date, open, high, low, close (launched at 100), ret, r_u, xo/xh/xl (the underlying's open, high
  and low relative to its previous close), rf, d, k, wiped, breach_intraday, r_u_src and cost.

### Accrual: ACT/360, booked forward

d(t) = calendar days from session t to the next session, over 360, at rf(t): a Friday carries three days, the
session before a holiday carries the holiday. This is how the funds book it. On 18 broad-index funds, a regression of
r_actual - L r_u on -rf d (with an intercept for c) estimates the rate multiplier m, which the formula sets to
L - 1. Forward timing recovers m near L - 1 for the 3x and inverse funds, where backward timing falls short, and
forward timing has the lower error for 18 of 18 funds (close-based, sessions through 2026-11-27; standard errors about 0.3-0.6; on issuer NAV the multipliers are lower, about 0.7 (L - 1): section 15, R9):

| fund | L | rate multiplier m: expected L - 1 | m, backward timing | m, forward timing (se) | MSE x1e6 backward | MSE x1e6 forward | sessions |
|---|---|---|---|---|---|---|---|
| SSO | +2 | +1 | +0.76 | +0.77 (0.37) | 5.628 | 5.600 | 5141 |
| UPRO | +3 | +2 | +1.13 | +1.80 (0.35) | 4.049 | 3.974 | 4383 |
| SPXL | +3 | +2 | +1.17 | +1.96 (0.43) | 6.132 | 6.043 | 4540 |
| SDS | -2 | -3 | -2.37 | -2.60 (0.35) | 5.170 | 5.132 | 5126 |
| SPXU | -3 | -4 | -2.58 | -3.50 (0.40) | 5.210 | 5.116 | 4383 |
| SPXS | -3 | -4 | -2.49 | -4.00 (0.42) | 5.994 | 5.887 | 4532 |
| QLD | +2 | +1 | +0.95 | +0.71 (0.41) | 6.975 | 6.956 | 5141 |
| TQQQ | +3 | +2 | +1.19 | +1.71 (0.39) | 5.036 | 4.947 | 4224 |
| QID | -2 | -3 | -2.34 | -2.37 (0.42) | 7.293 | 7.270 | 5126 |
| SQQQ | -3 | -4 | -2.30 | -3.37 (0.43) | 5.849 | 5.755 | 4224 |
| DDM | +2 | +1 | +0.72 | +0.67 (0.35) | 5.090 | 5.084 | 5138 |
| UDOW | +3 | +2 | +1.13 | +1.84 (0.32) | 3.399 | 3.351 | 4223 |
| DXD | -2 | -3 | -2.10 | -2.41 (0.34) | 4.845 | 4.836 | 5126 |
| SDOW | -3 | -4 | -2.37 | -3.48 (0.32) | 3.363 | 3.289 | 4224 |
| UWM | +2 | +1 | +0.88 | +1.16 (0.51) | 9.829 | 9.787 | 4990 |
| TNA | +3 | +2 | +0.87 | +1.74 (0.64) | 13.484 | 13.325 | 4528 |
| TWM | -2 | -3 | -2.33 | -2.50 (0.50) | 9.327 | 9.286 | 4987 |
| TZA | -3 | -4 | -2.73 | -4.25 (0.58) | 11.295 | 11.176 | 4529 |

### Total-return basis

- The funds' swaps are on total-return indices, so r_u is a total return. Measured on all 259 tracked
  funds, the TR basis gives a lower daily RMS for 142 funds (median RMS
  0.424% TR vs 0.429% price), more stable yearly costs
  (90 of 140), and positive costs for long and inverse funds
  alike (median fitted c: TR long 6.41%, inverse 4.20%;
  price long 4.96%, inverse 8.27%: on a price basis
  the missing dividends move into c with opposite signs). Total return is therefore the default.
- Which TR series: ^SP500TR for SPX (from 1988-01-05) and ^RUTTR for RUT (from 1995-06-02), each repaired on the
  days Yahoo's TR level is stale or broken (2 and 32 days, rebuilt from the price index plus a local dividend
  fill); for NDX, DJI and MID the price index plus the trailing 252-session distribution yield of QQQ, DIA and MDY
  ("price+yield"); elsewhere the 1x ETF's adj_close. Before a TR series exists, the price index plus a constant
  daily dividend fill (the coverage table gives each fill and the window it was measured on).
- Why price+yield for NDX, DJI and MID: against issuer NAVs (section 7) it tracks far better than the 1x ETF's
  adj_close, because the ETF's adj_close books distributions in lumps and carries the ETF's own fee. The trailing
  and centred windows gave the same RMS, so the trailing (point-in-time) one is used.
- Known gap: QQQ paid no regular distribution before 2004, so NDX's fill before then is zero and the synthetic
  NDX series before 2004 omits the index's small dividend yield.

## 6. The cost c

### Per fund

c is fitted on each actual fund: resid0(t) = r_actual(t) - [L r_u(t) - (L - 1) rf(t) d(t)], and
c_fit = -mean(resid0) / mean(d) on days with |resid0 - median| < 5% (least squares on the daily intercept per
unit of accrual). Its standard error is Newey-West (Bartlett, 5 lags) over sqrt(n), divided by mean(d): the
kernel absorbs the next-day reversal of closing-price noise. Fits are reported on the whole overlap through 2026-11-27 (`c_fit`), on
DEV dates (`c_fit_dev`), after a leverage change or index switch, and by year (`letf_tracking.csv`).

Close-based costs are noisy: the median standard error of c_fit is a_broad 0.46%, a_broad_other 2.34%, b_sector 1.96%, c_single 2.10%, d_gold 0.64%, d_treasury 0.44%. A ProShares fund's issuer NAV
removes the closing-price noise (section 7), so for those 24 funds the NAV-based fit is used. On the 20 index funds
among them, the close-based DEV fit is on average 0.25%/yr above the NAV-based one (median
0.31%; higher for 17 of 20), within the close-based standard errors; close-based
costs of other issuers' funds may carry the same small upward bias.

### Per synthetic pair (`letf_costs.csv`)

The rule (`default_costs`), stated before looking at any performance:

1. Own estimate: the usable funds on the pair (status ok, proxy not a stand-in, R^2 >= 0.9; ProShares sector
   funds that followed Dow Jones U.S. indices until 2023-03-17, TECL/TECS (Russell 1000 Technology until
   2012-06-28) and DRN/DRV (MSCI real estate indices until 2022-02-25) count with their fit after the switch
   only (`BENCH_SWITCH`); a fund
   whose leverage changed counts once per leverage era). Their DEV fits if any has >= 250 DEV sessions, else their
   fits through 2026-11-27 (>= 250 sessions), combined as a random-effects mean with weights 1/(tau^2 + se_i^2).
2. Prior: leaving the pair's own funds out, the median of the cell (family index / sector / single / treasury /
   gold, sign, |L|) when it has >= 3 funds (DEV fits when >= 3 have one), else of the family and sign, else of the
   sign.
3. Shrinkage (empirical Bayes with a heavy-tailed prior; `shrink_t`): the pair's true cost theta has a Student-t
   prior with 3 degrees of freedom, centered on the prior and with scale tau, and its own estimate is
   own ~ N(theta, se_own^2). The cost used is the posterior mean E[theta | own], integrated numerically. A precise
   own estimate keeps its value even far from its cell (heavy tails), a noisy one moves to the cell, and
   w = (cost - prior) / (own - prior) is the share of its own estimate a pair keeps. tau is the maximum-likelihood
   scale of the same model, own_i - center_i = theta_i + e_i with theta_i ~ t3(0, tau) and e_i ~ N(0, se_i^2),
   over the funds of each cell with >= 8 funds (leave-one-out cell medians as centers), else of the family, else
   pooled, floored at 0.25%/yr: cell index/+1/2 0.25%; cell index/+1/3 0.38%; cell index/-1/3 1.37%; cell sector/+1/2 0.25%; cell sector/+1/3 1.83%; cell sector/-1/2 0.25%; cell sector/-1/3 2.08%; cell single/+1/2 2.53%; cell single/-1/2 4.81%; family index 0.60%; pooled 1.42%. A t3 scale is not a standard deviation (the t3 SD is 1.73 tau).
4. A pair with no usable fund of its own (the history before any fund, stand-in proxies, the AI-universe names
   without a fund) takes the prior: cell index/+1/2: 2 pairs at 1.37%; cell index/-1/2: 1 pair at 1.05%; cell sector/+1/2: 5 pairs at 1.94%; cell sector/+1/3: 10 pairs at 3.63%; cell sector/-1/2: 5 pairs at 1.65%; cell sector/-1/3: 15 pairs at 5.57%; cell single/+1/2: 86 pairs at 8.50%; cell single/-1/2: 15 pairs at 9.54%; family+sign treasury/+1/3: 1 pair at 0.66%.

Result: 156 pairs have funds of their own; 37 keep at least 90% of their own estimate (NAV fits, long liquid
histories) and 61 keep less than half (a few hundred thin closes). By family:

| family | pairs | pairs with own funds | median cost | range |
|---|---|---|---|---|
| gold | 4 | 4 | 5.86% | 1.98% to 12.78% |
| index | 28 | 25 | 1.36% | 0.38% to 4.01% |
| sector | 101 | 66 | 2.73% | 1.28% to 6.85% |
| single | 155 | 54 | 8.50% | 4.68% to 33.08% |
| treasury | 8 | 7 | 2.32% | 0.66% to 3.51% |

Main pairs:

| pair | cost %/yr | own funds (k) | own estimate +- se | prior (scope) | tau | w |
|---|---|---|---|---|---|---|
| SPX_L-3 | 1.66 | 2 | 1.61% +- 0.32% | 2.52% (cell index/-1/3) | 1.37% | 0.94 |
| SPX_L-2 | 0.38 | 1 | 0.37% +- 0.08% | 1.09% (cell index/-1/2) | 0.60% | 0.98 |
| SPX_L+2 | 1.54 | 2 | 1.56% +- 0.06% | 1.17% (cell index/+1/2) | 0.25% | 0.96 |
| SPX_L+3 | 1.80 | 2 | 1.83% +- 0.15% | 1.58% (cell index/+1/3) | 0.38% | 0.86 |
| NDX_L-3 | 1.21 | 1 | 1.16% +- 0.23% | 2.69% (cell index/-1/3) | 1.37% | 0.97 |
| NDX_L-2 | 1.08 | 1 | 1.09% +- 0.13% | 1.00% (cell index/-1/2) | 0.60% | 0.94 |
| NDX_L+2 | 1.36 | 1 | 1.38% +- 0.11% | 1.27% (cell index/+1/2) | 0.25% | 0.82 |
| NDX_L+3 | 1.58 | 1 | 1.58% +- 0.21% | 1.58% (cell index/+1/3) | 0.38% | 0.74 |
| DJI_L-3 | 1.16 | 1 | 1.08% +- 0.34% | 2.69% (cell index/-1/3) | 1.37% | 0.95 |
| DJI_L-2 | 1.01 | 1 | 1.00% +- 0.21% | 1.09% (cell index/-1/2) | 0.60% | 0.87 |
| DJI_L+2 | 1.33 | 1 | 1.37% +- 0.19% | 1.27% (cell index/+1/2) | 0.25% | 0.63 |
| DJI_L+3 | 1.58 | 1 | 1.58% +- 0.33% | 1.58% (cell index/+1/3) | 0.38% | 0.57 |
| RUT_L-3 | 4.01 | 2 | 4.11% +- 0.35% | 1.16% (cell index/-1/3) | 1.37% | 0.97 |
| RUT_L-2 | 2.35 | 1 | 2.37% +- 0.11% | 1.00% (cell index/-1/2) | 0.60% | 0.98 |
| RUT_L+2 | 1.04 | 1 | 1.01% +- 0.08% | 1.37% (cell index/+1/2) | 0.25% | 0.92 |
| RUT_L+3 | 1.20 | 2 | 1.12% +- 0.18% | 1.58% (cell index/+1/3) | 0.38% | 0.83 |
| MID_L-3 | 2.51 | 1 | 2.52% +- 0.18% | 2.02% (cell index/-1/3) | 1.37% | 0.98 |
| MID_L-2 | 1.60 | 1 | 1.63% +- 0.14% | 1.00% (cell index/-1/2) | 0.60% | 0.95 |
| MID_L+2 | 1.20 | 1 | 1.17% +- 0.11% | 1.37% (cell index/+1/2) | 0.25% | 0.82 |
| MID_L+3 | 1.14 | 2 | 1.06% +- 0.18% | 1.58% (cell index/+1/3) | 0.38% | 0.84 |
| SOX_L-3 | 4.75 | 1 | 4.52% +- 0.73% | 6.61% (cell sector/-1/3) | 2.08% | 0.89 |
| SOX_L+3 | 1.28 | 1 | 1.07% +- 0.59% | 3.82% (cell sector/+1/3) | 1.83% | 0.92 |
| TECH_L-3 | 2.99 | 1 | 2.79% +- 0.60% | 6.61% (cell sector/-1/3) | 2.08% | 0.95 |
| TECH_L-2 | 1.67 | 1 | 1.99% +- 0.92% | 1.63% (cell sector/-1/2) | 0.25% | 0.12 |
| TECH_L+2 | 1.94 | 1 | 1.92% +- 0.44% | 1.94% (cell sector/+1/2) | 0.25% | 0.31 |
| TECH_L+3 | 2.52 | 1 | 2.39% +- 0.54% | 3.82% (cell sector/+1/3) | 1.83% | 0.91 |
| FIN_L-3 | 5.71 | 1 | 8.19% +- 3.63% | 4.52% (cell sector/-1/3) | 2.08% | 0.32 |
| FIN_L-2 | 1.65 | 1 | 1.57% +- 0.53% | 1.68% (cell sector/-1/2) | 0.25% | 0.25 |
| FIN_L+2 | 1.91 | 1 | 1.80% +- 0.53% | 1.94% (cell sector/+1/2) | 0.25% | 0.25 |
| FIN_L+3 | 2.73 | 1 | 0.22% +- 3.42% | 3.82% (cell sector/+1/3) | 1.83% | 0.30 |
| ENERGY_L-3 | 2.57 | 1 | 1.39% +- 1.52% | 6.61% (cell sector/-1/3) | 2.08% | 0.77 |
| ENERGY_L-2 | 1.56 | 2 | 1.33% +- 0.35% | 1.72% (cell sector/-1/2) | 0.25% | 0.41 |
| ENERGY_L+2 | 1.88 | 2 | 1.79% +- 0.33% | 1.94% (cell sector/+1/2) | 0.25% | 0.41 |
| ENERGY_L+3 | 3.71 | 1 | 4.14% +- 1.54% | 3.06% (cell sector/+1/3) | 1.83% | 0.60 |
| HEALTH_L-3 | 5.57 | 0 | none | 5.57% (cell sector/-1/3) | 2.08% | 0.00 |
| HEALTH_L-2 | 1.64 | 1 | 1.72% +- 0.88% | 1.63% (cell sector/-1/2) | 0.25% | 0.13 |
| HEALTH_L+2 | 1.90 | 1 | 1.74% +- 0.61% | 1.94% (cell sector/+1/2) | 0.25% | 0.21 |
| HEALTH_L+3 | 3.01 | 1 | 2.50% +- 1.50% | 3.82% (cell sector/+1/3) | 1.83% | 0.61 |
| XBI_L-3 | 6.35 | 1 | 7.30% +- 1.62% | 4.52% (cell sector/-1/3) | 2.08% | 0.66 |
| XBI_L+3 | 2.79 | 1 | 2.09% +- 1.59% | 3.82% (cell sector/+1/3) | 1.83% | 0.60 |
| REIT_L-3 | 4.18 | 1 | 2.76% +- 2.36% | 5.57% (cell sector/-1/3) | 2.08% | 0.49 |
| REIT_L-2 | 1.67 | 1 | 1.65% +- 1.60% | 1.67% (cell sector/-1/2) | 0.25% | 0.05 |
| REIT_L+2 | 1.91 | 1 | 1.35% +- 1.62% | 1.94% (cell sector/+1/2) | 0.25% | 0.05 |
| REIT_L+3 | 2.53 | 1 | 1.16% +- 2.32% | 3.63% (cell sector/+1/3) | 1.83% | 0.45 |
| TSY20_L-3 | 2.60 | 2 | 2.57% +- 0.41% | 2.86% (family+sign treasury/-1/3) | 1.42% | 0.91 |
| TSY20_L-2 | 2.80 | 1 | 2.78% +- 0.41% | 2.94% (family+sign treasury/-1/2) | 1.42% | 0.91 |
| TSY20_L+2 | 0.69 | 1 | 0.53% +- 0.54% | 1.72% (sign treasury/+1/2) | 1.42% | 0.87 |
| TSY20_L+3 | 2.04 | 1 | 2.15% +- 0.65% | 1.58% (sign treasury/+1/3) | 1.42% | 0.81 |
| GOLD_L-3 | 8.72 | 1 | 9.15% +- 0.86% | 2.79% (sign gold/-1/3) | 1.42% | 0.93 |
| GOLD_L-2 | 2.99 | 1 | 3.01% +- 0.45% | 2.78% (sign gold/-1/2) | 1.42% | 0.89 |
| GOLD_L+2 | 1.98 | 1 | 2.01% +- 0.33% | 1.58% (sign gold/+1/2) | 1.42% | 0.94 |
| GOLD_L+3 | 12.78 | 1 | 12.92% +- 0.64% | 1.58% (sign gold/+1/3) | 1.42% | 0.99 |

The fits the rule shrinks most (a short or noisy own estimate pulled to its cell):

| pair | own funds | own estimate +- se | prior | w | cost used %/yr |
|---|---|---|---|---|---|
| PHARMA_L+3 | PILL | -30.11% +- 22.98% | 3.82% | 0.02 | 3.26 |
| HOME_L+3 | NAIL | 20.72% +- 8.94% | 3.06% | 0.10 | 4.77 |
| FANG_L+3 | FNGU | 13.77% +- 5.43% | 3.63% | 0.20 | 5.63 |
| REGBANK_L+3 | DPST | 9.02% +- 7.54% | 3.06% | 0.10 | 3.68 |
| ROBO_L+2 | UBOT | -2.92% +- 4.23% | 1.94% | 0.01 | 1.90 |
| UTIL_L+3 | UTSL | 7.50% +- 7.01% | 3.06% | 0.11 | 3.57 |
| INDU_L+3 | DUSL | 6.29% +- 5.88% | 3.06% | 0.15 | 3.54 |
| ARKK_L+2 | TARK | 5.43% +- 1.12% | 1.93% | 0.20 | 2.62 |
| SML_L+2 | SAA | -1.45% +- 2.20% | 1.37% | 0.03 | 1.29 |
| GDXJ_L+2 | JNUG | 4.54% +- 1.56% | 1.93% | 0.06 | 2.08 |
| GDM_L-3 | DUST (to 2020-03-17);GDXD | 3.71% +- 3.60% | 6.61% | 0.32 | 5.68 |
| RETAIL_L+3 | RETL | 0.90% +- 7.66% | 3.82% | 0.10 | 3.53 |

- Where a cell's tau sits at the 0.25%/yr floor (index +2, sector +2 and -2), a fund whose cost differs from its
  cell for a structural reason is pulled in unless its fit is very precise: own -> used, ARKK_L+2 5.43% +- 1.12% -> 2.62%; GDXJ_L+2 4.54% +- 1.56% -> 2.08%; GDM_L+2 4.00% +- 1.09% -> 2.17%. The 2x ARKK
  fund and the 2x gold-miner funds plausibly pay more for their swaps than broad sector funds, so the used cost may
  be low for those pairs; `c_own` and `se_own` stay in the CSV for a sensitivity run with
  `load_synth(..., cost=...)`.
- Sensitivity (`cost_normal_prior`): with a normal prior instead (w = tau^2 / (tau^2 + se_own^2), tau by normal
  maximum likelihood: cell index/+1/2 0.25%; cell index/+1/3 0.46%; cell index/-1/3 1.56%; cell sector/+1/2 0.25%; cell sector/+1/3 2.29%; cell sector/-1/2 0.25%; cell sector/-1/3 2.61%; cell single/+1/2 5.46%; cell single/-1/2 8.04%; family index 0.90%; pooled 3.48%) the cost changes by 0.23%/yr at most (GOLD_L+3; median 0.014%) on the main pairs of the table above, and 4.47%/yr at most over all pairs (SOUN_L+2; single-stock pairs move most).

- Single-stock funds: the cell single/+1/2 median is 8.50%/yr. With (L - 1) rf (about 4%/yr in 2022-26) on top,
  the total carry against twice the stock is in line with the 12.8%/yr median carry measured on 69 actual 2x
  funds in the levered study [LEARNED 1.9], [LEARNED 3.6]. These costs come from 2022-26 data only (semi-clean
  window); every pre-2022 single-stock history uses them.
- The 3x gold ETNs (GLLD, DULL) track a futures index, so against GLD they carry the futures roll on top of
  fees: their costs (GOLD_L+3 12.78%/yr and GOLD_L-3 8.72%/yr) are structural, precisely
  measured, and kept.
- `load_synth(..., cost=x)` re-prices any series at another annual cost, for sensitivity tests.

## 7. How well the synthetic series track the actual funds

### Against closing prices (`letf_tracking.csv`; all 259 funds with Yahoo bars and a proxy)

Error = r_actual - r_synth per session; slope and R^2 of r_actual on L r_u; c_fit as above. The OHL columns
compare synthetic and actual open, high and low relative to the previous close.

| group | funds | median RMS | median RMS (days within 5%) | worst RMS (fund) | median slope | median R^2 | median c_fit | RMS open / high / low (medians) | share of days with error > 1% |
|---|---|---|---|---|---|---|---|---|---|
| a. broad indices (SPX, NDX, DJI, RUT, MID) | 26 | 0.268% | 0.255% | 0.512% (SMDD) | 0.982 | 0.992 | 1.90% | 0.244% / 0.363% / 0.366% | 1.41% |
| a. other broad (SML, equal weight, high beta, Nasdaq mega) | 9 | 0.943% | 0.791% | 1.482% (HIBL) | 0.969 | 0.932 | 0.85% | 1.313% / 1.360% / 1.240% | 11.62% |
| b. sectors and industries | 81 | 0.832% | 0.649% | 3.875% (SMHD) | 0.981 | 0.980 | 2.99% | 1.100% / 1.032% / 0.963% | 11.54% |
| c. single-stock 2x | 129 | 0.339% | 0.328% | 6.096% (LITZ) | 0.998 | 0.998 | 8.65% | 0.804% / 0.573% / 0.565% | 1.94% |
| d. gold | 5 | 0.203% | 0.203% | 0.612% (UGLD) | 0.999 | 0.994 | 5.53% | 0.483% / 0.536% / 0.591% | 0.42% |
| d. Treasuries | 9 | 0.278% | 0.226% | 0.636% (TYD) | 0.979 | 0.979 | 2.19% | 0.278% / 0.359% / 0.447% | 1.44% |

- 14 funds are not tracked: ARMU, KBAB, KBDU, OKLS, SMZ, STSM, AURU, DOGD, MDBX, MRVQ, NETX, PONX, SNPX, TSEU (no Yahoo bars: closed).
- Sector, industry and "other broad" funds track worse mainly because their proxies are 1x ETFs or stand-ins
  rather than the funds' own indices, and because many of them trade thinly (stale closes). The worst single
  fund, LITZ, has an unexplained -86% level shift on 2026-12-11 (LIVE window, flagged, not repaired); SMHD's
  closes are often stale (thin trading).
- Yahoo's index opens equal the previous close on most sessions through 1999 (^NDX), 2004 (^SOX), 2005 (^GSPC),
  2006 (^RUT) and 2011 (^MID), and ^MID's bars are flat (open = high = low = close) through 1990: synthetic opens
  in those years carry no information, and highs and lows of index series are only as good as Yahoo's. The OHL
  RMS columns compare sessions where both the fund and its proxy have the field.

### Against issuer NAV (`letf_tracking_nav.csv`, ProShares, from each fund's inception)

| fund | L | sessions | RMS vs NAV | slope | R^2 | days > 1% | RMS vs close | c (NAV, DEV) +- se | c (close, DEV) +- se |
|---|---|---|---|---|---|---|---|---|---|
| TQQQ | +3 | 4240 | 0.041% | 0.9995 | 0.9999 | 0 | 0.223% | 1.58% +- 0.21% | 2.00% +- 0.46% |
| SQQQ | -3 | 4240 | 0.049% | 0.9997 | 0.9998 | 0 | 0.240% | 1.16% +- 0.23% | 1.51% +- 0.50% |
| UPRO | +3 | 4399 | 0.057% | 0.9999 | 0.9997 | 2 | 0.199% | 1.89% +- 0.09% | 2.08% +- 0.45% |
| SPXU | -3 | 4399 | 0.063% | 1.0003 | 0.9996 | 2 | 0.226% | 0.59% +- 0.12% | 0.81% +- 0.46% |
| QLD | +2 | 5157 | 0.029% | 0.9985 | 0.9999 | 0 | 0.263% | 1.38% +- 0.11% | 1.93% +- 0.60% |
| SSO | +2 | 5157 | 0.035% | 0.9993 | 0.9998 | 2 | 0.236% | 1.54% +- 0.05% | 2.01% +- 0.53% |
| USD | +2 | 5004 | 1.151% | 0.9563 | 0.9390 | 1042 | 1.226% | 1.04% +- 3.56% | 1.12% +- 3.62% |
| SDS | -2 | 5142 | 0.042% | 0.9998 | 0.9997 | 2 | 0.226% | 0.37% +- 0.08% | 0.73% +- 0.49% |
| QID | -2 | 5142 | 0.035% | 0.9990 | 0.9998 | 0 | 0.269% | 1.09% +- 0.13% | 1.66% +- 0.61% |
| SSG | -2 | 5004 | 1.150% | 0.9566 | 0.9388 | 1038 | 1.555% | 1.96% +- 3.52% | 3.03% +- 3.83% |
| ROM | +2 | 5004 | 0.559% | 1.0282 | 0.9713 | 279 | 0.621% | -1.11% +- 1.92% | -0.13% +- 2.11% |
| REW | -2 | 5004 | 0.564% | 1.0275 | 0.9711 | 278 | 0.824% | 3.79% +- 1.94% | 4.02% +- 2.27% |
| DDM | +2 | 5157 | 0.044% | 0.9990 | 0.9997 | 0 | 0.266% | 1.37% +- 0.19% | 1.29% +- 0.71% |
| DXD | -2 | 5142 | 0.050% | 0.9994 | 0.9995 | 0 | 0.220% | 1.00% +- 0.21% | 1.30% +- 0.53% |
| UDOW | +3 | 4240 | 0.061% | 0.9995 | 0.9996 | 0 | 0.201% | 1.58% +- 0.33% | 1.38% +- 0.64% |
| SDOW | -3 | 4240 | 0.063% | 0.9996 | 0.9996 | 0 | 0.181% | 1.08% +- 0.34% | 1.32% +- 0.49% |
| UWM | +2 | 5008 | 0.048% | 0.9990 | 0.9998 | 2 | 0.343% | 1.01% +- 0.08% | 1.53% +- 0.72% |
| TWM | -2 | 5008 | 0.053% | 0.9995 | 0.9997 | 2 | 0.366% | 2.37% +- 0.11% | 2.68% +- 0.73% |
| URTY | +3 | 4240 | 0.075% | 0.9989 | 0.9997 | 6 | 0.356% | 0.79% +- 0.14% | 1.47% +- 0.66% |
| SRTY | -3 | 4240 | 0.078% | 0.9994 | 0.9997 | 7 | 0.456% | 3.17% +- 0.15% | 3.49% +- 0.86% |
| MVV | +2 | 5157 | 0.042% | 1.0004 | 0.9998 | 2 | 0.246% | 1.17% +- 0.11% | 1.19% +- 0.54% |
| MZZ | -2 | 5142 | 0.049% | 1.0004 | 0.9997 | 2 | 0.374% | 1.63% +- 0.14% | 1.68% +- 0.83% |
| UMDD | +3 | 4240 | 0.050% | 1.0010 | 0.9998 | 0 | 0.414% | 0.99% +- 0.16% | 1.19% +- 0.99% |
| SMDD | -3 | 4240 | 0.056% | 1.0011 | 0.9998 | 0 | 0.512% | 2.52% +- 0.18% | 1.94% +- 1.52% |

For the 20 index funds the synthetic series matches the NAV to 0.029%-0.078% RMS a day with slopes
0.9985-1.0011; most of the close-based error is closing-price noise, not model error.
USD/SSG (Dow Jones U.S. Semiconductors, proxied by ^SOX: a stand-in) and ROM/REW (Dow Jones U.S. Technology until
2023-03-17, proxied by XLK) are the exceptions, as expected.

### Days with |error| > 1%

Every such day is classified in `letf_tracking_errors.csv` (precedence: split, distribution, first days, leverage
change, stale close, bad print, index rebalance day, half-day session, reverses next day, after a holiday gap,
large underlying move, unexplained). Counts over all funds: unexplained 14,757, large_underlying_move 6,141, reverses_next_day 5,404, stale_close 4,408, rebalance_day 1,184, after_holiday_gap 652, half_day_session 509, distribution 239, first_days 175, split 104, leverage_change 6, bad_print 3.

3107 dates have errors over 1% in five or more funds. The largest clusters
(funds): 2020-03-16 (78), 2020-03-17 (73), 2020-03-19 (71), 2020-03-24 (68), 2020-03-18 (63), 2020-03-13 (55), 2020-03-20 (54), 2020-03-25 (50), 2026-11-23 (43), 2020-03-23 (42), 2020-03-27 (40), 2020-03-12 (38), 2008-11-24 (36), 2026-11-30 (35), 2020-03-09 (35), 2020-03-10 (35), 2020-02-28 (35), 2020-04-06 (34), 2026-06-26 (34), 2025-04-09 (33).

- 2008-10/11 (DEV): large index moves, when closing prices of the funds and the 4 pm index level diverge most
  and the errors reverse the next day. The 2020-03 cluster shows the same reversing pattern of tracking errors.
- Quarterly index rebalance days (third Friday, e.g. 2020-03-20) and the Russell reconstitution (e.g.
  2026-06-26/29): long and inverse funds show errors of opposite sign that reverse next session (closing-auction
  flows, a target for the later flow test).
- Half-day sessions (e.g. 2026-11-27): long and inverse funds again show errors of opposite sign that reverse
  next session; flagged `half_day_session`.
- 2025-04-09/10 and 2026-11-23/30: further clusters after DEV_END, not characterized here.
- No cluster pointed to a fund that resets at another time of day; these US funds strike NAV at the 4 pm close.

### Leverage changes (`letf_leverage_changes.csv`)

Direxion moved eight 3x sector funds to 2x in 2020 (Wikipedia: Direxion, "Became 2X in May 2020"; the dates below
are the first sessions at the new leverage located in the data), and Direxion and GraniteShares moved their first
single-stock funds from 1.5x/1.75x to 2x in 2024. Fits and the synthetic pairs use the right leverage per era.

| fund | underlying | old L | new L | first session at new L |
|---|---|---|---|---|
| ERX | ENERGY | +3 | +2 | 2020-04-01 |
| ERY | ENERGY | -3 | -2 | 2020-04-01 |
| NUGT | GDM | +3 | +2 | 2020-03-18 |
| DUST | GDM | -3 | -2 | 2020-03-18 |
| JNUG | GDXJ | +3 | +2 | 2020-03-17 |
| JDST | GDXJ | -3 | -2 | 2020-03-18 |
| GUSH | OGEP | +3 | +2 | 2020-03-09 |
| DRIP | OGEP | -3 | -2 | 2020-03-10 |
| AAPU | AAPL | +1.5 | +2 | 2024-04-02 |
| AMZU | AMZN | +1.5 | +2 | 2024-04-01 |
| GGLL | GOOGL | +1.5 | +2 | 2024-04-02 |
| MSFU | MSFT | +1.5 | +2 | 2024-03-27 |
| NVDU | NVDA | +1.5 | +2 | 2024-04-02 |
| TSLL | TSLA | +1.5 | +2 | 2024-04-02 |
| AAPB | AAPL | +1.75 | +2 | 2024-01-22 |
| BABX | BABA | +1.75 | +2 | 2024-01-23 |
| FBL | META | +1.5 | +2 | 2024-01-22 |
| NVDL | NVDA | +1.5 | +2 | 2024-01-22 |
| NVD | NVDA | -1.5 | -2 | 2024-01-24 |
| TSLR | TSLA | +1.75 | +2 | 2024-01-19 |
| TSDD | TSLA | -1.5 | -2 | 2024-01-22 |
| TSLQ | TSLA | -1 | -2 | 2024-07-16 |

## 8. Rates and volatility indices

- `rates.parquet`: FRED:DTB3: 1954-01-04..2026-12-14 (18228 sessions); yahoo:^IRX: 2026-12-15..2026-12-17 (3 sessions). rf is the 3-month T-bill (FRED DTB3, discount basis, decimal per year), with Yahoo
  ^IRX / 100 after FRED's last value. FRED file: the repo's cached copy `data/raw/edge/fred/DTB3.csv` (fetched
  2026-12-16 by the edge job).
- `vix.parquet`: vix: from 1990-01-02; vix3m: from 2006-07-17; vxn: from 2001-01-23; Yahoo closes, with FRED VIXCLS filling 32 VIX gaps and FRED VXNCLS 3 VXN
  gaps. `data/raw/vxn_full.csv` (FRED VXNCLS, 2023-01-03..2026-11-23) was checked and is covered by Yahoo's ^VXN.
  Only index levels are used; nothing else derived from options.

## 9. Fund assets history (task 5)

ProShares publishes a daily history per fund (NAV, shares outstanding, net assets) as a CSV:
`https://accounts.profunds.com/etfdata/ByFund/<TICKER>-historical_nav.csv` (read 2026-12-18). Saved raw and as
`data/raw/letf/aum/<TICKER>.parquet` (date, nav, shares_out, aum_usd) for 24 funds, from inception to 2026-12-17:

| fund | first | last | sessions |
|---|---|---|---|
| TQQQ | 2010-02-09 | 2026-12-17 | 4241 |
| SQQQ | 2010-02-09 | 2026-12-17 | 4241 |
| UPRO | 2009-06-23 | 2026-12-17 | 4400 |
| SPXU | 2009-06-23 | 2026-12-17 | 4400 |
| QLD | 2006-06-19 | 2026-12-17 | 5158 |
| SSO | 2006-06-19 | 2026-12-17 | 5158 |
| USD | 2007-01-29 | 2026-12-17 | 5005 |
| SDS | 2006-07-11 | 2026-12-17 | 5143 |
| QID | 2006-07-11 | 2026-12-17 | 5143 |
| SSG | 2007-01-29 | 2026-12-17 | 5005 |
| ROM | 2007-01-29 | 2026-12-17 | 5005 |
| REW | 2007-01-29 | 2026-12-17 | 5005 |
| DDM | 2006-06-19 | 2026-12-17 | 5158 |
| DXD | 2006-07-11 | 2026-12-17 | 5143 |
| UDOW | 2010-02-09 | 2026-12-17 | 4241 |
| SDOW | 2010-02-09 | 2026-12-17 | 4241 |
| UWM | 2007-01-23 | 2026-12-17 | 5009 |
| TWM | 2007-01-23 | 2026-12-17 | 5009 |
| URTY | 2010-02-09 | 2026-12-17 | 4241 |
| SRTY | 2010-02-09 | 2026-12-17 | 4241 |
| MVV | 2006-06-19 | 2026-12-17 | 5158 |
| MZZ | 2006-07-11 | 2026-12-17 | 5143 |
| UMDD | 2010-02-09 | 2026-12-17 | 4241 |
| SMDD | 2010-02-09 | 2026-12-17 | 4241 |

- Covered from the task's list: TQQQ, SQQQ, UPRO, SPXU, QLD, SSO, USD. Not covered: SOXL, SOXS, SPXL, TECL
  (Direxion): direxion.com and www.sec.gov (N-PORT) refused scripted requests from this machine (HTTP 403,
  2026-12-17/18). Direxion's holdings files or N-PORT-P filings (monthly, quarterly public) could fill them from
  another machine.
- NAV x shares equals the reported net assets except for a few SSG and SQQQ rows. Only coverage is recorded here
  (`letf_aum_summary.json`); no statistic of assets or flows has been computed. This is the input for a later
  test of closing rebalancing flows (Cheng and Madhavan).

## 10. Loader API (`research/fy/code/letf_data.py`)

```python
import letf_data as LD                       # with research/fy/code on sys.path
LD.load_bars("TQQQ", start=None, end=None, repair=True)     # date, open, high, low, close, adj_close, volume, dividend, split
LD.load_synth("NDX", 3, start=None, end=None, cost=None)   # relaunched at 100 on the first returned session; cost re-prices
LD.load_rates(start=None, end=None)                         # date, rf, source
LD.load_vix(start=None, end=None)                           # date, vix, vix3m, vxn (+ sources)
LD.universe(asof=None, current=False)                       # point-in-time universe, default as of DEV_END
```

- Every loader calls `guard.check_window(end, purpose=...)` on the last date it returns, before returning (an
  empty selection is checked on the requested end). Through DEV_END (2018-12-31) reads are free; a HOLDOUT date
  raises `HoldoutLocked` unless the finalists are frozen (FINALISTS.json), and is then logged; a LIVE date needs
  `live_forward=True` as well. `load_bars("TQQQ")` with no end therefore raises: pass `end="2018-12-31"` for DEV.
- `universe(asof)` keeps funds whose inception (or first Yahoo date) is on or before asof, blanks later closures,
  keeps closed funds of unknown inception that closed after asof (status `inception_unknown`), and drops
  current-only fields (assets, volume, last Yahoo date). `current=True` returns today's list and is guarded as a
  LIVE read.
- The tracking and QA steps read the raw files directly; they output tracking statistics only.

Rebuild: `PY="/home/user/.venv-edge/bin/python -I"; $PY research/fy/code/letf_data.py all` (every step but the
Yahoo download, which is `download` and respects the production Yahoo windows). Tests on toy data:
`cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests` (`test_letf_data.py`: the
identity, the inverse interest credit, the zero floor, the OHLC mapping for L > 0 and L < 0, the accrual, the
cost fit and its standard error, the shrinkage pieces, the repairs and the loader guard).

## 11. Known data issues

1. Index proxies: 21 synthetic pairs use a stand-in proxy (marked in the coverage table), e.g. QQQ for the
   Nasdaq-100 mega index, ^SOX for Dow Jones U.S. Semiconductors (USD, SSG), XLE for MicroSectors energy, KBWB
   for big banks. Their own funds' fits are not used for costs.
2. Yahoo does not carry most sector index levels (S&P sector, Dow Jones U.S., S&P Select Industry indices), so
   sector series before their 1x ETF use the closest price index (^SOX, ^XAU, ^DJT, ^NBI) or start with the ETF
   (1998-12-22 for the Select Sector SPDRs).
3. DJI starts in 1992 on Yahoo, so the synthetic DJI series has no 1986-1991 history.
4. Index opens equal the previous close for much of the early history (section 7), so rules that need the open,
   or intraday highs for a take-profit, have thin information before the 2000s on index series.
5. Close-based tracking mixes closing-price noise with model error (NAV-based RMS is 5-10x smaller).
6. Cost estimates from closes have standard errors of 1-4%/yr outside the NAV-tracked funds; the shrinkage
   (section 6) moves noisy pairs toward their cell. Single-stock costs rest on 2022-26 only.
7. Unexplained level shifts in the LIVE window (LITZ 2026-12-11, LRCU 2026-12-14) and the 2026-11-23 jumps of
   funds without a modeled underlying (AIQD, TSXD) are flagged and not repaired.
8. Bars end on 2026-12-16 or 2026-12-17 depending on the download batch.
9. STRL's early (1997) prints are thin; its synthetic 2x series wipes out in DEV on an artifact.
10. The pre-2020 closed-fund list is incomplete (section 2).

## 12. Sources (read dates)

- stockanalysis.com ETF pages, `https://stockanalysis.com/etf/<ticker>/` (an ETF database; 297 universe rows),
  read 2026-12-17 and 2026-12-18 (cached under data/raw/letf/web/).
- ProShares press releases, `https://www.proshares.com/press-releases/...` (closures, split notices), read
  2026-12-18.
- Wikipedia, `https://en.wikipedia.org/wiki/Direxion` (fund list, closures by month, 2020 leverage changes), read
  2026-12-18.
- ProShares historical NAV CSVs, `https://accounts.profunds.com/etfdata/ByFund/<TICKER>-historical_nav.csv`, read
  2026-12-18.
- FRED DTB3 and VIXCLS (`https://fred.stlouisfed.org/series/DTB3`, `.../VIXCLS`), the repo's cached files of
  2026-12-16 and 2026-12-17.
- Yahoo Finance via yfinance, 2026-12-17 and 2026-12-18.
- The ANT study's single-stock fund table (`data/raw/letf/web/ant/letf_pairs_20261214.csv`, 2026-12-14) for
  single-stock funds' issuers, leverage history and inception dates, checked against the pages above.

## 13. Relation to what the repo already learned

- [LEARNED 0]: no entry signal survived a locked read and exits alone added no edge; this data set adds
  instruments and history, not a signal.
- [LEARNED 1.9], [LEARNED 3.8]: the daily-reset identity held on 69 actual 2x single-stock funds (slope 1.009,
  R^2 0.995, median carry 12.8%/yr). Here it holds on index, sector, Treasury and gold funds too (medians in
  section 7), and the single-stock carry measured here is consistent with it (section 6).
- [LEARNED 3.4]: buying after -10% days is beta in market-wide drops; the index funds and their long synthetic
  histories (SPX from 1954, NDX from 1985, RUT from 1987) allow that to be tested over many independent drops.
- [LEARNED 3.6]: costs decide results; section 6 gives a cost per pair with its rule, and `load_synth(cost=...)`
  makes cost sensitivity a parameter.
- [LEARNED 4]: count independent episodes (lesson 12), beware hindsight universes (lesson 13: use
  `universe(asof)` and the closures in section 2) and regime flips (lesson 14: DEV spans 1986-2018 for the
  indices).

## 14. Hygiene log

- No performance number of any rule or of buy-and-hold was computed for this file.
- Two console slips during the build, not used for anything and not written to any file: a probe of the ProShares
  NAV CSV printed its first rows (recent NAVs, LIVE window), and an investigation of the SMHD error cluster printed
  daily closes and returns of SMH, SOXX, ^SOX, SOXL and NVDA for 2026-11-16..27 (HOLDOUT). Reported so the
  pre-registration audit can weigh them.

## 15. Review (2026-12-18)

An adversarial review of this data set (code, tests, this file, `letf_universe.csv`, `letf_tracking.csv` and
`data/raw/letf/`). Every check used the reviewer's own scripts, which read the raw files directly; the builder's
functions were used only to rebuild the outputs after the fixes and to compare cleaning variants. Tracking
statistics and data checks only: no return, growth, hit rate, Sharpe ratio, drawdown or terminal value of any rule
or of buy-and-hold was computed.

Verdict: usable for the pre-registration after the fixes below. The pre-registration must carry four disclosures:
the hindsight universe of the single-stock synthetics (R10), the rate multiplier (R9), the funds' own dislocated
prints that the cleaned synthetic does not contain (R1), and costs fitted on data after 2018 (R13).

### Findings

| id | severity | finding | status and fix |
|---|---|---|---|
| R1 | high | Dislocated 1x-ETF highs and lows (the 2010-05-06 flash crash, the 2015-08-24 open, bad prints such as SPHB's 2011-10-24 high) were multiplied by L into the synthetic highs and lows. SOXX's 2010-05-06 low (-52.5% against ^SOX's -10.4%) gave SOX_L+3 a low of 0 and a `breach_intraday` flag, which kills the fund in `letf_engine` when intraday ruin is on, on a day SOXL's own low was -38.1%. 16 DEV breach flags, 11 of them such artifacts. | Fixed: `clean_intraday()` in `underlying_frame()`. (1) Where the key's own price index has a bar, an ETF high/low beyond the index's by more than 2% (`INDEX_TOL`) takes the index's value. (2) Elsewhere, an ETF high/low beyond the open-close range by more than 15% (`SPIKE_ETF`) is replaced by the range widened by the S&P 500's excursion that day; a stock's beyond 40% (`SPIKE_STOCK`) becomes unknown. Opens are not changed. Thresholds were checked against the actual funds (evidence 3). DEV breach flags fell from 16 to 4, all single-stock (CIEN 1998-08-21, EQIX 2001-04-06, INOD 2005-01-05, SMCI 2018-10-04). The 6 DEV wipes are unchanged. Residual: on 2015-08-24 several funds' own prices fell further than L times their ETF's low (SQQQ, ROM, REW, RXL, CURE, MIDU). The synthetic now follows the index path, so stop-fill stress on such days must be modelled separately. |
| R2 | medium | `universe(asof)` was not point-in-time for leverage or benchmark. At DEV_END it listed ERX, ERY, NUGT, DUST, JNUG, JDST, GUSH and DRIP at +-2x, although they were +-3x until 2020, and every fund under its current index. | Fixed: `_point_in_time()` sets `leverage` as of `asof` from LEV_HISTORY, the located leverage changes and the single-stock table. It keeps `leverage_now` and gives the old benchmark before a `BENCH_SWITCH` date. Test added. |
| R3 | medium | Two benchmark changes were missing. TECL/TECS followed the Russell 1000 Technology Index until about 2012-06-28. DRN/DRV followed MSCI real estate indices (MSCI US REIT at launch, later MSCI US IMI Real Estate 25/50) until about 2022-02-25. Their fits against XLK and IYR before the switch were biased: TECL/TECS daily RMS was 0.73%/0.77% before the switch and 0.29%/0.28% after. Their DEV carry fits were -1.20%/+8.94% before and 2.41%/2.70% after (reviewer's code; the rebuilt file gives 2.39%/2.79%). As a result TECH_L-3 took a cost of 5.94%/yr. | Fixed: `BENCH_SWITCH` with its SEC sources. These funds' costs use their fits after the switch. The universe notes name the old index. Costs moved: TECH_L+3 2.12 -> 2.52, TECH_L-3 5.94 -> 2.99, REIT_L+3 1.47 -> 2.53, REIT_L-3 6.49 -> 4.18 %/yr. For switch funds, `letf_tracking.csv` keeps the whole-DEV fit too; use the `*_after_switch` columns (LTL's whole-DEV fit against XLC is -39.5%/yr). |
| R4 | medium | Fits used LIVE sessions (after 2026-11-27), which must never be used to fit or select. Every `c_fit`, slope and NAV fit, the accrual test and the leverage-era fits ran to the last bar. | Fixed: every fit stops at `HO_END` (= guard.HO_END, 2026-11-27); RMS and error counts still cover all sessions. The reviewer's fits to HO_END match the rebuilt `c_fit` to the printed precision for UPRO, SSO, QLD, SQQQ, SPXU and NVDL, and within 0.003% for SOXL (2.116% vs 2.113%, a fill constant). Main index pairs are unchanged, since they use DEV NAV fits. Short-lived funds moved, e.g. AAOZ 21.5% -> 4.1% (s.e. 8.3%) and EQQQ 4.6% -> -10.8% (s.e. 23%). The single-stock prior moved +2: 8.75 -> 8.50 and -2: 9.53 -> 9.54 %/yr. |
| R5 | low | `_repair_tr_index` filled bad TR-index days with a centered 253-session mean and a whole-sample fallback: look-ahead on the DEV days it repairs (SPX 1990-01-24/25; RUT 2010-11-24/26 and 2015-10-20/21). | Fixed: a trailing mean of earlier sessions with an expanding fallback. Test added (changing later sessions leaves a repaired day unchanged). |
| R6 | low | `letf_tracking_errors.csv` carried abs(L x index return), a description of the market, on 13,923 rows dated after DEV_END. | Fixed: NaN after DEV_END (0 non-null of 13,923; 19,659 DEV rows kept). Test added. |
| R7 | low | Section 7 described market moves after DEV_END (2020-03; "2025-04-09/10 and 2026-11-23/30: very large moves"). | Fixed: reworded to tracking-error clusters only. |
| R8 | low | The build and QA helpers (`_bars_raw`, `underlying_frame`, `rf_on`, `master_sessions`, `track_fund`, `track_nav`, `build_synth_one`) read every date without the guard. All five loaders do call it (evidence 8). | Documented in the module docstring: studies use the loaders only. |
| R9 | medium | The rate multiplier is below L - 1 on issuer NAV. On DEV NAV of 20 ProShares funds, the daily NAV error regressed on rf x d gives a multiplier of about 0.70 (L - 1) (median ratio), and every fund is below abs(L - 1). Examples: SSO 0.71 +- 0.06 (model 1), SDS -2.19 +- 0.10 (model -3), QID -2.09 +- 0.10, UPRO 1.41 (model 2), SQQQ -2.69 (model -4). It is 0.54 +- 0.07 with year fixed effects and 0.70 leaving out ex-dividend days. Section 5's "near L - 1" rests on close-based fits with standard errors of 0.3-0.6. Because c is fitted mostly at low rates, the synthetic over-charges long funds and over-credits inverse funds when rates are high, by about 0.3 x abs(L - 1) x (rf - the fit period's mean rf) a year: about 3%/yr for L = 3 and 6%/yr for L = -3 at 5 points above. | Not fixed (a model choice for the pre-registration). Add a sensitivity arm with multiplier 0.75 (L - 1) and c refitted, and report results by rate regime. |
| R10 | high | Hindsight universe. The 134 AI-universe stocks were chosen in 2026, so their synthetic 2x histories (155 pairs; 55 start before 2000) condition on the companies' later survival and success. The pre-2022 single-stock cost (8.50%/yr at +2) is applied to funds that did not exist. | Not fixable in data. The pre-registration must select on index and sector series, treat single-stock DEV results as conditional on survival, and say so. |
| R11 | medium | Survivorship in tests on actual funds. The pre-2020 closed-fund list is incomplete: month-only dates, several closed funds without an inception date, and FNGU/BNKU/BNKD/NRGU/NRGD carry their 2025-02-19 relaunch and miss the 2018-2025 ETN history. | Documented: select on the synthetic series in DEV; use actual-fund bars for tracking. |
| R12 | medium | Early-history gaps weight DEV tests toward later years. NDX total return uses a dividend fill of about 0 before 2004, which understates the index's own dividend yield (times L). There is no DJI before 1992. Sector series start 1998-12-22 unless a price index exists (^SOX 1994, ^XAU, ^DJT, ^NBI). Yahoo index opens equal the previous close through 1992-2011, so those years carry no intraday information. | Documented (section 11). Intraday exit tests should be restricted to years with real opens and highs. |
| R13 | low | Construction parameters use later data. Constant dividend fills are measured on later DEV overlaps (SPX before 1988: 3.57%/yr from 1988-90; SOX from 2011-13). Cost constants are fitted on 2006-2026 tracking (single-stock: 2022-26 only). BAR_REPAIRS were chosen with next-day bars. The forward accrual needs the next session's date, which differs only for the unscheduled closures of 2001-09 and 2012-10. | Documented. These are acceptable for construction, but cost-sensitive conclusions on the HOLDOUT are not fully clean. |
| R14 | low | Yahoo share volume steps at reverse-split dates (+1.1 to +1.7 in log around them), although yearly turnover is stable. | Documented: use dollar volume across split dates. |
| R15 | low | The T-bill rate stands in for the funds' overnight swap financing. DFF - DTB3 averaged +0.30% on DEV (+0.40% 1986-2006, +0.70% 2007-08 to 2008-12, +0.04% 2009-18) and is not modelled. With c fitted mostly on 2009-18, the synthetic under-charges long funds by about (L - 1) x 0.36% a year before 2007, which partly offsets R9. | Documented. |

### Evidence by check

1. Tracking re-derived from raw bars. The reviewer's series: ^SP500TR repaired with a causal window, ^NDX plus
   the trailing QQQ yield, ^SOX plus a constant fill and then SOXX, and NVDA adj_close. Rates are DTB3 then ^IRX,
   accrual ACT/360 forward, with a consecutive-session filter and a carry fit trimmed at 5%. The file's values are
   in brackets.

   | fund | type | sessions | RMS | slope | R^2 | c to 2026-11-27 | c on DEV | days with error > 1% |
   |---|---|---|---|---|---|---|---|---|
   | UPRO | 3x index | 4397 (4397) | 0.199% (0.199%) | 0.9893 (0.9892) | 0.9963 (0.9963) | 2.415% (2.415%) | 2.078% (2.078%) | 21 (21) |
   | SSO | 2x index | 5155 (5155) | 0.236% (0.236%) | 0.9745 (0.9744) | 0.9910 (0.9910) | 1.922% (1.922%) | 2.005% (2.005%) | 50 (50) |
   | QLD | 2x index | 5155 (5155) | 0.263% (0.263%) | 0.9728 (0.9726) | 0.9918 (0.9918) | 1.873% (1.873%) | 1.931% (1.931%) | 89 (89) |
   | SQQQ | -3x index | 4238 (4238) | 0.240% (0.240%) | 0.9797 (0.9796) | 0.9967 (0.9966) | 1.941% (1.941%) | 1.507% (1.507%) | 27 (27) |
   | SPXU | -3x index | 4397 (4397) | 0.226% (0.226%) | 0.9847 (0.9846) | 0.9953 (0.9953) | 1.007% (1.007%) | 0.813% (0.813%) | 14 (14) |
   | SOXL | 3x sector | 4219 (4219) | 0.445% (0.445%) | 0.9866 (0.9866) | 0.9981 (0.9980) | 2.116% (2.113%) | 1.075% (1.071%) | 35 (35) |
   | NVDL | 2x single, 1.5x until 2024-01-22 | 1005 (1005) | 0.335% (0.335%) | 0.9916 (0.9912) | 0.9990 (0.9990) | 8.212% (8.212%) | none | 7 (7) |

   The reviewer's slope and R^2 use every session and the file's stop at 2026-11-27. Two alternatives the file
   does not use fit worse: SOX price plus the trailing SOXX yield (RMS 0.517%, 128 days over 1%) and NVDL at 2x
   throughout (RMS 0.913%). Before R4 was fixed, the file's `c_fit` equalled the reviewer's whole-window fit
   (SOXL 2.222% vs 2.225%, NVDL 8.347%), which is how the LIVE-session fits were found.
2. Splits. In SQQQ, SOXS, TZA, SPXU and TSLQ (33 reverse splits), on every split date the split-adjusted close
   and open errors against the synthetic stay small: abs(log error) at most 0.70% at the close and 1.36% at the
   open. Highs and lows bracket the open and the close, and adj_close shows no step. Volume: R14.
3. Open/high/low mapping. Before the fix, TQQQ's open/high/low RMS was 0.18%/0.28%/0.42%. The extremes are
   covered in R1. The cleaning was checked against the actual funds' own highs and lows (tracking errors only,
   2006-2026 bars), counting fund-days where a variant changes the synthetic:

   | variant | window | fund-days changed | closer to the fund | closer by > 0.05 | farther by > 0.05 | change in summed squared error |
   |---|---|---|---|---|---|---|
   | index rule only | DEV | 121 | 93 | 57 | 12 | -5.56 |
   | index rule only | after DEV | 63 | 43 | 32 | 7 | -0.22 |
   | + 10% spike rule (first version) | DEV | 156 | 114 | 78 | 25 | -8.27 |
   | + 10% spike rule | after DEV | 86 | 49 | 37 | 24 | +0.60 |
   | + 15% spike rule (kept) | DEV | 134 | 104 | 68 | 14 | -8.24 |
   | + 15% spike rule | after DEV | 67 | 47 | 35 | 7 | -0.52 |
   | + 20% spike rule | DEV | 125 | 97 | 61 | 12 | -7.68 |
   | + 20% spike rule | after DEV | 65 | 45 | 33 | 7 | -0.33 |

   - The 10% spike rule removed real reversals that the funds' own highs and lows confirmed: REIT on 2008-11-21
     and 2008-12-16, and, after DEV, energy, gold-miner, biotech and retail days. Hence 15%.
   - The index rule helps on balance in every band of ETF-index divergence: 69 of 107 fund-days are closer at
     2-3%, and 13 of 15 above 12%. It misses on opening gaps where the index's own high or low lags (2008-09-19,
     2008-10-10, 2008-10-24 and three dates after DEV).
   - No single-stock fund day in 2022-26 crossed 25%, so the 40% stock rule could not be checked against funds.
     It affects 11 of 472,325 DEV stock-days.
   - In `letf_tracking.csv`, median high/low RMS moved from 0.413%/0.430% to 0.363%/0.366% (a_broad), from
     1.064%/1.019% to 1.032%/0.963% (b_sector) and from 1.395%/1.318% to 1.360%/1.240% (a_broad_other).
     c_single is unchanged.
   - By more than 0.01 point, 28 funds improved on the high and 32 on the low; 10 and 9 got worse. The worst
     change is SQQQ's high, +0.28 point (2015-08-24).
   - 525 DEV pair-days in 72 pairs are cleaned; `letf_synth_index.csv` lists the dates.
4. Zero floor and inverse formula. Every row of the 296 rebuilt synthetic files was recomputed from its own r_u,
   rf, d and cost: k, ret, close, OHL with the swap for L < 0, the wipe rule and the zeros after it, and the
   breach flag. There were 0 inconsistencies in 1,761,993 rows. Inverse funds earn (1 + abs(L)) rf through the
   same formula, and SQQQ and SPXU track at 0.24%/0.23% (table above). Their size: R9.
5. Ten random universe rows (seed 20261218) were checked against issuer pages or SEC filings, read 2026-12-18.
   Inception dates and leverage match on all ten. The benchmark notes for TECS and DRV were missing (R3).
   - UCC, SCC: 2007-01-30, +-2x S&P Consumer Discretionary Select Sector
     (https://www.proshares.com/our-etfs/leveraged-and-inverse/ucc and .../scc).
   - NOWL: 2025-07-15, 2x NOW (https://graniteshares.com/etfs/nowl/).
   - SNDU: 2026-03-12, 2x SNDK (https://www.rexshares.com/sndu/).
   - TZA: 2008-11-05, -3x Russell 2000 (N-CSRS, https://www.sec.gov/Archives/edgar/data/1424958/000095012309020402/c51890nvcsrs.htm).
   - TECS: 2008-12-17 (same N-CSRS), -3x. Benchmark change on or about 2012-06-29
     (https://www.sec.gov/Archives/edgar/data/1424958/000089418912002411/drxnshrs-etftrst_497e.htm).
   - DRV: 2009-07-16, -3x. The launch date co-occurs with the fund name in the 2010-01-07 N-CSR
     (0000950123-10-000982) and the launch index (MSCI US REIT) in 2009 497s (EDGAR full-text search,
     https://efts.sec.gov/LATEST/search-index). Change to the Real Estate Select Sector Index on or about
     2022-02-28 (https://www.sec.gov/Archives/edgar/data/1424958/000119312521370635/d279410d497.htm).
   - WEBL: 3x Dow Jones Internet Composite; the prospectus is dated 2019-11-07, which is the first Yahoo date
     (https://www.sec.gov/Archives/edgar/data/1424958/000119312519289664/d832812d497k.htm).
   - TSXU: 2x, Direxion Daily Semiconductors Top 5 Bull 2X, prospectus 2025-10-01
     (https://www.sec.gov/Archives/edgar/data/1424958/000119312525225358/d941270d497k.htm).
   - TSMX: 2x TSM, 497K dated 2024-10-03
     (https://www.sec.gov/Archives/edgar/data/1424958/000119312524231304/d848699d497k.htm).
6. Rates and accrual.
   - DTB3/100 is a decimal annual rate: on DEV the minimum is -0.0002 and the maximum 0.091, over 8,255 rows.
   - 73 of 8,318 DEV sessions have no same-day rate; the value is carried forward from earlier days, at most 3
     days.
   - The splice is on the same scale: ^IRX/100 - DTB3/100 on 7,245 DEV days has a median of -1 bp (5th
     percentile -3.2 bp, 95th 0).
   - The discount-to-yield basis difference is +2.6 bp at the DEV mean rate of 3.2%, which is negligible.
   - The ACT/360 forward accrual was verified: Fridays carry 3/360 and holidays move to the session before.
   - The financing spread is in R15 and the multiplier in R9.
7. Hygiene.
   - No `letf_*` CSV or JSON has a performance column.
   - `letf_synth_index.csv` reports only DEV wipes and DEV breach counts.
   - This file's text described markets after DEV_END in two places, now reworded (R7), and the errors file
     carried index moves after DEV_END (R6).
   - The builder's two console slips are in section 14 and the reviewer's in "Reviewer's hygiene log" below.
8. Guard. `load_bars`, `load_synth`, `load_rates`, `load_vix` and `universe` each call `guard.check_window` on
   the last date they return, through `_check` and `_guard_frame`. `universe()` now applies `_point_in_time`
   before the check. The tests cover refusal without FINALISTS, logging of a HOLDOUT read and the LIVE gate.
   The helpers that do not call the guard are listed in R8.
9. Look-ahead in a synthetic row at date t. The row uses r_u(t) (a TR return, or price plus a trailing yield or
   a constant fill), the same-day intraday ratios (the cleaning uses same-day bars only), rf(t) carried forward,
   d(t) from the trading calendar, and a constant cost. The only data look-ahead was the centered TR repair (R5).
   The parameter look-ahead is listed in R13.
10. Coverage. See R10 (hindsight single-stock universe), R11 (closed funds, relaunch tickers) and R12 (early
    history). In addition, 52 series on 43 underlyings start after DEV_END and have no DEV history (section 11).

### Outputs rebuilt

The outputs were rebuilt offline (no download) on 2026-12-18 at 06:46-06:47Z:
- `letf_tracking.csv`, `letf_tracking_errors.csv` and `letf_tracking_summary.json` (259 funds tracked of 273);
- `letf_tracking_nav.csv` (24 funds);
- `letf_costs.csv`;
- the 296 synthetic files and `letf_synth_index.csv`;
- `letf_universe.csv` (324 funds, 42 closed);
- `manifest.json` (1,644 files).

Against the builder's files:
- 254 of 296 pair costs moved by more than 0.01%/yr, 147 by more than 0.25%/yr and 18 by more than 1%/yr. The
  median move is 0.24%/yr.
- Index, gold and treasury pairs moved by less than 0.25%/yr. The 147 larger moves are 41 sector pairs
  (benchmark switches and the cell priors: sector -3 6.61 -> 5.57, sector +3 3.06 -> 3.63) and 106 single-stock
  pairs (LIVE sessions left out; prior +2 8.75 -> 8.50).
- Closing-price RMS moved by less than 0.01 point for every fund. Error classes changed by at most 6 days per
  class.

The tables of sections 3, 6 and 7 and the figures quoted around them were refreshed from these files.

### Tests

`research/fy/code/tests`: 202 passed, 0 failed (last run, 2026-12-18; other agents' tests included). `test_letf_data.py` has 58 tests: the builder's 47 plus 11 for
this review, covering clean_intraday (5 cases), no spurious intraday ruin, the causal TR repair, fits without
LIVE sessions and hidden moves after DEV, costs after a benchmark change, the point-in-time universe, and the
constants against the guard.

### Reviewer's hygiene log

These were console only, not saved and not used for anything:
1. While checking the rate series, the reviewer printed the last rows of `rates.parquet` (2026-12-11..17, T-bill
   rate about 4.26-4.28%), a summary of rf over 1954-2026 and the last two rows of `vix.parquet` (2026-12-16/17).
   These are input levels, not performance, but they are LIVE-window rows.
2. During split QA, the reviewer printed rows of `letf_splits.csv` that include L x underlying returns on split
   dates in the HOLDOUT and LIVE windows.
3. While locating the UCC/SCC inception dates, the reviewer printed a segment of the ProShares page that held its
   performance table (issuer NAV and market returns over periods that include HOLDOUT and LIVE). After that,
   every page was read with narrow patterns that exclude performance tables.
