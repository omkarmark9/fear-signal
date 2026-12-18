# PREREG_LETF_A: leveraged-fund F + y, statistics-first draft

**Status: DRAFT A. Not frozen.** Written 2026-12-18 for the orchestrator, who merges the drafts into
`research/fy/docs/PREREG_LETF.md` and freezes that file. No test in this draft has been run.

- Section 1 lists the only real-data work behind it: data-quality checks and descriptive inputs on DEV dates. No
  performance number of any rule was computed.
- Money is expressed per $10,000 staked.

**Angle.** Statistics first:
- the fewest tests with the most power;
- families with many independent episodes or decades of data;
- strict inference;
- controls that are exact.

The price is breadth. This draft leaves out whole families that other drafts may register: trend filters, Kelly maps,
sector and single-stock vehicles, and the -3% and VIX-above-30 triggers. Section 5.6 gives the reason for each.

**Sources.** All were read on 2026-12-17/18.

| Tag | File |
|---|---|
| [LEARNED §x] | research/fy/docs/LEARNED.md |
| [THEORY §x] | research/fy/docs/THEORY_LETF.md (A.n is item n of its "Implications", list A) |
| [DATA], [DATA Rn] | research/fy/docs/LETF_DATA.md and its review findings R1-R15 |
| [ENGINE §x] | research/fy/docs/ENGINE_LETF.md and research/fy/code/letf_engine.py (letf-engine-1.1) |
| [LIVE §x] | research/fy/docs/LIVE_LETF.md |
| [D2 §x] | research/fy/live_design/D2_decision.md |
| [PREREG_P §10] | research/edge/PREREG_P.md |
| [LEVERED §x] | research/levered/docs/PREREG.md |

This draft cites no outside literature directly. Where a published effect is used, it is cited through THEORY, which
fetched and verified those sources [THEORY §10, Verification V.6].

---

## 0. Summary

**K = 7 registered variants in 5 families.**

| ID | Family | Rule | DEV selection window | DEV episodes | Expected HOLDOUT episodes | Primary control |
|---|---|---|---|---|---|---|
| A1 | MAP | Exposure 2 while the VIX state is calm, 1 while it is high. High starts at a VIX close above 20.74 and ends at a close below 17.40 (closes rounded to 2 decimals; a close at a cut point changes nothing). | 1990-01-02..2018-12-31 | 43 cycles | about 12.4 | C1 |
| A2 | MAP | The same, with the S&P 500's 21-day realized volatility. High starts above 0.1595 and ends below 0.1310. | 1986-01-02..2018-12-31 | 56 cycles | about 14.2 | C1 |
| B1 | FEAR | After the first S&P 500 close down 2% or more in 21 sessions, exposure 2 for 5 sessions. | 1986-01-02..2018-12-31 | 75 | 18.0 | C1 |
| C1y | Y | B1 plus a resting take-profit at +7.5% on the 3x leg. The proceeds sit in cash until B1's exit. | as B1 | 75 | 18.0 | C5 |
| D1 | TOM | Exposure 2 from the close of a month's second-to-last session to the close of the next month's third session. | clean months only: 2006-01-03..2018-12-31 | 155 | 94 | C1 |
| E1 | META | D1's windows, taken only when a gradient-boosting classifier's probability is at least 0.5. | out-of-fold: 2000-01-03..2018-12-31 | 227 | 94 | C4-META |
| E2 | META | The same with a small PyTorch network. | as E1 | 227 | 94 | C4-META |

1. **One vehicle, one index, base exposure 1.**
   - Every test runs on the S&P 500, which has the longest clean history:
     - synthetic funds from 1954 and total return from 1988-01-05 [DATA];
     - signals from ^GSPC closes;
     - the VIX from 1990.
   - Exposure is held only through the 1x and 3x funds. At exposure 2 that is half in each; the 50/50 mix beats the
     2x fund by 0.405%/yr at the same exposure [THEORY A.1].
   - When a rule is not acting, the book is 100% in the 1x fund. At the 5% prior the S&P 500's shrunk Kelly
     exposure is 0.99, so a constant exposure of 1 is the growth-optimal base [THEORY A.2], and LEARNED's default
     for F is to hold [LEARNED §4 lesson 5].
2. **One fixed step.**
   - Every rule moves exposure between 1 and 2.
   - Size is a separate layer, fixed in advance (section 6). Leverage cannot raise a t statistic [THEORY B].
3. **Strict inference.**
   - One Holm family over all 7 variants, at DEV and at HOLDOUT (m = 7; variants not read on HOLDOUT get p = 1).
   - The pass level is the owner's: an adjusted one-sided p at or below P(T_df >= 2) [LEVERED §12; PREREG_P §10].
   - Also: the deflated Sharpe ratio (DSR) at K = 7, PBO by CSCV with S = 16, and the calibrated SPA_c against
     buy-and-hold 1x (C1) and against the 2x fund (C2).
4. **HOLDOUT labels.** "Tested" needs all of these (section 9):
   - at least 12 independent HOLDOUT episodes;
   - the Holm pass above;
   - t >= 2 without the most influential episode;
   - a positive estimate at twice the costs;
   - consistent signs in the calm and volatile states.

   Otherwise the label is "promising" (a positive estimate) or "failed".
5. **A second route for the MAP rules.** They are adopted, or not, by a non-inferiority test [THEORY A.4]. Passing
   it shows no harm, not a gain, so it can never by itself produce the label "tested".
6. **Expected outcome, stated now.**
   - To pass at HOLDOUT, the first Holm step needs t >= 2.96 for B1 and C1y (n about 18) and t >= 2.76 for D1, E1
     and E2 (n about 94).
   - With n = 18, a per-episode Sharpe ratio (SR_e) of 0.5 passes with probability 0.24, and 0.7 with 0.52.
   - With n = 95, an SR_e of 0.24 (the size of the published turn-of-month effect against 1x [THEORY §8.5]) passes
     with probability 0.34. At 42% of that size it passes with 0.03.
   - So "promising" or "failed" are the likely labels, and the LIVE log (section 10) continues the evaluation. This
     draft accepts low power in exchange for a low false-positive rate. LEARNED §4 lesson 2 explains why: only a
     locked read counts.

---

## 1. Hygiene: what was computed for this draft

- **No performance number of any trading rule, or of buy-and-hold, was computed on real data in any window.** That
  covers returns, growth, hit rates, Sharpe ratios, drawdowns and terminal wealth.
- **Real data, DEV dates only (on or before 2018-12-31):**
  - Data-quality checks:
    - opens that are missing or equal the previous close, for ^GSPC and the SPX synthetic funds;
    - coverage of the synthetic files;
    - session counts;
    - VIX closes that tie the registered cut points, and the agreement of `load_vix()` with FRED VIXCLS
      (section 5.1);
    - whether the A2 state on DEV depends on where its recursion starts (section 5.1).
  - Descriptive inputs:
    - the S&P 500's next-session realized volatility by state, state shares and switching rates;
    - counts of trigger days and of episodes;
    - the 5-session standard deviation in the top VIX tercile;
    - counts of turn-of-month windows.
  - The registered cost constants, read from `research/fy/results/letf_costs.csv`.
  - All are listed in Appendix A.
- **Formula values.** The MAP rules' excess growth and tracking error at an *assumed* 5% premium, from THEORY's
  state formula (8.3) with the DEV state shares and volatilities. These are projections at an assumed premium, not
  measured returns.
- **Synthetic simulations only:**
  - the size of the Y control (section 7.6);
  - the boundary for repeated LIVE looks (section 10.6).
- **One refused call.**
  - `letf_data.universe(current=True)` raised `guard.HoldoutLocked`: it is a LIVE read, and FINALISTS.json does
    not exist.
  - No data were returned. Nothing was logged: `research/fy/results/holdout_reads.log` does not exist.
- **Scratch scripts.** They are not committed. Their logic is in Appendix A, so a reviewer can re-derive every number.

---

## 2. Objective, primary metric, controls and secondary metrics

### 2.1 Objective

The owner's objective, verbatim: "F(buy or no buy) + y(sell at x percent up after buying). Profit decided from the
principal amount. Maximize principle."

We read it as: maximize the long-run growth rate of principal, E[log wealth] (Kelly), and report drawdowns.

- **F** decides whether the added leveraged exposure is on.
- **y** is a take-profit at x% above entry on the leveraged leg.
- **Vehicle and size** are set by sections 4 and 6.

The owner's instruction of 2026-12-17, verbatim: "Skip options altogether. No need if we are spray using leverage
indexes." So there are no option vehicles and no option data. Volatility-index levels are the only option-derived
input.

### 2.2 The book and the primary metric

- **Holdings.** The book starts at $10,000 at the first close of the evaluation window. It holds:
  - units of the S&P 500 1x fund;
  - units of the 3x fund (or the 2x fund, in control C2 only);
  - cash.
- **Cash** earns the T-bill index G_t = G_{t-1} (1 + rf_t d_t). Here d_t is the calendar days from session t to the
  next session divided by 360, booked at t (forward ACT/360). The synthetic funds use the same convention [DATA;
  ENGINE §4.2 "fwd"].
- **Daily log return.** lr_t = log(B_t / B_{t-1}), where B_t is the book after the trades at the close of t. It is
  net of every cost: trading costs here, financing and expense ratios inside the funds.
- **Primary metric.** G = 252 x mean(lr_t), the annualized log growth. Terminal wealth per $10,000 =
  10,000 x exp(sum of lr_t).
- **Inference** is on the excess over a control, per independent episode (section 7). For the overlays (B1, D1) and
  the MAP rules, the episode excesses d_e sum exactly to (n / 252) x (G_rule - G_C1), where n is the number of
  sessions.

**Base exposure 1, and what "out" means.** When a rule is not acting, the book holds exposure 1: 100% in the 1x fund.
Three reasons:

1. The S&P 500's shrunk Kelly exposure at the 5% prior is 0.99 [THEORY A.2], so 1 is the growth-optimal constant.
2. A new F must beat buy-and-hold in log growth [LEARNED §4 lesson 5].
3. An overlay's per-episode test is almost the same with a cash base.

"Cash when out" applies in two places:
- the Y leg after its take-profit (section 5.3);
- the cash-base form of B1 and D1 (sensitivity S12), reported for the owner's literal F.

### 2.3 Controls

Every control runs through the same evaluator as the rules (section 4.7), on the same sessions and with the same
costs.

- **C1, buy-and-hold 1x.** The synthetic 1x fund is bought at the first close and never traded.
- **C2, the same-leverage fund held throughout.** The SPX 2x synthetic fund (SPX_L+2, carry 1.539%/yr) is bought at
  the first close and never traded. Every variant here adds exposure 1 -> 2, so the 2x fund is its same-leverage
  fund. For completeness, the 3x fund held throughout is also reported.
- **C3, a constant mix with the same average exposure.**
  - The average exposure is ē = the mean over the window's sessions of the rule's held exposure,
    sum over funds of w_f L_f.
  - It is held through the mix of section 4.1 and reset at the close of the first session of each month.
- **C4, random timing with the time in market and the holding times matched.**
  - MAP: circular shifts of the rule's own state sequence by k = 252, 262, 272, ... up to n - 252 (a deterministic
    set).
  - B1, D1: the same number of windows, of the same length, placed uniformly at random without overlap (the exact
    sampler of Appendix C.2), 9,999 draws.
  - META (C4-META): random subsets of D1's windows of the same size as the set the model takes. The primary
    statistic is the Rao-Blackwellized excess of section 7.2; 9,999 draws give a permutation p.
- **C5, time exits matched to the take-profit's holding time (C1y only).**
  - Primary: a Rao-Blackwellized permutation of the realized holding times across episodes, at leg level
    (section 7.2).
  - Reported: the deterministic matched time, the integer T closest to the mean holding time.

The primary control of each variant, and the others reported:

| Variant | Primary control | Also reported |
|---|---|---|
| A1, A2 | C1 | C2, C3, C4 (circular shifts) |
| B1 | C1 | C2, C3, C4 (random placement) |
| C1y | C5 (Rao-Blackwellized permutation) | deterministic matched T, C1, C2, C3 |
| D1 | C1 | C2, C3, C4 (random placement) |
| E1, E2 | C4-META | C1, D1 (the unfiltered rule), C2 |

### 2.4 Secondary metrics

Each is reported for every rule and control, on DEV after the freeze and on HOLDOUT at the read. Definitions follow
`letf_engine.summary` [ENGINE §7.1] unless stated.

- **Maximum drawdown:** max over t of 1 - B_t / max over s <= t of B_s, on daily closes.
- **Worst calendar year:** the lowest simple return over calendar years with at least 240 sessions. Partial years
  are excluded and counted.
- **Ulcer index:** sqrt(mean of dd_t^2), with dd_t = B_t / max over s <= t of B_s - 1 (a fraction).
- **Time in market:**
  - overlays: the share of sessions with the overlay on;
  - MAP: the share of sessions at exposure 2.
- **Average exposure:** the mean of the sum over funds of w_f L_f.
- **Realized fraction of Kelly:** ē divided by the realized Kelly exposure of the 1x fund on the same window, which
  is 252 x mean(r1 - rf d) / (252 x var(r1)).
- **Turnover:** for each session, the sum of |traded value| over buys and sells divided by the pre-trade book; summed
  over sessions and divided by years.
- **Cost drag:** costs paid divided by the pre-trade book, summed and divided by years.
- **Terminal wealth per $10,000.**
- **Results at twice the costs** (also kill rule K3) and at the low costs.
- **Calm versus volatile.**
  - Calm: the VIX close of the previous session, rounded to 2 decimals, is <= 20.74. Volatile: above 20.74. This is
    the DEV top-tercile cut [THEORY §9.1].
  - Before 1990-01-02 the label comes from RV21 (section 5.1) at the previous close: calm if RV21 <= 0.1595, its DEV
    top-tercile cut.
  - Also reported: by VIX tercile (the rounded VIX at the previous close: <= 14.79, <= 20.74, above), by trend
    state (^GSPC above or below its 200-session average) and by calendar year, each with session and episode counts
    [THEORY §9.3; LEARNED §4 lesson 14].

---

## 3. Windows, data and universe

### 3.1 Windows

| Window | Dates | Use |
|---|---|---|
| DEV | 1986-01-02..2018-12-31 | selection; kill rules; finalists |
| HOLDOUT | 2019-01-02..2026-11-27 | one read, only after FINALISTS.json exists. Reported whole, then 2019-01-02..2021-12-31 (clean) and 2022-01-03..2026-11-27 (semi-clean: earlier repo studies looked at it) |
| LIVE | sessions after 2026-11-27 | forward only; never fits or selects |

DEV windows by variant (session counts from the SPX synthetic calendar, Appendix A):

| Variant | DEV window | Sessions | Why it starts there |
|---|---|---|---|
| A1 | 1990-01-02..2018-12-31 | 7,307 | the VIX starts on 1990-01-02 |
| A2, B1, C1y | 1986-01-02..2018-12-31 | 8,318 | DEV |
| D1, kill and screen | 2006-01-03..2018-12-31 | 3,271 | the published TOM sample ends in 2005 (section 5.4); full DEV reported |
| E1, E2 | out-of-fold 2000-01-03..2018-12-31; training from 1990 | 4,779 | VIX features; 10 training years before the first fold |
| Program level (SPA, PBO, DSR) | 2000-01-03..2018-12-31 | 4,779 | every variant is defined there |
| Spray variant (reported) | 1992-01-03..2018-12-31 | 6,800 | the DJI synthetic starts on 1992-01-03 |

**Episodes at window edges.** An episode belongs to a window only if its first decision session and its last exit
close both lie inside the window. Episodes that cross the boundary are not taken.
- MAP cycles are the exception. The state recursions run without a break from their start through DEV, HOLDOUT and
  LIVE, and are never restarted at a window boundary. A window's sessions are split into cycles that are cut at its
  first and last sessions, so no session is dropped. A window therefore holds as many cycles as entries into the
  high state inside it, plus one unless its first session is itself an entry.
- No B1 episode crosses DEV_END (checked).
- The D1 window that opens in December 2018 closes in January 2019, so it is dropped from both DEV and HOLDOUT.
- The window that opens in November 2026 is dropped from HOLDOUT.

### 3.2 Data and loaders

Everything is read through the guarded loaders of `research/fy/code/letf_data.py`, never through the build helpers
[DATA R8]. Each loader calls `guard.check_window`.

| Input | Loader and column | Notes |
|---|---|---|
| 3x fund | `load_synth("SPX", 3.0)`: open, high, low, close, ret, r_u, rf, d, k | carry c3 = 0.017963 (1.796%/yr), from UPRO (NAV fit) and SPXL, shrunk [DATA; letf_costs.csv] |
| 2x fund (C2) | `load_synth("SPX", 2.0)` | c2 = 0.015395 (1.539%/yr), from SSO (NAV fit) and SPUU |
| 1x fund | built from the 3x file's r_u and d: r1_t = r_u,t - 0.0009 d_t; open, high and low mapped as in ENGINE §4.2 with L = 1 | 0.09%/yr is THEORY's 1x expense assumption ["Notation and the cost model"] |
| Index total return | r_u | ^SP500TR from 1988-01-05; before that the price index plus a constant 3.57%/yr dividend fill [DATA R13] |
| Signals | `load_bars("^GSPC")` closes; `load_vix()` vix | VIX is Yahoo ^VIX with 32 FRED fills [DATA] |
| Rates | `load_rates()` rf | DEV is entirely FRED DTB3 (checked) |
| Calendar | the dates of the SPX synthetic file | ^GSPC and VIX are joined as of the date, at most 10 calendar days stale (the ENGINE default) |
| Spray variant only | `load_synth(U, 3.0)` for U = DJI, RUT, MID | section 6.3 |

### 3.3 Universe by group

The point-in-time universe at DEV_END has 123 funds [DATA, universe(asof=DEV_END)]. This draft uses synthetic funds
only. Actual funds appear only in the HOLDOUT tracking check (section 9.2).

| Group | Underlying keys | First synthetic date | Usable in DEV here | Role in this draft |
|---|---|---|---|---|
| a_broad | SPX | 1954-01-05 | 1986-01-02 (VIX rules from 1990-01-02) | **tested**: all 7 variants |
| a_broad | DJI | 1992-01-03 | 1992-01-03 | spray variant, reported |
| a_broad | RUT | 1987-09-11 | 1992-01-03 in the spray | spray variant, reported |
| a_broad | MID | 1981-01-05 (bars flat through 1990 [DATA]) | 1992-01-03 in the spray | spray variant, reported |
| a_broad | NDX | 1985-10-02 | not used | excluded: shrunk Kelly 0.39 [THEORY A.2]; correlation with semis and tech 0.85-0.96 [THEORY A.3] |
| a_broad_other | SmallCap 600, equal weight, high beta, Nasdaq mega | various | not used | excluded: no registered mechanism specific to them; short fund histories |
| b_sector | SOX (1994-05-04), Select Sector SPDR sectors (1998-12-22), XBI (2006-02-06) and others | as listed | not used | excluded from K. SOX and TECH: Kelly 0.11 and leverage drag [THEORY A.2, B]. Other sectors: costs fitted on short histories, with cell priors of +1.90%/yr (2x) and +3.06% (3x) [DATA]. A sector spray is an open question (section 14) |
| c_single | 134 AI-universe stocks plus SMH | from each stock's first date (55 of 155 pairs before 2000) | not used | excluded: hindsight universe [DATA R10; LEARNED §4 lesson 13]; costs fitted on 2022-26 only [DATA R13]; out-growing the stock needs a drift above 47.2%/yr for the median AI stock [THEORY A.1]; the 200-day rule on these funds was significantly worse than holding the stock [LEARNED §1.9 T05] |
| d_treasury, d_gold | TSY20 (2002-07-30), GOLD (2004-11-18) | as listed | not used | excluded: no registered mechanism |

The owner named the 2x single-stock funds as the second vehicle. They stay in the LIVE forecast runs, which are
descriptive [LIVE §4]. A rule on them needs:
- its own pre-registration;
- a point-in-time universe;
- a clean forward window, which does not exist yet.

### 3.4 Data limits that bind this design

- **Opens.**
  - The SPX synthetic open is missing on 1,072 DEV sessions. All but six fall before 1993-01-29. The six are
    1993-03-16, 1993-08-04, 1994-01-17, 1994-07-27, 1998-12-31 and 1999-08-02. Opens are continuous from 1994-07-28.
  - ^GSPC's own open equals the previous close on 95-98% of sessions in 1996-2005. The synthetic opens after 1993
    do not come from ^GSPC: they equal the previous close on at most 4.0% of sessions in any year (checked).
  - A missing open counts as the previous close [ENGINE §14]. So before 1993, C1y's limit can fill only at its
    price, never with a gap credit. That is conservative. Sensitivity S11 restricts C1y to sessions from
    1994-07-28.
- **Costs** were fitted on the funds' lives after 2006 [DATA R13]. Three refinements are not modelled:
  - the rate multiplier is about 0.70 (L - 1) on NAV [DATA R9], tested by sensitivity S3;
  - the swap spread before 2007 [DATA R15], tested by S5;
  - close-based carry runs about 0.25%/yr above NAV-based carry [DATA], tested by S4.
- **The dividend fill before 1988** is a constant [DATA R13]. It moves the 1x and 3x funds together and C1 equally.
- **Survivorship** does not arise: the funds are synthetic on the index itself [DATA R11].

---

## 4. Vehicles, costs, timing, fills and the evaluator

### 4.1 Exposure and weights (the V1 vehicle [THEORY A.1])

At a trade, a target exposure e sets weights on the pre-trade book:

| Target e | 1x weight w1 | 3x weight w3 | Cash |
|---|---|---|---|
| 0 <= e <= 1 | e | 0 | 1 - e |
| 1 < e <= 3 | (3 - e) / 2 | (e - 1) / 2 | 0 |

- **Registered exposures** are 1 and 2. After a C1y take-profit the exposure falls to about 0.5 until the window's
  exit close (section 5.3).
- **Never used:**
  - the 2x fund as a holding; it costs 0.405%/yr more than the mix at equal exposure [THEORY A.1];
  - a leveraged fund diluted with cash;
  - margin;
  - short sales.
- **Resets.** A trade back to the target weights happens:
  1. at every close where the target changes;
  2. at the close of the first session of each month, when the book holds the mix (e = 2) and no overlay window is
     open (the ENGINE's "monthly" schedule);
  3. never inside an overlay window: B1, C1y, D1 and E weights drift from entry to exit.

  At exposure 1 the book is one fund and needs no reset.

### 4.2 Synthetic funds and the zero floor

- **Daily return.** r_L,t = L r_u,t - ((L - 1) rf_t + c_L) d_t [DATA; ENGINE §4.2]. Open, high and low are mapped
  with the day's carry included (`intraday_carry=True`).
- **Carries.**
  - 1x: c1 = 0.0009;
  - 2x: c2 = 0.015395;
  - 3x: c3 = 0.017963.
- **Zero floor** [ENGINE §4.2]:
  - a fund whose close return is at or below -100%, or whose mapped intraday low is at or below 0
    (`intraday_ruin=True`), is worth 0 from then on;
  - it is sold at 0, and the rest of the book continues.
- The 3x fund needs an index fall of 33.3% in a session. DEV's largest one-day fall was 20.5% (1987-10-19). By the
  identity that is a 61.5% loss for the 3x fund, which is not a wipe-out [THEORY Verification V.5].

### 4.3 Trading costs (per side, as a fraction of the traded value)

Costs are charged on every buy and every sell: entries, exits, resets, take-profit fills and redeployments.

| Group | Half-spread | Slippage | Per side, primary | Twice the costs (K3) | Low costs |
|---|---|---|---|---|---|
| G0 cash (T-bills) | 0 | 0 | 0 | 0 | 0 |
| G1 broad 1x fund | 1 bp | 1 bp | 2 bp | 4 bp | 1 bp |
| G2 broad 2x and 3x funds | 2 bp | 3 bp | 5 bp | 10 bp | 2 bp |
| G3 sector 1x (not used) | 2 bp | 2 bp | 4 bp | 8 bp | 2 bp |
| G4 sector 2x and 3x (not used) | 5 bp | 5 bp | 10 bp | 20 bp | 5 bp |
| G5 single-stock 2x (not used) | 10 bp | 15 bp | 25 bp | 50 bp | 15 bp |

- The primary costs are **assumptions**. They must be replaced by measured values before the freeze (open question
  1).
- The twice-the-costs column for G1 and G2 is close to the repo's 5 bp / 10 bp convention [LEARNED §3.6].
- THEORY shows that at the repo's costs the VIX tercile maps and the decayed calendar rules lose most of their gains
  [THEORY D].
- Financing and expense ratios are inside the synthetic funds (section 4.2), not here.

A move from exposure 1 to 2 trades half of the book in each fund: about 3.5 bp of the book per side at the primary
costs, so about 7 bp for a round trip.

### 4.4 Timing

- **Information.** Signals use data through the close of session t.
- **Primary convention.** The trade is made at the close of t + 1 (`exec_lag = 1` [ENGINE §4.1]). The new position
  earns from the close of t + 1.
- **Secondary convention, the "3:25pm decision".**
  - The trade is made at the close of t (`exec_lag = 0`). Sensitivity S1; it is never used to select.
  - For A1 it contains a look-ahead: the VIX settles at 4:15pm, after the 4:00pm equity close [THEORY
    Verification V.7].
  - For B1 the trigger is evaluated on the close, while a real 3:25pm decision sees the 3:25pm level.
- **Calendar rules (D1, E1, E2).** The windows are fixed in advance from the NYSE calendar, so both conventions trade
  at the same closes.
  - E's features use the close of the session before the entry close (primary).
  - Under the secondary convention they use the entry close itself.
- **Resting orders.** The Y take-profit is placed at the entry close and is active from the next session's open. It
  needs no lag.
- **Start of a window.** The book starts at exposure 1 with no open window. While a state cannot yet be computed
  (not enough history), exposure stays at 1.

### 4.5 Fills

- **Take-profit (C1y only).** A resting sell limit on the 3x leg at P = F3_entry x 1.075. On each session after the
  entry:
  - if the 3x open is at or above P, the leg is sold at the open;
  - otherwise, if the 3x high is at or above P, it is sold at P;
  - otherwise it is not filled.

  The limit is cancelled at the window's scheduled exit close. A missing open counts as the previous close.
  Proceeds reach cash at the close of the fill session, with no interest from the fill to that close
  [ENGINE §4.1]. They stay in cash until the scheduled exit close, where the book returns to exposure 1.
- **Stops.** None is registered: stops lose under mean reversion, and close-monitored stops gap [THEORY B; LEARNED
  §1.9 X-STOP]. For any later amendment the convention is ENGINE §4.3:
  - a stop is checked on the close and sold at that close;
  - if the take-profit's high was touched on the same session, the stop is taken and the trade is flagged
    "ambiguous".
- **Other trades.** Close trades and time exits fill at the close of their session.

### 4.6 Missing data

| What is missing | Treatment |
|---|---|
| A ^GSPC close on a calendar session | no trigger and no state update that session; RV21 uses the returns it has |
| A VIX value staler than 10 calendar days | NaN; the state is unchanged |
| A fund close | the session is invalid: no entry, and the position is valued at the last close [ENGINE §4.2]. None occurs on DEV for SPX |
| A fund open | counts as the previous close (section 4.5) |

### 4.7 The evaluator EVAL

One function computes every rule and every control, so the rules and their controls differ only in the target path
and the orders. At each session t (pseudo-code in Appendix C.1):

1. **Intraday.** A live take-profit order fills by section 4.5. Its proceeds are held as pending cash.
2. **Cash.** C_t = C_{t-1} x G_t / G_{t-1} + pending. Pending cash earns nothing on session t.
3. **Pre-trade book.** V_t = u1 F1_t + u3 F3_t + C_t.
4. **Close trades.** At a scheduled exit, a target change or a reset (section 4.1):
   - the target weights apply to V_t;
   - sales execute first, at (1 - k_f) of value;
   - purchases are then scaled by one common factor so that cash stays at or above 0, at (1 + k_f) of value;
   - differences below 1e-12 x V_t are not traded.
5. **Post-trade book.** B_t, and lr_t = log(B_t / B_{t-1}).

**Equivalence requirement.** EVAL is written after the freeze and tested on synthetic markets only.
- Before it touches real data, it must reproduce `letf_engine.run` to 1e-10 in every lr_t for: C1, C2, C3, a
  two-state map, B1-type and D1-type windows, and C1y.
  - Settings: letf-engine-1.1; `Market.from_letf` with the data set's "fwd" accrual; `intraday_carry=True`;
    `intraday_ruin=True`; the 1x fund as a FundSpec with L = 1 and c = 0.0009.
- Every registered target must pass `letf_engine.future_perturbation_check` [ENGINE §10].
- A mismatch is a bug. It is fixed by a dated amendment that states no real-data result was seen.

---

## 5. Hypotheses and variants (K = 7)

### 5.0 Selection criteria for this draft

A family is registered only if it meets all five:

- **(a) Mechanism.** THEORY gives a mechanism that predicts the sign.
- **(b) HOLDOUT episodes.** At least 12 HOLDOUT episodes are expected, with P(N >= 12) >= 0.5. Without 12 the
  owner's rule cannot produce "tested".
- **(c) DEV history.** At least 40 DEV episodes, or 25 DEV years.
- **(d) No return-based parameters.** No parameter is chosen from returns. Cut points come only from the DEV
  distributions of the state variables [THEORY §9.1].
- **(e) One variant per mechanism.** The two exceptions:
  - A2, a second measurement of A1's state that extends DEV back to 1986 and covers 1987;
  - the ML family, which the task asks to contain two learners.

### 5.1 MAP: leverage by volatility state (A1, A2)

**Mechanism** [THEORY §5.1-5.2, A.4].
- Volatility clusters. Exposure e costs (e^2 - 1) sigma^2 / 2 a year in variance drag relative to exposure 1, so
  leverage pays when next-session volatility is low and is cut when it is high.
- DEV volatility of the S&P 500 in the sessions each state governs (Appendix A.1):
  - VIX hysteresis state: 10.67% calm against 23.66% high (ratio 2.22) when the state at the close of t - 1 labels
    session t; 10.72% against 23.64% (ratio 2.20) under the primary convention, where it labels session t + 1;
  - RV21 hysteresis state: 12.02% against 24.44% (ratio 2.03); 12.17% against 24.33% (ratio 2.00) under the primary
    convention.
- The rule works only if the premium does not rise in proportion to the variance (Moreira-Muir against Cederburg et
  al., as discussed in [THEORY §5.4]).

**A1 (VIX hysteresis).**
- v_t = round(VIX_t, 2): the VIX close of session t from `load_vix()`, joined as in section 3.2 and rounded to 2
  decimals, the precision at which the index is published.
- State h_t:
  - h_t = 1 (high) if v_t > 20.74;
  - h_t = 0 (calm) if v_t < 17.40;
  - otherwise h_t = h_{t-1}. A close exactly at a cut point leaves the state unchanged.
- The cut points are the DEV top-tercile cut and the DEV median [THEORY §9.1].
- The recursion starts on 1990-01-02 with h = 0 unless v > 20.74 that day. v was 17.24, so it starts calm.
- Target: e = 2 when h_t = 0 and e = 1 when h_t = 1. Traded at the close of t + 1 (primary).
- **Why the rounding is registered** (a DEV data-quality check).
  - `load_vix()` holds the closes as single-precision values: 17.40 is held as 17.399999618..., which is below
    17.4.
  - DEV has 8 closes at exactly 17.40 and 10 at exactly 20.74.
  - Comparing the held values with 17.4 flips the state on 25 DEV sessions from 2002-03-28 and adds 4 state changes
    (87 against 83). An earlier pass of this draft did that.
  - After rounding, `load_vix()` and FRED VIXCLS give the same state on all 7,305 common DEV days, although their
    levels differ by more than 0.005 on 10 of those days (at most 0.98 points, on 2014-10-15).

**A2 (RV21 hysteresis).**
- RV21_t = sqrt(252) x the standard deviation (ddof 1) of the 21 daily log returns of the ^GSPC close ending at t.
- State: high if RV21_t > 0.1595; calm if RV21_t < 0.1310; otherwise unchanged. RV21_t is compared in full
  double precision, without rounding.
- The cut points are the DEV top-tercile cut and the DEV median of RV21 [THEORY §9.1]: THEORY's 0.159509 and
  0.131027, rounded to 4 decimals. The rounding changes no DEV state (checked).
- The recursion runs on `load_bars("^GSPC")` from the first session with RV21 defined (the first bar is 1928-01-12),
  starting calm unless that first RV21 is above 0.1595. Starts anywhere from 1928-02-10 to 1985-11-01 give the same
  state on every DEV session (checked). The state on 1986-01-02 is calm.
- The target follows A1.

**Power.** Formula values at an assumed 5% premium with the DEV state shares and volatilities under the primary
convention, before trading costs (Appendix A.3):

| Variant | Excess vs C1 | Tracking error | t on DEV | t on HOLDOUT | t pooled | Average exposure | Years to t = 2 |
|---|---|---|---|---|---|---|---|
| A1 | +1.33%/yr | 8.04% | 0.89 | 0.47 | 1.01 | 1.562 | 145 |
| A2 | +1.12%/yr | 9.41% | 0.68 | 0.33 | 0.76 | 1.597 | 282 |

The "years to t = 2" column is (2 TE / excess)^2. When the state at the close of t - 1 labels session t (THEORY's
convention), A1 gives +1.34%/yr, TE 8.00%, t 0.90 / 0.47 / 1.02 and 142 years. That reproduces THEORY's +1.34%,
7.99%, 0.90 / 0.47 / 1.02 and 142 years [THEORY A.4, §9].

Superiority cannot be shown on these windows, so adoption is a non-inferiority question [THEORY A.4, §8.6].

**Registered tests.**
- **Adoption (section 9.4)**, following THEORY A.4 (i)-(iii) and (vi). One-sided non-inferiority against C1 with a
  margin of 2%/yr:
  - DEV and HOLDOUT are pooled;
  - the statistic is the daily difference with a Newey-West(21) standard error;
  - the delay is one session.

  At the primary costs:

  | Variant | Net excess (formula) | Standard error | Passes if the estimate exceeds | P(pass) if the formula holds | if zero | if -2%/yr |
  |---|---|---|---|---|---|---|
  | A1 | +1.23%/yr | 1.32% | +0.18%/yr | 0.79 | 0.45 | 0.05 |
  | A2 | +1.00%/yr | 1.47% | +0.42%/yr | 0.65 | 0.39 | 0.05 |

  The trading cost is 0.100%/yr for A1 (2.86 exposure changes a year) and 0.116%/yr for A2 (3.30). Each change
  costs 0.5 x (2 + 5) = 3.5 bp of the book at the primary costs. Resets are excluded.
- **Superiority.** It enters the Holm family through the per-cycle t against C1 (section 7). It is expected to fail
  for lack of power. It is registered so that a large effect could still be recognized.

### 5.2 FEAR: added exposure after an index drop (B1)

**Mechanism** [THEORY A.8, §6, §7.3].
- Liquidity provision to forced sellers at the close:
  - leveraged index funds sell L(L - 1)|R|A at the close, which is 5.2% of the 19 largest index funds' assets per
    1% fall;
  - CTAs and other momentum traders also sell.
- The pay for providing liquidity rises with the VIX (Nagel, as discussed in [THEORY §6.2]).

**Priors against.**
- Buying after -10% single-name days was beta in market-wide drops (QQQ-hedged t -0.11) [LEARNED §3.4].
- Its Kelly-sized version, T10, lost on HOLDOUT [LEARNED §1.9; §4 lesson 8].
- B1 is the index-level version, which the repo has never tested.

**Rule B1.**
- Trigger day t: the ^GSPC price return C_t / C_{t-1} - 1 <= -0.02, with no trigger day in sessions t - 20..t - 1.
  The lookback is on raw trigger days, so a run of drops yields one episode (non-chaining).
- Entry: at the close of t + 1 (primary), or of t (secondary), raise exposure from 1 to 2 (section 4.1).
- Exit: back to exposure 1 at the close 5 sessions after the entry. Time exit only.
- Episodes are at least 21 sessions apart, so windows never overlap.

**Why -2% and not THEORY's -3%.** The episode counts decide it (Appendix A.2):

| Trigger | DEV episodes | Expected HOLDOUT episodes | P(at least 12) |
|---|---|---|---|
| S&P 500 down 2% | 75 | 18.0 | 0.94 |
| S&P 500 down 2.5% | 51 | 12.2 | 0.56 |
| S&P 500 down 3% | 37 | 8.9 | 0.18 |
| VIX above 30 | 24 | 6.5 | 0.04 |

Under the owner's rule the -3% and VIX > 30 triggers could at best be "promising". The -2% trigger days include every
-3% trigger day.

**Power.**
- DEV detects an SR_e of 0.23 at t = 2, and the screen (one-sided p <= 0.10) passes 0.15.
- THEORY puts the per-episode hurdle at 0.37% at the repo's costs, 0.10 of the 5-session standard deviation
  [THEORY A.8]. At the primary costs the round trip is 7 bp of the book rather than about 15 bp.
- The trigger states on DEV:
  - VIX hysteresis (from 1990): calm 18, high 46;
  - RV21 state: calm 39, volatile 36;
  - trend: above 54, below 21.
- So the calm and volatile results each rest on enough episodes.

**Size and V2.** Exposure 2 in the windows satisfies V2's cap (2 x Kelly at the prior) only if the conditional
premium is at least sigma^2 + s. At a next-session volatility of 24.4%, that is about 6.5%/yr. The test's step
therefore *is* the hypothesis that the conditional premium is high. Section 6.2 sets the size after a pass.

### 5.3 Y: a take-profit inside FEAR (C1y)

**Mechanism** [THEORY §4.1-4.3, A.9].
- By Wald's identity, a take-profit on i.i.d. returns changes only the time in market. It adds growth only if
  returns mean-revert after entry.
- In THEORY's synthetic models a take-profit at 3x adds:
  - +4.24%/yr in an OU-level (mean-reverting) model;
  - -1.04% under momentum;
  - 0 under GBM.
- The repo's evidence after single-name drops shows mild reversal: stops were hit 30.1% of the time against 49.7%
  under a martingale. Targets were hit at the martingale rate: 38.7% against 39.4% [LEARNED §1.9 X-STOP].
- No index-level source showing reversal was found [THEORY §10.1].
- The prior is weak. Y is registered because it is the only y with a mechanism, it costs no extra data (B1's
  episodes), and its control is exact (section 7.6). Exits alone added no edge in this repo before
  [LEARNED §4 lesson 1].

**Rule C1y.**
- B1, plus a resting sell limit on the 3x leg at +7.5% above the 3x entry close.
- +7.5% corresponds to about +2.5% on the index from the entry close [THEORY §4.4 map; A.9].
- Fills follow section 4.5. After a fill, the leg's proceeds sit in cash until B1's scheduled exit close. The book
  holds the 1x half alone (exposure about 0.5) and returns to exposure 1 at that close. This is the owner's "sell at
  x percent up", with the proceeds back in principal.
- No stop.

**Test.** The leg-level excess over C5 (section 7.2). The book-level excess over B1 and over C1 is reported.

### 5.4 TOM: the turn of the month (D1)

**Mechanism** [THEORY A.5, §8.5].
- Month-end institutional cash needs (Etula et al., as discussed in THEORY). McConnell-Xu found no volume or flow
  evidence.
- The published size is 0.15% a day in the window (1926-2005). After publication about 42% of that is expected.
- After financing and the forgone premium: at 42% of the published size the 1 -> 2 step nets -0.45%/yr at the
  repo's costs and +0.99%/yr at low costs [THEORY Verification V.7].

**Rule D1.**
- Month m's window opens at the close of its second-to-last session. Exposure rises from 1 to 2 by section 4.1.
- It closes at the close of the third session of month m + 1, back to exposure 1.
- That is 4 sessions at exposure 2 (the last session of m and the first three of m + 1). The dates come from the
  calendar, so there is no lag.

**Clean months.**
- The published sample ends in 2005, so DEV's windows from 1986-2005 are in-sample for the published claim.
- The kill rules and the screen use the 155 windows that open in 2006-2018. All 395 DEV windows are reported
  [THEORY A.5: "on clean months only"].

**Power** (per-window Sharpe ratio against 1x [THEORY §8.5]):

| Effect size | SR_e vs 1x | t on DEV (155 clean windows) | t on HOLDOUT (about 94 windows) |
|---|---|---|---|
| published | 0.243 | 3.0 | 2.4 |
| 42% of published | 0.090 | 1.1 | 0.9 |

The first Holm step at HOLDOUT needs t >= 2.76.

### 5.5 META: a machine-learning filter of D1's windows (E1, E2)

**Mechanism.**
- The turn-of-month pay may depend on two things:
  - month-end rebalancing pressure, the flow behind F-REB. Its published threshold could not be specified, because
    the full paper was not read [THEORY A.7];
  - liquidity, read through volatility.
- A filter can learn when to skip a window.

**Prior evidence.** Every ML model in the levered study failed (M01-M09, and the PyTorch models P02-P07)
[LEARNED §1.9]. The family is small, and it counts in K.

**Features.** Eight, at the close of s - 1, where s is the window's entry session. Under the secondary convention
they are taken at s. C is the ^GSPC close.

1. v_{s-1}, the rounded VIX close of section 5.1
2. log(v_{s-1} / v_{s-6})
3. RV21 at s - 1, as defined for A2
4. C_{s-1} / SMA200_{s-1} - 1, where SMA200 is the mean of the 200 closes ending at s - 1
5. log(C_{s-1} / C_{s-22})
6. the month-to-date return: log(C_{s-1} / the last close of the previous month)
7. rf at s - 1
8. log(C_{s-1} / C_{s-2})

Each feature is standardized with the mean and standard deviation (ddof 0) of the training rows of that refit.

**Label.** y_m = 1 if w_m > 0, else 0. Here w_m is D1's per-window excess over C1 at the primary costs
(section 7.2).

**Purged walk-forward cross-validation inside DEV.**
- One refit per test year Y = 2000..2018 (19 refits).
- Training rows for year Y: the windows that open from January 1990 onward and whose exit session index is at or
  below idx(the first entry session of year Y) - 21. This combines a purge with a 21-session embargo.
- The test rows are the windows that open in year Y.
- The out-of-fold set has 227 windows. The first refit trains on 119 windows (1990-01..1999-11).

**E1, gradient boosting.**
- `sklearn.ensemble.HistGradientBoostingClassifier(loss="log_loss", learning_rate=0.05, max_iter=200, max_depth=3,
  min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=SEED+600)`.
- p is `predict_proba[:, 1]`.

**E2, PyTorch.**
- Architecture: Linear(8, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1).
- Training: BCEWithLogitsLoss (mean); Adam(lr=1e-3, weight_decay=1e-3); 300 full-batch epochs; float32 on CPU;
  `torch.set_num_threads(1)`; `torch.use_deterministic_algorithms(True)`.
- Seeds SEED+500..SEED+504, with `torch.manual_seed` set before each initialization.
- p is the mean of the 5 networks' sigmoid outputs in eval mode.

**Decision.** Take window m if p_m >= 0.5. No class weights.

**HOLDOUT and LIVE.**
- One final model per learner, trained on every window from January 1990 whose exit close is on or before
  2018-12-31, then frozen.
- No refits in HOLDOUT or LIVE.

**Statistic.** The value added over random subsets of the same size (C4-META; section 7.2). Kill rules K2 and K8
also require that the filtered policy beat C1.

### 5.6 Considered and not registered

| Idea | Why it is not registered here | Source |
|---|---|---|
| VIX tercile maps 2/2/1 and 3/2/1 | the tercile state changes 23.3 times a year; after the repo's costs only +0.53%/+0.37%/yr remain (formula) | THEORY A.4, §9.1 |
| Trend map 2/1 (SMA200) | non-inferiority passes with probability 0.47 if true and 0.30 at zero; pooled t 0.60 (formula); the 200-day rule's record here (T05) | Appendix A.3; LEARNED §1.9 |
| Continuous half-Kelly map | 25.9 exposure changes a year (DEV, descriptive); non-inferiority passes with probability 0.43 / 0.25 | Appendix A.3 |
| -3%, -4%, -5%, VIX > 30, VIX > 40 triggers | expected HOLDOUT episodes below 12 (8.9 for -3%, 6.5 for VIX > 30) | Appendix A.2 |
| TOM at 1 -> 3 | the same t as 1 -> 2 with more drag; leverage does not raise t | THEORY B |
| F-REB (month-end rebalancing) | the trigger cannot be specified without the full paper | THEORY A.7 |
| Cash below the 200-day average | dominated | THEORY A.6 |
| Leveraged NDX, SOX, TECH maps; a tech basket | Kelly 0.39 / 0.11; correlations 0.85-0.96 | THEORY A.2, A.3, B |
| 2x single-stock funds | hindsight universe; costs from 2022-26 only; 47.2%/yr hurdle | DATA R10, R13; THEORY A.1 |
| Inverse funds | negative long-run growth under a positive premium; no state-level mechanism here | THEORY B |
| Stops | they lose under mean reversion and gap on closes | THEORY B; LEARNED §1.9 |
| Staged entries | they help only when overbet (e > 1.5 p / sigma^2) | THEORY §3.7 |
| Never-rebalanced baskets | they are not diversification | THEORY B |
| Pre-FOMC drift; trading ahead of closing flows; tax-loss and January effects | faded, untestable here, or unread | THEORY C |

---

## 6. Sizing layer and spray

### 6.1 The tests use one fixed step

- Every registered test moves exposure by exactly one unit (1 -> 2), or by -1.5 units after a C1y fill.
- The t statistic of a rule does not depend on how much leverage it uses [THEORY B]. So the sign question is
  separated from the size question.
- The sizing layer below is fixed now. It is applied only to rules that earn "tested" at HOLDOUT, or are promoted
  in LIVE (section 10.6). For finalists it is reported, never selected on.

### 6.2 Fractional Kelly with a fixed fraction

- **Fraction.** f = 0.5. Half Kelly keeps three quarters of the growth at a quarter of the variance
  [LEARNED §3.8].
- **Overlays (B1, D1, E1, E2).**
  1. For each episode e, take the 1x fund's excess over cash summed over the window's sessions:
     x_e = sum over the window of (r1,t - rf_t d_t). Pool DEV and HOLDOUT.
  2. Compute mu = mean(x_e), v = var(x_e) (ddof 1) and t_x = mu / sqrt(v / n).
  3. Shrink with Thorp's factor, s = t_x^2 / (1 + t_x^2) [LEARNED §3.8].
  4. The window's exposure is e_w = min(3, max(1, f s mu / v)).

  If e_w = 1, the overlay stays informational. C1y uses B1's e_w for its leg.
- **MAP.** An adopted map keeps its registered exposures, 2 and 1. Both satisfy V2's cap of 2 x Kelly at the 5%
  prior in each state. Kelly exposure by state:

  | Variant | Calm | High |
  |---|---|---|
  | A1 | 0.045 / 0.1072^2 = 3.92 | 0.05 / 0.2364^2 = 0.895 |
  | A2 | 0.045 / 0.1217^2 = 3.04 | 0.05 / 0.2433^2 = 0.844 |

  The volatilities are the DEV values under the primary convention (Appendix A.1). The quotients are computed from
  the unrounded volatilities.

  [THEORY A.2]
- **Caps.**
  - e <= 3: the 3x fund alone, with no margin.
  - The base and the MAP exposures are also capped by V2.
  - An overlay may exceed V2's prior cap only when its own pooled estimate puts e_w above it. That estimate is the
    evidence that the conditional premium exceeds the prior.

### 6.3 Spray, the 25%-per-fund-cap variant

Reported for every finalist at DEV and at HOLDOUT, with the same statistics. Not in K.

- **Sleeves.** Four sleeves, on SPX, DJI, RUT and MID. Each is 25% of the book at the first close and at every
  reset.
- **Funds.** Each sleeve runs the rule's exposure path, computed from the S&P 500 signals, with its own synthetic
  funds:
  - 1x: r_u - c1 d, with c1 = 0.0009 for SPX and an assumed 0.0020 for DJI, RUT and MID (no source read; open
    question 11);
  - 3x: DJI 1.580%/yr, RUT 1.200%/yr, MID 1.141%/yr [letf_costs.csv].
- **Resets.** At the close of the first session of each month and at every change of e. None inside an overlay
  window.
- **The cap.** At e in [1, 3], a sleeve's 3x weight is 0.25 (e - 1) / 2 and its 1x weight is 0.25 (3 - e) / 2. Both
  are at most 25% of the book at every reset, by construction. Weights drift between resets.
- **Window.** From 1992-01-03, the first DJI synthetic session. Costs are G1 and G2.
- **Why it is reported and not tested.**
  - It carries the same signal on correlated indices.
  - On matched 1992-2018 dates the four-index basket was more volatile than the S&P 500 (19.30% against 17.75%), so
    at the same exposure it pays more drag [THEORY §3.3, Verification].
  - Under the owner's 25% cap this would be the form traded in LIVE [LEARNED §3.7; §4 lesson 9], so its HOLDOUT
    result is shown beside each finalist's.

### 6.4 Combining rules in LIVE

- Exposure is e_t = min(3, max(e_base, e_w of every overlay that is on)), where e_base is the adopted map's
  exposure, or 1.
- A C1y take-profit removes only the 3x units bought for its own overlay.
- No combination was tested. Each rule's statistics are its own. The combination rule only decides positions.

---

## 7. Episodes, statistics and inference

### 7.1 Episodes

The minimum is 12 independent episodes in any window used for a decision [PREREG_P §10; LEARNED §4 lesson 12].

| Variant | Episode | DEV n | Expected HOLDOUT n | Per-episode statistic d_e |
|---|---|---|---|---|
| A1, A2 | a cycle: the sessions from one entry into the high state up to the next. The sessions before the first entry form the first episode | 43 / 56 | 12.4 / 14.2 | sum over the cycle's sessions of (lr_rule,t - lr_C1,t) |
| B1 | a trigger episode, from the entry session through the exit close | 75 | 18.0 | sum over t = entry..exit of (lr_rule,t - lr_C1,t) |
| C1y | B1's episodes | 75 | 18.0 | the leg-level g_i - c_i (section 7.2) |
| D1 | a month's window | 155 clean (395 full DEV) | 94 | sum over t = entry..exit of (lr_rule,t - lr_C1,t) |
| E1, E2 | every D1 window in the evaluation set, taken or not | 227 out-of-fold | 94 | (1{take} - q) w_m |

For B1 and D1 the entry session is included in the sum because its lr carries the entry cost. The rule and C1 hold
the same 1x fund outside windows, so their daily differences are exactly 0 there.

### 7.2 The per-episode statistics

- **All variants.**
  - Mean d̄, standard deviation s_d (ddof 1), t = d̄ / (s_d / sqrt(n)), and one-sided p = P(T_{n-1} >= t).
  - The most influential episode is the one with the largest d_e. The mean and t are recomputed without it.
  - Episode bootstrap: i.i.d. over episodes, B = 9,999, 90% percentile interval.
  - Sensitivity S6: Newey-West(3) standard errors on the sequence of episodes.
- **C1y (exact control, leg level).**
  - For episode i, let g_i(tau) be the 3x leg's log growth from its purchase at the entry close (cost included) to
    B1's exit close, if it is sold at the close of session tau (1 <= tau <= 5) and the proceeds sit in cash.
  - Let g_i^TP be the same under the take-profit, and tau_i its realized holding time. tau_i is the fill session,
    or 5 if the limit was never filled.
  - The control is the Rao-Blackwellized mean over the episodes' realized holding times:
    c_i = (1/n) sum over j of g_i(tau_j).
  - d_i = g_i^TP - c_i.
  - The deterministic matched T (the integer closest to the mean of tau_j) is reported as g_i^TP - g_i(T).
- **E1, E2.**
  - w_m is D1's d_m for window m, and q is the share of evaluation windows the model takes.
  - d_m = (1{take_m} - q) w_m, so that the sum over m of d_m = (sum of w over the taken windows) - q (sum of w over
    all windows). That is the excess over the mean of every same-size random subset.
  - A permutation p comes from 9,999 random same-size subsets.
  - Reported beside it: the excess over C1, 1{take_m} w_m.
- **MAP.** The per-cycle t is the superiority statistic. The adoption test uses the daily series (section 7.3).

### 7.3 Statistics on daily series

These are used for adoption (non-inferiority), the program-level tests and reporting.

- delta_t = lr_rule,t - lr_ctrl,t, annualized as 252 x mean(delta).
- Newey-West t with the Bartlett kernel and 21 lags; 63 lags in sensitivity S6 (`letf_engine.newey_west_t`).
- Stationary bootstrap (Politis-Romano) with mean block 21 (63 in S6), B = 9,999: a percentile interval and a
  one-sided p (`letf_engine.excess_stats_many`).

### 7.4 Multiple testing (K = 7)

- **Holm (the decision).**
  - Every variant's primary superiority p is in one Holm family of m = 7, at DEV and at HOLDOUT. A variant not read
    on HOLDOUT gets p = 1.
  - Adjusted p_(i) = max over j <= i of min(1, (m - j + 1) p_(j)).
  - Variant k passes if its adjusted p <= alpha_k = P(T_{n_k - 1} >= 2): the owner's t >= 2 at its own degrees of
    freedom, the repo's convention [LEVERED §12].
  - The family-wise error is at most the largest alpha_k: 0.035 at 12 episodes, 0.024 at 95.
  - First-step t thresholds:

    | df | 11 | 12 | 16 | 17 | 74 | 94 | 154 | 226 |
    |---|---|---|---|---|---|---|---|---|
    | t, m = 7 | 3.10 | 3.06 | 2.97 | 2.96 | 2.77 | 2.76 | 2.75 | 2.74 |
- **Benjamini-Hochberg** at q = 0.10 on the same p-values (secondary, reported).
- **DSR.** `fearsignal.trading.multitest.deflated_sharpe(x, sr_trials, N=7)` per variant, where:
  - x is the variant's daily delta against C1 on the common window 2000-01-03..2018-12-31;
  - sr_trials holds the 7 per-session Sharpe ratios of those series.
- **PBO by CSCV** with S = 16 (`multitest.pbo_cscv(M, S=16)`; M is sessions x variants of daily delta against C1):
  - MAP family (A1, A2) on 1990-01-02..2018-12-31;
  - META family (E1, E2) on 2000-01-03..2018-12-31;
  - the whole program (7 variants) on the common window.
- **Reality Check and SPA.**
  - Matrix: the daily deltas of the K = 7 variants on the common window, against C1 and, separately, against C2.
    For each, run `fearsignal.spa.spa_calibrated(d, block=21.0, B=999, R=999, variance="sb", studentize="fixed",
    seed=SEED+400 or SEED+401)`.
  - The plain SPA_c is 2-2.6 times oversized on this project's data, so the calibrated version is the one read
    [THEORY §8.2; spa.py docstring].
  - White's Reality Check p is the SPA_u p of `spa.spa` with the same inputs and B = 9,999.
  - At HOLDOUT the same is run over the finalists.
- **StepM** (`multitest.stepm`, alpha 0.10, block 21, B = 9,999). Reported.
- **The best of 7 null rules.** E[max z] = 1.387, which is 0.241/yr on 33 years, 0.258/yr on 29 and 0.318/yr on 19
  (THEORY formula 8.1).

### 7.5 Seeds

SEED = 20261218, the ENGINE's. Every random draw uses `numpy.random.default_rng(SEED + offset)`.

| Offset | Use |
|---|---|
| 100 + i | C4 random placement (variant index i = 1..7) |
| 200 + i | episode bootstrap |
| 300 + i | stationary bootstrap |
| 400, 401 | SPA_c against C1 and against C2 |
| 450 | StepM |
| 500..504 | E2 networks |
| 600 | E1 |
| 700 + i | C4-META permutations |

### 7.6 Power and exactness

**Power at the first Holm step on HOLDOUT** (m = 7; noncentral t). The value at m = 1 is in brackets.

| n (variants) | SR_e 0.09 | 0.15 | 0.24 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|---|
| 12 (A1, A2) | 0.01 (0.06) | 0.02 (0.09) | 0.03 (0.15) | 0.05 (0.20) | 0.14 (0.42) | 0.31 (0.67) | 0.53 (0.86) |
| 18 (B1, C1y) | 0.01 (0.07) | 0.02 (0.10) | 0.04 (0.18) | 0.07 (0.25) | 0.24 (0.56) | 0.52 (0.83) | 0.79 (0.96) |
| 95 (D1, E1, E2) | 0.03 (0.13) | 0.10 (0.30) | 0.34 (0.63) | 0.57 (0.82) | 0.98 (1.00) | 1.00 | 1.00 |

**Smallest SR_e detectable on DEV:**

| Variant | n | SR_e for t = 2 | SR_e for the screen (p <= 0.10) |
|---|---|---|---|
| A1 | 43 | 0.30 | 0.20 |
| A2 | 56 | 0.27 | 0.17 |
| B1, C1y | 75 | 0.23 | 0.15 |
| D1 (clean) | 155 | 0.16 | 0.10 |
| E1, E2 (out-of-fold) | 227 | 0.13 | 0.085 |

**The C5 control is exact (synthetic check).**
- Setup:
  - 4,000 batches of 75 i.i.d. episodes;
  - a 3x leg with a +7.5% limit, a 5-session window and proceeds to cash;
  - an overnight gap holding 30% of the variance;
  - an intraday high drawn from the Brownian-bridge maximum;
  - premium 5%, rf 3%, sigma 18%, 25% or 35%.
- Under GBM and under Merton jumps (3 a year, mean -2%, sd 3%):
  - the mean of d_i is within +-0.005 of the per-episode standard deviation;
  - P(t >= 2) is 0.017-0.026 against a nominal P(T_74 >= 2) = 0.0246.
- The only inexact term is the 3x return from the fill to that session's close, which the take-profit forgoes. It
  is bounded by one session of drift per fill.

---

## 8. DEV stage: kill rules and finalists

### 8.1 What is computed on DEV (after the freeze)

For every variant:
- G and the primary statistic;
- every control;
- every secondary metric;
- the calm, volatile, tercile, trend and yearly splits;
- twice the costs and the low costs;
- sensitivities S1-S14;
- DSR, PBO, SPA_c, StepM, and the Holm and BH flags.

Every computed variant, sensitivity included, is logged with `letf_engine.register_trial` (with its spec hash and a
`role` field: registered or sensitivity). Only the 7 registered variants count in K. A sensitivity used to change any
decision would become a trial and raise K by amendment.

### 8.2 Kill rules

Any one rule kills a variant. Each uses the variant's DEV window from section 3.1.

| Rule | Kills a variant when |
|---|---|
| K1 episodes | it has fewer than 12 DEV episodes |
| K2 sign | the primary DEV estimate is <= 0. MAP: the superiority t is below -1.0, since MAP's route is adoption. E1, E2: also when the excess over C1 is <= 0 |
| K3 costs | at twice the costs the primary DEV estimate is <= 0. MAP: at twice the costs the non-inferiority lower bound (estimate - 1.645 SE) is below -2%/yr |
| K4 influence | the mean of d_e without the most influential episode is <= 0 |
| K5 regime harm | the calm or the volatile regime has t <= -2.0, counting only regimes with at least 6 episodes (MAP: at least 504 sessions; session-level daily delta) |
| K6 timing controls | B1, D1: the estimate against C3 is <= 0, or the C4 p is above 0.5. MAP: the circular-shift p is above 0.5 |
| K7 mechanism (MAP) | next-session realized volatility in the high state is below 1.5 times the calm state's, with states read at the previous close |
| K8 degenerate filter (META) | the out-of-fold take share q is outside [0.1, 0.9] |

**Why K5 is not a plain sign rule.** A strict sign rule on DEV would kill true effects too often. For B1's 19 calm
VIX-state episodes at a true SR_e of 0.25, P(negative sign) is about 0.14. The sign requirement is applied at
HOLDOUT (section 9.3), following LEARNED §4 lesson 14 and THEORY §9.3.

### 8.3 Finalists (at most 5)

1. **Superiority candidates.** Alive variants other than MAP with all of:
   - a primary DEV one-sided p <= 0.10;
   - a projected HOLDOUT episode count >= 12 (the DEV rate x 7.9 years).

   They are taken in this order:
   1. D1;
   2. B1;
   3. C1y, only if B1 is a finalist;
   4. one META variant: the one with the larger DEV primary t (E1 on a tie).

   So there are at most 4.
2. **Adoption candidates.** Alive MAP variants in the order A1, A2, at most 2.
3. **Filling the slots.** Superiority candidates come first, in order. Adoption candidates fill the remaining slots
   up to 5.

The order is fixed now by expected HOLDOUT power (section 7.6), not by DEV results.

**FINALISTS.json** is written once, after the DEV report and before any HOLDOUT read. For each finalist it records:
- id, spec_hash, family and route (superiority or adoption);
- the primary control and statistic;
- the DEV summary;
- `live_hook`: {module, function, sha256, inputs} [LIVE §16];
- `holdout_passed` and `label`, filled at the read.

Its sha256 is recorded in the trial registry. The guard then allows the HOLDOUT read and logs it.

---

## 9. HOLDOUT: the one read

### 9.1 Before the read

- PREREG_LETF.md is frozen and its sha256 recorded.
- EVAL has passed its equivalence tests (section 4.7).
- FINALISTS.json exists.
- No HOLDOUT number has been computed by anyone.

The disclosed console slips of the data build are listed in section 13 [DATA §14].

### 9.2 What is computed (once)

For each finalist, on 2019-01-02..2026-11-27, with episodes fully inside:
- the primary statistic, its Holm-adjusted p (m = 7; variants that were not read have p = 1) and BH;
- the mean and t without the most influential episode;
- everything in section 8.1 except new sensitivities;
- each of these separately for 2019-01-02..2021-12-31 and 2022-01-03..2026-11-27.

Over the finalists:
- the calibrated SPA_c against C1 and against C2;
- StepM.

**Tracking check of the vehicle** [THEORY A.1]. These are tracking statistics, not performance:
- SPY, SSO, UPRO and SPXL against the 1x, 2x and 3x synthetic funds on HOLDOUT dates;
- requirements: slope / L in [0.9, 1.1], R^2 >= 0.95, plus the RMS error and the implied carry;
- a failure is reported beside every result and blocks LIVE sizing until it is explained.

### 9.3 Labels

**Tested** requires all of (a)-(f):
- (a) at least 12 HOLDOUT episodes;
- (b) a Holm-adjusted one-sided p <= P(T_{n-1} >= 2), with m = 7;
- (c) t >= 2 without the most influential episode [PREREG_P §10];
- (d) a positive estimate at twice the costs;
- (e) a positive sign in each of calm and volatile, counting only states with at least 6 HOLDOUT episodes
  [LEARNED §4 lesson 14];
- (f) for MAP and META, a family PBO on DEV <= 0.5 [LEVERED §12].

**Promising:** a positive HOLDOUT estimate that misses any of (a)-(f).

**Failed:** a HOLDOUT estimate <= 0.

**Flags, reported with any label:**
- the HOLDOUT estimate is more than 2 standard errors of the difference below the DEV estimate;
- the clean (2019-21) and semi-clean (2022-26) parts have opposite signs.

### 9.4 The adoption route for MAP finalists

A MAP finalist is **adopted (non-inferior)** if all of these hold:
- (i) the pooled DEV + HOLDOUT non-inferiority z = (estimate + 0.02) / SE_NW21 >= 1.645 against C1, with Holm over
  the MAP finalists at 0.05;
- (ii) the HOLDOUT annualized excess is at least the DEV excess - 2 sqrt(SE_DEV^2 + SE_HO^2);
- (iii) HOLDOUT next-session volatility in the high state is at least 1.5 times the calm state's;
- (iv) its 2022-26 part is reported separately.

These are THEORY A.4 (i)-(iv), with (vi), the one-session delay, built into the rule. If both MAP finalists pass,
A1 is adopted.

An adopted map is labeled "promising (non-inferior)". It is "tested" only if it also meets section 9.3. In LIVE an
adopted map fills informational rows. It is sized only after promotion (section 10.6) [D2 §4.8].

### 9.5 Reporting

For each finalist the report gives:
- the result table with every control;
- the calm and volatile split with episode counts;
- terciles, trend state and years;
- the two HOLDOUT sub-periods;
- the spray variant;
- the sensitivities.

The report states the label and the reason for every failed condition.

---

## 10. The LIVE forward log

### 10.1 Which rules

Every finalist labeled "tested", "promising" or "adopted" at HOLDOUT has rows. "Failed" rules have none.

- Until FINALISTS.json exists, the LIVE runs keep `rule_status = "no tested rule yet"` [LIVE §16; D2 §4.8].
- Rows are informational ("rule <id> informational (not sized)") until the rule is "tested" or promoted (section
  10.6). After that it is "rule <id> sized".

### 10.2 File and rows

- **One file per run:** `outputs/fy/rules/<run_id>.csv` [D2 §4.8]. It is written by the LIVE runner (fyl_hook) and
  sealed with the run, before the decision close.
  - The am run and the pre-3:25pm run each write their own file [LIVE §5].
  - The record run is the one LIVE §5.3 names.
- **One row per rule and fund:** for each active rule, the SPX 1x and 3x funds, plus the spray funds when the spray
  is the implementation.
- **Nothing is edited after sealing.** Grading writes `outputs/fy/rules/graded/<run_id>.csv` (append-only), keyed
  by row_id.

### 10.3 Columns

| Column | Definition |
|---|---|
| row_id | sha256 of (run_id, rule_id, fund) |
| run_id, run_slot | as in LIVE §9; slot = am or pm |
| asof_close | the last close the decision uses |
| decision_session | the session at whose close the order is placed |
| rule_id, rule_version | the variant id; spec_hash (sha256 of the canonical JSON of its registered parameters, `letf_engine.spec_hash`) |
| prereg_sha256, finalists_sha256, hook_sha256 | hashes of PREREG_LETF.md, FINALISTS.json and the hook module |
| rule_status, label | the LIVE status string; the HOLDOUT label |
| convention | primary (t + 1), or 3:25pm when the pm run trades at the same close |
| fund, fund_role, L | ticker; 1x, 3x or cash; leverage |
| state inputs | vix_prev, rv21_prev, ret_prev, sma200_ratio_prev, trigger, in_window, window_exit_session, p_meta (META) |
| decision | buy, sell, hold or none (F) |
| e_target, w_target, w_held | target exposure of the book, the fund's target weight, the weight held before the trade |
| tp_px, tp_pct | resting limit price on the fund and its percent; empty without a take-profit |
| stop_px | empty (no stops are registered) |
| horizon_sessions h | 5 (B1, C1y), 4 (D1, E), 21 (MAP) |
| time_out_session | the session of the scheduled exit |
| p_tp_first, p_stop_first, p_timeout | the model's probabilities (section 10.4); p_stop_first = 0; empty without a take-profit, with p_timeout = 1 |
| e_log_growth | the model's expected log growth of this fund position from the decision close to the horizon (section 10.4) |
| sigma_used, nu_used | the model's inputs (annual) |
| outcome fields (graded file) | exit_session, exit_reason (tp, tp_gap, time), realized_log_growth, realized_excess_vs_C1, tp_hit, brier_tp, logscore_tp, graded_at |

### 10.4 The model behind the probabilities

The model is closed-form, so every value can be reproduced exactly.

- **Volatility.** sigma = sqrt(252 v_t), where v_t is the EWMA of squared ^GSPC daily log returns (alpha = 0.06,
  i.e. lambda = 0.94; the pandas `ewm(alpha=0.06, adjust=False)` recursion over the last 1,000 sessions). In LIVE
  the live proxy of LIVE §4.3 is used.
- **The fund's log drift.**
  - nu = L (r + p) - ((L - 1) r + c_L) - L^2 sigma^2 / 2 per year, with the prior premium p = 0.05.
  - r is the T-bill rate at asof_close, and c_L the registered carry.
  - The fund's volatility is |L| sigma.
- **Take-profit probability.** The limit is monitored continuously. For a level a = log(1 + tp_pct) and T = h / 252:

  p_tp_first = Phi((-a + nu T) / (|L| sigma sqrt(T))) + exp(2 nu a / (L sigma)^2) Phi((-a - nu T) / (|L| sigma
  sqrt(T))).
- **Expected log growth.**
  - E[min(tau, T)] is the integral from 0 to T of (1 - P_hit(u)) du, by Simpson's rule on 201 points.
  - With a take-profit: e_log_growth = nu E[min(tau, T)] + r (T - E[min(tau, T)]). This is Wald-exact under the
    model.
  - Without one: nu T.
- **Model version.** `fy-rule-prob-1.0`. If LIVE_LETF's model fy-fc-1.0 is later amended to cover a rule's exit, its
  probabilities may be added in extra columns and graded too.

### 10.5 Grading

After the horizon ends, the resolver fills the graded file from the actual fund bars. It uses adjusted closes and the
actual opens and highs for take-profit fills, as in ENGINE §4.2.

- tp_hit = 1 if the actual 3x fund's open or high reached tp_px before the time-out.
- brier_tp = (p_tp_first - tp_hit)^2.
- logscore_tp = tp_hit log p + (1 - tp_hit) log(1 - p), with p clipped to [1e-4, 1 - 1e-4].
- realized_log_growth comes from the position's actual path.
- Scores are reported per rule. Calibration is binned in deciles once 50 or more rows with a take-profit exist.

### 10.6 Promotion to "sized"

A rule that is not "tested" can be promoted on LIVE episodes under the owner's rule:
- at least 12 episodes;
- t >= 2 after correction;
- t >= 2 without the most influential episode [PREREG_P §10].

Episode definitions are those of section 7.1.

- **Looks.** Five, at 12, 18, 24, 36 and 48 LIVE episodes.
- **Boundary.** A constant boundary on t keeps the false-positive rate at 0.025 across the looks and across the m_L
  rules logged. It was simulated here with i.i.d. normal episodes and 1,000,000 replications:

  | m_L | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|
  | t boundary | 2.65 | 2.99 | 3.20 | 3.34 | 3.46 |

- **Why not the literal rule.** Applying the literal t >= 2 at every look would give false positives 8.2% of the time
  (simulation).
- **Power.** At SR_e 0.3 a single rule is promoted by 48 episodes with probability 0.38; at 0.5, with 0.83.
- **On promotion,** the sizing layer of section 6.2 applies, and promotion.json records it [LIVE §11.5].

---

## 11. Sensitivities (not in K; never used to select; reported for every variant on DEV and every finalist on HOLDOUT)

| ID | Change |
|---|---|
| S1 | the 3:25pm convention: exec_lag 0, and E's features at s |
| S2 | low costs (section 4.3). Twice the costs is part of K3 and the labels |
| S3 | the rate multiplier 0.75 (L - 1) [DATA R9]. Financing becomes 0.75 (L - 1) rf, and the carry becomes c' = c + 0.25 (L - 1) x the mean rf over 2009-01-02..2018-12-31, which keeps the mean charge over the funds' DEV lives |
| S4 | NAV-based carry: c - 0.0025 for the 2x and 3x funds [DATA] |
| S5 | the swap spread [DATA R15]: (L - 1) x 0.0036 added to c for sessions before 2007-01-01 |
| S6 | Newey-West 63 lags, bootstrap block 63, and Newey-West(3) on episodes |
| S7 | D1 on the full DEV (1986-2018, 395 windows) |
| S8 | the spray 25%-cap variant (section 6.3) |
| S9 | resets on the last session of each month instead of the first |
| S10 | the VIX from FRED VIXCLS instead of `load_vix()`, rounded the same way. On DEV it leaves the A1 state unchanged; the levels differ on 10 days, which can touch META's features and the calm/volatile labels |
| S11 | C1y restricted to sessions from 1994-07-28, where opens are continuous |
| S12 | the cash base for B1, D1, E1 and E2: exposure 0 -> 1 in windows, cash otherwise (the owner's literal F) |
| S13 | 1x expense 0.20%/yr instead of 0.09% |
| S14 | C4 for MAP over every offset (step 1) instead of step 10 |

---

## 12. Registry, freeze and amendments

- **Before the freeze.** This draft is merged with the others into PREREG_LETF.md, reviewed by the skeptic panel and
  frozen with its sha256 [task #133].
- **After the freeze**, before the DEV runs:
  - EVAL is built and passes its equivalence tests on synthetic markets (section 4.7);
  - every target passes the future-perturbation check.
- **Trial registry.** Every computed variant and sensitivity is appended to research/fy/results/trials.jsonl via
  `register_trial` [ENGINE §9]. K counts the registered variants only (section 8.1).
- **Amendments** are dated and appended, and each states whether any real-data result had been seen.
  - Before the HOLDOUT read, only bug fixes and the replacement of the assumed costs by measured ones are allowed.
  - A new variant raises K and the Holm m for the HOLDOUT read.
  - After the read, nothing in the finalists' definitions changes. A new idea is a new pre-registration, tested
    forward in LIVE.

---

## 13. Threats to validity and disclosures

- **Semi-clean HOLDOUT.** Earlier studies looked at 2022-26, though for single-stock funds, options and model 1, not
  for S&P 500 timing. The sub-period is reported separately and flagged when its sign differs.
- **Published effects.**
  - TOM's DEV months before 2006 are in the published sample, so the kill uses the clean months.
  - The size expected after publication is 42% [THEORY A.5].
- **Repo priors.** No entry signal has survived a locked read here, and exits alone added no edge [LEARNED §0, §4
  lessons 1, 2, 5]. The low power stated in section 7.6 is the honest consequence.
- **Assumptions:**
  - the 5% premium (used only in formulas, in the LIVE probability model and in the V2 caps);
  - the primary costs;
  - the 1x expense ratio;
  - the 1x expense of the spray's non-SPX sleeves.
- **Synthetic vehicle.**
  - The carries were fitted after 2006 [DATA R13].
  - The rate multiplier and the swap spread are not modelled (S3, S5).
  - Close-based carry runs above NAV-based carry (S4).
  - The vehicle is checked against actual funds at HOLDOUT (section 9.2).
- **Early opens.** Opens are missing before 1993 (section 3.4). The bias is conservative for C1y. S11 tests it.
- **Hygiene slips of the data build**, console only and neither saved nor used [DATA §14]:
  - LIVE-window ProShares NAVs printed by a probe;
  - SMH, SOXX, ^SOX, SOXL and NVDA closes for 2026-11-16..27 printed during a QA check. None concerns the S&P 500
    rules here except as general market context.
- **This draft's own refused call:** section 1.
- **Owner's vehicles left out.** Sector and single-stock vehicles are excluded from K (section 5.6). That narrows what
  the program can conclude about them.

---

## 14. Open questions

1. **Costs.** Measure the quoted half-spreads of SPY, UPRO, SPXL and SSO (and of DIA, IWM, MDY, UDOW, URTY and UMDD
   for the spray) before the freeze, and replace the assumed 2/5 bp if larger.
2. **Holm across all K at HOLDOUT** (m = 7, as instructed) is strict. A fixed-sequence test in the order of section
   8.3 would have more power. The panel should choose one before the freeze, never both.
3. **D1's screen on clean months only** (155 windows) loses the 240 earlier windows. Full DEV is reported (S7). Is
   that right?
4. **Restoring excluded variants.** The panel may restore the trend map, the Kelly map or THEORY's -3% trigger. Each
   raises K, and the -3% trigger cannot reach "tested" for lack of HOLDOUT episodes.
5. **The spray's role.** If the owner's 25% cap binds in LIVE, the spray is the only form that can be traded. Should
   its HOLDOUT result be a pass condition rather than a report?
6. **EVAL and the engine.** letf-engine-1.1 must express the 1x fund (FundSpec L = 1) and the overlay mechanics.
   Confirm before the freeze that the equivalence cases of section 4.7 are expressible there.
7. **META's design.** The feature set, the 0.5 threshold, the absence of class weights and the 21-session embargo.
8. **B1's episode definition.** The first trigger in 21 sessions, non-chaining over raw trigger days.
9. **Combining rules in LIVE** (section 6.4) when several finalists are on at once.
10. **The R9 refit** in S3 holds the mean charge over 2009-2018 fixed. Is that the refit R9 intended?
11. **The 1x expense ratios** of the spray's DJI, RUT and MID sleeves (0.20%/yr assumed, unsourced).
12. **The LIVE probability model.** A closed-form GBM at the 5% prior, against LIVE_LETF's fy-fc-1.0.
13. **Base exposure.** Base 1 (Kelly about 1 for the S&P 500) against a cash base (the owner's literal F; S12).
14. **The VIX same-close convention** is a look-ahead. It is kept only as a sensitivity (S1).
15. **The LIVE look boundaries** (2.65-3.46) are stricter than the owner's literal t >= 2 at every look. Confirm with
    the owner.
16. **Ties at the VIX cut points (for the merged pre-registration).** Any draft that compares `load_vix()` values
    with 17.4 or 20.74 without rounding gets a different A1-type state: 87 against 83 DEV changes (section 5.1).
    The merged PREREG should state one tie rule for every VIX threshold. This draft rounds to 2 decimals and lets a
    close at a cut point change nothing.

---

## Appendix A. DEV descriptive inputs (no performance numbers)

These were computed for this draft on DEV dates only, from `load_bars("^GSPC")`, `load_vix()` and the SPX synthetic
calendar. The states are read at the close of t - 1 and label session t. "Next-session volatility" is the standard
deviation of the session's log return times sqrt(252).

### A.1 States

| State variable | Window | Calm share | Next-session vol, calm | Next-session vol, volatile | Ratio | Changes a year | Spells per state | Mean spell (sessions) |
|---|---|---|---|---|---|---|---|---|
| VIX hysteresis 20.74 / 17.40 on the rounded VIX (A1) | 1990-2018 | 0.562 | 10.67% | 23.66% | 2.22 | 2.86 | 42 / 42 | 87.0 |
| RV21 hysteresis 0.1595 / 0.1310 on log returns (A2) | 1986-2018 | 0.597 | 12.02% | 24.44% | 2.03 | 3.30 | 55 / 55 | 75.6 |
| ^GSPC above its 200-session average (not registered) | 1986-2018 | 0.753 | 13.26% | 28.06% | 2.12 | 6.63 | 110 / 110 | 37.8 |

- The A1 row reproduces THEORY's independent figures to within 0.01 point: a calm share of 0.562, 2.86 changes a
  year and 10.66% / 23.67% [THEORY §9.1].
- An earlier pass of this draft compared the unrounded `load_vix()` values with 17.4 and found 3.00 changes a year.
  Section 5.1 explains the tie, and why the rounding is registered.
- Under the primary convention the state at the close of t - 2 labels session t. The volatilities are then:
  - A1: 10.72% / 23.64% (ratio 2.20);
  - A2: 12.17% / 24.33% (ratio 2.00);
  - trend: 13.32% / 27.97%.

  Sections 5.1 and 6.2 and Appendix A.3 use these.

**Half-Kelly continuous map (not registered).** Exposure min(3, 0.5 x Kelly(sigma_EWMA)) at the 5% prior with a
0.25 no-trade band:
- exposure below 1 on 40.0% of sessions and at 3 on 6.6%;
- 25.9 exposure changes a year, 9.43 units of exposure traded a year;
- 50 levered spells;
- next-session volatility 11.73% when e > 1 and 24.72% when e < 1.

### A.2 Trigger episodes (an episode is a trigger day with no trigger in the 20 sessions before it)

| Trigger | Episodes 1986-2018 | Episodes 1990-2018 | Trigger days 1986-2018 |
|---|---|---|---|
| ^GSPC down 2% or more | 75 | 64 | 287 |
| down 2.5% or more | 51 | 44 | 153 |
| down 3% or more | 37 | 30 | 91 |
| down 4% or more | 17 | 11 | 40 |
| down 5% or more | 9 | 6 | 21 |
| VIX above 25 | n/a | 35 | 1,251 |
| VIX above 30 | n/a | 24 | 585 |
| VIX above 40 | n/a | 9 | 168 |

- **Expected HOLDOUT episodes** are the DEV rate x 7.9 years (29 years for the VIX):
  - down 2%: 18.0, P(N >= 12) 0.94;
  - down 2.5%: 12.2, 0.56;
  - down 3%: 8.9, 0.18;
  - VIX above 30: 6.5, 0.04.
- **B1's 75 episodes by state at the trigger:**
  - RV21 state: calm 39, volatile 36;
  - trend: above 54, below 21;
  - VIX hysteresis (64 from 1990): calm 18, high 46;
  - VIX tercile (from 1990): low 0, middle 21, high 43.
- No B1 episode crosses DEV_END.
- The 5-session standard deviation of the S&P 500 in the top VIX tercile is 3.63%.

### A.3 Formula values for the maps (assumed 5% premium; DEV states, primary convention; THEORY formula 8.3)

| Map vs fixed 1x | Excess | Tracking error | t DEV | t HOLDOUT | t pooled | Average exposure | Cost/yr (2/5 bp) | Non-inferiority P(pass): true / 0 / -2% |
|---|---|---|---|---|---|---|---|---|
| A1 VIX hysteresis 2/1 | +1.33% | 8.04% | 0.89 | 0.47 | 1.01 | 1.562 | 0.100% | 0.79 / 0.45 / 0.05 |
| A2 RV21 hysteresis 2/1 | +1.12% | 9.41% | 0.68 | 0.33 | 0.76 | 1.597 | 0.116% | 0.65 / 0.39 / 0.05 |
| trend 2/1 (not registered) | +1.08% | 11.56% | 0.54 | 0.26 | 0.60 | 1.753 | 0.232% | 0.47 / 0.30 / 0.05 |
| half-Kelly (not registered) | +1.39% | 13.32% | 0.60 | 0.29 | 0.67 | 1.424 | at most 0.33% | 0.43 / 0.25 / 0.05 |

How the columns were computed:
- **Excess and TE.** Excess = sum over s of pi_s [g(e_s; sigma_s) - g(1; sigma_s)], with
  g(e; sigma) = r + e p - e^2 sigma^2 / 2 - mix_cost(e), where:
  - mix_cost(e) = e x 0.0009 for e <= 1;
  - mix_cost(e) = w3 (2 s + 0.009) + w1 x 0.0009 above 1, with s = 0.5% [THEORY "Notation"].
  - TE = sqrt(sum over s of pi_s (e_s - 1)^2 sigma_s^2).
- **Trading cost** = changes a year x 0.5 (c_1x + c_3x) per unit change. Resets are excluded.
- **Non-inferiority.** Pooled years: 33 + 7.9 (29 + 7.9 for A1). Pass if the estimate > 1.645 SE - 0.02.
- **Convention.** The primary one: the state, or the half-Kelly exposure, at the close of t - 2 labels session t.
  When the close of t - 1 labels session t instead, the rows are:
  - A1 +1.34%, TE 8.00%;
  - A2 +1.15%, TE 9.29%;
  - trend +1.10%, TE 11.50%;
  - half-Kelly +1.44%, TE 13.37%.

### A.4 Turn-of-month windows and sessions

- **Windows fully inside DEV:** 395. By entry date:
  - 2006-2018: 155;
  - 2000-2018: 227;
  - 1990-1999: 120.
- **Months:** DEV 396; 2006-2018 156; 1990-2018 348.
- **Sessions on the SPX synthetic calendar:**

  | Window | Sessions |
  |---|---|
  | 1986-01-02..2018-12-31 | 8,318 |
  | 1990-01-02..2018-12-31 | 7,307 |
  | 1992-01-02..2018-12-31 | 6,801 |
  | 2000-01-03..2018-12-31 | 4,779 |
  | 2006-01-03..2018-12-31 | 3,271 |

### A.5 Data quality

- **SPX_L+3 synthetic open:**
  - missing on 1,072 DEV sessions, with the last on 1999-08-02;
  - share missing by year: 1986 72.7%, 1987 36.4%, 1988 18.6%, 1989 82.5%, 1990 78.7%, 1991 70.4%, 1992 58.3%,
    1993 4.7%, 1994 0.8%, 1998 0.4%, 1999 0.4%;
  - continuous from 1994-07-28;
  - equal to the previous close on at most 4.0% of sessions in any year.
- **^GSPC's own open equals the previous close on:**
  - 95-98% of sessions in each year 1996-2005;
  - 42.6% in 2006 and 15.5% in 2007;
  - 0-26% from 2008.
- **^GSPC's highs and lows** are informative throughout: high = max(open, close) and low = min(open, close) on at
  most 5.1% of sessions in any year.
- **Other broad keys:**

  | Key | First synthetic session | Open missing (share of DEV) | Last missing open |
  |---|---|---|---|
  | DJI | 1992-01-03 | 5.0% | 1998-01-14 |
  | RUT | 1987-09-11 | 28% | 2002-03-04 |
  | MID | 1981-01-05 | 30.1% | 2010-09-27 |
  | NDX | 1985-10-02 | 35.5% | 1999-03-10 |
- **Rates:** DEV rf is entirely FRED DTB3.

### A.6 How the inputs were computed (scratch scripts, not committed)

1. Load ^GSPC closes from its first bar (1928-01-12), the VIX and the SPX_L+3 synthetic file through 2018-12-31
   with the guarded loaders.
2. Daily log returns of ^GSPC. RV21 is the rolling standard deviation (ddof 1, 21 log returns) times sqrt(252).
   SMA200 is the rolling mean of 200 closes. The half-Kelly map's sigma_EWMA is sqrt(252 x EWMA of squared simple
   returns), alpha 0.06.
3. Hysteresis states by the recursion of section 5.1: 1 above the upper cut, 0 below the lower cut, unchanged in
   between, calm at the start. A1 uses the VIX rounded to 2 decimals; A2 uses RV21 in double precision. (An
   earlier pass compared the unrounded VIX; section 5.1.)
4. Each session t is labeled with the state at t - 1, and for the primary-convention values with the state at
   t - 2. Next-session volatility is the standard deviation of the log returns in each label times sqrt(252).
   Spells are maximal runs of a state. Changes a year = changes / (sessions / 252).
5. Episodes: a trigger at t with no trigger in t - 20..t - 1, counted inside the window.
6. Turn-of-month windows from the session calendar, counted when both the entry and exit closes are inside the
   window.
7. Formula values by A.3 with the state shares pi_s and volatilities sigma_s from step 4. Power by noncentral t.
   E[max z] by THEORY 8.1.
8. The Y control and the LIVE boundaries by simulation (sections 7.6 and 10.6), with scratch seeds SEED + 800 and
   SEED + 700/701. These were one-off draft computations; the registered offsets of section 7.5 apply to the
   registered runs.

---

## Appendix B. Formulas

- **Annualized log growth:** G = 252 x mean(lr).
- **Per-episode t:** d̄ / (s_d / sqrt(n)), with df n - 1.
- **Owner's level:** alpha(df) = P(T_df >= 2).
  - df 11: 0.0354; df 17: 0.0309; df 74: 0.0246; df 94: 0.0242.
- **Holm.** Adjusted p_(i) = max over j <= i of min(1, (m - j + 1) p_(j)), with m = 7.
- **Non-inferiority.** z = (estimate + M) / SE with M = 0.02/yr; pass if z >= 1.645.
- **Years to reach t = 2:** (2 TE / excess)^2 [THEORY §8.3].
- **Best of K null rules:** E[max z] = (1 - gamma) Phi^-1(1 - 1/K) + gamma Phi^-1(1 - 1/(K e)), with
  gamma = 0.5772 [THEORY §8.1]. At K = 7 it is 1.387.
- **Kelly with the spread kink** [THEORY §2.3, Verification]: Kelly = p / sigma^2 if that is <= 1;
  (p - s) / sigma^2 if that is >= 1; otherwise 1.
- **First passage of a Brownian motion with drift nu and volatility s to a level a by T:**
  Phi((-a + nu T) / (s sqrt(T))) + exp(2 nu a / s^2) Phi((-a - nu T) / (s sqrt(T))).

---

## Appendix C. Algorithms

### C.1 EVAL (one session)

```
inputs per session t: F1[t] (1x close); O3[t], H3[t], F3[t] (3x open, high, close); G[t] (cash index);
                      target[t] (exposure decided for this close, already lagged by the convention);
                      exit_due[t], reset_day[t], window_open[t]; tp_price (or None)
state: u1, u3 (units), C (cash), pending = 0

# 1. intraday take-profit on the 3x leg
if tp_price is not None and u3 > 0:
    px = O3[t] if O3[t] >= tp_price else (tp_price if H3[t] >= tp_price else None)   # missing O3 = F3[t-1]
    if px is not None:
        pending = u3 * px * (1 - k3); u3 = 0; tp_price = None; record tau = sessions since entry
# 2. cash interest, then pending proceeds (no interest on session t)
C = C * G[t] / G[t-1] + pending; pending = 0
# 3. pre-trade book
V = u1 * F1[t] + u3 * F3[t] + C
# 4. close trades
if exit_due[t] or target[t] != current_target or (reset_day[t] and not window_open[t] and current_target > 1):
    w1, w3, wc = weights(target[t])            # section 4.1
    sell every fund above its target value: C += sold * (1 - k_f)
    buys b_f = target value - current value; cost = sum b_f * (1 + k_f)
    if cost > C: scale every b_f by C / cost
    buy; C -= sum b_f * (1 + k_f); current_target = target[t]
    if this is a C1y entry: tp_price = F3[t] * 1.075
    if exit_due[t]: tp_price = None
# 5. post-trade book and log return
B[t] = u1 * F1[t] + u3 * F3[t] + C;  lr[t] = log(B[t] / B[t-1])
```

After a C1y fill, the target stays at the overlay's level until the scheduled exit. No trade happens until then:
the leg is gone and its proceeds sit in cash. At the exit close the target 1 buys the 1x fund with the cash.

### C.2 Random non-overlapping placement (C4 for B1 and D1)

- Inputs: n windows, each occupying l consecutive sessions (B1: l = 6, the entry session through the exit; D1:
  l = 5), and N valid entry positions.
- Draw y = sort(rng.choice(N - n l + n, size=n, replace=False)), with rng = numpy.random.default_rng(SEED + 100 + i).
- Set start_j = y_j + (j - 1)(l - 1) for j = 1..n.
- This is uniform over all non-overlapping placements.
- Each window's d(s) for every start s is precomputed once, because the in-window log difference does not depend on
  the book's level. A draw's statistic is the sum of d(start_j).
- p = (1 + #{draws >= rule}) / (1 + 9,999).

### C.3 Circular shifts (C4 for MAP)

- For k in {252, 262, ..., <= n - 252}: state'_t = state_{(t + k) mod n} on the window's sessions.
- EVAL the shifted target, with resets on the calendar's own first sessions.
- p = (1 + #{G(k) >= G_rule}) / (1 + number of shifts).
- The set is deterministic, so there is no seed.

### C.4 META walk-forward

```
for Y in 2000..2018:
    test  = windows with entry in year Y (all of D1's windows; December 2018 is excluded, its exit is in HOLDOUT)
    first = index of the first entry session of year Y
    train = windows with entry >= January 1990 and exit_index <= first - 21
    standardize the features on train (mean, sd with ddof 0); fit E1 and E2; predict p on test; take = p >= 0.5
final model (HOLDOUT, LIVE): train = windows from January 1990 with exit on or before 2018-12-31; frozen
```
