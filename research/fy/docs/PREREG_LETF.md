# DRAFT - not frozen

# PREREG_LETF: leveraged index funds, F + y (merged pre-registration)

- **Status.** DRAFT - not frozen. Merged on 2026-12-18 from the two independent drafts
  `research/fy/docs/prereg_drafts/PREREG_LETF_A.md` (statistics-first, K = 7) and `PREREG_LETF_B.md`
  (mechanism-first, K = 22). The orchestrator reviews it with the skeptic panel and freezes it by recording its
  sha256. Until then nothing in it may be run on real data.
- **No test has been run.** Section 1 lists the only real-data work behind this file: data-quality checks and
  descriptive inputs on DEV dates, plus formula and synthetic numbers. No performance number of any rule, of
  buy-and-hold of a fund, or of an index was computed in any window.
- **Money** is expressed per $10,000 staked. No account size, position, balance, broker detail or personal data
  appears here.
- **Options: none.** The owner's instruction of 2026-12-17, verbatim: "Skip options altogether. No need if we are
  spray using leverage indexes." There is no option vehicle and no option data. The only option-derived inputs are
  volatility-index LEVELS (^VIX), as in the repo's model 1.
- **Research only.** Nothing here places, routes, reviews or approves an order.

**Sources** (all read on 2026-12-17/18 from this repository; outside literature is cited only through THEORY, which
fetched and verified it [THEORY §10, Verification V.6]):

| Tag | File |
|---|---|
| [A §x], [B §x] | the two drafts merged here |
| [LEARNED §x] | research/fy/docs/LEARNED.md |
| [THEORY §x], [THEORY A.n] | research/fy/docs/THEORY_LETF.md (A.n is item n of its "Implications", list A) |
| [DATA §x], [DATA Rn] | research/fy/docs/LETF_DATA.md and its review findings R1-R15 |
| [ENGINE §x] | research/fy/docs/ENGINE_LETF.md and research/fy/code/letf_engine.py (letf-engine-1.1) |
| [LIVE §x] | research/fy/docs/LIVE_LETF.md (letf-live-1.0) |
| [D2 §4.8] | research/fy/live_design/D2_decision.md section 4.8 (the rule hook) |
| [PREREG_P §10] | research/edge/PREREG_P.md section 10 (the owner's standing promotion rule) |
| [LEVERED §12] | research/levered/docs/PREREG.md section 12 (the repo's label convention) |

---

## 0. Summary

**K = 8 registered variants in 5 families.** Every one runs on the S&P 500 with the 1x + 3x fund mix as the vehicle
(V1), base exposure 1, and one fixed step of exposure 1 -> 2.

| ID | Family | Rule (one line) | DEV window for the statistic | DEV episodes | Expected HOLDOUT episodes | Primary statistic | Route |
|---|---|---|---|---|---|---|---|
| MAP1 | MAP | exposure 2 while the VIX state is calm, 1 while it is high; high starts at a rounded VIX close above 20.74, ends below 17.40 | 1990-01-02..2018-12-31 | 43 cycles | 12.4 | per-cycle and NW(21) excess over C1 and over C3 (largest p) | adoption (non-inferiority) + superiority |
| MAP2 | MAP | the same with the S&P 500's 21-session realized volatility: high above 0.1595, calm below 0.1310 | 1986-01-02..2018-12-31 | 56 cycles | 14.2 | as MAP1 | adoption + superiority |
| FEAR1 | FEAR | after the first S&P 500 close down 2% or more in 21 sessions, exposure 2 for 5 sessions | 1986-01-02..2018-12-31 | 75 | 18.0 | y_e = d_e - max(0, mu_D): beats not adding and random adds | superiority |
| FEAR2 | FEAR | the same trigger; the add staged in 3 tranches (one per session), each held 5 sessions | 1986-01-02..2018-12-31 | 75 | 18.0 | as FEAR1, with FEAR2's own add structure | superiority |
| Y1 | Y | FEAR1 plus a resting take-profit at +7.5% on the 3x leg; the proceeds sit in cash until FEAR1's exit | 1993-02-01..2018-12-31 | 59 | 18.0 | leg-level excess over the exact time-matched control C5 | superiority |
| TOM1 | TOM | exposure 2 from the close of a month's second-to-last session to the close of the next month's third session | clean windows 2006-01-03..2018-12-31 | 155 | 94 | y_m = d_m - max(0, mu_C) | superiority |
| META1 | META | TOM1's windows, taken only when a gradient-boosting classifier's probability is at least 0.5 | out-of-fold 2000-01-03..2018-12-31 | 227 | 94 | value added over random same-size subsets (permutation p) | superiority |
| META2 | META | the same with a small PyTorch network (5 seeds) | as META1 | 227 | 94 | as META1 | superiority |

**Not tested, adopted by arithmetic, not counted in K** (section 4): V1 the vehicle (1x + 3x mixes, never a 2x fund
or a leveraged fund diluted with cash), V2 the exposure ceiling, V3 the spray rules, V4 tracking checks of every
actual fund used. The owner's "spray" enters in two places: staging over time is a tested variant (FEAR2), and
spreading across funds is reported for every variant in two basket forms (SPRAY-BROAD, SPRAY-SEC) and
implemented in LIVE through V3 (sections 4.4, 6.3).

**Inference** (section 7). One Holm family over all K = 8 variants, at DEV (reported) and at the single HOLDOUT read
(decision; variants not read on HOLDOUT enter with p = 1). A variant passes at an adjusted one-sided p at or below
P(T_{n-1} >= 2), the owner's t >= 2 at its own degrees of freedom [LEVERED §12; PREREG_P §10]. Also: the deflated
Sharpe ratio at N = 8, PBO by CSCV (S = 16), the calibrated SPA_c, StepM and Benjamini-Hochberg (reported).

**Labels after the one HOLDOUT read** (section 9): "tested" needs all of T1-T11: at least 12 independent HOLDOUT
episodes; the Holm pass on HOLDOUT; t >= 2 without the most influential episode; a positive estimate at twice the
costs; positive signs in calm and volatile states; consistency with DEV; the pooled Holm and DSR pass; family PBO;
SPA_c; the mechanism check; tracking and data-source agreement. "Promising" is a positive, DEV-consistent HOLDOUT
estimate that misses a condition; "failed" is everything else. The MAP rules have a second route, adoption by
non-inferiority [THEORY A.4], which shows no harm and can never by itself give "tested". No rule is sized in LIVE
before it passes the LIVE promotion rule on its own LIVE episodes (section 10.6) [D2 §4.8; LIVE §16].

**Expected outcome, stated now** (section 7.6). At the first Holm step on HOLDOUT a variant needs t >= 3.02 with
about 18 episodes (FEAR1, FEAR2, Y1), t >= 2.81 with about 94 (TOM1, META), and t >= 3.11-3.17 with 12-14 cycles
(MAP). With 18 episodes a per-episode Sharpe ratio (SR_e) of 0.5 passes with probability 0.22 and 0.7 with 0.50;
with 94 windows the published turn-of-month size (SR_e 0.24) passes with 0.32 and 42% of it with 0.03. "Promising"
or "failed" are the likely labels, and the LIVE log continues the evaluation. This design accepts low power for a
low false-positive rate: in this repo no entry signal has survived a locked read and exits alone added no edge
[LEARNED §0, §4 lessons 1, 2].

---

## 1. Hygiene: what was computed for this merge

- **No performance number** of any trading rule, of buy-and-hold of a fund, or of an index was computed on real data
  in any window, by this merge or (as each states) by the drafts.
- **Real data, DEV dates only (on or before 2018-12-31), through the guarded loaders** (scratch scripts, not
  committed; their logic is in Appendix C):
  - coverage of every input the 8 variants and the reported forms need (first dates, missing values on the DEV
    calendar), section 15;
  - the counts of state changes, cycles, trigger days, trigger episodes and their regime cells, turn-of-month
    windows and META folds, which reproduce both drafts' counts (Appendix C);
  - three tie checks: VIX closes at the cut points, ^GSPC returns at the -2% trigger, RV21 at its cut points
    (section 5.0).
- **Formula values** (no data): Holm thresholds, power, the expected best null Sharpe ratio at K = 8, and the MAP
  non-inferiority pass probabilities at an assumed 5% premium.
- **Synthetic simulation only:** a re-check of draft A's LIVE look boundaries (section 10.6).
- **Quoted, not recomputed:** draft A's and draft B's descriptive DEV inputs and formula numbers, each cited to its
  draft and its appendix of scripts.
- No HOLDOUT or LIVE data was read. FINALISTS.json does not exist, so the guard would refuse such a read.

---

## 2. Objective, metrics and controls

### 2.1 Objective

The owner's objective, verbatim: "F(buy or no buy) + y(sell at x percent up after buying). Profit decided from the
principal amount. Maximize principle."

Read here as: a policy decides whether added leveraged exposure is on (F), the take-profit level x (y, inside the
FEAR family only), the vehicle and its leverage (V1) and the size (section 6), so as to maximize the long-run growth
rate of principal, E[log wealth] (Kelly). Drawdowns are reported beside growth and are never traded off against it
in selection.

### 2.2 The book and the primary metric

- **Holdings.** The book starts at $10,000 at the first close of the evaluation window and holds units of the S&P 500
  1x fund, units of the 3x fund (or the 2x fund in control C2 only) and cash.
- **Cash** earns the T-bill index G_t = G_{t-1} (1 + rf_t d_t), with d_t the calendar days from session t to the
  next session over 360, booked at t (forward ACT/360). The synthetic funds use the same convention [DATA §4;
  ENGINE §4.2, accrual "fwd"].
- **Daily log return.** lr_t = log(B_t / B_{t-1}), with B_t the book after the trades at the close of t, net of every
  cost (trading costs here; financing and expense ratios inside the funds).
- **Primary metric.** G = 252 x mean(lr_t), the annualized log growth (`letf_engine.ann_log_growth`). Terminal wealth
  per $10,000 = 10,000 x exp(sum of lr_t).
- **Excess over a control** on the same sessions: delta_t = lr_rule,t - lr_ctrl,t; annual excess 252 x mean(delta).
  Inference is per independent episode (section 7).
- **Base exposure 1.** When a rule is not acting, the book is 100% in the 1x fund:
  1. the S&P 500's shrunk Kelly exposure at the 5% prior is 0.99, so 1 is the growth-optimal constant [THEORY A.2];
  2. a new F must beat buy-and-hold in log growth [LEARNED §4 lesson 5];
  3. an overlay's per-episode test is almost the same with a cash base, which is reported (S12) as the owner's
     literal F.

### 2.3 Controls

Every control runs through the same evaluator (section 4.11), on the same sessions, data source and costs.

| Code | Definition | Used as |
|---|---|---|
| C1 | buy-and-hold 1x: the 1x fund bought at the first close, never traded | base of every statistic; SPA_c benchmark; adoption (non-inferiority) benchmark |
| C2 | the SPX 2x fund held throughout (SPX_L+2, carry 1.539%/yr); the 3x fund held throughout is also reported | reported (the practitioner's same-leverage fund) |
| CTRL-LEV | exposure e_max = 2 held throughout as the V1 mix (0.5 in 1x, 0.5 in 3x), reset at the first session of each month | reported; SPA_c second benchmark [B §7] |
| C3 | constant exposure e-bar (the variant's mean held exposure, sum over funds of w_f L_f, over the statistic's window), held as the V1 mix, reset at the first session of each month | MAP: part of the primary (Jensen [THEORY (5.1)]); overlays: kill K7 |
| C4 | random timing with matched time in market and holding times: MAP, circular shifts of the variant's own state sequence by k = 252, 262, 272, ... up to n - 252 (deterministic set); FEAR1, FEAR2, TOM1, the same number of windows of the same length and add structure placed uniformly at random without overlap (Appendix B.2), 9,999 draws; META (C4-META), random subsets of the evaluation windows of the size the model takes, 9,999 draws | kill K7 (p > 0.5); META's primary permutation p |
| mu_D(h), mu_C | CTRL-RAND in expectation [B §7]: D(s) is the add's excess log growth over C1 when the add (same tranches and weights) enters at close s and exits by the rule's own time exit, costs included; mu_D is the mean of D(s) over every session s of the statistic's window with the exit inside it. mu_C is the same for TOM1's 4-session add | part of the overlays' primary statistic (section 7.2) |
| C5 | the exact time-matched control of the take-profit: a Rao-Blackwellized permutation of the realized holding times across episodes, at leg level [A §7.2] | Y1's primary |
| C5-U | the same leg-level construction with exit times uniform on 1..5 sessions (the exact expectation of B's random-exit control CTRL-REXIT) | Y1 kill K10 |
| C5-T | the deterministic matched time T* = the integer closest to the mean holding time [B's CTRL-TIME] | reported |

The primary and reported controls by variant:

| Variant | Primary | Kills | Also reported |
|---|---|---|---|
| MAP1, MAP2 | C1 and C3 (intersection: the larger p) | C4 circular shifts; mechanism ratio | C2, CTRL-LEV, the 3x fund held |
| FEAR1, FEAR2 | C1 and mu_D (intersection) | C3, C4 random placement | C2, CTRL-LEV, the D(s) distribution |
| Y1 | C5 | C5-U; FEAR1 killed | C5-T, the book against FEAR1 and against C1 |
| TOM1 | C1 and mu_C (intersection) | C3, C4 random placement | C2, CTRL-LEV, the McConnell-Xu comparison (section 5.4) |
| META1, META2 | C4-META (value added) | the filtered policy against C1 and against mu_C; AUC; take share | TOM1 unfiltered, C2 |

### 2.4 Secondary metrics

Reported for every variant and control on DEV after the freeze and for every finalist on HOLDOUT. Definitions follow
`letf_engine.summary` [ENGINE §7.1] unless stated.

| Metric | Definition |
|---|---|
| Maximum drawdown | max over t of 1 - B_t / max over s <= t of B_s, on closes |
| Worst calendar year | the lowest simple return over calendar years with at least 240 sessions in the window (partial years excluded and counted) |
| Ulcer index | sqrt(mean of dd_t^2), dd_t = B_t / max over s <= t of B_s - 1 (`ulcer_index`) |
| Drawdown duration | the longest run of sessions below a previous peak (`drawdown_duration`) |
| Time in market | overlays: the share of sessions with the add on; MAP: the share at exposure 2 |
| Average exposure | the mean of sum over funds of w_f L_f (start-of-session weights) |
| Realized fraction of Kelly | e-bar / the realized Kelly exposure of the 1x fund on the same window, 252 mean(r1 - rf d) / (252 var(r1)) |
| Turnover; cost drag | sum of abs(traded value) / pre-trade book, per year; costs paid / pre-trade book, per year |
| Terminal wealth | per $10,000 |
| Twice and low costs | section 4.7 |
| Episode table | entry, exit, d_e, the primary statistic, the regime, trend and rate band at the decision close, the trigger size |

### 2.5 Regimes (reported for every variant; required of every finalist, section 9.4 T5)

- **Calm versus volatile** (the split the owner asked for [LEARNED §4 lesson 14]).
  - A session t is labeled by the state at the close of t - 1: volatile if the rounded VIX close (section 5.0) is
    above 20.74, the DEV top-tercile cut [THEORY §9.1]; calm otherwise. Before 1990-01-02, volatile if RV21
    (section 5.1) is above 0.1595, its DEV top-tercile cut.
  - An episode is labeled at its decision close: the trigger close t for FEAR1, FEAR2 and Y1; the close before the
    entry for TOM1 and META windows. MAP cycles contain both states by construction, so MAP's split is by session.
- **Also reported:** VIX terciles (rounded VIX <= 14.79, <= 20.74, above), MAP1's hysteresis state, the trend state
  (the rounded ^GSPC close above or below the mean of the 200 closes ending at t), the rate bands (rf < 1%, 1-3%,
  >= 3% [THEORY §9.1]; DATA R9 asks for it), calendar years, and the clean (2019-21) and semi-clean (2022-26)
  HOLDOUT parts. Each cell shows sessions, independent episodes, the excess and its t.

---
## 3. Windows, data and universe

### 3.1 Windows

| Window | Dates | Use |
|---|---|---|
| DEV | 1986-01-02..2018-12-31 | selection, kill rules, finalists. Rules that need the VIX start 1990-01-02; VIX3M and VXN are not used |
| HOLDOUT | 2019-01-02..2026-11-27 | one read, only after FINALISTS.json exists (section 9). Reported whole, then 2019-01-02..2021-12-31 (clean) and 2022-01-03..2026-11-27 (semi-clean: earlier repo studies looked at it [LEARNED §1.9]) |
| LIVE | sessions after 2026-11-27 | forward only; never used to fit or select (section 10) |

DEV windows by variant (session counts on the SPX synthetic calendar, Appendix C):

| Variant | DEV window of the statistic | Sessions | Why it starts there |
|---|---|---|---|
| MAP1 | 1990-01-02..2018-12-31 | 7,307 | the VIX starts on 1990-01-02 |
| MAP2, FEAR1, FEAR2 | 1986-01-02..2018-12-31 | 8,318 | DEV |
| Y1 | 1993-02-01..2018-12-31 | | the synthetic S&P 500 open, high and low are present on 36.2% of sessions before 1993-01-28 and on 99.1% or more after [B §6.4]; intraday fills need them |
| TOM1 (kills, screen, Holm) | windows inside 2006-01-03..2018-12-31 | 3,271 | the published sample ends in 2005 [THEORY A.5], so earlier windows are not independent evidence; all 395 DEV windows are reported (S7) |
| META1, META2 | out-of-fold 2000-01-03..2018-12-31; training from January 1990 | 4,779 | VIX features; ten training years before the first fold |
| Program level (DSR, PBO, SPA_c) | 2000-01-03..2018-12-31 | 4,779 | every variant is defined there |
| SPRAY-BROAD form (reported) | 1992-01-03..2018-12-31 | | the first session with a DJI synthetic return |
| SPRAY-SEC form (reported) | 1998-12-23..2018-12-31 | | the first session with Select Sector returns |

**Episodes at window edges** [A §3.1]. An episode belongs to a window only if its decision session and its last
exit close both lie inside the window; an episode that crosses a boundary is dropped from both sides. Runs go in one
pass from the variant's DEV start to 2026-11-27, so states, averages and positions carry across 2018-12-31; the
statistics of a window use its own sessions and episodes only.
- MAP cycles are the exception: the state recursions never restart, and a window's sessions are cut into cycles at
  its first and last sessions, so no session is dropped. A window holds as many cycles as entries into the high
  state inside it, plus one unless its first session is itself an entry.
- No FEAR1 episode crosses 2018-12-31 (checked). The TOM window that opens in December 2018 closes in January 2019
  and is dropped from DEV and HOLDOUT; the one that opens in November 2026 is dropped from HOLDOUT. So HOLDOUT holds
  94 TOM windows.

### 3.2 Data and loaders

Everything is read through the guarded loaders of `research/fy/code/letf_data.py` (`load_synth`, `load_bars`,
`load_rates`, `load_vix`, `load_underlying`, `universe`), never through the unguarded build helpers [DATA R8]. Each
calls `guard.check_window` on the last date it returns; a HOLDOUT read without FINALISTS.json raises HoldoutLocked.

| Input | Loader and column | Notes |
|---|---|---|
| 3x fund | `load_synth("SPX", 3.0)`: open, high, low, close, ret, r_u, rf, d, k | carry c3 = 0.017963 (1.796%/yr), fitted from UPRO and SPXL tracking [DATA; letf_costs.csv] |
| 2x fund (C2 only) | `load_synth("SPX", 2.0)` | c2 = 0.015395 |
| 1x fund | built from the 3x file's r_u and d: r1_t = r_u,t - c1 d_t, c1 = 0.0009 (THEORY's 1x expense); open, high and low mapped as ENGINE §4.2 with L = 1 | a guarded 1x loader is IMPL-1 |
| Index total return | r_u | ^SP500TR from 1988-01-05; before it the price index plus a constant 3.57%/yr dividend fill [DATA R13] |
| Signals | `load_bars("^GSPC")` close; `load_vix()` vix; `load_bars("^TNX")` close (META only) | as-of joined to the calendar, at most 10 calendar days stale (ENGINE default) |
| Rates | `load_rates()` rf | DEV is entirely FRED DTB3 (checked) |
| Calendar | the dates of the SPX synthetic file | NYSE projection for LIVE: `projected_sessions`, `calendar_with_margins` |
| HOLDOUT actual funds | `load_bars("SPY")`, `load_bars("UPRO")` adj_close (primary for single-index finalists, section 4.5); SPXL and SSO for the tracking check | after FINALISTS.json only |
| Reported forms | `load_synth(U, 3.0)` for U = DJI, RUT, MID, NDX, TECH, FIN, HEALTH, INDU, UTIL, DISC; `load_synth(U, 2.0)` for ENERGY, MATERIALS, STAPLES | sections 4.4, 11 |
| Sensitivities | FRED VIXCLS (S10) and DFF (S5) from data/raw/edge/fred, through a guarded reader (IMPL-10) | |

### 3.3 Universe

The point-in-time universe at DEV_END has 123 funds [DATA, universe(asof=DEV_END)]. Selection uses synthetic series
only; actual funds enter at HOLDOUT (section 4.5) and in V4 [DATA R11].

| Group | Keys | Role here | Why |
|---|---|---|---|
| a_broad | SPX | every registered variant | the longest clean history: synthetic from 1954, total return from 1988, VIX from 1990; shrunk Kelly 0.99 [THEORY A.2] |
| a_broad | DJI, RUT, MID | SPRAY-BROAD reported form | the owner's spray across index funds; same signal on correlated indices; more volatile than SPX on 1992-2018 (19.30% against 17.75% [THEORY §3.3]) |
| a_broad | NDX | reported vehicle form (S15) only | shrunk Kelly 0.39 [THEORY A.2]; correlation with tech and semis 0.85-0.96 [THEORY A.3]; total return understates dividends before 2004 [DATA R12] |
| b_sector | the nine Select Sector keys | SPRAY-SEC reported form | lower member correlations; on 1998-2018 the equal-weight basket was less volatile than SPX (18.01% against 19.11% [THEORY verification, via B §8.2]) |
| b_sector | SOX, XBI and the rest | not used | SOX Kelly 0.11 at the prior [THEORY A.2]; no mechanism specific to them |
| c_single | the 134 AI-universe stocks plus SMH | not used in any rule | hindsight universe [DATA R10; LEARNED §4 lesson 13]; costs fitted on 2022-26 [DATA R13]; a 2x single-stock fund out-grows its stock only above a 47.2%/yr drift [THEORY A.1]; median carry 12.8%/yr and T05 significantly worse than the stock (t -2.48) [LEARNED §1.9]. They stay in the descriptive LIVE forecast runs [LIVE §4]; a rule on them needs its own pre-registration and a clean forward window |
| d_treasury, d_gold | TSY20, GOLD | not used | no registered mechanism |
| inverse funds | all | not used | allowed by the owner (a long position), but they lose the premium and the drag as holdings and no family here needs them [THEORY B] |

### 3.4 Data limits and disclosures that bind this design

| Item | Source | Consequence here |
|---|---|---|
| 2022-26 seen by earlier repo studies (single-stock funds, T05, M03 and others) | LEARNED §1.9 | HOLDOUT reported whole and split 2019-21 / 2022-26; opposite signs are flagged |
| Console slips of the data build: ProShares NAV rows from the LIVE window; SMH, SOXX, ^SOX, SOXL and NVDA closes for 2026-11-16..27; neither saved nor used | DATA §14 | no variant uses semiconductors, single stocks or LIVE data; recorded |
| Carries fitted on tracking through 2026 (index funds from 2006) | DATA R13 | the synthetic HOLDOUT series carry HOLDOUT information through c_L, so single-index finalists use actual funds as the primary HOLDOUT source (section 4.5) |
| Rate multiplier on issuer NAV about 0.70 (L - 1), not L - 1 | DATA R9 | sensitivity S3 (0.75 (L - 1), c refitted on DEV only) and the rate-band table |
| Overnight swap financing not modelled (DFF - DTB3 +0.30% on DEV, +0.40% in 1986-2006) | DATA R15 | sensitivity S5 |
| Close-based carry about 0.25%/yr above NAV-based carry | DATA §5 | sensitivity S4 |
| Dividend fill before 1988 is a constant | DATA R13 | moves the 1x and 3x funds and C1 together |
| Index opens equal to the previous close through 1992 (S&P 500); the synthetic SPX open is missing on 1,072 DEV sessions, all but six before 1993-01-29, continuous from 1994-07-28 | DATA R12; A §3.4; B §6.4 | Y1 starts 1993-02-01; a missing open counts as the previous close (no gap credit); S11 runs Y1 from 1986 and from 1994-07-28 |
| NDX total return about 0 dividends before 2004; flat ^MID bars through 1990; no DJI before 1992 | DATA R12 | NDX only in S15; SPRAY-BROAD starts 1992-01-03 |
| Survivorship and closures of actual funds | DATA R11 | selection on synthetic series only |
| Literature samples overlap DEV: Moreira-Muir (MAP), McConnell-Xu 1926-2005 (TOM), Nagel (FEAR) | THEORY §5.8, §7.4, §8.5 | TOM's kills and screen use months after 2005 only; MAP's DEV test is not independent of the papers that suggested it (disclosed) |
| THEORY's descriptive DEV statistics (state volatilities, cut points) | THEORY §2.5, §3.3, §5.2, §9 | allowed inputs; that is why every cut point is fixed here and never re-estimated |

---

## 4. Structural layer and conventions (adopted by arithmetic; not tested; not in K)

### 4.1 V1, the vehicle, and the weights

A target exposure e on key k is held through its 1x leg U1 and its leveraged leg UL (leverage L_max, 3 for every
index key) as weights of the pre-trade book [THEORY A.1; B §5.1]:

| Target e | U1 weight | UL weight | Cash |
|---|---|---|---|
| 0 <= e <= 1 | e | 0 | 1 - e |
| 1 < e <= L_max | 1 - w | w = (e - 1) / (L_max - 1) | 0 |

- For SPX, e = 2 is half in each fund. The 50/50 mix beats the 2x fund at the same exposure by 0.405%/yr in
  THEORY's cost model (0.60%/yr at the data set's carries) [THEORY A.1; B §3.1 A5].
- **Registered exposures** are 1 and 2 (the tranches of FEAR2 pass through 4/3 and 5/3). After a Y1 take-profit the
  exposure is about 0.5 until FEAR1's exit close.
- **Never used:** a 2x fund where a 1x and a 3x fund exist (except as control C2); a leveraged fund diluted with
  cash; margin; short sales.

### 4.2 Resets

A V1 book is traded back to its target weights:
1. at every close where its target changes;
2. at the close of the first session of each month, when the book holds a mix (e > 1) and no overlay window is open
   (the engine's "monthly" schedule, `schedule_mask`);
3. never inside an overlay window: FEAR1, FEAR2, Y1, TOM1 and META weights drift from entry to exit.

At exposure 1 the book is one fund and needs no reset. THEORY V1 words the monthly reset as the month's last close;
that is sensitivity S9. The first session is registered because the engine expresses it directly, so EVAL can be
checked against `letf_engine.run` (section 4.11).

### 4.3 V2, the exposure ceiling

Every always-on map must satisfy e_s <= min(3, max(1, 2 K_s)) in every state s, with K_s the Kelly exposure at the
5% prior premium (`theory_letf.kelly_leverage`, spread 0.5% on borrowed exposure) and the DEV next-session
volatility of the state [THEORY (3.6); B §5.3, §9.1]:

| State set | Kelly calm / high (A, primary convention) | Kelly calm / high (B) | Ceiling calm / high | Map |
|---|---|---|---|---|
| MAP1 VIX hysteresis | 0.045 / 0.1072^2 = 3.92; 0.05 / 0.2364^2 = 0.895 | 3.96; 0.89 | 3; 1.78 | 2; 1: passes |
| MAP2 RV21 hysteresis | 3.04; 0.844 | 3.12; 0.84 | 3; 1.68 | 2; 1: passes |

The episodic adds (FEAR1, FEAR2, Y1, TOM1, META) raise exposure to 2 in states where Kelly at the prior can be below
1. They are exempt [B §9.2]: their hypothesis is a conditional premium far above the prior, and their tests charge
the extra drag inside each episode's excess. At a next-session volatility of 24.4%, exposure 2 respects 2 x Kelly
only if the conditional premium is at least about 6.5%/yr, so the step itself is the hypothesis [A §5.2].

### 4.4 V3, the spray rules, and the spray forms

**Rules** [THEORY §3.1-3.3, V3; B §5.4]:
- A basket holds N members at equal weights 1/N, each held as its own V1 mix. A daily- or monthly-reset basket of
  L-funds is the L-fund of the basket, so the drag falls to L^2 sigma_p^2 / 2 and the gain over the members held
  alone is L^2 gamma* [THEORY §3.1].
- Resets: at every change of the common exposure and at the first session of each month, every fund trades to
  (1/N) x the member's V1 weight of the book at that close; none inside an overlay window.
- Not allowed: never-rebalanced baskets (they lose the L^2 gamma* term [THEORY B]); baskets holding two of NDX, tech
  and semiconductors (correlations 0.85-0.96 [THEORY A.3]).

**The two reported spray forms** (sensitivity S8; computed for every variant on DEV and every finalist on HOLDOUT;
never used to select or label). Each runs the variant's own exposure path, computed from the S&P 500 signals:

| Form | Members | L_max per member | 1x legs | Leveraged legs (carry %/yr) | Window | Costs |
|---|---|---|---|---|---|---|
| SPRAY-BROAD [A §6.3; B S2] | SPX, DJI, RUT, MID, 1/4 each | 3 | total-return index, c1 = 0.0009 | SPX 1.796, DJI 1.580, RUT 1.200, MID 1.140 | from 1992-01-03 | G1, G2 |
| SPRAY-SEC [B S1] | the nine Select Sector keys (TECH, FIN, HEALTH, INDU, UTIL, DISC, ENERGY, MATERIALS, STAPLES), 1/9 each | 3; 2 for ENERGY, MATERIALS and STAPLES (no long 3x fund on them trades today) | the SPDR's adj_close, c1 = 0 (already net of its expense ratio) | TECH 2.516, FIN 2.734, HEALTH 3.010, INDU 3.535, UTIL 3.569, DISC 2.845; ENERGY 1.880, MATERIALS 1.932, STAPLES 1.965 (2x) | from 1998-12-23 | G3, G4 |

Also reported for each form: the basket at constant e-bar against the equal-weight average of its members each held
alone at e-bar, both with monthly resets (the V3 structural check; expected sign positive [B §8.2]).

**The per-fund cap of 25% of the book** [LEARNED §4 lesson 9]. A single-index V1 book at e = 2 holds 50% in one 3x
fund. Two ways keep the tested exposure under such a cap; neither is a new trial, because the index exposure is the
same:
- *Issuer split* (the registered LIVE implementation when the cap applies): the 3x half in two S&P 500 3x funds
  (UPRO and SPXL, 25% each) and the 1x half in two S&P 500 1x funds (SPY and a second issuer), each at most 25% at
  every reset, for exposures up to 2. Each fund must pass V4 first. SPXL bars are on disk; a second 1x issuer's bars
  (IVV or VOO) are not and must be fetched before use (section 15).
- *Spray*: SPRAY-BROAD at e = 2 holds 12.5% per fund; SPRAY-SEC at most 1/9.
- *cap25* (reported [B §9.4]): `Book(fund_cap=0.25)` on the single-index book, which caps exposure at 1.0 (25% 1x,
  25% 3x, 50% cash); it shows what the cap costs without a split.

### 4.5 V4, tracking checks, and the HOLDOUT data source

- **V4** applies to every actual fund that enters a HOLDOUT or LIVE computation and is computed before any
  performance number of that window [THEORY V1; B §5.5]: the fund's daily close-based (adj_close) return regressed
  on the synthetic return; slope / L in [0.9, 1.1]; R^2 >= 0.95; reported beside them the RMS daily error, the
  count of days with an error above 1% in absolute value, and the implied carry difference
  -252 x mean(r_actual - r_synth). These are tracking statistics, not performance.
- **HOLDOUT data source** [B §6.2]. Primary for single-index finalists: actual funds, SPY + UPRO (adj_close total
  return; actual opens and highs for take-profit fills [ENGINE §4.2]), spliced to the synthetic series at
  2019-01-02 with positions carried. Secondary (required): the synthetic run. Spray forms: synthetic primary;
  actual member funds with per-era leverage (`letf_leverage_changes.csv`) secondary.
- If a fund fails V4, that computation uses its synthetic series and the variant's label is capped at "promising".
  If the primary and secondary HOLDOUT excess over the primary control differ in sign, the label is capped at
  "promising" (T11).

### 4.6 Synthetic funds and the zero floor

- r_L,t = L r_u,t - ((L - 1) rf_t + c_L) d_t [DATA §4; ENGINE §4.2]; open, high and low mapped with the day's carry
  included (`intraday_carry=True`).
- Carries: c1 = 0.0009; c2 = 0.015395; c3 = 0.017963 (SPX). Reported forms as in section 4.4.
- Zero floor [ENGINE §4.2]: a fund whose daily growth factor is at or below 1e-12, or whose mapped intraday low is
  at or below 0 (`intraday_ruin=True`), is worth 0 from then on; the rest of the book continues; a dead fund is
  never re-entered. DEV's largest S&P 500 one-day fall (20.5%, 1987-10-19) is a 61.5% loss for the 3x fund by the
  identity, not a wipe-out [THEORY V.5]. No index or sector series is wiped on DEV [DATA §15].

### 4.7 Trading costs (per side, a fraction of the traded value)

Charged on every buy and sell: entries, exits, tranches, resets, take-profit fills and redeployments.

| Group | Primary | Low | Twice (K4, T4) | Funds |
|---|---|---|---|---|
| G0 cash (T-bills) | 0 | 0 | 0 | |
| G1 broad 1x | 2 bp | 1 bp | 4 bp | SPY, a second S&P 500 1x issuer, DIA, IWM, MDY, QQQ |
| G2 broad 2x and 3x | 5 bp | 2 bp | 10 bp | UPRO, SPXL, SSO, UDOW, URTY, UMDD, TQQQ |
| G3 sector 1x | 5 bp | 2 bp | 10 bp | XLK ... XLP |
| G4 sector 2x and 3x | 20 bp | 5 bp | 40 bp | TECL, FAS, CURE, DUSL, UTSL, WANT, DIG, UYM, UGE |

- G1 and G2 are draft A's assumptions; twice them is close to the repo's 5 bp / 10 bp convention [LEARNED §3.6], so
  K4 asks every variant to survive the repo's costs. G3 and G4 are draft B's (sector leveraged funds are small).
- **Before the freeze** the orchestrator measures the quoted half-spreads of SPY, UPRO, SPXL and SSO (and of the
  spray funds) and replaces a group's primary cost by the measured median half-spread plus the group's slippage
  allowance only if that is larger. Measurement can raise the costs, never lower them.
- A 1 -> 2 step trades half the book in each fund: 3.5 bp of the book per side at the primary costs, 7 bp for a
  round trip. Financing and expense ratios are inside the funds and are not charged again.

### 4.8 Timing

- **Information.** Signals use data through the close of the decision session t.
- **Primary convention, lag 1.** The trade is made at the close of t + 1 (`Book(exec_lag=1)`) and earns from that
  close. It is the registered version for every variant. The VIX settles at 4:15 pm, after the 4:00 pm equity
  close [THEORY V.7], so only lag 1 is tradeable on VIX closes.
- **Secondary convention, the 3:25 pm decision** (sensitivity S1; never selects or labels): the trade is made at the
  close of t (`exec_lag=0`). In backtests the 3:25 pm inputs are approximated by the close of t, a look-ahead of
  about 35 minutes for price signals and of the post-close print for the VIX.
- **Calendar rules** (TOM1, META): windows are fixed in advance from the NYSE calendar, so both conventions trade at
  the same closes. META's features use the close before the entry (primary) or the entry close (S1).
- **Resting orders.** Y1's take-profit is placed at the entry close and is active from the next session's open.
- **Start of a window.** The book starts at exposure 1 with no open window; while a state cannot be computed,
  exposure stays 1.

### 4.9 Fills

- **Closes.** Every trade other than a take-profit fill executes at the fund's close of its execution session.
- **Take-profit (Y1 only).** A resting sell limit on the 3x leg at P = F3_entry x 1.075. On each session after the
  entry: if the 3x open is at or above P, the leg is sold at the open; otherwise, if the 3x high is at or above P,
  at P; otherwise not. The limit is cancelled at FEAR1's scheduled exit close. A missing open counts as the previous
  close (no gap credit); a missing high or low is the larger or smaller of the open and the close. The fill pays the
  leg's per-side cost. Proceeds reach cash at the close of the fill session, with no interest from the fill to that
  close [ENGINE §4.1], and stay in cash until FEAR1's scheduled exit close, where the book returns to exposure 1.
- **Stops.** None is registered: stops lose under mean reversion and close-monitored stops gap [THEORY B; LEARNED
  §1.9 X-STOP]. For any later amendment the convention is ENGINE §4.3: checked on the close, sold at that close, and
  a session where the take-profit's high was also touched takes the stop path, flagged "ambiguous".

### 4.10 Missing data

| Missing | Treatment |
|---|---|
| a ^GSPC close | no trigger and no state update that session; RV21 uses the returns it has |
| a VIX value staler than 10 calendar days | NaN; the state is unchanged; never a trigger (none on DEV, checked) |
| a ^TNX value staler than 10 days | NaN; META's feature is the training-row mean (none of the 31 DEV gaps exceeds the as-of limit; IMPL-7 checks) |
| a fund close | the session is invalid: no entry; the position is valued at its last close [ENGINE §4.2] (none on DEV for SPX) |
| a fund open | counts as the previous close (section 4.9) |

### 4.11 The evaluator EVAL and the order of operations

One function computes every variant and every control, so a rule and its controls differ only in the target path
and the orders. At each session t (pseudo-code in Appendix B.1):

1. **Intraday.** A live take-profit fills by section 4.9; its proceeds are held as pending cash.
2. **Cash.** C_t = C_{t-1} G_t / G_{t-1} + pending; pending cash earns nothing on session t.
3. **Pre-trade book.** V_t = sum over lots of units x close + C_t (dead funds at 0).
4. **Close trades.** Scheduled exits (per lot), tranche entries, target changes and resets: the target weights apply
   to V_t; all sales first, at (1 - k_f) of value; purchases then scaled by one common factor so that cash stays at
   or above 0, at (1 + k_f) of value; differences below 1e-12 V_t are not traded.
5. **Post-trade book.** B_t and lr_t = log(B_t / B_{t-1}).

**Equivalence requirement** [A §4.7; B IMPL-2, IMPL-3]. EVAL is written after the freeze and tested on synthetic
markets only, before it touches real data:
- it reproduces `letf_engine.run` (letf-engine-1.1; `Market.from_letf` with "fwd" accrual; `intraday_carry=True`;
  `intraday_ruin=True`; the 1x fund as a FundSpec with L = 1 and c = 0.0009) to 1e-10 in every lr_t for C1, C2,
  CTRL-LEV, C3, a two-state map, FEAR1-type and TOM1-type windows and Y1;
- for what the engine cannot express (resets on target change plus monthly; FEAR2's per-tranche lots; Y1's
  proceeds held to the parent's exit), it matches an independent vectorized implementation to 1e-10;
- every registered target passes `letf_engine.future_perturbation_check` [ENGINE §10].
A mismatch is a bug, fixed by a dated amendment that states no real-data result was seen.

---
## 5. Families and variants (K = 8)

### 5.0 Selection criteria and the one tie rule

**A family is registered only if** it meets all of [A §5.0, adapted]:
- (a) a mechanism in THEORY that predicts the sign [B §3];
- (b) at least 12 expected HOLDOUT episodes, so that the owner's rule can produce "tested" [PREREG_P §10];
- (c) at least 40 DEV episodes or 25 DEV years;
- (d) no parameter chosen from returns: cut points come only from the DEV distributions of the state variables
  [THEORY §9.1], the TOM window from the published rule, the take-profit level from THEORY's map [THEORY §4.4];
- (e) one variant per mechanism, with three exceptions: MAP2, a second measurement of MAP1's state that extends DEV
  to 1986 and covers 1987; FEAR2, the owner's staging, the one case where THEORY predicts staging can help
  [THEORY §3.7]; and the two learners of the ML family.

**One tie rule for every threshold.** Every signal input is first rounded to its published precision, VIX and ^GSPC
closes to 2 decimals; comparisons are then made in double precision. A value exactly at a hysteresis cut leaves the
state unchanged; a trigger written "<=" includes equality. Why (data-quality checks on DEV dates):
- `load_vix()` holds single-precision-derived values: 17.40 is held as 17.399999618... DEV has 8 closes at exactly
  17.40 and 10 at 20.74. Comparing the held values with 17.4 adds 4 state changes (87 against 83) and flips the
  state on 25 DEV sessions from 2002-03-28 [A §5.1; rechecked here: 83 rounded, 87 unrounded]. After rounding,
  `load_vix()` and FRED VIXCLS give the same MAP1 state on all 7,305 common DEV days [A §5.1]. Draft B's D1
  descriptive counts (87 changes, 3.0 a year, 44 high spells) used the unrounded comparison and are superseded.
- The ^GSPC closes are off the cent grid on 8,235 of 8,570 rows from 1985 to 2018 (also single-precision-derived).
  Rounding them changes no FEAR trigger day (287 either way) and no MAP2 state on DEV (checked); one DEV return lies
  within 1e-6 of -0.02.

### 5.1 MAP: leverage by volatility state (MAP1, MAP2)

**Mechanism** [THEORY §5.1-5.4, A.4]. Volatility clusters. Exposure e costs (e^2 - 1) sigma^2 / 2 a year of drag over
exposure 1, so leverage pays when next-session volatility is low and is cut when it is high. DEV next-session S&P 500
volatility in the sessions each state governs [A Appendix A.1]: MAP1 10.67% calm against 23.66% high (ratio 2.22)
with the state at t - 1 labeling session t, 10.72% / 23.64% under the primary convention; MAP2 12.02% / 24.44%
(2.03), 12.17% / 24.33% under the primary convention. The rule gains only if the premium does not rise in proportion
to the variance (Moreira-Muir against Cederburg et al., as discussed in THEORY §5.4). Under i.i.d. returns no
exposure path beats the best constant exposure (Jensen [THEORY (5.1)]), which is why C3 is part of the primary.

**MAP1 (VIX hysteresis)** [A §5.1 = B D1].
- v_t = the VIX close of session t from `load_vix()`, as-of joined (section 3.2), rounded to 2 decimals.
- h_t = 1 (high) if v_t > 20.74; h_t = 0 (calm) if v_t < 17.40; otherwise h_t = h_{t-1}. The cuts are the DEV
  top-tercile cut and the DEV median [THEORY §9.1].
- The recursion starts on 1990-01-02 with h = 0 unless v > 20.74 that day; v was 17.24, so it starts calm. It never
  restarts.
- Target: e = 2 while h_t = 0, e = 1 while h_t = 1; decided at the close of t, traded at the close of t + 1.
- DEV: 83 state changes (2.86 a year), 42 entries into the high state, 43 cycles; calm share 0.562 [A Appendix A.1;
  rechecked].

**MAP2 (RV21 hysteresis)** [A §5.1; B D5 merged into it].
- RV21_t = sqrt(252) x the standard deviation (ddof 1) of the 21 daily log returns of the rounded ^GSPC close ending
  at t.
- High if RV21_t > 0.1595; calm if RV21_t < 0.1310; otherwise unchanged. The cuts are THEORY's DEV top-tercile cut
  and median of RV21 on the price index (0.159509 and 0.131027, rounded to 4 decimals; the rounding changes no DEV
  state [A §5.1]).
- The recursion runs on `load_bars("^GSPC")` from the first session with RV21 defined (the first bar is 1928-01-12),
  starting calm unless that RV21 is above 0.1595. Any start from 1928-02-10 to 1985-11-01 gives the same state on
  every DEV session [A §5.1]. The state on 1986-01-02 is calm.
- Target as MAP1. DEV: 109 changes (3.30 a year), 55 entries, 56 cycles (rechecked).

**Formula power** at an assumed 5% premium, DEV state shares and volatilities, before trading costs (no data
beyond the descriptive inputs) [A Appendix A.3; B §8.1]:

| Variant | vs C1: excess / TE / t DEV / t HOLDOUT / t pooled | vs C3 (e-bar): excess / TE / t DEV / t HOLDOUT | Years to t = 2 vs C1 |
|---|---|---|---|
| MAP1 | +1.33%/yr / 8.04% / 0.89 / 0.47 / 1.01 | (1.562) +1.27% / 9.5% / 0.72 / 0.38 | 145 |
| MAP2 | +1.12%/yr / 9.41% / 0.68 / 0.33 / 0.76 | (1.598) +1.24% / 10.0% / 0.72 / 0.35 | 282 |

THEORY's own figures for MAP1's state (+1.34%, TE 7.99%, t 0.90 / 0.47 / 1.02, 142 years) are reproduced by draft A
under THEORY's labeling convention [THEORY A.4]. Superiority cannot be shown on these windows, so adoption is a
non-inferiority question [THEORY A.4, §8.6].

**Registered tests.**
- **Adoption** (section 9.5), THEORY A.4 (i)-(iii) and (vi): one-sided non-inferiority against C1 with a margin of
  2%/yr, DEV and HOLDOUT pooled, the daily difference with a Newey-West(21) standard error, the one-session delay
  built into the rule. Pass if the estimate exceeds 1.645 SE - 0.02. Probability of passing (formula):

  | Variant | Costs | Net excess (formula) | SE | Passes above | P(pass) if formula true / if 0 / if -2%/yr |
  |---|---|---|---|---|---|
  | MAP1 | primary (2.86 changes a year x 3.5 bp = 0.100%/yr) | +1.23%/yr | 1.32% | +0.18%/yr | 0.79 / 0.45 / 0.05 |
  | MAP2 | primary (3.30 x 3.5 bp = 0.116%/yr) | +1.00%/yr | 1.47% | +0.42%/yr | 0.65 / 0.39 / 0.05 |
  | MAP1 | 5 bp / 10 bp (about twice the primary) | +1.12%/yr | 1.32% | +0.18%/yr | 0.76 / 0.45 / 0.05 |
  | MAP2 | 5 bp / 10 bp | +0.87%/yr | 1.47% | +0.42%/yr | 0.62 / 0.39 / 0.05 |

  (Primary rows from draft A; the 5/10 bp rows recomputed for this merge, Appendix C. Resets excluded.)
- **Superiority** (enters the Holm family; section 7.2): the largest of four one-sided p-values: the per-cycle t
  against C1 and against C3 (Student t, df = cycles - 1), and the Newey-West(21) t of the daily difference against
  C1 and against C3 (normal). Taking the largest p is an intersection-union test: it claims "beats holding 1x and
  beats holding the same average exposure", at no extra multiplicity. It is expected to fail for lack of power and is
  registered so that a large effect could still be recognized. Calendar quarters as episodes [B §10.1] are reported.
- **Mechanism (kill K8, label T10):** next-session realized volatility in the high state at least 1.5 times the calm
  state's, states read at the previous close.

### 5.2 FEAR: liquidity to forced sellers (FEAR1, FEAR2)

**Mechanism** [THEORY §6, §7.1-7.4, A.8; B §3.2].
- At the close of a large down day, daily-reset leveraged funds must sell L(L - 1)|R|A: 5.2% of the 19 largest
  index funds' assets per 1% fall. CTAs, momentum traders and volatility products also sold in February 2018 (BIS,
  as quoted in THEORY §7.4).
- In the clearing model whoever buys at that close is paid a concession m = a sigma_h^2 q / N [THEORY (7.1)]. It
  predicts: (P1) a larger concession after larger forced flows (deeper drops); (P2) a larger one at higher variance
  (higher VIX); (P3) a smaller one as capital arrives, about 42% of a published size after publication
  [THEORY §7.5]; (P4) clustered episodes, so independent episodes must be counted [LEARNED §4 lesson 12].
- The pay for providing liquidity rises with the VIX (Nagel, as discussed in THEORY §6.2).

**Priors against.** Buying after -10% single-name days was beta in market-wide drops (QQQ-hedged t -0.11)
[LEARNED §3.4]; the Kelly-sized dip rule T10 lost on HOLDOUT [LEARNED §1.9; §4 lesson 8]. The index-level version
has never been tested in this repo. THEORY's hurdle is 0.37% per episode at the repo's costs, 0.10 of the 5-session
standard deviation [THEORY A.8]; an AR(1) reversal of -0.08 would give an SR_e of only about 0.17 [B §8.3].

**Trigger and episodes (both variants)** [A §5.2 = B F3].
- Trigger day t: the rounded ^GSPC close satisfies C_t / C_{t-1} - 1 <= -0.02.
- An episode starts at a trigger day with no trigger day in sessions t - 20..t - 1 (the lookback is on raw trigger
  days, so a run of drops gives one episode; later triggers never add; no stacking; draft B calls this a
  20-session chain, and the two drafts' definitions are the same). Episodes are therefore at least
  21 sessions apart and never overlap.
- DEV: 287 trigger days, 75 episodes (64 from 1990, 59 from 1993-02-01). Regime at the decision close: calm 28,
  volatile 47; trend above 54, below 21 (rechecked; section 2.5 definitions).

**FEAR1 (one step).** At the close of t + 1 (primary; t under S1) raise exposure from 1 to 2 (sell 0.5 of the book's
1x holding, buy the 3x fund). At the close 5 sessions after the entry (t + 6), sell the whole 3x holding into the 1x
fund. Time exit only.

**FEAR2 (staged, the owner's "staging entries over time")** [B F4, moved to FEAR1's trigger]. At the closes of t + 1,
t + 2 and t + 3 (primary; t, t + 1, t + 2 under S1), sell 1x worth 1/6 of the pre-trade book at that close and buy
the 3x fund: each tranche adds 1/3 of exposure, reaching 2 after the third. Each tranche is a separate lot that exits
at the close of the 5th session after its own entry (t + 6, t + 7, t + 8), its 3x units sold into the 1x fund. The
exposure-sessions match FEAR1's (3 x 5 x 1/3 = 5). Mechanism [THEORY §3.7]: staging beats an immediate entry only
when the full position is over-bet, e > 1.5 p / sigma^2. After a 2% fall sigma is high (next-session volatility near
24%), so exposure 2 is over-bet at the prior premium and a ramp should beat the immediate add, unless the concession
is paid in the first sessions. The paired difference FEAR2 - FEAR1 per episode is reported as the staging contrast.

**Why -2% and not THEORY's -3% or VIX > 30** [A Appendix A.2; B B.12; rechecked]:

| Trigger | DEV episodes | Expected HOLDOUT episodes | P(at least 12) |
|---|---|---|---|
| S&P 500 down 2% (FEAR1, FEAR2) | 75 | 18.0 | 0.94 |
| down 2.5% | 51 | 12.2 | 0.56 |
| down 3% (THEORY's F-FEAR) | 37 | 8.9 | 0.18 |
| VIX above 30 | 24 | 6.5 | 0.04 |

The -3% and VIX > 30 triggers could at best be "promising" under the owner's rule. The -2% trigger days include every
-3% trigger day, so the depth question (P1) is kept as a reported contrast inside FEAR1.

**Primary statistic.** The intersection-union y_e = d_e - max(0, mu_D(h)) (section 7.2): the add must beat not adding
(C1) and random adds of the same structure (mu_D). C4's random-placement p and C3 are kills (K7).

**Mechanism checks** [B §8.3]:
- binding on DEV (kill K11): the Spearman rank correlation of y_e with the rounded VIX at the trigger close (episodes
  from 1990) is not significantly negative (one-sided p <= 0.05 for a negative correlation kills): P2;
- reported: the rank correlation with abs(trigger return) (P1); the depth contrast, episodes whose trigger return
  lies in (-3%, -2%] against those at -3% or below (P1); y_e by period, 1986-2005, 2006-2018 and HOLDOUT (P3); the
  ProShares forced flow per episode, the sum over the 24 index funds in data/raw/letf/aum of L(L - 1)|R|A (DEV
  episodes from 2006, HOLDOUT), with y_e against it;
- at HOLDOUT (label T10): the pooled DEV + HOLDOUT rank correlation with the VIX is not negative.

**Power.** DEV detects an SR_e of 0.23 at t = 2 and passes the screen (p <= 0.10) at 0.15 (n = 75). HOLDOUT needs
t >= 3.02 at the first Holm step (n about 18); section 7.6.

### 5.3 Y: a take-profit inside FEAR (Y1)

**Mechanism** [THEORY §4.1-4.4, A.9]. By Wald's identity a take-profit on i.i.d. returns changes only the time in
the market; it adds growth only if returns revert after entry. In THEORY's synthetic models a take-profit at 3x adds
+4.24%/yr under an OU (reverting) level, -1.04% under momentum and 0 under GBM. After single-name drops the repo saw
mild reversal (stops hit 30.1% against 49.7% under a martingale) but targets hit at the martingale rate (38.7%
against 39.4%) [LEARNED §1.9 X-STOP]. No index-level source showing reversal was found [THEORY §10.1]. Exits alone
added no edge here before [LEARNED §4 lesson 1]. Y1 is registered because it is the owner's "sell at x percent up",
it is the only y with a mechanism, it uses FEAR1's episodes, and its control is exact.

**Rule Y1** [A C1y = B Y1].
- FEAR1, plus a resting sell limit on the whole 3x leg at +7.5% above the 3x entry close (about +2.5% on the index
  from the entry close [THEORY §4.4]). Fills by section 4.9.
- After a fill the leg's proceeds sit in cash until FEAR1's scheduled exit close (the book holds the 1x half alone,
  exposure about 0.5) and the book returns to exposure 1 at that close: the owner's "profit decided from the
  principal amount" [A §5.3]. Draft B's re-buy of the 1x leg at the fill close is sensitivity S21.
- No stop.
- Window 1993-02-01..2018-12-31: FEAR1's episodes with the decision session in it, 59 on DEV (B's choice, because
  intraday fills need real opens and highs; draft A's 1986 window and its 1994-07-28 restriction are S11).

**Test.** The leg-level excess over C5, d_i = g_i^TP - c_i (section 7.2). Kills K10: the excess over C5-U <= 0, or
FEAR1 killed. Reported: the deterministic matched time C5-T; the book against FEAR1 and against C1; the take-profit
fill rate against model M0's p_tp at the same volatility (B's reversion prediction).

**The control is exact** [A §7.6, a synthetic check by draft A]: 4,000 batches of 75 i.i.d. episodes (3x leg, +7.5%
limit, 5 sessions, proceeds to cash, an overnight gap with 30% of the variance, Brownian-bridge highs; premium 5%,
rf 3%, sigma 18%, 25% or 35%), under GBM and under Merton jumps (3 a year, mean -2%, sd 3%): the mean of d_i was
within +-0.005 of a per-episode standard deviation and P(t >= 2) was 0.017-0.026 against a nominal 0.0246. The only
inexact term is the 3x return from the fill to that session's close, bounded by one session of drift per fill.

### 5.4 TOM: the turn of the month (TOM1)

**Mechanism** [THEORY A.5, §8.5]. Month-end cash needs push prices below fair value before payment dates and release
them after (Etula et al., as discussed in THEORY). McConnell and Xu found no volume or flow evidence, so the cause is
unsettled. They measured 0.15% a day in the 4-day window, 1926-2005; after publication about 42% of that is expected
(P3). Net of financing and the forgone premium, the 1 -> 2 step at 42% of the size nets -0.45%/yr at the repo's
costs and +0.99%/yr at low costs [THEORY V.7].

**Rule TOM1** [A D1 = B C1]. Month m's window opens at the close of its second-to-last session (exposure 1 -> 2 by
section 4.1) and closes at the close of the third session of month m + 1 (back to exposure 1): 4 sessions at exposure
2, the last session of m and the first three of m + 1. The dates come from the calendar, so there is no lag.

**Clean windows.** The kills, the screen and the DEV Holm entry use the 155 windows that open and close inside
2006-01-03..2018-12-31. All 395 DEV windows are reported (S7), and the 1990-2005 windows separately (inside the
published sample, not independent evidence).

**Primary statistic.** y_m = d_m - max(0, mu_C) on the clean windows (section 7.2). Reported: the window's mean daily
index excess return against other days (McConnell-Xu's comparison), by period.

**Power** (per-window SR of the rule against 1x [THEORY §8.5; A §5.4]):

| Effect size | SR_e | t on DEV (155) | t on HOLDOUT (94) |
|---|---|---|---|
| published | 0.243 | 3.0 | 2.4 |
| 42% of published | 0.090 | 1.1 | 0.9 |

The first Holm step on HOLDOUT needs t >= 2.81. THEORY's companion F-REB (pension rebalancing) is not registered
(section 5.7), so TOM1 is estimated alone.

### 5.5 META: a machine-learning filter of TOM1's windows (META1, META2)

**Mechanism.** The turn-of-month pay may depend on month-end rebalancing pressure (the flow behind F-REB, whose
published trigger could not be specified because the full paper was not read [THEORY A.7]) and on liquidity, read
through volatility. A filter can learn when to skip a window. **Prior evidence:** every ML model in the levered study
failed (M01-M09, PyTorch P02-P07) [LEARNED §1.9]; the family is small and counts in K.

**Features** (10, at the close of s - 1 where s is the window's entry session; at s under S1; C is the rounded ^GSPC
close, v the rounded VIX). Merged from A's 8 and B's 10:

| # | Feature | From |
|---|---|---|
| 1 | v_{s-1} | A, B |
| 2 | log(v_{s-1} / v_{s-6}) | A |
| 3 | log(v_{s-1} / v at the previous month's last close) | B |
| 4 | RV21 at s - 1 (as MAP2) | A, B |
| 5 | C_{s-1} / SMA200_{s-1} - 1, SMA200 the mean of the 200 closes ending at s - 1 | A, B |
| 6 | log(C_{s-1} / C at the previous month's last close), the month-to-date return | A, B |
| 7 | log(C_{s-1} / C_{s-6}), the 5-session return | B |
| 8 | rf at s - 1 | A, B |
| 9 | the ^TNX close at s - 1 minus the ^TNX close at the previous month's last close, in yield points (the bond leg of rebalancing pressure) | B |
| 10 | quarter-end flag: the window's month m is March, June, September or December | B |

Dropped: A's 21-session return (it nearly equals feature 6 at the second-to-last session of a month), A's 1-session
return (feature 7 covers the short horizon), B's December flag (a sparse dummy, one window in twelve,
already inside the quarter-end flag). Each feature is standardized with the mean and standard deviation (ddof 0) of that refit's training
rows.

**Label.** b_m = 1 if w_m > 0, else 0, with w_m = TOM1's window excess over C1 at the primary costs (TOM1's d_m).

**Purged walk-forward inside DEV** [A §5.5, C.4]: one refit per test year Y = 2000..2018 (19 refits). Training rows
for year Y: the windows that open from January 1990 and whose exit session index is at most idx(the first entry
session of year Y) - 21 (a purge plus a 21-session embargo; draft B used 5). Test rows: the windows that open in Y
(December 2018 excluded: its exit is in HOLDOUT). The out-of-fold set has 227 windows; the first refit trains on 119
(rechecked).

**META1, gradient boosting.** `sklearn.ensemble.HistGradientBoostingClassifier(loss="log_loss",
learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
random_state=SEED+600)` (scikit-learn 1.10.0 in /home/user/.venv-edge); p = `predict_proba[:, 1]`.

**META2, PyTorch.** Linear(10, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 16) -> ReLU -> Dropout(0.2) -> Linear(16, 1);
BCEWithLogitsLoss (mean); Adam(lr=1e-3, weight_decay=1e-3); 300 full-batch epochs; float32 on CPU;
`torch.set_num_threads(1)`; `torch.use_deterministic_algorithms(True)`; seeds SEED+500..SEED+504 with
`torch.manual_seed` before each initialization; p = the mean of the 5 networks' sigmoid outputs in eval mode. Runs
in /home/user/.venv-torch (torch 2.15.0+cpu, pandas and pyarrow present; no yfinance, so it reads only files written
by the guarded loaders).

**Decision.** Take window m if p_m >= 0.5; otherwise skip the add (the book stays at 1x through the window). No class
weights.

**HOLDOUT and LIVE.** One final model per learner, trained on every window from January 1990 whose exit close is on
or before 2018-12-31, then frozen; its sha256 goes into FINALISTS.json. No refit on HOLDOUT or LIVE data.

**Statistic.** The value added over random same-size subsets (C4-META): v_m = (1{take_m} - q) w_m, whose mean over
random same-size subsets is exactly 0, with a permutation p (section 7.2). Kills (K2, K3, K9):
- the value added is <= 0 (K3);
- the filtered policy's mean excess over C1, the mean of 1{take_m} w_m, is <= 0 (K3);
- the mean of (w_m - mu_C) over the taken windows is <= 0: the filter must beat random adds [B §8.6] (K3);
- the out-of-fold AUC is <= 0.5, or the take share q is outside [0.1, 0.9] (K9);
- fewer than 12 skipped or 12 taken out-of-fold windows (K2).

### 5.6 The variants, their IDs and the K count

| # | ID | Family | Draft A ID | Draft B ID | State or trigger | Exposure path | Base | DEV window (statistic) | DEV n | HOLDOUT n (expected) | Primary control | Route |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | MAP1 | MAP | A1 | D1 | rounded VIX hysteresis 20.74 / 17.40 | calm 2, high 1 | 1 | 1990-01-02..2018-12-31 | 43 cycles | 12.4 | C1 and C3 | adoption + superiority |
| 2 | MAP2 | MAP | A2 | D5 (merged) | RV21 hysteresis 0.1595 / 0.1310 | calm 2, high 1 | 1 | 1986-01-02..2018-12-31 | 56 cycles | 14.2 | C1 and C3 | adoption + superiority |
| 3 | FEAR1 | FEAR | B1 | F3 | ^GSPC <= -2%, first in 21 sessions | 1 -> 2 at t + 1, back at t + 6 | 1 | 1986-01-02..2018-12-31 | 75 | 18.0 | C1 and mu_D | superiority |
| 4 | FEAR2 | FEAR | (none) | F4 on F3's trigger | as FEAR1 | +1/3 at t + 1, t + 2, t + 3; each back after 5 sessions | 1 | 1986-01-02..2018-12-31 | 75 | 18.0 | C1 and mu_D | superiority |
| 5 | Y1 | Y | C1y | Y1 | FEAR1's episodes | FEAR1 + 3x take-profit +7.5%, proceeds to cash | 1 | 1993-02-01..2018-12-31 | 59 | 18.0 | C5 | superiority |
| 6 | TOM1 | TOM | D1 | C1 | second-to-last close of m to third close of m + 1 | 1 -> 2 | 1 | clean windows 2006-2018 | 155 | 94 | C1 and mu_C | superiority |
| 7 | META1 | META | E1 | M1 | TOM1's windows, HGB p >= 0.5 | TOM1 when taken | 1 | out-of-fold 2000-2018 | 227 | 94 | C4-META | superiority |
| 8 | META2 | META | E2 | M2 | TOM1's windows, MLP p >= 0.5 | TOM1 when taken | 1 | out-of-fold 2000-2018 | 227 | 94 | C4-META | superiority |

**K = 8** (MAP 2, FEAR 2, Y 1, TOM 1, META 2), well under the limit of 60. Sensitivities, reported forms and
structural checks are registered with role "sensitivity" and never count in K, because they never select or label
(section 14). The registry must hold exactly these 8 specs (Appendix A) before any DEV number.

### 5.7 Considered and not registered

| Idea | Draft | Why not registered | Source |
|---|---|---|---|
| VIX tercile maps 2/2/1 and 3/2/1 | B (D2, D3) | the same state variable as MAP1 with 23.3 changes a year; after the repo's costs +0.53% / +0.37%/yr remain (formula) | THEORY A.4, §9.1; A §5.6 |
| Trend map 2/1 (200-day average) | B (D4) | ranks below the VIX map on every count; non-inferiority passes with probability 0.47 if true and 0.30 at zero; pooled t 0.60 (formula); the 200-day rule's record here (T05) | THEORY A.4; A Appendix A.3; LEARNED §1.9 |
| Half-Kelly tercile map; 3/1 hysteresis map | B (D6, D7) | size variants: leverage does not raise t and the sizing layer handles size; the half-Kelly tercile map changes state 23.4 times a year and has the weakest power of B's maps (t 0.46 against the mix) | THEORY B, §8.4; B §8.1 |
| Spray baskets as tested variants (sector and broad basket under MAP1's state; sector members on their own RV21 states) | B (S1, S2, S3) | the same drag mechanism on another vehicle, t 0.6-0.7 on DEV and HOLDOUT power below 0.01; the basket gain is arithmetic (V3). Both baskets are reported for every variant (S8); S3's nine pairs of member cut points add parameters without a new mechanism | B §8.2, B.11 |
| -3% trigger, VIX > 30 trigger, NDX -4.5% trigger | B (F1, F2, F5); THEORY F-FEAR | expected HOLDOUT episodes 8.9, 6.5 and under 12: cannot reach "tested"; F5 also has NDX's dividend gap before 2004 [DATA R12]. Depth (P1) and VIX (P2) evidence is kept inside FEAR1 | A Appendix A.2; B §8.3 |
| Take-profit in the VIX > 30 add; +20%/-15% bracket in the -3% add | B (Y2, Y3) | parents not registered; close stops gap and lose under reversion | THEORY B, §4.3 |
| TOM at 1 -> 3 | B (C2) | the same t as 1 -> 2 with more drag; leverage does not raise t | THEORY B, §8.4 |
| F-REB (pension and balanced-fund month-end rebalancing) | both | the trigger must come from the full Harvey-Mazzoleni-Melone paper, which was not read; adding it needs an amendment before any DEV number (K = 9) | THEORY A.7 |
| Cash below the 200-day average | both | dominated (about -0.24%/yr at the prior) | THEORY A.6, C |
| A take-profit or stop on its own, outside FEAR | both | Wald; 0 of 23 exit rules beat their controls | THEORY (4.1); LEARNED §0, §4 lesson 1 |
| Leveraged NDX, SOX or TECH maps; tech baskets | both | Kelly 0.39 / 0.11 at the prior; correlations 0.85-0.96 | THEORY A.2, A.3, B |
| 2x single-stock funds | both | hindsight universe; costs from 2022-26 only; 47.2%/yr hurdle; T05 | DATA R10, R13; THEORY A.1; LEARNED §1.9 |
| Inverse funds | both | negative long-run growth under a positive premium; no state-level mechanism here | THEORY B |
| A MAP + FEAR composite (de-lever in high states, add briefly after shocks) | B | the two bet in opposite directions in the same state; only the LIVE combination rule (section 6.4) decides positions | B §3.3 |
| Never-rebalanced baskets | both | not diversification | THEORY B |
| Pre-FOMC drift; trading ahead of closing flows; tax-loss and January effects; volatility-control deleveraging as its own family | both | faded, needs intraday data, sources unread, or not measurable apart from the volatility premium | THEORY C; B §14 |

---

## 6. Sizing layer, spray in LIVE and combination

### 6.1 The tests use one fixed step

Every registered test moves exposure by exactly one unit (1 -> 2), in one step or three thirds, or removes the 3x leg
after a Y1 fill. The t statistic of a rule does not depend on how much leverage it uses [THEORY B, §8.4], so the
sign question is separate from the size question. The layer below is fixed now and applied only to a rule that
reaches "sized" in LIVE (section 10.6). For finalists it is reported, never selected on.

### 6.2 Fractional Kelly with a fixed fraction and a cap at the tested exposure

- f = 0.5: half Kelly keeps three quarters of the growth at a quarter of the variance [LEARNED §3.8].
- **Overlays (FEAR1, FEAR2, Y1, TOM1, META)** [A §6.2; B §9.3(c)]:
  1. per episode, x_e = the sum over the add's sessions of (r1,t - rf_t d_t), the 1x fund's excess over cash;
     pooled over DEV and HOLDOUT episodes;
  2. mu = mean(x_e), v = var(x_e) (ddof 1), t_x = mu / sqrt(v / n); Thorp's shrink s = t_x^2 / (1 + t_x^2)
     [LEARNED §3.8];
  3. the episode's exposure is e_w = min(e_reg, max(1, f s mu / v)), with e_reg = 2, the tested exposure. Sizing
     never goes beyond what was tested.
  4. e_w is computed once, at promotion, from frozen numbers, and never re-estimated from LIVE data without a new
     registration. Y1 uses FEAR1's e_w for its leg.
- **MAP.** An adopted map keeps its registered exposures, 2 and 1; both satisfy V2 (section 4.3).
- **Caps.** e <= 3 always (the 3x fund alone, no margin); the per-fund cap is met by section 6.3.

### 6.3 Spray and the per-fund cap in LIVE

- A single-index rule is logged and, once sized, implemented on the S&P 500 V1 book. Where a per-fund cap of 25%
  applies [LEARNED §4 lesson 9], the implementation is the issuer split of section 4.4 (UPRO and SPXL for the 3x
  half; SPY and a second S&P 500 1x issuer for the 1x half), after V4 for every fund used.
- The spray forms are logged as informational rows for a finalist whose HOLDOUT spray result (S8) has the same sign
  as its single-index result; a spray form is never sized unless a later amendment registers it as the rule.

### 6.4 Combining rules in LIVE [A §6.4]

- Exposure is e_t = min(3, max(e_base, e_w of every overlay that is on)), with e_base the adopted map's exposure, or
  1. With every e_w <= 2 the book never exceeds 2.
- A Y1 take-profit removes only the 3x units bought for its own overlay.
- No combination was tested. Each rule's statistics are its own; the combination rule only decides positions.

---
## 7. Episodes, statistics and inference

### 7.1 Episodes

The minimum is 12 independent episodes in any window used for a decision [PREREG_P §10; LEARNED §4 lesson 12]. An
episode belongs to a window only if it lies wholly inside it (section 3.1).

| Variant | Episode (the independent unit) | Sessions summed | DEV n | Expected HOLDOUT n | Per-episode value |
|---|---|---|---|---|---|
| MAP1, MAP2 | a cycle: the sessions from one entry into the high state up to the session before the next entry; the sessions before a window's first entry form its first cycle (section 3.1) | the cycle's | 43 / 56 | 12.4 / 14.2 | d_e = sum over the cycle of (lr_rule,t - lr_ctrl,t), ctrl = C1 or C3 |
| FEAR1 | a trigger episode (section 5.2) | t + 1 .. t + 6 (6) | 75 | 18.0 | d_e = sum of (lr_rule,t - lr_C1,t); y_e (section 7.2) |
| FEAR2 | the same trigger episode | t + 1 .. t + 8 (8) | 75 | 18.0 | as FEAR1 |
| Y1 | FEAR1's episodes with the decision session on or after 1993-02-01 | the 3x leg from its purchase at t + 1 to FEAR1's exit close t + 6 | 59 | 18.0 | d_i = g_i^TP - c_i (section 7.2) |
| TOM1 | a month's window | the entry session .. the exit session (5) | 155 clean (395 in DEV) | 94 | d_m = sum of (lr_rule,t - lr_C1,t); y_m |
| META1, META2 | every TOM1 window of the evaluation set, taken or not | as TOM1 | 227 out-of-fold | 94 | v_m = (1{take_m} - q) w_m |

- The entry session is in the sum because its lr carries the entry cost. Outside its windows an overlay holds the same
  1x fund as C1, so their daily differences are exactly 0 there.
- **Reported as another episode unit:** calendar quarters for MAP (a quarter with fewer than 40 sessions inside the
  window is merged with its neighbour inside the window) [B §10.1].

### 7.2 The primary statistics (one-sided; H1: the variant beats its primary control)

**Common to every episode statistic.**
- Mean, standard deviation (ddof 1), t = mean / (sd / sqrt(n)), p = P(T_{n-1} >= t) (Student t, n - 1 df).
- The most influential episode is the one with the largest value of the statistic; the mean and t are recomputed
  without it (t_loo).
- Episode bootstrap: i.i.d. over episodes, B = 9,999, 90% percentile interval (seed SEED + 200 + i). Sensitivity S6:
  Newey-West(3) standard errors on the sequence of episodes.

**MAP1, MAP2 (superiority; enters Holm).** Four one-sided p-values: the per-cycle t of d_e against C1 and against C3
(Student t, cycles - 1 df), and the Newey-West(21) t of the daily difference against C1 and against C3 (normal).
p_MAP = the largest of the four (intersection-union: "beats holding 1x and beats holding the same average exposure").
C3's e-bar is the variant's mean held exposure over the window of the statistic (DEV, HOLDOUT or pooled). The
adoption test is section 9.5.

**FEAR1, FEAR2, TOM1 (intersection-union with random adds)** [B §10.2; A §2.3].
- d_e is the episode's sum of daily differences against C1, costs included.
- D(s) is the same add (same tranches, weights and time exits) entered at close s with base exposure 1: FEAR1 the
  6 sessions s..s + 5; FEAR2 tranches at s, s + 1, s + 2 with exits at s + 5, s + 6, s + 7 (8 sessions); TOM1 the 5
  sessions s..s + 4. The in-window log difference does not depend on the book's level (every trade and cost is
  proportional), so D(s) is computed once per s.
- mu_D (FEAR1, FEAR2) and mu_C (TOM1) are the means of D(s) over every session s of the statistic's window whose add
  ends inside the window, including sessions inside the rule's own episodes.
- y_e = d_e - max(0, mu): the add must beat both not adding (C1) and adding at random. One-sided Student t on y_e.

**Y1 (exact time-matched control C5, leg level)** [A §7.2].
- For episode i, the 3x leg is bought at FEAR1's entry close t + 1 for cash X_i (purchase cost included). Session k
  (k = 1..5) is t + 1 + k; session 5 is FEAR1's exit close t + 6.
- g_i(tau): the log of (the leg's value at t + 6 if it is sold at the close of session tau, the proceeds net of the
  sale cost then held in cash to t + 6, at the cash index) / X_i, for tau = 1..5.
- g_i^TP: the same under the take-profit: sold in the fill session k at the open or at the limit (section 4.9), the
  proceeds held in cash, without interest until that session's close, then at the cash index to t + 6; the leg's
  realized holding time tau_i = k, or 5 if the limit never filled.
- C5: c_i = (1/n) sum over j of g_i(tau_j), the Rao-Blackwellized mean over the episodes' realized holding times;
  d_i = g_i^TP - c_i; one-sided Student t on d_i.
- C5-U (kill K10): c_i^U = (1/5) sum over tau = 1..5 of g_i(tau); d_i^U = g_i^TP - c_i^U.
- C5-T (reported): T* = the integer nearest the mean of tau_j (halves round up); g_i^TP - g_i(T*).

**META1, META2 (value added).**
- w_m = TOM1's d_m for window m at the primary costs; q = the share of evaluation windows the model takes.
- v_m = (1{take_m} - q) w_m, so the sum of v_m = (sum of w over the taken windows) - q (sum of w over all windows):
  the excess over the mean of every same-size random subset, which is exactly 0 under random selection.
- p = (1 + #{subsets with a value added >= the observed}) / (1 + 9,999), over 9,999 random same-size subsets of the
  evaluation windows (seed SEED + 700 + i). This p enters Holm. The t of v_m is reported and is the t of K5 and T3.
- Reported: the excess over C1, the mean of 1{take_m} w_m; the mean of (w_m - mu_C) over the taken windows; the
  out-of-fold AUC of p_m against the label.

### 7.3 Statistics on daily series

- delta_t = lr_rule,t - lr_ctrl,t, annualized 252 x mean(delta).
- `letf_engine.excess_stats(lr_rule, lr_ctrl, nw_lags=21, block=21.0, B=9999, seed=SEED + 300 + i)`: the annualized
  excess, its Newey-West(21) t (Bartlett), a stationary-bootstrap 95% interval and a one-sided bootstrap p. S6 uses 63
  lags and block 63.
- SE_NW = excess_ann / nw_t, the Newey-West standard error of the annualized excess (used by the non-inferiority test,
  section 9.5).
- **The daily primary-excess series z_t** (used by DSR and PBO) [B §10.5]:

  | Variant | z_t |
  |---|---|
  | MAP1, MAP2 | delta_t against C1 |
  | FEAR1, FEAR2, TOM1 | delta_t against C1, minus max(0, mu) / l on each of the episode's l summed sessions |
  | Y1 | delta_t of the Y1 book against the C5-T book (the deterministic time-matched book; C5 itself is leg-level) |
  | META1, META2 | (1{take_m} - q) x TOM1's delta_t against C1 on each session of window m; 0 elsewhere |

### 7.4 Multiple testing (K = 8)

**Holm (the decision).**
- One family of m = 8: every variant's primary p (section 7.2), at DEV (reported, not a kill) and at the single
  HOLDOUT read (decision), where a variant not read on HOLDOUT enters with p = 1 (section 9.6 shows this is valid and
  conservative). The same convention is applied to the pooled DEV + HOLDOUT p-values (T7).
- Adjusted p_(i) = max over j <= i of min(1, (m - j + 1) p_(j)).
- Variant k passes if its adjusted p <= alpha_k = P(T_{n_k - 1} >= 2), the owner's t >= 2 at its own degrees of
  freedom [LEVERED §12; PREREG_P §10], with n_k its number of episodes in the window read (MAP: cycles; META:
  windows). The family-wise error is at most the largest alpha_k: 0.0354 at 12 episodes, 0.0242 at 94.
- alpha(df): 11: 0.0354; 12: 0.0343; 13: 0.0334; 17: 0.0309; 42: 0.0260; 55: 0.0252; 58: 0.0251; 74: 0.0246;
  93: 0.0242; 154: 0.0236; 226: 0.0233 (Appendix C).
- t thresholds at Holm steps 1-5 (multipliers 8, 7, 6, 5, 4) for a Student-t p (Appendix C):

  | df | step 1 | step 2 | step 3 | step 4 | step 5 | used by |
  |---|---|---|---|---|---|---|
  | 11 | 3.17 | 3.10 | 3.01 | 2.91 | 2.79 | MAP1 on HOLDOUT (12 cycles) |
  | 13 | 3.11 | 3.04 | 2.96 | 2.86 | 2.74 | MAP2 on HOLDOUT (14 cycles) |
  | 17 | 3.02 | 2.96 | 2.88 | 2.80 | 2.69 | FEAR1, FEAR2, Y1 on HOLDOUT (18) |
  | 42 | 2.86 | 2.81 | 2.75 | 2.68 | 2.59 | MAP1 on DEV (43 cycles) |
  | 55 | 2.84 | 2.79 | 2.73 | 2.66 | 2.58 | MAP2 on DEV (56) |
  | 58 | 2.84 | 2.79 | 2.73 | 2.66 | 2.58 | Y1 on DEV (59) |
  | 74 | 2.82 | 2.77 | 2.72 | 2.65 | 2.57 | FEAR1, FEAR2 on DEV (75) |
  | 93 | 2.81 | 2.76 | 2.71 | 2.64 | 2.56 | TOM1, META on HOLDOUT (94) |
  | 154 | 2.79 | 2.75 | 2.69 | 2.63 | 2.55 | TOM1 on DEV (155 clean) |
  | 226 | 2.78 | 2.74 | 2.69 | 2.62 | 2.54 | META on DEV (227) |

**Also computed (reported unless a label condition says otherwise).**
- Benjamini-Hochberg at q = 0.10 on the same p-values.
- **DSR** (T7 on the pooled window): `fearsignal.trading.multitest.deflated_sharpe(z, sr_trials, N=8)` per variant,
  with z its daily primary-excess series (section 7.3) on the common window 2000-01-03..2018-12-31 (pooled:
  2000-01-03..2026-11-27) and sr_trials the 8 per-session Sharpe ratios of the z series on that window.
- **PBO by CSCV** with S = 16 (`multitest.pbo_cscv(M, S=16)`, M = sessions x variants of z): MAP (MAP1, MAP2) on
  1990-01-02..2018-12-31; FEAR (FEAR1, FEAR2) on 1986-01-02..2018-12-31; META (META1, META2) on
  2000-01-03..2018-12-31; the whole program (8 variants) on 2000-01-03..2018-12-31. All on DEV. T8 uses the family
  values.
- **Calibrated SPA_c and White's Reality Check.** `fearsignal.spa.spa_calibrated(d, block=21.0, B=999, R=999,
  variance="sb", studentize="fixed", seed=SEED + 400)` with d the sessions x variants matrix of the books' daily
  differences against C1, and seed SEED + 401 against CTRL-LEV. DEV: the 8 variants on the common window
  (reported). HOLDOUT: the finalists on 2019-01-02..2026-11-27 (against C1 it is label condition T9); pooled
  (reported). The plain SPA_c is 2-2.6 times oversized on this project's data, so the calibrated p is the one read
  [THEORY §8.2; spa.py docstring]; its actual level is about 6-7% at a nominal 5%. White's p is the SPA_u p of
  `spa.spa` with the same inputs and B = 9,999. Timing on a synthetic matrix of the same shape (Appendix C): about
  9 minutes per benchmark for the DEV matrix (4,779 x 8) and 5 for a HOLDOUT matrix (1,990 x 5), one process, so
  B = R = 999 is feasible and is not lowered.
- **StepM** (`multitest.stepm`, alpha 0.10, block 21, B = 9,999, seed SEED + 450) on the same matrices.
- **Effective number of trials** (`multitest.effective_trials`) on the z matrix: reported. MAP1 and MAP2 share the
  volatility state; FEAR1, FEAR2 and Y1 share the trigger; TOM1, META1 and META2 share the windows.
- **The best of 8 null rules.** E[max z] = 1.459 (THEORY formula 8.1): an annual Sharpe ratio of 0.254 on 33 years,
  0.271 on 29 and 0.335 on 19 is what the best of 8 useless rules shows on average.

### 7.5 Seeds

SEED = 20261218, the engine's. Every random draw uses `numpy.random.default_rng(SEED + offset)`. HOLDOUT-only
computations add 1,000 to the offset and pooled ones 2,000.

| Offset | Use |
|---|---|
| 100 + i | C4 random placement (FEAR1, FEAR2, TOM1) |
| 200 + i | episode bootstrap |
| 300 + i | stationary bootstrap |
| 400, 401 | SPA_c against C1 and against CTRL-LEV |
| 450 | StepM |
| 500..504 | META2 networks (`torch.manual_seed`) |
| 600 | META1 |
| 700 + i | C4-META permutations |
| 800 + j | synthetic checks of section 13 (j = 0 null world, 1 regime world, 2 reversion world, 3 turn-of-month world) |
| 901 | the look-boundary simulation of section 10.6 (run for this merge) |
| 902 | the SPA timing test of section 7.4 (synthetic, run for this merge) |

Variant index i: MAP1 = 1, MAP2 = 2, FEAR1 = 3, FEAR2 = 4, Y1 = 5, TOM1 = 6, META1 = 7, META2 = 8.

### 7.6 Power, the expected outcome, and what HOLDOUT can show

**Power of the HOLDOUT-only test at the first Holm step** (m = 8; one-sided; noncentral t; the value at m = 1 in
brackets; Appendix C):

| n (variants) | SR_e 0.09 | 0.15 | 0.24 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|---|
| 12 (MAP1) | 0.01 (0.06) | 0.01 (0.09) | 0.03 (0.15) | 0.04 (0.20) | 0.13 (0.42) | 0.29 (0.67) | 0.51 (0.86) |
| 14 (MAP2) | 0.01 (0.06) | 0.02 (0.10) | 0.03 (0.16) | 0.05 (0.22) | 0.16 (0.47) | 0.36 (0.73) | 0.61 (0.90) |
| 18 (FEAR1, FEAR2, Y1) | 0.01 (0.07) | 0.02 (0.10) | 0.04 (0.18) | 0.06 (0.25) | 0.22 (0.56) | 0.50 (0.83) | 0.77 (0.96) |
| 94 (TOM1, META) | 0.03 (0.13) | 0.09 (0.30) | 0.32 (0.63) | 0.54 (0.82) | 0.98 (1.00) | 1.00 (1.00) | 1.00 (1.00) |

**Smallest per-episode SR detectable on DEV** (t = 2; the screen p <= 0.10 of section 8.4):

| Variant | n | SR_e for t = 2 | SR_e for p <= 0.10 |
|---|---|---|---|
| MAP1 | 43 | 0.305 | 0.199 |
| MAP2 | 56 | 0.267 | 0.173 |
| Y1 | 59 | 0.260 | 0.169 |
| FEAR1, FEAR2 | 75 | 0.231 | 0.149 |
| TOM1 (clean) | 155 | 0.161 | 0.103 |
| META1, META2 (out-of-fold) | 227 | 0.133 | 0.085 |

**What HOLDOUT can and cannot show** [B §12.3].
- Expected HOLDOUT episodes reach 12 for every registered variant (that was criterion (b), section 5.0); the
  probability of at least 12 is 0.58 for MAP1 (12.4 expected), 0.76 for MAP2 (14.2) and 0.94 for the FEAR trigger
  (18.0), by a Poisson approximation, and about 1 for TOM1 (94 calendar windows).
- No always-on map can show superiority on HOLDOUT: its formula t is 0.38-0.47 (section 5.1). Its HOLDOUT read is
  for adoption (section 9.5), the mechanism check and the sign by regime.
- TOM1 at the published size passes the first Holm step with probability 0.32, and at 42% of it with 0.03.
- FEAR1 needs a HOLDOUT SR_e near 0.7 for even odds.
- The label is read on HOLDOUT episodes, as both drafts do: a pooled label would rest mostly on the DEV sample that
  chose the finalists. The pooled tests are required as well (T7) and reported.
- **Expected outcome, stated now:** "promising" or "failed" for most finalists; the LIVE log (section 10) continues
  the evaluation. This design accepts low power for a low false-positive rate [LEARNED §0, §4 lessons 1, 2].

---

## 8. DEV stage: kill rules and finalists

### 8.1 Before any DEV number (after the freeze)

1. Build IMPL-1..IMPL-10 (section 13) and pass their tests; EVAL passes its equivalence tests (section 4.11).
2. Run `letf_engine.future_perturbation_check` on every registered variant and every control. Any look-ahead is fixed
   before any DEV number is read. A variant that cannot be fixed is dropped and still counts in K.
3. Run the synthetic checks (i)-(iv) of section 13 and meet their requirements.
4. Record the code commit, the data manifest sha256 (`data/raw/letf/manifest.json`) and this file's frozen sha256 in
   the registry header.
5. Register the 8 specs of Appendix A with role "registered" (`letf_engine.evaluate_trial(window="DEV")`).
   `count_trials(window="DEV")` must return MAP 2, FEAR 2, Y 1, TOM 1, META 2.
6. If costs were measured before the freeze (section 4.7), the amendment that raised them is recorded.

### 8.2 What is computed on DEV

For every variant, on its DEV window (section 3.1), under the primary convention:
- G, the primary statistic and every control of section 2.3;
- the secondary metrics (section 2.4), the regime tables (section 2.5), twice and low costs;
- the sensitivities S1-S21 (section 11), the reported spray forms (S8) and the quarters for MAP;
- DSR, PBO, SPA_c, StepM, the Holm and BH flags (section 7.4).

Every computed variant and sensitivity is logged with `letf_engine.register_trial` (with its spec hash and `role`:
registered or sensitivity). Only the 8 registered variants count in K. A sensitivity used to change any decision
becomes a trial and raises K by amendment.

**Bugs found after DEV numbers are seen:** fix, rerun every variant, report both runs and the difference. A fix that
changes a spec is a new trial (K + 1) and is disclosed [B §11.2].

### 8.3 Kill rules (any one kills; each on the variant's DEV window)

| Rule | Kills a variant when |
|---|---|
| K0 gate | it fails the future-perturbation check or EVAL's equivalence tests and cannot be fixed before any DEV number |
| K1 wipe | the book's value reaches 0 (no index series is wiped on DEV, section 4.6; a sanity check) |
| K2 episodes | it has fewer than 12 DEV episodes. META: fewer than 12 skipped or 12 taken out-of-fold windows |
| K3 sign | FEAR1, FEAR2, TOM1: mean y_e <= 0. Y1: mean d_i <= 0. MAP: the smallest of the four t-values of section 7.2 is below -1.0, or the annual excess over C1 is <= -2%/yr. META: the value added <= 0, or the mean of 1{take_m} w_m <= 0, or the mean of (w_m - mu_C) over the taken windows <= 0 |
| K4 costs | at twice the costs (section 4.7) the primary DEV estimate is <= 0. MAP: at twice the costs the non-inferiority lower bound (estimate - 1.645 SE_NW) is below -2%/yr |
| K5 influence | the mean of the statistic without the most influential episode is <= 0 |
| K6 regime harm | the calm or the volatile cell has t <= -2.0, counting only cells with at least 6 episodes. MAP: the session-level daily difference against C1 in cells with at least 504 sessions. FEAR1, FEAR2, Y1: the trend cells (above, below the 200-session average) too |
| K7 timing controls | FEAR1, FEAR2, TOM1: the estimate against C3 is <= 0, or the C4 random-placement p is above 0.5. MAP: the circular-shift p is above 0.5 |
| K8 MAP mechanism | next-session realized volatility in the high state is below 1.5 times the calm state's, states read at the previous close |
| K9 META filter | the out-of-fold AUC is <= 0.5, or the take share q is outside [0.1, 0.9] |
| K10 Y1 | the mean of d_i^U against C5-U is <= 0, or FEAR1 is killed |
| K11 FEAR mechanism | the Spearman rank correlation of y_e with the rounded VIX at the trigger close (episodes from 1990) is negative with a one-sided p <= 0.05 (P2 falsified) |

**Why K6 is not a plain sign rule** [A §8.2]. A strict sign rule on DEV would kill true effects too often: for 19
calm-state episodes at a true SR_e of 0.25, P(negative sign) is about 0.14. The sign requirement is applied at HOLDOUT
(T5), following LEARNED §4 lesson 14 and THEORY §9.3.

### 8.4 Eligibility and finalists (at most 5)

**Eligible:** alive after section 8.3, and
- EL1 (screen; B's E5) the primary DEV one-sided p is <= 0.10 (MAP is exempt: its route is adoption, section 9.5; for META it
  is B's requirement that the filter beat the 90th percentile of random skips);
- EL2 (count) the projected HOLDOUT episode count is at least 12: the DEV rate x 7.9 years (MAP: entries x 7.9 / DEV years +
  1); META: the out-of-fold take share and skip share, each x 94, are both at least 12.

**Finalists, in this fixed order** (by expected HOLDOUT power and by the program's structure, never by DEV results):
1. slot 1 is reserved for MAP1 if eligible, else MAP2 [B §11.4];
2. then TOM1, FEAR1, Y1 (only if FEAR1 is a finalist), the META variant with the larger DEV t of v_m (META1 on a tie),
   FEAR2;
3. any slot left goes to the other MAP variant.

Limits: at most 5 finalists, at most 2 per family, at most 1 META variant. If a family's DEV PBO is above 0.5, at most
1 finalist comes from it and its label is capped at "promising". If no variant is eligible, no rule is read on
HOLDOUT; only the V4 tracking checks and the structural reports go ahead.

### 8.5 FINALISTS.json

Written once, after the DEV report and before any HOLDOUT read, at `research/fy/results/FINALISTS.json`. It records:
- for each finalist: id, spec_hash, family, route (superiority or adoption + superiority), primary control and
  statistic, the DEV summary (estimate, t, p, n, Holm and BH flags, DSR, the regime table), the HOLDOUT data source
  (section 4.5), `live_hook` = {module (a path under research/fy/code), function, sha256, inputs} [LIVE §16],
  `holdout_passed` and `label` (filled at the read);
- for META: the sha256 of each frozen final model file;
- the engine version, the code commit, the data manifest sha256, this file's frozen sha256.

Its sha256 is recorded in the trial registry. The guard then allows the HOLDOUT read and logs it.

---
## 9. HOLDOUT: the one read

### 9.1 Before the read

- This file is frozen and its sha256 recorded; the DEV report is written.
- EVAL has passed its equivalence tests (section 4.11) and every finalist its future-perturbation check.
- FINALISTS.json exists (section 8.5).
- No HOLDOUT number of any rule, fund or index has been computed by anyone (the disclosed console slips of the data
  build are in section 17).

### 9.2 Order [B §12.1]

1. Write FINALISTS.json. This opens the guard, which logs the read.
2. Compute the V4 tracking checks (section 4.5) for every actual fund the finalists use, and write them, before any
   performance number.
3. One continuous run per finalist from its DEV start to 2026-11-27, primary convention, primary data source; then
   the secondary source; then the sensitivities and the spray forms.
4. Write the HOLDOUT report.

No rerun with a change is allowed. A bug found after the read is fixed, the read is repeated, and both results and
the fix are published; the label is the lower of the two.

### 9.3 What is computed (once)

Per finalist:
- the HOLDOUT-only statistics (sessions 2019-01-02..2026-11-27, episodes wholly inside; states, averages and
  positions carried from the run's start) and the pooled statistics (the variant's DEV start..2026-11-27): the
  primary statistic, n, t, p, t_loo and the episode bootstrap interval. C3's e-bar, mu_D and mu_C are computed over
  the window of each statistic;
- Holm (m = 8, non-finalists at p = 1) on the HOLDOUT-only p-values (T2) and on the pooled p-values (T7); BH on both;
- the consistency z = (m_HO - m_DEV) / sqrt(se_HO^2 + se_DEV^2) on the primary statistic's scale (MAP: the daily
  excess over C1 with its Newey-West(21) SE; the others: the episode mean and its SE) (T6);
- the pooled DSR at N = 8 on 2000-01-03..2026-11-27 (T7);
- every control (section 2.3), the secondary metrics (section 2.4), the regime tables (section 2.5), the 2019-21 and
  2022-26 parts;
- the mechanism checks (T10); for MAP, the adoption test (section 9.5).

Over the finalists: the calibrated SPA_c on HOLDOUT against C1 (T9) and against CTRL-LEV (reported), pooled
(reported); StepM.

Reported only: Holm across the finalists alone (m = the number of finalists, less strict than T2); the secondary data
source; the sensitivities that apply (section 11); the spray forms (S8).

**Tracking check of the vehicle** [THEORY A.1; A §9.2]: SPY, SSO, UPRO and SPXL against the 1x, 2x and 3x synthetic
funds on HOLDOUT dates: slope / L in [0.9, 1.1], R^2 >= 0.95, the RMS daily error and the implied carry difference.
These are tracking statistics, not performance. A failure is reported beside every result, caps labels (T11) and
blocks LIVE sizing until it is explained.

### 9.4 Labels

**"tested"** requires all of T1-T11 (at least as strict as each draft's list) [A §9.3; B §12.4]:

| # | Condition |
|---|---|
| T1 | at least 12 independent HOLDOUT episodes wholly inside 2019-01-02..2026-11-27 (MAP: cycles; FEAR1, FEAR2, Y1: trigger episodes; TOM1: windows; META: at least 12 skipped and 12 taken windows) |
| T2 | the HOLDOUT-only primary p, Holm-adjusted over m = 8 with non-finalists at p = 1, is <= alpha_k = P(T_{n-1} >= 2) |
| T3 | the HOLDOUT t is >= 2 without the most influential HOLDOUT episode [PREREG_P §10] |
| T4 | the HOLDOUT primary estimate is > 0 at twice the costs |
| T5 | the sign of the HOLDOUT primary statistic is positive in the calm and in the volatile cell (section 2.5), counting cells with at least 5 HOLDOUT episodes (MAP: at least 252 sessions, the daily difference against C1); FEAR1, FEAR2 and Y1 also in both trend cells. Smaller cells are exempt and reported |
| T6 | the consistency z is >= -2 |
| T7 | pooled DEV + HOLDOUT: the Holm-adjusted p (m = 8, non-finalists at p = 1) is <= alpha_k; t >= 2 without the most influential pooled episode; DSR >= 0.95 |
| T8 | the family's DEV PBO is <= 0.5 (MAP, FEAR, META; TOM1 and Y1 have one variant each) |
| T9 | the calibrated SPA_c over the finalists on HOLDOUT against C1 has p_c_calibrated <= 0.05, and the finalist's own HOLDOUT excess over C1 is > 0 |
| T10 | the mechanism check: MAP, the HOLDOUT high/calm next-session volatility ratio is >= 1.5; FEAR1, FEAR2, the pooled rank correlation of y_e with the VIX at the trigger close is >= 0; META, the HOLDOUT AUC is > 0.5; Y1, TOM1: no separate check |
| T11 | V4 passed for every actual fund used; the primary and secondary HOLDOUT sources agree in the sign of the HOLDOUT primary estimate; no hygiene breach is recorded against the finalist's inputs |

**"promising":** not "tested", but the HOLDOUT primary estimate is > 0 and the consistency z is >= -2. **"failed":**
everything else. A MAP finalist that passes section 9.5 is "promising (non-inferior)" unless it is "tested".

**Flags, reported with any label:** the clean (2019-21) and semi-clean (2022-26) parts have opposite signs; the
secondary source alone would give a different label.

### 9.5 The adoption route for MAP finalists [A §9.4; THEORY A.4]

A MAP finalist is **adopted (non-inferior)** if all of these hold:
- (i) the pooled DEV + HOLDOUT non-inferiority test against C1 passes: z = (excess_ann + 0.02) / SE_NW >= 1.645,
  with Holm over the MAP finalists at 0.05 (with two MAP finalists the larger z must reach 1.960 and the other 1.645);
- (ii) the HOLDOUT annualized excess over C1 is at least the DEV excess - 2 sqrt(SE_DEV^2 + SE_HO^2);
- (iii) the HOLDOUT next-session volatility in the high state is at least 1.5 times the calm state's;
- (iv) the 2022-26 part is reported separately;
- (v) T11 holds.

These are THEORY A.4 (i)-(iv), with (vi), the one-session delay, built into the rule. The non-inferiority test at
twice the costs is reported. If both MAP finalists pass, MAP1 is adopted and MAP2 is logged as informational only.
Adoption shows no harm, not a gain; it never by itself gives "tested". An adopted map fills informational rows in
LIVE and is sized only after the LIVE promotion of section 10.6 [D2 §4.8].

### 9.6 Why Holm with non-finalists at p = 1 is valid and conservative [B §12.5]

- Let p_(1) <= ... <= p_(K) be the p-values all K = 8 variants would have on one sample (HOLDOUT for T2, pooled for
  T7). Real Holm adjusts p_(j) to max over i <= j of (K - i + 1) p_(i).
- Entering every non-finalist at 1 puts the finalists in the first positions. Take a finalist with rank j among the
  finalists. Every term of its real adjustment is bounded by a term of the convention: a finalist at global position
  i has finalist rank at most i; a non-finalist at position i is followed by a finalist of finalist rank at most i
  with a larger p.
- So each finalist's adjusted p under the convention is at least its real Holm value, and the rejections are a
  subset of real Holm's on that sample. Real Holm controls the family-wise error for any fixed set of K tests, so the
  convention does too, though DEV chose the finalists. On HOLDOUT the p-values do not depend on DEV; on the pooled
  sample they do, which is why T7 is a second requirement and not the label's basis.

### 9.7 Reporting

For each finalist the HOLDOUT report gives: the result table with every control; the calm and volatile split with
episode counts; terciles, trend, rate bands and years; the two HOLDOUT parts; the spray forms; the sensitivities; the
label and the reason for every failed condition. THEORY's own registrations appear as reported results: F-FEAR's sign
in each trend state (THEORY A.8) for FEAR1, and for the MAP finalists F-VOL's non-inferiority, the premium (the 1x
fund's excess over cash) by state with its standard error and the maximum drawdown (THEORY A.4 (iv)).

---

## 10. The LIVE forward log

LIVE_LETF §16 leaves per-rule logs and rule scoring to an amendment that arrives with the first rule. This section is
that specification. It changes no forecast column [LIVE §16; D2 §4.8].

### 10.1 Which rules

- Every finalist labeled "tested", "promising" or "promising (non-inferior)" at HOLDOUT gets rows. "Failed" rules get
  none.
- Until FINALISTS.json exists and the HOLDOUT read is done, the LIVE runs keep `rule_status = "no tested rule yet"`
  and blank rule columns [LIVE §16; D2 §4.8].
- The D2 hook columns fill only for a rule with `holdout_passed: true` (label "tested"), as "rule <id> informational
  (not sized)", then "rule <id> sized" after promotion. Other logged rules appear only in outputs/fy/rules; showing
  them in the hook needs an amendment of D2 §4.8 and LIVE §16 (section 18).

### 10.2 Files, timing and the record

- **One file per scheduled LIVE run:** `outputs/fy/rules/<run_id>.csv`, with run_id as in LIVE §9 (`<T>_am`,
  `<T>_pm`) [D2 §4.8].
- **The am run** (before the open of session T) logs the primary-convention decisions made from the close of T - 1,
  to be executed at the close of T.
- **The pm run** (about 3:25 pm of T) repeats the primary rows (same inputs; a difference is flagged
  `am_pm_mismatch`) and adds rows with convention `lag0_325pm`: decisions from 3:25 pm inputs (the live proxy of
  LIVE §4.3 for ^GSPC; the VIX at the run's time) for execution at the close of T. They are the LIVE counterpart of
  S1 and are never used for promotion.
- **The record** is chosen by LIVE §5.3 (the pm if sealed in time, else the am flagged `fallback_am`). Only record
  rows of convention `lag1` count for promotion.
- **Sealing.** Each file's sha256 goes into the run manifest and ledger before its execution close [LIVE §5.4]. A
  sealed file is never edited; a correction is a new row with `supersedes`; there is no back-fill. A LIVE episode
  counts only if its entry decision was sealed before the entry close.
- **Grading** writes `outputs/fy/rules/graded/<run_id>.csv`, append-only, keyed by row_id.

### 10.3 Rows and columns

One row per (rule, fund) for each logged rule: the 1x and 3x funds of the implementation (SPY and UPRO; with the
issuer split, SPY, the second 1x issuer, UPRO and SPXL, section 6.3), plus one book row per rule (`fund_role =
"book"`), plus the informational spray rows of section 6.3.

| Column | Definition |
|---|---|
| row_id | sha256 of (run_id, rule_id, fund, convention) |
| run_id, run_kind, sealed_utc | as in LIVE §9; am or pm |
| asof_close, decision_session, exec_close | the last close the decision uses; the session at whose close the order would execute |
| convention | `lag1` (primary) or `lag0_325pm` |
| rule_id, rule_version | the variant id (section 5.6); its spec_hash (`letf_engine.spec_hash`) |
| prereg_sha256, finalists_sha256, hook_sha256, engine_version | the frozen hashes and versions |
| label | tested, promising, promising (non-inferior), tested-LIVE, sized |
| rule_status | the D2 status string |
| fund, fund_role, underlying, L | ticker; 1x, 3x, cash or book; SPX; leverage |
| state inputs | vix_prev, rv21_prev, ret_prev, sma200_ratio_prev, map_state, trigger, in_window, episode_id, window_exit_session, p_meta (META) |
| action | hold, enter, exit, reset, tp_fill or none |
| e_target, w_target, w_held | the book's target exposure; the fund's target weight; the weight held before the trade |
| target_usd_per_10k, exposure_after | the fund's target value per $10,000 of book; the book's exposure after the trade |
| tp_px, tp_pct | the resting limit price on the 3x fund and its percent (Y1 only; empty otherwise) |
| stop_px | empty (no stop is registered) |
| horizon_sessions, time_out_session | MAP 1; FEAR1, FEAR2, Y1 the sessions left to the scheduled exit; TOM1, META the sessions left in the window |
| sigma_used, rf, nu_used | the model's inputs (annual) |
| p_tp_m0, p_stop_m0, p_time_m0, e_logg_m0 | model M0 (section 10.4); p_stop = 0; without a take-profit p_tp is empty and p_time = 1 |
| p_tp_m1, p_stop_m1, p_time_m1, e_logg_m1 | model M1 |
| model_version, param_hash, flags, supersedes | `fy-rule-prob-1.0`; the hash of the frozen inputs; row flags; the row_id superseded |

Graded file columns: exit_session, exit_reason (tp, tp_gap, time), realized_log_growth (leg and book),
realized_excess_vs_C1 (book), tp_hit, brier_tp, logscore_tp, e_logg_error, graded_at.

### 10.4 The probability models (closed form, reproducible)

**M0: GBM on the leg** [A §10.4; B §13.4].
- sigma = sqrt(252 v), v the last value of `letf_engine.ewma_var(r, lam=0.94, min_periods=20)` on the last 1,000 daily
  log returns of the rounded ^GSPC close through the decision point (with the live proxy for the pm convention).
- The leg's annual log drift nu = L (r + p) - ((L - 1) r + c_L) - L^2 sigma^2 / 2, with p = 0.05, r the T-bill rate at
  asof_close and c_L the registered carry; the leg's volatility is |L| sigma.
- Take-profit probability, the limit monitored continuously, a = log(1 + tp_pct), T = h / 252:
  p_tp = Phi((-a + nu T) / (|L| sigma sqrt(T))) + exp(2 nu a / (L sigma)^2) Phi((-a - nu T) / (|L| sigma sqrt(T))),
  which must equal `theory_letf.fp_min_cdf(a, -nu, |L| sigma, T)` to 1e-10 (a test). p_stop = 0; p_time = 1 - p_tp.
- E[min(tau, T)] = the integral from 0 to T of (1 - p_tp(u)) du, by Simpson's rule on 201 points; e_logg = nu E[min]
  + r (T - E[min]) (Wald-exact under the model). Without a take-profit, e_logg = nu T.
- The book row uses e = sum over funds of w_f L_f and the weighted carry.

**M1: M0 plus a haircut episode drift** [B §13.4]. For an episodic rule the leg's log drift gains 0.42 L delta / h
per session (252 times that per year), with h the episode's summed sessions, L the leg's leverage and delta the
frozen pooled DEV + HOLDOUT mean excess per episode of one added unit of exposure: the mean y_e of FEAR1 (for FEAR1
and Y1) or of FEAR2; the mean y_m of TOM1; for META, the mean of (w_m - max(0, mu_C)) over the taken windows. 0.42 is
THEORY §7.5's post-publication retention, used as a fixed winner's-curse haircut. For MAP, M1 = M0.

The model version is `fy-rule-prob-1.0`. If LIVE_LETF's forecast model `fy-fc-1.0` is later amended to cover a
rule's exit, its probabilities may be added in extra columns and graded too [A §10.4].

### 10.5 Grading

After a row's horizon ends, the resolver fills the graded file from the actual fund bars: adjusted closes, and the
actual opens and highs for take-profit fills (ENGINE §4.2).
- tp_hit = 1 if the 3x fund's open or high reached tp_px before the time-out; exit_reason `tp_gap` if at the open.
- brier_tp = (p_tp - tp_hit)^2; logscore_tp = tp_hit log p + (1 - tp_hit) log(1 - p), p clipped to [1e-4, 1 - 1e-4];
  e_logg_error = realized - expected.
- Scores are reported per rule and model. Calibration is shown in deciles once 50 or more rows with a take-profit
  exist.

### 10.6 Promotion to "sized"

The owner's rule [PREREG_P §10; D2 §4.8]: at least 12 episodes, t >= 2 after correction, t >= 2 without the most
influential episode. Here, on the rule's own LIVE episodes (section 7.1 definitions; record rows, `lag1`):

| From | To | Condition |
|---|---|---|
| tested | sized | stage 1 below, on the LIVE episodes from the rule's first sealed row |
| promising, promising (non-inferior) | tested-LIVE | stage 1 on the same episodes |
| tested-LIVE | sized | stage 1 again on the episodes after the change only, with its own looks |

**Stage 1.** Looks at 12, 18, 24, 36 and 48 episodes. At a look the rule moves up if the mean of its primary
statistic is > 0, t >= b(m_L), and t >= 2 without the most influential episode. b(m_L) is a constant boundary that
holds the probability that any of the m_L rules logged in the stage is promoted at any look, under i.i.d. normal null
episodes, at 0.025:

| m_L | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| b (registered) | 2.66 | 3.00 | 3.21 | 3.35 | 3.46 |
| draft A (1,000,000 replications) | 2.65 | 2.99 | 3.20 | 3.34 | 3.46 |
| this merge (400,000 replications, seed SEED + 901) | 2.66 | 3.00 | 3.21 | 3.35 | 3.46 |

The registered value is the larger of the two simulations. The literal t >= 2 at every look would promote a null
rule 8.3% of the time (draft A: 8.2%). At SR_e 0.3 a single rule is promoted by 48 episodes with probability 0.38, at
0.5 with 0.83 [A §10.6].

- **Harm stop** [LIVE §11.4]: t <= -2.5 at any look; the rule is then logged as a record only and never sized.
  After the look at 48 without promotion the clock ends.
- **Silence between looks** [LIVE §11.5]: promotion.json holds one entry per rule (spec, rule_version,
  episodes_complete, next_look, status, updated_utc). No code computes, writes or messages a mean, t or any other
  aggregate of LIVE rule results before a look; at a look it appends {look, n, mean, sd, t, t_loo, b, decision,
  row_ids} to `looks_done`.
- **Pace:** TOM1 and META about 12 windows a year; FEAR1, FEAR2, Y1 about 2.3 episodes a year (12 in about five
  years); MAP about 1.45 cycles a year (12 in about eight years).
- **On promotion to "sized"** the sizing layer of section 6.2 applies; rule_size = the registered weights x e_w per
  $10,000.

---
## 11. Sensitivities (not in K; never used to select or label)

Registered with role "sensitivity"; computed for every variant on DEV and for every finalist on HOLDOUT where they
apply. Twice the costs is not a sensitivity: it is K4 and T4.

| ID | Change | From |
|---|---|---|
| S1 | the 3:25 pm convention: exec_lag 0; META's features at s | A S1; B secondary convention |
| S2 | low costs (section 4.7) | A S2; B |
| S3 | the rate multiplier 0.75 (L - 1) [DATA R9]: financing 0.75 (L - 1) rf, with c refitted on tracking data through 2018-12-31 only (IMPL-10); A's closed form c' = c + 0.25 (L - 1) x the mean rf over 2009-01-02..2018-12-31 is reported beside the refit; results by rate band | A S3; B R9 |
| S4 | NAV-based carry: c - 0.0025 for the 2x and 3x funds [DATA §5] | A S4 |
| S5 | swap financing [DATA R15]: (L - 1)(DFF - DTB3) added to the daily financing, from FRED DFF and DTB3 through a guarded reader (IMPL-10) | B FIN (A's constant 0.36% before 2007 is superseded) |
| S6 | Newey-West 63 lags, bootstrap block 63, Newey-West(3) on episodes | A S6; B |
| S7 | TOM1 on all 395 DEV windows, and on the 1990-2005 windows alone | A S7 |
| S8 | the spray forms SPRAY-BROAD and SPRAY-SEC (section 4.4), with the V3 structural check | A S8; B S1, S2 |
| S9 | resets at the close of the last session of each month (THEORY V1's wording) | A S9 |
| S10 | FRED VIXCLS instead of `load_vix()`, rounded the same way | A S10 |
| S11 | Y1 from 1986-01-02 (75 episodes; a missing open counts as the previous close) and from 1994-07-28 (continuous opens) | A S11 |
| S12 | the cash base for FEAR1, FEAR2, TOM1, META1, META2: exposure 0 outside windows, 1 inside (the owner's literal F); not Y1, which needs a 3x leg | A S12 |
| S13 | c1 = 0.25%/yr for every index 1x leg | B (A used 0.20%) |
| S14 | C4 for MAP over every offset (step 1) | A S14 |
| S15 | the NDX vehicle form: the variant's exposure path (from S&P 500 signals) on an NDX V1 book (1x from the NDX total return with c1; 3x `load_synth("NDX", 3)`); NDX dividends are understated before 2004 [DATA R12] | B (reported form) |
| S16 | cap25: `Book(fund_cap=0.25)` on the single-index book (section 4.4) | B cap25; A S8 |
| S17 | own-fund carries: the 3x leg priced at UPRO's and at SPXL's own fitted carry (`load_synth(cost=c_own)`) instead of the pair's | B |
| S18 | `intraday_ruin=False` | B |
| S19 | Y1's take-profit at +5% and at +10%; and THEORY A.9's close-monitored form (the 3x leg sold at the first close at least 7.5% above its entry close) | B; THEORY A.9 |
| S20 | FEAR1 held 3 and 10 sessions | B |
| S21 | Y1's proceeds re-buy the 1x fund at the fill session's close instead of sitting in cash | B (its Y design) |

Also reported, not sensitivities: quarters as MAP episodes (section 7.1); META on its out-of-fold windows that open
from 2006 (clean months); FEAR1 and FEAR2 by period (1986-2005, 2006-2018, HOLDOUT); the FEAR2 - FEAR1 staging
contrast per episode.

---

## 12. What would change our mind

### 12.1 Results that drop a family before HOLDOUT (binding; DEV, after the freeze)

A family is dropped when every one of its variants is killed (section 8.3) or fails the screen (section 8.4). The
results that would do it, and what each would mean:

| Family | Drop before HOLDOUT if | What it would mean |
|---|---|---|
| MAP | the high/calm next-session volatility ratio is below 1.5 (K8) | volatility does not cluster enough at the state level for the drag to be predictable |
| MAP | the circular-shift p is above 0.5 (K7) | the state sequence carries no more information than random states of the same persistence |
| MAP | a t below -1.0 against C1 or C3, or an excess over C1 of -2%/yr or less (K3); the non-inferiority bound below -2%/yr at twice the costs (K4); a regime t of -2 or less (K6) | the premium rises with variance enough to undo the drag saving (Cederburg et al. against Moreira-Muir, THEORY §5.4): constant exposure 1 is the better policy |
| FEAR | mean y_e <= 0 (K3) | no concession beyond what a random add earns: forced selling at the close is absorbed for free, or the add's drag eats it |
| FEAR | the estimate against C3 <= 0, or the random-placement p above 0.5 (K7) | timing after drops is no better than random timing with the same time in the market |
| FEAR | the mean without the most influential episode <= 0 (K5) | one crash (for example October 1987) carries the result |
| FEAR | the VIX rank correlation significantly negative (K11) | P2 is falsified: the pay does not rise with variance, so the clearing story is wrong |
| FEAR | <= 0 at twice the costs (K4) | the effect is smaller than the repo's trading costs |
| Y | mean d_i <= 0 against C5 (K3), or against C5-U (K10) | no reversion after entry at the index level: Wald holds and the take-profit only cuts time in the market, as the 23 exit rules here [LEARNED §0] |
| Y | FEAR1 killed (K10) | no parent |
| TOM | the clean-window mean y_m <= 0 (K3) | the published effect is gone after 2005, or it does not pay the 1 -> 2 step's drag and costs |
| TOM | C3 or C4 fail (K7) | month-end timing is no better than random 4-session adds |
| META | AUC <= 0.5 or a degenerate take share (K9); value added <= 0 or not beating random adds (K3); the screen p above 0.10 | the 10 state features carry no information about which windows pay, as every ML model in the levered study [LEARNED §1.9] |

### 12.2 Results that stop the program before any DEV number

- EVAL fails its equivalence tests, or a future-perturbation check fails and cannot be fixed (K0).
- The synthetic null world (section 13, check (i)) labels any variant "tested" in more than 5% of histories: the
  inference is wrong; it is fixed and amended before any DEV number.
- A V4 re-check on DEV dates (UPRO, SPXL, SSO and SPY against the synthetic 3x, 2x and 1x funds) gives slope / L
  outside [0.9, 1.1] or R^2 below 0.95: the vehicle model is wrong; stop and amend.
- Measured costs (section 4.7) above the twice-the-costs column: an amendment raises the costs, and K4 and T4 use
  twice the new values.

### 12.3 Results that would change what we believe without dropping a family (reported)

- MAP: the realized Kelly exposure by state (does the premium per unit of variance fall in high states?); the
  quarters and the C2 comparison.
- FEAR: the depth contrast and the forced-flow correlation (P1); y_e by period (P3, decay after 2005); the staging
  contrast FEAR2 - FEAR1 (THEORY §3.7 predicts staging helps only when over-bet).
- Y: the take-profit fill rate against M0's p_tp at the same volatility (more fills than GBM predicts means
  reversion).
- TOM: the window's daily excess against other days by period, beside McConnell-Xu's published comparison.
- Every family: the spray forms (S8); a sign that holds on the single index but not on the baskets narrows what the
  result says about the owner's spray.

---

## 13. Implementation requirements and synthetic checks

For the agents who build the DEV code after the freeze. Every item needs a test in research/fy/code/tests before any
DEV number [B §15].

| # | Requirement | Test |
|---|---|---|
| IMPL-1 | A guarded loader for the 1x leg of each key (L = 1, c = c1), built from the same inputs as `load_synth` (`underlying_frame` + `synth_path`), calling `guard.check_window` on its last date; the same columns as `load_synth` | the daily 1x return equals r_u - c1 d to 1e-12 on DEV; HOLDOUT dates raise HoldoutLocked without FINALISTS.json |
| IMPL-2 | V1 books with resets on a target change and at the first session of each month when e > 1 and no overlay window is open (section 4.2). letf-engine-1.1 brings 'rebalance' sleeves to target only on schedule days, so this needs a Book option (for example `on_change=True`) or a wrapper | matches an independent vectorized implementation to 1e-10 per session on a synthetic market; a 1x + 3x mix at e = 2 reproduces THEORY's identity cost gap to 1e-6/yr on GBM |
| IMPL-3 | EVAL (section 4.11; Appendix B.1): episodic adds (FEAR1, TOM1, META), per-tranche lots (FEAR2), Y1's take-profit with its proceeds in cash to the parent's exit | equals `letf_engine.run` to 1e-10 where the engine can express the book, and an independent implementation to 1e-10 elsewhere |
| IMPL-4 | Episode statistics: d_e, D(s), mu_D, mu_C, y_e, g_i(tau), c_i, c_i^U, the C5-T value, w_m, the META v_m, the most influential drop, quarters; vectorized | equal to the EVAL books' log-growth differences to 1e-10 |
| IMPL-5 | Controls C1, C2, CTRL-LEV, C3, C4 (random placement, Appendix B.2; circular shifts, B.3), C4-META, C5, C5-U, C5-T | on GBM synthetic markets the rule-minus-control mean is 0 within 4 SE (Wald and Jensen nulls); the placement sampler is uniform over non-overlapping placements (a chi-square test on a small case) |
| IMPL-6 | Spliced HOLDOUT markets: synthetic through 2018-12-31 and actual SPY and UPRO from 2019-01-02, positions carried; per-era leverage (`letf_leverage_changes.csv`) for the spray members' actual funds; V4 | the splice preserves positions; V4 reproduces LETF_DATA's DEV tracking slopes for UPRO and SSO |
| IMPL-7 | The META pipeline: the 10 features (section 5.5), the purged walk-forward with the 21-session embargo, the META1 and META2 settings, the frozen final models and their sha256 | no training window exits within 21 sessions before a test entry; two runs give identical probabilities; the features use data through s - 1 only (perturbation test) |
| IMPL-8 | Inference: MAP's four-p statistic; Holm with non-finalists at p = 1 and per-variant alpha_k; BH; DSR and PBO on the z series; the calibrated SPA_c at B = R = 999; StepM; the consistency z; the non-inferiority z | Holm and BH against hand-computed cases; the SPA runner reproduces `spa.spa_calibrated` on a fixed seed |
| IMPL-9 | The LIVE rule writer, grader and promotion state (section 10), integrated with the LIVE runner's sealing | a sealed file is never rewritten; p_tp equals `theory_letf.fp_min_cdf` on fixed inputs to 1e-10; the silence rule holds at 11 complete episodes; the boundary simulation reproduces section 10.6 within its Monte Carlo error |
| IMPL-10 | Sensitivity series: S3 (0.75 (L - 1), c refitted on tracking through 2018-12-31), S5 (DFF - DTB3), S10 (FRED VIXCLS), through guarded readers | no session after 2018-12-31 enters the refit; the readers raise HoldoutLocked on HOLDOUT dates without FINALISTS.json |

**Synthetic checks** (window "SYNTH"; `letf_engine.synthetic_market` and `bars_from_log_close`; seeds SEED + 800 + j):
- (i) **Null world** (j = 0): GBM at constant volatility, no calendar effect, no reversion, 200 histories of DEV +
  HOLDOUT length; the whole DEV procedure, then a synthetic HOLDOUT read. Requirement: the share of histories in
  which any variant meets T1, T2, T3 and T7 is at most 0.05.
- (ii) **Regime world** (j = 1): two-state Markov volatility with a constant premium. MAP1's excess over C3 lies
  within 2 SE of the formula value (+1.27%/yr).
- (iii) **Reversion world** (j = 2): an OU reversion of the index after 2% falls. FEAR1 and Y1 detect it at about the
  formula power.
- (iv) **Turn-of-month world** (j = 3): the published drift (0.15% a day in the 4-day window). TOM1's t is about 3 on
  155 windows.

---

## 14. Registry, freeze and amendments

- **Before the freeze.** This merged draft is reviewed by the skeptic panel and frozen by recording its sha256
  [task #133]. The open questions of section 18 are answered by editing this file before that.
- **After the freeze, before any DEV number:** section 8.1.
- **Trial registry.** Every computed variant and sensitivity is appended to research/fy/results/trials.jsonl with
  `register_trial` [ENGINE §9], role "registered" (exactly the 8 specs of Appendix A) or "sensitivity". K counts the
  registered variants only.
- **Amendments** are dated, appended to this file, and state whether any real-data result had been seen.
  - Before the HOLDOUT read only bug fixes and the replacement of assumed costs by larger measured ones are allowed.
  - A new variant raises K and the Holm m of the HOLDOUT read (F-REB would make K = 9).
  - After the read nothing in the finalists' definitions changes. A new idea is a new pre-registration, tested
    forward in LIVE.

---
## 15. Feasibility check against THEORY_LETF and LETF_DATA

Re-read for this merge on 2026-12-18: THEORY_LETF "Implications for the pre-registration" (lists A, B and C) and
LETF_DATA sections 1-15. Every input below was checked on DEV dates through the guarded loaders (Appendix C); no
HOLDOUT or LIVE row was read.

### 15.1 Each family against THEORY

| Family | THEORY item | Agreement | Difference, and why |
|---|---|---|---|
| Structural V1-V4 | A.1-A.3; V1 tracking check | V1 weights, V2 ceiling at 2 x Kelly, V3 basket rules, V4 slope / L in [0.9, 1.1] and R^2 >= 0.95 | the monthly reset is at the first session (engine-expressible), the last session is S9; carries are the data set's fitted values (1.796%/yr for the SPX 3x), not THEORY's model value 1.90% |
| MAP | A.4 F-VOL | MAP1 is F-VOL's map, cut points, one-session delay (vi), non-inferiority (i), consistency (ii), mechanism (iii), reports (iv), 2022-26 (v) | adds superiority in the Holm family (expected to fail) and MAP2, a second measurement that covers 1986-89; THEORY's tercile maps and the trend map (A.6) are not registered (section 5.7) |
| FEAR | A.8 F-FEAR | mechanism, 5-session time exit, no target or stop, episodes 20+ sessions apart, the most-influential drop, the sign by trend state | the trigger is -2%, not -3% or VIX > 30: only -2% expects 12 HOLDOUT episodes (section 5.2). THEORY registers a DEV test and a HOLDOUT sign check; here the label needs HOLDOUT superiority, and THEORY's version is reported (section 9.7) |
| FEAR2 | §3.7 (staging) | staging helps only when the full position is over-bet, e > 1.5 p / sigma^2, which holds after 2% falls at the prior | THEORY lists staging as part of no structural rule; it enters as the owner's "spray over time" with its own test |
| Y | A.9 y | only inside the fear family; time-matched control by permuting realized holding times; no stop | a resting limit on the 3x leg at +7.5% (the owner's resting sell order) instead of THEORY's close-monitored +2.5% on the index; THEORY's form is S19 |
| TOM | A.5 F-TOM | the window, 1 -> 2, clean months after 2005 for the test, earlier months reported, 42% expected after publication | the statistic is the add against C1 and random adds (y_m); THEORY's comparison of window days with other days at the same exposure is reported. THEORY's joint estimate with F-REB is impossible while F-REB is unregistered |
| META | none | | THEORY ranks no ML filter. Both drafts registered one; it stays small (2 variants) and counts in K |

### 15.2 Each input against LETF_DATA

| Input | Loader or file | First date on disk | DEV check (this merge) | HOLDOUT source | Status |
|---|---|---|---|---|---|
| SPX 3x synthetic: open, high, low, close, ret, r_u, rf, d | `load_synth("SPX", 3.0)` | 1954-01-04 | 8,318 DEV sessions on its calendar; carry 0.017963 | actual UPRO (primary), synthetic (secondary) | feasible |
| SPX 1x leg | IMPL-1, from the same file's r_u and d | 1954-01-04 | the identity r1 = r_u - c1 d | actual SPY | needs IMPL-1 |
| SPX 2x synthetic (C2) | `load_synth("SPX", 2.0)` | 1954-01-04 | carry 0.015395 | SSO (tracking only) | feasible |
| VIX (MAP1, regimes, META, FEAR mechanism) | `load_vix()` | 1990-01-02 | 0 missing DEV sessions after the 10-day as-of join; FRED VIXCLS fills 32 Yahoo gaps [DATA §8] | the same guarded file | feasible |
| ^GSPC close (MAP2, FEAR trigger, trend, pre-1990 regimes, META) | `load_bars("^GSPC")` | 1928-01-12 | 0 missing DEV closes; 8,235 of 8,570 closes from 1985 off the cent grid (hence the rounding rule) | the same | feasible |
| 3x open and high (Y1 fills) | `load_synth("SPX", 3.0)` | open excursion on 36.2% of sessions before 1993-01-28, 99.1% or more after [B §6.4] | Y1 starts 1993-02-01 | UPRO actual opens and highs | feasible from 1993 |
| T-bill rate | `load_rates()` | 1954-01-04 | DEV entirely FRED DTB3 | FRED DTB3 to 2026-12-14, then ^IRX [DATA §8] | feasible |
| ^TNX close (META feature 9) | `load_bars("^TNX")` | 1962-01-02 | 31 raw DEV gaps from 1990, none after the 10-day as-of join | the same | feasible |
| Calendar (TOM1, META, LIVE) | the SPX synthetic file's dates; `projected_sessions` for LIVE | | 395 DEV windows, 155 clean, 227 out-of-fold from 2000 | the same | feasible |
| ProShares fund assets (FEAR's reported forced-flow check) | data/raw/letf/aum, 24 funds | 2006-06-19 (first) | DEV episodes from 2006 only | the same | feasible as a report; the Direxion funds (SPXL, TECL, SOXL) are not covered [DATA §9] |
| DJI, RUT, MID 3x synthetic; 1x legs (SPRAY-BROAD) | `load_synth(U, 3.0)`, IMPL-1 | DJI 1992-01-02, RUT 1987-09-10, MID 1981-01-02 | the form starts 1992-01-03; ^MID's flat bars end in 1990 [DATA R12] | synthetic primary; DIA/UDOW, IWM/URTY, MDY/UMDD actual secondary (bars from 1998-01-20, 2000-05-26, 1995-05-04 and 2010-02-11) | feasible |
| Nine sector series (SPRAY-SEC) | `load_synth(U, 3.0 or 2.0)` | 1998-12-22 | the form starts 1998-12-23 | synthetic primary | feasible |
| NDX 3x synthetic (S15) | `load_synth("NDX", 3.0)` | 1985-10-01 | dividends understated before 2004 [DATA R12] | QQQ/TQQQ | feasible as a sensitivity |
| FRED DFF, DTB3, VIXCLS (S5, S10) | data/raw/edge/fred | on disk | | | needs IMPL-10's guarded reader |
| Tracking inputs for the S3 refit | UPRO, SPXL, SSO bars | 2009-06-25, 2008-11-05, 2006-06-21 | refit on rows through 2018-12-31 only | | needs IMPL-10 |
| A second S&P 500 1x issuer (LIVE issuer split) | IVV or VOO bars | not on disk | | | must be fetched and pass V4 before LIVE use |
| Torch runtime (META2) | /home/user/.venv-torch | | torch 2.15.0+cpu, pandas, pyarrow; no yfinance | | reads only files written by the guarded loaders |
| Engine (EVAL equivalence) | letf-engine-1.1: `Book(exec_lag, fund_cap, schedule)`, `schedule_mask`, `hysteresis`, `ewma_var`, `synthetic_market`, `bars_from_log_close` | | all present | | on-change plus monthly resets need IMPL-2 |

**Conclusion.** Every registered variant can be computed from data on disk. Three pieces of code must be built
first (IMPL-1, IMPL-2, IMPL-10), and one LIVE input must be fetched before the issuer split is used. No family
depends on options, option data or the single-stock funds.

---

## 16. Changes from the drafts

### 16.1 What each variant came from

| Here | Draft A | Draft B | Kept from A | Kept from B |
|---|---|---|---|---|
| MAP1 | A1 | D1 | rounded-VIX tie rule; cycles as episodes; non-inferiority adoption route and its probabilities | C3 (Jensen) in the primary; the NW leg of the statistic; quarters reported |
| MAP2 | A2 | D5 (merged) | the RV21 state on the price index from 1928; 1986 start | the second state measurement as a family member |
| FEAR1 | B1 | F3 (after B's redefinition) | the -2% trigger chosen for HOLDOUT count | the IUT with random adds (mu_D); the VIX mechanism kill (P2); trend-cell checks |
| FEAR2 | none | F4, moved to F3's trigger | | the owner's staging, the only case THEORY says can help |
| Y1 | C1y | Y1 | proceeds in cash to the parent's exit; the exact leg-level control C5 and its synthetic size check | the 1993-02-01 window; the fill-rate check against M0; S19-S21 |
| TOM1 | D1 | C1 | clean months 2006-2018 for kills and Holm; S7 | the IUT with mu_C |
| META1, META2 | E1, E2 | M1, M2 | the value-added statistic and its permutation; the 21-session embargo; the 2000-2018 out-of-fold set; the learner settings | features 3, 7, 9, 10; the "beats random adds" and AUC kills; the take-share band |

K = 8: draft A's 7 variants plus FEAR2.

### 16.2 Taken from draft A (beyond the variants)

- The K discipline (one variant per mechanism, criteria (a)-(e) of section 5.0) and the tie rule for every
  threshold (section 5.0).
- Holm at alpha_k = P(T_{n-1} >= 2), the repo's convention [LEVERED §12]; the edge rule for episodes at window
  boundaries; the trading costs of the broad funds (G1, G2); seeds; the EVAL equivalence requirement and its
  pseudo-code; the random-placement sampler and the circular shifts.
- The sizing layer capped at the tested exposure; the LIVE combination rule; the look boundaries of LIVE promotion
  (re-checked, section 10.6); the closed-form probability model M0 and its integration rule.
- Sensitivities S1-S4, S6, S7, S9-S12, S14.

### 16.3 Taken from draft B (beyond the variants)

- The mechanism map and the predictions P1-P4; the structural layer V1-V4 written as rules; the spray forms and the
  sector costs (G3, G4); the cap25 report.
- Actual funds as the primary HOLDOUT source for single-index finalists, with a sign check against the synthetic
  run (DATA R13: the synthetic carries were fitted on data through 2026).
- Labels T1-T11, a superset of draft A's (a)-(f); the proof that Holm with non-finalists at p = 1 is conservative;
  the reserved slot for the MAP variant; the HOLDOUT order (V4 first); the consistency z; SPA_c against CTRL-LEV.
- The LIVE log's two models (M0, M1), its am/pm conventions and grading, and the two-stage promotion path for rules
  that are not HOLDOUT-tested.
- IMPL-1..IMPL-10 and the synthetic checks (i)-(iv); sensitivities S5, S13, S15-S21.

### 16.4 Cut, and why

| Cut | From | Why |
|---|---|---|
| D2, D3 (VIX tercile maps), D4 (trend map), D6 (half-Kelly tercile map), D7 (3/1 hysteresis map) | B | the same drag mechanism as MAP1 with less power after costs, or size variants that leverage cannot make more significant (section 5.7) |
| S1, S2, S3 as tested variants (sector and broad baskets) | B | the same mechanism on another vehicle with HOLDOUT power below 0.01; their gain is arithmetic (V3). Kept as the reported forms of S8 |
| F1 (-3%), F2 (VIX > 30), F5 (NDX -4.5%) | B | 8.9, 6.5 and under 12 expected HOLDOUT episodes: they cannot reach "tested"; their depth and VIX questions are asked inside FEAR1 |
| Y2, Y3 | B | parents cut; the bracket's close stop gaps and loses under reversion |
| C2 (turn of the month at 1 -> 3) | B | the same t as 1 -> 2 with more drag |
| B's December flag; A's 21-session and 1-session returns (features) | B; A | redundant with kept features (section 5.5) |
| The 2000-2005 windows as clean TOM evidence; B's 5-session embargo | B | inside the published sample; a 21-session embargo is the safer of the two |

### 16.5 Conflicts and how they were resolved

| Question | Draft A | Draft B | Here |
|---|---|---|---|
| Holm level | P(T_{n-1} >= 2) per variant | fixed 1 - Phi(2) = 0.02275 | A's (the repo's convention; the owner's t >= 2 at the variant's df). B's is stricter at small n; section 18 |
| Holm m | 7 | 22 | 8 |
| Episode unit of always-on maps | state cycles | calendar quarters | cycles (quarters inside one state spell are not independent); quarters reported |
| MAP's primary | per-cycle t against C1 | max(p_NW, p_Q) against the constant mix | the largest of four p (C1 and C3, cycles and NW(21)) |
| Overlay primary | d_e against C1 | y_e against random adds | y_e = d_e - max(0, mu): both |
| DEV regime rule | kill at t <= -2 in cells with >= 6 episodes | sign positive in both cells (cells < 5 exempt) | A's at DEV (K6); B's sign rule at HOLDOUT (T5, cells >= 5) |
| Y1's proceeds | cash to the parent's exit | re-buy 1x at the fill close | A's (the exact control; the owner's "profit decided from the principal"); B's is S21 |
| Y1's window | 1986 (S11 from 1994-07-28) | 1993-02-01 | B's (fills need real opens and highs); A's are S11 |
| Monthly reset | first session (engine) | the month's last session (THEORY) | first session; last session is S9 |
| HOLDOUT data source | synthetic, with a tracking check | actual funds primary | B's |
| META embargo and set | 21 sessions; out-of-fold 2000-2018 | 5 sessions; clean windows | A's; B's clean subset reported |
| Finalists | fixed order; MAP fills the remaining slots | MAP reserved; ranked by DEV p | fixed order with B's reserved MAP slot |
| LIVE promotion | constant look boundaries | Holm-adjusted t >= 2; two stages for non-tested rules | A's boundaries with B's two stages |
| 1x expense of the spray's DJI, RUT and MID sleeves | 0.20%/yr assumed | 0.09%/yr (THEORY's model value) | 0.09%/yr; S13's 0.25%/yr covers A's assumption |
| Sensitivity c1 | 0.20%/yr | 0.25%/yr | 0.25%/yr (S13) |
| Swap financing | (L - 1) x 0.0036 before 2007 | (L - 1)(DFF - DTB3) daily | B's (S5) |
| M0's integration | Simpson, 201 points | trapezoid, 1,000 steps | Simpson, 201 points |
| SPA benchmarks | C1 and C2 | CTRL-1X and CTRL-LEV | C1 and CTRL-LEV |

### 16.6 Numbers superseded

- Draft B's MAP1 descriptive counts (87 state changes, 3.0 a year, 44 high spells) used the unrounded VIX
  comparison; with the tie rule the counts are 83, 2.86 a year and 42 entries (section 5.0).
- Draft A's Holm thresholds and E[max z] at K = 7 and draft B's at K = 22 are replaced by the K = 8 values of section
  7.4.
- Draft B's FEAR and TOM power at Holm over K = 22 is replaced by section 7.6.

---

## 17. Threats to validity and disclosures

- **Semi-clean HOLDOUT.** Earlier repo studies looked at 2022-26, for single-stock funds, options and model 1, not
  for S&P 500 timing [LEARNED §1.9]. The part is reported separately and flagged when its sign differs.
- **Published effects.** TOM's DEV months before 2006 lie inside the published sample, so its kills and Holm entry
  use clean months; 42% of the published size is expected [THEORY A.5]. The Moreira-Muir sample overlaps MAP's DEV
  window, so MAP's DEV result is not independent of the paper that suggested it.
- **Repo priors.** No entry signal has survived a locked read here, exits alone added no edge, and every ML model of
  the levered study failed [LEARNED §0, §1.9, §4 lessons 1, 2, 5]. The low power of section 7.6 is the honest
  consequence.
- **Assumptions:** the 5% premium (formulas, V2, the LIVE models only); the primary costs until measured; c1 =
  0.09%/yr for every index 1x leg (unsourced for the DJI, RUT and MID sleeves; S13 at 0.25%); the sector funds'
  20 bp cost.
- **Synthetic vehicle.** Carries were fitted on tracking through 2026 [DATA R13] (hence actual funds as the primary
  HOLDOUT source); the rate multiplier and the swap spread are not in the primary series (S3, S5); close-based carry
  runs above NAV-based carry (S4); the dividend fill before 1988 is a constant [DATA R13].
- **Early opens.** Opens are missing before 1993 (section 3.4); Y1 starts in 1993 and S11 shows the alternatives.
- **The VIX settles at 4:15 pm,** after the equity close [THEORY A.4 (vi)]; only lag 1 is tradeable on it, and the
  same-close version is S1 with its look-ahead disclosed.
- **Hygiene slips of the data build,** console only, neither saved nor used [DATA §14]: LIVE-window ProShares NAVs
  printed by a probe; SMH, SOXX, ^SOX, SOXL and NVDA closes for 2026-11-16..27 printed during a QA check. None is an
  input of the 8 variants.
- **This merge's real-data work** was limited to the DEV-date checks of section 1 and Appendix C. The regime counts of
  FEAR episodes are counts of trigger days by state, not performance.
- **Selection of the 8 from the drafts' 29 ideas** was made on mechanisms, formula power and expected HOLDOUT
  counts, without any DEV performance number. The cut ideas would need amendments that raise K.
- **The owner's vehicles left out of K:** sector and single-stock leveraged funds. Spray enters as reported forms and
  as the LIVE issuer split, which narrows what the program can conclude about spraying.
- **Not modelled:** whole-share rounding at $10,000; intraday liquidity of the sector funds.

---

## 18. Open questions for the orchestrator (answer before the freeze)

1. **Costs.** Measure the quoted half-spreads of SPY, UPRO, SPXL and SSO (and the spray funds) before the freeze and
   raise G1-G4 where larger (section 4.7). G3 and G4 are unmeasured assumptions.
2. **Holm level.** P(T_{n-1} >= 2) per variant (registered, the repo's convention) or B's fixed 1 - Phi(2) = 0.02275
   (stricter at 12-18 episodes). Choose one; never both.
3. **FEAR2.** Is the owner's staging worth one of K = 8? It shares FEAR1's episodes and needs the same HOLDOUT t.
4. **META.** The merged 10 features, the 0.5 threshold, no class weights, the 21-session embargo and the 2000-2018
   out-of-fold set (B judged on clean windows only).
5. **MAP.** The four-p superiority statistic (C1 and C3; cycles and NW), cycles as the episode unit, and the reserved
   finalist slot.
6. **Y1.** The 1993 window and the cash rule after a fill (B's re-buy is S21).
7. **HOLDOUT source.** Actual SPY and UPRO primary with the synthetic run secondary (a sign mismatch caps the label),
   or synthetic primary everywhere.
8. **Resets** at the first session of the month (engine-expressible) rather than THEORY's last session (S9).
9. **The per-fund cap.** If a 25% cap binds, the issuer split (two 3x and two 1x S&P 500 funds) is the registered
   implementation; it needs IVV or VOO bars, V4, and the owner's confirmation that the cap is per fund rather than
   per index. Should a spray form's HOLDOUT sign be a condition rather than a report?
10. **LIVE promotion.** The look boundaries (2.66-3.46) are stricter than the owner's literal t >= 2 at every look
    (8.3% false positives). Confirm with the owner. Should rules that are not HOLDOUT-tested appear in the D2 hook
    (needs an amendment of D2 §4.8 and LIVE §16)?
11. **c1 = 0.09%/yr** for every index 1x leg (THEORY's model value), or per-ETF expense ratios (not fetched)?
12. **S3's refit.** Refit c on DEV-only tracking with the 0.75 (L - 1) multiplier (registered), with A's closed form
    reported beside it. Is that the refit DATA R9 intended?
13. **Base exposure 1** (shrunk Kelly 0.99) against the owner's literal cash base (S12).
14. **Cut ideas.** THEORY's -3% and VIX > 30 triggers, the tercile and trend maps, and F-REB (pending the full
    Harvey-Mazzoleni-Melone paper). Restoring any raises K; the triggers cannot reach "tested".
15. **Combination in LIVE:** e = min(3, max(e_base, the overlays' e_w)), untested as a combination (section 6.4).

---
## Appendix A. The registry (machine-readable; exactly these 8 specs are registered)

```yaml
prereg: PREREG_LETF (merged from drafts A and B); DRAFT - not frozen
seed: 20261218
K: 8
families: {MAP: 2, FEAR: 2, Y: 1, TOM: 1, META: 2}
common:
  book: SPX
  vehicle: {legs: {U1: {L: 1, c: 0.0009, source: "IMPL-1 from load_synth('SPX', 3.0).r_u"},
                   UL: {L: 3, c: 0.017963, source: "load_synth('SPX', 3.0)"}},
            weights: "e <= 1: U1 = e, cash = 1 - e; 1 < e <= 3: UL = (e - 1)/2, U1 = 1 - UL"}
  base_exposure: 1
  convention: {primary: "decide at close t, trade at close t+1 (exec_lag 1)", sensitivity_S1: "exec_lag 0"}
  calendar_rules_lag: 0            # TOM1, META: windows fixed in advance from the NYSE calendar
  costs_per_side: {G1_broad_1x: 0.0002, G2_broad_lev: 0.0005, G3_sector_1x: 0.0005, G4_sector_lev: 0.0020}
  twice_costs: {G1: 0.0004, G2: 0.0010, G3: 0.0010, G4: 0.0040}
  resets: {on_target_change: true, monthly: first_session_when_e_gt_1_and_no_window_open, inside_overlay_windows: false}
  tie_rule: {round_signal_inputs_decimals: 2, hysteresis_tie: unchanged, le_trigger_includes_equality: true}
  accrual: fwd_act360
  engine: {version: letf-engine-1.1, intraday_carry: true, intraday_ruin: true}
  holdout_source: {primary: "actual SPY + UPRO from 2019-01-02 (spliced, positions carried)", secondary: synthetic}
variants:
  - id: MAP1
    family: MAP
    drafts: {A: A1, B: D1}
    state: {input: "round(load_vix().vix, 2), as-of joined, <= 10 days stale",
            high_if: "v > 20.74", calm_if: "v < 17.40", else: unchanged, start: 1990-01-02, init: calm}
    exposure: {calm: 2, high: 1}
    window: [1990-01-02, 2018-12-31]
    episode: cycle
    primary: {stat: "max of 4 one-sided p: cycle t vs C1, cycle t vs C3, NW21 t vs C1, NW21 t vs C3", alpha_df: "cycles - 1"}
    route: [adoption_noninferiority_pooled_margin_0.02, superiority]
    kills: [K0, K1, K2, K3, K4, K5, K6, K7_circular_shift, K8_vol_ratio_1.5]
  - id: MAP2
    family: MAP
    drafts: {A: A2, B: D5}
    state: {input: "RV21 = sqrt(252) * std(ddof=1) of 21 log returns of round(^GSPC close, 2)",
            high_if: "RV21 > 0.1595", calm_if: "RV21 < 0.1310", else: unchanged,
            start: "first RV21 on load_bars('^GSPC') (1928)", init: "calm unless > 0.1595"}
    exposure: {calm: 2, high: 1}
    window: [1986-01-02, 2018-12-31]
    episode: cycle
    primary: as MAP1
    route: [adoption_noninferiority_pooled_margin_0.02, superiority]
    kills: [K0, K1, K2, K3, K4, K5, K6, K7_circular_shift, K8_vol_ratio_1.5]
  - id: FEAR1
    family: FEAR
    drafts: {A: B1, B: F3}
    trigger: "round(C_t, 2) / round(C_{t-1}, 2) - 1 <= -0.02 (^GSPC)"
    episode_start: "trigger day with no trigger day in t-20..t-1"
    add: {from_e: 1, to_e: 2, entry: "close t+1", exit: "close t+6", exit_rule: time_only}
    window: [1986-01-02, 2018-12-31]
    statistic: {y_e: "d_e - max(0, mu_D)", sessions_summed: 6}
    kills: [K0, K1, K2, K3, K4, K5, K6_with_trend_cells, K7_C3_and_random_placement, K11_vix_rank]
  - id: FEAR2
    family: FEAR
    drafts: {A: null, B: "F4 on F3's trigger"}
    trigger: as FEAR1
    episode_start: as FEAR1
    add: {tranches: 3, tranche: "sell 1x worth 1/6 of the pre-trade book, buy 3x", entries: ["close t+1", "close t+2", "close t+3"],
          hold_each: 5, exits: ["close t+6", "close t+7", "close t+8"], exit_rule: time_only}
    window: [1986-01-02, 2018-12-31]
    statistic: {y_e: "d_e - max(0, mu_D)", sessions_summed: 8}
    kills: [K0, K1, K2, K3, K4, K5, K6_with_trend_cells, K7_C3_and_random_placement, K11_vix_rank]
  - id: Y1
    family: Y
    drafts: {A: C1y, B: Y1}
    parent: FEAR1
    take_profit: {leg: 3x, limit: "3x entry close * 1.075", active_from: "open of the session after entry",
                  fill: "open if open >= limit, else limit if high >= limit", cancel: "FEAR1 exit close",
                  proceeds: "cash (no interest to the fill session's close) until FEAR1's exit close"}
    stop: none
    window: [1993-02-01, 2018-12-31]
    statistic: {d_i: "g_i_TP - (1/n) sum_j g_i(tau_j)", control: C5}
    kills: [K0, K1, K2, K3, K4, K5, K6_with_trend_cells, K10_C5U_and_parent]
  - id: TOM1
    family: TOM
    drafts: {A: D1, B: C1}
    window_rule: {entry: "close of month m's second-to-last session", exit: "close of month m+1's third session", e: 2}
    windows_for_kills_and_holm: "open and close inside 2006-01-03..2018-12-31 (155)"
    statistic: {y_m: "d_m - max(0, mu_C)", sessions_summed: 5}
    kills: [K0, K1, K2, K3, K4, K5, K6, K7_C3_and_random_placement]
  - id: META1
    family: META
    drafts: {A: E1, B: M1}
    base: TOM1
    features: [vix, vix_log_5, vix_log_mtd, rv21, sma200_gap, spx_log_mtd, spx_log_5, rf, tnx_change_mtd, quarter_end]
    features_at: "close of s-1 (S1: s)"
    standardize: "train mean and sd (ddof 0) per refit"
    label: "w_m > 0"
    walk_forward: {test_years: [2000, 2018], train_from: 1990-01, purge_embargo_sessions: 21, oof_windows: 227}
    model: "HistGradientBoostingClassifier(loss='log_loss', learning_rate=0.05, max_iter=200, max_depth=3,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=SEED+600)"
    decision: "take if p >= 0.5"
    final_model: "trained on windows from 1990-01 with exit <= 2018-12-31; frozen; sha256 in FINALISTS.json"
    statistic: {v_m: "(1{take} - q) w_m", p: "permutation, 9,999 same-size subsets"}
    kills: [K0, K2_12_skipped_and_taken, K3_value_added_and_vs_C1_and_vs_muC, K5, K6, K9_auc_and_take_share]
  - id: META2
    family: META
    drafts: {A: E2, B: M2}
    as: META1
    model: "Linear(10,16)-ReLU-Dropout(0.2)-Linear(16,16)-ReLU-Dropout(0.2)-Linear(16,1); BCEWithLogitsLoss;
            Adam(lr=1e-3, weight_decay=1e-3); 300 full-batch epochs; float32 CPU; 1 thread; deterministic;
            seeds SEED+500..SEED+504; p = mean of 5 sigmoids (eval mode)"
sensitivities: [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21]
reported_forms: [SPRAY-BROAD, SPRAY-SEC, cap25, quarters_MAP, META_clean_windows]
```

## Appendix B. Algorithms

### B.1 EVAL (one session)

```
inputs per session t: F1[t] (1x close); O3[t], H3[t], F3[t] (3x open, high, close); G[t] (cash index);
  orders[t]: the rule's scheduled actions for this close, already lagged by the convention:
             lot entries (lot_id, weight w of the pre-trade book moved from 1x to 3x),
             lot exits (lot_id), MAP target changes, monthly reset flag (first session of the month)
state: per lot u3[lot]; base 1x units u1; cash C; resting limits P[lot] (Y1 only); pending = 0

# 1. intraday take-profit (Y1)
for each lot with a resting limit P and u3[lot] > 0:
    o = O3[t] if O3[t] is present else F3[t-1]
    h = H3[t] if present else max(o, F3[t])
    px = o if o >= P else (P if h >= P else None)
    if px: pending += u3[lot] * px * (1 - k3); u3[lot] = 0; delete P[lot]; record tau = sessions since entry
# 2. cash interest, then pending proceeds (no interest on session t)
C = C * G[t] / G[t-1] + pending; pending = 0
# 3. pre-trade book (dead funds at 0)
V = u1 * F1[t] + sum(u3) * F3[t] + C
# 4. close trades, sales first at (1 - k_f), then purchases at (1 + k_f) scaled by one common factor so that C >= 0;
#    differences below 1e-12 V are not traded
lot exits due at t: sell the lot's 3x units; delete its limit; at the parent's final exit, buy 1x with all cash
lot entries due at t: sell 1x worth w * V; buy 3x with the proceeds; Y1: P[lot] = F3[t] * 1.075
MAP: if the target changed, or (reset day and e > 1 and no overlay window open): trade to the V1 weights of the target
# 5. post-trade book and log return
B[t] = u1 * F1[t] + sum(u3) * F3[t] + C;  lr[t] = log(B[t] / B[t-1])
```

FEAR1 and TOM1 have one lot (w = 0.5); FEAR2 has three (w = 1/6 each); after a Y1 fill no trade happens until
FEAR1's exit close, where the cash buys the 1x fund.

### B.2 Random non-overlapping placement (C4 for FEAR1, FEAR2, TOM1) [A C.2]

- Inputs: n episodes, each occupying l consecutive sessions (FEAR1 6, FEAR2 8, TOM1 5), and N valid start sessions in
  the window.
- Draw y = sort(rng.choice(N - n l + n, size=n, replace=False)) with rng = default_rng(SEED + 100 + i); start_j =
  y_j + (j - 1)(l - 1) for j = 1..n. This is uniform over all non-overlapping placements.
- D(s) is precomputed for every start s (B.4); a draw's statistic is the mean of D(start_j).
- p = (1 + #{draws >= the rule's mean d_e}) / (1 + 9,999).

### B.3 Circular shifts (C4 for MAP) [A C.3]

- For k in {252, 262, 272, ..., <= n - 252}: state'_t = state_{(t + k) mod n} on the window's sessions.
- EVAL the shifted target with resets on the calendar's own first sessions; p = (1 + #{G(k) >= G_rule}) / (1 + the
  number of shifts). Deterministic, no seed. S14 uses every k from 252 to n - 252.

### B.4 Random-add expectations and the take-profit control

```
for every session s of the statistic's window with s + l - 1 inside it:
    D[s] = sum over the add's l sessions of (lr of the book with the add entered at close s, base 1) - lr_C1
mu = mean(D)                          # mu_D (FEAR1 l = 6, FEAR2 l = 8) or mu_C (TOM1 l = 5)
y_e = d_e - max(0, mu)
for each Y1 episode i and tau in 1..5:
    g[i, tau] = log((value at t+6 of the 3x leg sold at the close of session tau, cash to t+6) / X_i)
c_i = mean over j of g[i, tau_j];  d_i = gTP_i - c_i;  cU_i = mean over tau of g[i, tau];  dU_i = gTP_i - cU_i
```

### B.5 META walk-forward [A C.4]

```
for Y in 2000..2018:
    test  = TOM1 windows with entry in year Y (December 2018 excluded: its exit is in HOLDOUT)
    first = index of the first entry session of year Y
    train = windows with entry >= January 1990 and exit_index <= first - 21
    standardize the features on train (mean, sd with ddof 0); fit META1 and META2; p on test; take = p >= 0.5
final model (HOLDOUT, LIVE): train = windows from January 1990 with exit on or before 2018-12-31; frozen
```

## Appendix C. Numbers computed for this merge (no performance of any rule, fund or index)

Scratch scripts in the session's scratchpad (not committed), run with /home/user/.venv-edge/bin/python -I through
the guarded loaders on DEV dates, or on formulas and synthetic data only:

| Script | What it computed | Result |
|---|---|---|
| feas.py | coverage of every input (section 15.2); state changes, entries and cycles of MAP1 and MAP2; FEAR trigger days and episodes with their regime and trend cells; TOM windows; META folds | as quoted in sections 3, 5 and 15: 8,318 DEV sessions; MAP1 83 changes (87 unrounded), 42 entries, 43 cycles; MAP2 109, 55, 56; FEAR 287 trigger days, 75 / 64 / 59 episodes (1986 / 1990 / 1993-02-01), calm 28 and volatile 47, above trend 54 and below 21 (Y1 window: 21 / 38, 42 / 17); rate 2.272 a year, 18.0 expected HOLDOUT episodes, P(N >= 12) 0.944; TOM 395 DEV windows, 155 clean, 227 entering 2000-2018, 119 in 1990-1999; META folds from (2000, 119 train, 12 test) to (2018, 335, 11), 227 out-of-fold; a 5-session embargo would give 120 training rows in the first fold |
| ties.py, rv_round.py | the tie checks of section 5.0 | 8 VIX closes at 17.40, 10 at 20.74; 8,235 of 8,570 ^GSPC closes off the cent grid; 287 trigger days rounded or not; one return within 1e-6 of -0.02; no RV21 within 1e-6 of its cuts; MAP2 states identical on DEV |
| tnx.py, tnx2.py | ^TNX staleness on the DEV calendar | 31 raw gaps from 1990; none after the 10-day as-of join; percent scale with no breaks |
| formula.py | alpha(df), Holm thresholds at K = 8, power at the first Holm step, E[max z] at K = 8, DEV detectable SR, the MAP non-inferiority rows at 5 bp / 10 bp, P(Poisson >= 12) | sections 5.1, 7.4 and 7.6; E[max z] 1.459 (K = 7: 1.387; K = 22: 1.942); P(N >= 12) 0.58 at 12.4, 0.76 at 14.2 |
| looks.py | the LIVE look boundaries, i.i.d. normal null episodes, 400,000 replications, seed SEED + 901 | 2.66, 3.00, 3.21, 3.35, 3.46 for m_L = 1..5; the literal t >= 2 at every look: 8.3% |
| spa_time.py | the run time of `spa.spa` and `spa.spa_calibrated` on synthetic t5 matrices (seed SEED + 902) | one `spa` call at B = 999: 0.268 s on 4,779 x 8, 0.141 s on 1,990 x 5; so SPA_c at B = R = 999 takes about 9 and 5 minutes per benchmark |

---

*End of the merged draft. DRAFT - not frozen.*
