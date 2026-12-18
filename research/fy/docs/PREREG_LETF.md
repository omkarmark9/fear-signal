# FROZEN 2026-12-18 (sha256 in research/fy/results/PREREG_LETF.sha256)

# PREREG_LETF: leveraged index funds, F + y (merged pre-registration)

- **Status.** FROZEN on 2026-12-18 by the orchestrator, after verification round 2 passed and its five minor and six
  nit wording fixes were applied (section 16.9); the sha256 of these bytes is in
  research/fy/results/PREREG_LETF.sha256 (section 14). Merged on 2026-12-18 from the two independent drafts
  `research/fy/docs/prereg_drafts/PREREG_LETF_A.md` (statistics-first, K = 7) and `PREREG_LETF_B.md`
  (mechanism-first, K = 22). It was reviewed by the skeptic panel and checked in two verification rounds before the
  freeze (sections 16.7-16.9, 17); after the freeze, section 8.1 says what must precede any DEV number.
- **Revision, round 1 (2026-12-18).** Revised after the four skeptic reports (statistics ST-1..ST-17; look-ahead,
  hygiene and data HY-1..HY-14; economics and costs EC-1..EC-13; implementability IM-1..IM-28) and the
  orchestrator's decisions D1-D16. K stays 8. Every disposition is in section 17; the owner's questions are in
  section 18.
- **Revision, round 2 (2026-12-18).** Revised after the independent verifier's 19 findings on round 1 (one major,
  four moderate, six minor, eight nits; rows V1-1..V1-19 of section 17.3). K stays 8, no variant changed, and every
  number changed here was recomputed by code on formulas or synthetic data only (seeds SEED + 9601..9608, Appendix C).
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
| [THESIS §x] | research/fy/docs/THESIS.md (the AI thesis) |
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

**For the owner: what F means here.** F is "add one leverage step or not" on top of a book that always holds the
S&P 500 1x fund; it is not "buy or hold cash". The base is the 1x fund because the S&P 500's shrunk Kelly exposure at
the 5% prior is about 0.99 [THEORY A.2], and THESIS §6 finds that no asset justifies leverage from a thesis alone, so
any exposure above 1 must be earned by a tested rule (the literal cash base is sensitivity S12). The S&P 500 is the
vehicle because of that Kelly value and because it is the only index on which the 1x + 3x mix up to exposure 2 fits a
25% per-ticker cap (two 3x issuers, four or more 1x issuers; section 4.4).

| ID | Family | Rule (one line) | DEV window for the statistic | DEV episodes | Expected HOLDOUT episodes | Primary statistic | Route |
|---|---|---|---|---|---|---|---|
| MAP1 | MAP | exposure 2 while the VIX state is calm, 1 while it is high; high starts at a rounded VIX close above 20.74, ends below 17.40 | 1990-01-02..2018-12-31 | 43 cycles | 12.4 | per-cycle and NW(21) excess over C1 and over C3 (largest p) | adoption (non-inferiority) + superiority |
| MAP2 | MAP | the same with the S&P 500's 21-session realized volatility: high above 0.1595, calm below 0.1310 | 1986-01-02..2018-12-31 | 56 cycles | 14.2 | as MAP1 | adoption + superiority |
| FEAR1 | FEAR | after the first S&P 500 close down 2% or more in 21 sessions, exposure 2 for 5 sessions | 1986-01-02..2018-12-31 | 75 | 18.0 | y_e = d_e - max(0, mu_D): beats not adding and random adds | superiority |
| FEAR2 | FEAR | the same trigger; the add staged in 3 tranches (one per session), each held 5 sessions | 1986-01-02..2018-12-31 | 75 | 18.0 | as FEAR1, with FEAR2's own add structure | superiority |
| Y1 | Y | FEAR1 plus a take-profit at +7.5% on the 3x leg: the leg is sold at the close of the first session whose 3x high reaches +7.5%; the proceeds sit in cash until FEAR1's exit | 1993-02-01..2018-12-31 | 59 | 18.0 | leg-level excess over the time-matched control C5 | superiority |
| TOM1 | TOM | exposure 2 from the close of a month's second-to-last session to the close of the next month's third session | clean windows 2006-01-03..2018-12-31 | 155 | 94 | y_m = d_m - max(0, mu_C) | superiority |
| META1 | META | TOM1's windows, taken only when a gradient-boosting classifier's probability is at least 0.5 | out-of-fold 2000-01-03..2018-12-31 | 227 | 94 | value added over random same-size subsets: Student t of v_m (permutation p reported) | superiority |
| META2 | META | the same with a small PyTorch network (5 seeds) | as META1 | 227 | 94 | as META1 | superiority |

**Not tested, adopted by arithmetic, not counted in K** (section 4): V1 the vehicle (1x + 3x mixes, never a 2x fund
or a leveraged fund diluted with cash), V2 the exposure ceiling, V3 the spray rules, V4 tracking checks of every
actual fund used. The owner's "spray" enters in two places: staging the entry over time is a tested variant (FEAR2,
D3), and spreading across funds is reported for every variant in two basket forms (SPRAY-BROAD, SPRAY-SEC) and
implemented in LIVE through V3 (sections 4.4, 6.3). Spreading one entry across funds of the same index, or of highly
correlated indices, is one bet, not diversification (section 4.4). What "spray" means is question 5 of section 18.

**Inference** (section 7). One Holm family over all K = 8 variants, at DEV (reported) and at the single HOLDOUT read
(decision; variants not read on HOLDOUT enter with p = 1). A variant passes at an adjusted one-sided p at or below
P(T_{n-1} >= 2), the owner's t >= 2 at its own degrees of freedom [LEVERED §12; PREREG_P §10]. Also required: the
deflated Sharpe ratio against the best of 8 null rules (T7) and the calibrated SPA_c (T9). Reported: PBO by CSCV
(S = 16), StepM and Benjamini-Hochberg.

**Labels after the one HOLDOUT read** (section 9): "tested" needs all of T1-T7 and T9-T11: at least 12 independent
HOLDOUT episodes; the Holm pass on HOLDOUT; t >= 2 without the most influential episode; a positive estimate at twice
the costs; positive signs in calm and volatile states; consistency with DEV; the pooled Holm and DSR pass; SPA_c; the
mechanism check; tracking and data-source agreement (T8, the family PBO, is reported only). "Promising" is a positive,
DEV-consistent HOLDOUT estimate (for MAP, all four estimates positive) with a one-sided HOLDOUT p of at most 0.20 that
misses a condition; "failed" is everything else. The MAP rules have a second route, adoption by non-inferiority
[THEORY A.4], which shows at 95% confidence that a map costs less than 2%/yr and can never by itself give "tested".
The labels of FEAR1, FEAR2 and Y1 carry the flag "HOLDOUT partly seen (PR-T4)" (section 3.4). No rule is sized in LIVE
before it passes the LIVE promotion rule on its own LIVE episodes (section 10.6) [PREREG_P §10]. Only finalists
labeled "tested" or "promising" enter the LIVE log; rules informed by the AI thesis are LIVE-only and belong to a
separate addendum, not to this pre-registration (D10).

**Expected outcome, stated now** (section 7.6). At the first Holm step on HOLDOUT a variant needs t >= 3.02 with
about 18 episodes (FEAR1, FEAR2, Y1), t >= 2.81 with about 94 (TOM1, META), and t >= 3.11-3.17 with 12-14 cycles
(MAP). With 18 episodes a per-episode Sharpe ratio (SR_e) of 0.5 passes with probability 0.22 and 0.7 with 0.50.
With 94 windows the published turn-of-month size, net of TOM1's extra drag (0.078%), fund cost (0.014%) and primary
costs (0.07%) per window (SR_e 0.17), passes with 0.13, and 42% of it (SR_e 0.02) with 0.005 (0.33 and 0.03 before
drag and costs). "Promising" or "failed" are the likely labels, and the LIVE log continues the evaluation. This
design accepts low power for a low false-positive rate: in this repo no entry signal has survived a locked read and
exits alone added no edge [LEARNED §0, §4 lessons 1, 2].

**Calendar, stated now** (section 10.6). No rule can be sized before its 12th LIVE episode: about 1 year after its
first sealed LIVE row for TOM1 and META, about 5.3 years for FEAR1, FEAR2 and Y1, and about 8.3 years for MAP1 and
7.2 for MAP2; a "promising" rule needs two LIVE stages, so at least twice as long. The chance that any rule is sized
within 18 months of the HOLDOUT read is below 1% even at the published turn-of-month size (about 0.13 on HOLDOUT x
0.06 in LIVE). The
12-18-month deliverables are the labels, the take-profit curve (S19) and the graded LIVE predictions. At plausible
sizes the expected gain is tens to a few hundred dollars per $10,000 a year against a yearly SD of $500-$800 (formula,
section 7.6), so one year of the owner's own P&L can neither confirm nor refute a rule.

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
- **Synthetic simulation only:** a re-check of draft A's LIVE look boundaries (section 10.6) and the SPA_c timing test
  (section 7.4).
- **Quoted, not recomputed:** draft A's and draft B's descriptive DEV inputs and formula numbers, each cited to its
  draft and its appendix of scripts.
- **Review round 1 (2026-12-18), by the reviser:** formula values (TOM1 net of drag and costs, FEAR1 under an AR(1)
  prior, MAP non-inferiority at -1%/yr, Poisson counts, E[max z], the per-$10,000 table, S12); synthetic simulations
  (LIVE null promotion rates, "promising" under the null, META's permutation and Student p under a VIX-sorting null
  filter, PBO of two equivalent variants, the joint pass rates of T1-T3, T5 and T7; seeds SEED + 9501..9507); and
  DEV-date counts and metadata (rolling-window episode counts, open/high/low presence, missing opens, the 2012
  calendar and the DEV unscheduled closures, borderline FEAR triggers, session counts, META training rows, the
  sector funds' leverage at 2018-12-31). No performance number was computed. Scripts and results: Appendix C.
- **Revision round 2 (2026-12-18), by the reviser:** synthetic simulations and formulas only, no real data of any
  window: check (i-c)'s null-filter world at 200,000 histories per length and the permutation p's rates in it; the
  reference size of IMPL-3's Y1 test; the formula value of check (iv) with a light simulation of its world; the LIVE
  look boundaries per rule at p_m, on normal and on skewed episodes (seeds SEED + 9601..9608); and formula values
  (MAP1's adoption threshold, IMPL-3's band, (i-c)'s rejection-count thresholds, (ii)'s false-fail rate). The code
  of letf_engine.py and letf_data.py was read as text to check the fill and loader conventions; no data file was
  opened (Appendix C).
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
  3. a cash base (S12, the owner's literal "buy or no buy") tests the same windows with a 0 -> 1 step, which pays a
     third of the extra drag and 4 bp instead of 7 bp a round trip (TOM1 at the published size: net SR_e about 0.21
     against 0.17, formula), but its book forgoes the premium outside the windows, about 3%/yr at the 5% prior. Base
     1 stays primary (D13; the owner's note in section 0).

### 2.3 Controls

Every control runs through the same evaluator (section 4.11), on the same sessions, data source and costs.

| Code | Definition | Used as |
|---|---|---|
| C1 | buy-and-hold 1x: the 1x fund bought at the first close, never traded | base of every statistic; SPA_c benchmark; adoption (non-inferiority) benchmark |
| C2 | the SPX 2x fund held throughout (SPX_L+2, carry 1.539%/yr); the 3x fund held throughout is also reported | reported (the practitioner's same-leverage fund) |
| CTRL-LEV | exposure e_max = 2 held throughout as the V1 mix (0.5 in 1x, 0.5 in 3x), reset at the first session of each month | reported; SPA_c second benchmark [B §7] |
| C3 | constant exposure e-bar (the variant's mean held exposure, sum over funds of w_f L_f, over the statistic's window), held as the V1 mix, reset at the first session of each month | MAP: part of the primary (Jensen [THEORY (5.1)]); overlays: kill K7 |
| C4 | random timing with matched time in market and holding times: MAP, circular shifts of the variant's own state sequence by k = 252, 262, 272, ... up to n - 252 (deterministic set); FEAR1, FEAR2, TOM1, the same number of windows of the same length and add structure placed uniformly at random without overlap (Appendix B.2), 9,999 draws; META (C4-META), random subsets of the evaluation windows of the size the model takes: their mean value added is exactly 0, the zero of META's Student t of v_m (section 7.2); 9,999 draws give the reported permutation p | kill K7 (p > 0.5); META's primary (through v_m) |
| mu_D(h), mu_C | CTRL-RAND in expectation [B §7]: D(s) is the add's excess log growth over C1 when the add (same tranches and weights) enters at close s and exits by the rule's own time exit, costs included; mu_D is the mean of D(s) over every session s of the statistic's window with the exit inside it. mu_C is the same for TOM1's 4-session add | part of the overlays' primary statistic (section 7.2) |
| C5 | the time-matched control of the take-profit: a Rao-Blackwellized permutation of the realized holding times across episodes, at leg level [A §7.2]; exact for exchangeable episodes (section 5.3) | Y1's primary |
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
  >= 3% [THEORY §9.1]; DATA R9 asks for it), calendar years, and the two HOLDOUT parts, 2019-21 (no earlier timing
  study; SPY tail frequencies seen by PR-SPY and PR-T4) and 2022-26 (semi-clean) (section 3.4). Each cell shows
  sessions, independent episodes, the excess and its t.

---
## 3. Windows, data and universe

### 3.1 Windows

| Window | Dates | Use |
|---|---|---|
| DEV | 1986-01-02..2018-12-31 | selection, kill rules, finalists. Rules that need the VIX start 1990-01-02; VIX3M and VXN are not used |
| HOLDOUT | 2019-01-02..2026-11-27 | one read, only after FINALISTS.json exists (section 9). Reported whole, then 2019-01-02..2021-12-31 (no earlier timing study; SPY tail frequencies seen by PR-SPY and PR-T4 [LEARNED §1.6]) and 2022-01-03..2026-11-27 (semi-clean: earlier repo studies looked at it [LEARNED §1.9]) |
| LIVE | sessions after 2026-11-27 | forward only; never used to fit or select (section 10) |

DEV windows by variant (session counts on the SPX synthetic calendar, Appendix C):

| Variant | DEV window of the statistic | Sessions | Why it starts there |
|---|---|---|---|
| MAP1 | 1990-01-02..2018-12-31 | 7,307 | the VIX starts on 1990-01-02 |
| MAP2, FEAR1, FEAR2 | 1986-01-02..2018-12-31 | 8,318 | DEV |
| Y1 | 1993-02-01..2018-12-31 | 6,527 | the take-profit trigger should read a traded fund's high: the synthetic S&P 500 takes its intraday ratios from SPY from 1993-01-29 (^GSPC's before). Its open is present on 40.4% of DEV sessions before 1993-01-29 and on 99.9% after; its high and low on every DEV session [B §6.4; review HY-1, HY-2, IM-21]. FEAR1's whole window (75 episodes, ^GSPC highs before 1993-01-29) is S11 |
| TOM1 (kills, screen, Holm) | windows inside 2006-01-03..2018-12-31 | 3,271 | the published sample ends in 2005 [THEORY A.5], so earlier windows are not independent evidence; all 395 DEV windows are reported (S7) |
| META1, META2 | out-of-fold 2000-01-03..2018-12-31; training from February 1990 | 4,779 | VIX features (feature 3 needs the previous month's last VIX close, so training starts in February 1990); ten training years before the first fold |
| Program level (DSR, PBO, SPA_c) | 2000-01-03..2018-12-31 | 4,779 | every variant is defined there |
| SPRAY-BROAD form (reported) | 1992-01-03..2018-12-31 | 6,800 | the first session with a DJI synthetic return |
| SPRAY-SEC form (reported) | 1998-12-23..2018-12-31 | 5,037 | the first session with Select Sector returns |

**Episodes at window edges** [A §3.1]. An episode belongs to a window only if its decision session and its last
exit close both lie inside the window; an episode that crosses a boundary is dropped from both sides. At the DEV
stage runs end at 2018-12-31 (the guard refuses later dates). The HOLDOUT read (section 9.2) reruns each finalist in
one pass from its DEV start to 2026-11-27, so states, averages and positions carry across 2018-12-31; a test checks
that this run's DEV statistics equal the DEV stage's. The statistics of a window use its own sessions and episodes
only.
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
Besides the loaders, the study may call only letf_data's pure functions that read no file (`synth_path` and the
helpers it uses) and its constants (IMPL-11's whitelist). IMPL-11 enforces this with an import-graph test and a
run-time tripwire (section 13). `load_underlying` is not in the committed letf_data.py today: it exists only as an
uncommitted change made by the live-runner workflow. It must be committed before any DEV number (an open item of
section 13), and the git blob hash of letf_data.py used by the DEV stage is recorded in letf_registry_header.json
(section 8.1 step 5) [verification V1-9].

| Input | Loader and column | Notes |
|---|---|---|
| 3x fund | `load_synth("SPX", 3.0)`: open, high, low, close, ret, r_u, rf, d, k | carry c3 = 0.017963 (1.796%/yr), the random-effects mean of the DEV tracking fits of UPRO (NAV) and SPXL [DATA R4, R13; letf_synth_index.csv]; its open, high and low are SPY's (from 1993-01-29) or ^GSPC's intraday ratios mapped onto the total-return close path, not 3x prints (section 3.4) |
| 2x fund (C2 only) | `load_synth("SPX", 2.0)` | c2 = 0.015395 |
| 1x fund | IMPL-1's guarded `load_1x(key, c1)`: `synth_path` applied to `load_underlying(key)` (r_u and its open, high and low ratios) with rf and d from `load_synth(key, L_max)`, L = 1, c = c1; so r1_t = r_u,t - c1 d_t | c1 (D11): for the S&P 500 leg, SPY's published expense ratio (0.0945%/yr expected), read from the issuer's page and recorded with its read date in research/fy/results/letf_c1_sources.csv before any DEV number; for an index leg that is not a specific ETF (DJI, RUT, MID in SPRAY-BROAD), THEORY's model value 0.0009; for a Select Sector leg, 0 (the SPDR's adj_close is net of its expense ratio). S13: 0.25%/yr |
| Index total return | r_u | ^SP500TR from 1988-01-05; before it the price index plus a constant 3.57%/yr dividend fill [DATA R13] |
| Signals | `load_bars("^GSPC")` close, joined by exact date (no as-of fill; a missing close is section 4.10's case); `load_vix()` vix and `load_bars("^TNX")` close (META only), as-of joined | VIX and ^TNX at most 10 calendar days stale (ENGINE default) |
| Rates | `load_rates()` rf | DEV is entirely FRED DTB3 (checked) |
| Calendar | realized sessions: the dates of the SPX synthetic file. TOM1 and META entries follow the schedule rule of section 4.8 (the NYSE schedule as known at the close before the entry); the DEV unscheduled closures are listed in Appendix A | NYSE projection for LIVE: `projected_sessions`, `calendar_with_margins`; each am run re-reads the LIVE calendar and logs any closure announced since a window was fixed |
| HOLDOUT actual funds | `load_bars("SPY")`, `load_bars("UPRO")`, `load_bars("SPXL")` adj_close (primary for single-index finalists, section 4.5); SSO for the tracking check | after FINALISTS.json only |
| Reported forms | `load_synth(U, 3.0)` for U = DJI, RUT, MID, NDX, TECH, FIN, HEALTH, INDU, UTIL, ENERGY, DISC (DISC at the DEV cell prior carry, section 4.4); `load_synth(U, 2.0)` for MATERIALS, STAPLES (and ENERGY for the LIVE-feasible form) | sections 4.4, 11 |
| Sensitivities | FRED VIXCLS (S10) and DFF (S5) from data/raw/edge/fred, through a guarded reader (IMPL-10) | |

### 3.3 Universe

The point-in-time universe at DEV_END has 123 funds [DATA, universe(asof=DEV_END)]. Selection uses synthetic series
only; actual funds enter at HOLDOUT (section 4.5) and in V4 [DATA R11].

| Group | Keys | Role here | Why |
|---|---|---|---|
| a_broad | SPX | every registered variant | the longest clean history: synthetic from 1954, total return from 1988, VIX from 1990; shrunk Kelly 0.99 [THEORY A.2]; the only index on which V1 up to e = 2 fits a 25% per-ticker cap (section 4.4) |
| a_broad | DJI, RUT, MID | SPRAY-BROAD reported form | the owner's spray across index funds; same signal on correlated indices; more volatile than SPX on 1992-2018 (19.30% against 17.75% [THEORY §3.3]) |
| a_broad | NDX | reported vehicle form (S15) only | shrunk Kelly 0.39 [THEORY A.2]; correlation with tech and semis 0.85-0.96 [THEORY A.3]; total return understates dividends before 2004 [DATA R12]; under a 25% per-ticker cap it reaches at most e = 1.75 (TQQQ is its only 3x fund: TQQQ 25% x 3 + a 2x fund 25% x 2 + two 1x funds 50%) |
| b_sector | the nine Select Sector keys | SPRAY-SEC reported form | lower member correlations; on 1998-2018 the equal-weight basket was less volatile than SPX (18.01% against 19.11% [THEORY verification, via B §8.2]) |
| b_sector | SOX, XBI and the rest | not used | SOX Kelly 0.11 at the prior [THEORY A.2]; no mechanism specific to them |
| c_single | the 134 AI-universe stocks plus SMH | not used in any rule | hindsight universe [DATA R10; LEARNED §4 lesson 13]; costs fitted on 2022-26 [DATA R13]; a 2x single-stock fund out-grows its stock only above a 47.2%/yr drift [THEORY A.1]; median carry 12.8%/yr (T05 in LEARNED §1.9 is context only, not a reason: its window lies inside this HOLDOUT). They stay in the descriptive LIVE forecast runs [LIVE §4]; a rule on them needs its own pre-registration and a clean forward window |
| d_treasury, d_gold | TSY20, GOLD | not used | no registered mechanism |
| inverse funds | all | not used | allowed by the owner (a long position), but they lose the premium and the drag as holdings and no family here needs them [THEORY B] |

### 3.4 Data limits and disclosures that bind this design

| Item | Source | Consequence here |
|---|---|---|
| 2022-26 seen by earlier repo studies (single-stock funds, T05, M03 and others) | LEARNED §1.9 | HOLDOUT reported whole and split 2019-21 / 2022-26; opposite signs are flagged |
| SPY and VIX tail behaviour 2012-26, including SPY drop frequencies after sell-off days, seen by the edge program (PR-SPY, PR-T4, PR-VIX) | LEARNED §1.6 | the HOLDOUT labels of FEAR1, FEAR2 and Y1 carry the flag "HOLDOUT partly seen (PR-T4)"; no threshold here was set from these studies (THEORY computed no returns) |
| Console slips of the data build: ProShares NAV rows from the LIVE window; SMH, SOXX, ^SOX, SOXL and NVDA closes for 2026-11-16..27; neither saved nor used | DATA §14 | no variant uses semiconductors, single stocks or LIVE data; recorded |
| Carries. Single-index carries (SPX, DJI, RUT, MID) are fitted on DEV tracking; the shrinkage scale tau includes full-sample fits of funds without DEV history (effect on SPX_L+3 at most 0.05%/yr). DISC_L+3 (WANT, fitted through 2026) and the ENERGY, MATERIALS and STAPLES 2x carries (fits after the 2023-03-17 index switch) rest on 2019-26 tracking | DATA R4, R13 | SPRAY-SEC uses DISC at the DEV cell prior (3.63%/yr) and ENERGY at its DEV 3x fit (section 4.4), and is still reported with the label "carries partly fitted in HOLDOUT" (MATERIALS, STAPLES). Single-index finalists use actual funds as the primary HOLDOUT source because they track for real, not because the SPX carries hold HOLDOUT information |
| Rate multiplier on issuer NAV about 0.70 (L - 1), not L - 1: with c fitted at the low rates of 2009-18 the primary series over-charges the 3x leg by about 0.3 (L - 1) x (rf - the fit period's mean rf), most on MAP before 2007 (partly offset by R15) | DATA R9 | the primary series is unchanged (D12); S3 (0.75 (L - 1), c refitted on tracking through 2018-12-31 only) and S3 + S5 are reported for every variant with the rate-band table; T11's secondary HOLDOUT source is the synthetic run with S3's financing (section 4.5), so the sign check is not driven by this known over-charge |
| Overnight swap financing not modelled (DFF - DTB3 +0.30% on DEV, +0.40% in 1986-2006) | DATA R15 | sensitivity S5 |
| Close-based carry about 0.25%/yr above NAV-based carry | DATA §5 | sensitivity S4 |
| Dividend fill before 1988 is a constant | DATA R13 | the fill error enters the excess over C1 times (e - 1); it affects 1986-87 only; variants whose windows start before 1988 are also reported from 1988-01-05 |
| Intraday fields. Yahoo ^GSPC opens equal the previous close on most sessions through 2005 and on part of 2006-2013 [DATA §7]. The synthetic SPX takes its intraday ratios from SPY from 1993-01-29 (^GSPC's before) and puts them on the ^SP500TR close path: its open is missing on 1,072 DEV sessions (all but six before 1993-01-29; after 1994-07-28 only 1998-12-31 and 1999-08-02), and its high is a mapping across two sources, not a 3x print | DATA R1, R12; DATA §7; A §3.4; B §6.4; review HY-1, HY-2, IM-21 | Y1 books its take-profit at the close of the trigger session (section 4.9): no fill price comes from a mapped open or high. Y1 starts 1993-02-01 (SPY's ratios); S11 runs Y1 on FEAR1's 1986 window; the resting-limit form (S22) is a test only on actual 3x bars |
| Dislocated prints in actual fund bars (for example 2010-05-06 and the 2015-08-24 open) | DATA R1 | on actual 3x bars a high counts for the take-profit trigger (and for S22) only if its ratio to the previous close lies within 2 points of 3 x SPY's high ratio that session (the INDEX_TOL analogue); otherwise the high is the larger of the open and the close; flagged sessions are listed (IMPL-6) |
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
- The S&P 500 is the vehicle because its shrunk Kelly exposure is 0.99 [THEORY A.2] and it is the only index on which
  V1 up to e = 2 fits a 25% per-ticker cap (section 4.4).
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
| MAP1 VIX hysteresis | 0.045 / 0.1072^2 = 3.92; 0.05 / 0.2364^2 = 0.895 | 3.96; 0.89 | 3; 1.79 | 2; 1: passes |
| MAP2 RV21 hysteresis | 3.04; 0.844 | 3.12; 0.84 | 3; 1.69 | 2; 1: passes |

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
- Spraying one entry across several leveraged funds of the same index (the issuer split) or of highly correlated
  indices (NDX, technology, semiconductors) is not diversification: the basket is one L-fund of the basket
  [THEORY §3.1]. The broad spray is close to one S&P-like bet, and its quadratic drag at 3x exceeds the S&P 500
  fund's by about 2.6 points a year (basket volatility 19.30% against 17.75% on 1992-2018 [THEORY §3.3]), so the
  per-fund cap is met by the issuer split, not by SPRAY-BROAD.

**The two reported spray forms** (sensitivity S8; computed for every variant on DEV and every finalist on HOLDOUT;
never used to select or label). Each runs the variant's own exposure path, computed from the S&P 500 signals:

| Form | Members | L_max per member | 1x legs | Leveraged legs (carry %/yr) | Window | Costs |
|---|---|---|---|---|---|---|
| SPRAY-BROAD [A §6.3; B S2] | SPX, DJI, RUT, MID, 1/4 each | 3 | SPX: the S&P 500 1x leg of section 3.2 (SPY's expense ratio); DJI, RUT, MID: total-return index, c1 = 0.0009 (THEORY's model value, D11) | SPX 1.796, DJI 1.580, RUT 1.200, MID 1.140 | from 1992-01-03 | G1, G2 |
| SPRAY-SEC [B S1] | the nine Select Sector keys (TECH, FIN, HEALTH, INDU, UTIL, DISC, ENERGY, MATERIALS, STAPLES), 1/9 each | the leverage of the member's long fund in `universe(asof="2018-12-31")`: 3, and 2 for MATERIALS and STAPLES (no long 3x fund on them traded then: MATL closed in 2015-10) | the SPDR's adj_close, c1 = 0 (already net of its expense ratio) | TECH 2.516, FIN 2.734, HEALTH 3.010, INDU 3.535, UTIL 3.569, ENERGY 3.710 (DEV fit of ERX as a 3x fund), DISC 3.63 (the DEV cell prior sector/+1/3; WANT's own fit uses 2019-26); MATERIALS 1.932, STAPLES 1.965 (2x; fitted on 2019-26 tracking) | from 1998-12-23 | G3, G4 |

SPRAY-SEC is reported with the label "carries partly fitted in HOLDOUT" (MATERIALS and STAPLES) [DATA R4, R13]. Its
LIVE-feasible form, with today's leverage (ENERGY 2x, carry 1.880), is reported beside it. Also reported for each
form: the basket at constant e-bar against the equal-weight average of its members each held alone at e-bar, both with
monthly resets (the V3 structural check; expected sign positive [B §8.2]).

**The per-fund cap of 25% of the book** [LEARNED §4 lesson 9]. A single-index V1 book at e = 2 holds 50% in one 3x
fund, and at the base it holds 100% in one 1x fund. The cap is a LIVE implementation matter only (D9): it changes no
test, because the index exposure is the same. Whether it is per ticker or per index, and whether broad index funds
are exempt, is question 1 of section 18.
- *Issuer split* (the registered LIVE implementation if a 25% per-ticker cap applies to these funds): the 1x weight
  (1 - w) is split equally over n1 = ceil((1 - w) / 0.25) S&P 500 1x funds and the 3x weight w over n3 =
  ceil(w / 0.25) S&P 500 3x funds (UPRO, SPXL). That is n1 = 4 at e = 1 (SPY, IVV, VOO and a fourth S&P 500 1x
  fund), n1 = 4 and n3 = 1 at e = 4/3, n1 = 3 and n3 = 2 at e = 5/3, n1 = 2 and n3 = 2 at e = 2, and n1 = 2 after a
  Y1 fill. Positions that drift above 25% are trimmed at the next reset (the engine's `fund_cap` semantics);
  at e = 1, where no other reset occurs, the split is also trimmed back to 25% per fund at the first session of
  each month (LIVE only). Each
  fund must pass V4 first. SPY, UPRO and SPXL bars are on disk; IVV, VOO and the fourth fund are not and must be
  fetched, with V4 on their bars from inception to 2018-12-31, before any LIVE use (section 13, open items). In a
  backtest the split equals the single-fund book, since every S&P 500 1x (3x) fund is the same synthetic series.
- *Spray*: SPRAY-BROAD at e = 2 holds 12.5% per fund (25% per 1x fund at e = 1); SPRAY-SEC at most 1/9. It is a
  reported form, not a cap device (see the rules above).
- *cap25* (reported, S16 [B §9.4]): `Book(fund_cap=0.25)` on the single-index book without a split, which holds 25%
  1x and 75% cash at exposure 1, and 25% 1x, 25% 3x and 50% cash at target 2. It shows what the cap costs without a
  split, which is mostly the forgone base exposure.

### 4.5 V4, tracking checks, and the HOLDOUT data source

- **V4** applies to every actual fund that enters a HOLDOUT or LIVE computation and is computed before any
  performance number of that window [THEORY V1; B §5.5]: the fund's daily close-based (adj_close) return regressed
  on the synthetic return; slope / L in [0.9, 1.1]; R^2 >= 0.95; reported beside them the RMS daily error, the
  count of days with an error above 1% in absolute value, and the implied carry difference
  -252 x mean(r_actual - r_synth). These are tracking statistics, not performance. V4 for a fund used only in LIVE
  (IVV, VOO, a fourth S&P 500 1x fund) uses its bars from inception to 2018-12-31.
- **HOLDOUT data source** [B §6.2; D7]. Primary for single-index finalists: the actual funds over the whole HOLDOUT,
  SPY for the 1x leg and UPRO and SPXL in equal halves for the 3x leg (adj_close total return; each 3x fund's own
  high for the take-profit trigger, after the dislocated-print check of section 3.4), spliced to the synthetic series
  at 2019-01-02 with positions carried. For Y1 the leg-level statistic is computed on each 3x fund's own leg, each
  with its own C5, and d_i is the mean of the two. UPRO alone and SPXL alone are reported. Secondary (required, T11):
  the synthetic run with S3's financing (0.75 (L - 1) rf, c refitted on tracking through 2018-12-31; DATA R9); the
  synthetic run with the primary financing is reported. Spray forms: synthetic primary; actual member funds with
  per-era leverage (`letf_leverage_changes.csv`) secondary.
- If a fund fails V4, that computation uses its synthetic series and the variant's label is capped at "promising".
  If the primary and secondary HOLDOUT excess over the primary control differ in sign, the label is capped at
  "promising" (T11).

### 4.6 Synthetic funds and the zero floor

- r_L,t = L r_u,t - ((L - 1) rf_t + c_L) d_t [DATA §4; ENGINE §4.2]; open, high and low mapped with the day's carry
  included (`intraday_carry=True`).
- Carries: c1 by section 3.2 (SPY's published expense ratio for the S&P 500 leg; 0.0009 for index legs; 0 for
  Select Sector legs); c2 = 0.015395; c3 = 0.017963 (SPX). Reported forms as in section 4.4.
- Zero floor [ENGINE §4.2]: a fund whose daily growth factor is at or below 1e-12, or whose mapped intraday low is
  at or below 0 (`intraday_ruin=True`), is worth 0 from then on; the rest of the book continues; a dead fund is
  never re-entered. By the identity a 3x fund is wiped by an index fall of a third or more in one session
  (1 + 3 r <= 0, before the day's carry); no index or sector series is wiped on DEV [DATA §5] [verification V1-17].

### 4.7 Trading costs (per side, a fraction of the traded value)

Charged on every buy and sell: entries, exits, tranches, resets, take-profit fills and redeployments.

| Group | Primary | Low | Twice (K4, T4) | Funds |
|---|---|---|---|---|
| G0 cash (T-bills) | 0 | 0 | 0 | |
| G1 broad 1x | 2 bp | 1 bp | 4 bp | SPY, a second S&P 500 1x issuer, DIA, IWM, MDY, QQQ |
| G2 broad 2x and 3x | 5 bp | 2 bp | 10 bp | UPRO, SPXL, SSO, UDOW, URTY, UMDD, TQQQ |
| G3 sector 1x | 5 bp | 2 bp | 10 bp | XLK ... XLP |
| G4 sector 2x and 3x | 20 bp | 5 bp | 40 bp | TECL, FAS, CURE, DUSL, UTSL, WANT, ERX, DIG, UYM, UGE |

- G1 and G2 are draft A's assumptions; twice them is close to the repo's 5 bp / 10 bp convention [LEARNED §3.6], so
  K4 asks every variant to survive the repo's costs. G3 and G4 are draft B's (sector leveraged funds are small).
- **Measured costs (D1), after the freeze and before any DEV number.** During regular hours of one full session, three
  snapshots (about 10:30, 12:30 and 14:30 ET) of bid and ask are taken from read-only quotes for SPY, a second S&P 500
  1x issuer (IVV), QQQ, UPRO, SPXL, SSO, TQQQ and every fund of the two spray forms (DIA, IWM, MDY, UDOW, URTY, UMDD;
  the nine Select Sector SPDRs; the sector leveraged funds of G4). Half-spread = (ask - bid) / (2 x mid). A group's
  measured value = the median over all its funds in the table above and the snapshots (a missing, zero or crossed
  quote is dropped and recorded as dropped in letf_cost_snapshots.csv) + the group's slippage allowance (1 bp for G1
  and G2, 3 bp for G3 and G4). The group's primary cost becomes the larger of the registered and the measured value:
  measurement can raise the costs, never lower them. Twice the primary that results is K4 and T4; the low column (S2)
  is unchanged. The snapshots (time, ticker, bid, ask, mid, half-spread) are recorded in
  research/fy/results/letf_cost_snapshots.csv, and any raise is a dated amendment (section 14). A raise does not stop
  the program: the amendment is written before any DEV number, and the DEV stage runs at the raised costs, with K4 and
  T4 at twice them [verification V1-16]. No order is placed, reviewed or approved for this. Measured spreads near 1 bp
  would leave the registered costs several times the measurement; that only lowers power (the controls pay the same
  costs), and S2 shows the low-cost case.
- A 1 -> 2 step trades half the book in each fund: 3.5 bp of the book per side at the primary costs, 7 bp for a
  round trip. Financing and expense ratios are inside the funds and are not charged again.

### 4.8 Timing

- **Information.** Signals use data through the close of the decision session t.
- **Primary convention, lag 1.** The trade is made at the close of t + 1 (`Book(exec_lag=1)`) and earns from that
  close. It is the registered version for every variant. The VIX settles at 4:15 pm, after the 4:00 pm equity
  close [THEORY V.7], so only lag 1 is tradeable on VIX closes.
- **Secondary convention, the pm decision** (sensitivity S1; never selects or labels): the trade is made at the
  close of t (`exec_lag=0`). In backtests the pm inputs are approximated by the close of t, a look-ahead of about 65
  minutes against the LIVE pm inputs (quotes read at about close - 65 min; the owner decides by close - 35 min) for
  price signals, and of the post-close print for the VIX.
- **Calendar rules (TOM1, META).** A window's entry session s is the second-to-last session of month m on the NYSE
  schedule as known at the close of the last open session before s: the published holiday calendar plus closures
  announced by then [verification V1-14]. If s turns out closed, the entry is the next open session. The exit is the
  close of the third session of month m + 1, counted on sessions as they occur. Both conventions trade at the same
  closes. META's features use the last open session before the entry (primary) or the entry session (S1). On DEV this
  moves one window: October 2012 (Hurricane Sandy closures of 10-29 and 10-30, announced on 10-28 and 10-29). At the
  close of 2012-10-26, the last open session before the scheduled s = 10-30, both days were still scheduled; s turned
  out closed, so the window enters on 2012-10-31 instead of the realized calendar's 2012-10-26 and holds 3 sessions
  at exposure 2 (11-01, 11-02, 11-05); every other DEV window is unchanged (the DEV closures are listed in Appendix
  A). This window sums 4 sessions (10-31 to 11-05) instead of 5; y_m still subtracts the registered mu_C with
  l = 5, and C4 places windows of l = 5, for every window including this one [verification V1-15].
- **Take-profit trigger.** Y1's trigger is set at the entry close and is active from the next session.
- **Start of a window.** The book starts at exposure 1 with no open window; while a state cannot be computed,
  exposure stays 1.

### 4.9 Fills

- **Closes.** Every trade, Y1's take-profit included, executes at the fund's close of its execution session; only
  S22's resting limit fills intraday.
- **Take-profit (Y1 only; D6 as corrected by review HY-1).** A trigger on the 3x leg at P = F3_entry x 1.075, with
  F3_entry the 3x close at the entry. On each session after the entry, if the 3x high (the largest of the open, high
  and close present that session) is at or above P, the whole leg is sold at that session's close, with the close
  trades and at the leg's per-side cost. The trigger is cancelled at FEAR1's scheduled exit close. The proceeds sit in
  cash from that close until FEAR1's scheduled exit close, where the book returns to exposure 1. This booking applies
  on every data source, in every reported form (S8, S11, S15, S19) and in LIVE grading. No fill is booked at P or at an
  open: on the synthetic series the open and high are mappings across two sources, and booking at a fixed price
  would turn their error into a gain (sessions whose true high is just below P would be booked at P). On actual 3x
  bars a high counts only after the dislocated-print check of section 3.4.
- **Resting-limit form (S22, the owner's resting sell order).** Sold at the open if the 3x open is at or above P,
  else at P if the 3x high is at or above P; proceeds reach cash at the close of that session, with no interest from
  the fill to that close [ENGINE §4.1]; a missing open counts as the previous close (no gap credit). It is computed as
  a test only on actual 3x bars: UPRO on DEV from 2009-06-26 (24 FEAR1 episodes have their entry close on or after
  that date, a count) and on HOLDOUT, and it is logged beside the primary in LIVE. On synthetic bars it is shown only
  with the label "optimistic".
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
| a fund open or high | the take-profit trigger uses the largest of the open, high and close present (section 4.9); in S22 a missing open counts as the previous close |

### 4.11 The evaluator EVAL and the order of operations

One function computes every variant and every control, so a rule and its controls differ only in the target path
and the orders. At each session t (pseudo-code in Appendix B.1):

1. **Intraday (S22 only).** A resting limit fills by section 4.9's resting-limit form; its proceeds are held as
   pending cash.
2. **Cash.** C_t = C_{t-1} G_t / G_{t-1} + pending; pending cash earns nothing on session t.
3. **Pre-trade book.** V_t = u1 F1_t + sum over lots of units x close + C_t (dead funds at 0).
4. **Close trades.** Y1 take-profit triggers (section 4.9), scheduled exits (per lot), tranche entries, target
   changes and resets: the target weights apply to V_t; all sales first, at (1 - k_f) of value; purchases then scaled
   by one common factor so that cash stays at or above 0, at (1 + k_f) of value; differences below 1e-12 V_t are not
   traded.
5. **Post-trade book.** B_t and lr_t = log(B_t / B_{t-1}).

**Equivalence requirement** [A §4.7; B IMPL-2, IMPL-3; review IM-10]. EVAL is written after the freeze and tested on
synthetic markets only, before it touches real data:
- **Engine equivalence**, 1e-10 in every lr_t: `letf_engine.run` on `synthetic_market` with U1 = FundSpec(lev=1,
  expense=c1), U3 = FundSpec(lev=3, expense=0.017963), accrual "fwd", `intraday_carry=True`, `intraday_ruin=True`:
  C1, C2 and the 3x fund held (`control_hold`); C3 and CTRL-LEV (`control_constant_mix`, monthly); a two-state map
  with e in {0, 1} changing only on schedule days; FEAR1-, TOM1- and Y1-type windows from a cash base (one 3x
  sleeve, ExitSpec(max_hold = 5 or 4, signal_exit = False), with tp = 0.075 for the Y1 type in the engine's own
  resting-limit convention, which equals S22's form on bars with an open present). For this comparison EVAL reads
  the Market's own fund bars (`fund_path` output): there a missing underlying open is replaced by the close, so every
  fund bar has an open, a high and a low, and the engine's fill at an open at or above the limit is S22's.
- **Independent vectorized implementation**, 1e-10: what the engine cannot express: the 1x-base windows (FEAR1,
  FEAR2's per-tranche lots, TOM1, META), resets on target change plus monthly, Y1's close-booked trigger with its
  proceeds held to FEAR1's exit, S9; and the missing-field rules, on fund bars with NaN opens and highs (the
  `synth_path` form, which keeps a missing open as NaN): S22's missing open counted as the previous close (no gap
  credit) and the trigger's largest of the open, high and close present (section 4.9). These rules are tested only
  here, never against the engine [verification V1-3].
- Both run on a synthetic market built on the real DEV session dates (dates only), with a -40% index day (the 3x zero
  floor) and a rate path with jumps; NaN opens and highs are injected on 10% of sessions of the underlying (the engine
  comparison, where `fund_path` fills them) and of the fund bars (the independent comparison). EVAL's opening cost
  convention equals `run()`'s first lr.
- Every registered target passes `letf_engine.future_perturbation_check` [ENGINE §10] through the IMPL-12 wrappers.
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
  to 1986 and covers 1987; FEAR2, staging the entry over time (the owner's "spray" read over time, D3), the one case
  where THEORY predicts staging can help [THEORY §3.7]; and the two learners of the ML family.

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
  | MAP1 | primary (2.86 changes a year x 3.5 bp = 0.100%/yr) | +1.23%/yr | 1.32% | +0.17%/yr | 0.79 / 0.45 / 0.05 |
  | MAP2 | primary (3.30 x 3.5 bp = 0.116%/yr) | +1.00%/yr | 1.47% | +0.42%/yr | 0.65 / 0.39 / 0.05 |
  | MAP1 | 5 bp / 10 bp (about twice the primary) | +1.12%/yr | 1.32% | +0.17%/yr | 0.76 / 0.45 / 0.05 |
  | MAP2 | 5 bp / 10 bp | +0.87%/yr | 1.47% | +0.42%/yr | 0.62 / 0.39 / 0.05 |

  (Primary rows from draft A; the 5/10 bp rows recomputed for this merge, Appendix C; MAP1's threshold is
  1.645 x 1.32% minus 2% = +0.171%/yr, written +0.18% before verification V1-18. Resets excluded.) A map whose true
  net excess is -1%/yr passes with probability 0.19 (MAP1) or 0.17 (MAP2) (formula, review round 1): adoption bounds
  the cost at 2%/yr, it does not show a gain (section 9.5).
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
standard deviation [THEORY A.8]. THEORY §6.1's AR(1) of -0.08 gives a next-day, lag-0, gross per-trade Sharpe ratio
of about 0.17. For FEAR1 as registered (lag 1, 5 sessions, net of the extra drag at 24.4% volatility, the fund cost
and the primary costs) the same AR(1) gives an SR_e of about -0.05, and at lag 0 about 0 (formula, Appendix C).
FEAR1 can pass only through a conditional premium far above these models (an SR_e near 0.7 for even odds on HOLDOUT,
section 7.6). The edge program also saw SPY's tail frequencies after sell-off days on 2012-26 dates (section 3.4).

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
fund. Time exit only. At lag 1 FEAR1 tests the add over sessions t + 2..t + 6; the concession of THEORY (7.1) is paid
in session t + 1, which only S1 (lag 0) earns. S1 is therefore reported beside the primary for FEAR1 and Y1 in every
DEV and HOLDOUT table and in FINALISTS.json, with the count of episodes whose trigger-day move lies within 0.45 points
of -2% (41 of the 75 DEV episodes, a count), the days on which the pm proxy could fall on the other side of the cut.

**FEAR2 (staged: the owner's "spray" read as spreading the entry over time, D3)** [B F4, moved to FEAR1's
trigger]. At the closes of t + 1, t + 2 and t + 3 (primary; t, t + 1, t + 2 under S1), sell 1x worth 1/6 of the
pre-trade book at that close and buy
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
the market; it adds growth only through path-dependent predictability: (a) returns that revert after entry, or (b)
volatility clustering: a barrier is reached sooner when volatility is high, so a leveraged leg leaves the market when
its drag L^2 sigma^2 / 2 is high [THEORY §4.3, reading (b)]. In THEORY's synthetic models a take-profit at 3x adds
+4.24%/yr under an OU (reverting) level, -1.04% under momentum and 0 under GBM. After single-name drops the repo saw
mild reversal (stops hit 30.1% against 49.7% under a martingale) but targets hit at the martingale rate (38.7%
against 39.4%) [LEARNED §1.9 X-STOP]. No index-level source showing reversal was found [THEORY §10.1]. Exits alone
added no edge here before [LEARNED §4 lesson 1]. Y1 is registered because it is the owner's "sell at x percent up",
it is the only y with a mechanism, it uses FEAR1's episodes, and its control is exact for exchangeable episodes.

**Rule Y1** [A C1y = B Y1; D6; review HY-1].
- FEAR1, plus a take-profit trigger on the whole 3x leg at +7.5% above the 3x entry close (about +2.5% on the index
  from the entry close [THEORY §4.4]): the leg is sold at the close of the first session in which the 3x high reaches
  +7.5% (section 4.9). The owner's resting limit order (a fill at the open or at +7.5% during the session) is S22,
  tested on actual 3x bars only, because before 2009 no traded 3x high exists and the synthetic high is a mapping.
- After a fill the leg's proceeds sit in cash until FEAR1's scheduled exit close (the book holds the 1x half alone,
  exposure about 0.5) and the book returns to exposure 1 at that close: the owner's "profit decided from the
  principal amount" [A §5.3]. Draft B's re-buy of the 1x leg at the fill close is sensitivity S21.
- No stop.
- Window 1993-02-01..2018-12-31: FEAR1's episodes with the decision session in it, 59 on DEV. The trigger reads the
  high of a traded fund: the synthetic S&P 500 takes its intraday ratios from SPY from 1993-01-29 (^GSPC's before)
  [review HY-1, HY-2]. FEAR1's whole window from 1986 (75 episodes, ^GSPC highs before 1993-01-29) is S11.

**Test.** The leg-level excess over C5, d_i = g_i^TP - c_i (section 7.2). Kills K10: the excess over C5-U <= 0, or
FEAR1 killed. Reported: the deterministic matched time C5-T; the book against FEAR1 and against C1; a C5 built within
VIX terciles; the take-profit curve (S19: d-bar(y) for y = 5%, 7.5% and 10%, each against its own C5); the trigger rate
against model M0's p_tp at the same volatility (B's reversion prediction), on actual 3x bars only (UPRO and SPXL from
their DEV bars, and HOLDOUT), because a mapped high touches a fixed level more often than a traded one (review HY-1).

**The control is exact for exchangeable episodes.** With close booking the take-profit's value is g_i(tau_i), the
same function that C5 averages over the other episodes' holding times, and tau_i (the first session whose high
reaches the trigger) is a stopping time on the closes, so by Wald's identity E[d_i] = 0 when the episodes' daily log
returns are exchangeable with a constant mean. Draft A's synthetic check of the resting-limit form, now S22 [A §7.6]:
4,000 batches of 75 i.i.d. episodes (3x leg, +7.5% limit, 5 sessions, proceeds to cash, an overnight gap with 30% of
the variance, Brownian-bridge highs; premium 5%, rf 3%, sigma 18%, 25% or 35%), under GBM and under Merton jumps (3 a
year, mean -2%, sd 3%): the mean of d_i was within +-0.005 of a per-episode standard deviation and P(t >= 2) was
0.017-0.026 against a nominal 0.0246; the only inexact term there is the 3x return from the fill to that session's
close. When episode volatility varies, as the VIX at DEV trigger closes does (about 15 to 33), the trigger fires
sooner in high-volatility episodes, where the 3x leg's log drift is lowest, and C5's matching is approximate: review
ST-12 found a bias toward the take-profit of about 0.01-0.02 of a per-episode standard deviation, with the t-test at
or below its nominal size, in synthetic batches. The within-tercile C5 is reported for that reason. For the
registered close booking, the world of IMPL-3's size test is fixed exactly in section 13; there P(t >= 2) of d_i with
59 episodes is 0.0227 against the nominal 0.0251, and the mean of d_i is 0 within its Monte Carlo error (0.0218 at a
volatility of 18% and 0.0256 at 35%; seeds SEED + 9603 and 9604) [verification V1-2].

### 5.4 TOM: the turn of the month (TOM1)

**Mechanism** [THEORY A.5, §8.5]. Month-end cash needs push prices below fair value before payment dates and release
them after (Etula et al., as discussed in THEORY). McConnell and Xu found no volume or flow evidence, so the cause is
unsettled. They measured 0.15% a day in the 4-day window, 1926-2005; after publication about 42% of that is expected
(P3). Net of financing and the forgone premium, the 1 -> 2 step at 42% of the size nets -0.45%/yr at the repo's
costs and +0.99%/yr at low costs [THEORY V.7].

**Rule TOM1** [A D1 = B C1]. Month m's window opens at the close of its second-to-last session (exposure 1 -> 2 by
section 4.1) and closes at the close of the third session of month m + 1 (back to exposure 1): 4 sessions at exposure
2, the last session of m and the first three of m + 1. The dates come from the schedule known before the entry
(section 4.8), so there is no lag; an unscheduled closure announced later moves a window only forward (October 2012
enters on 2012-10-31).

**Clean windows.** The kills, the screen and the DEV Holm entry use the 155 windows that open and close inside
2006-01-03..2018-12-31. All 395 DEV windows are reported (S7), and the 1990-2005 windows separately (inside the
published sample, not independent evidence).

**Primary statistic.** y_m = d_m - max(0, mu_C) on the clean windows (section 7.2). Reported: the window's mean daily
index excess return against other days (McConnell-Xu's comparison), by period.

**Power** (per-window SR of the rule against 1x [THEORY §8.5; A §5.4]; net of the step's drag 1.5 sigma^2 per
session at sigma 18.08%, the 3x fund's financing spread with c1 by section 3.2, and the G1/G3 round trip, 0.07% of
the book; review ST-5, EC-1, recomputed by formula):

| Effect size | per-window effect before drag and costs | SR_e before | SR_e net | t on DEV (155) | t on HOLDOUT (94) | P(first Holm step on HOLDOUT) |
|---|---|---|---|---|---|---|
| published | 0.552% | 0.243 | 0.172 | 2.1 | 1.7 | 0.13 (0.33 before) |
| 42% of published | 0.204% | 0.090 | 0.019 | 0.2 | 0.2 | 0.005 (0.03 before) |

Each window gives up about 0.078% to drag, 0.014% to the financing spread and 0.07% to costs, so 42% of the published
effect nets about 0.04% a window. The first Holm step on HOLDOUT needs t >= 2.81. THEORY's companion F-REB (pension
rebalancing) is not registered (section 5.7), so TOM1 is estimated alone.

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
| 8 | rf at s - 2, the last DTB3 value surely published by the entry close of s (FRED posts a date's rate on the next business day, from the H.15 release; review HY-7); rf at s - 1 under S1 | A, B |
| 9 | the ^TNX close at s - 1 minus the ^TNX close at the previous month's last close, in yield points (the bond leg of rebalancing pressure) | B |
| 10 | quarter-end flag: the window's month m is March, June, September or December | B |

Dropped: A's 21-session return (it nearly equals feature 6 at the second-to-last session of a month), A's 1-session
return (feature 7 covers the short horizon), B's December flag (a sparse dummy, one window in twelve,
already inside the quarter-end flag). Each feature is standardized with the mean and standard deviation (ddof 0) of that refit's training
rows; a feature whose training standard deviation is 0 is set to 0 (a guard against division by zero).

**Label.** b_m = 1 if w_m > 0, else 0, with w_m = TOM1's window excess over C1 at the primary costs (TOM1's d_m).

**Purged walk-forward inside DEV** [A §5.5, C.4]: one refit per test year Y = 2000..2018 (19 refits). Training rows
for year Y: the windows that open from February 1990 (feature 3 needs the VIX close of the previous month's last
session, and the VIX starts on 1990-01-02; review ST-14) and whose exit session index is at most idx(the first entry
session of year Y) - 21 (a purge plus a 21-session embargo; draft B used 5). Test rows: the windows that open in Y
(December 2018 excluded: its exit is in HOLDOUT). The out-of-fold set has 227 windows; the first refit trains on 118
and the last on 334 (rechecked by the reviser on DEV dates).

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

**HOLDOUT and LIVE.** One final model per learner, trained on every window from February 1990 whose exit close is on
or before 2018-12-31 (346 windows), then frozen; its sha256 goes into FINALISTS.json. No refit on HOLDOUT or LIVE data.

**Sensitivities and cost levels** [review IM-15]. Under twice and low costs and under every sensitivity other than S1
and S10, META's take decisions are those of the primary pipeline (labels, features and models unchanged); only w_m
and v_m are recomputed. Under S1 (features at s) and S10 (VIXCLS) the 19 refits and the final models are rerun with
the registered seeds.

**Statistic.** The value added over random same-size subsets (C4-META): v_m = (1{take_m} - q) w_m, whose mean over
random same-size subsets is exactly 0. Its p is the one-sided Student p of t_v, the t of v_m over the out-of-fold
windows (taken and skipped), with n - 1 df (section 7.2). The permutation p over random same-size subsets is reported
only: when a filter selects windows by volatility, as one built on VIX and RV21 features is expected to, the
permutation p is too small under the null (review ST-1). Kills (K2, K3, K4, K9):
- the value added is <= 0 (K3);
- at twice the costs, the value added (with the primary pipeline's take decisions) is <= 0 (K4);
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
| 5 | Y1 | Y | C1y | Y1 | FEAR1's episodes | FEAR1 + 3x take-profit at +7.5% (sold at the close of the first session whose 3x high reaches it), proceeds to cash | 1 | 1993-02-01..2018-12-31 | 59 | 18.0 | C5 | superiority |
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
| Trend map 2/1 (200-day average) | B (D4) | ranks below the VIX map on every count; non-inferiority passes with probability 0.47 if true and 0.30 at zero; pooled t 0.60 (formula) | THEORY A.4; A Appendix A.3; LEARNED §1.9 |
| Half-Kelly tercile map; 3/1 hysteresis map | B (D6, D7) | size variants: leverage does not raise t and the sizing layer handles size; the half-Kelly tercile map changes state 23.4 times a year and has the weakest power of B's maps (t 0.46 against the mix) | THEORY B, §8.4; B §8.1 |
| Spray baskets as tested variants (sector and broad basket under MAP1's state; sector members on their own RV21 states) | B (S1, S2, S3) | the same drag mechanism on another vehicle, t 0.6-0.7 on DEV and HOLDOUT power below 0.01; the basket gain is arithmetic (V3). Both baskets are reported for every variant (S8); S3's nine pairs of member cut points add parameters without a new mechanism | B §8.2, B.11 |
| -3% trigger, VIX > 30 trigger, NDX -4.5% trigger | B (F1, F2, F5); THEORY F-FEAR | expected HOLDOUT episodes 8.9, 6.5 and under 12: cannot reach "tested"; F5 also has NDX's dividend gap before 2004 [DATA R12]. Depth (P1) and VIX (P2) evidence is kept inside FEAR1 | A Appendix A.2; B §8.3 |
| Take-profit in the VIX > 30 add; +20%/-15% bracket in the -3% add | B (Y2, Y3) | parents not registered; close stops gap and lose under reversion | THEORY B, §4.3 |
| TOM at 1 -> 3 | B (C2) | the same t as 1 -> 2 with more drag; leverage does not raise t | THEORY B, §8.4 |
| F-REB (pension and balanced-fund month-end rebalancing) | both | the trigger must come from the full Harvey-Mazzoleni-Melone paper, which was not read; adding it needs an amendment before any DEV number (K = 9) | THEORY A.7 |
| Cash below the 200-day average | both | dominated (about -0.24%/yr at the prior) | THEORY A.6, C |
| A take-profit or stop on its own, outside FEAR | both | Wald; 0 of 23 exit rules beat their controls | THEORY (4.1); LEARNED §0, §4 lesson 1 |
| Leveraged NDX, SOX or TECH maps; tech baskets | both | Kelly 0.39 / 0.11 at the prior; correlations 0.85-0.96 | THEORY A.2, A.3, B |
| 2x single-stock funds | both | hindsight universe; costs from 2022-26 only; 47.2%/yr hurdle | DATA R10, R13; THEORY A.1; LEARNED §1.9 |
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
  applies [LEARNED §4 lesson 9], the implementation is the issuer split of section 4.4 (the 1x weight over
  n1 = ceil((1 - w) / 0.25) S&P 500 1x funds, the 3x weight over n3 = ceil(w / 0.25) of UPRO and SPXL), after V4 for
  every fund used. The cap is a LIVE implementation matter only and changes no test or label (D9). Whether it applies
  per ticker or per index, and whether broad index funds are exempt, is question 1 of section 18; until the owner
  answers, the issuer split is the registered implementation.
- The spray forms are logged as informational rows for every finalist in the LIVE log. Their HOLDOUT signs (S8) are
  reported beside the single-index result and are not pass conditions (D9). A spray form is never sized unless a later
  amendment registers it as the rule.

### 6.4 Combining rules in LIVE [A §6.4; D15]

- Exposure is e_t = min(3, max(e_base, e_w of every overlay that is on)), with e_base the adopted map's exposure, or
  1. With every e_w <= 2 the book never exceeds 2.
- A Y1 take-profit removes only the 3x units bought for its own overlay.
- The combination rule is untested and LIVE-only (D15): no combination was tested, each rule's statistics are its
  own, and the rule only decides positions. The combined book's LIVE record is reported beside the single rules and
  never promotes, labels or sizes anything.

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
  window is merged with the following quarter if it is the window's first quarter, and with the previous one
  otherwise) [B §10.1].

### 7.2 The primary statistics (one-sided; H1: the variant beats its primary control)

**Common to every episode statistic.**
- Mean, standard deviation (ddof 1), t = mean / (sd / sqrt(n)), p = P(T_{n-1} >= t) (Student t, n - 1 df).
- The most influential episode is the one with the largest value of the statistic; the mean and t are recomputed
  without it (t_loo). MAP's form is given below.
- A statistic whose episodes all equal 0 (for example Y1 when no trigger fires in the window read) has t = 0 and
  p = 1.
- Episode bootstrap: i.i.d. over episodes, B = 9,999, 90% percentile interval (seed SEED + 200 + i). Sensitivity S6:
  Newey-West(3) standard errors on the sequence of episodes.

**MAP1, MAP2 (superiority; enters Holm).** Four one-sided p-values: the per-cycle t of d_e against C1 and against C3
(Student t, cycles - 1 df), and the Newey-West(21) t of the daily difference against C1 and against C3 (normal).
p_MAP = the largest of the four (intersection-union: "beats holding 1x and beats holding the same average exposure").
C3's e-bar is the variant's mean held exposure over the window of the statistic (DEV, HOLDOUT or pooled). The
adoption test is section 9.5. The most influential cycle is the one with the largest d_e against C1; K5, T3 and T7
recompute both per-cycle statistics (against C1 and against C3) without it, MAP's t_loo is the smaller of the two
t-values and K5 uses the smaller of the two means; the Newey-West legs are not used for t_loo [review IM-16].

**FEAR1, FEAR2, TOM1 (intersection-union with random adds)** [B §10.2; A §2.3].
- d_e is the episode's sum of daily differences against C1, costs included.
- D(s) is the same add (same tranches, weights and time exits) entered at close s with base exposure 1: FEAR1 the
  6 sessions s..s + 5; FEAR2 tranches at s, s + 1, s + 2 with exits at s + 5, s + 6, s + 7 (8 sessions); TOM1 the 5
  sessions s..s + 4. The in-window log difference does not depend on the book's level (every trade and cost is
  proportional), so D(s) is computed once per s.
- mu_D (FEAR1, FEAR2) and mu_C (TOM1) are the means of D(s) over every session s of the statistic's window whose add
  ends inside the window, including sessions inside the rule's own episodes.
- y_e = d_e - max(0, mu): the add must beat both not adding (C1) and adding at random. One-sided Student t on y_e.
  Every episode subtracts the same registered mu, including TOM1's moved October 2012 window, which sums 4 sessions
  while mu_C uses l = 5 (section 4.8) [verification V1-15].

**Y1 (time-matched control C5, leg level)** [A §7.2; review HY-1, ST-12].
- For episode i, the 3x leg is bought at FEAR1's entry close t + 1 for cash X_i (purchase cost included). Session k
  (k = 1..5) is t + 1 + k; session 5 is FEAR1's exit close t + 6.
- g_i(tau): the log of (the leg's value at t + 6 if it is sold at the close of session tau, the proceeds net of the
  sale cost then held in cash to t + 6, at the cash index) / X_i, for tau = 1..5.
- tau_i: the first session k = 1..4 whose 3x high (section 4.9) reaches P = F3_entry x 1.075, or 5 if none does
  (the trigger is cancelled at FEAR1's exit close, where the leg is sold anyway). Under close booking
  g_i^TP = g_i(tau_i).
- C5: c_i = (1/n) sum over j of g_i(tau_j), the Rao-Blackwellized mean over the episodes' realized holding times;
  d_i = g_i^TP - c_i; one-sided Student t on d_i. If no trigger fires, d_i = 0 for every i, t = 0 and p = 1.
- S22 (the resting-limit form, actual 3x bars only): g_i^TP is the value when the leg is sold in session k at the
  open or at P (section 4.9), the proceeds held in cash without interest until that session's close, then at the cash
  index to t + 6; tau_i = k; the same C5.
- C5-U (kill K10): c_i^U = (1/5) sum over tau = 1..5 of g_i(tau); d_i^U = g_i^TP - c_i^U.
- C5-T (reported): T* = the integer nearest the mean of tau_j (halves round up); g_i^TP - g_i(T*).

**META1, META2 (value added).**
- w_m = TOM1's d_m for window m at the primary costs; q = the share of evaluation windows the model takes.
- v_m = (1{take_m} - q) w_m, so the sum of v_m = (sum of w over the taken windows) - q (sum of w over all windows):
  the excess over the mean of every same-size random subset, which is exactly 0 under random selection.
- p = P(T_{n-1} >= t_v), the one-sided Student p of t_v = mean(v_m) / (sd(v_m) / sqrt(n)) over the n evaluation
  windows (taken and skipped). This p enters Holm, and t_v is the t of K5 and T3 [review ST-1].
- Reported: the permutation p, (1 + #{subsets with a value added >= the observed}) / (1 + 9,999) over 9,999 random
  same-size subsets of the evaluation windows (seed SEED + 700 + i), which is too small when a null filter selects by
  volatility (in check (i-c)'s world with 94 windows, a filter taking the 30% highest-VIX windows with no skill
  reaches p <= 0.0242 in 5.27% of histories by permutation, 20,000 histories with 999 subsets each, seed SEED + 9602,
  and in 2.35% by Student t, 200,000 histories, seed SEED + 9601; verification V1-1); the Welch t of the mean w over
  taken minus skipped windows; the excess over C1, the mean of 1{take_m} w_m; the mean of (w_m - mu_C) over the taken
  windows; the out-of-fold AUC of p_m against the label.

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
  windows). The family-wise error is at most the largest alpha_k: 0.0354 at 12 episodes, 0.0242 at 94. This level
  is draft A's (D2); draft B's fixed normal level was considered and is not used.
- The Student-t reference is exact only for normal episodes. Under a GJR-GARCH null with t(5) innovations, review
  ST-4 found the Holm step-1 rejection rate about 1.2 times nominal for FEAR-like episodes (0.0048 against 0.0039)
  and about 1.4 times for TOM-like windows (0.0042 against 0.0030), with T3 removing none of it. The level stays
  (D2); check (i-b) of section 13 measures each variant's rate in that world and the rates are reported beside the
  HOLDOUT result (section 19).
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
- **DSR** (T7 on the pooled window) [review ST-3, ST-9]: the deflated Sharpe ratio of each variant's daily
  primary-excess series z (section 7.3) on the common window 2000-01-03..2018-12-31 (pooled: 2000-01-03..2026-11-27,
  T sessions) against sr0 = `multitest.expected_max_sharpe(1 / sqrt(T - 1), 8)`, the expected best per-session
  Sharpe ratio of 8 null rules on T sessions. A wrapper of `multitest.deflated_sharpe` takes sr0 directly, with the
  function's own skewness and kurtosis terms, and IMPL-8 tests it against the formula. The draft's cross-sectional
  form (sr_trials = the 8 per-session Sharpe ratios on 2000-01-03..2018-12-31, frozen in FINALISTS.json) is reported
  only: real effects in a sibling variant raise its benchmark, so it would fail a real effect for reasons unrelated
  to the variant. Non-finalists are never run on HOLDOUT. At DSR >= 0.95 the best of 8 independent null rules passes
  with probability about 0.008 (formula), and a FEAR-like rule that passes T2 passes the DSR condition in about 0.95
  of cases at SR_e 0.5 and 0.999 at 0.7 (seed SEED + 9507; Appendix C).
- **PBO by CSCV** with S = 16 (`multitest.pbo_cscv(M, S=16)`, M = sessions x variants of z), reported only [review
  ST-2]: per family, MAP (MAP1, MAP2) on 1990-01-02..2018-12-31, FEAR (FEAR1, FEAR2) on 1986-01-02..2018-12-31,
  META (META1, META2) on 2000-01-03..2018-12-31, and the whole program (8 variants) on 2000-01-03..2018-12-31; all
  on DEV. Identical columns are merged before CSCV (`pbo_cscv` scores tied columns as overfit, so identical META
  takes would give 1.0); a family left with one column has no PBO. For two near-equivalent variants CSCV is close to a
  coin flip whether or not the effect is real (a mean of 0.545 and P(PBO > 0.5) 0.62 in the reviser's check, seed
  SEED + 9504), so it decides nothing; T8 is reported, not a label condition.
- **Calibrated SPA_c and White's Reality Check.** `fearsignal.spa.spa_calibrated(d, block=21.0, B=999, R=999,
  variance="sb", studentize="fixed", seed=SEED + 400)` with d the sessions x variants matrix of the books' daily
  differences against C1, and seed SEED + 401 against CTRL-LEV. DEV: the 8 variants on the common window
  (reported). HOLDOUT: the finalists on 2019-01-02..2026-11-27 (against C1 it is label condition T9); pooled
  (reported). The plain SPA_c is 2-2.6 times oversized on this project's data, so the calibrated p is the one read
  [THEORY §8.2; spa.py docstring]; its actual level is about 6-7% at a nominal 5%. White's p is the SPA_u p of
  `spa.spa` with the same inputs and B = 9,999. Timing on a synthetic matrix of the same shape (Appendix C): about
  9 minutes per benchmark for the DEV matrix (4,779 x 8) and 5 for a HOLDOUT matrix (1,990 x 5), one process, so
  B = R = 999 is feasible and is not lowered. If the HOLDOUT p against C1 lies in [0.035, 0.07], where its Monte Carlo
  standard error (about 0.007) could decide T9, the test is rerun once at B = 999, R = 4,999 (seed SEED + 1402) and
  that p is the one read [review ST-13].
- **StepM** (`multitest.stepm`, alpha 0.10, block 21, B = 9,999, seed SEED + 450) on the same matrices.
- **Effective number of trials** (`multitest.effective_trials`) on the z matrix: reported. MAP1 and MAP2 share the
  volatility state; FEAR1, FEAR2 and Y1 share the trigger; TOM1, META1 and META2 share the windows.
- **The best of 8 null rules.** E[max z] = 1.459 (THEORY formula 8.1, the approximation `multitest` uses; the exact
  expectation of the largest of 8 independent standard normals is 1.424): an annual Sharpe ratio of 0.254 on 33
  years, 0.271 on 29 and 0.335 on 19 is what the best of 8 useless rules shows on average.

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
| 800 + j | synthetic checks of section 13 (j = 0 null world, 1 regime world, 2 reversion world, 3 turn-of-month world, 4 GJR null world (i-b), 5 META's volatility-selecting null filters (i-c), 6 the GJR HOLDOUT-length histories of (i-b)'s reported rates, their own worlds [verification V1-11], 7 IMPL-3's Y1 size test); in a world of many histories, history h uses `default_rng([SEED + 800 + j, h])`, except that (i-c) draws its histories in blocks (block b of length n uses `default_rng([SEED + 805, n, b])`) and IMPL-3's test uses `default_rng([SEED + 807, b])` for batch b (section 13) |
| 901 | the look-boundary simulation of section 10.6 (run for this merge) |
| 902 | the SPA timing test of section 7.4 (synthetic, run for this merge) |
| 1402 | the HOLDOUT SPA_c rerun at R = 4,999 (section 7.4) |
| 2910 + i | each finalist's calibrated LIVE boundary (section 10.6) |
| 9501..9507 | the reviser's formula and synthetic checks for review round 1 (Appendix C) |
| 9601..9608 | the reviser's synthetic checks for revision round 2 (Appendix C) |

Variant index i: MAP1 = 1, MAP2 = 2, FEAR1 = 3, FEAR2 = 4, Y1 = 5, TOM1 = 6, META1 = 7, META2 = 8. Sensitivities and
the twice and low costs reuse the primary offsets, so a sensitivity's difference is not Monte Carlo noise, and
`excess_stats` uses SEED + 300 + i for every control of variant i (common random numbers) [review IM-28].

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
- Expected HOLDOUT episodes reach 12 for every registered variant (that was criterion (b), section 5.0). The
  probability of at least 12 is 0.945 for the FEAR trigger (18.0 expected; Poisson, and 0.93 of rolling 1,990-session
  DEV windows) and about 1 for TOM1 (94 calendar windows). For the maps it is lower than a Poisson count suggests,
  because entries cluster in volatile years: 0.58 by Poisson and 0.31 of rolling DEV windows for MAP1 (12.4
  expected); 0.76 and 0.645 for MAP2 (14.2) [review ST-11; reviser's DEV counts]. The rolling windows overlap, so
  these shares are rough.
- No always-on map can show superiority on HOLDOUT: its formula t is 0.38-0.47 (section 5.1). Its HOLDOUT read is
  for adoption (section 9.5), the mechanism check and the sign by regime.
- TOM1 at the published size passes the first Holm step with probability 0.13 net of drag, financing and costs (0.33
  before them), and at 42% of it with 0.005 (0.03 before) (section 5.4) [review ST-5, EC-1].
- FEAR1 needs a HOLDOUT SR_e near 0.7 for about even odds: with a Poisson number of episodes, P(T1 and T2) is 0.22
  at SR_e 0.5 and 0.48 at 0.7.
- These are probabilities of T2. T3 and T5 rarely bind once T2 holds (FEAR1: 0.22 at SR_e 0.5 and 0.48 at 0.7 with
  T1-T3 and T5; seed SEED + 9505). T7 and T9 lower P(tested) further; with the DSR deflated against null rules
  (section 7.4), its condition holds in about 0.95 of the cases that pass T2 at SR_e 0.5 [review ST-16].

**Formula values per $10,000 a year at THEORY's priors** (no data; review EC-12; Appendix C):

| Rule and prior | Expected net excess | SD of a year | P(a year > 0) |
|---|---|---|---|
| TOM1, published size, net | +$469 | $787 | 0.72 |
| TOM1, 42% of published, net | +$51 | $787 | 0.53 |
| FEAR1 at SR_e 0.2 (2.27 episodes a year) | +$156 | $518 | 0.62 |
| FEAR1 under THEORY's AR(1) reversion (phi -0.08) at lag 1 | -$40 | $518 | below 0.5 |
| MAP1 at its adoption-table prior (+1.23%/yr) | +$123 | $804 (tracking error) | 0.56 |

At exposure 2 a -10% index day costs $2,000 per $10,000 (against $1,000 at exposure 1), and a -20% day costs $4,000,
the 3x fund losing 60% (arithmetic, not a backtest; the zero floor is section 4.6); the issuer split leaves this
unchanged, since the index exposure is the same.
A single year of the owner's own results can neither confirm nor refute any of these rules.
- The label is read on HOLDOUT episodes, as both drafts do: a pooled label would rest mostly on the DEV sample that
  chose the finalists. The pooled tests are required as well (T7) and reported.
- **Expected outcome, stated now:** "promising" or "failed" for most finalists; the LIVE log (section 10) continues
  the evaluation. This design accepts low power for a low false-positive rate [LEARNED §0, §4 lessons 1, 2].

---

## 8. DEV stage: kill rules and finalists

### 8.1 Before any DEV number (after the freeze)

1. Build these items of section 13 and pass their tests [verification V1-4]:
   - the core D16 names: IMPL-1 (the 1x leg), IMPL-2 (the resets), IMPL-10 (the guarded sensitivity readers) and
     EVAL (IMPL-3) with its equivalence tests (section 4.11);
   - IMPL-4 to IMPL-8 and IMPL-11 to IMPL-13;
   - the stand-alone tests of IMPL-9 (the LIVE rule writer, grader and promotion state) and IMPL-14 (the LIVE rule
     module), on synthetic trees.

   IMPL-9's integration with the LIVE runner (after the LIVE amendments of section 9.1) and IMPL-14's final module
   hash are required before FINALISTS.json is written (sections 8.5, 9.1), not before DEV numbers. `load_underlying`
   must be committed to letf_data.py first (section 3.2).
2. Run `letf_engine.future_perturbation_check` on every registered variant and every control, through the IMPL-12
   wrappers, so that ^GSPC, ^TNX, the VIX and rf are all perturbed [review IM-11]. Any look-ahead is fixed before any
   DEV number is read. A variant that cannot be fixed is dropped and still counts in K.
3. Run the synthetic checks (i), (i-b), (i-c) and (ii)-(iv) of section 13 and meet their requirements; the null
   world (i) is the gate of section 12.2 (D16). A failure of any of them stops the program until the cause is fixed
   and amended, before any DEV number (section 12.2) [verification V1-8].

   3b. The V4 re-check on DEV dates [verification V1-7], with IMPL-6's V4 (section 4.5): SPY against the 1x
   synthetic leg (IMPL-1, c1 by section 3.2), SSO against the 2x synthetic, UPRO and SPXL each against the 3x
   synthetic, each from the first bar `load_bars` returns for the fund to 2018-12-31 (the first dates recorded in
   the data documents: SPY 1993-01-29, SSO 2006-06-21 [ENGINE, smoke test], SPXL 2008-11-05 and UPRO 2009-06-25
   [DATA, underlyings table]; the loader's first bar governs). Pass: slope / L in [0.9, 1.1] and R^2 >= 0.95 for
   every one of the four funds.
   Reported beside them: the RMS daily error, the days with an error above 1% in absolute value and the implied
   carry difference; all are tracking statistics, written to research/fy/results/letf_v4_dev.json. A failure stops
   the program (section 12.2).
4. Measure the costs (section 4.7; D1) and write research/fy/results/letf_cost_snapshots.csv; record the dated
   source of each c1 (section 3.2; D11) in research/fy/results/letf_c1_sources.csv. A raise of the costs is a dated
   amendment written before any DEV number (section 14); it does not stop the program [verification V1-16].
5. Write research/fy/results/letf_registry_header.json {prereg_sha256, commit, letf_data_blob, dev_inputs_sha256,
   engine_version, written_utc} [review IM-9, IM-17]. letf_data_blob is the git blob hash of
   research/fy/code/letf_data.py at `commit`, the version whose loaders the DEV stage uses; the file must have no
   uncommitted change when the header is written [verification V1-9]. dev_inputs_sha256 is the sha256 of
   research/fy/results/letf_dev_inputs.json, which lists, for every loader call of the DEV stage (`load_synth` for SPX
   3.0 and 2.0 and the reported-form keys, the IMPL-1 1x legs, `load_underlying` for every key, `load_bars` for ^GSPC,
   ^TNX and the 1x SPDRs, `load_vix`, `load_rates`, the FRED files), the sha256 of `pandas.util.hash_pandas_object` of
   the returned frame restricted to dates <= 2018-12-31 and sorted by date. data/raw/letf/manifest.json is not used
   for this: every LIVE refresh rewrites it.
6. Before any computation, register each Appendix A variant with `letf_engine.register_trial({timestamp, spec_hash:
   letf_engine.spec_hash({"common": C, "variant": V}), family, variant, window: "DEV", role: "registered", prereg:
   "PREREG_LETF", metrics: {}}, path="research/fy/results/trials_letf.jsonl")`. The K check: over `read_registry`
   of that path, the distinct spec_hash values with role "registered", window "DEV" and prereg "PREREG_LETF" number
   2, 2, 1, 1, 2 for MAP, FEAR, Y, TOM, META. `evaluate_trial` is not used to register, because it computes DEV
   numbers. DEV results are appended later with the same spec_hash and role; sensitivities use role "sensitivity" and
   never count; HOLDOUT results are appended after the read with window "HOLDOUT" and the statistic's window
   2019-01-02..2026-11-27.
   The spec_hash input, exactly [verification round 2]: C is the text of Appendix A's YAML block from its line
   `common:` through the line before `variants:`, and V is the text of the variant's item from its line `  - id: <ID>`
   through the line before the next `  - id:` line (for META2, the line before `sensitivities:`); both are Python
   str decoded from the frozen file's UTF-8 bytes, every line ending in "\n". No YAML parser is used, so the hash
   is the same in any environment; it is the LIVE rule_version (section 10.3).

### 8.2 What is computed on DEV

For every variant, on its DEV window (section 3.1), under the primary convention:
- G, the primary statistic and every control of section 2.3;
- the secondary metrics (section 2.4), the regime tables (section 2.5), twice and low costs;
- the sensitivities S1-S22 (section 11), the reported spray forms (S8) and the quarters for MAP;
- DSR, PBO, SPA_c, StepM, the Holm and BH flags (section 7.4).

**Compute settings (fixed)** [review IM-12]: (1) MAP's circular shifts (K7 and S14) use IMPL-2's vectorized V1 book,
proven equal to EVAL to 1e-10. (2) Under each sensitivity and under the low costs only the primary statistic, its n,
t, p, t_loo and the K3 and K4 signs are computed; C4, the 9,999-draw controls, SPA_c, StepM, PBO, DSR and the
bootstrap intervals are computed for the primary convention only (S14 is itself the C4 sensitivity). (3) The null
world runs the decision chain of section 13 (i) only, in 3 processes. (4) SPA_c stays at B = R = 999.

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
| K4 costs | at twice the costs (section 4.7) the primary DEV estimate is <= 0. MAP: at twice the costs the non-inferiority lower bound (estimate - 1.645 SE_NW) is below -2%/yr. META: at twice the costs the value added (with the primary pipeline's take decisions) is <= 0 [review IM-14] |
| K5 influence | the mean of the statistic without the most influential episode is <= 0. MAP: the smaller of the two per-cycle means (against C1 and C3) without the most influential cycle (section 7.2) |
| K6 regime harm | the calm or the volatile cell has t <= -2.0, counting only cells with at least 6 episodes. MAP: the Newey-West(21) t of excess_stats on the cell's session-level daily differences against C1, sessions in date order, counting only cells with at least 504 sessions at which that difference is nonzero (the map's exposure differs from 1); smaller cells are exempt and reported. MAP1's volatile cell is therefore exempt: it holds exposure 1 there except on the session after each entry [review ST-6]. FEAR1, FEAR2, Y1: the trend cells (above, below the 200-session average) too |
| K7 timing controls | FEAR1, FEAR2, TOM1: the estimate against C3 is <= 0, or the C4 random-placement p is above 0.5. MAP: the circular-shift p is above 0.5 |
| K8 MAP mechanism | next-session realized volatility in the high state is below 1.5 times the calm state's, states read at the previous close |
| K9 META filter | the out-of-fold AUC is <= 0.5, or the take share q is outside [0.1, 0.9] |
| K10 Y1 | the mean of d_i^U against C5-U is <= 0, or FEAR1 is killed |
| K11 FEAR mechanism | the Spearman rank correlation of y_e with the rounded VIX at the trigger close (episodes from 1990) is negative with a one-sided p <= 0.05 (P2 falsified) |

**Why K6 is not a plain sign rule** [A §8.2]. A strict sign rule on DEV would kill true effects too often: for the 28
calm-state FEAR episodes on DEV at a true SR_e of 0.25, P(negative sign) is about 0.09 (formula; draft A's 19
episodes, about 0.14, came from a VIX-hysteresis count). The sign requirement is applied at HOLDOUT
(T5), following LEARNED §4 lesson 14 and THEORY §9.3.

### 8.4 Eligibility and finalists (at most 5)

**Eligible:** alive after section 8.3, and
- EL1 (screen; B's E5) the primary DEV one-sided p is <= 0.10 (MAP is exempt: its route is adoption, section 9.5; for
  META it is the one-sided Student p of t_v, section 7.2);
- EL2 (count) the projected HOLDOUT episode count is at least 12: the DEV rate x 7.9 years (MAP: entries x 7.9 / DEV
  years + 1); META: the out-of-fold take share and skip share, each x 94, are both at least 12.

**Finalists, in this fixed order** (by expected HOLDOUT power and by the program's structure, never by DEV results,
except the one META tie-break: the META slot goes to the eligible META variant with the larger DEV t of v_m, META1 on
a tie; only eligible META variants compete for it [verification V1-12]):
1. slot 1 is reserved for MAP1 if eligible, else MAP2 [B §11.4];
2. then TOM1, FEAR1, Y1 (only if FEAR1 is a finalist), the eligible META variant with the larger DEV t of v_m (META1
   on a tie), FEAR2;
3. any slot left goes to the other MAP variant.

Limits: at most 5 finalists, at most 2 per family, at most 1 META variant. PBO limits nothing (section 7.4; review
ST-2). If no variant is eligible, FINALISTS.json is not written, HOLDOUT stays locked, and no HOLDOUT number of any
kind (V4 included) is computed; the DEV report is the program's result, and any LIVE use needs a new
pre-registration [review IM-4].

### 8.5 FINALISTS.json and HOLDOUT_READ.json

**FINALISTS.json** is written once, after the DEV report and before any HOLDOUT read, at
`research/fy/results/FINALISTS.json`, and is immutable once written [review IM-3, HY-9]. It is written only after the
LIVE amendments of section 9.1 are in place (until then the live runner stops on an existing FINALISTS.json) and after
IMPL-9's integration and IMPL-14's final hash (section 8.1 step 1) [verification V1-4]:

    {"schema": "fy-finalists-1", "prereg_sha256", "engine_version", "commit",
     "dev_inputs_sha256" (section 8.1 step 5), "written_utc",
     "finalists": [{"id", "spec_hash", "family", "route" (superiority, or adoption + superiority),
                    "primary_control", "statistic",
                    "dev": {estimate, t, p, n, holm, bh, dsr, regime_table},
                    "holdout_source" (section 4.5),
                    "meta_model_sha256" (META: the sha256 of each frozen final model file; else null),
                    "dsr_sr_trials" (the 8 DEV per-session Sharpe ratios of the reported cross-sectional DSR),
                    "live_hook": {"module" (a path under research/fy/code; IMPL-14), "function", "sha256", "inputs"}}]}

The guard reads the top-level key "finalists" (a non-empty list). The file's sha256 is recorded in the trial
registry; writing it opens the guard, which logs the read.

**HOLDOUT_READ.json** is written by the read at `research/fy/results/HOLDOUT_READ.json`: {"finalists_sha256",
"read_utc", "results": [{"id", "holdout_passed" (true only for the label "tested"), "label", "read_record":
"research/fy/results/holdout_read_<id>.json", "read_record_sha256"}]}. Its sha256 also goes into the registry and the
HOLDOUT report. A test writes both files in a synthetic tree and checks that the guard accepts FINALISTS.json and
that the LIVE hook selects exactly the rules with holdout_passed true. The LIVE side (fyl_hook.py reading the rules
from FINALISTS.json["finalists"] and holdout_passed, label and read_record from HOLDOUT_READ.json) is part of the LIVE
amendments that section 9.1 makes a precondition of the read.

---
## 9. HOLDOUT: the one read

### 9.1 Before the read

- This file is frozen and its sha256 recorded; the DEV report is written.
- EVAL has passed its equivalence tests (section 4.11) and every finalist its future-perturbation check.
- IMPL-9 is integrated with the LIVE runner and has passed its tests there, and IMPL-14's module is final, with its
  sha256 ready for live_hook (section 8.1 step 1) [verification V1-4].
- FINALISTS.json exists (section 8.5).
- No HOLDOUT number of any rule, fund or index has been computed by this program. Earlier repo studies that touched
  HOLDOUT dates are listed in section 3.4 (among them PR-SPY, PR-T4 and PR-VIX on SPY and VIX tail behaviour), and the
  disclosed console slips of the data build are in section 19 [review HY-5].
- No study code or reviewer has used the live runner's state outputs (u_hist, u_trend200, u_dd252, logs) or its
  messages in this study; IMPL-11's tripwire has not fired [review HY-10].
- LIVE_LETF has been amended (H4, §12.1, §16, §21; and D2 §4.8 where it is cited) after the live-runner build
  finishes (D10), so that: (a) H4 exempts the HOLDOUT read's FINALISTS.json writer (research/fy/code/
  letf_finalists.py); (b) fyl_run.py's stop on an existing FINALISTS.json is replaced by schema validation (section
  8.5) that, on failure, sets rule_status = "FINALISTS.json invalid: no rule applied" and does not stop the run; (c)
  fyl_hook.py takes the rules from FINALISTS.json["finalists"] and holdout_passed, label and read_record from
  HOLDOUT_READ.json, and sizes a rule only when rule_promotion.json says "sized" (section 10.6); (d) the rule writer
  and grader of section 10 are allowed as stated there (H1, H3, §10, §12.1); (e) one am and one pm run have completed
  against a scratch tree that holds a valid FINALISTS.json [review IM-2, IM-3, IM-5, IM-6, IM-7, IM-8]; (f) the
  grader appends each LIVE session's fund bars and T-bill rate to the closed store's daily file (section 10.2), the
  only source of the look procedure's D(s), mu_D, mu_C, C3's e-bar, C5 and w_m [verification V1-10]. This prereg does
  not edit those files; the amendments are an open item of section 13.
- FINALISTS.json is written outside the LIVE run windows (not 07:20-09:30 or 14:45-16:15 ET).

### 9.2 Order [B §12.1]

1. Write FINALISTS.json. This opens the guard, which logs the read.
2. Compute the V4 tracking checks (section 4.5) for every actual fund the finalists use, and write them, before any
   performance number.
3. One continuous run per finalist from its DEV start to 2026-11-27, primary convention, primary data source (D7:
   the actual funds SPY, UPRO and SPXL from 2019-01-02, spliced to the synthetic series with positions carried,
   section 4.5); then the secondary source (the synthetic run with S3's financing); then the synthetic run with the
   primary financing, the sensitivities and the spray forms (all reported).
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
- the pooled DSR on 2000-01-03..2026-11-27 against the null benchmark sr0 = expected_max_sharpe(1 / sqrt(T - 1), 8)
  (T7; section 7.4), and the cross-sectional form with FINALISTS.json's frozen DEV sr_trials (reported);
- every control (section 2.3), the secondary metrics (section 2.4), the regime tables (section 2.5), the 2019-21 and
  2022-26 parts;
- the mechanism checks (T10); for MAP, the adoption test (section 9.5).

Over the finalists: the calibrated SPA_c on HOLDOUT against C1 (T9, with the rerun rule of section 7.4) and against
CTRL-LEV (reported), pooled (reported); StepM.

Reported only: Holm across the finalists alone (m = the number of finalists, less strict than T2); the secondary data
source; the sensitivities that apply (section 11); the spray forms (S8).

**Tracking check of the vehicle** [THEORY A.1; A §9.2]: SPY, SSO, UPRO and SPXL against the 1x, 2x and 3x synthetic
funds on HOLDOUT dates: slope / L in [0.9, 1.1], R^2 >= 0.95, the RMS daily error and the implied carry difference.
These are tracking statistics, not performance. SPY, UPRO and SPXL are the primary source's funds (V4, step 2); SSO
is C2's fund. A failure is reported beside every result, caps labels (T11) and blocks LIVE sizing until it is
explained.

### 9.4 Labels

**"tested"** requires all of T1-T7 and T9-T11; T8 is reported, not a condition [A §9.3; B §12.4; review ST-2]:

| # | Condition |
|---|---|
| T1 | at least 12 independent HOLDOUT episodes wholly inside 2019-01-02..2026-11-27 (MAP: cycles; FEAR1, FEAR2, Y1: trigger episodes; TOM1: windows; META: at least 12 skipped and 12 taken windows) |
| T2 | the HOLDOUT-only primary p, Holm-adjusted over m = 8 with non-finalists at p = 1, is <= alpha_k = P(T_{n-1} >= 2) |
| T3 | the HOLDOUT t is >= 2 without the most influential HOLDOUT episode [PREREG_P §10]. MAP: both per-cycle t-values (against C1 and C3) without the most influential cycle (section 7.2) |
| T4 | the HOLDOUT primary estimate is > 0 at twice the costs. MAP: all four estimates |
| T5 | the sign of the HOLDOUT primary statistic is positive in the calm and in the volatile cell (section 2.5), counting cells with at least 5 HOLDOUT episodes (MAP: at least 252 sessions at which the daily difference against C1 is nonzero); FEAR1, FEAR2 and Y1 also in both trend cells. Smaller cells are exempt and reported |
| T6 | the consistency z is >= -2 |
| T7 | pooled DEV + HOLDOUT: the Holm-adjusted p (m = 8, non-finalists at p = 1) is <= alpha_k; t >= 2 without the most influential pooled episode (MAP as in T3); DSR >= 0.95 against the null benchmark of section 7.4 |
| T8 | reported, not a condition: the family's and the program's DEV PBO (section 7.4) |
| T9 | the calibrated SPA_c over the finalists on HOLDOUT against C1 has p_c_calibrated <= 0.05 (rerun at R = 4,999 when it lies in [0.035, 0.07], section 7.4), and the finalist's own HOLDOUT excess over C1 is > 0 |
| T10 | the mechanism check: MAP, the HOLDOUT high/calm next-session volatility ratio is >= 1.5; FEAR1, FEAR2, the pooled rank correlation of y_e with the VIX at the trigger close is >= 0; META, the HOLDOUT AUC is > 0.5; Y1, TOM1: no separate check |
| T11 | V4 passed for every actual fund used; the primary (actual funds) and secondary (synthetic with S3's financing) HOLDOUT sources agree in the sign of the HOLDOUT primary estimate (D7; a mismatch caps the label at "promising"); no hygiene breach is recorded against the finalist's inputs |

**"promising":** not "tested", but the HOLDOUT primary estimate is > 0 (MAP: all four estimates of section 7.2, as in
T4 [verification V1-6]), its one-sided HOLDOUT p before Holm is <= 0.20 (MAP: p_MAP), and the consistency z is >= -2
[review ST-10]. Without the p condition about half of null finalists
would be "promising" (0.50 in the reviser's check, 0.20 with it; seed SEED + 9502), and each would enter a LIVE stage
and raise its boundary. **"failed":** everything else. A MAP finalist that passes section 9.5 is "promising
(non-inferior)" unless it is "tested".

**Flags, reported with any label:** the 2019-21 and 2022-26 parts have opposite signs; the secondary source alone
would give a different label; FEAR1, FEAR2 and Y1 carry "HOLDOUT partly seen (PR-T4)" (section 3.4).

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
Adoption shows, at 95% one-sided confidence, that the map costs less than 2%/yr; it does not show that the map is
harmless or a gain: a map with a true -1%/yr is adopted with probability about 0.19 (MAP1) or 0.17 (MAP2) [review
ST-15; section 5.1]. It never by itself gives "tested". An adopted map fills informational rows in LIVE and is sized
only after the LIVE promotion of section 10.6. The margin is question 3 of section 18.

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
fund's excess over cash) by state with its standard error and the maximum drawdown (THEORY A.4 (iv)). Also reported
beside each primary result: the S1 (pm decision) result with the count of borderline triggers; for Y1 the
take-profit curve (S19, each level against its own C5), S22 on the actual 3x bars and the within-VIX-tercile C5; the
GJR null world's rejection rate for the finalist's statistic (section 13, check (i-b)).

---

## 10. The LIVE forward log

LIVE_LETF §16 leaves per-rule logs and rule scoring to an amendment that arrives with the first rule. This section is
the specification of that amendment. It changes no forecast column [LIVE §16]. This prereg cannot amend LIVE_LETF by
itself: the LIVE changes it needs (section 9.1) are made after the live-runner build finishes (D10) and are a
precondition of FINALISTS.json (section 8.5) and so of the HOLDOUT read.

### 10.1 Which rules

- Only finalists labeled "tested", "promising" or "promising (non-inferior)" at HOLDOUT get rows (D10). "Failed"
  rules and non-finalists get none. Rules informed by the AI thesis [THESIS] are LIVE-only and are registered in a
  separate addendum, not in this prereg (D10).
- Until FINALISTS.json exists and the HOLDOUT read is done, the LIVE runs keep `rule_status = "no tested rule yet"`
  and blank rule columns [LIVE §16].
- The D2 hook columns fill only for a rule with `holdout_passed: true` (label "tested"), as "rule <id> informational
  (not sized)", then "rule <id> sized" after promotion. Other logged rules appear only in outputs/fy/rules; showing
  them in the hook needs an amendment of D2 §4.8 and LIVE §16 (an open item of section 13).
- **Hook mapping** [review IM-8, EC-9]. One hook row per 3x fund of the implementation (UPRO; with the issuer split
  also SPXL): rule_F = "buy" on a session whose close is an entry, or while the rule's target 3x weight is above 0,
  else "no"; rule_hold = the sessions left to the scheduled exit (MAP: 1); rule_tp = 0.075 for Y1 only, on the raw
  quoted price (tp_px = the raw entry close x 1.075, not moved by distributions inside the window), else empty;
  rule_stop empty. The 1x leg and all weights appear only in outputs/fy/rules/<run_id>.csv, where rule_size gives
  every fund's target value per $10,000: outside windows the 1x rows show the base weights (exposure 1), and "no"
  never means cash.

### 10.2 Files, timing and the record

- **One file per scheduled LIVE run:** `outputs/fy/rules/<run_id>.csv`, with run_id as in LIVE §9.2 (`<T>_am`,
  `<T>_pm`, and a rerun's suffix `_r<n>`; a rerun's rows supersede earlier rows by row_id) [review IM-24].
- **The am run** (before the open of session T) logs the primary-convention decisions made from the close of T - 1,
  to be executed at the close of T.
- **The pm run** (LIVE §5.1: it starts at about close - 67 min, reads quotes at about close - 65 min and lands by
  close - 45 min, for the owner's decision by close - 35 min; on half days the same offsets apply from the 13:00
  close) repeats the primary rows (same inputs; a difference is flagged `am_pm_mismatch`) and adds rows with
  convention `lag0_pm`: decisions from the pm run's quotes (the live proxy of LIVE §4.3 for ^GSPC; the VIX at the
  run's time) for execution at the close of T. They are the LIVE counterpart of S1 and are never used for promotion
  [review HY-8, IM-24].
- **The record** is chosen by LIVE §5.3 (the pm if sealed in time, else the am flagged `fallback_am`). Only record
  rows of convention `lag1` count for promotion.
- **Sealing.** Each file's sha256 goes into the run manifest and ledger before its execution close [LIVE §5.4]. A
  sealed file is never edited; a correction is a new row with `supersedes`; there is no back-fill. A LIVE episode
  counts only if its entry decision was sealed before the entry close.
- **Rule state** [review IM-7]. The rule state is kept in outputs/fy/rules/rule_state.json, seeded from each
  finalist's HOLDOUT run at the close of 2026-11-27 (MAP's state h, the last trigger session, open episodes and lots,
  Y1 triggers, the META final models' sha256) and advanced one session per record run. Inputs per run, read through
  fyl_state.py and logged in live_state_reads.jsonl: ^GSPC closes (the last 1,001 sessions), the VIX (the last 60
  rows), ^TNX (the last 25 rows), rf (the last 10 rows). LIVE §12.1's caps table gains ^GSPC and ^TNX by the LIVE
  amendment.
- **Grading** [review IM-6] writes realized values only to the closed store
  data/raw/letf/live/rules/graded/<run_id>.csv (never committed, never messaged). outputs/fy/rules/graded/<run_id>.csv,
  append-only and keyed by row_id, holds row_id, exit_session, exit_reason, tp_hit, brier_tp and logscore_tp only.
  The realized values are read only by the look procedure of section 10.6. The grader runs inside fyl_resolve.py.
- **Daily bars for the looks** [verification V1-10]. The per-row realized values do not give D(s) for an add entered
  at every LIVE session, so the grader also appends, once per LIVE session after its close, that session's bars to the
  closed store's daily file data/raw/letf/live/rules/graded/daily_bars.csv (append-only, keyed by session; never
  committed, never messaged): the adjusted closes of SPY, UPRO and SPXL (and of the second 1x issuer under the issuer
  split), the 3x funds' opens and highs after the dislocated-print check of section 3.4, and the T-bill rate rf. It
  is the only source from which the look procedure computes D(s), mu_D, mu_C, C3's e-bar, C5 and w_m over the LIVE
  sessions; it is read only at a look (section 10.6, silence between looks).

### 10.3 Rows and columns

One row per (rule, fund) for each logged rule: the 1x and 3x funds of the implementation (SPY and UPRO; with the
issuer split, SPY, the second 1x issuer, UPRO and SPXL, section 6.3), plus one book row per rule (`fund_role =
"book"`), plus the informational spray rows of section 6.3.

| Column | Definition |
|---|---|
| row_id | sha256 of (run_id, rule_id, fund, convention) |
| run_id, run_kind, sealed_utc | as in LIVE §9; am or pm |
| asof_close, decision_session, exec_close | the last close the decision uses; the session at whose close the order would execute |
| convention | `lag1` (primary), `lag0_pm` (S1's counterpart) or, for Y1 only, `lag1_s22` (the resting-limit form S22, logged beside the primary) |
| rule_id, rule_version | the variant id (section 5.6); its spec_hash (`letf_engine.spec_hash` of section 8.1 step 6) |
| prereg_sha256, finalists_sha256, hook_sha256, engine_version | the frozen hashes and versions |
| label | tested, promising, promising (non-inferior), tested-LIVE, sized |
| rule_status | the D2 status string |
| fund, fund_role, underlying, L | ticker; 1x, 3x, cash or book; SPX; leverage |
| state inputs | vix_prev, rv21_prev, ret_prev, sma200_ratio_prev, map_state, trigger, in_window, episode_id, window_exit_session, p_meta (META) |
| action | hold, enter, exit, reset, tp_fill or none |
| e_target, w_target, w_held | the book's target exposure; the fund's target weight; the weight held before the trade |
| target_usd_per_10k, exposure_after | the fund's target value per $10,000 of book; the book's exposure after the trade |
| tp_px, tp_pct | the take-profit trigger price on the 3x fund (the raw entry close x 1.075) and its percent (Y1 only; empty otherwise); under `lag1_s22` the resting limit price |
| stop_px | empty (no stop is registered) |
| horizon_sessions, time_out_session | MAP 1; FEAR1, FEAR2, Y1 the sessions left to the scheduled exit; TOM1, META the sessions left in the window |
| sigma_used, rf, nu_used | the model's inputs (annual) |
| p_tp_m0, p_stop_m0, p_time_m0, e_logg_m0 | model M0 (section 10.4); p_stop = 0; without a take-profit p_tp is empty and p_time = 1 |
| p_tp_m1, p_stop_m1, p_time_m1, e_logg_m1 | model M1 |
| model_version, param_hash, flags, supersedes | `fy-rule-prob-1.0`; the hash of the frozen inputs; row flags; the row_id superseded |

Graded file columns (outputs): row_id, exit_session, exit_reason (tp: sold at the trigger session's close; time;
under `lag1_s22` also tp_gap, a fill at the open), tp_hit, brier_tp, logscore_tp, graded_at. Closed store only:
realized_log_growth (leg and book), realized_excess_vs_C1 (book), e_logg_error.

### 10.4 The probability models (closed form, reproducible)

**M0: GBM on the leg** [A §10.4; B §13.4].
- sigma = sqrt(252 v), v the last value of `letf_engine.ewma_var(r, lam=0.94, min_periods=20)` on the last 1,000 daily
  log returns of the rounded ^GSPC close through the decision point (with the live proxy for the pm convention).
- The leg's annual log drift nu = L (r + p) - ((L - 1) r + c_L) - L^2 sigma^2 / 2, with p = 0.05, r the T-bill rate at
  asof_close and c_L the registered carry; the leg's volatility is |L| sigma.
- Take-profit probability, the limit monitored continuously, a = log(1 + tp_pct), T = h / 252:
  p_tp = Phi((-a + nu T) / (|L| sigma sqrt(T))) + exp(2 nu a / (L sigma)^2) Phi((-a - nu T) / (|L| sigma sqrt(T))),
  which must equal `theory_letf.fp_min_cdf(a, -nu, |L| sigma, T)` to 1e-10 (a test). p_stop = 0; p_time = 1 - p_tp.
- E[min(tau, T)] = the integral from 0 to T of (1 - p_tp(u)) du, by Simpson's rule on 201 points; e_logg = nu E[min] +
  r (T - E[min]) (Wald-exact under the model for a sale at the trigger price). Under close booking the leg is sold at
  the trigger session's close, which differs from this by at most one session's drift per trigger. Without a
  take-profit, e_logg = nu T.
- The book row uses e = sum over funds of w_f L_f and the weighted carry.

**M1: M0 plus a haircut episode drift** [B §13.4]. For an episodic rule the leg's log drift gains 0.42 L delta / h
per session (252 times that per year), with h the episode's summed sessions, L the leg's leverage and delta the
frozen pooled DEV + HOLDOUT mean excess per episode of one added unit of exposure: the mean y_e of FEAR1 (for FEAR1
and Y1) or of FEAR2; the mean y_m of TOM1; for META, the mean of (w_m - max(0, mu_C)) over the taken windows. 0.42 is
THEORY §7.5's post-publication retention, used as a fixed winner's-curse haircut. For MAP, M1 = M0.

The model version is `fy-rule-prob-1.0`. If LIVE_LETF's forecast model `fy-fc-1.0` is later amended to cover a
rule's exit, its probabilities may be added in extra columns and graded too [A §10.4].

### 10.5 Grading

After a row's horizon ends, the resolver fills the graded files from the actual fund bars: adjusted closes, and the
actual opens and highs for the take-profit trigger, after the dislocated-print check of section 3.4 (ENGINE §4.2).
- tp_hit = 1 if the largest of the 3x fund's open, high and close present (section 4.9) reached tp_px in a session of
  the row's horizon (through the scheduled exit session, the horizon of p_tp) [verification V1-19]; the leg exits at
  that session's close (exit_reason `tp`, or `time` when that session is the scheduled exit). Under `lag1_s22` the
  exit is the fill (exit_reason `tp_gap` if at the open).
- brier_tp = (p_tp - tp_hit)^2; logscore_tp = tp_hit log p + (1 - tp_hit) log(1 - p), p clipped to [1e-4, 1 - 1e-4];
  e_logg_error = realized - expected.
- Scores are reported per rule and model. Calibration is shown in deciles once 50 or more rows with a take-profit
  exist.

### 10.6 Promotion to "sized"

The owner's rule [PREREG_P §10]: at least 12 episodes, t >= 2 after correction, t >= 2 without the most influential
episode. Here, on the rule's own LIVE episodes (section 7.1 definitions; record rows, `lag1`), with the b(m_L)
boundaries kept (D10):

| From | To | Condition |
|---|---|---|
| tested | sized | stage 1 below, on the LIVE episodes from the rule's first sealed row |
| promising, promising (non-inferior) | tested-LIVE | stage 1 on the same episodes |
| tested-LIVE | sized | stage 1 again on the episodes after the change only, with its own looks |

**Stage 1.** Looks at 12, 18, 24, 36 and 48 episodes. At a look the rule moves up if the mean of its stage-1
statistic is > 0, t >= b(m_L), and t >= 2 without the most influential episode.

The stage-1 statistic [review ST-8]: for FEAR1, FEAR2 and TOM1, y_e with mu_D or mu_C computed over the LIVE sessions
from the rule's first sealed row to the look; for Y1, d_i with C5 over the LIVE episodes; for MAP (either route), the
per-cycle d_e against C1 and against C3 (e-bar over the LIVE sessions), and both must meet the condition (t_loo as in
section 7.2; the harm stop below uses the t against C1); for META, t_v of v_m over the LIVE windows, with q the LIVE
take share. Every input over the LIVE sessions comes from the closed store's daily file of section 10.2
[verification V1-10]. m_L is the number of rules in the stage when its first rule starts; a rule that enters later
starts a new stage with its own m_L.

b(m_L) is a constant boundary that holds the probability that any of the m_L rules logged in the stage is promoted at
any look, under i.i.d. normal null episodes, at 0.025:

| m_L | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| b (registered) | 2.66 | 3.00 | 3.21 | 3.35 | 3.46 |
| draft A (1,000,000 replications) | 2.65 | 2.99 | 3.20 | 3.34 | 3.46 |
| this merge (400,000 replications, seed SEED + 901) | 2.66 | 3.00 | 3.21 | 3.35 | 3.46 |

The registered value is the larger of the two simulations. For each rule the boundary used is the larger of b(m_L)
and the rule's calibrated boundary [review ST-7; verification V1-5]: the smallest constant boundary at which a null
rule is promoted at any of the stage's looks with probability at most p_m = 1 - 0.975^(1/m_L), the rule's share of
the stage's 0.025 (p_m = 0.0250, 0.0126, 0.0084, 0.0063, 0.0051 for m_L = 1..5).
- The calibration uses the same looks (12, 18, 24, 36 and 48 episodes) and the same conditions as stage 1: at a look,
  mean > 0, t >= b and t_loo >= 2; a path that meets the harm stop (t <= -2.5) at a look cannot be promoted later.
- Its null episodes are drawn i.i.d. with replacement from the rule's own pooled DEV + HOLDOUT values of its stage-1
  statistic, centred at 0: y_e for FEAR1, FEAR2 and TOM1; d_i for Y1; v_m for META. For MAP the cycle pairs (d_e
  against C1, d_e against C3) are resampled jointly, each leg centred at its own mean, and a path is promoted at a
  look only if both legs meet the conditions there (t_loo as in section 7.2; the harm stop uses the t against C1).
- 400,000 replications, seed SEED + 2910 + i. The boundary is computed for the HOLDOUT report and written to
  rule_promotion.json before the rule's first LIVE row.

Why a per-rule share: the registered boundaries hold the stage's 0.025 for normal episodes, and skewed episodes
promote a null rule more often. A calibration at 0.025 for each rule alone (the round-1 wording) gives about 2.79 for
mildly skewed episodes (a reflected gamma with skewness -0.25), below b(m_L) for every m_L >= 2, so it would not bind;
with that shape the registered boundaries promote a null rule 1.25 to 1.49 times as often as p_m, and the p_m
boundaries are 2.79, 3.16, 3.40, 3.55 and 3.67 (400,000 paths per shape, seed SEED + 9608; with skewness -0.5 the
ratios are 1.56 to 2.10). For i.i.d. normal episodes the p_m boundaries are 2.652, 2.998, 3.197, 3.337 and 3.452,
with or without the harm stop (1,000,000 paths, seed SEED + 9606), so for normal episodes the calibration changes
nothing.

At each look the owner's literal rule (t >= 2 and t >= 2 without the most influential episode) is also computed and
reported; promotion needs the boundary (D10). The literal rule at every look would promote a null rule 4.75% of the
time with normal episodes (8.2% with t >= 2 alone; the registered 2.66 holds 2.45%; seed SEED + 9501, 200,000
replications) and about 6% with FEAR-like episodes [review ST-7, EC-10]. At SR_e 0.3 a single rule is promoted by 48
episodes with probability 0.38, at 0.5 with 0.83 [A §10.6]. TOM1 at its net published size (SR_e 0.172) is promoted
by its look at 18 windows with probability about 0.06 (seed SEED + 9506).

- **Harm stop** [LIVE §11.4]: t <= -2.5 at any look; the rule is then logged as a record only and never sized.
  After the look at 48 without promotion the clock ends.
- **The sizing gate** [review IM-5]: the rules' promotion state is outputs/fy/rules/rule_promotion.json, one entry
  per rule (id, spec_hash, rule_version, b, episodes_complete, next_look, status in {informational, tested-LIVE,
  sized, harm_stop, ended}, updated_utc, looks_done). It is the only sizing gate for a rule. FINALISTS.json's
  live_hook carries no sizing function; the rule module's size function (IMPL-14) is called only when
  rule_promotion.json says "sized". The forecast model's outputs/fy/promotion.json plays no part.
- **Silence between looks** [LIVE §11.5]: no code computes, writes or messages a mean, t or any other aggregate of
  LIVE rule results before a look; at a look it appends {look, n, mean, sd, t, t_loo, b, literal_rule, decision,
  row_ids} to `looks_done`.
- **Pace:** TOM1 and META about 12 windows a year; FEAR1, FEAR2, Y1 about 2.3 episodes a year (12 in about five
  years); MAP1 about 1.45 cycles a year (12 in about 8.3 years), MAP2 about 1.67 (7.2 years). The first possible
  look therefore comes about 1 year after a rule's first sealed row for TOM1 and META, 5.3 years for FEAR1, FEAR2
  and Y1 and 8.3 years for MAP1 (7.2 for MAP2), and about twice that on the promising route (section 0, calendar)
  [review EC-2].
- **On promotion to "sized"** the sizing layer of section 6.2 applies; rule_size = the registered weights x e_w per
  $10,000.

---
## 11. Sensitivities (not in K; never used to select or label)

Registered with role "sensitivity"; computed for every variant on DEV and for every finalist on HOLDOUT where they
apply. Twice the costs is not a sensitivity: it is K4 and T4.

| ID | Change | From |
|---|---|---|
| S1 | the pm convention: exec_lag 0; META's features at s (rf at s - 1). Reported beside the primary for FEAR1 and Y1 in every DEV and HOLDOUT table and in FINALISTS.json, with the count of episodes whose trigger move lies within 0.45 points of -2% (41 of 75 on DEV, a count) [review EC-5] | A S1; B secondary convention |
| S2 | low costs (section 4.7) | A S2; B |
| S3 | the rate multiplier 0.75 (L - 1) [DATA R9]: financing 0.75 (L - 1) rf, with c refitted on tracking data through 2018-12-31 only (IMPL-10); A's closed form c' = c + 0.25 (L - 1) x the mean rf over 2009-01-02..2018-12-31 is reported beside the refit; results by rate band | A S3; B R9 |
| S4 | NAV-based carry: c - 0.0025 for the 2x and 3x funds [DATA §5] | A S4 |
| S5 | swap financing [DATA R15]: (L - 1)(DFF - DTB3) added to the daily financing, from FRED DFF and DTB3 through a guarded reader (IMPL-10). S3 and S5 are also reported together (S3+S5, the closest carry model), by rate band [review EC-6] | B FIN (A's constant 0.36% before 2007 is superseded) |
| S6 | Newey-West 63 lags, bootstrap block 63, Newey-West(3) on episodes | A S6; B |
| S7 | TOM1 on all 395 DEV windows, and on the 1990-2005 windows alone | A S7 |
| S8 | the spray forms SPRAY-BROAD and SPRAY-SEC (section 4.4), with the V3 structural check | A S8; B S1, S2 |
| S9 | resets at the close of the last session of each month (THEORY V1's wording) | A S9 |
| S10 | FRED VIXCLS instead of `load_vix()`, rounded the same way | A S10 |
| S11 | Y1 on FEAR1's whole window from 1986-01-02 (75 episodes; the trigger reads ^GSPC's mapped highs before 1993-01-29; close booking) | A S11 (its 1994-07-28 form is dropped: with close booking a missing open no longer matters) |
| S12 | the cash base for FEAR1, FEAR2, TOM1, META1, META2: exposure 0 outside windows, 1 inside (the owner's literal F); not Y1, which needs a 3x leg | A S12 |
| S13 | c1 = 0.25%/yr for the S&P 500 1x leg and every index 1x leg (the Select Sector legs keep c1 = 0) | B (A used 0.20%); kept by D11 |
| S14 | C4 for MAP over every offset (step 1) | A S14 |
| S15 | the NDX vehicle form: the variant's exposure path (from S&P 500 signals) on an NDX V1 book (1x from the NDX total return with c1; 3x `load_synth("NDX", 3)`); NDX dividends are understated before 2004 [DATA R12]. For FEAR1 and Y1 it keeps FEAR1's S&P 500 trigger and episodes and reports the paired per-episode contrast NDX - SPX; on HOLDOUT the secondary is QQQ + TQQQ after V4 [review EC-11] | B (reported form) |
| S16 | cap25: `Book(fund_cap=0.25)` on the single-index book without a split (section 4.4): 25% 1x and 75% cash at exposure 1; 25% 1x, 25% 3x and 50% cash at target 2 [review EC-7] | B cap25; A S8 |
| S17 | own-fund carries: the 3x leg priced at UPRO's and at SPXL's own fitted carry (`load_synth(cost=c_own)`) instead of the pair's | B |
| S18 | `intraday_ruin=False` | B |
| S19 | Y1's take-profit at +5% and at +10%, each against its own C5 (with +7.5%, the take-profit curve d-bar(y) reported beside Y1) [review EC-3]; and THEORY A.9's close-monitored form (the 3x leg sold at the first close at least 7.5% above its entry close) | B; THEORY A.9 |
| S20 | FEAR1 held 3 and 10 sessions | B |
| S21 | Y1's proceeds re-buy the 1x fund at the fill session's close instead of sitting in cash (the book returns to exposure 1; C5 and C5-U built the same way) | B (its Y design); review EC-8 |
| S22 | Y1's resting-limit form, the owner's resting sell order (section 4.9): a fill at the open or at +7.5% during the session, on actual 3x bars only: UPRO on DEV from 2009-06-26 (24 episodes, a count), UPRO and SPXL on HOLDOUT; on synthetic bars only with the label "optimistic". Logged beside the primary in LIVE (`lag1_s22`) | review HY-1; D6 |

Also reported, not sensitivities: quarters as MAP episodes (section 7.1); META on its out-of-fold windows that open
from 2006 (clean months); FEAR1 and FEAR2 by period (1986-2005, 2006-2018, HOLDOUT); the FEAR2 - FEAR1 staging
contrast per episode; Y1 against a C5 built within VIX terciles (section 5.3); META's permutation p and Welch t
(section 7.2).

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
- A synthetic null world (section 13, check (i) or (i-b)) has more than 10 of 200 histories in which some variant
  meets T1, T2, T3 and T7 (a superset of "tested"): the inference is wrong; it is fixed and amended before any DEV
  number [review IM-1, ST-4].
- Check (i-c) fails (META's Student p, section 13): for some length, filter and level, the one-sided 99% lower
  Clopper-Pearson bound of the rejection rate over the check's 200,000 histories exceeds 1.25 times the level. It is
  treated the same way [review ST-1; verification V1-1]. A Student p at its nominal rate fails the whole check with
  probability below 1e-15; a rate of 1.25 times the level fails a comparison with probability 0.010, and a rate of
  1.5 times the level with probability 0.998 or more (rv2_formulas.py, rv2_formulas2.py). The round-1 wording
  ("at most 1.25 times nominal" on 2,000 histories) failed a correct statistic by chance: 82% of 300 simulated gates
  failed somewhere in the verifier's run.
- A failure of check (ii), (iii) or (iv), or of an IMPL test: a bug in EVAL, the statistics or the loaders; it is
  fixed and amended before any DEV number [verification V1-8].
- The V4 re-check on DEV dates (section 8.1 step 3b: SPY, SSO, UPRO and SPXL against the synthetic 1x, 2x and 3x
  funds) gives slope / L outside [0.9, 1.1] or R^2 below 0.95 for any of them: the vehicle model is wrong; stop and
  amend [verification V1-7].

Measured costs above the registered ones do not stop the program: they raise the costs by an amendment before any
DEV number (sections 4.7 and 8.1 step 4) [verification V1-16].

### 12.3 Results that would change what we believe without dropping a family (reported)

- MAP: the realized Kelly exposure by state (does the premium per unit of variance fall in high states?); the
  quarters and the C2 comparison.
- FEAR: the depth contrast and the forced-flow correlation (P1); y_e by period (P3, decay after 2005); the staging
  contrast FEAR2 - FEAR1 (THEORY §3.7 predicts staging helps only when over-bet).
- Y: the take-profit trigger rate on actual 3x bars (UPRO and SPXL) against M0's p_tp at the same volatility (more
  triggers than GBM predicts means reversion; a mapped synthetic high touches a fixed level more often than a traded
  one, so synthetic rates are not read) [review HY-1]; the take-profit curve d-bar(y) for y = 5%, 7.5% and 10% (S19).
- TOM: the window's daily excess against other days by period, beside McConnell-Xu's published comparison.
- Every family: the spray forms (S8); a sign that holds on the single index but not on the baskets narrows what the
  result says about the owner's spray.

---

## 13. Implementation requirements and synthetic checks

For the agents who build the DEV code after the freeze. Every item needs a test in research/fy/code/tests, passed at
the point section 8.1 step 1 states: before any DEV number, except IMPL-9's integration with the LIVE runner and
IMPL-14's final module hash, which are required before FINALISTS.json (IMPL-9 and IMPL-14 pass their stand-alone
tests on synthetic trees before any DEV number) [B §15; verification V1-4]. D16 names IMPL-1, IMPL-2, IMPL-10, EVAL
(IMPL-3) with its equivalence tests and the null world (i) as the registered core.

| # | Requirement | Test |
|---|---|---|
| IMPL-1 | A guarded loader for the 1x leg [review IM-25]: `load_1x(key, c1, start, end)` = `synth_path` applied to `load_underlying(key)` (r_u and its open, high and low ratios xo, xh, xl) with rf and d from `load_synth(key, L_max)`, L = 1, c = c1 (section 3.2); it calls `guard.check_window` on its last date and never imports `underlying_frame` | the daily 1x return equals r_u - c1 d to 1e-12 on DEV; the open, high and low equal ENGINE §4.2's mapping with L = 1; HOLDOUT dates raise HoldoutLocked without FINALISTS.json |
| IMPL-2 | V1 books with resets on a target change and at the first session of each month when e > 1 and no overlay window is open (section 4.2). letf-engine-1.1 brings 'rebalance' sleeves to target only on schedule days, so this needs a Book option (for example `on_change=True`) or a wrapper; also a vectorized V1 book for MAP's circular shifts (section 8.2) | matches an independent vectorized implementation to 1e-10 per session on a synthetic market; a 1x + 3x mix at e = 2 reproduces THEORY's identity cost gap to 1e-6/yr on GBM |
| IMPL-3 | EVAL (section 4.11; Appendix B.1): episodic adds (FEAR1, TOM1, META), per-tranche lots (FEAR2), Y1's close-booked take-profit trigger with its proceeds in cash to the parent's exit (S21: re-bought 1x), and S22's resting-limit form | equals `letf_engine.run` to 1e-10 where the engine can express the book, and an independent implementation to 1e-10 elsewhere (section 4.11). **Y1's size** [verification V1-2], in this world exactly: the index is GBM with sigma 25%/yr, r 3%/yr and a premium of 5%/yr (daily log return N((r + p - sigma^2 / 2) / 252, sigma^2 / 252)); bars by `bars_from_log_close(sigma_d = sigma / sqrt(252), gap_share = 0.2)` (the open is the bridge point at 0.2 of the session, the high the exact Brownian-bridge maximum from the open to the close); d = 1/252 every session and cash grows by 1 + r/252; the 3x bars by ENGINE §4.2 with c3 = 0.017963 and the day's carry (2 r + c3)/252, the high bracketed by the open and the close; the trigger's high = the 3x high ratio minus e, e ~ N(-0.0014, 0.0065) i.i.d. a session (e is review HY-1's UPRO-minus-synthetic high-ratio noise, mean -0.14%, so the trigger reads a synthetic-like high that is 0.14% above the exact bridge high on average, as the DEV synthetic high is above UPRO's), and the trigger reads the largest of the open, that high and the close (section 4.9); the primary costs; each episode buys the 3x leg at a close, triggers at 1.075 times it on sessions 1-4, exits at session 5, with close booking; 4,000 batches of 59 i.i.d. episodes, batch b drawn with `default_rng([SEED + 807, b])`. Pass if (a) the share of batches with t >= 2 of d_i lies in [0.0156, 0.0298] (63 to 119 of 4,000): the reference 0.0227 (400,000 batches, Monte Carlo SE 0.0002, seed SEED + 9603) plus or minus 3 SE of the difference, so a correct EVAL fails with probability 0.0025 (the round-1 band 0.0251 +- 0.005 would fail with 0.135); and (b) the mean of the 4,000 batch means of d_i is within 4 standard errors of 0, the SE taken from the spread of the batch means, which are independent (Wald: the mean is exactly 0 in this world) |
| IMPL-4 | Episode statistics: d_e, D(s), mu_D, mu_C, y_e, g_i(tau), tau_i, g_i^TP = g_i(tau_i), c_i, c_i^U, the C5-T value, w_m, the META v_m and t_v, the most influential drop (MAP's form, section 7.2), quarters; the TOM window list by the schedule rule of section 4.8; vectorized | equal to the EVAL books' log-growth differences to 1e-10; the window list equals one built from the scheduled calendar plus the closures known at the close of the last open session before each entry (section 4.8), and October 2012 enters on 2012-10-31 [review HY-3; verification V1-14] |
| IMPL-5 | Controls C1, C2, CTRL-LEV, C3, C4 (random placement, Appendix B.2; circular shifts, B.3), C4-META, C5, C5-U, C5-T, and C5 within VIX terciles (reported) | on GBM synthetic markets the rule-minus-control mean is 0 within 4 SE (Wald and Jensen nulls); the placement sampler is uniform over non-overlapping placements (a chi-square test on a small case) |
| IMPL-6 | Spliced HOLDOUT markets (D7): synthetic through 2018-12-31 and actual SPY, UPRO and SPXL from 2019-01-02 (UPRO and SPXL in equal halves of the 3x leg), positions carried; the synthetic secondary with S3's financing; per-era leverage (`letf_leverage_changes.csv`) for the spray members' actual funds; V4; the dislocated-print check of section 3.4 [review HY-11] | the splice preserves positions; V4 reproduces LETF_DATA's DEV tracking slopes for UPRO and SSO; a planted high more than 2 points away from 3 x SPY's high ratio does not trigger a take-profit |
| IMPL-7 | The META pipeline: the 10 features (section 5.5; training from February 1990), the purged walk-forward with the 21-session embargo, the META1 and META2 settings, the frozen final models and their sha256 | no training window exits within 21 sessions before a test entry; two runs give identical probabilities; the features use data through s - 1 only (perturbation test through IMPL-12); each feature's input date is no later than its publication-lagged date (DTB3: one business day, so rf at s - 2) [review HY-7]; the first fold trains on 118 windows and the last on 334 |
| IMPL-8 | Inference: MAP's four-p statistic and its t_loo; META's Student p of t_v (the permutation p reported); Holm with non-finalists at p = 1 and per-variant alpha_k; BH; the DSR wrapper with sr0 = `expected_max_sharpe(1 / sqrt(T - 1), 8)` [review ST-3]; PBO with identical columns merged; the calibrated SPA_c at B = R = 999 with the rerun rule; StepM; the consistency z; the non-inferiority z | Holm and BH against hand-computed cases; the DSR wrapper equals the closed form on fixed inputs to 1e-12; the SPA runner reproduces `spa.spa_calibrated` on a fixed seed |
| IMPL-9 | The LIVE rule writer, grader and promotion state (section 10): rule_state.json, rule_promotion.json (with each rule's calibrated boundary, section 10.6), the closed store for realized values and its daily file of fund bars and rf (section 10.2) [verification V1-10], and the look procedure. Stand-alone on synthetic trees before any DEV number; integrated with the LIVE runner's sealing once the LIVE amendments of section 9.1 are in place, and tested there before FINALISTS.json [verification V1-4] | a sealed file is never rewritten; p_tp equals `theory_letf.fp_min_cdf` on fixed inputs to 1e-10; the silence rule holds at 11 complete episodes; no realized value or daily bar reaches outputs/; on synthetic daily files the look procedure's D(s), mu_D, mu_C, C3's e-bar, C5 and w_m equal EVAL's on the same bars to 1e-10; the boundary simulation reproduces section 10.6 within its Monte Carlo error (for normal episodes 2.652, 2.998, 3.197, 3.337, 3.452 at p_m) |
| IMPL-10 | Sensitivity series: S3 (0.75 (L - 1), c refitted on tracking through 2018-12-31), S5 (DFF - DTB3), S10 (FRED VIXCLS), through guarded readers | no session after 2018-12-31 enters the refit; the readers raise HoldoutLocked on HOLDOUT dates without FINALISTS.json |
| IMPL-11 | Hygiene lint and tripwire [review HY-10]. The study modules (EVAL and IMPL-1..10, 12, 13) import from letf_data only the guarded loaders, the pure functions that read no file (`synth_path`, `synth_close_returns`, `accrual`, `rate_for_accrual`, `ratios_from_levels`) and the constants `DEV_END`, `HO_END`, `ACCRUAL_TIMING` and `DAY_BASIS` [verification V1-9]; `master_sessions`, `next_session` and `accrual_master` read a file and are not on the list. An import-graph test fails on any other reference to letf_data, on any reference to the R8 helpers, to pandas or pyarrow reads of data/ or outputs/, or to the live runner's modules. At run time the study entry point makes the R8 helpers raise when called from a study module before FINALISTS.json exists | the import-graph test passes on the study tree and fails on a planted reference (a planted `master_sessions` call among them); the whitelisted functions open no file (checked with file access blocked); the tripwire raises in a synthetic tree |
| IMPL-12 | Signal Market and wrappers [review IM-11]. ^GSPC rounded closes (exact date), ^TNX closes and the VIX (as-of, at most 10 calendar days stale) and rf enter the Market as series, so `Market.perturbed` changes them. EVAL exposes each variant's target and order path as a Strategy wrapper compatible with `as_sleeves` (target = the exposure path; trades = the lot orders), computed only from the Market it is given. For META the wrapper reruns the features, labels, the 19 refits and the decisions on the perturbed Market at each of the 6 default cuts | a planted one-session look-ahead in each of ^GSPC, ^TNX, the VIX and rf is caught |
| IMPL-13 | Spray baskets (S8) [review IM-20]: N members at 1/N, each a V1 mix with its L_max (section 4.4); sector 1x legs = the SPDR's adj_close with c1 = 0; broad 1x legs = IMPL-1; resets at changes of the common exposure and at first sessions; Y1 in a basket uses one close-booked trigger on each member's leveraged leg (2x members included), cancelled at FEAR1's exit | a one-member basket equals the single-index book to 1e-10 |
| IMPL-14 | The LIVE rule module research/fy/code/letf_rules.py (decide_<id>, size_<id>), written and tested stand-alone on synthetic markets before any DEV number, final and hashed before FINALISTS.json; its sha256 is `live_hook.sha256` [review IM-20; verification V1-4] | on a synthetic market decide_<id> equals EVAL's target path session by session; size_<id> refuses unless rule_promotion.json says "sized" |

**Synthetic checks** (window "SYNTH"; `letf_engine.synthetic_market` and `bars_from_log_close`; seeds of section
7.5). In each world history h draws from `default_rng([SEED + 800 + j, h])` (check (i-c) draws blocks of histories,
as stated there), and inside a history every offset of section 7.5 is used unchanged.
- (i) **Null world** (j = 0) [review IM-1, HY-1]. 200 histories. Calendar: the 8,318 DEV session dates (the SPX
  synthetic file's dates through the guarded loader), labeled DEV, then `pandas.bdate_range("2019-01-02",
  periods=1990)`, labeled HOLDOUT. Index: two-state Markov volatility, sigma = 0.12 (calm) or 0.28 (high) a year,
  daily switch probabilities 1/250 (calm to high) and 1/60 (high to calm), starting calm; daily log return (r + 1.5
  sigma^2 - sigma^2 / 2) / 252 + sigma z / sqrt(252), z i.i.d. N(0, 1), r = 0.03. The Kelly exposure is then 1.5 in
  both states, so exposures 1 and 2 have equal expected log growth before costs, and every variant's expected excess
  over its primary control is at most 0. Bars: `letf_engine.bars_from_log_close(sigma_d = sigma / sqrt(252),
  gap_share = 0.2)`, with the 3x high ratio minus e, e ~ N(-0.0014, 0.0065) i.i.d. a session (HY-1's
  UPRO-minus-synthetic noise, as in IMPL-3) [verification V1-2]. Funds: `synth_path` with c1 0.0009, c2 0.015395, c3
  0.017963 and the primary costs. Signals: ^GSPC = the index close; VIX = 100 sigma_state exp(0.10 e_t), e_t i.i.d.
  N(0, 1); rf = r; ^TNX = 4.0 plus a Gaussian random walk with daily sd 0.06 yield points, floored at 0.5. A feature
  with zero training SD is set to 0 (the guard against a division by zero). Per history the decision chain only:
  kills K1-K11 (K0 taken as passed), EL1-EL2, the finalists, then the synthetic HOLDOUT read of the finalists
  (source: the synthetic funds) with T1, T2, T3 and T7. SPA_c, StepM, BH, bootstrap intervals, PBO, sensitivities,
  spray forms and secondary metrics are skipped: none enters a kill, EL1-EL2, the finalists or T1, T2, T3, T7. A
  history counts if any variant meets T1, T2, T3 and T7 (a superset of "tested", so the check is conservative).
  **Requirement: at most 10 of 200 histories count** (share <= 0.05; Monte Carlo SE 0.015). Reported per variant: the
  share of histories in which it is killed, eligible, a finalist and counted. Run in 3 processes.
- (i-b) **GJR null world** (j = 4) [review ST-4]. As (i), but the volatility is GJR-GARCH(1,1) with standardized t(5)
  innovations, alpha 0.02, gamma 0.12, beta 0.90, unconditional volatility 17%, and the premium is 1.5 sigma_t^2 at
  every session, so exposures 1 and 2 have equal expected log growth at every session (a null for MAP too); VIX =
  100 sigma_t exp(0.10 e_t). 200 histories; the same requirement as (i). Also reported: each variant's rejection rate
  at its Holm step-1 level over 2,000 HOLDOUT-length histories, beside the HOLDOUT result (section 19). These are
  worlds of their own (j = 6: history h uses `default_rng([SEED + 806, h])`), not the HOLDOUT parts of the 200
  [verification V1-11].
- (i-c) **META's null filters** (j = 5) [review ST-1; verification V1-1]. The world, exactly: for n = 94 and for
  n = 227 windows, VIX_m = 17 exp(0.35 Z_m) and w_m = (VIX_m / 17) N_m, with Z_m and N_m i.i.d. N(0, 1), so w_m has
  mean 0 and an SD proportional to VIX_m. Four filters act on the same histories: take the k windows with the highest
  VIX, or with the lowest, with k = round(0.3 n) or round(0.5 n) (28 and 47 for n = 94; 68 and 114 for n = 227);
  q = k / n; v_m = (1{take_m} - q) w_m; t_v and its one-sided Student p with n - 1 df as in section 7.2; the levels
  are alpha_k = P(T_{n-1} >= 2) (0.02421 for n = 94, 0.02335 for n = 227) and alpha_k / 8. 200,000 histories per
  length in 20 blocks of 10,000: block b of length n uses `default_rng([SEED + 805, n, b])` and draws Z (10,000 x n),
  then N (10,000 x n). **Requirement**, for each of the 16 comparisons (2 lengths, 4 filters, 2 levels): the one-sided
  99% lower Clopper-Pearson bound of the rejection rate is at most 1.25 times the level, that is, fewer than 6,232
  rejections at alpha_k and 822 at alpha_k / 8 for n = 94, and fewer than 6,014 and 794 for n = 227 (section 12.2).
  The reviser's run of this world (seed SEED + 9601 in place of SEED + 805): Student rates 0.971 to 1.009 times
  alpha_k and 0.823 to 1.012 times alpha_k / 8, every comparison passing (n = 94, 30% highest VIX: 0.02349 and
  0.00249 against 0.02421 and 0.00303). The permutation p's rates are reported, not required: with 999 subsets and
  the 30% highest-VIX filter, 0.0527 and 0.0115 for n = 94 (20,000 histories) and 0.0501 and 0.0076 for n = 227
  (10,000 histories), seed SEED + 9602. The round-1 figures (2,000 histories, seed SEED + 9503: Student 0.0205 and
  0.0015, permutation 0.0435 and 0.0100) are superseded; at alpha_k / 8, 2,000 histories expect about 6 rejections,
  a relative Monte Carlo SE of about 40%.
- (ii) **Regime world** (j = 1) [review IM-13]. 100 histories of 7,307 sessions; the generator of (i) with sigma
  0.1072 (calm) and 0.2364 (high), daily switch probabilities 0.0102 (calm to high) and 0.0131 (high to calm) and a
  constant premium of 5%/yr instead of 1.5 sigma^2: THEORY (5.1)'s setting, whose frictionless value of MAP1's
  excess over C3 is +1.26%/yr at these parameters (the draft's +1.27%/yr). Pass if the mean over histories of MAP1's
  realized annual excess over C3 minus its expectation given each history's own paths (sum over sessions of
  (e_t - c_t) mu_d - (e_t^2 - c_t^2) sigma_t^2 / (2 x 252) minus the session's carries, financing and costs, e_t
  and c_t the rule's and C3's exposures; mu_d = (r + p) / 252 - r d_t with p = 0.05/yr, the index's expected
  arithmetic excess over cash per session (p d_t when d_t = 1/252); a book's carry at exposure x is
  ((1 - w) c1 + w c3) d_t with w = (x - 1) / 2 when x > 1 and x c1 d_t when x <= 1, the financing at r cancelling
  against cash; the costs are each book's realized trading costs) is within 3 x (SD across histories / 10) of 0,
  so a correct EVAL fails with probability
  0.003 (0.048 with the round-1 band of 2 SE) [verification V1-8]. The mean realized excess is reported beside
  +1.26%/yr.
- (iii) **Reversion world** (j = 2). 200 histories of DEV + HOLDOUT length; the generator of (i) plus an AR(1) with
  phi = -0.30 on the six sessions after each -2% close (each session's log return gains -0.30 times the previous
  session's log return demeaned by the session's own drift (r + 1.5 sigma^2 - sigma^2 / 2) / 252; a new -2% close
  restarts the six sessions). Requirement: EVAL's FEAR1, FEAR2 and Y1 statistics equal an independent
  implementation's to 1e-10 in every history. Reported: the share of histories in which FEAR1, its S1 form and Y1
  reach p <= 0.10 on DEV (the planted effect's recovery; at lag 1 FEAR1 misses the first rebound, section 5.2).
- (iv) **Turn-of-month world** (j = 3). 200 histories; the generator of (i) plus a drift of 0.15% a session on the
  4 return sessions of each TOM window. Requirement: EVAL's TOM1 and META statistics equal an independent
  implementation's to 1e-10 in every history. Reported: the mean of TOM1's clean-window t over histories beside its
  formula value at the world's parameters net of drag and costs [review ST-5; verification V1-13]: the planted drift
  is 0.60% a window; the null premium 1.5 sigma^2 offsets the 1 -> 2 step's drag, and financing (0.0135%) and the
  primary costs (0.070%) leave 0.5165% a window; at the world's stationary volatility (16.4%: P(high) = 0.1935) the
  window SD is 2.06%, so SR_e = 0.25 and t = 3.1 on the 155 clean windows before max(0, mu_C) is subtracted, about
  2.9 after it (the reviser's simulation of this world on a weekday calendar: mean t 2.88, SE 0.03, seed
  SEED + 9605).

A failure of any requirement of checks (i) to (iv) stops the program until the cause is fixed and amended, before any
DEV number (section 12.2) [verification V1-8]. The reported values of the checks are never pass conditions.

### Open items

Implementation items that are not part of the frozen design but must be closed at the stated point:

| Item | Closed by | Source |
|---|---|---|
| The LIVE amendments of section 9.1 (LIVE_LETF H1, H3, H4, §10, §12.1, §16, §21; D2 §4.8 where cited; fyl_hook.py; fyl_run.py; the grader's daily file of fund bars and rf in the closed store, section 10.2), made after the live-runner build finishes; this prereg does not edit those files | before FINALISTS.json is written, hence before the HOLDOUT read (until amendment (b) the live runner stops on an existing FINALISTS.json, and IMPL-9's integration needs the amendments) | D10; review IM-2, IM-3, IM-5, IM-6, IM-7, IM-8, EC-9; verification V1-10 |
| IMPL-9's integration with the LIVE runner and its tests there; IMPL-14's final module and sha256 (section 8.1 step 1) | before FINALISTS.json | verification V1-4 |
| `letf_data.load_underlying` committed (today it exists only as an uncommitted change by the live-runner workflow), and letf_data.py's blob hash recorded in letf_registry_header.json (sections 3.2, 8.1 step 5) | before any DEV number | verification V1-9 |
| The cost-measurement session (section 4.7) and c1's dated source (section 3.2) | before any DEV number | D1, D11 |
| IVV, VOO and a fourth S&P 500 1x fund: bars and V4 from inception to 2018-12-31 | before LIVE use, only if the owner confirms a per-ticker cap (section 18, question 1) | D9; review EC-7 |
| The announcement dates of the DEV unscheduled closures (Appendix A), with sources | before any DEV number | review HY-3 |
| IMPL-10's guarded FRED reader (DFF, DTB3, VIXCLS) | before any DEV number | section 3.2 |
| IMPL-11's run-time tripwire, which may touch letf_data.py: built after the live-runner build finishes | before any DEV number | review HY-10; concurrency |
| The owner's answers to section 18 (question 2 before any DEV number if the resting limit must be the rule; question 1 before LIVE use) | as stated | section 18 |
| The AI-thesis rules: a separate LIVE-only addendum, not this prereg | when written | D10 |

---

## 14. Registry, freeze and amendments

- **Before the freeze.** This merged draft was reviewed by a four-skeptic panel and revised in round 1 (2026-12-18)
  with the orchestrator's decisions D1-D16 (section 17), then checked by an independent verifier and revised in round
  2 (2026-12-18; findings V1-1 to V1-19, section 17.3), and passed verification round 2, whose five minor and six
  nit fixes were applied before the freeze (section 16.9). It is frozen by recording its sha256 [task #133]. The
  owner's questions of section 18 do not block the freeze; where an answer would change a rule, the change is a dated
  amendment made before any DEV number (question 2) or before LIVE use (question 1).
- **The frozen hash** [review IM-18]. The freeze writes research/fy/results/PREREG_LETF.sha256 (the sha256 of this
  file's bytes at the freeze commit) and commits it. Amendments are appended below the line "## Amendments (after the
  freeze)", which the first amendment appends directly after the frozen bytes; prereg_sha256 always means the sha256
  of the bytes above that line (so it equals the frozen sha256), and each amendment records the sha256 of the whole
  file after it is appended.
- **After the freeze, before any DEV number:** section 8.1.
- **Trial registry** [review IM-9]. Every computed variant and sensitivity is appended to
  research/fy/results/trials_letf.jsonl (not the shared trials.jsonl) with `register_trial` [ENGINE §9], role
  "registered" (exactly the 8 specs of Appendix A, registered before any computation, section 8.1 step 6) or
  "sensitivity", and prereg "PREREG_LETF". K counts the distinct registered spec hashes only.
- **Outputs** [review IM-19]: research/fy/docs/LETF_DEV_REPORT.md and research/fy/results/letf_dev_results.json;
  research/fy/results/letf_synth_checks.json; research/fy/results/meta1_final.joblib and meta2_final.pt (each with a
  .sha256); research/fy/results/letf_registry_header.json, letf_dev_inputs.json, letf_cost_snapshots.csv and
  letf_c1_sources.csv; FINALISTS.json, HOLDOUT_READ.json and holdout_read_<id>.json; research/fy/docs/
  LETF_HOLDOUT_REPORT.md and research/fy/results/letf_holdout_results.json; outputs/fy/rules/rule_state.json and
  rule_promotion.json.
- **Amendments** are dated, appended to this file, and state whether any real-data result had been seen.
  - Before the HOLDOUT read only bug fixes, the replacement of assumed costs by larger measured ones (D1), the owner's
    answers of section 18 (as stated there) and the LIVE-side items of section 13 are allowed.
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
| FEAR2 | §3.7 (staging) | staging helps only when the full position is over-bet, e > 1.5 p / sigma^2, which holds after 2% falls at the prior | THEORY lists staging as part of no structural rule; it enters as the owner's "spray" read over time (D3; section 18, question 5) with its own test |
| Y | A.9 y | only inside the fear family; time-matched control by permuting realized holding times; no stop | a trigger on the 3x leg's high at +7.5%, sold at that session's close (the owner's resting sell order is S22, tested on actual 3x bars), instead of THEORY's close-monitored +2.5% on the index; THEORY's form is S19 |
| TOM | A.5 F-TOM | the window, 1 -> 2, clean months after 2005 for the test, earlier months reported, 42% expected after publication | the statistic is the add against C1 and random adds (y_m); THEORY's comparison of window days with other days at the same exposure is reported. THEORY's joint estimate with F-REB is impossible while F-REB is unregistered |
| META | none | | THEORY ranks no ML filter. Both drafts registered one; it stays small (2 variants) and counts in K |

### 15.2 Each input against LETF_DATA

| Input | Loader or file | First date on disk | DEV check (this merge) | HOLDOUT source | Status |
|---|---|---|---|---|---|
| SPX 3x synthetic: open, high, low, close, ret, r_u, rf, d | `load_synth("SPX", 3.0)` | 1954-01-04 | 8,318 DEV sessions on its calendar; carry 0.017963 | actual UPRO and SPXL (primary, D7); synthetic with S3's financing (secondary) | feasible |
| SPX 1x leg | IMPL-1: `load_underlying`'s r_u and intraday ratios with `load_synth`'s rf and d | 1954-01-04 | the identity r1 = r_u - c1 d; c1 = SPY's published expense ratio (D11) | actual SPY | needs IMPL-1 and c1's dated source |
| SPX 2x synthetic (C2) | `load_synth("SPX", 2.0)` | 1954-01-04 | carry 0.015395 | SSO (tracking only) | feasible |
| VIX (MAP1, regimes, META, FEAR mechanism) | `load_vix()` | 1990-01-02 | 0 missing DEV sessions after the 10-day as-of join; FRED VIXCLS fills 32 Yahoo gaps [DATA §8] | the same guarded file | feasible |
| ^GSPC close (MAP2, FEAR trigger, trend, pre-1990 regimes, META) | `load_bars("^GSPC")` | 1928-01-12 | 0 missing DEV closes; 8,235 of 8,570 closes from 1985 off the cent grid (hence the rounding rule) | the same | feasible |
| 3x high (Y1's trigger) | `load_synth("SPX", 3.0)` | the open is present on 40.4% of DEV sessions before 1993-01-29 and on 99.9% after; the high and low on every DEV session; the intraday ratios are SPY's from 1993-01-29 and ^GSPC's before (counts, review HY-2, IM-21) | Y1 starts 1993-02-01; close booking (section 4.9) | UPRO and SPXL actual highs, after the dislocated-print check | feasible from 1993 (S11 from 1986; S22 on UPRO's DEV bars from 2009-06-26) |
| T-bill rate | `load_rates()` | 1954-01-04 | DEV entirely FRED DTB3 | FRED DTB3 to 2026-12-14, then ^IRX [DATA §8] | feasible |
| ^TNX close (META feature 9) | `load_bars("^TNX")` | 1962-01-02 | 31 raw DEV gaps from 1990, none after the 10-day as-of join | the same | feasible |
| Calendar (TOM1, META, LIVE) | the SPX synthetic file's dates; `projected_sessions` for LIVE | | 395 DEV windows, 155 clean, 227 out-of-fold from 2000; the schedule rule of section 4.8 moves one DEV window (October 2012) | the same | feasible; the closures' announcement dates are an open item (section 13) |
| ProShares fund assets (FEAR's reported forced-flow check) | data/raw/letf/aum, 24 funds | 2006-06-19 (first) | DEV episodes from 2006 only | the same | feasible as a report; the Direxion funds (SPXL, TECL, SOXL) are not covered [DATA §9] |
| DJI, RUT, MID 3x synthetic; 1x legs (SPRAY-BROAD) | `load_synth(U, 3.0)`, IMPL-1 | DJI 1992-01-02, RUT 1987-09-10, MID 1981-01-02 | the form starts 1992-01-03; ^MID's flat bars end in 1990 [DATA R12] | synthetic primary; DIA/UDOW, IWM/URTY, MDY/UMDD actual secondary (bars from 1998-01-20, 2000-05-26, 1995-05-04 and 2010-02-11) | feasible |
| Nine sector series (SPRAY-SEC) | `load_synth(U, 3.0 or 2.0)` | 1998-12-22 | the form starts 1998-12-23 | synthetic primary | feasible |
| NDX 3x synthetic (S15) | `load_synth("NDX", 3.0)` | 1985-10-01 | dividends understated before 2004 [DATA R12] | QQQ/TQQQ | feasible as a sensitivity |
| FRED DFF, DTB3, VIXCLS (S5, S10) | data/raw/edge/fred | on disk | | | needs IMPL-10's guarded reader |
| Tracking inputs for the S3 refit | UPRO, SPXL, SSO bars | 2009-06-25, 2008-11-05, 2006-06-21 | refit on rows through 2018-12-31 only | | needs IMPL-10 |
| IVV, VOO and a fourth S&P 500 1x fund (LIVE issuer split) | their bars | not on disk | | | fetched, with V4 from inception to 2018-12-31, before LIVE use and only if the owner confirms a per-ticker cap |
| Quoted bid and ask of the traded funds (D1) | read-only quotes, one session, three snapshots | | | | after the freeze, before any DEV number; research/fy/results/letf_cost_snapshots.csv |
| Torch runtime (META2) | /home/user/.venv-torch | | torch 2.15.0+cpu, pandas, pyarrow; no yfinance | | reads only files written by the guarded loaders |
| Engine (EVAL equivalence) | letf-engine-1.1: `Book(exec_lag, fund_cap, schedule)`, `schedule_mask`, `hysteresis`, `ewma_var`, `synthetic_market`, `bars_from_log_close` | | all present | | on-change plus monthly resets need IMPL-2 |

**Conclusion.** Every registered variant can be computed from data on disk. IMPL-1, IMPL-2, IMPL-10 and EVAL with
its equivalence tests must be built first (D16), with IMPL-11..14 (section 13); the costs are measured and c1's source
recorded before any DEV number; IVV, VOO and a fourth 1x fund must be fetched before the issuer split is used. No
family depends on options, option data or the single-stock funds.

---

## 16. Changes from the drafts

### 16.1 What each variant came from

| Here | Draft A | Draft B | Kept from A | Kept from B |
|---|---|---|---|---|
| MAP1 | A1 | D1 | rounded-VIX tie rule; cycles as episodes; non-inferiority adoption route and its probabilities | C3 (Jensen) in the primary; the NW leg of the statistic; quarters reported |
| MAP2 | A2 | D5 (merged) | the RV21 state on the price index from 1928; 1986 start | the second state measurement as a family member |
| FEAR1 | B1 | F3 (after B's redefinition) | the -2% trigger chosen for HOLDOUT count | the IUT with random adds (mu_D); the VIX mechanism kill (P2); trend-cell checks |
| FEAR2 | none | F4, moved to F3's trigger | | staging over time (the owner's "spray" read over time, D3), the only case THEORY says can help |
| Y1 | C1y | Y1 | proceeds in cash to the parent's exit; the leg-level control C5 (exact for exchangeable episodes) and its synthetic size check (now of S22's form) | the 1993-02-01 window (its reason corrected, review HY-2); the trigger-rate check against M0 (actual 3x bars only); S19-S21 |
| TOM1 | D1 | C1 | clean months 2006-2018 for kills and Holm; S7 | the IUT with mu_C |
| META1, META2 | E1, E2 | M1, M2 | the value-added statistic (its permutation p now reported only; the Student p of t_v enters Holm, review ST-1); the 21-session embargo; the 2000-2018 out-of-fold set; the learner settings | features 3, 7, 9, 10; the "beats random adds" and AUC kills; the take-share band |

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
  run (actual tracking; the synthetic carries rest on 2009-18 NAV fits and a rate multiplier, DATA R9; review HY-6;
  D7).
- Labels T1-T11, a superset of draft A's (a)-(f) (T8 reported only since review round 1); the proof that Holm with
  non-finalists at p = 1 is conservative; the reserved slot for the MAP variant; the HOLDOUT order (V4 first); the
  consistency z; SPA_c against CTRL-LEV.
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
| Holm level | P(T_{n-1} >= 2) per variant | fixed 1 - Phi(2) = 0.02275 | A's (D2: the repo's convention, the owner's t >= 2 at the variant's df); B's alternative is deleted |
| Holm m | 7 | 22 | 8 |
| Episode unit of always-on maps | state cycles | calendar quarters | cycles (quarters inside one state spell are not independent); quarters reported |
| MAP's primary | per-cycle t against C1 | max(p_NW, p_Q) against the constant mix | the largest of four p (C1 and C3, cycles and NW(21)) |
| Overlay primary | d_e against C1 | y_e against random adds | y_e = d_e - max(0, mu): both |
| DEV regime rule | kill at t <= -2 in cells with >= 6 episodes | sign positive in both cells (cells < 5 exempt) | A's at DEV (K6); B's sign rule at HOLDOUT (T5, cells >= 5) |
| Y1's proceeds | cash to the parent's exit | re-buy 1x at the fill close | A's (C5 is then exact for exchangeable episodes; the owner's "profit decided from the principal"); B's is S21 |
| Y1's window | 1986 (S11 from 1994-07-28) | 1993-02-01 | B's 1993-02-01 (D6; the reason is that SPY's intraday ratios start 1993-01-29, review HY-2); FEAR1's whole window from 1986 is S11; the 1994-07-28 form is dropped |
| Y1's take-profit booking | at the open or the limit on the synthetic open and high | the same | a trigger on the 3x high, sold at that session's close; the resting limit is S22 on actual 3x bars only (D6 as corrected by review HY-1) |
| Monthly reset | first session (engine) | the month's last session (THEORY) | first session; last session is S9 |
| HOLDOUT data source | synthetic, with a tracking check | actual funds primary | B's (D7): SPY with UPRO and SPXL in equal halves primary; the synthetic run with S3's financing secondary; a sign mismatch caps the label at "promising" |
| META embargo and set | 21 sessions; out-of-fold 2000-2018 | 5 sessions; clean windows | A's; B's clean subset reported |
| Finalists | fixed order; MAP fills the remaining slots | MAP reserved; ranked by DEV p | fixed order with B's reserved MAP slot |
| LIVE promotion | constant look boundaries | Holm-adjusted t >= 2; two stages for non-tested rules | A's boundaries with B's two stages (D10); each rule's boundary is at least its own calibrated value (review ST-7); the owner's literal rule is reported at each look |
| 1x expense | 0.20%/yr assumed | 0.09%/yr (THEORY's model value) | D11: SPY's published expense ratio for the S&P 500 leg; 0.09%/yr for the DJI, RUT and MID sleeves; S13's 0.25%/yr covers A's assumption |
| Costs | G1, G2 assumed | G3, G4 assumed | registered values; measured after the freeze and before any DEV number, and the larger of the two used (D1) |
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
- Review round 1: TOM1's power at the first HOLDOUT Holm step, 0.32 and 0.03 in the draft (before drag and costs;
  0.33 and 0.03 when recomputed at SR_e 0.243 and 0.090), became 0.13 and 0.005 net; META's first fold
  119 and final model 347 windows became 118 and 346 (training from February 1990); the synthetic open's presence
  before 1993 (36.2%) became 40.4% of DEV sessions, with the high and low on all of them; the V2 ceilings 1.78 and
  1.68 became 1.79 and 1.69; FEAR's AR(1) prior of SR_e 0.17 (a lag-0 gross next-day value) became about -0.05 for
  FEAR1 as registered; the literal LIVE rule's null rate 8.3% (t >= 2 alone) became 4.75% with the owner's
  leave-one-out condition; K6's note (19 episodes, 0.14) became 28 episodes and 0.09; P(at least 12 HOLDOUT cycles)
  gained the rolling-window values 0.31 (MAP1) and 0.645 (MAP2).

### 16.7 Review round 1 (2026-12-18), in brief

Four skeptic reports (statistics, hygiene, economics, implementability; 72 findings) and the orchestrator's decisions
D1-D16 were applied. K stays 8 and no variant changed, so no Holm threshold, alpha_k or power table had to be
recomputed for K. The main changes: Y1's take-profit is booked at the close of the session whose 3x high reaches
+7.5% (the resting limit is S22 on actual bars); META's p is the Student p of t_v; the DSR is deflated against null
rules; PBO is reported only; "promising" needs a HOLDOUT p <= 0.20; costs are measured before any DEV number (D1);
c1 is SPY's expense ratio (D11); the HOLDOUT source is the actual funds (D7); the LIVE log admits only "tested" and
"promising" finalists and needs LIVE amendments after the live-runner build (D10); the null world, IMPL-11..14 and
the FINALISTS.json schema are specified. Section 17 lists every disposition.

### 16.8 Verification round 1 (2026-12-18), in brief

An independent verifier checked the round-1 revision and reported 19 findings (1 major, 4 moderate, 6 minor, 8 nits);
revision round 2 applied all of them (section 17.3). K stays 8, and no variant, control, kill rule, label threshold or
Holm level changed. The changes are to the checks that gate the DEV stage, to the order of the steps before it, and to
the LIVE look procedure: check (i-c) is fixed exactly and judged by a 99% lower bound on 200,000 histories (a correct
Student p now fails it with probability below 1e-15, where the round-1 form failed by chance in most runs); IMPL-3's
Y1 size test has a fixed world and a registered reference with a 3-SE band; check (ii)'s band is 3 SE; each rule's
LIVE boundary is calibrated at its share of the stage's 0.025; the grader keeps the daily bars the looks need; the
engine comparison reads filled fund bars; IMPL-9's and IMPL-14's timing and the V4 re-check are steps of section 8.1.

### 16.9 Verification round 2 and the freeze (2026-12-18), in brief

The verifier of round 2 found no blocker or major issue (pass) and listed five minor and six nit issues; the
orchestrator applied all eleven as wording or definitions before the freeze, with no real-data number seen: the
label of HY-1's noise (IMPL-3, check (i)); K6's t for MAP (Newey-West(21) on the cell's daily differences); check
(ii)'s mu_d and carry terms; D1 measures every fund of the 4.7 table (QQQ and TQQQ added) and drops missing, zero or
crossed quotes; the canonical spec_hash input (section 8.1 step 6, exact text, no YAML parser); MAP2's pace (7.2
years); the unrounded Poisson projections; check (iii)'s demeaning and restarts; the issuer split's monthly trim at
e = 1; D5's leftover slot; which quarter absorbs a short one. K stays 8; no variant, control, kill rule, label
threshold, Holm level or registered number changed. An independent check of these edits (diff, substance, the eight
spec hashes) found one wrong rounding in the Poisson row (0.756, not 0.757, at 14.2; lambda 17.95) and a leftover
pre-freeze sentence in the status bullet; both were corrected, with its optional exactness edits to check (ii), the
FEAR value at 18.0 (0.945), section 14's wording and question 4's years, before the hash was recorded.

---

## 17. Review dispositions (2026-12-18)

Review round 1: four skeptic reports (ST statistics and inference, HY look-ahead, hygiene and data, EC economics and
fit to the owner, IM implementability and consistency; 72 findings) and the orchestrator's decisions D1-D16. A
finding was accepted when its evidence held on re-running its computation or checking its quote; blocker and major
findings were accepted unless the evidence was shown to be wrong. K stays 8. "Partly" means the finding's evidence
held but part of its proposed fix conflicts with a decision or was replaced by a fix that meets the same aim.
Verification round 1 then checked the revised draft; its 19 findings (V1-1 to V1-19) were applied in revision round 2
and are listed in section 17.3.

### 17.1 Findings

| ID | Disposition | What changed | Where |
|---|---|---|---|
| ST-1 | accepted | META's p is the one-sided Student p of t_v (n - 1 df); the permutation p and the Welch t are reported; EL1 uses the Student p; null-filter check (i-c) added. The reviser's check (seed SEED + 9503, 2,000 histories) confirmed the excess: a high-VIX null filter reached p <= 0.0242 in 0.0435 of histories by permutation and 0.0205 by Student t. Superseded by verification V1-1 (section 17.3): 0.0527 by permutation (20,000 histories, seed SEED + 9602) and 0.0235 by Student t (200,000 histories, seed SEED + 9601), and (i-c) is now judged by a 99% lower bound | 0, 2.3, 5.5, 7.2, 8.4, 11, 13, App. A |
| ST-2 | accepted | PBO reported only, identical columns merged before CSCV; the 8.4 cap deleted; T8 reported; "tested" = T1-T7 and T9-T11. Reviser's check (seed SEED + 9504): two equivalent real variants give mean PBO 0.545, P(PBO > 0.5) 0.62; identical columns 1.0 | 0, 7.4, 8.4, 9.4, App. A |
| ST-3 | accepted | DSR against sr0 = expected_max_sharpe(1 / sqrt(T - 1), 8) through a wrapper tested in IMPL-8; the cross-sectional form reported. The best of 8 null rules passes with about 0.008 (formula); P(DSR condition given T2) 0.955 at SR_e 0.5 and 0.999 at 0.7 (seed SEED + 9507) | 7.4, 8.5, 9.3, 9.4, 13 |
| ST-4 | partly | GJR null world (i-b) added, with the premium 1.5 sigma_t^2 so that it is a null for MAP too, step-1 rejection rates over 2,000 HOLDOUT-length histories reported, and a disclosure. The change of level to 1 - Phi(2) is not made (D2) | 7.4, 7.5, 9.7, 12.2, 13, 19 |
| ST-5 | accepted | TOM1's power net of drag, financing and costs: SR_e 0.172 and 0.019, first-step power 0.13 and 0.005, DEV t 2.1 and 0.2 (recomputed by formula) | 0, 5.4, 7.6, 13 |
| ST-6 | accepted | MAP's regime cells count only sessions at which the difference against C1 is nonzero; MAP1's volatile cell is exempt | 8.3 K6, 9.4 T5 |
| ST-7 | accepted | each rule's boundary is the larger of the registered value and one calibrated on its own centred pooled episodes (400,000 replications, seed SEED + 2910 + i), written to rule_promotion.json; since verification V1-5 the calibration holds the rule's share p_m = 1 - 0.975^(1/m_L) of the stage's 0.025, with the stage-1 looks and conditions; the literal rule's null rate is 4.75% with normal episodes (seed SEED + 9501) and about 6% with FEAR-like ones | 7.5, 10.6, App. A, App. C |
| ST-8 | accepted | the stage-1 statistic is defined for every family (MAP: both per-cycle legs; META: t_v with the LIVE take share; Y1: C5), and m_L is fixed when a stage starts | 10.6 |
| ST-9 | accepted | resolved by ST-3's benchmark; the cross-sectional form uses the DEV sr_trials frozen in FINALISTS.json; non-finalists are never run on HOLDOUT | 7.4, 8.5, 9.3 |
| ST-10 | accepted | "promising" needs a one-sided HOLDOUT p <= 0.20; the reviser's check (seed SEED + 9502) gives P(promising given a null finalist) 0.50 without it and 0.20 with it | 0, 9.4 |
| ST-11 | accepted | P(at least 12 HOLDOUT episodes): MAP1 0.58 by Poisson and 0.31 in rolling DEV windows; MAP2 0.76 and 0.645; FEAR 0.94 and 0.93 (reviser's DEV counts) | 7.6 |
| ST-12 | accepted | "exact for exchangeable episodes"; the small bias under varying volatility disclosed; C5 within VIX terciles reported; no trigger gives d_i = 0, t = 0, p = 1. Under close booking g_i^TP = g_i(tau_i), so C5 is exact by Wald for exchangeable episodes | 2.3, 5.3, 7.2, 11, 13 |
| ST-13 | accepted | SPA_c rerun once at R = 4,999 (seed SEED + 1402) when its HOLDOUT p lies in [0.035, 0.07] | 7.4, 7.5, 9.4 |
| ST-14 | accepted | META trains from February 1990; folds of 118 to 334 windows; final model on 346 (rechecked on DEV dates) | 3.1, 5.5, 13, App. A, B.5, C |
| ST-15 | accepted | adoption wording: the map costs less than 2%/yr at 95% one-sided confidence; a -1%/yr map is adopted with about 0.19 (MAP1) or 0.17 (MAP2) | 5.1, 9.5, 18 |
| ST-16 | accepted | the pass probabilities are those of T2; with T1-T3 and T5 they are 0.22 and 0.48 at SR_e 0.5 and 0.7 (seed SEED + 9505) | 7.6 |
| ST-17 | accepted | (a) exact E[max z] 1.424 noted; (b) K6's note uses FEAR's 28 calm episodes (0.09); (c) MAP's forms of T3 and T4; (d) October 2012 by the schedule rule (HY-3) | 4.8, 5.4, 7.4, 8.3, 9.4 |
| HY-1 | accepted | Y1's take-profit is booked at the close of the session whose 3x high reaches +7.5% on every source; the resting limit is S22, a test only on actual 3x bars (UPRO on DEV from 2009-06-26, 24 episodes; HOLDOUT) and logged in LIVE; the trigger-rate check uses actual bars only; IMPL-3's noise test and the null world's high noise added. The 1993-02-01 window is kept (D6) with HY-1's corrected reason; FEAR1's 1986 window is S11 | 0, 3.4, 4.8, 4.9, 4.11, 5.3, 5.6, 7.2, 10, 11, 12.3, 13, 15, App. A, B.1, B.4 |
| HY-2 | accepted | the synthetic open is present on 40.4% of DEV sessions before 1993-01-29 (the high and low on all); ^GSPC's opens equal the previous close through 2005; Y1's window reason corrected | 3.1, 3.4, 5.3, 15.2, 16.5, 19 |
| HY-3 | accepted | TOM1 and META enter by the schedule known at the close before the entry; October 2012 enters 2012-10-31 (3 sessions at exposure 2); the DEV closures are listed; the LIVE am run re-reads the calendar | 3.2, 4.8, 5.4, 13, App. A |
| HY-4 | partly | T11's secondary source is the synthetic run with S3's financing, so the sign check does not rest on the known over-charge; S3 is not made the primary series (D12), and a sign mismatch still caps the label (D7) | 3.4, 4.5, 9.2, 9.4 |
| HY-5 | accepted | the HOLDOUT parts renamed; a section 3.4 row on PR-SPY, PR-T4 and PR-VIX; FEAR1, FEAR2 and Y1 carry the flag "HOLDOUT partly seen (PR-T4)"; the 9.1 sentence corrected | 0, 2.5, 3.1, 3.4, 9.1, 9.4, 19 |
| HY-6 | accepted | carry provenance corrected (single-index carries are DEV fits); DISC at the DEV cell prior; DEV-era leverage from universe(asof 2018-12-31), so ENERGY is 3x (DEV fit of ERX) and MATERIALS and STAPLES 2x; label "carries partly fitted in HOLDOUT"; the LIVE-feasible form reported | 3.2, 3.4, 4.4, 16.3, 19 |
| HY-7 | accepted | META's feature 8 is rf at s - 2 (s - 1 under S1); IMPL-7 tests publication lags | 5.5, 13, App. A |
| HY-8 | accepted | S1's look-ahead is about 65 minutes against the LIVE pm inputs; the pm run's timing and half days stated | 4.8, 10.2 |
| HY-9 | partly | its aim (no field changes after the read) is met by IM-3's immutable FINALISTS.json and a separate HOLDOUT_READ.json, instead of one controlled rewrite | 8.5 |
| HY-10 | accepted | IMPL-11 (import-graph lint and run-time tripwire); 9.1 sentence on the live runner's state; tracking-file disclosure | 3.2, 9.1, 13, 19 |
| HY-11 | accepted | dislocated-print check on actual 3x highs (within 2 points of 3 x SPY's high ratio) and IMPL-6's test | 3.4, 4.5, 4.9, 13 |
| HY-12 | accepted | T05 is no longer a reason for a cut; it is cited as context only | 3.3, 5.7 |
| HY-13 | accepted | the VIX back-calculation before 2003-09-22 is disclosed | 19 |
| HY-14 | accepted | the dividend fill's error enters the excess over C1 times (e - 1), 1986-87 only, and results from 1988-01-05 are reported | 3.4 |
| EC-1 | accepted | as ST-5: net SR_e 0.172 and 0.019, power 0.13 and 0.005, DEV screen 0.80 and 0.15 (formula) | 0, 5.4, 7.6 |
| EC-2 | partly | the calendar consequence is stated (first look about 1, 5.3 and 8.3 years; TOM1 promoted by its 18th window with about 0.06 at SR_e 0.172, seed SEED + 9506; owner question 4). Sealing every variant from the freeze and t >= 2 at the first look are not adopted: D10 admits only labeled finalists to the LIVE log and keeps the boundaries | 0, 7.6, 10.6, 18 |
| EC-3 | partly | mechanism (b), volatility clustering, added; the take-profit curve for 5%, 7.5% and 10%, each against its own C5, reported through S19. The ladder as Y1's primary statistic is not adopted (D6 keeps Y1 as merged) | 5.3, 9.7, 11, 12.3, 18 |
| EC-4 | partly | point (3) accepted: "staging entries over time" was not the owner's wording; FEAR2 is now described as the owner's "spray" read over time (D3), and what spray means is owner question 5. Dropping FEAR2, MAP's superiority test or a META variant is not adopted (D3, D4, D5, D14) | 0, 5.0, 5.2, 15.1, 16.1, 18 |
| EC-5 | partly | the prior corrected (THEORY's 0.17 is a lag-0 gross next-day value; FEAR1 as registered gives about -0.05 at lag 1, recomputed by formula); the lag-1 note; S1 reported beside the primary with the borderline count (41 of 75 DEV episodes within 0.45 points of -2%). FEAR1-L0 in FEAR2's slot is not adopted (D3, D14); the OU bound was not reproduced and is not cited | 5.2, 9.7, 11 |
| EC-6 | partly | S3 + S5 reported by rate band. Lowering the primary costs to the measurement is not adopted (D1: measurement can raise the costs, never lower them) | 4.7, 11 |
| EC-7 | accepted | issuer split n1 = ceil((1 - w) / 0.25), n3 = ceil(w / 0.25) at every exposure; S16 described correctly; the S&P 500 vehicle reason; NDX reaches at most 1.75 under a per-ticker cap | 3.3, 4.1, 4.4, 6.3, 11, 18 |
| EC-8 | rejected | D6 keeps the proceeds in cash until FEAR1's exit; the 1x re-buy stays S21 | 11 S21 (described) |
| EC-9 | accepted | 2.2 point 3 rewritten (S12's net SR_e about 0.21 against 0.17, but about 3%/yr forgone); the hook mapping in which "no" never means cash; the LIVE amendment is an open item | 2.2, 10.1, 13 |
| EC-10 | accepted | the literal rule's null rate is 4.75% with the leave-one-out condition and 8.2% without it (seed SEED + 9501) | 10.6, App. C |
| EC-11 | partly | S15 for FEAR1 and Y1 keeps the S&P 500 trigger and reports the paired NDX - SPX contrast, with QQQ + TQQQ as a HOLDOUT secondary. FEAR1-NDX in K is not adopted (D3, D14) | 11 |
| EC-12 | accepted | a formula table per $10,000 a year and the worst-day loss at exposure 2; the section 0 sentence | 0, 7.6 |
| EC-13 | accepted | correlated or same-index sprays are one bet; the broad spray's extra drag; the cap is met by the issuer split | 0, 4.4, 18 |
| IM-1 | accepted | the null world fully specified (generator, calendar, signals, per-history seeds, decision chain only, at most 10 of 200 histories, 3 processes) | 7.5, 12.2, 13 |
| IM-2 | accepted | the LIVE amendments are a precondition of the read, made after the live-runner build (D10); FINALISTS.json is written outside the run windows | 9.1, 13 |
| IM-3 | accepted | FINALISTS.json schema with the guard's key "finalists", immutable; HOLDOUT_READ.json; a test of both | 8.5, 9.1 |
| IM-4 | accepted | with no eligible variant FINALISTS.json is not written and HOLDOUT stays locked (no V4 either) | 8.4 |
| IM-5 | accepted | rule_promotion.json is the only sizing gate; the forecast model's promotion.json plays no part; the D2 citation removed | 9.1, 10.6, 13 |
| IM-6 | accepted | realized values go only to a closed store; outputs hold scores only; LIVE amendment listed | 10.2, 10.3, 10.5, 13 |
| IM-7 | accepted | rule_state.json and its per-run inputs; LIVE §12.1 amendment listed | 10.2 |
| IM-8 | accepted | the hook mapping (rule_F, rule_hold, rule_tp on the raw price) | 10.1 |
| IM-9 | accepted | registration by register_trial before any computation into trials_letf.jsonl; the K check; the header file | 8.1, 14 |
| IM-10 | accepted | engine and independent equivalence lists separated; tests on real DEV dates with NaN opens, a -40% day and rate jumps | 4.11 |
| IM-11 | accepted | IMPL-12 (signal Market and Strategy wrappers); 8.1 step 2 runs through them | 4.11, 8.1, 13 |
| IM-12 | accepted | fixed compute settings for shifts, sensitivities, the null world and SPA_c | 8.2 |
| IM-13 | partly | parameters and pass rules added. (ii) passes on its expectation given each history's paths, with the frictionless +1.26%/yr reported (a fixed band around +1.26%/yr would fail on costs and the one-session delay); (iii) and (iv) pass on equivalence with an independent implementation and report the planted effect's recovery, because the proposed band for (iv) was set before drag and costs (ST-5) and (iii) has no closed-form power at lag 1 | 13 |
| IM-14 | accepted | META's kills include K1 and K4 (the value added at twice the costs) | 5.5, 8.3, App. A |
| IM-15 | accepted | META's take decisions are fixed under costs and sensitivities except S1 and S10, where the refits are rerun | 5.5 |
| IM-16 | accepted | MAP's most influential cycle and t_loo defined | 7.2, 8.3, 9.4 |
| IM-17 | accepted | dev_inputs_sha256 replaces the manifest hash | 8.1, 8.5 |
| IM-18 | accepted | PREREG_LETF.sha256 and the amendments line | 14 |
| IM-19 | accepted | output paths named | 14 |
| IM-20 | accepted | IMPL-13 (spray baskets), IMPL-14 (letf_rules.py), V4's window for LIVE-only funds | 4.5, 13 |
| IM-21 | accepted | counts corrected (open 40.4% and 99.9%; 6,527, 6,800 and 5,037 sessions); the "continuous from 1994-07-28" claim dropped | 3.1, 3.4, 11, 15.2 |
| IM-22 | accepted | B.2's N is the number of sessions of the window | App. B.2 |
| IM-23 | accepted | as EC-10 | 10.6 |
| IM-24 | accepted | the pm run's timing; convention lag0_pm; rerun ids | 10.2, 10.3 |
| IM-25 | accepted | IMPL-1 built from load_underlying and synth_path, never underlying_frame; 3.2 and App. A refer to IMPL-1 | 3.2, 13, App. A |
| IM-26 | accepted | V2 ceilings 1.79 and 1.69 | 4.3 |
| IM-27 | accepted | (a) DEV runs end 2018-12-31 and the HOLDOUT read reruns in one pass with an equality test; (b) V_t includes the 1x units; (c) ^GSPC joined by exact date | 3.1, 3.2, 4.11 |
| IM-28 | accepted | seeds for sensitivities and for controls (common random numbers) | 7.5 |

### 17.2 Decisions D1-D16

| Decision | Applied | Where |
|---|---|---|
| D1 costs | measured in one session after the freeze and before any DEV number (three snapshots of every fund in the 4.7 table: SPY, IVV, QQQ, UPRO, SPXL, SSO, TQQQ and the spray funds; median half-spread + 1 or 3 bp; a missing, zero or crossed quote is dropped and recorded); the primary is the larger of registered and measured; recorded in letf_cost_snapshots.csv | 4.7, 8.1, 12.2, 14, 15.2, 16.5, App. A |
| D2 Holm level | P(T_{n-1} >= 2) per variant; the alternative deleted | 7.4, 16.5, App. A |
| D3 FEAR2 | kept as the owner's "spray" over time | 0, 5.0, 5.2, 15.1, 16.1 |
| D4 META | as merged (with ST-1's p, ST-14's start, IM-14 and IM-15) | 5.5 |
| D5 MAP | as merged: the four-p statistic, cycles as episodes with quarters reported, one reserved finalist slot; the merged draft's leftover-slot clause (8.4 step 3) is kept, so two MAP finalists are possible (9.5) | 5.1, 7.2, 8.4 |
| D6 Y1 | window 1993-02-01, proceeds in cash to FEAR1's exit, S21 the re-buy; the hygiene check showed the fills used mapped opens and highs, so the corrected fill rule (close booking, HY-1) is adopted and the resting limit is S22 | 4.1, 4.9, 5.3, 7.2, 11, App. A, B.1, B.4 |
| D7 HOLDOUT source | actual SPY, UPRO and SPXL primary; the synthetic run secondary (with S3's financing, HY-4); a sign mismatch caps the label at "promising" | 4.5, 9.2, 9.4, 15.2, 16.5, App. A |
| D8 resets | first session of the month; S9 the last session (unchanged) | 4.2, 11, App. A |
| D9 per-fund cap | a LIVE implementation matter only, by the issuer split; the spray forms' HOLDOUT signs reported, not conditions; owner question 1 | 4.4, 6.3, 18, App. A |
| D10 LIVE promotion | the b(m_L) boundaries kept; the owner's literal rule reported at each look; only "tested" and "promising" finalists enter the LIVE log; AI-thesis rules in a separate LIVE-only addendum; the D2 §4.8 and LIVE §16 amendments after the live-runner build (open item) | 0, 9.1, 10.1, 10.6, 13, App. A |
| D11 c1 | SPY's published expense ratio for the S&P 500 leg (dated source before any DEV number); the model value for index legs; S13 at 0.25%/yr | 3.2, 4.4, 4.6, 8.1, 11, 16.5, App. A |
| D12 S3 | refit as registered; the primary series unchanged | 3.4, 11 |
| D13 base exposure | exposure 1 primary, S12 a sensitivity; the two sentences for the owner | 0, 2.2, App. A |
| D14 cut ideas | stay cut; no skeptic showed a strictly better swap within K <= 10 (EC-4, EC-5, EC-11 proposals not adopted) | 5.7, 17.1 |
| D15 LIVE combination | untested, LIVE-only, reported | 6.4, App. A |
| D16 before any DEV number | IMPL-1, IMPL-2, IMPL-10, EVAL with its equivalence tests and the null world, as registered | 8.1, 13, 15.2 |

### 17.3 Verification round 1 (2026-12-18)

An independent verifier re-ran the round-1 numbers and checked the draft against the code; it reported 19 findings.
All were accepted and applied in revision round 2; none was rejected. The reviser's scripts and seeds are in
Appendix C (SEED + 9601 to 9608). No real data was read for this round.

| ID | Severity | Disposition | What changed | Where |
|---|---|---|---|---|
| V1-1 | major | accepted | Check (i-c)'s world fixed exactly (VIX_m = 17 exp(0.35 Z_m), w_m = (VIX_m / 17) N_m, four filters on the same histories, q = k / n, n = 94 and 227, alpha_k = P(T_{n-1} >= 2)); 200,000 histories per length in blocks drawn with default_rng([SEED + 805, n, b]); a comparison fails only if the one-sided 99% lower Clopper-Pearson bound of its rate exceeds 1.25 times the level (the verifier's two alternatives combined). The reviser's run of the world (seed SEED + 9601): Student rates 0.97 to 1.01 times alpha_k and 0.82 to 1.01 times alpha_k / 8, all 16 comparisons pass, P(the gate fails at nominal rates) below 1e-15; permutation rates updated (seed SEED + 9602); 12.2's wording and the quoted rates replaced | 7.2, 7.5, 12.2, 13, 17.1, App. C |
| V1-2 | moderate | accepted | IMPL-3's Y1 size test fixed in every parameter (GBM with sigma 25%, r 3%, premium 5%; gap share 0.2; d = 1/252; c3; the primary costs; the trigger's high = the 3x high ratio minus e, e ~ N(-0.0014, 0.0065)); reference 0.0227 from 400,000 batches (seed SEED + 9603); pass band [0.0156, 0.0298], the reference plus or minus 3 SE (false-fail probability 0.0025, against 0.135 for the round-1 band); a test that the mean of d_i is 0 added; the null world's noise sign fixed the same way; IMPL-3 draws batch b with default_rng([SEED + 807, b]) | 5.3, 7.5, 13 |
| V1-3 | moderate | accepted | The engine comparison reads the Market's own fund bars (fund_path output, missing opens filled with the close); S22's missing-open rule and the trigger's missing-high rule are tested only against the independent implementation, on synth_path-style bars with NaN opens and highs; "S22's form" qualified to bars with an open present; a comment in B.1 | 4.11, B.1 |
| V1-4 | moderate | accepted | Section 8.1 step 1 lists what is needed before any DEV number: D16's core, IMPL-4 to IMPL-8, IMPL-11 to IMPL-13, and the stand-alone tests of IMPL-9 and IMPL-14 on synthetic trees; IMPL-9's LIVE integration and IMPL-14's final hash are required before FINALISTS.json (a 9.1 precondition and an open item); FINALISTS.json also waits for the LIVE amendments, since until then the live runner stops on an existing FINALISTS.json | 8.1, 8.5, 9.1, 13 |
| V1-5 | moderate | accepted | Each rule's calibrated boundary holds p_m = 1 - 0.975^(1/m_L) with the stage-1 looks and conditions (mean > 0, t >= b, t_loo >= 2, the harm stop); MAP's cycle pairs are resampled jointly, each leg centred, both legs required, the harm stop on the t against C1; Y1's d_i and META's v_m are centred. The reviser's check: for normal episodes the p_m boundaries are 2.652, 2.998, 3.197, 3.337, 3.452 with or without the harm stop (1,000,000 paths, seed SEED + 9606); with skewness -0.25 they are 2.79 to 3.67 and the registered b let a null rule through 1.25 to 1.49 times p_m (seed SEED + 9608) | 10.6, 13 (IMPL-9), App. A |
| V1-6 | minor | accepted | "Promising" for MAP needs all four HOLDOUT estimates > 0 (as in T4) and p_MAP <= 0.20 | 0, 9.4, App. A |
| V1-7 | minor | accepted | The V4 re-check on DEV dates is section 8.1 step 3b: SPY, SSO, UPRO and SPXL against the synthetic 1x, 2x and 3x funds from each fund's first bar to 2018-12-31; pass slope / L in [0.9, 1.1] and R^2 >= 0.95; output research/fy/results/letf_v4_dev.json | 8.1, 12.2 |
| V1-8 | minor | accepted | A failure of check (ii), (iii) or (iv), or of an IMPL test, stops the program until fixed and amended; (ii)'s band widened to 3 SE (a correct EVAL fails with probability 0.003, against 0.048 at 2 SE; formula) | 8.1, 12.2, 13 |
| V1-9 | minor | accepted | IMPL-11 whitelists letf_data's pure functions (synth_path, synth_close_returns, accrual, rate_for_accrual, ratios_from_levels) and the constants DEV_END, HO_END, ACCRUAL_TIMING and DAY_BASIS, and names the file-reading helpers that stay excluded (master_sessions, next_session, accrual_master); load_underlying committed is an open item before any DEV number; the header records letf_data.py's git blob hash | 3.2, 8.1, 13 |
| V1-10 | minor | accepted | The grader appends each LIVE session's fund bars and rf to a closed-store daily file, the only source of D(s), mu_D, mu_C, C3's e-bar, C5 and w_m at a look; LIVE amendment (f); IMPL-9's test | 9.1, 10.2, 10.6, 13 |
| V1-11 | minor | accepted | (i-b)'s 2,000 HOLDOUT-length histories are worlds of their own, j = 6 (default_rng([SEED + 806, h])) | 7.5, 13 |
| V1-12 | nit | accepted | Finalists are chosen by structure, except the one META tie-break by DEV t of v_m among eligible META variants (META1 on a tie) | 8.4 |
| V1-13 | nit | accepted | (iv) reports the world's own formula value: 0.5165% a window, SD 2.06%, SR_e 0.25, t 3.1 on 155 clean windows, about 2.9 after max(0, mu_C) (the reviser's simulation: mean t 2.88, seed SEED + 9605) | 13 |
| V1-14 | nit | accepted | "Known at the close of the last open session before s" | 4.8, 13 (IMPL-4), App. A |
| V1-15 | nit | accepted | The October 2012 window sums 4 sessions; y_m subtracts the registered mu_C (l = 5) for every window, and C4 places windows of 5 | 4.8, 7.2, App. A, B.2, B.4 |
| V1-16 | nit | accepted | The measured-costs consequence moved out of 12.2's stop list to 4.7 and 8.1 step 4 (an amendment before any DEV number, not a stop) | 4.7, 8.1, 12.2 |
| V1-17 | nit | accepted | The real-data quote in 4.6 replaced by the identity (a one-session index fall of a third or more wipes a 3x fund) and LETF_DATA's statement that no index or sector series is wiped on DEV | 4.6 |
| V1-18 | nit | accepted | MAP1 passes above +0.17%/yr (1.645 x 1.32% - 2% = +0.171%/yr); the pass probabilities 0.789, 0.448, 0.050 and 0.187 at -1%/yr were rechecked by formula and are unchanged | 5.1 |
| V1-19 | nit | accepted | 10.5's tp_hit uses 4.9's wording: the largest of the open, high and close present | 10.5 |

---

## 18. Questions for the owner

1. **The 25% cap.** Is it per fund or per index, and are broad index funds (SPY, IVV, VOO) exempt? If it is per
   fund, holding the S&P 500 at 1x takes four different S&P 500 funds and the 2x step takes two 1x and two 3x funds;
   the Nasdaq-100 can then reach only about 1.75x.
2. **Selling at +7.5%.** Is it acceptable that the take-profit sells at the close of the first day the 3x fund trades
   7.5% above the buy price? Your resting sell order is tested beside it on real fund prices from 2009. If the
   resting order must be the rule, it can only be tested on real fund prices (24 past episodes), and that change has
   to be made before any results are computed.
3. **The 2%/yr margin.** A volatility map is adopted if it costs less than 2%/yr; one that truly loses 1%/yr would be
   adopted about 1 time in 5. Is that margin acceptable?
4. **Time.** No rule can be sized before its 12th live episode: about 1 year for the turn of the month, about 5 years
   for the buy-after-a-selloff rules, about 7 to 8 years for the volatility maps. In the next 12-18 months the output is
   labels, the take-profit curve and graded live predictions. Is that acceptable?
5. **"Spray".** Does it mean (a) splitting one buy across several leveraged index funds, (b) buying in steps over
   several days, or (c) taking profits at several price levels? The design tests (b), reports (a), and reports (c)
   as a curve.

---

## 19. Threats to validity and disclosures

- **Partly seen HOLDOUT.** Earlier repo studies looked at 2022-26 (single-stock funds, options, model 1) [LEARNED
  §1.9], and the edge program studied SPY drop frequencies after sell-off days and VIX/VIX3M on origins from 2012
  through 2026 (PR-SPY, PR-T4, PR-VIX) [LEARNED §1.6], the FEAR family's own domain inside both HOLDOUT parts. No
  threshold here was set from those studies. FEAR1, FEAR2 and Y1 carry the flag "HOLDOUT partly seen (PR-T4)"; the
  2022-26 part is reported separately and flagged when its sign differs [review HY-5].
- **Published effects.** TOM's DEV months before 2006 lie inside the published sample, so its kills and Holm entry
  use clean months; 42% of the published size is expected [THEORY A.5]. The Moreira-Muir sample overlaps MAP's DEV
  window, so MAP's DEV result is not independent of the paper that suggested it.
- **Repo priors.** No entry signal has survived a locked read here, exits alone added no edge, and every ML model of
  the levered study failed [LEARNED §0, §1.9, §4 lessons 1, 2, 5]. The low power of section 7.6 is the honest
  consequence.
- **Assumptions:** the 5% premium (formulas, V2, the LIVE models only); the registered costs, which measurement can
  only raise (D1); c1 = SPY's published expense ratio for the S&P 500 leg (sourced before any DEV number) and
  THEORY's model value 0.09%/yr for the DJI, RUT and MID sleeves (S13 at 0.25%); the sector funds' 20 bp cost.
- **Synthetic vehicle.** Single-index carries are fitted on DEV tracking (2009-18 NAV fits shrunk toward a DEV cell
  median; the shrinkage scale includes full-sample fits of funds without DEV history, at most 0.05%/yr on the SPX
  3x), and the primary financing uses the full L - 1 multiplier against about 0.70 (L - 1) measured on issuer NAV
  (S3, and T11's secondary source); the swap spread is not in the primary series (S5); close-based carry runs above
  NAV-based carry (S4); the dividend fill before 1988 is a constant [DATA R4, R9, R13; review HY-6]. Actual funds are
  the primary HOLDOUT source because they track for real (D7). SPRAY-SEC's MATERIALS and STAPLES carries rest on
  2019-26 tracking ("carries partly fitted in HOLDOUT").
- **Intraday fields.** Index opens carry no information before 2006 (^GSPC's open equals the previous close on most
  sessions through 2005 [DATA §7]); the synthetic takes its intraday ratios from SPY from 1993-01-29 and maps them onto
  the total-return close path, so its open and high are not 3x prints. Y1's take-profit is booked at the trigger
  session's close, so their error cannot become a gain; Y1 starts in 1993 and S11 shows FEAR1's whole window; the
  resting-limit form (S22) is tested only on actual 3x bars [review HY-1, HY-2].
- **The VIX settles at 4:15 pm,** after the equity close [THEORY A.4 (vi)]; only lag 1 is tradeable on it, and the
  same-close version is S1 with its look-ahead disclosed (about 65 minutes against the LIVE pm inputs).
- **The VIX before 2003-09-22** is CBOE's back-calculation of the 2003 method from same-day SPX option prices; S10
  (FRED VIXCLS) uses the same series [review HY-13].
- **The Student-t reference** rejects about 1.2 (FEAR-like) to 1.4 (TOM-like) times its nominal rate at the Holm
  step-1 level under a GJR-GARCH null with t(5) innovations [review ST-4]. The level is kept (D2); check (i-b)
  measures each finalist's rate and it is reported beside the HOLDOUT result.
- **Y1's control** is exact for exchangeable episodes; when episode volatility varies, as at DEV triggers, it favours
  the take-profit by about 0.01-0.02 of a per-episode standard deviation [review ST-12]; the within-tercile C5 is
  reported.
- **Hygiene slips of the data build,** console only, neither saved nor used [DATA §14]: LIVE-window ProShares NAVs
  printed by a probe; SMH, SOXX, ^SOX, SOXL and NVDA closes for 2026-11-16..27 printed during a QA check. None is an
  input of the 8 variants.
- **Files read during design that reach into HOLDOUT** [review HY-10]: letf_tracking.csv and letf_tracking_nav.csv
  carry tracking RMS and fits through HO_END (DATA R4); they hold no returns (DATA R6). The live runner's daily state
  (u_hist, u_trend200, u_dd252) summarises HOLDOUT dates; no study code or reviewer uses it, and IMPL-11 enforces
  that.
- **This merge's and this revision's real-data work** was limited to the DEV-date checks of section 1 and Appendix C:
  counts of sessions, state changes, trigger days, episodes, windows and folds, and the presence of fields. The regime
  counts of FEAR episodes are counts of trigger days by state, not performance.
- **Selection of the 8 from the drafts' 29 ideas** was made on mechanisms, formula power and expected HOLDOUT
  counts, without any DEV performance number. The cut ideas would need amendments that raise K.
- **The owner's vehicles left out of K:** sector and single-stock leveraged funds. Spray enters as reported forms and
  as the LIVE issuer split, which narrows what the program can conclude about spraying (owner question 5).
- **Not modelled:** whole-share rounding at $10,000; intraday liquidity of the sector funds.

---
## Appendix A. The registry (machine-readable; exactly these 8 specs are registered)

```yaml
prereg: PREREG_LETF (merged from drafts A and B; review round 1 and verification rounds 1 and 2 of 2026-12-18, decisions D1-D16); FROZEN 2026-12-18
seed: 20261218
K: 8
families: {MAP: 2, FEAR: 2, Y: 1, TOM: 1, META: 2}
common:
  book: SPX
  vehicle: {legs: {U1: {L: 1, c: "c1 = SPY's published expense ratio (0.000945 expected), dated source in research/fy/results/letf_c1_sources.csv (D11)",
                        source: "IMPL-1 load_1x('SPX', c1): load_underlying('SPX') r_u and intraday ratios with rf and d of load_synth('SPX', 3.0)"},
                   UL: {L: 3, c: 0.017963, source: "load_synth('SPX', 3.0)"}},
            weights: "e <= 1: U1 = e, cash = 1 - e; 1 < e <= 3: UL = (e - 1)/2, U1 = 1 - UL"}
  base_exposure: 1                 # D13; the cash base (exposure 0 outside windows) is S12
  convention: {primary: "decide at close t, trade at close t+1 (exec_lag 1)", sensitivity_S1: "exec_lag 0", live_counterpart_of_S1: lag0_pm}
  calendar_entry_rule:             # TOM1, META (section 4.8); no execution lag
    rule: scheduled_as_of_prior_session
    entry: "month m's second-to-last session on the NYSE schedule known at the close of the last open session before it; if it turns out closed, the next open session"
    exit: "the close of month m+1's third session, counted on realized sessions"
    dev_unscheduled_closures: [1994-04-27, 2001-09-11, 2001-09-12, 2001-09-13, 2001-09-14, 2004-06-11, 2007-01-02, 2012-10-29, 2012-10-30, 2018-12-05]
    dev_windows_moved: {2012-10: "enters 2012-10-31 (realized calendar: 2012-10-26); sums 4 sessions; y_m still subtracts mu_C with l = 5"}
  costs_per_side:
    registered: {G1_broad_1x: 0.0002, G2_broad_lev: 0.0005, G3_sector_1x: 0.0005, G4_sector_lev: 0.0020}
    measured: "D1: after the freeze, before any DEV number; one session, read-only bid and ask of every fund of the 4.7 table at about 10:30, 12:30 and 14:30 ET; half-spread (ask - bid)/(2 mid); group value = median + slippage (G1, G2: 0.0001; G3, G4: 0.0003); research/fy/results/letf_cost_snapshots.csv"
    primary: "per group, the larger of registered and measured"
    twice: "2 x primary (K4, T4): {G1: 0.0004, G2: 0.0010, G3: 0.0010, G4: 0.0040} unless D1 raises the primary"
    low_S2: {G1: 0.0001, G2: 0.0002, G3: 0.0002, G4: 0.0005}
  resets: {on_target_change: true, monthly: first_session_when_e_gt_1_and_no_window_open, inside_overlay_windows: false, sensitivity_S9: last_session_of_month}
  tie_rule: {round_signal_inputs_decimals: 2, hysteresis_tie: unchanged, le_trigger_includes_equality: true}
  accrual: fwd_act360
  engine: {version: letf-engine-1.1, intraday_carry: true, intraday_ruin: true}
  holdout_source: {primary: "actual funds from 2019-01-02 (D7): SPY adj_close for the 1x leg, UPRO and SPXL in equal halves for the 3x leg, spliced to the synthetic series with positions carried, after V4",
                   secondary: "synthetic with S3's financing (T11: a sign mismatch with the primary caps the label at promising)",
                   reported: "synthetic with the primary financing; UPRO alone; SPXL alone"}
  holm: {m: 8, alpha_k: "P(T_{n_k - 1} >= 2), n_k = the variant's episodes in the window read (D2)", non_finalists_p: 1}
  labels: {tested: "T1-T7 and T9-T11 (T8 reported)", promising: "HOLDOUT estimate > 0 (MAP: all four estimates), one-sided HOLDOUT p <= 0.20 (MAP: p_MAP), consistency z >= -2"}
  live: {rows_for: [tested, promising, "promising (non-inferior)"], b_mL: [2.66, 3.00, 3.21, 3.35, 3.46],
         b_rule: "max(b(m_L), the boundary holding p_m = 1 - 0.975^(1/m_L) for the rule alone, with the stage-1 looks and conditions, on its pooled DEV + HOLDOUT stage-1 values centred (MAP: cycle pairs jointly, each leg centred), 400,000 replications, seed SEED+2910+i)",
         sizing_gate: outputs/fy/rules/rule_promotion.json, literal_rule: "reported at every look (D10)",
         per_fund_cap: "LIVE only (D9): issuer split n1 = ceil((1 - w)/0.25), n3 = ceil(w/0.25)",
         combination: "untested, LIVE-only (D15)", ai_thesis_rules: "a separate LIVE-only addendum (D10)"}
variants:
  - id: MAP1
    family: MAP
    drafts: {A: A1, B: D1}
    state: {input: "round(load_vix().vix, 2), as-of joined, <= 10 days stale",
            high_if: "v > 20.74", calm_if: "v < 17.40", else: unchanged, start: 1990-01-02, init: calm}
    exposure: {calm: 2, high: 1}
    window: [1990-01-02, 2018-12-31]
    episode: cycle
    primary: {stat: "max of 4 one-sided p: cycle t vs C1, cycle t vs C3, NW21 t vs C1, NW21 t vs C3", alpha_df: "cycles - 1",
              t_loo: "the smaller of the per-cycle t vs C1 and vs C3 without the cycle with the largest d_e vs C1"}
    route: [adoption_noninferiority_pooled_margin_0.02, superiority]
    kills: [K0, K1, K2, K3, K4_noninferiority_bound_at_twice_costs, K5_smaller_per_cycle_mean, K6_cells_with_504_nonzero_sessions, K7_circular_shift, K8_vol_ratio_1.5]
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
    kills: [K0, K1, K2, K3, K4_noninferiority_bound_at_twice_costs, K5_smaller_per_cycle_mean, K6_cells_with_504_nonzero_sessions, K7_circular_shift, K8_vol_ratio_1.5]
  - id: FEAR1
    family: FEAR
    drafts: {A: B1, B: F3}
    trigger: "round(C_t, 2) / round(C_{t-1}, 2) - 1 <= -0.02 (^GSPC)"
    episode_start: "trigger day with no trigger day in t-20..t-1"
    add: {from_e: 1, to_e: 2, entry: "close t+1", exit: "close t+6", exit_rule: time_only}
    window: [1986-01-02, 2018-12-31]
    statistic: {y_e: "d_e - max(0, mu_D)", sessions_summed: 6}
    reported_beside: "S1 with the count of trigger moves within 0.45 points of -2%"
    kills: [K0, K1, K2, K3, K4, K5, K6_with_trend_cells, K7_C3_and_random_placement, K11_vix_rank]
  - id: FEAR2
    family: FEAR
    drafts: {A: null, B: "F4 on F3's trigger"}
    reading: "the owner's spray read as spreading the entry over time (D3)"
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
    take_profit: {leg: 3x, trigger: "3x entry close * 1.075", active_from: "the session after the entry",
                  touch: "the largest of the 3x open, high and close present that session (actual bars: after the dislocated-print check)",
                  booking: "the whole leg sold at the close of the first session that touches, at the leg's per-side cost (D6 as corrected by review HY-1)",
                  cancel: "FEAR1's scheduled exit close",
                  proceeds: "cash from that close until FEAR1's scheduled exit close, where the book returns to exposure 1"}
    resting_limit_S22: {fill: "open if open >= trigger, else the trigger if high >= trigger; no interest to that close; a missing open counts as the previous close",
                        data: "actual 3x bars only: UPRO on DEV from 2009-06-26 (24 episodes), UPRO and SPXL on HOLDOUT; on synthetic bars only as 'optimistic'"}
    stop: none
    window: [1993-02-01, 2018-12-31]
    statistic: {d_i: "g_i(tau_i) - (1/n) sum_j g_i(tau_j)", tau_i: "the first session k = 1..4 that touches, else 5", control: C5, no_trigger: "t = 0, p = 1"}
    kills: [K0, K1, K2, K3, K4, K5, K6_with_trend_cells, K10_C5U_and_parent]
  - id: TOM1
    family: TOM
    drafts: {A: D1, B: C1}
    window_rule: {entry: "close of month m's second-to-last session (common.calendar_entry_rule)", exit: "close of month m+1's third session", e: 2}
    windows_for_kills_and_holm: "open and close inside 2006-01-03..2018-12-31 (155)"
    statistic: {y_m: "d_m - max(0, mu_C)", sessions_summed: 5}
    kills: [K0, K1, K2, K3, K4, K5, K6, K7_C3_and_random_placement]
  - id: META1
    family: META
    drafts: {A: E1, B: M1}
    base: TOM1
    features: [vix, vix_log_5, vix_log_mtd, rv21, sma200_gap, spx_log_mtd, spx_log_5, rf, tnx_change_mtd, quarter_end]
    features_at: "close of s-1, rf at s-2 (S1: s, rf at s-1)"
    standardize: "train mean and sd (ddof 0) per refit; a feature with training sd 0 is set to 0"
    label: "w_m > 0"
    walk_forward: {test_years: [2000, 2018], train_from: 1990-02, purge_embargo_sessions: 21, oof_windows: 227, train_first_refit: 118, train_last_refit: 334}
    model: "HistGradientBoostingClassifier(loss='log_loss', learning_rate=0.05, max_iter=200, max_depth=3,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=SEED+600)"
    decision: "take if p >= 0.5"
    final_model: "trained on the 346 windows from 1990-02 with exit <= 2018-12-31; frozen; sha256 in FINALISTS.json"
    statistic: {v_m: "(1{take} - q) w_m", p: "one-sided Student p of t_v, n - 1 df (enters Holm)",
                reported: "permutation p over 9,999 same-size subsets (seed SEED+700+i); Welch t"}
    kills: [K0, K1, K2_12_skipped_and_taken, K3_value_added_and_vs_C1_and_vs_muC, K4_value_added_at_twice_costs, K5, K6, K9_auc_and_take_share]
  - id: META2
    family: META
    drafts: {A: E2, B: M2}
    as: META1
    model: "Linear(10,16)-ReLU-Dropout(0.2)-Linear(16,16)-ReLU-Dropout(0.2)-Linear(16,1); BCEWithLogitsLoss;
            Adam(lr=1e-3, weight_decay=1e-3); 300 full-batch epochs; float32 CPU; 1 thread; deterministic;
            seeds SEED+500..SEED+504; p = mean of 5 sigmoids (eval mode)"
sensitivities: [S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S12, S13, S14, S15, S16, S17, S18, S19, S20, S21, S22]
reported_forms: [SPRAY-BROAD, SPRAY-SEC, cap25, quarters_MAP, META_clean_windows, FEAR_by_period, FEAR2_minus_FEAR1,
                 Y1_C5_within_VIX_terciles, META_permutation_p, META_welch_t]
```

## Appendix B. Algorithms

### B.1 EVAL (one session)

```
inputs per session t: F1[t] (1x close); O3[t], H3[t], F3[t] (3x open, high, close; on actual bars the high after the
  dislocated-print check of section 3.4); G[t] (cash index);
  orders[t]: the rule's scheduled actions for this close, already lagged by the convention:
             lot entries (lot_id, weight w of the pre-trade book moved from 1x to 3x),
             lot exits (lot_id), MAP target changes, monthly reset flag (first session of the month)
state: per lot u3[lot]; base 1x units u1; cash C; take-profit triggers P[lot] (Y1 only); pending = 0

# 1. intraday resting limit (S22 only, actual 3x bars; the primary Y1 has no intraday step)
#    (the branches for a missing open or high are tested against the independent implementation only; in the engine
#    comparison EVAL reads fund_path's bars, where every bar has an open and a high: section 4.11, verification V1-3)
for each lot with a resting limit P and u3[lot] > 0 (sessions after the entry, through the parent's exit session):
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
Y1 trigger (primary, close booking): for each lot with a trigger P and u3[lot] > 0, on sessions k = 1..4 after the entry:
    if the largest of O3[t], H3[t], F3[t] present >= P: sell the lot's 3x units at this close into cash;
    delete P[lot]; record tau = k
lot exits due at t: sell the lot's 3x units (if any); delete its trigger; at the parent's final exit, buy 1x with all cash
lot entries due at t: sell 1x worth w * V; buy 3x with the proceeds; Y1: P[lot] = F3[t] * 1.075
MAP: if the target changed, or (reset day and e > 1 and no overlay window open): trade to the V1 weights of the target
# 5. post-trade book and log return
B[t] = u1 * F1[t] + sum(u3) * F3[t] + C;  lr[t] = log(B[t] / B[t-1])
```

FEAR1 and TOM1 have one lot (w = 0.5); FEAR2 has three (w = 1/6 each); after a Y1 trigger (or an S22 fill) no trade
happens until FEAR1's exit close, where the cash buys the 1x fund (S21: at the trigger session's close).

### B.2 Random non-overlapping placement (C4 for FEAR1, FEAR2, TOM1) [A C.2]

- Inputs: n episodes of l consecutive sessions (FEAR1 6, FEAR2 8, TOM1 5, also for the 4-session October 2012
  window, section 4.8) and the N sessions of the statistic's window (valid starts 0..N - l, 0-based) [review IM-22].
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
y_e = d_e - max(0, mu)                # every episode, including the 4-session October 2012 TOM window (section 4.8)
for each Y1 episode i and tau in 1..5:
    g[i, tau] = log((value at t+6 of the 3x leg sold at the close of session tau, cash to t+6) / X_i)
gTP_i = g[i, tau_i]                   # close booking; S22: the resting-limit value of section 7.2
c_i = mean over j of g[i, tau_j];  d_i = gTP_i - c_i;  cU_i = mean over tau of g[i, tau];  dU_i = gTP_i - cU_i
```

### B.5 META walk-forward [A C.4]

```
for Y in 2000..2018:
    test  = TOM1 windows with entry in year Y (December 2018 excluded: its exit is in HOLDOUT)
    first = index of the first entry session of year Y
    train = windows with entry >= February 1990 and exit_index <= first - 21   # 118 windows for 2000 ... 334 for 2018
    standardize the features on train (mean, sd with ddof 0; a feature with sd 0 is set to 0)
    fit META1 and META2; p on test; take = p >= 0.5
final model (HOLDOUT, LIVE): train = the 346 windows from February 1990 with exit on or before 2018-12-31; frozen
```

## Appendix C. Numbers computed for this merge (no performance of any rule, fund or index)

Scratch scripts in the session's scratchpad (not committed), run with /home/user/.venv-edge/bin/python -I through
the guarded loaders on DEV dates, or on formulas and synthetic data only. The rows from rv_formulas.py on are the
reviser's checks of review round 1 (2026-12-18), run the same way; the rows from rv2_ic.py on are the reviser's checks
of revision round 2 (verification round 1, 2026-12-18), on formulas and synthetic data only (no loader was called),
in prereg_review/revise2/ of the scratchpad:

| Script | What it computed | Result |
|---|---|---|
| feas.py | coverage of every input (section 15.2); state changes, entries and cycles of MAP1 and MAP2; FEAR trigger days and episodes with their regime and trend cells; TOM windows; META folds | as quoted in sections 3, 5 and 15: 8,318 DEV sessions; MAP1 83 changes (87 unrounded), 42 entries, 43 cycles; MAP2 109, 55, 56; FEAR 287 trigger days, 75 / 64 / 59 episodes (1986 / 1990 / 1993-02-01), calm 28 and volatile 47, above trend 54 and below 21 (Y1 window: 21 / 38, 42 / 17); rate 2.272 a year, 18.0 expected HOLDOUT episodes, P(N >= 12) 0.944; TOM 395 DEV windows, 155 clean, 227 entering 2000-2018, 119 in 1990-1999; META folds with training from January 1990 (superseded: February 1990 gives 118 and 334, rv_metafolds.py) from (2000, 119 train, 12 test) to (2018, 335, 11), 227 out-of-fold; a 5-session embargo would give 120 training rows in the first fold |
| ties.py, rv_round.py | the tie checks of section 5.0 | 8 VIX closes at 17.40, 10 at 20.74; 8,235 of 8,570 ^GSPC closes off the cent grid; 287 trigger days rounded or not; one return within 1e-6 of -0.02; no RV21 within 1e-6 of its cuts; MAP2 states identical on DEV |
| tnx.py, tnx2.py | ^TNX staleness on the DEV calendar | 31 raw gaps from 1990; none after the 10-day as-of join; percent scale with no breaks |
| formula.py | alpha(df), Holm thresholds at K = 8, power at the first Holm step, E[max z] at K = 8, DEV detectable SR, the MAP non-inferiority rows at 5 bp / 10 bp, P(Poisson >= 12) | sections 5.1, 7.4 and 7.6; E[max z] 1.459 (K = 7: 1.387; K = 22: 1.942); P(N >= 12) 0.58 at 12.4, 0.76 at 14.2 |
| looks.py | the LIVE look boundaries, i.i.d. normal null episodes, 400,000 replications, seed SEED + 901 | 2.66, 3.00, 3.21, 3.35, 3.46 for m_L = 1..5; t >= 2 alone at every look: 8.3% (rv_sims.py: 8.2%, and 4.75% with the owner's leave-one-out condition) |
| spa_time.py | the run time of `spa.spa` and `spa.spa_calibrated` on synthetic t5 matrices (seed SEED + 902) | one `spa` call at B = 999: 0.268 s on 4,779 x 8, 0.141 s on 1,990 x 5; so SPA_c at B = R = 999 takes about 9 and 5 minutes per benchmark |
| rv_formulas.py | closed forms only: alpha(df) and the Holm thresholds at K = 8 (unchanged); TOM1's power net of drag, financing and costs; FEAR1 under THEORY's AR(1); the MAP non-inferiority pass rate at a true excess of 0, -1% and -2%/yr; P(Poisson >= 12); E[max z]; the null pass rate of the DSR condition; P(negative sign) for K6's note; the per-$10,000 table of section 7.6; S12 for TOM1 | thresholds as section 7.4; TOM1 published: per window drag 0.078%, financing 0.014%, costs 0.07%, SR_e 0.172 net (0.243 before), formula t 2.14 on DEV and 1.67 on HOLDOUT, step-1 power 0.133 (0.331 before); 42% of published: SR_e 0.019 (0.090), power 0.005 (0.029); FEAR1 under the AR(1) phi -0.08: SR_e -0.05 at lag 1, about 0 at lag 0 (THEORY's next-day gross value 0.17); P(adoption) at -1%/yr 0.19 (MAP1) and 0.17 (MAP2), at -2%/yr 0.05; P(N >= 12) 0.588, 0.754, 0.944 at the unrounded projections 12.44, 14.17, 17.95 (0.583, 0.756, 0.945 at the rounded 12.4, 14.2, 18.0); E[max z] 1.459 (exact 1.424); the best of 8 null rules meets DSR >= 0.95 with probability 0.0076; P(negative sign) at SR_e 0.25: 0.138 (19 episodes), 0.093 (28); per $10,000: TOM1 +$469 (SD $787, P(year > 0) 0.72) and +$51 (0.53), FEAR1 +$156 (SD $518, 0.62) and -$40 under the AR(1), MAP1 +$123 (TE $804, 0.56); S12's TOM1 SR_e 0.214 |
| rv_sims.py | i.i.d. normal and synthetic data only, seeds SEED + 9501..9504: (1) LIVE looks at 12, 18, 24, 36 and 48 null episodes (200,000 replications); (2) the "promising" label of a null finalist; (3) META's null filters that select by VIX, permutation p against Student p; (4) PBO by CSCV of two near-equivalent variants | (1) t >= 2 at some look 8.22%; with t >= 2 without the most influential episode as well 4.75%; the registered 2.66 with that condition 2.45%; (2) 0.498 without the p condition, 0.203 with p <= 0.20; (3) rejection at 0.0242 and at 0.0030: permutation 0.0435 and 0.0100, Student 0.0205 and 0.0015 (2,000 histories; superseded by rv2_ic.py and rv2_perm.py); (4) mean PBO 0.545, P(PBO > 0.5) 0.617; identical columns give 1.000 |
| rv_sims2.py | seeds SEED + 9505, 9506: (5) P(T1 and T2) of a FEAR-like finalist with Poisson(18) normal HOLDOUT episodes, and with T3 and T5 added; (6) TOM1 promoted in LIVE by its look at 18 windows | (5) 0.223 at SR_e 0.5 and 0.479 at 0.7, almost unchanged with T3 and T5; (6) 0.063 at SR_e 0.172 and 0.016 at 0 |
| rv_sims3.py | seed SEED + 9507: P(the pooled DSR condition, given HOLDOUT T2) for a FEAR-like rule; one DEV count | 0.955 at SR_e 0.5 and 0.999 at 0.7; 44 FEAR episodes with the decision session from 2000-01-03 |
| rv_devcounts.py | DEV counts: sessions; presence of the synthetic open, high and low before and from 1993-01-29; the October 2012 sessions; MAP1 and MAP2 changes and entries, and cycles in rolling 1,990-session DEV windows; FEAR trigger days, episodes and rolling counts; TOM windows | 8,318 sessions; 1,790 sessions before 1993-01-29 with the open on 40.4% and the high and low on all; from 1993-01-29 the open on 99.9% (six missing, the last 1998-12-31 and 1999-08-02); MAP1 83 changes, 42 entries, share of rolling windows with at least 12 cycles 0.314; MAP2 109, 55, 0.645; FEAR 287 trigger days, 75 episodes, rolling share with at least 12 episodes 0.934; 395 TOM windows, 155 clean (its first-fold count anchored the embargo on the first session of 2000, not the first entry, and is superseded by rv_metafolds.py) |
| rv_devcounts2.py | DEV session counts of the windows from 1993-02-01, 1992-01-03, 1998-12-23 and 2009-06-26; FEAR episodes by the size of the trigger-day move; episodes on UPRO's bars and from 1993-02-01 | 6,527, 6,800, 5,037 and 2,395 sessions; 41 of 75 episodes with a trigger move in (-2.45%, -2%]; 221 non-trigger days in (-2%, -1.55%); 24 episodes with the entry close on or after 2009-06-26; 59 from 1993-02-01 |
| rv_metafolds.py | META's walk-forward folds on DEV dates, training from January or from February 1990 | January: (2000, 119, 12) to (2018, 335, 11), 227 out-of-fold, final model 347 (feas.py's values); February: (2000, 118, 12) to (2018, 334, 11), 227, final model 346 |
| rv_universe.py, rv_universe2.py | the fund universe known at 2018-12-31 (metadata, no prices) | the sector long funds and their leverage used in section 4.4 (no long 3x MATERIALS or STAPLES fund traded then; MATL closed in 2015-10) |
| rv_calendar.py, rv_calendar2.py | DEV weekdays missing from the SPX file that are not regular NYSE holidays (dates only) | 10: 1994-04-27, 2001-09-11..14, 2004-06-11, 2007-01-02, 2012-10-29..30, 2018-12-05 (Appendix A); only October 2012 moves a TOM entry |
| rv2_ic.py | check (i-c)'s world exactly as registered in section 13, 200,000 histories per length in 20 blocks of 10,000, block b of length n drawn with default_rng([SEED + 9601, n, b]); Student p of t_v; the 99% lower-bound rule | rates over alpha_k / alpha_k / 8 by (n, filter): n = 94: high 30% 0.02349 / 0.00249 (levels 0.02421 / 0.00303), high 50% 0.02431 / 0.00289, low 30% 0.02414 / 0.00299, low 50% 0.02417 / 0.00268; n = 227 (levels 0.02335 / 0.00292): high 30% 0.02319 / 0.00285, high 50% 0.02314 / 0.00296, low 30% 0.02355 / 0.00289, low 50% 0.02312 / 0.00281; ratios 0.971-1.009 and 0.823-1.012; all 16 pass; P(the gate fails given these rates) <= 1.1e-15 |
| rv2_perm.py | the permutation p (999 subsets) and the Student p on the same (i-c) histories, 30% highest-VIX filter; blocks of 100 histories, block b of length n drawn with default_rng([SEED + 9602, n, b]) | n = 94 (20,000 histories): permutation 0.0527 (SE 0.0016) at 0.0242 and 0.0115 at 0.00303; Student 0.0245 and 0.00225. n = 227 (10,000 histories): permutation 0.0501 and 0.0076; Student 0.0220 and 0.00250 |
| rv2_y1size.py | IMPL-3's Y1 size world exactly as registered in section 13 (40 chunks of 10,000 batches of 59 episodes, chunk c drawn with default_rng([SEED + 9603, c])); context runs of 100,000 batches with default_rng([SEED + 9604, cfg, c]) | P(t >= 2) 0.02272 (Monte Carlo SE 0.00024); trigger share 0.444; mean d_i -4.2e-06 (-0.48 SE; per-episode SD 0.042); the 4,000-batch band [0.0156, 0.0298] fails a correct EVAL with probability 0.0025, the round-1 band with 0.135; context: noise mean +0.0014 gives 0.02312, sigma 18% 0.02176, sigma 35% 0.02563 |
| rv2_y1mean.py | IMPL-3's mean test (b) on the same 400,000 reference batches (identical draws, seed SEED + 9603): the mean of the batch means of d_i with its SE from the batch means; the 4-SE rule on 100 groups of 4,000 batches | mean -4.2e-06, SE 8.6e-06 (-0.49 SE); SD of a batch mean 0.0055; no group of 4,000 beyond 4 SE (the largest absolute z is 2.73) |
| rv2_tomworld.py | check (iv)'s world: its formula value at the world's stationary volatility, and a simulation of TOM1's clean-window t (1,000 histories on a weekday calendar from 2006-01-03 to 2018-12-31 with 155 clean windows; history h drawn with default_rng([SEED + 9605, h])) | P(high) 0.1935, volatility 16.37%; per window drift 0.60%, financing 0.0135%, costs 0.070%, E[d_m] 0.5165%, SD 2.062%, SR_e 0.250, t 3.12 on 155 (2.43 on 94); simulation: mean t 2.88 (SE 0.03), mean max(0, mu_C) 0.042%; the formula with that term 2.86 |
| rv2_looks.py | LIVE looks at 12, 18, 24, 36 and 48 episodes with mean > 0, t >= b, t_loo >= 2 and the harm stop: (a) i.i.d. normal null episodes, 1,000,000 paths, chunk c drawn with default_rng([SEED + 9606, c]); (b) bootstrap pools of 93 reflected-gamma values (shape 2), pool j with default_rng([SEED + 9607, j]) | (a) the p_m boundaries 2.652, 2.998, 3.197, 3.337, 3.452 with or without the harm stop; at the registered b the per-rule rates are 0.02457, 0.01253, 0.00819, 0.00613, 0.00495; (b) calibrated boundaries 3.3 to 5.8 (pool skewness -0.84 to -2.13), so with strongly skewed pools the calibration binds at every m_L |
| rv2_looks2.py | the same looks on population draws of a standardized reflected gamma with shape 2, 4, 8, 16 and 64, 400,000 paths each, shape index j drawn with default_rng([SEED + 9608, j]) | shape 64 (skewness -0.25): the boundary at 0.025 is 2.785; the registered b let a null rule through 1.25, 1.35, 1.38, 1.44 and 1.49 times p_m; the p_m boundaries are 2.785, 3.164, 3.396, 3.554, 3.673. Shape 16 (skewness -0.5): 2.938 at 0.025; ratios 1.56 to 2.10; p_m boundaries 2.938 to 3.918 |
| rv2_formulas.py, rv2_formulas2.py | closed forms only: MAP's adoption thresholds and pass probabilities; IMPL-3's band; (i-c)'s rejection-count thresholds and the gate's false-fail and power; (ii)'s false-fail rate at 2 and 3 SE | MAP1 passes above +0.1714%/yr, P(pass) 0.789 / 0.448 / 0.050 and 0.187 at -1%/yr; MAP2 +0.4181%/yr, 0.654 / 0.388 / 0.050 and 0.167; (i-c) fails at 6,232 and 822 rejections of 200,000 (n = 94) and 6,014 and 794 (n = 227); at nominal rates the 16 comparisons fail with probability <= 4.5e-16, at 1.25 times the level each with 0.010, at 1.5 times with 0.998 or more; (ii) false fail 0.048 at 2 SE, 0.003 at 3 SE |

---

*End of the pre-registration. FROZEN 2026-12-18.*
