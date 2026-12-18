# Pre-registration draft B: leveraged index funds, F + y, mechanism-first (PREREG_LETF_B)

- **Status.** DRAFT B for the orchestrator's review. It is not frozen. Nothing here may be run on real data until
  `research/fy/docs/PREREG_LETF.md` is frozen.
- **Written.** 2026-12-18 (New York night of 12-17/18) by the draft-B agent of the fy workflow. This agent owns this
  file only; the code it needs is listed in section 15 for other agents to build.
- **Angle.** Mechanism-first. Every family comes from one of two mechanisms: the arithmetic of daily-reset leverage
  (drag, Kelly, the spray identity, optional stopping), or a player who is forced to trade at a predictable time
  (game theory, THEORY_LETF.md section 7). The inference is at least as strict as draft A's: Holm across all K
  variants, the owner's promotion rule read on HOLDOUT episodes and again on the pooled sample, and a single HOLDOUT
  read.
- **Money.** Per $10,000 staked. No account size, position, balance, broker detail or personal data appears here.
- **Options.** None. Per the owner's instruction of 2026-12-17 ("Skip options altogether. No need if we are spray
  using leverage indexes."), there is no option vehicle and no option data. The only option-derived inputs are
  volatility index LEVELS (^VIX), as in the repo's model 1.

**Hygiene statement.** For this draft no performance number of any trading rule was computed on real data in any
window. That covers returns, growth, hit rates, Sharpe ratios, drawdowns and terminal wealth, of a rule, of
buy-and-hold of a fund, or of an index. The real-data numbers below are of four kinds:

1. DEV-only descriptive inputs (dates on or before 2018-12-31): trigger and episode counts (frequencies of large
   moves), state shares, spell counts, next-session volatility by state, cut points and calendar counts.
2. Tracking and cost statistics quoted from LETF_DATA.md.
3. Formula arithmetic at an assumed 5% premium, taken from THEORY_LETF.md or recomputed with its functions.
4. Kelly leverage at that assumed premium, which is a formula on volatility.
5. One data-quality check on DEV dates: whether the synthetic S&P 500 open, high and low fields are present.

Appendix B holds the code that produced every number computed here.

Sources read for this draft: research/fy/docs/THEORY_LETF.md (including "Implications for the pre-registration"
and "Verification (2026-12-18)"), research/fy/docs/LETF_DATA.md (including section 15 "Review (2026-12-18)"),
research/fy/docs/ENGINE_LETF.md, research/fy/docs/LEARNED.md, research/levered/docs/PREREG.md,
research/edge/PREREG_P.md section 10, research/fy/live_design/D2_decision.md section 4.8 and D3_operations.md
section 3.4, research/fy/docs/prereg_drafts/PREREG_LETF_A.md (read 2026-12-18 after the first version of this draft,
to match its strictness; open question 12), and the code in research/fy/code/letf_engine.py, letf_data.py,
theory_letf.py, src/fearsignal/spa.py and src/fearsignal/trading/multitest.py.

---

## 0. Summary

**Objective.** Maximize the long-run growth rate of principal, E[ln wealth] (Kelly), per $10,000 staked, net of all
costs. T-bill interest is earned when out. Drawdowns are reported beside growth.

**The two mechanisms.**

1. *Leverage arithmetic.*
   - A daily-reset fund grows at about r + L p - L^2 sigma^2 / 2 - c_L (THEORY (2.1)).
   - The drag is quadratic in L and proportional to variance. Variance is predictable. Growth falls below cash
     above 2 x Kelly (THEORY (3.6)).
   - A take-profit or stop changes only the time in the market unless returns revert or trend after entry (Wald,
     THEORY (4.1)).
   - A daily-reset basket of L-funds is the L-fund of the basket (THEORY section 3.1).
2. *Forced traders.*
   - Leveraged funds must trade L(L - 1) R A at every close (THEORY (7.2)): 5.2% of the 19 largest funds' assets per
     1% index move, selling after down days.
   - Trend followers and de-risking funds sell after shocks.
   - Some investors need cash around month-end.
   - In the clearing model (THEORY (7.1)) whoever absorbs such flow is paid m = a sigma_h^2 q / N. The payment grows
     with the flow and the variance and shrinks as capital arrives.

**Adopted by arithmetic, not tested, not counted in K (section 5).**

- V1, the vehicle: 1x + 3x mixes; no 2x fund where both a 1x and a 3x fund exist; no leveraged fund diluted with cash.
- V2, the exposure ceiling.
- V3, the spray rules.
- V4, tracking checks of every actual fund used.

**Tested: K = 22 variants in six families.**

| Family | Mechanism | Variants | Primary control | Episode unit | DEV power (formula, section 8) |
|---|---|---|---|---|---|
| D: drag filter, S&P 500 | volatility clusters, so the L^2 sigma^2 drag is predictable | 7 | constant mix at the same mean exposure (CTRL-MIX) | calendar quarter | t about 0.5-0.9; t = 2 needs 140-544 years |
| S: spray baskets | the basket identity, plus D's drag filter on a lower-correlation basket | 3 | CTRL-MIX of the basket | calendar quarter | t about 0.6-0.7 |
| F: liquidity to forced sellers | L(L - 1) R A closing sales and de-risking after shocks; (7.1) | 5 | random entries with matched holding time (CTRL-RAND) | trigger episode (20-session chain) | detects a per-episode Sharpe ratio of at least 0.36 (F3) to 0.63 (F2) at Holm-K |
| Y: take-profit inside F | optional stopping: y adds growth only under reversion after entry | 3 | time exit at the matched holding time (CTRL-TIME) | parent's episodes | at most the parent's |
| C: turn of the month | month-end cash needs (Etula et al.); cause unsettled | 2 | CTRL-RAND (random 4-session adds) | month window | clean DEV t 3.29 at the published size, 1.38 at 42% |
| M: meta-labeling of C1 | a classifier that decides whether to take C1's entries | 2 | C1 itself on the same months, plus a random-skip placebo | month window | unknown |

**What to expect, honestly.**

- *D and S.* THEORY section 8.3 shows that no always-on timing rule can reach t = 2 on DEV or on HOLDOUT. Against
  the constant mix, t = 2 needs 140-544 years at the assumed premium. At the first Holm step over K = 22 their
  HOLDOUT power is below 0.01 (B.11). D and S are registered to measure the mechanism and to give V1 a tested state
  map. Their realistic best label is "promising", possibly with the "non-inferior" tag.
- *F and Y.* Only the 2% trigger (F3, and Y1 inside it) can be "tested" at the HOLDOUT read: about 18 HOLDOUT
  episodes are expected, P(at least 12) 0.94, and even odds at the first Holm step need a HOLDOUT per-episode Sharpe
  ratio of about 0.86 (B.12). F1, F4 and Y3 (about 9 HOLDOUT episodes), F2 and Y2 (about 6.5, THEORY 8.4) and F5
  fall below the 12 the owner's rule needs (T1). Their best HOLDOUT label is "promising"; "tested" can come only
  from LIVE (section 13.6), which at about 1.1 F1 episodes a year takes about a decade. Their DEV test and the
  pooled statistics are reported, as THEORY A.8 registers F-FEAR (DEV t >= 2 on at least 12 episodes; HOLDOUT a
  sign check). Passing the Holm-K level on DEV alone needs a per-episode Sharpe ratio of at least 0.36 (F3) to 0.63
  (F2) (section 8.3), against a cost hurdle of 0.10.
- *C.* C can be "tested" on HOLDOUT's 95 clean windows only if the turn-of-month effect kept its published size
  after 2005, and even then the power at the first Holm step is about 0.28 (B.11). At 42% of that size the power is
  0.02 and the rule loses money at the registered costs [THEORY 8.5].

**Labels after the single HOLDOUT read (section 12).** These are at least as strict as draft A's (section 12.4).

- **tested**: at least 12 independent HOLDOUT episodes; a HOLDOUT p Holm-adjusted over all K = 22 at the owner's
  t >= 2 level; HOLDOUT t >= 2 without the most influential episode; the same Holm pass on the pooled DEV +
  HOLDOUT sample; plus the other conditions of section 12.4.
- **promising**: below that bar, but right-signed and consistent on HOLDOUT.
- **failed**: otherwise.
- **non-inferior** (tag for D and S): not worse than the 1x fund by more than 2%/yr at 95% one-sided.
- A rule becomes **sized** in LIVE only after at least 12 LIVE episodes that meet the promotion rule. A promising
  rule first needs 12 LIVE episodes to become tested, then 12 more (section 13.6).

---

## 1. Objective and metrics

### 1.1 Objective

The owner's words: "F(buy or no buy) + y(sell at x percent up after buying). Profit decided from the principal
amount. Maximize principle." Read here as follows:

- A policy chooses whether to hold leveraged exposure (F), the vehicle and its leverage (V1), the size (section 9)
  and, inside the F family only, a take-profit level x (y).
- It does so to maximize the long-run growth rate of principal, E[ln V].
- Drawdowns are reported beside growth; they are never traded off against it in selection.

### 1.2 Primary metric

- V_t is the book value at the close of session t, starting at $10,000 at the first close of the window.
- V_t includes:
  - fund positions valued at their closes (synthetic or actual, section 6);
  - cash earning the T-bill rate: the session's rate times the ACT/360 days to the next session, booked at the
    session (the data set's forward accrual, `letf_data.ACCRUAL_TIMING = "fwd"`);
  - every trading cost (section 6.6).
- Daily log return: l_t = ln(V_t / V_{t-1}).
- **Primary metric:** g = 252 x mean(l_t) over the window's sessions (`letf_engine.ann_log_growth`).
- Per $10,000 staked: $10,000 x (exp(g) - 1) per year.
- **Excess** over a control C on the same sessions:
  - daily excess x_t = l_t(rule) - l_t(C);
  - annual excess Delta g = 252 x mean(x_t).

### 1.3 Secondary metrics

Each is reported for every variant and for its controls.

| Metric | Definition |
|---|---|
| Maximum drawdown | max over t of 1 - V_t / max_{s <= t} V_s |
| Worst calendar year | min over calendar years with >= 126 sessions in the window of the sum of l_t |
| Ulcer index | sqrt(mean_t (100 x DD_t)^2), with DD_t = 1 - V_t / max_{s <= t} V_s (`ulcer_index`) |
| Drawdown duration | longest run of sessions below a previous peak (`drawdown_duration`) |
| Time in market | share of sessions holding any fund with \|L\| > 1; also the mean exposure e-bar = mean_t e_t, where e_t = sum_f w_{f,t} L_f with start-of-session weights |
| Turnover | sum over sessions and funds of \|traded value\| / V, per year |
| Cost drag | annual sum of trading costs / V |
| Twice the costs | every per-side cost x 2 (fund carry unchanged) |
| Low-cost case | the low-cost column of section 6.6 |
| Calm vs volatile | the excess by regime (section 10.9) |
| Realized fraction of Kelly | mean_t e_t / K_{s(t)}, with K from section 9.1 |
| Episode table | entry, exit, the episode's excess, the regime and trend state at entry, the trigger size |

---

## 2. Windows, data, hygiene and contamination

### 2.1 Windows

| Window | Dates | Use |
|---|---|---|
| DEV | 1986-01-02 .. 2018-12-31 | selection; VIX rules from 1990; VIX3M is not used |
| HOLDOUT | 2019-01-02 .. 2026-11-27 | read once, for at most 5 frozen finalists (section 12) |
| HOLDOUT-clean | 2019-01-02 .. 2021-12-31 | reported |
| HOLDOUT-semi-clean | 2022-01-03 .. 2026-11-27 | reported separately; earlier repo studies looked at 2022-26 |
| LIVE | sessions after 2026-11-27 | forward log only (section 13); never used to fit or select |

**Variant windows (DEV).** A variant's window starts at the first close at which its executed target is defined
under the primary convention (lag 1, section 6.3).

| Variants | DEV window | Limiting input |
|---|---|---|
| D1, D2, D3, D6, D7 | 1990-01-03 .. 2018-12-31 | VIX from 1990-01-02 |
| D4, D5 | 1986-01-02 .. 2018-12-31 | ^GSPC history from 1928; S&P 500 TR synthetic from 1954 |
| S1 | 1998-12-22 .. 2018-12-31 | Select Sector SPDRs from 1998-12-22 |
| S2 | 1992-01-02 .. 2018-12-31 | Yahoo ^DJI from 1992-01-02 |
| S3 | 1999-01-26 .. 2018-12-31 | first valid sector RV21 on 1999-01-25 |
| F1, F3, F4, F5 | 1986-01-02 .. 2018-12-31 | none |
| F2 | 1990-01-02 .. 2018-12-31 | VIX |
| Y1, Y2, Y3 | 1993-02-01 .. 2018-12-31 | real SPY opens from 1993-01-29 (intraday take-profit fills; LETF_DATA R12) |
| C1, C2, M1, M2 (tests) | turn-of-month windows exiting 2006-01-03 .. 2018-12-31 (156 windows) | after McConnell-Xu's sample (to 2005) |
| C1, C2 (reported only) | windows exiting 1990-01-02 .. 2005-12-31 (192 windows) | inside the published sample |

**Family common windows,** used for PBO and SPA:

- D: 1990-01-03 .. 2018-12-31.
- S: 1999-01-26 .. 2018-12-31.
- F: 1990-01-03 .. 2018-12-31.
- Y: 1993-02-01 .. 2018-12-31.
- C and M: 2006-01-03 .. 2018-12-31.
- Global (all 22): 1999-01-26 .. 2018-12-31.

**Episodes that straddle a window boundary.** An episode belongs to the window of its exit session. Runs go from
the variant's DEV start to HO_END in one pass, so positions and states carry across 2018-12-31. DEV statistics use
DEV episodes only.

### 2.2 Data

- **Loaders.** Data come only from the guarded loaders in `research/fy/code/letf_data.py`: `load_synth`,
  `load_bars`, `load_rates`, `load_vix` and `universe`. Each calls `guard.check_window` on the last date it returns,
  and a HOLDOUT read without FINALISTS raises HoldoutLocked. The build helpers (`underlying_frame`, `synth_path`, ...)
  are not guarded (LETF_DATA R8), so study code may call them only through the new guarded loader of IMPL-1.
- **Synthetic fund (LETF_DATA section 4).**
  - Daily return: r_L = L r_u - ((L - 1) rf + c_L) d.
  - r_u is the total-return proxy of the key; rf is the T-bill rate (^IRX spliced with FRED DTB3); d is the ACT/360
    days to the next session, booked forward.
  - c_L is the pair's fitted carry from `letf_costs.csv`: the shrunk per-pair estimate that `load_synth(cost=None)`
    applies.
  - Inverse funds follow the same formula, but no inverse fund is used here.
- **1x leg.** r_1 = r_u - c1 d.
  - Total-return index keys (SPX, NDX, DJI, RUT, MID): c1 = 0.09%/yr, THEORY's `COST["er_1x"]`. Per-ETF expense
    ratios were not fetched (open question 14).
  - ETF adj_close keys (the Select Sector SPDRs): c1 = 0, since their adj_close is already net of the fund's expense
    ratio.
- **Tracking quality** (LETF_DATA section 5; tracking statistics only).
  - Broad index funds (26): close-based median RMS 0.268% a day, slope 0.982, R^2 0.992.
  - 20 ProShares index funds against NAV: RMS 0.029-0.078% a day, slope 0.9985-1.0011, R^2 >= 0.9995.
  - Close-based costs exceed NAV-based costs by a mean of 0.25%/yr (17 of 20 funds).
- **Cash.** The engine's cash index at the same forward accrual (`Market(accrual_timing="fwd")`).
- **VIX.** `load_vix` column `vix` (Yahoo ^VIX plus 32 FRED VIXCLS fills), as-of joined with a maximum staleness
  of 10 days (`max_stale_days = 10`). One DEV row has a missing VIX (1990-2018, 7,308 valid sessions). A missing
  VIX at a decision close keeps the previous state; it never creates a trigger.

### 2.3 Hygiene for the runs

- **Before the freeze.** No agent computes any performance number of any registered or unregistered rule on real
  data, in any window.
- **After the freeze.** The DEV runs read only DEV dates. Every DEV run is a registered trial
  (`letf_engine.evaluate_trial`, window "DEV"), and the registry must hold exactly the 22 specs of Appendix A.
  Sensitivity runs are registered with family "SENS" and never count in K, because they are never selectable.
- **HOLDOUT** is read once, after `research/fy/results/FINALISTS.json` is frozen (section 12.1).
- **LIVE** is forward only.

### 2.4 Contamination and disclosures carried from the data review

| Item | Source | Consequence here |
|---|---|---|
| 2022-26 seen by earlier repo studies (single-stock 2x funds, T05, M03 and others) | LEARNED section 1.9 | HOLDOUT is split into 2019-21 (clean) and 2022-26 (semi-clean), both reported |
| Console slips: ProShares NAV rows from the LIVE window; SMH, SOXX, ^SOX, SOXL and NVDA closes and returns for 2026-11-16..27 (HOLDOUT) | LETF_DATA section 14 | no variant uses semiconductors, single stocks or LIVE data; recorded |
| Cost constants fitted on tracking through HO_END (2006-2026); the single-stock cost on 2022-26 | LETF_DATA R13, R4 | the synthetic carries HOLDOUT information through c_L, so single-index rules use actual fund bars on HOLDOUT (section 6.2); a synthetic-vs-actual sign mismatch caps the label at "promising" |
| Rate multiplier on issuer NAV is about 0.70 (L - 1), not L - 1 | R9 | sensitivity arm "R9" with 0.75 (L - 1) and c refitted (IMPL-10) |
| Overnight swap financing (DFF - DTB3) not modelled: about +0.30% on DEV, +0.40% in 1986-2006 | R15 | sensitivity arm "FIN": add (L - 1) x (DFF - DTB3) to the financing, from data/raw/edge/fred |
| Hindsight single-stock universe | R10 | no single-stock fund in any family (section 14) |
| Survivorship and closures of actual funds | R11 | selection on synthetic series only; actual funds only in HOLDOUT replays and in V4 |
| NDX total return about 0 dividends before 2004; no DJI before 1992; flat ^MID bars through 1990; index opens equal the previous close through 1992-2011 | R12 | F5's pre-2004 episodes are flagged; S2 starts in 1992; S uses closes only; Y starts in 1993 |
| Literature samples overlap DEV: Moreira-Muir for D, McConnell-Xu (1926-2005) for C, Nagel for F | THEORY 5.8, 7.4, 8.5 | C's tests use only months after 2005; D's DEV test is not independent of the papers that suggested it (disclosed) |
| THEORY's descriptive DEV statistics (state volatilities, correlations, cut points) | THEORY 2.5, 3.3, 5.2, 9 | allowed inputs; that is why the cut points are fixed here and not re-estimated |

---

## 3. Mechanism map

### 3.1 The leverage arithmetic that every family obeys

| # | Statement | Source | Consequence for the design |
|---|---|---|---|
| A1 | g_L = r + L p - L^2 sigma^2 / 2 - c_L: drag is quadratic in L and linear in variance | THEORY (2.1) | the value of timing exposure comes through predictable variance (D, S) or a predictable premium (F, C) |
| A2 | Kelly L* = (p - s) / sigma^2 when it is >= 1 (spread s only on borrowed exposure); growth over cash is zero at 2 L* | THEORY (3.6), 2.3 | V2 ceiling e <= 2 K_s for always-on maps (section 9.2) |
| A3 | Jensen: under i.i.d. returns no exposure path beats the best constant exposure | THEORY (5.1), check 25 | D and S are judged against a constant mix at the same mean exposure (CTRL-MIX), not only against 1x |
| A4 | Wald: under i.i.d. increments any stopping rule earns nu E[tau]; a take-profit or stop only changes the time in the market | THEORY (4.1), check 19; LEARNED 0, 4 lesson 1 | y is tested only where a mechanism predicts reversion after entry (family Y inside F), against time-matched and random-exit controls |
| A5 | Mix identity: a daily-reset 1x + L mix at exposure e has carry (1 - w) c1 + w c_L, lower than a 2x fund's at e = 2 | THEORY (2.5) | V1 vehicle rule; for SPX at the data set's costs: c2 - (c1 + c3)/2 = 1.54 - (0.09 + 1.80)/2 = 0.60%/yr ($60 per $10,000 a year; THEORY's cost model gives 0.405%) |
| A6 | Spray identity: a daily-reset basket of L-funds is the L-fund of the basket; the gain over the members held alone is L^2 gamma* | THEORY 3.1-3.3 | V3 spray rules; resets monthly; no never-rebalanced baskets; no NDX/tech/semis together |
| A7 | Staging beats an immediate entry only when the full position is over-bet, e > 1.5 p / sigma^2 | THEORY 3.7, check 17 | F4 stages F1's add: after a 3% fall sigma is high, so exposure 2 is over-bet at the prior premium |
| A8 | Leverage multiplies effect and noise alike, so it never raises a t statistic | THEORY 8.4 | episode counts, not leverage, decide power |

### 3.2 Who is forced to trade (THEORY section 7.4), and what this program does with it

| Player | Forced when | Direction | Measurable here | Family |
|---|---|---|---|---|
| Daily-reset leveraged and inverse funds | every close | with the day's move: L(L - 1) R A, 5.2% of the 19 largest funds' assets per 1% move | today's assets; ProShares daily NAV and shares for 24 index funds (data/raw/letf/aum) | F (absorb the closing sales of large down days); the flow is also the funds' own drag (A1) |
| Trend followers (CTAs) | trend signals flip | with the trend | the signal (200-day state), not the flow | D4 uses the signal as a drag filter; F's triggers catch their forced sales (BIS, February 2018) |
| Volatility-control and risk-parity funds | after realized volatility rises | sell after spikes, buy back in calm | no size measurable. Risk-parity strategies also sold in February 2018, "seemingly to a lesser extent" (BIS, as quoted in THEORY A.8); no source read documents volatility-control selling (THEORY A.8 and V.7) | D5 (RV21 states) and F2 (VIX trigger); cannot be separated from the volatility premium (THEORY C list) |
| Investors with month-end cash needs | around month-end payment dates | sell before, buy after | calendar only | C (turn of the month); M filters C1 |
| Pension and balanced rebalancers | month-end, quarter-end, bands | against the stock-bond move | yes, by proxy (month-to-date stock minus bond) | not registered: the trigger must come from the full paper, which was not read (section 14) |
| Retail leveraged-fund traders | discretionary | not contrarian (Nair 2024, an undergraduate thesis) | no | none |
| Option dealers | hedging | either | needs option data | excluded by the owner's instruction |

**Equilibrium logic (THEORY (7.1)).** A provider who absorbs a forced sale of size q over horizon h earns
m = a sigma_h^2 q / N, so the provider's per-episode Sharpe ratio is a sigma_h q / N. Testable predictions:

- (P1) the concession grows with the forced flow (larger down days);
- (P2) it grows with variance (higher VIX);
- (P3) it shrinks as capital N arrives, for example after publication: on data after a paper's sample, expect 42%
  of the published size [THEORY 7.5];
- (P4) the best episodes are clustered, so independent episodes must be counted [LEARNED 4 lesson 12].

### 3.3 What each family bets on, and what would falsify it

| Family | Bet | Prediction checked (reported; part of the "tested" conditions where stated) | Falsifier |
|---|---|---|---|
| D | the premium does not rise in proportion to variance (Moreira-Muir against Cederburg et al., THEORY 5.4) | next-session volatility in the high state >= 1.5 x the calm state's (DEV: 23.7% / 10.7% = 2.2 for the VIX hysteresis) | excess over CTRL-MIX <= 0; or the volatility ratio < 1.5 on HOLDOUT |
| S | D's bet, on baskets whose members are less correlated (V3) | the basket's high/calm volatility ratio >= 1.5 (DEV: SPRAY-SEC 23.58% / 10.71%, SPRAY-BROAD 24.27% / 11.22%) | as D |
| F | forced sellers pay a concession at the close of large down days (P1-P4) | rank correlation of the episode excess with the trigger size and with the VIX at the trigger >= 0 (P1, P2); the effect by sub-period (P3) | episode excess over CTRL-RAND <= 0; a negative rank correlation with the VIX (P2) |
| Y | the concession reverts within days, so a target captures it early | take-profit hit rate above the GBM model's probability p_tp (section 13.4) at the same volatility | Y minus CTRL-TIME <= 0 (A4: the target then only changed the time in the market) |
| C | month-end cash needs depress prices before the turn and release them after | the window's mean excess over random 4-session windows > 0 after 2005 | mean <= 0 on the 156 clean DEV windows |
| M | C1's good and bad months can be told apart from state data at the entry | out-of-fold AUC > 0.5 | AUC <= 0.5, or skipping does not beat random skipping |

**D against F.** D and F are opposite bets in the same state:

- D1 cuts exposure when the VIX is high, betting that the average high-state premium is low.
- F adds exposure for 5 sessions right after a shock, betting on a short-lived concession.
- Both can be true together: a brief spike of expected return inside a low-premium state.

A combination of the two is not registered (open question 11).

---

## 4. Universe

### 4.1 Used

Synthetic series come from `data/raw/letf/synth/<KEY>_L<sign><L>.parquet`. Pair costs are from `letf_costs.csv`
(column `cost`). Fund inception dates are from `letf_universe.csv`.

| Group | Key | 1x leg on DEV | Leveraged leg on DEV (cost, %/yr) | L_max | Usable on DEV | Actual 1x / leveraged funds (inception) | Used by |
|---|---|---|---|---|---|---|---|
| a_broad | SPX | S&P 500 TR: ^SP500TR from 1988-01-05, price + 3.57%/yr dividend fill before; c1 0.09% | SPX_L+3 (1.80) | 3 | closes from 1986-01-02; real opens and highs from 1993-02-01 (SPY) | SPY (Yahoo 1993-01-29) / UPRO (2009-06-25), SPXL (2008-11-05) | D1-D7, F1-F4, Y1-Y3, C1, C2, M1, M2, S2 |
| a_broad | NDX | NDX TR: ^NDX + QQQ yield from 1999-08-27, fill 0 before (R12); c1 0.09% | NDX_L+3 (1.58) | 3 | closes from 1986-01-02 | QQQ (1999-03-10) / TQQQ (2010-02-09) | F5 |
| a_broad | DJI | DJI TR from 1992-01-02 | DJI_L+3 (1.58) | 3 | 1992-01-02 | DIA (1998-01-20) / UDOW (2010-02-11) | S2 |
| a_broad | RUT | RUT TR: ^RUTTR from 1995-06-02, 1.40%/yr fill before | RUT_L+3 (1.20) | 3 | 1987-09-10 | IWM (2000-05-26) / URTY (2010-02-11), TNA (2008-11-05) | S2 |
| a_broad | MID | MID TR: ^MID + MDY yield from 1995-10-23, 1.18%/yr fill before; flat bars through 1990 | MID_L+3 (1.14) | 3 | closes from 1986 (S2 starts 1992) | MDY (1995-05-04) / UMDD (2010-02-11), MIDU (2009-01-08) | S2 |
| b_sector | TECH | XLK adj_close; c1 0 | TECH_L+3 (2.52) | 3 | 1998-12-22 | XLK / TECL (2008-12-17) | S1, S3 |
| b_sector | FIN | XLF | FIN_L+3 (2.73) | 3 | 1998-12-22 | XLF / FAS (2008-11-06) | S1, S3 |
| b_sector | HEALTH | XLV | HEALTH_L+3 (3.01) | 3 | 1998-12-22 | XLV / CURE (2011-06-15) | S1, S3 |
| b_sector | INDU | XLI | INDU_L+3 (3.54) | 3 | 1998-12-22 | XLI / DUSL (2017-05-03) | S1, S3 |
| b_sector | UTIL | XLU | UTIL_L+3 (3.57) | 3 | 1998-12-22 | XLU / UTSL (2017-05-03) | S1, S3 |
| b_sector | DISC | XLY | DISC_L+3 (2.84) | 3 | 1998-12-22 | XLY / WANT (2018-11-29) | S1, S3 |
| b_sector | ENERGY | XLE | ENERGY_L+2 (1.88) | 2 | 1998-12-22 | XLE / DIG (2x, 2007-01-30); ERX was 3x until 2020 | S1, S3 |
| b_sector | MATERIALS | XLB | MATERIALS_L+2 (1.93) | 2 | 1998-12-22 | XLB / UYM (2x, 2007-01-30) | S1, S3 |
| b_sector | STAPLES | XLP | STAPLES_L+2 (1.97) | 2 | 1998-12-22 | XLP / UGE (2x, 2007-01-30) | S1, S3 |

**Choice of L_max.**

- Sectors whose long 3x fund trades today use L_max = 3.
- Energy, materials and staples use 2, because no long 3x fund on those sectors trades today: ERX is now 2x, MATL
  closed, and XLPD is an inverse fund.
- This uses post-DEV knowledge of which vehicles exist. It is a feasibility constraint, not a performance choice.
  The alternative, L_max = 3 everywhere with the synthetic series, is open question 5.

**Communication services and real estate.** XLC (2018-06-19) and XLRE (2015) start too late for DEV and are
excluded.

### 4.2 Not used, and why

| Excluded | Reason |
|---|---|
| Semiconductors (SOX, SMH, SOXL, USD) | Kelly < 1 in every VIX tercile at the 5% prior (THEORY B list); stand-in proxy for USD/SSG (RMS 1.15%); HOLDOUT console slip on SOX/SMH/SOXL |
| NDX together with TECH or semis in one basket | correlations 0.85-0.96: not diversifiers (THEORY V3, B list). NDX is used once, alone, in F5 |
| 2x funds on keys with both a 1x and a 3x fund (SSO, QLD, DDM, UWM, MVV, ROM, ...) | V1: dominated by the 1x + 3x mix (A5) |
| Inverse funds | lose the premium and the drag as long-run holdings (THEORY B list); no family needs them |
| 2x single-stock funds (AI universe) | carry of 12.8%/yr against twice the stock; T05 worse than the stock (t -2.48) [LEARNED 1.9]; hindsight universe (R10); a 2x single-stock fund out-grows its stock only above a 47.2%/yr drift (THEORY B list) |
| Treasury and gold funds (TMF, UBT, UGL) | no registered mechanism for them here |
| REIT, biotech, regional banks, homebuilders and other sector funds | no reason to prefer them; adding them would add trials without a mechanism |

---

## 5. Structural layer: adopted by arithmetic, not tested, not counted in K

### 5.1 V1, the vehicle rule

Write key k's 1x leg as U1 and its leveraged leg as UL, with leverage L_max (3 or 2). A target exposure e on key k
is held as:

| e | Weight in U1 | Weight in UL | Cash (T-bills) |
|---|---|---|---|
| 0 < e <= 1 | e | 0 | 1 - e |
| 1 < e <= L_max | 1 - w | w = (e - 1) / (L_max - 1) | 0 |

Examples for SPX:

| e | U1 | UL |
|---|---|---|
| 2 | 0.5 | 0.5 |
| 3 | 0 | 1 |
| 1.25 | 0.875 | 0.125 |
| 2.8 | 0.1 | 0.9 |
| 0.375 | 0.375 | 0, with 0.625 in cash |

**Not allowed:** a 2x fund where both a 1x and a 3x fund exist; a leveraged fund diluted with cash; margin; short
sales.

### 5.2 Resets

A V1 book is traded to its target weights:

- (a) at the execution close of every change in its target exposure; and
- (b) at the close of each calendar month's last session.

It does not trade between those events. This is THEORY V1 ("Reset at each month's last close and whenever e
changes"). Episodic adds (F, Y, C, M) are not reset inside the episode: the add drifts with its fund (section 8).

### 5.3 V2, the exposure ceiling

This is a constraint on design, not a test. Every always-on map must satisfy
e_s <= min(3, max(1, 2 K_s)) in every state s, with K_s from section 9.1. Exposures of 1 or less are the benchmark
and are not capped. Section 9.2 lists the check for every map. Episodic adds are exempt (section 9.2).

### 5.4 V3, the spray rules

- A basket holds N members at equal weights 1/N, each held as its own V1 mix.
- S1 and S2 hold every member at the common exposure e(t). S3 holds each member at the exposure of its own state.
- Resets follow section 5.2: on a common state change and at each month's last close, every fund trades to its
  target, (1/N) x the member's V1 weight, as a fraction of the book value at that close.
- In S3 a member's own state change trades only that member's two funds. The member's current value V_m is split
  into its V1 weights at the new exposure. The member returns to 1/N of the book at the next month-end reset.
- Not allowed: never-rebalanced baskets (they lose the L^2 gamma* term, THEORY 3.2); baskets mixing NDX, tech and
  semis.

### 5.5 V4, tracking checks

This applies to every actual fund that enters a HOLDOUT or LIVE computation. The checks are computed before any
performance number of that window:

- the daily close-based return of the actual fund regressed on the synthetic return;
- the slope divided by L must lie in [0.9, 1.1];
- R^2 >= 0.95;
- also reported: the RMS daily error, the count of days with |error| > 1%, and the implied annual carry difference,
  -252 x mean(r_actual - r_synth).

A fund that fails V4 is replaced in that computation by its synthetic series, and the variant's label is capped at
"promising". V4 is also the THEORY V1 registration item ("Register tracking checks on HOLDOUT").

---

## 6. Conventions

### 6.1 Calendar

- The session calendar is the dates of `SPX_L+3.parquet`, the S&P 500 sessions, restricted to the window.
- Other series are as-of joined, with no later value ever used:
  - VIX: staleness at most 10 calendar days.
  - Rates: forward-filled at most 3 days, as in the data set.
  - Other keys' closes: exact date. A key with no bar on a session keeps its position valued at its last close.
- Month-end, "second-to-last session" and "third session" refer to this calendar. For LIVE, the engine's
  `projected_sessions` and `calendar_with_margins` (NYSE holiday rules) project it forward.

### 6.2 Data source by window

| Window | Single-index variants (D, F, Y, C, M) | Basket variants (S) |
|---|---|---|
| DEV | synthetic 1x and L legs (section 2.2) | synthetic |
| HOLDOUT, primary | actual funds, adj_close total return: SPY + UPRO (SPX); QQQ + TQQQ (NDX); after V4 | synthetic (members' actual 3x funds start between 2008 and 2018; one era model throughout) |
| HOLDOUT, secondary (required) | the synthetic run | actual funds per member (section 4.1) with per-era leverage (`letf_leverage_changes.csv`) |

- **Splice.** For the one-pass run, an actual fund's daily returns start at the first HOLDOUT session and the
  synthetic returns end at 2018-12-31. The level continues and positions carry across.
- **Agreement rule.** If the primary and the secondary HOLDOUT excess over the primary control differ in sign, the
  label is capped at "promising".

### 6.3 Signal timing

- **Signals** use data through the close of session t (decision close t).
- **Primary convention, lag 1.** The trade executes at the close of session t + 1 (`Book(exec_lag=1)`). This is
  the registered version for every variant. VIX closes are set at 4:15 p.m., after the 4:00 p.m. equity close
  (THEORY verification, Cboe SPX hours), so only lag 1 is tradeable on VIX closes.
- **Secondary convention, lag 0: the "3:25 pm decision".** The trade executes at the close of session t.
  - In LIVE, the inputs are their values at about 3:25 p.m.
  - In backtests they are approximated by the close of t. That is a look-ahead of about 35 minutes for price
    signals and of the post-close VIX print for VIX signals.
  - Reported for every variant; never used for selection or labels.
- **Calendar-scheduled trades** execute at their scheduled closes in both conventions: month-end resets and the
  C windows' entries and exits. The calendar is known in advance.

### 6.4 Fills

- **Closes.** Every trade other than a take-profit fill executes at the fund's close on its execution session
  (synthetic or actual).
- **Take-profit (Y only).** A resting limit sell for the whole leveraged leg of the add, at P_entry x (1 + tp),
  where P_entry is the leg's entry close. It is active from the first session after the entry session. On a
  session u:
  - if O_u >= limit, it fills at O_u (the open gapped above it);
  - otherwise, if H_u >= limit, it fills at the limit.
  - The fill is charged the leg's per-side cost.
  - The proceeds sit in cash until that session's close, when they buy the 1x leg (section 8.4).
- **Stop (Y3 only).** Checked on the close: if C_u <= P_entry x (1 - stop), the leg is sold at C_u
  (`stop_fill="close"`).
- **Ambiguous sessions.**
  - If the high touches the limit and the close is at or below the stop on the same session, the stop path is
    taken: sold at the close, flagged "ambiguous", the take-profit price recorded. This is the engine's
    conservative convention (`_find_exit`).
  - An open at or above the limit fills first.
- **Intraday data.** Synthetic open, high and low are used only from 1993-02-01 for SPX (SPY bars; LETF_DATA R12).
  Y does not run before that date.
  - Data-quality check (B.10, DEV dates only): the SPX open excursion `xo` in SPX_L+3.parquet is present on 36.2%
    of sessions from 1985-01-02 to 1993-01-28 and on 99.1% (1993), 99.7% (1994-99) and 100% (2000-18) after.
  - A missing open carries no gap: the engine sets it to the previous close (`letf_engine` bar cleaning), so a
    take-profit on such a session can fill only at its limit. A missing high or low is set to the larger or
    smaller of the open and the close.

### 6.5 Zero floor

- A fund whose daily growth factor is at or below 1e-12 is worth 0 from then on. With `intraday_ruin=True` (the
  registered setting), so is a fund whose mapped intraday low is at or below 0.
- A position in it is lost (not sold the day before), and no variant re-enters a dead fund.
- A book whose value reaches 0 is "wiped" (kill K1).
- After the review fix R1, no index or sector pair used here has a DEV wipe or breach flag (LETF_DATA section 15).
  The floor is registered for completeness.

### 6.6 Trading costs, per side, in basis points of traded value

| Fund group | Half-spread | Slippage and impact | Primary total | Low-cost case | Twice the costs |
|---|---|---|---|---|---|
| 1x index ETF legs (SPY, QQQ, DIA, IWM, MDY) | 0.5 | 4.5 | 5 | 1 | 10 |
| 1x sector SPDR legs (XLK ... XLP) | 1 | 4 | 5 | 2 | 10 |
| 3x index legs (UPRO, TQQQ, UDOW, URTY, UMDD) | 1 | 9 | 10 | 2 | 20 |
| 3x and 2x sector legs (TECL, FAS, CURE, DUSL, UTSL, WANT, DIG, UYM, UGE) | 5 | 15 | 20 | 5 | 40 |
| T-bills (cash) | 0 | 0 | 0 | 0 | 0 |

- **Where the numbers come from.** The primary totals for index legs are the repo's convention, 5 bp for a stock
  or 1x fund and 10 bp for a leveraged fund per side [LEARNED 3.6]. The split into half-spread and slippage is for
  documentation and is not measured.
- **Sector leveraged legs.** 20 bp is an assumption: these funds are much smaller. Measured quotes should replace
  it before the freeze (open question 4).
- **Where carry lives.** Fund expense ratios and financing are inside the synthetic return through c_L and rf
  (section 2.2) and are not charged again.
- **Cost of an add.** A round trip of an F add (sell 0.5 of the 1x leg, buy the 3x leg, and reverse) costs 15 bp of
  book at the primary index costs, which is THEORY's 0.15% switching cost.

### 6.7 Order of operations at each close (accounting)

1. Value every position at the session's close (dead funds at 0) and accrue cash.
2. Intraday events of the session have already happened: take-profit fills at the limit or the open, with proceeds
   in cash.
3. Close-based exits at this close: stops, time exits and signal exits.
4. Target trades at this close: entries, resets, adds, the re-buy of the 1x leg after a take-profit. All sales
   execute before all purchases. Purchases are cut pro rata to the cash available after sales and costs, so there
   is no margin.
5. Costs: per side, bps x traded value, deducted from cash at this close.

The book starts at the first close of its window holding its target weights as decided under its convention, with
no entry cost. Every control starts the same way.

---

## 7. Controls

Every control is a book on the same sessions, the same data source and the same costs as the variant.

| Code | Definition | Used as |
|---|---|---|
| CTRL-1X | exposure 1 throughout: 100% in the key's 1x leg (baskets: equal-weight 1x legs, month-end resets) | universal: every variant must beat it to be eligible; SPA_c benchmark; non-inferiority tag |
| CTRL-LEV | the variant's maximum exposure e_max held throughout as its V1 mix with month-end resets (D1, D2, S1, S2, S3, F1-F5, C1, M1, M2: e = 2; D3, D7, C2: e = 3, which is 100% in the 3x fund; D6: e = 2.8). Y uses its parent's | "the same-leverage fund held throughout"; SPA_c benchmark |
| CTRL-MIX | constant exposure e-bar = the variant's mean target exposure over the window of the statistic, held as a V1 mix with month-end resets | primary control of D and S (Jensen, A3) |
| CTRL-RAND | random entries with matched time in market and holding time; see the two forms below | primary control of F and C; a kill for D and S (circular shift) |
| CTRL-TIME | the parent F add exited at the close of the T*-th session after entry, where T* = round(mean holding time of the Y variant in sessions), with the 1x re-buy at that close (the engine's `control_time_exit(T="match")` logic) | primary control of Y |
| CTRL-REXIT | each episode's add exits at a session drawn uniformly from 1 .. max_hold after entry; 999 draws (seed SEED) | Y kill: Y's mean episode excess must be at or above the median of the 999 draw means |
| CTRL-PERM | Y's realized holding times permuted across episodes; 999 permutations | reported (THEORY A.9's form) |

**CTRL-RAND for F and C.** This is the episode form: the expectation of random entries with matched holding time.

- For a holding horizon h and add structure (the same tranches, weights and re-buy), D(s) is the add's excess log
  growth over CTRL-1X when the add enters at close s and exits by the rule's own time exit (costs included).
- mu-hat_D(h) is the mean of D(s) over every session s of the window of the statistic with s + h in the window.
- The variant's statistic uses y_e = d_e - mu-hat_D(h_e) (section 10.2).
- Also reported: the engine's `control_random_entries` (999 draws; it permutes holding times and places them at
  random), with its upper-tail p.

**CTRL-RAND for D and S.** This is the circular-shift form, a kill and a report.

- The variant's executed exposure path is rotated by a uniform random offset in [252, n - 252] sessions; 999
  offsets, seed SEED.
- This keeps the time at each exposure and the spell lengths exactly, and breaks the alignment with the market.
- The variant's percentile among the 999 shifted excesses over CTRL-1X is reported. Below the median (p > 0.5)
  kills the variant (section 11.3), as draft A's K6.

---

## 8. Families and variants

General notes:

- The 22 variants are fixed. There is no tuning beyond this list.
- All exposure maps use V1 (section 5.1) with resets (section 5.2).
- The SPX 1x leg is the S&P 500 TR leg; the SPX 3x leg is `SPX_L+3`.
- "^GSPC" means Yahoo's S&P 500 price index closes.

### 8.1 Family D: the drag filter on the S&P 500 (7 variants)

**Mechanism.**

- By A1, holding exposure e costs (e^2 - 1) sigma^2 / 2 of extra drag over 1x. Variance clusters: on DEV the
  next-session S&P 500 volatility was 10.7% in the calm VIX state and 23.7% in the high state. A rule that lowers e
  when variance is high cuts the drag where it is large.
- It gains only if the premium does not rise in proportion to the variance (THEORY A.4 and 5.4).
- Forced traders matter only indirectly: their selling is part of what makes high-VIX states volatile.

**States** (fixed DEV cut points; THEORY section 9; reproduced in Appendix B):

- *VIX hysteresis.* state_t = 1 ("high") from a session whose VIX close is > 20.74 until a session whose VIX close
  is < 17.4. It is 0 ("calm") before any such session (`letf_engine.hysteresis`).
  - DEV 1990-2018: high on 43.5% of sessions, 87 changes (3.0 a year), 44 high spells.
- *VIX terciles.* low if VIX <= 14.79; mid if 14.79 < VIX <= 20.74; high if VIX > 20.74.
  - DEV terciles: 14.80 / 20.74 (THEORY registers 14.79). Changes: 23.4 a year.
- *Trend.* "above" iff the ^GSPC close is above the mean of the last 200 ^GSPC closes including t.
  - DEV: 75.3% of sessions above, 6.6 switches a year.
  - Next-session volatility 13.3% above and 28.1% below (THEORY s5 table).
- *RV21 hysteresis.* RV21_t = sqrt(252) x the standard deviation (ddof 1) of the last 21 daily log returns of the
  S&P 500 TR series (the `r_u` of `SPX_L+3.parquet`), including t.
  - "high" from RV21 > 0.1595 until RV21 < 0.1309: the DEV 1986-2018 two-thirds quantile and median. The one-third
    quantile is 0.1070. THEORY's ^GSPC price-based cuts are 0.1595 / 0.1310.
  - DEV: high on 40.2% of sessions, with next-session volatility 24.46% (calm 12.01%); 3.24 changes a year; 54 high
    spells.

**Variants.**

| Id | State | Exposure map | e_max | DEV window | DEV quarters | Notes |
|---|---|---|---|---|---|---|
| D1 | VIX hysteresis | calm 2, high 1 | 2 | 1990-01-03 .. 2018 | 116 | THEORY's primary timing candidate (F-VOL); the program's primary variant (reserved finalist slot, section 11.4) |
| D2 | VIX terciles | low 2, mid 2, high 1 | 2 | 1990-01-03 .. 2018 | 116 | changes only when the VIX crosses 20.74 (no hysteresis) |
| D3 | VIX terciles | 3 / 2 / 1 | 3 | 1990-01-03 .. 2018 | 116 | |
| D4 | trend | above 2, below 1 | 2 | 1986-01-02 .. 2018 | 132 | THEORY F-TREND |
| D5 | RV21 hysteresis | calm 2, high 1 | 2 | 1986-01-02 .. 2018 | 132 | a realized-volatility version of D1 that runs before 1990 |
| D6 | VIX terciles | half-Kelly: 2.80 / 1.25 / 0.375 | 2.8 | 1990-01-03 .. 2018 | 116 | f = 0.5 x Kelly by tercile 5.6 / 2.5 / 0.75 (THEORY 8.6); the high tercile is 0.375 in the 1x leg and 0.625 in T-bills |
| D7 | VIX hysteresis | calm 3, high 1 | 3 | 1990-01-03 .. 2018 | 116 | calm = 100% in the 3x fund |

**Trades.**

- State at decision close t; the V1 target is executed at close t + 1. Resets follow section 5.2.
- Turnover per state change at e from 2 to 1: 0.5 out of the 3x leg into the 1x leg.

**Power.** Formula at the assumed 5% premium, DEV state shares and volatilities, before costs (Appendix B,
`prereg_b_power.py` and `power_d4d5.py`; THEORY 8.6):

| Id | vs CTRL-1X: excess / TE / t_DEV | vs CTRL-MIX (e-bar): excess / TE / t_DEV / t_HO | Years for t = 2 against the mix |
|---|---|---|---|
| D1 | +1.34% / 8.0% / 0.91 | (1.562) +1.27% / 9.5% / 0.72 / 0.38 | 223 |
| D2 | +1.41% / 9.4% / 0.81 | (1.667) +1.43% / 10.4% / 0.74 / 0.39 | 211 |
| D3 | +2.11% / 12.9% / 0.88 | (2.000) +2.67% / 15.8% / 0.91 / 0.48 | 140 |
| D4 | +1.10% / 11.5% / 0.55 | (1.753) +1.40% / 10.9% / 0.74 / 0.36 | 240 |
| D5 | +1.15% / 9.3% / 0.71 | (1.598) +1.24% / 10.0% / 0.72 / 0.35 | 258 |
| D6 | +1.65% / 13.3% / 0.67 | (1.475) +1.53% / 17.8% / 0.46 / 0.24 | 544 |
| D7 | +2.05% / 16.0% / 0.69 | (2.124) +2.88% / 18.9% / 0.82 / 0.43 | 174 |

Net of costs, THEORY gives for D1 +1.13%/yr against fixed 1x (2.9 changes a year). The tercile maps keep +0.37%
(3/2/1) and +0.53% (2/2/1) after the repo's costs.

**Primary control and statistic.** CTRL-MIX; the daily statistic of section 10.2 (the smaller of the Newey-West and
quarter-clustered t). Mechanism check: next-session volatility in the high state (for terciles, the top tercile)
>= 1.5 x the calm (bottom) state's, on the same window.

### 8.2 Family S: spray baskets (3 variants)

**Mechanism.**

- Structural part (V3, not tested): a daily- or monthly-reset basket pays the quadratic drag on the basket's
  variance, L^2 sigma_p^2 / 2, not on the members' (A6).
- Tested part: whether D1's drag filter keeps its value on baskets whose members are less correlated than the
  S&P 500's sectors. On matched DEV dates the nine-sector basket's volatility was 18.01% against the S&P 500's 19.11%
  (THEORY verification). On DEV both baskets have the S&P 500's state structure: SPRAY-SEC 10.71% calm / 23.58% high,
  SPRAY-BROAD 11.22% / 24.27%.
- Why spray at all: under a per-fund cap of 25% (section 9.4) a single-index V1 book cannot hold more than
  exposure 1.0. A basket is the only way to hold leveraged exposure under that cap [LEARNED 4 lesson 9].

**Baskets.**

- SPRAY-BROAD: SPX, DJI, RUT, MID at 1/4 each, L_max 3.
- SPRAY-SEC: the nine Select Sector keys of section 4.1 at 1/9 each, L_max per member.

**Variants.**

| Id | Basket | State | Map | e_max | DEV window | DEV quarters |
|---|---|---|---|---|---|---|
| S1 | SPRAY-SEC | D1's VIX hysteresis (common) | calm 2, high 1 | 2 | 1998-12-22 .. 2018 | 80 |
| S2 | SPRAY-BROAD | D1's VIX hysteresis (common) | calm 2, high 1 | 2 | 1992-01-02 .. 2018 | 108 |
| S3 | SPRAY-SEC | each member's own RV21 hysteresis (cuts below) | member calm 2, member high 1 | 2 | 1999-01-26 .. 2018 | 80 |

**S3 cut points** (DEV 1999-01-25 .. 2018-12-31, 5,017 sessions; each member's RV21 on its own `r_u`; "high"
above the two-thirds quantile, "calm" below the median). DEV descriptive statistics of the resulting states, with
Kelly at the 5% prior:

| Member | On (p67) | Off (median) | Calm: share / next-session vol / Kelly | High: share / vol / Kelly | Changes a year |
|---|---|---|---|---|---|
| TECH | 0.2334 | 0.1731 | 0.606 / 15.16% / 1.96 | 0.394 / 36.15% / 0.38 | 1.51 |
| FIN | 0.2371 | 0.1772 | 0.593 / 15.90% / 1.78 | 0.407 / 42.62% / 0.28 | 2.01 |
| ENERGY | 0.2540 | 0.2150 | 0.590 / 19.61% / 1.17 | 0.410 / 35.24% / 0.40 | 3.47 |
| HEALTH | 0.1718 | 0.1411 | 0.584 / 13.00% / 2.66 | 0.416 / 23.21% / 0.93 | 3.52 |
| INDU | 0.1980 | 0.1578 | 0.589 / 14.31% / 2.20 | 0.411 / 27.80% / 0.65 | 2.61 |
| MATERIALS | 0.2313 | 0.1887 | 0.593 / 17.13% / 1.53 | 0.407 / 31.55% / 0.50 | 3.01 |
| UTIL | 0.1729 | 0.1460 | 0.602 / 13.52% / 2.46 | 0.398 / 24.34% / 0.84 | 3.92 |
| DISC | 0.2130 | 0.1635 | 0.615 / 14.20% / 2.23 | 0.385 / 30.78% / 0.53 | 1.81 |
| STAPLES | 0.1456 | 0.1166 | 0.602 / 10.43% / 4.14 | 0.398 / 20.04% / 1.12 | 2.41 |

Every member's high/calm volatility ratio is between 1.79 and 2.68, so the mechanism check passes on DEV for every
member (descriptive). Every calm-state Kelly is at least 1.17, so e = 2 satisfies V2.

**Power** (formula, D1's map on the baskets' DEV inputs, before costs):

| Id | vs CTRL-1X | vs CTRL-MIX |
|---|---|---|
| S1 | +1.25% / TE 7.8% / t_DEV 0.72 (20 years) | (e-bar 1.525) +1.25% / 9.3% / 0.60; HOLDOUT t 0.38 |
| S2 | +1.26% / 8.5% / 0.77 (27 years) | (1.573) +1.30% / 9.8% / 0.69; HOLDOUT t 0.37 |
| S3 | not computed: member states differ | |

**Primary control and statistic.** As family D, with the basket's CTRL-MIX. Mechanism check: the basket's
next-session volatility ratio, high state over calm, is at least 1.5. For S3 the check is on each member's own
states, and at least 7 of 9 members must pass.

**Reported structural check (V3, not selectable).** The basket at constant e-bar is compared with the equal-weight
average of its members, each held alone at e-bar, both with month-end resets. Expected sign: positive (L^2 gamma*).

### 8.3 Family F: liquidity to forced sellers (5 variants)

**Mechanism.**

- At the close of a large down day, leveraged funds must sell L(L - 1) |R| A (THEORY (7.2)). CTAs, momentum
  traders and volatility ETPs also sold in the February 2018 episode (BIS, quoted in THEORY 7.4).
- By (7.1), whoever buys at that close is paid a concession that grows with the flow and the variance (P1, P2).
- The repo's priors are weak: market-wide dips were beta, and the Kelly-sized dip rule T10 lost on HOLDOUT
  [LEARNED 3.4, 4 lesson 8].
- At index level the effect is unknown. Hurdle per episode at the top-tercile volatility: 0.37% at the repo's costs
  (0.10 of the 5-session SD) on the index's 5-session return over T-bills; 0.43% (0.12 SD) on the raw index return
  [THEORY A.8].

**Base book and the add.**

- The base book is 100% in the key's 1x leg: SPX for F1-F4, NDX for F5.
- *Add.* At the entry close, sell 0.5 of the book's 1x holding and buy the 3x leg with the proceeds, which gives
  e = 2 (V1). The add is not reset while it is open.
- *Exit.* At the exit close, sell the whole 3x holding and buy the 1x leg with the proceeds.
- *Episodes.* A trigger at decision close t starts an episode only if no trigger occurred on sessions t - 20 .. t - 1
  (a chained 20-session gap). Later triggers in the chain never add, and there is no stacking.
- *Timing.* Entry at close t + 1 (primary) or t (secondary). The time exit is at the close of the 5th session after
  entry.

**Variants.** DEV episode counts are trigger frequencies, chained at 20 sessions (Appendix B).

| Id | Trigger at decision close t | Book | DEV episodes (window) | Episodes in the F common window (1990+) | From 1993-02-01 |
|---|---|---|---|---|---|
| F1 | ^GSPC close-to-close return <= -3% | SPX | 37 (1986-2018; 91 trigger days) | 30 | 28 |
| F2 | VIX close > 30 | SPX | 24 (1990-2018; 585 days above 30) | 24 | 22 |
| F3 | ^GSPC close-to-close return <= -2% | SPX | 75 (1986-2018; 287 trigger days) | 64 | 59 |
| F4 | F1's trigger; the add is staged in 3 tranches | SPX | 37 | 30 | 28 |
| F5 | ^NDX close-to-close return <= -4.5% | NDX | 27 (1986-2018; 86 days); 17 from 1999-03-10 | n/c | n/c |

**F4's tranches.** At closes t + 1, t + 2 and t + 3, sell 1x worth 1/6 of the book value at that close and buy the
3x leg. Each tranche exits at the close of the 5th session after its own entry (t + 6, t + 7, t + 8), and its 3x
holding is sold into the 1x leg. Mechanism: A7. After a 3% fall exposure 2 is over-bet at the prior premium, so a
ramp should beat the immediate entry, unless the concession is paid on the first session. The paired difference of
F4's and F1's episode excesses is reported as the staging contrast.

**F5's threshold.** -4.5% is -3% scaled by the DEV volatility ratio 26.27% / 18.08% = 1.453 (which gives 4.36%),
rounded. The frequency-matched threshold would be 4.41%. Alternatives seen (not registered): -4% gives 43 episodes,
-5% gives 21. F5's pre-2004 NDX total return understates dividends (R12). F5 is reported separately for episodes
before and after 2006.

**Power** (THEORY 8.4; the Holm-K threshold z = 3.080 is from Appendix B):

| Id | DEV n | Detectable per-episode Sharpe ratio at t = 2 (single test) | At Holm over K = 22 (z 3.080) | Pooled with HOLDOUT (about n) |
|---|---|---|---|---|
| F1 | 37 | 0.33 | 0.51 | about 46: 0.45 |
| F2 | 24 | 0.41 | 0.63 | about 30 (6.5 HOLDOUT episodes per THEORY 8.4) |
| F3 | 75 | 0.23 | 0.36 | about 93: 0.32 |
| F4 | 37 | 0.33 | 0.51 | about 46 |
| F5 | 27 | 0.38 | 0.59 | not estimated |

An AR(1) reversal of -0.08 would give a per-episode Sharpe ratio of about 0.17 [THEORY A.8]. F can be "tested" only
if the concession is several times larger than that.

**Trigger depth and the HOLDOUT bar (F3).** The owner's rule needs 12 HOLDOUT episodes (T1). Chained S&P 500
down-day triggers on DEV (B.12; expected HOLDOUT count = DEV rate x 7.9 years; P from a Poisson count):

| Trigger | Trigger days | DEV episodes (1986 / 1990 / 1993-02-01) | Expected HOLDOUT episodes | P(at least 12) |
|---|---|---|---|---|
| down 2% (F3) | 287 | 75 / 64 / 59 | 18.0 | 0.94 |
| down 2.5% (not registered) | 153 | 51 / 44 / 40 | 12.2 | 0.56 |
| down 3% (F1) | 91 | 37 / 30 / 28 | 8.9 | 0.18 |

- F3 is the same forced-flow channel as F1 at a lower threshold, which is also draft A's B1 trigger. A 2% fall
  forces 2/3 of a 3% fall's closing sales per dollar of fund assets (7.2), so by P1 the concession per episode
  should be smaller; F1 against F3 is the depth contrast. F3's trigger days include every F1 trigger day.
- F3 is the only F variant that can meet T1. On HOLDOUT's expected 18 episodes, even odds at the first Holm step
  over K = 22 need a per-episode Sharpe ratio of about 0.86 (B.12).
- F3 replaced an earlier VIX-jump trigger (the VIX up 30% in a session) before any DEV number: that trigger's
  forced trader, volatility-control funds, is documented by no source read (THEORY V.7), and it could not meet T1
  (25 DEV episodes).

**Primary control and statistic.** CTRL-RAND (episode form); the episode t of y_e = d_e - mu-hat_D (section 10.2).

**Mechanism checks (reported):**

- the rank correlation of y_e with |trigger return| (P1) and with the VIX at the trigger (P2);
- the depth contrast (P1): F3's episodes whose trigger return is between -3% and -2% against those at -3% or
  below;
- y_e by period, 1986-2005, 2006-2018 and HOLDOUT (P3);
- the ProShares-estimated forced flow per episode, the sum over the 24 funds in data/raw/letf/aum of
  L(L - 1) |R| A, with y_e against it (DEV episodes from 2006, HOLDOUT).

For "tested", the pooled rank correlation with the VIX must not be negative (section 12.4, T10).

### 8.4 Family Y: a take-profit inside F (3 variants)

**Mechanism.**

- By Wald (A4) a target only changes the time in the market unless returns depart from i.i.d. after entry.
- If F's concession reverts quickly, a target captures it and frees the add's capital early.
- Synthetic evidence at 3x [THEORY 4.3]: OU-level reversion +4.24%/yr over the time-matched control; momentum
  -1.04%; GBM 0.
- On single names 0 of 23 exit rules beat their controls [LEARNED 0].

**Variants.** DEV from 1993-02-01: real intraday fills from SPY bars.

| Id | Parent entries | Exit of the add's 3x leg | Max hold | DEV episodes |
|---|---|---|---|---|
| Y1 | F3 | take-profit +7.5% on the 3x leg (about +2.5% on the index, THEORY 4.4); else time exit | 5 sessions | 59 |
| Y2 | F2 | take-profit +7.5%; else time exit | 5 sessions | 22 |
| Y3 | F1 | bracket: take-profit +20% (about +6.3% on the index), stop -15% on the close (about -5.3%); else time exit | 30 sessions | at most 28 |

- **After a take-profit fill,** the proceeds buy the 1x leg at that session's close. Implementation is two-pass:
  the 3x leg's exits first, then the 1x leg's targets (IMPL-3).
- **Y3 takes an F1 episode only if no Y3 add is open at its entry close.** There is no stacking. The bracket is the
  owner's literal "sell at x percent up" with a risk stop, at a swing horizon. Under the OU model at 3x the two
  barriers roughly offset (THEORY 4.3), so its prior is near zero. It is registered because it is the F + y shape
  the owner named, and it supplies the LIVE three-barrier probability (section 13).

**Primary control and statistic.** CTRL-TIME; the episode t of y_e = d_e(Y) - d_e(CTRL-TIME), paired by episode
over the union of the two exit windows.

**Y-specific kills:**

- mean y_e <= 0;
- Y's mean d_e below the median of the 999 CTRL-REXIT draw means;
- its parent F variant killed.

### 8.5 Family C: the turn of the month (2 variants)

**Mechanism.**

- Prices are pushed below fair value before month-end payment dates and recover after: "temporary increases in the
  costs of debt and equity capital that coincide with key dates associated with month-end cash needs" (Etula et
  al.).
- McConnell and Xu found no volume or flow evidence, so the cause is unsettled. They measured 0.15% a day in the
  4-day window, 1926-2005.
- After publication expect 42% of the size (P3) [THEORY 7.5, 8.5].

**Window.** Entry at the close of the month's second-to-last session; exit at the close of the next month's third
session. That is 4 sessions held: the month's last session and the next month's first three. DEV count: 156 clean
windows (exits 2006-01-03 .. 2018-12-31), 192 windows exiting 1990-2005, 4 sessions each (Appendix B).

**Variants** (on the SPX base book; the add as in F, with the C window instead of the trigger):

| Id | Exposure inside the window | Trades |
|---|---|---|
| C1 | 1 -> 2 | sell 0.5 of 1x, buy 3x; reverse at the exit |
| C2 | 1 -> 3 | sell all 1x, buy 3x; reverse at the exit |

**Power and costs** [THEORY 8.5, corrected in its verification for financing and the forgone premium]:

- Clean DEV t: 3.29 at the published size, 1.38 at 42%.
- Pooled with HOLDOUT (251 windows): 4.17 and 1.75.
- HOLDOUT alone (95 windows): expected t 2.56 and 1.08; power at the first Holm step over K = 22 about 0.28 and 0.02
  (B.11). "Tested" is read on HOLDOUT (T2), so C has a real chance only at or near the published size.
- Net 1 -> 2: -0.45%/yr at the repo's costs and 42% of the size; +0.99% at the low-cost case.
- Net 1 -> 3: -1.53% and +1.35%.

So C passes Holm-K (z 3.080) only near the published size.

**Primary control and statistic.** CTRL-RAND (the same 4-session add at random entries over the window of the
statistic); the episode t of y_m = d_m - mu-hat_C on clean windows.

**Reported only:**

- the 1990-2005 windows (inside the published sample, so not independent evidence);
- the window's mean daily index excess return against other days (McConnell-Xu's comparison) by period.

THEORY's companion rule F-REB (pension rebalancing) is not registered (section 14), so C is estimated alone.

### 8.6 Family M: meta-labeling of C1's entries (2 variants)

**Why this family.** The task allows machine learning only as a small meta-labeling family. Meta-labeling needs
many labeled entries. C1 has 348 DEV windows (1990-2018) against F1's 37, so the primary rule is C1.

**Features.** Ten features at the close of the session before the entry session, so they are available before a
3:25 p.m. decision:

| # | Feature |
|---|---|
| 1 | VIX close |
| 2 | VIX month-to-date log change: ln(VIX / the VIX at the previous month's last close) |
| 3 | ^GSPC month-to-date log return |
| 4 | RV21 of the S&P 500 TR (as D5) |
| 5 | ^GSPC / SMA200 - 1 |
| 6 | T-bill rate rf |
| 7 | quarter-end flag (the window's month is March, June, September or December) |
| 8 | December flag |
| 9 | ^TNX month-to-date change, in yield points |
| 10 | ^GSPC 5-session log return |

**Label.** 1 if the C1 add's window excess d_m > 0, else 0.

**Purged walk-forward inside DEV.**

- Test years 1996 .. 2018. The test windows of year Y are the windows whose exit session falls in Y. For test
  year Y, the model is fitted once before Y's first test window.
- Training set: every window whose exit session is at least 5 sessions (the embargo) before that first test
  entry.
- The first fit trains on the 72 windows that exit in 1990-1995.
- Predictions for 1996-2005 are reported only. The tests use the 156 clean windows that exit in 2006-2018.

**Variants.**

| Id | Model (fixed settings) |
|---|---|
| M1 | `sklearn.ensemble.HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=20261218)` |
| M2 | PyTorch MLP 10-16-16-1: Linear-ReLU-Dropout(0.1)-Linear-ReLU-Dropout(0.1)-Linear; BCEWithLogitsLoss; AdamW(lr=1e-3, weight_decay=1e-3); 300 full-batch epochs |

M2's further settings:

- inputs standardized with the training fold's mean and SD;
- 5 seeds, 20261218 + k for k = 0..4, with the predicted probabilities averaged;
- `torch.use_deterministic_algorithms(True)` and `torch.set_num_threads(2)`; eval mode for prediction;
- runs in /home/user/.venv-torch.

**Decision.** Take C1's entry iff the predicted probability is at least 0.5. Otherwise skip the add, so the book
stays at 1x through the window.

**For HOLDOUT and LIVE,** the model is fitted once on every DEV window that exits by 2018-12-31, with the same
embargo, and is then frozen. Its sha256 goes into FINALISTS.json. There is no refit on HOLDOUT or LIVE data.

**Primary control and statistic.** C1 on the same months. Delta_m = d_m(M) - d_m(C1), which is -d_m on skipped
months and 0 otherwise. The statistic is the episode t of Delta_m over the clean windows.

**Episodes.** M's independent decisions with information are the skipped windows, so M needs at least 12 skipped
clean windows.

**M-specific kills:**

- out-of-fold AUC on the clean windows <= 0.5;
- mean Delta <= 0;
- fewer than 12 skipped windows;
- an out-of-fold take share outside [0.1, 0.9];
- Delta below the 90th percentile of a placebo: 999 random skip sets with the same number of skips per test year,
  seed SEED.

**Eligibility also requires** the M-filtered rule's mean of (d_m - mu-hat_C) over the taken windows to be > 0, so
the filtered rule must itself beat random adds.

### 8.7 K

| Family | D | S | F | Y | C | M | K |
|---|---|---|---|---|---|---|---|
| Variants | 7 | 3 | 5 | 3 | 2 | 2 | **22** |

The limit is 60. Draft B uses 22 because, by THEORY 8.1, the expected best null Sharpe ratio grows with K: 0.36/yr
on 29 DEV years at K = 22, against 0.27 at K = 10. Most of the families' power is already below that.

---

## 9. Sizing layer

### 9.1 Kelly by state

- K_s = `theory_letf.kelly_leverage(mu = rf + p0, sigma = sigma_s, r = rf, spread = s)`, with the kink at L = 1:
  - p0 = 5%/yr, the premium prior;
  - rf = 3%;
  - s = 0.5%, the spread on borrowed exposure;
  - sigma_s = the DEV next-session volatility of state s.
- This is a heuristic on an assumed premium, not an estimate (THEORY verification).

| State set | Kelly by state at the 5% prior |
|---|---|
| VIX hysteresis (S&P 500) | calm 3.96, high 0.89 |
| VIX terciles (S&P 500) | 5.68 / 2.43 / 0.75 (THEORY's rounded 5.6 / 2.5 / 0.75 define D6) |
| Trend (S&P 500) | above 2.56, below 0.63 |
| RV21 hysteresis (S&P 500) | calm 3.12, high 0.84 |
| SPRAY-SEC under D1's states | calm 3.92, high 0.90 |
| SPRAY-BROAD under D1's states | calm 3.58, high 0.85 |
| S3 members | section 8.2 table |

### 9.2 V2 check (always-on maps)

The ceiling in each state is min(3, max(1, 2 K_s)):

| State set | Ceiling by state | Maps checked |
|---|---|---|
| VIX hysteresis | calm 3, high 1.78 | D1 (2, 1), D7 (3, 1) |
| VIX terciles | 3, 3, 1.50 | D2 (2, 2, 1), D3 (3, 2, 1), D6 (2.80, 1.25, 0.375) |
| Trend | above 3, below 1.26 | D4 (2, 1) |
| RV21 hysteresis | calm 3, high 1.68 | D5 (2, 1) |
| SPRAY-SEC, SPRAY-BROAD under D1's states | calm 3, high 1.80 / 1.70 | S1, S2 (2, 1) |
| S3 members | calm min(3, 2 K_calm): ENERGY 2.34 (the tightest), FIN 3, all others 3; high at least 1 | S3 (2, 1) |

All pass.

**Episodic adds are exempt.** F, Y, C and M raise exposure to 2 or 3 in states where Kelly at the prior is below 1.
Their hypothesis is a conditional premium far above the prior, and their tests charge the extra drag inside each
episode's excess, d_e. The realized fraction of Kelly is reported for every variant. Open question 6 covers this
waiver.

### 9.3 Fractional Kelly, f = 0.5 (fixed)

Used in exactly three places:

- (a) D6's map, e_s = f x K_s by VIX tercile.
- (b) The ceiling of section 9.2, which is 2 x Kelly, the zero-growth point, i.e. four times f x Kelly.
- (c) The LIVE stake of a promoted episodic variant (F, Y, C or M) once it reaches "sized" (section 13.6):
  - exposure inside an episode = min(e_reg, max(1, f x k-hat)), where e_reg is the registered exposure (2 or 3);
  - k-hat = shrink x m-hat / v-hat;
  - m-hat and v-hat are the pooled DEV + HOLDOUT mean and variance of the episode's index excess return (the sum of
    r_u - rf over the add's sessions);
  - shrink = t^2 / (1 + t^2), with t the pooled episode t of m-hat (Thorp's shrink [LEARNED 3.8]).
  - k-hat is computed once, at promotion, from frozen numbers, and is never re-estimated from LIVE data without a
    new registration.
  - Always-on variants keep their registered maps.

### 9.4 Per-fund cap of 25% of the book (reported variant "cap25")

- Every finalist and S1-S3 are also run with `Book(fund_cap=0.25)`. Excess weight is held in T-bills, the engine's
  cap.
- Reported on DEV and HOLDOUT; never used for selection or labels.
- A single-index V1 book under the cap can hold at most exposure 1.0 (25% in the 1x leg, 25% in the 3x leg, 50% in
  cash). The spray baskets are unaffected. The largest fund weight is 1/8 in SPRAY-BROAD at e = 2 (1/4 at e = 3),
  and 1/9 in SPRAY-SEC.
- Splitting the same index across issuers (UPRO and SPXL, SPY and other 1x funds) would restore exposure under the
  cap. That is not registered (open question 13).

### 9.5 Spray (V3)

The basket rules are those of section 5.4: equal weights, V1 per member, resets at month-ends and state changes,
and no correlated duplicates.

---

## 10. Inference

### 10.1 Episodes and the minimum count

| Family | Episode (independent unit) | Minimum |
|---|---|---|
| D, S | calendar quarter. A quarter with fewer than 40 sessions inside the window is merged with its neighbour inside the window. State cycles (a high spell plus the following calm spell) are reported | 12 on DEV (kill K2); 12 on HOLDOUT, episodes wholly inside it ("tested", T1); 12 in LIVE ("sized") |
| F | a chained trigger episode (section 8.3); the episode's regime is the state at the trigger close | same |
| Y | the parent's episodes taken by the variant | same |
| C | a turn-of-month window, assigned by its exit session | same |
| M | a turn-of-month window; at least 12 skipped windows | same |

### 10.2 Primary statistics, with one-sided p-values (H1: the variant beats its primary control)

**D and S.** x_t = l_t(variant) - l_t(CTRL-MIX).

- t_NW = mean(x) / SE_NW, Newey-West with 21 lags (Bartlett), as `letf_engine.excess_stats(nw_lags=21)`; p_NW
  from the normal.
- t_Q = mean(X_q) / (sd(X_q) / sqrt(n_q)), where X_q is the sum of x_t over quarter q; p_Q from Student t with
  n_q - 1 df.
- **p = max(p_NW, p_Q)**, so the weaker of the two decides.

**F.** y_e = d_e - mu-hat_D(h), where d_e is the sum of x_t (variant minus CTRL-1X) over the episode's sessions,
from the entry close to the last exit close, costs included.

- t = mean(y_e) / (sd(y_e) / sqrt(n_e)); p from Student t with n_e - 1 df.

**Y.** y_e = d_e(Y) - d_e(CTRL-TIME), paired. Same t.

**C.** y_m = d_m - mu-hat_C. Same t, clean windows only.

**M.** Delta_m (section 8.6). Same t, clean windows only.

**Without the most influential episode.** The statistic is recomputed after dropping the single episode (quarter,
trigger episode or window) with the largest positive contribution to the mean. The owner's promotion rule needs
t >= 2 here [PREREG_P section 10].

### 10.3 Bootstrap settings

- Stationary bootstrap (Politis-Romano), `src/fearsignal/spa.py`, with mean block length:
  - 21 sessions for D, S, F, C and M daily series;
  - 63 for Y (at least twice Y3's 30-session horizon) [LEARNED 4 lesson 12: blocks at least as long as the horizon].
- B = 9,999 for confidence intervals (`letf_engine.excess_stats_many(..., B=9999)`; the engine's default is
  2,000), as draft A. Seed SEED = 20261218.
- Episode bootstrap (F, Y, C, M; and the quarter sums of D and S): i.i.d. resampling of episodes, B = 9,999, 90%
  percentile interval, reported.
- Newey-West sensitivity: 63 lags.

### 10.4 Multiple testing over K = 22

- **Holm across all 22 variants,** at alpha* = 1 - Phi(2) = 0.02275 one-sided, which is the owner's "t >= 2 after
  the correction".
  - First-step z = 3.080, as Bonferroni at K = 22.
  - On DEV, Holm is computed and reported as a screen; it is not a kill.
  - At the HOLDOUT read it decides "tested" twice (section 12.4): on the HOLDOUT-only p-values (T2) and on the
    pooled DEV + HOLDOUT p-values (T7), with non-finalists entered at p = 1 in both. Section 12.5 shows this is
    conservative.
  - With Student-t p-values, the first-step t threshold is 4.005 at 11 df, 3.362 at 31 and 3.168 at 94 (B.11).
  - Holm z thresholds for the 5 finalist slots at K = 22: 3.080, 3.066, 3.052, 3.036, 3.020.
- **Benjamini-Hochberg** at q = 0.10 on the same p-values: secondary, reported.
- **Effective number of trials** (`multitest.effective_trials`): reported. D1, S1 and S2 share the VIX state, and
  F1, F4 and Y3 share F1's trigger; F3 and Y1 share F3's, whose trigger days include every F1 trigger day.

### 10.5 Deflated Sharpe ratio at K = 22

- For each variant, z_t is its daily primary-excess series:
  - D, S: x_t against CTRL-MIX.
  - F: x_t against CTRL-1X minus mu-hat_D / h on each of the episode's h sessions. C likewise, with mu-hat_C / 4.
  - Y: against CTRL-TIME.
  - M: Delta.
- DSR = `multitest.deflated_sharpe(z, sr_trials, N=22)`, where sr_trials holds the 22 DEV daily Sharpe ratios of
  the z series.
- Expected best null Sharpe ratio at K = 22 (THEORY 8.1): 0.36/yr on 29 DEV years, 0.34 on 33, 0.69 on the 7.9
  HOLDOUT years, 0.30 pooled (40.9 years).
- DSR and the PSR against 0 are reported for every variant.

### 10.6 PBO by CSCV, S = 16

`multitest.pbo_cscv(M, S=16)` on the matrix of z series (sessions x variants):

- for each family with more than one variant, on its common window (section 2.1);
- and globally (22 variants, 1999-01-26 .. 2018-12-31).

All on DEV.

### 10.7 White's Reality Check and Hansen's SPA

- `spa.spa_calibrated(d, block=21, B=999, R=999, variance="sb", studentize="fixed", seed=SEED)`.
- d is the matrix of daily l_t(variant) - l_t(benchmark), with two benchmarks: **CTRL-1X**, and **CTRL-LEV** (the
  same-leverage holding).
- Run per family on its common window, and globally on the global window.
- Reported:
  - p_c_calibrated, the decision value;
  - the raw p_c;
  - White's p (SPA_u, `letf_engine.reality_check`);
  - SPA_l;
  - alpha_nominal_05.
- The calibrated test's actual level is about 6-7% at a nominal 5% on this project's data (`spa_calibrated`
  docstring). Its size and power at B = R = 999 were not checked (THEORY 8.2), so single-test power figures are
  upper bounds.
- StepM (`multitest.stepm`, alpha 0.10) is reported per family.

### 10.8 Non-inferiority tag (D and S)

- Pooled DEV + HOLDOUT, against CTRL-1X, margin 2%/yr.
- Pass iff Delta g - 1.645 x SE_NW(21) x 252 > -0.02.
- P(pass) per THEORY A.4: 0.77 if D1's net excess is as assumed, 0.45 if zero, 0.05 at -2%. A pass shows no harm,
  not a gain.

### 10.9 Regimes reported for every variant (and required of every finalist)

- **Calm vs volatile.**
  - From 1990: the VIX close at the decision close; volatile if > 20.74, calm otherwise.
  - Before 1990: volatile if RV21 > 0.1595.
  - F and Y episodes take the regime at the trigger close.
- **Further tables:** VIX terciles; D1's hysteresis states; trend state (above or below the 200-session average);
  the engine's rate regimes (`regime_labels_rate`).
- Each cell shows sessions, independent episodes, the excess and its t.
- A cell with fewer than 5 episodes is shown but not tested.
- For F and Y, most triggers fall in the volatile state (F2's by construction), so their regime condition uses the
  trend state at the trigger (THEORY A.8: "its sign in each trend state"). The calm and volatile split is still
  reported for every F and Y variant, and any cell with at least 5 episodes is held to the sign rule in E2 and T5
  as well.

---

## 11. DEV procedure, kill rules and finalists

### 11.1 Before any DEV number

1. Build IMPL-1 .. IMPL-10 (section 15) and pass their tests.
2. Run the engine's `future_perturbation_check` on every variant. Any look-ahead is fixed before any DEV number is
   read. A variant that cannot be fixed is dropped and still counts in K.
3. Record the code commit and the data manifest sha256 (`data/raw/letf/manifest.json`) in the registry header.
4. Register the 22 specs (Appendix A) with `evaluate_trial(window="DEV")`.
   `count_trials(window="DEV", family=...)` must return exactly the per-family counts of section 8.7.

### 11.2 The DEV runs

- All 22 variants under the primary convention, with:
  - every control;
  - secondary metrics;
  - regimes;
  - the secondary convention;
  - twice and low costs;
  - the sensitivities R9, FIN, NW 63, block 63 and cap25.
- Then PBO, SPA_c, DSR, Holm and BH.
- **Bugs found after DEV numbers are seen:** fix, rerun all 22, report both runs and the difference. A fix that
  changes a spec is a new trial (K + 1) and is disclosed.

### 11.3 Kill rules on DEV (any one kills)

**Universal:**

- K0: fails the future-perturbation check (gate).
- K1: the book is wiped.
- K2: fewer than 12 independent episodes in the variant's window.
- K3: the excess over CTRL-1X is <= -2%/yr, or the primary t is <= -2.

**Family-specific:**

| Family | Kill |
|---|---|
| D, S | excess over CTRL-MIX <= 0; or the mechanism check fails (volatility ratio < 1.5; S3: fewer than 7 of 9 members pass); or the circular-shift p > 0.5 (section 7) |
| F | mean y_e <= 0; or the mean excess over CTRL-1X <= 0 (the add loses against not adding) |
| Y | mean y_e <= 0; below the CTRL-REXIT median; or the parent F variant killed |
| C | mean y_m <= 0 on the clean windows |
| M | AUC <= 0.5; mean Delta <= 0; fewer than 12 skipped windows; placebo percentile < 90%; out-of-fold take share outside [0.1, 0.9] (degenerate filter, as draft A's K8) |

### 11.4 Eligibility and finalists

A variant is **eligible** if it survives the kills and:

- E1: its excess over its primary control is > 0 at twice the costs;
- E2: its sign over the primary control is positive in calm and in volatile regimes (F and Y: also in both trend
  states);
  cells with fewer than 5 episodes are exempt but reported;
- E3: its t without the most influential episode is > 0;
- E4: its excess over CTRL-1X is > 0 under the primary convention;
- E5: its primary DEV one-sided p is <= 0.10, as draft A's screen for superiority candidates. D1's reserved slot is
  exempt from E5 only: D1 goes to HOLDOUT for the non-inferiority tag and the mechanism check (THEORY A.4), and it is
  "tested" only if it meets every condition of section 12.4.

**Finalists.** At most 5:

- at most 2 per family;
- D1 takes a reserved slot if eligible;
- the other eligible variants are ranked in two groups. First, those whose projected HOLDOUT episode count (the DEV
  rate x 7.9 years; for M, the DEV out-of-fold skip share x 95 windows) is at least 12: D, S, F3, Y1, C, and M if
  its projection reaches 12. Then the rest: F1, F2, F4, F5, Y2 and Y3, which can be
  at best "promising" on HOLDOUT (T1) and are read so that their LIVE log starts from a frozen, HOLDOUT-checked
  spec;
- within each group, by DEV p (smallest first), with ties broken by DSR;
- if a family's PBO > 0.5, at most 1 finalist comes from it and its label is capped at "promising";
- if none is eligible, there is no HOLDOUT read of any rule. Only V4 tracking and the structural reports go ahead.

**Freeze.** `research/fy/results/FINALISTS.json` records:

- the ids and spec hashes;
- the engine version;
- the code commit;
- the data manifest sha256;
- this pre-registration's frozen sha256;
- M's model hashes;
- the HOLDOUT data source of each finalist (section 6.2).

---

## 12. The single HOLDOUT read

### 12.1 Order

1. Freeze FINALISTS.json. This opens the guard.
2. V4 tracking checks for every actual fund the finalists use. These numbers are computed and written before any
   performance number.
3. One run per finalist from its DEV start to HO_END (2026-11-27), primary convention, primary data source;
   then the secondary source; then the sensitivities.
4. Write the HOLDOUT report.

No rerun with a change is allowed. A bug found after the read is fixed, the read is repeated, and both results and
the fix are published. The label is the lower of the two.

### 12.2 What is computed (per finalist)

- HOLDOUT-only and pooled (DEV + HOLDOUT) primary statistics, episode counts, and t without the most influential
  episode.
  - HOLDOUT-only statistics use the sessions 2019-01-02 .. 2026-11-27 and the episodes wholly inside them. The run
    itself starts at the variant's DEV start, so states, averages and positions are defined on 2019-01-02.
  - CTRL-MIX's e-bar and the random-entry expectations (mu-hat_D, mu-hat_C) are computed over the window of each
    statistic: HOLDOUT for the HOLDOUT-only statistic, the pooled window for the pooled one.
  - For D and S, the HOLDOUT-only p is max(p_NW, p_Q) on HOLDOUT sessions and HOLDOUT quarters.
- The controls and secondary metrics of sections 1.3 and 7.
- The regime tables (section 10.9).
- The 2019-21 and 2022-26 split.
- **Consistency z** = (m_HO - m_DEV) / sqrt(se_HO^2 + se_DEV^2), on the primary statistic's scale (daily mean with
  NW SE for D and S; episode mean and SE for the others).
- Holm over K = 22 with non-finalists at p = 1, on the HOLDOUT-only p-values and on the pooled p-values; BH on
  both.
- Pooled DSR at K = 22.
- The calibrated SPA_c across the finalists against CTRL-1X and CTRL-LEV, on HOLDOUT (decision, T9) and pooled
  (reported).
- The mechanism checks.
- The non-inferiority tag (D, S).
- **Reported only:**
  - HOLDOUT-only Holm across the finalists alone (m = number of finalists, less strict than T2); with 5 finalists
    the step-down thresholds are z = 2.608, 2.531, 2.428, 2.278, 2.000;
  - the secondary data source;
  - V4;
  - the sensitivities: lag 0; twice and low costs; R9; FIN; the normal-prior and own costs
    (`load_synth(cost=c_own)`); cap25; `intraday_ruin=False`; Y's take-profit at 5% and 10%; F's hold at 3 and 10
    sessions; block 63; c1 = 0.25%/yr.

### 12.3 What HOLDOUT can and cannot show

- About 9 HOLDOUT episodes for F1, 6.5 for F2 (THEORY 8.4) and 18 for F3 (B.12); about 32 quarters; 95 clean
  turn-of-month windows.
- HOLDOUT alone cannot meet the owner's 12-episode bar for F1, F2, F4, F5, Y2 and Y3, and cannot detect an
  always-on gain below about 7%/yr (THEORY 8.3). F3 and Y1 expect about 18 HOLDOUT episodes (B.12).
- At the first Holm step over K = 22, HOLDOUT power is about 0.28 for C at the published size, 0.02 at 42% of it,
  and below 0.01 for D (B.11). F3 needs a HOLDOUT per-episode Sharpe ratio of about 0.86 for even odds (B.12).
- This draft nevertheless reads the owner's rule on HOLDOUT episodes, as draft A does. A pooled label would rest
  mostly on the DEV sample that chose the finalists. The pooled test stays valid (section 12.5), but its estimate
  carries the winner's curse, and the owner's rule is about evidence that was not used for selection.
- The pooled statistics are required as well (T7) and reported. THEORY's own registrations appear as reported
  results: F-FEAR's DEV test with a HOLDOUT sign check (THEORY A.8), and F-VOL's pooled non-inferiority as the
  "non-inferior" tag (THEORY A.4).

### 12.4 Labels

**"tested"** requires all of (at least as strict as draft A's (a)-(f)):

| # | Condition |
|---|---|
| T1 | at least 12 independent HOLDOUT episodes, each wholly inside 2019-01-02 .. 2026-11-27 (D, S: quarters; F, Y: trigger episodes; C: windows; M: skipped windows) |
| T2 | HOLDOUT-only one-sided p, Holm-adjusted over K = 22 with non-finalists at p = 1, <= alpha* = 0.02275 (the owner's t >= 2 after the correction) |
| T3 | HOLDOUT t >= 2 without the most influential HOLDOUT episode |
| T4 | HOLDOUT excess over the primary control > 0 at twice the costs |
| T5 | HOLDOUT sign over the primary control positive in calm and in volatile regimes (F, Y: also in both trend states); cells with fewer than 5 HOLDOUT episodes exempt but reported |
| T6 | consistency z >= -2 |
| T7 | pooled DEV + HOLDOUT: p Holm-adjusted over K = 22 with non-finalists at p = 1 <= alpha*; t >= 2 without the most influential episode; DSR >= 0.95 |
| T8 | the family's DEV PBO <= 0.5 |
| T9 | calibrated SPA_c across the finalists on HOLDOUT against CTRL-1X: p_c_calibrated <= 0.05; and the finalist's own HOLDOUT excess over CTRL-1X > 0 |
| T10 | mechanism check: D and S HOLDOUT volatility ratio >= 1.5; F pooled rank correlation with the VIX >= 0; M HOLDOUT AUC > 0.5; Y and C have no separate check |
| T11 | V4 passed for every actual fund used; primary and secondary sources agree in sign; no contamination flag |

**"promising":** not "tested", but HOLDOUT mean over the primary control > 0 and consistency z >= -2. The owner's
rule calls everything below the bar "promising". This draft splits that into "promising" (right sign and consistent
on HOLDOUT) and "failed".

**"failed":** otherwise.

**Tag "non-inferior"** (D, S): section 10.8.

### 12.5 Why Holm with non-finalists at p = 1 is valid and conservative

- Let p_(1) <= ... <= p_(K) be the p-values of all K variants on one sample (HOLDOUT for T2, pooled for T7), had
  they all been computed. Real Holm adjusts p_(j) to max_{i <= j} (K - i + 1) p_(i).
- Entering every non-finalist at 1 puts the finalists in the first Holm positions.
- Take a finalist f with rank j among the finalists. Every term (K - i + 1) p_(i) of its real adjustment is bounded
  by a term of the convention:
  - a finalist at global position i has finalist rank <= i;
  - a non-finalist at position i is followed by a finalist with finalist rank m + 1 <= i and a larger p.
- So every finalist's adjusted p under the convention is at least its real Holm value, and the rejections are a
  subset of real Holm's on that sample. Real Holm controls the familywise error at alpha* for any fixed set of K
  tests, so the convention does too, even though DEV was used to choose the finalists. On HOLDOUT the p-values do
  not depend on DEV at all; on the pooled sample they do, which is why T7 is a second requirement and not the
  label's basis (section 12.3).

---

## 13. The LIVE forward log

### 13.1 Files

- One file per scheduled run: `outputs/fy/rules/<run_id>.csv` (D2 section 4.8). The run_id is as defined by D3
  section 3.4.
- **am run:** before the open of session t + 1. It logs the primary-convention decisions from close t, to be
  executed at close t + 1.
- **pm run:** at about 3:25 p.m. of session t + 1. It logs the secondary-convention decisions from 3:25 p.m. inputs,
  for the same close.
- Each file is sealed (sha256 in the run manifest) before its execution close. It is never edited. A correction is
  a new row with `supersedes`. There is no back-fill.

### 13.2 Rows

One row per (variant, fund) for every finalist (tested and promising), plus one book row per variant
(`fund_role = "book"`).

| Column | Meaning |
|---|---|
| run_id, run_kind (am/pm), sealed_utc | run identity |
| decision_close, exec_close, convention (lag1 / lag0_325pm) | timing (section 6.3) |
| rule_id (LETF-B-D1 ...), rule_hash (spec_hash), prereg_version (frozen sha256), engine_version | the rule version |
| label (tested / promising / tested-LIVE / sized), status (D2 strings: "no tested rule yet", "rule <id> informational (not sized)", "rule <id> sized") | standing |
| fund, fund_role (1x / lev / cash / book), underlying, L | the leg |
| state, trigger, episode_id | the variant's state (for example "calm"), the trigger value, the open episode |
| action (hold / enter / exit / reset / tp_fill / stop), target_weight, target_usd_per_10k, exposure_after | the decision per $10,000 |
| tp, stop, max_hold, horizon_sessions | the exit spec (blank where none) |
| sigma_d, rf | model inputs |
| p_tp_m0, p_stop_m0, p_time_m0, e_logg_m0 | model M0 (section 13.4) |
| p_tp_m1, p_stop_m1, p_time_m1, e_logg_m1 | model M1 |
| model_version, param_hash, flags, supersedes | bookkeeping |

### 13.3 Horizons

| Variant type | Horizon | Outcome probabilities |
|---|---|---|
| Always-on (D, S) | 1 session | p_time = 1 |
| F and C adds | the remaining sessions to the time exit | p_time = 1 |
| Y1, Y2 | the remaining sessions | one barrier: p_stop = 0 |
| Y3 | the remaining sessions | three outcomes |

### 13.4 Forecast models

**M0: GBM on the leg.**

- sigma_d = sqrt(EWMA variance, lambda 0.94, at least 20 observations) of the key's daily index log returns through
  the decision point (`letf_engine.ewma_var`).
- Per-session log drift of a leg with leverage L: nu = (rf + L p0 - c_L) / 252 - L^2 sigma_d^2 / 2, with
  s = |L| sigma_d and p0 = 5%.
- Take-profit only:
  - p_tp(T) = `theory_letf.fp_min_cdf(ln(1 + tp), -nu, s, T)`, a continuous barrier, because the limit is monitored
    through the high. It is the probability that the maximum of a drift-nu walk reaches ln(1 + tp).
  - p_stop = 0 and p_time = 1 - p_tp(T).
  - E[min(tau, T)] = the integral from 0 to T of (1 - p_tp(t)) dt, by the trapezoid rule on 1,000 equal steps.
- With a close stop: `theory_letf.two_barrier(a = ln(1 + tp), b = -ln(1 - stop) + BGK x s, nu, s, T)`.
  - It returns p_up -> p_tp, p_dn -> p_stop, p_none -> p_time, and e_tau = E[min(tau, T)].
  - BGK = 0.5825971579390106 shifts the discretely monitored (close) stop by BGK x s, with s the per-session
    volatility.
- e_logg = nu E[min(tau, T)] + (rf / 252)(T - E[min(tau, T)]), by Wald. Without a barrier, e_logg = nu T.
- The book row uses e = sum_f w_f L_f and the weighted carry.

**M1: M0 plus a haircut episode drift.**

- For an episodic variant, nu gains 0.42 x delta-hat / h per session, where delta-hat is the frozen pooled mean of
  y_e (the mechanism's excess per episode). For the 3x leg it is multiplied by 3. For always-on variants M1 = M0.
- The 0.42 is THEORY 7.5's post-publication retention, used as a fixed winner's-curse haircut.

### 13.5 Grading (D3)

When a row's horizon resolves, D3's grader records:

- the outcome (tp / stop / time);
- the realized log growth of the leg and of the book;
- the log score -ln p(outcome);
- the Brier score over the three outcomes;
- e_logg error = realized - expected.

Graded rows are written to a separate file. Sealed rows are never changed.

### 13.6 Promotion (the D2 section 4.8 hook)

| From | To | Condition |
|---|---|---|
| tested | sized | at least 12 resolved LIVE episodes; LIVE mean > 0 with t >= 2, Holm-adjusted across the tested finalists in LIVE; and t >= 2 without the most influential LIVE episode [PREREG_P section 10; D2 section 4.8] |
| promising | tested-LIVE | the same three conditions on its own LIVE episodes |
| tested-LIVE | sized | a further 12 LIVE episodes after the change, meeting the same conditions on those episodes alone |

- `rule_size` stays blank until "sized". Then it is the registered weights x $10,000, with episodic exposures set by
  section 9.3 (c).
- D2's hook displays only HOLDOUT-tested rules. Promising rules are logged and graded only in outputs/fy/rules (open
  question 3).
- Episode counts in LIVE: quarters for D and S, trigger episodes for F and Y, windows for C and M. At about 1.1 F1
  episodes a year (37 in 33 DEV years), a LIVE promotion of F takes about a decade.

---

## 14. What is not tested, and why

| Idea | Why not |
|---|---|
| A take-profit or stop on its own, outside F | Wald (A4); 0 of 23 exit rules beat their controls [LEARNED 0, 4 lesson 1] |
| Any timing rule under i.i.d. returns | Jensen (A3): D and S are therefore judged against CTRL-MIX |
| Exposure above 2 x Kelly in an always-on map | growth below cash (A2) |
| 2x single-stock funds, inverse funds, 2x funds where 1x + 3x exist, leveraged funds diluted with cash | THEORY B list; LEARNED 1.9 |
| Semiconductors; baskets of NDX, tech and semis | Kelly < 1 in every state; correlations 0.85-0.96 |
| Stops as a floor | close-monitored stops gap; a 3x fund falls about 61.5% on a 20.5% index fall, by the identity |
| Staging as growth under i.i.d. | it helps only when over-bet (A7); registered only in F4, where the state makes it over-bet |
| The 200-day rule at 1x with cash below | costs about 0.24%/yr on the S&P 500 at the prior (THEORY C list); D4 keeps exposure 1 below |
| Pension and balanced-fund rebalancing (THEORY F-REB) | the trigger (day, gap, threshold) must come from the full Harvey-Mazzoleni-Melone paper, which was not read. Adding it needs an amendment before any DEV number (K becomes 23) |
| Pre-FOMC drift | "essentially disappeared after 2015"; the FOMC calendar was not fetched |
| Trading ahead of the leveraged funds' closing flow | needs intraday data; the effect "decreased over time" (Barbon et al.) |
| Tax-loss selling and January | sources not read; the daily proxy is crude |
| Volatility-control deleveraging as its own family | not measurable here; inseparable from the volatility premium. Its footprint is inside D5 and F2. An F trigger on a one-session VIX jump of 30% or more was drafted and dropped before any DEV number (section 8.3) |
| Option-based vehicles or signals | the owner's instruction of 2026-12-17 |
| VIX3M, VXN | not needed: VIX3M starts in 2006 and would add trials without a new mechanism |

---

## 15. Implementation requirements and tests

These are for the agents who build the DEV code. Every item needs a test in research/fy/code/tests before any DEV
number.

| # | Requirement | Test |
|---|---|---|
| IMPL-1 | A guarded loader for the 1x leg of each key (L = 1, c = c1), built from the same inputs as the data set's L-series (`underlying_frame` + `synth_path`), calling `guard.check_window` on its last date; same columns as `load_synth` | the daily 1x return equals r_u - c1 d to 1e-12 on DEV; HOLDOUT dates raise HoldoutLocked without FINALISTS |
| IMPL-2 | V1 books: target weights from section 5.1; resets only at target changes and month-ends (section 5.2). letf-engine-1.1 brings 'rebalance' sleeves to target only on schedule days, so this needs a Book option (for example `schedule="monthly"` plus `on_change=True`) or a wrapper | matches an independent vectorized implementation to 1e-10 per session on DEV and on a synthetic market; a 1x + 3x mix at e = 2 reproduces identity (2.5)'s cost gap to 1e-6/yr on GBM |
| IMPL-3 | Episodic adds (F, C, M), tranches (F4), take-profit and bracket legs (Y) with the two-pass 1x re-buy; the order of section 6.7 | second implementation of F1, F4 and Y1 agrees to 1e-10; the ambiguous-session rule matches `_find_exit` |
| IMPL-4 | Episode statistics d_e, y_e, mu-hat_D(h), mu-hat_C, quarter sums, and leave-most-influential-out, vectorized | equal to the engine books' log-growth differences to 1e-10 |
| IMPL-5 | CTRL-RAND (episode form and circular-shift form), CTRL-TIME, CTRL-REXIT, CTRL-PERM, CTRL-LEV, CTRL-MIX | on GBM synthetic markets the rule-minus-control mean is 0 within 4 SE (Wald and Jensen) |
| IMPL-6 | Spliced markets (synthetic DEV + actual HOLDOUT) with per-era leverage (`FundSpec` per era from `letf_leverage_changes.csv`); V4 tracking checks | the splice preserves positions; V4 reproduces LETF_DATA's slopes for UPRO, SSO and TQQQ on DEV |
| IMPL-7 | Meta-label pipeline: features, purged walk-forward with the 5-session embargo, M1 and M2 settings of section 8.6, frozen final models | no training window exits within 5 sessions of a test entry; two runs give identical probabilities (determinism); feature values use data through the close before entry only (perturbation test) |
| IMPL-8 | Inference wrappers: p = max(p_NW, p_Q); Holm with non-finalists at 1; BH; DSR on z; PBO on z matrices; the calibrated SPA_c runner (B = R = 999); consistency z | Holm and BH against hand-computed cases; the SPA runner reproduces `spa.spa_calibrated` on a fixed seed |
| IMPL-9 | LIVE writer and grader (section 13), integrated with D3's sealing | a sealed file is never rewritten; probabilities match `theory_letf` on fixed inputs |
| IMPL-10 | Sensitivity series: R9 (rate multiplier 0.75 (L - 1), c refitted on DEV-only tracking) and FIN (+ (L - 1)(DFF - DTB3)) | the refit uses no session after 2018-12-31 |

**Synthetic power and size checks (window "SYNTH", engine `bars_from_log_close` / `synthetic_market`):**

- **(i) Null world:** GBM at constant volatility, no calendar effect, no reversal. Run the whole DEV procedure on
  200 histories. The share of histories in which any variant would pass T2, T3 and T7 on a synthetic "HOLDOUT"
  must be <= 0.05.
- **(ii) Regime world:** a two-state Markov volatility with a constant premium. D1's excess over CTRL-MIX is near the
  formula value (+1.27%/yr).
- **(iii) OU reversion after shocks:** F1 and Y1 detect it at about the formula power.
- **(iv) Turn-of-month drift at the published size:** C1 detects it at about t 3.3 on 156 windows.

---

## 16. Open questions for the orchestrator

1. **HOLDOUT-only or pooled "tested".** This draft reads the owner's rule on HOLDOUT episodes, as draft A does, and
   requires the pooled pass as well (T1-T3 and T7, section 12.4). That makes "tested" unreachable at the HOLDOUT
   read for F1, F2, F4, F5, Y2 and Y3 (about 9 and 6.5 HOLDOUT episodes) and nearly so for D and S (power below
   0.01). F3 and Y1 can meet T1 but need a large effect (a per-episode Sharpe ratio near 0.86); C at its published
   size has power about 0.28. The less strict alternative, a pooled label as THEORY registers F-FEAR and F-VOL, is
   valid as a test (section 12.5) but rests mostly on the DEV sample that chose the finalists.
2. **Episode unit for always-on rules.** Calendar quarters here, about 116-132 on DEV. The alternative is state
   cycles (D1: 44 on DEV, about 12 on HOLDOUT), which is stricter.
3. **Logging promising finalists.** D2 section 4.8 fills its hook only for HOLDOUT-passed rules. This draft logs all
   finalists in outputs/fy/rules but shows only tested ones in the hook.
4. **Cost of the sector leveraged legs.** 20 bp per side is assumed, not measured. Replace it with measured quotes
   (median half-spread per group from the daily runs' quote snapshots) before the freeze?
5. **L_max for energy, materials and staples.** 2 here, because no long 3x fund trades today. The alternative is 3
   everywhere with the synthetic series.
6. **V2 waiver for episodic adds** (F, Y, C, M), section 9.2.
7. **Runtime of the calibrated SPA_c** at B = R = 999 (22 columns x about 5,000 sessions, two benchmarks). It needs
   a timing test. Lower B or R only by a written amendment before any DEV number.
8. **The R9 and FIN sensitivity series do not exist yet** (IMPL-10).
9. **C3 (pension rebalancing)** is excluded until the full paper is read. Adding it means K = 23 and an amendment
   before DEV.
10. **No inverse and no single-stock funds in any family.** Confirm.
11. **A D1 + F1 composite** (de-lever in high states, add briefly after shocks) is not registered. D and F bet in
    opposite directions in the same state (section 3.3).
12. **Harmonize with draft A** (read 2026-12-18, after this draft was first written). Labels, kills and bootstrap
    settings were tightened to match it. Remaining differences:
    - K: 22 here against 7 in draft A. Here every family carries 2-7 variants and pays for them in Holm (first-step
      z 3.080 against draft A's t 2.74-3.10).
    - alpha: here a fixed alpha* = 1 - Phi(2) = 0.02275 with Student-t p-values; draft A uses P(T_{n-1} >= 2) per
      variant (0.024-0.035), which is less strict at small n.
    - Episode unit for always-on rules: calendar quarters here, state cycles in draft A (open question 2).
    - DEV regime rule: here a sign requirement in both regimes (E2); draft A kills only at t <= -2 in a regime
      (its K5), arguing that a sign rule kills true effects too often.
    - The fear trigger: here both THEORY's -3% S&P 500 close (F1, 37 DEV episodes) and draft A's -2% (F3, 75), each
      with a 20-session chain; Y1 is draft A's C1y in this draft's terms. F3 replaced a VIX-jump trigger after
      draft A was read and before any DEV number.
13. **Whole shares and issuer splitting.** Whole-share rounding at $10,000 is not modelled; LIVE reports weights
    per $10,000. Splitting an index across issuers to meet a per-fund cap is not registered.
14. **c1 = 0.09%/yr for every index 1x leg** (THEORY's model value) or per-ETF expense ratios (not fetched; a
    sensitivity at c1 = 0.25%/yr is registered).
15. **Y's DEV window starts 1993-02-01** for real intraday fills. Y-versus-parent comparisons use the parent
    restricted to 1993 onward.
16. **The data source on HOLDOUT.** Actual funds are primary for single-index rules (R13). The alternative is
    synthetic primary everywhere, for one model across windows.
17. **F5's NDX total return before 2004** understates dividends (R12). Its pre-2004 episodes are flagged, not
    dropped.

---

## Appendix A: variant registry (machine-readable)

```yaml
prereg: LETF-B-draft
K: 22
alpha_star: 0.02275013194817921        # 1 - Phi(2), one-sided
holm_first_z: 3.080
seed: 20261218
windows: {DEV: [1986-01-02, 2018-12-31], HOLDOUT: [2019-01-02, 2026-11-27], LIVE_after: 2026-11-27}
conventions:
  exec_lag: {primary: 1, secondary: 0}          # calendar trades at scheduled closes in both
  resets: [on_target_change, month_end]
  costs_bps_per_side:
    primary: {etf1x_index: 5, etf1x_sector: 5, lev_index: 10, lev_sector: 20}
    low:     {etf1x_index: 1, etf1x_sector: 2, lev_index: 2,  lev_sector: 5}
  c1: {index_tr_keys: 0.0009, sector_etf_keys: 0.0}
  zero_floor: true
  intraday_ruin: true
  tp_fill: {open_gap: fill_at_open, high_touch: fill_at_limit, active_from: session_after_entry}
  stop_fill: close
  ambiguous: stop_path_flagged
states:
  vix_hyst:   {series: VIX, on_gt: 20.74, off_lt: 17.4, initial: calm}
  vix_terc:   {series: VIX, cuts: [14.79, 20.74]}
  trend200:   {series: ^GSPC_close, sma: 200, above: close_gt_sma}
  rv21_spx:   {series: SPX_r_u, window: 21, ddof: 1, annualize: sqrt252, on_gt: 0.1595, off_lt: 0.1309}
  rv21_sector:                                      # on_gt (p67), off_lt (median), DEV 1999-01-25..2018-12-31
    TECH: [0.2334, 0.1731]
    FIN: [0.2371, 0.1772]
    ENERGY: [0.2540, 0.2150]
    HEALTH: [0.1718, 0.1411]
    INDU: [0.1980, 0.1578]
    MATERIALS: [0.2313, 0.1887]
    UTIL: [0.1729, 0.1460]
    DISC: [0.2130, 0.1635]
    STAPLES: [0.1456, 0.1166]
books:
  SPX: {legs: {U1: SPX_TR_1x, UL: SPX_L+3}, L_max: 3, holdout_actual: {U1: SPY, UL: UPRO}}
  NDX: {legs: {U1: NDX_TR_1x, UL: NDX_L+3}, L_max: 3, holdout_actual: {U1: QQQ, UL: TQQQ}}
  SPRAY-BROAD: {members: [SPX, DJI, RUT, MID], weight: 0.25, L_max: 3}
  SPRAY-SEC: {members: {TECH: 3, FIN: 3, HEALTH: 3, INDU: 3, UTIL: 3, DISC: 3, ENERGY: 2, MATERIALS: 2, STAPLES: 2},
              weight: 0.1111111111111111}
variants:
  - {id: D1, family: D, book: SPX, state: vix_hyst, map: {calm: 2, high: 1}, start: 1990-01-03, control: CTRL-MIX, episode: quarter}
  - {id: D2, family: D, book: SPX, state: vix_terc, map: {low: 2, mid: 2, high: 1}, start: 1990-01-03, control: CTRL-MIX, episode: quarter}
  - {id: D3, family: D, book: SPX, state: vix_terc, map: {low: 3, mid: 2, high: 1}, start: 1990-01-03, control: CTRL-MIX, episode: quarter}
  - {id: D4, family: D, book: SPX, state: trend200, map: {above: 2, below: 1}, start: 1986-01-02, control: CTRL-MIX, episode: quarter}
  - {id: D5, family: D, book: SPX, state: rv21_spx, map: {calm: 2, high: 1}, start: 1986-01-02, control: CTRL-MIX, episode: quarter}
  - {id: D6, family: D, book: SPX, state: vix_terc, map: {low: 2.80, mid: 1.25, high: 0.375}, start: 1990-01-03, control: CTRL-MIX, episode: quarter}
  - {id: D7, family: D, book: SPX, state: vix_hyst, map: {calm: 3, high: 1}, start: 1990-01-03, control: CTRL-MIX, episode: quarter}
  - {id: S1, family: S, book: SPRAY-SEC, state: vix_hyst, map: {calm: 2, high: 1}, start: 1998-12-22, control: CTRL-MIX, episode: quarter}
  - {id: S2, family: S, book: SPRAY-BROAD, state: vix_hyst, map: {calm: 2, high: 1}, start: 1992-01-02, control: CTRL-MIX, episode: quarter}
  - {id: S3, family: S, book: SPRAY-SEC, state: rv21_sector (per member), map: {calm: 2, high: 1}, start: 1999-01-26, control: CTRL-MIX, episode: quarter}
  - {id: F1, family: F, book: SPX, trigger: "GSPC ret <= -0.03", chain_gap: 20, add: {to_e: 2, hold: 5}, start: 1986-01-02, control: CTRL-RAND, episode: trigger}
  - {id: F2, family: F, book: SPX, trigger: "VIX > 30", chain_gap: 20, add: {to_e: 2, hold: 5}, start: 1990-01-02, control: CTRL-RAND, episode: trigger}
  - {id: F3, family: F, book: SPX, trigger: "GSPC ret <= -0.02", chain_gap: 20, add: {to_e: 2, hold: 5}, start: 1986-01-02, control: CTRL-RAND, episode: trigger}
  - {id: F4, family: F, book: SPX, trigger: "GSPC ret <= -0.03", chain_gap: 20, add: {tranches: 3, tranche_book_share: 0.1666667, spacing: 1, hold_each: 5}, start: 1986-01-02, control: CTRL-RAND, episode: trigger}
  - {id: F5, family: F, book: NDX, trigger: "NDX ret <= -0.045", chain_gap: 20, add: {to_e: 2, hold: 5}, start: 1986-01-02, control: CTRL-RAND, episode: trigger}
  - {id: Y1, family: Y, parent: F3, exit: {tp: 0.075, stop: null, max_hold: 5, rebuy_1x: at_fill_close}, start: 1993-02-01, control: CTRL-TIME, episode: parent}
  - {id: Y2, family: Y, parent: F2, exit: {tp: 0.075, stop: null, max_hold: 5, rebuy_1x: at_fill_close}, start: 1993-02-01, control: CTRL-TIME, episode: parent}
  - {id: Y3, family: Y, parent: F1, exit: {tp: 0.20, stop: 0.15, stop_fill: close, max_hold: 30, stacking: false}, start: 1993-02-01, control: CTRL-TIME, episode: parent}
  - {id: C1, family: C, book: SPX, window: {entry: month_second_to_last_close, exit: next_month_third_close}, add: {to_e: 2}, test_windows: exit_2006_2018, control: CTRL-RAND, episode: window}
  - {id: C2, family: C, book: SPX, window: {entry: month_second_to_last_close, exit: next_month_third_close}, add: {to_e: 3}, test_windows: exit_2006_2018, control: CTRL-RAND, episode: window}
  - {id: M1, family: M, primary: C1, model: HistGradientBoostingClassifier, threshold: 0.5, cv: purged_walk_forward_1996_2018_embargo5, control: C1_same_months, episode: skipped_window}
  - {id: M2, family: M, primary: C1, model: torch_mlp_10_16_16_1_x5seeds, threshold: 0.5, cv: purged_walk_forward_1996_2018_embargo5, control: C1_same_months, episode: skipped_window}
inference:
  nw_lags: 21
  bootstrap: {type: stationary, mean_block: {default: 21, Y: 63}, B: 9999}
  episode_bootstrap: {type: iid, B: 9999, interval: 0.90}
  spa: {calibrated: true, B: 999, R: 999, block: 21, benchmarks: [CTRL-1X, CTRL-LEV], decision: {sample: HOLDOUT, benchmark: CTRL-1X, p_max: 0.05}}
  holm: {K: 22, alpha: 0.02275013194817921, nonfinalists_on_holdout: 1.0, decides_on: [HOLDOUT_only, pooled]}
  bh: {q: 0.10}
  dsr: {N: 22, pooled_min: 0.95}
  pbo: {method: CSCV, S: 16, max: 0.5}
  min_episodes: {DEV: 12, HOLDOUT: 12, LIVE: 12}
labels:
  tested: [T1_holdout_episodes_ge_12, T2_holdout_holm_K22, T3_holdout_t_ge_2_without_top, T4_holdout_2x_costs_positive, T5_holdout_regime_signs, T6_consistency_z_ge_-2, T7_pooled_holm_K22_and_t_without_top_and_dsr, T8_pbo_le_0.5, T9_holdout_spa_c_vs_1x, T10_mechanism, T11_v4_sources_contamination]
  promising: holdout_mean_gt_0_and_consistency_z_ge_-2
  failed: otherwise
dev_screen: {E5_dev_p_max: 0.10, E5_exempt: [D1]}
finalists: {max: 5, max_per_family: 2, reserved: [D1], groups: [[D, S, F3, Y1, C, M_if_projected_skips_ge_12], [F1, F2, F4, F5, Y2, Y3, M_otherwise]], rank_by: dev_p_then_dsr}
```

---

## Appendix B: code for every number computed for this draft

- All scripts read DEV dates only and were run with `/home/user/.venv-edge/bin/python -I` on 2026-12-18. B.1-B.9
  and B.12 use the guarded loaders. B.10 reads one synthetic parquet file directly and drops every row after
  2018-12-31 before computing anything; it computes only whether the open, high and low fields are present. B.11
  reads no data.
- None computes a return of a rule, a fund or an index. Index returns appear only as trigger tests,
  volatilities and quantiles.
- The scripts lived in the session scratchpad and are reproduced here verbatim, because this agent owns no code
  file.

### B.1 `prereg_b_inputs.py`: trigger counts, NDX threshold, D1 state statistics, RV21 cut points, E[max SR], Holm thresholds

Note: its `vix_terciles` line printed NaN because one DEV VIX row is missing. `prereg_b_states.py` (B.2) drops that
row and gives 14.80 / 20.74, median 17.4.

Note: in B.1 and B.3, "F3" is the earlier VIX-jump trigger (the VIX up 30% in one session), which was replaced by
the -2% S&P 500 trigger before any DEV number (section 8.3). The new F3's counts are in B.12.

```python
"""Descriptive DEV inputs and formula numbers for PREREG_LETF_B (draft). No strategy performance is computed:
only trigger frequencies, state shares, spell counts, volatility cut points, availability dates, and formulas."""
import sys, math, json
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
from scipy import stats
import letf_data as LD

DEV_END = "2018-12-31"
out = {}

def episodes(flag_idx, gap=20):
    """Chained episodes: a trigger starts a new episode if no trigger in the previous `gap` sessions."""
    n = 0; last = -10**9
    for i in flag_idx:
        if i - last > gap:
            n += 1
        last = i
    return n

spx = LD.load_bars("^GSPC", end=DEV_END)
spx = spx[spx["date"] >= "1986-01-02"].reset_index(drop=True)
r = spx["close"].pct_change().to_numpy()
f1 = r <= -0.03
out["F1_spx_down3_days_1986_2018"] = int(np.nansum(f1))
out["F1_episodes_1986_2018"] = episodes(np.flatnonzero(f1))
m90 = (spx["date"] >= "1990-01-02").to_numpy()
out["F1_days_1990_2018"] = int(np.nansum(f1 & m90))
out["F1_episodes_1990_2018"] = episodes(np.flatnonzero(f1 & m90))
out["F1_episodes_2006_2018"] = episodes(np.flatnonzero(f1 & (spx["date"] >= "2006-01-01").to_numpy()))

vix = LD.load_vix(end=DEV_END)
v = vix.set_index("date")["vix"].astype(float)
vv = v.to_numpy()
f2 = vv > 30
out["F2_vix_gt30_days"] = int(np.sum(f2)); out["F2_episodes"] = episodes(np.flatnonzero(f2))
f3 = np.r_[False, vv[1:] / vv[:-1] - 1 >= 0.30]
out["F3_vix_up30_days"] = int(np.sum(f3)); out["F3_episodes"] = episodes(np.flatnonzero(f3))

ndx = LD.load_bars("^NDX", end=DEV_END)
ndx = ndx[ndx["date"] >= "1986-01-02"].reset_index(drop=True)
rn = ndx["close"].pct_change().to_numpy()
for th in (0.04, 0.045, 0.05):
    fl = rn <= -th
    out[f"F5_ndx_down{th}_days"] = int(np.nansum(fl)); out[f"F5_ndx_down{th}_episodes"] = episodes(np.flatnonzero(fl))
out["ndx_dev_sigma"] = float(np.nanstd(np.log1p(rn)) * math.sqrt(252))
out["spx_dev_sigma"] = float(np.nanstd(np.log1p(r)) * math.sqrt(252))
out["F5_scaled_threshold"] = 0.03 * out["ndx_dev_sigma"] / out["spx_dev_sigma"]
# NDX threshold matching the F1 trigger frequency on DEV
q = float(np.nanmean(f1))
out["F1_trigger_share"] = q
out["F5_freq_matched_threshold"] = float(-np.nanquantile(rn, q))

# D1 hysteresis state on DEV
on = vv > 20.74; off = vv < 17.4
s = np.full(len(vv), np.nan); s[off & ~on] = 0; s[on] = 1
hs = pd.Series(s).ffill().fillna(0).to_numpy()
out["D1_high_share"] = float(hs.mean())
ch = np.flatnonzero(np.diff(hs) != 0)
out["D1_state_changes"] = int(len(ch)); out["D1_changes_per_year"] = len(ch) / (len(hs) / 252)
out["D1_high_spells"] = int(np.sum(np.diff(np.r_[0, hs]) == 1))
# VIX terciles check
v90 = vv
out["vix_terciles"] = [float(np.quantile(v90, 1/3)), float(np.quantile(v90, 2/3))]; out["vix_median"] = float(np.median(v90))

# TOM months
d = pd.DatetimeIndex(spx["date"])
mon = pd.Series(d.to_period("M"))
out["tom_months_1990_2018"] = int(mon[d >= "1990-01-01"].nunique() - 1)
out["tom_months_2006_2018"] = int(mon[d >= "2006-01-01"].nunique() - 1)

# RV21 cut points, S&P TR (synthetic file's r_u) and sectors
def rv21_from_ru(key):
    s_ = LD.load_synth(key, 2.0, end=DEV_END) if key != "SOX" else LD.load_synth(key, 3.0, end=DEV_END)
    s_ = s_[["date", "r_u"]].dropna()
    lr = np.log1p(s_["r_u"].astype(float))
    rv = lr.rolling(21, min_periods=21).std() * math.sqrt(252)
    return s_["date"], rv
cuts = {}
for key in ["SPX", "TECH", "FIN", "ENERGY", "HEALTH", "INDU", "MATERIALS", "UTIL", "DISC", "STAPLES"]:
    dt, rv = rv21_from_ru(key)
    sel = (dt >= ("1986-01-02" if key == "SPX" else "1998-12-22")).to_numpy()
    x = rv[sel].dropna()
    cuts[key] = {"first": str(pd.Timestamp(dt.iloc[0]).date()), "rv_first_valid": str(pd.Timestamp(dt[rv.notna()].iloc[0]).date()),
                 "p33": float(x.quantile(1/3)), "median": float(x.median()), "p67": float(x.quantile(2/3)), "n": int(len(x))}
out["rv21_cuts"] = cuts
avail = {}
for key in ["SPX", "DJI", "RUT", "MID", "NDX", "SOX"]:
    s_ = LD.load_synth(key, 3.0, end=DEV_END)
    avail[key] = str(pd.Timestamp(s_["date"].iloc[0]).date())
s_ = LD.load_synth("STAPLES", 2.0, end=DEV_END); avail["STAPLES(+2)"] = str(pd.Timestamp(s_["date"].iloc[0]).date())
out["first_dates_L3"] = avail

# Formula numbers (no data): expected max SR, Holm thresholds
EULER = 0.5772156649015329
def emax(K, years):
    sd = 1 / math.sqrt(years)
    return sd * ((1 - EULER) * stats.norm.ppf(1 - 1 / K) + EULER * stats.norm.ppf(1 - 1 / (K * math.e)))
a_star = float(1 - stats.norm.cdf(2.0))
out["alpha_star"] = a_star
for K in (22, 23, 24):
    out[f"emax_K{K}"] = {"DEV33": emax(K, 33.0), "DEV29": emax(K, 29.0), "HO7.9": emax(K, 7.9), "pool40.9": emax(K, 40.9),
                         "z_bonf": float(stats.norm.isf(a_star / K))}
out["holm_z_finalists"] = {k: float(stats.norm.isf(a_star / k)) for k in range(1, 6)}
print(json.dumps(out, indent=1, default=str))
```

Output used here:

- F1: 91 days and 37 episodes (1986-2018); 30 from 1990.
- F2: 585 days, 24 episodes. Old F3 (VIX jump, replaced): 33 days, 25 episodes.
- F5 (NDX): -4% gives 138 days and 43 episodes; -4.5% gives 86 and 27; -5% gives 59 and 21.
- DEV sigma: NDX 0.2627, SPX 0.1808. Scaled threshold 0.0436; frequency-matched threshold 0.0441.
- D1 state: high share 0.4347, 87 changes (3.00 a year), 44 high spells.
- RV21 cut points: SPX p33 0.1070, median 0.1309, p67 0.1595 (8,318 sessions); sectors as in section 8.2, with the
  first valid RV21 on 1999-01-25.
- alpha* = 0.02275.
- E[max SR] at K = 22: 0.338 (33 years), 0.361 (29), 0.691 (7.9), 0.304 (40.9). Bonferroni z at K = 22: 3.080.
- Finalists-only Holm z for 1..5 finalists: 2.000, 2.278, 2.428, 2.531, 2.608.

The `tom_months` lines count calendar months (347 and 155). The window counts by exit session used in this draft
come from B.8.

### B.2 `prereg_b_states.py`: VIX terciles and D1 statistics without the missing row

```python
"""DEV descriptive state statistics (VIX states only; no returns)."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
vix = LD.load_vix(end="2018-12-31")
print(vix.columns.tolist(), vix["date"].min(), vix["date"].max(), int(vix["vix"].isna().sum()))
v = vix.dropna(subset=["vix"])
v = v[v["date"] >= "1990-01-02"]
vv = v["vix"].to_numpy(float)
print("n", len(vv), "terciles", np.quantile(vv, [1/3, 2/3]).round(2), "median", round(float(np.median(vv)), 2))
on, off = vv > 20.74, vv < 17.4
s = np.full(len(vv), np.nan); s[off & ~on] = 0; s[on] = 1
hs = pd.Series(s).ffill().fillna(0).to_numpy()
ch = int(np.sum(np.diff(hs) != 0))
print("D1 high share", round(hs.mean(), 4), "changes", ch, "per yr", round(ch / (len(hs) / 252), 2),
      "high spells", int(np.sum(np.diff(np.r_[0, hs]) == 1)))
# tercile state changes per year (D2/D3) and the share of sessions per tercile
t = np.digitize(vv, [14.79, 20.74])
print("tercile shares", np.bincount(t) / len(t), "tercile changes/yr", round(np.sum(np.diff(t) != 0) / (len(t) / 252), 2))
vx3 = vix.dropna(subset=["vix3m"])
print("vix3m first", vx3["date"].min())
```

Output:

- 1 missing VIX row.
- n = 7,308; terciles 14.80 / 20.74; median 17.4.
- D1: high share 0.4346, 87 changes (3.0 a year), 44 high spells.
- Tercile shares 1/3 each; 23.38 tercile changes a year.
- VIX3M first date 2006-07-17.

### B.3 `prereg_b_counts2.py`: episode counts by sub-window, Holm thresholds

```python
"""Episode counts by sub-window (trigger frequencies only, DEV dates)."""
import sys
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
from scipy import stats

def episodes(idx, gap=20):
    n, last = 0, -10**9
    for i in idx:
        if i - last > gap:
            n += 1
        last = i
    return n

spx = LD.load_bars("^GSPC", end="2018-12-31")
spx = spx[spx["date"] >= "1985-12-01"].reset_index(drop=True)
r = spx["close"].pct_change().to_numpy(); d = pd.DatetimeIndex(spx["date"])
for start in ("1986-01-02", "1990-01-02", "1993-02-01", "1999-01-04"):
    m = (d >= start)
    print("F1 from", start, "episodes", episodes(np.flatnonzero((r <= -0.03) & m)))
vix = LD.load_vix(end="2018-12-31").dropna(subset=["vix"]).reset_index(drop=True)
vv = vix["vix"].to_numpy(float); dv = pd.DatetimeIndex(vix["date"])
for start in ("1990-01-02", "1993-02-01"):
    m = dv >= start
    print("F2 from", start, episodes(np.flatnonzero((vv > 30) & m)), " F3 from", start,
          episodes(np.flatnonzero(np.r_[False, vv[1:] / vv[:-1] - 1 >= 0.30] & m)))
ndx = LD.load_bars("^NDX", end="2018-12-31")
ndx = ndx[ndx["date"] >= "1985-12-01"].reset_index(drop=True)
rn = ndx["close"].pct_change().to_numpy(); dn = pd.DatetimeIndex(ndx["date"])
for start in ("1986-01-02", "1999-03-10"):
    m = dn >= start
    print("F5 (NDX <= -4.5%) from", start, episodes(np.flatnonzero((rn <= -0.045) & m)))
# sessions with an open different from the previous close (SPY used for SPX OHLC from 1993-01-29)
spy = LD.load_bars("SPY", end="2018-12-31")
print("SPY first", spy["date"].min())
a = 0.02275013194817921
print("Holm z for finalist slots at K=22:", [round(float(stats.norm.isf(a / (22 - j))), 3) for j in range(5)])
print("Holm z, finalists only:", [round(float(stats.norm.isf(a / k)), 3) for k in (5, 4, 3, 2, 1)])
```

Output:

- F1 episodes: 37 from 1986, 30 from 1990, 28 from 1993-02-01, 24 from 1999.
- F2 / old F3 (VIX jump, replaced): 24 / 25 from 1990; 22 / 22 from 1993-02-01.
- F5: 27 from 1986; 17 from 1999-03-10.
- SPY first date 1993-01-29.
- Holm z for the finalist slots at K = 22: 3.080, 3.066, 3.052, 3.036, 3.020.
- Finalists-only Holm z: 2.608, 2.531, 2.428, 2.278, 2.000.

### B.4 `prereg_b_basket.py`: basket next-session volatility by D1 state, and Kelly

```python
"""DEV descriptive: next-session volatility of the equal-weight baskets by the D1 VIX state (no strategy returns)."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
import theory_letf as T

def ru(key, L):
    s = LD.load_synth(key, L, end="2018-12-31")[["date", "r_u"]].dropna()
    return s.set_index("date")["r_u"].astype(float)

vix = LD.load_vix(end="2018-12-31").dropna(subset=["vix"]).set_index("date")["vix"].astype(float)
on, off = vix > 20.74, vix < 17.4
st = pd.Series(np.where(on, 1.0, np.where(off, 0.0, np.nan)), index=vix.index).ffill().fillna(0.0)

baskets = {"SPRAY-SEC": [("TECH", 3), ("FIN", 3), ("ENERGY", 3), ("HEALTH", 3), ("INDU", 3), ("MATERIALS", 3),
                         ("UTIL", 3), ("DISC", 3), ("STAPLES", 2)],
           "SPRAY-BROAD": [("SPX", 3), ("DJI", 3), ("RUT", 3), ("MID", 3)], "SPX": [("SPX", 3)]}
for name, mem in baskets.items():
    df = pd.concat({k: ru(k, L) for k, L in mem}, axis=1).dropna()
    b = df.mean(axis=1)                                  # daily-rebalanced equal weight (descriptive)
    lr = np.log1p(b)
    nxt = lr.shift(-1)
    s_ = st.reindex(lr.index).ffill()
    start = df.index[0]
    out = [name, str(start.date())]
    for k, nm in ((0.0, "calm"), (1.0, "high")):
        sel = (s_ == k) & nxt.notna()
        sig = float(nxt[sel].std() * math.sqrt(252))
        kel = T.kelly_leverage(0.03 + 0.05, sig, 0.03, T.COST["spread"])
        out.append(f"{nm}: share {sel.mean():.3f} vol {sig:.4f} kelly(5%) {kel:.2f}")
    out.append(f"all vol {float(lr.std() * math.sqrt(252)):.4f}")
    print(" | ".join(out))
# matched window check for SPX on the sector-basket dates
```

Output (the `r_u` of a key is the same in its L = 2 and L = 3 files, so the L argument only selects the file):

- SPRAY-SEC (from 1998-12-23): calm share 0.525, vol 0.1071, Kelly 3.92; high share 0.475, vol 0.2358, Kelly 0.90;
  overall 0.1801.
- SPRAY-BROAD (from 1992-01-03): calm 0.573, 0.1122, 3.58; high 0.427, 0.2427, 0.85; overall 0.1799.
- SPX: calm vol 0.1072, Kelly 3.91; high vol 0.2370, Kelly 0.89. The shares are over 1954-2018, with no state
  before 1990.

### B.5 `prereg_b_power.py`: formula power for D1, D2, D3, D6, D7; Kelly by hysteresis state; D5 state statistics

```python
"""Formula power for the D maps (assumed 5% premium, DEV state volatilities); RV21-hysteresis state inputs on DEV.
No backtest: the excess is the formula sum_s pi_s [g(e_s) - g(e0)] of theory_letf.registered_rule_power."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import theory_letf as T
import letf_data as LD

def power(pi, sg, emap, e0, years, prem=0.05):
    ex = sum(pi[s] * (T.state_growth(emap[s], prem, sg[s]) - T.state_growth(e0, prem, sg[s])) for s in emap)
    te = math.sqrt(sum(pi[s] * (emap[s] - e0) ** 2 * sg[s] ** 2 for s in emap))
    return ex, te, ex * math.sqrt(years) / te, ex * math.sqrt(7.9) / te, (2 * te / ex) ** 2 if ex > 0 else float("inf")

# hysteresis states: theory section 9 (calm 56.2%, 10.66%; high 43.8%, 23.67%), VIX years 29.0
hy_pi = {"calm": 0.562, "high": 0.438}; hy_sg = {"calm": 0.1066, "high": 0.2367}
ter_pi = {"lo": 1/3, "mid": 1/3, "hi": 1/3}; ter_sg = {"lo": 0.089, "mid": 0.136, "hi": 0.258}
maps = {"D1 hyst 2/1": (hy_pi, hy_sg, {"calm": 2, "high": 1}),
        "D7 hyst 3/1": (hy_pi, hy_sg, {"calm": 3, "high": 1}),
        "D2 terc 2/2/1": (ter_pi, ter_sg, {"lo": 2, "mid": 2, "hi": 1}),
        "D3 terc 3/2/1": (ter_pi, ter_sg, {"lo": 3, "mid": 2, "hi": 1}),
        "D6 half-Kelly terc": (ter_pi, ter_sg, {"lo": 2.80, "mid": 1.25, "hi": 0.375})}
for name, (pi, sg, emap) in maps.items():
    eavg = sum(pi[s] * emap[s] for s in emap)
    for e0, lab in ((1.0, "vs 1x"), (eavg, f"vs mix e={eavg:.3f}"), (2.0, "vs fixed 2")):
        ex, te, tD, tH, yrs = power(pi, sg, emap, e0, 29.0)
        print(f"{name:20s} {lab:16s} excess {ex*100:+.2f}%/yr TE {te*100:.1f}% t_DEV {tD:.2f} t_HO {tH:.2f} years_t2 {yrs:.0f}")
# Kelly by hysteresis state at the 5% prior (kink-aware, spread 0.5%)
for s in ("calm", "high"):
    print("kelly", s, round(T.kelly_leverage(0.03 + 0.05, hy_sg[s], 0.03, T.COST["spread"]), 2))

# RV21 hysteresis on DEV (S&P 500 TR r_u, 1986-2018): state shares and next-session volatility (descriptive)
s = LD.load_synth("SPX", 3.0, end="2018-12-31")
s = s[["date", "r_u"]].dropna()
lr = np.log1p(s["r_u"].astype(float).to_numpy())
rv = pd.Series(lr).rolling(21, min_periods=21).std().to_numpy() * math.sqrt(252)
on, off = rv > 0.1595, rv < 0.1310
st = np.full(len(rv), np.nan); st[off & ~on] = 0; st[on] = 1
hs = pd.Series(st).ffill().fillna(0).to_numpy()
dts = pd.DatetimeIndex(s["date"])
m = (dts >= "1986-01-02")
nxt = np.r_[lr[1:], np.nan]
for k, nm in ((0, "calm"), (1, "high")):
    sel = m & (hs == k) & np.isfinite(nxt)
    print("RV21 hyst", nm, "share", round(sel.sum() / (m & np.isfinite(nxt)).sum(), 3), "next-session vol", round(float(np.std(nxt[sel]) * math.sqrt(252)), 4))
ch = np.sum(np.diff(hs[m]) != 0)
print("RV21 hyst changes/yr", round(ch / (m.sum() / 252), 2), "high spells", int(np.sum(np.diff(np.r_[0, hs[m]]) == 1)))
```

Output: the D rows of section 8.1's power table (D1, D2, D3, D6, D7); Kelly calm 3.96, high 0.89. Its RV21 block,
with an off cut of 0.1310, gives the same values as B.7 at the registered 0.1309.

### B.6 `power_d4d5.py`: formula power for D4, D5, S1, S2; Kelly for the trend and RV21 states

```python
"""Formula power (assumed 5% premium, DEV state shares and volatilities) for D4 (trend) and D5 (RV21 hysteresis),
plus Kelly by state. No backtest: excess = sum_s pi_s [g(e_s) - g(e0)] with theory_letf.state_growth."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import theory_letf as T

def power(pi, sg, emap, e0, years, prem=0.05):
    ex = sum(pi[s] * (T.state_growth(emap[s], prem, sg[s]) - T.state_growth(e0, prem, sg[s])) for s in emap)
    te = math.sqrt(sum(pi[s] * (emap[s] - e0) ** 2 * sg[s] ** 2 for s in emap))
    return ex, te, ex * math.sqrt(years) / te, ex * math.sqrt(7.9) / te, (2 * te / ex) ** 2 if ex > 0 else float("inf")

cases = {"D4 trend 2/1 (GSPC vs SMA200; theory s5 csv)": ({"a": 0.7529454196, "b": 0.2470545804},
                                                          {"a": 0.1325567801, "b": 0.28064393}, {"a": 2, "b": 1}),
         "D5 RV21 hysteresis 2/1 (SPX TR; this draft)": ({"a": 0.598, "b": 0.402}, {"a": 0.1201, "b": 0.2446},
                                                         {"a": 2, "b": 1})}
for name, (pi, sg, emap) in cases.items():
    eavg = sum(pi[s] * emap[s] for s in emap)
    for e0, lab in ((1.0, "vs 1x"), (eavg, f"vs mix e={eavg:.3f}")):
        ex, te, tD, tH, yrs = power(pi, sg, emap, e0, 33.0)
        print(f"{name}: {lab}: excess {ex*100:+.2f}%/yr TE {te*100:.1f}% t_DEV(33y) {tD:.2f} t_HO {tH:.2f} years_t2 {yrs:.0f}")
    print("  kelly by state:", {s: round(T.kelly_leverage(0.03 + 0.05, sg[s], 0.03, T.COST['spread']), 2) for s in sg})
# S1/S2: D1 map on the baskets' DEV state inputs (prereg_b_basket.py), 20 and 27 years
for name, pi, sg, yrs in (("S1 SPRAY-SEC", {"c": 0.525, "h": 0.475}, {"c": 0.1071, "h": 0.2358}, 20.0),
                          ("S2 SPRAY-BROAD", {"c": 0.573, "h": 0.427}, {"c": 0.1122, "h": 0.2427}, 27.0)):
    emap = {"c": 2, "h": 1}
    eavg = sum(pi[s] * emap[s] for s in emap)
    for e0, lab in ((1.0, "vs 1x"), (eavg, f"vs mix e={eavg:.3f}")):
        ex, te, tD, tH, y2 = power(pi, sg, emap, e0, yrs)
        print(f"{name}: {lab}: excess {ex*100:+.2f}%/yr TE {te*100:.1f}% t_DEV({yrs:.0f}y) {tD:.2f} t_HO {tH:.2f} years_t2 {y2:.0f}")
```

Output:

| Variant | vs 1x | vs mix | Kelly |
|---|---|---|---|
| D4 | +1.10% / 11.5% / 0.55 / 438 years | (1.753) +1.40% / 10.9% / 0.74 / HOLDOUT 0.36 / 240 years | above 2.56, below 0.63 |
| D5 | +1.15% / 9.3% / 0.71 / 259 years | (1.598) +1.24% / 10.0% / 0.72 / 0.35 / 258 years | calm 3.12, high 0.84 |
| S1 | +1.25% / 7.8% / 0.72 | (1.525) +1.25% / 9.3% / 0.60 / 0.38 | |
| S2 | +1.26% / 8.5% / 0.77 | (1.573) +1.30% / 9.8% / 0.69 / 0.37 | |

### B.7 `rv21_spx.py`: D5's state statistics at the registered cuts

```python
"""DEV descriptive: S&P 500 TR RV21 cut points and the D5 hysteresis state (shares, next-session volatility,
changes, spells). No strategy returns."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
s = LD.load_synth("SPX", 3.0, end="2018-12-31")[["date", "r_u"]].dropna().reset_index(drop=True)
lr = np.log1p(s["r_u"].astype(float).to_numpy())
rv = pd.Series(lr).rolling(21, min_periods=21).std().to_numpy() * math.sqrt(252)
d = pd.DatetimeIndex(s["date"])
m = d >= "1986-01-02"
x = rv[m & np.isfinite(rv)]
print("RV21 1986-2018: p33 %.4f median %.4f p67 %.4f n %d" % (np.quantile(x, 1/3), np.median(x), np.quantile(x, 2/3), len(x)))
on, off = rv > 0.1595, rv < 0.1309
st = np.full(len(rv), np.nan); st[off & ~on] = 0; st[on] = 1
hs = pd.Series(st).ffill().fillna(0).to_numpy()
nxt = np.r_[lr[1:], np.nan]
base = m & np.isfinite(nxt)
for k, nm in ((0, "calm"), (1, "high")):
    sel = base & (hs == k)
    print(nm, "share %.3f next-session vol %.4f" % (sel.sum() / base.sum(), np.std(nxt[sel]) * math.sqrt(252)))
hm = hs[m]
print("changes/yr %.2f high spells %d sessions %d" % (np.sum(np.diff(hm) != 0) / (m.sum() / 252), int(np.sum(np.diff(np.r_[0, hm]) == 1)), int(m.sum())))
```

Output:

- p33 0.1070, median 0.1309, p67 0.1595 (n = 8,318).
- Calm: share 0.598, next-session vol 0.1201.
- High: share 0.402, next-session vol 0.2446.
- 3.24 changes a year; 54 high spells.

### B.8 `calendar_counts.py`: turn-of-month windows by exit session, quarters per window, first dates

```python
"""Calendar counts on DEV dates (no returns): turn-of-month windows assigned by exit session, quarters per window,
and the first sessions of the sector and DJI series."""
import sys
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
d = pd.DatetimeIndex(LD.load_synth("SPX", 3.0, end="2018-12-31")["date"])
d = d[d >= "1985-01-01"]
per = d.to_period("M")
months = pd.Series(np.arange(len(d)), index=d).groupby(per.values)
pos = {p: g.values for p, g in months}
wins = []
keys = sorted(pos)
for i, p in enumerate(keys[:-1]):
    cur, nxt = pos[p], pos[keys[i + 1]]
    if len(cur) < 2 or len(nxt) < 3:
        continue
    entry, exit_ = cur[-2], nxt[2]
    wins.append((d[entry], d[exit_], exit_ - entry))
w = pd.DataFrame(wins, columns=["entry", "exit", "held"])
for a, b in (("1990-01-01", "2005-12-31"), ("2006-01-01", "2018-12-31"), ("1990-01-01", "2018-12-31")):
    sel = (w["exit"] >= a) & (w["exit"] <= b)
    print(f"TOM windows with exit in {a}..{b}: {int(sel.sum())}; sessions held {sorted(w.loc[sel, 'held'].unique())}")
for a in ("1986-01-02", "1990-01-03", "1992-01-02", "1998-12-22", "1999-01-26"):
    q = d[(d >= a) & (d <= "2018-12-31")].to_period("Q")
    vc = pd.Series(q).value_counts()
    print(f"quarters from {a}: {len(vc)} (with >= 40 sessions: {int((vc >= 40).sum())})")
for key in ("TECH", "DJI", "RUT", "MID", "NDX"):
    s = LD.load_synth(key, 3.0 if key != "STAPLES" else 2.0, end="2018-12-31")
    print(key, "first", s["date"].iloc[0].date(), "first r_u", s.dropna(subset=["r_u"])["date"].iloc[0].date())
```

Output:

- Turn-of-month windows by exit session: 192 (1990-2005), 156 (2006-2018), 348 (1990-2018); 4 sessions held in
  every window.
- Quarters: 132 from 1986, 116 from 1990-01-03, 108 from 1992, 81 from 1998-12-22 (80 with at least 40 sessions),
  80 from 1999-01-26.
- First dates: TECH 1998-12-22 (first `r_u` 1998-12-23); DJI 1992-01-02; RUT 1987-09-10; MID 1981-01-02; NDX
  1985-10-01.
- HOLDOUT windows (exits 2019-01-02 .. 2026-11-27) are counted by calendar arithmetic, not from data: 95, from the
  December 2018 window to the October 2026 window. Pooled clean windows: 156 + 95 = 251, which matches THEORY 8.5.

### B.9 `s3_states.py`: S3 member states, volatility and Kelly

```python
"""DEV descriptive: per-sector RV21 hysteresis states (S3), state shares, next-session volatility and the
kink-aware Kelly at the 5% premium prior. No strategy returns are computed."""
import sys, math
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np, pandas as pd
import letf_data as LD
import theory_letf as T

CUTS = {"TECH": (0.2334, 0.1731), "FIN": (0.2371, 0.1772), "ENERGY": (0.2540, 0.2150), "HEALTH": (0.1718, 0.1411),
        "INDU": (0.1980, 0.1578), "MATERIALS": (0.2313, 0.1887), "UTIL": (0.1729, 0.1460), "DISC": (0.2130, 0.1635),
        "STAPLES": (0.1456, 0.1166)}
for key, (on_cut, off_cut) in CUTS.items():
    s = LD.load_synth(key, 2.0, end="2018-12-31")[["date", "r_u"]].dropna().reset_index(drop=True)
    lr = np.log1p(s["r_u"].astype(float).to_numpy())
    rv = pd.Series(lr).rolling(21, min_periods=21).std().to_numpy() * math.sqrt(252)
    on, off = rv > on_cut, rv < off_cut
    st = np.full(len(rv), np.nan); st[off & ~on] = 0; st[on] = 1
    hs = pd.Series(st).ffill().to_numpy()            # NaN before the first valid RV21
    d = pd.DatetimeIndex(s["date"])
    m = (d >= "1999-01-25") & np.isfinite(hs)
    nxt = np.r_[lr[1:], np.nan]
    row = [key]
    for k, nm in ((0, "calm"), (1, "high")):
        sel = m & (hs == k) & np.isfinite(nxt)
        sig = float(np.std(nxt[sel]) * math.sqrt(252))
        kel = T.kelly_leverage(0.03 + 0.05, sig, 0.03, T.COST["spread"])
        row.append(f"{nm} share {sel.sum() / (m & np.isfinite(nxt)).sum():.3f} vol {sig:.4f} kelly {kel:.2f}")
    ch = int(np.sum(np.diff(hs[m]) != 0))
    row.append(f"changes/yr {ch / (m.sum() / 252):.2f}")
    print(" | ".join(row))
```

Output: the S3 table in section 8.2.

### B.10 `spx_open_quality.py`: presence of the SPX open excursion by period (data quality, DEV dates)

```python
"""Data-quality check only (no performance): presence of the SPX open excursion xo by period, DEV dates."""
import pandas as pd

p = pd.read_parquet("/home/user/fear-signal/data/raw/letf/synth/SPX_L+3.parquet")
p.index = pd.to_datetime(p["date"])
p = p[(p.index >= "1985-01-01") & (p.index <= "2018-12-31")]
has_xo = p["xo"].notna()
for a, b in [("1985-01-01", "1993-01-28"), ("1993-01-29", "1993-12-31"), ("1994-01-01", "1999-12-31"),
             ("2000-01-01", "2005-12-31"), ("2006-01-01", "2018-12-31")]:
    s = has_xo[(has_xo.index >= a) & (has_xo.index <= b)]
    print(a, b, "sessions", len(s), "share with open", round(float(s.mean()), 3),
          "share with high/low", round(float(p.loc[a:b, "xh"].notna().mean()), 3))
```

Output:

```
1985-01-01 1993-01-28 sessions 2042 share with open 0.362 share with high/low 1.0
1993-01-29 1993-12-31 sessions 234 share with open 0.991 share with high/low 1.0
1994-01-01 1999-12-31 sessions 1515 share with open 0.997 share with high/low 1.0
2000-01-01 2005-12-31 sessions 1508 share with open 1.0 share with high/low 1.0
2006-01-01 2018-12-31 sessions 3271 share with open 1.0 share with high/low 1.0
```


### B.11 `holdout_power.py`: formula power of HOLDOUT-only tests at the first Holm step over K = 22

No data is read. The inputs are THEORY's per-window Sharpe ratios for the turn of the month (8.5) and the expected
HOLDOUT t of the always-on maps (A.4 and section 8.1 here).

```python
"""Formula power of HOLDOUT-only tests at the first Holm step over K = 22 (no data; THEORY's expected t values)."""
from scipy import stats
import math

alpha_star = stats.norm.sf(2.0)            # 0.02275, the owner's t >= 2 one-sided
K = 22
a1 = alpha_star / K                        # first Holm step
# C: per-window Sharpe ratios of the registered comparison (THEORY 8.5): 0.263 published, 0.111 at 42%
for label, sr in (("C published", 0.263), ("C 42%", 0.111)):
    for n in (95, 251):
        df = n - 1
        tcrit = stats.t.isf(a1, df)
        nc = sr * math.sqrt(n)
        pw = stats.nct.sf(tcrit, df, nc)
        print(f"{label}: n {n} expected t {nc:.2f} first-step t_crit {tcrit:.3f} power {pw:.3f}")
# D1: always-on, expected HOLDOUT t 0.47 vs 1x (THEORY A.4), quarters ~32
for et in (0.36, 0.47):
    df = 31
    tcrit = stats.t.isf(a1, df)
    print(f"D expected t {et}: t_crit {tcrit:.3f} power {stats.nct.sf(tcrit, df, et):.4f}")
print("first-step t_crit at df 11:", round(stats.t.isf(a1, 11), 3), " df 31:", round(stats.t.isf(a1, 31), 3),
      " df 94:", round(stats.t.isf(a1, 94), 3), " normal:", round(stats.norm.isf(a1), 3))
```

Output:

```
C published: n 95 expected t 2.56 first-step t_crit 3.168 power 0.281
C published: n 251 expected t 4.17 first-step t_crit 3.113 power 0.852
C 42%: n 95 expected t 1.08 first-step t_crit 3.168 power 0.021
C 42%: n 251 expected t 1.76 first-step t_crit 3.113 power 0.090
D expected t 0.36: t_crit 3.362 power 0.0030
D expected t 0.47: t_crit 3.362 power 0.0041
first-step t_crit at df 11: 4.005  df 31: 3.362  df 94: 3.168  normal: 3.08
```

### B.12 `f_trigger_alt.py`: chained S&P 500 down-day episodes at -2%, -2.5% and -3% (trigger frequencies, DEV dates)

It reads ^GSPC closes through the guarded loader and computes only trigger counts and formula thresholds. The counts
match draft A's Appendix A.2 (75 / 51 / 37 DEV episodes; 18.0 / 12.2 / 8.9 expected on HOLDOUT; P 0.94 / 0.56 /
0.18).

```python
"""Trigger frequencies only (no performance): chained S&P 500 down-day episodes at -2%, -2.5%, -3%, DEV dates."""
import sys
sys.path.insert(0, "/home/user/fear-signal/research/fy/code")
import numpy as np
from scipy import stats
import letf_data as LD

def episodes(flag_idx, gap=20):
    n = 0; last = -10**9
    for i in flag_idx:
        if i - last > gap:
            n += 1
        last = i
    return n

spx = LD.load_bars("^GSPC", end="2018-12-31")
spx = spx[spx["date"] >= "1986-01-02"].reset_index(drop=True)
r = spx["close"].pct_change().to_numpy()
d = spx["date"]
years = {"1986": 33.0, "1990": 29.0, "1993-02-01": 25.9}
for th in (0.02, 0.025, 0.03):
    fl = r <= -th
    row = [f"down {th:.3f}: days {int(np.nansum(fl))}"]
    for start, yrs in years.items():
        m = (d >= (start if "-" in start else f"{start}-01-01")).to_numpy()
        n = episodes(np.flatnonzero(fl & m))
        row.append(f"from {start}: {n}")
    n86 = episodes(np.flatnonzero(fl))
    lam = n86 / 33.0 * 7.9
    row.append(f"expected HOLDOUT {lam:.1f}, P(>=12) Poisson {stats.poisson.sf(11, lam):.2f}")
    print(" | ".join(row))

# Formula detection thresholds for the -2% trigger (no data beyond the counts above)
a1 = stats.norm.sf(2.0) / 22
for label, n in (("DEV 1986-2018", 75), ("DEV from 1993-02-01 (Y1)", 59), ("HOLDOUT expected", 18), ("pooled about", 93)):
    tc = stats.t.isf(a1, n - 1)
    print(f"{label}: n {n}: SR at t = 2 single {2 / np.sqrt(n):.3f}; first-step Holm-K t_crit {tc:.3f}, "
          f"SR for 50% power {tc / np.sqrt(n):.3f}; normal z 3.080 -> {3.080 / np.sqrt(n):.3f}")
```

Output:

```
down 0.020: days 287 | from 1986: 75 | from 1990: 64 | from 1993-02-01: 59 | expected HOLDOUT 18.0, P(>=12) Poisson 0.94
down 0.025: days 153 | from 1986: 51 | from 1990: 44 | from 1993-02-01: 40 | expected HOLDOUT 12.2, P(>=12) Poisson 0.56
down 0.030: days 91 | from 1986: 37 | from 1990: 30 | from 1993-02-01: 28 | expected HOLDOUT 8.9, P(>=12) Poisson 0.18
DEV 1986-2018: n 75: SR at t = 2 single 0.231; first-step Holm-K t_crit 3.193, SR for 50% power 0.369; normal z 3.080 -> 0.356
DEV from 1993-02-01 (Y1): n 59: SR at t = 2 single 0.260; first-step Holm-K t_crit 3.225, SR for 50% power 0.420; normal z 3.080 -> 0.401
HOLDOUT expected: n 18: SR at t = 2 single 0.471; first-step Holm-K t_crit 3.630, SR for 50% power 0.856; normal z 3.080 -> 0.726
pooled about: n 93: SR at t = 2 single 0.207; first-step Holm-K t_crit 3.170, SR for 50% power 0.329; normal z 3.080 -> 0.319
```
---

*End of draft B.*
