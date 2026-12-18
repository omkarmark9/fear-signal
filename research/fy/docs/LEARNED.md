# LEARNED: what this repo already knows, for the fy program

Phase LEARN of `research/fy/`, written 2026-12-18. The fy program looks for a policy
**F** (buy or do not buy) plus **y** (sell at +x% after buying) that maximizes the log growth of principal.
Its universe is the 134 AI names in `src/fearsignal/universe.py` (`tickers()`) plus SMH. It may trade stocks,
ETFs and level-2 options (long calls, long puts, covered calls, cash-secured puts), with no spreads, no shorting,
at most 25% of the book in one name, and options in 100-share lots.

This file is the base the next phases build on. Every study in the repo is listed once in section 1, so no test
is repeated by accident. Read section 0 first.

**Conventions**
- Money is per $10,000 staked. The file holds no account data.
- Each number names the file it comes from, repo-relative unless it says otherwise.
  - `[fy]` means re-derived by `research/fy/code/learn_facts.py` into `research/fy/results/learn_facts.json`.
    That script only re-summarizes data the earlier studies had already read. It fits nothing and tests no rule.
    It runs with `/home/user/.venv-edge/bin/python -I research/fy/code/learn_facts.py` in a few seconds.
  - `scratch:` means the uncommitted session folder
    `/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/`. Those files can
    vanish, so treat the numbers as notes, not records.
- Windows differ by study. Section 1.1 lists them, and each row states its own.
- Labels are each study's own words (pass, fail, promising, tested, not supported, killed, OFF).
- t is each study's own statistic: episode-clustered, block bootstrap, or Newey-West, as its source states.
  A "trade" mean and an "episode" t are different objects, and several studies report both.

---

## 0. The short version

1. **No entry signal has survived a locked read.** Each of these failed, or stayed "promising" with t below 1.3,
   when read once on data it had not seen (sections 1.3-1.9):
   - model 2's SR, ND and RF rules;
   - the 215-trial v2 search;
   - H_VOL and the insider-buying family IB;
   - the CW momentum family;
   - the levered T and M families and T10;
   - the PyTorch round.
2. **Exits alone do not add edge.**
   - 0 of 23 exit rules beat their holding-time controls on DEV.
   - Both exit finalists failed on HOLDOUT.
   - Mean log per trade falls with holding time almost exactly as optional stopping predicts:
     0.041 - 0.0040 x hold, R^2 0.78 (`research/levered/docs/REPORT.md` section 5).
   - So a take-profit y adds value only if someone pays for it, for example the premium of a covered call.
3. **Model 1's validated skill is risk, not return.**
   - Its fear reading does not predict returns: H5, Hodrick t 0.70.
   - Its volatility yardstick beats EWMA out of sample, at about half the dev size:
     QLIKE -0.046 at h 5 (t -1.30) and -0.060 at h 20 (t -1.35) (`docs/TRADING.md`).
   - It adds nothing significant beyond listed implied volatility: H_VOL1 t 0.97 on dev, 0.82 in 2026.
4. **"Options are rich" holds for the median month on these names, not for the mean.**
   - Sample: 1,020 ATM 28-day straddles on 30 names, 2024-26 (KT1).
   - Before costs the buyer's median was -12.4% of premium, but the mean was **+6.5%**.
   - Realized volatility averaged implied volatility: mean log(RV/IV) -0.013 [fy].
   - On H_VOL's 10 names, realized volatility ran above implied (mean log +0.032 on dev, +0.082 in 2026), and
     buyers made +11.4% and +27.8% on average.
   - The brief's "typical straddle lost 18.7%" is the median net return of KT1's 688 straddles with no earnings
     report in their life. Their mean was -1.7% (`outputs/options/kill_result.json`).
5. **"About 2.4x too many -15% stop-outs" is real but narrow.**
   - It compares a driftless lognormal at a 30-day IV *index* against realized frequencies: stop forecast 0.144,
     realized 0.061, ratio 2.36.
   - It covers 7 large underlyings over 2023-26 (AAPL, AMZN, GOOGL, IBM, QQQ, SMH, SPY), not traded smiles on
     the AI universe.
   - Trailing volatility with a CAPM drift (B1) shrinks the ratio to 1.46x on the same rows. Across the universe
     in 2023-25, B1 over-forecast stops by 1.27x.
   - The sign reversed in 2026: stops came 0.334 against K1's 0.260.
   - For young IPOs, stops were *under*-predicted: 51% came first against 42% forecast.
6. **Earnings drive single-name tails** (1,645 reactions, 2023-11..2026-11) [fy]:
   - The median |reaction| is 7.2%, and 34.8% of reactions exceed 10%.
   - About 87% of the move is already in the opening gap, so a stop order cannot cap the loss.
7. **Buying after a -10% day is the most persistent positive descriptive effect, but it does not hold up as a
   rule.**
   - Raw numbers: S8 +3.25% over 5 sessions (t 4.65, 195 episodes); R1, the liquid version, +2.79% (t 2.69).
   - It is clustered: two episodes carry 58% of the returns.
   - In market-wide drops it is beta: QQQ-hedged t -0.11.
   - It is absent for a name's first drop and for young listings.
   - Its Kelly-sized version, T10, lost money on HOLDOUT.
8. **Lots and the 25% cap decide what can be traded.**
   - The median universe price is $162 [fy].
   - One 100-share covered call or cash-secured put inside a 25% cap needs a book of 400 x price: a median of
     about $64.8k.
   - Per $10,000 staked, only the 18 names priced at $25 or less can carry one lot.
9. **Costs decide option results.**
   - KT1's top-third straddles earned +8.2% at zero cost, +2.8% at the snapshot costs and -2.0% at twice those
     costs.
   - The median half-spread is 3.35% of premium.
10. **No option history is on disk beyond ATM monthlies.**
    - What exists: ATM monthly closes on 40 names, one quote snapshot (2026-12-09), and Yahoo chain snapshots
      since 2026-12-10.
    - There is no smile, no OTM strike and no bid/ask history, so no covered-call or cash-secured-put rule has
      ever been tested here.
    - The levered study's option rules T15-T17 are marked "not run: no option history"
      (`research/levered/docs/PREREG.md:197`).

---

## 1. Every hypothesis, strategy and model already tested

### 1.1 Windows and units by study

| Study | Development / selection | Locked read | Unit | Source |
|---|---|---|---|---|
| Model 1 (fear signal) v2/v3 | dev 2023-2025, walk-forward | 2026 holdout, read once. v3 is frozen 2026-11-23, and its 400-session prospective read is due about mid-2028 | name-days | README.md, docs/V3.md |
| Model 2 v1 (SR, ND, RF) | dev 2024-01..2025-12 | 2026 (one read, to 2026-11-27) | events; the 1/H constant-capital series | docs/TRADING.md |
| Model 2 v2 search | dev 2024-25 | 2026 read of the 5 StepM survivors | 215 trials | research/trading/v2/LOG.md |
| H_VOL | expiries 2024-02..2025-12: 229 pairs, 23 months | 2026 expiries: 110 pairs | ATM straddles, about 28 days | research/trading/v2/H_VOL.md |
| KT1 (options kill test) | none: a single test, decided by prior rules | 34 monthly expiries 2024-02-16..2026-11-20, 30 new names | ATM straddles | research/options/KILL_TEST.md |
| IB (insider buying) | dev 2024-25 | 2026 never read | Form 4 events | research/trading/v2/PLAN_insider.md |
| CW (residual momentum) | dev 2024-25 | forward only; retired 2026-12-08 before any read | 21-session cohorts | research/trading/long/CW.md |
| Edge P vs Q odds | origins every 5th session 2024-01-02..2025-12-31: 11,488 forecasts, 99 dates | 2026 confirmation: 5,433 forecasts, 45 dates. The live record starts 2026-12-10 | name-origins | research/edge/PREREG_P.md sections 6-7 |
| Edge section 8 (vs IV indices) | origins 2023-01-03..2026-10-02, 941 dates (2026 is seen data) | - | 4,511 exit rows | research/edge/results/a4_restated.md |
| ANT single-stock study | panel 2022-26 (event studies, with checker re-derivations) | best-of-4-years picked, then the fifth year held out | events | research/single/REPORT.md |
| RSI | 2022-01-03..2026-11-24 | - | 1,180 signals | research/rsi/REPORT.md |
| Reddit ideas | 2022-26 | - | events | research/reddit/REPORT.md |
| Levered (2x funds, Kelly, ML, exits) | DEV 2022-01-03..2025-06-30 (875 sessions) | HOLDOUT 2025-07-01..2026-11-27 (356 sessions), read once | 21-session blocks; events | research/levered/docs/PREREG.md:74-79 |
| PyTorch round | DEV, 15 blocks | never read | 21-session blocks | scratch: levered/results/dev/P0x/summary.txt |

### 1.2 Model 1: the fear signal and its layers (a risk forecaster)

**What model 1 forecasts.** Each session it publishes, for every name:
- Z, the fear z-score;
- F;
- I;
- q_next, the chance that tomorrow's low falls 3 or more own robust sigmas below today's close.

For the market it publishes M, M_pct, breadth and a systemic-day label: at least 10% of names dipped by 2 or more
own sigmas.

**How it is scored.** Brier and log loss against climatology, with one locked read (README.md;
docs/PREREGISTRATION_v3.md).

**The live record cannot be pooled before its declared reads** (docs/LIVE.md:313-336, the never-aggregate rule).

| ID | Hypothesis or rule | Window | Headline | Label | What it showed | Source |
|---|---|---|---|---|---|---|
| M1-H1 | M tracks VXN in 5-session changes | 2026 holdout | Spearman 0.548 (95% CI 0.39-0.67); levels 0.81 | pass | M is a fair market-fear gauge | README.md:79 |
| M1-H3 | Z reads high when a name is hit, with no false panic (H3b) | 2026 | 559/559 three-sigma loss days had Z >= 1.5; 0/139 panics came without a dip | pass | a descriptive alarm | README.md:80 |
| M1-H2 | the q_next tail forecast is calibrated and skilful | 2026 | slope 0.801 (s.e. 0.118, against a floor of 0.8); Brier skill +0.7% vs climatology (t 1.44) | pass, at the boundary | tail odds barely beat climatology | README.md:81 |
| M1-H2b | q_next beats an \|x\| EWMA | 2026 | +1.7% Brier skill | claimed | | README.md:82 |
| M1-H1b | the v2 market index beats v1's | 2026 | -0.035 (CI -0.077..+0.001) | not claimed | | README.md:83 |
| M1-H4 | model 1 adds to a HAR volatility forecast | 2026 | DM-HLN t 0.86 | fail | no volatility information beyond HAR | README.md:84 |
| M1-H5 | model 1 predicts returns | 2026 | Hodrick 1B t 0.70 | fail | the fear level is not a return signal | README.md:85 |
| M1-V3a | v3: market scale BL | dev | +0.043 Spearman | adopted | | docs/V3.md |
| M1-V3b | v3: tail-calibration change | dev | t 0.66 | no change | | docs/V3.md |
| M1-V3c | v3: feature F5 | dev | +0.0024 nats/obs, SPA p 0.006, but the signature check failed | not adopted; prospective challenger | | docs/V3.md |
| M1-F2 | earnings layer: q_next on reaction sessions | 2023-26 point-in-time | q' = 0.3352 on reaction sessions (542 hits in 1,617 reaction stock-days, of 99,200); d_N -0.1409 | frozen and declared | a reaction session has about a 1-in-3 chance of a >= 3 sigma low | docs/LAYERS.md |
| M1-V1 | volatility layer: shrinkage plus earnings multiplier | dev fit; 2026 check | log F'5 = -0.8418 + 0.8689 log F5 + 1.2500 E5 (a report in t+1..t+5 multiplies variance by 3.49); log F'20 = -0.7025 + 0.8045 log F20. 2026 QLIKE -0.077 (t -5.4) at h 5, -0.024 (t -5.5) at h 20 | frozen and declared | shrinkage and the earnings multiplier remove most of the volatility bias | docs/LAYERS.md |
| M1-VB | the 2026 volatility point | 2026 | realized volatility was about 1.17x the point (log bias +0.16, t 3.5). The 80% range covered 81%, with lopsided misses | known bias | about half of it came from Oct-Nov 2026 | docs/LIVE.md:46-50 |
| M1-AR | the at-risk ranking by q_next | v3 in-sample (outputs/reports/caveats.json) | within-day AUC 0.574 over 601 days. The daily top 5 were hit 1.78x as often as all names (0.0601 vs 0.0338) but realized only 0.73 of their stated q. After 20 or more shock names, realized/sum(q) was 1.50 (37 sessions) | descriptive | q is roughly a trailing-volatility screen; the risk after shock days is under-stated | docs/LIVE.md:456-473 |
| M1-QL | sizing yardstick: QLIKE vs EWMA | dev -0.109/-0.107; one 2026 read | -0.046 at h 5 (t -1.30); -0.060 at h 20 (t -1.35) | held, at about half the size | model 1's value is risk sizing | docs/TRADING.md:204-212 |

### 1.3 Model 2 v1: the trading model (retired 2026-12-08)

**Variables.** x is the drawdown to the low in own sigma, v the segment-relative beta residual and g_seg the
segment-relative overnight gap (docs/TRADING.md "What model 2 reads from model 1").

**Retirement.** Model 2 was retired at the owner's request, and no prospective event was ever read
(research/trading/v2/LOG.md:1395-1419).

| ID | Exact rule | Window | Headline | Label | What it showed | Source |
|---|---|---|---|---|---|---|
| SR1 | systemic reversal, long, H 5. On a systemic day, names with x >= 2, v <= -1.5 and g_seg > -2; the top 10 by v | dev 2024-25; 2026 | dev -3.4 bp/day (t -0.86), -0.30% per 5 sessions, 490 events, 52nd placebo percentile. 2026 +19.8 bp/day (t 2.09), +0.36% per event | failed dev; OFF | buying a market-wide dip did not work on dev and worked in 2026: a regime flip | docs/TRADING.md; research/trading/candidates.md |
| SR2-SR4 | SR variants (H 10, other caps) | dev | inside SR's 1-SE family; none passed | OFF | | research/trading/candidates.md |
| ND1 | news drift. Not systemic, x >= 3, v <= -2, g_seg <= -2 (a stock-specific overnight gap-down); the top 5 by v; H 20. Measured as beta x R_B - R_i - cost: bearish information, not tradable as a short | dev; 2026 | dev +17.5 bp/day (t 2.54), +2.32% per 20 sessions, 145 events; clustered t 1.80/1.57; SPA p 0.020; the 51 untouched events +0.51% (t 0.24). 2026 +6.4 bp/day (t 0.61), +2.08% (54 events) | Tier 1 pilot; 2026 uninformative | at best an avoid list | docs/TRADING.md; candidates.md:105-125 |
| ND2-ND3 | ND at H 40 and H 10 | dev | inside ND's 1-SE family | not chosen | | candidates.md |
| RF1 | staircase overlay: cut market exposure when M_pct crosses a level, step back +0.25 per calm session | dev; 2026 | dev variance ratio 0.842 (one episode); 2026 0.992 | OFF: failed its 2026 read | | docs/TRADING.md |
| RF2 | volatility-target overlay | dev | not chosen | OFF | | candidates.md |
| GATE | placebo calibration of the v1 gate | dev | false adoption 5.0%, 4.0% and 9.0% | | the gate is roughly at its nominal size | docs/TRADING.md |

### 1.4 Model 2 v2: the 215-trial search (dev 2024-25; registry `outputs/trading/v2/trials.jsonl`)

**Registry statistics.**
- 215 trials, including v1's 10.
- Effective independent trials: 14.6.
- Romano-Wolf StepM (FWER 10%, critical t 3.14) rejected 5 trials.
- PBO 0.184.
- The best deflated Sharpe ratio is 0.87, against 0.95 required.

**The t column below** is each trial's performance series t on dev (research/trading/v2/LOG.md:36-160).

| ID | Family and rule | Trials | Dev t | Label | What it showed |
|---|---|---|---|---|---|
| V2-E1 | news drift, ND generalized (bearish information). Day calm or any; x >= {2,3}; g_seg <= {-1.5,-2.5}; v <= -2; cap 5; H {5,10,20,40} | 32 | +0.56..+1.98 | none | positive in all 32, never significant |
| V2-E2 | good-news drift, long. Calm day; g_seg >= {1.5,2.5}; r >= sigma; relvol >= {1,2}; H {5..40} | 16 | -3.11..-0.17 | none | negative in all 16: good-news gaps on calm days reverse |
| V2-E3 | systemic reversal, long, SR generalized. Delay {1,2}; v <= {-1.5,-2.5}; M_pct filter | 24 | -1.77..+1.54 | none | v <= -2.5 positive at H 10; v <= -3 negative |
| V2-E4 | earnings reaction drift. Reactions with \|v\| >= {1.5,3}: bad ones as bearish information, good ones held long | 12 | bad +1.8..+2.9; good -0.6..-2.2 | none | good reactions held long lose |
| V2-E5 | cross-sectional fear factor. Rank names by Z or I; hold the lowest or highest 10 | 8 | -1.35..-0.20 | none | fear rank does not sort returns |
| V2-P | risk-based weights (P1-P5: inverse vol, q_next exclusion, minimum variance) | 9 | -0.62..+0.81 | none | no Sharpe gain |
| V2-T | market overlays (T1 staircase, T2 vol target) | 7 | -0.58..+1.33 | none | |
| V2-E2F | good-news gap-ups faded | R2 | up to +2.28 | none | |
| V2-E6 | idiosyncratic gap of either sign, bearish information | R2 | +2.60 (H 10) | none | |
| V2-MAX | MAX / IVOL avoidance | R2 | -0.35 / -0.96 | none | the classic anomalies do not hold here |
| V2-CB | clean long-only basket (gap names removed, H 20) | R2-R3 | +2.72 | none | |
| V2-E7 | earnings reaction of either sign >= 3 sigma, as bearish information | R3-R4 | +3.17 (H 20), +3.65 (H 40), +3.38 (H 40, inverse vol) | StepM survivor; 2026 t 0.57 / -0.07 / -0.24 | **did not replicate** |
| V2-E7M | E7 conditioned on model 1 | R4 | calm +3.09 vs high fear +1.36; Z >= 2 +2.92 | none | model 1 adds nothing to the news rule |
| V2-E8 | EPS surprise, good surprises long | R5 | -2.0 | none | |
| V2-E9 | beat and drop | R5 | +2.26 (H 40) | none | |
| V2-E10 | announcement premium: a long held through the report | R5 | +1.74 held through (sold at the reaction open), +0.20 sold the session before | none | per event +0.65% vs +0.03% (876 events, 12 episodes; docs/LAYERS.md:486-491) |
| V2-E11 | no-news losers bought as reversals / no-news winners as bearish information | R6-R7 | losers -3.5..-3.9 (faded +3.16); winners +3.30 (H 5); E11F +3.16 (H 10) | survivors; 2026 t -0.50 / -0.38 | **buying no-news losers lost**; the survivors did not replicate |
| V2-E12 | buy after a segment shock (segment continuation) | R6 | -2.13 (H 5), -1.90 (H 20) | none | (research/trading/long/CW.md:65) |
| V2-Q | model 1's q_next spike as a signal | R6 | about 0 | none | |
| V2-E14 | unified any-shock rule | R7 | +0.05..+1.67; its clean basket null | none | the "news shock" theme does not survive unification |

**2026 read of the five StepM survivors** (outputs/trading/v2/holdout_2026.json).
- E7 H 20: dev t 3.17, 2026 t 0.57, event mean +1.00%.
- E7 H 40: 3.65 -> -0.07, +0.70%.
- E7 H 40 inverse vol: 3.38 -> -0.24.
- E11 winners H 5: 3.30 -> -0.50, -0.94%.
- E11F H 10: 3.16 -> -0.38, -0.75%.

None replicated, so the deflated-Sharpe gate was right to reject them.

### 1.5 Options tests and the other model-2 families

| ID | Exact rule | Window | Headline | Label | What it showed | Source |
|---|---|---|---|---|---|---|
| HV1 | H_VOL1: OLS of log RV on [1, log IV, log sigma~]; c on log sigma~ > 0. ATM call+put Robinhood closes on 10 names (AMD, MU, INTC, QCOM, AMAT, ORCL, PLTR, CRM, TSM, MSFT); entry at the last session >= 28 calendar days before a monthly expiry | dev 229 pairs; 2026 110 pairs | c 0.12 (s.e. 0.12, t 0.97, p 0.17); 2026 0.18 (t 0.82, p 0.21) | not supported | model 1's sigma~ adds nothing beyond IV | research/trading/v2/H_VOL.md:150 |
| HV2 | H_VOL2: straddles bought when sigma~ >= IV beat those bought when sigma~ < IV (5% flat round-trip cost; months bootstrapped) | same | +14.5 points (+17.0% vs +2.5%), **p 0.053** (fails 0.05); 2026 +27.6 points (+33.6% vs +6.0%), p 0.11. No-earnings pairs: +22.7 points (p 0.050), 2026 +40.8 points (p 0.028) | not supported | it is a period effect: RV ran above IV in 2024-26 | H_VOL.md:152-155 |
| HV3 | H_VOL3: the sigma~ >= IV group makes money | same | +17.0% (p 0.028); 2026 +33.6% (p 0.017) | reported only | all pairs: mean +11.4% (median -8.0%) on dev, +27.8% (+11.8%) in 2026 | H_VOL.md:153; [fy] |
| HV-PH | post-hoc QLIKE: sigma~ vs IV vs IV x 1.127 | dev | QLIKE 0.346 / 0.249 / 0.209 (differential t 1.5 dev, 0.4 in 2026) | post hoc, not significant | listed IV is the better volatility yardstick | H_VOL.md; docs/TRADING.md |
| KT1 | Within each monthly expiry, rank no-earnings names by x = log(sigma~_tot / IV_tot); buy the top third's ATM straddle at the trade-day close; hold to expiry. P1: weighted within-month Spearman(x, net) > 0 at p < 0.05; P2: top-third mean net > 0; P3: top minus bottom > 0 | 30 new names; 34 expiries 2024-02-16..2026-11-20; 688 primary pairs | P1 0.027 (95% -0.047..0.100), p 0.24 **FAIL**; P2 +2.8%; P3 +1.0%. S9: the top third +8.2% at zero cost, +3.2% at 5% flat, +2.8% at snapshot costs, -2.0% at 2x costs | FAIL; lead retired, no variants allowed on this data | the H_VOL lead did not transfer to new names | research/options/LOG.md:448-490; outputs/options/kill_result.json |
| IB | Insider purchases. Quiver Form 4, code P, officers and directors; signal at the first session >= the file date; long. Grid: value {$50k, $250k} x H {20, 60} x {no filter, name fear Z >= 1.5 within 10 sessions, market fear M_pct >= 1.0}; 10 bp; delay 1 | dev 2024-25 | all 12 t negative (-0.19..-1.91; 11-59 events); per-event means -0.6%..-13.1%. StepM critical t 3.15 (union of 227 trials) or 2.14 (IB alone); PBO 0.17; N_eff 15.9 | not supported; 2026 not read | insider buying into fear lost money | research/trading/v2/PLAN_insider.md; LOG.md:580-620 |
| CW1 | Residual momentum, "frog in the pan". Every 21st session, the residual u* over t-125..t-21 against the AI basket; top third by MOM > 0; the more continuous half by information discreteness; ND1 names blocked; H 63 | dev 2024-25 | gate +4.10 bp/day (se 2.94, t 1.40, 10.3%/yr); SPA_c p 0.150; C3 -2.56%; DSR 0.098; PBO 0.172; CR1 t 1.13. 190 events (21 cohorts, 87 names): mean +2.92%, median -2.70%. Without the power_cooling segment, t -0.08 | not adopted; retired 2026-12-08 | one segment carried it (25% of events) | research/trading/long/CW.md; outputs/trading/long/CW/dev/dev_result.json |
| CW-noND | CW1 without the ND1 block | dev | 197 events, 21 cohorts | not adopted | | CW.md:172 |

**Counted registry across v2, IB and CW: N = 229 trials** (CW.md:243).

### 1.6 The edge program: P (real-world) vs Q (option-implied) odds; events, drops, pressure, supply

**The exit event ("exit3").** Three outcomes, scored with a categorical log score floored at 1e-4:
- target: a GTC limit at 1.20 x S0, filled at the open when the price gaps through;
- stop: the first close at or below 0.85 x S0;
- time: an exit at the session before the next earnings reaction, or at session 63.

**The models** (research/edge/PREREG_P.md; scoreedge.resolve_exit_on):
- B1 is a lognormal at trailing-63 volatility, with drift r_f + beta x 5%, Brownian-bridge highs and no gaps.
- K1-K3 are GJR filtered-historical-simulation variants.
- B2 is climatology.
- B0_IV is a driftless lognormal at sigma = IV index / 100.
- Q is a risk-neutral FHS fit to the chain, with straddle-matched kappa and a leverage function.

| ID | Exact rule | Window | Headline | Label | What it showed | Source |
|---|---|---|---|---|---|---|
| EP-SEL | choose the P model by mean log score (1-SE rule) | origins 2024-25: 11,488 forecasts, 99 dates | K1 -0.739392, K2 -0.738817, K3 -0.740334, B1 -0.777072; B1-K1 -0.0377 (se 0.0205) | K1 selected | GJR-FHS beat the lognormal on 2024-25 | research/edge/results/select_summary.json |
| EP-CONF | 2026 one-shot confirmation of K1 | 2026: 5,433 forecasts, 45 dates | K1 -0.9118, B1 -0.8865, B2 -1.0957; B1-K1 +0.0253 (t 2.88); B1-B2 +0.209 (t 7.52). In the large: target 0.241 forecast vs 0.301 realized; stop 0.260 vs 0.334; time 0.499 vs 0.365 | K1 failed, so production P = B1 by the prior rule | in 2026 both barriers were hit more often than forecast | results/confirm_summary_K1.json |
| EP-S8 | P vs implied-volatility odds (B0_IV), section 8 (A4, restated in A10) | 2023-01..2026-10, 941 dates, 7 underlyings | B1-IV -0.0497 (t -0.91); K1-IV -0.0556 (t -1.81). By year, B1-IV: 2023 +0.0518 (t 2.70), 2024 +0.0598 (t 5.78), 2025 -0.2319 (t -1.73), 2026 -0.0892 (t -1.40). IBM -0.228 (t -2.31); SMH +0.145 (t 1.49). 13 sell-off episodes: B1-IV +0.0349 (t 0.39) restated, from +0.078 (t 1.58; 4.42 without the 2025-03-03 episode) | no claim | B1 is better calibrated on average but loses per row: it misses regime shifts that IV prices at once | results/a4_restated.md; evalb_summary.json |
| EP-B1S | B1S: daily variance (1-k_H) t63^2 + k_H t252^2 | 2024-25 rows; a second sample | +0.0176 (t 3.82) on 2024-25; +0.002 (t 0.18) on the second sample | logged as a challenger only | | PREREG_P.md:693-706 |
| EP-T3 | A11 T3: volatility estimators for exits and drops (Yang-Zhang E1, HAR E2, Yang-Zhang shrunk E3; for drops D1_LR and D2_HAR) | 17,358 exit rows 2023-25 | E1_YZ +0.0107 (t 2.45), E2_HAR +0.0157 (t 2.07), E3_YZS +0.0140 (t 2.73), each zero or negative in 2023; D1_LR t about 0, D2_HAR t 0.13 | PARTIAL (reported only); D1 and D2 rejected | **B1 under-forecasts the +20% target (0.208 vs 0.243) and over-forecasts the -15% stop (0.209 vs 0.165) in every year 2023-25: an asymmetry no volatility-only change can fix** | PREREG_P.md:1152-1162 |
| EP-X3 | drop odds x3_next_session: the next session's low >= 3 robust sigma below the prior close. F250 vs B1 vs K1 engines | 2024-25 | log score F250 -0.12445, B1 -0.12981, K1 -0.11405; F250-K1 -0.0104 (t -2.48); B1-K1 -0.0158 (t -2.38). K1 calibrated in the large (0.0270 vs 0.0272) | K1 chosen | in 2026 the mean forecast was 0.0216 against a 0.0353 rate (scratch: planres/T1-notes.txt) | results/x3_engine.json; PREREG_P.md:1160 |
| EP-EX8 | drop odds after volatility spikes | 2024-25, t63/t252 high | K1 0.0507, B1 0.0635, realized 0.0442. K1 beats F250 by +0.0356 (t 2.58) and B1 by +0.0346 (t 2.34) | K1 stands | B1 over-forecasts drops after spikes | PREREG_P.md:858-860 |
| EV-K60 | events: earnings reaction-scale model (k60) vs base, pool, DL, own and M2 | 1,576 reactions, 135 names, 2024-01..2026-11 | k60 log score 0.695, cov90 0.906; pool 0.682; DL 0.632; own -0.931; base 0.608. k60-base +0.0869 (t 2.60); M2-base -0.249 (t -2.22). 2026: +0.109 nats (t 2.28). Reaction-day cov90 0.851/0.949/0.916 (2024/25/26) | k60 adopted | the reaction scale is forecastable; reactions run somewhat more negative than predicted (PIT) | research/edge/EVENTS.md section 6; results/events_validation.json |
| EV-C1 | events C1 scale form | 2024-26 | +0.0218 nats (t 2.81), elasticity 0.615 | adopted (A10) | | PREREG_P.md (A10) |
| EV-C3 | C3a market-state regressor; C3b idiosyncratic-sd scale; C3c | A11 T2 | C3a +0.0010 (t 0.48); C3b +0.0161 (t 3.34 by date, 3.08 by week); C3c's window part +0.0030 (t 2.04) did not hold at the verifier's seeds | C3b a prospective challenger; C3a and C3c rejected | | PREREG_P.md:1002-1024, 1150 |
| EV-MKT | model vs market on earnings moves | 95 events (2026-12 chains) | the model's E\|R\| was above the straddle for 80 of 95 events (median ratio 1.169). The model's non-event volatility was a median 1.114x the market's. The market's q05 was published for 52 of 105 smiles | descriptive; not yet scored | the model is wider than the market, mostly in the right tail | EVENTS.md section 8 and :607-608; PREREG_P.md:680 |
| PR-SPY | pressure: SPY close <= S0 exp(-k sd63 sqrt(h)) within h. B1 vs GJR-FHS vs rw21 | 1,246 origins, 2012+ | GJR better at h 1 (k 0.25-2.0: t -2.3..-4.49). B1 under-forecasts big drops (h 1, k 2.5: 0.61% vs 1.61% realized; h 21, k 2.5: 0.74% vs 4.25%) and over-forecasts small ones | production B1 kept for SPY rows | the left tail is fat | results/pressure_validation.json |
| PR-VIX | VIX/VIX3M >= c: AR(1)-GARCH(1,1) FHS vs kernel analog vs climatology | 1,838 origins 2012-26; 13 episodes | beats climatology in every cell (t 1.3-14); calibrated in the large (0.072 vs 0.065 at h 21) but over-confident (slope 0.54 at h 21) | production kept; recalibration was worse out of sample (+0.021, t 2.2) | | research/edge/PRESSURE.md section 3 |
| PR-RATES | 2y and 30y yield barriers; Baa and HY credit | 2016+/2022+; 1995+ | 30y: production beat GARCH (t 1.7-2.5); 2y: slope 0.72 at h 21 | production kept | | PRESSURE.md |
| PR-T4 | S1 ladder; S2 selloff-state SPY path bootstrap; R1 2y recalibration | A11 T4 | S1 +0.011 (t 1.10); SPY close rows -0.013 (t -1.14); R1 -0.0005 (t -0.81). Rates rw252 worse (0.049, t 2.26); SPY GJR after selloffs -0.031 (t -0.47) | rejected or reported | (scratch: planres F7) after sell-off days, SPY >= 1 sigma sqrt(h) down closes came 2.25/1.93/1.42x B1's forecast at h 1/5/21; S2 +0.036 nats/event (t 3.47) but lost in 2013, 2017 and 2023 | PREREG_P.md:1163-1165 |
| SU | supply-chain nowcasts (A6 coverage; A11 T1a Korea semis; T1b ODM revenue) | 2021-25 | coverage TrendForce 0.75, Ornn 0.84, Korea 0.91/0.80, TSMC 0.80-0.92, Quanta 0.89, capex 0.93. T1a K1 -0.00993 (t -2.15); T1b CF1 -0.00173 (t -2.84) | no challenger | not a price signal | PREREG_P.md:1143-1150 |
| ES | early-stop rule (A11 T0) | simulated worlds | thresholds c(40,11) = 2.95, c(115,5) = 2.82; V1 (plain t <= -2) false-retires 6.5-8.0% for exits and up to 10.6% for drops | V1 and V3 rejected | | PREREG_P.md:1139-1142 |
| LIVE | live record (outputs/edge/scores/summary.json, 2026-12-17) | from 2026-12-10 | drop:x3 n 941, event rate 0.0021, model -0.0340 vs market -0.0237 log score (784 paired, 4 origins); exit3 14 resolved | too young to read | the SE is degenerate (about 1e-19) because of the block-bootstrap bug, lesson 12 | outputs/edge/scores/summary.json |

### 1.7 The ANT single-stock study (research/single; panel 2022-26)

**Tier 1: pre-registered event effects.** "Holm" below is the Holm-adjusted p.

| ID | Event and window | Mean | t | Episodes | Holm | Label | Note |
|---|---|---|---|---|---|---|---|
| P1 | lock-up release, CAR[-5,+1] (predicted negative) | +0.59% | 0.31 | 25 | 1.000 | failed | |
| P2 | Nasdaq-100 add, announcement to inclusion close | +1.87% | 1.93 | 22 | 0.278 | promising | 94% of it is the announcement gap |
| P3 | S&P 500 add, announcement to inclusion close | +4.47% | 4.81 | 42 | 0.0001 | tested | untradable: about 90% is the overnight gap |
| P4 | index add, CAR[+1,+10] (predicted negative) | -0.81% | -0.66 | 52 | 1.000 | promising | rests on two names |
| P5 | research initiation, CAR[-5,0] | -2.42% | -1.28 | 26 | 1.000 | failed | |
| P6 | first report after the IPO, CAR[-5,-1] | +1.74% | 1.95 | 27 | 0.278 | promising | thin |
| P7 | fear trigger: AI basket 10-session excess return | +3.25% | 1.67 | 11 | 0.443 | promising | next-close entry +1.23% (t 0.40) |
| P8 | non-earnings 10%+ moves, signed CAR[+1,+5] (reversal) | -0.01% | -0.03 | 206 | 1.000 | promising | flips sign under cleaning |
| P9 | earnings 10%+ moves, signed CAR[+2,+20] (drift) | +0.37% | 0.60 | 166 | 1.000 | promising | does not survive |
| P10 | new listings, sessions 2-60: overnight minus intraday | +0.41%/day | 3.41 (NW) | 33 names (28 ep.) | 0.003 | tested | borderline: t 2.82 without one name; about zero in large IPOs |
| P11 | new listings, sessions 20-120: calendar-time alpha | -0.11%/day | -1.27 | 33 names | 0.615 | promising | |

Source: research/single/REPORT.md:76-86.

**Strategies as trades.** Entry at the close with a time exit. Episodes are non-chaining 5-session episodes; t is the
episode t. Source: REPORT.md:99-114 and FAILURES.md:30-62.

| ID | Rule | Trades / episodes | Mean (median) | Lost | Worst | t (calm / volatile) | Verdict |
|---|---|---|---|---|---|---|---|
| S8 | buy after a -10% non-earnings day, stock, 5 sessions, all names | 3,916 / 195 | +3.25% (+0.89%) | 47% | -70% | 4.65 (3.23 / 4.17) | inflated by penny and illiquid names: without them the episode mean falls from +3.91% to +2.17% (t 3.23) |
| S8-2x | the same with a 2x long fund | 3,916 / 195 | +6.06% (-0.61%) | 51% | -100% | 4.10 | the median is negative |
| S8-fade | fade +10% non-earnings days with a 2x inverse fund | 6,366 / 201 | -1.58% (-1.87%) | 53% | -100% | 1.01 | loses per trade |
| S6 | first-report run-up, stock, d-6..d-1 | 33 / 28 | +2.95% (+1.20%) | 42% | -5.1% | 2.39 | thin |
| S6-2x | the same with a 2x fund and fixed exits | 33 / 28 | +6.50% (+6.21%) | 36% | -15% | 3.05 | best of 3 exit rules |
| S7 | AI basket after a fear trigger, 10 sessions | 1,399 / 11 | +4.62% (+3.32%) | 35% | -56% | 2.29 | 11 episodes, below the 12 bar |
| S3 | S&P add, tradable window | 72 / 42 | +1.13% | 42% | -21% | 1.07 | not significant |
| S5p | after a research initiation, d0..d+10 | 33 / 26 | +1.24% (-1.76%) | 52% | -24% | 1.04 | median negative |
| S5 | buy into a research initiation | 33 / 26 | -1.11% | 42% | -25% | -0.87 | wrong sign |
| S2 / S2b | Nasdaq-100 add, tradable window / last 4 sessions | 42 / 22 | +0.79% / +1.33% | 45% / 43% | -12% | 0.04 / 0.60 | nothing after the gap |
| S4 / S4s | 2x inverse fund after a Nasdaq-100 / S&P inclusion | 42 / 22; 73 / 42 | +4.01% / -0.64% | 45% / 49% | -46% / -49% | 0.23 / 0.13 | nothing |
| S1 / S1r | 2x inverse fund into a lock-up / robustness panel | 35 / 25; 68 / 39 | -2.10% / -6.15% | 63% / 65% | -65% | -0.56 / -1.43 | lost money |
| S9 | follow +10% earnings days, d+1..d+20 | 1,278 / 150 | +1.12% (-0.68%) | 52% | -71% | 0.81 | not significant |
| S9-inv | follow -10% earnings days with the inverse fund | 1,080 / 146 | -5.79% (-7.55%) | 61% | -100% | -0.71 | lost money |
| R1 | a 10%+ close-to-close fall on a non-earnings session; 20-day ADV >= $1B; QQQ > -2% that day; buy at the close, sell 5 sessions later | 299 / 86 | +2.79% (+0.47%); 52.2% up | | | 2.69 | post hoc (two filters chosen after the grid). Splits below |
| R1 splits | seasoned +3.44% (t 2.89); young listings -4.04% (t -1.03); first drops -0.47% (t 0.58) vs repeat drops +5.07% (t 3.07); calm +2.02% (median -0.85%, t 1.76); isolated +0.83% (t 0.74); broad sell-off +7.2% (t 3.94); market-wide drops hedged t -0.11; ANT-like 2022-24 +0.86% (t 0.97) vs 2025-26 +4.80% (t 3.35); next-open entry +2.33% (t 2.84); about 43% of the trade mean is in the first overnight gap; walk-forward half Kelly grows 1 to a median 1.75x | | | | | | two episodes (2025-01-10, 2026-11-24) carry 58% of summed returns |
| GRID | Tier 2: 360 cells of the 10%+ move grid | 60 months | best cell (non-earnings down moves, days 1-5, long) t 4.37; StepM rejects 8 of 360 | | | DSR 0.22, PBO 0.29 | best-of-4-years held out: -0.4% (2022), -4.0% (2023), +13.6% (2024), +2.7% (2025), +1.2% (2026) |
| ANT-P | real-world price model ant-p1.0 (GJR-t, Kou jumps, overnight/intraday split, bridge highs/lows), on 76 earlier IPOs | 32 clusters | 45-session CRPS 0.1759 vs 0.1768 and 0.1755 for lognormal benchmarks; mean PIT 0.44; 90% bands cover 86%. **For a +20% target and -15% stop the stop came first 51% of the time vs 42% predicted** (56% vs 44% in volatile markets) | | | | no better than a simple lognormal |
| ANT-OPT | long options ranked by the model (P vs Q from SVI smiles) | Dec 2026 snapshot | ANT ATM IV 0.76-0.78 sits on the model's volatility (0.76); options are not mispriced against the model | | | | dropped: the model fails out of sample |
| LETF-FLOW | leveraged-fund rebalancing at the close (ANT funds) | arithmetic | about $13.3M per 1% move, 0.069% of ANT's daily volume | | | | rejected by arithmetic |

### 1.8 RSI and Reddit studies

| ID | Rule | Window | Headline | Label | Source |
|---|---|---|---|---|---|
| RSI-H1a | O30: RSI(14) crosses below 30; is the price higher 10 sessions later? | 1,180 signals; 151,871 name-days 2022-01-03..2026-11-24 | 59.2% vs 52.5% (+6.7 points, p 0.027, Holm 0.107). Five of 59 months carry 70% | not supported after Holm | research/rsi/REPORT.md |
| RSI-H1b | O30 vs the AI group | same | +0.38 points (p 0.317) | failed | same |
| RSI-H2a/b | O30 in downtrends | same | -1.9 points (p 0.631); -0.39 points | failed | same |
| RSI-S5 | "confirmed reversal" entry | same | -0.14R vs matched random (p 0.020) | worse than random | same |
| RSI-S7 | +20% before a -15% close within 60 sessions | same | 49.0/31.1/19.9 (target/stop/neither) vs 43.4/34.8/21.8 (+5.6 points, p 0.083); downtrend +8.1 points (p 0.028) | not supported | same |
| RD-T1 | Nasdaq-100 adds fall in their first month | 42 adds, 22 episodes, 2022-01-24..2026-10-09 | -0.54% (median -3.17%), t -0.16, p 0.44 | failed | research/reddit/REPORT.md:29 |
| RD-T2 | day-one IPO buyers lose by the close | 30 US IPOs over $1B, 26 episodes | +4.02% (median +1.17%), t +1.55 | failed (wrong sign) | :30 |
| RD-T3 | skip the IPO and buy later (big IPOs lag QQQ to session 21) | same | +1.08% (median -4.12%), t +0.16 | failed (wrong sign) | :31 |

### 1.9 The levered study (2x funds, Kelly, ML, exits) and the PyTorch round

- DEV is 2022-01-03..2025-06-30 and HOLDOUT is 2025-07-01..2026-11-27.
- Excess is log growth per year against holding the stock, with the block t.
- T pool: 131 names, 26 DEV blocks; holding the stock grew 28.4% a year, holding the 2x fund 4.2%.
- M pool: 15 blocks; holding the stock grew 18.5% a year.
- Source: research/levered/docs/REPORT.md:173-223, 320-350 and 446-450.

| ID | Rule | Window | Headline | Label / why |
|---|---|---|---|---|
| T01 | Kelly/Merton frontier, EWMA variance, prior drift 0.10 | DEV | -18.0% (t -0.88) | never holds the fund |
| T02 | the same with HAR-RV variance | DEV | -20.3% (t -0.95) | |
| T03 | the same with a Thorp-shrunk trailing drift | DEV | -12.9% (t -0.78) | |
| T04 | volatility-managed exposure (Moreira-Muir) | DEV | -7.8% (t -0.79) | best information ratio, still below hold |
| T05 | 200-day rule: fund or cash | DEV | **-34.3% (t -2.48)** | significantly worse; median-run drawdown -61% |
| T06 | 200-day rule: fund or stock | DEV | -22.2% (t -1.30) | |
| T07 | 200-day rule: stock or cash | DEV | -12.8% (t -1.10) | |
| T08 | volatility pumping, 50% fund / 50% cash | DEV | **-6.5% (t -4.16)** | the shortfall is half the fund carry, as the identity predicts |
| T09 | Shannon's demon, 50% stock / 50% cash | DEV | -9.3% (t -0.74) | |
| T10 | Kelly size and vehicle for the R1 drop signal, exit X2 a1.0/b1.0, cadence K1 | DEV; HOLDOUT | DEV G_own +0.674/yr. HOLDOUT -0.452/yr; mean -0.70%, median -3.64%, 54.6% lost; signal minus C3 +0.84%/episode (t 0.89, 37 episodes); exit minus C1 t -0.004; target hit 29.2% vs 50.6% predicted (P1) and 38.9% (martingale) | rule lost money; label "promising" only against random entries; exit failed |
| T-PBO | T-pool overfitting | DEV | PBO 0.652 | |
| ID | daily-reset identity on 69 actual 2x funds | DEV | slope 1.009, R^2 0.995, median carry 12.8%/yr | holds |
| M01 | qlib LightGBM on Alpha158 (sklearn stand-in) | DEV | -24.3% (t -1.40); R^2 -0.038; IC 0.002 | killed |
| M02 | Deep Momentum Network (MLP stand-in) | DEV | -3.5% (t -0.18) | killed |
| M03 | random forests into Merton | DEV | +1.9% (t 0.13); R^2 +0.002 | passes kill rules; fails volatile blocks (-28.0%) |
| M04 | 2-state Markov switching | DEV | -11.0% (t -0.49) | killed |
| M05 / M06 | statistical jump model, Kelly / faithful 0/1 | DEV | -17.1% / -9.9% | killed |
| M07 | GBDT volatility into Kelly | DEV | -14.1% (t -0.42); QLIKE 0.347 vs HAR 0.401 | better volatility, worse growth |
| M08 | fitted Q-iteration (FinRL stand-in) | DEV | -20.5% (t -2.35) | killed |
| M09 | direct 3-class policy (cash / stock / fund) | DEV | -49.0% (t -2.78); 0 of 65 exit combinations eligible | killed |
| M03F | finalist M03-X7dd25-K1 (M03 with a 25% drawdown breaker, resting orders) | DEV; HOLDOUT | DEV +15.6%/yr (t 1.03; family PBO 0.592; DSR 0.0036 at K = 292). HOLDOUT +27.7% vs hold +13.8%, excess +13.9% (t 0.91, p 0.188); base M03 +19.8% (t 1.28); breaker minus base -5.9% (t -0.99) | **promising**; exit failed. The gain came from two sell-off months, the median over shifted calendars is +0.4%, and per-date rank IC 0.022 (t 0.36): a market-level bet, not stock picking |
| X0-X5 | R1 exits on DEV (93 events, 30 names, 51 episodes): X0 time exit 5 sessions; X1 bracket +20%/-15%; X2 volatility brackets; X3 chandelier trail; X4 scale-out; X5 gap-fill target | DEV | X0 +5.33% (log +2.86%); X1 +0.26% (log -1.43%); X2 a1.0/b1.0 +6.01%; X3 -2.06%; X4 -0.77%; X5 full +4.40%, mid +2.34% | **0 of 23 exits beat C1 and C2** |
| X-STOP | stops and targets after drops | DEV | stops hit 30.1% vs 49.7% martingale (t -3.83); targets 38.7% vs 39.4% | drops mean-revert a little, so stops hurt |
| X-LIM | a +20% resting limit on the actual 2x funds | DEV | -7.7% log per trade (t -2.42); gap-through slippage 3.7-16.3%; one synthetic 2x trade lost 100% (UPST -56% earnings gap) | |
| P02 | TimesFM 2.5 zero-shot | DEV (scratch) | 0.0707/yr vs hold 0.1854 (excess -11.5%, t -0.50) | KILLED |
| P03 | DMN LSTM | DEV (scratch) | 0.0863 (-9.9%, t -0.41) | below hold |
| P05 | qlib ALSTM | DEV (scratch) | 0.0776 (-10.8%, t -0.34) | KILLED |
| P07 | PPO | DEV (scratch) | 0.1010 (-8.4%, t -0.62) | below hold |

Sources for P02-P07: scratch: levered/results/dev/P0x/summary.txt. REPORT_TORCH.md is unfinished.

### 1.10 Proposed but never run (none of these is a negative result)

| ID | Idea | Why not run | Source |
|---|---|---|---|
| NR-T15 | put-call parity: covered call = cash-secured put; deep-ITM calls as drag-free leverage | no option chains on disk | research/levered/docs/survey_math.md:534 |
| NR-T16 | variance risk premium: sell covered calls or cash-secured puts when implied exceeds the forecast by a margin | "forward snapshots" only; H_VOL's information test failed | survey_math.md:535; PREREG.md:197 |
| NR-T17 | trade where the P and Q densities disagree | needs dated chains; ANT's P model failed out of sample | survey_math.md:536 |
| NR-T13 | Cheng-Madhavan leveraged-fund rebalancing flows | needs AUM history; arithmetic says the flows are small (MU funds $37.2M per 1% move = 1.64% of volume; ANT $13.3M per 1%) | survey_math.md:532 |
| NR-KT2 | KT1 step 2 forward paper test | KT1 failed | research/options/LOG.md |
| NR-FM | foundation models P01 Chronos-Bolt, P09 Kronos, P10 Moirai, P11 Lag-Llama, P12 HIST, P13 TimesFM 3.0 | install conflicts, leakage or licence | scratch: levered PyTorch plan |
| NR-OPEX | option-expiry pinning, dealer-gamma or OPEX-week flows | never proposed in the repo (a grep finds no study) | - |
| NR-BMP | ANT: BMP test with the Kolari-Pynnonen adjustment | the sign test and wild cluster bootstrap were run instead | research/single/FAILURES.md:86 |

### 1.11 Count

- **Rows in sections 1.2-1.9: 135**, each a tested hypothesis, rule, model, tested family or calibration check:
  15 (1.2), 7 (1.3), 20 (1.4), 8 (1.5), 18 (1.6), 31 (1.7), 8 (1.8) and 28 (1.9). The 8 rows of 1.10 were never
  run and are not counted.
- **Underlying counted trials: about 1,000.** They break down as:
  - the v2/IB/CW registry: 229;
  - levered: K = 292;
  - the ANT tier-2 grid: 360 cells;
  - ANT tier 1 and strategies: about 30;
  - the edge program: about 45;
  - model 1 and its layers: about 15;
  - RSI and Reddit: 9;
  - H_VOL and KT1: 4;
  - the PyTorch round: 4.

---

## 2. Reusable infrastructure

**Python.** Use `/home/user/.venv-edge/bin/python -I`. Never pip-install into it; use `/home/user/.venv-fy` for new
packages. Code under `research/edge`, `research/levered`, `research/single` and `src/fearsignal` is
read-only for fy: import it, do not edit it.

### 2.1 Data on disk (`data/raw/`, git-ignored)

| Path | Range | Content and columns | Notes |
|---|---|---|---|
| `trade_ohlcv.parquet` | 2023-01-03..2026-11-27; 134 names; 127,287 rows | date, open, high, low, close, adj_close, volume, ticker | the universe's daily bars |
| `trade_ohlcv_live.parquet` | to 2026-12-17 | same | live extension |
| `archive/trade/<TICKER>.parquet` (134 files + log.jsonl), `archive/live/` | 2023-01-03..2026-12-17 | same columns | per-name archive used by kill.py |
| `dev.parquet`, `holdout.parquet`, `live.parquet` (+ `live_frozen_20261127.parquet`) | 2023-01-03..2025-12-31; 2025-12-01..2026-11-23; 2026-11-02..2026-12-17 | date, ticker, adj_close, close, low | model 1's panels (holdout lock in `src/fearsignal/data.py`) |
| `pit_signals.parquet` | 2024-01-02..2026-11-27 | x, sigma, r, Z, I, q_next, P_calm, P_stressed, P_panic, refit | point-in-time model-1 outputs per name |
| `pit_market.parquet` (+ `pit_refits.json`) | same | M, M_pct, breadth, share_hit2, systemic, n_stocks, refit | point-in-time market state |
| `earnings_calendar.json` | reports 2023-11-01..2026-11 | 1,657 rows (1,648 verified): symbol, year, quarter, eps{estimate, actual}, report{date, timing am/pm, verified} | Robinhood. A pm report reacts at the next session |
| `edge/earnings_rh_2021-12_2023-10.json` | 2021-12..2023-10 | 951 rows | earlier Robinhood earnings |
| `edge/earnings_next/`, `earnings_pit/` | 2026-12.. | Nasdaq next-report snapshots; point-in-time calendar snapshots | |
| `edge/yahoo/daily_2021_20261210.parquet` (+ `yahoo_live/`) | 2021-01-04..2026-12-10; 157 tickers; 221,375 rows | OHLC, adj_close, volume, dividends, splits. Includes SMH, SOXX, SPY, QQQ, IWM, HYG, JNK, LQD, TLT, IEF, SHY, ^VIX, ^VIX3M, ^VIX9D, ^VVIX, ^SKEW, ^MOVE, ^VXN, ^TNX, ^TYX, ^FVX, ^IRX | **SMH's daily history lives here**: last valid close 435.76 on 2026-12-09 |
| `edge/pressure/yahoo_long.parquet` | 2004-01-02..2026-12-17 | SPY, ^VIX, ^VIX3M, HYG, IEF, SHY, ^TYX OHLC | long history for the market factor |
| `edge/pressure/spx_panel.parquet` | 2010-01-04..2026-12-17; 503 names | date, close, adj_close, ticker | today's constituents: survivorship |
| `edge/pressure/cboe_VIX.csv`, `cboe_VIX3M.csv`, `treasury_par_2022-2026.csv`, `spy_bars_*` | VIX3M from 2009-09 | | |
| `edge/fred/*.csv` | VIXCLS 1990..; VXVCLS 2007-12..; VXNCLS 2001-02..; **VXAPLCLS, VXAZNCLS, VXGOGCLS, VXIBMCLS 2010-06-01..2026-12-09** | plus DGS2/10/30, DGS3MO, DTB3, SOFR, DFF, T10Y2Y, BAA10Y, BAMLC0A0CM, BAMLC0A4CBBB, BAMLH0A0HYM2, BAMLH0A1HYBB, BAMLH0A3HYC | the only single-name IV *history* on disk (4 mega-caps) |
| `edge/cboe/VXSMH_History.csv` | 2025-09-16.. | Cboe SMH IV index | short |
| `edge/chains/<run>/` | 21 runs, 2026-12-10_am..2026-12-17_pm; close snapshots on 12-10, 12-11, 12-14, 12-15, 12-16, 12-17 | Yahoo chains per ticker and expiry (about 136 tickers): contractSymbol, lastTradeDate, strike, lastPrice, bid, ask, change, percentChange, volume, openInterest, impliedVolatility, inTheMoney, contractSize, currency, side | **the only full-smile data**, planned expiries only. Written by `research/edge/snapshot.py` |
| `edge/qfit/`, `edge/events/`, `edge/supply/`, `edge/prod/`, `edge/runlogs/` | 2026-12.. | per-run Q fits and inputs | |
| `options_kill/calls.jsonl` | expiries 2024-02-16..2026-11-20; 30 names | 3,130 Robinhood calls (get_option_instruments with state=expired; get_option_historicals day bars): input, is_error, result, source, tool, tool_use_id. Bars have begins_at, open/high/low/close_price, `interpolated`, session, occ_symbol | ATM-area strikes only; $0.01 marks when there is no bid; **no volume** |
| `options_kill/cost_quotes.jsonl`, `snapshot_tasks.json`, `tasks.json`, `corp_actions_yahoo.json` | 2026-12-09 | the bid/ask snapshot behind KT1's costs; Yahoo split history | one day only |
| `hvol_pass1.jsonl`, `hvol_pass2.jsonl`, `hvol_tasks.json` | expiries 2024-02..2026-11; 10 names | name, expiry, entry_date, spot_close, strike, tried, call_id, put_id, call_close, put_close, *_interpolated, status (476 straddle closes) | H_VOL's ATM closes |
| `insider_purchases.jsonl` (+ manifest) | 2024-26 | Quiver Form 4 purchases | IB |
| `robinhood/bars_batch*.json`, `robinhood_verification/` | 2026-11-13.. | daily bars for live scoring | |
| `single/bars_2026-12-1x.csv` | 2026-12 | bars for the ANT forecast grader | |
| `vxn_dev.csv`, `vxn_full.csv` | | VXN for model 1's H1 | |
| `opthist/` (only `logs/`) | - | this program's download area | empty |

**Committed result tables worth reusing.**
- `outputs/options/kill_pairs.csv`: 1,020 KT1 straddle pairs. Columns: name, expiry, month, period, signal,
  trade, h, iv, iv_tot, st_tot, x, x_same_day, rv_tot, earnings_in_life, equal_close_legs, carried_forward,
  volume_reported_legs, f, net, net_zero, net_2x, net_hvol, parity_resid.
- `outputs/trading/v2/hvol_pairs_{dev,2026}.csv`: name, expiry, entry, month, period, T, h, iv_call, iv_put, iv,
  iv_tot, st_tot, rv_tot, net, hi, earnings_in_life, parity_resid.
- `outputs/trading/v2/trials.jsonl` and `trial_series.parquet`: the 215 v2 trial series.
- `research/edge/results/evalb_rows.csv`: 4,511 exit rows against IV indices.

**Scratch, uncommitted** (`scratch:ant/data/`):
- `core.parquet`: 11 tickers, 2021-10-01..2026-12-14.
- `panel_ndx_letf.parquet`: 482 tickers, 2021-06-01..2026-12-14.
- `panel_spx.parquet`: 119 tickers.
- `panel_ipo.parquet`: 82 tickers.
- `earnings_nasdaq_2021_2027.parquet`: 4,925 symbols.
- `ant/panel/{letf_pairs,ipos,lockups,ndx_changes,spx_changes}.csv`.

### 2.2 Loaders

- `src/fearsignal/universe.py`: `tickers()`, `members()`, `table()`, `Member`. Use the `trade_start` field for
  point-in-time eligibility.
- `src/fearsignal/data.py`:
  - panels: `load_dev_panel`, `load_holdout_panel` (holdout lock), `load_live_panel`, `live_panel`,
    `load_v3_estimation_panel`, `load_prospective_panel`;
  - Robinhood bars: `robinhood_long`, `stitch_robinhood`;
  - adjustment checks: `align_adjustment_basis`, `common_ratio`.
- `src/fearsignal/trading/market_data.py`: `download`, `load` (trade_ohlcv).
- `research/edge/data.py`:
  - bars: `latest_daily_file`, `load_daily`, `complete_sessions`, `bar_features`, `panel_ohlc`, `fred`;
  - earnings: `earnings_calendar_repo`, `earnings_calendar_early`, `earnings_calendar_all`,
    `earnings_reaction_days`, `reaction_session`, `reaction_days_known`, `reaction_days_heuristic`;
  - listings: `apply_listing_start`.
- `research/edge/livedata.py`: `refresh_daily`, `intraday_bar`, `nasdaq_day`, `scan_earnings`, `next_report`,
  `tbill_rate`, `sessions_after`, `session_on_or_before`.
- `research/edge/pressdata.py`: `fred`, `cboe` (VIX, VIX3M), `yahoo`, `treasury_par`, `kalshi_event`,
  `poly_event`, `market_mid`, `snapshot_markets`.
- `research/levered/code/engine.py`:
  - bars: `read_price_files`, `session_calendar`, `build_panel`, `load_panel`;
  - funds: `load_pairs`, `primary_funds`, `fund_returns`, `synth_bars` (synthetic 2x fund), `vehicle_bars`;
  - earnings and VIX: `load_earnings`, `is_earnings_session`, `earnings_exit_index`, `load_vix`, `vix_on`;
  - blocks: `blocks`, `block_universe`;
  - window guard: `check_window` with `HoldoutLocked`.
- `research/single/grade.py`: `load_bars`. `research/live/rh_bars.py`: `save`.

### 2.3 Calendars and earnings timing

- `research/live/livecal.py` (NYSE sessions with declared closures and half-days):
  - sessions: `is_session`, `sessions_after`, `next_session`, `sessions_from`, `sessions_between`,
    `is_half_day`;
  - session times: `open_utc`, `close_utc`, `final`;
  - closures: `closures`, `closures_info`;
  - data source and lock: `rh_served_through`, `bars_source`, `lock_view`.
- `src/fearsignal/trading/calendar.py`: `scheduled`, `sessions`, `offset`, `close_utc`, `final`.
- `research/live/earnings_pit.py`: `collect`, `snapshot_for`, `reaction_session`, `habitual_timing`, `flags`
  (point-in-time earnings).
- `research/trading/earnings_calendar.py`: `expected_windows`, `merge`.
- `src/fearsignal/trading/explore.py`: `earnings_sessions`, `earnings_surprise`, `event_rule`, `run_event`.

### 2.4 Option math, chains and Robinhood option history

- `research/single/levmath.py`: the most complete option toolkit.
  - Pricing: `bs_price`, `bs_greeks`, `implied_vol`, `black_undiscounted`.
  - Smiles and densities: `SVI`, `fit_svi`, `rnd_from_smile`, `rnd_svi`, `RND`, `local_var_svi`, `simulate_q_lv`.
  - Risk-neutral odds: `q_prob_above`, `q_touch_gbm`, `q_touch_2digital`.
  - Barrier math: `p_up_first`, `barrier_probs_gbm`, `p_exit_by`, `exit_time_mean`.
  - Positions: `Leg`, **`check_level2`** (enforces level-2 legs), `OptionVehicle`, `run_exits`.
  - Kelly: `kelly_gaussian`, `kelly`.
  - Leveraged funds and growth: `letf_*`, `growth_optimal_exposure(_h)`, `variance_drag`.
- `research/single/backtest.py`: `bs_price`, `bs_delta`, `implied_vol`, `strike_for_delta`, `expiry_for`,
  `strike_step_for`, `Costs`, `ExitRules`, `Vehicle`, `run_backtest`. Option legs are priced by BS or from
  quotes (`_quote_option_path`).
- `src/fearsignal/trading/options.py`: `price`, `delta`, `implied_vol`, `strike_for_delta`, `Contract`,
  `pick_by_delta`.
- `research/edge/chains.py`: Black-76 pricing and Yahoo chains.
  - Pricing: `b76_price`, `b76_vega_total`, `implied_total_vol`.
  - Chain cleaning: `Expiry`, `clean_side`, `forward_from_parity`, `build_expiry`, `atm_total_variance`.
  - Yahoo access: `Pacer` (polite rate), `install_yahoo_crumb_guard`, `yahoo_expiries`, `fetch_chain`.
- `research/edge/snapshot.py`: forward chain logging. `take`, `plan_targets`, `contract_quote`, `contract_ohlc`,
  `needed_expiries`, `write_call_archive`.
- `research/edge/events.py`: `svi_fit`, `rn_from_svi`, `near_money_bid_share`, `market_side`, `pre_event_iv`,
  `fit_move`, `chain_for`.
- **Robinhood expired-option pipeline (the only route to option history used so far).**
  - `research/options/kill.py`:
    - collection: `build_tasks`, `strike_candidates`, `signal_session`, `transcript_calls` and `extract` (pull
      get_option_instruments / get_option_historicals results out of the session transcript), `build_records`,
      `choose`, `collection_health`;
    - costs: `snapshot`, `cost_fractions`, `net_return`, `net_flat`, `carry_flags`;
    - analysis: `pairs`, `primary`, `secondary`;
    - one-shot read guards: `check_lock`, `input_provenance`, `prior_reads`.
  - `src/fearsignal/trading/hvol.py`: `expiries`, `entry_session`, `strike_candidates`, `build_tasks`,
    `is_placeholder`, `merge_passes`, `straddle_net`, `pairs`, `h_vol1`-`h_vol3`, `posthoc_qlike`.
  - These are research reads of market data only. No order tool is ever called.

### 2.5 Backtest and fill engines

- `research/levered/code/engine.py`: daily paths with sizing, exits and controls.
  - Sizing and paths: `kelly_frontier`, `holdings`, `Breaker` (drawdown breaker), `simulate_path`, `run_paths`.
  - Exits: `ExitSpec`, `exit_spec`, `TradeCtx`, `trade_context`, `exit_levels`, `simulate_exit` (resting
    orders K1, gap fills), `time_exit`.
  - Trade statistics: `kelly_fraction`, `growth_half_kelly`, `trade_metrics`, `episode_ids`, `episode_t`.
  - Controls: `control_c1` (matched holding time), `control_c2` (random-exit placebo), `c3_entries` (random entries
    in the same name and quarter).
  - First-passage predictions: `fp_two_barrier`, `fp_prediction`, `fp_shifts` (Broadie-Glasserman-Kou shift).
  - Checks: `identity_check`, `validate_*`.
  - Costs are 5 bp per side for stocks and 10 bp for funds.
- `research/levered/code/exits_r1.py`, `vehicle_breakeven.py` (`growth`), `liquidity_check.py` (`ar_spread`).
- `src/fearsignal/trading/engine.py`: `Prices`, `run_cohorts`, `basket_legs`, `run_exposure`, `run_weights`,
  `summary`. `src/fearsignal/trading/backtest.py`: `run_window`, `evaluate_family`, `dev_selection`,
  `holdout_read`, `same_stock_baseline`, `placebo_spec`.
- `src/fearsignal/trading/explore.py`: the v2 trial runner. `Trial`, `run_event`, `run_portfolio`, `staircase`,
  `run_timing`, `run_ensemble`, `register`, `load_registry`, and `round1_trials`..`round7_trials` (trial
  definitions).
- `research/single/backtest.py`: `run_backtest`, `synthetic_fund_ohlc`, `simulate_exit`, `strategy_daily`,
  `kelly`, `split_difference`.
- `research/edge/sim.py`: `Pool`, `VolState`, `Rules`, `simulate`.

### 2.6 Multiple testing and inference

- `src/fearsignal/trading/multitest.py`: `stepm` (Romano-Wolf), `pbo_cscv`, `effective_trials`,
  `expected_max_sharpe`, `deflated_sharpe`.
- `src/fearsignal/spa.py`:
  - SPA tests: `spa`, `spa_calibrated` (Hansen SPA_c), `spa_functional(_calibrated)`;
  - model confidence set: `mcs`;
  - long-run variance and block length: `lrv`, `pw_block_length`;
  - stationary bootstrap: `sb_indices`, `bootstrap_means`;
  - episode checks: `episode_robustness`.
- `src/fearsignal/stats.py`:
  - HAC inference: `newey_west_se_mean`, `ols_hac`, `hodrick_1b`;
  - forecast comparison: `diebold_mariano`, `clark_west`;
  - bootstrap and correlations: `stationary_bootstrap_indices`, `corr_ci`, `corr_diff_ci`;
  - calibration: `logistic_calibration`, `reliability_table`, `within_between_calibration`.
- `src/fearsignal/trading/gates.py`: `variant_stats`, `family_spa`, `holm`, `one_se_choice`, `ols_cluster`.
  `src/fearsignal/trading/placebo.py`: `placebo_signals`, `gate_once`, `calibrate`.
- `research/levered/code/engine.py`: `holm`, `benjamini_hochberg`, `bonferroni`, `one_sided_p`, `label`,
  `expected_max_sr`, `deflated_sharpe`, `pbo_cscv`, `newey_west_t`, `sharpe_lo`, `max_drawdown_log`.
- `research/single/events.py` (event studies):
  - abnormal returns: `abnormal_returns`, `car`, `bhar`, `scar`;
  - episodes: `merge_episodes`, `episode_counts`;
  - cross-sectional tests: `wild_cluster_bootstrap_mean`, `kp_rbar`, `bmp_kp`;
  - calendar time: `calendar_time_alpha`;
  - multiple testing: `holm_adjusted`, `bh_qvalues`, `stepm_matrix`, `stepm_episodes`, `stepm_calendar`;
  - shrinkage: `eb_shrink`.
- `research/edge/earlystop.py`: `nw_t`, `critical_value`, `mbb_t`, `choose_units`. `research/edge/evalrun.py`:
  `block_bootstrap_se`, `calibration`.
  - **Bug:** `block_bootstrap_se` with 13 or fewer origins returns an SE of about 0 (lesson 12).

### 2.7 The edge P-model and Q-model code

- **P (B1).**
  - `research/edge/pb1.py`: `simulate`, `p_x3`.
  - `research/edge/evalp.py`: `trailing_vol` (63 returns, own earnings excluded), `betas` (Vasicek shrink to
    N(1, 0.5^2)), `qmodel_gbm`, `fit_year`, `restate_a4`. The drift is log1p(r_f + beta x 5%)/252.
  - Barriers: UP 1.20 and DN 0.85 (`evalp.py:33`).
- **K1 engine.** `research/edge/pmodel.py`: `Panel`, `build_panel`, `VolParams`, `filter_variance` (GJR), `fit`,
  `standardized_pool`. `research/edge/simlive.py`: `simulate`, `pool_subset`, `add_segment_cgf`.
- **Q.**
  - `research/edge/qfhs.py`: `quote_set`, `residuals`, `fit_table`, `iv_rmse`, `calibrate_joint` (LM fit of kappa
    per pre-event interval plus a leverage function).
  - `research/edge/qmodel.py`: `straddle_norm_from_w`, `simulate_names`, `calibrate_kappas`, `gbm_exit`,
    `interp_total_var`, `kelly_fraction`, `b0_owner` (GBM at the IV nearest spot).
  - `research/edge/wmc.py` holds minimum-relative-entropy weights. Production has not used them since A2/A3.
- **Evaluation.**
  - `research/edge/evalrun.py`: `origins_between`, `climatology`, `logscore`, `brier`, `per_date`, `summarize`.
  - `research/edge/evalx3.py`: `x3_matrix`, `f250`, `b1_x3`, `binary_logscore`.
  - `research/edge/evalb.py` (section 8).
- **Events.** `research/edge/events.py`: `history_events`, `fit_scale_c1`, `apply_scale_c1`, `fit_scale_c3b`,
  `idio_sds`, `window_draws`, `KDE`, `eb_weights`, `build_events`, `market_side`.

### 2.8 Forecast logs and graders: patterns to copy

- **Edge.** A run writes `outputs/edge/runs/<run>/`. `research/edge/scoreedge.py` resolves outcomes with
  `resolve_exit_on`, `resolve_exit` and `latest_bars`, and scores with `cat_scores`, `bin_scores` and `score_run`.
  It pairs model against market with `paired`, defines sell-off days with `selloff_days`, filters with
  `eligible_keys` and `void_cause`, and promotes with `promotion`. Results go to `outputs/edge/outcomes.csv` and
  `outputs/edge/scores/`. `research/edge/scorex.py` adds `pinball` and `resolve_binary`;
  `research/edge/callres.py`, `research/edge/smhcall.py` and `pick_call` handle the SMH call rows.
- **ANT.** `outputs/single/forecasts.csv`, `grades.csv` and `market_snapshots.csv`.
  `research/single/grade.py` provides `take_snapshots`, `grade`, `brier`, `logloss`, `first_exit` and
  `resolve_*`.
- **Model 1 live.** `research/live/` holds `layers.py`, `extra_scores.py`, `alarm.py`, `guard.py` and
  `score_guarded.py`. The never-aggregate rule (docs/LIVE.md:313-336) forbids summing, averaging, charting,
  counting wins of, or taking ratios or running statistics of model 1's per-session scores before the declared
  reads.
- **One-shot reads.** kill.py refuses a second read (`prior_reads`, `check_lock`). levered `check_window`
  refuses HOLDOUT data unless `docs/FINALISTS.json` exists. The prospective trading read is hash-locked in
  `config/trading_prospective.json`. Each pre-registration was hashed before its first score
  (edge A11: RULE.md, RULE.sha256).

---

## 3. Measured facts for an option-selling or entry-timing design

### 3.1 Realized vs implied volatility

| Sample | log(RV/IV): mean / median | RV > IV | Mean (median) IV | Source |
|---|---|---|---|---|
| KT1, 30 names, all 1,020 ATM 28-day pairs, 2024-26 | -0.013 / -0.035 | 44.6% | 0.441 (0.419) | [fy] from outputs/options/kill_pairs.csv |
| KT1, no earnings in life (688) | -0.007 / -0.032 | 45.5% | 0.398 (0.378) | [fy] |
| KT1, earnings in life (332) | -0.024 / -0.047 | 42.8% | 0.530 (0.512) | [fy] |
| KT1 by expiry year: 2024 / 2025 / 2026 | -0.003 / -0.048 / +0.017 | 46.4% / 36.4% / 51.8% | 0.385 / 0.436 / 0.501 | [fy] |
| H_VOL, 10 names, dev (229) | +0.032 / -0.001 | 49.8% | 0.411 (0.400) | [fy]; H_VOL.md |
| H_VOL 2026 (110) | +0.082 / +0.065 | 60.0% | 0.528 (0.514) | [fy] |

**IV indices against trailing volatility.** Mean IV / B1 trailing volatility / K1 volatility per underlying
(research/edge/results/evalb_summary.json):

| | AAPL | AMZN | GOOGL | IBM | QQQ | SMH (from 2025-09) | SPY |
|---|---|---|---|---|---|---|---|
| IV | 0.254 | 0.314 | 0.302 | 0.252 | 0.217 | 0.447 | 0.194 |
| B1 | 0.241 | 0.288 | 0.279 | 0.260 | 0.196 | 0.359 | 0.144 |
| K1 | 0.272 | 0.329 | 0.307 | 0.270 | 0.243 | 0.374 | 0.193 |

The IV index sits above trailing volatility everywhere except IBM.

**After the November 2026 sell-off.**
- Realized 63-session volatility was above ATM IV for about half the names: sd63/ATM IV median 1.06
  (research/edge/EVENTS.md section 8).
- On 2026-12-10, B1's volatility was above the market's IV for 86 of 112 names (PREREG_P.md A10 gap attribution).

**After volatility spikes, realized variance fell back.** RV over the next 63 sessions against the trailing-63
variance was 0.674 in 2023, 1.051 in 2024 and 0.560 in 2025 (PREREG_P.md A10).

**Model 1's 2026 volatility point ran low:** realized volatility was about 1.17x the point (docs/LIVE.md:48).

**Literature** (scratch: planres/T2_notes.txt):
- Carr-Wu (2009), 30-day variance swaps 1996-2003.
  - Indexes: RV is about 0.6x the swap rate, so realized volatility is about 0.77x implied.
  - Individual stocks: the mean log VRP is negative for 21 of 35, but in variance units it is insignificant for
    32 of 35. The VRP is proportional to variance beta: market variance risk is priced, idiosyncratic risk is not.
- Fan-Taylor-Sandri (2018), 17 DJIA stocks.
  - Q densities are too wide.
  - An ATM-IV lognormal beats a historical HAR lognormal by +0.023..+0.052 nats per forecast.
  - A PIT-calibrated IV lognormal adds +0.035..+0.056 more.
  - Heston is worse than a plain lognormal.
- Lochstoer-Muir (2022): volatility beliefs under-react first, then over-react. Right after a spike, implied
  volatility may sit at or below the realized volatility that follows.

### 3.2 Straddle returns: the buyer's and the seller's view

Each straddle is held to expiry. The in-the-money leg is sold at intrinsic value minus the cost. Returns are a
fraction of the premium (research/options/kill.py:539-543).

| Sample | Buyer, zero cost: mean / median | Buyer, net: mean / median | Net > 0 | Net < -90% | Net >= +100% | Source |
|---|---|---|---|---|---|---|
| KT1 all (1,020) | +6.5% / -12.4% | +0.8% / -16.5% (snapshot costs) | 42.8% | 7.8% | 11.6% | [fy]; kill_result.json describe_all |
| KT1 primary, no earnings (688) | +4.0% / -14.5% | **-1.7% / -18.7%** | 42.0% | 8.7% | 10.6% | kill_result.json describe_primary |
| KT1 with earnings (332) | +11.8% / -6.2% | +6.0% / -13.6% | 44.6% | 6.0% | 13.6% | [fy] |
| KT1 by expiry year: 2024 / 2025 / 2026 | +0.7% / -20.2%; +12.3% / -0.4%; +6.1% / -18.4% | -4.7% / -24.0%; +6.3% / -5.2%; +0.4% / -21.4% | 38.8% / 46.9% / 42.4% | | | [fy] |
| KT1 all, 2x costs | | -4.4% / -21.0% | | | | [fy] |
| H_VOL dev (229), 5% flat round trip | | +11.4% / -8.0% | 48.5% | 7.0% | 14.4% | [fy]; H_VOL.md |
| H_VOL 2026 (110) | | +27.8% / +11.8% | 54.5% | 9.1% | 20.0% | [fy] |

**Net quantiles for KT1's primary pairs.** At 5%, 25%, 50%, 75% and 95%: -95.4%, -61.7%, -18.7%, +41.5%,
+141.9% (kill_result.json).

**What a seller would have earned.** A seller at mid, before costs, margin and the stock leg, earns the negative
of the zero-cost buyer.
- On all KT1 pairs that is a mean of -6.5% and a median of +12.4% of premium.
- Per $10,000 of premium sold that is -$653 on average, but +$1,240 in the median month.
- The tail decides it: 11.6% of straddles at least doubled for the buyer.

**Over this sample, ATM premium on these names was not overpriced on average.**

**Literature** (research/options/PRIMER.md:44-56). Single-stock ATM straddles, in US data:
- -5.3% a month (median -22.8%), zero-delta, held to expiry, 1996-2019 (Heston et al. 2023).
- -0.3% a month (median -17.6%), about 47-day options closed at month end, 1996-2005 (Saretto).
- -1.7% a month, month end to month end, 1996-2021 (Garcia-Ares and Muravyev).
- Heston et al. sort by IV minus historical volatility: the cheapest quintile earned -1.86% a month (t -1.10) and
  the dearest -12.2% (t -9.5).

Selling has paid on average mainly where implied volatility is dear relative to history. KT1's 2024-26 sample on
the AI names did not reproduce the average loss to buyers.

### 3.3 Stop-out and target odds: model, market and realized

The event is the +20% / -15% / time exit (section 1.6) unless the row says otherwise.

| Comparison | Target: forecast vs realized | Stop: forecast vs realized | Stop ratio | Source |
|---|---|---|---|---|
| B0_IV, a driftless lognormal at the IV index; 7 underlyings, 2023-01..2026-10, 4,511 rows | 0.104 vs 0.111 | **0.144 vs 0.061** | **2.36x** | [fy] from evalb_summary.json |
| B1, lognormal with trailing volatility and CAPM drift, same rows | 0.102 vs 0.111 | 0.089 vs 0.061 | 1.46x | same |
| K1, GJR-FHS, same rows | 0.128 vs 0.111 | 0.126 vs 0.061 | 2.07x | same |
| B1, the universe, 17,358 exit rows 2023-25 | 0.208 vs 0.243 | 0.209 vs 0.165 | 1.27x (every year) | PREREG_P.md:1158-1161 |
| K1, 2026 confirmation, 5,433 forecasts | 0.241 vs 0.301 | 0.260 vs 0.334 | **0.78x** (under) | confirm_summary_K1.json |
| ANT P model, 76 earlier IPOs, 45 sessions | 38% vs 36% | 42% vs 51% (44% vs 56% in volatile markets) | **0.82x** (under) | research/single/REPORT.md section 5 |
| Levered R1 after -10% drops, DEV: a martingale first-passage forecast | 39.4% vs 38.7% | 49.7% vs 30.1% (t -3.83) | 1.65x (martingale over) | research/levered/docs/REPORT.md section 5 |
| T10 HOLDOUT: P0 martingale / P1 DEV-fitted drift | 38.9% / 50.6% vs 29.2% | 46.8% / 35.2% vs 45.9% | about 1.0 for P0; 0.77 for P1 | REPORT.md:383-388 |

Realized frequencies per underlying in evalb:

| | SPY | QQQ | AAPL | AMZN | GOOGL | IBM | SMH |
|---|---|---|---|---|---|---|---|
| target | 0.0065 | 0.111 | 0.070 | 0.117 | 0.150 | 0.138 | 0.425 |
| stop | 0.037 | 0.051 | 0.067 | 0.073 | 0.052 | 0.056 | 0.179 |

**Literature: Martin-Shi (2025), S&P 500 constituents 1996-2022** (scratch: planres/T2_notes.txt).
- Risk-neutral 20% crash odds were 0.031 / 0.113 / 0.174 / 0.236 at 1 / 3 / 6 / 12 months, against
  0.021 / 0.069 / 0.110 / 0.152 realized: about 1.5-1.6x.
- For a 10% crash at 1 month: 0.136 against 0.096.
- The overstatement is largest when market risk is high.
- A rolling 3-year recalibration made out-of-sample forecasts worse.

**SPY's left tail, 2012+** (research/edge/results/pressure_validation.json).
- A lognormal under-forecasts large drops: at h 21 and k 2.5, 0.74% forecast against 4.25% realized.
- It over-forecasts small drops: at h 21 and k 0.25, 0.685 against 0.593.
- After sell-off days, drops of 1 sigma sqrt(h) or more came 2.25x, 1.93x and 1.42x as often as B1 forecast at
  h 1, 5 and 21 (scratch: planres/T1-internal.json F7).

### 3.4 Buying after drops (entry timing)

- **S8**, buying after a -10% non-earnings day for 5 sessions: +3.25% (median +0.89%), t 4.65, 195 episodes.
  Without names priced under $5 or trading under $10M a day, the episode mean falls from +3.91% to +2.17%
  (t 3.23) (research/single/REPORT.md:102-118).
- **R1**, the liquid version: +2.79% (median +0.47%; 52.2% up), t 2.69, 86 episodes.
  - Two episodes carry 58% of the summed returns.
  - First drops: -0.47%. Repeat drops: +5.07%.
  - Young listings: -4.04%.
  - Calm markets: the mean is +2.02% but the median is -0.85%.
  - Market-wide drops: QQQ-hedged t -0.11.
  - About 43% of the trade mean is in the first overnight gap, so the rule needs a market-on-close entry.
  - Source: research/single/FAILURES.md:50-62; REPORT.md:160-180.
- **Tier-2 grid** (360 cells): the best cell's held-out years were -0.4%, -4.0%, +13.6%, +2.7% and +1.2%
  (REPORT.md:182-189).
- **v2, dev 2024-25:**
  - E11, no-news losers bought as reversals: t -3.5 to -3.9 (faded +3.16).
  - E3, systemic reversal: v <= -1.5 negative, v <= -2.5 positive (best H 10), v <= -3 negative.
  - SR1: dev t -0.86, but 2026 t +2.09 (research/trading/v2/LOG.md; docs/TRADING.md).
- **RSI(14) < 30:** higher 10 sessions later 59.2% of the time against 52.5% (p 0.027, Holm 0.107). Five of 59
  months carry 70% of it (research/rsi/REPORT.md).
- **Levered T10** (Kelly-sized R1), HOLDOUT: mean -0.70% per trade, median -3.64%, 54.6% lost, target hit 29.2%
  vs 50.6% predicted; 131 trades a year (research/levered/docs/REPORT.md:380-398).
- **Optional stopping:** mean log per trade = 0.041 - 0.0040 x holding sessions (R^2 0.78). After drops, stops
  were hit far less often than a martingale implies (30.1% vs 49.7%), so tight stops after drops cut winners.

### 3.5 Earnings moves

From [fy], over 1,645 reactions on 134 names, 2023-11-02..2026-11-25. The reaction session is the report date for
an am report and the next session for a pm report. r is the log close-to-close return.

| Statistic | Value |
|---|---|
| \|r\| median / mean / 90th percentile | 7.18% / 9.26% / 19.6% |
| share \|r\| > 5% / 10% / 15% / 20% | 63.3% / 34.8% / 18.8% / 9.5% |
| r <= -10% / r <= -15% | 15.9% / 7.7% |
| r >= +10% / r >= +20% | 19.5% / 6.3% |
| \|r\| / trailing 63-day daily sd: median / mean | 2.2 / 2.85 |
| mean \|open gap\| | 7.95% |
| median \|gap\| / \|r\| | 0.87 |
| by year (n; median; share > 10%) | 2023: 85; 5.9%; 28.2%. 2024: 508; 7.4%; 37.8%. 2025: 535; 6.8%; 32.5%. 2026: 517; 7.4%; 35.4% |

Related facts:
- **Model 1 layers.** A reaction session has q' = 0.335 for a low 3 or more own sigmas below the prior close. A
  report within 5 sessions multiplies forecast variance by 3.49 (docs/LAYERS.md).
- **Announcement premium.**
  - A long held through the report averaged +0.65% per event; the same entry sold the session before averaged
    +0.03% (876 events, 12 episodes, dev).
  - In KT1, straddles with a report in their life made +11.8% at zero cost (median -6.2%).
  - Earnings options were not overpriced on average in 2024-26.
- **Drift after reactions.**
  - v2 E7 (|reaction| >= 3 sigma as bearish information) had dev t 3.17-3.65, but 2026 t 0.57 / -0.07.
  - Good reactions held long: t -0.6..-2.2.
  - E8, good EPS surprises long: t -2.0.
  - E9, beat and drop: t +2.26.
  - ANT P9 (drift after a 10%+ earnings move): +0.37% (t 0.60).
- **The edge events model** forecasts reaction scale: cov90 0.85-0.95. Reactions run somewhat more negative than
  predicted. Its E|R| was above the market straddle for 80 of 95 events (research/edge/EVENTS.md).
- **Gap risk.** On the synthetic 2x fund, one -56% earnings gap (UPST) took a trade to -100%. Stop slippage on
  gap-throughs ran 3.7-16.3% (research/levered/docs/REPORT.md).

### 3.6 Costs, spreads, fees and fills

| Item | Value | Source |
|---|---|---|
| Stock / 2x fund cost | 5 bp / 10 bp per side, on actual closes | research/levered/docs/PREREG.md:137,325 |
| Market impact of $10,000 | square-root model: median stock 2.3 bp (MU 0.87, NVDA 0.21, CRDO 3.0); median 2x fund 24.4 bp | research/levered/docs/survey_math.md:148-149 |
| Model-2 gates | robust at 25 bp round trip and a one-day delay; v2 checks costs x2.5 and delay 2; IB 10 bp | research/trading/candidates.md; v2/PLAN.md |
| Option half-spread, Robinhood snapshot 2026-12-09 | median 3.35% of premium (IQR 2.28-5.23%); floor 0.5%; k = 1 | [fy]; research/options/KILL_TEST.md |
| H_VOL option cost | flat 5% round trip | H_VOL.md |
| Robinhood price improvement | k = 0.86 on average (0.95 automatic, 0.58 auction); round trip about 0.75 x k x s of premium | research/options/PRIMER.md |
| Option fees | about $0.04 per contract per side plus the SEC fee of $20.60 per $1M of sales: about $0.13-0.21 per straddle round trip | PRIMER.md |
| SEC quoted-spread tiers (share of premium) | 1.6% / 3.5% / 5.1% / 6.4% / 10.7% | PRIMER.md |
| SMH call row | entry half-spread 1.03 on a 54.30 limit (about 1.9%) | PREREG_P.md A10 |
| Put-call parity residual in Robinhood closes (KT1) | median 0.41%, median absolute 1.08% of spot | kill_result.json |
| 2x fund all-in cost | +2x 11.8%/yr, -2x 14.9%/yr (ANT); median carry 12.8%/yr on 69 funds | research/single/REPORT.md; levered REPORT |
| Costs flip results | KT1 top third: +8.2% (0) -> +3.2% (5%) -> +2.8% (snapshot) -> -2.0% (2x) | research/options/LOG.md |

**Robinhood rules that matter** (research/options/PRIMER.md):
- Options auto-exercise at $0.01 or more in the money.
- Straddles count as level 3; level 2 places the two legs as separate single-leg orders.
- Level 2 reaches the short side only through covered calls and cash-secured puts, which carry the full stock
  downside.
- R32: "Do not switch to selling volatility without a separate pre-registered study."
- R2: what a Robinhood option bar is remains unknown.

### 3.7 Lots and the 25% cap

From [fy], last closes on 2026-12-17:
- **Price quantiles:** 10% $9.77, 25% $42.83, median $161.98, 75% $286.79, 90% $461.22.
- **Names at or below a price:** 18 at $25 or less, 36 at $50, 53 at $100, 81 at $200.
- **Book needed for one lot.** One 100-share covered call or cash-secured put inside the 25% cap needs a book of
  400 x price: a median of $64,790 (IQR $17,132-$114,716).
- **SMH:** one lot is about $43,576 of notional (2026-12-09 close 435.76), which needs a book of about $174k.
- **Per $10,000 staked,** only the 18 names priced at $25 or less can hold one option lot within the cap.
  A 100-share lot of a $25 name is exactly $2,500, which is 25% of the book.
- **Long options are the exception.** A long call or put costs only its premium, so lots bind far less.

### 3.8 Growth arithmetic already worked out

- **Kelly and Merton.**
  - The growth-optimal exposure is mu / sigma^2, and growth is mu e - e^2 sigma^2 / 2.
  - Half Kelly keeps 3/4 of the growth at a quarter of the variance.
  - Estimated edges must be shrunk: the single study's walk-forward multiplies by 1 - 1/t^2 and caps at 25%
    (research/single/REPORT.md:170-173). Thorp's shrink is t^2/(1+t^2) (research/levered/docs/survey_math.md).
  - At t = 2 the two shrinks give 0.75 and 0.80. In-sample full Kelly for the ANT-like rebound was 1.5x capital,
    which the study read as "the sample is short and clean, not that a 1.5x bet is safe".
- **Daily-reset leveraged funds.** log N = L log S - L(L-1)/2 x integral of sigma^2 - carry. On 69 actual 2x
  funds the slope is 1.009 and R^2 0.995 (identity check). 50/50 fund-cash pumping loses half the carry
  (T08 t -4.16).
- **Covered call = cash-secured put** at the same strike and expiry, by parity. Choose whichever fills cheaper.
  - A delta-hedged short option earns about 0.5 Gamma S^2 (sigma_i^2 - sigma_r^2) per unit time.
  - A covered call or cash-secured put sells that premium with the full equity exposure attached
    (survey_math.md section 2.13; Israelov-Nielsen 2015).
- **Deep in-the-money calls as leverage** (BSM at sigma 0.55, r 4%, one year).
  - Strike 0.5 S costs 0.535 S, delta 0.946, exposure 1.77 per dollar, time value 1.6% of S.
  - Strike 0.7 S gives exposure 2.16 per dollar, time value 6.1% of S.
  - These numbers are not tested against quotes (survey_math.md section 2.13).
- **Straddle approximation:** an ATM straddle is worth about 0.8 S sigma sqrt(T) (PRIMER.md).

---

## 4. Lessons (14), each tied to evidence

1. **Exits do not create edge; entries, premia and flows might.**
   - Evidence:
     - 0 of 23 exits beat both holding-time controls on DEV.
     - Both exit finalists failed on HOLDOUT: M03 breaker minus base -5.9%/yr (t -0.99); T10 exit minus C1
       t -0.004.
     - Mean log per trade = 0.041 - 0.0040 x hold (R^2 0.78).
     - A +20% resting limit on actual 2x funds lost 7.7% log per trade (t -2.42).
     - All from research/levered/docs/REPORT.md section 5.
   - Use: judge any take-profit y against C1 (same holding time) and C2 (random exit) controls. Only a y that
     someone *pays* for, such as a call sold at +x%, can add expected value.
2. **A dev t above 3 means little after a search. Only the locked read counts.**
   - Evidence:
     - v2's five StepM survivors had dev t 3.16-3.65 and 2026 t between -0.50 and +0.57.
     - The single study's best grid cell had t 4.37 but DSR 0.22, and its held-out years ran -4.0% to +13.6%.
     - Levered M03 had DSR 0.0036 at K = 292; the PBOs were 0.59-0.65.
   - Use: pre-register, log every trial (the registry pattern in `src/fearsignal/trading/explore.py`), gate on
     DSR, StepM and PBO, and keep one untouched holdout read.
3. **"Options are rich" holds for the median, not the mean, on these names in 2024-26.**
   - Evidence:
     - KT1 zero-cost buyer: mean +6.5%, median -12.4%.
     - mean log(RV/IV) -0.013, with RV above IV for 44.6% of pairs.
     - H_VOL: RV above IV; buyers +11.4% on dev and +27.8% in 2026.
     - Straddles across earnings: +11.8% mean.
   - Use: a premium-selling F/y must earn its keep in log growth after tails and real spreads. Its edge has to come
     from conditioning (state, strike, tenor) that is tested on new option history, not from a blanket "IV is too
     high".
4. **The 2.4x stop-out over-prediction is partly drift, an index stand-in and a regime.**
   - Evidence:
     - B0_IV is driftless: 0.144 vs 0.061 (2.36x). B1 with drift: 1.46x. Across the universe 2023-25, B1: 1.27x.
     - 2026 reversed the sign (0.260 vs 0.334), and IPOs were under-predicted (42% vs 51%).
     - Martin-Shi put the single-stock risk-neutral overstatement of crash odds at about 1.5x, largest when risk is
       high.
   - Use: before selling a put struck -x%, measure strike-level put prices on *traded smiles* against realized
     exceedance by state. Do not assume 2.4x.
5. **Every entry signal failed its locked read.**
   - Evidence:
     - SR dev t -0.86; ND 2026 t 0.61; RF 0.992.
     - v2 survivors did not replicate. IB's t were all negative. CW t 1.40, carried by one segment.
     - T01-T09 and M01-M09 never beat holding the stock. M03 is only "promising" (t 0.91), and the T10 rule lost
       money.
     - The PyTorch models all trailed holding the stock (t -0.34 to -0.62).
   - Use: F's default should be "hold the basket, or do not trade". A new F must beat buy-and-hold of the same
     names in log growth on a locked read.
6. **Model 1 forecasts risk, not direction. Listed IV is a better volatility input than model 1.**
   - Evidence:
     - H5 Hodrick t 0.70.
     - QLIKE gains over EWMA held in 2026 (t -1.30 / -1.35), and V1's earnings layer gave t -5.4.
     - H_VOL1 t 0.97 / 0.82. Post hoc, IV's QLIKE was 0.249 against sigma~'s 0.346.
   - Use: use IV and V1 for strike distance and position size, and use neither as a buy signal.
7. **Earnings dominate single-name tail risk, and stops cannot cap gaps.**
   - Evidence:
     - 34.8% of reactions exceed 10% [fy], and the opening gap is 87% of the move.
     - F2: q' = 0.335 on reaction sessions; V1: variance x3.49.
     - The UPST -56% gap took a 2x trade to -100%; gap-through slippage ran 3.7-16.3%.
   - Use: model earnings and non-earnings periods separately. For short options, decide by pre-registered rule
     whether to hold through reports. Size on gap risk, not on stop distance.
8. **Buying after a drop is clustered beta, not a stock-picking edge.**
   - Evidence:
     - S8 t 4.65, but two episodes carry 58%.
     - Market-wide drops hedged: t -0.11. First drops -0.47%; young listings -4.04%.
     - E11 losers bought as reversals: t -3.5 to -3.9. T10 lost on HOLDOUT.
   - Use: an F that buys dips is a bet on theme or market rebounds. Count episodes and test it hedged. *Being paid
     to enter* (a cash-secured put sold after a drop) is the untested variant.
9. **Lot size and the 25% cap decide what is feasible.**
   - Evidence [fy]: the median price is $162. One lot under the cap needs a median book of about $64.8k; per
     $10,000, only 18 names qualify; SMH needs about $174k.
   - Use: every backtest must trade whole lots under the cap at the stake being studied, and report how many names
     are eligible at each stake.
10. **Costs decide option results.**
    - Evidence:
      - KT1's top third went from +8.2% at zero cost to -2.0% at twice the costs.
      - The median half-spread is 3.35% of premium, with an IQR of 2.3-5.2%.
    - Use: fill at mid plus or minus k x half-spread from real quotes, with sensitivity at 2x. Prefer
      hold-to-expiry (one-sided cost) and the liquid strikes near the money.
11. **Robinhood option bars are approximate.**
    - Evidence:
      - Strikes listed after entry carry placeholder bars: 136 of 340 H_VOL pairs before Amendment 1.
      - Bars show $0.01 marks when there is no bid, carry an `interpolated` flag and have no volume.
      - Whether a close is a trade or a mark is unknown.
      - The parity residual has a median absolute value of 1.08% of spot.
    - Use: drop interpolated and placeholder bars, check put-call parity, and treat historical option P&L as noisy
      by about 1-2% of spot.
12. **Count independent episodes, not trades. Check SE code at small samples.**
    - Evidence:
      - scoreedge's block bootstrap with 13 or fewer origins gives an SE of about 0; the live t was -3.55e15.
      - evalb's 13 episodes: t 1.58 becomes 4.42 when one episode is dropped.
      - The model-1 and edge reads need 400 sessions and 12 or more episodes.
    - Use: cluster by episode, use blocks at least as long as the horizon with enough blocks, require 12 or more
      episodes, and report the result with the most influential episode removed.
13. **Hindsight universes and illiquid names inflate results.**
    - Evidence:
      - Names known only with hindsight gave t 5.04 (+4.96%), against 2.97 (+2.32%) for names chosen at the time.
      - Penny and illiquid names carry about 45% of S8's episode mean.
      - The 134-name AI universe was assembled in 2026.
    - Use: use point-in-time eligibility (`universe.py` trade_start), liquidity floors (20-day ADV), and report
      results with and without the late-added names.
14. **Results flip between regimes.**
    - Evidence:
      - B1-IV by year: +0.052, +0.060, -0.232.
      - SR: dev t -0.86, 2026 +2.09.
      - R1 (ANT-like): 2022-24 +0.86% against 2025-26 +4.80%.
      - Straddle buyers' median: -20.2% for 2024 expiries, -0.4% for 2025.
    - Use: require the sign to hold in each year and in calm and volatile (VIX) states. Prefer rules with a
      structural reason to be paid, such as a risk premium or forced flow.

**Process rules carried forward**, from this brief and the repo's own guards:
- Never pool model 1's live per-session scores (docs/LIVE.md:313-336).
- Never edit the locked trees.
- Run CPU-heavy work outside the production windows.
- Read each holdout once.

---

## 5. Open questions the old work could not answer without option history

1. **OTM call premia against realized upside.** For covered calls struck +x% (x = 5..20) at 2-8 weeks on these
   names, is the bid above the realized E[(S_T - K)+] by more than the spread, and in which states? States to
   check: IV level, IV against V1's forecast, earnings in life, after a spike. Only ATM strikes were ever
   collected.
2. **OTM put premia against realized downside.** For cash-secured puts struck -x%, is the put overpriced against
   realized E[(K - S_T)+] on *traded smiles*? The 2.36x over-prediction came from a driftless lognormal at index
   IV on 7 underlyings, and it reversed in 2026.
3. **Log growth of buy-write and cash-secured-put policies against holding the stock.** Compare them per $10,000,
   with whole lots, the 25% cap, assignment and the clipped right tail of AI names. The H_VOL names had RV above
   IV and fat right tails: 20% of 2026 straddles doubled.
4. **Earnings implied moves against realized reactions.** Compare the front straddle's implied move (event day
   against the window) with the realized |r| (median 7.2%; 34.8% above 10%). Does the events model's "model wider
   than market" (80 of 95) pay off? Only the 2026-12 chains hold pre-report smiles.
5. **Skew level and dynamics.**
   - Does put skew over-price the left tail on AI names (Martin-Shi style), and how does skew behave after
     sell-offs, when SPY's left tail is 1.4-2.3x B1's?
   - VXSMH exists only since 2025-09-16, and only four single-name IV indices exist (AAPL, AMZN, GOOGL, IBM).
6. **Term structure and tenor.**
   - Weekly against monthly: premium per unit of risk at 1-8 weeks.
   - KT1 and H_VOL used only monthly expiries at about 28 days.
7. **Volatility after spikes.** Do single-name IVs over- or under-shoot the realized volatility that follows a
   spike? Realized variance against trailing variance after spikes was 0.56-1.05 (A10), and Lochstoer-Muir predict
   under-reaction first.
8. **Spread history.**
   - What exists: one quote snapshot (2026-12-09) and Yahoo bid/ask snapshots since 2026-12-10.
   - Not known: spreads by moneyness, tenor, time of day and volatility state, and Robinhood's realized price
     improvement on single legs.
9. **What a Robinhood option bar is.** Is the close a trade, a mark or a mid? Interpolated bars, $0.01 marks and the
   missing volume limit any backtest built on it.
10. **Assignment and exercise.**
    - Early assignment of short calls before ex-dividend dates (few AI names pay).
    - Deep-ITM short puts.
    - Pin risk at expiry, and auto-exercise at $0.01 or more in the money.
11. **Delta-hedged VRP by name.** Is any single-name VRP left once variance beta is accounted for? Carr-Wu found it
    insignificant for 32 of 35 stocks in variance units. This needs IV history.
12. **Predictable forced flows.**
    - Untested: option-expiry pinning or dealer gamma, and quarter-end or index rebalances seen through options.
    - Only arithmetic exists for leveraged-fund rebalancing: MU about $37.2M per 1% move (1.64% of volume), ANT
      $13.3M.
    - S&P adds: +4.47% (t 4.81), about 90% of it in the untradable announcement gap.
13. **Long calls against stock for an entry signal.** Deep in-the-money calls as drag-free leverage were worked out
    on paper only (survey_math.md section 2.13). This needs quotes.
14. **Candidate data routes** (not judged here):
    - Robinhood expired instruments and daily option bars through the KT1/H_VOL pipeline (`research/options/kill.py`,
      `src/fearsignal/trading/hvol.py`). It is approximate, as lesson 11 describes.
    - Forward chain snapshots: `research/edge/snapshot.py` writes `data/raw/edge/chains/` from 2026-12-10.
    - Cboe and FRED IV indices (VIX, VXN, VXAPL, VXAZN, VXGOG, VXIBM, VXSMH).
    - A public end-of-day options dataset on DoltHub, which a sibling fy phase is probing and which has not been
      verified.
    - All downloads go under `data/raw/opthist/` and are read with `python -I`.
