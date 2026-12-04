# CW: continuous residual winners, long equity (declaration)

The judge of the long-equity design panel declared this family on 2026-12-02, before any return of any rule below was computed. Its status at declaration is Tier 0.

- **Files.** `config/trading_long_cw.json` is the machine-readable form. Where the two differ, this file governs, and the difference is a defect to fix before the lock.
- **Code.** It goes under `research/trading/long/`. `src/fearsignal` is pinned by model 2's prospective lock and is not touched; imports from it are fine.
- **Judge's working files** (date arithmetic and recorded registry statistics only; no return computed), under `/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/long-equity/judge/`:
  - `scripts/s01_registry_summary.py`
  - `scripts/s02_schedule.py`
  - `scripts/s03_prospective_dates.py`
  - `scripts/s04_config.py`
  - the matching files in `logs/`.

## 1. The choice

Three designers worked independently. Each proposed one long-equity family and computed signal-side counts only, never a return after a signal:
- **CW**, continuous residual winners (empirical asset pricing, behavioural finance);
- **AC**, buy the equal-weight AI basket at model 1's all-clear after an acute systemic episode (market-level risk premia);
- **QR**, a quiet reclaim of the 52-week closing high after the name's own fear episode (practitioner).

**Declared: CW, with two variants; CW1 is the primary.** AC and QR are not declared, computed nothing, and add no trial.

| | CW | AC | QR |
|---|---|---|---|
| mechanism and prior | Intermediate-horizon momentum (Jegadeesh & Titman 1993; Asness, Moskowitz & Pedersen 2013), measured on residuals (Blitz, Huij & Martens 2011) and restricted to continuous paths (Da, Gurun & Warachka 2014). Among the most replicated anomalies; in large caps the long leg carries it (Israel & Moskowitz 2013). | Risk premia stay high after systemic stress (Bollerslev, Tauchen & Zhou 2009; Martin 2017; He & Krishnamurthy 2013). Sound on sign, small over 1–2 months. | 52-week-high anchoring (George & Hwang 2004) is replicated. The scare-then-reclaim filter has no direct test. |
| distinct from the 227 prior trials | No prior trial ranks names on intermediate-horizon past returns or on path continuity. | Its states are model 1's bands, as in the 10 timing trials (T staircases t 0.30–1.33; RF1–3). | No prior trial uses 52-week highs. 25 of its 184 dev events share name and day with a prior event trial. |
| inputs | Deterministic price transforms (model 1's σ and eligibility). Dev, paper and read run one function. | M_pct: refits on dev, frozen v3 live. 8 dev episodes under the refits, 4 under frozen v3. | Z: refits on dev, frozen v3 live, read at the 2 and 1 band edges. Scares before 2024-01-02 are invisible. |
| parameters | Window, skip, top third, continuous half, schedule, H; all conventional. | Two bands, a systemic guard, H. | Seven conditions. |
| dev sample | 190 events in 21 cohorts | 6 events | 184 events on 122 days, about 20 episodes |
| per two years of paper | About 190 events in 21 cohorts; about 25 positions open, never fewer than 4 new per cohort. | About 4 events. | About 200 events, bunched after market panics. |
| cost and delay | 0.2% round trip per 63 sessions at 10 bps. The formation window ends at t−21. | A whole-basket round trip per event. | A round trip per 60 sessions. The entry is the breakout's next open. |

**Why CW.**
1. **It fills the plainest gap in the search.** No prior trial ranked names on past intermediate-horizon returns. The long-side trials were short-horizon bets on one-day shocks. 59 of the 74 long event trials had t < 0; the 15 positive ones are 12 E3 variants with v ≤ −2.5, both E10 trials and one E9, none above t 1.74. All 12 IB trials were negative.
2. **Its inputs are deterministic transforms of prices.** The dev rule, the paper rule and the read are one function, and nothing depends on point-in-time refits versus frozen v3.
3. **Its book is steady.** Cohorts of 4–17 new names arrive every 21 sessions, with about 25 positions open. v2 found that the calendar-time series over-weights lone positions; CW never has one, so its calendar-time gate is well-behaved.
4. **It is cheap and simple to trade.** It rebalances once a month and pays costs once per 63 sessions.

**Why not AC.**
- Six dev events, and about two a year live under frozen v3 (about 4 in two years), cannot pass or fail a test.
- It selects no names.
- Buying 2026's winners as a basket after drawdowns is the purest exposure to the universe's hindsight bias.
- Its dev events (refits) are a superset of what the live rule (frozen v3) would trade.
- Its state variable is the one the 10 timing trials already used.

**Why not QR.** Its power is about CW's, but:
- it reads Z at band edges where the refits and frozen v3 differ, so the tested and the traded event sets differ;
- its events bunch after market panics: 74% of its scares were on systemic days, and 85% of its events came within 63 sessions of M_pct ≥ 1.5. A few recoveries would decide its gate, with thin stretches between them;
- its specific conditioning is untested.

Its 52-week-high idea can be declared separately later, and would count as further trials.

**What CW cannot do.**
- **Power is low** (6.5). A literature-sized net edge of +2–5% a year against β × basket gives an expected t of about 0.3–0.7 in the paper sample. The test can detect a large edge, about +10–15% a year; a miss will not refute a small one.
- **The dev sample is not clean** (section 10).
- **Expectations.** The judge expects no dev adoption (probability under 0.05), and a prospective claim with probability of about 0.1–0.2.

**Closest prior trials** (all counted in 4.5):
- **E5** holds the day's 10 lowest or highest names by model 1's Z or I, long, at H 5 or 20. Its t runs from −1.35 to −0.20.
  - It is the only periodic cross-sectional ranking on the long side, but it ranks fear level, not residual drift.
  - It shares name and day with at most 16 of CW's 197 unblocked dev events. That is about chance for a rule that fires 10 names a day.
- **MAXA and IVOLA** hold the top 10 every 5 sessions by 21-day MAX or by 63-day IVOL, as bearish information; t −0.35 and −0.96. Both rank levels of path roughness; CW's ID is a sign balance.
- **The clean basket** (P trials, t up to 2.72) is a near-index long-only tilt that drops recently shocked names. It shares the spirit of CW's continuity half, but only 34 of CW's 197 events fall on names it excludes that day.
- **Good-news longs and E11's no-news winners.** The good-news longs are E2, E4 good, E8 good and E9 miss-pop. Like E11's no-news winners, they are short-horizon reactions to one-day moves. CW skips the last 20 sessions and wants gains without jumps.
- **E12 up** buys after a segment shock at H 5 and 20, with t −2.13 and −1.90. It is short-horizon segment continuation. CW's residual is taken against the AI basket, so it carries 105-session segment drift: power_cooling is 25% of CW's dev events.

## 2. 2026 results the judge read, and resemblance

Before choosing, the judge read:
- `docs/TRADING.md`;
- `research/trading/candidates.md`, `PROSPECTIVE.md`, and `v2/PLAN.md` and `v2/LOG.md`;
- the registry.

Those documents report 2026 reads of ND1, RF1 and SR1, and of the five v2 StepM survivors.

- **CW's continuity half** shares the spirit of v2's post-news theme (E6, E7, E14, the clean basket). The following have documented 2026 reads, and none replicated:
  - E7 at H 20, at H 40 and at H 40 with inverse-vol weights;
  - E11 winners at H 5, which is also a "winners" rule;
  - E11F at H 10.

  CW is a different rule: it ranks 105-session residual drift, skips the last 20 sessions, and holds 63.
- **SR** buys systemic losers, and its 2026 read is documented. **RF** de-risks, and its 2026 failure is documented. Neither resembles CW.
- **ND1's** 2026 read is documented. CW only drops names that are inside an open ND1 window, to match live's "do not add".

None of these reads entered the choice, a parameter or a threshold. No 2026 return of CW is computed, now or later (section 5).

## 3. The rule

### 3.1 Inputs (point-in-time; all known at the close of signal session t)

| input | definition | dev source / paper source |
|---|---|---|
| r_i,s | daily log return of the adjusted close | `trade_ohlcv.parquet` cut at 2025-12-31 / `engine.Prices.load(live=True)`, archive-restored |
| rB_s | equal-weight mean of every universe name's r (`signals.basket_log_return`) | same |
| βr_i,s | ⅔ × the OLS slope of r_i on rB over s−126..s−1 (≥ 100 obs), + ⅓ (`signals.trailing_beta`) | same |
| σ_i,s | model 1's robust own scale (126 sessions, s excluded), NaN where not eligible (`rf.sigma`) | `data.load_dev_panel()` / the live panel via `signals.fear_features()` |
| eligible, raw close, dv_med20 | as in `families._names` | as for σ and r |
| ND1 entries | `families.ND`'s ND1 via `registry.entries`: `nd_select`, then `suppress_reentry` with H 20 and cap 5 by v | computed by CW's code from the same data |
| β_i,t (benchmark) | `rf.beta` from `signals.rule_features` | same |
| M_pct | the reported crash-state split only | `pit_market` cut at 2025-12-31 / frozen v3 |

- σ, r, eligibility and the price fields are deterministic transforms of bars up to t, so they are point-in-time by construction.
- Not used: Z, q_next, the regime probabilities, earnings dates and the half-day list.

### 3.2 Signal on schedule day t

1. **Schedule.** Every 21st NYSE session, counting 2024-01-02 as session 0. The sessions are the ones the exchange holds: `trading/calendar.py`'s table plus any declared unscheduled closures. On dev they are the price cache's dates.
   - Dev schedule days:
     - 2024: 01-02, 02-01, 03-04, 04-03, 05-02, 06-03, 07-03, 08-02, 09-03, 10-02, 10-31, 12-02;
     - 2025: 01-02, 02-04, 03-06, 04-04, 05-06, 06-05, 07-08, 08-06, 09-05, 10-06, 11-04, 12-04.
   - Next: 2026-12-07, 2027-01-07, 2027-02-08, 2027-03-10, …
   - A half-day is an ordinary schedule day.
2. **Residual.** u*_i,s = (r_i,s − βr_i,s · rB_s) / σ_i,s, which is `signals.residual_sigma(prices, rf.sigma)`. Never use `rule_features.u`: it starts on 2023-11-28 and would empty the early windows.
3. **Formation window.** W_t is sessions t−125..t−21: 105 sessions, skipping t−20..t. n_i,t is the number of finite u* in W_t, and n ≥ 84 is required.
4. **Scores.**
   - MOM_i,t is the mean of the finite u* in W_t.
   - ID_i,t = sign(MOM) × (share of u* < 0 − share of u* > 0), with the shares taken over n.
5. **Ranking universe U_t.** Names that pass `families._names` and have finite MOM and ID. `_names` requires:
   - eligibility;
   - a raw close ≥ $5;
   - a median raw close × volume over t−20..t−1 of at least $20M, computed from ≥ 15 values.
6. **Winners.** Rank U_t by MOM, descending, with ties broken by universe column order. Keep ranks ≤ ⌈|U_t|/3⌉ that also have MOM > 0.
7. **CW set.** Rank the winners by ID, ascending, with the same tie rule. Keep ranks ≤ ⌈|winners|/2⌉. The rest of the winners (DW) form the declared contrast.
8. **ND1 block.** Drop a name that has an ND1 entry at any session t−20..t, whatever ND's tier. This covers every ND1 window open at the open of t+1, plus the one closing at that open.
9. **No re-entry, and a cap.** Apply `signals.suppress_reentry(mask, H, priority=ID, cap=20)`, run continuously from the anchor.
   - A name the variant holds cannot be selected again until its exit.
   - At most 20 new names a day, in ID-ascending order. The cap never binds on dev.

### 3.3 Variants (1-SE order)

| variant | H | role |
|---|---|---|
| CW1 | 63 | Primary, and the prospective claim. Jegadeesh & Titman 6/1/3; 3 cohorts overlap. |
| CW2 | 126 | Second. 6/1/6, the hold Da, Gurun & Warachka study; 6 cohorts overlap. Reported in the paper test. |

There are no other variants. W (all winners) and DW are contrasts, never candidates.

### 3.4 Execution and accounting (`engine.run_cohorts`)

- **Timing.** Signal at the close of t, buy at the open of t+1, sell at the open of t+1+H. The delay check uses t+2 and t+2+H.
- **Orders.** Equal weight within a cohort; long shares; market-on-open orders; no stops.
- **Costs.** 10 bps per side, model 2's base. 25 bps per side is the stress for gate (d); 50 bps is reported.
- **Tradability.** A close at t, an open at t+1, and a 20-session median dollar volume of at least $5M. A name that fails is not entered.
- **Rolls.** H is a multiple of 21, so every exit falls on the open after a schedule day. A name still selected there is sold and bought back at that open, and the round trip is charged. This is conservative: live would keep the shares.
- **Overlap rules.**
  - Up to 3 cohorts (CW1) or 6 (CW2) are open at once.
  - A name is held at most once per variant.
  - Each variant is a separate book.
  - Positions run to their time exit, whatever later ND, SR or RF signals say. ND's typed exits apply to core holdings only (sizing declaration, section 6).
- **Benchmark.** β_i,t × the equal-weight basket of every engine-tradable name, bought and sold at the same opens. β_i,t is `rf.beta`, or 1.0 if missing; this is exactly `engine.run_cohorts(..., beta=rf.beta)`. The plain basket is reported.
- **Halted or delisted names** are held at their last price until the planned exit (the engine's convention).

### 3.5 Gate series and event statistics

- **Gate series: `ct_excess_net`**, the calendar-time portfolio (Fama 1998).
  - Each session, every open position gets equal weight. Each is measured against β × its cohort's basket over the same leg, net of costs.
  - The series is 0 when no position is open.
  - Its mean and t come from the stationary-bootstrap long-run variance with mean block 20 (`gates.variant_stats`).
- **Reported: the 1/H series (`excess_net`).** With one cohort every 21 sessions it is about 1/21 of the gate series, with nearly the same t.
- **Events.** Each event's excess is e = R_i − β_i,t R_B − the round-trip cost (the engine's `trades.excess_net`). Reported:
  - the mean and median;
  - CR1 t clustered by signal day (each cohort is one cluster and one episode);
  - counts by year;
  - distinct names.

### 3.6 Signal-side counts on dev (the designer's; reproduced before any return)

| set | events | signal days | notes |
|---|---|---|---|
| CW1 (H 63) | 190 | 21 (to 2025-09-05) | 103 in 2024, 87 in 2025; 87 names; ≤ 6 per name; about 25 open, at most 33 |
| CW2 (H 126) | 117 | 18 (to 2025-06-05) | 80 in 2024, 37 in 2025 |
| CW1 without the ND1 block | 197 | 21 | |
| DW (H 63) | 201 | 21 | |

- Source: `design-behavioral/logs/06_final_counts.json`.
- The dev code must reproduce these four counts exactly before any return is computed. A difference stops the run until it is explained in the run log.
- The engine's count after tradability is reported alongside.

## 4. Dev evaluation, 2024-01-02..2025-12-31 (once)

### 4.1 Inputs, locks and the run

- **Model 1's panel** comes from `data.load_dev_panel()` (dev.parquet).
- **The other inputs**, `trade_ohlcv.parquet`, `pit_signals.parquet` and `pit_market.parquet`, are each cut to dates ≤ 2025-12-31 immediately after reading.
- **Each file's SHA-256** is checked against `config/trading_inputs.json`. The reference implementation is `design-behavioral/scripts/devinputs.py`.
- **Never read** `holdout.parquet`, or anything that loads it: `data.load_live_panel`, `signals.fear_features()` and `backtest.load_inputs()`.
- **Signals stop** so that every cohort exits by 2025-12-31: CW1's last signal is on or before 2025-09-30, CW2's on or before 2025-07-01.
- **The run happens once**, from the locked code (6.1) on a clean tree.
  - Its start is logged in `outputs/trading/long/CW/dev/RUNLOG.md` before any return is computed.
  - The result records the rule code's SHA-256. A later change to the rule code voids the result, and the run is repeated once with a logged reason.
  - Any other second run also needs a logged reason.

### 4.2 Gates (at 10 bps unless stated)

- **(a)** The variant chosen by the 1-SE rule has t ≥ 1 on its gate series. The 1-SE rule takes the first variant, in the order CW1, CW2, whose mean is within one s.e. of the best mean.
- **(b)** The family's calibrated SPA_c p-value across CW1 and CW2 is ≤ 0.05.
  - The test is `gates.family_spa` with B = R = 999, block 20, seed 0.
  - Holm runs over this family alone (m = 1).
- **(c)** Signatures C1–C3 hold for the chosen variant.
- **(d)** The chosen variant's gate mean is > 0 at 25 bps per side, and > 0 with a one-day delay.
- **(e)** v2's registry rule holds over the union registry (4.5):
  - StepM at FWER 10% rejects the chosen variant;
  - its DSR is ≥ 0.95;
  - the union's PBO is < 0.5;
  - the random-name placebo percentile is ≥ 0.95;
  - the per-event CR1 t, clustered by cohort, is ≥ 2.

### 4.3 Required signatures (sign only)

- **C1, not realized beta.** OLS of e on [1, R_B], CR1 by signal day: the intercept is > 0.
- **C2, frog in the pan.** The ID slope is < 0 in a cross-sectional regression:
  - at every dev schedule day, take every winner (ND1 block applied; no re-entry rule; no cap), with its H-session e at 10 bps under engine accounting;
  - standardise MOM and ID across that day's winners as z-scores, using days with at least 3 winners;
  - run OLS of e on [1, z(MOM), z(ID)], CR1 by signal day.
- **C3, hindsight guard.** The mean of e − base_i(H) is > 0, where base_i(H) comes from `backtest.same_stock_baseline` on dev.

### 4.4 Placebo, calibration and robustness

- **Random-name placebo** (gate e).
  - 1,000 draws, seed 20261202.
  - Each draw keeps the variant's real signal days and its count of new names per day. It draws the names uniformly from U_t, among those that are engine-tradable with an open at t+1.
  - It uses the same H, the same β benchmark and 10 bps.
  - The percentile is the share of placebo gate means below the real one. The per-event percentile and the plain-basket version are reported.
- **Gate calibration** (reported, as `placebo.calibrate`). 300 replications:
  - with CW1's and CW2's real timing and counts;
  - with names drawn at random from the basket's universe;
  - against the plain basket, with B = R = 199 and seed 20261202.

  It gives the false-adoption rate of gates (a) and (b).
- **Robustness.** 25 bps and the one-day delay are gate (d); 50 bps is reported.

### 4.5 Multiple testing: every prior trial counts

- **The union registry** holds 229 series on the 502 dev sessions, with missing values set to 0:
  - the 215 v2 trials in `outputs/trading/v2/trial_series.parquet`: 174 event trials (74 long, 100 bearish information), 25 portfolio, 10 timing and 6 ensembles, with the 10 v1 variants included;
  - the 12 IB trials in `outputs/trading/v2/ib/trial_series.parquet`;
  - CW1 and CW2, as gate series at 10 bps.
- **N_eff** is the participation ratio of the union's correlation matrix (`multitest.effective_trials`). For the 227 trials before CW it was 15.9.
- **The statistics:**
  - StepM: `multitest.stepm`, α 0.10, block 20, B 4,000, seed 0;
  - PBO: `multitest.pbo_cscv`, S 16;
  - DSR: `multitest.deflated_sharpe`, with N = N_eff and Var[SR] taken across the 229 series.
- **Also reported:** the same without IB (215 + 2 = 217), and the DSR with N = 229.
- **Storage.** CW's series go to `outputs/trading/long/CW/dev/`. v2's and IB's files are read, never written.
- **What is not a trial.** The judge's choice used no returns and adds no trial. W, DW, the phase shifts and the placebos are diagnostics, never candidates, and are not appended.
- **The bar.** With N_eff ≈ 16, DSR ≥ 0.95 needs a dev t of about 4.

### 4.6 Reported only

- The W and DW contrasts, and mean e(CW) − mean e(DW).
- By year; by segment; leaving out one segment; leaving out one name (minimum t).
- M_pct ≥ 1 against M_pct < 1 at the signal: the crash state of Daniel & Moskowitz (2016).
- Signals with any calm-day |v| ≥ 3 in t−20..t, against those with none.
- The plain basket and the 1/H series.
- The share of the H-session gross excess earned by the close of session 21 (`families.partial_excess`). The mechanism predicts a gradual drift.
- The 21 phase-shifted schedules (the anchor plus 0..20 sessions), as a distribution.
- 10, 25 and 50 bps; a two-day delay.
- The 1-SE choice, and the power inputs for P-CW (6.5).

### 4.7 The dev adoption rule, and what the verdict does

- **Adopted on dev** if and only if gates (a)–(e) all hold; otherwise **not adopted**.
  - The verdict goes to `outputs/trading/long/CW/dev/dev_result.json`, never to `config/trading_selected.json`.
- **What the verdict never does.** It never changes P-CW, its sample, its threshold or the tier rule, and it never raises the tier. The reasons:
  - the dev sample is not clean (section 10);
  - it holds only 21 cohorts;
  - gate (e) needs a t near 4.
- **What the verdict does.**
  - It sets the headline power branch (6.5).
  - Its events enter IR_post, which decides whether a prospective claim reaches Tier 1 (6.7).

## 5. 2026: not read

No return of any session in 2026-01-02..2026-11-27 is computed for CW, now or later. A single descriptive read would carry no weight and adds risk:
- documented 2026 reads of related rules (section 2) contaminate it;
- model 2's holdout is closed for selection;
- 2026 is the year that chose the universe, so a buy-the-winners read there is biased toward a pass;
- a read would only add a forking path.

Two clarifications:
- Sessions after 2026-11-27 and before the sample belong to no CW sample.
- The first paper formation windows use 2026 daily residuals as signal inputs only. That is not a 2026 outcome.

## 6. The prospective paper test

### 6.1 Lock and start

- **Order of commits.**
  1. The declaration is committed first: this file and `config/trading_long_cw.json`.
  2. Then the code is committed and locked: `research/trading/long/cw.py` (the rule), `cw_dev.py`, `cw_paper.py`, `cw_read.py` and `tests/test_long_cw.py`.
- **The lock**, `config/trading_long_cw_lock.json`, records:
  - each file's SHA-256;
  - git's tree of `src/fearsignal` at HEAD;
  - the Python, numpy, pandas, scipy and pyarrow versions.
- **When the lock takes effect.** At the git author time of the commit that adds it, which is the layers lock's convention. It may be replaced freely before the first countable schedule day; after that, any change is an amendment (section 9).
- **Countable cohorts.** The first 21 CW1 schedule days whose open (09:30 New York) is later than both the declaration commit and the commit of the lock then in force.
  - The rule runs continuously from the 2024-01-02 anchor, as on dev.
  - Names the rule still holds from earlier cohorts are not new entries, so the first countable cohorts are smaller than dev's first.
  - Earlier cohorts are practice and are never counted.
- **Dates.**
  - If both commits come before 09:30 New York on 2026-12-07: cohorts 2026-12-07..2028-08-09, sample sessions 2026-12-08..2028-11-08.
  - If they come later, the dates move by about a month per missed schedule day. For example, with a first cohort on 2027-01-07: cohorts to 2028-09-08, sessions 2027-01-08..2028-12-08.

### 6.2 Sample

- **Sessions.** The sessions the NYSE holds from the first countable cohort's entry (t1+1) to the 21st cohort's exit (t21+64). That is 484 sessions if there is no unscheduled closure, and it matches dev's 21 cohorts.
- **Events.** The positions of the 21 countable CW1 cohorts that the engine enters: about 190.
- **CW2** is read on its first 18 countable cohorts, whose exits fall inside the same sample.
- **Data rules** are those of `research/trading/PROSPECTIVE.md`:
  - both live caches, with purged names restored from the archive, refreshed with one end at least 30 minutes after the close;
  - in every session, usable bars for ≥ 90% of the universe less declared exits, and never fewer than 75%;
  - unscheduled closures (`--closed`) and exits (`--exited`) declared at the read, as corrections of fact;
  - the read's data define the event set, and the read lists every difference from the tracker's tickets.

### 6.3 Read

- **Once,** by `research/trading/long/cw_read.py` at the locked version, after the bars of the last sample session are final in both caches.
- **It refuses** in any of these cases:
  - before the sample is complete;
  - unless the locked files, `src/fearsignal`'s tree and the environment match the lock (for the environment, a logged `--env-reason` overrides);
  - with an uncommitted change under `research/trading/long` or `config`;
  - if a trace of an earlier read exists (its outputs, or the git-ignored marker `data/raw/cw_read_marker.jsonl`), unless `--rerun-reason` is logged.
- **Records.**
  - Its start (window, last cohort, input SHA-256s) is written to the marker and the run log before any outcome is computed.
  - The result is `outputs/trading/long/CW/prospective/read_<time>.json`, with a git-ignored copy and a completion record in the marker.

### 6.4 Claim P-CW

Over the sample, at 10 bps per side unless stated, CW1 is claimed if and only if all three hold:
1. the gate series' mean is > 0 with one-sided p < 0.05: its SB(20) t is ≥ 1.645, against N(0, 1);
2. the per-event mean e is > 0;
3. the gate series' mean at 25 bps per side is > 0.

This is a single claim at one-sided α = 0.05. It is not part of model 2's P2-1/P2-2 Holm family. CW2 is reported, never claimed.

### 6.5 Power (stated now; the figures are computed by the dev run)

- **Formula.** se_p = se_dev × √(502/484), where se_dev is the SB(20) s.e. of CW1's dev gate series. Power(δ) = 1 − Φ(1.645 − δ/se_p).
- **Headline effect size.**
  - If CW is adopted on dev, δ is CW1's dev gate mean.
  - Otherwise, δ_min = +2.0 bp/day, about +5% a year at 10 bps.
- **Always reported:** δ_min, 2δ_min, and half the dev mean when it is > 0.
- **At the dev effect,** the sample matches dev's size, so the expected prospective t is about the dev t.
- **A priori figures** (assumed, not measured):
  - assumptions: a 25-position book, a residual daily s.d. of 1.6–1.8% per name, and a residual correlation of 0.05–0.10;
  - these give a gate series s.d. of about 0.55–0.65% a day, and se_p of about 2.5–3.0 bp/day.

  | δ | power |
  |---|---|
  | δ_min, 2 bp/day (+5% a year) | about 0.16–0.20 |
  | 4 bp/day (+10% a year) | about 0.38–0.48 |
  | 6 bp/day (+15% a year) | about 0.64–0.78 |

### 6.6 Interim harm stop (one look)

- **When.** At the close of the sample's 242nd session: 2027-11-23 if the lock is in time.
- **The statistic.** The tracker computes the SB(20) t of the gate series over sessions 1..242, on countable positions only.
- **The rule.** If t ≤ −2.0, the test stops for harm: there is no read, and the family is closed at Tier 0 under this declaration. Otherwise the tracker writes only "continue".
- **Its cost.** It can only prevent a claim. It fires about 2.3% of the time with no effect, and under 1% of the time at δ_min.

### 6.7 Consequences (mechanical)

| outcome | consequence |
|---|---|
| harm stop | Closed as harmful; Tier 0. The tracker stops issuing tickets. There is no read. |
| claimed, IR_post > 0 | Tier 1, for cohorts signalled after the read. Earlier positions stay paper. |
| claimed, IR_post ≤ 0 | Tier 0 ("claimed; not traded"). |
| not claimed, gate and per-event means both > 0 | Tier 0 ("inconclusive"). The tracker continues. A further test needs a new declaration that counts this read. |
| gate or per-event mean ≤ 0 | Tier 0 ("not supported"). Closed; the tracker stops issuing tickets. |

**IR_post** is `sizing.ir_post` over CW1's dev and sample events at 10 bps:
- prior N(0, 0.05²);
- N_eff = the number of distinct ISO weeks with an entry, about 42;
- no 2026 event enters it.

**Reported at the read:**
- CW2;
- C1–C3 on the sample;
- the placebo percentile, from 1,000 draws from U_t;
- 25 and 50 bps; a two-day delay;
- the plain basket and the 1/H series;
- the per-event CR1 t by cohort;
- results by segment, and the M_pct split (frozen v3);
- differences between the tracker and the read.

## 7. Tiers and sizing

- **Tier 0** until P-CW is claimed: paper tickets only, no money.
- **Tier 1 (pilot)**, after a claim with IR_post > 0:
  - **Risk budget per ticket:** RB = min(0.25% of NAV, 0.25 × IR_post) / (1 + (n − 1)ρ_t), as a 1-s.d. loss over H.
    - n is the number of CW positions opened in the last 5 sessions, today's included.
    - ρ_t is `sizing.equicorrelation`, as for SR.
  - **Notional:** RB × NAV / σ̃_i(H), with κ from the nearest declared horizon (40 for H 63).
  - **Caps, brakes and execution** follow `research/trading/declaration.json`, sizing_and_risk sections 3–8. CW's gross is also capped at 40% of NAV, within the 60% tactical total.
  - **Instruments:** shares, bought only. Never shorted; no options. A roll keeps the shares and resizes them at the open.
- **No tier above 1** is available under this declaration.
- **After promotion,** ND's monitors apply, with the per-trade s.e. (sd/√n):
  - **Guard.** After every 25 closed live events, CW is suspended (Tier 0, pending a review on dev and sample data only) if the running per-event mean is below the sample's per-event mean minus 2 s.e.
  - **Demotion.** After each closed event from the 40th on, CW drops to Tier 0 if the mean of the last 40 is below −1 s.e.
  - **Re-promotion** happens only through a new prospective test.

## 8. Daily paper tracker

- **Command:** `python research/trading/long/cw_paper.py`.
- **When it runs.** Once per session, after that session's bars are final (close + 30 minutes; 13:30 on a half-day) and both live caches end on it, and before the next open.
- **What it reads.** The caches the routine refreshes; it pulls no data itself. Its inputs are built as trading-live builds them:
  - `engine.Prices.load(live=True)`;
  - model 1's live features;
  - `signals.rule_features`;
  - ND1, computed from the same data;
  - frozen v3's M_pct, reported only.
- **Before its first live run** it is rehearsed on dev inputs only, because the live loaders read `holdout.parquet`.
- **Outputs:** append-only JSON lines under `outputs/trading/long/CW/paper/`, for both CW1 and CW2.
  - `tickets.jsonl`, written at each schedule day's close for the next open. One row per buy, roll and sell, with:
    - the signal date, ticker, variant, tier 0, the action, and the share count;
    - the planned entry and exit opens;
    - a sample tag: countable k/21, practice, or after the sample;
    - the inputs: MOM, ID, n, the MOM and ID ranks, |U_t|, the number of winners, the CW set's size, β, σ, segment, raw close, dv_med20, the ND1 block flag, and M_pct.
  - `fills.jsonl`, written at the next close: the open used, or "not entered" (no open, or untradable).
  - `marks.jsonl`, written at every close. For each open position: its close, its return since entry, β × the basket since the same open, and its excess since entry (entry cost only).
  - `exits.jsonl`, written at the exit session's close: the exit open, the H-session gross and net returns at 10 and 25 bps, the basket return, β, and the excess.
  - `session_<date>.json`, written once per session: counts, the next open's actions and the tier. At session 242 it adds the harm decision, and nothing else about the interim.
- **Append-only rules.**
  - Every row has an id, the code's SHA-256, `data_through` and its write time.
  - A row written at or after the next open is marked late.
  - A correction is a new row that cites the original; nothing is rewritten or deleted.
  - A session is never written twice.
- **The record.** The tracker's rows are the issued record. The read recomputes everything from the data by the rule.

## 9. Amendments

- Amendments are allowed only before the read, with a logged reason in `research/trading/long/LOG.md`.
- The claim, its threshold, the sample's size, the interim rule and the tier rule never change.
- A change that alters a countable cohort's event set, or any read statistic, restarts the countable cohorts at the first schedule day after the change's commit.
- Declared closures and exits are corrections of fact, not amendments.

## 10. Risks, disclosed now

1. **Power** (6.5). Only a large edge is likely to be claimed.
2. **Hindsight-chosen universe.** The 134 names are 2026's AI winners, which biases buy-strength rules up on dev. C3 strips each name's average drift, but not timing luck. Only the prospective test is clean.
3. **Momentum crashes.** Sudden unwinds of a hot sector and rebounds led by the weakest names hurt momentum (Daniel & Moskowitz 2016). 8 of the 24 dev schedule days had M_pct ≥ 1; the split is reported.
4. **Segment concentration.** power_cooling is 25% of dev events, against 13% of the universe. CW carries segment momentum (Moskowitz & Grinblatt 1999).
5. **Contamination.** The designer and the judge read v2's dev results, and CW's continuity direction agrees with v2's post-news theme. The dev test is not independent of v2's search.
6. **Decay and crowding.** Published anomalies decay (McLean & Pontiff 2016), and AI names are crowded.
7. **Coupling to ND1** through the block: it removed 7 of 197 dev events.
8. **Implementation traps:**
   - using `rule_features.u` instead of `residual_sigma`;
   - loaders that read `holdout.parquet`;
   - the ND1 window boundary;
   - the 2029 NYSE tables, which the tracker needs to date exits from about July 2028. Adding them is operational, not an amendment.

---

*Builder's record, appended at the declaration commit; not part of the judge's text.* Everything above the rule is the judge's declaration, verbatim. `config/trading_long_cw.json` is the judge's config byte for byte (18,414 bytes, one line, no trailing newline; identical to the judge's `logs/config_cw.min.json`). Its SHA-256 is `cf78437c377a4af405aa0b56b9001a10dc093284bc7b5ec770b2520f5f088619`.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the review of `7e35c6f`; not part of the judge's text. Detail and reasons: `research/trading/long/LOG.md`, "review fixes before the first countable schedule day".*

1. **Countable start.** It is fixed by the first lock commit (`fcf9855`, 2026-12-03 00:04:18 UTC), and 6.1's "the commit of the lock then in force" is read this way. No later lock commit moves it.
   - A replacement before 2026-12-07 09:30 New York is free.
   - After that, an operational re-lock is neither an amendment nor a move of the start. Operational means: the exchange's calendar tables (`src/fearsignal/trading/calendar.py`, `forecast.HALF_DAYS`), or a `research/live/livecal.py` change that alters no session, closure, finality or session count for a date already covered. The lock now includes livecal.py.
   - Any other change is an amendment under section 9, and a restart that section 9 calls for is stated by the amendment itself.
2. **"No 2026 event"** in 6.7 means no event of section 5's window, 2026-01-02..2026-11-27. The countable cohorts' events, entered from 2026-12-08 on, are sample events.
3. **IR_post.** It is `sizing.ir_post` over the sample's CW1 events only; the pooled dev-and-sample version that 6.7 names is reported next to it. Decided before the first countable day:
   - the dev events carry the universe's hindsight;
   - every claim already implies IR_post > 0, so the tier outcome of a claim is unchanged; only the Tier 1 size can fall.
4. **Tier 1 sizing.** It is an operational step outside the locked code, which executes section 7's formula unchanged with the inputs LOG.md pins: CW1 only, the read's IR_post, frozen v3's sigma_tilde_i(63) with kappa_40 = 0.9548, NAV = account equity. Adding or running it after the read is not an amendment. The locked tracker marks the tier the read's consequence gives.
5. **Power.** On dev's 484 invested sessions, se_p is 3.12 bp/day (the formula above gives 2.99). Power is about 0.16 at delta_min and 0.36 at 4 bp/day. These figures are P(t >= 1.645) alone, an upper bound for the three-part claim.
6. **Data rules as built** (6.2, 8):
   - **Exits.** Declared exits live in the committed, append-only `config/trading_long_cw_exits.json`, which the tracker's coverage floor and the read both take.
   - **What the read checks first.** Before its start record, the read checks the price dates and the coverage from the 2024-01-02 anchor through the sample's end, so a refusal writes nothing.
   - **The $5 floor.** The tracker records every name's raw close on each schedule day. The $5 floor of those days uses the recorded closes, and each disagreement with the read's data is a correction of fact.
   - **Calendar corrections.** Positions exit at the open planned at their fill. A closure declared or retracted later is a calendar correction, never a stop.
   - **Held names.** A name a variant still holds is never bought again.
7. **Reported at the read, in addition to 6.7:**
   - the gate over sessions with all three countable cohorts open, the cohort-equal-weight series, and the share of the gate's sum from the first and last 42 sample sessions;
   - C3 like for like, besides C3 as declared.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the second review (of `3dd6eec`); not part of the judge's text. Detail and reasons: `research/trading/long/LOG.md`, "second review's fixes before the first countable schedule day". Items 1-5 replace item 6's exits, $5-floor and calendar-correction bullets above.*

1. **One cohort per slot.** Slot k is the schedule day at session 21k from the anchor on today's calendar, and each variant has at most one cohort per slot. A schedule day restored late, whose slot already has its cohort (issued on the shifted day), issues nothing, and a calendar correction cites that cohort. A slot whose day ran as a non-schedule day gets its cohort at the next session, with that day's selections, flagged late.
2. **Exits on today's calendar.** A position leaves at its slot's exit open on today's calendar, the session 21k + 1 + H from the anchor (entry + H for an on-time fill); the sell is written at the close before it. A move after the fill is recorded (exit_moved). A sell whose close had passed when the calendar moved goes at the next open, as a calendar correction. An exit beyond the NYSE tables stays open until the tables are extended.
3. **The $5 floor.** The tracker's first run pins every name's raw close on every session from the anchor to the session before its start (written once), and every session file records every name's raw close. The floor of every recorded session uses them, in the tracker and at the read; a disagreement with the read's data is a correction of fact.
4. **Exits declared in error** are withdrawn by an append-only retraction in `config/trading_long_cw_exits.json`.
5. **Revisions.** Every session lists each difference between the rule recomputed on today's data on a past slot and the tickets issued for it (selection_revised).
6. **Lock check.** Every tracker run first checks the locked files' SHA-256 against the lock and refuses, writing nothing, on a mismatch.
7. **IR_post** (item 3 above) was accepted by the orchestrating session on 2026-12-03, before the countable start and before any sample data existed. It governs the read in place of 6.7's wording.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the third review (of `23f43cd`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "third review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **Crash repair.** A rerun of a session ignores the rows an earlier, partial run of it left and writes the same rows, so it reproduces a clean run id for id; a ticket the rerun does not reproduce is void and recorded. Session files and the pin are written whole (temporary file, fsync, exclusive link). A torn last line in a ledger file is never read; the next session records it (crash_repair) and removes it. An inconsistent closing ticket refuses. The operator's step is to rerun the tracker.
2. **Lock check.** The lock includes src/fearsignal's git-free content hash (`src_fearsignal_sha256`), and every tracker run refuses, writing nothing, when it differs or when fearsignal is imported from another place. Rows and session files record it; session files record the environment and, live, git HEAD. The read refuses if a session from the first countable schedule day on recorded a cw.py or src/fearsignal hash other than the lock's. Item 1 of the first builder's record above governs a re-lock: operational re-locks as defined there are not amendments; any other change, src/fearsignal included, is an amendment under section 9.
3. **The read's record.** The read refuses, writing nothing, without the pinned closes or with a session from the anchor through the sample's last missing from the recorded closes.
4. **Splits.** A session caught up late after a split records its close then (today's close x the declared ratio), once the split is declared in the committed, append-only `config/trading_long_cw_splits.json`; until then the run refuses, writing nothing. A declared data correction records today's close. On-time runs are unchanged.
5. **Idle runs** write nothing.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the fourth review (of `770a93e`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "fourth review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **Operational re-locks keep the read.** A countable session may have recorded src/fearsignal code other than the lock's. The read accepts it only when both hold:
   - a committed revision of the lock records that code's hash, with a git tree that hashes to it;
   - the code differs from the code at read time only in the exchange's calendar tables (literal values of `NYSE_HOLIDAYS`, `HALF_DAYS` and `HALF_DAYS_COVER_THROUGH`), with every other statement and file unchanged.

   Otherwise the read refuses, naming the hash, its sessions and the files. The result lists each re-lock. To extend the tables, commit the table edit alone, then the new lock (`cw_lock.py --write`), and log both in LOG.md.
2. **Crash repair** (this replaces item 1 of the third record above).
   - Rows of a session that has no session file are provisional. They are never part of the record, and they are cut before the session is written again.
   - Each cut is recorded first, in `crash_repairs.jsonl`, and the cut bytes are kept whole. A rerun therefore writes the rows its own data and clock give, and the session file lists every repair of the session.
   - A kill is resolved by rerunning the tracker. Some refusals are not resolved by a rerun: one that names a file changed after the kill, a damaged line, a damaged read file or an inconsistent closing ticket. LOG.md gives the step for each.
3. **The read's files** are written whole. A damaged read file makes every tracker run refuse, naming the file and the step.
4. **Declarations** (exits, splits) are replayed per key in declared_utc order:
   - a repeated declaration is a reported no-op;
   - a retraction of what does not stand refuses;
   - a key may be declared again after its retraction.
5. **Lock scope.** Every run checks:
   - that the locked modules are loaded from their locked paths;
   - that src/fearsignal holds only `.py` sources, read from this checkout;
   - the static config files the inputs depend on (`config/frozen_v3.json`, `config/trading_inputs.json`), now in the lock.

   Session files record the SHA-256 of the declarations files (closures, exits, splits).
6. **One run at a time.** The tracker and the read each hold an exclusive lock for their whole run.
7. **Splits.**
   - A late session's re-based closes record the close, today's close, the factor and the declarations.
   - The refusal of an undeclared re-scale states the accepted window.
   - A vendor correction is declared effective on the first session after the last recorded one.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the fifth review (of `22e4dfa`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "fifth review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **The live tracker runs only on the committed lock.** A live run or dry run refuses, writing nothing, unless both hold:
   - the lock on disk is HEAD's committed lock, byte for byte;
   - a committed revision of the lock records its src/fearsignal hash, with a git tree that hashes to it.

   A re-lock is therefore four steps: commit the table edit alone, write the lock (`cw_lock.py --write`), commit the lock alone, and only then run the tracker. The tests and the rehearsal read no git.
2. **Bytecode caches.** A tracker run, the rehearsal and the read refuse when Python would run a bytecode cache in place of a locked or fearsignal source and the cache does not hold that source's code. A cache Python would ignore passes. The operator deletes the cache.
3. **Inputs.**
   - Every live data load first checks model 1's fear panel (`data/raw/dev.parquet`, `data/raw/holdout.parquet`) against `config/trading_inputs.json`. The session files and the read's start record carry both hashes.
   - The lock's static files now include the dev run's CW1 events, which the read pools for the reported IR_post. The read records the SHA-256 of the bytes it pooled.
4. **The pin** (this qualifies item 3 of the second record above). It is written once it is part of the record, that is, once a session file records it. A pin left by a first run killed before its first session file is replaced by the rerun's when the bytes differ. The old pin is kept whole, and the replacement is recorded as `pin_replaced`, which the first session file lists.
5. **Corrections** hold the run lock. They refuse while any ledger file holds an incomplete session's rows.
6. **The read's files.**
   - The read names the temporaries a killed read left (in its start record and the run log), then removes them.
   - A kill inside the run log's first write leaves the header to the next line.
7. **Calendar tables and the lock's history.**
   - An operational re-lock's tables hold real calendar dates, written YYYY-MM-DD, in increasing order.
   - The lock's history is read in full, across merges. The countable start is still fixed by the first lock commit (`fcf9855`).
8. **The run lock.** A run lock that cannot be opened or taken is a declared refusal naming the file.

*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the sixth review (of `be06ba4`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "sixth review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **Corrections annotate the record.** A correction is a new row citing the row it corrects; nothing is rewritten. What it does depends on the file:
   - `fills.jsonl`: the tracker applies it to the fill from its next run on, as before. A corrected status, entry date, planned exit or ticket changes the position the tracker holds, marks, sells and exits; a corrected price or note changes nothing the tracker writes later.
   - `tickets.jsonl`, `marks.jsonl`, `exits.jsonl`, `divergences.jsonl` and `crash_repairs.jsonl`: an annotation only. The tracker writes what it would have written without it.
   - A correction cites the original row, never another correction (refused). Several corrections of one row apply in file order.
   - The read applies none. It lists every correction of the five files: the file, the row corrected, the fields, the reason and the time.
2. **The lock records only committed code.** The live tracker also refuses, writing nothing, unless HEAD holds every locked file and static file as the lock records it, and src/fearsignal with the lock's hash. Writing the lock refuses while any of them has an uncommitted change. A re-lock is still: commit the edit, write the lock, commit the lock alone. The read reports, per session, whether the code the session recorded is the code at the git HEAD it recorded.
3. **A shallow clone refuses.** Every look at the history (the live tracker, the declarations' history, the read) refuses in a shallow clone, whose history cannot show the declaration or the first lock commit.
4. **Git failures** are reported with git's own message.
5. **The pin's records are complete.** Every replacement of a pin that no session file records yet is recorded, also when the data change back and forth between killed first runs. A replacement recorded but never made is cancelled by a record citing it. The read checks that the replacements chain to the pin the first session file records.
6. **What the lock guards.** The lock guards against accidental drift and makes the record auditable. Code that runs inside the tracker's or the read's process before their checks (a monkeypatch, a fake module entry, a cache deleted after import, a `.pth` file in the environment) is outside what any check in that process can see, since such code could equally write the record files. The accidental routes are covered: a run refuses, writing nothing, when a module loaded from this checkout shadows the standard library, `sitecustomize`, `usercustomize` or an installed package, and when `src/` holds an importable file outside `src/fearsignal`.


*Builder's record, appended on 2026-12-03 before the first countable schedule day (2026-12-07 09:30 New York), after the seventh review (of `b89abc3`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "seventh review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **What a correction may say** (this replaces the `fills.jsonl` bullet of item 1 of the sixth record above).
   - One check decides it, before a correction is written and again before the tracker applies one. The fields are a non-empty JSON object. They name no key that identifies the row or records its provenance: its id, the row it cites, the keys the tracker's ids are made of, and the code hashes and times every writer stamps.
   - `fills.jsonl`: a correction names only `status`, `open_adj`, `open_raw`, `note` and `reason`. A fill's date, planned exit and ticket follow from its ticket, the schedule and the calendar, so they are never corrected.
   - `status` can only be "not entered": a drop (the order was never filled), and final. From the tracker's next run the position is no longer held, so no mark, closing ticket or exit is written for it. A closing ticket already written stays, and no exit follows it. A roll that would have closed it becomes a buy. Rows written before the drop stay as written.
   - A fill already not entered, or one whose exit is recorded, cannot be dropped; a note annotates it. Prices, notes and reasons change nothing the tracker writes.
   - A correction row that fails the check (written by hand, or by earlier code) is never applied and never stops the tracker. The read lists it as not applied, with the reason.
2. **A refused correction names the step that works.**
   - Rows of an incomplete session: run the tracker first.
   - A torn last line with no session pending (a kill while a row was written): the tracker's next session run, after the next close, records and cuts it. Append the correction after that run.

   The read reports each torn last line (file, offset, bytes, SHA-256) and refuses nothing for it.
3. **"Committed" is judged by content** (this qualifies item 2 of the sixth record above). Writing the lock and the read's checks refuse unless every locked file, static file and src/fearsignal on disk equals HEAD's. git's index flags (assume-unchanged, skip-worktree) hide an edit from `git status`, but not from this check, and a flagged file is listed as a change. The read's start also runs the live tracker's committed-lock check.
4. **What a checkout writes.** A committed file is hashed as a checkout writes it, with git's attributes applied (end-of-line conversion, filters), so a checkout whose attributes write CRLF is not refused. A filter git cannot apply refuses, naming the file and its attributes. This repository has no attributes, so its hashes are unchanged.
5. **No git** is a declared refusal. Every git call then refuses with "git is not installed or not on PATH: install it, then rerun".

*Builder's record, appended on 2026-12-04 before the first countable schedule day (2026-12-07 09:30 New York), after the eighth review (of `3df9df0`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "eighth review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **How deep a correction may nest.** A correction's fields nest objects and lists at most 32 levels deep and hold at most 10,000 values. A deeper or larger one is refused before anything is written. The tracker skips such a row, and the read lists it with its problem, showing a value that is too deep as its JSON text, cut to 4,000 characters.
2. **The read's result cannot be stopped by record content.** Anything nested 100 levels deep in the read's result, which can only be content written by hand, is written as its JSON text. When nothing is that deep, the result is byte for byte what it was. The same guard applies to the crash-repair records a session file copies, where a number that is not finite is written as null.
3. **Damaged lines refuse.** Before a run, a dry run, the rehearsal, a correction or the read writes anything, every line of the five files and of `crash_repairs.jsonl` is parsed. A line refuses as damaged, naming the file, the line, the field and the step, when json cannot parse it, when it is not an object with an id, or when it is an original row (one that cites no row) whose id is not a string, or whose field a reader uses as a key is neither a string nor null. A ticket's slot must be an integer or null. The step is to restore the file from a copy, or remove that line keeping a copy of the file, and then rerun. Rows the tracker writes always pass, and every reader of the original rows leaves the correction rows out. This corrects item 1 of the seventh record above and round 7's log: a correction row that has an action and an id that is not a string stopped every run, and so did an original row with a list or an object where a string belongs. Only the correction rows round 7 tested never stopped one.
4. **A correction's id.** It is C:<original id>:<k>, where k is the first number no row of the file uses. `correct` refuses unless it wrote that row, and it refuses an original id that is not a string. For any arguments at all, `correct` and the check raise nothing but the declared refusal, and nothing is written.
5. **Corrections of `crash_repairs.jsonl`** are listed by the read in the same way as the five files' corrections: whether the record they cite exists, applied by the tracker (always false), and the check's problems.
6. **"HEAD's" under line-ending settings and filters.** This corrects item 4 of the seventh record above. A locked file on disk is HEAD's when its bytes are either the blob's or what a checkout writes now, and those two may differ by line endings only. So a checkout keeps passing after core.autocrlf or an attributes file outside the commit changes, and a CRLF checkout of committed attributes passes, the lock included. Item 4's claim held only while the files on disk were what a checkout writes at the time of the check. It failed for the lock under a line-ending rule after the documented re-lock, and for core.autocrlf set after an LF checkout. Any other filter refuses, naming the file, its blob, its attributes and the step: a smudge filter, `ident` on a file holding `$Id$`, or a working-tree-encoding. Such a filter could hide an edit from `git status`, and round 7 counted its output as HEAD's. src/fearsignal is judged as a whole tree: all as a checkout writes it, or all as its blobs. A tree mixing the two is refused. A file that is not HEAD's is restored with `rm <file>`, then `git checkout HEAD -- <file>`. `git checkout` alone rewrites nothing while git sees the file as unmodified. The lock still records the bytes on disk, so a later checkout in another line-ending form changes the locked hashes, and the tracker refuses until the locked form is restored.

*Builder's record, appended on 2026-12-04 before the first countable schedule day (2026-12-07 09:30 New York), after the ninth review (of `3203621`); not part of the judge's text. Detail, reasons and the operator's step for each refusal: `research/trading/long/LOG.md`, "ninth review's fixes before the first countable schedule day". The rule, the schedule, the claim and the sample are unchanged.*

1. **What git is pointed at.** Every git call of the tracker, the read and the lock check reads this checkout's own repository and its real objects. git runs with replacement objects turned off, and without the variables that point it at another repository, work tree, index or object store; those variables are also removed from the process's environment, for the other git calls made in it. A replace ref therefore hides nothing: an edit of a locked file stays an edit to every check. A grafts file (`.git/info/grafts`) rewrites the history git shows even then, so it refuses every look at the history, naming the file. The step is to remove it. git's configuration variables, the harness's included, are kept and change nothing.
2. **"HEAD's" when a file is its blob.** This qualifies item 6 of the ninth record above. A locked file whose bytes are its blob's is HEAD's before what a checkout writes is looked at, so an attribute set after an LF checkout (ident, or any other filter) changes nothing. Only a file that differs from its blob is compared with what a checkout writes, and it is refused when that differs from the blob beyond line endings: a filter's output, or an edit a filter hides, stays refused. The code and the test no longer hold the keyword ident expands. CW.md and LOG.md keep theirs, since both are append-only. So a checkout made afresh under an ident attribute that covers CW.md writes it in another form, and that stays refused, as item 6 declared: the lock records the bytes on disk. The step is to remove the attribute, then `rm` the file and `git checkout HEAD --` it.
3. **Fields of the wrong kind refuse.** This corrects item 3 of the ninth record above, which took null in every field a reader uses as a key and checked no other field. Every field a reader of the original rows uses must now be of the kind and form every tracker version writes there, and present where every version writes it: string ids, tickers of the universe, the declared variants, ISO dates and UTC times as the writers write them, an integer tier and slot, a number for a ticket's beta, and null only where some writer writes null. Otherwise the line is damaged and refuses as item 3 says, with the same step. A field no reader uses is free. A session file or the pin with a field a reader uses missing or of the wrong kind refuses too, naming the file and the field. The step is to restore the file from a copy; a pin that no session file records yet may instead be moved aside. Every row, session file and pin each tracker version writes passes. A blank line inside a ledger is skipped by every reader. Consistency across rows (a fill whose ticket does not exist, rows that contradict each other) is not checked.
4. **Bounded work on any structure.** The depth check of a correction and the read's guard walk each distinct object or list once, so they finish at once on a structure that shares references or contains itself. For anything read from JSON, their answer is unchanged. This corrects round 8's log, which said the guard ends on a structure that contains itself: on a list that contains itself twice it did not end.
5. **Locked files that differ from the lock.** The tracker's refusal now names the step: restore the locked form (undo a line-ending change, then `rm` each file listed and `git checkout HEAD --` it), or, before the first countable schedule day, re-lock.
