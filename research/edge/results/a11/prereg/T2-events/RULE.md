# Track T2 (events): market-state reaction-scale candidates C3a / C3b / C3c vs C1 -- rule written before any score

Written 2026-12-11 ~16:55-17:10 ET, before any forecast or score of C3a, C3b or C3c (or of C1 on this track's
machinery) has been computed. Code: clone of /home/user/fear-signal at 6acbd09 (read-only use of
research/edge/events.py, data.py, livedata.py, pmodel.py, prodfit.py); data: the pre-outcome copy of data/raw (bars
through 2026-12-10). Never edited after the sha256 line in RULE.sha256; corrections go to RULE_ERRATA.md.

## 0. What had been seen before this rule (disclosure)

All from the A10 events review and its verification (cc1211/events, verify/), on data through 2025-12-31 unless
marked: C1's walk-forward results (reaction day +0.0218 nats vs P0, t 2.81 date / 2.60 ISO week / 1.81 month;
windows -0.0013..+0.0037 by seed); EV-M1 (v15_regime.txt): with SPY sd63/sd252 > 1.2 on the session before the
reaction (n 164: 26 in 2024, 138 in 2025; 7 months), the reaction-day E|r| ratio was P0 1.474 / C1 1.296 and 95%
exceedance 0.012, vs 1.001 / 0.909 and 0.063 at <= 1.2; 2024 0.845 vs 0.842, 2025 1.616 vs 1.217; windows 1.128 /
1.075 vs 0.962; within-name slope -0.294 (SPY ratio > 1.2) vs +0.323; EV-M2 (v05): the KDE window log score moves
by ~0.013 with seeds. Context (2026, not used): SPY sd63/sd252 1.351 and SMH 1.310 on 2026-12-10. The three
candidates were suggested by these 2024-25 observations and are scored on the same 2024-25 walk-forward, so the
test is not independent of the design; the forward record is the clean test. No 2026 outcome enters this rule.

## 1. Procedures compared

Production = C1 (A10, from Monday): reaction scale s = sd252^g1 (sd63/sd252)^g2, (g1, g2) from the pooled OLS of
log(|r| + 1e-4) on (1, log sd252, log(sd63/sd252)) over universe reactions in the fit sample, each clipped to
[0, 1]; z = r/s for the own history, the pool and the test reaction; predictive f(z) = w KDE_own + (1 - w) KDE_pool,
w = n/(n + 60) (n >= 2 own reactions, else 0), production KDE (variance-preserving Gaussian, Silverman);
window = s_ev z + sum_j sig_j e_j - comp + drift (nW - 1)/252 with the production non-event machinery (GJR
reversion path sig_j from sd63 to sd252, bootstrap of the name's standardized non-event returns e, else the pool;
cumulant compensation; drift VAL_RF + ERP = 0.095).

Notation: sd63, sd252 = the name's trailing ex-event daily sds (events.standardize: 63 sessions >= 40 obs; 252
sessions >= 150 obs; sd252 falls back to sd63 when missing) ending the session before the reaction (reaction day)
or at the origin (windows); M = SPY's trailing sd63/sd252 of daily log returns (same windows and minima), on the
session before the reaction (reaction day) or at the origin (windows); M = 1 if missing.

Candidates (at most 4 allowed; 3 used):

* C3a (market-state regressor): s = exp(g1 log sd252 + g2 log(sd63/sd252) + g3 log M), (g1, g2, g3) from the
  pooled OLS of log(|r| + 1e-4) on (1, log sd252, log(sd63/sd252), log M) over the same universe reactions;
  g1, g2 clipped to [0, 1], g3 clipped to [-1, 1]. Everything else as C1.
* C3b (idiosyncratic vol): C1's formula and OLS with sd63, sd252 replaced by the name's idiosyncratic sds:
  residual of the name's ex-event daily log return to SPY and SMH jointly (two-factor OLS with intercept), betas
  rolling over the trailing 252 sessions ending at the same session as the sds (ex-event days of the name; >= 150
  joint obs); sd252_idio = residual sd over those 252 sessions (var_i - c' V^-1 c, ddof 1 throughout);
  sd63_idio = sd over the trailing 63 sessions (>= 40 obs) of r_i - b' f with the same 252-session betas b.
  Where the 252-session betas are unavailable, the name's total sd63/sd252 are used. The reaction r and the window's
  non-event part stay total (not residualized). Everything else as C1.
* C3c (market state on the whole window): C3a's reaction scale (so its reaction-day forecast equals C3a's) and, in
  the window, the non-event daily sd path multiplied by the same market-state term: sig_j' = M_o^g3 sig_j for every
  j, with C3a's g3 of the month and M_o = SPY's sd63/sd252 at the origin; comp recomputed for sig'. No new parameter.
  (Reading of the brief's "C1 with the non-event (window) volatility also scaled by the same market-state term":
  "also" = in addition to C3a's reaction-day term.)

## 2. Evaluation sample (selection uses only outcomes known by 2025-12-31)

* Bars: data.latest_daily_file() of the pre-outcome copy, cut at 2025-12-31 (nothing later is loaded in the
  selection run). Reactions from events.history_events + events.standardize as in events.validate().
* Walk-forward as events.validate(): test reactions 2024-01-01..2025-12-31 (all names with a reaction in z,
  i.e. the universe + TGTX); for each test month, every parameter is fitted on reactions strictly before the month
  start (OLS coefficients over universe reactions; pool KDE over universe reactions; own KDEs per name).
* Windows: for each test reaction and h in (5, 20, 45): origin = h sessions before the reaction (validate()'s
  session list), end = last session on/before the Friday of the reaction week (at least the reaction session);
  only windows ending on or before 2025-12-31; skipped when closes or sd63 are missing (as validate()). Non-event
  pools: events.e_pools(e, month start - 100 days, universe + TGTX), as validate().
* GJR persistence (common to all procedures): point-in-time instead of validate()'s production fit through
  2026-11-27: for each test month, pmodel.fit(..., "gjr") with prodfit's recipe (as verify/v17) on bars through
  2025-12-31, fit window 2022-01-03 .. (month start - 100 days), phi = min(a + g/2 + b, 0.999).

## 3. Scores (proper scoring rule: log score; coverage reported)

* Reaction day: log score of the reaction log return = log f(r/s) - log s, f the exact KDE mixture density (no
  Monte Carlo), floor 1e-300, as in validate().
* Window (EV-M2 fix, decided before scoring): the window log score is the log of the procedure's exact predictive
  density of the window log return, by conditional Monte Carlo over the non-event part (Rao-Blackwellization):
  p(x) = (1/K) sum_k f((x - d - y_k)/s_ev) / s_ev, y_k = x_non,k - comp (the K bootstrap non-event sums),
  d = drift (nW - 1)/252, f the procedure's reaction mixture density evaluated by linear interpolation of its
  exact values on events.ZPred.GRID (-16..16, step 0.01) and exactly (KDE.pdf) where |argument| > 15.9; floor
  1e-300. This replaces validate()'s Silverman KDE of the simulated sums (whose extra bandwidth and single far
  draws caused EV-M2's seed instability); absolute window scores are therefore not comparable with validate()'s.
  Common random numbers: the same non-event bootstrap draws (same seed per window: crc32("T2|ticker|react|h") +
  1,000,003 x seed_index) for all procedures; C3c uses the same draws times M_o^g3.
  K = 4,000 draws per window. MC check (pre-specified): the whole window scoring is run for seed_index 0, 1, 2; for
  each candidate, the seed SD (ddof 1, 3 runs) of its mean window difference vs C1 must be below 1/4 of the smaller
  of its two clustered SEs (section 4). If any candidate fails, K is doubled and all three runs repeated (at most
  twice: K <= 16,000). Decisions use seed_index 0 of the final K.
* Coverage: reaction day 90% from the exact mixture quantiles (ZPred.ppf at 0.05 / 0.95); window 90% from the exact
  PIT (mean over k of the mixture CDF on the grid): inside iff 0.05 <= PIT <= 0.95. E|r| / E|R| ratios (model mean /
  realized mean) reported, not decisive.

## 4. Standard errors

Clustered SE of a mean difference: sqrt(sum_g (sum_{i in g} (d_i - mean))^2) / n (validate()'s formula).
Reaction day: clusters = reaction date, and ISO week (isocalendar year-week) of the reaction date. Windows:
clusters = (reaction date x h), and ISO week of the reaction date (all h pooled). Month clusters are reported for
both, not decisive. t = mean / SE.

## 5. Adoption rule (per candidate c vs C1, on 2024-2025)

1. Reaction day: mean log-score gain D_R = mean(LS_c - LS_C1) > 0 with t >= 2 by reaction-date clusters AND
   t >= 2 by ISO-week clusters, and D_R > 0 in 2024 and in 2025 separately.
2. Window: mean window log-score difference D_W = mean(WLS_c - WLS_C1) >= -1 SE under BOTH window clusterings.
3. Coverage guard: for the reaction day and for the windows separately, |cov90_c - 0.90| <= |cov90_C1 - 0.90| + 0.01.

* ADOPT-eligible: 1, 2 and 3 all hold.
* CHALLENGER (logged as a challenger column only, production unchanged): D_R > 0 with t >= 2 under both reaction-day
  clusterings, but a year sign in 1, or 2, or 3 fails; also an ADOPT-eligible candidate not chosen below.
* REJECTED: otherwise.
* At most one candidate replaces C1. If C3a and C3c are both ADOPT-eligible, C3c is chosen only if its window log
  score beats C3a's (D = WLS_C3c - WLS_C3a) with t >= 2 under both window clusterings and D > 0 in 2024 and in 2025;
  otherwise C3a. If C3b and C3a/C3c are both ADOPT-eligible, the one with the larger D_R is chosen.
* Multiplicity: three candidates are tested against one baseline at t >= 2 each; the family-wise error is above a
  single test's. Holm-adjusted p-values (normal approximation, ISO-week t) are reported for information only.

## 6. After the decision (not used for any choice)

* 2026-01..2026-11 walk-forward numbers (bars through 2026-11-27 only, nothing after FIT_END), labelled "seen data;
  not used for any choice".
* Coverage of the 5-95% range in 2024-25 by SPY regime (M > 1.2 vs <= 1.2, at the session before the reaction /
  at the origin) for C1 and each candidate: context only.
* Today's effect: for the logged 2026-12-11_pm events rows of ORCL, JBL and MU, recompute E_absR and R_q05 / R_q95
  with production's seed and N_SIM = 20,000 over the logged window, under C1 and under the adopted candidate (and
  the others, as context), all refitted through FIT_END = 2026-11-27 as production does (no choice uses post-2025
  outcomes). Inputs: the run's own origin bars file (daily_20261211_pm.parquet, copied read-only from production;
  it is the logged run's input, not an outcome).
