# T1b RULE: supply interval calibration, TSMC conditioning, Ornn drift (pre-registered)

Written 2026-12-11, about 17:45-18:00 ET, before any score of any candidate was computed. Before writing it, only the
number of errors per series was counted (`results/counts_only.json`). What was already known: the published coverage figures
(SUPPLY.md section 3, `supply_validation.json`) and review items PS-6, PS-7, PS-8 and SB-2, including PS-7's W0/W1/W2 results
on the TSMC and ODM checks. That knowledge motivated this test, so it is not a blind test of "is there under-coverage". It is a
test of whether one general rule, fixed here, improves a proper score out of sample. Nothing below is tuned to those figures.

Code: clone of the production repo at 6acbd09 (`supply.py` sha256 e12a058e...). Data: copy of
`cc1211/repo/data/raw`, whose MOPS, FRED and SEC caches carry the same fetch times as the inputs of the logged 2026-12-11_pm
run. No network. The error series are production's own: `tsmc_errors` (eG, eUG), `odm_errors` (e) and `capex_errors` (e),
built at origin 2026-12-11 as in `validate_all`.

## 1. Series

Eligible (at least 12 errors released on or before 2025-12-31; counts in `results/counts_only.json`). Families:
* TSMC: `tsmc_eG` (month-3 revenue, log error of rule G; the December target is one of these), `tsmc_eUG` (quarter US$,
  rule G). 33 errors each.
* ODM: HonHai, Quanta, Wistron, Inventec, Gigabyte (118 each), Wiwynn (92). Errors of rule C.
* CAPEX_RR: run-rate errors for MSFT 39, GOOGL 37, AMZN 26, META 39, ORCL 40. Production uses RR rows for MSFT and ORCL;
  for GOOGL, META and AMZN RR is a benchmark row and enters the `rr_guide_conflict` flag.

Not eligible (fewer than 12 errors through 2025): TrendForce next print (8) and realized (6), fixings (0), capex guide G
(6), Korea (5/4/3/2 non-missing; also track T1a's), Silicon Data (at most 2 points), Ornn (first reading 2026-09-11).
Nothing is chosen for them. They keep production intervals and flags.

## 2. Checks and evaluation sample

* Series s has errors e_1..e_n in release order. Check i of s is production's rolling-origin check (as in `validate_all`).
  The W0 quantiles (q05, q25, q50, q75, q95) at check i are `tq(prior)`, where prior = e_1..e_{i-1}; for ODMs only the
  last 60 of them. Burn-in: i >= 12 for TSMC, i >= 60 for ODMs, i >= 12 for capex RR.
* Release date rel_i: TSMC `actual_filed`; ODM `rel` of `odm_errors`; capex `filed`.
* Origin (information date) o_i: TSMC the 11th of the quarter's third month; ODM the `rel` of the previous month (the
  10th of the target month); capex filed_i minus 1 day.
* **Selection sample:** checks with rel_i <= 2025-12-31. Every factor or coefficient used at check i comes from
  quantities with release date <= o_i < rel_i.
* Checks with rel_i in 2026-01-01..2026-11-27 (FIT_END) are reported only after the decision, labelled
  "seen data; not used for any choice".

## 3. Interval candidates (at most 4 besides W0)

Standardized scores at a check j, from its own W0 quantiles (a guard of 1e-9 on every denominator):
* s90_j = (e_j - q50)/(q95 - q50) if e_j >= q50, else (q50 - e_j)/(q50 - q05).
* s50_j = (e_j - q50)/(q75 - q50) if e_j >= q50, else (q50 - e_j)/(q50 - q25).
* s90_j <= k exactly when scaling the W0 90% interval about q50 by k covers e_j. The same holds for s50 and the 50%
  interval.

Factor estimator Qw(S, p): the Weibull (type 6, numpy `method="weibull"`) p-quantile of the scores S. The plotting
position is (m+1)p, clipped to the sample minimum and maximum. This is split-conformal with interpolation. Expanding
window, nested. For check i of series s:
* own scores = the scores of s's earlier checks j with rel_j <= o_i. If there are at least 8: k = Qw(own, p).
* else pooled scores = the scores of all eligible series' checks j with rel_j <= o_i. If there are at least 8:
  k = Qw(pooled, p).
* else k = 1 (W0).

Candidates:
* **C1 `CF1`** (one factor, two-sided). k90 = the factor above with s90 and p = 0.90. All five W0 quantiles are scaled
  about q50: q' = q50 + k90 (q - q50). k90 may be below 1 (narrowing).
* **C2 `CF1w`** (widen only). As C1 with k = max(1, k90).
* **C3 `CF2`** (two factors). q05 and q95 are scaled by k90 as in C1. q25 and q75 are scaled by k50 = the factor above
  with s50 and p = 0.50. q50 is unchanged. Crossings are repaired by q05' = min(q05', q25') and q95' = max(q95', q75').
* **Reference `W2`** (PS-7): for n >= 3 prior errors, location = mean, scale = rmse x sqrt(1 + 1/n) with
  rmse = sqrt(sum((e - mean)^2)/(n-1)), Student-t with 3 df; for n < 3, as W0. **W2 cannot be adopted.** It was chosen by
  PS-7 after seeing these checks. It is reported as a reference only.

## 4. Metric

* Per check and forecast: PB_i = the mean over tau in {0.05, 0.25, 0.50, 0.75, 0.95} of the pinball loss
  rho_tau(e_i - q_tau), in log units.
* **Decisive score:** PBn_i = PB_i / w_i, where w_i = q95 - q05 of W0 at that check (ex ante, the same for every
  candidate, so the weighted score stays proper). The gain at a check is d_i = PBn_i(W0) - PBn_i(candidate); a positive
  gain means the candidate is better. Checks are pooled with equal weight across all eligible series.
* Also reported, not decisive: raw PB, the interval scores IS90 and IS50 (Gneiting-Raftery), cov90, cov50, per series,
  per family and per calendar year; the factor paths; binomial P(<= covered | 0.9) for cov90.

## 5. Standard errors

The pooled mean gain gets a cluster-robust (CR1) standard error. Clusters are formed by release date and by release
month. **The release month (coarser) decides.** Calendar quarter is also reported, but it does not decide.

## 6. Adoption rule (interval candidates C1-C3)

A candidate **replaces W0** only if all three hold on the selection sample:
* (a) the pooled mean gain is > 0 with t >= 2 by release-month clusters;
* (b) the mean gain is > 0 in each calendar year (by rel_i) that has at least 8 checks where the candidate's quantiles
  differ from W0's;
* (c) pooled 90% coverage is not worse: |cov90(candidate) - 0.90| <= |cov90(W0) - 0.90|.

If the gain is > 0 but a part fails, the candidate is logged as a **challenger column only** (a flag with its value; it
does not drive probabilities). Otherwise it is **rejected**. If several candidates pass every part, the one with the
largest pooled mean gain is adopted, and the others become challengers. Per-family results are reported; they do not
decide. Three candidates are tested at t >= 2 each, with no multiplicity correction. This is stated, and the report says
so.

**Production use after adoption:** the factor is re-estimated from the series' checks with rel <= FIT_END (2026-11-27):
its own scores if there are at least 8, else pooled. The error pools stay production's (through FIT_END). The factor
applies to the error draws as e' = m + k (e - m), with m = `tq(pool, (0.5,))` (C3: the piecewise-linear monotone map
through the five W0 quantiles, tails scaled by k90). The random draw sequence is unchanged, so every other row's draws
are unchanged. Logged rows stay as logged and are scored under their own rule.

## 7. TSMC month-3 (December) point conditioning (separate decision)

* Comparator: W0 for `tsmc_eG`; its median is G + q50 of `tq(prior eG)`.
* **P-ODM:** z_q = the mean of the six ODMs' rule-C log errors (`odm_errors` e) for months 1 and 2 of quarter q. These are
  known at the origin (the 11th of month 3). At least 8 of the 12 must exist, else there is no shift.
* **P-FX:** f_q = log(FXq / guide_fx_q). FXq is the quarter-average USD/TWD known at the origin (`fx_quarter_estimate`,
  as in G). guide_fx_q is the exchange-rate assumption of the quarter's 6-K guide (`tsmc_quarters`).
* For each candidate: an OLS of eG on [1, x] over earlier quarters with rel <= o_q and both values present, with at least
  12 pairs (else no shift). Shift = b (x_q - mean of the prior x). The candidate's distribution is W0's quantiles plus the
  shift (location only).
* Sample: the eG checks of section 2 with rel <= 2025-12-31.
* **Decisive metric:** the pinball loss at tau = 0.5 of the log month-3 revenue (half the absolute log error of the
  predictive median); gain = W0 minus candidate. Reported: RMSE, the five-level PB, cov90.
* **Adoption:** gain > 0 with t >= 2 (one check per quarter, so date, month and quarter clusters coincide); a mean gain
  > 0 in each calendar year with at least 3 checks; cov90 not worse (as in 6(c)). If the gain is > 0 but a part fails,
  the candidate is a challenger; otherwise it is rejected. If both pass, the one with the larger gain is adopted. No
  combined model is tested.
* Production use after adoption: b is re-estimated on quarters with rel <= FIT_END, and the shift applies to the
  December draws. 2026 checks are reported as in section 2.

## 8. Ornn drift (PS-6): prospective rule only, nothing chosen now

Ornn's history starts 2026-09-11, so no selection is possible under the data rule. Production (frozen slope) stays until
this rule decides.
* Variants, all else equal (same seed, the same (q, w, phi) fit, the same 1.20 widening, the same AR state):
  **DF** (production) = 0.5 x the trailing 60-day slope ending at the FIT_END in force at the run;
  **DL** = 0.5 x the trailing 60-day slope ending at the last reading dated before the origin;
  **D0** = zero drift.
* Logging (from the first record run after A11's commit): for each Ornn GPU-month key whose month is not yet complete,
  the five quantiles of the monthly average under each variant (flag `drift_q=DL:q05/q25/q50/q75/q95;D0:...`), next to
  A10's `drift_sens` ladder flags.
* Outcome: Ornn's finalized monthly average (Polymarket's resolution value) of each GPU-month.
* Score: the five-level pinball loss of log(monthly average), normalized by DF's 90% width at that run. It is averaged
  over the record runs whose origin falls inside the month or in the 21 days before the month starts, then per
  GPU-month. Clusters are resolution months.
* Decision: one read when 6 complete resolution months have resolved after A11's commit (expected for months
  2027-01..2027-06), and one final read at 12 months. A variant replaces DF only if its gain vs DF is > 0 with t >= 2 at
  the first read (t >= 2.5 at the final read, for the second look) by resolution-month clusters, its gain is > 0 in each
  half of the months, and its pooled 90% coverage is not worse. If both pass, the larger gain wins. Otherwise DF stays,
  and the alternatives stay as flags. Ladder log scores of the logged probabilities are reported and do not decide.

## 9. Reporting

Everything run is reported, failures included, with t-statistics naming the cluster unit. 2026 numbers are printed only
after the decision, labelled "seen data; not used for any choice".
