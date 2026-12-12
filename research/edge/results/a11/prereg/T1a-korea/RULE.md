# T1a-korea: pre-registered rule (written before any score of any candidate)

Track T1a (Korea chip exports; research/edge/SUPPLY.md 2.3, research/edge/supply.py `korea_*`). Written 2026-12-11
about 21:40Z. No forecast error, score or coverage of any candidate on the extended data has been computed before this
file was hashed. Prior knowledge, disclosed: SUPPLY.md 2.3 (production's own validation on 2021-08..2022-07 and
2025-07..2026-11, which includes 2026 outcomes: RMSE of K, and the working-day check "raw vs wd" by cell). The candidate
list below was designed knowing those published numbers; the adoption decision uses only outcomes published by
2025-12-31.

## 1. Data

* Extended KCS table = production's parser `supply.kcs_table()` (unchanged code at 6acbd09) run over production's cached
  release texts (pre-outcome copy, cc1211) plus texts parsed here from release attachments fetched from
  www.customs.go.kr (board 1362, 수출입 현황): the HWP-only releases of 2022-08..2025-06 and, as far as the host allows,
  releases before 2021-06 (category 통관). HWP is read with olefile (pure Python), HWPX as zip/XML, PDF with pdftotext.
  Every attachment has a .meta.json (URL, fileKey, fetch time, sha256); every request is in requests.jsonl.
* Panel = production's `korea_panel()` on that table (semis target: MOTIE transcribed where present, else the KCS
  확정치 level and YoY, else the 확정치 YoY with production's chained level; total target: the KCS monthly preliminary
  release on the 1st). Working days as production parses them.
* Data checks (outcome-free; run before any score): (a) the extended parse must reproduce production's kcs_table.json
  rows exactly; (b) each partial semis YoY must equal the YoY quoted in the release's own export sentence where
  present; (c) semis level vs share x total. (d) Partial **total** rows: the total level must lie within 2.5x-12x the
  same row's semis level, and the total YoY must equal the headline YoY in the release page body (html.txt) when that
  body quotes one; a row failing (d) has its total fields set to missing (semis fields kept). Corrections are listed in
  the results.
* Data collection closes before the first score is computed; nothing is fetched after scoring starts. The months
  available at the close are the sample; the data manifest (sha256 of every text used) is written with the results.

## 2. Forecast problem

For series w in {semis, total}, cut c in {10, 20} and month m: origin o = release date of the KCS 1-c print of m.
Outcome y = log(1 + YoY_full/100) of the panel target (F, gF for semis; T, gT for total), published on relF.
Notation: P = partial level, g = partial YoY (%), base B = production's `base` (F_{m-12} as implied by the target
release, else transcribed). All candidates predict y; level forecasts are B x exp(y).

## 3. Candidates (production + 4)

* **K (production)**: `korea_forecast(pan, m, c, w)["k"]` = (K1 + K2)/2.
* **K1**: `["k1"]` = log(1 + g/100) (same-month-last-year completion ratio).
* **K2**: `["k2"]` = log P + mean_{j=1..3} log(F_{m-j}/P_{m-j}) - log B (recent three-month completion ratio).
* **KW (working-day elasticity, fitted)**: K + b x (K^wd - K), with K^wd = `korea_forecast(..., wd=True)["k"]`
  (production's working-day variant). b = clip(sum e_i d_i / sum d_i^2, 0, 1) by least squares through the origin over
  past forecasts of the same series (both cuts pooled) whose outcome was published strictly before o, with
  e_i = y_i - K_i, d_i = K^wd_i - K_i; b = 0 while fewer than 12 such pairs exist. KW = K when K^wd is not finite.
* **R (pooled completion-ratio regression with month effect)**: r = log(F_m / P_m), s = log(wF_m / wc_m) (full-month
  over partial-window working days). Per series and cut, fit on past months whose outcome was published strictly
  before o: minimise sum (r_i - a - b s_i - gamma_{month(i)})^2 + 2 x sum_k gamma_k^2 (ridge on the 12 calendar-month
  effects, lambda = 2; a, b unpenalised). Forecast y = log P_m + (a + b s_m + gamma_{month(m)}) - log B. R = K when
  fewer than 12 past observations exist or s_m is not finite.

## 4. Interval rule (the same for every candidate, production included)

Production's rule (`tq` / `err_draws`) applied to the candidate's own past out-of-sample log errors in the same cell
(series x cut), expanding window, only errors whose outcome was published strictly before o: n >= 25 smoothed
bootstrap of the errors (Gaussian kernel, Silverman bandwidth as in `err_draws`); 3 <= n < 25 mean + t_{n-1} x s x
sqrt(1 + 1/n). This is the conformal-type rule of the brief (past OOS errors only, finite-sample t inflation); no
separate scale factor is fitted. Production keeps its error mean (bias shift); so does every candidate.

## 5. Scoring sample, metrics, statistics

* Sample: forecasts (m, c) with relF <= 2025-12-31, K finite, and at least 6 past errors (as defined in 4) for every
  candidate in that cell. Both cuts of a series are pooled; each forecast counts once.
* Decisive metric: CRPS of the predictive distribution of y (closed form: Student-t location-scale for n < 25;
  Gaussian mixture for n >= 25). Gain_i = CRPS_K,i - CRPS_X,i (positive = candidate better).
* Second metric (sign condition): CRPS of the level B x exp(y), by quantile-grid integration (tau = 0.0005..0.9995,
  step 0.001; CRPS = 2 x mean pinball).
* Reported, not decisive: central 50% and 90% coverage, point RMSE/MAE, results by cut and by calendar year.
* t-statistics: mean gain / cluster-robust SE (CR1). Clusters: by date (each forecast its own cluster) and by calendar
  month of m (both cuts of a month in one cluster). **The month clustering (coarser) decides.** Quarter clustering is
  reported as a diagnostic only.

## 6. Adoption rule (decided separately for semis, the primary series, and for total)

A candidate X replaces production for a series only if all of:
1. mean log-CRPS gain > 0 with month-clustered t >= 2.0;
2. mean log-CRPS gain > 0 in each calendar year (of m) with at least 4 scored forecasts (years with fewer: reported);
3. 90% coverage not worse: |cov90_X - 0.90| <= |cov90_K - 0.90| + 1/n;
4. mean level-CRPS gain > 0.
If several qualify, the largest mean log-CRPS gain wins. A candidate with mean log-CRPS gain > 0 that fails any part
is logged as a challenger column only (no decisions use it); otherwise it is rejected. Holm-adjusted p-values over
the 8 tests (4 candidates x 2 series) are reported for information.

## 7. After the decision

* Production use of an adopted (or challenger) procedure: parameters (b for KW; a, b, gamma for R) and the error pool
  refitted on outcomes published through FIT_END = 2026-11-27, as production does; probabilities by 40,000 draws.
* 2026 outcomes (relF >= 2026-01-01) are printed only after the decision, labelled "seen data; not used for any
  choice".
* Today's effect: December-2026 semis rows (1-10 print of 2026-12-11): point, q05-q95, P(> 62,977), P(>= 70,000), for
  production and for the adopted procedure (or challenger).

## 8. Mapping (informational, maps_to evidence; no adoption)

MU revenue from SEC EDGAR XBRL companyfacts (CIK 723125, us-gaap Revenues / RevenueFromContractWithCustomer...;
3-month facts, period start/end from XBRL, revenue per day to handle 14-week quarters), quarters ending by 2025-12-31.
Korea semis exports summed over the three calendar months that best overlap each fiscal quarter (FQ1 Sep-Nov,
FQ2 Dec-Feb, FQ3 Mar-May, FQ4 Jun-Aug), per day. Regressions: (M1) q/q log growth of MU revenue/day on q/q log growth
of Korea semis/day; (M2) log(MU actual / guide midpoint) on [Korea q/q log growth - log(guide midpoint / prior actual)]
for quarters with a guide in events.MU_HIST. Reported: OLS coefficients with HC1 SE, n, leave-one-out and expanding
(min 8) out-of-sample RMSE vs a constant-mean benchmark. No claim beyond what n supports.
