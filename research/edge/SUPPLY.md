# Supply-chain nowcasts (edge ask 4)

`research/edge/supply.py` produces advance estimates of the AI supply-chain numbers before they are published. Each comes with a
predictive distribution (point, q05, q25, q50, q75, q95), probabilities for decision-relevant thresholds, the market's number where
one exists, and the company guidance or reports it moves. Every interval is built from the **out-of-sample errors of the same
procedure on past releases** (rolling origin), never from in-sample residuals. Validation is in `results/supply_validation.json`.
Tests: `python -m research.edge.tests_supply` (11 tests, about 17 s).

```
python -m research.edge.supply --origin 2026-12-11 --run am --out outputs/edge/dev/2026-12-11_am.supply.csv [--refresh auto|never|force] [--base-session YYYY-MM-DD]
python -m research.edge.supply --validate --origin 2026-12-11      # rolling-origin evaluation -> results/supply_validation.json
```

The run writes the tidy CSV (edge run-file schema, one row per (key, event)) and `<out>.manifest.json`. The manifest holds the
code hash, the estimation cut-off, the point-in-time rule, input fetch times, per-section timings, errors, diagnostics (including
every sensitivity below), the coverage table, the release calendar and the CSV hash. `validation_code_matches` says whether the
validation file was built by the same `supply.py` (its sha256 is stored in the validation file); the GPU scale factors are read
from that file. Raw data and caches live in the git-ignored `data/raw/edge/supply/`, each file with a `.meta.json` fetch
timestamp. A source is refetched only when a release is due or the cache is older than its age limit (rental indices 6 h,
Polymarket 3 h, Kalshi 6 h, SEC XBRL 7 days, FRED 20 h, KCS/MOPS on their release days); reading a cache never rewrites it. A
failed fetch attempt is recorded (`last_attempt_utc`) without moving `fetched_utc`, and the source is not retried for an hour.
KCS is polled only while its latest scheduled release (board date on the 1st, 11th, 15th or 21st, a weekend moved to Monday) is
not cached. From cache the run takes about 8 s and validation about 45 s; the network budget is capped at 150 s. Every HTTP
request goes through one client with the plain user agent `research-script contact@example.org` (no browser user agent and no
browser-impersonating library; USD/TWD comes from FRED only). Nothing here trades.

## 1. Common method

* **Estimation cut-off.** `FIT_END = 2026-11-27`. Every fitted parameter and every error set used for intervals comes from
  outcomes published on or before this date (for a back-dated origin, on or before the origin). Later releases (Nov-26 MOTIE
  exports, the Dec 1-10 KCS print, Nov-26 MOPS sales, rental-index readings, current guides and market prices) enter only as
  conditioning inputs.
* **Point in time.** Every input is cut to what was public at the origin: TrendForce by publication date, fixings by month end,
  KCS and MOTIE by release date, MOPS by the filing deadline or the cached page's date, SEC facts by filed date, TSMC 6-Ks by
  filing date, FRED rates dated before the origin, Silicon Data and Ornn readings dated before the origin, and Polymarket quotes
  fetched before the run, by the origin's New York date and less than 6 h old. Caches hold only the latest vintage of each
  value, and the filters work by date, not time of day, so a run with an origin before today's New York date is a **replay**:
  its market column is blank and every row is flagged `backdated_replay;no_score` (it is never a record).
* **Interval rule (`tq`, `err_draws`).** Let e_1..e_n be the procedure's past out-of-sample errors (logs, or percentage points).
  * If n >= 25: predictive quantiles = empirical quantiles of e. Draws come from a smoothed bootstrap (Silverman bandwidth).
  * If n < 25: mean(e) + t_{n-1} quantile x s x sqrt(1 + 1/n), with s the sample standard deviation.
  * The forecast distribution is point (+) e-draws. Error means are kept, so a procedure that is biased in the past is
    shifted; this is why q50 can differ from the point.
* **Coverage check (`rolling_coverage`).** For each past error i after a burn-in, the central 50% and 90% intervals are built
  by the same rule from errors 1..i-1 (or the last 60 for ODMs), then checked for whether e_i falls inside. This is the
  out-of-sample coverage of the interval procedure itself.
* **Probabilities** are Monte Carlo frequencies (40,000 draws, seed fixed) of the event on the predictive draws. Each
  probability row's `note` states the event in resolvable form: source, series, comparison and threshold.
* **Origin, base session and horizon.** `--origin` is the information date: the New York date the run is made (edgerun passes
  `now.normalize()`), to which the inputs are cut. An am run at 06:35 on day D therefore sees the Asian releases and the
  prediction-market quotes of that morning, while edgerun's file origin is t0 = the previous session. `horizon_sessions` counts
  NYSE sessions after the run's **base session** up to `exit_day` (the New York date the number is public), with base = t0:
  the session before the origin for `--run am` (the origin itself if the run is made after 16:30 on a session), the origin
  for `--run pm` (`base_session()`, the same rule as `live.run_origin`; `--base-session` overrides it). An exit on the base
  session gives 0. Every row also carries `info_date` and `base_session`, since edgerun overwrites `origin` with t0.
* **Exit dates.** `exit_day` is the resolution date (RELEASE calendar). A forecast whose exit_day is before the information
  date is not written (its outcome is public; the manifest lists them under `forecasts_not_written_exit_passed`). A forecast
  resolving on the information date is still a forecast only when its release comes after both runs of that day (US
  after-close earnings, KCS/MOTIE at 19:00 ET, the 21:30Z kill-test time); otherwise (Asian releases, index readings,
  TrendForce) it is written with `exit_day_reached;no_score`. Capex rows stop after the earnings date even if XBRL lags.
  `exit_est` marks an exit date that is an estimate (RELEASE text "est" or "tentative"): if the number comes out earlier, the
  scorer should use the actual publication date and void rows logged after it.

### Row conventions (flags)

| flag | meaning |
|---|---|
| `p_clipped_raw=x` | Probabilities of undecided events are clipped to [0.02, 0.98]; the raw Monte Carlo value is kept in the flag. None of these models has the track record to support odds beyond 50:1, and a log score at 0.0002 would be ruinous. |
| `decided` | The event is already settled by published data (e.g. AMZN's nine-month purchases already exceed a strike). Value 0 or 1, not clipped, and `no_score` (a known outcome is not a forecast). An event defined by the latest print by a date is never decided before that date. |
| `no_score` | Do not score this row. Set on observed records, every `do_not_trade`, `decided`, `benchmark_only`, `exit_day_reached`, `backdated_replay` and Kalshi row, and on rows whose resolution source is not a single named public publisher (the fixings). |
| `exit_day_reached`, `exit_est` | See Exit dates above. |
| `observed_provisional` | A published value written for the record (not a forecast), which a later print can replace. |
| `undercovered_cov90=x` | The procedure's out-of-sample 90% coverage is below 0.85; its intervals are too narrow and its tail probabilities too extreme. |
| `drift_sensitive`, `drift_sens=`, `rho_sens=`, `scale_sens=`, `p0_sens=` | The probability depends on a modelling choice; the flag carries the value under the alternatives. On Ornn ladder rows (A10): `drift_sens=zero:<p>/last_reading_slope:<p>`, the probability with no drift and with the slope ending at the last reading (same seed). |
| `drift_end=<date>` | Ornn rows (A10): the drift slope is the trailing slope ending at that date (FIT_END), not at the last reading. |
| `beyond_validated_horizon:days=<n>` | Ornn rows (A10): the month ends n days after the last reading, beyond the longest horizon the procedure was validated at (28 days). Scored. |
| `interval_sens=<rule>:<p>`, `interval_sens_q90=<rule>:<q05>/<q95>` | TSMC December revenue, Wistron and Gigabyte (A10): the probability, or the 90% interval, under the wider interval rule that qualified on checks released through 2025; the production rule W0 stays the model. |
| `odm_shift=<+x>(b=..,n=..,z=..,n_odm=..)`, `odm_shift_p=<p>` | TSMC December revenue (A11, P-ODM challenger, 2.4): the log shift the six ODMs' October-November surprises imply for December (`odm_shift` on the distribution rows), and each probability under the shifted draws (`odm_shift_p` on the probability rows). Flags only; the model column is unchanged. `odm_shift=na(...)` when fewer than 12 past pairs or 8 ODM errors exist, `odm_shift=error` if the challenger failed. |
| `drift_q=DF:q05/q25/q50/q75/q95;DL:...;D0:...` | Ornn monthly-average distribution rows (A11, 2.2): the five quantiles under the production drift (DF, equal to the row's own quantiles), the last-reading slope (DL) and zero drift (D0). Scored prospectively by `ornn_drift_prospective`; never a model value. The value separates its variants with `;`, the flags separator (T1b's format): read it with `ornn_drift_prospective.parse_drift_q`, not by splitting the flags on `;`. |
| `reference_class_mismatch` | The event has no historical analog in the error history used (TrendForce section). |
| `card_reading`, `alt_reading` | Which reading of a card's wording grades it (C10). |
| `benchmark_only` | Comparison row (guide-implied value, run-rate point); not a forecast to score (`no_score`). |

### Market column (Polymarket, Kalshi)

One rule for both venues and for the events part (`book_mid`): `market` = the bid/ask midpoint **only** when the book has both
sides (0 < bid <= ask < 1), the spread is at most 0.10 and the liquidity is at least $500 (Polymarket `liquidity`; Kalshi market
liquidity). Otherwise `market` is blank. A last trade or a displayed price is never the market value. The quote must also have
been fetched before the run, on or before the origin's New York date, and less than 6 h before the run (`pm_stale=<h>h`
otherwise); a back-dated replay has no market values. Each row carries `pm_rule` (mid / no_book / one_sided / crossed /
wide_spread / thin_liq; `kalshi_rule` for Kalshi), `pm_fetched`, `pm_liq` (US$, rounded) and, whenever the value is blank,
`pm_blank=<reasons>`; the `detail` column keeps bid, ask, last trade, liquidity and the fetch time. Kalshi rows (none listed on
2026-12-11) are `kalshi_rules_unchecked;no_score`, with `greater_or_equal` read as >=. No Street consensus was found for these
series in free sources.

## 2. Series, definitions, procedures

### 2.1 Memory contract prices (card C2) -- section `supply_mem`, maps to MU, SNDK, WDC, Samsung, SK hynix, Kioxia

**The first 1Q27 prints are early special releases, written as observed records (`observed_provisional;no_score`).** They do
not settle C2: TrendForce re-prints the quarter in its regular quarterly table, and every past first print in that history came
in the regular table, 7 days before to 8 days after the quarter start (DRAM -7..+6, NAND -6..+8 days; 8 quarters each, 1Q25-4Q26).

| row | published | days before 1Q27 | range (midpoint) | reading on this print |
|---|---|---|---|---|
| Conventional DRAM | 2026-11-27 (20261127-13327, chart) | 35 | +3~+8% QoQ (+5.5%) | C2 neutral zone: neither <= 0 nor >= +10 |
| Total NAND Flash | 2026-11-19 (20261119-13314, chart) | 43 | -5~0% QoQ (-2.5%) | NAND flat-or-down threshold (<= 0) met on this print |

**Events forecast** (row tags: `c2` on the DRAM first-print and table rows only, since C2 is a DRAM card; `dram_kill` and
`nand_kill` on the kill-test rows and the NAND first print; `dram`/`nand` otherwise):

* **`tf_*_1q27_table`** (exit 2027-01-15, the one definition used in `RELEASE` and the rows): midpoint of the 1Q27 range in the
  latest TrendForce press release published on or before 2027-01-15, i.e. the regular quarterly table expected 12-29..01-06. If
  none appears, the first-print range stands. This grades C2. Once the regular table is out the rows become a point mass on
  its midpoint but stay undecided until 2027-01-15 (a later print can still replace it): their probabilities are clipped to
  [0.02, 0.98] and flagged `regular_table_published_<date>;revisable_until_2027-01-15`. Likewise the kill rows until
  2026-12-30 21:30Z. A table published on 01-15 itself may precede the am run, so rows of a 01-15 run are
  `exit_day_reached;no_score`.
* **`tf_*_1q27_kill`** (exit 2026-12-30): the range in force at 2026-12-30 21:30Z, the time of the framework's memory kill test.
  That scheduled task is recorded as disabled (`kill_task_disabled`), so whether the rule is still live is unverified. The
  regular table is out by then with probability Beta(k + 1/2, n - k + 1/2), with k the past quarters whose table came at least
  two days before the quarter start: DRAM 3/8, NAND 2/8.
* **`tf_*_1q27_real`** (exit ~2027-04-10): midpoint of TrendForce's after-the-fact 1Q27 estimate, as printed in its first table
  after 2027-03-15.
* **Resolution rule** (in every note): the row is "Conventional DRAM" (not DRAM including HBM) or "Total NAND Flash"; the value
  is the midpoint (lo + hi)/2 of the printed range; "flat or down" is read as midpoint <= 0. Because ranges are 5pp wide, the low
  end is <= 0 when the midpoint is <= +2.5; that reading is published as `p_lo_le_0`.

**Procedure (mixture).** draw = in-force midpoint + d, where
* d = 0 with probability p0; otherwise d = (random sign) x |m + N(0, max(0.25 m, 1pp))|, with m drawn from the pooled DRAM+NAND
  history of non-zero next-print revisions (or misses, for "real"). The sign is symmetrised by declaration: the 2025-26 sample is
  a single up-cycle (all 5 non-zero revisions and 7 of 10 non-zero misses were upward).
* **p0 for the table and kill events: Jeffreys Beta(1/2, 1/2)** (`p0=jeffreys_empty_class`). The historical p0 (DRAM 4/7 and
  NAND 5/7 unchanged) measures how often a regular-table first print was left unchanged by the next print; no past regular table
  ever re-printed a range first published 30 or more days before the quarter, so that reference class is empty
  (`reference_class_mismatch`). Each row carries `p0_sens=forced:x/hist:y`, the value with p0 = 0 (the table must re-print) and
  with the historical p0. Draws share random numbers across the three settings, so the rows differ only through p0.
* History: TF_PRINTS in the code, 1Q25-1Q27, with URLs (facts_supply 1.3); 14 quarter-products with outcomes through FIT_END.
* **Evaluation** (rolling origin; each quarter predicted from quarters whose outcome was public before its first print). It
  validates the historical next-print rule only, not the table/kill events above.
  * next: n = 12, cov50 0.67, cov90 0.75, Brier(<= 0) 0.003, Brier(>= 10) 0.022.
  * real: n = 9, cov50 0.44, cov90 0.56, Brier(<= 0) 0.013, Brier(>= 10) 0.087. The "real" rows are flagged
    `undercovered_cov90=0.56`; first prints missed by up to +35pp in the 2025-26 spike and the sample is tiny.

**Current nowcast (2026-12-11).** Values in brackets: p0 forced 0 / historical p0.

| event | exit | P(midpoint <= 0) | P(midpoint >= +10) | P(low end <= 0) |
|---|---|---|---|---|
| DRAM table (grades C2) | 2027-01-15 | 0.19 [0.39 / 0.17] | 0.20 [0.40 / 0.18] | 0.22 [0.45 / 0.20] |
| DRAM at kill-test time | 2026-12-30 | 0.07 [0.15 / 0.07] | 0.08 [0.16 / 0.07] | 0.09 |
| DRAM realized | ~2027-04-10 | 0.16 | 0.17 | 0.19 |
| NAND table | 2027-01-15 | 0.76 [0.53 / 0.85] | 0.11 [0.21 / 0.07] | 0.80 [0.61 / 0.88] |
| NAND at kill-test time | 2026-12-30 | 0.93 [0.87 / 0.96] | 0.03 [0.06 / 0.02] | 0.95 |
| NAND realized | ~2027-04-10 | 0.58 | 0.23 | 0.65 |

So C2 fires on the regular table with probability about 0.39 (0.19 + 0.20; 0.79 if the table must change the range, 0.35 with
the historical p0). The NAND threshold was met on the 11-19 print; P(still <= 0 at the kill-test time) = 0.93 and P(<= 0 in the
regular table) = 0.76.

**December month-end fixings (`fix_*`).** DRAMeXchange average fixed transaction prices for DDR4 8Gb, DDR5 16Gb and NAND MLC
128Gb, transcribed from Korean press and MOTIE (secondary; facts_supply 1.2/4.3).
* Procedure: log change = phi x last log change. phi = 0.518, from a pooled AR(1) through FIT_END.
* Errors: rolling, n = 12; coverage on the 9 checks: cov50 0.89, cov90 0.89.
* P(Dec < Nov), cent-rounded: DDR4 0.27, DDR5 0.27, MLC 0.70. The MLC figure follows November's first fall in 23 months.
* **Not scored (`resolution_source_unnamed;no_score`).** DRAMeXchange's contract-price table is not public and the figures
  reach us through Korean press, so no single named public publisher resolves the event; the rows are published for
  information only.

### 2.2 GPU rental rates (card C10) -- section `supply_gpu`, maps to NVDA, CRWV, NBIS, ORCL

* **Resolving series for C10.** Silicon Data neo-cloud rental indices **SDB200RT** and **SDH100RT** (US$/GPU-hr). These are the
  daily readings in the "rental price trend" table of silicondata.com/products/silicon-index/{b200,h100}, accumulated by the
  cache from each fetch.
* **Events.**
  * `p_ge_X_on_20270115`: the reading dated 2027-01-15 is >= X, with X = 7.50 (B200) or 3.25 (H100).
  * `p_any_ge_X_20261211_20270115`: some reading dated 2026-12-11..2027-01-15 is >= X.
  * `c10_joint p_both_same_day_by_20270115` (**`card_reading`**): on some day dated 2026-12-10..2027-01-15 (the card was set on
    12-10), both readings are at or above their thresholds on the same day. This is the reading used to grade C10.
  * `alt_reading` rows: both readings dated 2027-01-15 at or above (`p_both_ge_on_20270115`); each index at or above on some day,
    not necessarily the same day (`p_each_ge_by_20270115`).
  * Readings already published inside the card window settle the joint events (`decided`). On 12-10, B200 was 7.68 (>= 7.50)
    and H100 3.19 (< 3.25), so the card has not triggered.
* **Procedure (Silicon Data).** Daily log random walk from the last reading dated before the origin.
  * **Drift: none carried forward** (`SD_DRIFT_MULT = 0`), the argmin of this family's own pre-FIT_END check (table below).
    Ornn keeps 0.5 of the trailing 60-day slope, the argmin of its own check.
  * **Per-day variance (`sd_var`)**: intervals between consecutive readings of at most 60 days, demeaned by the series' own mean
    drift: var = sum((dlog - m dt)^2) / sum(dt), m = sum(dlog) / sum(dt), df = n - 1. The first build demeaned every interval with
    the current trailing slope; one 196-day interval (2025-05-27 to 2025-12-09, secondary dated levels) then supplied 91% of
    H100's sum of squares, giving 2.07% a day. Per-day sd through FIT_END now: H100 0.90% (df 21), B200 1.06% (df 18), H200
    1.48% (df 17).
  * Parameter uncertainty: variance draws var x df / chi2_df.
  * B200 and H100 shocks are correlated at **rho = 0.07, Silicon Data's own daily-change correlation** through FIT_END (n = 16).
  * Values are rounded to the cent.
* **Evaluation at the production settings** (pre-FIT_END, all origin/target pairs 5-60 days apart; pairs overlap):

  | index | n pairs | cov50 | cov90 | z-RMS | CRPS (log) |
  |---|---|---|---|---|---|
  | H100 | 114 | 0.73 | 1.00 | 0.48 | 0.0155 |
  | B200 | 66 | 0.91 | 1.00 | 0.39 | 0.0095 |
  | H200 | 78 | 0.33 | 0.81 | 1.04 | 0.0234 |

  H100 and B200 are over-covered because the daily readings jitter around a smoother path: in the daily table through FIT_END
  the lag-1 autocorrelation of 1-day changes is -0.40 (H100), -0.59 (B200), -0.20 (H200) (15 pairs each), and the 1-day sd
  (1.17%, 1.60%, 2.57%) is larger than the per-day sd over all intervals (above). Multi-week changes are therefore smaller than a
  random walk with the 1-day variance implies. (`sd_variance.*.jitter` in the validation file.)

  **Scale rule:** widen only, k = clip(max(1, z-RMS of that GPU), 1, 2): B200 and H100 k = 1, H200 k = 1.04 (not used in C10).
  Narrowing to the z-RMS on a few weeks of data would be overfitting; the narrowed value is shown as `scale_sens=zrms_k:x`.
* **Drift-multiplier check** (computed in `validate_all`, `gpu.drift_rule_check`; mean CRPS of log values, lower is better):

  | family | pairs | mult 0 | mult 0.5 | mult 1 | argmin = production |
  |---|---|---|---|---|---|
  | Ornn (7/14/21/28-day targets) | 132 | 0.0611 | 0.0588 | 0.0698 | 0.5 |
  | Silicon Data (pair-weighted; H100 / B200 / H200) | 258 | 0.0164 | 0.0172 | 0.0202 | 0 |

  By index, Silicon Data H100 and B200 prefer 0 (H100 0.0155 / 0.0168 / 0.0197; B200 0.0095 / 0.0127 / 0.0213); H200 prefers 1.
  The first build used 0.5 for both families, chosen on Ornn alone, although C10 resolves on Silicon Data.
* **Current nowcast** (last reading 2026-12-10). Brackets: drift multiplier 0.5 / 1; then the narrowed-scale value.

  | event | probability | drift 0.5 / 1 | k = z-RMS |
  |---|---|---|---|
  | B200 >= 7.50 on Jan 15 (median 7.68, 90% 6.88-8.58) | 0.65 | 0.83 / 0.86 | 0.83 |
  | B200 >= 7.50 on some day 12-11..01-15 (above 7.50 since 12-03) | 0.98 (raw 0.998) | 0.999 / 0.999 | 1.00 |
  | H100 >= 3.25 on Jan 15 (median 3.19, 90% 2.91-3.50) | 0.38 | 0.56 / 0.68 | 0.26 |
  | H100 >= 3.25 on some day 12-11..01-15 | 0.68 | 0.79 / 0.84 | 0.46 |
  | **C10, both on the same day by Jan 15 (card reading)** | **0.62** | 0.76 / 0.81 | 0.44 |
  | both on Jan 15 (alternative) | 0.25 | 0.47 / 0.59 | 0.22 |
  | each on some day (alternative) | 0.68 | 0.79 / 0.84 | 0.46 |

  rho sensitivity of the card reading: 0.61 at rho = 0, 0.66 at rho = 0.6. C10 hinges on H100: B200 is already above its
  threshold, so the same-day event is close to "H100 reaches 3.25 while B200 holds".
* **Ornn OCPI monthly averages vs Polymarket.** Polymarket's "<GPU> average rental price in <month>" ladders resolve on the
  arithmetic mean of Ornn's finalized daily settled values dated in the month, rounded to the cent, strictly above the strike.
  * Model on log values: level (random walk + 0.5 x trailing slope) + AR(1) deviation. Two-state Kalman filter; (q, w, phi) by
    maximum likelihood through FIT_END. Simulation starts from the last value dated before the origin.
  * The level variance q has a floor at the cross-GPU median of the MLE q. The H100 MLE sits on the q = 0 boundary, which
    would make the level a deterministic trend. Pre-FIT_END: CRPS 0.0588 with the floor vs 0.0594 without, cov90 0.84 vs 0.83.
  * Paths are widened by the pooled z-RMS, 1.20 (cov50 0.45 and cov90 0.84 before scaling). The factor is estimated on the
    same 132 pre-FIT_END checks, so the widened coverage is in-sample for it: pooled cov90 0.92 after widening, but by GPU
    B200 0.79, B300 0.88, H100 1.00, H200 1.00 (`ornn_eval.by_gpu[*].cov90_widened`). Rows of a GPU whose widened cov90 is
    below 0.85 carry `undercovered_cov90=x` (B200: 0.79). B200's fit also sits at a boundary (phi near -1, w 0).
  * Known days of the month enter the average as observed.
  * 117 ladder rows on 2026-12-11, all with spreads of at most 0.10 and liquidity of at least $2.6k (midpoint rule). The model sits above the market
    for H100, H200 and B200 (mean gap +0.05 to +0.11 by ladder) and below it for B300 (-0.02 to -0.05). Largest gap 0.26
    (H100 January average > 3.00). Example: P(H100 December average > 3.00) 0.51 vs 0.285.
  * **Drift (A10 review).** The level's drift is 0.5 x the trailing 60-day slope, frozen at FIT_END (2026-11-27), while
    `ornn_eval` re-estimated the slope at every validation origin, at 7-28-day horizons: the frozen slope itself was never
    validated. Carried at 0.5x, H100's slope is +3.3% per 30 days at FIT_END against -1.0% at the last reading (12-10). On
    the 117 rows of 2026-12-10_am the mean model-minus-Polymarket gap is +0.051 as logged, +0.016 with zero drift, +0.001
    with the slope at the last reading, and +0.047 without the 1.20 widening (gaps of probabilities clipped to [0.02,
    0.98], as the model column is published; the `drift_sens` flags hold the unclipped values, so means taken from the
    flags differ slightly). So the "model above the market" gaps for
    H100, H200 and B200 come mostly from the frozen drift slope, not from the widening, and are not an edge (B300 differs:
    -0.031 as logged, +0.034 with zero drift). Example: P(H100 December average > 3.00) 0.500 as logged, 0.375 with zero
    drift or the last-reading slope, against Polymarket's 0.23. Whether the slope is a fitted parameter, frozen under
    section 1, or a conditioning input is the owner's decision; until then it stays frozen, and every Ornn row carries
    `drift_end=2026-11-27` and, on the ladders, `drift_sens=zero:<p>/last_reading_slope:<p>`.
  * **Drift, prospective rule (A11; T1b RULE.md section 8).** Ornn's history starts 2026-09-11, so nothing could be selected
    on past data and the production drift (DF: 0.5 x the trailing 60-day slope ending at FIT_END) stays. From the first run
    after A11 each Ornn GPU-month distribution row (point, q05..q95) carries `drift_q=DF:..;DL:..;D0:..`: the five quantiles
    of the monthly average under DF, under DL (0.5 x the trailing 60-day slope ending at the last reading before the origin;
    A10's `last_reading_slope` simulation) and under D0 (zero drift with production's (q, w, phi) fit, q floor, seed, end day
    and 1.20 widening; own generator, so the production draws are unchanged; A10's `zero` variant re-fits (q, w, phi) and is
    not D0). Score: five-level pinball loss of the log monthly average, divided by DF's log 90% width at that run, averaged
    over the runs whose origin is in the month or the 21 days before it, then per GPU-month; clusters are resolution
    months; only months starting after 2026-12-11 count. Reads: at 6 resolved months (expected 2027-01..2027-06) and a
    final at 12. DL or D0 replaces DF only if its gain is > 0 with t >= 2.0 (t >= 2.5 at the final read), > 0 in each half
    of the months, and its pooled 90% coverage is no further from 0.90 than DF's; if both pass, the larger gain wins.
    `python -m research.edge.ornn_drift_prospective --score` writes `outputs/edge/scores/ornn_drift_prospective.json`
    (verdict `insufficient` until 6 months resolve). On 2026-12-11 (offline replay of the pm inputs) H100 December:
    DF q50 3.01, DL 2.95, D0 2.96.
  * **Horizon (A10 review).** The January-average ladders (62 of the 117 rows) average days 22-52 after the last reading,
    beyond `ornn_eval`'s 7-28-day checks, and hold the largest gaps (mean +0.063 in January against +0.037 in December;
    +0.019 and +0.013 with zero drift). Every January-average row (ladder, quantile and point) carries
    `beyond_validated_horizon:days=<n>`; the 0.26 above is one of them.

### 2.3 Korea chip exports -- section `supply_korea`, maps to MU, SK hynix, Samsung, SNDK

* **Target.** MOTIE's first release of December-2026 exports (09:00 KST 2027-01-01, i.e. 2026-12-31 in New York):
  semiconductors (반도체, US$M) and total exports, with year-on-year growth as published.
* **Conditioning.** The Korea Customs Service 1-10 Dec print (released 2026-12-11): semiconductors US$18.12B, +243.8% YoY. The
  1-20 Dec print (due 12-21 KST) will replace it automatically when cached.
* **Procedure.** Ratio estimators in y = log(1 + YoY).
  * K1 = log(1 + g_partial), the same-month-last-year ratio.
  * K2 = log P_m + mean over the last three months of log(F/P) - log F_{m-12}, the recent full/partial ratio.
  * K = (K1 + K2)/2, equal weights by declaration.
  * No working-day adjustment. The check is computed in `validate_all` (`korea.*.wd_check`) on the same months, errors through
    FIT_END, log RMSE raw vs working-day adjusted:

    | cell | months | raw | working-day |
    |---|---|---|---|
    | semis 1-10 day | 12 | 0.097 | 0.220 |
    | semis 1-20 day | 11 | 0.062 | 0.059 |
    | total 1-10 day | 10 | 0.131 | 0.108 |
    | total 1-20 day | 9 | 0.064 | 0.025 |

    The evidence is mixed (much worse for the production cell, better for totals), so production stays unadjusted. The rows
    carry `wd_check` and `wd_variant_point` (semis 68,213 vs 71,960; total 128,387 vs 135,440). December 2026 and December 2025
    both have 24.0 working days, so the full-month adjustment is nil this year; the difference is in the 1-10 day split.
* **History.** KCS releases 2021-08..2022-07 and 2025-07..2026-12, parsed from PDF/HWPX. Full-month targets come from MOTIE
  (transcribed) or the KCS 확정치. The HWP-only releases of 2022-08..2025-06 could not be added: the KCS host reset connections
  on 2026-12-11.
* **History extension (A11, track T1a): code merged dormant; the extended history is not loaded.**
  * `kcs_attach.py` reads Hancom attachments by content: HWP 5.0 (OLE compound file; BodyText sections, raw deflate,
    paragraph-text records; needs `olefile`, 0.47 in the edge venv, imported only when an HWP 5.0 file is read) and HWPX
    (OWPML zip). `kcs_refresh` now takes a release's PDF first, else its .hwpx, else its .hwp attachment (saved under
    `kcs/hwpx/`, `kcs/hwp/`), so a future release without a PDF is read. Nothing else in the Korea path changed, and the
    table is re-parsed only when a refresh adds a release text.
  * Track T1a fetched and parsed 94 attachments of the 2022-08..2025-06 releases (29 확정치 finals, 65 partial prints):
    with production's parser the table would grow from 60 to 124 partial-print rows, 확정치 finals from 25 to 53 and
    final-YoY rows from 57 to 78 (monthly preliminary rows unchanged at 34). The verifier re-extracted every file with its
    own reader and reproduced that table exactly.
  * **Not loaded (A11, D-T1a).** Production's KCS cache keeps the current history (the 16-error semis 1-10 day pool).
    Loading the extended history was not pre-registered; it would narrow today's semis 1-10 day 90% interval by about 18%
    and move its probabilities by up to 0.07, while on the same history K's 90% intervals cover only 0.80 (0.74 at 1-10
    days). A pre-registered comparison will decide it: K on the extended error pool against K on the current pool, with
    an interval-widening candidate. The offline entry point that would load it
    (`python -m research.edge.kcs_attach --backfill <folder> [--kcs-dir DIR] [--json PATH]`: copy the attachments into
    `kcs/hwp|hwpx/`, write the missing or `NO_PDF` texts, never replace a parsed text, rebuild the table) is code only and
    has not been run on production's data. The builder's merge steps that ran it (results/a11/build_results.json, key
    supply-pressure, and results/a11/supply_pressure.json) are superseded: A11's merge has no step that loads the history.
  * Parser fix: in the 2022-02 and 2022-06 1-10 day releases the period sentence ('수출은 157억 달러, 수입은 ... 기록하며')
    matches neither total pattern, and the older-layout fallback read the year-to-date sentence '(연간누계) 수출 710억 달러,
    ... 수출 7.6% 증가' as the period total (71,000 with +7.6% against the page's -12.6%; 307,700, 97 times semis). The
    fallback now skips a match introduced by the '누계' label, so those two rows have no total (no other row changes); it
    takes effect at the next re-parse. The misread values never entered an error pool (those months have no total
    target), so the fix moves no 2026 row.
  * Tested and rejected on the extended history (65 semis forecasts, 34 month clusters, 2022-2025): K1 (CRPS gain -0.0099,
    t -2.15), K2 (-0.0062, t -1.77), working-day blend KW (-0.0029, t -1.05) and ridge R (-0.0019, t -0.58). No candidate
    had a positive gain, so none is even a challenger; KW and R differ from K in only 8 and 12 of the 65 forecasts. Totals
    could not be scored (the monthly preliminary releases of 2022-09..2025-04 were not fetched), so K stays there by
    default.
  * What loading would do (offline, 2026-12-11 pm inputs; not applied): semis point unchanged at US$71,960M; 90% interval
    60,871-91,067 -> 63,118-87,883 (53 errors, smoothed bootstrap, instead of 16 with a t scale); P(> Nov record 62,977)
    0.916 -> 0.952; P(>= 70,000) 0.699 -> 0.715; P(YoY > +264.9%) 0.438 -> 0.369; the rows would carry
    `undercovered_cov90=0.73`. Total: point 135,440 unchanged; 90% 107,697-180,536 -> 109,584-178,389 (11 errors instead
    of 10); P(YoY > +100.2%) 0.505 -> 0.513. On the extended cache the validation's semis 1-10 day pool would have 53
    errors (log RMSE 0.095; 48 coverage checks, cov50 0.35, cov90 0.73), semis 1-20 day 56 errors (RMSE 0.069, cov90
    0.80), total 1-10 day 11 errors (RMSE 0.126); the working-day check on 19 months gives raw 0.084 vs adjusted 0.183.
  * Validation: `supply_validation.json` was rebuilt with the A11 code on the unchanged cache. Every section, Korea
    included, equals A10's; only the engine, the code hash and the build time changed.
* **Evaluation.**

  | estimator | errors through FIT_END | RMSE (log) | coverage checks | cov50 | cov90 |
  |---|---|---|---|---|---|
  | semis, 1-10 day | 16 | 0.112 | 11 | 0.45 | 0.91 |
  | semis, 1-20 day | 15 | 0.062 | 10 | 0.50 | 0.80 |
  | total, 1-10 day | 10 | 0.131 | 5 | 0.40 | 1.00 |

* **Current nowcast.**
  * Semis: point US$71.96B, q50 74.4, 90% interval 60.9-91.1; YoY +246% (90% +193%..+339%).
  * Semis probabilities: P(> Nov record 62,977) 0.92; P(>= 70,000) 0.70; P(YoY > Nov's +264.9%) 0.44.
  * Total exports: point US$135.4B (90% 107.7-180.5); YoY +95% (90% +55%..+159%); P(YoY > Nov's +100.2%) 0.51.

### 2.4 TSMC -- section `supply_tsmc`, maps to TSM, NVDA, AVGO, AMD

* **Targets.**
  * December-2026 consolidated revenue, NT$bn: monthly revenue report/MOPS, about 2027-01-08.
  * 4Q26 revenue in US$bn as stated in the 4Q26 earnings release, about 2027-01-14.
  * Guide: US$52.3-54.3B at 31.8 NT$/US$ (6-K, 2026-10-15). The guide parsed from the 6-K is cross-checked against these
    numbers (`guide_parse_mismatch` if they differ; none on 2026-12-11).
* **Procedures**, origin on the 11th of the quarter's third month (Oct and Nov known):
  * R: log(M1 + M2) + mean log(M3/(M1 + M2)) over the prior 8 quarters.
  * G: log(guide mid x exp(mean log beat vs guide mid, prior 8 quarters) x FXq - M1 - M2). FXq is the quarter-average
    USD/TWD known at the origin: FRED DEXTAUS (observations dated before the origin; it lags about a week), every later
    business day of the quarter carried at the last FRED rate (flags `fx_fred_last=<date>;fx_carry_days=<n>`). No other FX
    source is fetched. Against the earlier FRED + Yahoo TWD=X extension the December point moves by about 0.1%, far inside
    its 90% interval.
  * C: the average of R and G.
* **Selection on 37 quarters, 2017Q3-2026Q3.**

  | measure | R | G | C |
  |---|---|---|---|
  | December (log) RMSE | 0.132 | 0.060 | 0.075 |
  | US$ total (log) RMSE | 0.045 | 0.019 | 0.025 |

  Rule G was chosen. Under G the US$ total equals guide mid x exp(mean beat), so October and November only split the quarter.
  * Coverage of G (25 checks): December cov50 0.44, cov90 0.80 (rows flagged `undercovered_cov90=0.80`); US$ cov50 0.44,
    cov90 0.92.
  * Interval sensitivity (A10; presentation only, section 3): the December rows carry `interval_sens` from a t3 shape at
    1.73x the error sd, e.g. P(Dec > Nov) t3x1.73: 0.943, P(Dec YoY > Nov's) 0.960, 90% interval 557-738.5.
  * History: above the top of the guide 19/37 quarters (51%), below the bottom 1/37.
  * P-ODM challenger (A11, track T1b; flags only). z = mean of the six ODMs' rule-C log errors in months 1-2 of the
    quarter (at least 8 of 12); shift = b (z - mean z), b the OLS slope of past eG errors on z over quarters released on
    or before the run's estimation cut-off (at least 12 pairs). The December draws are moved by exp(shift) in a copy;
    the model column, the intervals and the probabilities stay W0's. Distribution rows carry `odm_shift=...`, probability
    rows also `odm_shift_p=<p>`. Evidence (checks released through 2025, 21 quarters): +0.0011 normalized pinball, t 0.86,
    negative in 2021, so a challenger, not a change. Conditioning on the FX path (P-FX) was worse (-0.0009, t -1.33) and
    is rejected. On 2026-12-11: `odm_shift=+0.0051(b=0.229,n=37,z=+0.0207,n_odm=12)`; P(Dec > Nov) 0.985 and P(Dec YoY >
    Nov's) 0.998 under the shift (model 0.98 and 0.98).
* **Current nowcast.**
  * December NT$635.3B (90% 576-715; 634.9 with the earlier Yahoo FX extension). P(Dec > Nov 561.9) 0.98; P(Dec YoY > Nov's +63.5%) 0.98 (raw 0.996). The December
    interval under-covers, so treat both as "very likely", not as 50:1.
  * 4Q26 US$54.51B (90% 52.75-56.47). P(above the 54.3 top) 0.63; P(below 52.3) 0.02 (raw 0.017).

### 2.5 Taiwan server ODMs -- section `supply_odm`, maps to SMCI, DELL, HPE, NVDA

* **Target.** December-2026 consolidated monthly sales (NT$bn) in MOPS t21sc03 (first published) for Hon Hai 2317, Quanta 2382,
  Wistron 3231, Wiwynn 6669, Inventec 2356 and Gigabyte 2376.
  * Release dates: Hon Hai about 2027-01-05; the others by the 01-10 deadline (2027-01-11 used).
  * Wistron consolidates Wiwynn; Hon Hai consolidates FII. They are not additive.
* **Procedures.**
  * S1 = log x_{t-1} + median over 5 prior years of the same-calendar-month MoM log change (seasonal).
  * S2 = log x_{t-12} + mean of the last three months' log YoY (persistence).
  * C = (S1 + S2)/2, declared in advance; it had the lowest RMSE for all six companies.
  * Errors: last 60 monthly releases through FIT_END, empirical quantiles.
* **Coverage** (rolling, 60-error window; 44-70 checks):

  | | HonHai | Quanta | Wistron | Wiwynn | Inventec | Gigabyte |
  |---|---|---|---|---|---|---|
  | cov50 | 0.57 | 0.53 | 0.51 | 0.64 | 0.41 | 0.47 |
  | cov90 | 0.87 | 0.89 | 0.80 | 0.91 | 0.91 | 0.86 |

  Wistron's rows carry `undercovered_cov90=0.80`. Wistron (t3 at 1.73x the error sd) and Gigabyte (scale 1.20) also carry
  `interval_sens` (A10, section 3): Wistron P(YoY > 99.9%) t3x1.73: 0.722; Gigabyte P(YoY > 104.9%) scale1.20: 0.440.
* **Current nowcast** (December, NT$bn; YoY point; P(YoY above November's YoY)):

  | company | Dec point | 90% interval | YoY | P(YoY > Nov) |
  |---|---|---|---|---|
  | Hon Hai | 1,267 | 1,020-1,654 | +47% | 0.48 (Nov +49.3%) |
  | Quanta | 434 | 339-572 | +59% | 0.12 (Nov +91.9%) |
  | Wistron | 560 | 441-804 | +119% | 0.75 (Nov +99.9%) |
  | Wiwynn | 187 | 129-276 | +79% | 0.60 (Nov +77.1%) |
  | Inventec | 96.7 | 79-124 | +50% | 0.31 (Nov +63.2%) |
  | Gigabyte | 58.5 | 39-89 | +93% | 0.43 (Nov +104.9%) |

### 2.6 Big-tech capex -- section `supply_capex`, maps to NVDA, AVGO, AMD, ANET, VRT, power names

* **Target.** First-reported quarterly cash purchases of property and equipment from SEC XBRL.
  * Concepts: `PaymentsToAcquirePropertyPlantAndEquipment` (MSFT, GOOGL, META, ORCL) and `PaymentsToAcquireProductiveAssets`
    (AMZN, gross of proceeds).
  * Quarters come from 3-month facts or differences of consecutive cumulative facts.
  * Target quarters: Q4-26 for GOOGL, META and AMZN; FQ2-27 (Oct-Dec) for MSFT; FQ2-27 (Sep-Nov, due 2026-12-14) for ORCL.
* **Procedures.**
  * **G, guide-anchored.** Used where a numeric full-year guide published by the origin pins the target quarter: GOOGL, META,
    AMZN (guide dates 10-28, 10-22, 10-29).
    * Implied Q4 = guide mid - nine-month actual, on the guide's basis, then shifted to the target series. META: minus Q4
      finance-lease principal, assumed equal to Q3's 0.964. AMZN: plus Q4 proceeds and incentives, assumed equal to Q3's 1.381.
    * Errors: log(actual Q4 / implied Q4) for each FY guide restated at the Q3 release. META 2020-2025 comes from 8-K EX-99.1
      outlook sentences and headline capex including finance-lease principal (EDGAR). AMZN 2024-2025 comes from Q3-call "cash
      capex" guides (~$75B, ~$125B; secondary reports) and the FCF table of the 2026-02-05 EX-99.1.
    * **Error location by company (`capex_guide_draws`).** A company with at least two past guide errors is centred on its own
      mean error; the within-company residuals are pooled for the spread (df = n - number of companies = 6, scale x
      sqrt(1 + 1/n_own)). Otherwise the pooled errors are used. META: +0.004 (n_own 6); AMZN: +0.099 (n_own 2; its errors were
      +0.108 and +0.090); GOOGL: pooled +0.028 (n 8, no own history). The AMZN-META difference is t = 2.70 on 6 df.
    * Point = predictive median; the guide-implied value is a separate `guide_implied` benchmark row.
  * **RR, run-rate.** log capex_t = log capex_{t-1} + mean of the last 4 quarterly log growth rates. Each company's own rolling
    RR errors since 2016 (n = 30-43) give the intervals.
    * RR is used for MSFT and ORCL. MSFT's guide is only "over $50B" for FQ2 including finance leases, on a basis not
      reconciled to cash. ORCL's FY27 guide ($90-95B, June 2026, secondary) spans three unreported quarters.
    * The RR point is also written as a `rr_point` benchmark row for the G companies.
* **Selection.** On the same 8 company-years, log RMSE is 0.062 for G vs 0.238 for RR. TSMC shows the same pattern. G coverage:
  only 4 checks, cov50 0.50, cov90 0.75 with the pooled location; cov50 0.25, cov90 0.75 with the company rule (which applied in
  2 of the 4 checks, both META, never AMZN). The company-specific location is therefore untested out of sample for AMZN; it rests
  on the in-sample difference above. G rows carry `undercovered_cov90=0.75`. RR coverage (pooled 160 checks): cov50 0.56,
  cov90 0.93 (by company 0.81-1.00).
* **Stale guide.** Rows whose guide implies a q/q change below -20% carry `stale_guide_risk;do_not_trade;no_score`.
* **Current nowcast** (US$bn):

  | company | quarter | median | 90% interval | guide-implied | RR point | procedure | key probabilities |
  |---|---|---|---|---|---|---|---|
  | GOOGL | Q4 | 69.97 | 62.2-78.8 | 68.05 | 62.14 | G, pooled location | P(> FY-guide-top-implied 73.05) 0.26; P(> mid-implied 68.05) 0.66 |
  | META | Q4 cash | 53.42 | 48.7-58.6 | 53.21 | 39.33 | G, own location | P(> guide-mid-implied 53.21) 0.53 |
  | AMZN | Q4 gross | 54.14 | 49.0-59.8 | 49.19 | 94.11 | G, own location; no_score | P(> Q3 77.26) 0.02 (raw 0.0002) |
  | MSFT | FQ2 | 47.0 (point) | 34.8-67.4 | | | RR | P(> FQ1 39.37) 0.83; P(> 42.6, "over $50B" less 7.4 FL) 0.69 |
  | ORCL | FQ2 | 38.6 (point) | 19.3-83.6 | | | RR | P(> FQ1 28.50) 0.78 |

* **AMZN warning.** Amazon's "approximately $220B" 2026 guide was raised in July and reaffirmed on 2026-10-29. After a US$75.9B
  net Q3, it implies a 37% q/q drop in Q4. In the 8-year guide history the implied Q4 always rose q/q, and AMZN's actual Q4s
  came in +11% (2024) and +9% (2025) above the implied level. The run-rate point (94.1) is far above the guide-anchored
  interval (`rr_guide_conflict`). All AMZN rows are `no_score`; the model's tails do not include the risk that the guide is
  stale.
  * Polymarket's FY ladder (gross purchases, resolved on the 10-K): FY > 170 is decided (nine-month purchases 175.67 already
    exceed it; `decided;no_score`). At 220: 0.98 (raw 0.996) vs 0.92 (midpoint, liquidity about $800). At 200 the book is
    tight but liquidity is about $400 (< $500); at 230 (about 0.2/0.9) and 240 (about 0.3/0.6) the spread is wide: no market
    number for these three (`pm_blank=thin_liq` / `wide_spread`); the 240 last trade (0.26) is kept in `detail` only. The
    first build's 230 gap (0.14 vs 0.585) came mostly from the pooled error location.
* **Resolution.** Each capex row resolves on the purchases-of-P&E line of the cash-flow statement in the company's earnings
  release on exit_day (SEC 8-K exhibit 99.1); the first-reported XBRL value of the same concept is the cross-check, since the
  10-Q/10-K can come weeks later. Rows stop after the earnings date (ORCL from 12-15) even while XBRL lags.

## 3. Out-of-sample coverage summary (central intervals; `supply_validation.json`)

| series / procedure | n checked | cov50 | cov90 |
|---|---|---|---|
| TrendForce next print (historical rule) | 12 | 0.67 | 0.75 |
| TrendForce realized | 9 | 0.44 | 0.56 |
| Fixings | 9 | 0.89 | 0.89 |
| Ornn (unscaled; production widens by 1.20) | 132 | 0.45 | 0.84 |
| Ornn widened by 1.20 (factor fitted on these checks); B200 / B300 / H100 / H200 at 90% | 132 (33 each) | 0.51 | 0.92; 0.79 / 0.88 / 1.00 / 1.00 |
| Silicon Data H100 / B200 / H200 (drift 0) | 114 / 66 / 78 | 0.73 / 0.91 / 0.33 | 1.00 / 1.00 / 0.81 |
| Korea semis 1-10 / 1-20 day | 11 / 10 | 0.45 / 0.50 | 0.91 / 0.80 |
| Korea total 1-10 / 1-20 day | 5 / 4 | 0.40 / 0.75 | 1.00 / 1.00 |
| TSMC December (G) / US$ total (G) | 25 / 25 | 0.44 / 0.44 | 0.80 / 0.92 |
| ODMs (six) | 44-70 each | 0.41-0.64 | 0.80-0.91 |
| Capex RR (pooled; per company 0.81-1.00 at 90%) | 160 | 0.56 | 0.93 |
| Capex G, pooled location / company rule | 4 | 0.50 / 0.25 | 0.75 / 0.75 |

Read with care. The checks come from short samples, and the rental-index pairs overlap, so the effective n is smaller than
shown. Under-coverage at 90% means the intervals are too narrow; the rows built on those procedures carry
`undercovered_cov90` (TrendForce realized, TSMC December, Wistron, capex G, Ornn B200 after widening). Korea semis 1-20 day (0.80) is not flagged because
the production rows condition on the 1-10 day print; the flag will apply once the 1-20 day print is cached.

Interval widening (A10 review; rule R-SUPPLY, written first; checks released through 2025, nested). Two alternatives to the
production rule W0 were tried: W1, a scale calibrated to coverage, and W2, a Student-t with 3 df at the RMSE scale (1.73x the
error sd; a 90% width 1.43x a normal's with the same sd). They qualify for TSMC December (W2: cov90 0.733 to 1.000 on 15
checks), Wistron (W2: 0.788 to 0.923 on 52) and Gigabyte (W1, scale 1.20: 0.827 to 0.885 on 52), and for no other series. None
improves the pinball loss by more than one SE (TSMC W1 is worse), and a variance-matched t3 does not raise coverage (0.733 /
0.750 / 0.769), so W0 stays the model; the qualifying rule's numbers are logged as `interval_sens` flags, drawn from a copy of
the generator so that every production draw is unchanged, and `undercovered_cov90` stays. Binomial tails under 0.9 coverage:
TSMC 11 of 15 (P 0.056), Wistron 41 of 52 (P 0.013), Gigabyte 43 of 52 (P 0.071). TrendForce, Korea, the capex guide and Ornn
B200 cannot be re-chosen this way: too few checks were released through 2025.

Interval rule re-tested (A11, track T1b; checks released through 2025, 13 series, 485 checks). Three split-conformal
rules were tested against W0: CF1 (one factor, may narrow), CF1w (widen only) and CF2 (separate 50% and 90% factors).
All three lift 90% coverage to nominal (0.878 -> 0.90-0.92) but lose on the proper score: pooled normalized five-level
pinball gain -0.0013 to -0.0017, t -2.2 to -2.8 by release month (77 clusters), negative in nearly every year. The PS-7
t3 reference (W2) was also worse (-0.0012, t -1.68). So the intervals stay as they are and the `undercovered_cov90` flags
stay: widening these short-sample intervals buys coverage at a net loss.

## 4. What each series has historically predicted (mapping evidence; facts_supply.md section 6)

| series | moves | evidence (numbers, n) |
|---|---|---|
| TrendForce quarterly forecasts, DRAMeXchange fixings | MU next-quarter guide (FQ2-27 straddles 4Q26/1Q27), SNDK guide, Samsung/SK hynix | First-print miss SD about 18pp (DRAM) / 23pp (NAND), n = 7 quarters; revisions pointed the right way in every big-miss quarter; MU beat its guide midpoint 14/14 quarters (mean +7.8%; facts_events). No published lead-lag study. |
| Korea chip exports | MU (reports first), SK hynix, Samsung | Own computation (n = 5 comparable quarters, heuristic). Micron's FY26 had 53 weeks, so FQ4-26 had 14 weeks (critic P1-9, from the 10-K). Per week, MU q/q revenue growth >= Korea semis q/q growth in 4/5 quarters (FQ4-26: +21.5% per week vs Korea +30.0%; 5/5 unadjusted). Holding the FQ4-26 MU/Korea ratio on a 13-week basis gives MU FQ1-27 about $68.3B (not $73.6B) vs the $61.5B guide; the guide's +13.4% q/q is about +22% per week. The price-only view supports roughly the guide. Use as an upside signal, not a point. |
| TSMC monthly revenue | TSM; NVDA, AVGO, AMD wafer/CoWoS demand | TSMC beat its guide midpoint 7/7 recent quarters (mean +2.4%; facts_supply 3.3). Here: above the top 19/37 quarters 2017-2026. No published correlation with customer revenue (1-2 quarter lead is a heuristic). |
| Taiwan ODM sales | SMCI, DELL, HPE (competing for the same CSP orders), NVDA rack builds | No published correlation found (qualitative). |
| Hyperscaler capex | NVDA, AVGO, AMD, ANET, VRT/ETN, memory | TrendForce: AI-server revenue about 51% (2026) / 63% (2027) of top-9 CSP capex; DRAM+NAND 47% (2026) / 68% (2027) of CSP capex (2026-08-25). |
| GPU rental rates | CRWV, NBIS, ORCL (OCI), NVDA demand signal | Qualitative only (no published lead-lag study). |

None of these links has a quantitative out-of-sample record in public sources. `maps_to` is a routing aid, not a forecast of
the company number.

## 5. Decisions taken on pre-FIT_END evidence (selection log)

Decisions 1-8 were made in the first build. Decisions 9-15 were made on 2026-12-11 after an adversarial review, before any
outcome they forecast was known; the evidence for each is computed in `validate_all`, not typed in.

1. Drift multiplier per family, each its own pre-FIT_END argmin: Ornn 0.5, Silicon Data 0 (2.2). The first build used 0.5 for
   both, chosen on Ornn alone.
2. Ornn level-variance floor = cross-GPU median MLE q: CRPS 0.0588 vs 0.0594, cov90 0.84 vs 0.83.
3. Korea: raw ratio estimators, no working-day adjustment (2.3; mixed evidence).
4. TSMC rule G (2.4).
5. Capex rule G where a guide pins the quarter (2.6).
6. Silicon Data scale: widen-only per GPU instead of the pooled z-RMS (2.2).
7. ODM rule C, declared in advance.
8. TrendForce sign symmetry, declared in advance.
9. TrendForce table and kill events: Jeffreys p0 with forced/historical sensitivity, and the first prints as observed records
   (2.1).
10. Silicon Data variance from intervals of at most 60 days, each series demeaned by its own mean drift (2.2).
11. C10 correlation from Silicon Data itself (0.07, n = 16) instead of Ornn's 0.03.
12. C10 graded on the same-day reading; the other readings are published as alternatives.
13. Capex G: error location by company where it has at least two past errors (2.6).
14. Probabilities of undecided events clipped to [0.02, 0.98]; `do_not_trade`, `decided` and `benchmark_only` rows are also
    `no_score`.
15. Market number (lead decision 2, 2026-12-11): midpoint only with both sides, spread <= 0.10 and liquidity >= $500, from a
    quote fetched before the run and < 6 h old; otherwise blank (reason in `pm_blank`, book in `detail`). Replaces the
    earlier last-trade fallback.
16. Horizons from the base session t0 (lead decision 1: `--origin` is the information date); forecasts past their exit are
    not written; same-day Asian releases are `exit_day_reached;no_score`.
17. USD/TWD from FRED only, carried forward (the Yahoo extension went through a browser-impersonating client).

## 6. Limitations and open issues

* **Thin histories.**
  * TrendForce has 9-12 evaluable quarters, all in one up-cycle, and no analog for an early special release followed by a
    regular table; the table/kill probabilities move by up to 0.2 with the p0 choice (`p0_sens`).
  * Fixings have 12 errors from secondary transcriptions.
  * The capex G procedure has 8 errors from two companies; GOOGL's guide accuracy is assumed equal to the pooled META/AMZN
    errors, and AMZN's own location rests on two errors.
  * Korea: the semis 1-10 day pool has 16 errors. The 2022-08..2025-06 KCS HWP releases were fetched and parsed (A11,
    53 errors) but are not loaded (see 'History extension'); on that longer history those intervals under-cover (cov90
    0.73). Totals rest on 10 errors: the monthly preliminary releases of 2022-09..2025-04 were not fetched.
* **Silicon Data.** Before the 30-day daily table the history rests on dated secondary levels (unverified). H100/B200 intervals
  over-cover before FIT_END (z-RMS 0.39-0.48) and are not narrowed; with k = z-RMS the C10 card reading would be 0.44 instead of
  0.62. C10 also moves with the drift choice (0.62 / 0.76 / 0.81 for multipliers 0 / 0.5 / 1).
* **Ornn vs Polymarket gaps are large** (up to 0.26, model above the market for H100/H200/B200) and may reflect model error:
  drift carry-forward, short history (78 days). The A10 review traced them mostly to the drift slope frozen at FIT_END
  (2.2); every January-average row also lies beyond the validated horizon. None of these is a trading signal until
  scored.
* **Capex.**
  * The AMZN guide anomaly (2.6); all AMZN rows are `no_score`.
  * MSFT's cash-vs-company capex basis is not reconciled (FQ1: 39.37 + 7.4 finance leases = 46.8 vs 45.2 reported).
  * ORCL uses the run-rate with a very wide interval; its FY27 guide is a June-2026 secondary figure. ORCL reports 2026-12-14.
  * The basis shifts (META finance-lease principal, AMZN proceeds) assume Q4 equals Q3.
* **TSMC FX.** FRED only (about a week behind); the rest of the quarter is held at the last FRED rate.
* **Point in time.** Caches keep only the latest vintage of each value and the filters work by date, not time of day, so a
  back-dated run is a replay (`backdated_replay;no_score`, no market values), never a record.
* **Exit-date estimates.** Rows whose exit is an estimate carry `exit_est`; the scorer should use the actual publication
  date and void rows logged after it. Static inputs (TrendForce prints, fixings, MOTIE) change only when the code is edited:
  a new TrendForce print before 2027-01-15 must be added to TF_PRINTS for the table rows to condition on it.
* **Section failures.** A section that fails leaves no rows (its partial rows are removed) and is named in the manifest's
  `errors`; edgerun's run.json records only the part's return code, so check the supply manifest.
* **Not modelled.**
  * HBM prices (no 1Q27 quarterly print found).
  * Hon Hai and ODM consensus (unverified, not used).
  * Street consensus for TSMC December, Korea exports and capex (none found in free sources). The `market` column is
    therefore filled only for Polymarket ladders.
* **Dates.** Release dates marked "est" in `RELEASE` come from past cadence; `exit_day` should be corrected if a release moves.
  The 1-20 Dec KCS print (12-21 KST) must be cached for the Korea rows to update.
