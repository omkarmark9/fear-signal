# Events: outcome ranges for scheduled events inside a hold (ask 3)

Module `research/edge/events.py` (engine `edge-events-1.6`), tests `research/edge/tests_events.py`, validation
`research/edge/results/events_validation.json`. Inputs were compiled 2026-12-10/11 (`knowledge/facts_events.md`, cited
below as "facts"); every estimation sample ends on or before 2026-11-27 (`data.FIT_END`). Prices, consensus and
prediction-market quotes are live conditioning inputs fetched at run time. Section 9 lists what changed in 1.2 after
the review of 2026-12-11, section 10 what changed in 1.3 at the last gate before the record runs, section 11 what
changed in 1.5 under Amendment A10 (the reaction-day scale C1), section 12 what changes in 1.6 under Amendment A11
(the reaction-day scale C3b, C1 in `other`; from the first run after the merge, Monday 2026-12-14 06:35 ET).

```
python -m research.edge.events --origin YYYY-MM-DD --run am|pm --out PATH [--chains RUN_ID] [--refresh] [--budget-s N]
python -m research.edge.events --validate        # writes results/events_validation.json
python -m research.edge.tests_events             # unit tests (16)
```

**Origin and base session.** `--origin` follows edgerun: the run's origin t0 (am: the last session whose close has
happened; pm: today). The base session t_b, whose close starts every window, is t0 itself (`origin_is_base_session`;
pm: `pm_origin_is_today`). An am run may also name the session it runs on while that session's close has not happened
yet (e.g. `--origin 2026-12-11 --run am` the night before: `origin_is_run_day`); t_b is then the session before it.
The manifest records which convention applied.

**Bars.** Closes come from live.py's origin file `data/raw/edge/yahoo_live/daily_<t_b>_<run>.parquet`; an am run
without it falls back to the newest daily file. Every event name must have a close on t_b. A name whose last valid
close is older gets `stale_bars:<date>` on its move rows and a blank model (its spot reference for the chain is then
the chain's own underlying price). The run stops when more than 20% of the event names are stale, and a pm run stops
when live.py's intraday-filled origin file is missing. The manifest records the bars file, whether it is the origin
file, and how many event names have their last close on each date (`bars_last_close_by_date`).

**Outputs and cache.** The run writes the tidy CSV (the edge run-file schema: origin, asof_ny, section, key, event,
horizon_sessions, exit_day, model, market, gap, unit, model_engine, market_method, model_version, flags, maps_to,
note) and `PATH.manifest.json` (inputs and their fetch times, sources, sample sizes, shrink weights, guide inflations,
smile diagnostics per event, timings). Slow fetches are cached per output file under
`data/raw/edge/events/<run id>/` (the output name without `.events.csv`, e.g. `2026-12-10_am` for the record,
`2026-12-10_am_allparts1` for a tagged run) with fetch stamps. A cached item is reused only while it is younger than
8 hours, the directory was made for the same base session (`base_session.txt`) and it was written for the same
output path (`owner.txt`; a directory without one, e.g. one written by 1.2, is fetched again), so a development or
tagged run never feeds the record; `--refresh` ignores the cache. Option chains come from the `--chains` archive
when it holds the needed expiry (the run's declared market input: the evening close snapshot or live.py's chains;
nothing overrides it), else this run's cache (same rules, by the chain's fetch time), else Yahoo (only the one expiry
each event needs, at most ~2 calls/s, 3 tries). Yahoo is called through a plain `requests` session with the research
user agent, never yfinance's default Chrome impersonation; after 3 refused chain fetches in a row the run stops
calling Yahoo (`yahoo_stopped`). A pm run made on its origin day stops fetching chains from Yahoo at 15:08 ET (at
least 60 s after it starts; `--budget-s N` sets any budget), so the combined pm file is not held up; events left
without a chain are flagged `no_chain:chain_skipped_budget`.

## 1. Rows

| section | key | events | unit | market |
|---|---|---|---|---|
| events.list | NAME:report-date | `scheduled` (one per event, flags carry date status) | level | none |
| events.move | NAME:report-date | `R_q05..R_q95` of S_T/S_0 - 1 over W; `E_absR`; `straddle_move`; `E_abs_event_day`; `shrink_w`; `ess` | return / level | `rn_smile:<expiry>` (valid density, inside the quoted strikes only), `straddle:<expiry>` |
| events.beat | NAME:report-date | `eps_beat_consensus` (the primary EPS row), `eps_gt_<line>`, `eps_beat_whisper`, `rev_beat_consensus`, `rev_gt_<X>B` | prob | `polymarket:<event>/Yes`, `kalshi:<ticker>` (usable two-sided quote only) |
| events.mu | MU:2026-12-17 | FQ1 revenue/EPS rows, FQ2 guide thresholds and predictive quantiles, `fq2_no_kill` (kill test), `dec18_buy_rule` (buy rule) | prob / usd_bn / pct | Polymarket EPS line |
| events.tgtx | TGTX:2027-01-12 | `q4_us_briumvi_gt_265M`, `q4_us_briumvi_q05..q95`, `topline_by_prelim`, `jan_trigger` | prob / usd_m | none |
| events.reg | TGTX:... | `topline_by_window_end`, `fda_action_dated_in_window` | prob | none |

Every row meant to be scored states its resolution in `note` after `resolves: `: the named public source, the series,
the comparison, the threshold and the tie / rounding rule; its `exit_day` is the resolution date. Contract rows resolve
per the Kalshi / Polymarket contract's own rules (market id named). Probabilities of undecided events are published in
[0.02, 0.98]; a clipped row keeps its raw value in `p_clipped_raw=`. A row that is not a forecast to score carries
`no_score` and `no_score_reason=` (and `NOT SCORED: ...` in its note):

| reason | rows |
|---|---|
| `no_model_value` | n/a rows (`whisper_unavailable`, `readout_leg_na`, `dec18_buy_rule` without a whisper, `fda_action_dated_in_window`), the `events.list` rows, `stale_bars` move rows |
| `model_parameter` | `shrink_w`, `ess` |
| `diagnostic` | `E_abs_event_day` (no market counterpart; its reaction session is mostly estimated) |
| `report_date_not_confirmed` | beat, MU and TGTX rows on a report date flagged `date_estimated` or `date_unconfirmed` (exit_day is then not the resolution date); a later run with a confirmed date logs the scored row |
| `threshold_not_fixed` | `rev_beat_consensus` when no consensus was fetched at the run (with one, the threshold is fixed in the row) |
| `secondary_duplicate` | MU `fq1_eps_gt_rh_est_*` (same event as `eps_beat_consensus`) |
| `undated_assumption` | TGTX `topline_by_prelim` |

The move rows (`R_q*`, `E_absR`, `straddle_move`) resolve on R = official close on exit_day / official close on t_b
- 1 (split-adjusted, dividends excluded), so they are scored even when the report date is estimated: the window is
fixed by the expiry. `straddle_move` carries the same model value as `E_absR` (`same_model_as:E_absR`): one model
forecast with two market references. A market column is blank, with a flag, when there is no usable price
(`market_unavailable:<reason>` when no chain or smile was built).

The window W of a move row runs from the close of the base session t_b to the close of the first listed expiry
on/after the reaction session. `horizon_sessions` is always derived from `exit_day` (NYSE sessions after t_b through
it), so the two columns agree on every row. The quantile, `E_absR` and `straddle_move` rows end at the expiry;
`E_abs_event_day`, `shrink_w` and `ess` at the reaction session; the beat, MU and TGTX rows at the report date, when
the outcome is published.

## 2. Event list

Names: `livedata.universe()` (134) plus TGTX. Next report per name from `live.calendar_live` (Robinhood
point-in-time snapshots, Nasdaq calendar, `estimate_next_report`), i.e. the same dates as the exit rows; its
`date_estimated` / `date_unconfirmed` flags are carried. An event is in the window when its report date lies in
[first open day, end of the hold], the hold ending 45 sessions after its first session (am: the session after t_b; pm:
t_b). The first open day is the first date whose report can still be ahead of the run (Amendment A9): an am run is
made after t_b has closed, so a report dated t_b is already out and the window starts the session after t_b; a pm run
keeps an after-close or untimed report dated t_b and drops one released before t_b's open. The am run (made at
06:35 after t_b's close) also leaves out a pre-market report dated the first open day, which is often out before
06:35; the previous session's pm run logged it before the release. An estimated date that `estimate_next_report`
floored onto a day with no session between t_b and the first open day stays in the window. TGTX's prelim and the
listed company items follow the same rule. TGTX's daily bars are downloaded by live.py with the names (for the move
model and the scorer); TGTX is not an exit row.
Reaction session: `live.reaction_session_of` (pm report -> next session, am -> same session). For an estimated date the
expiry is chosen on/after the reaction to (date + 7 days) (flag `w_uses_likely_date+7d`), so a late report stays
inside W. TGTX's January preliminary revenue announcement is added from TG's pattern (2024-01-10 am, 2025-01-13 pm,
2026-01-13 pm, J.P. Morgan conference week; facts 2.4): expected 2027-01-12 after the close, flags
`date_estimated;jpm_week_pattern`. Dated non-earnings items (TSMC December sales ~2027-01-08) are listed, not modelled.

## 3. Move distribution over W

### Model (P)

1. Reactions. Every past report 2021-12..2026-11-27 (Robinhood calendar + snapshots, TGTX's own press-release list)
   gives the reaction-session log return r. Untimed reports are dropped.
2. Scale. sd63 and sd252 are trailing ex-event daily sds (63 sessions, >= 40 obs; 252 sessions, >= 150 obs) ending
   the session before the reaction. From 1.6 (A11) the scale is C3b: C1's form on idiosyncratic sds,
   s = sdi252^g1 (sdi63/sdi252)^g2, z = r/s, where sdi252 and sdi63 are the sds of the residuals of the name's
   ex-event daily log return on SPY's and SMH's (OLS with intercept over the trailing 252 sessions, >= 150 joint
   observations, ddof 1; sdi63 = the sd over the trailing 63 sessions, >= 40, of the residuals with those 252-session
   betas), ending the session before the reaction; (g1, g2) from the pooled OLS of log(|r| + 1e-4) on (1, log sdi252,
   log(sdi63/sdi252)) over the universe's reactions through FIT_END, each clipped to [0, 1]: g1 = 0.546, g2 = 0.327.
   Where either idiosyncratic sd is missing or non-positive the reaction (or the live event) uses its TOTAL sds with
   the same g1, g2, never a mix (46 of the 2,548 fit reactions; note `idio_fallback` on a live row). When SPY's or
   SMH's last bar is before the base session, the base session has no factor return and is left out of every
   window (the idiosyncratic sds are computed without it) and every move row carries `idio_stale:<factor>:<date>`.
   The manifest records `reaction_scale_c3b` (g1, g2, fit and fallback counts, idio_stale, event names on the
   fallback) and `reaction_scale_c1_challenger`.
   The 1.5 scale (C1, A10): s = sd252^g1 (sd63/sd252)^g2 on the total sds, (g1, g2) by the same pooled OLS:
   g1 = 0.597, g2 = 0.296 (the constant is absorbed by the KDEs). C1 is computed with its own mixture and the same
   draws and logged in `other` (`other_name` C1) on R_q05..R_q95, E_absR and straddle_move, so `other` is what the
   1.5 code would have published as the model; scorex scores it beside the model (informational).
   Reaction sizes grow with a name's long-run vol less than one for one: on 2022-2025 reactions the pooled
   coefficient on log sd252 is 0.615 (n 2,013, name-clustered bootstrap SE 0.078; simple slope 0.599; by year
   0.647 / 0.779 / 0.693 / 0.596; between names 0.640, within names 0.080), so an elasticity of 1 is rejected in
   every year. The 1.4 scale (P0) fixed that elasticity at 1: s = sd252^(1-beta) sd63^beta, with beta = 0.284 from
   the within-name OLS of log|r| - log sd252 on log(sd63/sd252) (fit sample; 0.19-0.44 across the monthly folds).
   In 1.5 P0 was logged in `other` (`other_name` P0_scale_1.4); from 1.6 it is no longer computed or logged.
   Section 6 has the rules and the evidence for C1 and C3b.
3. Shrinkage. Predictive of z for a name with n past reactions:
   `f(z) = w f_own(z) + (1 - w) f_pool(z)`, `w = n/(n + k0)`, k0 = 60, both variance-preserving Gaussian KDEs (Jones
   smoothed bootstrap, Silverman bandwidth; the pool is the universe's 2,548 reactions). Effective sample size
   ESS = n + k0 (row `ess`), weight w (row `shrink_w`). k0 is an empirical-Bayes prior strength chosen by the
   predictive log score (section 6): with at most 20 own reactions (5 years) w <= 0.25 (mean 0.173 over the test
   reactions). The DerSimonian-Laird random-effects weight on the log second moment (tau^2 = 0.36, kurtosis 3.2,
   k0_DL = 6.1, w = 0.77 at n = 20; mean 0.743 over the test reactions) is reported for reference only: it scored
   worse out of sample than the pool alone. Its in-sample k0 is biased low because the delta-method variance
   (kappa - 1)/n understates Var(log mean z^2) at small n (unit test `test_shrinkage`).
4. Window. log(S_T/S_0) = s_now z + sum_j (sig_j e_j) - C + (r_f + 5%) (nW - 1)/252, nW = sessions after t_b through
   the expiry, where
   - s_now = the reaction scale of item 2 (C3b; C1 for `other`) at the base session;
   - e_j are i.i.d. bootstrap draws of demeaned standardized non-event returns e = r_t/sd63_{t-1} (the name's own
     2022+ days when it has >= 250, else the universe+TGTX pool; ETFs and ^VIX excluded);
   - sig_j^2 = sd252^2 + phi^j (sd63^2 - sd252^2), phi = a + g/2 + b = 0.985 from the production GJR fit
     (`results/prod_gjr.json`, 2022-01-03..2026-11-27): the forecast variance reverts at the GJR persistence;
   - C = sum_j K(sig_j), K(s) = log E exp(s e) (4th-order cumulant expansion), so the non-event days have
     E exp(.) = exp((r_f + 5%)(nW - 1)/252) (T-bill DTB3 + a 5% equity premium);
   - the event-day draw keeps the empirical location of the reaction predictive, which is what the walk-forward
     scores (section 6). The first version instead forced E[S_T/S_0] = exp(drift nW/252) for the whole window; with a
     fat right tail that pulled the median down by ~2-3 pp; it scored below this version (section 6).
   20,000 draws; quantiles of S_T/S_0 - 1, E|R| and the event-day E|r| are reported.
5. Validated horizon. The window check (section 6) covers windows of up to 49 sessions (median 21). A longer W gets
   `beyond_validated_horizon:nW=<n>`; its numbers are dominated by the non-event part, which is validated only to
   that length.
6. TGTX. The subcutaneous phase-3 topline is not in the model. Under the uniform-timing assumption (section 5) it
   lands inside the Jan-15 window with probability 0.29, and the market prices that jump; TGTX's move rows carry
   `readout_not_modelled`, so their model-vs-market gap is not like-for-like.

### Market (Q)

1. Chain: the first listed expiry on/after the reaction session; `chains.build_expiry` cleaning, parity forward F and
   discount D; S0 = D F (parity spot).
2. Smile: raw SVI w(k) = a + b(rho (k - m) + sqrt((k - m)^2 + sigma^2)) fitted to total variance w = sigma_imp^2 T by
   weighted least squares (weights from half-spread / vega plus a 0.5% vol floor), |rho| < 0.999, a penalty for
   negative minimum variance, multi-start. The wing slopes are capped hard at b(1 + |rho|) <= 1.9: the optimizer
   works on s = b(1 + |rho|) in [0, 1.9]. Lee's moment bound is 2, and fits that sat on it put mass at S -> 0 with
   g(k) < 0 in the left wing (the 1.1 failure, section 9). Butterfly arbitrage (Gatheral's g(k) < 0) on the quoted
   strike range is penalized (weight 30) in a second stage, run only when the unpenalized multi-start fit has it,
   starting from that fit and the standard starts; a fit that is already arbitrage-free on the quoted range is kept.
3. Gate. A smile is `valid` when the chain is live (at least half of the OTM strikes within 25% of spot carry a
   bid, else `chain_quotes_zeroed:<share>`: Yahoo blanks bids and asks overnight and leaves a few stale far-OTM
   quotes), two-sided around the money (a parity forward, not `forward_from_rate`, and at least 2 OTM puts in
   [-h, 0) and 2 OTM calls in [0, h] of k, h = max(ATM sd, 2.5 strike steps), else `chain_not_two_sided:...`), it
   has >= 5 quotes in |k| <= 2.5 sigma_atm sqrt(T), central IV RMSE <= 0.10 and standardized residual RMS <= 3
   (else `smile_poor`), and at most 0.5% negative risk-neutral mass inside the quoted strikes (else
   `rn_neg_density`). An invalid smile leaves the market quantiles and E|R| blank. E|R| is also blank when K = base
   close lies outside the quoted strikes (`atm_outside_quotes`). The straddle, a quoted price rather than a fit, is
   kept for a smile that fails only the fit or density gates, but not for a blanked or one-sided chain.
4. Risk-neutral CDF from digital prices (Breeden-Litzenberger in closed form for SVI):
   Q(S_T <= K) = N(-d2) + phi(d2) w'(k) / (2 sqrt(w)), d2 = -k/sqrt(w) - sqrt(w)/2, k = log(K/F), evaluated on the
   quoted range only (monotone rearrangement inside it). A quantile below Q(lowest strike) or above Q(highest strike)
   would come from the extrapolated wings and is not published (flag `q_outside_quotes:05,95`; methods B6).
   Returns are measured from the base session's close B (the model's and the outcome's basis): R_q = F exp(k_q)/B
   - 1, an exact change of basis of the price quantile (with B = S0 = D F only for a name without a base close);
   E_Q|R| = (C + P at K = B)/(D B) from the fitted smile. When |S0/B - 1| > 3% (`spot_mismatch`: stale quotes, or a
   move the chain has not seen) neither the RN numbers nor the straddle are published (Amendment A9; before it the
   flag alone fired, e.g. TSEM and SDGR on 2026-12-10). Within the gate a parity offset still shifts the market
   quantiles (the absolute frame above; the exits use sticky moneyness instead, A9).
   `rn_tail_mass`, `rn_cdf_rearranged` (on a +-10 ATM-sd grid, i.e. the extrapolated wings) and `svi_butterfly`
   (g < -0.001 somewhere on the quoted range) stay as diagnostics; the gate is the negative mass itself. The manifest
   gives, per event, the wing slope, g_min, the negative mass inside the quotes, Q below the lowest and above the
   highest strike, and `valid`.
5. Straddle move = (call mid + put mid at the listed strike nearest S0 with both sides quoted)/S0, same expiry,
   published only when that strike is within max(2.5%, half the local strike spacing) of S0 (else
   `straddle_strike_far:<gap>`).

Unit tests recover the quantiles of a flat lognormal smile and of a skewed SVI smile (inside the quotes), match the
closed-form digital to a finite difference of put prices and reproduce E|R| of the lognormal. Near Lee's bound, data
that want a slope of ~3 are fitted at <= 1.9, a short-dated smile whose true slope is 1.98 (32% of its mass below the
grid) is declared invalid with nothing published outside the quotes, and a steep arbitrage-free smile (slope 1.62)
is fitted and published correctly.

## 4. Beat probabilities

* EPS vs consensus (`eps_beat_consensus`, the primary EPS row): beta-binomial empirical Bayes on the Robinhood EPS
  history (2,474 reports through 2026-11-27, universe beat rate 83.5%): (alpha, beta) = (3.46, 0.72) maximize the
  marginal likelihood; forecast = posterior mean (alpha + k)/(alpha + beta + n) of the name's k beats in n reports.
* A numeric line (Polymarket "beat quarterly earnings" line, whisper): relative surprise S = (actual - estimate)/|estimate|
  from a mixture of the name's KDE (weight n/(n + alpha + beta)) and the universe KDE, rescaled so P(S > 0) equals the
  beta-binomial posterior. The line is measured from the Robinhood estimate, the provider the surprise history is
  measured against (flag `consensus_rh`; Yahoo only when Robinhood has none, `consensus_yahoo_fallback`), and
  `consensus_provider_gap:+x.xxx` is set when Yahoo's average differs by more than 2%. The name's own surprises are
  clipped at Tukey's fences (Q1 - 1.5 IQR, Q3 + 1.5 IQR) so that a one-off item (ORCL FQ2-26: +51% on the Ampere
  gain) does not set the tail of the next report.
* Prediction-market prices: the market column is the bid/ask mid only when both sides are quoted, the spread is at
  most 0.10 and, where Polymarket reports it, liquidity is at least $500; otherwise it is blank with
  `market_one_sided`, `market_wide_spread:<x>` or `market_thin`. The last trade is never used as a price (it is kept
  in the note).
* Revenue vs consensus: no revenue-surprise history in the data, so a Beta prior with mean 0.835 x 77/82 = 0.784 (the
  universe EPS-beat rate times FactSet's S&P 500 revenue/EPS beat-rate ratio, facts 4.1) and strength 10. ORCL adds
  3 beats in its last 5 reports: FQ1-26 $14.93B, a miss by ~$117M (seekingalpha.com/pr/20227035); FQ2-26 $16.06B, a
  miss against LSEG's $16.21B (Reuters via finance.yahoo.com and rte.ie, 2025-12-11; Oracle's release on
  investor.oracle.com); FQ3-26 and FQ4-26 beats per web summaries (consensus source not found, UNVERIFIED); FQ1-27
  $19.35B vs $19.13B (facts 3.2). Flag `name_history_unverified`, and `low_confidence` on every revenue row resting on
  fewer than 8 own reports. Kalshi revenue ladders: S = actual/consensus - 1 ~ N(mu, sd) with P(S > 0) = the
  revenue-beat probability and sd = the company's guide half-range relative to its midpoint where known (ORCL 1.5%:
  guide +30-34% y/y on $16.058B, facts 3.2), else 3% (flagged).
* Whisper: Earnings Whispers is read only within 5 sessions of the report and only when the page shows this report
  and no actual yet; otherwise the row has a blank model and the flag `whisper_unavailable`.

## 5. Owner thresholds

### Micron FQ1-27 report, 2026-12-17 after the close (facts section 1)

Two separate rules are tracked: the Dec-18 buy rule needs the FQ2 revenue guide
midpoint > $61.5B AND non-GAAP EPS above the whisper; the kill test fails when the FQ2
revenue guide midpoint is <= $61.5B OR the non-GAAP gross-margin guide is < 86.25%. The GM threshold belongs to the
kill test only.

* FQ1 revenue vs its own guide ($61.5B +/- $1.5B, 8-K ex99.1 2026-09-30): two-part predictive from 14 quarters of
  actual/guide-midpoint (FQ3-23..FQ4-26, 14 of 14 at or above the midpoint): P(beat) = (k + 1)/(n + 2) = 15/16;
  beat size from a boundary-reflected KDE of log(1 + b), widened x1.25 (below); a miss is U[-2.4%, 0) (the guide
  half-range). Rows: P(revenue > consensus), P(revenue > $61.5B), revenue q05..q95.
* FQ1 non-GAAP EPS vs the Polymarket line: same idea on EPS beats measured in guide half-ranges. The row
  `fq1_eps_gt_rh_est_<x>` resolves like `eps_beat_consensus` (EPS > the Robinhood estimate); it is a guide-history
  cross-check flagged `secondary_cross_check`, and its note gives the gap to the primary row.
* FQ2 revenue guide midpoint: ln(guide/prior consensus) from MU's 10 documented guides 2024-03..2026-09 (LSEG via
  Reuters/CNBC/Bloomberg; one approximated), t predictive with n - 1 = 9 dof, mean +0.093, sd 0.130 (x sqrt(1 + 1/n)),
  scale widened x1.25, applied to the live FQ2 consensus (Yahoo +1q). Row `fq2_rev_guide_mid_gt_61.5B` is a leg of
  both rules (`owner_buy_rule_leg;owner_kill_test_leg`).
* FQ2 non-GAAP gross-margin guide: delta ln(1 - GM_guide) = a + b g + e with g = sequential log growth of the revenue
  guide, OLS on 14 transitions (a = +0.018, b = -0.865, s = 0.072, 12 dof), Bayesian predictive (parameter uncertainty
  included) widened x1.5, drawn jointly with the revenue-guide draws, rounded to Micron's 0.25 pp steps. Row
  `fq2_gm_guide_mid_ge_86.25` is a kill-test leg only.
* `fq2_no_kill` = P(revenue guide > $61.5B and GM guide >= 86.25%): the kill test passes (flag `owner_kill_test`).
  It is not the buy rule.
* `dec18_buy_rule` = P(revenue guide > $61.5B and EPS > whisper) (flag `owner_buy_rule`). Until a whisper is published
  the row is n/a (`whisper_unavailable`, never estimated; critic.md) and its note gives the upper bound, the revenue
  leg. With a whisper it is the product of the two legs, flagged `assumes_independence`, with the Frechet bounds in
  the note.
* Widening. The three guide predictives under-covered in real time (section 6): each scale is multiplied by the
  smallest factor on (1, 1.25, 1.5, 1.75, 2, 2.5, 3) whose real-time 90% coverage reaches 0.85. The widening does not
  change the two-part P(beat) = 15/16.
* Not in the model: management's statement that the FQ1 margin is a floor for FY27, Korea-export and contract-price
  evidence (facts 1.2-1.3); they point the same way as the model (upward), so the model is if anything conservative.

### TG Therapeutics Q4-2026 U.S. BRIUMVI net revenue > $265M (facts section 2)

* Implied Q4 midpoint = FY guide midpoint $917.5M - 9-month actual $655.1M = $262.4M (Q3-26 8-K, 2026-11-09).
* Two-part predictive from TG's actual vs its own target midpoint (Q4-24 +7.8%, Q4-25 +5.2%, Q1-26 +3.9% [target
  wording UNVERIFIED], Q2-26 +3.5%): P(beat) = 5/6, beat size KDE, miss U[-3%, 0).
* Resolution: the U.S. BRIUMVI net product revenue as printed in the first release (January preliminary PR/8-K,
  expected ~2027-01-12 after the close; else the Q4 release ~late February). Yes only if the printed figure is above
  $265.0M; "~$265M", "approximately $265M" or $265.0M resolve No (ties = No); a printed range resolves on its lower
  end. Prelims print whole $M (2026: "~$182M" against a final $182.7M, facts 2.4), so the row is P(value >= $265.5M);
  P(> $265.0M) is in the note. The move rows of `TGTX:2027-01-12` compare the window to the first expiry after the
  prelim reaction session with the risk-neutral distribution of that expiry.
* The owner's January trigger (framework.md) is Q4 U.S. BRIUMVI > $265M AND a positive subcutaneous phase-3 readout
  (PK non-inferiority, q8w/q12w vs IV) by the January release. There is no sourced base rate for a positive readout,
  so `jan_trigger` is n/a (`readout_leg_na`); its note gives the upper bound min(P(Q4 > $265M), P(topline by the
  prelim)). `topline_by_prelim` is P(topline announced by the prelim date) under a uniform date on
  2026-12-15..2027-03-31 (the company guides "year-end 2026 / first quarter 2027"; flags
  `undated;assumption_uniform_timing`).
* Regulatory: no FDA action date falls in the window. The single-infusion (ENHANCE) sBLA was accepted with a PDUFA
  goal date of 2027-07-10 (TG press release 2026-11-24, via finviz.com/news/426688 and neurologylive.com; also in
  framework.md), outside the window. facts_events.md (2.3) says no PDUFA date was disclosed; it cites the Q3-26 release
  of 2026-11-09, which predates the acceptance. The phase-3 topline also gets P(by the window end) under the same
  uniform-timing assumption.

## 6. Validation (`results/events_validation.json`)

Walk-forward, 2024-01-01..2026-11-27: monthly refits on reactions strictly before each month (beta, pools, weights),
1,576 test reactions of 135 names. The selection rules use 2024-2025 only and 2026 is meant as the confirmation
sample, but it is not a clean holdout: `--validate` prints 2024-25 and 2026 in one pass, and the variants were added
while its output was being read. The reaction-model candidates (DL weight, scale-only, pool, own, the k0 grid) were
scored together; the window variant `norm` was the first version, and `comp` and `unit` were added after its output
had been seen (`design_order` in the JSON). The forward record (live rows scored after the fact) is the clean test.
Clustered SEs group by reaction date.

Reaction-day predictive (density of the reaction log return):

| model | mean log score | cov 90 | cov 50 | 2026 log score |
|---|---|---|---|---|
| k0 = 60 mixture (live) | 0.695 | 0.906 | 0.487 | 0.677 |
| pool only | 0.682 | 0.898 | 0.496 | 0.665 |
| DL weight (in-sample EB) | 0.632 | 0.851 | 0.449 | 0.650 |
| own name only | -0.931 | 0.805 | 0.430 | -0.204 |
| baseline: normal, sd = name's mean abs move x sqrt(pi/2) | 0.608 | 0.837 | 0.454 | 0.568 |

k60 minus baseline: +0.087 per event (t = 2.6); in 2026 +0.109 (t = 2.3); k60 minus pool in 2026 +0.012 (t = 2.2).
The k0 grid (5, 20, 60, 200, 1000) peaked at 60 on 2024-25 (0.7043; 20: 0.7026) and again on 2026. PIT histogram
(deciles) of k60: 170 187 183 168 147 142 147 132 136 164: slightly too many low PITs, i.e. reactions were somewhat
more negative than predicted; coverage holds in calm, mid and stressed sd63/sd252 terciles (0.90, 0.90, 0.92).
The scale-only model (M2: pooled shape times an EB scale) lost to the baseline (-0.25, t = -2.2) and was dropped.
(The table above is the 1.4 scale, P0; `--validate` has not been rerun under C1.)

Reaction-day scale C1 (A10; `results/events_scale_c1.txt`, `research/edge/evalscale_c1.py`, closes through
2025-12-31, monthly refits on reactions before each test month). The rule, `results/rule_c1_written_first.md`, was
written before C1 was scored: C1 replaces P0 only if its reaction-day log score beats P0's by more than 2 SE
clustered by date on 2024-25, with the same sign in each year, and its window log score is not worse by more than
1 SE. On 1,055 reactions (280 dates) P0 scores 0.7043 (the k0 = 60 value on 2024-25 above) and C1 0.7261: +0.0218
nats, t 2.81 by date (the rule's unit), 2.60 by ISO week (A8's cluster), 1.81 by month; 2024 +0.0151 (t 1.11),
2025 +0.0280 (t 3.60). The window check (3,157 windows) swings between -0.0013 and +0.0037 with the Monte Carlo
seeds and the pool's row order, and passes under all three replications (floored at -10 nats: +0.0078 and
+0.0080 under evalscale_c1's seeds A and B; +0.0080 and +0.0073 in EV-M2's replication). Both parts pass, so C1 is
production from 1.5. The rule fits C1 on reactions "(2022+)"; the evaluation and production (`events.fit_move`)
use every reaction in the history, which starts 2021-12-02 (19 universe reactions before 2022), as the review's
descriptive sample did. With the literal 2022+ sample the verdict is the same (part 1 +0.0218, t 3.03 by date,
2.82 by week, 1.99 by month; 2024 +0.0163, 2025 +0.0269; part 2 +0.0014 and -0.0017 under seeds A and B), and
production would have g1 0.605, g2 0.305 instead of 0.597, 0.296 (A10 fixer; `events_scale_c1.txt` prints both).
Caveats:
- The candidate was motivated by the 2024-25 calibration it was scored on (P0's E|r| was 1.36x realized in the
  high-scale tercile), so t 2.81 overstates the out-of-sample evidence.
- The gain sits mostly in names with 7 or fewer own reactions (n 84: +0.1153, t 3.80; E|r| 1.85x realized under
  P0, 1.27x under C1). With 8 or more it is +0.0137 (t 1.74 by date, 1.70 by week, 1.19 by month). In the
  2026-12-10_am run 2 of the 95 events with a straddle had 7 or fewer, so the near-dated changes C1 makes there
  (MU E|R| 19.70% to 16.79%, straddle 13.49%; ORCL 16.44% to 14.48%, straddle 15.84%) rest mainly on the
  elasticity evidence above, not on a significant score gain for long-history names.
- C1 does not settle how reactions scale with a name's vol relative to its own history: it implies a slope of 0.640
  (P0 0.913), against 0.185 realized on 1,241 reactions in 2023-25 (SE 0.119 clustered by name, 0.151 by month:
  t 1.2, about 3 SE below C1), 0.679 in 2023-24 and 0.165 in 2025. With SPY's sd63/sd252 above 1.2 the within-name
  slope was -0.294 (n 151), against +0.323 (n 1,090) otherwise, so the 2023-24 versus 2025 split is partly a
  market-regime split.
- In 2024-25, with SPY's sd63/sd252 above 1.2 (it is 1.35 now), the reaction-day E|r| was 1.47x realized under P0
  and 1.30x under C1, over 7 months, mostly 2025 and about two episodes. A market-wide vol term (C3) would be a
  further challenger with its own rule, written first.
- The window log score is noisy across Monte Carlo seeds (by about 0.013 in the mean; nine windows differ by more
  than 2 nats), the same order as comp minus baseline below (+0.011). A11 replaces that KDE by an exact conditional
  density (next paragraph).

Reaction-day scale C3b (A11; track T2, research/edge/results/a11/, the walk-forward of `evalscale_c1` with closes
through 2025-12-31, test reactions 2024-01..2025-12, K = 16,000 non-event draws per window). Under T2's rule, written
before the candidates were scored, C3b replaces C1: reaction-day log score +0.0161 nats per reaction over C1, t 3.34
clustered by date and 3.08 by ISO week (the rule requires both >= 2), 2.39 by month (reported, not decisive); 2024
+0.0290, 2025 +0.0040 (t 0.59 by ISO week); window log score +0.0069, t 2.90 by ISO week (the window score now exact conditional on the non-event draws,
the EV-M2 fix below). Caveats:
- The gain sits mainly in 2024; 2025 alone is not distinguishable from zero, and 2025's positive sign comes from about
  23 SMH constituents (non-members -0.0024); the top 10 tickers carry 63% of the gain (the verifier's checks).
- SMH holds several universe names (e.g. NVDA, AVGO, AMD, MU): their residual to SMH removes part of their own
  variance, so their idiosyncratic sd is lower partly by construction (the walk-forward includes them, so the gain
  reflects it, but a heavily weighted constituent's scale depends on its SMH weight).
- The candidates were motivated by EV-M1 / EV-M2 on the same 2024-25 data; three were tested (C3a, a market-wide vol
  term; C3b; C3c, C3a's term also on the non-event days) and the rule has no multiplicity correction. C3a and C3c
  were rejected. The forward record, C3b in `model` against C1 in `other`, is the clean test.
- EV-M2 fix (validation code only; forecast rows unaffected): `validate()` and `evalscale_c1.py` score windows with
  `window_logdensity_rb`, p(x) = mean_k f((x - d - y_k)/s_ev)/s_ev over the non-event draws y = x_non - comp (the
  same draws for every variant and scale: common random numbers), f the reaction mixture's density on ZPred.GRID
  (exact beyond |z| > 15.9), the PIT from the same call; coverage and the median still come from the draws'
  quantiles. `results/events_scale_c1.txt` and `results/events_validation.json` were written before the fix and
  have not been regenerated.

Full window (event day + non-event days, the live machinery with inputs as of the origin; origins 5, 20 and 45
sessions before each reaction, window end = Friday of the reaction week as a weekly-expiry proxy, so nW <= 49 with
median 21; 4,720 windows):

| variant | log score 2024-25 | log score 2026 | cov 90 | cov 50 | mean PIT |
|---|---|---|---|---|---|
| comp (live) | 0.253 | -0.013 | 0.882 | 0.498 | 0.523 |
| norm (first version) | 0.234 | -0.016 | 0.879 | 0.496 | 0.548 |
| unit-variance non-event pool | 0.252 | -0.022 | 0.875 | 0.486 | 0.521 |
| normal baseline | 0.248 | -0.036 | 0.863 | 0.490 | 0.530 |

comp minus norm +0.013 (t = 4.7); comp minus baseline +0.011 (t = 1.2, not significant); unit minus comp -0.004
(t = -2.0). Coverage by origin: 5 sessions 0.888/0.493, 20 sessions 0.868/0.489, 45 sessions 0.889/0.513 (90/50).
The top PIT decile is over-full (599 of 4,720 vs 472 expected): in 2024-25 realized windows exceeded the model's 90th
percentile too often (the AI rally); in 2026 the mean PIT is 0.50. The window check uses the production GJR
persistence fitted through 2026-11-27 (in sample for the check) and, for origins before the month start, reaction
pools that include a few reactions after the origin; both effects are small.

Calibration by year (`calibration_by_year`). The pooled coverage averages years that miss in opposite directions:

| year | reactions | reaction day cov 90 / cov 50 (k60) | windows | window cov 90 / cov 50 (comp) |
|---|---|---|---|---|
| 2024 | 510 | 0.851 / 0.363 | 1,526 | 0.843 / 0.455 |
| 2025 | 545 | 0.949 / 0.565 | 1,631 | 0.934 / 0.545 |
| 2026 | 521 | 0.916 / 0.528 | 1,563 | 0.866 / 0.491 |

In 2024 the reaction-day bands were too narrow (the 50% band covered 0.363, about 6 binomial sds low before
clustering by date); in 2025 they were too wide. In 2026 the reaction day is close to nominal, but the full window's
90% band covered only 0.866.

Guide models (MU, TGTX):

* Real time (`mu_guide_realtime`): each guide predicted only from the guides before it (>= 3 observations; 4 for the
  regression). Unwidened 90% coverage: MU ln(guide/consensus) 5/7 (misses 2025-12-17, +0.275, and 2026-03-18,
  +0.321), FQ revenue vs own guide 9/11, GM-guide regression 7/10. The live rows widen each scale by the smallest grid
  factor that reaches 0.85: ln(guide/consensus) x1.25 (6/7 = 0.857), FQ revenue x1.25 (10/11 = 0.909), GM x1.5
  (9/10 = 0.90). The factor is chosen on the same errors it is judged on, so the widened coverage is a calibration,
  not a test, and with 7-11 points per model it is coarse.

  | model | n real time | cov 90 unwidened | factor | cov 90 widened | cov 50 unwidened -> widened |
  |---|---|---|---|---|---|
  | MU ln(guide/consensus), t | 7 | 0.714 | 1.25 | 0.857 | 0.571 -> 0.714 |
  | MU FQ revenue vs own guide, two-part | 11 | 0.818 | 1.25 | 0.909 | 0.364 -> 0.455 |
  | MU GM-guide regression | 10 | 0.700 | 1.5 | 0.900 | 0.500 -> 0.600 |

* Leave-one-out, in-sample (each guide predicted from all the others, later ones included, so it overstates
  real-time accuracy; kept for reference): MU ln(guide/consensus) 8/10 in the 90% band, 6/10 in the 50% band; FQ
  revenue vs own guide 13/14 and 7/14; GM regression 13/14 and 7/14, sign of the change right 13/14; TGTX beat vs
  target 3/4 (with n = 4 this says little; P(> $265M) rests on the Laplace rule).
* TGTX reaction days (n = 15, k60, walk-forward): 90% band covers 14/15, log score +0.18 above the baseline.

Model vs market. No historical option chains are stored, so the model-vs-market comparison of move distributions
starts with the first live run (2026-12-11); it cannot be back-tested here. Base rates for what to expect (facts 4.3):
the implied earnings move exceeds the realized move in about 55-67% of events (IVolatility: 59.5% of 9,651 S&P 500
events; FlashAlpha: 67% of 70), the mean is roughly fair because of fat tails, long straddles lose on average after
costs and IV crush, while pre-announcement entry earned positive returns in the cross-section (Gao, Xing & Zhang
2018). A model E|R| above the straddle is therefore not evidence of an edge until the forward log scores say so.

## 7. Live run 2026-12-11 am

File `outputs/edge/dev/2026-12-11_am.events.csv` (+ `.manifest.json`): 1,680 rows, 117 events (116 earnings reports
and the TGTX prelim). Run at 00:43 ET on Dec 11 with `--origin 2026-12-11 --run am`: base session 2026-12-10
(`origin_is_run_day`), window end 2027-02-18. Inputs: live.py's origin file `yahoo_live/daily_20261210_am.parquet`
(all 117 event names have a 2026-12-10 close; none stale); option chains fetched from Yahoo after the 2026-12-10 close
(97 at 23:08-23:10 ET on Dec 10, 20 at 00:16-00:17 ET on Dec 11; underlying time stamps 16:00-16:03 ET); DTB3 4.26%;
Yahoo consensus, Kalshi and Polymarket fetched 2026-12-11 04:08Z. The run reused the run cache (49 s, no Yahoo calls)
and reproduced the 00:31 ET run row for row. The first run after the review changes took 326 s, 260 s of it in `live.calendar_live`'s Nasdaq calendar
scan, which live.py's own run normally caches earlier in the same job; it fetched 20 chains (about 40 Yahoo calls, no
retries). The 1.1 run took 162 s cold with `--refresh`.

Moves. 105 of 116 smiles are valid (11 `smile_poor`; HIMX's chain was unusable). Market numbers published: q05 for
52 events, q25 101, q50 105, q75 105, q95 93 (the rest lie outside the quoted strikes), E|R| 105, straddle 116. No
valid smile has more than 0.01% negative density inside its quotes; 27 fits sit at the 1.9 slope cap. Median model
minus market: q05 +0.004, q25 -0.026, q50 -0.012, q75 +0.044, q95 +0.236, E|R| +0.050. The model's 90% range is a
median 1.21 times the risk-neutral one (47 events with both ends published), its interquartile range 1.17 times (101
events), and the model E|R| exceeds the straddle for 82% of the 116 straddles (median ratio 1.18). One market q05 is
below -75% (CRWV, -75.5%, inside its quotes); in 1.1 there were 10, from broken wings (e.g. NVTS -99.6%, now -49.7%;
EQIX -78.4%, now -24.0%). 52 events are `beyond_validated_horizon` (39 end on the 2027-03-19 expiry, 7 on 04-16, 6 on
05-21, nW up to 111); 45 of them have an estimated report date, for which W covers report + 7 days.
`spot_mismatch` fires on 2 events.

| event | expiry (W end) | model q05 / q50 / q95 | market q05 / q50 / q95 | E abs R model / market | straddle | event-day E abs r (model) |
|---|---|---|---|---|---|---|
| ORCL 12-14 pm | 12-18 | -27.0 / +0.8 / +43.2% | -30.6 / -1.0 / +33.2% | 16.4 / 15.8% | 15.8% | 13.7% |
| JBL 12-16 am | 12-18 | -21.6 / +0.6 / +28.6% | -21.8 / -0.1 / +21.4% | 11.9 / 10.4% | 10.7% | 10.0% |
| MU 12-17 pm | 12-18 | -32.5 / +0.5 / +49.5% | -27.5 / -0.2 / +28.5% | 19.7 / 13.4% | 13.5% | 15.8% |
| TGTX 01-12 pm (est.) | 01-15 | -24.4 / +1.0 / +33.2% | -24.1 / -1.0 / not published (above the highest strike) | 13.8 / 14.7% | 16.6% | 8.0% |

The event-day E|r| has no market counterpart: the straddle also prices the window's non-event sessions (and, for
TGTX, the possible readout), so compare it with E_absR / `straddle_move` over the same W.

Micron (report 2026-12-17 after the close):

| row | model | market |
|---|---|---|
| FQ1 revenue > consensus $61.94B (Yahoo, 33 estimates) | 0.863 | none |
| FQ1 revenue > $61.5B (own guide midpoint) | 0.938 | none |
| FQ1 revenue q05 / q25 / q50 / q75 / q95 ($B) | 61.2 / 62.7 / 64.6 / 67.7 / 81.3 | none |
| FQ1 non-GAAP EPS > $39.37 | 0.761 | 0.865 (Polymarket, bid 0.85 / ask 0.88) |
| EPS beats consensus (beta-binomial; primary EPS row) | 0.846 | none |
| EPS > Robinhood estimate $38.2 (guide-history cross-check) | 0.938 | none |
| EPS beats whisper | n/a (`whisper_unavailable`) | none |
| FQ2 revenue guide midpoint > $61.5B (buy-rule and kill-test leg) | 0.848 | none |
| FQ2 revenue guide midpoint q05 / q25 / q50 / q75 / q95 ($B; consensus $67.42B) | 54.1 / 65.7 / 74.0 / 83.4 / 101.0 | none |
| FQ2 non-GAAP GM guide >= 86.25% (kill-test leg) | 0.777 | none |
| FQ2 GM guide q05 / q25 / q50 / q75 / q95 (%) | 83.2 / 86.4 / 88.1 / 89.5 / 91.5 | none |
| kill test passes (`fq2_no_kill`) | 0.739 | none |
| Dec-18 buy rule (`dec18_buy_rule`) | n/a until the whisper is published; at most 0.848 | none |

The widening lowered the three FQ2 rows from 0.897, 0.843 and 0.819 (1.1) to 0.848, 0.777 and 0.739.

TG Therapeutics: P(Q4-2026 U.S. BRIUMVI > $265M, as printed) = 0.830 (P(> $265.0M) = 0.831; no market), predictive
q05 / q25 / q50 / q75 / q95 = $256.9 / 269.7 / 273.6 / 278.3 / 284.9M; prelim expected 2027-01-12 after the close
(estimated). P(subcutaneous phase-3 topline by the prelim) = 0.264 and by 2027-02-18 = 0.61, both under the
uniform-timing assumption; `jan_trigger` is n/a (at most 0.264). No FDA action is dated in the window.

Oracle: EPS > $1.93 model 0.475, market blank (Polymarket bid 0.32 / ask 0.74, last 0.11: spread 0.42); the line is
measured from the Robinhood estimate $1.82 (Yahoo $1.889, `consensus_provider_gap:+0.038`; 1.1 used Yahoo and gave
0.695) with one own surprise clipped. Revenue beat 0.723 with 3/5 own beats (1.1: 0.774 with 3/4). Kalshi revenue
ladder model 0.98 -> 0.30 vs market 0.90 -> 0.065 across $20.84-21.68B (e.g. > $21.34B: 0.702 vs 0.345), all flagged
`low_confidence`; see limitation 3.

How the rows map to the owner's questions (inputs, not advice):

* MU Dec-18 buy rule: `dec18_buy_rule`, i.e. `fq2_rev_guide_mid_gt_61.5B` (0.848) AND EPS above the whisper.
  It stays n/a until Earnings Whispers publishes the whisper; it can be at most 0.848.
* MU kill test: `fq2_no_kill` (0.739), with its legs `fq2_rev_guide_mid_gt_61.5B` and
  `fq2_gm_guide_mid_ge_86.25`.
* TGTX January trigger: `jan_trigger` (n/a; at most 0.264), with its legs `q4_us_briumvi_gt_265M` (0.830) and the
  readout (`topline_by_prelim` gives only the timing), plus the Jan-15 move rows.
* Holding through an event: the model's E_absR against the straddle over the same window (`straddle_move`), keeping in
  mind that the model-vs-market record starts now (section 6).

## 8. Limitations and open issues

1. Model wider than the market. Across valid smiles the model's 90% range is wider than the risk-neutral one, mostly
   in the right tail; realized 63-session vol is above at-the-money implied vol for about half the names after the
   November 2026 sell-off (sd63/ATM IV median 1.06), and the non-event bootstrap carries vol-of-vol (sd of e = 1.05).
   History (section 6) does not show the model's tails to be too wide on average, but calibration moved by year, and
   the live comparison is the real test. From 1.5 each event logs unscored decomposition rows
   (`E_absR_nonevent_part`, `event_share_of_logvar`, `nonevent_vol_ann`, `event_sd_log`, `no_score_reason=
   decomposition`), with the market side from the pre-event implied vol (blank for `q_suppressed` names);
   `event_sd_log`'s market side, sqrt((straddle sqrt(pi/2))^2 - iv^2 (nW - 1)/252), is a normal approximation that
   ignores the term structure between the IV's expiry and the event's. On 2026-12-10_am the model's non-event vol
   was a median 1.114 times the market's (89 events): on long windows the gap is mostly non-event vol, on near-dated
   MU, ORCL and JBL the reaction day.
2. Market lower tails. After the 1.2 gates the market q05 is published for only 52 of 105 valid smiles (the 5%
   quantile of the others lies below the lowest quoted strike), so the range ratio rests on 47 events.
3. Revenue beats rest on a base rate; only ORCL has a name history (3/5, two quarters' consensus unverified). The ORCL
   Kalshi ladder still disagrees strongly with the model (e.g. revenue > $21.34B), largely because the model does not
   condition on where consensus sits inside the company's guide range; no sourced history of that position was
   available. The rows are flagged `low_confidence` and, from 1.5, `not_guide_conditioned` (plus
   `consensus_unverified` when the consensus came from an unverified fallback); the note gives the consensus's
   position in the guide range (2026-12-10_am: 0.71 of $20.875-21.518B; model median $21.52B). These rows are not to
   be read as edge: a guide-conditioned challenger, from at least 8 quarters of guide low/high, consensus and actual
   through 2025 with its rule written first, must come before any model value on these ladders is treated as a
   signal.
4. MU: 10 guide/consensus pairs (one approximated) from one up-cycle; a cycle turn is outside the sample. The widening
   factors come from 7-11 real-time errors and are themselves uncertain. The GM regression has 14 points. The FQ2
   consensus is Yahoo's +1q average at run time.
5. TGTX: n = 4 target beats (one target UNVERIFIED); the prelim date is estimated from the JPM-week pattern; the TGTX
   smile is thin (10 quotes; the market q95 is outside them). The readout is neither in the move model nor
   estimated as a probability; the topline timing is an assumption.
6. Whisper numbers were not available (Earnings Whispers pages stale); `eps_beat_whisper` and `dec18_buy_rule` are
   n/a until they are.
7. Event-day vs market. The market's event-day move is not separated from the window (no term-structure split, methods
   E1/E5): it needs a second expiry per event. Until then only same-window comparisons (E_absR vs straddle) are
   like-for-like.
8. Long windows. 52 events have W longer than the 49 validated sessions (up to 111): their first listed expiry after
   the reaction (report + 7 days for the 45 with an estimated date) is the 2027-03-19 expiry or later. They are
   flagged, not cut: a shorter W would need an expiry that is not listed.
9. Option quotes are the 2026-12-10 closing quotes fetched after hours, stale for illiquid names; `smile_poor` blanks
   the market for those. Yahoo's crumb fails intermittently; consensus then falls back to recorded values (flag
   `consensus_fallback`).
10. Estimated report dates (e.g. TSM) can move; the window then covers report + 7 days.
11. facts_events.md 2.3 ("no PDUFA date disclosed") predates the 2026-11-24 sBLA acceptance (PDUFA 2027-07-10); the
    knowledge note itself is not updated here.

## 9. Changes in 1.2 (review of 2026-12-11)

| review finding | change |
|---|---|
| 1 broken SVI wings published | hard wing-slope cap 1.9; butterfly penalty on the quoted range (two stages); quantiles only inside the quoted strikes; density gate (`rn_neg_density`); market E abs R blanked with the quantiles, straddle kept; near-Lee unit test |
| 2 stale bars used silently | base-session conventions; stale names flagged and blanked; run stops above 20% stale or for a pm run without the origin file; bars provenance in the manifest; cache reused only within 8 hours and for the same base session |
| 3 owner rules mis-mapped | `dec18_buy_rule` (n/a without a whisper), `fq2_no_kill` labelled as the kill test, leg flags; `jan_trigger` (n/a) and `topline_by_prelim`; TGTX move rows `readout_not_modelled` |
| 4 leave-one-out shown as validation | real-time coverage of the guide models; predictives widened to it; leave-one-out labelled in-sample |
| 5 ORCL EPS row | prediction-market spread/depth gate; line measured from the Robinhood estimate with a provider-gap flag; own surprises Tukey-clipped |
| 6 ORCL revenue history | FQ2-26 miss added with sources (3/5); `low_confidence` on revenue rows with fewer than 8 own reports |
| 7 calibration by year | by-year tables and the design order (section 6, JSON) |
| 8 horizon vs exit_day | horizon derived from exit_day in one helper |
| 9 two MU rows for EPS > $38.2 | `eps_beat_consensus` primary; the cross-check flagged and explained |
| 10 TGTX tie rule | resolution as printed, ties = No, P(>= $265.5M) |
| 11 PDUFA note | cites the 2027-07-10 goal date, outside the window |
| 12 event vs window variance | notes and section 7 point to same-window comparisons; term-structure split deferred (limitation 7) |
| 13 long windows | `beyond_validated_horizon` flag |
| 14 tests and docs | 13 tests (new: near-Lee smile, guide inflation, market gate and cache, base session and stale bars, build_events, rows, move-row gates); the digital test uses puts (as stated); shrink weights in the JSON as `mean_shrink_weight_dl_m1` (0.743) and `mean_shrink_weight_k60` (0.173) |

## 10. Changes in 1.3 (last gate before the record runs, 2026-12-11)

| finding | change |
|---|---|
| E3-1 gutted chains published (allparts1, chains fetched 00:55 ET with bids blanked) | `chain_quotes_zeroed`, `chain_not_two_sided` (incl. `forward_from_rate`) invalidate the smile; E abs R only with K = base inside the quotes (`atm_outside_quotes`); straddle only from a live two-sided chain within max(2.5%, half a strike step) of S0 (`straddle_strike_far`); `market_unavailable:<reason>` when no market was built; tests on synthetic FIX/TSEM/MTSI-like chains and, when present, on the cached allparts1 chains |
| E3-2 dev runs fed the record through the cache | cache keyed by run id with `owner.txt` (a directory without one, or for another output path, is refetched); the `--chains` archive is read before the run cache |
| E3-3 probabilities near 0/1 | model probabilities of undecided events published in [0.02, 0.98], raw value in `p_clipped_raw=` (6 significant digits) |
| E3-4 resolution and scoring | `resolves:` clause on every scored row; `no_score` + `no_score_reason=` on parameters, diagnostics, estimated report dates, unfixed thresholds, the duplicate MU EPS row and the TGTX timing row (section 1); the revenue threshold is fixed at the run's consensus, named by its source |
| E3-5 browser user agent in yfinance | every yfinance call gets a plain `requests` session with the research UA; refused fetches fail fast (3 tries, stop after 3 in a row). Seen 2026-12-11 ~01:20-01:28 ET: Yahoo answered HTTP 429 to this UA on the crumb, options and estimates endpoints, so the module's own Yahoo fetches came back empty; its market side then rests on the `--chains` archive (written by live.py / snapshot.py, which still use yfinance's default) |
| E3-6 different starting prices | market quantiles and E abs R measured from the base close (exact change of basis) |
| E3-7 pm landing | chain fetching stops at 15:08 ET for a pm run on its origin day (`--budget-s` for any budget); events left without a chain flagged `no_chain:chain_skipped_budget` |

Effect on the cached chains (no new fetch): of the 11 chains built from the 00:55 ET fetch, 0 are now valid (4 were)
and 0 straddles are published (5 were, at strikes 50-158% from spot). On the evening chains of the dev run, 95 of 116
smiles stay valid (105 before): 9 have only a rate forward (fewer than 2 strikes with both sides quoted within 10% of
spot: AAOI, CEVA, GFS, ICHR, INOD, MBLY, NVTS, PLAB, SMR) and SOUN is one-sided near the money; 96 straddles are
published (116 before), 7 dropped as far from spot (GFS +10%, MOD -5%, NVMI +2.6%, PDFS +21%, SITM +158%, SOUN -24%,
TSEM +3.5%). The model side and the validation are unchanged (`results/events_validation.json` identical apart from
its runtime).

## 11. Changes in 1.5 (Amendment A10, review of the first record run, 2026-12-11)

| finding | change |
|---|---|
| EV-2 reaction scale | C1 replaces P0 as the reaction-day scale (section 3 item 2; rule and caveats in section 6); P0 is logged in `other` (`P0_scale_1.4`, same seed) and scored beside the model by scorex; the manifest records `reaction_scale_c1`; the `shrink_w` note names C1's (g1, g2) and P0's beta separately |
| EV-1 why the model is above the straddle | decomposition rows (section 8 item 1), never scored; the market side skips `q_suppressed` names |
| EV-6 ORCL revenue ladder | kept as scored, `low_confidence`, plus `not_guide_conditioned` and `consensus_unverified` (section 8 item 3) |
| EV-M1 market-wide vol | caveat (section 6); no change |
| EV-M2 window log score noise | noted (section 6); `evalscale_c1` reports two seeds and the score floored at -10 nats |

Runs logged before the merge stay on P0 (`edge-events-1.4`) and are scored under A6 and A8. Offline on 2026-12-10_am
(same bars, chains and seeds): every market column is unchanged; `other` equals the logged model; median changes
E_absR -0.0077, R_q95 -0.028, R_q05 +0.006; model above the straddle on 80 of 95 events (81 before), median ratio
1.169 (1.196 before); JBL 11.95% to 11.28% (straddle 10.67%).

## 12. Changes in 1.6 (Amendment A11, 2026-12-11; from the first run after the merge, 2026-12-14 06:35 ET)

| item | change |
|---|---|
| T2 reaction scale | C3b replaces C1 as the reaction-day scale (section 3 item 2; rule, evidence and caveats in section 6); C1 is logged in `other` (`other_name` C1, its own mixture, same seed and non-event machinery: bit-identical to what 1.5 publishes as the model); P0 is no longer computed or logged; manifest `reaction_scale_c3b` and `reaction_scale_c1_challenger`; flags `idio_stale:<factor>:<date>`; note `idio_fallback` |
| EV-M2 | window log score and PIT in `validate()` / `evalscale_c1` exact conditional on the non-event draws (validation code only) |

Offline replay of 2026-12-11_pm (the run's bars file daily_20261211_pm.parquet, its 117 events, chain expiries and
r_f 0.0426 from the logged manifest; market side not rebuilt; `results/a11/events_replay_1211pm.json`): every
non-scale column is identical; `other` (1.6) equals the 1.5 model on every scored move row; E_absR_nonevent_part
and nonevent_vol_ann are identical; no event is on the fallback; `idio_stale` none. Fits: C1 (0.597, 0.296), C3b
(0.546, 0.327). E|R| (1.5 C1 -> 1.6 C3b) and the 5-95% range: ORCL 13.89% -> 13.50% (-23.72%..+34.70% ->
-23.15%..+33.10%), JBL 11.03% -> 9.80% (-20.15%..+25.77% -> -18.13%..+22.38%), MU 16.18% -> 13.81% (-27.81%..+39.30%
-> -24.66%..+32.45%), the numbers of T2's own re-implementation to the fourth decimal.

Factor bars (A11, D-T2). The part reads the run's own bars file (live.py's `daily_<t_b>_<run>.parquet`, via
`load_bars`), and live.refresh_bars always downloads EXTRA_BARS (SMH, SPY, QQQ, TGTX) beside the universe, so every
record run's file carries SPY and SMH: daily_20261210_am and daily_20261211_pm hold both through their base sessions
(157 tickers each). If one is stale or missing the part still runs: a factor whose last bar is before the base
session gives `idio_stale:<factor>:<date>` and idiosyncratic sds computed without the base session; a factor missing
from the file gives `idio_stale:<factor>:none`, and every reaction and event then falls back to its total sds (note
`idio_fallback`), so the model equals the C1 challenger (tests_a11_events
test_idio_stale_and_fallback_from_bars_file, end to end from a synthetic bars file).

Runs logged before the merge keep the scale they were logged under (1.4: P0; 1.5: C1, P0 in `other`) and are
scored under the rules that applied to them.
