# T0 RULE: early stop of the exit and drop odds on ordinary days (draft Amendment A11)

Written 2026-12-11 ~21:50 UTC (16:50 New York), before any early-stop statistic, any simulation of this rule, or
any record score in its scope was computed (the scorer's last pass, commit 6acbd09, resolved no forecast). Part A
is the draft amendment text. Part B fixes, before it is run, the simulation that computes the rule's error rates,
and the only changes that simulation may cause (by RULE_ERRATA.md, with reasons). This file is never edited.

## Part A. Draft amendment text

**A11 (2026-12-11; effective immediately for all record runs; before any row in its scope is scored).** The owner's
rule of 2026-12-11: if the exit and drop odds lose to the options over 6 months of ordinary days (t <= -2), retire
them instead of waiting for section 10 (about 2029). It can only retire. Nothing is adopted, promoted or sized early.

1. *Scope.* Two sections, each decided separately.
   (a) Exits (ask 1): section `exit`, events target, stop, time, for names whose `model` and `market` are both
   numeric for all three (A4, A10's eligible_counts). Row value d_row = categorical log score of `model` minus that
   of `market` over {target, stop, time}, probabilities floored at 1e-4 and renormalised (scoreedge.cat_scores).
   (b) Drops (ask 5): section `drop`, event `x3_next_session`, rows with numeric `model` and `market`. d_row = binary
   log score of `model` minus that of `market`, floor 1e-4 (scoreedge.bin_scores).
   Out of scope: the SMH call rows, events, pressure, supply, `front_close_le_level`, and the `owner` (B0) and
   `other` (K1, model 1) columns, which are reported beside each read and never decide.
2. *Ordinary days.* A selloff day is section 10's: a session whose VIX close (A10's series: Cboe, FRED VIXCLS only
   for dates Cboe lacks) is at least 1.25 x the mean close of the 50 prior sessions of that series. A run is on an
   ordinary day when its origin session has a VIX close and is not a selloff day. Runs on selloff days (among them
   every run section 10 scores) never enter, so the early-stop data and the promotion data never share a run. A run
   whose origin has no VIX close yet waits; one still without it at a read is left out.
3. *Units (chosen from the logged files only, never from outcomes).* A run "holds" a section when its combined run
   file (outputs/edge/runs/<D>_<am|pm>.csv, untagged) has at least 20 eligible rows of that section; a run with fewer
   is treated as missing for this rule.
   (a) Drops: one unit per ordinary session D: the run D_pm if it holds drops, else D_am (the next morning's run,
   named for origin D) if it holds drops, else no unit.
   (b) Exits: one unit per ISO week of the origin date: the week's ordinary sessions in order; for each, its pm run if
   it holds exits, else its am run if it holds exits; the first such run is the unit; else no unit. (Exit horizons
   overlap for weeks, so more than one run per week adds little information.)
   (c) Unit value: d_u = the mean of d_row over the unit run's eligible rows, computed only once every eligible row is
   resolved or void. Void (A10): an eligible row the scorer has not resolved once 5 completed sessions follow the
   session it would resolve on at the latest (exits: its exit_day; x3: its exit_day, the next session, which must be
   the first bar after the origin). Void rows are left out of the mean and counted; a unit whose rows are all void is
   dropped. A unit with any eligible row still pending is not used at that read.
4. *Statistic.* Units in origin order u = 1..n (skipped days and weeks closed up). d_bar = mean of d_u. Newey-West
   long-run variance with the Bartlett kernel and lag L: S = g_0 + 2 sum_{j=1..L} (1 - j/(L+1)) g_j, with
   g_j = (1/n) sum_{u>j} (d_u - d_bar)(d_{u-j} - d_bar); SE = sqrt(S/n); t = d_bar / SE.
   Lags: drops L = 5 units; exits L = ceil(P90 / 5), P90 = the 90th percentile (numpy's default, linear) of
   horizon_sessions over the eligible rows of the read's units (10 for the logged runs 2026-12-10_am and 2026-12-11_pm).
   Threshold: c(n, L) = the 97.725% quantile of the same t for n independent standard normal values with the same L
   (Monte Carlo, 200,000 draws, seed numpy default_rng([20261211, n, L])). For independent data P(t <= -c) is then
   the 2.3% that t <= -2 means for a normal t; the correction removes the small-sample bias of the Newey-West SE
   (fixed-b; Kiefer and Vogelsang 2005) and tends to 2 as n grows.
   Minimum: no read of a section with n < 2(L + 1) units.
5. *Reads.* Read 1 uses every unit complete (3c) with official bars through 2027-06-09; it is made by the first
   scorer run on or after 2027-06-10. Read 2, only for a section not retired at read 1, uses every unit complete with
   bars through 2027-12-09 (read 1's units included); it is made by the first scorer run on or after 2027-12-10. A
   section below the minimum at a read has no read that date. There is no other read: after read 2 the early stop
   lapses and the section stays under section 10 unchanged. Each read is reproducible from the record files and is
   recorded in summary.json (`earlystop`) and committed; between reads the scorer shows the running statistic,
   labelled informational.
6. *Decision.* Retire a section iff d_bar < 0 and t <= -c(n, L) at a read. From the next run its `model` column, and
   the columns computed from it (`gap`, the P Kelly columns; for drops both drop events, which share the engine), are
   left blank with the flag `retired_A11`; the section leaves section 10 (no promotion test, no P sizing ever, unless
   a new amendment, written before the data it is judged on, brings it back). `market`, `owner` and `other` continue
   as information. Expected: with about 14 weekly units resolved by 2027-06-09 and L about 10, the exits have no
   read in June; their only read is 2027-12-10.
7. *Report at each read, per section:* n units (and pending, void rows), d_bar, SE, t, L, c(n, L), the decision; and
   beside it, not decisive: the same statistic for `other` and `owner` against `market`, the plain-t verdict
   (t <= -2) and a moving-block bootstrap t.

## Part B. Operating characteristics: the simulation, fixed before it is run

B1. *Worlds.* Stationary block bootstrap (mean block 63 sessions) of real cross-sectional days 2022-01-03 ..
2025-12-31 (nothing later) for the record names with complete bars in that window: each simulated session takes one
real session's bars for all names together (gap, high, low and close relative to the prior close), so within-day
correlation and tails are real; each real session carries its own section-10 selloff flag (FRED VIXCLS). Own-earnings
reaction sessions are replaced by the same name's previous non-reaction session (record holds end before reports).
Simulated sessions map onto the NYSE sessions from 2026-12-10 (livecal), after 260 burn-in sessions.
B2. *Outcomes,* by the scorer's rules: x3 = the next session's low at or below close x exp(-3 sigma_MAD), sigma_MAD =
1.4826 x the median |log close-to-close return| over the prior 126 sessions; exits = target (open or high at or above
1.20 x S0), stop (close at or below 0.85 x S0), else time at the row's exit day. Horizons: each name's logged report
cycle (next reaction = its logged exit_day + 1 session, then every 63 sessions; names capped at 63 get their next
reaction at session 64), H = sessions to the reaction - 1, capped at 63; eligible when H >= 3.
B3. *Forecasts.* Each name keeps its logged model-vs-market disagreement (the template, 2026-12-10_am or
2026-12-11_pm, drawn per world; names without complete bars give their disagreement to complete names that were
ineligible in the template): exits D_i = log p_i - log q_i (three outcomes), drops D_i = log(p_i / q_i); around a
base forecast b that follows the world's regime: exits, B1's construction (lognormal closes, Brownian-bridge high)
at the name's EWMA(0.94) volatility with zero drift; drops, a logistic curve in log(sigma_EWMA / sigma_MAD) fitted on
the real 2022-2025 panel. p = b x exp(D/2), q = b x exp(-D/2), renormalised (exits) or clipped to [1e-4, 0.5] (drops).
The eligible set per unit is the template's size (112 or 116 names).
B4. *Truth.* Null: each unit's d_u minus the mean of d_u over the scenario's worlds with the same template at the
same origin session (per section), so every unit has mean zero while names, days and regimes still differ.
Alternatives: minus a further Delta = 0.01, 0.02, 0.05 nats per row (model worse), i.e. d_u - Delta.
B5. *Scenarios.* S0 as above. S1: contiguous real history windows (random start, step 5 sessions; no stitching).
S2: the template's disagreement with its cross-name mean removed (no systematic offset). S3: that systematic offset
doubled. S4: mean block 21 sessions. 2,000 worlds per scenario (S1: every admissible start), seeds
default_rng([20261211, scenario, world]).
B6. *Variants* (V2 is the rule; the others justify it): V1 the same t with t <= -2; V2 Part A; V3 moving-block
bootstrap SE (block L + 1, 499 resamples) with t <= -2; V4 V2 with lag 2L.
B7. *Reported, per section, scenario and variant:* P(retire at read 1), P(retire at read 2 | not at read 1),
P(retire by read 2) under the null and each Delta, with Monte Carlo SEs; the distribution of n and L at each read;
the simulated x3 rate and exit outcome frequencies; the autocorrelation of d_u.
B8. *Contingency, the only changes allowed.* If V2's P(retire by read 2 | null) exceeds 0.05 for a section in S0, S2
or S3, the errata replaces that section's 97.725% quantile by the first of 99%, 99.5%, 99.9% that brings all three
to 0.05 or below; if none does, that section has no early stop. A11's lags, units, scope, reads and decision do not
change. If V2 is within 0.05, nothing changes, whatever the other variants show. S1 and S4 are reported, not
decisive (S1 has few independent histories). Any coding error found in the simulation is fixed by errata with its
reason, and every run, including failed ones, is reported.
