# Track T4 (tails after selloff days; 2-year rate odds): pre-registered rule

Written 2026-12-11 about 17:35-17:55 New York, before any score of any candidate was computed. Code base:
production commit 6acbd09 (read only; cloned to ./repo). Data: the pre-outcome copy of data/raw (bars through
2026-12-10). No network. Nothing here changes PREREG_P section 10's promotion rule; every adopted piece changes a
logged probability column only, and every Kelly column stays informational.

Already known before this rule (from the A10 review, items PS-3, PS-4, PS-5, SB-1; not re-derived here): B1
under-forecasts SPY down moves after selloff days through 2025 (realized/forecast 2.25 / 1.93 / 1.42 at h 1/5/21,
k >= 1, origin = selloff day), is close outside selloff states, and the GJR family over-forecasts at h 21 in
that state (t -0.47 vs B1); rw63 is calibrated on average for the 2y but over-confident (slope 0.80 at h 14,
0.71 at h 21); a VIX recalibration failed out of sample (PS-5).

## 0. Selection discipline

- Selection uses only outcomes whose window ends on or before 2025-12-31. Every walk-forward piece for test year Y
  uses only origins whose whole 21-session window ended before Y-01-01.
- Production refits (for today's rows and for later live use) apply the same fixed procedure to origins whose
  window ends on or before FIT_END = 2026-11-27. Nothing is chosen on post-2025 outcomes.
- 2026 numbers are printed only after the decision is written, labelled "seen data; not used for any choice"
  (windows ending on or before 2026-11-27).
- At most 4 candidates: S1, S2 (SPY) and R1, R2 (2y). K1_lows is a reference (A10's challenger), not a candidate.
- Probabilities enter the log score floored at 1e-4 and capped at 1 - 1e-4 (scoreedge.bin_scores' floor).

## 1. Selloff state (section 10's proxy)

- Selloff day: Cboe VIX close >= 1.25 x the mean of its prior 50 closes (PREREG_P section 10).
- PRIMARY state S (used for every fit and for the decision): the origin t0 is a selloff day or one of the 5
  sessions after one (some selloff day d with t0 - 5 sessions <= d <= t0). Five sessions is section 10's
  episode spacing; "after selloff days" covers the elevated-volatility days that follow a spike. A live pm run
  uses the VIX value the run sees for t0.
- Secondary state (reported only, never decisive): the origin itself is a selloff day (SB-1's state).
- Episode (SPY cluster unit): state-S origins in time order; a new episode starts when the gap to the previous
  state-S origin exceeds 5 sessions.
- Inputs known now (not outcomes): 12-10 was a selloff day (VIX 26.23 vs prior-50 mean 20.26, ratio 1.29). The
  12-11 pm run saw VIX 23.18 (ratio 1.13), so on 12-11 the primary state is ON (one session after 12-10) and the
  secondary state is OFF. The primary definition was fixed for the reasons above, before any score.

## 2. SPY: sample, events, models

Data: Yahoo cache (SPY open/high/low/close unadjusted, adj_close; 2004-01-02..), Cboe VIX closes (1990..),
FRED DTB3. sd = std (ddof 1) of the 63 close-to-close log price returns ending at t0 (B1's volatility).
Dividend drops: q_t = (C_t / C_{t-1}) / (A_t / A_{t-1}) capped at 1 (pressval); D_t0(j) = sum of ln q over
sessions t0+1..t0+j (realized, known ex-dates), added to every model's price path as pressval does.

Test sample: every session t0 from 2010-01-04 in state S whose 21-session window ends on or before 2025-12-31 and
with sd defined (all such sessions; no subsampling). Fit data: state-S origins from 2004-04-01 whose 21-session
window ended before 1 January of the test year (expanding).

Horizons h in {1, 5, 21}; distances k in {0.25, 0.5, 1.0, 1.5, 2.0, 2.5} in units of sd x sqrt(h) (pressval's
grid; it spans the C9 line, about k 0.15-0.7 today, and the December-low rungs, about k 0.2-1.9 at 13 sessions).
- Family C (close rows: `spy close_le_L`, the SPY leg of `c9 fires`): y = 1 if min_{j<=h} ln(C_{t0+j}/C_{t0})
  <= -k sd sqrt(h).
- Family L (ladder rows: `spy touch_le_K_by_D`): y = 1 if min_{j<=h} ln(L_{t0+j}/C_{t0}) <= -k sd sqrt(h)
  (daily low, as the ladder rows resolve).

Models (SPY; drift mu = log1p(DTB3 + 0.05)/252 per session, beta 1, as pressval; 2,000 paths per origin, fixed
seeds, common random numbers across B1 and S1's grid):
- P0C, production for family C: K1 proxy (K1's family as pressval tests it): GJR-GARCH(1,1) with constant mean,
  normal QML (arch), fitted yearly on the prior 5 years of 100 x total-return log returns; simulation draws whole
  standardized bar vectors of SPY's own sessions in that fit window (gap with the dividend added back, ln(L/O),
  ln(C/O), each divided by that day's filtered sigma; recentred so the close-to-close standardized mean is 0);
  per session drift mu - sigma_t^2/2; the GJR recursion runs on the simulated close-to-close shock.
- P0L, production for family L: B1 with Brownian-bridge lows (production's ladder): lognormal closes at sd, no
  gap (each session opens at the previous close, times the dividend drop on an ex-date); P(touch) = 1 - mean over
  paths of prod_j (1 - p_j), p_j = pressure.bridge_touch_down(open_j, close_j, K, sd^2).
- K1L (reference only): the K1 proxy's simulated session lows, for family L.
- S1, selloff-state volatility multiplier: in state S, B1 (and B1's bridge) with sd replaced by m_h x sd, for
  both families. m_h (h = 1, 5, 21; one parameter per horizon) is the value on the grid 0.80, 0.85, ..., 2.50
  that maximizes the mean log score over all family C and family L events at horizon h (all k) on the fit data.
  Outside state S nothing changes. For a live horizon n between fitted horizons, m_n is linear in n between them
  (n = 13: m_5 + (m_21 - m_5) x 8/16; n > 21: m_21).
- S2, selloff-state path bootstrap: in state S, the forecast distribution of the window is the pool of
  standardized realized paths zC_s(j) = [ln(C_{s+j}/C_s) - D_s(j)] / sd_s and zL_s(j) = [ln(L_{s+j}/C_s) -
  D_s(j)] / sd_s over the fit data's origins s; at origin t0 the path is sd_t0 x z_s(j) + D_t0(j). For an event,
  P = (E f + p_B1) / (E + 1): f = share of pool paths with the event (origin weighted), E = number of episodes in
  the pool, p_B1 = P0L's B1 value for the same event (one pseudo-episode of shrinkage toward B1).

## 3. SPY: scoring and decision

- Per origin and family, the score is the mean log score over the 18 events (3 h x 6 k). d = score(candidate) -
  score(production) per origin (positive = candidate better). Family C: S1 and S2 against P0C. Family L: S1 and
  S2 against P0L. Also reported, not candidates: B1 against P0C (family C) and K1L against P0L (family L).
- Clusters: (a) episode, (b) calendar month of t0. t = mean(d) / cluster-robust SE (CR1: cluster sums of the
  demeaned d, G/(G-1) correction); t_NW = the same with Newey-West (1 lag) across consecutive clusters (the
  21-session windows overlap neighbouring clusters). The coarser clustering is the one with fewer clusters; the
  decisive t is min(t, t_NW) of the coarser clustering. Both clusterings are reported.
- 90% coverage: per (origin, h), whether the realized h-window minimum (closes for C, lows for L, ln relative to
  C_t0) lies inside the model's central 90% interval of that minimum; pooled over h. For S2 the interval is the
  pool's weighted 5% and 95% quantiles (scaled as above).
- Adoption rule, per family and candidate (state S only): the candidate replaces production in state S only if
  (i) mean d > 0 with decisive t >= 2; (ii) the mean d is > 0 in every calendar year 2010-2025 with at least one
  scored origin; and (iii) |coverage - 0.90| <= |production coverage - 0.90|. If mean d > 0 but (i), (ii) or (iii)
  fails, it is logged as a challenger column only. Otherwise it is rejected. If two candidates pass, the one with
  the larger mean d is adopted and the other is a challenger. If both only improve, the larger mean d is the
  logged challenger.
- Reported, not decisive: per h and per k; the secondary state; calibration (mean p vs frequency) by h and k;
  per year.

## 4. 2-year Treasury (2y only)

Data: 2y par yield (FRED DGS2 spliced with the Treasury par CSV, pressdata.par_series), daily changes in bp;
rr63(t0) = RMS of the 63 daily changes ending at t0.
- Test origins: pressval's design: every 3rd session from the first session of each year 2016..2025 whose
  21-session window ends on or before 2025-12-31.
- Events (decisive): up side, the side of every production 2y row: y = 1 if max_{j<=h} (y_{t0+j} - y_{t0}) >=
  k sqrt(h) rr63(t0), k in {0.5, 1.0, 1.5, 2.0, 2.5}, h in {1, 5, 14, 21}. Down side computed and reported only.
- R0, production: rw63 FHS: 4,000 paths of rr63(t0) x cumulative sums of standardized changes z_t =
  d_t / rr63(t-1) drawn iid from the 5 calendar years before the test year (unit variance), as
  pressval.val_barrier_rw_garch's rw63_fhs; fixed seed.
- R1, walk-forward logistic recalibration (2y only): p' = logistic(a_h + b_h logit(p_R0)), (a_h, b_h) per h by
  maximum likelihood (pressval.recal) on all up-side R0 events (all k) at origins every 3rd session from 2000
  whose window ended before 1 January of the test year (expanding); refitted each year. If not identified, R1 =
  R0. Live: fit on windows ending on or before FIT_END; a row is mapped to the fitted h nearest its simulated
  sessions from the anchor (lag + h: 2 -> 1, 6 -> 5, 14 -> 14, 22 -> 21).
- R2, rw63 with standardized-path bootstrap tails: P = (n_hit + 0.5) / (n + 1), n_hit = number of pool origins
  s with max_{j<=h} (y_{s+j} - y_s) / rr63(s) >= k sqrt(h); pool = every session from 1990-04 with rr63 defined
  whose 21-session window ended before 1 January of the test year (expanding; live: through FIT_END).
- Score: per origin the mean log score over the 20 up-side events (4 h x 5 k); d = score(candidate) - score(R0).
- Clusters: origin date (reported) and calendar month (decisive, the coarser); decisive t = min(t, t_NW) by month
  as in section 3.
- 90% coverage: per (origin, h), whether the realized h-window max change lies inside the model's central 90%
  interval of the max (R0: Monte Carlo quantiles; R1: the quantiles of the recalibrated exceedance curve
  logistic(a + b logit(P_R0(max >= x))) over x; R2: the pool's quantiles x rr63(t0)); pooled over h.
- Adoption rule: as section 3 with years 2016-2025: (i) mean d > 0 with decisive t >= 2; (ii) mean d > 0 in each
  calendar year 2016-2025; (iii) coverage not worse than R0's. Improves but fails a part: challenger. Otherwise
  rejected. Two passing: the larger mean d.

## 5. Today's effect (2026-12-11_pm logged rows)

Rows: `c9 fires` and `spy close_le_701.18` at 1/5/21 sessions; `spy touch_le_{650..700}_by_2026-12-31`;
`ust2y_par touch_ge_5.06` at 1/5/21 and `touch_ge_5.00/5.06_by_2026-12-31`. Production = the logged values.
Each adopted candidate or challenger is computed from the run's own inputs (SPY S0 707.60, sd_b1 0.013135, mu_p
0.000351, the 12-18 dividend as production applies it; 2y anchor 4.78 on 12-10, rr63 6.39 bp, anchor lag 1),
with parameters refitted by the fixed procedure through FIT_END, and also with the last walk-forward fit (through
2025) for comparison. C9 under a candidate = the candidate's SPY leg x the logged row's own factor (c9 / spy at
the same h, i.e. gauge factor x (1 - P(C4))).

## 6. Compute limits

nice -n 19, one thread; no CPU-heavy work 16:40-17:15 or 18:20-18:50 New York. Everything run is reported,
including failures, in REPORT.md.
