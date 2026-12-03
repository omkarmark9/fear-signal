# CW dev results, 2024-01-02..2025-12-31 (run once)

Verdict: **not adopted on dev**. 1-SE choice: CW1. Rule code (cw.py) SHA-256 `e81e1fc5da43c6c8...`; declaration commit `94be5b03eace`; lock commit `fcf98559357f`.

| variant | events (engine) | gate mean (10 bps) | s.e. | t | 25 bps | delay 2 | 50 bps | plain basket | 1/H t |
|---|---|---|---|---|---|---|---|---|---|
| CW1 (H 63) | 190 (190) | +4.10 bp/day | 2.94 | +1.40 | +3.64 bp/day | +3.94 bp/day | +2.86 bp/day | +3.09 bp/day (t +1.03) | +0.34 |
| CW2 (H 126) | 117 (117) | +2.41 bp/day | 3.08 | +0.78 | +2.16 bp/day | +2.23 bp/day | +1.73 bp/day | +1.51 bp/day (t +0.47) | +0.26 |

Events (e = R - beta R_B - round trip at 10 bps; CR1 t clustered by cohort):

- CW1: n 190 in 21 cohorts, 87 names; mean 2.92%, median -2.70%, t +1.13; by year 2024: n 103 mean 1.68%, 2025: n 87 mean 4.39%; same-stock adjusted mean -2.56%
- CW2: n 117 in 18 cohorts, 81 names; mean 7.17%, median -3.28%, t +1.03; by year 2024: n 80 mean 1.63%, 2025: n 37 mean 19.14%; same-stock adjusted mean -1.27%

Gates (CW.md 4.2):

- (a) CW1 t +1.40 >= 1: **pass**
- (b) SPA_c calibrated p 0.150 (raw 0.133) <= 0.05: **fail**
- (c) C1 intercept 1.42% (pass); C2 ID slope -2.19% per s.d. (t -1.68; pass); C3 mean e - base -2.56% (fail): **fail**
- (d) 25 bps +3.64 bp/day, delay +3.94 bp/day: **pass**
- (e) StepM rejects CW1: False (t +1.40, first critical t 3.15); DSR 0.098 (N_eff 16.2); PBO 0.172; placebo percentile 0.989; event t +1.13: **fail**

Union registry: 229 series (215 v2 + 12 IB + 2 CW) on 502 sessions; N_eff 16.15 (the 227 before CW: 15.94); DSR with N = 229: 0.004. Without IB (217): N_eff 14.81, DSR 0.109, PBO 0.186, StepM rejects False.

Placebo (1000 draws from U_t, seed 20261202): gate percentile 0.989, per-event 0.982, plain basket 0.978. Gate calibration (300 reps, B = R = 199): false adoption of (a)+(b) 0.037 (MC s.e. 0.011).

Power of P-CW (6.5): se_dev 2.94 bp/day, se_p 2.99 bp/day; delta_min (2.00 bp/day): power 0.165, expected t 0.67; 2_delta_min (4.00 bp/day): power 0.379, expected t 1.34; half_dev_mean (2.05 bp/day): power 0.169, expected t 0.69; dev_mean (4.10 bp/day): power 0.393, expected t 1.37. Headline: delta_min (not adopted on dev).

Reported only (4.6): W_H63 gate t +1.43, mean e 1.64%; DW_H63 gate t +0.65, mean e 1.07%; W_H126 gate t +0.26, mean e 2.85%; DW_H126 gate t -0.03, mean e 1.05%; CW_minus_DW_mean_e_H63 1.85%; CW_minus_DW_mean_e_H126 6.12%.

- CW1: by year 2024 t +0.61, 2025 t +1.59; leave-one-segment-out min t -0.08; leave-one-name-out min t +1.06 (APP); M_pct >= 1: n 70 mean e 3.72%, < 1: n 120 mean e 2.46%; calm |v| >= 3 in t-20..t: n 27 mean e 8.10%, none: n 163 mean e 2.06%; share of the excess by session 21 -0.15; 21 phase shifts: t from +0.94 to +2.04 (median +1.69).
- CW2: by year 2024 t +0.42, 2025 t +0.70; leave-one-segment-out min t -0.62; leave-one-name-out min t +0.45 (APP); M_pct >= 1: n 53 mean e 14.68%, < 1: n 64 mean e 0.95%; calm |v| >= 3 in t-20..t: n 17 mean e 13.38%, none: n 100 mean e 6.11%; share of the excess by session 21 -0.05; 21 phase shifts: t from +0.78 to +2.46 (median +1.52).

Full detail: dev_result.json. Series: daily.parquet, trial_series.parquet. Events: events_CW1.csv, events_CW2.csv. Run log: RUNLOG.md.

## Review addendum, 2026-12-03 (reported only; the figures above are unchanged)

Added after the review of `7e35c6f`, before the first countable schedule day. The dev gate was not run again, and the verdict, the gates and P-CW are unchanged (CW.md 4.7). The figures come from the committed outputs of this run:
- `daily.parquet` (`CW1_ct_10`);
- `events_CW1.csv`;
- `dev_result.json`.

The cohort-equal series also needs the dev-cut prices (input SHA-256s match `config/trading_inputs.json`). It re-runs each committed cohort alone, and every committed event's excess is reproduced exactly (max difference 0). The function is `cw_read.gate_structure`, the one the read reports on the sample. "Sample" here means dev's 484 invested sessions, 2024-01-03..2025-12-05 (t1+1..t21+64), where the gate is +4.26 bp/day (s.e. 3.12, t +1.37).

F1, the gate's ramp, by the number of CW1 cohorts held at the close:

| cohorts held at the close | sessions | positions held (mean) | gate mean | share of the gate's sum |
|---|---|---|---|---|
| 1 | 42 | 11.5 | +18.78 bp/day | 38.3% |
| 2 | 42 | 19.5 | +14.57 bp/day | 29.7% |
| 3 (the full book) | 399 | 26.7 | +1.71 bp/day (s.e. 3.13, t +0.55) | 33.1% |
| 0 (the last exit open only) | 1 | 0 | -22.12 bp/day | -1.1% |

- **The first 21 sessions** (2024-01-03..2024-02-01, cohort 1's 15 names alone) give 35.5% of the sum, at +34.79 bp/day.
- **Share from the first and last 42 sample sessions:** 42.2% and 18.1% (60.3% together). The 84 sessions with one or two cohorts held give 68.0%.
- **Cohort-equal-weight series** (the gate's construction with the cohort as the unit; each leg averaged over the cohorts holding it): +2.52 bp/day (t +0.80) on the 484 sessions, and +2.43 bp/day (t +0.82) on the 502.

F3, C3 like for like:
- **The bias.** The C3 above (-2.56%) subtracts a gross same-stock base from e, which is net of the 10 bps round trip (0.1999%).
- **Like for like** (the base net of the same round trip, which equals gross e minus the base): -2.36%.
- **Gate (c) still fails.**

VP-7, the power of P-CW on the invested sessions:
- **s.e.** On the 484 invested sessions, se_p is 3.12 bp/day, against the declared formula's 2.99 (se_dev x sqrt(502/484)).
- **Power.** It is 0.158 at delta_min (2 bp/day), 0.359 at 4 bp/day and 0.371 at the dev mean. The formula gave 0.165, 0.379 and 0.393.
- **An upper bound.** Each figure is P(t >= 1.645) alone, so it bounds the three-part claim from above.

F4, IR_post:
- **Before.** CW1's dev events alone give IRhat 0.097 over 21 ISO weeks (IR_post 0.0048).
- **The decision.** Recorded before the first countable day (`research/trading/long/LOG.md`): the read's IR_post uses the sample's events only, and the pooled dev-and-sample version is reported.
