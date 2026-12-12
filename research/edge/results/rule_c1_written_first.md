# Selection rule for the reaction-scale challenger C1 (written before C1 is evaluated)

Written 2026-12-11 ~12:40 ET by the events reviewer, before any C1 forecast or score has been computed. What had
been seen at this point (all on data through 2025-12-31 unless marked): the descriptive pooled OLS of log|r| on
log sd252 and log(sd63/sd252) over 2022-2025 reactions (b1 0.605, within-name 0.069, between-name 0.634), and the
2024-2025 E|r| calibration by scale tercile of the production model (s03/s05). No 2026 number enters this rule.

Candidates (reaction-day scale only; everything else as production edge-events-1.4: k0 = 60 mixture of own and pool
KDEs, variance-preserving KDE, comp window, GJR non-event path):

- P0 (production): s = sd252^(1 - beta) sd63^beta, beta = within-name OLS on log(sd63/sd252) (fit_beta).
- C1 (pooled scale elasticity): s = sd252^g1 (sd63/sd252)^g2, with (g1, g2) from pooled OLS of log|r| on
  (1, log sd252, log(sd63/sd252)) over universe reactions strictly before the test month (2022+), each clipped to
  [0, 1]; z = r / s for the pool, the own history and the test reaction (the constant is absorbed by the KDEs).

Test: the walk-forward of events.validate() (monthly refits on reactions strictly before the month), test
reactions 2024-01-01..2025-12-31; window check as in validate() (h = 5, 20, 45; window end on or before 2025-12-31).

Rule: C1 replaces P0 in production only if BOTH
1. its mean reaction-day log score (density of the log return, i.e. log f(z) - log s) exceeds P0's by more than
   2 standard errors clustered by reaction date, on 2024-2025, AND the difference has the same sign in 2024 and
   in 2025 separately; and
2. its mean window log score on 2024-2025 is not below P0's by more than 1 clustered SE (clusters: reaction date x h).
If (1) holds but (2) fails, or (1) holds on the pooled years but not in each year, C1 is logged as a challenger
column only (informational, like K1 on the exits) and P0 stays. Otherwise C1 is not adopted.
E|r| calibration (model mean / realized mean) is reported for both but does not enter the rule. 2026 numbers may be
printed afterwards only as "seen data; not used for any choice".
