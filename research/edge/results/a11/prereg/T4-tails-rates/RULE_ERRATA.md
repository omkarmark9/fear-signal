# Errata to RULE.md (track T4)

RULE.md is unchanged since its hash (sha256 601f1741685f46aceb86eae312741d7fc5a4ad852d2113d85657e783e142fffd,
recorded in RULE.sha256 at 2026-12-11 22:33:37 UTC). Corrections and clarifications go here, each with its reason.

E1 (when the rule was written). Line 3 says "Written 2026-12-11 about 17:35-17:55 New York". The hash was taken at
22:33:37 UTC, which is 17:33:37 New York. The window in line 3 was an estimate typed before I checked the clock. The
first score of any model against outcomes came later: the rates evaluation, about 22:38 UTC, with its decision
written at 22:38:40 UTC. The SPY scores followed at about 22:41 UTC (decision written 22:41:21 UTC). Nothing was
scored before the hash. Before it, only forecast probabilities were checked against theory in a timing test.

E2 (S2's 90% interval; coverage only). Section 3 says "the pool's weighted 5% and 95% quantiles". The code gives
each pool origin equal weight, the same weighting as f, and does not mix in the B1 pseudo-episode. No verdict
depends on this. On the ladder (family L), S2's coverage was 0.870 against production's 0.658, so it passes part
(iii) under either reading. On the close rows (family C), S2 was rejected because its mean d is below zero, and
coverage cannot change that.
