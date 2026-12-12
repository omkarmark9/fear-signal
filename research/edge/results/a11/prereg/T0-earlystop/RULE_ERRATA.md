# RULE.md errata (RULE.md itself is never edited; sha256 in RULE.sha256)

E1 (2026-12-11 21:37 UTC; before any computation). RULE.md's header says it was written "~21:50 UTC (16:50 New
York)". That was a misread clock: the file was hashed at 21:35:04 UTC (16:35 New York), so it was written before
21:35 UTC. Nothing else changes.

E2 (2026-12-11 ~22:00 UTC; by a second agent continuing this track; before any simulation or statistic was run:
sim/out did not exist, no simulation module had been imported). Three fixes to sim/earlysim.py, which the first
agent wrote after RULE.sha256 and never ran. None changes Part A or the decision rule of B8.
(i) Coding error (B2). The next-reaction index for an exit unit at or before the template's own origin stepped back
one 63-session cycle for rows whose first logged reaction is 63 or more sessions after that unit (the capped names,
and for the 12-11 template its unit on 12-10), giving them H <= 1 (ineligible) in that unit instead of H = 63
("names capped at 63 get their next reaction at session 64"). The cycle count is now floored at 0. It touches only
the first exit unit of a world and at most 2 rows of each template.
(ii) Seeds (B5). The first agent ran S0, S2 and S3 on one shared set of worlds seeded as scenario 0. B5 fixes the
seeds as default_rng([20261211, scenario, world]); S2 and S3 now get their own worlds (scenario 2 and 3), S4
scenario 4, S0 scenario 0.
(iii) Threshold (B6, "V2 Part A"). The first agent's simulation computed c(n, L) from 100,000 draws with another
seed, an approximation. It now uses exactly Part A's draws (200,000, seed default_rng([20261211, n, L]), chunks
of 20,000 as in earlystop.critical_value), and takes B8's contingency quantiles (99%, 99.5%, 99.9%) from the same
draws.

E3 (2026-12-11 22:16 UTC; while running, before any world or statistic existed). Coding error: the prep step crashed
(KeyError 'ALAB') because the earnings calendar lists reaction days for every ticker, not only for the names with
complete 2022-2025 bars that the world arrays hold. The reaction days are now restricted to those names before
masking. Only the crash changes; the crit check that ran before it (c(22, 10) = 3.6125, c(30, 5) = 2.6105 from the
simulation's draws, identical to earlystop.critical_value) is unaffected.

E4 (2026-12-11 22:18 UTC; while running, before any world file or statistic existed). Coding error: the worlds step
crashed (argmax of an empty sequence) when an exit unit's origin was the world's last session (2027-12-09), which has
no later bar. Such a unit is now pending (all rows unresolved), as B2 and Part A 3(c) imply; it never enters a read.
All world runs were stopped and restarted from scratch with the fix; the crashed runs saved nothing.

E5 (2026-12-11 22:31 UTC; after the simulation finished at 22:24:45 UTC; the mechanical change B8 allows, nothing
else). V2's P(retire by read 2 | null), 2,000 worlds per scenario (sim/out/stats_S*.json, results.json):
drops S0 0.0435, S2 0.0150, S3 0.0900; exits S0 0.0320, S2 0.0285, S3 0.0285. Drops exceed 0.05 in S3, so B8 tries
the contingency quantiles from the same draws: 99%: S0 0.0245, S2 0.0010, S3 0.0600 (S3 above 0.05: fails);
99.5%: S0 0.0140, S2 0.0000, S3 0.0465 (all within 0.05; Monte Carlo SE of the S3 figure 0.0047). The drops'
threshold quantile is therefore 99.5%: c(n, L) for drops = the 99.5% quantile of the same t for n independent
N(0, 1) values with L = 5 (same 200,000 draws and seed; e.g. c(115, 5) = 2.82, c(230, 5) = 2.70). Exits are within
0.05: unchanged at 97.725%. Lags, units, scope, reads and the decision do not change. Part A point 4's threshold
sentence is read with 97.725% for exits and 99.5% for drops (A11_earlystop.md carries the text). Cause, for the
record: x3 events cluster across names on the same ordinary day (2022-2025 daily count variance 75.7 against 2.65
for independent names), so when the model has a systematic offset from the market the unit values are skewed and
the t's left tail is heavier than a normal's; the S3 excess is that skew, not autocorrelation (drops' lag-1
autocorrelation of d_u is 0.05-0.10). S1 (99 heavily overlapping windows, report only) gave 0.131 at 97.725% and
0.000 at 99.5%; S4 (report only) 0.0385 and 0.0120.

E6 (2026-12-11 22:37 UTC; clarification of E5's cause sentence only, no change to any rule or number used). E5
quoted the 2022-2025 daily x3 count over all origins (variance 75.7 against 2.65 for independent names). Over
ordinary origins only, the population the rule uses, it is variance 39.5 against 2.09 (mean 2.13 a day, 803
sessions, maximum 91 names on one day); over selloff origins 430 against 8.4. The clustering E5 describes holds on
ordinary days. Also recorded here: after E5, a supplementary power table that RULE.md did not fix in advance was run
on the same saved worlds (sim/extra_power.py, sim/out/extra_power.json; more Deltas, the adopted thresholds); it
chooses nothing and changes nothing.
