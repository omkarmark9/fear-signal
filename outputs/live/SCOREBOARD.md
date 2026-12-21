# Live forecast scoreboard

| session | count (90% range) | M_pct (90% range) | Brier model / clim | flagged |
|---|---|---|---|---|
| 2026-11-27 | 1 (0-37) | 1.93 (1.60-3.19) | 0.0104 / 0.0081 | no |
| 2026-11-30 | 0 (0-32) | 1.72 (1.32-2.55) | 0.0030 / 0.0011 | no |

**Correction (2026-12-01).** The 2026-11-27 row counted SNDK as a hit. SNDK
had no bars on 11-20..11-25 in that pull, so its x was a 5-session
drawdown, not a one-session one. The guarded score
(`research/live/score_guarded.py`, `score_2026-11-27_guarded.json`) gives a
count of 0 (0-37), a Brier score of 0.0039 / 0.0011, and the row is still
not flagged. 2026-11-30 is unchanged under the guard. From now on, rows are
the guarded scores.

## Guarded scores (research/live/guard.py; from 2026-12-01)

| session | count (90% range) | M_pct (90% range) | Brier model / clim | flagged | source |
|---|---|---|---|---|---|
| 2026-11-27 | 0 (0.0-37.2) | 1.93 (1.60-3.19) | 0.0039 / 0.0011 | no | yahoo |
| 2026-11-30 | 0 (0.0-31.6) | 1.72 (1.32-2.55) | 0.0030 / 0.0011 | no | yahoo |
| 2026-12-01 | 0 (0.0-28.6) | 1.41 (1.11-2.46) | 0.0027 / 0.0011 | no | yahoo |
| 2026-12-02 | 2 (0.0-25.8) | 1.18 (0.85-2.15) | 0.0162 / 0.0151 | no | robinhood |
| 2026-12-03 | 3 (0.0-25.0) | 1.02 (0.69-1.77) | 0.0231 / 0.0220 | no | robinhood |
| 2026-12-04 | 4 (0.0-25.0) | 1.41 (0.56-1.73) | 0.0295 / 0.0290 | no | robinhood |
| 2026-12-07 | 4 (0.0-26.5) | 1.47 (0.85-2.15) | 0.0282 / 0.0290 | no | robinhood |
| 2026-12-08 | 0 (0.0-26.4) | 1.11 (0.90-2.17) | 0.0027 / 0.0011 | no | robinhood |
| 2026-12-09 | 1 (0.0-25.0) | 0.80 (0.65-1.80) | 0.0087 / 0.0081 | no | robinhood |
| 2026-12-10 | 2 (0.0-20.8) | 1.03 (0.36-1.36) | 0.0153 / 0.0151 | no | robinhood |
| 2026-12-11 | 0 (0.0-24.3) | 0.72 (0.57-1.73) | 0.0020 / 0.0011 | no | robinhood |
| 2026-12-14 | 0 (0.0-19.0) | 0.44 (0.30-1.30) | 0.0016 / 0.0011 | no | robinhood |
| 2026-12-15 | 0 (0.0-16.0) | 0.26 (0.03-1.01) | 0.0013 / 0.0011 | no | robinhood |
| 2026-12-16 | 1 (0.0-15.4) | 0.16 (-0.21-0.87) | 0.0081 / 0.0081 | no | robinhood |
| 2026-12-17 | 0 (0.0-14.0) | 0.12 (-0.28-0.78) | 0.0012 / 0.0011 | no | robinhood |
| 2026-12-18 | 0 (0.0-15.2) | -0.21 (-0.33-0.74) | 0.0012 / 0.0011 | no | robinhood |
