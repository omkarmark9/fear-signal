# Extra scores (reported, never flagged)

Built by `research/live/extra_scores.py` from the write-once files in `outputs/live/extra_scores/` (one per target and outcome, scored on the forecast's own source once its bars are final). A blank cell is an outcome not known yet.

| target | band (RPS, p given) | calm within 5 (p, happened, Brier) | 5-session vol (realized, 80% range, inside) |
|---|---|---|---|
| 2026-11-27 | stressed (0.050, 0.58) | 0.00, no, 0.000 | 54%, 46%-120%, yes |
| 2026-11-30 | stressed (0.023, 0.59) | 0.31, no, 0.098 | 56%, 41%-107%, yes |
| 2026-12-01 | uneasy (0.071, 0.48) | 0.50, no, 0.250 | 55%, 39%-102%, yes |
| 2026-12-02 | uneasy (0.026, 0.57) | 0.72, no, 0.518 | 46%, 37%-95%, yes |
| 2026-12-03 | uneasy (0.048, 0.46) | 0.83, yes, 0.029 | 47%, 35%-91%, yes |
| 2026-12-04 | uneasy (0.102, 0.28) | 0.88, yes, 0.014 | 57%, 34%-88%, yes |
| 2026-12-07 | uneasy (0.026, 0.57) | 0.72, yes, 0.078 | 46%, 36%-93%, yes |
| 2026-12-08 | uneasy (0.024, 0.59) | 0.68, yes, 0.102 | 40%, 36%-94%, yes |
| 2026-12-09 | calm (0.059, 0.53) | 0.85, yes, 0.021 | 39%, 33%-86%, yes |
| 2026-12-10 | uneasy (0.165, 0.15) | 0.94, yes, 0.004 | 50%, 31%-81%, yes |
| 2026-12-11 | calm (0.038, 0.62) | 0.88, yes, 0.014 | 57%, 32%-84%, yes |
| 2026-12-14 | calm (0.006, 0.85) | 0.94, yes, 0.004 | 58%, 31%-80%, yes |
| 2026-12-15 | calm (0.001, 0.95) |  |  |
| 2026-12-16 | calm (0.000, 0.97) |  |  |
| 2026-12-17 | calm (0.000, 0.98) |  |  |
| 2026-12-18 | calm (0.000, 0.99) |  |  |
| 2026-12-21 |  |  |  |

Sessions with a band outcome: 16; mean RPS 0.040. Calm-within-5 outcomes: 12, mean Brier 0.094. Volatility outcomes: 12, inside the 80% range 100%.
