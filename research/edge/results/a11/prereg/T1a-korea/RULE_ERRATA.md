# T1a-korea: errata to RULE.md (RULE.md itself is unchanged; sha256 in RULE.sha256)

Written by the second agent (the track was continued after the first agent was stopped at about 16:50 ET), before any
forecast error, score or coverage of any candidate was computed. Each erratum is outcome-free: it concerns the internal
consistency of the partial prints (conditioning inputs), never a full-month outcome.

## E1 (2026-12-11, about 22:05Z): data check (d), lower bound of the total/semis ratio 2.5 -> 1.5

RULE 1(d) drops the total fields of a partial row whose total level is not within 2.5x-12x the row's semis level. The
bound was meant to catch gross parse errors of the total (2022-02 1-10 day: total 71,000 vs semis 3,300, ratio 21.5;
2022-06 1-10 day: 307,700 vs 3,165, ratio 97). It also fires on correct rows of 2026, when semiconductors reached about
half of Korea's exports (2026-12 1-10 day: total 37,700, semis 18,123, ratio 2.08; 2026-05 1-10: 2.15; 2026-06 1-20:
2.43). The lower bound is set to 1.5 (semis share at most two thirds). Effect: no partial row with an outcome published
by 2025-12-31 changes (all have ratios above 2.5; listed in the results under total_checks); only 2026 rows, which
enter nothing but the labelled seen-2026 block, keep their totals. The upper bound (12x) is unchanged.

## E2 (implementation detail, same time): the page-body headline YoY reads the sign from the verb as well

The check (d) compares the parsed total YoY with the headline YoY in the release page body. The page bodies mark
declines with '△' and the verb '감소'; the check now also treats a figure followed by '감소' as negative, so that a body
that omits the '△' cannot produce a spurious mismatch. (The production parser already takes the sign from the verb.)
