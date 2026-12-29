# Do unused connector fields improve model 1? Written before any result (2026-12-29)

Names: model 1's 134. Rows: model 1's saved in-sample file, 2023-07-07..2026-11-23. Nothing after 2026-11-27 is read.
Walk-forward: fit on rows with targets up to 2024-12-31 -> score 2025; fit up to 2025-12-31 -> score 2026. Baseline and
candidate are refitted on the same rows by the same loss, so the only difference is the extra field.
(Model 1's own q_next was fitted through 2026-11-23, which flatters the BASELINE, so gains are understated if anything.)

Targets
- DROP: the target session's low is >= 3 usual moves below the prior close (model 1's sharp drop). Log loss, logistic.
- FURTHER (T1 only): the low falls >= 2 usual moves below that session's OPEN. Log loss, logistic.
- SWING: realized variance of the next 5 close-to-close returns, as in the volatility add-on. QLIKE.
Baselines: DROP/FURTHER = [1, logit q_next, report-day flag]; SWING = [1, log(kappa sigma~)^2, E5] (the add-on's form).

Candidates (feed -> fields)
- T1 morning price: g = ln(prior close / open) / usual move; own g+ and g-, and the 134-name median g+ and g-.
     Rows with g >= 3 already count as a drop at the open: probability 1 for both... the baseline cannot know that, so DROP is
     also reported on rows with g < 3 only (the honest number). FURTHER has no such overlap.
- T2 daily open/high/low ranges: v = overnight^2 + Rogers-Satchell; log means over 1, 5, 21 sessions relative to usual move^2.
     Control C2: the same three windows built from close-to-close squares only (fields the model already has).
- T3 volume: log(today / mean of prior 20), log(5-day mean / 60-day mean).
- T4 off-exchange short share (Quiver get_dark_pool = FINRA daily file): s = short/total; today's and the 5-day mean's z-score
     against the name's own prior 60 sessions. Also DIRECTION: top minus bottom fifth by the 5-day z, next 5 sessions' return.
- T5 VIX from the index feed: log(VIX) and log(VIX/VIX3M).
Tests: T1 DROP(g<3), T1 FURTHER, T2..T5 x {DROP, SWING}, T4 DIRECTION = 11. t from daily means with Newey-West
(5 lags DROP/FURTHER, 10 lags SWING/DIRECTION).
Bar: t >= 3 (|t| for DIRECTION) over 2025-26 pooled AND the same sign in each year. Everything is reported, pass or fail.
Plain-number readouts: hit rate of the 5 highest-odds names each day; typical miss of the 5-day swing forecast.
