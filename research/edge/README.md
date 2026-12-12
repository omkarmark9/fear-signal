# Edge run files: a reader's guide

The owner's weekend ask (2026-12-10) wanted real-world odds that can disagree with the options market, logged
before the outcome and scored against the market. Each run writes one file. A row is one name or event,
with the model's number (P, real-world), the market's number (Q, option-implied or a prediction-market price),
and the model version. The design docs are PREREG_P.md (asks 1 and 5, the run file, scoring and promotion),
PRESSURE.md (ask 2), EVENTS.md (ask 3) and SUPPLY.md (ask 4).

## When files land

| run | starts (New York) | prices used | file (`outputs/edge/runs/`) |
|---|---|---|---|
| am | 06:35 weekdays | the last close; option quotes from the 18:25 evening snapshot | `<last session>_am.csv` |
| pm | 14:53 weekdays (lands about 15:10, before the 15:25 decision) | live quotes; that day's bar is partial | `<today>_pm.csv` |

Each csv comes with a `.run.json` manifest. It lists every part's exit code and row count, where the option
quotes came from (`chains_source`), the market coverage, each part's `model_versions`, and the file's sha256.
Since A10 it also gives:
- `regime`: section 10's selloff label for the origin (VIX close, its prior 50-session mean, the ratio, `selloff` or
  `ordinary`, whether the day starts an episode, sessions since the previous selloff day), on the scorer's VIX
  series. A pm run's origin close is not known yet: `origin_vix_missing`, with the close that would make it a
  selloff. 2026-12-10: ratio 1.308, a selloff and an episode's first day.
- `warnings` (details in `warnings_detail`): `part_not_included:<part>` (a requested part is missing),
  `spy_q_error` (SPY's market column was not priced), `spy_snapshot_not_ok` (am runs: the evening snapshot
  recorded that SPY's chains were not archived), `vix_source_stale` (the VIX series ends before the last completed
  session). The scheduled messages are to quote them (a change to the scheduled tasks, outside the repository).
- `market_coverage_detail`: coverage against the rows that could have a market (supply rows that name a contract,
  122 of 125 on 2026-12-10_am, rather than 122 of 441; pressure's SPY/C9 rows apart) and the exits without a market
  by cause.
- From A11, `earlystop_retired_sections` (present only after an early-stop retirement, or when an unreadable state file fails closed on or after 2027-06-10): the sections (`exit`,
  `drop`) whose `model` and `gap` this run wrote blank with flag `retired_A11` (an exit retirement also blanks the
  SMH call rows). `earlystop_state_unreadable` (only when `outputs/edge/scores/earlystop_state.json` could not be
  read): the error, the basis used instead (the previous `summary.json` block; else, before 2027-06-10, both sections
  open; on or after it, fail closed with flag `retired_A11:state_unreadable`); the run is never stopped by it. The events part's own manifest gives
  `reaction_scale_c3b` and `reaction_scale_c1_challenger` (EVENTS.md section 3).

The exits part also writes `<run>.wide.csv`, one row per name with its inputs and every engine's numbers. Since A10
it ends with the gap attribution (`pivh_*`, `pivhrf_*`, `gapvol_*`, `gapdrift_*`, `gaprest_*`; below),
`vol_ratio_b1_iv`, `sigma_T252_ann`, `vol_state`, the B1S challenger (B1 with its 63-session vol shrunk toward the
252-session vol; logged and scored, never sizing anything: `sd_b1s`, `sigma_B1S_ann`, `b1s_target`, `b1s_stop`,
`b1s_time`, `b1s_e_ret`), `hold_to_report` and `n_pre_planned`.

A run does not start after its
deadline (09:25 am, 15:50 pm), and a part still running at the deadline is left out and named. A logged file
is replaced only by an explicit rerun before the deadline, for a transient failure (network, throttling), and
the run message says so. Files are committed to git the same day, before any outcome can be known.

## Columns

| column | meaning |
|---|---|
| `run`, `origin`, `asof_ny` | run id, the session the forecast starts from, when it was written |
| `section`, `key`, `event` | what is forecast: the section (below), the name or event, the outcome |
| `horizon_sessions`, `exit_day` | horizon in sessions; the last day of the hold (exits: the last session before the next earnings reaction, or the 63rd session if none) |
| `S0` | the price the barriers are set from |
| `model` | real-world (P) probability, or a level or return (see `unit`) |
| `market` | option-implied (Q) value, or a Polymarket/Kalshi price; blank when no market exists or it failed a check |
| `gap` | `model - market` |
| `owner` | the owner's current convention (B0: driftless lognormal at the ATM implied vol), where computed |
| `other`, `other_name` | a challenger or context column (e.g. `K1_challenger` on exits, `model1_F2` on drops; on the event move rows `P0_scale_1.4` in A10's runs and, from A11 (2026-12-14), `C1` (A10's reaction scale), `B1S_challenger` on the SMH call rows, `K1_lows_challenger` on the SPY December-low ladder; from A11 (2026-12-14) `rw63_pathboot_challenger` on the 2y `touch_ge` rows). Challengers are scored beside the model and never size anything |
| `unit` | `prob`, `return`, `sessions`, `fraction`, `level`, `pct`, `usd_bn`, ... |
| `model_engine`, `market_method`, `model_version` | engines and the full version string |
| `flags`, `detail`, `note` | data-quality flags and plain notes (glossary below) |
| `part`, `maps_to`, `info_date`, `base_session` | which builder wrote the row; tickers a supply print maps to; when inputs were known |

## Sections, by ask

| ask | section | key | main events |
|---|---|---|---|
| 1 exits | `exit` | ticker (134 names + SMH) | `target` (+20% before a -15% close, before the next report), `stop`, `time`, `e_ret`, `e_days`, `e_ret_given_stop`, `le20_given_stop`, `ret_le25`, `kelly_half`, `kelly_half_excess` |
| 1 SMH call | `call` | `SMH_C_<expiry>_<strike>_3m_t20` (GTC at +20%), `..._2m_t2x` (GTC at 2x) | `target`, `time`, `e_ret`, `p_loss_gt50`, `ret_q05/q50/q95`, Kelly. Since A10 (edge-live-1.4) `target` is the contract trading at or above the limit on a session up to the sell-by date (filled at the open if it opens there, else at the limit); `time` is the bid at the sell-by close. P, Q and the owner price a stricter proxy, the contract's mark reaching the limit: a trade can print at the ask, about half a spread above the mark, so the resolved target is expected at least as often as any column prices it, which favours the highest target odds (PREREG_P A10 (f)). The detail names the contract |
| 2 pressure | `pressure` | `credit`, `hy_oas`, `ust2y_par`, `ust30y_tyx`, `ust30y_par`, `vix_vix3m`, `spy`, `c9` | `second_break`, `gt_4.61`, `touch_ge_5.06`, `close_gt_5.481`, `close_ge_1.10`, `close_le_701.18`, `fires`, at 1, 5 and 21 sessions; `*_by_<date>` rows match a prediction-market contract |
| 3 events | `events.list`, `events.move`, `events.beat`, `events.mu`, `events.tgtx`, `events.reg` | `NAME:report-date` | move quantiles `R_q05..R_q95` vs the option-implied ones, `E_absR` vs `straddle_move`, `eps_beat_consensus`, `rev_gt_<X>B`, the owner's thresholds (MU `fq2_rev_guide_mid_gt_61.5B`, TGTX `q4_us_briumvi_gt_265M`); since A10 the unscored decomposition rows `E_absR_nonevent_part`, `event_share_of_logvar`, `nonevent_vol_ann`, `event_sd_log` (its market side, the straddle less the pre-event IV, is a normal approximation that ignores the term structure between the IV's expiry and the event's) |
| 4 supply | `supply_mem`, `supply_gpu`, `supply_tsmc`, `supply_odm`, `supply_korea`, `supply_capex` | series and print | `point`, `q05..q95`, `p_gt_<X>` / `p_above_<X>`; `maps_to` names the companies a print moves |
| 5 drops | `drop` | ticker | `x3_next_session` (next session's low at least 3 robust sigmas below the prior close, model 1's scale), `front_close_le_level` (the exact companion: the front pre-report expiry's close at or below that move scaled to the expiry) |

## Reading the gap

- **Why the exit odds differ from the market (A10's wide-file columns):** `gapvol_*` is the part of the gap that
  B1's own volatility explains (P against B1 run on the same draws at the horizon implied vol `iv_h`), `gapdrift_*`
  the CAPM drift (that run against the same at the risk-free drift) and `gaprest_*` the rest: the engine
  difference between B1 and the market's filtered historical simulation at equal ATM vol (bar shape, GARCH, smile
  tilt, carry), which is not a P error. On 2026-12-10_am the mean `target` gap over the 112 names with a published
  Q, +0.0484, was +0.0087 vol, +0.0135 drift and +0.0262 rest. **The gap is mostly engine shape and CAPM drift;
  which engine is right is untested.**
  `vol_ratio_b1_iv` (B1's vol over `iv_h`) and `vol_state` (63- over 252-session vol) show the vol state.
- **Options (the SMH call rows):** under Q an option is fairly priced at its mark, so Q's expected return is
  about minus the spread. A P - Q gap in odds or expected return is a real disagreement with the option price.
- **Stocks (the exit rows):** under Q every exit rule earns about the T-bill rate for the days held, whatever
  the barriers. So the P - Q gap in `e_ret` is mostly the assumed equity premium: beta x 5% a year, a fixed
  prior, not fitted. It is not mispricing. The gap in `target` and `stop` odds is information about the path.
- **Kelly:** `kelly_half` is half the long-only Kelly fraction under that column's distribution.
  `kelly_half_excess` is the same, measured over the T-bill return for the expected days held. Under Q it is
  about zero by construction. Under P it mostly reflects the assumed premium. **Every Kelly column is
  informational until promotion (below).**
- **Drops:** rank by `gap` or by log(model/market). The market side is approximate (flag `approximate`): options
  price a distribution at expiry, not one session's low. `front_close_le_level` is the exact comparison.
  `le20_given_stop` on the exit rows is the chance a stop fills at -20% or worse (a gap through the stop).

## What has been validated (before the live record)

- **Exits, P:** the GARCH model with jumps and fat tails (K1) won the 2024-25 selection. It then lost the one-shot
  2026 confirmation to plain lognormal at trailing 63-session volatility (B1), t -2.88. So production uses B1,
  and K1 is logged as a challenger.
- **Exits vs implied-vol odds, 2023-2026 (seven underlyings with free implied-vol indices: SPY, QQQ, AAPL, AMZN,
  GOOGL and IBM from 2023, SMH from 2025-09-16; 4,511 forecasts):**
  - Pooled: no edge (B1 minus implied-vol odds -0.049 per forecast, t -0.89).
  - The implied-vol odds here are a one-vol stand-in (driftless lognormal at the 30-day volatility index, no smile),
    not the owner's convention. They forecast 2.4 times too many stop-outs (0.144 vs 0.061 realized; B1 0.089).
    No error bar; most of the gap is from 2023-24 (forecast 0.113 and 0.092 vs realized 0.005 and 0.000), and
    in 2025 they were close (0.158 vs 0.144).
  - In 13 selloff episodes B1 was better in 10, t 1.58 (4.42 without the 2025-03-03 episode), as A4 read it.
    A10 restated it (results/a4_restated.md): SPY's 2024 rows had a NaN beta, and A4 used non-session VIX dates.
    Restated, B1 minus implied-vol odds is -0.050 pooled (t -0.91) and +0.035 on the episodes (t 0.39). The
    2023-25 episode advantage came from SPY's 5 rows (+0.276, against -0.006 on the other 29), so it is not
    evidence that the model beats the options on single names or sector ETFs on selloff days.
- **Drop engine:** K1 beat the trailing 250-session frequency in 2024-25 (t 2.48), so K1 runs the drop rows
  while B1 runs the exits.
- **Pressure (PRESSURE.md section 3):**
  - SPY small dips: the GARCH family beat lognormal (t -2.0 to -4.5).
  - VIX/VIX3M: beat climatology in every cell, but over-confident (slope 0.54 at 21 sessions).
  - HY spread rows understate odds in trending widenings.
- **Events (EVENTS.md section 6):**
  - The fat-tailed mixture beat a normal on reaction days by 0.109 nats per event in 2026 (t 2.3).
  - Full windows: +0.011 (t 1.2, not significant).
  - From A10 the reaction-day scale is C1, which lets the reaction size grow with a name's long-run vol at the
    pooled elasticity (about 0.6) instead of 1. It passed a rule written before it was scored: +0.0218 nats on
    2024-25 reaction days, t 2.81 by date, 2.60 by week, 1.81 by month. The gain sits mostly in names with few
    past reactions.
  - From A11 (runs from 2026-12-14) the reaction-day scale is C3b: C1's form on idiosyncratic vol (each name's
    residual vol after SPY and SMH, trailing 252 sessions), with the total vol when the residual vol is missing
    (note `idio_fallback`). Under a rule written before it was scored: +0.0161 nats per 2024-25 reaction, t 3.34
    by date, 3.08 by week, 2.39 by month, mostly from 2024 (2025: +0.0040, t 0.59 by week); window +0.0069, t 2.90
    by week. Three candidates were tested on data that motivated them, with no multiplicity correction. C1, the
    displaced scale, is logged in `other` (`C1`) and scored beside it; the forward record is the clean test. On the
    2026-12-11_pm inputs C3b narrows the near events: E|R| ORCL 13.9% -> 13.5%, JBL 11.0% -> 9.8%, MU 16.2% -> 13.8%.
  - There is no option history, so model vs straddle can only be tested forward.
- **Supply (SUPPLY.md section 3):** out-of-sample coverage, with rows flagged `undercovered_cov90` where 90%
  intervals covered too little. None of the series has a published quantitative link to the company numbers
  in `maps_to`.

## Scoring and promotion

- `python -m research.edge.scoreedge` resolves every due row from official closes and session highs, and
  from `outputs/edge/outcomes.csv` for published numbers. It writes log scores and Brier scores for model,
  market and owner columns to `outputs/edge/scores/` (`summary.json`, `summary_events_supply.json`, row files).
  Challenger columns (`other`, and B1S from the wide file as `b1s`) are scored beside the model.
- From A11 every scored row in the row files (`rows.csv`, `rows_events_supply.csv`, the pressure rows) carries
  `resolved_on`: the New York session date of the official bar or publication that resolved it (an exit row: the bar
  its target, stop or time exit fell on; an x3 row: its session; the front row: its expiry close; a pressure row: its
  first hit, or its window's last session when it did not hit; an event move row: its exit day; a published number:
  the New York date of its publication). The early stop reads only this date.
- A session's bar counts as its close only if it was fetched after that session's close (A11 scorer fix, retro). The
  Cboe VIX and VIX3M files and the S&P 500 panel (C9's gauge) are refreshed by the pm run at 14:53, so a row dated on
  a session that had not closed when its file was fetched is dropped before scoring; `vix_source.capture_cut` lists
  any VIX rows dropped that way. A refresh of the panel (merged into the cached file) first drops the rows its last
  fetch took before their session's close, so a ticker whose download fails never keeps a pre-close value.
- An x3 row resolves on the session it names (its `exit_day`). A row that cannot resolve is void once 5
  completed sessions pass with no official bar for its name on its resolving day, or, when its name has no official
  bar on the origin, once 5 completed sessions follow the origin; void rows are listed, never scored.
- Beside the scores, never changing them: `react_inside_window` marks exits whose window turned out to hold a
  confirmed report's reaction; `pressure_market_clean` repeats the pressure comparisons on the rows whose logged
  book passes A10's quote rule; `call_rows_informational` gives the SMH call rows resolved by
  `research/edge/callres.py` (rows logged before A10 are `void_pre_A10`; a row is scored only from a complete
  per-contract record through its sell-by, whatever its outcome, and is void if the record stays incomplete).
  `vix_source` says how fresh the VIX series is (warning `vix_source_stale`).
- **Early stop (A11; PREREG_P A11, `research/edge/earlystop.py`):** `summary.json` carries an `earlystop` block per
  section (`exit`, `drop`). Between reads it shows only counts: the state (`waiting`, `read_due`, `read`, `retired`,
  `lapsed`), the read dates (2027-06-10 with data through 2027-06-09, 2027-12-10 with data through 2027-12-09), the
  units complete (`n_units`) and pending (`n_units_pending`) on ordinary (non-selloff) days, the units whose rows
  were all void and the void rows, the lag L, the quantile q and the minimum 2(L + 1) units (`progress` repeats them
  with their data date). This block shows no mean, SE, t or threshold before a read is made. Of the scorer's outputs on these rows only this block is
  counts-only: A10's all-days model-versus-market comparison for `exit:exit3` and `drop:x3_next_session` stays in
  `summary.json` (log score and Brier means, `model_minus_market_logscore` with its t) and every row's scores stay in
  `rows.csv`, so the early stop is not blind; its protection is that the rule (thresholds, quantiles, L, read dates,
  minimums, ordinary days) is fixed in PREREG_P A11, and the owner may replace a threshold by the plain t <= -2 only by
  an amendment dated before the first scorer run after the 2026-12-14 close. A read is taken by the first scorer run
  on or after its read date whose completed sessions and VIX closes both reach its data date, and is recorded whether it is made or not (below
  the minimum: not made, and never made later). A read made shows (`basis: read<n>`, `read`, and the read's entry in `reads`) the
  resolved rows, the mean score difference, its Newey-West t, the threshold c(n, L) and the decision; for
  information only, the plain t <= -2 verdict, a block-bootstrap t (499 resamples), the owner and `other` columns
  against the market, and `offset`: per event, the mean over the read's units of the mean over each unit's resolved
  rows of model minus market probability (and of log(model / market)), beside the same offset in the simulation's
  templates (S0 as logged, S3 doubled, S5 tripled; evaluated at each row's logged base, so approximate; the exact
  comparison is `current_log_ratio` against `simulation_log_ratio`) and the simulated false-retire rates. A section is retired only if, at a read,
  the mean is negative and t <= -c. A taken read, made or not, is recorded in `outputs/edge/scores/earlystop_state.json` and
  stands as recorded; after a retirement every later run writes that section's `model` and `gap` blank with flag
  `retired_A11` (market, owner and `other` stay; an exit retirement also blanks the SMH call rows, same engine B1,
  their Kelly sizes included), and section 10 leaves it out (`promotion.excluded_A11`). An unreadable state file
  never stops the scorer: the block names it (`earlystop_state_unreadable`, warning of the same name) and falls back
  as the run builder does. It never adopts, promotes or sizes anything.
- **Promotion (the owner's standing rule, fixed in PREREG_P section 10):**
  - A selloff day is a VIX close at least 1.25 x its prior 50-session mean. Episodes are more than 5 sessions
    apart.
  - Per episode, d = the mean over names of (model log score - market log score) for the pm run of its first
    day, or, if no pm run was logged that day, the next morning's am run (named for the same day:
    `<day>_am`). The VIX closes are Cboe's, with FRED filling gaps, on NYSE sessions only.
  - An episode counts only when every eligible forecast of its run (names with model and market odds for target,
    stop and time) is resolved or void. Until then it is listed as pending, with counts only.
  - The model may size trades only after at least 12 resolved episodes, with mean d > 0, t >= 2, and t >= 2
    without the most influential episode.
  - Expect about 4-5 episodes a year, so not before about 2029.

## Common flags

| flag | meaning |
|---|---|
| `q_suppressed:<why>` | market column left blank for this name: `spot` or `forward` (option-implied spot more than 3% from the price used), `smile_fit`, `straddle_fit`, `few_quotes`, `iv_rmse` |
| `no_pre_event_expiry` | no usable expiry listed before the next report (at least 2 sessions out, before the reaction and the exit), so no market odds |
| `pre_event_quotes_unusable` | such expiries were listed (count in the wide file's `n_pre_planned`) but none had 4 usable out-of-the-money quotes, or, in a replay, none was archived (A10) |
| `report_date_estimated` | the hold ends at a report dated by an estimate or by Nasdaq alone; the report can fall inside the window (A10) |
| `approximate` | x3 drop rows: options price the expiry distribution, not one session's low (section 9) |
| `retired_A11` | exit or drop rows of a section A11's early stop retired (an exit retirement also the SMH call rows): `model` and `gap` blank, market, owner and `other` kept; `retired_A11:state_unreadable` when the state file and the previous summary could not be read on or after 2027-06-10 (fail closed) |
| `r2_window_short:<lag + h>/<n>` | 2y `touch_ge` rows (A11): the anchor lag plus the horizon exceeds the stored 22-session paths, so R2 is left blank in `other` rather than computed on a shortened window |
| `idio_stale:<factor>:<date>` | event move rows (A11): SPY's or SMH's last bar is before the base session, so the idiosyncratic vols leave that session out; `<factor>:none` when the factor is missing from the bars file, and then every name falls back to its total vol (C3b equals C1; note `idio_fallback`) |
| `q_martingale_check` | Q's stopped expected return missed the carry by more than 3 Monte Carlo SE (and 0.2%) |
| `b0_post_event` | the owner's convention used an expiry after the report |
| `date_estimated`, `date_unconfirmed`, `timing_unknown` | next-report date guessed from last year, unconfirmed, or before/after the close unknown |
| `close_from_intraday`, `spy_close_from_intraday` | a missing official close was filled from 5-minute bars |
| `q_error:<why>` | the market side failed (reason given); the model side stands |
| `judgmental_inputs` | credit hazards include judgment (PRESSURE.md section 5) |
| `pm_blank:<why>`, `pm_quote=<bid>/<ask>`, `pm_last=<x>`, `pm_interp=<v>`, `other_venue=<method>:mid=<x>:book=<bid>/<ask>` | pressure (A10): the market cell is blank because the book failed the quote rule (`no_quote`, `one_sided`, `crossed`, `wide_book`: spread above 0.10, `low_liquidity`: Polymarket under $500, `liquidity_unknown`: Polymarket did not report it; joined by `+`), with the book behind it (`pm_quote`) and the last trade (`pm_last`, for the record only, never used); or the value was interpolated between rungs; the other venue of a duplicated event, not used |
| `pm_liq=<x>`, `kalshi_liq=<x>` | pressure (A10): the book's liquidity in US$, when the venue reports it (used by the one-venue-per-event rule) |
| `exit_day_derived` | pressure credit rows (A10): the row was logged without an `exit_day`; the scorer uses the h-th NYSE session after the origin (PRESSURE.md section 1) |
| `rms63/rms252 <ratio> (<rms63>/<rms252>)` | pressure rates rows, at the end of `detail` (A10): the root mean square of the last 63 daily changes over that of the last 252, in the series' units |
| `q_options_touch=<p>` | SPY ladder: the options' own touch probability (Q engine, session lows), when the market fit is clean |
| `drift_end=<date>`, `drift_sens=zero:<p>/last_reading_slope:<p>` | Ornn rows: the drift slope ends at FIT_END; the probability with no drift and with the slope at the last reading |
| `drift_q=DF:..;DL:..;D0:..` | Ornn distribution rows (A11): five quantiles of the monthly average under the production drift, the last-reading slope and zero drift; scored prospectively (`ornn_drift_prospective`, SUPPLY.md 2.2), never a model value. Its value separates the variants with `;`, the flags separator: read it with `ornn_drift_prospective.parse_drift_q`, not by splitting the flags on `;` |
| `odm_shift=<+x>(...)`, `odm_shift_p=<p>` | TSMC December rows (A11): the P-ODM challenger's log shift from the ODMs' Oct-Nov surprises, and each probability under it (SUPPLY.md 2.4); the model is unchanged |
| `selloff_state:on(<day>)`, `selloff_state:off` | every `spy` and `c9` row (A11): whether the VIX selloff state holds (close >= 1.25 x prior-50 mean on the origin or within 5 sessions; `<day>` the latest such session), on the pressure part's VIX closes restricted to NYSE sessions, as section 10's series is. Context only; the S2 challenger is not logged (PRESSURE.md section 9) |
| `interval_sens=<rule>:<p>`, `interval_sens_q90=<rule>:<q05>/<q95>` | TSMC December revenue, Wistron, Gigabyte: the same forecast under the wider interval rule that qualified on checks through 2025 (W0 stays the model) |
| `not_guide_conditioned`, `consensus_unverified` | ORCL revenue ladder: not centred on the company's guide; the consensus came from an unverified fallback. Do not read these rows as edge: a guide-conditioned challenger, with its rule written first, comes before any model value on these ladders is treated as a signal |
| `whisper_unavailable` | no whisper number published in the read window; the row is blank, never estimated |
| `no_score`, `beyond_validated_horizon`, `low_confidence`, `base_rate_only` | logged for context; not scored, or weaker evidence (`beyond_validated_horizon:days=<n>` on Ornn rows: scored, but further past the last reading than the procedure was validated) |
| `undercovered_cov90` | this procedure's 90% intervals covered too little out of sample |

Never place, route or approve an order from these files. They are research output.
