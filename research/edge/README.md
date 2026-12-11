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
quotes came from (`chains_source`), the market coverage, and the file's sha256. A run does not start after its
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
| `other`, `other_name` | a challenger or context column (e.g. `K1_challenger` on exits, `model1_F2` on drops) |
| `unit` | `prob`, `return`, `sessions`, `fraction`, `level`, `pct`, `usd_bn`, ... |
| `model_engine`, `market_method`, `model_version` | engines and the full version string |
| `flags`, `detail`, `note` | data-quality flags and plain notes (glossary below) |
| `part`, `maps_to`, `info_date`, `base_session` | which builder wrote the row; tickers a supply print maps to; when inputs were known |

## Sections, by ask

| ask | section | key | main events |
|---|---|---|---|
| 1 exits | `exit` | ticker (134 names + SMH) | `target` (+20% before a -15% close, before the next report), `stop`, `time`, `e_ret`, `e_days`, `e_ret_given_stop`, `le20_given_stop`, `ret_le25`, `kelly_half`, `kelly_half_excess` |
| 1 SMH call | `call` | `SMH_C_<expiry>_<strike>_3m_t20` (GTC at +20%), `..._2m_t2x` (GTC at 2x) | `target`, `time`, `e_ret`, `p_loss_gt50`, `ret_q05/q50/q95`, Kelly |
| 2 pressure | `pressure` | `credit`, `hy_oas`, `ust2y_par`, `ust30y_tyx`, `ust30y_par`, `vix_vix3m`, `spy`, `c9` | `second_break`, `gt_4.61`, `touch_ge_5.06`, `close_gt_5.481`, `close_ge_1.10`, `close_le_701.18`, `fires`, at 1, 5 and 21 sessions; `*_by_<date>` rows match a prediction-market contract |
| 3 events | `events.list`, `events.move`, `events.beat`, `events.mu`, `events.tgtx`, `events.reg` | `NAME:report-date` | move quantiles `R_q05..R_q95` vs the option-implied ones, `E_absR` vs `straddle_move`, `eps_beat_consensus`, `rev_gt_<X>B`, the owner's thresholds (MU `fq2_rev_guide_mid_gt_61.5B`, TGTX `q4_us_briumvi_gt_265M`) |
| 4 supply | `supply_mem`, `supply_gpu`, `supply_tsmc`, `supply_odm`, `supply_korea`, `supply_capex` | series and print | `point`, `q05..q95`, `p_gt_<X>` / `p_above_<X>`; `maps_to` names the companies a print moves |
| 5 drops | `drop` | ticker | `x3_next_session` (next session's low at least 3 robust sigmas below the prior close, model 1's scale), `front_close_le_level` (the exact companion: the front pre-report expiry's close at or below that move scaled to the expiry) |

## Reading the gap

- **Options (the SMH call rows):** under Q an option is fairly priced at its mark, so Q's expected return is
  about minus the spread. A P - Q gap in odds or expected return is a real disagreement with the option price.
- **Stocks (the exit rows):** under Q every exit rule earns about the T-bill rate for the days held, whatever
  the barriers. So the P - Q gap in `e_ret` is mostly the assumed equity premium: beta x 5% a year, a fixed
  prior, not fitted. It is not mispricing. The gap in `target` and `stop` odds is information about the path.
- **Kelly:** `kelly_half` is half the long-only Kelly fraction under that column's distribution.
  `kelly_half_excess` is the same, measured over the T-bill return for the expected days held. Under Q it is
  about zero by construction. Under P it mostly reflects the assumed premium. **Every Kelly column is
  informational until promotion (below).**
- **Drops:** rank by `gap` or by log(model/market). The market side is approximate: options price a
  distribution at expiry, not one session's low. `front_close_le_level` is the exact comparison.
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
  - In 13 selloff episodes B1 was better in 10, t 1.58 (4.42 without the 2025-03-03 episode). That is
    suggestive, below the bar, and promotes nothing.
- **Drop engine:** K1 beat the trailing 250-session frequency in 2024-25 (t 2.48), so K1 runs the drop rows
  while B1 runs the exits.
- **Pressure (PRESSURE.md section 3):**
  - SPY small dips: the GARCH family beat lognormal (t -2.0 to -4.5).
  - VIX/VIX3M: beat climatology in every cell, but over-confident (slope 0.54 at 21 sessions).
  - HY spread rows understate odds in trending widenings.
- **Events (EVENTS.md section 6):**
  - The fat-tailed mixture beat a normal on reaction days by 0.109 nats per event in 2026 (t 2.3).
  - Full windows: +0.011 (t 1.2, not significant).
  - There is no option history, so model vs straddle can only be tested forward.
- **Supply (SUPPLY.md section 3):** out-of-sample coverage, with rows flagged `undercovered_cov90` where 90%
  intervals covered too little. None of the series has a published quantitative link to the company numbers
  in `maps_to`.

## Scoring and promotion

- `python -m research.edge.scoreedge` resolves every due row from official closes and session highs, and
  from `outputs/edge/outcomes.csv` for published numbers. It writes log scores and Brier scores for model,
  market and owner columns to `outputs/edge/scores/` (`summary.json`, `summary_events_supply.json`, row files).
- **Promotion (the owner's standing rule, fixed in PREREG_P section 10):**
  - A selloff day is a VIX close at least 1.25 x its prior 50-session mean. Episodes are more than 5 sessions
    apart.
  - Per episode, d = the mean over names of (model log score - market log score) for the pm run of its first
    day.
  - The model may size trades only after at least 12 resolved episodes, with mean d > 0, t >= 2, and t >= 2
    without the most influential episode.
  - Expect about 4-5 episodes a year, so not before about 2029.

## Common flags

| flag | meaning |
|---|---|
| `q_suppressed:<why>` | market column left blank for this name: `spot` or `forward` (option-implied spot more than 3% from the price used), `smile_fit`, `straddle_fit`, `few_quotes`, `iv_rmse` |
| `no_pre_event_expiry` | no listed expiry before the next report, so no market odds |
| `q_martingale_check` | Q's stopped expected return missed the carry by more than 3 Monte Carlo SE (and 0.2%) |
| `b0_post_event` | the owner's convention used an expiry after the report |
| `date_estimated`, `date_unconfirmed`, `timing_unknown` | next-report date guessed from last year, unconfirmed, or before/after the close unknown |
| `close_from_intraday`, `spy_close_from_intraday` | a missing official close was filled from 5-minute bars |
| `q_error:<why>` | the market side failed (reason given); the model side stands |
| `judgmental_inputs` | credit hazards include judgment (PRESSURE.md section 5) |
| `whisper_unavailable` | no whisper number published in the read window; the row is blank, never estimated |
| `no_score`, `beyond_validated_horizon`, `low_confidence`, `base_rate_only` | logged for context; not scored, or weaker evidence |
| `undercovered_cov90` | this procedure's 90% intervals covered too little out of sample |

Never place, route or approve an order from these files. They are research output.
