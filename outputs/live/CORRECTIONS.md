# Corrections to published live outputs (append-only)

Published files are never edited. A correction is a dated entry here,
with how it was computed.

## 2026-12-01: SNDK's five-session drawdown (gap mask)

Yahoo's pull had no SNDK bars for 2026-11-20..11-25. Its 2026-11-27
bar (restored from the archive) was therefore measured from the
2026-11-19 close, a drawdown over five sessions, and the frozen filter read
it as one session's. In v3's estimation window P(x >= 3) is 3.4% for a
one-session x and 17% for a five-session x.

The gap mask (`research/live/guard.py`, docs/LIVE.md "Guards") sets such a
stock-day to MISSING before the filter runs. Below, the published values
are compared with the guarded ones, on the same Yahoo source and pull
(data/raw/live.parquet of 2026-12-01 02:25 UTC).

| output | published | guarded |
|---|---|---|
| model 1 on 11-27: stocks with x >= 3 | 1 (SNDK) | 0 |
| model 1 on 11-27: M_pct | 1.932 (`trading/live/live_2026-11-27.json`, `live_2026-11-30.json`) | 1.918 |
| model 1 on 11-27: most afraid | SNDK 1.85, AMBA 1.82, LSCC 1.68, APH 1.67, MU 1.65 | AMBA 1.82, LSCC 1.68, APH 1.67, MU 1.65, TSM 1.64 |
| forecast for 11-30 (`forecast_2026-11-30.json`): SNDK's q_next | 7.6% (rank 2 of 133) | no forecast (its 11-27 bar is masked) |
| forecast for 11-30: model mean count | 7.22 | 7.14 |
| forecast for 11-30: M_pct at the forecast's close | 1.932 | 1.918 |
| score of 11-27 (`score_2026-11-27.json`): count, Brier | 1 (SNDK), 0.0104 / 0.0081 | 0, 0.0039 / 0.0011 (already corrected in `score_2026-11-27_guarded.json`) |
| score of 11-27: realized M_pct | 1.932 | 1.918 (Yahoo); 1.9185 on the forecast's own Robinhood source |

No flag changes: 11-27 and 11-30 stay unflagged. Model 2's tickets are
unchanged, since SNDK had no ticket on either day.

The 12-01 forecast (`forecast_2026-12-01.json`, made from the 11-30
close) is unchanged apart from the 5-session basket-volatility line. Its
q_next for every stock, its count and its market sections are identical
under the mask. SNDK has no forecast there either, because its 11-30 Yahoo
close is missing. The 5-session volatility point moves from 56.94% to
56.97%, because SNDK's five-session return no longer enters the basket's
11-27 return.

**With Robinhood's complete history** (daily bars for all 134 names,
2026-11-13..11-30, fetched 2026-12-01 10:05 UTC and saved from the session
transcript by `research/live/rh_bars.py`), SNDK has every bar. The gap mask
changes nothing there.

| output | published | Robinhood history |
|---|---|---|
| SNDK on 11-27 | x 3.25 (a five-session drawdown), Z 1.85, P(panic) 0.201 | x = 0 (its low, 77.10, stayed above the 11-25 close, 73.61), Z 1.45, P(panic) 0.074 |
| SNDK's q_next for 11-30 | 7.6% (rank 2) | 6.07% (rank 28) |
| model 1 on 11-27: M_pct | 1.932 | 1.929 |
| model 1 on 11-27: stocks with x ≥ 3 | 1 (SNDK) | 0 |

From 2026-12-02 the live forecasts use the Robinhood source when its bars
cover the forecast's close (docs/LAYERS.md, daily routine).

## 2026-12-01 (afternoon): three slips in the entry above and in the first guarded scores

From the verification review of the guards and layers (research/trading/v2/LOG.md).

1. **"1.9185 on the forecast's own Robinhood source"** (the first table,
   last row). That value used Robinhood's history through 11-25 plus Yahoo's
   raw 11-27 rows, which the Robinhood branch appended without the archive's
   restored bars. Yahoo's raw pull had no SNDK bar that day. With
   Robinhood's own 11-27 bars, saved later the same morning, the value is
   1.928590 (`score_2026-11-27_guarded_r2.json`); an archive-restored Yahoo
   bar gives 1.928584. No flag, band or count changes.
   `extra_scores.json` labelled its 11-27 band row 'robinhood' for the same
   reason, although the bars behind it were Yahoo's. Its numbers (stressed,
   RPS 0.050) are the same on either. From 2026-12-02 a Robinhood-source
   score waits for Robinhood's own final bars and records which bars it used
   (docs/LIVE.md, guard 5).
2. **The first guarded scores of 11-27 and 11-30** were written by the
   superseded `research/live/score_guarded.py`. They used the origin-bar rule
   on the Yahoo source, before the gap mask existed. They stand as first
   scores; the script now refuses to run.
   - 11-30: every scored number is identical under `guard.py score`: count
     0, M_pct 1.7231, Brier 0.002989 / 0.001142, not flagged. Only the
     bookkeeping differs: `guard.py` would list SNDK as left out (133 stocks
     scored, scoreable).
   - 11-27: M_pct is 1.932 as written, 1.918 on masked Yahoo and 1.929 on
     Robinhood (the r2 revision). Count 0 and Brier about 0.0039 in all
     three. Not flagged on any.
3. **Rank.** "rank 2 of 133" in the first table should read "rank 2 of 134":
   `forecast_2026-11-30.json` covers 134 names.

The extra scores are now written once per target and outcome
(`outputs/live/extra_scores/`). The band rows of 11-27 and 11-30 are
carried over from `extra_scores.json` as first published.


## 2026-12-01 (evening): the extra-score views, and the 11-27 band row's bars

From the verification of the afternoon's fixes (research/trading/v2/LOG.md).

1. **Views, not records.** `EXTRA_SCORES.md` and `extra_scores.json` are
   rebuilt from the write-once files in `outputs/live/extra_scores/` on
   every run. Their shape changed on 2026-12-01: each outcome now carries
   its own source and the bars it used. The per-outcome files are the
   record; the two views are regenerated, never edited by hand.
2. **The carried-over band rows** of 11-27 and 11-30 are taken from the
   commit that first published them (32a889e), and from nowhere else. The
   11-27 row records the bars item 1 of the entry above names: Robinhood's
   history through 11-25 plus Yahoo's raw 11-27 rows. It was published as
   'robinhood'. Its numbers (stressed, RPS 0.050) are unchanged.
