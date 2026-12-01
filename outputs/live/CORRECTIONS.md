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
