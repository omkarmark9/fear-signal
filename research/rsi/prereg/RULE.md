# RSI oversold test on the AI universe — pre-registered rule

Written 2026-12-12 (New York) before any RSI statistic, signal or outcome was computed on this data. The owner
asked to test a trading video's RSI claims on "our stocks". This file fixes every definition, metric, test and
decision statement in advance. Anything not fixed here is labelled exploratory when reported.

## 1. Data (no network, no other data)
- File: `/home/user/fear-signal/data/raw/edge/yahoo/daily_2021_20261210.parquet` (Yahoo daily bars, 157 tickers,
  2021-01-04 .. 2026-12-10, fetched after the 2026-12-10 close; columns date, open, high, low, close, adj_close,
  volume, ...). Read only; copy it, never modify it. Do NOT use `yahoo_live/daily_20261211_pm.parquet` (its last row
  is an intraday 14:53 snapshot).
- Names: the 134 universe names, `fearsignal.universe.tickers()` (PYTHONPATH=src:.). References (side table only):
  SMH, SPY, QQQ.
- Prices: fully adjusted OHLC = open/high/low/close x (adj_close / close), per row. Drop rows with a missing or
  non-positive price. Sessions are the file's dates per name.
- Eligible name-day t: the name has >= 250 prior sessions in the file, every indicator below is defined at t, and
  t + 10 sessions exist (so outcomes are complete). First eligible days are about 2022-01-03; last about 2026-11-25.

## 2. Indicators (per name, known at the close of t; nothing uses a later bar)
- RSI(n): Wilder. Changes d = c_t - c_{t-1}; first average gain/loss = simple mean of the first n gains/losses; then
  avg = (avg_prev x (n - 1) + x_t) / n. RSI = 100 - 100 / (1 + avg_gain / avg_loss) (100 if avg_loss = 0).
  Primary n = 14.
- EMA(span): alpha = 2 / (span + 1), seeded at the first close (pandas ewm(adjust=False)). EMA50, EMA200.
- Swing pivots with half-width k: swing high at t if high_t > max(high_{t-k..t-1}) and high_t >= max(high_{t+1..t+k});
  swing low symmetric with lows (low_t < min before, low_t <= min after). A pivot at t is CONFIRMED and usable only
  from session t + k. Regime structure uses k = 5; the reversal entry and trailing stop use k = 3.

## 3. Regime at the close of t (the video's three checks on the daily chart)
- S (structure, k = 5): the last two confirmed swing highs H_a, H_b (in time order) and the last two confirmed swing
  lows L_a, L_b: up if H_b > H_a and L_b > L_a; down if H_b < H_a and L_b < L_a; else neutral.
- E (200 EMA): up if c_t > EMA200_t and EMA200_t > EMA200_{t-20}; down if c_t < EMA200_t and EMA200_t < EMA200_{t-20};
  else neutral.
- R (Cardwell RSI range): over RSI14 of sessions t-39..t: up if the minimum >= 40; down if the maximum <= 60; both
  or neither: neutral.
- Regime = up if at least two checks are up; down if at least two are down; otherwise sideways.

## 4. Signals
- O30 (primary): RSI14_t < 30 and RSI14_{t-1} >= 30, and no O30 for the same name in the previous 10 sessions
  (refractory, so one oversold episode is not counted twice).
- Secondary variants (reported, never selected on): O30all = every eligible day with RSI14 < 30; O30 with RSI7 and
  with RSI21 (same rule); O20 = RSI14 crossing below 20 (same refractory rule).
- P40 (uptrend pullback): regime_t = up and RSI14_t < 40 and RSI14_{t-1} >= 40 (10-session refractory).
- Breadth on day t: the share of eligible names with RSI14 < 30. An O30 signal is "market-wide" if that share is
  >= 15%, else "isolated".

## 5. Outcomes (entry at the close c_t of the signal day; adjusted prices)
- W10 = 1 if c_{t+10} > c_t else 0 (the video's rule: higher 10 candles later).
- R10 = c_{t+10} / c_t - 1.
- X10 (primary excess return) = R10 minus the equal-weight mean R10 of all eligible universe names on the same day t
  (same universe, so the universe's selection bias cancels).
- Secondary: X10_SMH = R10 - R10 of SMH over the same dates; X10_beta = R10 - beta_i x R10_SMH with beta_i the OLS
  slope of the name's daily returns on SMH's over sessions t-251..t; MAE10 = min(low_{t+1..t+10}) / c_t - 1;
  D10 = 1 if MAE10 <= -10%.
- Exit link (owner's rule): over sessions t+1..t+60, T = the first session whose high >= 1.20 c_t, S = the first
  session whose close <= 0.85 c_t; outcome target if T exists and (no S or T < S; if T = S, stop), stop if S first,
  time otherwise. Rows need 60 future sessions (else excluded from this metric only).

## 6. Hypotheses and tests
Inference: the unit is the calendar month of t (signals cluster across names in selloffs, and 10-day windows
overlap). Bootstrap: resample calendar months with replacement, B = 5,000, seed 20261211, recomputing the signal
mean AND its baseline in each resample from month-level sums and counts; 95% percentile interval; two-sided
p = 2 x min(P(d* <= 0), P(d* >= 0)); report d / SE_boot as t. Also report the number of signals, distinct signal
days and distinct signal months, and the ISO-week-cluster interval as a check.

Primary (four tests; Holm at 5% family-wise):
- H1a: d = mean W10 over O30 signals minus mean W10 over all eligible name-days. The video's claim: ~0 ("a coin
  flip"; 43-55% raw win rates).
- H1b: the same with X10.
- H2a: d = mean W10 over O30 signals in a down regime minus mean W10 over O30 signals not in a down regime. The
  video's claim: d < 0 (oversold in a downtrend keeps falling; 45% vs 57-61% in its BTC 4-hour data).
- H2b: the same with X10.

Secondary and descriptive (no correction; labelled as such):
- S1: the share of up-regime days with RSI14 < 30 (video: < 0.5%), and O30 signals by regime.
- S2: P40 versus all up-regime eligible days (W10, X10) (video: only a little better than random).
- S3: the variants of section 4 versus all days (W10, X10).
- S4: O30 market-wide versus isolated (X10, W10).
- S5: the reversal-confirmation trade of section 7 versus matched random entries.
- S6: per calendar year (2022, 2023, 2024, 2025, 2026) for H1 and H2; the share of each statistic carried by its
  top 5 months; leave-one-year-out signs.
- S7: the exit link (target / stop / time shares) for O30 by regime versus all eligible days of the same regime.
- S8: SMH, SPY, QQQ O30 signals (few; descriptive; the video says the S&P 500 was the one market where buying RSI < 30
  worked).
- Out-of-sample check: H1 and H2 computed separately on 2022-2025 and on 2026 (same rule; directions compared).

## 7. The reversal-confirmation trade (S5), one per O30 signal s
- From s, m = the running minimum low since s and a1 = its session. A higher low is a confirmed (k = 3) swing low at
  t2 > a1 with low_{t2} > m; H1 = the maximum high over sessions a1+1 .. t2-1. From session t2 + 3 on, enter at the
  first close with close > H1 and close > EMA50 (both that day). If before entry a low goes below m, m and a1 reset to
  the new low and the search restarts. No entry within 60 sessions of s: no trade (counted).
- Stop: the higher low's low L2. A session with low < L2 exits at min(open, L2) (gap-through). R = entry - L2.
- Target: half the position at entry + 2R; a session with high >= target exits that half at max(open, target). If the
  stop and the target are both touched in one session, the stop is taken first (conservative).
- After the target, the remaining half's stop trails: each newly confirmed (k = 3) swing low above the current stop
  becomes the stop. Before the target the stop stays at L2.
- Maximum hold 250 sessions; a position open at the data end is marked at the last close and flagged.
- Costs: 10 bps per side on every fill.
- Per trade: R-multiple (both halves, weighted), % return, holding sessions, win (R > 0), whether a stop gapped
  (exit below the stop level), entry distance from the bottom (entry / m - 1).
- Baseline: for each trade, 20 matched random entries drawn (seed 20261211) from all eligible universe name-days in
  the same calendar quarter, each with the same stop distance in % of entry (stop = entry x (1 - d)) and the same
  target, trailing and costs rules. Compare mean R and mean % return, trade minus matched mean, month-clustered as
  in section 6.

## 8. What the answer means (fixed now)
- H1: if d's interval excludes 0 upward, buying oversold AI names has had a short-term edge here (against the
  video); inside 0, a coin flip relative to random days; downward, a reason to avoid it.
- H2: if d < 0 with its interval excluding 0, "do not buy oversold names in a downtrend" holds for our stocks.
- Nothing here sizes or places a trade. Any use as a filter would be a forward-tested rule under the owner's
  promotion standard.
- Known biases stated up front: the universe was chosen in 2026 (survivorship and selection: long returns are
  inflated; the relative tests H1/H2 and X10 reduce but do not remove this); the sample has few independent
  selloff months; daily bars cannot see intraday order.
