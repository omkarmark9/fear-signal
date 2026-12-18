# ENGINE_LETF: the backtest engine of the leveraged-fund F + y program

Research only: nothing in the engine places, routes, reviews or approves an order, and nothing reads or prices options
(the owner's instruction of 2026-12-17: "Skip options altogether. No need if we are spray using leverage indexes.").
Money is expressed per $10,000 staked.

Until research/fy/docs/PREREG_LETF.md is frozen, the engine is run on synthetic data only. Every number in this file
comes from synthetic data (the speed table in section 12 and the test tolerances in section 13).

| File | What it holds |
|---|---|
| research/fy/code/letf_engine.py | the engine (sections 1 to 12 below), `ENGINE_VERSION = "letf-engine-1.0"` |
| research/fy/code/guard.py | the windows, the FINALISTS.json lock, the holdout read log |
| research/fy/code/growth.py | ACT/360 accrual (backward or forward), the T-bill cash index, cycle and Kelly helpers; re-exports the levered study's statistics |
| research/fy/code/theory_checks.py | legacy, option-free: the Wald, two-barrier and fill-model martingale checks |
| research/fy/code/tests/ | conftest.py, fy_helpers.py, test_letf_engine.py, test_fy_guard.py, test_fy_growth.py, test_fy_theory.py (synthetic only) |
| research/fy/results/trials.jsonl | the trial registry (one JSON line per evaluation; K is counted from it) |

Run the tests: `cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests`.

## 1. Windows and the guard

| Window | Dates | Use |
|---|---|---|
| DEV | 1986-01-02 .. 2018-12-31 | free to read, fit and select |
| HOLDOUT | 2019-01-02 .. 2026-11-27 | read once, later, only after the finalists are frozen |
| LIVE | sessions after 2026-11-27 | forward only, never used to fit or select |

- `guard.check_window(end, *, purpose="", start=None, finalists_path=None, log_path=None, live_forward=False)`, with
  the signature unchanged: a read ending on or before DEV_END is free and not logged; a read ending in the holdout
  (the 2019-01-01 gap included) raises `HoldoutLocked` unless research/fy/results/FINALISTS.json lists at least one
  finalist, and every such read appends a JSON line (window, dates, purpose, caller, FINALISTS.json sha256) to
  research/fy/results/holdout_reads.log; a read past HO_END raises unless `live_forward=True` (which also needs the
  finalists file and is logged as LIVE). The data loaders (letf_data.py) call it on the last date they return.
- `guard.window_allowed(end, *, live_forward=False, finalists_path=None)` is the engine's second check. It applies the
  same rules and never logs. `run()` calls it for every non-synthetic Market on the last date of the window.
- A `Market` built by `synthetic_market` (or `Market(..., synthetic=True)`) is exempt and can only be registered under
  the window label `SYNTH`.

## 2. Quick start (synthetic)

```python
import letf_engine as E
rng = np.random.default_rng(1)
bars = E.bars_from_log_close(E.gbm_log_close(8300, 0.08, 0.20, rng), rng, sigma_d=0.20 / 252 ** 0.5, gap_share=0.2)
m = E.synthetic_market({"U": bars}, {"U3": ("U", 3.0, 0.0095, 10.0), "U1": ("U", 1.0, 0.0009, 2.0)},
                       rate=0.03, series={"VIX": vix_frame})
pol = E.Policy("dip", {"fund": "U3", "under": "U", "threshold": 0.05},
               E.ExitSpec(tp=0.10, stop=0.25, max_hold=40, signal_exit=False))
res = E.run(m, pol, E.Book(exec_lag=1))                       # a Result: book, lr, w, trades ...
met = E.evaluate_trial(m, pol, E.Book(exec_lag=1), family="dip", variant="tp10", window="SYNTH",
                       timestamp="2026-12-18T09:00:00-05:00", one_x="U1")   # metrics + one registry line
```

Real data, after the freeze only: `E.Market.from_letf(underlyings, funds, start, end, vix=("VIX", "VIX3M", "VXN"))`
calls the data set's loaders (section 3) and builds a non-synthetic Market.

## 3. Data contract

The engine reads the data set only through research/fy/code/letf_data.py (another workflow's module; each loader
calls `guard.check_window`):

| Loader | Returns |
|---|---|
| `load_bars(sym, start, end)` | data/raw/letf/bars/<SYMBOL>.parquet: date, open, high, low, close, adj_close, volume, dividend, split |
| `load_synth(underlying, L, start, end, cost)` | data/raw/letf/synth/<UNDERLYING>_L<sign><L>.parquet rebuilt by the data set's synth_path: date, open, high, low, close, ret, r_u, rf, d, k, wiped, breach_intraday, r_u_src, cost |
| `load_rates(start, end)` | date, rf (decimal per year), source |
| `load_vix(start, end)` | date, vix, vix3m, vxn and their sources |
| `universe(asof)` | the fund table as known at asof |

`Market.from_letf(underlyings, funds, start=None, end=None, *, calendar=None, vix=("VIX",), loader=None, **kw)`:

- underlyings: name -> a bar symbol (`load_bars`) or `("synth", underlying, L, cost)`. The calendar is the first
  underlying's sessions (or `calendar=`).
- funds: name -> `{"kind": "bars", "symbol": ..., "lev": ..., "cost_bps": ...}` (actual fund bars, total-return
  adjusted by adj_close / close) or `{"kind": "synth", "underlying": ..., "L": ..., "cost": ..., "cost_bps": ...}`
  (the data set's synthetic series, used as given).
- rates from `load_rates`; the VIX columns named in `vix` from `load_vix` (matched case-insensitively, `^` dropped).
- `accrual_timing` defaults to the loader's `ACCRUAL_TIMING` (the data set uses `"fwd"`), so cash accrues the way the
  data set's synthetic funds do.

A data-set series is read with its flags: a `wiped` row (close 0) or, with `intraday_ruin=True`, a `breach_intraday`
row kills the fund from that session on; the open (and high) of that session are kept (section 4.2).

Checks of the contract:

- **Synthetic cross-check** (run 2026-12-18): on a synthetic GBM path with random rates, the engine's `fund_path`
  with `accrual_timing="fwd"` reproduces the data set's `letf_data.synth_path`. The open, high, low and close agree
  to 1e-14 relative for L = +3, +2, -2 and -3, and the data set's frame read back as fund bars gives the same closes.
- **FORMAT-ONLY smoke test on real files**: not run in this build, because data/raw/letf/manifest.json did not exist
  when the engine was finished. When it does, the test should load one fund (`load_bars`) and one synthetic series
  (`load_synth`) with end <= 2018-12-31 and print only columns, dates, dtypes and array shapes. It must print no
  return, growth, drawdown, terminal value or wipe-out date.

## 4. Conventions

### 4.1 Timing

- The sessions are the Market's calendar. A policy's target at session t is computed from data through the close of
  t (prices, VIX levels as of t, the T-bill rate in force at t).
- `Book.exec_lag = 0` trades the target at the close of t (the signal day's close); `exec_lag = 1` trades it at the
  close of t + 1 (the next session's close). The position earns returns from the close it was bought at.
- Exits at the open or intraday happen on the session after the entry at the earliest. Proceeds of an open or
  intraday fill are credited to cash at that session's close (no interest from the fill to the close).
- Series (VIX, rates) are as-of joined: the last value on or before the session; older than `max_stale_days` (10)
  gives NaN, which no signal treats as a trigger. Regime labels use the value at the previous close.

### 4.2 The fund path (`fund_path`, `Market`)

For an underlying with closes C_u, a daily-reset fund with signed leverage L, annual expense c and the T-bill rate rf:

    r_fund(t) = L r_u(t) - ((L - 1) rf_acc(t) + c) d(t),    F(t) = F(t-1) (1 + r_fund(t))

- The same formula holds for L < 0 (an inverse fund earns (1 + |L|) rf on its cash).
- Accrual (`Market(accrual_timing=...)`, ACT/360, `growth.accrual_fraction`):
  - `"bwd"` (the default, as in the task text): d(t) is the calendar days since the previous session / 360 at the
    rate of the previous session (rate_lag 1).
  - `"fwd"` (the data set's convention, favoured by its tracking study): d(t) is the days from t to the next session /
    360 at the session's own rate, booked at t (Friday carries the weekend; the last session of a Market runs to the
    next weekday).
  - Cash and the engine's own synthetic funds always use the same timing. Mixing timings biases rules that change
    exposure around weekends and holidays.
- Open, high and low: X_fund(t) = F(t-1) (1 + L (X_u(t) / C_u(t-1) - 1) - k(t)), with X = open, high, low and
  k(t) = ((L - 1) rf_acc + c) d. For L < 0 the fund's high comes from the underlying's low and its low from the
  underlying's high. The high and low are then widened to bracket the open and the close, and floored at 0.
  `intraday_carry=True` (the default and the data set's convention) subtracts the day's carry from the intraday
  prices too. This is conservative for a take-profit and continuous with the close. `intraday_carry=False` gives the
  bare mapping of the task text. The close is the same either way.
- Zero floor: once 1 + r_fund(t) <= 1e-12 the fund is worth 0 from t on. With `intraday_ruin=True` (the default) a
  mapped low at or below 0 also kills it, even if the close recovers. The data set floors on the close only and
  flags the breach. `intraday_ruin=False` reproduces it.
- The session a fund dies keeps its open (a real price before the wipe-out), so a take-profit that gaps at that open
  fills there. Its high is kept only to flag a trade whose limit was touched before the wipe-out; it is not filled
  there. Low and close are 0. Every later session is 0.
- Actual bars (`FundSpec(bars=...)`): O/H/L/C are multiplied by adj_close / close (total return; dividends and splits
  inside). A missing open becomes the previous adjusted close (no gap credit). A missing high or low becomes the
  max or min of the open and close. Rows without a positive close are dropped. Bar dates off the calendar are
  dropped and noted in `Market.notes`. A session without a bar is invalid: no entry, and the position is valued at
  the last close.

### 4.3 Fills and the order of exits (`_find_exit`, `lifecycle`)

A position is bought at the close C(e) of session e; take-profit level TP = C(e)(1 + tp), stop level
ST = C(e)(1 - stop), both on the fund's own price. On each later session the first matching rule wins:

1. **Take-profit gap**: the open is at or above TP → sold at the open (`tp_gap`). This applies also on the session the
   fund dies.
2. **Ruin**: the fund is worth zero at this session → exit at 0 (`ruin`). If the high reached TP the trade is
   flagged `ambiguous` with `best_px = TP` (conservative: not filled).
3. A session without a bar where a time or end exit is due → the next valid close.
4. **Stop**: the close is at or below ST → sold at that close (`stop`, `stop_fill="close"`) or at the next session's
   open (`stop_open`, `stop_fill="next_open"`; if the fund is dead at that open, the exit is at 0, `ruin`). If a
   time, signal or end exit is due at the same close, the position is sold at that close. **If the high also reached
   TP on that session, the stop path is taken (the conservative order: the take-profit is not assumed to come
   first) and the trade is flagged `ambiguous` with `best_px = TP`.** `trade_stats` reports the count and the mean
   upside the flag may hide.
5. **Take-profit at the limit**: the high reaches TP (with the open below it) → sold at exactly TP (`tp`).
6. Close exits: `signal` (the target is 0 and `signal_exit=True`), `time` (the close of e + max_hold), `end` (the
   last session of the window, or of the fund's data).

Re-entry (`ExitSpec.reentry`): `"level"` enters on any session whose target is > 0; `"edge"` only where it turns
> 0. After an exit at session x the next entry is at x + cooldown or later, and at x + 1 or later after an exit at a
close (never a sell and a buy at the same close). Every position is closed at the end of the window.

### 4.4 Costs

- Per side, as a fraction of the traded value: `FundSpec.cost_bps / 1e4 x Book.cost_mult`. The default is 10 bps,
  the levered study's fund cost. `cost_mult = 2` is the cost-sensitivity run.
- Costs come out of cash. A purchase that would leave cash negative is scaled down: all-in buys 1/(1 + k) of the book
  and the rest pays the cost. No margin.
- Per trade: `net = exit_px (1 - k) / (entry_px (1 + k)) - 1`; `log_net = log(1 + net)`.

### 4.5 Portfolio accounting (`run`, `Book`)

Event-driven: units are constant between events and the book is valued in one vector step. At each event session t:

1. Open and intraday exits are sold (take-profit, gap fills, stops at the open, ruin).
2. Positions are valued at the close. `B_pre` is the book at this point (the denominator of turnover and cost).
3. Close exits are sold (stop, time, signal, end).
4. Entries buy target weight x the book after the close exits. On schedule days, `"rebalance"` sleeves outside the
   no-trade `band` (absolute weight) are brought back to target.
5. Caps: `fund_cap` (weight per fund, e.g. 0.25), `exposure_cap` (sum of w x |L|) and `weight_cap` (<= 1: no
   margin) cut the purchases pro rata to their increments. On schedule days with `trim_on_rebalance`, the positions
   are also scaled down when a cap still does not hold.
6. Purchases are cut if cash would go negative.

Cash earns the T-bill index G. If the book reaches 0 (all-in on a fund that dies), it stays at 0: `ruined_at` is set,
`lr` is -inf on that session and 0 afterwards.

Outputs (`Result`):

- `book`: the value at each close from 1.0, after the opening trades.
- `lr`: daily log changes over sessions i0+1..i1, with the opening cost folded into the first.
- `w`: post-trade weights per fund.
- `held_w` and `held`: weight and exposure carried over each session.
- `turnover` and `cost`: fractions of `B_pre`.
- `cash_lr`.
- `trades`: one row per trade with `alloc`, the weight actually bought after the caps.

A weight is a fraction of the book before the trade, and the cost comes out of cash. So after costs a constant-weight
book holds weights within about k x w of target.

### 4.6 Spray

`Basket([Policy, ...])` puts several funds in one book under the book's caps. `Policy(stage=(tranches, spacing))`
splits a target into equal tranches, tranche j delayed by j x spacing sessions, each with its own entry price,
take-profit and stop (staged entries).

## 5. Policies (`Policy(family, params, exit, hold, stage, name)`)

A target is a weight >= 0 decided at each close. `hold="drift"` lets the bought weight drift until the exit.
`hold="rebalance"` brings it back to target on the book's schedule (`daily`, `weekly`, `monthly`, `quarterly`; with
`none` a rebalance sleeve is refused).

| Family | Parameters | Target |
|---|---|---|
| `constant` | fund, weight | always on |
| `trend` | fund, under, n=200, band=0, weight | in above the n-session SMA by more than band, out below it by more than band (hysteresis) |
| `volman` | fund, under, target_vol=0.20, lam=0.94 or n, power=1, cap=1 | min(cap, (target_vol / (\|L\| sigma_hat))^power); power 2 = inverse variance |
| `kelly` | fund, under, mu=0.05, prior_days=2520, lookback=2520, lam=0.94, fraction=0.5, cap=1 | fraction x mu_hat / (L sigma2_hat), with mu_hat the trailing excess mean shrunk to the prior |
| `dip` | fund, under, kind="drawdown" or "ret", threshold=0.10, lookback=20 | the close is threshold below the lookback high, or the lookback return is <= -threshold |
| `fear` | fund, series="VIX", kind="level", "ratio" (series2), "zscore", "spike" or "rv" (under), threshold, lookback | the VIX level, VIX/VIX3M, z-score, spike, or the underlying's realized volatility at or above threshold |
| `calendar` | fund, kind="turn_of_month" (before, after), "months" or "weekdays" | held over the window's sessions (decided the close before) |
| `signal` | fund, fn(m) -> array | a custom causal signal |

Episodic rules (dip, fear, calendar) take `ExitSpec(tp, stop, stop_fill, max_hold, signal_exit=False, reentry,
cooldown)`. Always-on rules (trend, volman, kelly, constant) use `signal_exit=True`.

## 6. Controls

Each control returns a Result, or daily log returns on the same sessions, for `excess_stats`.

| Control | Function | Question it answers |
|---|---|---|
| same-leverage fund held throughout | `control_hold_fund(m, res)` | Does the timing beat simply holding the vehicle(s) it trades? Each traded fund gets equal weight, the total equals the weight cap, each weight is within the fund and exposure caps, bought at the first close and held. |
| buy-and-hold 1x | `control_hold(m, {one_x: 1.0})` (`evaluate_trial(one_x=...)`) | Does it beat the unlevered index? |
| constant mix, same average exposure | `control_constant_mix(m, res, schedule="daily")` | Is the gain from timing, or only from the average exposure? Each fund is held at the strategy's average weight (time out included), rebalanced daily. |
| random entries | `control_random_entries(m, res, n_draws=200, seed)` | Does the entry signal beat random timing? Per sleeve, the trades' holding times and weights are permuted and placed uniformly at random, without overlap, inside the fund's valid sessions, then exited by time. Time in market and the holding-time distribution match exactly. Seeded. Returns every draw's daily log returns, the mean growth and the upper-tail p-value (with +1). A one-sleeve drift strategy uses the vectorized evaluator (equal to `run()` within 1e-12); others use `run()` per draw. |
| time exit matched to the take-profit | `control_time_exit(m, res, T=None, overlap="skip" or "stack")`, `trade_time_exit(m, trades, T)` | Does the take-profit (y) beat a time exit after the same mean holding time, on the same entries? Under a martingale it cannot (Wald). |

Random entries and the time exit are the controls for episodic rules. The constant mix and the held fund are the
controls for always-on timing rules.

## 7. Metrics

### 7.1 Strategy (`summary(res)`)

| Metric | Definition |
|---|---|
| `ann_log_growth` | 252 x mean daily log change of the book (the Kelly objective) |
| `terminal_per_10k` | 10,000 x exp(sum of log changes) |
| `excess_over_cash_ann` | 252 x mean(lr - cash_lr) |
| `sharpe` | Lo (2002) annualized Sharpe of daily simple returns in excess of cash, with the iid standard error sqrt((1 + SR^2/2)/n) |
| `sharpe_hac` | the same Sharpe with a HAC standard error (nw_lags) |
| `max_drawdown` | the worst peak-to-trough fall of the value path, as a negative fraction |
| `ulcer` | sqrt(mean dd_t^2), a fraction (Martin's index / 100) |
| `longest_drawdown_sessions` | the longest run of sessions below a previous peak |
| `worst_year` | the worst full calendar year (simple return); years with fewer than 240 sessions are excluded. `by_year` gives every year's log growth. |
| `time_in_market` | share of sessions with weight > 0 |
| `avg_weight`, `avg_exposure` | mean of the weight and of the exposure sum w \|L\| |
| `turnover_ann`, `cost_drag_ann` | traded value and cost per year, as fractions of the book |
| `trades` | `trade_stats`: n, mean, median, hit rate, holding times, worst, exit reasons, ambiguous count (and ruined ambiguous), mean hidden upside, gap fills, ruins, stop slippage |

### 7.2 Excess over a control

`excess_stats(lr_s, lr_c)` and, for several controls sharing one set of bootstrap resamples,
`excess_stats_many(lr_s, {name: lr_c})`. They report:

- 252 x mean daily log difference;
- the Newey-West t (Bartlett, 21 lags by default);
- the stationary-bootstrap (Politis and Romano 1994) 95% percentile interval, with mean block length a parameter
  (21 by default, or `"auto"` for Politis-White);
- the bootstrap standard error;
- a one-sided bootstrap p-value of excess <= 0.

### 7.3 Evaluation (`evaluate_trial`) adds

- the 2x-cost growth and its change;
- every control's excess;
- the episode table (`episode_table`, see below);
- regime splits.

The episode table groups trades whose entries fall within 5 sessions of an episode's first entry (non-chaining). Over
episodes it reports n, mean, median, share lost, worst, best, the t over episodes, and the mean without the most
influential episode.

Regime splits (`regime_split` per label, against the held fund or cash) use labels from:

- `regime_labels_vol`: VIX, or the underlying's realized volatility, at the previous close, against cut points passed
  in. `tercile_cuts(x, start, end, dates)` gives DEV terciles.
- `regime_labels_trend`: the close against its SMA.
- `regime_labels_rate`: rate level cuts, or rising/falling over 126 sessions.

## 8. Multiple testing (imported, not copied)

| Function | Source | Use |
|---|---|---|
| `holm`, `benjamini_hochberg` | research/levered/code/engine.py via growth.py | family-wise and FDR control of the per-variant p-values |
| `deflated_sharpe(x, sr_trials, K)`, `expected_max_sharpe`, `dsr_from_moments` | src/fearsignal/trading/multitest.py; the moment formula of Bailey and Lopez de Prado (2014) | the best Sharpe deflated for K trials (K from the registry) |
| `pbo(M, S=16)` | `multitest.pbo_cscv` | the probability of backtest overfitting by CSCV on a sessions x variants matrix of daily log returns |
| `reality_check(D, block, B, seed)` | `fearsignal.spa.spa` | White's Reality Check (`p_white` = SPA_u) and Hansen's SPA (`p_spa` = SPA_c, `p_spa_lower` = SPA_l) on a sessions x candidates matrix of daily excess log returns over the benchmark |
| `stepm(M, alpha, block, B, seed)` | `multitest.stepm` | Romano-Wolf StepM: which candidates beat the benchmark |

## 9. Trial registry

`evaluate_trial(m, strategy, book, start, end, *, family, variant, window, timestamp, registry_path=None, **kw)` is
the only evaluator. It runs the strategy, its 2x-cost twin and the controls, computes the metrics, and appends one
JSON line to research/fy/results/trials.jsonl. The line holds:

- timestamp, passed in by the caller;
- engine version, spec_hash, family, variant, window, start, end;
- `spec`: the strategy and the book. The hash covers only these, so a different control set or seed is not a new
  trial.
- `eval`: controls, draws, seeds, block length;
- `metrics`: the headline numbers.

Window labels are checked: `SYNTH` only for synthetic markets, `DEV` only for dates inside DEV, `HOLDOUT` only with
the lock open, and `LIVE` only after HO_END with `live_forward=True`.

`count_trials(path, family=None, window="DEV", distinct=True)` gives K, the number of distinct specifications.
`read_registry` returns the records. The tests always write to a temporary registry: an autouse fixture in
conftest.py redirects `REGISTRY_PATH`.

## 10. Signals never see the future

`future_perturbation_check(strategy, m, cuts=None, seed, scale=0.3, book=None)`: for each cut t, every price, rate and
series value after t is changed at random. Each session's O/H/L/C get one common factor, so bars stay consistent. The
check then requires that the targets of sessions 0..t do not change. With a book it also requires that the life
cycle's entries through t do not change. The test runs it on every family and shows that it catches three planted
leaks: tomorrow's close, a centred moving average, and tomorrow's VIX.

## 11. Synthetic markets

These generators are for tests and power checks only.

- `gbm_log_close(n, mu, sigma, rng)`.
- `ar_log_close(n, phi, sigma, mu, rng)`: AR(1) returns. phi > 0 gives momentum, phi < 0 reversal.
- `ou_log_close(n, phi, sigma, trend, rng)`: a mean-reverting price around a trend.
- `bars_from_log_close(logc, rng, sigma_d, gap_share, ...)`: bars from a log-close path. The open is bridge-sampled
  at share g of the day. The high and low are exact Brownian-bridge extremes (`bridge_extremes`).
  An open placed at exactly g of the move biased every rule that trades at the open; the calibration found it.

## 12. Speed

Measured on synthetic data: 8,300 sessions (33 years), 4 synthetic funds, 2 processes on the shared machine.

| Step | Seconds |
|---|---|
| build the Market | 0.021 |
| trend rule on one fund (`run`) | 0.033 |
| dip rule with take-profit, stop and time exits | 0.042 |
| volatility-managed, weekly rebalancing with a band | 0.126 |
| spray basket: 2 funds x 3 staged tranches, 25% fund cap | 0.141 |
| random-entry control, 200 draws (vectorized) | 0.209 |
| constant-mix control, daily rebalancing | 0.445 |
| `evaluate_trial`: run, 2x cost, 4 controls with 200 random draws, B = 2000 bootstraps | 1.49 |
| a grid of 60 dip variants through `evaluate_trial` with all controls | 91 |

The test `test_speed_one_rule_on_one_fund_over_33_years` holds one run under 1 s, and a run plus 200 random draws
under 3 s.

## 13. Tests and what each guards against (synthetic only)

### test_letf_engine.py

| Test | Guards against |
|---|---|
| `test_fund_path_matches_the_closed_form` (L = ±1, ±2, ±3) | errors in the daily-reset identity, the carry (previous session's rate), the OHLC mapping, the inverse high/low swap, and the literal-mapping option |
| `test_fund_path_zero_floor` | a fund that survives a -1/L day; floating-point near misses; the expense pushing a near-miss over; intraday ruin on and off |
| `test_market_accrual_cash_and_rate_lag` | wrong ACT/360 fractions (weekends), using today's rate on yesterday's cash, the forward timing, percent rates read as decimals |
| `test_synthetic_fund_in_a_market_equals_fund_path` | the Market building a fund differently from `fund_path`; the forward-accrual carry formula |
| `test_actual_bars_total_return_adjustment_and_repair` | unadjusted dividends and splits; a missing open giving a free gap; bad highs and lows; data-set wipe and breach flags ignored |
| `test_take_profit_gap_fills_at_the_open` | filling a gap at the limit instead of the better open |
| `test_take_profit_at_the_limit_and_on_a_touch` | filling at the high or the close instead of the limit; missing an exact touch |
| `test_stop_on_the_close_and_gap_through_the_stop` | filling a gapped stop at the stop level instead of the worse open |
| `test_both_levels_on_one_day_take_the_conservative_stop` | assuming the take-profit came first when both levels traded; the ambiguity flag and its upside |
| `test_minus_one_over_L_day_hits_the_zero_floor_in_the_book` | a dead fund sold at its last price; a ruined book resurrecting |
| `test_the_day_a_fund_dies_its_open_comes_first_then_ruin` | a gap above the limit at the open of a wipe-out day not filled; a touched limit credited on a wipe-out day; a non-finite hidden-upside statistic |
| `test_a_stop_at_the_next_open_when_the_fund_dies_overnight` | a next-open stop filled at a price that never existed |
| `test_a_wiped_row_of_a_data_set_series_keeps_its_open` | losing the open of the data set's wipe-out row |
| `test_time_exit_signal_exit_and_end_of_window` | off-by-one holding times; exec_lag trading on the signal close |
| `test_reentry_rules_after_a_take_profit` | re-entry on the exit session; the edge rule re-entering a continuing signal; a sell and a buy at the same close |
| `test_missing_fund_bars_are_skipped_and_valued_at_the_last_close` | trading on a session without a bar |
| `test_portfolio_accounting_matches_a_hand_calculation` | errors in cash interest (Monday's three days), costs, weights, turnover and the opening cost, checked against a hand calculation to 1e-13 |
| `test_caps_cut_purchases_pro_rata` | caps not binding (per fund, total weight, exposure); margin |
| `test_cash_never_goes_negative_with_costs` | an all-in purchase borrowing its cost |
| `test_rebalancing_schedule_and_no_trade_band` | rebalancing off schedule or inside the band; a rebalance sleeve without a schedule |
| `test_spray_basket_and_staged_entries` | a basket breaking the 25% cap; tranches not delayed |
| `test_future_perturbation_all_families` | look-ahead in any family (13 policies, exec_lag 1, 6 cuts) |
| `test_future_perturbation_catches_leaks` | a check too weak to see a planted leak |
| `test_turn_of_month_calendar_target` | the calendar window shifted by a session |
| `test_random_entries_match_run_and_keep_time_in_market` | the vectorized control differing from `run()`; holding times not matched; overlaps; an unseeded draw |
| `test_time_exit_constant_mix_and_hold_controls` | controls with the wrong holding time, weights or vehicle |
| `test_wald_identity_take_profit_vs_time_matched_exit_under_gbm` (L = 1, 2, 3) | a fill model that creates or destroys growth in a martingale market. Per trade E[log R - nu h] = 0 and take-profit equals time exit within \|z\| < 4 at 100,000 sessions. A fill-at-the-high bug is caught with z > 5. |
| `test_take_profit_beats_time_exit_in_a_mean_reverting_market` | a test with no power (positive control: z > 3) |
| `test_take_profit_loses_to_time_exit_in_a_momentum_market` | a test that always favours the take-profit (negative control: z < -3) |
| `test_holm_and_benjamini_hochberg_known_values` | wrong adjusted p-values |
| `test_deflated_sharpe_paper_example` | the DSR against the paper's example (SR0 0.1132 a day, DSR 0.90) |
| `test_newey_west_lo_sharpe_and_drawdown_known_values` | the NW t against src/fearsignal/stats.py; the Lo SE; drawdown, ulcer, duration and calendar years on a hand example |
| `test_stationary_bootstrap_interval` | the bootstrap SE (iid scale; wider under dependence); the CI; the p-value; the auto block |
| `test_pbo_spa_and_stepm` | PBO, SPA/RC and StepM on null and planted-signal matrices |
| `test_episode_table_known_values` | episode grouping and statistics on a hand example |
| `test_regime_labels_use_the_previous_close_and_splits_add_up` | regime labels using the same day's value; splits that do not add up |
| `test_evaluate_and_registry` | writing the real registry from a test; spec hash or K counting a control change as a new trial; missing fields |
| `test_speed_one_rule_on_one_fund_over_33_years` | a slow engine |
| `test_from_letf_adapter_with_a_fake_loader` | the adapter's loader calls and column mapping; cash timing not following the data set |

### The other test files

- **test_fy_guard.py**: the window constants; the unchanged `check_window` signature; DEV reads free and not
  logged; holdout reads needing the finalists file and logged with its sha256; live-forward only after HO_END;
  `window_allowed` never logging; the engine refusing dates past DEV_END on real markets; the synthetic exemption and
  the registry's window labels.
- **test_fy_growth.py**: the accrual and cash index (backward and forward), the T-bill curve in cycle accounting,
  Kelly helpers, the HAC Sharpe, and the re-exports of the levered engine.
- **test_fy_theory.py**: the option-free theory checks. It contains no option code. It checks the two-barrier closed
  form against the levered engine, the reflection principle, bridge crossing, the GTC analytic identities, a small
  Wald Monte Carlo, the BGK shift, and the fill-model martingale check.

## 14. Choices that differ from the task text, and other notes

- **Intraday carry** (`intraday_carry=True`): the open, high and low include the day's carry, as in the data set.
  The task's literal mapping is `intraday_carry=False`.
- **Intraday ruin** (`intraday_ruin=True`): a low through -1/L kills the fund even if the close recovers. This is
  conservative. The data set floors on the close only and flags the breach; `intraday_ruin=False` reproduces it.
- **Accrual timing**: the default is `"bwd"`, as in the task text. `"fwd"` is the data set's convention, and
  `from_letf` uses the data set's.
- **Weights**: a weight is a fraction of the book before the trade, and costs are paid from cash. A constant-mix
  book is therefore within about k x w of its target weight.
- **Missing open**: it becomes the previous close, so a take-profit can only fill at its limit that day.
- **Breach flag**: the data set's flag tests the low without the day's carry. The engine's intraday ruin on its own
  synthetic funds includes the carry. They differ only when the low lands within the day's carry (a few basis
  points) of -1/L.
- **Option-era code**: overlay.py, dolt.py and test_fy_overlay.py are gone. `fy_helpers`, `test_fy_theory`,
  `theory_checks` and `growth` no longer import them. The option-era result files in research/fy/results
  (theory_grid.csv and similar) are left untouched.

## Review (2026-12-18)

A second agent reviewed letf-engine-1.0 adversarially. The review used synthetic data only. No trading rule was run on
real data, and no performance number of any rule was computed or printed for any real window. Real files were
loaded once, for the FORMAT-ONLY smoke test below.

The engine is now `letf-engine-1.1`. Each confirmed bug was handled in three steps:

1. A test was written first, and it failed: research/fy/code/tests/test_letf_engine_review.py.
2. The bug was fixed in letf_engine.py.
3. The whole test folder was run again.

Sections 1 to 14 above still describe 1.0. Where they disagree with 1.1, the list "Statements above that this review
replaces" below is the one to follow.

### Findings

| ID | Severity | Area | Status | Tests (test_letf_engine_review.py) |
|---|---|---|---|---|
| F1 | high | random-entry and time-exit controls on a fund that dies inside the window | fixed | `test_review_f1_*` (2) |
| F2 | medium-high | the time-exit control held the market less than the strategy did | fixed | `test_review_f2_*` (2) |
| F3 | medium | replayed controls ignored the strategy's rebalancing schedule and band | fixed | `test_review_f3_*` (3) |
| F11 | medium | rounding cash left after an all-in purchase hid a ruin | fixed | `test_review_f11_*` (4 cost levels) |
| F4 | medium (live runs) | the calendar family at the last sessions of the data | fixed | `test_review_f4_*` (3) |
| F8 | low-medium | spec hash: callables told apart by name only; sets written in a per-process order | fixed | `test_review_f8_*` (2) |
| F5 | low | `tercile_cuts` used the whole sample by default | fixed | `test_review_f5_*` |
| F6 | low | `from_letf` could not pass `live_forward`, and it accepted `synthetic=True` | fixed | `test_review_f6_*` |
| F9 | low | the registry lacked the per-session Sharpe ratio that the DSR needs | fixed | `test_review_f9_*` |
| F10 | low | a time or end exit that falls on a session without a bar | fixed | `test_review_f10_*` |
| F7 | note | same-close execution (`exec_lag=0`) with volatility-index inputs | for PREREG_LETF.md | none |

**F1 (high): controls on a fund that dies inside the window.**

- **Bug.** `control_random_entries` placed trades up to the fund's last close, `last_known`. That range includes the
  sessions after a wipe-out, when the fund is worth 0, so a draw that "bought" the dead fund divided by a zero
  price.
- **Evidence.** In a test market where the fund dies at session 30 of 60, 44 of 50 vectorized draws had NaN log
  returns, and the looped path raised ValueError. NaN draws compare False in `growth >= strategy`. They were
  therefore counted as draws below the strategy, which pushed the p-value down, and the mean draw growth was NaN.
- **Same range elsewhere.** `control_time_exit` and `trade_time_exit` had the same range.
- **Fix.** `_last_tradable` ends every replay range on the session the fund dies. A draw that still holds the fund
  there is ruined there, as the strategy would be. `drift_book_lr` gives -inf on the day of a ruin and 0 afterwards,
  as `run()` does. It raises if a NaN appears before any ruin.

**F2 (medium-high): the time-exit control did not match the strategy's time in market.**

- **Bug.** The 1.0 default was T = the rounded mean holding time, with `overlap="skip"`. Under it, a control entry
  that falls inside the previous control trade is dropped, so the control held the market less than the strategy
  did. The excess over this control therefore mixed the effect of the take-profit with a difference in exposure.
- **Evidence.** On synthetic dip rules (3 seeds x 3 configurations), the strategy's time in market against the
  control's was, for example, 0.420 against 0.348, and 0.511 against 0.371.
- **Fix.** `control_time_exit(T="match")` is the new default. Per sleeve, it chooses the integer T whose schedule
  holds the market closest to the strategy's holding, measured as the sum of entry weight x sessions held. In the
  same runs the remaining difference was at most 0.019 of the window.
  - `T=None` keeps the 1.0 rule.
  - `evaluate_trial` records T per sleeve, both times in market and the ratio of the held sums.
- **Trade-off.** Under 'skip', one T cannot match both the time in market and the mean holding time. The match is
  on time in market.

**F3 (medium): replayed controls ignored the strategy's schedule and band.**

- **Bug.** `Result.caps()` copied the caps but not the schedule and band. The time-exit control and the looped
  random-entry control therefore ran with `schedule="none"`, the Book default. On the strategy's schedule days their
  positions were never trimmed, while the strategy's were. The vectorized evaluator never trims at all.
- **Evidence.** Weekly schedule, fund cap 0.25: the strategy's largest weight was 0.2929 and the control's 0.3806.
  On the same trades, daily log returns differed by up to 1.22e-2.
- **Fix.**
  - `caps()` now carries the schedule and band.
  - The vectorized evaluator is used only when no trim can bind (`_trims_can_bind`); otherwise `run()` is called per
    draw.
  - `vectorized=True` raises where a trim can bind.
  - The hold controls keep their own schedules: "none" for the held fund, daily for the constant mix. A test guards
    this.

**F11 (medium): a ruin hidden by rounding.**

- **Bug.** An all-in purchase, of weight 1/(1+k), left about 1e-17 of the book in cash through floating-point
  rounding.
- **Evidence.** With a 1 bp cost, when the fund then died:
  - the book was 1.66e-17 instead of 0;
  - `ruined_at` stayed -1;
  - that day's log return was about -38.7 instead of -inf;
  - `summary` reported `ruined=False`.
- **Fix.** After a trade, cash within 1e-12 of the book is set to 0 (`_DUST`). This applies in `run()` and in
  `drift_book_lr`. Tested at 1, 3, 10 and 17 bps.

**F4 (medium for live runs): the calendar family at the end of the data.**

- **Bug.** `tgt_calendar` ranked each session within its month using the data's own calendar. So:
  - the last session of the data was taken as the last session of its month;
  - the target at the last session was always 0, because it needs the session after it.
- **Consequence.** A live run, whose data end today, would never get a calendar signal. In the last month of any
  sample the turn-of-month window was misplaced; for example, HO_END (2026-11-27) is not November's last session.
- **Fix.** `calendar_with_margins` extends the calendar with projected NYSE sessions, from the month before the
  first session through the month after the last. The projection is `projected_sessions`: weekdays minus the regular
  holidays, using observed dates, with Juneteenth from 2022 and Martin Luther King Jr. Day from 1998. Targets no
  longer depend on where the data end.
- **Limit.** Unscheduled closures cannot be projected; for example, 2012-10-29/30.

**F8 (low-medium): the spec hash, and therefore K.**

- **Bug, part 1 (1.0).** `_jsonable` wrote a callable as its name only. Every lambda (`<lambda>`), and every closure
  made by one factory, got the same spec hash, so `count_trials` undercounted signal rules.
- **Bug, part 2.** A set in the params was written in hash order. Python salts string hashes per process
  (`PYTHONHASHSEED`), so the same spec hashed differently in each process and K was overcounted. This was already
  true in 1.0. The first 1.1 draft added the same flaw for set literals in a rule's code. Three processes gave three
  hashes for one spec.
- **Fix.** A callable is now written as its name plus:
  - a digest of its bytecode, its constants (set constants sorted) and its names;
  - its defaults;
  - its closure values.

  Sets are sorted. The same rule written twice is still one trial. No registry existed yet, so no stored hash
  changed.

**F5 (low): the tercile cut points.**

- **Bug.** `tercile_cuts(x)` without dates used the whole series, HOLDOUT and LIVE included.
- **Fix.** `dates` is now required, `end` defaults to DEV_END, and `full_sample=True` must be asked for explicitly.

**F6 (low): `Market.from_letf`.**

- **Bug.** It could not pass `live_forward` to the loaders, so a live-forward market could not be built through it.
  It also accepted `synthetic=True`, which switches off `run()`'s window check on a real-data market.
- **Fix.** `live_forward=` is passed to every loader call, and `synthetic=True` raises.

**F9 (low): the Sharpe ratio in the registry.**

- **Bug.** Only the annualized ratio was stored, but `deflated_sharpe` and `expected_max_sharpe` take per-session
  ratios across the trials.
- **Fix.** `headline` adds `sharpe_daily` (per session) and `sessions`.

**F10 (low): a forced exit on a session without a bar.**

- **Bug.** A time or end exit could fall on a session where the fund had no bar. The life cycle then jumped to the
  next valid close and exited there. That skipped any take-profit gap, limit touch or stop on that session, and a
  fund death there was labelled "time".
- **Fix.** The position stays open, with its resting orders, until the next session with a close. The usual order
  of fills applies there.

**F7 (note; no code change): same-close execution with volatility-index inputs.**

- ^VIX, ^VIX3M and ^VXN close at 4:15 pm ET, 15 minutes after the funds. With `exec_lag=0`, a rule that reads them
  trades at the 4:00 pm close on a value that is not yet known.
- More generally, same-close execution is an idealization: a live run decides before the close.
- **Recommendation for PREREG_LETF.md:**
  - `exec_lag=1` for every rule that reads a volatility index;
  - for the other rules, either `exec_lag=1` as well, or `exec_lag=0` reported only as a sensitivity.

### Statements above that this review replaces

- **Header table.** `ENGINE_VERSION = "letf-engine-1.1"`.
- **Section 3.** The FORMAT-ONLY smoke test was run; see below.
- **Section 6, random entries.**
  - The placement range ends on the session the fund dies.
  - Each draw trades under the strategy's book: its caps, schedule and band.
  - The vectorized evaluator is used only for one-sleeve strategies whose book cannot trim a position; all others
    call `run()` per draw.
  - The result also reports `vectorized` and `time_in_market`.
- **Section 6, time exit.** The call is `control_time_exit(m, res, T="match", overlap="skip")` (F2). `T=None` is the
  1.0 rule.
- **Section 7.** The call is `tercile_cuts(x, dates=m.dates)`; `end` defaults to DEV_END (F5).
- **Section 9.**
  - A callable in a spec is hashed by its code, defaults and closure, and sets are sorted (F8).
  - The metrics add `sharpe_daily` and `sessions` (F9).
  - For a time-exit control, the eval record adds `time_exit_T` and the times in market.
- **Section 12.** See the timings below.
- **Section 13.** The file test_letf_engine_review.py (20 tests) is added.
- **Section 14.** A missing open becomes the previous close. That makes a 'next_open' stop fill at the trigger close
  on those sessions, the same as `stop_fill="close"`. A take-profit can fill only at its limit. This matters in DEV:
  see the smoke test.

### Checked and found correct (synthetic data)

**`run()` against an independent daily loop.**

- Setup: two funds (+3 and -2); take-profit, a stop at the next open and time exits; accrual 'bwd' and 'fwd';
  `exec_lag` 0 and 1.
- Result: the books agree to 2.05e-14, relative.

**Book accounting.**

- Setup: a three-fund spray with two rebalanced sleeves, one of them an inverse fund, plus one drifting dip sleeve.
  It was run over 3 seeds x 2 accrual timings x 2 lags x 3 books:
  - weekly, band 0.05, with fund, exposure and weight caps;
  - daily, band 0;
  - monthly, band 0.1, with a weight cap.
- The identity holds to 6.7e-16 on every session without an open or intraday exit:

  `book(t) / book(t-1) = (sum of w(t-1) x fund return + cash share x cash return) x (1 - cost(t))`
- Cash never went below -2.2e-16 of the book.
- On schedule days the caps held to within 0.00104. Weights are set on the pre-trade book and costs come out of cash,
  so a post-trade weight can exceed a cap by about the cost share (section 14).

**Rebalancing band** (72 runs, 4,068 trades):

- after every schedule-day rebalance, the weight is within k x w of its target;
- there is no trade on a schedule day while the weight is inside the band;
- on other days, the only trades are entries and exits.

**Life cycle against an independent reference.**

- 1.0: 4,703 trades, 0 mismatches.
- After F10: 9,017 trades, 679 of them time exits on a session without a bar, 0 mismatches.

**Financing and the zero floor.**

- `r = L r_u - ((L-1) rf + c) d` gives an inverse fund (L = -3) a carry of +4 rf d, the right sign.
- A dead fund stays at 0 (the F1 and F11 tests).

**Statistics against known values.**

| Function | Check | Result |
|---|---|---|
| Newey-West variance | against statsmodels' HAC | equal to 1e-15 |
| Lo standard error | against its formula | matches |
| Deflated Sharpe ratio | Bailey and Lopez de Prado's (2014) example | SR0 = 0.113172 per period, DSR = 0.9004 |
| Holm and Benjamini-Hochberg | against statsmodels' `multipletests` | equal |
| Stationary bootstrap | SE of an iid mean | 0.035630 against 0.035638 in theory |
| SPA and White's reality check | size: 150 binding nulls at the 10% level | 9.3% rejected |
| SPA and White's reality check | power: one planted edge | 1.000 |
| PBO | noise | mean 0.470 |
| PBO | one strong rule | 0.000 |

**Look-ahead.**

- `future_perturbation_check` passes for every family and catches the three planted leaks.
- Regime labels use the previous close.
- The only full-sample estimate found was F5.

**Window lock.**

- Every loader read goes through `check_window`.
- `run()` calls `window_allowed` on real markets.
- `evaluate_trial` checks the window label against the dates.
- The tests use a private lock and a private registry.
- No path was found that reads HOLDOUT or LIVE data without the lock.

### FORMAT-ONLY smoke test (real files, end <= 2018-12-31; no performance computed or printed)

The test was run through letf_data and `Market.from_letf`. It printed only shapes, dates, dtypes and counts of
missing values. No rule was run, and no wipe-out flag or date was printed.

- **Lock state.**
  - data/raw/letf/manifest.json is present.
  - There is no FINALISTS.json.
  - The holdout read log was absent before and after the test.
- **Fund and index bars (`load_bars`).**

  | Symbol | Rows | Dates |
  |---|---|---|
  | ^GSPC | 22,849 | 1928-01-12..2018-12-31 |
  | SSO | 3,154 | from 2006-06-21 |
  | TQQQ | 2,237 | from 2010-02-11 |

- **Synthetic series (`load_synth`).**
  - SPX +3: 16,362 rows from 1954-01-04, 14 columns.
  - NDX -3: 8,382 rows from 1985-10-01.
- **Rates and volatility indices.**
  - `load_rates`: 16,240 rows.
  - `load_vix`: 7,309 rows from 1990-01-02. VIX3M is missing on 4,172 of them and VXN on 2,795, the rows before each
    index begins.
- **The Market.** `Market.from_letf` with synthetic SPX +3, synthetic SPX -3 and SSO bars (lev 2):
  - 8,318 sessions, 1986-01-02..2018-12-31;
  - accrual 'fwd' (the data set's), rate_lag 0;
  - accrual days x 360 on the first three sessions: [1, 3, 1];
  - finite series values: VIX 7,307, VIX3M 3,137, VXN 4,513;
  - `window_allowed` returns DEV;
  - the projected calendar after the data starts on 2019-01-02.
- **Synthetic opens missing in DEV.**

  | Series | DEV sessions without an open | Span of those sessions |
  |---|---|---|
  | SPX | 1,072 | 1986-01-02..1999-08-02 |
  | NDX | 2,919 | 1986-01-02..1999-03-10 |
  | SOX | 1,246 | 1994-05-04..2003-02-03 |

  On those sessions the engine has no gap at the open (see the section 14 replacement above).

### Notes for the pre-registration (no code change)

- **Constant leverage.** `FundSpec` leverage is fixed. The leverage changes in the data set's table (2020: Direxion
  sector funds from 3x to 2x; 2024: single-stock funds from 1.5x or 1.75x to 2x) all fall in HOLDOUT. A fund
  traded across a change needs one spec per leverage era, or the synthetic pair.
- **`synthetic=True` is an honor flag** on `Market`. `from_letf` now refuses it; a Market built by hand from loaded
  real frames must not set it.
- **Trades of 'rebalance' sleeves.** Their trade-level `net` is approximate, because rebalancing changes the units
  inside a trade. Their `alloc` is misleading if a cap zeroed the entry and a later rebalance bought it.
- **Controls for 'rebalance' sleeves.** The replayed controls (time exit, random entries) treat these sleeves as
  drift positions. For always-on rebalanced rules, the constant mix is the relevant control.
- **`one_x`.** The control uses the default Book `cost_mult`.
- **Ruined random draws.** If some draws are ruined, the mean-draw series contains -inf. Its excess statistics are
  then NaN, while the p-value stays valid.
- **Cost of the looped random control.** Where trims can bind, the random-entry control calls `run()` per draw. That
  took 28.7 s for 200 draws with weekly trims, and 8.7 s for 20 draws with daily trims (8,300 sessions). Plan
  `n_draws` for spray grids accordingly.

### Timings after the fixes (synthetic, 8,300 sessions)

| Step | Seconds |
|---|---|
| `evaluate_trial` with 4 controls, the 1x hold and B = 2000 | 1.52 |
| matched time exit: dip rule | 0.048 |
| matched time exit: trend rule (178 trades, longest hold 560 sessions) | 0.066 |
| vectorized random entries, 200 draws | 0.26 |

### Tests

Final run of `cd /home/user/fear-signal && .venv/bin/python -m pytest research/fy/code/tests`: **186 passed, 0
failed.**

| Files | Tests |
|---|---|
| test_letf_engine.py | 46 |
| test_letf_engine_review.py | 20 |
| test_fy_guard.py | 11 |
| test_fy_growth.py | 11 |
| test_fy_theory.py | 8 |
| the other workflow's test_letf_data.py | 47 |
| the other workflow's test_theory_letf.py | 43 |

- **Review tests before the fixes.** Run on 1.0, 18 of the first 19 review tests failed. The one that passed is the
  F3 guard on the hold controls. The second F8 test failed on the first 1.1 draft.
- **Edits to the builder's tests.**
  - `test_evaluate_and_registry` now passes `dates` to `tercile_cuts`.
  - `test_time_exit_constant_mix_and_hold_controls` now asks for `T=None`, the 1.0 rule that it checks.
- **Transient failure in another workflow's test.** One intermediate full run had a failure in
  test_letf_data.py::test_cost_dispersion_recovers_tau_and_falls_back. That file and letf_data.py were being edited by
  the other workflow at the time. The test passed when rerun alone and in the final full run. It was not touched.
