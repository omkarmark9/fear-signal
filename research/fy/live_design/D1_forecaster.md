# D1. The forecast model of the daily leveraged-fund runs

Design for review, written 2026-12-18 (Friday, before the open). Nothing in this file has been built, fitted or run
on market data. The numbers are of four kinds, and each is marked where it appears: formulas and illustrative
closed-form examples; counts of the fund universe (research/fy/results/letf_universe.csv, letf_costs.csv); results
already in the repo, cited by file; and two small checks made for this design (a count of DEV VIX selloff episodes,
section 8.3, and a synthetic-only simulation of the promotion rule, section 8.4).

Research only. The forecaster never places, changes, reviews or cancels an order, and never calls a Robinhood order,
review or approval tool. It reads no option data of any kind: no option prices, no implied volatility. VIX, VIX3M and
VXN (part of the data set) label regimes and date selloff episodes after the fact; they are never a model input.

Read for this design: research/fy/docs/LETF_DATA.md, ENGINE_LETF.md and LEARNED.md; research/fy/results/
theory_letf_s1..s9_summary.json and theory_letf_s4_exits.csv (THEORY_LETF.md does not exist yet, so "the theory's
section 4" below means theory_letf_s4_*); research/fy/code/guard.py, letf_data.py, letf_engine.py, theory_letf.py;
research/edge/README.md, PREREG_P.md, pmodel.py, simlive.py, scoreedge.py, data.py; research/live/rh_bars.py,
earnings_pit.py, livecal.py; src/fearsignal/universe.py.

## 0. Decisions at a glance

| # | Question | Decision |
|---|---|---|
| 1 | Underlying path | Daily GJR-GARCH whose variance level is a slowly moving filtered component (no DEV variance level is carried into 2026); dynamics pooled per group on DEV by Gaussian QML; fat tails and the overnight gap by filtered historical simulation of standardized (gap, open-to-close) pairs; earnings reaction days on single stocks drawn from a pooled DEV earnings pool scaled by k s^αE (s = the stock's own slow volatility); the fund follows by the engine's daily-reset identity with T-bill financing, cost c, zero floor and intraday ruin |
| 2 | Intraday touches | Brownian-bridge maximum (minimum for inverse funds) of the underlying given the session's open and close, variance calibrated on DEV highs and lows; open at or above the limit fills at the open; stop judged on the close and filled at that close; take-profit touch and stop close in one session: the stop is taken (flagged) |
| 3 | Comparator | One, pre-declared: a zero-excess-drift lognormal with EWMA (λ = 0.94) volatility held flat, Gaussian gap and intraday parts, plain Brownian bridge, through the same fund mapping, costs and fill rules |
| 4 | Exit grid | Take-profit on the fund {none, +5, +10, +20, +40}% x stop on the fund's close {none, -10, -20, -30}% x H {5, 21} sessions = 40 exits per fund; about 260 modeled funds give about 10,400 rows per run (both engines side by side, about 63 columns); one representative fund per (underlying, leverage) pair gives the 8,000 scored rows |
| 5 | Outputs | P(take-profit first), P(stop first), P(neither by H), E[R], E[log(1+R)], excess log growth over cash, R quantiles 5/25/50/75/95, ambiguity, gap fills and stop overshoot, ruin; drag (volatility decay, financing, fee) per fund and H; break-even drifts BE_log and BE_0; Kelly fraction f*(μ) as a function |
| 6 | Drift | Zero excess drift (the underlying earns the T-bill rate) in both engines. Any drift view enters by exponential tilting of the same simulated paths; a thesis drift is a separately named, separately filed and separately tested variant |
| 7 | Validation | Closed forms and an exact quadrature under GBM; DEV out-of-sample calibration 1999-2018 in two protocols (annual refit; frozen at 1998), scored against the comparator by calm and volatile regimes; pre-declared gates before the first live row |
| 8 | Scoring | Primary: categorical log score of the exit outcome, model minus comparator, per selloff cluster (episodes merged over 21 sessions), from the decision run of the cluster's first day; promotion at fixed looks of 12, 18, 24, 36 and 48 clusters with t >= 2.5 and t >= 2.5 without the most influential cluster |

## Hygiene in one place

- Fitting. Every parameter of the model is fitted on DEV (1986-01-02..2018-12-31) through the guarded loaders of
  letf_data.py. The comparator has no fitted parameter of its own; it shares two DEV plumbing constants (the gap share
  φ_g and the half-day variance ratio, sections 1.8 and 3.1).
- The one declared exception (rule 2): an underlying without enough DEV history takes its volatility level from a
  trailing window and its other parameters from its group's pooled DEV fit (section 1.6).
- State. The current state (latest closes, filtered volatility, the comparator's EWMA, trend and drawdown context,
  earnings dates, the T-bill rate, VIX for labels) is read only through a new module research/fy/code/fy_state.py, the
  declared forecast-only state read: it reads the raw files and the Robinhood tool results directly, logs every read
  to research/fy/results/live_state_reads.jsonl (file or tool, first and last date, rows, sha256, purpose, time, run
  id) and is imported by nothing but the live run (a test greps the tree for other importers and for raw reads of post-
  2018 files by forecaster code).
- Never computed by the forecaster, its validation or its scorer: the performance of any trading rule or of holding any
  fund over any period after 2018. DEV validation (section 7) does compute outcomes of the exit rules, on DEV only.
- Live outcomes. Scoring needs live outcomes (did the take-profit fill first?). Section 8.2 declares a second narrow
  path, research/fy/code/fy_resolve.py, that reads LIVE fund bars only (never HOLDOUT), logs to
  research/fy/results/live_resolution_reads.jsonl and writes per-row outcome categories and realized trade returns that
  only the proper-score code reads. This is how the owner's rule "score each forecast" is met without computing rule
  performance; it needs the orchestrator's confirmation (open item 1, section 10).
- guard.check_window keeps its signature and meaning; the forecaster does not call it for live dates.
- Yahoo is never called by a forecast run. The bar files the state read uses are refreshed by the data pipeline outside
  the production windows (06:12-07:20 and 16:40-17:50 ET) and outside letf_data.YAHOO_BLACKOUT.

## 1. The underlying's daily path model

### 1.1 Timing and notation

```
t                 a NYSE session (research/live/livecal.py: is_session, half days, declared closures)
e                 the decision day. The trade is bought at the official close of e. Two runs describe it:
                  <e>_am (written before the open of e, state through the close of e-1) and
                  <e>_pm (the decision run, written before 15:25 ET on e, state plus the day's quotes so far)
H                 5 or 21. The trade lives on sessions e+1 .. e+H; the take-profit is active from the open of e+1,
                  the stop is judged on the closes of e+1 .. e+H, the time exit is the close of e+H
S_t               the underlying's total-return close: the data set's close series (^SP500TR, an ETF's adj_close,
                  a stock's adj_close; LETF_DATA section 3)
O_t, Hi_t, Lo_t   the underlying's open, high and low from its price bars, as ratios to its previous close
G_t = log(O_t/C_{t-1})        overnight gap
R_t = log(S_t/S_{t-1})        close-to-close log total return;   I_t = R_t - G_t (open to close)
r_t = exp(R_t) - 1
rf_t              T-bill rate (FRED DTB3; Yahoo ^IRX after FRED's last value), decimal per year
d_t               accrual of session t: calendar days to the next session / 360 (the data set's forward accrual,
                  letf_data.ACCRUAL_TIMING = "fwd"; a Friday carries 3 days)
δ = 1/252         one session in years, used only to annualize a drift
```

### 1.2 The mean

```
R_t = m_t + ε_t,    ε_t = σ_t z_t
m_t = log(1 + rf_t d_t) + μ δ - K(σ_t),      K(σ) = log E[exp(σ z)]
=>  E_t[1 + r_t] = (1 + rf_t d_t) exp(μ δ)   exactly, whatever the law of z
```

K is the exact cumulant generating function of the shock law in use: the empirical one of the FHS pool (a finite sum,
so the identity holds to rounding) and σ²/2 for the comparator's Gaussian. μ is the underlying's annualized excess
expected return (continuous-compounding convention). v1 sets μ = 0 (section 6); then a fund's expected session return
is exactly (rf_t - c) d_t (section 1.7): cash minus its cost.

### 1.3 The variance: GJR with an integrated slow component

```
normal session t:
  q_{t+1} = (1 - φ) q_t + φ ε_t²
  h_{t+1} = (1 - α - γ π₋ - β) q_{t+1} + α ε_t² + γ 1{ε_t < 0} ε_t² + β h_t
earnings reaction session t (single stocks, section 1.5):
  ε_t² is replaced by h_t and 1{ε_t < 0} ε_t² by π₋ h_t in both lines (variance-neutral, as research/edge/pmodel.py);
  the session is left out of the likelihood
σ_t = sqrt(h_t);   π₋ = E[z² 1{z < 0}] over the group's shock pool (1/2 for a symmetric z)
α, β, γ >= 0;   ρ := α + γ π₋ + β <= 0.995;   φ in [0.002, 0.05]
```

Expected path (used for the sigma columns and for the checks):

```
E_t[q_{t+1}] = q_t + φ (h_t - q_t)
E_t[h_{t+1}] = (1 - ρ) E_t[q_{t+1}] + ρ h_t
```

Deviations of h from q decay at rate ρ per session (half-life ln 0.5 / ln ρ: 13.5 sessions at ρ = 0.95), and q
follows h at rate φ (half-life ln 0.5 / ln(1 - φ): 69 sessions at φ = 0.01). The pair has no fixed long-run level:
the level is a filtered state, like h itself. Positivity holds by construction (all weights non-negative).

Why this form.

- The parameters are frozen at 2018-12-31 and used from December 2026. A DEV variance level (the ω of a GJR, or a
  per-name variance target) would be eight years stale. The program has already seen a GJR-FHS model lose to plain
  trailing volatility: in the edge runs K1, whose variance targets were shrunk toward a cross-section, won the 2024-25
  selection and then lost the 2026 confirmation to B1, a lognormal at trailing volatility (t -2.88;
  research/edge/README.md, LEARNED). A level that does not follow the data is one candidate reason; this form removes
  it.
- It treats names with and without DEV history the same way: only the dynamics (α, γ, β, φ) come from DEV; the level
  comes from the filtered state.
- It keeps what a flat EWMA lacks: the fast decay after a spike, and asymmetry (larger variance after down days).

The alternative, held for a DEV choice: a plain GJR with a per-name DEV variance target shrunk toward its group (60
sessions of shrinkage, as pmodel.py), with the trailing-window level for names without enough DEV history. Choice rule,
pre-declared and DEV only: run both through protocol B of section 7.3; keep the component form unless the alternative
has the better mean primary score with block-bootstrap t >= 2. Both evaluations go into
research/fy/results/trials.jsonl.

### 1.4 Fat tails and the overnight gap: filtered historical simulation

A pool element is one DEV normal session s of one name with a valid open:

```
(zg_s, zc_s) = (G_s, I_s - m_s) / σ_s          σ_s from the final DEV filter
```

Each component is centred on its pool mean, then both are scaled by one factor so that E[(zg + zc)²] = 1 over the
pool. A simulated normal session draws one pair and sets

```
G_t = σ_t zg,    I_t = m_t + σ_t zc,    R_t = G_t + I_t
```

so the dependence between the overnight gap and the session that follows, the skew and the tails come from the data
and not from a parametric law. The gap share of the pool is v_g = E[zg²], the intraday share v_c = E[zc²].

- Pools: one per group (section 1.6) and one per name. Name i draws from its own pool with probability w_i and from
  its group pool otherwise; w_i = 0.7 when i has at least 1,000 valid DEV pair days, else 0 (the edge K1 used 70/30).
- Valid opens: index opens equal the previous close through 1999 (^NDX), 2004 (^SOX), 2005 (^GSPC), 2006 (^RUT) and
  2011 (^MID) (LETF_DATA); those years give no pairs. Where an index's own opens are invalid, its pair pool may use the
  bars of its 1x ETF (SPY, QQQ, IWM, DIA, MDY) for those years. Any name-year with more than 20% of opens equal to the
  previous close is dropped from the pools. Reaction sessions and the session after a split are never pool elements.
- Every DEV session with a valid close enters the variance fit, with or without a valid open.
- Known limit: FHS cannot produce a standardized shock beyond the pool's extremes. The 1987-10-19 index day (-20.5%,
  theory_letf_s1) has no valid open and is not a pool element. The comparator's Gaussian is thinner still, so the
  limit cannot favour the model.

### 1.5 Earnings reaction sessions (single stocks only)

On a reaction session t of a single stock:

```
R_t = m^E_t + σ^E_t (wg + wc),     σ^E_t = k (sqrt(q_t))^αE
G_t = σ^E_t wg,   I_t = m^E_t + σ^E_t wc
(wg, wc) drawn from the pooled DEV earnings pool;  m^E_t uses that pool's K
the variance state is updated variance-neutrally (1.3); the bridge uses the reaction-day constants (2.3)
```

Fit on DEV, pooled over all single stocks with DEV reactions: Gaussian QML of (k, αE),

```
minimize  Σ_j [ log σ_j² + ε_j² / σ_j² ],    σ_j = k s_j^αE,   s_j = sqrt(q) of the name's filter at reaction j
```

(q at j is built from data through the previous close). αE below 1 means calm names jump by more of their own
volatility than wild ones. The pool is (wg, wc)_j = (G_j, I_j - m_j)/σ̂_j, centred and scaled like 1.4. Index, sector,
Treasury and gold underlyings have no earnings layer. Reference magnitudes, not used in the fit (LEARNED, 2021-26
universe): median |reaction| 7.2%, 34.8% beyond 10%, about 87% of the move in the opening gap, |r| / trailing-63 sd
median 2.2; one synthetic 2x trade lost 100% on a -56% earnings gap (levered study X-LIM).

Where earnings dates come from.

- DEV, primary: Yahoo's earnings history (yfinance `get_earnings_dates(limit=100)`). Checked on 2026-12-18 (outside
  the production windows) for NVDA, INTC and CSCO: each returns about 67 DEV reports back to 2002, with a time of day.
  A stamp at or after 16:00 ET means after the close (reaction on the next session); before 09:30 means before the open
  (reaction that session); other stamps are resolved by the next rule.
- DEV, unresolved stamps: of the two candidate sessions (report day, next session), the one with the larger |G|/σ.
  DEV only; never used live.
- DEV before 2002 and gaps: a year-stepped volume heuristic adapted from research/edge/data.py: project each known
  report date back by whole years (91-day steps drift about 37 days over 30 years), search 10 sessions either side for
  the largest (volume / trailing-50 median volume) x |G|/σ, accept when the volume ratio is at least 2, flag
  'heuristic'. It is validated on 2002-2018 as if Yahoo's dates were unknown: if exact-session agreement is below 85%,
  heuristic days are not used as reaction days; instead the session either side of each projected date is masked (out
  of the likelihood and out of the pools).
- Not available: Robinhood's SEC filing index has no DEV-era 8-Ks (checked 2026-12-18: NVDA 8-K, 2005-2018, none
  returned), and www.sec.gov refuses scripted requests from this machine (LETF_DATA). EDGAR Item 2.02 acceptance times
  would be the best DEV source; they need a contact User-Agent that the owner would have to approve and keep out of
  this public repo. Optional, not required.
- LIVE: Robinhood `get_earnings_calendar` snapshots taken by the fy runs with their own declared call: symbols = the
  sorted single-stock underlyings of the modeled funds; two calls of 31 days from the run date (31 days is the tool's
  per-call limit, and 21 sessions can span more than 31 calendar days). The results are read from the session
  transcript with the rh_bars.py / earnings_pit.py pattern (never retyped; sha256 manifest; never overwritten) into
  data/raw/fy_earnings_pit/, a directory of its own, so that model 1's declared call (all 134 names, 14 days) and its
  files stay untouched. Reaction session by earnings_pit.reaction_session's rule (am: the report day; pm: the next
  session; unknown timing: the name's habitual timing, else pm).
- LIVE, gaps: a name absent from the window whose habitual cycle (last report + the median of its last 8 gaps) falls
  in e+1 .. e+H gets the jump on that session, flag `earnings_date_inferred`. Unverified dates are used as given, flag
  `report_date_estimated`. Every row carries the earnings date, timing and source it used.

### 1.6 Groups, pooled DEV fits, the peer rule and the trailing-volatility exception

The universe today (letf_universe.csv): 280 trading and 2 closing funds; 260 of them have an underlying key (the rest,
such as calendar-reset or proxy-less funds, are not modeled and are listed in the run manifest with the reason); 200
distinct (underlying, L) pairs on 114 underlyings. "Enough DEV history" = at least 1,000 DEV sessions with a valid
close by 2018-12-31 (the counts below use a start before 2015 as a stand-in).

| Group | Data set groups | Underlyings | with >= 4 DEV years | with less | none |
|---|---|---|---|---|---|
| G1 broad equity index | a_broad, a_broad_other | 10 | 10 | 0 | 0 |
| G2 sector and industry | b_sector | 36 | 31 | 3 | 2 |
| G3 single stock | c_single | 65 | 38 | 5 | 22 |
| G4 Treasury | d_treasury | 2 | 2 | 0 | 0 |
| G5 gold miners | d_gold | 1 | 1 | 0 | 0 |

Per group: (α, γ, β, φ), π₋, the pair pool, the bridge constants, the gap share φ_g and the half-day ratio. A group
with fewer than 5,000 DEV name-days in its fit takes G1's dynamics (declared; G4 and G5 are checked against this).

Estimation: Gaussian QML pooled over the names of a group, each name with its own (h, q) path:

```
maximize  -1/2 Σ_i Σ_{t in N_i} [ log h_it + ε_it² / h_it ]
```

N_i = name i's normal DEV sessions after its first 250 (which only warm the filter, started at q = h = the mean square
of its first 60 normal returns). Standard errors: sandwich, clustered by name. Gaussian QML is consistent for the
variance dynamics whatever the shock law, which FHS then supplies. π₋ and the pool depend on each other: the first pass
fits with π₋ = 1/2, builds the pool, computes π₋ from it, and a second pass refits with that value (two passes,
declared; the pool of the second pass is the one frozen).

- A name with enough DEV history: the group's dynamics; own pool weight 0.7; its DEV days enter the group fit and,
  for a single stock, the earnings fit.
- The pooled-peer rule, for a name without enough DEV history (today 5 + 3 short, 22 + 2 none): the group's dynamics,
  the group pool only (w = 0), the pooled earnings scale (k, αE) and earnings pool, the group's bridge constants and
  gap share.
- The trailing-volatility exception, for the same names: the filter starts at the name's first session with
  q_0 = h_0 = the mean square of its demeaned normal returns over the trailing window (the last min(n, 252) sessions
  before the origin, at least 60) and runs forward to the origin. Under the component form this start is the only
  place a trailing level enters, and it fades at rate (1 - φ) per session. Under the alternative form it is the
  variance level itself. Flags: `short_history` below 500 sessions of history; below 60 sessions there is no forecast
  (`too_new`).

### 1.7 From the underlying to the fund

Exactly the data set's and the engine's identity (letf_data.synth_path, letf_engine.fund_path), for a fund with
leverage L and annual cost c:

```
k_t      = ((L - 1) rf_t + c) d_t
close    F_t    = F_{t-1} · max(0, 1 + L r_t - k_t)
open     F^O_t  = F_{t-1} · max(0, 1 + L (O_t - 1) - k_t)
high     F^Hi_t = F_{t-1} · (1 + L (X⁺_t - 1) - k_t),   X⁺ = Hi_t for L > 0, X⁺ = Lo_t for L < 0
low      F^Lo_t = F_{t-1} · max(0, 1 + L (X⁻_t - 1) - k_t),  X⁻ = Lo_t for L > 0, X⁻ = Hi_t for L < 0
zero floor:     once 1 + L r_t - k_t <= 0 the fund is worth 0 for good
intraday ruin:  1 + L (X⁻_t - 1) - k_t <= 0 wipes the fund that session (engine default intraday_ruin = True)
```

- Financing: with r_t = rf_t d_t + x_t (x the excess return), F_t / F_{t-1} - 1 = rf_t d_t + L x_t - c d_t. The fund
  earns cash plus L times the underlying's excess return, minus c; the (L - 1) rf term is the borrowing (or, for L < 0,
  the extra interest on the short proceeds: an inverse fund earns (1 + |L|) rf on its collateral before c).
- Inverse funds: the same formula with L < 0; an inverse fund's high comes from the underlying's low; it is wiped by a
  one-day rise of 1/|L| (+50% for -2x, +33% for -3x).
- c: the pair's `cost` from research/fy/results/letf_costs.csv, frozen by sha256 and carried per row with its
  `cost_basis`. c is a data-set input shared with the engine, not a forecaster parameter. For 58 pairs c was fitted on
  DEV fund data (`c_fit_dev`); for 98 pairs (`c_fit`: 54 single-stock, 39 sector, 5 other) it rests at least in part
  on fund data after 2018 (LETF_DATA: "single-stock costs rest on 2022-26 only"), which sits outside rule (2); see open
  item 2. Both engines use the same c, so it cannot bias the comparison.
- rf is held flat over the horizon at the origin's latest rate (a 25 bp move changes a 3x fund's carry over 21
  sessions by about 0.03%).
- Transaction cost 10 bp per side (the engine's default): R = F_exit (1 - 0.001) / (F_entry (1 + 0.001)) - 1.
- Not modeled, in either engine: tracking noise of the fund around its identity (close-based RMS 0.27%/day for index
  funds, 0.34% single-stock; LETF_DATA), premiums and discounts, changes of c, swap resets. The resolver flags the
  cases it can see (section 8.2).
- Unit test: on the same underlying bars, the forecaster's fund path equals letf_engine.fund_path and
  letf_data.synth_path to 1e-12.

### 1.8 One run, step by step

For each modeled underlying u (with its state from fy_state.py) and each engine:

1. Session e. The am run simulates e in full (only to move the state; the barriers are set from e's close, whatever
   it is). The pm run takes the observed return of e up to the quote (the Robinhood quote of u's tradable proxy, read
   from the transcript) as e's return for the state update in both engines and ignores the remaining minutes: they move
   only the state, not the barriers, which the resolver sets from the actual close.
2. Sessions e+1 .. e+21. Draw a pair (or an earnings pair on a reaction session), form G, I, R from the mean and σ,
   update (h, q). On a half day the session's variance is multiplied by ρ_half, the DEV pooled ratio of half-day to
   normal-day variance (a shared plumbing constant; livecal.is_half_day gives the days).
3. Draw two uniforms per path and session: U for take-profit touches, V for intraday ruin.
4. Map to every fund on u (each L and c) with the same draws, then apply every exit (section 2) to every fund. H = 5
   reads the first 5 sessions of the same paths.

N = 20,000 paths per engine and underlying in live runs (Monte Carlo standard error of any probability <= 0.0036);
N = 4,000 in DEV validation. Seeds: `numpy.random.default_rng([20261218, yyyymmdd(e), crc32(u), engine, run_kind])`,
recorded in the run manifest with the state snapshot, so that every row, and any drift μ (section 5.4), can be
recomputed exactly later. Model and comparator use independent streams.

### 1.9 The forecast-only state read

fy_state.py is the only forecaster code that reads data after 2018. Per run it reads, and logs one line for each read:

- the underlying's bar file (data/raw/letf/bars/...): the last 1,260 sessions for the model filter (when the name has
  that much history, q starts at the mean square of the window's first 60 normal returns, and with φ >= 0.002 that
  start keeps at most about 9% weight at the origin; shorter histories start as in 1.6) and the last 252 for the
  comparator's EWMA;
- the T-bill rate (data/raw/letf/rates.parquet, last row), VIX (data/raw/letf/vix.parquet, last 60 rows, labels only);
- the fy earnings snapshots of section 1.5 and the pm run's Robinhood quotes, both from the transcript;
- letf_universe.csv and letf_costs.csv (metadata).

It returns, per underlying: h, q, the comparator's σ_C, the last close date, the pm partial return, the earnings
schedule inside the horizon, and context that v1 does not use in any forecast (close over its 200-session mean,
drawdown from the 252-session high). Everything it returns is written into the run manifest. The 1,260-session window
reaches back into the HOLDOUT years; only the filters' end states and the two context numbers are kept, and no other
statistic of those returns is computed or stored.

### 1.10 The frozen parameter file

research/fy/results/fy_forecast_params_v1.json, with the pools in fy_forecast_pools_v1.npz. Written once, after the
gates of section 7 pass; never edited; a change is a new version and a new trial line.

- versions: model `fy-fc-1.0`, comparator `fy-cmp-1.0`; fit window; sha256 of data/raw/letf/manifest.json and of
  each input file; git sha of the forecaster code at freeze;
- the variance form chosen (1.3) and the trial ids behind the choice;
- per group: α, γ, β, φ, π₋, ρ, number of names and name-days, log-likelihood, sandwich standard errors;
- per underlying: group, DEV sessions, enough-history flag, own-pool weight, pool index ranges (and, for the
  alternative form, the DEV variance target);
- earnings: k, αE, standard errors, number of reactions, timing-resolution counts, heuristic agreement rate;
- bridge: κ0, κ1 per group for normal sessions; κE0, κE1 for reaction sessions; v_c per group; ρ_half;
- comparator: λ = 0.94, the EWMA start rule, the gap share φ_g per group;
- funds: sha256 of letf_costs.csv and letf_universe.csv; the representative fund of each pair (section 4.3);
- the exit grid, horizons, transaction cost, probability floor 1e-4, the informative-row threshold 0.98;
- simulation: N (20,000 live, 4,000 DEV), the seed rule; drift: μ = 0, the tilt method, the Kelly μ grid, the
  break-even tolerance (0.25%/yr), bounds (+-300%/yr) and effective-sample floor (0.1 N);
- state: window lengths (1,260 and 252) and minimum histories (60, 500, 1,000);
- scoring: the primary score, the cluster rule, the looks (12, 18, 24, 36, 48) and the constant 2.5;
- the pools' sha256 (the .npz).

The JSON is hashed in canonical form (sorted keys) into fy_forecast_params_v1.sha256. Every row carries
`model_version = fy-fc-1.0+p<first 8 hex of that sha>`, and every run manifest carries the full sha.

## 2. Intraday take-profit touches, stops and fills

### 2.1 Thresholds on the underlying

For a fund whose previous close is F_{t-1}, with carry k_t, take-profit level P_TP = F_entry (1 + tp) and stop level
P_SL = F_entry (1 - sl):

```
L > 0:  fund high >= P_TP   <=>  Hi_t >= 1 + (P_TP/F_{t-1} - 1 + k_t)/L  =: exp(b_t)
L < 0:  fund high >= P_TP   <=>  Lo_t <= 1 + (P_TP/F_{t-1} - 1 + k_t)/L  =: exp(b_t)       (dividing by L < 0 flips it)
stop:   fund close <= P_SL  <=>  1 + L r_t - k_t <= P_SL / F_{t-1}
gap:    fund open >= P_TP   <=>  1 + L (O_t - 1) - k_t >= P_TP / F_{t-1}
```

(If the bracket defining exp(b_t) is not positive, the level cannot be reached without ruin and the touch is
impossible.)

### 2.2 The order within a session

The same order in the simulator, the engine's `_find_exit` and the resolver:

1. Open. F^O_t >= P_TP: sold at F^O_t, at or above the limit (a gap through the limit fills at the open).
2. Ruin. The adverse extreme wipes the fund: exit at 0 (flag `ambiguous` if the take-profit was also touched).
3. Stop on the close. F_t <= P_SL: sold at F_t, however far below the stop (gap-through). If the take-profit was
   touched in the same session (step 4's test), the stop is still taken and the row is flagged `ambiguous`.
4. Touch. The session's high reaches P_TP: sold at P_TP.
5. Time. t = e + H: sold at F_t.

The take-profit is a resting GTC limit active from the open of e+1, regular session only; the stop is judged on closes
from e+1. Why the stop wins a same-session tie: daily bars do not say whether the high came before the fall to the
close; taking the stop can only make the forecast worse for the trade, never better, and the resolver uses the same
rule, so forecast and outcome describe the same event. The output p_ambig says how much hangs on the rule.

### 2.3 The touch probability given the open and the close

Within the session the underlying's log price (relative to its previous close) runs from g = G_t at the open to
x = G_t + I_t at the close. As a Brownian bridge with variance s_t² (reflection principle for pinned Brownian
motion):

```
P(max >= b | g, x) = 1                                 if b <= max(g, x)
                   = exp(-2 (b - g)(b - x) / s_t²)     otherwise
P(min <= b | g, x) = 1                                 if b >= min(g, x)
                   = exp(-2 (g - b)(x - b) / s_t²)     otherwise
```

L > 0 funds use the maximum, L < 0 funds the minimum; ruin uses the other extreme.

Bridge variance:

```
model:       s_t² = σ_t² v_c κ(u_t),   κ(u) = κ0 + κ1 u²,   u_t = |zc| / sqrt(v_c)   (the day's intraday move in sd units)
             reaction sessions: σ^E_t, the earnings pool's v_c^E and (κE0, κE1)
comparator:  s_t² = σ_C² (1 - φ_g)      (κ ≡ 1: plain Brownian motion inside the session)
```

Why κ(u): one diffusion variance per day understates the range on big-move days and overstates it on quiet days,
because the day's own volatility is random; κ1 lets the data say by how much. κ0 = 1, κ1 = 0 is the textbook bridge.

Fit (DEV; per group for normal sessions, pooled for reaction sessions): on sessions with valid open, high, low and
close and σ_t from the fitted filter, maximize the Bernoulli likelihood of exceedances at fixed distances

```
b_j = max(g, x) + j · 0.25 σ_t sqrt(v_c),  j = 1..8   (and the mirror image below min(g, x) for lows)
Σ_t Σ_j [ y_tj log p_tj + (1 - y_tj) log(1 - p_tj) ],   y_tj = 1{high >= b_j},   p_tj from the bridge formula
```

Exceedances rather than the density of the high, because the high equals the open or the close on many days (a point
mass a bridge does not have), and because exceedance at a distance is exactly what a take-profit needs. Highs and lows
share (κ0, κ1) unless their separate fits differ by more than two standard errors (then they are split; declared).

### 2.4 Implementation

One uniform U per path and session, shared by every take-profit level and every fund on that underlying:
touched(b) = U < P(max >= b | g, x). The probability falls as b rises, so a path that touches +20% in a session also
touches +10% and +5% in it: touch probabilities are coherent across the grid. A second, independent uniform V decides
intraday ruin (the joint law of a bridge's maximum and minimum is not needed: ruin thresholds are 33-50% away). Rao-
Blackwellized weights in place of U are allowed only if they pass the same tests (section 7.1).

### 2.5 Gap through the stop, gap through the limit

The stop is judged on the close, so every stop fill is a close at or below the stop. Its overshoot, in return points
of the entry, is o = (P_SL - F_exit) / F_entry. Outputs: p_gapthru5 = P(stop exit with o >= 0.05) (the edge's
le20_given_stop idea, made unconditional) and e_overshoot = E[o | stop exit]. Evidence that it matters: gap-through
slippage of 3.7-16.3% on actual 2x funds (LEARNED, X-LIM); under Merton jumps a -20% stop on a 3x fund exits at
-24.7% on average, 5% of the time at -39.6% or worse (theory_letf_s4). On the other side, p_gap_tp = P(take-profit
filled at the open) and e_gap_tp = E[F^O / P_TP - 1 | gap fill].

## 3. The comparator

### 3.1 Definition (all of it)

```
v_t = λ v_{t-1} + (1 - λ) R_t²,   λ = 0.94,   over daily log total returns, every session (earnings days included)
v started at the mean of the first 20 squared returns of a 252-session window (theory_letf.ewma_var's convention),
run to the origin (>= 100 sessions of warm-up); σ_C = sqrt(v) at the origin, held flat over the horizon
(the pm run updates v once with the observed partial return of e, as the model does)

R_t = log(1 + rf_t d_t) + μ δ - σ_C²/2 + σ_C ( sqrt(φ_g) Zg_t + sqrt(1 - φ_g) Zc_t ),   Zg, Zc iid N(0, 1),  μ = 0
G_t = σ_C sqrt(φ_g) Zg_t  (the gap),   I_t = R_t - G_t  (the session, which carries the mean)
intraday path: Brownian bridge with variance (1 - φ_g) σ_C²;   half days: variance x ρ_half
```

φ_g is the DEV pooled gap share of the underlying's group (v_g / (v_g + v_c) of section 1.4), a shared plumbing
constant: without some gap share the open would equal the previous close and the gap-fill rule could never fire.
Everything else is identical to the model and computed by the same code: fund mapping, c, rf, the calendar, entry at
the close of e, the fill order and the tie rule, cash after exit, horizons, outputs and resolution.

### 3.2 Why one comparator

- One pre-declared comparison is one primary hypothesis: no correction at the promotion step. Each extra comparator
  would split the error rate (or need Holm) and stretch a wait that is already measured in years (section 8.4).
- It is the simplest forecast that is still honest about the fund: daily reset, financing, cost, zero floor, the gap
  at the open, the fill rules. A win cannot come from plumbing, because the plumbing is shared.
- It is the bar the program failed to clear before: the plain lognormal B1 beat the GJR-FHS model K1 in the edge's
  2026 confirmation (t -2.88). If the model cannot beat a lognormal, it should not size trades.
- EWMA 0.94 rather than a trailing window: the RiskMetrics constant, no window length to choose, quicker after a
  shock.

### 3.3 What the comparison isolates

Everything the model adds to a textbook lognormal, together:

| Model feature | Comparator |
|---|---|
| (a) variance path over the horizon: decay toward the slow component, asymmetry after down days | σ flat at today's EWMA |
| (b) shock shape: FHS fat tails, skew, the joint law of gap and session | Gaussian, independent gap and session |
| (c) scheduled earnings jumps on single stocks, sized to the stock's own volatility | none; past reactions are only smeared into the EWMA for weeks |
| (d) intraday range calibration κ(u) | plain bridge |

What it does not test: the fund mapping, costs, fills and drift (all shared, and zero drift in both). A model win says
(a)-(d) together forecast exits better; the DEV ablations of section 7.4 say which part carried it.

## 4. The fixed exit grid

### 4.1 The grid

| Dimension | Levels |
|---|---|
| take-profit on the fund (resting limit from e+1) | none, +5%, +10%, +20%, +40% |
| stop on the fund's close | none, -10%, -20%, -30% |
| horizon H (sessions) | 5, 21 |

5 x 4 x 2 = 40 exits per fund: 2 hold rows (no barrier), 8 take-profit-only rows, 6 stop-only rows (the no-stop case
is the take-profit-only and hold rows), 24 rows with both barriers. Barriers are fixed percentages of the fund because
that is how the owner's order is written (sell at +x% after buying).

### 4.2 Why these levels

From the theory's section 4 (research/fy/results/theory_letf_s4_summary.json, theory_letf_s4_exits.csv):

- Under independent increments, exits change nothing. Wald's identity held in all 18 rule x leverage cells (max |z|
  1.46), and take-profit equalled the time-matched hold under GBM and Merton jumps (max |z| 1.87). An exit can only
  matter through path dependence.
- The sign follows the path model (growth per year, rule minus time-matched hold): reversal (AR -0.08) take-profit
  +0.0056, stop -0.0034; momentum (AR +0.08) take-profit -0.0062, stop +0.0048; GARCH take-profit +0.0041, stop
  +0.0041, both +0.0060; regime switching stop +0.0269, both +0.0295; mean reversion in levels take-profit +0.0235,
  stop -0.0185. So a GARCH-type model predicts small exit effects and the iid comparator predicts none. The grid must
  contain the no-exit baselines and both barrier sides so the score can tell which view is right.
- Mapping: a +10% take-profit on a 3x fund at 25% volatility needed a mean index move of +5.3%, not the naive +3.3%
  (p_hit 0.84 within 63 sessions, median 11 sessions): fund levels must be simulated, not divided by L.
- Discrete monitoring: a stop judged on closes is reached less often than the continuous formula says (BGK shift
  0.5826 σ sqrt(Δt): max error 0.008 with the shift, 0.049 without), and it overshoots: under GBM a -10% stop on 3x
  exits at -11.8% on average (5% at -14.8%), under Merton a -20% stop at -24.7% (5% at -39.6%).

From the program's exit studies (LEARNED, levered study): 0 of 23 exit rules beat their holding-time controls on DEV;
mean log return per trade fell with the holding period (0.041 - 0.0040 x sessions, R² 0.78); after drops, stops were
hit 30.1% of the time against 49.7% under a martingale (t -3.83), so stops cut winners; a +20% resting limit on actual
2x funds lost 7.7% log per trade (t -2.42), with gap-through slippage of 3.7-16.3%. Hence the hold rows, the no-stop
rows, the wide stops and the overshoot columns: the evidence says exits add no edge by themselves, and the grid is there
to measure the forecast, not to sell exits.

Coverage by fund family (illustrative volatility levels, not forecasts; DEV realized volatility ranges in
theory_letf_s5 and s3): one standard deviation of the fund over H is σ_f sqrt(H/252), with σ_f ≈ |L| σ_u.

| Fund family | σ_u | σ_f | sd over 5 sessions | sd over 21 sessions |
|---|---|---|---|---|
| 2x S&P 500 | 16% | 32% | 4.5% | 9.2% |
| 3x 20+ year Treasuries | 15% | 45% | 6.3% | 13.0% |
| 3x Nasdaq-100 | 22% | 66% | 9.3% | 19.1% |
| 2x gold miners | 35% | 70% | 9.9% | 20.2% |
| 3x semiconductors | 35% | 105% | 14.8% | 30.3% |
| 2x single AI stock | 55% | 110% | 15.5% | 31.8% |

At each horizon every family has at least two take-profit levels between about 0.3 and 2.6 standard deviations, and
at least two stop levels there except the calmest funds over 5 sessions (2x S&P 500 and 3x Treasuries, where only
-10% is inside; -20% is a 3-4 standard deviation event). +5% exercises the gap-fill and bridge machinery on calm index
funds; +40% and -30% matter for single-stock and semiconductor funds over a month. Near-certain rows (for example +40%
on 2x S&P 500 in 5 sessions) stay in the file and drop out of the primary score by the informative-row rule (section
8.1). H = 5 and H = 21 are a week and a month, the horizons these runs were asked for; the theory's 63 sessions stay a
DEV study horizon, not a live one.

### 4.3 Rows and columns

- Rows per run: 40 exits x about 260 modeled funds = about 10,400 rows, each carrying both engines side by side (the
  edge readers' favourite: the model's probability next to the comparator's). A fund that closes inside a horizon
  (today SDD and SKYU, halting 2027-01-06) gets no rows for that horizon (flag `closing_within_H` in the manifest).
- Scored rows: one representative fund per (underlying, L) pair, the one with the largest 60-day dollar volume in
  letf_universe.csv at the first live run (frozen in the parameter file; replaced only by a logged amendment line if it
  closes): 200 pairs x 40 = 8,000 rows per run before the informative-row filter. Funds on the same pair share every
  draw and differ only by c, so scoring them all would count one forecast several times.
- Columns of the grid file (about 63):
  - identifiers (17): run_id, entry_date, run_kind, written_utc, model_version, params_sha8, fund, underlying_key,
    group, L, cost_c, cost_basis, representative, exit_id, tp, sl, H;
  - per engine, prefixed m_ and c_ (21 each, 42): p_tp, p_stop, p_none, e_tau, e_ret, e_log, d_excess, q05, q25, q50,
    q75, q95, p_ambig, p_gap_tp, e_gap_tp, p_gapthru5, e_overshoot, p_ruin, be_log, be_zero, be_status;
  - row context (4): earnings (date, timing, source), flags, informative, n_paths.
- Fund table: one row per fund and H (about 520 rows, about 24 columns): per engine sigma_u (mean forecast
  volatility over H, annualized), p_up_H, drag_vol, drag_fin, drag_fee, drag_total, drag_resid; state h, q, σ_C,
  last close date; context (close over 200-session mean, drawdown from the 252-session high, next earnings).
- Kelly table: hold rows of every fund, both engines, μ in {-40, -20, -10, -5, 0, 5, 10, 20, 40}%/yr: D(μ),
  E[X(μ)], f*(μ) (about 9,400 rows). Any other row and μ comes from the function of section 5.4.
- Size: the grid is about 6 MB as CSV, about 1.5 MB gzipped, per run. Where it is stored (repo, compressed, or a
  hashed file outside git) is the run-file design's decision; the forecast must be committed or hashed and timestamped
  before the entry close either way.

## 5. Outputs, defined

All per (fund, exit, engine) unless stated; expectations are means over the N paths; μ = 0 except in 5.3 and 5.4.

### 5.1 Exit distribution

```
R           the trade's return, net of 10 bp per side, at its exit (take-profit, stop, ruin or time)
τ           the exit session (e+1 .. e+H);  e_tau = E[τ - e]
category    TP (exit at the open above the limit or at the limit), STOP (close stop, or ruin), NONE (time exit at e+H)
            rows without a stop: ruin falls in NONE (the trade is held at 0 to H)
p_tp, p_stop, p_none        the category probabilities (they sum to 1; rows with one barrier have one of them at 0)
e_ret = E[R]
e_log = E[log max(1 + R, 1e-4)]       the floor is declared: an all-in trade with any chance of ruin has expected log
                                       -infinity; p_ruin is reported beside it, and Kelly (5.4) uses no floor
q05 .. q95                            quantiles of R (for hold rows: the fund's return over H, net of costs)
p_ambig                               P(take-profit touched and stop taken in the same session)
```

### 5.2 Excess log growth and drag

The trade is compared with cash over its own life; after the exit the money sits in cash to H, which earns the same
as the benchmark, so it cancels:

```
G_τ = Π_{t=e+1..τ} (1 + rf_t d_t)        cash growth on the fund's own accrual
X   = (1 + R) / G_τ - 1                  the trade's return in excess of cash
d_excess = D(μ) = E[ log max(1 + X, 1e-4) ]
```

Drag of the held fund over H (fund table), from log(1 + L r - k) ≈ L r - k - L² r²/2 and L log(1 + r) ≈ L r - L r²/2:

```
drag_total = L · E[Σ_t log(1 + r_t)] - E[log(F_{e+H} / F_e)]        exact, simulated
drag_vol   = (L² - L)/2 · E[Σ_t r_t²]                               volatility decay (L = 2: 1x, L = 3: 3x, L = -2: 3x,
                                                                    L = -3: 6x the summed variance)
drag_fin   = (L - 1) Σ_t rf_t d_t                                   financing; negative (a credit) for L < 0
drag_fee   = c Σ_t d_t
drag_resid = drag_total - drag_vol - drag_fin - drag_fee           higher-order terms: skew, kurtosis, zero floor
```

In excess-return terms the financing cancels (the fund earns cash plus L times the excess return), so the drag that a
drift view has to overcome is drag_vol + drag_fee; drag_fin is reported because the owner asked for it and because it
explains the gap between the fund and L times the underlying.

### 5.3 The break-even drift

For each row and engine, with the trade's excess log growth D(μ) as a function of the underlying's annualized excess
expected return μ:

```
BE_log = the μ with D(μ) = 0          the drift at which the all-in trade's expected log growth over cash is zero
BE_0   = the μ with E[X(μ)] = 0       the drift at which the trade's expected excess return is zero;
                                      the Kelly fraction is positive exactly when μ > BE_0
```

Use: buy only if the believed excess return of the underlying beats BE_log (all-in) or, for a partial stake, BE_0
(section 5.4 gives the size). At μ = BE_log the Kelly fraction of a held fund is 1/2: full stake there is twice Kelly,
whose growth over cash is zero. For an inverse fund both numbers are negative: the underlying must fall at least that
fast.

Closed form for a held fund, used as a check (continuous time, constant σ; plus the round-trip cost
0.002 x 252 / (H L)):

```
BE_0   ≈ c / L
BE_log ≈ c / L + L σ² / 2
```

| Pair (illustrative σ_u) | L | c (letf_costs) | σ_u | BE_0 | BE_log | + round trip, H = 21 / H = 5 |
|---|---|---|---|---|---|---|
| S&P 500 +2 | 2 | 1.54% | 16% | 0.8% | 3.3% | +1.2% / +5.0% |
| Nasdaq-100 +3 | 3 | 1.58% | 22% | 0.5% | 7.8% | +0.8% / +3.4% |
| SOX +3 | 3 | 1.28% | 35% | 0.4% | 18.8% | +0.8% / +3.4% |
| NVDA +2 | 2 | 9.29% | 55% | 4.6% | 34.9% | +1.2% / +5.0% |
| Nasdaq-100 -3 | -3 | 1.21% | 22% | -0.4% | -7.7% | -0.8% / -3.4% |

So a 3x Nasdaq-100 fund held for a month needs a believed excess return of about 8.6%/yr on the index at 22%
volatility just to grow at the rate of cash.

Computation. D(μ) and E[X(μ)] for any μ come from the same paths by exponential (Esscher) tilting of the shocks on
sessions e+1 .. e+H, so no exit logic is re-run:

```
pool law p_s, M(θ) = Σ_s p_s exp(θ z_s)           (FHS; Gaussian: M(θ) = exp(θ²/2))
per path and session choose θ with  M(θ + σ) / M(θ) = exp(K(σ) + μ δ)      [ Gaussian: θ = μ δ / σ exactly ]
path weight  W(μ) = Π_t exp(θ_t z_t - log M(θ_t))          (reaction sessions: the earnings pool and σ^E)
D(μ) = Σ_n W_n log max(1 + X_n, 1e-4) / Σ_n W_n,   E[X(μ)] likewise
```

The tilt makes E[1 + r_t] = (1 + rf_t d_t) exp(μ δ) exactly under the tilted law while the variance recursion runs
on the same shocks. Roots by bisection to 0.25%/yr between -300% and +300%/yr (be_status `above`, `below` when not
bracketed, `low_ess` when the effective sample size (Σ W)² / Σ W² falls under 0.1 N). For a 2x fund on a 55%-volatility
stock, μ = 40%/yr over 21 sessions gives an effective sample of about 96% of N. be_status also says `nonmonotone` if
D(μ) is not increasing (L > 0) or decreasing (L < 0) on the bracketing grid.

### 5.4 Kelly as a function of a drift view

```
f*(μ) = argmax_{f in [0, 1]}  Σ_n W_n(μ) log(1 + f X_n) / Σ_n W_n(μ)      (no floor; a wiped path keeps f* < 1)
λ*(μ) = L f*(μ)                                                            the implied exposure to the underlying
check for a held fund:  f*(μ) ≈ (L μ - c) / (L² σ̄²)                       σ̄² = the engine's mean variance over H
```

f* = 0 when E[X(μ)] <= 0; f* = 1 is flagged `cap` (no margin assumed). Example, closed form: the Nasdaq-100 +3 pair at
22% volatility and a view of μ = 6%/yr gives f* = (0.18 - 0.0158) / (9 x 0.0484) = 0.38, i.e. 38% of capital in the
fund, 1.13x exposure to the index.

`fy_model.kelly(run_id, fund, exit_id, mu, engine)` regenerates the run's paths from its manifest (seeds, state,
parameter file) and returns f*(μ), λ*(μ), D(μ), E[X(μ)] and the effective sample size. It is a function, not a
recommendation: it treats one trade alone (no other positions, no correlation), takes the drift view as certain (no
shrinkage, no parameter uncertainty), and, under the owner's rule, no model output may size a trade before promotion
(section 8). Sizing after promotion (portfolio Kelly with shrinkage) is another design's job.

## 6. Drift

v1: μ = 0 in the model and in the comparator; the underlying's total return earns the T-bill rate in expectation.

Why.

- No return predictor has survived a locked read in this program (LEARNED: no entry signal survived; model 1 forecasts
  risk, not return, H5 Hodrick t 0.70).
- A drift estimate is noise at these horizons: with 30% volatility the standard error of a mean from 20 years of data
  is about 6.7%/yr, the size of the premium itself.
- Zero drift isolates what the model is for (risk, path and exits) and keeps the model-versus-comparator test about
  the path. In the edge runs the gap between model and market was mostly engine shape and the model's CAPM drift
  (research/edge/README.md), which left the path model's own contribution unclear.
- The break-even drift turns the risk forecast into the one number a view must beat, so no drift has to be assumed.
- Known cost, shared by both engines: in a trending market zero-drift forecasts are biased. Even the edge's B1, which
  carried a CAPM drift (rf + beta x 5%), under-forecast a +20% target (0.208 against 0.243) and over-forecast a -15%
  stop (0.209 against 0.165) on the AI names in every year 2023-25; the driftless B0_IV over-forecast stops 2.36x
  (LEARNED). The DEV calibration (section 7.3) measures this bias over 1999-2018 and reports
  the "oracle drift" that would remove it, as an explanation, never as an input.

A thesis-drift variant, later.

- A thesis file, dated and committed before use, states per underlying (or per factor with loadings) an annualized
  excess return μ_thesis, its source and a falsifier; research/fy/thesis/ (the optics and networking thesis now in
  progress) is the natural first source. A view stays fixed for at least 21 sessions.
- The variant reuses the v1 paths and applies μ_thesis by the tilt of section 5.3, so it costs nothing to compute and
  differs from v1 only by the drift.
- It is logged separately: its own file per run (`<run>_thesis_<id>.csv`), `model_version = fy-fc-1.0+p<sha8>
  +drift:<thesis_id>@<thesis sha8>`, the same rows and outcomes.
- Its primary test is against v1 (does the drift add skill?), with the same score, clusters and looks, on its own
  clock, and Holm across thesis variants. It never changes v1's rows or v1's promotion clock.

## 7. Validation before the first live row

### 7.1 Synthetic tests (GBM and other known laws)

The builder runs them in research/fy/code/tests (synthetic only, .venv/bin/python -m pytest). Each probability check
uses N = 200,000 and passes at |z| <= 4 against its benchmark's Monte Carlo standard error.

| Test | Set-up | Benchmark |
|---|---|---|
| T1 mapping | any L, c, rf; synthetic bars | letf_engine.fund_path and letf_data.synth_path, equal to 1e-12 |
| T2 one barrier | GBM, L = 1, c = rf = 0, φ_g = 0, κ ≡ 1; take-profit only | P(max over [0, T] of νt + sW_t >= b) = Φ((νT - b)/(s√T)) + exp(2νb/s²) Φ((-b - νT)/(s√T)) |
| T3 two barriers | as T2, with a test switch that monitors the stop by the bridge minimum too, each session split into 78 sub-steps so that both barriers touched in one sub-step is negligible | theory_letf.two_barrier (Cox-Miller series); long horizon: p_up_inf = (1 - exp(2νa/s²)) / (exp(-2νb/s²) - exp(2νa/s²)) |
| T4 production rules | GBM, L in {2, 3, -2, -3}, φ_g > 0, take-profit by gap and bridge, stop on closes | exact quadrature: recursion on a grid of the fund's log level with the overnight step (gap fill), the session step (bridge touch, close stop, tie rule); p_tp, p_stop, p_none, E[R] and quantiles at H = 5 and 21 |
| T5 close-monitored stop | GBM, stop only | BGK-shifted closed form, max abs difference <= 0.01 (theory_letf_s4 found 0.008) |
| T6 Wald | GBM with zero log drift, L = 1, c = rf = 0, no transaction cost, every exit of the grid | E[log(F_τ/F_e)] = 0 (optional stopping; exact whatever the intraday exit time) |
| T7 exact mean | the FHS model with real-shaped pools (synthetic pools) | mean of 1 + r = 1 + rf d per session |
| T8 tilt | GBM and FHS | D(μ) by tilting = D(μ) by re-simulation with the drift; GBM hold rows: BE_log = c/L + Lσ²/2 + the cost term within 0.25%/yr |
| T9 coherence | any | touch(+20%) implies touch(+10%) per path and session; stop-only p_stop falls from -10% to -30% |
| T10 earnings | synthetic schedule | reaction session by timing; variance-neutral update; jump scale = k s^αE in distribution |
| T11 calendar | Fridays, holidays, half days | d_t from livecal; ρ_half applied; no session on a closure |
| T12 floor and ruin | -40% underlying day on 3x; +50% day on -2x | fund wiped; ruin before take-profit; exit at 0 |
| T13 recovery | simulate the fitted model at DEV lengths, refit | (α, γ, β, φ) recovered within 2 standard errors |
| T14 reproducibility | same manifest twice; engines | identical rows; model and comparator streams independent |

### 7.2 The DEV fits themselves

Reported, not gated: the group parameters with standard errors, half-lives, π₋, (k, αE), (κ0, κ1) for highs and
lows, φ_g, ρ_half, the earnings-date sources and the heuristic's agreement on 2002-2018, and the counts of pool
elements by group and decade.

### 7.3 DEV out-of-sample calibration (1999-2018)

Allowed (it is DEV) and required before the first live row.

- Protocol A, walk-forward: for each year Y in 1999..2018, fit everything on 1986..Y-1, forecast origins in Y.
- Protocol B, stale: fit once on 1986..1998, freeze, forecast 1999..2018. This is the live situation (parameters eight
  or more years old) made harsher, and it is the protocol the gates and the variance-form choice use.
- Origins: every 5th session for every underlying with DEV history, with the whole window e+1..e+21 inside DEV; both
  engines; N = 4,000. If the run takes more than 4 hours, every 10th session (declared fallback).
- Outcomes: the DEV synthetic funds (letf_data.load_synth with each pair's c; the same fill rules), restricted to
  windows with valid open, high and low; and, as a second source, actual fund bars 2006-2018 where funds existed (SSO,
  QLD, UPRO, TQQQ, SOXL, ...; load_bars with end <= 2018-12-31). DEV wipe-outs (six synthetic single-stock 2x) are kept.
- Scores, per engine and as paired differences: three-way log score (floor 1e-4) and Brier of the exit category;
  pinball loss of the five quantiles; reliability (deciles of p_tp and p_stop, logistic recalibration slope and
  intercept); calibration in the large; coverage of each quantile and of the 25-75 and 5-95 intervals.
- Uncertainty: per-origin-date means, moving-block bootstrap over origin dates (blocks of 13 origins, 2,000 resamples,
  seeds default_rng([20261211, yyyymmdd]) as PREREG_P), and the cluster statistic of section 8.4 computed on DEV
  selloff clusters (a DEV preview of the promotion rule).
- Regimes, all reported: calm, middle and volatile by the origin's VIX close against the DEV terciles 1990-2018 (14.79
  and 20.74; theory_letf_s9); the underlying's own 21-session realized-volatility terciles (theory_letf_s9 cuts); DEV
  selloff clusters; group; L; H; earnings inside the window or not.
- Drift diagnostic: per group, the constant μ that would zero the hold rows' mean log-return error (reported only).

### 7.4 DEV ablations (diagnostic, protocol B)

Model without earnings jumps; with Gaussian shocks; with κ ≡ 1; with the alternative variance form (this one decides
1.3); comparator with λ = 0.97. Reported side by side; none of them is a comparator live. Every evaluation is a line in
research/fy/results/trials.jsonl.

### 7.5 Gates (all must pass; set before any DEV result is seen)

| Gate | Condition (protocol B, model unless stated) |
|---|---|
| G0 | every synthetic test of 7.1 passes |
| G1 shape | reliability slope of p_tp and of p_stop in [0.8, 1.25]; coverage of the 25-75 interval of R in [45%, 55%] and of the 5-95 interval in [86%, 94%], overall and at each H |
| G2 against the comparator | mean primary score difference (section 8.1, model minus comparator) not significantly negative: block-bootstrap t > -2 |
| G3 run time | a full live run (about 260 funds, both engines, all outputs) finishes in 15 minutes on this machine |
| G4 reproducibility | two runs from one manifest give identical files |

Calibration in the large is reported, not gated: zero drift biases it in trending years in both engines (section 6),
and a gate on it would test the drift assumption rather than the model. If G2 fails, the model does not go live as
the model; the design returns to review, and no tuning happens without trial lines. After the gates pass, the
parameter file is written (1.10) and its sha256 is recorded before the first live row.

## 8. Scoring and promotion

### 8.1 What is scored

- Primary: the exit category (TP, STOP, NONE) of barrier rows: three-way on the 24 two-barrier rows, two-way on the 8
  take-profit-only and 6 stop-only rows. Log score with each probability floored at 1e-4 and the vector renormalized
  (the edge convention). For a row, d = log p_model(outcome) - log p_comp(outcome); positive means the model was
  better.
- Informative rows only: a row enters if the average of the two engines' forecast vectors puts at most 0.98 on any
  category. The rule uses forecasts only, both written before the outcome, so it selects nothing on outcomes.
- Representative funds only (4.3). Per run: d_run = the mean over pairs of each pair's mean d over its informative
  rows (equal weight per pair, both horizons pooled).
- Secondary (a Holm family of five, reported, never a promotion criterion): Brier of the exit category; pinball loss
  of the five quantiles at H = 5; at H = 21; Brier of the gap-through event (stop exit with overshoot >= 5 points);
  QLIKE of the held fund's realized variance over H against each engine's forecast. Also reported, descriptively:
  everything by group, L, H, regime, earnings inside the window; reliability tables; the am runs.

### 8.2 Resolving outcomes from actual fund bars

- Bars: the fund's official regular-session daily bars (consolidated open, high, low, close). Primary source Yahoo,
  downloaded by the data pipeline outside the blackout windows; check source Robinhood day bars (regular session) read
  from the transcript. A bar counts only once the session is final (livecal.final). If the sources disagree in a way
  that changes an outcome (their highs straddle the limit, or their closes straddle the stop), the primary source is
  used unless research/fy/results/letf_bar_issues.csv flags it, and the row is flagged `bar_conflict`.
- Entry: the official close of e. The take-profit and stop levels are entry x (1 + tp) and entry x (1 - sl).
- Rules: exactly section 2.2: open at or above the limit, the take-profit at the open; close at or below the stop, the
  stop at that close (ambiguous if the high also reached the limit); high at or above the limit, the take-profit at the
  limit; else the close of e+H.
- Corporate actions: prices are put on the entry's basis for splits (common for inverse funds; flag `split_in_window`)
  and for distributions (cash added back from the ex-date on: the forecast's fund path is a total-return path; flag
  `distribution_in_window` with its size; December is distribution season, so December runs carry a warning).
- Void (recorded, not scored): no final bar for 5 completed sessions after a session the row needs; the fund halted,
  liquidated, reverse-split without a ratio, or changed leverage or index inside the window; no official close on e.
- Rows written after 16:00 ET on e are `late` and never scored.
- Hygiene: fy_resolve.py reads only LIVE fund bars (after 2026-11-27), only for rows whose horizon has ended, logs
  every read to research/fy/results/live_resolution_reads.jsonl, and writes per-row outcomes (category, exit session,
  realized R, flags). The scorer reads them only to compute proper scores and calibration. No code aggregates realized
  returns by exit rule, fund or period: no hit rates by rule, no mean trade return, no equity curve.

### 8.3 Independent selloff episodes

- A selloff day is a session whose VIX close is at least 1.25 x the mean of the previous 50 closes; an episode starts
  on a selloff day more than 5 sessions after the previous selloff day (research/edge/scoreedge.selloff_days,
  unchanged). VIX closes at 4:15 pm, after the decision run; the run is chosen by a fact that is known before any
  outcome of its rows (outcomes start at the open of e+1).
- Clusters: an episode whose first day is more than 21 sessions after the first day of the current cluster starts a
  new cluster; otherwise it joins the current one and adds nothing. Consecutive clusters' scored windows therefore
  never overlap (H <= 21), which is what makes them independent for the test.
- A cluster's score d_c is the d_run of the decision run <e>_pm of its first selloff day, else <e>_am of the same day
  (same entry, less information); no other run is substituted. It counts once all that run's scored rows are resolved
  or void.
- Rate (DEV VIX 1990-2018, counted for this design): 87 episodes (3.0 a year), 74 clusters (2.6 a year). At that rate
  12 clusters take about 4.7 years of live runs; the 2022-26 rate was higher (23 episodes; edge PREREG_P section 10).
  The owner should expect promotion, if it comes, around 2029-2031.

### 8.4 The test statistic and the looks

```
n clusters with scores d_1 .. d_n;   t = mean(d) / (sd(d) / sqrt(n))
most influential cluster: i* = argmax |d_i - mean(d)| (as scoreedge.promotion);  t_loo = the same t without i*
promote at a look n in {12, 18, 24, 36, 48} if mean(d) > 0, t >= 2.5 and t_loo >= 2.5
harm stop: t <= -2.5 at any look marks the model failed (it keeps running only as a record)
```

The owner's rule is "at least 12 independent selloff episodes with |t| >= 2". Checking t >= 2 at every new cluster
would promote a useless model far too often. A synthetic simulation made for this design (no market data; 100,000
replications, seed 20261218; d iid with mean 0 under the null) of the rule "mean > 0, t >= c, t_loo >= c":

| Design | Normal d | t(3) d | Heteroscedastic d |
|---|---|---|---|
| one look at 12, c = 2 | 2.8% | 2.1% | 2.0% |
| a look at every cluster from 12 to 36, c = 2 | 8.5% | 6.7% | 6.6% |
| a look at every cluster from 12 to 48, c = 2 | 9.6% | 7.6% | 7.5% |
| looks at 12, 18, 24, 36, c = 2 | 5.8% | 4.5% | 4.5% |
| looks at 12, 18, 24, 36, 48, c = 2.5 | 2.7% | | |

The chosen design (five looks, c = 2.5) keeps the false-promotion rate at the level of a single look at 12 with c = 2.
Power when the true mean of d is half a standard deviation of d per cluster: 0.84 by 48 clusters with the chosen
design, against 0.37 for the single look at 12 with c = 2. The constant is at least the owner's 2, so the owner's
rule is met whenever this one is. The builder reproduces this table as a test.

Secondary, all days: the daily d_run series of the decision runs, mean and Newey-West t with 25 lags (the H = 21
windows overlap), reported weekly; never a promotion criterion.

### 8.5 Multiple testing

- One primary hypothesis (model better than comparator on the primary score, by clusters) under the sequential
  boundary above: no further correction.
- The five secondary scores: Holm within that family. Splits by group, regime, L and H: descriptive, no test.
- Model versions: one live version at a time. A version changed after live scores were seen is a new trial; its rows
  start a new clock; its boundary constant is recomputed by the same simulation for an overall one-sided 0.025 / k,
  with k the number of versions that have had live rows.
- Thesis-drift variants: their own family (each against v1), Holm across variants, their own clocks.
- What promotion allows: the model may then size trades; until then its numbers, including BE drifts and Kelly
  fractions, are context. Fear bands remain context either way.

## 9. Files and interfaces (proposed)

| File | Role |
|---|---|
| research/fy/code/fy_model.py | path model, comparator, simulator, exits, outputs, tilt, `kelly()`; pure functions, no I/O |
| research/fy/code/fy_fit.py | DEV fits through the guarded loaders; writes the parameter file and pools |
| research/fy/code/fy_earnings.py | DEV earnings dates (Yahoo history, heuristic, timing); the live snapshot collector (transcript) |
| research/fy/code/fy_state.py | the forecast-only state read (section 1.9) and its log |
| research/fy/code/fy_validate.py | section 7 (synthetic and DEV) |
| research/fy/code/fy_resolve.py | outcome resolution (section 8.2) and its log |
| research/fy/code/fy_score.py | proper scores, informative rows, clusters, the promotion statistic |
| research/fy/results/fy_forecast_params_v1.json, .sha256, fy_forecast_pools_v1.npz | the frozen parameters |
| research/fy/results/live_state_reads.jsonl, live_resolution_reads.jsonl | read logs |
| data/raw/fy_earnings_pit/ | live earnings snapshots of the fy runs |

The run manifest carries: run id and kind, written time, model and comparator versions, parameter sha256, cost and
universe sha256, code git sha, N, seeds, the state snapshot per underlying, the funds not modeled with reasons, and
warnings.

## 10. Open items for the reviewers, and known limits

1. Outcome reads (rule 1). Scoring live forecasts needs live outcomes of exit rules; section 8.2 confines them to a
   declared resolver whose outputs only proper-score code reads. The orchestrator should confirm this reading of rule
   (1), and whether the outcome file should stay unopened by people and agents until FINALISTS.json exists.
2. Costs (rule 2). c for 98 pairs rests on post-2018 fund data. Default: use the table, shared by both engines. Fallback:
   prospectus expense ratio plus the DEV cell's median spread, carried as a sensitivity column.
3. DEV earnings dates rest on Yahoo's history from 2002 and a heuristic before; EDGAR times need an owner-approved
   contact User-Agent kept out of the repo.
4. The promotion constant 2.5 at five fixed looks is stricter than the owner's 2 at a single look; the owner may keep
   2.0 only with a single pre-declared look.
5. The component variance form (1.3) is the default; the DEV rule in 1.3 can overturn it before the freeze.
6. Not modeled in either engine: fund tracking noise, premiums and discounts, cost changes, swap resets, index
   switches; shocks beyond the DEV pool's extremes; intraday stops (the owner's stop is on the close).
7. Storage of about 1.5 MB (gzipped) per run for the full grid (4.3).
8. Promotion is years away by construction (8.3): selloff clusters are rare, and that is the point of the rule.
