# LIVE_LETF: the daily leveraged-fund forecast runs (binding specification `letf-live-1.0`)

Status: binding for the build. Written 2026-12-18 (Friday, before the open) by the judge of the three designs in
research/fy/live_design/: D1_forecaster.md (the model), D2_decision.md (the rows for the 3:25pm decision) and
D3_operations.md (operations and hygiene). Where this file differs from them, this file wins; where it is silent, the
design named in section 1 for that topic applies. Nothing in this file has been built, fitted or run on market data.
It changes only by a dated amendment line in section 21.

Research only. No run, test or tool described here places, changes, reviews or cancels an order, or calls any
Robinhood order, review or approval tool. No option data of any kind is read. VIX, VIX3M and VXN label regimes and date
selloff episodes; they are never a model input. The repository is public: no file written by these runs holds personal
data, account numbers, balances, names or session identifiers.

---

## 0. What the runs are for

The owner trades daily-reset leveraged funds (index and sector 2x/3x, inverse, 2x single-stock on AI names) with a
policy F + y: F = buy or not, which fund and how much; y = a GTC take-profit at +x% after buying, with a stop judged on
the close and a maximum hold. The decision is made at 3:25pm ET and filled at about the 3:55pm close; the objective is
long-run log growth. Each session two runs write, for every tradable fund, the probability that the take-profit fills
first, that the close stop comes first, or that neither does, with the expected log return over cash, quantiles, gap
risk and carry arithmetic, from the model (`_m`) next to a comparator (`_c`). The forecasts are logged before their
outcomes, scored with a proper scoring rule against the comparator, and the model may size trades only after it beats
the comparator over at least 12 independent selloff episodes with t >= 2 (section 11 makes this stricter, not looser).
Until then every number is context, and the files say so.

---

## 1. Decisions and conflict resolutions

| # | Topic | D1 | D2 | D3 | Decision | Why |
|---|---|---|---|---|---|---|
| 1 | Code location | research/fy/code/fy_*.py | research/fy/live/ | research/fy/live/ | research/fy/code/: model modules `fy_*` (part A), runner modules `fyl_*` (part B); tests in research/fy/code/tests/ | The task fixes the folder. The prefix keeps D3's one-rule import graph (section 12.4) |
| 2 | Universe | all ~260 modeled funds | weekly point-in-time capacity rule, 129 funds incl. 6 cross-asset | D2's | D2's rule, cross-asset funds cut: preview 123 funds in 92 pairs | Forecast what the owner can trade at size; Treasury and gold funds are outside the owner's groups |
| 3 | Run times | | am 06:40 disk only, Yahoo 18:10 and 05:35; pm 14:53 | am 07:31 with its own refresh and RH calls; pm 14:53 | D3 | No collision with model 1's 06:12 turn or its retry; no evening run on unsettled bars; refresh, resolution and scoring in one place |
| 4 | Scored run | pm, else am | pm, am fallback | | pm is the record; the same session's am is the fallback; am otherwise diagnostic | One record per decision, fixed in advance |
| 5 | Variance form | component GJR, alternative chosen on DEV | | | Component GJR only; the alternative is not built | One code path, no DEV selection step; the level stays a filtered state, the suspected cause of the edge K1 loss |
| 6 | DEV earnings dates | Yahoo history 2002+ and a pre-2002 volume heuristic | | | Yahoo history 2002-2018 only; single-stock fits start 2002-01-02; name-years without dates are masked | Removes an error-prone heuristic; 17 years of pooled single-stock data suffice |
| 7 | Live earnings dates | 2 calls of 31 days, own folder | 3 calls at the pm; estimate rule (last report + 91 days) | 3 calls at the am | D3; estimate rule cut (flag `earn_unknown` instead); a weekly Yahoo earnings history for the filter's past reaction days (new, section 13.6) | Neither design said where the live filter's past reaction days come from |
| 8 | Comparator | EWMA 0.94 lognormal, shared plumbing | C0: 63-session realized vol, continuous path; C1 = C0 + view drift | | `fy-cmp-1.0`: driftless lognormal at the trailing 63-session realized vol (D2) with D1's shared plumbing (gap share, plain bridge, half days, mapping, costs, fills, earnings cut). C1 cut | The 63-session lognormal is the edge's B1, which beat the GJR-FHS K1 (t -2.88): the bar that was actually not cleared. Shared plumbing means a win cannot come from plumbing |
| 9 | Exit grid | 40 exits, H 5/21 | 60 specs, holds up to 63, plus X1_thru | | 54 exits: tp {none,5,10,20,30,50}% x close stop {none,15,25}% x hold {5,10,30}, earnings cut for single-stock underlyings; plus `tp20_s15_h30_thru` | Centered on the owner's bracket X1 (+20%, -15% on the close, 30 sessions, cut before earnings); 63 sessions stays a DEV study horizon |
| 10 | Scored set S | 32 barrier rows x 200 representative funds | X1 x pair leaders | S declared in the parameter file | S = {tp10, tp20, tp30} x stop 15 x hold 30 x cut, pair leaders of broad, sector, single, inverse | The owner's bracket family with y varied; 3 rows a pair; under D3's 2,000-row budget |
| 11 | Pair representative | frozen at the first live run by dollar volume | weekly pair leader by capacity | | D2 | Set before any run of the week; no amendments needed when a fund closes |
| 12 | Barrier prices | total return (engine) | raw split-adjusted prices | | Total return in forecasts and resolution; a distribution inside the window is flagged, not modeled | Forecast and outcome must describe the same event; distribution dates and amounts are not reliable enough to forecast |
| 13 | State lookback | 1,260 / 252 | 300 | per-purpose caps | D3's caps; 1,260 sessions for the underlying (the filter), 63 for funds, 60 for VIX, 10 for rates | D2's 300 would cut the filter's start |
| 14 | Raw save location | data/raw/fy_earnings_pit | data/raw/robinhood/fy | data/raw/letf/live | D3 | One tree, git-ignored |
| 15 | Quote batches | | 20 | 75 | 75, falling back to 20 after a rejected call | The quote block holds every field the pm needs |
| 16 | Resolution source | Yahoo primary | | RH settled bars primary, Yahoo after 2 final sessions | D3 | The broker's tape; Yahoo had two unexplained level shifts this month |
| 17 | Outcome store | category and realized return | | closed store with realized return | Category, exit session and flags only: no returns, no price levels | Both scores need only the category; rule (1) |
| 18 | Cluster window | 21 sessions | asks | the longest scored hold | 30 sessions | Scored windows of different clusters never overlap |
| 19 | Promotion test | looks 12/18/24/36/48 clusters, t and t_loo >= 2.5 | 12 episodes, t >= 2 | counts only between looks | D1's looks and constant, D3's silence between looks | Meets the owner's rule (>= 12, t >= 2) while holding false promotion near 2.7% over five looks |
| 20 | Running statistics | weekly Newey-West t | | none before a look | D3 | Model 1's never-aggregate discipline |
| 21 | Secondary scores | Holm family of five | Brier, squared error of e_xlr | | Brier only, per run, never tested | Nothing else needs realized returns |
| 22 | Drift, break-even, Kelly | mu = 0; BE by Esscher tilt; kelly() | closed-form be_mu against a stated view (beta x 5%) | | mu = 0 in both engines; closed-form be_mu at the model's and the comparator's sigma; view, C1, tilt and Kelly cut | No sizing before promotion; the closed form answers "what drift must a view beat" |
| 23 | Market header | | model 1 fields, SPY/QQQ block, intraday VIX3M/VXN from Yahoo | intraday VIX3M/VXN from Yahoo | VIX (RH intraday at the pm), its 50-session ratio and selloff state, VIX3M and VXN previous closes, rf | The pm makes no Yahoo call except fallback prices; model 1's file is not read |
| 24 | letf_data.YAHOO_BLACKOUT | | | reduce it | Unchanged in v1; fyl_yahoo enforces model 1's windows itself | No shared constant edited by two builders; the pm has no planned Yahoo call |
| 25 | Ledger | one line per file | | one line per run, hash-chained | D3 | |
| 26 | Score files | outputs/fy/scores/ | | letf_scores.csv, promotion.json | D3 | The task's names |
| 27 | Half days | DEV pooled variance ratio | | | Declared, not fitted: the intraday part of a half day's variance x 3.5/6.5, both engines | No DEV half-day calendar needed; plumbing is shared |
| 28 | DEV validation | protocols A (walk-forward) and B (frozen 1998) | | | One split: fit through 2006-12-29, evaluate 2007-2018 | Single-stock earnings dates start 2002; every evaluation year has valid index opens; includes 2008, 2011, 2015-16 and 2018 |
| 29 | Gates | G0-G4, run time 15 min | | forecast step 6 min | G0-G5 of section 17, G3 at 6 minutes | The pm's slack |
| 30 | Fundamentals call | | pm | am | weekly only (fund assets for capacity) | No daily distribution fields in v1 |
| 31 | Seeds | per underlying | per run and ticker | | D1 | Funds on one underlying must share draws |
| 32 | Fund cost c | letf_costs.csv, open item | | | letf_costs.csv `cost`, a declared data-set input, with `cost_basis` on every row; open item O2 | Shared by both engines and by the engine of the frozen rules |
| 33 | Watchdog | | | recommended | optional | Not needed for a correct record |
| 34 | Weekly build time | | Saturday 10:00 | Saturday 12:41 | 12:41 | Off the hour |

---

## 2. Cut from v1

Not built, not run, not in any file: cross-asset funds (Treasury and gold) and their fits; the alternative variance
form and its DEV choice; DEV ablations; the pre-2002 earnings heuristic; walk-forward validation (protocol A); actual
fund bars as a second DEV outcome source; Esscher tilting, break-even drift by tilt, the Kelly function and Kelly
tables; C1 and every stated-view column (`view_mu`, `view_margin`, `g_view_hold`, `beta_dev`, `view_src`,
config/fy_views.json); D1's simulated drag decomposition table; distribution forecasting (`exdiv_next`, `exdiv_pct`,
the daily fundamentals call, raw-price barriers); `events_hold` and the macro calendar; model 1's header fields;
SPY/QQQ trend block; intraday VIX3M and VXN; the weekly full Yahoo download; 63-session holds; D2's earnings estimate
rule; Newey-West or any running statistic; the Holm family of secondary scores; per-rule logs (until a rule exists);
thesis-drift variants (later, on their own clocks, as D1 section 6 says). A v1.x amendment may restore any of them.

---

## 3. Hygiene (binding)

- H1. No code computes, writes or messages the performance of any trading rule or of holding any fund over any period
  after 2018: no realized trade return, hit rate, P&L, equity curve, Sharpe ratio or growth. The resolver stores exit
  categories only (section 10); the scorer writes proper scores only (section 11).
- H2. Every model parameter is fitted on DEV (1986-01-02..2018-12-31) through the guarded loaders of letf_data.py.
  Declared exceptions: (a) rule (2)'s own: an underlying without enough DEV history starts its variance filter from a
  trailing window and takes every other parameter from its group's pooled DEV fit (section 6.6); (b) the fund cost c
  from letf_costs.csv, a data-set input that rests partly on post-2018 fund data for most pairs (open item O2);
  (c) declared, unfitted plumbing constants: the half-day intraday ratio 3.5/6.5, the comparator's 63-session window,
  10 bp per side, the probability floor 1e-4.
- H3. Exactly two modules read post-2018 market data: research/fy/code/fyl_state.py (the forecast-only state read,
  section 12) and research/fy/code/fyl_resolve.py (the outcome read, section 10). Both read raw files and saved
  Robinhood results directly, never through guarded loaders, and log every read before using it.
- H4. guard.check_window keeps its signature and meaning. No fy code calls a guarded loader with a date after
  2018-12-31, passes `live_forward=True`, or creates research/fy/results/FINALISTS.json.
- H5. Every forecast is sealed and pushed before its outcome window opens (section 5.4).
- H6. No Yahoo request in 06:00-07:20 or 16:40-17:50 ET (model 1's windows, widened as D3 did).
- H7. Robinhood: only the seven read tools of section 13.2. Python for tests: .venv/bin/python (nothing installed into
  it); for runs and fits: /home/user/.venv-edge/bin/python -I.
- H8. No running statistic of live scores before a look (section 11.5).
- H9. Every design-time or run-time read of post-2018 data appends a line to research/fy/results/live_state_reads.jsonl
  (or, for outcomes, live_resolution_reads.jsonl).

---

## 4. The universe

### 4.1 The rule (D2 section 1.1, cross-asset cut)

Built every Saturday at 12:41 ET (`fyl_ctl.py weekly`) from data through Friday's close and fixed for the trading week
that follows. A fund is in when all hold:

1. Current: `status` is `trading` in research/fy/results/letf_universe.csv (committed; the orchestrator edits a status
   when a liquidation is announced). `closing` and `closed` funds are out.
2. Modeled: daily reset with an `underlying_key`; its data-set group is a_broad, a_broad_other, b_sector or c_single
   (d_gold and d_treasury are out in v1, reason `cross_asset_v1`); the underlying's live proxy (4.3) has bars.
3. Seasoned: at least 60 sessions of the fund's own bars.
4. Capacity: `capacity_usd = min(0.01 x ADV60, 0.005 x assets) >= 35,000`, where ADV60 is the median of close x volume
   over the fund's last 60 sessions through Friday, and assets is Robinhood's `market_cap` from the weekly fundamentals
   call, else `current_aum_usd` of letf_universe.csv (`aum_src`; `aum_stale` when the figure is more than 10 sessions
   old).
5. Price: Friday's close >= $3.

Exclusions at once, in any run: three consecutive sessions without a bar from either source (`halted`; out until the
next build); in the pm, a fund without a regular-session quote gets no row (listed in the manifest). No hysteresis.
`near_floor` marks capacity under $50,000; `low_price` marks a close under $5 (a tick of 20 bps or more).

Preview on data through 2026-12-17 (D2 section 1.4, minus 6 cross-asset funds): 123 funds in 92 pairs, broad 12 funds /
9 pairs, sector 18/18, single 59/37, inverse 34/28; the networking/optics leg has 7 funds in 6 pairs (LITX, COHX,
AAOX, MVLL, MRVU, CRDU, LABX). The live count is whatever the weekly build gives.

### 4.2 Groups and tags

| Field | Rule |
|---|---|
| `group` | broad (a_broad, a_broad_other; L > 0), sector (b_sector; L > 0), single (c_single; L > 0), inverse (any of those; L < 0) |
| `subgroup` | inverse_broad, inverse_sector, inverse_single; blank otherwise |
| `model_group` | the underlying's group for the model: broad, sector or single (an inverse fund takes its underlying's) |
| `pair_id` | `<underlying_key>_L<signed L>`, e.g. `SOX_L+3`, `NVDA_L-2` |
| `pair_rank` | 1 for the pair's fund with the largest capacity_usd; ties: lower expense ratio, then ticker |
| `ai_tag` | single and inverse_single: the underlying's segment in src/fearsignal/universe.py; index funds: `idx_semis` (SOX, DJSEMI, SMH), `idx_ai_heavy` (NDX, FANG, TECH, NDXMEGA, MAG7, COMM, INTERNET, CLOUD, ROBO); blank otherwise |
| `ai_leg` | the leg in research/fy/results/thesis_flows_members.csv, blank if unmapped |
| `netoptics` | 1 when ai_tag is networking_optics or ai_leg is networking_switch, networking_silicon, optics, optics_coherent_dci or fiber_connectivity |
| `etn` | 1 when the fund name contains "ETN" or the issuer is MicroSectors (BMO) |

### 4.3 The live proxy of an underlying

Single stocks: the stock. Index keys: SPX SPY, NDX QQQ, DJI DIA, RUT IWM, SPXHB SPHB, SOX and DJSEMI SOXX, TECH XLK, FANG
FNGS, ENERGY XLE, FIN XLF, HEALTH XLV, REIT IYR, UTIL XLU, XBI XBI, HOME ITB, REGBANK KRE, AERO ITA, OGEP XOP, GDM GDX,
GDXJ GDXJ; any other key: the first token of `underlying_proxy` in letf_universe.csv. The weekly snapshot records it
as `u_proxy`. The live state uses the proxy's total-return chain; the DEV fit used letf_data.underlying_frame (index
total return or the ETF's). The basis difference (an ETF's fee and tracking) is declared and ignored.

### 4.4 Outputs of the weekly build

outputs/fy/universe/`<monday>`.csv (one row per candidate fund, pass or fail; columns in section 9.8) and
`<monday>`.json (counts by group, entries and exits against the previous week, near misses, input sha256).
`<monday>` is the date of the Monday after the build.

---

## 5. The runs

### 5.1 Two runs per session, one event

Both runs of session T forecast the same event: a position bought at T's official close, with its take-profit and
stop set from that close, held for at most the exit's hold counted in sessions after T. Run ids: `<T>_am`, `<T>_pm`;
a rerun is `<T>_<kind>_r<n>`.

| Run | Starts (America/New_York) | Information | Robinhood | Yahoo |
|---|---|---|---|---|
| am | 07:31 every weekday (`31 7 * * 1-5`) | state through T-1's close | historicals, VIX day bars, earnings calendar | incremental refresh (after 07:20) |
| pm | 14:53 every weekday (`53 14 * * 1-5`); on half days a one-shot at 11:53 | the am state plus quotes read at about 14:55 | equity quotes, index quotes | none (fallback prices only) |
| weekly | Saturday 12:41 (`41 12 * * 6`) | | fundamentals, get_indexes | incremental refresh of candidates, earnings history |
| watchdog (optional) | 15:12 weekdays, fresh session | git only | none | none |

All runs fire into model 1's persistent scheduled session, whose turns are serialized (D3 section 5.1), so no fy run
overlaps model 1's git, Yahoo or Robinhood use. That session stays free of long work 07:25-08:20 and 14:40-15:20 ET on
sessions (11:40-12:20 on half days). Every command starts with livecal.is_session(T); a non-session is a quiet stop.

### 5.2 Deadlines

pm times are offsets from livecal.close_utc(T), never clock constants. am times are fixed clock times.

| | Regular day | Half day (close 13:00) |
|---|---|---|
| am: start / land target / no start after / no new phase after (except seal, publish, message) / nothing written after | 07:31 / 08:15 / 08:20 / 08:25 / 09:25 | the same |
| pm: start (close - 67 min) | 14:53 | 11:53 |
| pm: land target (close - 45 min) | 15:15 | 12:15 |
| owner's decision (close - 35 min) | 15:25 | 12:25 |
| pm: no start after (close - 25 min) | 15:35 | 12:35 |
| pm: nothing written at or after (close - 10 min) | 15:50 | 12:50 |

The am's resolve and score phase runs after its forecasts are sealed and published; it does not start after 08:25 and
is then left to the next am (or `fyl_ctl.py score` by hand), since nothing in it is time-critical.

### 5.3 Which run is the record

- The record for entry session T is `<T>_pm` (its latest rerun sealed before the deadline) when it was sealed before the
  pm's nothing-written deadline and pushed before close_utc(T).
- Otherwise the record is `<T>_am`, flagged `fallback_am`, when it was sealed before 09:25 and pushed before
  open_utc(T).
- Otherwise T has no record. A selloff cluster whose first day has no record is void and does not count.
- The am run is otherwise a diagnostic: logged and scored like the pm, never pooled with it, never used for promotion.
- Run-level timing labels (manifest, ledger, scores): `late` (pm sealed after the land target), `after_decision` (after
  15:25). Both remain the record if the rule above holds.

### 5.4 Logged before the outcome

The outcome window of a row opens at T's close (the entry); the am's information cutoff is T-1's close and its file
must exist before T's open. Proof: the ledger line (sealed_utc, file sha256, hash chain), the push time recorded in
ops_log.csv, and the sha256 prefix in the message.

---

## 6. The model `fy-fc-1.0`

D1 sections 1-2 apply with the changes stated here. Everything in this section is part A.

### 6.1 Notation

```
e           the entry session (the run's T); the trade is bought at e's official close
k           session offset: k = 0 is e, k = 1..30 the holding sessions
S_t         the underlying's total-return close
G_t         log(O_t / S_{t-1}), the overnight gap;   R_t = log(S_t / S_{t-1});   I_t = R_t - G_t
rf_t        T-bill rate, decimal per year;   d_t = calendar days from t to the next session / 360 (forward accrual,
            letf_data.ACCRUAL_TIMING = "fwd": a Friday carries 3)
delta       1/252;   mu = the underlying's annualized excess drift (0 in v1)
```

### 6.2 Mean

```
R_t = m_t + eps_t,   eps_t = sigma_t z_t,   m_t = log(1 + rf_t d_t) + mu delta - K(sigma_t)
K(s) = log E[exp(s Z)] under the shock law in use, Z = zg + zc of the pair drawn
```

So E[1 + r_t] = (1 + rf_t d_t) exp(mu delta) exactly for any shock law; with mu = 0 a fund's expected session return is
(rf_t - c) d_t. K is tabulated per pool (normal sessions, half-day sessions, the earnings pool) at load time on 4,000
log-spaced points of s in [1e-4, 1.0] and interpolated linearly in log s (tabulation error <= 1e-9, tested). The
comparator's K is s^2/2.

### 6.3 Variance: GJR with an integrated slow component (D1 1.3, the only form)

```
normal session t:
  q_{t+1} = (1 - phi) q_t + phi eps_t^2
  h_{t+1} = (1 - alpha - gamma pi - beta) q_{t+1} + alpha eps_t^2 + gamma 1{eps_t < 0} eps_t^2 + beta h_t
reaction session t (single stocks): eps_t^2 -> h_t and 1{eps_t < 0} eps_t^2 -> pi h_t in both lines; the session is
  left out of the likelihood and of the pools
sigma_t = sqrt(h_t);  pi = E[z^2 1{z < 0}] over the group pool;  alpha, beta, gamma >= 0;
rho = alpha + gamma pi + beta <= 0.995;  phi in [0.002, 0.05]
```

### 6.4 Shocks: filtered historical simulation of (gap, session) pairs (D1 1.4)

- Pool element: a DEV normal session s with a valid open: (zg, zc) = (G_s, I_s - m_s) / sigma_s with sigma_s from the
  final DEV filter. Each component is centred on its pool mean, then both are scaled by one factor so that
  E[(zg + zc)^2] = 1. v_g = E[zg^2], v_c = E[zc^2].
- A simulated normal session draws one pair: G = sigma zg, I = m + sigma zc, R = G + I.
- Pools: one per model group and one per underlying with at least 1,000 valid DEV pair days in its fit window; the
  underlying draws from its own pool with w = 0.7, else (w = 0) from its group pool. A pool keeps at most 20,000
  elements, subsampled without replacement by default_rng([20261218, crc32(pool_id)]).
- Valid opens: D1 1.4's list (index opens invalid through 1999 ^NDX, 2004 ^SOX, 2005 ^GSPC, 2006 ^RUT, 2011 ^MID
  unless the 1x ETF's ratios exist; a name-year with more than 20% of opens equal to the previous close is dropped;
  reaction sessions and the session after a split are never pool elements).
- Half days (livecal.is_half_day): the session part is scaled, zc -> sqrt(3.5/6.5) zc, and the half-day K table is
  used. DEV validation treats every DEV session as a full day (declared).

### 6.5 Earnings reaction sessions (single stocks only; D1 1.5, simplified)

```
sigma^E_t = k (sqrt(q_t))^alphaE;   (wg, wc) drawn from the pooled DEV earnings pool;
G_t = sigma^E_t wg,   I_t = m^E_t + sigma^E_t wc,   m^E_t uses the earnings pool's K;   the variance update is neutral
```

- Fit, pooled over the single group on DEV reactions 2002-01-02..2018-12-31: Gaussian QML of (k, alphaE), minimizing
  Sum_j [log sigma_j^2 + eps_j^2 / sigma_j^2] with s_j = sqrt(q) of the name's filter through the previous close.
  The earnings pool is (G_j, I_j - m_j) / sigma_hat_j, centred and scaled as in 6.4, with its own v_c^E.
- Reaction sessions of a report on session s: timing am (stamp before 09:30 ET) -> s; pm (stamp at or after 16:00
  ET) -> s+1; any other stamp or unknown -> both s and s+1 are candidates. In fits and in the live filter both
  candidates are treated as reaction sessions (variance-neutral, out of the likelihood and pools). For a future report
  the jump is simulated on the earliest candidate at or after e+1, and the earnings cut (section 8.2) uses the same
  session. One function, `fy_model.reaction_sessions`, implements this for DEV and live.
- DEV dates: research/fy/results/fy_earnings_dev.csv, written by fy_earnings_dev.py from yfinance
  `get_earnings_dates` histories, dates on or before 2018-12-31 only (every later row and every EPS field is dropped
  before writing). A single-stock name-year 2002-2018 with fewer than 4 dated reports (fewer than its traded quarters
  in the first and last year) is masked: out of the likelihood, the pools and the earnings fit.
- The bridge on a reaction session uses the group's (kappa0, kappa1) with v_c^E (no separate earnings kappa).
- Index and sector underlyings have no earnings layer.

### 6.6 Groups, the peer rule and the trailing-volatility exception (D1 1.6, three groups)

| model_group | Data-set groups | Fit window |
|---|---|---|
| broad | a_broad, a_broad_other | each underlying's first DEV session .. 2018-12-31 |
| sector | b_sector (gold miners included) | the same |
| single | c_single | 2002-01-02 .. 2018-12-31 (the earnings dates' span) |

- Enough DEV history = at least 1,000 sessions with a valid close inside the fit window. Such an underlying uses its
  group's dynamics, its own pool with w = 0.7 when it has 1,000 valid pair days, and enters the group's fits.
  `params_src` = `dev_own`.
- Peer rule (rule (2)'s exception) for every other underlying, including any listed after the freeze: the group's
  dynamics, the group pool only, the pooled earnings layer, the group's bridge constants. `params_src` =
  `dev_peers+trailing_vol`, row flag `params_peers`.
- Filter start. Enough history: q_0 = h_0 = the mean square of the first 60 normal returns of the state window.
  Peer rule: q_0 = h_0 = the mean square of the demeaned normal returns over the last min(n, 252) sessions of the
  window (n >= 60), then the filter runs from the window's first session. Fewer than 60 sessions: no forecast
  (`no_forecast:too_new`); fewer than 500: flag `short_history`.

### 6.7 From the underlying to the fund (D1 1.7 = letf_engine.fund_path = letf_data.synth_path)

```
k_t = ((L - 1) rf + c) d_t
close   F_t   = F_{t-1} max(0, 1 + L r_t - k_t)
open    F^O_t = F_{t-1} max(0, 1 + L (O_t - 1) - k_t)
high    F^H_t = F_{t-1} (1 + L (X+_t - 1) - k_t),        X+ = Hi_t for L > 0, Lo_t for L < 0
low     F^L_t = F_{t-1} max(0, 1 + L (X-_t - 1) - k_t),  X- = Lo_t for L > 0, Hi_t for L < 0
zero floor: once 1 + L r_t - k_t <= 0 the fund is 0 for good;   intraday ruin when 1 + L (X-_t - 1) - k_t <= 0
```

F_e = 1 at the entry close. rf is held at the latest rate over the hold. c is the pair's `cost` from
research/fy/results/letf_costs.csv (key `<underlying>_L<signed L>`), identical in both engines. Transaction cost: 10 bp
per side, R = F_exit (1 - 0.001) / (1 + 0.001) - 1. Not modeled in either engine: tracking noise, premiums and
discounts, cost changes, swap resets, index changes, distributions (section 10.3).

### 6.8 One session: order, touches and fills (D1 section 2 = letf_engine._find_exit)

Thresholds on the underlying's log price relative to its previous close, for take-profit level P_TP = 1 + tp and stop
level P_SL = 1 - stop (fund values, entry = 1):

```
L > 0: fund high >= P_TP  <=>  log Hi_t >= b_t := log(1 + (P_TP / F_{t-1} - 1 + k_t) / L)
L < 0: fund high >= P_TP  <=>  log Lo_t <= b_t (same formula; dividing by L < 0 flips the inequality)
       a non-positive bracket makes the touch impossible
stop:  fund close <= P_SL  <=>  1 + L r_t - k_t <= P_SL / F_{t-1}
gap:   fund open >= P_TP   <=>  1 + L (O_t - 1) - k_t >= P_TP / F_{t-1}
```

Order within a session, identical in the simulator, the DEV calibration and the live resolver:
1. open at or above the limit: TP, filled at the open (`tp_gap`);
2. ruin (zero floor or intraday ruin): exit at 0; `ambiguous` if the take-profit was also touched;
3. close at or below the stop: STOP, sold at that close; if the take-profit was touched in the same session the stop
   still wins and the session is `ambiguous`;
4. touch: TP at the limit;
5. the last session of `hold_eff`: TIME at that close.

Touch probability given the session's open g = G_t and close x = G_t + I_t (log, relative to the previous close):

```
P(max >= b | g, x) = 1 if b <= max(g, x), else exp(-2 (b - g)(b - x) / s_t^2)
P(min <= b | g, x) = 1 if b >= min(g, x), else exp(-2 (g - b)(x - b) / s_t^2)
model:       s_t^2 = sigma_t^2 v_c kappa(u_t),  kappa(u) = kappa0 + kappa1 u^2,  u_t = |zc| / sqrt(v_c)   (x 3.5/6.5 on half days)
comparator:  s_t^2 = sigma_C^2 (1 - phi_g)                                                         (x 3.5/6.5 on half days)
```

One uniform U per path and session decides every take-profit touch of every fund on the underlying
(touched(b) = U < P), so touches are coherent across levels; an independent uniform V decides intraday ruin against
the other extreme. Long funds use the maximum, inverse funds the minimum.

### 6.9 One run

For each underlying and engine:
- am: simulate session e in full (it moves only the variance state; a reaction session e is variance-neutral), then
  sessions 1..30.
- pm: update the state deterministically with the observed partial return of e (`partial`, log), variance-neutral when
  e is a reaction session, then simulate sessions 1..30. The comparator's pm volatility is
  sqrt((ss62 + partial^2) / 63).
- Map every fund on the underlying with the same draws; apply every exit.
- N = 20,000 paths per engine and underlying (10,000 under the degrade ladder, section 15); Monte Carlo standard error
  of any probability <= 0.0036 at 20,000.
- Seeds: `numpy.random.default_rng([20261218, yyyymmdd(e), crc32(underlying_key), engine_id, kind_id])`, engine_id
  m = 1, c = 2; kind_id am = 1, pm = 2, dev = 3. Results do not depend on the worker count or on chunking.
- An underlying that raises returns rows with empty forecasts and `no_forecast:<exception class>`; the run goes on.

### 6.10 Outputs (per fund, exit and engine; expectations are means over the N paths; mu = 0)

| Output | Definition | Unit |
|---|---|---|
| hold_eff | the exit's effective maximum hold: max_hold, or for `pre` exits on a single-stock underlying min(max_hold, react_k - 1) where react_k is the offset of the next reaction session; 0 = blocked (`earn_block`, forecasts empty) | sessions |
| p_tp | P(TP): filled at the open above the limit or at the limit | probability |
| p_stop | P(STOP): close stop, or ruin when the exit has a stop | probability |
| p_time | 1 - p_tp - p_stop: exit at the close of session hold_eff (the earnings cut included; ruin when the exit has no stop) | probability |
| e_hold | E[exit offset] | sessions |
| e_ret | E[R], R net of 10 bp per side | decimal |
| e_xlr | E[log max(1 + R, 1e-4) - Sum_{k=1..tau} log(1 + rf d_k)]: log return in excess of cash over the days held | log |
| r_q05, r_q25, r_q50, r_q75, r_q95 | quantiles of R (numpy "linear") | decimal |
| p_ruin | P(the fund reaches 0 within hold_eff) | probability |
| p_tp_gap | P(TP filled at the open, above the limit) | probability |
| p_ambig | P(take-profit touched and STOP taken in the same session) | probability |
| p_slip10 | P(STOP and R <= -(stop + 0.10)); empty without a stop | probability |
| e_overshoot | E[-stop - R given STOP]; empty without a stop or when p_stop = 0 | decimal |
| tau_tp, tau_stop | median exit offset given TP, given STOP; empty when the probability is 0 | sessions |
| sigma | sqrt(mean over paths and k = 1..hold_eff of v_k) x sqrt(252), v_k = h_k on normal sessions and (sigma^E_k)^2 on reaction sessions; the comparator's is sigma_C x sqrt(252) | decimal per year |
| be_mu_m, be_mu_c | (c + L^2 sigma^2 / 2) / L at sigma_m and at sigma_c: the underlying's annual excess drift at which holding the fund matches cash in log terms (negative for L < 0) | decimal per year |
| drag_vol_hold | (L^2 - L) sigma_m^2 / 2 x hold_eff / 252 | log |
| drag_carry_hold | ((L - 1) rf + c) x D, D = Sum_{k=1..hold_eff} d_k | log |
| drag_hold | drag_vol_hold + drag_carry_hold: the fund's shortfall against L x the underlying's log return over hold_eff | log |
| hurdle_u_hold | (drag_hold + rf D) / L: the underlying's log return over hold_eff at which the fund matches cash | log |
| tp_u_move, stop_u_move | exp((log(1 + tp) + drag(tau)) / L) - 1 at tau = round(tau_tp_m), and with log(1 - stop) at round(tau_stop_m); drag(tau) as drag_hold over tau sessions; costs ignored; indicative | decimal |

### 6.11 The DEV fit

All data through guarded loaders, end <= 2018-12-31: a new additive guarded loader
`letf_data.load_underlying(key, start=None, end=None, basis="tr", live_forward=False)` (underlying_frame sliced to the
window, then letf_data._guard_frame; no other change to letf_data.py), load_rates and load_vix.

1. Gaussian QML per model group, pooled over its names, each with its own (h, q) path; likelihood over each name's
   normal sessions after its first 250 (warm-up from q = h = mean square of its first 60 normal returns); sandwich
   standard errors clustered by name. Two passes: the first with pi = 1/2 and Gaussian K; the pool and pi of the first
   pass feed the second; the second pass's parameters and pools are frozen.
2. Pools (6.4), the earnings layer (6.5), pi.
3. Bridge constants per group: maximize the Bernoulli likelihood of exceedances at b_j = max(g, x) + j 0.25
   sigma_t sqrt(v_c), j = 1..8 (mirror for lows), on sessions with valid OHLC and the frozen filter's sigma_t. Highs and
   lows share (kappa0, kappa1) unless their separate fits differ by more than two standard errors in either constant
   (then split, declared in the file).
4. phi_g per group = v_g / (v_g + v_c) of the group pool (the comparator's gap share).
5. A group with fewer than 5,000 DEV name-days takes broad's dynamics (declared).
6. DEV-slice hash of every input file (D3 2.7): sha256 of a canonical CSV of (date, open, high, low, close, dividend,
   split) for rows on or before 2018-12-31, values rounded to 1e-10, next to the file's own sha256.
7. One trial line per fit in research/fy/results/trials.jsonl via letf_engine.register_trial.

Two fits are made with the same code: the calibration fit through 2006-12-29 (research/fy/results/fy_calib_params.json
and .npz) and, after the gates of section 17 pass, the final fit through 2018-12-31 (6.12).

### 6.12 The frozen parameter file and its hash

research/fy/results/fy_forecast_params_v1.json, the pools in fy_forecast_pools_v1.npz, the hash in
fy_forecast_params_v1.sha256. Written once, after the gates pass; never edited; a change is a new version, a new
trial line and a new promotion clock.

- Canonical form: `json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`
  encoded UTF-8; floats as Python's repr. The .sha256 file holds the hex digest and a newline. The JSON records the
  .npz's own sha256.
- `model_version` on rows = `fy-fc-1.0+p<first 8 hex>`; `param_hash` = the first 16 hex; manifests carry the full
  digest.
- Top-level keys (all required): `meta` (spec "letf-live-1.0", model "fy-fc-1.0", comparator "fy-cmp-1.0", fit
  windows, written_utc, code git sha, `synthetic`: false, input files with sha256 and DEV-slice sha256, data manifest
  sha256, letf_costs.csv and letf_universe.csv sha256); `groups` (per group: alpha, gamma, beta, phi, pi, rho,
  kappa0, kappa1 (and lows' if split), v_g, v_c, phi_g, n_names, n_name_days, loglik, se, pool id); `earnings` (k,
  alphaE, se, n_reactions, v_c_E, pool id, timing counts, masked name-years); `underlyings` (per key: model_group,
  dev_sessions, enough_history, w_own, own pool id or null); `costs` (per pair: c, cost_basis, and `c_dev` =
  expense ratio + the median (c_fit_dev - expense ratio) of the c_fit_dev pairs with the same signed L, the fallback
  of open item O2); `comparator` (window 63, annualization 252, half-day ratio 3.5/6.5); `exits` (the grid of section
  8, S, the headline id); `simulation` (n_live 20000, n_degrade 10000, n_dev 4000, seed rule, cost_side_bps 10,
  prob_floor 1e-4, informative_max 0.98); `state` (filter_window 1260, cmp_window 63, min_hist 60, short_hist 500,
  enough_dev 1000); `scoring` (primary "logscore3", secondary ["brier3"], selloff ratio 1.25 / base 50 / gap 5,
  merge_window 30, looks [12, 18, 24, 36, 48], c 2.5, harm -2.5); `timing` (seconds per underlying measured by G3);
  `calibration` (sha256 of fy_calib_v1.json and the gate results).

---

## 7. The comparator `fy-cmp-1.0`

```
sigma_C^2 = (1/63) Sum of the last 63 squared daily log total returns through e-1 (not demeaned; earnings days
            included); pm: (ss62 + partial^2) / 63; held flat over the hold
R_t = log(1 + rf_t d_t) - sigma_C^2 / 2 + sigma_C ( sqrt(phi_g) Zg_t + sqrt(1 - phi_g) Zc_t ),   Zg, Zc iid N(0, 1)
G_t = sigma_C sqrt(phi_g) Zg_t;   I_t = R_t - G_t;   bridge variance (1 - phi_g) sigma_C^2;   half days: the session
part x 3.5/6.5 (and the mean correction with it)
```

phi_g is the model group's DEV gap share (6.11 step 4). Everything else is the model's code: mapping, c, rf, calendar,
entry, the fill order and tie rule, the earnings cut (from the same reaction schedule; no jump), outputs. With fewer
than 63 sessions the window is all of them (at least 60). It has no fitted parameter of its own; phi_g and the
half-day ratio are shared plumbing. What a model win means: (a) the variance path (decay toward q, asymmetry), (b) the
shock shape (FHS tails, gap-session dependence), (c) scheduled earnings jumps (only in `_thru` rows) and (d) the
intraday range calibration kappa(u) together forecast the exit category better than the 63-session lognormal.

---

## 8. Exit grid and scored set

### 8.1 The grid (54 exits, plus one)

| Dimension | Levels |
|---|---|
| take-profit on the fund (GTC limit, regular session, from the open of e+1) | none, 0.05, 0.10, 0.20, 0.30, 0.50 |
| stop on the fund's close (sold at that close) | none, 0.15, 0.25 |
| maximum hold | 5, 10, 30 sessions |

- `exit_id` = `tp<T>_s<S>_h<H>` with T, S in whole percent or `none`, e.g. `tp20_s15_h30`, `tpnone_snone_h5`.
- `earn_cut` = `pre` for all 54: on a single-stock underlying (single and inverse_single funds) the hold ends at the
  close before the next reaction session; elsewhere it is a no-op.
- `tp20_s15_h30_thru`: the headline held through earnings (`earn_cut` = `thru`), single-stock underlyings only.
- The headline X1 (research/levered/docs/PREREG.md 7.2, the owner's bracket) is `tp20_s15_h30`, `headline` = 1.
- Rows per pm run: 54 per fund plus one `_thru` row per single and inverse_single fund, about 6,700 for 123 funds.

### 8.2 The earnings cut

From the reaction schedule of 6.5: react_k = the offset of the earliest reaction-session candidate at or after e+1
within 31 sessions (empty if none). `pre` exits: hold_eff = min(max_hold, react_k - 1); react_k = 1 blocks the trade
(`earn_block`). A report on e with timing pm or unknown gives react_k = 1. A reaction on e itself (`react_today`)
blocks nothing. No report found in the three calendar windows: no cut, flag `earn_unknown`.

### 8.3 The scored set S

S = {`tp10_s15_h30`, `tp20_s15_h30`, `tp30_s15_h30`}, on the pair leaders (`pair_rank` 1) of broad, sector, single and
inverse, in every sealed am and pm run. About 92 x 3 = 276 rows a run. S, the merge window (30, its longest hold) and
the scoring constants are part of the frozen parameter file.

---

## 9. Files and columns

### 9.1 Conventions

Probabilities are decimals in [0, 1]; returns and moves are decimals (0.20 = +20%); `log` columns are natural-log
returns; drift and volatility are decimals per year (volatility = sd of daily log returns x sqrt(252)); money in USD;
spreads and costs in basis points; dates are New York trading dates YYYY-MM-DD; timestamps are UTC ISO-8601 ending in
Z. Committed files round probabilities to 4 decimals and returns to 5 (the forecast log: 6 decimals after the floor).
Empty means not applicable or not available.

Committed per run, in outputs/fy/runs/: `<run_id>.csv` (wide), `<run_id>.grid.csv.gz` (pm only, at most 400 KB),
`<run_id>.run.json` (manifest), `<run_id>.msg.txt` (message). Appended, in outputs/fy/: letf_forecasts.csv,
letf_scores.csv, market_log.csv, selloff_log.csv, ledger.jsonl, ops_log.csv; rewritten only at a look:
promotion.json. Weekly: outputs/fy/universe/, outputs/fy/ops/. Read logs: research/fy/results/live_state_reads.jsonl,
live_resolution_reads.jsonl. Never committed: everything under data/raw (section 13.7).

### 9.2 The wide file `<run_id>.csv`: one row per fund of the run's universe, headline exit

Core columns, in this order:

| Column | Unit | Definition |
|---|---|---|
| run_id | text | `<T>_<am or pm>[_r<n>]` |
| entry_session | date | T: the session whose official close is the entry |
| ticker | text | the fund |
| group | text | broad, sector, single, inverse |
| subgroup | text | inverse_broad, inverse_sector, inverse_single or empty |
| pair_id | text | `<underlying_key>_L<signed L>` |
| leverage | integer | L, signed |
| pair_rank | integer | 1 = the pair leader |
| ai_tag | text | 4.2 |
| netoptics | 0/1 | 4.2 |
| scored | 0/1 | 1 when the fund's S rows enter the forecast log (pair_rank 1) |
| px_ref | USD | pm: the provisional close (13.4); am: the last official close |
| u_ret_today | decimal | pm: the underlying proxy's move from its adjusted previous close to its provisional close; am: empty |
| u_trend200 | decimal | the proxy's price close / its 200-session simple average - 1 |
| u_dd252 | decimal, <= 0 | the proxy's price close / its highest close of the last 252 sessions - 1 |
| sigma_m | decimal per year | 6.10 `sigma`, model, headline row |
| sigma_c | decimal per year | 6.10 `sigma`, comparator |
| exit_id | text | `tp20_s15_h30` |
| hold_eff | sessions | 6.10 |
| p_tp_m, p_tp_c | probability | 6.10 |
| p_stop_m, p_stop_c | probability | 6.10 |
| p_time_m, p_time_c | probability | 6.10 |
| e_hold_m, e_hold_c | sessions | 6.10 |
| e_xlr_m, e_xlr_c | log | 6.10 |
| e_xlr_gap | log | e_xlr_m - e_xlr_c |
| p_slip10_m, p_slip10_c | probability | 6.10: a stop exit 10 points or more through the -15% stop |
| be_mu_m, be_mu_c | decimal per year | 6.10 |
| drag_hold | log | 6.10 |
| hurdle_u_hold | log | 6.10 |
| capacity_usd | USD | 4.1, from the weekly build |
| spread_bps | bps | pm: (ask - bid) / mid; am: empty |
| cost_side_bps | bps | the cost per side the forecasts assume: 10 |
| earn_next | date | the underlying's next report date (single and inverse_single) |
| earn_in_hold | 0/1 | the cut binds: hold_eff < 30 because of the next reaction |
| rule_status | text | `no tested rule yet` in v1 (section 16) |
| rule_F, rule_tp, rule_stop, rule_hold, rule_size | text, decimal, decimal, sessions, decimal of capital | empty in v1 |
| model_version | text | `fy-fc-1.0+p<sha8>` |
| param_hash | 16 hex | first 16 hex of the parameter file's sha256 |
| cmp_version | text | `fy-cmp-1.0` |
| flags | text | semicolon-separated, in the order of 9.9; empty when none |

Detail block, after `flags`:

| Column | Unit | Definition |
|---|---|---|
| run_kind | text | am or pm |
| written_utc | timestamp | when the row was staged |
| state_asof | date | the last official close in the state (T-1) |
| issuer, underlying_key, model_group, ai_leg, etn | text, text, text, text, 0/1 | 4.2 |
| u_proxy, u_px_ref | text, USD | the proxy (4.3) and its pm price (am: last close) |
| px_ref_src | text | rh_last, rh_mid, yahoo_quote, prev_close (pm) or close (am) |
| px_ref_time | timestamp | the quote or bar time |
| rf | decimal per year | the latest T-bill rate |
| cost_c | decimal per year | the pair's c |
| cost_basis | text | c_fit_dev, c_fit or prior (letf_costs.csv `own_basis`, empty = prior) |
| params_src | text | dev_own or dev_peers+trailing_vol |
| tp, stop, max_hold, earn_cut | decimal, decimal, sessions, text | the headline settings |
| tp_px_ind, stop_px_ind | USD | px_ref x 1.20 and px_ref x 0.85, indicative (the real levels come from the fill) |
| tp_u_move, stop_u_move, tau_tp_m, tau_stop_m | decimal, decimal, sessions, sessions | 6.10 |
| r_q05_m, r_q25_m, r_q50_m, r_q75_m, r_q95_m, r_q05_c, r_q50_c, r_q95_c | decimal | 6.10 |
| p_ruin_m, p_ruin_c, p_tp_gap_m, p_tp_gap_c, p_ambig_m, p_ambig_c | probability | 6.10 |
| e_overshoot_m | decimal | 6.10 |
| drag_vol_hold, drag_carry_hold | log | 6.10 |
| adv60_usd, aum_usd, aum_src, aum_asof | USD, USD, text, date | the capacity inputs |
| ruin_u_day | decimal | -1/L: the one-session underlying move that zeroes the fund |
| earn_status | text | confirmed, unverified, none_found, not_single |
| earn_timing, earn_react | text, date | the next report's timing (am, pm, unknown) and the reaction session used |
| earn_src | text | the snapshot's saved file and fetch time |
| n_paths | integer | paths per engine |
| rule_id, rule_hash | text | empty in v1 |
| note | text | written by code only (a fallback's reason) |

### 9.3 The grid file `<run_id>.grid.csv.gz` (pm only)

One row per fund and exit (8.1): run_id, ticker, pair_id, exit_id, tp, stop, max_hold, earn_cut, hold_eff, in_S (1 for
a pair leader's S exit), p_tp_m, p_tp_c, p_stop_m, p_stop_c, e_hold_m, e_hold_c, e_xlr_m, e_xlr_c, r_q05_m, r_q50_m,
r_q95_m, r_q05_c, r_q95_c, p_slip10_m, p_slip10_c, p_ruin_m, model_version, param_hash, cmp_version, flags. Units as
9.2; p_time = 1 - p_tp - p_stop. Grid rows other than S are diagnostics. If the file would exceed 400 KB, only the S
and headline rows are committed and the full grid stays in data/raw with its sha256 in the manifest (flag
`grid_partial` in the manifest). Both runs keep the full-precision grid of every output of 6.10 in
data/raw/letf/live/runs/`<run_id>`/grid_full.csv.gz.

### 9.4 The forecast log outputs/fy/letf_forecasts.csv

One row per (pair leader, S exit) of every sealed run, am and pm; earn_block rows are logged with empty probabilities.
Columns, in order: forecast_id (`<run_id>:<ticker>:<exit_id>`), run_id, kind, entry_session, sealed_utc, ticker,
pair_id, pair_rank, group, underlying_key, leverage, exit_id, tp, stop, max_hold, hold_eff, earn_cut, earn_react,
px_ref, px_ref_src, p_tp_m, p_stop_m, p_time_m, p_tp_c, p_stop_c, p_time_c, e_xlr_m, e_xlr_c, r_q05_m, r_q50_m,
r_q95_m, informative, model_version, param_hash, cmp_version, run_file_sha8, supersedes, flags.

- Columns not defined in 9.2 or 6.10: kind = am or pm; sealed_utc = the run's seal time; run_file_sha8 = the first 8
  hex of the wide file's sha256; supersedes = the forecast_id this row replaces (reruns), else empty.
- Probabilities have 6 decimals after fy_scoring.floor_renorm (floor 1e-4, renormalized): the logged numbers are the
  scored numbers. `informative` (0/1) = fy_scoring.informative on the two logged vectors (the mean vector's largest
  entry <= 0.98).
- Append-only, enforced: seal rewrites the file atomically as the old bytes plus the new rows, after checking that the
  file's sha256 equals `log_sha256_after` of the last ledger line; any difference stops and tells.
- An existing id: skipped if the row is identical, refused if it differs. A rerun's rows carry new ids
  (`<run_id>_r1:...`) and `supersedes`. At most 2,000 rows a run.

### 9.5 The manifest `<run_id>.run.json`

*Amended by A1 (section 21), P9: `inputs.files` lists every file read (path, sha256, first and last date, rows,
purposes); P10: the warning `universe_old`.*

Keys: `identity` (run_id, kind, entry_session, half_day, close_utc, deadlines, rerun_of, rerun_reason); `timings`
(created_utc; start and end of each phase: check, plan, calls (first request to last result, from the transcript),
save, yahoo, state, forecast, write, seal, commit, push; degrade steps); `code` (git commit, `dirty`: false, sha256 of
every imported module under research/fy/code, Python and package versions); `model` (model_version, the parameter
file's full sha256, cmp_version, N per underlying, workers, seed rule, `synthetic`: false); `inputs` (every file read:
path, sha256, first and last date, rows; every Robinhood save: k, tool, tool_use_id, fetched_utc, sha256, symbols
requested, returned, without data; the Yahoo refresh: appended, rebased, quarantined, failed); `universe` (snapshot
file and sha256; counts planned, forecast, skipped by group; each skipped fund with its reason); `state` (per
underlying: the U row of section 18.3 as passed to the model); `market` (the header of 9.6); `outputs` (each file
with rows, bytes, sha256; first and last forecast_id appended; sha256 of the appended block; grid_full sha256);
`warnings` and `errors` (lists of {code, detail}); `hygiene` (line range appended to live_state_reads.jsonl, the
guard self-check result, `finalists_absent`); `labels` (late, after_decision, fallback_am).

### 9.6 Market log outputs/fy/market_log.csv and selloff log outputs/fy/selloff_log.csv

market_log.csv, one row per sealed run (all context only; fear bands are never a signal): run_id, kind,
entry_session, written_utc, vix, vix_time, vix_src (rh_index_quote or close), vix_band (calm below 14.79, middle,
volatile above 20.74: DEV terciles 1990-2018), vix_ratio50 (VIX / mean of the prior 50 session closes),
selloff_state (none; provisional, pm with ratio >= 1.25 on the intraday VIX; day, the official close of T-1 in the am),
vix3m, vix_vix3m, vix3m_asof, vxn, vxn_asof, rf, rf_date, half_day, n_funds, n_pairs.

selloff_log.csv, one row per session, appended by each am run for every final session in its 60-row VIX window not yet
recorded: session, vix_close, vix_ratio50, selloff_day (0/1: close >= 1.25 x the mean of the prior 50 closes),
vix_src (yahoo, or rh_index_bar when Yahoo lacks the day), recorded_by, recorded_utc. A later correction appends a row
with `supersedes`. The scorer reads episodes from this file only.

### 9.7 Ledger and ops log

ledger.jsonl, one line per sealed run: {"run_id", "sealed_utc", "files": {name: sha256}, "log_rows": [first_id,
last_id], "log_sha256_after", "prev": sha256 of the previous line}. The line is the commit point.

ops_log.csv, one row per command: run_id, kind, command, started_utc, ended_utc, exit_code, phase_reached, sealed_utc,
committed_utc, pushed_utc, degrade_steps, n_warnings, note.

### 9.8 Universe snapshot outputs/fy/universe/`<monday>`.csv

ticker, status, issuer, fund_name, group, subgroup, model_group, underlying_key, u_proxy, leverage, pair_id,
pair_rank, etn, ai_tag, ai_leg, netoptics, expense_ratio, cost_c, cost_basis, sessions_own, last_close,
last_close_date, adv60_usd, aum_usd, aum_src, aum_asof, capacity_usd, near_floor, low_price, pass (0/1), reason
(empty, or one of closed, closing, cross_asset_v1, no_model, no_proxy_bars, unseasoned, capacity, price, halted).

### 9.9 Flags (row level, in this order)

*Amended by A1 (section 21), P4: `suspect_jump` follows `source_conflict`; P10: a row carries one quote state.*

earn_block, earn_unknown, earn_unverified, earn_timing_unknown, params_peers, short_history, state_stale,
src_yahoo_last, source_conflict, close_revised, yahoo_stale, no_rh, no_live_quote, stale_quote, quote_mismatch,
wide_spread, low_price, near_floor, etn, aum_stale, n_10k, no_forecast. Meanings: sections 4, 6, 13 and 15;
`wide_spread` = half the quoted spread above cost_side_bps or the spread above 50 bps; `quote_mismatch` =
|px_ref / prev_close - 1 - L x u_ret_today| > max(0.01, 3 x spread / mid).

### 9.10 The message `<run_id>.msg.txt` (at most 8 lines; D2 section 5 with line 2 trimmed)

*Amended by A1 (section 21), P10: line 5 at most 200 characters ("+k more"); line 6 notes a universe snapshot
from an earlier week than T's (more than 6 days old since A1's round 1, HO-3; A1 had 9); line 7 names the run's own
folder (a rehearsal's).*

```
FY pm <T> | entry at today's close | <n> funds, <k> pairs | model <model_version> vs <cmp_version> | no tested rule yet
Market (context only): VIX <v> (<band>; 50-session ratio <r>) | VIX/VIX3M <x> (prev close) | VXN <y> (prev close)
Model tilts to tp: <T1> tp <m>|<c> st <m>|<c>; <T2> ...; <T3> ...
Model tilts to st: <T1> tp <m>|<c> st <m>|<c>; <T2> ...; <T3> ...
Networking/optics (<n> funds): <T> tp <m>|<c> st <m>|<c>; ... (+<j> in file) | earnings in hold: <T mm-dd, ...>
Flags: earnings cut <a> (blocked: <T,...>) | wide spread <s> | universe +<i>/-<o> | stale <z> | <selloff provisional or none>
Files: outputs/fy/runs/<run_id>.csv (+grid, run.json) sha256 <8 hex> | sealed <hh:mm> ET | warnings: <list or none>
Forecasts only. No rule has passed a test; nothing here says buy, sell or how much.
```

tp and st are the headline's p_tp and p_stop, model|comparator. Lines 3-4 rank pair leaders of the four groups with
hold_eff >= 5 and none of no_live_quote, stale_quote, quote_mismatch, state_stale by the tilt
(p_tp_m - p_tp_c) - (p_stop_m - p_stop_c), three each way, ties to larger capacity. The am message's line 1 reads
`FY am <T> | preview, not the record (the pm run is)`. Failures: `FY pm <T> FAILED at <step>: <reason> | record: <T>_am
(fallback_am)`. Lines 1-7 never contain buy, sell, short, add, trim, should, recommend, consider, opportunity,
attractive, cheap, signal, size, Kelly, allocate, any dollar amount, any performance figure, any skill claim before
promotion, or anything about options or the owner's account. When a pm run may start a new episode (provisional
selloff more than 5 sessions after the last selloff day), line 2 ends with "if VIX closes at or above <level>, this
run is an episode record".

---

## 10. Resolution (part B; research/fy/code/fyl_resolve.py)

### 10.1 What it reads and writes

*Amended by A1 (section 21), P8: Robinhood bars count only from an am run that holds both the "split" and the
"all" save of the symbol.*

- Reads only fund bars dated from a due row's entry session through its last possible exit, and only dates after
  2026-11-27: the latest am Robinhood historicals save (adjustment "all") whose window spans the row, else Yahoo's rows
  in data/raw/letf/bars/`<F>`.parquet. Every read is logged to research/fy/results/live_resolution_reads.jsonl (the
  schema of 12.3, reader `fyl_resolve`, purpose `resolve`).
- Writes per-row outcomes to data/raw/letf/live/outcomes/outcomes.parquet (closed, git-ignored): forecast_id,
  category (TP, STOP, TIME, VOID), exit_k, exit_session, src (rh, yahoo, rh+yahoo), flags (ambiguous, tp_gap,
  bar_conflict, split_in_window, distribution_in_window, earn_moved), void_reason, resolved_utc. No price, no return,
  no level is stored.
- Imported only by fyl_score.py.

### 10.2 Rules

- A bar counts when settled: the same Robinhood call holds a later real bar for that symbol, or the session is final
  (livecal.final) and two final sessions have passed without a Robinhood bar (livecal.FALLBACK_SESSIONS), when
  Yahoo's bar counts. Sources that disagree in a way that changes the category (highs straddle the limit or closes
  straddle the stop): Robinhood's bar is used and the row is flagged `bar_conflict`.
- Entry: the official close of T on the same basis as the window's bars. Barriers: entry x (1 + tp), entry x
  (1 - stop). Category by fy_scoring.resolve_path (the order of 6.8) over sessions 1..hold_eff of the logged row; the
  logged hold_eff is the event, whatever later earnings news says (`earn_moved` when a reaction fell inside it).
- A row resolves as soon as its exit event sits on a settled bar, or when session hold_eff is settled.
- Void (recorded, never scored): no settled bar 5 sessions after a session the row needs; the fund halted, liquidated,
  reverse-split without a ratio, or changed leverage or index inside the window; no official close on T; hold_eff = 0
  (`earn_block`: no forecast, void_reason `blocked`, written without reading any bar).

### 10.3 Price basis

*Superseded by A1 (section 21), P8, as corrected in its round 1 (P8-1): the fund's NAV total return from its actual
close of T, the event of the forecasts (6.7): a price X of session s has the level level_{s-1}(close) x (X + D_s) /
P_{s-1}, D_s = 0 off ex-dates, on Robinhood's split bars and on Yahoo's bars alike; Robinhood's "all" bars are
additive and never used alone.*

Total return, as the forecasts (decision 12): Robinhood bars with adjustment "all" (one call spans the window, one
basis); Yahoo bars adjusted by their dividend and split columns from the entry on. A distribution inside the window is
flagged `distribution_in_window`; the owner's raw-price limit would need about the distribution's size more, which v1
does not model.

---

## 11. Scoring, episodes and promotion (part B code, part A functions)

### 11.1 Per-row scores

For each logged S row with a category: ls_e = log p_e(category) on the logged (floored, renormalized) vector, e in
{m, c}; d = ls_m - ls_c (positive: the model was better); Brier_e = Sum over the three categories of
(p - 1{category})^2. Only informative rows enter the primary score. Per-row scores go to the closed store
data/raw/letf/live/outcomes/rows_scored.parquet.

### 11.2 Per-run scores outputs/fy/letf_scores.csv

Written by the am run when every S row of a run is resolved or void; one row per (run_id, scope), scopes `primary`
(log score) and `brier`. d_run = the mean over pairs of each pair's mean d over its informative rows (equal weight per
pair); model_mean and comp_mean likewise for ls_m and ls_c (Brier: the scores, sign as is). Columns: score_id, run_id,
kind, entry_session, record (1 if the run is the record of its session, 5.3), fallback_am, late, after_decision,
scope, n_logged, n_scored, n_void, n_informative, n_pairs, model_mean, comp_mean, d_run, resolved_through, sources
(rh, rh+yahoo, yahoo), n_bar_conflict, n_split_in_window, n_distribution_in_window, selloff_day, episode_id,
cluster_id, cluster_first, eligible, ineligible_reason, model_version, scorer_version (`fy-score-1.0`), written_utc,
supersedes. Definitions: score_id = `<run_id>:<scope>`; n_logged, n_scored, n_void, n_informative, n_pairs = row and
pair counts (integers); model_mean, comp_mean, d_run in nats per row (log score) or Brier points; resolved_through =
the latest settled session used; selloff_day (0/1), episode_id, cluster_id and cluster_first (0/1) from 11.3;
eligible = 1 when the run is the record of a cluster's first day and its d_run counts toward promotion; ineligible_reason
(not_record, not_cluster_first, void, am_diagnostic). Never: category counts, realized returns, per-fund or per-exit
breakdowns. A later correction appends a row with `supersedes`; the latest row not superseded counts.

### 11.3 Episodes and clusters

- Selloff day: a session whose official VIX close (selloff_log.csv) is at least 1.25 x the mean of the prior 50
  session closes. An episode starts on a selloff day more than 5 sessions after the previous selloff day
  (fy_scoring.selloff_days = research/edge/scoreedge.selloff_days, tested equal).
- Cluster: an episode whose first day is more than 30 sessions after the first day of the current cluster starts a
  new cluster; otherwise it joins the current one and adds nothing. The first episode after the first live record
  starts cluster 1.
- d_c = d_run (scope primary) of the record run of the cluster's first day; the cluster is complete when that row is
  written; void when the day has no record or d_run is empty. VIX closes at 16:15, after the pm run, so the choice of
  run uses no outcome.

### 11.4 The test

```
n complete clusters with scores d_1..d_n;  t = mean(d) / (sd(d) / sqrt(n));
i* = argmax |d_i - mean(d)|;  t_loo = the same t without i*
looks at n in {12, 18, 24, 36, 48}:  promote if mean(d) > 0, t >= 2.5 and t_loo >= 2.5
harm stop: t <= -2.5 at any look (the model keeps running as a record only)
after the look at 48 without promotion: not promoted; the clock ends
```

This meets the owner's rule (at least 12 independent selloff episodes, t >= 2) and holds the false-promotion rate over
the five looks near 2.7% (D1 8.4's synthetic simulation, reproduced by a test). Expected pace: about 2.6 clusters a
year on DEV VIX, so a first look in roughly 3-5 years. One live model version at a time; a version changed after live
scores were seen is a new trial with a new clock and its constant recomputed by the same simulation for an overall
one-sided 0.025 / k (k versions with live rows).

### 11.5 promotion.json and silence between looks

*Amended by A1 (section 21), O3: at a look only, also owner_literal, skew, acf1, voids and
calibration_by_direction. O1 is confirmed and gated (fyl_config.json `o1`).*

Between looks promotion.json holds only: spec, model_version, clusters_complete, clusters_void, next_look,
status ("running"), updated_utc. At a look it appends to `looks_done` {look, n, mean, sd, t, i_star, t_loo, decision,
score_ids, am_pm_diag (the mean of am-minus-pm d over the same sessions, reported only)} and sets status (running,
promoted, harm_stop, ended). No code computes, writes or messages a mean, t or any other aggregate of live scores
across runs before a look; a test asserts it at 11 complete clusters.

---

## 12. The forecast-only state read and its log (part B; research/fy/code/fyl_state.py)

### 12.1 What it reads (caps are constants in fyl_config.json; a request beyond a cap raises, never truncates)

| Purpose | Files | Rows (cap) | Used for |
|---|---|---|---|
| universe | outputs/fy/universe/`<monday>`.csv; letf_universe.csv; letf_costs.csv; thesis_flows_members.csv | all | the run's funds, L, c, tags |
| u_hist | data/raw/letf/bars/`<proxy>`.parquet (date, close, dividend, split) | the last 1,260 sessions before T | the model filter, the comparator, trend, drawdown |
| f_state | data/raw/letf/bars/`<fund>`.parquet (date, close, volume, dividend, split) | the last 63 sessions | last close, splits and distributions in the window, the identity check |
| rates | data/raw/letf/rates.parquet | the last 10 rows | rf |
| vix | data/raw/letf/vix.parquet | the last 60 rows | header, selloff log |
| rh_hist, rh_index_hist | data/raw/letf/live/rh/`<T>`/`<run>`/*historicals*.json | the call's window (at most 100 sessions) | splice, latest sessions, VIX check |
| rh_quotes, rh_index_quotes | .../*quotes*.json | today | px_ref, u_ret_today, intraday VIX |
| earnings | .../*earnings_calendar*.json (the newest snapshot before the run's cutoff) | three 31-day windows | the next reaction |
| earn_hist | data/raw/letf/live/yahoo/earnings/`<saturday>`.json and earlier fy calendar snapshots | report dates in the 1,260-session window | past reaction sessions for the filter mask |
| yahoo_intraday | data/raw/letf/live/yahoo/`<T>`/`<run>`/intraday.json | today | pm fallback prices only |
| am_state | data/raw/letf/live/runs/`<T>_am`/state_snapshot.json | | the pm's base |

The weekly universe build also reads u_hist and f_state rows (purpose `universe`, cap 63) for ADV60 and seasoning.

### 12.2 What it returns

Scalars per symbol and the earnings schedule, nothing else: per underlying the U row of 18.3 (h, q, ss62, sigma_c_d
from fy_model.filter_state, which consumes the returns in memory), the proxy's last close and date, u_trend200,
u_dd252, the pm partial; per fund the last close and date, splits and distributions in the window (date, ratio or
amount), identity-check flags, px_ref and its source, spread; the market header fields; per single-stock underlying
the next report (date, timing, verified) and react_k. It never returns or writes a series of returns or any return of
a fund, an underlying or a rule over a period other than the one-session provisional move.

### 12.3 The log research/fy/results/live_state_reads.jsonl

Append-only, one line per read call (one purpose, one run), written before the data are used (O_APPEND under a flock,
then fsync):

```json
{"utc": "2026-12-21T19:54:03Z", "run_id": "2026-12-21_pm", "reader": "fyl_state", "code_sha": "<git blob sha8>",
 "purpose": "u_hist", "cap_sessions": 1260,
 "files": [["data/raw/letf/bars/QQQ.parquet", "2021-12-08", "2026-12-18", 1260, "<file sha8>"]]}
```

The manifest records the line range a run appended. About 15 lines a run.

### 12.4 Import rules (tested)

- fyl_state is imported only by fyl_run and fyl_universe; fyl_resolve only by fyl_score.
- fy_* modules (part A) never import an fyl_* module.
- fyl_state and fyl_resolve import from letf_data only path constants and BAR_COLS, never a loader; no fyl_* module
  calls a guarded loader or guard.check_window.
- Market data under data/raw is read only by fyl_state, fyl_resolve, fyl_rh (its own saves, to validate them) and
  fyl_yahoo (its own refresh); the outcome store only by fyl_resolve and fyl_score; fyl_ctl, fyl_run and fyl_files
  touch only data/raw/letf/live/runs/`<run_id>`/ and the lock file. No fy module reads outputs/live or any file of
  model 1 except livecal.py and the transcript.

---

## 13. Data flow, Robinhood calls, parser and Yahoo (part B)

### 13.1 Flow

```
weekly (Sat):  plan -> RH fundamentals + get_indexes -> finish: save -> Yahoo refresh of candidates + earnings history
               -> fyl_universe (via fyl_state) -> outputs/fy/universe/<monday>.* -> commit, push
am (07:31):    start: plan -> RH historicals (funds, proxies), VIX day bars, earnings x3 -> finish: save -> Yahoo
               refresh -> fyl_state -> fy_model.filter_state + forecast -> rows, hook, message -> stage -> seal ->
               publish -> fyl_resolve + fyl_score -> commit, push scores -> message
pm (14:53):    start: plan -> RH quotes, index quotes (+ the am's calls if its snapshot is missing) -> finish: save ->
               fyl_state (am snapshot + quotes) -> forecast -> rows, hook, message -> stage -> seal -> publish
```

### 13.2 Robinhood calls (one message per run; the plan prints them; the agent copies them)

*Amended by A1 (section 21), P8: the am also makes S1.., the H calls' twins with adjustment_type "split";
P1: the weekly's FU calls are optional, and a lost one is a warning.*

Allowlist: get_equity_historicals, get_index_historicals, get_earnings_calendar, get_equity_quotes, get_index_quotes,
get_equity_fundamentals, get_indexes. Parameter names are those recorded in D3 1.3; the builder confirms them against
the tool schemas (ToolSearch) outside the production windows and records them in fyl_config.json.

| Run | k | Tool | Input |
|---|---|---|---|
| am | H1.. | get_equity_historicals | funds, then proxies and stocks, at most 75 symbols a call; interval day, bounds regular, adjustment_type all, start_time S, end_time T |
| am | IX | get_index_historicals | VIX's instrument id; interval day; start T - 100 days; end T |
| am | E1-E3 | get_earnings_calendar | the single-stock underlyings of the snapshot; start T, T+31, T+62; 31 days each |
| pm | Q1.. | get_equity_quotes | funds, then proxies, at most 75 a call (20 after a rejected call) |
| pm | IQ | get_index_quotes | VIX, SPX, NDX |
| weekly | FU1.. | get_equity_fundamentals | candidate funds, at most 100 a call |
| weekly | IDX | get_indexes | VIX, SPX, NDX (id check) |

S = the earlier of 25 sessions before T and one session before the entry of the oldest unresolved logged row, never
more than 100 sessions before T (older rows resolve from Yahoo, flagged). end_time T returns bars through T-1. Index
ids (VIX 3b912aa2-88f9-4682-8ae3-e39520bdf4db, SPX 432fbbb8-b82c-454a-852d-eb85382c7066, NDX
50c298f7-27a8-44a1-b049-ec153cf2892f) live in fyl_config.json; a failed index call triggers a get_indexes lookup and a
warning.

### 13.3 The parser (fyl_rh.py; D3 1.4)

*Amended by A1 (section 21), P1: step 3 decodes both saved-result envelopes ("Output has been saved to" and
the persisted-output form); a lost optional call leaves the warning `rh_optional_lost`. Round 2 (HO-7): step 7's
"run's stretch" is the run's own threads between plan and finish (the named transcript, the files that hold the
planned calls, the agents they start); step 2's reading and step 4's matching are unchanged.*

1. `start` writes data/raw/letf/live/runs/`<run_id>`/plan.json: run_id, created_utc, calls [{k, tool, input,
   purpose, required}], inputs in canonical JSON (sorted keys, symbols in plan order), and prints
   {"status": "go", "run_id", "calls"}.
2. `finish --transcript <path>` reads that file and every *.jsonl in its project folder and subagents folders modified
   after created_utc; pairs each tool_use (name, input, id, timestamp) with its tool_result (tool_use_id, content,
   is_error, timestamp); only records after created_utc count.
3. Decoding: inline text, a list of text parts, or the harness notice "Output has been saved to <path>" (the saved
   file is a JSON array of parts; texts joined and parsed). fyl_rh has its own decoder, tested equal to
   research/live/earnings_pit._results on every fixture; it does not import model 1's locked code.
4. Matching: equal tool names and canonical inputs; the same symbols reordered match with a warning; any other
   difference is `mismatched`. The latest successful attempt wins; failed attempts are listed.
5. Validation per tool: historicals (symbols a subset of the request, day bars, `begins_at` at 00:00:00Z inside the
   window, positive prices, session reg; interpolated bars kept but unused; requested symbols without a result are
   `no_data`); quotes (one per symbol; last_trade_price, bid, ask, previous_close, adjusted_previous_close,
   previous_close_date (the session before T, else flag), venue times, has_traded; the close block optional); index
   quotes (each with a value and a time; `restricted` listed); earnings (requested symbols only; report date parses;
   timing am, pm or empty); fundamentals (one entry per symbol).
6. Saving: data/raw/letf/live/rh/`<T>`/`<run_id>`/`<k>_<tool>`.json = {tool, k, input, tool_use_id, requested_utc,
   fetched_utc, transcript, result_sha256 (of the exact text), data (parsed, verbatim)}; never overwritten (a newer
   attempt is `<k>_<tool>_r<fetched>`.json); one line per write in data/raw/letf/live/rh/MANIFEST.jsonl.
7. Report: saved, missing, failed, mismatched, no_data, warnings. A missing required call: exit 3 with a `retry` list;
   one retry. A non-allowlisted Robinhood tool in the run's stretch of the transcript: exit 20.

### 13.4 The pm's provisional prices (D2 2.3)

*Amended by A1 (section 21), P10: one quote state per row (no_live_quote over stale_quote).*

px_ref: the last regular-session trade if its venue time is within 5 minutes of the read (rh_last); else the mid when
the spread is at most 2% of it (rh_mid, flag stale_quote); else the previous official close (prev_close, flag
no_live_quote). u_ret_today = the proxy's px_ref / adjusted_previous_close - 1; partial = log(1 + u_ret_today). A
fund quote whose adjusted_previous_close / previous_close is outside [0.8, 1.25] marks a split effective today; the
quote's previous_close differing from the am's T-1 close by more than 0.05% flags `close_revised` (the am's state is
kept). If Robinhood fails: Yahoo intraday prices (yahoo_quote); if Yahoo fails too: previous closes and the message
says "no live quotes".

### 13.5 Merging Yahoo history with Robinhood bars (D3 1.7)

*Amended by A1 (section 21), P8: Robinhood's returns are total returns on the "split" basis with D_k from
split - all, so the overlap compares like with like (round 1, P8-2: an amount Yahoo states differently, as an ADR's
gross against Robinhood's net, keeps Yahoo's return and warns yahoo_dist_differs); P4: a suspect_jump fund gets no
forecast.*

Returns are spliced, levels never mixed, nothing from Robinhood is written into data/raw/letf/bars. On the overlap,
returns must agree within 2e-4 on at least 90% of sessions and on the last 3, else `source_conflict` and Robinhood is
used for the overlap. After the splice point returns come from Robinhood; a missing T-1 comes from Yahoo
(`src_yahoo_last`); neither reaching T-1 gives `state_stale`. Total return = (close + dividend) / previous close - 1,
never adj_close. Splits are detected three ways (Yahoo's split column; a common factor between saved Robinhood calls;
the quote ratio of 13.4). Identity check: on any session of a fund's window, |fund return - L x underlying return| >
0.25 with no split on record is `suspect_jump`: the fund gets no forecast and is reported.

### 13.6 Yahoo (fyl_yahoo.py)

- No request in 06:00-07:20 or 16:40-17:50 ET: the code checks an injected clock before every batch and stops, not
  fails, inside a window.
- am incremental refresh (budget 5 minutes; symbols not done keep their stored end, flag `yahoo_stale`): universe funds,
  proxies and stocks, ^VIX, ^VIX3M, ^VXN, ^IRX; `yf.download(batch, start=<stored last date minus 10 sessions>,
  auto_adjust=False, actions=True, group_by="ticker", threads=True, timeout=30)` in batches of 40, then 8, then 1.
  Overlap: closes equal within 1e-6 and no split: append; one common factor within 1e-4 or a split: full download,
  returns checked equal on the common range, the old file to data/raw/letf/attic/`<date>`/; anything else: keep the
  file, quarantine the new rows, flag `yahoo_revision`. A new fund gets a full download; a history starting after the
  stored end or off its inception is not merged (`ticker_reuse`). Atomic parquet replace; manifest.json updated.
  rates.parquet takes ^IRX after the stored last date (the data set's convention after FRED); `rf_stale` after 5
  sessions.
- weekly: the same refresh for every candidate fund and proxy (data through Friday for the universe), and the
  earnings history: `get_earnings_dates` for the single-stock underlyings of the candidates, report dates and time
  stamps only (EPS fields dropped), saved to data/raw/letf/live/yahoo/earnings/`<saturday>`.json.
- pm: no planned request; fallback prices only (13.4).

### 13.7 Raw layout (never committed)

data/raw/letf/live/: rh/`<T>`/`<run_id>`/, rh/MANIFEST.jsonl, yahoo/`<T>`/`<run_id>`/intraday.json,
yahoo/earnings/, yahoo/refresh_log.jsonl, yahoo/quarantine/, runs/`<run_id>`/{plan.json, state.json,
save_report.json, state_snapshot.json, staging/, grid_full.csv.gz}, outcomes/{outcomes.parquet, rows_scored.parquet},
quarantine/, fy_run.lock. data/raw/letf/attic/. data/raw/letf/fy_calib/ (part A's DEV rows). Files older than 30 days
under rh/ are gzipped in place by the weekly run, their pre-compression sha256 kept.

---

## 14. Failure handling (part B; D3 3.6-3.9 and 5.9)

*Amended by A1 (section 21), round 1 (HO-1, HO-5): in a rehearsal a sealed run is "already sealed (rehearsal, not
pushed)" (exit 10) and `--rerun` may run it again after a clean seal, within the no-start time; a refused score
phase of the am gets its own ops row (exit 20). Round 2 (HO-7): "the run's stretch" below is the run's own threads
(13.3); another stream's non-allowlisted call is listed in the save report, never a stop.*

| Condition | Found by | Action | Message |
|---|---|---|---|
| not a session; already sealed and pushed | start | quiet stop (exit 10) | none |
| started after the no-start time | start | nothing written to outputs; stub manifest under data/raw | one line (exit 30) |
| data/raw/letf/bars, manifest.json, rates.parquet or vix.parquet missing; parameter file missing or its sha256 differs from the .sha256; `synthetic` true | start | stop | stop and tell (exit 20) |
| uncommitted or untracked changes in an imported module or in the parameter, cost, universe or config files | start | stop | stop and tell (exit 20) |
| guard self-check fails (check_window's signature, DEV_END, HO_END), FINALISTS.json present when v1 expects none | start | stop | stop and tell (exit 40) |
| run lock held, or another run's live lease | start | stop (an expired lease is taken over and recorded) | tell |
| less than 5 GB free | start | go on | tell |
| some Robinhood calls fail | finish | exit 3, one retry; then go on: missing symbols flagged, am states from Yahoo, pm prices from Yahoo | names what is missing |
| all Robinhood calls fail | finish | am: Yahoo-only state (`no_rh`); pm: Yahoo intraday, else previous closes | line 1 |
| a non-allowlisted Robinhood tool in the run's stretch | finish | stop (exit 20) | stop and tell |
| Yahoo refresh fails or times out | finish | stored history plus Robinhood (`yahoo_stale`) | warning |
| an underlying fails in compute | forecast | its funds get `no_forecast`; the run seals if at least 80% of pair leaders have forecasts, else it does not seal and may rerun before the deadline | the count |
| a crash while writing or sealing | next command | recovery: staged files matching the staged manifest roll forward; anything else goes to quarantine, stop | if quarantined |
| ledger or log chain mismatch | seal | stop | stop and tell |
| commit fails (index.lock or other) | publish | 6 retries 10 s apart; the lock is never deleted; the next fy command commits first | "sealed HH:MM, not committed" |
| push fails | publish | 4 retries (15, 30, 60, 120 s); a non-fast-forward rejection stops | says so |
| deadline reached | any | nothing written to outputs at or after it | "pm not written: started HH:MM" |
| message fails | | the run is complete | the next message mentions it |
| suspect_jump, source_conflict on a pair leader, yahoo_revision | am, weekly | go on | a message line |

Integrity: outputs are staged under data/raw/letf/live/runs/`<run_id>`/staging/ (temporary file, flush, fsync,
os.replace); seal re-hashes against the staged manifest, os.replaces each file into outputs/fy/runs/, appends the
forecast log, market log and selloff log by the verified-prefix atomic rewrite, appends the ledger line (the commit
point), then the ops row. A sealed file is never edited. Reruns: `--rerun <reason>` only before the deadline and only
after a transient failure; `<run_id>_r<n>` with its own plan and calls; new forecast ids with `supersedes`. A second
command on a sealed run prints "already sealed" and exits 0. Lock: exclusive non-blocking fcntl.flock on
data/raw/letf/live/fy_run.lock for every command, plus a lease (owner run_id, phase, expiry start + 40 minutes) in
state.json between commands.

Git: explicit paths only (`git add -- <paths>`, `git commit -m <msg> -- <paths>`), allowlist outputs/fy/,
research/fy/results/live_state_reads.jsonl and research/fy/results/live_resolution_reads.jsonl; refused if anything
else would go in; never data/raw, research/live, config or src/fearsignal. Push as model 1 does: `git branch -f main
HEAD`, then push main and claude/fear-index-ai-stocks-ist8aa; never force, never rebase. Commit messages "FY
`<run_id>`: sealed `<sha8>`" or "FY scores through `<date>`", ending with the session's attribution lines. Builders
work in a separate worktree: runs refuse uncommitted changes in any module they import.

Exit codes of fyl_ctl.py: 0 done; 3 retry these calls; 10 quiet; 20 stop and tell; 30 deadline passed; 40 hygiene
check failed.

---

## 15. Time budget (D3 section 4; measured on this container with synthetic data)

- Compute: 0.35 s per fund for D1's grid and 0.9 s for D2's (N = 20,000, both engines, one core); 3.6x faster on 4
  workers. The v1 grid (holds up to 30) is between: about 0.5 s per fund, about 1 minute for 123 funds on 4 workers,
  2-4 minutes with D3's fourfold allowance for earnings draws, the calibrated bridge and writing.
- pm critical path: start 3 s (bound 10), schemas 5 s (20), calls in one message 5-10 s (60), save 2 s (10), state from
  the am snapshot 2 s (20; 40 if the am failed), forecast 1-4 min (6), seal 3 s (15), commit and push 5 s (120),
  message 10 s (30): lands about 14:57-14:59, about 15:05 at the bounds; a start by 15:03 still lands by 15:15.
- am: about 6-10 minutes from 07:31 (Yahoo refresh 1-3 minutes, capped at 5; forecast 2-4; resolve and score under 1).
- Degrade ladder (declared; each step in the manifest, `n_10k` on rows): after the first 10% of underlyings the run
  projects its seal time; if after the land target minus 2 minutes (15:13; 12:13 on a half day; 08:13 for the am), the
  rest run at N = 10,000; if still projected after 15:20 (12:20; 08:20), the rest compute only S and the headline
  (`grid_partial`); no compute starts after the no-start time; nothing is written at or after the nothing-written
  time.
- Gate G3 (section 17): the forecast step at N = 20,000, 4 workers, on a synthetic universe of 123 funds on 70
  underlyings with the full grid, both engines, finishes in 6 minutes or less; the seconds per underlying go into the
  parameter file. If it does not, the design comes back to review; N is not lowered quietly.

---

## 16. The hook for frozen F + y rules (part B; research/fy/code/fyl_hook.py)

- One function: `apply(rows, run_ctx, finalists_path, promotion_path) -> DataFrame` keyed by ticker with rule_status,
  rule_F, rule_tp, rule_stop, rule_hold, rule_size, rule_id, rule_hash.
- v1 (FINALISTS.json absent, which is the case): rule_status = `no tested rule yet`, every other rule column empty. A
  test pins this output.
- When research/fy/results/FINALISTS.json exists, a rule fills the columns only if all hold: FINALISTS.json names it
  with `holdout_passed: true` and its read record; it declares `live_hook` = {module (path under research/fy/code),
  function, sha256, inputs}; the module file's sha256 equals the declared one; the module is loaded in isolation and
  receives only the listed inputs (state columns, and forecast columns only if its HOLDOUT test used them); it returns
  {"F": "buy" or "no", "tp", "stop", "hold"} per fund. rule_status becomes `rule <id> informational (not sized)`.
- rule_size fills only when promotion.json's status is `promoted` and the rule declares a sizing function of model
  outputs; rule_status becomes `rule <id> sized`.
- The hook never changes a forecast column (test: identical forecast columns with and without the hook). Levels are
  fractions of the entry price; if the frozen rule uses total-return barriers, the owner's raw-price order needs a
  distribution's size more (10.3).
- Per-rule logs and rule scoring (realized log growth, on the rule's own registration) arrive with the first rule, by
  amendment.

---

## 17. The DEV calibration study (part A; research/fy/code/fy_calib.py). Must pass before the first live row

### 17.1 Design (fixed now)

- Fit: the calibration fit of 6.11 through 2006-12-29.
- Origins: every 5th session from 2007-01-03 whose 30-session window ends on or before 2018-12-31, plus the first day
  of every DEV selloff episode in that span; every underlying of the three model groups with DEV data and at least 252
  sessions before the origin. If the study would take more than 4 hours, every 10th session (declared fallback).
- Pairs: every (underlying, L) of letf_costs.csv in the three model groups with L in {-3, -2, 2, 3} whose underlying
  qualifies, each as a DEV synthetic fund with the pair's c (letf_data.synth_path on load_underlying bars, guarded,
  end <= 2018-12-31). The list is written into the results.
- State at an origin: fy_model.filter_state on the DEV history through the origin (the full return of e plays the pm's
  partial; declared); the comparator's 63 sessions likewise. Earnings: fy_earnings_dev.csv; the cut as live. Both
  engines, the full grid, N = 4,000, kind_id dev.
- Outcomes: fy_scoring.resolve_path on the synthetic fund's OHLC (same order as live); realized R for hold rows (DEV
  only, allowed).
- Per-row scores as 11.1; per origin date d = mean over pairs of each pair's mean d over its informative S rows.
- Outputs: research/fy/results/fy_calib_v1.json (settings, pair list, counts, every gate value and verdict, sha256 of
  the row file), fy_calib_v1_tables.csv (aggregates: by model group, L, hold, VIX tercile (14.79 / 20.74), the
  underlying's RV21 tercile (cuts from each underlying's own DEV history through 2006-12-29; the index cuts of
  theory_letf_s9_rv_trend_cuts.csv are shown beside them), earnings inside the window, selloff cluster), the row file under
  data/raw/letf/fy_calib/ (not committed), and trial lines.

### 17.2 Gates (all must pass)

| Gate | Condition |
|---|---|
| G0 | every synthetic test of section 19.1 passes |
| G1 shape (model engine) | for each hold H in {5, 10, 30} and pooled: the logistic recalibration slope b of p_tp (logit P(TP) = a + b logit p_tp, rows with p_tp in [1e-4, 1 - 1e-4]) in [0.80, 1.25]; the same for p_stop; on hold rows (tp none, stop none) with hold_eff = max_hold, coverage of [r_q25, r_q75] in [0.45, 0.55] and of [r_q05, r_q95] in [0.86, 0.94] |
| G2 not worse than the comparator | on S rows: mean over origin dates of d, divided by its moving-block bootstrap standard error (blocks of 13 origin dates, 2,000 resamples, default_rng([20261211, 20070103])), is above -2.0 |
| G3 run time | the forecast step at N = 20,000, 4 workers, both engines, the full grid, on a synthetic universe of 123 funds on 70 underlyings (59 single-stock), finishes in 360 seconds or less on this container; the seconds per underlying go into the parameter file |
| G4 reproducibility | two forecasts from the same inputs are bit-identical, with 1 worker and with 4 |
| G5 data identity | every input file of the final fit has its sha256 and DEV-slice sha256 in the parameter file |

Reported, not gated: calibration in the large (zero drift biases it in trending years in both engines), the per-group
drift that would zero the hold rows' mean log-return error (an explanation, never an input), the comparator's G1
numbers, every table of 17.1, and the DEV preview of 11.4 on DEV clusters 2007-2018 (merge window 30). If G1 or G2
fails, the model does not go live; the design returns to review; any change is a new trial line. After the gates pass:
the final fit through 2018-12-31, G0/G3/G4/G5 on it, then the parameter file and its sha256 (6.12) before the first
live row.

---

## 18. The build split and the interface

### 18.1 Part A (MODEL): files

| File | Job |
|---|---|
| research/fy/code/fy_model.py | Params, load_params, make_test_params, exit_grid, reaction_sessions, next_reaction, filter_state, forecast: the component GJR, FHS and earnings draws, the comparator, mapping, touches, fills, outputs, carry columns. Pure: reads only the parameter files; no network, no clock |
| research/fy/code/fy_scoring.py | floor_renorm, informative, row_scores, run_score, resolve_path, selloff_days, clusters, promotion_stat, look_decision, false_promotion_sim. Pure |
| research/fy/code/fy_fit.py | the DEV fits (6.11) through guarded loaders; CLI `fit --through <date> --out <prefix>` and `check-slices` (DEV-slice hashes, used by the weekly run) |
| research/fy/code/fy_earnings_dev.py | DEV earnings dates from Yahoo histories (outside model 1's windows) -> fy_earnings_dev.csv and .json |
| research/fy/code/fy_calib.py | the study and gates of section 17; CLI `run`, `gates`, `freeze` (freeze refuses unless every gate passed) |
| research/fy/code/letf_data.py | additive only: `load_underlying` (6.11) |
| research/fy/code/tests/test_fy_model.py | 19.1 T1, T5-T12, T14 |
| research/fy/code/tests/test_fy_model_exact.py | T2-T4 (closed forms, two barriers, quadrature) |
| research/fy/code/tests/test_fy_scoring.py | T18-T20 |
| research/fy/code/tests/test_fy_fit.py | T13, T17 (on a synthetic DEV data tree) |
| research/fy/code/tests/test_fy_calib.py | the study's plumbing and gate arithmetic on a synthetic tree; T21 |
| research/fy/code/tests/test_fy_contract.py | T15, T16: the interface of 18.3, shared with part B's fake |
| research/fy/code/tests/fy_model_helpers.py | GBM paths, synthetic pools, synthetic DEV trees |
| research/fy/results/fy_earnings_dev.csv/.json, fy_calib_params.json/.npz, fy_calib_v1.json, fy_calib_v1_tables.csv, fy_forecast_params_v1.json, fy_forecast_pools_v1.npz, fy_forecast_params_v1.sha256 | outputs |

### 18.2 Part B (RUNNER): files

| File | Job |
|---|---|
| research/fy/code/fyl_ctl.py | CLI (18.4): `am start`, `am finish`, `pm start`, `pm finish`, `weekly start`, `weekly finish`, `score`, `publish <run_id>`, `dry-run`, `status`; flags `--transcript`, `--rerun <reason>`, `--rehearsal`, `--now` (tests); puts the repository root and src/ on sys.path itself (python -I) |
| research/fy/code/fyl_config.json | times (am clock times; pm offsets from the close), Yahoo windows, caps, batch sizes, tool allowlist and parameter names, index ids, paths, universe floors, budgets, branches, commit allowlist |
| research/fy/code/fyl_common.py | config loader, paths, injected clock, deadlines from livecal, canonical JSON, sha helpers, exit codes |
| research/fy/code/fyl_universe.py | the weekly build (section 4) |
| research/fy/code/fyl_plan.py | the calls of a run (13.2) |
| research/fy/code/fyl_rh.py | transcript reader, decoder, matcher, validator, saver (13.3) |
| research/fy/code/fyl_yahoo.py | refresh, rebasing, attic, quarantine, earnings history, fallback prices, no-go windows (13.6) |
| research/fy/code/fyl_state.py | the forecast-only state read and its log (section 12) |
| research/fy/code/fyl_run.py | am and pm: state -> fy_model -> rows (9.2-9.4), hook, message -> staging |
| research/fy/code/fyl_files.py | staging, seal, ledger, append-only logs, recovery, lock and lease |
| research/fy/code/fyl_git.py | explicit-path commits, push, retries |
| research/fy/code/fyl_resolve.py | the outcome read and store (section 10) |
| research/fy/code/fyl_score.py | per-run scores, selloff log use, episodes, clusters, looks, promotion.json (section 11) |
| research/fy/code/fyl_hook.py, fyl_message.py | sections 16 and 9.10 |
| research/fy/code/fyl_world.py | synthetic world for dry-run and tests: raw tree, universe, Robinhood-shaped saves and transcripts, fake yfinance |
| research/fy/code/fyl_prompts/am.md, pm.md, weekly.md, watchdog.md | the scheduled prompts (D3 5.4-5.8 with these paths) |
| research/fy/code/fyl_sessions.json | sessions and half days from livecal, for the watchdog |
| research/fy/code/tests/test_fyl_rh.py | 19.2 parser, fixtures |
| research/fy/code/tests/test_fyl_yahoo.py | yahoo |
| research/fy/code/tests/test_fyl_state.py | merge, caps, the read log |
| research/fy/code/tests/test_fyl_hygiene.py | the ten proofs |
| research/fy/code/tests/test_fyl_universe.py | universe |
| research/fy/code/tests/test_fyl_run.py | deadlines, rows, degrade ladder (with fyl_fake_model) |
| research/fy/code/tests/test_fyl_files.py | files, seal, recovery, lock |
| research/fy/code/tests/test_fyl_git.py | git |
| research/fy/code/tests/test_fyl_resolve.py | resolve |
| research/fy/code/tests/test_fyl_score.py | score, clusters, promotion.json |
| research/fy/code/tests/test_fyl_message_hook.py | message and hook |
| research/fy/code/tests/test_fyl_cli.py | cli |
| research/fy/code/tests/test_fyl_e2e.py | e2e with the real fy_model and make_test_params (runs once part A has delivered) |
| research/fy/code/tests/fyl_fake_model.py | a deterministic stand-in with the exact 18.3 signatures and schemas |
| research/fy/code/tests/make_fyl_fixtures.py, research/fy/code/tests/fixtures/fyl/ | Robinhood-shaped fixtures with synthetic values |
| .gitignore | adds outputs/fy_dryrun/ and outputs/fy_rehearsal/ |

Neither part edits the other's files, conftest.py, guard.py, livecal.py or any file of model 1. Part B's unit tests use
fyl_fake_model.py (the same signatures and schemas, deterministic); test_fyl_e2e.py runs the real fy_model with
make_test_params once part A has delivered.

### 18.3 The interface (binding)

```python
# ---- research/fy/code/fy_model.py ----
SPEC_VERSION = "letf-live-1.0"
MODEL_VERSION = "fy-fc-1.0"
CMP_VERSION = "fy-cmp-1.0"
MODEL_GROUPS = ("broad", "sector", "single")
DATASET_GROUP_TO_MODEL = {"a_broad": "broad", "a_broad_other": "broad", "b_sector": "sector", "c_single": "single"}
PARAMS_JSON, PARAMS_NPZ, PARAMS_SHA          # research/fy/results/fy_forecast_params_v1.{json,npz->pools,sha256}

class ParamsError(Exception): ...

@dataclass(frozen=True)
class Params:
    doc: dict                                  # the parsed JSON of 6.12
    pools: Mapping[str, np.ndarray]            # pool_id -> float64 array (n, 2) of (zg, zc)
    sha256: str                                # full hex digest of the canonical JSON
    model_version: str                         # "fy-fc-1.0+p" + sha256[:8]
    param_hash: str                            # sha256[:16]
    cmp_version: str                           # "fy-cmp-1.0"
    synthetic: bool                            # True only for make_test_params
    def underlying_info(self, key: str, model_group: str) -> dict:
        """{"model_group", "enough_history": bool, "params_src": "dev_own"|"dev_peers+trailing_vol", "w_own": float}.
        A key absent from the fit gets the peer defaults of model_group."""
    def scored_set(self) -> list[str]          # S, in grid order
    def scoring(self) -> dict                  # doc["scoring"]
    def state_spec(self) -> dict               # doc["state"]

def load_params(json_path=PARAMS_JSON, npz_path=PARAMS_NPZ, sha_path=PARAMS_SHA) -> Params
    # recomputes the canonical sha256 and the npz sha256; raises ParamsError on any mismatch
def make_test_params(seed: int = 0) -> Params  # synthetic, schema-valid, synthetic=True; for tests and dry-run only
def exit_grid() -> pd.DataFrame                # schema E
def reaction_sessions(report_date: str, timing: str, sessions: Sequence[str]) -> list[str]
    # timing "am" -> [s]; "pm" -> [s+1]; "" or anything else -> [s, s+1]; sessions = NYSE sessions covering them
def next_reaction(entry_session: str, reports: Sequence[tuple[str, str]], sessions: Sequence[str]
                  ) -> tuple[float, bool]
    # -> (react_k: offset 1..31 of the earliest candidate at or after e+1, NaN if none; react_today: e is a candidate)
def filter_state(params: Params, underlying_key: str, model_group: str, R: np.ndarray, rfd: np.ndarray,
                 reaction: np.ndarray) -> dict
    # R: daily log total returns, oldest first, ending at the state's last session (T-1); 60 <= len(R) <= 1260
    # rfd: rf_t * d_t per session (live: the latest rf for every session, declared); reaction: bool mask, same length
    # -> {"h", "q", "ss62", "sigma_c_d", "n_used", "params_src", "start_rule", "flags"}; raises ValueError beyond caps
def forecast(params: Params, ustate: pd.DataFrame, funds: pd.DataFrame, calendar: pd.DataFrame, *,
             run_kind: str, entry_session: str, exits: pd.DataFrame | None = None, workers: int = 4,
             mu: float = 0.0) -> pd.DataFrame
    # schemas U, F, C in, FC out; run_kind "am" | "pm" | "dev"; mu must be 0.0 in v1 (the runner always passes 0.0)
    # deterministic; never raises for one underlying's failure (rows get "no_forecast:<Exception>")
U_COLUMNS, F_COLUMNS, C_COLUMNS, E_COLUMNS, FC_COLUMNS   # tuple[str, ...]: the schemas below, in order
def check_forecast_frame(fc: pd.DataFrame, funds: pd.DataFrame, exits: pd.DataFrame) -> None
    # raises ValueError on any violation of schema FC or of the invariants below; fyl_run calls it on every forecast
    # frame before writing; test_fy_contract.py runs it on fy_model's output, test_fyl_e2e.py on the fake's and the
    # real model's

# ---- research/fy/code/fy_scoring.py ----
FLOOR = 1e-4; INFORMATIVE_MAX = 0.98; CATEGORIES = ("TP", "STOP", "TIME")
def floor_renorm(P: np.ndarray, active: np.ndarray | None = None) -> np.ndarray
    # P (n, 3) in category order; floors active entries at 1e-4 and renormalizes over them; inactive stay 0
def informative(Pm: np.ndarray, Pc: np.ndarray, thresh: float = INFORMATIVE_MAX) -> np.ndarray   # bool (n,)
def row_scores(Pm: np.ndarray, Pc: np.ndarray, y: np.ndarray) -> pd.DataFrame
    # y int (n,) index into CATEGORIES -> columns ls_m, ls_c, d, brier_m, brier_c
def run_score(rows: pd.DataFrame) -> dict
    # rows: pair_id, informative, ls_m, ls_c, d, brier_m, brier_c -> {"d_run", "model_mean", "comp_mean",
    #   "brier_d_run", "brier_model_mean", "brier_comp_mean", "n_informative", "n_pairs"}  (equal weight per pair)
def resolve_path(fund_open, fund_high, fund_low, fund_close, entry_close: float, tp: float | None,
                 stop: float | None, hold_eff: int) -> dict
    # arrays for sessions 1..n on one price basis -> {"category": "TP"|"STOP"|"TIME"|"PENDING", "exit_k": int|None,
    #   "ambiguous": bool, "tp_gap": bool, "ruin": bool}; PENDING while n < hold_eff and no exit occurred
    #   order of 6.8; ruin is STOP when stop is set, else TIME (ruin flag True either way); NaN tp/stop = none
def selloff_days(vix: pd.Series, ratio=1.25, base=50, gap=5) -> tuple[list, list]   # (selloff days, episode starts)
def clusters(episode_starts: Sequence, sessions: Sequence, window: int = 30) -> pd.DataFrame
    # columns cluster_id, first_day, episode_starts (";"-joined)
def promotion_stat(d: np.ndarray) -> dict     # {"n", "mean", "sd", "t", "i_star", "t_loo"}
def look_decision(stat: dict, looks=(12, 18, 24, 36, 48), c=2.5, harm=-2.5) -> str
    # "not_a_look" | "continue" | "promote" | "harm_stop" | "ended"
def false_promotion_sim(n_rep: int, seed: int = 20261218) -> float
```

Schema U (`ustate`, one row per underlying; built by fyl_state, stored in the am's state_snapshot.json):

| Column | dtype | Definition |
|---|---|---|
| underlying_key | str | data-set key or stock ticker |
| model_group | str | broad, sector, single |
| asof | str (date) | the state's last session (T-1) |
| n_hist | int | sessions passed to filter_state |
| h, q | float | filter_state's h and q: the model state for session e (daily, log units) |
| ss62 | float | sum of the last 62 squared daily log returns through asof |
| sigma_c_d | float | comparator daily vol through asof (63 sessions) |
| partial | float | pm: log(1 + u_ret_today); NaN in the am |
| react_today | bool | e is a reaction-session candidate |
| react_k | float | next_reaction's offset, NaN if none |
| earn_status | str | confirmed, unverified, none_found, not_single |
| rf | float | annual decimal, latest |
| n_paths | int | 20000 or 10000 |
| flags | str | runner flags carried to rows (";"-joined) |

Schema F (`funds`): ticker (str), underlying_key (str, in U), L (int in {-3, -2, 2, 3}), c (float, annual decimal),
cost_side_bps (float, 10.0).

Schema C (`calendar`): k (int 0..30), session (str date; k = 0 is e), d (float: calendar days from the session to the
next session / 360), half_day (bool). 31 rows from livecal.

Schema E (`exit_grid()`, 55 rows in this order: tp outer, stop middle, hold inner, then the thru row): exit_id (str),
tp (float, NaN = none), stop (float, NaN = none), max_hold (int), earn_cut ("pre" or "thru"), headline (int 0/1),
in_S (int 0/1).

Schema FC (forecast output, one row per fund x applicable exit, in funds order then grid order; `_thru` only for
model_group single):

| Columns | dtype | Definition |
|---|---|---|
| ticker, underlying_key, L, exit_id, tp, stop, max_hold, earn_cut, headline, in_S | as F and E | identity |
| hold_eff, n_paths | int | 6.10 |
| p_tp_m, p_stop_m, p_time_m, e_hold_m, e_ret_m, e_xlr_m, r_q05_m, r_q25_m, r_q50_m, r_q75_m, r_q95_m, p_ruin_m, p_tp_gap_m, p_ambig_m, p_slip10_m, e_overshoot_m, tau_tp_m, tau_stop_m, sigma_m | float | the model, 6.10 |
| the same 19 names with suffix _c | float | the comparator |
| be_mu_m, be_mu_c, drag_vol_hold, drag_carry_hold, drag_hold, hurdle_u_hold, tp_u_move, stop_u_move | float | 6.10 |
| model_flags | str | earn_block, earn_unknown, params_peers, short_history, n_10k, no_forecast:<reason> (";"-joined) |

Invariants (tested on both sides): p_tp + p_stop + p_time = 1 within 1e-9 per engine; p_tp = 0 without a take-profit;
p_stop = 0 without a stop; hold_eff <= max_hold; hold_eff = 0 rows have NaN forecasts and earn_block; no other
column, no index, float64 for floats.

### 18.4 The runner's CLI (part B; `/home/user/.venv-edge/bin/python -I research/fy/code/fyl_ctl.py <command>`)

| Command | Does | Writes |
|---|---|---|
| `am start` / `pm start` / `weekly start` | session and deadline checks, hygiene self-check, lock, plan; prints the calls | data/raw/letf/live/runs/`<run_id>`/plan.json |
| `am finish --transcript <path>` | parse and save the calls; Yahoo refresh; state; forecasts; rows, hook, message; stage; seal; publish; then resolve and score | everything of 9.1 for the run; scores |
| `pm finish --transcript <path>` | parse and save; state from the am snapshot and the quotes; forecasts; stage; seal; publish | the pm's files |
| `weekly finish --transcript <path>` | save fundamentals; refresh candidates; earnings history; universe build; DEV-slice check (`fy_fit.py check-slices`); gzip old raw saves | outputs/fy/universe/`<monday>`.* |
| `score [--through <date>]` | resolve due rows; per-run scores; selloff log use; clusters; promotion.json at a look | letf_scores.csv, promotion.json, the closed store |
| `publish <run_id>` | commit and push a sealed run that is not yet pushed | git |
| `dry-run [--kind <am or pm>] [--date <T>] [--model <fake or real>]` | a whole am or pm on fyl_world's synthetic world: no network, no Robinhood, no Yahoo, no git | outputs/fy_dryrun/ only (git-ignored) |
| `status` | lock, lease, last runs, unsealed or unpushed runs | nothing |
| flags | `--rerun <reason>` (5.3, 14); `--rehearsal` (real read-only calls, outputs/fy_rehearsal/, no commit); `--now <ISO>` (tests only) | |

Exit codes as section 14. Every command prints one JSON object on its last line: {"status", "run_id", "exit",
"calls" or "retry" when relevant, "message_path" when a message was written}.

---

## 19. Tests

All synthetic: `cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests -k "fy_ or fyl_"`.
No network (fake yfinance), injected clocks, the existing conftest isolation of FINALISTS and the trial registry.
Slow tests are marked `slow`.

### 19.1 Part A

| Test | Content |
|---|---|
| T1 mapping | the fund path equals letf_engine.fund_path and letf_data.synth_path to 1e-12 for L in {2, 3, -2, -3} |
| T2 one barrier | GBM, L = 1, c = rf = 0, phi_g = 0, kappa = 1, take-profit only: the closed form; N = 200,000, abs(z) <= 4 |
| T3 two barriers | with a test switch monitoring the stop by the bridge minimum in 78 sub-steps: theory_letf.two_barrier |
| T4 production rules | GBM, L in {2, 3, -2, -3}, phi_g > 0, gap fills, bridge touches, close stops, tie rule: an exact quadrature on a grid of the fund's log level; p_tp, p_stop, p_time, E[R], quantiles at H = 5 and 30 |
| T5 close stop | stop only: the BGK-shifted closed form within 0.01 |
| T6 Wald | zero log drift, L = 1, no costs, every exit: E[log(F_tau / F_e)] = 0 |
| T7 exact mean | synthetic FHS pools: mean of 1 + r = 1 + rf d per session within Monte Carlo error; K tables within 1e-9 |
| T8 carry | be_mu, drag_hold, hurdle_u_hold, tp_u_move against D2 4.2's worked table and theory_letf_s2_breakeven.csv |
| T9 coherence | touch(+20%) implies touch(+10%) per path and session; p_stop falls from 15% to 25% |
| T10 earnings | reaction_sessions and next_reaction cases (am, pm, unknown, report on e); hold_eff and earn_block; variance-neutral updates; jump scale k s^alphaE in distribution |
| T11 calendar | forward accrual (Fridays carry 3), half-day scaling, closures |
| T12 floor and ruin | a -40% day on 3x and a +50% day on -2x wipe the fund; ruin before a touch; R = -1 |
| T13 recovery | simulate the fitted model at DEV lengths, refit: (alpha, gamma, beta, phi) within 2 standard errors |
| T14 reproducibility | the same inputs twice, 1 and 4 workers, chunked and whole: identical frames; model and comparator streams independent |
| T15 contract | FC schema, dtypes, order and invariants of 18.3 for am and pm; filter_state caps and start rules; pm update equals filtering the partial as a return |
| T16 params | canonical hashing; load_params refuses a one-byte change in the JSON or the npz; model_version format; synthetic flag |
| T17 guarded fit | a tripwire records every guard.check_window and guarded-loader call of fy_fit and fy_calib on a synthetic data tree: no end after 2018-12-31, no live_forward, FINALISTS.json never created |
| T18 scoring | floor_renorm, informative, row_scores, run_score's pair weighting; selloff_days equals scoreedge.selloff_days on synthetic series; clusters with window 30; promotion_stat and t_loo; look_decision at 11, 12, 48 and 49 clusters |
| T19 resolve_path | equals letf_engine._find_exit's category and exit session on random synthetic paths; the tie and gap cases |
| T20 false promotion (slow) | false_promotion_sim(100,000) within 0.5 points of 2.7% |
| T21 timing (slow) | gate G3 |

### 19.2 Part B

| Test | Content |
|---|---|
| parser | envelopes (inline, parts, saved-file notice, missing saved file); is_error, error key, truncated JSON; matching (exact, reordered, mismatched, before plan time, two runs in one transcript); retries and `_r` files; subagent and compaction files; a non-allowlisted tool -> 20; per-tool validation; decoder equal to earnings_pit._results on every fixture; never overwrite; MANIFEST lines |
| fixtures | make_fyl_fixtures.py keeps real shapes with synthetic values: no numeric string of the source survives, no foreign key, no digit string of 8 or more characters |
| yahoo | append; reverse split -> full download, attic, equal returns; common-factor mismatch; quarantine; batch retries; new fund; ticker reuse; injected clock: no batch at 06:05, 07:19, 16:41, 17:49, batches at 07:21, 14:55, 17:51; the 5-minute budget; atomic writes |
| merge | split bases spliced without a jump; stale Yahoo; missing T-1; interpolated bar ignored; dividend total return within 2e-4; suspect_jump; source_conflict; halted funds; the 60-session floor; split today; close_revised |
| hygiene (the ten proofs of D3 2.6) | end-to-end tripwire on a synthetic world through 2027-03 (no guarded call past DEV_END, no live_forward, holdout log not grown, FINALISTS never created); import graph (12.4); raw-read lint; caps (2,000 sessions in, exactly 1,260 read and logged); one log line per read call with true first and last dates; output whitelist and forbidden fragments (pnl, cagr, sharpe, hit_rate, win, equity, cum_ret, perf, realized); canary returns planted in the world appear in no committed file or message; no look-ahead (bars after the cutoff change nothing); check_window signature, DEV_END and HO_END pinned; fyl_resolve refuses dates on or before 2026-11-27 and rows not due |
| universe | floors, median ADV, price, seasoning, capacity, pair-leader ties, groups, tags, cross_asset exclusion, near_floor, halted |
| files | every output's columns, order and types; unique forecast ids; crash injection at each seal step (roll forward or quarantine, nothing lost or doubled); append-only refusal on a changed byte; ledger chain; idempotent finish; reruns with supersedes; reruns after the deadline refused; two-process lock; lease takeover; the 80% seal floor |
| deadlines | a pm at 15:36 writes nothing; compute crossing 15:50 stops before writing; an am at 08:21 is a quiet one-line stop; 2026-12-24 (12:15, 12:35, 12:50; the 14:53 start is quiet); 2026-12-25 quiet; UTC times on 2027-03-15 and 2027-11-08 |
| git | in a temporary repository with a bare remote: explicit paths only, stray staged files stay uncommitted, data/raw never staged, index.lock retries without deleting, both branches pushed, non-fast-forward -> 20, two failures then success; model 1's dirty scope clean after a dry-run |
| resolve | gap TP, touch, close stop, same-session tie (ambiguous), time exit, earnings cut via the logged hold_eff, split and distribution in the window, unsettled bars wait, Yahoo after two final sessions, void cases, bar_conflict; the store holds no price or return column and is git-ignored |
| score | log score with the floor, Brier, pair weighting; letf_scores.csv columns only; a run's row only when complete; corrections append; selloff_log-driven episodes and clusters; promotion.json holds only counts at 11 clusters and the look at 12 |
| message and hook | at most 8 lines, the fixed closer, banned words, no dollar amounts; the hook's v1 output pinned; forecast columns unchanged by the hook |
| cli | am, pm, score and dry-run on the synthetic world; exit codes; `--rehearsal` writes only outputs/fy_rehearsal/; prompts name only allowlisted tools and say "never place, change, review or cancel an order" and "never commit data/raw"; fyl_sessions.json equals livecal |
| e2e (integration) | the full dry-run with the real fy_model and make_test_params |

---

## 20. Go-live and open items

Go-live checklist (all before the first live row):
1. Part A: fy_earnings_dev, the calibration fit, the study, gates G0-G5 passed, the final fit, the parameter file and
   its sha256; the orchestrator commits them.
2. Part B: every test passes; a dry-run with the real model passes; fixtures captured outside the production windows;
   the quote-batch size of 75 confirmed (else 20 in fyl_config.json).
3. Two clean rehearsals (`--rehearsal`, real read-only calls, outside 06:00-07:20 and 16:40-17:50, on two weekdays);
   timings within section 15. Since A1 (P2) a rehearsal builds and reads its own universe snapshot: run
   `weekly --rehearsal` first; it does not wait for step 4. Since rounds 1 and 2 of the review of A1 (section 21):
   - Start from an empty rehearsal tree. The dry run's tree was moved to
     outputs/fy_dryrun/2026-12-18_dryrun_rehearsal/ on 2026-12-18 (HO-1). Between rehearsal 1 and 2 keep the tree,
     or move it the same way into outputs/fy_dryrun/ (git-ignored; any other name would be committable and holds real
     Robinhood saves) with a line in the read log.
   - `weekly --rehearsal` on a weekday builds the snapshot of that day's week (HO-2): on Friday 2026-12-18 it is the
     weekly of Saturday 2026-12-12 (snapshot 2026-12-14), on Monday 2026-12-21 that of 2026-12-19 (snapshot
     2026-12-21); `--date <Saturday>` gives the same.
   - The deadlines bind a rehearsal: an am only in 07:31-08:20 ET (later it exits 30), a pm from 14:53 ET until its
     no-start time (15:35 ET). Rehearsal 1 on 2026-12-18 is therefore the weekly and the pm (a pm without its am
     snapshot makes the am's calls too); the am leg is rehearsed in its window on Monday 2026-12-21 with rehearsal 2,
     the only am rehearsal before the first live rows of 2026-12-22 (the owner accepts this or moves the first live
     day). A sealed rehearsal run reads "already sealed (rehearsal, not pushed)"; `--rerun <reason>` runs it again.
   - Rehearsal 2's weekly comes first and has finished before Monday's am starts (round 2, R1-1): run
     `weekly --rehearsal --date 2026-12-19` (snapshot 2026-12-21) on Saturday 2026-12-19 after the live weekly of
     step 4 has finished (the two share the run lock; the rehearsal then reads the bars that build refreshed), or on
     Sunday 2026-12-20, or, as a fallback, on Monday 2026-12-21 from 07:20 ET with the am started only after
     `weekly finish` has returned (the dry run's weekly finish alone took 626 s, 14 minutes from plan to finish, so
     a weekly started at 07:20 ends at about 07:31-07:34; the am's no-start time is 08:20). Never inside 06:00-07:20
     or 16:40-17:50 ET: the weekly makes Robinhood calls and Yahoo requests. An am started while `weekly finish`
     holds the run lock exits 20 ("locked by ..."); one started before the week's snapshot exists reads the kept
     tree's 2026-12-14 snapshot (7 days old: the warning `universe_old`) or, on a moved tree, none (exit 20, "no
     universe snapshot ..."). A rehearsal run whose manifest carries `universe_old` is not clean.
   - After each rehearsal, append one line to research/fy/results/live_state_reads.jsonl by hand (H9, HO-4): the
     rehearsal's runs, outputs/fy_rehearsal/live_state_reads.jsonl (and live_resolution_reads.jsonl if present) with
     the line range added and its sha256, as line 23 did for the dry run.
   - The run's own thread makes no Robinhood call but the plan's between start and finish, and starts no agent that
     makes one (HO-7, as narrowed in round 2): a non-allowlisted Robinhood tool there stops finish with exit 20. The
     run's own threads are the transcript named on the command line (or picked by default), the files that hold the
     run's planned calls, and the agents these start between plan and finish. Other streams (another workflow's
     agents, agents started before the plan, other sessions) no longer stop it; their such calls are listed in the
     run's save report (data/raw/letf/live/runs/<run_id>/save_report.json; a rehearsal's is under
     outputs/fy_rehearsal/live/runs/<run_id>/) (`outside_run`). A rehearsal driven by hand from the main session is that
     session's thread: keep its own Robinhood work out of start to finish (e.g. 14:53-15:20 ET).
4. The first weekly build and Yahoo earnings history, run by hand.
5. The orchestrator creates the scheduled tasks of 5.1 (am, pm, weekly; a half-day one-shot at 11:53 for each day in
   livecal.HALF_DAYS, the first 2026-12-24 if the runs start before it; optionally the watchdog) and tells the
   owner which windows of model 1's session to keep free.

Open items for the orchestrator (O1-O3 decided 2026-12-18, amendment A1 in section 21):
- O1 (rule 1): live scoring needs exit categories of live forecasts. Section 10 confines them to a closed store of
  categories (no returns, no prices) read only by the proper-score code. **Confirmed by the orchestrator on
  2026-12-18 (A1).** The code enforces it: fyl_config.json key `o1` with `confirmed` true; without it every path that
  resolves or scores a live row stops with exit 20. Forecasting never waited for it.
- O2 (rule 2): c comes from letf_costs.csv; for most pairs it rests on post-2018 fund data. **Decided 2026-12-18
  (A1): the table (the default, `cost_source` = `table`), shared by both engines and by the engine of the frozen
  rules.** The fallback stays documented: `cost_source` = `dev` in fyl_config.json gives c = `c_dev` from the
  parameter file (6.12).
- O3: the promotion constant 2.5 at five looks is stricter than the owner's 2 at one look. **Decided 2026-12-18 (A1):
  the rule stays as specified (t and leave-one-out t >= 2.5 at the looks of 12, 18, 24, 36 and 48 clusters).** At
  each look only, promotion.json also reports the owner's literal rule (t >= 2 at the first look) as an alternative
  reading, the skewness and lag-1 autocorrelation of the cluster scores, voids by reason, and calibration-in-the-large
  by fund direction (A1, O3).
- O4: letf_data.YAHOO_BLACKOUT still holds the closed edge windows; v1 does not depend on it. Reducing it is a separate
  data-layer change.

Known limits: not modeled in either engine: fund tracking noise, premiums and discounts, cost changes, swap resets,
index changes, distributions inside the hold, intraday stops, shocks beyond the DEV pools' extremes; the comparator
has no earnings layer; the live state uses the proxy ETF's returns where the fit used the index's; promotion is
years away by construction. (Resolution measures every row on the fund's NAV total return since A1, P8, as corrected in its
round 1, so a distribution inside the hold no longer moves a row's measured exit; the forecasts still do not model
it.)

---

## 21. Hygiene record of this specification, and amendments

Written 2026-12-18 between about 03:20 and 04:10 ET (08:20-09:10 UTC), outside every production window. Read: the three designs,
LETF_DATA.md, ENGINE_LETF.md, THEORY_LETF.md (the header, section 4, the episode and regime sections), LEARNED.md
section 0, research/edge/README.md, guard.py, letf_data.py (loader signatures and underlying_frame), letf_engine.py
and theory_letf.py signatures, scoreedge.py and livecal.py signatures, rh_bars.py, earnings_pit.py, universe.py,
the existing tests' conftest. Metadata of research/fy/results/letf_universe.csv (columns; counts of group, status,
leverage and underlying keys; the d_gold rows' descriptive fields) and letf_costs.csv (columns; counts of own_basis,
family and cost-rule kinds); one line in research/fy/results/live_state_reads.jsonl records these reads. No price,
return, volume or asset value was used; no guarded loader was called; no fit, no Yahoo or Robinhood call, no
performance of anything was computed. Nothing was committed.

Amendments: A1 (2026-12-18, with its rounds 1 and 2 after the reviews of the same day), below. Where an amendment
and an earlier section disagree, the amendment binds.

### Amendment A1 (2026-12-18): the dry run's problems P1-P10 and decisions O1-O3

Written 2026-12-18 from about 08:25 ET by the implementer of the go-live fixes, outside model 1's windows. Sources:
LIVE_LETF_TRIGGERS.md section 7 (the dry run's problems P1-P10) and the orchestrator's decisions of 2026-12-18. Each
change was made test-first: the test was written, seen to fail on the code of the dry run, then the code was fixed.
Tests named below are in research/fy/code/tests/ (test_fyl_a1.py end to end on the synthetic world; test_fyl_basis.py
for the price basis; test_fyl_rh.py and test_fyl_score.py for the parser and the scorer).

**Decisions.**

- **O1, confirmed by the orchestrator.** Live scoring may resolve logged live rows into exit categories kept only in
  the closed store under data/raw (never committed), read only by the proper-score code. Committed outputs carry the
  proper scores (log score, Brier) of each complete run and the counts the looks need; never a return, a price, a hit
  rate, a category or a count of categories, and nothing between looks (11.5). The confirmation is also a gate in the
  code: fyl_config.json holds `"o1": {"confirmed": true, "date": "2026-12-18", "by": "orchestrator", "ref":
  "LIVE_LETF.md 21 A1", ...}`. When the key is missing or `confirmed` is anything but the boolean true, every path
  that resolves or scores a live row (one whose run manifest does not record `synthetic` true) stops with exit 20 and
  the reason "live scoring refused: ... O1 is not confirmed": the `score` command, and the am's score phase. The am is
  sealed and published before its score phase; a refused score phase makes am finish exit 20 with that reason
  (`score.refused`) and resolves nothing (round 1, HO-5: the refusal has its own ops row, exit 20, phase `score`,
  and am.md step 3 replies the sealed message when finish exits 20 with a `message_path`). Supersedes the O1 item of section 20 ("until then ... synthetic data
  only"). Tests: test_o1_gate_refuses_live_rows_without_the_confirmation, test_o1_gate_passes_when_confirmed_and_for_
  synthetic_rows, test_o1_key_is_confirmed_in_the_committed_config, test_p7_am_score_phase_and_score_command_follow_
  the_o1_key (missing, false, confirmed).
- **O2.** c comes from letf_costs.csv (the default, `cost_source` = `table`), shared by both engines. No code change;
  the manifest now lists letf_costs.csv among the files read (P9).
- **O3.** The promotion rule stays as specified in 11.4 (t and leave-one-out t >= 2.5 at the looks of 12, 18, 24, 36
  and 48 clusters). At each look, and only there, the look's entry in `looks_done` of promotion.json also carries:
  `owner_literal` (at the first look only: the owner's literal rule, t >= 2 at 12 clusters, on the same t; `rule`,
  `t`, `met`; reported as an alternative reading, it decides nothing); `skew` (m3 / m2^1.5) and `acf1` (lag-1
  autocorrelation) of the look's cluster scores in cluster order (statistics review O2); `voids` by reason (clusters
  up to the look's last without a score: `no_record`, `no_score`; and the VOID rows of the look's record runs by
  void_reason; statistics review O6); `calibration_by_direction` (over the informative rows of the look's record runs
  that have a category, for long funds, L > 0, and inverse funds, L < 0: n and calibration-in-the-large as
  `forecast_minus_observed`, for the model and the comparator and each of TP, STOP and TIME the mean forecast minus
  the observed share, > 0 when the engine over-forecasts the category; the share itself is a hit rate and is never
  written, nor are the mean forecasts it would follow from (O1); statistics review O1). Nothing of this is
  computed or written between looks. Adds to the list of what a look writes in 11.5. Tests:
  test_look_extras_only_at_a_look, test_look_extras_owner_literal_only_at_the_first_look.

**Changes.**

- **P1 (parser; supersedes 13.3 step 3).** fyl_rh decodes both envelopes in which the harness hands over a large
  result: "... Output has been saved to <path>.txt" and the persisted-output form ("Output too large (91KB). Full
  output saved to: <path>.txt" plus a preview, inside persisted-output tags). Only the notice's first line is read
  for the path; the preview, JSON or not, is never parsed or used. The patterns are in fyl_config.json
  (`rh.saved_file_patterns`). The folder check is unchanged and covers both: an absolute .txt path with no '..'
  step, which, as written and with every symlink resolved, lies in a tool-results folder of the transcript's
  project folder; no other path is opened. A required call whose result cannot be decoded fails its attempt: exit 3
  with the call in `retry`. An optional call (the weekly's FU fundamentals) that is lost is never silent: the
  warning `rh_optional_lost` (k, tool, reason) goes to the manifest and the ops log of an am or pm, and to the
  weekly's ops report (`action_needed`), ops log and universe JSON. Fixtures rh_12 (historicals) and rh_13
  (fundamentals, a preview that is not JSON) hold the persisted form. Tests: test_decoder_reads_both_saved_file_
  envelopes, test_persisted_preview_is_never_read_for_a_path, test_decoder_path_rules,
  test_lost_calls_required_retry_and_optional_warn, test_p1_optional_call_lost_in_an_am_warns_in_manifest_and_ops_log,
  test_p1_weekly_fundamentals_lost_reach_the_ops_report_universe_and_ops_log.
- **P2 (rehearsal).** `--rehearsal` reads and writes its own universe snapshot under
  outputs/fy_rehearsal/fy/universe/ (built by `weekly --rehearsal`) and never reads outputs/fy/universe/; no outside
  driver is needed. The rule of section 19 stands and is tested end to end (weekly, am, pm through the CLI): a
  rehearsal writes only under outputs/fy_rehearsal/ (its outputs in fy/, its live tree in live/, its read logs),
  nothing under outputs/fy/ and nothing under data/raw but the run lock it shares with the scheduled runs
  (data/raw/letf/live/fy_run.lock, so the two never overlap); Yahoo downloads are not applied. Without a rehearsal
  snapshot a rehearsal am or pm stops with "no universe snapshot in outputs/fy_rehearsal/fy/universe: run the weekly
  build first (weekly --rehearsal)". Messages name the rehearsal folder (P10). Round 1 (HO-2): a weekly dated on a
  weekday (a rehearsal, a by-hand rebuild after a failed Saturday build) is the weekly of the Saturday on or before
  that day, so it builds the snapshot of that day's week (fyl_universe.saturday_on_or_before), never the next
  Monday's. Test: test_p2_rehearsal_weekly_am_pm_on_their_own_snapshot.
- **P3 (weekly).** weekly finish sends Yahoo the proxy tickers from fyl_universe.proxy_of (fyl_universe.yahoo_proxies),
  never letf_universe.csv's `underlying_proxy` text; only symbols that look like tickers go out. Test:
  test_p3_weekly_sends_yahoo_tickers_never_proxy_text (no ticker with a space, a parenthesis or a lower-case word).
- **P8 (price basis; supersedes 10.1's "adjustment all" read, 10.3, the am row of the 13.2 table and 13.5's
  comparison of Robinhood returns).**
  - Robinhood's get_equity_historicals takes adjustment_type `none` (raw), `split` (split-adjusted, no dividend
    adjustment) or `all` (split plus distributions, applied additively: every bar before an ex-date is shifted down
    by the distribution). One read-only check on 2026-12-18 (TECL, HIBL and SPY day bars, 2026-11-01 to 2026-12-18,
    `split` and `all`) confirmed it: split minus all is constant before 2026-12-10 (TECL 19.561621, HIBL 5.757650,
    the same on open, high, low and close) and 0 from that day; SPY 0 throughout.
  - 13.2: after H1.. the am makes S1.., the same symbols, start and end with adjustment_type `split`
    (fyl_config.json `rh.price_basis.split_adjustment`), required, in the same one message; so does a pm without its
    am snapshot (it makes the am's calls). Section 15: the calls of one message run together, so the calls step
    stays at about 5-10 s (bound 60); saving the extra files adds 1-2 s; the dry run's am had 7 calls, an am now has
    10 (three historicals chunks on each basis, IX, E1-E3).
  - fyl_basis: the split bars are the price basis (raw prices, split-adjusted); D_k = the step at ex-date k of
    (split close - all close); the two bases must hold the same dates and fit the additive shape (equal steps on
    open, high, low and close, tolerance `dist_tol` 1e-4), else the symbol has no Robinhood basis on that call.
  - Merge (13.5): Robinhood's returns are total returns on the split basis, (P_t + D_t) / P_{t-1} - 1, the
    convention of Yahoo's (close + dividend) / previous close - 1, so a distribution no longer raises
    source_conflict and the merge compares like with like. On a session where Robinhood shows a distribution that
    Yahoo's dividend column lacks (HIBL's), Robinhood's return is used, the warning `yahoo_dist_missing` names the
    symbol, and the fund's `dists` in the snapshot carry it. Round 1 (P8-2): `yahoo_dist_missing` only when Yahoo's
    dividend is absent (at most `dist_tol`); where both state one with amounts that differ beyond
    `yahoo_dist_rel_tol` (an ADR: Robinhood's step is the dividend net of withholding, Yahoo's the gross one; TSM
    2026-12-10, 0.837 against 1.06), Yahoo's gross return stays (the DEV basis), the sources are compared on Yahoo's
    amount (no source_conflict from it), and the warning is `yahoo_dist_differs`. The split factor between two saved calls (13.5, second
    way) compares split bars with split bars. The fund's last close from Robinhood is the split (raw) close.
  - A missing S result: it is a required call, so exit 3 and one retry; if it is still missing the am goes on with
    the Yahoo-only state (flag `no_rh`, warnings `no_rh` and `rh_basis_missing`, manifest warning `rh_missing S<i>`),
    never on the additive bars alone.
  - Resolution (10.1, 10.3; as corrected in round 1, P8-1): every row is measured on the fund's NAV total return,
    the event of the forecasts (6.7: F_t = F_{t-1} (1 + L r_t - k_t), distributions not modeled; decision 12), from
    the fund's actual close of the entry session T (the split close). A price X (open, high, low or close) of session
    s has the level level_{s-1}(close) x (X + D_s) / P_{s-1}, D_s = 0 off ex-dates (fyl_basis.tr_affine): a
    distribution is added back on its ex-date session and reinvested at that session's close. An ex-date on T is not
    applied (T's close is already ex); one on the exit session is; several compound. (A1 first used
    f_k = 1 - D_k / P_{k-1} on raw prices, a level P_s / (P_T x the product of f_k), which reads an ex-date NAV move m
    as m / (1 - D_k / P_{k-1}) and leaves every later level off by the same factor: with TECL's 2026-12-10 amount
    (19.56) on a price of 120 (a share of 0.163) a +8.5% high read +10.2%, a false take-profit at 10%. It agreed
    with the NAV total return only on ex-dates without a move. Nothing was resolved on it.) Splits inside the hold
    keep the rules of 10.2. Robinhood: per am run, a symbol
    counts only when both bases hold it and start on or before its window; a run with one basis is skipped for it (an
    older run, else Yahoo after two final sessions, else the row waits); the `all` bars are never used alone. Yahoo:
    its bars with its dividend column ((close + dividend) / previous close compounded, as before A1), with
    Robinhood's distribution, as a share of the previous close, on the sessions an am save covers. A row that starts
    on Robinhood and needs Yahoo later is chained on Robinhood's level (src rh+yahoo); a row whose entry close is
    Yahoo's (Robinhood holds no real bar of T) stays on Yahoo. bar_conflict compares the two sources on the same
    basis. distribution_in_window is still flagged. The score result names the funds without a basis on both
    (`basis_missing`, tickers and reasons only; round 1: "the saves start after <date>" when both bases were saved
    but start late, P8-3; printed by `score` and at the top of am finish's result, HO-6).
  - Tests: test_tecl_like_distribution_is_the_step_of_split_minus_all, test_several_ex_dates_and_one_after_the_last_
    bar, test_inconsistent_bases_are_refused_never_used, test_combine_needs_both_bases_and_never_falls_back_to_all,
    test_factors_keep_a_distribution_neutral_path_flat, test_merge_tecl_like_no_source_conflict,
    test_merge_hibl_like_yahoo_without_the_distribution_takes_robinhoods_return,
    test_am_plan_fetches_split_bars_beside_all_bars, test_resolution_tecl_like_distribution_inside_the_hold,
    test_resolution_several_ex_dates_in_one_hold, test_resolution_ex_date_on_the_entry_session_is_not_applied,
    test_resolution_ex_date_on_the_exit_session_is_applied, test_resolution_without_split_bars_waits_never_on_the_
    additive_basis, test_resolution_hibl_like_yahoo_without_the_distribution_no_bar_conflict,
    test_resolution_split_inside_the_hold_keeps_the_10_2_rules, test_p8_am_fetches_both_bases_and_distributions_raise_
    no_conflict, test_p8_missing_split_call_retries_then_never_uses_the_additive_bars,
    test_p8_pm_without_its_am_snapshot_makes_both_calls, and the opt-in test_dry_run_saves_show_the_additive_basis
    (FYL_DRYRUN_SAVES_CHECK=1; reads the dry run's saves read-only, since round 1 under
    outputs/fy_dryrun/2026-12-18_dryrun_rehearsal/live/rh/, and logs the read). The synthetic world (fyl_world) can give funds distributions (`fund_dists`: SPXL TECL-like, SOXS HIBL-like,
    missing from Yahoo's column); the default world has none.
- **P4 (13.5; adds to 9.9).** A fund that fails the identity check (`suspect_jump`) gets no forecast: its wide row
  stays, flagged `suspect_jump` and `no_forecast:suspect_jump`, with empty forecast columns and `scored` 0; it has no
  forecast-log row, and its grid rows have in_S 0. Its underlying's other funds are forecast. It counts as a pair
  leader without a forecast for the 80% seal floor. 9.9: `suspect_jump` joins the flag list after `source_conflict`.
  Test: test_p4_suspect_jump_fund_gets_no_forecast_and_stays_out_of_log_and_scored_set.
- **P5, P6.** Unchanged (by design; the am stays at 07:31).
- **P7.** The O1 gate above.
- **P9 (9.5).** The manifest's `inputs.files` lists every file the run read: path, full sha256, the first and last
  date and the rows read, and the purposes; one entry per version of a file (the Yahoo refresh reads a bars file
  before appending to it and the state reads it after: two entries). It covers the Robinhood saves read, the
  universe snapshot (csv and json), letf_universe.csv, letf_costs.csv, thesis_flows_members.csv, Yahoo's bars files,
  rates.parquet and vix.parquet, the earnings history, the am snapshot (pm), Yahoo's intraday file (pm fallback) and
  the three parameter files (purpose `params`, no dates). Every file of the run's lines in live_state_reads.jsonl is
  in it, with a matching sha256. `inputs.robinhood` entries also carry `file`. The score phase's reads are in
  live_resolution_reads.jsonl (the manifest is written before it). Tests: test_p9_am_manifest_inputs_list_every_
  file_read, test_p9_pm_manifest_lists_the_am_snapshot_and_quotes.
- **P10 (13.4, 9.10) and L4.** One quote state per row: `no_live_quote` when the fund's px_ref or its proxy's is the
  previous close, else `stale_quote` when either is a mid; a pm row on prev_close never also carries stale_quote.
  Message line 5 stays within 200 characters (fyl_config.json `message.line5_max_chars`): up to three
  networking/optics leaders, then the funds with earnings in the hold as far as they fit, then "+k more". Line 7 names
  the run's own folder (outputs/fy_rehearsal/fy/runs/ in a rehearsal). L4: when the newest universe snapshot on or
  before T is more than 6 calendar days older than T (`run.universe_old_days`; round 1, HO-3: A1 had 9, which left
  the Monday to Wednesday runs after a missed build silent; on a session, more than 6 days is exactly a snapshot
  from an earlier week than T's), the manifest gets the warning
  `universe_old` and line 6 the note "(snapshot <d> days old)" after the universe counts; `inputs.universe` carries
  `age_days`. This closes known limit L4. Tests: test_p10_pm_row_on_prev_close_carries_no_live_quote_only,
  test_p10_message_line_5_stays_within_200_characters, test_p10_universe_snapshot_from_an_earlier_week_warns (named
  test_p10_universe_snapshot_older_than_nine_days_warns before round 1).

**Prompts.** A1 changed no prompt file: the S calls are get_equity_historicals calls, which the prompts already
allow, and the prompts make every call of the plan in one message. Round 1 changed am.md step 3 (HO-5, below): exit
20 with a `message_path` (the am sealed and published, only its score phase refused) is told in one line and then
steps 5 and 6 run (publish if not pushed, reply the message). LIVE_LETF_TRIGGERS.md section 3 holds the new text,
40 lines, sha256 9fabbe9ed238fe48ddb60fe6475709b89d7673e0996c03fa8d474b6293759747; sections 4 and 5 (pm, score)
stand.

**Hygiene record of A1.** One read-only Robinhood check (two get_equity_historicals calls in one message, 13:15:10Z
to 13:15:21Z, 08:15 ET; nothing saved under outputs/ or data/raw), recorded by hand in
research/fy/results/live_state_reads.jsonl (lines 25-26); the opt-in test read the dry run's three historicals saves
and the stored TECL and HIBL bars (line 27). No Yahoo request, no fit, no guarded loader, no performance of a rule or
of holding a fund. The frozen parameter and calibration files, fy_fit.py, fy_model.py, guard.check_window, model 1's
files, PREREG_LETF.md and prereg_drafts/ were not touched; FINALISTS.json does not exist; nothing was committed.

**Round 1 after the review of A1 (2026-12-18, from about 10:00 ET).** The review's findings, each confirmed and fixed
test-first (the test seen to fail on the A1 code, then passing), except HO-4 and HO-7 (procedure):

- **P8-1 (blocker): resolution on the NAV total return.** See the P8 resolution item above. fyl_basis.adj_factors is
  replaced by fyl_basis.tr_affine (levels a_i (X + d_i)); fyl_resolve uses it for Robinhood (split bars, D from the
  two bases), for Yahoo (its dividend column, Robinhood's D as a share of the previous close on the sessions an am
  save covers) and for bar_conflict. The synthetic world is unchanged (its distributions sit on flat or small moves).
  Tests (test_fyl_basis.py): test_factors_keep_a_distribution_neutral_path_flat (now on tr_affine),
  test_levels_are_the_nav_total_return_on_and_after_an_ex_date, test_resolution_ex_date_move_rh_path_is_the_nav_
  total_return, test_resolution_ex_date_move_yahoo_path_is_the_nav_total_return, test_resolution_ex_date_move_on_
  yahoo_with_robinhoods_distribution (each for a take-profit flip, a stop flip and a later take-profit, with D / P
  = 0.163), test_resolution_entry_close_from_yahoo_stays_on_yahoo, test_bar_conflict_compares_both_sources_on_the_
  nav_basis.
- **HO-1: rehearsal 1 on a tree that held the dry run's sealed runs.** The dry run's tree outputs/fy_rehearsal/ was
  moved unchanged to outputs/fy_dryrun/2026-12-18_dryrun_rehearsal/ (git-ignored; read log lines 29-30 record the
  move and its time). In a rehearsal a sealed run is reported "already sealed (rehearsal, not pushed)" (quiet), and
  `--rerun <reason>` may run it again (a new attempt that supersedes it; the no-start time still binds); a live run
  keeps the rule that a clean sealed run is never rerun. The deadlines bind a rehearsal as they bind a live run, so
  an am is rehearsed only in 07:31-08:20 ET (section 20, step 3). Test: test_ho1_rehearsal_sealed_run_is_not_called_
  pushed_and_may_be_rerun.
- **HO-2: a weekly dated on a weekday.** See P2 above. Test: test_ho2_weekly_on_a_weekday_builds_the_snapshot_of_
  its_week.
- **HO-3: universe_old after a missed weekly build.** See P10 above (`run.universe_old_days` 6). Test:
  test_p10_universe_snapshot_from_an_earlier_week_warns.
- **HO-4: the rehearsal's reads in the committed read log.** Procedure, section 20 step 3: after each rehearsal, one
  by-hand line in research/fy/results/live_state_reads.jsonl names the rehearsal log (and
  live_resolution_reads.jsonl when an am's score phase read outcomes), its line range and sha256, as line 23 did.
  The rule of P2 (a rehearsal writes only under outputs/fy_rehearsal/ and the shared lock) is kept.
- **HO-5: a refused score phase.** See O1 above. Test: test_ho5_refused_score_phase_has_its_own_ops_row_and_the_
  message_is_replied.
- **HO-6: basis_missing reaches the operator.** fyl_run.score() and am finish return `basis_missing` (only when
  not empty) and fyl_ctl prints it. Test: test_ho6_basis_missing_reaches_the_operator.
- **P8-2: an ADR's net dividend.** See the merge item of P8 above. Test: test_merge_adr_dividend_net_of_withholding_
  is_not_missing_from_yahoo.
- **P8-3: the basis_missing reason.** "no split bars" or "no all bars" only when that basis is absent; "the saves
  start after <date>" when both were saved and start after the row's window. Test: test_basis_missing_names_saves_
  that_start_after_the_window.
- **O1-1.** fyl_score.run's comment on the gate now says "before anything is resolved, scored or written" (the
  forecast log and the outcome store are read before it).
- **HO-7 (open, procedure; fixed in round 2, below).** finish stops with exit 20 when any transcript of the project
  folder holds a non-allowlisted Robinhood tool call between the run's plan and its finish, not only the run's own
  session (stricter than "the run's stretch" of 13.3). Until that is narrowed, keep other Robinhood work (other
  workflows' searches, tradability reads) out of 07:31-08:25 and 14:53-15:20 ET on run days and out of a rehearsal's
  stretch; allowlisted reads by other sessions only land in `mismatched`.

Hygiene record of round 1: no Robinhood call, no Yahoo request, no fit, no guarded loader, no performance of a rule
or of holding a fund; no market data was read (the tests use synthetic data; the only files moved were the dry run's
own outputs). Two by-hand lines were appended to research/fy/results/live_state_reads.jsonl (the move and a
correction of its time). The frozen parameter and calibration files, fy_fit.py, fy_model.py, guard.check_window,
model 1's files, PREREG_LETF.md and prereg_drafts/ were not touched; FINALISTS.json does not exist; nothing was
committed.

**Round 2 after the review of round 1 (2026-12-18, from about 11:10 ET).** Two findings, both confirmed. HO-7 was
fixed test-first (the tests seen to fail on the round-1 code, then passing); R1-1 is a procedure in section 20, step
3. The first review's nits P8-2, P8-3, O1-1, HO-5 and HO-6 were checked again: each was fixed in round 1 with its
test (above), so nothing changed for them.

- **R1-1: Monday's am rehearsal needs the weekly of its week first.** Round 1 moved the only am rehearsal to Monday
  2026-12-21 (07:31-08:20 ET) without saying when `weekly --rehearsal` builds that week's snapshot (2026-12-21). The
  weekly makes Robinhood calls and Yahoo requests (never inside 06:00-07:20 ET), and its finish holds the shared run
  lock for about 10 minutes (626 s in the dry run; 14 minutes from plan to finish). An am started while it runs
  exits 20 ("locked by ..."; test_two_process_lock); one started before it reads the kept tree's 2026-12-14
  snapshot, 7 days old, so `universe_old` (test_p10_universe_snapshot_from_an_earlier_week_warns), or, on a moved
  tree, no snapshot (exit 20; test_p2_rehearsal_weekly_am_pm_on_their_own_snapshot). Section 20 step 3 now has
  `weekly --rehearsal --date 2026-12-19` finished before Monday's am: on Saturday after the live weekly, on Sunday,
  or on Monday from 07:20 ET with the am started after `weekly finish` returns; a rehearsal run whose manifest
  carries `universe_old` is not clean. No change of behaviour (the date mapping is
  test_ho2_weekly_on_a_weekday_builds_the_snapshot_of_its_week); fyl_run's `_universe_age` docstring, which still
  said 9 days, now names `run.universe_old_days` (6).
- **HO-7: only the run's own threads stop finish (supersedes the round-1 item above and 13.3 step 7's reading).**
  finish still reads every *.jsonl of the project folder and its subagents folders modified since the plan, and
  matches the planned calls in all of them as before. A non-allowlisted Robinhood tool used between the plan and
  finish stops it (exit 20) only in the run's own threads (fyl_rh.run_threads): the transcript named on the command
  line (or picked by default: the newest top-level transcript of the project folder); every file that holds one of
  the run's planned calls; every agent transcript started in the stretch by a tool call of one of these (the
  harness's `<agent>.meta.json` names that call as `toolUseId`), and so on down; and, since its starter cannot be
  told, any other *.jsonl under these threads' sessions' subagents folders without readable metadata, or whose
  metadata names neither a starting call nor a workflow (a workflow's journal.jsonl among them; the journals hold
  no tool calls). The last clause fails closed if the harness renames or drops `toolUseId` (round-2 review R2-1). Everything else is another
  stream: other sessions and their agents, a workflow's agents (their metadata names no starting call), agents
  started before the plan (a background agent of the same session) or by another thread. Their non-allowlisted
  calls are listed in the run's save report (data/raw/letf/live/runs/<run_id>/save_report.json; a rehearsal's under outputs/fy_rehearsal/live/runs/<run_id>/) (`outside_run`: tool, tool_use_id, time; also `run_files`)
  and never in a committed file; their allowlisted calls with other inputs stay in `mismatched`. Why not the
  suggested "the named transcript and its own <session>/subagents/ folder": the workflows of this project
  (phase B, the D1 snapshots) and the background agents run under the main session's own subagents folder
  (subagents/workflows/ and subagents/agent-*.jsonl), so that rule would still have stopped the 14:53 rehearsal
  and the live runs that fire into the same session. Limits: an agent started before the plan and resumed in the
  stretch, and a workflow the run's thread would start, are not the run's; the thread that runs a rehearsal by hand
  is the run's own, so its other Robinhood work stays out of start to finish (section 20, step 3). Tests:
  test_ho7_other_streams_never_stop_the_run, test_ho7_the_runs_own_threads_still_stop_it (an agent the run started
  after the plan, one that agent started, metadata missing, unreadable or naming no starter, the planned calls made in another
  top-level file or in a workflow's agent), test_ho7_other_streams_do_not_stop_a_run_its_own_thread_does (end to
  end: the am stops at save; the pm seals with a workflow agent's and an earlier background agent's calls in its
  stretch, and no committed file of the pm names them); the earlier test_non_allowlisted_tool_stops_with_20 and
  test_subagent_and_compaction_files still pass.

Hygiene record of round 2: no Robinhood call, no Yahoo request, no fit, no guarded loader, no performance of a rule
or of holding a fund; no market data was read (the tests use synthetic data). To learn the transcript layout, the
harness's metadata files of this session's agents were listed (agent type, `toolUseId`, workflow or not), one
Agent call record of the main transcript was looked up by its id, and the record keys of the workflows' journal
files were counted (none holds a tool call); no tool result holding market data was opened.
Nothing was appended to the read logs. The frozen parameter and calibration files, fy_fit.py, fy_model.py,
guard.check_window, model 1's files, the prompts, PREREG_LETF.md and prereg_drafts/ were not touched;
FINALISTS.json does not exist; nothing was committed.

---

## Review (statistics)

Adversarial review with the statistics and model lens, 2026-12-18 between about 05:00 and 07:10 ET (10:00-12:10
UTC). Read: this specification; fy_model.py, fy_scoring.py, fy_fit.py, fy_calib.py and the header of
fy_earnings_dev.py; letf_data.py (accrual, rates, the synthetic path); fyl_state.py, fyl_resolve.py, fyl_score.py,
fyl_run.py and fyl_common.py; the frozen parameter file (read only) and the study's results. Data read: DEV only, that
is the study's row files (data/raw/letf/fy_calib/rows_958e0df5c4dc_every5/, origins 2007-01-03..2018-11-14) and the
frozen pools, plus synthetic calendars for the mean checks. No guarded read past DEV_END, no data after 2018, no Yahoo
download, no Robinhood call. fy_calib_v1.json and the frozen parameter files were not rewritten. Nothing was committed.

### Independent recalculations (my own code, not the builders' code paths)

- G2 from the row files: the per-origin d reproduces to 6e-17, the informative S rows number 363,065, mean d 0.03709,
  moving-block bootstrap SE 0.00530 (blocks of 13, 2,000 resamples), ratio 7.00. Exact. The pass does not depend on
  the dependence model: blocks of 6, 26 and 52 give ratios 7.9, 6.7 and 7.0, and Newey-West errors with lags 6, 13 and
  26 give 7.45, 7.07 and 6.66 (an iid error would give 13.7).
- G1 from the row files: every slope and coverage share reproduces to four decimals.
- The mean of the model's fund return with zero drift: TIME exits for SPXL, SPXS, NVDL, NVDS, SOXL and SOXS, am and
  pm, on a calendar with a half day and holidays, and holds through earnings reactions (react_k 1 and 3, a reaction
  today) give E[R] = prod(1 + (rf - c) d) x cost factor - 1 within |z| <= 1.9 in both engines. The K tables, the
  half-day rule and the earnings layer are mean-correct.
- Promotion (11.4): false promotion is 2.63% under a normal null in my simulation (fy_scoring.false_promotion_sim:
  2.73%), 1.86% under t(3), 2.22% under t(5), 1.56% with heteroskedastic clusters and 1.73% under a centered bootstrap
  of the 38 DEV cluster scores. Power at the DEV distribution of cluster scores is about 86%.
- Checked against the text, no defect found: the fund mapping (both signs of L; an inverse fund's high from the
  underlying's low); the order gap TP > ruin > close stop > touch and the tie rule; the carry columns (be_mu,
  drag_vol_hold, drag_carry, hurdle, tp_u_move); the quantiles (numpy linear); the comparator's formulas (63-session
  RMS, the pm's min(n, 62) + 1, the gap share, the bridge variance, the half-day factor and its mean correction); the
  floored and renormalized log score and the Brier score; the informative rule (forecasts only); resolution (entry at
  the fund's actual close; highs, lows and closes of the actual fund; total-return basis); the selloff, episode and
  cluster rules; look_decision; the record-run rule.
- Nothing is fitted past 2018. fy_fit refuses a `through` after DEV_END before any read; the final file is fitted
  through 2018-12-31 and the calibration file through 2006-12-29; the DEV earnings dates stop at 2018-12-31.

### Findings and fixes

**S1 (medium; fixed in fy_calib.py; the frozen study record is unchanged). G1's standard errors assumed independent
rows.** The 6.8 million rows come from 639 origin dates. The rows of one origin share one market path, and origins 5
sessions apart share up to 25 sessions of a 30-session hold. Clustered on blocks of 13 consecutive origins (G2's
block), the model's slope errors are 0.025-0.029 (tp) and 0.050-0.073 (stop), not 0.001-0.003, and the coverage
shares' errors are 0.008-0.015. The gate is applied as written (17.2 compares the point estimates with the bounds) and
the model passes it. But the H = 5 stop slope, 0.814, is 0.19 clustered errors above 0.80 (a 95% interval of about
0.67 to 0.96), so that line's pass carries almost no information. The other margins: H = 10 stop 0.85 errors, H = 30
and pooled stop 1.7, tp slopes 6.0-6.7, coverage 3.2-4.8. In the same way the comparator's H = 30 stop slope (0.789)
is only 0.19 errors below the bound, so "the comparator fails G1 on stops" is resolved at H = 5 and 10 only. Fix:
logistic_recal and coverage take optional cluster labels and also report se_b_cluster and se_cluster (CR1 sandwich);
origin_blocks labels blocks of 13 origin dates; g1 passes them. The verdict is unchanged. The new g1 on the row files
gives the numbers above. fy_calib_v1.json is not rewritten (the frozen parameter file binds its sha256); the next
study run writes the clustered errors. Tests: three in test_fy_review_stats.py, which failed before the fix.

**S2 (low; fixed in fyl_state.py). The state's cash accrual ran backward.** am_state built the filter's d as the days
since the previous session (the first date 1/360), while 6.1 and the fit (letf_data.accrual_master, timing "fwd") count
the days to the next session, so that a Friday carries the weekend. The state's filter therefore subtracted rf d for
the weekend on Mondays instead of Fridays, and for a holiday after it instead of before it. The effect on today's h is
+0.1% to +0.3% relative at rf 4.5%: negligible for the forecasts, but the state and the fit disagreed. Fix:
state_accrual (forward; the last date accrues to the next session from C.sessions_after), used by am_state. Tests:
three in test_fy_review_stats.py (the forward rule; equality with letf_data.accrual(timing="fwd"); in a synthetic am
run the filter receives rf x the forward d), which failed before the fix.

**D1 (nit; fixed). fy_calib's docstring.** It said rf is held at the origin's rate over the hold. The synthetic fund
accrues each session's DEV rate (the path a real fund would have had); only the forecasts and the cash leg of the
realized xlr hold the origin's rate. The docstring now says so. No code change.

### Observations (not defects; for the owner)

- O1. G1 pools long and inverse funds, and their errors partly cancel. By direction (model engine, not gated): long
  funds' stop slopes are 0.758 (broad), 0.816 (sector) and 0.818 (single); inverse funds' tp slopes are 0.841-0.860
  and their stop slopes 1.06-1.18; broad long funds' tp slope is 1.123. In the large, inverse funds' TP is
  over-forecast (L = -2: 0.214 forecast against 0.199 realized) and single-stock inverse stops are under-forecast (0.149
  against 0.165). This is the zero-drift choice in a rising DEV market, plus survivorship: the single-stock names are
  today's survivors (LETF_DATA R10), and the study's drift_explanation needs a drift of +13.9% a year for the single
  group against +10.2% for broad and +7.6% for sector. This specification does not mention R10 for the single group's
  fit or study numbers. Suggestion: report calibration by direction in the live tables, and expect inverse TP and
  long-fund stop probabilities to run high in rising markets.
- O2. The look rule keeps false promotion under 3% for symmetric nulls, but it is 22% under a strongly left-skewed
  mean-zero null (a negated lognormal) and 9.7% when the cluster scores have lag-1 autocorrelation 0.3. The 38 DEV
  cluster scores have skew -0.07 and lag-1 autocorrelation -0.33, so neither case applies on DEV. Suggestion: report
  the skew and the autocorrelation of the cluster scores at each look.
- O3. The bridge's kappa(u) has the wrong shape for intraday excursions. For broad highs beyond the open/close range by
  0.25 session standard deviations, the fit predicts 0.572 against 0.478 observed; by 1.25, 0.30% against 1.09%; by
  2.0, 0.0005% against 0.15%. Sector and single show the same pattern (fy_forecast_params_v1.json, kappa_fits). G1's
  tp slopes (0.95-0.98) say the touch probabilities are right on the whole, but a far limit hit inside one session is
  under-forecast.
- O4. The study validates only the pm path (the forecast with a partial session); the am path is not part of it. The
  calibration fit is out of sample for its parameters, not for the design: the model's form and grid came from DEV
  work that saw 2007-2018.
- O5. Some fund costs c come from filings after 2018 (open item O2 of section 20).
- O6. A row is void when its fund halts, liquidates, reverse-splits without a ratio or changes its index inside the
  hold (10.2). These events can follow extreme moves, so voiding can remove extreme outcomes from the scores. They are
  rare; count them at each look.
- O7. fyl_world's synthetic funds (test data only) charge carry by the backward count. No effect on the model; left as
  is.

### Tests

After the fixes, `.venv/bin/python -m pytest -q research/fy/code/tests` (11:57-12:01 UTC, 267 s): 529 collected, 528
passed, 1 skipped (the opt-in test_fyl_rh fixture-source check), 0 failed. The 529 are the 506 before this review, the 6
of test_fy_review_stats.py and 17 that the operations review added at the same time.

---

## Review (operations and hygiene)

An adversarial review on 2026-12-18 of part B's runner (fyl_*), and of part A's interface as the runner uses it,
with the operations, leakage and hygiene lens. It tried to break the transcript parser, the merge of live bars with
history, look-ahead in the am and pm, the append-only logs, atomic writes and the run lock, the forecast-only
state-read path, the time budget, holidays and half days, and personal data. For each confirmed bug a failing test
came first, then the fix: research/fy/code/tests/test_fyl_review_ops.py, 17 tests. Before the fixes, 14 of them
failed and 2 positive controls passed; the seventeenth, a static check that production code calls seal with
enforce_deadline=True, came with the R6 fix. Every fix brings the code into line with the text of this specification;
none changes the specification, so "Amendments: none" in section 21 still stands.

### Findings and fixes (R1-R8)

**R1 (important; look-ahead).** fyl_state used every Robinhood bar in a save, including symbols that the validator
had already marked "symbol unused" (13.3 step 5): a bar dated T, bars out of order or outside the call's window, a
zero price, a session other than reg. A pm without its am snapshot makes the am calls at about 14:55, and Robinhood
then returns today's partial bar. That bar entered the T-1 state: U.asof and last_close_date became T, and today's
move was counted twice, once in the bar and once in the pm's provisional price. Fix: one rule,
fyl_common.hist_symbol_problem, used by the validator (fyl_rh.validate), the state (fyl_state.rh_bars) and the
outcome reader (fyl_resolve._rh_bars). The state also drops any bar dated T or later (`rh_bars(doc, before=T)`).
Tests: test_r1_rh_bars_uses_exactly_the_symbols_the_validator_accepts and
test_r1_pm_without_its_am_never_splices_todays_bar_into_the_state.

**R2 (important; data integrity).** Only am refreshes were cut at T. A Yahoo refresh with purpose `weekly`, run by
hand on a session day (go-live step 4, or a repeat after a failed Saturday), stored that session's unfinished row in
data/raw/letf/bars/*.parquet, vix.parquet and rates.parquet. Later am runs quarantined it as yahoo_revision and never
replaced it, and the row fed trend, drawdown, selloff_log and the outcome fallback. Fix: a new function,
fyl_common.first_unfinal_day(now), returns today while today's session is not final (close plus 30 minutes) and
tomorrow once it is. Every Yahoo write now keeps only rows before min(that day, T); the weekly uses that day alone.
This covers merge, rebase, a new file, and update_market for the VIX family and ^IRX. Tests:
test_r2_weekly_refresh_on_a_session_day_stores_no_row_of_that_session (clock Friday 11:00; T given as Friday or
Saturday),
test_r2_weekly_refresh_on_saturday_keeps_fridays_final_row and test_r2_first_unfinal_day (including the 12-24 half
day).

**R3 (medium; operations).** An unexpected exception (anything other than FylStop) in finish, start, weekly start or
weekly finish left the run's 40-minute lease live. A pm that crashed at 14:56 refused `--rerun` until 15:36, after the
15:35 no-start time, so that session got no pm. Fix: fyl_run frees the lease on any exception and then re-raises; in
finish it first writes an ops row naming the exception. Tests:
test_r3_unexpected_error_in_finish_frees_the_lease_and_a_rerun_seals and test_r3_unexpected_error_in_start_frees_the_lease.

**R4 (medium; forecast inputs).** px_ref measured a quote's age at the state time, not at the read (13.4: "within 5
minutes of the read"). A finish that ran more than 5 minutes after the calls marked fresh quotes stale and fell back to
the previous close. Fix: pm_state passes each save's fetched_utc as the read time. Tests:
test_r4_quote_age_is_measured_at_the_read and test_r4_px_ref_reads_the_save_time.

**R5 (medium; outcomes).** fyl_resolve read outcome bars of symbols the validator rejects. A zero close gives a
division by zero or a false stop. Fix: the shared rule of R1. Test:
test_r5_outcome_reader_skips_symbols_the_validator_rejects.

**R6 (medium; logged before the outcome).** seal had no deadline check, and recovery rolled any run marked
ready_to_seal forward whenever it ran. So a pm that crashed after mark_ready was sealed by the next morning's am, after
its outcome window had opened, and its forecast-log rows carried the staging time as sealed_utc. The record rule still
excluded the run, because it reads the ledger, but the logs no longer showed when the forecasts were written. Fix: both
production callers, Run.go and recover, call `seal(..., enforce_deadline=True)`. It refuses, with exit 30, any am or pm
that is past its nothing-written time and not yet touched by sealing. Recovery moves such a staging folder to
data/raw/letf/live/quarantine/<run_id>_<time>/, with a why.json and a recovery note, and carries on. A run that is
already partly sealed is still completed, to keep the hash chain whole. The default is False so that unit tests can
seal past-dated fixtures, and a static test requires True in production code. Tests:
test_r6_seal_refuses_after_the_nothing_written_time,
test_r6_recovery_does_not_roll_a_pm_forward_after_its_deadline, test_r6_every_production_seal_enforces_the_deadline
and test_r6_recovery_still_completes_a_partly_sealed_run.

**R7 (minor).** A quote whose previous_close_date was not T-1, from a stale feed, set u_ret_today against that older
close. T-1's move was then counted twice, and a spurious close_revised was raised. Fix: pm_state then uses the
snapshot's T-1 close as the base and adds the flag prev_close_date (13.3 step 5). Test:
test_r7_quote_with_a_stale_previous_close_date_does_not_set_the_move.

**R8 (minor; conformance with 8.2).** When the three calendar windows held no report, _earnings_for took the next
date from the weekly Yahoo history. The row then showed earn_unverified with a date but no cut, where 8.2 says no cut
and earn_unknown (the estimate rule was cut; section 1, row 7). Fix: the next report comes from the calendar windows
only. With none there the status is none_found, and the model flags earn_unknown. The Yahoo history still serves the
filter's past reaction days. Test: test_r8_no_report_in_the_calendar_windows_is_earn_unknown.

### Checked and found sound (no change)

- Transcript parser. It ignores calls dated before the plan. The newest successful attempt wins and older ones are
  reported. Tool errors, missing results, results that are not JSON, and saved results outside the project folder all
  fail the attempt, and a required call left with no good attempt is planned for a retry. A requested symbol without
  a result is no_data. Interpolated bars are dropped. A non-allowlisted Robinhood tool in the run's stretch stops the
  run.
- Append-only logs. The forecast log and the ledger are verified-prefix appends with a hash chain. A sealed run is
  never sealed again. A rerun takes a new run id (_r<n>) and its rows are appended; a rerun is refused after an
  attempt that sealed with no warning or error. The record rule uses the ledger's sealed_utc and the push time.
- Hygiene. Nothing in fyl_* computes the performance of a rule or of holding a fund. No guarded loader reads past
  DEV_END. check_window is unchanged, and FINALISTS.json does not exist. Every state and outcome read is logged,
  including empty ones.
- Time budget: G3 at 23 s of 360 s. Half days: the pm runs at close minus 67 minutes, and the deadlines come from
  livecal through fyl_common.

### Known limits (not changed; for the owner)

- L1. A change of leverage is not caught by the 0.25 identity check, which targets unrecorded splits: a 3x fund
  that becomes 2x differs from 3x its underlying by one underlying move a day. Until the universe table changes,
  forecasts use the old L.
- L2. sealed_utc in the forecast log is the staging time. The ledger holds the true seal time, and the record rule uses
  it.
- L3. start, when it reuses an unsealed run id, rewrites plan.json but does not reset rh_finishes.
- L4 (closed by A1, P10: the warning `universe_old`, past 6 days since round 1, HO-3; A1 had 9). read_universe takes the newest snapshot on or
  before T with no age limit. The run records the snapshot's Monday but gives no warning when it is older than the
  current week, for example after a failed weekly build.
- L5. The validator only warns when a quote's previous_close_date is not T-1; R7 handles that case in the state.
- L6. In fyl_resolve, a split value of NaN together with a real split on the same day voids the row.
- L7. The outcome reader keeps Robinhood bars beyond each window's last session. This is harmless, because a save
  stops at T-1 and each row reads only its own window, and the read log records the span that was kept.
- L8. Personal data. No runner file, fixture, prompt or config holds a name, an e-mail address, an account number or
  a balance. The only UUIDs are synthetic ones and Robinhood's public index ids. Line 16 of
  research/fy/results/live_state_reads.jsonl and the new design files under research/fy/live_design/ (all
  uncommitted) carry the build session's transcript or scratchpad path, which includes a session UUID. The same
  scratchpad path is already in the committed LEARNED.md. Under this repository's rule it is not personal data; it is
  left to the orchestrator, because the read log is append-only.

### Tests and hygiene of this review (operations)

`.venv/bin/python -m pytest -q research/fy/code/tests`, with counts from a junit report:
- Before the fixes: 506 collected, 505 passed, 1 skipped, 0 failed.
- After the fixes (two runs, 06:56 and 07:05 ET): 529 collected, 528 passed, 1 skipped (the opt-in fixture-source
  check), 0 failed. The 529 are the 506, this review's 17, and 6 from a concurrent statistics review
  (test_fy_review_stats.py).

This review called no Robinhood tool, downloaded nothing from Yahoo (the tests use the fake yfinance and synthetic
worlds), read no guarded data, ran no fit, and computed no performance. It did not edit guard.py, livecal.py,
conftest.py, check_window or any file of model 1, and it committed nothing.
