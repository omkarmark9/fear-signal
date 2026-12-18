# Leveraged-fund F+y policies: math, game theory and power (THEORY_LETF)

Written 2026-12-18 for the leveraged-fund program. Research only: nothing here places, routes, reviews or approves
an order, and no broker tool was used. Code: `research/fy/code/theory_letf.py`. Tests:
`research/fy/code/tests/test_theory_letf.py`. Results: `research/fy/results/theory_letf_*`.

**Scope.** The owner's instruction of 2026-12-17 is "Skip options altogether. No need if we are spray using
leverage indexes." This brief uses no option, no option chain, no option price and no implied-volatility surface.
The vehicles are daily-reset leveraged ETFs: first, index and sector funds (2x and 3x on the S&P 500, the
Nasdaq-100, the Dow, the Russell 2000, semiconductors and technology); second, the 2x single-stock funds on the AI
universe (`src/fearsignal/universe.py`, 134 names, plus SMH). "Spray" is read as a basket of leveraged funds and/or
entries staged over time. Buying an inverse fund is allowed (it is a long position); short sales and margin are
not. Volatility-index levels (^VIX, ^VIX3M, ^VXN) are used only as inputs.

**Objective.** The owner's words: "F(buy or no buy) + y(sell at x percent up after buying). Profit decided from the
principal amount. Maximize principle." Read as: choose F (in or out of the market), the take-profit level y = +x,
the leverage L of the vehicle and the size w so as to maximize the long-run growth rate of principal,
g = lim (1/T) E[log(V_T / V_0)] (the Kelly criterion), and report drawdowns beside it. Money is per $10,000
staked.

**Windows.** DEV is 1986-01-02..2018-12-31 (VIX from 1990-01-02, VIX3M from 2007-12-04). HOLDOUT is
2019-01-02..2026-11-27, to be read once after the finalists are frozen. LIVE is the sessions after 2026-11-27,
forward only. Earlier studies in this repo used 2022-26 single-stock and 2x-fund data ([LEARNED §1.7, §1.9]), so
the 2022-26 part of HOLDOUT is semi-clean and must be disclosed as such wherever it is used.

## Pre-registration hygiene: what was and was not computed on real data

`research/fy/docs/PREREG_LETF.md` is not frozen. This brief therefore reports **no performance number of any
trading rule on real data from any window**: no return, growth, CAGR, hit rate, Sharpe ratio, drawdown or terminal
wealth of a strategy, and none for buy-and-hold of an index or a fund. Real data were used only for:

- data-quality and coverage checks (first and last dates of each series; every DEV series ends on or before
  2018-12-31, check 4);
- tracking statistics of actual leveraged funds against L times their index (slope, R^2, RMS daily error, the
  annual carry implied by the mean daily deviation from the identity, the count of daily errors above 1%), on DEV
  dates only;
- descriptive inputs on DEV dates only: realized volatility (overall, by decade, by trend state, by VIX tercile),
  T-bill rates, correlations, counts of large daily moves, cut points of VIX, VXN, VIX/VIX3M, realized volatility
  and trend, counts of episodes such as "days with the S&P 500 down 3% or more", and how often each state
  changes (an input to the trading-cost arithmetic);
- current fund assets and constituent dollar volume (fetched 2026-12-18T04:46Z), as inputs to the flow arithmetic
  of section 7. These are sizes, not returns.

Every growth number below is either a formula evaluated at an **assumed** premium (mu - r of 3%, 5% or 7%: these
are assumptions, not estimates) and a DEV volatility, or a simulation on synthetic paths. Mean returns of real
indices, index autocorrelations, returns conditional on the VIX and returns after any signal were **not** computed:
they are performance-like and belong after the freeze.

## How to reproduce

```
cd /home/user/fear-signal
/home/user/.venv-edge/bin/python -I research/fy/code/theory_letf.py all          # sections 1-9, about 4 minutes
/home/user/.venv-edge/bin/python -I research/fy/code/theory_letf.py s4 --quick   # one section, fewer paths
.venv/bin/python -m pytest -q research/fy/code/tests/test_theory_letf.py         # 52 tests
```

`download` and `fetch_flows` refetch the Yahoo inputs and refuse to run inside the production Yahoo windows (New
York 06:00-07:20, 14:45-15:45, 16:40-17:50, 18:20-18:55). Every other command reads files on disk only:
`data/raw/theory_letf/yahoo_dev` (DEV index, ETF and fund closes), `data/raw/theory_letf/current` (fund assets),
`data/raw/edge/fred` (T-bill and VIX, read only) and `data/raw/opthist/prices` (daily stock bars written by the fy
prices task, read only and used for constituent dollar volume; despite the folder name, no option data are read).
All 36 checks are collected in `research/fy/results/theory_letf_checks.json`.

**Test status** (rerun in the verification, 2026-12-18 about 03:20 New York time):
`.venv/bin/python -m pytest -q research/fy/code/tests` collected 206 tests: 52 in `test_theory_letf.py` (49 by the
writer, 3 added in the verification) and 154 in the folder's other files, which other agents own. All 206 passed,
none failed or were skipped.

## Summary

1. **The identity holds and its cost is quadratic in L.** A daily-reset fund's log value is
   L log(S_T/S_0) - (L^2 - L)/2 x (sum of squared daily returns) - carry, plus higher-order terms (checked to
   2e-5 a year at volatility up to 25%). At the S&P 500's DEV volatility (18.1%) the variance term costs a 2x fund
   3.3% a year and a 3x fund 9.8% a year relative to L times the index. With no net move ("chop") the fund always
   trails L times the index; it beats it only when the trend is large relative to the realized variance
   (section 1).
2. **Growth: g_L = r + L(mu - r) - L^2 sigma^2/2 - (L - 1)s - ER.** The T-bill rate r drops out of the choice of
   L once the premium is fixed. At the DEV S&P 500 volatility (18.1%) a 3x fund needs a premium above 5.5% a year
   to beat cash and above 7.4% to beat a 1x fund; on the Nasdaq-100 (26.3%) 11.0% and 14.7%; on semiconductors
   (37.8%) 22.1% and 29.5%; a 2x fund on a median AI stock (47.9%) needs 23.7% to beat cash. Today's rates add
   (L - 1) r of financing: at r = 4.5% a 3x fund carries about 10.9% a year ($1,090 per $10,000) against 2.4% at
   r = 0.25% (section 2).
3. **Kelly decides the vehicle.** L* = (mu - r - s)/sigma^2 when that is at least 1, and (mu - r)/sigma^2 when that
   is at most 1, because the spread is paid only on borrowed exposure (2.3). At the DEV S&P 500 volatility and an
   assumed 5% premium L* = 1.38: a 2x fund is 1.45 x Kelly and a 3x fund 2.18 x Kelly, past the 2 x Kelly point
   where growth falls below cash. On the Nasdaq-100 L* = 0.72 and on semiconductors 0.35 (section 2).
4. **Exposure above 1 is cheapest as a 1x + 3x mix, not as a 2x fund.** Without margin, the cheapest way to hold
   exposure e is the lower convex hull of fund costs. A daily-rebalanced 50/50 mix of a 1x and a 3x fund is exactly
   the 2x fund plus 0.405% a year ($40.50 per $10,000); rebalanced monthly it keeps 0.404% (simulation). Below
   exposure 1 a leveraged fund only adds cost (section 2.9).
5. **Spray works through the portfolio variance, not through the funds' count.** A daily-rebalanced basket of
   L-funds is exactly the L-fund of the basket, so diversification lowers the drag by L^2 gamma* (Fernholz's excess
   growth rate). On DEV correlations: 1.5% (2x) and 3.4% (3x) a year for the four broad indices, 3.9% and 8.8% for
   nine sectors, 12.5% and 28.2% for 39 AI names. Tech and semiconductor funds are nearly the same bet (NDX-XLK
   correlation 0.955). A never-rebalanced basket drifts to its best member (section 3).
6. **A take-profit alone only changes time in the market.** By Wald's identity, E[log V_T] = g E[tau] +
   r (T - E[tau]) for any bounded exit rule when returns are i.i.d. (simulated: |z| at most 1.87 over GBM and
   Merton jumps). Take-profits add growth only under mean reversion (3x, +10% target: +4.24% a year against a
   time-matched control in the OU-level model) and lose under momentum (-1.04%). Stops and targets act as
   volatility detectors under GARCH and regimes. Jumps make stops gap (section 4).
7. **Timing F can only work through volatility or regime persistence.** Under GBM no rule beats its time-matched
   control (|z| at most 2.78). On DEV the S&P 500's volatility was 28.1% below its 200-day average against 13.3%
   above it, so a 3x fund's variance drag was 23.6% a year below against 5.3% above: trend gating of leverage is a
   drag filter. The one published timing effect translated here, volatility scaling of US equities (Harvey et al.
   2018: about 1.6% a year at 1x), would reach t 1.84 on DEV's 33 years and 0.90 on HOLDOUT; timing rules have
   tracking errors of 4-34% (simulated), so N_years = (2 TE / excess)^2 is often in the hundreds (sections 5, 8).
8. **Dip buying at index level is a bet on negative index autocorrelation, which the sources read here do not
   establish.** With AR(1) coefficient phi, the next day's expected return after a drop d is about phi d; leverage
   multiplies both the reversal and its standard deviation, so the per-trade Sharpe ratio is unchanged. Reversal is
   documented for individual stocks (Lehmann) and pays most when the VIX is high (Nagel); Lo and MacKinlay found
   positive autocorrelation of portfolio returns. The repo's own dip evidence is clustered beta [LEARNED §4 lesson
   8] (section 6).
9. **Forced traders exist but the close-rebalancing flow is small.** Leveraged-fund rebalancing is
   L(L - 1) x R x assets, in the direction of the day's move for bull and inverse funds alike: about $4.6 billion
   per 1% index move across 19 large funds today (5.2% of their assets, as in 2011), 0.75% of the Nasdaq-100
   members' daily dollar volume and 0.86% of a semiconductor proxy's per 1% move. The literature finds end-of-day
   momentum whose leveraged-fund part has decreased over time and is reduced by fund flows; most other forced
   flows (calendar rebalancing, month-end cash needs, pre-FOMC positioning) are testable with daily data, and the
   published ones have decayed (section 7).
10. **Power is the binding constraint.** DEV has 37 independent "S&P 500 down 3%" episodes and 24 "VIX above 30"
    episodes; HOLDOUT (7.9 years) can detect an always-on timing excess only if it exceeds 7.1% a year at a 10%
    tracking error (sections 8-9).
11. **Trading costs decide which timing rules are worth registering.** Held as a 1x + 3x mix, a change of exposure d
    moves d/2 of the capital between the funds. At the repo's cost assumptions (5 bp a side for a 1x fund, 10 bp for
    a leveraged fund [LEARNED §3.6]) the VIX-tercile map's 23 exposure changes a year cost 1.75% a year of its assumed
    2.11%; a hysteresis version (2.9 changes a year) keeps 1.13% of 1.34%. The turn-of-the-month rule at 42% of its
    published size loses about 0.45% a year at those costs once the T-bill financing of the added exposure is
    charged (sections 8.5-8.6; corrected in the verification section).

The ranked list of what to pre-register, and what the math says cannot work, closes this document.

## Checks at a glance

All 36 checks pass (`research/fy/results/theory_letf_checks.json`, run 2026-12-18). Seeds are offsets from
SEED = 20261218. "Deterministic" means a closed-form or quadrature check with no random draws.

| # | Check | Sec | Seed | Tolerance | Result |
|---|---|---|---|---|---|
| 1 | s1_chop_loses_trend_beats | 1 | deterministic | 3x on a flat chop below -20%; 3x on +1% x 10 above 3x the index | -24.46%; +3.01 points |
| 2 | s1_identity_orders | 1 | +10 | sigma <= 25%: mean abs error order 2 < 0.004, order 4 < 0.0005; all cells order 4 < 0.01; beat-rule agreement > 0.99 | 0.00190; 0.000020; 0.00288; 0.9982 |
| 3 | s1_mean_drag | 1 | +10 | mean(fund - L log S) vs continuous prediction within 0.06 | 0.0534 (worst cell 3x and -3x at sigma 60%) |
| 4 | s1_dev_rows_dev_only | 1 | data | every DEV series ends on or before 2018-12-31 | pass |
| 5 | s2_grid_best_vs_Lstar | 2 | deterministic | no grid cell where 3x is best while L* < 1.5 | 0 cells |
| 6 | s2_mc_vs_discrete | 2 | +20 | MC growth vs exact discrete growth, abs z < 4 | max 2.09 |
| 7 | s2_discrete_vs_continuous | 2 | deterministic | exact discrete vs continuous growth within 0.002 a year (sigma <= 25%) | 0.00055 |
| 8 | s2_fund_mix_dominates | 2 | deterministic | cheapest-mix optimum >= every single fund at weight 1, 27 cells | min gain 0 |
| 9 | s2_fund_mix_mc | 2 | +21 | daily 1x+3x mix vs formula abs z < 4; mix minus 2x fund within 5% of the cost gap; monthly mix minus 2x fund > 3 SE | z -0.97; 0.00405 vs 0.00405; 0.00404 (SE 0.00003) |
| 10 | s2_tracking_slope | 2 | data | slope/L in [0.9, 1.1] for every fund with R^2 > 0.95 | pass |
| 11 | s3_basket_identity | 3 | +30 | basket of L-funds minus L-fund of basket per day < 1e-12 | 5.55e-17 |
| 12 | s3_daily_basket_formula | 3 | +30 | daily-rebalanced basket MC vs formula abs z < 4 | -0.67 |
| 13 | s3_daily_basket_gain_is_L2_gamma | 3 | +30 | basket minus weighted single funds vs L^2 gamma*: abs z < 4 **or** relative gap < 0.02 | 0.0808 vs 0.0804: z 11.16, relative gap 0.0047 (passes on the gap; see 3.2) |
| 14 | s3_frac_kelly_formula | 3 | +31 | E[g] of shrunk Kelly, MC vs formula, abs z < 4 | max 3.02 |
| 15 | s3_drawdown_first_passage | 3 | +32 | daily MC vs BGK-shifted first passage, abs z < 4 (f <= 1.5 Kelly) | max 1.37 |
| 16 | s3_growth_vs_fraction | 3 | +32 | growth MC vs exact, abs z < 4; growth at 2.5 x Kelly < 0 | max 1.67; -0.0700 a year |
| 17 | s3_staging_threshold | 3 | +33 | ramp and immediate entry, MC vs exact daily growth abs z < 4; sign of ramp minus immediate = sign of e - 1.5p/sigma^2, exactly and in the MC with paired abs z > 3 | max z 2.07; paired z -30.1, -6.8, +16.6 at e = 1, 2, 3 |
| 18 | s4_wald_identity | 4 | +41 | E[log V] = Wald prediction, abs z < 4, 18 rule x L cells | max 1.46 |
| 19 | s4_iid_tp_equals_time_matched | 4 | +40 | GBM and Merton: rule minus time-matched control, abs z < 4 | max 1.87 |
| 20 | s4_tp_sign_by_model | 4 | +40 | take-profit minus control > 0 in >= 75% of reversal cells, < 0 in >= 75% of momentum cells | 1.00 and 1.00 |
| 21 | s4_tp_map_mc | 4 | +42 | index move at a 3x +10% hit vs mapping, mean abs error < 0.002 | 0.00013 (0.0013 with sigma^2 tau) |
| 22 | s4_barrier_bgk | 4 | +43 | daily MC vs BGK-shifted two-barrier odds: abs z < 4 **or** abs diff < 0.006 | max z 3.29 (2x, sigma 30%), max diff 0.0080 vs 0.0486 unshifted |
| 23 | s4_ou_cycle_identity | 4 | deterministic | Bertram cycle = sum of two passage times, relative 1e-6 | pass |
| 24 | s4_ou_formulas | 4 | +44, +45 | OU cycle time, exit odds, exit time: abs z < 4 or relative error < 0.02 | max z 1.44; 0.0076 |
| 25 | s5_gbm_no_timing_value | 5 | +50 | GBM: rule minus time-matched control, abs z < 4 | max 2.78 |
| 26 | s5_regime_oracle_positive | 5 | +50 | regime model: knowing the state beats its control at every L | pass |
| 27 | s5_state_breakeven_identity | 5 | deterministic | g_L at the break-even premium equals cash to 1e-12; switching gains >= 0 | 2.9e-16 |
| 28 | s6_ar1_formula | 6 | +60 | conditional k-day sum after a drop, MC vs formula abs z < 4 | max 2.95 |
| 29 | s7_flow_formula_exact | 7 | +70 | L(L-1) R A equals the exposure gap to 1e-9 of assets | pass |
| 30 | s8_expected_max_sr | 8 | +80 | E[max of K Sharpe ratios] approximation, relative error < 0.05 | 0.019 |
| 31 | s8_lo_and_nw | 8 | +80 | Lo SE within 8%; Newey-West(10) SE / true SD in (0.85, 1.10) under AR(1) 0.3 | 0.003; 0.946 (iid SE 0.720) |
| 32 | s8_pbo | 8 | +80 | PBO on noise in (0.3, 0.7); with one real edge < 0.1 | 0.420; 0.000 |
| 33 | s8_spa_size | 8 | +80 | plain SPA_c rejection rate at nominal 10% within 3 SE + 0.02 | 0.128 over 400 reps (White RC 0.128; calibrated SPA 0.000 over 100) |
| 34 | s8_power_formula | 8 | +80 | simulated power at the formula's N in (0.75, 0.85) | 0.801, 0.809 |
| 35 | s8_rule_power_mc | 8 | +81, +82 | state-dependent exposure rules on synthetic days with the S&P 500 DEV state shares and volatilities: excess MC vs formula within 4 SE + 0.003; TE within 2% | VIX 3/2/1 vs fixed 2: +0.0280 (SE 0.0013) vs +0.0266, TE 0.1574 vs 0.1574; trend 2/1 vs fixed 2: +0.0192 (SE 0.0011) vs +0.0191, TE 0.1394 vs 0.1395 |
| 36 | s9_vix_sources_agree | 9 | data | median abs(FRED VIXCLS - Yahoo ^VIX) < 0.05 | 0.0000 |

One check passes only on its alternative clause and is disclosed: check 13 (the paired Monte Carlo SE is tiny, so a
0.5% relative gap from the omitted higher-order daily terms gives z = 11). Check 22 passes on its primary clause
(every |z| < 4) and fails its alternative one (largest difference 0.0080 > 0.006). At 30% volatility all 18 of its
cells have the daily MC above the BGK value (z +1.3 to +3.3): the shift leaves a bias of up to about 0.8 points where
a fund's daily log standard deviation is a large fraction of the barrier distance (3.8% for a 2x fund at 30%
volatility, about a third of the 10.5% log distance to a -10% stop). The plain SPA's 12.8% at a nominal 10% is 1.9
binomial standard errors above 10% (SE 1.5% at 400 samples), so on its own it does not show over-rejection on
Gaussian data; the calibrated version rejected 0 of 100 (probability 0.9^100 = 3e-5 if its true rate were 10%), so
at B = R = 99 it is conservative. The pre-registration should use the calibrated version with B, R >= 999, whose
size and power were not checked here (verification section).

## Notation and the cost model

- S: the index's total-return level (dividends reinvested). R_t: its daily simple return. mu, sigma: its annual
  arithmetic drift and volatility. p = mu - r: the premium (assumed, never estimated here).
- L: the fund's daily leverage (L < 0 for an inverse fund). F_t: the fund's daily return. V_t: its net asset value.
- r: the T-bill rate (annual, continuous); rf_t its daily simple return. dt = 1/252.
- s: the financing spread over T-bills, paid on the notional b(L) the fund borrows or swaps: b(L) = L - 1 for
  L > 1, |L| for L < 0, 0 for 0 <= L <= 1. ER: the expense ratio.
- Carry: (L - 1) r + b(L) s + ER for a bull fund, the annual rate at which the fund trails L x the index's total
  return apart from the variance term.
- **Cost model used throughout (an assumption):** s = 0.5%, ER = 0.9% for any leveraged fund, ER = 0.09% for a 1x
  index fund. The DEV tracking of 25 actual funds (section 2.8) gives a median implied spread of 0.50% (bull) and
  0.54% (inverse) at ER 0.95%, but each fund's carry has a standard error of 0.8-4.1% a year, so s is known only
  to about +-1%. The single-stock 2x funds of 2022-25 carried a median 12.8% a year [LEARNED §1.9], several times
  the index-fund carry measured on DEV (median 1.7% a year for bull funds at the low T-bill rates of 2006-18).

## 0. What the repo already learned

- **No entry signal has survived a locked read** [LEARNED §0 item 1]; F's default is "hold the basket, or do not
  trade", and a new F must beat buy-and-hold of the same names in log growth on a locked read [LEARNED §4 lesson 5].
- **Exits alone add no edge** [LEARNED §0 item 2, §4 lesson 1]. 0 of 23 exit rules beat their holding-time
  controls (C1: the same holding time; C2: a random exit) on DEV; both exit finalists failed on HOLDOUT; mean log
  per trade fell with holding time as optional stopping predicts, 0.041 - 0.0040 x holding sessions (R^2 0.78). A
  take-profit adds value only if someone pays for it.
- **The 2x single-stock funds were a poor vehicle in 2022-25** [LEARNED §1.9]. The daily-reset identity held on 69
  funds (slope 1.009, R^2 0.995) with a median carry of 12.8% a year; holding the 2x fund grew 4.2% a year against
  28.4% for holding the stock; the 200-day rule on the funds (T05, fund or cash) trailed holding the stock by
  34.3% a year (t -2.48; median-run drawdown -61%); volatility-managed exposure (T04) trailed by 7.8% (t -0.79);
  50/50 fund-cash "pumping" (T08) trailed by 6.5% (t -4.16), half the fund's carry, as the identity predicts.
- **Stops and limits on single names** [LEARNED §1.9, §4 lesson 7]. After drops, stops were hit 30.1% of the time
  against 49.7% under a martingale (t -3.83): drops mean-revert a little, so tight stops cut winners. A +20%
  resting limit on the actual 2x funds lost 7.7% log per trade (t -2.42), with gap-through slippage of 3.7-16.3%
  and one synthetic 2x trade at -100% on a -56% earnings gap. About 87% of an earnings reaction is in the opening
  gap, so a stop cannot cap it.
- **Buying after -10% days is clustered beta** [LEARNED §3.4, §4 lesson 8]. S8: +3.25% over 5 sessions (t 4.65,
  195 episodes); R1: +2.79% (t 2.69, 86 episodes), two episodes carry 58% of the summed returns, first drops
  -0.47%, market-wide drops QQQ-hedged t -0.11; the Kelly-sized version T10 lost on HOLDOUT. RSI(14) < 30: higher
  10 sessions later 59.2% of the time against 52.5% (p 0.027, Holm 0.107).
- **Costs** [LEARNED §3.6]: 5 bp per side for a stock and 10 bp for a 2x fund; the square-root impact of $10,000
  is 24.4 bp for the median 2x single-stock fund.
- **Growth arithmetic** [LEARNED §3.8]: Kelly exposure mu/sigma^2; half Kelly keeps 3/4 of the growth at a quarter
  of the variance; estimated edges must be shrunk (Thorp: t^2/(1 + t^2)); log N = L log S - L(L - 1)/2 x the
  integral of sigma^2 - carry.
- **Process lessons** [LEARNED §4 lessons 2, 12, 13, 14]: a DEV t above 3 means little after a search; count
  independent episodes (at least 12) and report the result without its most influential episode; the 134-name AI
  universe was assembled in 2026 (hindsight); results flip between regimes, so require the sign in calm and in
  volatile (VIX) states and prefer a rule with a structural reason to be paid (a premium or a forced flow).

What is new here: every test above was on single-stock 2x funds over 2022-26. Index-level leveraged funds over long
histories have not been tested in this repo. This brief gives the theory, the size of each effect and the power
of the windows for doing so.

## 1. The daily-reset identity

### 1.1 The exact discrete product

A daily-reset fund promises L times the index's daily return before costs. A bull fund (L > 1) borrows L - 1 per
unit of net assets through swaps or futures and pays about the T-bill rate plus a spread s on that notional; an
inverse fund (L < 0) holds its assets in T-bills and is short |L| units through swaps, paying s on the swap
notional. With rf_t the T-bill return for day t, the fund's daily return is

    F_t = rf_t + L (R_t - rf_t) - (b(L) s + ER) dt,        floored at F_t = -1,                     (1.1)

and V_T / V_0 = prod_t (1 + F_t). The floor is real: net assets cannot fall below zero, and a fund at zero stays
there. For L > 1 and s = 0, (1.1) is Avellaneda and Zhang's eq. (1), R^L = beta R^S - ((beta - 1) r + f) dt, with
f the expense ratio. Equation (1.1) is `fund_returns` in the code.

### 1.2 The log expansion

Write F_t = L R_t + a_t with a_t = (1 - L) rf_t - (b(L) s + ER) dt. Because a_t is O(dt) and R_t is
O(sigma sqrt(dt)), count a_t as second order. Expand log(1 + x) = x - x^2/2 + x^3/3 - x^4/4 + ... in both
log(1 + L R + a) and L log(1 + R), and subtract:

    log(1 + F_t) - L log(1 + R_t) = a_t - (L^2 - L)/2 R_t^2 + (L^3 - L)/3 R_t^3 - L a_t R_t
                                    - (L^4 - L)/4 R_t^4 + L^2 a_t R_t^2 - a_t^2 / 2 + O(5).

Summing over days gives the identity in the form the code checks (`log_growth_approx`):

    log(V_T/V_0) = L log(S_T/S_0) - (L^2 - L)/2 sum R^2 + sum a                        (order 2)
                   + [(L^3 - L)/3 sum R^3 - L sum a R]                                 (order 3)
                   + [-(L^4 - L)/4 sum R^4 + L^2 sum a R^2 - sum a^2 / 2]              (order 4)     (1.2)

Three facts follow.

- L^2 - L = L(L - 1) > 0 for every L outside [0, 1], inverse funds included (L = -1: 2; L = -2: 6; L = -3: 12).
  Every leveraged or inverse fund is short realized variance. Leverage L and 1 - L carry the same variance term
  (2x and -1x; 3x and -2x).
- The cubic term (L^3 - L)/3 sum R^3 makes a bull fund long skewness and an inverse fund (L^3 - L < 0 for L < -1)
  short skewness.
- The quartic term -(L^4 - L)/4 sum R^4 is always negative and is the main bias of the order-2 formula at high
  volatility, because E[R^4] = 3 sigma^4 dt^2 > 0.

### 1.3 The continuous limit

Let dS/S = mu dt + sigma_t dW. As dt -> 0, sum R^2 -> integral of sigma_t^2 dt (the quadratic variation), the
higher sums vanish and sum a -> ((1 - L) r - b(L) s - ER) T. So

    V_T / V_0 = (S_T / S_0)^L exp( -(L^2 - L)/2 x integral_0^T sigma_t^2 dt - carry_T ),
    carry_T = ((L - 1) r + b(L) s + ER) T.                                                            (1.3)

This is Avellaneda and Zhang's eq. (10) with beta = L, f = ER and our spread s in place of their stock-borrow
cost lambda. S must be the total-return index: the fund's swaps pay or receive the index's dividends. In the DEV
tracking (section 2.8) the bull funds' carry is negative against the price index and positive against the total
return (SSO: -2.20% and +2.04% a year), so dividends do pass through.

### 1.4 Path dependence: when a fund beats L times the index

Over a horizon with index return X = S_T/S_0 - 1, realized variance RV = sum R^2 and log carry K, (1.3) says the
fund's return exceeds L X exactly when

    RV < RV*(X) = 2 [L log(1 + X) - log(1 + L X) - K] / (L^2 - L)          (1 + L X > 0).            (1.4)

Let f(X) = L log(1 + X) - log(1 + L X). Then f(0) = 0 and
f'(X) = L/(1 + X) - L/(1 + L X) = L (L - 1) X / ((1 + X)(1 + L X)), which for L > 1 is negative for X < 0 and
positive for X > 0. So f(X) >= 0 with its minimum at X = 0:

- **Chop loses.** With no net move (X = 0), RV* = -2K/(L^2 - L) < 0: the fund trails L times the index whatever
  the path, by the full variance term.
- **Trend wins.** A large move in either direction makes f(X) large, and the fund beats L times the index unless
  realized volatility was high. Large falls give a wider margin than equal rises, because the fund's losses
  compound on a shrinking base.

Boundary volatility sqrt(RV*) for a one-year horizon at zero carry (`theory_letf_s1_beat_region.csv`): the fund
beats L X if realized volatility is below this level.

| Index return X | 2x | 3x |
|---|---|---|
| -30% | 45.0% | 64.1% |
| -10% | 11.1% | 11.6% |
| 0 | never beats | never beats |
| +10% | 9.1% | 8.9% |
| +30% | 23.4% | 22.0% |
| +100% | 53.6% | 48.1% |

Deterministic paths (`theory_letf_s1_path_demo.csv`, zero costs):

| Path | Index | 2x | 3x | -1x | -3x |
|---|---|---|---|---|---|
| +1% a day for 10 days | +10.46% | +21.90% | +34.39% (3x index +31.39%) | -9.56% | -26.26% |
| five pairs of +10%, -9.09% (index flat) | 0 | -8.77% | -24.46% | -8.77% | -43.87% |
| one day of -20.47% (1987-10-19) | -20.47% | -40.94% | -61.41% | +20.47% | +61.41% |

In the simulation (`theory_letf_s1_identity_mc.csv`, 20,000 one-year GBM paths a cell, mu 8%, r 3%, s 0.5%, ER
0.9%) the fund ended above L times the index's return on 9.4% of paths at 2x and 14.3% at 3x when volatility was
15%, rising to 34% and 38% at 60% volatility. Against a static position (L units of the index financed at r and
never rebalanced) the daily-reset fund came out ahead on 21% (2x) and 26% (3x) of paths at 15% volatility and 36%
and 40% at 60%.

### 1.5 The zero floor and -1/L days

A bull fund is wiped out by a day with R <= -1/L (approximately, ignoring a day's carry): -50% for 2x, -33.3% for
3x. An inverse fund is wiped out by R >= 1/|L|: +100% for -1x, +50% for -2x, +33.3% for -3x. Counts on DEV dates
(`theory_letf_s1_dev_large_moves.csv`; DJI from 1992-01-03, RUT from 1987-09-11, SOX from 1994-05-05):

| Index | Worst day | Date | Days <= -5% | Days <= -10% | Days <= -33.3% | Days <= -50% |
|---|---|---|---|---|---|---|
| S&P 500 | -20.47% | 1987-10-19 | 21 | 1 | 0 | 0 |
| Nasdaq-100 | -15.08% | 1987-10-19 | 59 | 3 | 0 | 0 |
| Nasdaq Composite | -11.35% | 1987-10-19 | 40 | 1 | 0 | 0 |
| Dow (from 1992) | -7.87% | 2008-10-15 | 14 | 0 | 0 | 0 |
| Russell 2000 | -12.53% | 1987-10-19 | 31 | 2 | 0 | 0 |
| Semiconductors (SOX) | -11.64% | 2000-04-14 | 142 | 3 | 0 | 0 |

No index fell a third in a day on DEV, and none rose 20%: the best days were +11.58% (S&P 500, 2008-10-13) and
+18.77% (Nasdaq-100, 2001-01-03; a -3x fund would have lost 56% that day). On 1987-10-19 a 3x S&P 500 fund (none
existed before 2009) would have lost 61.4% in one session and a 2x fund 40.9%.

Single stocks are different. The 40 AI-universe names with DEV data (241,627 stock-days, 958.8 stock-years) had 9
days at or below -1/3 on 7 names (NVDA 2004-08-06; AMD 1987-10-19 and 1992-06-18; CDNS 1993-03-22 and 1999-04-21;
CIEN 1998-08-21; GLW 2002-07-31; AAPL 2000-09-29; EQIX 2001-04-06) and one day at or below -1/2 (AAPL, -51.9% on
2000-09-29). There were 103 days at or below -20%, 48 at or below -25%, and 20 at or above +1/3. That is about
0.0094 "-1/3 days" per stock-year: a spray of 20 single-stock 2x funds held for 10 years should expect about two
days on which one fund loses two thirds or more, and about a one-in-five chance of a complete wipe-out of one fund.
These names were chosen in 2026 and all survived to 2026 (a hindsight universe [LEARNED §4 lesson 13]); firms that
collapsed are missing, so the counts are lower bounds for a set of names chosen without hindsight.

A fat-tailed model makes the same point (`theory_letf_s1_wipeout_model.csv`: daily returns Student-t with 3
degrees of freedom scaled to sigma; with normal tails a wipe-out never happens in practice). Expected years to the
first wipe-out day: 3x at 15% volatility 1,481; at 25% 320; at 40% 78; at 60% 23. 2x at 40% 390; at 60% 116.
-3x at 60% 8.5. Index funds at index volatility are safe from the floor; single-stock and inverse funds at
single-stock volatility are not.

### 1.6 Checks for section 1

- **s1_chop_loses_trend_beats** (deterministic): 3x on the flat chop -24.46% (tolerance: below -20%); 3x on ten
  +1% days beats three times the index by 3.01 points.
- **s1_identity_orders** (seed SEED+10; 20,000 paths x 252 days for each of sigma 15/25/40/60% and L = 2, 3, -1,
  -2, -3; tolerances stated in the table above): at sigma <= 25% the mean absolute error of the order-2 formula is
  at most 0.0019 and of the order-4 formula 0.000020 per year; over all cells the order-4 error is at most 0.0029
  and never above order 2's; the beat rule (1.4) at order 3 agrees with the exact outcome on at least 99.82% of
  paths at sigma <= 40%.
- **s1_mean_drag** (seed SEED+10): the mean of log V_T - L log S_T matches the continuous prediction
  -(L^2 - L) sigma^2/2 - carry within 0.0534 (tolerance 0.06; the gap is the quartic term at 60% volatility, e.g.
  3x: -1.178 simulated against -1.159).
- **s1_dev_rows_dev_only**: every DEV series ends on or before 2018-12-31.

### 1.7 Sources for section 1 (all read 2026-12-18)

- M. Avellaneda and S. Zhang, "Path-dependence of Leveraged ETF returns", working paper dated May 19, 2009,
  https://math.nyu.edu/~avellane/LeveragedETF20090515.pdf (downloaded and converted to text). Supports: eq. (1)
  "R^L = beta R^S - ((beta - 1) r + f) dt"; eq. (10), the exponential formula with the realized-variance term
  (beta - beta^2)/2 x integral of sigma^2, which "is exact if the ETF price follows an Ito process"; "the holder of
  an LETF has negative exposure to the realized variance of the underlying asset. This holds irrespective of the
  sign of beta"; the formula "is tested empirically over quarterly horizons for 56 leveraged funds (44
  double-leveraged, 12 triple-leveraged)"; and that "similar results were obtained independently by Cheng and
  Madhavan ... which contains a formula similar to (10) without including finance and expense ratios".
- R. A. Jarrow, "Understanding the risk of leveraged ETFs", Finance Research Letters 7(3), 135-139, 2010; abstract
  at https://econpapers.repec.org/RePEc:eee:finlet:v:7:y:2010:i:3:p:135-139 and
  https://ideas.repec.org/a/eee/finlet/v7y2010i3p135-139.html. Supports: a k-times fund is "a dynamic portfolio in
  the ETF and a money market account", and "a k-times leveraged ETF will not earn k times the return of the ETF. It
  differs due to a term involving the ETF's volatility and the interest paid on the borrowing".
- Cheng and Madhavan (2009) could not be fetched (SSRN returned 403, the JOIM PDF and page 404). It is cited here
  only through the two statements about it in Avellaneda-Zhang (above) and Tuzun (section 7).

## 2. Growth of each vehicle

### 2.1 The growth rate

Take constant sigma in (1.3) and log S_T = (mu - sigma^2/2) T + sigma W_T. Then

    E[log V_T]/T = L (mu - sigma^2/2) - (L^2 - L) sigma^2/2 + (1 - L) r - b(L) s - ER
                 = r + L (mu - r) - L^2 sigma^2/2 - b(L) s - ER  =:  g_L.                             (2.1)

(Collect L mu - L sigma^2/2 - L^2 sigma^2/2 + L sigma^2/2 + r - L r.) L = 0 is cash (g_0 = r) and L = 1 is a 1x
fund (b = 0, ER = 0.09%). The fund's log volatility is |L| sigma. Conventions:

- mu is the arithmetic drift of the **total** return. The funds pass dividends through their swaps (section 1.3),
  so no dividend term appears; against the price index a bull fund gains L times the dividend yield and an inverse
  fund pays it.
- An inverse fund has g_L = r + L p - L^2 sigma^2/2 - |L| s - ER with L < 0: it is a bet that the premium is
  negative over the holding period, and it pays the same kind of variance drag as a bull fund.
- (1 - L) r is the financing: a bull fund pays r on L - 1 units, an inverse fund earns r on 1 - L units.

The exact discrete growth (`discrete_growth`, Gauss-Hermite quadrature of 252 E[log(1 + F)]) differs from (2.1) by
at most 0.00055 a year at sigma <= 25% for the leverages the check covers (L = 1, 2, 3, -1, -2; check 7). At -3x
the gap is larger: 0.0020 a year at sigma 25% (mu 10%, r 4.5%; verification section).

### 2.2 Break-even premiums

Setting g_L against the alternatives and solving for p = mu - r:

    L-fund vs 1x fund (L > 1):  p >= (L + 1) sigma^2/2 + s + (ER_L - ER_1)/(L - 1)
    3x fund vs 2x fund:          p >= 5 sigma^2/2 + s
    L-fund vs cash (L > 0):      p >= L sigma^2/2 + (b(L) s + ER)/L
    zero-growth volatility:      sigma_0 = sqrt(2 (L p - b(L) s - ER)) / L                              (2.2)

For example the first line: g_L - g_1 = (L - 1) p - (L^2 - 1) sigma^2/2 - (L - 1) s - (ER_L - ER_1) >= 0;
divide by L - 1. Values (`theory_letf_s2_breakeven.csv`, premium in % a year; s 0.5%, ER 0.9%, 1x ER 0.09%):

| sigma | 2x vs 1x | 3x vs 1x | 3x vs 2x | 2x vs cash | 3x vs cash |
|---|---|---|---|---|---|
| 10% | 2.81 | 2.91 | 3.00 | 1.70 | 2.13 |
| 15% | 4.69 | 5.41 | 6.13 | 2.95 | 4.01 |
| 18% | 6.17 | 7.39 | 8.60 | 3.94 | 5.49 |
| 20% | 7.31 | 8.91 | 10.50 | 4.70 | 6.63 |
| 25% | 10.69 | 13.41 | 16.13 | 6.95 | 10.01 |
| 30% | 14.81 | 18.91 | 23.00 | 9.70 | 14.13 |
| 40% | 25.31 | 32.91 | 40.50 | 16.70 | 24.63 |
| 50% | 38.81 | 50.91 | 63.00 | 25.70 | 38.13 |
| 60% | 55.31 | 72.91 | 90.50 | 36.70 | 54.63 |

At an assumed 5% premium the zero-growth volatility is 20.7% for a 2x fund and 17.1% for a 3x fund.

### 2.3 Merton-Kelly leverage

g_L is a concave quadratic in L with a kink at L = 1, where borrowing (and the spread) starts. Maximizing over
L >= 0:

    L* = p / sigma^2            if that is <= 1,
    L* = (p - s) / sigma^2      if that is >= 1,
    L* = 1                      otherwise (the kink).                                                  (2.3)

Ignoring costs, growth at a fraction c of Kelly is r + c (2 - c) (g_K - r), with g_K - r = p^2/(2 sigma^2): half
Kelly keeps 3/4 of the excess growth, 2 x Kelly keeps none, and more than 2 x Kelly loses to cash. With costs the
loss starts earlier, because g(2 L*) = r + s - ER < r. The expense ratio is a fixed cost of owning any leveraged
fund, so the choice among real funds compares g at L = 0, 1, 2, 3 (next table).

### 2.4 Which L maximizes growth

Best L in {0 (cash), 1, 2, 3} by volatility and premium (`theory_letf_s2_grid.csv`; r from 0% to 5% never changes
the answer in any cell, because r enters every g_L only through p):

| sigma | p 0% | 2.5% | 5% | 7.5% | 10% | 12.5% | 15% |
|---|---|---|---|---|---|---|---|
| 10% | 0 | 1 | 3 | 3 | 3 | 3 | 3 |
| 15% | 0 | 1 | 2 | 3 | 3 | 3 | 3 |
| 20% | 0 | 1 | 1 | 2 | 2 | 3 | 3 |
| 25% | 0 | 0 | 1 | 1 | 1 | 2 | 2 |
| 30% | 0 | 0 | 1 | 1 | 1 | 1 | 2 |
| 35% | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| 40% | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| 45% | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| 50% | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| 55% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 60% | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

A 3x fund is best only at volatility of 20% or less with a high premium; a 2x fund in a narrow band; above 50%
volatility no fund beats cash at any premium up to 15%.

### 2.5 DEV volatility and T-bill rates by decade (descriptive)

Annualized standard deviation of daily log returns: price-index closes for the indices, dividend-adjusted closes
for the ETFs and stocks (`theory_letf_s2_dev_vol_by_decade.csv`; ETF rows start at each fund's listing; dividends
add almost nothing to daily variance):

| Series | 1986-89 | 1990-99 | 2000-09 | 2010-18 | DEV |
|---|---|---|---|---|---|
| S&P 500 | 21.3% | 14.1% | 22.2% | 15.0% | 18.1% |
| Nasdaq-100 | 21.6% | 24.0% | 35.2% | 17.4% | 26.3% |
| Dow | | 13.8% | 20.9% | 14.3% | 16.9% |
| Russell 2000 | 18.6% | 12.6% | 26.9% | 20.0% | 20.5% |
| Semiconductors (SOX) | | 39.2% | 46.2% | 24.0% | 37.8% |
| XLK | | 28.3% | 31.2% | 16.9% | 25.6% |
| SMH | | | 42.8% | 22.3% | 34.4% |
| QQQ | | 31.2% | 34.5% | 17.4% | 27.9% |
| SPY | | 15.5% | 22.4% | 14.9% | 18.3% |
| AI names (median of 40) | 52.3% | 59.4% | 54.5% | 30.2% | 47.9% |
| T-bill mean | 6.78% | 4.95% | 2.75% | 0.41% | 3.27% |

Without its five largest absolute daily moves, the S&P 500's DEV volatility is 17.3% instead of 18.1%.

Implications at DEV volatility (formula; the premiums are assumptions):

| Series | sigma | p for 1x to beat cash | 2x to beat cash | 3x to beat cash | 2x to beat 1x | 3x to beat 1x | L* at p = 5% | 2x / 3x as multiples of Kelly at p = 5% |
|---|---|---|---|---|---|---|---|---|
| S&P 500 | 18.1% | 1.72% | 3.97% | 5.54% | 6.21% | 7.44% | 1.38 | 1.45 / 2.18 |
| Dow | 16.9% | 1.52% | 3.56% | 4.92% | 5.60% | 6.62% | 1.57 | 1.27 / 1.91 |
| Russell 2000 | 20.5% | 2.19% | 4.90% | 6.94% | 7.62% | 9.31% | 1.07 | 1.87 / 2.80 |
| Nasdaq Composite | 22.1% | 2.53% | 5.57% | 7.94% | 8.62% | 10.65% | 1.00 | |
| Nasdaq-100 | 26.3% | 3.54% | 7.60% | 10.99% | 11.66% | 14.71% | 0.72 | 2.76 / 4.14 |
| XLK | 25.6% | 3.37% | 7.25% | 10.46% | 11.14% | 14.01% | 0.76 | |
| Semiconductors (SOX) | 37.8% | 7.24% | 14.99% | 22.07% | 22.75% | 29.49% | 0.35 | 5.72 / 8.57 |
| SMH | 34.4% | 6.02% | 12.56% | 18.43% | 19.11% | 24.63% | 0.42 | |
| AI names (median) | 47.9% | 11.57% | 23.67% | 35.08% | 35.76% | 46.84% | 0.22 | 9.19 / 13.78 |

Formula (2.1) evaluated at each decade's realized S&P 500 volatility and mean T-bill rate prefers, at assumed
premiums of 3% / 5% / 7%, L = 1 / 1 / 1 in 1986-89, 1 / 2 / 3 in the 1990s, 1 / 1 / 1 in the 2000s, 1 / 2 / 3 in
2010-18 and 1 / 1 / 2 at the volatility of all of DEV. These are not realized outcomes: the premium is assumed. The
leveraged index fund is a low-volatility-decade vehicle; at DEV volatility the formula never prefers a 2x or 3x fund
on the Nasdaq-100, semiconductors or a median AI stock at any assumed premium up to 7%.

### 2.6 What 2026-like rates cost

The carry relative to L times the index is (L - 1)(r + s) + ER (`theory_letf_s2_rate_cost.csv`, s 0.5%, ER 0.9%):

| r | 2x carry | 3x carry |
|---|---|---|
| 0.25% | 1.65% | 2.40% |
| 1% | 2.40% | 3.90% |
| 2% | 3.40% | 5.90% |
| 3% | 4.40% | 7.90% |
| 4% | 5.40% | 9.90% |
| 4.5% | 5.90% ($590 per $10,000) | 10.90% ($1,090 per $10,000) |
| 5% | 6.40% | 11.90% |

Of the 4.5% case, the rate part is 4.5% for 2x and 9.0% for 3x. Whether that is a real cost depends on what moves
with r. If the expected total return mu rises one-for-one with r (a fixed premium p), r cancels from
g_L - r = L p - L^2 sigma^2/2 - b s - ER and does not change the choice of L (section 2.4). If mu is fixed,
dg_L/dr = -(L - 1): each point of T-bill yield costs a 2x fund one point and a 3x fund two points of growth a
year, while cash gains one point. Rates matter for leveraged funds exactly to the extent they compress the
premium.

### 2.7 Holding an L-fund at a weight below 1

With weight w in an L-fund and 1 - w in T-bills, exposure is w L and the cost is w (b s + ER), so

    g(w) = r + w L p - (w L sigma)^2 / 2 - w (b(L) s + ER),    w* = (L p - b(L) s - ER) / (L^2 sigma^2).  (2.4)

At the S&P 500's DEV volatility and p = 5%, w* is 0.658 in a 2x fund (exposure 1.32) and 0.445 in a 3x fund
(exposure 1.34). But a leveraged fund diluted with cash to exposure 1 or less is strictly worse than a 1x fund at
the same exposure: a 2x fund at w = 0.5 grows 5.67% a year against 6.28% for the 1x fund at w = 1, because it pays
w (s + ER) = 0.70% for what the 1x fund does for 0.09%. "Pumping" a 2x fund against cash only pays half the carry
([LEARNED §1.9], T08).

### 2.8 Tracking of actual index funds on DEV (tracking statistics only)

Each fund's daily return F_t is compared with the costless identity L R_t + (1 - L) rf_t, from the fund's listing
to 2018-12-31, skipping the first 20 sessions (`dev_tracking`, `theory_letf_s2_dev_tracking.csv`). R_t is the
daily return of the price index for the columns slope/L, R^2, RMS daily error, days with error > 1% and carry vs
price index, and of the total-return proxy for the last column. slope/L and R^2 come from an OLS regression (with an
intercept) of F_t on the price-index return. "Carry" is minus 252 times the mean daily deviation
d_t = F_t - [L R_t + (1 - L) rf_t], with the slope held at L (it is not the regression intercept); its standard
error, 252 sd(d_t)/sqrt(n), is in the last column. (Wording corrected in the verification; the numbers are
unchanged.)

| Fund | L | Index (total-return proxy) | From | slope/L | R^2 | RMS daily error | days with error > 1% | carry vs price index | carry vs total return (SE) |
|---|---|---|---|---|---|---|---|---|---|
| SSO | 2 | S&P 500 (^SP500TR) | 2006-07-21 | 0.963 | 0.987 | 0.29% | 46 | -2.20% | 2.04% (1.30) |
| SDS | -2 | S&P 500 | 2006-08-11 | 0.969 | 0.988 | 0.27% | 41 | +5.03% | 0.79% (1.23) |
| UPRO | 3 | S&P 500 | 2009-07-27 | 0.988 | 0.994 | 0.21% | 9 | -4.17% | 2.11% (1.11) |
| SPXU | -3 | S&P 500 | 2009-07-27 | 0.988 | 0.994 | 0.22% | 3 | +7.10% | 0.82% (1.14) |
| SPXL | 3 | S&P 500 | 2008-12-05 | 0.987 | 0.995 | 0.23% | 21 | -4.25% | 2.13% (1.16) |
| SPXS | -3 | S&P 500 | 2008-12-19 | 0.992 | 0.995 | 0.23% | 13 | +8.99% | 2.60% (1.13) |
| QLD | 2 | Nasdaq-100 (QQQ) | 2006-07-21 | 0.960 | 0.986 | 0.31% | 86 | +0.25% | 1.65% (1.38) |
| QID | -2 | Nasdaq-100 | 2006-08-11 | 0.960 | 0.986 | 0.32% | 78 | +3.44% | 2.03% (1.43) |
| TQQQ | 3 | Nasdaq-100 | 2010-03-15 | 0.983 | 0.996 | 0.17% | 4 | -1.13% | 1.80% (0.91) |
| SQQQ | -3 | Nasdaq-100 | 2010-03-15 | 0.985 | 0.996 | 0.19% | 12 | +4.68% | 1.75% (1.00) |
| DDM | 2 | Dow (DIA) | 2006-07-21 | 0.960 | 0.980 | 0.35% | 39 | -3.10% | 1.80% (1.55) |
| DXD | -2 | Dow | 2006-08-11 | 0.968 | 0.987 | 0.29% | 34 | +6.19% | 1.27% (1.30) |
| UDOW | 3 | Dow | 2010-03-15 | 0.988 | 0.995 | 0.17% | 4 | -5.34% | 1.68% (0.89) |
| SDOW | -3 | Dow | 2010-03-15 | 0.985 | 0.996 | 0.15% | 2 | +8.44% | 1.42% (0.81) |
| UWM | 2 | Russell 2000 (IWM) | 2007-02-26 | 0.977 | 0.986 | 0.30% | 79 | -1.34% | 1.25% (1.38) |
| TWM | -2 | Russell 2000 | 2007-02-26 | 0.978 | 0.986 | 0.28% | 90 | +5.45% | 2.86% (1.30) |
| TNA | 3 | Russell 2000 | 2008-12-19 | 0.959 | 0.992 | 0.20% | 76 | -1.08% | 2.46% (0.99) |
| TZA | -3 | Russell 2000 | 2008-12-19 | 0.965 | 0.993 | 0.22% | 68 | +9.45% | 5.91% (1.08) |
| URTY | 3 | Russell 2000 | 2010-03-15 | 0.974 | 0.994 | 0.20% | 18 | -2.49% | 1.41% (1.05) |
| SOXL | 3 | Semiconductors (SOXX) | 2010-04-12 | 0.986 | 0.997 | 0.35% | 15 | -2.28% | 1.24% (1.86) |
| SOXS | -3 | Semiconductors | 2010-04-12 | 0.988 | 0.997 | 0.36% | 10 | +8.20% | 4.67% (1.96) |
| USD | 2 | Semiconductors | 2007-03-05 | 0.915 | 0.924 | 0.88% | 666 | -0.86% | 1.71% (4.09) |
| TECL | 3 | XLK | 2009-01-30 | 1.012 | 0.983 | 0.45% | 116 | +1.72% | 1.72% (2.26) |
| TECS | -3 | XLK | 2009-01-30 | 1.010 | 0.981 | 0.48% | 126 | +4.39% | 4.39% (2.40) |
| ROM | 2 | IYW | 2007-03-05 | 0.993 | 0.975 | 0.43% | 93 | +1.18% | 1.18% (2.01) |

Medians: slope/L 0.983, R^2 0.992, RMS daily error 0.28%, carry 1.71% (bull) and 2.03% (inverse) a year against
total return, implied spread about 0.50% and 0.54% at an expense ratio of 0.95%. Slopes are slightly below 1
(median 0.983); the cause was not investigated here (candidates are closing-price timing and dividend dates in the
proxies). The identity holds at index level as it did for the single-stock funds [LEARNED §1.9]. USD tracked the
SOX poorly (R^2 0.924, 666 days with errors above 1%), and the ETF proxies (QQQ, DIA, IWM, SOXX, XLK, IYW) are net
of their own expense ratios, so the carries against them are understated by a few basis points.

### 2.9 Exposure through a mix of funds

Without margin, exposure e in [0, 3] can be held as a weight in one fund (section 2.7) or as a mix of two funds on
the same index. Let c(L) = b(L) s + ER_L be a fund's annual cost (c(0) = 0 for cash). A mix with weight w in an
L_hi fund and 1 - w in an L_lo fund, rebalanced daily, has daily return

    w F(L_hi) + (1 - w) F(L_lo) = rf + e (R - rf) - (w c(L_hi) + (1 - w) c(L_lo)) dt,   e = w L_hi + (1 - w) L_lo,

because F is linear in R before the floor. So the mix **is** a daily-reset fund with leverage e and cost equal to
the weighted cost. The cheapest way to hold e is the lower convex hull of the points (L, c(L)). Under the cost
model, c = 0, 0.09%, 1.40%, 1.90% at L = 0, 1, 2, 3. The point (2, 1.40%) lies above the chord from (1, 0.09%) to
(3, 1.90%), whose midpoint is 0.995%. So:

    0.5 F(1x) + 0.5 F(3x) = F(2x) + 0.5 (ER_lev - ER_1x) dt            (exact, every day)          (2.5)

and the 50/50 mix beats the 2x fund by 0.405% a year ($40.50 per $10,000) with identical exposure, financing and
variance. The gain comes from the expense ratio, which is charged per dollar of fund rather than per unit of
exposure. It survives any spread s >= 0 as long as the leveraged funds' expense ratios are similar and the 1x fund
is cheaper. Below e = 1 the hull is the chord from cash to the 1x fund: a leveraged fund only adds cost there.

Growth-optimal exposure through the cheapest mix against holding one fund at weight 1 (`theory_letf_s2_fund_mix.csv`,
formula; r 3%; sigma 13.26%, 18.08% and 28.06% are the S&P 500's DEV volatility above its 200-day average, overall
and below it):

| sigma | p | best e | held as | growth | best single fund (growth) | gain |
|---|---|---|---|---|---|---|
| 13.26% | 3% | 1.19 | 90% 1x + 10% 3x | 5.06% | 1x (5.03%) | +0.03% |
| 13.26% | 5% | 2.33 | 34% 1x + 66% 3x | 8.58% | 3x (8.19%) | +0.40% |
| 13.26% | 7% | 3.00 | 3x | 14.19% | 3x (14.19%) | 0 |
| 18.08% | 3% | 0.89 | 11% cash + 89% 1x | 4.30% | 1x (4.28%) | +0.02% |
| 18.08% | 5% | 1.25 | 87% 1x + 13% 3x | 6.38% | 1x (6.28%) | +0.10% |
| 18.08% | 7% | 1.87 | 57% 1x + 43% 3x | 9.50% | 2x (9.06%) | +0.43% |
| 28.06% | 3% | 0.37 | 63% cash + 37% 1x | 3.54% | 1x (1.97%) | +1.56% |
| 28.06% | 5% | 0.62 | 38% cash + 62% 1x | 4.53% | 1x (3.97%) | +0.56% |
| 28.06% | 7% | 0.88 | 12% cash + 88% 1x | 6.03% | 1x (5.97%) | +0.06% |

The simulation (`theory_letf_s2_fund_mix_mc.csv`, seed SEED+21, 2,000 paths of 20 years, sigma 18.08%, p 5%,
r 3%) confirms (2.5) and shows that the mix does not need daily rebalancing:

| Holding | Rebalanced every | Growth (SE) | Mix minus 2x fund, paired (SE) |
|---|---|---|---|
| 2x fund | - | 4.885% (0.182) | - |
| 50% 1x + 50% 3x | 1 session | 5.290% (0.182) | +0.405% (0.000) |
| 50% 1x + 50% 3x | 5 sessions | 5.288% | +0.404% (0.001) |
| 50% 1x + 50% 3x | 21 sessions | 5.289% | +0.404% (0.003) |
| 50% 1x + 50% 3x | 63 sessions | 5.285% | +0.400% (0.006) |
| 50% 1x + 50% 3x | never | 5.407% | +0.522% (0.046; exposure drifts toward the 1x fund) |

The formula gives 5.467% for the daily mix (z -0.97) and 5.062% for the 2x fund.

### 2.10 Checks for section 2

- **s2_grid_best_vs_Lstar** (deterministic): no cell of the grid has 3x best while L* < 1.5.
- **s2_mc_vs_discrete** (seed SEED+20; 4,000 paths per cell): simulated growth against the exact discrete growth,
  max |z| 2.09 (tolerance 4).
- **s2_discrete_vs_continuous** (deterministic, Gauss-Hermite): at most 0.00055 a year apart at sigma <= 25%
  (tolerance 0.002).
- **s2_fund_mix_dominates** (deterministic): in all 27 cells the cheapest-mix optimum is at least as good as every
  single fund at weight 1 (tolerance -1e-9).
- **s2_fund_mix_mc** (seed SEED+21): daily mix against the formula z = -0.97 (tolerance 4); the paired gain over the
  2x fund 0.00405 against the cost gap 0.00405 (tolerance 5% relative); the monthly-rebalanced mix keeps 0.00404
  (SE 0.00003; tolerance > 3 SE).
- **s2_tracking_slope** (DEV data): slope/L within [0.9, 1.1] for every fund with R^2 > 0.95.

### 2.11 Sources for section 2 (all read 2026-12-18)

- Avellaneda and Zhang (2009), as in 1.7: eqs. (1), (8)-(10) carry the financing term ((1 - beta) r - f) and, for
  bearish funds, the borrow cost lambda; this is the source of the carry in (2.1).
- Jarrow (2010), as in 1.7: the gap from k times the return is "a term involving the ETF's volatility and the
  interest paid on the borrowing".
- E. O. Thorp, "The Kelly criterion in blackjack, sports betting, and the stock market", Handbook of Asset and
  Liability Management, Volume 1, Elsevier, 2006, PDF at https://www.gwern.net/doc/statistics/decision/2006-thorp.pdf
  (downloaded and converted to text). Supports: "'half Kelly' has 3/4 the growth rate but much less chance of a big
  loss" and (section 3) the drawdown law. The c(2 - c) form and (2.3) are derived here, not quoted.

## 3. Spray: baskets, staging and Kelly sizing

"Spray" can mean two things: several leveraged funds at once (a basket) or one position entered in steps (staging).
Sections 3.1-3.3 treat baskets, 3.4-3.6 the sizing that decides whether any spray survives, and 3.7 staging.

### 3.1 A daily-rebalanced basket of L-funds is the L-fund of the basket

Take N funds with the same leverage L on indices with daily returns R_i, each with cost c = b(L) s + ER, and hold
them in weights w_i (sum 1) reset every day. By (1.1), before the floor,

    sum_i w_i F_i = sum_i w_i [rf + L (R_i - rf) - c dt] = rf + L (R_p - rf) - c dt,   R_p = sum_i w_i R_i.   (3.1)

So the basket of funds **is** a daily-reset L-fund on the daily-rebalanced index basket R_p (check
s3_basket_identity: the two differ by at most 5.6e-17 a day in the simulation). The floor binds fund by fund,
which only helps the basket of funds: a fund that is wiped out costs the basket its weight w_i, while an L-fund on
the basket would lose L w_i times the index's fall.

Apply (2.1) to R_p, with mu_p = sum w_i mu_i and sigma_p^2 = w' Sigma w:

    g_basket            = r + L (mu_p - r) - L^2 sigma_p^2 / 2 - c
    sum_i w_i g_i       = r + L (mu_p - r) - L^2 (sum_i w_i sigma_i^2) / 2 - c
    g_basket - sum w g  = (L^2 / 2) (sum_i w_i sigma_i^2 - w' Sigma w) = L^2 gamma*.                       (3.2)

gamma* is Fernholz's excess growth rate (Fernholz and Karatzas, eq. (1.13)), which is non-negative for any
long-only portfolio. Spraying lowers the drag from the members' average L^2 sum w sigma^2 / 2 to the basket's
L^2 sigma_p^2 / 2, and leverage multiplies the ordinary rebalancing gain by L^2. With N equally weighted names of
equal volatility sigma and equal correlation rho, sigma_p^2 = sigma^2 (rho + (1 - rho)/N) and

    gamma* = sigma^2 (1 - rho)(1 - 1/N) / 2.                                                                 (3.3)

The gain depends on the correlation, not on the count: past ten names, (1 - 1/N) is above 0.9. The basket does
not diversify the per-fund carry c, which is paid on every dollar.

### 3.2 How often to rebalance, and the never-rebalanced basket

Simulation (`theory_letf_s3_basket_mc.csv`, seed SEED+30, 2,000 paths of 10 years): four indices with volatility
16%, 22%, 35% and 25%, drift 8%, 10%, 12% and 9%, pairwise correlation 0.7; 3x funds in equal weights; r 3% and the
cost model. gamma* = 0.894% and L^2 gamma* = 8.04% a year. The members alone grow at 4.58%, 0.32%, -27.0% and -9.0%
a year (formula); their weighted average is -7.79% (simulated -8.13%).

| Rebalanced every | Basket growth (SE) | Basket minus weighted members, paired (SE) | Share of L^2 gamma* |
|---|---|---|---|
| 1 session | -0.05% (0.45) | 8.08% (0.003) | 1.005 |
| 5 sessions | -0.05% | 8.08% (0.007) | 1.004 |
| 21 sessions | -0.03% | 8.10% (0.015) | 1.006 |
| 63 sessions | -0.04% | 8.09% (0.026) | 1.006 |
| 252 sessions | +0.09% | 8.22% (0.050) | 1.022 |
| never | +1.31% (0.39) | 9.44% (0.13) | 1.174 |

The formula (3.2) gives +0.26% for the daily basket (simulated -0.05%, z -0.67). Rebalancing monthly or quarterly
keeps the whole diversification term: the funds already reset daily inside, so the investor only has to keep the
weights from drifting far.

The never-rebalanced basket did best here for a reason that is not a free lunch. A buy-and-hold basket's log value
is log(sum w_i V_i) >= sum w_i log V_i (Jensen), and over long horizons it grows at the rate of its fastest-growing
member (4.58% here, against +0.26% for the daily basket): it ends up holding mostly the 16%-volatility fund.
Rebalancing into a 3x fund that grows at -27% a year feeds a loser. The remedy is not to hold a 3x fund on a
35%-volatility index at all (section 2.4), not to skip rebalancing.

### 3.3 DEV correlations: how big the diversification term is (descriptive)

Equal-weight baskets, daily log returns on DEV dates from the first date all members exist
(`theory_letf_s3_dev_corr_groups.csv` and `..._pairs.csv`). "Drag" in this section is the full quadratic term
L^2 sigma^2 / 2 of (2.1), shown at 2x for the average member and for the basket. It includes the L sigma^2 / 2 that
L times the index's own log return also pays; the drag relative to L times the index (section 1) is
(L^2 - L) sigma^2 / 2.

| Group | Names | From | Mean vol | Mean pairwise corr | Basket vol | gamma* | Gain at 2x (4 gamma*) | Gain at 3x (9 gamma*) | Member drag 2x | Basket drag 2x |
|---|---|---|---|---|---|---|---|---|---|---|
| Broad indices (S&P 500, Nasdaq-100, Dow, Russell 2000) | 4 | 1992 | 20.7% | 0.83 | 19.3% | 0.37% | 1.5% | 3.4% | 8.9% | 7.4% |
| Tech and semis (Nasdaq-100, SOX, XLK) | 3 | 1998-12 | 30.6% | 0.89 | 29.4% | 0.50% | 2.0% | 4.5% | 19.3% | 17.3% |
| Nine sector funds (XLB ... XLY) | 9 | 1998-12 | 22.4% | 0.60 | 18.0% | 0.98% | 3.9% | 8.8% | 10.4% | 6.5% |
| AI universe, semiconductors | 14 | 2010 | 34.2% | 0.50 | 24.7% | 3.16% | 12.6% | 28.5% | 24.9% | 12.2% |
| AI universe, platforms | 11 | 2012-07 | 26.9% | 0.40 | 18.2% | 2.16% | 8.6% | 19.5% | 15.3% | 6.6% |
| AI universe, all with data from 2013 | 39 | 2013 | 29.6% | 0.37 | 18.0% | 3.14% | 12.5% | 28.2% | 19.0% | 6.5% |

Pairwise correlations: S&P 500 and Dow 0.962, Nasdaq-100 and XLK 0.955, Nasdaq-100 and SOX 0.855, SOX and XLK 0.853,
Nasdaq-100 and Dow 0.738 (the lowest broad pair). Among the 14 AI semiconductor names the median pair is 0.489
(highest LRCX-KLAC 0.772); among the 11 platform names 0.395.

What this means for a spray of funds:

- **Funds on the four broad indices are nearly one bet.** At 3x their basket's quadratic drag is 16.8% a year
  against 20.1% for the average member: a 3.4% gain.
- **The gain is against the average member, not against the S&P 500 alone** (verification, same dates as each
  basket, volatilities only). On 1992-2018 the S&P 500's volatility was 17.75% against the broad basket's 19.3%, so
  the basket's quadratic term at 3x is 2.6 points a year larger than the S&P 500 fund's. On 1998-12-23..2018 the
  S&P 500's was 19.1% against the nine-sector basket's 18.0%, so that basket's term is 1.8 points smaller at 3x and
  0.8 at 2x, at an equal premium (an equal-weight sector basket is a different portfolio from the index, with its
  own premium).
- **Nasdaq-100, semiconductor and technology funds are one bet** (correlations 0.85-0.96). A spray of 3x funds
  on the three still pays a quadratic drag of 38.9% a year (basket volatility 29.4%); relative to three times the
  basket's log return it is 25.9%.
- **Sector and single-name baskets diversify much more,** but the single-stock 2x funds carried a median 12.8% a
  year [LEARNED §1.9], about seven times the DEV index-fund carry and about twice what the cost model gives a 2x
  index fund at r = 4.5% (5.9%, section 2.6). The basket removes part of the variance drag; it does not remove the
  carry.
- These correlations are averages over all DEV days. Whether they rise in sell-offs, which would shrink gamma*
  exactly when the drag is largest, was not measured here; a pre-registered test should report gamma* by state
  (section 9). The AI groups are a hindsight universe from 2010-13 on [LEARNED §4 lesson 13].

### 3.4 Fractional Kelly when the premium is estimated

The Kelly exposure p / sigma^2 needs the premium p, which is estimated with error. Suppose p-hat ~ N(p, sigma^2/n)
from n years of data and the investor holds c times the estimated Kelly exposure, e = c p-hat / sigma^2. Excess
growth over cash is e p - e^2 sigma^2 / 2 (costs aside). Averaging over p-hat:

    E[g] = c p^2 / sigma^2 - c^2 (p^2 + sigma^2/n) / (2 sigma^2) = (p^2/sigma^2)(c - c^2/2) - c^2 / (2n),
    best c:  c* = p^2 / (p^2 + sigma^2/n) = t^2 / (1 + t^2),   t = p sqrt(n) / sigma.                       (3.4)

[LEARNED §3.8] records the same shrinkage. Values at p = 6% and sigma = 18% (full-information Kelly growth 5.56% a
year over cash; `theory_letf_s3_frac_kelly.csv`, 400,000 draws per cell, seed SEED+31):

| Years of data | t of the premium | c* | E[g] at c* | E[g] at half Kelly | E[g] at full Kelly |
|---|---|---|---|---|---|
| 5 | 0.75 | 0.36 | 1.98% | 1.67% | -4.44% |
| 10 | 1.05 | 0.53 | 2.92% | 2.92% | 0.56% |
| 20 | 1.49 | 0.69 | 3.83% | 3.54% | 3.06% |
| 33 (DEV) | 1.91 | 0.79 | 4.37% | 3.79% | 4.04% |
| 100 | 3.33 | 0.92 | 5.10% | 4.04% | 5.06% |

Even 33 years of data leave the premium's standard error at sigma / sqrt(33) = 3.1% a year, so the Kelly leverage
p / sigma^2 at the S&P 500's DEV volatility has a standard error of about 0.96 units of leverage: the data cannot
tell whether the growth-optimal vehicle is 1x or 2x. Shrink toward less leverage.

### 3.5 The drawdown law

At a constant fraction c of Kelly, exposure k = c p / sigma^2 rebalanced continuously, log wealth is a Brownian
motion with drift nu = (c - c^2/2) p^2 / sigma^2 and volatility s = c p / sigma. A Brownian motion with drift
nu > 0 ever falls d below its start with probability exp(-2 nu d / s^2). With d = -log(alpha):

    P(wealth ever falls to alpha x a given level) = alpha^(2 nu / s^2) = alpha^((2 - c)/c) = alpha^(2/c - 1),
    and = 1 for c >= 2.                                                                                      (3.5)

This is Thorp's eq. (7.13). It holds from any starting level, including every new peak. Values
(`theory_letf_s3_drawdown.csv` and `..._max_drawdown.csv`; p 6%, sigma 18%; daily simulation of 4,000 paths of 50
years, seed SEED+32):

| Fraction of Kelly | Growth over cash | P(ever -50%) formula | by 50 years, daily MC | P(ever -30%) formula | by 50 years, MC | Median max drawdown in 10 / 30 years | P(max drawdown >= 50%) in 10 / 30 years |
|---|---|---|---|---|---|---|---|
| 0.25 | 2.43% | 0.8% | 0.7% | 8.2% | 8.5% | 20% / 28% | 0.2% / 2.4% |
| 0.5 | 4.17% | 12.5% | 12.0% | 34.3% | 32.9% | 37% / 50% | 16% / 51% |
| 1 | 5.56% | 50% | 47.6% | 70% | 67.8% | 63% / 79% | 83% / 99.7% |
| 1.5 | 4.17% | 79.4% | 72.9% | 88.8% | 85.0% | 80% / 93% | 99.2% / 100% |
| 2 | 0 | 100% | 87.9% | 100% | 93.1% | 91% / 98% | 100% / 100% |
| 2.5 | -6.94% | 100% | 96.0% | 100% | 98.1% | 96% / 99.8% | 100% / 100% |

(The 50-year columns are below the "ever" formula because 50 years is a finite horizon; the BGK-shifted finite-
horizon formula matches them, check 15.) (3.5) measures wealth relative to cash (log wealth minus r t), for an
exposure that is a fraction c of the cost-free Kelly exposure p/sigma^2, with no fund costs. For a fund, use the
drift and volatility of (2.1) directly: P(ever halving from a peak) = 0.5^(2 nu / (L sigma)^2) for a log drift
nu > 0, and 1 for nu <= 0. At the S&P 500's DEV volatility and an assumed 5% premium (corrected in the
verification):

| Fund | No costs, relative to cash | Spread, relative to cash | Spread and 0.9% ER, relative to cash | Nominal dollars at r = 3%, all costs |
|---|---|---|---|---|
| 2x | 0.69 | 0.73 | 0.80 | 0.58 |
| 3x | 0.99 | 1 (negative drift) | 1 (negative drift) | 0.94 |

The first version gave 0.77 for the 2x fund by putting c = 2/1.38 = 1.45 (a fraction of the spread-adjusted Kelly)
into the cost-free formula 0.5^(2/c - 1); that mixes the two conventions (it implies a cost of 1.0% a year). A 2x
fund is 1.45 x the spread-adjusted Kelly exposure and a 3x fund 2.18 x. On the Nasdaq-100 a 2x fund is 2.76 x
Kelly. Fat tails and volatility clustering make these numbers worse, not better.

### 3.6 Why more than 2 x Kelly loses

From (2.3), ignoring costs, g(c) - r = c (2 - c)(g_K - r): growth over cash is zero at c = 2 and negative beyond.
With costs it turns negative earlier: at L = 2 L*, with L* = (p - s)/sigma^2,
g = r + 2 L* (p - s) + s - 2 L* (p - s) - ER = r + s - ER, which is below r whenever ER > s (0.9% against 0.5%
here). Simulated (check 16): at 2.5 x Kelly the excess growth is -7.0% a year. The asymmetry is Thorp's point: with
c(2 - c), overbetting by a factor costs more than underbetting by the same factor.

### 3.7 Staging entries over time

Suppose the position is built up linearly to exposure e over a window of length tau: x(t) = e t / tau. The
average excess growth over the window is

    (1/tau) integral_0^tau (x p - x^2 sigma^2 / 2) dt = e p / 2 - e^2 sigma^2 / 6,

against e p - e^2 sigma^2 / 2 for entering at once. The ramp grows faster exactly when
e^2 sigma^2 / 3 > e p / 2, that is when

    e > 1.5 p / sigma^2 = 1.5 x (the cost-free Kelly exposure).                                              (3.6)

Simulation (`theory_letf_s3_staging.csv`, seed SEED+33, 200,000 paths of a 63-session window, sigma 18.08%,
p 5%, no costs; threshold e = 2.29):

| Target exposure e | Ramp over 63 sessions | Immediate | Ramp minus immediate (paired z) |
|---|---|---|---|
| 1 | 1.98% | 3.37% | -1.38% (-30.1) |
| 2 | 2.85% | 3.46% | -0.61% (-6.8) |
| 3 | 2.60% | 0.28% | +2.31% (+16.6) |

(annualized excess growth over the window). Under i.i.d. returns, staging is just holding less exposure for a
while: it helps only when the full position is overbet. Staging could add more only if returns after the entry
signal are predictable (a later entry at a better price), which is a timing claim for F and must be tested as one.

### 3.8 Checks for section 3

- **s3_basket_identity** (seed SEED+30): basket of L-funds minus L-fund of the basket at most 5.55e-17 a day (tol
  1e-12).
- **s3_daily_basket_formula** (SEED+30): daily-rebalanced basket against (3.2), z = -0.67 (tol 4).
- **s3_daily_basket_gain_is_L2_gamma** (SEED+30): paired gain 0.0808 against L^2 gamma* 0.0804 a year; z = 11.16
  but relative gap 0.0047 (tol |z| < 4 or gap < 0.02). The paired SE is tiny and (3.2) omits the cubic and quartic
  daily terms of (1.2), so the alternative clause is the meaningful one.
- **s3_frac_kelly_formula** (SEED+31): (3.4) against simulation, max |z| 3.02 (tol 4).
- **s3_drawdown_first_passage** (SEED+32): daily simulation against the BGK-shifted finite-horizon first passage,
  max |z| 1.37 for c <= 1.5 (tol 4).
- **s3_growth_vs_fraction** (SEED+32): growth against the exact daily expectation, max |z| 1.67; growth at 2.5 x
  Kelly -0.0700 a year (must be < 0).
- **s3_staging_threshold** (SEED+33): ramp and immediate growth against the exact daily expectation, max |z| 2.07
  (tol 4); ramp minus immediate has the sign of e - 2.29 at every e, exactly and in the simulation (paired z -30.1,
  -6.8, +16.6; tol |z| > 3).

### 3.9 Sources for section 3 (all read 2026-12-18)

- R. Fernholz and I. Karatzas, "Stochastic Portfolio Theory: an Overview", January 10, 2008,
  https://www.math.columbia.edu/~ik/FernKarSPT.pdf (downloaded and converted to text). Supports: eq. (1.13), the
  excess growth rate gamma* = (1/2)(sum pi_i a_ii - sum pi_i a_ij pi_j), and "for a long-only portfolio this excess
  growth rate is always non-negative - and is strictly positive for such portfolios that do not concentrate their
  holdings in just one stock".
- E. O. Thorp (2006), as in 2.11. Supports: eq. (7.13), "Prob(V(t, cf*)/V0 <= x for some t) = x^(2/c - 1)"; "The
  chance of ever losing half the starting capital is 1/2 for f = f* but only 1/8 for f = f*/2"; "'half Kelly' has
  3/4 the growth rate but much less chance of a big loss"; and that over-betting "is much more harmful than
  underbetting, 'fractional Kelly' is prudent to the extent the results of the Kelly calculations reflect
  uncertainties".
- L. MacLean, E. Thorp and W. Ziemba, "Long-term capital growth: the good and bad properties of the Kelly and
  fractional Kelly capital growth criteria", Quantitative Finance 10(7), 681-687, 2010: only the bibliographic
  record was fetched (https://ideas.repec.org/a/taf/quantf/v10y2010i7p681-687.html, "No abstract is available").
  It is not cited for any claim; (3.4) is derived here.

## 4. Exits under optional stopping (y)

### 4.1 Wald's identity for log wealth

Take a cycle of T sessions. Buy the fund at the start, exit at a stopping time tau <= T (a rule that decides at
each close using only what is known at that close, such as "the fund is up x"), and hold T-bills from tau to T.
Then

    log V_T = sum_{t <= tau} X_t + (T - tau) log(1 + rf_d),    X_t = log(1 + F_t).

If the X_t are i.i.d. with mean g_d, then sum_{t <= n} (X_t - g_d) is a martingale, and optional stopping at the
bounded tau gives E[sum_{t <= tau} X_t] = g_d E[tau] (Wald's equation). So

    E[log V_T] = g_d E[tau] + log(1 + rf_d) (T - E[tau]).                                                    (4.1)

The exit rule enters only through E[tau], the expected time in the market. Any take-profit, stop, trailing stop
or combination with the same E[tau] has the same expected log growth. Consequences:

- **An exit rule is worth exactly what a change of time in the market is worth**, g_d - log(1 + rf_d) per session.
  When the fund grows faster than cash, a rule that shortens holding loses; when the fund grows slower than cash
  (a 3x fund at 18% volatility grows about 1.4% a year against r = 3% in the simulations below), every rule that
  shortens holding beats buy-and-hold, and so does a random exit with the same holding time. That is why exits must
  be compared with a time-matched control, not with buy-and-hold [LEARNED §0 item 2, §4 lesson 1].
- **A take-profit changes the distribution, not the growth**: more winners, smaller mean per trade, the same
  E[log V] for the same time in the market.
- **Leverage does not rescue a take-profit**: (4.1) holds for any fund, at any L.
- The bound T matters. "Hold until +10%" without a time limit has no finite E[tau] when the fund's growth is zero or
  negative, and a fund growing below zero may never reach the target.

Check (`theory_letf_s4_wald.csv`, seed SEED+41, 200,000 paths of 63 sessions, mu 8%, sigma 25%, r 3%; 6 rules x 3
leverages; max |z| 1.46). Selected rows:

| L | Rule | E[tau] (sessions) | E[log V_63] | Wald prediction (4.1) |
|---|---|---|---|---|
| 1 | hold 63 sessions | 63.0 | 0.0117 | 0.0120 |
| 1 | take-profit +10% | 48.5 | 0.0109 | 0.0109 |
| 3 | hold 63 sessions | 63.0 | -0.0309 | -0.0302 |
| 3 | take-profit +10% | 27.8 | -0.0096 | -0.0091 |
| 3 | stop -10% | 27.7 | -0.0092 | -0.0091 |
| 3 | +10% or -10% | 7.5 | 0.0030 | 0.0030 |
| 3 | trailing stop 10% | 11.3 | 0.0004 | 0.0008 |

At 25% volatility the 3x fund loses about 0.048% a session (-12.1% a year at the exact daily growth; -12.0% by
(2.1)), so every exit "helps" by exactly the time it removes. A take-profit and a stop with the same E[tau] (27.8
and 27.7 sessions) give the same growth.

### 4.2 The time-matched control

The simulations below use cycles of 63 sessions. A cycle buys the fund at its first close and exits at the first
close at which the fund is up x (take-profit), down y (stop), or at the cycle's end, then holds T-bills for the
rest of the cycle. The **time-matched control** exits each cycle after a holding time drawn by permuting the rule's
holding times across all cycles: the same distribution of time in the market, independent of the path. By (4.1),
rule minus control has mean zero under i.i.d. returns. It is non-zero only if the fund's own path predicts its
future returns. (4,000 paths of 20 years, 320,000 cycles per cell; seeds SEED+40+100 x model, permutation
+7 x L. One GARCH path had a session in which the 3x fund hit the zero floor; it is counted and left out of the
means of buy-and-hold and of the two stop controls that were holding that day; the stop rules themselves had
exited.)

### 4.3 When can y add growth? Five departures from i.i.d.

The synthetic models (`simulate_index`; each has drift about mu = 8% and volatility about 18% including dividends;
r = 3%; cost model as in the notation section):

| Model | What it adds | Parameters |
|---|---|---|
| gbm | nothing: i.i.d. normal log returns | |
| merton | jumps (i.i.d.) | 2 jumps a year, log size N(-5%, 5%^2), total variance kept |
| ar_neg | day-to-day reversal | AR(1) log returns, phi = -0.08 |
| ou_level | multi-day reversal | 30% of daily variance in an OU deviation with a 10-session half-life |
| ar_pos | day-to-day momentum | phi = +0.08 |
| garch | volatility clustering | GARCH(1,1) alpha 0.09, beta 0.89; E[return given volatility] = mu dt |
| regime | calm and turbulent states | calm (mu 14%, sigma 12%) and turbulent (-10%, 30%); switch probabilities 1/250 and 1/60 a session |

The reversal and momentum strengths are chosen to show the mechanism clearly; they are not estimates for any real
index (index autocorrelations were not computed, by the hygiene rule).

Buy-and-hold growth (`theory_letf_s4_exits.csv`): gbm 6.3% / 5.1% / 1.4% a year at 1x / 2x / 3x; merton 6.2 / 4.9 /
0.6; garch 6.3 / 5.1 / 1.6; regime 7.9 / 8.7 / 7.4. The other models match gbm within 0.1.

Rule minus time-matched control, % a year (z), **3x**:

| Exit | gbm | merton | ar_neg | ou_level | ar_pos | garch | regime |
|---|---|---|---|---|---|---|---|
| take-profit +5% | +0.02 (+0.1) | +0.14 (+1.1) | +1.10 (+9.6) | +3.75 (+35.7) | -1.27 (-9.8) | +0.47 (+3.9) | +1.12 (+9.3) |
| take-profit +10% | +0.13 (+1.1) | +0.13 (+1.0) | +1.17 (+9.9) | +4.24 (+37.8) | -1.04 (-7.6) | +0.91 (+7.0) | +1.84 (+14.9) |
| take-profit +20% | -0.17 (-1.5) | -0.04 (-0.4) | +0.71 (+7.0) | +3.68 (+37.3) | -0.87 (-7.2) | +0.91 (+8.0) | +2.25 (+20.4) |
| stop -10% | +0.16 (+1.2) | +0.15 (+1.2) | -1.01 (-8.6) | -4.21 (-37.0) | +1.27 (+9.4) | +0.95 (+7.5) | +5.37 (+42.7) |
| stop -20% | -0.12 (-1.2) | +0.15 (+1.5) | -0.44 (-5.1) | -2.97 (-34.7) | +0.54 (+4.8) | +0.79 (+7.6) | +4.84 (+47.3) |
| +10% or -10% | +0.12 (+1.5) | +0.17 (+1.9) | +0.18 (+2.5) | -0.01 (-0.2) | +0.01 (+0.1) | +1.02 (+11.3) | +4.04 (+43.5) |

**2x**:

| Exit | gbm | merton | ar_neg | ou_level | ar_pos | garch | regime |
|---|---|---|---|---|---|---|---|
| take-profit +5% | -0.08 (-0.9) | +0.10 (+1.2) | +0.79 (+10.4) | +2.73 (+37.0) | -0.82 (-9.3) | +0.42 (+5.0) | +0.91 (+11.3) |
| take-profit +10% | -0.02 (-0.2) | +0.07 (+0.9) | +0.57 (+7.8) | +2.83 (+39.8) | -0.54 (-6.3) | +0.39 (+4.8) | +1.29 (+16.4) |
| take-profit +20% | -0.01 (-0.1) | +0.05 (+1.0) | +0.26 (+5.0) | +1.63 (+31.8) | -0.42 (-6.2) | +0.37 (+6.1) | +1.22 (+21.4) |
| stop -10% | +0.01 (+0.1) | -0.06 (-0.8) | -0.42 (-5.8) | -2.59 (-38.1) | +0.72 (+8.5) | +0.43 (+5.4) | +3.13 (+42.5) |
| stop -20% | +0.01 (+0.2) | +0.04 (+0.9) | -0.13 (-3.5) | -0.89 (-25.7) | +0.24 (+4.6) | +0.23 (+4.8) | +1.83 (+35.8) |
| +10% or -10% | -0.05 (-0.8) | +0.05 (+0.7) | +0.22 (+3.4) | +0.21 (+3.1) | +0.01 (+0.2) | +0.66 (+8.9) | +3.49 (+47.0) |

**1x**:

| Exit | gbm | merton | ar_neg | ou_level | ar_pos | garch | regime |
|---|---|---|---|---|---|---|---|
| take-profit +5% | +0.02 (+0.5) | +0.03 (+0.9) | +0.31 (+8.6) | +1.40 (+39.8) | -0.37 (-8.5) | +0.14 (+3.4) | +0.65 (+16.4) |
| take-profit +10% | +0.01 (+0.4) | -0.02 (-0.9) | +0.10 (+3.9) | +0.81 (+32.0) | -0.17 (-5.0) | +0.10 (+3.4) | +0.54 (+19.0) |
| take-profit +20% | +0.01 (+1.2) | -0.01 (-1.0) | +0.01 (+1.3) | +0.09 (+13.5) | -0.04 (-3.2) | +0.02 (+1.3) | +0.15 (+12.5) |
| stop -10% | +0.01 (+0.3) | -0.00 (-0.1) | -0.07 (-3.6) | -0.42 (-23.4) | +0.12 (+4.6) | +0.02 (+0.6) | +0.81 (+31.7) |
| stop -20% | +0.00 (+1.5) | +0.01 (+1.1) | -0.00 (-0.4) | -0.00 (-2.4) | +0.00 (+0.8) | +0.01 (+1.3) | +0.13 (+13.1) |
| +10% or -10% | -0.04 (-1.1) | +0.05 (+1.6) | +0.02 (+0.7) | +0.35 (+11.9) | -0.02 (-0.5) | +0.14 (+3.8) | +1.32 (+39.2) |

Time in the market at 3x (share of sessions held, gbm; the other models are within 0.1): take-profit +5% 0.35,
+10% 0.52, +20% 0.74; stop -10% 0.56, -20% 0.82; +10% or -10% 0.20. The probability of a +10% hit within a cycle
at 3x is 0.67 under gbm.

Reading the tables:

- **i.i.d. returns (gbm, merton): nothing.** |z| <= 1.9 everywhere (check 19), as (4.1) requires.
- **(a) Mean reversion (ar_neg, ou_level): take-profits add, stops lose.** After a rise the expected next move is
  negative, so selling after the rise avoids the give-back; a stop sells after a fall, just before the expected
  rebound. The effect grows with L (take-profit +10% in ou_level: +0.81% at 1x, +2.83% at 2x, +4.24% at 3x).
  Combining a target and a stop roughly cancels at 3x (+10% or -10%: -0.01% in ou_level, +0.18% in ar_neg) but not
  at lower leverage, where the target's gain outweighs the stop's loss (ou_level: +0.35% at 1x, z 11.9; +0.21% at
  2x, z 3.1).
- **(b) Volatility clustering (garch): both kinds of exit add.** A barrier is reached sooner when volatility is high
  (first-passage time scales like 1/sigma^2), so a rule that exits at a barrier spends less time in the market
  exactly when the drag L^2 sigma_t^2 / 2 is high. In this model the premium does not rise with volatility, so
  leaving in high volatility gives up no premium. The barrier is a crude volatility detector: a direct
  volatility rule does better (section 5: volatility targeting at 3x adds 1.96% a year over its control, z 26.7).
- **(c) Momentum (ar_pos): take-profits lose, stops add.** The take-profit sells winners before the continuation; the
  stop sells losers before further losses.
- **(d) Jumps (merton): the control comparison is null, but stops gap.** Jumps here are i.i.d., so (4.1) holds. The
  realized exit of a 3x fund's -10% stop (a -3.3% index move, checked at the close): mean -14.1% under merton
  against -11.8% under gbm, 5th percentile -29.6% against -14.8%, worst -74.5% against -23.3%. A close-monitored stop
  is not a floor. [LEARNED §1.9]: on actual 2x single-stock funds, gap-through slippage was 3.7-16.3% and one
  synthetic trade lost 100% on a -56% earnings gap.
- **(e) Regimes (regime): both kinds of exit add, a lot.** A -10% fund move is much more likely in the turbulent
  state, which here also carries a negative premium, so the stop detects the state (3x: +5.37% a year, z 42.7).
  This is the most favorable model for exits and its size depends entirely on how persistent and how different the
  two states are; section 5 tests the same idea with direct volatility and trend rules.

Summary of signs:

| Model | Take-profit | Stop | Both |
|---|---|---|---|
| i.i.d. (gbm, merton) | 0 | 0 (but gaps) | 0 |
| mean reversion | + | - | small: + at 1x and 2x, about 0 at 3x |
| momentum | - | + | about 0 |
| volatility clustering | + | + | + |
| regimes | + | + | + |

So y can add growth only as a bet on reversal (take-profit) or momentum (stop), or as a proxy for a volatility or
regime signal. The repo's evidence on single names, where drops mean-reverted a little and tight stops cut
winners while no exit beat its holding-time control [LEARNED §1.9, §4 lessons 1 and 7], fits a mild-reversal world
in which a take-profit's gain is small and a stop's loss is real.

**The mean-reversion case in closed form (OU).** Let the log price deviation X follow dX = -theta X dt + sigma dW
(mean 0). With the scale density s'(y) = exp(theta y^2 / sigma^2):

- the probability of reaching hi before lo from x is (S(x) - S(lo)) / (S(hi) - S(lo)), with S the integral of s';
- the expected passage time up from a to b > a is, with x' = x sqrt(theta) / sigma,
  T(a -> b) = (sqrt(pi) / theta) integral_{a'}^{b'} exp(u^2) (1 + erf(u)) du;
- a trading cycle buys at a, sells at m > a and waits for a again. The way down from m to a takes as long as the
  way up from -m to -a (symmetry), and substituting u -> -u in that integral turns 1 + erf(u) into 1 - erf(u), so

      E[cycle] = T(a -> m) + T(-m -> -a) = (2 sqrt(pi) / theta) integral_{a'}^{m'} exp(u^2) du
               = (pi / theta) [erfi(m sqrt(theta)/sigma) - erfi(a sqrt(theta)/sigma)].                       (4.2)

  (4.2) is derived here and checked two ways (check s4_ou_cycle_identity: it equals the sum of the two passage
  times to 1e-6; check s4_ou_formulas: it matches simulation). Bertram's abstract, the part read, states only that
  the problem is solved as a first-passage problem with an exact solution for maximizing expected return.

Checks (`theory_letf_s4_ou_checks.csv`; theta 0.05 a session, sigma 0.01, stationary SD 0.0316; seeds SEED+44,
SEED+45): cycle time from -0.02 to 0, 33.95 sessions by (4.2) against 34.14 simulated (z 0.77); -0.015 to 0.015,
49.41 against 49.22; -0.03 to 0.01, 71.89 against 72.44 (z 1.44). Exit odds from -0.02 between -0.04 and 0: 0.602
against 0.603; exit times 4.22 against 4.22 sessions.

Bertram's optimal symmetric band (enter at -m, exit at +m, maximizing return per unit time net of a round-trip
cost; `theory_letf_s4_bertram_optimal.csv`): m* = 0.29, 0.37, 0.46 and 0.64 stationary SDs at costs of 5, 10, 20
and 50 bp, with cycles of 29, 37, 48 and 68 sessions. Higher costs push the band out and slow the trading.

Take-profit and stop on an OU trade entered at -0.02 (-0.63 stationary SD; `theory_letf_s4_ou_tp_sl_grid.csv`):
the Sharpe ratio per trade is 0.24-0.28 with a stop 2% below entry, 0.57-0.59 with 4%, and 2.08-2.55 with 8%. On a
mean-reverting path a tight stop sells before the reversion. The best target moves up as the stop moves down
(best at the mean with a 2% stop, 2% above the mean with an 8% stop), the same direction as Leung and Li's result
that "a higher stop-loss level always implies a lower optimal take-profit level" (their criterion differs from the
Sharpe ratio used here).

### 4.4 From a target on the fund to the move the index must make

From (1.3), at the moment the fund is up x after tau years, log(1 + x) = L log(S_tau/S_0) - (L^2 - L)/2 RV_tau -
((L - 1) r + b s + ER) tau. Solving for the index:

    S_tau/S_0 - 1 = exp( [log(1 + x) + (L^2 - L)/2 RV_tau + ((L - 1) r + b(L) s + ER) tau] / L ) - 1.        (4.3)

With RV_tau = sigma^2 tau (`theory_letf_s4_tp_map.csv`, r 4%), the index move needed for the fund to be up 10%:

| L | sigma | in 21 sessions | 63 sessions | 252 sessions | naive x/L |
|---|---|---|---|---|---|
| 3 | 15% | +3.7% | +4.7% | +9.1% | +3.3% |
| 3 | 25% | +4.1% | +5.7% | +13.6% | |
| 3 | 40% | +4.9% | +8.3% | +25.2% | |
| 3 | 60% | +6.7% | +13.9% | +52.9% | |
| 2 | 15% | +5.2% | +5.9% | +9.0% | +5.0% |
| 2 | 25% | +5.4% | +6.4% | +11.2% | |
| 2 | 40% | +5.8% | +7.7% | +16.7% | |
| 2 | 60% | +6.7% | +10.5% | +29.0% | |
| -3 | 25% | -3.8% | -5.0% | -10.5% | -3.3% |
| -3 | 40% | -5.3% | -9.6% | -26.4% | |
| -2 | 25% | -5.0% | -5.7% | -8.7% | -5.0% |

A slow +10% on a 3x fund at 40% volatility needs the index up 25% in a year, almost as much as a 1x holder would
need for +25%. An inverse fund at -3x earns interest on 4 units (1 - L), which offsets part of its drag at 15%
volatility (-3.1% at every horizon).

Simulation check (`s4_tp_map_mc` in `theory_letf_s4_summary.json`, seed SEED+42, 3x, +10%, sigma 25%, 20,000 paths
of up to 252 sessions): 84.2% of paths hit +10% at a close, median after 11 sessions; the index had risen 5.34% on
average at the hit, against the naive 3.33%; (4.3) with the realized variance predicts the index move with mean
absolute error 0.00013 (0.0013 with sigma^2 tau instead). The fund stood at +12.9% on average at the closing hit:
with daily closes, a +10% target on a 3x fund overshoots by about 3 points.

### 4.5 The odds of +x before -y, and daily monitoring

The fund's log value is close to a Brownian motion with drift nu = g_L (a year) and volatility |L| sigma. Without a
time limit, with u = log(1 + x) and d = -log(1 - y),

    P(+x before -y) = (1 - exp(2 nu d / s^2)) / (exp(-2 nu u / s^2) - exp(2 nu d / s^2)),   s = |L| sigma,   (4.4)

which is d / (u + d) when nu = 0. With a horizon of T the code evaluates the finite-horizon two-sided exit
(`two_barrier`). With daily closes the barriers are effectively farther away: Broadie, Glasserman and Kou shift
each barrier outward by beta s sqrt(dt), beta = 0.5826. (Their paper is about pricing barrier options; only its
discrete-monitoring correction is used here, for the fund's own first passage.)

`theory_letf_s4_barrier.csv` (seed SEED+43, 40,000 daily paths per cell, mu 8%, r 4%; probability of the target
first and within the horizon):

| L | sigma | target / stop | sessions | daily MC | BGK formula | continuous formula | P(neither) |
|---|---|---|---|---|---|---|---|
| 1 | 18% | +10% / -10% | 63 | 0.311 | 0.311 | 0.345 | 0.52 |
| 1 | 18% | +10% / -10% | 252 | 0.601 | 0.603 | 0.607 | 0.04 |
| 2 | 18% | +10% / -10% | 63 | 0.510 | 0.511 | 0.529 | 0.06 |
| 3 | 18% | +10% / -10% | 63 | 0.519 | 0.519 | 0.524 | 0.003 |
| 3 | 18% | +20% / -10% | 63 | 0.358 | 0.361 | 0.358 | 0.04 |
| 3 | 18% | +10% / -20% | 63 | 0.647 | 0.645 | 0.685 | 0.07 |
| 3 | 18% | +10% / -20% | 252 | 0.678 | 0.677 | 0.700 | 0.000 |

For a 3x fund the drift is negligible against its volatility over such bands, so the odds are close to the
driftless log ratios d / (u + d): 0.525, 0.366 and 0.701. The hit rate of a take-profit is set by where the
barriers are, not by skill; a high hit rate is bought with a wide stop. The continuous-monitoring formula overstates
the odds within a horizon (0.345 against 0.311 for 1x over 63 sessions) and the BGK shift removes most of the bias.
It does not remove all of it at 30% volatility: all 18 cells there have the daily MC above the BGK value (z +1.3 to
+3.3, largest difference 0.8 points, at 2x for +20% / -10% over 252 sessions). There a fund's daily log standard
deviation is a large fraction of the barrier distance (3.8% for a 2x fund, about a third of the 10.5% log distance
to a -10% stop), where the one-term shift is least accurate. An independent rerun with another seed gave z +0.5 in
that cell and +1.8 in two others (verification section).

### 4.6 Checks for section 4

- **s4_wald_identity** (SEED+41): E[log V] against (4.1) in 18 rule x leverage cells, max |z| 1.46 (tol 4).
- **s4_iid_tp_equals_time_matched** (SEED+40): gbm and merton, rule minus time-matched control, max |z| 1.87 (tol 4).
- **s4_tp_sign_by_model** (SEED+40): take-profit minus control > 0 in 100% of mean-reversion cells and < 0 in 100%
  of momentum cells (tol 75% each).
- **s4_tp_map_mc** (SEED+42): (4.3) with realized variance, mean absolute error 0.00013 (tol 0.002).
- **s4_barrier_bgk** (SEED+43): daily simulation against the BGK-shifted formula, max |z| 3.29, max difference
  0.0080 against 0.0486 for the unshifted formula (tol |z| < 4 or difference < 0.006: passes on z).
- **s4_ou_cycle_identity** (deterministic): (4.2) equals the sum of the two passage times to 1e-6.
- **s4_ou_formulas** (SEED+44, SEED+45): OU cycle time, exit odds and exit time against simulation, max |z| 1.44,
  largest relative error 0.0076 (tol |z| < 4 or relative error < 0.02).

### 4.7 Sources for section 4 (all read 2026-12-18)

- "Wald's equation", Wikipedia (an encyclopedia, used for the statement only),
  https://en.wikipedia.org/wiki/Wald%27s_equation. Supports: E[S_N] = E[N] E[X_1] for i.i.d. X_n and a stopping
  time N with finite expectation. Wald's 1944 paper was not fetched.
- K. M. Kaminski and A. W. Lo, "When do stop-loss rules stop losses?", Journal of Financial Markets 18, 234-254,
  2014, abstract at https://ideas.repec.org/a/eee/finmar/v18y2014icp234-254.html. Supports: a framework "to
  measure the value added or subtracted by stop-loss rules", applied to index futures, and that "certain stop-loss
  policies can increase expected return while substantially reducing volatility". The abstract does not say under
  which return processes; the sign table above is from the simulations here.
- W. K. Bertram, "Analytic solutions for optimal statistical arbitrage trading", Physica A 389(11), 2234-2243,
  2010, abstract at https://ideas.repec.org/a/eee/phsmap/v389y2010i11p2234-2243.html. Supports: the OU trading
  problem solved as a first-passage problem, with "an exact analytic solution ... for the case of maximising the
  expected return". The formulas in 4.3 are derived and checked here, not copied.
- T. Leung and X. Li, "Optimal Mean Reversion Trading with Transaction Costs and Stop-Loss Exit", arXiv:1411.5062
  (2014; International Journal of Theoretical and Applied Finance, 2015), https://arxiv.org/abs/1411.5062.
  Supports: "the entry region is characterized by a bounded price interval that lies strictly above the stop-loss
  level" and "a higher stop-loss level always implies a lower optimal take-profit level".
- A. Lipton and M. Lopez de Prado, "A closed-form solution for optimal mean-reverting trading strategies",
  arXiv:2003.10502 (2020), https://arxiv.org/abs/2003.10502. Supports: optimal profit-taking and stop-out levels
  for OU processes that maximize the Sharpe ratio, derived "by using the method of heat potentials". Abstract
  only; their closed form was not reproduced here.
- M. Broadie, P. Glasserman and S. Kou, "A Continuity Correction for Discrete Barrier Options", Mathematical
  Finance 7(4), 325-349, 1997: abstract at https://ideas.repec.org/a/bla/mathfi/v7y1997i4p325-349.html and the
  paper at https://www.columbia.edu/~sk75/mfBGK.pdf (downloaded and converted to text). Supports: "The correction
  shifts the barrier away from the underlying by a factor of exp(beta sigma sqrt(dt)), where beta ~ 0.5826", with
  beta = -zeta(1/2)/sqrt(2 pi).

## 5. Timing F: volatility management and trend filters

### 5.1 Why timing can only work through predictable volatility or premium

Let w_t in [0, 1] be the weight in the L-fund for session t, decided at the close of t - 1, with the rest in
T-bills. The day's expected log return given w is h(w) = E[log(1 + w F_t + (1 - w) rf)], a concave function of w
with its maximum at the Kelly weight (2.4). If returns are i.i.d., F_t is independent of w_t, so

    E[log return of the rule on day t] = E[h(w_t)] <= h(E[w_t]) <= h(w*)                                 (5.1)

(Jensen, then the definition of w*). No timing rule beats the best constant weight, and trading costs only widen
the gap. A rule and a random weight path with the same distribution of w (the time-matched control) have the same
expected growth. Timing can add growth only if the conditional premium p_t or the conditional volatility sigma_t is
predictable from information at t - 1. Then the value of knowing the state is

    E[max_w g_t(w)] - max_w E[g_t(w)] >= 0,   g_t(w) = r + w L p_t - (w L sigma_t)^2 / 2 - w c,               (5.2)

which grows with the dispersion of the state's Kelly weight p_t / (L sigma_t^2). For a leveraged fund the
volatility part matters L^2 times more than for a 1x fund: the drag avoided in a high-volatility state is
L^2 sigma_t^2 / 2 per unit of time.

### 5.2 Trend and leverage interact through volatility (DEV, descriptive)

Realized volatility of the **next** session given the state at the previous close, DEV dates
(`theory_letf_s5_dev_vol_by_state.csv`; the 200-session average uses data from before 1986 where the series has
it; VIX terciles over 1990-2018, cut points 14.79 and 20.74):

| Index | Above its 200-day average | Below | VIX low / mid / high tercile | Share of days above |
|---|---|---|---|---|
| S&P 500 | 13.3% | 28.1% | 8.9% / 13.6% / 25.8% | 0.75 |
| Nasdaq-100 | 21.1% | 37.7% | 15.1% / 21.0% / 38.7% | 0.74 |
| Russell 2000 | 15.5% | 28.4% | 12.4% / 16.1% / 29.4% | 0.70 |
| Semiconductors (SOX) | 30.8% | 47.3% | 23.8% / 31.3% / 51.0% | 0.61 |
| Dow | 12.7% | 25.9% | 9.0% / 13.5% / 24.7% | 0.75 |

Frequency of S&P 500 sessions down 3% or more: 0.37% of sessions above the average, 3.31% below; 0.08% in the low
VIX tercile, 2.87% in the high one. The quadratic drag of a 3x S&P 500 fund is 5.3% a year in the state above the
average and 23.6% below; for the Nasdaq-100, 13.4% and 42.6%. **A trend filter on a leveraged fund is, first of
all, a drag filter:** it holds the fund mostly in the low-volatility state.

Break-even premiums against cash by state (formula (2.2) at the state's volatility; `theory_letf_s5_state_breakeven.csv`):

| Index, state | 1x | 2x | 3x | Best L at assumed premium 3% / 5% / 7% |
|---|---|---|---|---|
| S&P 500, above 200-day | 1.0% | 2.5% | 3.3% | 1 / 3 / 3 |
| S&P 500, below 200-day | 4.0% | 8.6% | 12.4% | 0 / 1 / 1 |
| S&P 500, VIX low | 0.5% | 1.5% | 1.8% | 3 / 3 / 3 |
| S&P 500, VIX high | 3.4% | 7.3% | 10.6% | 0 / 1 / 1 |
| Nasdaq-100, above 200-day | 2.3% | 5.2% | 7.3% | 1 / 1 / 1 |
| Nasdaq-100, below 200-day | 7.2% | 14.9% | 21.9% | 0 / 0 / 0 |
| SOX, above 200-day | 4.8% | 10.2% | 14.9% | 0 / 1 / 1 |
| Russell 2000, above 200-day | 1.3% | 3.1% | 4.2% | 1 / 2 / 3 |
| Dow, above 200-day | 0.9% | 2.3% | 3.0% | 1 / 3 / 3 |

If the premium were the same in every state (an assumption: the premium by state was **not** measured, by the
hygiene rule), switching L by state would gain, per year, over holding one L throughout
(`theory_letf_s5_state_breakeven.csv`, rows "switching_gain"):

| Index, partition | Assumed premium | vs fixed 1x | vs fixed 2x | vs fixed 3x |
|---|---|---|---|---|
| S&P 500, trend | 3% | +0.25% | +3.47% | +9.14% |
| S&P 500, trend | 5% | +0.87% | +2.09% | +5.76% |
| S&P 500, trend | 7% | +3.89% | +3.10% | +4.77% |
| S&P 500, VIX terciles | 5% | +1.98% | +2.93% | +6.15% |
| Nasdaq-100, trend | 5% | +0.57% | +7.35% | +20.30% |
| Russell 2000, trend | 5% | +0.07% | +2.50% | +8.21% |
| SOX, trend | 5% | +2.45% | +20.55% | +52.36% |
| Dow, trend | 5% | +1.32% | +1.99% | +4.77% |

These gains are upper bounds of a kind. They include the one-session lag (the state is read at the close and the
volatility above is that of the next session), but they ignore the turnover (the S&P 500 crossed its 200-day
average 6.6 times a year on DEV, section 9) and, above all, the premium by state. If the
premium is higher below the average (rebounds after crashes, section 5.5), the switching gain shrinks or reverses;
if it is lower, the gain grows. That premium is the one number a pre-registered test must measure.

### 5.3 Timing rules on synthetic paths

Rules (`timing_weights`; signal at close t, held over session t + 1; 5 bp per side on fund trades, 1 bp at 1x;
2,000 paths of 20 years after a 252-session warm-up, seed SEED+50; volatility is the EWMA(0.94) estimate):

- **sma200**: hold the fund when the index is above its 200-session average, else T-bills.
- **growth_filter**: hold the fund when the EWMA volatility is below the zero-growth volatility of the fund at an
  assumed 5% premium (sigma_0 of (2.2): 20.7% for 2x, 17.1% for 3x).
- **voltarget**: weight min(1, 18% / EWMA volatility).
- **half_kelly**: weight clip(0.5 x 5% / sigma^2 / L, 0, 1): at 3x this mostly de-levers (average weight 0.27).
- **sma200_and_growth**: both conditions.
- **oracle** (GARCH and regime only): the true next-session state, as a ceiling.

Control: the weight path of a different, independent simulated path (same time in the market and spell
structure, unrelated to the returns).

Rule minus control, % a year (z), **3x** (`theory_letf_s5_timing.csv`):

| Rule | gbm | merton | ar_pos | ou_level | garch | regime |
|---|---|---|---|---|---|---|
| sma200 | +0.20 (+1.1) | +0.16 (+0.9) | +3.28 (+16.7) | -6.53 (-37.1) | +0.24 (+1.3) | +3.19 (+17.3) |
| growth_filter | -0.43 (-2.4) | +0.03 (+0.2) | -0.28 (-1.4) | +0.45 (+2.6) | +3.52 (+17.8) | +13.93 (+71.4) |
| voltarget | -0.03 (-1.5) | -0.01 (-0.1) | -0.08 (-3.1) | +0.09 (+4.1) | +1.96 (+26.7) | +5.83 (+78.2) |
| half_kelly | -0.07 (-2.8) | +0.02 (+0.5) | -0.07 (-2.4) | +0.12 (+4.7) | +1.18 (+15.1) | +6.18 (+62.0) |
| sma200_and_growth | -0.32 (-2.1) | +0.09 (+0.4) | +0.67 (+4.0) | -1.75 (-11.6) | +2.12 (+11.6) | +10.31 (+54.4) |
| oracle | | | | | +3.65 (+18.4) | +16.33 (+81.1) |

**2x**:

| Rule | gbm | merton | ar_pos | ou_level | garch | regime |
|---|---|---|---|---|---|---|
| sma200 | +0.14 (+1.1) | +0.10 (+0.9) | +2.19 (+16.6) | -4.35 (-37.0) | +0.10 (+0.8) | +1.89 (+15.6) |
| growth_filter | -0.11 (-1.5) | -0.06 (-0.7) | -0.20 (-2.4) | +0.21 (+2.9) | +1.44 (+11.9) | +7.93 (+63.7) |
| voltarget | -0.02 (-1.5) | -0.00 (-0.1) | -0.05 (-3.2) | +0.06 (+4.1) | +0.87 (+19.0) | +3.32 (+70.5) |
| half_kelly | -0.07 (-2.8) | +0.02 (+0.4) | -0.07 (-2.4) | +0.12 (+4.7) | +0.95 (+13.9) | +5.62 (+63.7) |
| sma200_and_growth | +0.03 (+0.2) | +0.12 (+1.0) | +1.71 (+12.6) | -3.67 (-30.3) | +0.79 (+6.1) | +5.86 (+46.4) |
| oracle | | | | | +1.43 (+12.1) | +9.71 (+74.2) |

Against buy-and-hold of the same fund: excess % a year / tracking error / years to t = 2 (N = (2 TE / excess)^2),
**3x**:

| Rule | gbm | garch | regime | ar_pos | ou_level |
|---|---|---|---|---|---|
| sma200 | +0.47 / 34% / 21,014 | +0.38 / 34% / 32,548 | +1.37 / 32% / 2,231 | +3.34 / 34% / 423 | -6.36 / 33% / never |
| growth_filter | -0.17 / 43% / never | +3.38 / 42% / 623 | +12.68 / 39% / 38 | -0.61 / 43% / never | +0.50 / 43% / 29,601 |
| voltarget | +0.41 / 4% / 363 | +2.56 / 12% / 93 | +6.04 / 13% / 20 | +0.32 / 4% / 589 | +0.50 / 4% / 237 |
| half_kelly | +4.02 / 39% / 385 | +4.39 / 40% / 336 | +6.23 / 37% / 144 | +3.58 / 39% / 487 | +4.11 / 39% / 369 |

**2x**:

| Rule | gbm | garch | regime | ar_pos | ou_level |
|---|---|---|---|---|---|
| sma200 | -1.09 / 23% / never | -1.16 / 23% / never | -0.36 / 21% / never | +0.81 / 23% / 3,161 | -5.61 / 22% / never |
| growth_filter | -0.73 / 11% / never | +0.62 / 22% / 5,194 | +6.67 / 24% / 54 | -1.00 / 12% / never | -0.54 / 11% / never |
| voltarget | -0.02 / 3% / never | +0.90 / 8% / 332 | +3.10 / 9% / 33 | -0.07 / 3% / never | +0.05 / 3% / 11,177 |

Round trips a year at 3x: sma200 4.0-5.5; growth_filter 1.1 (regime) to 11.3 (gbm); voltarget 0.7-1.6 (weight
changes summed); half_kelly 2.0-3.5.

Reading the tables:

- **i.i.d. models (gbm, merton): no rule beats its control** (|z| at most 2.78, check 25), as (5.1) requires. Against
  buy-and-hold a 3x rule can look good only because the 3x fund grows below cash here (1.0% against r = 3%): half
  Kelly "beats" holding by 4.0% a year by de-levering, at any model.
- **GARCH: volatility rules work, the 200-day rule does not.** Volatility targeting adds 0.87% (2x) and 1.96% (3x) a
  year over its control with a tracking error of only 8-12%; the 200-day rule adds nothing (z 0.8-1.3), because in
  this symmetric GARCH a price below its average says nothing about volatility.
- **Regimes: everything works**, because trend, volatility and the premium move together; the oracle bounds the
  gain (+16.3% a year at 3x).
- **Momentum (ar_pos): the 200-day rule works; mean reversion (ou_level): it fails badly** (-6.5% a year at 3x).
- **The tracking error decides detectability.** Volatility targeting has a TE of 4-13%, the 200-day rule 21-34%, the
  growth filter 11-43%. Even in the generous regime model a 2x growth filter needs 54 years for t = 2 against
  buy-and-hold; volatility targeting at 3x needs 20.

On real data the 200-day rule's value, if any, must come through the link between trend and volatility that 5.2
shows on DEV, or through momentum. The simulations say which: if the gain is volatility, a direct volatility rule
captures it with a third of the tracking error.

### 5.4 The literature's effect sizes and the years needed to see them

The detection arithmetic: if the daily differences between a rule and buy-and-hold are roughly independent, the
annualized excess over N years has standard error TE / sqrt(N), so t = excess x sqrt(N) / TE and

    N_years(t = 2) = (2 TE / excess)^2.                                                                   (5.3)

(`theory_letf_s5_power.csv`; with autocorrelated differences use the Newey-West SE of section 8.)

| TE \ excess | 1% | 2% | 3% | 5% | 8% | 10% |
|---|---|---|---|---|---|---|
| 5% | 100 | 25 | 11 | 4 | 2 | 1 |
| 10% | 400 | 100 | 44 | 16 | 6 | 4 |
| 20% | 1,600 | 400 | 178 | 64 | 25 | 16 |
| 30% | 3,600 | 900 | 400 | 144 | 56 | 36 |

Published effects and what they imply for us (`theory_letf_s8_literature_power.csv`):

| Idea | Published effect (source) | Translation | Years for t = 2 | t on DEV / HOLDOUT / both |
|---|---|---|---|---|
| Volatility scaling of US equities | Sharpe 0.40 unscaled, 0.48-0.51 scaled, 1927-2017; regression intercept 0.64 bp a day, t 3.05 (Harvey et al. 2018) | +1.6% a year at 1x | 39 (at their t) | 1.84 / 0.90 / 2.04 |
| Volatility-managed factor portfolios | "large alphas"; volatility changes "not offset by proportional changes in expected returns" (Moreira and Muir) | the premium does not rise with volatility | | |
| ... out of sample | 103 strategies "do not systematically outperform" in direct comparisons; "not implementable in real time" (Cederburg et al. 2020) | expect less than the in-sample alpha | | |
| Conditional volatility targeting | conventional targeting "fails to consistently improve performance in global equity markets"; acting "only in the extremes" helps (Bongaerts et al. 2020) | prefer a rule that acts in the top volatility tercile only | | |
| 200-day rule with 2x leverage | Sharpe 0.51 against 0.30 for buy-and-hold, S&P 500 1928-2015, before costs (Gayed and Bilello, via a practitioner summary) | excess assumed 3% / 5% / 7% at TE 22% | 215 / 77 / 40 | 0.78-1.83 on DEV, 0.38-0.89 on HOLDOUT |
| Time-series momentum | 58 futures, persistence 1-12 months, partial reversal later, best in extreme markets (Moskowitz, Ooi and Pedersen 2012); profitable back to 1880 (Hurst, Ooi and Pedersen 2017) | evidence is for diversified futures portfolios, not one equity index | | |
| Momentum crashes | crashes "in 'panic' states - following market declines and when market volatility is high - and are contemporaneous with market rebounds" (Daniel and Moskowitz 2016) | a trend filter is out during rebounds | | |

For leveraged funds the volatility effect is mechanically larger than at 1x, because the drag avoided scales with
L^2 (5.2): the simulations give +0.9% (2x) and +2.6% (3x) a year over buy-and-hold under GARCH, against about
+0.05% at 1x (`theory_letf_s5_timing.csv`, voltarget, garch, L = 1: +0.05%). That is still a decade-scale detection
problem: 93 years at 3x under GARCH, 20 years under the regime model.

### 5.5 Failure modes

- **Whipsaw.** The S&P 500 crossed its 200-day average 6.6 times a year on DEV (Nasdaq-100 7.6, Russell 2000 7.6,
  SOX 7.3; section 9). Each round trip pays two spreads, and in a flat market each crossing tends to sell a little
  below and buy a little above the average.
- **V-shaped recoveries.** Momentum crashes are "contemporaneous with market rebounds" (Daniel and Moskowitz): a
  filter that is out after a decline misses the rebound, which in the regime model above is where the premium
  returns.
- **Crashes faster than the filter.** A rule read at the close acts at the next close at best. On 1987-10-19 the
  S&P 500 fell 20.5% in one session (section 1.5); by the identity (1.1) a 3x fund falls about 3 x 20.5% = 61.5% on
  such a day, before any close-based rule can act (arithmetic on one descriptive daily move, not a backtest). The
  200-day rule gives no protection against a crash that starts from above the average.
- **Read the signal on the index, not on the fund.** A leveraged fund's own price drifts down relative to L times
  the index (the drag), so it sits below its own average more often than the index does; a filter on the fund's
  price confounds the drag with the trend. (Reasoning from (1.3), not tested.)

### 5.6 Why the levered study's T05 need not carry over to indices, and the reverse risk

T05 held a 2x single-stock fund when the stock was above its 200-day average and cash otherwise, and compared it
with holding the **stock**; it trailed by 34.3% a year (t -2.48) on 2022-25 [LEARNED §1.9]. Two things drove it:

1. **The vehicle.** The 2x single-stock funds carried a median 12.8% a year [LEARNED §1.9], and at the AI names'
   median DEV volatility (47.9%) the 2x quadratic drag is 23.0% a year; a 2x fund on such a stock needs a premium
   of 23.7% just to beat cash (section 2.5). The rule had to beat the stock while holding a vehicle with a
   handicap of that size.
2. **Single-name volatility above the average** is still high, so the drag is paid in the "on" state too.

At index level the "on" state is cheap: the S&P 500 above its 200-day average had 13.3% volatility on DEV, so a 2x
fund's quadratic drag there is 1.8% a year and its break-even premium against cash 2.5%. T05's failure says
little about a 200-day rule on a 2x or 3x **index** fund.

The reverse risks: (a) the favorable index evidence (Gayed and Bilello) is in-sample for a widely published rule,
and published predictability decays (McLean and Pontiff: returns 58% lower after publication, section 7); (b) the
gain in 5.2 assumes the premium is the same below the average, which the rebound evidence questions; (c) at
Nasdaq-100 or SOX volatility even the "on" state needs a premium of 7.3% (3x Nasdaq-100) or 10.2% (2x SOX) to
beat cash; (d) HOLDOUT is 7.9 years, and at TE 22% it cannot detect an excess below 15.7% a year.

### 5.7 Checks for section 5

- **s5_gbm_no_timing_value** (seed SEED+50): under gbm every rule minus its control |z| < 4: max 2.78.
- **s5_regime_oracle_positive** (SEED+50): in the regime model the oracle beats its control at every L.
- **s5_state_breakeven_identity** (deterministic): g_L at the state's break-even premium equals cash to 2.9e-16
  (tol 1e-12), and every switching gain is >= 0.

### 5.8 Sources for section 5 (all read 2026-12-18)

- A. Moreira and T. Muir, "Volatility Managed Portfolios", NBER Working Paper 22208 (abstract page
  https://www.nber.org/papers/w22208, saved with curl because the fetch tool was refused); published in the Journal
  of Finance 72(4), 1611-1644, 2017 (bibliographic record https://ideas.repec.org/a/bla/jfinan/v72y2017i4p1611-1644.html,
  no abstract there). Supports: "Managed portfolios that take less risk when volatility is high produce large
  alphas, substantially increase factor Sharpe ratios"; "Volatility timing increases Sharpe ratios because changes
  in factor volatilities are not offset by proportional changes in expected returns".
- S. Cederburg, M. S. O'Doherty, F. Wang and X. Yan, "On the performance of volatility-managed portfolios", Journal
  of Financial Economics 138(1), 95-117, 2020, https://ideas.repec.org/a/eee/jfinec/v138y2020i1p95-117.html.
  Supports: 103 equity strategies; volatility-managed versions "do not systematically outperform their
  corresponding unmanaged portfolios in direct comparisons"; the spanning-regression strategies "are not
  implementable in real time"; the shortfall "stems primarily from structural instability in the underlying
  spanning regressions".
- C. Harvey, E. Hoyle, R. Korgaonkar, S. Rattray, M. Sargaison and O. Van Hemert, "The Impact of Volatility
  Targeting", Journal of Portfolio Management 45(1), 2018,
  https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf (downloaded and converted to
  text). Supports: for "Equities All U.S." (1927-2017) "The Sharpe ratio improves from 0.40 (unscaled) to between
  0.48 and 0.51 (volatility scaled)"; "We find an intercept of 0.64 bp with a t-stat of 3.05 (Newey-West corrected
  with 30 lags). The R2 of the regression is 0.73"; and, sorting by the previous month's volatility, "the mean
  return shows no clear pattern across different quintiles". The 1.6% a year and the scaled t values are computed
  here from those numbers.
- D. Bongaerts, X. Kang and M. van Dijk, "Conditional Volatility Targeting", Financial Analysts Journal 76(4),
  54-71, 2020, https://ideas.repec.org/a/taf/ufajxx/v76y2020i4p54-71.html. Supports: "conventional volatility
  targeting fails to consistently improve performance in global equity markets", it "can lead to markedly greater
  drawdowns", and a conditional strategy "that adjusts risk exposures only in the extremes" "consistently enhances
  Sharpe ratios and reduces drawdowns and tail risks, with low turnover and leverage".
- T. J. Moskowitz, Y. H. Ooi and L. H. Pedersen, "Time series momentum", Journal of Financial Economics 104(2),
  228-250, 2012, https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html. Supports: time series momentum in
  equity index, currency, commodity and bond futures across 58 instruments; persistence for 1 to 12 months with
  partial reversal over longer horizons; best performance in extreme markets.
- B. K. Hurst, Y. H. Ooi and L. H. Pedersen, "A Century of Evidence on Trend-Following Investing", Journal of
  Portfolio Management, 2017, AQR summary page
  https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing.
  Supports: the strategy simulated "back to 1880" "was consistently profitable over the next 110 years".
- K. Daniel and T. J. Moskowitz, "Momentum Crashes", Journal of Financial Economics 122(2), 221-247, 2016
  (https://ideas.repec.org/a/eee/jfinec/v122y2016i2p221-247.html) and NBER Working Paper 20439 (abstract saved with
  curl from https://www.nber.org/papers/w20439). Supports: momentum crashes "occur in 'panic' states - following
  market declines and when market volatility is high - and are contemporaneous with market rebounds"; a dynamic
  strategy "approximately doubles the alpha and Sharpe Ratio of a static momentum strategy".
- CXO Advisory, "Leveraging the U.S. Stock Market Based on SMA Rules" (a practitioner summary of M. Gayed and
  C. Bilello, "Leverage for the Long Run", March 2016),
  https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/. Supports:
  S&P 500 total return October 1928 to October 2015; hold 1.25x, 2x or 3x when above the 200-day SMA, else T-bills;
  the 2x version's Sharpe ratio 0.51 against 0.30 for buy-and-hold; a 1% annual cost of leverage; "Before costs",
  switching costs ignored. The paper itself was not read.
- Not read: Faber (2007) (the PDF returned a loading screen) and Liu, Tang and Zhou (2019) (blocked). Neither is
  cited for any claim.

## 6. Short-horizon mean reversion and dip buying at index level

### 6.1 The algebra of a dip trade

Let daily log returns follow an AR(1): x_t = m + phi (x_{t-1} - m) + e_t. Given a day with x_t = d,

    E[x_{t+1} + ... + x_{t+k} | x_t = d] = k m + phi (1 - phi^k)/(1 - phi) (d - m).                        (6.1)

With phi < 0 a drop (d < m) predicts a rebound of about phi (d - m) the next day; with phi > 0 it predicts more
decline. For an L-fund held over the same k days, (1.2) gives an expected log return of about L times (6.1) minus
(L^2 - L)/2 sigma^2 k dt and the carry. Leverage multiplies the expected rebound and its standard deviation by the
same L, so the per-trade Sharpe ratio is unchanged: a 3x fund is a way to size the bet, not a better bet, and its
variance drag and carry are paid on top.

Values for a -2% day (`theory_letf_s6_ar1_reversal.csv`, mu 8%, sigma 18%; seed SEED+60, one million simulated
days per phi):

| phi | Index, next day | Index, next 5 days | 3x fund, next day (after drag and carry) |
|---|---|---|---|
| -0.15 | +0.33% | +0.39% | +0.92% |
| -0.08 | +0.19% | +0.28% | +0.49% |
| -0.03 | +0.09% | +0.19% | +0.19% |
| +0.03 | -0.04% | +0.06% | -0.18% |
| +0.08 | -0.14% | -0.05% | -0.48% |

At phi = -0.08 the next day's expected log return is 0.19% with a conditional SD of 1.13%: a per-trade Sharpe
ratio of about 0.17 (0.15 over the T-bill), which needs (2 / 0.17)^2, about 140 to 170, independent trades for
t = 2 (section 8). A take-profit after a dip is the OU case of section 4.3(a); a stop is harmful there.

### 6.2 What the literature says, and what it does not

- **Weekly reversal of individual stocks** (Lehmann): "current 'winners' and 'losers' in one week ... experience
  sizeable return reversals over the subsequent week".
- **Contrarian profits come largely from cross-autocovariances** (Lo and MacKinlay): they reconcile "weak negative
  autocorrelation for returns on individual stocks with the strong positive autocorrelation of portfolio returns"
  and find "important lead-lag relations across securities". The "strong positive autocorrelation of portfolio
  returns" they reconcile is an empirical finding for portfolios; the abstract read does not say which index,
  horizon or sample, so it is cited only for the sign, not for any particular index.
- **Reversal pays most when the VIX is high** (Nagel): reversal returns proxy for liquidity provision, whose
  expected return is "highly predictable with the VIX index", and "Expected returns and conditional Sharpe Ratios
  increase enormously along with the VIX during times of financial market turmoil". This is a cross-sectional
  (relative) reversal; whether it carries over to the index level was not part of the abstract read.
- **The practitioner rule** (Connors' RSI(2), as described by StockCharts ChartSchool, a practitioner source): with
  the security above its 200-day SMA, buy when the 2-period RSI falls below 10 (below 5 did better), exit "on a move
  above the 5-day SMA"; stops "actually 'hurt' performance when it comes to stocks and stock indices", with the
  warning that without stops "outsized losses and large drawdowns" can result.
- **A sign change of index autocorrelation by regime** was not found in a source that could be fetched and read,
  and index autocorrelations were not computed here (hygiene rule). It is a hypothesis to test, by VIX tercile and
  by trend state (section 9), with the sign required in each state [LEARNED §4 lesson 14].

### 6.3 What the repo already knows about dips

Buying single names after -10% days earned +3.25% over 5 sessions on DEV (t 4.65), but the effect was market-wide
beta, two episodes carried 58% of the summed returns, and the Kelly-sized version lost on HOLDOUT [LEARNED §3.4,
§4 lesson 8]. RSI(14) < 30 on single names was higher 10 sessions later 59.2% of the time against 52.5% (p 0.027;
Holm 0.107) [LEARNED §3.4]. Stops after drops were hit less often than under a martingale (30.1% against 49.7%),
which is the mild-reversal signature [LEARNED §1.9].

At index level the number of independent episodes is the constraint (section 8.4): on DEV there were 37
independent episodes of the S&P 500 falling 3% or more in a day (20-session gap) and 9 of 5% or more. With 37
episodes a t of 2 needs a per-episode Sharpe ratio of 0.33; with 9 it needs 0.67.

### 6.4 Checks and sources for section 6

- **s6_ar1_formula** (seed SEED+60): conditional k-day sums after -2% and -3% days against (6.1), max |z| 2.95 over
  20 cells (tol 4).
- B. N. Lehmann, "Fads, Martingales, and Market Efficiency", NBER Working Paper 2533 (abstract saved with curl from
  https://www.nber.org/papers/w2533, read 2026-12-18). Supports the weekly reversal quote above.
- A. W. Lo and A. C. MacKinlay, "When are Contrarian Profits Due to Stock Market Overreaction?", NBER Working Paper
  2977 (https://www.nber.org/papers/w2977, saved with curl, read 2026-12-18). Supports the cross-autocovariance and
  portfolio-autocorrelation quotes above.
- S. Nagel, "Evaporating Liquidity", NBER Working Paper 17653 (https://www.nber.org/papers/w17653, saved with curl,
  read 2026-12-18). Supports the VIX quotes above.
- StockCharts ChartSchool, "RSI(2)" (practitioner),
  https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2, read
  2026-12-18. Supports the rule and the two quotes about stops; it names no source book.

## 7. Game theory: the players who must trade, and the patterns they leave

### 7.1 The game

At $10,000 per stake our policy cannot move an index. Its only strategic choice is on which side of other players'
trades to stand, and when. A price pattern can pay a small trader only if (a) some player **must** trade at a
predictable time or in a predictable direction, whatever the price, and (b) the capital that would absorb that
trade at a fair price is limited or costly. For each candidate the questions are: is there a forced trader, and
can its timing and direction be read from public daily data? Who is paid for absorbing the flow, and why does
competition not drive the payment to zero? Has the pattern been published and competed away?

### 7.2 A minimal equilibrium: the price of immediacy

A mean-variance clearing argument, written out here (no source is cited for it):

1. A forced trader must sell q dollars of the index at the close.
2. N liquidity providers each buy x and hold for a horizon h. Each maximizes x m - (a/2) x^2 sigma_h^2, where m is
   the expected return from the close to the end of the horizon (the price concession), sigma_h^2 the variance of
   the index return over h and a the providers' risk aversion.
3. The first-order condition gives x = m / (a sigma_h^2). Market clearing, N x = q, gives

       m = a sigma_h^2 q / N,      and the provider's per-episode Sharpe ratio is m / sigma_h = a sigma_h q / N.   (7.1)

Predictions, each testable in principle with daily data and a measure of q:

- (i) The expected reversal after a forced-flow day grows with the flow q.
- (ii) It grows with the variance: the same flow is riskier to absorb when the VIX is high. This matches Nagel's
  finding that reversal returns are "highly predictable with the VIX index" (section 6.2).
- (iii) It shrinks when capital N grows or risk aversion a falls, for example after a pattern is published (section 7.5).
- (iv) The best episodes are the volatile ones, which are also the most clustered in time; counting independent
  episodes is therefore essential [LEARNED §4 lessons 8, 12].

For the leveraged-fund flow q = L(L - 1) R A of (7.2) below, (7.1) predicts an expected next-period return of
-(a sigma_h^2 L(L - 1) A / N) R: a negative autocorrelation that grows with the funds' assets and with the variance.

If the flow is predictable before the close (by mid-afternoon the day's return is mostly known), other traders can
trade ahead of it and unwind into the close. That moves the pressure into the last hour and leaves less for the
next session. Barbon et al. report both parts ("end-of-day momentum and mean-reversion"), and Shum et al. discuss
predatory trading. Daily OHLC shows only the close, so the intraday part cannot be measured here.

### 7.3 The closing rebalancing flow of leveraged funds

Derivation:

1. At the close of session t - 1 the fund has net assets A and index exposure L A.
2. The index returns R in session t. The exposure becomes L A (1 + R); net assets become A (1 + L R), ignoring the
   day's financing and fee.
3. To restore leverage L the fund needs exposure L A (1 + L R). The trade at the close is

       Delta = L A (1 + L R) - L A (1 + R) = L (L - 1) R A.                                              (7.2)

4. L(L - 1) > 0 for every L > 1 and every L < 0, so bull and inverse funds alike buy after up days and sell after
   down days. Per 1% index move the trade is 2% of assets for 2x and -1x funds, 6% for 3x and -2x, and 12% for -3x.
5. Net creations C (dollars at the close) add L C: Delta = L(L - 1) R A + L C. Flows offset the rebalancing when they
   are contrarian (redemptions of bull funds after up days, creations after down days).

Check **s7_flow_formula_exact** (seed SEED+70): (7.2) equals the exposure gap to 1e-9 of assets for 1,000 random
(L, R, A).

**Sizes today** (descriptive inputs, not returns). Fund assets are Yahoo's totalAssets for 19 funds, fetched
2026-12-18T04:46Z. Members' dollar volume is the mean of close x volume over the 20 sessions to 2026-12-17, summed
over the index members on disk. Lists are from Wikipedia, read 2026-12-18. The semiconductor proxy is the 20 S&P 500
members whose GICS sub-industry contains "Semiconductor"; the PHLX index has 30 members, so its volume is a lower
bound and its flow share an upper bound. Files: `theory_letf_s7_flows_by_fund.csv`, `theory_letf_s7_flows_by_index.csv`.

| Index | Funds | Assets | Flow per 1% move | Members' daily dollar volume | Flow / volume per 1% | On a 3% day |
|---|---|---|---|---|---|---|
| Nasdaq-100 | TQQQ, QLD, SQQQ, QID, PSQ | $44.9B | $2.27B | $301B (93 of 101 members) | 0.75% | 2.3% |
| Semiconductors | SOXL, SOXS, USD | $19.0B | $1.13B | $132B (20-name proxy) | 0.86% (upper bound) | 2.6% |
| S&P 500 | SPXL, UPRO, SSO, SH, SDS, SPXU, SPXS | $19.2B | $0.88B | $508B (502 of 503) | 0.17% | 0.5% |
| Technology (XLK) | TECL | $3.4B | $0.21B | not computed | | |
| Russell 2000 | TNA, TZA | $1.26B | $0.086B | not computed | | |
| Dow | UDOW | $0.75B | $0.045B | not computed | | |
| **All 19** | | **$88.5B** | **$4.62B** (5.2% of assets) | S&P 500 members $508B | 0.91% | |

How to read the table:

- **Concentration.** TQQQ alone carries 40% of the flow ($1.85B per 1%) and SOXL 22% ($1.01B).
- **Against 2011.** Tuzun (2013): "Based on total net asset value of $20.14 billion as of December 15, 2011", a 1%
  move made the funds trade "$1.04 billion worth of stock", "roughly 0.84% of daily stock-market volume (excluding
  the volume of the ETFs and the Depository Receipts)". He estimated the flows at "2-3% of volume in the last hour
  for average stocks in large, mid-cap and technology categories", and as much as 18% for small stocks.
- **Same share of volume.** Assets are now 4.4 times larger, and the flow per unit of assets is the same (5.2%). The
  all-fund flow per 1% move is 0.91% of the S&P 500 members' dollar volume. That is the same order as in 2011,
  although the denominators differ (Tuzun used the whole market).
- **No impact number.** Turning a share of volume into a price move needs an impact constant, and none was taken
  from a source read here.

**What this means for an F+y policy.**

- (a) **The flow is the market-side view of the fund's own drag.** The fund buys after rises and sells after falls,
  which is the quadratic drag of section 1. Any price impact it has is already inside the funds' tracking (the
  carry estimated in section 2.8), not an extra cost to add.
- (b) **Buying at the close of a large down day is the liquidity-providing side.** Such a policy trades with the
  forced sellers. If (7.1) holds, it is paid a small reversal. This is the dip rule of section 6, and it needs the
  same episode counts (section 8.4).
- (c) **Trading ahead of the flow is not testable here.** It needs intraday data and execution, and the
  leveraged-fund part of the end-of-day effect "decreased over time" (Barbon et al.).

### 7.4 The players

| Player | When they must trade | Direction | Size proxy (measurable here?) | Predicted pattern and evidence read | Testable with daily OHLC + VIX + rates? |
|---|---|---|---|---|---|
| Daily-reset leveraged and inverse funds | every session, near the close | with the day's move: L(L - 1) R A (7.2) | yes for today's assets (section 7.3); no history of assets on disk | continuation into the close, partial reversal after: "end-of-day momentum and mean-reversion", with leveraged-fund effects "shorter-lived" and "decreased over time" (Barbon et al.); end-of-day volatility rises with potential rebalancing over volume, most on the most volatile days (Shum et al.) | partly: next-session (or close-to-next-open) reversal after large-move days, by VIX tercile; the last-hour move needs intraday data |
| Volatility-control and risk-parity funds | after realized volatility rises (their lookbacks and rebalancing rules are not public) | sell equities after a volatility spike, buy back as volatility falls | no: positions are not public and no size estimate was read | selling for days after a spike, buying in the calm that follows. Borio (BIS) on February 2018: some players, "like CTAs, were wrong-footed and forced to sell in order to cover losses", and "seemingly to a lesser extent, risk parity strategies" | partly: returns after rises in 21-day realized volatility or the VIX, but not separable from the volatility premium or from news |
| CTA trend followers | when trend signals flip (moving-average crossings, 1-12-month time-series momentum) | with the trend | no for positions; yes for a replicated signal | continuation over 1-12 months with partial reversal later (Moskowitz, Ooi and Pedersen, section 5.8); "forced sales by commodity trading advisers and other momentum traders" in early February 2018 (BIS) | yes for the signal (the 200-day state of section 9); no for the flow |
| Pension and balanced funds (calendar or threshold rebalancing) | month-end and quarter-end, or when weights drift past bands | against the stock-bond move: sell stocks after stocks beat bonds | partly: the month-to-date stock-minus-bond return, from index closes and ^TNX yields (both on disk for DEV) | "trillions of dollars of regular portfolio rebalancing"; when stocks are overweight, equity returns fall by 17 basis points over the next day; the predictability "enables certain market participants to profit by front-running the orders" (Harvey, Mazzoleni and Melone) | yes, with a bond-return proxy built from yields |
| Funds and investors with month-end cash needs | around month-end payment dates | sell before the cash need, buy after inflows | no | "temporary increases in the costs of debt and equity capital that coincide with key dates associated with month-end cash needs"; "many investors and their agents, including mutual funds, suffer from liquidity-related trading" (Etula et al.) | yes (calendar) |
| The turn of the month (a pattern whose cause is unsettled) | last trading day and first three days of each month | up | none: McConnell and Xu find no higher volume or fund flows at the turn | a 4-day window averaging 0.15% a day (value-weighted) against about -0.001% on other days, 1926-2005, in 31 of 35 countries; "investors received no reward for bearing market risk except at turns of the month" | yes; DEV after their sample (2006-2018) is clean |
| Tax-loss sellers | December | sell the year's losers, buy back in January | no | December pressure and a January rebound in losers and small stocks: the textbook account (Roll 1983 and Grinblatt and Moskowitz 2004 are the usual references; neither paper's content was read) | crudely: Russell 2000 against S&P 500 around the year-end |
| Positioning before scheduled FOMC announcements (the trader is not identified) | the afternoon before and the morning of 8 meetings a year | up, in the published sample | no | 49 bp in the 24 hours before, about 80% of excess returns since 1994 (Lucca and Moench, sample to March 2011); "essentially disappeared after 2015" (Kurov, Wolfe and Gilbert) | yes, close-to-close (about 33 bp in the paper), given an FOMC calendar (not fetched) |
| Retail leveraged-fund traders | discretionary | not contrarian: retail trading in leveraged ETFs "does not exhibit contrarian patterns observed in stock investments" (Nair 2024, an undergraduate thesis, CRSP 2005-2022 and TAQ retail trades) | no: shares-outstanding history is not on disk | contrarian flows would offset rebalancing: flows "substantially reduce the need for ETFs to rebalance when returns are large in magnitude" (Ivanov and Lenkey) | no |
| Index funds at index changes | effective-date close | buy additions, sell deletions | per event (single names only) | the S&P 500 addition effect fell from 7.6% (1990s) to 0.8% (past decade) (Greenwood and Sammon) | not at index level |
| Leveraged and inverse volatility ETPs (an analog, not a vehicle here) | the last hour, "right before 16:15" | buy VIX futures as the VIX rises, long and inverse products alike | "about $4 billion at end-2017" (BIS) | on 5 February 2018 "a higher VIX futures price necessitated even greater VIX futures purchases by the ETPs, creating a feedback loop"; the inverse product XIV "fell 84%" | no; it shows how a rebalancing feedback loop ends |

Left out: dealers' hedging of options, which Barbon et al. study as a second end-of-day flow. Measuring it needs
option data, which the owner ruled out.

### 7.5 Why a pattern can persist, and what erases it

**Persistence: limits to arbitrage.**

- Shleifer and Vishny contrast textbook arbitrage, which "requires no capital and entails no risk", with real
  arbitrage, which needs capital and is risky. Arbitrage becomes "ineffective in extreme circumstances when prices
  diverge far from fundamental values".
- In (7.1) this is a small N and a large a exactly when sigma is high. Forced-flow patterns should therefore be
  largest in high-VIX states. That is where a pre-registered test should look first (the section 9 terciles), and
  it is also where the per-episode risk is largest.

**Persistence: costly information.**

- If finding or exploiting a pattern has a cost, prices cannot reflect it fully, or no one would bear the cost.
- That is the conclusion in the title of Grossman and Stiglitz (1980), "On the Impossibility of Informationally
  Efficient Markets". Only the bibliographic record was read (it has no abstract), so nothing else is cited from it.

**Erasure: publication.**

- McLean and Pontiff, as summarized by the CFA Institute digest (the journal pages had no abstract), studied 97
  predictors:
  - returns are "26 percentage points (pps) lower" out of sample and "58 pps lower after publication";
  - average monthly returns are 0.582% in sample, 0.402% out of sample before publication, and 0.264% after;
  - acceptance and decay are fast "when the pattern of returns is not too noisy and the payoff horizon is short".
- Calendar and flow patterns are of that low-noise, short-horizon kind, so they should decay fastest.
- Decay on this list:
  - the index-addition effect fell from 7.6% to 0.8%;
  - the pre-FOMC drift disappeared after 2015;
  - the leveraged-fund end-of-day effects decreased.

**Rule for section 8.** For data after a paper's sample, expect 42% of the published effect (1 - 0.58). Expect the
full size only for data inside its sample, where it adds no independent evidence.

### 7.6 Checks and sources for section 7

- **s7_flow_formula_exact** (seed SEED+70): (7.2) against the exposure gap, max error 1e-9 of assets (pass).
- B. Tuzun, "Are Leveraged and Inverse ETFs the New Portfolio Insurers?", Federal Reserve FEDS 2013-48, draft of
  July 16, 2013, https://www.federalreserve.gov/pubs/feds/2013/201348/201348pap.pdf (saved and read 2026-12-18).
  Supports: $20.14 billion of assets, $1.04 billion per 1% move, 0.84% of daily volume, 2-3% of last-hour volume for
  average large, mid-cap and technology stocks and up to 18% for small stocks. It also says "See Cheng and Madhavan
  (2009) for their derivation of the same rebalancing formula"; Cheng and Madhavan's paper itself could not be
  fetched.
- I. T. Ivanov and S. L. Lenkey, "Are Concerns About Leveraged ETFs Overblown?", FEDS, December 2014,
  https://www.federalreserve.gov/econres/feds/are-concerns-about-leveraged-etfs-overblown.htm (abstract page, read
  2026-12-18). Supports: flows "substantially reduce the need for ETFs to rebalance when returns are large in
  magnitude"; flows "can completely eliminate ETF rebalancing in the limit"; flows "mitigate the potential for these
  products to amplify volatility".
- P. Shum, W. Hejazi, E. Haryanto and A. Rodier, "Intraday Share Price Volatility and Leveraged ETF Rebalancing",
  Review of Finance 20(6), 2379-2409, 2016, https://ideas.repec.org/a/oup/revfin/v20y2016i6p2379-2409..html (read
  2026-12-18). Supports: over 2006-11, "end-of-day volatility was positively and statistically significantly
  correlated" with potential rebalancing over volume, with the largest effects on the most volatile days;
  implications for predatory trading; providers' view that the funds are "too small to make a meaningful impact on
  volatility".
- A. Barbon, H. Beckmeyer, A. Buraschi and M. Moerke, "Liquidity Provision to Leveraged ETFs and Equity Options
  Rebalancing Flows: Evidence from End-of-Day Stock Prices", Swiss Finance Institute Research Paper 22-40, 2022,
  https://ideas.repec.org/p/chf/rpseri/rp2240.html (read 2026-12-18). Supports: "We show that they induce
  end-of-day momentum and mean-reversion in returns"; leveraged-fund effects "shorter-lived"; "LETFs effects have
  decreased over time".
- C. Borio, BIS Quarterly Review on-the-record remarks, 10 March 2018,
  https://www.bis.org/publ/qtrpdf/r_qt1803_ontherecord.htm (read 2026-12-18). Supports: "wrong-footed and forced to
  sell in order to cover losses"; "seemingly to a lesser extent, risk parity strategies"; "leverage, be it overt or
  embedded in the various instruments, amplified the moves". The remarks do not mention volatility-targeting funds.
- BIS Quarterly Review, March 2018, https://www.bis.org/publ/qtrpdf/r_qt1803a.htm (read 2026-12-18). Supports:
  "forced sales by commodity trading advisers and other momentum traders"; volatility ETPs rebalance "usually in the
  last hour of the trading day", "right before 16:15"; the feedback-loop quote; "about $4 billion at end-2017"; XIV
  "fell 84%"; "the aggregate positions in these instruments are relatively small".
- C. R. Harvey, M. G. Mazzoleni and A. Melone, "The Unintended Consequences of Rebalancing", NBER Working Paper
  33554, 2025, https://ideas.repec.org/p/nbr/nberwo/33554.html (read 2026-12-18). Supports: "trillions of dollars
  of regular portfolio rebalancing", "based on calendar schedules or deviations from allocation targets"; "a
  decrease in equity returns of 17 basis points over the next day"; front-running; a cost of "about $16 billion
  annually".
- E. Etula, K. Rinne, M. Suominen and L. Vaittinen, "Dash for Cash: Monthly Market Impact of Institutional
  Liquidity Needs", Review of Financial Studies 33(1), 75-111, 2020,
  https://ideas.repec.org/a/oup/rfinst/v33y2020i1p75-111..html (read 2026-12-18). Supports the two quotes in the
  table. The abstract gives no size of the return pattern.
- J. J. McConnell and W. Xu, "Equity Returns at the Turn of the Month", Financial Analysts Journal 64(2), 49-64,
  2008, https://ideas.repec.org/a/taf/ufajxx/v64y2008i2p49-64.html (read 2026-12-18). Supports: 0.15% (value-weighted)
  and 0.22% (equal-weighted) a day in the 4-day window against about -0.001% and 0.04% on other days, 1926-2005; 31
  of 35 countries; no evidence of higher volume or fund flows at the turn; it "remains a puzzle in search of an
  answer".
- D. O. Lucca and E. Moench, "The Pre-FOMC Announcement Drift", Federal Reserve Bank of New York Staff Report 512
  (revised August 2013), https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr512.pdf (saved and
  read 2026-12-18). Supports: "since 1994, the S&P500 index has on average increased 49 basis points in the 24 hours
  before scheduled FOMC announcements"; about 80% of realized excess stock returns since 1994; t above 4.5; Sharpe
  ratio 1.14, annualized as sqrt(8) times the per-meeting ratio (footnote 12); close-to-close about 33 bp with an
  annualized Sharpe ratio of 0.84; a one-standard-deviation VIX increase is associated with pre-FOMC returns 31 bp
  higher; sample 1994:09-2011:03.
- A. Kurov, M. H. Wolfe and T. Gilbert, "The disappearing pre-FOMC announcement drift", Finance Research Letters
  40, 2021, https://ideas.repec.org/a/eee/finlet/v40y2021ics1544612320315956.html (read 2026-12-18). Supports: the
  sample extended to December 2019; the drift "essentially disappeared after 2015".
- R. Greenwood and M. C. Sammon, "The Disappearing Index Effect", NBER Working Paper 30748, 2022,
  https://ideas.repec.org/p/nbr/nberwo/30748.html (read 2026-12-18). Supports: addition effects of 3.4% (1980s),
  7.6% (1990s) and 0.8% (past decade); deletions -0.6% (2010-2020).
- A. Shleifer and R. W. Vishny, "The Limits of Arbitrage", Journal of Finance 52(1), 35-55, 1997,
  https://ideas.repec.org/a/bla/jfinan/v52y1997i1p35-55.html (read 2026-12-18). Supports the quotes in 7.5.
- R. D. McLean and J. Pontiff, "Does Academic Research Destroy Stock Return Predictability?", Journal of Finance
  71(1), 5-32, 2016. The journal and RePEc pages had no abstract, and Wiley refused the fetch. The numbers are from
  the CFA Institute digest summary,
  https://rpc.cfainstitute.org/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary
  (read 2026-12-18; a secondary source).
- S. Nair, "Retail Trading of Leveraged ETFs", NYU Stern undergraduate honors thesis, April 30, 2024 (not peer
  reviewed),
  https://w4.stern.nyu.edu/sternfin/Rosenwald/Nair_Rosenwald_Fellowship_Paper_May%202024.pdf (the PDF text was
  extracted and read 2026-12-18). Supports: "embedded leverage leads to mostly negative alphas" and the
  "does not exhibit contrarian patterns" quote.
- Grossman and Stiglitz (1980), American Economic Review 70(3), 393-408: bibliographic record only,
  https://ideas.repec.org/a/aea/aecrev/v70y1980i3p393-408.html (read 2026-12-18; "No abstract is available").
- Index member lists: https://en.wikipedia.org/wiki/List_of_S%26P_500_companies and
  https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies (read 2026-12-18; inputs, not claims).

## 8. Testing and power

### 8.1 The best of K null rules

Suppose each of K independent rules has no edge. With i.i.d. daily returns, the estimated per-day Sharpe ratio
over n = 252 Y days has standard deviation about 1/sqrt(n), so the annualized estimate has standard deviation
1/sqrt(Y). The expected maximum of K standard normals is approximately
(1 - gamma) Phi^-1(1 - 1/K) + gamma Phi^-1(1 - 1/(K e)), with gamma = 0.5772 (the approximation in Bailey and
Lopez de Prado's deflated Sharpe ratio paper). Hence

    E[max over K null rules of the annualized Sharpe ratio] ~ [(1 - gamma) Phi^-1(1 - 1/K) + gamma Phi^-1(1 - 1/(K e))] / sqrt(Y).   (8.1)

`theory_letf_s8_expected_max_sharpe.csv` checks the 10-year column by exact sampling (2,520 days, 5,000
replications per K; relative error at most 1.9%). The other columns scale it by sqrt(10/Y):

| K rules tried | 10 years | DEV (33 years) | HOLDOUT (7.9 years) | DEV + HOLDOUT (40.9 years) |
|---|---|---|---|---|
| 10 | 0.50 | 0.27 | 0.56 | 0.25 |
| 100 | 0.80 | 0.44 | 0.90 | 0.40 |
| 1,000 | 1.03 | 0.57 | 1.16 | 0.51 |

With 100 rules tried on DEV, the best pure-noise rule shows an annual Sharpe ratio of about 0.44 against its
benchmark. That is more than the information ratio (excess / TE) of most rules in the section 5.3 tables: 0.01
for the 200-day rule at 3x under GBM (0.47% / 34%), 0.21 for volatility targeting at 3x under GARCH (2.56% / 12%);
only volatility targeting in the regime model passes it (0.46 at 3x). A DEV discovery is judged against (8.1), not
against zero [LEARNED §4 lesson 2].

### 8.2 Corrections for selection

- **Deflated Sharpe ratio (DSR).** The probability that the true Sharpe ratio exceeds the benchmark SR_0 given by
  (8.1), using the cross-trial variance of the estimated Sharpe ratios and the selected rule's skewness g3 and
  kurtosis g4 (per-period Sharpe ratio, T periods):

      DSR = Phi[ (SR_hat - SR_0) sqrt(T - 1) / sqrt(1 - g3 SR_hat + (g4 - 1)/4 SR_hat^2) ].                      (8.2)

  The paper says the DSR "corrects for two leading sources of performance inflation: Selection bias under multiple
  testing and non-Normally distributed returns". It is implemented read-only in `multitest.deflated_sharpe` and
  `engine.deflated_sharpe`.
- **PBO by CSCV** (Bailey, Borwein, Lopez de Prado and Zhu):
  - split the T x K matrix of rule returns into S equal blocks;
  - for each of the C(S, S/2) ways to make half the blocks "in sample", find the in-sample best rule and its rank
    in the other half;
  - PBO is the share of splits in which that rank is below the median.
  - Check **s8_pbo**: 0.420 on pure noise (20 rules, 1,600 days, S = 10, mean of 10 draws; about one half is the
    coin-flip value), and 0.000 when one rule carries a daily Sharpe ratio of 0.4. That edge is very large: it
    checks the code's direction, not its power.
- **Holm and Benjamini-Hochberg** (standard procedures; the original papers were not fetched):
  - Holm controls the familywise error. Sort the m p-values, multiply the i-th smallest by (m - i + 1), and take
    the running maximum.
  - Benjamini-Hochberg controls the false discovery rate. Multiply the i-th smallest by m / i, and take the running
    minimum from the largest.
  - A worked example is in the table after this list.
- **White's Reality Check and Hansen's SPA** for the best of K timing rules against buy-and-hold:
  - the inputs are the K daily differentials d_k,t (rule's log return minus the benchmark's);
  - H0: max_k E[d_k] <= 0; the statistic is max(0, max_k sqrt(n) mean(d_k) / omega_k);
  - the null distribution comes from a stationary bootstrap with re-centred means.
  - White's Reality Check re-centres every rule at its own mean, which is conservative when poor rules are
    included. Hansen's SPA_c re-centres only the rules that are not "very bad" (threshold
    -omega_k sqrt(2 log log n / n)). This description is from the repo's implementation `src/fearsignal/spa.py`;
    Hansen's paper was not read.
  - White's abstract defines the target as "testing the null hypothesis that the best model encountered in a
    specification search has no predictive superiority over a given benchmark model".
  - Check **s8_spa_size**: under a null of 10 i.i.d. zero-mean rules (n 500, block 5, B 500), the plain SPA_c
    rejected 12.8% of 400 samples at a nominal 10%, and White's RC also 12.8%. That is 1.9 binomial standard errors
    above 10% (SE 1.5%), not by itself evidence of over-rejection on Gaussian data. The calibrated SPA_c
    (`spa_calibrated`, a double bootstrap, B = R = 99) rejected 0 of 100; if its true rate were 10% that would
    happen with probability 0.9^100 = 3e-5, so at B = R = 99 it is clearly conservative.
  - On this project's fat-tailed data the plain SPA_c was 2-2.6 times oversized (the module's docstring), so the
    pre-registration should use the calibrated version with B, R >= 999 (the docstring's recommendation for
    decisions; its size and power at 999 were not checked here). A conservative family-wise test has less power
    than the single exact-size one-sided tests behind the power figures of sections 8.3-8.6, so those figures are
    upper bounds for a rule tested inside a family.
- **Stationary bootstrap** (Politis and Romano 1994): resample blocks of random geometric length so the resampled
  series stays stationary. The paper's page returned 404, so the method is used as implemented in `spa.py`
  (`sb_indices`) and is not cited as read.
- **Newey-West.** A heteroskedasticity- and autocorrelation-consistent variance "that is positive semi-definite by
  construction". Check **s8_lo_and_nw**: under AR(1) phi = 0.3, the Newey-West(10) standard error of a mean is
  0.946 of the true one, while the i.i.d. formula gives 0.720 of it, overstating t by about 39%.
- **Lo (2002).** The i.i.d. standard error of a per-period Sharpe ratio, sqrt((1 + SR^2/2) / n), matches the
  simulation to 0.3% (check s8_lo_and_nw). That formula is standard and is not in the abstract read here. The
  abstract warns that Sharpe ratios "cannot be annualized by multiplying by sqrt(12) except under very special
  circumstances" and can be overstated "by as much as 65 percent" under serial correlation. Annualize only after
  checking autocorrelation; for daily timing rules use the Newey-West t of the mean daily differential.

Holm and Benjamini-Hochberg on six example p-values (`theory_letf_s8_summary.json`):

| p | 0.001 | 0.008 | 0.012 | 0.04 | 0.2 | 0.03 |
|---|---|---|---|---|---|---|
| Holm | 0.006 | 0.04 | 0.048 | 0.09 | 0.2 | 0.09 |
| BH | 0.006 | 0.024 | 0.024 | 0.048 | 0.2 | 0.045 |

### 8.3 Always-on timing rules: years needed

For a rule that differs from buy-and-hold on most days, let e be the annual mean of the daily log differential and
TE its annual standard deviation (the tracking error). With independent years, t = e sqrt(Y) / TE. Then:

- t = 2 needs Y = (2 TE / e)^2, formula (5.3).
- 80% power for a one-sided 5% test needs Y = ((1.645 + 0.842) TE / e)^2.
- The smallest excess each window can detect at t = 2 is 2 TE / sqrt(Y) (`theory_letf_s8_min_detectable_excess.csv`):

| Tracking error | DEV (33 y) | DEV with VIX (29 y) | DEV with VIX3M (11 y) | HOLDOUT (7.9 y) | DEV + HOLDOUT (40.9 y) |
|---|---|---|---|---|---|
| 5% (volatility targeting) | 1.74% | 1.86% | 3.02% | 3.56% | 1.56% |
| 10% | 3.48% | 3.71% | 6.03% | 7.12% | 3.13% |
| 20% (200-day rule at 2x) | 6.96% | 7.43% | 12.06% | 14.23% | 6.25% |
| 30% | 10.4% | 11.1% | 18.1% | 21.3% | 9.4% |

For 80% power multiply by 1.24 (2.487 / 2). The tracking errors come from section 5.3: volatility targeting 4-13%,
the 200-day rule 21-34%, the growth filter 11-43%.

### 8.4 Episodic rules: episodes needed

For a rule that bets only in episodes (after dips or fear spikes), let SR_e be the per-episode Sharpe ratio of the
episode's excess return. With n independent episodes, t = SR_e sqrt(n), so t = 2 needs n = (2 / SR_e)^2
(`theory_letf_s8_power_episodes.csv`; check **s8_power_formula**: simulated power at the formula's n is 0.801 for
SR_e 0.2 and 0.809 for 0.3, target 0.80):

| Per-episode Sharpe ratio | Episodes for t = 2 | for 80% power, one-sided 5% | for 80% power, one-sided 2.5% |
|---|---|---|---|
| 0.1 | 400 | 618 | 785 |
| 0.2 | 100 | 155 | 196 |
| 0.3 | 44 | 69 | 87 |
| 0.5 | 16 | 25 | 31 |
| 1.0 | 4 | 6 | 8 |

Leverage does not change SR_e: it multiplies the excess and its standard deviation by L, and adds drag. The episode
count is the same at 1x and 3x.

DEV episode counts, with events within 20 sessions of the previous one joining its episode (`theory_letf_s8_summary.json`):

| Event on DEV | Days | Independent episodes | Smallest SR_e detectable at t = 2 |
|---|---|---|---|
| S&P 500 down 3% or more in a day | 91 | 37 | 0.33 |
| S&P 500 down 5% or more | 21 | 9 | 0.67 |
| VIX close above 30 (1990-2018) | 585 | 24 | 0.41 |
| VIX close above 40 | 168 | 9 | 0.67 |
| VIX up 30% or more in a day | 33 | 25 | 0.40 |
| the repo's minimum of 12 episodes [LEARNED §4 lesson 12] | | 12 | 0.58 |

The section 6 dip trade at phi = -0.08 has SR_e of about 0.17, which needs about 140 episodes; DEV has 37. The
detectable 0.33 is about twice that example. DEV cannot confirm a dip or fear-spike rule at index level unless its
edge per episode is large. HOLDOUT episodes were not counted (that would touch HOLDOUT data); if they occur in
proportion to length (7.9 / 33 years for the S&P 500 count, 7.9 / 29 years for the VIX count, which starts in
1990), HOLDOUT has about 9 "down 3%" and 6.5 "VIX above 30" episodes, enough to detect only SR_e of about 0.67 and
0.78 (the first version scaled the VIX count by 33 years and gave 6 and 0.83; corrected in the verification).

### 8.5 Calendar and flow effects: the published sizes on our windows

`theory_letf_s8_literature_power.csv` evaluates each effect at the size its source reports. The 42% rows apply the
post-publication decay of 7.5. The turn-of-month per-episode Sharpe ratio is 4 x 0.15% over the standard deviation
of a 4-day S&P 500 return at its DEV volatility (18.08% x sqrt(4/252) = 2.28%), giving 0.263. The month-end
rebalancing Sharpe ratio is Harvey, Mazzoleni and Melone's 17 bp over the S&P 500's daily standard deviation at DEV
volatility (1.14%), giving 0.149; that half of all month-ends qualify (stocks far enough ahead of or behind bonds) is
an assumption.

| Effect at 1x | Per-episode Sharpe | Episodes for t = 2 | t on DEV after the paper's sample | t on all DEV | t on HOLDOUT |
|---|---|---|---|---|---|
| Turn of the month, published size (7.2% a year) | 0.263 | 58 months | 3.29 (2006-18, 156 months) | 5.24 (396 months; mostly inside the paper's sample) | 2.57 (95 months) |
| Turn of the month at 42% of size | 0.111 | 327 months | 1.38 | 2.20 | 1.08 |
| Pre-FOMC, 2pm-to-2pm as published (3.9% a year) | 0.403 | 25 meetings | 3.02 (2012-18, 56 meetings) | | 3.20 (about 63 meetings) |
| Pre-FOMC, close-to-close as published (2.6-2.7% a year) | 0.297 | 45 meetings | 2.22 | | 2.36 |
| Month-end rebalancing pressure, published size (17 bp the next day; 1.0% a year) | 0.149 | 180 qualifying month-ends | the paper's sample period was not in the abstract read | 2.10 (198 qualifying month-ends) | 1.03 (about 48) |
| Month-end rebalancing at 42% of size | 0.063 | 1,018 | | 0.88 | 0.43 |

How to read it:

- **The turn of the month is the only calendar effect our windows can detect at its decayed size**, and then only
  on all of DEV (t 2.20), most of which is inside McConnell and Xu's sample. Its clean test is 2006-2018 at t 1.38,
  or HOLDOUT at t 1.08.
- **Pre-FOMC would be detectable if it had survived**, but its own follow-up says it disappeared after 2015, which
  is most of the clean window.
- **Month-end rebalancing pressure is detectable only at its published size and only on all of DEV** (t 2.10); at
  42% of its size no window sees it. Its exact trigger (which day, which stock-bond gap, which threshold) needs the
  full paper, which was not read. It also overlaps the turn-of-the-month window in time, so the two must be
  estimated in one regression.
- **At 3x a 4-day window costs little drag.** The variance drag is (L^2 - L)/2 sigma^2 x 4/252 = 0.16% at S&P 500
  volatility, against three times a 0.6% window, before carry.
- **Leverage cannot raise these t statistics.** Only more episodes can.

**Net of financing, drag, fund costs and trading** (`calendar_net_arithmetic`, `theory_letf_s8_registration.json`;
formula values from the published sizes; corrected in the verification). McConnell and Xu's 0.15% a day is a raw
market return ("market return", T-bills included), and a fund's added exposure earns the index return minus the
T-bill rate, so the turn-of-the-month rule must pay the T-bill rate on the added exposure: (e - 1) x 4 x r/252 per
window, 0.048% for 1 -> 2 at r = 3% (0.57% a year). Harvey, Mazzoleni and Melone's 17 bp is a "decrease in equity
returns ... over the next day", i.e. relative to the normal next-day return, so moving the 1x fund to T-bills also
gives up the normal next-day premium (0.02% at the 5% prior). The first version of this table omitted both terms.

| Rule | Size | Gain per episode (raw, as published) | T-bill financing or forgone premium | Extra drag | Extra fund cost | Switching (repo costs) | Net a year: repo costs / low-cost case |
|---|---|---|---|---|---|---|---|
| Turn of the month, exposure 1 -> 3 in the window | published | 1.20% | 0.10% | 0.21% | 0.03% | 0.30% | +6.82% / +9.70% |
| Turn of the month, exposure 1 -> 2 in the window | published | 0.60% | 0.05% | 0.08% | 0.01% | 0.15% | +3.72% / +5.16% |
| Turn of the month, exposure 1 -> 3 in the window | 42% | 0.50% | 0.10% | 0.21% | 0.03% | 0.30% | -1.53% / +1.35% |
| Turn of the month, exposure 1 -> 2 in the window | 42% | 0.25% | 0.05% | 0.08% | 0.01% | 0.15% | -0.45% / +0.99% |
| Month-end rebalancing, 1x fund -> T-bills for the next session | published | 0.17% | 0.02% | 0 | 0 | 0.10% | +0.30% / +0.78% |
| Month-end rebalancing, 1x fund -> T-bills for the next session | 42% | 0.07% | 0.02% | 0 | 0 | 0.10% | -0.29% / +0.19% |

Both calendar rules live or die on the trading cost and on how much of the published effect is left. At 42% of its
size and the repo's costs, the turn-of-the-month rule loses about 0.45% a year (1 -> 2) and 1.53% (1 -> 3).

The per-episode Sharpe ratios of the power table earlier in this section (0.263 and 0.149) are those of the
published effects: the window against the other days, and the next day against a normal day. The registered
turn-of-the-month test compares the window with the days outside it at the same exposure, where the T-bill rate
cancels, so its power is unchanged. The rules' own excess over the 1x fund before drag and costs is smaller: per
window 0.552% (published) and 0.204% (42%),
Sharpe ratios 0.243 and 0.090, t 3.84 and 1.42 on the 251 clean months; per qualifying month-end 0.150% and 0.052%,
Sharpe ratios 0.132 and 0.045, t 1.86 and 0.64 on DEV's 198 (`calendar_rule_vs_1x_before_costs` in the same JSON).

### 8.6 State-dependent exposure: expected size and power

The volatility and trend gates of section 5 are, at bottom, exposure maps: exposure e_s in state s. Under an
**assumed** premium of 5% a year that is the same in every state, with each exposure held as the cheapest fund mix
and the DEV state shares and next-session volatilities of section 5.2, the excess over a fixed exposure e0 and its
tracking error are

    excess = sum_s pi_s [g(e_s; sigma_s) - g(e0; sigma_s)],   TE = sqrt(sum_s pi_s (e_s - e0)^2 sigma_s^2).      (8.3)

(`registered_rule_power`, `theory_letf_s8_rule_power.csv`; check **s8_rule_power_mc**: on synthetic days with the
S&P 500 state shares and volatilities, the simulated excess and TE match (8.3), for example +2.80% (SE 0.13%)
against +2.66% and TE 15.74% against 15.74% for the VIX map against fixed 2.) Excess % a year (TE %), and the t a
test would reach on each window if that excess were the truth (formula values; no returns were computed):

| Index | Rule (exposure by state) | vs fixed 1x | vs fixed 2x | vs its own average exposure | t vs fixed 1x on DEV / HOLDOUT | years for t = 2 vs fixed 1x |
|---|---|---|---|---|---|---|
| S&P 500 | trend: 2 above the 200-day average, 1 below | +1.10 (11.5) | +1.91 (13.9) | +1.40 (10.9) at 1.75 | 0.55 / 0.27 | 438 |
| S&P 500 | trend: 2 above, 0 below | +0.86 (18.1) | +1.67 (27.9) | +0.86 (21.8) at 1.51 | 0.27 / 0.13 | 1,773 |
| S&P 500 | trend: 1 above, 0 below (the 200-day rule at 1x) | -0.24 (13.9) | +0.57 (30.2) | +0.27 (10.9) at 0.75 | -0.10 / -0.05 | never |
| S&P 500 | VIX: 3 / 2 / 1 by tercile | +2.11 (12.9) | +2.66 (15.7) | +2.66 (15.7) at 2.00 | 0.88 / 0.46 | 150 |
| S&P 500 | VIX: 2 / 2 / 1 (act in the top tercile only) | +1.41 (9.4) | +1.95 (14.9) | +1.43 (10.4) at 1.67 | 0.81 / 0.42 | 176 |
| S&P 500 | VIX: 2 when calm, 1 when high, with hysteresis (enter "high" above 20.74, leave it below the median 17.4) | +1.34 (8.0) | +1.89 (15.7) | +1.27 (9.5) at 1.56 | 0.90 / 0.47 | 142 |
| Nasdaq-100 | trend: 2 above, 1 below | -1.92 (18.2) | +4.45 (19.2) | +2.13 (15.0) at 1.74 | -0.60 / -0.30 | never |
| Nasdaq-100 | trend: 1 above, 0 below | +0.57 (19.2) | +6.94 (42.4) | +0.26 (15.0) at 0.74 | 0.17 / 0.08 | 4,574 |
| Nasdaq-100 | VIX: 3 / 2 / 1 | -1.13 (21.2) | +5.60 (24.0) | +5.60 (24.0) at 2.00 | -0.29 / -0.15 | never |
| Nasdaq-100 | VIX: 2 / 2 / 1 | -0.60 (14.9) | +6.12 (22.3) | +3.08 (15.7) at 1.67 | -0.22 / -0.11 | never |
| SOX | any of the four leveraged maps | -3.7 to -7.9 | +9.8 to +14.0 | | negative | never |
| SOX | trend: 1 above, 0 below | +2.45 (29.6) | +20.14 (63.8) | -0.19 (20.3) at 0.61 | 0.41 / 0.23 | 581 |

Kelly exposure of (2.3) by state at the same assumed premium (p/sigma_s^2 when that is at most 1, (p - s)/sigma_s^2
when that is at least 1, so the entries below 1 are p/sigma_s^2), and the standard error with which DEV could
measure the premium inside each state (sigma_s / sqrt(years in the state)):

| Index | VIX low / mid / high tercile: Kelly (half Kelly) | Above / below the 200-day average | Premium SE in VIX low / mid / high |
|---|---|---|---|
| S&P 500 | 5.6 (2.8) / 2.5 (1.2) / 0.75 (0.38) | 2.6 (1.3) / 0.64 (0.32) | 2.9% / 4.4% / 8.3% |
| Nasdaq-100 | 2.0 (1.0) / 1.0 (0.51) / 0.33 (0.17) | 1.0 (0.50) / 0.35 (0.18) | 4.8% / 6.7% / 12.5% |
| Russell 2000 | 2.9 (1.5) / 1.7 (0.86) / 0.58 (0.29) | 1.9 (0.94) / 0.62 (0.31) | 4.0% / 5.2% / 9.5% |
| SOX | 0.88 (0.44) / 0.51 (0.26) / 0.19 (0.10) | 0.53 (0.26) / 0.22 (0.11) | 8.7% / 11.4% / 17.2% |
| Dow | 5.6 (2.8) / 2.5 (1.2) / 0.82 (0.41) | 2.8 (1.4) / 0.74 (0.37) | 2.9% / 4.8% / 8.3% |

Reading:

- **Leverage pays only in calm states on the broad indices.** At a 5% premium, state-dependent leverage beats both
  fixed 1x and fixed 2x on the S&P 500, the Dow and the Russell 2000. On the Nasdaq-100 it beats fixed 2x but loses
  to fixed 1x, because even in the calm tercile the Nasdaq-100's Kelly exposure is about 2 and its half Kelly about
  1. On semiconductors every leveraged map loses to 1x: Kelly is below 1 in every state.
- **None of these gains is detectable on our windows.** Against fixed 1x the t is at most 0.90 on DEV and 0.47 on
  HOLDOUT, and t = 2 would take 142 years or more.
- **The one comparison with power is a sizing result, not a timing one.** Against fixed 2x on semiconductors the
  VIX 2 / 2 / 1 map would reach t = 2.04 on DEV (1.17 on HOLDOUT; 23 years for t = 2) and the trend 2 / 1 map 1.90.
  Both only restate that a fixed 2x semiconductor fund sits far above its Kelly exposure (0.35 at a 5% premium), so
  cutting exposure in any state helps. That is registered as sizing (Implications, item 2: V2), not as timing.
- **The premium inside a state cannot be measured either.** Its DEV standard error is 2.9-8.3% a year on the
  S&P 500, as large as the premium itself.
- **What can be measured precisely is the variance by state**, and with it the drag. A registered volatility gate
  must therefore rest on the variance argument plus a stated premium prior. Its test should be one of no harm (not
  worse than fixed 1x by more than a registered margin), not one of detected superiority (Implications, item 4: F-VOL).
- **The VIX map gives more excess per unit of TE than the trend map** (0.16 against 0.10 on the S&P 500 against
  fixed 1x), as the GARCH simulations of section 5.3 also showed. "Cash below the average" is dominated by "1x below
  the average" on the S&P 500.
- **The plain 200-day rule at 1x (1 above, cash below) is a premium bet, not a drag filter, on the broad indices.**
  At the S&P 500's 28.1% volatility below the average, a 1x fund still grows faster than cash if the premium there
  is 5% (its drag is 3.9%), so going to cash costs 0.24% a year. It gains only where the volatility below the
  average is so high that even 1x loses to cash: the Nasdaq-100 (+0.57%) and semiconductors (+2.45%). Detecting
  either would take 581 years or more.

**Turnover.** Each change of exposure by d moves a weight d/2 between the 1x and the 3x fund (section 2.9), so a
rule's yearly trading cost is (summed |change of exposure| a year) x (half the cost of selling one fund and buying the
other). On DEV the VIX tercile state changed 23.3 times a year (mean spell 10.8 sessions) and the trend state 6.6
times (section 9). The hysteresis version of the top-tercile rule changes 2.9 times a year (mean spell 87 sessions);
its calm state holds 56.2% of DEV sessions, with next-session S&P 500 volatility 10.7% in the calm state and 23.7% in
the high state (`theory_letf_s9_regimes.json`). At a 5% premium the calm state's Kelly exposure is 3.96, so 2x there
is about half Kelly; the high state's is 0.89, so 1x there is about full Kelly.

**Non-inferiority power.** A registered rule passes a one-sided non-inferiority test against fixed exposure 1 at
margin M when the lower 95% bound of its annual excess is above -M. With SE = TE / sqrt(Y):

    pass  <=>  estimate > 1.645 SE - M,      P(pass | true excess) = 1 - Phi((1.645 SE - M - true) / SE).            (8.4)

At true = -M the pass probability is 5%, the error the test controls (`noninferiority_power`). Costs, net excess and
power for the S&P 500 maps against fixed 1x, DEV and HOLDOUT pooled, M = 2% (`theory_letf_s9_turnover_cost.csv`; the
repo's cost assumption is 5 bp a side for the 1x fund and 10 bp for a leveraged fund [LEARNED §3.6]; the low-cost case
of 1 bp and 2 bp is an assumption, not a measurement):

| Rule vs fixed 1x | Summed exposure change a year | Cost a year: repo / low | Assumed excess: gross / net of repo cost / net of low cost | TE | Years | Pass if the estimate exceeds | P(pass) if the net excess is true: repo / low cost | P(pass) if the true excess is 0 |
|---|---|---|---|---|---|---|---|---|
| VIX 2 / 1 with hysteresis | 2.9 | 0.21% / 0.04% | +1.34% / +1.13% / +1.30% | 8.0% | 36.9 | +0.17% | 0.77 / 0.81 | 0.45 |
| VIX 2 / 2 / 1 | 11.8 | 0.88% / 0.18% | +1.41% / +0.53% / +1.24% | 9.4% | 36.9 | +0.54% | 0.50 / 0.67 | 0.36 |
| VIX 3 / 2 / 1 | 23.3 | 1.75% / 0.35% | +2.11% / +0.37% / +1.77% | 12.9% | 36.9 | +1.50% | 0.30 / 0.55 | 0.24 |
| trend 2 / 1 | 6.6 | 0.50% / 0.10% | +1.10% / +0.60% / +1.00% | 11.5% | 40.9 | +0.96% | 0.42 / 0.51 | 0.30 |

(Without costs, `theory_letf_s8_noninferiority.csv`: VIX 3 / 2 / 1 0.61, VIX 2 / 2 / 1 0.72, trend 2 / 1 0.53, and
trend 2 / 0 only 0.26.)

What this shows:

- **Turnover decides which timing map is worth registering.** At the repo's costs the VIX tercile map spends 1.75% of
  its assumed 2.11% on trading; the hysteresis map keeps 1.13% of its 1.34%.
- **Even non-inferiority is a weak test on our windows.** A map whose true excess is zero passes 24-45% of the time;
  one whose assumed net excess is true passes 30-81%. What the test guarantees is the other side: a rule that truly
  costs M a year or more passes at most 5% of the time.
- **The hysteresis map has the best power** because it has the smallest TE and the smallest cost.

### 8.7 What DEV and HOLDOUT can and cannot detect

- **DEV (33 years) can detect:**
  - volatility-management gains of about 2% a year or more at a tracking error near 5%;
  - trend or growth filters only if they add about 7% a year at TE 20%;
  - episodic rules only with a per-episode Sharpe ratio of about 0.33 (S&P 500 drops) to 0.67 (5% drops, VIX above
    40);
  - the turn of the month at its published size.
- **HOLDOUT (7.9 years) cannot detect, on its own:**
  - any always-on timing excess below 7.1% a year at TE 10% (14.2% at TE 20%);
  - any episodic effect with a per-episode Sharpe ratio below about 0.7-0.8, if its episodes occur in proportion
    to its length (section 8.4).
- **Use HOLDOUT as a confirmation of sign and size, not as a second discovery.** A sensible registered criterion:
  the HOLDOUT estimate has the DEV sign and is not below the DEV estimate by more than 2 HOLDOUT standard errors,
  and the pooled DEV + HOLDOUT t is at least 2. The 2022-26 part of HOLDOUT is semi-clean and must be reported
  separately.
- **The number of rules tried must be registered.** At K = 100 the expected best null Sharpe ratio on DEV is 0.44
  (8.1).
- **The registered tests:**
  - the calibrated SPA_c across the timing family against buy-and-hold of the same vehicle;
  - DSR at the registered K;
  - PBO by CSCV with S = 16;
  - for episodic rules, an episode-clustered t with at least 12 episodes, and the result without the most
    influential episode [LEARNED §4 lesson 12];
  - the sign in each VIX tercile and trend state of section 9 [LEARNED §4 lesson 14].

### 8.8 Checks for section 8

- **s8_expected_max_sr** (SEED+80): (8.1) against exact sampling, relative error at most 0.019 (tol 0.05).
- **s8_lo_and_nw** (SEED+80): Lo SE ratio minus 1 = 0.003 (tol 0.08); Newey-West(10) / true SD 0.946 (tol 0.85-1.10).
- **s8_pbo** (SEED+80): 0.420 on noise (tol 0.3-0.7); 0.000 with an edge (tol < 0.1).
- **s8_spa_size** (SEED+80): 0.128 at nominal 0.10 (tol 0.10 +- 0.065).
- **s8_power_formula** (SEED+80): 0.801 and 0.809 (tol 0.75-0.85).
- **s8_rule_power_mc** (SEED+81, SEED+82; 4,000,000 synthetic days each): (8.3) against simulation for the VIX map
  and the trend map against fixed 2x on the S&P 500 states: excess +2.80% (SE 0.13%) vs +2.66%, +1.92% (SE 0.11%) vs
  +1.91%; TE 15.74% vs 15.74%, 13.94% vs 13.95% (tol 4 SE + 0.3% a year; TE within 2%).

### 8.9 Sources for section 8 (all read 2026-12-18)

- D. H. Bailey and M. Lopez de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
  Overfitting and Non-Normality", https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf. Supports (8.1), (8.2)
  and the quote in 8.2.
- D. H. Bailey, J. M. Borwein, M. Lopez de Prado and Q. J. Zhu, "The Probability of Backtest Overfitting" (revised
  February 2015), https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf. Supports the PBO framework and CSCV
  ("We propose a general framework to assess the probability of backtest overfitting (PBO)").
- H. White, "A Reality Check for Data Snooping", Econometrica 68(5), 1097-1126, 2000,
  https://www.econometricsociety.org/publications/econometrica/2000/09/01/reality-check-data-snooping. Supports the
  quoted null hypothesis and "Data snooping occurs when a given set of data is used more than once for purposes of
  inference or model selection".
- P. R. Hansen, "A Test for Superior Predictive Ability", Journal of Business and Economic Statistics 23, 365-380,
  2005: bibliographic record only (https://ideas.repec.org/a/bes/jnlbes/v23y2005p365-380.html, no abstract; the
  publisher refused the fetch). The SPA_c description is from `src/fearsignal/spa.py`.
- A. W. Lo, "The Statistics of Sharpe Ratios", Financial Analysts Journal 58(4), 36-52, 2002,
  https://ideas.repec.org/a/taf/ufajxx/v58y2002i4p36-52.html. Supports the two quotes in 8.2.
- W. K. Newey and K. D. West, "A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent
  Covariance Matrix", Econometrica 55(3), 703-708, 1987, https://ideas.repec.org/a/ecm/emetrp/v55y1987i3p703-08.html.
  Supports "positive semi-definite by construction".

## 9. Regime definitions, fixed in advance

### 9.1 Definitions and DEV cut points

In every definition the state is read at the close of session t - 1 and decides session t. The cut points come
from DEV only and are never re-estimated on HOLDOUT or LIVE. Files: `theory_letf_s9_regimes.json`,
`theory_letf_s9_rv_trend_cuts.csv`.

**Implied-volatility levels** (FRED closes; the VIX matches Yahoo's ^VIX with a median absolute difference of
0.0000 on DEV, check s9_vix_sources_agree):

| Series | DEV span | Sessions | Low / high tercile cut | Other facts |
|---|---|---|---|---|
| VIX | 1990-01-02..2018-12-31 | 7,305 | **14.79 / 20.74** | median 17.4; above 20 on 37.0% of sessions, above 30 on 8.0% |
| VXN (for Nasdaq-100 vehicles) | 2001-02-02..2018-12-31 | 4,504 | **17.37 / 24.94** | |
| VIX / VIX3M | 2007-12-04..2018-12-31 | 2,788 | state "inverted" = ratio above 1 | above 1 on 12.4% of sessions; median 0.896; 90th percentile 1.012 |

How often the VIX state changes on DEV (`theory_letf_s9_regimes.json`, `exposure_turnover`; a property of the state,
used for the trading-cost arithmetic of section 8.6):

- the tercile state changed 23.3 times a year (mean spell 10.8 sessions);
- entering or leaving the top tercile alone: 11.8 times a year (21.4 sessions);
- with hysteresis (enter "high" when the VIX closes above 20.74, leave it when it closes below the DEV median 17.4):
  2.9 times a year (87 sessions), with 43.8% of DEV sessions in the high state. The S&P 500's next-session volatility
  was 10.7% in the calm state and 23.7% in the high state.

**Realized volatility and trend.** RV21 is the standard deviation of the last 21 daily log returns of the price
index, times sqrt(252). The trend state is "the close is above its 200-session simple average".

| Index | First DEV date | RV21 low / high tercile cut | RV21 median | Share of sessions above the 200-day average | Trend switches a year | Mean spell (sessions) |
|---|---|---|---|---|---|---|
| S&P 500 | 1986-01-02 | **10.70% / 15.95%** | 13.10% | 0.753 | 6.6 | 38 |
| Nasdaq-100 | 1986-01-02 | **15.03% / 22.60%** | 18.20% | 0.741 | 7.6 | 33 |
| Semiconductors (SOX) | 1994-06-03 | **23.26% / 36.86%** | 29.37% | 0.610 | 7.3 | 34 |
| Russell 2000 | 1987-10-09 | **11.98% / 18.41%** | 14.73% | 0.703 | 7.6 | 33 |

**Rates.** The 3-month T-bill (FRED DTB3, converted to a continuously compounded rate), 1986-2018:

- terciles 1.34% and 5.03%; mean 3.27%;
- fixed bands, recommended because they map to the financing cost (L - 1) r of section 2.6:
  - below 1%: 29.3% of DEV sessions;
  - 1% to 3%: 16.7%;
  - 3% or more: 54.1%.
- 2026-like rates (about 4-5%) fall in the top band, where DEV has more than half of its sessions.

### 9.2 Why these and not others

- **Terciles, not finer cuts.** The episode counts of 8.4 are small; splitting 24 "VIX above 30" episodes further
  would leave cells of a handful.
- **The 200-session average** is the rule the levered study's T05 used [LEARNED §1.9] and the one in the
  practitioner summary of Gayed and Bilello (section 5.8). The state is computed on the index, not on the fund
  (section 5.5).
- **VXN for Nasdaq-100 and semiconductor vehicles** where it exists (from 2001), and the VIX otherwise. The
  term-structure state exists only from December 2007, so any rule that needs it has 11 DEV years, which can detect
  only large effects (section 8.3).
- **Fixed rate bands rather than terciles.** The carry argument of section 2 depends on the level of r, not on its
  rank.

### 9.3 How the regimes enter the pre-registration

- Report every candidate by VIX tercile and by trend state, with the number of sessions and independent episodes in
  each cell. A claimed effect must have its sign in each cell, or be registered as specific to one state before the
  read [LEARNED §4 lesson 14].
- A state-specific rule (for example, "act only in the top VIX tercile") names its state and cut point here. The
  hysteresis state (enter above 20.74, leave below 17.4) is defined here for the same reason: its exit level was
  set from the VIX distribution, before any return was computed, and it counts as a trial.
  Choosing the state after seeing results is a new trial that counts in K.
- The HOLDOUT may hold a different share of each state. The cut points stay fixed, and the share of HOLDOUT
  sessions in each state is reported beside the result.

### 9.4 Checks and data for section 9

- **s9_vix_sources_agree** (data): median |FRED VIXCLS - Yahoo ^VIX| on DEV 0.0000 (tol 0.05).
- Data: FRED VIXCLS, VXNCLS, VXVCLS and DTB3 (the research/edge download, read only); Yahoo price-index closes in
  `data/raw/theory_letf/yahoo_dev` (DEV rows only). Section 9 cites no literature.

## 10. Sources not read, files and tests

### 10.1 Sources that could not be fetched or were not read

None of these is cited for any claim beyond what is stated next to it.

- **Cheng and Madhavan (2009)**, the original derivation of the rebalancing formula: SSRN returned 403, the JOIM page
  and PDF 404, and a saved copy was a 429 error page. It is cited only through what Avellaneda and Zhang (section
  1.7) and Tuzun (section 7.6) say about it.
- **Liu, Tang and Zhou (2019)** on volatility-managed portfolios: blocked. Not cited.
- **Faber (2007)**: the PDF returned a loading screen. Not cited.
- **Gayed and Bilello (2016), "Leverage for the Long Run"**: the paper itself was not read; its numbers come from a
  practitioner summary (CXO Advisory, section 5.8), labeled as such.
- **Politis and Romano (1994)**, the stationary bootstrap: the page returned 404. The method is used as implemented
  in `src/fearsignal/spa.py`.
- **Hansen (2005)**, the SPA test: bibliographic record only (no abstract; the publisher refused the fetch). The
  description of SPA_c is from `spa.py`.
- **MacLean, Thorp and Ziemba (2010)**: bibliographic record only. Formula (3.4) is derived here.
- **Grossman and Stiglitz (1980)**: bibliographic record only; only its title is quoted.
- **McLean and Pontiff (2016)**: the journal and RePEc pages had no abstract and Wiley refused the fetch; its numbers
  come from the CFA Institute digest (a secondary source).
- **Moreira and Muir (2017)**: the Journal of Finance record had no abstract; the NBER working-paper abstract was
  read and is the source cited.
- **Roll (1983), Grinblatt and Moskowitz (2004)** (tax-loss selling and January) and **Lakonishok and Smidt (1988)**
  (turn of the month; 404 and a bot wall): not read. The tax-loss row of the player table is labeled as the textbook
  account.
- **Holm (1979), Benjamini and Hochberg (1995)**: not fetched; the procedures are standard and are stated, not quoted.
- **Wald (1944)**: not fetched; the statement of Wald's equation is from Wikipedia.
- **Bertram (2010), Lipton and Lopez de Prado (2020), Leung and Li (2015)**: abstracts only. The OU formulas of
  section 4.3 are derived and checked here.
- **The full texts of Harvey, Mazzoleni and Melone (2025), Etula et al. (2020), Barbon et al. (2022), Shum et al.
  (2016), Ivanov and Lenkey (2014), McConnell and Xu (2008), Kurov et al. (2021) and Greenwood and Sammon (2022)**:
  only abstract pages were read. In particular the exact trigger of the month-end rebalancing pattern (which day,
  which stock-bond gap, which threshold) is unknown here.
- **Any source showing that index autocorrelation changes sign with the regime** (the task asked for one): none was
  found and read, so the claim is not made.
- **Retail leveraged-fund flows**: Morningstar and etf.com articles returned 403. The only source read is Nair
  (2024), an undergraduate thesis, labeled as such.
- **The size of volatility-control and risk-parity funds**: no estimate was read; the player table says so.
- **The FOMC meeting calendar** (needed for any pre-FOMC test), **the exchange's circuit-breaker rules** (relevant to
  -1/L days) and **a 2015 Federal Reserve note on leveraged ETFs** (404): not fetched.

Sources read: 44 (listed in sections 1.7, 2.11, 3.9, 4.7, 5.8, 6.4, 7.6 and 8.9; every one read on 2026-12-18). Of
these, ten were read in full or at length: Avellaneda-Zhang, Thorp, Fernholz-Karatzas, Broadie-Glasserman-Kou,
Harvey et al. (2018), Tuzun, Lucca-Moench, the two Bailey-Lopez de Prado papers and Nair. Two more were BIS web
pages (remarks and a review article), and five were practitioner or encyclopedia pages (CXO Advisory, StockCharts and
three Wikipedia pages: Wald's equation and the two index member lists). The other 27 were abstract or summary pages
(one of them the CFA Institute's digest of McLean and Pontiff), and each is cited only for what that page says. The
cited URLs number 51: four sources have two URLs each, and three URLs are bibliographic records with no abstract
(Hansen, MacLean-Thorp-Ziemba, Grossman-Stiglitz), which are not counted as read.

### 10.2 Files, checks and tests

- Code: `research/fy/code/theory_letf.py` (sections `s1`-`s9`, `all`, `download`, `fetch_flows`).
- Tests: `research/fy/code/tests/test_theory_letf.py`, 52 tests (3 added in the verification), synthetic inputs
  only.
- Results: 53 files `research/fy/results/theory_letf_*`; the 36 checks are in `theory_letf_checks.json`. The numbers
  quoted in the implications below are in `theory_letf_s8_registration.json`, `theory_letf_s8_noninferiority.csv`,
  `theory_letf_s8_rule_power.csv`, `theory_letf_s8_literature_power.csv`, `theory_letf_s9_turnover_cost.csv` and
  `theory_letf_s9_regimes.json`.

## Implications for the pre-registration

**How the list is ranked.** By how likely the claimed benefit is to hold up on a locked read. First come results
that follow from arithmetic: they need monitoring, not discovery. Next come timing rules whose mechanism can be
measured and which keep some power after costs. Then rules resting on a published effect that may have decayed.
Last come rules our windows cannot confirm.

**Three kinds of test** follow from section 8:

- **Structural rules** (vehicle, size, spray) are adopted on arithmetic. They are registered with tracking checks,
  not with a test of superiority, because no window could measure their gains (0.4% a year against carry standard
  errors of 0.8-4.1%).
- **Always-on exposure maps** cannot be shown superior on our windows (against fixed exposure 1 the t is at most
  1.0 even with DEV and HOLDOUT pooled; section 8.6). They are registered as non-inferiority tests against fixed
  exposure 1 with a margin, plus a test of their mechanism (the variance by state, which can be measured).
- **Calendar and episodic rules** must show superiority (t of at least 2 after the selection correction) on data
  outside the publishing paper's sample, with an episode-clustered standard error.

All exposures below are on S&P 500 index funds unless stated. Money is per $10,000 staked, so 1% a year is $100.

### A. Ranked list of what to register

**1. V1. Vehicle: index funds only; exposure above 1 held as a 1x + 3x mix.**

- *Rule.* Exposure e on an index is held as weight e in its 1x fund and 1 - e in T-bills when e <= 1. When
  1 < e <= 3 it is held as weight (e - 1)/2 in the 3x fund and (3 - e)/2 in the 1x fund. Weights are reset at the
  close of each month's last session and whenever e changes. Not allowed:
  - a 2x fund where 1x and 3x funds exist on the same index;
  - a leveraged fund diluted with T-bills to exposure 1 or less;
  - a 2x single-stock fund as a holding.

  On DEV dates before a fund was listed, use the synthetic fund F = rf + L(R - rf) - c(L)/252 on the total-return
  index, with c = 0.09% a year for 1x and 1.90% for 3x (s 0.5%, ER 0.9%).
- *Mechanism.* Identity (2.5): fees are charged per dollar of fund, not per unit of exposure, so the 50/50 mix is the
  2x fund plus half the expense-ratio gap.
- *Effect.* +0.405% a year ($40.50) against a 2x fund at e = 2 (simulated +0.404% with monthly resets, check 9).
  This is the cost model's number (ER 0.9% for every leveraged fund, 0.09% for the 1x fund, one spread); the real
  gap depends on each fund pair's expense ratios and swap financing and must be measured from their tracking
  (section 2.8), not assumed. A 2x fund at weight 0.5 trails the 1x fund by 0.61% a year (section 2.7). A 2x
  single-stock fund out-grows its stock only if the stock's arithmetic drift exceeds C + 1.5 sigma^2, with C the
  measured carry of 12.8% a year [LEARNED §1.9]: 47.2% a year for the median AI stock (DEV volatility 47.9%) and
  17.7% for a 39-name basket of such funds (basket volatility 18.0%).
- *Power.* Nothing to detect.
- *Registered check.* For each fund used, report slope/L, R^2, RMS daily error and implied carry on HOLDOUT as in
  section 2.8. Flag a fund whose slope/L leaves [0.9, 1.1] or whose R^2 falls below 0.95.

**2. V2. Size: on the broad indices, about 1x unless the state says otherwise; never above 2 x Kelly in any state.**

- *Rule.* For any registered rule, the exposure in each state is at most twice the state's Kelly exposure of (2.3)
  at a premium prior of 5% a year (p/sigma_s^2 when that is at most 1, (p - s)/sigma_s^2 when that is at least 1).
  A constant exposure on an index is at most its shrunk Kelly exposure c* L*. This cap is a heuristic: (3.4) is the
  optimal shrinkage of a premium estimated from n years of data, and here it is applied as if the 5% prior were
  such an estimate from DEV-length data (t = p sqrt(n)/sigma). At the 5% prior these are:

  | Index | Constant exposure (shrunk Kelly) |
  |---|---|
  | S&P 500 | 0.99 |
  | Dow | 1.11 |
  | Russell 2000 | 0.70 |
  | Nasdaq-100 | 0.39 |
  | Semiconductors | 0.11 |
- *Mechanism.* Growth over cash is c(2 - c) times the Kelly growth (2.3), so it is zero at twice Kelly and negative
  beyond. A premium estimated from 33 years has a standard error of about 3% a year, hence the shrinkage (3.4). At
  a fixed fraction c of the cost-free Kelly exposure, the chance of ever falling to half of a peak, relative to
  cash, is 0.5^(2/c - 1) (3.5).
- *Effect.* At 2.5 x Kelly growth was -7.0% a year in the simulation (check 16). A 2x S&P 500 fund held alone is
  1.45 x Kelly at the 5% prior. Its chance of ever halving from a peak is 0.80 relative to cash with the spread and
  expense ratio (0.73 with the spread alone) and 0.58 in nominal dollars at r = 3%; the first version's 0.77 mixed
  two Kelly conventions (section 3.5). A 3x fund is 2.18 x Kelly: relative to cash it halves with certainty, and in
  nominal dollars at r = 3% the chance is 0.94. In the top VIX tercile the Nasdaq-100's volatility was 38.7%, so
  even its 1x fund grows 2.6% a year less than cash at the 5% prior.
- *Power.* A constraint, not a test.
- *Registered reporting.* Maximum drawdown and the realized fraction of Kelly on DEV and HOLDOUT, beside every
  result.

**3. V3. Spray: one basket, one leverage, reset monthly.**

- *Rule.* When the bet spans several indices or sectors, hold one equal-weight basket of the per-index mixes at a
  common exposure e. Reset it to equal weights monthly. Choose e from the basket's volatility, (p - s)/sigma_p^2,
  not from the members'. Do not count the Nasdaq-100, semiconductor and technology funds as diversifying each other.
  Staging entries is not part of the rule (see the list in B).
- *Mechanism.* Identity (3.1): a daily-reset basket of L-funds is the L-fund of the basket. Its drag is
  L^2 sigma_p^2/2, so it beats the weighted average of its members by L^2 gamma*.
- *Effect.* Against the members held alone (DEV correlations):
  - four broad indices: +1.5% a year at 2x and +3.4% at 3x;
  - nine sector funds: +3.9% and +8.8%.

  Monthly resets keep the whole term (1.006 of it in the simulation). The gain is against the members' average, not
  against the S&P 500 fund alone. On the same dates (section 3.3, corrected in the verification) the broad-index
  basket was more volatile than the S&P 500 (19.3% against 17.75%, 1992-2018), so at 3x its quadratic term is 2.6
  points a year larger than the S&P 500 fund's. The nine-sector basket was less volatile (18.0% against 19.1%,
  1998-12 to 2018): 1.8 points smaller at 3x and 0.8 at 2x at an equal premium. (The first version compared the
  sector basket with the S&P 500's 1986-2018 volatility of 18.1% and called the two equal.) Whether the sector basket
  earns the index's premium is an assumption. The Nasdaq-100, semiconductor and technology funds correlate at
  0.85-0.96.
- *Power.* Nothing to detect.
- *Registered check.* The basket identity's tracking, and gamma* by VIX state on HOLDOUT. Correlations that rise in
  sell-offs would shrink gamma* exactly when the drag is largest; that was not measured here.

**4. F-VOL. A VIX state map with hysteresis (the primary timing candidate).**

- *Rule.* At each close t, the state is "high" if the VIX closes above 20.74. Once high, it stays high until the VIX
  closes below 17.4 (the DEV median). Otherwise the state is "calm". Exposure for session t + 1 is:
  - 2 when calm (50% S&P 500 1x fund, 50% 3x fund);
  - 1 when high (the 1x fund).

  Trades happen at the close when the state changes. Two variants belong to the same family and count in K: the
  2 / 2 / 1 and 3 / 2 / 1 maps by VIX tercile (cut points 14.79 and 20.74). No leveraged map is registered for the
  Nasdaq-100 or semiconductors: every such map loses to 1x at the 5% prior (section 8.6).
- *Mechanism.* Volatility clusters. On DEV the S&P 500's next-session volatility was 23.7% in the high state and
  10.7% in the calm state, so the extra drag of leverage, (e^2 - 1) sigma^2/2, is cut where it is large. At the 5%
  prior, 2x in the calm state is about half Kelly (Kelly 3.96) and 1x in the high state about full Kelly (0.89). The
  rule gains if the premium does not rise in proportion to the variance (Moreira and Muir). It fails if it does:
  Cederburg et al. found no systematic out-of-sample gain across 103 strategies, and Bongaerts et al. found that
  conventional targeting fails in global equities while acting "only in the extremes" helps.
- *Effect* (at the 5% prior with the same premium in both states):
  - +1.34% a year against fixed exposure 1, with TE 8.0%;
  - +1.13% net of the repo's trading costs (2.9 exposure changes a year);
  - +1.30% at the low-cost case.

  For comparison: in the GARCH simulation, volatility targeting at 2x added 0.87% a year over its control; Harvey et
  al.'s volatility scaling of US equities is about 1.6% a year at 1x. Without hysteresis the tercile maps lose most
  of their gain to trading: 3 / 2 / 1 keeps +0.37% of +2.11%, and 2 / 2 / 1 keeps +0.53% of +1.41%.
- *Power.* Against fixed exposure 1, t would be 0.90 on DEV (29 years with the VIX), 0.47 on HOLDOUT and 1.02
  pooled; t = 2 needs 142 years. Non-inferiority at a 2% margin on DEV and HOLDOUT pooled passes with probability
  0.77 if the net excess is true, 0.45 if it is zero, and 0.05 if the rule truly costs 2% a year.
- *Registered test.* All of the following:
  - (i) primary: non-inferiority against the 1x fund on DEV and HOLDOUT pooled, margin 2% a year, one-sided 5%, on
    the Newey-West standard error of the mean daily log difference. A pass shows that the rule costs less than the
    margin, not that it gains: a rule with no gain passes with probability 0.45 (added in the verification);
  - (ii) the HOLDOUT estimate is not below the DEV estimate by more than 2 HOLDOUT standard errors;
  - (iii) mechanism: next-session realized volatility in the high state is at least 1.5 times that in the calm state
    on HOLDOUT (DEV: 2.2);
  - (iv) report the excess in each VIX tercile and trend state, the premium by state with its standard error, and
    the maximum drawdown;
  - (v) report 2022-26 separately as semi-clean;
  - (vi) signal timing (added in the verification): SPX options, the VIX's inputs, trade until 4:15 p.m. ET (Cboe SPX
    product specifications, "Regular Hours 9:30 a.m. to 4:15 p.m. (ET)", read 2026-12-18), so a daily VIX close can
    reflect prices after the 4:00 p.m. equity close at which the funds trade. A rule that trades at the close of t on
    the VIX close of t uses information the trade could not see. With daily data the implementable version is a
    one-session delay (the VIX close of t - 1 sets the exposure traded at the close of t); register that as primary
    and the same-close version as a sensitivity, or register a VIX read before 4:00 p.m. if intraday data are
    obtained. With 2.9 state changes a year the delay touches few sessions, but its effect must be measured, not
    assumed.

**5. F-TOM. Turn of the month.**

- *Rule.* Exposure 1 (the 1x fund) outside the window. Exposure 2 (the 50/50 mix) from the close of each month's
  second-to-last session to the close of the next month's third session, which spans the last session and the first
  three. Variant: exposure 3.
- *Mechanism.* Unsettled. McConnell and Xu found no higher volume or fund flows at the turn. Etula et al. tie
  month-end price pressure to institutional cash needs, a forced flow (section 7.4).
- *Effect.* Published at 0.15% a day in the window (1926-2005), which is 7.2% a year at 1x. Expect 42% of that
  after publication (section 7.5). The 0.15% is a raw market return, so the added exposure must first pay the
  T-bill rate (0.57% a year for 1 -> 2 at r = 3%). Net of that financing, the extra drag, fund cost and switching
  (section 8.5, corrected in the verification), the 1 -> 2 rule loses 0.45% a year at 42% of the size and the
  repo's costs, makes +0.99% at the low-cost case, and +3.72% (repo costs) or +5.16% (low cost) at the published
  size. (The first version omitted the financing and gave +0.12%, +1.56% and +4.29%.)
- *Power.* The per-episode Sharpe ratio is 0.263 at the published size and 0.111 at 42%. On the clean months (DEV
  after the paper, 2006-2018, plus HOLDOUT: 251 months), t would be 4.17 at the published size and 1.75 at 42%.
  These are for the registered comparison of the window with the days outside it at the same exposure, where the
  T-bill rate cancels. The rule's own excess over the 1x fund before drag and costs has Sharpe ratios 0.243 and
  0.090 (t 3.84 and 1.42 on the same months).
- *Registered test.* Superiority of the window's excess, measured against the same exposure outside the window,
  with a t clustered by month of at least 2 after the selection correction, on the clean months only. Months before
  2006 are reported but lie inside the paper's sample. Estimate it jointly with F-REB, because the windows overlap.
  The rule is worth trading only if the registered cost of index funds is near the low-cost case. That cost must be
  measured, not assumed.

**6. F-TREND. A 200-day map, 2 above and 1 below.**

- *Rule.* Exposure 2 (the mix) for session t + 1 if the S&P 500 index (not the fund) closed above its 200-session
  average at t; otherwise exposure 1.
- *Mechanism.* A drag filter. On DEV the next-session volatility was 13.3% above the average and 28.1% below it, so
  a 3x fund's drag was 5.3% a year above and 23.6% below. Momentum helps it if present (Moskowitz, Ooi and Pedersen).
  The risks are:
  - rebounds missed while out (Daniel and Moskowitz);
  - whipsaw (6.6 switches a year on DEV);
  - crashes that start above the average (1987-10-19).
- *Effect.* +1.10% a year against fixed exposure 1 (TE 11.5%); +0.60% net of the repo's costs; +1.00% at the
  low-cost case.
- *Power.* t would be 0.55 on DEV and 0.27 on HOLDOUT; t = 2 needs 438 years. Non-inferiority at a 2% margin
  passes with probability 0.42 if the net excess is true and 0.30 if it is zero.
- *Registered test.* As for F-VOL, in the same family (SPA_c across the family). It ranks below F-VOL on every count:
  less excess per unit of TE (0.05 net against 0.14), and more turnover. The "cash below" version is dominated.

**7. F-REB. Month-end rebalancing pressure (register only after reading the full paper).**

- *Rule.* Move the 1x fund to T-bills for the session after a month-end at which stocks have run ahead of bonds by
  more than the paper's threshold. Measure the month-to-date stock-minus-bond return from S&P 500 closes and a bond
  return built from 10-year yields. The day, the gap and the threshold must come from the full paper, which was not
  read.
- *Mechanism.* Calendar and threshold rebalancers sell equities after they outperform. Harvey, Mazzoleni and Melone
  report equity returns 17 bp lower over the next day, and front-running of these trades.
- *Effect.* 0.17% per qualifying month-end; 1.0% a year if 6 month-ends a year qualify (an assumption). The 17 bp
  is a shortfall against the normal next-day return, so moving to T-bills also gives up the normal next-day premium
  (0.02% at the 5% prior). Net of that and a round trip in the 1x fund: +0.30% a year at the published size and the
  repo's costs (+0.78% at the low-cost case), -0.29% at 42% of the size (+0.19% at low cost). (The first version
  omitted the premium and gave +0.42% and -0.17%.)
- *Power.* Per-episode Sharpe ratio 0.149, so t = 2 needs 180 qualifying month-ends. t would be 2.10 on DEV at the
  published size and 0.88 at 42%; on HOLDOUT, 1.03 and 0.43. That is the next day against a normal day; the rule's
  own gain over the 1x fund (before costs) has Sharpe ratio 0.132 at the published size, t 1.86 on DEV. The
  abstract does not give the paper's sample, so how much of DEV lies outside it is unknown.
- *Status.* Low priority: it can be seen only at full size, only on DEV, and nets little after costs.

**8. F-FEAR. Add exposure after index-level stress (episodic).**

- *Rule.* Trigger at the close of a session in which the S&P 500 fell 3% or more. Variant: the VIX closes above 30
  for the first time in 20 sessions. At that close raise exposure from 1 to 2 (the mix), hold 5 sessions, and exit
  at the close of the fifth: a time exit, with no target and no stop. Triggers more than 20 sessions apart are
  separate episodes.
- *Mechanism.* Liquidity provision to forced sellers at the close (section 7). Leveraged funds sell
  L(L - 1)|R|A, which across 19 large funds is 5.2% of their assets per 1% fall, (7.2). In February 2018 CTAs and
  other momentum traders, volatility ETPs and, "seemingly to a lesser extent", risk-parity strategies also sold
  (BIS); volatility-control funds are expected to sell after volatility rises, but no source read here documents or
  sizes their selling (corrected in the verification: the first version cited BIS for them). By (7.1) and Nagel,
  the provider is paid more when the VIX is high.
- *Effect.* Unknown at index level, since no index autocorrelation was computed here. The repo's priors are weak:
  market-wide dips were beta (QQQ-hedged t -0.11), and the Kelly-sized dip rule T10 lost on HOLDOUT [LEARNED §3.4,
  §4 lesson 8]. Hurdle per episode at the top-tercile volatility (25.8%):
  - 0.20% of extra drag, 0.02% of fund cost and 0.15% of switching: 0.37% in all at the repo's costs;
  - that is 0.10 of the 5-session standard deviation (3.6%), and 0.07 at the low-cost case;
  - the hurdle is on the index's 5-session return over T-bills (the added exposure earns R - rf). On the raw index
    return it is 0.43% (0.12 SD) at the repo's costs and 0.31% (0.08 SD) at the low-cost case, at r = 3%.
- *Power.* DEV has 37 independent "down 3%" episodes (it can detect a per-episode Sharpe ratio of 0.33 or more) and
  24 "VIX above 30" episodes (0.41 or more). HOLDOUT has about 9 and 6.5 (0.67 and 0.78; section 8.4). An AR(1)
  reversal of -0.08 would give a per-episode Sharpe ratio of about 0.17, which needs about 140 episodes.
- *Registered test.* An episode-clustered t of at least 2 on DEV with at least 12 episodes [LEARNED §4 lesson 12].
  Report the result without its most influential episode and its sign in each trend state. HOLDOUT is a sign check
  only.

**9. y. A take-profit, only inside F-FEAR.**

- *Rule.* Within an F-FEAR episode, remove the added exposure at the first close at which the S&P 500 is 2.5% above
  the entry close (about +5% on a 2x holding, section 4.4); otherwise remove it at the 5-session time exit. Compare
  it with a time-matched control that permutes the same holding times across episodes. No stop.
- *Mechanism.* A take-profit adds growth only if returns after the entry mean-revert. Under i.i.d. returns it
  changes only the time in the market (Wald, (4.1), check 19).
- *Effect.* Synthetic only. In the OU-level model at 3x, a +10% target adds 4.24% a year over its control; under
  momentum it loses 1.04%; under GBM it adds nothing. On single names 0 of 23 exit rules beat their controls
  [LEARNED §0 item 2].
- *Power.* It has F-FEAR's episode count at most.
- *Registered test.* The rule minus the time-matched control, episode-clustered, with t of at least 2. Register it
  only together with F-FEAR.

### B. Ideas the math says cannot work

- **A take-profit or a stop on its own, when returns are i.i.d.** (a martingale plus drift). By Wald's identity (4.1)
  it only changes the time in the market; the simulations give |z| at most 1.87 against the time-matched control
  (check 19). This matches [LEARNED §0 item 2, §4 lesson 1].
- **Any timing rule, when returns are i.i.d.** By Jensen (5.1), no weight path beats the best constant weight
  (check 25).
- **Exposure above 2 x Kelly.** Growth is below cash there; with costs the loss starts earlier, because at 2 L* the
  growth is r + s - ER < r (3.6). At the DEV volatility a 3x fund beats cash only if the premium exceeds 5.5% (S&P
  500), 11.0% (Nasdaq-100) or 22.1% (semiconductors). A 2x fund on the median AI stock needs 23.7%.
- **A 2x single-stock fund as a growth holding.** It out-grows its stock only if the stock's drift exceeds 47.2% a
  year at the median volatility. A basket of such funds needs 17.7%, and spraying across them does not remove the
  12.8% carry.
- **A 2x fund where a 1x + 3x mix is available** (0.405% a year worse, identity (2.5)), and **any leveraged fund
  diluted with cash to exposure 1 or less** (2.7). "Pumping" a 2x fund against cash pays half the carry [LEARNED
  §1.9, T08].
- **Inverse funds as long-run holdings when the premium is positive.** g_{-L} - r = -L p - L^2 sigma^2/2 - L s - ER
  < 0: they pay the variance drag and the premium.
- **Take-profits under momentum** (-1.04% a year at 3x) and **stops under mean reversion** (-4.21% at 3x in the
  OU-level model; on single names stops were hit 30.1% of the time against 49.7% under a martingale [LEARNED §1.9]).
- **Stops as a floor.** A stop monitored at the close gaps. In the jump model the realized exit of a -10% stop on a
  3x fund had a 5th percentile of -29.6%; by the identity a 3x S&P 500 fund falls about 61.5% on a 20.5% index fall
  such as 1987-10-19's, in one session. On single names, slippage through stops was 3.7-16.3% [LEARNED §1.9].
- **Leverage raising a t statistic.** It multiplies the effect and its noise alike, so the per-episode Sharpe ratio
  and the episodes needed are unchanged (section 8.4).
- **Staging entries as a source of growth when returns are i.i.d.** A ramp beats an immediate entry only when the
  full position is overbet (e > 1.5 p/sigma^2, check 17). The fix is to size correctly.
- **A never-rebalanced basket as "diversification".** It drifts to its fastest-growing member and loses the
  L^2 gamma* term (section 3.2).
- **Diversifying across the Nasdaq-100, semiconductor and technology funds.** Their correlations are 0.85-0.96, and
  a 3x basket of the three still pays a quadratic term L^2 sigma_p^2/2 of 38.9% a year (25.9% relative to three
  times the basket's log return).
- **Leveraged exposure on semiconductors in any state, at the 5% premium prior.** Kelly is below 1 in every VIX
  tercile (0.88 in the calm tercile). Unlike the rest of this list this rests on an assumption: a calm-tercile
  premium above about 6.2% (sigma_s^2 + s at the calm tercile's volatility of about 23.8%) would put Kelly above 1
  there.
- **Detecting an always-on timing gain of 2-3% a year on HOLDOUT alone.** At TE 10% the smallest detectable excess
  is 7.1% a year (section 8.3).

### C. Ideas the evidence makes unlikely, or that our data cannot test

- **The pre-FOMC drift.** Its follow-up says it "essentially disappeared after 2015", and the FOMC calendar was not
  fetched.
- **Trading ahead of the leveraged funds' closing flow.** This needs intraday data, and the funds' end-of-day effects
  "decreased over time" (Barbon et al.).
- **The index-addition effect.** It fell to 0.8% in the past decade and acts on single names, not on index funds.
- **Dip buying as a stock-picking edge.** It was clustered beta [LEARNED §4 lesson 8].
- **The 200-day rule at 1x with cash below the average** (the plain "buy or no buy" F). On the S&P 500 it costs
  0.24% a year at the 5% prior. On the Nasdaq-100 and semiconductors it is a bet that the premium below the average
  is low (+0.57% and +2.45% at the prior); t = 2 would take 4,574 and 581 years.
- **Tax-loss selling and January at index level.** The sources were not read, and the only daily-data proxy (the
  Russell 2000 against the S&P 500 at year-end) is crude.
- **Deleveraging by volatility-control and risk-parity funds.** No size is measurable here, and the effect cannot be
  separated from the volatility premium.

### D. Registration checklist

- **Count every map, variant and trigger above as a trial.**
  - The timing family above has K of about 10: F-VOL and its two variants (3), F-TOM and its variant (2), F-TREND
    (1), F-REB (1), F-FEAR and its variant (2), and y (1).
  - The expected best null Sharpe ratio is about 0.27 a year on DEV at K = 10 (8.1).
  - Use the calibrated SPA_c (B, R >= 999) across each family against the 1x fund, and the DSR at the registered K.
    At B = R = 99 the calibrated test rejected 0 of 100 null samples at a nominal 10% (conservative); its size and
    power at 999 were not checked, so the single-test power figures above are upper bounds (section 8.2).
  - Use PBO by CSCV with S = 16 for any family with more than one variant.
- **Costs.**
  - Register a cost per side for each fund, from measured quotes or a cited source.
  - The repo's 5 bp and 10 bp [LEARNED §3.6] were set for single-stock trading. At those costs the turnover of the
    tercile maps consumes most of their assumed gains, and the decayed calendar rules lose money once financing is
    charged (sections 8.5-8.6).
- **Data and states.**
  - Use synthetic funds on total-return indices before each fund's listing, under the cost model of the notation
    section. Report DEV tracking (section 2.8) beside every result.
  - Use the DEV cut points of section 9, fixed. Read signals at the close of t for session t + 1. A VIX close is
    set after the 4:00 p.m. equity close (SPX options trade to 4:15 p.m.), so VIX-based signals need a one-session
    delay, or a pre-close read, to be tradeable at the close (item 4, (vi)).
  - Report every result by VIX tercile and trend state, with sessions and independent episodes per cell [LEARNED §4
    lesson 14].
- **Windows.** HOLDOUT is read once, as a check of sign and size (section 8.7). Its 2022-26 part is reported
  separately as semi-clean. LIVE is forward only.

## Verification (2026-12-18)

An adversarial check of this brief by an agent that did not write it, run on 2026-12-18 between about 00:30 and
03:30 New York time. It re-derived the formulas, re-ran the simulations with its own code and seeds, recomputed the
DEV inputs, refetched every cited page and read the implications against the math. Errors were fixed in place in the
text, the code and the tests, and each fix is marked "corrected in the verification" where it appears. Nothing in
this section computes or reports the performance of a trading rule on real data.

**Verdict.** The core math holds: every numbered formula that was checked holds symbolically, the simulations
reproduce within their standard errors, the DEV cut points and episode counts reproduce, and each of the 51 cited
URLs contains what the brief quotes from it. Four errors changed conclusions and were fixed:

1. **Calendar arithmetic (section 8.5).** The turn-of-the-month rows did not charge the T-bill financing of the
   added exposure (McConnell and Xu's 0.15% a day is a raw market return, not a return over T-bills), and the
   month-end rows did not charge the normal next-day premium given up in T-bills (Harvey, Mazzoleni and Melone's
   17 bp is a shortfall against the normal next-day return). At 42% of the published size and the repo's costs the
   turn-of-the-month rule loses 0.45% a year (first version: +0.12%).
2. **Halving probabilities (section 3.5, V2).** The 0.77 chance that a 2x S&P 500 fund ever halves from a peak put a
   fraction of the spread-adjusted Kelly exposure into a law that holds for the cost-free one. Consistent values:
   0.80 relative to cash with the spread and expense ratio, 0.73 with the spread alone, 0.58 in nominal dollars at
   r = 3%.
3. **Spray against a single index fund (section 3.3, V3).** "There is no gain over a fund on a broad index"
   compared the sector basket's 1998-2018 volatility with the S&P 500's 1986-2018 volatility. On the same dates the
   nine-sector basket was less volatile than the S&P 500 (18.0% against 19.1%) and the four-index basket more
   volatile (19.3% against 17.75%).
4. **VIX timing (F-VOL).** A daily VIX close is set after the 4:00 p.m. equity close (SPX options trade until
   4:15 p.m.), so trading at the close of t on the VIX close of t uses information the trade could not see. A
   one-session delay is now the registered primary version.

Smaller corrections are listed in V.7. After the fixes all 36 module checks and all 206 tests pass (V.9).

### V.1 Method

- Symbolic algebra with sympy 1.14.0, installed in a separate environment made for this check
  (`/home/user/.venv-fy`); the production environments were not changed.
- Numerics in new code that does not import `theory_letf.py`, with seeds 424200+, 515100+ and 636300+ (the brief
  used 20261218+). Where possible by a different method: a Crank-Nicolson solution of the two-barrier PDE instead of
  the closed form, finite differences on the OU backward equations instead of the erfi formulas, and quadrature
  instead of the approximation for E[max].
- DEV inputs recomputed from the files on disk, on dates up to 2018-12-31 only, as descriptive statistics.
- Each of the 51 cited URLs refetched on 2026-12-18 with the user agent "research-script/1.0", converted to text and
  searched for every quoted phrase and number. One page (Kurov et al.) returned a 504 error and was read on a retry.
- The scratch scripts stay outside the repository. The durable checks are the three tests added to
  `test_theory_letf.py` (V.7).

### V.2 Formulas

| Formula | Check | Result |
|---|---|---|
| (1.1)-(1.2) identity and its expansion | sympy series; own MC | VERIFIED. Order-2 mean abs error 0.00220 at sigma <= 25% (brief 0.00190), order 4 2.2e-5, all cells 0.00294 |
| (1.3)-(1.4) carry; beat region RV* | algebra by hand | VERIFIED (fund beats L x the index iff L log(1 + X) - (L^2 - L) RV/2 - K > log(1 + L X)) |
| (2.1) growth g_L | sympy; exact daily lognormal growth | VERIFIED for L = 1, 2, 3, -1, -2 (continuous form within 0.00055 a year at sigma <= 25%). For -3x the gap is 0.0020 a year at sigma 25%; section 2.1 now says so |
| (2.2) break-even premiums | sympy, five pairs | VERIFIED (3x against cash on the S&P 500: 5.54%) |
| (2.3) Kelly; g(2L*) = r + s - ER; growth c(2 - c) | sympy | VERIFIED. L* = 1.3766 at the 5% prior; 2x and 3x are 1.453 and 2.179 x Kelly. The kink at L = 1 is now stated wherever L* is used |
| (2.4)-(2.5) weights and the cheapest fund mix | sympy (c(2) minus the mix's cost = (ER_lev - ER_1x)/2); own MC | VERIFIED. Daily 1x + 3x mix minus the 2x fund 0.0040502 a year (SE 2e-8); monthly 0.004040 (SE 0.00002) |
| (3.1)-(3.3) basket identity, gamma* | sympy; own MC | VERIFIED. Daily basket minus its weighted members 0.08083 (SE 0.00004) against L^2 gamma* 0.08044: the 0.5% higher-order gap that check 13 discloses |
| (3.4) shrunk Kelly | sympy (E[g], c* = t^2/(1 + t^2)); own MC | VERIFIED (max abs z 1.93). Its use as an exposure cap is a heuristic, now labeled as one |
| (3.5) drawdown law | sympy; own daily MC | VERIFIED for a fraction of the cost-free Kelly exposure, relative to cash. The first version's 0.77 applied it to a spread-adjusted fraction (Verdict item 2) |
| (3.6) staging threshold | sympy: ramp and immediate entry are equal at e = 3p/(2 sigma^2) | VERIFIED (2.29 at the S&P 500 inputs) |
| (4.1) Wald | own MC, 4 rule x L cells | VERIFIED (abs z <= 0.88). The 3x fund at sigma 25% loses 0.048% a session, -12.1% a year (first version -12.6%, from 0.05% x 252) |
| (4.2) and the OU exit odds and Bertram optimum of 4.2 | finite differences on the backward ODEs | VERIFIED. Cycle 33.954 sessions (formula 33.954); exit odds 0.6019 and time 4.221 (brief 0.602, 4.22); 0.7711 and 13.372 (csv 0.7711, 13.37); two more cycles match to 3 decimals |
| (4.3) take-profit map | sympy inversion; own function, 9 cells | VERIFIED; the -3x, sigma 25%, 252-session cell is -10.5% (first version -10.6%) |
| (4.4) two-barrier odds, BGK shift of 4.5 | sympy (limit nu -> 0 is d/(d + u); scale-function form); beta = -zeta(1/2)/sqrt(2 pi) = 0.5825972; Crank-Nicolson PDE; own daily MC | VERIFIED. Daily MC against the shifted PDE: z -0.13, +0.51, +1.79, +1.79 in four cells, with a small upward residual at 30% volatility as in check 22 |
| (5.1)-(5.2) no timing value under i.i.d. returns | own GBM, 3x, rule minus control | VERIFIED: volatility targeting -0.020% (z -0.74), 200-day rule -0.105% (z -0.49) |
| (6.1) AR(1) conditional sum | sympy (k = 5); own MC | VERIFIED: slope -0.0727 against -0.0741 (z about +0.9) |
| (7.1)-(7.2) provider's pay; closing flow | algebra (CARA holding q/N); sympy: L (L - 1) R A | VERIFIED |
| (8.1) E[max of K Sharpe ratios] | quadrature; own sampling | VERIFIED within the check's 5%: the approximation is 2.3% high at K = 10 (1.5746 against 1.5388), 0.9% at 100, 0.4% at 1000. "About 0.27 a year on DEV at K = 10" is 0.268 exactly. Sampled K = 10 over 10 years: 0.482 (SE 0.004) against 0.487 exact |
| (8.2) DSR | prose of the fetched paper | Inputs match (estimated SR, sample length, skewness, kurtosis, SR_0 from the trials); the PDF's formulas did not survive text extraction, so the formula itself was not compared |
| (5.3), (8.3)-(8.4) power, years needed, non-inferiority | own formulas and MC | VERIFIED. Hysteresis map +1.34% (TE 8.0%), t 0.91 / 0.47 / 1.02, 142 years; MC +1.38% (SE 0.06%); pass threshold +0.16%, P(pass) 0.77 / 0.45 / 0.05 |
| Calendar arithmetic of 8.5 | own arithmetic; a simulated fund (new test) | CORRECTED (Verdict item 1) |

### V.3 Monte Carlo standard errors

- All 36 module checks pass after the fixes (sections s8 and s9 rerun on 2026-12-18; the other sections' outputs are
  unchanged). The headline signs rest on large z values (OU-level take-profit and stop at 3x: about +38 and -37;
  take-profit under momentum at 3x: -7.6; the basket gain of check 13: 11). Some cells behind check 20's sign count
  are weak (the weakest, a 1x cell, has z 1.3), so that count is a sign pattern, not a cell-by-cell result. The null
  claims (Wald, Jensen) rest on abs z below 3.
- Two checks pass by a secondary clause or with a visible bias, and the brief now says so. Check 13 has z 11.2
  because the paired standard error is tiny (relative gap 0.5%). Check 22 passes on z but fails its own 0.006
  difference clause (0.0080), and all 18 of its cells at 30% volatility have the MC above the shifted value
  (z +1.3 to +3.3); the independent PDE gives smaller residuals (z up to +1.8).
- Check 33 (SPA size): 12.8% at a nominal 10% over 400 replications is 1.9 binomial standard errors above 10%, so it
  does not establish over-rejection. The calibrated version rejected 0 of 100 at B = R = 99 (conservative). Size
  and power at B, R >= 999 were not checked, so the single-test power figures of section 8 are upper bounds; the
  brief now says so.
- Exit simulations (section 4.3), re-run with independent OU-level, momentum and GBM models at 3x: take-profit +4.40%
  (z +23.5; brief +4.24%), stop -4.54% (brief -4.21%), take-profit under momentum -1.44% (z -6.6; brief -1.04%),
  every GBM cell abs z <= 1.6. Signs and sizes agree within about 1.6 combined standard errors. Target and stop
  together net about zero only at 3x (+0.05%, z 0.4); at 1x they add +0.43% (z 9.0) in the re-run and +0.35%
  (z 11.9) in the brief's table, so section 4.3 now limits "they cancel" to 3x.
- Rule power (check 35) and the independent MC agree with the formulas within 4 SE + 0.003.

### V.4 Power table and regime cut points

- DEV cut points recomputed from the on-disk VIX (FRED, 7,305 sessions, 1990-01-02..2018-12-31): terciles 14.79 and
  20.74, median 17.4. The hysteresis state changes 2.86 times a year; next-session S&P 500 volatility is 10.66% in
  the calm state and 23.67% in the high state (ratio 2.2). VXN terciles 17.37 and 24.94. The VIX/VIX3M,
  realized-volatility and 200-day cuts (S&P 500 above its average 75.3% of DEV, 6.63 switches a year) and the T-bill
  terciles reproduce `theory_letf_s9_regimes.json`. FRED VIXCLS and Yahoo ^VIX agree (median abs difference 3.4e-7).
- Episode counts reproduce: 37 "down 3%" and 24 "VIX above 30" episodes on DEV.
- One HOLDOUT projection was wrong. The expected "VIX above 30" count on HOLDOUT scaled DEV's 24 episodes by 7.9/33
  years, but the VIX starts in 1990, so the scale is 7.9/29: about 6.5 episodes (smallest detectable per-episode
  Sharpe ratio 0.78), not 6 (0.83). Fixed in section 8.4 and the implications. No count on HOLDOUT dates was made.
- Recomputed and confirmed: t = SR sqrt(n); years for t = 2, (2 TE/excess)^2; the smallest detectable excess
  2 TE/sqrt(Y), 7.1% at TE 10% over 7.9 years; F-TREND (+1.10%, TE 11.5%, t 0.55 / 0.27, 438 years,
  P(pass) 0.42 / 0.30); F-TOM (per-window Sharpe ratio 0.263 and 0.111, t 4.17 and 1.75 on 251 clean months);
  F-REB (0.149, 180 month-ends for t = 2, t 2.10 / 0.88 on DEV, 1.03 / 0.43 on HOLDOUT); F-FEAR (hurdle 0.37%,
  0.10 of the 5-session SD); the 200-day cash rule's -0.24% a year (share below the average 0.247 x
  (sigma_below^2/2 - p + ER_1x)).
- Matched-date volatilities for V3 (descriptive, DEV): four broad indices, 1992-01-03..2018-12-31 (6,800 sessions):
  basket 19.30%, S&P 500 17.75%. Nine sectors and the technology group, 1998-12-23..2018-12-31 (5,037 sessions):
  S&P 500 19.11%, sector basket 18.01%, Nasdaq-100 / semiconductor / technology basket 29.41%.

### V.5 Hygiene

- The brief, its result files and the code were searched for any return, growth, Sharpe ratio, hit rate, drawdown
  or terminal wealth of a rule, or of buy-and-hold, on real data. None was found. The growth numbers are formulas at
  assumed premiums or synthetic simulations; the real-data numbers are tracking statistics, DEV descriptive inputs,
  and current fund assets and dollar volume.
- One sentence read like a backtest: "on 1987-10-19 a 3x S&P 500 fund would have lost 61% in one session". It is the
  identity applied to one index return (3 x 20.5% = 61.5%), a large-move fact the hygiene rules allow, and it is now
  phrased as arithmetic.
- The tracking carry was described as implied "by the intercept"; the code holds the slope at L and annualizes the
  mean daily deviation (-252 x mean(d)). Same hygiene status (tracking only), now described correctly.
- This verification touched real data only for DEV volatilities, cut points, episode counts, correlations,
  matched-date volatilities and the FRED-versus-Yahoo VIX check, all on or before 2018-12-31.

### V.6 Citations

All 51 cited URLs were refetched on 2026-12-18. VERIFIED means the page contains the quoted words and numbers and
supports the claim as used; "as a record" means a bibliographic page with no abstract, from which only the title,
authors, venue and year are used.

| # | Source | Status |
|---|---|---|
| 1 | Leung and Li (2015), arXiv 1411.5062 | VERIFIED (abstract) |
| 2 | Lipton and Lopez de Prado (2020), arXiv 2003.10502 | VERIFIED (abstract) |
| 3 | StockCharts ChartSchool, RSI(2) (practitioner) | VERIFIED ("stops actually 'hurt' performance") |
| 4, 15 | Jarrow (2010), Finance Research Letters 7(3), EconPapers and IDEAS | VERIFIED |
| 5, 6 | Wikipedia, Nasdaq-100 and S&P 500 member lists | VERIFIED (member lists only) |
| 7 | Wikipedia, Wald's equation | VERIFIED |
| 8, 9, 23 | Grossman and Stiglitz (1980), Hansen (2005), MacLean, Thorp and Ziemba (2010) | VERIFIED as records |
| 10 | Shleifer and Vishny (1997), Journal of Finance | VERIFIED |
| 11, 48 | Moreira and Muir: JF record; NBER w22208 abstract | VERIFIED (the claims come from the NBER abstract) |
| 12, 37 | Broadie, Glasserman and Kou (1997): record and PDF | VERIFIED (beta 0.5826, also recomputed) |
| 13 | Newey and West (1987), Econometrica | VERIFIED |
| 14 | Kurov, Wolfe and Gilbert (2021), Finance Research Letters 40 | VERIFIED ("essentially disappeared after 2015"; 504 on the first fetch, read on a retry) |
| 16 | Kaminski and Lo (2014), Journal of Financial Markets 18 | VERIFIED |
| 17 | Moskowitz, Ooi and Pedersen (2012), JFE | VERIFIED (58 instruments, "one to 12 months") |
| 18, 47 | Daniel and Moskowitz (2016), JFE; NBER w20439 | VERIFIED ("panic" states) |
| 19 | Cederburg, O'Doherty, Wang and Yan (2020), JFE | VERIFIED (103 strategies) |
| 20 | Bertram (2010), Physica A | VERIFIED (abstract) |
| 21 | Shum, Hejazi, Haryanto and Rodier (2016), Review of Finance | VERIFIED |
| 22 | Etula, Rinne, Suominen and Vaittinen (2020), RFS | VERIFIED |
| 24 | Lo (2002), "The Statistics of Sharpe Ratios", FAJ | VERIFIED ("as much as 65 percent") |
| 25 | McConnell and Xu (2008), FAJ | Quotes VERIFIED; use MISQUOTED and fixed: the 0.15% a day is a raw market return, and section 8.5 treated it as a return over T-bills |
| 26 | Bongaerts, Kang and van Dijk (2020), FAJ | VERIFIED |
| 27 | Barbon et al. (2022), Swiss Finance Institute RP 22-40 | VERIFIED |
| 28 | Greenwood and Sammon, NBER 30748 | VERIFIED |
| 29 | Harvey, Mazzoleni and Melone (2025), NBER 33554 | Quotes VERIFIED; use MISQUOTED and fixed: the 17 bp is a fall against the normal next-day return, and section 8.5 counted it as a gain over T-bills |
| 30 | Avellaneda and Zhang (2009), PDF | VERIFIED |
| 31 | Harvey et al. (2018), "The Impact of Volatility Targeting", PDF | VERIFIED (Sharpe ratio 0.40 to 0.48-0.51; intercept 0.64 bp, t 3.05, R^2 0.73; found in the two-column text) |
| 32 | CFA Institute digest of McLean and Pontiff (secondary) | VERIFIED |
| 33 | Nair (2024), undergraduate thesis (labeled as such) | VERIFIED |
| 34 | Hurst, Ooi and Pedersen, "A Century of Evidence on Trend-Following Investing", AQR | VERIFIED |
| 35 | Borio, BIS remarks, 10 March 2018 | Quotes VERIFIED; F-FEAR cited BIS for volatility-control funds, which neither BIS page mentions: MISQUOTED, fixed |
| 36 | BIS Quarterly Review, March 2018 | VERIFIED |
| 38 | CXO Advisory on Gayed and Bilello (practitioner summary) | VERIFIED |
| 39 | Bailey, Borwein, Lopez de Prado and Zhu, probability of backtest overfitting | VERIFIED |
| 40 | Bailey and Lopez de Prado, deflated Sharpe ratio | VERIFIED (prose; formulas lost in text extraction) |
| 41 | White (2000), Econometrica | VERIFIED |
| 42 | Ivanov and Lenkey (2014), FEDS | VERIFIED |
| 43 | Tuzun (2013), FEDS 2013-48 | VERIFIED |
| 44 | Thorp (2006) | VERIFIED |
| 45 | Fernholz and Karatzas (2008) | VERIFIED |
| 46 | Nagel, NBER w17653 | VERIFIED |
| 49 | Lehmann, NBER w2533 | VERIFIED |
| 50 | Lo and MacKinlay, NBER w2977 | Quote VERIFIED; section 6.2 said that in their sample "an index" showed positive autocorrelation, but the abstract speaks of "portfolio returns" and names no index: MISQUOTED, reworded |
| 51 | Lucca and Moench, New York Fed Staff Report 512 | VERIFIED |

One source was added: Cboe, SPX options product specifications,
https://www.cboe.com/tradable_products/sp_500/spx_options/specifications/ (read 2026-12-18): "Regular Hours 9:30 a.m.
to 4:15 p.m. (ET)". The sources of section 10.1 remain UNREACHABLE or unread; none of them is used as a fact.

### V.7 Corrections made

Code, `theory_letf.py`:

- `calendar_net_arithmetic` charges the T-bill financing (e - 1) x 4 x r/252 per turn-of-the-month window and the
  forgone premium p/252 per qualifying month-end, with new fields gain_raw, financing and premium_forgone. Net a year
  (repo costs / low cost), first version -> corrected:

  | Rule | Size | First version | Corrected |
  |---|---|---|---|
  | Turn of the month, 1 -> 2 | published | +4.29% / +5.73% | +3.72% / +5.16% |
  | Turn of the month, 1 -> 3 | published | +7.96% / +10.84% | +6.82% / +9.70% |
  | Turn of the month, 1 -> 2 | 42% | +0.12% / +1.56% | -0.45% / +0.99% |
  | Turn of the month, 1 -> 3 | 42% | -0.39% / +2.49% | -1.53% / +1.35% |
  | Month-end, 1x -> T-bills | published | +0.42% / +0.90% | +0.30% / +0.78% |
  | Month-end, 1x -> T-bills | 42% | -0.17% / +0.31% | -0.29% / +0.19% |

- `registration_numbers` adds `calendar_rule_vs_1x_before_costs`: the rule's own excess over the 1x fund has Sharpe
  ratios 0.243 and 0.090 for the turn of the month (t 3.84 and 1.42 on the 251 clean months) and 0.132 and 0.045
  for the month-end rule (t 1.86 and 0.64 on DEV). The F-FEAR hurdle is also stated on the raw index return (0.43%
  at the repo's costs, 0.31% at low cost; over T-bills it stays 0.37% and 0.25%). The shrunk-Kelly cap is labeled a
  heuristic. Only `theory_letf_s8_registration.json` changed among the outputs.

Tests, `test_theory_letf.py` (49 -> 52): `test_calendar_gain_against_fund_simulation` (a simulated fund with a raw
0.15% daily drift in a 4-session window matches the corrected arithmetic and rejects the uncorrected one by more
than 8 SE), `test_halving_probability_conventions` and `test_wald_session_loss_3x_at_25pct`; two tests extended
(`test_calendar_net_arithmetic_by_hand`, `test_registration_numbers_formulas`).

Text, besides Verdict items 1-4:

- Summary 1, 3, 11: the DEV volatility stated, the Kelly kink, the turn-of-the-month loss at 42%.
- Hygiene note and section 2.8: the carry is the annualized mean deviation from the identity, not an intercept.
- Checks at a glance: what checks 13, 22 and 33 show (V.3).
- 2.1: the discrete-continuous agreement holds for -3x only to 0.0020 a year at 25% volatility.
- 3.3 and the B list: "drag" defined as the whole quadratic term; 38.9% for the 3x tech basket is that term (25.9%
  relative to three times the basket's log return).
- 3.5: table of halving probabilities by convention. 4.1: -12.6% -> -12.1%. 4.3: target and stop cancel only at
  3x. 4.4: -10.6% -> -10.5%. 4.5: the shift removes most, not all, of the bias.
- 5.2: the lag sentence. 5.5 and the B list: 1987-10-19 as identity arithmetic. 6.2 and Summary 8: Lo and MacKinlay
  as "portfolio returns".
- 8.2 and the D checklist: SPA size, the calibrated test conservative at B = R = 99, power figures upper bounds.
  8.4 and F-FEAR: HOLDOUT "VIX above 30" episodes 6 -> 6.5, detectable Sharpe ratio 0.83 -> 0.78. 8.5: financing
  column and the rule-versus-1x Sharpe ratios. 8.6: the Kelly kink in the table label.
- V1: +0.405% is the cost model's number; the real gap must be measured from each fund pair's tracking.
- V2: the kink, the heuristic cap and the halving probabilities.
- F-VOL (i): a non-inferiority pass shows no harm, not a gain. F-VOL (vi): the VIX timing item (Verdict item 4).
- F-FEAR: BIS documents CTAs, volatility ETPs and risk parity in February 2018, not volatility-control funds.
- B list: the semiconductor exclusion rests on the 5% prior (a calm-tercile premium above about 6.2% would put
  Kelly above 1 there).

### V.8 Do the implications follow from the math?

- **V1-V3 (structural).** They follow from identities (2.5), (2.3) with (3.4)-(3.5), and (3.1)-(3.2), as corrected.
  They remain model numbers: the +0.405% rests on assumed expense ratios and one spread, and V3's gain is against
  the members held alone and assumes the basket earns the members' premium.
- **F-VOL.** Ranking it first among timing rules rests on a measured mechanism (high-state volatility 2.2 times the
  calm state's on DEV) and on an assumption the brief states, with the evidence against it (Cederburg et al.,
  Bongaerts et al.). Its primary test is non-inferiority, which a rule with no benefit passes with probability 0.45.
  Section 8 frames it as a test of no harm, and item 4 (i) now says that a pass is not evidence of a gain.
- **F-TOM and F-REB.** After the corrections the decayed turn-of-the-month rule loses money at the repo's costs and
  makes +0.99% a year only at the low-cost case, so "worth trading only if measured costs are near the low-cost
  case" still holds, more strongly. F-REB stays low priority.
- **F-FEAR and y.** Synthetic mechanisms only, stated as such, with an honest episode count; no overclaim found.
- **B and C lists.** Each item follows from a stated identity, a check or a cited source, after the qualifiers
  added in V.7. K of about 10 counts the registered variants; it does not count choices already fixed by convention
  (the 3% drop, VIX 30, 5 sessions, the 2.5% target), which were not tuned on returns here.

### V.9 Tests

`cd /home/user/fear-signal && .venv/bin/python -m pytest -q research/fy/code/tests` on 2026-12-18 at about 03:30 New
York time: 206 collected, 206 passed, 0 failed, 0 skipped. Of these, 52 are in `test_theory_letf.py` and 154 in other
agents' files (test_fy_growth 11, test_fy_guard 11, test_fy_theory 8, test_letf_data 58, test_letf_engine 46,
test_letf_engine_review 20). No git commit or push was made.
