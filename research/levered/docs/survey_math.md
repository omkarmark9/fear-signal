# Finance theorems as trading rules: one stock, its 2x funds and level-2 options

Math member of the levered-fund round, 2026-12-15. Research only: nothing here is an order, a ticket or a live
rule. Money is per $10,000. Data are read-only; every number below was printed by one of the scripts in
section 8 (DEV window unless stated). External facts and methods carry a link (references at the end).

What this answers. The owner's criticism of the prior round (`research/single`) was that the theorems on their
list were used only as costs and test corrections. Here each theorem is turned into a rule with a falsifiable
prediction, and the growth-optimal choice between cash, the stock, the +2x fund and the -2x fund is derived
exactly, checked by Monte Carlo and checked on actual fund prices. The GitHub/ML survey is the other member's
step (`docs/survey_ml.md`); any model it finds plugs into this rule only through its forecasts of the drift `m`
and the variance `v` (section 2.5).

Status words follow the round's standard: nothing in this file is "tested" (that needs out-of-sample data, at least
12 independent episodes and Holm-adjusted |t| >= 2). DEV facts are descriptive; the Monte Carlo checks the math in
a model world, not the market.

---

## 0. In brief

1. **The vehicle rule is exact and simple.** With forecasts `m` (annual arithmetic excess drift of the stock over
   cash) and `v` (annual variance), every fixed mix of the stock, its daily-reset +2x/-2x funds and cash is
   described by one number, the exposure `e = w_S + 2 w_F - 2 w_I`, and grows at
   `G(e) = r0 + e m - e^2 v / 2 - C(e)` (Ito). The cheapest way to hold `e` is stock + cash up to the capital
   budget, stock + fund above it (never fund + cash: at e = 1, half fund and half cash costs 6.1%/yr more than
   the stock at DEV carry, 4.1% in a T-bill frame), and -2x fund + cash below zero. The +2x fund beats the stock
   all-in only if `m > 1.5 v + K2`, that is, if the stock's log growth `gamma = m - v/2` exceeds `v + K2`; at
   sigma 0.55 and the DEV carry that is gamma > 0.42 a year (a median one-year multiple above 1.53).
2. **The -2x fund needs a negative drift forecast, and all-in it needs a crash.** It carries three units of
   variance drag (`L(L-1)/2 = 3`). Held all-in it beats cash only if `gamma < -1.5 v - K-2/2`: at sigma 0.55,
   gamma below -0.41 (cash-0 DEV carry) to -0.47 (T-bill frame), a median one-year multiple below 0.66-0.62. As
   a small position it is the Kelly choice whenever the drift forecast is below `-K-2/2` (about -2%/yr over
   T-bills), at `e = phi (m + K-2/2)/v`: at m -0.10 and sigma 0.55 that is 13% of the sleeve in the fund (full
   Kelly) or 7% (half). Nothing on DEV forecasts a negative drift (next-block return R^2 0.0003 pooled), and the
   prior round's inverse-fund event strategies, which were such forecasts, all lost.
3. **The Monte Carlo confirms the thresholds** (fat tails, GJR volatility clustering, daily resets): within 0.13
   points of drift under Gaussian returns up to sigma 0.55; with fat tails the +2x-over-stock threshold rises 2.1
   points at sigma 0.55 and 17 points at sigma 0.80 (fund wipe-out sessions), so add a margin of about 0.02 and
   stay out of the fund above sigma ~0.8. The closed-form optimum loses at most 1.2%/yr of growth against the
   simulated one.
4. **Where theory can add value from daily data.** On DEV, next-block log variance is forecastable (R^2 0.643
   pooled, 0.363 within a name) and next-block return is not (R^2 0.0003 pooled, 0.0012 within). So the theorems
   deliver (a) exact vehicle and cost choices and (b) volatility timing (Merton's myopic Kelly with time-varying
   variance, the Moreira-Muir rule). On daily-bar data the level of `m` stays a prior, not a forecast.
5. **The central question in the model world** (GJR-t, sigma 0.55, 5 years, 4,000 paths, actual daily resets,
   weekly trading, 0.10 band, 5/10 bp costs): against buy-and-hold of the 2x fund, Kelly exposure wins whenever
   the fund's own growth is negative (m < v + K2/2 = 0.364 at sigma 0.55): at m 0.30 the 2x fund grew -13.8%/yr,
   constant half Kelly +11.6%/yr and EWMA-timed half Kelly +13.6%/yr. Against the stock, the level of `m`
   decides. Volatility timing on top of constant Kelly adds -0.4 to +3.0%/yr with a realistic EWMA forecast
   (+0.2 to +5.3%/yr with a perfect one) if the drift is constant; if expected return rises with variance it loses
   1.0 to 5.9%/yr with the realistic forecasts (0.7 to 1.5 with the perfect one). With an honest drift prior
   (m 0.10) half Kelly holds 0.08-0.41 of the sleeve, in the stock, at sigma 0.80-0.35 and never the fund: at
   sigma 0.55 it would enter the fund only above m 0.73.
6. **Power is the binding constraint.** A single name's holdout has 16 non-overlapping 21-session blocks. The
   minimum detectable effect (|t| = 2) is 0.06-0.57/yr against constant exposure, 0.28-0.79/yr against the
   stock and 0.67-1.96/yr against the 2x fund (MC, x1.03 for 16 blocks); pooling names cuts these by a factor
   0.56-0.85 depending on cross-name correlation (per hypothesis, pooled over 20 names: 0.22-0.43/yr for the
   timing test, 0.80-1.69/yr against the 2x fund; section 5). The holdout can only refute large claims; a
   1-3%/yr timing gain cannot be confirmed on 2022-26 data.
7. **R1 through the vehicle rule.** After R1-type drops the ex-ante EWMA volatility is very high (DEV median 1.45,
   82 events in 25 names), so Kelly with the prior round's shrunk R1 drift holds a median 0.29 (half Kelly) to
   0.59 (full) of the sleeve, in the stock, and uses the fund in 8.5% / 27% of events; a synthetic 2x fund gave
   up 3.95 points of log return per trade against the stock. This explains the prior round's finding (fund +1.9%
   vs stock +2.8% log growth per trade) and says R1 belongs in the stock at well under full size.
8. **Cost-frame flag for the whole round.** The prior round's 11.8%/14.9% fund costs were measured against a 4%
   cash rate. In the brief's cash-0 backtest frame they are 15.8% (+2x) and 2.9% (-2x); the DEV medians measured
   here are 12.2% and -8.1%. A synthetic -2x fund built at 14.9% with cash at 0 is too expensive by 12-23 points
   a year (section 7).

---

## 1. Measured inputs (DEV 2022-01-03 .. 2025-06-30, actual fund closes)

### 1.1 Fund identity and carry (`measure_inputs.py`)

Carry is `kappa_L = -252 x mean(R_F - L r_S)` per fund, from the session the fund became +/-2x (leverage-change
dates respected) to 2025-06-30, in the cash-0 frame (idle cash earns 0, as in the backtests). One bad bar
(|R_F - L r| > 25%) was dropped.

| | +2x funds | -2x funds |
|---|---|---|
| funds | 40 | 7 |
| median carry kappa (cash 0), %/yr | 12.2 | -8.1 |
| interquartile range | 11.2 to 15.9 | -8.7 to -5.6 |
| fund-day weighted mean | 15.3 | -6.8 |
| median by year | 2024: 12.0 (27 funds); 2025: 12.6 (40) | 2024: -8.4 (7); 2025: -3.1 (7) |
| median expense ratio | 1.05% | 1.05% |
| same-session slope of R_F on r_S (median) | 1.991 | -1.994 |
| slope with one lag added | 1.999 | -2.001 |
| daily residual s.d. | 23.9 bp | 33.4 bp |

Focus funds (carry, s.e., first DEV session): MUU 10.6% (5.5, 2024-10-17), MULL 17.7% (7.0, 2024-11-18), NVDL
15.5% (2.9, 2024-01-25), NVDU 12.4% (3.4, 2024-04-16), NVDX 15.6% (4.2, 2023-10-25), TSMX 13.5% (4.5,
2024-10-10), TSMU 16.1% (5.8, 2024-11-18), NVD -8.1% (5.0), NVDQ -6.4% (4.1). The expensive tail is in
hard-to-borrow, very volatile names: MSTX 65.1%, SMCL 49.5%, MSTU 44.8%, SMCX 36.9%.

At $10,000 held all year, a 12.2% carry is $1,220 in the cash-0 frame.

### 1.2 Cash frames (why the -2x carry is negative)

A fund with leverage L finances (L - 1) of NAV at its rate `r_f` (a +2x fund borrows one NAV; a -2x fund holds
three NAVs of T-bills against a two-NAV short). With fees and spreads `c_L`, its carry against an investor whose
idle cash earns `r0` is

    K_L(r0) = c_L - (1 - L)(r_f - r0)        so  K_2 = c_2 + (r_f - r0),  K_-2 = c_-2 - 3 (r_f - r0).

In the cash-0 frame the -2x fund gets credit for 3x NAV of T-bill interest, which is why its DEV carry is
negative; holding the stock and the -2x fund 2:1 (zero exposure) would "earn" -K_-2/3 = 2.7%/yr in DEV. That is
the T-bill rate inside the fund, not an edge: the owner can hold a T-bill ETF instead. The decision frame should
be the T-bill frame; the backtests use cash 0 (no T-bill series on disk), so funds and cash must at least be in
the same frame.

| frame | K_+2 | K_-2 | source |
|---|---|---|---|
| DEV medians, cash 0 | 0.122 | -0.081 | measured here |
| prior round (11.8%, 14.9% at r_f 4%) moved to cash 0 | 0.158 | 0.029 | `derived_numbers.py` |
| DEV medians moved to a T-bill frame, r_f 4% (illustration) | 0.082 | 0.039 | `derived_numbers.py` |

### 1.3 What is forecastable (137 names, 5,245 pairs of consecutive 21-session blocks)

| regression | pooled R^2 | within-name R^2 | slope |
|---|---|---|---|
| next block log realized variance on this block's | 0.643 | 0.363 | 0.794 |
| next block return on this block's return | 0.0003 | 0.0012 | -0.018 |
| next block return on this block's realized variance | 0.0029 | | -0.009 |

The median name had annualized volatility 0.667 and annual log return 0.053. The slope of return on variance is
slightly negative: DEV gives no support for "expected return rises with variance", the case in which volatility
timing fails (section 2.9). Residual s.d. of the log-variance forecast: 0.865 (an upper bound on the forecast
error, because the 21-session target is itself noisy).

### 1.4 Volatility clustering: GJR-GARCH(1,1) with Student-t shocks (122 names, `arch`; Bollerslev 1986, Glosten-Jagannathan-Runkle 1993)

Medians: alpha 0.0193, gamma (leverage term) 0.0147, beta 0.9236, nu 4.56, persistence 0.975 (IQR 0.905-0.992),
unconditional volatility 0.527. MU: alpha 0.0145, gamma 0.0487, beta 0.9358, nu 5.91, volatility 0.487. NVDA:
0.0074, 0.0947, 0.9169, 6.42, 0.557. TSM: 0.0119, 0.0226, 0.9622, 5.12, 0.389. CRDO: 0.094, 0.152, 0.576, 3.76,
0.776. The Monte Carlo uses MU's dynamics with nu 4.5.

### 1.5 Tails that end a daily-reset fund (`empirical_checks.py`)

141 underlyings, 115,125 name-sessions: 6 sessions at or below -50% (a +2x fund goes to about zero), 57 at or
above +50% (a -2x fund goes to about zero), 125 at or below -25% and 340 at or above +25%. Worst -75.2% (LUNR),
best +694.8% (BMNR).

### 1.6 Liquidity (`liquidity_check.py`)

Square-root impact `sigma_daily x sqrt(Q/V)` (Y = 1) for Q = $10,000 against 60-session dollar volume to DEV end:
median stock 2.3 bp (137 stocks; MU 0.87, NVDA 0.21, TSM 0.54, CRDO 3.0); median +/-2x fund 24.4 bp (80 funds, median volume $8.7M):
NVDL 2.3, NVDX 5.0, NVD 6.7, NVDQ 7.2, NVDU 7.9, TSMX 15.1, MUU 31.7, TSMU 50.3, MULL 68.9. For funds this is an
upper bound, because market makers quote against the underlying through creation and redemption. The
Abdi-Ranaldo spread estimator from daily high/low/close failed here: at 50%+ volatility its noise swamps the
spread (it gave NVDA a 25 bp half-spread and MU zero), so the 5/10 bp per-side cost assumptions cannot be checked
from daily bars and need live quotes.

---

## 2. Derivations

### 2.1 The daily-reset fund (Ito; Avellaneda-Zhang)

Stock: `dS/S = mu dt + sigma dW`. A fund that resets to leverage L every day has, in the continuous limit,
`dN/N = L dS/S + (1 - L) r_f dt - c_L dt`. By Ito's lemma,

    d log N = [ L mu + (1 - L) r_f - c_L - L^2 sigma^2 / 2 ] dt + L sigma dW
    g_N(L)  = r_f + L (mu - r_f) - L^2 sigma^2 / 2 - c_L.

Writing the stock's log growth `gamma_S = mu - sigma^2/2` gives the path-wise identity of Avellaneda and Zhang
(2010):

    log(N_T / N_0) = L log(S_T / S_0) - [L (L - 1) / 2] int_0^T sigma_t^2 dt + [(1 - L) r_f - c_L] T.

The drag is one unit of realized variance for L = 2 and three units for L = -2. The prior round confirmed the
identity on 199 funds (drag slopes 1.10 and 1.00); here the same identity, with realized m and v, predicts the
DEV fund-minus-stock growth gap of 40 +2x funds with slope 1.086, intercept -0.023 and R^2 0.969 (section 3.8).

### 2.2 One number per portfolio: the exposure

Hold fractions w_S (stock), w_F (+2x fund), w_I (-2x fund) and w_C (cash), rebalanced to fixed fractions. The
portfolio's instantaneous return is `e dS/S + (cash and carry terms)` with `e = w_S + 2 w_F - 2 w_I`, so

    G(e) = r0 + e m - e^2 v / 2 - [w_F K_+2 + w_I K_-2],     m = mu - r0,  v = sigma^2.

Every fixed mix with the same exposure has the same variance and differs only by carry. In particular, "volatility
pumping" between the stock and an inverse fund, or between a fund and cash, creates nothing beyond the concavity
`-e^2 v/2` already in G (Fernholz and Shay's excess growth rate; Cover's constant-rebalanced portfolios). The
rebalancing bonus of a constant fraction f in the stock is `f (1 - f) v / 2`: a stock with zero log growth held at
f = 1/2 grows at v/8, 3.8%/yr at sigma 0.55 (the "Shannon's demon" of the owner's list, derived here from the
excess growth rate).

### 2.3 The cheapest implementation (the frontier)

With a capital budget b in the name (b = 1 for a sleeve; b = 0.25 of the book if the 25% cap is read on capital)
and positive carries, the cheapest holdings for exposure e are:

| exposure | holdings | carry C(e) |
|---|---|---|
| 0 <= e <= b | stock e, cash 1 - e | 0 |
| b < e <= 2b | stock 2b - e, +2x fund e - b | (e - b) K_+2 |
| -2b <= e < 0 | -2x fund abs(e)/2, cash | abs(e) K_-2 / 2 |

Fund + cash at the same exposure pays `(e/2) K_+2`, more than the frontier by `(b - e/2) K_+2` for b <= e <= 2b
and `(e/2) K_+2` below b. At the DEV carry: 3.0%/yr extra at e = 0.5 and 1.5, 6.1%/yr at e = 1, 0 at e = 2
(T-bill frame: 2.0, 4.1, 2.0, 0). The fund is worth holding only to push exposure above the capital budget.

### 2.4 Growth-optimal exposure (Kelly, Merton) and the switching thresholds

Fractional Kelly with fraction phi (CRRA risk aversion 1/phi; Kelly 1956, Merton 1969/1971, Thorp 2006) maximizes
`e m - e^2 v / (2 phi) - C(e)`. With K_+2, K_-2 > 0 the maximizer is:

| drift m | e* | holdings |
|---|---|---|
| -K_-2/2 <= m <= 0 | 0 | cash |
| 0 < m <= b v/phi | phi m / v | stock + cash |
| b v/phi < m <= b v/phi + K_+2 | b | stock only (the fund's carry is a kink) |
| m > b v/phi + K_+2 | min(phi (m - K_+2)/v, 2b) | stock + fund |
| m < -K_-2/2 | max(phi (m + K_-2/2)/v, -2b) | -2x fund + cash |

(With K_-2 < 0, as in the cash-0 DEV frame, both signs can be local maxima; the code compares the candidates.)

All-in pairwise thresholds (phi = 1, b = 1), in drift m and in log drift gamma = m - v/2:

| comparison | condition on m | condition on gamma |
|---|---|---|
| stock beats cash | m > v/2 | gamma > 0 |
| +2x beats cash | m > v + K_+2/2 | gamma > v/2 + K_+2/2 |
| +2x beats stock | m > 3v/2 + K_+2 | gamma > v + K_+2 |
| -2x beats cash | m < -v - K_-2/2 | gamma < -3v/2 - K_-2/2 |
| -2x beats stock | m < -v/2 - K_-2/3 | gamma < -v - K_-2/3 |
| 50/50 stock/cash beats stock (Shannon) | m < 3v/4 | gamma < v/4 |

Numbers (`sim_switching.py` theory block), m thresholds:

| frame | sigma | stock>cash | +2x>cash | +2x>stock | -2x>cash (below) | -2x>stock (below) | 50% beats stock (below) |
|---|---|---|---|---|---|---|---|
| DEV cash 0 (0.122, -0.081) | 0.35 | 0.061 | 0.183 | 0.306 | -0.082 | -0.034 | 0.092 |
| | 0.55 | 0.151 | 0.364 | 0.576 | -0.262 | -0.124 | 0.227 |
| | 0.80 | 0.320 | 0.701 | 1.082 | -0.600 | -0.293 | 0.480 |
| T-bill r_f 4% (0.082, 0.039) | 0.35 | 0.061 | 0.163 | 0.266 | -0.142 | -0.074 | 0.092 |
| | 0.55 | 0.151 | 0.344 | 0.536 | -0.322 | -0.164 | 0.227 |
| | 0.80 | 0.320 | 0.681 | 1.042 | -0.660 | -0.333 | 0.480 |
| prior round in cash 0 (0.158, 0.029) | 0.55 | 0.151 | 0.382 | 0.612 | -0.317 | -0.161 | 0.227 |

Mixing thresholds at sigma 0.55, DEV cash 0, b = 1: stock reaches the budget at m 0.303 (full Kelly) / 0.605 (half
Kelly); the fund enters at 0.425 / 0.727; all-fund (e = 2) at 0.727 / 1.332. In the T-bill frame the fund enters
at 0.385 / 0.687 and all-fund at 0.687 / 1.292.

Reading: for the median DEV name (sigma 0.667, gamma 0.053, so m 0.275), full Kelly is e = 0.62 and half Kelly
0.31, in the stock; the +2x fund would beat the stock only if m > 0.789. The drift t-statistic over the 3.47 DEV
years is 0.77.

### 2.5 Where the inputs come from

`v` is a forecast (EWMA, GARCH, HAR-RV; section 2.9). `m` is a prior: shrink any estimate by `t^2/(1 + t^2)`
(section 2.7). Any ML model (the other member's survey) enters only as a forecast of `m` or `v`, scored out of
sample (log score or QLIKE for `v`), and the rule above converts it into a vehicle and a size.

### 2.6 The -2x fund: three units of drag

With r0 = 0 its growth is `-2 gamma - 3 v - K_-2`. Held all-in it beats cash only if gamma < -1.5 v - K_-2/2:
at sigma 0.55, gamma < -0.413 in the DEV cash-0 frame (median one-year multiple 0.66) and < -0.473 in the T-bill
frame (0.62). It beats holding the stock only if m < -v/2 - K_-2/3. In a mix with cash it enters as soon as
m < -K_-2/2 (T-bill frame: m < -0.019) at e* = phi (m + K_-2/2)/v. At sigma 0.55 in the T-bill frame: m -0.05
gives e* -0.10 (5% of the sleeve in the fund; 2.5% at half Kelly), m -0.10 gives -0.27 (13%; 7%), m -0.20 gives
-0.60 (30%; 15%). (In the cash-0 frame the entry point is m < +0.041, an artifact of the embedded T-bill
interest.) So the -2x fund is a tool for a negative drift forecast, never a default, and the size is small unless
the forecast is extreme. A level-2 account has two other ways to express a negative view, neither with
daily-reset drag: hold cash (exposure 0) or buy puts. Prior round: every inverse-fund event strategy lost; their
implied negative drifts did not materialize.

### 2.7 Estimation error in Kelly (Thorp's fractional Kelly)

With an unbiased drift estimate of t-statistic t, plug-in Kelly earns `(t^2 - 1)/t^2` of the maximum growth
`m^2/(2v)` (negative for t < 1); the best shrink is `lambda* = t^2/(1 + t^2)` and earns that same share. A
median-unbiased variance forecast with log error s needs the shrink `exp(-1.5 s^2)` and then earns `exp(-s^2)`.
For the median DEV name, t = 0.77 gives lambda* = 0.37 (full Kelly 0.62 becomes 0.23); the prior round's rule
`1 - 1/t^2` gives 0 there. That rule is always the more conservative of the two (0 vs 0.5 at t 1, 0.75 vs 0.80 at
t 2, 0.889 vs 0.900 at t 3), which is harmless. Kelly maximizes long-run growth, not every investor's utility
(Samuelson 1979); fractional Kelly is the usual compromise. With the measured upper-bound log error
0.865 the variance shrink would be 0.325, and an unshrunk forecast would earn -1.56 of the maximum; that is why
the rule should use a forecast that is good in QLIKE, not raw 21-session realized variance.

### 2.8 Drawdowns (reflection principle) and the choice of phi

Under GBM with fractional Kelly phi, log wealth is Brownian with drift `a = (phi - phi^2/2) m^2/v` and variance
`s^2 = phi^2 m^2/v`, so the probability of ever falling to a fraction x of the start is `x^(2/phi - 1)`: 0.5 at
full Kelly, 0.125 at half Kelly, 1 at double Kelly for x = 0.5 (Thorp 2006). Over a horizon T the reflection
principle gives

    P(min log W <= -h) = Phi((-h - aT)/(s sqrt T)) + exp(-2 a h / s^2) Phi((-h + aT)/(s sqrt T)),

and daily monitoring shifts the barrier by 0.5826 s sqrt(dt) (Broadie, Glasserman and Kou 1997). Rule: pick the
largest phi whose 5-year probability of a 50% drawdown stays under the owner's tolerance; at sigma 0.55 and m 0.30
that is about 7-9% at half Kelly and 37-38% at full Kelly (section 3.3).

### 2.9 Volatility timing (Merton with time-varying volatility; Moreira-Muir)

For log utility the hedging demand is zero, so the myopic rule `e_t = phi m / v_t` is optimal whatever the
variance dynamics if m is constant (Merton 1971; for CRRA != 1 the hedging term is small for stock volatility,
Chacko and Viceira 2005). Against the best constant exposure, timing adds `(phi - phi^2/2) m^2 (E[1/v] -
1/E[v])` per year, which is `(phi - phi^2/2)(m^2/E[v]) (e^(s_v^2) - 1)` for lognormal variance with log s.d.
s_v. The gain scales with m^2; it vanishes if m_t is proportional to v_t (then the optimal exposure is constant)
and turns into a loss. For single stocks the evidence leans the helpful way: high idiosyncratic volatility
predicts low returns (Ang, Hodrick, Xing and Zhang 2006), and DEV shows no positive return-variance slope (1.3). Moreira and Muir (2017) report gains for factor portfolios; Cederburg et al. (2020) find
them unreliable out of sample. With costs, trade only outside a no-trade band (section 2.12).

### 2.10 Exits (optional stopping, Wald's identity, Kaminski-Lo)

For a log-NAV with i.i.d. increments of mean g per session and a bounded stopping time tau,
`E[log N_tau] = g E[tau]`. No target or stop changes growth per session held; exits change only time in the
market and the shape of outcomes. Stop-losses add value only if returns are serially dependent (Kaminski and Lo
2014). Rule: set exits for risk (drawdown, wipe-out), never for edge, and leave the fund when its g turns negative.

### 2.11 Holding both +2x and -2x (a variance-ratio bet)

Half in each, held n sessions with no rebalancing: by 2.1, `0.5 N+ + 0.5 N- = 1 + 2 (X^2 - RV) - carry` to second
order, with X the n-session log return and RV the sum of squared daily log returns. Its expectation is
`2 [ (VR(n) - 1) n s_x^2 + (n^2 - n) mu_x^2 ] - carry`, with VR the Lo-MacKinlay variance ratio. It profits from
trends (VR > 1) and loses under mean reversion. Rule: hold the pair only when a forecast of VR(n) - 1 exceeds the
carry hurdle `carry / (2 n s_x^2)`.

### 2.12 No-trade band (transaction costs)

With proportional cost eps (bid = (1 - eps) ask), the optimal band around the Kelly weight pi* has half-width
`(3/(4 gamma) pi*^2 (1 - pi*)^2)^(1/3) eps^(1/3)` to leading order (Gerhold, Guasoni, Muhle-Karbe and
Schachermayer 2014, eq. 2.9). Examples: pi* 0.5, eps 10 bp, gamma 1: +/-0.036; pi* 1.5, eps 20 bp: +/-0.094
(gamma 2: +/-0.075); pi* 0.33, eps 10 bp, gamma 2: +/-0.026; pi* = 1: no band needed (an all-stock position never
needs rebalancing). The Monte Carlo uses a band of 0.10 in exposure, weekly.

### 2.13 Options in a level-2 account (BSM, put-call parity, FTAP, Breeden-Litzenberger, VRP)

- **Put-call parity** (`C - P = S - K e^(-rT)`, Stoll 1969; European, no dividends; BSM: Black and Scholes 1973,
  Merton 1973): a covered call and a cash-secured put at the same strike and expiry have the same payoff, so the account can sell the same variance either way; pick the cheaper fill.
- **Deep in-the-money calls as leverage** (no daily reset, so no L(L-1)/2 drag; the cost is the time value, equal
  by parity to the put at that strike). BSM at sigma 0.55, r 4%, one year: strike 0.5 S costs 0.535 S, delta
  0.946, exposure 1.77 per dollar of capital, time value 1.6% of S; strike 0.7 S costs 0.388 S, delta 0.840,
  exposure 2.16 per dollar, time value 6.1% of S (7.2% per unit of exposure). Whether that beats the fund's carry
  plus drag depends on quoted spreads and implied volatility, which are not on disk.
- **BSM greeks and the variance risk premium** (Carr and Wu 2009): a delta-hedged short option earns about
  `0.5 Gamma S^2 (sigma_implied^2 - sigma_realized^2)` per unit time; covered calls and cash-secured puts sell
  that premium with the equity exposure attached (Israelov and Nielsen 2015 decompose the parts). Single-stock
  variance premiums are small (Driessen, Maenhout and Vilkov 2009); Goyal and Saretto (2009) find
  implied-minus-historical-volatility gaps predict single-stock option returns.
- **FTAP and Breeden-Litzenberger** (Harrison and Kreps 1979, Harrison and Pliska 1981, Delbaen and
  Schachermayer 1994; Breeden and Litzenberger 1978): no arbitrage means prices are expectations under a
  risk-neutral measure Q, and the call curve gives its density `q(K) = e^(rT) d2C/dK2`; trade only where
  a real-world forecast disagrees (buy the option whose P-probability exceeds its Q-probability). The prior round
  did this for ANT and the model failed out of sample.

### 2.14 Market structure (Grossman-Stiglitz, Kyle, square-root impact, leveraged-fund flows)

- Grossman and Stiglitz (1980): prices cannot be fully efficient, but returns to public daily-bar signals should
  be no larger than their cost. Our admissible edges are constraint and cost effects: choosing the cheapest
  vehicle and timing exposure by variance (which needs no information others lack).
- Kyle (1985) lambda and the square-root law (Toth et al. 2011): per $10,000 the impact is below 1 bp in MU, NVDA
  and TSM and up to 69 bp (an upper bound) in thin funds (1.6).
- Cheng and Madhavan (2009): leveraged funds buy `L(L-1) x AUM x r` at the close in the direction of the day's
  move (+2x: 2 AUM r; -2x: 6 AUM r). With AUM as of 2026-12-14 against DEV-end volume (dates mismatched, order of
  magnitude only), a 1% move triggers $37.2M in MU funds (1.64% of daily volume), $50.0M in NVDA (0.16%), $8.7M
  in TSM (0.32%), $0.58M in CRDO (0.18%), $65.1M in TSLA (0.18%), $13.9M in MSTR (0.27%). Evidence on whether
  this moves closing prices is mixed (Shum et al. 2016 yes on volatile days; Ivanov and Lenkey 2018 say flows
  offset it). Prediction: if it matters, it matters most for MU-like names on big down days (the R1 setup).

### 2.15 Statistics (CLT, t, Lo, multiple testing, deflated Sharpe, PBO)

- CLT and t: sums over 21-session blocks are much closer to normal than daily returns (for independent days the
  excess kurtosis falls as 1/n; volatility clustering slows that), so the unit of inference is a t-test on
  independent calendar blocks, never on overlapping windows or event-clustered trades.
- Lo (2002): the s.e. of an annualized Sharpe ratio from monthly blocks is about sqrt(12/n): 0.87 with the 16
  holdout blocks, 0.54 with the 41 DEV blocks, 0.46 with both.
- Minimum detectable effect at |t| = 2 with B blocks: `2 x 12 x sd_block / sqrt(B)` per year; pooling N names
  with average cross-name correlation rho scales it by `sqrt((1 + (N - 1) rho)/N)`: 0.58 (N 20, rho 0.3), 0.72
  (rho 0.5), 0.85 (rho 0.7). Adding DEV blocks to holdout blocks scales by 0.53.
- Holm (1979) for the pre-declared family (Bonferroni is the cruder bound); Benjamini and Hochberg (1995) for
  exploratory lists; Harvey, Liu and Zhu (2016) t >= 3 as the strict bar; the deflated Sharpe ratio (Bailey and
  Lopez de Prado 2014) with the number of DEV variants tried; the probability of backtest overfitting (Bailey,
  Borwein, Lopez de Prado and Zhu) by combinatorially symmetric cross-validation over the variants.

---

## 3. Monte Carlo verification (`sim_switching.py`, seed 20261215)

Model world: daily simple returns `r = m/252 + eps`, eps Gaussian, i.i.d. Student-t (nu 4.5), or GJR-GARCH(1,1)-t
with MU's DEV dynamics (alpha 0.0145, gamma 0.0487, beta 0.9358, nu 4.5); shocks clipped at 12 s.d.; a fund's NAV
is `max(1 + L r - K/252, 0)` each session (a -50% day ends a +2x fund). Carries are the DEV cash-0 medians.

### 3.1 Thresholds (A): simulated crossing points vs theory (3,000,000 draws, common random numbers)

Theory uses the draws' sample variance; "4th" adds skewness and kurtosis terms.

| sigma 0.55 | Gaussian theory -> MC | t(4.5) theory -> MC | GJR-t theory -> MC (4th) |
|---|---|---|---|
| stock > cash | 0.1514 -> 0.1515 | 0.1507 -> 0.1514 | 0.1490 -> 0.1498 (0.1497) |
| +2x > cash | 0.3637 -> 0.3648 | 0.3625 -> 0.3692 | 0.3589 -> 0.3705 (0.3655) |
| +2x > stock | 0.5761 -> 0.5774 | 0.5742 -> 0.5862 | 0.5689 -> 0.5903 (0.5805) |
| -2x > cash (below) | -0.2622 -> -0.2633 | -0.2610 -> -0.2677 | -0.2574 -> -0.2719 (-0.2649) |
| -2x > stock (below) | -0.1244 -> -0.1252 | -0.1237 -> -0.1282 | -0.1220 -> -0.1316 (-0.1268) |
| 50% stock beats stock (below) | 0.2270 -> 0.2272 | 0.2261 -> 0.2273 | 0.2234 -> 0.2249 (0.2248) |

At sigma 0.35 every crossing is within 0.25 points of theory in all three models. At sigma 0.80 the Gaussian
crossings stay within 0.65 points, but fat tails move them a lot: +2x > stock 1.0770 -> 1.1907 (t) and 1.0708 ->
1.2422 (GJR); -2x > cash -0.5962 -> -0.6633 (t) and -0.5920 -> -0.6746 (GJR). The cause is fund wipe-out sessions
(per 3,000,000 draws: t 114 for +2x and 137 for -2x; GJR 200 and 186; at sigma 0.55 GJR 12 and 21). Fat tails
always move the thresholds against the funds.

### 3.2 Optimal exposure (B), sigma 0.55: closed form vs simulated argmax of growth

| m | -0.60 | -0.10 | 0.05 | 0.20 | 0.45 | 0.75 | 1.10 |
|---|---|---|---|---|---|---|---|
| theory e* (Gaussian) | -2.00 | -0.465 | 0.166 | 0.662 | 1.086 | 2.00 | 2.00 |
| MC argmax, Gaussian | -1.999 | -0.465 | 0.166 | 0.662 | 1.085 | 1.999 | 1.999 |
| MC argmax, t | -1.999 | -0.466 | 0.166 | 0.661 | 1.078 | 1.989 | 1.999 |
| MC argmax, GJR-t | -1.943 | -0.471 | 0.168 | 0.666 | 1.085 | 1.915 | 1.994 |
| growth lost using theory, GJR-t | 0.89%/yr | 0 | 0 | 0 | 0 | 1.16%/yr | 0.41%/yr |

(At m -0.10 the cash-0 frame gives e* -0.465; in the T-bill frame e* is -0.27, because the cash-0 frame credits
the -2x fund with T-bill interest.) Rule: shave an all-fund position to about 1.9 under fat tails.

### 3.3 Kelly drawdowns (C), sigma 0.55, m 0.30, 5 years, P(wealth ever <= 50%), frictionless leverage

| phi | exposure | MC Gaussian | reflection, daily (BGK) | continuous | infinite horizon | MC GJR-t |
|---|---|---|---|---|---|---|
| 0.5 | 0.496 | 0.0695 | 0.0686 | 0.0716 | 0.125 | 0.0867 |
| 1 | 0.992 | 0.3653 | 0.3661 | 0.3777 | 0.5 | 0.3760 |
| 2 | 1.983 | 0.7650 | 0.7637 | 0.7763 | 1.0 | 0.7315 |

Growth, theory vs MC (Gaussian): 0.112 vs 0.111 (phi 0.5), 0.149 vs 0.147 (phi 1), 0.000 vs -0.006 (phi 2).

### 3.4 Volatility timing (D): the central question in the model world

GJR-t, sigma 0.55, 4,000 paths x 5 years, carries 0.122 / -0.081, cash 0. "Constant" is the Kelly exposure for
the unconditional variance; "oracle" uses the true conditional variance and trades daily without costs; "EWMA wk"
and "RV21 wk" use EWMA(0.94) or 21-session realized variance, trade weekly at the close only when the target is
more than 0.10 away, and pay 5 bp (stock) and 10 bp (funds) per side. Annual log growth:

| drift, phi | const e | B&H stock | B&H 2x | constant | oracle | EWMA wk | RV21 wk | EWMA wk minus constant | EWMA wk P(ever -50%) |
|---|---|---|---|---|---|---|---|---|---|
| m 0.10, 0.5 | 0.165 | -0.044 | -0.540 | 0.014 | 0.016 | 0.016 | 0.016 | +0.002 | 0.004 |
| m 0.10, 1 | 0.331 | -0.044 | -0.540 | 0.019 | 0.021 | 0.017 | 0.014 | -0.003 | 0.145 |
| m 0.30, 0.5 | 0.496 | 0.157 | -0.138 | 0.116 | 0.134 | 0.136 | 0.137 | +0.021 | 0.118 |
| m 0.30, 1 | 0.992 | 0.157 | -0.138 | 0.157 | 0.169 | 0.153 | 0.141 | -0.004 | 0.337 |
| m 0.60, 0.5 | 0.992 | 0.456 | 0.463 | 0.454 | 0.466 | 0.474 | 0.477 | +0.020 | 0.144 |
| m 0.60, 1 | 1.580 | 0.456 | 0.463 | 0.509 | 0.562 | 0.539 | 0.536 | +0.030 | 0.358 |
| m proportional to v (mean 0.30), 0.5 | 0.496 | 0.155 | -0.140 | 0.115 | 0.108 | 0.104 | 0.104 | -0.010 | 0.142 |
| m proportional to v (mean 0.30), 1 | 0.992 | 0.155 | -0.140 | 0.155 | 0.140 | 0.112 | 0.096 | -0.043 | 0.366 |

B&H 2x: probability of ever losing half 0.93 / 0.80 / 0.52 at m 0.10 / 0.30 / 0.60 (stock: 0.61 / 0.37 / 0.16);
34-36 of 4,000 paths had a fund-ending session. Trading costs of the weekly rules: 0.06-1.04%/yr. At m 0.60 and
full Kelly, the EWMA rule beat B&H 2x by 7.6%/yr on average and over the 5 years on 54% of paths; it beat the
stock by 8.3%/yr.

Noise for the holdout (s.d. of 21-session block differences -> minimum detectable effect at |t| = 2 with 17
blocks, one name): versus constant exposure 0.01-0.10 -> 0.06-0.57/yr; versus B&H stock, for the rules that
differ from it, 0.05-0.14 -> 0.28-0.79/yr; versus B&H 2x 0.11-0.34 -> 0.67-1.96/yr. With the calendar's 16
holdout blocks multiply by 1.03.

### 3.5 Long +2x and long -2x (E), 21 sessions, sigma 0.55, Gaussian AR(1) returns, 200,000 paths

| AR(1) rho, m | mean P&L | identity 2(X^2 - RV) - carry | closed form | VR theory / MC |
|---|---|---|---|---|
| -0.1, 0 | -1.022% | -1.001% | -1.020% | 0.826 / 0.836 |
| -0.1, 0.6 | -0.637% | -0.771% | -0.775% | 0.826 / 0.881 |
| 0, 0 | -0.151% | -0.123% | -0.140% | 1 / 1.010 |
| 0, 0.6 | +0.237% | +0.105% | +0.098% | 1 / 1.055 |
| +0.1, 0 | +0.894% | +0.923% | +0.926% | 1.210 / 1.216 |
| +0.1, 0.6 | +1.284% | +1.142% | +1.159% | 1.210 / 1.260 |

Correlation of P&L with the identity 0.996-0.997; carry 0.171% per block.

### 3.6 Wald's identity (F): -2x fund, m 0, exits at +/-20%, 21-session cap, 400,000 paths

Mean exit time 10.87 sessions; E[log N at exit] -0.02271 (s.e. 0.00036) vs g E[tau] = -0.02296; at the 21-session
cap -0.04437 = 21 g exactly. Target first 42.7%, stop first 42.5%. The exits change time held, not growth per
session.

### 3.7 Estimation error (G), m 0.10, v 0.30, 400,000 draws

| drift t-stat | best shrink theory / MC | plug-in share of max, theory / MC |
|---|---|---|
| 0.5 | 0.200 / 0.200 | -3.00 / -2.99 |
| 1 | 0.500 / 0.500 | 0.00 / -0.001 |
| 2 | 0.800 / 0.800 | 0.750 / 0.749 |
| 3 | 0.900 / 0.900 | 0.889 / 0.889 |

| variance log error s | best shrink theory / MC | unshrunk share theory / MC | shrunk share |
|---|---|---|---|
| 0.20 | 0.942 / 0.942 | 0.957 / 0.957 | 0.961 |
| 0.35 | 0.832 / 0.833 | 0.849 / 0.849 | 0.885 |
| 0.50 | 0.687 / 0.687 | 0.618 / 0.617 | 0.779 |

### 3.8 The identities on actual funds (DEV, `empirical_checks.py`)

- **Vehicle threshold on 40 actual +2x funds** (realized m and v of the stock over each fund's DEV life, pooled
  carry 0.122): the predicted gap `m - 1.5 v - 0.122` against the actual fund-minus-stock log growth: slope 1.086,
  intercept -0.023, R^2 0.969, same sign in 92.5% of funds, median error +0.0013. The fund beat its stock in 32.5%
  of funds; 9 funds had a negative total return against 5 of their stocks. Examples (actual vs predicted, per
  year): MUU -0.384 vs -0.363 (MU m 0.393, v 0.422), MULL -0.255 vs -0.162, NVDL +0.195 vs +0.219, NVDU +0.054 vs
  +0.056, NVDX +0.326 vs +0.357, TSMX -0.059 vs -0.047, TSMU -0.031 vs +0.011, MSTX -0.152 vs +0.203 (its own
  carry was 65%).
- **Long both funds** (26 pairs on MSTR, NVDA, SMCI, TSLA; 301 pair-blocks of 21 sessions): mean -0.90% per block
  (median -2.43%), identity -0.79%, implied carry 1.36%/yr, correlation 0.983; median X^2/RV 0.51 (mean 1.085):
  short-horizon mean reversion in the median block. 20 calendar-month episodes: mean -0.63%, t -0.38. Not
  promising as an unconditional trade.
- **R1 drops** (`r1_vol_check.py`; 10%+ non-earnings drop, $1B volume, QQQ above -2%; simplified earnings
  exclusion, DEV only): 82 events in 25 names; ex-ante EWMA volatility median 1.45 (IQR 1.02-1.84), 60-session
  volatility to day -1 median 1.14, realized volatility of the next 5 sessions median 1.09; stock 5-session mean
  return +5.5% (median +1.6%), mean log return +2.8%; synthetic 2x mean log return -1.1%, 3.95 points worse per
  trade, better than the stock in 46% of events. Kelly with the prior round's drift (+2.8% per 5 sessions, t 2.69,
  shrunk to 1.24/yr) and the ex-ante variance: median exposure 0.29 at half Kelly (fund used in 8.5% of events),
  0.59 at full Kelly (27%).

---

## 4. Theorem -> strategy catalogue

Prior = whether `research/single` already tested or used it. Status today: none tested in this round.

| id | theorem | rule | falsifiable prediction | test on 2022-26 data | prior |
|---|---|---|---|---|---|
| T01 | Kelly / Merton, fractional Kelly | weekly e* from 2.4 with forecast v, prior m, phi 0.5, on the frontier | beats B&H 2x in log growth wherever m < v + K/2; P(-50% in 5y) near the reflection value | K3 in section 5 | no (sizing only) |
| T02 | Ito drag, Avellaneda-Zhang | hold the 2x fund instead of the stock only if m > 1.5v + K | realized fund-minus-stock gap = m - 1.5v - K with slope 1 | replicate 3.8 on holdout funds | yes |
| T03 | Frontier (cost minimization) | reach e in (1, 2] with stock + fund, never fund + cash | stock+fund outgrows fund+cash at the same e by (1 - e/2)K | e = 1.5 pairs on actual funds, per year | no |
| T04 | Three-unit drag of -2x | -2x only with a drift forecast below -K-2/2, sized e = phi(m + K-2/2)/v; all-in only if gamma < -1.5v - K-2/2 | B&H -2x loses to cash in every fund-year unless the stock's realized log growth is below -1.5v - K/2 (a 34-38% fall at sigma 0.55) | identity on inverse funds; count qualifying years | yes (event shorts lost) |
| T05 | Merton myopic with time-varying vol; Moreira-Muir | e_t = c / v_hat_t (cap 2) on the frontier, weekly, band | beats matched constant exposure unless m rises with v | K1 vs B&H stock (matched mean exposure) | no |
| T06 | GARCH / GJR / HAR-RV / EWMA / Parkinson range | choose the v forecast by DEV QLIKE, freeze | ranking holds in the holdout; log-variance R^2 near 0.36 within name | QLIKE by name and block | no (GJR used for paths) |
| T07 | Gayed-Bilello leverage for the long run | 2x fund above the 200-session average, cash below (G1); stock/cash (G1b) | beats B&H 2x in growth and drawdown | G1 vs B&H 2x, G1b vs stock | no |
| T08 | Shannon's demon / Fernholz-Shay | constant 50% stock / 50% cash, rebalanced on a band | beats the stock iff gamma < v/4 | per name-year sign check of the rule vs realized gamma, v | no |
| T09 | Thorp fractional Kelly with estimation error | shrink m by t^2/(1+t^2), v by exp(-1.5 s^2) | shrunk rule beats plug-in out of sample | variant inside K3, decided on DEV | yes (1 - 1/t^2, half Kelly) |
| T10 | Reflection principle / first passage | largest phi with P(-50% in 5y) under tolerance | realized drawdown frequencies match the formula | count -50% drawdowns of K-rules and B&H across names | no |
| T11 | Optional stopping, Wald, Kaminski-Lo | exits for risk only; no target/stop as edge | mean log per trade proportional to mean time held | regress across exit rules on fixed entries | yes |
| T12 | Variance ratio (long both funds) | hold both only if forecast VR - 1 > carry/(2 n s^2) | P&L = 2(X^2 - RV) - carry; unconditional mean <= 0 | DEV done (t -0.38); conditional version on holdout | no |
| T13 | Cheng-Madhavan rebalancing flows | after big moves in names with large fund AUM/volume, expect next-open reversal | reversal grows with flow/volume | needs AUM history; partial test with current AUM on holdout only | no (ANT arithmetic) |
| T14 | Kelly overlay of the R1 event drift | R1 in the stock at e = phi lambda m_R1 / v_hat; fund only if the frontier says so | fund rarely used; stock-only R1 beats fund R1 | DEV facts in 3.8; holdout not clean (R1 chosen on data through 2026) | no (R1 itself yes) |
| T15 | Put-call parity, BSM | CC == CSP; deep-ITM calls as drag-free leverage | parity holds within spreads; deep-ITM carry below fund carry + drag | forward chain snapshots | yes (ANT vehicles) |
| T16 | Variance risk premium | sell CC/CSP when implied exceeds forecast by a margin | CC beats stock in those months | forward snapshots | yes (ANT IV = forecast; H_VOL failed) |
| T17 | FTAP, Breeden-Litzenberger | trade options where P and Q densities disagree | P-model tail probabilities calibrated better than Q | forward snapshots | yes (failed OOS) |
| T18 | Embedded leverage (Frazzini-Pedersen) | avoid buying embedded leverage unless capital binds | fund carry exceeds financing by a premium | carry vs a T-bill series | yes (cost) |
| T19 | Grossman-Stiglitz | admit only edges explained by cost or constraint | no public-signal strategy passes Holm out of sample | meta-count across the family | yes (admissibility) |
| T20 | Kyle, square-root impact | size limit Q <= V (cost/(Y sigma))^2 per fund | fills near NAV +/- half spread | live fill log | yes (flows) |
| T21 | CLT, t, Bonferroni/Holm/BH, Harvey-Liu-Zhu | Holm over the pre-declared family; t >= 3 strict | | section 5 | yes |
| T22 | Deflated Sharpe, PBO | DSR with DEV variant count; PBO by CSCV | | section 5 | yes |
| T23 | Lo (2002) Sharpe error | report SR with s.e. sqrt(12/n) | | section 5 | yes |
| T24 | Skewness of single stocks (Bessembinder 2018) | prior m shrunk toward 0; B&H 2x judged by median outcome | median B&H 2x growth below median stock growth | DEV: fund beat stock in 32.5% of funds | no |
| T25 | No-trade band (Gerhold et al. 2014) | rebalance only outside pi* +/- band | banded rule nets more than unbanded after costs | variant on DEV | no |

---

## 5. The central question: a test design to pre-declare

**Question.** Does growth-optimal (Kelly) exposure with forecast volatility, implemented through stock, +2x fund
and cash, beat buy-and-hold of the stock and of the 2x fund out of sample after costs?

**Decomposition.** Kelly exposure = level (set by the prior m, not forecastable) x timing (set by the variance
forecast, forecastable). A comparison with B&H stock mostly measures the level (a bet on the realized drift of
the period); the test of the theory is the timing part. So the family separates them.

**Universe and data.** Names with an actual +2x fund trading from 2025-07-01 through 2026-11-27 (closures and
leverage-change dates from `letf_pairs.csv`); all names in DEV for calibration. Names whose fund started later
get a synthetic fund, reported separately and flagged. Synthetic funds use the cash-0 DEV medians (12.2% +2x;
-2x not used by these rules), with the brief's 11.8% as a sensitivity.

**Trading.** Decisions every 5th session at the close, using returns through that close; trade at that close if
the target differs from the held exposure by more than 0.10; stock 5 bp per side, funds actual closes plus 10 bp
per side; cash 0. Holdings on the frontier (2.3) with b = 1 per name sleeve.

**Strategies (frozen on DEV before the holdout read):**
- K1 vol-managed (Moreira-Muir scale per name): `e_t = min(c_i / v_hat_t, 2)`, with `c_i` the name's DEV
  harmonic-mean variance forecast, so its mean DEV exposure is 1 before the cap; names with under 252 DEV
  sessions use the trailing 252-session value at each decision (causal), flagged.
- K3 half Kelly: `e_t = e*(m_hat = 0.10, v_hat_t, phi = 0.5)` from 2.4 (prior m 0.10 for every name; it never
  holds the fund, because m_hat < K2).
- G1 Gayed-Bilello: 2x fund when the stock closes above its 200-session average, else cash; G1b: stock / cash.
- Benchmarks: B&H stock, B&H actual 2x fund, constant exposure equal to K1's DEV mean (about 1).
- v_hat: the best of EWMA(0.94; the RiskMetrics 1996 daily decay), GJR-GARCH(1,1)-t (fitted on DEV per name, pooled parameters where history is
  short), HAR-RV (Corsi 2009) on daily squared returns and on the Parkinson (1980) high-low range, chosen by pooled DEV QLIKE
  (Patton 2011) and frozen.

**Hypotheses (one Holm family of six):** H1 K1 > B&H stock (timing at matched exposure); H2 K3 > B&H 2x;
H3 K1 > B&H 2x; H4 K3 > B&H stock; H5 G1 > B&H 2x; H6 G1b > B&H stock. Unit: the calendar block of 21
sessions; statistic: the cross-name average of per-name log-growth differences per block; t across the 16
holdout blocks. "Tested" needs Holm-adjusted |t| >= 2 (16 >= 12 blocks); report DSR with the DEV variant count
and PBO over the DEV variants. The vehicle-cost contrast (T03) and the identity (T02) are reported as
measurements, not hypotheses.

**Power and expectations** (`derived_numbers.py` items 11-12: the 3.4 runs and the growth formula at sigma 0.55,
carry 0.122, cash 0):
- K3 holds 0.41 / 0.25 / 0.17 / 0.10 / 0.08 of the sleeve at sigma 0.35 / 0.45 / 0.55 / 0.70 / 0.80 and never the
  fund: at sigma 0.55 half Kelly enters the fund only above m 0.73 (full Kelly above 0.42), and the prior is
  0.10. With an honest drift prior, Kelly's answer for these names is stock plus cash.
- H2 and H4 therefore measure the holdout's realized drift, not the theory: K3 minus B&H 2x is +54 / +17 /
  -38%/yr at m 0.10 / 0.30 / 0.60 (break-even m 0.39); K3 minus the stock is +6 / -10 / -35%/yr (break-even 0.18).
- H3 (K1 minus B&H 2x) is about `1.5 v + K2 - m` plus the timing effect: +48 / +28 / -2%/yr (break-even m 0.58).
  In the Monte Carlo the weekly rules made +28 to +29%/yr at m 0.30, +1.1 to +1.4%/yr at m 0.60, and +24 to
  +25%/yr when m rises with v.
- H1 (K1 minus the stock) is the test of the timing claim: -1.6 to +2.0%/yr for the weekly EWMA/RV21 rules at
  mean exposure near 1 if the drift is constant, -4.3 to -5.9%/yr if it rises with the variance.
- Minimum detectable effects (|t| = 2, 16 holdout blocks, 20 names pooled at cross-name correlation 0.3-0.7):
  H1 0.22-0.43/yr, H2 1.15-1.69/yr, H3 0.80-1.25/yr, H4 0.45-0.67/yr (one name alone: 0.37-0.51, 1.98-2.00,
  1.38-1.47, 0.77-0.80).

So the holdout cannot decide H1-H4 at the effects the model predicts. It can only catch gross failures: timing
that costs more than about 22-43%/yr, or a 2x fund that beats K1 by more than about 80-125%/yr. A null on H1 is
the expected outcome even if the theory is right. The answer to the central question rests on the derivation,
the DEV identities (3.8) and a forward log, not on a 2025-26 backtest. The orchestrator may add DEV as a second
read for the rules with nothing fitted on DEV (G1, G1b), labelled in-sample for this round.

**What would falsify the theory here:** H1 significantly negative (timing hurts: m rises with v in these names);
the realized fund-minus-stock gap departing from `m - 1.5v - K` (slope far from 1) in the holdout; K-rules'
drawdown frequencies far above the reflection formula.

---

## 6. Not testable on the data on disk; forward plan

- Options rules (T15-T17): need dated option-chain snapshots (bid, ask, implied volatility); a forward log with
  the parity check, the deep-ITM carry and IV minus forecast RV per name is the only route.
- Rebalancing flows (T13): need AUM or shares-outstanding history and intraday prices.
- Spreads: daily bars cannot measure them at these volatilities (1.6); log quotes at decision times.
- A T-bill series would remove the cash-frame artifact (1.2).

---

## 7. Flags for the orchestrator

1. **Synthetic-fund cost frame.** The brief's synthetic funds (11.8% / 14.9%, cash 0) mix frames: in the cash-0
   frame the +2x carry is 12.2% (DEV) to 15.8% (prior round, converted) and the -2x carry is -8.1% (DEV) to 2.9%.
   The brief's -2x synthetic is 12-23 points/yr too expensive; its +2x synthetic is 0.4-4.0 points too cheap.
   The other member's `code/vehicle_breakeven.py` uses 0.118 / 0.149 with cash 0 (same issue; not edited here).
2. **The -2x "positive carry"** in cash 0 is embedded T-bill interest; no strategy should get credit for holding
   -2x funds as quasi-cash (3.2 note).
3. **R1 overlaps this round's holdout**: R1 was selected on data through 2026, so an R1-based holdout test is not
   clean out of sample.
4. **The 25% cap**: read on capital, b = 0.25 of the book and the fund is the only way to exposure above 0.25;
   read on exposure, the fund is never needed. The owner should say which.
5. **Wipe-out and closure risk** of daily-reset funds is real (1.5) and fund closures are in the pairs table;
   a backtest must floor NAVs and handle closures.
6. **The Monte Carlo is a model world**: GJR-t returns, constant or variance-proportional drift, no jumps beyond t
   tails, no drift regimes.

---

## 8. Files and reproduction

Scratch root: `/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/levered`;
DATA = `.../scratchpad/ant`. All scripts: `OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I ...`.

| script | inputs | outputs |
|---|---|---|
| `code/sim_switching.py OUT_JSON --paths 4000 --years 5 --seed 20261215 --kp 0.122 --km -0.081` | none | `results/sim_switching.json` (110 s) |
| `code/measure_inputs.py PANEL PAIRS OUT_JSON` | panel, pairs | `results/measured_inputs_dev.json`, `fund_carry_dev.csv`, `garch_dev.csv` |
| `code/empirical_checks.py PANEL PAIRS OUT_JSON` | panel, pairs | `results/empirical_checks_dev.json`, `empirical_checks_dev_threshold_funds.csv` |
| `code/liquidity_check.py PANEL PAIRS OUT_JSON OUT_CSV` | panel, pairs | `results/liquidity_check_dev.json`, `.csv` |
| `code/r1_vol_check.py PANEL CORE PAIRS EARNINGS OUT_JSON` | panel, core, pairs, earnings | `results/r1_vol_check_dev.json` |
| `code/derived_numbers.py PANEL MEASURED_JSON OUT_JSON SIM_JSON` | session dates only, DEV inputs, `results/sim_switching.json` | `results/derived_numbers.json` |

No script reads holdout prices; `derived_numbers.py` reads only the session dates to count holdout blocks.

---

## References

- Abdi, F., Ranaldo, A. (2017). A simple estimation of bid-ask spreads from daily close, high, and low prices. RFS
  30(12). https://doi.org/10.1093/rfs/hhx084
- Ang, A., Hodrick, R., Xing, Y., Zhang, X. (2006). The cross-section of volatility and expected returns. JF
  61(1). https://doi.org/10.1111/j.1540-6261.2006.00836.x
- Avellaneda, M., Zhang, S. (2010). Path-dependence of leveraged ETF returns. SIAM J. Financial Math. 1.
  https://doi.org/10.1137/090760805
- Bailey, D., Lopez de Prado, M. (2014). The deflated Sharpe ratio. JPM 40(5). https://doi.org/10.3905/jpm.2014.40.5.094
- Bailey, D., Borwein, J., Lopez de Prado, M., Zhu, Q. The probability of backtest overfitting.
  https://ssrn.com/abstract=2326253
- Benjamini, Y., Hochberg, Y. (1995). Controlling the false discovery rate. JRSS-B 57(1).
  https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Bessembinder, H. (2018). Do stocks outperform Treasury bills? JFE 129(3). https://doi.org/10.1016/j.jfineco.2018.06.004
- Black, F., Scholes, M. (1973). The pricing of options and corporate liabilities. JPE 81(3). https://doi.org/10.1086/260062
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. J. Econometrics 31(3).
  https://doi.org/10.1016/0304-4076(86)90063-1
- Breeden, D., Litzenberger, R. (1978). Prices of state-contingent claims implicit in option prices. J. Business
  51(4). https://www.jstor.org/stable/2352653
- Broadie, M., Glasserman, P., Kou, S. (1997). A continuity correction for discrete barrier options. Math. Finance
  7(4). https://doi.org/10.1111/1467-9965.00035
- Carr, P., Wu, L. (2009). Variance risk premiums. RFS 22(3). https://doi.org/10.1093/rfs/hhn038
- Cederburg, S., O'Doherty, M., Wang, F., Yan, X. (2020). On the performance of volatility-managed portfolios. JFE
  138(1). https://doi.org/10.1016/j.jfineco.2020.04.015
- Chacko, G., Viceira, L. (2005). Dynamic consumption and portfolio choice with stochastic volatility. RFS 18(4).
  https://doi.org/10.1093/rfs/hhi035
- Cheng, M., Madhavan, A. (2009). The dynamics of leveraged and inverse exchange-traded funds. JOIM 7(4).
  https://joim.com/dynamics-leveraged-inverse-exchange-traded-funds
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. J. Fin. Econometrics 7(2).
  https://doi.org/10.1093/jjfinec/nbp001
- Cover, T. (1991). Universal portfolios. Math. Finance 1(1). https://doi.org/10.1111/j.1467-9965.1991.tb00002.x
- Delbaen, F., Schachermayer, W. (1994). A general version of the fundamental theorem of asset pricing. Math.
  Annalen 300. https://doi.org/10.1007/BF01450498
- Driessen, J., Maenhout, P., Vilkov, G. (2009). The price of correlation risk. JF 64(3).
  https://doi.org/10.1111/j.1540-6261.2009.01462.x
- Fernholz, R., Shay, B. (1982). Stochastic portfolio theory and stock market equilibrium. JF 37(2).
  https://www.econbiz.de/Record/stochastic-portfolio-theory-and-stock-market-equilibrium-fernholz-robert/10005302524
- Frazzini, A., Pedersen, L. (2022). Embedded leverage. RAPS 12(1). https://www.nber.org/papers/w18558
- Gayed, M., Bilello, C. (2016). Leverage for the long run. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2741701
  (summary: https://www.cxoadvisory.com/volatility-effects/leveraging-the-u-s-stock-market-based-on-sma-rules/)
- Gerhold, S., Guasoni, P., Muhle-Karbe, J., Schachermayer, W. (2014). Transaction costs, trading volume, and the
  liquidity premium. Finance Stoch. 18(1). https://doi.org/10.1007/s00780-013-0210-y (https://arxiv.org/abs/1108.1167)
- Glosten, L., Jagannathan, R., Runkle, D. (1993). On the relation between the expected value and the volatility of
  the nominal excess return on stocks. JF 48(5). https://doi.org/10.1111/j.1540-6261.1993.tb05128.x
- Goyal, A., Saretto, A. (2009). Cross-section of option returns and volatility. JFE 94(2).
  https://doi.org/10.1016/j.jfineco.2009.01.001
- Grossman, S., Stiglitz, J. (1980). On the impossibility of informationally efficient markets. AER 70(3).
  https://www.jstor.org/stable/1805228
- Harrison, J., Kreps, D. (1979). Martingales and arbitrage in multiperiod securities markets. JET 20(3).
  https://doi.org/10.1016/0022-0531(79)90043-7
- Harrison, J., Pliska, S. (1981). Martingales and stochastic integrals in the theory of continuous trading. SPA
  11(3). https://doi.org/10.1016/0304-4149(81)90026-0
- Harvey, C., Liu, Y., Zhu, H. (2016). ... and the cross-section of expected returns. RFS 29(1).
  https://doi.org/10.1093/rfs/hhv059
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scand. J. Stat. 6(2).
  https://www.jstor.org/stable/4615733
- Israelov, R., Nielsen, L. (2015). Covered calls uncovered. FAJ 71(6). https://doi.org/10.2469/faj.v71.n6.1
- Ito's lemma: https://en.wikipedia.org/wiki/It%C3%B4%27s_lemma
- Ivanov, I., Lenkey, S. (2018). Do leveraged ETFs really amplify late-day returns and volatility? JFM 41.
  https://doi.org/10.1016/j.finmar.2018.09.001
- J.P. Morgan/Reuters (1996). RiskMetrics Technical Document, 4th ed.
  https://www.msci.com/research-and-insights/paper/1996-riskmetrics-technical-document
- Kaminski, K., Lo, A. (2014). When do stop-loss rules stop losses? JFM 18. https://doi.org/10.1016/j.finmar.2013.07.001
- Kelly, J. (1956). A new interpretation of information rate. Bell System Tech. J. 35(4).
  https://doi.org/10.1002/j.1538-7305.1956.tb03809.x
- Kyle, A. (1985). Continuous auctions and insider trading. Econometrica 53(6). https://doi.org/10.2307/1913210
- Lo, A. (2002). The statistics of Sharpe ratios. FAJ 58(4). https://doi.org/10.2469/faj.v58.n4.2453
- Lo, A., MacKinlay, C. (1988). Stock market prices do not follow random walks. RFS 1(1). https://doi.org/10.1093/rfs/1.1.41
- Merton, R. (1969). Lifetime portfolio selection under uncertainty. REStat 51(3). https://doi.org/10.2307/1926560
- Merton, R. (1971). Optimum consumption and portfolio rules in a continuous-time model. JET 3(4).
  https://doi.org/10.1016/0022-0531(71)90038-X
- Merton, R. (1973). Theory of rational option pricing. Bell J. Econ. 4(1). https://doi.org/10.2307/3003143
- Moreira, A., Muir, T. (2017). Volatility-managed portfolios. JF 72(4). https://doi.org/10.1111/jofi.12513
- Optional stopping theorem: https://en.wikipedia.org/wiki/Optional_stopping_theorem ; Wald's equation:
  https://en.wikipedia.org/wiki/Wald%27s_equation ; reflection principle:
  https://en.wikipedia.org/wiki/Reflection_principle_(Wiener_process)
- Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. J. Business
  53(1). https://doi.org/10.1086/296071 (https://econpapers.repec.org/RePEc:ucp:jnlbus:v:53:y:1980:i:1:p:61-65)
- Patton, A. (2011). Volatility forecast comparison using imperfect volatility proxies. J. Econometrics 160(1).
  https://doi.org/10.1016/j.jeconom.2010.03.034
- Samuelson, P. (1979). Why we should not make mean log of wealth big though years to act are long. JBF 3(4).
  https://econpapers.repec.org/RePEc:eee:jbfina:v:3:y:1979:i:4:p:305-307
- Shum, P., Hejazi, W., Haryanto, E., Rodier, A. (2016). Intraday share price volatility and leveraged ETF
  rebalancing. Review of Finance 20(6). https://ideas.repec.org/a/oup/revfin/v20y2016i6p2379-2409..html
- Stoll, H. (1969). The relationship between put and call option prices. JF 24(5).
  https://doi.org/10.1111/j.1540-6261.1969.tb01694.x
- Thorp, E. (2006). The Kelly criterion in blackjack, sports betting and the stock market. Handbook of Asset and
  Liability Management 1. https://doi.org/10.1016/S1872-0978(06)01009-X
- Toth, B., et al. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. PRX 1.
  https://doi.org/10.1103/PhysRevX.1.021006
