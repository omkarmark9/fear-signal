# KT1, the options kill test: does σ̃ pick cheap straddles? (pre-registration)

Written 2026-12-08, **before any option price for this test was collected**.
The only option prices seen so far are H_VOL's: 10 other names
(AMD, MU, INTC, QCOM, AMAT, ORCL, PLTR, CRM, TSM, MSFT), none of which is
in this sample. Code: `research/options/kill.py`; unit tests:
`research/options/test_kill.py` (synthetic data only).

## Why this test

H_VOL (`research/trading/v2/H_VOL.md`) bought at-the-money straddles on 10
names, 28 days before each monthly expiry, 2024-02 to 2026-11. Straddles
bought when model 1's forecast σ̃ was at or above implied volatility (IV)
beat the rest by +14.5 points on dev (p 0.053, a near miss) and +27.6
points in 2026.

The owner's objection: that comparison pooled all months, so it cannot
separate **skill** from **regime**. Long volatility paid in general in
2024–26 (realized volatility ran above implied), and σ̃ sat above IV more
often in the months when it paid. A rule that only rode that regime would
look the same.

**The planning check** (on H_VOL's 10 names, so in-sample and already seen;
it shaped this design and is not evidence). Compared only within the same
expiry month:
- the threshold rule's difference was +18.2 points over all 34 months
  (month bootstrap p 0.023), +9.6 on dev alone (p 0.14);
- the mean within-month rank correlation between log(σ̃/IV) and the net
  straddle return was +0.137 on all pairs and +0.125 on pairs with no
  earnings in the option's life.

So the lead is not obviously a regime artefact. KT1 tests it once, on 30
new names, within months.

## The rule (fixed now)

For each standard monthly expiry:
1. On the **signal day**, compute x = log(σ̃_tot / IV_tot) for each name
   (below).
2. Among names with **no earnings reaction session** between the signal
   day and expiry, rank by x.
3. Buy the at-the-money straddle of the **top third** at the **trade day's**
   close: one call and one put at the same strike, as two single-leg
   orders (options level 2 allows nothing else).
4. Hold to expiry.

There is no parameter search. The 28-day entry, the at-the-money strike,
the one-day signal lag, the terciles and κ are all fixed here.

## Sample (fixed now)

**Names (30).** The 30 most liquid eligible universe names, by median daily
dollar volume of the stock from 2024-01-01 to 2025-12-31
(`data/raw/trade_ohlcv.parquet`). A name is eligible if:
- it is not one of H_VOL's 10;
- its operating company traded by 2023-06-30 (the universe's
  `trade_start` overrides earlier shell rows), so σ̃'s 126-session scale
  exists by the first signal day;
- it trades through 2026-11-20;
- Yahoo's split history (fetched 2026-12-08,
  `data/raw/options_kill/corp_actions_yahoo.json`) shows no split, reverse
  split or spin-off ratio from 2023-12-01 to 2026-11-30. Such events adjust
  option contracts, and the stored closes are split-adjusted, so strikes
  would not line up. This drops NVDA, AVGO, SMCI, LRCX, PANW, ANET, APH,
  KLAC (2026), NOW (2025), CRWD (2026), WDC (Sandisk spin-off), FLEX, MOD,
  POWL and SNDK;
- no dividend in that window is special (more than 3× the name's median
  dividend, or more than 2% of the price). This drops BABA, which paid an
  extraordinary dividend in 2024.

The result, in liquidity order:

TSLA, AAPL, AMZN, META, GOOGL, ADBE, APP, ASML, CSCO, MRVL, INTU, IBM, SNOW,
DELL, VRT, VST, ETN, CEG, SNPS, DDOG, WDAY, CDNS, MPWR, MDB, EQIX, ZS, NET,
BIDU, PWR, STX.

`kill.select_names` reproduces this list from the two files, and the read
refuses to run if it no longer does.

**Expiries (34).** The standard monthly expiry (third Friday, or the
session before it when that is a holiday), 2024-02 through 2026-11, as
H_VOL.

**Trade day.** The last session at least 28 calendar days before expiry,
as H_VOL.

**Signal day.** The session before the trade day. This is new. H_VOL used
the same closing prices for both the sort (IV) and the return's
denominator, so a stale or noisy print made a straddle look cheap and also
inflated its measured return, which biases towards finding an effect
(H_VOL review HV-9). With the lag, the signal-day prices only rank; the
trade-day prices only price the trade.

**Contracts.** Strike candidates come from the signal-day close S, nearest
first, lower strike first on ties:
- H_VOL's round(S/g)·g for g in {0.5, 1, 2.5, 5, 10};
- plus the strikes just below and just above S on the 5, 10 and 25 grids.

The strike used is the **first candidate whose call and put both have a
real daily bar on both the signal day and the trade day**. A real bar has
`interpolated` not true and a close above 0.01, which is H_VOL's amendment 1
applied at the signal day. A strike the exchange listed later therefore
cannot be chosen. If no candidate qualifies, the pair is excluded and
counted as `not_listed_at_signal`.

**Earnings.** A pair has earnings in its life if the name has an earnings
**reaction session** in (signal day, expiry], from the v2 calendar
(`data/raw/earnings_calendar.json`, fetched 2026-11-28; the same mask as
H_VOL's secondary). σ̃ knows nothing about earnings, while IV prices them,
so the primary sample is the pairs without earnings. Using actual report
dates is a small look-ahead: at 28 days out, a date is usually scheduled
but not always confirmed. The paper test, if any, uses the calendar as
known on its signal day.

From the task list and the calendar alone (no option prices), 688 of the
1,020 name-months have no earnings in life. That is 10 to 30 per month,
fewer in the reporting months (February, May, August, November).

## Quantities

- **IV**: the mean of the call's and the put's Black–Scholes implied
  volatility from their signal-day closes, using r = 4%, no dividend yield,
  T = calendar days from the signal day to expiry / 365, and S = the
  signal-day close (as H_VOL). A pair whose price breaks the no-arbitrage
  bounds is excluded and counted.
- **σ̃_tot** = κ₂₀ · σ̃(h), with h the sessions after the signal day up to
  and including expiry. σ̃ uses point-in-time probabilities and refits.
  κ₂₀ = 0.9516, the dev calibration H_VOL declared; it is not refitted.
- **IV_tot** = IV · √T.
- **x** = log(σ̃_tot / IV_tot). A rank within a month does not depend on
  κ, which H_VOL's review showed the threshold rule is sensitive to (HV-2).
- **Net straddle return** (costs below):
  (max(|S_T − K| − f·(C+P)/2, 0) − (1+f)(C+P)) / ((1+f)(C+P)).
  C and P are the trade-day closes, K the strike, and S_T the raw close on
  the expiry session.
- **RV_tot** = √(Σ r²) of daily log returns after the signal day through
  expiry (secondary only).

## Costs (fixed now)

- **Entry.** Each leg is bought at its trade-day close plus a half-spread
  of f times that close.
- **Exit.** At expiry the in-the-money leg is sold at intrinsic value minus
  the same dollar half-spread, f·(C+P)/2, or abandoned if that is negative.
  The other leg expires worthless. Selling before the close also avoids
  exercise: one exercised contract on these names needs about $4,500 (CSCO
  at its low) to $200,000 (ASML at its high) of buying power, which a
  $10,000 account does not have.
- **f** is the name's quoted half-spread as a fraction of the midpoint:
  the mean over the at-the-money call and put of (ask − bid)/(ask + bid),
  floored at 0.5%.
- **The snapshot.** f is measured once, after this document is committed,
  from Robinhood quotes (`get_option_quotes`). It uses the 2027-01-15
  expiry, between 10:30 and 15:30 ET on the first full session after the
  commit, at the listed strike nearest the last close. The calls are copied
  from that session's transcript into `data/raw/options_kill/cost_quotes.jsonl`.
  A name without a usable quote takes the widest f any other name showed.
- **Fees.** Robinhood charges no commission. Regulatory fees of a few cents
  per contract are below 0.1% of these premiums and are ignored.
- **Sensitivity (reported).** Zero cost; H_VOL's flat 5% round trip; twice
  the snapshot f.

Measuring spreads in December 2026 and applying them to 2024–26 is an
approximation. Spreads move with volatility, and the floor and the 2×
column bound the error.

## The test (fixed now)

**Primary statistic: P1, the within-month rank correlation.**
- For each expiry month with at least 6 primary pairs, compute the
  Spearman correlation between x and the net return across names.
- Average the months, weighting each by n − 1 (the inverse of a rank
  correlation's null variance).
- Compute a one-sided p-value with a null-centred bootstrap over months:
  B = 20,000, seed 0, p = (1 + #{d* − d ≥ d}) / (1 + B).

The correlation is computed within each month, so a regime that lifts or
sinks every straddle in a month cannot produce it.

**KT1 passes only if all three hold:**
- **P1**: the weighted mean rank correlation is above zero, with p < 0.05.
- **P2**: the top third's mean net return is above zero under the snapshot
  costs (equal weight per straddle within a month, then per month). The
  account can only buy straddles, not sell them, so a ranking that never
  makes money is not usable.
- **P3**: the top-third-minus-bottom-third spread is above zero (same
  weighting).

If fewer than 20 months are countable, KT1 is **inconclusive**, which is not
a pass.

**What follows.**
- **Pass**: step 2, a forward paper test from the 2027-01-15 expiry
  (signal day 2026-12-17, trade day 2026-12-18). It is designed separately
  and committed before its signal day. No money is involved without the
  owner's explicit instruction.
- **Fail or inconclusive**: the options lead is retired. No variant (other
  thresholds, horizons, strikes, names or cost models) is tried on this
  data.

**Power** (planning, from the counts above and H_VOL's month-to-month
dispersion). The standard error of P1's mean is about 0.04. The one-sided
chance of passing P1:

| true mean rank correlation | 0.05 | 0.075 | 0.10 | 0.125 (H_VOL's in-sample) |
|---|---|---|---|---|
| chance of passing P1 | about 0.36 | about 0.61 | about 0.82 | about 0.94 |

An effect half the in-sample size would be missed about half the time. A
fail therefore says that the edge, if any, is too small to see in 30 names
× 34 months; that is also too small to bet a small account on.

**Affordability (a known limit).** A 28-day at-the-money straddle costs
roughly 0.8 · IV · √T · S per share. On the highest-priced names that is
more than a $10,000 account: ASML near $2,000 at 40% IV is about $17,000 a
contract. KT1 tests whether the signal works on all 30 names. A paper test
would also have to show it works on the contracts the account can afford.

## Secondary analyses (reported, never decide)

- **S1**: the same rank correlation on all pairs, earnings included.
- **S2**: on all pairs, with the correlation computed within each (month,
  earnings status) cell, so that earnings cannot drive the ranking.
- **S3**: earnings pairs only.
- **S4**: H_VOL's threshold rule (σ̃_tot ≥ IV_tot), four ways:
  - within months, on the primary sample;
  - within months, on all pairs (month-fixed-effects weights);
  - H_VOL2's pooled difference;
  - H_VOL3's high-group mean.
- **S5**: H_VOL1's regression of log RV on log IV and log σ̃, clustered by
  month.
- **S6**: within months after removing each name's own mean, which
  separates timing from a fixed preference for some names.
- **S7**: the same-day signal (H_VOL's convention), to show what the lag
  changes.
- **S8**: dev expiries (to 2025-12) and 2026 separately.
- **S9**: the money conditions under each cost model.

Also reported:
- the return distribution (quantiles, and the share losing more than 90%);
- the months in which the top third made money;
- exclusions by reason;
- the median put-call parity residual.

## Data collection (fixed now)

- **Task list.** `kill.py tasks` writes `data/raw/options_kill/tasks.json`
  (1,020 tasks). It needs stock closes only, and is written and hashed
  before collection:
  - tasks.json: SHA-256 `0ce499ec47970c6f62f5de98cb6025a38f24286d8bf0415e3ea313f95da0e5f7`;
  - corp_actions_yahoo.json: SHA-256 `8eaf9167e1c6631323fd9fe0fb44e5316fb76ff1b32b6ccf95cb0fdf8e59c0d8`.
- **Collection.** Background agents may call only
  `get_option_instruments` and `get_option_historicals`, never an order,
  account, watchlist or alert tool:
  - each candidate strike is looked up with `state = expired`;
  - daily bars are requested from the signal day to the day after the
    trade day.

  The agents write no files and compute nothing.
- **Extraction.** `kill.py extract` copies every call's input and result
  from the agents' transcripts into `data/raw/options_kill/calls.jsonl`. No
  price is retyped.
- **Strike rule.** `kill.build_records` applies the rule in code. Where a
  nearer candidate was not yet checked, the pair is `unchecked`, and a
  follow-up pass collects it. The read refuses while any pair is
  unchecked.
- **Lock.** `kill.py lock` writes `research/options/inputs_lock.json`, the
  SHA-256 of the task list, the calls, the corporate-action file and the
  cost quotes. It is committed before the read, and the read refuses if any
  hash differs.
- **Storage.** Vendor prices are never committed. `outputs/options/` holds
  the result and per-pair derived quantities only.

## Run discipline

- `kill.py read` runs once and logs its start and end in
  `outputs/options/KILL_RUNLOG.md`.
- It refuses if research/options or src/fearsignal has uncommitted changes.
- A second read needs a logged reason, and both results are reported.
- Nothing in src/fearsignal changes: `hvol.py`, `options.py` and
  `protocol.py` are imported read-only.

## Amendment 1 and corrections (logged 2026-12-09, before the read)

Added after the commit above, before the cost snapshot and before any
option price, return or derived quantity was seen. Only the bar-structure
counts logged in `LOG.md` had been seen, such as the 11 legs with an
unchanged close. The text above stays as committed. The reasons are in `LOG.md`, entry "2026-12-09, Amendment 1
adopted as reporting only".

- **The decision is unchanged.** KT1 passes on P1, P2 and P3 as declared
  above, with the 20-month rule. A draft that would also have required a
  two-way clustered test, and dropped pairs with carried-forward bars, was
  withdrawn before the read.
- **Three reported checks** are added. Each runs on the primary sample.
  None can change the decision. An error in one is recorded in its place
  and touches neither the others nor the decision.
  - **S10, equal closes.**
    - Counts of pairs with one or both legs closing at the same price on
      the signal and trade days. A leg whose trade-day bar reports a
      volume above zero is not counted.
    - Counts of pairs whose trade-day bar looks carried forward, and of
      legs whose trade-day bar has a volume field.
    - P1, P2 and P3 recomputed without the pairs with an equal close.
  - **S11, two-way clustered t.** It uses P1's estimate with a
    cluster-robust t by expiry month and by name (Cameron, Gelbach and
    Miller 2011).
    - The variance is V_month + V_name − V_pair, each one-way part with a
      G/(G − 1) factor, floored at the larger one-way variance.
    - It uses t with min(G_month, G_name) − 1 degrees of freedom.
  - **S12, name bootstrap.**
    - P1's estimate with a null-centred bootstrap over the 30 names,
      months fixed, with B = 20,000 and seed 0. Because months stay fixed,
      its p reflects clustering by name only; S11 allows for both.
    - The range of P1's estimate with each name, and each month, left out
      in turn.
- **Labels on a pass.** These set what the step-2 paper test must check
  and never change the decision.
  - **`name_driven`** applies when S11's or S12's one-sided p is 0.05 or
    more, or S6's estimate is 0 or below. The paper test then reports
    results by name.
  - **`equal_close_sensitive`** applies when the pass does not survive
    without the pairs with an equal close, meaning the reduced sample fails
    or is inconclusive. The paper test then takes its prices from quotes.
- **Correction ("Costs", exit).** "Which a $10,000 account does not have"
  is wrong at the low end.
  - After buying a straddle, the account still holds about $9,000. That is
    enough to exercise a call on a stock below about $90.
  - Robinhood tries to exercise any long option $0.01 or more in the money
    at expiry, if the account has the buying power (calls) or the shares
    (puts). Sources: `PRIMER.md` section 4, from
    https://robinhood.com/us/en/support/articles/expiration-exercise-and-assignment/.
  - The exit rule does not change: the in-the-money leg is sold before the
    close, and KT1 never assumes exercise. The step-2 paper test is meant
    to sell in-the-money legs by about 15:15 ET.
- **Wording ("Quantities", IV).** "Breaks the no-arbitrage bounds" means
  that the implied-volatility inversion has no solution: the price is not
  strictly between the Black–Scholes prices at 0.01% and 500% volatility
  (`options.implied_vol`). For 28-day at-the-money options this matches
  the no-arbitrage bounds in practice.
