# Single-stock event study: pre-registration (ANT and its 2x funds)

Written 2026-12-14, before any panel price data was downloaded or any event-window return was computed.
Nothing below may change after the first panel result is computed, except by a dated amendment
appended at the end that states what changed and why.

## 0. Question and decision rule

**Question.** Is there a positive-expectancy rule for trading one stock, Anthropic (ANT), with its
2x long fund (ANUU), its 2x inverse fund (ANDD) and its listed options (long calls and puts, covered
calls, cash-secured puts; no spreads, no short sales), around its scheduled events through 2027-02-28?
For any view, which vehicle and size maximize expected log growth?

**Evidence.** ANT has 17 sessions of history, so every effect is estimated on 2022-01-03 to
2026-12-11 analog panels: US IPOs with proceeds of $1B or more ($0.5-1B as a robustness panel); Nasdaq-100
and S&P 500 additions and deletions; US single-stock 2x fund pairs; the project's 134-name AI universe.
ANT's own returns are used only for its current volatility state, never to choose a rule.

**Labels** (from the brief, made exact):
- *tested*: at least 12 independent episodes **and** a Holm-adjusted one-sided p-value of at most
  0.0228 (the one-sided equivalent of |t| = 2) for the effect in the direction the literature predicts.
- *promising*: the point estimate has the predicted sign but the rule misses either bar.
- *failed*: everything else. Failed ideas go into the failure log with their numbers.
- Also reported for every primary test, not used for the label: the Bonferroni and Benjamini-Hochberg
  adjusted p-values, the Harvey-Liu-Zhu (2016) strict bar (t >= 3), and the t-statistic that the best
  of the same number of pure-noise tests would reach on average.
  - That expected maximum is E[max of N |z|]; for N = 30 it is about 2.05. The Bonferroni bars are
    3.14 for 30 tests and 3.94 for 601.
  - These quantify how much a lone t of about 2 can be trusted.
- A backtest never creates a live rule. A *tested* rule only produces dated, single-outcome forecasts
  that are logged before the outcome (`outputs/single/forecasts.csv`) and scored against
  option-implied odds with the log score. Sizes in the playbook are informational until that live
  record exists.

## 1. Conventions

- Sessions: NYSE sessions, taken from SPY's daily bars. Returns: close-to-close simple returns from
  dividend-adjusted closes (Yahoo daily bars).
- **Day 0** is the first session whose close reflects the event's forced flow or information.
  A lock-up release at or before the open: that session. An index change effective before Monday's open:
  day 0 is the prior session (the "inclusion close"), and day *a* is the first session after the
  announcement (the announcement session itself when it came before the close). An earnings report
  after the close: the next session.
- **Abnormal return** AR = r_i - beta_i x r_QQQ. beta_i is estimated on the name's sessions outside
  [-10, +10] of any of its events, shrunk to the panel median with weight n/(n + 60). Market-adjusted
  (beta = 1) and SMH-benchmarked versions are robustness checks. Trades are always evaluated on raw
  vehicle returns.
- **Episodes.** Events of the same type whose day 0 falls within 5 sessions of each other form one
  episode (equal-weighted). Inference is at the episode level: the episode t-statistic is primary; the
  BMP test with the Kolari-Pynnonen adjustment, a wild cluster bootstrap (calendar months) and the sign
  test are secondary.
- **Regimes, at the entry close only:** calm if VIX < 20, volatile if VIX >= 20. Secondary: selloff
  day (VIX >= 1.25 x the mean of the prior 50 closes), broad selloff (SPY 5-session return <= -3%),
  sector-only selloff (SMH 5-session <= -5% while SPY 5-session > -2%).

## 2. Primary tests (tier 1, windows fixed by the literature, no tuning)

All are run once on the full 2022-2026 panel. Holm across the 11 tests below.

| ID | Event and window | Predicted sign | Source of the prediction |
|---|---|---|---|
| P1 | Lock-up release, CAR[-5, +1] | negative | Field & Hanka (2001); Ofek & Richardson (2000); Brav & Gompers (2003) |
| P2 | Nasdaq-100 addition, CAR[a, 0] (announcement to inclusion close) | positive | index-inclusion literature; Greenwood & Sammon (2022) on its decline |
| P3 | S&P 500 addition, CAR[a, 0] | positive | same |
| P4 | Index addition (both indexes pooled), CAR[+1, +10] after the inclusion close | negative (reversal) | Harris & Gurel (1986); Lynch & Mendenhall (1997) |
| P5 | Research initiation (first trade + 25 calendar days), CAR[-5, 0] | positive | Bradley, Jordan & Ritter (2003) |
| P6 | First earnings report after the IPO, CAR[-5, -1] | positive | Frazzini & Lamont (2007); Barber et al. (2013) |
| P7 | Fear trigger (VIX >= 30 or VIX/VIX3M >= 1.10; first day of a cluster, clusters >= 10 sessions apart), 10-session raw return of the 134 AI names minus their unconditional 10-session mean | positive | Nagel (2012) |
| P8 | Days with a move of 10% or more and no earnings report on day -1 or 0: signed CAR[+1, +5] (positive = continuation) | negative (reversal) | Chan (2003); Savor (2012) |
| P9 | Same, with an earnings report on day -1 or 0: signed CAR[+2, +20] | positive (drift) | Bernard & Thomas (1989); Chan (2003) |
| P10 | IPO names, sessions 2-60: overnight (close-to-open) minus intraday (open-to-close) return, calendar-time portfolio | positive | Berkman, Koch, Tuttle & Zhang (2012); Lou, Polk & Skouras (2019) |
| P11 | IPO names: buy-and-hold abnormal return from session 20 to session 120, calendar-time alpha | negative | Ritter (1991); Loughran & Ritter (1995) |

Two-sided companion statistics are reported but not tested: lock-up CAR[+2, +10]; initiation
CAR[+1, +10]; first-earnings day-0 |AR| relative to the name's median |AR|; deletions mirrored.

The fear trigger replaces the brief's "fear gauge under 10": the CNN index cannot be fetched in this
environment, and no other copy of it will be used. Event dates are taken from filings or two agreeing
sources ("verified"); events with only an assumed date (prospectus date + 180 days) are a robustness
panel, not the primary one.

**Dose-response** (reported with the tier-1 results, not part of the Holm family): lock-up CAR on
g(shares released / shares already tradable) and index CAR on g(estimated index demand / 20-day
average dollar volume), with g in {identity, square root}; episode-clustered standard errors. ANT's
predicted effect is the fitted value at ANT's dose with a prediction interval. Doses outside the
panel's range are reported as extrapolations.

## 3. Exploratory search (tier 2)

Windows a in {-10, -5, -3, -1} and b in {0, +1, +3, +5, +10, +20} per event type; regime filters
(calm or volatile); dose filters (top third). Each candidate is scored by leave-one-year-out
cross-validation (2022, ..., 2026). Across the whole grid the study also applies:
- Romano-Wolf StepM (the repo's `multitest.stepm`);
- the deflated Sharpe ratio of Bailey & Lopez de Prado (2014), with the effective number of trials;
- the probability of backtest overfitting from combinatorially symmetric cross-validation (Bailey et al.
  2017).

A tier-2 rule can be at most *promising*, because it was selected.

## 4. From effects to trades

Every primary test maps to a trade, with fills as in the brief:
- Entries at the close (half the spread paid).
- A GTC limit sell fills at the limit when the day's high reaches it, or at the open when the open gaps
  above it.
- Stops trigger on the close and exit at that close, so gaps through a stop are realized.
- Costs: half-spreads on both sides; fund expense and financing inside the fund's NAV.

Bearish views can only use the 2x inverse fund or long puts. For a holder of the stock, "step aside"
(sell, then re-buy at the window's end) is also a trade.

Reported per strategy: trades, episodes, mean, median, % lost, worst trade, episode t, out-of-sample
result (leave-one-year-out), total dollars per $10,000 of position, the Kelly fraction under estimation
error, and capacity (position over 20-day average dollar volume, and over fund assets). Also reported:
- the Sharpe ratio with its Lo (2002) standard error, sqrt((1 + SR^2/2)/n);
- expected log growth at full, half and quarter Kelly;
- the same strategy with a plain time exit at the same average holding period.

The time-exit comparison is an optional-stopping check. If the price is a martingale, no exit rule
changes the expected value. Exits can only reshape the distribution, which changes log growth and the
size Kelly allows. A strategy whose expected value comes mostly from its exits, rather than its entry
signal, is flagged.

**The final test, calm and volatile markets:** every strategy's statistics are reported separately
for calm and volatile entries, with the difference and its t-statistic. A rule is called
*regime-consistent* only if both subsets have the predicted sign. The decision itself uses the pooled
test, because the split halves the power.

## 5. Vehicle and size (exact mathematics, not a hypothesis test)

- A daily-reset fund with leverage L follows N_T/N_0 = (S_T/S_0)^L x exp(-L(L-1)/2 x realized
  variance - costs), exactly up to a computed remainder. So a 2x fund is a direction bet plus a short
  realized-variance position (L(L-1)/2 = 1 for +2x and 3 for -2x), and a long option is a direction bet
  plus a long variance position bought at implied variance.
- For each view, the vehicle chosen maximizes E_P[ln(1 + f R)] at its own growth-optimal f, where:
  - P is the panel-calibrated path model: GJR-GARCH with Student-t shocks, Kou jumps, an
    overnight/intraday split, IPO-age volatility decay, and event-day overlays taken from the tier-1
    posteriors.
  - R uses live ANT, ANUU and ANDD quotes and ANT option quotes, including spreads.
  - Parameter uncertainty enters through posterior draws.
- Size is capped at a quarter of the Kelly fraction and at the account's per-name cap (private
  configuration, never in this repository).
- Exits scaled with leverage (target +20% x L, stop -25% x L, measured on the fund) are compared with
  fixed exits (+20% / -15%) by the same simulation.
- **One accounting for every vehicle.** Each position is a delta exposure plus a realized-variance
  exposure at an implicit strike:
  - +2x fund: short variance, notional 1, strike 0, paying the full realized variance as drag.
  - -2x fund: short variance, notional 3, strike 0.
  - Long call or put: long variance, bought at the implied variance.
  - Covered call or cash-secured put: short variance, sold at the implied variance.
  - Stock: no variance exposure in price, but sigma^2/2 drag in log growth.

  The vehicle choice is therefore driven by the P-forecast of realized variance against these
  strikes. Some checks follow directly:
  - When implied variance exceeds the variance forecast, a covered call is a better way to be short
    variance than a +2x fund, which is short variance without collecting anything.
  - Over 30 sessions at ANT's realized volatility since listing (101.7% close-to-close over 16
    returns), the drag is about 12% for ANUU and about 37% for ANDD.
- **Square-root impact (Kyle 1985; Toth et al. 2011).** The predicted price effect of a forced flow is
  Y x sigma_daily x sqrt(Q/V), where Q is the flow in shares, V is daily volume and Y is about 0.5-1.
  This prediction is set beside the panel's fitted dose-response for ANT's index demand and each
  lock-up release.
- **Admissible sources of edge (Grossman-Stiglitz 1980).** The study looks for edge only where someone
  is forced or paid to trade:
  - index funds at the inclusion close;
  - holders newly free to sell;
  - tax timing: holders with gains have a reason to defer sales from December to January;
  - option dealers' hedging;
  - fund rebalancers.

  Tax timing is recorded as a mechanism in the player map. It is not tested, because the panel has
  too few December-versus-January release pairs.
- **LETF rebalancing pressure** is rejected by arithmetic before any test. Per 1% move in ANT, the 2x
  funds must trade about 2 x $40M x 1% + 6 x $41M x 1% = $3.3M, against roughly $19B of daily ANT volume
  (about 0.02%).

## 6. ANT forecasts and live grading

For each tier-1 effect that applies to an ANT date before 2027-02-28, a dated single-outcome forecast
is written before the outcome. Each forecast gives:
- the probability that ANT's close on the window's last day is below a reference level known at
  forecast time;
- the matching option-implied probability, from the digital implied by the ANT smile;
- the model version.

Forecasts are scored with the log score and the Brier score against the option-implied odds. No
rule sizes a trade until it beats those odds under the standing promotion rule: at least 12
independent episodes with |t| >= 2.

## 7. Integrity

- No window, threshold, benchmark or sample change after the first panel result, except by a dated
  amendment.
- ANT's own history is never used to choose a rule.
- Every reported number comes from code, and an independent checker re-derives every number in the
  report from the raw data with its own code.
- Known limits:
  - Yahoo lacks most delisted names, so deletions and failed IPOs are under-represented
    (survivorship).
  - Daily bars cannot show intraday order.
  - Index-addition clusters (the December Nasdaq-100 review adds several names on one date) make the
    Nasdaq-100 episode count small.

## Amendment 1 (2026-12-14, about 22:15 UTC, before any event-window return was computed)

Prompted by the structure of the event tables (not by any outcome). The tables now exist: 80 IPOs, 163 lock-up
releases (162 with a verified date), and index-change and fund tables in progress. Price data for the IPO panel is
downloaded, but no return around any event has been computed.

1. **Earnings-linked releases.** About 46 releases are tied to an earnings report (typically the second trading day
   after it), so their [-5, +1] window contains the earnings reaction.
   - P1's primary sample is the releases whose [-5, +1] window contains no earnings reaction day of the same name.
   - Earnings-linked releases are reported separately, as a companion statistic.
2. **Conditional releases** (price-triggered or other conditional early releases) enter only when the release is
   verified to have happened.
3. **ANT is never in any test sample.**
4. **Day 0 of a release** is the first session in which the released shares may be sold:
   - a release at or before the open on date D gives day 0 = D, or the next session if D is not a session;
   - a release "after the close" or "at the end of" D gives day 0 = the next session.

   When the text is ambiguous, the release is taken to be before the open on D and the row is flagged.
5. **Episodes are formed without chaining.** In date order, an episode starts at the first unassigned event, and
   every event whose day 0 is within 5 sessions after that start joins it. The next unassigned event starts a new
   episode.
6. **P8 and P9 exclude each IPO's first 5 sessions**, where the listing mechanics (the opening pop and stabilization)
   are not the effect being tested.
7. **The IPO tiers** are as built in the table: primary = base proceeds of $1B or more; secondary = $0.5-1B.
   - P1, P5, P6 and P11 use the primary tier.
   - The primary plus secondary tiers form the robustness panel.

## Amendment 2 (2026-12-14, about 22:25 UTC, before any event-window return was computed)

Exact samples and computations for P7-P11, written before any of them was computed.

1. **P7 (fear trigger).**
   - Names: the project's 134-name AI universe (`fearsignal.universe.tickers()`).
   - Span: 2022-01-03 to 2026-12-11.
   - Trigger day: a VIX close of 30 or more, or a VIX/VIX3M close ratio of 1.10 or more.
   - Cluster start: a trigger day with no trigger day in the 10 sessions before it.
   - For each cluster start t: each name's raw simple return from the close of t to the close of
     t + 10, minus that name's mean 10-session return over all sessions of the span.
   - The cluster's value is the equal-weighted mean over names with complete data. One cluster is one
     episode.
2. **P8 and P9 (moves of 10% or more).**
   - Names: the union of every analog panel, deduplicated, with ANT excluded:
     - the IPO primary and secondary tiers;
     - every underlying of a US single-stock 2x fund in the fund table;
     - the 134 AI names;
     - every Nasdaq-100 or S&P 500 addition or deletion in the index tables.
   - Span: 2022-01-03 to 2026-12-11.
   - A move is an absolute close-to-close raw return of at least 10% on day 0.
   - Earnings dates come from the Nasdaq earnings calendar (one request per weekday, 2021-12 to 2027-03),
     with the repository's Robinhood earnings files as a fallback. The reaction session of a report
     after the close is the next session; otherwise it is the report's own session.
   - "An earnings report on day -1 or 0" means a reaction session on day -1 or day 0.
   - Signed CAR = sign(day-0 return) x CAR, with AR against QQQ.
   - Episodes follow Amendment 1, item 5, applied across all names of the type.
3. **P10 (overnight minus intraday).**
   - Names: the IPO primary tier; primary plus secondary is the robustness panel.
   - For each name in its sessions 2-60, the daily value is ln(open_t / close_{t-1}) - ln(close_t / open_t).
     The open is adjusted by the same factor as the close (adj_close / close).
   - The calendar-time series is the equal-weighted mean over the names active that session, on sessions
     with at least one name.
   - The test is the Newey-West t (10 lags) of the series mean, one-sided, predicted positive.
4. **P11 (long-run IPO return).**
   - Names: the IPO primary tier.
   - Each name is held from the close of session 20 to the close of session 120.
   - The portfolio's daily equal-weighted return over active names is regressed on QQQ's daily return.
   - The test is on the intercept (alpha), with a Newey-West t (10 lags), one-sided, predicted negative.
   - BHAR[20, 120] per name is reported beside it.
5. **Holm.** The 11 one-sided p-values (predicted direction) enter Holm. Each test's own primary
   p-value is:
   - P1-P6, P8 and P9: the episode t (Student t, episodes - 1 df);
   - P7: the cluster t;
   - P10 and P11: the Newey-West t (normal).

## Amendment 3 (2026-12-14, about 22:30 UTC, before any index-event return was computed)

Exact samples and day counts for the index tests P2-P4. The S&P 500 change table exists; the Nasdaq-100
table is still being built. No return around any index event has been computed.

1. **Additions that carry forced index buying.**
   - Excluded: spin-offs, share-class reclassifications, and any other entry where index funds receive the
     shares instead of buying them (the table's reason codes `spin_off`, `share_class_reclassification` and
     `parent_of_spin_off_or_other`).
   - Kept: every market-cap addition and every replacement (for an acquired company or a failed bank),
     including moves up from the S&P MidCap 400 or SmallCap 600.
2. **Days.**
   - Day 0 is the last session before the effective date (all changes take effect before the open).
   - Day a is the announcement session when the release came before 16:00 ET, else the next session.
   - An addition whose day a falls after day 0 (a notice published after the change took effect) is
     dropped.
   - CAR[a, 0] uses each event's own a.
3. **P4** pools the Nasdaq-100 and S&P 500 additions kept under item 1. Episodes are formed across both
   indexes (Amendment 1, item 5).
4. **Dose for index events.** The dose-response needs each name's shares outstanding at the
   announcement, which this study has not collected. It is reported only if that data is gathered from
   filings before the index results are read; otherwise it is listed as not done.
5. **Deletions** (the mirrored companion) use the same day rules, with every reason code kept.

## Amendment 4 (2026-12-14, about 22:45 UTC, before any index-event return was computed)

Two gaps in Amendment 3, found when the Nasdaq-100 change table arrived. No return around any index event
has been computed.

1. **Spin-off entries in the Nasdaq-100 table.** That table codes them in its `type` column
   (`spin_off_add`) instead of a reason code. They are excluded under Amendment 3, item 1, exactly like the
   S&P table's `spin_off` code.
2. **Announcements with no recorded time.** Every S&P row has a time. In the Nasdaq-100 table, every
   release with a recorded time (15 dates) came out at 20:00 ET, and several undated-time releases carry
   next-day UTC or UK datelines. A Nasdaq-100 release with no recorded time is therefore treated as coming
   after the close: day a is the next session.

## Amendment 5 (2026-12-14, about 23:08 UTC, before any earnings-window return was computed)

The Nasdaq earnings calendar arrived with its timing field empty ("time-not-supplied") on 85,031 of its 85,492 rows
(99.5%); 234 rows say pre-market and 227 after-hours. Under the rule in Amendment 2, item 2, every unlabelled report
would count as before the open, which puts the reaction of every after-the-close reporter one session early. The first
run of the earnings scripts stopped while loading the file, so no earnings-window return had been computed when this
was written. The reaction session of a report is now set by the first rule that applies:

1. Nasdaq's timing when it is supplied: pre-market gives the report's own session, after-hours the next session.
2. Otherwise Robinhood's timing for the same symbol with a report date within one calendar day (the repository's
   two earnings files): "pm" gives the next session, "am" the report's own session.
3. Otherwise the volume rule: whichever of the report's own session and the next session has the higher share volume
   (a tie or a missing bar gives the own session). Only volume is used, never returns.

A report dated on a non-session counts at the first session after it. Symbols absent from the Nasdaq file keep the
Robinhood fallback of Amendment 2. The volume rule's accuracy is measured on the reports whose timing is known from
rules 1 and 2, and reported beside the results. Every use of earnings dates in the tier-1 scripts (the P8 earnings
flag, P1's earnings-in-window split, P5 and P6) uses these reaction sessions.

Correction to the header of Amendment 5: it was committed at 22:57 UTC (commit cb10f9b), not about 23:08 UTC.

## Amendment 6 (2026-12-14, written at the time of the commit that adds it; tier-2 plan for moves of 10% or more)

The tier-1 results for P8 and P9 are known (P8 pooled: no reversal; its pre-registered down-move companion shows a
rebound). Because that companion was seen, everything below is tier 2 under section 3 and can be at most
*promising*. Nothing in this list has been computed yet.

1. Event types: non-earnings down moves and non-earnings up moves (P8 sample), earnings down and up moves (P9 sample).
2. Windows: [1, b] for b in {1, 3, 5, 10, 20}, entry at the day-0 close (the move is a close-to-close return, so
   the signal is known only at the close; the next-open entry is reported beside it as the conservative fill).
3. Filters, one at a time and none: calm or volatile (VIX at day 0 below 20, or 20 and above); market-wide or
   single-name (QQQ's day-0 return at or below -2%, or above); liquidity (the name's 20-session average dollar
   volume to day -1 in the top fifth of all events of its type, or at least $1B a day, the ANT-like bucket);
   size (|day-0 return| from 10% to 15%, or above 15%).
4. For every cell: leave-one-year-out means (2022, ..., 2026), episode t (Amendment 1, item 5), and across the whole
   grid Romano-Wolf StepM, the deflated Sharpe ratio with the grid's number of trials, and the probability of
   backtest overfitting from combinatorially symmetric cross-validation on calendar months.
5. The tradable versions use the backtest fills of section 4 (5 bp a side for stocks, the measured all-in costs for
   2x funds) and report calm and volatile results separately.

## Amendment 7 (2026-12-15, before the open; written after the results, so nothing here changes a label)

This amendment records errata, departures found by the independent checker (`CHECKER.md`), and the changes made
to the forecast log after the results were known. No tier-1 test, window or label is changed.

1. **Erratum, section 0.** "E[max of N |z|] ... for N = 30 it is about 2.05" is wrong: the expected maximum of
   30 noise |z| is 2.32 (2.04 is the expected maximum of 30 signed z). For the 11 tier-1 tests it is 1.92. The
   Bonferroni bars (2.84 for 11 tests, 3.14 for 30, 3.94 for 601) were right and are unchanged.
2. **Not run.** The BMP test with the Kolari-Pynnonen adjustment, listed as a secondary in section 1, was not run
   for any event test. The sign test and the wild cluster bootstrap were run.
3. **Volume-rule accuracy (Amendment 5).** On reports whose timing is known from rules 1 and 2, the volume rule
   agrees 90.8% of the time on the 10%+ move sample (2,566 reports; the checker gets 90.8-90.9%) and 84.9% on the
   IPO panel's reports (45 of 53). It had been written only to a log file.
4. **P6 departures.** The study's first-report dates put 8-K timestamps ahead of the Amendment 5 rules and drop
   reports within 20 days of the first trade; neither was registered. Under Amendment 5 exactly, P6 has 25
   episodes, +2.03%, t 1.99 (study: 27, +1.74%, t 1.95); the label stays *promising*. The registered companion
   (day-0 |AR| relative to the name's median |AR|) has median 2.88 and mean 3.82; the report's raw |AR0| (median
   5.9%) is a description, not that companion.
5. **ADV definition in the backtests.** The tier-2 trades file averaged dollar volume through day 0; Amendment 6
   says through day -1. Under the registered rule the $1B bucket has 546 trades (mean +4.19%) instead of 564.
   The logged drop-rebound forecast (row 100) uses the registered rule.
6. **Listing age, found after the results.** The checker found that liquid young listings (< 250 sessions) show
   no rebound. This split was not registered; because it is ANT's class, it is logged as its own forecast
   (row 101) beside the registered one (row 100), and neither may size a trade.
7. **Forecast log changes before the Dec 15 open** (each new row names the row it supersedes; old rows stay and
   are graded too):
   - rows 080-082 replace the Jan 29 market odds (010-012) with total variance interpolated between the Jan 15
     and Feb 19 monthly smiles, because the Jan 29 weekly's quotes were too wide;
   - rows 083-098 replace the market's expected return in all 16 exit value rows with the optional-stopping
     fair value under the option-implied measure;
   - row 099 replaces trigger row 077, excluding Feb 25, where the price paths put the earnings reaction;
   - rows 100-101 replace conditional row 079 with an operational trigger (first qualifying session, unadjusted
     closes, QQQ close-to-close above -2%, window end Mar 29 2027 because Mar 26 is Good Friday) and a market
     number taken from a snapshot at the trigger close;
   - row 102 adds the first-report run-up (P6, *promising*) as one dated forecast, void unless the reaction
     session is Feb 25.
8. **Earnings assumption.** Until a date is announced, ANT's first report is assumed after the close of
   2027-02-24 with the reaction on 2027-02-25. The Dec 14 notes said Feb 23 and Feb 24, which disagreed with the
   price paths.

## Amendment 8 (2026-12-15 UTC, before the open; written after the results and the adversarial review)

1. **First drops (rows 103-104).** The adversarial review found that the drop-rebound result comes from repeat
   drops. A drop counts as a *first* drop when the same name had no qualifying drop in the previous 65 sessions.
   ANT has never had one (its largest one-day fall is -8.5%, on 2026-11-20), so its next qualifying drop would be
   a first drop. On the registered rule:

   | Drops | Trades | Episodes | Share up | Median | Mean after costs | Episode t |
   |---|---|---|---|---|---|---|
   | All (row 100) | 299 | 86 | 0.522 | +0.47% | +2.69% | 2.69 |
   | First drops | 123 | 54 | 0.480 | -0.77% | -0.57% | 0.58 |
   | Repeat drops | 176 | 64 | 0.551 | +0.72% | +4.96% | 3.07 |
   | First drops, young listings | 12 | 10 | 0.417 | -5.00% | -5.05% | -1.08 |

   Rows 103 and 104 replace rows 100 and 101 with the first-drop numbers (0.480 and 0.417). The split was chosen
   after the results, so it is post hoc; it is logged before the Dec 15 open. Weighting each drop by the number
   of 65-session windows in which it is the first gives 0.490 and 0.411, in the rows' notes. The label for ANT's
   case is *failed*: first drops show no rebound, and young first drops point the wrong way. No row sizes a trade.
2. **A moved report voids the rows that priced it.** Terminal, vol, exit and trigger rows put the reaction on
   2027-02-25. Once the date is announced, a row is void when the announced reaction session and the assumed one
   fall on different sides of its window, cut at the row's resolution date. An exit or trigger that resolved
   before both dates is graded, since its path never reached the report. `grade.py` applies this rule, with two
   tests. Before this amendment only row 102 had a void clause.
3. **The conditional rows' market number ignores skew.** Phi(-0.5 x IV x sqrt(5/252)) gave 0.475 on Dec 14
   against 0.501 from the option chain without a model. The benchmark stays as registered. A gap of 2.6 points
   moves the expected Brier score by about 0.0007, which is small next to the noise of a single row.
4. **How R1 was chosen.** R1 (single-name drops of 10% or more with at least $1B daily volume, QQQ above -2%, not
   an earnings session) combines two filters after the tier-2 grid was seen. It is not a grid cell, so StepM and
   the deflated Sharpe ratio (0.224 for the grid's best liquid cell) do not cover it. The annualized Sharpe of
   7.59 in `moves_tier2.json` multiplies a monthly Sharpe by sqrt(252) instead of sqrt(12); disregard it.
5. **What the grader fixes.**
   - The printed thresholds are the rule; they are rounded to the cent, which moves a probability by at most
     0.0005.
   - Vol rows run from the as-of close, so the Dec 14 to Dec 15 return counts, as in the model.
   - Fund exits are graded on a modeled daily-reset NAV from ANT's bars, with the forecast's financing and
     half-spreads (5 bp stock, 4 bp ANUU, 8 bp ANDD, in `grade.py`). The listed funds' own outcomes are noted
     beside them.
   - Each grade records its bars source: Robinhood, or Yahoo as the fallback.
6. **Disclosures.** The forecast rows were committed between 18:38 and 19:31 ET on Dec 14, during after-hours
   trading. Their inputs are the 16:00 close and the evening option snapshot; no after-hours price was used. The
   P-model's volatility regression used a VIX of 24.0 where the data say 24.50, which changes median volatility
   by +0.00026; no row was changed.
7. **Errata found by the document trace.** Nothing here changes a test, a label or a forecast row.
   - Amendment 7, item 1, "The Bonferroni bars (2.84 for 11 tests, 3.14 for 30, 3.94 for 601) were right":
     section 0 gave only the bars for 30 and 601 tests. The 2.84 bar for the 11 tier-1 tests first appears in
     Amendment 7; its value is right (2.8376 in `results/tier1/holm.json`).
   - Amendment 7, item 3, "84.9% on the IPO panel's reports (45 of 53). It had been written only to a log file":
     the 84.9% is the checker's own count (`CHECKER.md`, part 1). The log-file sentence applies to the study's
     90.8% alone (`logs/tier1_moves.log`: 0.9084 on 2,566 reports). Those 2,566 are every report with known
     timing for the names in the loaded price files, not only reports on 10%+ move days (`analysis/common.py`,
     `earnings_reaction_sessions`).
   - Amendment 7, item 6, "beside the registered one (row 100)": row 100 is not a registered rule. It uses the
     registered Amendment 6 liquidity filter, but its pairing with the QQQ filter was chosen after the tier-2
     grid was seen (item 4 above), and its notes label it *promising* (tier 2) (`outputs/single/forecasts.csv`).
   - Amendment 7, item 7, "rows 100-101 replace conditional row 079": only row 100 replaces row 079. Row 101
     adds a young-listing forecast of the same event (Amendment 7, item 6) and names no row it supersedes
     (`outputs/single/forecasts.csv`).
   - Item 4 above, "0.224 for the grid's best liquid cell": 0.224 is the deflated Sharpe ratio of the grid's
     best cell overall (non-earnings down moves, no filter, days 1-5, long), not of a liquid cell
     (`results/tier2/moves_tier2.json`, `dsr_best`).
