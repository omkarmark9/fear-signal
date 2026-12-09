# Options research log (append only)

## 2026-12-08, the owner's instructions

- Model 2 and CW were retired. Model 1 stays locked and running.
- Step 1 is a kill test of the H_VOL straddle lead on about 30 more liquid
  names:
  - one rule, pre-registered before any new option price is pulled;
  - monthly expiries 2024–26 from Robinhood's expired-contract history;
  - it must show that σ̃ picks winners, not only that buying volatility
    paid in those years;
  - if it fails, stop.
- Step 2, only if step 1 passes, is a forward paper test from the January
  2027 expiries. Real money only after it holds up, and only on the
  owner's explicit instruction.
- "Please learn about options before you paper trade."

## 2026-12-08, learning first

A research workflow is running: seven topic researchers, a synthesizer and
an adversarial critic. The topics are pricing, published evidence, costs,
contract mechanics on Robinhood, risk and sizing, test method, and an
audit of H_VOL. Its output becomes `PRIMER.md`.

**Exception to the usual agent rules, logged here.** These agents may use
web search and web fetch, for public educational, academic, exchange,
regulator and broker-documentation sources only. They have:
- no MCP tools;
- no market prices, quotes or news for any date after 2026-11-27;
- no file writes;
- read-only access to a blind copy of the repository, without the live
  outputs.

The first run was stopped by a container restart before any agent
finished, and was relaunched the same evening.

## 2026-12-08, KT1 pre-registered

`KILL_TEST.md`, `kill.py` and `test_kill.py` were committed before any
option price for the 30 names was collected.

**Inputs used before the commit, none of them option prices:**
- stock closes and volumes already in the repository;
- the v2 earnings calendar;
- Yahoo's split and dividend history for the 134 universe names, fetched
  2026-12-08 with yfinance (`data/raw/options_kill/corp_actions_yahoo.json`,
  not committed; SHA-256 in KILL_TEST.md).

**Planning numbers computed on H_VOL's own 10 names** (in-sample, already
seen) are quoted in KILL_TEST.md. They shaped the design:
- the within-month comparison;
- the rank statistic, which does not depend on κ;
- the earnings-free primary sample.

**A design change from H_VOL.** The one-day lag between the signal day and
the trade day removes the shared-price bias (HV-9).

**What could still change.** The primer may change the cost model. If it
does, the change is logged here as an amendment before the read, with a
statement that no option price or derived quantity had been looked at.

## 2026-12-08, collection complete; snapshot code fixed before the read

**Collection.** 17 collection agents and one follow-up agent made 3,130
read-only calls (expired-contract lookups and daily bars). `kill.py
extract` copied them from the agents' transcripts; nothing was retyped.
The strike rule, applied in code, left 6 of 1,020 tasks unchecked. In 4 of
them an agent had skipped a candidate out of order, and the code refused
to pass over it. The follow-up agent resolved all 6. Status: 1,020 ok,
none unlisted.

**A parser bug, fixed before the snapshot.** Robinhood nests each quote
under `data.results[].quote`, beside a `close` block. The committed parser
read flat rows, so it would have found no spreads, and every name would
have paid the 2.5% fallback. The structure was read from an earlier quote
result in this session's transcript: keys only, no values.

**Code changes, none of them to the rule:**
- `quote_rows` reads the nested form (flat rows are still accepted).
- The code, not the agent, now chooses the snapshot strike: the first
  listed candidate under the collection's candidate rule, applied to each
  name's 12-08 close. The lookups are active-state calls for the
  2027-01-15 expiry.
- Each leg's quote is the first one returned for its instrument inside the
  declared window, 10:30–15:30 ET on 2026-12-09. Every extracted call now
  carries its transcript timestamp, and a repeated quote does not count
  twice.
- The last close comes from the after-close Yahoo archive. On 12-07 it
  matched Robinhood's close to within half a cent for all 30 names.
- `snapshot_tasks.json` (SHA-256
  682400171d7e69b1c49d0f4186790e9ea228815e86ade2c9398dbf820f484df4) joins
  the inputs lock.

**What has been seen.** No option price, return or derived quantity for
the 30 names has been looked at. Only call counts, strike-rule statuses,
candidate strikes and instrument ids were printed.

## 2026-12-09, code review of kill.py before the snapshot and the read

A review workflow read `kill.py` from a copy of the repository that holds
no price data. It raised 19 findings. Three skeptics checked each of the
10 main ones, and 8 were confirmed. The other 9 were left unverified, and
all 9 were fixed anyway. Nothing below changes a declared rule. Each
change makes the code refuse, or report, where it used to pass silently.

**Fixed.**
- **DS-1 (critical).** The harness saves a large tool result to a file.
  Its notice was stored as "unparsed", so a batched quote call would have
  lost its quotes. `parse_result` now reads the saved file, in either
  format, and keeps the file's path and SHA-256. A missing file raises,
  so the call must be repeated. This never arose in the collection.
- **DS-2.** With no usable quote at all, `cost_fractions` used to give
  every name 2.5%. That fallback was never declared. Now it raises. The
  declared fallback, the widest f any other name showed, is unchanged.
  `snapshot_health` counts failed quote calls and lookups. `status`
  prints it, the result records it, and the read refuses if no quote call
  falls inside the window.
- **DS-3.** A body without a data object (a throttle or error message) was
  read as an empty answer, which made the nearest strike look unlisted.
  Such a body now answers nothing, so the candidate stays unchecked. A
  bars result now covers only the ids it returned.
  `collection_health` counts these cases.
- **Q1.** A missing stock close on the signal, trade or expiry day used
  to make the pair NaN and drop it silently. It is now excluded and
  counted as `no_stock_close`.
- **Q2.** A missing daily return no longer excludes a pair. It only blanks
  RV_tot, which is secondary. A missing σ̃ is counted as `no_forecast`.
- **DS-6.** The first in-window quote is now picked by transcript time,
  not by file order.
- **DS-7.** A read that started counts as a read, even if it crashed, so
  another run needs a logged reason. A rerun writes `kill_result_r<k>.json`
  and keeps the first result. Every refusal that needs no option outcome
  now runs before "read started" is logged.
- **DS-8.**
  - The lock must list exactly the five raw inputs.
  - `tasks.json` and `corp_actions_yahoo.json` must match the SHA-256s
    declared in KILL_TEST.md.
  - The read refuses unless the price and fear-panel inputs match
    `config/trading_inputs.json`, the earnings calendar is 8b1991bb…, the
    κ file is ae4b3d83…, and κ₂₀ rounds to 0.9516.
  - All of these hashes go into the result.
- **Q3, STAT-4.** `describe` now reports the signed median parity residual,
  as declared, as well as the absolute one. The trade-day closes and q = 0
  are noted beside it. The large-loss share now counts net < −0.9, named
  `share_losing_more_than_90pct`.
- **Q4, STAT-1.** S9 is guarded. If there are no pairs, `analyse` returns
  inconclusive. A secondary that fails is recorded and cannot block the
  decision.
- **STAT-2.** S9's rank correlation now drops months whose ρ is undefined
  from both sums.
- **STAT-3.** The 20-month rule now counts only months with a defined ρ.
  The result reports both counts.
- **STAT-5.** B and the seed are now read when the test runs, so the tests'
  smaller B takes effect. The read uses B = 20,000 and seed 0, as declared.
- **STAT-6.** S4's n_hi and n_lo now count only the months that carry
  weight.

**Checked and not changed.**
- **DS-4, strike candidates at an exact half tie.**
  - The code computes "H_VOL's round(S/g)·g" with Python's round, which
    rounds halves to even. hvol.py does the same. So the code follows the
    declared text, and the candidates are fixed in `tasks.json`, whose
    hash was declared before collection.
  - The reviewer's reading would add the other strike at the same distance
    in 26 tasks. In 19 of them it would come before the strike chosen,
    which is 0.25 to 1.5 away. Those strikes were never looked up.
  - It is not changed, because changing it would change the declared task
    list. At most 19 of 1,020 pairs could move to an adjacent strike near
    the money.
- **DS-5 (a start_time with a time of day): it did not arise.** There are
  0 such requests among the 3,130 calls.
- **DS-9 (conflicting repeated calls): it did not arise.** 0 bars and 0
  instrument ids conflict.

**Checks after the fixes.**
- 32 unit tests pass.
- The synthetic smoke test passes: real closes, σ̃ and earnings, made-up
  option prices. It gives 1,020 pairs, no NaN and no secondary error.
- `kill.py status` on the real calls gives 1,020 ok, with 0 unanswered,
  0 error and 0 unparsed calls.

**What has been seen.** Still no option price, return or derived quantity.
The DS-4 and DS-5 checks printed only strikes, distances, statuses and
counts.

## 2026-12-09, Amendment 1 drafted (pending verification; not adopted)

The options-learning workflow compared KT1 with the primer's requirements.
It found two gaps that could produce a false pass, and both can be closed
before the read. The code for both is committed here as a **draft**. KT1
will not be read until this amendment's adoption or withdrawal is logged,
after a three-skeptic check of the final text.

- **P1b.** P1's estimate gets a two-way cluster-robust t-test, clustered
  by expiry month and by name (Cameron, Gelbach and Miller 2011).
  - It uses the identical statistic: the weighted least-squares slope of
    standardised within-month ranks, with weight (n_m − 1)/n_m. This
    equals P1's weighted mean exactly.
  - The variance is V_month + V_name − V_pair. Each one-way part has a
    G/(G − 1) factor, and the result is floored at the larger one-way
    variance.
  - It uses t with min(G_month, G_name) − 1 degrees of freedom.
  - The draft rule: a pass needs P1, P1b, P2 and P3.
  - Simulated on null panels with persistent name effects, the month-only
    bootstrap passed 10–17% of the time against a nominal 5%. P1b passed
    5–6%.
- **Carried-forward bars.** A pair is excluded and counted as
  `stale_trade_day` if its call's or put's trade-day bar looks carried
  forward from the signal day: either the same open, high, low and close,
  or a single price equal to the signal-day close. Reported volume above
  zero clears it, but Robinhood's daily option bars report none. The
  strike rule is unchanged.
- **S10 (reported only).** P1 and P1b without the pairs where a leg closed
  at the same price on both days.

**Counts seen (bar fields only; no price, return or derived quantity was
printed).**
- No chosen leg has a carried-forward bar: 0 whole-bar repeats and 0
  single-price bars on either day.
- 11 legs (11 pairs, 10 names, 9 months) closed at the same price on both
  days, each with a different open, high and low. These are ordinary
  sessions that ended at the same tick. So the exclusion removes 0 pairs,
  and S10 drops 11.
- No bar carries a volume field.
- A correction: an earlier quick check, reported in chat only, found no
  repeated closes. That check skipped every leg, because it stopped at the
  missing volume field.
- Structure checks for context:
  - 26 of the 30 names would also be chosen by H2-2023 dollar volume. The
    other four are APP, VST, PWR and STX.
  - 146 of the 688 pairs without earnings have a reaction within 5
    sessions after expiry or 5 sessions before the signal day.

Tests: 38 pass. The synthetic rehearsal of the full read passes with the
draft code.

## 2026-12-09, Amendment 1 adopted as reporting only

The draft's decision changes are withdrawn, and only reported checks are
adopted. KT1 has not been read, and the cost snapshot has not been taken.

**The verification.** Three skeptics each judged the five material findings
behind the draft: R1, R2, R8, R13 and R14. That was the options-learning
workflow's Verify phase.
- All 15 votes refuted the findings as proposed.
- 12 of the 15 recommended no binding change. Their alternatives were
  reported checks only, or leaving the design alone.
- 3 of the 15 recommended a different binding test:
  - R1 skeptics 1 and 3, a two-way (CGM) P1b. R1 skeptic 3 judged two-way
    inference material. R1 skeptic 1 also wanted the `stale_trade_day`
    exclusion.
  - R14 skeptic 3, a name-bootstrap P1b.
- Two more offered optional rules for equal closes:
  - R2 skeptic 1, an exclusion of equal-close pairs;
  - R8 skeptic 3, a strike-rule change that passes over them.
- No binding change had all three votes on its finding. The rule set
  before this check was that a change is logged only if three skeptics
  agree. So nothing binding is adopted.

The skeptics accepted the facts:
- P1's bootstrap resamples months only.
- `real()` checks only the `interpolated` flag and close > 0.01.

**Their evidence on a binding two-way test (R1, R13, R14).**
- H_VOL's already-seen pairs cover 10 other names, the same months and the
  same method. On them, names explain about 0–2.4% of the variance of the
  within-month net-return ranks, and 6–10% of x's.
- At those levels the month bootstrap falsely passes about 6.4–8.5% of the
  time. With no name effects the rate is 5.4–6.4%, so the gap is about one
  to three points. It reaches 8.5–9.2% only with both shares at their 95%
  upper bounds.
- Requiring the CGM test costs about 1–10 points of power, by skeptic:
  - R14: 1–5 points;
  - R1: 3–5 points (0.755 to 0.721 at ρ = 0.10);
  - R13: 5–10 points (0.79 to 0.74 at ρ = 0.10, and 0.57 to 0.49 at
    ρ = 0.075).
- Its floor at the larger one-way variance makes it conservative even
  without name effects, with a size of 3.9–4.6%.
- A fail retires the lead for good. A pass only starts a paper test with
  no money, on the same names.
- S6, the within-name correlation already declared, held 5.9–6.6% where P1
  rose to 11–17%. So a pass driven by names would show in the report.

**Their evidence on carried-forward bars and volume (R1, R2, R8).**
- Nothing shows that Robinhood carries a real close forward without setting
  the `interpolated` flag.
- Robinhood displays the mark (the bid-ask midpoint) for options, and $0.01
  when there is no bid. The close > 0.01 test already rejects that.
- A rule inside `choose()` would move pairs to strikes whose bars were never
  fetched. The sample definition was fixed before collection.

**Sources the skeptics cited:**
- Petersen (2009, RFS 22:435-480);
- Cameron, Gelbach and Miller (2011, JBES 29:238-249);
- Heston, Jones, Khorram, Li and Mo (2023, J. Finance 78(6):3141-3192);
- MacKinnon, Nielsen and Webb (2021, JBES 39(2):505-519);
- MacKinnon, Nielsen and Webb (2024, arXiv:2406.08880).

**Withdrawn.** Neither was ever in force.
- P1b as part of the pass. KT1 passes on P1, P2 and P3 exactly as
  KILL_TEST.md declared, with the 20-month rule.
- The `stale_trade_day` exclusion. Nothing is dropped beyond KILL_TEST.md's
  own exclusions. On the collected bars it would have removed 0 pairs.

**Adopted, reported only.** Each check runs on the primary sample. An error
in one is recorded in its place and touches neither the others nor the
decision.
- **S10, equal closes.**
  - It counts primary pairs with one or both legs closing at the same
    price on the signal and trade days. A leg whose trade-day bar reports a
    volume above zero is not counted.
  - It also counts pairs whose trade-day bar looks carried forward: the
    whole bar repeated, or one price equal to the signal-day close.
  - It counts the legs whose trade-day bar has a volume field.
  - It recomputes P1, P2 and P3 with the same `primary()` code, without the
    pairs that have an equal close.
- **S11, two-way clustered t.** This is the draft's P1b with the same
  statistic, now reported only.
  - It is P1's estimate as a weighted least-squares slope of standardised
    within-month ranks (population SD, weight (n_m − 1)/n_m).
  - The variance is V_month + V_name − V_pair. Each one-way part has a
    G/(G − 1) factor, and the result is floored at the larger one-way
    variance.
  - It uses t with min(G_month, G_name) − 1 degrees of freedom.
  - It also reports the ratio of the two-way s.e. to the month-only s.e.,
    both floored (at least 1 by construction) and unfloored.
- **S12, name bootstrap.**
  - It is P1's estimate with a null-centred bootstrap over the 30 names,
    months fixed. A name drawn k times enters each of its months k times.
  - Ranks are averaged, and the weights are n − 1 counting copies.
  - A month counts with at least 6 pairs, counting copies, and a defined ρ.
  - B = 20,000 and seed 0. p counts only the replicates with a countable
    month, and their number is reported.
  - Because months stay fixed, p reflects clustering by name only. It
    over-rejects if the within-month relation varies by month; S11 allows
    for both.
  - It also reports the range of P1's estimate with each name, and each
    month, left out in turn.
- **Labels on a pass.** These never change the decision. They set what the
  step-2 paper test must check.
  - **`name_driven`** applies when S11's p is 0.05 or more, S12's p is
    0.05 or more, or S6's estimate is 0 or below.
    - Any one trigger is enough, even if another input failed.
    - It is null only when no trigger fires and an input is missing.
    - The paper test then reports results by name.
  - **`equal_close_sensitive`** applies when some pair has an equal close
    and the pass does not survive without those pairs: the reduced sample
    fails or is inconclusive, recorded as `equal_close_reduced_sample`. The
    paper test then takes its prices from quotes.
- **Synthetic size check.** Null panels with lasting name effects (x share
  0.5, net share 0.2), 200 panels, B = 499:
  - month bootstrap (P1): 16.5%;
  - two-way t (S11): 6.5%;
  - S6: 5.0%;
  - name bootstrap (S12): 7.0%.
  - These shares are far above what H_VOL's pairs show. They were chosen to
    make the gap visible.

**Corrections to KILL_TEST.md.** They are appended to the file, and the
original text stays as committed.
- **"Costs", exit.** "Which a $10,000 account does not have" is wrong at
  the low end.
  - After buying a straddle, the account still holds about $9,000. That is
    enough to exercise a call on a stock below about $90.
  - Robinhood tries to exercise any long option $0.01 or more in the money
    at expiry, if the account has the buying power (calls) or the shares
    (puts).
  - The exit rule does not change: the in-the-money leg is sold before the
    close, and KT1 never assumes exercise.
  - The step-2 paper test is meant to sell in-the-money legs by about 15:15
    ET.
  - Sources: `PRIMER.md` section 4, from
    https://robinhood.com/us/en/support/articles/expiration-exercise-and-assignment/.
- **"Quantities", IV.** "Breaks the no-arbitrage bounds" means that the
  implied-volatility inversion has no solution between 0.01% and 500%
  volatility.

**What was seen.** This amendment used the skeptics' reports, synthetic
panels and the bar-structure counts already logged. No KT1 option price,
return or derived quantity has been seen.

**Checks.**
- Tests: 46 pass, on synthetic data only.
- The synthetic rehearsal of the full read passes, with real stock closes
  and σ̃ and made-up option prices and quotes. Every new check computed.
- `kill.py status` on the collected calls with the final code: 1,020 ok
  and 0 reads started. It prints statuses and counts only.
- **Final check.** Three fresh skeptics read the final code and text in the
  blind copy. Their lenses were decision integrity and text, statistics,
  and robustness and operations.
  - Verdicts: adopt with fixes, adopt with fixes, and adopt. None found
    anything blocking.
  - Each confirmed that the decision code and the primary sample are
    identical to the reviewed 9bd56c3 code.
  - They reproduced the size figures above exactly.
- **Fixes applied before this entry:**
  - The verification summary above now records the skeptics' split. An
    earlier chat message to the owner said all 15 votes favoured keeping
    the rule as committed; 12 of 15 did.
  - `name_driven` fires as soon as any available trigger does.
  - An unreadable volume value can no longer stop the record builder. It
    would have refused before "read started", so the read was never at
    risk.
  - S12's p counts only the replicates with a countable month.
  - S10-S12 run apart from S1-S9, and a result with no pairs carries
    labels.
  - The texts now state S11's G/(G − 1) factors, which counts S10 skips,
    that S12 holds months fixed, and the source for the exercise
    correction.
- **New tests:**
  - S11's variance against an independent sandwich. It catches a missing
    G/(G − 1) factor and an unweighted score.
  - S12's replicates against a brute-force expansion.
  - The labels' edge cases and an unreadable volume.
  - S10-S12 surviving a failing older secondary.
  - A strict-JSON write of the result.

## 2026-12-09, cost snapshot taken and inputs locked

- **Snapshot.** One read-only collection agent worked inside the declared
  window (10:30-15:30 ET, `kill.SNAP_WINDOW_UTC`).
  - Strike lookups: 87 calls, 16:06:49-16:07:55 UTC, state active, each
    name's candidates in order, no type filter.
  - Quotes: 6 calls, 16:08:12-16:08:23 UTC (11:08 ET), 60 instruments,
    each quoted once, at most 10 per call.
- **Statuses** (`kill.py status`):
  - Snapshot: ok 30 of 30. No name is unchecked, not_listed or no_quote,
    so no name pays the declared widest-f fallback.
  - Collection: 1,020 ok. Health: 3,130 calls, 0 unanswered, 0 errors,
    0 unparsed.
- **Snapshot health:** 6 quote calls, 6 in the window, 0 failed in the
  window, 0 results saved to file, 0 lookups failed. No follow-up agent
  was needed.
- **Lock.** `kill.py lock` wrote `research/options/inputs_lock.json` at
  16:08:39 UTC. It lists the five raw inputs with their SHA-256s:
  tasks.json, calls.jsonl, corp_actions_yahoo.json, cost_quotes.jsonl (93
  rows) and snapshot_tasks.json.
- **What was seen.** Statuses, counts and call times only. No option
  price, spread, cost fraction or return was printed or looked at.
- **Next.** The read runs once, on the committed lock and a clean tree.

## 2026-12-09, KT1 read: fail; the options lead is retired

- **The read.** `kill.py read` ran once at 16:09 UTC on the committed lock
  (head 0bfe8a7). The run log shows "read started | first read", then
  "read completed | n=1020 | fail". It refused nothing.
  - 1,020 records ok, with no exclusions.
  - 688 primary pairs (no earnings in the straddle's life) over 34
    countable months.
- **Decision: fail.** KT1 needs all three of P1, P2 and P3; P1 fails.
  - P1, the weighted within-month rank correlation: 0.027 (95% interval
    -0.047 to 0.100; bootstrap SE 0.037), one-sided p = 0.24. That is
    not below 0.05, so P1 fails.
  - P2, the top third's mean net return: +2.8% per straddle (interval
    -13.6% to +20.5%). It is above zero, so P2 holds.
  - P3, the tercile spread: +1.0% (interval -19.7% to +20.2%). It is
    above zero, so P3 holds.
  - The top third made money in 14 of 34 months; the spread was positive
    in 17 of 34.
- **Secondary analyses (reported, never decide).**
  - S6, within names (each name's own mean removed): 0.022, p = 0.30.
  - S10, equal closes:
    - 6 of 688 pairs (0.9%) had an equal close on one leg, none on both;
      0 carried-forward bars; no leg reported volume.
    - Without those 6 pairs: P1 0.017 (p = 0.34), P2 +1.5%, P3 -0.7%.
      Still a fail.
  - S11, two-way clustered t: t = 0.66 on 29 dof, p = 0.26. The SE is
    1.09 times the month-only SE (the name variance was used).
  - S12, name bootstrap: p = 0.27.
    - Leaving one name out moves P1 between 0.011 (without VRT) and 0.047
      (without BIDU).
    - Leaving one month out moves it between 0.018 (without 2026-11) and
      0.047 (without 2025-07).
  - Labels: not applied; they apply to a pass only.
  - S1, all pairs with earnings: 0.007 (p = 0.43). S7, the same-day
    signal: 0.039 (p = 0.17). S8: dev expiries 0.025 (p = 0.29, 23
    months); 2026 0.032 (p = 0.33, 11 months).
  - S9, the money conditions under each cost model:
    - the top third's mean is +8.2% at zero cost, +3.2% at H_VOL's flat
      5%, +2.8% at the snapshot costs and -2.0% at twice them;
    - the spread is between -0.1% and +2.1% under every cost model.
  - All primary straddles: median net -18.7%, mean -1.7%; 8.7% lost more
    than 90%.
- **Independent check.** Separate code recomputed P1, P2 and P3 from
  `kill_pairs.csv`. All three match the stored values exactly.
- **What it means.**
  - P1's 95% interval (-0.047 to 0.100) excludes H_VOL's in-sample 0.125,
    so the in-sample effect was overstated.
  - An effect up to about 0.10 is not ruled out. KILL_TEST.md's power
    table gave P1 about a 0.36 chance of passing at 0.05; an edge that
    small is too small to bet a small account on (KILL_TEST.md, Power).
- **Consequence (pre-registered).**
  - The options lead, buying straddles ranked by model 1's volatility
    forecast against implied volatility, is retired.
  - No variant is tried on this data: no other thresholds, horizons,
    strikes, names or cost models.
  - Step 2, the forward paper test from the 2027-01-15 expiry, does not
    run.
  - Reviving the lead would need new data, a new pre-registered test and
    the owner's request.
