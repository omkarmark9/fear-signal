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
