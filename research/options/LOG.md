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
