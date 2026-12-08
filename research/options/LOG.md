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
