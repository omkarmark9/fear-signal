# IB: insider purchases into fear (pre-registration)

Written 2026-11-29, before any IB signal, event count, return or statistic
was computed. The only insider data seen so far is one probe call, made
to check the vendor's format: INTC's open-market purchases, 11 records
(Gelsinger 2023-11..2024-11, Zinsner 2026-01, Tan 2026-11).

## Why this avenue

- v2 searched 215 rules built from prices, volumes, news shocks, earnings
  and model 1's own outputs. No return edge survived its selection rule,
  and none of its five StepM survivors replicated in 2026 (`LOG.md`).
- IB brings in information that is not in prices: corporate insiders'
  own open-market purchases (SEC Form 4, code P).
- **The literature.**
  - Officers' and directors' purchases predict abnormal returns (Seyhun
    1986; Lakonishok & Lee 2001; Jeng, Metrick & Zeckhauser 2003).
  - The predictive part is the non-routine trades (Cohen, Malloy &
    Pomorski 2012).
  - Insiders trade as contrarians, and buying into a price decline is the
    classic case.
- **Hypothesis.** When insiders buy while their stock, or the market, is in
  fear, the purchase says the fear is overdone. The stock then
  outperforms β × the AI basket over the next one to three months.
- **Expected power is low.** In large AI names open-market purchases are
  rare, because most insiders sell under 10b5-1 plans. The rule below
  says what happens if there are too few events.

## Data (fixed now)

- **Source:** QuiverQuant's Form 4 transactions (`get_insider_trading`).
  - Request: `transaction_code` P, `date_from` 2023-11-01, `date_to`
    2026-11-27, for each of the 134 names.
  - Paging: `limit` 500, with `offset` paging until a page returns fewer
    than 500 records.
- **Fetched once,** on 2026-11-29.
  - A script extracts the raw responses from the session's tool-result
    records; they are never retyped. They go to
    `data/raw/insider_purchases.jsonl`, which is git-ignored like all
    vendor data.
  - Their SHA-256 and per-name record counts are locked in
    `config/trading_ib_inputs.json` before any return is computed.
  - A name whose fetch failed is retried once. If it still fails, the
    run refuses.

## Definitions

- **Qualifying record:** all of these hold:
  - `transaction_type` P and `acquired_disposed` A;
  - shares > 0 and price > 0;
  - the filer is an officer or a director (`is_officer` or `is_director`
    is true). A 10% owner who is neither is excluded.
- **Duplicates:** the same owner, transaction date, shares and price filed
  more than once (an amendment, say) count once, at the earliest
  `file_date`.
- **Value:** shares × price, in dollars.
- **Signal session:** the first NYSE session on or after `file_date`.
  - The transaction date is never used for timing.
  - Section 16 filings are accepted until 22:00 ET, so a filing is
    public before the next open, where the engine executes.
- **Daily value** V_i,t: the sum of qualifying values with signal session
  t for name i.

**Event trials.** IB uses the engine's standard cohort machinery, as every
v2 event family does:
- **Mask:** the engine's eligible names, with V_i,t ≥ V, and the condition.
- **Execution:**
  - long;
  - the benchmark is β × the equal-weight basket;
  - at most 10 names per signal day, larger value first;
  - no re-entry while the name's cohort is open (H sessions);
  - delay 1 (execution at the next open);
  - 10 bps per side.
- **Conditions:**
  - **none;**
  - **name fear:** Z_i ≥ 1.5 on any of the 10 sessions up to and including
    t (model 1 read the name as visibly hit);
  - **market fear:** M_pct ≥ 1.0 on t (breadth above its 84th dev
    percentile).
- **Grid:** V ∈ {$50,000, $250,000} × H ∈ {20, 60} × condition ∈ {none,
  name fear, market fear}, for **12 trials**. Each is logged before its
  result is viewed. No other IB trial is run unless this file is amended
  first, and any amendment is counted in the registry.

## Statistics (per trial, as v2)

The same as v2's event families (`PLAN.md`):
- the 1/H constant-capital daily excess series, with its mean and
  stationary-bootstrap t;
- the per-event mean, with t clustered by episode;
- the same-stock-adjusted mean;
- the mean at 25 bps per side;
- the mean with one more session of delay;
- the random-name placebo percentile (same days and counts, 200 draws).

IB's registry is its own: `outputs/trading/v2/ib/`. v2's registry is
not touched.

## Selection rule (mechanical, applied on dev 2024-01-02..2025-12-31)

The rule is v2's, applied to the union of v2's 215 trials and IB's 12, so
the cost of every search is paid in full. A trial is an IB candidate if
all of these hold:

1. StepM rejects it at FWER 10% across all 227 trials (block 20, B 4000,
   seed 0).
2. Its deflated Sharpe ratio is ≥ 0.95, with N = the effective number of
   trials of the union.
3. Its mean is > 0 at 25 bps per side and with a one-day delay.
4. Its per-event episode-clustered t is ≥ 2, its placebo percentile is
   ≥ 95% (200 draws, seed 0), and its same-stock-adjusted mean is > 0.
5. The union's PBO is < 0.5.
6. It has at least 30 dev events.

**If there is a candidate.**
- The candidate with the highest dev Sharpe is frozen and committed to
  `config/trading_ib.json`.
- Then 2026 (2026-01-02..2026-11-27, every cohort exiting by then) is
  read once, with its start logged before anything is computed.
- The tiers are v1's (`docs/TRADING.md`):
  - **Tier 1 pilot** if 2026 agrees (mean > 0);
  - **Tier 2** if its t is ≥ 1.
- The prospective test then gets its own pre-registration.

**If there is no candidate.**
- The IB trials that StepM rejects over IB's 12 trials alone (at FWER
  10%) are read on 2026 once, descriptively. This is reported, never a
  selection.
- They stay at Tier 0.
- Any whose 2026 read has an episode t ≥ 2 and a placebo percentile of at
  least 0.95 becomes a hypothesis for a future prospective
  pre-registration.
- If StepM rejects none, IB is recorded as not supported and 2026 is not
  read.

## Contamination disclosure

Known before IB starts:
- v2's results, and the 2026 path of the AI basket;
- the probe above, and general knowledge of INTC's price: it fell
  through 2024 and rose through 2026.

No IB signal count, return or statistic has been seen.

## Implementation

- `research/trading/v2/ib.py` sits outside the locked tree. The
  prospective lock pins `src/fearsignal`, so IB must not change it.
- It uses the package's engine through its public functions and adds the
  IB family to `explore.event_rule` at run time.
- It writes only IB's own registry and outputs.
