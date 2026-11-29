# Model 2: the prospective test (pre-registration)

Written 2026-11-28, a Saturday. No session after 2026-11-27 has traded.
This is model 2's only clean test:
- v1's 2026 holdout was not pristine;
- v2's 215 trials searched dev;
- H_VOL used 2024–26 option prices.

Everything here is fixed before the sample exists. It was revised five
times over the weekend, every time before the code lock:
- after an independent review
  (`research/trading/v2/REVIEW_hvol_prospective.md`, findings PR-1 to PR-11);
- after a multi-agent adversarial verification of those fixes
  (`research/trading/v2/REVIEW_prospective_lock.md`, findings L-1 to L-17);
- after a second such verification, of the L fixes (the same file, round 3,
  findings R3-1 to R3-14);
- after a third, of the R3 fixes (round 4, findings R4-1 to R4-11);
- after a fourth, of the R4 fixes (round 5, findings R5-1 to R5-14).

The claims, their thresholds and their stated power did not change in
any revision.

## Sample and read

* **Sample.** Exactly the first **400 sessions the NYSE holds after
  2026-11-27**. On the exchange's published calendar that is
  2026-11-30 .. 2028-07-03.
  - The sessions come from the exchange calendar (`trading/calendar.py`,
    the NYSE's published 2026–2028 schedule, checked against
    nyse.com/markets/hours-calendars on 2026-11-28), not from the
    vendor's dates. The table also lists 2023–2025's closures, which
    match the vendor's history day for day.
  - **Unscheduled closures.** The NYSE sometimes closes on a scheduled
    day: a national day of mourning (most recently 2025-01-09) or a
    storm (2012-10-29..30). Such a day is declared at the read with
    `--closed DATE --calendar-reason TEXT`.
    - It is accepted only if neither dataset, as the vendor serves it now,
      has a bar for any name that day, so a declared closure cannot remove
      a real session. The archive serves no bar on a declared closure.
    - The sample then runs one session longer: the 400 sessions are the
      ones the exchange actually held.
    - A closure is a correction of fact to the calendar, not a change of
      rule under "Amendments". The closures and their reason are written
      to the marker, the run log and the output.
  - **Both datasets must hold exactly those sessions:** the trading price
    cache and model 1's panel. The read refuses otherwise.
  - **Coverage.** Each session must have usable bars for at least 90% of
    the 134-name universe (121 names): closes and opens in the price
    cache, and eligible names in model 1's panel. The floor is the
    universe, not the sample's own median, so a shortfall spread over the
    whole sample is caught.
  - **Empty rows.** A date on which no name has a usable bar is not a
    session: both loaders drop it before anything is computed. A usable
    bar has the fields its loader reads finite and > 0: adjusted close,
    close and low in model 1's panel; open, close and adjusted close in
    the price cache. A vendor row of NaNs, or of closes only, on a closed
    day therefore cannot become a 401st session.
  - The 400 dates are written into the output, and so is every universe
    name's share of sessions with a usable bar, for closes, opens and
    model 1's eligibility.
* **What counts.** An ND1 event counts only if it is signalled at a close
  inside the sample and its 20-session window ends inside it. The last
  such signal is the sample's 22nd-last session: 2028-06-01 with no
  closure, one session later for each declared closure before it. The
  output's `last_countable_signal` is authoritative.
* **One read,** by `fearsignal trading-prospective`. It refuses in each of
  these cases:
  - before all 400 sessions exist;
  - unless `git rev-parse HEAD:src/fearsignal` equals the tree declared in
    `config/trading_prospective.json`. That file is committed right after
    the code.
  - unless every committed input it reads still has its declared SHA-256:
    - `outputs/trading/sizing_calibration.json`;
    - `config/trading_selected.json`;
    - `outputs/trading/holdout/holdout_results.json`;
    - `outputs/trading/v2/selection.json`, `trials.jsonl` and
      `trial_series.parquet`;
    - `config/trading_inputs.json`;
    - `config/frozen_v3.json`.
  - unless the hash-locked raw backtest inputs match
    `config/trading_inputs.json` (`protocol.check_inputs`);
  - **Environment.** The command also refuses unless Python (major.minor)
    and numpy, pandas, scipy and pyarrow match the declared versions.
    - `--env-reason TEXT` logs a reason to read under other versions.
    - yfinance and a digest of every installed package are recorded
      only. The data refreshes need yfinance; the read does not.
  - while another read is running (an exclusive lock);
  - unless `src/`, `research/trading/`, `config/` and `tests/` have no
    uncommitted change and no untracked file, ignored or not. Only
    Python's bytecode caches, the editable install's metadata
    (`src/*.egg-info/`) and `.DS_Store` are tolerated.
    - Every file of `src/fearsignal`, and the declaration file itself,
      must be HEAD's byte for byte on disk, hashed with no filters.
    - So a file hidden from `git status` (skip-worktree, assume-unchanged,
      an ignore rule) is caught, and so are bytes a clean filter or an
      end-of-line setting would make look like HEAD's.
    - A failing git query refuses rather than reading as a clean tree.
    - These checks guard against drift and git's hiding mechanisms, not
      against deliberate tampering with the interpreter;
  - unless the firings log parses and each of its firings belongs to a
    known count (see "Live monitors");
  - unless the replications' earnings calendar covers the sample (see
    "R-v2 data"), or a logged `--without-calendar REASON` accepts that the
    five replications are then not computable. So a gap that can be fixed
    is found before the marker, not after it;
  - unless the two live caches end on the same session, and the live
    state can be built (see "Overlap rule"). Refresh both after the same
    close: `fearsignal live --end-exclusive D` and
    `fearsignal trading-data --end-exclusive D`, with D the day after that
    session. Without `--end-exclusive` both default to the day after the
    latest session whose close plus 30 minutes has passed, New York time,
    so a refresh run right after the close covers that session in both;
  - unless a declared closure is a scheduled session inside the
    resulting sample.
* **How to run it.** On Linux or macOS (the read's lock needs `fcntl`),
  check out the commit that added `config/trading_prospective.json`
  **in place** (`git checkout <commit>`), then run the command. A
  `git worktree` will not work, because `data/raw` is git-ignored.
  - After the read, check out the branch again (`git checkout <branch>`;
    the new outputs come along as untracked files), then commit
    `outputs/trading/prospective/` there and push. Never commit on the
    detached HEAD. After a re-read, git may refuse to check out the branch
    because its committed outputs would overwrite the new untracked ones:
    move the new files aside, check out the branch, put them back (the
    run log's new lines appended to the committed one) and commit.
  - The result also lives in `data/raw`, which no checkout or `git clean`
    touches: a copy beside the read's input copies, and a completion
    record in the marker (see "How it is applied").
* **Once only.** A second read needs a logged reason (`--rerun-reason`)
  whenever any trace of an earlier one exists:
  - `outputs/trading/prospective/RUNLOG.md`;
  - the git-ignored marker `data/raw/prospective_read_marker.jsonl`,
    which survives checkouts;
  - any commit on any ref that touches `outputs/trading/prospective/`.
    If git cannot answer, the read refuses.

  The start of every read is written to the marker (with its last
  countable signal and last data date) and to the run log before any
  outcome is computed. Each read is kept as its own `read_<time>.json`,
  and `read.json` is the latest. When a read completes, a completion
  record is appended to the marker: the file's name and SHA-256, its
  git-ignored copy, its last countable signal and its decision.
* **Data.** Frozen v3 applied to two live datasets, both refreshed to
  cover the sample. Nothing is refit.
  - The datasets are the live panel (`fearsignal live` bars) and the
    live trading price cache (`fearsignal trading-data`).
  - Model 1 is the hash-locked v3 spec.
  - Model 2 uses ND1 exactly as selected in `config/trading_selected.json`.
  - **Purged names.** Every live pull is archived per ticker in
    `data/raw/archive/` (`src/fearsignal/archive.py`). The archived
    series is the union of the pulls.
    - **A usable bar** has the fields its loader reads finite and > 0:
      adjusted close, close and low (model 1's panel); open, close and
      adjusted close (the price cache, whose high and low the trading
      model never reads).
    - **What is archived.** Only final bars of sessions. A bar dated on a
      weekend or on a day in the closure table is never archived, nor is a
      bar of a session whose close plus 30 minutes had not passed when the
      pull started (a mid-session reading).
    - **The new pull wins** wherever it has a usable bar, so revisions, and
      provisional bars in the pull itself, are taken as the vendor now
      serves them, and the archive is not frozen by them.
    - **Purged names.** A name the vendor stops serving after an
      acquisition, a delisting or a symbol change is restored from the
      archive, so it does not leave the read with its sample events.
    - **Dates a pull lacks** (a truncated, dropped or blanked history) are
      filled from the archive:
      - Only sessions are filled: dates on which some name in the same pull
        has a usable bar, and scheduled sessions that the archive holds for
        at least 90% of the names (a vendor-wide gap).
      - Nothing is filled or served after the pull's last session: the
        merged cache ends where the pull ends. A later archived bar stays
        archived, and a shorter pull never purges it.
      - A bar the vendor once served on a weekend or a scheduled holiday is
        never put back. Every update purges any archived bar on a date that
        is no session by these rules, and logs the dates.
      - A placeholder the vendor served for most names on an unscheduled
        closure looks like a vendor-wide gap. The read serves no archived
        bar on a declared closure. For `trading-live` before the read,
        `fearsignal archive-drop --date D --reason TEXT` removes such bars
        from both archives, with the reason logged.
      - Filled raw prices are put on the pull's basis by the split factor
        (volume the other way).
      - Filled adjusted closes are put on it by the dividend factor of
        their regime. The ratio of adjusted closes over the shared dates is
        constant within a run and steps where a dividend that differs
        between the pulls went ex. A fill takes the median of the five
        nearest dates of the run of the nearest earlier shared date (the
        first run before any); when the step falls inside the fill's gap,
        the archive's own dividend factor places the fill on the later side
        if it matches the later shared date's. A dividend the archive never
        knew cannot be placed inside a gap, so its step goes at the gap's
        end. One shared date that differs from both its neighbours, which
        agree, is a corrected bar and is left out.
    - **Same company.** It is decided on raw closes, which dividend revisions
      never move. A pull is another company's history (a reused symbol) if
      it shares fewer than 3 usable dates with the archive, or if fewer than
      half of the shared dates agree within 0.1% with the common ratio of
      raw closes. Such a pull is never merged, and the archived series is
      kept.
    - The output lists every name taken from the archive, or filled from
      it, and why. Archive files are written atomically.
  - **Inputs.** Every live input is hashed before and after it is loaded
    and copied byte for byte into `data/raw/prospective_reads/<time>/`
    before any outcome is computed.
    - The inputs are the two caches, the archive, the earnings calendar
      and the firings log.
    - The hashes are in the marker and the output.
  - **Overlap rule.** When the frozen history is put on a live pull's
    price basis (`data.align_adjustment_basis`), the per-ticker factors
    come from the overlap rows usable in full in both pulls, which is
    `to_panel`'s rule.
    - A bar one pull has broken (the frozen pull's SNDK 2026-11-23, say)
      cannot block the alignment.
    - Lows that one pull lacks on every overlap row of a ticker are left
      out of that ticker's rule. Closes and adjusted closes never are.
    - Each ticker needs at least two usable rows.
    - **The split factor** is the ratio of raw closes that most overlap
      rows agree with, within 0.01%. At least half of the rows must agree
      with it, on closes and on lows alike, or the read refuses (another
      company's history, or a basis that shifts). A row that disagrees is
      a bar one pull corrected: it is listed in the output's data report
      and changes nothing, because model 1 reads raw prices only as
      low / close and the panel takes the live pull only after the
      overlap.
    - **The dividend factor.** Adjusted closes must be one constant, with
      two exceptions. A single row that differs from both neighbours,
      which agree, is a corrected print: it is listed and left out. If the
      vendor revised a dividend that went ex inside the overlap, the ratio
      has a single step; the constant is then taken at the junction, and
      the step is listed. More than one step refuses.
    - The overlap is November 2026 (2,142 rows), and every live pull
      repeats it, so one corrected bar there must not stop the read or
      every `trading-live` run.
    - This changes no existing panel.
  - **The $5 price floor** (ND1's name filter) reads the vendor's
    split-adjusted close in the read's data, as on dev and 2026.
    - A split after a signal can therefore move a name across the floor
      for earlier sessions.
    - The read's event set is the one its data define, by the method
      that selected ND1.

## Hypotheses (the claims)

| id | claim | statistic | claimed if |
|---|---|---|---|
| **P2-1** | ND1's bearish information persists. A stock that gaps down on its own news on a calm day trails β × the AI basket over the next 20 sessions. | The declared gate series (calendar-time short-info excess, net of 10 bps a side), with t from the stationary-bootstrap long-run variance (block 20). The per-event mean is reported with CR1 s.e. by 5-session episode. | one-sided p < 0.05 **and** a per-event mean > 0 |
| **P2-2** | Model 1 is a better risk forecaster than EWMA. | The daily mean QLIKE differential at h = 20 between frozen v3's σ̃ and EWMA(0.94), over stock-days whose window ends inside the sample. Both are scaled by the **PIT dev level factors** in `outputs/trading/sizing_calibration.json`, which are the live sizing calibration. Its s.e. is the stationary bootstrap (block 20). | one-sided p < 0.05 for a negative differential |

**Multiplicity.** Holm over {P2-1, P2-2} at family-wise 0.10, with each
threshold capped at 0.05. So each claim needs p < 0.05.

**Operating characteristics, stated in advance.**
- **P2-1.**
  - If ND1's true effect equals its dev estimate (gate t 2.54 over 502
    sessions), the expected t over 400 sessions is about 2.3, for a power
    of about 0.73.
  - At half that effect the power is about 0.30.
  - The dev estimate is a selected maximum and an earlier study touched
    its events, so the realistic power is nearer the lower figure.
- **P2-2.**
  - At 2026's out-of-sample effect (−0.060), the expected t is about −1.8,
    for a power of about 0.57.
  - At the dev effect (−0.107), the power is about 0.94 with 2026's
    dispersion.

## Consequences (mechanical; `prospective.decide`)

ND's starting tier is its tier at the end of the sample. That is the
declared tier after the live monitors, recomputed on the sample's closed
events, on every firing logged up to the sample's end, and on every
logged firing on an in-sample event whenever it was logged. A firing
logged after the sample's end on a post-sample event does not count here;
it is part of the interim (below).

* **IR_post ≤ 0:** ND goes to **Tier 0** (sizing declaration, section 2).
  IR_post is computed on dev, 2026 and prospective events.
* **P2-1 claimed:** ND moves to **Tier 2**.
  - **Pending review.** During the sample, the guard may have suspended
    ND, or a second demotion sent it to Tier 0. Either puts ND at Tier 0
    pending a review on dev data only (declaration, section 7 and
    DEMOTION). In that case ND stays at Tier 0, and the output records
    `ND_tier_after_review: 2` for after that review.
  - A single demotion does not block the claim. The declaration says a
    family is promoted again only through this test.
  - Tier 3 still needs every ticket condition of the declaration.
* **P2-1's per-event mean or gate-series mean is ≤ 0:** ND goes to
  **Tier 0**. This includes a sample with no closed ND1 event.
* **Otherwise:** ND keeps its starting tier. A suspension is not undone
  by the read.
* **Risk yardstick.**
  - If P2-2's differential is worse than EWMA's by more than 1 s.e.,
    sizing switches to EWMA, matching the declared validation rule.
  - If P2-2 is claimed, the risk yardstick is confirmed.
* **How it is applied.** Once a read has completed under the committed
  declaration, `trading-live` applies its ND tier automatically
  (`live.family_status`).
  - The result is `outputs/trading/prospective/read.json` if it is the
    latest completed read byte for byte, and otherwise that read's
    git-ignored copy in `data/raw/prospective_reads/`. If neither matches
    the completion record, or the declaration is not in the checkout,
    `trading-live` refuses: it never falls back silently to the tiers
    before the read.
  - From then on the live monitors count afresh: only ND1 events signalled
    after the sample's last countable signal, and only their own firings.
  - **The interim.** Firings logged after the sample's end and before the
    read (on data through the read's last session at most), on events
    signalled after the sample's last countable signal, stand on top of
    the read's tier. A guard firing there suspends ND, and each demotion
    there lowers it by one.
  - The read's tier already includes every firing on an in-sample event,
    whenever it was logged, so it is not applied a second time. Nor is an
    interim demotion within 40 events of a demotion the read counted.

## Pre-registered replications (outside the Holm family)

The holdout_v2 note and the v2 log said the five v2 StepM survivors would
become this test's pre-registered hypotheses. They are tested here with a
fixed, strict rule. A replication carries no tier: it only makes the rule
eligible for a further, separately declared test.

| id | rule | statistic on the sample | replicates if |
|---|---|---|---|
| R-v2 (×5) | Each StepM survivor in `outputs/trading/v2/selection.json`: E7 at H 20, at H 40, and at H 40 with inverse-vol weights; E11 winners at H 5; E11F at H 10. | The per-event mean with CR1 t by episode, plus the placebo percentile (200 draws), as in v2. The one-sided p uses t(G−1), G = episodes: with about 10–20 episodes, the normal reference would overstate significance at the 1% level. | one-sided p < 0.01 (Bonferroni over five) **and** a placebo percentile ≥ 0.95 |
| R-HVOL2 | Straddles bought when σ̃ ≥ IV, minus the rest (H_VOL2). | H_VOL2's month-bootstrap difference. | one-sided p < 0.05 |

**R-v2 data.**
- All five rules read the earnings calendar:
  - E7 is defined on reaction sessions;
  - E11 and E11F exclude them.
- The read therefore uses a separate calendar fetched at read time with
  v2's method, `data/raw/earnings_calendar_prospective.json`.
  - The method is committed in `research/trading/earnings_calendar.py`.
  - It fetches monthly windows for all 134 symbols with Robinhood's
    `get_earnings_calendar`.
  - Each saved call records the UTC time its result came back; the merge
    orders calls by that time, never by file times, and stops if a call
    lacks it or two calls of one window that requested a common symbol
    share it.
  - It writes nothing unless every month is covered by every symbol.
  - It keeps the first of each (symbol, report date), and lists every call
    it used with its time and SHA-256.
- The read uses the byte copy taken at load and records its SHA-256.
- **Coverage.** The calendar must cover the sample in its windows and in
  its data (`prospective.calendar_covers`):
  - monthly windows from three months before the sample through its last
    month;
  - at least 5 report rows in each of those months that is complete by
    the sample's end. The month the sample ends in is not complete, and
    no countable event uses it;
  - reports from at least 90% of the universe in each full quarter;
  - a fetch time after the sample's end. For each window and symbol the
    merge uses only the newest call that requested it, so a superseded or
    trial fetch counts for nothing. It records the earliest call it used,
    so the rule holds for every window.

  The read checks this before its marker and refuses if the calendar does
  not cover the sample, unless a logged `--without-calendar REASON` is
  given. Then all five are reported as **not computable**: they are never
  computed on a calendar that does not cover the sample, and a malformed
  calendar is treated the same way.
- σ̃ (for E7's inverse-vol weights) comes from frozen v3.

**R-HVOL2** repeats `research/trading/v2/H_VOL.md`'s procedure unchanged,
including amendment 1.
- **Contracts.** The 10 names' standard monthly expiries whose entry
  session falls after 2026-11-27 and whose expiry is inside the sample:
  2027-01..2028-06, or 180 pairs.
- **Prices.** They are collected at read time from Robinhood's
  expired-contract history (`hvol.build_tasks` with those months).
- **Forecast.** σ̃ comes from frozen v3, with the PIT dev κ₂₀.
- **Scope.** It is reported only. Its code is not part of the lock.

## Reported only (no claim, no tier change)

* **SR1 and RF** on the sample (`prospective.v1_off_families`). SR failed
  dev and RF was not confirmed.
  - SR1 is reported by its gate statistic.
  - RF is reported as the declared RF1, by the criteria the 2026 read
    applied: A1, a variance ratio ≤ 0.85; and A2, a mean ≥ −0.5 s.e. at
    10 bps, at 25 bps and with a two-day delay. It is not re-selected on
    the sample.
* **The live monitors' record** at the end of the sample.
* **`trading-live` after 2028.** Ticket dating looks 25 sessions ahead.
  On the NYSE tables through 2028, `trading-live` runs until about
  2028-11-20. The 2029 holiday and half-day tables must be added by then.
  - After the read, that is an ordinary code change: the read's
    application checks only the declaration's hash.
  - Before the read, the read still runs from the declaration commit,
    whose tables cover the sample.

## Live monitors during the sample (they cannot affect the claims)

`fearsignal trading-live` applies the declared risk rules to closed
prospective ND1 events (`trading/prospective.py`). Both can only lower
ND's live tier. The read recomputes them, without logging, for ND's
starting tier.

**The firings log.** Every firing is appended to
`data/raw/nd_monitor_firings.jsonl` and stands from then on, even if a
later vendor revision would not reproduce it.
- The log is git-ignored, so the read's in-place checkout cannot remove
  it (like the read marker).
- Back up `data/raw` with the rest of the vendor data.
- Every field of every line is checked, with dates written YYYY-MM-DD.
  So is the count each line belongs to: the pre-read count, or a
  completed read's post-read count (its last countable signal, from the
  marker's completion records). A line the read or live cannot use makes
  it refuse, the read before any outcome is computed, and the read uses
  the byte copy taken at load.
- `trading-live` reads the log, checks it, recomputes and appends under
  one lock, so two runs at once cannot both log a firing the other would
  have covered. A run whose cache is older than a firing already logged
  in its count logs nothing. Each append is one call, starting on a fresh
  line. A line repeated by two runs, or by a log concatenated twice,
  counts once.
- **The log is the monitors' state.**
  - Every logged firing stands as it is. Logged firings are never
    re-spaced or merged with each other.
  - Each firing records the event it fired on (signal date and ticker),
    and is placed among today's events by that identity. A revision that
    adds or removes an earlier event therefore does not move it.
  - Today's recomputation adds only firings the log does not already
    cover: a new demotion must be at least 40 events from every standing
    one, on either side. Each firing it adds is appended to the log.
  - The read and live apply this one rule, so every demotion that counts
    is in the log.

**The standard error.** Both rules use the per-trade s.e. of the mean,
sd/√n.
- The first draft used CR1 by 5-session episode. Over a 40-trade window
  that rests on 3–12 episodes, and it is biased down and noisy.
- Run on ND1's own dev events, that draft demoted ND at event 85, on its
  selection sample.
- The per-trade s.e. keeps the dev clustering, because the operating
  characteristics below resample whole episodes. CR1 by episode is still
  reported, for the running mean only.

* **Sequential guard** (sizing declaration, section 7).
  - After every 25 closed events, ND is suspended (Tier 0) if the running
    per-event mean is below the dev mean (+2.32%) minus 2 s.e.
  - A suspension stands until a review on dev data only.
* **Demotion, rolling 40-trade** (conviction-tiers declaration).
  - After each closed event from the 40th on, ND drops one tier if the
    mean of the last 40 is below −1 s.e.
  - A further demotion needs 40 more events.
  - A second demotion means Tier 0, pending a review on dev data only.

**Operating characteristics of the monitors, stated in advance**
(`research/trading/monitor_oc.py`, `outputs/trading/monitor_oc.json`).
They are measured on dev only: ND1's 145 dev events, resampled by
episode to 110 closed events (about the sample's expected count), with
4,000 draws, starting from Tier 1.

| true per-event effect | guard suspends | at least one demotion | two demotions | Tier 0 by the end | Tier 0 under the first draft (CR1) |
|---|---|---|---|---|---|
| dev effect | 6% | 22% | 1% | 24% | 44% |
| half the dev effect | 18% | 42% | 5% | 46% | 58% |
| zero | 40% | 63% | 15% | 67% | 71% |
| -1% per event | 64% | 80% | 32% | 83% | 82% |
| -2% per event | 86% | 92% | 53% | 94% | 93% |

At the dev effect ND ends the sample at Tier 0 about a quarter of the time. That is the cost of a rolling −1 s.e. rule checked after every event, and it is a risk control's cost, not a claim's: the monitors never touch P2-1 or P2-2. When the edge is gone (zero), they reach Tier 0 two times in three; at −1% per event, five times in six.

Live reports show these monitors and the running per-event statistics.
They are interim looks for risk control only.
- They do not compute the P2-1 gate statistic or the P2-2 statistic.
- Nothing seen in them can change this declaration.

## Amendments

An amendment is allowed only with a logged reason, and only before the
read. Any change to a rule is judged on sessions after the amendment's
own commit. A declared closure is not an amendment (see "Sample and read").
