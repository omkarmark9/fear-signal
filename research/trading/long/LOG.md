# CW log (research/trading/long/CW.md, section 9)

Amendments are logged here with their reason, only before the read. Build notes and corrections of fact
are logged here too. Newest last.

## 2026-12-03: build (not amendments)

The declaration (`CW.md`, commit `94be5b0`, 2026-12-02 23:40 UTC) was committed with its config before
any code existed and before any return was computed. The build workflow named generic paths; where they
differ, the declaration governs (CW.md, "Files"):

| workflow's name | declared name (used) |
|---|---|
| `config/trading_long.json` | `config/trading_long_cw.json` (the judge's bytes; SHA-256 `cf78437c…8619`) |
| `research/trading/long/DECLARATION.md` | `research/trading/long/CW.md` |
| `research/trading/long/paper.py`, `read.py` | `cw_paper.py`, `cw_read.py` (rule `cw.py`, dev `cw_dev.py`) |
| `tests/test_long_*.py` | `tests/test_long_cw.py` |
| `outputs/trading/long/dev/results.json` | `outputs/trading/long/CW/dev/dev_result.json` (+ `results.md`, `RUNLOG.md`) |
| `outputs/trading/long/paper/ledger.jsonl`, `paper_<date>.json` | `outputs/trading/long/CW/paper/{tickets,fills,marks,exits}.jsonl`, `session_<date>.json` |
| new registry `outputs/trading/long/trials.jsonl` | the same (CW1, CW2; series in `outputs/trading/long/CW/dev/trial_series.parquet`) |

Choices the declaration leaves open. None changes an event set, a gate or a read statistic:

1. **Finite residuals.** `cw.residual` sets a non-finite u* to NaN, so n counts finite u* as declared. The
   dev counts reproduce the designer's exactly (CW1 190 / 21 days / 103 + 87 / 87 names; CW2 117 / 18 /
   80 + 37; CW1 without the ND1 block 197; DW H 63 201), before any return.
2. **The lock** lists `cw_lock.py` (git, lock and environment helpers that the dev run, the tracker and the
   read share) besides the files CW.md names: a superset, never fewer.
3. **C2's z-scores** are taken per signal day across that day's engine-entered winners (days with at
   least 3), with the sample s.d. (ddof 1).
4. **Random-name placebo.** One generator per variant, seeded 20261202, 1,000 sequential draws; like model
   2's placebo it has no re-entry rule. Each draw keeps the real signal days and new-name counts.
5. **Gate calibration** runs `placebo.gate_once` 300 times in one process on the dev-cut prices, with the
   generator `[20261202, rep]` that `placebo.calibrate` uses. `placebo.calibrate` itself is not called:
   its workers load the full trade cache, whose 2026 bars the dev run may not read.
6. **Paper share counts** use a notional of $10,000 per position (Tier 0, informational only).
7. **What the tracker tracks.** Its first session is the first session after the declaration commit
   (2026-12-03). It tracks only the positions it issues; names the rule still holds from earlier cohorts
   are neither tracked nor marked. So no return of any session in 2026-01-02..2026-11-27 is computed,
   and the first cohorts are smaller than dev's first, as CW.md 6.1 says.
8. **The interim look** computes the gate series with `cw.calendar_time`, the engine's calendar-time
   accounting extended to positions still open at session 242 (their exit cost not yet charged). On
   closed books it equals `engine.run_cohorts`' `ct_excess_net` (tests).
9. **Coverage.** The tracker and the read measure a session's usable bars in the price cache (open and
   close) and in model 1's panel (a return). The read's closures are `config/live_closures.json` plus its
   `--closed` dates.
10. **Open positions on dev** (signal side): median 25, at most 31 after any open. The designer's "at most
    33" counted positions sold and bought at the same open twice.
11. **Tier 1 sizing** (CW.md section 7) is not implemented in this build. The tracker issues Tier 0 paper
    tickets; it must be written and locked before any Tier 1 ticket, which can only follow a claim.
12. **The 2029 NYSE tables.** Until they are added, the tracker writes a planned exit of null when the tables
    end, and the read refuses (operational, not an amendment; CW.md 10.8).

## 2026-12-03: the dev run (once)

Run from the lock of commit `fcf9855` on a clean tree, 00:04-00:13 UTC; start logged before any return
(`outputs/trading/long/CW/dev/RUNLOG.md`). **Not adopted on dev**: gates (a) and (d) pass; (b), (c) and (e)
fail. CW1 (the 1-SE choice): gate mean +4.10 bp/day, s.e. 2.94, t +1.40; SPA_c calibrated p 0.150; C3 fails
(mean e - same-stock base -2.56%); StepM does not reject (t +1.40 against a first critical t of 3.15); DSR
0.098; PBO 0.172; placebo percentile 0.989; per-event CR1 t +1.13. Detail: `results.md`, `dev_result.json`.
The headline power branch is therefore delta_min (power 0.165). Observations, reported only, with no
consequence:
- the 1/H series has t +0.34 against the gate's +1.40 (CW.md 3.5 expected nearly the same t): the gate
  weights open positions equally at every leg, the 1/H series holds each cohort at buy-and-hold weights,
  and CW1's events are right-skewed (median -2.70%, mean +2.92%);
- the random-name placebo's gate means centre at -1.71 bp/day, not 0 (the beta x basket benchmark on U_t's
  names over dev), so the placebo percentile and the t against 0 measure different things;
- without power_cooling (48 of 190 events) CW1's gate t is -0.08.

## 2026-12-03: the lock replaced before the first countable schedule day (not an amendment)

The tracker's rehearsal on dev inputs (2025-01-02..2025-12-31, 250 sessions, written outside the repository)
reproduced the dev run's engine events exactly: all 87 CW1 and 37 CW2 events signalled in 2025, the same
exit sessions, excess within 1e-6 (the ledger's rounding); its interim look (2025-12-19) wrote only
"continue". Three robustness fixes to `cw_paper.py` followed, with a test: a session caught up late is
checked on its own data (coverage, sessions held); a crash between files cannot duplicate a position on the
rerun; two live caches ending on different sessions refuse cleanly. `cw.py`, `cw_dev.py`, `cw_read.py` and
the dev result are unchanged. The countable cohorts are unchanged too: they follow the first lock commit
(`fcf9855`, 2026-12-03 00:04 UTC), so cohorts 2026-12-07..2028-08-09 and sample 2026-12-08..2028-11-08.

## 2026-12-03: review fixes before the first countable schedule day (not amendments)

The review of `7e35c6f` confirmed F1 and VP-1..VP-4 and listed F2..F4 and VP-5..VP-10 as minor. Every
change below is committed before 09:30 New York on 2026-12-07, while CW.md 6.1 still lets the lock be
replaced freely. The countable cohorts stay 2026-12-07..2028-08-09 and the sample 2026-12-08..2028-11-08:
they follow the first lock commit (`fcf9855`, 2026-12-03 00:04:18 UTC), and a new lock commit made now
precedes the first countable open under either reading of 6.1. `cw.py` (the rule, SHA-256 `e81e1fc5…826d`)
and `cw_dev.py` are unchanged, so the dev result stands; the dev gate was not run again.

**Tracker (`cw_paper.py`).**
- **VP-2.** Each fill records the position's planned exit open (the H-th session after its entry, on the
  calendar of the fill). The sell or roll ticket is written at the close before that open, whatever the
  schedule now says; if the planned open is no longer a session, the position leaves at the first session
  after it. Nothing raises: a sell after a day that is no longer a schedule day, a fill or an exit off its
  planned open, a held position whose entry session was later declared closed, and a cohort issued fewer
  than 21 sessions after the last one each write a `calendar_correction` row to the new
  `divergences.jsonl`. Every position gets one closing ticket and one exit. Tests: a closure declared after
  the tracker processed it (and one on the open the sells were written for), and a retracted closure. On
  the code at `7e35c6f` the first raises "AMKR exits at the next open but 2025-07-09 is not a schedule day".
- **VP-1.** Before any buy, the names the variant still holds after the next open are dropped. Each drop
  writes a `held_not_rebought` divergence citing the recomputed path: the rule's selection dates for the
  name around the held cohort and whether the recomputed path still selects it on the held signal date.
  Every session file now records the SHA-256 of the input files: `prospective.live_inputs_sha256()` less
  model 2's own files, so model 1's live panel, the price cache and the archive (the dev inputs in the
  rehearsal). It also records a SHA-256 of the panel itself through the session (every price and
  rule-feature frame, values, dates and names). The file hashes change at every refresh; the panel hash
  changes only when a bar through that session changes, so two session files show whether past bars were
  revised. Test: a revised past bar between runs (NVTS's bars through 2024-07-26 re-scaled by 1.5 make the
  rule select it again on 2025-02-04 while it is held). The code at `7e35c6f` holds NVTS twice in each
  variant there.
- **VP-3.** The coverage floor is the read's: max(0.75 x 134, 0.90 x (134 - exits before the session)),
  for the price cache and for model 1's returns. Exits come from the new committed, append-only
  `config/trading_long_cw_exits.json` (ticker, date = the last session, reason, source; optionally
  declared_utc), which is not locked: it grows during the sample. An entry must name a universe ticker
  once, with a reason and a source, and its date must be the name's last usable bar in both caches with
  none after it. Each session file records the floor, the counts and the declared exits. Test: 14
  departures refuse undeclared and run declared, a departed held name keeps its last value, and 34
  departures refuse.
- **VP-8.** A fill carries its ticket's late flag (`ticket_late`). A late ticket's fill notes that it is a
  paper reconstruction, not an order that could have been placed; the position is still tracked.
- **F2.** On schedule days the session file records every name's raw close at that close. On every run,
  each recorded schedule day's $5 floor uses the recorded closes where they are finite, in the tracker's
  own recomputation and at the read. Each name-day where the recorded close and today's data fall on
  different sides of $5 is listed: a `recorded_close` divergence in the tracker, a correction of fact at
  the read.
- **Tier.** Tickets carry the tier the read's consequence gives: 1 only for CW1 cohorts signalled after a
  completed read whose consequence is Tier 1, else 0. Sizing is the operational step in item 4 below.

**Read (`cw_read.py`).**
- **VP-4, VP-5.** The read loads the data and runs all its data checks before the start record. A
  refusal writes nothing, so a later complete read is a plain first read. The checks:
  - the price dates from the 2024-01-02 anchor through the sample's last session must equal the sessions
    held, since the rule's schedule counts the data's own dates from the anchor;
  - no declared closure has bars;
  - every declared exit up to the sample's end is the name's last usable bar;
  - every one of those sessions has usable bars for the floor in both caches.

  The coverage check now starts at the anchor, not the sample: the rule runs on that history. On dev the
  lowest count from 2024-01-02 is 123 names in both caches, against 121 needed. The input files are
  hashed before loading and again after, and a refresh in between refuses. Exits are the committed file's
  plus `--exited`; a ticker in both must carry one date. With a lock check (`verify`), the file's committed
  revisions must only ever have grown. Test: data that end early, a missing session before the sample, a
  thin session before the sample and a bad exit each refuse with nothing written; the complete read then
  writes start and complete.
- **F1.** Reported, with no consequence:
  - the sessions by the number of countable cohorts held at the close, with the gate's mean and share of
    its sum on each;
  - the gate over the full-book sessions;
  - the cohort-equal-weight series: the gate's construction with the cohort as the unit, each leg
    averaged over the cohorts holding it;
  - the share of the gate's sum from the first and last 42 sample sessions.
- **F2.** As above: the event set uses the recorded closes for the $5 floor and lists the disagreements.
- **F3.** C3 is reported as declared (e net of the round trip minus a gross base) and like for like (the
  base net of the same round trip, which equals gross e minus the base). `C3_pass` follows the
  like-for-like value. C3 is reported only at the read.
- **F4.** IR_post is computed on the sample's CW1 events only; see item 3 below. The pooled dev-and-sample
  version is reported next to it.

**Lock (`cw_lock.py`).** **VP-6.** `research/live/livecal.py` is in `LOCKED` and in `CLEAN_PATHS`. It
supplies the sessions, declared closures, finality, next sessions and the tables' end, so it fixes the
tracker's and the read's dates. `code_sha256` in every row records it too. Because model 1's live path
edits livecal.py, a later change to it needs a CW re-lock (item 1).

**Clarifications and decisions before the first countable day (VP-9, VP-10, VP-7, F4).** CW.md's builder
footer repeats them.
1. **The countable start is fixed by the first lock commit** (`fcf9855`). CW.md 6.1's "the commit of the
   lock then in force" is read this way; no later lock commit moves the start.
   - A replacement before 09:30 New York on 2026-12-07 is free.
   - After that, an operational re-lock is neither an amendment nor a move of the start. Operational
     means: the exchange's calendar tables (`src/fearsignal/trading/calendar.py`, `forecast.HALF_DAYS`),
     or a `livecal.py` change that alters no session, closure, finality or session count for a date the
     tables already covered. Its reason goes into this log.
   - Any other change to a locked file is an amendment under section 9. A restart that section 9 calls for
     is stated by the amendment itself, never implied by a lock commit's time.
2. **"No 2026 event enters IR_post"** (CW.md 6.7) means no event of section 5's closed window,
   2026-01-02..2026-11-27. The countable cohorts' events, entered from 2026-12-08 on, are sample events.
3. **IR_post (F4), decided now:** `sizing.ir_post` over the sample's CW1 events at 10 bps, about 190
   events with N_eff about 21 ISO weeks. CW1's dev events no longer enter. The pooled dev-and-sample
   version, 6.7 as first written, is reported next to it.
   - **Why.** The dev events carry the hindsight of a universe chosen in 2026: C3 is -2.56% (-2.36% like
     for like), and the 7 CW1 events in names listed inside the era average +23.6% against +2.13%.
     Same-stock-adjusted dev events (e - base_i) measure another quantity, timing against the name's own
     drift, and would mix two measures in one estimate.
   - **Effect on the tier.** The tier rule (6.7's table) is unchanged. A claim already needs a positive
     per-event mean on the same events, so every claim gives IR_post > 0. With the dev mean at +2.92%, the
     pooled version gave the same tier for every claim too. Only the size changes: IR_post is smaller
     (on dev events alone it would be 0.0048, from IRhat 0.097 over 21 weeks).
   - **Forking path.** The decision follows the dev result, which is disclosed here. It is made before
     any sample event exists and can only lower the size.
4. **Tier 1 sizing (VP-10)** is an operational step outside the locked code, declared now. It executes
   CW.md section 7 unchanged:
   - RB = min(0.25% of NAV, 0.25 x IR_post) / (1 + (n - 1) rho_t);
   - notional = RB x NAV / sigma_tilde_i(63), and shares = floor(notional / the raw close at t), bought at
     the t+1 open;
   - CW gross <= 40% of NAV within the 60% tactical total, with research/trading/declaration.json
     sizing_and_risk sections 3-8 (caps, brakes, execution). A breach scales the day's new CW tickets pro
     rata; open positions are never force-sold;
   - shares only, bought only, no options; a roll keeps the shares and buys or sells the difference at the
     open; section 7's monitors after promotion.

   Its inputs are pinned now:
   - only CW1 tickets the tracker marks Tier 1;
   - IR_post as the read records it, not re-estimated: declaration.json section 2 is not among the
     sections CW.md 7 adopts;
   - n = CW1 positions opened in the last 5 sessions including today's;
   - rho_t = `sizing.equicorrelation(rf.r, rf.eligible, t)`;
   - sigma_tilde_i(63) = kappa_40 x `sizing.unscaled_sigma_tilde(rf.sigma, rf.P_calm, rf.P_stressed,
     rf.P_panic, [], 63, A, s)`, with frozen v3's A and s and kappa_40 = 0.9548 from the committed
     `outputs/trading/sizing_calibration.json`, whose `use` is "regime";
   - NAV = account equity at the signal close.

   It writes its own append-only record citing each tracker ticket id and changes nothing the tracker or
   the read writes. It only executes this pinned formula, so writing or running it after the read is not
   an amendment.

   **Why not lock it now:**
   - **The formula needs account state.** NAV, the other families' positions (the per-name, per-segment
     and tactical caps, cash, ex-ante volatility, stress loss) and the brakes on tactical drawdown and the
     account's peak are account state the locked code cannot see, so a locked part would still need an
     operational rest.
   - **No fix after the read.** Tier 1 starts only after the read, and section 9 allows no amendment after
     it, so a defect found then in locked sizing code could not be fixed. Section 7's formula itself is
     already locked byte for byte in CW.md.
   - **It cannot be tested now.** The live loaders cannot be exercised before the lock (they read
     holdout.parquet), so locked sizing through them would be untested.
   - **The consequence is still consumed mechanically.** The locked tracker marks the tier the read's
     consequence gives.
5. **Power, restated (VP-7).**
   - **On the invested sessions.** On dev's 484 invested sessions (2024-01-03..2025-12-05, the sample's
     shape; committed `daily.parquet`, `CW1_ct_10`), se_p is 3.12 bp/day, against the declared formula's
     2.99. Power is about 0.16 at delta_min (2 bp/day, 0.158), 0.36 at 4 bp/day (0.359) and 0.37 at the
     dev mean (4.10 bp/day).
   - **An upper bound.** These figures are P(t >= 1.645) alone, so they bound the three-part claim from
     above: it also needs a per-event mean > 0 and a mean > 0 at 25 bps.
   - **Unchanged.** The claim and its threshold do not change.
6. **The gate's ramp (F1), reported only.** These figures come from the committed dev outputs:
   `daily.parquet` and `events_CW1.csv`; the cohort series re-runs each committed cohort alone on the
   dev-cut prices and matches its committed events exactly. On the 484 sessions (gate +4.26 bp/day, t
   +1.37), split by cohorts held at the close:

   | cohorts held | sessions | gate mean | share of the gate's sum |
   |---|---|---|---|
   | 1 | 42 | +18.78 bp/day | 38.3% |
   | 2 | 42 | +14.57 bp/day | 29.7% |
   | 3 (full book) | 399 | +1.71 bp/day (t +0.55) | 33.1% |
   | 0 (the last exit open) | 1 | | -1.1% |

   - **The opening stretch.** The first 21 sessions, cohort 1 alone with 15 names, give 35.5%.
   - **First and last 42.** The first and last 42 sample sessions give 42.2% and 18.1% (60.3%).
   - **Cohort-equal weight.** It gives +2.52 bp/day (t +0.80) on the 484 sessions, and +2.43 (t +0.82)
     on the 502.
   - **The review's attribution.** The review's skeptic traced most of it to cohort 1, the largest
     cohort because it entered an empty book, which cannot recur since the rule runs from the anchor.
   - **CW.md line 159 does not hold on dev.** It said the 1/H series would show nearly the same t.
   - **What this changes.** Nothing changes in the gate, P-CW or the dev verdict: changing the gate now
     would let the dev result shape P-CW, which CW.md 4.7 and section 9 forbid.
   - **At the read.** It reports the same items on the sample. `results.md` has a dated addendum with
     these figures.

**Checks on this code, before the lock is replaced.**
- **CW tests.** `tests/test_long_cw.py` has 31 tests. 30 pass; the VP-6 test reads the committed lock and
  waits for the replacement.
- **Other suites.** `tests/test_trading_engine.py`, `test_trading_pipeline.py` and `tests/test_live_*.py`:
  115 passed.
- **The defects reproduce on the old code.** Run against the tracker at `7e35c6f`, the VP-2 scenario
  raises and the VP-1 scenario holds a name twice in each variant.
- **Dev rehearsal.** The tracker's dev rehearsal (2025-01-02..2025-12-31, 250 sessions, written outside the
  repository) reproduces the dev run's engine events:
  - all 87 CW1 and 37 CW2 events signalled in 2025;
  - the same exit sessions, each held H sessions;
  - excess within 1e-6, the ledger's rounding;
  - its interim look (2025-12-19) writes only "continue".
- **The same record as at `7e35c6f`.** Its record is row for row the rehearsal's at `7e35c6f`: 276
  tickets, 194 fills, 14,679 marks and 124 exits, with the same ids, values and session decisions. Only the
  code hashes, the write times and the new fields differ. On fixed dev data it writes no divergence.

**After the lock replacement (`c7b5c2a`, 2026-12-03 02:24 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree: the locked files, src/fearsignal's
  tree `e448f965…` and the environment all match.
- **The countable dates are unchanged.** `countable_after` is still the first lock commit's author time
  (`fcf9855`, 2026-12-03 00:04:18 UTC), so the cohorts are 2026-12-07..2028-08-09 and the sample
  2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`).
- **Tests.** `tests/test_long_cw.py`: 31 passed.
- **The rehearsal ran on the locked tracker.** Its rows carry `cw_paper.py` `7c0959cc…`, the locked hash.
