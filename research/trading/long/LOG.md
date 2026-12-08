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

## 2026-12-03: second review's fixes before the first countable schedule day (not amendments)

The second review (of `3dd6eec`) asked for items A-G in the tracker, the read, the lock module and the
tests, and for record H. Every change below is committed before 09:30 New York on 2026-12-07, while CW.md
6.1 still lets the lock be replaced freely. The countable cohorts stay 2026-12-07..2028-08-09 and the
sample 2026-12-08..2028-11-08: they follow the first lock commit (`fcf9855`). `cw.py` (SHA-256
`e81e1fc5…826d`) and `cw_dev.py` are unchanged, so the dev result stands; the dev gate was not run again.
CW.md's builder footer has a new record that replaces round 1's data-rule bullets.

**A. One cohort per slot (`cw_paper.py`).** Slot k is the schedule day at session 21k from the anchor on
today's calendar (the sessions held, every declared closure and retraction applied). Every buy and roll
ticket records its slot (`slot`), and every session file records the slot it processed (`slot`: index,
day, status) and any slot it issued late (`late_slots`). Slots are keyed by these recorded indexes, not by
dates, so a slot keeps its identity when a later closure or retraction moves its day; a record without
them (an earlier version) counts by its schedule day. Each variant has at most one cohort per slot:
- **A restored schedule day whose slot already has its cohort** (a closure on it retracted after later
  sessions ran, so the slot's cohort was issued on the shifted day) issues nothing. One
  `calendar_correction` per variant (`cohort:<variant>:<day>`) cites that cohort: the day it was processed,
  its signal dates and names, and the names the rule selects on the restored day, not bought. Round 1's
  backstop stays: positions entered after the restored day count as held, so no name is held twice.
- **A slot whose day was already processed as a non-schedule day** (a closure retracted after that day ran
  but before the shifted schedule day's run) and has no cohort gets it at the next session: the rule's
  selections on the slot's day (the signal date), tickets flagged late with a `late_cohort` record, a
  `calendar_correction`, fills at the next open. The cohort exits at its slot's exit open (B), so it is held
  fewer than H sessions, flagged at the exit.
- Nothing is dropped silently: every schedule day is either its slot's cohort, a correction citing the
  slot's cohort, or (stopped) a session file saying why.

**B. Exits on today's calendar (`cw_paper.py`).** A position's exit open is the session 21k + 1 + H from the
anchor on today's calendar, k its slot: entry + H for an on-time fill. The sell or roll ticket is written at
the close before that open, so a closure declared or retracted before the sell moves the exit with the
calendar: exactly H sessions, no correction. The fill's `exit_planned` stays on the fill and the exit row;
each cohort whose exit open moved after its fill gets one `exit_moved` divergence (not a correction). If
that close has already passed when the calendar moves, the sell goes at the next open with a
`calendar_correction` (`sell:<ticket>`). A closing ticket once written executes at the first session after
its write date in today's data. An exit beyond the NYSE tables (after 2028-12-31) no longer raises at the
fill: `exit_planned` is null and the position stays open and marked; the tracker refuses cleanly only at a
session whose next session the tables do not cover (`check_fresh` too, which raised a ValueError before).
Round 1 exited at the open planned at the fill, so a closure declared before the sell gave 62- or
64-session exits flagged as corrections (the second review's v01 EXIT_EARLY).

**C. Pinned closes (`cw_paper.py`, `cw_read.py`).** The tracker's first real run (the one writing its first
session file) writes `pinned_closes.json`, exclusive create: every name's raw close on every session from
the 2024-01-02 anchor through the last session before `track_from`, at full precision. Its SHA-256 is in
that first session file and in every later one, and a run (and the read) refuses when the file is missing
or changed. Every session file now records every name's raw close at its close (`raw_closes`, full
precision; `schedule_closes` stays on schedule days). `recorded_closes()` merges the pin and the session
files (a session file's close wins), and both $5 floors use it: the tracker's recomputation and the read's
event set. Round 1 used the schedule days' closes from the tracker's start only, but the floor also enters
ND1's block on every day and the CW set on the schedule days before the start that the rule's no-re-entry
looks back to, so a split after the start could still change the path (the review's r07 AMAT 13:1 and v06
GLW cases). Disagreements are `recorded_close` divergences in the tracker and corrections of fact at the
read. A dry run writes nothing; a rerun never rewrites the pin; the rehearsal pins from dev data.

**D. Exit retractions (`config/trading_long_cw_exits.json`, `cw_paper.py`, `cw_read.py`).** The exits file
gains an append-only `retractions` list (ticker, date, reason, source, declared_utc). `load_exits` returns
the exits less the retractions, as livecal subtracts retracted closures. A retraction of an exit never
declared, an exit or a retraction listed twice, and a retraction without exactly those keys refuse; a
ticker stands declared at most once. The read's `check_exits_history` checks both lists append-only over
the file's committed revisions. Round 1 had no way to withdraw an exit declared in error: a name whose bars
resumed (the review's v07 AAOI case) refused every run for good.

**E. Revision visibility (`cw_paper.py`).** Every session compares the rule recomputed on today's data
(recorded closes applied) on every past slot the tracker issued with the buy and roll tickets issued for
it: one `selection_revised` divergence per name and side ("selected on today's data, not issued" or
"issued, not selected on today's data"), with ids deduplicated across runs; names recorded as
`held_not_rebought` when issued are not repeated. Each session file records the panel's SHA-256 through
the session and through the previous session on the same data (`panel_through_previous_session`), as audit
fields; a hash change alone writes nothing. Round 1's docstring said the panel hash changes only when a past
bar changes: it changes at every session (it covers the new bar) and with every dividend re-adjustment of
the live caches, so it cannot signal a revision; the docstring is corrected.

**F. Lock check (`cw_lock.py`, `cw_paper.py`).** Every tracker run (live, dry run and rehearsal) first runs
`cw_lock.check_files()`: each locked file's SHA-256 against `config/trading_long_cw_lock.json` (neither git
nor the tree's cleanliness) and refuses, writing nothing, on a mismatch or a locked file missing from the
lock. The command line checks before loading any data. The read keeps `verify_lock` (files, src/fearsignal's
tree, the environment, a clean tree).

**G. Wall clock.** Every time-dependent path takes an injected `now`: the tracker's `run`, `session`,
`check_data`, `check_fresh`, `correct` and `main`, the read's `read`, `preflight` and `main`, and
`cw_lock.make_lock` (made_utc). The read's run-log lines now take the read's clock (they read the wall
clock even when a clock was injected), and its search for an earlier read consults git only when it writes
into this repository. The tests inject every clock, declare no closure unless a test does, and keep the
tracker's and the read's state, the exits file and the lock they check in temporary files.

**H. IR_post (F4).** F4 was accepted by the orchestrating session on 2026-12-03, before the countable start
(2026-12-07 09:30 New York) and before any sample data existed: IR_post is `sizing.ir_post` over the
sample's CW1 events only, and the pooled dev-and-sample version is reported next to it. It governs the read
in place of CW.md 6.7's wording (round 1's item 3 above gives the reasons; `cw_read.py` computes it so).

**Checks on this code, before the lock is replaced.**
- **CW tests.** `tests/test_long_cw.py` has 41 tests, all passing. The 10 new ones:
  - A: a schedule day closed from the start and retracted mid-holding (no double hold, one cohort per
    slot, a clean ledger); a slot whose day ran as a non-schedule day gets its cohort late.
  - B: a closure declared before it moves the exits (exactly H, no correction); a planned exit open
    declared closed before its sell ticket; an exit beyond the tables stays open, and the tracker refuses
    only when the next session is not covered.
  - C: the pin is written once and checked; a split after the start leaves the tracker's path and the
    read's countable event set unchanged.
  - D, E, F: an exit declared in error refuses until retracted; a revised past bar gives selection_revised
    rows and a hash change alone gives none; every run checks the lock first and writes nothing on a
    mismatch.

  Changed tests: the read's exits-history test now uses a real multi-commit git repository in a temporary
  directory. `_ledger_ok` checks one cohort per slot and each closing ticket against the slot's exit open
  on today's calendar. The tracker tests run on the synthetic world with its $5 floor taken from its own raw
  closes, as `signals.rule_features` builds it. With the pin the tracker's floor follows the raw closes, and
  the plain synthetic world passes every name although 4 names close below $5.
- **Wall clock.** By inspection, the only wall-clock reads in `cw.py`, `cw_paper.py`, `cw_read.py` and
  `cw_lock.py` are `livecal.now_utc` and `cw_lock.utc_now`, each behind an injectable `now` default.
  `cw_dev.py` reads the wall clock only for its own run log and runtime. The suite also ran with both
  functions patched (scripts outside the repository, no package added):
  - at 2026-12-08T15:00Z and at 2028-11-09T00:00Z, 41 passed each time;
  - the patched clocks were not called once during either run.
- **A on dev 2025** (dev inputs cut at 2025-12-31; closures simulated in memory; every run the tracker's
  entry point on the data cut at that session; track_from 2025-01-02, through 2025-07-31; written outside
  the repository). In all five cases no name is held twice, every position has one closing ticket and one
  exit, and each variant has one cohort per slot.
  - **2025-04-04 retracted nine sessions later.** The restored day issues nothing. One correction per
    variant cites slot 15's cohort, issued on 2025-04-07 (10 and 7 names not bought). The 2025-04-07
    cohort exits at the slot's exit open, held 62, flagged.
  - **2025-05-06 retracted before the 2025-05-08 run.** The same, citing the 2025-05-07 cohort. The
    2025-02-04 cohort's sells, written at 2025-05-07's close for 2025-05-08 before the retraction, execute
    there: held 64, flagged.
  - **2025-03-06 retracted after two shifted schedule days** (2025-03-07 and 2025-04-07). One correction
    per variant cites the 2025-03-07 cohort. Both shifted cohorts exit at their slots' exit opens, held 62,
    flagged.
  - **The non-schedule control** (2025-03-12 retracted after the 2025-04-07 run). No cohort is added or
    dropped.
  - **The gap** (2025-03-12 retracted before the 2025-04-07 run). That run issues slot 15's cohort late:
    2025-04-04's selections, 7 buys and 3 rolls in CW1 and 7 buys in CW2, flagged late, filled at
    2025-04-08, exiting at the slot's exit open (held 62, flagged). The 2025-01-02 CW1 cohort's exit open
    (2025-04-07) had passed without a sell when the calendar moved, so its 7 positions leave at 2025-04-08,
    each with a `sell` correction.
- **B on dev 2025** (the second review's v01 scenarios: track_from 2025-02-03, through 2025-08-29).
  - **EXIT_EARLY.** 2025-05-07, the 2025-02-04 CW1 cohort's planned exit open, is declared closed on
    2025-04-30, before its sell. It gives 48 exits, all held exactly H, with no calendar correction and 4
    `exit_moved` rows; round 1 gave 62- and 64-session exits there.
  - **All seven scenarios** (LATE_A, R_A, R_B, SELLPEND, ENTRY_0307, PROMPT_0306 and EXIT_EARLY). No double
    hold, no ledger problem, one cohort per slot. Every exit held other than H carries its reason: a cohort
    that entered after its slot's entry open (H - 1 on the rule's exit date), or a sell written before the
    calendar moved (H + 1).
- **C, the split cases.**
  - **v06 GLW (dev).** P = 2025-03-06, tracker start S = 2025-04-04, a 10:1 split simulated on 2025-05-12.
    The rule at t does not select GLW at S (it holds it from P). With round 1's recorded closes the
    recomputation would select it at S. With the pin it does not, and the path equals the rule at t through
    the day before the split. The tracker, run daily from S through the split, does not buy it, writes one
    `recorded_close` row (GLW, 317 sessions) and no `selection_revised`.
  - **r07 AMAT (synthetic, the real countable start).** AMAT is selected on the practice day 2026-11-05
    and so not on 2026-12-07. After 13:1 AMAT and 46:1 NVDA splits in 2027, every session's closes from
    the tracker's start alone (more than round 1 recorded) would still select AMAT on 2026-12-07 and change
    that cohort (AMAT, FLEX). With the pin the countable set is unchanged through 2027-01-14.
- **D, v07 AAOI (dev).** AAOI's exit is declared at 2025-05-30 and its bars resume on 2025-06-16. The runs
  of 2025-06-16 and 2025-06-17 refuse; after the retraction the 2025-06-18 run catches up all three
  sessions. A retraction of an exit never declared refuses.
- **Dev rehearsal on this code** (scratch lock of the files on disk; 2025-01-02..2025-12-31, 250
  sessions):
  - every row equals the rehearsal at `3dd6eec`, id for id and in order: 276 tickets, 194 fills, 14,679
    marks and 124 exits, apart from the code hashes and the new fields (`slot` on tickets, `exit_planned`
    on exits);
  - no divergence;
  - all 87 CW1 and 37 CW2 events signalled in 2025, the same exit sessions, each held H;
  - the session files differ only in the new fields (slot, pin and lock SHA-256, raw closes, the panel hash
    through the previous session) and the exits file's hash, which changed with the file;
  - the pin covers 2024-01-02..2024-12-31 (252 sessions) and leaves the path unchanged: on dev the data's
    floor already equals the raw closes'.

**After the lock replacement (`59bddc3`, 2026-12-03 04:58 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree: the locked files, src/fearsignal's
  tree `e448f965…` and the environment all match. The tracker's `check_files()` passes too (lock SHA-256
  `f8ce1589…`).
- **The countable dates are unchanged.** `countable_after` is still the first lock commit's author time
  (`fcf9855`, 2026-12-03 00:04:18 UTC), so the cohorts are 2026-12-07..2028-08-09 and the sample
  2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`).
- **Tests.** `tests/test_long_cw.py`: 41 passed. `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py`
  and `tests/test_live_*.py`: 115 passed.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`,
  written outside the repository):
  - its rows carry `cw_paper.py` `05a1028a…`, the locked hash;
  - they equal the rehearsal at `3dd6eec` row for row, apart from the code hashes and the new fields: 276
    tickets, 194 fills, 14,679 marks and 124 exits, and no divergence;
  - all 87 CW1 and 37 CW2 events signalled in 2025, each held H to the dev run's exit session;
  - its session files record the pin (`aed0e156…`, 2024-01-02..2024-12-31), the lock (`f8ce1589…`) and the
    new exits file's SHA-256 (`30a8479f…`).

## 2026-12-03: third review's fixes before the first countable schedule day (not amendments)

The third review (of `23f43cd`) found that a crash on a roll day could leave a record the rerun refused with
an IndexError (F1), that the tracker's lock check left src/fearsignal unchecked (V2-1), that a restored
schedule day's record hid its slot from the revision check (V2-2), that the lock refusal's wording did not
match CW.md, that the read accepted an empty or incomplete record (RV2-1), that a late session caught up
after a split recorded re-scaled closes (RV2-2), and that a run with nothing pending still pinned the closes
(F4). Every change below is to the tracker, the read or the lock check, made before the first countable
schedule day (2026-12-07 09:30 New York); none touches the rule (cw.py and cw_dev.py are byte-identical), the
schedule, the claim or the sample, so none is an amendment (CW.md 6.1; the countable start stays fixed by
`fcf9855`).

**A. Crash repair (`cw_paper.py`; F1).**
- **A partial run of the session is ignored.** A rerun of session D ignores every row an earlier, partial
  run of D left (data_through == D) when it computes the tickets, the exited and filled sets and the
  divergences already recorded, regenerates them with the same ids, and appends only the ids not yet
  present (the skeptic's patch, without putting ticket ids in the fill ids). On the same data the rerun
  reproduces a clean run's five files and session file id for id. A ticket the partial run wrote that the
  rerun does not reproduce (the data or the calendar changed in between) is void: listed in the session
  file's `tickets_not_reproduced`, recorded (`V:crash_repair:not_reproduced:<D>`), never filled, held or
  executed.
- **An inconsistent closing ticket refuses.** A closing ticket that would execute at or before its
  position's entry open (the shape round 2's crash left, which raised an IndexError) is a declared refusal
  naming the position and the ticket; nothing is written.
- **Whole files.** The session file and `pinned_closes.json` are written through a temporary file in the
  same directory (written, flushed, fsynced), hard-linked to the final name (`os.link`: exclusive) and the
  temporary removed; the directory is fsynced. A kill leaves no file or the whole file. A leftover
  temporary (`.tmp-*`) is ignored by every reader and removed by the next real run.
- **Torn lines.** Each append is one write of whole lines, flushed and fsynced; a kill mid-append can leave
  bytes after the file's last newline (a torn tail). The rule: no reader parses a torn tail (`read_rows`
  reads complete lines only; a complete line that is not a JSON row refuses, since a kill cannot leave
  one); no plain append is made to a torn file; the next session's write phase records a `crash_repair`
  divergence (`V:crash_repair:<file>:<offset>`: the file, the offset of the tail, its byte count, its
  SHA-256 and its first 240 characters), written first (divergences.jsonl is now the first file written),
  then writes its rows from the torn offset and cuts the file at their end. A second kill leaves a torn
  tail again, which the next rerun records the same way, so the repair record survives any kill.
- **Files an earlier version left.** An empty or partial session file, or such a pin that no session file
  records (an earlier version wrote them in place), is never a record: the next real run moves it aside to
  `.partial-<name>.<sha256 prefix>` (kept for audit), records it (`V:crash_repair:moved:<name>`) and writes
  it again (the session is processed again, the pin written again). A dry run refuses until then.
- **Operator step for every crash refusal:** rerun the tracker (`python research/trading/long/cw_paper.py`)
  with the same code; the rerun resolves it. A refusal naming a damaged line that is not a torn tail is not
  a kill's: restore the file from a copy (the record is append-only), then rerun.

**B. src/fearsignal in the tracker's lock check (`cw_lock.py`, `cw_paper.py`, `cw_read.py`; V2-1).**
`cw_lock.src_sha256()` is a git-free SHA-256 over every file under src/fearsignal except `__pycache__/`
and `*.pyc`, sorted by relative POSIX path; for each file, its path (UTF-8), a NUL byte, its size as 8
bytes big-endian and its bytes (`cw_lock.py`'s docstring). The lock gains `src_fearsignal_sha256`.
`check_files` (every tracker run: live, dry run, rehearsal, the command line) refuses before any data are
loaded or anything is written when the lock lacks the hash, when the tree's hash differs, or when the
fearsignal package is imported from anywhere but this checkout's src/fearsignal. Every row's `code_sha256`
and every session file record the src hash; session files also record the environment and, on the live
path only, git HEAD. `verify_lock` (the read) checks the src hash too. The read refuses, writing nothing,
if any session file from the first countable schedule day on recorded a cw.py hash or a src hash other
than the lock's at read time; its result lists every distinct lock_sha256, cw_paper.py, cw_lock.py,
livecal.py and environment value the session files recorded, each with its sessions.
**Operator step:** restore the locked code (or run with `PYTHONPATH=<this checkout>/src`), or replace the
lock: free before the first countable day; after it, an operational re-lock (CW.md's builder record item 1)
logged here, and any other change, src/fearsignal included, is an amendment under section 9.

**C. slots_done (`cw_paper.py`; V2-2).** A restored schedule day's record ("already processed on <day>")
only points back to the processing that holds the slot, so `slots_done` skips it; by date it sorted first
and hid the slot from the revision check.

**D. The lock refusal's wording (`cw_lock.py`).** It now says what CW.md's builder record says: a
replacement is free before the first countable schedule day; after it, an operational re-lock (the
exchange's calendar tables, or a livecal.py change that alters no session, closure, finality or session
count for a date already covered) is not an amendment, and any other change, src/fearsignal included, is
an amendment under section 9, logged here.

**E. The read's record check (`cw_read.py`; RV2-1).** The read refuses, writing nothing, when the paper
directory has no pin, or when the recorded closes (pin and session files) miss any session from the anchor
through the sample's last; it names the first missing dates. **Operator step:** the tracker's record is
the read's input: find the missing session files (a copy of the paper directory), or run the tracker for
the missing sessions if their data are still final; a gap that cannot be filled is an amendment question,
not a read.

**F. Late sessions after a split (`cw_paper.py`, `cw_read.py`, new `config/trading_long_cw_splits.json`;
RV2-2).** Before it writes anything, a run with late sessions pending compares each name's close at the
last recorded session (t_prev) with today's data's close for that date; a difference over 1% is a
re-scale. It refuses, naming the name, the detected ratio and the pending sessions, until every re-scale
is declared in the new committed, append-only `config/trading_long_cw_splits.json`: `"splits"` entries
{ticker, effective (the first session on the new basis), ratio (new shares per old), kind ("split" or
"correction"), source, declared_utc} less `"retractions"` (the same keys and a reason). The product of a
name's standing ratios effective after t_prev must match the detected ratio within 1%, or the run refuses.
A late session before the effective date records today's close x the ratio (its close then); on or after
it, today's close; a correction records today's close. The tracker's and the read's $5 floor use the
recorded values. The file's history (both lists, the working copy included on the live path) is checked
append-only by the tracker and the read. When only the latest session is pending (on time), nothing
changes (the recorded_close divergence's case). **Operator step:** confirm the split (or the vendor's
correction) from a primary source, append its entry, commit, and rerun; a wrong entry is withdrawn by a
retraction plus a new entry, never by editing.

**G. Idle runs (`cw_paper.py`; F4).** A run with no pending session returns before `prepare`, after
checking an existing pin: it writes nothing, not even the pin.

**H. Docs.** The module docstrings of `cw_paper.py`, `cw_read.py` and `cw_lock.py`, CW.md's builder record
(appended) and this entry.

**Checks on this code, before the lock is replaced.**
- **Tests.** `tests/test_long_cw.py` gains 31 tests (the a3..g3 tests: A at five write points and five
  files x three byte offsets, B, C, E, F and G); the 41 earlier tests pass unchanged apart from the lock
  fixture, which now holds the src hash.
  - A: a crash on 2025-04-04, the suite world's first roll day, before the divergences, tickets, fills or
    marks are written or before the session file: each rerun, then the next two sessions, equals a clean
    run's five files row for row (ids, order, content) and every session file, apart from the repair's own
    records. A torn last line in tickets, marks, fills or exits (1 byte in, half way, all but the newline),
    and a torn divergences.jsonl left by a second kill during the repair, are recorded with file, offset and
    byte count, never read, and removed. An empty or half session file, a partial pin and a leftover
    temporary are moved aside or removed and written again. A closing ticket at its own entry open
    refuses, writing nothing. A ticket a rerun on revised data no longer issues is void.
  - B: on a temporary copy of src/fearsignal, a modified file, an added file, fearsignal imported from
    another path and a lock without the hash each refuse run, dry run, rehearse and the command line before
    any data are loaded, writing nothing; bytecode caches do not count.
- **F on dev 2025 (the round-2 verifier's r12 case; dev inputs cut at 2025-12-31, written outside the
  repository).** ALAB 13:1 effective 2025-03-07; 2025-03-05 and 2025-03-06 (a schedule day) missed and
  caught up at the 2025-03-07 run on the split data.
  - Undeclared, the run refuses ("ALAB ... t_prev 2025-03-04, ratio 13.0, sessions 2025-03-05,
    2025-03-06"), writing nothing; a declared ratio 5% off refuses the same way.
  - Declared (13, split, effective 2025-03-07), session_2025-03-06 records ALAB at 63.49 (today's 4.8838 x
    13) and both variants buy ALAB: the 2025-03-06 tickets (11 CW1, 7 CW2) equal the on-time run's id for
    id, and the read's floor on the recorded closes selects ALAB on 2025-03-06 in both variants.

**After the lock replacement (`ef139e8`, 2026-12-03 08:03 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree: the locked files, src/fearsignal's
  content hash `d2194f1a…` (new in the lock) and git tree `e448f965…`, and the environment all match. The
  tracker's `check_files()` passes too (lock SHA-256 `59af99ae…`).
- **The countable dates are unchanged.** `countable_after` is still the first lock commit's author time
  (`fcf9855`, 2026-12-03 00:04:18 UTC), so the cohorts are 2026-12-07..2028-08-09 and the sample
  2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`); cw_dev.py
  (`6ab0ea54…`), the config and livecal.py are byte-identical to the previous lock's.
- **Tests.** `tests/test_long_cw.py`: 72 passed (the 41 earlier and the 31 new). With the clock functions patched (`livecal.now_utc`,
  `cw_lock.utc_now`; a script outside the repository): 72 passed at 2026-12-08T15:00Z and 72 passed at
  2028-11-09T00:00Z, and the patched clocks were not called during either run. `tests/test_trading_engine.py`,
  `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`,
  written outside the repository):
  - its rows carry `cw_paper.py` `c18e7539…` and src/fearsignal `d2194f1a…`, the locked hashes;
  - they equal round 2's rehearsal (after `59bddc3`) row for row, ids and order, apart from the code hashes:
    276 tickets, 194 fills, 14,679 marks and 124 exits, and no divergence;
  - all 87 CW1 and 37 CW2 events signalled in 2025, each held H to the dev run's exit session;
  - the 250 session files equal round 2's apart from the code and lock hashes and the new fields: `code`
    (the environment; git HEAD is null off the live path) and the splits file's SHA-256 (`9a156442…`);
  - the pin is byte-identical (`aed0e156…`, 2024-01-02..2024-12-31, 252 sessions), and no temporary or
    moved-aside file is left.
- **Two precisions on the entry above.**
  - The 41 earlier tests changed in more than the lock fixture: the end-to-end read test now runs on the
    synthetic world with its floor from its own closes and a record written directly (`_record`, with a pin
    and a session file per session, as the read now requires), the VP-4/VP-5 refusal tests pass such a
    record, and the lock-check test's lock holds the src hash. They test the same things.
  - The operator's step for an inconsistent closing ticket (one that would execute at or before its
    position's entry open) is not a rerun: a kill cannot leave one now (a rerun ignores the partial run's
    tickets), so the refusal means the record was changed; compare the tickets, fills and session files of
    the ticket's write date with a copy, restore the record, then rerun.
  - A leftover temporary (`.tmp-*`) is removed by the next run that processes a session; a run with nothing
    pending touches nothing (G), so it leaves one in place until then. Readers ignore it either way.

## 2026-12-03: fourth review's fixes before the first countable schedule day (not amendments)

The fourth review (of `770a93e`) found that an operational re-lock after the first countable day would make
the read refuse the whole record (V3-1); that a kill while the read wrote its result could leave an empty or
partial `read_*.json` on which every tracker run failed with a traceback (V3C-1); that a rerun after a crash
kept rows of the partial run that the rerun's data, calendar or clock no longer give: a fill of a name with no
open, tickets flagged on time on a rerun after the next open, void tickets left in the file (V3-2, V3C-2,
V3C-3); that a repeated declaration and a re-declaration after a retraction had no defined meaning (V3-3);
that a `cw.py` on research/live could shadow the locked module, and a sourceless package or an extension module
under src/fearsignal could be imported in place of a source the hash covered (V3-4, V3-5); that the static
config files the inputs depend on were outside the lock (F); that two runs at once could interleave their
writes (G); and five smaller points (H). Every change below is to the tracker, the read or the lock check,
made before the first countable schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py,
`config/trading_long_cw.json`, `research/live/livecal.py` and src/fearsignal are byte-identical to `770a93e`, and
src/fearsignal's content hash stays `d2194f1a…`. Nor does any change touch the schedule, the claim or the
sample, so none is an amendment (CW.md 6.1). The countable start stays fixed by `fcf9855`.

**A. Operational re-locks keep the read (`cw_lock.py`, `cw_read.py`; V3-1).**
- **What the read now accepts.** `cw_read.tracker_code` checks the sessions from the first countable schedule
  day through the sample's last:
  - each must have recorded the lock's cw.py hash;
  - each must have recorded the lock's src/fearsignal hash, or one that passes as an operational re-lock.
- **When a recorded src hash passes.** It passes only if both of these hold:
  1. A committed revision of `config/trading_long_cw_lock.json` on HEAD's history records it.
     `cw_lock.committed_src` looks the revision up by its `src_fearsignal_sha256`, not by the lock file's bytes,
     and the files of that revision's `src_fearsignal_tree` must hash to the recorded value. The files are
     rebuilt with `git ls-tree`/`git cat-file` and hashed with the same byte layout as `src_sha256`.
  2. That code differs from src/fearsignal at read time only in the exchange's calendar tables
     (`cw_lock.table_changes`). src/fearsignal at read time must itself be the lock's.
     - No file may be added, removed or changed except `trading/calendar.py` and `forecast.py`.
     - In those two files the top-level statements must be identical, compared by `ast.dump` with the module
       docstring dropped, so comments and layout never count. The exceptions are the assignments to
       `NYSE_HOLIDAYS`, `HALF_DAYS` and `HALF_DAYS_COVER_THROUGH`.
     - Each of those must be a literal table: `pd.to_datetime([string, ...])` or `pd.Timestamp(string)`.
     - `TABLES_FROM` is not one of them: extending the tables never moves where they start.
- **What the read refuses, and what it reports.**
  - Any other recorded code refuses, writing nothing. The refusal names each hash, its sessions (first, last,
    count), and either the files beyond the tables or "no committed revision of the lock records this hash". It
    quotes the operational re-lock as CW.md's first builder's record (item 1) defines it.
  - Practice sessions before the first countable day are not checked, and neither are sessions after the
    sample's last.
  - The result's `tracker_code` lists each operational re-lock: the recorded hash, the lock's hash, the first and
    last session, the count, and the tables changed per file.
- **Checked on a copy of the repository's src/fearsignal (a script outside the repository, which wrote nothing
  here).** The copy got the 2029 NYSE rows in both tables and `HALF_DAYS_COVER_THROUGH` set to 2029-12-31.
  - `table_changes` finds no file beyond the tables, and `{forecast.py: [HALF_DAYS, HALF_DAYS_COVER_THROUGH],
    trading/calendar.py: [NYSE_HOLIDAYS]}` changed. The `TABLES_FROM` line is unchanged.
  - With the copy imported, the tracker's `COVER_END` and livecal's cover reach 2029-12-31. 2029 has 251
    sessions, the next session after 2028-12-29 is 2029-01-02, 2029-11-23 closes at 18:00 UTC, and the sample is
    unchanged (2026-12-08..2028-11-08, 484 sessions).
  - CW's code has no other 2028 bound. The remaining "2028" literals in src/fearsignal are the tables' rows, their
    comments and a docstring.

**B. The read's files are written whole (`cw_read.py`, `cw_paper.py`; V3C-1).**
- **Whole files.** The read writes its result and the git-ignored copy in `data/raw/cw_reads/` with
  `cw_paper.write_new`: a temporary file in the same directory, fsync, an exclusive hard link to the final name,
  then a directory fsync. A kill leaves either no `read_*.json` or the whole file. A leftover `.tmp-*` never
  matches `read_*.json`.
- **A damaged read file refuses.** The tracker reads the reads through `cw_paper.read_doc`, both for its stop
  check (`stopped`) and its tier (`tier_in_force`). A `read_*.json` that is empty, or not a complete JSON object,
  is a declared refusal naming the file and the operator's step. A live run, a dry run and the rehearsal all
  check the reads before anything is written.
- **The torn-tail rule for the marker and the run log.** Each is appended one fsynced line at a time. A torn last
  line is never read as a line. The next line is written in its place and records it: `replaces_torn_line` in
  the marker, and a note on the run log's line.

**C. An incomplete session's rows are provisional, cut and written again (`cw_paper.py`, `cw_read.py`; V3-2,
V3C-2, V3C-3). This replaces round 3's A ("a partial run of the session is ignored", the void tickets).**
- **Provisional rows.** A row whose `data_through` is a date without a session file belongs to an incomplete
  session: a kill came before its session file. Such a row is provisional and is never read as part of the
  record. `final_rows` serves held positions, fills, exits, tickets and divergences to the tracker, and the
  read's tracker comparison counts final rows only.
- **Cutting the provisional tail.** Before a session's write phase appends anything, it cuts each file's
  provisional tail: the bytes from the first provisional row (or from a torn last line) to the end of the file.
  In order:
  1. The bytes are saved whole as `crash_repairs/<file>.<offset>.<sha256 prefix>.bytes` (`write_new`; an
     existing identical file is kept).
  2. The cut is recorded in the new `crash_repairs.jsonl`, fsynced. The record holds the file, the offset, the
     byte count, the SHA-256, the torn bytes, the ids and sessions cut, the saved file, the code's hashes and the
     write time. Its id, `R:<session>:<file>.<offset>.<sha256 prefix>`, carries the bytes' hash prefix, so a
     second tear at the same offset with other bytes gets a second record.
  3. Only then is the file cut at the offset, and fsynced.
- **Kills inside the repair.** Each step is repeatable, so a kill anywhere in the sequence is repaired by the
  rerun. A recorded cut is not recorded twice. A torn last line of `crash_repairs.jsonl` is saved whole and
  replaced, first thing in the next write phase, by a `torn_record` record that notes it
  (`replaces_torn_record`). This handling was added because the triple-kill test left a torn record in a run
  that had no new cut to record.
- **The rerun's rows replace the partial run's,** whatever changed in between: the data, the calendar, or the
  clock (late flags). On its data and clock the record equals a clean run's, apart from the crash repairs.
- **Where the repairs are listed.** The session file's `crash_repair` lists every record for the session,
  earlier partial reruns' included. The read reports them all (`tracker_crash_repairs`: kind, session, file,
  offset, bytes, SHA-256, ids cut, and whether the saved bytes still hash to the record).
- **Files moved aside.** A file an earlier version left empty or partial is moved aside as before and is now
  recorded in `crash_repairs.jsonl` (kind `moved`). Round 3 recorded it as a `crash_repair` divergence.
- **Why a separate file.** A repair record in divergences.jsonl, a file whose own tail is cut, would be part of
  what it records.
- **The void mechanism is gone** (`tickets_not_reproduced`, `V:crash_repair:not_reproduced:*`). A ticket the
  rerun no longer issues is cut with the rest of the partial run's rows. It was never part of the record.
- **A non-contiguous tail refuses.** If a final row (a complete session's, or a correction) lies after the first
  provisional row, the tail is not an incomplete session's alone: the file was changed after the kill. The run
  refuses before anything is written, naming the file, the first provisional row's offset and the foreign rows'
  offsets and ids.
- **`correct` refuses** while a file has provisional rows or a torn tail.

**D. Declarations replayed in time order (`cw_paper.py`, both files' "rule" texts; V3-3).**
- **declared_utc is required.** Every entry of `config/trading_long_cw_exits.json` and
  `config/trading_long_cw_splits.json` (both lists) must have it. Both files are still empty.
- **The replay.** What stands is the replay (`cw_paper.replay`) per key, in declared_utc order. An exit's key is
  (ticker, date); a re-scale's is (ticker, effective, ratio, kind).
  - A declaration makes the key stand.
  - A declaration of a key that stands (a duplicate line included) is a no-op, reported in the session file's
    `declarations.no_ops`.
  - A retraction ends the key's standing. A retraction of a key that does not stand refuses.
  - A key may be declared again after its retraction.
  - A declaration and a retraction of one key at one declared_utc have no order, and refuse.
- **History and records.** Both lists are still append-only (`check_history`, the working copy included on the
  live path). Each session file records both files' SHA-256 (item F).

**E. The modules loaded are the locked ones (`cw_lock.py`, `cw_paper.py`, `cw_read.py`; V3-4, V3-5).**
- **Path order.** research/trading/long is ahead of research/live on `sys.path` in cw_paper and cw_read (round 3
  had it after).
- **`cw_lock.check_modules`.** It runs in `check_files` (every tracker run: live, dry run, rehearsal, the command
  line) and in `verify_lock` (the read). It requires:
  - cw, cw_lock, cw_paper, cw_read, cw_dev and livecal each loaded from its locked path;
  - every reference one of them holds to another (for example `cw_paper.cw`), and the running script, from the
    same place;
  - every loaded `fearsignal.*` module from a `.py` file under the package directory. The fearsignal modules
    the tracker and the read use are imported first, so they are checked too.
- **What src/fearsignal may hold.** Outside `__pycache__/`, only `.py` files (`src_foreign`). A `.pyc`, a `.so`
  or anything else refuses: Python imports a sourceless package (`signals/__init__.pyc`) or an extension module
  ahead of the `.py`.
- **The src hash.** It now excludes only `__pycache__/` (round 3 also skipped `*.pyc` anywhere). Its value on
  this tree is unchanged, since there is no such file.
- **Speed.** The check reads no data and starts no subprocess; it takes about 1.4 s, mostly imports.

**F. The static config files are in the lock; the declarations files are recorded (`cw_lock.py`, `cw_paper.py`).**
- **Locked.** The lock gains `config_files`: the SHA-256 of `config/frozen_v3.json` and
  `config/trading_inputs.json`. `check_config` (in `check_files` and `verify_lock`) refuses when one differs or is
  missing from the lock.
- **Recorded, not locked.** The declarations and state files are recorded in every session file's
  `inputs_sha256`: `config/live_closures.json` as `closures_file`, the exits file as `exits_file`, the splits
  file as `splits_file`. They change by design.
- **Evidence.** A script outside the repository put an audit hook on `open()` and traced every file opened under
  config/ on three paths:
  - the rehearsal (the command line, dev inputs): the lock, `trading_long_cw.json`, `trading_inputs.json`,
    `live_closures.json`, the exits file and the splits file;
  - a live-shaped run (synthetic data on the live path, git countable start, history checks): `live_closures.json`,
    the lock, `trading_long_cw.json`, the exits file and the splits file;
  - the read: `live_closures.json`, the lock, `trading_long_cw.json` and the exits file.
- **Read from the code instead.** On real live data, `trading/live.state` → `pipeline._live_state` reads
  `config/frozen_v3.json` (model 1's live features: M_pct, and the fear signals ND1's block uses). The trace could
  not reach it without live data.
- **Already locked or the lock itself.** `config/trading_long_cw.json` was already locked, and the lock file is
  the lock.

**G. One run at a time (`cw_lock.run_lock`).**
- **The lock.** The tracker (live, dry run, rehearsal) and the read hold an exclusive, non-blocking `fcntl.flock`
  on `data/raw/cw_run.lock` for their whole run. The command line takes it before loading the data.
- **A second run** refuses ("another CW run holds …"), writing nothing.
- **A crash.** The kernel releases the lock when the holder's process ends, a crash included.
- **Never committed.** The lock file is never committed: `data/raw/` is git-ignored (`.gitignore`), it is not
  under outputs/, and the commit steps add only named paths.

**H. Smaller fixes (`cw_paper.py`).**
1. **`late_raw_closes`.** A late session's re-based closes record `raw_close`, `today_close`, `factor` and
   `declared` only. `t_prev` and the detected ratio depend on the run that caught the session up (a rerun after
   a crash can see another t_prev), so they would make a rerun's record differ from a clean run's.
2. **The undeclared re-scale refusal.** It now states the accepted window (after t_prev, on or before the data's
   last session) and lists the name's standing declarations outside it. A vendor correction of a bar at t_prev
   or earlier is declared with effective = the first session after t_prev. The refusal, the docstring and the
   splits file's rule text all say so.
3. **The rehearsal.** It sets right what a kill left, as a real run does (`repair`), including leftover
   temporaries in the paper and crash_repairs directories. It also checks the reads first.
4. **"A rerun always resolves" is no longer claimed.** cw_paper's docstring, and CW.md's new builder's record
   (replacing the last sentence of the third record's item 1), now list the refusals a rerun does not resolve
   (below).

**I. Docs.** The docstrings of `cw_paper.py`, `cw_read.py` and `cw_lock.py`, both declarations files' "rule"
texts, CW.md's builder record (appended) and this entry.

**Operator's steps for each refusal (new or changed in this round).**
- **A kill of the tracker (any point: a torn line, provisional rows, a torn repair record, a leftover
  temporary).** Rerun the tracker with the same code. The rerun records and cuts the partial run's rows and
  writes them again.
- **"rows that are part of the record lie after the first provisional row" (a correction or a complete
  session's row after an incomplete session's rows).** The file was changed after the kill. Restore the named
  file from a copy taken before that change (or before the kill), then rerun. Append a correction only after
  the tracker has run (`correct` refuses until then).
- **"has a line at byte … that is not a JSON row, and it is not a torn last line".** A kill cannot leave this.
  Restore the file from a copy, then rerun.
- **"… exists with other bytes than the repair it names" (`crash_repairs/`), or "… changed while the session ran
  (another writer?)".** The first means the repairs' record is damaged: restore the paper directory from a copy.
  The second: find the other writer (the run lock excludes another CW run), then rerun.
- **A damaged `read_*.json` ("is empty or not a complete read result").** Move it aside and keep it (for example
  as `.partial-<name>`). Restore it from `data/raw/cw_reads/<name>` if that copy's SHA-256 is the one in the read
  marker's completion record; otherwise rerun the read with `--rerun-reason`. Then rerun the tracker.
- **A kill of the read.** The marker holds a start without a completion. Rerun the read with `--rerun-reason`
  stating the kill.
- **Declarations.**
  - "retracts … which does not stand then" or "declared and retracted at one declared_utc": the entry is wrong.
    Run the tracker's dry run after appending an entry and before committing it (it reads the working copy), and
    correct the uncommitted entry.
  - Once committed, the entry stands in the append-only file and the history check refuses an edit. The tracker
    then refuses until the question is settled as an amendment, logged here; that is why the dry-run step comes
    first.
- **"modules loaded from outside the locked tree".** Remove the shadowing file (for example a cw*.py or
  livecal.py elsewhere on the path, or a module in research/live named like a locked one). Run the locked code
  from this checkout with `PYTHONPATH=<checkout>/src`.
- **"src/fearsignal holds files that are not .py sources".** Remove them. Nothing outside `__pycache__/` but
  `.py` files belongs there.
- **"the static config files differ from the lock".** Restore `config/frozen_v3.json` or
  `config/trading_inputs.json` as committed. Changing either after the first countable day is not operational:
  it is an amendment under section 9.
- **"another CW run holds data/raw/cw_run.lock".** Wait for the other run to end, then rerun. If no CW process
  runs, the lock is free (the kernel releases it), so rerun.
- **The read's `tracker_code` refusal (a countable session recorded on code that is neither the lock's nor an
  operational re-lock's).** The sessions ran on other code. A rerun cannot change that: it is an amendment
  question under section 9. If src/fearsignal at read time is not the lock's, run the read on the locked code.
- **The undeclared re-scale refusal.** Unchanged (round 3's F), with the window now stated.

**Extending the calendar tables: the operational re-lock procedure.** The tracker needs the 2029 tables to date
exits from about July 2028. It refuses when the next session is beyond them.
1. Edit only the tables, from NYSE's published calendar, as literal values. Add the year's rows to
   `NYSE_HOLIDAYS` (`src/fearsignal/trading/calendar.py`) and to `HALF_DAYS` (`src/fearsignal/forecast.py`), and
   move `HALF_DAYS_COVER_THROUGH` to the year's last day. The docstring and comments describing the years may
   change. No other statement, no other file, and `TABLES_FROM` untouched.
2. Check that the change is table-only. From the checkout, with `PYTHONPATH=src`, run
   `python -c "import sys; sys.path.insert(0, 'research/trading/long'); import cw_lock; lk = cw_lock.load_lock(); print(cw_lock.table_changes(cw_lock.committed_src(lk['src_fearsignal_sha256']), cw_lock.src_contents()))"`.
   It must print `([], {...})`, with only the three tables in the dict.
3. Commit the table edit alone: one commit touching only those two files.
4. Run `python research/trading/long/cw_lock.py --write` (it refuses on uncommitted src/fearsignal changes), and
   commit the lock alone. Its `src_fearsignal_tree` is the committed tree, which the read later uses to rebuild
   the code each earlier hash stood for.
5. Log the re-lock here: the date, both commits, the old and new src hashes, and the tables changed. Then run the
   tracker as usual. From then on, sessions record the new hash.
6. At the read, `tracker_code` finds the earlier hash in the earlier lock commit, checks it is table-only against
   the code at read time, and lists the re-lock.

A livecal.py change that alters no session, closure, finality or session count for a date already covered is
also operational (CW.md's first builder's record, item 1). The read reports livecal.py's recorded hashes per
session range; it does not refuse on them.

**Where the fixes go beyond the review's wording, and why.**
- **The `torn_record` record (C).** A torn line in `crash_repairs.jsonl` is replaced first thing in the next
  write phase, not only when the next cut is recorded. Otherwise it stayed whenever every cut was already
  recorded (the triple-kill test).
- **`crash_repairs.jsonl` replaces round 3's `crash_repair` divergences (C).** A record must not live in a file
  whose own provisional tail it cuts.
- **The table-only check compares each recorded hash's code with the code at read time (A),** not with the
  neighbouring lock revision. The read evaluates the record under the code at read time, and chained
  comparisons could let non-table changes pass one step at a time.
- **`check_modules` also checks the references the locked modules hold to each other, and the running script
  (E).** A module object imported under another name would otherwise escape the `sys.modules` check.

**Checks on this code, before the lock is replaced.**
- **Tests.** `tests/test_long_cw.py`: 91 passed (7 min 45 s). Of these, 68 are kept from round 3 and 23 are new
  (a4..h4). Round 3's torn-divergences test (3 cases) and void-ticket test were removed: their mechanisms are
  gone. The kept crash tests' assertions now check the provisional cut. Every repair is recorded in
  `crash_repairs.jsonl` and listed by its session file, each saved cut hashes to its record, no temporary is
  left, and the five files and every session file equal a clean run's apart from the repairs.
- **A.** All in a real temporary git repository:
  - A record split between two src hashes passes under the new lock, and, after the tables are reverted and the
    lock replaced again, under the old one. The result lists the re-lock with its tables.
  - These changes each refuse, naming the hash and the file: a change to signals.py; a change to the calendar's
    `close_utc`; a table written as a non-literal (a starred list) or computed (`+ pd.Timedelta`); a top-level
    statement added to forecast.py; a file added.
  - Docstring and comment changes pass.
  - A hash that no committed lock records refuses.
  - A non-table hash recorded only after the sample's last session is ignored.
- **B.**
  - A kill while the read writes its result, either a torn temporary or a kill before the link, leaves no
    `read_*.json`. The tracker's stop and tier checks are unaffected. The rerun with `--rerun-reason` writes one
    complete result and its identical copy.
  - A torn marker line and a torn run-log line are replaced and noted.
  - An empty, half or non-object `read_*.json` refuses run and dry run, writing nothing, even beside a complete
    one; moved aside, the session runs.
- **C.**
  - The v12 case: a kill after the fills of 2025-04-07, then a rerun on data where a filled name has no open.
    Also a ticket a rerun on revised data no longer issues. In both, the cut rows are recorded and the record
    equals a clean run's on the revised data, positions included.
  - A rerun after the next open: every row of the session is flagged late, like a clean late run's.
  - A kill after the bytes are saved, inside the repair record, or after the record: each is repaired by the
    next rerun.
  - Three kills: tickets torn at one offset after 7 bytes and then after 11 bytes, two records with distinct ids;
    the same 11 bytes again, recorded once; then a torn repair record, which a `torn_record` replaces.
  - A correction row, or a complete session's row, appended after the provisional rows refuses run and dry run,
    writing nothing, naming the offsets; `correct` refuses while a session is incomplete.
- **D.** Declare, retract, declare again, in either file order; duplicate lines are no-ops (recorded in the
  session file); a retraction of nothing standing, a double retraction and a tie each refuse.
- **E.** A cw module loaded from a research/live path, a sourceless `trading/signals/__init__.pyc` package and a
  `.so` beside the sources each refuse run, dry run, the command line (live, dry run, rehearsal) and `rehearse`,
  before any data are loaded, writing nothing. So does a fearsignal module loaded from a non-`.py` file.
- **F.** A lock with a changed, missing or partial `config_files` refuses everywhere. Session files record the
  closures, exits and splits files' SHA-256.
- **G.** While another process holds the run lock, run, dry run, the command line, `rehearse` and the read
  refuse, writing nothing. Once the holder is killed, the tracker runs.
- **H.** `late_raw_closes` keeps the four fields. The undeclared refusal states the window and lists a standing
  declaration outside it. The rehearsal removes leftover temporaries in both directories.

**After the lock replacement (`12348f9`, 2026-12-03 11:01 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree. It checks:
  - the committed lock;
  - the locked files;
  - the modules loaded (the 6 locked modules and 35 fearsignal modules);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged;
  - the static config files, new in the lock: `config/frozen_v3.json` `c3804d1f…` and
    `config/trading_inputs.json` `448cefdb…`;
  - the environment.

  The tracker's `check_files()` passes too (lock SHA-256 `08e14732…`).
- **The countable dates are unchanged.** `countable_after` is still the first lock commit's author time
  (`fcf9855`, 2026-12-03 00:04:18 UTC). The 21 cohorts run 2026-12-07..2028-08-09 and the sample
  2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py, cw_dev.py,
  `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `770a93e`. The lock's file
  hashes changed for CW.md, cw_lock.py, cw_paper.py, cw_read.py and the test only.
- **Tests.**
  - `tests/test_long_cw.py`: 91 passed.
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    91 passed at 2026-12-08T15:00Z and 91 passed at 2028-11-09T00:00Z. The patched clocks were
    not called during either run.
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed. The
    one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test; src/fearsignal is untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 68 s):
  - Its rows carry cw_paper.py `2f3810cf…`, cw_lock.py `8fe1e807…` and src/fearsignal `d2194f1a…`, the locked
    hashes.
  - They equal round 3's rehearsal (after `ef139e8`) row for row (ids, order and content) apart from the code
    hashes: 276 tickets, 194 fills, 14,679 marks and 124 exits, and no divergence.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 3's apart from three things:
    - the code and lock hashes;
    - the exits and splits files' SHA-256 (`8e3dff59…`, `5620560f…`), which changed because their rule texts did;
    - the new `inputs_sha256.closures_file` (`ac7e5e14…`).
  - No session recorded a declaration no-op or a crash repair.
  - The pin is byte-identical (`aed0e156…`, 2024-01-02..2024-12-31, 252 sessions). There is no
    `crash_repairs.jsonl`, temporary or moved-aside file.
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout.

## 2026-12-03: fifth review's fixes before the first countable schedule day (not amendments)

The fifth review (of `22e4dfa`) confirmed one finding: the live tracker could record sessions on a lock written
and not yet committed, so a session could carry a src/fearsignal hash that no committed lock records, and the read
would refuse it (VD4-1). It also found that a bytecode cache could run in place of a checked source (V4-1); that
the live data load did not check model 1's fear panel, from which the live rule features are computed (V4-2);
that the dev events the read pools were outside the lock (V4-3); that a pin left by a first run killed before its
first session file was kept even when the rerun's data gave other closes (V4C-1); that a correction did not hold
the run lock and checked only its own file (V4C-2); that the temporaries a killed read leaves were never removed
(V4C-3); that a kill inside the run log's first write lost its header (V4C-4); that the table-only check accepted
computed rows such as "now" (VD4-2); and that the tests assumed the tables end in 2028 (VD4-3). The orchestrating
session added four points (K): the run lock's other failures, the lock's history across merges, a read holding
the run lock, and a record the round-4 tracker started.

Every change below is to the tracker, the read, the lock check or the tests, made before the first countable
schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py, `config/trading_long_cw.json`,
`research/live/livecal.py` and src/fearsignal are byte-identical to `22e4dfa`, and src/fearsignal's content hash
stays `d2194f1a…`. Nor does any change touch the schedule, the claim or the sample, so none is an amendment
(CW.md 6.1). The countable start stays fixed by `fcf9855`.

**A. The live tracker runs only on HEAD's committed lock (`cw_lock.py`, `cw_paper.py`; VD4-1).**
- **`cw_lock.check_committed`.** It refuses, writing nothing, unless both hold:
  - the lock on disk is `git show HEAD:config/trading_long_cw_lock.json`, byte for byte (a lock written and not
    committed, staged, or changed since its commit all refuse);
  - a committed revision of the lock on HEAD's history records the lock's `src_fearsignal_sha256`, with a
    `src_fearsignal_tree` whose files hash to it (`committed_src`, the read's own lookup).
- **Where it runs.** Only on the live path: the command line calls it under the run lock, before the data load,
  and `run()` without a plan calls it first, before anything is read. `check_files`, the tests' runs with a plan
  and the rehearsal stay git-free.
- **Why.** A session recorded on an uncommitted lock could carry a src hash that no committed lock ever records:
  the lock rewritten before its commit, or never committed. The read takes a recorded src hash only from a
  committed lock, so it would refuse that session.
- **The re-lock procedure (round 4's, step 4 sharpened).**
  1. Edit only the tables, as round 4's procedure says.
  2. Check that the change is table-only (round 4's step 2).
  3. Commit the table edit alone.
  4. Run `python research/trading/long/cw_lock.py --write` and commit the lock alone, **before any tracker run**.
     Between the two commits the live tracker refuses ("not HEAD's committed lock").
  5. Log the re-lock here, then run the tracker as usual.

**B. Bytecode caches (`cw_lock.py`, `cw_read.py`; V4-1).**
- **The gap.** `check_modules` judged a module by the source it names. Python runs a cache in `__pycache__/` in
  place of the source whenever importlib's source loader accepts it:
  - an unchecked hash-based `.pyc`, always;
  - a checked hash-based `.pyc` whose recorded hash is the source's;
  - a timestamp `.pyc` whose recorded mtime and size are the source's.
- **The check (`cw_lock.stale_caches`, in `check_modules`).** For every loaded fearsignal module and every locked
  module, each cache Python would consult for it (`__spec__.cached`, and `importlib.util.cache_from_source` of the
  source under the running `sys.pycache_prefix` and optimisation level) that exists and that the loader would
  accept must hold exactly the code compiled from the source:
  `marshal.loads(cache[16:]) == compile(source, origin, "exec", dont_inherit=True)`.
  - Otherwise every run refuses, naming the module and the cache: the tracker (live, dry run, the command line),
    the rehearsal and the read. The read calls `check_modules` first, even when a caller skips the lock
    verification.
  - A cache the loader would ignore passes: a stale timestamp, a checked hash that is not the source's, or another
    magic number.
- **Why not `sys.pycache_prefix`.** A prefix set inside cw_paper.py or cw_read.py takes effect only for imports
  after it. The importing modules themselves, and modules a caller imported before, would still come from the
  caches the prefix was meant to avoid. So the caches are checked, not avoided.
- **Speed.** About 0.13 s more per run (one compile per checked module).

**C. Model 1's fear panel is checked before every live data load (`cw_paper.py`; V4-2).**
- **The check (`cw_paper.check_fear_panel`).** `live_data` (the tracker's and the read's) first compares
  `data/raw/dev.parquet` and `data/raw/holdout.parquet` with `config/trading_inputs.json`'s SHA-256 for each. A
  changed or missing file, or no table to compare with, refuses before `trading/live.state` runs, writing nothing.
- **Recorded.** Both hashes join the input files' SHA-256 (`cw_paper.input_sha256`). Every session file and the
  read's start record carry them; a missing file shows as null.
- **Why CW checks them itself.** `trading/live.state` computes the live rule features from them. Model 2's
  `protocol.check_inputs` checks more files and git as well, so CW checks these two.

**D. The dev events the read pools are locked (`cw_lock.py`, `cw_read.py`; V4-3).**
- `outputs/trading/long/CW/dev/events_CW1.csv` (written once by the dev run, `ca350c1`) joins the lock's
  `config_files`, beside `config/frozen_v3.json` and `config/trading_inputs.json`. `check_files` and
  `verify_lock` refuse when it differs from the lock.
- The read hashes the bytes it pools for the reported IR_post and records them as `dev_events_sha256`, beside
  `IR_post_pooled_dev_and_sample`.

**E. A pin no session file records follows the rerun (`cw_paper.py`, `cw_read.py`; V4C-1).**
- **Before.** A pin left by a first run killed before its first session file was kept, even when the rerun's
  data gave other closes. The record then differed from a clean first run's on the rerun's data.
- **Now (`pinned`).** Until a session file records the pin, the pin is the one this run's data give:
  - the same bytes: it is kept, and nothing is recorded;
  - other bytes: the old pin is saved whole (`crash_repairs/pinned_closes.json.<sha256 prefix>.bytes`), the
    replacement is recorded in `crash_repairs.jsonl` (kind `pin_replaced`: the old and new SHA-256, the saved
    file; for the first session, whose file lists it), and only then is the new pin written: a temporary file,
    fsync, `os.replace`, then a directory fsync.
  - A kill anywhere in that sequence is repaired by the rerun: an identical saved file is kept, and the record
    is not written twice.
- **Once a session file records the pin, nothing rewrites it,** as before.
- **The dry run** writes nothing and reports the planned replacement (`crash_repair_planned.pin_replaced`).
- **The read** reports a replaced pin's new SHA-256 with the crash repairs (`sha256_new`).

**F. A correction holds the run lock (`cw_paper.py`; V4C-2).**
- `correct` holds `run_lock` for its whole run. It refuses, writing nothing, while a tracker run, the read or
  another correction holds it.
- It refuses while any of the five files (tickets, fills, marks, exits, divergences) holds an incomplete
  session's rows or a torn line, not only the file corrected.
- **Why.** A correction appended while a tracker run wrote a session could land after that run's provisional
  rows, and every later run would then refuse that file.

**G. The read removes the temporaries a killed read left (`cw_read.py`, `.gitignore`; V4C-3).**
- After all its refusals and under the run lock, the read names every `.tmp-read_*` in the result directory and
  the copies' directory (name, bytes, SHA-256) in its start record (`removed_temporaries`) and the run log, then
  removes them, before any outcome is computed.
- **Named first, then removed.** A kill in between leaves the files named and still present; the next read
  names them again.
- `.gitignore` ignores `outputs/trading/long/CW/**/.tmp-*`, so the commit step cannot pick up a temporary.

**H. The run log's header after a kill (`cw_read.py`; V4C-4).**
- A kill inside the run log's first write could leave only part of its header. The next line now completes the
  header before itself whenever the bytes kept are a proper prefix of it: after a torn line at byte 0 the whole
  header is written again, and after a kill between the header's two newlines the missing newline is.
- This goes beyond the review's "torn at offset 0" so that every prefix of the header is covered.

**I. Strict calendar tables (`cw_lock.py`; VD4-2).**
- A table row must be a string written YYYY-MM-DD (ASCII digits) that pandas parses to a real calendar date,
  tz-naive, at midnight, whose own YYYY-MM-DD is that string. Each list must be strictly increasing: sorted, no
  duplicate.
- "now" and "today" (computed from the clock at import), "NaT" (which turns the coverage guard off), a time, a
  time zone, an impossible date, an unsorted or duplicated row, a keyword argument or a name each make the change
  more than an operational re-lock.

**J. Year-agnostic tests (`tests/test_long_cw.py`; VD4-3).**
- The tests extend the tables by the year after their last year, read from the copy, with every row given by
  NYSE's standing rules (`_nyse_year`). These reproduce the 2023-2028 tables' rows; 2025-01-09, the national
  day of mourning, is the one closure no rule gives.
- `test_b` reads the tables' end from `cw_paper.COVER_END` and livecal, not from a fixed date.
- **Proved on a copy** (below): the real tables extended to 2029 by the procedure in A, the lock replaced, the
  full suite run; then 2030 the same way, and the suite run again.

**K. The run lock, the lock's history, a read holding the lock, and compatibility (`cw_lock.py`).**
1. **The run lock's other failures.** Its file in a missing directory (never created now), a directory in its
   place, a permission, or a file system without `flock` is a declared refusal naming the file, writing
   nothing. Before, the first was created silently and the others were tracebacks.
2. **The lock's history across merges.** `commits_touching`, `lock_commits`, `countable_after` and
   `committed_src` read HEAD's history with `git log --full-history --topo-order --reverse`. Git's default
   simplification follows one parent of a merge whose result equals that parent's file. It drops the other
   side's commits, so a lock revision committed on a side branch whose change the merge did not keep would vanish
   from the lookup. On this repository the first lock commit is still `fcf9855` (2026-12-03 00:04:18 UTC). The
   list now also holds the merge `22e4dfa`.
3. **A read holding the run lock.** Tested: the tracker (run, dry run, the command line, the rehearsal) and a
   correction refuse while a read in another process holds it.
4. **Compatibility.** Tested: a record that 22e4dfa's tracker started (the pin and two practice sessions) is
   continued by this code without refusal or rewrite (below).

**L. Docs.** The docstrings of `cw_lock.py`, `cw_paper.py` and `cw_read.py`, CW.md's builder's record
(appended) and this entry.

**Operator's steps for each refusal (new or changed in this round).**
- **"config/trading_long_cw_lock.json on disk is not HEAD's committed lock".** Commit the lock alone (or restore
  HEAD's with `git checkout -- config/trading_long_cw_lock.json`), then rerun the tracker.
- **"no committed revision of config/trading_long_cw_lock.json records src/fearsignal …".** The committed lock's
  src hash is not one its own tree gives. Run `cw_lock.py --write` on the committed src/fearsignal and commit the
  lock alone, then rerun.
- **"bytecode caches that do not hold their sources' code".** Delete the named cache files (or the `__pycache__`
  directories holding them; Python writes them again from the sources), then rerun.
- **"model 1's fear panel in data/raw is not the locked one".** Restore `data/raw/dev.parquet` and
  `data/raw/holdout.parquet` as `config/trading_inputs.json` records them, then rerun. A file shown as missing
  must be restored, not recreated.
- **"config/trading_inputs.json is missing or has no sha256 table".** Restore it as committed, then rerun.
- **"the static config files differ from the lock" naming `outputs/trading/long/CW/dev/events_CW1.csv`.**
  Restore it as committed (the dev run wrote it once). Changing it is not operational: it is an amendment under
  section 9.
- **"the run lock … cannot be opened".** Its directory must exist and be writable (`data/raw/`), and the lock
  must be a regular file. Fix that, then rerun.
- **"the run lock … cannot be taken" (a file system without locks).** Run with `data/raw` on a local file
  system, then rerun.
- **"another CW run holds …" from a correction.** Wait until the tracker run, the read or the other correction
  ends, then append the correction again.
- **A correction refused because a file holds an incomplete session's rows.** Run the tracker first (it cuts and
  writes them again), then append the correction.
- **A `pin_replaced` record.** Nothing to do. It reports that a first run was killed before its first session
  file and the rerun's data gave other closes.
- **`removed_temporaries` in a read's start record.** Nothing to do. It reports what a killed read left.

**Where the fixes go beyond the review's wording, and why.**
- **The pin is replaced with `os.replace` (E),** not with `write_new`: the pin's name exists, and an exclusive
  link cannot replace it. The old bytes are saved and recorded first, so the replacement is repeatable.
- **The header completion covers every prefix of the header (H),** not only a tear at byte 0.
- **G names the temporaries before removing them,** so a kill between the two leaves a record of what was there.
- **No `sys.pycache_prefix` (B),** for the reason given there.
- **The fear panel is checked in CW's own code (C),** not through model 2's `protocol.check_inputs`, which checks
  more files and git.

**Checks on this code, before the lock is replaced.**
- **Tests.** `tests/test_long_cw.py`: 128 passed (8 min 56 s). Of these, 91 are kept from round 4 and 37 are new.
  Five kept tests were extended: the static-files test (the events file), the B4 kill test (G), the A4 table
  tests (VD4-2's rows, year-agnostic), `test_b` (the tables' end read from COVER_END) and the end-to-end read
  (`dev_events_sha256`).
- **A.** All in a real temporary git repository:
  - `check_committed` passes on HEAD's committed lock.
  - It refuses a lock written and not committed (after the table edit's own commit), the same lock staged, an
    uncommitted rewrite of a committed lock, and a committed lock whose src hash no revision's tree hashes to.
  - The live run and dry run refuse through it, writing nothing. So does the command line, before the data load;
    with the lock committed, the command line reaches the data load.
  - The runs with a plan, `rehearse` and the rehearsal's command line never call it.
- **B.** For a fearsignal module (`trading.signals`) and a locked module (`cw`), three caches were planted where
  Python looks for them (under a temporary `sys.pycache_prefix`): an unchecked hash-based one, a checked one and a
  timestamp one, each holding other code that the source loader returns.
  - Each refuses run, dry run, the command line (live, dry run, rehearsal), `rehearse` and the read, writing
    nothing.
  - The cache holding the source's own code passes, and so does one the loader ignores; the run then goes on.
- **C.** On a synthetic data/raw, the locked panel lets the load go on. A changed or missing `dev.parquet` or
  `holdout.parquet`, a missing entry and a missing table each refuse the tracker's load and the read before
  `live.state` runs, writing nothing.
- **D.** The lock's `config_files` hold the events file, and a changed entry refuses everywhere. The read records
  the SHA-256 of the dev events it pooled.
- **E.** A first run is killed right after the pin's link.
  - A rerun on the same data keeps the pin.
  - On data with one revised raw close before track_from, the dry run reports the replacement and writes nothing.
  - The rerun replaces the pin. The pin and every file then equal a clean first run's on the revised data, apart
    from the one `pin_replaced` record, whose saved bytes are the old pin.
  - A kill before `os.replace` inside the replacement is repaired by the next rerun, with one record.
  - Afterwards the original data never replace the pin.
- **F.** A correction refuses while another process holds the run lock. It also refuses while `fills.jsonl` holds
  an incomplete session's rows, the correction being to `tickets.jsonl`. Neither writes anything; after the rerun
  the correction is appended.
- **G.** In the B4 kill test, the second read's start record names the first kill's torn temporary, and the
  third's names the temporary a SIGKILL left (1 byte, with its SHA-256). Both are in the run log, none remains,
  and git ignores them.
- **H.** A new log gets the header. A first write torn after 1 byte, and one that left only the header's first
  line, are each completed to one whole header. A torn line after a whole header is replaced as before. The marker
  has no header.
- **I.** Of 18 table expressions, the two literal tables pass. "now", "today", "NaT", a time, a zone, an impossible
  date, an unsorted or duplicated row, full-width digits, a keyword argument, a name and a concatenation each fail.
  In the A4 test, six such changes to the real tables refuse the read.
- **J.** `_nyse_year` gives every 2023-2028 row of both tables (2025-01-09 apart). Two extensions on a copy are
  each table-only and move the coverage.
- **K.**
  - The run lock in a missing directory, a directory in its place, or ENOLCK each refuse run, dry run, the read
    and a correction. Each names the file, writes nothing and creates no directory.
  - The merge test, a `git merge -s ours` of a side-branch lock revision: git's default log lists only the first
    lock commit. `lock_commits` lists it, the side revision and the merge; `committed_src` finds the side
    revision's code; and `countable_after` is the first lock commit's time. On this repository's history the first
    lock commit is `fcf9855` and the declaration `94be5b0`.
  - While a read in another process holds the run lock, run, dry run, the command line, `rehearse` and a
    correction refuse, writing nothing.
  - Compatibility: 22e4dfa's tracker (from `git archive`, in a child process, on synthetic data) wrote the pin and
    two practice sessions (2024-12-02, a schedule day, and 2024-12-03). This code continued the record through
    2025-01-02 (the first countable day) and 2025-01-03, then an idle run, then through the exit of the old
    tracker's CW1 cohort (sold 2025-03-06, exited at the 2025-03-07 open). Nothing was refused. The old bytes are
    a prefix of every file, and the pin and the old session files are unchanged. There is no crash repair, and the
    idle run wrote nothing. The record equals one this code made from the start, apart from the code and lock
    hashes. The read's `tracker_code` passes and lists both cw_paper.py versions.

**After the first lock replacement (`db0fd2b`): the proof on a copy found one test that was not year-agnostic (J).**
- **What failed.** On a clone of `db0fd2b`, the tables were extended to 2029 by the procedure in A: the table edit
  committed alone, then the lock written and committed alone. Of the 128 tests, 127 passed. Extended to 2030 the
  same way, the same 127 passed.
- **Which test.** `test_k5_a_record_the_round_4_tracker_started_is_continued_by_this_code` failed both times. It
  expected the record's src/fearsignal hashes to be one value, the code on disk.
  - The round-4 tracker's two practice sessions record 22e4dfa's src/fearsignal. An operational re-lock leaves
    that hash behind, so after one there are two values.
  - The read was right: those sessions come before the first countable day, which it does not check. The test's
    expectation was wrong.
- **The fix (`tests/test_long_cw.py` only).** The test now expects one span while 22e4dfa's src/fearsignal is the
  code on disk. After an operational re-lock it expects two: 22e4dfa's hash for the old tracker's sessions, and
  the code on disk for this code's.
  - Run alone, it passes on this repository (one span) and on the copy extended to 2030 (two spans).
  - The tracker, the read, the lock check, CW.md and the rest of the tests are as committed in `4672ab5`.
- **The lock is replaced again** in the next commit, alone; only the test's SHA-256 changes. Every check after the
  lock replacement below was run on that lock, the proof on a copy included.

**After the lock replacement (`c37af99`, 2026-12-03 14:44 UTC).**
- **Two lock commits this round.** `db0fd2b` replaced round 4's lock. `c37af99` replaced it after the test fix
  above, with only the test's SHA-256 changed. On `db0fd2b` the checks below had passed too (the lock checks, the
  rehearsal, 128 tests with and without the patched clocks, the other suites' 115), all but the proof on a copy.
  Everything below was run on `c37af99`.
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree. It checks:
  - the committed lock;
  - the locked files;
  - the modules loaded (the 6 locked modules and 35 fearsignal modules) and the bytecode caches Python would run
    for them (`stale_caches()` lists none);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged;
  - the static files: `config/frozen_v3.json` `c3804d1f…`, `config/trading_inputs.json` `448cefdb…` and, new
    in the lock, `outputs/trading/long/CW/dev/events_CW1.csv` `22423e7f…` (unchanged since `ca350c1`);
  - the environment.

  The tracker's `check_files()` passes too (lock SHA-256 `cda51eb5…`), and so does the live tracker's
  `check_committed()`: the lock on disk is HEAD's (`c37af99`), and a committed revision records src/fearsignal
  `d2194f1a…`.
- **The countable dates are unchanged.** With `--full-history`, the lock's commits on HEAD's history are
  `fcf9855`, `7e35c6f`, `c7b5c2a`, `59bddc3`, `ef139e8`, `12348f9`, the merge `22e4dfa`, `db0fd2b` and `c37af99`.
  `countable_after` is still the first lock commit's author time (`fcf9855`, 2026-12-03 00:04:18 UTC). The
  21 cohorts run 2026-12-07..2028-08-09 and the sample 2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py, cw_dev.py,
  `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `22e4dfa`. Against round 4's
  lock, the file hashes changed for CW.md, cw_lock.py, cw_paper.py, cw_read.py and the test only, and the static
  files gained the events file.
- **Tests.**
  - `tests/test_long_cw.py`: 128 passed (8 min 11 s).
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    128 passed at 2026-12-08T15:00Z and 128 passed at 2028-11-09T00:00Z. The patched clocks were not called
    during either run.
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed. The
    one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test; src/fearsignal is untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 62 s):
  - Its rows carry cw_paper.py `1bee2c03…`, cw_lock.py `72d4df47…` and src/fearsignal `d2194f1a…`, the locked
    hashes.
  - They equal round 4's rehearsal (after `12348f9`) row for row (ids, order and content) apart from the code
    hashes: 276 tickets, 194 fills, 14,679 marks and 124 exits, and no divergence.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 4's apart from the code and lock hashes.
    - They carry no new field. The fear panel's hashes (C) are recorded by the live data load; the rehearsal
      records the dev inputs' hashes, as before.
    - So CW.md's record, item 3, means the live session files.
  - No session recorded a declaration no-op or a crash repair. The pin is byte-identical (`aed0e156…`,
    2024-01-02..2024-12-31, 252 sessions). There is no `crash_repairs.jsonl`, temporary or moved-aside file.
- **J, proved on a copy** (a clone of `c37af99`, outside the repository; its commits are the copy's own):
  - **2029.** The test module's `_extend_tables` wrote 2029's rows, by NYSE's standing rules, into the copy's
    tables: ten closures (2029-01-01, 01-15, 02-19, 03-30, 05-28, 06-19, 07-04, 09-03, 11-22, 12-25) and three
    early closes (07-03, 11-23, 12-24).
    - `cw_lock.table_changes` against the lock found the tables alone changed (`NYSE_HOLIDAYS`, `HALF_DAYS`,
      `HALF_DAYS_COVER_THROUGH`).
    - The table edit was committed alone, `cw_lock.py --write` run, and the lock committed alone.
    - `check_committed`, `check_files` and `verify_lock` passed on the copy's new lock. src/fearsignal's hash
      became `bb0e00e0…`.
    - The coverage moved to 2029-12-31 (`cw_paper.COVER_END` and livecal's half-day cover). The countable start
      (`fcf9855`), the 21 cohorts and the 484-session sample were unchanged.
    - `tests/test_long_cw.py`: 128 passed.
  - **2030, the same way.**
    - Ten closures (2030-01-01, 01-21, 02-18, 04-19, 05-27, 06-19, 07-04, 09-02, 11-28, 12-25) and three early
      closes (07-03, 11-29, 12-24).
    - Table-only against the 2029 lock. src/fearsignal's hash became `407a056e…` and the coverage moved to
      2030-12-31, with the same countable dates.
    - `tests/test_long_cw.py`: 128 passed.
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout and from the copy.

## 2026-12-03: sixth review's fixes before the first countable schedule day (not amendments)

The sixth review (of `be06ba4`) confirmed one major finding: a correction row in `tickets.jsonl`, written by the
supported `cw_paper.correct`, has no variant or action, so the tracker stopped with a KeyError at the next schedule
day and on every rerun, and the read crashed after its start record (VC5-1). It also found that under a committed
lock the live tracker could run on locked files that no commit holds (A-1); that a shallow clone's history passed
the history checks (VD5-1); that `check_committed` reported every git failure as an uncommitted lock (VD5-2); that a
statement in the fifth entry was wrong (VD5-3); that the pin's replacement records could disagree with the pin
(VC5-2); and that what the lock guards against code run inside the process needed a narrower statement and checks
for the accidental routes (B-1). The orchestrating session asked for continuity with the record that the first real
run starts tonight on `be06ba4` (H).

Every change below is to the tracker, the read, the lock check, the tests or the docs, made before the first
countable schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py,
`config/trading_long_cw.json`, `research/live/livecal.py` and src/fearsignal are byte-identical to `be06ba4`, and
src/fearsignal's content hash stays `d2194f1a…`. No session file or ledger row gains a required field: the new
fields are optional, and every reader handles their absence. Nor does any change touch the schedule, the claim or
the sample, so none is an amendment (CW.md 6.1). The countable start stays fixed by `fcf9855`.

**A. Corrections annotate the record (`cw_paper.py`, `cw_read.py`; VC5-1).**
- **The bug.** `session()` built its ticket list from every final row of `tickets.jsonl` and read `t["variant"]`
  before filtering on the action. A correction row (`{id, corrects, fields, reason, code_sha256, written_utc}`)
  raised a KeyError on the next schedule day and on every rerun. `cw_read.tracker_differences` did the same after the
  read's start record.
- **What a correction does, per file.** Where the tracker already applied corrections, nothing changes.
  - `fills.jsonl`: applied. `cw_paper.corrected` applies a fill's corrections, in file order, wherever the tracker
    reads its fills (`positions`, `session`). A corrected `status`, `date`, `exit_planned` or `ticket_id` changes the
    position the tracker holds, marks, sells and exits, from its next run on. A corrected price or note changes no
    row the tracker writes later.
  - `tickets.jsonl`, `marks.jsonl`, `exits.jsonl`, `divergences.jsonl` and `crash_repairs.jsonl`: annotations. No
    reader applies them, every reader leaves correction rows out, and the tracker writes what it would have written
    without them.
  - The read applies none: it reads the tickets and divergences as written and uses no fill. It lists every
    correction row of the five files (`reported.tracker_corrections`: file, id, the row corrected, fields, reason,
    time, whether the original exists, whether the tracker applies it), and the correction rows of
    `crash_repairs.jsonl` with the crash repairs (`corrections`), never as repairs.
- **The fix.** `session()` leaves correction rows out of the tickets and exits it reads (the skeptic's tested patch,
  with exits too). `tracker_differences` leaves them out and reads every field with `.get`; its counts by kind are
  sorted as strings.
- **The audit.** Every reader of the five files and of `crash_repairs.jsonl` in cw_paper.py and cw_read.py was
  checked against correction rows, a second and a third correction of one row included:
  - `positions`: tickets filtered by action, fills corrected (unchanged);
  - `session`: fixed above; its slot and divergence bookkeeping reads the filtered tickets, or filters on a kind;
  - `_new_rows` and `_record_repair`: ids only; `final_rows` and `provisional_tail`: a correction is never
    provisional;
  - the session file's list of crash repairs: by session, which a correction row lacks;
  - the pin's chain (F), `tracker_differences` and `crash_repairs`: fixed.
- **`correct` refuses to correct a correction row**, writing nothing: "cite the original's id". A second and a third
  correction of one row are `C:<id>:2` and `C:<id>:3`, and apply in file order.

**B. The lock records only code a commit holds (`cw_lock.py`, `cw_read.py`; A-1).**
- **The gap.** With an uncommitted edit to a locked file (cw_paper.py, or a CONFIG_LOCKED file such as the dev run's
  events), `cw_lock.py --write` and the lock committed alone, `check_files` and `check_committed` both passed. The
  live tracker then recorded code that no commit holds.
- **`check_committed`** also requires HEAD to hold every file the lock records (its `files` and `config_files`) with
  the SHA-256 the lock records, and HEAD's src/fearsignal to hash to the lock's `src_fearsignal_sha256` (the content
  hash `committed_src` uses). It refuses naming the files. It passes on a merge commit at HEAD and after the re-lock
  procedure.
- **`make_lock` (`cw_lock.py --write`)** refuses while a locked file, a CONFIG_LOCKED file or src/fearsignal has an
  uncommitted change (modified, staged or untracked), so the procedure's order is enforced: the edit is committed
  first.
- **`CLEAN_PATHS`** (the read's clean-tree check) gains `outputs/trading/long/CW/dev/events_CW1.csv`.
- **The read reports** (`tracker_code.code_at_git_head`), per session file, whether each recorded code hash (cw.py,
  cw_paper.py, cw_lock.py, livecal.py and src/fearsignal) is the blob at the git HEAD the session recorded. It lists
  each mismatch and each HEAD this repository does not hold. This is a report, not a refusal: the sessions that
  be06ba4's tracker writes predate the check, and a refusal at the read could never be repaired. Sessions without a
  git HEAD (the rehearsal, the tests) are counted, not checked.

**C. A shallow clone refuses (`cw_lock.py`, `cw_paper.py`, `cw_read.py`; VD5-1).**
- In a shallow clone git shows the boundary commit as a root that adds every file. The declaration commit, the first
  lock commit and the countable start would all be that commit, and `check_committed` passed.
- `cw_lock.check_not_shallow` (`git rev-parse --is-shallow-repository`) refuses with "a shallow clone cannot show the
  declaration or the first lock commit: git fetch --unshallow, then rerun". It runs before every history walk:
  `commits_touching` (so `lock_commits`, `declaration_commit`, `countable_after` and `committed_src`),
  `check_committed`, the declarations' history (`cw_paper.check_history`) and the read's search for earlier reads.

**D. A git failure is reported as git's own (`cw_lock.py`; VD5-2).**
- `check_committed` reported every failure of `git show HEAD:config/trading_long_cw_lock.json` as a lock not
  committed. When git itself fails (a repository it cannot read, an inherited `GIT_DIR`), it now refuses with git's
  message (its first 300 characters) and "fix git, then rerun". A lock HEAD does not hold, or one that differs from
  the file on disk, keeps the old message.
- Every other git query (`cw_lock.git`) is reported the same way.

**E. A correction to the fifth review's entry (VD5-3).** Item C there says a missing fear-panel file "shows as
null"; in fact a missing or changed `data/raw/dev.parquet` or `data/raw/holdout.parquet` refuses before any record
is written, so the recorded hashes are always `config/trading_inputs.json`'s.

**F. The pin's records are a write-ahead log (`cw_paper.py`, `cw_read.py`; VC5-2).**
- **The gap.** A record was skipped whenever its id existed. When the vendor's data flipped A -> B -> A -> B between
  killed first runs, the third replacement had the first one's id and went unrecorded. When a replacement was
  recorded, the run killed before `os.replace`, and the rerun's data gave the pin already on disk, the record of a
  replacement never made stayed.
- **Now (`pinned`, `pin_chain`).**
  - A new `pin_replaced` record is skipped only on an immediate retry: the latest effective record of the session
    has this run's old and new SHA-256 (recorded, not yet made).
  - Otherwise one is appended, under round 5's id when no record has it, else under that id with a sequence suffix
    (`.<n>`, the n-th pin record of the session).
  - When the latest effective record's replacement was never made (its `sha256_new` is not the pin on disk), a
    `pin_replacement_not_made` record citing it is appended first, also when the pin is kept.
  - The chain of effective records then ends at the pin the first session file records.
- **The read** checks the chain (`tracker_crash_repairs.pin_chain`): each effective record's `sha256` is the previous
  one's `sha256_new`, the last `sha256_new` is the first session file's pin, and every record belongs to the first
  session. It reports `chain_ok` and every mismatch (a report). Records in round 5's id format are read the same
  way: ids are never parsed.
- **The dry run** reports the planned records of both kinds in `crash_repair_planned.pin_replaced`.

**G. What the lock guards (`cw_lock.py`; B-1, narrowed).**
- **The statement.** The lock guards against accidental drift and makes the record auditable. Code that runs inside
  the tracker's or the read's process before their checks (a monkeypatch, a fake `sys.modules` entry, a cache
  deleted after import, a `.pth` file in the venv) is outside what any in-process check can see, since such code
  could equally write the record files.
- **The accidental routes are covered.**
  - `check_modules` (so `check_files`, `verify_lock` and the read) refuses when a loaded module's top-level name is
    a standard-library module (`sys.stdlib_module_names`), `sitecustomize` or `usercustomize`, or the import name of
    an installed distribution (`importlib.metadata.packages_distributions()`, this project's fearsignal excepted),
    and its file is under ROOT outside the interpreter's own installation (`sys.prefix`, `sys.exec_prefix`, their
    base prefixes, the site-packages directories). Examples: a stray `research/trading/long/json.py` (the script's
    directory comes first on `sys.path`), or an untracked `src/sitecustomize.py` (src/ is on PYTHONPATH, ahead of
    the interpreter's own sitecustomize).
  - `check_src` (in `check_files` and `verify_lock`; git-free) refuses when an importable file (`.py`, `.pyc` or
    `.pyo` outside `__pycache__/`, `.so`, `.pyd`, `.pth`) exists anywhere under `ROOT/src` outside `src/fearsignal`.
- **No false refusal.** The production venv lives inside the checkout (`.venv`), so the interpreter's installation
  is excepted. No tracked module or package on the tracker's `sys.path` (research/trading/long, research/live, src)
  has a protected name (a test). Production's `src/` holds only `src/fear_signal.egg-info/` (package metadata, none
  of these files; checked read-only).

**H. A record that be06ba4's tracker starts is continued by this code (tests).** On synthetic data, be06ba4's
tracker (from `git archive`, in a child process) starts a record: a first run killed after the pin's link, a run on
revised data that replaces the pin under round 5's id, then a schedule day and its fills. The checks below give the
result. The 22e4dfa case is kept.

**I. Docs.** The docstrings of `cw_lock.py`, `cw_paper.py` and `cw_read.py`, CW.md's builder's record (appended)
and this entry.

**Operator's steps for each refusal (new or changed in this round).**
- **"HEAD does not hold the files config/trading_long_cw_lock.json records as it records them: […]".** A locked
  file, a static file or src/fearsignal was edited and not committed when the lock was written. If the edit is
  meant, commit the named files, then write the lock and commit it alone. Otherwise restore HEAD's
  (`git checkout -- <file>`), write the lock again (`cw_lock.py --write`) and commit it alone. Then rerun.
- **"locked files have uncommitted changes (modified, staged or untracked): […]" from `cw_lock.py --write`.**
  Commit the named files first (the edit alone), then write the lock again and commit it alone. Nothing was written.
- **"…: a shallow clone cannot show the declaration or the first lock commit: git fetch --unshallow, then rerun".**
  Run `git fetch --unshallow` (or use a full clone), then rerun.
- **"git … failed: <git's message>: fix git, then rerun".** Fix what git reports (an inherited `GIT_DIR` or
  `GIT_WORK_TREE`, a repository git cannot read, a permission), then rerun. Nothing was written.
- **"<id> is a correction row (it corrects <original>): … cite <original> …, nothing was written".** Append the
  correction citing the original row's id. Corrections of one row apply in file order.
- **"modules loaded from files under <ROOT> that shadow the standard library, sitecustomize or usercustomize, or an
  installed package (review finding B-1): […]".** Remove (or rename) the named files, then rerun. Nothing was
  written.
- **"importable files under <ROOT>/src outside src/fearsignal: […]".** Remove them (src/ is on PYTHONPATH), then
  rerun. Nothing was written.
- **A `pin_replacement_not_made` record, or a `pin_replaced` id with a `.<n>` suffix.** Nothing to do. It reports a
  first run killed inside a pin replacement, or data that changed again between killed first runs.
- **`chain_ok: false` in the read's `tracker_crash_repairs.pin_chain`, or `ok: false` in
  `tracker_code.code_at_git_head`.** Reported, not refused. Record the finding in this log with the mismatches the
  read lists.

**Where the fixes go beyond the review's wording, and why.**
- **The pin record's id (F) keeps round 5's form when that id is free,** and takes the suffix only when it is taken.
  A record that be06ba4's tracker starts tonight then equals one this code makes from the start (H). A
  `pin_replacement_not_made` record's id is the cited record's id plus `.not_made`.
- **`session()` also leaves correction rows out of the exits it reads (A).** An exits correction has no `ticket_id`,
  so it was already skipped; the filter makes the rule explicit.
- **The split in D asks `git ls-tree` whether HEAD holds the lock** when `git show` fails: a lock HEAD lacks keeps
  the old message, with its step; anything else is git's own failure.
- **`make_lock`'s check (B) counts ignored files too** (as `cw_lock.dirty` does, `__pycache__/` excepted), and covers
  src/fearsignal whole.
- **B-1's file check (G) covers `.pyo` and `.pyd` too,** at every depth under src/. Its module check excepts the
  interpreter's own installation, because the production venv is under ROOT.
- **The read's `code_at_git_head` (B)** runs one `git rev-parse` per distinct HEAD. A HEAD whose tree lacks one of
  the files is listed under `heads_not_found`, with git's message.

**Checks on this code, before the lock is replaced.**
- **Tests.** `tests/test_long_cw.py`: 144 passed (10 min 21 s). Of these, 128 are kept from round 5 and 16 are new.
  - Kept tests changed: the lock tests' temporary repositories hold the real locked files (`_lock_repo`, the merge
    test), since `check_committed` now compares HEAD's files with the lock. The ledger helpers skip correction rows.
    The end-to-end read expects the new reports (`code_at_git_head`, `pin_chain`, `corrections`,
    `tracker_corrections`).
- **A.**
  - **The skeptic's two cases.** A tickets correction before the roll day 2025-04-04, and one before a schedule day
    that was declared closed and then restored. The tracker completes the day and every rerun, and the read
    completes.
  - **Every file, every kind of row.** Note-only corrections were written between runs, then compared with a control
    that made the same runs without them:
    - tickets: buys of both variants, three corrections of one row, a sell, a roll, and a ticket the closure shifted;
    - fills: an entered fill, and one not entered (no open at its entry session);
    - marks, exits, and divergences (a cohort's calendar correction).

    The runs crossed non-schedule days, the roll day (sells, rolls, buys), the first cohort's exit open, a
    schedule day declared closed from the start and restored after its cohort was issued late, and a late
    catch-up of four sessions. Every run completed. The five files equal the control's apart from the correction
    rows, which are the rows `correct` returned, in file order. Every session file equals the control's, and so
    do the positions, `tracker_differences` and `crash_repairs`. `corrections` lists every row, with its
    original found. A correction of a correction refuses, writing nothing.
  - **A fill correction that changes a value.** Before the roll day, the fill of a CW1 position the roll day sells
    is corrected to "not entered", and another fill's open price by 1%. From the next run the tracker holds no
    such position: no sell ticket, no exit, no marks from the roll day. Every other row equals the control's (the
    price correction changes no later row). `corrections` lists both as applied by the tracker.
  - **The read on a live-shaped record** (synthetic: from the first countable schedule day through the first CW1
    cohort's exit open, with a recorded_close divergence, and session files through the sample's last session).
    The read on a copy with one correction row in each of the five files equals the read on the record, apart
    from the corrections it lists.
- **B.** In temporary git repositories holding the real locked files:
  - `check_committed` refuses three locks, each committed alone: one written over an uncommitted cw_paper.py
    (staged), one over an uncommitted `events_CW1.csv`, and one that a committed src/fearsignal change outdated
    (no re-lock followed). Each refusal names the files.
  - It passes once the edit is committed, after the edit is reverted with the first lock restored, after the
    re-lock procedure, and on a merge commit at HEAD (the merge test).
  - `cw_lock.py --write` (`make_lock`) refuses while a locked, static or src/fearsignal file has an uncommitted
    change: cw_paper.py, CW.md, `config/frozen_v3.json` and `events_CW1.csv` modified, the test and a
    src/fearsignal module staged, and a new file in src/fearsignal untracked. Each refusal names the file. Once the
    change is undone or committed it makes the lock, which records the committed bytes.
  - `code_at_git_head` passes sessions recorded at the lock commit. It lists a session whose git HEAD holds another
    cw_paper.py, and a git HEAD the repository does not hold. It counts sessions without a HEAD.
- **C.** In a `git clone --depth 1`, every history walk refuses with the fix (`git fetch --unshallow`): the lock's
  commits, the declaration, the countable start, `committed_src`, `check_committed`, the declarations' history and
  the read's search for earlier reads. The full clone passes.
- **D.** With `GIT_DIR=/nonexistent`, `check_committed` and every git query refuse with git's own message and "fix
  git, then rerun".
- **F.**
  - **k11.** A flip A -> B -> A -> B over killed first runs gives three `pin_replaced` records, the third with
    the suffix `.3`. They chain to the pin the first session file records, which lists them. The files equal a
    clean first run's on B apart from the records. A correction of a pin record is listed apart.
  - **k12.** A run killed after its record and before `os.replace`, then data giving the old pin again. The dry
    run reports the `pin_replacement_not_made` record and writes nothing. The run appends it and keeps the pin.
    On a copy of the killed record, data giving the new pin again are an immediate retry: the replacement is made
    under its existing record, and no record is added.
  - **A broken chain is reported** (four kinds of mismatch, `chain_ok` false).
- **G.** In a child process run as the operator runs CW, on a copy of the locked tree:
  - The clean tree passes.
  - An untracked `src/sitecustomize.py` (the review's route) and a `research/trading/long/uuid.py` each refuse,
    naming the file: `check_files`, the command line's live run, dry run and rehearsal, and the read. Nothing is
    written.
  - Files under src/ that no import reaches (a `.pth`, a module of another name) refuse the tracker through
    `check_src`.
  - No tracked module on the tracker's `sys.path` has a protected name. `stray_modules` finds none in the test
    process, and production's `src/` holds only package metadata.
- **H.** be06ba4's tracker (from `git archive`, in a child process, on synthetic data) wrote the pin. Its first run
  was killed after the pin's link; its second, on revised data, replaced the pin under round 5's id and wrote the
  first session file (2024-12-02, a schedule day); its third wrote 2024-12-03 (the cohort's fills).
  - This code continued the record through 2025-01-02 (the first countable day) and its fills on 2025-01-03,
    then an idle run. It took a ticket correction of the old tracker's CW1 ticket, then sold and exited that
    cohort (2025-03-06, 2025-03-07).
  - Nothing was refused or rewritten. The old bytes are a prefix of every file, and the pin and the old session
    files are unchanged. The idle runs wrote nothing.
  - The record equals one this code made from the start with the same runs and correction, apart from the code
    and lock hashes, `crash_repairs.jsonl` included: the pin's record has the same id.
  - The read's chain check passes, and its `tracker_code` lists both cw_paper.py versions.
  - The 22e4dfa case is kept and passes.

**After the lock replacement (`fe57176`, 2026-12-03 17:59 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree. It checks:
  - the committed lock;
  - the locked files;
  - the modules loaded (the 6 locked modules and 35 fearsignal modules), none shadowing a protected name from the
    checkout, and the bytecode caches Python would run for them (`stale_caches()` lists none);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged, and no importable file
    under src/ outside src/fearsignal;
  - the static files (`config/frozen_v3.json` `c3804d1f…`, `config/trading_inputs.json` `448cefdb…`,
    `outputs/trading/long/CW/dev/events_CW1.csv` `22423e7f…`), all unchanged;
  - the environment.

  The tracker's `check_files()` passes too (lock SHA-256 `7c8dc158…`). So does the live tracker's
  `check_committed()`: the lock on disk is HEAD's (`fe57176`), the clone is not shallow, a committed revision
  records src/fearsignal `d2194f1a…`, and HEAD holds every file the lock records, as it records them.
- **The countable dates are unchanged.** With `--full-history`, the lock's commits on HEAD's history are
  `fcf9855`, `7e35c6f`, `c7b5c2a`, `59bddc3`, `ef139e8`, `12348f9`, the merge `22e4dfa`, `db0fd2b`, `c37af99` and
  `fe57176`. `countable_after` is still the first lock commit's author time (`fcf9855`, 2026-12-03 00:04:18 UTC).
  The 21 cohorts run 2026-12-07..2028-08-09 and the sample 2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py, cw_dev.py,
  `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `be06ba4`. Against round 5's
  lock, the file hashes changed for CW.md, cw_lock.py, cw_paper.py, cw_read.py and the test only. The static files
  and the environment are unchanged.
- **Tests.**
  - `tests/test_long_cw.py`: 144 passed (10 min 4 s).
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    144 passed at 2026-12-08T15:00Z and 144 passed at 2028-11-09T00:00Z. `livecal.now_utc` was not called
    during either run. The patched `cw_lock.utc_now` was called 8 times in each, all by `make_lock` in A-1's
    lock-writing test, for the lock's `made_utc` alone.
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed. The
    one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test; src/fearsignal is untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 62 s):
  - Its rows carry cw_paper.py `98b9747a…`, cw_lock.py `7ec2ccd3…` and src/fearsignal `d2194f1a…`, the locked
    hashes.
  - They equal round 5's rehearsal (after `c37af99`) row for row (ids, order and content) apart from the code
    hashes: 276 tickets, 194 fills, 14,679 marks and 124 exits, and no divergence. No row has a new field.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 5's apart from the code and lock hashes, and carry no new field.
  - No session recorded a declaration no-op or a crash repair. The pin is byte-identical (`aed0e156…`,
    2024-01-02..2024-12-31, 252 sessions). There is no `crash_repairs.jsonl`, temporary or moved-aside file.
- **A-1 on a clone of `fe57176`.** The checks used the review's command-line driver: the tracker's command line on
  synthetic data (the real calendar and tickers, synthetic values) served through a patched `trading/live.state`,
  with the clock at 2026-12-07T21:31Z. The clone and its record were throwaway, outside the repository.
  - **The re-lock procedure.** The 2029 tables were committed alone and the lock written.
    - Not committed, and then staged, the lock refuses the live run and the dry run ("not HEAD's committed
      lock"), before any data load, writing nothing.
    - Committed alone, `check_files`, `check_committed` and `verify_lock` pass, and the dry run and the live run
      go through (3 session files).
  - **cw_paper.py edited and not committed** (the review's a02 chain).
    - `cw_lock.py --write` refuses, naming the file; the lock is unchanged.
    - A lock forced over the edit (make_lock's check patched out) was committed alone. `check_files` passes, and
      `check_committed` refuses naming cw_paper.py. So do the live run and the dry run, before the data load,
      writing nothing.
    - With HEAD's file restored and the lock rewritten and committed alone, every check passes and the dry run
      goes through.
  - **events_CW1.csv edited and not committed** (a04). `--write` refuses the same way. With a forced lock
    committed alone, `check_committed` names the file, `verify_lock` refuses the uncommitted file, and the live run
    refuses, writing nothing. Restored and re-locked, every check passes and the live run goes through.
  - **The read's `code_at_git_head`** on that record: 3 sessions checked at their recorded HEAD, no mismatch.
- **The calendar-table extension, proved on a copy** (a clone of `fe57176`, outside the repository; its commits
  are the copy's own):
  - The test module's `_extend_tables` wrote 2029's rows, by NYSE's standing rules, into the copy's tables: ten
    closures (2029-01-01, 01-15, 02-19, 03-30, 05-28, 06-19, 07-04, 09-03, 11-22, 12-25) and three early closes
    (07-03, 11-23, 12-24). `cw_lock.table_changes` against the lock found the tables alone changed.
  - The table edit was committed alone. `cw_lock.py --write` then ran on the clean tree, and the lock was
    committed alone.
  - `check_committed`, `check_files` and `verify_lock` passed on the copy's new lock. src/fearsignal's hash
    became `bb0e00e0…`. The coverage moved to 2029-12-31 (`cw_paper.COVER_END` and livecal's half-day cover). The
    countable start (`fcf9855`), the 21 cohorts and the 484-session sample were unchanged.
  - `tests/test_long_cw.py`: 144 passed (11 min 20 s). Then `check_committed` passed again on the copy.
- **Production, read only.** With ROOT set to the production checkout (nothing there run or written), B-1's module
  check finds no shadowing module (its venv, `.venv` in the checkout, is excepted as the interpreter's own
  installation) and its file check finds no importable file under `src/`.
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout and from the copies.

## 2026-12-03: seventh review's fixes before the first countable schedule day (not amendments)

The seventh review (of `b89abc3`) confirmed one class of findings, in three reports: `cw_paper.correct` wrote any
`fields`, and `cw_paper.corrected` applied any of them to the fills the tracker reads (VC6-1, VC6-2, VD6-1). A
`fields` that is not a JSON object stopped every run, and no later correction could undo it. An unparseable date or
planned exit stopped every run with a traceback, and a null date dropped the position silently. A `ticket_id`
correction, which round 6 documented as supported, made the tracker fill the ticket again at every session: it wrote
no fill row but marked a position entered that day, wrote a calendar correction that no closure caused, and refused
at the closing ticket's open. An `exit_planned` correction changed no sell or exit and wrote a false `exit_moved`
divergence. The review also found three minor gaps:
- a correction refused for a torn last line told the operator to run the tracker, but a run with nothing to process
  leaves the line (VC6-3);
- git's index flags (assume-unchanged, skip-worktree) hide an edit from `git status`, so writing the lock and the
  read's clean-tree check passed over an uncommitted edit of a locked file (B6-1);
- committed files were hashed as raw blobs, so under an end-of-line attribute or a smudge filter every committed-code
  check would refuse falsely (VD6-2).

The orchestrating session also asked that a missing git binary be a declared refusal (E), and for continuity with
the record that `be06ba4`'s tracker starts tonight, a fills drop included (F).

Every change below is to the tracker, the read, the lock check, the tests or the docs, made before the first
countable schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py,
`config/trading_long_cw.json`, `research/live/livecal.py` and src/fearsignal are byte-identical to `be06ba4`, and
src/fearsignal's content hash stays `d2194f1a…`. No session file or ledger row gains a field. The read's report gains
`tracker_torn_tails`, and each listed correction gains `problems`. Nor does any change touch the schedule, the claim or
the sample, so none is an amendment (CW.md 6.1). The countable start stays fixed by `fcf9855`.

**A. What a correction may say (`cw_paper.py`, `cw_read.py`; VC6-1, VC6-2, VD6-1).**
- **One check.** `cw_paper.correction_problems(name, fields)` is pure: no I/O, and it never raises. `correct` applies
  it before it writes a row, and `corrected` before the tracker applies one. The read reports it. A correction's
  `fields` must meet all of these:
  - a non-empty dict with string keys, which `json.dumps(fields, allow_nan=False)` writes;
  - no key that identifies the row or records its provenance (`cw_paper.IDENTITY_KEYS`). Every file has `id`,
    `corrects`, `fields`, `ticket_id`, `variant`, `ticker`, `signal_date`, `code_sha256`, `written_utc`,
    `data_through` and `late`. Reading each file's writers added the file's own: a ticket's `action`, `slot`,
    `closes_position` and `late_cohort`; a fill's `ticket_late`; a divergence's `kind` and `date` (its id is
    `V:<kind>:<key>`); and a crash repair's record keys;
  - for `fills.jsonl`, only `status`, `open_adj`, `open_raw`, `note` and `reason` (`cw_paper.FILL_FIELDS`):
    - `status` exactly "not entered": a drop. "entered" is refused, because a drop is final: once the tracker has
      acted on it, restoring the fill would need sells and marks it never wrote;
    - `open_adj` and `open_raw` a finite number > 0 (not a bool), or null;
    - `note` and `reason` a string, or null.

  A fill's date, planned exit and ticket follow from its ticket, the schedule and the calendar (a closure declared
  later is the tracker's own calendar correction), so they are never corrected.
- **What each kind of correction does now** (this replaces round 6's `fills.jsonl` bullet in entry A, "What a
  correction does, per file").
  - **A drop** (`fills.jsonl`, `{"status": "not entered"}`). The tracker applies it from its next run on
    (`positions`).
    - The position is no longer held: no mark, closing ticket or exit is written for it.
    - A closing ticket already written stays, and no exit follows it.
    - A later cohort that selects the name buys it, so a roll that would have closed it is a buy, with no position
      to close (`closes_position` and `shares_sold` null). Its fill and marks cite that buy.
    - The dropped fill's ticket stays filled and is never filled again. Rows written before the drop stay as written.
  - **A price, note or reason on a fill** (`open_adj`, `open_raw`, `note`, `reason`). The tracker applies it to the
    fill, but no later row reads those values, so it changes nothing the tracker writes.
  - **A correction of `tickets.jsonl`, `marks.jsonl`, `exits.jsonl`, `divergences.jsonl` or
    `crash_repairs.jsonl`.** An annotation, as in round 6. No reader applies it, every reader leaves it out, and the
    tracker writes what it would have written without it.
  - **The read** applies none. `reported.tracker_corrections` lists every correction row of the five files. Each row
    shows the row corrected, the fields, the reason and the time; whether the original exists; whether the tracker
    applies it (`applied_by_tracker`: a fills row that cites an original fill by its id and passes the check); and the
    check's `problems`.
- **`correct` refuses, writing nothing**, each time naming the key, the reason and the operator's step:
  - fields the check refuses;
  - a `reason` that is not a non-empty string;
  - a file other than the five and `crash_repairs.jsonl`;
  - an id not in the file, and a correction row's id (round 6);
  - a drop of a fill whose status, its corrections applied, is already "not entered";
  - a drop of a fill whose position's exit is recorded: the position was held and sold, so a note annotates it
    instead;
  - the run lock held by another run, and the file states in B.
- **`corrected` never raises.** It applies a correction row, all of its fields, only when the row cites an original row
  of the file by its id (a string) and its fields pass the check. It applies nothing of any other row: one written by
  hand, by `be06ba4`'s or round 6's `correct`, or damaged. Such a row can never stop the tracker or change what it
  writes. A row whose id is not a string (a hand edit) no longer stops the tracker either: the tracker's id lookups
  (`_new_rows`, `_record_repair`, the session's crash repairs and divergences) read string ids only, and every id
  the tracker or `correct` writes is one.
- **Continuity.** A row that `be06ba4`'s or round 6's `correct` wrote is applied as before when it is a drop, a
  price, a note or a reason. These are now skipped, and the read lists them with their problems: a date, planned
  exit, ticket or id correction; a status of "entered"; and fields that are not an object, which stopped every run
  before. `correct` has no command line: a correction is written only by an operator's call.

**B. A refused correction names the step that works (`cw_paper.py`, `cw_read.py`; VC6-3).**
- **The gap.** A kill inside `correct` leaves a torn last line and no session pending. The refusal said "run the
  tracker first", but a run with nothing to process writes nothing and leaves the line, and the correction still
  refused.
- **Now** `correct` tells the two states apart:
  - rows of an incomplete session in any of the five files (a kill before its session file): "run the tracker first
    (its rerun of that session cuts them), then append the correction";
  - a torn last line in any of the five files, or in `crash_repairs.jsonl` for a correction of it, with no session's
    rows pending: "the tracker's next session run (after the next close) records and cuts it …; append the correction
    after that run".
- **The read reports** each torn last line of the five files and `crash_repairs.jsonl`
  (`reported.tracker_torn_tails`: file, offset, bytes, SHA-256). This is a report, not a refusal: no reader parses a
  torn line, and the tracker's next session run records it and cuts it: a `cut` record with `torn_bytes`, or, in
  `crash_repairs.jsonl`, a `torn_record` record that replaces the line and notes it (`replaces_torn_record`).

**C. "Committed" is judged by content (`cw_lock.py`, `cw_read.py`; B6-1).**
- **The gap.** `make_lock` (`cw_lock.py --write`), `verify_lock` and the read's preflight decided "committed" from
  `git status`. A locked file whose index entry has the assume-unchanged or skip-worktree flag and is edited shows
  nothing there. `--write` then recorded bytes no commit holds, and the read's preflight passed while running that
  code. Only the live tracker's `check_committed` compared content.
- **`cw_lock.not_committed`** compares every LOCKED and CONFIG_LOCKED file on disk with its blob at HEAD, as a
  checkout writes it (D). A file HEAD lacks, or one missing on disk, is listed. It also compares src/fearsignal's
  content hash with HEAD's src/fearsignal. It reads no index flag.
  - `make_lock` refuses on any mismatch, after its `dirty` check.
  - `verify_lock(require_clean=True)` (the read's clean-tree check) refuses on any mismatch.
  - The read's preflight, with `verify`, also runs `check_committed` (the lock on disk is HEAD's, and HEAD holds
    every file it records, as it records them).
- **`cw_lock.dirty`** also lists every index entry under the paths it checks (CLEAN_PATHS, or the locked paths for
  `make_lock`) that is flagged assume-unchanged (a lowercase tag in `git ls-files -v`) or skip-worktree (tag S). Each
  listing names the flag and the command that clears it, so the refusal names the cause.
- **`cw_lock.py --write`** prints a refusal as "refused: …" and exits 3, as the tracker's and the read's command lines
  do. It no longer ends in a traceback.
- **A correction to the sixth review's entry (B).** Its checks say that once the change is undone or committed,
  `cw_lock.py --write` "makes the lock, which records the committed bytes". The lock records the bytes on disk.
  Round 6 decided "committed" from `git status`, which an index flag silences, so those bytes could be ones no commit
  holds. From this round `make_lock` refuses unless the bytes on disk are HEAD's by content, and only then are the
  bytes it records the committed ones.

**D. What a checkout writes (`cw_lock.py`, `cw_read.py`; VD6-2).**
- **The gap.** `committed_sha256`, the src/fearsignal tree hash and the read's `code_at_git_head` hashed raw blobs. A
  checkout with an end-of-line attribute (`*.py text eol=crlf`), `ident` or a smudge filter writes other bytes, so
  every committed-code check would have refused falsely.
- **Now** `cw_lock.checkout_bytes` gives each blob's bytes as a checkout writes them: `git cat-file --filters
  --path=<path> <blob>`, with the attributes in force in the working tree. It is used in `committed_sha256`,
  `tree_contents` and `tree_sha256`, and so in `committed_src`, `check_committed` and `not_committed`. It is also
  used in `check_committed`'s comparison of the lock and in the read's `code_at_git_head`.
- **A filter git cannot apply refuses**, naming the file, its blob and its attributes (`git check-attr -a`), with
  git's message. Two cases: a required filter that fails (git exits non-zero), and a filter whose program is missing
  (git prints an error and writes the blob unchanged).
- **This repository** has no `.gitattributes` and no `core.autocrlf`, so the bytes are the blobs' and every hash is
  unchanged. Production's checkout has none either (checked read-only: `git check-attr -a` on the locked files is
  empty, and no index entry under CLEAN_PATHS is flagged).

**E. No git (`cw_lock.py`, and every git call of `cw_paper.py` and `cw_read.py`).** Every git call runs through
`cw_lock._git_run`. When no git binary is on PATH, the call refuses with "git is not installed or not on PATH:
install it, then rerun" (`cw_lock.GitMissing`, a `Refused`), never a traceback. The callers that read a git failure
as an answer let it through: `committed_src`, the declarations' history and the read's `code_at_git_head`. Any other
failure to start git refuses, naming the command and the directory.

**F. A record that be06ba4's tracker starts is continued by this code (tests).** Round 6's two continuity cases, H
(`be06ba4`) and K (`22e4dfa`), were rerun on this code. H now also takes a fills drop: after the first countable day
and its fills, a drop of one of the fills the old code wrote, then the cohort's sells and exits, and an idle rerun.
The checks below give the result.

**G. Docs.** The docstrings of `cw_lock.py`, `cw_paper.py` (`correct` and `corrected` included) and `cw_read.py`,
CW.md's builder's record (appended) and this entry. CW.md and LOG.md were only appended to: each old file is a byte
prefix of the new one.

**Operator's steps for each refusal (new or changed in this round).**
- **"a correction of <id> in <file>.jsonl cannot be written: <problems>: write one that passes (correct()'s
  docstring), nothing was written".** Write a correction that passes:
  - fields a non-empty JSON object that names no identity or provenance key;
  - for a fill, only `status` ("not entered"), `open_adj` and `open_raw` (a number > 0, or null), and `note` and
    `reason` (a string, or null);
  - a non-empty reason;
  - one of the five files or `crash_repairs.jsonl`.

  A fill's date, planned exit or ticket is never corrected. If the order was never filled, drop the fill. If a fill's
  record is wrong in any other way, record it with a note and in this log.
- **"<id> is not in <file>.jsonl: cite a row of the file (nothing was written)".** Cite the id of a row of that file.
- **"<id>'s status, its corrections applied, is 'not entered': there is no position to drop …".** Nothing to drop.
  Annotate the fill with a note (`{"note": …}`) if needed.
- **"<id>: its exit is recorded (<exit id>): the position was held and sold, so it cannot be dropped; annotate it with
  a note instead …".** Annotate the fill with a note (`{"note": …}`), and record the finding in this log.
- **"[…] hold an incomplete session's rows (session […]: a kill before its session file): run the tracker first (its
  rerun of that session cuts them), then append the correction (nothing was written)".** Run the tracker. Its rerun of
  the named session cuts those rows and writes the session again. Then append the correction.
- **"[(<file>, <bytes>, <offset>)] (file, bytes, offset) end in a torn last line (…), never part of the record, and no
  session's rows are pending: the tracker's next session run (after the next close) records and cuts it (…); append
  the correction after that run (nothing was written)".** Wait for the tracker's run of the next session, after the
  next close (the routine's run). A run before then has nothing to process and leaves the line. Then append the
  correction. Until then the read lists the line under `tracker_torn_tails`.
- **"uncommitted or untracked files: …" with an entry "h (assume-unchanged: git update-index --no-assume-unchanged)
  <file>" or "S (skip-worktree: git update-index --no-skip-worktree) <file>"**, from the read's clean-tree check, and
  **"locked files have uncommitted changes (modified, staged or untracked): […]"** with such an entry, from
  `cw_lock.py --write`. Clear the flag, one flag per command: `git update-index --no-assume-unchanged -- <file>`, then
  `git update-index --no-skip-worktree -- <file>`. Given together in one command, git clears only the first. Then
  `git status` shows the edit. Commit it (and replace the lock: commit the edit alone, write the lock, commit it
  alone), or restore HEAD's (`git checkout -- <file>`), then rerun.
- **"the locked files (LOCKED, CONFIG_LOCKED, src/fearsignal) on disk are not HEAD's by content (…): […]: …"**, from
  the read's clean-tree check or `cw_lock.py --write`. Run `git ls-files -v -- <file>` to see whether a flag hides the edit (a
  lowercase tag, or S). Clear any flag as above, then commit or restore the edit. Write the lock again if the edit is
  meant, and rerun.
- **"git cannot write <file> as a checkout would (blob <id>; attributes: …): <git's message>: fix git, or the filter
  its attributes name (its program, or the attribute), then rerun".** Install or fix the filter program the
  attributes name, or remove the attribute (a `.gitattributes` change in CLEAN_PATHS is itself a change to commit).
  Then rerun. Nothing was written.
- **"git is not installed or not on PATH: install it, then rerun".** Install git, or put it on PATH, then rerun.
  Nothing was written.
- **"git <command> cannot be started in <directory> (<error>): fix that, then rerun".** Fix what is named (usually a
  directory that does not exist, or a permission), then rerun.
- **`cw_lock.py --write` printing "refused: …" and exiting 3.** Follow the step the refusal names. No lock was written.

**Where the fixes go beyond the review's wording, and why.**
- **The identity keys (A) include each file's own,** found by reading every writer of the five files and of
  `crash_repairs.jsonl`. A ticket's `action`, `slot` and `closes_position` decide what the tracker does with it, a
  divergence's id is made of its `kind`, and a crash repair's keys are the repair. None may be replaced.
- **A drop of a fill whose exit is recorded is refused (A),** as the task allows: the position was held and sold, and
  the exit row stands. A drop of a held position is refused while its session is incomplete (B's first step), and
  accepted after the rerun.
- **`correct` checks a drop against the fill's status with its corrections applied,** so a second drop of a dropped
  fill refuses, even when the first was written by hand.
- **The tracker's id lookups read string ids only (A).** Without that, a hand-written row whose id is a list or an
  object stopped every run with a TypeError in `_new_rows`. For string ids, every id the tracker or `correct` writes,
  nothing changes.
- **A torn line of `crash_repairs.jsonl` blocks only a correction of that file (B).** A correction of another file
  never touches it, and the tracker's next session run replaces it.
- **`dirty`'s listing names both flags when both are set,** with one `git update-index` command per flag. Given
  together, `--no-assume-unchanged --no-skip-worktree` clears only the first (git 2.43, found while testing).
- **`checkout_bytes` runs one `git cat-file --filters --path=<path>` per file.** git 2.43's `--batch --filters` prints
  each blob's unfiltered size in its header but writes the filtered bytes, so its output cannot be split.
  src/fearsignal's 46 files take about 0.1 s, and the whole `not_committed` check about 0.15 s. An undefined filter
  driver passes the blob through, as a checkout does.
- **E covers every failure to start git.** A missing binary is `GitMissing`. Any other `OSError` (for example a
  working directory that does not exist) refuses, naming the command and the directory.

**Checks on this code, before the lock is replaced.**
- **Tests.** `tests/test_long_cw.py`: 155 passed (11 min 37 s). Of these, 144 are kept from round 6 and 11 are new.
  - Kept tests changed: H (F, below). The skeptics' three tests were adapted: a fill's date, planned exit and ticket
    are no longer corrected, and a fill's status is only "not entered".
  - Two changes came after that run, each with its test: the tracker's id lookups read string ids only, and `dirty`
    lists both flags of an entry with one command each. The 9 tests they touch passed after them: round 6's five
    correction tests, VC6-1's two, VC6-3's and B6-1's. The full suite on the locked code is below.
- **A.**
  - **The three findings' cases** (the skeptics' tests, adapted). `correct` refused, writing nothing (the record's
    bytes unchanged):
    - 34 fills `fields`: JSON text, a list, a number, null, {}, a NaN, a key that is not a string, a value json cannot
      write, statuses other than "not entered" ("entered" included), dates and planned exits in any form, prices that
      are not finite numbers > 0 (0, -1, a string, a bool, an infinity, 10**400), a note or reason that is not a
      string, a key outside the five;
    - 4 tickets `fields` (the object check holds for every file), 4 reasons that are not non-empty strings, and 3
      names that are not files a correction can cite;
    - 6 identity corrections of the fill the roll day sells (its ticket to another filled ticket or an unknown one,
      its id, its variant, `corrects`, and a status with a ticket);
    - VD6-1's 20 cases.

    After VC6-2's and VD6-1's refusals the tracker ran through the roll day (2025-04-04) and the exit open
    (2025-04-07) to 2025-04-08, and its record equals the control's, session files included. Valid corrections are
    still written, in file order.
  - **Rows the tracker cannot apply, written by hand** (VC6-1): fields that are JSON text, a list, a date, a ticket,
    status "entered", and a row citing a list. Also rows whose id is a list or an object, in `fills.jsonl`,
    `tickets.jsonl`, `divergences.jsonl` and `crash_repairs.jsonl`. `positions()` equals the uncorrected record's. The
    runs through 2025-04-08 complete, the five files and every session file equal the control's apart from those
    rows, and so does `tracker_differences`. The read lists each row as not applied by the tracker, with its problems.
  - **A drop at each point of a hold** (synthetic world, against a control without the drop). The record equals the
    control with the drop's documented effect (`_drop_expected`: from the next session, no mark, closing ticket or
    exit of the position; a roll that would close it is a buy), session files included, and the ledger checks hold:
    - **before the first mark**: the entry session (2025-04-07) was killed between its fills and its marks. The drop
      refused ("run the tracker first"), writing nothing. After the rerun it was accepted, and from 2025-04-08 no mark
      was written for the position;
    - **mid-hold**: a CW2 position (H 126), dropped after 2025-04-03;
    - **after the sell ticket, before the exit open**: the CW1 position the roll day sells, dropped after 2025-04-04.
      Its sell ticket stays, and no exit follows;
    - **after the exit**: refused ("its exit is recorded … annotate it with a note instead"), writing nothing. A note
      was accepted and changed nothing;
    - **a position whose cohort rolls**: a CW1 position whose name the roll day's cohort selects again, dropped
      before the roll day. The roll became a buy with no position to close, and its fill and marks cite the buy;
    - **a second drop** of a dropped fill refused. The read lists each drop as applied by the tracker.
  - **Random corrections (property test, seeded).** Between runs on the paths of round 6's every-file test (a
    non-schedule day, the roll day, the exit open after a dry run, a schedule day declared closed from the start and
    restored, and a late catch-up of four sessions), random `fields` went through `correct` for rows of every file,
    `crash_repairs.jsonl` included. The fields were JSON values of every kind, nested, with NaN, infinities, huge
    numbers, every fill key and identity keys. Each was either refused, writing nothing, or written, and only fields
    that pass the check were written (no drop). Valid corrections of every file were written too. Random correction
    rows were also appended by hand, with fields, `corrects` and `reason` of any JSON kind, NaN included, and an
    unhashable `corrects`. No run, dry run, `positions()` or read part raised or refused. The record equals the
    control's apart from the correction rows, and the read reports `applied_by_tracker` true exactly for the fills
    rows the tracker applies.
- **B.** A kill inside `correct` (20 bytes of a tickets row) left a torn line and no session pending:
  - the next correction refused, naming the next session's run;
  - the read reported the line (file, offset, bytes, SHA-256);
  - an idle run (2025-04-03, nothing to process) wrote nothing, and the correction still refused;
  - the roll day's run (2025-04-04) recorded the cut (`torn_bytes` 20, no ids) and cut the line, and the correction
    was then written.

  The same held for `crash_repairs.jsonl` (a kill inside a correction of the cut record): the refusal named the next
  session's run, and that run replaced the line with a `torn_record` record noting it. A kill inside the 2025-04-07
  session's run left its rows: the correction refused with "run the tracker first", and after the rerun the five
  files equal the control's.
- **C.** In a git repository holding the locked tree, each step a child process run as the operator runs CW
  (src/ on PYTHONPATH):
  - `cw_lock.py --write`, the lock committed alone, a LOG.md commit, an output commit, a paper-record commit on a
    side branch merged into HEAD (a merge commit), and a `.venv` inside the checkout: `verify_lock`,
    `check_committed`, the read's preflight and `cw_lock.py --write` pass, and the tracker's command line reaches the
    data load.
  - cw_read.py, cw_paper.py, src/fearsignal/forecast.py and `events_CW1.csv`, each flagged assume-unchanged and then
    skip-worktree and then edited (`git status` shows nothing): `--write` refuses (exit 3, the lock unchanged).
    `verify_lock`, the preflight and `--write` name the flag and the file, and the tracker refuses, writing nothing.
  - With a lock written by hand over the edit and committed alone (what `--write` wrote before this fix),
    `check_committed` and the tracker refuse ("HEAD does not hold the files …").
  - `dirty` lists both flags, each with its command, and `not_committed` reads content, not flags.
- **D.** In a repository with `*.csv text eol=crlf` and `*.py text eol=crlf` (CRLF on disk, LF blobs), with a lock of
  the files on disk committed alone:
  - `check_committed` passes, `not_committed` lists nothing, `committed_src` finds the code, `make_lock` refuses
    nothing, and the read's `code_at_git_head` matches. The raw blobs would differ.
  - A required filter that fails, and a filter whose program is missing, each refuse, naming the file and its
    attributes.
  - In this repository (no attributes) the bytes are the blobs'.
- **E.** In a child process whose PATH holds no git, 18 entry points refuse with "git is not installed or not on
  PATH: install it, then rerun": the lock's git queries, `dirty`, `not_committed`, `make_lock`, `verify_lock`,
  `check_committed`, the countable start, `committed_src`, the declarations' history, the tracker's command line,
  `make_plan`, the read's `code_at_git_head`, its search for prior reads and its preflight. `cw_lock.py --write` prints
  the refusal and exits 3. Nothing is written.
- **F.** `be06ba4`'s tracker (from `git archive`, in a child process, on synthetic data) started the record: a first
  run killed after the pin's link, a run on revised data that replaced the pin, and then a schedule day and its
  fills.
  - This code continued it through the first countable day (2025-01-02) and its fills, then an idle run. It took a
    ticket correction of one of the old code's CW1 tickets and a drop of another of its fills (2025-01-04). It then
    sold and exited that cohort (2025-03-06, 2025-03-07), with an idle rerun after.
  - Nothing was refused or rewritten. The old bytes are a prefix of every file, the pin and the old session files are
    unchanged, and the idle runs wrote nothing.
  - The record equals one this code made from the start with the same runs and corrections, apart from the code and
    lock hashes, `crash_repairs.jsonl` included. The drop's effect holds: the position was marked through
    2025-01-03 and never after, with no closing ticket and no exit, while the cohort's other positions were sold and
    exited.
  - The read's chain check passes, its `tracker_code` lists both cw_paper.py versions, and its corrections list the
    drop as applied by the tracker and the ticket correction as not.
  - The 22e4dfa case (K) passes on this code.

**The lock was replaced twice in this round.** `d2b265f` (21:13 UTC) covered the fixes (`daf2aee`). Item A's
property test was to draw unicode keys and huge values, and its generator drew neither; that was found after this
replacement. `a588a8a` extends the generator: every key a fill row has; unicode, blank and empty keys (a lone
surrogate included); ints beyond a float's range; negative infinity; a denormal; and 5,000-character strings. The
test passes. Recorded over one run, the 78 fields it drew held 8 unicode or blank keys, 4 empty keys, 10 huge ints,
7 lone surrogates and 5 long strings. `20cf12f` (21:18 UTC) replaced the lock again, alone. Between the two locks
only the test's hash differs. The checks below ran on `20cf12f`; the post-lock checks that had started on `d2b265f`
were stopped.

**After the lock replacement (`20cf12f`, 2026-12-03 21:18 UTC).**
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree. It checks:
  - the committed lock;
  - the locked files, and that they, the static files and src/fearsignal on disk are HEAD's by content
    (`not_committed()` lists nothing), with no index entry flagged (`dirty()` and `flagged()` list nothing);
  - the modules loaded (the 6 locked modules and 35 fearsignal modules), none shadowing a protected name from the
    checkout, and the bytecode caches Python would run for them (`stale_caches()` lists none);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged, and no importable file
    under src/ outside src/fearsignal;
  - the static files (`config/frozen_v3.json` `c3804d1f…`, `config/trading_inputs.json` `448cefdb…`,
    `outputs/trading/long/CW/dev/events_CW1.csv` `22423e7f…`), all unchanged;
  - the environment.

  The tracker's `check_files()` passes too (lock SHA-256 `1bb6b3aa…`). So does the live tracker's
  `check_committed()`: the lock on disk is HEAD's (`20cf12f`), the clone is not shallow, a committed revision
  records src/fearsignal `d2194f1a…`, and HEAD holds every file the lock records, as it records them (hashed as a
  checkout writes them).
- **The countable dates are unchanged.** With `--full-history`, the lock's commits on HEAD's history are
  `fcf9855`, `7e35c6f`, `c7b5c2a`, `59bddc3`, `ef139e8`, `12348f9`, the merge `22e4dfa`, `db0fd2b`, `c37af99`,
  `fe57176`, `d2b265f` and `20cf12f`. `countable_after` is still the first lock commit's author time (`fcf9855`,
  2026-12-03 00:04:18 UTC). The 21 cohorts run 2026-12-07..2028-08-09 and the sample 2026-12-08..2028-11-08, 484
  sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py,
  cw_dev.py, `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `be06ba4` and
  `b89abc3`. Against round 6's lock, the file hashes changed for CW.md, cw_lock.py, cw_paper.py, cw_read.py and the
  test only. The static files and the environment are unchanged.
- **Tests.**
  - `tests/test_long_cw.py`: 155 passed (11 min 4 s).
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    155 passed at 2026-12-08T15:00Z (11 min 24 s) and 155 passed at 2028-11-09T00:00Z (11 min 19 s).
    `livecal.now_utc` was not called during either run. The patched `cw_lock.utc_now` was called 8 times in each,
    all by `make_lock` in A-1's lock-writing test, for the lock's `made_utc` alone.
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed
    (5 min 23 s). The one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test; src/fearsignal
    is untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 59 s):
  - Its rows carry cw_paper.py `6a1bd3a0…`, cw_lock.py `817e9809…` and src/fearsignal `d2194f1a…`, the locked
    hashes.
  - They equal round 6's rehearsal (after `fe57176`) row for row (ids, order and content) apart from the code
    hashes: 276 tickets, 194 fills, 14,679 marks and 124 exits, and no divergence. No row has a new field.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 6's apart from the code and lock hashes, and carry no new field.
  - No session recorded a declaration no-op or a crash repair. The pin is byte-identical (`aed0e156…`,
    2024-01-02..2024-12-31, 252 sessions). There is no `crash_repairs.jsonl`, temporary or moved-aside file.
- **The calendar-table extension, proved on a copy** (a clone of `20cf12f`, outside the repository; its commits
  are the copy's own):
  - The test module's `_extend_tables` wrote 2029's rows, by NYSE's standing rules, into the copy's tables: ten
    closures (2029-01-01, 01-15, 02-19, 03-30, 05-28, 06-19, 07-04, 09-03, 11-22, 12-25) and three early closes
    (07-03, 11-23, 12-24). `cw_lock.table_changes` against the lock found the tables alone changed.
  - The table edit was committed alone. `cw_lock.py --write` then ran on the clean tree, and the lock was
    committed alone.
  - `check_committed`, `check_files` and `verify_lock` passed on the copy's new lock. src/fearsignal's hash
    became `bb0e00e0…`, as in round 6. The coverage moved to 2029-12-31 (`cw_paper.COVER_END` and livecal's
    half-day cover). The countable start (`fcf9855`), the 21 cohorts and the 484-session sample were unchanged.
  - `tests/test_long_cw.py`: 155 passed (11 min 9 s). Then the same checks passed again on the copy, with the
    same results.
- **After all of the above**, the checks of the first three items passed again on this checkout, with the same
  results, and `git status` showed no change (ignored files only).
- **Production, read only** (git queries with `--no-optional-locks`; nothing run or written there).
  - At `be06ba4`: `git check-attr -a` on the locked files, the static files and a src/fearsignal module printed
    nothing, and the 76 index entries under CLEAN_PATHS were all tagged H, so none was flagged.
  - Again at `302a0d4`, production's HEAD by then, one commit after `be06ba4` with the same locked files, static
    files and src/fearsignal: `git check-attr -a` on all 76 files under CLEAN_PATHS printed nothing, and all 76
    were tagged H.
  - There is no `core.autocrlf`, `core.eol` or `core.attributesFile`, no `.git/info/attributes` and no tracked
    `.gitattributes`. The system git config defines `filter.lfs` (required), which no attribute names. So
    `checkout_bytes` gives the blobs' bytes there, and every hash production's checks compute is unchanged.
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout and from the copy.

## 2026-12-04: eighth review's fixes before the first countable schedule day (not amendments)

The eighth review (of `3df9df0`) confirmed two findings and reported ten minor ones.
- **VC7-1 and V7-4.** `correct` wrote fields nested about 1,000 levels deep. json's C encoder writes them, but the read
  copies every correction into its result and writes that result with `protocol.jsonable` and
  `json.dumps(indent=1)`, which recurse once per level. So the read raised RecursionError after its start record, on
  every rerun. At 9,994 levels `correct` itself raised RecursionError instead of refusing.
- **R7D-1.** Round 7 took HEAD's bytes from `git cat-file --filters`, so the checks depended on git settings that no
  lock records. Once `core.autocrlf=true` was set on an LF checkout, every committed-code check refused files
  byte-identical to HEAD's blobs, and so did the tracker's live run.
- **V7-1 and R7D-2.** A local smudge filter, with or without a clean filter, made an uncommitted edit of a locked file
  count as HEAD's. Round 6 had refused it.
- **V7-2.** Under a line-ending rule covering the lock, the LF lock that `--write` writes differs from its checkout
  form, so every run and read refused after the documented re-lock. The remedy the refusal named, `git checkout --`,
  rewrites nothing. CW.md's eighth record, item 4, overstated round 7's fix.
- **V7-3 and VC7-2.** An ORIGINAL row written by hand stopped every run, dry run and rerun with a TypeError, as did
  `positions()` and parts of the read. Such a row had a list or an object as its id, `ticket_id`, `closes_position`
  or `data_through`. So did a tickets correction row with a list id and an `action`. Round 7's "never stops a run"
  held only for the correction rows it tested.
- **VC7-3.** `correct` reported success for a row it never wrote. Its id could collide with a hand-written row's.
- **VC7-4 and R7A-1.** `correction_problems` and `correct` raised TypeError for a file name that is a list or a dict.
- **R7A-2.** The read listed corrections of `crash_repairs.jsonl` without their problems, and without whether the
  record they cite exists.

Every change below is to the tracker, the read, the lock check, the tests or the docs, made before the first
countable schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py,
`config/trading_long_cw.json`, `research/live/livecal.py` and src/fearsignal are byte-identical to `be06ba4`, and
src/fearsignal's content hash stays `d2194f1a…`. No session file or ledger row gains a field. In the read's report,
each correction of `crash_repairs.jsonl` gains `original_found`, `applied_by_tracker` and `problems`. Nor does any
change touch the schedule, the claim or the sample, so none is an amendment (CW.md 6.1). The countable start stays
fixed by `fcf9855`.

**A. How deep a correction may nest, and the read's guard (`cw_paper.py`, `cw_read.py`; VC7-1, V7-4).**
- **The check.** `correction_problems` refuses fields that nest objects and lists more than `MAX_NEST = 32` levels
  deep: `{"note": "x"}` is one level, `{"note": ["x"]}` two. `nests_deeper` counts the levels with an explicit stack.
  It never recurses, stops at the first container past the bound, and ends on a structure that contains itself. It
  runs before `json.dumps`, which recurses. Then:
  - `correct` refuses, writing nothing, at every depth past the bound, including 9,994 levels;
  - `corrected` skips the row;
  - the read lists the row with its problem.
- **What the read lists.** For each correction (`cw_read._listed`), it lists the id, `corrects`, fields, reason and
  `written_utc` as written when they nest at most 32 levels and json writes them. Otherwise it lists the value as its
  JSON text, cut to 4,000 characters, or as "(nests too deep for json to write)".
- **Every other path record content takes into the read's result was checked.**
  - The original rows of the five files reach the result as counts, as ids (strings, by C) and as divergence kinds
    (through `str`).
  - `crash_repairs.jsonl` records reach it as copies of their fields: id, kind, session, file, offset, bytes,
    sha256, sha256_new, cites, moved_to and `replaces_torn_record`. They also reach it through the pin chain's
    records and mismatches. Its corrections reach it as in the five files.
  - Session files reach it as code hashes, git heads, the environment and the pinned closes' hash. The pin reaches
    it as its hash.

  Any of these can carry a hand-written deep value. So one catch-all guard sits where the read writes its result:
  `cw_paper.bounded(doc)`. It walks the document iteratively and replaces any dict, list or tuple nested
  `GUARD_NEST = 100` levels down with its JSON text, cut to 4,000 characters, before `protocol.jsonable` and
  `json.dumps` run (src/fearsignal is unchanged). When nothing is that deep, `bounded` returns the very document it
  was given, so the result file is byte for byte what it was. A test shows this on the suite's live-shaped read. The
  read marker's records go through the same guard.
- **Session files.** A session file copies its session's crash-repair records (`crash_repair`). A hand-written
  record nested deeper than `json.dumps(indent=1)` writes, or holding a NaN, stopped the session file's write after
  the session's rows were appended. The records are now copied through `bounded(..., finite=True)`: a subtree 100
  levels down is written as JSON text, and a number that is not finite as null. A record the tracker writes is
  copied unchanged.
- **Files nested deeper than json reads.** RecursionError is now read as "json cannot parse it". A session file and
  the pin are then read as incomplete files, as a truncated one already was. A read result is then the declared
  damaged-result refusal, with the step it already named.

**B. "HEAD's" under line-ending settings and filters (`cw_lock.py`, `cw_read.py`; R7D-1, R7D-2, V7-1, V7-2).**
- **The rule.** `cw_lock.checkout_pairs` gives each file's blob bytes (one `git cat-file --batch`) and the bytes a
  checkout writes now (`git cat-file --filters`). A file on disk is HEAD's when its bytes equal either one. Both are
  committed content, and git status treats both as unmodified.
- **What may differ.** The two forms may differ by line endings only: they must be equal once CRLF is replaced by LF
  in both. Any other difference refuses, naming the file, its blob, its attributes (`git check-attr -a`) and the
  step. That covers a smudge filter, `ident` on a file holding `$Id$`, and a working-tree-encoding. It refuses even
  when the file on disk is the blob, because such a filter can hide an edit from `git status`.
- **Where it applies.**
  - `not_committed`, and through it `make_lock` (`--write`), `verify_lock(require_clean=True)` and the read's
    preflight;
  - `committed_sha256s` and `tree_sha256s`, and through them `check_committed`: the lock's comparison, the recorded
    hashes and the src/fearsignal tree;
  - `committed_src`;
  - the read's `code_at_git_head`, which accepts either form, a checkout's first.
- **src/fearsignal is judged as one tree.** Its content hash must be the tree's hash as a checkout writes it, or as
  its blobs are. A tree with some files in each form is refused: neither hash covers it, and `committed_src` could
  not rebuild it. The step is to restore the tree. The locked files and the static files are judged one by one.
- **Each refusal's step now works in the state that triggers it.**
  - `RESTORE`: "rm <file>, then git checkout HEAD -- <file>"; for src/fearsignal, `rm -r src/fearsignal`, then
    `git checkout HEAD -- src/fearsignal`. `git checkout` alone rewrites nothing while git sees a file as unmodified
    (V7-2).
  - `CLEAR_FLAGS`, as in round 7.
  - For a filter: remove the attribute where it is set. That is `.gitattributes` (committing the change),
    `.git/info/attributes`, or the file `core.attributesFile` names; `git check-attr -a -- <file>` lists it. Then
    unset the filter's configuration and restore the file as above.
  - The committed-lock refusal names `CLEAR_FLAGS`, then: commit the lock alone once git status lists it, or restore
    HEAD's lock as above.
- **What stays as it was.** The lock records the bytes on disk. A later checkout in the other line-ending form, such
  as CRLF after an LF lock, changes every locked hash, so the tracker's `check_files` refuses ("locked files differ
  from the lock"). The step is to restore the locked form: undo the setting, then remove the files and check them out
  again. A re-lock over the new bytes before the first countable schedule day is the documented re-lock.
- **This repository and production** have no attributes and no `core.autocrlf`, so every hash is unchanged.

**C. Damaged lines (`cw_paper.py`, `cw_read.py`; V7-3, VC7-2).**
- **The fields readers hash.** Reading `cw_paper.py` and `cw_read.py` gave each field that a reader of the original
  rows uses as a dict key, a set member or an `in` operand (`cw_paper.KEYED`):
  - tickets: `id` (the dicts of `positions` and `session`, and `in filled`), `closes_position` (the closing dict),
    `ticker` (the column index), `variant` (`cw.VARIANTS`), `signal_date` (the cohort sets) and `data_through` (the
    provisional test of `final_rows` and `provisional_tail`). A ticket's `slot` goes through `int()` and becomes a
    dict key.
  - fills: `ticket_id` (the filled set, and `in tickets` in `positions`), `date` and `data_through`.
  - marks: `data_through`.
  - exits: `ticket_id` (the exited set) and `data_through`.
  - divergences: `variant`, `signal_date`, `date` and `ticker` (the `held_not_rebought` set), and `data_through`.
  - crash_repairs: `id` (the records, and the pin chain's id set), `cites` (the chain's cancelled set and `in ids`)
    and `data_through`.

  `kind` and `session` are compared with `==`, and `PIN_KINDS` is a tuple, so a list there stops nothing.
- **One parser.** `cw_paper._row` parses every line for `read_rows` and `provisional_tail`. A damaged line refuses.
  A line is damaged when json cannot parse it (RecursionError included), when it is not an object with an id, or
  when it is an original row (one without `corrects`) whose id is not a string, or whose `KEYED` field is present and
  neither a string nor null. A ticket whose `slot` is neither an integer nor null is damaged too. The refusal:
  "<file> line <n> is not a row the tracker writes (field …), and it is not a torn last line …: the file is damaged
  (a hand edit, or damage): restore <file> from a copy taken before it, or remove that line (keeping a copy of the
  file), then rerun".
- **Parsed before anything is written.** `check_rows` parses all six files before a run, a dry run, the rehearsal, a
  correction or the read writes anything, so marks.jsonl, which a session reads only in its write phase, refuses
  first too.
- **Every caller handles the refusal as declared.** The tracker's command line prints "refused: …" and exits 3. The
  read refuses before its start record. `correct` refuses. `positions()`, `cw_read.corrections` and
  `cw_read.crash_repairs` raise it as `Refused`.
- **Correction rows are left out of every reader of the original rows:** `positions`, the session's tickets, exits
  and divergences, the crash-repair records copied to a session file, `pin_chain`, the crash-repair lookups
  (`_record_repair`, the pin's id) and the read. A hand-written correction row stops nothing, whatever its id,
  `corrects`, fields or other keys.
- **The writers were checked.** Every row written by `be06ba4`'s, `b89abc3`'s, `3df9df0`'s and this round's tracker
  and `correct` passes. Their ids are f-strings. Their tickers, variants, dates, `data_through`, `closes_position`,
  `ticket_id` and `cites` are strings or null. A buy or roll ticket's `slot` is the plan's integer index, and a sell
  ticket has none. `be06ba4`'s record continued by this code (case H) and round 4's (case K) pass.
- **Not checked.** A field of the right kind with a wrong value is out of scope: a date that does not parse, an
  unknown ticker or variant, a missing field, a beta that is not a number. Such a hand edit can still stop a run with
  a traceback, and the step is the same: restore the file from a copy.

**D. A correction's id (`cw_paper.py`; VC7-3).** `correct` refuses an `original_id` that is not a string before it
takes the run lock, writing nothing. Its row's id is `C:<original id>:<k>`, where k is the first number that no row
of the file uses as an id. A row written by hand may hold `C:<id>:1` and cite another row, or cite a list. `correct`
refuses unless `append_rows` wrote its row, naming the id. Corrections still apply in file order: k is only a label.

**E. Arguments of any kind (`cw_paper.py`; VC7-4, R7A-1).**
- **`correction_problems`** checks `isinstance(name, str)` before it looks the name up. A wrapper turns any exception
  raised by an argument's own methods into a problem, so it never raises for any Python value of the name or the
  fields. It first refuses fields holding more than `MAX_VALUES = 10,000` values (`holds_more`, bounded work), so a
  structure whose items share references is never walked in full.
- **`correct`** checks and copies its arguments (`_correction_args`) before the run lock: exact strings, and the
  fields as JSON values. Any failure is the declared refusal, so `correct` raises only `Refused` and then writes
  nothing.
- **`_short`** writes at most 4 levels and 10 items a level (reprlib), so a refusal's text is bounded too.

**F. Corrections of `crash_repairs.jsonl` listed (`cw_read.py`; R7A-2).** `reported.tracker_crash_repairs.corrections`
lists each correction row as the five files' are: file, id, corrects, fields, reason and `written_utc`, plus
`original_found` (it cites a record's id), `applied_by_tracker` (always false: the tracker applies none) and
`problems` (`correction_problems` for crash_repairs). A record's field of the wrong kind (an `ids` that is not a
list, a `saved` that is not a path) is reported as found, never a traceback.

**G. Corrections of round 7's text** (appended here; the old text stands).
- **CW.md, the seventh record, item 4**, says "a checkout whose attributes write CRLF is not refused". That held only
  while the files on disk were what a checkout wrote at the time of the check, and not for the lock. Under a
  line-ending rule covering the lock, every run refused after the documented re-lock. With `core.autocrlf=true` set
  on an LF checkout, every check refused (V7-2). Item 6 of the record appended after the eighth review replaces it.
- **This log, round 7's entry D**, says `checkout_bytes` gives "each blob's bytes as a checkout writes them" and that
  this removes false refusals. It made the checks depend on git settings that no lock records (R7D-1), and it counted
  a smudge filter's output as HEAD's, so a local filter could hide an edit (V7-1, R7D-2). Round 7's test (`*.csv` and
  `*.py text eol=crlf`, with the lock committed alone) passed, but the lock under a rule covering `*.json` and
  autocrlf after the checkout were not tried.
- **This log, round 7's tests**, say rows "whose id is a list or an object, in `fills.jsonl`, `tickets.jsonl`,
  `divergences.jsonl` and `crash_repairs.jsonl`" never stop a run. That held only for the correction rows tested. An
  original row with such an id stopped every run. So did a tickets correction row with a list id and an `action`
  (V7-3, VC7-2). The module docstring of `cw_paper.py` ("never stops a run either") and the test's docstring are
  corrected in place.

**The operator's step for each new refusal.**
- **A damaged line** (C): restore the file from a copy taken before the damage, or remove that line, keeping a copy
  of the file. Then rerun.
- **Fields too deep or too large** (A, E): write a correction with plain fields, nesting at most 32 levels and
  holding at most 10,000 values.
- **An `original_id` that is not a string** (D): cite the row's id, a string.
- **A correction not written** (D: a row with its id is already in the file): rerun, and the next k is chosen.
- **A filter beyond end-of-line conversion** (B): remove the attribute where it is set (`git check-attr -a -- <file>`
  lists it), unset the filter's configuration, then `rm <file>` and `git checkout HEAD -- <file>`, and rerun. To keep
  an edit, commit it once git status shows it, then replace the lock.
- **Not HEAD's by content**, a mixed src/fearsignal tree included (B): clear any index flag, then restore HEAD's file
  (rm, then `git checkout HEAD --`), or commit the edit once git status lists it. Then rerun, replacing the lock if
  the edit was committed.
- **The lock not HEAD's** (B): clear any index flag, then commit the lock alone once git status lists it, or restore
  HEAD's lock (rm, then `git checkout HEAD --`). Then rerun.

**Tests** (`tests/test_long_cw.py`, appended).
- **A.**
  - `correct` at one level past the bound, at 1,500 and at 9,994 levels is refused, writing nothing, in each of the
    five files and `crash_repairs.jsonl`. At the bound it writes in each.
  - `correction_problems` returns a problem for 100,000 levels and for a list that contains itself.
  - Hand-written correction rows 1,500 levels deep (a tickets row's fields and reason, and a crash_repairs
    correction) never stop the read. The read and its rerun complete with start and complete records, listing the
    deep values as text.
  - The guard returns the very document when nothing is deep, so the suite's live-shaped read writes the same bytes.
  - A crash_repairs record 1,500 levels deep, and a session file's git_head that is a list, never stop the read. A
    list src hash is a declared refusal.
- **B.** Each in a temporary repository, with child processes for the command lines:
  - These pass `not_committed`, `check_committed`, `committed_src`, `verify_lock`, the preflight,
    `code_at_git_head`, the tracker's dry run (stopped at the data load) and `--write`: `core.autocrlf=true` after an
    LF checkout; `* text=auto eol=crlf` in `.git/info/attributes`; `*.py text eol=crlf` in `core.attributesFile`;
    VD6-2's committed attributes after a fresh checkout and re-lock; and committed `*.py`, `*.csv`, `*.md` and `*.json
    text eol=crlf` after a fresh checkout and a re-lock committed alone (an LF lock).
  - These refuse, writing nothing: R7D-2's smudge/clean pair hiding an edit of cw_dev.py, V7-1's filter on
    cw_paper.py, and `ident` on a locked file holding `$Id$`. The checks refuse, `--write` exits 3, and the tracker's
    command line refuses. Each passes again after the step its refusal names.
- **C.** Each shape of a02 (part hand), p02 and p01's P4, plus a line 100,000 levels deep and a slot, a fill's date and
  a cites of the wrong kind, goes through the roll day's run, dry run and rerun, `positions()`,
  `cw_read.corrections`, the read's crash_repairs and `correct`. A damaged line refuses each call that reads its file,
  naming the file, the line and the field, and writes nothing. The other lines stop nothing, including a crash_repairs
  record of the session 1,500 levels deep with a NaN. A control passes the same calls.
- **D.** P3, P3b and a list `original_id` (refused before the run lock). A row `append_rows` did not write refuses.
- **E.** 600 random draws of the name, `original_id`, fields and reason from strings and odd values: lists, dicts,
  tuples, sets, bytes, None, booleans, NaN, huge integers, 100,000 levels, self-containing and shared-reference
  structures, and objects whose `__eq__`, `__hash__`, `__repr__`, `__format__` or iteration raise.
  `correction_problems` always returns a list of strings. `correct` raises only `Refused`, writing nothing then, and a
  valid draw writes one row.
- **F.** crash_repairs corrections are listed with `original_found`, `applied_by_tracker` false and `problems`.

**The checks after the lock replacement (`34c00a2`, 2026-12-04 00:58 UTC).** The fixes are `f9d0c1f`. `34c00a2`
replaced the lock alone, over a clean tree. Against `20cf12f`'s lock, only the hashes of CW.md, cw_lock.py,
cw_paper.py, cw_read.py and the test changed.
- **The lock holds.** `cw_lock.verify_lock()` passes on the clean tree. Its checks cover:
  - the committed lock;
  - the locked files on disk, which, with the static files and src/fearsignal, are HEAD's by content
    (`not_committed()` lists nothing), with no index entry flagged (`dirty()` and `flagged()` list nothing);
  - the modules loaded (the 6 locked modules and 35 fearsignal modules) and their bytecode caches
    (`stale_caches()` lists none);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged;
  - the static files (`config/frozen_v3.json` `c3804d1f…`, `config/trading_inputs.json` `448cefdb…`,
    `outputs/trading/long/CW/dev/events_CW1.csv` `22423e7f…`), all unchanged;
  - the environment.

  The tracker's `check_files()` passes (lock SHA-256 `51e9779d…`). So does the live tracker's `check_committed()`:
  the lock on disk is HEAD's (`34c00a2`), and HEAD holds every file the lock records, as the blob's bytes or a
  checkout's.
- **The countable dates are unchanged.** With `--full-history`, the lock's commits on HEAD's history are
  `fcf9855`, `7e35c6f`, `c7b5c2a`, `59bddc3`, `ef139e8`, `12348f9`, the merge `22e4dfa`, `db0fd2b`, `c37af99`,
  `fe57176`, `d2b265f`, `20cf12f` and `34c00a2`. `countable_after` is still the first lock commit's author time
  (`fcf9855`, 2026-12-03 00:04:18 UTC). The 21 cohorts run 2026-12-07..2028-08-09, and the sample runs
  2026-12-08..2028-11-08, 484 sessions.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py,
  cw_dev.py, `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `be06ba4` and
  `3df9df0`.
- **Tests.**
  - `tests/test_long_cw.py`: 166 passed (14 min 20 s; round 7 had 155). The time grew because every tracker run in
    the suite now parses all six files first (`check_rows`).
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    166 passed at 2026-12-08T15:00Z (14 min 38 s) and 166 passed at 2028-11-09T00:00Z (14 min 55 s).
    `livecal.now_utc` was not called during either run. The patched `cw_lock.utc_now` was called 8 times in each,
    all by `make_lock` in the parent process, for the lock's `made_utc` alone (round 8's lock writes run in child
    processes).
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed
    (6 min 9 s). The one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test. src/fearsignal is
    untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 74 s).
  - Its rows carry cw_paper.py `703d0f53…`, cw_lock.py `028b81e6…` and src/fearsignal `d2194f1a…`, the locked
    hashes.
  - They equal round 7's rehearsal row for row (ids, order and content) apart from the code hashes: 276 tickets, 194
    fills, 14,679 marks and 124 exits, and no divergence. No row has a new field.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 7's apart from the code and lock hashes, and carry no new field.
  - No crash repair, and the pin is byte-identical. There is no `crash_repairs.jsonl`, temporary or moved-aside
    file.
- **Continuity with production's record** (synthetic data).
  - Case H (`be06ba4` starts the record with a pin replacement and two sessions) and case K (round 4's tracker)
    passed again on the locked code (53 s).
  - A new variant runs from a script outside the repository, so no locked file changed. `be06ba4`'s tracker writes
    the first session only, a clean first run with the pin and one session file, as production's record holds
    2026-12-03 alone. This code continues from the next session, through the first countable schedule day and its
    fills, a ticket correction and a fills drop of the old tracker's rows, and the sale and exit of its cohort.
    - Nothing was refused or rewritten. Every line passes round 8's parser, before and after.
    - An idle run writes nothing.
    - The record equals one this code made from the start, apart from the code and lock hashes.
    - The drop's documented effect holds.
    - `tracker_code` lists `be06ba4`'s cw_paper.py for the first session only and this code's from the next
      session. The read lists the drop as applied by the tracker and the ticket correction as not.

    1 passed (25 s). In it, the old code's 2024-12-02 holds 15 tickets, and the record grew to 65 sessions.
- **The calendar-table extension, proved on a copy** (a clone of `34c00a2`, outside the repository; its commits
  are the copy's own):
  - The test module's `_extend_tables` wrote 2029's rows, by NYSE's standing rules, into the copy's tables: ten
    closures (2029-01-01, 01-15, 02-19, 03-30, 05-28, 06-19, 07-04, 09-03, 11-22, 12-25) and three early closes
    (07-03, 11-23, 12-24). `cw_lock.table_changes` against the lock found the tables alone changed.
  - The table edit was committed alone. `cw_lock.py --write` then ran on the clean tree, and the lock was committed
    alone.
  - `check_committed`, `check_files` and `verify_lock` passed on the copy's new lock. src/fearsignal's hash became
    `bb0e00e0…`, as in rounds 6 and 7. The coverage moved to 2029-12-31 (`cw_paper.COVER_END` and livecal's
    half-day cover). The countable start (`fcf9855`), the 21 cohorts and the 484-session sample were unchanged.
  - `tests/test_long_cw.py` on the copy: 166 passed (14 min 58 s). Then the same checks passed again on the copy,
    with the same results.
- **After all of the above**, the checks of the first three items passed again on this checkout, with the same
  results, and `git status` showed no change (ignored files only).
- **Production, read only** (git queries with `--no-optional-locks`; nothing run or written there). At `302a0d4`,
  production's HEAD (one commit after `be06ba4`, with the same locked files, static files and src/fearsignal),
  there is no `core.autocrlf`, `core.eol` or `core.attributesFile`, no `.git/info/attributes` and no tracked
  `.gitattributes`. `git check-attr -a` on the 82 tracked files under research/trading/long, config, livecal.py,
  src/fearsignal, the test and the dev outputs printed nothing, and none was flagged. The system git config defines
  `filter.lfs`, which no attribute names. So both forms of every file are its blob, and every hash production's
  checks compute is unchanged. Production's record (`outputs/trading/long/CW/paper/`) was not read. Every row shape
  `be06ba4`'s tracker writes passes round 8's parser (cases H and K, the variant above).
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout and from the copy.

## 2026-12-04: ninth review's fixes before the first countable schedule day (not amendments)

The ninth review (of `3203621`) confirmed no finding and reported five minor ones. Their ids repeat across the review's
three lenses, so each is named with its lens here.
- **R8V-1, fixes lens.** `cw_lock._git_run` ran plain `git`, which reads replacement objects from `refs/replace`. The
  route: edit cw_paper.py, replace HEAD by a commit holding the edit, write the lock (`--write` exited 0), commit it on
  HEAD's real tree as L, then `git replace L L'` with L' holding the edit. git status was then clean, every gate passed
  with the edited module loaded, and no commit on the branch held the edit. Round 7 behaved the same. Round 8 had not
  tried the variables that point git elsewhere (`GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, …), a grafts file or
  `git replace --graft`.
- **R8V-2, fixes lens, new in round 8.** Round 8's text put the literal keyword that `ident` expands into cw_lock.py's
  docstring, the test and CW.md (item 6 of its record). `checkout_pairs` refused whenever a file's checkout form
  differed from its blob beyond line endings, even when the file on disk was the blob. So an ident attribute set after
  an LF checkout (`*.py ident`, `*.md ident` or `* ident`) made every gate refuse files byte-identical to HEAD's, and
  `--write` exited 3. Round 7 passed.
- **R8V-3, fixes lens.** `row_damage` took null in every field a reader uses as a key. A ticket written by hand with a
  null `signal_date` or `ticker` passed, then stopped every run, dry run and rerun with a TypeError or a KeyError; a
  null `variant` would too. Round 7 behaved the same.
- **R8V-1, crash lens.** A field that a reader converts but does not hash was not checked. A ticket whose `tier` is a
  list stopped every run, dry run and `positions()` with a TypeError (`int(t.get("tier", 0))`). Round 8's "Not
  checked" bullet did not name it.
- **R8V-1, diff lens.** `bounded` and `nests_deeper` pushed every child of every container, with no visited set. On a
  value with shared references the work was exponential: `bounded` on a list that holds itself twice,
  `bounded(shared(40))` and `nests_deeper(shared(30))` did not finish in 20 s (`shared(n)`: `a = [a, a]`, n times). No
  caller reaches this (every value passed is parsed JSON or the read's own output, both trees), but round 8's docstring
  and this log said it "ends on a structure that contains itself".

Round 8's report also left open: a wrong kind or a missing field where no reader hashes (its not-fixed item 1), a
blank line that `read_rows` skipped and `provisional_tail` refused (item 2), the refusal "locked files differ from the
lock" naming no step (item 4), and session files edited by hand with a field of the wrong kind (item 5).

Every change below is to the tracker, the read, the lock check, the tests or the docs, made before the first
countable schedule day (2026-12-07 09:30 New York). None touches the rule: cw.py, cw_dev.py,
`config/trading_long_cw.json`, `research/live/livecal.py` and src/fearsignal are byte-identical to `be06ba4`, and
src/fearsignal's content hash stays `d2194f1a…`. No session file or ledger row gains a field, and no reader requires a
field that a tracker version does not write. None touches the schedule, the claim or the sample, so none is an
amendment (CW.md 6.1). The countable start stays fixed by `fcf9855`.

**A. What git is pointed at (`cw_lock.py`; R8V-1 of the fixes lens, and round 8's unchecked routes).**
- **One door.** Every git call of cw_lock, cw_paper and cw_read goes through `cw_lock._git_run` (checked: cw_paper and
  cw_read run no subprocess; they call `cw_lock.git` and the lock's helpers). It now runs
  `git --no-replace-objects …` in `_git_env()`: this process's environment without the variables of `GIT_REDIRECT`,
  with `GIT_NO_REPLACE_OBJECTS=1`. Every other variable is kept, `GIT_CONFIG_COUNT`, `GIT_CONFIG_KEY_<n>` and
  `GIT_CONFIG_VALUE_<n>` included.
- **The variables removed** (`GIT_REDIRECT`). They are every variable that git 2.43 itself lists as local to a
  repository (`git rev-parse --local-env-vars`): `GIT_DIR`, `GIT_WORK_TREE`, `GIT_IMPLICIT_WORK_TREE`,
  `GIT_INDEX_FILE`, `GIT_OBJECT_DIRECTORY`, `GIT_ALTERNATE_OBJECT_DIRECTORIES`, `GIT_COMMON_DIR`,
  `GIT_REPLACE_REF_BASE`, `GIT_GRAFT_FILE`, `GIT_SHALLOW_FILE` and `GIT_PREFIX`. The list leaves out the configuration
  ones (`GIT_CONFIG`, `GIT_CONFIG_PARAMETERS`, `GIT_CONFIG_COUNT`), which are kept, and `GIT_NO_REPLACE_OBJECTS`,
  which is set. Three more point git at other refs, objects or attributes: `GIT_NAMESPACE`, `GIT_QUARANTINE_PATH` and
  `GIT_ATTR_SOURCE`. `git help git` could not be read here, because this system has no manual pages. So the list was
  checked against `git rev-parse --local-env-vars` and against the variable names compiled into the git binary. No
  other variable among them names a repository, work tree, index, object store, history or attribute source.
- **Why the configuration is kept.** The task requires it, and the harness's settings (`credential.interactive`,
  `url.<base>.insteadOf`) change no local query. No configuration turns replace refs back on: with
  `--no-replace-objects`, `-c core.useReplaceRefs=true`, `GIT_CONFIG_COUNT` and `GIT_CONFIG_PARAMETERS` all still give
  the real objects (tried here on git 2.43.0). A configuration that changes what a checkout writes (`core.autocrlf`,
  a filter) is judged by B's rule, as before.
- **The process's own environment.** Importing cw_lock removes the `GIT_REDIRECT` variables from `os.environ` and sets
  `GIT_NO_REPLACE_OBJECTS=1`. livecal.py's git calls (`_git`, livecal.py:276-279, used by `code_info` and
  `lock_history`) inherit `os.environ`, so they see the same repository and objects. Nothing in the tracker or the
  read calls them today: both use only livecal's calendar functions. But src/fearsignal's `frozen.committed_spec_hash`
  runs plain git (ls-files, status, hash-object, rev-parse) inside the live data load
  (`trading/live.state` → `data.live_panel` → `_frozen_history`). An inherited `GIT_DIR` or `GIT_INDEX_FILE` would
  point those calls at another repository's spec, so the variables must be removed from `os.environ` too, and they
  are. livecal.py and src/fearsignal are unchanged.
- **A grafts file refuses.** git honours `<git common dir>/info/grafts` even with `--no-replace-objects`, so it can
  change the history that `countable_after`, `lock_commits` and `declaration_commit` read. `check_not_shallow`, which
  every history walk calls first, now also refuses when that file exists, naming it and the step: "remove it
  (rm <file>; keep a copy elsewhere if it is wanted), then rerun". Calls that walk no history (`not_committed`,
  `code_at_git_head`, `--write`) are not affected. `objects/info/alternates` is left as it is: an alternate store's
  objects are named by their hashes, so it cannot change what a commit holds.

**B. "HEAD's" when the file is its blob (`cw_lock.py`, `cw_read.py`; R8V-2).**
- **The rule.** A file whose bytes on disk equal HEAD's blob is HEAD's, before its checkout form is looked at.
  `checkout_pairs`, `tree_sha256s` and `committed_sha256s` take `accept`, the hashes that count as the blob: the bytes
  on disk for `not_committed`, the lock's and the disk's for `check_committed`, and the hashes a session recorded for
  `code_at_git_head`. Where those hashes are the blob's, no checkout form is computed. Only a file that differs from
  its blob is compared with what a checkout writes. `_EOL_ONLY` refuses only when that file differs from the blob AND
  the checkout form differs from the blob beyond line endings.
- **Round 8's refusals still refuse.** In V7-1's and R7D-2's routes, the disk holds smudge(blob) or an edit, never the
  blob, so they meet the same check as before. R7D-1 (`core.autocrlf=true` after an LF checkout) still passes. The
  round-8 tests of these routes pass. The ident route in them now builds its keyword at run time, and still refuses:
  the file is checked out under the attribute, so the disk is not the blob.
- **The literal keyword is gone from the code and the test.** cw_lock.py's docstring no longer holds it. The test
  builds it at run time (`b"# $" + b"Id$"`, and the like). No commit message holds it. CW.md, which is locked, keeps its
  literal (line 583, round 8's record item 6). This log keeps its two (round 8's entry), but no gate reads this log,
  which is not locked. Both files are append-only.
- **What that means for an ident attribute on `*.md`.** Set after an LF checkout, it changes nothing: CW.md on disk is
  its blob, so every gate passes and `--write` exits 0. git status stays clean too, because ident's clean side
  collapses the keyword again. A checkout made under the attribute is different: a fresh clone, or rm and checkout,
  writes CW.md with the keyword expanded. That file differs from its blob and from the lock, and its checkout form
  differs from the blob beyond line endings. So it stays refused, as declared. This is round 8's known limit 4: the
  lock records the bytes on disk. The refusal names the step: remove the attribute, then `rm` the file and
  `git checkout HEAD --` it. The same holds for `*.py ident` or `* ident` and any locked file that holds the keyword.
  None does now except CW.md.
- **`code_at_git_head`'s docstring is corrected.** It said "a report, never a refusal". It refuses when git is missing.
  It also refuses when a file whose recorded hashes are not its blob's has a checkout form git cannot write, or one
  that differs from the blob beyond line endings. A mismatch is still reported, never refused.

**C. Kinds and forms of record fields (`cw_paper.py`, `cw_read.py`; R8V-3, R8V-1 of the crash lens, round 8's
not-fixed items 1, 2 and 5).**
- **What is checked.** Every field that a reader in cw_paper.py or cw_read.py uses from an original row of the five
  ledgers or of `crash_repairs.jsonl`. "Uses" means it hashes, indexes, compares or sorts the field, passes it to
  `int()`, `float()` or arithmetic, or parses it as a date. Each such field must have the kind and form that every
  tracker version writes there (`cw_paper.FIELD_RULES`, read by `row_damage`). A field that every version writes must
  be present. Null is allowed only where some writer writes null. A field present where no rule names it, and every
  field no reader uses, stays free. A row of the wrong kind is named first, then a missing field. A correction row
  (one with `corrects`) is still judged only by `correction_problems`, and every reader of the original rows still
  leaves it out. The refusal is round 8's `DAMAGED`, naming the file, the line, the field and the step.
- **Where the rules come from.** Each rule was read off the writers of `be06ba4`, `b89abc3`, `3df9df0` (round 7),
  `3203621` (round 8) and this round. All five write the same fields in the same forms, with one exception:
  `pin_replacement_not_made` records exist only from `b89abc3` on. Every version writes the ledger rows, the session
  files and the pin with `allow_nan=False`, so it never writes a NaN. Its numbers come from `_f` and `_full`, finite
  or null. Its dates are `str(date)` (YYYY-MM-DD), its times `livecal.iso` (YYYY-MM-DDTHH:MM:SSZ), its tiers and slots
  Python integers, and a ticket's beta is never null (cw.py fills 1.0).
- **The forms.**
  - string: any string. integer: an int, not a bool.
  - number: an int or a float, not a bool, that `float()` takes. json reads NaN and Infinity as floats, and every
    reader takes them as floats, so they pass. An integer too large for a float does not.
  - object: a JSON object.
  - day: YYYY-MM-DD, a real calendar date from 1678-01-01 to 2261-12-31, the days pandas' Timestamp holds.
  - utc: YYYY-MM-DDTHH:MM:SSZ, a real date and time.
  - action: buy, roll or sell. status: entered or not entered.
  - variant: one of cw.py's variants (CW1, CW2). ticker: a ticker of `universe.tickers()`.

  The table. "Rows" is the rows a rule covers: every row of the file, or the rows of one action or kind
  (`RULE_KEY`). "Null" is whether null is allowed, and "required" whether the field must be present. "All five" means
  `be06ba4`, `b89abc3`, `3df9df0`, `3203621` and this round.

  | File | Rows | Field | Kind and form | Null | Required | Writers |
  |---|---|---|---|---|---|---|
  | tickets | every row | `id` | string | no | yes | all five |
  | tickets | every row | `action` | action | no | yes | all five |
  | tickets | every row | `variant` | variant | no | yes | all five |
  | tickets | every row | `ticker` | ticker | no | yes | all five |
  | tickets | every row | `signal_date` | day | no | yes | all five |
  | tickets | every row | `data_through` | day | no | yes | all five |
  | tickets | every row | `written_utc` | utc | no | yes | all five |
  | tickets | every row | `tier` | integer | no | yes | all five |
  | tickets | every row | `closes_position` | string | yes | no | all five (null on a buy) |
  | tickets | buy, roll | `slot` | integer | no | yes | all five |
  | tickets | buy, roll | `entry_open` | day | no | yes | all five |
  | tickets | buy, roll | `sample` | string | no | yes | all five |
  | tickets | buy, roll | `shares` | integer | yes | yes | all five |
  | tickets | buy, roll | `inputs` | object | no | yes | all five |
  | tickets | buy, roll | `inputs.beta` | number | no | yes | all five |
  | tickets | roll | `closes_position` | string | no | yes | all five |
  | tickets | sell | `closes_position` | string | no | yes | all five |
  | tickets | sell | `exit_open` | day | no | yes | all five |
  | fills | every row | `id` | string | no | yes | all five |
  | fills | every row | `ticket_id` | string | no | yes | all five |
  | fills | every row | `status` | status | no | yes | all five |
  | fills | every row | `date` | day | no | yes | all five |
  | fills | every row | `exit_planned` | day | yes | yes | all five (null when not entered, or past the NYSE tables) |
  | fills | every row | `data_through` | day | no | yes | all five |
  | marks | every row | `id` | string | no | yes | all five |
  | marks | every row | `data_through` | day | no | yes | all five |
  | exits | every row | `id` | string | no | yes | all five |
  | exits | every row | `ticket_id` | string | no | yes | all five |
  | exits | every row | `data_through` | day | no | yes | all five |
  | divergences | every row | `id` | string | no | yes | all five |
  | divergences | every row | `kind` | string | no | yes | all five |
  | divergences | every row | `date` | day | no | yes | all five |
  | divergences | every row | `data_through` | day | no | yes | all five |
  | divergences | every row | `variant`, `signal_date`, `ticker` | string | yes | no | all five (absent in some kinds; round 8's rule kept) |
  | divergences | `held_not_rebought` | `variant` | variant | no | yes | all five |
  | divergences | `held_not_rebought` | `signal_date` | day | no | yes | all five |
  | divergences | `held_not_rebought` | `ticker` | ticker | no | yes | all five |
  | crash_repairs | every record | `id` | string | no | yes | all five |
  | crash_repairs | every record | `kind` | string | no | yes | all five |
  | crash_repairs | every record | `session` | day | no | yes | all five |
  | crash_repairs | every record | `data_through` | string | yes | no | none (round 8's rule kept) |
  | crash_repairs | every record | `cites` | string | yes | no | `b89abc3` on (not-made records only) |
  | crash_repairs | every record | `sha256` | string | no | no | all five (cut, moved, pin_replaced) |
  | crash_repairs | `pin_replaced` | `sha256`, `sha256_new` | string | no | yes | all five |
  | crash_repairs | `pin_replacement_not_made` | `cites` | string | no | yes | `b89abc3` on |
  | session_*.json | the file | `date` | day | no | yes | all five |
  | session_*.json | the file | `interim` | object with a string `decision` | yes | no | all five (the interim look's session) |
  | session_*.json | the file | `slot` | object with an integer `index` and a string `status` | yes | no | all five |
  | session_*.json | the file | `late_slots` | list of such objects | yes | no | all five (when a slot is late) |
  | session_*.json | the file | `pinned_closes` | object with a string `sha256` | yes | no | all five |
  | session_*.json | the file | `raw_closes`, `schedule_closes` | object whose `raw_close` is an object of numbers or nulls | yes | no | all five |
  | pinned_closes.json | the file | `dates` | list of distinct days | no | yes | all five |
  | pinned_closes.json | the file | `tickers` | list of distinct strings | no | yes | all five |
  | pinned_closes.json | the file | `raw_close` | one list per date, of one number or null per ticker | no | yes | all five |

  Two rules cover every divergence row, as round 8's did, although only `held_not_rebought` rows are read by them:
  its `date` (a day, required), and its `variant`, `signal_date` and `ticker` (a string or null). Every writer writes
  them so (`date` on every row, the others as strings or not at all), so no written row is affected; a hand edit of
  them refuses.

  The readers of the session files are `stopped`, `slots_done`, `load_pin`, `recorded_closes`, the session's
  processed dates and slots, and the read's `harm_stop`, `tracker_code` and `pin_chain_report`. The readers of the pin
  are `pin_frame` and `recorded_closes`. Every other field of a session file or the pin is free. The read takes the
  code hashes, the code and the lock hash as found (round 8, A).
- **Session files and the pin.** A complete session file whose field a reader uses is missing or of the wrong kind
  refuses with `SESSION_DAMAGED`, naming the file, the field and the step (`session_damage`, in `session_records`, so
  in every reader). A complete pin of the wrong kind refuses with `PIN_DAMAGED` (`pin_damage`, in `load_pin`). An empty
  or partial one is still what a kill left: a real run moves it aside, as before. `check_rows` checks both before
  anything is written. It checks the pin only when no session file records a pin, or the pin is the one the first
  session file records. A changed pin is left to `load_pin`'s refusal, which names that.
- **Blank lines** (round 8's not-fixed item 2). A line holding only whitespace is skipped by `read_rows` and by
  `provisional_tail` alike (`_blank`), and lines are numbered alike. A blank line inside the provisional tail is cut
  with it. The newline that ends the last line starts no line. No version writes a blank line, so no record changes.
- **Round 8's known limit 4 now names its step.** `check_files` and `verify_lock` end "the locked files differ from the
  lock …" with `DIFFER_STEP`: run the locked code. When the files' line endings changed since the lock was written,
  undo that change, then for each file listed `rm <file>` and `git checkout HEAD -- <file>`, which writes the locked
  form again. Or replace the lock (`RELOCK`'s text: free before the first countable schedule day, after it an
  operational re-lock or an amendment).
- **No real record is refused.** The rehearsal, the synthetic records of round 8's crash tests, and the continuity
  records written by `be06ba4`, by round 8 and by this code all pass every check (the checks after the lock
  replacement, below). So does every record the test suite writes.
- **What stays out of scope:** consistency across rows, files and session files (see the known limits below).

**D. Bounded work on any structure (`cw_paper.py`, `cw_read.py`; R8V-1 of the diff lens).**
- **`nests_deeper`** is `_height(x, n + 1) > n`. `_height` makes one iterative walk with an explicit stack and
  memoizes each distinct container's height by `id()`, so a shared reference is not walked again. A container met
  again on its own path is a cycle, and counts as deeper than any bound. The walk stops as soon as the height reaches
  the bound. The work is linear in the distinct containers and their items.
- **`bounded`** decides with one such walk (`_scan`: each container's height capped at n + 1, its values written out
  capped at 10,001, whether a non-finite float is reachable, and whether the value is a tree). When nothing needs to
  change, it returns the very value it was given, as before. A tree is rebuilt by round 8's code, unchanged. A value
  that is not a tree (shared references or a cycle; no caller passes one) is rebuilt with each container written out
  at its first occurrence only. Every later occurrence, a container on its own path, and a container n levels down are
  written as JSON text. One that holds more than 10,000 values written out is written as a fixed note
  (`SHARED_TEXT`), since json.dumps would write it out in full.
- **The output for a tree is unchanged.** 300 random trees, nested up to 1,506 levels and holding NaN, infinities,
  strings, None and booleans, give the same `bounded` result as round 8's code (bounds 3 and 100, finite on and off).
  They give the same `nests_deeper` result too, at bounds 0 to 100. The suite's live-shaped read writes the same bytes
  (round 8's test passes), and the rehearsal's rows are compared below.
- **`cw_read._listed`** asks `holds_more` before `nests_deeper`, as `correction_problems` does. A correction's value
  that holds more than 10,000 values is now listed as its JSON text cut to 4,000 characters, as a deep one already
  was. `correct()` refuses to write such a value since round 8, so only a row written by hand, or by an earlier
  `correct()`, can hold one. No record of the suite or the rehearsal does, so the read's output there is unchanged.
- **Times** (cw-fix8b's m01 cases, in the test): a list that contains itself once or twice, `bounded(shared(40))`,
  `nests_deeper(shared(30))` and `correction_problems` on `shared(30)` each take under 0.01 s. `bounded(shared(150))`
  takes 0.16 s.

**E. Corrections of round 8's text** (appended here; the old text stands).
- **This log, round 8's entry A**, says `nests_deeper` "never recurses, stops at the first container past the bound,
  and ends on a structure that contains itself". It ended on a list that contains itself once. On a list that contains
  itself twice, and on any value whose items share references, the walk was exponential and did not end in any time a
  run has (R8V-1 of the diff lens). `bounded` was the same. Their docstrings in `cw_paper.py` are corrected in place.
  Every value that reaches them is parsed JSON or the read's own output, both trees, so no run or read was affected.
- **This log, round 8's entry B**, says a filter beyond end-of-line conversion is refused "even when the file on disk is
  the blob, because such a filter can hide an edit from `git status`". A file that is its blob hides nothing, so that
  refusal was a false one (R8V-2). With the literal keyword round 8 put into cw_lock.py, the test and CW.md, an ident
  attribute set after an LF checkout made every gate refuse. B above replaces it. Round 8's list of what refuses (a
  smudge filter, `ident` on a file holding the keyword, a working-tree-encoding), here and in CW.md's ninth record,
  item 6, now holds only for a file on disk that is not its blob, such as one checked out under the attribute.
- **This log, round 8's entry C, the "Not checked" bullet**, says a date that does not parse, an unknown ticker or
  variant, a missing field and a beta that is not a number are out of scope. For every field a reader uses, each of
  these is now checked (C above). The bullet also left out a field of the wrong kind that no reader hashes, such as a
  tier that is a list (R8V-1 of the crash lens), and a null where no writer writes one (R8V-3). Both stopped every run
  with a traceback. What stays out of scope is in the list of known limits below. Round 8's sentence that the writers'
  tickers, variants, dates and ids "are strings or null" was true of the writers, but its parser took null where no
  writer writes one.
- **Round 8's report, not-fixed item 4**, said the refusal "locked files differ from the lock" names no step. It now
  does (C above).

**The operator's step for each new refusal.**
- **A grafts file** (A): `rm <git common dir>/info/grafts`, keeping a copy elsewhere if it is wanted, then rerun. The
  refusal names the file.
- **A damaged line** (C; now also a field a reader uses of the wrong kind or form, or missing): as in round 8. Restore
  the file from a copy taken before the damage, or remove that line, keeping a copy of the file. Then rerun.
- **A damaged session file** (C): restore it from a copy taken before the damage, then rerun. A session file is part
  of the record, so it is never removed.
- **A damaged pin** (C): restore it from a copy taken before the damage, then rerun. While no session file records it
  (before the tracker's first session file), it is not yet part of the record. Moving it aside instead, keeping a copy,
  lets the next real run write it again.
- **The locked files differ from the lock** (round 8's known limit 4, now with its step): run the locked code. If the
  files' line endings changed since the lock was written (a setting or an attribute changed, then the files written
  again), undo that change, then `rm <file>` and `git checkout HEAD -- <file>` for each file listed. Or replace the
  lock: free before the first countable schedule day; after it, an operational re-lock or an amendment, as CW.md
  defines them.
- **A file checked out under an ident attribute** (B, declared): remove the attribute where it is set
  (`git check-attr -a -- <file>` lists it), then `rm <file>` and `git checkout HEAD -- <file>`, then rerun.

**What the tracker does not check: the known limits, in one place** (collected from the earlier entries and this
round; where an earlier entry says otherwise, this list governs).
1. **Consistency across rows, files and session files.** Examples: a fill whose ticket does not exist, an exit for a
   position never entered, two rows that contradict each other, a session file whose counts disagree with the rows,
   or ids that repeat across files. Each row, session file and pin is checked on its own, for the kinds and forms of
   the fields its readers use (C).
2. **A wrong value of the right kind and form.** Examples: a real date that is the wrong date, a ticker of the universe
   that is the wrong name, a beta that is a number but not the computed one, a close that is a number but not the
   vendor's. Fields that no reader uses are not checked at all. A hand edit of this kind can give a wrong record,
   and some can still stop a run with a traceback. The step is the same: restore the file from a copy.
3. **The lock records the bytes on disk.** A checkout in another line-ending form changes every locked hash (a setting
   or an attribute changed, then the files written again). So does a checkout made under an ident attribute that
   covers CW.md, the one locked file that holds the keyword. The tracker refuses ("the locked files differ from the
   lock") until the locked form is restored. The step is in the refusal (C, B).
4. **src/fearsignal is judged as one tree.** A tree mixing checkout and blob forms file by file is refused, by choice
   (round 8).
5. **Code that runs inside the tracker's or the read's process before their checks** is outside what any check in that
   process can see: a monkeypatch, a fake module entry, a cache deleted after import, a `.pth` file in the
   environment (CW.md's sixth record, item 6). The lock guards against accidental drift and makes the record
   auditable.
6. **The repository itself.** The checks read the checkout's own objects and refs as git reads them, with replace refs
   off and a grafts file refused (A). A repository whose object store, refs or commit-graph were edited by hand is
   outside them.
7. **git versions.** The checks were tried with git 2.43.0 only, in this environment, with the harness's variables
   set.
8. **A torn last line** is never refused. No reader parses one, and the tracker's next session run records and cuts it
   (round 7). A correction is refused while one is pending, with the step.
9. **The read's code checks.** The code each session recorded is checked against the lock only from the first
   countable schedule day through the sample's last session; practice sessions and later sessions may differ (round
   4). Whether a session's code is the code at the git HEAD it recorded is reported, never refused, and a session
   without a git HEAD (the rehearsal, the tests) is counted, not checked (round 6).
10. **Production's record** (`outputs/trading/long/CW/paper/`) was not read by this round, as instructed. Every shape
   that every tracker version writes passes: the rehearsal, the suite's records, round 8's crash tests' records, and
   cases H, K, V1 and V2 below.

**Tests** (`tests/test_long_cw.py`, appended; earlier tests changed as said at the end).
- **A.** Each runs in a temporary repository, with child processes started as the operator starts them (no
  `GIT_NO_REPLACE_OBJECTS` in their environment). They assert that nothing is written: files, refs and HEAD unchanged.
  - **v03's replace route.** First HEAD is replaced by a commit holding an edit of cw_paper.py. `not_committed` lists
    the file and `code_at_git_head` reports the mismatch. `verify_lock(require_clean=True)`, the read's preflight and
    the tracker's dry run refuse, and `--write` exits 3. Then a lock recording the edit is committed on HEAD's real
    tree as L, and L is replaced by a commit holding the edit. `check_committed` and the tracker's dry run now refuse
    ("HEAD does not hold the files … records"), and HEAD and the lock's commits are the real ones.
  - **`git replace --graft`.** It makes a re-lock commit, dated 2027-02-01, a root. `countable_after`, the lock
    commits and the declaration commit stay the real ones, and every check passes.
  - **A grafts file.** It refuses `check_committed`, `committed_src`, `verify_lock`, the preflight, the tracker's dry
    run, `countable_after`, `lock_commits` and `declaration_commit`, naming the file and the step. `not_committed`,
    `code_at_git_head` and `--write` pass. Removed, every check passes again.
  - **Variables pointing at another clone.** `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, `GIT_OBJECT_DIRECTORY` and
    `GIT_ALTERNATE_OBJECT_DIRECTORIES` point at another clone that commits an edit and its lock. While this checkout
    holds them uncommitted, git status with those variables shows nothing, yet every check judges this checkout and
    refuses. With this checkout clean, nothing changes. An index that does not exist, in `GIT_INDEX_FILE`, changes
    nothing either (round 8 saw every file staged as deleted there).
  - **A control.** The harness's `GIT_CONFIG_*` variables give the same outcomes as none. `_git_env` keeps them,
    drops every `GIT_REDIRECT` variable and sets `GIT_NO_REPLACE_OBJECTS=1`.
- **B.** `* ident`, `*.py ident` and `*.md ident` go in `.git/info/attributes` after an LF checkout, with the keyword
  in a locked .py file (cw_dev.py) and in CW.md. Every committed check and the tracker's dry run pass, and `--write`
  exits 0. CW.md checked out again under `*.md ident` is refused (`not_committed`, `check_committed`, `--write` exits
  3), naming the step. After the step, every check passes. Round 8's B tests pass, its refusals included. Its ident
  route builds the keyword at run time.
- **C.**
  - **Damaged-line cases.** Fifteen cases join round 8's damaged-line test. Each goes through the roll day's run, dry
    run and rerun, `positions()`, `cw_read.corrections`, the read's crash_repairs and `correct`, and refuses each call
    that reads its file, naming the file, the line and the field, and writing nothing. The cases are R8V-3's null
    signal_date, ticker and variant, and the tier list. Then one wrong-kind case and one missing-field case per file:
    - tickets: a missing sample;
    - fills: an exit_planned that is a number, and a missing date;
    - marks: a data_through of 2025-02-30, and a missing one;
    - exits: a null ticket_id, and a missing one;
    - divergences: a date that is a number, and a held_not_rebought row without its ticker;
    - crash_repairs: a session that is a number, and a pin_replaced record without sha256_new.
  - **A session file and the pin.** The cases are a session file whose slot index is a string, one whose slot has no
    index, and a pin with a close that is a string, recorded by every session file. Each refuses the run, dry run and
    rerun, `correct`, `stopped`, `session_records`, `load_pin`, `recorded_closes`, and the read's `harm_stop` and
    crash_repairs, naming the file and the field and writing nothing. The record as written passes them all.
  - **The read and the command line.** The read refuses before its start record on a null signal_date, a damaged
    session file and a damaged pin. No marker, run log or result is written. The tracker's command line prints the
    refusal and exits 3 on each. The records as written pass.
  - **Blank lines** are skipped alike by `read_rows` and `provisional_tail`.
- **D.** m01's cases, a list that contains itself twice, `shared(40)` and `shared(30)` each finish in well under a
  second. The values are asserted.
- **Changed tests.**
  - The hand-written rows of round 8's D and E tests lacked fields every writer writes (a fill's date and planned
    exit, a ticket's slot, sample and inputs). They now hold them, as rows the tracker writes do.
  - `test_vd5_2` made git fail with `GIT_DIR=/nonexistent`, which no git call sees any more. It now damages
    `.git/HEAD`, and shows that `GIT_DIR` changes nothing.
  - Round 8's F test listed a crash-repair record whose kind is a list, beside one without a session. Both fields are
    compared by the tracker, so such records are now damaged lines, which the test asserts. The listing is shown on
    records with a string kind and a session.
  - Two of round 8's damaged-line cases, a divergence and a crash-repair record whose kind is a list, passed in round
    8. They now refuse as damaged, naming the field.
  - Round 8's B filter test builds its keyword at run time, and `_relock` takes a commit date.

**The checks after the lock replacement (`99bc5d7`, 2026-12-04 05:13 UTC).** The fixes are `0163908`. `99bc5d7`
replaced the lock alone, over a clean tree. Against `34c00a2`'s lock, only the hashes of CW.md, cw_lock.py,
cw_paper.py, cw_read.py and the test changed (and the time the lock was made).
- **The lock holds.** `cw_lock.verify_lock()` (with `require_clean=True`, its default) passes on the clean tree. Its
  checks cover:
  - the committed lock;
  - the locked files on disk, which, with the static files and src/fearsignal, are HEAD's by content
    (`not_committed()` lists nothing), with no index entry flagged (`dirty()` and `flagged()` list nothing);
  - the modules loaded (the 6 locked modules and 35 fearsignal modules) and their bytecode caches
    (`stale_caches()` lists none);
  - src/fearsignal's content hash `d2194f1a…` and git tree `e448f965…`, both unchanged;
  - the static files (`config/frozen_v3.json` `c3804d1f…`, `config/trading_inputs.json` `448cefdb…`,
    `outputs/trading/long/CW/dev/events_CW1.csv` `22423e7f…`), all unchanged;
  - the environment (no difference).

  The tracker's `check_files()` passes (lock SHA-256 `27254af5…`). So does the live tracker's `check_committed()`:
  the lock on disk is HEAD's (`99bc5d7`), and HEAD holds every file the lock records. The locked hashes are
  cw_paper.py `74315187…`, cw_lock.py `87a5a255…`, cw_read.py `b522ff97…`, CW.md `63c2166c…` and the test
  `65ea5cf5…`. Those of cw.py `e81e1fc5…`, cw_dev.py `6ab0ea54…`, livecal.py `d3ae7820…` and
  `config/trading_long_cw.json` `cf78437c…` are unchanged.
- **The countable dates are unchanged.** With `--full-history`, the lock's commits on HEAD's history are
  `fcf9855`, `7e35c6f`, `c7b5c2a`, `59bddc3`, `ef139e8`, `12348f9`, the merge `22e4dfa`, `db0fd2b`, `c37af99`,
  `fe57176`, `d2b265f`, `20cf12f`, `34c00a2` and `99bc5d7`. `countable_after` is still the first lock commit's
  author time (`fcf9855`, 2026-12-03 00:04:18 UTC). The 21 cohorts run 2026-12-07..2028-08-09, and the sample runs
  2026-12-08..2028-11-08, 484 sessions. The declaration commit is `94be5b0`.
- **The rule is unchanged.** cw.py's SHA-256 is the dev result's `rule_code_sha256` (`e81e1fc5…`). cw.py,
  cw_dev.py, `config/trading_long_cw.json`, livecal.py and src/fearsignal are byte-identical to `be06ba4` and
  `3203621`.
- **Tests.**
  - `tests/test_long_cw.py`: 176 passed (18 min 16 s; round 8 had 166). Before the lock, on the final tree, 176
    passed too. The ten new tests take about 1.5 min. `check_rows` on the rehearsal's whole record (250 session
    files, 15,273 rows) takes 0.24 s, against 0.20 s for round 8's.
  - With the clock functions patched (`livecal.now_utc`, `cw_lock.utc_now`; a script outside the repository):
    176 passed at 2026-12-08T15:00Z (18 min 18 s) and 176 passed at 2028-11-09T00:00Z (19 min 22 s).
    `livecal.now_utc` was not called during either run. The patched `cw_lock.utc_now` was called 8 times in each,
    as in round 8.
  - `tests/test_trading_engine.py`, `tests/test_trading_pipeline.py` and `tests/test_live_*.py`: 115 passed
    (6 min 6 s). The one warning is gates.py's existing sqrt RuntimeWarning in a pipeline test. src/fearsignal is
    untouched.
- **The rehearsal ran on the locked tracker** (the command line, `--rehearse-dev 2025-01-02 2025-12-31`, written
  outside the repository, 76 s).
  - Its rows carry cw_paper.py `74315187…`, cw_lock.py `87a5a255…` and src/fearsignal `d2194f1a…`, the locked
    hashes. Its session files carry the lock's SHA-256 `27254af5…`.
  - They equal round 8's rehearsal row for row (ids, order and content) apart from the code hashes: 276 tickets, 194
    fills, 14,679 marks and 124 exits, and no divergence. No row has a new field.
  - All 87 CW1 and 37 CW2 events signalled in 2025 are there, each held H to the dev run's exit session. Their
    excess at 10 bps is within 1e-6 of the dev events'.
  - The 250 session files equal round 8's apart from the code and lock hashes, and carry no new field.
  - No crash repair, and the pin is byte-identical. There is no `crash_repairs.jsonl`, temporary or moved-aside
    file.
  - The read's way of writing its result (`json.dumps(protocol.jsonable(bounded(doc)), indent=1, default=str)`),
    applied to documents holding the rehearsal's rows, session files and pin (18 MB in one), gives the same bytes
    with round 8's `bounded` and this round's, which returns each document itself. The marker lines' path gives the
    same bytes on every session file, and `_listed` returns each of the 275,312 row values as itself. (The read
    itself cannot run on the rehearsal: its sample needs 2026 data.)
- **Continuity with production's record** (synthetic data; a script outside the repository, so no locked file
  changed). Each old tracker runs from `git archive` of its commit, in a child process. After each handover and at
  the end, every line, session file and pin passes this code's record checks (`check_rows`, `session_records`,
  `load_pin`), which change nothing.
  - **V1, as production may stand on 12-07.** `be06ba4` writes the first session (2024-12-02, 12-03's role: 15
    tickets), round 8 writes the next (2024-12-03, 12-04's role), and this code continues from the session after,
    through the first countable schedule day (2025-01-02, 12-07's role: 18 buy tickets, each "countable 1/…"), its
    fills the next session, and the sale and exit of the old cohort (2025-03-06/07). Nothing was refused or
    rewritten: each file an old tracker wrote is a prefix of its file now, and the pin and old session files are
    unchanged. An idle run writes nothing. The record equals one this code made from the start, apart from the code
    and lock hashes. `tracker_code` lists each version for its own sessions.
  - **V2, round 8's variant.** `be06ba4` writes the first session only. This code continues from the next, through
    the first countable schedule day and its fills, a ticket correction and a fills drop of the old tracker's rows,
    and the sale and exit of its cohort, with the same results. The read lists the drop as applied by the tracker
    and the ticket correction as not.

    2 passed (57 s). Each record grew to 65 sessions.
  - Cases H and K, in the suite, passed again on the locked code (2 passed, 52 s). In H, `be06ba4` starts the
    record (a first run killed after the pin's link, a pin replacement, two sessions), and this code continues
    it through the first countable day, a ticket correction, a fills drop and the cohort's exit. In K, round 4's
    tracker (`22e4dfa`) starts it.
- **No real record is refused** (C). This code's record checks (`check_rows`, `session_records`, `load_pin`; they
  only read, and no file changed) ran over 52 record directories, and all 52 pass every check:
  - this round's rehearsal, round 8's (twice, the fixer's and the verifier's), and the l20/l22 live-shaped records
    of round 8's crash review (`be06ba4` running on main, then the merge; 545 tickets and 26,057 marks each);
  - the k01 records (5) and the c13 records (30) of round 8's crash review, and the four records of its diff review
    (its simulated production clones and the s02 runs);
  - the continuity records of V1 and V2 (record and control, 4) and of cases H and K (4).

  Then over every record directory the earlier reviews left (432, from rounds 6, 7 and 8), with round 8's parser
  beside this one. No check raised a traceback, none passes that round 8's refused, and no file changed. 28
  directories that round 8's parser passed are now refused, each at a line no tracker version writes:
  - 21 rows that the reviewers' scripts wrote by hand with four or five fields: no code hashes, and no fill date,
    ticker or divergence date, which every writer writes (two of them also hold a kind or a session that is a list);
  - 7 tracker rows that the reviewers damaged on purpose: R8V-3's null signal_date and ticker, and an action, a
    status and a kind that are lists.

  The 30 other directories that do not pass were refused by round 8's parser as well (damaged on purpose, or a pin
  removed on purpose); 18 of them now name a more exact field. Every row that a tracker version wrote carries its
  code hashes (all 69,737 rows of round 8's rehearsal and the l20/l22 records do).
- **The git routes** (round 8's review script `v02_routes.py`, unchanged, on throwaway clones of `99bc5d7`: 35
  routes, each setting up a state, then running `cw_lock.py --write` and every check in a child process).
  - 30 routes give the outcomes of round 8's run, for `--write` and for every check. Among them are R7D-1's
    (`core.autocrlf=true` after an LF checkout, which passes) and V7-1's and R7D-2's smudge and clean filter pair in
    each of the four places attributes are read from (refused). The others are a clean filter alone, filters on
    src/fearsignal and on the dev events, `core.autocrlf=input`, `core.eol`, eol rules in each place, the committed
    eol rule with a re-lock, the fresh clones, the index flags, the racy edit, the staged and untracked files, the
    carried and detached edits, and the merge.
  - `ident_noop@info` ('*.py ident' after an LF checkout) now passes every check, and `--write` exits 0. Round 8's
    run refused it, on the literal keyword round 8 had put into cw_lock.py.
  - `ident_md@info` ('*.md ident', which round 8's review ran separately) now passes every check, and `--write`
    exits 0. CW.md holds the keyword, but the file on disk is its blob. Round 8's run refused it.
  - `wte_after_checkout@info` (a working-tree-encoding of UTF-16LE on cw_paper.py, set after an LF checkout) now
    passes every check, and `--write` exits 0. The file on disk is its blob, and `git status` shows nothing: git
    cannot read this cw_paper.py as UTF-16LE (it has an odd number of bytes), so it compares the bytes themselves.
    Round 8's cw_paper.py had an even number of bytes. git read it through the encoding and showed it modified, and
    round 8's run refused it at `--write`, `check_committed`, `not_committed`, `verify_lock`, the read's preflight
    and `code_at_git_head`. The same still happens to a locked file whose bytes git can read in that encoding.
    cw_read.py (67,076 bytes) under the same attribute passes `check_committed` and `not_committed`, because it is
    its blob. But `git status` shows it modified, so `dirty()` lists it and `verify_lock` refuses it as an
    uncommitted change, as do `--write` and the read's preflight, which run the same check. This is git's own
    status, as in rounds 6 to 8. It is added to the known limits, two items below.
  - `smudge_only@info` (V7-1's smudge filter without a clean filter, which writes an edit at checkout) is still
    refused by `--write`, `check_committed`, `not_committed`, `verify_lock`, the read's preflight and
    `code_at_git_head`, as in round 8. (`check_files` passes on the lock that the route then forces from the disk,
    also as in round 8.) In this run, `git status` showed the edit as soon as the route had set it up, so
    `verify_lock` and the read's preflight refuse it as an uncommitted change, not at the filter. In round 8's run,
    `git status` showed nothing. Reruns of this route here show it both ways, on `3203621` as on this commit, so the
    difference is git's own status of a freshly written file, not this code. When `git status` shows nothing,
    `verify_lock` and the preflight refuse at the filter, as in round 8's run.
  - `replace_ref` (an edit staged, and HEAD replaced by a commit holding it): `--write` now refuses (exit 3:
    cw_paper.py has an uncommitted change), where round 8's wrote a lock. The route then forces a lock and commits it
    with plain git. With the replacement in force, that commit takes its tree from the replacement, so it holds the
    edit for real (`git --no-replace-objects diff HEAD~1 HEAD` shows the three lines), and every check passes on it,
    as in round 8.
- **The replace-ref route** (the review's `v03_replace.py`, unchanged, on a throwaway clone of `99bc5d7`). An edit of
  cw_paper.py is staged, and HEAD is replaced (`git replace`) by a commit holding it. `cw_lock.py --write` now
  refuses (exit 3: cw_paper.py has an uncommitted change) and leaves the lock as it was. In round 8 it wrote a lock
  recording the edit. The script then commits HEAD's real tree with the lock, using plumbing, and replaces that
  commit by one holding the edit, so `git status` is clean. Every check now sees the real objects:
  - `check_files` refuses (cw_paper.py differs from the lock);
  - `verify_lock` and the read's preflight refuse (cw_paper.py modified);
  - `not_committed` lists cw_paper.py, and `code_at_git_head` reports the mismatch;
  - `check_committed` passes, because the lock and HEAD's real tree agree (the unedited file). The tracker runs
    both checks, so it refuses.

  The results are the same with `GIT_NO_REPLACE_OBJECTS=1` and in a fresh clone. In round 8, every check passed
  with the replacements in force.
- **An addition to the known limits above** (item 11, from the routes). **A working-tree-encoding attribute set on a
  locked file after its checkout**, when git can read the file's bytes in that encoding. `git status` then shows the
  file modified, although it is its blob. So `verify_lock`, which the read runs, and `cw_lock.py --write` refuse it as
  an uncommitted change. The tracker's run checks the committed code with `check_committed`, which judges by content
  and passes here. The step: remove the attribute where it is set (`git check-attr -a -- <file>` shows what
  applies). Production sets no attribute (below).
- **Bounded work** (round 8's review script `m01_bounded_dag.py`, unchanged; each case runs in a child process with
  a 20-second limit, and `shared(n)` nests a pair of references to one list n times). The three cases that ran past
  the limit on round 8's code now return at once: `bounded` of a list holding itself twice gives a list,
  `bounded(shared(40))` gives a value, and `nests_deeper(shared(30))` gives False (30 levels, under the bound of
  32). The other three give round 8's results: `nests_deeper` of a list holding itself is True, `bounded` of it is a
  list, and `correction_problems` refuses `shared(30)` as holding more than 10,000 values. The six child processes
  took 7 s together, mostly their start-up.
- **The calendar-table extension, proved on a copy** (a clone of `99bc5d7`, outside the repository; its commits
  are the copy's own):
  - The test module's `_extend_tables` wrote 2029's rows, by NYSE's standing rules, into the copy's tables: ten
    closures (2029-01-01, 01-15, 02-19, 03-30, 05-28, 06-19, 07-04, 09-03, 11-22, 12-25) and three early closes
    (07-03, 11-23, 12-24). `cw_lock.table_changes` against the lock found the tables alone changed.
  - The table edit was committed alone. `cw_lock.py --write` then ran on the clean tree, and the lock was committed
    alone.
  - `check_committed`, `check_files` and `verify_lock` passed on the copy's new lock. src/fearsignal's hash became
    `bb0e00e0…`, as in rounds 6 to 8. The coverage moved to 2029-12-31 (`cw_paper.COVER_END` and livecal's
    half-day cover). The countable start (`fcf9855`), the 21 cohorts and the 484-session sample were unchanged.
  - `tests/test_long_cw.py` on the copy: 176 passed (20 min 12 s). Then the same checks passed again on the copy,
    with the same results, and its `git status` showed no change.
- **After all of the above**, the checks of the first three items passed again on this checkout, with the same
  results (after the copy's proof and again after the routes), and `git status` showed no change (ignored files
  only).
- **Production, read only** (git queries with `--no-optional-locks`; nothing run or written there). Production's
  HEAD is now `b38f677`, the merge of rounds 6 to 8 (`3203621`) onto main. It has no replace refs (`refs/replace`
  is empty), no `info/grafts` and no `shallow` file, no `.git/info/attributes` (only `exclude`) and no tracked
  `.gitattributes`; `git check-attr -a` on the tracked files under research/trading/long, config, livecal.py,
  src/fearsignal, the test and the dev outputs printed nothing. The system git config defines only `filter.lfs`,
  which no attribute names. So A and B change nothing that production's checks compute. Production's record
  (`outputs/trading/long/CW/paper/`) was not read: every shape that `be06ba4`'s and round 8's trackers write passes
  (V1, V2, H, K and the l20/l22 records above).
- **What was not run.** No live run, no 2026 data, and no read on real data. `data/raw/holdout.parquet` is absent
  from this checkout and from the copy.

## 2026-12-04: tenth review's findings, kept as known limits (no code change; not an amendment)

The ninth review's fixes (round 9: `0163908`, the lock `99bc5d7`, the log `8c0624f`) are merged onto main as
`3300a0f`. The tenth review checked them with three independent lenses: the fixes and the routes they close, crashes
and damaged input, and the diff against round 8. It confirmed one finding, claimed as medium, which a skeptic
reproduced and judged low, and reported eight minor ones, two of them the same issue. One more (item 20) was found
while this entry was checked. Round 9 was planned as the last round of fixes before the first countable schedule day,
and no further round is made, so none of these is fixed in the locked code. A lock replacement would still be free
until 2026-12-07 09:30 New York (CW.md 6.1, and item 1 of CW.md's record after the first review, of `7e35c6f`). From
that open on, fixing one changes a locked file, even when only a docstring changes, and is not an operational re-lock:
it is then an amendment under section 9, made before the read, logged here with its reason, and stating whether it
restarts the countable cohorts (it does when it alters a countable cohort's event set or any read statistic). Each
item below gives the fix to make, if one is ever made (the review's where it proposed one, with what the checks of
this entry added), and each but item 16, a docstring, gives the operator's step (item 12's is the review's, with what
the checks of this entry added; the others were written for this entry). Items 12, 14, 15, 18, 19 and 20 are also in
round 8's code; items 13, 16 and 17 come from round 9's changes.

**Production's record, read with round 9's readers** (read only, at `8c0624f` before the merge and at `3300a0f` after
it; for the record as it stands, this settles known limit 10). The paper directory holds the pin and the 12-03 session
file, which records `be06ba4` as its git HEAD: a practice session, Tier 0, not a schedule day. `check_rows` passes,
and `session_damage` and `pin_damage` find nothing. `load_pin` gives 733 sessions by 134 tickers, 2024-01-02 to
2026-12-02, with the SHA-256 the session file records (`d9f63e7e…`). There are no tickets, no positions and no stop,
and no file changed. The pin's first, last and n_sessions are a date, a date and an integer, so item 12 does not apply
to it.

**Additions to the known limits above** (items 12 to 20: 12 to 19 from the tenth review, 20 found while this entry was
checked; item 13 is a refusal and item 16 a docstring, kept here so that the list stays in one place).

12. **The pin's first, last and n_sessions are copied into every session file without a check** (R9X-1, low; the same
    in `be06ba4` and round 8; a case of known limit 2). `pin_damage` checks only the pin's dates, tickers and closes.
    Suppose a pin is edited by hand to hold NaN or an infinity in one of these three fields (`1e999`, a valid JSON
    number, reads as one), or, in Python 3.13, a value nested exactly 9,997 levels deep (shallower nests are written;
    deeper ones are refused as not a complete pin), and the first session file's pin SHA-256 is edited to match. Every
    check before a run passes, and so does the dry run, except that from the command line, for a nest of 9,995 to
    9,997 levels, it stops with a `RecursionError` when it prints its result, after writing nothing. The run then
    appends the session's rows and stops with a traceback (`ValueError`, or `RecursionError`) when it writes the
    session file. (From the command line, a nest of 9,996 levels, which the run writes, stops it the same way when it
    prints.) Every rerun cuts those provisional rows, records the cut (a crash_repairs record, with the cut bytes
    saved, for each file that holds them), writes the rows again and stops again. The rows carry the run's clock, read
    once when it starts, to the second, so a rerun's cut adds a record unless the two runs before it started in the
    same second (its cut bytes are then ones already recorded). No row is wrong and no ticket is issued. No tracker
    version writes such a value: first and last are a date or null, and n_sessions an integer. The step: restore the
    pin and the first session file from copies, then rerun. The cuts stay recorded, and the read lists them. A session
    file the run wrote while the edit was in place (a nest of 9,996 levels or fewer; at 9,996, a file of about 100 MB)
    keeps the edited field and the edited SHA-256: session files are written once, and nothing compares a later
    session file's pin with the pin (known limit 1), so log its date here. The fix, if one is ever made: `_pin_info`
    copies the three fields through `bounded(..., finite=True)`, as the session file's crash-repair records are copied
    (the review tested this on synthetic records: for a pin the tracker wrote, `bounded` returns the same object, so
    the session files stay byte for byte the same). Or `pin_damage` checks first and last as a day or null, and
    n_sessions as an integer.
13. **A record begun by a tracker before round 2 is refused as damaged** (R9V-C1, and two more fields found while this
    entry was checked; round 9's field rules). Round 9 requires every buy and roll ticket's slot, every fill's
    `exit_planned` and every `held_not_rebought` divergence's `signal_date`. The trackers before round 2 (`686755e`,
    `f3a1b76` and `f268e95`) wrote no slot, `686755e` and `f3a1b76` wrote no `exit_planned`, and `f268e95` wrote no
    `signal_date` on that divergence (`f268e95` added `exit_planned`, and `937e2d2` the slot and the `signal_date`).
    So a record one of them began is refused ("field slot is missing", since tickets.jsonl is read first).
    `ticket_slot`'s docstring still describes a ticket without a slot, and round 9's readers still take a fill without
    `exit_planned` and that divergence without `signal_date`. (`slots_done`'s "record without a slot field" is a
    session file, which still need not hold one.) Production's record is not affected: its session file records
    `be06ba4`, it holds no ticket yet, and from the first countable schedule day this tracker writes all three fields.
    Records begun before round 2 exist only as rehearsals made during the reviews. The step: open one with the code
    that wrote it. The fix, if one is ever made: declare the three fields not required (the slot an integer or null on
    buy and roll tickets, as round 8 read it; `ticket_slot` already handles a missing slot). The tracker's readers
    then take such a record, but the read still refuses it, as one with no pinned closes: the trackers before round 2
    wrote no pin (`937e2d2` added it). The review's fix covers the slot only, which still leaves a record begun by
    `686755e` or `f3a1b76` refused at fills.jsonl, and one begun by `f268e95` at its first `held_not_rebought` row. Or
    keep them required and correct `ticket_slot`'s docstring and the texts listed under the corrections below.
14. **Files inside `.git` that point git at another repository or work tree** (R9V-A1; the same in round 8). Round 9
    (its A) keeps the variables that redirect git out of git's environment, turns replace refs off and refuses a
    grafts file, but it does not look at these files:
    - A gitfile in place of the `.git` directory, naming another repository. With a matching lock there, every check
      passes on code this checkout's own commits do not hold: the tracker's checks, the read's and `--write`.
    - A `commondir` file naming another repository. git then takes HEAD, the refs and the objects from there, but
      keeps this checkout's own index. The tracker's checks (`check_files`, `check_committed`) pass on its code.
      `verify_lock`, the read and `--write` refuse only while the index still holds this checkout's files, since
      `git status` then lists the files that differ (in the review's case, the lock and the edited file). After a
      `git reset`, or once the edit and the lock are committed with the `commondir` file in place (the commit goes to
      the other repository), every check passes, `--write` included, as with a gitfile.
    - `core.worktree` naming a clean copy. An uncommitted edit of a file that is not locked then passes the clean-tree
      check (`verify_lock(require_clean=True)`, which the read's preflight runs; `--write` never checks such a file).

    Production's `.git` is a directory, with no `commondir` file and no `core.worktree`. The step, in a plain clone
    that runs the tracker, as production is:
    `git rev-parse --path-format=absolute --show-toplevel --absolute-git-dir --git-common-dir` prints the checkout,
    its `.git` and that `.git` again, and `git config --get core.worktree` prints nothing. Otherwise restore `.git` as
    a directory, remove `commondir` and unset `core.worktree`, then rerun. Once `.git` is restored, `git status` lists
    here what the other repository's commits added, changed or deleted: commits made through a gitfile or a
    `commondir` file (they went there) and, in the review's cases, that repository's own commits, whose files this
    checkout holds copies of. (After removing a `commondir` file, run `git read-tree HEAD` first, before `git status`:
    until then the index can name blobs that only the other repository holds, and when it does, the next commit fails;
    `git status` and `git reset` can fail too, "unable to read", once such a file has changed since.) Commit those
    changes here, except a file the lock covers (a locked file, a CONFIG_LOCKED file or a file under `src/fearsignal`)
    or the lock itself: committed here, an edit and its lock pass every check, `--write` included, which is where the
    refusals' first option (commit the lock alone, then the files) leads. For each such file, keep a copy, restore
    HEAD's (`rm` the file, then `git checkout HEAD --` it; for `src/fearsignal`, `rm -r src/fearsignal`, then
    `git checkout HEAD -- src/fearsignal`), and log here what the other repository's commits changed. A session run
    through either recorded the other repository's commit as its git HEAD (`code.git_head` in its session file). When
    this repository does not hold that commit (`git cat-file -e` on it fails), the read's `code_at_git_head` checks
    the code of none of the sessions that recorded it, and lists the commit under `heads_not_found` once, with the
    first of them (a report, not a refusal). The read runs only after the sample ends, so log here now, from the
    session files, the dates of all the sessions run through either. (After a `commondir` file, `git fsck` also
    reports invalid reflog entries for HEAD;
    `git reflog expire --stale-fix --expire=never --expire-unreachable=never --all` removes them and keeps the other
    entries.) A linked work tree (from `git worktree add`) and a clone made with `--separate-git-dir` print other
    paths by design, and round 9 accepts both; the step is not for them. The fix, if one is ever made (the review's):
    a check run by `check_not_shallow` (so by every history walk), `check_files`, `check_committed` and `verify_lock`.
    It refuses unless git's top level is the repository root; its git directory is the root's `.git`, a linked work
    tree's entry whose `gitdir` file names the root's `.git`, or a separate git directory whose `core.worktree` is the
    root; no `commondir` file sits in a git directory that is not a linked work tree's entry; and no `core.worktree`
    names another directory. A check of the top level and the git directory alone misses a `commondir` file. As
    written, the check would refuse a clone made with `--separate-git-dir`, which the review's own tests require to
    pass: git 2.43 sets no `core.worktree` in its git directory.
15. **git settings that hide an uncommitted edit from the clean-tree check** (R9V-A2, and one found while this entry
    was checked; the same in round 8). The clean-tree check over `CLEAN_PATHS` (`dirty()` in
    `verify_lock(require_clean=True)`, which the read's preflight runs) relies on `git status`, which trusts its index
    for a file it takes to be unchanged:
    - A `core.fsmonitor` hook, set in the repository's config or passed in the `GIT_CONFIG_*` variables the checks
      keep (round 9, A), that reports no changed path. `git status` then trusts the index for every file an earlier
      `git status` with the hook found unchanged, and so skips one edited since.
    - This machine's global git config (`~/.gitconfig`, which the checks read) sets `core.checkStat=minimal` and
      `core.trustctime=false`. With these, `git status` misses an edit that keeps the file's size and has its
      modification time put back (as `cp -p` or `touch -r` would do), and `git reset --hard` does not restore such a
      file either.

    In both cases `verify_lock(require_clean=True)` passed with an uncommitted edit of a declarations file, which is
    under `CLEAN_PATHS` but not locked; with the second, the read's preflight passed too. The tracker runs no
    clean-tree check, and a locked file is still judged by its content. Production sets no `core.fsmonitor`, and the
    harness's three `GIT_CONFIG_*` keys are `credential.interactive` and two `insteadOf` entries. The step, before the
    read, at the checkout's top level (the paths are relative: from a subdirectory the command lists nothing, even
    with a hidden edit): this lists nothing (it listed nothing on production at `c50dc2c`; the paths are
    `CLEAN_PATHS`):
    ```
    git -c core.fsmonitor=false -c core.checkStat=default -c core.trustctime=true status --porcelain \
        --untracked-files=all -- research/trading/long config src/fearsignal tests/test_long_cw.py \
        research/live/livecal.py outputs/trading/long/CW/dev/events_CW1.csv
    ```
    If it lists a file, keep a copy of it, restore HEAD's file as the refusals say (`rm` the file, then
    `git checkout HEAD --` it; `git checkout` or `git reset --hard` alone can leave the edit, since git takes the file
    to be unchanged), and remove a `core.fsmonitor` hook if one is set. An edit that is wanted is then made again and
    committed. The fix, if one is ever made: run every git call with those three settings, which override the
    repository's config, the global config and the `GIT_CONFIG_*` variables (the review's fix sets
    `core.fsmonitor=false` only).
16. **`bounded`'s docstring on values with shared parts** (R9V-D1; round 9's docstring). The docstring is
    inconsistent. Its first sentence says a value is returned as it is when nothing in it is too deep or not finite. A
    later one says a value that is not a tree is rebuilt with each shared part written once; it also counts the read's
    result as a tree, and says that no caller passes a value that is not one. The code returns any value as it is when
    nothing in it is too deep, a value with shared parts included. The read's result is such a value: it shares its
    decision, coverage and tracker code (item 17). Every read whose result holds nothing nested past 100 levels
    reaches this early return, as in round 8, and its output is as round 8 wrote it: json.dumps writes each shared
    part in full, as it would write a tree holding copies. Only a value whose parts are shared many times over (the
    suite's `shared(40)`) would never finish writing, and no caller passes one. The review's one-line fix (`and tree`
    in the early return) must not be made alone. Every read's result would then be rebuilt and written with one
    occurrence each of its decision, coverage and tracker code as JSON text (item 17), and round 9's locked test,
    which asserts that `bounded(shared(40))` is `shared(40)`, would fail. The fix, if one is ever made: correct the
    docstring to say what the code does. Or make the read's result a tree (item 17), then add `and tree` and change
    that test.
17. **A deeply nested hand edit turns three fields of the read's result into JSON text** (R9X-3 and R9D-1, from two
    lenses; round 9's `bounded`). The read's result holds its decision twice (`decision` and `consequence`), and its
    coverage and tracker code twice (at the top and in `start`). When something in the result nests past the bound of
    100 levels, `bounded` rebuilds it. Round 9 then writes one occurrence of each shared part as its JSON text (the
    one its walk, which takes keys from last to first, meets second), where round 8 wrote both in full. `decision`,
    `coverage` and `start.tracker_code` are then strings; `consequence`, which the tracker reads, `start.coverage` and
    the top-level `tracker_code` stay objects. Nothing is lost, since the other occurrence of each stays whole (the
    string is the part's JSON text, cut to 4,000 characters), and no run stops; a reader of `decision` would have to
    parse it. A hand edit gets there through a field the readers copy but do not check: crash_repairs.jsonl's `file`,
    `offset`, `bytes`, `moved_to` or `replaces_torn_record`, or its `sha256_new` on a record that is not a pin
    replacement; a session file's `lock_sha256` or `code_sha256` values, which `tracker_code` copies; or the pin's
    first, last or n_sessions (with the first session file's pin SHA-256 edited to match). The step: undo the edit,
    changing nothing else (for the pin, restore the pin and the first session file, as in item 12; the session files
    written in between keep the edited fields and SHA-256, which the read's result does not include and nothing
    checks, so log their dates here). A copy of crash_repairs.jsonl taken before a later run would drop that run's
    records, and nothing would notice. A read already written needs no rerun. If a clean result is wanted, rerun the
    read with `--rerun-reason` before the next session's close: the tracker takes the latest read's consequence and
    completion time, so a later rerun moves the time from which Tier 1 applies. The fix, if one is ever made: build
    the read's result as a tree, with a separate copy of the decision, the coverage and the tracker code, and lists,
    not tuples, for empty sequences (Python keeps one empty tuple, so a value holding it twice counts as shared); item
    16's fix is then safe. Or write a later occurrence again in full when it holds at most 10,000 values.
18. **A ticket's slot is checked for its kind, not its range** (R9X-2; round 8 did not check its range either; a case
    of known limit 2). A slot edited by hand to a negative number, or to one past the NYSE tables, passes
    `check_rows`. With the current tables (1,255 sessions, 2024-01-02 to 2028-12-29), for a CW1 position, and for a
    CW2 one with the bounds in brackets:
    - A slot of -63 or lower (CW2: -66) stops the dry run and the run with a traceback (`IndexError`) before anything
      is written.
    - A slot from -62 (CW2: -65) to -1 moves the exit to another session: from -1 to -3 (CW2: -1 to -6), to one at the
      start of the tables (2024); from -4 (CW2: -7) down, to one counted back from their end. If that session has
      passed, as with slot -1, the position is sold at the next open, with a `calendar_correction` divergence. If it
      is a later one, the position is sold then, which can be before its real exit or years after it, with an
      `exit_moved` divergence.
    - A slot past the tables (10^30) means the position is never sold.

    In the last two cases the run also writes a `selection_revised` divergence for the ticket's real slot, whose note
    blames revised past bars or rule inputs, and the dry run lists it. A `calendar_correction` written this way names
    a calendar change that did not happen, and an `exit_moved` one a closure that did not happen. So any of the three
    with no revision, calendar change or closure behind it is a sign to check tickets.jsonl against its committed
    history. No writer writes such a slot, and `correct` refuses to change one. The step: keep a copy of
    tickets.jsonl, then put that ticket's slot back to the value the tracker wrote (the file's committed history holds
    it), changing nothing else and keeping every later row. Then log here the sale, or the sale missed, and the
    divergences written since the edit, with their cause. The runs after the put-back can write more: the exit of a
    position already sold, or, for a missed sale, a sale at the next open and its exit, with `calendar_correction`
    divergences. There is no second sale, and `check_rows` and the dry run pass. Do not restore tickets.jsonl from a
    copy when a run has been made since the copy was taken: that deletes the tickets written since. A position whose
    buy or roll ticket is deleted leaves the book (its fill cites a ticket that does not exist): it is never marked,
    sold or exited. The next run writes a `selection_revised` divergence for each of those names that the rule still
    selects, blaming revised bars or rule inputs, and `check_rows` and the dry run pass (consistency across rows is
    not checked, known limit 1). The fix, if one is ever made (the review's): a slot form for the tickets' slot and
    the session files' slot indexes, and `0 <= j < len(self.cal)` in `Plan.exit_open`, as `slot_day` has. The review
    bounds the form by a static number such as 10,000, or by `len(plan.cal) // cw.STEP` (59 today) where a plan is at
    hand. Either bound lets through a slot whose exit is past the tables (today CW1 slots 57 to 59 and CW2 slots 54 to
    59), unsold until the tables reach it. Only the slots whose schedule day is past the tables are kept out by the
    plan's bound; a static bound lets them through too, unsold until the tables reach their exit (one more year of
    tables reaches slot 60's; a slot near 10,000 is never sold).
19. **A malformed declarations file stops the tracker with a traceback** (R9X-4; the same in `be06ba4` and round 8).
    This happens when `config/trading_long_cw_exits.json` or `config/trading_long_cw_splits.json` has a trailing
    comma, is empty, is not a JSON object, or holds a number or null where a list belongs. The tracker's dry run and
    run then stop with a `JSONDecodeError`, `AttributeError` or `TypeError` traceback, before anything is written. The
    read refuses instead, as declared: an uncommitted file as an uncommitted change, a committed one as "… malformed
    in commit …". The step, for an uncommitted file: correct it, then rerun. As the fourth review's entry says, run
    the tracker's dry run after appending an entry and before committing it. A malformed revision, once committed,
    stays in the history: the tracker and the read refuse ("… malformed in commit …") even after a corrected commit,
    since every revision on the file's history as `git log -- <file>` walks it is checked (item 20). Then the fourth
    review's rule for a committed declaration applies: the tracker refuses until the question is settled as an
    amendment, logged here. Logging alone does not end the refusal. Short of rewriting the history that holds the
    record, it ends with a change to the checking code, or with a merge that takes the malformed commit off that walk
    (item 20), which is not a step to take: it takes the revisions it drops out of the append-only check too. The fix,
    if one is ever made: one parse helper for the declarations files that refuses, naming the step, in place of the
    traceback.
20. **The declarations files' history checks walk git's simplified history** (found while this entry was checked; the
    same in `be06ba4` and round 8). `_history_revisions`, the walk behind the malformed check and `check_history`'s
    append-only check (the tracker's, and the read's `check_exits_history` and `check_splits_history`), runs
    `git log --reverse --format=%H -- <file>` without `--full-history`, unlike `commits_touching` (round 5, K). At a
    merge whose file equals a parent's, git follows only that parent (the first such, when it equals both), so neither
    check sees a revision made on the other side, and an entry declared there and dropped by the merge escapes the
    append-only check. In synthetic repositories, both checks passed after a merge into main that dropped an exit
    declared on main (the merge took the other line's file), and after one that dropped an exit declared on the other
    line. On production the two walks see the same revisions today: without merges, both list `f268e95`, `937e2d2` and
    `c27732a` for the exits file and `a78c6bb` and `c27732a` for the splits file, and `--full-history` adds only the
    merge `22e4dfa` (round 4's), which holds its second parent's file. The read's `prior_reads` walks
    `git log --all -- <its output directory>/` the same way: a read committed on a line whose commits a merge dropped,
    with that branch deleted, is not found there (the marker, in data/raw, stays only in the checkout that ran it).

    The step, after a merge that reaches main (the daily routine makes none), is run at the checkout's top level (the
    paths are relative, as in item 15: from a subdirectory each command below lists nothing, so the step passes
    whatever the history holds). First, `git config --type=bool --get log.follow` prints nothing or false (it prints
    nothing on production). Set to true, in any git config file or in the `GIT_CONFIG_*` variables the checks keep, it
    makes git log on one file list no merge, in the checks' walk and in both lists below: the two lists then agree
    whatever the history holds (`22e4dfa` drops out of the second), and an entry declared in a merge and dropped by a
    later merge passes both checks and the step. If it prints true, unset it in each place
    `git config --show-origin --get-all log.follow` lists (`command line`: in the `GIT_CONFIG_*` variables), then run
    the first command again, and go on once it prints nothing or false. For each declarations file,
    `git --no-replace-objects log --format=%H -- <file>` (the commits both checks walk: they turn replace refs off,
    and with a replace ref plain `git log` can miss a merge that dropped an entry) and
    `git --no-replace-objects log --full-history --format=%H -- <file>` list the same commits, apart from `22e4dfa`,
    which only the second lists (its file is `c27732a`'s), and the commits logged here under this step. Merges stay in
    both lists, since a merge can change the file itself (an entry added, or conflict markers committed, while it is
    made). If the second lists any other commit, neither check walked it: check by hand that each is well formed and
    that every entry it holds is still in the file, unchanged, and log the commits here with what was found. An entry
    missing or changed is a committed declaration removed or rewritten: it is settled as an amendment, logged here,
    before the next run. Both files are regular files (mode 100644 in `git ls-tree HEAD config/`), as the step
    assumes; check that they still are. For a committed symlink, both checks walk its target's history, not the
    file's: an entry the swap drops passes both checks, and the two lists can agree. If either file is not 100644,
    check by hand that every entry it held before the swap is in its target, unchanged, and log the swap's commit here
    with what was found; an entry missing or changed is settled as an amendment, as above. A commit that puts a
    regular file back leaves the link's commit on the file's history, and both checks then refuse it as malformed, as
    in item 19.

    Before the read, at the top level too,
    `git --no-replace-objects log --all --full-history --no-follow --format=%H -- outputs/trading/long/CW/prospective/`
    lists nothing unless an earlier read is logged here (it lists nothing today); `--no-follow` keeps merges in the
    list when `log.follow` is set. A commit it lists that no logged read explains is a trace of an earlier read, even
    when the read finds none: log it here, and run the read only with `--rerun-reason`, naming that commit (CW.md
    6.3).

    Change each declarations file on one line at a time. Suppose two lines both change one and a merge keeps both
    changes. The walk takes the two lines' revisions in commit-date order and compares each with the one before it,
    here the other line's, so the append-only check refuses, falsely, in the tracker and the read ("… rewrote or
    removed earlier …"): always when both lines appended an entry, and, when one line changed only the rule text (as
    round 4's `c27732a` did on its line), whenever that commit is dated after the other line's append. The malformed
    check passes, and the step's two lists are the same. Neither the retraction the refusal names nor a later append
    ends it: as for a malformed commit (item 19), short of rewriting the history, it ends only with a change to the
    checking code or with a merge that takes a line off the walk, which is not a step to take. The fix, if one is ever
    made: pass `--full-history` and `--no-follow` to both walks, and `--topo-order` to the declarations'
    (`commits_touching` passes `--full-history --topo-order`; on production's history the append-only check then still
    passes, walking `22e4dfa` too). Two lines that both append still refuse, whatever their commit dates, and so does
    a merge whose first parent's line appended while its second parent's line changed only the rule text (`c27732a`'s
    line is `22e4dfa`'s second parent), since `--topo-order --reverse` walks the first parent's line before the
    second's; the other way round, it passes, whatever the dates. Or check each commit against each of its parents: a
    commit extends its parent's lists, and a merge keeps every entry of each parent, unchanged and in order (replayed,
    this refused both drops above, passed two lines merged with both changes kept, and passed production's history; it
    walks commits, not a path, so `log.follow` does not change it). Refusing whenever the step's two lists differ is
    not a fix: they differ today (`22e4dfa`), and for good, the step done or not, since without `--full-history` git
    lists no merge whose file equals a parent's; a commit cherry-picked onto the other line is enough to make them
    differ.

**Corrections of earlier text** (appended here; the old text stands).
- **This log, round 8's entry A** ("Session files": "A session file copies its session's crash-repair records"), **and
  the round-8 bullet of `cw_paper.py`'s module docstring** ("a hand-written record can no longer stop the session
  file's write after the session's rows were appended") treat the crash-repair records as the record content a session
  file copies. A session file also copies the pin's first, last and n_sessions, unguarded (item 12).
- **This log, round 8's entry A**, says of the read: "The pin reaches it as its hash". The pin also reaches the read's
  result as its first, last and n_sessions, in `start.pinned_closes` (item 17). CW.md's record after the eighth
  review, item 2 ("The read's result cannot be stopped by record content"), still holds: content past 100 levels is
  written as JSON text. But round 9 then also writes `decision`, `coverage` and `start.tracker_code` as text (item
  17). `cw_read.py`'s module docstring on round 8 ("a subtree nested cw_paper.GUARD_NEST levels down (record content
  written by hand) is written as its JSON text") and CW.md's record after the ninth review, item 4 ("For anything read
  from JSON, their answer is unchanged"), leave this out too: for the read's result, round 9 writes what round 8 did
  only while the guard does not act.
- **This log, round 9's entry: its bullet on R8V-1 of the diff lens ("every value passed is parsed JSON or the read's
  own output, both trees"), D ("no caller passes one"), E ("Every value that reaches them is parsed JSON or the read's
  own output, both trees"), and `bounded`'s docstring** ("A tree (parsed JSON, and the read's result)", "which no
  caller passes"). The read's result is not a tree: it shares its decision, coverage and tracker code. When nothing in
  it nests past 100 levels, no output changed because of this (item 16); when something does, round 9 writes three of
  its fields as JSON text (item 17).
- **This log, round 9's entry ("no reader requires a field that a tracker version does not write"), its C ("A field
  that every version writes must be present") and its known limit 10 ("Every shape that every tracker version writes
  passes"); the round-9 bullet of `cw_paper.py`'s module docstring; and CW.md's record after the ninth review, item
  3** ("present where every version writes it"; "Every row, session file and pin each tracker version writes passes").
  These hold for the trackers from round 2 (`937e2d2`) on. The trackers before it wrote no slot, `686755e` and
  `f3a1b76` wrote fills without `exit_planned`, and `f268e95` wrote `held_not_rebought` divergences without
  `signal_date` (item 13).
- **This log, round 9's known limit 6; CW.md's record after the ninth review, item 1; and in `cw_lock.py`, the module
  docstring, `_git_run`'s docstring and the comment on the process's environment** say that git reads this checkout's
  own repository. A gitfile, a `commondir` file or `core.worktree` points it elsewhere (item 14). That record's "git's
  configuration variables, the harness's included, are kept and change nothing" does not hold for a `core.fsmonitor`
  passed in them, and the global config the checks read can hide an edit too (item 15); nor for a `log.follow` passed
  in them, which changes the history the checks walk (item 20).
- **CW.md 6.3** says the read refuses "with an uncommitted change under `research/trading/long` or `config`", and
  **`cw_read.py`'s module docstring** "with any uncommitted change under research/trading/long, config,
  src/fearsignal, research/live/livecal.py or the test"; `verify_lock`'s docstring and `cw_lock.py`'s module docstring
  say the same of `verify_lock` ("the tree clean"). By the routes of items 14 (`core.worktree`) and 15, the read's
  clean-tree check passes with an uncommitted edit of a file there that is not locked; it was shown with a
  declarations file.
- **`cw_paper.py`'s module docstring** says that on the live path "the git history of both files, the working copy
  included, is checked append-only before anything is read". The tracker first parses both files (`load_exits`,
  `load_splits`) and checks the read's results and the record's rows (`reads`, `check_rows`), and only then the
  history, so a malformed working copy stops it with a traceback (item 19).
- **This log: the second review's entry D** ("checks both lists append-only over the file's committed revisions"), the
  third review's F ("The file's history (both lists, the working copy included on the live path) is checked
  append-only by the tracker and the read"), and the fourth review's D ("Both lists are still append-only
  (`check_history`, …)") and its step on declarations ("the history check refuses an edit"). **`cw_paper.py`**: the
  module docstring ("the git history of both files"), and the docstrings of `check_history` ("Every committed revision
  of a declarations file … extends the one before it") and `run` ("the declarations' history is checked append-only").
  **`cw_read.py`**: the module docstring (both lists of each declarations file "only ever grew"; a trace of an earlier
  read includes "a commit touching the prospective directory"), and the docstrings of `check_exits_history` ("Every
  committed revision of the exits file extends the one before it"), `check_splits_history` ("The same") and
  `prior_reads` ("commits touching its directory"). **The declarations files' own texts**: the exits file's rule
  ("check both lists over the file's git history") and the splits file's "what" ("The tracker and the read check the
  file's history"). **CW.md 6.3** (the read refuses "if a trace of an earlier read exists (its outputs, or the
  git-ignored marker …)") and **`config/trading_long_cw.json`** (`prospective.read.refuses`: "a trace of an earlier
  read (outputs or marker) unless --rerun-reason"). The revisions checked, and the commits looked for, are those on
  git's simplified history, which can leave out a merged line's (item 20): an entry such a merge drops is not refused,
  and a read committed on such a line, its branch deleted, is not found unless its marker is in this checkout (item
  20's step lists its commit).
- **CW.md** is locked, so it gets no record for this review, and its records stand as written; the corrections above
  say where the read falls short of its 6.3, and qualify its record after the eighth review (item 2) and its record
  after the ninth review (items 1, 3 and 4). Appending a record would replace the lock: free before 2026-12-07 09:30
  New York, an amendment after.

**What the review did not cover.**
- Kills inside the read and inside `cw_lock.py --write` were not injected. The read was last killed by the sixth
  review (of `be06ba4`), and no review killed `--write`. The suite's tests of a read killed while it writes its result
  pass.
- The crash lens's two fuzzes ran with one seed each (f03: 21; r04: 7, 40 cases).
- The crash lens's live-shaped runs used only the writers of `be06ba4`, round 8 and round 9. The fixes lens also
  continued records written by `b89abc3` and `3df9df0` with round 9's run().
- The fixes lens's continuations with round 9's run() held no splits, divergences, crash repairs or restored schedule
  days; such records were only read. The crash lens's live-shaped runs, like the suite's case H, continued a `be06ba4`
  record holding a pin replacement. The fixes lens's field fuzz began from a record with no divergence rows, no
  crash_repairs records and no fill that was not entered.
- The ranges of integer fields other than the slot (tier, shares) were only spot-checked.
- The declarations files were probed in process (`load_exits`, `load_splits`), not through the CLI.
- The fixes lens made no live-shaped CLI run of cw_paper.py or cw_read.py against a synthetic data/raw.
- R9V-A2 was run through `verify_lock` only. Of the other settings git reads after setup, `core.checkStat` and
  `core.trustctime` were tried while this entry was checked (item 15); `core.untrackedCache` was not tried.
- Concurrent runs contending for the run lock were not retested.
- No read was compared end to end, byte for byte, between rounds 8 and 9. The review compared the read's parts, and
  the fix's own tests compared its writing path on the rehearsal's record (byte-identical).
- Only git 2.43.0 was tried, on one platform and filesystem. The crash lens tried no line-ending conversion; the fixes
  lens rechecked the ident and filter routes and round 8's list of false refusals.
- 107 record directories whose session files carry 2026 dates were skipped, by rule.
- The real live caches (model 2's and `trading.live.state`) were not used: the live-shaped runs used synthetic data
  through a patched state.

**After the merge, on production** (`3300a0f`; LOG.md is not locked, so committing this entry changes nothing the
checks compute; until it is committed, it is an uncommitted change under `CLEAN_PATHS`, which the read refuses, while
the tracker and `--write` do not check a file that is not locked for uncommitted changes):
- `tests/test_long_cw.py`: 176 passed (19 min 42 s). The model-2 and live suites (`test_trading_engine`,
  `test_trading_pipeline` and `test_live_*`): 115 passed, with the one warning that was already there (6 min 49 s).
- The lock checks: `verify_lock(require_clean=True)`, `check_files` and `check_committed` pass, and `stale_caches`,
  `not_committed`, `dirty` and `flagged` are empty. The countable start is 2026-12-03 00:04:18 UTC (`fcf9855`). The 21
  cohorts run 2026-12-07..2028-08-09, and the 484 sample sessions 2026-12-08..2028-11-08. The declaration commit is
  `94be5b0`. The lock commits end `34c00a2`, `b38f677`, `99bc5d7` and `3300a0f`: a merge that brings a lock change is
  itself a lock commit, as `b38f677` was. cw.py's SHA-256 is the dev result's. Against round 8's lock, CW.md,
  cw_lock.py, cw_paper.py, cw_read.py and the test changed, and no config file did.
- The tracker's dry run on the real record exits 0 with nothing to do (`[]`), and no file changed.
- Round 9's readers on the real record give what is said above.
- The merged tree's CW files, src/fearsignal, livecal.py and config are byte for byte those of `8c0624f`, which the
  review tested. The only other differences are the 12-03 outputs.

## 2026-12-05: eval audit, known limits and clarifications (no amendment; CW.md, config and cw*.py unchanged; no cohort restarts)

The eval audit of 2026-12-05 checked whether each evaluation in the project fits its problem: rare, clustered
events and few trades. Five of its confirmed findings concern CW: F8 (what P-CW's excess measures), F9 (error
rates, and what each outcome shows), F15 (section 7's monitors after a promotion), item 3 of F1 (episode
influence) and F2+F7 (the never-aggregate rule and the daily CW line). This entry records them as known limits
and clarifications, with the declarations they call for. It is not an amendment under section 9. CW.md,
`config/trading_long_cw.json`, `cw*.py` and `tests/test_long_cw.py` are unchanged, and no lock is replaced. No
countable cohort's event set and no read statistic changes, so no cohort restarts (CW.md:434). The claim, its
threshold, the sample, the interim rule and the tier rule stay as declared.

As statements of what the test does, three passages of CW.md are superseded by the bands in B1: the detectable
edge at CW.md:54 ("about +10–15% a year"), the a-priori power table at CW.md:344-352, and the interim stop's
rates at CW.md:359 ("about 2.3% of the time with no effect, and under 1% of the time at δ_min"). For example, B1
puts the 80% minimum detectable edge at about 20-24% a year, and the claim rate at 6 bp/day at 0.46-0.61 against
CW.md:352's 0.64-0.78. CW.md:467 already gives dev's measured power, about 0.16 at δ_min, as an upper bound. This
is a known limit, not an amendment: CW.md's text is not edited, and no rule, threshold or consequence changes.

LOG.md is not locked. It is in neither `LOCKED` (`cw_lock.py:199-201`) nor `CONFIG_LOCKED` (`cw_lock.py:210`),
and `config/trading_long_cw_lock.json` does not hash it. It is under `CLEAN_PATHS` (`cw_lock.py:213-214`), so
until this entry is committed the read refuses (the tracker and `--write` do not check an unlocked file), and the
close's CW step does not run. Commit it in one atomic commit, outside the 06:12, 08:38 and 16:47 runs.

A number marked "audit estimate (2026-12-05)" is the audit's own figure; no committed code computes it yet.
Every other number is quoted from the line cited.

**A. What P-CW's excess measures (audit F8).**

1. **The benchmark is not the buy universe.** P-CW measures excess over β × the equal-weight basket of every
   engine-tradable name (CW.md:150): a 20-session median dollar volume of at least $5M, with no price floor
   (CW.md:143). CW buys from U_t: a raw close of at least $5 and a median dollar volume of at least $20M
   (CW.md:120-121). On dev, two gaps were each about the size of the target edge:
   - the random-name placebo's gate means centre at -1.71 bp/day, not 0 (LOG.md:66;
     `outputs/trading/long/CW/dev/dev_result.json:364`, -0.000171), and CW2's at -2.37 bp/day
     (`dev_result.json:385`, -0.000237);
   - C1's slope on R_B is +0.090 (`dev_result.json:326`) and its intercept 1.42%
     (`outputs/trading/long/CW/dev/results.md:19`), against a CW1 per-event mean of 2.92% (`results.md:12`).
     The loading term, 1.50 points, is about half the per-event mean. The slope's CR1 s.e., 0.074, is an audit
     estimate: the dev result does not store it.

   Both depend on hindsight and on the dev path (2024-25 listings and an AI rally).
2. **The placebo percentile is not a p-value.** It conditions on the realized path and on names drawn
   independently and interchangeably. CW2's percentile was 0.958 (`dev_result.json:383`) at a gate t of +0.78
   (`results.md:8`).
3. **The rates in 6.5 and 6.6 assume a no-skill level of 0.** At a level of 1.71 bp/day either way, with
   se_p = 3.12 bp/day (CW.md:467) and normal theory (audit estimates, 2026-12-05):
   - at +1.71 (dev's offset with its sign reversed), a zero-skill rule is claimed about 13.6% of the time,
     against 5% (and about 31% with dev-sized residual loading in a rising AI market);
   - at -1.71 (dev's offset), a 2 bp/day edge is claimed about 6% of the time, against 15.8%; the interim stop
     fires on a zero-skill rule about 5.3% of the time, against 2.3% (CW.md:359); and a 2 bp/day edge ends
     with a gate mean ≤ 0 about 46% of the time, against 26%. A gate mean ≤ 0 alone makes the outcome "not
     supported" (CW.md:369).
4. **Asymmetric use, declared now.** The diagnostics in item 6 never change P-CW, IR_post, the tier, the
   tracker or any consequence. They never upgrade "inconclusive", "not supported" or a harm stop, and they are
   never a claim. A later declaration that uses them counts this read.
5. **Descriptor, declared now, before any diagnostic is run.** If CW1 is claimed and alpha_sel < 0.5 × the
   gate mean, the user is told "claimed, mostly benchmark composition or residual AI beta, not selection", with
   alpha_sel's t. The terms, at 10 bps per side over the read's sample sessions (the audit's D2 and D3):
   - the no-skill baseline: for each cohort, the mean leg excess (β benchmark) over all its candidates, the
     U_t names that are engine-tradable at t with an open at t+1, combined in calendar time with CW's k_c as
     weights. It is the placebo's exact expectation. Its mean is the composition offset C;
   - the selection series d = gate − baseline;
   - b_sel and alpha_sel: the slope and the intercept of the OLS of d on the k_c-weighted basket leg of each
     cohort's own basket, so that mean(gate) = C + b_sel × mean(R_B) + alpha_sel exactly.

   The descriptor is reported only, beside the consequence.
6. **The script.** `research/evals/cw/cw_diagnostics.py`, outside CW's lock and `CLEAN_PATHS`, will be
   committed later, before it touches any sample data. Its SHA-256 will be logged here then, and so will any
   later edit before the read, with its reason. It calls the locked functions unchanged:
   - D1: the 4.4 placebo, rerun with seed 20261202 (CW.md:220), reproducing the read's percentile exactly,
     with the centre, sd and 5/50/95% quantiles of the placebo's gate and per-event means;
   - D2 and D3 as in item 5, with d's SB(20) mean, s.e. and t, and the per-event analogue (each e minus its
     cohort's candidate mean, CR1 by cohort);
   - D4: C1 in full: a, a_se, b, b_se, the intercept's t with a t(G − 1) p-value, and C1 on cohort means;
   - D5: a segment-matched baseline, which replaces each pick with the mean of its segment's candidates that
     day.

   Its guards. Dev mode checks its inputs against `config/trading_inputs.json`, cuts at 2025-12-31 and never
   loads holdout.parquet. Sample mode runs only after a completed read, or after a recorded harm stop (then
   descriptively, on sessions 1..242 only), and only if it reproduces the read's CW1 signal set, gate mean and
   s.e. Nothing is computed on 2026-01-02..2026-11-27. It writes only under
   `outputs/trading/long/CW/diagnostics/`: never under `outputs/trading/long/CW/prospective/`, which would
   count as an earlier read, and never to `events_CW1.csv`.

**B. Error rates, and what each outcome shows (audit F9).**

1. **CW.md's error rates are normal-theory values.** CW.md:330 and :334 make P-CW a single claim at one-sided
   α = 0.05, with the SB(20) t against N(0, 1). CW.md:359 says the interim stop fires about 2.3% of the time
   with no effect and under 1% at δ_min. The a-priori table (CW.md:344-352) is normal theory too, and
   CW.md:467 already calls its power figures an upper bound. At these sample sizes the SB(20) t is somewhat
   oversized. Audit estimates (2026-12-05), each with its data model:
   - claim size with no edge: about 6% with iid normal, t(4) or GARCH noise (6.1-6.3%); 5-7% under bootstraps
     of dev's demeaned CW1 gate (5.1-6.6%, blocks of 20 to 126 sessions); 8-10% under cohort-drift models
     calibrated to dev's event clustering, with a drift sd of 9.4-15.3 bp/day;
   - interim false stops with no edge: about 4% (iid), 3.4-5.6% under dev bootstraps, and up to 7.5% with
     cohort drift; at δ_min, about 1.4-1.9% without drift and 3.0-4.4% with it;
   - the split of outcomes, by normal theory with a gate s.e. of 3.12-3.9 bp/day and the per-event mean
     correlated 0.85 with the gate mean ("claim" uses the gate t alone, so it is an upper bound):

     | true edge | claim | inconclusive | not supported |
     |---|---|---|---|
     | 0 | at most 0.05 | about 0.36 | about 0.59 |
     | 2 bp/day (δ_min, about +5% a year) | 0.13-0.16 | 0.49-0.51 | 0.33-0.38 |
     | 4 bp/day | 0.27-0.36 | 0.50-0.53 | 0.14-0.20 |
     | 6 bp/day | 0.46-0.61 | 0.35-0.45 | 0.04-0.09 |

   - the 80% minimum detectable edge: about 7.8-9.7 bp/day, about 20-24% a year;
   - "not supported" has a likelihood ratio of only about 1.5 (1.54-1.77) against a +5% a year edge.

   The audit's simulations (scratch scripts, not committed) used seeds 20261205, 5 and 20261204. The dev-only
   study in item 5 will replace these bands with committed output. These bands, and then that output, supersede
   CW.md:54's detectable edge, the table at CW.md:344-352 and the rates at CW.md:359 as statements of what the
   test does (see the introduction).
2. **"Not supported" is not evidence of no edge.** At δ_min it is the outcome about a third of the time
   (0.33-0.38 above). CW.md:54's last clause says as much: "a miss will not refute a small one".
3. **A further test counts this read.** CW.md:368 already requires a new declaration that counts this read.
   Pooling this read's sample in that declaration is a second look at the same data: two looks at 1.645 give
   about 8% false claims even with an exact test (audit estimate, 2026-12-05). A pooled test must therefore
   declare a stricter bound, or its combined error rate.
4. **Write-up rules, fixed now; the tier is unchanged in every case.** They use `cw_companions.py` (item 5),
   which reports the EWC(8) s.e., t and one-sided p against Student t(8), and the two-sided 90% interval for
   the gate mean from EWC(8)/t(8), with the SB(20)/1.645 interval beside it, in bp/day and %/yr. It reports no
   calibrated p and no size-calibrated critical value.
   - A claim that fails EWC(8)/t(8) at one-sided 0.05 is written "claimed by the declared rule; not robust to
     the cohorts' overlap".
   - "Inconclusive" and "not supported" are written "no evidence of an edge at this power; edges up to [EWC
     upper bound] %/yr not excluded", where the bound is the upper end of that 90% interval.
   - A harm stop is written "stopped by the declared rule; a stop happens about 4-7% of the time with no edge".
5. **Committed companions come before session 242** (2027-11-23, CW.md:356). Both go under
   `research/evals/cw/`, outside every lock and `CLEAN_PATHS`, and both are built without reading
   `outputs/trading/long/CW/paper/`:
   - `cw_companions.py`, with its own pins file. It runs after the read, on the read's inputs. It refuses
     unless the input SHA-256s match the read's start record and the recomputed CW1 gate (n, mean, SB(20)
     s.e., t) equals the read's within 1e-12. It adds nothing to src/fearsignal and writes nothing under
     `outputs/trading/long/CW/prospective/`;
   - `cw_oc_study.py`, a dev-only study of the declared test's error rates: nothing dated 2026, its data models
     and seeds listed in advance, and a new output directory.

**C. Section 7's monitors after a promotion (audit F15).**

CW.md:397-400 says ND's monitors apply after promotion. No CW file implements them, by design: they are part of
the Tier 1 sizing step, an operational step outside the locked code (CW.md:466; LOG.md:190-214, which lists
"section 7's monitors after promotion"). That step computes them as model 2's `monitor`, `trade_stats` and
`effective_tier` do (`src/fearsignal/trading/prospective.py:893-929`, `:327-333` and `:932-935`), with CW's
events and reference:

1. **Events.** Every CW1 position of a cohort signalled after the read, once its exit open has passed. Its e is
   the excess at 10 bps per side (CW.md:142, :160), recomputed from the data at each run by the locked rule and
   engine, as ND's events are (`closed_nd1_events`, `prospective.py:875-890`, runs `registry.run` with
   `cost_bps=10.0`). exits.jsonl's `excess_net_10bps` is the tracker's record of the same number.
2. **Order.** By signal date, then ticker (`closed_nd1_events` sorts by `["signal_date", "ticker"]`). One look
   per event.
3. **The s.e.** The window's sd (ddof 1) over √n (`trade_stats`). A window of fewer than 3 events has no s.e.
   and cannot fire.
4. **Guard.** At 25, 50, ... events (`GUARD_EVERY = 25`, `prospective.py:120`), on the first k events: it fires
   if their mean is below the read's CW1 per-event mean minus 2 s.e. (CW.md:398). It fires once and stands.
5. **Demotion.** After each event from the 40th on (`DEMOTE_WINDOW = 40`, `prospective.py:121`): it fires if
   the mean of the last 40 is below −1 s.e. (CW.md:399). A further demotion needs 40 more events.
6. **One demotion means Tier 0.** CW has no tier above 1 (CW.md:396), and `effective_tier` gives the tier minus
   the demotions, or 0 once the guard has fired. A guard firing means Tier 0 too.
7. **A review cannot restore Tier 1.** CW.md:398 calls a guard suspension "pending a review on dev and sample
   data only". Restoring Tier 1 would be a re-promotion, which CW.md:400 allows only through a new prospective
   test. ND differs: its suspension "stands until a review on dev data only"
   (`research/trading/PROSPECTIVE.md:565`).
8. **Firings stand.** Each firing is logged with the event it fired on (signal date, ticker) and stands from
   then on; a later recomputation adds only firings the log does not already cover (`prospective.py`'s module
   docstring, "Monitors"). The tracker's Tier 1 label stays 1 by design: `tier_in_force`
   (`cw_paper.py:1856-1869`) reads only the read's consequence. The operational record carries the firing and
   sizes zero.

**Their operating characteristics** (audit estimates, 2026-12-05: a bootstrap of dev's 21 CW1 cohorts, shifted
to each true per-event edge). Demotion within one and two years:

| true per-event edge | one look per event | one look per cohort exit |
|---|---|---|
| 0 | 0.67 / 0.94 | 0.54 / 0.87 |
| δ_min, about 1.26% | 0.56 / 0.88 | 0.42 / 0.76 |
| dev's 2.92% (`results.md:12`) | 0.39 / 0.73 | 0.27 / 0.56 |
| 5% | 0.21 / 0.48 | 0.13 / 0.32 |

Given a claim, a guard or a demotion fires within two years about 0.95 of the time at zero edge, 0.89-0.90 at
δ_min, 0.77-0.78 at dev's edge and 0.57 at 5% (one look per event): a likelihood ratio between zero and dev's
edge of only about 1.22-1.23. With one look per cohort exit the two rates are 0.90-0.91 and 0.67-0.68, a ratio of
about 1.34-1.35. Given a claim, the guard's reference has a median of 5.0-5.4% when the true mean is 2.92%, and
the guard alone fires within two years 0.43-0.46 of the time at dev's edge (0.18 with the true mean as its
reference).
- **Structural cause.** A −1 s.e. threshold checked after every event, on overlapping 40-event windows (about
  150 looks in two years), fires often even with a real edge. With iid normal events at dev's mean and sd,
  demotion within one and two years has probability about 0.30 and 0.58; skew and clustering add about 9-15
  points. And the guard compares later events with the claimed read's own mean, which a claim selects upward.
- **A firing stands.** The OC are context only. They never undo, delay or reinterpret a firing.
- **At any firing,** report the consequence; P(fire | 0) and P(fire | edge), or their ratio; the number of
  cohorts behind the firing; and a small-G interval (t with G − 1 degrees of freedom, or a wild cluster
  bootstrap). Never report a lone false-trigger probability.
- **The OC script.** `research/evals/cw/cw_monitor_oc.py`, reported only and outside `CLEAN_PATHS`, reads only
  the committed `events_CW1.csv` (no data/raw, nothing dated 2026, no import of the locked modules) and writes
  under `outputs/evals/`. It replays the pinned monitors on bootstraps shifted to 0, half dev's edge, dev's
  edge and +5% per event, on iid normal events and on a winsorized, de-skewed bootstrap, each with and without
  a claim proxy. It reports P(fire) at one and two years, the likelihood ratio and the Monte Carlo s.e. It
  comes before the first countable exits, about 2027-03-11 (audit estimate; the first cohort, 2026-12-07 by
  CW.md:301, exits at t1+64 by CW.md:306).

**D. Episode influence of the CW1 read (audit F1, item 3), declared now, reported only.**

After a completed read (not after a harm stop), `research/evals/cw/cw_companions.py` (item B5), outside CW's
lock, reports one influence line for CW1. The episode is the declaration's own unit: one countable CW1 cohort,
which CW.md:162 makes one cluster and one episode. There are 21 (CW.md:296, :307). For each cohort c it gives:
- the gate mean and its SB(20) t without c: the read's CW1 signals with c's signal day emptied and every other
  cohort's entries kept exactly as the read had them, run through `engine.run_cohorts` with the read's prices,
  H, costs, delay and β, over the read's sample sessions (a leg with no open position counts 0, as in the
  engine);
- the per-event mean of the other 20 cohorts' events, with its CR1 t clustered by cohort;
- c's share of the sum of the read's CW1 event excesses.

The line reports, for each of the three, the smallest and the largest value over the 21 cohorts, with the
cohort behind each. It changes no consequence, no tier and no reading of the claim.

**E. Marks and exits before the read, and the daily CW line (audit F2+F7, item E and its CW line).**
- The audit's never-aggregate rule covers CW's marks and exits. Its master copy, in full, is in docs/LIVE.md
  ("Relation to the pre-registered test", "The never-aggregate rule"); for CW, this entry states the part that
  applies. Until the read, no routine, review or audit may sum, average, chart, count wins of, or compute ratios
  or running statistics from them. Exempt is what declared code computes: for CW, the session-242 look and the
  read.
- The daily CW line reports counts and states only: tickets, fills, exits, open positions per variant,
  divergences, practice or countable, and stopped. Never marks or returns.

**Where this entry follows the code or the declaration rather than the audit's text.**
- F15 orders events by exit open, then ticker; the code sorts by signal date, then ticker
  (`prospective.closed_nd1_events`; item C2 above). For CW1 the two give the same sequence: every cohort exits at
  t+64 after its signal day t, and within a cohort both sort by ticker. The code's rule is the one pinned.
- F15 takes e "as exits.jsonl records it"; the code recomputes the events from the data at each run (item C1
  above). The two are the same quantity; after a data correction the monitors use the recomputed value.
- F15's handled note calls the guard "a suspension that a review can lift". That holds for ND
  (PROSPECTIVE.md:565), not for CW (CW.md:398 and :400; item C7 above).
- F9's fix gives interim false stops at δ_min as 2-4.5%. Its own simulations give 1.4-1.9% without cohort drift
  and 3.0-4.4% with it, so item B1 gives those two figures.
- F9's fix says to replace CW.md's "may pool it". CW.md has no such text: the phrase was in F9's own first
  proposal, and CW.md:368 already requires counting this read. Item B3 adds only the stricter bound.
- F8 writes "±1.71 bp/day" for four rates that need opposite signs: 13.6% at +1.71, the other three at -1.71
  (item A3 above). Its 46% counts a gate mean ≤ 0 only; "not supported" also follows from a per-event mean ≤ 0
  (CW.md:369), so 46% is a lower bound.
- The audit's synthesized never-aggregate rule (F2+F7, item E) also exempted "declared checkpoint diagnostics".
  The audit's conflict C1 found that exemption circular, because F10 declares its own checkpoint diagnostic, and
  resolved it by running that diagnostic's live lines only at F2's read. E leaves the exemption out.
- F1's verification suggested market episodes for CW1's influence line. Section D uses CW.md's own unit, the
  cohort.

**What this entry did not do.** It ran no CW script and read nothing under `outputs/trading/long/CW/paper/` or
data/. The audit estimates were read from the audit's outputs, not rerun; the four shifted rates in item A3 were
rechecked with CW.md 6.5's normal formula (CW.md:338) at se_p = 3.12 bp/day, and √2 times that at session 242,
half the 484 sessions (CW.md:306). The scripts named above do not exist yet.

## 2026-12-08, CW retired at the owner's request

The owner retired CW together with model 2. It was not adopted on dev and
has shown no edge.
- The tracker no longer runs: the close routine's CW step is removed, so no
  further tickets, fills, marks or exits are written.
- The paper record ends at the 2026-12-08 close. The 18 tickets of the
  2026-12-07 close filled at the 2026-12-08 open (CW1 9, CW2 9, all
  entered), and those 9 paper positions per variant stay open in the
  record. No mark or exit value was read, and none will be.
- No interim harm look (2027-11-23) and no read (after 2028-11-08) will
  run unless the owner revives CW, which would need a new pre-registered
  test.
- Batch S's CW companion scripts are cancelled. Their build was stopped
  before it wrote any file.
- No locked file changed: `CW.md`, `config/trading_long_cw*.json`,
  `research/trading/long/cw*.py`, `tests/test_long_cw.py` and the paper
  files are as committed.
