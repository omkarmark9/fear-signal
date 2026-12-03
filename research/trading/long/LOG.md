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
