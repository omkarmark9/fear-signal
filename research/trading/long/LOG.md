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
