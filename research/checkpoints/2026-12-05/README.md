# Checkpoint 2026-12-05: batch A3 in progress

The user paused all work at 18:04 UTC on 2026-12-05. The checkpoint itself
is the 2026-12-05 entry in `research/trading/v2/LOG.md`.

These files hold batch A3 as it stood at the pause. A3 is model 1's
pre-registration addendum, due 2026-12-23.
- The work is unverified as a whole.
- It changes nothing in production.
- It declares nothing. A3 will record the SHA-256 of the final
  `research/v3/read_companions.py`, not of this draft.

**The files.**
- `a3_wip.patch`: the work in progress against 0d1f6d9, 22 files:
  - the addendum's OC scripts and their outputs;
  - `read_companions.py` and its reference file;
  - the F2 promotion-switch measurement;
  - the tests for each of these;
  - partial doc edits.

  Applied to a clean 0d1f6d9, it reproduced the scratch clone byte for
  byte.
- `a3_workflow.js`: the orchestration script. It holds each track's brief
  and the rules its agents followed.
- `a3_agent_results.json`: what each of the 15 finished agents returned:
  - the builds of TA1, TA2, TB and TD;
  - their verification lenses;
  - one fixer per track.

  TC's build was running when the work stopped.

**To restore.** If this session still has run wf_49ee74fb-4ea's journal
and scratch clone, resume that run (`resumeFromRunId`). The finished agents
replay from the journal and TC reruns. Otherwise:
1. Clone the repository and create a local branch at 0d1f6d9 (or at the
   current HEAD, if the patch still applies there). Then run
   `git apply research/checkpoints/2026-12-05/a3_wip.patch`.
2. Copy these files read-only into the clone's `data/raw`, with nothing
   dated after 2026-11-23:
   - `dev.parquet`, `holdout.parquet` and `earnings_calendar.json`;
   - `trade_ohlcv.parquet`, cut at 2026-11-23;
   - `vxn_full.csv`, cut at 2026-11-23 (columns observation_date and
     VXNCLS);
   - `vxn_dev.csv`.
3. Finish TC:
   - addendum A3 under "Addenda" in `docs/PREREGISTRATION_v3.md`;
   - the notes in `docs/RESULTS.md`, `README.md` and
     `research/v3/overfitting-protocol/PROTOCOL.md`;
   - the addendum folder's README.
4. Verify TC. Then run the final recheck in `a3_workflow.js`, with
   `a3_agent_results.json` as the record of what was verified and fixed.

Once A3 is merged, delete this folder in a later commit; the history keeps
it.
