# Checkpoint 2026-12-08: work stopped at the user's request

The user asked to stop all work at about 04:13 UTC on 2026-12-08 (23:13
New York on 12-07). Both running workflows were stopped, and the 05:30
UTC check-in was disabled. These files keep the unfinished work in git
in case the scratch clones and run journals are lost. Nothing here is
in production, and nothing here declares anything.

Batch A3 was merged at 13dfa88 (2026-12-08 02:02 UTC). Its checkpoint
files were removed in 28b022c and remain in git history (6b17995 and
8bf6aa2).

## M2: model 2's Amendment 4 and the docs known limits

Due 2026-12-29/30. Run wf_ef98d775-9fe. F13 is decided: route (b)
(`research/trading/v2/LOG.md`, 2026-12-07).
- Done:
  - the builds of MA (`p21_companions.py`, with its pins and
    rehearsal), MB (`monitor_oc_2026.py`), MC (`nd_firing_basket.py`)
    and MD (the docs known limits);
  - both verification lenses of every track;
  - the fixes of MA and MC.
- Stopped mid-run: the fixes of MB and MD. Their partial edits are in
  the patch: `monitor_oc_2026.py` and its test, `README.md`,
  `docs/TRADING.md` and `research/trading/v2/H_VOL.md` were last
  written at 04:08-04:12 UTC. Rerun both fixers from their verifiers'
  reports before trusting those files.
- Not started: track ME (Amendment 4, its logged reason, the
  DAILY_MESSAGE notes), its verification, the recheck, the commits.
- `m2_wip.patch`: 14 files against 358cb77 as they stood when the run
  stopped; it applies cleanly there.
- `m2_workflow.js`: the script, unchanged.
- `m2_agent_results.json`: the 16 finished agents' results, by label.

To restore M2:
1. Clone the repository at 358cb77 and `git apply m2_wip.patch`.
2. Copy byte copies of model 2's seven hash-locked inputs
   (`config/trading_inputs.json`), each ending by 2026-11-27, read-only
   into the clone's `data/raw`.
3. If the run's journal still exists, resume the run with the same
   args; it reruns fix:MB and fix:MD and goes on. Otherwise
   hand-author a continuation script that starts at fix:MB and fix:MD
   with the saved verifier results, then runs ME, its verification and
   the recheck. Tell its agents which files are already in place.
4. Amendment 4 lists the sample sessions traded by its commit: 6
   sessions (2026-11-30..12-07) for a commit before 2026-12-08 09:30
   New York; add later sessions if the commit is later.

Merge notes for M2:
- Keep production's LOG.md entries and M2's, in date order.
- M2 adds 18 lines to `research/trading/PROSPECTIVE.md` above line
  424. `research/trading/long/LOG.md:3464` and `:3534` (append-only)
  cite `:565`, which becomes `:583`. Record this in the merge's LOG
  entry, and check A3's files for citations into PROSPECTIVE.md,
  README.md, docs/TRADING.md and H_VOL.md.
- M2 must add no line above `docs/DAILY_MESSAGE.md:267`, which
  `docs/LAYERS.md:741` and `research/layers_diag/f2_switch_size.py:116`
  cite.

## S: companion scripts

Planning is finished (run wf_7ae908af-849). `s_plans/model1_final.json`
and `s_plans/cw_final.json` are the critic-revised plans, made in a
blind clone at 28b022c. Every open question's recommendation was
accepted.
- CW items (S-CWDIAG, S-CWMON, S-CWOC, S-CWCOMP; they do not depend on
  M2): the build (run wf_b1c22a94-d9e) was stopped about a minute after
  it started, before it wrote any file. To relaunch from scratch:
  1. Make a blind clone of production: delete `outputs/live`,
     `outputs/trading/live` and `outputs/trading/long/CW/paper` from
     its working tree, and disable its push URL.
  2. Copy read-only byte copies of `dev.parquet`,
     `trade_ohlcv.parquet`, `pit_signals.parquet`, `pit_market.parquet`
     and `pit_refits.json` into its `data/raw`, and check each
     SHA-256 against `config/trading_inputs.json`.
  3. Run `s_build_workflow.js` with `s_cw_args.json`. Update its
     clone, stage and plan paths if they moved.
- Model-1 items (S-F2PE, S-V1C, S-F2INF, S-F2NULL, S-ALARM, S-POOL,
  S-ANALOG): not started; they go after M2 merges.
  `s_m1_args_draft.json` holds their args; fill in `__M2_MERGE_SHA__`
  and `__M2_DM_NOTE__`. Their clone's `data/raw` needs
  `earnings_calendar.json` (SHA-256 8b1991bb...), `dev.parquet` and
  `holdout.parquet`.
- Commit order and timing follow each plan's `commit_groups`. The CW
  studies run only after their scripts are committed with their
  SHA-256s logged.

Delete this folder in a later commit once M2 and S are merged.

## Update, 2026-12-08 evening

The owner retired model 2 and CW. So M2 and S's CW items are cancelled,
and their work in progress here will not be merged. S's model-1 items
(S-F2PE, S-V1C, S-F2INF, S-F2NULL, S-ALARM, S-POOL, S-ANALOG) stay
stopped. They no longer wait for M2, so their args' `__M2_MERGE_SHA__` and
`__M2_DM_NOTE__` need replanning before any build. Their earliest deadline
is S-F2PE's: before the January 2027 earnings season, about 2027-01-13.
