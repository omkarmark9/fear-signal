# Checkpoint 2026-12-08: batches A3 and M2 in progress

The container restarted at about 01:00 UTC on 2026-12-08. Both workflows
stopped; both were resumed from their journals at 01:22 UTC. These files
keep the work in git in case the scratch clones and journals are lost.
Nothing here is in production, and nothing here declares anything.

**A3** (model 1's addendum A3, due 2026-12-23). Run wf_49ee74fb-4ea.
- Done at the restart:
  - the builds of TA1, TA2, TB, TD and TC;
  - their verification lenses;
  - one fixer per track.
- Not done: the final recheck and the commits.
- `a3_wip.patch`: 22 files against 0d1f6d9; it applies cleanly there.
- `a3_workflow.js`: the run's script as resumed. TC's brief lists the 9
  traded sessions, 2026-11-24..12-07, for a commit before 2026-12-08
  09:30 New York. It also says who saw what.
- `a3_agent_results.json`: the 19 finished agents' results.
- This supersedes `research/checkpoints/2026-12-05/`.

**M2** (model 2's Amendment 4 and the docs known limits, due
2026-12-29/30). Run wf_ef98d775-9fe. F13 is decided: route (b)
(`research/trading/v2/LOG.md`, 2026-12-07).
- Done at the restart: the builds of
  - MA (`p21_companions.py`, with its pins and rehearsal);
  - MB (`monitor_oc_2026.py`);
  - MC (`nd_firing_basket.py`);
  - MD (the docs known limits).
- Not done: their verification lenses and fixes; Amendment 4 (track ME);
  the recheck; the commits.
- `m2_wip.patch`: 14 files against 358cb77; it applies cleanly there.
- `m2_workflow.js` and `m2_agent_results.json`: the script, and the 4
  finished builds' results.

**To restore** either batch:
1. Clone the repository at its base and `git apply` the patch.
2. Copy the data files read-only into the clone's `data/raw`:
   - for A3, as `research/checkpoints/2026-12-05/README.md`, step 2;
   - for M2, byte copies of model 2's seven hash-locked inputs
     (`config/trading_inputs.json`), each ending by 2026-11-27.
3. If the run's journal still exists, resume the run. Otherwise
   hand-author a continuation script that starts at the first unfinished
   stage and feeds it the saved results. Tell its agents that the earlier
   stages' files are already in place.

Delete this folder, and `2026-12-05/`, in a later commit once A3 and M2
are merged.
