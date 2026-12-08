# Checkpoint 2026-12-08: batch M2 in progress

The container restarted at about 01:00 UTC on 2026-12-08. The M2
workflow stopped and was resumed from its journal at 01:22 UTC. These
files keep its work in git in case the scratch clone and journal are
lost. Nothing here is in production, and nothing here declares anything.

Batch A3 was merged at 13dfa88 (2026-12-08 02:02 UTC). Its files were
removed from this folder, and `research/checkpoints/2026-12-05/` was
removed, in the commit after the merge. Both remain in git history
(6b17995 and 8bf6aa2).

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

**To restore** M2:
1. Clone the repository at 358cb77 and `git apply` the patch.
2. Copy byte copies of model 2's seven hash-locked inputs
   (`config/trading_inputs.json`), each ending by 2026-11-27, read-only
   into the clone's `data/raw`.
3. If the run's journal still exists, resume the run. Otherwise
   hand-author a continuation script that starts at the first unfinished
   stage and feeds it the saved results. Tell its agents that the earlier
   stages' files are already in place.

Delete this folder in a later commit once M2 is merged.
