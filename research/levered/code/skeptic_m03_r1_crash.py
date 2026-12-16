"""Skeptic review round 1, DEV ONLY: what survives on disk when a step of ml_more.run_m03 AFTER the forests raises?

Imports code/skeptic_m03_r1.py first (tripwires: no panel or VIX load past the real DEV_END, nothing logged), then runs
ml_holdout_m03.main in DEV mode (5 trees, 1 refit) with ml_common.r2_kill (a step inside run_m03 that runs after both
forest walk-forwards and before the frames reach write_outputs) replaced by a function that raises. Lists what the
runner left under --out. Usage (from W): python -I -B code/skeptic_m03_r1_crash.py DATA PAIRS FEAR
"""
import os
import sys
import json

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import skeptic_m03_r1 as SK          # noqa: E402  (installs the DEV-only tripwires)
import ml_common as U                # noqa: E402
import ml_holdout_m03 as H           # noqa: E402

data, pairs, fear = sys.argv[1:4]
out = os.path.join(SK.OUT, "crash_demo")
if os.path.exists(out):
    raise SystemExit(f"{out} exists; remove it first")
walk_calls = []
orig_wf = U.walk_forward


def wf_spy(*a, **kw):
    res = orig_wf(*a, **kw)
    walk_calls.append({"name": a[5] if len(a) > 5 else kw.get("name"), "rows": int(len(res))})
    return res


def boom(*a, **kw):
    raise RuntimeError("simulated failure in a run_m03 step after the forests (r2_kill)")


U.walk_forward, U.r2_kill = wf_spy, boom
err = None
try:
    H.main([data, pairs, fear, "--window", "DEV", "--trees", "5", "--max-refits", "1", "--out", out])
except BaseException as ex:  # noqa: BLE001
    err = f"{type(ex).__name__}: {ex}"
left = []
for root, _, files in os.walk(out):
    for f in files:
        left.append(os.path.relpath(os.path.join(root, f), out))
res = {"exception": err, "forest_walk_forwards_completed": walk_calls, "files_left_under_out": sorted(left),
       "forest_predictions_on_disk": any(f.startswith("M03") for f in left)}
print(json.dumps(res, indent=1))
H.write_json(os.path.join(SK.OUT, "crash_demo.json"), res)
