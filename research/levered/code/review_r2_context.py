"""Independent reviewer (round 2): context equivalence on DEV, written independently of the builder's checks.
ml_common.setup (frozen) vs ml_holdout_m03_r1.setup_window(..., 'DEV'): every attribute of the frozen context compared
exactly (NaN-aware); the runner's benchmarks (_bench, no T05) vs ml_common.benchmarks' stock and fund paths; and
summarize_no_t05 vs ml_common.summarize (minus its 3 T05 keys) on the frozen DEV base path. DEV only (end = DEV_END).
Usage (from W): python -I -B code/review_r2_context.py DATA_DIR PAIRS_CSV FEAR_ROOT"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd

import engine as E
import ml_common as U
import ml_holdout_m03_r1 as H
import ml_x7 as X

data, pairs, fear = sys.argv[1:4]


def eq(a, b):
    if type(a) is not type(b) and not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, pd.DataFrame):
        try:
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Series):
        try:
            pd.testing.assert_series_equal(a, b, check_exact=True)
            return True
        except AssertionError:
            return False
    if isinstance(a, pd.Index):
        return a.equals(b) and a.dtype == b.dtype
    if isinstance(a, dict):
        return list(a) == list(b) and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


c1 = U.setup(data, pairs, fear)
c2 = H.setup_window(data, pairs, fear, "DEV")
out = {"last_session": [str(c1.cal[-1].date()), str(c2.cal[-1].date())], "guard": c2.panel.info.get("guard")}
assert c1.cal[-1] <= E.DEV_END and c2.cal[-1] <= E.DEV_END
attrs = sorted(vars(c1))
out["attrs_frozen"] = len(attrs)
out["attrs_missing_in_runner"] = sorted(set(attrs) - set(vars(c2)))
out["attrs_extra_in_runner"] = sorted(set(vars(c2)) - set(attrs))
diff = []
for k in attrs:
    v1, v2 = getattr(c1, k), getattr(c2, k, None)
    if k == "panel":
        ok = all(eq(getattr(v1, f), getattr(v2, f)) for f in ("cal", "O", "H", "L", "C", "CR", "V", "splits")) and eq(v1.info, v2.info)
    else:
        ok = eq(v1, v2)
    if not ok:
        diff.append(k)
out["attrs_different"] = diff
out["sizes"] = {"n": c2.n, "names": len(c2.names), "runs": len(c2.runs), "refits": len(c2.refits),
                "first_refit": str(c2.cal[c2.refits[0]].date()), "last_refit": str(c2.cal[c2.refits[-1]].date()),
                "full_blocks": int(c2.blp["full"].sum()), "vix": c2.vinfo}
b1 = U.benchmarks(c1)
b2 = H._bench(c2)
out["bench_stock_equal"] = eq(b1["stock"], b2["stock"])
out["bench_fund_equal"] = eq(b1["fund"], b2["fund"])
T, D = X.load_targets(c1, "M03")
base = U.run_policy(c1, T, D, 0.10)
s1 = U.summarize(c1, "M03", base)
s2 = H.summarize_no_t05(c2, "M03", base)
t05 = sorted(k for k in s1 if "T05" in k)
out["summarize_T05_keys_dropped"] = t05
out["summarize_other_keys_equal"] = sorted(set(s1) - set(t05)) == sorted(s2) and all(eq(s1[k], s2[k]) for k in s2)
out["summarize_keys_different"] = [k for k in s2 if k in s1 and not eq(s1[k], s2[k])]
print(json.dumps(out, indent=1, default=str))
