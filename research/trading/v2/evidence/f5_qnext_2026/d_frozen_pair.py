"""Descriptive, IN-SAMPLE only: the exact pair P-F5 will compare in 2028 (config/frozen_v3.json S1 vs
config/frozen_v3_challenger_F5.json), on their own estimation window 2023-07-03..2026-11-23.
Not evidence of out-of-sample performance; shows how P-F5's statistic splits for the frozen pair."""
import json

import numpy as np
import pandas as pd

from f5common import LAST_ALLOWED, filt, published_q, decompose, q_metrics, fmt
from fearsignal import data, features, frozen, pipeline, model as mdl

panel = data.load_v3_estimation_panel()
assert panel.dates.max() <= LAST_ALLOWED
obs = features.compute(panel).obs
dates = pd.DatetimeIndex(obs.dates)
spec3 = json.loads(frozen.FROZEN_V3_PATH.read_text())
chal = json.loads(pipeline.CHALLENGER_F5_PATH.read_text())
z0 = spec3["dev_zero_rate"]
S1, F5 = pipeline.model_from_dict(spec3["stock_model"]), pipeline.model_from_dict(chal["model"])
mask = dates >= pd.Timestamp("2023-07-01")
fr1, qf1 = filt(S1, z0, obs)
fr5, qf5 = filt(F5, z0, obs)
print("== frozen pair, in-sample 2023-07..2026-11-23: P-F5 statistic and its exact split ==")
print(fmt(decompose(fr1, qf1, fr5, qf5, obs, mask)))
y = mdl.tail_event(obs)
qp1, qp5 = published_q(S1, z0, obs), published_q(F5, z0, obs)
for lo, hi in (("2023-07-01", "2026-11-23"), ("2026-01-01", "2026-11-23")):
    mm = (dates >= lo) & (dates <= hi)
    ok = np.isfinite(qp1) & np.isfinite(qp5) & np.isfinite(y) & mm[:, None]
    tt, nn = np.nonzero(ok)
    print(f"\n== tail event, frozen pair, in-sample {lo}..{hi} ==")
    print(fmt(q_metrics(qp1[tt, nn], qp5[tt, nn], y[tt, nn], tt, spec3.get("dev_tail_climatology", 0.033786258423674186))))
