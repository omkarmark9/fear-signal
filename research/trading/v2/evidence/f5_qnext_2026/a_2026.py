"""Split A (the reviewer's): models fitted on dev 2023-2025, scored on v2's out-of-sample 2026
(2026-01-02..2026-11-23).  S1 = v2 frozen stock model (config/frozen.json).  F5 = family F5 fitted on
dev by pipeline.posthoc_2026_f5 (A stack and s recorded in outputs/v3/posthoc_2026_F5.json).
No session after 2026-11-23 is loaded."""
import json
import os

import numpy as np
import pandas as pd

from f5common import LAST_ALLOWED, filt, published_q, decompose, q_metrics, fmt, OUT
from fearsignal import data, features, frozen, pipeline, model as mdl
from fearsignal.config import HOLDOUT_START

panel = data.load_holdout_panel(frozen.committed_spec_hash())
assert panel.dates.max() <= LAST_ALLOWED, panel.dates.max()
obs = features.compute(panel).obs
dates = pd.DatetimeIndex(obs.dates)
print("panel", dates.min().date(), "..", dates.max().date(), obs.x.shape)

v2 = frozen.load()
z0 = v2["dev_zero_rate"]
clim = v2["dev_tail_climatology"]
f5d = json.load(open("outputs/v3/posthoc_2026_F5.json"))["f5_fit_on_dev"]
S1 = pipeline.model_from_dict(v2["stock_model"])
# built from F5's own spec fields (zero_mode none, censor False, pi None), not from v2's dict
F5 = pipeline.model_from_dict({"s": f5d["s"], "A": f5d["A"], "pi": None,
                               "zero_mode": mdl.F5_SPEC.zero_mode, "censor": mdl.F5_SPEC.censor})
assert F5.A.shape == (2, 3, 3)

mask = dates >= HOLDOUT_START
fr1, qf1 = filt(S1, z0, obs)
fr5, qf5 = filt(F5, z0, obs)
dec = decompose(fr1, qf1, fr5, qf5, obs, mask)
print("\n== P-F5 statistic on 2026 and its exact split (challenger F5-dev minus v2 S1) ==")
print(fmt(dec))
print("posthoc json:", json.load(open("outputs/v3/posthoc_2026_F5.json"))["log_score_gain_vs_v2_frozen_S1"])

y = mdl.tail_event(obs)
qp1, qp5 = published_q(S1, z0, obs), published_q(F5, z0, obs)
print("\nmax |published q - scoring-filter q| on scored 2026 cells: S1 %.2e, F5 %.2e" % (
    np.nanmax(np.abs(qp1 - qf1)[mask]), np.nanmax(np.abs(qp5 - qf5)[mask])))

for lab, (a, b) in {"published q_next (compute_signal)": (qp1, qp5),
                    "scoring-filter q (same cells as P-F5)": (qf1, qf5)}.items():
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(y) & mask[:, None]
    tt, nn = np.nonzero(ok)
    print(f"\n== tail event (x>=3), 2026-01-02..{dates[mask].max().date()}, {lab} ==")
    print(fmt(q_metrics(a[tt, nn], b[tt, nn], y[tt, nn], tt, clim)))

# halves of 2026 (descriptive robustness of the q result inside the reviewer's window)
for lo, hi in (("2026-01-01", "2026-06-30"), ("2026-07-01", "2026-11-23")):
    mm = (dates >= lo) & (dates <= hi)
    ok = np.isfinite(qp1) & np.isfinite(qp5) & np.isfinite(y) & mm[:, None]
    tt, nn = np.nonzero(ok)
    r = q_metrics(qp1[tt, nn], qp5[tt, nn], y[tt, nn], tt, clim)
    d2 = decompose(fr1, qf1, fr5, qf5, obs, mm)
    print(f"\n[{lo}..{hi}] n {r['n']} days {r['days']}: Brier gain rel {r['pooled_brier_gain_rel']:+.4%}, daily Brier t(NW5) "
          f"{r['daily_brier_gain']['t_nw5']:+.2f}, tail-logloss t {r['daily_tail_logloss_gain']['t_nw5']:+.2f}; "
          f"AUC-within S1 {r['S1']['within_day_auc']:.4f} F5 {r['F5']['within_day_auc']:.4f}; "
          f"P-F5 gain {d2['x_logscore (P-F5 statistic)']['gain_per_obs']:+.5f} (t {d2['x_logscore (P-F5 statistic)']['t']:+.2f}), "
          f"tail part {d2['  tail-status part']['gain_per_obs']:+.5f} (t {d2['  tail-status part']['t']:+.2f})")

np.savez_compressed(os.path.join(OUT, "a_2026_daily.npz"),
                    **{k: v for k, v in dec["_daily"].items()},
                    dbrier=pd.Series(((qp1 - y) ** 2 - (qp5 - y) ** 2)[mask].ravel()).groupby(
                        np.nonzero(mask)[0].repeat(obs.x.shape[1])).mean().to_numpy())
