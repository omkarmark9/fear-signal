"""Split B (a second, different window): the dev walk-forward that decided F5 (evaluate.FOLDS: fit through
2024-06-28 / 2024-12-31 / 2025-06-30, each scored on the next half-year; 378 stitched out-of-fold sessions,
2024-07-01..2025-12-31).  Fold models are rebuilt from the parameters stored in outputs/dev/family_F5.json
(no refit), with each fold's training zero rate, exactly as evaluate.py does.  Dev data only."""
import json
import os

import numpy as np
import pandas as pd

from f5common import filt, published_q, decompose, q_metrics, fmt, OUT
from fearsignal import data, features, pipeline, model as mdl, evaluate

panel = data.load_dev_panel()
obs = features.compute(panel).obs
dates = pd.DatetimeIndex(obs.dates)
T, N = obs.x.shape
fam = json.load(open("outputs/dev/family_F5.json"))
y = mdl.tail_event(obs)

QP = {k: np.full((T, N), np.nan) for k in ("inc", "cand")}
QF = {k: np.full((T, N), np.nan) for k in ("inc", "cand")}
LOGC = {k: np.zeros((T, N)) for k in ("inc", "cand")}
CLIM = np.full((T, N), np.nan)
test_any = np.zeros(T, bool)
for b, (tr_end, test) in enumerate(evaluate._fold_masks(dates)):
    f = fam["folds"][b]
    assert f["train_end"] == str(tr_end.date())
    tr = obs.slice_time(tr_end)
    z0 = mdl.zero_rate(tr)
    idx = np.flatnonzero(test)
    test_any |= test
    CLIM[idx] = np.nanmean(y[: len(tr.dates)])
    for key in ("inc", "cand"):
        m = pipeline.model_from_dict({"s": f[key]["s"], "A": f[key]["A"], "pi": None, "zero_mode": "none", "censor": False})
        fr, qf = filt(m, z0, obs)
        LOGC[key][idx] = fr.logc[idx]
        QF[key][idx] = qf[idx]
        QP[key][idx] = published_q(m, z0, obs)[idx]


class FR:  # minimal stand-in so decompose() can read stitched logc
    def __init__(self, logc):
        self.logc = logc


dec = decompose(FR(LOGC["inc"]), QF["inc"], FR(LOGC["cand"]), QF["cand"], obs, test_any)
print("== dev walk-forward, out of fold: P-F5-type statistic and its exact split (F5 minus S1 refit) ==")
print(fmt(dec))
print("family_F5.json: gain_per_obs", fam["gain_per_obs"], "se", fam["nw10_se_per_obs"])

ok = np.isfinite(QP["inc"]) & np.isfinite(QP["cand"]) & np.isfinite(y)
tt, nn = np.nonzero(ok)
r = q_metrics(QP["inc"][tt, nn], QP["cand"][tt, nn], y[tt, nn], tt, CLIM[tt, nn])
print("\n== tail event, out-of-fold dev 2024-07..2025-12 (published q_next) ==")
print(fmt(r))
print("family_F5.json tail_secondary brier: inc", fam["tail_secondary"]["inc"]["brier"], "cand", fam["tail_secondary"]["cand"]["brier"])

for b, (tr_end, test) in enumerate(evaluate._fold_masks(dates)):
    okb = ok & test[:, None]
    tt, nn = np.nonzero(okb)
    rb = q_metrics(QP["inc"][tt, nn], QP["cand"][tt, nn], y[tt, nn], tt, CLIM[tt, nn])
    db = decompose(FR(LOGC["inc"]), QF["inc"], FR(LOGC["cand"]), QF["cand"], obs, test)
    print(f"fold {b} (fit to {tr_end.date()}): n {rb['n']}: Brier gain rel {rb['pooled_brier_gain_rel']:+.4%}, daily Brier t(NW5) "
          f"{rb['daily_brier_gain']['t_nw5']:+.2f}, tail-logloss t {rb['daily_tail_logloss_gain']['t_nw5']:+.2f}, AUC-within "
          f"{rb['S1']['within_day_auc']:.4f}->{rb['F5']['within_day_auc']:.4f}, within slope {rb['S1']['within_slope']:.2f}->{rb['F5']['within_slope']:.2f}; "
          f"x-LS gain {db['x_logscore (P-F5 statistic)']['gain_per_obs']:+.5f} (t {db['x_logscore (P-F5 statistic)']['t']:+.2f}), "
          f"tail part {db['  tail-status part']['gain_per_obs']:+.5f} (t {db['  tail-status part']['t']:+.2f})")

dd = dec["_daily"]
dbr = pd.Series(((QP["inc"] - y) ** 2 - (QP["cand"] - y) ** 2)[test_any].ravel()).groupby(
    np.nonzero(test_any)[0].repeat(N)).mean().to_numpy()
np.savez_compressed(os.path.join(OUT, "b_devwf_daily.npz"),
                    dLS=dd["dLS"], dB=dd["dB"], dC=dd["dC"], n=dd["n"], dbrier=dbr)
