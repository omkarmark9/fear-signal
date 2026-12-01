"""Reported-only companions of P2-2 (research/trading/PROSPECTIVE.md, Amendment 1 of 2026-12-01).

P2-2's claim rule is unchanged: frozen v3's sigma-tilde against EWMA(0.94) at h = 20, both at the
PIT dev level factors, a stationary-bootstrap (block 20) s.e. and a normal reference. The review of
2026-12-01 confirmed three limits of what a claim would show:
- the 20-day windows overlap and the differential is persistent (lag-1 autocorrelation 0.92-0.96),
  so SB(20) understates the long-run variance and the declared test's real size is about 9%;
- the level rule (ratio of sums) is not the QLIKE-optimal level, and it leaves EWMA's variance
  22-29% too low on the QLIKE scale; in 2026 about 70% of the differential was EWMA's level;
- most of the yardstick's edge comes from its robust 126-session scale, not from the regime layer.

So, beside the declared statistic, the read reports:
1. robustness: the same daily differential with an EWC long-run s.e. (nu = 8) against Student t(8);
2. the layer line: frozen v3's sigma-tilde against the regime-free null kappa_b sigma sqrt(20), both
   at the committed ratio-of-sums level rule (kappa_b fixed on dev, below);
3. the fair-level line: sigma-tilde and EWMA each at its own dev QLIKE-optimal level, k^2 =
   mean(RV / F) over dev stock-days.
Each is reported with the SB(20) and the EWC(8) t. Write-up rules (fixed now, before any P2-2 window
has closed): a claim that fails EWC(8) at one-sided 0.05 is "claimed by the declared rule; not robust
to the 20-day overlap"; a claim whose layer line is not negative is "the edge comes from the robust
126-session scale, not from the regime layer"; a claim whose fair-level line is not negative is "the
edge depends on the level rule".

The levels are fitted here on dev only (2024-01-02..2025-12-31, windows ending by 2025-12-31, the
stock-days of sizing.calibrate) and frozen in config/p22_companions.json.

Usage: python research/trading/p22_companions.py fit-levels [--write]
       (at read time) companions(rf, A, s, kappa, kappa_ewma, start, end) on the read's own state.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fearsignal import data, features, frozen, spa
from fearsignal.trading import gates, sizing

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ROOT / "config" / "p22_companions.json"
H = 20
EWC_NU = 8


def ewc_se(d: np.ndarray, nu: int = EWC_NU) -> float:
    d = np.asarray(d, float)
    T = len(d)
    u = (np.arange(1, T + 1) - 0.5) / T
    e = d - d.mean()
    lam = np.array([np.sqrt(2.0 / T) * np.sum(np.cos(np.pi * j * u) * e) for j in range(1, nu + 1)])
    return float(np.sqrt(np.mean(lam ** 2) / T))


def _line(d: pd.Series) -> dict:
    x = d.dropna().to_numpy(float)
    sb = float(np.sqrt(spa.lrv(x, "sb", 20.0)[0] / len(x)))
    ew = ewc_se(x)
    return {"mean": float(x.mean()), "n_days": int(len(x)),
            "se_sb20": sb, "t_sb20": float(x.mean() / sb), "p_sb20_normal": float(stats.norm.cdf(x.mean() / sb)),
            "se_ewc8": ew, "t_ewc8": float(x.mean() / ew), "p_ewc8_t8": float(stats.t.cdf(x.mean() / ew, EWC_NU))}


def _panel(rf, A, s, start, end, h=H):
    """The stock-days and forecasts of sizing.qlike_oos (the P2-2 statistic), unscaled."""
    r, el = rf.r, rf.eligible
    ew = sizing.ewma_sigma(r.where(el))
    rv = sizing.realized_var(r, h)
    win = (r.index >= pd.Timestamp(start)) & (r.index <= pd.Timestamp(end))
    ends_ok = (pd.Series(r.index, index=r.index).shift(-h) <= pd.Timestamp(end)).fillna(False).to_numpy()
    rows = win & ends_ok
    st = sizing.unscaled_sigma_tilde(rf.sigma, rf.P_calm, rf.P_stressed, rf.P_panic, [], h, A, s)
    f_st = st[rows].where(el[rows])
    f_ew = (ew * np.sqrt(h))[rows].where(el[rows])
    f_null = (rf.sigma * np.sqrt(h))[rows].where(el[rows])
    y = rv[rows]
    m = f_st.notna() & f_ew.notna() & f_null.notna() & y.notna() & (y > 0)
    return f_st.where(m), f_ew.where(m), f_null.where(m), y.where(m)


def companions(rf, A, s, kappa: dict, kappa_ewma: dict, start, end, levels: dict | None = None) -> dict:
    lv = levels or json.loads(LEVELS.read_text())
    k, ke = float(kappa[str(H)]), float(kappa_ewma[str(H)])
    f_st, f_ew, f_null, y = _panel(rf, A, s, start, end)
    q = lambda f2: sizing.qlike(f2, y)
    declared = (q((k * f_st) ** 2) - q((ke * f_ew) ** 2)).mean(axis=1)
    layer = (q((k * f_st) ** 2) - q((lv["kappa_b"] * f_null) ** 2)).mean(axis=1)
    fair = (q(lv["k2_sigma_tilde"] * f_st ** 2) - q(lv["k2_ewma"] * f_ew ** 2)).mean(axis=1)
    return {"declared_P2_2": _line(declared), "layer_line": _line(layer), "fair_level_line": _line(fair),
            "levels": lv, "window": [str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())]}


def fit_levels() -> dict:
    """kappa_b (ratio of sums, the committed rule) and the QLIKE-optimal k^2 of sigma-tilde and EWMA,
    on dev, for frozen v3's sigma-tilde with v3's in-sample state probabilities (which the read's
    model-1 state reproduces on dev dates)."""
    import types
    spec = json.loads(frozen.FROZEN_V3_PATH.read_text())
    panel = data.load_v3_estimation_panel()
    feat = features.compute(panel)
    idx, tick = pd.DatetimeIndex(panel.dates), list(panel.tickers)
    el = pd.DataFrame(feat.obs.eligible, index=idx, columns=tick)
    st = pd.read_csv(ROOT / "outputs/v3/stock_fear_v3_insample.csv.gz", parse_dates=["date"],
                     usecols=["date", "ticker", "P_calm", "P_stressed", "P_panic"])
    P = {c: st.pivot(index="date", columns="ticker", values=c).reindex(index=idx, columns=tick)
         for c in ("P_calm", "P_stressed", "P_panic")}
    rf = types.SimpleNamespace(r=pd.DataFrame(feat.r, index=idx, columns=tick), eligible=el,
                               sigma=pd.DataFrame(feat.sigma, index=idx, columns=tick).where(el), **P)
    sm = spec["stock_model"]
    f_st, f_ew, f_null, y = _panel(rf, sm["A"], sm["s"], *gates.DEV)
    tot = lambda df: float(np.nansum(df.to_numpy()))
    mean = lambda df: float(np.nanmean(df.to_numpy()))
    out = {"kappa_b": float(np.sqrt(tot(y) / tot(f_null ** 2))),
           "k2_sigma_tilde": mean(y / f_st ** 2), "k2_ewma": mean(y / f_ew ** 2),
           "h": H, "dev": [str(pd.Timestamp(d).date()) for d in gates.DEV], "stock_days": int(y.notna().to_numpy().sum()),
           "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "note": "reported-only companions of P2-2 (PROSPECTIVE.md, Amendment 1); fitted on dev only"}
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "fit-levels":
        lv = fit_levels()
        if "--write" in sys.argv:
            LEVELS.write_text(json.dumps(lv, indent=1) + "\n")
        print(json.dumps(lv, indent=1))
    else:
        raise SystemExit(__doc__)
