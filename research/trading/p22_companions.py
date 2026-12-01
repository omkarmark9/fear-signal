"""Reported-only companions of P2-2 (research/trading/PROSPECTIVE.md, Amendment 1 of 2026-12-01,
revised the same day before any P2-2 window had closed).

P2-2's claim rule is unchanged: frozen v3's sigma-tilde against EWMA(0.94) at h = 20, both at the
PIT dev level factors (outputs/trading/sizing_calibration.json), a stationary-bootstrap (block 20)
s.e. and a normal reference. The review of 2026-12-01 confirmed three limits of what a claim would show:
- the 20-day windows overlap and the differential is persistent (lag-1 autocorrelation 0.92-0.96),
  so SB(20) understates the long-run variance and the declared test's real size is about 9%;
- the level rule (ratio of sums) is not the QLIKE-optimal level, and it leaves EWMA's variance
  22-29% too low on the QLIKE scale; in 2026 about 70% of the differential was EWMA's level;
- most of the yardstick's edge comes from its robust 126-session scale, not from the regime layer.

Where the forecasters sit (dev, h = 20). Frozen v3's sigma-tilde is at the PIT-committed kappa_20 =
0.9516, the ratio of sums of the PIT sigma-tilde (sizing.calibrate), not of frozen sigma-tilde, whose
own dev ratio of sums is 0.9066. So frozen sigma-tilde's variance is about 10% above its own rule and
about 4% below its dev QLIKE optimum, while the regime-free null sigma sqrt(20) at kappa_b (its own
dev ratio of sums) is about 15% below its own optimum. Line 2 therefore leans towards sigma-tilde, and
line 4 puts both at their QLIKE-optimal levels.

So, beside the declared statistic, four reported-only lines are computed after the read, on the
read's own state and window, by research/trading/read_sensitivity.py model2 (PROSPECTIVE.md,
Amendments 1 and 2); the locked read computes none of them:
1. robustness: the same daily differential with an EWC long-run s.e. (nu = 8) against Student t(8);
2. the layer line: frozen v3's sigma-tilde at the committed kappa_20 against the regime-free null
   kappa_b sigma sqrt(20) (kappa_b fixed on dev, below);
3. the fair-level line: sigma-tilde and EWMA each at its own dev QLIKE-optimal level, k^2 =
   mean(RV / F) over dev stock-days;
4. the fair-level layer line: sigma-tilde at k2_sigma_tilde against the null at k2_null, each its own
   dev QLIKE-optimal level.
Each is reported with the SB(20) and the EWC(8) t. Write-up rules (fixed before any P2-2 window had
closed): a claim that fails EWC(8) at one-sided 0.05 is "claimed by the declared rule; not robust to
the 20-day overlap"; the regime layer is credited only when both layer lines (2 and 4) are negative,
and otherwise the claim is written up as "the edge comes from the robust 126-session scale, not from
the regime layer"; a claim whose fair-level line is not negative is "the edge depends on the level
rule".

companions() checks that its declared line is P2-2's own statistic: it runs prospective.p22 on the same
state, levels and window and raises DeclaredLineMismatch unless diff_mean, diff_se and t agree within
TOL = 1e-12 and n_days is the same.

The levels are fitted here on dev only (2024-01-02..2025-12-31, windows ending by 2025-12-31, the
stock-days of sizing.calibrate) and frozen in config/p22_companions.json. read_sensitivity.py pins
that file and re-fits the levels before it uses them.

Usage: python research/trading/p22_companions.py fit-levels [--write]
       python research/trading/p22_companions.py run --state insample|live|pit --start D --end D [--out FILE]
Windows end by 2026-11-27 only. The states, each with frozen v3's A and s:
- insample: v3's in-sample state probabilities, through 2026-11-23;
- live: the read's kind of state (live.state: model 1 as frozen, the rule features by
  signals.from_live), built on the hash-locked pre-sample inputs: the live snapshot
  live_frozen_20261127.parquet and the backtest's price cache, through 2026-11-27;
- pit: the backtest's point-in-time (quarterly refit) state probabilities (backtest.load_inputs), as
  tests/test_prospective.py::test_p22_itself_on_the_frozen_v3_branch runs p22. The read does not use
  this state.
After the read, research/trading/read_sensitivity.py runs companions() on the read's own state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fearsignal import data, features, frozen, spa
from fearsignal.trading import gates, sizing

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ROOT / "config" / "p22_companions.json"
CALIBRATION = ROOT / "outputs" / "trading" / "sizing_calibration.json"
H = 20
EWC_NU = 8
TOL = 1e-12                              # declared line vs prospective.p22: largest absolute gap
LAST_BEFORE_SAMPLE = pd.Timestamp("2026-11-27")   # prospective.LAST_KNOWN: the run command stops here
LINES = ("declared_P2_2", "layer_line", "fair_level_line", "fair_level_layer_line")


class DeclaredLineMismatch(RuntimeError):
    """The companions' declared line is not P2-2's own statistic on the same inputs."""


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


def check_declared(line: dict, rf, A, s, kappa: dict, kappa_ewma: dict, start, end) -> dict:
    """prospective.p22 (the read's own call) on the same inputs; raise unless ``line`` is it."""
    from fearsignal.trading import prospective
    p = prospective.p22(rf, A, s, kappa, kappa_ewma, start, end)
    gap = {"diff_mean": abs(line["mean"] - p["diff_mean"]), "diff_se": abs(line["se_sb20"] - p["diff_se"]),
           "t": abs(line["t_sb20"] - p["t"])}
    if line["n_days"] != p["n_days"] or not all(g <= TOL for g in gap.values()):     # NaN fails too
        raise DeclaredLineMismatch(f"the declared line is not P2-2's statistic: n_days {line['n_days']} vs "
                                   f"{p['n_days']}, absolute gaps {gap} (tolerance {TOL})")
    return {"P2_2": {k: p[k] for k in ("diff_mean", "diff_se", "t", "n_days")}, "abs_gap": gap, "tolerance": TOL}


def companions(rf, A, s, kappa: dict, kappa_ewma: dict, start, end, levels: dict | None = None) -> dict:
    lv = levels or json.loads(LEVELS.read_text())
    k, ke = float(kappa[str(H)]), float(kappa_ewma[str(H)])
    f_st, f_ew, f_null, y = _panel(rf, A, s, start, end)
    q = lambda f2: sizing.qlike(f2, y)
    declared = (q((k * f_st) ** 2) - q((ke * f_ew) ** 2)).mean(axis=1)
    layer = (q((k * f_st) ** 2) - q((lv["kappa_b"] * f_null) ** 2)).mean(axis=1)
    fair = (q(lv["k2_sigma_tilde"] * f_st ** 2) - q(lv["k2_ewma"] * f_ew ** 2)).mean(axis=1)
    fair_layer = (q(lv["k2_sigma_tilde"] * f_st ** 2) - q(lv["k2_null"] * f_null ** 2)).mean(axis=1)
    out = {"declared_P2_2": _line(declared), "layer_line": _line(layer), "fair_level_line": _line(fair),
           "fair_level_layer_line": _line(fair_layer)}
    out["declared_is_P2_2"] = check_declared(out["declared_P2_2"], rf, A, s, kappa, kappa_ewma, start, end)
    out["regime_layer_credited"] = bool(out["layer_line"]["mean"] < 0 and out["fair_level_layer_line"]["mean"] < 0)
    out["levels"] = lv
    out["window"] = [str(pd.Timestamp(start).date()), str(pd.Timestamp(end).date())]
    return out


def committed_kappas() -> tuple[dict, dict]:
    """P2-2's level factors: the PIT dev calibration (a committed input of the read)."""
    cal = json.loads(CALIBRATION.read_text())
    return cal["kappa"], cal["kappa_ewma"]


def insample_state():
    """(rf, A, s): frozen v3's sigma-tilde inputs on v3's estimation panel (2023-01-03..2026-11-23)
    with v3's in-sample state probabilities, which the read's model-1 state reproduces on dev dates."""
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
    return rf, sm["A"], sm["s"]


def live_state():
    """(rf, A, s): the read's kind of state, built as live.state builds it (model 1 as frozen on model
    1's live panel; the rule features by signals.from_live), on the hash-locked pre-sample inputs: the
    live snapshot protocol.FROZEN_LIVE (no archive) and the backtest's price cache, both through
    2026-11-27. P2-2 on this state is prospective.p22 on the frozen filter's state."""
    from fearsignal import pipeline
    from fearsignal.config import PREREGISTERED_SHA256 as PRE
    from fearsignal.trading import engine, protocol, signals
    protocol.check_inputs()                              # the snapshot and the price cache are hash-locked
    if frozen.committed_spec_hash(frozen.FROZEN_V3_PATH) != PRE["frozen_v3.json"]:
        raise SystemExit("config/frozen_v3.json is not the committed, pre-registered spec")
    spec = json.loads(frozen.FROZEN_V3_PATH.read_text())
    panel, _ = data.live_panel("yahoo", live_path=protocol.FROZEN_LIVE)
    if list(panel.tickers) != list(spec["universe"]):
        raise SystemExit("model 1's live panel is not the frozen v3 universe")
    feat = features.compute(panel)
    ap = pipeline.apply(spec, feat)
    mk, st = pipeline.signal_frames(ap.sig, ap.M_band, ap.Z_band, feat.obs, spec["state_names"], ap.Mpct_band)
    prices = engine.Prices.load()
    if not prices.dates[-1] == feat.obs.dates[-1] == LAST_BEFORE_SAMPLE:
        raise SystemExit(f"the snapshot ends {feat.obs.dates[-1].date()} and the price cache "
                         f"{prices.dates[-1].date()}, not {LAST_BEFORE_SAMPLE.date()}")
    rf = signals.rule_features(signals.from_live(mk, st, feat, prices), feat)
    sm = spec["stock_model"]
    return rf, sm["A"], sm["s"]


def pit_state():
    """(rf, A, s): the backtest's point-in-time state (backtest.load_inputs: the quarterly refits'
    state probabilities on the hash-locked inputs, through 2026-11-27) with frozen v3's A and s. The
    read does not use it: its state is model 1 as frozen (live_state)."""
    from fearsignal.trading import backtest
    rf, _ = backtest.load_inputs()
    sm = json.loads(frozen.FROZEN_V3_PATH.read_text())["stock_model"]
    return rf, sm["A"], sm["s"]


def fit_levels() -> dict:
    """kappa_b (ratio of sums, the committed rule) and the QLIKE-optimal k^2 of sigma-tilde, EWMA and
    the null, on dev, for frozen v3's sigma-tilde with v3's in-sample state probabilities."""
    rf, A, s = insample_state()
    f_st, f_ew, f_null, y = _panel(rf, A, s, *gates.DEV)
    tot = lambda df: float(np.nansum(df.to_numpy()))
    mean = lambda df: float(np.nanmean(df.to_numpy()))
    out = {"kappa_b": float(np.sqrt(tot(y) / tot(f_null ** 2))),
           "k2_sigma_tilde": mean(y / f_st ** 2), "k2_ewma": mean(y / f_ew ** 2), "k2_null": mean(y / f_null ** 2),
           "h": H, "dev": [str(pd.Timestamp(d).date()) for d in gates.DEV], "stock_days": int(y.notna().to_numpy().sum()),
           "fit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "note": "reported-only companions of P2-2 (PROSPECTIVE.md, Amendment 1); fitted on dev only"}
    return out


def run(state: str, start, end) -> dict:
    """The companions on a state before the sample. Windows that reach a sample session are refused:
    on the sample they are computed after the read, by research/trading/read_sensitivity.py."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end > LAST_BEFORE_SAMPLE:
        raise SystemExit(f"the window ends {end.date()}, after {LAST_BEFORE_SAMPLE.date()}: on sample sessions the "
                         f"companions are computed after the read (research/trading/read_sensitivity.py)")
    rf, A, s = {"insample": insample_state, "live": live_state, "pit": pit_state}[state]()
    kappa, kappa_ewma = committed_kappas()
    out = companions(rf, A, s, kappa, kappa_ewma, start, end)
    out["state"] = state
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    fl = sub.add_parser("fit-levels", help="fit the dev levels (dev data only)")
    fl.add_argument("--write", action="store_true", help="write config/p22_companions.json")
    rn = sub.add_parser("run", help="the companions on a pre-sample state and window")
    rn.add_argument("--state", required=True, choices=["insample", "live", "pit"])
    rn.add_argument("--start", required=True)
    rn.add_argument("--end", required=True)
    rn.add_argument("--out", default=None, help="also write the result to this file")
    a = ap.parse_args()
    if a.cmd == "fit-levels":
        lv = fit_levels()
        if a.write:
            LEVELS.write_text(json.dumps(lv, indent=1) + "\n")
        print(json.dumps(lv, indent=1))
    else:
        res = run(a.state, a.start, a.end)
        text = json.dumps(res, indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n")
        print(text)
