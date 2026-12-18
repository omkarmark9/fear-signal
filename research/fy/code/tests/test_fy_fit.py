"""LIVE_LETF 19.1 T13 and T17: the DEV fit recovers simulated dynamics, and every data read of fy_fit and fy_calib
stays on or before 2018-12-31 (a tripwire on a synthetic data tree). Synthetic data only."""
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fy_calib as CAL
import fy_fit as FF
import fy_model as M
import fy_model_helpers as HP
import guard
import letf_data as LD

DEV_END = pd.Timestamp("2018-12-31")


# ------------------------------------------------------------------------------------------------ T13 recovery

def _udata(key: str, R: np.ndarray, rfd: float, group: str = "single") -> FF.UData:
    n = len(R)
    z = np.zeros(n, dtype=bool)
    return FF.UData(key=key, group=group, dates=pd.bdate_range("2002-01-02", periods=n).to_numpy(), R=R,
                    G=np.full(n, np.nan), LH=np.full(n, np.nan), LL=np.full(n, np.nan), rfd=np.full(n, rfd),
                    react=z.copy(), react_known=z.copy(), masked=z.copy(), open_ok=z.copy(), n_valid_close=n,
                    src="sim", symbols=[key])


def test_t13_recovery_at_dev_lengths():
    """The single group's calibration fit had 57 names over 2002-2006 (about 46,000 likelihood name-days): simulate
    40 names x 1,250 sessions of the component GJR with FHS shocks, refit by the production QML, and find every one
    of (alpha, gamma, beta, phi) within 2 clustered standard errors of the truth."""
    pool = M.make_test_params(0).pools["grp:single"]
    truth = np.array([0.025, 0.05, 0.90, 0.008])
    rf_d = 0.03 / 360
    R = HP.gjr_simulate(40, 1250, *truth, pool, seed=20261218, rf_d=rf_d, h0=4e-4)
    rows = [_udata(f"S{i:02d}", R[i], rf_d) for i in range(len(R))]
    S = FF.stack(rows)
    kt = FF._ktab(pool)
    pi = M.pool_pi(pool)
    fit = FF.qml(S, pi, kt)
    se = FF.qml_se(fit["theta"], S, pi, kt)
    assert fit["nobs"] == 40 * (1250 - FF.WARMUP)
    names = ("alpha", "gamma", "beta", "phi")
    for j, nm in enumerate(names):
        s = se["se"][nm]
        assert s is not None and s > 0, (nm, se)
        assert abs(fit["theta"][j] - truth[j]) <= 2 * s, (nm, fit["theta"][j], truth[j], s)
    assert fit["theta"][0] + fit["theta"][1] * pi + fit["theta"][2] <= FF.RHO_MAX + 1e-12


def test_t13_stack_start_values_and_masks():
    rng = np.random.default_rng(3)
    R = rng.normal(0, 0.01, 400)
    R[5] = np.nan
    u = _udata("X", R, 1e-4)
    u.react[[1, 2]] = True
    u.masked[300:320] = True
    S = FF.stack([u, _udata("Y", R[:300].copy(), 1e-4)])
    normal = np.isfinite(R) & ~u.react
    assert S.h0[0] == pytest.approx(float(np.mean(R[normal][:60] ** 2)))
    assert not S.llm[0, :FF.WARMUP].any() and not S.llm[0, 300:320].any() and S.llm[0, 320]
    assert np.isnan(S.R[1, 300:]).all() and not S.llm[1, 300:].any()           # padding is outside the likelihood
    with pytest.raises(FF.FitError):
        FF.stack([_udata("Z", R[:50].copy(), 1e-4)])


# --------------------------------------------------------------------------------- T17 synthetic tree + tripwire

KEYS = {"TB1": "broad", "TB2": "broad", "TS1": "sector", "AAAA": "single", "BBBB": "single"}
ETF = {"TB1": "TB1E", "TB2": "TB2E", "TS1": "TS1E"}


def _reports(dates: pd.DatetimeIndex, sym: str, rng) -> list:
    """Quarterly reports 2004-2018 with am, pm and one unknown timing."""
    out = []
    for y in range(2004, 2019):
        for m, day in ((1, 25), (4, 24), (7, 23), (10, 22)):
            d = pd.Timestamp(y, m, day)
            d = dates[dates.searchsorted(d)]
            t = "am" if (y + m) % 2 else "pm"
            if y == 2009 and m == 4:
                t = ""
            out.append({"symbol": sym, "report_date": str(d.date()), "stamp_et": f"{d.date()} 16:05" if t == "pm"
                        else (f"{d.date()} 07:00" if t == "am" else f"{d.date()} 00:00"), "timing": t})
    return out


def _path(rng, n, vol, jumps=None):
    h = np.empty(n)
    r = np.empty(n)
    v = vol ** 2
    for t in range(n):
        h[t] = v
        r[t] = math.sqrt(v) * rng.standard_t(6) * math.sqrt(4 / 6)
        v = vol ** 2 * 0.05 + 0.07 * r[t] ** 2 + 0.88 * v
    if jumps is not None:
        r[jumps] += rng.normal(0, 5 * vol, int(jumps.sum()))
    return 50.0 * np.exp(np.cumsum(r))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A private data tree 2004-01-02 .. 2019-06-28 (HOLDOUT rows included, so an unbounded read would trip the
    guard): bars of ^GSPC, three 1x ETFs (two broad keys, one sector key) and two stocks, rates, VIX, the costs and
    universe tables and the DEV earnings table."""
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2004-01-02", "2019-06-28")
    n = len(dates)
    bars = tmp_path / "bars"
    HP.write_bars(bars, "^GSPC", dates, _path(rng, n, 0.011), rng)
    for k, e in ETF.items():
        HP.write_bars(bars, e, dates, _path(rng, n, 0.012 if k != "TS1" else 0.017), rng)
    iso = [str(t.date()) for t in dates]
    earn = []
    for s in ("AAAA", "BBBB"):
        reps = _reports(dates, s, rng)
        earn += reps
        jumps = np.zeros(n, dtype=bool)
        for r in reps:
            for c in M.reaction_sessions(r["report_date"], r["timing"], iso):
                jumps[iso.index(c)] = True
        HP.write_bars(bars, s, dates, _path(rng, n, 0.02, jumps), rng)
    b = pd.read_parquet(bars / "AAAA.parquet")                       # one split (the price series is continuous)
    b.loc[b["date"] == pd.Timestamp("2010-06-15"), "split"] = 2.0
    b.to_parquet(bars / "AAAA.parquet", index=False)
    pd.DataFrame({"date": dates, "rf": 0.02, "source": "toy"}).to_parquet(tmp_path / "rates.parquet", index=False)
    vix = 15.0 * np.exp(np.cumsum(rng.normal(0, 0.03, n)) * 0.2)
    for i in rng.choice(np.arange(300, n), 25, replace=False):
        vix[i:i + 5] *= 1.6
    pd.DataFrame({"date": dates, "vix": vix, "vix3m": vix * 1.05, "vxn": vix * 1.2}).to_parquet(
        tmp_path / "vix.parquet", index=False)
    res = tmp_path / "results"
    res.mkdir()
    costs = pd.DataFrame([
        ("TB1_L+3", "TB1", 3, "a_broad", 0.012, "TB1U", "c_fit_dev", 0.0115),
        ("TB1_L-3", "TB1", -3, "a_broad", 0.016, "TB1D", "prior", np.nan),
        ("TB2_L+2", "TB2", 2, "a_broad_other", 0.010, "TB2U", "c_fit_dev", 0.0098),
        ("TS1_L+3", "TS1", 3, "b_sector", 0.013, "TS1U", "c_fit_dev", 0.0131),
        ("AAAA_L+2", "AAAA", 2, "c_single", 0.012, "AAU", "prior", np.nan),
        ("AAAA_L-2", "AAAA", -2, "c_single", 0.014, "AAD", "prior", np.nan),
        ("BBBB_L+2", "BBBB", 2, "c_single", 0.012, "BBU", "prior", np.nan),
    ], columns=["file", "underlying", "L", "group", "cost", "funds", "own_basis", "c_own"])
    costs.to_csv(res / "letf_costs.csv", index=False)
    pd.DataFrame({"ticker": ["TB1U", "TB1D", "TB2U", "TS1U", "AAU", "AAD", "BBU"],
                  "expense_ratio": [0.0095, 0.0095, 0.0089, 0.0095, 0.0115, 0.0115, 0.0115],
                  "underlying_key": ["TB1", "TB1", "TB2", "TS1", "AAAA", "AAAA", "BBBB"],
                  "leverage": [3, -3, 2, 3, 2, -2, 2]}).to_csv(res / "letf_universe.csv", index=False)
    pd.DataFrame(earn).to_csv(res / "fy_earnings_dev.csv", index=False)
    (res / "fy_earnings_dev.json").write_text(json.dumps({"names": ["AAAA", "BBBB"],
                                                          "masked_name_years": {"BBBB": [2011]}}))
    for nm, v in (("BARS", bars), ("SYNTH", tmp_path / "synth"), ("RATES_PARQUET", tmp_path / "rates.parquet"),
                  ("VIX_PARQUET", tmp_path / "vix.parquet"), ("MANIFEST", tmp_path / "manifest.json"),
                  ("UNIVERSE_CSV", res / "letf_universe.csv"), ("_MASTER", {}), ("BAR_REPAIRS", {})):
        monkeypatch.setattr(LD, nm, v)
    for k, e in ETF.items():
        monkeypatch.setitem(LD.UNDERLYINGS, k, dict(name=f"toy {k}", price=None, tr=e, etf=e))
    for nm, v in (("COSTS_CSV", res / "letf_costs.csv"), ("UNIVERSE_CSV", res / "letf_universe.csv"),
                  ("TRACKING_CSV", res / "letf_tracking.csv"), ("EARN_CSV", res / "fy_earnings_dev.csv"),
                  ("EARN_JSON", res / "fy_earnings_dev.json"), ("CALIB_PREFIX", res / "fy_calib_params")):
        monkeypatch.setattr(FF, nm, v)
    for nm in ("CALIB_JSON", "CALIB_NPZ", "CALIB_SHA", "OUT_JSON", "OUT_TABLES"):
        monkeypatch.setattr(CAL, nm, res / Path(getattr(CAL, nm)).name)
    monkeypatch.setattr(CAL, "RV_CUTS_CSV", res / "no_cuts.csv")
    monkeypatch.setattr(CAL, "ROWS_DIR", tmp_path / "fy_calib")
    for nm in ("PARAMS_JSON", "PARAMS_NPZ", "PARAMS_SHA"):
        monkeypatch.setattr(M, nm, res / Path(getattr(M, nm)).name)
    return {"tmp": tmp_path, "res": res, "dates": dates}


class Tripwire:
    """Records every guard.check_window call and every guarded-loader call (with its requested end)."""
    LOADERS = ("load_bars", "load_rates", "load_vix", "load_synth", "load_underlying", "universe")

    def __init__(self, monkeypatch):
        self.calls = []
        orig = guard.check_window

        def check_window(end, *a, **k):
            self.calls.append({"fn": "check_window", "end": pd.Timestamp(end), "start": k.get("start"),
                               "live_forward": bool(k.get("live_forward", False))})
            return orig(end, *a, **k)

        monkeypatch.setattr(guard, "check_window", check_window)
        for name in self.LOADERS:
            f = getattr(LD, name)
            sig = inspect.signature(f)

            def wrap(*a, _f=f, _sig=sig, _name=name, **k):
                b = _sig.bind(*a, **k)
                b.apply_defaults()
                ar = b.arguments
                end = ar.get("asof", DEV_END) if _name == "universe" else ar.get("end")
                self.calls.append({"fn": _name, "end": None if end is None else pd.Timestamp(end),
                                   "start": ar.get("start"), "live_forward": bool(ar.get("live_forward", False))
                                   or bool(ar.get("current", False)), "args": a[:1]})
                return _f(*a, **k)

            monkeypatch.setattr(LD, name, wrap)

    def violations(self) -> list:
        return [c for c in self.calls if c["live_forward"] or c["end"] is None or c["end"] > DEV_END]

    def fns(self) -> set:
        return {c["fn"] for c in self.calls}


def _fast_qml(monkeypatch):
    """The tripwire is about data access: the optimizer is replaced by a fixed in-bounds estimate (T13 tests it)."""
    def qml(S, pi, kfun, starts=FF.STARTS):
        nobs = int(FF.row_loglik(FF.STARTS[0], S, pi, kfun)[1].sum())
        return {"theta": np.array([0.03, 0.08, 0.86, 0.012]), "obj": 0.0, "success": True, "message": "stub",
                "nit": 0, "x0": list(FF.STARTS[0]), "nobs": nobs, "loglik": 0.0}

    monkeypatch.setattr(FF, "qml", qml)
    monkeypatch.setattr(FF, "qml_se", lambda th, S, pi, k: {"se": {}, "free": [], "note": "stub"})


def test_t17_tripwire_sees_a_holdout_read(tree, monkeypatch):
    tw = Tripwire(monkeypatch)
    with pytest.raises(guard.HoldoutLocked):
        LD.load_bars("^GSPC")                                     # unbounded: returns 2019 rows -> refused
    assert tw.violations() and tw.calls[0]["fn"] == "load_bars"
    assert not Path(guard.FINALISTS_PATH).exists()


def test_t17_fit_and_study_read_nothing_after_2018(tree, monkeypatch):
    tw = Tripwire(monkeypatch)
    _fast_qml(monkeypatch)
    # a fit window past DEV is refused before any read
    with pytest.raises(FF.FitError):
        FF.fit("2019-01-02", log=lambda *_: None, keys=KEYS)
    assert tw.calls == []
    # the final fit's window (through 2018-12-31) on the synthetic tree, written and registered
    res = FF.fit(str(DEV_END.date()), log=lambda *_: None, keys=KEYS)
    doc = res["doc"]
    assert doc["meta"]["through"] == "2018-12-31" and doc["meta"]["synthetic"] is False
    assert all(w[1] <= "2018-12-31" for w in doc["meta"]["fit_windows"].values())
    assert {r["symbol"] for r in doc["meta"]["input_files"] if r["kind"] == "bars"} == \
        {"^GSPC", "TB1E", "TB2E", "TS1E", "AAAA", "BBBB"}
    assert all(r.get("last") is None or r["last"] <= "2018-12-31" for r in doc["meta"]["input_files"])
    res_dir = tree["res"]
    P = FF.write_paths(res, res_dir / "p.json", res_dir / "p.npz", res_dir / "p.sha256", register=True)
    assert P.doc["groups"]["sector"]["dynamics_from"] == "broad"   # fewer than 5,000 name-days
    # the calibration study and its evaluation on the same tree (in-process, one worker)
    st = CAL.run_study(every=5, workers=1, max_origins=3, params_paths=(res_dir / "p.json", res_dir / "p.npz",
                                                                       res_dir / "p.sha256"),
                       rows_dir=tree["tmp"] / "rows")
    rows = CAL.load_rows(st["rows_dir"])
    assert len(rows) > 0 and set(rows["underlying_key"]) == set(KEYS)
    assert pd.to_datetime(rows["origin"]).max() <= DEV_END
    ev = CAL.evaluate(st)
    CAL.write_results(st, ev)
    assert CAL.OUT_JSON.exists() and CAL.OUT_JSON.parent == res_dir
    g5 = CAL.g5(P.doc, recheck=True)
    assert g5["pass"], g5
    # the record
    bad = tw.violations()
    assert not bad, bad[:5]
    assert {"check_window", "load_bars", "load_rates", "load_vix", "load_underlying"} <= tw.fns()
    assert {c["args"][0] for c in tw.calls if c["fn"] == "load_underlying"} == set(KEYS)
    assert all(c["end"] <= DEV_END for c in tw.calls if c["fn"] == "check_window")
    assert not Path(guard.FINALISTS_PATH).exists() and not Path(guard.HOLDOUT_LOG).exists()
    assert not (Path(M.RESULTS) / "FINALISTS.json").exists()
    assert not M.PARAMS_JSON.exists()                              # nothing frozen by the study


def test_t17_load_series_rules(tree):
    rates = LD.load_rates(end=DEV_END)
    reports = FF.load_reports()
    masks, names = FF.load_masks()
    u = FF.load_series("AAAA", "single", "2018-12-31", rates, reports, masks, names)
    iso = [str(pd.Timestamp(t).date()) for t in u.dates]
    assert iso[0] == "2004-01-02" and iso[-1] == "2018-12-31"
    for rd, tm in reports["AAAA"]:
        for c in M.reaction_sessions(rd, tm, iso):
            i = iso.index(c)
            assert u.react[i]
            assert u.react_known[i] == (tm in ("am", "pm"))
    i = iso.index("2010-06-15")                                    # the split session and the next: no pool open
    assert not u.open_ok[i] and not u.open_ok[i + 1]
    assert not u.pool_ok[:FF.WARMUP].any()
    assert not (u.pool_ok & u.react).any()
    v = FF.load_series("BBBB", "single", "2018-12-31", rates, reports, masks, names)
    yrs = pd.DatetimeIndex(v.dates).year
    assert v.masked[yrs == 2011].all() and not v.masked[yrs != 2011].any()
    w = FF.load_series("TB1", "broad", "2006-12-29", rates, reports, masks, names)
    assert str(pd.Timestamp(w.dates[-1]).date()) == "2006-12-29" and not w.react.any() and not w.masked.any()
    assert w.n_valid_close == int(np.isfinite(w.R).sum()) < FF.ENOUGH and not w.enough     # 2004-2006: < 1,000
