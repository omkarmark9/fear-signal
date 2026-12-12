"""Amendment A11 checks for the events reaction scale C3b and the EV-M2 validation fix (track T2; run:
python -m research.edge.tests_a11_events). Synthetic inputs only; no network, no market data.

Identity checks: A10's code (commit PRE_A11, the A10 commit A11 starts from) is loaded verbatim from git into a
private module name and run on the same inputs; a check whose old code cannot be loaded says so in its result.

1. idio_sds equals a direct two-factor OLS (with intercept, ddof 1) on the trailing 252 sessions at sampled dates; the
   63-session residual sd uses the 252-session betas; a pure-factor name has ~0 idiosyncratic vol; a factor with no
   base-session return (its last bar before the base session) leaves that session out of every window.
2. add_idio (the session before the reaction; total-sd fallback with flag), fit_scale_c3b (= a direct OLS of
   log(|r| + 1e-4) on the idiosyncratic sds; recovers known elasticities; clips to [0, 1]); apply_scale_c3b agrees
   with scale_now(kind c3b); scale_now never mixes idiosyncratic and total sds; C1 and P0 are unchanged.
3. window_logdensity_rb: integrates to 1, matches a Gaussian case in closed form, its PIT matches the simulated CDF,
   its seed noise is far below a Silverman KDE's; window_rb_parts reproduces window_logret for every variant.
4. fit_move: C3b in production; the C1 challenger's objects equal A10's production fit bit for bit.
5. move_rows on a synthetic panel: `other` (other_name C1) equals A10's model bit for bit on R_q*, E_absR and
   straddle_move; market, method, flags and exit_day are A10's; the non-event window components
   (E_absR_nonevent_part, nonevent_vol_ann) are A10's bit for bit; the C3b model differs where the idiosyncratic sds
   differ from the total sds; idio_stale and idio_fallback are flagged / noted.
6. idio_stale_of: the factors' last valid closes against the base session.
7. (integration, D-T2) end to end from a record bars file (events.load_bars, as a run reads it): SPY's base-session
   bar missing -> idio_stale:SPY:<date> on every move row and idio sds computed without the base session (C3b still in
   use); SMH absent from the file -> no error, idio_stale:SMH:none, every fit reaction and every event on the total-sd
   fallback (noted idio_fallback), so the C3b model equals the C1 challenger exactly.
"""
from __future__ import annotations

import atexit
import copy
import importlib.util
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import events, livedata
from .tests_a10_models import _move_events
from .tests_events import _check_horizons, _row_ctx

PRE_A11 = "a302579"          # A10 as integrated, its final head (the commit A11 starts from): A10's code for the identity checks
# A10's code is looked up in this order (A11 fixes after verification, D-V5): the sandbox head a302579, production's
# A10 squash commit 7abf996, then A10's research/edge tree itself (287e59c0..., the same tree in both repositories).
# When none is available the identity checks FAIL: they never pass as skipped.
A10_BASES = ((PRE_A11, "research/edge/"), ("7abf996", "research/edge/"), ("287e59c0f66d112f8aa0a46f70fb5a9fe9db6520", ""))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_BASE: dict = {}


def _a10_source(rel: str) -> tuple[str, str]:
    """(A10's research/edge/<rel>, the object it was read from), trying A10_BASES in order; raises AssertionError when
    none is available (the identity checks fail, never skip)."""
    tried = []
    for obj, prefix in A10_BASES:
        try:
            return subprocess.run(["git", "-C", str(ROOT), "show", f"{obj}:{prefix}{rel}"], capture_output=True,
                                  text=True, check=True, timeout=60).stdout, obj
        except Exception as ex:
            tried.append(f"{obj}: {type(ex).__name__}")
    raise AssertionError(f"A10's code ({rel}) is not available from {tried}: the A10 identity checks cannot run")


def base_a10(rel: str):
    """research/edge/<rel> as of A10 (A10_BASES), imported as research.edge._pre_a11_<stem> from a temporary package
    folder whose data/ and results/ are links to this checkout's. Raises AssertionError when A10's code is not
    available (D-V5: an identity check never passes as skipped)."""
    if rel in _BASE:
        return _BASE[rel]
    src, _obj = _a10_source(rel)
    mod, name = None, f"research.edge._pre_a11_{Path(rel).stem}"
    try:
        td = Path(tempfile.mkdtemp(prefix="a11_pre_"))
        atexit.register(shutil.rmtree, td, True)
        pkg = td / "research" / "edge"
        pkg.mkdir(parents=True)
        (td / "data").symlink_to(ROOT / "data", target_is_directory=True)
        (pkg / "results").symlink_to(HERE / "results", target_is_directory=True)
        (pkg / rel).write_text(src)
        spec = importlib.util.spec_from_file_location(name, pkg / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    except Exception as ex:
        sys.modules.pop(name, None)
        raise AssertionError(f"A10's {rel} ({_obj}) could not be imported: {type(ex).__name__}: {ex}") from ex
    _BASE[rel] = mod
    return mod


def _direct_idio(y, a, b, t, win=252, win_s=63):
    """Direct two-factor OLS with intercept on the trailing window ending at t (rows with any NaN dropped): the
    residual sd (ddof 1) and the 63-session residual sd with the 252-session betas."""
    w = slice(t - win + 1, t + 1)
    yy, aa, bb = y[w], a[w], b[w]
    ok = np.isfinite(yy) & np.isfinite(aa) & np.isfinite(bb)
    X = np.column_stack([np.ones(ok.sum()), aa[ok], bb[ok]])
    coef = np.linalg.lstsq(X, yy[ok], rcond=None)[0]
    res = yy[ok] - X @ coef
    sdl = math.sqrt(np.sum(res ** 2) / (ok.sum() - 1))
    w6 = slice(t - win_s + 1, t + 1)
    u = y[w6] - coef[1] * a[w6] - coef[2] * b[w6]
    u = u[np.isfinite(u)]
    return sdl, float(u.std(ddof=1))


def test_idio_sds():
    rng = np.random.default_rng(3)
    T = 700
    idx = pd.bdate_range("2021-01-04", periods=T)
    f1 = pd.Series(rng.normal(0, 0.01, T), index=idx)
    f2 = pd.Series(0.8 * f1.to_numpy() + rng.normal(0, 0.008, T), index=idx)
    b1 = np.linspace(0.5, 1.5, T)                                  # drifting betas
    eps = rng.normal(0, 0.015, T) * np.where(np.arange(T) > 600, 2.0, 1.0)
    y = pd.Series(0.0002 + b1 * f1.to_numpy() + 0.7 * f2.to_numpy() + eps, index=idx)
    y.iloc[[100, 250, 400]] = np.nan                               # masked event days
    pure = pd.Series(1.2 * f1.to_numpy() - 0.3 * f2.to_numpy(), index=idx)
    sd_i, sdl_i = events.idio_sds(pd.DataFrame({"Y": y, "P": pure}), f1, f2)
    for t in (300, 450, 620, 699):
        sdl_d, sd_d = _direct_idio(y.to_numpy(), f1.to_numpy(), f2.to_numpy(), t)
        assert abs(sdl_i["Y"].iloc[t] - sdl_d) < 1e-10 and abs(sd_i["Y"].iloc[t] - sd_d) < 1e-10, t
    assert np.isnan(sdl_i["Y"].iloc[120])                          # fewer than 150 joint observations
    assert np.nanmax(sdl_i["P"].to_numpy()) < 1e-5                 # no idiosyncratic part
    assert sd_i["Y"].iloc[-1] > 1.6 * sdl_i["Y"].iloc[590]         # residual vol doubled in the last 100 sessions
    # a factor without a base-session return (its last bar is before the base session): the base session is left
    # out of every window, so the base-session idio sds are the direct OLS on the window without that day
    f1s = f1.copy()
    f1s.iloc[-1] = np.nan
    sd_s, sdl_s = events.idio_sds(pd.DataFrame({"Y": y}), f1s, f2)
    sdl_d, sd_d = _direct_idio(y.to_numpy(), f1s.to_numpy(), f2.to_numpy(), T - 1)
    assert abs(sdl_s["Y"].iloc[-1] - sdl_d) < 1e-10 and abs(sd_s["Y"].iloc[-1] - sd_d) < 1e-10
    assert sdl_s["Y"].iloc[-1] != sdl_i["Y"].iloc[-1]
    assert np.array_equal(sdl_s["Y"].iloc[:-1].to_numpy(), sdl_i["Y"].iloc[:-1].to_numpy(), equal_nan=True)
    return {"ok": True, "stale_factor_last_sdl": (round(float(sdl_s["Y"].iloc[-1]), 6), round(sdl_d, 6))}


def test_c3b_fit_scale_now():
    idx = pd.bdate_range("2023-01-02", periods=30)
    sdi = pd.DataFrame({"AAA": np.linspace(0.01, 0.02, 30), "BBB": np.nan}, index=idx)
    zi = events.add_idio(pd.DataFrame({"react": [idx[10], idx[20]], "ticker": ["AAA", "BBB"], "r": [0.05, -0.04],
                                       "sd": [0.03, 0.04], "sdl": [0.025, 0.035]}), sdi, sdi * 1.1)
    assert abs(zi["sd_i"].iloc[0] - sdi.at[idx[9], "AAA"]) < 1e-15 and not zi["idio_fallback"].iloc[0]
    assert abs(zi["sdl_i"].iloc[0] - 1.1 * sdi.at[idx[9], "AAA"]) < 1e-15
    assert zi["idio_fallback"].iloc[1] and zi["sd_i"].iloc[1] == 0.04 and zi["sdl_i"].iloc[1] == 0.035
    zo = events.add_idio(pd.DataFrame({"react": [idx[10]], "ticker": ["CCC"], "r": [0.01], "sd": [0.02],
                                       "sdl": [0.02]}), pd.DataFrame(), pd.DataFrame())
    assert zo["idio_fallback"].iloc[0] and zo["sd_i"].iloc[0] == 0.02          # no idio frame at all: fallback
    rng = np.random.default_rng(5)
    n = 20000
    sdl_i = np.exp(rng.normal(np.log(0.02), 0.4, n))
    rat = np.exp(rng.normal(0, 0.25, n))
    s = np.exp(0.55 * np.log(sdl_i) + 0.3 * np.log(rat))
    zz = pd.DataFrame({"r": s * rng.standard_t(5, n), "sdl_i": sdl_i, "sd_i": sdl_i * rat})
    g1, g2 = events.fit_scale_c3b(zz)
    X = np.column_stack([np.ones(n), np.log(sdl_i), np.log(rat)])
    b = np.linalg.lstsq(X, np.log(np.abs(zz["r"].to_numpy()) + 1e-4), rcond=None)[0]
    assert abs(g1 - b[1]) < 1e-12 and abs(g2 - b[2]) < 1e-12
    assert abs(g1 - 0.55) < 0.05 and abs(g2 - 0.3) < 0.05, (g1, g2)      # the +1e-4 attenuates slightly
    # C3b is C1's regression on the idiosyncratic sds
    assert (g1, g2) == events.fit_scale_c1(zz.rename(columns={"sd_i": "sd", "sdl_i": "sdl"}))
    zb = events.apply_scale_c3b(zz.iloc[:5], g1, g2)
    sc = {"kind": "c3b", "g1": g1, "g2": g2}
    for i in range(5):
        x = zz.iloc[i]
        s_now = events.scale_now(0.05, 0.04, sc, sd_i_now=x["sd_i"], sdl_i_now=x["sdl_i"])
        assert abs(s_now - zb["s"].iloc[i]) < 1e-12 and abs(zb["z"].iloc[i] * zb["s"].iloc[i] - x["r"]) < 1e-15
    z3 = zz.assign(r=np.exp(1.5 * np.log(sdl_i) - 0.5 * np.log(rat)) * rng.standard_t(5, n))
    assert events.fit_scale_c3b(z3) == (1.0, 0.0)                         # clipped to [0, 1]
    # scale_now kinds: c3b on the idio sds; total sds with the same g's when either idio sd is unusable (never mixed)
    sd, sdl = 0.04, 0.03
    c1 = events.scale_now(sd, sdl, {"kind": "c1", "g1": 0.6, "g2": 0.3})
    assert abs(c1 - math.exp(0.6 * math.log(sdl) + 0.3 * math.log(sd / sdl))) < 1e-15
    p0 = events.scale_now(sd, sdl, {"kind": "p0", "beta": 0.284})
    assert abs(p0 - math.exp(0.716 * math.log(sdl) + 0.284 * math.log(sd))) < 1e-15
    b3 = {"kind": "c3b", "g1": 0.6, "g2": 0.3}
    assert abs(events.scale_now(sd, sdl, b3, sd_i_now=0.02, sdl_i_now=0.025)
               - math.exp(0.6 * math.log(0.025) + 0.3 * math.log(0.8))) < 1e-15
    for bad in ((0.02, float("nan")), (float("nan"), 0.025), (0.0, 0.025), (0.02, -1.0), (None, None)):
        assert events.scale_now(sd, sdl, b3, sd_i_now=bad[0], sdl_i_now=bad[1]) == c1, bad
    assert "C3b (production, A11)" in events.scale_text(b3, 0.284, {"g1": 0.597, "g2": 0.296})
    assert "challenger C1" in events.scale_text(b3, 0.284, {"g1": 0.597, "g2": 0.296})
    return {"ok": True, "g": (round(g1, 3), round(g2, 3))}


def test_window_density_rb():
    rng = np.random.default_rng(4)
    pool = events.KDE(rng.standard_t(4, 1500) * 0.8)
    zp = events.ZPred(rng.normal(0, 1.2, 12), pool, events.live_weight(12), pool.cdf(events.ZPred.GRID))
    dens_g, cdf_g = events.mixture_grid(zp)
    s_ev, d = 0.06, 0.004
    y = rng.normal(-0.002, 0.05, 6000)                     # stand-in for x_non - comp
    xs = np.linspace(-0.8, 0.8, 1601)
    lp = np.array([events.window_logdensity_rb(x, zp, s_ev, y, d, dens_g, cdf_g)[0] for x in xs])
    mass = np.trapezoid(np.exp(lp), xs)
    assert abs(mass - 1) < 2e-3, mass
    zg = events.ZPred(None, events.KDE(rng.standard_normal(4000)), 0.0)
    dg, cg = events.mixture_grid(zg)
    yy = rng.normal(0.01, 0.04, 200000)
    for x in (-0.08, 0.0, 0.1):                         # Gaussian case: X ~ N(d + m, s^2 + v)
        lg, pit = events.window_logdensity_rb(x, zg, 0.05, yy, d, dg, cg)
        sd_x = math.sqrt(0.05 ** 2 + 0.04 ** 2)
        assert abs(lg - stats.norm.logpdf(x, d + 0.01, sd_x)) < 0.03, (x, lg)
        assert abs(pit - stats.norm.cdf(x, d + 0.01, sd_x)) < 0.006
    x0 = 0.35
    rb, kde, pits = [], [], []
    for sd_ in range(20):
        r2 = np.random.default_rng(100 + sd_)
        yk = r2.normal(-0.002, 0.05, 2000)
        lg, p_ = events.window_logdensity_rb(x0, zp, s_ev, yk, d, dens_g, cdf_g)
        rb.append(lg)
        sims = s_ev * zp.sample(r2, 2000) + yk + d
        hb = events.silverman(sims)
        kde.append(math.log(max(float(np.mean(np.exp(-0.5 * ((x0 - sims) / hb) ** 2))) / (hb * math.sqrt(2 * math.pi)),
                                1e-300)))
        pits.append((p_, float(np.mean(sims <= x0))))
    assert np.std(rb) < 0.25 * np.std(kde), (np.std(rb), np.std(kde))
    assert abs(np.mean([a for a, _ in pits]) - np.mean([b for _, b in pits])) < 0.01
    # window_rb_parts: x_ev + y + d is window_logret for each variant (the RB density's location is the forecast's)
    zpd = events.ZPred(None, pool, 0.0, pool.cdf(events.ZPred.GRID))
    sig = events.nonevent_scale_path(0.03, 0.025, 0.98, 9)
    e = np.clip(np.random.default_rng(6).standard_t(5, 3000) * math.sqrt(3 / 5), -8, 8)
    x_ev, x_non, comp = events.window_draws(np.random.default_rng(7), zpd, 0.06, sig, e, 4000)
    mom = events.e_moments(e)
    sd_e = math.sqrt(mom[0])
    for var, (xn_, c_) in (("norm", (x_non, comp)), ("comp", (x_non, comp)),
                           ("unit", (x_non / sd_e, events.cumulant_comp(mom, sig, sd_e)))):
        y_, d_ = events.window_rb_parts(var, x_ev, xn_, c_, 10, 0.08)
        assert np.allclose(x_ev + y_ + d_, events.window_logret(var, x_ev, xn_, c_, 10, 0.08), rtol=0, atol=1e-13), var
    return {"ok": True, "mass": round(float(mass), 5), "sd_rb_vs_kde": (round(float(np.std(rb)), 4),
                                                                        round(float(np.std(kde)), 4))}


# ----------------------------------------------------------------------------- 4-6: fit_move and move_rows

def _panel(seed=31):
    """Synthetic closes 2021-01..2026-12-10 for SPY, SMH, six universe names and AAA, BBB (two factors plus an
    idiosyncratic part each; AAA's idio vol doubles in its last 60 sessions), with quarterly reactions; returns
    (closes, reaction frame) for events.standardize."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", "2026-12-10")
    T = len(idx)
    f1 = rng.normal(0.0003, 0.011, T)
    f2 = 1.1 * f1 + rng.normal(0, 0.009, T)
    names = livedata.universe()[:6] + ["AAA", "BBB"]
    cols = {"SPY": f1, "SMH": f2}
    ev = []
    for j, nm in enumerate(names):
        b1, b2 = 0.4 + 0.15 * j, 0.6 - 0.05 * j
        iv = 0.008 + 0.002 * j
        eps = rng.standard_t(5, T) * iv * math.sqrt(3 / 5) * np.where((nm == "AAA") & (np.arange(T) >= T - 60), 2.0, 1.0)
        r = b1 * f1 + b2 * f2 + eps
        for k in range(60 + 7 * j, T - 2, 63):
            r[k] += rng.normal(0, 6 * iv)              # the reaction
            ev.append({"ticker": nm, "report_date": idx[k], "react": idx[k], "timing": "am", "untimed": False})
        cols[nm] = r
    cl = pd.DataFrame({k: 50.0 * np.exp(np.cumsum(v)) for k, v in cols.items()}, index=idx)
    return cl, pd.DataFrame(ev)


def _ctx(st, fit, a10: bool, iv_pre=None, idio_stale=None):
    ctx = _row_ctx()
    ctx.update(std=st, zown=fit["zown"], zpool=fit["zpool"], zpool_grid=fit["zpool_grid"], eb=fit["eb"],
               live_w=fit["live_w"], n_pool=fit["n_pool"], beta=fit["beta"], phi=0.98, e_per={}, r_f=0.04,
               e_pool=np.clip(np.random.default_rng(5).standard_t(5, 4000) * math.sqrt(3 / 5), -8, 8),
               close={"AAA": 100.0, "BBB": 100.0}, stale={}, iv_pre=iv_pre or {})
    if a10:
        ctx.update(scale=fit["scale"], p0=fit["p0"])
    else:
        ctx.update(scale=fit["scale"], c1=fit["c1"], idio_now=fit["idio_now"], idio_stale=idio_stale)
    return ctx


def test_fit_move_c3b_and_c1_identity():
    cl, ev = _panel()
    st = events.standardize(cl, ev)
    mv = events.fit_move(st, [])
    uni = set(livedata.universe())
    zf = st["z"][st["z"]["react"] <= events.FIT_END]
    sd_i, sdl_i = events.idio_sds(st["r_ex"], st["r"]["SPY"], st["r"]["SMH"])
    zfi = events.add_idio(zf, sd_i, sdl_i)
    h = events.fit_scale_c3b(zfi[zfi["ticker"].isin(uni)])
    assert mv["scale"] == {"kind": "c3b", "g1": h[0], "g2": h[1]}
    assert mv["c1"]["scale"] == dict(zip(("kind", "g1", "g2"), ("c1",) + events.fit_scale_c1(zf[zf["ticker"].isin(uni)])))
    assert mv["idio"]["fit_reactions"] == int(zf["ticker"].isin(uni).sum()) and mv["idio"]["factors"] == ["SPY", "SMH"]
    zb = events.apply_scale_c3b(zfi, *h)
    for t, g in zb.groupby("ticker"):
        assert np.array_equal(mv["zown"][t], g["z"].to_numpy()), t
    assert mv["idio_now"]["AAA"] == (float(sd_i["AAA"].iloc[-1]), float(sdl_i["AAA"].iloc[-1]))
    assert mv["idio_now"]["AAA"][0] > 1.3 * mv["idio_now"]["AAA"][1]      # AAA's idio vol doubled lately
    out = {"c3b": tuple(round(v, 3) for v in h), "c1": (round(mv["c1"]["scale"]["g1"], 3),
                                                        round(mv["c1"]["scale"]["g2"], 3)),
           "fit_idio_fallback": mv["idio"]["fit_idio_fallback"]}
    old = base_a10("events.py")              # raises when A10's code is not available (D-V5: never skipped)
    mo = old.fit_move(st, [])
    assert mo["scale"] == mv["c1"]["scale"] and mo["beta"] == mv["beta"]
    assert (mo["n_pool"], mo["n_events"]) == (mv["n_pool"], mv["n_events"])
    assert np.array_equal(mo["zpool_grid"], mv["c1"]["zpool_grid"]) and set(mo["zown"]) == set(mv["c1"]["zown"])
    for t in mo["zown"]:
        assert np.array_equal(mo["zown"][t], mv["c1"]["zown"][t]), t
        assert mo["live_w"][t]["w"] == mv["c1"]["live_w"][t]["w"] == mv["live_w"][t]["w"], t
    out["a10"] = f"C1 challenger objects equal A10's production fit ({len(mo['zown'])} names)"
    return out


def test_move_rows_c3b_other_is_a10_model():
    cl, ev = _panel()
    st = events.standardize(cl, ev)
    mv = events.fit_move(st, [])
    old = base_a10("events.py")              # raises when A10's code is not available (D-V5: never skipped)
    mo = old.fit_move(st, [])
    iv = {"BBB": (0.42, "iv_last")}
    evs, _ = _move_events()
    new, ref = [], []
    for e in evs:
        events.move_rows(_ctx(st, mv, False, iv), copy.deepcopy(e), new)
        old.move_rows(_ctx(st, mo, True, iv), copy.deepcopy(e), ref)
    _check_horizons(_ctx(st, mv, False, iv), new)
    N, R = ({(x["key"], x["event"]): x for x in rows} for rows in (new, ref))
    assert set(N) == set(R)
    scored = {f"R_q{int(q * 100):02d}" for q in events.QS} | {"E_absR", "straddle_move"}
    same_model = {"E_absR_nonevent_part", "nonevent_vol_ann"}           # non-event window components
    n_other = n_diff = 0
    for k, x in R.items():
        y = N[k]
        assert (y["market"], y["market_method"], y["flags"], y["exit_day"], y["unit"]) == (
            x["market"], x["market_method"], x["flags"], x["exit_day"], x["unit"]), k
        if k[1] in scored:
            assert y["other"] == x["model"] and y["other_name"] == "C1", (k, y["other"], x["model"])
            assert x["other_name"] == "P0_scale_1.4"
            n_other += 1
            n_diff += int(y["model"] != x["model"])
            if k[1].startswith("R_q"):
                assert "reaction scale C3b (idiosyncratic to SPY+SMH)" in y["note"] and "idio sd63/sd252" in y["note"]
        elif k[1] in same_model:
            assert y["model"] == x["model"] and y["other"] is None, (k, y["model"], x["model"])
        else:
            assert y["other"] is None and y["other_name"] == x["other_name"], k
    assert n_other == 3 * len(scored) and n_diff == n_other, (n_other, n_diff)
    # idio_stale: flagged on every move row of the run (rows otherwise unchanged); idio_fallback: total sds, noted
    st_rows = []
    events.move_rows(_ctx(st, mv, False, iv, idio_stale="SPY:2026-12-09"), copy.deepcopy(evs[0]), st_rows)
    for x in st_rows:
        y = N[(x["key"], x["event"])]
        assert "idio_stale:SPY:2026-12-09" in x["flags"].split(";"), x["flags"]
        assert x["model"] == y["model"] and x["other"] == y["other"]
    mvf = dict(mv, idio_now={**mv["idio_now"], "AAA": (float("nan"), 0.02)})
    fb_rows = []
    events.move_rows(_ctx(st, mvf, False, iv), copy.deepcopy(evs[0]), fb_rows)
    fb = {x["event"]: x for x in fb_rows}
    assert "idio_fallback" in fb["R_q50"]["note"] and fb["E_absR"]["other"] == N[(evs[0]["key"], "E_absR")]["other"]
    s_fb = events.scale_now(float(st["sd"]["AAA"].iloc[-1]), float(st["sdl"]["AAA"].iloc[-1]),
                            dict(mv["scale"], kind="c1"))
    assert f"event scale {s_fb:.4f}" in fb["R_q50"]["note"]
    ea = ("AAA:2026-12-17", "E_absR")
    return {"other_rows": n_other, "model_changed": n_diff,
            "AAA_E_absR_C3b_vs_C1": (round(N[ea]["model"], 4), round(N[ea]["other"], 4)),
            "nonevent_rows_identical": sorted(same_model)}


def test_idio_stale_of():
    t_b = pd.Timestamp("2026-12-11")
    lv = {"SPY": t_b, "SMH": t_b, "AAA": pd.Timestamp("2026-12-10")}
    assert events.idio_stale_of(lv, t_b) is None
    assert events.idio_stale_of(dict(lv, SMH=pd.Timestamp("2026-12-10")), t_b) == "SMH:2026-12-10"
    assert events.idio_stale_of({"SMH": t_b}, t_b) == "SPY:none"
    assert events.idio_stale_of({"SPY": None, "SMH": pd.NaT}, t_b) == "SPY:none,SMH:none"
    return {"ok": True}


def _bars_file(cl: pd.DataFrame, path: Path) -> None:
    """A record bars file (long OHLC, as live.refresh_bars writes it) from a closes panel."""
    x = cl.stack().rename("close").reset_index()
    x.columns = ["date", "ticker", "close"]
    x = x.dropna(subset=["close"])
    x = x.assign(open=x["close"], high=x["close"], low=x["close"], adj_close=x["close"], volume=1e6)
    x.to_parquet(path, index=False)


def test_idio_stale_and_fallback_from_bars_file():
    """D-T2: the idio_stale and idio_fallback paths end to end from the bars file a run reads (events.load_bars). Every
    record run's file so far carries SPY and SMH through its base session (live.refresh_bars always downloads
    EXTRA_BARS = SMH, SPY, QQQ, TGTX); this test covers the day one of them does not."""
    from . import live
    cl, ev = _panel()
    t_b = cl.index[-1]
    evs, _ = _move_events()
    iv = {"BBB": (0.42, "iv_last")}
    tmp = Path(tempfile.mkdtemp())
    old = live.LIVE_YAHOO
    out = {}
    try:
        live.LIVE_YAHOO = tmp
        fn = tmp / live.bar_file_name("daily", t_b, "am", "")
        full_st = events.standardize(cl, ev)
        full = events.fit_move(full_st, [])
        # (a) SPY's base-session bar missing: flagged; the idio sds leave the base session out; C3b stays in use
        stale = cl.copy()
        stale.loc[t_b, "SPY"] = np.nan
        _bars_file(stale, fn)
        c2, _, info = events.load_bars(t_b, "am")
        flag = events.idio_stale_of(info["last_valid"], t_b)
        assert flag == f"SPY:{cl.index[-2]:%Y-%m-%d}", flag
        st = events.standardize(c2, ev)
        mv = events.fit_move(st, [])
        sd_i, sdl_i = events.idio_sds(st["r_ex"], st["r"]["SPY"], st["r"]["SMH"])
        assert np.isnan(st["r"]["SPY"].iloc[-1]) and mv["idio_now"]["AAA"] == (float(sd_i["AAA"].iloc[-1]),
                                                                                float(sdl_i["AAA"].iloc[-1]))
        assert events.idio_ok(*mv["idio_now"]["AAA"]) and mv["idio_now"]["AAA"] != full["idio_now"]["AAA"]
        rows = []
        for e in evs:
            events.move_rows(_ctx(st, mv, False, iv, idio_stale=flag), copy.deepcopy(e), rows)
        mrows = [x for x in rows if x["section"] == "events.move"]
        assert mrows and all(f"idio_stale:{flag}" in str(x["flags"]).split(";") for x in mrows)
        assert any("idio sd63/sd252" in str(x["note"]) for x in mrows if x["event"] == "R_q50")
        out["stale_flag"] = flag
        # (b) SMH absent from the file: no error; every reaction and event falls back to the total sds (noted), so
        # C3b's fit is C1's and the model equals the C1 challenger on every scored row
        _bars_file(cl.drop(columns="SMH"), fn)
        c3, _, info3 = events.load_bars(t_b, "am")
        flag3 = events.idio_stale_of(info3["last_valid"], t_b)
        assert flag3 == "SMH:none" and "SMH" not in c3.columns
        st3 = events.standardize(c3, ev)
        mv3 = events.fit_move(st3, [])
        assert mv3["idio"]["fit_idio_fallback"] == mv3["idio"]["fit_reactions"] > 0
        assert (mv3["scale"]["g1"], mv3["scale"]["g2"]) == (mv3["c1"]["scale"]["g1"], mv3["c1"]["scale"]["g2"])
        assert all(not events.idio_ok(*v) for v in mv3["idio_now"].values())
        rows3 = []
        for e in evs:
            events.move_rows(_ctx(st3, mv3, False, iv, idio_stale=flag3), copy.deepcopy(e), rows3)
        scored = {f"R_q{int(q * 100):02d}" for q in events.QS} | {"E_absR", "straddle_move"}
        sc3 = [x for x in rows3 if x["event"] in scored and x["model"] is not None]
        assert sc3 and all(x["model"] == x["other"] for x in sc3), [(x["event"], x["model"], x["other"]) for x in sc3]
        assert all("idio_stale:SMH:none" in str(x["flags"]).split(";") for x in rows3 if x["section"] == "events.move")
        assert all("idio_fallback" in str(x["note"]) for x in rows3 if x["event"] == "R_q50" and x["model"] is not None)
        out.update(fallback_flag=flag3, fallback_reactions=mv3["idio"]["fit_idio_fallback"], rows_equal_c1=len(sc3))
    finally:
        live.LIVE_YAHOO = old
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def test_a10_base_lookup_never_skips():
    """A11 fixes after verification (D-V5; V-RULES-2, V-CODE-6): A10's code for the identity checks is found by
    a302579, else 7abf996 (production's A10 squash commit), else A10's research/edge tree 287e59c0..., which both
    repositories hold; with none available the checks FAIL (on the integration, 16f1806, they passed as skipped)."""
    global A10_BASES
    old = A10_BASES
    tree = A10_BASES[-1][0]
    try:
        A10_BASES = (("0" * 40, "research/edge/"), (tree, ""))
        src, obj = _a10_source("events.py")
        assert obj == tree and "def fit_move" in src
        A10_BASES = (("0" * 40, "research/edge/"),)
        try:
            _a10_source("events.py")
        except AssertionError as ex:
            assert "cannot run" in str(ex)
        else:
            raise AssertionError("a missing A10 base must fail the identity checks")
    finally:
        A10_BASES = old
    src0, obj0 = _a10_source("events.py")
    assert src0 == src, (obj0, obj)                         # the tree's events.py is A10's (a302579 or 7abf996)
    return {"first_base_found": obj0}


if __name__ == "__main__":
    for t in (test_idio_sds, test_c3b_fit_scale_now, test_window_density_rb, test_fit_move_c3b_and_c1_identity,
              test_move_rows_c3b_other_is_a10_model, test_idio_stale_of, test_idio_stale_and_fallback_from_bars_file,
              test_a10_base_lookup_never_skips):
        print(f"{t.__name__}: {t()}")
