"""Amendment A10 checks for the models' presentation changes (run: python -m research.edge.tests_a10_models):
the events model's reaction scale (C1, with P0 kept as the challenger in `other`) and its decomposition rows, the ORCL
revenue-ladder context, the pressure rows' market column (quote rule, liquidity, one venue per event), credit
exit_day and rates detail, the SPY December-low ladder (K1 lows, options flag), the supply sensitivity flags (Ornn
drift and horizon, interval rule) and the session lows in simlive. Synthetic inputs, except the supply identity
check, which reads the offline caches under data/raw/edge/supply (skipped without them). No network.

Identity checks (columns A10 does not mean to change): the pre-A10 code is loaded verbatim from git (commit PRE_A10,
the production commit A10 starts from) into a private module name and run on the same inputs; a check whose old
code cannot be loaded (no git or no such commit) says so in its result and falls back to the new code's own switch.

1. C1: fit_scale_c1 recovers known elasticities and clips them to [0, 1]; apply_scale_c1 / scale_now use
   s = sd252^g1 (sd63/sd252)^g2 and equal P0 at (g1, g2) = (1, beta); fit_move fits C1 on universe reactions to
   FIT_END and keeps P0's objects equal to the pre-A10 fit.
   (A11: C3b is production and C1 the challenger in `other`; P0 is no longer fitted, so the P0 checks are gone and
   tests_a11_events.py checks the C1 challenger against A10's code.)
2. move_rows: `other` (P0_scale_1.4 in A10; C1 from A11) on R_q*, E_absR and straddle_move is logged;
   every pre-A10 row keeps its market, method and flags; with pre-A10 inputs the new code gives the pre-A10 model
   values; the decomposition rows skip a name whose exits market is withheld (q_suppressed, EV-1).
3. ORCL revenue ladder: not_guide_conditioned always; consensus_unverified only when the revenue consensus came
   from an UNVERIFIED fallback; the consensus's position in the guide range and the model median in the note.
4. Pressure quote rule on synthetic books (A6 as A10 extends it): both sides, spread <= 0.10, Polymarket liquidity
   >= $500, never the last trade; the liquidity fields of the Polymarket and Kalshi fetches.
5. One venue per event (qualifying book, then the tighter spread, then liquidity, then Kalshi), and
   pressure_market_clean on rows logged before A10 (informational) and on A10 rows (no change).
6. pressure.compute offline on synthetic series and books: credit rows carry exit_day (the window end), rates rows
   carry rms63/rms252, ladders follow the rule, the 2y line's interpolation uses rungs with a value and stays out of
   the market cell, the Oracle row keeps its book; model, other and the other exit days equal the pre-A10 compute.
7. simlive: session lows only with keep_path, low <= min(open, close), session 1's low is low1; every pre-A10 output
   identical with real exit barriers (scalar and per name), checkpoints, keep_closes, keep_path, kappa, caps, the
   component model and the split (risk-neutral) engine with leverage.
8. SPY: K1's lows drop by the dividend from the ex-date; the December-low ladder's model is B1's bridge, `other` is
   K1_lows_challenger, and q_options_touch appears only when the Q gate is clean.
9. Supply: Ornn drift sensitivities (zero drift; slope ending at the last reading) and beyond_validated_horizon;
   the interval-rule draws (t3 x 1.73 from its own generator; scale 1.20 with common random numbers);
   build_gpu / build_tsmc / build_odm model and market columns equal the pre-A10 code's, with the flags in place.
"""
from __future__ import annotations

import atexit
import copy
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri

from . import chains, events, livedata, pressdata as pdx, pressure, simbatch, simlive, supply as S
from .tests_events import _chain, _check_horizons, _row_ctx

PRE_A10 = "6acbd09"          # the production commit A10 starts from (pre-A10 code for the identity checks)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_PRE: dict = {}


def pre_a10(rel: str):
    """research/edge/<rel> as of PRE_A10, imported as research.edge._pre_a10_<stem> from a temporary package folder
    whose data/ and results/ are links to this checkout's (so the module's own paths resolve as in the repository).
    None when git or the commit is not available."""
    if rel in _PRE:
        return _PRE[rel]
    mod, name = None, f"research.edge._pre_a10_{Path(rel).stem}"
    try:
        src = subprocess.run(["git", "-C", str(ROOT), "show", f"{PRE_A10}:research/edge/{rel}"], capture_output=True,
                             text=True, check=True, timeout=60).stdout
        td = Path(tempfile.mkdtemp(prefix="a10_pre_"))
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
    except Exception:
        sys.modules.pop(name, None)
        mod = None
    _PRE[rel] = mod
    return mod


# =============================================================================== 1-3: events

def _reactions(rng, n, tickers, g1=0.6, g2=0.3, start="2021-06-01", days=2050):
    """Reaction records (ticker, react, r, sd = sd63, sdl = sd252) with E log|r| linear in (log sd252,
    log(sd63/sd252)) at slopes (g1, g2); reaction dates run past FIT_END."""
    sdl = np.exp(rng.normal(np.log(0.025), 0.45, n))
    ratio = np.exp(rng.normal(0.0, 0.25, n))
    s = np.exp(g1 * np.log(sdl) + g2 * np.log(ratio))
    react = pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, n), unit="D")
    return pd.DataFrame({"ticker": rng.choice(tickers, n), "react": react, "r": 1.9 * s * rng.standard_normal(n),
                         "sd": sdl * ratio, "sdl": sdl})


def _fit_input(seed=21, n=3000):
    uni = livedata.universe()
    assert "AAA" not in uni and "BBB" not in uni
    return {"z": _reactions(np.random.default_rng(seed), n, uni[:6] + ["AAA"])}


def test_c1_fit_and_application():
    rng = np.random.default_rng(11)
    z = _reactions(rng, 40000, list("ABCDEFGH"))
    g1, g2 = events.fit_scale_c1(z)
    assert abs(g1 - 0.6) < 0.05 and abs(g2 - 0.3) < 0.09, (g1, g2)          # about 4 standard errors
    assert events.fit_scale_c1(_reactions(rng, 40000, list("ABCD"), g1=1.4, g2=-0.4)) == (1.0, 0.0)
    za = events.apply_scale_c1(z, g1, g2)
    s = np.exp(g1 * np.log(z["sdl"]) + g2 * np.log(z["sd"] / z["sdl"]))
    assert np.allclose(za["s"], s, rtol=1e-13) and np.allclose(za["z"], z["r"] / s, rtol=1e-13)
    b = 0.284                       # P0 is C1 at (g1, g2) = (1, beta)
    assert np.allclose(events.apply_scale_c1(z, 1.0, b)["z"], events.apply_beta(z, b)["z"], rtol=1e-12)
    c1, p0 = {"kind": "c1", "g1": 1.0, "g2": b}, {"kind": "p0", "beta": b}
    assert math.isclose(events.scale_now(0.03, 0.02, c1), events.scale_now(0.03, 0.02, p0), rel_tol=1e-12)
    assert math.isclose(events.scale_now(0.03, 0.02, {"kind": "c1", "g1": 0.6, "g2": 0.3}),
                        0.02 ** 0.6 * 1.5 ** 0.3, rel_tol=1e-12)
    txt = events.scale_text({"kind": "c1", "g1": 0.597, "g2": 0.296}, 0.284)
    assert "C1 (production)" in txt and "g1=0.597, g2=0.296" in txt and "challenger P0" in txt and "beta=0.284" in txt
    assert "vol elasticity beta=0.284" in events.scale_text(p0, 0.284)
    # fit_move: C1 (A11: the challenger, mv['c1']) and beta on universe reactions to FIT_END; every name keeps its own
    # reactions. A reactions-only input has no return panel, so C3b falls back to the total sds everywhere and equals
    # C1 (A11's declared fallback).
    st = _fit_input()
    zz = st["z"]
    assert (zz["react"] > events.FIT_END).any()
    mv = events.fit_move(st, [])
    zf = zz[zz["react"] <= events.FIT_END]
    zu = zf[zf["ticker"].isin(set(livedata.universe()))]
    assert mv["c1"]["scale"] == dict(zip(("kind", "g1", "g2"), ("c1",) + events.fit_scale_c1(zu)))
    assert mv["scale"] == dict(mv["c1"]["scale"], kind="c3b") and mv["idio"]["fit_idio_fallback"] == len(zu)
    assert mv["beta"] == events.fit_beta(zu) and "p0" not in mv
    assert mv["n_events"] == len(zf) and mv["n_pool"] == len(zu) and "AAA" in mv["zown"]
    for zs, own in ((events.apply_scale_c1(zf, mv["c1"]["scale"]["g1"], mv["c1"]["scale"]["g2"]), mv["c1"]["zown"]),
                    (events.apply_scale_c1(zf, mv["c1"]["scale"]["g1"], mv["c1"]["scale"]["g2"]), mv["zown"])):
        for t, g in zs.groupby("ticker"):
            assert np.array_equal(own[t], g["z"].to_numpy()), t
    out = {"recovered": (round(g1, 3), round(g2, 3)),
           "fit_move": {"g1": round(mv["c1"]["scale"]["g1"], 3), "g2": round(mv["c1"]["scale"]["g2"], 3),
                        "beta": round(mv["beta"], 3)}}
    old = pre_a10("events.py")
    if old is None:
        out["pre_a10"] = "skipped: pre-A10 code not available"
        return out
    mo = old.fit_move(st, [])
    assert (mo["beta"], mo["n_pool"], mo["n_events"]) == (mv["beta"], mv["n_pool"], mv["n_events"])
    out["pre_a10"] = "beta, pool and event counts equal the pre-A10 fit (P0's objects are not fitted from A11)"
    return out


def _move_ctx(fit: dict, production: bool, iv_pre: dict | None = None) -> dict:
    """A move_rows context from a fit: production (C1 + the P0 challenger + the decomposition's IVs) or pre-A10."""
    ctx = _row_ctx()
    days = pd.bdate_range("2025-01-01", "2026-12-10")
    ctx.update(std={"sd": pd.DataFrame({"AAA": 0.03, "BBB": 0.045}, index=days),
                    "sdl": pd.DataFrame({"AAA": 0.026, "BBB": 0.03}, index=days)},
               zown=fit["zown"], zpool=fit["zpool"], zpool_grid=fit["zpool_grid"], eb=fit["eb"], live_w=fit["live_w"],
               n_pool=fit["n_pool"], beta=fit["beta"], phi=0.98, e_per={}, r_f=0.04,
               e_pool=np.clip(np.random.default_rng(5).standard_t(5, 4000) * math.sqrt(3 / 5), -8, 8),
               close={"AAA": 100.0, "BBB": 100.0}, stale={})
    if production:
        ctx.update(scale=fit["scale"], c1=fit["c1"], idio_now=fit["idio_now"], iv_pre=iv_pre or {})   # A11
    return ctx


def _move_events():
    asof, expiry, r, F0 = pd.Timestamp("2026-12-10 16:00"), pd.Timestamp("2026-12-24"), 0.04, 100.0
    T = (expiry + pd.Timedelta(hours=16) - asof).total_seconds() / (365 * 86400)
    D = math.exp(-r * T)
    true = np.array([0.004, 0.08, -0.6, 0.02, 0.08])
    calls, puts = _chain(F0, D, T, lambda k: np.sqrt(events.svi_raw(k, true)[0]), np.arange(75, 125.1, 2.5))
    mk = events.market_side(chains.build_expiry("AAA", expiry, asof, F0 * D, r, calls, puts), calls, puts)
    chain = {"expiry": expiry, "source": "test", "underlying": {}, "fetched": "2026-12-10 16:00:00"}
    out = []
    for nm, react, mkt in (("AAA", "2026-12-17", mk), ("BBB", "2026-12-16", mk), ("BBB", "2026-12-15", None)):
        react = pd.Timestamp(react)
        out.append({"name": nm, "key": f"{nm}:{react:%Y-%m-%d}", "flags": "", "report": react, "react": react,
                    "timing": "am", "source": "t", "chain": dict(chain), "mkt": mkt})
    return out, mk


def test_move_rows_other_is_p0_market_unchanged():
    st = _fit_input()
    mv = events.fit_move(st, [])
    old = pre_a10("events.py")
    if old is not None:
        fit_old, mod_old = old.fit_move(st, []), old
    else:                            # A11: P0's objects are no longer fitted; the P0 reference needs the pre-A10 code
        return {"reference": "skipped: pre-A10 code not available (P0 is not fitted from A11)"}
    # EV-1: the decomposition's pre-event IV skips a name whose exits market is withheld (wide flag q_suppressed)
    wide = pd.DataFrame([{"name": "AAA", "flags": "date_estimated;q_suppressed:iv_rmse", "iv_h": 0.5, "iv_last": 0.5,
                          "iv_front": 0.5, "b0_sigma": 0.5, "b0_post_event": False},
                         {"name": "BBB", "flags": "", "iv_h": np.nan, "iv_last": 0.42, "iv_front": 0.4,
                          "b0_sigma": np.nan, "b0_post_event": False}])
    iv = events.pre_event_iv(wide)
    assert iv == {"BBB": (0.42, "iv_last")}, iv
    evs, mk = _move_events()
    new, ref, same = [], [], []
    for ev in evs:
        events.move_rows(_move_ctx(mv, True, iv), copy.deepcopy(ev), new)
        mod_old.move_rows(_move_ctx(fit_old, False), copy.deepcopy(ev), ref)
        events.move_rows(_move_ctx(fit_old, False), copy.deepcopy(ev), same)    # new code, pre-A10 inputs
    _check_horizons(_move_ctx(mv, True, iv), new)
    N, R, Q = ({(x["key"], x["event"]): x for x in rows} for rows in (new, ref, same))
    scored = {f"R_q{int(q * 100):02d}" for q in events.QS} | {"E_absR", "straddle_move"}
    dec = {"E_absR_nonevent_part", "event_share_of_logvar", "nonevent_vol_ann", "event_sd_log"}
    assert set(R) <= set(N) and set(Q) == set(N)
    if old is not None:
        assert {k[1] for k in set(N) - set(R)} == dec, set(N) - set(R)
    n_other = n_diff = 0
    for k, x in R.items():
        y = N[k]
        assert (y["market"], y["market_method"], y["flags"], y["exit_day"]) == (
            x["market"], x["market_method"], x["flags"], x["exit_day"]), (k, y["market"], x["market"])
        assert Q[k]["model"] == x["model"] and Q[k]["market"] == x["market"], k   # pre-A10 inputs: pre-A10 values
        if k[1] in scored:     # A11: `other` is C1 (checked against A10's code in tests_a11_events.py)
            assert y["other"] is not None and y["other_name"] == events.OTHER_NAME == "C1", (k, y["other"])
            assert x.get("other") is None and Q[k]["other"] is None
            n_other += 1
            n_diff += int(y["model"] != x["model"])
        elif k[1] not in dec:
            assert y["other"] is None and y["other_name"] == "", k
    assert n_other == 3 * len(scored) and n_diff == n_other, (n_other, n_diff)
    # the decomposition rows: never scored; AAA (q_suppressed) has no market cells; BBB's come from iv_last
    D = lambda key, e: N[(key, e)]   # noqa: E731
    for key in ("AAA:2026-12-17", "BBB:2026-12-16", "BBB:2026-12-15"):
        for e in dec:
            assert "no_score_reason=decomposition" in D(key, e)["flags"] and D(key, e)["other"] is None, (key, e)
    for e in ("nonevent_vol_ann", "event_sd_log"):
        assert D("AAA:2026-12-17", e)["market"] is None and D("AAA:2026-12-17", e)["market_method"] == "none"
    assert D("BBB:2026-12-16", "nonevent_vol_ann")["market"] == 0.42
    assert D("BBB:2026-12-16", "nonevent_vol_ann")["market_method"] == "exits_wide:iv_last"
    n_non = events.sessions_to(_row_ctx(), pd.Timestamp("2026-12-24")) - 1
    v = (mk["straddle"] * math.sqrt(math.pi / 2)) ** 2 - 0.42 ** 2 * n_non / 252.0
    assert v > 0 and math.isclose(D("BBB:2026-12-16", "event_sd_log")["market"], math.sqrt(v), rel_tol=1e-9)
    assert D("BBB:2026-12-15", "nonevent_vol_ann")["market"] == 0.42 and D("BBB:2026-12-15", "event_sd_log")["market"] is None
    # EV-1 verifier (A10 integration): the note says the market's event sd is a normal approximation
    for key in ("AAA:2026-12-17", "BBB:2026-12-16", "BBB:2026-12-15"):
        assert "a normal approximation" in D(key, "event_sd_log")["note"], D(key, "event_sd_log")["note"]
    ea = ("AAA:2026-12-17", "E_absR")
    return {"other_rows": n_other, "model_changed": n_diff, "AAA_E_absR_model_vs_other": (round(N[ea]["model"], 4),
                                                                                         round(N[ea]["other"], 4)),
            "reference": "pre-A10 code"}


def test_orcl_ladder_context():
    c_rev, p_rev = 21.33e9, (3 + 7.7) / (5 + 7.7 + 2.3)
    mu = 0.015 * float(ndtri(p_rev))
    rep = pd.Timestamp("2026-12-14")
    fl, note = events.ladder_context("ORCL", rep, {"rev": {"0q": {"avg": c_rev}}}, c_rev, mu)
    assert fl == ["not_guide_conditioned"], fl
    assert "consensus $21.330B sits at 0.71 of the company's guide range $20.875-21.518B" in note, note
    assert f"model median ${c_rev * (1 + mu) / 1e9:.3f}B" in note and "not conditioned on the guide range" in note
    far = events.ladder_context("ORCL", pd.Timestamp("2027-03-16"), {}, c_rev, mu)[1]
    assert "guide range for this quarter is not in the inputs" in far and "sits at" not in far, far
    # consensus_unverified: only when the revenue consensus is the UNVERIFIED fallback
    cons = events.apply_cons_fallback({"ORCL": {}, "MU": {"rev": {"0q": {"avg": 1.0}}, "eps": {"0q": {"avg": 1.0}}}})
    assert cons["ORCL"]["fallback_keys"] == ["rev", "eps"] and "UNVERIFIED" in cons["ORCL"]["fallback"]
    assert "fallback" not in cons["MU"] and cons["MU"]["rev"]["0q"]["avg"] == 1.0
    fl2 = events.ladder_context("ORCL", rep, cons["ORCL"], c_rev, mu)[0]
    assert fl2 == ["not_guide_conditioned", "consensus_unverified"], fl2
    cons_e = events.apply_cons_fallback({"ORCL": {"rev": {"0q": {"avg": 21.4e9}}}})    # only EPS from the fallback
    assert cons_e["ORCL"]["fallback_keys"] == ["eps"] and cons_e["ORCL"]["rev"]["0q"]["avg"] == 21.4e9
    assert events.ladder_context("ORCL", rep, cons_e["ORCL"], 21.4e9, mu)[0] == ["not_guide_conditioned"]
    legacy = {"rev": {"0q": {"avg": c_rev}}, "fallback": "X (UNVERIFIED)"}          # a record without fallback_keys
    assert "consensus_unverified" in events.ladder_context("ORCL", rep, legacy, c_rev, mu)[0]
    verified = {"rev": {"0q": {"avg": c_rev}}, "fallback": "Yahoo", "fallback_keys": ["rev"]}
    assert "consensus_unverified" not in events.ladder_context("ORCL", rep, verified, c_rev, mu)[0]
    return {"note": note[:96], "flags_with_unverified_fallback": fl2}


# =============================================================================== 4-6: pressure

def _pm(group, bid, ask, last=np.nan, liq=20000.0, closed=False):
    return {"question": f"q {group}", "group": group, "bid": bid, "ask": ask, "last": last, "yes": np.nan,
            "end": "2027-01-01T04:59:00Z", "closed": closed, "active": True, "volume": 1000.0, "liquidity": liq}


def _ks(floor, bid, ask, last=np.nan, liq=np.nan, status="active"):
    return {"ticker": f"KX-T{floor:.2f}", "title": "t", "subtitle": f"{floor + 0.01:.2f}% or above",
            "floor_strike": floor, "cap_strike": np.nan, "strike_type": "greater", "yes_bid": bid, "yes_ask": ask,
            "last": last, "oi": 10.0, "liquidity": liq, "status": status, "close_time": "", "result": ""}


def test_pressure_quote_rule():
    mm = pdx.market_mid
    p, fl = mm(0.08, 0.14)
    assert math.isclose(p, 0.11) and fl == ""
    for b, a, why in ((0.0, 0.5, "one_sided"), (0.39, 0.93, "wide_book"), (0.28, 0.43, "wide_book"),
                      (0.21, 0.33, "wide_book"), (np.nan, np.nan, "no_quote"), (0.3, 1.0, "one_sided"),
                      (0.5, 0.4, "crossed")):
        p, fl = mm(b, a, 0.27)                       # the last trade (0.27) is never the value
        assert np.isnan(p) and fl.startswith(f"pm_blank:{why}") and "pm_last=0.27" in fl, (b, a, p, fl)
    assert math.isclose(mm(0.30, 0.40)[0], 0.35)       # exactly 0.10 wide qualifies
    p, fl = mm(0.39, 0.46, 0.27, liquidity=480.0, min_liq=500.0)
    assert np.isnan(p) and fl == "pm_blank:low_liquidity;pm_quote=0.39/0.46;pm_last=0.27", fl
    p, fl = mm(0.39, 0.46, liquidity=None, min_liq=500.0)
    assert np.isnan(p) and fl.startswith("pm_blank:liquidity_unknown"), fl
    p, fl = mm(0.28, 0.43, liquidity=100.0, min_liq=500.0)
    assert fl.startswith("pm_blank:wide_book+low_liquidity"), fl
    assert math.isclose(mm(0.39, 0.46, liquidity=500.0, min_liq=500.0)[0], 0.425)
    # ladders: Polymarket gated on liquidity, Kalshi not; closed / finalized rungs skipped
    lad = pressure.poly_ladder([_pm("4.90%", 0.34, 0.40), _pm("5.00%", 0.08, 0.14, liq=300.0),
                                _pm("5.05%", 0.02, 0.30), _pm("5.10%", np.nan, np.nan, last=0.03),
                                _pm("5.20%", 0.01, 0.03, liq=np.nan), _pm("5.30%", 0.01, 0.02, closed=True)], "up")
    L = lad.set_index("K")
    assert list(L.index) == [4.90, 5.00, 5.05, 5.10, 5.20] and list(lad.columns) == pressure.LADDER_COLS
    assert math.isclose(L.loc[4.90, "p"], 0.37) and L.loc[4.90, "flag"] == "pm_liq=20000"
    f500 = L.loc[5.00, "flag"]
    assert np.isnan(L.loc[5.00, "p"]) and "pm_blank:low_liquidity" in f500 and "pm_liq=300" in f500, f500
    assert np.isnan(L.loc[5.05, "p"]) and "wide_book" in L.loc[5.05, "flag"]
    assert np.isnan(L.loc[5.10, "p"]) and L.loc[5.10, "flag"].startswith("pm_blank:no_quote;pm_last=0.03")
    assert np.isnan(L.loc[5.20, "p"]) and "liquidity_unknown" in L.loc[5.20, "flag"]
    kl = pressure.kalshi_ladder([_ks(4.89, 0.28, 0.43), _ks(4.99, 0.09, 0.13, liq=10.0), _ks(5.04, 0.0, 0.10),
                                 _ks(4.69, 0.0, 1.0, last=0.99, status="finalized")]).set_index("K")
    assert list(kl.index) == [4.90, 5.00, 5.05]
    assert np.isnan(kl.loc[4.90, "p"]) and "wide_book" in kl.loc[4.90, "flag"]
    assert math.isclose(kl.loc[5.00, "p"], 0.11) and kl.loc[5.00, "flag"] == "kalshi_liq=10"     # no Kalshi gate
    assert np.isnan(kl.loc[5.05, "p"]) and "one_sided" in kl.loc[5.05, "flag"]
    # the fetchers keep the API's liquidity (Polymarket liquidityNum, else liquidity; Kalshi liquidity_dollars,
    # else liquidity in cents)
    orig = pdx._get

    class _R:
        def __init__(self, j):
            self.j = j

        def json(self):
            return self.j
    try:
        pdx._get = lambda url, **k: _R({"markets": [
            {"question": "a", "groupItemTitle": "5.00%", "bestBid": 0.1, "bestAsk": 0.12, "lastTradePrice": 0.1,
             "liquidityNum": 1234.5, "liquidity": "99"},
            {"question": "b", "groupItemTitle": "5.10%", "bestBid": 0.1, "bestAsk": 0.12, "liquidity": "777.25"},
            {"question": "c", "groupItemTitle": "5.20%", "bestBid": 0.1, "bestAsk": 0.12}]})
        pe = pdx.poly_event(1)
        assert [m["liquidity"] for m in pe[:2]] == [1234.5, 777.25] and np.isnan(pe[2]["liquidity"]), pe
        pdx._get = lambda url, **k: _R({"event": {"markets": [
            {"ticker": "K1", "floor_strike": 5.0, "strike_type": "greater", "yes_bid_dollars": "0.10",
             "yes_ask_dollars": "0.12", "liquidity_dollars": "2500.5", "status": "active"},
            {"ticker": "K2", "floor_strike": 5.1, "strike_type": "greater", "liquidity": 51000},
            {"ticker": "K3", "floor_strike": 5.2, "strike_type": "greater"}]}})
        ke = pdx.kalshi_event("X")
        assert [m["liquidity"] for m in ke[:2]] == [2500.5, 510.0] and np.isnan(ke[2]["liquidity"]), ke
    finally:
        pdx._get = orig
    return {"poly": [None if np.isnan(x) else round(x, 3) for x in L["p"]],
            "kalshi": [None if np.isnan(x) else round(x, 3) for x in kl["p"]]}


def _prow(key, event, h, model, market, method, book, liq_flag="", flags=""):
    b, a = book
    return pressure._row({"run": "r"}, key, event, h, model, market=market, method=method,
                         flags=";".join(x for x in (flags, liq_flag) if x), detail=f"yes bid/ask {b}/{a}")


def test_pressure_one_venue():
    ev = "touch_ge_{:.2f}_by_2026-12-31"
    rows = [  # both qualify: Kalshi's book is tighter
        _prow("ust30y_par", ev.format(5.50), 14, 0.3, 0.22, "polymarket_956929", (0.20, 0.24), "pm_liq=5000"),
        _prow("ust30y_par", ev.format(5.50), 14, 0.3, 0.22, "kalshi_KX30YRDIRHM", (0.21, 0.23)),
        # equal spread: the higher liquidity (Kalshi 9000 vs Polymarket 4000)
        _prow("ust30y_par", ev.format(5.60), 14, 0.2, 0.115, "polymarket_956929", (0.10, 0.13), "pm_liq=4000"),
        _prow("ust30y_par", ev.format(5.60), 14, 0.2, 0.115, "kalshi_KX30YRDIRHM", (0.10, 0.13), "kalshi_liq=9000"),
        # equal spread, Kalshi's liquidity unknown: Polymarket (known)
        _prow("ust30y_par", ev.format(5.70), 14, 0.1, 0.065, "polymarket_956929", (0.05, 0.08), "pm_liq=5000"),
        _prow("ust30y_par", ev.format(5.70), 14, 0.1, 0.065, "kalshi_KX30YRDIRHM", (0.05, 0.08)),
        # all tied: Kalshi
        _prow("ust30y_par", ev.format(5.75), 14, 0.1, 0.045, "kalshi_KX30YRDIRHM", (0.03, 0.06), "kalshi_liq=7000"),
        _prow("ust30y_par", ev.format(5.75), 14, 0.1, 0.045, "polymarket_956929", (0.03, 0.06), "pm_liq=7000"),
        # Kalshi's book is tighter but one-sided (blank): the qualifying Polymarket book
        _prow("ust2y_par", ev.format(5.05), 14, 0.2, 0.12, "polymarket_1116514", (0.10, 0.14), "pm_liq=900"),
        _prow("ust2y_par", ev.format(5.05), 14, 0.2, np.nan, "kalshi_KX2YRDIRHM", (0.0, 0.03)),
        # another horizon (a single venue) and an options row: untouched
        _prow("ust2y_par", ev.format(5.05), 13, 0.2, 0.12, "polymarket_1116514", (0.10, 0.14), "pm_liq=900"),
        pressure._row({"run": "r"}, "spy", "close_le_701.18", 5, 0.4, market=0.45, method="rnfhs"),
    ]
    kept = pressure.dedup_venues(rows)
    K = {(r["key"], r["event"], r["horizon_sessions"]): r for r in kept}
    assert len(kept) == len(rows) - 5 and len(K) == len(kept), len(kept)
    win = {5.50: "kalshi", 5.60: "kalshi", 5.70: "polymarket", 5.75: "kalshi"}
    for k_, v_ in win.items():
        r = K[("ust30y_par", ev.format(k_), 14)]
        assert pressure.market_venue(r["market_method"]) == v_ and "other_venue=" in r["flags"], (k_, r)
    assert K[("ust30y_par", ev.format(5.50), 14)]["flags"] == "other_venue=polymarket_956929:mid=0.22:book=0.2/0.24"
    assert K[("ust30y_par", ev.format(5.70), 14)]["flags"] == (
        "pm_liq=5000;other_venue=kalshi_KX30YRDIRHM:mid=0.065:book=0.05/0.08")
    r = K[("ust2y_par", ev.format(5.05), 14)]
    assert r["market_method"] == "polymarket_1116514" and r["market"] == 0.12
    assert r["flags"] == "pm_liq=900;other_venue=kalshi_KX2YRDIRHM:mid=none:book=0/0.03:blank", r["flags"]
    assert K[("ust2y_par", ev.format(5.05), 13)]["flags"] == "pm_liq=900"
    assert K[("spy", "close_le_701.18", 5)]["market"] == 0.45
    assert pressure.dedup_venues(kept) == kept                  # one venue left per event: nothing more to do
    return {"kept": len(kept), "winners": {k: K[("ust30y_par", ev.format(k), 14)]["market_method"] for k in win}}


def test_pressure_market_clean():
    ev = "touch_ge_{:.2f}_by_2026-12-31"
    logged = pd.DataFrame([  # rows as written before A10: wide mids kept, no liquidity, both venues, interpolation
        _prow("ust2y_par", ev.format(4.91), 14, 0.51, 0.25, "kalshi_KX2YRDIRHM", (0.0, 0.5), flags="wide_book:0.00/0.50"),
        _prow("ust2y_par", ev.format(4.90), 14, 0.55, 0.355, "kalshi_KX2YRDIRHM", (0.28, 0.43)),
        _prow("ust2y_par", ev.format(4.90), 14, 0.55, 0.37, "polymarket_1116514", (0.34, 0.40)),
        _prow("ust2y_par", ev.format(5.00), 14, 0.31, 0.11, "polymarket_1116514", (0.08, 0.14)),
        _prow("ust30y_par", ev.format(5.50), 14, 0.30, 0.22, "polymarket_956929", (0.20, 0.24)),
        _prow("ust30y_par", ev.format(5.50), 14, 0.30, 0.22, "kalshi_KX30YRDIRHM", (0.21, 0.23)),
        pressure._row({"run": "r"}, "ust2y_par", ev.format(5.06), 14, 0.29, market=0.0596,
                      method="polymarket_logit_interp", detail="interpolated between 5.00 and 5.10"),
        pressure._row({"run": "r"}, "credit", "oracle_one_junk_by_2026-12-31", 14, 0.03, market=0.0515,
                      method="polymarket_1219847", flags="judgmental", detail="S&P is one notch above junk"),
        pressure._row({"run": "r"}, "spy", "close_le_701.18", 21, 0.82, market=0.79, method="rnfhs"),
        pressure._row({"run": "r"}, "vix_vix3m", "close_ge_1.10", 21, 0.2),
    ])
    before = logged.copy()
    c = pressure.pressure_market_clean(logged)
    assert logged.equals(before) and len(c) == len(logged)         # informational: the input is not changed
    c = c.set_index(["key", "event", "market_method"])
    g = lambda k, e, m: c.loc[(k, e, m)]  # noqa: E731
    r = g("ust2y_par", ev.format(4.91), "kalshi_KX2YRDIRHM")
    assert np.isnan(r["market_clean"]) and not r["clean_keep"] and r["clean_flags"] == "pm_blank:one_sided;pm_quote=0/0.5"
    r = g("ust2y_par", ev.format(4.90), "kalshi_KX2YRDIRHM")          # 0.15 wide: blank under A10, and the other venue
    assert np.isnan(r["market_clean"]) and not r["clean_keep"]
    assert r["clean_flags"] == "pm_blank:wide_book;pm_quote=0.28/0.43;duplicate_venue:kept=polymarket_1116514"
    r = g("ust2y_par", ev.format(4.90), "polymarket_1116514")
    assert math.isclose(r["market_clean"], 0.37) and r["clean_keep"]
    assert r["clean_flags"] == "liquidity_unknown;other_venue=kalshi_KX2YRDIRHM:mid=0.355:book=0.28/0.43:blank"
    assert g("ust2y_par", ev.format(5.00), "polymarket_1116514")["clean_keep"]
    assert g("ust30y_par", ev.format(5.50), "kalshi_KX30YRDIRHM")["clean_keep"]
    r = g("ust30y_par", ev.format(5.50), "polymarket_956929")
    assert not r["clean_keep"] and r["clean_flags"].endswith("duplicate_venue:kept=kalshi_KX30YRDIRHM")
    r = g("ust2y_par", ev.format(5.06), "polymarket_logit_interp")
    assert np.isnan(r["market_clean"]) and r["clean_flags"] == "pm_blank:interpolated;pm_interp=0.0596"
    r = g("credit", "oracle_one_junk_by_2026-12-31", "polymarket_1219847")
    assert np.isnan(r["market_clean"]) and r["clean_flags"] == "clean_unchecked:book_not_in_row"
    r = g("spy", "close_le_701.18", "rnfhs")
    assert r["market_clean"] == 0.79 and r["clean_keep"] and math.isclose(r["gap_clean"], 0.03)
    assert not g("vix_vix3m", "close_ge_1.10", "none")["clean_keep"]
    assert int(c["clean_keep"].sum()) == 4 and int(logged["market"].notna().sum()) == 9
    return {"clean_rows": int(c["clean_keep"].sum()), "of_market_rows": int(logged["market"].notna().sum())}


def _synthetic_inputs(t0: pd.Timestamp) -> dict:
    """Series and books for an offline pressure.compute: par 2y and 30y, ^TYX, VIX, VIX3M, HYG/IEF, HY OAS, BB,
    BBB, and the 2y / 30y / Oracle prediction-market books."""
    rng = np.random.default_rng(31)
    d = pd.bdate_range("2005-01-03", t0)

    def walk(last, sd, n=len(d)):
        x = np.cumsum(rng.standard_normal(n) * sd)
        return pd.Series(last + x - x[-1], index=d[-n:])
    y2, y30, tyx = walk(4.95, 0.06), walk(5.30, 0.05), walk(5.32, 0.05)
    vix = np.exp(walk(np.log(18.0), 0.06))
    vix3 = vix * np.exp(0.06 + 0.01 * rng.standard_normal(len(d)))
    hyg, ief = np.exp(walk(4.4, 0.004)), np.exp(walk(4.55, 0.003))
    yh = pd.concat([pd.DataFrame({"date": d, "ticker": tk, "close": s_.to_numpy(), "adj_close": s_.to_numpy()})
                    for tk, s_ in (("^TYX", tyx), ("^VIX", vix), ("^VIX3M", vix3), ("HYG", hyg), ("IEF", ief),
                                   ("SPY", hyg * 100))], ignore_index=True)
    dh = pd.bdate_range("2023-06-01", t0)
    hy = np.exp(walk(np.log(3.1), 0.012, len(dh)))
    mk = {"pm_2y_high": [_pm("4.90%", 0.34, 0.40), _pm("5.00%", 0.08, 0.14), _pm("5.05%", 0.02, 0.30),
                         _pm("5.10%", 0.014, 0.064), _pm("5.20%", 0.01, 0.03, liq=300.0)],
          "ks_2y_high": [_ks(4.89, 0.28, 0.43, liq=8000.0), _ks(4.99, 0.09, 0.13), _ks(5.04, 0.0, 0.10),
                         _ks(4.69, 0.0, 1.0, last=0.99, status="finalized")],
          "pm_30y_high": [_pm("5.50%", 0.20, 0.24, liq=5000.0), _pm("5.60%", 0.10, 0.13, liq=4000.0),
                          _pm("5.70%", 0.05, 0.08, liq=5000.0), _pm("5.40%", 0.999, 1.0, closed=True)],
          "ks_30y_high": [_ks(5.49, 0.21, 0.23), _ks(5.59, 0.10, 0.13, liq=9000.0), _ks(5.69, 0.05, 0.08)],
          "pm_orcl_junk": [_pm("December 31, 2026", 0.034, 0.069, last=0.035, liq=2000.0),
                           _pm("June 30, 2027", 0.21, 0.22)],
          "pm_spy_dec": []}
    return {"par": {"2 Yr": y2, "30 Yr": y30}, "yahoo": yh, "cboe": {"VIX": vix, "VIX3M": vix3},
            "fred": {"BAMLH0A0HYM2": hy, "BAMLH0A1HYBB": hy * 0.6, "BAMLC0A4CBBB": hy * 0.35}, "mk": mk}


def _run_compute(mod, inp: dict, t0: pd.Timestamp, n_paths: int = 3000):
    """mod.compute on the synthetic inputs, with every pressdata fetch replaced (no network, no archive written)."""
    saved = {k: getattr(pdx, k) for k in ("par_series", "yahoo", "cboe", "fred", "snapshot_markets")}
    try:
        pdx.par_series = lambda tenor="2 Yr", start="1990-01-01": inp["par"][tenor].copy()
        pdx.yahoo = lambda *a, **k: inp["yahoo"].copy()
        pdx.cboe = lambda name, **k: inp["cboe"][name].copy()
        pdx.fred = lambda s, **k: inp["fred"][s].copy()
        pdx.snapshot_markets = lambda spec, run_id: copy.deepcopy(inp["mk"])
        return mod.compute(t0, "am", f"{t0:%Y-%m-%d}_am_test", t0 + pd.Timedelta(hours=14, minutes=40),
                           n_paths=n_paths, skip_spy=True)
    finally:
        for k, v in saved.items():
            setattr(pdx, k, v)


def test_pressure_compute_offline():
    t0 = pd.Timestamp("2026-12-10")
    inp = _synthetic_inputs(t0)
    df, man = _run_compute(pressure, inp, t0)
    assert man["engine"] == "pressure-1.3" and df["model_version"].str.contains("market=A6").all()   # A11 (supply-pressure)
    assert (df["exit_day"].astype(str).str.len() == 10).all(), df[df["exit_day"].astype(str).str.len() != 10]
    # R4: the 12 judgmental credit rows carry their window end, the h-th session after t0 (PRESSURE.md section 1)
    cj = df["key"].eq("credit") & df["event"].isin(list(pressure.CREDIT_JUDGMENT) + ["second_break"])
    assert cj.sum() == 12
    sa = pressure.sessions_after(t0, 21)
    for r in df[cj].itertuples():
        assert r.exit_day == {1: "2026-12-11", 5: "2026-12-17", 21: "2027-01-12"}[r.horizon_sessions], r
        assert r.exit_day == f"{sa[r.horizon_sessions - 1]:%Y-%m-%d}"
    # PS-3: rms63/rms252 in every rates row, from the series' own changes
    rates = df[df["key"].isin(["ust2y_par", "ust30y_tyx", "ust30y_par"])]
    assert len(rates) and rates["detail"].str.contains("rms63/rms252 ").all()
    d2 = (inp["par"]["2 Yr"].diff() * 100).dropna().to_numpy()
    want = math.sqrt(np.mean(d2[-63:] ** 2)) / math.sqrt(np.mean(d2[-252:] ** 2))
    assert rates[rates["key"] == "ust2y_par"]["detail"].str.contains(f"rms63/rms252 {want:.3f} (", regex=False).all()
    assert pressure.rms_ratio_text(d2[:100]) == "rms63/rms252 n/a"
    # R5: the quote rule, one row per event, the interpolation out of the market cell
    lad = df[df["market_method"].str.startswith(("polymarket", "kalshi"))]
    assert not lad.duplicated(["key", "event", "horizon_sessions"]).any()
    M = lad.set_index(["key", "event"])
    e2 = lambda k: ("ust2y_par", f"touch_ge_{k:.2f}_by_2026-12-31")     # noqa: E731
    e30 = lambda k: ("ust30y_par", f"touch_ge_{k:.2f}_by_2026-12-31")   # noqa: E731
    assert M.loc[e2(4.90), "market_method"] == "polymarket_1116514" and math.isclose(M.loc[e2(4.90), "market"], 0.37)
    assert "other_venue=kalshi_KX2YRDIRHM:mid=0.355:book=0.28/0.43:blank" in M.loc[e2(4.90), "flags"]
    assert M.loc[e2(5.00), "market_method"] == "kalshi_KX2YRDIRHM" and math.isclose(M.loc[e2(5.00), "market"], 0.11)
    assert "other_venue=polymarket_1116514:mid=0.11:book=0.08/0.14" in M.loc[e2(5.00), "flags"]
    assert np.isnan(M.loc[e2(5.05), "market"]) and M.loc[e2(5.05), "market_method"] == "polymarket_1116514"
    assert math.isclose(M.loc[e2(5.10), "market"], 0.039)
    assert np.isnan(M.loc[e2(5.20), "market"]) and "pm_blank:low_liquidity" in M.loc[e2(5.20), "flags"]
    assert [M.loc[e30(k), "market_method"][:5] for k in (5.50, 5.60, 5.70)] == ["kalsh", "kalsh", "polym"]
    ip = M.loc[e2(5.06)]
    pm = pressure.logit_interp(0.11, 0.039, 5.00, 5.10, 5.06)           # rungs with a value: 5.00 and 5.10, not 5.05
    assert ip["market_method"] == "polymarket_logit_interp" and np.isnan(ip["market"])
    assert f"pm_blank:interpolated;pm_interp={pm:.4g}" in ip["flags"], ip["flags"]
    assert ip["detail"].startswith("interpolated between 5.00 and 5.10; rms63/rms252 ")
    orc = df[df["event"] == "oracle_one_junk_by_2026-12-31"].iloc[0]
    assert math.isclose(orc["market"], 0.0515) and orc["detail"].endswith("; yes bid/ask 0.034/0.069")
    assert orc["flags"] == "judgmental;pm_liq=2000", orc["flags"]
    clean = pressure.pressure_market_clean(df)                          # a no-op on A10 rows
    assert clean["clean_keep"].sum() == df["market"].notna().sum()
    assert np.allclose(clean["market_clean"], df["market"], equal_nan=True)
    out = {"rows": len(df), "market_rows": int(df["market"].notna().sum()), "pm_interp": round(pm, 4)}
    old = pre_a10("pressure.py")
    if old is None:
        out["pre_a10"] = "skipped: pre-A10 code not available"
        return out
    dfo, _ = _run_compute(old, inp, t0)
    key = ["key", "event", "horizon_sessions", "market_method"]
    J = df.merge(dfo, on=key, how="left", suffixes=("", "_old"), indicator=True)
    assert (J["_merge"] == "both").all() and len(J) == len(df), (len(J), len(df))
    # the rows A10 removes are exactly the losing venue of each duplicated event (3 on the 2y, 3 on the 30y)
    gone = dfo.merge(df[key], on=key, how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    lost = sorted((r.event[9:13], r.market_method) for r in gone.itertuples())
    assert lost == [("4.90", "kalshi_KX2YRDIRHM"), ("5.00", "polymarket_1116514"), ("5.05", "kalshi_KX2YRDIRHM"),
                    ("5.50", "polymarket_956929"), ("5.60", "polymarket_956929"), ("5.70", "kalshi_KX30YRDIRHM")], lost
    assert len(dfo) - len(df) == 6
    assert np.array_equal(J["model"].to_numpy(float), J["model_old"].to_numpy(float), equal_nan=True)
    r2 = J["other_name"].eq("rw63_pathboot_challenger")     # A11 (T4 R2): fills only the 2y touch rows' empty `other`
    assert J.loc[r2, "other_old"].isna().all() and J.loc[r2, "key"].eq("ust2y_par").all()
    assert np.array_equal(J.loc[~r2, "other"].to_numpy(float), J.loc[~r2, "other_old"].to_numpy(float), equal_nan=True)
    cjj = J["key"].eq("credit") & J["event"].isin(list(pressure.CREDIT_JUDGMENT) + ["second_break"])
    assert (J.loc[cjj, "exit_day_old"].fillna("") == "").all()          # blank before A10
    assert (J.loc[~cjj, "exit_day"] == J.loc[~cjj, "exit_day_old"]).all()
    out["pre_a10"] = (f"{len(J)} rows: model, other and the exit days equal the pre-A10 compute (+12 credit exit "
                      "days); the 6 rows removed are the losing venues")
    return out


# =============================================================================== 7-8: simulation lows, SPY

def _bp(rng, J=3, M=400, split=False):
    own = []
    for _ in range(J):
        z = rng.standard_t(5, size=(M, 4)) * np.array([0.3, 0.5, 0.5, 0.8])
        z[:, 1] = np.abs(z[:, 1])
        z[:, 2] = -np.abs(z[:, 2])
        z[:, 3] = np.clip(z[:, 3], z[:, 2], z[:, 1])
        own.append(z)
    bp = simbatch.BatchPools.build(own, np.concatenate(own), 0.3)
    return simlive.add_segment_cgf(bp) if split else bp


def _sim_cases():
    J, npj = 3, 700
    jj = np.repeat(np.arange(J), npj)
    b = dict(w=np.array([2e-5, 3e-5, 1.5e-5]), s2=np.array([4e-4, 9e-4, 2.5e-4]), ratio=np.array([1.1, 0.9, 1.0]),
             mu=np.array([3e-4, 4e-4, 2e-4]), H=np.array([10, 25, 40]))
    b["q0"] = b["s2"] * 1.1
    kap = np.tile(np.linspace(1.3, 1.1, 50), (J, 1))
    cps = np.array([[5, 20], [10, 30], [15, 45]])
    cap = np.array([3e-4, 2e-3, 1e-3])
    P = {"gjr": SimpleNamespace(a=0.03, g=0.05, b=0.9, rho=0.0, phi=0.0),
         "cgarchx": SimpleNamespace(a=0.07, g=0.04, b=0.8, rho=0.995, phi=0.02)}
    cases = [  # (kind, split, keywords): real exit barriers throughout
        ("gjr", False, dict(up=1.20, dn=0.85, checkpoints=cps)),
        ("gjr", False, dict(up=np.array([1.15, 1.25, 1.30]), dn=np.array([0.9, 0.85, 0.8]), kappa=kap,
                            checkpoints=cps, keep_closes=12, keep_path=30, s2_cap=cap)),
        ("cgarchx", False, dict(up=1.20, dn=0.85, keep_path=8)),
        ("gjr", True, dict(up=1.20, dn=0.85, kappa=kap, keep_path=21, lv=(np.full(J, -2.0), np.full(J, 1.0)),
                           s2_cap=cap)),
        ("gjr", True, dict(up=np.array([1.1, 1.2, 1.3]), dn=np.array([0.92, 0.85, 0.8]), checkpoints=cps,
                           keep_closes=40)),
    ]
    return jj, b, P, cases


def test_simlive_lows_identity():
    old = pre_a10("simlive.py")
    jj, b, P, cases = _sim_cases()
    out = {}
    for i, (kind, split, kw) in enumerate(cases):
        bp = _bp(np.random.default_rng(100 + i), split=split)
        args = (bp, jj, kind, P[kind], b["w"], b["s2"], b["q0"], b["ratio"], b["mu"], b["H"])
        new = simlive.simulate(*args, np.random.default_rng(7 + i), split=split, **kw)
        n_exit = int((new["etype"] < 2).sum())
        assert 0 < n_exit < len(jj), (i, n_exit)                      # the barriers bind on some paths
        kp = kw.get("keep_path", 0)
        if kp:
            pth = new["path"]
            lo = pth["low"]
            assert lo.shape == (len(jj), kp) and np.array_equal(lo[:, 0], new["low1"]), i
            assert np.all(lo <= np.minimum(pth["open"], pth["close"])) and np.all(lo <= pth["high"]), i
            bare = simlive.simulate(*args, np.random.default_rng(7 + i), split=split,
                                    **{k: v for k, v in kw.items() if k != "keep_path"})
            assert bare["path"] is None
            for k in ("etype", "eday", "ret", "low1", "cp", "closes"):
                assert (bare[k] is None and new[k] is None) or np.array_equal(bare[k], new[k]), (i, k)
        else:
            assert new["path"] is None
        if old is None:
            continue
        ref = old.simulate(*args, np.random.default_rng(7 + i), split=split, **kw)
        assert set(ref) == set(new), (i, set(ref) ^ set(new))
        for k, v in ref.items():
            if k == "path" and v is not None:
                assert set(new["path"]) == set(v) | {"low"}, (i, set(new["path"]))
                for kk, vv in v.items():
                    assert np.array_equal(vv, new["path"][kk]), (i, kk)
            elif v is None:
                assert new[k] is None, (i, k)
            else:
                assert np.array_equal(v, new[k]), (i, k)
        out[f"case{i}"] = f"{kind}{' split' if split else ''}: {n_exit} exits, every pre-A10 output identical"
    if old is None:
        out["pre_a10"] = "skipped: pre-A10 code not available"
    return out


def test_spy_lows_dividend_and_ladder():
    rng = np.random.default_rng(41)
    n, H, S0 = 4000, 21, 700.0
    t0 = pd.Timestamp("2026-12-10")
    fut = pressure.sessions_after(t0, H + 30)
    close = S0 * np.exp(np.cumsum(rng.standard_normal((n, H)) * 0.012, axis=1))
    opn = np.concatenate([np.full((n, 1), S0), close[:, :-1]], axis=1) * np.exp(rng.standard_normal((n, H)) * 0.003)
    low = np.minimum(opn, close) * np.exp(-np.abs(rng.standard_normal((n, H))) * 0.006)
    out = {"B1": {"close": close.copy(), "open": opn.copy(), "sd": 0.012},
           "K1": {"close": close.copy(), "low": low.copy()}, "flags": []}
    pressure.p_dividend(out, t0, fut, H, S0)
    k_ex = pressure.div_k_ex(t0, fut, H)
    f = 1 - pressure.SPY_DIV["amount"] / S0
    assert 0 < k_ex < H and out["div_applied"]["session_index"] == k_ex and fut[k_ex] == pressure.SPY_DIV["ex"]
    assert np.array_equal(out["K1"]["low"][:, :k_ex], low[:, :k_ex])
    assert np.array_equal(out["K1"]["low"][:, k_ex:], low[:, k_ex:] * f)
    for m, x, src in (("K1", "close", close), ("B1", "close", close), ("B1", "open", opn)):
        assert np.array_equal(out[m][x][:, k_ex:], src[:, k_ex:] * f) and np.array_equal(out[m][x][:, :k_ex], src[:, :k_ex])
    lad = pd.DataFrame([{"K": 690.0, "p": 0.69, "bid": 0.66, "ask": 0.72, "liq": 3000.0, "flag": "pm_liq=3000", "label": "↓ $690"},
                        {"K": 650.0, "p": np.nan, "bid": 0.1, "ask": 0.3, "liq": 3000.0,
                         "flag": "pm_blank:wide_book;pm_quote=0.1/0.3;pm_liq=3000", "label": "↓ $650"},
                        {"K": 400.0, "p": 0.01, "bid": 0.0, "ask": 0.02, "liq": 3000.0, "flag": "", "label": "↓ $400"}])
    end = pressure.MARKET_END
    nd = int((fut <= end).sum())
    qlow = low * 0.995
    res = {}
    for lab, q in (("clean", {"low": qlow, "gate": []}), ("gated", {"low": qlow, "gate": ["iv_rmse"]}),
                   ("no_lows", {"close": close, "gate": []}), ("none", None)):
        sp = dict(out, **({"Q": q} if q is not None else {}))
        rows = pressure.spy_ladder_rows({"run": "r"}, sp, lad, fut, end, S0)
        assert [r["event"] for r in rows] == ["touch_le_690_by_2026-12-31", "touch_le_650_by_2026-12-31"]
        for r, K in zip(rows, (690.0, 650.0)):
            assert r["other_name"] == "K1_lows_challenger" and r["model_engine"] == "B1_bridge"
            assert r["other"] == float((out["K1"]["low"][:, :nd] <= K).any(1).mean()), r
            pt = pressure.bridge_touch_down(out["B1"]["open"][:, :nd], out["B1"]["close"][:, :nd], K, 0.012 ** 2)
            assert r["model"] == float(1 - np.prod(1 - pt, axis=1).mean())
            qf = f"q_options_touch={float((qlow[:, :nd] <= K).any(1).mean()):.3f}"
            assert (qf in r["flags"].split(";")) == (lab == "clean") and r["flags"].count("q_options_touch") == (lab == "clean")
        res[lab] = [(round(r["model"], 3), round(r["other"], 3), r["flags"]) for r in rows]
    assert rows[0]["market"] == 0.69 and np.isnan(rows[1]["market"]) and "pm_blank:wide_book" in rows[1]["flags"]
    return {"k_ex": k_ex, "clean": res["clean"]}


# =============================================================================== 9: supply

def _ornn_frame(rng):
    d = pd.date_range("2026-09-21", "2026-12-10", freq="D")
    k = int((d <= S.FIT_END).sum())
    t = np.arange(len(d))
    rows = []
    for g, lv0, s1, s2 in (("H100", 2.6, 0.002, -0.004), ("H200", 3.4, 0.003, 0.001),
                           ("B200", 6.5, 0.004, 0.0005), ("B300", 9.0, -0.002, -0.003)):
        trend = np.where(t < k, s1 * t, s1 * k + s2 * (t - k))
        rows.append(pd.DataFrame({"gpu": g, "date": d,
                                  "value": lv0 * np.exp(trend + np.cumsum(rng.standard_normal(len(d)) * 0.004))}))
    return pd.concat(rows, ignore_index=True)


def test_ornn_sensitivities_and_horizon():
    assert S.ORNN_EVAL_HORIZONS == (7, 14, 21, 28)
    assert S.ornn_beyond_flag(pd.Period("2027-01", freq="M"), "2026-12-10") == ["beyond_validated_horizon:days=52"]
    assert S.ornn_beyond_flag(pd.Period("2026-12", freq="M"), "2026-12-10") == []
    assert S.ornn_beyond_flag(pd.Period("2026-12", freq="M"), "2026-12-03") == []          # 28 days: validated
    assert S.ornn_beyond_flag(pd.Period("2026-12", freq="M"), "2026-12-02") == ["beyond_validated_horizon:days=29"]
    o = _ornn_frame(np.random.default_rng(51))
    fe, last_day = S.FIT_END, pd.Timestamp("2026-12-10")
    gs = ("H100", "B300")
    params = {g: S.ornn_fit(o[o["gpu"] == g], fe) for g in gs}
    sens = S.ornn_drift_sens_params(o, params, fe, last_day)
    assert list(sens) == ["zero", "last_reading_slope"]
    (p0, qf0), (pl, qfl) = sens["zero"], sens["last_reading_slope"]
    assert qfl == S.ornn_q_floor(params) and qf0 == S.ornn_q_floor(p0) and set(p0) == set(pl) == set(gs)
    out = {}
    for g in gs:
        dg = o[o["gpu"] == g]
        assert p0[g]["mu"] == 0.0 and p0[g]["mu_sd"] == 0.0 and p0[g] == S.ornn_fit(dg, fe, mult=0.0)
        mu_l, sd_l = S.drift_rule(dg["date"], np.log(dg["value"]), last_day)
        assert (pl[g]["mu"], pl[g]["mu_sd"]) == (mu_l, sd_l) and mu_l != params[g]["mu"]
        assert all(pl[g][k] == params[g][k] for k in ("q", "w", "phi", "n_fit"))
        out[g] = {"drift_per_30d_fit_end": round(30 * params[g]["mu"], 4), "last_reading": round(30 * mu_l, 4)}
    return out


def test_interval_sensitivity_draws():
    rng = np.random.default_rng(61)
    e = list(rng.standard_normal(52) * 0.05 + 0.01)
    assert S.interval_sens_label("tsmc_eG") == "t3x1.73" and S.interval_sens_label("odm_Wistron") == "t3x1.73"
    assert S.interval_sens_label("odm_Gigabyte") == "scale1.20" and S.interval_sens_label("odm_Quanta") == ""
    assert S.interval_sens_draws("odm_Quanta", e) is None and S.interval_sens_draws("tsmc_eG", e[:2]) is None
    # scale 1.20: common random numbers with production -> production's draws scaled by 1.2 about the error mean
    g = np.random.default_rng(5)
    gc = copy.deepcopy(g)
    prod = S.err_draws(e, 4000, g)
    alt = S.interval_sens_draws("odm_Gigabyte", e, 4000, gc)
    m = float(np.mean(e))
    assert np.allclose(alt - m, 1.2 * (prod - m), rtol=1e-9, atol=1e-12)
    g2 = np.random.default_rng(5)
    S.err_draws(e, 4000, g2)
    assert g.bit_generator.state == g2.bit_generator.state          # production's generator is not advanced by it
    # t3: its own child generator; scale = sample sd x sqrt(1 + 1/k); the quartiles of t3 times that scale
    k = 21
    t3 = S.interval_sens_draws("tsmc_eG", e[:k], 200000)
    sc = float(np.std(e[:k], ddof=1)) * math.sqrt(1 + 1 / k)
    child = np.random.default_rng([S.SEED, 1010, k, sum(map(ord, "tsmc_eG"))])
    assert np.allclose(t3, np.mean(e[:k]) + child.standard_t(3, 200000) * sc, rtol=1e-12, atol=1e-15)
    iqr = np.subtract(*np.quantile(t3, [0.75, 0.25]))
    assert abs(iqr / (2 * stats.t.ppf(0.75, 3) * sc) - 1) < 0.02
    assert S.interval_sens_flag("tsmc_eG", t3, lambda v: v > 0) == [f"interval_sens=t3x1.73:{np.mean(t3 > 0):.3f}"]
    q05, q95 = np.quantile(t3, [0.05, 0.95])
    assert S.interval_sens_flag("tsmc_eG", t3) == [f"interval_sens_q90=t3x1.73:{q05:.4g}/{q95:.4g}"]
    assert S.interval_sens_flag("odm_Quanta", t3, lambda v: v > 0) == [] and S.interval_sens_flag("tsmc_eG", None) == []
    return {"t3_iqr_ratio": round(float(iqr / (2 * stats.t.ppf(0.75, 3) * sc)), 4)}


def _supply_rows(mod, section: str, origin: pd.Timestamp, val: dict) -> tuple[pd.DataFrame, dict]:
    R = mod.Rows(origin, "test", "v", base=pd.Timestamp("2026-12-10"), now_ny=pd.Timestamp("2026-12-11 07:00"))
    R.asof_utc = pd.Timestamp("2026-12-11 12:00", tz="UTC")       # quotes fetched that morning are usable
    diag = {}
    {"gpu": lambda: mod.build_gpu(R, origin, "never", diag, val),
     "tsmc": lambda: mod.build_tsmc(R, origin, "never", diag),
     "odm": lambda: mod.build_odm(R, origin, diag)}[section]()
    return pd.DataFrame(R.rows), diag


def test_supply_flags_leave_models_unchanged():
    """build_gpu, build_tsmc and build_odm on the offline caches: model, market and exit_day equal the pre-A10 code's
    (the sensitivities use their own generators or a copy of the shared one), every pre-A10 flag is kept, and A10's
    flags are where it puts them."""
    if not ((S.RAW / "mops_panel.parquet").exists() and S.VALID.exists()):
        return "skipped: no supply caches under data/raw/edge/supply"
    origin = pd.Timestamp("2026-12-11")
    val = json.loads(S.VALID.read_text())
    old = pre_a10("supply.py")
    out = {}
    for sec in ("gpu", "tsmc", "odm"):
        a, diag = _supply_rows(S, sec, origin, val)
        assert len(a), sec
        if old is not None:
            b, _ = _supply_rows(old, sec, origin, val)
            ref = "pre-A10 code"
        else:
            saved = (S.ornn_drift_sens_params, S.INTERVAL_SENS)
            S.ornn_drift_sens_params, S.INTERVAL_SENS = (lambda *x, **y: {}), {}
            try:
                b, _ = _supply_rows(S, sec, origin, val)
            finally:
                S.ornn_drift_sens_params, S.INTERVAL_SENS = saved
            ref = "new code without the sensitivities"
        assert len(a) == len(b), (sec, len(a), len(b))
        for c in ("key", "event", "exit_day", "horizon_sessions", "model", "market", "unit", "market_method"):
            assert a[c].equals(b[c]), (sec, c)
        for fa, fb in zip(a["flags"].fillna(""), b["flags"].fillna("")):
            assert set(filter(None, fb.split(";"))) <= set(fa.split(";")), (sec, fa, fb)
        fl = a["flags"].fillna("")
        if sec == "gpu":
            orn = a[a["key"].str.startswith("ornn_avg_")]
            lad = orn[orn["event"].str.startswith("p_above_")]
            assert len(lad) and lad["flags"].str.contains(r"drift_sens=zero:[01]\.\d{3}/last_reading_slope:[01]\.\d{3}").all()
            assert orn["flags"].str.contains("drift_end=2026-11-27", regex=False).all()
            for r in orn.itertuples():
                g = r.key.split("_")[2].upper()
                want = S.ornn_beyond_flag(pd.Period(r.key[-7:], freq="M"), diag[f"ornn_{g}"]["last_obs"])
                assert ("beyond_validated_horizon" in r.flags) == bool(want) and all(w in r.flags for w in want), r
            assert orn[orn["key"].str.endswith("2027-01")]["flags"].str.contains("beyond_validated_horizon").all()
            assert not fl[~a["key"].str.startswith("ornn_avg_")].str.contains("drift_end|last_reading_slope").any()
            out[sec] = {"ornn_ladder_rows": int(len(lad)), "jan_rows": int(orn["key"].str.endswith("2027-01").sum()),
                        "example": [f for f in lad["flags"].iloc[0].split(";") if f.startswith(("drift_", "beyond"))]}
        else:
            hit = fl.str.contains("interval_sens")
            want = ({"tsmc_rev_2026-12"} if sec == "tsmc" else
                    {"odm_wistron_2026-12", "odm_yoy_wistron_2026-12", "odm_gigabyte_2026-12", "odm_yoy_gigabyte_2026-12"})
            assert set(a[hit]["key"]) == want, (sec, set(a[hit]["key"]))
            pr = a[hit & (a["unit"] == "prob")]
            assert len(pr) and pr["flags"].str.contains(r"interval_sens=(?:t3x1\.73|scale1\.20):[01]\.\d{3}").all()
            assert a[hit & (a["unit"] != "prob")]["flags"].str.contains("interval_sens_q90=").all()
            assert not fl[~a["key"].isin(want)].str.contains("interval_sens").any()
            out[sec] = {f"{r.key}/{r.event}": [f for f in r.flags.split(";") if f.startswith("interval_sens=")][0]
                        for r in pr.itertuples()}
        out[f"{sec}_reference"] = ref
    return out


if __name__ == "__main__":
    for t in (test_c1_fit_and_application, test_move_rows_other_is_p0_market_unchanged, test_orcl_ladder_context,
              test_pressure_quote_rule, test_pressure_one_venue, test_pressure_market_clean,
              test_pressure_compute_offline, test_simlive_lows_identity, test_spy_lows_dividend_and_ladder,
              test_ornn_sensitivities_and_horizon, test_interval_sensitivity_draws,
              test_supply_flags_leave_models_unchanged):
        print(f"{t.__name__}: {t()}")
