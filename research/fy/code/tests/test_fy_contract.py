"""LIVE_LETF 19.1 T15-T16: the interface contract of 18.3 (schemas U, F, C, E, FC and their invariants, filter_state's
caps and start rules, the pm update) and the parameter file (canonical hashing, refusal of a changed byte, model
version, synthetic flag). Synthetic data only, except that the frozen files, when present, are checked to load."""
import json
import math
import re

import numpy as np
import pandas as pd
import pytest

import fy_model as M
import fy_model_helpers as HP

ENTRY = "2026-12-18"


# ------------------------------------------------------------------------------------------------- set-up

def _universe(run_kind: str):
    """Seven underlyings covering own pools, peers, an earnings block, an unknown report, a too-new name and one that
    fails; eleven funds."""
    pm = run_kind == "pm"
    part = (lambda x: x) if pm else (lambda x: float("nan"))
    U = pd.DataFrame([
        HP.ustate_row("SPX", "broad", h=1.2e-4, q=1.5e-4, partial=part(-0.004), n_paths=1500),
        HP.ustate_row("SOX", "sector", h=4e-4, q=3.5e-4, partial=part(0.011), n_paths=1500, n_hist=400),
        HP.ustate_row("NVDA", "single", h=9e-4, q=8e-4, partial=part(0.02), react_k=7.0, n_paths=1500),
        HP.ustate_row("INTC", "single", h=6e-4, q=6e-4, partial=part(-0.01), earn_status="none_found",
                      n_paths=1500),
        HP.ustate_row("ZZZA", "single", h=8e-4, q=7e-4, partial=part(0.0), react_k=1.0, n_paths=10000),
        HP.ustate_row("NEWB", "sector", h=3e-4, q=3e-4, partial=part(0.0), n_hist=40, n_paths=1500),
        HP.ustate_row("BADX", "broad", h=-1.0, q=1e-4, partial=part(0.0), n_paths=1500),
    ], columns=list(M.U_COLUMNS))
    F = HP.funds_frame([("SPXL", "SPX", 3, 0.0091, 10.0), ("SPXS", "SPX", -3, 0.0107, 10.0),
                        ("SOXL", "SOX", 3, 0.0075, 10.0), ("SOXS", "SOX", -3, 0.0097, 10.0),
                        ("NVDU", "NVDA", 2, 0.0104, 10.0), ("NVDD", "NVDA", -2, 0.0110, 10.0),
                        ("INTW", "INTC", 2, 0.0100, 10.0), ("ZZZU", "ZZZA", 2, 0.0120, 10.0),
                        ("NEWU", "NEWB", 2, 0.0095, 10.0), ("BADU", "BADX", 2, 0.0090, 10.0),
                        ("SSO", "SPX", 2, 0.0089, 10.0)])
    return U, F


@pytest.fixture(scope="module")
def params():
    return M.make_test_params(0)


@pytest.fixture(scope="module", params=["am", "pm"])
def run(request, params):
    U, F = _universe(request.param)
    cal = HP.calendar_frame(ENTRY)
    fc = M.forecast(params, U, F, cal, run_kind=request.param, entry_session=ENTRY, workers=2)
    return request.param, U, F, cal, fc


# --------------------------------------------------------------------------------------------- T15 schemas

def test_t15_input_schemas_and_exit_grid():
    assert M.U_COLUMNS == ("underlying_key", "model_group", "asof", "n_hist", "h", "q", "ss62", "sigma_c_d",
                           "partial", "react_today", "react_k", "earn_status", "rf", "n_paths", "flags")
    assert M.F_COLUMNS == ("ticker", "underlying_key", "L", "c", "cost_side_bps")
    assert M.C_COLUMNS == ("k", "session", "d", "half_day")
    assert M.E_COLUMNS == ("exit_id", "tp", "stop", "max_hold", "earn_cut", "headline", "in_S")
    g = M.exit_grid()
    assert tuple(g.columns) == M.E_COLUMNS and len(g) == 55
    pre = g[g["earn_cut"] == "pre"]
    assert len(pre) == 54 and g.iloc[-1]["exit_id"] == "tp20_s15_h30_thru" and g.iloc[-1]["earn_cut"] == "thru"
    key = [(-1 if pd.isna(r.tp) else r.tp, -1 if pd.isna(r.stop) else r.stop, r.max_hold)
           for r in pre.itertuples()]
    assert key == sorted(key)                                    # tp outer, stop middle, hold inner
    assert g["headline"].sum() == 1 and g.loc[g["headline"] == 1, "exit_id"].item() == "tp20_s15_h30"
    assert g.loc[g["in_S"] == 1, "exit_id"].tolist() == ["tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30"]
    assert g["tp"].dtype == np.float64 and g["stop"].dtype == np.float64
    assert pd.api.types.is_integer_dtype(g["max_hold"]) and set(g["max_hold"]) == {5, 10, 30}


def test_t15_fc_schema_order_and_invariants(run):
    kind, U, F, cal, fc = run
    grid = M.exit_grid()
    M.check_forecast_frame(fc, F, grid)                          # the runner's own check passes
    assert list(fc.columns) == list(M.FC_COLUMNS)
    assert isinstance(fc.index, pd.RangeIndex) and fc.index.start == 0
    floats = [c for c in fc.columns if c not in M.INT_COLUMNS + M.STR_COLUMNS]
    assert all(fc[c].dtype == np.float64 for c in floats)
    assert all(fc[c].dtype == np.int64 for c in M.INT_COLUMNS)
    assert all(isinstance(x, str) for c in M.STR_COLUMNS for x in fc[c])
    # funds order, then grid order; _thru rows only for single-stock underlyings
    groups = dict(zip(U["underlying_key"], U["model_group"]))
    pos = 0
    for f in F.itertuples():
        n = 55 if groups[f.underlying_key] == "single" else 54
        blk = fc.iloc[pos:pos + n]
        assert (blk["ticker"] == f.ticker).all() and (blk["L"] == f.L).all()
        assert blk["exit_id"].tolist() == grid["exit_id"].tolist()[:n]
        pos += n
    assert pos == len(fc)
    for eng in ("m", "c"):
        P = fc[[f"p_tp_{eng}", f"p_stop_{eng}", f"p_time_{eng}"]].to_numpy()
        ok = np.isfinite(P).all(axis=1)
        assert np.all(np.abs(P[ok].sum(axis=1) - 1) <= 1e-9)
        assert np.all(P[ok & fc["tp"].isna().to_numpy(), 0] == 0)
        assert np.all(P[ok & fc["stop"].isna().to_numpy(), 1] == 0)
        q = fc[[f"r_q05_{eng}", f"r_q25_{eng}", f"r_q50_{eng}", f"r_q75_{eng}", f"r_q95_{eng}"]].to_numpy()
        assert np.all(np.diff(q[ok], axis=1) >= -1e-12)          # quantiles are ordered
        assert np.all(q[ok] >= -1 - 1e-12)                        # a fund cannot lose more than everything
    assert (fc["hold_eff"] <= fc["max_hold"]).all() and (fc["hold_eff"] >= 0).all()
    # flags: known names, in the fixed order
    for s in fc["model_flags"]:
        names = [x.split(":")[0] for x in s.split(";") if x]
        assert all(x in M.FLAG_ORDER for x in names)
        assert names == sorted(names, key=M.FLAG_ORDER.index)


def test_t15_rows_of_each_case(run):
    kind, U, F, cal, fc = run
    by = {t: fc[fc["ticker"] == t] for t in F["ticker"]}
    fcols = list(M.FORECAST_COLUMNS)
    pcols = [f"{p}_{e}" for e in ("m", "c") for p in ("p_tp", "p_stop", "p_time", "e_ret", "r_q50", "sigma")]
    # own pool, enough history: full forecasts, no flags
    spx = by["SPXL"]
    assert np.isfinite(spx[pcols].to_numpy()).all() and (spx["model_flags"] == "").all()
    # sector name with a short history (n_hist 400 < 500): short_history
    assert (by["SOXL"]["model_flags"] == "short_history").all()
    # NVDA: report reaction at k = 7 -> pre exits held at most 6 sessions; the thru row keeps its 30
    nv = by["NVDU"].set_index("exit_id")
    assert nv.loc["tp20_s15_h30", "hold_eff"] == 6 and nv.loc["tp20_s15_h5", "hold_eff"] == 5
    assert nv.loc["tp20_s15_h30_thru", "hold_eff"] == 30
    assert np.isfinite(nv[pcols].to_numpy()).all()
    # INTC: no report found -> earn_unknown; in the fit without an own pool -> no params_peers
    assert (by["INTW"]["model_flags"] == "earn_unknown").all()
    # ZZZA: not in the fit -> params_peers; reaction at k = 1 -> every pre row blocked (hold_eff 0, empty forecast)
    zz = by["ZZZU"]
    pre = zz[zz["earn_cut"] == "pre"]
    assert (pre["hold_eff"] == 0).all() and np.isnan(pre[fcols].to_numpy()).all()
    assert (pre["model_flags"] == "earn_block;params_peers;n_10k").all()          # n_paths 10,000: degraded
    thru = zz[zz["earn_cut"] == "thru"]
    assert (thru["hold_eff"] == 30).all() and np.isfinite(thru[pcols].to_numpy()).all()
    assert (thru["model_flags"] == "params_peers;n_10k").all() and (zz["n_paths"] == 10000).all()
    # too new (n_hist 40 < 60): no forecast; a failing underlying: no forecast with the exception's name
    assert (by["NEWU"]["model_flags"] == "params_peers;short_history;no_forecast:too_new").all()
    assert np.isnan(by["NEWU"][fcols].to_numpy()).all()
    assert (by["BADU"]["model_flags"] == "params_peers;no_forecast:ValueError").all()
    assert np.isnan(by["BADU"][fcols].to_numpy()).all()
    # the other funds are unaffected by the failure (same values as a run without BADX)
    U2 = U[U["underlying_key"] != "BADX"]
    F2 = F[F["underlying_key"] != "BADX"].reset_index(drop=True)
    fc2 = M.forecast(M.make_test_params(0), U2, F2, cal, run_kind=kind, entry_session=ENTRY, workers=1)
    a = fc[fc["ticker"] != "BADU"].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, fc2)


def test_t15_check_forecast_frame_refuses(params):
    U, F = _universe("am")
    U, F = U.iloc[:3].reset_index(drop=True), F.iloc[:5].reset_index(drop=True)
    cal = HP.calendar_frame(ENTRY)
    grid = M.exit_grid()
    fc = M.forecast(params, U, F, cal, run_kind="am", entry_session=ENTRY, workers=1)
    M.check_forecast_frame(fc, F, grid)

    def bad(mut):
        x = fc.copy()
        x = mut(x)
        with pytest.raises(ValueError):
            M.check_forecast_frame(x, F, grid)

    bad(lambda x: x[list(reversed(x.columns))])                                   # column order
    bad(lambda x: x.assign(extra=1.0))                                            # another column
    bad(lambda x: x.set_index(x.index + 5))                                       # an index
    bad(lambda x: x.astype({"p_tp_m": np.float32}))                               # float64 only
    bad(lambda x: x.assign(p_tp_m=x["p_tp_m"] + 0.01))                            # sum != 1

    def tp0(x):
        i = int(np.flatnonzero(x["tp"].isna().to_numpy())[0])
        x.loc[i, "p_tp_c"] = 0.1
        x.loc[i, "p_time_c"] -= 0.1
        return x
    bad(tp0)                                                                      # p_tp without a take-profit

    def he(x):
        x.loc[0, "hold_eff"] = x.loc[0, "max_hold"] + 1
        return x
    bad(he)                                                                       # hold_eff > max_hold

    def blocked(x):
        x.loc[3, "hold_eff"] = 0
        return x
    bad(blocked)                                                                  # hold_eff 0 without earn_block

    def flag(x):
        x.loc[2, "model_flags"] = "made_up"
        return x
    bad(flag)                                                                     # unknown flag
    bad(lambda x: x.drop(index=10).reset_index(drop=True))                       # a missing row
    bad(lambda x: x.iloc[::-1].reset_index(drop=True))                           # rows out of order

    def partial_vec(x):
        x.loc[1, "p_stop_m"] = np.nan
        return x
    bad(partial_vec)                                                              # a partial probability vector


def test_t15_forecast_refuses_bad_inputs(params):
    U, F = _universe("am")
    cal = HP.calendar_frame(ENTRY)
    kw = dict(run_kind="am", entry_session=ENTRY, workers=1)
    with pytest.raises(ValueError):
        M.forecast(params, U, F, cal, run_kind="noon", entry_session=ENTRY)
    with pytest.raises(ValueError):
        M.forecast(params, U, F, cal, mu=0.05, **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U.drop(columns=["ss62"]), F, cal, **kw)
    with pytest.raises(ValueError):
        M.forecast(params, pd.concat([U, U.iloc[:1]]), F, cal, **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U, F.assign(L=[1] * len(F)), cal, **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U, pd.concat([F, F.iloc[:1]]), cal, **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U.iloc[1:], F, cal, **kw)                             # a fund without its underlying
    with pytest.raises(ValueError):
        M.forecast(params, U, F, cal.iloc[:30], **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U, F, cal, run_kind="am", entry_session="2026-12-17")
    with pytest.raises(ValueError):
        M.forecast(params, U, F, cal.assign(d=0.0), **kw)
    with pytest.raises(ValueError):
        M.forecast(params, U.assign(model_group="index"), F, cal, **kw)


# ---------------------------------------------------------------------------------- T15 filter_state, pm update

def _returns(n, seed, vol=0.012):
    rng = np.random.default_rng(seed)
    return rng.standard_t(5, n) * vol * math.sqrt(3 / 5) + 0.0002


def test_t15_filter_state_caps(params):
    for n in (59, 1261):
        with pytest.raises(ValueError):
            M.filter_state(params, "SPX", "broad", _returns(n, 1), np.full(n, 1e-4), np.zeros(n, bool))
    for n in (60, 1260):
        st = M.filter_state(params, "SPX", "broad", _returns(n, 1), np.full(n, 1e-4), np.zeros(n, bool))
        assert st["n_used"] == n and st["h"] > 0 and st["q"] > 0
        assert set(st) == {"h", "q", "ss62", "sigma_c_d", "n_used", "params_src", "start_rule", "flags"}
    R = _returns(300, 2)
    with pytest.raises(ValueError):
        M.filter_state(params, "SPX", "broad", R, np.full(299, 1e-4), np.zeros(300, bool))
    with pytest.raises(ValueError):
        M.filter_state(params, "SPX", "broad", R, np.full(300, np.nan), np.zeros(300, bool))
    with pytest.raises(ValueError):
        M.filter_state(params, "SPX", "broad", R, np.full(300, 1e-4), np.zeros(299, bool))


def test_t15_filter_state_start_rules(params):
    n = 800
    R = _returns(n, 3)
    rfd = np.full(n, 0.04 / 360)
    react = np.zeros(n, bool)
    react[[3, 10, 500]] = True
    R[20] = np.nan                                               # a missing return is variance-neutral
    # enough history (SPX, own pool): q0 = h0 = mean square of the first 60 normal returns
    st = M.filter_state(params, "SPX", "broad", R, rfd, react)
    assert st["start_rule"] == "first60" and st["params_src"] == "dev_own" and st["flags"] == ""
    normal = np.isfinite(R) & ~react
    v0 = float(np.mean(R[normal][:60] ** 2))
    um = M.umodel(params, "SPX", "broad")
    h, q = M.filter_core(um, R[None], rfd[None], react[None], np.array([v0]), np.array([v0]))
    assert st["h"] == pytest.approx(float(h[0]), rel=1e-14) and st["q"] == pytest.approx(float(q[0]), rel=1e-14)
    # comparator inputs: the last 62 squared returns and the RMS of the last 63 (finite only, not demeaned)
    rr = R[np.isfinite(R)]
    assert st["ss62"] == pytest.approx(float(np.sum(rr[-62:] ** 2)), rel=1e-14)
    assert st["sigma_c_d"] == pytest.approx(math.sqrt(float(np.mean(rr[-63:] ** 2))), rel=1e-14)
    # the peer rule (a key outside the fit): demeaned mean square of the last 252 normal returns
    st2 = M.filter_state(params, "QQQZ", "sector", R, rfd, react)
    assert st2["start_rule"] == "trailing252_demeaned" and st2["params_src"] == "dev_peers+trailing_vol"
    assert st2["flags"] == "params_peers"
    z = R[-252:][normal[-252:]]
    v2 = float(np.mean((z - z.mean()) ** 2))
    um2 = M.umodel(params, "QQQZ", "sector")
    h2, q2 = M.filter_core(um2, R[None], rfd[None], react[None], np.array([v2]), np.array([v2]))
    assert st2["h"] == pytest.approx(float(h2[0]), rel=1e-14)
    # a short window flags short_history
    st3 = M.filter_state(params, "SPX", "broad", R[-200:], rfd[-200:], react[-200:])
    assert st3["flags"] == "short_history"
    # a key fitted in another group gets that group's peer defaults
    assert params.underlying_info("SPX", "sector")["params_src"] == "dev_peers+trailing_vol"


@pytest.mark.parametrize("key,group", [("SPX", "broad"), ("NVDA", "single"), ("SOX", "sector")])
def test_t15_pm_update_equals_filtering_the_partial(params, key, group):
    n = 700
    R = _returns(n, 4, vol=0.02)
    rfd = np.full(n, 0.045 / 360)
    react = np.zeros(n, bool)
    st = M.filter_state(params, key, group, R, rfd, react)
    um = M.umodel(params, key, group)
    for partial, rfd0, react_today in ((-0.031, 3 * 0.045 / 360, False), (0.012, 0.045 / 360, False),
                                       (0.05, 0.045 / 360, True)):
        hh, qq = M.pm_update(um, st["h"], st["q"], partial, rfd0, react_today)
        R3 = np.r_[R, partial]                       # the window extended by the partial as a return (same first 60)
        st3 = M.filter_state(params, key, group, R3, np.r_[rfd, rfd0], np.r_[react, react_today])
        assert hh == pytest.approx(st3["h"], rel=1e-13) and qq == pytest.approx(st3["q"], rel=1e-13)
    with pytest.raises(ValueError):
        M.pm_update(um, st["h"], st["q"], float("nan"), 1e-4, False)


def test_t15_pm_forecast_uses_the_partial(params):
    U, F = _universe("pm")
    U, F = U.iloc[:1].reset_index(drop=True), F.iloc[:1].reset_index(drop=True)
    cal = HP.calendar_frame(ENTRY)
    a = M.forecast(params, U, F, cal, run_kind="pm", entry_session=ENTRY, workers=1)
    b = M.forecast(params, U.assign(partial=-0.05), F, cal, run_kind="pm", entry_session=ENTRY, workers=1)
    assert (b["sigma_m"] > a["sigma_m"]).all()                  # a larger move today raises tomorrow's variance
    assert not np.allclose(a["p_stop_c"], b["p_stop_c"])        # the comparator adds the partial to its window
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(a, b)
    nof = M.forecast(params, U.assign(partial=np.nan), F, cal, run_kind="pm", entry_session=ENTRY, workers=1)
    assert nof["model_flags"].str.contains("no_forecast:ValueError").all()


# ------------------------------------------------------------------------------------------------ T16 params

def test_t16_canonical_hashing_and_model_version():
    P = M.make_test_params(0)
    raw = M.canonical_bytes(P.doc)
    assert raw == json.dumps(P.doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    assert P.sha256 == M.sha256_bytes(raw)
    assert re.fullmatch(r"fy-fc-1\.0\+p[0-9a-f]{8}", P.model_version) and P.model_version.endswith(P.sha256[:8])
    assert P.param_hash == P.sha256[:16] and P.cmp_version == "fy-cmp-1.0"
    assert P.synthetic is True and P.doc["meta"]["synthetic"] is True
    # key order does not change the digest; a value does
    rev = json.loads(json.dumps(P.doc), object_pairs_hook=lambda kv: dict(reversed(kv)))
    assert M.sha256_bytes(M.canonical_bytes(rev)) == P.sha256
    doc2 = json.loads(json.dumps(P.doc))
    doc2["groups"]["broad"]["beta"] += 1e-12
    assert M.params_from(doc2, P.pools).sha256 != P.sha256
    with pytest.raises(ValueError):
        M.canonical_bytes({"x": float("nan")})                     # no NaN in the canonical form
    # the pools digest binds the arrays
    pools2 = dict(P.pools)
    pools2["grp:broad"] = P.pools["grp:broad"].copy()
    pools2["grp:broad"][0, 0] += 1e-9
    with pytest.raises(M.ParamsError):
        M.params_from(P.doc, pools2)
    assert M.make_test_params(0).sha256 == P.sha256 and M.make_test_params(1).sha256 != P.sha256


def _written(tmp_path, synthetic=True):
    P = M.make_test_params(0)
    doc = json.loads(json.dumps(P.doc))
    doc["meta"]["synthetic"] = synthetic
    j, z, s = tmp_path / "p.json", tmp_path / "p.npz", tmp_path / "p.sha256"
    Q = M.write_params(doc, P.pools, j, z, s)
    return Q, j, z, s


def test_t16_round_trip_and_synthetic_flag(tmp_path):
    Q, j, z, s = _written(tmp_path, synthetic=False)
    assert Q.synthetic is False
    L = M.load_params(j, z, s)
    assert L.sha256 == Q.sha256 == s.read_text().strip() == M.sha256_file(j)
    assert L.model_version == f"fy-fc-1.0+p{L.sha256[:8]}"
    assert set(L.pools) == set(Q.pools) and all(np.array_equal(L.pools[k], Q.pools[k]) for k in L.pools)
    assert L.doc["meta"]["pools_npz_sha256"] == M.sha256_file(z)
    assert L.scored_set() == ["tp10_s15_h30", "tp20_s15_h30", "tp30_s15_h30"]
    assert L.underlying_info("SPX", "broad") == {"model_group": "broad", "enough_history": True,
                                                 "params_src": "dev_own", "w_own": 0.7}
    assert L.underlying_info("INTC", "single")["w_own"] == 0.0
    assert L.underlying_info("NOPE", "single") == {"model_group": "single", "enough_history": False,
                                                   "params_src": "dev_peers+trailing_vol", "w_own": 0.0}
    (tmp_path / "b").mkdir()
    Q2, *_ = _written(tmp_path / "b", synthetic=True)
    assert Q2.synthetic is True and M.load_params(*_).synthetic is True


@pytest.mark.parametrize("target", ["json", "npz"])
def test_t16_load_refuses_one_changed_byte(tmp_path, target):
    Q, j, z, s = _written(tmp_path)
    path = j if target == "json" else z
    raw = bytearray(path.read_bytes())
    rng = np.random.default_rng(11 if target == "json" else 12)
    for _ in range(25):
        i = int(rng.integers(0, len(raw)))
        b = bytearray(raw)
        b[i] = (b[i] + 1 + int(rng.integers(0, 254))) % 256
        path.write_bytes(bytes(b))
        with pytest.raises(M.ParamsError):
            M.load_params(j, z, s)
    path.write_bytes(bytes(raw))
    assert M.load_params(j, z, s).sha256 == Q.sha256


def test_t16_load_refuses_other_tampering(tmp_path):
    Q, j, z, s = _written(tmp_path)
    good = j.read_bytes()
    # a re-indented (non-canonical) JSON with a matching .sha256 is refused
    pretty = json.dumps(json.loads(good), indent=1, sort_keys=True).encode()
    j.write_bytes(pretty)
    s.write_text(M.sha256_bytes(pretty) + "\n")
    with pytest.raises(M.ParamsError):
        M.load_params(j, z, s)
    # a JSON whose recorded npz digest no longer matches the npz is refused, even with a recomputed .sha256
    doc = json.loads(good)
    doc["meta"]["pools_npz_sha256"] = "0" * 64
    raw = M.canonical_bytes(doc)
    j.write_bytes(raw)
    s.write_text(M.sha256_bytes(raw) + "\n")
    with pytest.raises(M.ParamsError):
        M.load_params(j, z, s)
    # a .sha256 that names another digest, and missing files
    j.write_bytes(good)
    s.write_text("f" * 64 + "\n")
    with pytest.raises(M.ParamsError):
        M.load_params(j, z, s)
    with pytest.raises(M.ParamsError):
        M.load_params(tmp_path / "missing.json", z, s)
    # a document that misses a required section is refused even when its hashes are consistent
    doc = json.loads(good)
    del doc["state"]
    raw = M.canonical_bytes(doc)
    j.write_bytes(raw)
    s.write_text(M.sha256_bytes(raw) + "\n")
    with pytest.raises(M.ParamsError):
        M.load_params(j, z, s)


@pytest.mark.parametrize("stem", ["frozen", "calib"])
def test_t16_committed_parameter_files_load(stem):
    """The committed DEV parameter files, when present, verify, are not synthetic and end their fit by 2018-12-31."""
    if stem == "frozen":
        paths = (M.PARAMS_JSON, M.PARAMS_NPZ, M.PARAMS_SHA)
    else:
        paths = (M.RESULTS / "fy_calib_params.json", M.RESULTS / "fy_calib_params.npz",
                 M.RESULTS / "fy_calib_params.sha256")
    if not all(p.exists() for p in paths):
        pytest.skip(f"{stem} parameter files not written yet")
    P = M.load_params(*paths)
    assert P.synthetic is False and P.doc["meta"]["synthetic"] is False
    fw = P.doc["meta"]["fit_windows"]
    ends = [v[1] if isinstance(v, (list, tuple)) else v.get("end") for v in fw.values()]
    assert ends and all(e is not None and e <= "2018-12-31" for e in ends), fw
    assert P.doc["meta"]["through"] <= "2018-12-31"
