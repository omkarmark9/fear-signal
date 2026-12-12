"""A11 (builder supply-pressure) call-site checks on synthetic inputs only (no network, no data/raw files).
Run: python -m research.edge.tests_a11_supply_pressure

Each test fails on A10 (04aaa93: the helper, module or behaviour is absent) and passes on A11:
 1. KCS total parser: a 1-10 day release whose period sentence matches neither total pattern no longer reads the
    year-to-date '(연간누계)' sentence as the period total (the 2022-02 and 2022-06 misreads); the older layout's own
    period sentence is still read (regression guard, passes on A10 too).
 2. Offline backfill entry point: attachments are installed, texts written (board row from list.json when the
    .meta.json has none), the table is rebuilt, and a second run changes nothing.
 3. kcs_refresh reads HWP/HWPX-only releases (tests_kcs_refresh_patch, required to run here, not skipped).
 4. P-ODM hook: the challenger moves a copy of the TSMC month-3 draws; production draws untouched; failures flag.
 5. Ornn drift_q hook: D0 = production (q, w, phi) with zero drift and its own generator; the flag round-trips; a
    missing variant writes nothing. Scorer side: logged rows are read from run files and scored prospectively.
 6. Pressure hooks: R2 pool through FIT_END with the run's own anchor; the selloff state (pm VIX counts) and nothing
    else for the spy and c9 rows (S2 is not logged: A11, D-T4; integration); failures leave a manifest flag and no
    challenger; the row hook is atomic (a failing challenger leaves every row as A10 wrote it).
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import supply as S

# ------------------------------------------------------------------------------------------------ 1. KCS parser

_ROW_0211 = "34 정보데이터 ’22년 2월 1일 ∼ 2월 10일 수출입 현황 담당자 2022.02.11 4777"
_TXT_0211 = "\n".join([   # the layout of the 2022-02-11 release text (PDF), shortened; numbers as published
    "ㅇ    (2.1.   ∼    설명절 조업일수 감소(-2일)로 수출은 157억 달러, 수입은",
    "         192억 달러를 기록하며, 전년 동기 대비 수출은       12.6%(조업일수     △",
    "   ※ 조업일수[(’21) 8.5일, (’22) 6.5일] 고려 시",
    " -   (연간누계) 수출 710억 달러, 수입 794억 달러로 전년 동기 대비 수출",
    "   7.6%(50.4억 달러↑) 증가, 수입 22.1%(143.4억 달러↑) 증가",
    "반       도       체         3,300        7.4    원                유         2,308    11.8",
])
_ROW_0611 = "40 정보데이터 ’21년 6월 1일 ∼ 6월 10일 수출입 현황 담당자 2021.06.11 4000"
_TXT_0611 = "\n".join([   # older layout whose own period sentence carries the total (synthetic numbers)
    "ㅇ (6.1.∼6.10.) 수출 158억 달러, 수입 213억 달러로 전년 동기 대비 수출 4.7%(7.1억 달러↑) 증가,",
    " -   (연간누계) 수출 2,500억 달러, 수입 2,400억 달러로 전년 동기 대비 수출 20.0%(1.0억 달러↑) 증가",
    "반       도       체         2,800        9.9",
])


def _kcs_tables(files: dict) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "kcs" / "txt").mkdir(parents=True)
        for name, (row, body) in files.items():
            (root / "kcs" / "txt" / name).write_text(f"# {row}\n# file x.pdf\n# fetched T\n{body}", encoding="utf-8")
        raw, kd = S.RAW, S.KCS_DIR
        try:
            S.RAW, S.KCS_DIR = root, root / "kcs"
            return S.kcs_table(refresh=True)
        finally:
            S.RAW, S.KCS_DIR = raw, kd


def test_kcs_ytd_total_is_not_the_period_total():
    p = _kcs_tables({"20220211_10060265.txt": (_ROW_0211, _TXT_0211)})["partial"]
    assert len(p) == 1, p
    r = p.iloc[0]
    assert (r["month"], int(r["end_day"]), r["semis"], r["semis_yoy"]) == ("2022-02", 10, 3300.0, 7.4), r
    # A10 read 71,000 US$M and +7.6% here (the year-to-date sentence); the 1-10 day total is not in a parsable form
    assert np.isnan(r["total"]) and np.isnan(r["total_yoy"]), r


def test_kcs_older_layout_total_still_read():
    p = _kcs_tables({"20210611_1.txt": (_ROW_0611, _TXT_0611)})["partial"]
    r = p.iloc[0]
    assert (r["total"], r["total_yoy"], r["semis"]) == (15800.0, 4.7, 2800.0), r


# ------------------------------------------------------------------------------------------------ 2. backfill

def test_backfill_entry_point():
    from . import kcs_attach as A
    from .tests_kcs_attach import RELEASE_LINES, _hwpx
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        att, kcs = root / "att", root / "kcs"
        att.mkdir()
        (kcs / "txt").mkdir(parents=True)
        (kcs / "list.json").write_text(json.dumps({"10139956": {"row": "192 정보데이터 ’25년 5월 1일 ~ 5월 20일 "
                                                                       "수출입 현황 담당자 2025.05.21 4946"}}))
        (kcs / "txt" / "20250521_10139956.txt").write_text("NO_PDF", encoding="utf-8")
        (att / "20250521_10139956.hwpx").write_bytes(_hwpx([RELEASE_LINES]))      # no .meta.json: row from list.json
        (att / "20250611_2.hwp").write_bytes(_hwpx([["x"]]))                       # no row anywhere: logged, skipped
        raw = S.RAW
        try:
            S.RAW = root
            res = A.backfill(att, kcs)
            assert res["rows_before"]["partial"] == 0 and res["rows_after"]["partial"] == 1, res
            assert res["texts"] == {"written": 1, "no_board_row": 1}, res["texts"]
            assert res["files"] == {"copied": 2, "kept_existing_file": 0}, res["files"]
            assert (kcs / "hwpx" / "20250521_10139956.hwpx").exists() and (kcs / "hwp" / "20250611_2.hwp").exists()
            t = (kcs / "txt" / "20250521_10139956.txt").read_text(encoding="utf-8")
            assert t.startswith("# 192 정보데이터 ’25년 5월 1일 ~ 5월 20일") and "7,267" in t
            assert S.KCS_DIR != kcs                                                 # restored
            kd = S.KCS_DIR
            try:
                S.KCS_DIR = kcs
                p = S.kcs_table()["partial"].iloc[0]                                # production reads the cache
            finally:
                S.KCS_DIR = kd
            assert (p["month"], int(p["end_day"]), p["semis"], p["total"]) == ("2025-05", 20, 7267.0, 32000.0), p
            again = A.backfill(att, kcs)                                            # idempotent
            assert again["rows_after"] == res["rows_after"], again
            assert again["texts"] == {"kept_existing_text": 1, "no_board_row": 1}, again["texts"]
            assert again["files"] == {"copied": 0, "kept_existing_file": 2}, again["files"]
            out = root / "log.json"
            assert A.main(["--backfill", str(att), "--kcs-dir", str(kcs), "--json", str(out)]) == 0
            assert json.loads(out.read_text())["rows_after"]["partial"] == 1
        finally:
            S.RAW = raw


# ------------------------------------------------------------------------------------------------ 3. kcs_refresh

def test_kcs_refresh_reads_hancom_only_releases():
    from . import tests_kcs_refresh_patch as T
    assert T._patched(), "supply.kcs_refresh does not read HWP/HWPX attachments"
    T.test_refresh_saves_hancom_attachments()


# ------------------------------------------------------------------------------------------------ 4. P-ODM hook

def test_tsmc_odm_hook():
    from . import supply_tsmc_odm as M
    m3 = np.linspace(300.0, 400.0, 11)
    keep = m3.copy()
    calls = {}
    orig = (M.odm_errors_by_name, M.tsmc_odm_challenger)
    try:
        M.odm_errors_by_name = lambda p, codes, fn, ymf: calls.setdefault("odm", {"3231": {"2026-10": 0.01}})
        M.tsmc_odm_challenger = lambda e, odm, q, cut: calls.setdefault(
            "ch", {"ok": True, "shift": 0.02, "b": 0.3, "flag": "odm_shift=+0.0200(test)", "cutoff": str(cut)})
        diag = {}
        ch, fl = S.tsmc_odm_challenger_flags(pd.DataFrame(), pd.DataFrame(), pd.Period("2026Q4", freq="Q"),
                                             pd.Timestamp("2026-12-14"), m3, diag)
        assert fl == ["odm_shift=+0.0200(test)"] and np.allclose(ch, keep * math.exp(0.02))
        assert np.array_equal(m3, keep) and "flag" not in diag["tsmc_odm_challenger"]
        assert diag["tsmc_odm_challenger"]["cutoff"] == str(S._fit_end(pd.Timestamp("2026-12-14")))
        M.tsmc_odm_challenger = lambda e, odm, q, cut: {"ok": False, "shift": 0.0, "flag": "odm_shift=na(n=3)"}
        ch, fl = S.tsmc_odm_challenger_flags(pd.DataFrame(), pd.DataFrame(), pd.Period("2026Q4", freq="Q"),
                                             pd.Timestamp("2026-12-14"), m3, {})
        assert ch is None and fl == ["odm_shift=na(n=3)"]

        def boom(*a):
            raise RuntimeError("x")
        M.odm_errors_by_name = boom
        d = {}
        ch, fl = S.tsmc_odm_challenger_flags(pd.DataFrame(), pd.DataFrame(), pd.Period("2026Q4", freq="Q"),
                                             pd.Timestamp("2026-12-14"), m3, d)
        assert ch is None and fl == ["odm_shift=error"] and "error" in d["tsmc_odm_challenger"]
    finally:
        M.odm_errors_by_name, M.tsmc_odm_challenger = orig
    assert S.tsmc_odm_challenger_flags.__module__ == S.__name__


# ------------------------------------------------------------------------------------------------ 5. Ornn drift_q

def _ornn_series(n=90, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-09-11", periods=n, freq="D")
    y = np.log(2.0) + np.cumsum(0.002 + 0.01 * rng.standard_normal(n))
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": np.round(np.exp(y), 4)})


def test_ornn_d0_and_drift_q():
    from . import ornn_drift_prospective as P
    dg = _ornn_series()
    fe = pd.Timestamp("2026-11-27")
    last = pd.Timestamp(dg["date"].iloc[-1])
    pr = S.ornn_fit(dg, fe)
    assert pr["mu"] != 0.0
    seed, k = 1234, 1.2
    _, prod1, _ = S.ornn_sim(dg, fe, last, pd.Timestamp("2027-01-31"), 400, np.random.default_rng(seed), q_floor=1e-5,
                             params=pr)
    d0 = S.ornn_d0_paths(dg, fe, last, pr, 1e-5, k, seed)
    _, want, _ = S.ornn_sim(dg, fe, last, pd.Timestamp("2027-01-31"), S.N_SIM, np.random.default_rng(seed),
                            q_floor=1e-5, params=dict(pr, mu=0.0, mu_sd=0.0))
    assert np.array_equal(d0, S._scale_paths(want, k))
    _, prod2, _ = S.ornn_sim(dg, fe, last, pd.Timestamp("2027-01-31"), 400, np.random.default_rng(seed), q_floor=1e-5,
                             params=pr)
    assert np.array_equal(prod1, prod2)                       # no shared generator
    assert S.ornn_d0_paths(dg.iloc[:0], fe, last, pr, 1e-5, k, seed) is None
    rng = np.random.default_rng(0)
    df_, dl_, d0_ = (rng.lognormal(np.log(3.0) + i * 0.01, 0.05, 4000) for i in range(3))
    fl = S.ornn_drift_q(df_, dl_, d0_)
    assert len(fl) == 1 and fl[0].startswith("drift_q=DF:")
    q = P.parse_drift_q("q=1e-05;" + fl[0])
    assert np.allclose(q["DF"], np.round(np.quantile(df_, P.QS), 4)) and np.allclose(q["D0"], np.round(np.quantile(d0_, P.QS), 4))
    assert S.ornn_drift_q(df_, None, d0_) == [] and S.ornn_drift_q(df_, dl_, None) == []


def test_ornn_drift_scorer_reads_logged_rows():
    from . import ornn_drift_prospective as P
    rng = np.random.default_rng(2)
    months = ["2026-12"] + [f"2027-{m:02d}" for m in range(1, 7)]
    with tempfile.TemporaryDirectory() as td:
        files, qty = [], {}
        for j, m in enumerate(months):
            per = pd.Period(m, freq="M")
            origin = (per.start_time - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
            rows = []
            for g in ("h100", "b200"):
                key = f"ornn_avg_{g}_{m}"
                y = float(np.exp(np.log(2.5) + 0.05 * rng.standard_normal()))
                qty[(key, "value")] = (y, pd.NaT)
                d = {v: rng.lognormal(np.log(2.5) + (0.04 if v == "DF" else 0.0), 0.05, 3000) for v in P.VARIANTS}
                rows.append(dict(section="supply_gpu", key=key, event="point", origin=origin,
                                 flags="q=1e-05;" + P.drift_q_flag(d)))
                rows.append(dict(section="supply_gpu", key=key, event="q05", origin=origin, flags=P.drift_q_flag(d)))
                rows.append(dict(section="supply_gpu", key=key, event="p_above_2.50", origin=origin, flags="x"))
            rows.append(dict(section="supply_tsmc", key="tsmc_rev_2026-12", event="point", origin=origin,
                             flags=P.drift_q_flag(d)))
            fn = Path(td) / f"{origin}_am.supply.csv"
            pd.DataFrame(rows).to_csv(fn, index=False)
            files.append(fn)
        lr = P.logged_rows(files)
        assert len(lr) == 2 * len(months) and set(lr["gpu"]) == {"H100", "B200"}, lr
        res = P.score_logged(files, qty)
        assert res["n_logged_rows"] == 14 and res["n_resolved_gpu_months"] == 14
        fr = res["first_read"]
        assert fr["n_months"] == 6 and "2026-12" not in fr["months"], fr   # only months starting after A11's date
        assert fr["verdict"] in ("keep_DF", "switch_DL", "switch_D0")
        empty = P.score_logged(files, {})
        assert empty["n_resolved_gpu_months"] == 0 and empty["first_read"]["verdict"] == "insufficient"


# ------------------------------------------------------------------------------------------------ 6. pressure hooks

def test_pressure_r2_inputs():
    from . import pressure as PR
    from . import presstail as PT
    idx = pd.bdate_range("1990-01-02", "2026-12-10")
    lvl = pd.Series(5.0 + np.cumsum(0.03 * np.random.default_rng(4).standard_normal(len(idx))), index=idx)
    orig = PR.pdx.par_series
    try:
        PR.pdx.par_series = lambda tenor, start="1990-01-01": lvl if tenor == "2 Yr" else None
        man = {"flags": []}
        y2 = pd.Series([3.51, 3.53], index=pd.to_datetime(["2026-12-09", "2026-12-10"]))
        out = PR.r2_inputs(y2, 4.2, 1, man)
        d = (lvl.diff() * 100).dropna()
        want = PT.rate_path_pool(d[d.index <= PR.FIT_END], PR.FIT_END)
        assert np.array_equal(out["pool"], want) and (out["y0"], out["sigma_bp"], out["lag"]) == (3.53, 4.2, 1)
        assert man["flags"] == []

        def boom(*a, **k):
            raise OSError("offline")
        PR.pdx.par_series = boom
        assert PR.r2_inputs(y2, 4.2, 1, man) is None and man["flags"][0].startswith("r2_error:OSError")
    finally:
        PR.pdx.par_series = orig


def test_pressure_selloff_inputs():
    """A11 (D-T4): the selloff state only (the S2 pool is not built: S2 is not logged)."""
    from . import pressure as PR
    rng = np.random.default_rng(9)
    hist_days = pd.bdate_range("2026-01-02", "2026-12-10")
    vix = pd.Series(16.0 + 0.3 * rng.standard_normal(len(hist_days)), index=hist_days)
    t0 = pd.Timestamp("2026-12-11")
    man = {"flags": []}                                       # off: calm VIX, live VIX calm too
    off = PR.selloff_inputs(vix, 16.2, t0, man)
    assert off == {"state": man["selloff_state"]} and off["state"]["on"] is False
    man = {"flags": []}                                       # on only through the pm run's live VIX at t0
    on = PR.selloff_inputs(vix, 23.0, t0, man)
    assert on["state"]["on"] is True and on["state"]["last_selloff_day"] == "2026-12-11", on["state"]
    assert set(on) == {"state"}                               # no pool, sd, S0 or dividend path (no S2)
    vix2 = vix.copy()                                         # on from a close within the last five sessions
    vix2.loc[pd.Timestamp("2026-12-08")] = 25.0
    assert PR.selloff_inputs(vix2, None, t0, {"flags": []})["state"]["last_selloff_day"] == "2026-12-08"
    man = {"flags": []}
    assert PR.selloff_inputs(None, 23.0, t0, man) is None and man["flags"][0].startswith("selloff_state_error:")
    assert not hasattr(PR, "s2_inputs")


def test_pressure_selloff_state_on_nyse_sessions():
    """A11 fixes after verification (V-CODE-3, V-RULES-4): the selloff_state flag uses section 10's NYSE-session series:
    a non-session date in the VIX file (here 2026-11-26, Thanksgiving, at 100) never enters the prior-50 mean. VIX 25.5
    after fifty sessions at 20 is a selloff day (ratio 1.275); on the file's own dates (the integration, 16f1806) the
    holiday's value dilutes the mean to 21.6 and the flag read off."""
    from . import pressure as PR
    from . import presstail as PT
    days = pd.bdate_range("2026-08-03", "2026-12-10")
    vix = pd.Series(20.0, index=days)
    vix.loc[pd.Timestamp("2026-11-26")] = 100.0
    vix.loc[pd.Timestamp("2026-12-10")] = 25.5
    t0 = pd.Timestamp("2026-12-10")
    st = PR.selloff_inputs(vix, None, t0, {"flags": []})["state"]
    assert st["on"] and st["last_selloff_day"] == "2026-12-10" and abs(st["ratio_t0"] - 1.275) < 1e-12, st
    raw = PT.selloff_state(vix, vix.index, t0)               # the file's own dates: the holiday enters
    assert not raw["on"] and abs(raw["ratio_t0"] - 25.5 / 21.6) < 1e-12
    return {"ratio_nyse": st["ratio_t0"], "ratio_file_dates": raw["ratio_t0"]}


def test_pressure_challenger_hook_is_atomic():
    from . import pressure as PR
    from . import presstail as PT
    nan = float("nan")
    rows = [dict(key="spy", event="touch_le_650_by_2026-12-31", horizon_sessions=13, model=0.07, other=0.1,
                 other_name="K1_lows_challenger", flags="pm_last=0.074"),
            dict(key="c9", event="fires", horizon_sessions=1, model=0.21, other=nan, flags="")]
    keep = [dict(r) for r in rows]
    off = {"state": {"on": False, "last_selloff_day": None, "ratio_t0": 1.0}}
    man = {"flags": []}
    out = PR.tail_challengers(rows, None, off, man)
    assert [r["flags"] for r in out] == ["pm_last=0.074;selloff_state:off", "selloff_state:off"], out
    assert rows[0]["flags"] == keep[0]["flags"] and out[0]["model"] == 0.07 and out[0]["other"] == 0.1
    assert man["tail_challengers"] == {"r2": 0} and man["flags"] == []
    orig = PT.apply_challengers

    def half(rs, rates=None, spy=None):                    # annotates one row, then fails
        rs[0]["flags"] = "touched"
        raise ValueError("boom")
    try:
        PT.apply_challengers = half
        man = {"flags": []}
        out = PR.tail_challengers(rows, None, off, man)
    finally:
        PT.apply_challengers = orig
    assert out is rows and [r["flags"] for r in rows] == [k["flags"] for k in keep]
    assert man["flags"][0].startswith("tail_challengers_error:ValueError") and "tail_challengers" not in man


if __name__ == "__main__":
    fns = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    bad = 0
    for k, f in fns:
        try:
            f()
            print("ok  ", k)
        except Exception as ex:                      # report every test (the A10 run shows which fail)
            bad += 1
            print("FAIL", k, f"{type(ex).__name__}: {str(ex)[:200]}")
    print(f"{len(fns) - bad}/{len(fns)} passed")
    raise SystemExit(1 if bad else 0)
