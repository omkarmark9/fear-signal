"""End to end on the synthetic world (test list 19.2 "e2e"): the dry-run of 18.2 (the weekly universe, an am and a
pm on 2026-12-18) with the real model (fy_model, fy_scoring, fy_model.make_test_params, 2,000 paths) and with the
test fake, then the outcomes after the hold and the scores of both runs.

Every forecast frame either model returns passes both checks (fy_model.check_forecast_frame and the fake's), so the
stub the other runner tests use honours the interface of 18.3 the runner relies on."""
from __future__ import annotations

import gzip
import io
import json

import numpy as np
import pandas as pd
import pytest

import fy_model as M
import fy_scoring as SC
import fyl_common as C
import fyl_fake_model as F
import fyl_files as FF
import fyl_run as RUN
import fyl_world as W

T = "2026-12-18"
LATER = "2027-02-26"
SCORE_AT = C.at_ny("2027-03-01", "09:00")
CLOSER = C.cfg()["message"]["closer"]


@pytest.fixture(scope="module", params=["fake", "real"])
def e2e(request, tmp_path_factory):
    kind = request.param
    root = tmp_path_factory.mktemp(f"e2e_{kind}")
    frames = []
    target = M if kind == "real" else F.model
    orig = target.forecast

    def forecast(params, U, funds, cal, **kw):
        fc = orig(params, U, funds, cal, **kw)
        frames.append({"fc": fc.copy(), "funds": funds.copy(), "exits": kw["exits"].copy(),
                       "run_kind": kw["run_kind"], "n_u": len(U)})
        return fc
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(target, "forecast", forecast)
        w, mk = W.prepare(root, T, model=kind, n_paths=2000 if kind == "real" else None)
        a, p = W.am(w, mk, T), W.pm(w, mk, T)
        w.write_tree(LATER, params=False)
        sc = RUN.score(mk(SCORE_AT))
        sc2 = RUN.score(mk(SCORE_AT + pd.Timedelta(minutes=5)))
    return {"kind": kind, "w": w, "am": a, "pm": p, "score": sc, "score2": sc2, "frames": frames,
            "out": w.root / "outputs" / "fy", "ctx": a["ctx"]}


def _csv(p) -> pd.DataFrame:
    b = p.read_bytes()
    if p.suffix == ".gz":
        b = gzip.decompress(b)
    return pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False)


def test_the_runs_complete_without_warnings(e2e):
    for k in ("am", "pm"):
        r = e2e[k]
        assert (r["start"]["exit"], r["start"]["status"]) == (C.DONE, "go"), r["start"]
        assert (r["finish"]["exit"], r["finish"]["status"]) == (C.DONE, "done"), r["finish"]
        man = C.read_json(e2e["out"] / "runs" / f"{T}_{k}.run.json")
        codes = [x.get("code") if isinstance(x, dict) else str(x) for x in man.get("warnings", [])]
        assert "forecast_failed" not in codes and "state_error" not in codes, codes
    assert {f["run_kind"] for f in e2e["frames"]} == {"am", "pm"}


def test_every_frame_passes_both_checks(e2e):
    assert e2e["frames"]
    for f in e2e["frames"]:
        M.check_forecast_frame(f["fc"], f["funds"], f["exits"])
        F.check_forecast_frame(f["fc"], f["funds"], f["exits"])
        assert list(f["fc"].columns) == list(M.FC_COLUMNS)
    for name in ("SPEC_VERSION", "MODEL_VERSION", "CMP_VERSION", "U_COLUMNS", "F_COLUMNS", "C_COLUMNS", "E_COLUMNS",
                 "FC_COLUMNS", "MODEL_GROUPS", "DATASET_GROUP_TO_MODEL"):
        assert getattr(F, name) == getattr(M, name), name
    assert list(M.exit_grid().columns) == list(F.exit_grid().columns)
    pd.testing.assert_frame_equal(M.exit_grid(), F.exit_grid(), check_dtype=False)


def test_files_hold_the_forecasts(e2e):
    out = e2e["out"]
    log = _csv(out / "letf_forecasts.csv")
    for k in ("am", "pm"):
        rid = f"{T}_{k}"
        wide = _csv(out / "runs" / f"{rid}.csv")
        assert list(wide.columns) == RUN.WIDE_COLUMNS and len(wide) >= 10
        live = wide[wide["p_tp_m"] != ""]
        assert len(live) >= 0.8 * len(wide)
        for eng in ("m", "c"):
            s = sum(live[f"p_{x}_{eng}"].astype(float) for x in ("tp", "stop", "time"))
            assert np.allclose(s, 1.0, atol=3e-4), (k, eng)
        rows = log[log["run_id"] == rid]
        assert len(rows) and rows["forecast_id"].is_unique
        assert set(rows["ticker"]) <= set(wide["ticker"])
        mv = rows["model_version"].unique()
        assert len(mv) == 1 and mv[0].startswith("fy-fc-1.0+p") and mv[0][-8:] == rows["param_hash"].iloc[0][:8]
        for eng in ("m", "c"):
            P = rows[[f"p_tp_{eng}", f"p_stop_{eng}", f"p_time_{eng}"]].replace("", np.nan).astype(float)
            P = P.dropna()
            assert len(P) and np.allclose(P.sum(axis=1), 1.0, atol=3e-6) and (P.to_numpy() >= 1e-4 - 1e-12).all()
        msg = (out / "runs" / f"{rid}.msg.txt").read_text().rstrip("\n").split("\n")
        assert len(msg) <= 8 and msg[-1] == CLOSER
    grid = _csv(out / "runs" / f"{T}_pm.grid.csv.gz")
    assert list(grid.columns) == RUN.GRID_COLUMNS
    ex = M.exit_grid()
    pre = set(ex.loc[ex["earn_cut"] == "pre", "exit_id"])
    for t, g in grid.groupby("ticker"):                         # 54 exits, plus one (8.1) for single stocks
        assert set(g["exit_id"]) >= pre and len(g) <= len(ex), t
    assert (out / "runs" / f"{T}_pm.grid.csv.gz").stat().st_size <= C.cfg()["run"]["grid_max_bytes"]


def test_outcomes_and_scores_after_the_hold(e2e):
    sc, sc2 = e2e["score"], e2e["score2"]
    out = e2e["out"]
    assert sc["status"] == "done" and sc["n_resolved"] > 0 and sc["n_scores"] > 0, sc
    assert sc2["n_resolved"] == 0 and not sc2["changed"]          # a second pass changes nothing
    log = _csv(out / "letf_forecasts.csv")
    ctx = e2e["ctx"]
    store = pd.read_parquet(ctx.outcomes_dir / "outcomes.parquet")
    assert set(store["forecast_id"]) == set(log["forecast_id"])      # every logged row resolved or void
    assert set(store["category"]) <= {"TP", "STOP", "TIME", "VOID"} and (store["category"] != "VOID").any()
    assert not {c for c in store.columns if c not in ("forecast_id", "category", "exit_k", "exit_session", "src",
                                                       "flags", "void_reason", "resolved_utc")}
    scores = _csv(out / "letf_scores.csv")
    assert list(scores.columns) == FF.SCORE_COLUMNS
    assert set(scores["run_id"]) == {f"{T}_am", f"{T}_pm"} and set(scores["scope"]) == {"primary", "brier"}
    assert scores["score_id"].is_unique and len(scores) == 4
    rec = scores.set_index("score_id")
    assert rec.loc[f"{T}_pm:primary", "record"] == "1" and rec.loc[f"{T}_am:primary", "record"] == "0"
    assert np.isfinite(float(rec.loc[f"{T}_pm:primary", "d_run"]))
    prom = C.read_json(out / "promotion.json")
    assert prom["status"] == "running" and prom["next_look"] == 12 and prom["clusters_complete"] == 0
    assert set(prom) == {"spec", "model_version", "clusters_complete", "clusters_void", "next_look", "status",
                         "updated_utc"}


def test_scores_recomputed_with_the_real_fy_scoring(e2e):
    """The per-run scores recomputed from the logged vectors and the stored categories with fy_scoring."""
    out, ctx = e2e["out"], e2e["ctx"]
    log = _csv(out / "letf_forecasts.csv")
    store = pd.read_parquet(ctx.outcomes_dir / "outcomes.parquet")
    cat = dict(zip(store["forecast_id"], store["category"]))
    scores = _csv(out / "letf_scores.csv").set_index("score_id")
    for k in ("am", "pm"):
        rows = log[log["run_id"] == f"{T}_{k}"].copy()
        P = {e: rows[[f"p_tp_{e}", f"p_stop_{e}", f"p_time_{e}"]].astype(float).to_numpy() for e in ("m", "c")}
        assert (SC.informative(P["m"], P["c"]).astype(int) == rows["informative"].astype(int).to_numpy()).all()
        rows["category"] = rows["forecast_id"].map(cat)
        keep = rows["category"].isin(["TP", "STOP", "TIME"]).to_numpy()
        y = rows.loc[keep, "category"].map({"TP": 0, "STOP": 1, "TIME": 2}).to_numpy()
        rs = SC.row_scores(P["m"][keep], P["c"][keep], y)
        rs["pair_id"] = rows.loc[keep, "pair_id"].to_numpy()
        rs["informative"] = rows.loc[keep, "informative"].astype(int).to_numpy()
        want = SC.run_score(rs)
        prim, bri = scores.loc[f"{T}_{k}:primary"], scores.loc[f"{T}_{k}:brier"]
        assert want["n_informative"] > 0
        assert (int(prim["n_informative"]), int(prim["n_pairs"])) == (want["n_informative"], want["n_pairs"])
        assert float(prim["d_run"]) == pytest.approx(want["d_run"], abs=2e-6)
        assert float(prim["model_mean"]) == pytest.approx(want["model_mean"], abs=2e-6)
        assert float(bri["d_run"]) == pytest.approx(want["brier_d_run"], abs=2e-6)


def test_command_output_is_one_json_line_per_command(e2e):
    for k in ("am", "pm"):
        for part in ("start", "finish"):
            s = json.dumps(e2e[k][part], default=str)
            assert "\n" not in s and json.loads(s)["run_id"] == f"{T}_{k}"
