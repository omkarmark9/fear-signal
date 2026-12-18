"""fyl_score (LIVE_LETF section 11; test list 19.2 "score"): the log score with the floor and the Brier score per row,
equal weight per pair, letf_scores.csv columns only, a run's rows only when every S row is resolved or void,
corrections appended with `supersedes`, episodes and clusters driven by selloff_log.csv alone, and promotion.json
holding only counts at 11 complete clusters and the look at 12.

The books are built by hand on a bare context (no market data): forecast rows, ledger lines, outcomes in the closed
store and selloff rows, so that every expected number is known in closed form. The scoring functions run both as
the fake's stand-ins and as part A's fy_scoring (they must agree)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_files as FF
import fyl_fake_model as F
import fyl_resolve as RS
import fyl_score as SCR
import fyl_world as W

MV = "fy-test-1"
SESS = C.sessions_between("2026-12-01", "2029-12-31")
NOW = pd.Timestamp("2029-06-01 15:00", tz="UTC")
PC = (0.4, 0.3, 0.3)                       # the comparator's vector in every hand-built row
CAT = {"TP": 0, "STOP": 1, "TIME": 2}


@pytest.fixture(params=["fake", "real"])
def scoring(request):
    if request.param == "fake":
        return F.scoring
    return pytest.importorskip("fy_scoring")


class Counting:
    """The scoring namespace with a count of the calls that aggregate across runs."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = {"promotion_stat": 0, "look_decision": 0}

    def __getattr__(self, name):
        f = getattr(self.inner, name)
        if name in self.calls:
            def wrapped(*a, **k):
                self.calls[name] += 1
                return f(*a, **k)
            return wrapped
        return f


# --------------------------------------------------------------------------- the hand-built book

def ctx_at(root, now, scoring):
    return W.bare_ctx(root, now, scoring=scoring)


def log_run(ctx, run_id: str, rows: list[tuple], sealed: pd.Timestamp | None = None) -> pd.DataFrame:
    """rows: (ticker, pair_id, exit_id, Pm, Pc, informative). Appends to the forecast log and the ledger."""
    T, kind, _ = C.parse_run_id(run_id)
    if sealed is None:
        sealed = C.at_ny(T, "15:10" if kind == "pm" else "07:45")
    out = []
    for ticker, pair_id, exit_id, pm, pc, inf in rows:
        r = dict.fromkeys(FF.FORECAST_COLUMNS, "")
        r.update(forecast_id=f"{run_id}:{ticker}:{exit_id}", run_id=run_id, kind=kind, entry_session=T,
                 sealed_utc=C.iso(sealed), ticker=ticker, pair_id=pair_id, pair_rank=1, exit_id=exit_id,
                 p_tp_m=repr(float(pm[0])), p_stop_m=repr(float(pm[1])), p_time_m=repr(float(pm[2])),
                 p_tp_c=repr(float(pc[0])), p_stop_c=repr(float(pc[1])), p_time_c=repr(float(pc[2])),
                 informative=int(inf), model_version=MV)
        out.append(r)
    df = pd.DataFrame(out, columns=FF.FORECAST_COLUMNS)
    FF.append_rows(ctx, FF.FORECAST_LOG, df)
    C.append_jsonl(ctx.out / FF.LEDGER, {"run_id": run_id, "sealed_utc": C.iso(sealed),
                                         "prev": FF._last_line_sha(ctx)})
    return df


def outcomes(ctx, df: pd.DataFrame, cats, src="rh", flags=""):
    cats = [cats] * len(df) if isinstance(cats, str) else list(cats)
    rows = []
    for fid, T, cat in zip(df["forecast_id"], df["entry_session"], cats):
        if cat is None:
            continue
        void = cat == "VOID"
        rows.append({"forecast_id": fid, "category": cat, "exit_k": None if void else 3,
                     "exit_session": "" if void else C.sessions_after(T, 3)[-1],
                     "src": "" if void else src, "flags": flags, "void_reason": "no_bar" if void else "",
                     "resolved_utc": C.iso(NOW)})
    return RS.append_outcomes(ctx, rows)


def selloff(ctx, days: dict[str, int], recorded_by: str = "2026-12-01_am", supersede: bool = False):
    old = SCR.selloff_table(ctx)
    prev = dict(zip(old["session"], old.get("recorded_by", pd.Series(dtype=str)))) if len(old) else {}
    rows = []
    for s, flag in days.items():
        rows.append({"session": s, "vix_close": 30.0 if flag else 15.0, "vix_ratio50": 1.4 if flag else 0.9,
                     "selloff_day": int(flag), "vix_src": "yahoo", "recorded_by": recorded_by,
                     "recorded_utc": C.iso(C.at_ny(C.sessions_after(s, 1)[-1], "07:40")),
                     "supersedes": f"{s}:{prev[s]}" if supersede and s in prev else ""})
    FF.append_rows(ctx, FF.SELLOFF_LOG, pd.DataFrame(rows, columns=FF.SELLOFF_COLUMNS))


def scores(ctx) -> pd.DataFrame:
    return FF.read_csv_text(ctx.out / FF.SCORES_LOG)


def vec(a: float) -> tuple:
    return (a, (1 - a) / 2, (1 - a) / 2)


# --------------------------------------------------------------------------- per-row and per-run scores

def test_row_scores_floor_brier_and_pair_weighting(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    T = "2026-12-02"
    floor = 1e-4
    spec = [  # ticker, pair, exit, Pm, Pc, informative, category
        ("TQQQ", "NDX:3", "S1", (floor, 0.4999, 0.5), (0.3, 0.3, 0.4), 1, "TP"),       # the floor scores log(1e-4)
        ("TQQQ", "NDX:3", "S2", (0.6, 0.3, 0.1), (0.5, 0.25, 0.25), 1, "STOP"),
        ("TQQQ", "NDX:3", "S3", (0.2, 0.2, 0.6), (0.3, 0.3, 0.4), 1, "TIME"),
        ("TQQQ", "NDX:3", "S4", (0.99, 0.005, 0.005), (0.985, 0.01, 0.005), 0, "TP"),  # not informative
        ("SOXL", "SOX:3", "S1", (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), 1, "TP"),
        ("SOXL", "SOX:3", "S2", (0.3, 0.3, 0.4), (0.3, 0.3, 0.4), 1, "VOID"),
    ]
    df = log_run(ctx, f"{T}_pm", [s[:6] for s in spec])
    outcomes(ctx, df, [s[6] for s in spec])
    out = SCR.run(ctx)
    assert out["n_resolved"] == 0 and out["n_scores"] == 2

    rows = pd.read_parquet(SCR.rows_path(ctx)).set_index("forecast_id")
    assert list(pd.read_parquet(SCR.rows_path(ctx)).columns) == SCR.ROWS_COLUMNS
    assert SCR.rows_path(ctx).parent == ctx.live / "outcomes"            # the closed, git-ignored store
    exp_d = {}
    for (tk, pair, ex, pm, pc, inf, cat), fid in zip(spec, df["forecast_id"]):
        r = rows.loc[fid]
        if cat == "VOID":
            assert r["category"] == "VOID" and all(np.isnan(r[k]) for k in ("ls_m", "ls_c", "d", "brier_m"))
            continue
        y = CAT[cat]
        onehot = np.eye(3)[y]
        assert r["ls_m"] == pytest.approx(math.log(pm[y]), abs=1e-12)
        assert r["ls_c"] == pytest.approx(math.log(pc[y]), abs=1e-12)
        assert r["d"] == pytest.approx(math.log(pm[y]) - math.log(pc[y]), abs=1e-12)
        assert r["brier_m"] == pytest.approx(float(((np.array(pm) - onehot) ** 2).sum()), abs=1e-12)
        assert r["brier_c"] == pytest.approx(float(((np.array(pc) - onehot) ** 2).sum()), abs=1e-12)
        assert int(r["informative"]) == inf
        if inf:
            exp_d.setdefault(pair, []).append(r["d"])
    assert rows.loc[df["forecast_id"].iloc[0], "ls_m"] == pytest.approx(math.log(1e-4))   # finite at the floor

    sc = scores(ctx)
    assert list(sc.columns) == FF.SCORE_COLUMNS
    prim = sc[sc["scope"] == "primary"].iloc[0]
    pair_w = np.mean([np.mean(v) for v in exp_d.values()])             # equal weight per pair
    pooled = np.mean([x for v in exp_d.values() for x in v])
    assert abs(pair_w - pooled) > 0.1                                   # the two weightings differ here
    assert float(prim["d_run"]) == pytest.approx(round(pair_w, 6), abs=1e-6)
    assert (prim["n_logged"], prim["n_scored"], prim["n_void"], prim["n_informative"], prim["n_pairs"]) == \
        ("6", "5", "1", "4", "2")
    assert prim["score_id"] == f"{T}_pm:primary" and prim["scorer_version"] == "fy-score-1.0"
    assert prim["sources"] == "rh" and prim["resolved_through"] == C.sessions_after(T, 3)[-1]
    bri = sc[sc["scope"] == "brier"].iloc[0]
    inf_rows = rows.loc[[f for f, s in zip(df["forecast_id"], spec) if s[5] and s[6] != "VOID"]]
    g = inf_rows.assign(bd=inf_rows["brier_m"] - inf_rows["brier_c"]).groupby("pair_id")[
        ["bd", "brier_m", "brier_c"]].mean()
    assert float(bri["d_run"]) == pytest.approx(round(g["bd"].mean(), 6), abs=1e-6)
    assert float(bri["model_mean"]) == pytest.approx(round(g["brier_m"].mean(), 6), abs=1e-6)
    assert float(bri["comp_mean"]) == pytest.approx(round(g["brier_c"].mean(), 6), abs=1e-6)
    # a record pm with no selloff row yet: not on a cluster's first day, so not eligible
    assert prim["record"] == "1" and prim["eligible"] == "0" and prim["ineligible_reason"] == "not_cluster_first"


def test_scores_file_holds_only_its_columns(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    T = "2026-12-03"
    df = log_run(ctx, f"{T}_pm", [("TQQQ", "NDX:3", f"S{i}", vec(0.5), PC, 1) for i in range(1, 4)])
    outcomes(ctx, df, ["TP", "STOP", "TIME"], flags="bar_conflict")
    SCR.run(ctx)
    raw = (ctx.out / FF.SCORES_LOG).read_text().splitlines()
    assert raw[0] == ",".join(FF.SCORE_COLUMNS)
    banned = ("ticker", "exit_id", "category", "n_tp", "n_stop", "n_time", "ret", "price", "pnl", "realized")
    assert not any(b == c or c.startswith(b + "_") for c in FF.SCORE_COLUMNS for b in banned)
    sc = scores(ctx)
    assert len(sc) == 2 and set(sc["scope"]) == {"primary", "brier"}      # one row per (run, scope): no breakdowns
    assert sc["n_bar_conflict"].tolist() == ["3", "3"]
    for v in sc.iloc[0]:
        assert "TQQQ" not in str(v) and "NDX" not in str(v)


def test_a_run_is_scored_only_when_complete(tmp_path, scoring, monkeypatch):
    ctx = ctx_at(tmp_path, NOW, scoring)
    T = "2026-12-04"
    df = log_run(ctx, f"{T}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1),
                                 ("SOXL", "SOX:3", "S1", vec(0.3), PC, 1),
                                 ("SOXL", "SOX:3", "S2", vec(0.2), PC, 1)])
    outcomes(ctx, df.iloc[:2], "TP")
    asked = []
    monkeypatch.setattr(RS, "resolve", lambda c, due, now, run_id, **kw: asked.append(list(due["forecast_id"])) or [])
    out = SCR.run(ctx)
    assert asked == [[df["forecast_id"].iloc[2]]]                        # the open row was due and still pending
    assert out["n_scores"] == 0 and not (ctx.out / FF.SCORES_LOG).exists()
    assert len(pd.read_parquet(SCR.rows_path(ctx))) == 2                 # per-row scores wait in the closed store
    outcomes(ctx, df.iloc[2:], "VOID")
    out = SCR.run(ctx)
    assert out["n_scores"] == 2
    sc = scores(ctx)
    assert sc["n_void"].tolist() == ["1", "1"] and sc["n_scored"].tolist() == ["2", "2"]
    before = (ctx.out / FF.SCORES_LOG).read_bytes()
    assert SCR.run(ctx)["n_scores"] == 0                                 # idempotent
    assert (ctx.out / FF.SCORES_LOG).read_bytes() == before


def test_corrections_append_with_supersedes(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    T = SESS[10]
    selloff(ctx, {SESS[2]: 0, T: 1})
    df = log_run(ctx, f"{T}_pm", [("TQQQ", "NDX:3", "S1", vec(0.6), PC, 1)])
    outcomes(ctx, df, "TP")
    SCR.run(ctx)
    first = (ctx.out / FF.SCORES_LOG).read_bytes()
    sc = scores(ctx)
    p = sc[sc["scope"] == "primary"].iloc[0]
    assert (p["selloff_day"], p["episode_id"], p["cluster_id"], p["cluster_first"], p["eligible"]) == \
        ("1", T, "1", "1", "1")
    assert json_doc(ctx)["clusters_complete"] == 1
    # the official close is revised: the day was not a selloff day; a superseding selloff row is appended
    selloff(ctx, {T: 0}, recorded_by=f"{C.sessions_after(T, 1)[-1]}_am", supersede=True)
    out = SCR.run(ctx)
    assert out["n_scores"] == 2
    data = (ctx.out / FF.SCORES_LOG).read_bytes()
    assert data.startswith(first)                                        # append-only: the old bytes stay
    sc = scores(ctx)
    assert len(sc) == 4
    c1 = sc[sc["score_id"] == f"{T}_pm:primary:c1"].iloc[0]
    assert c1["supersedes"] == f"{T}_pm:primary"
    assert (c1["selloff_day"], c1["episode_id"], c1["cluster_id"], c1["cluster_first"], c1["eligible"],
            c1["ineligible_reason"]) == ("0", "", "", "0", "0", "not_cluster_first")
    assert c1["d_run"] == p["d_run"]
    assert sc[sc["score_id"] == f"{T}_pm:brier:c1"].iloc[0]["supersedes"] == f"{T}_pm:brier"
    latest = SCR.latest_scores(sc)
    assert latest[(f"{T}_pm", "primary")]["score_id"] == f"{T}_pm:primary:c1"
    assert json_doc(ctx)["clusters_complete"] == 0
    assert SCR.run(ctx)["n_scores"] == 0                                 # nothing changed: nothing appended
    assert (ctx.out / FF.SCORES_LOG).read_bytes() == data
    # a second revision back to a selloff day supersedes the correction, not the original
    selloff(ctx, {T: 1}, recorded_by=f"{C.sessions_after(T, 2)[-1]}_am", supersede=True)
    SCR.run(ctx)
    sc = scores(ctx)
    c2 = sc[sc["score_id"] == f"{T}_pm:primary:c2"].iloc[0]
    assert c2["supersedes"] == f"{T}_pm:primary:c1" and c2["eligible"] == "1"
    assert json_doc(ctx)["clusters_complete"] == 1


def json_doc(ctx) -> dict:
    return C.read_json(ctx.out / "promotion.json", {})


# --------------------------------------------------------------------------- episodes and clusters

def test_episodes_follow_the_selloff_log_flags(tmp_path, scoring):
    """Flags computed by the 1.25 x 50-session rule on a VIX series give the same episode starts through the
    scorer (which reads only the flags) as fy_scoring.selloff_days on the series; the latest row of a session
    counts."""
    ctx = ctx_at(tmp_path, NOW, scoring)
    rng = np.random.default_rng(3)
    sess = SESS[:400]
    v = 15 + rng.normal(0, 0.6, len(sess)).cumsum() * 0.05
    for i in (80, 84, 92, 140, 150, 152, 260, 300, 307):               # spikes: some within 5 sessions
        v[i] = 26.0
    vix = pd.Series(v, index=pd.Index(sess))
    days, eps = scoring.selloff_days(vix)
    flags = {s: int(s in set(days)) for s in sess[50:]}
    selloff(ctx, flags)
    tab = SCR.selloff_table(ctx)
    assert SCR.episodes(tab) == [str(e) for e in eps]
    assert len(eps) >= 5 and len(days) > len(eps)
    # a correction flips a day: the latest row counts
    first = eps[1]
    selloff(ctx, {first: 0}, recorded_by="2027-12-01_am", supersede=True)
    tab = SCR.selloff_table(ctx)
    assert first not in SCR.episodes(tab)
    i = sess.index(first)
    nxt = [d for d in days if sess.index(d) > i and sess.index(d) - i <= 5]
    if nxt:                                                               # the day after it now starts the episode
        assert nxt[0] in SCR.episodes(tab)


def test_clusters_start_after_the_first_record(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    s = SESS
    # selloff days: 0 (before the first record), 8 (episode, cluster 1), 11 (same episode), 20 (new episode,
    # joins cluster 1: 12 sessions after its first day), 45 (new cluster: 37 after 8), 60 (joins cluster 2)
    selloff(ctx, {s[0]: 1, s[3]: 0, s[8]: 1, s[11]: 1, s[20]: 1, s[45]: 1, s[60]: 1, s[61]: 0})
    for k in (8, 20, 45):
        df = log_run(ctx, f"{s[k]}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])
        outcomes(ctx, df, "TP")
    SCR.run(ctx)
    recs = SCR.records(ctx)
    assert min(recs) == s[8]
    cl = SCR.cluster_frame(ctx, min(recs))
    assert cl["first_day"].tolist() == [s[8], s[45]]
    assert cl["episode_starts"].tolist() == [f"{s[8]};{s[20]}", f"{s[45]};{s[60]}"]
    sc = scores(ctx)
    p = sc[sc["scope"] == "primary"].set_index("entry_session")
    assert (p.loc[s[8], "cluster_id"], p.loc[s[8], "cluster_first"], p.loc[s[8], "eligible"]) == ("1", "1", "1")
    assert (p.loc[s[20], "episode_id"], p.loc[s[20], "cluster_id"], p.loc[s[20], "cluster_first"],
            p.loc[s[20], "ineligible_reason"]) == (s[20], "1", "0", "not_cluster_first")
    assert (p.loc[s[45], "cluster_id"], p.loc[s[45], "eligible"]) == ("2", "1")
    doc = json_doc(ctx)
    assert doc["clusters_complete"] == 2 and doc["clusters_void"] == 0


def test_record_rule_am_fallback_and_diagnostics(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    s = SESS
    selloff(ctx, {s[8]: 1, s[50]: 1})
    for rid in (f"{s[8]}_am", f"{s[8]}_pm", f"{s[50]}_am"):
        df = log_run(ctx, rid, [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])
        outcomes(ctx, df, "TP")
    # the pm of s[50] was sealed after 15:50: not a record, so that day's am is the record (fallback)
    df = log_run(ctx, f"{s[50]}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)],
                 sealed=C.at_ny(s[50], "15:51"))
    outcomes(ctx, df, "TP")
    SCR.run(ctx)
    p = scores(ctx)
    p = p[p["scope"] == "primary"].set_index("run_id")
    assert (p.loc[f"{s[8]}_am", "record"], p.loc[f"{s[8]}_am", "ineligible_reason"]) == ("0", "am_diagnostic")
    assert (p.loc[f"{s[8]}_pm", "record"], p.loc[f"{s[8]}_pm", "eligible"]) == ("1", "1")
    assert (p.loc[f"{s[50]}_am", "record"], p.loc[f"{s[50]}_am", "fallback_am"],
            p.loc[f"{s[50]}_am", "eligible"]) == ("1", "1", "1")
    assert (p.loc[f"{s[50]}_pm", "record"], p.loc[f"{s[50]}_pm", "ineligible_reason"]) == ("0", "not_record")


# --------------------------------------------------------------------------- promotion.json

D = [0.10, -0.05, 0.20, 0.02, -0.10, 0.15, 0.05, 0.00, 0.08, -0.03, 0.12, 0.04, 0.06]
VOID_K = 5                                  # this cluster's first day has no record


def cluster_day(k: int) -> str:
    return SESS[8 + 35 * k]


def build_clusters(ctx, ks, d=D):
    """Cluster k's first day is a selloff day with a pm record whose rows all score d[j] (TP with p = 0.4 e^d
    against the comparator's 0.4); cluster VOID_K has its selloff day and no run."""
    j = 0
    for k in ks:
        day = cluster_day(k)
        selloff(ctx, {day: 1, SESS[8 + 35 * k + 1]: 0})
        if k == VOID_K:
            continue
        a = 0.4 * math.exp(d[j])
        df = log_run(ctx, f"{day}_pm", [("TQQQ", "NDX:3", "S1", vec(a), PC, 1),
                                       ("TQQQ", "NDX:3", "S2", vec(a), PC, 1),
                                       ("SOXL", "SOX:3", "S1", vec(a), PC, 1)])
        outcomes(ctx, df, "TP")
        j += 1
    return j


def test_promotion_holds_only_counts_at_11_and_looks_at_12(tmp_path, scoring):
    wrap = Counting(scoring)
    ctx = ctx_at(tmp_path, NOW, wrap)
    selloff(ctx, {SESS[0]: 1})                                            # an episode before the first record
    n = build_clusters(ctx, range(12))                                    # 11 records + the void cluster
    assert n == 11
    # an am at cluster 1's day: a diagnostic (reported at the look as am_pm_diag)
    df = log_run(ctx, f"{cluster_day(0)}_am", [("TQQQ", "NDX:3", "S1", vec(0.4 * math.exp(0.3)), PC, 1)])
    outcomes(ctx, df, "TP")
    out = SCR.run(ctx)
    assert out["promotion_status"] == "running"
    doc = json_doc(ctx)
    assert set(doc) == {"spec", "model_version", "clusters_complete", "clusters_void", "next_look", "status",
                        "updated_utc"}
    assert (doc["clusters_complete"], doc["clusters_void"], doc["next_look"], doc["status"]) == (11, 1, 12,
                                                                                               "running")
    assert doc["spec"] == "letf-live-1.0" and doc["model_version"] == MV
    assert wrap.calls == {"promotion_stat": 0, "look_decision": 0}       # no aggregate before a look
    sc = scores(ctx)
    assert sc["run_id"].nunique() * 2 == len(sc)                          # per-run rows only
    assert (sc["eligible"] == "1").sum() == 11
    text = (ctx.out / "promotion.json").read_text()
    for key in ("mean", "t", "t_loo", "sd", "i_star", "looks_done", "decision", "score_ids"):
        assert f'"{key}"' not in text
    stamp = doc["updated_utc"]

    # cluster 13 (the 12th complete one) arrives
    ctx = ctx_at(tmp_path, NOW + pd.Timedelta(days=30), wrap)
    selloff(ctx, {cluster_day(12): 1})
    a = 0.4 * math.exp(D[11])
    df = log_run(ctx, f"{cluster_day(12)}_pm", [("TQQQ", "NDX:3", "S1", vec(a), PC, 1)])
    outcomes(ctx, df, "TP")
    SCR.run(ctx)
    doc = json_doc(ctx)
    assert wrap.calls == {"promotion_stat": 1, "look_decision": 1}
    assert len(doc["looks_done"]) == 1
    look = doc["looks_done"][0]
    sc = scores(ctx)
    elig = sc[(sc["scope"] == "primary") & (sc["eligible"] == "1")].sort_values("entry_session")
    d = elig["d_run"].astype(float).to_numpy()
    assert np.allclose(d, D[:12], atol=1e-6)
    ref = scoring.promotion_stat(d)
    assert look["look"] == 12 and look["n"] == 12
    for k in ("mean", "sd", "t", "t_loo"):
        assert look[k] == pytest.approx(ref[k], rel=1e-12)
    assert look["i_star"] == ref["i_star"]
    assert look["decision"] == scoring.look_decision(ref) == "continue"
    assert look["score_ids"] == elig["score_id"].tolist()
    assert look["am_pm_diag"] == pytest.approx(0.3 - D[0], abs=1e-6)
    assert (doc["clusters_complete"], doc["clusters_void"], doc["status"], doc["next_look"]) == (12, 1, "running",
                                                                                               18)
    assert doc["updated_utc"] != stamp
    # rerun: nothing changes
    before = (ctx.out / "promotion.json").read_bytes()
    SCR.run(ctx)
    assert (ctx.out / "promotion.json").read_bytes() == before
    assert wrap.calls == {"promotion_stat": 1, "look_decision": 1}


def test_a_pass_completing_two_clusters_takes_the_look_at_12(tmp_path, scoring):
    ctx = ctx_at(tmp_path, NOW, scoring)
    n = build_clusters(ctx, range(14))                                    # 13 complete + 1 void
    assert n == 13
    SCR.run(ctx)
    doc = json_doc(ctx)
    assert doc["clusters_complete"] == 13
    assert [x["look"] for x in doc["looks_done"]] == [12]
    look = doc["looks_done"][0]
    assert look["n"] == 12 and len(look["score_ids"]) == 12
    assert look["score_ids"][-1] == f"{cluster_day(12)}_pm:primary"     # the first 12 in cluster order
    assert doc["next_look"] == 18


def test_promotion_and_harm_stop(tmp_path, scoring):
    good = [0.11, 0.12, 0.10, 0.13, 0.12, 0.11, 0.10, 0.12, 0.13, 0.11, 0.12, 0.10]
    ctx = ctx_at(tmp_path, NOW, scoring)
    build_clusters(ctx, range(13), d=good)
    SCR.run(ctx)
    doc = json_doc(ctx)
    assert doc["looks_done"][0]["decision"] == "promote" and doc["status"] == "promoted"
    assert doc["next_look"] is None
    root2 = tmp_path / "harm"
    ctx2 = ctx_at(root2, NOW, scoring)
    build_clusters(ctx2, range(13), d=[-x for x in good])
    SCR.run(ctx2)
    doc2 = json_doc(ctx2)
    assert doc2["looks_done"][0]["decision"] == "harm_stop" and doc2["status"] == "harm_stop"


# --------------------------------------------------------------------------- A1: the O1 gate (P7) and the look extras (O3)

def _o1(monkeypatch, value):
    cfg = C.cfg()
    if value is None:
        monkeypatch.delitem(cfg, "o1", raising=False)
    else:
        monkeypatch.setitem(cfg, "o1", value)


@pytest.mark.parametrize("o1", [None, {"confirmed": False, "date": "2026-12-18", "by": "orchestrator",
                                       "ref": "LIVE_LETF.md 21 A1"}, {"confirmed": "yes"}])
def test_o1_gate_refuses_live_rows_without_the_confirmation(tmp_path, monkeypatch, o1):
    """LIVE_LETF.md 21 A1 (P7): resolving or scoring a live (non-synthetic) row needs fyl_config.json's
    o1.confirmed to be true; otherwise exit 20 with the reason, and nothing is resolved, scored or written."""
    _o1(monkeypatch, o1)
    ctx = ctx_at(tmp_path, NOW, F.scoring)
    df = log_run(ctx, f"{SESS[3]}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])   # no manifest: live
    outcomes(ctx, df, "TP")
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    with pytest.raises(C.FylStop) as e:
        SCR.run(ctx)
    assert e.value.code == C.STOP and "O1" in e.value.reason and "fyl_config.json" in e.value.reason
    assert e.value.extra.get("gate") == "o1"
    after = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    assert after == before and not (ctx.out / FF.SCORES_LOG).exists()


def test_o1_gate_passes_when_confirmed_and_for_synthetic_rows(tmp_path, monkeypatch):
    _o1(monkeypatch, {"confirmed": True, "date": "2026-12-18", "by": "orchestrator", "ref": "LIVE_LETF.md 21 A1"})
    ctx = ctx_at(tmp_path / "a", NOW, F.scoring)
    df = log_run(ctx, f"{SESS[3]}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])
    outcomes(ctx, df, "TP")
    assert SCR.run(ctx)["n_scores"] == 2
    # rows of runs whose manifest records synthetic parameters (tests, dry runs) are not live rows
    _o1(monkeypatch, None)
    ctx = ctx_at(tmp_path / "b", NOW, F.scoring)
    rid = f"{SESS[3]}_pm"
    df = log_run(ctx, rid, [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])
    ctx.out_runs.mkdir(parents=True, exist_ok=True)
    C.atomic_write_json(ctx.out_runs / f"{rid}.run.json", {"run_id": rid, "model": {"synthetic": True}})
    outcomes(ctx, df, "TP")
    assert SCR.run(ctx)["n_scores"] == 2
    # the same run with a manifest saying synthetic false is live: refused
    C.atomic_write_json(ctx.out_runs / f"{rid}.run.json", {"run_id": rid, "model": {"synthetic": False}})
    df2 = log_run(ctx, f"{SESS[4]}_pm", [("TQQQ", "NDX:3", "S1", vec(0.5), PC, 1)])
    C.atomic_write_json(ctx.out_runs / f"{SESS[4]}_pm.run.json", {"model": {"synthetic": False}})
    outcomes(ctx, df2, "TP")
    with pytest.raises(C.FylStop, match="O1"):
        SCR.run(ctx)


def test_o1_key_is_confirmed_in_the_committed_config():
    import json as _json
    doc = _json.loads((C.CODE / "fyl_config.json").read_text())
    assert {k: doc["o1"][k] for k in ("confirmed", "date", "by", "ref")} == \
        {"confirmed": True, "date": "2026-12-18", "by": "orchestrator", "ref": "LIVE_LETF.md 21 A1"}


EXTRA_KEYS = ("owner_literal", "skew", "acf1", "voids", "calibration_by_direction")


def _fragment_hits(doc) -> set[str]:
    """Keys of a committed JSON document holding a forbidden fragment (the rule of test_fyl_hygiene: tokens of the
    key; "win" only as a whole token, every other fragment also in its longer forms)."""
    import re
    frags = C.cfg()["hygiene"]["forbidden_fragments"]
    keys: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                keys.add(str(k))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(doc)
    out = set()
    for k in keys:
        toks = [t for t in re.split(r"[^a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", k).lower()) if t]
        for f in frags:
            parts = f.split("_")
            for i in range(len(toks) - len(parts) + 1):
                seg = toks[i:i + len(parts)]
                if seg[:-1] == parts[:-1] and (seg[-1] == parts[-1] or (parts[-1] != "win" and
                                                                         seg[-1].startswith(parts[-1]))):
                    out.add(k)
    return out


def build_clusters_dir(ctx, ks, d=D, void_row_at=None):
    """build_clusters with directions: TQQQ rows long (+3), SOXL rows inverse (-3); at cluster ``void_row_at`` the
    SOXL row is void (no_bar)."""
    j = 0
    for k in ks:
        day = cluster_day(k)
        selloff(ctx, {day: 1, SESS[8 + 35 * k + 1]: 0})
        if k == VOID_K:
            continue
        a = 0.4 * math.exp(d[j])
        df = log_run(ctx, f"{day}_pm", [("TQQQ", "NDX:3", "S1", vec(a), PC, 1),
                                       ("TQQQ", "NDX:3", "S2", vec(a), PC, 1),
                                       ("SOXL", "SOX:3", "S1", vec(a), PC, 1)])
        _set_leverage(ctx, df, {"TQQQ": "3", "SOXL": "-3"})
        outcomes(ctx, df, ["TP", "TP", "VOID" if k == void_row_at else "TP"])
        j += 1
    return j


def _set_leverage(ctx, df, lev):
    """Test book only: fill the leverage column of rows just logged (a hand-built book; live logs are sealed)."""
    p = ctx.out / FF.FORECAST_LOG
    t = FF.read_csv_text(p)
    m = t["forecast_id"].isin(df["forecast_id"])
    t.loc[m, "leverage"] = t.loc[m, "ticker"].map(lev)
    p.write_text(t.to_csv(index=False, lineterminator="\n"))


def test_look_extras_only_at_a_look(tmp_path, monkeypatch, scoring):
    """O3: at a look promotion.json also reports the owner's literal rule (t >= 2 at the first look of 12), the
    skewness and lag-1 autocorrelation of the cluster scores, voids by reason and calibration-in-the-large by fund
    direction; between looks none of it is computed or written."""
    calls = {"n": 0}
    real = SCR._look_extras

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(SCR, "_look_extras", counted)
    ctx = ctx_at(tmp_path, NOW, scoring)
    assert build_clusters_dir(ctx, range(12), void_row_at=2) == 11
    SCR.run(ctx)
    text = (ctx.out / "promotion.json").read_text()
    assert calls["n"] == 0 and not any(f'"{k}"' in text for k in EXTRA_KEYS)
    ctx = ctx_at(tmp_path, NOW + pd.Timedelta(days=30), scoring)
    selloff(ctx, {cluster_day(12): 1})
    df = log_run(ctx, f"{cluster_day(12)}_pm", [("TQQQ", "NDX:3", "S1", vec(0.4 * math.exp(D[11])), PC, 1)])
    _set_leverage(ctx, df, {"TQQQ": "3"})
    outcomes(ctx, df, "TP")
    SCR.run(ctx)
    assert calls["n"] == 1
    look = json_doc(ctx)["looks_done"][0]
    d = np.array(D[:12])
    m = d.mean()
    skew = float(np.mean((d - m) ** 3) / np.mean((d - m) ** 2) ** 1.5)
    acf1 = float(np.sum((d[:-1] - m) * (d[1:] - m)) / np.sum((d - m) ** 2))
    assert look["skew"] == pytest.approx(skew, abs=1e-6) and look["acf1"] == pytest.approx(acf1, abs=1e-6)
    lit = look["owner_literal"]
    assert lit["t"] == pytest.approx(look["t"]) and lit["met"] == bool(look["t"] >= 2.0) and "12" in lit["rule"]
    assert look["voids"] == {"clusters": {"no_record": 1}, "rows": {"no_bar": 1}}
    cal = look["calibration_by_direction"]
    assert set(cal) == {"long", "inverse"}
    assert cal["long"]["n"] == 23 and cal["inverse"]["n"] == 10          # 11 + 1 runs; one SOXL row void
    # calibration-in-the-large as mean forecast minus observed share, per engine and category; the share itself (a
    # hit rate) and the mean forecasts are not printed (O1: never a hit rate or a count of categories)
    assert set(cal["long"]) == {"n", "forecast_minus_observed"} and set(cal["inverse"]) == set(cal["long"])
    fmo = cal["long"]["forecast_minus_observed"]
    assert set(fmo) == {"model", "comparator"} and all(set(fmo[e]) == {"TP", "STOP", "TIME"} for e in fmo)
    p_long = np.mean([0.4 * math.exp(x) for x in D[:11] for _ in (0, 1)] + [0.4 * math.exp(D[11])])
    assert fmo["model"]["TP"] == pytest.approx(p_long - 1.0, abs=1e-4)      # every long row ended TP
    assert fmo["comparator"]["TP"] == pytest.approx(0.4 - 1.0, abs=1e-4)
    assert all(sum(fmo[e].values()) == pytest.approx(0.0, abs=1e-5) for e in fmo)
    assert _fragment_hits(json_doc(ctx)) == set()                       # hygiene: no forbidden key in a look


def test_look_extras_owner_literal_only_at_the_first_look(tmp_path, scoring):
    """The owner's literal rule belongs to the first look (12); a later look (18) carries the other extras only.
    (The calendar tables end before an 18th cluster 31 sessions apart, so the later look is called directly.)"""
    ctx = ctx_at(tmp_path, NOW, scoring)
    build_clusters(ctx, range(13))
    SCR.run(ctx)
    recs = SCR.records(ctx)
    cl = SCR.cluster_frame(ctx, min(recs))
    sub, _ = SCR.cluster_scores(ctx, cl, recs)
    stat = scoring.promotion_stat(np.array([c["d"] for c in sub[:12]]))
    looks = [int(x) for x in SCR.SC["looks"]]
    first = SCR._look_extras(ctx, cl, recs, sub[:12], 12, stat, looks)
    later = SCR._look_extras(ctx, cl, recs, sub[:12], 18, stat, looks)
    assert "owner_literal" in first and "owner_literal" not in later
    assert all(k in later for k in ("skew", "acf1", "voids", "calibration_by_direction"))
