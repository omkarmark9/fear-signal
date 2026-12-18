"""Scoring, episodes and promotion (LIVE_LETF section 11): part B's code around part A's functions.

- resolve due rows (fyl_resolve, the only importer of it) into the closed outcome store;
- per-row scores (fy_scoring.row_scores on the logged vectors) into the closed store rows_scored.parquet;
- one letf_scores.csv row per (run, scope) once every S row of the run is resolved or void;
- episodes from selloff_log.csv only (the selloff_day flags of the latest row of each session; an episode starts on a
  selloff day more than 5 sessions after the previous one, the rule of fy_scoring.selloff_days) and clusters
  (fy_scoring.clusters, window 30), the first episode after the first live record starting cluster 1;
- promotion.json: between looks only counts; at a look (12, 18, 24, 36, 48 complete clusters) the test of 11.4,
  and the extras of LIVE_LETF.md 21 A1 (O3): the owner's literal rule at the first look, the skewness and lag-1
  autocorrelation of the cluster scores, voids by reason and calibration-in-the-large by fund direction.

No code here computes, writes or messages an aggregate of live scores across runs before a look.

The O1 gate (A1, P7): resolving or scoring a live row (one whose run manifest does not record synthetic parameters)
needs fyl_config.json's o1.confirmed to be true; otherwise run() stops (exit 20) before it reads or writes anything.
"""
from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

import fyl_common as C
import fyl_files as FF
import fyl_resolve as RS

SC = C.cfg()["score"]
CAT_IDX = {"TP": 0, "STOP": 1, "TIME": 2}
ROWS_COLUMNS = ["forecast_id", "run_id", "pair_id", "informative", "category", "ls_m", "ls_c", "d", "brier_m",
                "brier_c", "scored_utc"]


# --------------------------------------------------------------------------- stores

def rows_path(ctx: C.Ctx):
    return ctx.outcomes_dir / "rows_scored.parquet"


def load_rows(ctx: C.Ctx) -> pd.DataFrame:
    p = rows_path(ctx)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=ROWS_COLUMNS)


def _write_rows(ctx: C.Ctx, df: pd.DataFrame) -> None:
    buf = io.BytesIO()
    df[ROWS_COLUMNS].to_parquet(buf, index=False)
    C.atomic_write_bytes(rows_path(ctx), buf.getvalue())


def forecast_log(ctx: C.Ctx) -> pd.DataFrame:
    return FF.read_csv_text(ctx.out / FF.FORECAST_LOG)


def oldest_unresolved(ctx: C.Ctx) -> str | None:
    """The entry session of the oldest logged row without an outcome (the am's historicals window reaches it)."""
    log = forecast_log(ctx)
    if log.empty:
        return None
    st = RS.load_store(ctx)
    done = set(st["forecast_id"]) if len(st) else set()
    open_ = log[~log["forecast_id"].isin(done)]
    return min(open_["entry_session"]) if len(open_) else None


# --------------------------------------------------------------------------- the record rule (5.3)

def _ops_pushed(ctx: C.Ctx) -> dict[str, str]:
    ops = FF.read_csv_text(ctx.out / FF.OPS_LOG)
    out = {}
    if ops.empty:
        return out
    for r in ops.to_dict("records"):
        p = r.get("pushed_utc") or ""
        if p and (r["run_id"] not in out or p < out[r["run_id"]]):
            out[r["run_id"]] = p
    return out


def records(ctx: C.Ctx) -> dict[str, dict]:
    """Entry session -> {"run_id", "fallback_am"} for sessions with a record."""
    ledger = FF.ledger_lines(ctx)
    pushed = _ops_pushed(ctx)
    by_T: dict[str, dict[str, list]] = {}
    for x in ledger:
        try:
            T, kind, n = C.parse_run_id(x["run_id"])
        except Exception:
            continue
        by_T.setdefault(T, {}).setdefault(kind, []).append((n, x))
    out = {}
    for T, kinds in by_T.items():
        def ok(x, deadline, push_by):
            if C.utc(x["sealed_utc"]) >= deadline:
                return False
            if not ctx.git:
                return True
            p = pushed.get(x["run_id"])
            return bool(p) and C.utc(p) < push_by
        pm = sorted(kinds.get("pm", []), key=lambda t: t[0])
        dl = C.deadlines("pm", T)["nothing_written_after"]
        good = [x for _, x in pm if ok(x, dl, C.close_utc(T))]
        if good:
            out[T] = {"run_id": good[-1]["run_id"], "fallback_am": False}
            continue
        am = sorted(kinds.get("am", []), key=lambda t: t[0])
        dl_am = C.at_ny(T, C.cfg()["times"]["record_am_sealed_by"]) + pd.Timedelta(seconds=1)
        good = [x for _, x in am if ok(x, dl_am, C.open_utc(T))]
        if good:
            out[T] = {"run_id": good[-1]["run_id"], "fallback_am": True}
    return out


# --------------------------------------------------------------------------- episodes and clusters (11.3)

def selloff_table(ctx: C.Ctx) -> pd.DataFrame:
    """The latest row of each session (corrections supersede)."""
    s = FF.read_csv_text(ctx.out / FF.SELLOFF_LOG)
    if s.empty:
        return pd.DataFrame(columns=["session", "selloff_day"])
    s = s.drop_duplicates("session", keep="last").sort_values("session").reset_index(drop=True)
    s["selloff_day"] = pd.to_numeric(s["selloff_day"], errors="coerce").fillna(0).astype(int)
    return s


def episodes(table: pd.DataFrame, gap: int = int(C.cfg()["vix"]["gap"])) -> list[str]:
    days = list(table.loc[table["selloff_day"] == 1, "session"])
    out, last = [], None
    for d in days:
        if last is None or len(C.sessions_between(last, d)) - 1 > gap:
            out.append(d)
        last = d
    return out


def cluster_frame(ctx: C.Ctx, first_record: str | None) -> pd.DataFrame:
    scoring = ctx.get_scoring()
    tab = selloff_table(ctx)
    eps = [e for e in episodes(tab) if first_record is not None and e >= first_record]
    if not eps:
        return pd.DataFrame(columns=["cluster_id", "first_day", "episode_starts"])
    sess = C.sessions_between(eps[0], eps[-1])
    return scoring.clusters(eps, sess, window=int(SC["merge_window"]))


# --------------------------------------------------------------------------- run

def o1_confirmed() -> bool:
    """fyl_config.json "o1": {"confirmed": true, ...} (LIVE_LETF.md 21 A1): exactly the boolean true."""
    o1 = C.cfg().get("o1")
    return isinstance(o1, dict) and o1.get("confirmed") is True


def _synthetic_runs(ctx: C.Ctx, run_ids) -> set[str]:
    """Runs whose manifest records synthetic parameters (tests and dry runs). A run without a readable manifest is
    not synthetic: its rows are live rows."""
    out = set()
    for rid in set(run_ids):
        man = C.read_json(ctx.out_runs / f"{rid}.run.json", {}) or {}
        if (man.get("model") or {}).get("synthetic") is True:
            out.add(rid)
    return out


def o1_gate(ctx: C.Ctx, rows: pd.DataFrame) -> None:
    """Refuse (exit 20) to resolve or score live rows unless O1 is confirmed (A1, P7)."""
    if rows is None or rows.empty or o1_confirmed():
        return
    live = rows[~rows["run_id"].isin(_synthetic_runs(ctx, rows["run_id"]))]
    if len(live):
        raise C.FylStop(C.STOP, f"live scoring refused: {len(live)} live rows to resolve or score and O1 is not "
                                "confirmed (fyl_config.json key o1.confirmed must be true; LIVE_LETF.md 21 A1)",
                        gate="o1")


def run(ctx: C.Ctx, through: str | None = None, run_id: str = "") -> dict:
    """Resolve due rows, score rows, write per-run scores of complete runs, update promotion.json."""
    now = C.utc(ctx.now())
    scoring = ctx.get_scoring()
    log = forecast_log(ctx)
    out = {"changed": False, "n_resolved": 0, "n_scores": 0, "through": through}
    if log.empty:
        return out
    store = RS.load_store(ctx)
    done = set(store["forecast_id"]) if len(store) else set()
    open_ = log[~log["forecast_id"].isin(done)]
    open_ = open_[open_["entry_session"] > RS.HO_END]
    if through:
        open_ = open_[open_["entry_session"] <= through]
    due = open_[[RS.is_due(r, now) for r in open_.to_dict("records")]]
    # the O1 gate: before anything is resolved, scored or written (the log and the store are read above)
    o1_gate(ctx, pd.concat([due, log[log["forecast_id"].isin(done)]]))
    notes: dict = {}
    new = RS.resolve(ctx, due, now, run_id, notes=notes) if len(due) else []
    n_new = RS.append_outcomes(ctx, new)
    out["n_resolved"] = n_new
    if notes.get("basis_missing"):                  # funds without both Robinhood bases (A1 P8): tickers and why only
        out["basis_missing"] = notes["basis_missing"]
    store = RS.load_store(ctx)
    # per-row scores
    rows = load_rows(ctx)
    have = set(rows["forecast_id"]) if len(rows) else set()
    cat = dict(zip(store["forecast_id"], store["category"])) if len(store) else {}
    todo = log[log["forecast_id"].isin(cat) & ~log["forecast_id"].isin(have)]
    if len(todo):
        add = []
        for r in todo.to_dict("records"):
            c = cat[r["forecast_id"]]
            rec = {"forecast_id": r["forecast_id"], "run_id": r["run_id"], "pair_id": r["pair_id"],
                   "informative": int(float(r["informative"] or 0)), "category": c, "ls_m": np.nan, "ls_c": np.nan,
                   "d": np.nan, "brier_m": np.nan, "brier_c": np.nan, "scored_utc": C.iso(now)}
            Pm = np.array([[_f(r["p_tp_m"]), _f(r["p_stop_m"]), _f(r["p_time_m"])]])
            Pc = np.array([[_f(r["p_tp_c"]), _f(r["p_stop_c"]), _f(r["p_time_c"])]])
            if c in CAT_IDX and np.isfinite(Pm).all() and np.isfinite(Pc).all():
                s = scoring.row_scores(Pm, Pc, np.array([CAT_IDX[c]]))
                for k in ("ls_m", "ls_c", "d", "brier_m", "brier_c"):
                    rec[k] = float(s[k].iloc[0])
            add.append(rec)
        rows = pd.concat([rows, pd.DataFrame(add, columns=ROWS_COLUMNS)], ignore_index=True) if len(rows) else \
            pd.DataFrame(add, columns=ROWS_COLUMNS)
        _write_rows(ctx, rows)
    # per-run scores of complete runs; a changed field of a run already scored appends a correction (11.2)
    written = FF.read_csv_text(ctx.out / FF.SCORES_LOG)
    latest = latest_scores(written)
    ids = set(written["score_id"]) if len(written) else set()
    recs = records(ctx)
    first_record = min(recs) if recs else None
    cl = cluster_frame(ctx, first_record)
    first_days = dict(zip(cl["first_day"], cl["cluster_id"])) if len(cl) else {}
    ep_of = {}
    for _, c in cl.iterrows():
        for e in str(c["episode_starts"]).split(";"):
            ep_of[e] = int(c["cluster_id"])
    tab = selloff_table(ctx)
    sell = dict(zip(tab["session"], tab["selloff_day"]))
    eps = episodes(tab)
    new_scores = []
    st_by = store.set_index("forecast_id") if len(store) else None
    for rid, g in log.groupby("run_id", sort=True):
        if st_by is None or not g["forecast_id"].isin(st_by.index).all():
            continue                                               # some S row still open
        T = str(g["entry_session"].iloc[0])
        kind = str(g["kind"].iloc[0])
        o = st_by.loc[list(g["forecast_id"])]
        rs = rows[rows["run_id"] == rid]
        sc = scoring.run_score(rs.assign(informative=rs["informative"].astype(int))) if len(rs) else None
        rec_ = recs.get(T)
        is_record = int(bool(rec_ and rec_["run_id"] == rid))
        man = C.read_json(ctx.out_runs / f"{rid}.run.json", {}) or {}
        labels = man.get("labels", {})
        void = o["category"] == "VOID"
        srcs = sorted(set(x for x in o.loc[~void, "src"] if x))
        source = "rh+yahoo" if ("rh+yahoo" in srcs or ("rh" in srcs and "yahoo" in srcs)) else (srcs[0] if srcs
                                                                                                else "")
        fl = ";".join(o["flags"].astype(str))
        resolved_through = max([x for x in o["exit_session"] if x] or [""])
        sday = sell.get(T)
        ep_id = T if T in eps else ""
        cid = ep_of.get(T, "")
        cfirst = int(T in first_days)
        for scope in ("primary", "brier"):
            if sc is None:
                mm = cm = dr = np.nan
                ni, npair = 0, 0
            elif scope == "primary":
                mm, cm, dr = sc["model_mean"], sc["comp_mean"], sc["d_run"]
                ni, npair = sc["n_informative"], sc["n_pairs"]
            else:
                mm, cm, dr = sc["brier_model_mean"], sc["brier_comp_mean"], sc["brier_d_run"]
                ni, npair = sc["n_informative"], sc["n_pairs"]
            if kind == "am" and not is_record:
                why = "am_diagnostic"
            elif not is_record:
                why = "not_record"
            elif not cfirst:
                why = "not_cluster_first"
            elif sc is None or not math.isfinite(_f(sc["d_run"])):
                why = "void"
            else:
                why = ""
            elig = int(scope == "primary" and why == "")
            row = {
                "score_id": f"{rid}:{scope}", "run_id": rid, "kind": kind, "entry_session": T, "record": is_record,
                "fallback_am": int(bool(rec_ and rec_["fallback_am"] and is_record)),
                "late": int(bool(labels.get("late"))), "after_decision": int(bool(labels.get("after_decision"))),
                "scope": scope, "n_logged": int(len(g)), "n_scored": int(np.isfinite(rs["d"].astype(float)).sum())
                if len(rs) else 0, "n_void": int(void.sum()), "n_informative": int(ni), "n_pairs": int(npair),
                "model_mean": _r(mm), "comp_mean": _r(cm), "d_run": _r(dr), "resolved_through": resolved_through,
                "sources": source, "n_bar_conflict": int(fl.count("bar_conflict")),
                "n_split_in_window": int(fl.count("split_in_window")),
                "n_distribution_in_window": int(fl.count("distribution_in_window")),
                "selloff_day": "" if sday is None else int(sday), "episode_id": ep_id, "cluster_id": cid,
                "cluster_first": cfirst, "eligible": elig, "ineligible_reason": why,
                "model_version": str(g["model_version"].iloc[0]), "scorer_version": SC["scorer_version"],
                "written_utc": C.iso(now), "supersedes": ""}
            old = latest.get((rid, scope))
            if old is None:
                new_scores.append(row)
            elif _changed(old, row):
                row["score_id"] = _correction_id(rid, scope, ids)
                row["supersedes"] = old["score_id"]
                ids.add(row["score_id"])
                new_scores.append(row)
    if new_scores:
        FF.append_rows(ctx, FF.SCORES_LOG, pd.DataFrame(new_scores, columns=FF.SCORE_COLUMNS))
        out["n_scores"] = len(new_scores)
    mv = str(log["model_version"].iloc[-1]) if "model_version" in log.columns and len(log) else None
    prom = promotion(ctx, cl, recs, mv)
    out["changed"] = bool(n_new or new_scores or prom.get("changed"))
    out["through"] = through or C.session_before(C.ds(C.ny(now)))
    out["promotion_status"] = prom.get("status")
    return out


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _r(x, nd: int = 6):
    v = _f(x)
    return np.nan if not math.isfinite(v) else round(v, nd)


# --------------------------------------------------------------------------- corrections (11.2)

COMPARED = [c for c in FF.SCORE_COLUMNS if c not in ("score_id", "written_utc", "supersedes", "scorer_version")]


def latest_scores(sc: pd.DataFrame) -> dict[tuple[str, str], dict]:
    """(run_id, scope) -> the latest row not superseded (the row that counts)."""
    if sc.empty:
        return {}
    gone = set(sc["supersedes"]) - {""}
    out = {}
    for r in sc.to_dict("records"):
        if r["score_id"] not in gone:
            out[(r["run_id"], r["scope"])] = r
    return out


def _as_text(row: dict) -> dict:
    b = FF.csv_bytes(pd.DataFrame([row], columns=FF.SCORE_COLUMNS), FF.SCORE_COLUMNS)
    return pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False).iloc[0].to_dict()


def _changed(old: dict, row: dict) -> bool:
    new = _as_text(row)
    return any(str(old.get(c, "")) != str(new.get(c, "")) for c in COMPARED)


def _correction_id(rid: str, scope: str, ids: set) -> str:
    """A correction keeps the run and scope in its id and adds `:c<n>` (score ids stay unique in the append-only
    file); its `supersedes` names the row it replaces."""
    n = 1
    while f"{rid}:{scope}:c{n}" in ids:
        n += 1
    return f"{rid}:{scope}:c{n}"


# --------------------------------------------------------------------------- promotion.json (11.5)

def cluster_scores(ctx: C.Ctx, cl: pd.DataFrame, recs: dict) -> tuple[list[dict], int]:
    """Complete clusters (d_c known) and the count of void ones. Reads only the rows needed for d_c."""
    sc = FF.read_csv_text(ctx.out / FF.SCORES_LOG)
    if sc.empty or cl.empty:
        return [], 0
    sc = sc[sc["scope"] == "primary"]
    superseded = set(sc["supersedes"]) - {""}
    sc = sc[~sc["score_id"].isin(superseded)]
    out, void = [], 0
    for _, c in cl.iterrows():
        day = c["first_day"]
        rec = recs.get(day)
        if rec is None:
            void += 1
            continue
        row = sc[sc["run_id"] == rec["run_id"]]
        if row.empty:
            continue                                               # not complete yet
        d = _f(row["d_run"].iloc[-1])
        if not math.isfinite(d):
            void += 1
            continue
        out.append({"cluster_id": int(c["cluster_id"]), "first_day": day, "d": d,
                    "score_id": row["score_id"].iloc[-1]})
    return out, void


def promotion(ctx: C.Ctx, cl: pd.DataFrame, recs: dict, model_version: str | None = None) -> dict:
    """promotion.json (11.5): between looks only counts; at a look (n complete clusters reaching 12, 18, 24, 36 or
    48) the test of 11.4 on the first n complete clusters in cluster order. A pass that completes several clusters at
    once still takes every look it crosses, in order."""
    p = ctx.out / "promotion.json"
    doc = C.read_json(p, {}) or {}
    looks = [int(x) for x in SC["looks"]]
    complete, void = cluster_scores(ctx, cl, recs)
    n = len(complete)
    done = list(doc.get("looks_done", []))
    done_at = {int(x["look"]) for x in done}
    status = doc.get("status", "running")
    params = getattr(ctx, "params", None)
    mv = params.model_version if params is not None else (model_version or doc.get("model_version"))
    new = {"spec": C.cfg()["spec"], "model_version": mv, "clusters_complete": n, "clusters_void": void,
           "next_look": None, "status": status, "updated_utc": doc.get("updated_utc")}
    for x in looks:
        if new["status"] != "running" or x > n or x in done_at:
            continue
        scoring = ctx.get_scoring()
        sub = complete[:x]
        d = np.array([c["d"] for c in sub], dtype=float)
        stat = scoring.promotion_stat(d)
        dec = scoring.look_decision(stat, looks=tuple(looks), c=float(SC["c"]), harm=float(SC["harm"]))
        look = {"look": x, "n": stat["n"], "mean": stat["mean"], "sd": stat["sd"], "t": stat["t"],
                "i_star": stat["i_star"], "t_loo": stat["t_loo"], "decision": dec,
                "score_ids": [c["score_id"] for c in sub], "am_pm_diag": _am_pm_diag(ctx)}
        look.update(_look_extras(ctx, cl, recs, sub, x, stat, looks))       # at a look only (A1, O3)
        done = done + [C.clean(look)]
        done_at.add(x)
        new["status"] = {"promote": "promoted", "harm_stop": "harm_stop", "ended": "ended"}.get(dec, "running")
    if done:
        new["looks_done"] = done
    new["next_look"] = next((x for x in looks if x > n), None) if new["status"] == "running" else None
    keys = ("model_version", "clusters_complete", "clusters_void", "next_look", "status", "looks_done")
    changed = any(new.get(k) != doc.get(k) for k in keys)
    if changed:
        new["updated_utc"] = C.iso(ctx.now())
        C.atomic_write_json(p, new)
    return {"changed": changed, "status": new["status"]}


def _look_extras(ctx: C.Ctx, cl: pd.DataFrame, recs: dict, sub: list[dict], x: int, stat: dict,
                 looks: list[int]) -> dict:
    """Reported at a look only, never applied (LIVE_LETF.md 21 A1, O3; called from promotion() inside a look):
    - owner_literal (first look only): the owner's literal rule, t >= 2 at 12 clusters, on the same t;
    - skew = m3 / m2^1.5 and acf1 = sum (d_i - m)(d_i+1 - m) / sum (d_i - m)^2 of the look's cluster scores in cluster
      order (statistics review O2);
    - voids (statistics review O6): clusters up to the look's last one without a score, by reason (no_record: no
      record run on the first day; no_score: d_run empty), and the void rows of the look's record runs by void_reason;
    - calibration_by_direction (statistics review O1): over the informative rows of the look's record runs with a
      category, by fund direction (long: leverage > 0, inverse: < 0): n and calibration-in-the-large as
      forecast_minus_observed, for the model and the comparator and each category, the mean forecast minus the
      observed share (> 0: the engine over-forecasts the category). The share itself is a hit rate and is never
      written (O1), nor are the mean forecasts, from which it would follow."""
    d = np.array([c["d"] for c in sub], dtype=float)
    m = d.mean()
    m2 = float(np.mean((d - m) ** 2))
    out: dict = {"skew": float(np.mean((d - m) ** 3) / m2 ** 1.5) if m2 > 0 else None,
                 "acf1": float(np.sum((d[:-1] - m) * (d[1:] - m)) / np.sum((d - m) ** 2)) if m2 > 0 else None}
    if x == looks[0]:
        t = _f(stat.get("t"))
        out["owner_literal"] = {"rule": f"t >= 2 at the first look ({looks[0]} clusters); the owner's literal "
                                        "reading, reported, not applied",
                                "t": t if math.isfinite(t) else None, "met": bool(math.isfinite(t) and t >= 2.0)}
    # voids
    last_id = max(int(c["cluster_id"]) for c in sub)
    have = {int(c["cluster_id"]) for c in sub}
    sc = FF.read_csv_text(ctx.out / FF.SCORES_LOG)
    scored_runs = set(sc.loc[sc["scope"] == "primary", "run_id"]) if len(sc) else set()
    vc: dict[str, int] = {}
    for _, c in cl.iterrows():
        cid = int(c["cluster_id"])
        if cid > last_id or cid in have:
            continue
        rec = recs.get(c["first_day"])
        why = "no_record" if rec is None else ("no_score" if rec["run_id"] in scored_runs else None)
        if why:
            vc[why] = vc.get(why, 0) + 1
    runs = [recs[c["first_day"]]["run_id"] for c in sub if c["first_day"] in recs]
    store = RS.load_store(ctx)
    log = forecast_log(ctx)
    lr = log[log["run_id"].isin(runs)]
    st = store[store["forecast_id"].isin(lr["forecast_id"])] if len(store) else store
    vr: dict[str, int] = {}
    for r in st[st["category"] == "VOID"].to_dict("records") if len(st) else []:
        k = str(r.get("void_reason") or "unknown")
        vr[k] = vr.get(k, 0) + 1
    out["voids"] = {"clusters": dict(sorted(vc.items())), "rows": dict(sorted(vr.items()))}
    # calibration-in-the-large by direction
    cat = dict(zip(st["forecast_id"], st["category"])) if len(st) else {}
    cal = {}
    rows = lr[lr["forecast_id"].map(lambda f: cat.get(f) in CAT_IDX)]
    rows = rows[pd.to_numeric(rows["informative"], errors="coerce").fillna(0).astype(int) == 1]
    lev = pd.to_numeric(rows["leverage"], errors="coerce")
    for name, mask in (("long", lev > 0), ("inverse", lev < 0)):
        g = rows[mask.fillna(False)]
        if g.empty:
            cal[name] = {"n": 0}
            continue
        cats = g["forecast_id"].map(cat)
        share = {k: float((cats == k).mean()) for k in CAT_IDX}
        cal[name] = {"n": int(len(g)), "forecast_minus_observed": {
            eng: {k: round(float(pd.to_numeric(g[f"p_{k.lower()}_{suf}"], errors="coerce").mean()) - share[k], 6)
                  for k in CAT_IDX}
            for eng, suf in (("model", "m"), ("comparator", "c"))}}
    out["calibration_by_direction"] = cal
    return C.clean(out)


def _am_pm_diag(ctx: C.Ctx) -> float | None:
    """Reported only at a look: the mean of am-minus-pm d_run over sessions with both primary rows."""
    sc = FF.read_csv_text(ctx.out / FF.SCORES_LOG)
    if sc.empty:
        return None
    sc = sc[sc["scope"] == "primary"].copy()
    sc["d"] = pd.to_numeric(sc["d_run"], errors="coerce")
    am = sc[sc["kind"] == "am"].groupby("entry_session")["d"].last()
    pm = sc[sc["kind"] == "pm"].groupby("entry_session")["d"].last()
    both = (am - pm).dropna()
    return float(both.mean()) if len(both) else None
