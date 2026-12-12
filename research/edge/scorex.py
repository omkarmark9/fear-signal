"""Forward scoring of asks 3 and 4: the events and supply rows of the run files (research/edge/PREREG_P.md, A6).

Outcomes
* events.move rows resolve from closes, like the exits: R = close(exit_day) / close(t_b) - 1 with t_b and exit_day
  read from the row's `resolves:` clause (official closes in the run bars; split-adjusted, dividends excluded).
* Every other scored row resolves from outputs/edge/outcomes.csv, an append-only log of published numbers and settled
  events, each with its source and publication time (a later line for the same item replaces an earlier one, so a
  correction is a new line):
      part,key,quantity,value,event,y,published_ny,source,recorded_on,recorded_by,note
  - a quantity line (quantity, value): the published value of one quantity of a row key, e.g.
    (supply, kr_semis_2026-12, value, 71234) or (events, MU:2026-12-17, fq2_rev_guide, 74.0). It resolves
      quantile rows: supply `qNN` (quantity `value`), events `<quantity>_qNN`;
      threshold rows: supply `p_gt_X`, `p_ge_X`, `p_lt_X`, `p_le_X`, `p_above_X`, `p_below_X` (quantity `value`),
      `p_yoy_<op>_X` (quantity `yoy`), the capex `p_gt_prev_qtr_X`, `p_gt_guide_*_implied*_X`, `p_gt_X_guide_ex_fl`
      (quantity `value`), TrendForce `p_mid_<op>_X` and `p_lo_<op>_X` (quantities `mid`, else `value`, and `lo`);
      events `<quantity>_<op>_X[B|M]` and `<quantity>_<op>_guide_mid_X[B|M]` (a quantity ending in `_mid` is the
      guide midpoint: `fq2_rev_guide_mid` reads `fq2_rev_guide`).
    Ties follow each row's stated rule: gt, above, lt, below resolve No on equality; ge, le resolve Yes.
  - an event line (event, y in {0, 1}): the settled outcome of one row event, for everything else (beat vs
    consensus, kill tests, joint and path events, contract rows). An event line takes precedence over a quantity.
* A row logged after its outcome was published (asof_ny > published_ny) is void. Rows flagged no_score, rows without
  a model value and rows whose outcome is not in the log are not scored.

Every scored record carries resolved_on (Amendment A11): the New York date that resolved it, the exit_day of an
events.move row (its closing bar) and the New York date of published_ny for a row resolved from the outcome log.

Scores (one record per scored row)
* binary rows: log score (natural log, probabilities floored at 1e-4) and Brier score, model and market;
* quantile rows: pinball loss at the row's level, model and market;
* mean rows (events.move E_absR and straddle_move, forecasts of |R| over the same window): squared error;
* coverage per (run, key) of the central 50% and 90% intervals, model and market (market only where both bounds exist).
* the `other` column (a challenger logged beside the model, e.g. the events reaction-scale challenger; Amendment A10):
  scored like the model wherever it holds a number, informational only; a file without the column, or with no number
  in it, scores exactly as before (no `other` fields appear). The events move rows' challenger is P0 (other_name
  P0_scale_1.4) in runs of edge-events-1.5 and C1 (other_name C1, A10's production scale) from edge-events-1.6
  (Amendment A11); the summary's model-minus-other pools whichever challenger a row carries, so read it per engine.

Summary (outputs/edge/scores/summary_events_supply.json): per part and score kind, rows, outcomes and clusters, mean
scores, and model minus market (positive = model better) with a t statistic over independent clusters (model minus
other the same way where `other` was scored): events
cluster by the report's ISO week (the reaction week), supply by (section, publication date) (the release). A6's
proposed sizing rule (not in force) is evaluated per kind and labelled informational: at least 12 clusters, mean
cluster difference > 0 with t >= 2, also without the most influential cluster.

  python -m research.edge.scorex            # score (also called by scoreedge)
  python -m research.edge.scorex --due      # the outcomes the log still needs, with their resolution text
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "edge" / "runs"
SCORES = ROOT / "outputs" / "edge" / "scores"
OUTCOMES = ROOT / "outputs" / "edge" / "outcomes.csv"
OUT_COLS = ["part", "key", "quantity", "value", "event", "y", "published_ny", "source", "recorded_on", "recorded_by",
            "note"]
RUN_FILE = re.compile(r"^\d{4}-\d{2}-\d{2}_(am|pm)\.csv$")
FLOOR = 1e-4
MIN_CLUSTERS, T_MIN = 12, 2.0

NUM = r"-?\d+(?:\.\d+)?"
SUP_Q = re.compile(r"^q(?P<lvl>\d{2})$")
EV_Q = re.compile(r"^(?P<q>.+)_q(?P<lvl>\d{2})$")
EV_MOVE_Q = re.compile(r"^R_q(?P<lvl>\d{2})$")
SUP_THR = re.compile(rf"^p_(?P<op>gt|ge|lt|le|above|below)_(?P<x>{NUM})$")
SUP_YOY = re.compile(rf"^p_yoy_(?P<op>gt|ge|lt|le)_(?P<x>{NUM})$")
SUP_CAPEX = re.compile(rf"^p_gt_(?:prev_qtr|guide_(?:lo|mid|hi)_implied(?:_cash)?)_(?P<x>{NUM})$")
SUP_CAPEX_FL = re.compile(rf"^p_gt_(?P<x>{NUM})_guide_ex_fl$")
SUP_TF = re.compile(rf"^p_(?P<which>mid|lo)_(?P<op>le|ge|lt|gt)_(?P<x>{NUM})$")
EV_THR = re.compile(rf"^(?P<q>[a-z0-9_]+?)_(?P<op>gt|ge|lt|le)_(?:guide_mid_)?(?P<x>{NUM})(?P<u>[BM])?$")
RESOLVES_R = re.compile(r"R = official close on exit_day (\d{4}-\d{2}-\d{2}) / official close on (\d{4}-\d{2}-\d{2})")
QUANT_EVENTS = ("R_q05", "R_q25", "R_q50", "R_q75", "R_q95")


# ------------------------------------------------------------------ outcomes

def load_outcomes(path: Path = OUTCOMES) -> tuple[dict, dict]:
    """({(key, quantity): (value, published)}, {(key, event): (y, published)}); a later line replaces an earlier one."""
    qty, evt = {}, {}
    if not Path(path).exists():
        return qty, evt
    o = pd.read_csv(path, dtype=str).fillna("")
    for _, r in o.iterrows():
        pub = pd.Timestamp(r["published_ny"]) if r["published_ny"] else pd.NaT
        if r["event"]:
            if r["y"] not in ("0", "1"):
                raise ValueError(f"outcomes.csv: event line {r['key']}/{r['event']} needs y 0 or 1, got {r['y']!r}")
            evt[(r["key"], r["event"])] = (int(r["y"]), pub)
        elif r["quantity"]:
            qty[(r["key"], r["quantity"])] = (float(r["value"]), pub)
    return qty, evt


def compare(v: float, op: str, x: float) -> int:
    return int({"gt": v > x, "above": v > x, "ge": v >= x, "lt": v < x, "below": v < x, "le": v <= x}[op])


def quantity_alias(q: str) -> str:
    """A guide threshold names the midpoint (fq2_rev_guide_mid); the quantile rows name the guide (fq2_rev_guide)."""
    return q[:-4] if q.endswith("_mid") else q


def resolve_binary(part: str, key: str, event: str, qty: dict, evt: dict):
    """(y, published, how) or None."""
    if (key, event) in evt:
        y, pub = evt[(key, event)]
        return y, pub, "event"
    def get(qn):
        return qty.get((key, qn))
    if part == "supply":
        for rx, qn in ((SUP_THR, "value"), (SUP_YOY, "yoy")):
            m = rx.match(event)
            if m and get(qn):
                v, pub = get(qn)
                return compare(v, m["op"], float(m["x"])), pub, f"{qn} {m['op']} {m['x']}"
        for rx in (SUP_CAPEX, SUP_CAPEX_FL):
            m = rx.match(event)
            if m and get("value"):
                v, pub = get("value")
                return compare(v, "gt", float(m["x"])), pub, f"value gt {m['x']}"
        m = SUP_TF.match(event)
        if m:
            got = get(m["which"]) or (get("value") if m["which"] == "mid" else None)
            if got:
                v, pub = got
                return compare(v, m["op"], float(m["x"])), pub, f"{m['which']} {m['op']} {m['x']}"
        return None
    m = EV_THR.match(event)
    if m:
        got = get(quantity_alias(m["q"])) or get(m["q"])
        if got:
            v, pub = got
            return compare(v, m["op"], float(m["x"])), pub, f"{m['q']} {m['op']} {m['x']}"
    return None


def resolve_quantity_row(part: str, key: str, event: str, qty: dict):
    """(level, outcome value, published) for a quantile row with a logged quantity, else None."""
    if part == "supply":
        m = SUP_Q.match(event)
        if m:
            got = qty.get((key, "value")) or qty.get((key, "mid"))
            return (int(m["lvl"]) / 100, *got) if got else None
        return None
    m = EV_Q.match(event)
    if m and not EV_MOVE_Q.match(event):
        got = qty.get((key, m["q"])) or qty.get((key, quantity_alias(m["q"])))
        return (int(m["lvl"]) / 100, *got) if got else None
    return None


# ------------------------------------------------------------------ scores

def bin_scores(p: float, y: int) -> tuple[float, float]:
    if p is None or not np.isfinite(p):
        return np.nan, np.nan
    q = min(max(p, FLOOR), 1 - FLOOR)
    return float(math.log(q) if y else math.log(1 - q)), float((p - y) ** 2)


def pinball(qv: float, y: float, tau: float) -> float:
    if qv is None or not np.isfinite(qv):
        return np.nan
    return float((y - qv) * (tau - (1.0 if y < qv else 0.0)))


def asof(row) -> pd.Timestamp:
    try:
        return pd.Timestamp(row["asof_ny"])
    except Exception:
        return pd.NaT


def is_void(logged: pd.Timestamp, published: pd.Timestamp) -> bool:
    return pd.notna(logged) and pd.notna(published) and logged > published


def ny_date(t) -> str:
    """resolved_on of a row resolved from the outcome log (A11 D-T0(a)): the New York date of its publication time
    (blank when the log has none). Rows resolved from closes carry their exit_day."""
    if t is None or pd.isna(t):
        return ""
    t = pd.Timestamp(t)
    return f"{(t.tz_convert('America/New_York') if t.tzinfo is not None else t):%Y-%m-%d}"


def no_score(flags) -> bool:
    return "no_score" in str(flags)


def report_week(key: str, exit_day) -> str:
    """Events cluster: the ISO week of the report date in the key (NAME:YYYY-MM-DD), else of exit_day."""
    m = re.search(r":(\d{4}-\d{2}-\d{2})", str(key))
    d = pd.Timestamp(m.group(1)) if m else pd.Timestamp(exit_day)
    iso = d.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def close_on(by: dict, name: str, d: pd.Timestamp):
    b = by.get(name)
    if b is None or d not in b.index:
        return None
    v = float(b.loc[d, "close"])
    return v if np.isfinite(v) and v > 0 else None


def score_file(fn: Path, by: dict, qty: dict, evt: dict) -> tuple[list, list]:
    """(score records, coverage records) for the events and supply rows of one run file."""
    t = pd.read_csv(fn, low_memory=False)
    if t.empty or "section" not in t:
        return [], []
    sec = t["section"].astype(str)
    t = t[sec.str.startswith("events.") | sec.str.startswith("supply_")].copy()
    if t.empty:
        return [], []
    run = str(t["run"].iloc[0])
    recs, cov = [], []
    t["model"] = pd.to_numeric(t["model"], errors="coerce")
    t["market"] = pd.to_numeric(t["market"], errors="coerce")
    # A10: the challenger in `other` is scored beside the model where it holds a number (informational); rows without
    # one get no `other` fields, so a file without the column scores exactly as before
    t["other"] = pd.to_numeric(t["other"], errors="coerce") if "other" in t else np.nan
    for _, r in t.iterrows():
        section, key, event = str(r["section"]), str(r["key"]), str(r["event"])
        part = "supply" if section.startswith("supply_") else "events"
        if no_score(r.get("flags")) or not np.isfinite(r["model"]):
            continue
        logged = asof(r)
        base = {"run": run, "section": section, "part": part, "key": key, "event": event, "asof_ny": logged,
                "exit_day": r.get("exit_day"), "model": float(r["model"]),
                "market": float(r["market"]) if np.isfinite(r["market"]) else np.nan,
                "market_method": r.get("market_method")}
        oth = float(r["other"]) if np.isfinite(r["other"]) else None
        if oth is not None:
            base["other"] = oth
        if section == "events.move":
            m = RESOLVES_R.search(str(r.get("note")))
            if not m:
                continue
            ex, tb = pd.Timestamp(m.group(1)), pd.Timestamp(m.group(2))
            name = key.split(":")[0]
            c1, c0 = close_on(by, name, ex), close_on(by, name, tb)
            if c1 is None or c0 is None:
                continue
            R = c1 / c0 - 1
            published = ex + pd.Timedelta(hours=16)
            if is_void(logged, published):
                continue
            base.update(y=R, cluster=report_week(key, ex), published_ny=published, how="closes",
                        resolved_on=f"{ex:%Y-%m-%d}")
            mq = EV_MOVE_Q.match(event)
            if mq:
                tau = int(mq["lvl"]) / 100
                base.update(kind="quantile", level=tau, pl_model=pinball(base["model"], R, tau),
                            pl_market=pinball(base["market"], R, tau))
                if oth is not None:
                    base["pl_other"] = pinball(oth, R, tau)
                recs.append(base)
            elif event in ("E_absR", "straddle_move"):
                base.update(kind="mean", y=abs(R), se_model=(base["model"] - abs(R)) ** 2,
                            se_market=(base["market"] - abs(R)) ** 2 if np.isfinite(base["market"]) else np.nan)
                if oth is not None:
                    base["se_other"] = (oth - abs(R)) ** 2
                recs.append(base)
            continue
        unit = str(r.get("unit"))
        if unit == "prob":
            res = resolve_binary(part, key, event, qty, evt)
            if res is None:
                continue
            y, pub, how = res
            if is_void(logged, pub):
                continue
            lm, bm = bin_scores(base["model"], y)
            lk, bk = bin_scores(base["market"], y)
            base.update(kind="binary", y=y, published_ny=pub, how=how, ls_model=lm, br_model=bm, ls_market=lk,
                        br_market=bk, resolved_on=ny_date(pub))
            if oth is not None:
                base["ls_other"], base["br_other"] = bin_scores(oth, y)
        else:
            res = resolve_quantity_row(part, key, event, qty)
            if res is None:
                continue
            tau, v, pub = res
            if is_void(logged, pub):
                continue
            base.update(kind="quantile", level=tau, y=v, published_ny=pub, how="quantity",
                        pl_model=pinball(base["model"], v, tau), pl_market=pinball(base["market"], v, tau),
                        resolved_on=ny_date(pub))
            if oth is not None:
                base["pl_other"] = pinball(oth, v, tau)
        base["cluster"] = (report_week(key, r.get("exit_day")) if part == "events"
                           else f"{section}:{pd.Timestamp(pub).date() if pd.notna(pub) else r.get('exit_day')}")
        recs.append(base)
    # interval coverage per (run, key): the five quantile rows of one forecast
    q = pd.DataFrame([x for x in recs if x.get("kind") == "quantile"])
    if len(q):
        for (k, prefix), g in q.assign(prefix=q["event"].str.replace(r"q\d{2}$", "", regex=True)).groupby(["key", "prefix"]):
            lv = g.set_index("level")
            if not {0.05, 0.25, 0.75, 0.95} <= set(lv.index):
                continue
            y = float(lv["y"].iloc[0])
            rec = {"run": run, "part": g["part"].iloc[0], "section": g["section"].iloc[0], "key": k, "family": prefix,
                   "y": y, "cluster": g["cluster"].iloc[0]}
            cols = ("model", "market") + (("other",) if "other" in lv and lv["other"].notna().any() else ())
            for col in cols:
                lo5, hi95, lo25, hi75 = (lv.loc[x, col] for x in (0.05, 0.95, 0.25, 0.75))
                rec[f"in90_{col}"] = float(lo5 <= y <= hi95) if np.isfinite(lo5) and np.isfinite(hi95) else np.nan
                rec[f"in50_{col}"] = float(lo25 <= y <= hi75) if np.isfinite(lo25) and np.isfinite(hi75) else np.nan
            cov.append(rec)
    return recs, cov


# ------------------------------------------------------------------ summary

def cluster_t(diff: pd.Series, cluster: pd.Series) -> dict:
    """Mean over clusters of the within-cluster mean difference, with t over clusters and the leave-one-out minimum."""
    d = pd.DataFrame({"d": diff, "c": cluster}).dropna()
    if d.empty:
        return {"n_rows": 0, "n_clusters": 0}
    per = d.groupby("c")["d"].mean()
    k = len(per)
    out = {"n_rows": int(len(d)), "n_clusters": int(k), "mean": float(per.mean())}
    if k >= 2 and per.std(ddof=1) > 0:
        se = per.std(ddof=1) / math.sqrt(k)
        out.update(se=float(se), t=float(per.mean() / se))
        if k >= 3:
            infl = (per - per.mean()).abs().idxmax()
            rest = per.drop(infl)
            se2 = rest.std(ddof=1) / math.sqrt(len(rest)) if rest.std(ddof=1) > 0 else np.nan
            out.update(t_without_most_influential=float(rest.mean() / se2) if se2 and np.isfinite(se2) else np.nan,
                       most_influential=str(infl))
    out["a6_rule_informational"] = bool(k >= MIN_CLUSTERS and out.get("t", 0) >= T_MIN and out["mean"] > 0
                                        and out.get("t_without_most_influential", 0) >= T_MIN)
    return out


def summarize(recs: pd.DataFrame, cov: pd.DataFrame) -> dict:
    s = {}
    if recs.empty:
        return {"n_scored": 0}
    s["n_scored"] = int(len(recs))
    for (part, kind), g in recs.groupby(["part", "kind"]):
        k = f"{part}:{kind}"
        if kind == "binary":
            s[k] = {"n_rows": int(len(g)), "n_outcomes": int(g[["key", "event"]].drop_duplicates().shape[0]),
                    "event_rate": float(g["y"].mean()),
                    "logscore_model": float(g["ls_model"].mean()),
                    "brier_model": float(g["br_model"].mean()),
                    "with_market": int(g["ls_market"].notna().sum()),
                    "model_minus_market_logscore": cluster_t(g["ls_model"] - g["ls_market"], g["cluster"]),
                    "model_minus_market_brier": cluster_t(g["br_market"] - g["br_model"], g["cluster"])}
            if "ls_other" in g and g["ls_other"].notna().any():          # A10 challenger, informational
                s[k].update(with_other=int(g["ls_other"].notna().sum()),
                            model_minus_other_logscore=cluster_t(g["ls_model"] - g["ls_other"], g["cluster"]),
                            model_minus_other_brier=cluster_t(g["br_other"] - g["br_model"], g["cluster"]))
        elif kind == "quantile":
            s[k] = {"n_rows": int(len(g)), "n_outcomes": int(g["key"].nunique()),
                    "pinball_model": float(g["pl_model"].mean()),
                    "with_market": int(g["pl_market"].notna().sum()),
                    "model_minus_market_pinball": cluster_t(g["pl_market"] - g["pl_model"], g["cluster"])}
            if "pl_other" in g and g["pl_other"].notna().any():          # A10 challenger, informational
                s[k].update(with_other=int(g["pl_other"].notna().sum()),
                            model_minus_other_pinball=cluster_t(g["pl_other"] - g["pl_model"], g["cluster"]))
        else:
            s[k] = {"n_rows": int(len(g)), "n_outcomes": int(g["key"].nunique()),
                    "sqerr_model": float(g["se_model"].mean()),
                    "with_market": int(g["se_market"].notna().sum()),
                    "model_minus_market_sqerr": cluster_t(g["se_market"] - g["se_model"], g["cluster"])}
            if "se_other" in g and g["se_other"].notna().any():          # A10 challenger, informational
                s[k].update(with_other=int(g["se_other"].notna().sum()),
                            model_minus_other_sqerr=cluster_t(g["se_other"] - g["se_model"], g["cluster"]))
    if len(cov):
        for part, g in cov.groupby("part"):
            s[f"{part}:coverage"] = {c: (float(g[c].mean()) if g[c].notna().any() else None)
                                     for c in ("in90_model", "in50_model", "in90_market", "in50_market")} | {
                                     "n_forecasts": int(len(g)), "n_with_market": int(g["in90_market"].notna().sum())}
            if "in90_other" in g and g["in90_other"].notna().any():      # A10 challenger, informational
                s[f"{part}:coverage"].update({c: (float(g[c].mean()) if g[c].notna().any() else None)
                                              for c in ("in90_other", "in50_other")},
                                             n_with_other=int(g["in90_other"].notna().sum()))
    return s


def run_files() -> list:
    return sorted(f for f in RUNS.glob("2*_*.csv") if RUN_FILE.match(f.name))


def score_all(files: list, bars: pd.DataFrame, outcomes: Path = OUTCOMES) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    qty, evt = load_outcomes(outcomes)
    by = {n: g.set_index("date").sort_index() for n, g in bars.groupby("ticker")} if len(bars) else {}
    recs, cov = [], []
    for fn in files:
        r, c = score_file(Path(fn), by, qty, evt)
        recs += r
        cov += c
    R, C = pd.DataFrame(recs), pd.DataFrame(cov)
    return R, C, summarize(R, C)


def write(R: pd.DataFrame, C: pd.DataFrame, summ: dict, as_of: str) -> None:
    SCORES.mkdir(parents=True, exist_ok=True)
    if len(R):
        R.to_csv(SCORES / "rows_events_supply.csv", index=False, float_format="%.6g")
    if len(C):
        C.to_csv(SCORES / "coverage_events_supply.csv", index=False, float_format="%.6g")
    json.dump({"as_of": as_of, **summ}, open(SCORES / "summary_events_supply.json", "w"), indent=1, default=str)


def needed_item(part: str, section: str, key: str, event: str, unit: str) -> str:
    """What the outcome log needs for this row: 'quantity:<name>' or 'event:<name>'."""
    if section == "events.move":
        return "closes"
    if unit != "prob":
        m = SUP_Q.match(event) if part == "supply" else EV_Q.match(event)
        if m:
            return "quantity:value" if part == "supply" else f"quantity:{m['q']}"
        return ""
    if part == "supply":
        if SUP_THR.match(event) or SUP_CAPEX.match(event) or SUP_CAPEX_FL.match(event):
            return "quantity:value"
        if SUP_YOY.match(event):
            return "quantity:yoy"
        m = SUP_TF.match(event)
        if m:
            return f"quantity:{m['which']}"
        return f"event:{event}"
    m = EV_THR.match(event)
    return f"quantity:{quantity_alias(m['q'])}" if m else f"event:{event}"


def due(files: list, today: pd.Timestamp, outcomes: Path = OUTCOMES) -> pd.DataFrame:
    """Scored rows whose exit_day has passed and whose outcome is not in the log, one line per needed item, with the
    row's resolution text: the list a daily check works through when recording outcomes."""
    qty, evt = load_outcomes(outcomes)
    items = {}
    for fn in files:
        t = pd.read_csv(fn, low_memory=False)
        if t.empty or "section" not in t:
            continue
        sec = t["section"].astype(str)
        t = t[(sec.str.startswith("events.") & (sec != "events.move")) | sec.str.startswith("supply_")]
        for _, r in t.iterrows():
            if no_score(r.get("flags")) or not np.isfinite(pd.to_numeric(r["model"], errors="coerce")):
                continue
            ex = pd.to_datetime(r.get("exit_day"), errors="coerce")
            if pd.isna(ex) or ex > today:
                continue
            part = "supply" if str(r["section"]).startswith("supply_") else "events"
            need = needed_item(part, str(r["section"]), str(r["key"]), str(r["event"]), str(r.get("unit")))
            if not need:
                continue
            kind, name = need.split(":", 1)
            have = (str(r["key"]), name) in (qty if kind == "quantity" else evt)
            if name == "mid" and not have:
                have = (str(r["key"]), "value") in qty
            if have:
                continue
            k = (part, str(r["key"]), need)
            if k not in items:
                note = str(r.get("note"))
                i = note.find("resolves:")
                items[k] = {"part": part, "key": str(r["key"]), "needed": need, "exit_day": f"{ex:%Y-%m-%d}",
                            "exit_est": "exit_est" in str(r.get("flags")),
                            "resolution": (note[i:] if i >= 0 else note)[:300], "rows": 0}
            items[k]["rows"] += 1
    return pd.DataFrame(list(items.values()))


def main(argv=None):
    import argparse
    from .scoreedge import latest_bars
    ap = argparse.ArgumentParser()
    ap.add_argument("--due", action="store_true", help="list the outcomes the log still needs (exit day passed)")
    a = ap.parse_args(argv)
    bars = latest_bars(None)
    if a.due:
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        d = due(run_files(), today)
        print("nothing due" if d.empty else d.to_string(index=False, max_colwidth=120))
        return
    R, C, summ = score_all(run_files(), bars)
    write(R, C, summ, str(bars["date"].max().date()))
    print(json.dumps(summ, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
