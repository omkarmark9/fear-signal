"""Prospective rule for the Ornn drift choice raised by PS-6 (T1b, RULE.md section 8). Nothing is chosen now: Ornn's
history starts 2026-09-11, so no selection on outcomes through 2025 is possible. Production (DF) stays until this rule
decides on post-A11 prints.

Variants, all else equal (same seed, the same (q, w, phi) fit, the same 1.20 widening, the same AR state):
    DF  production: 0.5 x the trailing 60-day slope ending at the FIT_END in force at the run
    DL  0.5 x the trailing 60-day slope ending at the last reading dated before the origin
    D0  zero drift
Logging: every record run after A11's commit adds the flag `drift_q=DF:q05/q25/q50/q75/q95;DL:...;D0:...` to each Ornn
GPU-month row (monthly-average draws, US$/GPU-hr), next to A10's `drift_sens` ladder flags.
Dependency on A10 (as the review describes it): build_gpu already runs the D0 and DL simulations with the same seed
for `drift_sens`. `drift_q_flag` only needs those monthly-average draws. Nothing else of A10 is used.

Score: the five-level pinball loss of log(monthly average) against the log quantiles, divided by DF's log 90% width
at that run. It is averaged over the record runs whose origin lies in the month or in the 21 days before it, then
per GPU-month. Clusters are resolution months. Reads: the first once 6 complete resolution months (first day after
the A11 commit) exist, the final at 12. A variant replaces DF only if its gain is > 0 with t >= 2.0 (first) or
t >= 2.5 (final) by month clusters, its gain is > 0 in each half of the months, and its 90% coverage is not further
from 0.90 than DF's. If both pass, the larger gain wins. Otherwise DF stays.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

VARIANTS = ("DF", "DL", "D0")
QS = (0.05, 0.25, 0.50, 0.75, 0.95)
LEAD_DAYS = 21
READS = {"first": (6, 2.0), "final": (12, 2.5)}


def drift_q_flag(draws_by_variant: dict) -> str:
    """'drift_q=DF:a/b/c/d/e;DL:...;D0:...' from monthly-average draws per variant (4 decimals)."""
    parts = []
    for v in VARIANTS:
        if v in draws_by_variant:
            d = np.asarray(draws_by_variant[v], float)
            q = np.quantile(d[np.isfinite(d)], QS)
            parts.append(f"{v}:" + "/".join(f"{x:.4f}" for x in q))
    return "drift_q=" + ";".join(parts)


def parse_drift_q(flags: str) -> dict | None:
    """{variant: five quantiles} from a row's flags string, or None when no drift_q flag is present. The flag's value
    separates its variants with ';', the flags separator (the format T1b's RULE.md section 8 fixed), so a reader
    splitting a row's flags on ';' sees DL:... and D0:... as tokens of their own: read the flag with this function."""
    s = str(flags)
    i = s.find("drift_q=")
    if i < 0:
        return None
    out = {}
    for tok in s[i + len("drift_q="):].split(";"):
        m = re.fullmatch(r"(DF|DL|D0):([-\d.e]+(?:/[-\d.e]+){4})", tok)
        if not m:
            break
        out[m.group(1)] = np.array([float(x) for x in m.group(2).split("/")])
    return out or None


def eligible(origin, month: str) -> bool:
    """A run counts for a GPU-month when its origin lies in the month or in the LEAD_DAYS before the month starts."""
    p = pd.Period(month, freq="M")
    o = pd.Timestamp(origin)
    return (p.start_time - pd.Timedelta(days=LEAD_DAYS)) <= o <= p.end_time


def _pinball(q, y) -> float:
    return float(np.mean([(y - qq) * (t - (y < qq)) for qq, t in zip(q, QS)]))


def score_gpu_months(rows: pd.DataFrame, outcomes: dict) -> pd.DataFrame:
    """rows: columns gpu, month ('YYYY-MM'), origin, flags (one row per run and GPU-month; duplicates are dropped).
    outcomes: {(gpu, month): finalized monthly average}. Returns one row per GPU-month with the mean normalized
    pinball s_<v>, coverage c90_<v> and the number of runs."""
    recs = []
    for r in rows.drop_duplicates(subset=["gpu", "month", "origin"]).itertuples():
        y = outcomes.get((r.gpu, r.month))
        qd = parse_drift_q(r.flags)
        if y is None or not np.isfinite(y) or y <= 0 or qd is None or not all(v in qd for v in VARIANTS):
            continue
        if not eligible(r.origin, r.month):
            continue
        ly = np.log(y)
        w = np.log(qd["DF"][4]) - np.log(qd["DF"][0])
        if not np.isfinite(w) or w <= 0:
            continue
        rec = dict(gpu=r.gpu, month=r.month, origin=pd.Timestamp(r.origin))
        for v in VARIANTS:
            lq = np.log(qd[v])
            rec[f"s_{v}"] = _pinball(lq, ly) / w
            rec[f"c90_{v}"] = float(lq[0] <= ly <= lq[4])
        recs.append(rec)
    if not recs:
        return pd.DataFrame(columns=["gpu", "month", "n_runs"] + [f"{a}_{v}" for v in VARIANTS for a in ("s", "c90")])
    d = pd.DataFrame(recs)
    agg = d.groupby(["gpu", "month"]).agg(**{f"{a}_{v}": (f"{a}_{v}", "mean") for v in VARIANTS for a in ("s", "c90")},
                                          n_runs=("origin", "size")).reset_index()
    return agg


def _cluster_t(d, groups):
    d = np.asarray(d, float)
    g = pd.Series(d - d.mean()).groupby(np.asarray(groups)).sum().to_numpy()
    n, G = len(d), len(g)
    if G < 2:
        return float(d.mean()), float("nan"), float("nan"), G
    se = float(np.sqrt(G / (G - 1) * np.sum(g ** 2)) / n)
    return float(d.mean()), se, (float(d.mean() / se) if se > 0 else float("nan")), G


def decide(gm: pd.DataFrame, a11_commit, read: str = "first") -> dict:
    """Apply the rule to GPU-month scores (score_gpu_months). Only months whose first day is after the A11 commit
    count. Returns the verdict ('keep_DF', 'switch_DL', 'switch_D0' or 'insufficient') and the evidence."""
    need, tmin = READS[read]
    g = gm[[pd.Period(m, freq="M").start_time > pd.Timestamp(a11_commit) for m in gm["month"]]].copy()
    months = sorted(g["month"].unique())
    out = {"read": read, "months": months, "n_months": len(months), "n_gpu_months": int(len(g)), "need": need,
           "t_min": tmin}
    if len(months) < need:
        out["verdict"] = "insufficient"
        return out
    half = set(months[: len(months) // 2])
    cov_df = float(g["c90_DF"].mean())
    passing = {}
    for v in ("DL", "D0"):
        gain = g["s_DF"] - g[f"s_{v}"]
        m, se, t, G = _cluster_t(gain, g["month"])
        h1 = float(gain[g["month"].isin(half)].mean())
        h2 = float(gain[~g["month"].isin(half)].mean())
        cov = float(g[f"c90_{v}"].mean())
        ok = bool(m > 0 and t >= tmin and h1 > 0 and h2 > 0 and abs(cov - 0.9) <= abs(cov_df - 0.9))
        out[v] = dict(gain=m, se=se, t=t, clusters=G, gain_half1=h1, gain_half2=h2, cov90=cov, cov90_DF=cov_df,
                      passes=ok)
        if ok:
            passing[v] = m
    out["verdict"] = ("switch_" + max(passing, key=passing.get)) if passing else "keep_DF"
    return out


# ------------------------------------------------------------------ scorer side (A11 merge; reads the logged run files)

A11_DATE = "2026-12-11"       # Amendment A11's date: only resolution months whose first day is after it count (2027-01 on)
ORNN_KEY = re.compile(r"^ornn_avg_(?P<gpu>[a-z0-9]+)_(?P<month>\d{4}-\d{2})$")


def logged_rows(files) -> pd.DataFrame:
    """One row per (run, Ornn GPU-month) from the logged run files: the 'point' distribution row of each
    supply_gpu key ornn_avg_<gpu>_<YYYY-MM> that carries a drift_q flag (columns key, gpu, month, origin, flags)."""
    out = []
    for fn in files:
        try:
            t = pd.read_csv(fn, low_memory=False, dtype={"flags": str, "key": str, "event": str, "section": str})
        except Exception:
            continue
        if not {"section", "key", "event", "origin", "flags"} <= set(t.columns):
            continue
        t = t[(t["section"] == "supply_gpu") & (t["event"] == "point") & t["flags"].fillna("").str.contains("drift_q=")]
        for r in t.itertuples():
            m = ORNN_KEY.match(str(r.key))
            if m:
                out.append(dict(key=r.key, gpu=m["gpu"].upper(), month=m["month"], origin=pd.Timestamp(r.origin),
                                flags=r.flags))
    return pd.DataFrame(out, columns=["key", "gpu", "month", "origin", "flags"])


def score_logged(files, qty: dict, a11_date: str = A11_DATE) -> dict:
    """The prospective read from logged runs: qty = scorex.load_outcomes()[0] ({(key, 'value'): (value, published)},
    the finalized Ornn monthly average under the GPU-month key). Returns the per-GPU-month scores and both reads."""
    rows = logged_rows(files)
    outc = {}
    for r in rows.drop_duplicates("key").itertuples():
        got = qty.get((r.key, "value"))
        if got is not None and np.isfinite(got[0]):
            outc[(r.gpu, r.month)] = float(got[0])
    gm = score_gpu_months(rows, outc) if len(rows) else score_gpu_months(
        pd.DataFrame(columns=["gpu", "month", "origin", "flags"]), {})
    return {"a11_date": a11_date, "n_logged_rows": int(len(rows)), "n_resolved_gpu_months": int(len(gm)),
            "gpu_months": gm.assign(month=gm["month"].astype(str)).to_dict(orient="records") if len(gm) else [],
            "first_read": decide(gm, a11_date, "first") if len(gm) else {"read": "first", "verdict": "insufficient",
                                                                          "n_months": 0, "need": READS["first"][0]},
            "final_read": decide(gm, a11_date, "final") if len(gm) else {"read": "final", "verdict": "insufficient",
                                                                          "n_months": 0, "need": READS["final"][0]}}


def main(argv=None) -> int:
    """python -m research.edge.ornn_drift_prospective --score: reads outputs/edge/runs/*.csv and outputs/edge/outcomes.csv
    and writes outputs/edge/scores/ornn_drift_prospective.json (nothing is decided before 6 resolved months)."""
    import argparse
    import json
    from pathlib import Path

    from . import scorex
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.score:
        ap.print_help()
        return 0
    qty, _ = scorex.load_outcomes()
    res = score_logged(scorex.run_files(), qty)
    out = Path(a.out) if a.out else scorex.ROOT / "outputs" / "edge" / "scores" / "ornn_drift_prospective.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out}: {res['n_logged_rows']} logged rows, {res['n_resolved_gpu_months']} resolved GPU-months, "
          f"first read {res['first_read']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
