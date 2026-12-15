"""Holm across the 11 tier-1 one-sided p-values, labels per PREREG section 0, plus the reported-only
companions (Bonferroni, Benjamini-Hochberg, HLZ t>=3, expected max |z| of N noise tests).
python -I holm.py  -> results/tier1/holm.json"""
import json
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import common as C  # noqa: E402

IDS = [f"P{i}" for i in range(1, 12)]
SIGN = {"P1": -1, "P2": 1, "P3": 1, "P4": -1, "P5": 1, "P6": 1, "P7": 1, "P8": -1, "P9": 1, "P10": 1, "P11": -1}
rows = {}
for k in IDS:
    f = C.ST / "results" / "tier1" / f"{k}.json"
    if not f.exists():
        rows[k] = None
        continue
    d = json.loads(f.read_text())
    if k in ("P10", "P11"):
        t = d["t_nw"] if k == "P10" else d["t_alpha"]
        est = d["mean"] if k == "P10" else d["alpha"]
        n_ep = d["n_names"]              # calendar-time tests: one IPO name = one episode (each is a separate listing)
        p = d["p_one"]
    else:
        t, est, n_ep, p = d["t"], d["mean"], d["n_episodes"], d["p_one"]
    rows[k] = {"estimate": est, "t": t, "p_one": p, "n_episodes": n_ep, "sign_ok": bool(np.sign(est) == SIGN[k])}

have = [k for k in IDS if rows[k] is not None]
m = len(IDS)                             # the family is 11 even if a test is missing (conservative)
ps = np.array([rows[k]["p_one"] for k in have])
order = np.argsort(ps)
adj = np.empty(len(ps))
run = 0.0
for rank, j in enumerate(order):
    run = max(run, min(1.0, (m - rank) * ps[j]))
    adj[j] = run
bh = np.empty(len(ps))
prev = 1.0
for rank in range(len(ps) - 1, -1, -1):
    j = order[rank]
    prev = min(prev, ps[j] * m / (rank + 1))
    bh[j] = prev
for k, a, b in zip(have, adj, bh):
    r = rows[k]
    r["p_holm"] = float(a)
    r["p_bonferroni"] = float(min(1.0, r["p_one"] * m))
    r["p_bh"] = float(b)
    r["hlz_t3"] = bool(abs(r["t"]) >= 3 and r["sign_ok"])
    ep_ok = r["n_episodes"] >= 12
    if r["sign_ok"] and ep_ok and a <= 0.0228:
        r["label"] = "tested"
    elif r["sign_ok"]:
        r["label"] = "promising"
    else:
        r["label"] = "failed"
# expected max |z| of N independent noise tests (Monte Carlo, fixed seed)
rng = np.random.default_rng(0)
emax = float(np.abs(rng.standard_normal((200000, m))).max(axis=1).mean())
out = {"family_size": m, "missing": [k for k in IDS if rows[k] is None], "rows": rows,
       "expected_max_abs_z_of_family": emax, "bonferroni_two_sided_t_bar": float(stats.norm.isf(0.05 / (2 * m)))}
(C.ST / "results" / "tier1" / "holm.json").write_text(json.dumps(out, indent=1))
for k in IDS:
    r = rows[k]
    if r is None:
        print(k, "missing")
    else:
        print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items()})
print("E[max|z|] of", m, "noise tests:", round(emax, 2), "| Bonferroni t bar:", round(out["bonferroni_two_sided_t_bar"], 2))
