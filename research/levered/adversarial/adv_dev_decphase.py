"""Adversary, DEV ONLY (no HOLDOUT price is read): the decision-calendar phase test of adversarial/adv_ho_decphase.py
run on DEV, for context. Every M03 decision after the opening close is moved by s sessions (s = -10..+10), the
model's own point-in-time target of that session is used (results/variants/M03/targets.parquet holds a target for
every DEV session), and the X7 re-entry calendar moves with the decisions. Same runs (ml_x7 coverage step), band 0.10,
costs and fills; s = 0 must reproduce results/dev/M03 and results/dev/exits_ml/x7/M03-X7dd25-K1 exactly.
Output: adversarial/adv_dev_decphase.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_dev_decphase.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E, U = A.E, A.U
import ml_x7 as X

c = U.setup(A.DATA, A.PAIRS, A.FEAR)
assert c.cal[-1] <= E.DEV_END
T, D = X.load_targets(c, "M03")
c.runs = {t: r for t, r in c.runs.items() if np.isfinite(T[:, c.names.index(t)]).any()}
st = E.constant_paths(c.panel, c.pairs, c.runs, c.fmap, 1.0)
dec = np.flatnonzero(D)
res = {"label": "DEV ONLY (no HOLDOUT read); adversary context", "decision_closes": [str(c.cal[i].date()) for i in dec],
       "D_equals_monthly": bool((D == c.monthly).all()), "rows": []}


def one(s):
    Ds = np.zeros_like(D)
    Ds[dec[0]] = True
    for r in dec[1:]:
        q = r + s
        if dec[0] < q < c.n:
            Ds[q] = True
    bd = A.sim(c, T, Ds)
    fd = A.sim(c, T, Ds, x7=True, reentry=Ds)
    b = A.summ(c, bd, st, f"base s={s:+d}")
    f = A.summ(c, fd, st, f"finalist s={s:+d}")
    ex = np.asarray(f["block_D"]) - np.asarray(b["block_D"])
    return {"s": s, "base_excess": b["excess_annual"], "base_t": b["t"], "fin_excess": f["excess_annual"],
            "fin_t": f["t"], "exit_annual": float(ex.mean() * A.KB), "exit_t": A.tstat(ex),
            "blocks": len(b["block_D"])}, bd, fd


for s in [0] + [x for x in range(-10, 11) if x != 0]:
    r, bd, fd = one(s)
    if s == 0:
        for name, df, path in (("base", bd, os.path.join(A.W, "results", "dev", "M03", "daily_returns.parquet")),
                               ("finalist", fd, os.path.join(A.W, "results", "dev", "exits_ml", "x7", A.FIN, "daily_returns.parquet"))):
            ref = pd.read_parquet(path)
            m = df.merge(ref, on=["i", "ticker", "run"], suffixes=("", "_r"))
            assert len(m) == len(ref) == len(df) and np.max(np.abs(m["lr"] - m["lr_r"])) == 0.0, name
        r["reproduces_dev_files"] = True
    res["rows"].append(r)
    print(f"s={s:+3d} base {r['base_excess']:+.4f} (t {r['base_t']:+.2f})  finalist {r['fin_excess']:+.4f} "
          f"(t {r['fin_t']:+.2f})  exit {r['exit_annual']:+.4f} (t {r['exit_t']:+.2f})", flush=True)
rr = [r for r in res["rows"] if r["s"] != 0]
r0 = res["rows"][0]
for k in ("base_excess", "fin_excess", "exit_annual"):
    x = np.array([r[k] for r in rr])
    res[f"summary_{k}"] = {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max()),
                           "mean": float(x.mean()), "n_shifts": len(x),
                           "n_at_or_above_as_run": int((x >= r0[k] - 1e-12).sum())}
A.jdump(res, os.path.join(A.ADV, "adv_dev_decphase.json"))
for k in res:
    if k.startswith("summary_"):
        print(k, res[k])
