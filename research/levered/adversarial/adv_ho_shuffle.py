"""POST-HOC (adversary) item 1b: the same exposure path shuffled, on HOLDOUT. Not a test; nothing selected; no rule.

The base's decision-close targets (the only targets the monthly policy and the monthly X7 re-entry read) are permuted:
  xs    across the live names within each decision close (keeps each month's exposure distribution, hence the
        aggregate exposure path; destroys which name got which exposure)
  time  across the live decision closes within each name (keeps each name's exposure distribution; destroys timing)
  both  across all live (decision close, name) cells (keeps only the pooled distribution)
Each draw is simulated as the base (no breaker) and as the finalist (X7 dd 0.25 K1, monthly re-entry) with the same
mechanics (engine.run_paths). 'Live' = the target is read: a run of the name covers the block after the close.
Draws use numpy default_rng(engine.SEED + offset). Output: adversarial/adv_ho_shuffle_<mode>.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_shuffle.py MODE N"""
import os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E = A.E

mode, ndraw = sys.argv[1], int(sys.argv[2])
assert mode in ("xs", "time", "both")
c, T, D, bench = A.setup(f"adv_ho_shuffle.py {mode} {ndraw}")
st = bench["stock"]
jm = {t: j for j, t in enumerate(c.names)}
n, k = T.shape
dec = np.flatnonzero(D)
LIVE = np.zeros((n, k), bool)
for t, rl in c.runs.items():
    for (i0, i1) in rl:
        for r in dec:
            if i0 <= r < i1:
                LIVE[r, jm[t]] = True
LIVE &= np.isfinite(T)
base_ref = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin_ref = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
act = {"base": A.summ(c, base_ref, st, "base as read", extra=False),
       "finalist": A.summ(c, fin_ref, st, "finalist as read", extra=False)}
rng = np.random.default_rng(E.SEED + {"xs": 1, "time": 2, "both": 3}[mode])


def draw():
    X = T.copy()
    if mode == "xs":
        for r in dec:
            idx = np.flatnonzero(LIVE[r])
            X[r, idx] = T[r, rng.permutation(idx)]
    elif mode == "time":
        for j in range(k):
            rows = np.flatnonzero(LIVE[:, j])
            if len(rows) > 1:
                X[rows, j] = T[rng.permutation(rows), j]
    else:
        rr, jj = np.nonzero(LIVE)
        p = rng.permutation(len(rr))
        X[rr, jj] = T[rr[p], jj[p]]
    return X


res = {"label": A.LABEL, "mode": mode, "n_draws": ndraw, "actual": act, "draws": []}
t0 = time.time()
out = os.path.join(A.ADV, f"adv_ho_shuffle_{mode}.json")
for d in range(ndraw):
    X = draw()
    b = A.summ(c, A.sim(c, X, D), st, extra=False)
    f = A.summ(c, A.sim(c, X, D, x7=True), st, extra=False)
    res["draws"].append({"base": [b["excess_annual"], b["t"], b["calm"], b["volatile"]],
                         "finalist": [f["excess_annual"], f["t"], f["calm"], f["volatile"]]})
    if (d + 1) % 10 == 0 or d + 1 == ndraw:
        for who in ("base", "finalist"):
            x = np.array([r[who][0] for r in res["draws"]])
            res[f"summary_{who}"] = {"n": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
                                     "p05": float(np.quantile(x, 0.05)), "p50": float(np.quantile(x, 0.5)),
                                     "p95": float(np.quantile(x, 0.95)),
                                     "share_draws_ge_actual": float((x >= act[who]["excess_annual"]).mean()),
                                     "actual": act[who]["excess_annual"]}
        res["secs"] = round(time.time() - t0, 1)
        A.jdump(res, out)
        print(d + 1, {w: {kk: round(v, 4) for kk, v in res[f'summary_{w}'].items() if isinstance(v, float)} for w in ("base", "finalist")},
              f"{time.time() - t0:.0f}s", flush=True)
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, out)
