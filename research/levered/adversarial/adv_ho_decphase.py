"""POST-HOC (adversary) item 3/4 addendum: does the HOLDOUT excess depend on which sessions were the monthly decision
closes? Not a test; nothing selected; no rule.

targets.parquet holds the model's point-in-time target at EVERY HOLDOUT session (walk-forward forests refit at the 17
refit closes, applied to each session's features); the strategy trades only at the 17 decision closes (= refit
closes). Here every decision after the opening close is moved by s sessions (s = -10..+10, s != 0; the opening close
and each run's opening trade stay as run), the target used at a moved decision is the model's own target of that
session, and the X7 re-entry calendar moves with the decisions (re-entry stays "at the next scheduled rebalance").
Same runs, band 0.10, costs and fills (engine.run_paths via ml_common.run_policy). This extends the DEV adversary's
re-entry phase test (adversarial/adv_x7phase.py) to the decision calendar of the base itself.
Output: adversarial/adv_ho_decphase.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_decphase.py"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import adv_ho_common as A
E, U = A.E, A.U

c, T, D, bench = A.setup("adv_ho_decphase.py")
st = bench["stock"]
dec = np.flatnonzero(D)
assert dec[0] == c.i_open and (D == c.monthly).all()
res = {"label": A.LABEL, "what": "decision-calendar phase of the base M03 and the finalist (report only)",
       "decision_closes": [str(c.cal[i].date()) for i in dec], "rows": []}


def one(s):
    Ds = np.zeros_like(D)
    Ds[dec[0]] = True
    for r in dec[1:]:
        q = r + s
        if c.i_open < q < c.n:
            Ds[q] = True
    b = A.summ(c, A.sim(c, T, Ds), st, f"base s={s:+d}")
    f = A.summ(c, A.sim(c, T, Ds, x7=True, reentry=Ds), st, f"finalist s={s:+d}")
    ex = np.asarray(f["block_D"]) - np.asarray(b["block_D"])
    return {"s": s, "n_decisions": int(Ds.sum()), "base_excess": b["excess_annual"], "base_t": b["t"],
            "fin_excess": f["excess_annual"], "fin_t": f["t"], "fin_p": f["p_one_sided"],
            "exit_annual": float(ex.mean() * A.KB), "exit_t": A.tstat(ex),
            "base_mean_e": b["mean_exposure"], "fin_mean_e": f["mean_exposure"], "fin_share_out": f["share_out"],
            "base_block_D": b["block_D"], "fin_block_D": f["block_D"]}


for s in [0] + [x for x in range(-10, 11) if x != 0]:
    r = one(s)
    res["rows"].append(r)
    print(f"s={s:+3d} base {r['base_excess']:+.4f} (t {r['base_t']:+.2f})  finalist {r['fin_excess']:+.4f} "
          f"(t {r['fin_t']:+.2f})  exit {r['exit_annual']:+.4f} (t {r['exit_t']:+.2f})", flush=True)
rr = [r for r in res["rows"] if r["s"] != 0]
r0 = res["rows"][0]
assert abs(r0["base_excess"] - 0.19789891457265726) < 1e-12 and abs(r0["fin_excess"] - 0.13914388126646057) < 1e-12
for k in ("base_excess", "fin_excess", "exit_annual", "base_t", "fin_t"):
    x = np.array([r[k] for r in rr])
    res[f"summary_{k}"] = {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max()),
                           "mean": float(x.mean()), "n_shifts": len(x),
                           "n_at_or_above_as_run": int((x >= r0[k] - 1e-12).sum())}
res["n_shifts_fin_excess_le_0"] = int(sum(r["fin_excess"] <= 0 for r in rr))
res["n_shifts_exit_gt_0"] = int(sum(r["exit_annual"] > 0 for r in rr))
A.assert_read_log_unchanged()
res["read_log_sha256_at_start_and_end"] = A.READ_LOG_SHA0
A.jdump(res, os.path.join(A.ADV, "adv_ho_decphase.json"))
for k in res:
    if k.startswith("summary_") or k.startswith("n_shifts"):
        print(k, res[k])
