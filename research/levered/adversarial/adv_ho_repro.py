"""POST-HOC (adversary): set up the HOLDOUT context as the runner did (no read-log append), re-simulate the base M03
and the finalist M03-X7dd25-K1 from results/holdout/M03/targets.parquet and check they equal the runner's files.
Also times one simulation. Output: adversarial/adv_ho_repro.json
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_repro.py"""
import os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adv_ho_common as A

t0 = time.time()
c, T, D, bench = A.setup("adv_ho_repro.py")
t1 = time.time()
res, base, fin = A.check_reproduction(c, T, D, bench)
t2 = time.time()
out = {"label": A.LABEL, "setup_secs": round(t1 - t0, 1), "reproduce_secs": round(t2 - t1, 1), "reproduction": res,
       "names_with_runs": len(c.runs), "base": A.summ(c, base, bench["stock"], "M03 base (re-simulated)"),
       "finalist": A.summ(c, fin, bench["stock"], "M03-X7dd25-K1 (re-simulated)"),
       "read_log_sha256_unchanged": A.assert_read_log_unchanged()}
A.jdump(out, os.path.join(A.ADV, "adv_ho_repro.json"))
print({k: out[k] for k in ("setup_secs", "reproduce_secs", "reproduction", "names_with_runs")})
print({k: out["base"][k] for k in ("excess_annual", "t", "mean_exposure")}, {k: out["finalist"][k] for k in ("excess_annual", "t", "mean_exposure")})
