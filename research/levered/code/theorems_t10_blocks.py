"""T10 block series for DSR/PBO (section 10; events: block sums of log(1 + f R) over trades exiting in the block, f = 1
for T10, which is already sized), for the K1 and 'any' combinations; plus a check that X7 re-entries fall on the
pre-registered re-entry calendar. Usage: python -I -B theorems_t10_blocks.py <data_dir> <levered_root>"""
import os, sys, glob, json
import numpy as np, pandas as pd
data_dir, root = sys.argv[1:3]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(root, "code"))
import engine as E
panel = E.load_panel(data_dir, end=E.DEV_END)
bl = E.blocks(panel.cal, "DEV")
rows = []
for f in sorted(glob.glob(os.path.join(root, "results/dev/T10/exits/*/trades.parquet"))):
    cid = os.path.basename(os.path.dirname(f))
    if not (cid.endswith("-K1") or cid.endswith("-any")):
        continue
    tr = pd.read_parquet(f)
    ex_i = tr["exit_i"].astype(int)          # the last session either sized leg is sold
    b = E.block_of(ex_i.to_numpy(), bl)
    s = pd.Series(np.log1p(tr["R"].to_numpy())).groupby(b).sum().reindex(bl["block"], fill_value=0.0)
    for blk, v in s.items():
        rows.append({"combination": cid, "block": int(blk), "full": bool(bl.loc[bl["block"] == blk, "full"].iloc[0]),
                     "sum_log_1pR": float(v)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(root, "results/dev/T10/block_series_K1_any.csv"), index=False)
print("T10 block series rows", len(out), "combinations", out["combination"].nunique())
# X7 re-entry calendar check
i_open = int(bl.loc[bl["block"] == 15, "s"].iloc[0]) - 1
bad = {}
for d in sorted(glob.glob(os.path.join(root, "results/dev/exits_theorems/x7/*/daily.parquet"))):
    cid = os.path.basename(os.path.dirname(d))
    x = pd.read_parquet(d, columns=["i", "ticker", "run", "state"]).sort_values(["ticker", "run", "i"])
    prev = x.groupby(["ticker", "run"])["state"].shift(1)
    re = x[(prev == "out") & (x["state"] == "in")]
    if cid.startswith("T04"):
        ok = re["i"].isin(set(int(s) - 1 for s in bl["s"]))
    else:
        ok = (re["i"] - i_open) % 5 == 0
    bad[cid] = int((~ok).sum())
print("X7 re-entries off the calendar:", json.dumps(bad))
