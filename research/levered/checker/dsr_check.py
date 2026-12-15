"""Independent checker: SR0 and DSR arithmetic (Bailey and Lopez de Prado 2014) for the two finalists, own formula.
M03-X7dd25-K1: my own DEV block-excess series (m03_check.json, from part 1). T10-mix-X2_a10b10-K1: DEV block sums of
log(1+R) (f = 1, G_own) over trades exiting in each of the 41 full DEV blocks, from the DEV trade file (R values
re-derived exactly by part 1, t10_check.json). V values are the team's (cross-combination SR variance).
Usage: python -I dsr_check.py M03_CHECK_JSON T10_DEV_TRADES_PARQUET OUT_JSON"""
import sys, json, math
import numpy as np, pandas as pd
from scipy import stats
m03j, t10p, out_json = sys.argv[1:4]
g = 0.5772156649015329


def sr0(V, K=285):
    return math.sqrt(V) * ((1 - g) * stats.norm.ppf(1 - 1 / K) + g * stats.norm.ppf(1 - 1 / (K * math.e)))


def dsr(x, s0):
    x = np.asarray(x, float); T = len(x); sr = x.mean() / x.std(ddof=1)
    sk = stats.skew(x); ku = stats.kurtosis(x, fisher=False)
    return float(stats.norm.cdf((sr - s0) * math.sqrt(T - 1) / math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr * sr, 1e-12)))), float(sr), T
out = {}
D = json.load(open(m03j))["M03-X7dd25-K1:lr_as_is"]["block_D"]
s0 = sr0(0.09824767361717106)
d, sr, T = dsr(D, s0)
out["M03-X7dd25-K1"] = dict(SR0=s0, SR_block=sr, blocks=T, DSR=d, team=dict(SR0=0.9025120574606935, SR=0.2646604564167308, DSR=0.0037284647059817305))
t = pd.read_parquet(t10p)
ex = (t.i + t.h_S.where(t.wF == 0, np.maximum(t.h_S, t.h_F))).astype(int) if "h_S" in t else None
for name, col in (("exit_i_col", "exit_i"),):
    e = t[col].to_numpy() if col in t else ex.to_numpy()
    b = e // 21
    bs = np.log1p(t.R).groupby(b).sum().reindex(range(41)).fillna(0.0)
    s0t = sr0(0.011075740691691914)
    d2, sr2, T2 = dsr(bs.to_numpy(), s0t)
    out["T10-mix-X2_a10b10-K1"] = dict(SR0=s0t, SR_block=sr2, blocks=T2, DSR=d2, trades=len(t), trades_exiting_in_full_blocks=int((b < 41).sum()),
                                       team=dict(SR0=0.3030248637433988, SR=0.14838119987792484, DSR=0.15881154918605161))
json.dump(out, open(out_json, "w"), indent=1); print(json.dumps(out, indent=1))
