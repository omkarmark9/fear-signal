"""T4: does Qlib's feature set, trained on the S&P 500 for sharp drops, add to model 1's own odds on our 134 names?
Same rows, target and yearly refits as docs/FEEDS.md. The two rows with report dates swapped in or out were added after the plan, to compare
model 1 and Qlib on equal terms. Model 1's settings are fitted before each test year (research/feeds/refit.py), as Qlib's are. t4_all.py <feeds prep.pkl> <drop model.pkl> <q_refit.pkl>"""
import sys, pickle, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd; sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); from sim2 import nw
Z = pickle.load(open(sys.argv[1], 'rb')); A = pickle.load(open(sys.argv[2], 'rb'))['ai']; idx, tick, sig, r, q, d, R = (Z[k] for k in ('idx', 'tick', 'sig', 'r', 'q', 'd', 'R')); T, N = sig.shape; lg = lambda p: np.log(p / (1 - p)); nx = lambda a: a.shift(-1)
def fit(X, y):
    th = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-(X @ th))); st = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(th)), X.T @ (y - p) - 1e-6 * th); th += st
        if abs(st).max() < 1e-9: break
    return th
def wins(a, s2): return [np.log(a.rolling(w, min_periods=max(1, int(.8 * w))).mean() + .01 * s2) - np.log(s2) for w in (1, 5, 21)]
P = A.p.unstack().reindex(index=idx, columns=tick); yr = idx.year.to_numpy(); day = np.repeat(np.arange(T), N); drop = (nx(d) >= 3).astype(float).where(nx(d).notna()); Rn = nx(R.astype(float)); past = pickle.load(open(sys.argv[3], 'rb')); lq = {Yt: lg(past[Yt][0]) for Yt in past}; lp = lg(P.clip(1e-5, 1 - 1e-5)); rng = wins(Z['vr'], sig ** 2)
st = np.asarray(idx >= '2023-07-07')[day]; F = {'model 1': [lq, Rn], 'model 1 + ranges': [lq, Rn] + rng, 'model 1 + Qlib': [lq, Rn, lp], 'model 1 + ranges + Qlib': [lq, Rn] + rng + [lp], 'Qlib alone': [lp], 'Qlib + report dates': [lp, Rn], 'model 1 without report dates': [lq]}
Y = drop.to_numpy().ravel(); ok = np.isfinite(Y) & st
at = lambda a, Yt: (a[Yt] if isinstance(a, dict) else a).to_numpy(dtype=float).ravel()
for a in F['model 1 + ranges + Qlib']: ok &= np.isfinite(at(a, 2025)) & np.isfinite(at(a, 2026))
ty = np.where(day + 1 < T, yr[np.minimum(day + 1, T - 1)], 0)[ok]; y, dd = Y[ok], day[ok]; res = {}
for k, L in list(F.items()) + [('guess', [])]:
    p = np.full(len(y), np.nan)
    for Yt in (2025, 2026): X = np.column_stack([np.ones(ok.sum())] + [at(a, Yt)[ok] for a in L]); p[ty == Yt] = np.clip(1 / (1 + np.exp(-(X[ty == Yt] @ fit(X[ty < Yt], y[ty < Yt])))), 1e-6, 1 - 1e-6)
    res[k] = p
te = ty >= 2025; D = pd.DataFrame({k: v[te] for k, v in res.items()}); D['y'], D['day'], D['yr'] = y[te], dd[te], ty[te]; ll = lambda p: -(D.y * np.log(p) + (1 - D.y) * np.log(1 - p)); g = ll(D.guess).groupby(D.yr).mean()
print(f'{len(D):,} stock-days, {D.y.mean():.2%} were sharp drops')
for k in F:
    t5 = D.sort_values(['day', k], ascending=[True, False]).groupby('day').head(5); s = ll(D[k]).groupby(D.yr).mean(); b = (D[k] - D.y) ** 2; b0 = (D.guess - D.y) ** 2
    print(f"{k:26s} log-loss gain over a constant guess 2025 {1-s[2025]/g[2025]:.1%}, 2026 {1-s[2026]/g[2026]:.1%} | Brier gain {1-b[D.yr==2025].mean()/b0[D.yr==2025].mean():.1%}, {1-b[D.yr==2026].mean()/b0[D.yr==2026].mean():.1%} | top-five list hit rate {t5.y[t5.yr==2025].mean():.1%}, {t5.y[t5.yr==2026].mean():.1%}")
def cmp(a, b):
    x = (ll(D[a]) - ll(D[b])).groupby(D.day).mean(); yy = D.groupby('day').yr.first(); print(f'{b} against {a}: t {nw(x, 5):.2f} (2025 {nw(x[yy==2025], 5):.2f}, 2026 {nw(x[yy==2026], 5):.2f})')
cmp('model 1', 'model 1 + ranges'); cmp('model 1', 'model 1 + Qlib'); cmp('model 1 + ranges', 'model 1 + ranges + Qlib'); cmp('Qlib alone', 'model 1 without report dates'); cmp('Qlib + report dates', 'model 1')
big = D.groupby('day').y.sum(); B = D[D.day.isin(big[big >= 20].index)]; print(f'on the {(big>=20).sum()} days with 20+ sharp drops: dropped {B.y.mean():.0%}; odds given:', {k: f'{B[k].mean():.1%}' for k in F})
