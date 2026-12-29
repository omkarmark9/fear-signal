"""Second implementation, from raw files, long format, different optimiser. Shares no code or arrays with test.py/prep.py."""
import sys, numpy as np, pandas as pd, warnings; from scipy.optimize import minimize; warnings.filterwarnings('ignore')
D = sys.argv[1]; m = pd.read_csv('outputs/v3/stock_fear_v3_insample.csv.gz', parse_dates=['date'])[['date', 'ticker', 'x', 'q_next']]
for Y, V_ in pd.read_pickle(f'{D}/q_refit.pkl').items(): m = m.merge(V_[0].rename_axis(index='date', columns='ticker').stack().rename(f'q{Y}').reset_index(), on=['date', 'ticker'], how='left')   # model 1 fitted before year Y
p = pd.read_parquet(f'{D}/ohlcv.parquet').sort_values(['ticker', 'date']); k = p.adj_close / p.close
for c in ('open', 'high', 'low'): p[c[0]] = p[c] * k
p['c'] = p.adj_close; G = p.groupby('ticker'); p['pc'] = G.c.shift(1)
p['ret'] = np.log(p.c / p.pc); p['um'] = p.groupby('ticker').ret.transform(lambda s: 1.4826 * s.abs().rolling(126, min_periods=126).median().shift(1))
p['on'] = np.log(p.o / p.pc); p['v'] = p.on ** 2 + np.log(p.h / p.c) * np.log(p.h / p.o) + np.log(p.l / p.c) * np.log(p.l / p.o)
for w in (1, 5, 21): p[f'v{w}'] = np.log(p.groupby('ticker').v.transform(lambda s: s.rolling(w, min_periods=max(1, int(.8 * w))).mean()) / p.um ** 2 + .01)
e = pd.read_parquet(f'{D}/earn.parquet'); days = np.array(sorted(p.date.unique())); s = e.stamp
pos = np.where(s.dt.hour >= 16, np.searchsorted(days, s.dt.tz_localize(None).dt.normalize().values, side='right'), np.searchsorted(days, s.dt.tz_localize(None).dt.normalize().values, side='left'))
ok = (pos > 0) & (pos < len(days)); rs = pd.DataFrame({'ticker': e.ticker.values[ok], 'date': days[pos[ok]], 'rep': 1.0}).drop_duplicates(); p = p.merge(rs, on=['ticker', 'date'], how='left'); p['rep'] = p.rep.fillna(0)
G = p.groupby('ticker'); p['d'] = np.log(p.pc / p.l).clip(lower=0) / p.um
for a, b in (('d', 'd1'), ('rep', 'rep1'), ('date', 'tgt')): p[b] = G[a].shift(-1)
for w in (1, 5, 21):
    p[f'lag{w}'] = G[f'v{w}'].shift(1); p[f'old{w}'] = G[f'v{w}'].shift(63)
A = m.merge(p, on=['ticker', 'date']).dropna(subset=['q_next', 'd1', 'v1', 'v5', 'v21']); A = A[A.tgt <= '2026-11-23']; A['y'] = (A.d1 >= 3) * 1.0; A['yr'] = A.tgt.dt.year
rng = np.random.default_rng(1)
def fit(X, y):
    X = np.c_[np.ones(len(X)), X]; mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-12; Zs = np.c_[X[:, 0], (X[:, 1:] - mu) / sd]
    f = lambda t: (np.logaddexp(0, Zs @ t).mean() - (y * (Zs @ t)).mean(), Zs.T @ (1 / (1 + np.exp(-Zs @ t)) - y) / len(y)); t = minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=500, ftol=1e-13)).x
    return lambda Q: np.clip(1 / (1 + np.exp(-np.c_[np.ones(len(Q)), (Q - mu) / sd] @ t)), 1e-6, 1 - 1e-6)
def wf(cols, B=None):
    B = A if B is None else B; o = pd.Series(np.nan, index=B.index)
    for Y in (2025, 2026): B = B.assign(lq=np.log(B[f'q{Y}'] / (1 - B[f'q{Y}']))); tr, te = B[(B.yr < Y)].dropna(subset=cols), B[B.yr == Y].dropna(subset=cols); o[te.index] = fit(tr[cols].to_numpy(float), tr.y.to_numpy())(te[cols].to_numpy(float))
    return o
ll = lambda p_, y: -(y * np.log(p_) + (1 - y) * np.log(1 - p_)); V = ['v1', 'v5', 'v21']
A['p0'] = np.nan
for Y in (2025, 2026): A.loc[A.yr == Y, 'p0'] = A.y[A.yr < Y].mean()
A['raw'] = np.where(A.yr >= 2026, A.q2026, A.q2025); A['b'] = wf(['lq', 'rep1']); A['n'] = wf(['lq', 'rep1'] + V); A['prep'] = wf(['lq', 'rep1', 'rep']); A['nprep'] = wf(['lq', 'rep1', 'rep'] + V); A['lag'] = wf(['lq', 'rep1', 'lag1', 'lag5', 'lag21']); A['old'] = wf(['lq', 'rep1', 'old1', 'old5', 'old21'])
A[['s1', 's5', 's21']] = A.groupby('ticker')[V].transform(lambda s: s.sample(frac=1, random_state=3).values); A['shuf'] = wf(['lq', 'rep1', 's1', 's5', 's21'])
T = A[A.yr >= 2025].copy()
def nwt(x, L=5): x = np.asarray(x); u = x - x.mean(); n = len(x); return x.mean() / np.sqrt((u @ u + 2 * sum((1 - j / (L + 1)) * (u[j:] @ u[:-j]) for j in range(1, L + 1))) / n / n)
def rep(name, a, c):
    U = T.dropna(subset=[a, c]); z = (ll(U[a], U.y) - ll(U[c], U.y)).groupby(U.date).mean(); y = z.index.year; bl = [z.values[i:i + 10] for i in range(0, len(z), 10)]
    bs = [np.concatenate([bl[j] for j in rng.integers(0, len(bl), len(bl))]).mean() for _ in range(4000)]; w = z.sort_values(ascending=False)
    print(f'{name:52s} gain {z.mean():.5f} t {nwt(z):5.2f} | 2025 {z[y == 2025].mean():.5f} 2026 {z[y == 2026].mean():.5f} | 95% range {np.quantile(bs, .025):.5f}..{np.quantile(bs, .975):.5f} | without best 10 days {w.iloc[10:].mean():.5f} | days better {100 * (z > 0).mean():.0f}%')
print('rows', len(T), 'days', T.date.nunique(), 'base rate %.2f%%' % (100 * T.y.mean()))
rep('ranges vs model 1 + report flag', 'b', 'n'); rep('  same, features one session older (no look-ahead)', 'b', 'lag'); rep('  same, features 63 sessions old', 'b', 'old'); rep('  placebo: ranges shuffled within each name', 'b', 'shuf')
rep('"yesterday was a report session" flag alone', 'b', 'prep'); rep('ranges on top of that flag', 'prep', 'nprep')
br = lambda c, U: 1 - ((U[c] - U.y) ** 2).mean() / ((U.p0 - U.y) ** 2).mean(); l1 = lambda c, U: 1 - ll(U[c], U.y).mean() / ll(U.p0, U.y).mean()
for nme, U in (('2025', T[T.yr == 2025]), ('2026', T[T.yr == 2026]), ('both', T)): print(nme, 'better than a constant guess, Brier | log loss: ' + '; '.join('%s %.1f%% | %.1f%%' % (n, 100 * br(c, U), 100 * l1(c, U)) for n, c in (('model 1 as is', 'raw'), ('+ report flag', 'b'), ('+ ranges', 'n'), ('+ ranges + yesterday flag', 'nprep'))))
t5 = lambda c, U: U.sort_values(['date', c], ascending=[True, False]).groupby('date').head(5).y.mean()
for nme, U in (('2025', T[T.yr == 2025]), ('2026', T[T.yr == 2026])): print(nme, 'top-5 list: share that had a sharp drop: model 1 %.1f%%, + report flag %.1f%%, + ranges %.1f%% | report days excluded: model 1 %.1f%%, + ranges %.1f%%' % (100 * t5('raw', U), 100 * t5('b', U), 100 * t5('n', U), 100 * t5('raw', U[U.rep1 == 0]), 100 * t5('n', U[U.rep1 == 0])))
for nme, Q in (('day after a report-day sharp drop', (T.rep == 1) & (T.x >= 3)), ('day after a non-report jump of 3+ usual moves', (T.rep == 0) & (T.ret / T.um >= 3)), ('widest-range tenth (5-day range vs usual move)', T.v5 >= T.v5.quantile(.9)), ('narrowest-range tenth', T.v5 <= T.v5.quantile(.1))):
    U = T[Q]; print(f'{nme:50s} n {len(U):5d}  model 1 {100 * U.raw.mean():5.1f}%  with report flag {100 * U.b.mean():5.1f}%  with ranges {100 * U.n.mean():5.1f}%  happened {100 * U.y.mean():5.1f}%')
T['gain'] = ll(T.b, T.y) - ll(T.n, T.y); z = T.groupby('tgt').agg(gain=('gain', 'mean'), drops=('y', 'sum'), names=('y', 'size')).sort_values('gain', ascending=False)
print('ten best target days for the ranges:'); print(z.head(10).assign(gain=lambda u: u.gain.round(3)).T.to_string(header=[f'{i:%y-%m-%d}' for i in z.head(10).index]))
J = T[(T.rep == 0) & (T.ret / T.um >= 3)]; by = J.groupby('tgt').agg(n=('y', 'size'), hit=('y', 'sum')).sort_values('n', ascending=False)
print('after non-report jumps: %d cases on %d days; biggest day %s: %d cases, %d hits; without it %.1f%% of %d; average of daily rates %.1f%%' % (len(J), len(by), by.index[0].date(), by.n.iloc[0], by.hit.iloc[0], 100 * (by.hit.sum() - by.hit.iloc[0]) / (by.n.sum() - by.n.iloc[0]), by.n.sum() - by.n.iloc[0], 100 * (by.hit / by.n).mean()))
w = z.gain.sort_index(); q = w[(w.index < '2025-04-01') | (w.index > '2025-04-30')]; print('ranges gain without April 2025: %.5f (t %.2f); share of days better %.0f%%' % (q.mean(), nwt(q), 100 * (q > 0).mean()))
pc = lambda c, U: 100 * U[c].mean()
for nme, U in (('days with 20+ sharp drops', T[T.tgt.isin(z.index[z.drops >= 20])]), ('all other days', T[~T.tgt.isin(z.index[z.drops >= 20])])): print(f'{nme}: {U.tgt.nunique()} days | odds given: model 1 + flag {pc("b", U):.1f}%, + ranges {pc("n", U):.1f}% | happened {pc("y", U):.1f}%')
