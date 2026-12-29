"""Corrected results. Every LightGBM number is the average of 5 seeds x 10 orders for tied names.
score_fix.py <out dir> <yahoo.pkl> <fix.pkl> <qlib us dir> <corrected data dir>"""
import sys, os, pickle, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor; sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); from sim2 import *
TS = pd.Timestamp; LAG = {'l1': 5, 'l20': 20}; NAME = {('lgb', 'l1'): 'LightGBM, 1-day', ('lgb', 'l20'): 'LightGBM, 20-day', ('linear', 'l1'): 'Linear, 1-day', ('linear', 'l20'): 'Linear, 20-day'}
def closes(root, names=None):
    cal = pd.to_datetime(open(root + '/calendars/day.txt').read().split()); C = {}
    for d in os.listdir(root + '/features'):
        if names is not None and d.upper() not in names: continue
        a = np.fromfile(f'{root}/features/{d}/close.day.bin', '<f'); C[d.upper()] = pd.Series(a[1:], cal[int(a[0]):int(a[0]) + len(a) - 1])
    return C, cal
def job(a):
    kind, P, R, seed, k, n, c = a; return daily(P, R, k, n, 0., seed) if kind == 'l1' else batches(P, R, k, 20, 0., seed)
def ann(x): return 252 * np.nanmean(x)
def f(x, L): x = x.dropna(); return f'{ann(x):+.1%} (t {nw(x, L):+.2f})'
def growth(x): return (1 + x).prod() ** (252 / len(x)) - 1
def risk(x): v = (1 + x).cumprod(); return f'grew {growth(x):.1%} a year, deepest fall {(v / v.cummax() - 1).min():.0%}, one month in 20 worse than {((1 + x).rolling(21).apply(np.prod, raw=True) - 1).quantile(.05):.1%}'
def taxed(x, rate, end):                                  # short-term rate every year with losses carried forward, or one long-term bill at the end
    if end: g = (1 + x).prod(); return (g - .15 * max(g - 1, 0)) ** (252 / len(x)) - 1
    v, carry = 1., 0.
    for _, z in x.groupby(x.index.year): gain = v * ((1 + z).prod() - 1) + carry; v = v * (1 + z).prod() - rate * max(gain, 0); carry = min(gain, 0)
    return v ** (252 / len(x)) - 1
if __name__ == '__main__':
    o, yp, fp, us, new = sys.argv[1:6]; Y = pickle.load(open(yp, 'rb')); Y.update(pickle.load(open(fp, 'rb'))); used = {w: {x for k in ('l1', 'l20') for x in pickle.load(open(f'{o}/n{w}_{k}.pkl', 'rb'))['pred'].index.get_level_values(1).unique()} for w in ('17', '21')}; C17, cal17 = closes(us, used['17'])
    for t, d, true in (('ETN', '2019-08-15', .0096), ('LYB', '2019-01-14', -.0034)):   # two false jumps in Qlib's US prices
        c = C17[t]; i = c.index.get_loc(TS(d)); jump = c.iloc[i] / c.iloc[i - 1]; c.iloc[:i] *= jump / (1 + true); print(f'repaired {t} {d}: {jump-1:+.1%} becomes {c.iloc[i]/c.iloc[i-1]-1:+.1%}')
    C21, cal21 = closes(new, used['21']); R17, R21 = rets(pd.DataFrame(C17), cal17), rets(pd.DataFrame(C21), cal21); I = pd.DataFrame({k: Y[k]['Adj Close'].pct_change() for k in ('SPY', 'QQQ')}); vix = Y['^VIX']['Close']; R17, R21 = R17.loc['2016-12-01':], R21.loc['2020-12-01':]; B = {}; ic = {}; jobs = []; key = []; L_ = {}; pots = {}
    for w, R in (('17', R17), ('21', R21)):
        for kind in ('l1', 'l20'):
            Z = pickle.load(open(f'{o}/n{w}_{kind}.pkl', 'rb')); D = Z['pred']; D.index = D.index.set_names(['d', 's']); lab = D.y.unstack(); Rk = None; print(w, kind, 'trees and gain on the stopping years, parts per 10,000:', {y: {s: (a, round(float(b), 1)) for s, (a, b) in v.items()} for y, _, v in Z['info']})
            for col in [c for c in D.columns if c != 'y']:
                P = D[col].unstack().sort_index(); assert list(P.columns) == list(lab.columns)
                if w == '17':
                    for t, d in (('ETN', '2019-08-15'), ('LYB', '2019-01-14')): i = P.index.searchsorted(TS(d)); P.iloc[i:i + 60, P.columns.get_loc(t)] = np.nan
                a, b = P.rank(axis=1), lab.reindex_like(P).where(P.notna()).rank(axis=1); a = a.where(b.notna()); a = a.sub(a.mean(axis=1), axis=0); b = b.sub(b.mean(axis=1), axis=0); ic[w, kind, col] = ((a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))).replace([np.inf, -np.inf], np.nan).dropna()
                for s in range(1 if col == 'linear' else 10): Rk = R[P.columns] if Rk is None else Rk; jobs.append((kind, P, Rk, s, 50, 5, 0.)); key.append((w, kind, col, s))
            L_[w, kind] = equal(P, R); pots[w, kind] = batches(P.notna().astype(float).where(P.notna()), R[P.columns], None, 20, .0002); print(f'   {P.notna().sum(axis=1).mean():.0f} names a day, {P.index[0].date()} to {P.index[-1].date()}')
    with ProcessPoolExecutor(3) as ex: out = list(ex.map(job, jobs, chunksize=2))
    for k, d in zip(key, out): B[k] = d
    pickle.dump(dict(B=B, L=L_, pots=pots, I=I, ic=ic), open(f'{o}/fix_books.pkl', 'wb'))
    def series(w, kind, m, cost=.0002, pick=None):
        ks = [k for k in B if k[0] == w and k[1] == kind and k[2].startswith(m) and (pick is None or pick(k))]; G = pd.concat([B[k].gross - B[k].traded * cost for k in ks], axis=1); return G
    ex, net = {}, {}
    for (m, kind), nm in NAME.items():
        L = LAG[kind]; print(f'\n### {nm}'); parts = {}
        for w in ('17', '21'): x = series(w, kind, m).mean(axis=1); l = L_[w, kind].reindex(x.index); parts[w] = pd.DataFrame({'net': x, 'list': l, 'SPY': I.SPY.reindex(x.index), 'QQQ': I.QQQ.reindex(x.index)}).dropna()
        parts['both'] = pd.concat([parts['17'], parts['21']]); net[nm] = parts['both']
        for w, q in (('17', '2017 to Oct 2020'), ('21', '2021 to Nov 2026'), ('both', 'both')):
            D = parts[w]; print(f'{q:17s} list {f(D.net-D.list, L)} | SPY {f(D.net-D.SPY, L)} | QQQ {f(D.net-D.QQQ, L)} | {len(D)} days')
        D = parts['both']; e = D.net - D.list; ex[nm] = e; z = e[~e.index.year.isin([2020, 2025])]
        print('  RankIC', {w: f"{pd.concat([ic[k] for k in ic if k[0] == w and k[1] == kind and k[2].startswith(m)], axis=1).mean(axis=1).pipe(lambda v: f'{v.mean():+.4f} (t {nw(v, L):.1f})')}" for w in ('17', '21')}, '| traded a day', f"{np.mean([B[k].traded.mean() for k in B if k[1] == kind and k[2].startswith(m)]):.1%}")
        print('  over the list by year', {int(y): f'{ann(v):+.1%}' for y, v in e.groupby(e.index.year)}, f'| without 2020 and 2025 {f(z, L)}')
        v = vix.shift(2).reindex(e.index); print(f'  over the list, VIX under 20 at the signal {f(e[v < 20], L)}, 20 or more {f(e[v >= 20], L)}')
        for c in (.0005, .001):
            q = pd.concat([series(w, kind, m, c).mean(axis=1) - L_[w, kind] for w in ('17', '21')]).dropna(); s = pd.concat([series(w, kind, m, c).mean(axis=1) for w in ('17', '21')]).dropna(); print(f'  at {1e4*c:.0f} bp a side: list {f(q, L)}, SPY {f((s - I.SPY.reindex(s.index)).dropna(), L)}, QQQ {f((s - I.QQQ.reindex(s.index)).dropna(), L)}')
        q = pd.concat([(series(w, kind, m).mean(axis=1) - pots[w, kind].net).dropna() for w in ('17', '21')]); print(f'  against the whole list held the same way, with costs: {f(q, L)}')
        if m == 'lgb':
            sd = {}
            for s in range(5): sd[s] = pd.concat([series(w, kind, m, pick=lambda k: k[2] == f'lgb{s}').mean(axis=1) - L_[w, kind] for w in ('17', '21')]).dropna()
            one = [pd.concat([B[w, kind, f'lgb{s}', j].gross - B[w, kind, f'lgb{s}', j].traded * .0002 - L_[w, kind] for w in ('17', '21')]).dropna() for s in range(5) for j in range(10)]; t1 = [nw(x, L) for x in one]; a1 = [ann(x) for x in one]
            print(f"  luck: by seed {', '.join(f'{ann(v):+.1%}' for v in sd.values())}; single runs from {min(a1):+.1%} to {max(a1):+.1%}, t from {min(t1):.2f} to {max(t1):.2f}, middle {np.median(t1):.2f}")
    rsp = Y['RSP']['Adj Close'].pct_change(); print('\n### How much our list itself is flattered: the list against the equal-weight S&P 500 fund (RSP)', {w: f((L_[w, 'l1'] - rsp.reindex(L_[w, 'l1'].index)).dropna(), 5) for w in ('17', '21')})
    print('\n### Luck of picking the best of the four (blocks of 40 days, 4,000 redraws, every true edge set to zero)'); rng = np.random.default_rng(0)
    for ref in ('list', 'SPY', 'QQQ'):
        M = pd.concat([net[n].net - net[n][ref] for n in net], axis=1).dropna(); M.columns = list(net); lags = [5, 20, 5, 20]; t0 = [nw(M[c], l) for c, l in zip(M, lags)]; U = (M - M.mean()).values; n = len(U); nb = n // 40 + 1; best = []
        for _ in range(4000): i = (rng.integers(0, n - 40, nb)[:, None] + np.arange(40)).ravel()[:n]; V = U[i]; se = [np.sqrt(np.mean(np.add.reduceat(V[:, j], np.arange(0, n, 40)) ** 2) / 40 * 1.) for j in range(4)]; best.append(max(V[:, j].mean() / se[j] * np.sqrt(n) for j in range(4)))
        se0 = [np.sqrt(np.mean(np.add.reduceat(U[:, j], np.arange(0, n, 40)) ** 2) / 40) for j in range(4)]; tb = [M.iloc[:, j].mean() / se0[j] * np.sqrt(n) for j in range(4)]; k = int(np.argmax(tb)); print(f'against {ref}: best is {M.columns[k]}, t {t0[k]:.2f}; luck alone gives a best of four this good {np.mean(np.array(best) >= tb[k]):.0%} of the time')
    print('\n### Growth and risk, before tax and with 24% tax on every year\'s trading gains against 15% once at the end for a fund that is simply held')
    for w, a, b in (('2017 to Oct 2020', '2017', '2020'), ('2021 to Nov 2026', '2021', '2026')):
        for n in net: x = net[n].loc[a:b]; print(f'{w} {n:17s} {risk(x.net)}; after tax {taxed(x.net, .24, False):.1%}')
        for i in ('SPY', 'QQQ'): z = x[i]; print(f'{w} {i:17s} {risk(z)}; after tax {taxed(z, 0, True):.1%}')
    print('\n### Our 134 names, 2023 on: top 15, 5 bp a side. The list was drawn up in 2026, so the level is hindsight.')
    for kind in ('l1', 'l20'):
        D = pickle.load(open(f'{o}/n21_{kind}.pkl', 'rb'))['second']; D.index = D.index.set_names(['d', 's']); D = D[D.index.get_level_values(0) >= '2023-01-01']; tk = D.index.get_level_values(1).unique(); Ra = rets(pd.DataFrame({t: Y[t]['Adj Close'] for t in tk}), cal21)
        for m in ('lgb', 'linear'):
            G = []
            for col in [c for c in D.columns if c.startswith(m)]:
                P = D[col].unstack().sort_index()
                for s in range(1 if m == 'linear' else 5): b = daily(P, Ra[P.columns], 15, 2, .0005, s) if kind == 'l1' else batches(P, Ra[P.columns], 15, 20, .0005, s); G.append(b.net)
            x = pd.concat(G, axis=1).mean(axis=1); e = (x - equal(P, Ra)).dropna(); print(f'{NAME[m, kind]:17s} over the list {f(e, LAG[kind])}', {int(y): f'{ann(v):+.0%}' for y, v in e.groupby(e.index.year)})
