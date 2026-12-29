"""Corrected data set: todir.py's layout with the checkers' fixes. todir_fix.py <yahoo.pkl> <fix.pkl> <members.pkl> <qlib us dir> <out dir>"""
import sys, pickle, os, numpy as np, pandas as pd
yp, fp, mp, old, out = sys.argv[1:6]; Y = pickle.load(open(yp, 'rb')); Y.update(pickle.load(open(fp, 'rb'))); m = pickle.load(open(mp, 'rb')); D, ai = m['D'].copy(), m['ai']; TS = pd.Timestamp
D.loc[D.ticker == 'FRC', 'y'] = 'FRCB'; D.loc[D.ticker == 'WLTW', 'y'] = 'WTW'; D.loc[D.ticker == 'GPS', 'y'] = 'GAP'        # ticker changed, same company
D.loc[D.ticker.isin(['MWV', 'WRK']), 'y'] = D.ticker; D = D[~D.ticker.isin(['EP', 'BMS'])]; D = D[~((D.ticker == 'DD') & (D.b <= TS('2017-09-05')))]   # Yahoo holds another company's prices
Y['SW'] = Y['SW'][Y['SW'].index >= '2024-07-08']; late = {'FOX': None, 'FOXA': None, 'NWSA': None, 'UA': None, 'IR': TS('2020-03-03')}                     # start at the first valid price (IR: today's company)
M = D.groupby(['y', 'a', 'b']).size().reset_index()[['y', 'a', 'b']]; cal = Y['SPY'].index; assert cal[-1] <= TS('2026-11-27'); pos = {d: i for i, d in enumerate(cal)}
for d in ('calendars', 'instruments', 'features'): os.makedirs(f'{out}/{d}', exist_ok=True)
open(f'{out}/calendars/day.txt', 'w').write('\n'.join(d.strftime('%Y-%m-%d') for d in cal) + '\n')
def save(name, df):
    df = df.reindex(cal[pos[df.index[0]]:pos[df.index[-1]] + 1]); p = f'{out}/features/{name.lower()}'; os.makedirs(p, exist_ok=True)
    for c in df.columns: np.hstack([[pos[df.index[0]]], df[c].values]).astype('<f').tofile(f'{p}/{c}.day.bin')
span, src = {}, {}
for t, x in Y.items():
    if t in ('MWV', 'WRK'): continue
    x = x[x.index.isin(cal)]; x = x[(x.Close > 0) & (x['Adj Close'] > 0)]; f = x['Adj Close'] / x['Close']; c0 = x['Adj Close'].iloc[0]
    z = pd.DataFrame({'open': x.Open * f, 'high': x.High * f, 'low': x.Low * f, 'close': x['Adj Close'], 'volume': x.Volume / f, 'factor': f})
    if t[0] != '^': z.loc[z.volume <= 0, ['open', 'high', 'low', 'volume']] = np.nan
    for c in ('open', 'high', 'low', 'close'): z[c] = z[c] / c0
    z['volume'] = z.volume * c0; z['change'] = z.close.pct_change(); save(t, z); span[t] = (x.index[0], x.index[-1]); src[t] = 'yahoo'
ocal = pd.to_datetime(open(old + '/calendars/day.txt').read().split()); have = {d.upper() for d in os.listdir(old + '/features')}
for t in sorted(set(M.y) - set(span)):
    k = t.replace('-', '.') if t.replace('-', '.') in have else t
    if k not in have: continue
    Z = {}
    for c in ('open', 'high', 'low', 'close', 'volume', 'factor', 'change'): a = np.fromfile(f'{old}/features/{k.lower()}/{c}.day.bin', '<f'); Z[c] = pd.Series(a[1:], ocal[int(a[0]):int(a[0]) + len(a) - 1])
    z = pd.DataFrame(Z); z = z[z.index.isin(cal)].dropna(subset=['close'])
    if len(z) > 60: save(t, z); span[t] = (z.index[0], z.index[-1]); src[t] = 'qlib'
rows, cov = [], {y: [0, 0] for y in range(2012, 2027)}
for r in M.itertuples():
    b = min(r.b - pd.Timedelta(days=1), cal[-1]); a = r.a
    if r.y in late: a = max(a, late[r.y] or a); ok = r.y in span and span[r.y][1] > a and span[r.y][0] < b
    else: ok = r.y in span and span[r.y][0] <= max(a, cal[0]) + pd.Timedelta(days=120) and span[r.y][1] > a
    for y in cov:
        d = TS(f'{y}-06-30')
        if r.a <= d <= b: cov[y][0] += 1; cov[y][1] += ok and span[r.y][0] <= d <= span[r.y][1]
    if ok: rows.append((r.y, max(a, span[r.y][0]), min(b, span[r.y][1])))
w = lambda f, L: open(f'{out}/instruments/{f}.txt', 'w').write(''.join(f'{a}\t{b:%Y-%m-%d}\t{c:%Y-%m-%d}\n' for a, b, c in L if b <= c))
w('sp500', rows); w('all', [(t, *span[t]) for t in span]); print('names', len(span), 'from the Qlib set', sum(v == 'qlib' for v in src.values())); print('members / with prices, mid-year', {y: f'{a}/{b} ({100*b/a:.0f}%)' for y, (a, b) in cov.items()})
print([r for r in rows if r[0] in ('FRCB', 'WTW', 'GAP', 'SW', 'WRK', 'MWV', 'IR', 'FOX', 'FOXA', 'NWSA', 'UA')])
