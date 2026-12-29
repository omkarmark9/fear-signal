"""Correct S&P 500 membership for Qlib's US price set (tickers as of Nov 2020). pit.py <fja dir> <qlib us dir> <out instruments file>"""
import sys, os, pandas as pd
fj, us, out = sys.argv[1:4]; END = pd.Timestamp('2020-11-10'); C = pd.read_csv(fj + '/inputs/sp500_changes.csv', keep_default_na=False); C['date'] = pd.to_datetime(C.date); D = pd.read_csv(fj + '/S&P 500 Ticker Intervals.csv', keep_default_na=False)
D['a'] = pd.to_datetime(D.start_date); D['b'] = pd.to_datetime(D.end_date.replace('', '2099-12-31')); D = D[(D.b > '2006-01-01') & (D.a <= END)]; ren = {}
for r in C[(C.reason == 'rename') & (C.action == 'add') & (C.date <= END)].itertuples(): ren.setdefault(r.related, []).append((r.date, r.ticker))
def final(t, end):
    for _ in range(8):
        nx = [n for d, n in ren.get(t, []) if abs((d - end).days) <= 1]
        if not nx: return t
        t = nx[0]; q = D[(D.ticker == t) & ((D.a - end).abs() <= pd.Timedelta(days=1))]
        if not len(q): return t
        end = q.b.iloc[0]
    return t
have = {x.upper() for x in os.listdir(us + '/features')}; f = lambda t: next((x for x in (t, t.replace('.', '-'), t.replace('.', ''), t.replace('.', '_')) if x in have), None); rows, cov = [], {y: [0, 0] for y in range(2008, 2021)}
SWAP = pd.Timestamp('2020-03-03')                                                   # Ingersoll-Rand became Trane (TT) and Gardner Denver took the ticker IR
for r in D.itertuples():
    k = f(final(r.ticker, r.b)); b = min(r.b - pd.Timedelta(days=1), END)
    for y in cov:
        d = pd.Timestamp(f'{y}-06-30')
        if r.a <= d <= b: cov[y][0] += 1; cov[y][1] += k is not None
    if r.ticker == 'TT' and r.a < SWAP: continue                                    # the old Trane (bought in 2008) has no prices of its own
    if r.ticker == 'IR' and r.a < SWAP: rows.append(('TT', max(r.a, pd.Timestamp('2006-01-03')), min(b, SWAP - pd.Timedelta(days=1)))); r = r._replace(a=SWAP); k = k if b >= SWAP else None
    if k: rows.append((k, max(r.a, pd.Timestamp('2006-01-03')), b))
open(out, 'w').write(''.join(f'{k}\t{a:%Y-%m-%d}\t{b:%Y-%m-%d}\n' for k, a, b in rows)); print('members / with a price file', {y: f'{a}/{b}' for y, (a, b) in cov.items()})
Q = pd.read_csv(us + '/instruments/sp500.txt', sep='\t', header=None, names=['s', 'a', 'b'], parse_dates=['a', 'b'], keep_default_na=False); P = pd.DataFrame(rows, columns=['s', 'a', 'b'])
for y in (2008, 2012, 2017, 2019):
    d = pd.Timestamp(f'{y}-06-30'); q, p = (set(X[(X.a <= d) & (X.b >= d)].s) for X in (Q, P)); print(y, "names in Qlib's list that were not members that day", len(q - p), sorted(q - p)[:14], '| members it leaves out', len(p - q))
