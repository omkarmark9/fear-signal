"""Yahoo daily OHLCV for every S&P 500 member since mid-2011 (rename chains followed), our 134 names, SPY/QQQ/RSP/^GSPC/^VIX.
dl.py <fja dir> <repo> <spells.pkl> <outdir>. Nothing after 2026-11-27 is kept."""
import sys, pandas as pd, numpy as np, time, pickle, logging, warnings; warnings.filterwarnings('ignore'); logging.getLogger('yfinance').setLevel(logging.CRITICAL)
fj, repo, sp, out = sys.argv[1:5]; t0 = time.time()
C = pd.read_csv(fj + '/inputs/sp500_changes.csv', keep_default_na=False); C['date'] = pd.to_datetime(C.date)
R = C[(C.reason == 'rename') & (C.action == 'add')]; ren = {}
for r in R.itertuples(): ren.setdefault(r.related, []).append((r.date, r.ticker))
D = pd.read_pickle(sp)
def final(t, end):
    for _ in range(8):
        nx = [n for d, n in ren.get(t, []) if abs((d - end).days) <= 1]
        if not nx: return t
        t = nx[0]; q = D[(D.ticker == t) & ((D.a - end).abs() <= pd.Timedelta(days=1))]
        if not len(q): return t
        end = q.b.iloc[0]
    return t
D['final'] = [final(r.ticker, r.b) for r in D.itertuples()]; D['y'] = D.final.str.replace('.', '-', regex=False)
sys.path.insert(0, repo + '/src'); from fearsignal import universe as U; ai = list(U.tickers())
M = D.groupby(['y', 'a', 'b']).size().reset_index()[['y', 'a', 'b']]; pickle.dump(dict(M=M, ai=ai, D=D), open(out + '/members.pkl', 'wb'))
need = sorted(set(M.y) | set(ai) | {'SPY', 'QQQ', 'RSP', '^GSPC', '^VIX'}); print('names to fetch', len(need), 'of which renamed', int((D.final != D.ticker).sum()), 'AI list', len(ai), flush=True)
import yfinance as yf; got = {}
def pull(L, th):
    X = yf.download(L, start='2010-12-01', end='2026-11-28', auto_adjust=False, actions=False, progress=False, threads=th, group_by='ticker', timeout=30)
    for t in L:
        try: x = X[t].dropna(subset=['Close', 'Adj Close'])
        except KeyError: continue
        if len(x) > 60: got[t] = x[x.index <= '2026-11-27'].astype(float)
for i in range(0, len(need), 120): pull(need[i:i + 120], 16); print(i + 120, len(got), f'{time.time()-t0:.0f}s', flush=True)
miss = [t for t in need if t not in got]
for i in range(0, len(miss), 60): pull(miss[i:i + 60], 4)
miss = [t for t in need if t not in got]; print('fetched', len(got), 'missing', len(miss), miss[:200], f'{time.time()-t0:.0f}s'); pickle.dump(got, open(out + '/yahoo.pkl', 'wb'))
