"""Yahoo series for index members the first download missed because the ticker changed. fetch_fix.py <out.pkl>"""
import sys, pickle, logging, warnings; warnings.filterwarnings('ignore'); logging.getLogger('yfinance').setLevel(logging.CRITICAL); import yfinance as yf
got = {}
for t in ('FRCB', 'WTW', 'GAP'):
    x = yf.download(t, start='2010-12-01', end='2026-11-28', auto_adjust=False, actions=False, progress=False, threads=False, timeout=30); x.columns = [c[0] if isinstance(c, tuple) else c for c in x.columns]; x = x.dropna(subset=['Close', 'Adj Close']); got[t] = x[x.index <= '2026-11-27'].astype(float); print(t, len(x), x.index[0].date(), x.index[-1].date())
pickle.dump(got, open(sys.argv[1], 'wb'))
