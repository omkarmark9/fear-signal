import sys, time, pandas as pd, yfinance as yf
sys.path.insert(0, 'src')
from fearsignal import data
D = sys.argv[1]; t0 = time.time()
tick = sorted(pd.read_csv('outputs/v3/stock_fear_v3_insample.csv.gz', usecols=['ticker']).ticker.unique())
out = []
def grab(names):
    x = yf.download(names, start='2022-06-01', end='2026-11-28', auto_adjust=False, group_by='ticker', threads=8, progress=False)
    for n in names:
        if n in x.columns.get_level_values(0):
            d = x[n].dropna(subset=['Close']).copy(); d['ticker'] = n; out.append(d.reset_index())
for i in range(0, len(tick), 45): grab(tick[i:i+45])
miss = [n for n in tick if n not in {d.ticker.iloc[0] for d in out if len(d)}]
if miss: grab(miss)
p = pd.concat(out); p.columns = [str(c).lower().replace(' ', '_') for c in p.columns]; p.to_parquet(f'{D}/ohlcv.parquet')
v = yf.download(['^VIX', '^VIX3M'], start='2022-06-01', end='2026-11-28', auto_adjust=False, progress=False)['Close']; v.to_parquet(f'{D}/vix.parquet')
print('yahoo rows', len(p), 'names', p.ticker.nunique(), 'last', p.date.max(), 'missing', [n for n in tick if n not in set(p.ticker)], 'vix', len(v.dropna()), f'{time.time()-t0:.0f}s')
