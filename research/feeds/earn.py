import sys, time, concurrent.futures as cf, pandas as pd, yfinance as yf
D = sys.argv[1]; t0 = time.time()
tick = sorted(pd.read_csv('outputs/v3/stock_fear_v3_insample.csv.gz', usecols=['ticker']).ticker.unique())
def one(n):
    for k in range(3):
        try:
            e = yf.Ticker(n).get_earnings_dates(limit=28)
            return [(n, i) for i in e.index] if e is not None else []
        except Exception as ex: err = repr(ex)[:80]; time.sleep(1.5 * (k + 1))
    return err
with cf.ThreadPoolExecutor(6) as ex: R = dict(zip(tick, ex.map(one, tick)))
rows = [r for x in R.values() if isinstance(x, list) for r in x]
p = pd.DataFrame(rows, columns=['ticker', 'stamp']); p['stamp'] = pd.to_datetime(p.stamp, utc=True).dt.tz_convert('America/New_York')
p.to_parquet(f'{D}/earn.parquet'); q = p[(p.stamp >= '2023-07-01') & (p.stamp < '2026-11-28')]
print('earnings: names', p.ticker.nunique(), 'rows 2023-07..2026-11', len(q), 'errors', {k: v for k, v in R.items() if not isinstance(v, list)} if any(not isinstance(v, list) for v in R.values()) else 'none', f'{time.time()-t0:.0f}s')
print(q.stamp.dt.hour.value_counts().sort_index().to_dict())
