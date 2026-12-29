"""Membership spells under today's ticker (rename chains followed), plus our 134 AI names. names.py <fja dir> <repo> <out.pkl>"""
import sys, pandas as pd, ast, re
fj, repo, out = sys.argv[1:4]; D = pd.read_csv(fj + '/S&P 500 Ticker Intervals.csv', keep_default_na=False); C = pd.read_csv(fj + '/inputs/sp500_changes.csv', keep_default_na=False)
print('change-log columns', list(C.columns)); print(C[C.apply(lambda r: 'renam' in ' '.join(map(str, r)).lower(), axis=1)].tail(4).to_string()[:900])
D['a'] = pd.to_datetime(D.start_date); D['b'] = pd.to_datetime(D.end_date.replace('', '2099-12-31')); D = D[D.b > '2011-06-01']
print('spells since mid-2011', len(D), 'tickers', D.ticker.nunique()); D.to_pickle(out)
sys.path.insert(0, repo + '/src')
from fearsignal import universe as U
print([x for x in dir(U) if not x.startswith('_')])
