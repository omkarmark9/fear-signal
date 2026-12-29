"""Do delisted names jam Qlib's daily swap strategy? jam.py <uri> <region> <pred.pkl> <start> <end>"""
import sys, pickle, warnings, logging; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd, qlib
if __name__ == '__main__':
    uri, region, pp, a, b = sys.argv[1:6]; qlib.init(provider_uri=uri, region=region, kernels=2, logging_level=logging.ERROR)
    from qlib.contrib.evaluate import backtest_daily; from qlib.contrib.strategy import TopkDropoutStrategy; from qlib.data import D
    s = pickle.load(open(pp, 'rb'))['J'].p.dropna(); r, pos = backtest_daily(start_time=a, end_time=b, strategy=TopkDropoutStrategy(signal=s, topk=50, n_drop=5), account=1e8, benchmark='^gspc', exchange_kwargs=dict(freq='day', limit_threshold=None, deal_price='close', open_cost=.0002, close_cost=.0002, min_cost=0))
    days = sorted(pos); px = None
    for d in [x for i, x in enumerate(days) if i % 160 == 0] + [days[-1]]:
        h = [k for k in pos[d].position if k not in ('cash', 'now_account_value', 'cash_delay')]; c = D.features(h, ['$close'], start_time=d, end_time=d)['$close'].dropna(); dead = sorted(set(h) - set(c.index.get_level_values(0))); print(d.date(), 'held', len(h), '| no price that day', len(dead), dead[:9], '| turnover that month %.1f%%' % (100 * r.turnover.loc[d - pd.Timedelta(days=30):d].mean()))
