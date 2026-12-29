"""Qlib's TopkDropout run by Qlib's own backtester, against the equal-weight list and the index.
bt.py <uri> <region> <pred.pkl> <topk> <ndrop> <buycost> <sellcost> <benchmark> <start> <end> [limit]"""
import sys, pickle, warnings, logging; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, qlib
if __name__ == '__main__':
    uri, region, pp, k, nd, bc, sc, bm, a, b = sys.argv[1:11]; lim = float(sys.argv[11]) if len(sys.argv) > 11 else None
    qlib.init(provider_uri=uri, region=region, kernels=2, logging_level=logging.ERROR)
    from qlib.contrib.evaluate import backtest_daily, risk_analysis
    from qlib.contrib.strategy import TopkDropoutStrategy
    J = pickle.load(open(pp, 'rb'))['J']; s = J.p.dropna()
    ek = dict(freq='day', limit_threshold=lim, deal_price='close', open_cost=float(bc), close_cost=float(sc), min_cost=5 if region == 'cn' else 0)
    r, pos = backtest_daily(start_time=a, end_time=b, strategy=TopkDropoutStrategy(signal=s, topk=int(k), n_drop=int(nd)), account=1e8, benchmark=bm, exchange_kwargs=ek)
    ex = r['return'] - r['bench'] - r['cost']; g = r['return'] - r['bench']; n = 238 if region == 'cn' else 252
    A = lambda x: f"{x.mean()*n:+.2%} a year, IR {x.mean()/x.std()*np.sqrt(n):+.2f}"
    print(f"{pp.split('/')[-1]} top{k}/drop{nd} vs {bm}: before costs {A(g)} | after costs {A(ex)} | turnover {r['turnover'].mean():.1%} a day | {len(r)} days", flush=True)
    r.to_pickle(pp.replace('.pkl', f'_bt{k}_{nd}.pkl'))
