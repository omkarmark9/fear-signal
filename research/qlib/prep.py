"""Build and cache qlib's own Alpha158 handler. prep.py <uri> <region> <market> <start> <end> <fit_end> <out.pkl> [label] [linear]"""
import sys, time, logging, warnings; warnings.filterwarnings('ignore'); import qlib
from qlib.contrib.data.handler import Alpha158
uri, region, market, a, f, b, out = sys.argv[1:8]; label = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] else 'Ref($close, -2)/Ref($close, -1) - 1'; t = time.time()
if __name__ == '__main__':
    qlib.init(provider_uri=uri, region=region, kernels=2, logging_level=logging.ERROR)
    hk = dict(start_time=a, end_time=f, fit_start_time=a, fit_end_time=b, instruments=market, label=([label], ['LABEL0']))
    if len(sys.argv) > 9:
        hk['infer_processors'] = [{'class': 'RobustZScoreNorm', 'kwargs': {'fields_group': 'feature', 'clip_outlier': True}}, {'class': 'Fillna', 'kwargs': {'fields_group': 'feature'}}]; hk['learn_processors'] = [{'class': 'DropnaLabel'}, {'class': 'CSRankNorm', 'kwargs': {'fields_group': 'label'}}]
    h = Alpha158(**hk); h.config(dump_all=True, recursive=True); h.to_pickle(out, dump_all=True)
    print(out, h._data.shape, 'missing features %.2f%%' % (100 * h._data['feature'].isna().mean().mean()), f'{time.time()-t:.0f}s')
