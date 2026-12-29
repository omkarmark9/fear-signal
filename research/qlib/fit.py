"""Fit Qlib's own LightGBM (published settings) on a cached Alpha158 handler and score its ranking.
fit.py <handler.pkl> <train0,train1,valid0,valid1,test0,test1> <seed> <out.pkl> [threads]"""
import sys, time, pickle, warnings, io, contextlib, logging; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
def nw(x, L=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); u = x - x.mean(); s = u @ u / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(s / n)
if __name__ == '__main__':
    hp, seg, seed, out = sys.argv[1:5]; th = int(sys.argv[5]) if len(sys.argv) > 5 else 2; t0 = time.time()
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.data.dataset import DatasetH
    from qlib.log import set_global_logger_level; set_global_logger_level(logging.ERROR)
    h = pickle.load(open(hp, 'rb')); a, b, c, d, e, f = seg.split(',')
    ds = DatasetH(handler=h, segments=dict(train=(a, b), valid=(c, d), test=(e, f)))
    m = LGBModel(loss='mse', colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210, num_threads=th, seed=int(seed))
    t1 = time.time(); m._fit_logs = None
    import qlib.workflow as W
    class _R:                                             # the only change: skip MLflow metric logging
        @staticmethod
        def log_metrics(*a, **k): pass
    import qlib.contrib.model.gbdt as G; G.R = _R
    with contextlib.redirect_stdout(io.StringIO()): m.fit(ds)
    p = m.predict(ds); y = ds.prepare('test', col_set='label', data_key='infer').iloc[:, 0]
    J = pd.concat([p.rename('p'), y.rename('y')], axis=1); J.index.names = ['datetime', 'instrument']; K = J.dropna()
    g = K.groupby(level=0); ic = g.apply(lambda x: x.p.corr(x.y)); ric = g.apply(lambda x: x.p.corr(x.y, method='spearman')); by = ric.groupby(ric.index.year).mean().round(4).to_dict()
    print(f"{hp.split('/')[-1]} seed {seed} test {e}..{f}: IC {ic.mean():.4f} (t {nw(ic):.2f}) ICIR {ic.mean()/ic.std():.3f} | RankIC {ric.mean():.4f} (t {nw(ric):.2f}) ICIR {ric.mean()/ric.std():.3f} | days {len(ic)}, names/day {g.size().mean():.0f}, trees {m.model.best_iteration} | RankIC by year {by} | load {t1-t0:.0f}s fit {time.time()-t1:.0f}s", flush=True)
    pickle.dump(dict(J=J, ic=ic, ric=ric, trees=m.model.best_iteration), open(out, 'wb'))
