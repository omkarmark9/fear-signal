"""Same test with Qlib's simplest (Linear) and best published (DoubleEnsemble) model. alt.py <handler> <linear|dens> <segments> <out> <threads>"""
import sys, time, pickle, warnings, io, contextlib, logging; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd
if __name__ == '__main__':
    hp, kind, seg, out, th = sys.argv[1:6]; sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); from fit import nw; t0 = time.time()
    from qlib.data.dataset import DatasetH; from qlib.log import set_global_logger_level; set_global_logger_level(logging.ERROR)
    h = pickle.load(open(hp, 'rb')); a, b, c, d, e, f = seg.split(','); ds = DatasetH(handler=h, segments=dict(train=(a, b), valid=(c, d), test=(e, f)))
    if kind == 'linear': from qlib.contrib.model.linear import LinearModel; m = LinearModel(estimator='ols')
    else:
        from qlib.contrib.model.double_ensemble import DEnsembleModel
        m = DEnsembleModel(base_model='gbm', loss='mse', num_models=3, enable_sr=True, enable_fs=True, alpha1=1, alpha2=1, bins_sr=10, bins_fs=5, decay=0.5, sample_ratios=[0.8, 0.7, 0.6, 0.5, 0.4], sub_weights=[1, 1, 1], epochs=28, colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210, num_threads=int(th), verbosity=-1)
    with contextlib.redirect_stdout(io.StringIO()): m.fit(ds)
    p = m.predict(ds); y = ds.prepare('test', col_set='label', data_key='infer').iloc[:, 0]; J = pd.concat([p.rename('p'), y.rename('y')], axis=1); J.index.names = ['datetime', 'instrument']; K = J.dropna()
    g = K.groupby(level=0); ic = g.apply(lambda x: x.p.corr(x.y)); ric = g.apply(lambda x: x.p.corr(x.y, method='spearman'))
    print(f"{hp.split('/')[-1]} {kind} test {e}..{f}: IC {ic.mean():.4f} (t {nw(ic):.2f}) | RankIC {ric.mean():.4f} (t {nw(ric):.2f}) | days {len(ic)} | {time.time()-t0:.0f}s", flush=True); pickle.dump(dict(J=J, ic=ic, ric=ric), open(out, 'wb'))
