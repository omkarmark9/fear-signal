"""Published recipe, rolled forward a year at a time: train Y-9..Y-3, validate Y-2..Y-1, predict Y. Trained on S&P 500 members only;
the same trees also score our 134 names. roll.py <sp handler> <ai handler> <l1|l20|drop> <years> <out.pkl> <threads> [usy dir]"""
import sys, time, pickle, warnings, logging; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd, lightgbm as lgb
P = dict(objective='mse', colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210, verbosity=-1, seed=0)   # as published
def flat(h, key):                                     # qlib handler -> features (float32) and label
    D = getattr(h, key); return D['feature'], D['label'].iloc[:, 0]
if __name__ == '__main__':
    sp, ai, kind, years, out, th = sys.argv[1:7]; P['num_threads'] = int(th); t0 = time.time()
    h = pickle.load(open(sp, 'rb')); X, yr_raw = flat(h, '_infer'); yl = h._learn['label'].iloc[:, 0].reindex(X.index); dt = X.index.get_level_values(0); names = list(X.columns)
    g = pickle.load(open(ai, 'rb')); Xa, ya = flat(g, '_infer'); da = Xa.index.get_level_values(0); assert list(Xa.columns) == names
    if kind == 'drop':                                # next session's low at least 3 usual moves below today's close
        import os; u = sys.argv[7]; cal = pd.to_datetime(open(u + '/calendars/day.txt').read().split()); cols = {}
        for n in sorted(set(X.index.get_level_values(1)) | set(Xa.index.get_level_values(1))):
            r = {}
            for c in ('close', 'low'): a = np.fromfile(f'{u}/features/{n.lower()}/{c}.day.bin', '<f'); r[c] = pd.Series(a[1:], cal[int(a[0]):int(a[0]) + len(a) - 1])
            lr = np.log(r['close']).diff(); s = 1.4826 * lr.abs().rolling(126, min_periods=100).median(); x = np.log(r['close'] / r['low'].shift(-1)) / s; cols[n] = (x >= 3).astype(float).where(x.notna() & (s > 0))
        L = pd.DataFrame(cols).stack(); L.index.names = X.index.names; yl = L.reindex(X.index); yr_raw = yl; ya = L.reindex(Xa.index); P['objective'] = 'binary'
    emb = {'l1': 5, 'l20': 35, 'drop': 5}[kind]; xv = X.values; keep, keepa, info = [], [], {}
    for Y in map(int, years.split(',')):
        t1 = time.time(); cut = lambda y: pd.Timestamp(f'{y}-12-31') - pd.Timedelta(days=emb)
        tr = (dt >= f'{Y-9}-01-01') & (dt <= cut(Y - 3)) & yl.notna().values; va = (dt >= f'{Y-2}-01-01') & (dt <= cut(Y - 1)) & yl.notna().values; te = (dt >= f'{Y}-01-01') & (dt <= f'{Y}-12-31')
        dtr = lgb.Dataset(xv[tr], label=yl.values[tr], free_raw_data=True); dva = lgb.Dataset(xv[va], label=yl.values[va], reference=dtr)
        m = lgb.train(P, dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
        keep.append(pd.DataFrame({'p': m.predict(xv[te], num_iteration=m.best_iteration), 'y': yr_raw.values[te]}, index=X.index[te]))
        ta = (da >= f'{Y}-01-01') & (da <= f'{Y}-12-31'); keepa.append(pd.DataFrame({'p': m.predict(Xa.values[ta], num_iteration=m.best_iteration), 'y': ya.values[ta]}, index=Xa.index[ta]))
        imp = pd.Series(m.feature_importance('gain', iteration=m.best_iteration), [str(n) for n in names]); info[Y] = dict(trees=m.best_iteration, top=imp.nlargest(6).index.tolist(), rows=int(tr.sum()))
        print(f'{kind} {Y}: trained on {tr.sum():,} rows, stopped at {m.best_iteration} trees, leans on {info[Y]["top"]}, {time.time()-t1:.0f}s', flush=True)
    pickle.dump(dict(sp=pd.concat(keep), ai=pd.concat(keepa), info=info), open(out, 'wb')); print(kind, 'done', f'{time.time()-t0:.0f}s')
