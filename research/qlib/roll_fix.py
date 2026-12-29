"""Corrected rerun. For each test window: LightGBM with the published settings and several seeds, plus Qlib's published Linear settings.
roll_fix.py <handler.pkl> <l1|l20> <21|17> <seeds, comma separated> <out.pkl> <threads> [handler of a second list to score with the same models]
21 = test years 2021..2026, each trained on Y-9..Y-3 and stopped on Y-2..Y-1; 17 = the published dates (2008-14, 2015-16, test 2017-01 to 2020-10)."""
import sys, time, pickle, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd, lightgbm as lgb
P = dict(objective='mse', colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210, verbosity=-1)   # as published
def linear_fit(A, z):                                 # Qlib's Linear: features to robust z-scores clipped at 3, blanks to 0, label = daily rank, least squares
    K = A.shape[1]; med = np.array([np.nanmedian(A[:, j]) if np.isfinite(A[:, j]).any() else 0. for j in range(K)]); mad = np.array([np.nanmedian(np.abs(A[:, j] - med[j])) if np.isfinite(A[:, j]).any() else 0. for j in range(K)]) + 1e-12
    s = mad * 1.4826; XX, Xy = np.zeros((K, K)), np.zeros(K)
    for i in range(0, len(A), 50000): B = np.nan_to_num(np.clip((A[i:i + 50000] - med) / s, -3, 3).astype('float64')); XX += B.T @ B; Xy += B.T @ z[i:i + 50000]
    w, U = np.linalg.eigh(XX); k = w > w.max() * 1e-10; return med, s, U[:, k] @ ((U[:, k].T @ Xy) / w[k])
def linear_predict(A, m): return np.concatenate([np.nan_to_num(np.clip((A[i:i + 50000] - m[0]) / m[1], -3, 3).astype('float64')) @ m[2] for i in range(0, len(A), 50000)])
if __name__ == '__main__':
    hp, kind, win, seeds, out, th = sys.argv[1:7]; P['num_threads'] = int(th); t0 = time.time(); seeds = [int(x) for x in seeds.split(',')]
    h = pickle.load(open(hp, 'rb')); I = h._infer; idx = I.index; names = [str(c) for c in I['feature'].columns]; X = I['feature'].to_numpy(dtype='float32'); raw = I['label'].iloc[:, 0].copy(); z = h._learn['label'].iloc[:, 0].reindex(idx).values; del h, I
    X2 = None
    if len(sys.argv) > 7: h = pickle.load(open(sys.argv[7], 'rb')); I2 = h._infer; assert [str(c) for c in I2['feature'].columns] == names; X2 = I2['feature'].to_numpy(dtype='float32'); y2 = I2['label'].iloc[:, 0].values; id2 = I2.index; d2 = id2.get_level_values(0); del h, I2
    dt = idx.get_level_values(0); rk = ((raw.groupby(level=0).rank(pct=True) - .5) * 3.46).values; emb = pd.Timedelta(days={'l1': 5, 'l20': 35}[kind]); D = lambda s: pd.Timestamp(s); info, keep, keep2 = [], [], []; print('loaded', X.shape, f'{time.time()-t0:.0f}s', flush=True)
    jobs = [(Y, f'{Y-9}-01-01', f'{Y-3}-12-31', f'{Y-2}-01-01', f'{Y-1}-12-31', f'{Y}-01-01', f'{Y}-12-31') for Y in range(2021, 2027)] if win == '21' else [(2017, '2008-01-01', '2014-12-31', '2015-01-01', '2016-12-31', '2017-01-01', '2020-10-30')]
    for Y, a, b, c, d, e, f in jobs:
        t1 = time.time(); pick = lambda lo, hi, y: np.flatnonzero((dt >= lo) & (dt <= hi) & np.isfinite(y)); tr = pick(a, D(b) - emb, z); va = pick(c, D(d) - emb, z); te = np.flatnonzero((dt >= e) & (dt <= f)); R = pd.DataFrame({'y': raw.values[te]}, index=idx[te]); Xt = X[te]
        A = X[tr]; m = linear_fit(A, rk[tr]); R['linear'] = linear_predict(Xt, m)
        if X2 is not None: t2 = np.flatnonzero((d2 >= e) & (d2 <= f)); R2 = pd.DataFrame({'y': y2[t2]}, index=id2[t2]); X2t = X2[t2]; R2['linear'] = linear_predict(X2t, m); keep2.append(R2)
        dtr = lgb.Dataset(A, label=z[tr], free_raw_data=False).construct(); dva = lgb.Dataset(X[va], label=z[va], reference=dtr).construct(); base = float(np.mean((z[va] - z[tr].mean()) ** 2)); best = {}
        for s in seeds:
            g = lgb.train(dict(P, seed=s), dtr, num_boost_round=1000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]); R[f'lgb{s}'] = g.predict(Xt, num_iteration=g.best_iteration)
            if X2 is not None: R2[f'lgb{s}'] = g.predict(X2t, num_iteration=g.best_iteration)
            best[s] = (g.best_iteration, 1e4 * (1 - g.best_score['valid_0']['l2'] / base))
        keep.append(R); info.append((Y, len(tr), best)); print(f'{kind} {Y}: {len(tr):,} training rows; trees and gain on the stopping years against a constant guess (parts per 10,000):', {s: (n, round(v, 1)) for s, (n, v) in best.items()}, f'{time.time()-t1:.0f}s', flush=True); del A, dtr, dva
    pickle.dump(dict(pred=pd.concat(keep), info=info, second=pd.concat(keep2) if keep2 else None), open(out, 'wb')); print('done', f'{time.time()-t0:.0f}s')
