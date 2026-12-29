"""Extra, not in the plan: DoubleEnsemble, Qlib's best published model on these features, 2017 to Oct 2020, in the corrected simulator (one seed, trained on
Qlib's own member list). dens_fix.py <us_dens.pkl> <yahoo.pkl> <qlib us dir> <corrected membership file>"""
import sys, pickle, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd; sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); from sim2 import *; from score_fix import closes, f
J = pickle.load(open(sys.argv[1], 'rb'))['J']; J.index = J.index.set_names(['d', 's']); P = J.p.unstack().sort_index(); Y = pickle.load(open(sys.argv[2], 'rb')); C, cal = closes(sys.argv[3])
for t, d, true in (('ETN', '2019-08-15', .0096), ('LYB', '2019-01-14', -.0034)): c = C[t]; i = c.index.get_loc(pd.Timestamp(d)); c.iloc[:i] *= c.iloc[i] / c.iloc[i - 1] / (1 + true); j = P.index.searchsorted(pd.Timestamp(d)); P.iloc[j:j + 60, P.columns.get_loc(t)] = np.nan
M = pd.read_csv(sys.argv[4], sep='\t', header=None, names=['s', 'a', 'b'], parse_dates=['a', 'b'], keep_default_na=False); K = pd.DataFrame(False, P.index, P.columns)
for r in M.itertuples():
    if r.s in K.columns: K.loc[(K.index >= r.a) & (K.index <= r.b), r.s] = True
R = rets(pd.DataFrame(C), cal); P = P.where(K); print('names a day', round(P.notna().sum(axis=1).mean()), P.index[0].date(), P.index[-1].date()); n = pd.concat([(lambda b: b.gross - b.traded * .0002)(daily(P, R[P.columns], 50, 5, 0., s)) for s in range(3)], axis=1).mean(axis=1); l = equal(P, R).reindex(n.index)
print('DoubleEnsemble, 1-day, 2017 to Oct 2020: list', f(n - l, 5), '|', ' | '.join(f"{k} {f(n - Y[k]['Adj Close'].pct_change().reindex(n.index), 5)}" for k in ('SPY', 'QQQ')))
