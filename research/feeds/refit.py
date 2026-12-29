"""Model 1's sharp-drop odds and 5-day swing with its settings fitted on earlier years only: for each test year Y, fit to the end of Y-1 and
replay every day.
Uses the repo's own model code. refit.py <work dir>  (from the repository root; writes q_refit.pkl)"""
import sys, json, time, pickle, numpy as np, pandas as pd
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from fearsignal import data, features, model as mdl, frozen
from fearsignal.pipeline import model_from_dict
from fearsignal.trading import sizing
D = sys.argv[1]; t0 = time.time(); Z = pickle.load(open(f'{D}/prep.pkl', 'rb')); idx, tick, q = Z['idx'], Z['tick'], Z['q']; panel = data.load_v3_estimation_panel(); obs = features.compute(panel).obs
fr = lambda a: pd.DataFrame(a, index=obs.dates, columns=list(obs.tickers)).reindex(index=idx, columns=tick)
def replay(m, z0):
    s = mdl.compute_signal(m, obs, None, None, z0); q_ = fr(s.q_next)
    return q_, sizing.unscaled_sigma_tilde(Z['sig'].where(q_.notna()), *(fr(s.alpha[:, :, k]) for k in range(3)), [], 5, m.A, m.emission.s)
spec = json.loads(frozen.FROZEN_V3_PATH.read_text()); S1 = next(c for c in mdl.CANDIDATES if c.name.startswith('S1'))
q0, s0 = replay(model_from_dict(spec['stock_model']), spec['dev_zero_rate'])
print('check: the frozen settings give back the published odds, largest gap %.4f, and the 5-day swing, largest gap %.2f%%' % (float((q0 - q).abs().max().max()), 100 * float((s0 / Z['st5'] - 1).abs().max().max())), flush=True)
V = {}
for Y in (2025, 2026):
    o = features.compute(panel.slice(end=pd.Timestamp(f'{Y-1}-12-31'))).obs; m = mdl.fit_stock_model(S1, o, n_random=2, seed=0); V[Y] = replay(m, mdl.zero_rate(o))
    print(f'{Y}: fitted on data to {Y-1}-12-31, state sizes {np.round(m.emission.s, 2)}, {time.time()-t0:.0f}s', flush=True)
pickle.dump(V, open(f'{D}/q_refit.pkl', 'wb'))
