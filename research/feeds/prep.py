"""Build aligned (date x ticker) arrays. Origin t, target session t+1. Scratch only."""
import sys, glob, time, pickle, numpy as np, pandas as pd, concurrent.futures as cf
sys.path.insert(0, '.'); sys.path.insert(0, 'src')
import research.live.fit_layers as FL
D = sys.argv[1]; t0 = time.time()
v = FL.v3_tables(); tick = v['tickers']; ins = pd.read_csv('outputs/v3/stock_fear_v3_insample.csv.gz', parse_dates=['date'])
E0 = pd.DataFrame(False, index=pd.DatetimeIndex(sorted(ins.date.unique())), columns=tick)
I = FL.v1_inputs(v, E0); idx = I['idx']                                  # the model's own returns and yardstick
from fearsignal import data, features
feat = features.compute(data.load_v3_estimation_panel())
sig = pd.DataFrame(feat.sigma, index=idx, columns=tick)
P = pd.read_parquet(f'{D}/ohlcv.parquet'); P['date'] = pd.to_datetime(P.date)
W = {c: P.pivot(index='date', columns='ticker', values=c).reindex(index=idx, columns=tick) for c in ('open', 'high', 'low', 'close', 'adj_close', 'volume')}
f = W['adj_close'] / W['close']; O, H, L, C = W['open'] * f, W['high'] * f, W['low'] * f, W['adj_close']
bad = (O > H * 1.0005) | (O < L * 0.9995) | (O <= 0); O = O.mask(bad)
Cp = C.ffill().shift(1).where(C.notna())
d = np.log(Cp / L).clip(lower=0) / sig; g = np.log(Cp / O) / sig; further = np.log(O / L).clip(lower=0) / sig
xs = ins.pivot(index='date', columns='ticker', values='x').reindex(index=idx, columns=tick)
chk = (d.clip(upper=xs.max().max()) - xs).abs()
print('check: rebuilt drop size vs the model\'s x -> max gap %.5f on %d stock-days | sharp-drop flags that differ: %d | bad opens masked %d' % (chk.max().max(), chk.count().sum(), int((((d >= 3) != (xs >= 3)) & xs.notna()).sum().sum()), int(bad.sum().sum())))
o = np.log(O / Cp); rs = np.log(H / C) * np.log(H / O) + np.log(L / C) * np.log(L / O); vr = o ** 2 + rs
e = pd.read_parquet(f'{D}/earn.parquet'); R = pd.DataFrame(False, index=idx, columns=tick); n = 0
for tk, st in zip(e.ticker, e.stamp):
    if tk not in R.columns: continue
    day = pd.Timestamp(st.date()); k = idx.searchsorted(day, side='right' if st.hour >= 16 else 'left')
    if 0 < k < len(idx) and idx[0] <= day <= idx[-1]: R.iat[k, R.columns.get_loc(tk)] = True; n += 1
def rd(p):
    day = pd.Timestamp(p[-12:-4]); out = []
    for l in open(p):
        a = l.split('|')
        if len(a) >= 5 and a[1] in S: out.append((day, a[1], float(a[2]), float(a[4])))
    return out
S = set(tick)
with cf.ProcessPoolExecutor() as ex: rows = [r for x in ex.map(rd, sorted(glob.glob(f'{D}/finra/*.txt')), chunksize=40) for r in x]
F = pd.DataFrame(rows, columns=['date', 'ticker', 'short', 'total']); share = F.assign(s=F.short / F.total).pivot(index='date', columns='ticker', values='s').reindex(index=idx, columns=tick)
vix = pd.read_parquet(f'{D}/vix.parquet').reindex(idx).ffill()
piv = lambda c: ins.pivot(index='date', columns='ticker', values=c).reindex(index=idx, columns=tick)
pickle.dump(dict(idx=idx, tick=tick, sig=sig, r=I['r'], el=I['el'], st5=I['st'][5], kap5=I['kappa'][5], q=piv('q_next'), d=d, g=g, further=further, vr=vr, O=O, C=C, V=W['volume'], R=R, share=share, vix=vix), open(f'{D}/prep.pkl', 'wb'))
print('panel', idx[0].date(), idx[-1].date(), len(idx), 'x', len(tick), '| report sessions placed', n, '| short-share stock-days', int(share.notna().sum().sum()), '| %.0fs' % (time.time() - t0))
hit = (d >= 3) & R; print('sharp drops on report sessions: %.1f%% (add-on\'s figure: 33.5%%)' % (100 * hit.sum().sum() / (R & d.notna()).sum().sum()))
