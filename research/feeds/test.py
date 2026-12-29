import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
D = sys.argv[1]; Z = pickle.load(open(f'{D}/prep.pkl', 'rb')); idx, tick, sig, r, q, d, g, R, C, O, V = (Z[k] for k in ('idx', 'tick', 'sig', 'r', 'q', 'd', 'g', 'R', 'C', 'O', 'V'))
past = pickle.load(open(f'{D}/q_refit.pkl', 'rb'))   # model 1's odds and 5-day swing with its settings fitted before each test year (refit.py)
S2 = sig ** 2; lg = lambda p: np.log(p / (1 - p)); T, N = sig.shape; day = np.repeat(np.arange(T), N); nm = np.tile(np.arange(N), T)
wide = lambda s: pd.DataFrame(np.repeat(np.asarray(s, float)[:, None], N, 1), index=idx, columns=tick)
def nw(x, L):
    x = np.asarray(x, float); n = len(x); u = x - x.mean(); s = u @ u / n + 2 * sum((1 - k / (L + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, L + 1)); return x.mean() / np.sqrt(s / n)
def logit_fit(X, y):
    th = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-(X @ th))); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(len(th)); st = np.linalg.solve(H, X.T @ (y - p) - 1e-6 * th); th += st
        if abs(st).max() < 1e-9: break
    return th
def qlike_fit(X, y):
    th = np.zeros(X.shape[1]); th[0] = np.log(y.mean())
    if X.shape[1] > 1: th[:2] = 0, 1
    f = lambda t: np.mean(y * np.exp(-(X @ t)) + X @ t)
    for _ in range(200):
        z = y * np.exp(-(X @ th)); st = np.linalg.solve((X * z[:, None]).T @ X / len(y) + 1e-9 * np.eye(len(th)), X.T @ (1 - z) / len(y)); a = 1.0
        while f(th - a * st) > f(th) + 1e-12 and a > 1e-4: a /= 2
        th = th - a * st
        if abs(a * st).max() < 1e-10: break
    return th
yr = idx.year.to_numpy()
def run(kind, y, base, extra, tgt_last, mask, L, cand_one=None):
    """tgt_last: index of the last session the target touches, per row's day. Returns daily gains and predictions."""
    out = []; last = tgt_last[day]; ly_ = np.where(last < T, yr[np.minimum(last, T - 1)], 0); fy_ = np.where(day + 1 < T, yr[np.minimum(day + 1, T - 1)], 0)
    for Yt in (2025, 2026):
        M, E = ([np.asarray(a[Yt] if isinstance(a, dict) else a, float).ravel() for a in g_] for g_ in (base, extra)); Y = np.asarray(y, float).ravel(); ok = np.isfinite(Y) & np.asarray(mask).ravel() & (last < T)
        for a in M + E: ok &= np.isfinite(a)
        one = np.ones(ok.sum()); XB = np.column_stack([one] + [a[ok] for a in M]); XC = np.column_stack([XB] + [a[ok] for a in E]); Yo = Y[ok]; dd = day[ok]; ly, fy = ly_[ok], fy_[ok]; tr, te = ly < Yt, (fy == Yt)
        if kind == 'logit':
            pb, pc = (np.clip(1 / (1 + np.exp(-(X[te] @ logit_fit(X[tr], Yo[tr])))), 1e-6, 1 - 1e-6) for X in (XB, XC)); y1 = Yo[te]; p0 = Yo[tr].mean()
            ls = lambda p: -(y1 * np.log(p) + (1 - y1) * np.log(1 - p)); o = dict(b=ls(pb), c=ls(pc), k=ls(np.full(len(y1), p0)), pb=pb, pc=pc)
        else:
            tb, tc = qlike_fit(XB[tr], Yo[tr]), qlike_fit(XC[tr], Yo[tr]); y1 = Yo[te]; fb, fc = XB[te] @ tb, XC[te] @ tc; k = np.log(Yo[tr].mean()); ql = lambda f: y1 * np.exp(-f) - np.log(y1) + f - 1
            o = dict(b=ql(fb), c=ql(fc), k=ql(np.full(len(y1), k)), pb=fb, pc=fc)
        out.append(pd.DataFrame(dict(o, y=y1, day=dd[te], nm=nm[ok][te], yr=Yt)))
    A = pd.concat(out); dl = (A.b - A.c).groupby(A.day).mean(); y25 = yr[np.minimum(dl.index + 1, T - 1)]
    return A, dict(rows=len(A), days=len(dl), t=nw(dl, L), g25=dl[y25 == 2025].mean(), g26=dl[y25 == 2026].mean(), t25=nw(dl[y25 == 2025], L), t26=nw(dl[y25 == 2026], L), skill_base=1 - A.b.mean() / A.k.mean(), skill_new=1 - A.c.mean() / A.k.mean())
def top5(A, col, w=5):
    X = A.sort_values(['day', col], ascending=[True, False]).groupby('day').head(w); return X.y.mean()
nx = lambda a: a.shift(-1)
t1, t5 = np.arange(T) + 1, np.arange(T) + 5
Rn = nx(R.astype(float)); lq = {Y: lg(past[Y][0]) for Y in past}; drop = (nx(d) >= 3).astype(float).where(nx(d).notna()); gn = nx(g); med = wide(gn.median(axis=1)); far = (nx(Z['further']) >= 2).astype(float).where(nx(Z['further']).notna())
R5 = sum(R.astype(float).shift(-k).fillna(0) for k in range(1, 6)).clip(upper=1); rv5 = sum((r ** 2).shift(-k) for k in range(1, 6)); rv5 = rv5.where(rv5 > 0); lF = {Y: np.log((Z['kap5'] * past[Y][1]) ** 2) for Y in past}
start = pd.DataFrame(np.repeat((idx >= '2023-07-07')[:, None], N, 1), index=idx, columns=tick); inq = q.notna() & start
def wins(a, s2): return [np.log(a.rolling(w, min_periods=max(1, int(.8 * w))).mean() + .01 * s2) - np.log(s2) for w in (1, 5, 21)]
s1 = nx(sig) ** 2; s1 = s1.where(s1.notna(), S2)
rng_, c2c = wins(Z['vr'], S2), wins(r ** 2, S2); vol = [np.log(V / V.shift(1).rolling(20, min_periods=15).mean()), np.log(V.rolling(5, min_periods=4).mean() / V.rolling(60, min_periods=45).mean())]
vol = [a.replace([np.inf, -np.inf], np.nan) for a in vol]
sh = Z['share']; m60, s60 = sh.shift(1).rolling(60, min_periods=45).mean(), sh.shift(1).rolling(60, min_periods=45).std(); z1 = (sh - m60) / s60; m6, s6 = sh.shift(5).rolling(60, min_periods=45).mean(), sh.shift(5).rolling(60, min_periods=45).std(); z5 = (sh.rolling(5, min_periods=4).mean() - m6) / s6
vx = [wide(np.log(Z['vix']['^VIX'])), wide(np.log(Z['vix']['^VIX'] / Z['vix']['^VIX3M']))]
gf = [gn.clip(lower=0), gn.clip(upper=0), med.clip(lower=0), med.clip(upper=0)]
res = {}; keep = {}
def go(name, *a, **k): keep[name], res[name] = run(*a, **k)
not3 = inq & (gn < 3)
go('T1 opening price -> drop (g<3)', 'logit', drop, [lq, Rn], gf, t1, not3, 5)
go('T1 opening price -> 2+ further after the open', 'logit', far, [lq, Rn], gf, t1, inq, 5)
for nme, fe in (('T2 daily ranges', rng_), ('C2 control: closes only', c2c), ('T3 volume', vol), ('T4 off-exchange share', [z1, z5]), ('T5 VIX', vx)):
    go(nme + ' -> drop', 'logit', drop, [lq, Rn], fe, t1, inq, 5)
    go(nme + ' -> 5-day swing', 'qlike', rv5, [lF, R5], fe, t5, inq, 10)
go('T2 over C2 -> 5-day swing', 'qlike', rv5, [lF, R5] + c2c, rng_, t5, inq, 10)
print(f"{'test':47s} {'t':>6s} {'gain25':>9s} {'gain26':>9s} {'t25':>6s} {'t26':>6s} {'skill now':>9s} {'skill new':>9s}  verdict")
for k, v in res.items():
    ok = v['t'] >= 3 and v['g25'] > 0 and v['g26'] > 0
    print(f"{k:47s} {v['t']:6.2f} {v['g25']:9.5f} {v['g26']:9.5f} {v['t25']:6.2f} {v['t26']:6.2f} {v['skill_base']:9.3%} {v['skill_new']:9.3%}  {'PASS' if ok else '-'}")
# direction of T4
ret = (C.shift(-5) / O.shift(-1) - 1).where(inq); rk = z5.where(ret.notna()).rank(axis=1, pct=True); ls = (ret.where(rk > .8).mean(axis=1) - ret.where(rk <= .2).mean(axis=1)).dropna(); ls = ls[ls.index >= '2025-01-01']; yy = ls.index.year
print('T4 DIRECTION top-bottom fifth, next 5 sessions: %+.2f%% t %.2f | ' % (100 * ls.mean(), nw(ls, 10)) + ' '.join('%d %+.2f%% (t %.1f)' % (y, 100 * ls[yy == y].mean(), nw(ls[yy == y], 10)) for y in sorted(set(yy))))
A = keep['T1 opening price -> drop (g<3)']; F = keep['T1 opening price -> 2+ further after the open']
print('\nTop-5 list hit rate, names not already down 3 at the open: now %.1f%%, with opening price %.1f%%, base rate %.1f%%' % (100 * top5(A, 'pb'), 100 * top5(A, 'pc'), 100 * A.y.mean()))
print('Top-5 list, falls 2+ more usual moves after the open:      now %.1f%%, with opening price %.1f%%, base rate %.1f%%' % (100 * top5(F, 'pb'), 100 * top5(F, 'pc'), 100 * F.y.mean()))
for k in ('T2 daily ranges -> 5-day swing', 'C2 control: closes only -> 5-day swing', 'T5 VIX -> 5-day swing'):
    B = keep[k]; m = lambda f: np.exp(np.median(np.abs(.5 * (np.log(B.y) - B[f]) - np.median(.5 * (np.log(B.y) - B[f]))))) - 1
    print('typical miss of the 5-day swing, %-42s now %.1f%%, new %.1f%%' % (k, 100 * m('pb'), 100 * m('pc')))
pickle.dump((res, keep), open(f'{D}/res.pkl', 'wb'))
