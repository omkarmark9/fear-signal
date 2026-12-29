"""The corrected simulator. Real holdings in dollars: they drift with prices, every trade costs money, and nothing is re-levelled for free.
A score at the close of day t is traded at the close of day t+1. Results are filed under the day the money was made."""
import numpy as np, pandas as pd
def nw(x, L):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x); u = x - x.mean(); s = u @ u / n
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(s / n)
def rets(C, cal):
    """Daily returns from closing prices; a name whose prices stop (bought out, failed) earns nothing after its last one."""
    return C.reindex(cal).pct_change(fill_method=None)
def daily(P, R, k=50, n=5, cost=.0002, seed=0):
    """Qlib's rule: hold the top k, each day sell the n worst of holdings plus candidates and split the cash over the new names.
    P: scores (signal day x name), R: returns on the same calendar with at least two more days. Names without a score are sold first."""
    rng = np.random.default_rng(seed); cal, cols = R.index, P.columns; r = R[cols].values; at = cal.get_indexer(P.index); p = P.values + rng.random(P.shape) * 1e-12; v = {}; out = []
    for t, i in enumerate(at):                       # i = signal day, i+1 = trade day, i+2 = day the money is made
        if i + 2 >= len(cal): break
        if t: 
            for h in v: v[h] *= 1 + (r[i + 1, h] if np.isfinite(r[i + 1, h]) else 0)    # drift to the trade: the day before was i+1's return
        s = p[t]; ok = np.isfinite(s) & np.isfinite(r[i + 1]); tot = sum(v.values()) if v else 1.; order = [j for j in np.argsort(-np.where(ok, s, -np.inf)) if ok[j]]; traded = 0.
        if not v: v = {j: tot / k for j in order[:k]}; traded = tot
        else:
            sc = lambda j: s[j] if ok[j] else -np.inf; gone = [h for h in v if not ok[h]]; want = max(n, len(gone)); cand = [j for j in order if j not in v][:want + k - len(v)]; comb = sorted(list(v) + cand, key=lambda j: -sc(j)); low = set(comb[-want:]) | set(gone)
            sell = [h for h in v if h in low]; cash = sum(v[h] for h in sell); buy = cand[:len(sell) + k - len(v)]
            for h in sell: del v[h]
            if buy and cash > 0:
                for j in buy: v[j] = cash / len(buy)
                traded = 2 * cash
        fee = traded * cost; tot0 = sum(v.values()); x = sum(v[h] * (r[i + 2, h] if np.isfinite(r[i + 2, h]) else 0) for h in v) / tot0
        out.append((cal[i + 2], x, traded / tot0, x - fee / tot0, len(v)))
    return pd.DataFrame(out, columns=['date', 'gross', 'traded', 'net', 'n']).set_index('date')
def batches(P, R, k=50, H=20, cost=.0002, seed=0):
    """H separate pots. Each day one pot is moved into that day's top k (k=None: the whole list), equal amounts, and then left alone for H sessions."""
    rng = np.random.default_rng(seed); cal, cols = R.index, P.columns; r = np.nan_to_num(R[cols].values); live = np.isfinite(R[cols].values); at = cal.get_indexer(P.index); p = P.values + rng.random(P.shape) * 1e-12; N = len(cols); G = np.zeros((H, N)); out = []
    for t, i in enumerate(at):
        if i + 2 >= len(cal): break
        if t: G *= 1 + r[i + 1]
        ok = np.isfinite(p[t]) & live[i + 1]; b = t % H; old = G[b].copy(); money = old.sum() if t >= H else 1.
        if k: q = np.argsort(-np.where(ok, p[t], -np.inf))[:min(k, ok.sum())]
        else: q = np.flatnonzero(ok)
        new = np.zeros(N); new[q] = money / len(q); traded = np.abs(new - old).sum(); G[b] = new; tot = G.sum(); x = (G * r[i + 2]).sum() / tot
        out.append((cal[i + 2], x, traded / tot, x - traded * cost / tot, (G.sum(0) > 0).sum()))
    return pd.DataFrame(out, columns=['date', 'gross', 'traded', 'net', 'n']).set_index('date').iloc[H:]
def equal(P, R):
    """The list itself: the plain average of every name with a score, put back to equal amounts every day at no cost."""
    cal = R.index; at = cal.get_indexer(P.index); r = R[P.columns].values; m = np.isfinite(P.values); d, x = [], []
    for t, i in enumerate(at):
        if i + 2 < len(cal): a = r[i + 2][m[t]]; a = a[np.isfinite(a)]; d.append(cal[i + 2]); x.append(a.mean() if len(a) else np.nan)
    return pd.Series(x, pd.DatetimeIndex(d))
