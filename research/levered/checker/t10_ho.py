"""Independent checker, part 2 items (2)-(3): the R1-family finalist T10-mix-X2_a10b10-K1 on HOLDOUT, own code (no
team engine import). From PREREG 7.1-7.6, 10, 12:
- R1 events 2022-02-01..2026-11-27 (close-to-close fall <= -10% on adjusted closes; mean raw close x volume over
  sessions -20..-1 >= $1B; QQQ session-0 return > -2%; no earnings report on session 0 or -1); universe = underlyings
  of +2x long funds with own prices. Sessions = SPY dates from 2022-01-03; window end WEND = 2026-11-27.
- R1 X0 stock trades: buy the signal close, sell the close 5 sessions later (or WEND), 5 bp per side.
- T10 sizing at signal i: prior = R1 X0 stock trades with exit < i; >= 12 non-chaining 5-session episodes;
  v = 252 x EWMA(0.94) var of simple returns at close i (seed = mean of the first 20 squared returns);
  t = episode t of prior R; lam = t^2/(1+t^2); m = lam x 252 x sum log(1+R)/sum h + v/2; e = Kelly frontier
  (phi 0.5, K2 0.118, cap 2); wS = min(e,1) (e<=1) or 2-e; wF = max(e-1,0).
- X2 a10b10 stock leg: target E exp(s sqrt5), stop E exp(-s sqrt5), s = sqrt(EWMA var at entry); max hold 10.
  K1 resting orders (open gap fills at the open; same bar -> stop first); K2 close only; K3 open and close.
- C1 = time exit at the rule's own hold; C2 = 200 permutations of the hold vector (seed 20261215), mid-rank
  percentile; C3 = 20 random entries per trade (with replacement, seed 20261215) from the name's eligible sessions
  (close exists, mean DV over -20..-1 >= $1B, not an earnings session, i < WEND) in the same quarter, sized by T10.
- Main H0: per-episode mean of log(1+R) - mean log(1+R_C3) <= 0; exit H0: per-episode mean of log(1+R) - log(1+R_C1).
Usage: python -I t10_ho.py DATA_DIR PAIRS EARNINGS TEAM_T10_DIR OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd
from scipy import stats

data_dir, pairs_path, earn_path, team_dir, out_json = sys.argv[1:6]
fr = []
for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet"):
    fr.append(pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]))
P = pd.concat(fr); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2026-11-27")]
pairs = pd.read_csv(pairs_path)
pairs["underlying"] = pairs["underlying"].astype(str).str.replace(".", "-", regex=False)
L2 = pairs[(pairs.direction == "long") & (pairs.leverage == 2.0)]
have = set(P.ticker.unique())
names = sorted(u for u in set(L2.underlying) if u in have)
pairs["ftd"] = pd.to_datetime(pairs.first_trade_date, errors="coerce")
_lc = pd.to_datetime(pairs.leverage_change_date.astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0], errors="coerce")
_eff = pairs.ftd.copy(); _chg = pairs.prior_leverage.notna() & _lc.notna()
_eff[_chg & _eff.notna()] = np.maximum(_eff[_chg & _eff.notna()], _lc[_chg & _eff.notna()])
_eff[_chg & pairs.ftd.isna()] = _lc[_chg & pairs.ftd.isna()]
pairs["eff"] = _eff; pairs["last"] = pd.to_datetime(pairs.closure_last_trade_date, errors="coerce")
L2 = pairs[(pairs.direction == "long") & (pairs.leverage == 2.0)]
NAMED = {"MU": "MUU", "NVDA": "NVDL", "TSM": "TSMX", "ALAB": "LABX", "CRDO": "CRDU", "CBRS": "CBRX", "ANT": "ANUU"}
_first = P.dropna(subset=["adj_close"]).groupby("ticker").date.min()
prim = {}
for u, g in L2.groupby("underlying"):
    c = g[g.ticker.isin(have)].copy()
    if NAMED.get(u) in set(c.ticker):
        prim[u] = NAMED[u]; continue
    if c.empty:
        prim[u] = None; continue
    c["_s"] = c.eff.fillna(c.ticker.map(_first))
    prim[u] = c.sort_values(["_s", "aum_usd"], ascending=[True, False], na_position="last").ticker.iloc[0]
FUNDS = sorted(f for f in prim.values() if f)
P = P[P.ticker.isin(set(names) | set(FUNDS) | {"SPY", "QQQ", "^VIX"})].copy()
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "SPY", "date"].unique()))
WEND = len(cal) - 1
HO0 = int(np.flatnonzero(cal >= "2025-07-01")[0])
fac = P.adj_close / P.close
dvol = P.close * P.volume
for c in ("open", "high", "low"):
    P[c] = P[c] * fac
P["close"] = P.adj_close
P["dv"] = dvol
pv = {c: P.pivot(index="date", columns="ticker", values=c).reindex(cal) for c in ("open", "high", "low", "close", "dv")}
C = pv["close"]
ret = C / C.shift(1) - 1
dvm = pv["dv"].shift(1).rolling(20, min_periods=20).mean()
vix = C["^VIX"].to_numpy()
E = pd.read_parquet(earn_path, columns=["symbol", "report_date"])
E["report_date"] = pd.to_datetime(E["report_date"])
earn = {}
for n in names:
    pos = np.searchsorted(cal.values, E.loc[E.symbol == n, "report_date"].values)
    earn[n] = set(int(p) for p in pos if p < len(cal))
is_earn = lambda n, i: (i in earn[n]) or ((i - 1) in earn[n])
qqq = ret["QQQ"].to_numpy()


def ewma(r):
    out = np.full(len(r), np.nan); buf = []; v = np.nan
    for t, x in enumerate(r):
        if np.isfinite(x):
            if np.isfinite(v):
                v = 0.94 * v + 0.06 * x * x
            else:
                buf.append(x * x)
                if len(buf) >= 20:
                    v = float(np.mean(buf))
        out[t] = v
    return out


EW = {n: ewma(ret[n].to_numpy()) for n in names}
BAR = {n: np.column_stack([pv[c][n].to_numpy() for c in ("open", "high", "low", "close")]) for n in set(names) | set(FUNDS) if n in pv["close"].columns}
prevd = np.r_[np.datetime64("NaT", "ns"), cal[:-1].values.astype("datetime64[ns]")]
GOOD = {}; FLAST = {}
for f in FUNDS:
    if f not in BAR:
        continue
    row = pairs[pairs.ticker == f].iloc[0]; A_ = BAR[f]; u_ = row.underlying
    rf_ = np.r_[np.nan, A_[1:, 3] / A_[:-1, 3] - 1]; rs_ = ret[u_].to_numpy()
    g_ = np.isfinite(rf_) & np.isfinite(A_[:, 0]) & np.isfinite(A_[:, 1]) & np.isfinite(A_[:, 2])
    if pd.notna(row.eff):
        g_ &= ~np.isnat(prevd) & (prevd >= np.datetime64(row.eff, "ns"))
    if pd.notna(row["last"]):
        g_ &= cal.values <= np.datetime64(row["last"], "ns")
    g_ &= ~(np.isfinite(rs_) & (np.abs(rf_ - 2 * np.nan_to_num(rs_)) > 0.25))
    GOOD[f] = g_
    last = WEND
    if pd.notna(row["last"]):
        last = min(last, int(cal.searchsorted(row["last"], side="right") - 1))
    lv = np.flatnonzero(np.isfinite(A_[:, 3]))
    if len(lv):
        last = min(last, int(lv[-1]))
    FLAST[f] = last


def fund_ok(f, i):
    if f is None or f not in BAR or not np.isfinite(BAR[f][i, 3]):
        return False
    row = pairs[pairs.ticker == f].iloc[0]
    if pd.notna(row.eff) and cal[i] < row.eff:
        return False
    if pd.notna(row["last"]) and cal[i] > row["last"]:
        return False
    return True


def fund_rel_bars(n, i, i1):
    """Fund bars relative to the entry close for sessions i+1..i1: actual fund chained by relative moves where good,
    synthetic relative bar (2x the underlying's bar move over its prior close minus 0.118/252, floored 0) elsewhere."""
    f = prim.get(n); act = fund_ok(f, i)
    Sx = BAR[n]; kk = 0.118 / 252; out = []; base = 1.0; nsyn = 0
    for t in range(i + 1, i1 + 1):
        if act and GOOD[f][t]:
            pc = BAR[f][t - 1, 3]; rel = BAR[f][t] / pc
        else:
            nsyn += 1
            pc = Sx[t - 1, 3]
            if not (np.isfinite(Sx[t, 3]) and np.isfinite(pc) and pc > 0):
                rel = np.array([1.0, 1.0, 1.0, 1.0])
            else:
                gg = lambda x: max(1.0 + 2.0 * ((x if np.isfinite(x) else Sx[t, 3]) / pc - 1.0) - kk, 0.0)
                cc = gg(Sx[t, 3]); oo = gg(Sx[t, 0]); hh = gg(Sx[t, 1]); ll = gg(Sx[t, 2])
                rel = np.array([oo, max(hh, oo, cc), min(ll, oo, cc), cc])
        out.append(base * rel); base = base * rel[3]
    return np.array(out).reshape(-1, 4), act, nsyn
k = 0.0005
net = lambda x: x * (1 - k) / (1 + k) - 1

# ---- R1 events ----
ev = []
for n in names:
    r = ret[n].to_numpy(); d = dvm[n].to_numpy()
    for i in np.flatnonzero(r <= -0.10):
        if cal[i] < pd.Timestamp("2022-02-01"):
            continue
        if d[i] >= 1e9 and qqq[i] > -0.02 and not is_earn(n, i):
            ev.append((n, int(i)))
ev = sorted(ev, key=lambda x: (x[1], x[0]))


def x0(n, i, h=5):
    j = min(i + h, WEND)
    Cn = BAR[n][:, 3]
    return net(Cn[j] / Cn[i]), j - i, j


r1 = pd.DataFrame([dict(ticker=n, i=i, **dict(zip(("R", "h", "exit_i"), x0(n, i)))) for n, i in ev if i < WEND])


def episodes(idx):
    idx = np.asarray(idx); ids = np.empty(len(idx), int); cur = -1; st = None
    for j in np.argsort(idx, kind="stable"):
        if st is None or idx[j] - st >= 5:
            cur += 1; st = idx[j]
        ids[j] = cur
    return ids


def tstat(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float("nan")
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def ep_t(x, ep):
    s = pd.Series(np.asarray(x, float)).groupby(np.asarray(ep)).mean().to_numpy()
    return tstat(s), len(s), float(s.mean())


R1i = r1.i.to_numpy(); R1e = r1.exit_i.to_numpy(); R1R = r1.R.to_numpy(); R1h = r1.h.to_numpy()
_sz = {}


def size(n, i):
    key = (n, i)
    if key in _sz:
        return _sz[key]
    pr = R1e < i
    out = dict(e=0.0, m=np.nan, v=np.nan, lam=np.nan, t=np.nan, n_ep=0)
    if pr.sum():
        ep = episodes(R1i[pr]); n_ep = len(np.unique(ep))
        v = EW[n][i] * 252
        out.update(n_ep=n_ep, v=v)
        if n_ep >= 12 and np.isfinite(v):
            t, _, _ = ep_t(R1R[pr], ep)
            lam = t * t / (1 + t * t) if np.isfinite(t) else 0.0
            m = lam * 252 * np.log1p(R1R[pr]).sum() / R1h[pr].sum() + v / 2
            e1 = 0.5 * m / v; e2 = 0.5 * (m - 0.118) / v
            e = e1 if e1 <= 1 else (1.0 if e2 <= 1 else min(e2, 2.0))
            e = float(np.clip(e if (m > 0 and v > 0 and np.isfinite(e)) else 0.0, 0, 2))
            out.update(e=e, m=m, lam=lam, t=t)
    _sz[key] = out
    return out


def bracket(n, i, cad, a=1.0, b=1.0, maxh=10, rb=None, scale=1.0):
    s = scale * np.sqrt(EW[n][i])
    T = np.exp(a * s * np.sqrt(5)); S = np.exp(-b * s * np.sqrt(5))
    if rb is None:
        Bn = BAR[n]; E0 = Bn[i, 3]
        i1 = min(i + maxh, WEND)
        rb = Bn[i + 1:i1 + 1] / E0
    for kk in range(1, len(rb) + 1):
        O, H, L, Cc = rb[kk - 1]
        if cad == "K1":
            if O <= S:
                return kk, O, "stop_open", S - O
            if O >= T:
                return kk, O, "target_open", 0.0
            if L <= S and H >= T:
                return kk, S, "stop_ambiguous", 0.0
            if L <= S:
                return kk, S, "stop", 0.0
            if H >= T:
                return kk, T, "target", 0.0
        elif cad == "K3":
            if O <= S:
                return kk, O, "stop_open", S - O
            if O >= T:
                return kk, O, "target_open", 0.0
        if cad in ("K2", "K3"):
            if Cc <= S:
                return kk, Cc, "stop_close", S - Cc
            if Cc >= T:
                return kk, Cc, "target_close", 0.0
        if kk == maxh or kk == len(rb):
            return kk, Cc, ("time" if kk == maxh else "window_end"), 0.0
    return None


def run_trades(entries, cad):
    rows = []
    for n, i in entries:
        z = size(n, i); e = z["e"]
        wS = min(e, 1.0) if e <= 1 else 2 - e
        if cad == "X0":
            R_S, hS, _ = x0(n, i); why = "time"; slip = 0.0; px = None
        else:
            hS, px, why, slip = bracket(n, i, cad)
            R_S = net(px)
        Cn = BAR[n][:, 3]
        RC1 = net(Cn[i + hS] / Cn[i])
        wF = max(e - 1.0, 0.0); R_F = 0.0; hF = 0; RC1F = 0.0; fpath = None
        if wF > 0:
            f = prim.get(n); fl = FLAST.get(f, WEND) if fund_ok(f, i) else WEND
            i1 = min(i + 45, fl)
            fpath, act, _ = fund_rel_bars(n, i, i1)
            netf = lambda x: x * (1 - 0.001) / (1 + 0.001) - 1
            if cad == "X0":
                hF = min(5, len(fpath)); R_F = netf(fpath[hF - 1, 3])
            else:
                hF, pxF, _, _ = bracket(n, i, cad, rb=fpath[:min(10, len(fpath))], scale=2.0)
                R_F = netf(pxF)
            RC1F = netf(fpath[hF - 1, 3])
        h = (wS * hS + wF * hF) / (wS + wF) if (wS + wF) > 0 else hS
        rows.append(dict(ticker=n, i=i, e=e, wS=wS, wF=wF, R_S=R_S, R_F=R_F, h=h, h_S=hS, h_F=hF, why=why, slip=slip,
                         R=wS * R_S + wF * R_F, R_C1=wS * RC1 + wF * RC1F))
    return pd.DataFrame(rows)


ho = [(n, i) for n, i in ev if i >= HO0 and i < WEND]
out = {"r1_events_total": len(ev), "r1_events_dev_le_2025_06_30": int(sum(1 for n, i in ev if i < HO0)),
       "r1_events_holdout": len(ho), "holdout_names": len({n for n, _ in ho})}
SZ = pd.DataFrame([dict(ticker=n, i=i, **size(n, i)) for n, i in ho])
out["sized_e_gt_0"] = int((SZ.e > 0).sum()); out["e_max"] = float(SZ.e.max()); out["e_mean"] = float(SZ.e.mean())
out["trades_with_fund_leg"] = int((SZ.e > 1).sum())
team_ev = pd.read_csv(os.path.join(team_dir, "events_sized.csv"))
tev = team_ev[team_ev.i >= HO0]
mm = SZ.merge(tev, on=["ticker", "i"], how="outer", suffixes=("_c", "_t"), indicator=True)
out["events_only_checker"] = mm[mm._merge == "left_only"][["ticker", "i"]].values.tolist()
out["events_only_team"] = mm[mm._merge == "right_only"][["ticker", "i"]].values.tolist()
b2 = mm[mm._merge == "both"]
out["sizing_e_max_abs_diff"] = float((b2.e_c - b2.e_t).abs().max())
out["sizing_m_max_abs_diff"] = float((b2.m - b2.m_hat).abs().max())
out["sizing_v_max_abs_diff"] = float((b2.v - b2.v_hat).abs().max())
out["team_events_dev_rebuilt"] = int((team_ev.i < HO0).sum())
# regimes: VIX close < 20 on the signal session (core.parquet ^VIX, the PREREG fallback)
SZ["regime_c"] = np.where(vix[SZ.i.to_numpy()] < 20, "calm", "volatile")
rg = SZ.merge(tev[["ticker", "i", "regime"]], on=["ticker", "i"])
out["regime_disagreements_vs_team"] = int((rg.regime_c != rg.regime).sum())
traded = [(n, i) for n, i in ho if size(n, i)["e"] > 0]

# ---- C3 pools ----
q_of = lambda i: f"{cal[i].year}Q{(cal[i].month - 1) // 3 + 1}"
pool = {}
for n in names:
    Cn = BAR[n][:, 3]; d = dvm[n].to_numpy()
    for i in range(HO0, WEND):
        if np.isfinite(Cn[i]) and d[i] >= 1e9 and not is_earn(n, i):
            pool.setdefault((n, q_of(i)), []).append(i)


def c3_draw(tr, seed):
    rng = np.random.default_rng(seed); rows = []
    for row, (n, i) in enumerate(tr):
        cand = pool.get((n, q_of(i)))
        if not cand:
            continue
        for p in rng.choice(np.asarray(cand), size=20, replace=True):
            rows.append((row, n, int(p)))
    return rows


def G(R, h):
    return float(np.log1p(np.asarray(R)).sum() / np.asarray(h, float).sum())


res = {}
for cad in ("K1", "K2", "K3", "X0"):
    T = run_trades(traded, cad).sort_values(["i", "ticker"]).reset_index(drop=True)
    T["ep"] = episodes(T.i.to_numpy())
    lg = np.log1p(T.R.to_numpy()); lc1 = np.log1p(T.R_C1.to_numpy())
    r = dict(trades=len(T), episodes=int(T.ep.nunique()), mean=float(T.R.mean()), median=float(T.R.median()),
             pct_lost=float((T.R < 0).mean()), worst=float(T.R.min()), mean_log=float(lg.mean()), mean_hold=float(T.h.mean()),
             G_own=G(T.R, T.h), G_own_annual=252 * G(T.R, T.h), raw_episode_t=ep_t(T.R, T.ep)[0],
             C1_G_own=G(T.R_C1, T.h))
    xt, ne, xm = ep_t(lg - lc1, T.ep)
    r.update(exit_minus_C1_mean=xm, exit_t=xt, exit_p=float(stats.t.sf(xt, ne - 1)) if np.isfinite(xt) else None)
    if cad != "X0":
        r["reasons"] = T.why.value_counts().to_dict()
        r["target_hit"] = float(T.why.str.startswith("target").mean()); r["stop_hit"] = float(T.why.str.startswith("stop").mean())
        r["gap_through"] = int((T.why == "stop_open").sum()); r["gap_slip_mean"] = float(T.loc[T.why == "stop_open", "slip"].mean()) if (T.why == "stop_open").any() else 0.0
        r["same_bar_ambiguous"] = int((T.why == "stop_ambiguous").sum())
    # C2
    Cp = {(n, i): BAR[n][:, 3] for n, i in zip(T.ticker, T.i)}
    assert (T.wF.to_numpy() == 0).all() or cad == 'X0', 'real trades with a fund leg: C2 here covers stock legs only'
    r['real_trades_with_fund_leg'] = int((T.wF.to_numpy() > 0).sum())
    hv = T.h_S.to_numpy().astype(int); wS = T.wS.to_numpy(); tk = T.ticker.to_numpy(); ii = T.i.to_numpy()
    rng = np.random.default_rng(20261215); draws = []
    for _ in range(200):
        pi = rng.permutation(len(T))
        rr = np.array([wS[j] * net(BAR[tk[j]][min(ii[j] + hv[pi[j]], WEND), 3] / BAR[tk[j]][ii[j], 3]) for j in range(len(T))])
        draws.append(np.log1p(rr).sum() / hv.sum())
    draws = np.array(draws); g0 = r["G_own"]
    r.update(C2_percentile=float((np.sum(draws < g0) + 0.5 * np.sum(draws == g0)) / 200), C2_median=float(np.median(draws)), C2_p90=float(np.quantile(draws, 0.9)))
    # C3 (seed 20261215, trades in (i, ticker) order, candidates ascending)
    tr = list(zip(T.ticker, T.i))
    for seed in ([20261215, 1, 2, 3, 4] if cad in ("K1",) else [20261215]):
        rows = c3_draw(tr, seed)
        c3 = run_trades([(n, p) for _, n, p in rows], cad if cad != "X0" else "X0")
        c3["trade_row"] = [x[0] for x in rows]
        mlog = np.log1p(c3.R).groupby(c3.trade_row).mean()
        x = lg - mlog.reindex(range(len(T))).to_numpy()
        mt, ne, mmean = ep_t(x, T.ep)
        key = "" if seed == 20261215 else f"_seed{seed}"
        r["C3_entries" + key] = len(c3); r["C3_G_own" + key] = G(c3.R, c3.h)
        r["signal_adds_G" + key] = g0 - G(c3.R, c3.h); r["signal_adds_annual" + key] = 252 * (g0 - G(c3.R, c3.h))
        r["main_mean" + key] = mmean; r["main_t" + key] = mt; r["main_p" + key] = float(stats.t.sf(mt, ne - 1)); r["main_df" + key] = ne - 1
        if seed == 20261215:
            T["x_c3"] = x
            vx = vix[T.i.to_numpy()]
            r["calm_excess_over_C3"] = float(T.loc[vx < 20, "x_c3"].mean() if False else pd.Series(x[vx < 20]).mean())
            r["volatile_excess_over_C3"] = float(pd.Series(x[vx >= 20]).mean())
            r["episodes_calm"] = int(T.loc[vx < 20, "ep"].nunique()); r["episodes_volatile"] = int(T.loc[vx >= 20, "ep"].nunique())
            # compare with the team's per-trade C3 means where available
            tf = os.path.join(team_dir, "exits", {"K1": "T10-mix-X2_a10b10-K1", "K2": "T10-mix-X2_a10b10-K2", "K3": "T10-mix-X2_a10b10-K3", "X0": "T10-mix-X0-any"}[cad], "trades.parquet")
            if os.path.exists(tf):
                tt = pd.read_parquet(tf).sort_values(["i", "ticker"]).reset_index(drop=True)
                same = (tt.ticker.to_numpy() == T.ticker.to_numpy()).all() and (tt.i.to_numpy() == T.i.to_numpy()).all()
                r["team_trades_same_keys"] = bool(same)
                if same:
                    r["max_abs_diff_R_vs_team"] = float(np.abs(tt.R.to_numpy() - T.R.to_numpy()).max())
                    r["hold_mismatches_vs_team"] = int((np.abs(tt.h.to_numpy() - T.h.to_numpy()) > 1e-9).sum())
                    r["max_abs_diff_R_C1_vs_team"] = float(np.abs(tt.R_C1.to_numpy() - T.R_C1.to_numpy()).max())
                    r["max_abs_diff_c3_mean_log_vs_team"] = float(np.nanmax(np.abs(tt.c3_mean_log.to_numpy() - mlog.reindex(range(len(T))).to_numpy())))
                    r["episode_ids_match_team"] = bool((tt.episode.to_numpy() == T.ep.to_numpy()).all())
                    r["team_reason_vs_mine_mismatch"] = int((tt.reason_S.to_numpy() != T.why.to_numpy()).sum()) if cad != "X0" else 0
    res[cad] = r
    T.to_csv(out_json.replace(".json", f"_trades_{cad}.csv"), index=False)
out["combos"] = res
# Holm / BH / Bonferroni on the declared family of 4 (M03 main and exit unread -> p = 1)
pm, pe = res["K1"]["main_p"], res["K1"]["exit_p"]
p = np.array([1.0, 1.0, pm, pe]); m = 4
o = np.argsort(p); holm = np.empty(4); run = 0.0
for kk, j in enumerate(o):
    run = max(run, min(1.0, (m - kk) * p[j])); holm[j] = run
bh = np.empty(4); prev = 1.0
for kk in range(m - 1, -1, -1):
    j = o[kk]; prev = min(prev, p[j] * m / (kk + 1)); bh[j] = min(prev, 1.0)
out["holm_family4"] = dict(main=float(holm[2]), exit=float(holm[3]), bh_main=float(bh[2]), bh_exit=float(bh[3]),
                           bonf_main=float(min(1, 4 * pm)), bonf_exit=float(min(1, 4 * pe)), allK_main=float(min(1, 285 * pm)),
                           bar_p_t2_df36=float(stats.t.sf(2, 36)), holm_run_only_2_main=float(min(1, 2 * pm)))
json.dump(out, open(out_json, "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
