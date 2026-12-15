"""Independent checker item (4b): rule G_half, C1 (matched holding time) and C2 (200 random-exit draws) for the top R1
exits, recomputed from raw bars with own code. Usage: python -I c1c2_check.py DATA_DIR PAIRS TRADES_DIR SUMMARY_CSV OUT_JSON ID [ID...]
G_half: f = 0.5 x (1 - 1/t^2) x argmax_{f in [0, 1]} mean log(1 + f R) (t = episode t, 0 if t <= 1),
G = sum log(1 + f R) / sum hold. Episodes: non-chaining 5-session (PREREG 7.6)."""
import sys, os, json
import numpy as np, pandas as pd
from scipy import optimize

data_dir, pairs_path, trades_dir, summary_csv, out_json = sys.argv[1:6]
ids = sys.argv[6:]
frames = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "close", "adj_close"])
          for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
C = P.pivot(index="date", columns="ticker", values="adj_close").reindex(cal)
pairs = pd.read_csv(pairs_path).set_index("ticker")
LAST = len(cal) - 1


def fstart(f):
    r = pairs.loc[f]; s = pd.Timestamp(r.first_trade_date)
    if pd.notna(r.prior_leverage):
        s = max(s, pd.Timestamp(str(r.leverage_change_date).split(" ")[0]))
    return s


def vehicle_path(u, veh, f, i0, n):
    """vehicle close relative to entry close for sessions i0..i0+n (index 0 = entry)."""
    S = C[u].to_numpy(); out = [1.0]
    Fa = C[f].to_numpy() if (veh == "fund_actual" and f in C.columns) else None
    st = fstart(f) if veh == "fund_actual" else None
    for t in range(i0 + 1, min(i0 + n, LAST) + 1):
        if veh == "stock":
            out.append(S[t] / S[i0]); continue
        rs = S[t] / S[t - 1] - 1
        r = max(2 * rs - 0.118 / 252, -1.0)
        if Fa is not None and np.isfinite(Fa[t]) and np.isfinite(Fa[t - 1]) and cal[t - 1] >= st:
            rf = Fa[t] / Fa[t - 1] - 1
            if abs(rf - 2 * rs) <= 0.25:
                r = rf
        out.append(out[-1] * (1 + r))
    return np.array(out)


def kelly(R):
    R = R[np.isfinite(R)]
    if len(R) == 0 or R.mean() <= 0:
        return 0.0
    hi = 1.0 if R.min() >= 0 else min(1.0, 0.999999 / -R.min())
    r = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * R)), bounds=(0, hi), method="bounded", options={"xatol": 1e-8})
    return float(min(max(r.x, 0), hi))


def ep_t(R, ep):
    s = pd.Series(R).groupby(ep).mean().to_numpy()
    return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan


def g_half(R, h, ep):
    R = np.asarray(R, float); t = ep_t(R, ep)
    lam = 1 - 1 / t ** 2 if np.isfinite(t) and t > 1 else 0.0
    f = 0.5 * lam * kelly(R)
    return float(np.sum(np.log1p(f * R)) / np.sum(h)), t, f


def episodes(e, w=5):
    e = np.asarray(e, int); ids = np.empty(len(e), int); cur, start = -1, None
    for i in np.argsort(e, kind="stable"):
        if start is None or e[i] - start >= w:
            cur += 1; start = e[i]
        ids[i] = cur
    return ids


S = pd.read_csv(summary_csv).set_index("id")
res = {}
rng = np.random.default_rng(20261215)
for fid in ids:
    t = pd.read_parquet(os.path.join(trades_dir, fid + ".parquet"))
    _, veh, _, _ = fid.split("-")
    k = 0.0005 if veh == "stock" else 0.001
    ep = episodes(t.entry_i.to_numpy())
    same_ep = bool((ep == t.episode.to_numpy()).all()) if "episode" in t else None
    R = t.ret.to_numpy(float); h = t.hold.to_numpy(float)
    G, tt, f = g_half(R, h, ep)
    # hold vectors per trade: list of (sessions, weight)
    hv = []
    for p in t.parts:
        pl = json.loads(p) if isinstance(p, str) else [list(x) for x in p]
        hv.append(pl)
    hv = [[(int(a), float(w)) for a, _, w, _ in pl] for pl in hv]
    paths = []
    for j, tr in t.iterrows():
        i0 = int(tr.entry_i)
        fnd = tr.get("fund_ticker", None); fnd = fnd if isinstance(fnd, str) else None
        paths.append(vehicle_path(tr.ticker, veh, fnd, i0, 45))
    rel_hv = [[(a - int(t.entry_i.iat[j]), w) for a, w in hv[j]] for j in range(len(t))]

    def time_exit(j, hl):
        pth = paths[j]
        val = sum(w * pth[min(s, len(pth) - 1)] * (1 - k) for s, w in hl)
        return val / (1 + k) - 1, sum(w * min(s, len(pth) - 1) for s, w in hl) / sum(w for _, w in hl)

    c1 = np.array([time_exit(j, rel_hv[j])[0] for j in range(len(t))])
    G1, t1, _ = g_half(c1, h, ep)
    draws = []
    for _ in range(200):
        perm = rng.permutation(len(t))
        rr = [time_exit(j, rel_hv[perm[j]]) for j in range(len(t))]
        draws.append(g_half(np.array([a for a, _ in rr]), np.array([b for _, b in rr]), ep)[0])
    draws = np.array(draws)
    row = S.loc[fid]
    res[fid] = dict(trades=int(len(t)), episodes=int(ep.max() + 1), episodes_match_team=same_ep,
                    G_half_chk=G, G_half_team=float(row.G_half), episode_t_chk=float(tt), episode_t_team=float(row.episode_t),
                    kelly_f_used_chk=f, kelly_f_used_team=float(row.kelly_f_used),
                    C1_G_half_chk=G1, C1_G_half_team=float(row.C1_G_half),
                    c1_ret_max_abs_diff_vs_team=float(np.nanmax(np.abs(c1 - t.c1_ret.to_numpy(float)))) if "c1_ret" in t else None,
                    C2_pctile_chk=float(np.mean(draws <= G)), C2_pctile_team=float(row.C2_pctile),
                    C2_G_mean_chk=float(draws.mean()), C2_G_mean_team=float(row.C2_G_mean),
                    C2_G_p90_chk=float(np.quantile(draws, 0.9)), C2_G_p90_team=float(row.C2_G_p90),
                    beyond_C1_chk=G - G1, beyond_C1_team=float(row.beyond_holding_time) if "beyond_holding_time" in row else None)
    print(fid, json.dumps(res[fid], default=float))
json.dump(res, open(out_json, "w"), indent=1, default=float)
