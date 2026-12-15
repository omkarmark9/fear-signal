"""Final test of the playbook's one conditional rule, R1 'drop rebound', traded as a single-stock rule and scored
separately in calm (VIX < 20 at the signal close) and volatile (VIX >= 20) markets.

R1 (pre-registered as S8 fade_noearn_after_down, time exit): after a close-to-close fall of 10% or more on a day
that is not an earnings reaction, buy at that close and sell at the close 5 sessions later.

What this adds to the pooled backtest:
  1. single-stock emulation: the trader holds one name per episode, so the risk is one stock's, not a basket's
     (2000 draws of which name, one per episode);
  2. walk-forward sizing: before each episode, the empirical Kelly fraction of all trades that had exited before
     it, shrunk for estimation error (x max(0, 1 - 1/t^2), t = prior episode t) and halved, capped at 25% exposure;
     no trade before 12 prior episodes have closed;
  3. baselines: the same name's unconditional 5-session return in the same regime; QQQ over the same window with
     a shrunk beta (n/(n+60) toward the panel median, 120 prior sessions); and a conservative fill (buy at the
     next session's open instead of the signal close, same exit);
  4. splits: regime, VIX band, broad vs sector-only selloff, cohort (all; liquid ADV >= $1B; ANT-like = liquid
     and 60-session vol >= 60% before the signal), and halves (2022-24 vs 2025-26).
Writes results/final/solution_test.json and solution_test.txt.   python -I solution_test.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import json, math
import numpy as np, pandas as pd
from scipy import optimize
import common as C

OUT = C.RES / "final"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20261214)
NSIM = 2000
CAP = 0.25            # at most 25% of the book in one name (exposure)
MIN_EP = 12           # promotion floor: no sizing before 12 closed episodes
K = 5

T = pd.read_csv(C.RES / "backtests" / "trades_events.csv.gz", low_memory=False)
s = T[T.strategy == "S8_fade_noearn_after_down|stock|time"].copy()
l2 = T[T.strategy == "S8_fade_noearn_after_down|long2x|time"][["ticker", "signal_date", "ret"]].rename(
    columns={"ret": "ret2x"})
s = s.merge(l2, on=["ticker", "signal_date"], how="left")
s = s[s.exit_reason == "time"].reset_index(drop=True)          # drop the 14 still open at the end of the data
s["signal_date"] = pd.to_datetime(s["signal_date"])
s["year"] = s.signal_date.dt.year
s["cost_rt"] = (s.entry_price / s.underlying_entry - 1) + (1 - s.exit_price / s.underlying_exit)
s["r_under"] = s.underlying_exit / s.underlying_entry - 1

# ---- prices for baselines, vol and the next-open fill
px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
sess = C.sessions(px)
pos = {d: i for i, d in enumerate(sess)}
names = sorted(set(s.ticker) | {"QQQ", "^VIX"})
P = px[px.ticker.isin(names)]
close = P.pivot(index="date", columns="ticker", values="close").reindex(sess)
opn = P.pivot(index="date", columns="ticker", values="open").reindex(sess)
vix = close["^VIX"].ffill()
lr = np.log(close).diff()

# vol60 before the signal (excludes the signal day), next-open fill, QQQ window, shrunk beta
qlr = lr["QQQ"]
betas_all = []
for tk in s.ticker.unique():
    a = pd.concat([lr[tk], qlr], axis=1).dropna()
    if len(a) > 120:
        betas_all.append(np.polyfit(a.iloc[:, 1], a.iloc[:, 0], 1)[0])
BETA_MED = float(np.median(betas_all))
vol60, r_nopen, r_qqq, beta = [], [], [], []
for r in s.itertuples():
    i = pos.get(r.signal_date)
    x = lr[r.ticker].iloc[max(0, i - 60):i].dropna() if i is not None else pd.Series(dtype=float)
    vol60.append(float(x.std() * math.sqrt(252)) if len(x) >= 40 else np.nan)
    if i is None or i + K >= len(sess):
        r_nopen.append(np.nan); r_qqq.append(np.nan); beta.append(np.nan); continue
    o1, cK = opn[r.ticker].iloc[i + 1], close[r.ticker].iloc[i + K]
    r_nopen.append(float(cK / o1 - 1 - r.cost_rt) if np.isfinite(o1) and np.isfinite(cK) and o1 > 0 else np.nan)
    r_qqq.append(float(close["QQQ"].iloc[i + K] / close["QQQ"].iloc[i] - 1))
    a = pd.concat([lr[r.ticker].iloc[max(0, i - 120):i], qlr.iloc[max(0, i - 120):i]], axis=1).dropna()
    n = len(a)
    b = np.polyfit(a.iloc[:, 1], a.iloc[:, 0], 1)[0] if n >= 20 else BETA_MED
    w = n / (n + 60.0)
    beta.append(float(w * b + (1 - w) * BETA_MED))
s["vol60"], s["r_nextopen"], s["r_qqq"], s["beta"] = vol60, r_nopen, r_qqq, beta
s["r_hedged"] = s.r_under - s.beta * s.r_qqq

# same name, same regime, unconditional 5-session return (all start sessions, overlapping windows)
reg_all = np.where(vix < 20, "calm", "volatile")
base = {}
for tk in s.ticker.unique():
    c = close[tk]
    f5 = (c.shift(-K) / c - 1)
    df = pd.DataFrame({"f5": f5.values, "reg": reg_all}).dropna()
    for rg, g in df.groupby("reg"):
        base[(tk, rg)] = float(g.f5.mean())
s["base_same_name_regime"] = [base.get((a, b), np.nan) for a, b in zip(s.ticker, s.regime)]
s["r_excess_base"] = s.r_under - s.base_same_name_regime

s["liquid"] = s.adv_usd >= 1e9
s["antlike"] = s.liquid & (s.vol60 >= 0.6)
s["selloff_kind"] = np.where(s.broad_selloff, "broad", np.where(s.sector_selloff, "sector_only", "none"))
s["ep"] = C.nonchain_episodes(s.entry_sess.to_numpy(), K)


def ep_t(vals, ep):
    y = pd.Series(np.asarray(vals, float)).groupby(np.asarray(ep)).mean().dropna().to_numpy()
    n = len(y)
    if n < 3:
        return n, float("nan"), float("nan")
    sd = y.std(ddof=1)
    return n, float(y.mean()), float(y.mean() / (sd / math.sqrt(n))) if sd > 0 else float("nan")


def block(g):
    if len(g) == 0:
        return {"n_trades": 0}
    ep = C.nonchain_episodes(g.entry_sess.to_numpy(), K)
    out = {"n_trades": int(len(g))}
    for col, lab in (("ret", "net"), ("ret2x", "net_2x"), ("r_nextopen", "next_open_fill"),
                     ("r_hedged", "qqq_hedged"), ("r_excess_base", "vs_same_name_regime")):
        v = g[col].to_numpy(float)
        m = np.isfinite(v)
        n_ep, m_ep, t_ep = ep_t(v[m], ep[m])
        out[lab] = {"mean": float(np.mean(v[m])), "median": float(np.median(v[m])),
                    "pct_lost": float(np.mean(v[m] < 0)), "worst": float(np.min(v[m])),
                    "n_episodes": n_ep, "ep_mean": m_ep, "ep_t": t_ep}
    out["adv_usd_median"] = float(g.adv_usd.median())
    return out


rows = {}
for coh, cm in (("all", np.ones(len(s), bool)), ("liquid", s.liquid.to_numpy()), ("antlike", s.antlike.to_numpy())):
    g0 = s[cm]
    rows[f"{coh}|all"] = block(g0)
    for rg in ("calm", "volatile"):
        rows[f"{coh}|{rg}"] = block(g0[g0.regime == rg])
    for b in ("calm", "elevated", "high"):
        rows[f"{coh}|vix_{b}"] = block(g0[g0.vix_band == b])
    for k in ("broad", "sector_only", "none"):
        rows[f"{coh}|selloff_{k}"] = block(g0[g0.selloff_kind == k])
    rows[f"{coh}|2022-24"] = block(g0[g0.year <= 2024])
    rows[f"{coh}|2025-26"] = block(g0[g0.year >= 2025])
    for rg in ("calm", "volatile"):
        rows[f"{coh}|{rg}|2022-24"] = block(g0[(g0.regime == rg) & (g0.year <= 2024)])
        rows[f"{coh}|{rg}|2025-26"] = block(g0[(g0.regime == rg) & (g0.year >= 2025)])


# ---- walk-forward single-stock sizing and equity curves
def kelly(r):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if len(r) < 20 or r.mean() <= 0:
        return 0.0
    hi = min(5.0, 0.999 / max(1e-9, -r.min())) if r.min() < 0 else 5.0
    res = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * r)), bounds=(0.0, hi), method="bounded")
    return float(res.x)


def walk_forward(g, col, cap):
    """One row per episode in time order: the fraction used (from trades exited before the episode started)."""
    g = g[np.isfinite(g[col])]
    eps = []
    for e, ge in g.groupby("ep"):
        start = int(ge.entry_sess.min())
        prior = g[g.exit_sess < start]
        n_prior_ep = prior.ep.nunique()
        if n_prior_ep < MIN_EP:
            f, fk, shrink = 0.0, float("nan"), float("nan")
        else:
            fk = kelly(prior[col])
            _, m, t = ep_t(prior[col], prior.ep)
            shrink = max(0.0, 1 - 1 / t ** 2) if (np.isfinite(t) and t > 0) else 0.0
            f = min(cap, 0.5 * shrink * fk)
        eps.append({"ep": e, "start": start, "date": str(ge.signal_date.min().date()),
                    "regime": ge.regime.iloc[0], "f": f, "f_kelly_full": fk, "shrink": shrink,
                    "rets": ge[col].to_numpy(float), "n_names": len(ge)})
    return eps


def equity(eps, keep=None):
    """Single-stock draws (one name per episode) and the basket (episode mean)."""
    E = [e for e in eps if (keep is None or e["regime"] == keep)]
    traded = [e for e in E if e["f"] > 0]
    if not traded:
        return {"episodes": len(E), "episodes_traded": 0}
    f = np.array([e["f"] for e in traded])
    basket = np.array([np.mean(e["rets"]) for e in traded])
    draws = np.stack([RNG.choice(e["rets"], NSIM) for e in traded], axis=1)     # NSIM x episodes
    step = 1 + f[None, :] * draws
    W = np.cumprod(step, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((NSIM, 1)), W], axis=1), axis=1)[:, 1:]
    mdd = (W / peak - 1).min(axis=1)
    wb = np.cumprod(1 + f * basket)
    pkb = np.maximum.accumulate(np.concatenate([[1.0], wb]))[1:]
    return {"episodes": len(E), "episodes_traded": len(traded), "mean_f": float(f.mean()),
            "median_f": float(np.median(f)),
            "single_terminal_median": float(np.median(W[:, -1])),
            "single_terminal_p05": float(np.quantile(W[:, -1], 0.05)),
            "single_terminal_p95": float(np.quantile(W[:, -1], 0.95)),
            "single_p_loss": float(np.mean(W[:, -1] < 1)),
            "single_mdd_median": float(np.median(mdd)), "single_mdd_p05": float(np.quantile(mdd, 0.05)),
            "single_mean_log_growth_per_episode": float(np.mean(np.log(step))),
            "basket_terminal": float(wb[-1]), "basket_mdd": float((wb / pkb - 1).min()),
            "per_10k_stake_mean_pnl_single_name": float(10000 * np.mean(draws)),
            "per_10k_stake_mean_pnl_basket": float(10000 * basket.mean())}


wf = {}
for coh, cm in (("all", np.ones(len(s), bool)), ("liquid", s.liquid.to_numpy()), ("antlike", s.antlike.to_numpy())):
    g0 = s[cm].copy()
    g0["ep"] = C.nonchain_episodes(g0.entry_sess.to_numpy(), K)
    for veh, col, cap in (("stock", "ret", CAP), ("2x_exposure_cap", "ret2x", CAP / 2),
                          ("2x_notional_cap", "ret2x", CAP), ("stock_next_open", "r_nextopen", CAP)):
        eps = walk_forward(g0, col, cap)
        wf[f"{coh}|{veh}"] = {"both": equity(eps), "calm_only": equity(eps, "calm"),
                              "volatile_only": equity(eps, "volatile"),
                              "last_f": eps[-1]["f"] if eps else None,
                              "last_f_kelly_full": eps[-1]["f_kelly_full"] if eps else None,
                              "last_shrink": eps[-1]["shrink"] if eps else None}

# full-sample Kelly (in-sample, for the record) by cohort and regime
kel = {}
for coh, cm in (("all", np.ones(len(s), bool)), ("liquid", s.liquid.to_numpy()), ("antlike", s.antlike.to_numpy())):
    for rg in ("all", "calm", "volatile"):
        g = s[cm] if rg == "all" else s[cm & (s.regime == rg).to_numpy()]
        kel[f"{coh}|{rg}"] = {"stock": kelly(g.ret), "2x": kelly(g.ret2x), "n": int(len(g))}

res = {"beta_panel_median": BETA_MED, "rows": rows, "walk_forward": wf, "kelly_in_sample": kel,
       "notes": {"cap": CAP, "min_prior_episodes": MIN_EP, "nsim": NSIM, "k": K,
                 "n_trades": int(len(s)), "n_antlike": int(s.antlike.sum()), "n_liquid": int(s.liquid.sum()),
                 "vol60_coverage": float(s.vol60.notna().mean())}}
s.drop(columns=[]).to_csv(OUT / "solution_test_trades.csv.gz", index=False)
json.dump(res, open(OUT / "solution_test.json", "w"), indent=1, default=float)

# ---- text summary
L = []
def fm(x, p=4):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{p}f}"
L.append(f"trades {len(s)}, liquid {int(s.liquid.sum())}, ANT-like {int(s.antlike.sum())}; panel median beta {BETA_MED:.3f}")
L.append("\n== per-trade results (net of costs) and baselines; t = episode-clustered (non-chaining 5-session)")
hdr = f"{'cohort|split':28s} {'n':>5s} {'ep':>4s} {'mean':>7s} {'med':>7s} {'lost':>5s} {'worst':>7s} {'t':>6s} | {'2x':>7s} {'t':>5s} | {'nextO':>7s} {'t':>5s} | {'hedged':>7s} {'t':>5s} | {'vsBase':>7s} {'t':>5s}"
L.append(hdr)
for k, v in rows.items():
    if v.get("n_trades", 0) == 0:
        L.append(f"{k:28s} {0:5d}")
        continue
    a, b, c, d, e = v["net"], v["net_2x"], v["next_open_fill"], v["qqq_hedged"], v["vs_same_name_regime"]
    L.append(f"{k:28s} {v['n_trades']:5d} {a['n_episodes']:4d} {a['mean']:7.4f} {a['median']:7.4f} {a['pct_lost']:5.2f} {a['worst']:7.3f} {fm(a['ep_t'],2):>6s} | {b['mean']:7.4f} {fm(b['ep_t'],2):>5s} | {c['mean']:7.4f} {fm(c['ep_t'],2):>5s} | {d['mean']:7.4f} {fm(d['ep_t'],2):>5s} | {e['mean']:7.4f} {fm(e['ep_t'],2):>5s}")
L.append("\n== walk-forward single-stock equity (half Kelly, shrunk for estimation error, 25% exposure cap; 2000 draws)")
for k, v in wf.items():
    L.append(f"-- {k}: last f {fm(v['last_f'],3)} (full Kelly {fm(v['last_f_kelly_full'],2)}, shrink {fm(v['last_shrink'],2)})")
    for lab in ("both", "calm_only", "volatile_only"):
        e = v[lab]
        if e.get("episodes_traded", 0) == 0:
            L.append(f"   {lab:14s} episodes {e.get('episodes')}, traded 0")
            continue
        L.append(f"   {lab:14s} ep {e['episodes']:3d} traded {e['episodes_traded']:3d} mean f {e['mean_f']:.3f} | single: terminal med {e['single_terminal_median']:.3f} [p05 {e['single_terminal_p05']:.3f}, p95 {e['single_terminal_p95']:.3f}] P(loss) {e['single_p_loss']:.2f} MDD med {e['single_mdd_median']:.3f} p05 {e['single_mdd_p05']:.3f} | basket terminal {e['basket_terminal']:.3f} MDD {e['basket_mdd']:.3f} | $/10k single {e['per_10k_stake_mean_pnl_single_name']:.0f}")
L.append("\n== in-sample empirical full Kelly (fraction of book, uncapped)")
for k, v in kel.items():
    L.append(f"   {k:20s} n {v['n']:5d} stock {v['stock']:.3f} 2x {v['2x']:.3f}")
open(OUT / "solution_test.txt", "w").write("\n".join(L))
print("\n".join(L))
