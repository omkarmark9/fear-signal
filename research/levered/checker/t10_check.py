"""Independent checker: the R1-family finalist T10-mix-X2_a10b10-K1 on DEV. Re-derives each trade's stock-leg X2 K1 fill
from raw bars (own fill logic, levels from s = EWMA(0.94) of simple returns as found), the trade return
R = wS R_S + wF R_F, G_own = sum log(1+R)/sum h, C1 (both legs time-exited at their own holds) and C2 (200 draws
permuting both legs' holding times together, own RNG). Usage: python -I t10_check.py DATA_DIR PAIRS TRADES_PARQUET OUT_JSON"""
import sys, os, json
import numpy as np, pandas as pd

data_dir, pairs_path, tpath, out_json = sys.argv[1:5]
frames = [pd.read_parquet(os.path.join(data_dir, f), columns=["date", "ticker", "open", "high", "low", "close", "adj_close"])
          for f in ("panel_ndx_letf.parquet", "panel_spx.parquet", "panel_ipo.parquet", "core.parquet")]
P = pd.concat(frames); P["date"] = pd.to_datetime(P["date"])
P = P.drop_duplicates(["date", "ticker"], keep="first")
P = P[(P.date >= "2022-01-03") & (P.date <= "2025-06-30")]
fac = P.adj_close / P.close
for c in ("open", "high", "low"):
    P[c] = P[c] * fac
P["close"] = P.adj_close
cal = pd.DatetimeIndex(sorted(P.loc[P.ticker == "QQQ", "date"].unique()))
piv = {c: P.pivot(index="date", columns="ticker", values=c).reindex(cal) for c in ("open", "high", "low", "close")}
LAST = len(cal) - 1
pairs = pd.read_csv(pairs_path).set_index("ticker")


def B(tk):
    return np.column_stack([piv[c][tk].to_numpy() for c in ("open", "high", "low", "close")])


def ewma_s(C, i):
    r = C[1: i + 1] / C[:i] - 1
    r = r[np.isfinite(r)]
    v = np.mean(r[:20] ** 2)
    for x in r[20:]:
        v = 0.94 * v + 0.06 * x * x
    return np.sqrt(v)


def k1_bracket(rb, T, S, maxh):
    for k in range(1, len(rb) + 1):
        O, H, L, C = rb[k - 1]
        if O <= S:
            return k, O, "stop_open"
        if O >= T:
            return k, O, "target_open"
        if L <= S and H >= T:
            return k, S, "stop_ambiguous"
        if L <= S:
            return k, S, "stop"
        if H >= T:
            return k, T, "target"
        if k == maxh or k == len(rb):
            return k, C, "time"
    return None


t = pd.read_parquet(tpath)
rows = []; Cpaths = []
for _, x in t.iterrows():
    u = x.ticker; i0 = int(x.i)
    assert cal[i0] == pd.Timestamp(x.date)
    Sb = B(u)
    s = ewma_s(Sb[:, 3], i0)
    T = np.exp(1.0 * s * np.sqrt(5)); S = np.exp(-1.0 * s * np.sqrt(5))
    i1 = min(i0 + 10, LAST)
    rb = Sb[i0 + 1: i1 + 1] / Sb[i0, 3]
    k, px, why = k1_bracket(rb, T, S, 10)
    RS = px * (1 - 0.0005) / (1 + 0.0005) - 1
    Cpaths.append(Sb[i0: min(i0 + 45, LAST) + 1, 3] / Sb[i0, 3])
    rows.append(dict(ticker=u, date=str(x.date)[:10], s_chk=s, s_team=x.s_S, tgt_chk=T * x.E_S, tgt_team=x.tgt0_S,
                     h_chk=k, h_team=x.h_S, RS_chk=RS, RS_team=x.R_S, why_chk=why, why_team=x.reason_S,
                     R_recon=x.wS * x.R_S + x.wF * x.R_F, R_team=x.R))
D = pd.DataFrame(rows)
stock_only = t.wF.to_numpy() == 0
res = dict(trades=int(len(t)), trades_with_fund_leg=int((~stock_only).sum()),
           stock_leg_exit_session_matches=int((D.h_chk == D.h_team).sum()),
           stock_leg_return_max_abs_diff=float((D.RS_chk - D.RS_team).abs().max()),
           level_s_max_rel_diff=float(((D.s_chk - D.s_team) / D.s_team).abs().max()),
           R_identity_max_abs_diff=float((D.R_recon - D.R_team).abs().max()))
R = t.R.to_numpy(float); h = t.h.to_numpy(float)
G = float(np.log1p(R).sum() / h.sum())
res["G_own_chk"] = G
# C1 and C2 on stock-only trades exactly; trades with a fund leg keep the team's fund-leg C1 piece (flagged)
k = 0.0005


def time_leg(j, hs):
    p = Cpaths[j]
    return p[min(int(hs), len(p) - 1)] * (1 - k) / (1 + k) - 1


def c_ret(j, hS, hF):
    x = t.iloc[j]
    r = x.wS * time_leg(j, hS)
    if x.wF > 0:
        r += x.wF * (x.R_C1 - x.wS * time_leg(j, x.h_S)) / x.wF if False else 0.0
    return r


c1 = np.array([t.wS.iat[j] * time_leg(j, t.h_S.iat[j]) for j in range(len(t))])
fund_rows = np.where(~stock_only)[0]
for j in fund_rows:  # add the team's fund-leg C1 contribution (not re-derived here)
    c1[j] = t.R_C1.iat[j]
res["C1_R_max_abs_diff_stock_only"] = float(np.abs(c1[stock_only] - t.R_C1.to_numpy()[stock_only]).max())
G1 = float(np.log1p(c1).sum() / h.sum())
res["C1_G_own_chk"] = G1
rng = np.random.default_rng(20261215)
hS = t.h_S.to_numpy(float); hF = t.h_F.to_numpy(float); wS = t.wS.to_numpy(float); wF = t.wF.to_numpy(float)
draws = []
for _ in range(200):
    pi = rng.permutation(len(t))
    rr = np.array([wS[j] * time_leg(j, hS[pi[j]]) for j in range(len(t))])
    hh = np.array([(wS[j] * hS[pi[j]] + wF[j] * hF[pi[j]]) / (wS[j] + wF[j]) if (wS[j] + wF[j]) > 0 else hS[pi[j]] for j in range(len(t))])
    for j in fund_rows:  # fund leg of the 1 fund trade: time exit not re-derived; keep its own rule return (flagged)
        rr[j] += wF[j] * t.R_F.iat[j]
    draws.append(np.log1p(rr).sum() / hh.sum())
draws = np.array(draws)
res.update(C2_percentile_chk=float(np.mean(draws <= G)), C2_median_chk=float(np.median(draws)), C2_p90_chk=float(np.quantile(draws, 0.9)))
# percentile with several independent seeds (Monte Carlo spread of the eligibility threshold)
pcts = []
for sd in range(1, 21):
    r2 = np.random.default_rng(sd); dd = []
    for _ in range(200):
        pi = r2.permutation(len(t))
        rr = np.array([wS[j] * time_leg(j, hS[pi[j]]) for j in range(len(t))])
        hh = np.array([(wS[j] * hS[pi[j]] + wF[j] * hF[pi[j]]) / (wS[j] + wF[j]) if (wS[j] + wF[j]) > 0 else hS[pi[j]] for j in range(len(t))])
        for j in fund_rows:
            rr[j] += wF[j] * t.R_F.iat[j]
        dd.append(np.log1p(rr).sum() / hh.sum())
    pcts.append(float(np.mean(np.array(dd) <= G)))
res["C2_percentile_20_seeds"] = dict(min=min(pcts), median=float(np.median(pcts)), max=max(pcts), share_below_0_90=float(np.mean(np.array(pcts) < 0.90)))
D.to_csv(out_json.replace(".json", "_trades.csv"), index=False)
json.dump(res, open(out_json, "w"), indent=1)
print(json.dumps(res, indent=1))
print(D[D.h_chk != D.h_team].to_string())
