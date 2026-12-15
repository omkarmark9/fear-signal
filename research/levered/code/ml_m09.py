"""M09: direct-classification policy (cash / stock / +2x fund) on DEV, its discrete entries, and the ML exit grid
(X0-X4, X6 under K1/K2/K3/KM) with controls C1, C2 and C3 (PREREG sections 5, 7; config.json variant M09 and its 65
event combinations).

Model (config): HistGradientBoostingClassifier(learning_rate 0.1, max_depth 6, max_leaf_nodes 63, l2 10, max_iter 500)
on M01's features (qlib Alpha158 + QQQ/SMH 5/21 returns + lagged VIX level and 5-session change), label = argmax over
{cash 0, stock log growth - 2 x 5 bp, +2x fund log growth - 2 x 10 bp} over close t -> t+5 (the fund = the primary
fund's actual return where valid, else the synthetic daily-reset return, as in the path simulator), time-ordered early
stopping as M01 (log loss on the last 126 sessions of the training window). Weekly e = 0/1/2 by the arg max (band 0).
Entries: a weekly decision close of a block member where the arg max becomes 'fund' and the name's previous weekly
decision was not 'fund'. Edge for X6 = p_fund - max(p_stock, p_cash), every session.
Exit-layer code follows the teammate's R1 driver (code/exits_r1.py, read, adapted for M09 entries).
Sources: qlib LightGBM benchmark https://github.com/microsoft/qlib/tree/main/examples/benchmarks/LightGBM ;
meta-labeling https://github.com/hudson-and-thames/meta-labeling (idea of a classifier choosing the bet).
Usage: python -I -B code/ml_m09.py DATA_DIR PAIRS_CSV EARNINGS_PARQUET FEAR_ROOT [--exits-only]
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import engine as E
import ml_common as U
import ml_paths as MP

VID = "M09"
MAXH = 40
FP_EXITS = ("X1", "X2", "X4")
N_C2 = 200
OUT_EX = os.path.join(U.DEV_OUT, "exits_ml")


def slog(x):
    return np.log1p(np.maximum(np.asarray(x, float), -0.9999))


def build_model(c):
    feats = MP.m01_features(c)
    n, k = c.C.shape
    ls = U.fwd_logret(c, 5) - 2 * E.COST["stock"]
    lf = np.full((n, k), np.nan)
    for j, t in enumerate(c.names):
        rf, act, _ = E.fund_returns(c.panel, c.pairs, t, c.fmap.get(t), 2.0, E.SYN_COST[2.0])
        lr = np.log1p(np.maximum(rf, -0.999999))
        lr[~np.isfinite(c.r[:, j])] = np.nan
        cs = np.nancumsum(np.nan_to_num(lr))
        valid = np.isfinite(lr).astype(float)
        cv = np.cumsum(valid)
        for i in range(n - 5):
            if cv[i + 5] - cv[i] == 5:
                lf[i, j] = cs[i + 5] - cs[i]
    lf = lf - 2 * E.COST["fund"]
    y = np.full((n, k), np.nan)
    ok = np.isfinite(ls) & np.isfinite(lf)
    stack = np.stack([np.zeros((n, k)), ls, lf], axis=2)
    y[ok] = np.argmax(stack[ok], axis=1)
    df, fcols = U.to_long(c, feats, y)
    U.log(f"M09 long frame {df.shape}; label shares {pd.Series(df['y']).value_counts(normalize=True).round(3).to_dict()}")

    def fp(Xf, yf, Xv, yv, Xp):
        fac = lambda: HistGradientBoostingClassifier(learning_rate=0.1, max_depth=6, max_leaf_nodes=63,
                                                     l2_regularization=10.0, max_iter=500, random_state=E.SEED)
        m, it, loss = U.hgb_early_stop(fac, Xf, yf.astype(int), Xv, yv.astype(int), step=10, max_iter=500,
                                       patience=50, classifier=True)
        pp = U.staged_at(m, Xp, it, proba=True)
        cls = list(m.classes_)
        P = np.zeros((len(Xp), 3))
        for ci, cl in enumerate(cls):
            P[:, int(cl)] = pp[:, ci]
        return {"p_cash": P[:, 0], "p_stock": P[:, 1], "p_fund": P[:, 2]}, {"best_iter": int(it), "val_logloss": loss}

    res = U.walk_forward(c, df, fcols, 5, fp, VID)
    P = np.stack([U.wide(c, res, "p_cash"), U.wide(c, res, "p_stock"), U.wide(c, res, "p_fund")], axis=2)
    return P, res.attrs["infos"], y


def member_mask(c):
    m = np.zeros(c.C.shape, bool)
    for j, t in enumerate(c.names):
        for (i0, i1) in c.runs.get(t, []):
            m[i0:i1, j] = True
    return m


def main(argv):
    data_dir, pairs_p, earn_p, fear = argv[1:5]
    exits_only = "--exits-only" in argv
    t0 = time.time()
    c = U.setup(data_dir, pairs_p, fear)
    mdir = os.path.join(U.DEV_OUT, VID)
    os.makedirs(mdir, exist_ok=True)
    ppath = os.path.join(mdir, "probabilities.npz")
    if os.path.exists(ppath) and "--refit" not in argv:   # reuse the walk-forward probabilities of this build
        z = np.load(ppath)
        P = z["P"]; infos = json.load(open(os.path.join(mdir, "refits.json")))
    else:
        P, infos, y = build_model(c)
        np.savez(ppath, P=P)
        json.dump(infos, open(os.path.join(mdir, "refits.json"), "w"), indent=1, default=float)
    n, k = c.C.shape
    okp = np.isfinite(P).all(2)
    am = np.where(okp, np.argmax(np.nan_to_num(P, nan=-1), axis=2), -1)
    edge = np.where(okp, P[:, :, 2] - np.maximum(P[:, :, 0], P[:, :, 1]), np.nan)
    e_w = np.where(okp, am.astype(float), np.nan)        # 0 cash, 1 stock, 2 fund
    # ---------------- path ----------------
    if not exits_only:
        daily = U.run_policy(c, e_w, c.weekly, 0.0)
        summ = U.summarize(c, VID, daily)
        # classifier skill (reported): accuracy and log loss vs the training-free base rate, on decision sessions
        ylab = None
        mem = member_mask(c)
        dec = np.zeros((n, k), bool); dec[c.weekly] = True
        frames = {"targets": U.targets_frame(c, VID, e_w, c.weekly)}
    # ---------------- entries ----------------
    mem = member_mask(c)
    ent = []
    prev = {}
    for i in np.flatnonzero(c.weekly):
        for j, t in enumerate(c.names):
            if am[i, j] < 0 or not mem[i, j]:
                prev.pop(j, None)
                continue
            was_fund = prev.get(j, -1) == 2
            if am[i, j] == 2 and not was_fund and i < c.last:
                ent.append({"ticker": t, "entry_i": int(i), "signal_date": c.cal[i], "edge": float(edge[i, j]),
                            "fund_ticker": c.fmap.get(t), "vix": float(c.vix[i]), "quarter": E.quarter_of(c.cal[i])})
            prev[j] = am[i, j]
    evdf = pd.DataFrame(ent).sort_values(["entry_i", "ticker"]).reset_index(drop=True)
    evdf["fund_ok"] = [bool(E.fund_actual_ok(c.panel, c.pairs, f, int(i))) if f else False
                       for f, i in zip(evdf["fund_ticker"], evdf["entry_i"])]
    U.log(f"M09 entries {len(evdf)}, names {evdf['ticker'].nunique()}, actual-fund valid {int(evdf['fund_ok'].sum())}, "
          f"episodes {len(np.unique(E.episode_ids(evdf['entry_i'])))}")
    rows = []
    for veh in ("stock", "fund_actual", "fund_synth"):
        sub = evdf if veh != "fund_actual" else evdf[evdf["fund_ok"]]
        for r in sub.itertuples(index=False):
            if veh == "stock":
                px = float(c.panel.C[r.ticker].iat[r.entry_i]); ft = ""
            elif veh == "fund_actual":
                px = float(c.panel.C[r.fund_ticker].iat[r.entry_i]); ft = r.fund_ticker
            else:
                vb = E.vehicle_bars(c.panel, c.pairs, r.ticker, "fund_synth", int(r.entry_i), int(r.entry_i))
                px = float(vb["C"][int(r.entry_i) - vb["i0"]]); ft = r.fund_ticker or ""
            rows.append({"variant_id": VID, "source": "M09", "signal_date": r.signal_date, "ticker": r.ticker,
                         "vehicle": veh, "fund_ticker": ft, "leverage": 1.0 if veh == "stock" else 2.0,
                         "entry_price": px, "horizon": 5, "edge": r.edge, "edge_kind": "p_fund - max(p_stock, p_cash)",
                         "size": 1.0, "window": "DEV"})
    entries = pd.DataFrame(rows)
    ii, jj = np.nonzero(np.isfinite(edge))
    keep = ii >= c.i_open
    edges = pd.DataFrame({"variant_id": VID, "date": c.cal[ii[keep]], "ticker": np.array(c.names)[jj[keep]],
                          "edge": edge[ii[keep], jj[keep]]})
    if not exits_only:
        frames.update({"entries": entries, "edges": edges})
        U.write_outputs(c, VID, daily, summ, frames, {"pool": "M", "refits": infos},
                        {"refits": infos, "entries": int(len(evdf)), "entries_fund_actual": int(evdf["fund_ok"].sum())})
    evdf.to_csv(os.path.join(mdir, "entries_dev.csv"), index=False)
    U.log(f"M09 model+path done {time.time() - t0:.0f}s")
    run_exits(c, evdf, edge, earn_p, mem, t0)


def run_exits(c, evdf, edge, earn_p, mem, t_start):
    panel, pairs, cal = c.panel, c.pairs, c.cal
    we = c.last
    earn = E.load_earnings(earn_p, cal)
    prim = c.fmap
    os.makedirs(os.path.join(OUT_EX, "trades"), exist_ok=True)
    cfg = json.load(open(U.CONFIG))
    combos = [x for x in cfg["combinations"] if x.get("entry") == "M09" and x.get("kind") != "path"]
    U.log(f"M09 exit combinations {len(combos)}")
    name_j = {t: j for j, t in enumerate(c.names)}
    ev_by = {"stock": evdf, "fund_synth": evdf, "fund_actual": evdf[evdf["fund_ok"]].reset_index(drop=True)}
    s0 = int(c.bl["s"].iloc[0])
    full_blocks = [int(b) for b, s, e in zip(c.bl["block"], c.bl["s"], c.bl["e"]) if e - s + 1 == E.BLOCK]
    flast, cache, sq_cache = {}, {}, {}

    def fund_end(f):
        if f not in flast:
            flast[f] = min(we, E.fund_last_session(panel, pairs, f))
        return flast[f]

    def get_bars(veh, u, e):
        key = (veh, u, e)
        if key not in cache:
            fund = prim.get(u) if veh == "fund_actual" else None
            wend = fund_end(fund) if veh == "fund_actual" else we
            last = min(e + MAXH, wend)
            vb = E.vehicle_bars(panel, pairs, u, veh, e, last, fund=fund)
            ctx = E.trade_context(panel, u, veh, e, vb, L=2.0, earn=earn, window_end=wend, edge=edge[:, name_j[u]])
            cache[key] = (vb, ctx)
        return cache[key]

    def cum_sq(u, e):
        key = (u, e)
        if key not in sq_cache:
            C = panel.C[u].to_numpy(float)
            seg = C[e:min(e + MAXH, we) + 1]
            lr = np.nan_to_num(np.diff(np.log(seg)), nan=0.0)
            cs = np.zeros(MAXH + 1)
            cs[1:len(lr) + 1] = np.cumsum(lr ** 2)
            cs[len(lr) + 1:] = cs[len(lr)]
            sq_cache[key] = cs
        return sq_cache[key]

    c3_by = {}

    def c3_for(veh):
        if veh in c3_by:
            return c3_by[veh]
        evs = ev_by[veh]
        pool = {}
        for u in sorted(evs["ticker"].unique()):
            j = name_j[u]
            C = panel.C[u].to_numpy(float)
            f = prim.get(u)
            wend = fund_end(f) if veh == "fund_actual" else we
            for i in range(c.i_open, wend):
                if not (np.isfinite(C[i]) and mem[i, j]):
                    continue
                if veh == "fund_actual" and not E.fund_actual_ok(panel, pairs, f, i):
                    continue
                pool.setdefault((u, E.quarter_of(cal[i])), []).append(i)
        dr = E.c3_entries(pool, evs[["ticker", "quarter"]], k=20, seed=E.SEED)
        info = {"pool_cells": len(pool), "pool_sessions": int(sum(len(v) for v in pool.values())), "draws": int(len(dr))}
        c3_by[veh] = (dr, info)
        U.log(f"C3 {veh} {info}")
        return c3_by[veh]

    x0_store = {}

    def g_half(R, h, ep):
        return E.growth_half_kelly(np.asarray(R, float), np.asarray(h, float), np.asarray(ep))

    def run_combo(cb, write=True):
        veh, kind, setting, cad = cb["vehicle"], cb["exit"], cb.get("setting", ""), cb["cadence"]
        cid = cb["id"]
        tc = time.time()
        Lv = 1.0 if veh == "stock" else 2.0
        spec = E.exit_spec(kind, setting or "", H=5, L=Lv)
        cad_run = "K2" if cad == "any" else cad
        evs = ev_by[veh]
        recs, rows, bars = [], [], []
        for nn, evr in enumerate(evs.itertuples(index=False)):
            vb, ctx = get_bars(veh, evr.ticker, evr.entry_i)
            r = E.simulate_exit(vb, evr.entry_i, spec, cad_run, ctx)
            if r is None:
                continue
            recs.append(r); rows.append(nn); bars.append((vb, ctx))
        N = len(recs)
        if N < 2:
            return {"id": cid, "vehicle": veh, "exit": kind, "setting": setting, "cadence": cad, "trades": N,
                    "note": "fewer than 2 trades"}
        sub = evs.iloc[rows].reset_index(drop=True)
        df = pd.DataFrame({kk: [r[kk] for r in recs] for kk in
                           ("entry_i", "exit_i", "entry_px", "ret", "log_ret", "hold", "reason", "hit_target",
                            "hit_stop", "ambiguous", "gap", "close_through", "slippage", "ret_best", "target0", "stop0")})
        df.insert(0, "id", cid)
        df.insert(1, "ticker", sub["ticker"].to_numpy())
        df.insert(2, "signal_date", sub["signal_date"].to_numpy())
        df["exit_date"] = cal[df["exit_i"].to_numpy()]
        df["event_row"] = rows
        df["vix"] = sub["vix"].to_numpy()
        df["edge_at_entry"] = sub["edge"].to_numpy()
        df["regime"] = np.where(df["vix"].to_numpy() < 20.0, "calm", "volatile")
        df["episode"] = E.episode_ids(df["entry_i"].to_numpy())
        df["parts"] = [json.dumps([[int(p[0]), float(p[1]), float(p[2]), p[3]] for p in r["parts"]]) for r in recs]
        ep = df["episode"].to_numpy()
        R = df["ret"].to_numpy(float)
        lg = slog(R)
        h = df["hold"].to_numpy(float)
        m = E.trade_metrics(df)
        out = {"id": cid, "vehicle": veh, "exit": kind, "setting": setting, "cadence": cad,
               "events_offered": int(len(evs)), "trades": m["trades"], "not_taken": int(len(evs) - N),
               "episodes": m["episodes"], "mean": m["mean"], "median": m["median"], "pct_lost": m["pct_lost"],
               "worst": m["worst"], "mean_log": m["mean_log"], "log_growth_per_session": m["log_growth_per_session"],
               "G_half": m["half_kelly"]["G_session"], "G_half_annual": m["half_kelly"]["G_annual"],
               "kelly_f_full": m["half_kelly"]["f_full"], "kelly_shrink": m["half_kelly"]["shrink"],
               "kelly_f_used": m["half_kelly"]["f"], "episode_t": m["episode_t"], "mean_hold": m["mean_hold"],
               "target_hit_rate": m["target_hit_rate"], "stop_hit_rate": m["stop_hit_rate"],
               "gap_through": m["gap_through"], "gap_slippage_mean": m["gap_slippage_mean"],
               "close_through": m["close_through"], "close_through_slippage_mean": m["close_through_slippage_mean"],
               "ambiguous": m["ambiguous"],
               "best_case_mean": m.get("best_case", {}).get("mean", m["mean"]),
               "best_case_G_half": m.get("best_case", {}).get("half_kelly", {}).get("G_session", m["half_kelly"]["G_session"]),
               "mean_log_calm": m.get("mean_log_calm"), "episodes_calm": m.get("episodes_calm"),
               "mean_log_volatile": m.get("mean_log_volatile"), "episodes_volatile": m.get("episodes_volatile"),
               "total_loss_trades": int(np.sum(R <= -0.9999)), "mean_log_floored": float(np.mean(lg)),
               "lgps_floored": float(lg.sum() / h.sum()),
               "window_end_trades": int((df["reason"] == "window_end").sum() + (df["reason"] == "data_end").sum()),
               "exit_reasons": json.dumps(m["exit_reasons"])}

        def bars_of(nn):
            return bars[nn][0]

        c1 = E.control_c1(recs, bars_of)
        df["c1_ret"] = c1
        g1 = g_half(c1, h, ep)
        d1 = lg - slog(c1)
        t1 = E.episode_t(d1, ep)
        out.update(C1_G_half=g1["G_session"], C1_mean_log=float(np.mean(slog(c1))),
                   C1_log_growth_per_session=float(slog(c1).sum() / h.sum()),
                   beyond_holding_time=out["G_half"] - g1["G_session"], exit_vs_C1_mean_log=float(np.mean(d1)),
                   exit_vs_C1_t=t1["t"],
                   exit_vs_C1_p=E.one_sided_p(t1["t"], t1["n_episodes"] - 1) if np.isfinite(t1["t"]) else float("nan"))
        R2, H2 = E.control_c2(recs, bars_of, n_draws=N_C2, seed=E.SEED)
        G2 = np.array([g_half(R2[d], H2[d], ep)["G_session"] for d in range(R2.shape[0])])
        c2m = slog(R2).mean(axis=0)
        d2 = lg - c2m
        t2 = E.episode_t(d2, ep)
        out.update(C2_pctile=E.percentile_of(out["G_half"], G2), C2_G_mean=float(G2.mean()),
                   C2_G_p90=float(np.quantile(G2, 0.9)), excess_over_C2_G=out["G_half"] - float(G2.mean()),
                   exit_vs_C2_mean_log=float(np.mean(d2)), exit_vs_C2_t=t2["t"])
        if kind in FP_EXITS:
            nu1 = x0_store[veh]["nu1"]
            su, sd = E.fp_shifts(cad_run)
            Pp = []
            for r, (vb, ctx) in zip(recs, bars):
                e = r["entry_i"]; off = vb["i0"]
                last = min(e + spec.max_hold, ctx.window_end, off + len(vb["C"]) - 1)
                if kind == "X1" and ctx.earn_exit is not None:
                    last = min(last, ctx.earn_exit)
                T = last - e
                s = ctx.s_daily
                nu0 = -s * s / 2.0 - (0.0 if veh == "stock" else E.SYN_COST[2.0] / E.TRADING_DAYS)
                tg0, st0 = r["target0"], r["stop0"]
                p0 = E.fp_prediction(r["entry_px"], tg0, st0, s, nu0, T, su, sd)
                p1 = E.fp_prediction(r["entry_px"], tg0, st0, s, nu1, T, su, sd)
                Pp.append((p0["p_up"], p0["p_dn"], p0["e_tau"], p1["p_up"], p1["p_dn"], p1["e_tau"]))
            Pp = np.array(Pp, float)
            emp_up = df["hit_target"].to_numpy(float)
            emp_dn = df["hit_stop"].to_numpy(float)
            if kind == "X4":
                emp_dn = (df["hit_stop"].to_numpy(bool) & ~df["hit_target"].to_numpy(bool)).astype(float)
            ok = np.isfinite(Pp[:, 0])
            out["fp_trades"] = int(ok.sum())
            if ok.any():
                for lab, col in (("P0", 0), ("P1", 3)):
                    out[f"{lab}_p_up"] = float(np.mean(Pp[ok, col]))
                    out[f"{lab}_p_dn"] = float(np.mean(Pp[ok, col + 1]))
                    out[f"{lab}_e_tau"] = float(np.mean(Pp[ok, col + 2]))
                    out[f"target_minus_{lab}_t"] = E.episode_t(emp_up[ok] - Pp[ok, col], ep[ok])["t"]
                    out[f"stop_minus_{lab}_t"] = E.episode_t(emp_dn[ok] - Pp[ok, col + 1], ep[ok])["t"]
                out["fp_emp_target_rate"] = float(emp_up[ok].mean())
                out["fp_emp_stop_rate"] = float(emp_dn[ok].mean())
                out["fp_emp_mean_hold"] = float(h[ok].mean())
        if veh != "stock":
            drag = np.empty(N); drag_x0 = np.empty(N); nsyn = np.zeros(N, int)
            for nn, r in enumerate(recs):
                e = r["entry_i"]
                cs = cum_sq(df["ticker"].iat[nn], e)
                tot = sum(p[2] for p in r["parts"])
                drag[nn] = sum(p[2] * cs[min(p[0] - e, MAXH)] for p in r["parts"]) / tot
                drag_x0[nn] = cs[min(5, r["window_end"] - e)]
                nsyn[nn] = int(bars[nn][0].get("n_synth_held", 0)) if veh == "fund_actual" else int(r["exit_i"] - e)
            hx0s = np.array([min(5, r["window_end"] - r["entry_i"]) for r in recs], float)
            out.update(drag_per_trade=float(drag.mean()), drag_per_session=float(drag.sum() / h.sum()),
                       drag_per_trade_X0=float(drag_x0.mean()), drag_per_session_X0=float(drag_x0.sum() / hx0s.sum()),
                       drag_saved_per_trade_vs_X0=float(drag_x0.mean() - drag.mean()),
                       n_synth_bars_in_vehicle_window_mean=float(nsyn.mean()))
        # C3 random-entry placebo
        dr, c3info = c3_for(veh)
        taken = {nn: i for i, nn in enumerate(rows)}
        c3rows = []
        for tr in dr.itertuples(index=False):
            if tr.trade_row not in taken:
                continue
            vb, ctx = get_bars(veh, tr.ticker, tr.entry_i)
            r = E.simulate_exit(vb, tr.entry_i, spec, cad_run, ctx)
            if r is None:
                continue
            c3rows.append((tr.trade_row, tr.ticker, tr.entry_i, r["ret"], r["hold"], r["reason"], r["hit_target"],
                           r["hit_stop"], r["exit_i"]))
        c3 = pd.DataFrame(c3rows, columns=["trade_row", "ticker", "entry_i", "ret", "hold", "reason", "hit_target",
                                           "hit_stop", "exit_i"])
        c3.insert(0, "id", cid)
        c3["episode"] = E.episode_ids(c3["entry_i"].to_numpy())
        g3 = g_half(c3["ret"], c3["hold"], c3["episode"])
        c3m = pd.Series(slog(c3["ret"]), index=c3.index).groupby(c3["trade_row"]).mean()
        df["c3_mean_log"] = df["event_row"].map(c3m).to_numpy(float)
        d3 = lg - df["c3_mean_log"].to_numpy(float)
        okc = np.isfinite(d3)
        t3 = E.episode_t(d3[okc], ep[okc])
        reg = df["regime"].to_numpy()
        c3lgps = float(slog(c3["ret"]).sum() / c3["hold"].sum())
        out.update(C3_trades=int(len(c3)), C3_episodes=int(c3["episode"].nunique()), C3_G_half=g3["G_session"],
                   C3_log_growth_per_session=c3lgps, C3_mean=float(c3["ret"].mean()),
                   C3_mean_log=float(slog(c3["ret"]).mean()), C3_mean_hold=float(c3["hold"].mean()),
                   signal_adds=out["G_half"] - g3["G_session"], signal_adds_raw=out["lgps_floored"] - c3lgps,
                   excess_vs_C3_mean_log=float(np.mean(d3[okc])), excess_vs_C3_t=t3["t"],
                   excess_vs_C3_episodes=t3["n_episodes"],
                   p_one_sided=E.one_sided_p(t3["t"], t3["n_episodes"] - 1) if np.isfinite(t3["t"]) else float("nan"))
        for lab in ("calm", "volatile"):
            sel = okc & (reg == lab)
            out[f"excess_vs_C3_mean_log_{lab}"] = float(np.mean(d3[sel])) if sel.any() else float("nan")
            out[f"excess_vs_C3_episodes_{lab}"] = int(len(np.unique(ep[sel])))
        if kind == "X0":
            x0_store[veh] = {"nu1": float(lg.sum() / h.sum()), "C3_G_half": g3["G_session"], "C3_lgps": c3lgps,
                             "lgps": float(lg.sum() / h.sum()), "G_half": out["G_half"]}
        out["exit_adds"] = g3["G_session"] - x0_store[veh]["C3_G_half"]
        out["exit_adds_raw"] = c3lgps - x0_store[veh]["C3_lgps"]
        out["vs_X0_G_half"] = out["G_half"] - x0_store[veh]["G_half"]
        eb = (df["entry_i"].to_numpy() - s0) // E.BLOCK
        sums = pd.Series(lg).groupby(eb).sum().reindex(full_blocks).fillna(0.0)
        out["entry_block_t"] = E.t_stat(sums.to_numpy())
        why = []
        if cad not in ("K1", "any"):
            why.append("cadence")
        if out["episodes"] < 12:
            why.append("episodes<12")
        if not (out["G_half"] > 0):
            why.append("G_half<=0")
        if not (out["signal_adds"] > 0):
            why.append("signal_adds<=0")
        for lab in ("calm", "volatile"):
            if out[f"excess_vs_C3_episodes_{lab}"] >= 3 and not (out[f"excess_vs_C3_mean_log_{lab}"] > 0):
                why.append(f"C3_excess_{lab}<=0")
        if kind != "X0":
            if not (out["G_half"] > out["C1_G_half"]):
                why.append("G_half<=C1")
            if not (out["C2_pctile"] >= 0.90):
                why.append("C2_pctile<0.90")
        out["eligible_dev"] = len(why) == 0
        out["ineligible_reasons"] = ";".join(why)
        out["seconds"] = round(time.time() - tc, 1)
        if write:
            df.to_parquet(os.path.join(OUT_EX, "trades", f"{cid}.parquet"), index=False)
            c3.to_parquet(os.path.join(OUT_EX, "trades", f"{cid}__C3.parquet"), index=False)
        return out

    order = {"stock": 0, "fund_actual": 1, "fund_synth": 2}
    combos.sort(key=lambda x: (x["cadence"] not in ("K1", "any"), order[x["vehicle"]], x["exit"] != "X0"))
    rows_out = []
    for cb in combos:
        if cb["vehicle"] not in x0_store:
            x0 = next(x for x in combos if x["vehicle"] == cb["vehicle"] and x["exit"] == "X0")
            if x0 is not cb:
                rows_out.append(run_combo(x0))
        if any(r["id"] == cb["id"] for r in rows_out):
            continue
        try:
            o = run_combo(cb)
        except Exception as ex:  # record and continue
            o = {"id": cb["id"], "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
        rows_out.append(o)
        pd.DataFrame(rows_out).to_csv(os.path.join(OUT_EX, "summary.csv"), index=False)
        U.log(f"{cb['id']}: trades {o.get('trades')} ep {o.get('episodes')} G_half {o.get('G_half')} "
              f"C1 {o.get('C1_G_half')} C2pct {o.get('C2_pctile')} sig+ {o.get('signal_adds')} hold {o.get('mean_hold')} "
              f"({o.get('seconds')}s, total {time.time() - t_start:.0f}s)")
    U.log("M09 exits done")


if __name__ == "__main__":
    main(sys.argv)
