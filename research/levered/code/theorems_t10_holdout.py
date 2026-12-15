"""HOLDOUT copy of code/theorems_t10.py (finalist T10-mix-X2_a10b10-K1; only the window, output folder and the HOLDOUT trade filter differ). Theorem family T10 (growth-optimal size and vehicle for the R1 drop-rebound signal), DEV only, with its exit grid
(26 combinations: X0; X1 'fixed' K1/K2/K3/KM; X2 two settings x K1/K2/K3; X3 K1/K2/K3; X4 K1/K2/K3/KM; X5 two
settings x K1/K2/K3/KM) and the controls C1, C2 (200 draws) and C3 (20 random entries per trade).

Usage: nice -n 19 python -I -B theorems_t10.py <data_dir> <pairs.csv> <earnings.parquet> <config.json> <levered_root>
       --fear-root <project>

Pre-registered: docs/PREREG.md sections 5 (T10), 7.1-7.8; config.json events.T10. Uses code/engine.py unchanged.
R1 events are rebuilt here from the plan's definition (the R1 exit grid itself is a teammate's task).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

EXITS = [("X0", ""), ("X1", "fixed"), ("X2", "a15b10"), ("X2", "a10b10"), ("X3", ""), ("X4", ""), ("X5", "full"),
         ("X5", "mid")]
CADS = {"X0": ["any"], "X1": ["K1", "K2", "K3", "KM"], "X2": ["K1", "K2", "K3"], "X3": ["K1", "K2", "K3"],
        "X4": ["K1", "K2", "K3", "KM"], "X5": ["K1", "K2", "K3", "KM"]}
FIXED_BARRIER = {"X1", "X2", "X5", "X4"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("pairs"); ap.add_argument("earnings"); ap.add_argument("config")
    ap.add_argument("root"); ap.add_argument("--fear-root", default=None)
    ap.add_argument("--c3k", type=int, default=20); ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(a.root, "code"))
    import engine as E
    t0 = time.time()
    cfg = json.load(open(a.config))
    pT10 = {v["id"]: v for v in cfg["variants"]}["T10"]["params"]
    PHI, K2, MIN_EP, H = pT10["phi"], pT10["K2"], pT10["min_prior_episodes"], pT10["H"]
    panel = E.load_panel(a.data_dir, end=E.HO_END, finalists_path=os.path.join(a.root, "docs", "FINALISTS.json"), log_path=os.path.join(a.root, "results", "holdout", "holdout_reads.log"), purpose="T10 HOLDOUT re-run (2nd, with --only) after fix H-1 (P1 drift = DEV value, PREREG 7.7); same finalist T10-mix-X2_a10b10-K1 with X0, K2/K3, C1, C2, C3; no re-selection")
    assert panel.cal[-1] <= E.HO_END
    pairs = E.load_pairs(a.pairs)
    names = E.universe_names(pairs, panel)
    fmap = E.primary_funds(pairs, panel)
    earn = E.load_earnings(a.earnings, panel.cal)
    vix, vinfo = E.load_vix(a.fear_root, os.path.join(a.data_dir, "core.parquet"), E.HO_END, None)
    vix_cal = E.vix_on(vix, panel.cal)
    n = len(panel.cal)
    WEND = n - 1
    out_dir = os.path.join(a.root, "results", "holdout", "T10")
    ex_dir = os.path.join(a.root, "results", "holdout", "T10")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ex_dir, exist_ok=True)

    # ---------------- R1 events (section 7.1) ----------------
    qqq = panel.stock_returns("QQQ")
    dv = panel.dollar_volume()
    start_i = int(panel.cal.searchsorted(pd.Timestamp("2022-02-01")))
    mdv_all = {t: dv[t].rolling(20, min_periods=20).mean().shift(1).to_numpy(float) for t in names}
    ev = []
    for t in names:
        r = panel.stock_returns(t)
        for i in np.flatnonzero(np.nan_to_num(r, nan=0.0) <= -0.10):
            if i < start_i or i >= WEND:
                continue
            if not (mdv_all[t][i] >= 1e9):
                continue
            if not (np.isfinite(qqq[i]) and qqq[i] > -0.02):
                continue
            if E.is_earnings_session(earn, t, int(i)):
                continue
            ev.append((t, int(i)))
    ev = sorted(ev, key=lambda x: (x[1], x[0]))
    print(f"[{time.time()-t0:.0f}s] R1 events on DEV: {len(ev)} (names {len(set(t for t, _ in ev))})", flush=True)

    bars_cache = {}

    def vb_of(t, veh, i, last):
        key = (t, veh, i, last)
        if key not in bars_cache:
            bars_cache[key] = E.vehicle_bars(panel, pairs, t, veh, i, last, fund=fmap.get(t))
        return bars_cache[key]

    def fund_vehicle(t, i):
        f = fmap.get(t)
        if f is not None and E.fund_actual_ok(panel, pairs, f, i):
            return "fund_actual", f, min(WEND, E.fund_last_session(panel, pairs, f))
        return "fund_synth", None, WEND

    # R1 stock X0 trades (history for m_hat) and R1 X0 per fund vehicle (P1 drifts)
    x0 = E.exit_spec("X0", H=H)
    r1 = []
    for t, i in ev:
        last = min(i + 45, WEND)
        vb = vb_of(t, "stock", i, last)
        ctx = E.trade_context(panel, t, "stock", i, vb, L=1.0, earn=earn, window_end=WEND)
        res = E.simulate_exit(vb, i, x0, "K2", ctx)
        if res is None:
            continue
        veh, f, fl = fund_vehicle(t, i)
        vbf = vb_of(t, veh, i, min(i + 45, fl))
        ctxf = E.trade_context(panel, t, veh, i, vbf, L=2.0, earn=earn, window_end=fl)
        resf = E.simulate_exit(vbf, i, x0, "K2", ctxf)
        r1.append({"ticker": t, "i": i, "exit_i": res["exit_i"], "R": res["ret"], "h": res["hold"],
                   "veh": veh, "Rf": resf["ret"] if resf else np.nan, "hf": resf["hold"] if resf else np.nan})
    r1 = pd.DataFrame(r1)
    r1["episode"] = E.episode_ids(r1["i"].to_numpy())
    nu_P1 = {"stock": float(np.log1p(r1["R"]).sum() / r1["h"].sum())}
    for veh in ("fund_actual", "fund_synth"):
        s = r1[(r1["veh"] == veh) & np.isfinite(r1["Rf"])]
        nu_P1[veh] = float(np.log1p(s["Rf"]).sum() / s["hf"].sum()) if len(s) else float("nan")
    # Fix H-1 (checker part 2, 2026-12-15): PREREG 7.7 fixes P1's drift at "the source's DEV mean log return per
    # session of its X0 trades in that vehicle (the same DEV value on HOLDOUT)". The first run used all 278 R1 X0
    # trades (DEV + HOLDOUT). The DEV value is read from the DEV run's own summary (results/dev/T10/summary.json).
    nu_P1_allwindow = dict(nu_P1)
    nu_P1 = {k: float(v) for k, v in json.load(open(os.path.join(a.root, "results", "dev", "T10", "summary.json")))["P1_drifts"].items()}
    print(f"[fix H-1] P1 drifts all-window (superseded) {nu_P1_allwindow}; DEV values used {nu_P1}", flush=True)
    # synthetic-fund X0 on every event (for the fund_synth P1 drift when few events are synthetic)
    print(f"[{time.time()-t0:.0f}s] R1 X0 stock trades {len(r1)}, episodes {r1['episode'].nunique()}, mean "
          f"{r1['R'].mean():+.4f}; P1 drifts {nu_P1}", flush=True)

    # ---------------- T10 sizing rule ----------------
    ewv = {t: panel.features(t)["ewma_var"] for t in names}
    r1_exit = r1["exit_i"].to_numpy(); r1_i = r1["i"].to_numpy(); r1_R = r1["R"].to_numpy(); r1_h = r1["h"].to_numpy()

    def size_at(t, i):
        prior = r1_exit < i                      # completed strictly before the decision session
        if prior.sum() == 0:
            return dict(e=0.0, m_hat=np.nan, v_hat=np.nan, lam=np.nan, t_ep=np.nan, n_ep=0)
        ep = E.episode_ids(r1_i[prior])
        n_ep = int(len(np.unique(ep)))
        v_hat = float(ewv[t][i] * E.TRADING_DAYS)
        if n_ep < MIN_EP or not np.isfinite(v_hat):
            return dict(e=0.0, m_hat=np.nan, v_hat=v_hat, lam=np.nan, t_ep=np.nan, n_ep=n_ep)
        tt = E.episode_t(r1_R[prior], ep)["t"]
        lam = tt * tt / (1 + tt * tt) if np.isfinite(tt) else 0.0
        mlog = E.TRADING_DAYS * float(np.log1p(r1_R[prior]).sum() / r1_h[prior].sum())
        m_hat = lam * mlog + v_hat / 2.0
        e = float(E.kelly_frontier(m_hat, v_hat, phi=PHI, K2=K2, b=1.0, e_max=2.0))
        return dict(e=e, m_hat=m_hat, v_hat=v_hat, lam=lam, t_ep=tt, n_ep=n_ep)

    def legs(e):
        wS = min(e, 1.0) if e <= 1 else 2.0 - e
        wF = max(e - 1.0, 0.0)
        return wS, wF

    trades = []
    for t, i in ev:
        sz = size_at(t, i)
        wS, wF = legs(sz["e"])
        veh, f, fl = fund_vehicle(t, i)
        trades.append({"ticker": t, "i": i, "date": panel.cal[i], **sz, "wS": wS, "wF": wF, "fund_vehicle": veh,
                       "fund_ticker": f, "fund_last": fl, "quarter": E.quarter_of(panel.cal[i]),
                       "regime": "calm" if vix_cal[i] < 20 else "volatile"})
    T = pd.DataFrame(trades)
    T.to_csv(os.path.join(out_dir, "events_sized.csv"), index=False)
    live = T[(T["e"] > 0) & (pd.to_datetime(T["date"]) >= E.HO_START)].reset_index(drop=True)
    live["episode"] = E.episode_ids(live["i"].to_numpy())
    print(f"[{time.time()-t0:.0f}s] T10 events {len(T)}, sized > 0: {len(live)}, episodes {live['episode'].nunique()}, "
          f"mean e {live['e'].mean():.3f}, with fund leg {(live['wF'] > 0).sum()} "
          f"(actual {((live['wF'] > 0) & (live['fund_vehicle'] == 'fund_actual')).sum()})", flush=True)

    # plan-format entries (section 14): T10 rows carry vehicle 'stock' and size = e
    pass  # HOLDOUT run: no variant file is written (results/holdout/T10/events_sized.csv holds the events)

    # ---------------- C3 pool: eligible random-entry sessions per (name, quarter) ----------------
    pool = {}
    for t in sorted(set(live["ticker"])):
        c = panel.C[t].to_numpy(float)
        for j in range(start_i, WEND):
            if not np.isfinite(c[j]) or not (mdv_all[t][j] >= 1e9) or E.is_earnings_session(earn, t, j):
                continue
            pool.setdefault((t, E.quarter_of(panel.cal[j])), []).append(j)
    c3 = E.c3_entries(pool, live[["ticker", "quarter"]], k=a.c3k, seed=E.SEED)
    c3_rows = []
    for _, r in c3.iterrows():
        j = int(r["entry_i"])
        sz = size_at(r["ticker"], j)
        wS, wF = legs(sz["e"])
        veh, f, fl = fund_vehicle(r["ticker"], j)
        c3_rows.append({"trade_row": int(r["trade_row"]), "ticker": r["ticker"], "i": j, "e": sz["e"], "wS": wS,
                        "wF": wF, "fund_vehicle": veh, "fund_last": fl})
    c3 = pd.DataFrame(c3_rows)
    print(f"[{time.time()-t0:.0f}s] C3 random entries {len(c3)} ({len(c3) / max(len(live), 1):.1f} per trade); "
          f"sized > 0: {(c3['e'] > 0).sum()}", flush=True)

    def run_leg(t, i, veh, last_cap, kind, setting, cad, x5_rel=None):
        L = 1.0 if veh == "stock" else 2.0
        spec = E.exit_spec(kind, setting, H=H, L=L)
        last = min(i + spec.max_hold + 1, last_cap)
        vb = vb_of(t, veh, i, last)
        ctx = E.trade_context(panel, t, veh, i, vb, L=L, earn=earn, window_end=last_cap)
        if x5_rel is not None:
            ctx.x5_rel = x5_rel
        res = E.simulate_exit(vb, i, spec, "K2" if cad == "any" else cad, ctx)
        if res is not None:
            res["n_synth_held"] = vb.get("n_synth_held", 0)
            res["s_daily"] = ctx.s_daily
            res["_bars"] = vb
            res["last_i"] = min(i + spec.max_hold, last_cap)
            if kind == "X1" and ctx.earn_exit is not None:
                res["last_i"] = min(res["last_i"], ctx.earn_exit)
        return res

    def g_own(R, h):
        R = np.asarray(R, float); h = np.asarray(h, float)
        return float(np.sum(np.log1p(R)) / max(np.sum(h), 1e-12))

    rows = []
    only = [x for x in a.only.split(",") if x]
    x0_c3 = None
    for kind, setting in EXITS:
        for cad in CADS[kind]:
            cid = f"T10-mix-{kind}{'_' + setting if setting else ''}-{cad}"
            if only and cid not in only:
                continue
            recs, legS, legF = [], [], []
            for k_, r in live.iterrows():
                rs = run_leg(r["ticker"], r["i"], "stock", WEND, kind, setting, cad)
                rf = run_leg(r["ticker"], r["i"], r["fund_vehicle"], r["fund_last"], kind, setting, cad)
                if rs is None or rf is None:     # X1: earnings exit at or before entry (not taken)
                    continue
                wS, wF = r["wS"], r["wF"]
                R = wS * rs["ret"] + wF * rf["ret"]
                Rb = wS * rs["ret_best"] + wF * rf["ret_best"]
                h = (wS * rs["hold"] + wF * rf["hold"]) / (wS + wF)
                recs.append({"row": k_, "ticker": r["ticker"], "i": int(r["i"]), "date": r["date"], "e": r["e"],
                             "wS": wS, "wF": wF, "fund_vehicle": r["fund_vehicle"], "R": R, "R_best": Rb, "h": h,
                             "R_S": rs["ret"], "h_S": rs["hold"], "reason_S": rs["reason"], "R_F": rf["ret"],
                             "h_F": rf["hold"], "reason_F": rf["reason"], "hitT_S": rs["hit_target"],
                             "hitS_S": rs["hit_stop"], "hitT_F": rf["hit_target"], "hitS_F": rf["hit_stop"],
                             "amb": bool(rs["ambiguous"] and wS > 0) or bool(rf["ambiguous"] and wF > 0),
                             "gap_S": rs["gap"], "gap_F": rf["gap"], "ct_S": rs["close_through"],
                             "ct_F": rf["close_through"], "slip_S": rs["slippage"], "slip_F": rf["slippage"],
                             "n_synth_held_F": rf["n_synth_held"], "regime": r["regime"], "episode": r["episode"],
                             "tgt0_S": rs["target0"], "stp0_S": rs["stop0"], "tgt0_F": rf["target0"],
                             "stp0_F": rf["stop0"], "s_S": rs["s_daily"], "s_F": rf["s_daily"],
                             "T_S": rs["last_i"] - int(r["i"]), "T_F": rf["last_i"] - int(r["i"]),
                             "E_S": rs["entry_px"], "E_F": rf["entry_px"],
                             "exit_i_S": int(rs["exit_i"]), "exit_i_F": int(rf["exit_i"]),
                             "exit_i": int(max(rs["exit_i"] if wS > 0 else -1, rf["exit_i"] if wF > 0 else -1))})
                legS.append(rs); legF.append(rf)
            tr = pd.DataFrame(recs)
            if tr.empty:
                continue
            tr["episode"] = E.episode_ids(tr["i"].to_numpy())
            wS_, wF_ = tr["wS"].to_numpy(), tr["wF"].to_numpy()
            # C1
            c1S = E.control_c1(legS, lambda m: legS[m]["_bars"])
            c1F = E.control_c1(legF, lambda m: legF[m]["_bars"])
            tr["R_C1"] = wS_ * c1S + wF_ * c1F
            # C2 (legs permuted together: same seed and trade count -> the same permutation per draw)
            R2S, H2S = E.control_c2(legS, lambda m: legS[m]["_bars"], n_draws=a.draws, seed=E.SEED)
            R2F, H2F = E.control_c2(legF, lambda m: legF[m]["_bars"], n_draws=a.draws, seed=E.SEED)
            R2 = wS_[None, :] * R2S + wF_[None, :] * R2F
            H2 = (wS_[None, :] * H2S + wF_[None, :] * H2F) / (wS_ + wF_)[None, :]
            g2 = np.array([g_own(R2[d], H2[d]) for d in range(a.draws)])
            tr["c2_mean_log"] = np.log1p(R2).mean(axis=0)
            tr["x_c2"] = np.log1p(tr["R"]) - tr["c2_mean_log"]
            et2 = E.episode_t(tr["x_c2"], tr["episode"])
            G = g_own(tr["R"], tr["h"])
            # C3
            c3r = []
            for _, q in c3[c3["trade_row"].isin(tr["row"])].iterrows():
                m = tr[tr["row"] == q["trade_row"]].iloc[0]
                if q["e"] <= 0:
                    c3r.append({"trade_row": q["trade_row"], "R": 0.0, "h": 0.0, "lg": 0.0, "sized": False})
                    continue
                relS = (m["tgt0_S"] / m["E_S"] - 1, m["stp0_S"] / m["E_S"] - 1) if kind == "X5" else None
                relF = (m["tgt0_F"] / m["E_F"] - 1, m["stp0_F"] / m["E_F"] - 1) if kind == "X5" else None
                qs = run_leg(q["ticker"], int(q["i"]), "stock", WEND, kind, setting, cad, relS)
                qf = run_leg(q["ticker"], int(q["i"]), q["fund_vehicle"], int(q["fund_last"]), kind, setting, cad,
                             relF)
                if qs is None or qf is None:
                    continue
                Rq = q["wS"] * qs["ret"] + q["wF"] * qf["ret"]
                hq = (q["wS"] * qs["hold"] + q["wF"] * qf["hold"]) / (q["wS"] + q["wF"])
                c3r.append({"trade_row": q["trade_row"], "R": Rq, "h": hq, "lg": math.log1p(Rq), "sized": True})
            c3r = pd.DataFrame(c3r)
            G3 = g_own(c3r["R"], c3r["h"]) if len(c3r) else float("nan")
            if kind == "X0":
                x0_c3 = G3
            mlog3 = c3r.groupby("trade_row")["lg"].mean() if len(c3r) else pd.Series(dtype=float)
            tr["c3_mean_log"] = tr["row"].map(mlog3)
            tr["x_c3"] = np.log1p(tr["R"]) - tr["c3_mean_log"]
            tr["x_c1"] = np.log1p(tr["R"]) - np.log1p(tr["R_C1"])
            ok3 = tr["x_c3"].notna()
            et3 = E.episode_t(tr.loc[ok3, "x_c3"], tr.loc[ok3, "episode"])
            et1 = E.episode_t(tr["x_c1"], tr["episode"])
            # metrics
            R = tr["R"].to_numpy(float); lg = np.log1p(R)
            hk = E.growth_half_kelly(R, tr["h"].to_numpy(float), tr["episode"].to_numpy())
            fp = fp_stats(E, tr, kind, cad, nu_P1) if kind in FIXED_BARRIER else {}
            # fund drag decomposition (section 7.8) for fund legs
            drag = fund_drag(E, panel, tr, legF, H)
            rr = {"combination": cid, "entry": "T10", "vehicle": "mix", "exit": kind, "setting": setting,
                  "cadence": cad, "kind": "event", "trades": int(len(tr)), "episodes": int(tr["episode"].nunique()),
                  "mean": float(R.mean()), "median": float(np.median(R)), "pct_lost": float((R < 0).mean()),
                  "worst": float(R.min()), "mean_log": float(lg.mean()), "G_own_session": G,
                  "G_own_annual": G * E.TRADING_DAYS, "log_growth_per_session": G,
                  "G_half_session_info": hk["G_session"], "half_kelly_f_info": hk["f"],
                  "episode_t_R": E.episode_t(R, tr["episode"])["t"], "mean_hold": float(tr["h"].mean()),
                  "mean_e": float(tr["e"].mean()), "trades_with_fund_leg": int((tr["wF"] > 0).sum()),
                  "fund_leg_actual": int(((tr["wF"] > 0) & (tr["fund_vehicle"] == "fund_actual")).sum()),
                  "fund_leg_sessions_synthetic": int(tr.loc[tr["wF"] > 0, "n_synth_held_F"].sum()),
                  "target_hit_rate_stock_leg": float(tr["hitT_S"].mean()),
                  "stop_hit_rate_stock_leg": float(tr["hitS_S"].mean()),
                  "target_hit_rate_fund_leg": float(tr.loc[tr["wF"] > 0, "hitT_F"].mean()) if (tr["wF"] > 0).any() else float("nan"),
                  "stop_hit_rate_fund_leg": float(tr.loc[tr["wF"] > 0, "hitS_F"].mean()) if (tr["wF"] > 0).any() else float("nan"),
                  **fp,
                  "gap_through": int((tr["gap_S"] & (tr["wS"] > 0)).sum() + (tr["gap_F"] & (tr["wF"] > 0)).sum()),
                  "gap_slippage_mean": _mean(list(tr.loc[tr["gap_S"] & (tr["wS"] > 0), "slip_S"]) +
                                             list(tr.loc[tr["gap_F"] & (tr["wF"] > 0), "slip_F"])),
                  "close_through": int((tr["ct_S"] & (tr["wS"] > 0)).sum() + (tr["ct_F"] & (tr["wF"] > 0)).sum()),
                  "close_through_slippage_mean": _mean(list(tr.loc[tr["ct_S"] & (tr["wS"] > 0), "slip_S"]) +
                                                       list(tr.loc[tr["ct_F"] & (tr["wF"] > 0), "slip_F"])),
                  "same_bar_ambiguous": int(tr["amb"].sum()),
                  "best_case_G_own_session": g_own(tr["R_best"], tr["h"]),
                  "best_case_mean": float(tr["R_best"].mean()),
                  "C1_G_own_session": g_own(tr["R_C1"], tr["h"]), "excess_over_C1_G": G - g_own(tr["R_C1"], tr["h"]),
                  "excess_over_C1_mean_log": et1["mean"], "excess_over_C1_t": et1["t"],
                  "C2_median_G": float(np.median(g2)), "C2_p90_G": float(np.quantile(g2, 0.9)),
                  "C2_percentile": E.percentile_of(G, g2), "excess_over_C2_median_G": G - float(np.median(g2)),
                  "excess_over_C2_mean_log": et2["mean"], "excess_over_C2_t": et2["t"],
                  "C3_entries": int(len(c3r)), "C3_entries_sized": int(c3r["sized"].sum()) if len(c3r) else 0,
                  "C3_G_own_session": G3, "signal_adds_G": G - G3,
                  "exit_adds_G": (G3 - x0_c3) if x0_c3 is not None else float("nan"),
                  "excess_over_C3_mean_log": et3["mean"], "excess_over_C3_t": et3["t"],
                  "excess_over_C3_episodes": et3["n_episodes"],
                  "one_sided_p_vs_C3": float(E.one_sided_p(et3["t"], et3["n_episodes"] - 1)) if np.isfinite(et3["t"]) else float("nan"),
                  "excess_over_C3_calm": float(tr.loc[ok3 & (tr["regime"] == "calm"), "x_c3"].mean()),
                  "excess_over_C3_volatile": float(tr.loc[ok3 & (tr["regime"] == "volatile"), "x_c3"].mean()),
                  "episodes_calm": int(tr.loc[tr["regime"] == "calm", "episode"].nunique()),
                  "episodes_volatile": int(tr.loc[tr["regime"] == "volatile", "episode"].nunique()),
                  "mean_log_calm": float(lg[(tr["regime"] == "calm").to_numpy()].mean()) if (tr["regime"] == "calm").any() else float("nan"),
                  "mean_log_volatile": float(lg[(tr["regime"] == "volatile").to_numpy()].mean()) if (tr["regime"] == "volatile").any() else float("nan"),
                  "exit_reasons_stock_leg": json.dumps(tr["reason_S"].value_counts().to_dict()),
                  "exit_reasons_fund_leg": json.dumps(tr.loc[tr["wF"] > 0, "reason_F"].value_counts().to_dict()),
                  **drag}
            if tr["h"].max() > 5:
                bl = E.blocks(panel.cal, "HOLDOUT")
                tr["block"] = E.block_of(tr["i"].to_numpy(), bl)
                bs = tr.groupby("block")["x_c3"].sum()
                rr["block_sum_t_x_c3"] = E.t_stat(bs.to_numpy())
            rows.append(rr)
            cd = os.path.join(out_dir, "exits", cid)
            os.makedirs(cd, exist_ok=True)
            tr.drop(columns=[c for c in tr.columns if c.startswith("_")]).to_parquet(os.path.join(cd, "trades.parquet"),
                                                                                    index=False)
            if len(c3r):
                c3r.to_parquet(os.path.join(cd, "c3_trades.parquet"), index=False)
            with open(os.path.join(cd, "metrics.json"), "w") as fh:
                json.dump(rr, fh, indent=1, default=float)
            pd.DataFrame(rows).to_csv(os.path.join(ex_dir, "t10_holdout_summary.csv"), index=False)
            print(f"[{time.time()-t0:.0f}s] {cid}: trades {rr['trades']} ep {rr['episodes']} mean {rr['mean']:+.4f} "
                  f"G_own/yr {rr['G_own_annual']:+.3f}; C1 {rr['C1_G_own_session']*252:+.3f}; C2 pct "
                  f"{rr['C2_percentile']:.2f}; C3 {G3*252:+.3f} -> signal adds {rr['signal_adds_G']*252:+.3f}/yr "
                  f"(t vs C3 {et3['t']:.2f}); exit adds {rr['exit_adds_G']*252:+.3f}", flush=True)
    # summary of the variant itself (X0 = the variant's own horizon)
    x0r = [r for r in rows if r["exit"] == "X0"]
    if x0r:
        s = x0r[0]
        line = (f"T10 HOLDOUT: {s['trades']} sized R1 trades ({s['episodes']} episodes) of {len(T)} R1 events; mean e "
                f"{s['mean_e']:.2f}; X0 mean {s['mean']:+.4f}, G_own {s['G_own_annual']:+.3f}/yr per session held; "
                f"signal adds vs C3 {s['signal_adds_G']*252:+.3f}/yr (episode t of excess {s['excess_over_C3_t']:.2f})")
        open(os.path.join(out_dir, "summary.txt"), "w").write(line + "\n")
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump({"variant_id": "T10", "window": "HOLDOUT", "r1_events": len(T), "r1_events_names": int(T["ticker"].nunique()),
                       "sized_trades": int(len(live)), "P1_drifts": nu_P1, "P1_drifts_allwindow_superseded_by_fix_H1": nu_P1_allwindow, "vix_source": vinfo.get("source"),
                       "x0": s, "combinations_run": [r["combination"] for r in rows]}, fh, indent=1, default=float)
        # per-underlying
        pu = live.groupby("ticker").agg(events=("i", "size"), mean_e=("e", "mean")).reset_index()
        pu.to_csv(os.path.join(out_dir, "per_name.csv"), index=False)
        print(line, flush=True)
    print(f"[{time.time()-t0:.0f}s] done", flush=True)


def _mean(x):
    x = [v for v in x if np.isfinite(v)]
    return float(np.mean(x)) if x else 0.0


def fp_stats(E, tr, kind, cad, nu_P1):
    """First-passage predictions (section 7.7) per leg: P0 martingale and P1 fitted drift, vs empirical hit rates."""
    up, dn = E.fp_shifts(cad)
    out = {}
    for leg, wcol in (("S", "wS"), ("F", "wF")):
        sub = tr[tr[wcol] > 0]
        if sub.empty:
            continue
        p0u, p0d, p0t, p1u, p1d, p1t = [], [], [], [], [], []
        for _, r in sub.iterrows():
            s = r[f"s_{leg}"]
            Tm = int(r[f"T_{leg}"])
            carry = 0.0 if leg == "S" else 0.118 / 252
            nu0 = -s * s / 2 - carry
            veh = "stock" if leg == "S" else r["fund_vehicle"]
            nu1 = nu_P1.get(veh, float("nan"))
            a0 = E.fp_prediction(r[f"E_{leg}"], r[f"tgt0_{leg}"], r[f"stp0_{leg}"], s, nu0, Tm, up, dn)
            p0u.append(a0["p_up"]); p0d.append(a0["p_dn"]); p0t.append(a0["e_tau"])
            if np.isfinite(nu1):
                a1 = E.fp_prediction(r[f"E_{leg}"], r[f"tgt0_{leg}"], r[f"stp0_{leg}"], s, nu1, Tm, up, dn)
                p1u.append(a1["p_up"]); p1d.append(a1["p_dn"]); p1t.append(a1["e_tau"])
        nm = "stock_leg" if leg == "S" else "fund_leg"
        out[f"fp_P0_p_up_{nm}"] = float(np.nanmean(p0u)) if p0u else float("nan")
        out[f"fp_P0_p_dn_{nm}"] = float(np.nanmean(p0d)) if p0d else float("nan")
        out[f"fp_P0_e_tau_{nm}"] = float(np.nanmean(p0t)) if p0t else float("nan")
        out[f"fp_P1_p_up_{nm}"] = float(np.nanmean(p1u)) if p1u else float("nan")
        out[f"fp_P1_p_dn_{nm}"] = float(np.nanmean(p1d)) if p1d else float("nan")
        out[f"fp_P1_e_tau_{nm}"] = float(np.nanmean(p1t)) if p1t else float("nan")
        hit = sub[f"hitT_{leg}"].astype(float).to_numpy()
        if p0u and np.isfinite(np.nanmean(p0u)):
            d = hit - np.asarray(p0u, float)
            ok = np.isfinite(d)
            out[f"fp_target_minus_P0_t_{nm}"] = E.episode_t(d[ok], sub["episode"].to_numpy()[ok])["t"]
    return out


def fund_drag(E, panel, tr, legF, H):
    """Section 7.8 for fund legs: variance drag = sum of the held sessions' squared stock log returns, per session held,
    for the rule and for its C1 (same holds) and X0 (H sessions)."""
    sel = tr["wF"].to_numpy() > 0
    if not sel.any():
        return {"fund_drag_per_session_rule": float("nan"), "fund_drag_per_session_x0": float("nan")}
    vd, hs, vd0 = [], [], []
    for k, r in enumerate(tr.itertuples()):
        if not sel[k]:
            continue
        c = panel.C[r.ticker].to_numpy(float)
        i = r.i
        hF = max(int(round(r.h_F)), 1)
        lr = np.diff(np.log(c[i:i + hF + 1]))
        lr0 = np.diff(np.log(c[i:i + H + 1]))
        vd.append(np.nansum(lr ** 2)); hs.append(hF); vd0.append(np.nansum(lr0 ** 2) / H)
    return {"fund_drag_per_session_rule": float(np.sum(vd) / max(np.sum(hs), 1)),
            "fund_drag_per_session_x0": float(np.mean(vd0))}


if __name__ == "__main__":
    main()
