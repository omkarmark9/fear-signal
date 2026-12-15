"""R1 exit layer on DEV only (levered round; frozen plan docs/PREREG.md section 7, config.json 'combinations').

Every R1 combination of config.json (86: stock 26, fund_actual 30, fund_synth 30) is run through the frozen engine's
exit simulator (engine.simulate_exit, unchanged) with:
  C1  matched holding time (engine.control_c1)
  C2  200-draw random-exit placebo, seed 20261215 (engine.control_c2), percentile on G_half
  C3  20 random entries per real trade, same name and calendar quarter, seed 20261215 (engine.c3_entries), same rule
      and cadence; X5 on C3 uses the matched real trade's target/stop distances (PREREG 7.3 item 4)
  P0/P1 first-passage predictions (engine.fp_prediction) for X1, X2, X4 (first phase), X5
  the fund variance-drag decomposition (PREREG 7.8)
DEV only: the panel is loaded through 2025-06-30 (engine.load_panel guard); no HOLDOUT session is read.

Run (data paths as arguments):
  python -I -B exits_r1.py run CODE_DIR DATA_DIR PAIRS_CSV EARNINGS_PARQUET CONFIG_JSON VIX_CSV OUT_DIR --phases 1
  python -I -B exits_r1.py merge CODE_DIR OUT_DIR
Phases: 1 stock K1/any; 3 fund_actual K1/any; 4 fund_synth K1/any; 5 K2/K3/KM (all vehicles; '5s','5a','5f' = one
vehicle). C3 runs with each combination (phase 2 of the brief is folded into each phase).
"""
import argparse
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

R1_DROP = -0.10
R1_DV = 1.0e9
R1_QQQ = -0.02
R1_FROM = pd.Timestamp("2022-02-01")
MAXH = 40
K_TOTAL = 285
FP_EXITS = ("X1", "X2", "X4", "X5")


def slog(x):
    """log(1 + R) with R floored at -0.9999 (a total loss -> ln 0.0001 = -9.21), used for t-statistics and paired
    differences only; the engine's unfloored metrics (mean_log, log_growth_per_session) are reported as computed."""
    return np.log1p(np.maximum(np.asarray(x, float), -0.9999))


def phase_of(c):
    if c["cadence"] in ("K1", "any"):
        return {"stock": "1", "fund_actual": "3", "fund_synth": "4"}[c["vehicle"]]
    return {"stock": "5s", "fund_actual": "5a", "fund_synth": "5f"}[c["vehicle"]]


def in_phases(c, phases):
    p = phase_of(c)
    return p in phases or (p.startswith("5") and "5" in phases)


def run(a):
    sys.dont_write_bytecode = True
    sys.path.insert(0, a.code_dir)
    import engine as E

    t_start = time.time()
    phases = set(a.phases.split(","))
    os.makedirs(a.out_dir, exist_ok=True)
    tdir = os.path.join(a.out_dir, "trades")
    pdir = os.path.join(a.out_dir, "parts")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(pdir, exist_ok=True)
    tag = "p" + "_".join(sorted(phases))
    log = open(os.path.join(pdir, f"log_{tag}.txt"), "w")

    def say(*x):
        s = " ".join(str(v) for v in x)
        log.write(s + "\n"); log.flush()
        print(s, flush=True)

    cfg = json.load(open(a.config))
    combos = [c for c in cfg["combinations"] if c["entry"] == "R1"]
    assert len(combos) == 86, len(combos)
    hashes = {"engine.py": E.sha256_file(os.path.join(a.code_dir, "engine.py")), "config.json": E.sha256_file(a.config)}
    say("hashes", hashes)

    panel = E.load_panel(a.data_dir, end=E.DEV_END)
    cal = panel.cal
    assert cal[-1] <= E.DEV_END
    we = len(cal) - 1
    pairs = E.load_pairs(a.pairs)
    earn = E.load_earnings(a.earnings, cal)
    vix = pd.read_csv(a.vix_csv, parse_dates=["date"]).set_index("date")["VIX"]
    vixc = E.vix_on(vix, cal)
    names = E.universe_names(pairs, panel)
    prim = E.primary_funds(pairs, panel)
    dvm = panel.dollar_volume().rolling(20, min_periods=20).mean().shift(1)     # mean over sessions -20..-1
    qqq = panel.stock_returns("QQQ")
    i_sig0 = int(cal.searchsorted(R1_FROM))
    bl = E.blocks(cal, "DEV")
    s0 = int(bl["s"].iloc[0])
    full_blocks = [int(b) for b, s, e in zip(bl["block"], bl["s"], bl["e"]) if e - s + 1 == E.BLOCK]
    say("panel", panel.info, "names", len(names), "we", str(cal[we].date()), "i_sig0", str(cal[i_sig0].date()))

    # ---------------- R1 events ----------------
    ev = []
    n_raw = n_dv = n_q = n_earn = 0
    for u in names:
        r = panel.stock_returns(u)
        d = dvm[u].to_numpy(float)
        for i in np.flatnonzero(np.nan_to_num(r, nan=0.0) <= R1_DROP):
            if i < i_sig0 or i >= we:
                continue
            n_raw += 1
            if not (d[i] >= R1_DV):
                n_dv += 1
                continue
            if not (qqq[i] > R1_QQQ):
                n_q += 1
                continue
            if E.is_earnings_session(earn, u, int(i)):
                n_earn += 1
                continue
            f = prim.get(u)
            ev.append({"ticker": u, "entry_i": int(i), "signal_date": cal[i], "r0": float(r[i]), "dv20": float(d[i]),
                       "qqq0": float(qqq[i]), "vix": float(vixc[i]), "fund_ticker": f,
                       "fund_ok": bool(E.fund_actual_ok(panel, pairs, f, int(i))) if f else False,
                       "quarter": E.quarter_of(cal[i])})
    evdf = pd.DataFrame(ev).sort_values(["entry_i", "ticker"]).reset_index(drop=True)
    evinfo = {"drops_le_10pct_in_window": n_raw, "fail_dv": n_dv, "fail_qqq": n_q, "fail_earnings": n_earn,
              "events": int(len(evdf)), "names": int(evdf["ticker"].nunique()),
              "events_fund_actual": int(evdf["fund_ok"].sum()),
              "episodes": int(len(np.unique(E.episode_ids(evdf["entry_i"]))))}
    say("events", evinfo)
    if "1" in phases or a.write_events:
        evdf.to_csv(os.path.join(a.out_dir, "events_r1_dev.csv"), index=False)
        json.dump(evinfo, open(os.path.join(a.out_dir, "events_r1_dev_counts.json"), "w"), indent=1)

    ev_by = {"stock": evdf, "fund_synth": evdf, "fund_actual": evdf[evdf["fund_ok"]].reset_index(drop=True)}

    # ---------------- bars, contexts ----------------
    flast = {}

    def fund_end(f):
        if f not in flast:
            flast[f] = min(we, E.fund_last_session(panel, pairs, f))
        return flast[f]

    cache = {}

    def get_bars(veh, u, e):
        key = (veh, u, e)
        if key not in cache:
            fund = prim.get(u) if veh == "fund_actual" else None
            wend = fund_end(fund) if veh == "fund_actual" else we
            last = min(e + MAXH, wend)
            vb = E.vehicle_bars(panel, pairs, u, veh, e, last, fund=fund)
            ctx = E.trade_context(panel, u, veh, e, vb, L=2.0, earn=earn, window_end=wend)
            cache[key] = (vb, ctx)
        return cache[key]

    # actual-fund good-bar mask (as in engine.vehicle_bars) to count synthetic sessions inside each hold
    good_mask = {}

    def fund_good(f):
        if f not in good_mask:
            A = panel.bars(f)
            u = pairs.loc[pairs["ticker"] == f, "underlying"].iloc[0]
            rs, rf = panel.stock_returns(u), panel.stock_returns(f)
            g = E.fund_valid_mask(panel, pairs, f) & np.isfinite(A["O"]) & np.isfinite(A["H"]) & np.isfinite(A["L"])
            g &= np.isfinite(rf) & ~(np.isfinite(rs) & (np.abs(rf - 2.0 * np.nan_to_num(rs)) > E.BAD_BAR_TOL))
            good_mask[f] = g
        return good_mask[f]

    sq_cache = {}

    def cum_sq(u, e):
        """cum[h] = sum of squared stock log returns over sessions e+1..e+h (h = 0..MAXH)."""
        key = (u, e)
        if key not in sq_cache:
            C = panel.C[u].to_numpy(float)
            seg = C[e:min(e + MAXH, we) + 1]
            lr = np.diff(np.log(seg))
            lr = np.nan_to_num(lr, nan=0.0)
            cs = np.zeros(MAXH + 1)
            cs[1:len(lr) + 1] = np.cumsum(lr ** 2)
            cs[len(lr) + 1:] = cs[len(lr)]
            sq_cache[key] = cs
        return sq_cache[key]

    # ---------------- C3 pools and draws ----------------
    c3_by = {}

    def c3_for(veh):
        if veh in c3_by:
            return c3_by[veh]
        evs = ev_by[veh]
        pool = {}
        for u in sorted(evs["ticker"].unique()):
            C = panel.C[u].to_numpy(float)
            d = dvm[u].to_numpy(float)
            f = prim.get(u)
            wend = fund_end(f) if veh == "fund_actual" else we
            for i in range(i_sig0, wend):
                if not (np.isfinite(C[i]) and d[i] >= R1_DV):
                    continue
                if E.is_earnings_session(earn, u, i):
                    continue
                if veh == "fund_actual" and not E.fund_actual_ok(panel, pairs, f, i):
                    continue
                pool.setdefault((u, E.quarter_of(cal[i])), []).append(i)
        dr = E.c3_entries(pool, evs[["ticker", "quarter"]], k=20, seed=E.SEED)
        info = {"pool_cells": len(pool), "pool_sessions": int(sum(len(v) for v in pool.values())),
                "draws": int(len(dr)), "real_trades_with_draws": int(dr["trade_row"].nunique()) if len(dr) else 0}
        c3_by[veh] = (dr, info)
        say("C3", veh, info)
        return c3_by[veh]

    # ---------------- one combination ----------------
    x0_store = {}

    def g_half(R, h, ep):
        return E.growth_half_kelly(np.asarray(R, float), np.asarray(h, float), np.asarray(ep))

    def run_combo(c, write=True):
        veh, kind, setting, cad = c["vehicle"], c["exit"], c["setting"], c["cadence"]
        cid = c["id"]
        tc = time.time()
        Lv = 1.0 if veh == "stock" else 2.0
        spec = E.exit_spec(kind, setting, H=5, L=Lv)
        cad_run = "K2" if cad == "any" else cad
        evs = ev_by[veh]
        recs, rows, bars = [], [], []
        for n, evr in enumerate(evs.itertuples(index=False)):
            vb, ctx = get_bars(veh, evr.ticker, evr.entry_i)
            r = E.simulate_exit(vb, evr.entry_i, spec, cad_run, ctx)
            if r is None:
                continue
            recs.append(r); rows.append(n); bars.append((vb, ctx))
        N = len(recs)
        sub = evs.iloc[rows].reset_index(drop=True)
        df = pd.DataFrame({k: [r[k] for r in recs] for k in
                           ("entry_i", "exit_i", "entry_px", "ret", "log_ret", "hold", "reason", "hit_target",
                            "hit_stop", "ambiguous", "gap", "close_through", "slippage", "ret_best", "target0",
                            "stop0")})
        df.insert(0, "id", cid)
        df.insert(1, "ticker", sub["ticker"].to_numpy())
        df.insert(2, "signal_date", sub["signal_date"].to_numpy())
        df["exit_date"] = cal[df["exit_i"].to_numpy()]
        df["event_row"] = rows
        df["fund_ticker"] = sub["fund_ticker"].to_numpy() if veh == "fund_actual" else None
        df["vix"] = sub["vix"].to_numpy()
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
               "best_case_G_half": m.get("best_case", {}).get("half_kelly", {}).get("G_session",
                                                                                     m["half_kelly"]["G_session"]),
               "mean_log_calm": m.get("mean_log_calm"), "episodes_calm": m.get("episodes_calm"),
               "mean_log_volatile": m.get("mean_log_volatile"), "episodes_volatile": m.get("episodes_volatile"),
               "total_loss_trades": int(np.sum(R <= -0.9999)), "mean_log_floored": float(np.mean(lg)),
               "lgps_floored": float(lg.sum() / h.sum()),
               "window_end_trades": int((df["reason"] == "window_end").sum() + (df["reason"] == "data_end").sum()),
               "exit_reasons": json.dumps(m["exit_reasons"])}

        def bars_of(n):
            return bars[n][0]

        # C1
        c1 = E.control_c1(recs, bars_of)
        df["c1_ret"] = c1
        g1 = g_half(c1, h, ep)
        d1 = lg - slog(c1)
        t1 = E.episode_t(d1, ep)
        out.update(C1_G_half=g1["G_session"], C1_mean_log=float(np.mean(slog(c1))),
                   C1_log_growth_per_session=float(slog(c1).sum() / h.sum()),
                   beyond_holding_time_raw=float((lg.sum() - slog(c1).sum()) / h.sum()),
                   beyond_holding_time=out["G_half"] - g1["G_session"], exit_vs_C1_mean_log=float(np.mean(d1)),
                   exit_vs_C1_episode_mean=t1["mean"], exit_vs_C1_t=t1["t"],
                   exit_vs_C1_p=E.one_sided_p(t1["t"], t1["n_episodes"] - 1) if np.isfinite(t1["t"]) else float("nan"))
        # C2
        R2, H2 = E.control_c2(recs, bars_of, n_draws=a.n_c2, seed=E.SEED)
        G2 = np.array([g_half(R2[d], H2[d], ep)["G_session"] for d in range(R2.shape[0])])
        c2m = slog(R2).mean(axis=0)
        df["c2_mean_log"] = c2m
        d2 = lg - c2m
        t2 = E.episode_t(d2, ep)
        out.update(C2_pctile=E.percentile_of(out["G_half"], G2), C2_G_mean=float(G2.mean()),
                   C2_G_p90=float(np.quantile(G2, 0.9)), excess_over_C2_G=out["G_half"] - float(G2.mean()),
                   exit_vs_C2_mean_log=float(np.mean(d2)), exit_vs_C2_t=t2["t"],
                   C2_lgps_mean=float(np.mean(slog(R2).sum(axis=1) / H2.sum(axis=1))),
                   C2_lgps_pctile=E.percentile_of(out["lgps_floored"],
                                                  slog(R2).sum(axis=1) / H2.sum(axis=1)))
        # first passage
        if kind in FP_EXITS:
            nu1 = x0_store[veh]["nu1"]
            su, sd = E.fp_shifts(cad_run)
            P = []
            for r, (vb, ctx) in zip(recs, bars):
                e = r["entry_i"]
                off = vb["i0"]
                last = min(e + spec.max_hold, ctx.window_end, off + len(vb["C"]) - 1)
                if kind == "X1" and ctx.earn_exit is not None:
                    last = min(last, ctx.earn_exit)
                T = last - e
                s = ctx.s_daily
                nu0 = -s * s / 2.0 - (0.0 if veh == "stock" else E.SYN_COST[2.0] / E.TRADING_DAYS)
                p0 = E.fp_prediction(r["entry_px"], r["target0"], r["stop0"], s, nu0, T, su, sd)
                p1 = E.fp_prediction(r["entry_px"], r["target0"], r["stop0"], s, nu1, T, su, sd)
                P.append((p0["p_up"], p0["p_dn"], p0["e_tau"], p1["p_up"], p1["p_dn"], p1["e_tau"]))
            P = np.array(P, float)
            for j, k in enumerate(("p0_up", "p0_dn", "p0_tau", "p1_up", "p1_dn", "p1_tau")):
                df[k] = P[:, j]
            emp_up = df["hit_target"].to_numpy(float)
            emp_dn = df["hit_stop"].to_numpy(float)
            if kind == "X4":            # first phase: initial stop before the scale-out
                emp_dn = (df["hit_stop"].to_numpy(bool) & ~df["hit_target"].to_numpy(bool)).astype(float)
            ok = np.isfinite(P[:, 0])
            out["fp_trades"] = int(ok.sum())
            if ok.any():
                for lab, col in (("P0", 0), ("P1", 3)):
                    out[f"{lab}_p_up"] = float(np.mean(P[ok, col]))
                    out[f"{lab}_p_dn"] = float(np.mean(P[ok, col + 1]))
                    out[f"{lab}_e_tau"] = float(np.mean(P[ok, col + 2]))
                    tu = E.episode_t(emp_up[ok] - P[ok, col], ep[ok])
                    td = E.episode_t(emp_dn[ok] - P[ok, col + 1], ep[ok])
                    out[f"target_minus_{lab}_t"] = tu["t"]
                    out[f"stop_minus_{lab}_t"] = td["t"]
                out["fp_emp_target_rate"] = float(emp_up[ok].mean())
                out["fp_emp_stop_rate"] = float(emp_dn[ok].mean())
                out["fp_emp_mean_hold"] = float(h[ok].mean())
        # fund: synthetic sessions inside holds, drag decomposition
        if veh != "stock":
            drag, drag_x0, dragC2 = np.empty(N), np.empty(N), None
            resid = np.empty(N)
            nsyn = np.zeros(N, int)
            for n, r in enumerate(recs):
                e = r["entry_i"]
                u = df["ticker"].iat[n]
                cs = cum_sq(u, e)
                tot = sum(p[2] for p in r["parts"])
                drag[n] = sum(p[2] * cs[min(p[0] - e, MAXH)] for p in r["parts"]) / tot
                hx0 = min(5, r["window_end"] - e)
                drag_x0[n] = cs[hx0]
                vb = bars[n][0]
                off = vb["i0"]
                Cs = panel.C[u].to_numpy(float)
                rr = 0.0
                for p in r["parts"]:
                    tp = p[0]
                    fx = vb["C"][tp - off] / vb["C"][e - off]
                    flr = math.log(fx) if fx > 0 else float("nan")       # a fund at the -100% floor: no identity
                    slr = math.log(Cs[tp] / Cs[e]) if (np.isfinite(Cs[tp]) and np.isfinite(Cs[e])) else float("nan")
                    rr += p[2] * (flr - 2.0 * slr + cs[min(tp - e, MAXH)] + E.SYN_COST[2.0] * (tp - e) / E.TRADING_DAYS)
                resid[n] = rr / tot
                if veh == "fund_actual":
                    g = fund_good(df["fund_ticker"].iat[n])
                    xi = r["exit_i"]
                    nsyn[n] = int((~g[e + 1:xi + 1]).sum())
            # C2 drag: reproduce control_c2's permutations (same seed, same call order)
            rng = np.random.default_rng(E.SEED)
            hv = [[(p[0] - r["entry_i"], p[2]) for p in r["parts"]] for r in recs]
            d2s, h2s = 0.0, 0.0
            for d in range(a.n_c2):
                perm = rng.permutation(N)
                for n in range(N):
                    parts = hv[perm[n]]
                    tot = sum(f for _, f in parts)
                    cs = cum_sq(df["ticker"].iat[n], recs[n]["entry_i"])
                    wmax = recs[n]["window_end"] - recs[n]["entry_i"]
                    d2s += sum(f * cs[min(hh, wmax, MAXH)] for hh, f in parts) / tot
                    h2s += sum(f * min(hh, wmax) for hh, f in parts) / tot
            df["var_drag"] = drag
            df["var_drag_x0"] = drag_x0
            df["identity_residual"] = resid
            df["n_synth_held"] = nsyn
            hx0s = np.array([min(5, r["window_end"] - r["entry_i"]) for r in recs], float)
            out.update(drag_per_trade=float(drag.mean()), drag_per_session=float(drag.sum() / h.sum()),
                       drag_per_trade_C1=float(drag.mean()), drag_per_session_C1=float(drag.sum() / h.sum()),
                       drag_per_trade_X0=float(drag_x0.mean()), drag_per_session_X0=float(drag_x0.sum() / hx0s.sum()),
                       drag_per_session_C2=float(d2s / max(h2s, 1e-12)),
                       drag_saved_per_trade_vs_X0=float(drag_x0.mean() - drag.mean()),
                       identity_residual_mean=float(np.nanmean(resid)),
                       n_synth_held_mean=float(nsyn.mean()), trades_with_synth_sessions=int((nsyn > 0).sum()))
        # C3
        dr, c3info = c3_for(veh)
        taken = {n: i for i, n in enumerate(rows)}
        c3rows = []
        for tr in dr.itertuples(index=False):
            if tr.trade_row not in taken:
                continue
            vb, ctx = get_bars(veh, tr.ticker, tr.entry_i)
            if kind == "X5":
                rr = recs[taken[tr.trade_row]]
                ctx = dataclasses.replace(ctx, x5_rel=(rr["target0"] / rr["entry_px"] - 1.0,
                                                       rr["stop0"] / rr["entry_px"] - 1.0))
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
        c3n = c3.groupby("trade_row").size()
        df["c3_mean_log"] = df["event_row"].map(c3m).to_numpy(float)
        df["c3_n"] = df["event_row"].map(c3n).fillna(0).astype(int).to_numpy()
        d3 = lg - df["c3_mean_log"].to_numpy(float)
        okc = np.isfinite(d3)
        t3 = E.episode_t(d3[okc], ep[okc])
        reg = df["regime"].to_numpy()
        c3lgps = float(slog(c3["ret"]).sum() / c3["hold"].sum())
        out.update(C3_trades=int(len(c3)), C3_episodes=int(c3["episode"].nunique()), C3_G_half=g3["G_session"],
                   C3_log_growth_per_session=c3lgps, C3_episode_t=g3["t"], C3_kelly_f_full=g3["f_full"],
                   C3_mean=float(c3["ret"].mean()), C3_pct_lost=float((c3["ret"] < 0).mean()),
                   signal_adds_raw=out["lgps_floored"] - c3lgps,
                   C3_mean_log=float(slog(c3["ret"]).mean()), C3_mean_hold=float(c3["hold"].mean()),
                   C3_target_hit_rate=float(c3["hit_target"].mean()), C3_stop_hit_rate=float(c3["hit_stop"].mean()),
                   signal_adds=out["G_half"] - g3["G_session"], excess_vs_C3_mean_log=float(np.mean(d3[okc])),
                   excess_vs_C3_episode_mean=t3["mean"], excess_vs_C3_t=t3["t"], excess_vs_C3_episodes=t3["n_episodes"],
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
        out["vs_X0_lgps"] = out["lgps_floored"] - x0_store[veh]["lgps"]
        # block checks: entry-block sums of log returns (overlap check) and exit-block sums of log(1 + f R) (DSR/PBO)
        eb = (df["entry_i"].to_numpy() - s0) // E.BLOCK
        sums = pd.Series(lg).groupby(eb).sum().reindex(full_blocks).fillna(0.0)
        out["entry_block_t"] = E.t_stat(sums.to_numpy())
        f_used = out["kelly_f_used"]
        xb = (df["exit_i"].to_numpy() - s0) // E.BLOCK
        bser = pd.Series(np.log1p(f_used * R)).groupby(xb).sum().reindex(range(len(bl))).fillna(0.0)
        # selection pre-check (PREREG section 11, events)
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
            df.drop(columns=[], errors="ignore").to_parquet(os.path.join(tdir, f"{cid}.parquet"), index=False)
            c3.to_parquet(os.path.join(tdir, f"{cid}__C3.parquet"), index=False)
            pd.DataFrame({"id": cid, "block": bser.index, "value": bser.to_numpy()}).to_csv(
                os.path.join(tdir, f"{cid}__blocks.csv"), index=False)
        return out

    todo = [c for c in combos if in_phases(c, phases)]
    order = {"1": 0, "3": 1, "4": 2, "5s": 3, "5a": 4, "5f": 5}
    todo.sort(key=lambda c: (order[phase_of(c)], c["exit"] != "X0"))
    say("combos to run", len(todo), "phases", sorted(phases))
    rows_out = []
    part = os.path.join(pdir, f"summary_{tag}.csv")
    for c in todo:
        veh = c["vehicle"]
        if veh not in x0_store:
            x0 = next(cc for cc in combos if cc["vehicle"] == veh and cc["exit"] == "X0")
            if x0 not in todo:
                run_combo(x0, write=False)
        o = run_combo(c)
        rows_out.append(o)
        pd.DataFrame(rows_out).to_csv(part, index=False)
        say(f"{c['id']}: trades {o['trades']} ep {o['episodes']} G_half {o['G_half']:.5f} C1 {o['C1_G_half']:.5f} "
            f"C2pct {o['C2_pctile']:.2f} C3 {o['C3_G_half']:.5f} sig+ {o['signal_adds']:.5f} "
            f"hold {o['mean_hold']:.1f} ({o['seconds']}s, total {time.time() - t_start:.0f}s)")
    say("done", tag, f"{time.time() - t_start:.0f}s")


def merge(a):
    sys.dont_write_bytecode = True
    sys.path.insert(0, a.code_dir)
    import engine as E
    pdir = os.path.join(a.out_dir, "parts")
    fr = [pd.read_csv(os.path.join(pdir, f)) for f in sorted(os.listdir(pdir)) if f.startswith("summary_")]
    s = pd.concat(fr, ignore_index=True).drop_duplicates("id", keep="last")
    p = s["p_one_sided"].to_numpy(float)
    ok = np.isfinite(p)
    hp = np.full(len(p), np.nan)
    hp[ok] = E.holm(p[ok])
    s["holm_within_R1_run"] = hp
    s["bonferroni_K285"] = np.minimum(1.0, K_TOTAL * p)
    order = {"stock": 0, "fund_actual": 1, "fund_synth": 2}
    corder = {"any": 0, "K1": 1, "K2": 2, "K3": 3, "KM": 4}
    s = s.sort_values(["vehicle", "exit", "setting", "cadence"],
                      key=lambda c: c.map(order) if c.name == "vehicle" else (c.map(corder) if c.name == "cadence"
                                                                             else c.fillna("")))
    s.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
    print("summary rows", len(s))
    # K1 vs K2 (and K3, KM) paired by trade
    tdir = os.path.join(a.out_dir, "trades")
    rows = []
    for _, r in s[s["cadence"] == "K1"].iterrows():
        base = r["id"][:-3]
        f1 = os.path.join(tdir, f"{r['id']}.parquet")
        for k in ("K2", "K3", "KM"):
            f2 = os.path.join(tdir, f"{base}-{k}.parquet")
            if not (os.path.exists(f1) and os.path.exists(f2)):
                continue
            x, y = pd.read_parquet(f1), pd.read_parquet(f2)
            mm = x.merge(y, on="event_row", suffixes=("_1", "_2"))
            d = pd.Series(slog(mm["ret_1"]) - slog(mm["ret_2"]))
            t = E.episode_t(d.to_numpy(), mm["episode_1"].to_numpy())
            g2 = s.loc[s["id"] == f"{base}-{k}", "G_half"]
            rows.append({"pair": f"{base}: K1 - {k}", "vehicle": r["vehicle"], "trades": int(len(mm)),
                         "mean_log_diff": float(d.mean()), "episode_t": t["t"], "episodes": t["n_episodes"],
                         "G_half_K1": r["G_half"], f"G_half_other": float(g2.iloc[0]) if len(g2) else float("nan"),
                         "G_half_diff": r["G_half"] - (float(g2.iloc[0]) if len(g2) else float("nan")),
                         "mean_hold_K1": r["mean_hold"],
                         "mean_hold_other": float(s.loc[s["id"] == f"{base}-{k}", "mean_hold"].iloc[0]) if len(g2) else float("nan")})
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "cadence_compare.csv"), index=False)
    print("cadence pairs", len(rows))
    # optional-stopping regression (survey T11): mean log return per trade on mean holding time, R1 stock
    st = s[s["vehicle"] == "stock"]
    reg = {}
    for lab, sel in (("all_cadences", st), ("K1_any", st[st["cadence"].isin(["K1", "any"])])):
        if len(sel) >= 3:
            X = np.c_[np.ones(len(sel)), sel["mean_hold"].to_numpy(float)]
            yv = sel["mean_log"].to_numpy(float)
            b, *_ = np.linalg.lstsq(X, yv, rcond=None)
            res = yv - X @ b
            se = math.sqrt(res @ res / (len(yv) - 2) / ((X[:, 1] - X[:, 1].mean()) ** 2).sum())
            reg[lab] = {"n": int(len(sel)), "intercept": float(b[0]), "slope_per_session": float(b[1]),
                        "slope_se": se, "r2": float(1 - (res @ res) / (((yv - yv.mean()) ** 2).sum()))}
    json.dump(reg, open(os.path.join(a.out_dir, "optional_stopping_regression.json"), "w"), indent=1)
    print(json.dumps(reg))
    # one block-series file for DSR / PBO
    bf = [os.path.join(tdir, f) for f in sorted(os.listdir(tdir)) if f.endswith("__blocks.csv")]
    if bf:
        b = pd.concat([pd.read_csv(f) for f in bf], ignore_index=True)
        b.pivot(index="block", columns="id", values="value").to_csv(os.path.join(a.out_dir, "block_series_dev.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "merge"])
    ap.add_argument("code_dir")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--phases", default="1")
    ap.add_argument("--n-c2", type=int, default=200)
    ap.add_argument("--write-events", action="store_true")
    a = ap.parse_args()
    if a.mode == "run":
        a.data_dir, a.pairs, a.earnings, a.config, a.vix_csv, a.out_dir = a.rest
        run(a)
    else:
        a.out_dir = a.rest[0]
        merge(a)


if __name__ == "__main__":
    main()
