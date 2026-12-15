"""Theorem family, path variants T01-T09 and their X7 circuit-breaker versions, DEV only (pool T).

Usage (from anywhere; data paths as arguments; run with -I -B):
  nice -n 19 python -I -B theorems_paths.py <data_dir> <pairs.csv> <config.json> <levered_root> --fear-root <project>

Pre-registered in docs/PREREG.md sections 4, 5 (T01-T09), 6, 7.2 (X7), 7.3 note 6, 7.5 (X7 spell placebo), 9.
Uses only code/engine.py (unchanged). Writes:
  results/dev/<Txx>/daily.parquet      per-underlying daily sleeve returns (run_paths output)
  results/dev/<Txx>/blocks.csv         per-block cross-name excess vs hold-stock (and vs hold-fund)
  results/dev/<Txx>/per_name.csv       per-name block excess vs hold-stock (IR, t), named pairs flagged
  results/dev/<Txx>/summary.json + summary.txt (one line)
  results/variants/<Txx>/targets.parquet + meta.json (engine.write_variant; plan section 14)
  results/dev/exits_theorems/x7_summary.csv (one row per X7 combination) + x7/<combination>/daily.parquet
No HOLDOUT date is loaded: the panel is built through 2025-06-30 only (engine.load_panel end=DEV_END).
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("pairs")
    ap.add_argument("config")
    ap.add_argument("root")
    ap.add_argument("--fear-root", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-x7", action="store_true")
    ap.add_argument("--draws", type=int, default=200)
    a = ap.parse_args(argv)
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(a.root, "code"))
    import engine as E

    t0 = time.time()
    cfg = json.load(open(a.config))
    var_cfg = {v["id"]: v for v in cfg["variants"]}
    panel = E.load_panel(a.data_dir, end=E.DEV_END, purpose="theorem paths DEV")
    assert panel.cal[-1] <= E.DEV_END
    pairs = E.load_pairs(a.pairs)
    names = E.universe_names(pairs, panel)
    fmap = E.primary_funds(pairs, panel)
    bl = E.blocks(panel.cal, "DEV")
    mem = E.block_universe(panel, names, bl)
    FB = 15
    runs = E.member_runs(mem, bl, first_block=FB)
    blp = bl[bl["block"] >= FB]
    vix, vinfo = E.load_vix(a.fear_root, os.path.join(a.data_dir, "core.parquet"), E.DEV_END, None)
    vix_cal = E.vix_on(vix, panel.cal)
    reg = E.block_regime(bl, vix_cal)
    n = len(panel.cal)
    i_open = int(bl.loc[bl["block"] == FB, "s"].iloc[0]) - 1
    idx = np.arange(n)
    weekly = (idx >= i_open) & ((idx - i_open) % 5 == 0)
    monthly = np.zeros(n, bool)
    monthly[[int(s) - 1 for s in bl.loc[bl["block"] >= FB, "s"]]] = True
    daily = idx >= i_open
    print(f"[{time.time()-t0:.0f}s] panel {panel.info['sessions']} sessions, names {len(names)}, run names {len(runs)}, "
          f"i_open {i_open} ({panel.cal[i_open].date()}), vix {vinfo.get('source')}", flush=True)

    dev_root = os.path.join(a.root, "results", "dev")
    var_root = os.path.join(a.root, "results", "variants")
    ex_root = os.path.join(dev_root, "exits_theorems")
    os.makedirs(ex_root, exist_ok=True)

    # ---------------- benchmarks on the same runs ----------------
    hold_stock = E.constant_paths(panel, pairs, runs, fmap, 1.0)
    hold_fund = E.constant_paths(panel, pairs, runs, fmap, 2.0)
    print(f"[{time.time()-t0:.0f}s] benchmarks done", flush=True)

    # ---------------- forecasts ----------------
    run_names = sorted(runs)
    ewv = {t: panel.features(t)["ewma_var"] * E.TRADING_DAYS for t in names}
    rv = pd.DataFrame({t: E.rv_daily(panel.O[t].to_numpy(float), panel.H[t].to_numpy(float),
                                     panel.L[t].to_numpy(float), panel.C[t].to_numpy(float)) for t in names},
                      index=panel.cal)
    refits = E.refit_schedule(bl, FB)
    har = E.har_walkforward(rv, refits, h=21, embargo=5, min_train=250)
    print(f"[{time.time()-t0:.0f}s] HAR walk-forward done; refits {len(refits)}; first forecast session "
          f"{har.dropna(how='all').index[0].date()}", flush=True)

    def thorp_m(t):
        r = pd.Series(panel.stock_returns(t))
        mu = r.rolling(252, min_periods=250).mean()
        sd = r.rolling(252, min_periods=250).std(ddof=1)
        tt = mu / (sd / math.sqrt(252))
        lam = tt ** 2 / (1 + tt ** 2)
        return (lam * np.maximum(0.0, 252 * mu)).to_numpy(), tt.to_numpy()

    def vm_e(t):
        r = pd.Series(panel.stock_returns(t))
        rv21 = 252 * (r ** 2).rolling(21, min_periods=21).mean()
        inv = 1.0 / rv21.where(rv21 > 0)
        c = 1.0 / inv.expanding(min_periods=1).mean()
        e = np.minimum(c / rv21, 2.0)
        return e.to_numpy(), rv21.to_numpy(), c.to_numpy()

    def sma_state(t):
        c = panel.C[t].to_numpy(float)
        s = E.sma(c, 200)
        above = c > s
        ok = np.isfinite(c) & np.isfinite(s)
        return above, ok

    M_PRIOR = cfg["decision_constants"]["m_prior"]
    PHI = cfg["decision_constants"]["phi"]
    K2 = cfg["decision_constants"]["K2"]
    specs = {}
    for vid in ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09"]:
        tg, dc, mh, vh = {}, {}, {}, {}
        p = var_cfg[vid]["params"]
        for t in run_names:
            if vid == "T01":
                v = ewv[t]; m = np.full(n, M_PRIOR)
                e = E.kelly_frontier(m, v, phi=PHI, K2=K2, b=1.0, e_max=2.0)
                e = np.where(np.isfinite(v), e, np.nan)
                d = weekly
            elif vid == "T02":
                v = har[t].to_numpy(float); m = np.full(n, M_PRIOR)
                e = E.kelly_frontier(m, v, phi=PHI, K2=K2, b=1.0, e_max=2.0)
                e = np.where(np.isfinite(v), e, np.nan)
                d = weekly
            elif vid == "T03":
                v = har[t].to_numpy(float); m, _ = thorp_m(t)
                e = E.kelly_frontier(np.nan_to_num(m), v, phi=PHI, K2=K2, b=1.0, e_max=2.0)
                e = np.where(np.isfinite(v) & np.isfinite(m), e, np.nan)
                d = weekly
            elif vid == "T04":
                e, v, c = vm_e(t); m = np.full(n, np.nan)
                e = np.where(np.isfinite(e), np.clip(e, 0.0, 2.0), np.nan)
                d = monthly
            elif vid in ("T05", "T06", "T07"):
                above, ok = sma_state(t)
                e = np.where(ok, np.where(above, p["above"], p["below"]), np.nan)
                v = m = np.full(n, np.nan)
                d = daily
            elif vid == "T08":
                e = np.full(n, 1.0); v = m = np.full(n, np.nan); d = weekly
            elif vid == "T09":
                e = np.full(n, 0.5); v = m = np.full(n, np.nan); d = weekly
            tg[t], dc[t], mh[t], vh[t] = e.astype(float), d.copy(), m, v
        mode = p.get("holdings", "frontier")
        band = float(p.get("band", 0.0))
        reentry_cal = monthly if p.get("decision") == "monthly" else weekly
        specs[vid] = {"targets": tg, "decisions": dc, "m_hat": mh, "v_hat": vh, "mode": mode, "band": band,
                      "reentry": {t: reentry_cal.copy() for t in run_names}, "decision": p.get("decision")}

    only = [x for x in a.only.split(",") if x]
    order = ["T01", "T02", "T03", "T05", "T06", "T07", "T04", "T08", "T09"]   # brief's priority
    if only:
        order = [v for v in order if v in only]
    named = ["MU", "NVDA", "TSM", "ALAB", "CRDO", "CBRS", "ANT"]
    base_daily = {}
    summary_rows = []
    for vid in order:
        sp = specs[vid]
        out = os.path.join(dev_root, vid)
        os.makedirs(out, exist_ok=True)
        d = E.run_paths(panel, pairs, sp["targets"], sp["decisions"], runs, band=sp["band"], mode=sp["mode"],
                        fund_map=fmap)
        base_daily[vid] = d
        d.to_parquet(os.path.join(out, "daily.parquet"), index=False)
        s = E.path_summary(d, hold_stock, blp, reg, bench_fund=hold_fund)
        bk = pd.DataFrame(s.pop("_blocks"))
        bk["regime"] = bk["block"].map(reg)
        bk.to_csv(os.path.join(out, "blocks.csv"), index=False)
        # per-name block excess vs hold-stock
        a_ = E.block_table(d, blp).rename(columns={"lr": "S"})
        b_ = E.block_table(hold_stock, blp).rename(columns={"lr": "B"})
        m_ = a_.merge(b_, on=["block", "ticker"])
        m_ = m_[m_["block"].isin(blp.loc[blp["full"], "block"])]
        m_["D"] = m_["S"] - m_["B"]
        pn = m_.groupby("ticker").agg(blocks=("D", "size"), excess_annual=("D", "mean"), sd=("D", "std"),
                                      S_annual=("S", "mean"), B_annual=("B", "mean")).reset_index()
        k = E.TRADING_DAYS / E.BLOCK
        pn["ir"] = pn["excess_annual"] / pn["sd"] * math.sqrt(k)
        pn["t"] = pn["excess_annual"] / (pn["sd"] / np.sqrt(pn["blocks"]))
        for c in ("excess_annual", "S_annual", "B_annual"):
            pn[c] = pn[c] * k
        pn["fund"] = pn["ticker"].map(fmap)
        pn["named_pair"] = pn["ticker"].isin(named)
        pn = pn.drop(columns=["sd"]).sort_values(["named_pair", "ticker"], ascending=[False, True])
        pn.to_csv(os.path.join(out, "per_name.csv"), index=False)
        s["variant_id"] = vid
        s["pool"] = "T"
        s["first_session"] = str(panel.cal[i_open + 1].date())
        s["names_with_runs"] = int(d["ticker"].nunique())
        s["universe_names_with_price"] = len(names)
        s["mean_exposure_held"] = float(d["e_held"].mean())
        s["share_sessions_exposure_above_1"] = float((d["e_held"] > 1 + 1e-9).mean())
        s["share_sessions_cash_only"] = float((d["e_held"].abs() < 1e-12).mean())
        s["named_pairs"] = {r["ticker"]: {k2: (None if pd.isna(r[k2]) else r[k2]) for k2 in
                                          ("blocks", "excess_annual", "ir", "t", "S_annual", "B_annual", "fund")}
                            for _, r in pn[pn["named_pair"]].iterrows()}
        s["config_params"] = var_cfg[vid]["params"]
        s["vix_source"] = vinfo.get("source")
        s["window"] = "DEV"
        s["one_sided_p_block_t"] = float(E.one_sided_p(s["excess_t"], s["blocks"] - 1)) if np.isfinite(
            s["excess_t"]) else float("nan")
        with open(os.path.join(out, "summary.json"), "w") as fh:
            json.dump(s, fh, indent=1, default=float)
        line = (f"{vid} DEV pool T: {s['blocks']} full blocks, {s['names_with_runs']} names; log growth "
                f"{s['annual_log_growth']:.3f}/yr vs hold-stock {s['bench_annual_log_growth']:.3f}; excess "
                f"{s['excess_annual']:+.3f}/yr (block t {s['excess_t']:.2f}, NW t {s['excess_nw_t']:.2f}, IR "
                f"{s['ir']:.2f}); calm {s.get('excess_annual_calm', float('nan')):+.3f} / volatile "
                f"{s.get('excess_annual_volatile', float('nan')):+.3f}; vs hold-fund {s['excess_vs_fund_annual']:+.3f}"
                f"; mean exposure {s['mean_exposure_held']:.2f}; maxDD median run {s['max_drawdown_median_run']:.2f}"
                f"; fund sessions synthetic {s.get('share_sessions_fund_synthetic', float('nan')):.3f}")
        open(os.path.join(out, "summary.txt"), "w").write(line + "\n")
        print(f"[{time.time()-t0:.0f}s] {line}", flush=True)
        flat = {k2: v2 for k2, v2 in s.items() if not isinstance(v2, (dict, list))}
        summary_rows.append(flat)
        # plan-format targets (section 14): every (date, ticker) in the name's runs
        rows = []
        for t, rl in runs.items():
            for (i0, i1) in rl:
                ii = np.arange(i0, i1 + 1)
                rows.append(pd.DataFrame({"variant_id": vid, "date": panel.cal[ii], "ticker": t,
                                          "target": sp["targets"][t][ii].astype(float),
                                          "decision": (sp["decisions"][t][ii] | (ii == i0)).astype(bool),
                                          "mode": sp["mode"], "window": "DEV",
                                          "m_hat": np.asarray(sp["m_hat"][t], float)[ii],
                                          "v_hat": np.asarray(sp["v_hat"][t], float)[ii]}))
        tgt = pd.concat(rows, ignore_index=True).drop_duplicates(["variant_id", "date", "ticker"])
        E.write_variant(var_root, vid, {"targets": tgt},
                        {"builder": "code/theorems_paths.py", "pool": "T", "first_block": FB,
                         "note": "DEV only; targets over each name's member runs (i0..i1); the opening close of "
                                 "every run is traded (decision True)"},
                        panel.cal, a.config)
    pd.DataFrame(summary_rows).to_csv(os.path.join(dev_root, "theorem_paths_summary.csv"), index=False)

    if a.no_x7:
        return
    # ---------------- X7 on always-in-market leverage paths ----------------
    x7_bases = [v for v in ["T01", "T02", "T03", "T05", "T06", "T04", "T08"] if v in base_daily]
    rng_seed = E.SEED
    k = E.TRADING_DAYS / E.BLOCK
    full_blocks = blp.loc[blp["full"], "block"].to_numpy()
    rows_x7 = []
    hs = hold_stock.set_index(["ticker", "run", "i"])["lr"]
    for vid in x7_bases:
        sp = specs[vid]
        base = base_daily[vid]
        eb_base = E.excess_blocks(base, hold_stock, blp)
        eb_base = eb_base[eb_base["full"]].set_index("block")
        for ddn, dd in (("dd15", 0.15), ("dd25", 0.25)):
            for cad in ("K1", "K2", "K3"):
                cid = f"{vid}-X7{ddn}-{cad}"
                dx = E.run_paths(panel, pairs, sp["targets"], sp["decisions"], runs, band=sp["band"],
                                 mode=sp["mode"], fund_map=fmap, breaker_dd=dd, breaker_cadence=cad,
                                 reentry=sp["reentry"])
                od = os.path.join(ex_root, "x7", cid)
                os.makedirs(od, exist_ok=True)
                dx.to_parquet(os.path.join(od, "daily.parquet"), index=False)
                s = E.path_summary(dx, hold_stock, blp, reg, bench_fund=hold_fund)
                s.pop("_blocks")
                eb = E.excess_blocks(dx, hold_stock, blp)
                eb = eb[eb["full"]].set_index("block")
                diff = (eb["D"] - eb_base["D"]).dropna()
                # breaker events: re-run per run to collect fills (simulate_path events)
                ev = breaker_events(E, panel, pairs, sp, runs, fmap, dd, cad)
                # spell placebo
                plc = spell_placebo(E, base, dx, hold_stock, blp, sp["mode"], a.draws, rng_seed)
                x7_ex = s["excess_annual"]
                base_ex = float(eb_base["D"].mean() * k)
                rr = {"combination": cid, "base": vid, "exit": "X7", "setting": ddn, "dd": dd, "cadence": cad,
                      "kind": "path", "blocks": s["blocks"], "names": int(dx["ticker"].nunique()),
                      "annual_log_growth": s["annual_log_growth"], "hold_stock_annual": s["bench_annual_log_growth"],
                      "excess_vs_stock_annual": x7_ex, "excess_vs_stock_t": s["excess_t"],
                      "excess_vs_stock_nw_t": s["excess_nw_t"], "ir_vs_stock": s["ir"],
                      "one_sided_p_vs_stock": float(E.one_sided_p(s["excess_t"], s["blocks"] - 1)),
                      "excess_vs_fund_annual": s.get("excess_vs_fund_annual"),
                      "base_excess_vs_stock_annual": base_ex,
                      "x7_minus_base_annual": float(diff.mean() * k), "x7_minus_base_t": E.t_stat(diff.to_numpy()),
                      "x7_minus_base_one_sided_p": float(E.one_sided_p(E.t_stat(diff.to_numpy()), len(diff) - 1)),
                      "placebo_draws": a.draws, "placebo_p90_minus_base_annual": plc["p90"] - base_ex,
                      "placebo_mean_minus_base_annual": plc["mean"] - base_ex,
                      "x7_percentile_in_placebo": plc["pct"](x7_ex),
                      "beats_base": bool(x7_ex > base_ex), "beats_placebo_p90": bool(x7_ex > plc["p90"]),
                      "excess_calm": s.get("excess_annual_calm"), "excess_volatile": s.get("excess_annual_volatile"),
                      "blocks_calm": s.get("blocks_calm"), "blocks_volatile": s.get("blocks_volatile"),
                      "sharpe_blocks": s["sharpe_blocks"]["sr"], "sharpe_se_lo": s["sharpe_blocks"]["se"],
                      "max_dd_median_run": s["max_drawdown_median_run"], "max_dd_worst_run": s["max_drawdown_worst_run"],
                      "max_dd_pooled": s["max_drawdown_pooled"], "turnover_per_year": s["turnover_per_year"],
                      "cost_drag_per_year": s["cost_drag_per_year"],
                      "share_sessions_fund_synthetic": s.get("share_sessions_fund_synthetic"),
                      "share_sessions_out": float((dx["state"] == "out").mean()),
                      "breaker_exits": ev["exits"], "breaker_exits_per_name_year": ev["exits"] / max(s["name_years"], 1e-9),
                      "gap_through_count": ev["gap"], "gap_mean_slippage": ev["gap_slip"],
                      "intraday_fills": ev["intraday"], "close_fills": ev["close"],
                      "close_through_mean_slippage": ev["close_slip"], "reentries": ev["reentries"],
                      "mean_spell_sessions": ev["mean_spell"],
                      "trade_level_metrics": "n/a for paths (target/stop hit rates, first passage, C1/C2/C3 apply to "
                                             "discrete entries; the X7 control is the spell placebo of section 7.5)"}
                rows_x7.append(rr)
                with open(os.path.join(od, "metrics.json"), "w") as fh:
                    json.dump(rr, fh, indent=1, default=float)
                print(f"[{time.time()-t0:.0f}s] {cid}: excess vs stock {x7_ex:+.3f}/yr (t {s['excess_t']:.2f}); "
                      f"base {base_ex:+.3f}; X7-base {rr['x7_minus_base_annual']:+.3f} (t {rr['x7_minus_base_t']:.2f});"
                      f" placebo p90-base {rr['placebo_p90_minus_base_annual']:+.3f}; pct {rr['x7_percentile_in_placebo']:.1f};"
                      f" exits {ev['exits']} gap {ev['gap']}", flush=True)
                pd.DataFrame(rows_x7).to_csv(os.path.join(ex_root, "x7_summary.csv"), index=False)
    print(f"[{time.time()-t0:.0f}s] done", flush=True)


def breaker_events(E, panel, pairs, sp, runs, fmap, dd, cad):
    """Collect X7 fills (kind, slippage) by re-simulating each run with the same inputs as run_paths."""
    gap = intr = clo = ree = 0
    gs, cs, spells = [], [], []
    for t, rl in runs.items():
        rs = panel.stock_returns(t)
        rf, act, _ = E.fund_returns(panel, pairs, t, fmap.get(t), 2.0, E.SYN_COST[2.0])
        ri, _, _ = E.fund_returns(panel, pairs, t, None, -2.0, E.SYN_COST[-2.0])
        bars = panel.bars(t)
        for (i0, i1) in rl:
            br = E.Breaker(dd, cad, sp["reentry"][t])
            sim = E.simulate_path(rs, rf, sp["targets"][t], sp["decisions"][t], i0, i1, band=sp["band"],
                                  mode=sp["mode"], ri=ri, breaker=br, bars=bars, fund_actual=act)
            last_exit = None
            for e in sim["events"]:
                if e["kind"] == "open_gap":
                    gap += 1; gs.append(e["slippage"]); last_exit = e["t"]
                elif e["kind"] == "intraday":
                    intr += 1; last_exit = e["t"]
                elif e["kind"] == "close":
                    clo += 1; cs.append(e["slippage"]); last_exit = e["t"]
                elif e["kind"] == "reenter":
                    ree += 1
                    if last_exit is not None:
                        spells.append(e["t"] - last_exit)
                        last_exit = None
            if last_exit is not None:
                spells.append(i1 - last_exit + 1)
    return {"exits": gap + intr + clo, "gap": gap, "intraday": intr, "close": clo, "reentries": ree,
            "gap_slip": float(np.mean(gs)) if gs else float("nan"),
            "close_slip": float(np.mean(cs)) if cs else float("nan"),
            "mean_spell": float(np.mean(spells)) if spells else float("nan")}


def _side_cost(E, e, mode):
    e = np.asarray(e, float)
    if mode == "fund_cash":
        ws, wf = np.zeros_like(e), np.clip(e, 0, 2) / 2
    elif mode == "stock_cash":
        ws, wf = np.clip(e, 0, 1), np.zeros_like(e)
    else:
        ws = np.where(e <= 1, np.clip(e, 0, 1), 2 - np.minimum(e, 2))
        wf = np.where(e > 1, np.minimum(e, 2) - 1, 0.0)
    return ws * E.COST["stock"] + wf * E.COST["fund"]


def spell_placebo(E, base, dx, hold_stock, blp, mode, draws, seed):
    """Section 7.5 X7 control: each draw moves each run's out-of-market spells (same lengths) to random
    non-overlapping starts within the run (uniform over arrangements), sets the base strategy's daily log return to 0
    (cash) inside the moved spells and charges a round trip (exit at the spell's first session, re-entry at its end
    unless it reaches the run's last session) at the base exposure held then (5 bp stock, 10 bp fund per side).
    Returns the distribution of the annualized mean full-block excess vs hold-stock across draws."""
    rng = np.random.default_rng(seed)
    k = E.TRADING_DAYS / E.BLOCK
    fullb = blp.loc[blp["full"], "block"].to_numpy()
    bmap = {b: j for j, b in enumerate(fullb)}
    nb = len(fullb)
    S = np.zeros((draws, nb)); C = np.zeros(nb)
    bs = hold_stock.set_index(["ticker", "run", "i"])["lr"]
    dxg = {key: g for key, g in dx.groupby(["ticker", "run"])}
    for key, g in base.groupby(["ticker", "run"]):
        g = g.sort_values("i")
        ii = g["i"].to_numpy()
        lr = g["lr"].to_numpy(float)
        eh = g["e_held"].to_numpy(float)
        e_prev = np.r_[eh[0], eh[:-1]]
        blk = E.block_of(ii, blp)
        stk = bs.reindex(pd.MultiIndex.from_arrays([[key[0]] * len(ii), [key[1]] * len(ii), ii])).to_numpy(float)
        sel = np.array([b in bmap for b in blk])
        cols = np.array([bmap.get(b, -1) for b in blk])
        x = dxg.get(key)
        out = (x.sort_values("i")["state"].to_numpy() == "out") if x is not None else np.zeros(len(ii), bool)
        # spell lengths
        lens = []
        j = 0
        while j < len(out):
            if out[j]:
                l0 = j
                while j < len(out) and out[j]:
                    j += 1
                lens.append(j - l0)
            else:
                j += 1
        nn = len(ii)
        P = np.tile(lr, (draws, 1))
        if lens:
            lens = np.array(lens)
            F = nn - lens.sum()
            for d_ in range(draws):
                gaps = np.sort(rng.integers(0, F + 1, size=len(lens)))
                perm = rng.permutation(len(lens))
                pos = 0
                prev_gap = 0
                for q, sidx in enumerate(perm):
                    start = gaps[q] + lens[perm[:q]].sum()
                    L_ = lens[sidx]
                    P[d_, start:start + L_] = 0.0
                    c1 = float(_side_cost(E, e_prev[start], mode))
                    P[d_, start] += math.log(max(1 - c1, 1e-12))
                    if start + L_ < nn:
                        P[d_, start + L_ - 1] += math.log(max(1 - c1, 1e-12))
        D = P - stk[None, :]
        for c in np.unique(cols[sel]):
            m = cols == c
            S[:, c] += D[:, m].sum(1)
            C[c] += 1
    mean_blocks = (S / np.maximum(C, 1)[None, :]).mean(1) * k
    p90 = float(np.quantile(mean_blocks, 0.9))
    return {"p90": p90, "mean": float(mean_blocks.mean()), "draws": mean_blocks,
            "pct": lambda x: float(100.0 * np.mean(mean_blocks < x))}


if __name__ == "__main__":
    main()
