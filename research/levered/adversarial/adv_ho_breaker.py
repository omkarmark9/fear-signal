"""POST-HOC (adversary) item 3, the X7 breaker on HOLDOUT. Not a test; nothing selected; no rule.

(a) Every breaker exit of the finalist (engine.simulate_path called exactly as engine.run_paths calls it, to keep the
    fill events that run_paths drops; the log returns are checked against the runner's daily file): date, kind
    (intraday resting stop / open gap), slippage vs the level, exposure held, fund held, actual or synthetic fund.
(b) Per spell, the cost (-) or saving (+) vs the base M03 path of the same name and run, in log growth of the sleeve:
    'in_spell' = sum over the exit session .. the re-entry session of (finalist lr - base lr); 'to_next' = the same sum
    from the exit session up to the next exit of that sleeve or the run's end (after re-entry the two paths can still
    differ because the base trades only outside the 0.10 band). Aggregated by exit block and by re-entry date; the
    exit statistic (X7 - base, mean full-block cross-name excess x 12) is recomputed with each re-entry date's spells
    replaced by the base path (leave-one-re-entry-date-out).
(c) Phase shifts of the monthly re-entry calendar by -10..-1 and +1..+10 sessions, weekly re-entry, and dd 0.20 /
    0.30 (as adversarial/adv_x7phase.py did on DEV), on the frozen HOLDOUT targets; report only.
(d) Fund-leg fills (ADV-9 on DEV): for K1 exits while the +2x fund was held with an actual fund return that session,
    the fund price implied by the sleeve-level fill vs the fund's own low that session.
Output: adversarial/adv_ho_breaker.json (+ adv_ho_breaker_spells.csv)
Usage: cd W && OMP_NUM_THREADS=1 nice -n 19 /home/user/.venv-edge/bin/python -I -B adversarial/adv_ho_breaker.py"""
import json, os, sys, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import adv_ho_common as A
E = A.E

c, T, D, bench = A.setup("adv_ho_breaker.py")
st = bench["stock"]
jm = {t: j for j, t in enumerate(c.names)}
base = pd.read_parquet(os.path.join(A.HO, "M03", "daily_returns.parquet"))
fin = pd.read_parquet(os.path.join(A.HO, A.FIN, "daily_returns.parquet"))
res = {"label": A.LABEL, "what": "item 3: the X7 breaker on HOLDOUT"}

# ---------------- (a) events, exactly as run_paths ----------------
ev_rows = []
chk = []
for t, rl in c.runs.items():
    rs = c.panel.stock_returns(t)
    rf, act, bad = E.fund_returns(c.panel, c.pairs, t, c.fmap.get(t), 2.0, E.SYN_COST[2.0])
    ri, _, _ = E.fund_returns(c.panel, c.pairs, t, None, -2.0, E.SYN_COST[-2.0])
    bars = c.panel.bars(t)
    fund = c.fmap.get(t)
    fb = c.panel.bars(fund) if c.panel.has(fund) else None
    for k, (i0, i1) in enumerate(rl):
        br = E.Breaker(A.DD, "K1", c.monthly)
        sim = E.simulate_path(rs, rf, T[:, jm[t]], D, i0, i1, band=A.BAND, mode="frontier", ri=ri, breaker=br,
                              bars=bars, fund_actual=act)
        lr = sim["lr"].copy(); lr[1] += lr[0]
        chk.append(pd.DataFrame({"i": np.arange(i0 + 1, i1 + 1), "ticker": t, "run": k, "lr_sim": lr[1:]}))
        eh = sim["e_held"]
        for evn in sim["events"]:
            tt = evn["t"]
            j = tt - i0
            row = {"ticker": t, "run": k, "t": tt, "date": str(c.cal[tt].date()), "kind": evn["kind"],
                   "block": int(E.block_of(np.array([tt]), c.blp)[0])}
            if evn["kind"] != "reenter":
                e_prev = float(eh[j - 1])
                row.update({"level": evn["level"], "fill": evn["fill"], "slippage": evn["slippage"], "e_prev": e_prev,
                            "fund_held": e_prev > 1 + 1e-12, "fund_actual_that_session": bool(act[tt]),
                            "stock_ret_close": float(rs[tt]),
                            "stock_close_vs_fill_side": None})
                # (d) implied fund price at the sleeve-level fill
                if e_prev > 1 + 1e-12 and act[tt] and fb is not None and evn["kind"] == "intraday":
                    pc = bars["C"][tt - 1]
                    V_prev = float(sim["V"][j - 1])
                    s_star = pc * (1.0 + (evn["level"] / V_prev - 1.0) / e_prev)       # stock price at the fill
                    f_prev = fb["C"][tt - 1]
                    f_star = f_prev * (1.0 + 2.0 * (s_star / pc - 1.0))
                    row.update({"implied_fund_fill": float(f_star), "fund_low": float(fb["L"][tt]),
                                "fund_open": float(fb["O"][tt]),
                                "fund_never_traded_at_fill": bool(f_star < fb["L"][tt] * (1 - 1e-9))})
            ev_rows.append(row)
ev = pd.DataFrame(ev_rows)
chk = pd.concat(chk).merge(fin[["i", "ticker", "run", "lr"]], on=["i", "ticker", "run"])
res["events_reproduce_daily_file_max_abs_lr_diff"] = float(np.max(np.abs(chk["lr_sim"] - chk["lr"])))
ex = ev[ev["kind"] != "reenter"].copy()
re_ = ev[ev["kind"] == "reenter"].copy()
full_blocks = set(int(b) for b in c.blp.loc[c.blp["full"], "block"])
res["exits"] = {
    "n_exits": int(len(ex)), "n_reentries": int(len(re_)), "n_sleeves_with_exit": int(ex.groupby(["ticker", "run"]).ngroups),
    "n_names_with_exit": int(ex["ticker"].nunique()), "n_name_runs": int(sum(len(v) for v in c.runs.values())),
    "by_kind": ex["kind"].value_counts().to_dict(),
    "slippage_open_gap_mean": float(ex.loc[ex.kind == "open_gap", "slippage"].mean()) if (ex.kind == "open_gap").any() else None,
    "slippage_open_gap_max": float(ex.loc[ex.kind == "open_gap", "slippage"].max()) if (ex.kind == "open_gap").any() else None,
    "share_exits_fund_held": float(ex["fund_held"].mean()),
    "share_fund_held_exits_actual_fund": float(ex.loc[ex.fund_held, "fund_actual_that_session"].mean()) if ex.fund_held.any() else None,
    "e_prev_mean": float(ex["e_prev"].mean()),
    "exits_by_block": ex["block"].value_counts().sort_index().to_dict(),
    "exits_in_full_blocks": int(ex["block"].isin(full_blocks).sum()),
    "exits_by_month": ex["date"].str[:7].value_counts().sort_index().to_dict(),
    "reentries_by_date": re_["date"].value_counts().sort_index().to_dict(),
    "fund_leg_intraday_exits_checked": int(ex.get("implied_fund_fill", pd.Series(dtype=float)).notna().sum()),
    "fund_leg_fill_below_fund_low": int(ex.get("fund_never_traded_at_fill", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
}
if "fund_never_traded_at_fill" in ex:
    bad_ = ex[ex["fund_never_traded_at_fill"].fillna(False).astype(bool)]
    res["exits"]["fund_leg_fill_below_fund_low_rows"] = bad_[["ticker", "date", "e_prev", "implied_fund_fill", "fund_low", "fund_open"]].to_dict("records")

# ---------------- (b) per-spell effect vs base ----------------
m = fin[["i", "ticker", "run", "lr", "state", "e_held"]].merge(base[["i", "ticker", "run", "lr", "e_held"]],
                                                                on=["i", "ticker", "run"], suffixes=("_f", "_b"))
m = m.sort_values(["ticker", "run", "i"]).reset_index(drop=True)
m["d"] = m["lr_f"] - m["lr_b"]
m["block"] = E.block_of(m["i"].to_numpy(), c.blp)
spells = []
m["spell"] = -1
for (t, k), g in m.groupby(["ticker", "run"], sort=False):
    idx = g.index.to_numpy()
    out = (g["state"] == "out").to_numpy()
    starts = [p for p in range(len(out)) if out[p] and (p == 0 or not out[p - 1])]
    for n_, s0 in enumerate(starts):
        e0 = s0
        while e0 + 1 < len(out) and out[e0 + 1]:
            e0 += 1
        reent = e0 + 1 if e0 + 1 < len(out) else None          # first 'in' row after the spell = re-entry session
        nxt = starts[n_ + 1] if n_ + 1 < len(starts) else len(out)
        in_spell = g["d"].to_numpy()[s0:(reent + 1 if reent is not None else e0 + 1)].sum()
        to_next = g["d"].to_numpy()[s0:nxt].sum()
        m.loc[idx[s0:nxt], "spell"] = len(spells)
        spells.append({"spell": len(spells), "ticker": t, "run": int(k), "exit_i": int(g["i"].iloc[s0]),
                       "exit_date": str(c.cal[int(g["i"].iloc[s0])].date()),
                       "exit_block": int(g["block"].iloc[s0]),
                       "reentry_date": str(c.cal[int(g["i"].iloc[reent])].date()) if reent is not None else "run end",
                       "sessions_out": int(e0 - s0 + 1), "in_spell": float(in_spell), "to_next": float(to_next),
                       "stock_lr_over_spell": None})
    pre = g["d"].to_numpy()[:starts[0]].sum() if starts else g["d"].sum()
    if abs(pre) > 1e-12:
        res.setdefault("nonzero_diff_before_first_spell", []).append({"ticker": t, "run": int(k), "sum": float(pre)})
sp = pd.DataFrame(spells)
# the stock's log return over each spell (exit session .. re-entry session), from hold stock
sti = st.set_index(["ticker", "run", "i"])["lr"]
for q, r in sp.iterrows():
    g = m[(m.ticker == r.ticker) & (m.run == r.run)]
    ii = g["i"].to_numpy()
    s0 = r.exit_i
    e_ = c.cal.get_loc(pd.Timestamp(r.reentry_date)) if r.reentry_date != "run end" else ii.max()
    sel = (ii >= s0) & (ii <= e_)
    sp.loc[q, "stock_lr_over_spell"] = float(st[(st.ticker == r.ticker) & (st.run == r.run) & st.i.between(s0, e_)]["lr"].sum())
sp.to_csv(os.path.join(A.ADV, "adv_ho_breaker_spells.csv"), index=False)
fb_ = c.blp.loc[c.blp["full"]]
res["spells"] = {
    "n": int(len(sp)), "mean_in_spell": float(sp["in_spell"].mean()), "median_in_spell": float(sp["in_spell"].median()),
    "mean_to_next": float(sp["to_next"].mean()), "median_to_next": float(sp["to_next"].median()),
    "share_spells_saving_to_next": float((sp["to_next"] > 0).mean()),
    "sum_to_next": float(sp["to_next"].sum()), "mean_sessions_out": float(sp["sessions_out"].mean()),
    "by_exit_block": sp.groupby("exit_block").agg(n=("spell", "size"), sum_to_next=("to_next", "sum"),
                                                   mean_to_next=("to_next", "mean")).reset_index().to_dict("records"),
    "by_reentry_date": sp.groupby("reentry_date").agg(n=("spell", "size"), sum_to_next=("to_next", "sum"),
                                                      mean_to_next=("to_next", "mean"),
                                                      mean_stock_lr_over_spell=("stock_lr_over_spell", "mean")).reset_index().to_dict("records"),
    "worst10": sp.nsmallest(10, "to_next")[["ticker", "exit_date", "reentry_date", "sessions_out", "in_spell", "to_next",
                                             "stock_lr_over_spell"]].to_dict("records"),
    "best10": sp.nlargest(10, "to_next")[["ticker", "exit_date", "reentry_date", "sessions_out", "in_spell", "to_next",
                                           "stock_lr_over_spell"]].to_dict("records")}


# exit statistic with one re-entry date's spells reset to the base path
def exit_stat(mask_reset):
    d = m["d"].where(~mask_reset, 0.0)
    x = pd.DataFrame({"block": m["block"], "ticker": m["ticker"], "d": d})
    x = x[x["block"].isin(fb_["block"])]
    # cross-name mean of per-name block sums (engine.excess_blocks on full blocks)
    g = x.groupby(["block", "ticker"])["d"].sum().groupby(level=0).mean()
    return float(g.mean() * A.KB), A.tstat(g.to_numpy())


a0, t0_ = exit_stat(pd.Series(False, index=m.index))
res["exit_recomputed"] = {"annual": a0, "t": t0_}
lo = []
spell_re = dict(zip(sp["spell"], sp["reentry_date"]))
m["reentry_date"] = m["spell"].map(spell_re)
for dte, g in sp.groupby("reentry_date"):
    a, tt = exit_stat(m["reentry_date"] == dte)
    lo.append({"reentry_date": dte, "n_spells": int(len(g)), "exit_annual_without": a, "exit_t_without": tt})
res["exit_leave_one_reentry_date_out"] = lo
# per exit block
lob = []
spell_xb = dict(zip(sp["spell"], sp["exit_block"]))
m["exit_block"] = m["spell"].map(spell_xb)
for b, g in sp.groupby("exit_block"):
    a, tt = exit_stat(m["exit_block"] == b)
    lob.append({"exit_block": int(b), "n_spells": int(len(g)), "exit_annual_without": a, "exit_t_without": tt})
res["exit_leave_one_exit_block_out"] = lob
A.jdump(res, os.path.join(A.ADV, "adv_ho_breaker.json"))
print(json.dumps(res["exits"], default=str)[:2500])
print(json.dumps({k: v for k, v in res["spells"].items() if k not in ("worst10", "best10")}, default=str)[:3000])
print("worst", json.dumps(res["spells"]["worst10"], default=str)[:1500])
print(res["exit_recomputed"], json.dumps(res["exit_leave_one_reentry_date_out"])[:2000])
print(json.dumps(res["exit_leave_one_exit_block_out"])[:1500])

# ---------------- (c) phase shifts ----------------
base_sim = A.summ(c, base, st, "base", extra=False)
fin_sim = A.summ(c, fin, st, "finalist as read", extra=False)


def shifted(s):
    mm = np.zeros(c.n, bool)
    idx = np.flatnonzero(c.monthly) + s
    idx = idx[(idx >= c.i_open) & (idx < c.n)]
    mm[idx] = True
    return mm


rows = []
tt0 = time.time()
cases = [("monthly s=0 (as run)", 0.25, c.monthly)] + [(f"monthly s={s:+d}", 0.25, shifted(s)) for s in
                                                      list(range(-10, 0)) + list(range(1, 11))] + \
        [("weekly re-entry", 0.25, c.weekly), ("dd20 monthly", 0.20, c.monthly), ("dd30 monthly", 0.30, c.monthly)]
for lab, dd, reent in cases:
    x = A.sim(c, T, D, x7=True, reentry=reent, dd=dd)
    s = A.summ(c, x, st, lab, extra=False)
    e = E.path_summary(x, base, c.blp, c.regime)
    eb = e.pop("_blocks")
    s.update({"x7_minus_base": e["excess_annual"], "x7_minus_base_t": e["excess_t"],
              "x7_minus_base_block10": float(eb["D"][10]) if len(eb["D"]) > 10 else None,
              "share_out": float((x["state"] == "out").mean()), "secs": round(time.time() - tt0, 1)})
    rows.append(s)
    print(f"{lab:22s} excess {s['excess_annual']:+.4f} t {s['t']:+.2f} calm {s['calm']:+.4f} vol {s['volatile']:+.4f} "
          f"X7-base {s['x7_minus_base']:+.4f} t {s['x7_minus_base_t']:+.2f} out {s['share_out']:.3f}", flush=True)
    res["phase"] = rows
    A.jdump(res, os.path.join(A.ADV, "adv_ho_breaker.json"))
sh = [r for r in rows if r["label"].startswith("monthly s=") and "as run" not in r["label"]]
res["phase_summary"] = {"n_shifts": len(sh),
                        "excess_min": min(r["excess_annual"] for r in sh), "excess_max": max(r["excess_annual"] for r in sh),
                        "excess_median": float(np.median([r["excess_annual"] for r in sh])),
                        "x7_minus_base_min": min(r["x7_minus_base"] for r in sh),
                        "x7_minus_base_max": max(r["x7_minus_base"] for r in sh),
                        "x7_minus_base_median": float(np.median([r["x7_minus_base"] for r in sh])),
                        "n_shifts_x7_beats_base": int(sum(r["x7_minus_base"] > 0 for r in sh)),
                        "n_shifts_x7_worse_than_as_run": int(sum(r["x7_minus_base"] < rows[0]["x7_minus_base"] for r in sh))}
res["read_log_sha256_unchanged"] = A.assert_read_log_unchanged()
A.jdump(res, os.path.join(A.ADV, "adv_ho_breaker.json"))
print(res["phase_summary"])
