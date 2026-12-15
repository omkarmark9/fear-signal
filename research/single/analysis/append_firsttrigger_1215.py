"""Append (never edit) rows 103-104 to outputs/single/forecasts.csv before the Dec 15 open.

Why: rows 100-101 grade the FIRST qualifying drop in Dec 15 - Mar 19, but their model numbers pooled every R1 trade,
including repeat drops of a name that had already triggered. The independent checker's adversarial pass found that
the rebound sits in repeat drops; ANT has never closed 10% down (lowest -8.9%), so any trigger would be its first.
New rows: the same event and outcome, model numbers from R1 trades with no R1 trade of the same name in the previous
65 SPY sessions (the window is 65 sessions long), and the first-trigger weighted version (weight min(gap, 65), the
number of 65-session windows in which the trade is the first trigger) in the notes. Post hoc: found after the results.

python -I append_firsttrigger_1215.py [--dry-run]"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import ast, csv, json, math, datetime as dt
import numpy as np, pandas as pd
import common as C

DRY = "--dry-run" in sys.argv
OUTF = C.REPO / "outputs" / "single" / "forecasts.csv"
now = dt.datetime.now(dt.timezone.utc)
assert now < dt.datetime(2026, 12, 15, 14, 30, tzinfo=dt.timezone.utc), "must be logged before the Dec 15 open"
MADE = now.strftime("%Y-%m-%dT%H:%M:%SZ")
old = pd.read_csv(OUTF, dtype=str, keep_default_na=False)
assert len(old) == 102 and old.forecast_id.is_unique
byid = {r["forecast_id"]: r for r in old.to_dict("records")}
R100 = "ANT-20261215-conditional-100"
R101 = "ANT-20261215-conditional-101"
assert R100 in byid and R101 in byid
L = 65
meta = {"checks": {}}

# ---------------------------------------------------------------- D. conditional: pre-registered ADV, and young listings
s = pd.read_csv(C.RES / "final" / "solution_test_trades.csv.gz", parse_dates=["signal_date", "entry_date"])
assert s.strategy.nunique() == 1 and (s.signal_date == s.entry_date).all()
px = C.load_prices([str(C.ST / "data" / "panel_spx.parquet"), str(C.ST / "data" / "panel_ndx_letf.parquet")])
px["dv"] = px["close"] * px["volume"]
px["adv_prev"] = px.groupby("ticker")["dv"].transform(lambda x: x.rolling(20, min_periods=20).mean().shift(1))
px["adv_incl"] = px.groupby("ticker")["dv"].transform(lambda x: x.rolling(20, min_periods=20).mean())
s = s.merge(px[["ticker", "date", "adv_prev", "adv_incl"]], left_on=["ticker", "signal_date"], right_on=["ticker", "date"], how="left")
q = px[px.ticker == "QQQ"].set_index("date")["close"].sort_index()
s = s.merge((q / q.shift(1) - 1).rename("qqq_day0"), left_on="signal_date", right_index=True, how="left")
complete = (~s.open_at_end.astype(bool)) & (s.holding_days == 5)
meta["checks"]["adv_incl_vs_trades_file_max_rel"] = float(((s.adv_incl / s.adv_usd) - 1).abs().max())

# listing age: first-trade dates from the event tables and the universe file, else the earliest bar
cal = C.sessions(px)
ftd = {}
ipos = pd.read_csv(C.ST / "panel" / "ipos.csv", dtype=str)
for t, d in zip(ipos.ticker, ipos.first_trade_date):
    if isinstance(d, str) and d:
        ftd[t.replace(".", "-")] = ("ipos.csv", pd.Timestamp(d))
ndx = pd.read_csv(C.ST / "panel" / "ndx_changes.csv", dtype=str)
for t, lt, d in zip(ndx.ticker, ndx.listing_type, ndx.first_trade_date):
    if isinstance(lt, str) and lt.split(" ")[0] in ("ipo", "spin_off") and isinstance(d, str) and d:
        ftd.setdefault(t.replace(".", "-"), ("ndx_changes.csv", pd.Timestamp(d)))
spx = pd.read_csv(C.ST / "panel" / "spx_changes.csv", dtype=str)
for t, d in zip(spx.ticker, spx.ipo_first_trade_date):
    if isinstance(d, str) and d:
        ftd.setdefault(t.replace(".", "-"), ("spx_changes.csv", pd.Timestamp(d)))
usrc = (C.REPO / "src" / "fearsignal" / "universe.py").read_text()
for node in ast.walk(ast.parse(usrc)):
    if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_TRADE_START":
        for t, d in ast.literal_eval(node.value).items():
            ftd[t] = ("universe._TRADE_START", pd.Timestamp(d))
files = [C.ST / "data/panel_ipo.parquet", C.ST / "data/core.parquet", C.REPO / "data/raw/edge/yahoo/daily_2021_20261210.parquet",
         C.REPO / "data/raw/trade_ohlcv_live.parquet", C.ST / "data/panel_spx.parquet", C.ST / "data/panel_ndx_letf.parquet"]
first_bar = {}
for f in files:
    d = pd.read_parquet(f, columns=["date", "ticker"])
    d["date"] = pd.to_datetime(d["date"])
    f0 = d["date"].min()
    for t, v in d.groupby("ticker")["date"].min().items():
        if t not in first_bar or v < first_bar[t][0]:
            first_bar[t] = (v, (v - f0).days <= 5)
age, cls, srcs = [], [], []
for t, d in zip(s.ticker, s.signal_date):
    k = int(cal.get_loc(d))
    if t in ftd:
        a = k - int(cal.searchsorted(ftd[t][1])); cls.append("young" if a < 250 else "old"); srcs.append(ftd[t][0])
    else:
        v, cens = first_bar[t]
        a = k - int(cal.searchsorted(v))
        cls.append("young" if (a < 250 and not cens) else "old"); srcs.append("earliest bar" + (" (censored)" if cens else ""))
    age.append(a)
s["age_sessions"], s["age_class"], s["age_source"] = age, cls, srcs


def stats(g):
    ep = C.nonchain_episodes(g.entry_sess.to_numpy(), 5)
    y = pd.Series(g.r_under.to_numpy()).groupby(ep).mean()
    t = float(y.mean() / (y.std(ddof=1) / math.sqrt(len(y)))) if len(y) > 2 else float("nan")
    qs = np.quantile(g.r_under, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(g)), "episodes": int(len(y)), "names": int(g.ticker.nunique()),
            "p_up": float((g.r_under > 0).mean()), "mean": float(g.r_under.mean()), "median": float(g.r_under.median()),
            "net_mean": float(g.ret.mean()), "ep_t": t, "q": [float(x) for x in qs],
            "calm": [int((g.regime == "calm").sum()), float((g[g.regime == "calm"].r_under > 0).mean()), float(g[g.regime == "calm"].r_under.mean())],
            "volatile": [int((g.regime == "volatile").sum()), float((g[g.regime == "volatile"].r_under > 0).mean()), float(g[g.regime == "volatile"].r_under.mean())]}



base_prev = s[complete & (s.adv_prev >= 1e9) & (s.qqq_day0 > -0.02)].copy()
assert len(base_prev) == 299, len(base_prev)
base_prev = base_prev.sort_values(["ticker", "entry_sess"])
base_prev["gap"] = base_prev.groupby("ticker")["entry_sess"].diff()
base_prev["first65"] = base_prev["gap"].isna() | (base_prev["gap"] > L)
base_prev["w"] = base_prev["gap"].fillna(L).clip(upper=L)


def stats(g):
    ep = C.nonchain_episodes(g.entry_sess.to_numpy(), 5)
    y = pd.Series(g.r_under.to_numpy()).groupby(ep).mean()
    t = float(y.mean() / (y.std(ddof=1) / math.sqrt(len(y)))) if len(y) > 2 else float("nan")
    qs = np.quantile(g.r_under, [0.05, 0.25, 0.5, 0.75, 0.95])
    cm, vo = g[g.regime == "calm"], g[g.regime == "volatile"]
    return {"n": int(len(g)), "episodes": int(len(y)), "names": int(g.ticker.nunique()),
            "p_up": float((g.r_under > 0).mean()), "mean": float(g.r_under.mean()), "median": float(g.r_under.median()),
            "net_mean": float(g.ret.mean()), "ep_t": t, "q": [float(x) for x in qs],
            "calm": [int(len(cm)), float((cm.r_under > 0).mean()) if len(cm) else float("nan"), float(cm.r_under.mean()) if len(cm) else float("nan")],
            "volatile": [int(len(vo)), float((vo.r_under > 0).mean()) if len(vo) else float("nan"), float(vo.r_under.mean()) if len(vo) else float("nan")]}


def wstats(g):
    w = g.w.to_numpy(float)
    return {"p_up": float(np.average(g.r_under > 0, weights=w)), "mean": float(np.average(g.r_under, weights=w)), "sum_w": float(w.sum())}


young = base_prev.age_class == "young"
res = {"all": stats(base_prev), "first_all": stats(base_prev[base_prev.first65]), "repeat_all": stats(base_prev[~base_prev.first65]),
       "first_young": stats(base_prev[base_prev.first65 & young]), "young": stats(base_prev[young]),
       "w_all": wstats(base_prev), "w_young": wstats(base_prev[young])}
for k, v in res.items():
    print(k, json.dumps(v, default=float)[:400])

# ANT's own history: no qualifying fall yet, so any trigger in the window is its first
ant = pd.read_parquet(C.ST / "data" / "core.parquet", columns=["date", "ticker", "close"])
ant = ant[ant.ticker == "ANT"].sort_values("date")
ant_r = (ant.close / ant.close.shift(1) - 1).dropna()
ant_min = float(ant_r.min()); ant_min_d = str(pd.Timestamp(ant.date.iloc[int(np.argmin((ant.close / ant.close.shift(1) - 1).fillna(0).to_numpy()))]).date())
assert ant_min > -0.10, ant_min
print("ANT lowest one-day return", ant_min, ant_min_d, "sessions", len(ant))

FIELDS = list(old.columns)


def row(i, sup, g, w, lab, label_txt):
    base = dict(byid[sup])
    qs = g["q"]
    base.update({
        "forecast_id": f"ANT-20261215-conditional-{i:03d}", "made_at_utc": MADE,
        "model_prob": f"{g['p_up']:.6f}", "model_value": f"{g['mean']:.6f}",
        "model_q05": f"{qs[0]:.6f}", "model_q25": f"{qs[1]:.6f}", "model_q50": f"{qs[2]:.6f}",
        "model_q75": f"{qs[3]:.6f}", "model_q95": f"{qs[4]:.6f}", "market_prob": "", "market_value": "",
        "notes": (f"supersedes {sup}: same event, outcome and market method; the model numbers now answer the graded "
                  f"question, the FIRST qualifying drop in the window. {sup} pooled every R1 trade, and the rebound sits in "
                  f"repeat drops: of the 299 R1 trades, the 176 that came within {L} SPY sessions of the same name's previous "
                  f"R1 trade had share above zero {res['repeat_all']['p_up']:.3f}, mean {res['repeat_all']['mean']:+.4f} "
                  f"(episode t {res['repeat_all']['ep_t']:.2f}). ANT has had no qualifying fall since listing (largest one-day "
                  f"fall {ant_min:+.4f} on {ant_min_d}, {len(ant)} sessions), so any trigger would be its first. Model numbers: "
                  f"{lab}, R1 trades with no R1 trade of the same name in the previous {L} SPY sessions (the window is {L} "
                  f"sessions long), 2022-26: {g['n']} trades, {g['episodes']} episodes, {g['names']} names, share above zero "
                  f"{g['p_up']:.3f}, mean {g['mean']:+.4f} (after 5 bp a side {g['net_mean']:+.4f}; episode t "
                  f"{g['ep_t']:.2f}), median {g['median']:+.4f}; calm {g['calm'][0]} trades, share {g['calm'][1]:.3f}, mean "
                  f"{g['calm'][2]:+.4f}; volatile {g['volatile'][0]}, share {g['volatile'][1]:.3f}, mean "
                  f"{g['volatile'][2]:+.4f}. First-trigger weighted version over all {lab} R1 trades (weight min(gap, {L}) "
                  f"sessions, the number of {L}-session windows in which the trade is the first trigger): share "
                  f"{w['p_up']:.3f}, mean {w['mean']:+.4f}. {label_txt} The market number (lognormal at the ATM implied vol, "
                  f"no skew) understated the chain's 5-session up-probability by about 2.6 points on Dec 14 (checker), "
                  f"which flatters a bullish model and penalizes a bearish one. Post hoc: found by the checker's adversarial "
                  f"pass after the results were seen; logged before the 2026-12-15 open and before any trigger."),
    })
    assert set(base) == set(FIELDS)
    return base


new = [row(103, R100, res["first_all"], res["w_all"], "all listing ages",
           "Label: no rebound for first drops (the registered sign fails on this estimand)."),
       row(104, R101, res["first_young"], res["w_young"], "listings younger than 250 sessions at the drop (ANT's class)",
           "Label: wrong sign (young listings fall further after a first drop).")]
for r in new:
    print(r["forecast_id"], r["model_prob"], r["model_value"], r["notes"][:160])
meta_out = {"made_at_utc": MADE, "purpose": "first-trigger estimand for the conditional drop-rebound rows (adversarial check ADV-B1)",
            "window_sessions": L, "rows": [{"forecast_id": r["forecast_id"], "supersedes": s_} for r, s_ in zip(new, (R100, R101))],
            "stats": res, "ant_lowest_one_day_return": [ant_min, ant_min_d, int(len(ant))]}
if not DRY:
    with open(OUTF, "a", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=FIELDS)
        for r in new:
            w_.writerow(r)
    (C.REPO / "outputs" / "single" / "forecast_meta_2026-12-15_firsttrigger.json").write_text(json.dumps(meta_out, indent=1, default=float))
    chk = pd.read_csv(OUTF, dtype=str, keep_default_na=False)
    assert len(chk) == 104 and chk.forecast_id.is_unique and list(chk.columns) == FIELDS
    assert chk.iloc[:102].equals(old), "earlier rows must be unchanged"
    print("appended", len(new), "rows; log now", len(chk))
