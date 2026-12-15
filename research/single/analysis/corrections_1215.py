"""Append (never edit) the 2026-12-15 correction batch to outputs/single/forecasts.csv, before the Dec 15 open.

Every new row names the row it supersedes in its notes ("supersedes <id>"); the grader grades both and leaves the
superseded one out of its summaries. Model numbers are copied unchanged unless the item says otherwise.

A. Jan 29 terminal rows (010-012). The Jan 29 weekly chain was too wide to read on its own (its parity forward was
   replaced by the carry forward; call-spread digitals ranged from below 0 to above 1 between bid and ask), and the
   smile fitted to it is skewed unlike either neighbouring monthly. Market number now: the Jan 15 and Feb 19 SVI
   smiles (both clean) interpolated linearly in total implied variance at fixed log-moneyness k = ln(K/F), in
   calendar time, F the carry forward; the digital is P(S_T >= K) = N(d2) - phi(d2) w'(k) / (2 sqrt w), d2 =
   -k/sqrt(w) - sqrt(w)/2 (the Breeden-Litzenberger first derivative of the call price). The Dec 31 weekly (clean, own
   parity forward) keeps its own smile; its interpolated value is reported as a check only.
B. Exit value rows (all 16). Market value now: the optional-stopping fair value, E_Q[carry growth to the exit] after
   half-spreads (exits.csv Q_carry_return), the expected return any exit rule has in a fair game. The tilted paths'
   mean exit return, logged before, missed it by up to 0.74 points because the tilt's martingale constraints did not
   all bind (the solver stopped at its iteration limit).
C. Trigger to Mar 19 (077). The model paths put the first report's reaction at the 2027-02-25 open (release assumed
   after the Feb 24 close); the logged row excluded Feb 24 instead, which left the modeled earnings gap in. Now
   excludes Feb 25; the event text defines the earnings reaction session.
D. Conditional drop-rebound (079). Operational definition (first qualifying session, earnings session, QQQ price
   return from unadjusted closes, market number from a snapshot at the trigger close, window end 2027-03-29 because
   2027-03-26 is Good Friday). Model numbers on the pre-registered liquidity definition (20-session average dollar
   volume to day -1, PREREG Amendment 6; the logged row used a window ending at day 0). A second row gives the same
   event with model numbers from listings younger than 250 sessions at the drop (ANT's class through Mar 19; found
   by the checker after the results were seen, so post hoc).

python -I corrections_1215.py [--dry-run]"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import ast, csv, json, math, datetime as dt
import numpy as np, pandas as pd
from scipy.stats import norm
import common as C
from research.single import levmath as lm

DRY = "--dry-run" in sys.argv
OUTF = C.REPO / "outputs" / "single" / "forecasts.csv"
META = C.REPO / "outputs" / "single" / "forecast_meta_2026-12-15_corrections.json"
now = dt.datetime.now(dt.timezone.utc)
assert now < dt.datetime(2026, 12, 15, 14, 30, tzinfo=dt.timezone.utc), "must be logged before the Dec 15 open"
MADE = now.strftime("%Y-%m-%dT%H:%M:%SZ")
S0, R, BORROW = 123.21, 0.039, 0.003
old = pd.read_csv(OUTF, dtype=str, keep_default_na=False)
byid = {r["forecast_id"]: r for r in old.to_dict("records")}
assert len(old) == 79 and old.forecast_id.is_unique
rows, meta = [], {"made_at_utc": MADE, "purpose": "correction batch after the independent checker's part 2 (K1, K2)",
                  "data_asof": "2026-12-14 16:00 ET close (S0 123.21)", "rows": [], "checks": {}}
NUM = ("model_prob", "market_prob", "model_value", "market_value", "model_q05", "model_q25", "model_q50", "model_q75", "model_q95")


def add(family, sup, base_id=None, **k):
    base = dict(byid[base_id or sup])
    base.update(k)
    base["family"] = family
    base["made_at_utc"] = MADE
    base["forecast_id"] = f"ANT-20261215-{family}-{80 + len(rows):03d}"
    for f in NUM:
        if isinstance(base[f], float):
            base[f] = f"{base[f]:.6f}"
    rows.append(base)
    meta["rows"].append({"forecast_id": base["forecast_id"], "supersedes": sup or ""})
    return base


qj = json.loads((C.RES / "ant" / "ant_q_20261214.json").read_text())
E = qj["expiries"]


def smile(e):
    p = dict(E[e]["svi"])
    return lm.SVI(p["a"], p["b"], p["rho"], p["m"], p["sig"], p["T"])


def digital(w, w1, k):
    """P(S_T >= K) from total variance w(k) and its slope w'(k) at k = ln(K/F)."""
    sw = math.sqrt(w)
    d2 = -k / sw - 0.5 * sw
    return float(norm.cdf(d2) - norm.pdf(d2) * w1 / (2.0 * sw))


def interp_digital(e1, e2, T, F, K):
    s1, s2 = smile(e1), smile(e2)
    T1, T2 = E[e1]["T"], E[e2]["T"]
    a = (T - T1) / (T2 - T1)
    k = math.log(K / F)
    w = (1 - a) * float(s1.w(k)) + a * float(s2.w(k))
    w1 = (1 - a) * float(s1.dw(k)) + a * float(s2.dw(k))
    return digital(w, w1, k), a


# ---------------------------------------------------------------- A. terminal: Jan 29 from the monthlies
chk = {}
for e in ("2026-12-18", "2027-01-15", "2027-02-19", "2027-03-19"):   # the closed form against the logged numerical RND
    s, F = smile(e), E[e]["F"]
    for m in ("0.85", "1.00", "1.20"):
        k = math.log(float(m) * S0 / F)
        chk[f"{e} p_above {m}: closed form - logged"] = digital(float(s.w(k)), float(s.dw(k)), k) - E[e]["p_above"][m]
meta["checks"]["closed_form_vs_logged_monthlies_max_abs"] = max(abs(v) for v in chk.values())
assert meta["checks"]["closed_form_vs_logged_monthlies_max_abs"] < 2e-3, chk
T29, F29 = E["2027-01-29"]["T"], E["2027-01-29"]["F"]
assert abs(F29 / (S0 * math.exp((R - BORROW) * T29)) - 1) < 1e-9
jan = {}
for sid, lvl, side in (("ANT-20261214-terminal-010", 147.85, "above"), ("ANT-20261214-terminal-011", 123.21, "above"),
                       ("ANT-20261214-terminal-012", 104.73, "below")):
    pa, a = interp_digital("2027-01-15", "2027-02-19", T29, F29, lvl)
    pq = pa if side == "above" else 1.0 - pa
    src = byid[sid]
    assert f"${lvl:.2f}" in src["event"]
    jan[sid] = {"logged_market": float(src["market_prob"]), "interpolated": pq, "weight_on_feb19": a}
    add("terminal", sid, market_prob=pq,
        market_method=("total-variance interpolation (linear in calendar time, fixed k = ln(K/F), carry forward) of the "
                       "2027-01-15 and 2027-02-19 SVI smiles on the Dec 14 close chain; digital = N(d2) - phi(d2) w'/(2 sqrt w)"),
        notes=(f"supersedes {sid}: same event and model number; its market number came from an SVI fit to the Jan 29 weekly, "
               f"whose quotes were too wide to read (logged {float(src['market_prob']):.4f}, now {pq:.4f}; weight on Feb 19 {a:.3f}). "
               "Split- and dividend-adjusted close; ties count as the event."))
meta["checks"]["jan29"] = jan
dec = {}
for sid, lvl, side in (("ANT-20261214-terminal-004", 147.85, "above"), ("ANT-20261214-terminal-005", 123.21, "above"),
                       ("ANT-20261214-terminal-006", 104.73, "below")):
    pa, a = interp_digital("2026-12-18", "2027-01-15", E["2026-12-31"]["T"], E["2026-12-31"]["F"], lvl)
    dec[sid] = {"logged_market_own_smile": float(byid[sid]["market_prob"]), "interpolated_check": pa if side == "above" else 1 - pa}
meta["checks"]["dec31_kept_own_smile"] = dec

# ---------------------------------------------------------------- B. exit value rows: optional-stopping fair value
ex = pd.read_csv(C.RES / "ant" / "exits.csv")
WIN_END = {"to Jan 29": "2027-01-29", "to assumed report (Feb 24)": "2027-02-24"}
exits = {}
for r in ex.itertuples():
    ev = f"{r.vehicle}: return at exit (target, stop or the {WIN_END[r.window]} close), after half-spreads"
    hit = old[(old.family == "exit") & (old.event == ev)]
    assert len(hit) == 1, ev
    sid = hit.forecast_id.iloc[0]
    exits[sid] = {"logged_market": float(byid[sid]["market_value"]), "fair": float(r.Q_carry_return),
                  "tilted_mart_err": float(r.Q_mart_err)}
    assert abs(float(byid[sid]["market_value"]) - r.Q_exp_return) < 1e-6
    add("exit", sid, market_value=float(r.Q_carry_return),
        market_method=("optional-stopping fair value under the market measure: E_Q[(carry growth per session)^(sessions "
                       "held)] after half-spreads, the exit-time distribution from the tilted Q-base paths; any exit rule "
                       "has this expected return in a fair game"),
        notes=(f"supersedes {sid}: same event and model number; the logged market value was the tilted paths' mean exit "
               f"return ({float(byid[sid]['market_value']):+.6f}), which missed the fair value ({r.Q_carry_return:+.6f}) "
               f"because the tilt's martingale constraints did not all bind (optional-stopping error {r.Q_mart_err:+.4f}). "
               "Entry at the Dec 14 close (funds: Dec 14 NAV); target fills at the limit or a gapped open; stop on the close."))
meta["checks"]["exit_values"] = exits

# ---------------------------------------------------------------- C. trigger to Mar 19: reaction session Feb 25
ZP = np.load(C.RES / "ant" / "ant_paths.npz")
dates = pd.DatetimeIndex(ZP["dates"])
cp = ZP["close"].astype(np.float64)
lr = np.diff(np.log(np.column_stack([np.full(cp.shape[0], S0), cp])), axis=1)
ov = json.loads((C.RES / "ant" / "overlays.json").read_text())


def p_trigger(end, excl):
    ib = int(dates.get_loc(pd.Timestamp(end)))
    mask = np.array([d not in {pd.Timestamp(x) for x in excl} for d in dates])
    return float(((lr[:, :ib + 1] <= math.log(0.90)) & mask[None, :ib + 1]).any(axis=1).mean())


p_old, p_076 = p_trigger("2027-03-19", ["2027-02-24"]), p_trigger("2027-02-19", ["2027-02-24"])
assert abs(p_old - float(byid["ANT-20261214-trigger-077"]["model_prob"])) < 1e-6
assert abs(p_076 - float(byid["ANT-20261214-trigger-076"]["model_prob"])) < 1e-6
p_new = p_trigger("2027-03-19", ["2027-02-25"])
both = p_trigger("2027-03-19", ["2027-02-24", "2027-02-25"])
j25 = int(dates.get_loc(pd.Timestamp("2027-02-25")))
j24 = int(dates.get_loc(pd.Timestamp("2027-02-24")))
meta["checks"]["trigger"] = {"logged_077_excl_feb24": p_old, "reproduced_076": p_076, "excl_feb25": p_new,
                             "excl_feb24_and_feb25": both,
                             "sd_log_return_feb24": float(lr[:, j24].std()), "sd_log_return_feb25": float(lr[:, j25].std()),
                             "share_falls_10pct_feb24": float((lr[:, j24] <= math.log(0.9)).mean()),
                             "share_falls_10pct_feb25": float((lr[:, j25] <= math.log(0.9)).mean()),
                             "overlays_version": ov.get("version", "")}
EARN_TXT = ("the session that is not the earnings reaction session (the release session if ANT reports before the open, "
            "else the next session, on the announced date; assumed 2027-02-25 until the date is announced)")
add("trigger", "ANT-20261214-trigger-077", model_prob=p_new,
    event=("ANT has a close-to-close fall of 10% or more (log return <= log 0.9, unadjusted closes) on a session other than "
           "the earnings reaction session (the release session if ANT reports before the open, else the next session, on "
           "the announced date; assumed 2027-02-25 until the date is announced) between Dec 15 2026 and 2027-03-19 "
           "(the drop-rebound rule's trigger, before its QQQ condition)"),
    notes=(f"supersedes ANT-20261214-trigger-077 ({p_old:.6f}), which excluded 2027-02-24 while the model paths put the "
           f"report's reaction at the 2027-02-25 open, so the modeled earnings gap counted as a trigger. Upper bound for the "
           f"rule's trigger: the rule also needs QQQ above -2% that day. Row 076 (to Feb 19) is unaffected."))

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


base_incl = s[complete & (s.adv_usd >= 1e9) & (s.qqq_day0 > -0.02)]
base_prev = s[complete & (s.adv_prev >= 1e9) & (s.qqq_day0 > -0.02)]
st = {"incl_day0_all": stats(base_incl), "incl_day0_young": stats(base_incl[base_incl.age_class == "young"]),
      "prereg_all": stats(base_prev), "prereg_young": stats(base_prev[base_prev.age_class == "young"]),
      "prereg_old": stats(base_prev[base_prev.age_class == "old"])}
st["prereg_young_names"] = base_prev[base_prev.age_class == "young"].groupby("ticker").r_under.agg(["count", "mean"]).round(4).reset_index().values.tolist()
st["prereg_young_age_sources"] = base_prev[base_prev.age_class == "young"].age_source.value_counts().to_dict()
meta["checks"]["conditional"] = st
COND_EVENT = ("IF ANT first closes 10% or more below its prior close (log return <= log 0.9, unadjusted closes) on a session "
              "other than the earnings reaction session (the release session if ANT reports before the open, else the next "
              "session, on the announced date; assumed 2027-02-25 until the date is announced), with QQQ's close-to-close "
              "price return (unadjusted closes) above -2% on that session, between Dec 15 2026 and Mar 19 2027 (the first "
              "session meeting all three conditions is the trigger): ANT's close 5 NYSE sessions after the trigger is above "
              "the trigger close")
MKT = ("at the trigger close: Phi(-0.5 x IV x sqrt(5/252)), IV the ATM implied vol of the nearest ANT expiry at least 5 "
       "sessions out, recorded in outputs/single/market_snapshots.csv by the grading run on the trigger day (risk-neutral "
       "chance of a positive 5-session return, carry ignored); no snapshot means no market number")


def cond_row(sup, g, lab, extra):
    qs = g["q"]
    return add("conditional", sup, base_id="ANT-20261214-conditional-079", event=COND_EVENT, window_start="2026-12-15", window_end="2027-03-29",
               model_prob=g["p_up"], model_value=g["mean"], market_prob="", market_value="",
               model_q05=qs[0], model_q25=qs[1], model_q50=qs[2], model_q75=qs[3], model_q95=qs[4],
               market_method=MKT, resolves_on="trigger date + 5 NYSE sessions (at the latest 2027-03-29; 2027-03-26 is Good Friday)",
               notes=(f"{extra} Model numbers: {lab}: non-earnings single-name falls of 10%+ (S8 sample), 20-session average "
                      f"dollar volume to day -1 of at least $1B (PREREG Amendment 6), QQQ above -2% on the drop day, 2022-26, "
                      f"close-to-close 5-session price return from the drop close: {g['n']} trades, {g['episodes']} episodes, "
                      f"{g['names']} names, share above zero {g['p_up']:.3f}, mean {g['mean']:+.4f} (after 5 bp a side "
                      f"{g['net_mean']:+.4f}; episode t {g['ep_t']:.2f}), median {g['median']:+.4f}; calm {g['calm'][0]} "
                      f"trades, share {g['calm'][1]:.3f}, mean {g['calm'][2]:+.4f}; volatile {g['volatile'][0]}, share "
                      f"{g['volatile'][1]:.3f}, mean {g['volatile'][2]:+.4f}. model_value: that mean; quantiles: those "
                      f"returns. Label: promising (tier 2). Logged before the 2026-12-15 open and before any trigger."))


pooled = cond_row("ANT-20261214-conditional-079", st["prereg_all"], "all listing ages",
         "supersedes ANT-20261214-conditional-079: exact trigger, earnings-session and QQQ definitions, a market number "
         "fixed at the trigger close, and the window's end moved to 2027-03-29 (5 sessions after Mar 19; Mar 26 is a holiday); "
         "its model numbers used a liquidity window ending at day 0.")
cond_row("", st["prereg_young"], "listings younger than 250 sessions at the drop (ANT's class through Mar 19)",
         f"Same event as {pooled['forecast_id']}, graded on the same outcome; model numbers from young listings only, "
         "a split the independent checker found after the results were seen (post hoc). Listing age: first-trade dates from "
         "the IPO, Nasdaq-100 and S&P 500 event tables and the universe file, else the earliest daily bar.")
assert [r["family"] for r in rows].count("conditional") == 2 and len(rows) == 22, [r["forecast_id"] for r in rows]
meta["earnings_assumption"] = ("first report after the close of 2027-02-24 (tentative; date not announced), reaction session "
                               "2027-02-25. This corrects forecast_meta_2026-12-14.json, which said 2027-02-23 and 2027-02-24 "
                               "while the model paths (overlays %s) put the reaction at the 2027-02-25 open." % ov.get("version", ""))

print(json.dumps({k: v for k, v in meta["checks"].items() if k not in ("conditional", "exit_values")}, indent=1, default=float))
for k in ("incl_day0_all", "incl_day0_young", "prereg_all", "prereg_young", "prereg_old"):
    g = st[k]
    print(f"{k:16s} n {g['n']:4d} ep {g['episodes']:3d} names {g['names']:3d} p_up {g['p_up']:.3f} mean {g['mean']:+.4f} "
          f"net {g['net_mean']:+.4f} median {g['median']:+.4f} ep_t {g['ep_t']:+.2f} calm {g['calm']} vol {g['volatile']}")
print("young names", st["prereg_young_names"], st["prereg_young_age_sources"])
print(len(rows), "rows:", rows[0]["forecast_id"], "...", rows[-1]["forecast_id"])
if DRY:
    sys.exit(0)
assert not old.forecast_id.isin([r["forecast_id"] for r in rows]).any()
with open(OUTF, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(old.columns))
    w.writerows(rows)
META.write_text(json.dumps(meta, indent=1, default=float))
print("appended", len(rows), "rows;", META.name)
