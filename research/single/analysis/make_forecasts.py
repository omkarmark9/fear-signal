"""Dated ANT forecasts, logged before their outcomes (research/single: a backtest never makes a live rule; it becomes
a dated, single-outcome prediction graded live). One row per event: the model's probability (P, real world) beside
the market's (Q, from the Dec 14 close option chain), with the model version. Writes
outputs/single/forecasts.csv (append-only log; rows are never edited, outcomes go in grades.csv).

Families
  terminal  ANT closes at/above or at/below a level on a date. Market: the SVI smile's Breeden-Litzenberger
            probability (market-observed up to the smile fit).
  exit      first exit of a position opened at the Dec 14 close: GTC sell at the target fills before a close at/below
            the stop, the stop-out chance, the expected return. Market: martingale-constrained Q-base paths
            (market-consistent, not market-observed).
  window    ANT's total return over a window around scheduled events is above zero. Market: Q-base paths.
  vol       ANT's close-to-close realized volatility over a window, and the chance it exceeds the ATM implied vol.
  trigger   chance that the conditional drop-rebound rule triggers before a date (model only).
  conditional  the drop-rebound rule's outcome if it triggers (scored only if it does).
python -I make_forecasts.py"""
import sys
sys.path.insert(0, "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant/analysis")
import csv, json, math, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
import common as C

REPO = Path("/home/user/fear-signal")
OUTF = REPO / "outputs" / "single" / "forecasts.csv"
S0, R, BORROW = 123.21, 0.039, 0.003
MADE = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
VERSION = "ant-p1.0"
ASOF = "2026-12-14 16:00 ET close (S0 123.21)"
Q_SMILE = "SVI smile on the Dec 14 close option chain, Breeden-Litzenberger probability"
Q_PATH = "Q-base paths (model dynamics, carry drift) tilted to reprice the Dec 14 close chain, with martingale and fair-exit constraints"

pm = json.loads((C.RES / "ant" / "ant_pmodel.json").read_text())
qj = json.loads((C.RES / "ant" / "ant_q_20261214.json").read_text())
ZP = np.load(C.RES / "ant" / "ant_paths.npz"); ZQ = np.load(C.RES / "ant" / "ant_qpaths.npz")
dates = pd.DatetimeIndex(ZP["dates"]); assert (dates == pd.DatetimeIndex(ZQ["dates"])).all()
cp, cq = ZP["close"].astype(np.float64), ZQ["close"].astype(np.float64)
wq = np.load(C.RES / "ant" / "ant_qbase_weights.npy").astype(np.float64)
NP = cp.shape[0]; wp = np.full(NP, 1.0 / NP)
ex = pd.read_csv(C.RES / "ant" / "exits.csv")
ov = json.loads((C.RES / "ant" / "overlays.json").read_text())
qw = json.loads((C.RES / "ant" / "ant_qweights.json").read_text())

meta = {"model_version": VERSION, "made_at_utc": MADE, "data_asof": ASOF,
        "P": {"dynamics": "GJR-t daily variance, Kou gap jumps, overnight/intraday split, Brownian-bridge high/low",
              "fit": "IPO panel (primary+secondary tiers) 2022-01-03..2026-11-27, %d names" % pm["fit"]["n_names"],
              "level": "per-path seasoned vol drawn from the panel regression of realized vol in sessions 18-60: median %.3f, true-vol sd %.3f" % (pm["vol_level_median"], pm["vol_sd_true"]),
              "state": "Yang-Zhang 10-session range vol %.3f (state ratio %.3f; close-to-close GJR ratio %.3f reported)" % (pm["yz10"], pm["ant_state_ratio"], pm["ant_state_ratio_cc"]),
              "drift": "6%% a year expected return plus event overlays %s (total log shift to 2027-03-19 %.4f)" % (ov["version"], ov["total_log_shift_to_2027-03-19"]),
              "paths": NP},
        "Q": {"terminal": Q_SMILE, "paths": Q_PATH, "qbase_vol_multiplier": pm["qbase"]["vol_multiplier"],
              "weights": qw},
        "earnings_assumption": "first report after the close of 2027-02-23 (tentative; date not announced), reaction session 2027-02-24"}

rows = []
def add(**k):
    base = {"forecast_id": "", "made_at_utc": MADE, "data_asof": ASOF, "model_version": VERSION, "underlying": "ANT",
            "family": "", "event": "", "window_start": "", "window_end": "", "kind": "binary", "model_prob": "",
            "market_prob": "", "model_value": "", "market_value": "", "model_q05": "", "model_q25": "", "model_q50": "",
            "model_q75": "", "model_q95": "", "market_method": "", "resolves_on": "", "scoring": "", "notes": ""}
    base.update(k)
    base["forecast_id"] = f"ANT-20261214-{base['family']}-{len(rows) + 1:03d}"
    for f in ("model_prob", "market_prob", "model_value", "market_value", "model_q05", "model_q25", "model_q50", "model_q75", "model_q95"):
        if isinstance(base[f], float):
            base[f] = f"{base[f]:.6f}"
    rows.append(base)

BIN = "Brier and log loss, model vs market; skill = market loss - model loss"
# ---------------------------------------------------------------- terminal
for exp in ("2026-12-18", "2026-12-31", "2027-01-15", "2027-01-29", "2027-02-19", "2027-03-19"):
    j = int(dates.get_loc(pd.Timestamp(exp))); ST = cp[:, j]; pa = qj["expiries"][exp]["p_above"]
    for lab, m, side in (("at or above +20%", 1.20, "above"), ("at or above the Dec 14 close", 1.00, "above"), ("at or below -15%", 0.85, "below")):
        lvl = round(m * S0, 2)
        pP = float(np.mean(ST >= m * S0)) if side == "above" else float(np.mean(ST <= m * S0))
        pQ = float(pa[f"{m:.2f}"]) if side == "above" else float(1.0 - pa[f"{m:.2f}"])
        add(family="terminal", event=f"ANT closes {lab} ({'>=' if side == 'above' else '<='} ${lvl:.2f}) on {exp}",
            window_start="2026-12-14", window_end=exp, model_prob=pP, market_prob=pQ, market_method=Q_SMILE,
            resolves_on=exp, scoring=BIN, notes="split- and dividend-adjusted close; ties count as the event")
# ---------------------------------------------------------------- exits
WIN_END = {"to Jan 29": "2027-01-29", "to assumed report (Feb 24)": "2027-02-24"}
for r in ex.itertuples():
    end = WIN_END[r.window]
    v = r.vehicle
    tgt = v.split()[-1] if "brief" not in v else v.split()[-1]
    desc = {"stock +20%/-15%": "ANT bought at the Dec 14 close: GTC sell at +20% ($147.85)",
            "stock +20%/-25% (brief)": "ANT bought at the Dec 14 close: GTC sell at +20% ($147.85)"}
    add(family="exit", event=f"{v}: target fills before a close at or below the stop, by the {end} close",
        window_start="2026-12-15", window_end=end, model_prob=float(r.P_target_first), market_prob=float(r.Q_target_first),
        market_method=Q_PATH, resolves_on=end, scoring=BIN,
        notes=f"entry at the Dec 14 close (funds: Dec 14 NAV); target fills at the limit or at a gapped open; stop on the close; Q optional-stopping error {r.Q_mart_err:+.4f}")
    add(family="exit", event=f"{v}: stopped out (a close at or below the stop before the target), by the {end} close",
        window_start="2026-12-15", window_end=end, model_prob=float(r.P_stopped), market_prob=float(r.Q_stopped),
        market_method=Q_PATH, resolves_on=end, scoring=BIN, notes="as above")
    add(family="exit", kind="value", event=f"{v}: return at exit (target, stop or the {end} close), after half-spreads",
        window_start="2026-12-15", window_end=end, model_value=float(r.P_exp_return), market_value=float(r.Q_exp_return),
        model_q50=float(r.P_median_return), market_method=Q_PATH, resolves_on=end,
        scoring="squared error of the expected return; the median is reported, not scored", notes="as above")
# ---------------------------------------------------------------- windows around scheduled events
WINDOWS = [("2026-12-14", "2026-12-18", "Dec 15 unlock (303M shares) and the Nasdaq-100/FTSE buy at the Dec 18 close"),
           ("2026-12-18", "2026-12-31", "after index entry (effective Dec 21) and the Dec 15 unlock's post window; year-end"),
           ("2026-12-31", "2027-01-06", "Jan 5 unlock (303M shares), day 0 and day +1"),
           ("2027-01-06", "2027-01-15", "between unlocks"),
           ("2027-01-15", "2027-01-20", "Jan 19 unlock (353M shares), day 0 and day +1 (Jan 18 is a holiday)"),
           ("2027-01-29", "2027-02-03", "Feb 2 unlock (353M shares), day 0 and day +1"),
           ("2026-12-14", "2027-02-19", "the whole pre-report stretch")]
for a, b, why in WINDOWS:
    ia = -1 if a == "2026-12-14" else int(dates.get_loc(pd.Timestamp(a)))
    ib = int(dates.get_loc(pd.Timestamp(b)))
    rp = (cp[:, ib] / (S0 if ia < 0 else cp[:, ia])) - 1.0
    rq = (cq[:, ib] / (S0 if ia < 0 else cq[:, ia])) - 1.0
    qs = np.quantile(rp, [0.05, 0.25, 0.5, 0.75, 0.95])
    add(family="window", event=f"ANT's total return from the {a} close to the {b} close is above zero ({why})",
        window_start=a, window_end=b, model_prob=float(np.mean(rp > 0)), market_prob=float(wq @ (rq > 0)),
        model_value=float(np.mean(rp)), market_value=float(wq @ rq), model_q05=float(qs[0]), model_q25=float(qs[1]),
        model_q50=float(qs[2]), model_q75=float(qs[3]), model_q95=float(qs[4]), market_method=Q_PATH, resolves_on=b,
        scoring=BIN + "; the return quantiles get a PIT", notes="model_value/market_value: expected total return")
# ---------------------------------------------------------------- realized vol
for b, exp in (("2027-01-29", "2027-01-29"), ("2027-03-19", "2027-03-19")):
    ib = int(dates.get_loc(pd.Timestamp(b)))
    def rv(c):
        lr = np.diff(np.log(np.column_stack([np.full(c.shape[0], S0), c[:, :ib + 1]])), axis=1)
        return np.sqrt(252.0 * np.mean(lr ** 2, axis=1))
    vP, vQ = rv(cp), rv(cq)
    iv = float(qj["expiries"][exp]["atm_iv"])
    qs = np.quantile(vP, [0.05, 0.25, 0.5, 0.75, 0.95])
    order = np.argsort(vQ); cw = np.cumsum(wq[order])
    qmed = float(vQ[order][np.searchsorted(cw, 0.5)])
    add(family="vol", event=f"ANT's close-to-close realized vol, Dec 15 to {b} (annualized, root mean square of log returns, 252 a year), exceeds the {exp} ATM implied vol {iv:.3f}",
        window_start="2026-12-15", window_end=b, model_prob=float(np.mean(vP > iv)), market_prob=float(wq @ (vQ > iv)),
        model_value=float(np.median(vP)), market_value=qmed, model_q05=float(qs[0]), model_q25=float(qs[1]),
        model_q50=float(qs[2]), model_q75=float(qs[3]), model_q95=float(qs[4]), market_method=Q_PATH + "; the realized-vol distribution under Q depends on the model's vol of vol, so this market number is model-dependent; ATM IV from the SVI smile",
        resolves_on=b, scoring=BIN + "; quantiles get a PIT", notes="model_value/market_value: median realized vol")
# ---------------------------------------------------------------- drop-rebound rule (conditional, promising only)
lr_all = np.diff(np.log(np.column_stack([np.full(NP, S0), cp])), axis=1)
earn = {pd.Timestamp("2027-02-24")}
mask = np.array([d not in earn for d in dates])
for b in ("2027-02-19", "2027-03-19"):
    ib = int(dates.get_loc(pd.Timestamp(b)))
    hit = ((lr_all[:, :ib + 1] <= math.log(0.90)) & mask[None, :ib + 1]).any(axis=1)
    add(family="trigger", event=f"ANT has a close-to-close fall of 10% or more on a non-earnings session between Dec 15 and {b} (the drop-rebound rule's trigger, before its QQQ condition)",
        window_start="2026-12-15", window_end=b, model_prob=float(np.mean(hit)), market_prob="",
        market_method="none (no traded market for this)", resolves_on=b,
        scoring="Brier and log loss of the model alone", notes="upper bound for the rule's trigger: the rule also needs QQQ above -2% that day")
tr = pd.read_csv(C.RES / "backtests" / "trades_events.csv.gz", low_memory=False)
tr = tr[(tr.strategy == "S8_fade_noearn_after_down|stock|time") & (tr.adv_usd >= 1e9)]
p_win, m_ret, med_ret, n_tr = float((tr.ret > 0).mean()), float(tr.ret.mean()), float(tr.ret.median()), int(len(tr))
add(family="conditional", event="IF ANT first closes 10% or more below its prior close on a session that is not an earnings reaction, with QQQ above -2% that day, between Dec 15 2026 and Mar 19 2027: ANT's return from that close to the close 5 sessions later is above zero",
    window_start="2026-12-15", window_end="2027-03-26", model_prob=p_win, market_prob="",
    model_value=m_ret, model_q50=med_ret, market_value="",
    market_method="at the trigger close: Phi(-0.5 x IV x sqrt(5/252)) with IV the ATM implied vol of the nearest expiry at least 5 sessions out (risk-neutral chance of a positive 5-session return, carry ignored)",
    resolves_on="trigger date + 5 sessions", scoring=BIN + "; scored only if the trigger occurs (first trigger only)",
    notes=f"panel evidence (tier 2, label promising): {n_tr} trades after non-earnings single-name drops of 10%+ in names with average daily value traded >= $1B, 2022-26 (stock, entry at the drop close, exit 5 sessions later): mean {m_ret:+.4f}, median {med_ret:+.4f}, share above zero {p_win:.3f}. model_value: that mean; model_q50: that median")

cols = list(rows[0].keys())
new = not OUTF.exists()
if not new:
    old = pd.read_csv(OUTF, dtype=str)
    assert not old.forecast_id.isin([r["forecast_id"] for r in rows]).any(), "forecast ids already logged; the log is append-only"
with open(OUTF, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    if new:
        w.writeheader()
    w.writerows(rows)
(REPO / "outputs" / "single" / "forecast_meta_2026-12-14.json").write_text(json.dumps(meta, indent=1, default=float))
print(len(rows), "rows appended to", OUTF)
