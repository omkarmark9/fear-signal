"""Both models on recent sessions, and what the trading model does next.

Model 1 is the frozen v3 fear model on the latest bars (pipeline._live_state).
Model 2 runs each family's chosen variant on those readings, using
signals.from_live. Its tickets are dated on the NYSE calendar, and open
tickets are marked to the latest close:
- gross return;
- excess over beta x the equal-weight basket bought at the same open.

A ticket's tier comes from the dev selection and the single holdout read
(research/trading/candidates.md, "Tiers"). Before those exist, every ticket
is Tier 0 (display only). Two more sources set ND's tier:
- the prospective read, once it has run under the committed declaration;
- the declared live monitors, which can only lower it (research/trading/PROSPECTIVE.md).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import calendar, engine, families as F, protocol, registry, signals

LIVE_OUT = protocol.OUT / "live"
# ticket dating needs 1 + H future sessions (SR1 H 5, ND1 H 20), plus a margin. Asking for no
# more keeps trading-live running until late November 2028 on the NYSE tables through 2028.
FUTURE_SESSIONS = 25


def state(source: str = "yahoo", full: bool = False):
    """Model 1 on the live panel and the rule features on the live price cache.

    Returns (mk, st, rf, prices, report), plus model 1's features when ``full``. The
    report records the names either cache restored from the archive (archive.py)."""
    from .. import pipeline
    mk, st, sig, feat, report = pipeline._live_state(source)
    prices = engine.Prices.load(live=True)
    if prices.dates[-1] != feat.obs.dates[-1]:
        raise RuntimeError(f"price cache ends {prices.dates[-1].date()} but the fear panel ends "
                           f"{feat.obs.dates[-1].date()}: refresh both (fearsignal live; fearsignal trading-data)")
    if prices.report is not None:
        report = {**report, "trade_from_archive": prices.report.get("from_archive", {})}
    inp = signals.from_live(mk, st, feat, prices)
    rf = signals.rule_features(inp, feat)
    return (mk, st, rf, prices, report, feat) if full else (mk, st, rf, prices, report)


def family_status(apply_prospective: bool = True) -> dict:
    """Tier per family from config/trading_selected.json and the holdout results.

    Once the prospective read has run under the committed declaration, its mechanical
    consequence sets ND's tier (research/trading/PROSPECTIVE.md, "Consequences")."""
    out = {"SR": {"chosen": "SR1", "tier": 0, "why": "dev selection not run"},
           "ND": {"chosen": "ND1", "tier": 0, "why": "dev selection not run"},
           "RF": {"chosen": "RF1", "state": "OFF", "why": "dev selection not run"}}
    if not protocol.SELECTED.exists():
        return out
    sel = json.loads(protocol.SELECTED.read_text())["families"]
    hpath = protocol.OUT / "holdout" / "holdout_results.json"
    # a read counts only if it was made under the committed selection (audit SP-6)
    hold = json.loads(hpath.read_text()) if protocol.holdout_matches_selection() else {}
    for k in ("SR", "ND"):
        s = sel[k]
        o = {"chosen": s["chosen"], "adopted": s["adopted"]}
        h = hold.get(f"{k}.{s['chosen']}")
        if not s["adopted"]:
            o.update(tier=0, why="not adopted on dev")
        elif h is None:
            o.update(tier=0, why="holdout not read under the committed selection")
        elif h.get("status") != "confirmation read":
            o.update(tier=0, why="no confirmation read")
        elif h["stats"]["mean_daily"] <= 0:
            o.update(tier=0, why="holdout disagrees")
        elif h["stats"]["t"] < 1:
            o.update(tier=1, why="adopted; holdout agrees with t < 1")
        else:
            o.update(tier=2, why="adopted; holdout agrees with t >= 1")
        out[k] = o
    if apply_prospective and out["ND"].get("adopted"):
        out["ND"] = _prospective_consequence(out["ND"])
    r = sel["RF"]
    h = hold.get(f"RF.{r['chosen']}")
    confirmed = bool(h and h.get("confirmed") and h.get("status") == "confirmation read")
    out["RF"] = {"chosen": r["chosen"], "adopted": r["adopted"], "state": "ON" if confirmed else "OFF",
                 "why": "adopted and confirmed on 2026" if confirmed else
                 ("not adopted on dev" if not r["adopted"] else "not confirmed on 2026")}
    return out


def _prospective_consequence(nd: dict) -> dict:
    from .. import frozen
    from . import prospective
    path = prospective.OUT / "read.json"
    if not (path.exists() and prospective.DECL.exists()):
        return nd
    rd = json.loads(path.read_text())
    try:
        ok = rd.get("declaration_sha256") == frozen.committed_spec_hash(prospective.DECL)
    except Exception:
        ok = False
    if not ok:
        return {**nd, "prospective": "read.json is not from the committed declaration; ignored"}
    d = rd["decision"]
    mon = rd.get("monitor_at_end") or {}
    # the live monitors restart after the sample: the read's tier already counts every
    # in-sample firing (prospective.decide), so they must not lower it a second time
    return {**nd, "tier": int(d["ND_tier_after"]), "why": f"prospective read: {d['why']}",
            "prospective_read": {"window": rd["window"], "monitors_count_signals_after": rd["last_countable_signal"],
                                 "tier_after_review": d.get("ND_tier_after_review"),
                                 "read_closed_events": int(mon.get("closed_events", 0)),
                                 "read_demotions_at": [int(x) for x in mon.get("demotions_counted", [])],
                                 "counts_of_reads": prospective.counts_of_reads()}}


def model1_table(mk: pd.DataFrame, st: pd.DataFrame, rf: signals.RuleFeatures, days) -> pd.DataFrame:
    rows = []
    for d in days:
        s = st[st["date"] == d]
        big = s[s["x"] >= 3].sort_values("x", ascending=False)
        top = s.sort_values("Z", ascending=False).head(5)
        rows.append({"date": d.date(), "M_pct": mk.loc[d, "M_pct"], "M_pct_lo": mk.loc[d, "M_pct_lo"],
                     "band": mk.loc[d, "band"], "high_conviction_fear": bool(mk.loc[d, "high_conviction"]),
                     "breadth": mk.loc[d, "breadth"], "share_x_ge_2": float(rf.share_hit2.get(d, np.nan)),
                     "systemic": bool(rf.systemic.get(d, False)), "half_day": bool(rf.half_day.get(d, False)),
                     "n_x_ge_3": int(len(big)), "x_ge_3": ", ".join(big["ticker"].head(8)),
                     "most_afraid": ", ".join(f"{r.ticker} {r.Z:.2f}" for r in top.itertuples())})
    return pd.DataFrame(rows).set_index("date")


def _mark(v: registry.Variant, rows: pd.DataFrame, rf, prices: engine.Prices, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Date and mark each ticket: entry next open, exit H sessions later, P/L to the last close."""
    dates = prices.dates
    last = len(dates) - 1
    ao = prices.adj_open.to_numpy(float)
    ac = prices.adj_close.to_numpy(float)
    ok = engine.tradable(prices)
    pos = {d: i for i, d in enumerate(dates)}
    col = {c: j for j, c in enumerate(prices.adj_close.columns)}
    out = []
    sgn = 1.0 if v.side == "long" else -1.0
    # audit SP-3: realised outcomes inside the 2026 holdout stay hidden until the holdout has
    # been read under the committed selection (the read is the only sanctioned look)
    from . import gates
    hide_until = None if protocol.holdout_matches_selection() else gates.HOLDOUT[1]
    for r in rows.itertuples():
        t = pos[pd.Timestamp(r.date)]
        entry = calendar.offset(cal, dates[t], 1)
        exit_ = calendar.offset(cal, dates[t], 1 + v.H)
        j = col[r.ticker]
        beta = float(rf.beta.iloc[t, j]) if np.isfinite(rf.beta.iloc[t, j]) else 1.0
        rec = {"signal": dates[t].date(), "ticker": r.ticker, "family": v.family, "variant": v.name,
               "side": "long" if v.side == "long" else "bearish info (not shortable)",
               "entry_open": entry.date(), "exit_open": exit_.date(), "beta": round(beta, 3),
               "x": round(float(rf.x.iloc[t, j]), 2), "v": round(float(rf.v.iloc[t, j]), 2),
               "u": round(float(rf.u.iloc[t, j]), 2), "g_seg": round(float(rf.g_seg.iloc[t, j]), 2),
               "M_pct": round(float(rf.M_pct.iloc[t]), 2), "status": "pending", "ret": None, "excess": None}
        e = t + 1
        if hide_until is not None and dates[t] <= hide_until:
            rec["status"] = "outcome hidden until the holdout read"
        elif e <= last and np.isfinite(ao[e, j]):
            x_end = min(t + 1 + v.H, last)
            closed = t + 1 + v.H <= last
            px_end = ao[t + 1 + v.H, j] if closed else ac[x_end, j]
            univ = ok[t] & np.isfinite(ao[e])
            b_end = (ao[t + 1 + v.H] if closed else ac[x_end])
            g = b_end / ao[e]
            RB = float(np.nanmean(np.where(univ & np.isfinite(g), g, np.nan)) - 1)
            R = float(px_end / ao[e, j] - 1)
            rec.update(status="closed" if closed else "open", ret=R, excess=sgn * (R - beta * RB),
                       marked_to=(dates[t + 1 + v.H] if closed else dates[x_end]).date())
        out.append(rec)
    return pd.DataFrame(out)


def tickets(rf, prices, status: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    byname = {v.name: v for fam in F.HOLM_FAMILIES for v in fam.variants}
    cal = calendar.sessions(prices.dates, n_future=FUTURE_SESSIONS)
    frames = []
    for fam in ("SR", "ND"):
        v = byname[status[fam]["chosen"]]
        ent = registry.entries(v, rf)
        ent["date"] = pd.to_datetime(ent["date"])
        lookback = days.min() - pd.Timedelta(days=int(v.H * 1.6) + 7)
        rows = ent[ent["date"] >= lookback]
        if len(rows):
            m = _mark(v, rows, rf, prices, cal)
            m["tier"] = status[fam]["tier"]
            frames.append(m)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def rf_exposure(rf, prices, status: dict, days) -> pd.Series:
    sh = F.har_forecast(engine.basket_legs(prices)["cc"])
    E = F.rf_weights(status["RF"]["chosen"], rf.M_pct, sh, rf.half_day)
    return E.reindex(days)


def live_monitors(status: dict, rf, prices) -> dict:
    """The declared live monitors (research/trading/PROSPECTIVE.md). They can lower ND's tier,
    never raise it.

    - Before the prospective read they count ND1 events signalled after 2026-11-27.
    - Once the read applies, they count afresh from the sample's last countable signal: the
      read's tier already includes every in-sample firing.
    - Firings logged after the sample's end and before the read (the interim) were not part
      of the read. They stand on top of its tier."""
    from . import prospective as P
    if status["ND"].get("tier", 0) <= 0:
        return status
    pr = status["ND"].get("prospective_read")
    logged = P._persisted()
    if not pr:
        P.check_counts(logged, {P.LAST_KNOWN})
        return P.apply_monitor(status, P.nd_monitor(rf, prices, int(status["ND"]["tier"]), logged=logged))
    after = pd.Timestamp(pr["monitors_count_signals_after"])
    reads = {pd.Timestamp(c) for c in pr.get("counts_of_reads", [])} | {after}
    P.check_counts(logged, {P.LAST_KNOWN} | reads)
    carried = P.interim_firings(logged, pr) + [f for f in logged if P._count(f) in reads - {after}]
    return P.apply_monitor(status, P.nd_monitor(rf, prices, int(status["ND"]["tier"]), after=after,
                                                logged=logged, carried=carried))


def main(n_days: int = 6) -> dict:
    mk, st, rf, prices, report = state()
    days = mk.index[-n_days:]
    status = family_status()
    status = live_monitors(status, rf, prices)
    m1 = model1_table(mk, st, rf, days)
    tk = tickets(rf, prices, status, days)
    E = rf_exposure(rf, prices, status, days)
    cal = calendar.sessions(prices.dates, n_future=FUTURE_SESSIONS)
    nxt = calendar.offset(cal, prices.dates[-1], 1)
    pd.set_option("display.width", 220)
    print("MODEL 1 (fear, frozen v3):")
    print(m1.round(2).to_string())
    print("\nMODEL 2 family status:", json.dumps(status, indent=1, default=str))
    if len(tk):
        print("\nMODEL 2 tickets (signal at the close; entry at the next open):")
        print(tk.to_string(index=False))
    print("\nRF exposure E (decided at each close):", E.round(2).to_dict())
    print("\nnext session:", nxt.date())
    LIVE_OUT.mkdir(parents=True, exist_ok=True)
    acts = next_actions(tk, status, nxt) if len(tk) else []
    rec = {"as_of_close": str(prices.dates[-1].date()), "next_session": str(nxt.date()), "status": status,
           "model1": _records(m1.reset_index()),
           "tickets": _records(tk) if len(tk) else [],
           "next_session_actions": acts,
           "rf_exposure": {str(k.date()): float(v) for k, v in E.items()},
           "data": {k: v for k, v in report.items() if k != "history_bars_filled"}}
    # append-only: a record already written for this close is never overwritten
    base = LIVE_OUT / f"live_{prices.dates[-1].date()}"
    path, k = base.with_suffix(".json"), 1
    while path.exists():
        k += 1
        path = LIVE_OUT / f"{base.name}_r{k}.json"
    rec["revision"] = k
    path.write_text(json.dumps(protocol.jsonable(rec), indent=1, default=str, allow_nan=False) + "\n")
    print("\nnext-session actions:", json.dumps(acts, indent=1, default=str))
    print("wrote", path)
    return rec


def _missing(v) -> bool:
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):       # a list or an array is a value, not a missing one
        return False


def _records(df: pd.DataFrame) -> list[dict]:
    """Rows as strings, with a missing value as null (strict JSON: no NaN tokens)."""
    return [{str(k): (None if _missing(v) else str(v)) for k, v in r.items()} for r in df.to_dict(orient="records")]


def next_actions(tk: pd.DataFrame, status: dict, nxt: pd.Timestamp) -> list[dict]:
    """What the trading model does at the next open, by tier."""
    out = []
    for r in tk.itertuples():
        entry, exit_ = pd.Timestamp(r.entry_open), pd.Timestamp(r.exit_open)
        live_window = entry <= nxt < exit_
        if r.family == "SR":
            if entry == nxt or exit_ == nxt or live_window:
                out.append({"ticker": r.ticker, "family": "SR", "tier": int(r.tier),
                            "action": "none (Tier 0: SR not adopted on dev; display only)",
                            "window": f"{entry.date()} -> {exit_.date()}"})
        elif r.family == "ND" and (entry == nxt or live_window):
            # The tested payoff is a ROTATION from the t+1 open: sell the name, hold beta x the
            # equal-weight AI basket (or the rest of the AI book pro rata) until t+1+H. Selling to
            # cash had no value in either sample, and a sell started mid-window was never tested
            # (results review ROB-1), so an open window only means "do not add".
            if r.tier < 1:
                act = "none (Tier 0)"
            elif entry == nxt:
                act = ("typed exit, as a rotation: if held, sell at the open and put the proceeds into "
                       "the rest of the AI basket until the window ends; do not buy the name before then")
            else:
                act = "do not add before the window ends (a sell started mid-window was not tested)"
            out.append({"ticker": r.ticker, "family": "ND", "tier": int(r.tier), "action": act,
                        "window": f"{entry.date()} -> {exit_.date()}",
                        "long_put": "not allowed below Tier 2" if r.tier < 2 else "allowed if rho <= 0.90"})
    return out
