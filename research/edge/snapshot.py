"""Evening snapshot of the option chains at the close: the am run's market inputs.

Why: the am run (about 06:35 ET) is specified to use "the prior close and the option quotes as of that close"
(PREREG_P, A4). Yahoo blanks option bids and asks overnight (seen 2026-12-11 00:55 ET: ORCL 0 of 85 calls with a
bid, MU 3 of 314), so those quotes cannot be read from Yahoo in the morning. Listed equity options stop trading at
16:00 (16:15 for some ETFs), and until about midnight Yahoo still shows the closing quotes, so this job archives them
in the evening of each session:

  - every name live.py prices (the universe + SMH): the expiries live.py's plan uses (pre-event expiries for Q, the
    expiry nearest the exit for B0, the SMH call's monthly expiries);
  - every event in events.py's window (TGTX included): the first expiry on or after its reaction session;
  - SPY, for pressure.py's C9 rows: the expiries its 21-session plan uses (Amendment A9);

into data/raw/edge/chains/<t0>_close/ in live.py's archive format (<name>_<YYYYMMDD>_C.parquet, _P.parquet,
<name>_meta.json), then writes _complete.json. The next am run (same t0) reads it: edgerun passes live and pressure
--replay <t0>_close and events --chains <t0>_close. Nothing is committed (data/raw is git-ignored).

  python -m research.edge.snapshot                 the record: after 16:30 ET on a session day (t0 = today)
  python -m research.edge.snapshot --tag TAG       development: any time; writes <t0>_close_<TAG>/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import chains, live, livedata, prodfit

MIN_BID_QUOTES = 3          # a name whose saved chains hold fewer quotes with a bid is "no_bids" (quotes already blanked)
MIN_OK_SHARE = 0.8          # a snapshot is usable when at least this share of names has bids


def snapshot_dir(t0: pd.Timestamp, tag: str = "") -> Path:
    return live.CHAIN_DIR / (f"{t0:%Y-%m-%d}_close" + (f"_{tag}" if tag else ""))


def usable(t0: pd.Timestamp, tag: str = "") -> tuple[bool, str]:
    """(usable, reason) for the am run of origin t0: a complete snapshot taken on t0 after the options close."""
    d = snapshot_dir(t0, tag)
    fn = d / "_complete.json"
    if not fn.exists():
        return False, f"no {d.name}/_complete.json"
    try:
        c = json.load(open(fn))
    except Exception as ex:
        return False, f"unreadable _complete.json ({type(ex).__name__})"
    started = pd.Timestamp(c.get("started_ny"))
    if c.get("t0") != f"{t0:%Y-%m-%d}" or started.normalize() != t0 or started < t0 + pd.Timedelta(hours=16, minutes=15):
        return False, f"snapshot not taken on {t0:%Y-%m-%d} after 16:15 (started {started})"
    if c.get("ok_share", 0) < MIN_OK_SHARE:
        return False, f"only {c.get('ok_share')} of names with bids"
    return True, f"{d.name}: {c.get('n_ok')}/{c.get('n_names')} names with bids, started {started:%H:%M}"


def plan_targets(t0: pd.Timestamp, now: pd.Timestamp) -> tuple[dict, dict, dict]:
    """(live rows per name: H, exit_day, react; events per name: reaction sessions; info). The same calendar and
    horizon code as live.py and events.py, so the archived expiries are the ones those runs will ask for."""
    from . import events as evm
    universe = prodfit.universe()
    fut = livedata.sessions_after(t0, 140)
    _, nxt, cinfo = live.calendar_live(universe + ["TGTX"], t0)
    nxt_i = nxt.set_index("name")
    rows = {}
    for nm in universe + ["SMH"]:
        rep = None if nm not in nxt_i.index else nxt_i.loc[nm].to_dict()
        H, exit_day = live.horizon(t0, rep, fut)
        if H >= 1:
            rows[nm] = {"H": H, "exit_day": exit_day, "react": live.reaction_session_of(rep, fut)}
    # pressure.py's SPY block (C9 and the touch ladder) plans max(HS) sessions with no event; the am run's pressure
    # part replays it from this snapshot (Amendment A9)
    from .pressure import HS
    rows["SPY"] = {"H": max(HS), "exit_day": fut[max(HS) - 1], "react": None}
    sf = evm.session_frame(t0, "am", now)
    evs = evm.build_events(sf, universe + ["TGTX"], nxt)
    by_name = {}
    for e in evs:
        by_name.setdefault(e["name"], []).append(pd.Timestamp(e["react"]))
    info = {"calendar": {k: v for k, v in cinfo.items() if k != "robinhood_window"}, "n_events": len(evs),
            "events_base_session": f"{sf['t_b']:%Y-%m-%d}", "events_convention": sf["origin_convention"]}
    return rows, by_name, info


def needed_expiries(nm: str, exps: list, rows: dict, ev_reacts: dict, fut: pd.DatetimeIndex) -> list:
    """live.py's planned expiries for nm (if it prices nm) plus the first expiry on/after each event reaction."""
    need = set()
    r = rows.get(nm)
    if r is not None:
        plan = live.plan_expiries(exps, fut, r["H"], r["exit_day"], r["react"], (63, 42) if nm == "SMH" else ())
        need |= {e for _, e in plan["pre"]}
        if plan["b0"] is not None:
            need.add(plan["b0"])
        need |= set(plan["extra"].values())
    for react in ev_reacts.get(nm, []):
        cand = [e for e in sorted(exps) if e >= react]
        if cand:
            need.add(cand[0])
    return sorted(need)


def take(t0: pd.Timestamp, now: pd.Timestamp, tag: str = "", names: list | None = None, spacing: float = 1.0,
         fetch=None) -> dict:
    """Fetch and archive; returns the completion record. fetch(nm) -> (yfinance-like Ticker) is for tests."""
    import yfinance as yf
    fetch = fetch or yf.Ticker
    t_start = time.time()
    rows, ev_reacts, info = plan_targets(t0, now)
    fut = livedata.sessions_after(t0, 140)
    todo = sorted(set(rows) | set(ev_reacts))
    if names:
        todo = [n for n in todo if n in set(names)]
    d = snapshot_dir(t0, tag)
    d.mkdir(parents=True, exist_ok=True)
    (d / "_complete.json").unlink(missing_ok=True)
    pacer = chains.Pacer(spacing=spacing)
    per, errors, no_bids = {}, {}, []
    for i, nm in enumerate(todo):
        try:
            t = fetch(nm)
            exps = chains.yahoo_expiries(t, pacer)
            need = needed_expiries(nm, exps, rows, ev_reacts, fut)
            under, n_bid, saved = {}, 0, []
            for e in need:
                ch = pacer.call(t.option_chain, e.strftime("%Y-%m-%d"))
                ch.calls.assign(side="C").to_parquet(d / f"{nm}_{e:%Y%m%d}_C.parquet", index=False)
                ch.puts.assign(side="P").to_parquet(d / f"{nm}_{e:%Y%m%d}_P.parquet", index=False)
                under = ch.underlying or under
                n_bid += int((pd.to_numeric(ch.calls.get("bid"), errors="coerce") > 0).sum()
                             + (pd.to_numeric(ch.puts.get("bid"), errors="coerce") > 0).sum())
                saved.append(f"{e:%Y-%m-%d}")
            meta = {"expiries": [f"{e:%Y-%m-%d}" for e in exps],
                    "underlying": {k: under.get(k) for k in ("regularMarketPrice", "regularMarketTime", "bid", "ask",
                                                             "regularMarketPreviousClose")},
                    "fetched": f"{live.ny_now():%Y-%m-%d %H:%M:%S}", "source": f"close_snapshot:{d.name}",
                    "saved": saved, "quotes_with_bid": n_bid}
            json.dump(meta, open(d / f"{nm}_meta.json", "w"), default=str)
            per[nm] = n_bid
            if n_bid < MIN_BID_QUOTES:
                no_bids.append(nm)
        except Exception as ex:          # one name's failure must not stop the snapshot
            errors[nm] = f"{type(ex).__name__}: {str(ex)[:160]}"
        if (i + 1) % 25 == 0:
            live.log(f"  snapshot {i + 1}/{len(todo)} (calls {pacer.calls}, retries {pacer.retries})")
    n_ok = sum(1 for nm in todo if nm in per and nm not in no_bids)
    rec = {"t0": f"{t0:%Y-%m-%d}", "started_ny": f"{now:%Y-%m-%d %H:%M:%S}",
           "finished_ny": f"{live.ny_now():%Y-%m-%d %H:%M:%S}", "seconds": round(time.time() - t_start, 1),
           "n_names": len(todo), "n_ok": n_ok, "ok_share": round(n_ok / max(len(todo), 1), 4),
           "no_bids": no_bids, "errors": errors, "calls": pacer.calls, "retries": pacer.retries,
           "n_files": len(list(d.glob("*_C.parquet"))), "plan": info}
    tmp = d / "_complete.json.tmp"
    json.dump(rec, open(tmp, "w"), indent=1, default=str)
    tmp.replace(d / "_complete.json")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="development: any time of day; writes <t0>_close_<TAG>/")
    ap.add_argument("--names", default=None, help="development: a subset of names")
    ap.add_argument("--spacing", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.names and not a.tag:
        raise SystemExit("--names is for tagged development snapshots only")
    now = live.ny_now()
    t0 = live.run_origin("am", now)
    if not a.tag:
        if t0 != now.normalize() or now < t0 + pd.Timedelta(hours=16, minutes=30):
            raise SystemExit(f"{now:%Y-%m-%d %H:%M} NY: the record snapshot runs after 16:30 on a session day "
                             f"(the am origin is {t0:%Y-%m-%d}); not run")
        if now >= t0 + pd.Timedelta(hours=23, minutes=30):
            raise SystemExit("after 23:30 NY Yahoo may already blank the quotes; not run")
    live.log(f"close snapshot for t0 {t0:%Y-%m-%d} into {snapshot_dir(t0, a.tag).name}")
    rec = take(t0, now, a.tag, a.names.split(",") if a.names else None, a.spacing)
    print(json.dumps({k: rec[k] for k in ("t0", "n_names", "n_ok", "ok_share", "calls", "retries", "seconds")}))
    if rec["errors"]:
        print("errors:", json.dumps(rec["errors"])[:2000])
    if rec["no_bids"]:
        print("no bids:", ",".join(rec["no_bids"]))
    return 0 if rec["ok_share"] >= MIN_OK_SHARE else 2


if __name__ == "__main__":
    sys.exit(main())
