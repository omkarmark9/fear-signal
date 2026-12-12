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
  - Amendment A10: the expiry of every call contract logged in a record run file (section 'call') whose sell-by is
    on or after t0, so the call rows can be resolved (research/edge/callres.py): each such contract's closing quote
    (bid, ask, last, mark) from the chain already fetched goes to _call_quotes.json, and its daily OHLC from Yahoo's
    per-contract history, when Yahoo serves it, to _call_ohlc.parquet;

into data/raw/edge/chains/<t0>_close/ in live.py's archive format (<name>_<YYYYMMDD>_C.parquet, _P.parquet,
<name>_meta.json), then writes _complete.json (A10: with spy_ok and spy_reason, so a SPY-only failure is visible to
the morning run: spy_status()). The next am run (same t0) reads it: edgerun passes live and pressure --replay
<t0>_close and events --chains <t0>_close. Nothing is committed (data/raw is git-ignored).

  python -m research.edge.snapshot                 the record: after 16:30 ET on a session day (t0 = today)
  python -m research.edge.snapshot --tag TAG       development: any time; writes <t0>_close_<TAG>/
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import chains, live, livedata, prodfit

MIN_BID_QUOTES = 3          # a name whose saved chains hold fewer quotes with a bid is "no_bids" (quotes already blanked)
MIN_OK_SHARE = 0.8          # a snapshot is usable when at least this share of names has bids
# Amendment A10: the call contracts' archive (read by research/edge/callres.py)
CALL_QUOTES = "_call_quotes.json"
CALL_OHLC = "_call_ohlc.parquet"
RECORD_RUN_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(am|pm)\.csv$")       # the record's run files, not tagged runs
CALL_KEY = re.compile(r"^(?P<root>[A-Z]+)_C_(?P<exp>\d{8})_(?P<K>[0-9.]+)_(?P<label>.+)$")
CALL_LOOKBACK_DAYS = 200    # run files older than this cannot hold a call row whose sell-by is still ahead
OHLC_HISTORY_DAYS = 150     # calendar days of per-contract history asked for (covers every hold since listing)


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


def spy_status(t0: pd.Timestamp, tag: str = "") -> tuple[bool, str]:
    """Amendment A10 (R9): (spy_ok, reason) from the snapshot's _complete.json, for the am run of origin t0. SPY's
    chains price pressure's C9 rows; the snapshot as a whole passes with SPY missing (one name of about 137), so the
    morning run reads this to warn when SPY alone failed. A snapshot from before A10 has no spy_ok: False."""
    fn = snapshot_dir(t0, tag) / "_complete.json"
    if not fn.exists():
        return False, f"no {fn.parent.name}/_complete.json"
    try:
        c = json.load(open(fn))
    except Exception as ex:
        return False, f"unreadable _complete.json ({type(ex).__name__})"
    if "spy_ok" not in c:
        return False, "snapshot has no spy_ok (taken before Amendment A10)"
    return bool(c["spy_ok"]), str(c.get("spy_reason", ""))


def _spy_check(todo: list, per: dict, no_bids: list, errors: dict, saved: dict, need: dict) -> tuple[bool, str]:
    """(spy_ok, reason): SPY planned, fetched without error, every needed expiry saved, quotes with bids."""
    if "SPY" not in todo:
        return False, "not_planned"
    if "SPY" in errors:
        return False, f"error: {errors['SPY']}"
    if "SPY" not in per:
        return False, "not_fetched"
    if not need.get("SPY"):
        return False, "no_planned_expiry_listed"
    miss = sorted(set(need["SPY"]) - set(saved.get("SPY", [])))
    if miss:
        return False, f"missing_expiries: {','.join(miss)}"
    if "SPY" in no_bids:
        return False, f"no_bids: {per['SPY']} quotes with a bid"
    return True, f"ok: {len(saved['SPY'])} expiries, {per['SPY']} quotes with a bid"


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def parse_call_row(key: str, detail: str, exit_day) -> dict | None:
    """A logged call row's contract (Amendment A10): root, expiry, strike, sell-by, limit, entry and the contract symbol
    (from the detail when the row carries it, else the OCC symbol built from the key). None if the key is not a
    call row's."""
    m = CALL_KEY.match(str(key))
    if not m:
        return None
    from .smhcall import occ_symbol
    root, exp, K = m.group("root"), pd.Timestamp(m.group("exp")), float(m.group("K"))
    det = str(detail) if isinstance(detail, str) else ""

    def grab(pat):
        x = re.search(pat, det)
        return x.group(1) if x else None
    sb = pd.Timestamp(exit_day) if isinstance(exit_day, str) and exit_day else None
    if sb is None and grab(r"sell-by (\d{4}-\d{2}-\d{2})"):
        sb = pd.Timestamp(grab(r"sell-by (\d{4}-\d{2}-\d{2})"))
    return {"root": root, "expiry": exp, "strike": K, "label": m.group("label"), "sell_by": sb,
            "limit": _num(grab(r"limit ([0-9.]+)")), "entry": _num(grab(r"entry\(ask\) ([0-9.]+)")),
            "contract": grab(r"contract ([A-Z]+\d{6}[CP]\d{8})") or occ_symbol(root, exp, "C", K)}


def logged_call_contracts(t0: pd.Timestamp, runs_dir: Path | None = None) -> list:
    """Amendment A10: every call contract in the record's run files (outputs/edge/runs/<origin>_<am|pm>.csv, section
    'call'; tagged development runs excluded) whose sell-by is on or after t0, one entry per contract: {contract,
    root, expiry, strike, sell_by (the latest of its rows), runs, keys}. Rows logged before A10 are included: their
    contracts are archived as well, although callres does not resolve them (void_pre_A10)."""
    runs_dir = Path(runs_dir) if runs_dir is not None else live.RUNS
    t0 = pd.Timestamp(t0).normalize()
    out = {}
    for fn in sorted(runs_dir.glob("*.csv")):
        m = RECORD_RUN_FILE.match(fn.name)
        if not m or pd.Timestamp(m.group(1)) < t0 - pd.Timedelta(days=CALL_LOOKBACK_DAYS):
            continue
        try:
            d = pd.read_csv(fn, usecols=lambda c: c in ("section", "key", "exit_day", "detail", "run"),
                            dtype=str, low_memory=False)
        except Exception:
            continue
        if "section" not in d:
            continue
        d = d[d["section"] == "call"].drop_duplicates(["key"])
        for r in d.itertuples(index=False):
            c = parse_call_row(r.key, getattr(r, "detail", ""), getattr(r, "exit_day", ""))
            if c is None or c["sell_by"] is None or c["sell_by"] < t0:
                continue
            e = out.setdefault(c["contract"], {k: c[k] for k in ("contract", "root", "expiry", "strike")}
                               | {"sell_by": c["sell_by"], "runs": [], "keys": []})
            e["sell_by"] = max(e["sell_by"], c["sell_by"])
            e["runs"].append(fn.name[:-4])
            if r.key not in e["keys"]:
                e["keys"].append(r.key)
    return [out[k] for k in sorted(out)]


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
    add_call_targets(rows, info, t0)
    return rows, by_name, info


def add_call_targets(rows: dict, info: dict, t0: pd.Timestamp, runs_dir: Path | None = None) -> None:
    """Amendment A10 (in place): the expiry of every logged call contract whose sell-by is on or after t0 (SMH's
    calls) goes to rows[root]['call_expiries'], so its closing quote and daily OHLC are archived every session until
    the sell-by; info['call_contracts'] lists the contracts. A root the live part does not price that day gets a
    call-only row (no live plan, just the call expiries)."""
    calls = logged_call_contracts(t0, runs_dir)
    for c in calls:
        r = rows.setdefault(c["root"], {"H": 0, "exit_day": None, "react": None, "call_only": True})
        ce = r.setdefault("call_expiries", [])
        if c["expiry"] not in ce:
            ce.append(c["expiry"])
    info["call_contracts"] = [{"contract": c["contract"], "name": c["root"], "expiry": f"{c['expiry']:%Y-%m-%d}",
                               "strike": c["strike"], "sell_by": f"{c['sell_by']:%Y-%m-%d}", "keys": c["keys"]}
                              for c in calls]


def needed_expiries(nm: str, exps: list, rows: dict, ev_reacts: dict, fut: pd.DatetimeIndex) -> list:
    """live.py's planned expiries for nm (if it prices nm) plus the first expiry on/after each event reaction, plus
    (Amendment A10) the listed expiries of nm's logged call contracts (rows[nm]['call_expiries'])."""
    need = set()
    r = rows.get(nm)
    if r is not None:
        if not r.get("call_only"):
            plan = live.plan_expiries(exps, fut, r["H"], r["exit_day"], r["react"], (63, 42) if nm == "SMH" else ())
            need |= {e for _, e in plan["pre"]}
            if plan["b0"] is not None:
                need.add(plan["b0"])
            need |= set(plan["extra"].values())
        listed = set(pd.DatetimeIndex(exps))
        need |= {pd.Timestamp(e) for e in r.get("call_expiries", ()) if pd.Timestamp(e) in listed}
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
    per, errors, no_bids, saved_by, need_by = {}, {}, [], {}, {}
    # A10: the logged call contracts to archive, by (name, expiry)
    calls_by = {}
    for c in info.get("call_contracts", []):
        calls_by.setdefault((c["name"], pd.Timestamp(c["expiry"])), []).append(c)
    call_quotes, call_ohlc, call_errors = {}, [], {}
    for i, nm in enumerate(todo):
        try:
            t = fetch(nm)
            exps = chains.yahoo_expiries(t, pacer)
            need = needed_expiries(nm, exps, rows, ev_reacts, fut)
            need_by[nm] = [f"{e:%Y-%m-%d}" for e in need]
            under, n_bid, saved = {}, 0, []
            for e in need:
                ch = pacer.call(t.option_chain, e.strftime("%Y-%m-%d"))
                ch.calls.assign(side="C").to_parquet(d / f"{nm}_{e:%Y%m%d}_C.parquet", index=False)
                ch.puts.assign(side="P").to_parquet(d / f"{nm}_{e:%Y%m%d}_P.parquet", index=False)
                under = ch.underlying or under
                n_bid += int((pd.to_numeric(ch.calls.get("bid"), errors="coerce") > 0).sum()
                             + (pd.to_numeric(ch.puts.get("bid"), errors="coerce") > 0).sum())
                saved.append(f"{e:%Y-%m-%d}")
                for c in calls_by.get((nm, pd.Timestamp(e)), []):      # A10: the logged contracts' closing quotes
                    call_quotes[c["contract"]] = contract_quote(ch.calls, c, ch.underlying or {})
            saved_by[nm] = saved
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
    # A10: every logged contract's daily OHLC from Yahoo's per-contract history (one paced call per contract; a
    # failure or an empty answer is recorded; callres then has no record of those sessions from this archive, a later
    # evening's history can fill them, and a row whose record is still incomplete after its sell-by is void)
    for c in info.get("call_contracts", []):
        sym = c["contract"]
        if sym not in call_quotes:
            call_quotes[sym] = {**{k: c[k] for k in ("name", "expiry", "strike", "sell_by")}, "status": "not_fetched"}
        try:
            h = pacer.call(fetch(sym).history, start=f"{t0 - pd.Timedelta(days=OHLC_HISTORY_DAYS):%Y-%m-%d}",
                           end=f"{t0 + pd.Timedelta(days=1):%Y-%m-%d}", interval="1d", auto_adjust=False)
            x = contract_ohlc(h, sym, t0)
            call_ohlc.append(x)
            call_quotes[sym]["ohlc_rows"] = int(len(x))
        except Exception as ex:
            call_errors[sym] = f"ohlc {type(ex).__name__}: {str(ex)[:160]}"
            call_quotes[sym]["ohlc_rows"] = 0
    if info.get("call_contracts"):
        write_call_archive(d, t0, now, call_quotes, call_ohlc)
    spy_ok, spy_reason = _spy_check(todo, per, no_bids, errors, saved_by, need_by)
    n_ok = sum(1 for nm in todo if nm in per and nm not in no_bids)
    rec = {"t0": f"{t0:%Y-%m-%d}", "started_ny": f"{now:%Y-%m-%d %H:%M:%S}",
           "finished_ny": f"{live.ny_now():%Y-%m-%d %H:%M:%S}", "seconds": round(time.time() - t_start, 1),
           "n_names": len(todo), "n_ok": n_ok, "ok_share": round(n_ok / max(len(todo), 1), 4),
           "no_bids": no_bids, "errors": errors, "calls": pacer.calls, "retries": pacer.retries,
           "n_files": len(list(d.glob("*_C.parquet"))), "plan": info,
           "spy_ok": spy_ok, "spy_reason": spy_reason,
           "call_contracts": {s: {k: v for k, v in q.items() if k in ("status", "bid", "ask", "mark", "ohlc_rows")}
                              for s, q in sorted(call_quotes.items())},
           "call_errors": call_errors}
    tmp = d / "_complete.json.tmp"
    json.dump(rec, open(tmp, "w"), indent=1, default=str)
    tmp.replace(d / "_complete.json")
    return rec


def contract_quote(calls: pd.DataFrame, c: dict, under: dict) -> dict:
    """Amendment A10: one logged contract's closing quote from the chain just fetched (matched on the contract symbol,
    else on the strike): bid, ask, last, mark = (bid + ask) / 2 when the book is two-sided (else NaN)."""
    out = {k: c[k] for k in ("name", "expiry", "strike", "sell_by")}
    x = calls
    if "contractSymbol" in x and (x["contractSymbol"].astype(str) == c["contract"]).any():
        x = x[x["contractSymbol"].astype(str) == c["contract"]]
    else:
        x = x[pd.to_numeric(x.get("strike"), errors="coerce") == float(c["strike"])]
    if x.empty:
        return dict(out, status="not_in_chain")
    r = x.iloc[0]
    bid, ask, last = _num(r.get("bid")), _num(r.get("ask")), _num(r.get("lastPrice"))
    mark = 0.5 * (bid + ask) if (np.isfinite(bid) and np.isfinite(ask) and bid >= 0 and ask > 0 and ask >= bid) else np.nan
    lt = r.get("lastTradeDate")
    return dict(out, status="ok", bid=bid, ask=ask, last=last, mark=mark,
                last_trade=str(pd.Timestamp(lt)) if lt is not None and not pd.isna(lt) else None,
                volume=_num(r.get("volume")), open_interest=_num(r.get("openInterest")),
                underlying_price=_num((under or {}).get("regularMarketPrice")),
                underlying_time=(under or {}).get("regularMarketTime"))


def contract_ohlc(h: pd.DataFrame, sym: str, t0: pd.Timestamp) -> pd.DataFrame:
    """Amendment A10: Yahoo's per-contract daily history as rows (contract, date, open, high, low, close, volume),
    sessions on or before t0 only (a bar after the snapshot's session cannot be complete)."""
    cols = ["contract", "date", "open", "high", "low", "close", "volume"]
    if h is None or len(h) == 0:
        return pd.DataFrame(columns=cols)
    x = h.copy()
    x.columns = [str(c).lower().replace(" ", "_") for c in x.columns]
    idx = pd.DatetimeIndex(x.index)
    if idx.tz is not None:
        idx = idx.tz_convert(live.NY).tz_localize(None)
    x["date"] = idx.normalize()
    x["contract"] = sym
    for c in ("open", "high", "low", "close", "volume"):
        x[c] = pd.to_numeric(x[c], errors="coerce") if c in x else np.nan
    x = x[x["date"] <= pd.Timestamp(t0).normalize()]
    return x[cols].reset_index(drop=True)


def write_call_archive(d: Path, t0: pd.Timestamp, now: pd.Timestamp, quotes: dict, ohlc: list) -> None:
    """Amendment A10: <snapshot>/_call_quotes.json (the logged contracts' closing quotes on t0) and _call_ohlc.parquet
    (their daily OHLC as Yahoo served it this evening), each written atomically."""
    q = {"t0": f"{t0:%Y-%m-%d}", "started_ny": f"{now:%Y-%m-%d %H:%M:%S}",
         "fetched_ny": f"{live.ny_now():%Y-%m-%d %H:%M:%S}", "contracts": quotes}
    tmp = d / (CALL_QUOTES + ".tmp")
    json.dump(q, open(tmp, "w"), indent=1, default=str)
    tmp.replace(d / CALL_QUOTES)
    frames = [x for x in ohlc if len(x)]
    o = (pd.concat(frames, ignore_index=True) if frames else
         pd.DataFrame(columns=["contract", "date", "open", "high", "low", "close", "volume"]))
    o["fetched_ny"] = f"{live.ny_now():%Y-%m-%d %H:%M:%S}"
    tmp = d / (CALL_OHLC + ".tmp")
    o.to_parquet(tmp, index=False)
    tmp.replace(d / CALL_OHLC)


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
    print(json.dumps({k: rec[k] for k in ("t0", "n_names", "n_ok", "ok_share", "calls", "retries", "seconds",
                                          "spy_ok", "spy_reason")}))
    if rec["errors"]:
        print("errors:", json.dumps(rec["errors"])[:2000])
    if rec["no_bids"]:
        print("no bids:", ",".join(rec["no_bids"]))
    if not rec["spy_ok"]:       # A10 (R9): SPY alone can fail while ok_share passes; pressure's C9 rows need it
        print(f"WARNING: SPY not archived ({rec['spy_reason']}): the am run's C9 rows would have no market column")
    if rec.get("call_contracts"):
        print("call contracts:", json.dumps(rec["call_contracts"], default=str)[:2000])
    return 0 if rec["ok_share"] >= MIN_OK_SHARE else 2


if __name__ == "__main__":
    sys.exit(main())
